#include "graphics/guest_gpu/graphicsRun.h"

#include "common/abSwitch.h"
#include "common/abTrial.h"
#include "common/assert.h"
#include "common/corePlacement.h"
#include "common/debugCounters.h"
#include "common/dispatchDims.h"
#include "common/flipStats.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threadSampler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/chainClass.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/protectTally.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/drawPassStats.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/shadowRate.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <chrono>
#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace Libs::Graphics {

static thread_local Pm4Execution* g_current_execution = nullptr;
static thread_local GuestGpu*     g_gpu_state         = nullptr;

// pageManager.cpp: every protection call of the page tracker (KYTY_FLIP_STATS=verify reference).
extern std::atomic<uint64_t> g_page_protect_calls;

// KYTY_FLIP_STATS: the per-flip row (Common::FlipStats), written on the command processor.
// The packet loop batches this thread's DebugCounters (BatchScope in Process);
// DebugCounters::Get adds the calling thread's pending batch, so the row sees this flip's draws.
static void NoteFlipStats(uint8_t kind) {
	Common::FlipStats::FlipContext context;
	context.kind       = kind;
	context.trace_open = Common::FrameTrace::Open();
	// The verify mode reads its reference itself, before and after its own totals.
	context.protect_calls = [] { return g_page_protect_calls.load(std::memory_order_relaxed); };
	Common::FlipStats::OnFlip(context);
}

GuestGpu::GuestGpu(RenderContext& renderer): m_renderer(renderer) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_thread = std::jthread(ThreadRun, this);
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back(std::move(command));
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::Wake() {
	Common::LockGuard lock(m_queue_mutex);
	m_wake_pending = true;
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		Common::FrameTrace::Note(Common::FrameTrace::Event::CpCommandBegin);
		command();
		Common::FrameTrace::Note(Common::FrameTrace::Event::CpCommandEnd);
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	std::binary_semaphore done {0};
	SendCommand([operation = std::move(command), &done]() mutable {
		operation();
		done.release();
	});
	done.acquire();
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	if (commands.empty()) {
		return;
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
}

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	// Do not hold a queue lock while waiting: asynchronous work may be needed to
	// process the preceding graphics frame. The first point returns immediately.
	Common::FrameTrace::Note(Common::FrameTrace::Event::SuspendWaitBegin);
	m_suspend_point_ready.acquire();
	Common::FrameTrace::Note(Common::FrameTrace::Event::SuspendWaitEnd);
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
	}
	return *processor;
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances                    = 1;
	m_num_instances_addr               = 0;
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
	// The registers the draw chain's targets resolve from are reset (AbSwitch DRAW_CHAIN).
	g_target_state_serial++;
	if (Common::FlipStats::CollectingChain() && Common::FlipStats::OnCp()) [[unlikely]] {
		Common::FlipStats::ChainReset();
	}
	NoteChainRegistersReplaced(ChainClass::AllReason::Reset);
}

// Pops a pushed context, then resets the register state the operation bits name.
void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
	NoteChainRegistersReplaced(ChainClass::AllReason::Reset);
}

// KYTY_CHAIN_CLASS: the registers changed without the register handlers, so the remembered values
// no longer describe them and every kept result is stale.
void CommandProcessor::NoteChainRegistersReplaced(ChainClass::AllReason reason) {
	if (ChainClass::Tracking()) {
		if (reason == ChainClass::AllReason::ContextState &&
		    (ChainClass::g_test_fault & ChainClass::FAULT_CONTEXT_STATE) != 0) [[unlikely]] {
			return; // A test of the two lines below.
		}
		m_chain_shadow.Forget();
		ChainClass::BumpAll(reason);
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
	NoteChainRegistersReplaced(ChainClass::AllReason::ContextState);
}

void CommandProcessor::BufferInit() {
	m_draws = 0;
	GetScheduler().Begin(m_ctx, m_ucfg, m_sh_ctx);
	// KYTY_CHAIN_CLASS: the serials and the kept results are shared by all processors, the
	// registers are not: results kept from another processor's registers must not hold here.
	if (ChainClass::Tracking()) {
		ChainClass::BumpAll(ChainClass::AllReason::BufferInit);
		ChainClass::MaybePrintStats();
	}
	// Another queue's work may come next in the host command stream.
	GuestFlush();
}

void CommandProcessor::GuestFlush() {
	m_renderer.GetRenderExecutor().GuestFlush();
}

void CommandProcessor::BufferFlush() {
	GetScheduler().Flush();
	// The occlusion counters reach a guest that polls them without waiting for a later fence.
	if (m_renderer.GetOcclusionQueries().Publish()) {
		m_renderer.RequestBdaSync(); // A shader may read the counters through their address.
	}
}

void CommandProcessor::BufferWait() {
	BufferInit();
	GetScheduler().Finish();
}

void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	}
}

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

namespace {
// KYTY_SRT_DIRTY_STATS=1 (diagnostic, 2026-11-19): WAIT_REG_MEM reads of GPU-written pages, split by
// whether a write still in flight covers the waited bytes themselves or only other bytes of the
// 4 KiB download window (then the fault's download waits longer than the value needs).
struct WaitRegMemStats {
	std::mutex mutex;
	int64_t    window_start = 0;
	uint64_t   n = 0, gpu_page = 0, exact = 0, window_only = 0, none = 0, clean_bytes = 0;
	int64_t    wait_ns = 0, window_only_ns = 0;
	int        samples = 0;
};
WaitRegMemStats g_wait_reg_mem_stats;

int64_t NowNsDiag() noexcept {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}
} // namespace

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	// A satisfied wait orders the game's earlier writes before what follows (BDA_SYNC_PER_SUBMIT).
	m_renderer.RequestBdaSync();
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	// AbSwitch WAIT_REG_MEM_BACKING: the waited bytes on a GPU-written page that the GPU did not write
	// come from the backing store, like CP_READ_BACKING; the guest read would fault and download the
	// 4 KiB window, waiting for every write still in flight to the rest of the page.
	if (Common::AbSwitch::Enabled(Common::AbSwitch::WAIT_REG_MEM_BACKING)) {
		auto&      buffers = m_renderer.GetBufferCache();
		const auto vaddr   = reinterpret_cast<uint64_t>(addr);
		T          value {};
		if (buffers.IsRegionGpuModified(vaddr, sizeof(T)) &&
		    !buffers.HasGpuDirtyBytes(vaddr, sizeof(T)) &&
		    !m_renderer.GetTextureCache().HasPendingBackingPublish() &&
		    LibKernel::Memory::TryReadBacking(vaddr, &value, sizeof(T))) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::WaitRegMemBacking);
			if (!TestWaitRegMemValue(value, ref, mask, func)) {
				SuspendOnWait(vaddr, sizeof(T), func, ref, mask, value);
			}
			return;
		}
	}

	if (LibKernel::Memory::SrtDirtyStatsEnabled()) [[unlikely]] {
		auto&          buffers = m_renderer.GetBufferCache();
		const auto     vaddr   = reinterpret_cast<uint64_t>(addr);
		const bool     gpu     = buffers.IsRegionGpuModified(vaddr, sizeof(T));
		const bool     dirty   = gpu && buffers.HasGpuDirtyBytes(vaddr, sizeof(T));
		const auto     page    = vaddr & ~uint64_t {4095};
		const auto     ticks   = gpu ? buffers.DiagInFlightTicks(vaddr, sizeof(T), page, page + 4096)
		                             : BufferCache::InFlightTicks {};
		const int64_t  start   = NowNsDiag();
		const T        value   = *addr;
		const int64_t  end     = NowNsDiag();
		auto&          s       = g_wait_reg_mem_stats;
		std::scoped_lock lock(s.mutex);
		if (s.window_start == 0) s.window_start = start;
		s.n++;
		s.wait_ns += end - start;
		if (gpu) {
			s.gpu_page++;
			if (!dirty) {
				s.clean_bytes++;
			}
			if (ticks.exact != 0) {
				s.exact++;
			} else if (ticks.window != 0) {
				s.window_only++;
				s.window_only_ns += end - start;
			} else {
				s.none++;
			}
			if (s.samples < 30 && (ticks.exact != 0 || ticks.window != 0)) {
				s.samples++;
				std::printf("wait-reg-mem-sample: addr 0x%" PRIx64 " func %u ref 0x%" PRIx64
				            " value 0x%" PRIx64 " dirty %d exact_tick %" PRIu64
				            " window_tick %" PRIu64 " known %" PRIu64 " writer %016" PRIx64
				            " wait_us %.1f\n",
				            vaddr, func, static_cast<uint64_t>(ref), static_cast<uint64_t>(value),
				            dirty ? 1 : 0, ticks.exact, ticks.window, ticks.known, ticks.writer,
				            static_cast<double>(end - start) / 1e3);
			}
		}
		if (end - s.window_start >= 5'000'000'000) {
			const double sec = static_cast<double>(end - s.window_start) / 1e9;
			std::printf("wait-reg-mem: %.1fs n/s=%.0f gpu_page/s=%.0f exact_inflight/s=%.0f "
			            "window_only/s=%.0f none/s=%.0f clean_bytes/s=%.0f wait_ms/s=%.2f "
			            "window_only_wait_ms/s=%.2f\n",
			            sec, static_cast<double>(s.n) / sec, static_cast<double>(s.gpu_page) / sec,
			            static_cast<double>(s.exact) / sec, static_cast<double>(s.window_only) / sec,
			            static_cast<double>(s.none) / sec, static_cast<double>(s.clean_bytes) / sec,
			            static_cast<double>(s.wait_ns) / 1e6 / sec,
			            static_cast<double>(s.window_only_ns) / 1e6 / sec);
			std::fflush(stdout);
			s.n = s.gpu_page = s.exact = s.window_only = s.none = s.clean_bytes = 0;
			s.wait_ns = s.window_only_ns = 0;
			s.window_start = end;
		}
		if (!TestWaitRegMemValue(value, ref, mask, func)) {
			SuspendOnWait(vaddr, sizeof(T), func, ref, mask, value);
		}
		return;
	}

	if (const T value = *addr; !TestWaitRegMemValue(value, ref, mask, func)) {
		SuspendOnWait(reinterpret_cast<uint64_t>(addr), sizeof(T), func, ref, mask, value);
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	// A shader may read the memory through its address.
	m_renderer.RequestBdaSync(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
	if (signal) {
		const CpWriteScope store(m_renderer, reinterpret_cast<uint64_t>(counter), sizeof(*counter));
		*counter = write ? 1u : *counter + 1u;
	} else if (*counter == 0) {
		// Func 4 (not a WAIT_REG_MEM test) marks a semaphore wait in the blocked-queue report.
		SuspendOnWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter), 4, 0, ~uint64_t {0}, 0);
	} else {
		const CpWriteScope store(m_renderer, reinterpret_cast<uint64_t>(counter), sizeof(*counter));
		(*counter)--;
	}
}

void CommandProcessor::WriteData(uint64_t dst, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	// A shader may read the memory through its address.
	m_renderer.RequestBdaSync(dst, uint64_t {dw_num} * sizeof(uint32_t));
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}

	// A GDS destination is a 16-bit DWORD offset.
	if (dst_sel == 6) {
		for (uint32_t i = 0; i < dw_num; i++, dst += !write_one_address) {
			m_renderer.GetBufferCache().FillBuffer((dst & 0xffffu) * 4u, 4u, src[i], true,
			                                       GetSubmitId());
		}
		return;
	}

	// Completion labels can be reused immediately; memcpy may write a destination twice.
	auto* output = reinterpret_cast<volatile uint32_t*>(dst);
	// KYTY_CP_WRITE_NOFAULT: the bytes the loop below stores.
	const CpWriteScope store(
	    m_renderer, dst,
	    dw_num == 0 ? 0 : uint64_t {write_one_address ? 1u : dw_num} * sizeof(uint32_t));
	for (uint32_t i = 0; i < dw_num; i++) {
		*output = src[i];
		output += !write_one_address;
	}
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	m_renderer.RequestBdaSync(dst_address, num_bytes); // A shader may read it by its address.
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	const auto         value = Sync::ReadReferenceClock();
	const CpWriteScope store(m_renderer, dst_address, num_bytes);
	std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
	static std::atomic<uint32_t> clock_log_count {0};
	if (clock_log_count.fetch_add(1) < 64) {
		LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64 " size=%u\n",
		     dst_address, value, num_bytes);
	}
}

void CommandProcessor::GetLodStats(volatile uint32_t* dst, uint32_t size, bool reset) {
	auto& counters = m_renderer.GetRenderExecutor().m_mip_stats;
	// Each of up to 256 2-dword slots after the 16-dword header holds the clamped sample count
	// (dword 0 bits 0-23), the slot id (bits 24-31), the unclamped sample count (dword 1 bits 0-23)
	// and the finest mip sampled (bits 24-27, 15 for none). A non-zero header dword 0 then marks
	// the report complete.
	if (dst != nullptr && size >= 64) {
		const auto slots = std::min((size - 64) / 8, 256u);
		// KYTY_CP_WRITE_NOFAULT: header dword 0 and the slots from byte 64 on.
		const CpWriteScope store(m_renderer, reinterpret_cast<uint64_t>(dst),
		                         slots == 0 ? sizeof(uint32_t) : 64u + uint64_t {slots} * 8u);
		for (uint32_t slot = 0; slot < slots; slot++) {
			const auto& counter = counters[slot];
			dst[16 + slot * 2]  = (slot << 24u) | uint32_t {counter.clamped};
			dst[16 + slot * 2 + 1] =
			    (uint32_t {counter.finest_level} << 24u) | uint32_t {counter.unclamped};
		}
		dst[0] = 1;
	}
	if (reset) {
		counters = {};
	}
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes,
                               const char* packet) {
	m_renderer.RequestBdaSync(); // DMA can update data read through a shader address.
	if (num_bytes == 0) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		// kNowhere discards the GL2 prefetch destination without a guest-visible write.
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds,
		    GetSubmitId(), packet);
		return;
	}
	bool src_gds = false;
	if (!decode_gds(src_sel, src_gds)) {
		EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
	}
	if (src_gds && dst_gds) {
		EXIT("unsupported dmaData GDS-to-GDS copy\n");
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds, GetSubmitId(), packet);
}

void GuestGpu::Enqueue(Submission submission) {
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	Common::FrameTrace::Note(Common::FrameTrace::Event::GuestSubmit, submission.queue_id,
	                         static_cast<uint64_t>(submission.type));
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_work_available.Signal();
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0) {
		m_idle.Wait(&m_queue_mutex);
	}
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
	Common::ThreadSampler::StartForCurrentThread();
	Common::FrameTrace::Initialize();
	Common::FlipStats::InitializeCpThread();
	Common::AbTrial::Initialize(); // KYTY_AB_TRIAL: read before the first flip.
	g_gpu_state = gpu;
	// Package W3: this thread's page-protection calls go to the debug counters (perf.csv
	// cp_protect_*), timed with KYTY_FAULT_STATS=1.
	t_protect_tally.report = true;
	t_protect_tally.timed  = FaultStatsEnabled();
	if (const auto processor = Common::Thread::ReserveCoreForCurrentThread(); processor >= 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: command processor assigned to the core of logical processor {}.\n", processor));
	}

	bool     core_reserved = false;
	bool     own_cores     = false;
	uint32_t own_record    = 0;
	bool     boosted       = false;
	bool     guarded       = false;
	bool     alt_core      = false;
	bool     sunk          = false;
	bool     fenced        = false;
	for (;;) {
		// AbSwitch OWN_CORES takes precedence over RESERVE_CORE: the GPU thread and the record
		// stream's consumer each get a physical core (the id appears once the consumer starts).
		const bool     own       = Common::AbSwitch::Enabled(Common::AbSwitch::OWN_CORES);
		const uint32_t record_id = own ? gpu->m_renderer.GetCommandScheduler().RecordThreadId() : 0;
		if (own != own_cores || (own && record_id != own_record)) {
			if (own) {
				if (core_reserved) {
					Common::CorePlacement::SetReserved(false);
					core_reserved = false;
				}
				Common::CorePlacement::SetOwnCores(true, record_id);
			} else {
				Common::CorePlacement::SetOwnCores(false, 0);
			}
			own_cores  = own;
			own_record = record_id;
		}
		if (!own) {
			if (const bool reserve = Common::AbSwitch::Enabled(Common::AbSwitch::RESERVE_CORE);
			    reserve != core_reserved) {
				Common::CorePlacement::SetReserved(reserve);
				core_reserved = reserve;
			}
		}
		if (const bool boost = Common::AbSwitch::Enabled(Common::AbSwitch::GPU_THREAD_PRIORITY);
		    boost != boosted && !core_reserved && !own) {
			Common::CorePlacement::SetCurrentThreadAboveNormal(boost);
			boosted = boost;
		}
		// KYTY_CP_CORE: the reservation moves to the core Windows ranks lowest, and back.
		if (const bool alt = Common::CorePlacement::AlternateCoreWanted() && !core_reserved && !own;
		    alt != alt_core) {
			Common::CorePlacement::SetAlternateCore(alt);
			alt_core = alt;
		}
		// KYTY_SINK_CORES: the highest-ranked cores are left to other programs while this thread is on
		// the alternate core.
		if (const bool sink = Common::CorePlacement::SinkWanted() && alt_core; sink != sunk) {
			Common::CorePlacement::SetSink(sink);
			sunk = sink;
		}
		// KYTY_CP_FENCE: hard affinity keeps this process's other threads off this thread's core.
		if (const bool fence = Common::CorePlacement::FenceWanted() && alt_core; fence != fenced) {
			Common::CorePlacement::SetFence(fence);
			fenced = fence;
		}
		// KYTY_CORE_GUARD: the second logical processor of this thread's reserved core stays empty.
		if (const bool guard = Common::CorePlacement::GuardWanted() && !core_reserved && !own;
		    guard != guarded) {
			Common::CorePlacement::SetGuarded(guard);
			guarded = guard;
		}
		Submission                   submission;
		Common::UniqueFunction<void> command;
		bool                         should_stop = false;
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				Common::FrameTrace::Note(Common::FrameTrace::Event::CpIdleBegin);
				const auto idle_start =
				    Common::FlipStats::Collecting() ? Common::Tsc::Ticks() | 1u : 0;
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
				if (idle_start != 0) [[unlikely]] {
					Common::FlipStats::AddCp(Common::FlipStats::IdleTicks,
					                         Common::Tsc::Ticks() - idle_start);
				}
				Common::FrameTrace::Note(Common::FrameTrace::Event::CpIdleEnd);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					gpu->m_processing = false;
					// A wake that came before this wait must not be lost.
					if (!std::exchange(gpu->m_wake_pending, false)) {
						Common::FrameTrace::Note(Common::FrameTrace::Event::CpIdleBegin, 1);
						const auto idle_start =
						    Common::FlipStats::Collecting() ? Common::Tsc::Ticks() | 1u : 0;
						gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
						if (idle_start != 0) [[unlikely]] {
							Common::FlipStats::AddCp(Common::FlipStats::IdleTicks,
							                         Common::Tsc::Ticks() - idle_start);
						}
						Common::FrameTrace::Note(Common::FrameTrace::Event::CpIdleEnd, 1);
					}
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				gpu->m_submission_count--;
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			g_gpu_state = nullptr;
			return;
		}

		if (command) {
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				Common::FrameTrace::Note(Common::FrameTrace::Event::CpCommandBegin);
				command();
				Common::FrameTrace::Note(Common::FrameTrace::Event::CpCommandEnd);
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		const bool complete = [&] {
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			Common::FrameTrace::Note(Common::FrameTrace::Event::CpSubmitBegin, submission.queue_id,
			                         static_cast<uint64_t>(submission.type));
			// The slice's draws and dispatches (CP-thread counters, flushed when Process returns)
			// go with its end: bit 0 complete, bits 8-31 draws, bits 32-55 dispatches.
			const bool     traced     = Common::FrameTrace::Open();
			const uint64_t draws      = traced ? Common::DebugCounters::Get(
			                                         Common::DebugCounters::Counter::Draws)
			                                   : 0;
			const uint64_t dispatches = traced ? Common::DebugCounters::Get(
			                                         Common::DebugCounters::Counter::Dispatches)
			                                   : 0;
			const bool done = gpu->Process(submission);
			uint64_t   work = 0;
			if (traced) {
				const auto count = [](uint64_t now, uint64_t then) {
					return std::min<uint64_t>(now >= then ? now - then : 0, 0xffffff);
				};
				work = count(Common::DebugCounters::Get(Common::DebugCounters::Counter::Draws), draws)
				           << 8u |
				       count(Common::DebugCounters::Get(Common::DebugCounters::Counter::Dispatches),
				             dispatches)
				           << 32u;
			}
			Common::FrameTrace::Note(Common::FrameTrace::Event::CpSubmitEnd, submission.queue_id,
			                         (done ? 1 : 0) | work);
			return done;
		}();

		Common::LockGuard lock(gpu->m_queue_mutex);
		if (CommandScheduler::HangDiagEnabled()) [[unlikely]] {
			gpu->NoteBlockedSubmission(submission, complete);
		}
		if (!complete) {
			submission.blocked = true;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

namespace {
// KYTY_QUEUE_TIMING=1 (diagnostic, 2026-11-19): GPU thread time per guest queue kind (graphics
// ring vs. async compute queues), printed every 5 s as "queue-timing:".
struct QueueTiming {
	bool    enabled = [] {
        const char* value = std::getenv("KYTY_QUEUE_TIMING");
        return value != nullptr && *value == '1';
	}();
	int64_t window_start = 0;
	int64_t gfx_ns = 0, compute_ns = 0, other_ns = 0;
	uint64_t gfx_slices = 0, compute_slices = 0;
	static int64_t Now() noexcept {
		return std::chrono::duration_cast<std::chrono::nanoseconds>(
		           std::chrono::steady_clock::now().time_since_epoch())
		    .count();
	}
	void Add(bool commands, uint32_t queue_id, int64_t start, int64_t end) noexcept {
		if (window_start == 0) window_start = start;
		if (!commands) {
			other_ns += end - start;
		} else if (queue_id == 0) {
			gfx_ns += end - start;
			gfx_slices++;
		} else {
			compute_ns += end - start;
			compute_slices++;
		}
		if (end - window_start >= 5'000'000'000) {
			const double s = static_cast<double>(end - window_start) / 1e9;
			std::printf("queue-timing: %.1fs gfx_ms/s=%.1f compute_ms/s=%.1f other_ms/s=%.1f "
			            "gfx_slices/s=%.0f compute_slices/s=%.0f\n",
			            s, static_cast<double>(gfx_ns) / 1e6 / s,
			            static_cast<double>(compute_ns) / 1e6 / s,
			            static_cast<double>(other_ns) / 1e6 / s,
			            static_cast<double>(gfx_slices) / s,
			            static_cast<double>(compute_slices) / s);
			std::fflush(stdout);
			gfx_ns = compute_ns = other_ns = 0;
			gfx_slices = compute_slices = 0;
			window_start = end;
		}
	}
};
QueueTiming g_queue_timing;
} // namespace

// The game's own "GPU Stopped Working" watchdog can fire while the emulator never waits on the host
// GPU (no "GPU stall" line): the CP is then suspended on a packet, most often a memory wait.
void GuestGpu::NoteBlockedSubmission(Submission& submission, bool complete) {
	constexpr int64_t REPORT_NS = 500'000'000;
	const int64_t     now       = NowNsDiag();
	const auto&       execution = submission.execution;
	if (complete || execution.MadeProgress()) {
		if (submission.block_reported) {
			std::printf("cp-wait: queue %u submit %" PRIu64 " resumed after %.0f ms\n",
			            submission.queue_id, GetProcessor(submission.queue_id).GetSubmitId(),
			            static_cast<double>(now - submission.blocked_since_ns) / 1e6);
			std::fflush(stdout);
		}
		submission.blocked_since_ns = complete ? 0 : now;
		submission.block_reported   = false;
		return;
	}
	if (submission.blocked_since_ns == 0) {
		submission.blocked_since_ns = now;
		return;
	}
	if (submission.block_reported || now - submission.blocked_since_ns < REPORT_NS) {
		return;
	}
	submission.block_reported = true;

	const auto& note      = execution.LastBlock();
	auto&       scheduler = m_renderer.GetCommandScheduler();
	std::printf("cp-wait: queue %u submit %" PRIu64 " blocked %.0f ms on op 0x%02x; host GPU finished "
	            "tick %" PRIu64 ", recording tick %" PRIu64 "\n",
	            submission.queue_id, GetProcessor(submission.queue_id).GetSubmitId(),
	            static_cast<double>(now - submission.blocked_since_ns) / 1e6, note.opcode,
	            scheduler.GetMasterSemaphore().KnownGpuTick(), scheduler.CurrentTick());
	if (note.size != 0) {
		auto&      buffers = m_renderer.GetBufferCache();
		const bool gpu     = buffers.IsRegionGpuModified(note.addr, note.size);
		const bool dirty   = gpu && buffers.HasGpuDirtyBytes(note.addr, note.size);
		std::printf("cp-wait:   memory 0x%" PRIx64 " size %u func %u ref 0x%" PRIx64 " mask 0x%" PRIx64
		            " value 0x%" PRIx64 " gpu_written %d gpu_dirty %d\n",
		            note.addr, note.size, note.func, note.ref, note.mask, note.value, gpu ? 1 : 0,
		            dirty ? 1 : 0);
	}
	for (uint32_t id = 0; id < QueueCount; id++) {
		const auto& queue = m_queues[id];
		if (id == submission.queue_id || queue.empty()) {
			continue;
		}
		const auto& front = queue.front();
		const auto& other = front.execution.LastBlock();
		std::printf("cp-wait:   other queue %u: %zu submissions, front %s, last block op 0x%02x "
		            "memory 0x%" PRIx64 " func %u ref 0x%" PRIx64 " value 0x%" PRIx64 "\n",
		            id, queue.size(), front.started ? (front.blocked ? "blocked" : "started") : "new",
		            other.opcode, other.addr, other.func, other.ref, other.value);
	}
	std::fflush(stdout);
}

bool GuestGpu::Process(Submission& submission) {
	const int64_t timing_start = g_queue_timing.enabled ? QueueTiming::Now() : 0;
	const bool    result       = ProcessTimed(submission);
	if (g_queue_timing.enabled) [[unlikely]] {
		g_queue_timing.Add(submission.type == SubmissionType::Commands, submission.queue_id,
		                   timing_start, QueueTiming::Now());
	}
	return result;
}

bool GuestGpu::ProcessTimed(Submission& submission) {
	const bool first_slice = !submission.started;
	auto&      cp          = GetProcessor(submission.queue_id);
	// KYTY_FRAME_TRACE: CP steps outside the PM4 packets emit CpPacketSlow too (SlowOp; the
	// first slice's BDA sync still carries the previous submit id).
	namespace FT = Common::FrameTrace;
	// Game threads wrote what this slice reads before submitting it, or before the wait it resumes
	// from was satisfied.
	FT::TimeCpStep(FT::SlowOpBdaSync, cp.GetSubmitId(), [&] { m_renderer.RequestBdaSync(); });

	if (first_slice) {
		submission.started = true;
		cp.SetSubmitId(++m_submit_id);
	}
	auto& scheduler = m_renderer.GetCommandScheduler();
	scheduler.NoteGuestSlice(submission.queue_id, cp.GetSubmitId(), first_slice);

	FT::TimeCpStep(FT::SlowOpBufferInit, cp.GetSubmitId(), [&] { cp.BufferInit(); });
	bool complete = true;

	switch (submission.type) {
		case SubmissionType::Commands:
			complete =
			    cp.Process(submission.execution, submission.commands) == Pm4ProcessResult::Complete;
			if (submission.execution.MadeProgress()) {
				FT::TimeCpStep(FT::SlowOpSliceFlush, cp.GetSubmitId(), [&] { cp.BufferFlush(); });
			}
			break;
		case SubmissionType::FlipPreparation:
			FT::TimeCpStep(FT::SlowOpFlipPrep, cp.GetSubmitId(),
			               [&] { cp.PrepareCpuFlip(submission.flip_request_id); });
			break;
		case SubmissionType::SuspendPoint:
			// Age caches at the frame boundary, not once per command list.
			FT::TimeCpStep(FT::SlowOpGc, cp.GetSubmitId(), [&] { m_renderer.RunGarbageCollector(); });
			FT::TimeCpStep(FT::SlowOpSuspendFlush, cp.GetSubmitId(), [&] { cp.BufferFlush(); });
			cp.Reset();
			// Like completion labels, the point has executed once the CP has submitted every
			// packet before it, without waiting for the host GPU.
			m_suspend_point_ready.release();
			break;
	}
	scheduler.NoteGuestSliceEnd(complete);

	return complete;
}

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		execution.m_buffer_stack.push_back({commands});
	}
	execution.m_suspended     = false;
	execution.m_made_progress = false;

	struct ExecutionScope {
		explicit ExecutionScope(Pm4Execution& execution) { g_current_execution = &execution; }
		~ExecutionScope() { g_current_execution = nullptr; }
	} execution_scope(execution);

	// Every counter a packet or draw adds lands here first.
	const Common::DebugCounters::BatchScope counter_batch;
	ProcessPm4(execution);
	return execution.m_buffer_stack.empty() ? Pm4ProcessResult::Complete
	                                        : Pm4ProcessResult::Blocked;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	g_current_execution->m_next_buffer = commands;
	g_current_execution->m_chain       = chain;
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
	g_current_execution->m_block     = {};
}

void CommandProcessor::SuspendOnWait(uint64_t addr, uint32_t size, uint32_t func, uint64_t ref,
                                     uint64_t mask, uint64_t value) {
	SuspendPm4();
	auto& note = g_current_execution->m_block;
	note.addr  = addr;
	note.size  = size;
	note.func  = func;
	note.ref   = ref;
	note.mask  = mask;
	note.value = value;
}

// M0 of agents/2026-11-20/parallel-cp-design.md (measurement only, KYTY_CP_WINDOW_STATS=1): how many
// draws sit between two "fences" (packets a prepare-ahead window could not cross) on the graphics
// queue. Every 10 s the GPU thread prints the draw-weighted histogram of window lengths, for the
// plain window (closed by every non-register packet) and the M5 variant (not closed by RELEASE_MEM,
// EVENT_WRITE, ACQUIRE_MEM or dispatches), plus the packets that closed windows most often.
namespace {

struct CpWindowStats {
	static constexpr uint32_t BUCKETS = 6; // window length 1, 2-3, 4-7, 8-15, 16-31, 32+
	uint64_t draws = 0, dispatches = 0, windows = 0, m5_windows = 0;
	uint64_t len_draws[BUCKETS] {}, m5_len_draws[BUCKETS] {};
	uint64_t closers[0x140] {};
	uint32_t open = 0, m5_open = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();

	static uint32_t Bucket(uint32_t l) {
		uint32_t b = 0;
		while (b + 1 < BUCKETS && l >= (2u << b)) b++;
		return b;
	}
	void CloseWindow() {
		if (open != 0) {
			len_draws[Bucket(open)] += open;
			windows++;
		}
		open = 0;
	}
	void CloseM5() {
		if (m5_open != 0) {
			m5_len_draws[Bucket(m5_open)] += m5_open;
			m5_windows++;
		}
		m5_open = 0;
	}
	void Packet(uint32_t header, uint32_t opcode) {
		switch (opcode) {
			case Pm4::IT_DRAW_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT:
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_AUTO:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_MULTI_INST:
			case Pm4::IT_DISPATCH_DRAW:
				draws++;
				open++;
				m5_open++;
				return;
			case Pm4::IT_SET_CONFIG_REG:
			case Pm4::IT_SET_CONTEXT_REG:
			case Pm4::IT_SET_SH_REG:
			case Pm4::IT_SET_QUEUE_REG:
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
			case Pm4::IT_INDEX_BUFFER_SIZE:
			case Pm4::IT_INDEX_BASE:
			case Pm4::IT_INDEX_TYPE:
			case Pm4::IT_NUM_INSTANCES:
			case Pm4::IT_CONTEXT_CONTROL:
			case Pm4::IT_CLEAR_STATE:
			case Pm4::IT_SET_BASE:
			case Pm4::IT_INDIRECT_BUFFER:
				return;
			case Pm4::IT_NOP: {
				const auto r = KYTY_PM4_R(header);
				if (r == Pm4::R_ZERO || r == Pm4::R_PUSH_MARKER || r == Pm4::R_POP_MARKER) return;
				closers[0x100 + (r & 0x3f)]++;
				CloseWindow();
				CloseM5();
				return;
			}
			default: break;
		}
		closers[opcode & 0xff]++;
		CloseWindow();
		const bool dispatch     = opcode == Pm4::IT_DISPATCH_DIRECT || opcode == Pm4::IT_DISPATCH_INDIRECT;
		const bool m5_crossable = opcode == Pm4::IT_RELEASE_MEM || opcode == Pm4::IT_EVENT_WRITE ||
		                          opcode == Pm4::IT_ACQUIRE_MEM || dispatch ||
		                          // M5 here also crosses register writes from memory (clean in the common case).
		                          opcode == Pm4::IT_SET_CONTEXT_REG_INDIRECT || opcode == Pm4::IT_SET_SH_REG_INDIRECT ||
		                          opcode == Pm4::IT_SET_UCONFIG_REG_INDIRECT;
		if (dispatch) dispatches++;
		if (!m5_crossable) CloseM5();
	}
	double Pct(const uint64_t* h, uint32_t b) const {
		return draws != 0 ? 100.0 * static_cast<double>(h[b]) / static_cast<double>(draws) : 0.0;
	}
	void EndOfStream() {
		CloseWindow();
		CloseM5();
		const auto now = std::chrono::steady_clock::now();
		if (now - last < std::chrono::seconds(10)) return;
		std::printf("cp-window: draws %" PRIu64 " dispatches %" PRIu64 " windows %" PRIu64
		            " (%.2f draws/window) ge4 %.1f%% | len1 %.1f 2-3 %.1f 4-7 %.1f 8-15 %.1f 16-31 %.1f "
		            "32+ %.1f | M5 windows %" PRIu64 " ge4 %.1f%% | 1 %.1f 2-3 %.1f 4-7 %.1f 8-15 %.1f "
		            "16-31 %.1f 32+ %.1f\n",
		            draws, dispatches, windows,
		            windows != 0 ? static_cast<double>(draws) / static_cast<double>(windows) : 0.0,
		            Pct(len_draws, 2) + Pct(len_draws, 3) + Pct(len_draws, 4) + Pct(len_draws, 5),
		            Pct(len_draws, 0), Pct(len_draws, 1), Pct(len_draws, 2), Pct(len_draws, 3),
		            Pct(len_draws, 4), Pct(len_draws, 5), m5_windows,
		            Pct(m5_len_draws, 2) + Pct(m5_len_draws, 3) + Pct(m5_len_draws, 4) + Pct(m5_len_draws, 5),
		            Pct(m5_len_draws, 0), Pct(m5_len_draws, 1), Pct(m5_len_draws, 2), Pct(m5_len_draws, 3),
		            Pct(m5_len_draws, 4), Pct(m5_len_draws, 5));
		std::array<std::pair<uint64_t, uint32_t>, 0x140> top {};
		for (uint32_t i = 0; i < 0x140; i++) top[i] = {closers[i], i};
		std::partial_sort(top.begin(), top.begin() + 12, top.end(),
		                  [](const auto& a, const auto& b) { return a.first > b.first; });
		std::printf("cp-window closers:");
		for (uint32_t i = 0; i < 12 && top[i].first != 0; i++) {
			if (top[i].second >= 0x100) {
				std::printf(" nop_r%02x=%" PRIu64, top[i].second - 0x100, top[i].first);
			} else {
				std::printf(" op%02x=%" PRIu64, top[i].second, top[i].first);
			}
		}
		std::printf("\n");
		std::fflush(stdout);
		*this = CpWindowStats {};
		last  = now;
	}
};

CpWindowStats* CpWindowStatsInstance() {
	static CpWindowStats* const instance = []() -> CpWindowStats* {
		const char* v = std::getenv("KYTY_CP_WINDOW_STATS");
		return v != nullptr && std::atoi(v) != 0 ? new CpWindowStats {} : nullptr;
	}();
	return instance;
}

} // namespace

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	// Two config reads per packet only to decide whether to log it.
	const bool  debug_dump   = graphics_debug_dump_enabled();
	auto* const window_stats = IsAsyncComputeQueue() ? nullptr : CpWindowStatsInstance();
	// KYTY_SHADOW_TIME counts the time between two draw packets as the second one's set-up only
	// when nothing but register writes ran in between: not across two calls of this function,
	// pending GPU commands or any packet that ends the draw window.
	const bool shadow_time = ShadowRate::Timing();
	if (shadow_time) [[unlikely]] {
		ShadowRate::NoteCpBoundary();
	}
	while (!execution.m_buffer_stack.empty()) {
		if (g_gpu_state != nullptr && g_gpu_state->HasPendingCommands()) {
			g_gpu_state->ProcessCommands();
			// KYTY_CHAIN_CLASS: such work is not a packet. Without the switch nothing moves here
			// (a packet that follows moves the global serial unless it is a draw); with it all
			// three serials move, which is stricter.
			if (ChainClass::Tracking()) {
				ChainClass::BumpAll(ChainClass::AllReason::Command);
			}
			if (shadow_time) [[unlikely]] {
				ShadowRate::NoteCpBoundary();
			}
		}
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw == cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		EXIT_NOT_IMPLEMENTED(remaining_dw < 2);

		if (debug_dump) [[unlikely]] {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
			cursor.offset_dw += packet_dw;
			execution.m_made_progress = true;
			continue;
		}

		auto handler = g_cp_op_func[opcode];
		if (window_stats != nullptr) [[unlikely]] {
			window_stats->Packet(packet_header, opcode);
		}

		// The draw chain (AbSwitch DRAW_CHAIN) keeps a draw's render targets for the next draw
		// while the registers they resolve from cannot change: these packets leave those
		// registers alone (draws, shader register writes and index state).
		if (!g_target_state_exempt[opcode]) {
			g_target_state_serial++;
		}
		// KYTY_FLIP_STATS: which packet is the first to break the chain before each draw. The
		// serial goes along for the verify mode ("a breaker in the gap" must equal "the serial
		// moved in the gap" at every draw packet).
		if (Common::FlipStats::CollectingChain()) [[unlikely]] {
			const auto chain = ChainClass::ClassifyPacket(packet, g_target_state_exempt[opcode],
			                                              IsAsyncComputeQueue());
			Common::FlipStats::ChainPacket(chain.kind, chain.code, chain.bucket,
			                               g_target_state_serial);
		}
		// KYTY_CHAIN_CLASS: the per-consumer serials. Register writes move them in their handlers,
		// by register and value; a plain NOP, a marker, SET_BASE and PFP_SYNC_ME do not move them.
		if (ChainClass::Tracking()) {
			ChainClass::NotePacket(opcode);
		}

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			LOGF("unknown PM4 packet: data=0x%016" PRIx64 ", num_dw=%" PRIu32
			     ", offset=0x%05" PRIx32 ", current=0x%016" PRIx64 "\n",
			     reinterpret_cast<uint64_t>(packet - offset), total_dw, offset,
			     reinterpret_cast<uint64_t>(packet));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				LOGF("\t%05" PRIx32 "%s %08" PRIx32 "\n", i, (i == offset ? ":" : " "), base[i]);
			}
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		// KYTY_FRAME_TRACE: CpPacketSlow names the packet behind a long silent CP interval.
		const auto packet_dw = Common::FrameTrace::TimeCpStep(opcode, m_submit_id, [&] {
			if (!g_cp_op_keeps_draw_window[opcode]) {
				m_renderer.GetBufferCache().EndDrawWindow();
				if (shadow_time) [[unlikely]] {
					ShadowRate::NoteCpBoundary();
				}
			}
			return handler(*this, packet_header & ~1u, packet + 1, remaining_dw, total_dw) + 1;
		});
		EXIT_IF(packet_dw > remaining_dw);
		if (execution.m_suspended) {
			execution.m_block.opcode = opcode;
			if (window_stats != nullptr) {
				window_stats->CloseWindow();
				window_stats->CloseM5();
			}
			return;
		}
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (!execution.m_next_buffer.empty()) {
			// Chains and taken branches reuse the fetcher; only calls retain a return cursor.
			if (execution.m_chain) {
				cursor = {execution.m_next_buffer};
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
	}
	if (window_stats != nullptr) {
		window_stats->EndOfStream();
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances      = num_instances;
	m_num_instances_addr = 0;
}

uint32_t CommandProcessor::NumInstances() {
	if (m_num_instances_addr != 0) {
		m_num_instances      = *reinterpret_cast<const uint32_t*>(m_num_instances_addr);
		m_num_instances_addr = 0;
	}
	return m_num_instances;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	switch (op) {
		case 0x00: m_predicate_skip = false; return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			if (m_renderer.GetOcclusionQueries().Publish()) {
				m_renderer
				    .RequestBdaSync(); // A shader may read the counters through their address.
			}
			// One begin/end pair per DB; bit 63 marks each counter ready.
			constexpr uint64_t ready_bit = 1ull << 63u;
			const auto*        results   = reinterpret_cast<const volatile uint64_t*>(address);
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
		} break;
		case 0x03:
			// The wait selector applies only to Z-pass query readiness.
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			value = *reinterpret_cast<const volatile uint64_t*>(address);
			break;
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
}

// Submits the recorded work every N draws so the host GPU starts before a long buffer ends.
void CommandProcessor::CountDraw() {
	if (m_flush_draws == 0) {
		return;
	}
	if (m_draws == m_flush_draws) {
		GetScheduler().Flush();
		m_draws = 0;
	}
	m_draws++;
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	// KYTY_SAMPLE_FRAMES: the sampler's class of this packet (an atlas draw is known later).
	const Common::ThreadSampler::PacketScope sample_class(Common::ThreadSampler::ClassOtherDraw);
	// KYTY_SHADOW_TIME: the command processor's time in this draw packet, by depth target.
	const ShadowRate::DrawTimer shadow_time;
	CountDraw();
	args.index_type_and_size = m_index_type_and_size;
	if (args.instance_count == 0) {
		args.instance_count = NumInstances();
	}
	m_renderer.GetRenderExecutor().DrawIndex(m_submit_id, CurrentBuffer(), args);
	GetScheduler().RecordedWork();
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	uint64_t index_size = 0;
	switch (m_index_type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", m_index_type_and_size);
	}
	return reinterpret_cast<const void*>(m_index_base_addr + first_index * index_size);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static void PatchIndirectDrawOffsets(CommandProcessor& cp, IndirectDrawRegisters registers,
                                     uint32_t vertex_offset, uint32_t instance_offset,
                                     uint32_t first_index, uint32_t draw_index) {
	const auto write = [&](uint32_t location, uint32_t value) {
		if (location == Pm4::SH_NOP) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM || g_hw_sh_indirect_func[location] == nullptr);
		g_hw_sh_indirect_func[location](cp, location, value);
	};
	write(registers.vertex_offset, vertex_offset);
	write(registers.instance_offset, instance_offset);
	write(registers.index_offset, first_index);
	write(registers.draw_index, draw_index);
}

// Writes the GS user-data slots the packet patches; false when the shaders cannot read the
// offsets from GPU records: a first-index or subdraw-index destination, or another stage's
// user data.
static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets) {
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed) {
	const Common::ThreadSampler::PacketScope sample_class(Common::ThreadSampler::ClassOtherDraw);
	const ShadowRate::DrawTimer shadow_time;
	CountDraw();
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	// The guest records match Vulkan's indirect commands byte for byte.
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	const auto draw_count = count_addr == nullptr
	                            ? max_count_or_count
	                            : std::min(uint32_t {*count_addr}, max_count_or_count);
	if (draw_count == 0) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count);

	auto&      executor  = m_renderer.GetRenderExecutor();
	const auto args_addr = m_draw_indirect_args_base_addr + data_offset;
	// NUM_INSTANCES keeps the last draw's instance count.
	m_num_instances_addr = args_addr + static_cast<uint64_t>(draw_count - 1) * stride_in_bytes +
	                       offsetof(vk::DrawIndirectCommand, instanceCount);
	// The GPU reads the records if the shaders allow; the VS prolog removes Vulkan's bases
	// from the index VGPRs and copies them only to the user SGPRs the packet patches.
	DrawIndirectArgs records {args_addr, draw_count, stride_in_bytes};
	if (IndirectDrawOffsets(registers, records.offsets)) {
		if (!indexed && executor.DrawAuto(m_submit_id, CurrentBuffer(), {.indirect = records})) {
			GetScheduler().RecordedWork();
			return;
		}
		if (indexed && m_index_buffer_size != 0 &&
		    executor.DrawIndex(m_submit_id, CurrentBuffer(),
		                       {.index_count         = m_index_buffer_size,
		                        .index_addr          = IndexAddress(0),
		                        .index_type_and_size = m_index_type_and_size,
		                        .indirect            = records})) {
			GetScheduler().RecordedWork();
			return;
		}
	}

	const uint32_t max_indices = m_index_buffer_size != 0 ? m_index_buffer_size : UINT32_MAX;
	for (uint32_t i = 0; i < draw_count; i++) {
		const auto addr = args_addr + static_cast<uint64_t>(i) * stride_in_bytes;
		if (!indexed) {
			const auto& args = *reinterpret_cast<const vk::DrawIndirectCommand*>(addr);
			PatchIndirectDrawOffsets(*this, registers, args.firstVertex, args.firstInstance, 0, i);
			executor.DrawAuto(m_submit_id, CurrentBuffer(),
			                  {.vertex_count   = args.vertexCount,
			                   .instance_count = args.instanceCount,
			                   .first_vertex   = args.firstVertex,
			                   .first_instance = args.firstInstance,
			                   .offset_source  = DrawOffsetSource::IndirectArgs});
			GetScheduler().RecordedWork();
			continue;
		}

		const auto& args = *reinterpret_cast<const vk::DrawIndexedIndirectCommand*>(addr);
		PatchIndirectDrawOffsets(*this, registers, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);
		executor.DrawIndex(m_submit_id, CurrentBuffer(),
		                   {.index_count         = std::min(args.indexCount, max_indices),
		                    .index_addr          = IndexAddress(args.firstIndex),
		                    .instance_count      = args.instanceCount,
		                    .index_type_and_size = m_index_type_and_size,
		                    .base_vertex         = args.vertexOffset,
		                    .first_instance      = args.firstInstance,
		                    .offset_source       = DrawOffsetSource::IndirectArgs});
		GetScheduler().RecordedWork();
	}
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	const Common::ThreadSampler::PacketScope sample_class(Common::ThreadSampler::ClassDispatch);
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchDirect(m_submit_id, CurrentBuffer(), thread_group_x,
	                                              thread_group_y, thread_group_z, mode,
	                                              IsAsyncComputeQueue());
	GetScheduler().RecordedWork();
}

void TraceGuestRead(const char* what, uint64_t address, const GuestRead& read,
                    const uint32_t* dwords, uint32_t count) {
	static const int limit = [] {
		const char* value = std::getenv("KYTY_TRACE_CP_READS");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	static std::atomic_int printed = 0;
	// Reads of untracked memory never wait for the GPU, so they are not worth a line.
	if (limit <= 0 || read.state == GuestReadState::Untracked ||
	    printed.fetch_add(1, std::memory_order_relaxed) >= limit) {
		return;
	}
	static constexpr std::array STATES {"untracked", "gpu-page", "gpu-dirty"};
	char                        word[16];
	std::string text = std::string("cp read ") + what + " " + std::to_string(count) + " dwords, " +
	                   STATES[static_cast<size_t>(read.state)] + (read.served ? " (backing)" : "") +
	                   ":";
	std::snprintf(word, sizeof(word), " @%" PRIx64, address);
	text += word;
	for (uint32_t i = 0; i < count && i < 64; i++) {
		std::snprintf(word, sizeof(word), " %08" PRIx32, dwords[i]);
		text += word;
	}
	std::printf("%s\n", text.c_str());
}

void CommandProcessor::PushGpuMarker(std::string_view name) {
	auto& scheduler = GetScheduler();
	if (!scheduler.Active() || m_gpu_markers.size() >= 64) {
		return;
	}
	m_gpu_markers.emplace_back(scheduler.BeginGpuMarker(), std::string(name));
}

void CommandProcessor::PopGpuMarker() {
	if (m_gpu_markers.empty()) {
		return;
	}
	auto [scope, name] = std::move(m_gpu_markers.back());
	m_gpu_markers.pop_back();
	GetScheduler().EndGpuMarker(scope, name);
}

GuestRead CommandProcessor::ReadGuestMemory(uint64_t address, void* data, uint64_t size,
                                            GuestReadSite site) {
	using Common::DebugCounters::Counter;
	const bool shregs  = site == GuestReadSite::IndirectShRegs;
	// KYTY_CX_REGS_CLEAN: SET_CONTEXT_REG_INDIRECT tables go through the same tests in the same
	// order. Their handler counts the tracked ones from the result (CxRegsCleanCounters), so the
	// panel's counters stay those of the other two sites and an untracked table, the common
	// case of a packet that runs about 120k times per second in a fight, counts nowhere.
	const bool cxregs  = site == GuestReadSite::IndirectCxRegs;
	auto&      buffers = m_renderer.GetBufferCache();
	if (!cxregs) {
		Common::DebugCounters::Add(shregs ? Counter::ShRegTableReads : Counter::DispatchArgReads);
	}
	if (!buffers.IsRegionGpuModified(address, size)) {
		return {};
	}
	if (buffers.HasGpuDirtyBytes(address, size)) {
		if (!cxregs) {
			Common::DebugCounters::Add(shregs ? Counter::ShRegTableReadsDirty
			                                  : Counter::DispatchArgReadsDirty);
		}
		m_renderer.TraceDirtyRead(cxregs ? "cx regs" : shregs ? "sh regs" : "dispatch args",
		                          address);
		return {.state = GuestReadState::GpuDirty};
	}
	if (!cxregs) {
		Common::DebugCounters::Add(shregs ? Counter::ShRegTableReadsClean
		                                  : Counter::DispatchArgReadsClean);
	}
	// The three conditions in the order and with the short-circuit they had as one test; the
	// second one is reported to the caller.
	if (!Common::AbSwitch::Enabled(Common::AbSwitch::CP_READ_BACKING)) {
		return {.state = GuestReadState::TrackedClean};
	}
	if (m_renderer.GetTextureCache().HasPendingBackingPublish()) {
		return {.state = GuestReadState::TrackedClean, .publish_pending = true};
	}
	if (!LibKernel::Memory::TryReadBacking(address, data, size)) {
		return {.state = GuestReadState::TrackedClean};
	}
	if (!cxregs) {
		Common::DebugCounters::Add(Counter::CpReadsFromBacking);
	}
	return {.state = GuestReadState::TrackedClean, .served = true};
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	const Common::ThreadSampler::PacketScope sample_class(Common::ThreadSampler::ClassDispatch);
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	if ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		vk::DispatchIndirectCommand args {};
		const auto                  read =
		    ReadGuestMemory(args_addr, &args, sizeof(args), GuestReadSite::DispatchArgs);
		// KYTY_DISPATCH_DIMS_GPU: the arguments are GPU-written and not downloaded, so reading
		// them here waits for the GPU. Dispatch from GPU memory instead; a fallback recorded
		// nothing and goes on below, unchanged. Arguments the CPU holds never come here.
		bool verify = false;
		if (read.state == GuestReadState::GpuDirty && Common::DispatchDims::Active()) [[unlikely]] {
			auto& executor = m_renderer.GetRenderExecutor();
			m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
			const auto outcome = executor.DispatchIndirectThreads(
			    m_submit_id, CurrentBuffer(), args_addr, mode, IsAsyncComputeQueue());
			if (!Common::DispatchDims::IsFallback(outcome)) {
				GetScheduler().RecordedWork();
				// verify: read the arguments the old way now, and compare.
				verify = executor.DispatchDimsVerifyPending();
				if (!verify) {
					return;
				}
			}
		}
		vk::DispatchIndirectCommand before {};
		const bool                  compare = read.state == GuestReadState::GpuDirty &&
		                     LibKernel::Memory::TryReadBacking(args_addr, &before, sizeof(before));
		if (!read.served) {
			// perf.csv dargs_waits / dargs_wait_ms: the time of this read where the GPU has
			// modified the arguments' pages, a wait from 20 us on (as rb_waits_own counts).
			const bool timed = read.state != GuestReadState::Untracked;
			const auto start = timed ? std::chrono::steady_clock::now()
			                         : std::chrono::steady_clock::time_point {};
			LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
			if (timed) {
				const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				                    std::chrono::steady_clock::now() - start)
				                    .count();
				Common::DebugCounters::Add(Common::DebugCounters::Counter::DispatchArgWaitNs,
				                           static_cast<uint64_t>(ns));
				if (ns >= 20'000) {
					Common::DebugCounters::Add(Common::DebugCounters::Counter::DispatchArgWaits);
				}
			}
		}
		if (compare) {
			Common::DebugCounters::Add(std::memcmp(&args, &before, sizeof(args)) == 0
			                               ? Common::DebugCounters::Counter::DirtyReadsUnchanged
			                               : Common::DebugCounters::Counter::DirtyReadsChanged);
		}
		TraceGuestRead("dispatch args", args_addr, read, &args.x, 3);
		if (verify) {
			m_renderer.GetRenderExecutor().VerifyDispatchDims(
			    std::span<const uint32_t, 3> {&args.x, 3});
			return;
		}
		DispatchDirect(args.x, args.y, args.z, mode);
		return;
	}
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchIndirect(m_submit_id, CurrentBuffer(), args_addr, mode,
	                                                IsAsyncComputeQueue());
	GetScheduler().RecordedWork();
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	const Common::ThreadSampler::PacketScope sample_class(Common::ThreadSampler::ClassOtherDraw);
	const ShadowRate::DrawTimer shadow_time;
	CountDraw();
	if (args.instance_count == 0) {
		args.instance_count = NumInstances();
	}
	m_renderer.GetRenderExecutor().DrawAuto(m_submit_id, CurrentBuffer(), args);
	GetScheduler().RecordedWork();
}

// A wait that began at `start` (WaitStart) is over: its time goes to `duration`.
static void EndDisplayWait(uint64_t& start, Common::DebugCounters::Counter duration) {
	if (start != 0) [[unlikely]] {
		const auto now =
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                              std::chrono::steady_clock::now().time_since_epoch())
		                              .count());
		Common::DebugCounters::Add(duration, now > start ? now - start : 0);
		start = 0;
	}
}

// True for the first failed check of a wait (the packet runs again until it passes).
static bool BeginDisplayWait(uint64_t& start) {
	if (start != 0) {
		return false;
	}
	start = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                  std::chrono::steady_clock::now().time_since_epoch())
	                                  .count()) |
	        1u;
	return true;
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	using Common::DebugCounters::Counter;
	BufferFlush();

	// Only this guest queue waits; independent compute and host command work can progress.
	if (!m_renderer.GetVideoOut().IsSafeForRendering(label)) {
		Common::FrameTrace::Note(Common::FrameTrace::Event::DisplayWait);
		Common::DebugCounters::Add(Counter::FlipWaits);
		if (BeginDisplayWait(m_flip_done_wait_start)) {
			Common::DebugCounters::Add(Counter::FlipDoneChecks);
			Common::DebugCounters::Add(Counter::FlipDoneWaits);
		}
		SuspendPm4();
		return;
	}
	if (m_flip_done_wait_start == 0) {
		Common::DebugCounters::Add(Counter::FlipDoneChecks);
	}
	EndDisplayWait(m_flip_done_wait_start, Counter::FlipDoneWaitNs);
}

bool CommandProcessor::FlipSlotFree(int handle) {
	using Common::DebugCounters::Counter;
	if (m_renderer.GetVideoOut().HasFlipSlot(handle)) [[likely]] {
		EndDisplayWait(m_flip_slot_wait_start, Counter::FlipSlotWaitNs);
		return true;
	}
	// KYTY_FLIP_EVENT_EARLY: the title no longer waits for presents, so the wait for the GPU is
	// here. As in WaitFlipDone only this queue waits, and what it recorded goes to the GPU first.
	if (BeginDisplayWait(m_flip_slot_wait_start)) {
		BufferFlush();
		Common::FrameTrace::Note(Common::FrameTrace::Event::DisplayWait, 1);
		Common::DebugCounters::Add(Counter::FlipSlotWaits);
	}
	SuspendPm4();
	return false;
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	// QueuedInterrupt: kNone, kOnly, kAfterWriteConfirm, kDataAfterWriteConfirm, kSendIntCtx.
	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	// kSendIntCtx has no label, and kOnly writes none on graphics queues.
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	// An end-of-pipe event follows all earlier work of the queue.
	m_renderer.GetRenderExecutor().GuestFlush();
	// A GL2 writeback makes GPU writes CPU-visible even without a signal.
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		return;
	}

	// Dumped occlusion counters are written before any end-of-pipe signal reaches the guest.
	// A shader may read them, or the label, through their address.
	if (m_renderer.GetOcclusionQueries().Publish()) {
		m_renderer.RequestBdaSync();
	}
	if (address != nullptr) {
		m_renderer.RequestBdaSync(reinterpret_cast<uint64_t>(address), sizeof(uint64_t));
	}

	// A label beside GPU-written bytes goes to the backing store and, in command order, to the
	// cached copy, so they are not downloaded.
	// Other labels go through the guest mapping: its fault keeps a clean cached copy current and
	// downloads GPU-written bytes under the label before the store.
	// With A/B bit LABEL_IN_ORDER, a label over GPU-written bytes replaces them in command order
	// instead of downloading them first.
	const auto write_label = [this, address](const void* value, uint64_t size) {
		using Common::DebugCounters::Counter;
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		auto&      buffers = m_renderer.GetBufferCache();
		const bool tracked =
		    GuestRange {vaddr, size}.Valid() && buffers.IsRegionGpuModified(vaddr, size);
		const bool dirty = tracked && buffers.HasGpuDirtyBytes(vaddr, size);
		Common::DebugCounters::Add(Counter::LabelWrites);
		if (tracked) {
			Common::DebugCounters::Add(dirty ? Counter::LabelWritesDirty
			                                 : Counter::LabelWritesClean);
		}
		const bool notes = CommandScheduler::GdsStallNotesEnabled();
		const auto note  = [&](BufferCache::LabelNote::Path path) {
			if (notes) [[unlikely]] {
				BufferCache::LabelNote label {.vaddr = vaddr, .size = size, .submit = GetSubmitId(),
				                              .path = path};
				std::memcpy(&label.value, value, std::min<uint64_t>(size, sizeof(label.value)));
				buffers.NoteLabel(label);
			}
		};
		if (dirty && Common::AbSwitch::Enabled(Common::AbSwitch::LABEL_IN_ORDER) &&
		    buffers.WriteLabelInOrder(vaddr, value, size)) {
			Common::DebugCounters::Add(Counter::LabelWritesInOrder);
			note(BufferCache::LabelNote::Path::DirtyInOrder);
			return;
		}
		// 2026-12-03: a label beside GPU-written bytes also replaces its bytes in the cached copy,
		// in command order. The GPU can read the label after this packet: UFC 6 resets a GDS
		// counter slot with one and restores GDS from it with DMA_DATA. Stored in guest memory
		// only, the cached copy kept the slot's old bytes, and the restored counter became an
		// indirect instance count in the millions. KYTY_LABEL_BESIDE_BACKING_ONLY=1 restores the
		// guest-memory-only store for comparisons.
		static const bool beside_backing_only = [] {
			const char* env = std::getenv("KYTY_LABEL_BESIDE_BACKING_ONLY");
			return env != nullptr && env[0] == '1';
		}();
		if (tracked && !dirty && !beside_backing_only) {
			if (buffers.WriteLabelInOrder(vaddr, value, size)) {
				note(BufferCache::LabelNote::Path::BesideInOrder);
			} else {
				// Its fault downloads the page's GPU-written bytes and makes the page CPU-written.
				// (KYTY_CP_WRITE_NOFAULT: the scope makes the fault's handler call itself.)
				const CpWriteScope store(m_renderer, vaddr, size);
				std::memcpy(address, value, size);
				note(BufferCache::LabelNote::Path::Mapping);
			}
			return;
		}
		if (!tracked || dirty || m_renderer.GetTextureCache().HasPendingBackingPublish() ||
		    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			const CpWriteScope store(m_renderer, vaddr, size);
			std::memcpy(address, value, size);
			note(BufferCache::LabelNote::Path::Mapping);
		} else {
			note(BufferCache::LabelNote::Path::BackingOnly);
		}
	};
	// EndOfPipeData: kNone, kImmediate32b, kImmediate64b, kRefClk; 5 reads GDS.
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			break;
		}
		case 3: data = Sync::ReadReferenceClock(); [[fallthrough]];
		case 2: write_label(&data, sizeof(data)); break;
		case 5: {
			m_renderer.RequestBdaSync();
			// GDS remains mapped even when guest buffers use staging. Make its writes visible
			// to the CPU here instead of relying on the BAR path's blanket submit barrier.
			auto& command = GetScheduler().Current();
			command.EndRendering();
			vk::BufferMemoryBarrier barrier {};
			barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
			barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
			barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.buffer = m_renderer.GetBufferCache().GetGdsBuffer()->Handle();
			barrier.offset = 0;
			barrier.size = VK_WHOLE_SIZE;
			command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
			                                 vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
			                                 1, &barrier, 0, nullptr);
			GetScheduler().Finish();
			const auto         gds = static_cast<uint32_t>(data);
			const CpWriteScope store(m_renderer, reinterpret_cast<uint64_t>(address),
			                         uint64_t {gds >> 16u} * sizeof(uint32_t));
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}

	// GuestGpu::Process's end-of-slice flush submits the work this interrupt waits on. With
	// EOP_IRQ_AT_CP the interrupt is raised here instead: the guest's reads of GPU-written bytes
	// still wait on their write ticks, so the earlier wake-up cannot expose stale memory.
	if (interrupt) {
		if (Common::AbSwitch::Enabled(Common::AbSwitch::EOP_IRQ_AT_CP)) {
			Common::FrameTrace::Note(Common::FrameTrace::Event::EopInterrupt,
			                         static_cast<uint64_t>(m_interrupt_event_id), interrupt_context_id);
			m_renderer.TriggerInterrupt(m_interrupt_event_id, interrupt_context_id);
		} else {
			// TriggerInterrupt copies the registrations and posts kernel events: no guest memory.
			GetScheduler().DeferHostPriorityOperation(
			    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id] {
				    renderer.TriggerInterrupt(event_id, interrupt_context_id);
			    });
		}
	}
}

void CommandProcessor::WriteBackImages() {
	// GPU-written images are copied back without holding any signal: a held signal exposes the host
	// GPU's speed. Guest accesses to them wait for the copies.
	if (m_renderer.GetTextureCache().WriteBackImages()) {
		GetScheduler().Flush();
	}
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	// Partial flushes and cache writebacks only order GPU work, which the renderer's resource
	// barriers already order, unless AbSwitch GUEST_BARRIERS leaves that ordering to the guest.
	switch (event_type) {
		// CsPartialFlush, GsPartialFlush, PsPartialFlush.
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010: m_renderer.GetRenderExecutor().GuestFlush(); break;
		// CbDbDataWritebackInvalidate, CbDataWritebackInvalidate, DbDataWritebackInvalidate,
		// DbMetadataWritebackInvalidate, CbMetadataWritebackInvalidate.
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			if (auto& queries = m_renderer.GetOcclusionQueries(); queries.Enabled()) {
				queries.Dump(event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			// Without host occlusion queries, publish an always-visible result. The PS5 layout
			// contains one interleaved begin/end pair per DB, and bit 63 marks a result ready.
			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			// KYTY_CP_WRITE_NOFAULT: from the first result to the last one stored.
			const CpWriteScope store(m_renderer, event_address, 31u * sizeof(uint64_t));
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	Common::ThreadSampler::NoteCpFrame(0); // KYTY_SAMPLE_FRAMES.
	if (BufferCache::CountTraceEnabled()) [[unlikely]] {
		m_renderer.GetBufferCache().NoteTraceFlip();
	}
	if (DrawPassStats::Active()) [[unlikely]] {
		DrawPassStats::NoteFlip();
	}
	if (Common::FlipStats::Active()) [[unlikely]] {
		NoteFlipStats(0);
	}
	if (Common::AbTrial::Active()) [[unlikely]] {
		Common::AbTrial::OnFlip(); // KYTY_AB_TRIAL: the block schedule, after this flip's row.
	}
	if (ShadowRate::Active()) [[unlikely]] {
		ShadowRate::NoteFlip();
	}
	if (TextureCache::RefreshCensusActive()) [[unlikely]] {
		m_renderer.GetTextureCache().NoteRefreshCensusFlip(); // KYTY_REFRESH_CENSUS
	}
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}
	if (m_renderer.GetOcclusionQueries().Publish()) {
		m_renderer.RequestBdaSync(); // A shader may read the counters through their address.
	}

	auto& command = CurrentBuffer();
	auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
	// CompleteFlip marks the request ready in the flip queue (FlipQueue::Complete): host state
	// only, no guest memory (KYTY_UNMAP_RANGED: an unmap does not wait for it).
	GetScheduler().DeferHostPriorityOperation(
	    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); });
	GetScheduler().Flush();
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	Common::ThreadSampler::NoteCpFrame(1); // KYTY_SAMPLE_FRAMES.
	if (BufferCache::CountTraceEnabled()) [[unlikely]] {
		m_renderer.GetBufferCache().NoteTraceFlip();
	}
	if (DrawPassStats::Active()) [[unlikely]] {
		DrawPassStats::NoteFlip();
	}
	if (Common::FlipStats::Active()) [[unlikely]] {
		NoteFlipStats(1);
	}
	if (Common::AbTrial::Active()) [[unlikely]] {
		Common::AbTrial::OnFlip();
	}
	if (ShadowRate::Active()) [[unlikely]] {
		ShadowRate::NoteFlip();
	}
	if (TextureCache::RefreshCensusActive()) [[unlikely]] {
		m_renderer.GetTextureCache().NoteRefreshCensusFlip(); // KYTY_REFRESH_CENSUS
	}
	auto& command = CurrentBuffer();
	m_renderer.GetVideoOut().PrepareFlip(request_id, command);
	GetScheduler().DeferHostPriorityOperation(
	    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); });
	GetScheduler().Flush();
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_state != nullptr;
}

} // namespace Libs::Graphics
