#include "graphics/host_gpu/renderer/renderContext.h"
#include "common/profiler.h"

#include "common/abSwitch.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/command_processor/uconfigReadbackProbe.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/faultAhead.h"
#include "graphics/presentation/videoOut.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>

namespace Libs::Graphics {

namespace {
// KYTY_UNMAP_TRACE=1 (diagnostic, 2026-11-21): each guest unmap or fixed remap that drains the GPU
// (Finish on the GPU thread) because a cache holds the range: address, size, which cache, wait
// time; plus a summary every 5 s. 4K T-Mobile fights showed ~1.3 such drains per frame.
// With KYTY_UNMAP_TARGETED or its verify mode each line also says how the unmap waited: mode=F
// full drain, T targeted wait, S no wait needed; behind = current tick - waited tick after the
// wait was chosen (0: the open command buffer was submitted for it, -1: no tick; always 0 for F).
// dirty=1: the range held GPU-written buffer bytes, which the invalidation downloads after a wait
// for their own write tick (that wait is not in wait_us).
struct UnmapTrace {
	bool enabled = [] {
		const char* value = std::getenv("KYTY_UNMAP_TRACE");
		return value != nullptr && *value == '1';
	}();
	std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
	uint64_t waits = 0, bytes = 0, wait_ns = 0, in_buffers = 0, in_textures = 0, lines = 0;
	uint64_t targeted = 0, skipped = 0, submitted = 0, dirty = 0;

	void Note(char mode, uint64_t vaddr, uint64_t size, bool buffers, bool textures,
	          bool gpu_dirty, int64_t behind, uint64_t ns) {
		waits++;
		bytes += size;
		wait_ns += ns;
		in_buffers += buffers ? 1 : 0;
		in_textures += textures ? 1 : 0;
		targeted += mode != 'F' ? 1 : 0;
		skipped += mode == 'S' ? 1 : 0;
		submitted += mode == 'T' && behind == 0 ? 1 : 0;
		dirty += gpu_dirty ? 1 : 0;
		if (lines < 400) {
			lines++;
			std::printf("unmap-wait: addr=0x%" PRIx64 " size=0x%" PRIx64
			            " buffers=%d textures=%d wait_us=%.0f mode=%c behind=%" PRId64
			            " dirty=%d\n",
			            vaddr, size, buffers ? 1 : 0, textures ? 1 : 0,
			            static_cast<double>(ns) / 1e3, mode, behind, gpu_dirty ? 1 : 0);
		}
		const auto now = std::chrono::steady_clock::now();
		if (now - window >= std::chrono::seconds(5)) {
			std::printf("unmap-wait-summary: waits=%" PRIu64 " MiB=%.1f wait_ms=%.1f buffers=%" PRIu64
			            " textures=%" PRIu64 " targeted=%" PRIu64 " skipped=%" PRIu64
			            " submitted=%" PRIu64 " dirty=%" PRIu64 "\n",
			            waits, static_cast<double>(bytes) / (1024.0 * 1024.0),
			            static_cast<double>(wait_ns) / 1e6, in_buffers, in_textures, targeted,
			            skipped, submitted, dirty);
			std::fflush(stdout);
			window = now;
			waits = bytes = wait_ns = in_buffers = in_textures = 0;
			targeted = skipped = submitted = dirty = 0;
		}
	}
};

UnmapTrace& GetUnmapTrace() {
	static UnmapTrace trace;
	return trace;
}

// KYTY_UNMAP_TARGETED (2026-11-21, experiment, default off): an unmap over a cached range waits
// only for what can still write the range's guest memory, instead of draining the GPU (Finish).
// Cached buffers and images are separate Vulkan allocations; the GPU never reads or writes guest
// pages. GPU results reach guest memory only through synchronous downloads, which wait for their
// own write ticks, and through priority operations (image downloads, the buffer collector's
// downloads), which name their guest range (DeferPriorityOperation). The unmap waits for the
// newest of those overlapping the range and of callbacks without a declared range (submitting
// the open command buffer if it is that tick). Images the unmap frees are destroyed by tick
// (DeferOperation), buffers stay allocated; in-flight GPU work only uses those allocations.
//   KYTY_UNMAP_TARGETED=1 on, =ab on while AbSwitch bit 39 is set (same-process A/B; bit 39 is
//   RECORD_BINDINGS_PAYLOAD, which no code reads, and KYTY_VBLANK_ALT, which must stay unset).
//   KYTY_UNMAP_TARGETED_RULE=use: also wait for the newest GPU use of the range's cache objects
//   (buffer bindings, uploads, copies, BDA programs; any image counts as the open command buffer).
//   KYTY_VERIFY_UNMAP_TARGETED=1: computes the targeted tick, still drains fully, counts the cases
//   the targeted rule would not have waited for although the GPU had not finished work on the
//   range's cache objects, and exits on a guest publication the rule cannot see.
struct UnmapTargetedConfig {
	int  mode     = 0; // 0 off, 1 on, 2 AbSwitch bit 39
	bool verify   = false;
	bool use_rule = false;
};

constexpr uint32_t UNMAP_TARGETED_AB_BIT = 39;

const UnmapTargetedConfig& GetUnmapTargetedConfig() {
	static const UnmapTargetedConfig config = [] {
		UnmapTargetedConfig result;
		if (const char* value = std::getenv("KYTY_UNMAP_TARGETED"); value != nullptr) {
			result.mode = std::strcmp(value, "ab") == 0 ? 2 : (std::atoi(value) != 0 ? 1 : 0);
		}
		const char* verify = std::getenv("KYTY_VERIFY_UNMAP_TARGETED");
		result.verify      = verify != nullptr && *verify == '1';
		const char* rule   = std::getenv("KYTY_UNMAP_TARGETED_RULE");
		result.use_rule    = rule != nullptr && std::strcmp(rule, "use") == 0;
		if (result.mode != 0 || result.verify) {
			std::printf("GPU: unmap wait: targeted=%s rule=%s verify=%d\n",
			            result.mode == 2   ? "ab (AbSwitch bit 39)"
			            : result.mode == 1 ? "on"
			                               : "off",
			            result.use_rule ? "use" : "publication", result.verify ? 1 : 0);
			std::fflush(stdout);
		}
		return result;
	}();
	return config;
}

// KYTY_VERIFY_UNMAP_TARGETED counters, printed every 5 s (GPU thread only).
// checked: unmaps that drained. publication: a publication into the range was pending
// (publication_busy: its tick had not completed; publication_open: it was the open command
// buffer). buffer_inflight: the GPU had not finished recorded work on a cache buffer of the range
// newer than the targeted tick (safe by the memory model; rule=use waits for it). images: the range
// held images, whose GPU uses are not tracked (images_busy: the GPU had not finished the
// submitted work). gpu_dirty: the range held GPU-written buffer bytes, which the invalidation
// downloads after waiting for their own write tick, in either mode. dirty_after: GPU-dirty buffer bytes left in the range after its invalidation
// (either mode; a later download would write the unmapped range).
struct UnmapVerify {
	std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
	uint64_t checked = 0, publication = 0, publication_busy = 0, publication_open = 0;
	uint64_t buffer_inflight = 0, images = 0, images_busy = 0, gpu_dirty = 0, dirty_after = 0;

	void MaybePrint() {
		const auto now = std::chrono::steady_clock::now();
		if (now - window < std::chrono::seconds(5)) {
			return;
		}
		std::printf("unmap-verify: checked=%" PRIu64 " publication=%" PRIu64
		            " publication_busy=%" PRIu64 " publication_open=%" PRIu64
		            " buffer_inflight=%" PRIu64 " images=%" PRIu64 " images_busy=%" PRIu64
		            " gpu_dirty=%" PRIu64 " dirty_after=%" PRIu64 " unsafe=0\n",
		            checked, publication, publication_busy, publication_open, buffer_inflight,
		            images, images_busy, gpu_dirty, dirty_after);
		std::fflush(stdout);
		window = now;
		checked = publication = publication_busy = publication_open = 0;
		buffer_inflight = images = images_busy = gpu_dirty = dirty_after = 0;
	}
};

UnmapVerify& GetUnmapVerify() {
	static UnmapVerify verify;
	return verify;
}

// The newest tick of a publication into the range or an untagged priority callback; with
// `host_only` false (KYTY_UNMAP_RANGED) without the callbacks declared to touch no guest memory.
uint64_t UnmapPriorityTick(CommandScheduler& scheduler, TextureCache& textures, uint64_t vaddr,
                          uint64_t size, bool host_only = true) {
	// Storage write-backs are image publications too; the fault path lists them separately.
	return std::max(scheduler.NewestUnmapPriorityTick(vaddr, size, host_only),
	                textures.WriteBackTick(vaddr, size));
}

// KYTY_UNMAP_RANGED and KYTY_UNMAP_DISCARD: process totals (RenderContext::GetUnmapTotals) and,
// for KYTY_UNMAP_RANGED=verify, the unmap whose drain is running: its range and the tick the
// rule would have waited for (0 = none). UnmapRangedWatch reads it on the threads that run
// deferred operations.
struct UnmapPackageState {
	std::atomic<uint64_t> commands {0}, ranged_skips {0}, ranged_waits {0};
	std::atomic<uint64_t> verify_checked {0}, verify_skips {0}, verify_waits {0}, verify_writes {0};
	std::atomic<uint64_t> verify_skip_ns {0};
	std::atomic<bool>     armed {false};
	std::atomic<uint64_t> begin {0}, end {0}, target {0};
	std::chrono::steady_clock::time_point line = std::chrono::steady_clock::now();
	uint64_t line_checked = 0;
};

UnmapPackageState& GetUnmapPackageState() {
	static UnmapPackageState state;
	return state;
}

// KYTY_UNMAP_RANGED=verify, called before every write through the guest backing. Inside the
// drain of an unmap, an operation that the rule would not have waited for must not write the
// unmapped range: a normal deferred operation (the rule waits for none), or a priority operation
// queued after the tick the rule waits for. The unmap's own downloads run outside any deferred
// operation and are not looked at.
void UnmapRangedWatch(uint64_t vaddr, uint64_t size) noexcept {
	auto& state = GetUnmapPackageState();
	if (!state.armed.load(std::memory_order_acquire) || !CommandScheduler::InDeferredOperation()) {
		return;
	}
	state.verify_writes.fetch_add(1, std::memory_order_relaxed);
	const auto begin     = state.begin.load(std::memory_order_relaxed);
	const auto end       = state.end.load(std::memory_order_relaxed);
	const auto target    = state.target.load(std::memory_order_relaxed);
	const auto operation = CommandScheduler::CurrentOperation();
	if (vaddr < end && begin < vaddr + size && (!operation.priority || operation.tick > target)) {
		EXIT("unmap-ranged-verify: UNSAFE: a %s operation of tick %" PRIu64
		     " (declared range 0x%" PRIx64 "-0x%" PRIx64 ") writes guest memory 0x%016" PRIx64
		     "+0x%" PRIx64 " inside the unmap of 0x%016" PRIx64 "-0x%016" PRIx64
		     ", which KYTY_UNMAP_RANGED would only have held until tick %" PRIu64 "\n",
		     operation.priority ? "priority" : "deferred", operation.tick, operation.guest_begin,
		     operation.guest_end, vaddr, size, begin, end, target);
	}
}

// KYTY_UNMAP_RANGED=verify: one line every 5 s (GPU thread), and its totals.
void PrintUnmapRangedVerify(UnmapPackageState& state, bool force) {
	const auto now = std::chrono::steady_clock::now();
	const auto checked = state.verify_checked.load(std::memory_order_relaxed);
	if (!force && (now - state.line < std::chrono::seconds(5) || checked == state.line_checked)) {
		return;
	}
	state.line         = now;
	state.line_checked = checked;
	std::printf("unmap-ranged-verify: checked=%" PRIu64 " would_skip=%" PRIu64 " would_wait=%" PRIu64
	            " skip_wait_ms=%.1f writes_in_drains=%" PRIu64 " unsafe=0\n",
	            checked, state.verify_skips.load(std::memory_order_relaxed),
	            state.verify_waits.load(std::memory_order_relaxed),
	            static_cast<double>(state.verify_skip_ns.load(std::memory_order_relaxed)) / 1e6,
	            state.verify_writes.load(std::memory_order_relaxed));
	std::fflush(stdout);
}

// KYTY_UNMAP_TARGETED_RULE=use: the newest tick of recorded GPU work that may use the range's
// cache objects. Image uses are not tracked: any image counts as the open command buffer.
uint64_t UseTick(CommandScheduler& scheduler, BufferCache& buffers, uint64_t vaddr, uint64_t size,
                 bool in_textures) {
	return std::max(buffers.NewestUseTick(vaddr, size),
	                in_textures ? scheduler.CurrentTick() : uint64_t {0});
}

// KYTY_VERIFY_UNMAP_TARGETED, before the full drain.
void VerifyTargetedUnmap(CommandScheduler& scheduler, BufferCache& buffers, TextureCache& textures,
                         uint64_t vaddr, uint64_t size, bool in_textures, bool gpu_dirty) {
	auto&      verify  = GetUnmapVerify();
	const auto current = scheduler.CurrentTick();
	verify.checked++;
	verify.gpu_dirty += gpu_dirty ? 1 : 0;
	// Read the tagged count first: a finishing image publication lowers the image counter before
	// it leaves the tagged list, never after, and only this thread queues new ones.
	const auto tagged     = scheduler.PendingGuestPublications();
	const auto publishes  = textures.PendingBackingPublishes();
	const auto tagged_pub = scheduler.NewestGuestPublicationTick(vaddr, size);
	const auto write_back = textures.WriteBackTick(vaddr, size);
	if (publishes > tagged) {
		EXIT("unmap-verify: UNSAFE: %u image downloads still publish into guest memory but only "
		     "%" PRIu64 " priority operations name a guest range (unmap addr=0x%016" PRIx64
		     " size=0x%" PRIx64 ")\n",
		     publishes, tagged, vaddr, size);
	}
	if (write_back > tagged_pub) {
		EXIT("unmap-verify: UNSAFE: a storage write-back over the range (tick %" PRIu64
		     ") has no tagged publication (newest tagged %" PRIu64 "), unmap addr=0x%016" PRIx64
		     " size=0x%" PRIx64 "\n",
		     write_back, tagged_pub, vaddr, size);
	}
	const auto& config      = GetUnmapTargetedConfig();
	const auto  publication = std::max(tagged_pub, write_back);
	const auto  buffer_use  = buffers.NewestUseTick(vaddr, size);
	const auto priority = UnmapPriorityTick(scheduler, textures, vaddr, size);
	const auto target = config.use_rule
	                        ? std::max(priority, UseTick(scheduler, buffers, vaddr, size, in_textures))
	                        : priority;
	if (publication != 0) {
		verify.publication++;
		verify.publication_busy += scheduler.IsFree(publication) ? 0 : 1;
		verify.publication_open += publication >= current ? 1 : 0;
	}
	if (buffer_use > target && !scheduler.IsFree(buffer_use)) {
		verify.buffer_inflight++;
	}
	if (in_textures) {
		verify.images++;
		verify.images_busy += current > 1 && !scheduler.IsFree(current - 1) ? 1 : 0;
	}
	verify.MaybePrint();
}

int64_t TicksBehind(CommandScheduler& scheduler, uint64_t tick) {
	return tick == 0 ? -1 : static_cast<int64_t>(scheduler.CurrentTick() - tick);
}

uint64_t ElapsedNs(std::chrono::steady_clock::time_point start) {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now() - start)
	                                 .count());
}

// Before an unmap's caches drop the range (GPU thread, scheduler active). `ranged`: 0, or
// RenderContext::UNMAP_ON (KYTY_UNMAP_RANGED on, or its carrier bit set) or UNMAP_VERIFY.
void WaitForUnmap(CommandScheduler& scheduler, BufferCache& buffers, TextureCache& textures,
                  uint64_t vaddr, uint64_t size, uint8_t ranged) {
	const auto& config      = GetUnmapTargetedConfig();
	auto&       trace       = GetUnmapTrace();
	const bool  in_buffers  = buffers.IsRegionRegistered(vaddr, size);
	const bool  in_textures = textures.IsRegionRegistered(vaddr, size);
	const bool  registered  = in_buffers || in_textures;
	// Before the invalidation downloads them (trace and verify only).
	const bool gpu_dirty =
	    (trace.enabled || config.verify) && in_buffers && buffers.HasGpuDirtyBytes(vaddr, size);
	const bool ranged_on     = ranged == RenderContext::UNMAP_ON;
	const bool ranged_verify = ranged == RenderContext::UNMAP_VERIFY;
	const bool targeted =
	    ranged_on || (!ranged_verify && !config.verify &&
	                  (config.mode == 1 ||
	                   (config.mode == 2 && Common::AbSwitch::Enabled(UNMAP_TARGETED_AB_BIT))));
	if (!targeted) {
		// Check cache ownership on the GPU thread. Guest-memory callbacks can still access a
		// range with no cached data, so they must finish before it is unmapped.
		if (!registered && !scheduler.HasPendingPriorityOperations()) {
			return;
		}
		if (!registered) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapWaitsUnregistered);
		}
		if (config.verify) [[unlikely]] {
			VerifyTargetedUnmap(scheduler, buffers, textures, vaddr, size, in_textures,
			                    gpu_dirty);
		}
		// KYTY_UNMAP_RANGED=verify: what the rule would wait for, and the watch over the drain
		// (not armed when that is the open command buffer: then the rule drains as well).
		auto&    package       = GetUnmapPackageState();
		uint64_t ranged_target = 0;
		if (ranged_verify) [[unlikely]] {
			// The rule relies on every publication naming its guest range, as
			// KYTY_VERIFY_UNMAP_TARGETED checks. The tagged count is read first: a finishing
			// image publication lowers the image counter before it leaves the tagged list.
			const auto tagged     = scheduler.PendingGuestPublications();
			const auto publishes  = textures.PendingBackingPublishes();
			const auto tagged_pub = scheduler.NewestGuestPublicationTick(vaddr, size);
			const auto write_back = textures.WriteBackTick(vaddr, size);
			if (publishes > tagged) {
				EXIT("unmap-ranged-verify: UNSAFE: %u image downloads still publish into guest "
				     "memory but only %" PRIu64 " priority operations name a guest range (unmap "
				     "addr=0x%016" PRIx64 " size=0x%" PRIx64 ")\n",
				     publishes, tagged, vaddr, size);
			}
			if (write_back > tagged_pub) {
				EXIT("unmap-ranged-verify: UNSAFE: a storage write-back over the range (tick %"
				     PRIu64 ") has no tagged publication (newest tagged %" PRIu64
				     "), unmap addr=0x%016" PRIx64 " size=0x%" PRIx64 "\n",
				     write_back, tagged_pub, vaddr, size);
			}
			ranged_target = UnmapPriorityTick(scheduler, textures, vaddr, size, false);
			if (ranged_target < scheduler.CurrentTick()) {
				package.begin.store(vaddr, std::memory_order_relaxed);
				package.end.store(vaddr + size, std::memory_order_relaxed);
				package.target.store(ranged_target, std::memory_order_relaxed);
				package.armed.store(true, std::memory_order_release);
			}
		}
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::UnmapWaits,
		                                         Common::DebugCounters::Counter::UnmapWaitNs);
		const auto tick  = scheduler.CurrentTick();
		const auto start = std::chrono::steady_clock::now();
		scheduler.Finish();
		scheduler.WaitPriorityOperations(tick);
		if (ranged_verify) [[unlikely]] {
			package.armed.store(false, std::memory_order_release);
			const auto waited = ElapsedNs(start);
			package.verify_checked.fetch_add(1, std::memory_order_relaxed);
			if (ranged_target == 0) {
				package.verify_skips.fetch_add(1, std::memory_order_relaxed);
				package.verify_skip_ns.fetch_add(waited, std::memory_order_relaxed);
				Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapRangedSkips);
				Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapRangedSkipNs,
				                           waited);
			} else {
				package.verify_waits.fetch_add(1, std::memory_order_relaxed);
			}
			PrintUnmapRangedVerify(package, false);
		}
		if (trace.enabled) {
			trace.Note('F', vaddr, size, in_buffers, in_textures, gpu_dirty, 0, ElapsedNs(start));
		}
		return;
	}
	auto target = UnmapPriorityTick(scheduler, textures, vaddr, size, !ranged_on);
	if (config.use_rule) {
		target = std::max(target, UseTick(scheduler, buffers, vaddr, size, in_textures));
	}
	if (target == 0) {
		// The full drain would have waited here: a cache holds the range, or a priority
		// operation is pending (under KYTY_UNMAP_RANGED: one that touches no guest memory).
		const bool counted = ranged_on || trace.enabled;
		if (counted && (registered || scheduler.HasPendingPriorityOperations())) {
			if (ranged_on) {
				GetUnmapPackageState().ranged_skips.fetch_add(1, std::memory_order_relaxed);
				Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapRangedSkips);
			}
			if (trace.enabled) {
				trace.Note('S', vaddr, size, in_buffers, in_textures, gpu_dirty, -1, 0);
			}
		}
		return;
	}
	if (ranged_on) {
		GetUnmapPackageState().ranged_waits.fetch_add(1, std::memory_order_relaxed);
	}
	if (!registered) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapWaitsUnregistered);
	}
	const auto behind = TicksBehind(scheduler, target);
	const auto start  = std::chrono::steady_clock::now();
	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::UnmapWaits,
		                                         Common::DebugCounters::Counter::UnmapWaitNs);
		if (target >= scheduler.CurrentTick()) {
			// The open command buffer: waiting for it is the full drain.
			scheduler.Finish();
		} else {
			scheduler.Wait(target);
		}
		scheduler.WaitPriorityOperations(target);
	}
	// All relevant callbacks were queued at the target tick or before and run in tick order.
	if (const auto left = UnmapPriorityTick(scheduler, textures, vaddr, size, !ranged_on);
	    left != 0 && left <= target) {
		EXIT("unmap: a priority callback affecting addr=0x%016" PRIx64 " size=0x%" PRIx64
		     " (tick %" PRIu64 ") is still pending after the targeted wait for tick %" PRIu64 "\n",
		     vaddr, size, left, target);
	}
	if (trace.enabled) {
		trace.Note('T', vaddr, size, in_buffers, in_textures, gpu_dirty, behind,
		           ElapsedNs(start));
	}
}

// KYTY_CP_WRITE_NOFAULT=verify: the totals line at the end of the process (defined below).
void PrintCpWriteVerifyAtExit() noexcept;
} // namespace

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store)
    : m_graphics(graphics), m_render_executor(*this), m_command_scheduler(*this, graphics),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_resolve_cache(*this), m_texture_cache(graphics, m_command_scheduler, m_page_manager,
	                                          m_buffer_cache, m_resolve_cache),
      m_image_heap(*this, m_page_manager), m_pipeline_cache(graphics, &m_image_heap, shader_store),
      m_occlusion_queries(graphics, m_command_scheduler) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	// Runs after VULKAN_HPP_DEFAULT_DISPATCHER.init(device) (vulkanWindow.cpp), and only for the
	// render scheduler: with AbSwitch RECORD_THREAD, its commands are recorded by the submit
	// thread. The present scheduler stays plain.
	m_command_scheduler.EnableRecordThread();
	const auto& unmap_config = GetUnmapTargetedConfig();
	m_buffer_cache.SetUseTracking(unmap_config.verify || unmap_config.use_rule);
	{
		// KYTY_CP_WRITE_NOFAULT, read once per process (renderContext.h).
		static const uint8_t cp_write = ParseCpWriteMode(std::getenv("KYTY_CP_WRITE_NOFAULT"));
		m_cp_write_mode               = cp_write;
		static bool identity          = false;
		if (cp_write != CP_WRITE_OFF && !std::exchange(identity, true)) {
			static constexpr const char* names[] = {"off", "on", "verify", "ab (AbSwitch bit 40)"};
			std::printf("cp-write-nofault: mode=%s\n", names[cp_write]);
			std::fflush(stdout);
			if (cp_write == CP_WRITE_VERIFY) {
				// The totals once more when the process ends by itself (exit or quick_exit; a
				// fatal exit and a process ended from outside print nothing here).
				std::atexit(PrintCpWriteVerifyAtExit);
				std::at_quick_exit(PrintCpWriteVerifyAtExit);
			}
		}
	}
	{
		// KYTY_UNMAP_RANGED, KYTY_UNMAP_DISCARD (renderContext.h), read once per process.
		static const uint8_t ranged  = ParseUnmapMode(std::getenv("KYTY_UNMAP_RANGED"));
		static const uint8_t discard = ParseUnmapMode(std::getenv("KYTY_UNMAP_DISCARD"));
		static const bool    pool    = [] {
			const char* value = std::getenv("KYTY_UNMAP_DISCARD_POOL");
			return value != nullptr && std::strcmp(value, "1") == 0;
		}();
		static bool identity = false;
		if ((ranged != UNMAP_OFF || discard != UNMAP_OFF) && !std::exchange(identity, true)) {
			static constexpr const char* names[] = {"off", "on", "verify", "ab (AbSwitch bit 51)"};
			std::printf("unmap-package: ranged=%s discard=%s (released pool memory: %s)\n",
			            names[ranged], names[discard], pool ? "dropped too" : "copied");
			std::fflush(stdout);
		}
		SetUnmapModesForTest(ranged, discard, pool);
	}
	if (graphics.ray_query_enabled) {
		m_ray_tracing = std::make_unique<RayTracing>(*this);
	}
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	m_command_scheduler.Shutdown();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
}

void RenderContext::ShutdownGpu() {
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
		m_gpu.reset();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
		m_command_scheduler.DrainPriorityOperations();
		m_video_out = nullptr;
	}
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr,
                                uint64_t fault_rip) noexcept {
	// The host reports the faulting byte, not the instruction's access width. Both caches
	// resolve its page; guessing a width can cross the end of a valid guest mapping.
	constexpr uint64_t fault_size = 1;
	if (!IsMapped(fault_vaddr, fault_size)) {
		return false;
	}
	if (GuestGpu::IsGpuThread()) {
		NoteCpFault(access, fault_vaddr);
	}
	const Common::FrameTrace::SourceScope source(access == PageFaultAccess::Write
	                                                 ? Common::FrameTrace::SourceWriteFault
	                                                 : Common::FrameTrace::SourceReadFault);
	const auto* table = UconfigReadbackProbe::current_table;
	if (access == PageFaultAccess::Read && table != nullptr && fault_vaddr >= table->address &&
	    fault_vaddr - table->address < uint64_t {table->pairs} * 8u &&
	    GuestGpu::IsGpuThread() && UconfigReadbackProbe::current_fault == nullptr) [[unlikely]] {
		struct TraceFile {
			std::FILE* file = std::fopen(UconfigReadbackProbe::OutputPath(), "w");
			uint64_t rows = 0;
			TraceFile() {
				if (file != nullptr) {
					std::fputs("unix_ms,table,pairs,fault,pair,dword_dirty,pair_dirty,table_dirty,"
					           "tracked,pending_image,writer,writer_tick,writer_begin,writer_end,"
					           "before_ok,before_offset,before_value,after_ok,after_offset,after_value,"
					           "path,image_tick,window,window_size,packed_bytes,copies,copy_writer,"
					           "copy_writer_tick,wait_tick,known_before_wait,wait_ns,fault_ns\n", file);
				}
			}
			~TraceFile() { if (file != nullptr) std::fclose(file); }
		};
		static TraceFile trace;
		if (trace.file != nullptr && trace.rows < 65536) {
			const auto relative = fault_vaddr - table->address;
			const auto pair = table->address + (relative & ~uint64_t {7});
			const auto dword = table->address + (relative & ~uint64_t {3});
			const bool tracked = m_buffer_cache.IsRegionGpuModified(fault_vaddr, fault_size);
			const bool dword_dirty = m_buffer_cache.HasGpuDirtyBytes(dword, 4);
			const bool pair_dirty = m_buffer_cache.HasGpuDirtyBytes(pair, 8);
			const bool table_dirty = m_buffer_cache.HasGpuDirtyBytes(table->address,
			                                                       uint64_t {table->pairs} * 8u);
			const bool pending_image = m_texture_cache.HasPendingBackingPublish();
			const auto writer = dword_dirty ? m_buffer_cache.NewestCoveringWrite(dword)
			                                : BufferCache::CoveringWrite {};
			uint32_t before[2] {}, after[2] {};
			const bool before_ok = LibKernel::Memory::TryReadBacking(pair, before, sizeof(before));
			const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			    std::chrono::system_clock::now().time_since_epoch()).count();
			UconfigReadbackProbe::Fault event {.address = fault_vaddr};
			UconfigReadbackProbe::current_fault = &event;
			const auto start = CommandScheduler::NowNs();
			if (WaitWriteBacks(fault_vaddr, fault_size)) {
				event.path = 'I';
			} else {
				m_buffer_cache.ReadMemory(fault_vaddr, fault_size, false, fault_rip);
			}
			const auto fault_ns = CommandScheduler::NowNs() - start;
			UconfigReadbackProbe::current_fault = nullptr;
			const bool after_ok = LibKernel::Memory::TryReadBacking(pair, after, sizeof(after));
			std::fprintf(trace.file,
			    "%" PRId64 ",%" PRIx64 ",%u,%" PRIx64 ",%" PRIx64 ",%d,%d,%d,%d,%d,"
			    "%016" PRIx64 ",%" PRIu64 ",%" PRIx64 ",%" PRIx64 ","
			    "%d,%08" PRIx32 ",%08" PRIx32 ",%d,%08" PRIx32 ",%08" PRIx32 ","
			    "%c,%" PRIu64 ",%" PRIx64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
			    "%016" PRIx64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRId64 ",%" PRId64 "\n",
			    static_cast<int64_t>(unix_ms), table->address, table->pairs, fault_vaddr, pair,
			    dword_dirty, pair_dirty, table_dirty, tracked, pending_image, writer.writer,
			    writer.tick, writer.begin, writer.end, before_ok, before[0], before[1],
			    after_ok, after[0], after[1], event.path, event.image_tick, event.window_begin,
			    event.window_size, event.copy_bytes, event.copy_count, event.copy_writer,
			    event.copy_writer_tick, event.wait_tick, event.known_before_wait, event.wait_ns,
			    fault_ns);
			if ((++trace.rows & 63u) == 0) std::fflush(trace.file);
			return true;
		}
	}
	// The access retries once the image write-backs over its page land.
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	if (access == PageFaultAccess::Write) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::FaWriteFaults);
		// Fault-ahead (KYTY_FAULT_AHEAD_KB) and the fault recording (KYTY_FAULT_RECORD), see
		// graphics/host_gpu/faultAhead.h; both off, this is the InvalidateMemory call below behind
		// one load and one predictable branch.
		if (FaultAhead::SlowPath()) [[unlikely]] {
			const auto ahead_pages = FaultAhead::ActivePages(); // 0 while the A/B bit is clear.
			const bool record      = FaultRecord::On();
			// The window stays inside the GPU mapping that holds the fault: a fault outside one
			// is refused above, so a page there must keep faulting if it is ever written. {0, 0}
			// (unmapped since the test above) allows no window.
			uint64_t clip_begin = 0;
			uint64_t clip_end   = 0;
			if (ahead_pages != 0 || record) {
				std::shared_lock lock(m_mapped_ranges_mutex);
				std::tie(clip_begin, clip_end) = m_mapped_ranges.Containing(fault_vaddr);
			}
			uint64_t flags = 0;
			uint32_t mask  = 0;
			if (record) {
				mask = m_buffer_cache.FaultWindowMask(fault_vaddr, clip_begin, clip_end, flags);
			}
			uint32_t ahead = 0;
			if (ahead_pages != 0) {
				ahead = m_buffer_cache.InvalidateWriteFault(
				    fault_vaddr, {ahead_pages, FaultAhead::Shape()}, clip_begin, clip_end);
				if (ahead != 0) {
					Common::DebugCounters::Add(Common::DebugCounters::Counter::FaAheadFaults);
					Common::DebugCounters::Add(Common::DebugCounters::Counter::FaAheadPages, ahead);
				}
			} else {
				m_buffer_cache.InvalidateMemory(fault_vaddr, fault_size);
			}
			if (record) {
				FaultRecord::Fault(fault_vaddr,
				                   flags | (ahead_pages != 0 ? FaultRecord::FLAG_AHEAD : 0) |
				                       uint64_t {std::min<uint32_t>(ahead, 127)} << 4u,
				                   mask, fault_rip);
			}
		} else {
			m_buffer_cache.InvalidateMemory(fault_vaddr, fault_size);
		}
		// The texture cache and the image heap hear of the faulting page only: the pages marked
		// ahead are pages neither of them watches (PageManager::SoleWriteWatched).
		m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
	} else {
		m_buffer_cache.ReadMemory(fault_vaddr, fault_size, false, fault_rip);
	}
	return true;
}

namespace {

// KYTY_CP_WRITE_NOFAULT: the command processor's store in progress (CpWriteScope).
struct CpWriteState {
	uint64_t begin      = 0; // The bytes the store writes.
	uint64_t end        = 0;
	uint64_t predicted  = 0; // Per page (the first 64): the page manager called it watched,
	uint64_t prepared   = 0; // ... it was invalidated ahead of the store,
	uint64_t faulted    = 0; // ... a hardware write fault arrived for it (verify).
	uint32_t in_prepare = 0; // HandleFault is running for BeginCpWrite, not for a fault.
	bool     active     = false; // verify: EndCpWrite compares.
	bool     old_path   = false; // verify: this store keeps the hardware path.
};
thread_local CpWriteState t_cp_write;

// verify: whether store number `store` of a render context keeps the hardware path. Not the
// parity of the number: the command processor's stores of a flip are a nearly periodic sequence,
// and with an even period every store site would get the same path each time, so half of the
// sites would never be compared and the other half never take the new path (review S2,
// 2026-12-24). The low bit of a mix of the number (the finalizer of splitmix64) has no period a
// flip could share: every site gets both paths, about half each, the same in every run.
[[nodiscard]] bool CpWriteVerifyKeepsHardwarePath(uint64_t store) noexcept {
	store += 0x9e3779b97f4a7c15ull;
	store = (store ^ (store >> 30u)) * 0xbf58476d1ce4e5b9ull;
	store = (store ^ (store >> 27u)) * 0x94d049bb133111ebull;
	return ((store ^ (store >> 31u)) & 1u) != 0;
}

// verify: the sums over every render context of the process, for the line printed when the
// process ends by itself (the command processor's thread adds, the exiting thread reads).
struct CpWriteVerifySums {
	std::atomic<uint64_t> stores {0};
	std::atomic<uint64_t> old_stores {0};
	std::atomic<uint64_t> predicted {0};
	std::atomic<uint64_t> matched {0};
	std::atomic<uint64_t> raced {0};
	std::atomic<uint64_t> new_watched {0};
	std::atomic<uint64_t> prepared {0};
	std::atomic<uint64_t> refaulted {0};
	std::atomic<uint64_t> late {0};
};
CpWriteVerifySums g_cp_write_verify;

void PrintCpWriteVerifyLine(const char* when, uint64_t stores, uint64_t old_stores,
                            uint64_t predicted, uint64_t matched, uint64_t raced,
                            uint64_t new_watched, uint64_t prepared, uint64_t refaulted,
                            uint64_t late) noexcept {
	std::printf("cp-write-nofault verify: %s%" PRIu64 " stores, old path %" PRIu64
	            " stores with %" PRIu64 " watched pages of which %" PRIu64 " faulted and %" PRIu64
	            " were released first, new path %" PRIu64 " stores with %" PRIu64
	            " watched pages of which %" PRIu64 " were prepared, %" PRIu64
	            " faulted again, %" PRIu64 " late faults, 0 mismatches\n",
	            when, stores, old_stores, predicted, matched, raced, stores - old_stores,
	            new_watched, prepared, refaulted, late);
	std::fflush(stdout);
}

void PrintCpWriteVerifyAtExit() noexcept {
	const auto& sums = g_cp_write_verify;
	const auto  load = [](const std::atomic<uint64_t>& value) {
		return value.load(std::memory_order_relaxed);
	};
	PrintCpWriteVerifyLine("at exit, ", load(sums.stores), load(sums.old_stores),
	                       load(sums.predicted), load(sums.matched), load(sums.raced),
	                       load(sums.new_watched), load(sums.prepared), load(sums.refaulted),
	                       load(sums.late));
}

} // namespace

uint8_t RenderContext::ParseUnmapMode(const char* text) noexcept {
	if (text == nullptr) {
		return UNMAP_OFF;
	}
	if (std::strcmp(text, "1") == 0) {
		return UNMAP_ON;
	}
	if (std::strcmp(text, "verify") == 0) {
		return UNMAP_VERIFY;
	}
	return std::strcmp(text, "ab") == 0 ? UNMAP_AB : UNMAP_OFF;
}

void RenderContext::SetUnmapModesForTest(uint8_t ranged, uint8_t discard, bool discard_pool) noexcept {
	m_unmap_ranged_mode  = ranged;
	m_unmap_discard_mode = discard;
	m_unmap_discard_pool = discard_pool;
	// The watch costs one load per backing write while no verify run asked for it.
	if (ranged == UNMAP_VERIFY) {
		LibKernel::Memory::SetBackingWriteWatch(&UnmapRangedWatch);
	}
}

RenderContext::UnmapTotals RenderContext::GetUnmapTotals() const noexcept {
	const auto& state = GetUnmapPackageState();
	const auto  load  = [](const std::atomic<uint64_t>& value) {
		return value.load(std::memory_order_relaxed);
	};
	UnmapTotals totals;
	totals.commands       = load(state.commands);
	totals.ranged_skips   = load(state.ranged_skips);
	totals.ranged_waits   = load(state.ranged_waits);
	totals.verify_checked = load(state.verify_checked);
	totals.verify_skips   = load(state.verify_skips);
	totals.verify_waits   = load(state.verify_waits);
	totals.verify_writes  = load(state.verify_writes);
	const auto buffers    = m_buffer_cache.GetUnmapDownloadTotals();
	totals.downloads      = buffers.downloads;
	totals.download_bytes = buffers.download_bytes;
	totals.discards       = buffers.discards;
	totals.discard_bytes  = buffers.discard_bytes;
	return totals;
}

uint8_t RenderContext::ParseCpWriteMode(const char* text) noexcept {
	if (text == nullptr) {
		return CP_WRITE_OFF;
	}
	if (std::strcmp(text, "1") == 0) {
		return CP_WRITE_ON;
	}
	if (std::strcmp(text, "verify") == 0) {
		return CP_WRITE_VERIFY;
	}
	return std::strcmp(text, "ab") == 0 ? CP_WRITE_AB : CP_WRITE_OFF;
}

void RenderContext::NoteCpFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	using Common::DebugCounters::Counter;
	auto& state = t_cp_write;
	if (state.in_prepare != 0) {
		return;
	}
	if (access != PageFaultAccess::Write) {
		m_cp_write_totals.hardware_reads++;
		Common::DebugCounters::Add(Counter::CpReadFaults);
		return;
	}
	m_cp_write_totals.hardware_writes++;
	Common::DebugCounters::Add(Counter::CpWriteFaults);
	if (state.active && fault_vaddr >= state.begin && fault_vaddr < state.end) {
		const auto page = fault_vaddr / TRACKER_PAGE_SIZE - state.begin / TRACKER_PAGE_SIZE;
		state.faulted |= page < 64 ? uint64_t {1} << page : 0;
	}
}

void RenderContext::BeginCpWrite(uint64_t vaddr, uint64_t size) noexcept {
	using Common::DebugCounters::Counter;
	auto& state  = t_cp_write;
	state.active = false;
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return;
	}
	Common::DebugCounters::Add(Counter::CpWriteChecks);
	m_cp_write_totals.checks++;
	const bool verify = m_cp_write_mode == CP_WRITE_VERIFY;
	const auto end    = vaddr + size;
	state.begin       = vaddr;
	state.end         = end;
	state.predicted   = 0;
	state.prepared    = 0;
	state.faulted     = 0;
	state.old_path    = verify && CpWriteVerifyKeepsHardwarePath(m_cp_write_totals.checks);
	uint64_t index    = 0;
	for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < end;
	     page += TRACKER_PAGE_SIZE, index++) {
		// The byte a fault would report: the first one the store writes in the page.
		const auto address = std::max(page, vaddr);
		if (!m_page_manager.IsWatched(address)) {
			continue;
		}
		const auto bit = index < 64 ? uint64_t {1} << index : 0;
		state.predicted |= bit;
		if (state.old_path) {
			continue;
		}
		// The hardware retries the store while the handler asks for it (a pending image
		// write-back first, then the invalidation). A refusal, or a page that stays watched,
		// leaves the store to the hardware as before.
		state.in_prepare++;
		for (int round = 0; round < 8 && m_page_manager.IsWatched(address); round++) {
			if (!HandleFault(PageFaultAccess::Write, address)) {
				break;
			}
		}
		state.in_prepare--;
		if (!m_page_manager.IsWatched(address)) {
			state.prepared |= bit;
			m_cp_write_totals.prepared++;
			Common::DebugCounters::Add(Counter::CpWritePrepared);
		}
	}
	state.active = verify;
}

void RenderContext::EndCpWrite() noexcept {
	auto& state = t_cp_write;
	if (!state.active) {
		return;
	}
	state.active = false;
	auto&      totals = m_cp_write_totals;
	const auto before = totals;
	totals.verified++;
	if (state.old_path) {
		// The store took the hardware path. It must have faulted on the pages the page manager
		// called watched, unless another thread released the page in between.
		totals.old_stores++;
		totals.predicted += static_cast<uint64_t>(std::popcount(state.predicted));
		totals.matched += static_cast<uint64_t>(std::popcount(state.predicted & state.faulted));
		totals.late += static_cast<uint64_t>(std::popcount(state.faulted & ~state.predicted));
		for (auto missed = state.predicted & ~state.faulted; missed != 0; missed &= missed - 1) {
			const auto page = Common::AlignDown(state.begin, TRACKER_PAGE_SIZE) +
			                  static_cast<uint64_t>(std::countr_zero(missed)) * TRACKER_PAGE_SIZE;
			const auto address = std::max(page, state.begin);
			if (m_page_manager.IsWatched(address)) {
				std::printf("cp-write-nofault verify: MISMATCH the store 0x%" PRIx64 "-0x%" PRIx64
				            " took no fault on watched page 0x%" PRIx64 "\n",
				            state.begin, state.end, page);
				std::fflush(stdout);
				EXIT("cp-write-nofault verify: a store to a watched page took no fault, "
				     "page=0x%016" PRIx64 "\n",
				     page);
			}
			totals.raced++;
		}
	} else {
		totals.new_watched += static_cast<uint64_t>(std::popcount(state.predicted));
		totals.new_prepared += static_cast<uint64_t>(std::popcount(state.prepared));
		totals.refaulted += static_cast<uint64_t>(std::popcount(state.faulted & state.prepared));
		totals.late += static_cast<uint64_t>(std::popcount(state.faulted & ~state.prepared));
	}
	{
		// The process-wide sums for the line at exit.
		auto&      sums = g_cp_write_verify;
		const auto add  = [](std::atomic<uint64_t>& sum, uint64_t now, uint64_t was) {
			if (now != was) {
				sum.fetch_add(now - was, std::memory_order_relaxed);
			}
		};
		add(sums.stores, totals.verified, before.verified);
		add(sums.old_stores, totals.old_stores, before.old_stores);
		add(sums.predicted, totals.predicted, before.predicted);
		add(sums.matched, totals.matched, before.matched);
		add(sums.raced, totals.raced, before.raced);
		add(sums.new_watched, totals.new_watched, before.new_watched);
		add(sums.prepared, totals.new_prepared, before.new_prepared);
		add(sums.refaulted, totals.refaulted, before.refaulted);
		add(sums.late, totals.late, before.late);
	}
	// A line at the first compared store of this render context, then about once a second (the
	// clock is read at every 256th store), so that the last line of a run that is ended from
	// outside is at most a second old; PrintCpWriteVerifyAtExit adds one when the process ends
	// by itself.
	bool print = totals.verified == 1;
	if (!print && (totals.verified & 0xffu) == 0) {
		const auto now = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(
		        std::chrono::steady_clock::now().time_since_epoch())
		        .count());
		print = now - m_cp_write_line_ns >= 1'000'000'000ull;
		if (print) {
			m_cp_write_line_ns = now;
		}
	}
	if (print) {
		PrintCpWriteVerifyLine("", totals.verified, totals.old_stores, totals.predicted,
		                       totals.matched, totals.raced, totals.new_watched,
		                       totals.new_prepared, totals.refaulted, totals.late);
	}
}

bool RenderContext::ReadCleanBytes(uint64_t vaddr, void* data, uint64_t size) noexcept {
	// The buffer cache belongs to the guest GPU thread.
	return GuestGpu::IsGpuThread() && IsMapped(vaddr, size) &&
	       m_buffer_cache.IsRegionGpuModified(vaddr, size) &&
	       !m_buffer_cache.HasGpuDirtyBytes(vaddr, size) &&
	       !m_texture_cache.HasPendingBackingPublish() &&
	       LibKernel::Memory::TryReadBacking(vaddr, data, size);
}

LibKernel::Memory::GpuExactRead
RenderContext::ReadExactDword(uint64_t vaddr, uint32_t& value, LibKernel::Memory::GpuExactMode mode,
                              LibKernel::Memory::GpuExactInfo* info) noexcept {
	// The buffer cache belongs to the guest GPU thread.
	if (!GuestGpu::IsGpuThread() || !IsMapped(vaddr, sizeof(value))) {
		return LibKernel::Memory::GpuExactRead::NotGpuThread;
	}
	return m_buffer_cache.ReadExactDword(vaddr, value, mode, info);
}

bool RenderContext::ReadExact(uint64_t vaddr, void* data, uint64_t size, uint64_t fault_rip,
                              uint8_t source) noexcept {
	using Mode = LibKernel::Memory::GuestReadExact::Mode;
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	const bool own = GuestGpu::IsGpuThread();
	// An asynchronous GPU completion must not ask the GPU thread: the unchanged path reports it.
	if (!own && CommandScheduler::InDeferredOperation()) {
		return false;
	}
	BufferCache::ExactReader reader;
	reader.rip    = fault_rip;
	reader.source = source;
	reader.cp     = own;
	if (m_buffer_cache.ReadWaitStatsOn()) [[unlikely]] {
		// The labels the ordinary read of this reader carries in KYTY_READ_WAIT_STATS.
		const Common::FrameTrace::SourceScope scope(
		    static_cast<Common::FrameTrace::ReadbackSourceKind>(source));
		reader.packet = Common::FrameTrace::t_packet;
		reader.source = Common::FrameTrace::t_source;
	}
	const bool verify =
	    LibKernel::Memory::GuestReadExact::g_mode.load(std::memory_order_relaxed) == Mode::Verify;
	auto result = BufferCache::ExactRead::Guard;
	// One command of the GPU thread (run in place when this is the GPU thread): it classifies
	// where no GPU write can be recorded meanwhile, and serves or refuses there.
	GetGpu().SendCommandSync([&] {
		BufferCache::ExactReadNote note;
		result = m_buffer_cache.ReadExact(vaddr, data, size, &note);
		m_buffer_cache.NoteExactRead(result, reader, note);
		if (verify && BufferCache::ExactServed(result)) [[unlikely]] {
			const Common::FrameTrace::SourceScope scope(
			    static_cast<Common::FrameTrace::ReadbackSourceKind>(source));
			m_buffer_cache.VerifyExactRead(vaddr, data, size, result, note, reader);
		}
	});
	// Verify mode uses the ordinary read's value: the window is published, the access retries.
	return BufferCache::ExactServed(result) && !verify;
}

void RenderContext::NoteExactUndecodable(uint64_t fault_vaddr, uint64_t fault_rip,
                                         bool store) noexcept {
	if (!IsMapped(fault_vaddr, 1)) {
		return;
	}
	const auto source = store ? Common::FrameTrace::SourceWriteFault
	                          : Common::FrameTrace::SourceReadFault;
	BufferCache::ExactReader reader;
	reader.rip    = fault_rip;
	reader.source = source;
	reader.cp     = GuestGpu::IsGpuThread();
	reader.store  = store;
	if (m_buffer_cache.ReadWaitStatsOn()) [[unlikely]] {
		const Common::FrameTrace::SourceScope scope(source);
		reader.packet = Common::FrameTrace::t_packet;
		reader.source = Common::FrameTrace::t_source;
	}
	m_buffer_cache.NoteExactRead(BufferCache::ExactRead::Undecodable, reader, {});
}

bool RenderContext::IsGpuWrittenPageHint(uint64_t vaddr) noexcept {
	// The tracker's bit without its lock: a hint, read on the faulting thread. A page that
	// turns GPU-written just now is missed (the unchanged path takes the fault, as always); a
	// page that stopped being one is refused by WriteExact on the GPU thread.
	return IsMapped(vaddr, 1) && m_buffer_cache.IsRegionGpuModified(vaddr, 1);
}

bool RenderContext::WriteExact(uint64_t vaddr, const void* data, uint64_t size,
                               uint64_t fault_rip, bool* verify_native) noexcept {
	using Mode = LibKernel::Memory::GuestReadExact::Mode;
	if (verify_native != nullptr) {
		*verify_native = false;
	}
	// Guest threads only. The GPU thread's own stores fault inside a packet, where the ordered
	// copy into the buffer would land in the middle of what the packet records: they keep the
	// unchanged path. An asynchronous GPU completion must not ask the GPU thread either.
	if (GuestGpu::IsGpuThread() || CommandScheduler::InDeferredOperation() ||
	    !IsMapped(vaddr, size)) {
		return false;
	}
	BufferCache::ExactReader reader;
	reader.rip    = fault_rip;
	reader.source = Common::FrameTrace::SourceWriteFault;
	reader.store  = true;
	if (m_buffer_cache.ReadWaitStatsOn()) [[unlikely]] {
		const Common::FrameTrace::SourceScope scope(Common::FrameTrace::SourceWriteFault);
		reader.packet = Common::FrameTrace::t_packet;
		reader.source = Common::FrameTrace::t_source;
	}
	const bool verify =
	    LibKernel::Memory::GuestReadExact::g_mode.load(std::memory_order_relaxed) == Mode::Verify;
	auto result = BufferCache::ExactRead::Guard;
	// One command of the GPU thread, between two packets: it classifies where no GPU write can
	// be recorded meanwhile, and stores or refuses there.
	GetGpu().SendCommandSync([&] {
		BufferCache::ExactReadNote note;
		result = m_buffer_cache.WriteExact(vaddr, data, size, &note);
		m_buffer_cache.NoteExactRead(result, reader, note);
		if (verify && result == BufferCache::ExactRead::ServedClean) [[unlikely]] {
			const Common::FrameTrace::SourceScope scope(Common::FrameTrace::SourceWriteFault);
			m_buffer_cache.VerifyExactStore(vaddr, data, size, note, reader);
		}
	});
	if (result != BufferCache::ExactRead::ServedClean) {
		return false;
	}
	if (verify) {
		// The window is published and the page CPU-written: the unchanged path runs next and
		// the instruction stores natively; the caller compares that store with `data`.
		if (verify_native != nullptr) {
			*verify_native = true;
		}
		return false;
	}
	// What a write fault runs after the buffer cache, on the faulting thread as there: images
	// over the stored bytes are stale. An upload that ran between the store and these calls
	// read the stored bytes; one that ran before the store is invalidated here.
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

void RenderContext::TraceDirtyRead(const char* what, uint64_t vaddr) noexcept {
	static const int limit = [] {
		const char* value = std::getenv("KYTY_TRACE_WRITES");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	static std::atomic_int printed = 0;
	if (limit <= 0 || !GuestGpu::IsGpuThread() ||
	    printed.fetch_add(1, std::memory_order_relaxed) >= limit) {
		return;
	}
	const auto [begin, end] = m_buffer_cache.GpuDirtyRangeAt(vaddr);
	std::printf("%s read 0x%" PRIx64 " waits for GPU-dirty range 0x%" PRIx64 "-0x%" PRIx64
	            " (%" PRIu64 " KiB)\n",
	            what, vaddr, begin, end, (end - begin) / 1024);
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	if (auto* event = UconfigReadbackProbe::current_fault;
	    event != nullptr && event->address == vaddr) [[unlikely]] {
		event->image_tick = tick;
	}
	KYTY_PROFILER_BLOCK("Readback: pending image publication");
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); });
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceHostInvalidate);
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard lock(m_mapped_ranges_mutex);
	m_mapped_ranges.Add(vaddr, size);
	m_buffer_cache.QueueBdaSync(vaddr, size);
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size, uint8_t backing,
                                uint64_t* downloaded,
                                const LibKernel::Memory::UnmapDeferOffer* defer) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto unmap = [this, vaddr, size, backing, downloaded, defer] {
		// perf.csv unmap_cmds, unmap_cmd_ms: the whole command on this thread.
		const Common::DebugCounters::ScopedTimer command_timer(
		    Common::DebugCounters::Counter::UnmapCommands,
		    Common::DebugCounters::Counter::UnmapCommandNs);
		GetUnmapPackageState().commands.fetch_add(1, std::memory_order_relaxed);
		// KYTY_FRAME_TRACE: marks the unmap command (ReadbackSource on the CP thread).
		const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceUnmap);
		Common::FrameTrace::NoteSource(Common::FrameTrace::SourceUnmap, vaddr, size);
		if (m_command_scheduler.Active()) {
			WaitForUnmap(m_command_scheduler, m_buffer_cache, m_texture_cache, vaddr, size,
			             m_unmap_ranged_mode == UNMAP_VERIFY ? UNMAP_VERIFY
			             : UnmapRanged()                     ? UNMAP_ON
			                                                 : UNMAP_OFF);
		}
		// KYTY_UNMAP_DISCARD: GPU-written bytes of memory this unmap releases are not copied
		// out. Only on the GPU thread, where the invalidation's readback runs in place.
		const bool droppable = backing == UNMAP_BACKING_ZEROED ||
		                       (backing == UNMAP_BACKING_RELEASED && m_unmap_discard_pool);
		const auto discard =
		    !droppable || !GuestGpu::IsGpuThread()   ? BufferCache::UnmapDiscard::Copy
		    : m_unmap_discard_mode == UNMAP_VERIFY ? BufferCache::UnmapDiscard::Count
		    : UnmapDiscard()                       ? BufferCache::UnmapDiscard::Drop
		                                           : BufferCache::UnmapDiscard::Copy;
		const auto held_before =
		    downloaded != nullptr ? m_buffer_cache.GetUnmapDownloadTotals().download_bytes : 0;
		// KYTY_UNMAP_DEFER: only on the GPU thread, as the discard above.
		m_buffer_cache.UnmapMemory(vaddr, size, backing, discard,
		                           GuestGpu::IsGpuThread() ? defer : nullptr);
		if (downloaded != nullptr) [[unlikely]] {
			*downloaded = m_buffer_cache.GetUnmapDownloadTotals().download_bytes - held_before;
		}
		if (GetUnmapTargetedConfig().verify && m_buffer_cache.HasGpuDirtyBytes(vaddr, size))
		    [[unlikely]] {
			GetUnmapVerify().dirty_after++;
		}
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
	};
	// Shutdown still owns the GPU while queued rendering drains, but its command lane no
	// longer accepts external work. Use the guest GPU's state for the teardown route.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendCommandSync(unmap);
}

void RenderContext::ResolveDeferredUnmaps(std::span<const uint64_t>           ids,
                                          LibKernel::Memory::UnmapDeferReason reason) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported deferred-unmap resolution from an asynchronous GPU completion\n");
	}
	const auto resolve = [this, ids, reason] {
		const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceUnmap);
		m_buffer_cache.ResolveDeferredUnmaps(ids, reason);
	};
	// As UnmapMemory: the command lane takes no external work while the GPU stops.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		resolve();
		return;
	}
	m_gpu->SendCommandSync(resolve);
}

void RenderContext::PrepareBda() {
    m_buffer_cache.NoteBdaProgram(); // KYTY_UNMAP_TARGETED rule=use and its verify mode.
    if (!m_bda_logged) {
        Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
        m_bda_logged = true;
    }
    m_fault_process_pending = true;
    // AbSwitch BDA_SYNC_PER_SUBMIT (restored 2026-11-20; the 2026-11-12 upstream merge d42bf14fd had
    // dropped this gate, so every BDA draw synchronized): game threads write what a submission slice
    // reads before submitting it or before the label a wait resumes on, so synchronize once per slice
    // and after command-processor writes and passed waits (each calls RequestBdaSync).
    if (Common::AbSwitch::Enabled(Common::AbSwitch::BDA_SYNC_PER_SUBMIT) &&
        !std::exchange(m_bda_sync_requested, false)) {
        return;
    }
    m_bda_sync_requested = false;
    m_bda_written = {};
    std::shared_lock lock(m_mapped_ranges_mutex);
    m_buffer_cache.SynchronizeBda(m_mapped_ranges);
}

void RenderContext::RequestBdaSync(uint64_t vaddr, uint64_t size) {
    if (size != 0 && GuestRange {vaddr, size}.Valid()) {
        m_buffer_cache.QueueBdaSync(vaddr, size, true);
        m_bda_sync_requested = true;
    }
}

void RenderContext::RunGarbageCollector() {
	LibKernel::Memory::DrainDirectMapEvents();
	LibKernel::Memory::DrainGpuRangeCallers();
	LibKernel::Memory::DrainUnmapDeadCensus();
	LibKernel::Memory::DrainUnmapDefer();
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_buffer_cache.ProcessLoopGuard();
	m_image_heap.RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	m_buffer_cache.RunGarbageCollector();
	if (m_ray_tracing) {
		m_ray_tracing->RunGarbageCollector();
	}
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	const auto ident = static_cast<uintptr_t>(event_id);
	auto*      data  = reinterpret_cast<void*>((static_cast<uintptr_t>(context_id) << 16u) | ident);
	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, ident, LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, data);
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

} // namespace Libs::Graphics
