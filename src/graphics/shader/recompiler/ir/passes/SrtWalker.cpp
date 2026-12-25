#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include "common/abSwitch.h"
#include "common/abi.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/flipStats.h"
#if defined(TRACY_ENABLE)
// Standalone walker tests do not link the profiling runtime.
#include "common/profiler.h"
#endif
#include "graphics/host_gpu/pageManager.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <xbyak/xbyak.h>

namespace Libs::Graphics::ShaderRecompiler::IR {

SrtRuntime SrtReadCapture::ObservedRuntime() {
	auto runtime = m_source;
	runtime.userdata = this;
	runtime.read_specialization_memory = m_source.read_specialization_memory != nullptr
	                                         ? Read : nullptr;
	return runtime;
}

bool SrtReadCapture::Read(void* userdata, uint64_t address, std::span<uint32_t> values) {
	auto& capture = *static_cast<SrtReadCapture*>(userdata);
	if (!capture.m_source.read_specialization_memory(capture.m_source.userdata, address, values)) {
		return false;
	}
	capture.m_ranges.emplace_back(address, values.size_bytes());
	return true;
}

namespace {

bool IsRawRead(const ResourcePlan& values, const Inst& inst) {
	const auto op = inst.GetOpcode();
	if (op != ValueOpcode::LoadAddressU32 && op != ValueOpcode::ReadConstBuffer &&
	    op != ValueOpcode::LoadBufferU32) {
		return false;
	}
	const auto index = inst.Flags<MemoryFlags>().index;
	if (index >= values.memory_info.size()) {
		return false;
	}
	const auto& memory = values.memory_info[index];
	if (op != ValueOpcode::LoadBufferU32) {
		return (op == ValueOpcode::LoadAddressU32 && memory.kind == ResourceKind::ScalarAddress) ||
		       (op == ValueOpcode::ReadConstBuffer && memory.kind == ResourceKind::ScalarBuffer);
	}
	if (inst.NumArgs() != 5u || memory.kind != ResourceKind::Buffer || memory.typed ||
	    memory.formatted || memory.coherent || memory.data_bits != 32u ||
	    memory.data_dwords != 1u || memory.idxen || memory.offen || memory.offset != 0u ||
	    inst.Arg(4).GetType() != Type::U1) {
		return false;
	}
	for (uint32_t arg = 1; arg <= 3; ++arg) {
		if (inst.Arg(arg).Resolve() != Value(0u)) return false;
	}
	return true;
}

bool IsDescriptorHandle(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::GetBufferResource:
		case ValueOpcode::GetAddressResource:
		case ValueOpcode::GetImageResource:
		case ValueOpcode::GetSamplerResource: return true;
		default: return false;
	}
}

bool IsRuntimeSelect(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectU32 ||
	       op == ValueOpcode::SelectF32;
}

bool IsRuntimeUniformOp(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::ConditionRef:
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::ConvertU32F32:
		case ValueOpcode::ConvertS32F32:
		case ValueOpcode::ConvertF32U32:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::IMul32:
		case ValueOpcode::UMulHi:
		case ValueOpcode::UMin32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
		case ValueOpcode::FPIsNan32:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPRecipIFlag32:
		case ValueOpcode::FPTrunc32: return true;
		default: return false;
	}
}

bool ImmediateBits(Value value, uint64_t& bits) {
	switch (value.GetType()) {
		case Type::U1: bits = value.U1(); return true;
		case Type::U8: bits = value.U8(); return true;
		case Type::U16: bits = value.U16(); return true;
		case Type::U32: bits = value.U32(); return true;
		case Type::U64: bits = value.U64(); return true;
		case Type::F32: bits = std::bit_cast<uint32_t>(value.F32Value()); return true;
		default: return false;
	}
}

// Scratch layout in bytes: per descriptor source its eight DWORDs and a known DWORD, one
// activity byte per source, then per image, then one qword per walked value (all ones when
// unknown). The walker's value slots, reachability, states, read bases and captured addresses
// follow.
constexpr uint32_t DescriptorStride = 9u * sizeof(uint32_t);

uint32_t ActiveOffset(const ResourcePlan& plan) {
	return static_cast<uint32_t>(plan.descriptor_sources.size()) * DescriptorStride;
}

uint32_t OutputOffset(const ResourcePlan& plan) {
	const auto active = plan.descriptor_sources.size() + plan.info.images.size();
	return (ActiveOffset(plan) + static_cast<uint32_t>(active) + 7u) & ~7u;
}

const uint8_t* Scratch(const ResourcePlan& plan) {
	return reinterpret_cast<const uint8_t*>(plan.srt_scratch.data());
}

thread_local const Xbyak::CodeGenerator* t_running_walker = nullptr;
// The shader hash and user data of the running walker (KYTY_SRT_DIRTY_STATS diagnostics only; the
// walks that read guest memory run on the GPU thread). Deliberately NOT thread_local: builds that
// added these as thread_local variables rendered the UFC 6 arena with blocky corruption in every
// run (2026-11-19, exes 6A8A5CD1/A4236336/842F4D72), the build without them did not (2F246FD7,
// twice). Cause not understood yet; see the 2026-11-18 HANDOFF.
uint64_t        t_walker_shader     = 0;
const uint32_t* t_walker_user_data  = nullptr;
uint32_t        t_walker_user_count = 0;

// Set by WalkSrt from AbSwitch SRT_LOAD_CHECK; generated code tests it.
uint8_t g_srt_load_check = 0;

// Walker loads from pages that fault on guest reads, on any thread (SrtWalkerGuardedLoads).
// Counted where SrtWalkerFaults is; only these slow paths pay for it.
std::atomic<uint64_t> g_walker_guarded_loads {0};

// KYTY_SRT_WAIT_FIX (2026-12-24), read once. A guarded load of GPU-written bytes downloads its
// own DWORD only (Memory::TryReadGpuExactDword): the GPU's four bytes from the mapped guest
// buffer, published to the backing store, instead of the download of the 4 KiB readback window,
// which waits for every write in flight over any GPU-written byte of the window. In UFC 6 the
// walkers of the strand-hair dispatches read a count whose write had completed and waited about
// 2.3 ms for the previous dispatch's output next to it.
//   unset, 0:      off.
//   1:             on; a DWORD the exact read refuses takes the download as before.
//   verify:        the exact read without its publication, then the download; one line and exit
//                  when their values differ. The download's value is the one used.
//   verify-inject: the negative control of verify. A write still running over the DWORD is not
//                  waited for, so the exact read can be stale and the run is expected to exit
//                  with a difference line.
//   ab:            on while AbSwitch bit 56 (DOWNLOAD_WINDOW_16K) is set. That bit's own reader,
//                  BufferCache's ReadbackWindow, tests bit 57 first, so the carrier is inert only
//                  while bit 57 is set: `ab` is refused when it is not, the load tests both bits,
//                  and `ab` is refused when KYTY_WALKER_PREFETCH=ab asks for the same carrier.
enum class WaitFix : uint8_t { Off, On, Verify, VerifyInject, Ab };
bool g_wait_fix_ab_refused = false; // Written once, by WaitFixMode's initializer.

void PrintWaitFixStats() noexcept;

// Both `ab` switches of this file ride AbSwitch bit 56.
bool EnvIsAb(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && std::strcmp(value, "ab") == 0;
}

// The carrier bit is set, and its own reader is still switched off by bit 57.
bool CarrierBitSet() noexcept {
	constexpr uint64_t both = Common::AbSwitch::Bit(Common::AbSwitch::DOWNLOAD_WINDOW_16K) |
	                          Common::AbSwitch::Bit(Common::AbSwitch::DOWNLOAD_WINDOW_4K);
	return (Common::AbSwitch::Mask() & both) == both;
}

WaitFix WaitFixMode() {
	static const WaitFix mode = [] {
		const char* value = std::getenv("KYTY_SRT_WAIT_FIX");
		auto        parsed = WaitFix::Off;
		if (value == nullptr || std::strcmp(value, "0") == 0 || *value == '\0') {
			return parsed;
		}
		const char* text = "off (unknown value)";
		if (std::strcmp(value, "1") == 0) {
			parsed = WaitFix::On;
			text   = "on";
		} else if (std::strcmp(value, "verify") == 0) {
			parsed = WaitFix::Verify;
			text   = "verify";
		} else if (std::strcmp(value, "verify-inject") == 0) {
			parsed = WaitFix::VerifyInject;
			text   = "verify, negative control: a write still running over the DWORD is not "
			         "waited for; a difference line and exit are the expected result";
		} else if (std::strcmp(value, "ab") == 0) {
			if (!Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_4K)) {
				text = "off: ab refused, AbSwitch bit 57 is clear, so carrier bit 56 selects the "
				       "readback window";
			} else if (EnvIsAb("KYTY_WALKER_PREFETCH")) {
				text = "off: ab refused, KYTY_WALKER_PREFETCH=ab asks for the same carrier bit 56";
			} else {
				parsed = WaitFix::Ab;
				text   = "on while AbSwitch bit 56 is set (and bit 57 stays set)";
			}
			g_wait_fix_ab_refused = parsed != WaitFix::Ab;
		}
		std::printf("srt-wait-fix: KYTY_SRT_WAIT_FIX=%s -> %s\n", value, text);
		std::fflush(stdout);
		if (parsed != WaitFix::Off) {
			std::atexit([] { PrintWaitFixStats(); }); // Not reached through EXIT or a kill.
		}
		return parsed;
	}();
	return mode;
}

// What the exact read answered, by outcome, in every mode but off; verify's comparisons. Printed
// at the first load, every 4096 loads the switch saw, and at a regular exit.
std::array<std::atomic<uint64_t>, static_cast<size_t>(Libs::LibKernel::Memory::GpuExactRead::Count)>
                      g_wait_fix_outcomes {};
std::atomic<uint64_t> g_wait_fix_loads {0};
std::atomic<uint64_t> g_wait_fix_equal {0};
std::atomic<uint64_t> g_wait_fix_informative {0};

void PrintWaitFixStats() noexcept {
	using Outcome    = Libs::LibKernel::Memory::GpuExactRead;
	const auto count = [](Outcome outcome) {
		return g_wait_fix_outcomes[static_cast<size_t>(outcome)].load(std::memory_order_relaxed);
	};
	std::printf("srt-wait-fix: %" PRIu64 " loads; served %" PRIu64 " in place (%" PRIu64
	            " after their own writer, %" PRIu64 " early), %" PRIu64 " from the backing; not "
	            "served: thread/unmapped %" PRIu64 ", bits off %" PRIu64 ", partly GPU-written %"
	            PRIu64 ", untracked page %" PRIu64 ", no mapped buffer %" PRIu64
	            ", publication pending %" PRIu64 ", ring lost %" PRIu64 "\n",
	            g_wait_fix_loads.load(std::memory_order_relaxed),
	            count(Outcome::Served) + count(Outcome::ServedWaited) + count(Outcome::ServedEarly),
	            count(Outcome::ServedWaited), count(Outcome::ServedEarly),
	            count(Outcome::ServedBacking), count(Outcome::NotGpuThread),
	            count(Outcome::Unsupported), count(Outcome::PartlyDirty), count(Outcome::NotTracked),
	            count(Outcome::NoBuffer), count(Outcome::PublishPending), count(Outcome::RingLost));
	const auto mode = WaitFixMode();
	if (mode == WaitFix::Verify || mode == WaitFix::VerifyInject) {
		// Informative: the download waited for a GPU tick the exact read had not waited for (a
		// write to other bytes of the window), and still published the same DWORD. The other
		// comparisons read the same mapped bytes twice.
		std::printf("srt-wait-fix-verify: %" PRIu64 " reads equal, %" PRIu64 " of them informative "
		            "(the download waited for a newer GPU tick)\n",
		            g_wait_fix_equal.load(std::memory_order_relaxed),
		            g_wait_fix_informative.load(std::memory_order_relaxed));
	}
	std::fflush(stdout);
}

void NoteWaitFixOutcome(Libs::LibKernel::Memory::GpuExactRead outcome) noexcept {
	g_wait_fix_outcomes[static_cast<size_t>(outcome)].fetch_add(1, std::memory_order_relaxed);
}

void NoteWaitFixLoadDone() noexcept {
	const auto loads = g_wait_fix_loads.fetch_add(1, std::memory_order_relaxed) + 1;
	if (loads == 1 || (loads & 4095u) == 0) {
		PrintWaitFixStats();
	}
}

void VerifyWaitFix(uint64_t address, uint32_t exact, Libs::LibKernel::Memory::GpuExactRead outcome,
                   const Libs::LibKernel::Memory::GpuExactInfo& info, bool ordinary_ok,
                   uint32_t ordinary) noexcept {
	using Outcome = Libs::LibKernel::Memory::GpuExactRead;
	using Counter = Common::DebugCounters::Counter;
	if (!ordinary_ok || exact != ordinary) {
		std::printf("srt-wait-fix-verify: difference at 0x%" PRIx64 " reader %016" PRIx64
		            " writer %016" PRIx64 ": exact %08x (%s), download %08x%s%s\n",
		            address, t_walker_shader, info.writer, exact,
		            outcome == Outcome::ServedWaited    ? "after its own writer"
		            : outcome == Outcome::ServedBacking ? "from the backing"
		            : outcome == Outcome::ServedEarly   ? "its writer not waited for: injected"
		                                                : "no wait",
		            ordinary, ordinary_ok ? "" : " (the download failed)",
		            WaitFixMode() == WaitFix::VerifyInject ? " [negative control]" : "");
		PrintWaitFixStats();
		EXIT("SRT wait fix verify: the exact read differs from the download (addr=0x%016" PRIx64
		     ")\n",
		     address);
	}
	g_wait_fix_equal.fetch_add(1, std::memory_order_relaxed);
	Common::DebugCounters::Add(Counter::SrtVerifyReads);
	if (info.window_tick != 0 && outcome != Outcome::ServedBacking) {
		g_wait_fix_informative.fetch_add(1, std::memory_order_relaxed);
		Common::DebugCounters::Add(Counter::SrtVerifyInformative);
	}
}

// A guest load from a page that faults on reads, without the fault: the same completion as the
// fault path of Loader's exception handler (clean bytes from the backing store, else the GPU's
// bytes), and zero where that path skips the load.
uint32_t SrtWalkerReadGuestDword(uint64_t address) noexcept {
#if defined(TRACY_ENABLE)
	KYTY_PROFILER_BLOCK("SRT: guarded guest read");
#endif
	using Counter  = Common::DebugCounters::Counter;
	namespace Mem  = Libs::LibKernel::Memory;
	uint32_t value = 0;
	Common::DebugCounters::Add(Counter::SrtWalkerFaults);
	g_walker_guarded_loads.fetch_add(1, std::memory_order_relaxed);
	if (Common::AbSwitch::Enabled(Common::AbSwitch::SRT_READ_BACKING) &&
	    Mem::TryReadGpuCleanBytes(address, &value, sizeof(value))) {
		Common::DebugCounters::Add(Counter::SrtReadsFromBacking);
		return value;
	}
	Mem::TraceGpuDirtyRead("srt", address);
	Common::DebugCounters::Add(Counter::SrtDirtyLoads);
	const Common::DebugCounters::ScopedTimer dirty_timer(Counter::SrtDirtyLoadNs);
	// KYTY_SRT_WAIT_FIX: the download of this DWORD alone, without its window's wait.
	auto fix = WaitFixMode();
	if (fix == WaitFix::Ab) {
		fix = CarrierBitSet() ? WaitFix::On : WaitFix::Off;
	}
	uint32_t          exact      = 0;
	bool              have_exact = false;
	Mem::GpuExactRead outcome    = Mem::GpuExactRead::Count;
	Mem::GpuExactInfo info;
	if (fix != WaitFix::Off) {
		outcome = Mem::TryReadGpuExactDword(address, exact,
		                                    fix == WaitFix::On       ? Mem::GpuExactMode::Publish
		                                    : fix == WaitFix::Verify ? Mem::GpuExactMode::Probe
		                                                             : Mem::GpuExactMode::ProbeEarly,
		                                    fix == WaitFix::On ? nullptr : &info);
		NoteWaitFixOutcome(outcome);
		if (Mem::Served(outcome)) {
			Common::DebugCounters::Add(Counter::SrtExactServed);
			if (outcome == Mem::GpuExactRead::ServedWaited) {
				Common::DebugCounters::Add(Counter::SrtExactWaited);
			} else if (outcome == Mem::GpuExactRead::ServedBacking) {
				Common::DebugCounters::Add(Counter::SrtExactBacking);
			}
			if (fix == WaitFix::On) {
				NoteWaitFixLoadDone();
				return exact;
			}
			have_exact = true; // Verify: the download follows and has to agree.
		} else {
			Common::DebugCounters::Add(Counter::SrtExactFallbacks);
		}
	}
#if defined(TRACY_ENABLE)
	KYTY_PROFILER_BLOCK("SRT: GPU dirty readback");
#endif
	uint32_t   before      = 0;
	const bool have_before = Mem::TryReadBacking(address, &before, sizeof(before));
	// KYTY_SRT_DIRTY_STATS (diagnostic): the GPU write this read completes, and the time it takes.
	const bool stats = Mem::SrtDirtyStatsEnabled();
	const auto cover = stats ? Mem::SrtDirtyCoverAt(address) : Mem::SrtDirtyCover {};
	const auto start = stats ? std::chrono::steady_clock::now()
	                         : std::chrono::steady_clock::time_point {};
	// KYTY_FLIP_STATS: a guarded load the backing store could not serve, and its wait.
	const auto flip_start = Common::FlipStats::Collecting() ? Common::Tsc::Ticks() | 1u : 0;
	const bool handled    = Mem::HandleGpuFault(PageFaultAccess::Read, address);
	const bool completed  = handled && Mem::TryReadBacking(address, &value, sizeof(value));
	if (flip_start != 0) [[unlikely]] {
		// A handled fault whose bytes cannot be read is not counted as GpuFaults below.
		Common::FlipStats::NoteWalkerDirty(Common::Tsc::Ticks() - flip_start, handled && !completed);
	}
	if (!completed) {
		if (have_exact) [[unlikely]] {
			VerifyWaitFix(address, exact, outcome, info, false, 0);
		}
		if (fix != WaitFix::Off) [[unlikely]] {
			NoteWaitFixLoadDone();
		}
		return 0;
	}
	if (have_exact) [[unlikely]] {
		VerifyWaitFix(address, exact, outcome, info, true, value);
	}
	if (fix != WaitFix::Off) [[unlikely]] {
		NoteWaitFixLoadDone();
	}
	if (stats) [[unlikely]] {
		Mem::SrtDirtyRead read;
		read.address      = address;
		read.reader       = t_walker_shader;
		read.before       = before;
		read.after        = value;
		read.known_before = have_before;
		read.wait_ns      = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
		Mem::NoteSrtDirtyRead(cover, read);
		static std::atomic_int samples = 0;
		if (cover.in_flight && samples.fetch_add(1, std::memory_order_relaxed) < 40) {
			std::string text = fmt::format("srt-dirty-sample: reader {:016x} addr 0x{:x} {:08x}->{:08x} "
			                               "writer {:016x} size 0x{:x} ud",
			                               read.reader, address, before, value, cover.writer, cover.size);
			for (uint32_t i = 0; i < t_walker_user_count && i < 16; i++) {
				text += fmt::format(" {:08x}", t_walker_user_data[i]);
			}
			std::puts(text.c_str());
			std::fflush(stdout);
		}
	}
	Common::DebugCounters::Add(Counter::GpuFaults);
	if (have_before) {
		Common::DebugCounters::Add(value == before ? Counter::DirtyReadsUnchanged
		                                           : Counter::DirtyReadsChanged);
	}
	return value;
}

// A load only block conditions use (AbSwitch SRT_OPTIONAL_DIRTY_UNKNOWN): the value, or bit 32 set
// (unknown) instead of a wait when a GPU write still in flight covers the DWORD. An unknown
// condition reaches both successors, so the walk stays correct, only less pruned.
// KYTY_SRT_OPTIONAL_DIAG=1 (diagnostic, 2026-11-19): unknown optional loads of the current walk, and
// the forced precise re-walk that compares the resource activity (GPU thread only, see WalkSrt).
uint32_t g_optional_unknowns = 0;
bool     g_force_precise     = false;

uint64_t SrtWalkerReadOptionalDword(uint64_t address) noexcept {
	namespace Mem = Libs::LibKernel::Memory;
	using Counter = Common::DebugCounters::Counter;
	if (!g_force_precise &&
	    Common::AbSwitch::Enabled(Common::AbSwitch::SRT_OPTIONAL_DIRTY_UNKNOWN) &&
	    Mem::GpuWriteInFlightAt(address)) {
		uint32_t value = 0;
		if (Common::AbSwitch::Enabled(Common::AbSwitch::SRT_READ_BACKING) &&
		    Mem::TryReadGpuCleanBytes(address, &value, sizeof(value))) {
			Common::DebugCounters::Add(Counter::SrtWalkerFaults);
			Common::DebugCounters::Add(Counter::SrtReadsFromBacking);
			g_walker_guarded_loads.fetch_add(1, std::memory_order_relaxed);
			return value;
		}
		Common::DebugCounters::Add(Counter::SrtOptionalUnknown);
		g_walker_guarded_loads.fetch_add(1, std::memory_order_relaxed);
		g_optional_unknowns++;
		return uint64_t {1} << 32u;
	}
	return SrtWalkerReadGuestDword(address);
}

// Every guest load is mov eax, [r10] (41 8b 02), so a fault completes it as a zero read. With
// AbSwitch SRT_LOAD_CHECK, the load first looks the page up in the PageManager's table: a page
// that faults on reads (GPU-written) is read by SrtWalkerReadGuestDword instead, which saves the
// exception round trip (about 3.5 us, some 400 times a frame in UFC 6's fights). The walker keeps
// rdi, rsi, rdx and r8 live and r10 for the capture; rcx, r11 and rax are scratch here.
// An optional load (only block conditions use it) calls SrtWalkerReadOptionalDword, whose rax has
// bit 32 set for unknown; the fast path's 32-bit load clears it.
// The slow path of a guest load: rax = the read helper's result for the address in r10.
void EmitGuestSlowCall(Xbyak::CodeGenerator& code, bool optional) {
	// The walker's stack depth varies (values are thunks it calls): align for the Windows x64 call.
	code.push(code.rbp);
	code.mov(code.rbp, code.rsp);
	code.and_(code.rsp, -16);
	code.push(code.rdx);
	code.push(code.r8);
	code.push(code.r10);
	code.push(code.r10);
	code.sub(code.rsp, 32);
	code.mov(code.rcx, code.r10);
	code.mov(code.rax, optional ? reinterpret_cast<uint64_t>(&SrtWalkerReadOptionalDword)
	                            : reinterpret_cast<uint64_t>(&SrtWalkerReadGuestDword));
	code.call(code.rax);
	code.add(code.rsp, 32);
	code.pop(code.r10);
	code.pop(code.r10);
	code.pop(code.r8);
	code.pop(code.rdx);
	code.mov(code.rsp, code.rbp);
	code.pop(code.rbp);
}

void LoadGuest(Xbyak::CodeGenerator& code, const Xbyak::RegExp& address, bool optional = false) {
	constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;
	code.lea(code.r10, code.ptr[address]);
	// The walkers of a loaded shader cache compile before the PageManager exists: read its
	// regions when the walker runs.
	const auto*  lookup = PageManager::AccessLookup();
	Xbyak::Label load, slow, done;
	code.mov(code.rcx, reinterpret_cast<uint64_t>(&g_srt_load_check));
	code.cmp(code.byte[code.rcx], 0);
	code.je(load, Near);
	code.mov(code.r11, reinterpret_cast<uint64_t>(&lookup->regions));
	code.mov(code.r11, code.qword[code.r11]);
	code.test(code.r11, code.r11);
	code.jz(load, Near);
	code.mov(code.rcx, code.r10);
	code.shr(code.rcx, static_cast<int>(lookup->region_shift));
	code.cmp(code.rcx, static_cast<uint32_t>(lookup->region_count));
	code.jae(load, Near);
	code.mov(code.r11, code.qword[code.r11 + code.rcx * 8]);
	code.test(code.r11, code.r11);
	code.jz(load, Near);
	code.mov(code.rcx, code.r10);
	code.shr(code.rcx, static_cast<int>(lookup->page_shift));
	code.and_(code.ecx, lookup->page_mask);
	const auto page = code.rcx * static_cast<int>(lookup->page_stride);
	code.test(code.byte[code.r11 + page + lookup->pages_offset], lookup->access_mask);
	code.jnz(slow, Near);
	code.L(load);
	code.mov(code.eax, code.dword[code.r10]);
	code.jmp(done, Near);
	code.L(slow);
	EmitGuestSlowCall(code, optional);
	code.L(done);
}

// AbSwitch SRT_WALKER_FAST: environment switches read once.
// KYTY_VERIFY_WALKER=1 runs the reference and the fast walker on every walk and exits on a
// difference; KYTY_WALKER_PREFETCH adds the fast walker's entry prefetches.
bool EnvFlag(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && *value == '1';
}

// KYTY_WALKER_PREFETCH, read once (walkers are compiled with what it says):
//   unset, 0: no prefetch is emitted.
//   1:        the prefetches, unconditionally.
//   verify:   as 1, and every walk runs as under KYTY_VERIFY_WALKER=1: the reference walker,
//             which has no prefetch, and the fast one; one line and exit when they differ.
//   ab:       the prefetches behind a test of AbSwitch bits 56 and 57 in the generated code
//             (carrier DOWNLOAD_WINDOW_16K, inert only while bit 57 is set). Refused when bit 57
//             is clear at startup and when KYTY_SRT_WAIT_FIX=ab asks for the same carrier.
//             WalkSrt itself is unchanged.
enum class WalkerPrefetch : uint8_t { Off, On, Verify, Ab };

WalkerPrefetch WalkerPrefetchMode() {
	static const WalkerPrefetch mode = [] {
		const char* value = std::getenv("KYTY_WALKER_PREFETCH");
		if (value == nullptr) {
			return WalkerPrefetch::Off;
		}
		auto parsed = std::strcmp(value, "verify") == 0 ? WalkerPrefetch::Verify
		              : std::strcmp(value, "ab") == 0   ? WalkerPrefetch::Ab
		              : *value == '1'                   ? WalkerPrefetch::On
		                                                : WalkerPrefetch::Off;
		const char* refused = nullptr;
		if (parsed == WalkerPrefetch::Ab) {
			if (!Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_4K)) {
				refused = "AbSwitch bit 57 is clear, so carrier bit 56 selects the readback window";
			} else if (EnvIsAb("KYTY_SRT_WAIT_FIX")) {
				refused = "KYTY_SRT_WAIT_FIX=ab asks for the same carrier bit 56";
			}
		}
		if (refused != nullptr) {
			parsed = WalkerPrefetch::Off;
			std::printf("walker-prefetch: KYTY_WALKER_PREFETCH=%s -> off: ab refused, %s\n", value,
			            refused);
			std::fflush(stdout);
		} else if (parsed != WalkerPrefetch::Off) {
			std::printf("walker-prefetch: KYTY_WALKER_PREFETCH=%s -> %s\n", value,
			            parsed == WalkerPrefetch::On       ? "on"
			            : parsed == WalkerPrefetch::Verify ? "on, every walk verified"
			                                               : "on while AbSwitch bit 56 is set (and "
			                                                 "bit 57 stays set)");
			std::fflush(stdout);
		}
		return parsed;
	}();
	return mode;
}

// KYTY_WALKER_BATCH (integrated build 11), read once; walkers are compiled with what it says.
// A walk spends its time fetching code it runs once: every scalar SRT read is a call of its own
// thunk, some 130 bytes of code per read that no cache level below the last holds from one walk
// to the next. With the switch, the reads of a block that are plain guest loads (LoadAddressU32
// of a user-data base pair plus a constant, referenced there for the first time in the walk body)
// are not emitted as code: their operands go into a table behind the walker's code, and one
// routine that every walker shares (BatchRoutine) evaluates the block's run of them. It makes the
// stores of the thunk and of the walk body in the same order (capture, slot, state, flat SRT), so
// the scratch, the flat SRT and the captured addresses are the other variants' in every outcome;
// KYTY_VERIFY_WALKER compares them on every walk. Nothing is kept from one walk to the next.
//   unset, 0: off; walkers are compiled as before.
//   1:        the fast variant is compiled with the tables.
//   verify:   as 1, and every walk runs as under KYTY_VERIFY_WALKER=1: the reference walker and
//             the one with the tables; one line and exit when they differ.
//   ab:       a third variant with the tables is compiled beside the fast one; WalkSrt runs it
//             while AbSwitch bit 56 is set and bit 57 still keeps that carrier's own reader off
//             (the carrier of KYTY_WALKER_PREFETCH=ab and KYTY_SRT_WAIT_FIX=ab: they switch
//             together when two of them say `ab`). Refused when bit 57 is clear at startup.
// The fast variant must exist for any of it (AbSwitch SRT_WALKER_FAST when the walker is compiled).
enum class WalkerBatch : uint8_t { Off, On, Verify, Ab };

void PrintWalkerBatchStats() noexcept;

WalkerBatch WalkerBatchMode() {
	static const WalkerBatch mode = [] {
		const char* value = std::getenv("KYTY_WALKER_BATCH");
		if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0) {
			return WalkerBatch::Off;
		}
		auto        parsed = std::strcmp(value, "1") == 0        ? WalkerBatch::On
		                     : std::strcmp(value, "verify") == 0 ? WalkerBatch::Verify
		                     : std::strcmp(value, "ab") == 0     ? WalkerBatch::Ab
		                                                         : WalkerBatch::Off;
		const char* text   = parsed == WalkerBatch::On       ? "on"
		                     : parsed == WalkerBatch::Verify ? "on, every walk verified"
		                     : parsed == WalkerBatch::Ab
		                         ? "on while AbSwitch bit 56 is set (and bit 57 stays set)"
		                         : "off: the value is not 1, verify or ab";
		if (parsed == WalkerBatch::Ab &&
		    !Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_4K)) {
			parsed = WalkerBatch::Off;
			text   = "off: ab refused, AbSwitch bit 57 is clear, so carrier bit 56 selects the "
			         "readback window";
		}
		std::printf("walker-batch: KYTY_WALKER_BATCH=%s -> %s\n", value, text);
		std::fflush(stdout);
		if (parsed != WalkerBatch::Off) {
			std::atexit([] { PrintWalkerBatchStats(); });
			std::at_quick_exit([] { PrintWalkerBatchStats(); });
		}
		return parsed;
	}();
	return mode;
}

bool VerifyWalkerEnabled() {
	static const bool enabled = EnvFlag("KYTY_VERIFY_WALKER") ||
	                            WalkerPrefetchMode() == WalkerPrefetch::Verify ||
	                            WalkerBatchMode() == WalkerBatch::Verify;
	return enabled;
}

// Whether a walker compiled now may run its fast variant: the A/B harness (KYTY_AB_FILE) may set
// SRT_WALKER_FAST at any time, the verify mode runs both; otherwise the mask is fixed at startup.
bool FastWalkerWanted() {
	static const bool forced = [] {
		const char* ab_file = std::getenv("KYTY_AB_FILE");
		return VerifyWalkerEnabled() || (ab_file != nullptr && *ab_file != '\0');
	}();
	return forced || Common::AbSwitch::Enabled(Common::AbSwitch::SRT_WALKER_FAST);
}

class RuntimeValidator {
public:
	explicit RuntimeValidator(const ResourcePlan& program, RuntimeValueType type,
	                          bool wave_uniform = false)
	    : m_program(program), m_type(type), m_wave_uniform(wave_uniform) {}

	bool Run(Value value) { return Validate(value); }

private:
	bool ValidateArguments(const Inst& inst, bool require_uniform) {
		for (size_t index = 0; index < inst.NumArgs(); index++) {
			if (!Validate(inst.Arg(index), require_uniform)) return false;
		}
		return true;
	}

	bool Validate(Value value, bool require_uniform = true) {
		value = value.Resolve();
		// Host floating-point evaluation does not model shader rounding/denormal modes.
		if (m_type != RuntimeValueType::Any &&
		    TypesOverlap(value.GetType(), Type::F16 | Type::F32 | Type::F32x2)) {
			return false;
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) {
			if (!require_uniform) return true;
			switch (value.GetType()) {
				case Type::U1:
				case Type::U8:
				case Type::U16:
				case Type::U32:
				case Type::U64:
				case Type::F32: return true;
				default: return false;
			}
		}
		if (require_uniform && !m_active_mask.IsEmpty() && value == m_active_mask) return true;
		auto& validated = require_uniform ? m_validated_uniform : m_validated_dependencies;
		const bool cacheable = !require_uniform || m_active_mask.IsEmpty();
		if (cacheable && validated.contains(inst)) return true;
		if (!m_visiting.insert(inst).second) {
			return !require_uniform;
		}
		const auto lane_reads = m_lane_reads;
		const auto finish = [&](bool valid) {
			m_visiting.erase(inst);
			// A lane read can skip a cyclic operand under its own EXEC mask. Only
			// reuse uniform proofs which traversed the whole unmasked expression.
			if (valid && cacheable && (!require_uniform || lane_reads == m_lane_reads))
				validated.insert(inst);
			return valid;
		};
		const auto op = inst->GetOpcode();
		if (m_type == RuntimeValueType::ImmutableInteger &&
		    (op == ValueOpcode::ReadConst || BufferAccessOf(op) != BufferAccess::None ||
		     AddressOpcodeInfoOf(op).access != AddressAccess::None ||
		     ImageOpcodeInfoOf(op).access != ImageAccess::None ||
		     SharedAccessOf(op) != SharedAccess::None)) {
			return finish(false);
		}
		if (op == ValueOpcode::ReadConst) {
			const auto slot = inst->NumArgs() == 2 ? inst->Arg(1).Resolve() : Value {};
			if (inst->NumArgs() != 2 || inst->Arg(0).Resolve().TryInstruction() == nullptr ||
			    inst->Arg(0).Resolve().TryInstruction()->GetOpcode() !=
			        ValueOpcode::GetSrtResource ||
			    !slot.IsImmediate() || slot.GetType() != Type::U32 ||
			    slot.U32() >= m_program.srt_reads.size()) {
				return finish(false);
			}
			if (m_type != RuntimeValueType::Any) {
				const auto active_mask = m_active_mask;
				m_active_mask          = {};
				const bool valid       = Validate(m_program.srt_reads[slot.U32()].value);
				m_active_mask          = active_mask;
				if (!valid) return finish(false);
			}
		}
		if (!require_uniform) return finish(ValidateArguments(*inst, false));
		if (!m_active_mask.IsEmpty() && IsRuntimeSelect(op) && inst->NumArgs() == 3 &&
		    inst->Arg(0).Resolve() == m_active_mask) {
			// Empty EXEC reads lane zero, so ignored operands still require integer types.
			if (m_type != RuntimeValueType::Any && !Validate(inst->Arg(2), false)) {
				return finish(false);
			}
			return finish(Validate(inst->Arg(1)));
		}
		if (op == ValueOpcode::UndefU1 || op == ValueOpcode::UndefU32 || op == ValueOpcode::Void) {
			return finish(false);
		}
		if (op == ValueOpcode::GetUserData) {
			if (inst->NumArgs() != 1 || inst->Arg(0).GetType() != Type::ScalarReg) {
				return finish(false);
			}
			const auto reg = RegIndex(inst->Arg(0).ScalarRegister());
			if (reg < m_program.user_data_base ||
			    reg - m_program.user_data_base >= m_program.user_data_count) {
				return finish(false);
			}
			return finish(true);
		}
		if (op == ValueOpcode::GetShaderBase) {
			if (inst->NumArgs() != 0) {
				return finish(false);
			}
			return finish(true);
		}
		if (m_wave_uniform && op == ValueOpcode::GetBuiltin) {
			const auto axis = inst->NumArgs() == 2u ? inst->Arg(1).Resolve() : Value {};
			return finish(m_program.stage == ShaderType::Compute && inst->NumArgs() == 2u &&
			              inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::WorkgroupId)) &&
			              axis.IsImmediate() && axis.GetType() == Type::U32 && axis.U32() < 3u);
		}
		if (op == ValueOpcode::Phi) {
			const auto invariant = ResolveInvariantPhi(m_program, value);
			if (invariant.IsEmpty() ||
			    (m_type != RuntimeValueType::Any && !ValidateArguments(*inst, false))) {
				return finish(false);
			}
			return finish(Validate(invariant));
		}
		if (op == ValueOpcode::ReadFirstLane) {
			++m_lane_reads;
			if (inst->NumArgs() != 2 || inst->Arg(0).GetType() != Type::U32 ||
			    inst->Arg(1).GetType() != Type::U1) {
				return finish(false);
			}
			if (m_type != RuntimeValueType::Any && !Validate(inst->Arg(1), false)) {
				return finish(false);
			}
			const auto active_mask = m_active_mask;
			m_active_mask          = inst->Arg(1).Resolve();
			const bool valid       = Validate(inst->Arg(0));
			m_active_mask          = active_mask;
			return finish(valid);
		}
		if (op == ValueOpcode::GetSrtResource) {
			if (inst->NumArgs() != 0) {
				return finish(false);
			}
			return finish(true);
		}
		if (op == ValueOpcode::LoadAddressU32 || op == ValueOpcode::ReadConstBuffer ||
		    op == ValueOpcode::LoadBufferU32) {
			const auto  expected = op == ValueOpcode::LoadAddressU32
			                           ? ValueOpcode::GetAddressResource
			                           : ValueOpcode::GetBufferResource;
			const auto* handle = inst->NumArgs() != 0 ? inst->Arg(0).ResolveInstruction() : nullptr;
			if (!IsRawRead(m_program, *inst) || handle == nullptr ||
			    handle->GetOpcode() != expected) {
				return finish(false);
			}
			if (op == ValueOpcode::LoadBufferU32) {
				const auto guard = inst->Arg(4).Resolve();
				return finish(Validate(inst->Arg(0)) &&
				              ((!m_active_mask.IsEmpty() && guard == m_active_mask) || Validate(guard)));
			}
		} else if (op == ValueOpcode::CompositeExtractU64) {
			const auto index = inst->NumArgs() == 2 ? inst->Arg(1).Resolve() : Value {};
			if (!index.IsImmediate() || index.GetType() != Type::U32 || index.U32() >= 2u) {
				return finish(false);
			}
		} else if (op == ValueOpcode::CompositeExtractU32x2) {
			const auto* source = inst->NumArgs() == 2 ? inst->Arg(0).ResolveInstruction() : nullptr;
			const auto  index  = inst->NumArgs() == 2 ? inst->Arg(1).Resolve() : Value {};
			if (source == nullptr || !index.IsImmediate() || index.GetType() != Type::U32 ||
			    index.U32() >= 2u || source->GetOpcode() != ValueOpcode::CompositeConstructU32x2) {
				return finish(false);
			}
		}
		if (IsDescriptorHandle(op)) {
			size_t expected = 4u;
			if (op == ValueOpcode::GetImageResource) {
				expected = 8u;
			} else if (op == ValueOpcode::GetAddressResource) {
				expected = 2u;
			}
			if (inst->NumArgs() != expected) {
				return finish(false);
			}
		} else if (op != ValueOpcode::ReadConst && op != ValueOpcode::ReadConstBuffer &&
		           op != ValueOpcode::LoadAddressU32 && !IsRuntimeUniformOp(op)) {
			return finish(false);
		}
		return finish(ValidateArguments(*inst, true));
	}

	const ResourcePlan&             m_program;
	RuntimeValueType                m_type;
	bool                            m_wave_uniform;
	Value                           m_active_mask;
	std::unordered_set<const Inst*> m_visiting;
	std::unordered_set<const Inst*> m_validated_dependencies;
	std::unordered_set<const Inst*> m_validated_uniform;
	size_t                          m_lane_reads = 0;
};

// Emits one x86 function per plan. Each value, per EXEC-mask context, is a memoized thunk with a
// state byte (0 unevaluated, 1 unknown or in progress, 2 known, 3 a control Phi holding its first
// value) and a qword slot; a reference is `call thunk; cmp state, 2`. A value the walk body already
// referenced is tested first and its call runs out of line. Operands that are unknown, constant or
// plain user data are folded at emission. Registers: rdi user data, rsi flat buffer, rdx scratch
// plus m_bias, r8 capture cursor.
// The walker's code plus what AbSwitch SRT_PREWALK_MEMO needs to know about its inputs.
// KYTY_WALKER_MAP=<file> (diagnostic, 2026-12-24): where each compiled walker's code lies, so a
// sampler's bare JIT addresses can be named (combat-60/pkg-counters/tools/walker_map_join.py).
// Appended at walker creation: one W line per walker, one R line per region of a variant, one
// T line per thunk and (integrated build 9) one L line per guest load, named d<n> by the number of
// guest loads its address comes through. Compile-time only; the walk itself is untouched. The sink
// is a member of the walker's code object (WalkerCode::map), deliberately not a thread_local of
// this file (see the note at t_walker_shader).
// A walker's variants: the reference, the fast one (AbSwitch SRT_WALKER_FAST) and the fast one
// with tables (KYTY_WALKER_BATCH). The map names them ref, fast and batch.
enum class WalkerVariant : uint8_t { Reference, Fast, Batch };

struct WalkerMapRegion {
	char             kind; // 'R' region, 'T' thunk
	std::string_view name; // region name or the thunk's value opcode
	WalkerVariant    variant;
	size_t           offset; // code offset where it starts
};

void NoteWalkerMap(std::vector<WalkerMapRegion>* map, char kind, std::string_view name,
                   WalkerVariant variant, size_t offset) {
	if (map != nullptr) [[unlikely]] {
		map->push_back({kind, name, variant, offset});
	}
}

const char* WalkerMapPath() {
	static const char* const path = [] {
		const char* value = std::getenv("KYTY_WALKER_MAP");
		return value != nullptr && *value != '\0' ? value : nullptr;
	}();
	return path;
}

// Integrated build 9, with KYTY_WALKER_MAP only: what a sampled run needs beside the map to say
// where inside the walkers the time goes.
//  - <file>.code: each walker's code as it runs, appended at its creation as one record
//    (u64 sequence, u64 base, u64 size, then the bytes), so the instruction at a sample's address
//    can be decoded offline.
//  - an H line at the head of the map: the addresses the generated code refers to.
//  - <file>.calls: per walker its walks and the guest reads those walks captured, rewritten whole
//    about every 4 s and when the process ends by itself ("seq walks reads" per line, walkers
//    that never ran left out). The counts are plain (not locked) additions: exact while one
//    thread walks, as the command processor does.
// The three files are started anew by the first walker a process compiles (the map used to be
// appended to whatever the file held).
struct WalkerMapCounts {
	std::atomic<uint64_t> walks {0};
	std::atomic<uint64_t> reads {0};
};

std::mutex                  g_walker_map_mutex;
uint64_t                    g_walker_map_sequence = 0;
std::deque<WalkerMapCounts> g_walker_map_counts; // By sequence; elements never move.

// Appends one snapshot of every walker's walks and captured reads to <map>.calls:
//   S ns=<steady clock> unix_ms=<wall clock> walkers=<lines that follow>
//   <sequence> <walks> <captured reads>      (walkers that have walked, totals since the start)
//   E
// ns is std::chrono::steady_clock, which this toolchain's library reads from
// QueryPerformanceCounter (ns = counter * 1e9 / frequency): the sampler's frame rows carry the
// same counter, so two snapshots give the walks of the frames between them. A snapshot without its
// E line was cut off by the end of the process.
void WriteWalkerCalls() {
	const std::lock_guard lock(g_walker_map_mutex);
	std::string           text;
	uint64_t              lines = 0;
	for (size_t seq = 0; seq < g_walker_map_counts.size(); seq++) {
		const auto walks = g_walker_map_counts[seq].walks.load(std::memory_order_relaxed);
		if (walks != 0) {
			text += fmt::format("{} {} {}\n", seq, walks,
			                    g_walker_map_counts[seq].reads.load(std::memory_order_relaxed));
			lines++;
		}
	}
	const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                    std::chrono::steady_clock::now().time_since_epoch())
	                    .count();
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	text = fmt::format("S ns={} unix_ms={} walkers={}\n", ns, unix_ms, lines) + text + "E\n";
	std::FILE* const file = std::fopen((std::string(WalkerMapPath()) + ".calls").c_str(), "ab");
	if (file == nullptr) return;
	std::fwrite(text.data(), 1, text.size(), file);
	std::fclose(file);
}

void NoteWalkerMapWalk(WalkerMapCounts& counts, uint64_t reads) {
	const auto relaxed = std::memory_order_relaxed;
	counts.walks.store(counts.walks.load(relaxed) + 1, relaxed);
	counts.reads.store(counts.reads.load(relaxed) + reads, relaxed);
	static std::atomic<uint64_t> total {0};
	const uint64_t               n = total.load(relaxed) + 1;
	total.store(n, relaxed);
	if ((n & 0xfffu) != 0) return;
	static std::atomic<int64_t> next_ms {0};
	const int64_t               now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
	                           .count();
	int64_t due = next_ms.load(relaxed);
	if (now_ms >= due && next_ms.compare_exchange_strong(due, now_ms + 4000, relaxed)) {
		WriteWalkerCalls();
	}
}

// What a W line says of its walker beside the code. The routine of KYTY_WALKER_BATCH is written
// as a walker of its own (hash 0, stage -1), so its samples can be named like any walker's.
struct WalkerMapIdentity {
	uint64_t hash        = 0;
	int      stage       = -1;
	uint64_t plan        = 0;
	size_t   fast_entry  = 0;
	size_t   batch_entry = 0;
};

uint64_t BatchRoutineAddress();

WalkerMapCounts* WriteWalkerMap(const WalkerMapIdentity& identity, const Xbyak::CodeGenerator& code,
                                const std::vector<WalkerMapRegion>& regions) {
	const std::lock_guard lock(g_walker_map_mutex);
	uint64_t&             sequence = g_walker_map_sequence;
	// One slot per sequence number, whether or not the files can be written.
	auto* const counts = &g_walker_map_counts.emplace_back();
	// The process's first walker starts the three files anew: the addresses of another run mean
	// nothing in this one.
	const char* const mode = sequence == 0 ? "wb" : "ab";
	if (sequence == 0) {
		std::remove((std::string(WalkerMapPath()) + ".calls").c_str());
	}
	std::FILE* const file = std::fopen(WalkerMapPath(), mode);
	if (file == nullptr) {
		sequence++;
		return counts;
	}
	if (sequence == 0) {
		// A last snapshot of the counts when the process ends by itself (a run that is stopped
		// from outside keeps the periodic ones, one every 4 s of walking).
		std::atexit([] { WriteWalkerCalls(); });
		std::at_quick_exit([] { WriteWalkerCalls(); });
		std::fprintf(file,
		             "H read_guest=%" PRIx64 " read_optional=%" PRIx64 " load_check=%" PRIx64
		             " lookup_regions=%" PRIx64,
		             reinterpret_cast<uint64_t>(&SrtWalkerReadGuestDword),
		             reinterpret_cast<uint64_t>(&SrtWalkerReadOptionalDword),
		             reinterpret_cast<uint64_t>(&g_srt_load_check),
		             reinterpret_cast<uint64_t>(&PageManager::AccessLookup()->regions));
		if (WalkerBatchMode() != WalkerBatch::Off) {
			// The routine every table run calls (mov rax, imm64; call rax).
			std::fprintf(file, " batch_routine=%" PRIx64, BatchRoutineAddress());
		}
		std::fputc('\n', file);
	}
	if (std::FILE* const bytes = std::fopen((std::string(WalkerMapPath()) + ".code").c_str(), mode);
	    bytes != nullptr) {
		const uint64_t header[3] {sequence, reinterpret_cast<uint64_t>(code.getCode()),
		                          code.getSize()};
		std::fwrite(header, sizeof(header), 1, bytes);
		std::fwrite(code.getCode(), 1, code.getSize(), bytes);
		std::fclose(bytes);
	}
	const auto base    = reinterpret_cast<uint64_t>(code.getCode());
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	// plan = the ResourcePlan's address: the plan id of this process.
	std::fprintf(file,
	             "W seq=%" PRIu64 " base=%" PRIx64 " size=%zx fast_entry=%zx hash=%016" PRIx64
	             " stage=%d plan=%" PRIx64 " unix_ms=%lld",
	             sequence, base, code.getSize(), identity.fast_entry, identity.hash, identity.stage,
	             identity.plan, static_cast<long long>(unix_ms));
	if (identity.batch_entry != 0) {
		// KYTY_WALKER_BATCH=ab: where the third variant starts.
		std::fprintf(file, " batch_entry=%zx", identity.batch_entry);
	}
	std::fputc('\n', file);
	for (const auto& region: regions) {
		std::fprintf(file, "%c seq=%" PRIu64 " offset=%zx variant=%s name=%.*s\n", region.kind,
		             sequence, region.offset,
		             region.variant == WalkerVariant::Batch  ? "batch"
		             : region.variant == WalkerVariant::Fast ? "fast"
		                                                     : "ref",
		             static_cast<int>(region.name.size()), region.name.data());
	}
	std::fclose(file);
	sequence++;
	return counts;
}

struct WalkerCode final : Xbyak::CodeGenerator {
	WalkerCode(): Xbyak::CodeGenerator(4096, Xbyak::AutoGrow) {}
	std::vector<WalkerMapRegion>* map = nullptr; // KYTY_WALKER_MAP, while compiling only
	WalkerMapCounts*              counts = nullptr; // KYTY_WALKER_MAP: this walker's counts
	uint64_t user_data_mask       = 0;     // user-data DWORDs the walker reads
	bool     user_data_mask_valid = false; // all of them are below 64
	// AbSwitch SRT_WALKER_FAST: code offset of the fast variant's entry (0: not compiled). The
	// reference variant starts at offset 0 of the same buffer, so SrtWalkerLoadLength covers both.
	size_t fast_entry = 0;
	// KYTY_WALKER_BATCH=ab: code offset of the variant with tables (0: not compiled as a third
	// variant; with =1 and =verify the fast variant itself has the tables).
	size_t batch_entry = 0;
};

// One read of a table of KYTY_WALKER_BATCH, as the shared routine reads it. state, slot and base
// are the displacements from rdx (the scratch plus the walker's bias) of the value's state byte,
// of its slot and of the slot that holds its user-data base; constant is added to the base;
// dest is the byte offset in the flat SRT that receives the value's low DWORD.
struct BatchEntry {
	int32_t state;
	int32_t slot;
	int32_t base;
	int32_t constant;
	int32_t dest;
};
static_assert(sizeof(BatchEntry) == 20);

// Compile-time totals of KYTY_WALKER_BATCH for the line at exit and for tests: variants compiled
// with tables, their table runs and the reads in them, and the scalar SRT reads of those variants
// that stayed code (a value referenced before, a read through another read, a buffer read, ...).
std::atomic<uint64_t> g_batch_walkers {0};
std::atomic<uint64_t> g_batch_runs {0};
std::atomic<uint64_t> g_batch_reads {0};
std::atomic<uint64_t> g_batch_code_reads {0};
// Run-time counts of the routine's paths beside the plain one, added by the routine itself
// without a lock (walks of two threads can lose a count; they say which paths ran, and how often
// about): a value another value's thunk had evaluated, a page that was not the cached one, the
// read helper for a page with a read watcher, and an address with a bit above 47.
uint64_t g_batch_evaluated = 0;
uint64_t g_batch_misses    = 0;
uint64_t g_batch_slow      = 0;
uint64_t g_batch_unknown   = 0;

void PrintWalkerBatchStats() noexcept {
	std::printf("walker-batch: exit walkers=%" PRIu64 " runs=%" PRIu64 " table_reads=%" PRIu64
	            " code_reads=%" PRIu64 " ran: evaluated=%" PRIu64 " page_misses=%" PRIu64
	            " helper_reads=%" PRIu64 " unknown=%" PRIu64 "\n",
	            g_batch_walkers.load(), g_batch_runs.load(), g_batch_reads.load(),
	            g_batch_code_reads.load(), g_batch_evaluated, g_batch_misses, g_batch_slow,
	            g_batch_unknown);
	std::fflush(stdout);
}

// The routine of KYTY_WALKER_BATCH, one for the process. In: r11 = the first entry of a run,
// r9 = the run's end; rdi, rsi, rdx, r8 and rbx as in the fast walker that calls it. Out: eax = 0,
// or 1 when a value has no result (the caller fails the walk, as it does after a thunk that left
// its state at 1). It uses rax, rcx, r9, r10 and r11, which the walk body keeps nothing in.
// For each entry it does what the body's Fetch, the read's thunk (EmitRead for LoadAddressU32 with
// a cached page implying the 48-bit test, LoadGuestFast, EmitColdLoads) and the body's store do:
//   state 0: the address is the base slot plus the constant; the page test against rbx and, on a
//            miss, the lookup of EmitColdLoads with the same decisions in the same order; the
//            load is mov eax, [r10] (41 8b 02), the form the exception handler completes
//            (SrtWalkerLoadLength knows this routine's range); then the capture, the slot and
//            state 2. The thunk's state 1 is stored only where it can be seen afterwards: when
//            the 48-bit test fails and the value stays without a result.
//   state 2: the slot's value. Any other state: no result.
//   then the value's low DWORD goes to the flat SRT.
struct BatchRoutine final : Xbyak::CodeGenerator {
	BatchRoutine(): Xbyak::CodeGenerator(4096, Xbyak::AutoGrow) {
		auto&       c      = *this;
		const auto  Near   = Xbyak::CodeGenerator::T_NEAR;
		const auto* lookup = PageManager::AccessLookup();
		const int   shift  = static_cast<int>(lookup->page_shift);
		const auto  field  = [&c](size_t offset) { return c.dword[c.r11 + offset]; };
		// rax is free wherever a path is counted; no flag is live there.
		const auto count = [&c](const uint64_t& counter) {
			c.mov(c.rax, reinterpret_cast<uint64_t>(&counter));
			c.inc(c.qword[c.rax]);
		};
		Xbyak::Label loop, evaluated, load, done, store, miss, cache, reload, slow, unknown, failed;
		c.L(loop);
		c.movsxd(c.rcx, field(offsetof(BatchEntry, state)));
		c.cmp(c.byte[c.rdx + c.rcx], 0);
		c.jne(evaluated, Near);
		c.movsxd(c.rax, field(offsetof(BatchEntry, base)));
		c.mov(c.r10, c.qword[c.rdx + c.rax]);
		c.movsxd(c.rax, field(offsetof(BatchEntry, constant)));
		c.add(c.r10, c.rax);
		c.mov(c.rax, c.r10);
		c.shr(c.rax, shift);
		c.cmp(c.rax, c.rbx);
		c.jne(miss, Near);
		c.L(load);
		load_offset = c.getSize();
		c.mov(c.eax, c.dword[c.r10]);
		c.L(done);
		c.mov(c.qword[c.r8], c.r10);
		c.add(c.r8, 8);
		c.movsxd(c.r10, field(offsetof(BatchEntry, slot)));
		c.mov(c.qword[c.rdx + c.r10], c.rax);
		c.mov(c.byte[c.rdx + c.rcx], 2);
		c.L(store);
		c.movsxd(c.rcx, field(offsetof(BatchEntry, dest)));
		c.mov(c.dword[c.rsi + c.rcx], c.eax);
		c.add(c.r11, static_cast<uint32_t>(sizeof(BatchEntry)));
		c.cmp(c.r11, c.r9);
		c.jb(loop, Near);
		c.xor_(c.eax, c.eax);
		c.ret();
		c.L(evaluated);
		c.cmp(c.byte[c.rdx + c.rcx], 2);
		c.jne(failed, Near);
		count(g_batch_evaluated);
		c.movsxd(c.r10, field(offsetof(BatchEntry, slot)));
		c.mov(c.rax, c.qword[c.rdx + c.r10]);
		c.jmp(store, Near);
		// The page is not the cached one: EmitColdLoads, with rax and rcx as its scratch (the
		// state's displacement is read again before the entry goes on).
		cold_offset = c.getSize();
		c.L(miss);
		count(g_batch_misses);
		c.mov(c.rcx, c.r10);
		c.shr(c.rcx, 48);
		c.jnz(unknown, Near);
		c.mov(c.rcx, c.r10);
		c.shr(c.rcx, static_cast<int>(lookup->region_shift));
		c.cmp(c.rcx, static_cast<uint32_t>(lookup->region_count));
		c.jae(reload, Near);
		c.mov(c.rax, reinterpret_cast<uint64_t>(&g_srt_load_check));
		c.cmp(c.byte[c.rax], 0);
		c.je(cache, Near);
		c.mov(c.rax, reinterpret_cast<uint64_t>(&lookup->regions));
		c.mov(c.rax, c.qword[c.rax]);
		c.test(c.rax, c.rax);
		c.jz(reload, Near);
		c.mov(c.rax, c.qword[c.rax + c.rcx * 8]);
		c.test(c.rax, c.rax);
		c.jz(reload, Near);
		c.mov(c.rcx, c.r10);
		c.shr(c.rcx, shift);
		c.and_(c.ecx, lookup->page_mask);
		const auto page = c.rcx * static_cast<int>(lookup->page_stride);
		c.test(c.byte[c.rax + page + lookup->pages_offset], lookup->access_mask);
		c.jnz(slow, Near);
		c.L(cache);
		c.mov(c.rbx, c.r10);
		c.shr(c.rbx, shift);
		c.L(reload);
		c.movsxd(c.rcx, field(offsetof(BatchEntry, state)));
		c.jmp(load, Near);
		c.L(slow);
		count(g_batch_slow);
		// The helper keeps rbx, rsi and rdi; EmitGuestSlowCall saves rdx, r8 and r10 and aligns
		// the stack whatever its depth.
		c.push(c.r9);
		c.push(c.r11);
		EmitGuestSlowCall(c, false);
		c.pop(c.r11);
		c.pop(c.r9);
		// The read helper may have changed page states: forget the cached page.
		c.mov(c.rbx, ~uint64_t {0});
		c.movsxd(c.rcx, field(offsetof(BatchEntry, state)));
		c.jmp(done, Near);
		c.L(unknown);
		count(g_batch_unknown);
		c.movsxd(c.rcx, field(offsetof(BatchEntry, state)));
		c.mov(c.byte[c.rdx + c.rcx], 1);
		c.L(failed);
		c.mov(c.eax, 1);
		c.ret();
		readyRE();
		EXIT_IF(Xbyak::GetError() != 0);
	}
	size_t load_offset = 0; // the guest load
	size_t cold_offset = 0; // the page lookup and the helper call
};

// Written once, when the routine is made; SrtWalkerLoadLength reads them on the faulting thread.
std::atomic<uint64_t> g_batch_routine_base {0};
std::atomic<uint64_t> g_batch_routine_size {0};

const BatchRoutine& GetBatchRoutine() {
	static const BatchRoutine* const routine = [] {
		// Never freed: walkers that call it live as long as the process.
		auto* made = new BatchRoutine();
		g_batch_routine_base.store(reinterpret_cast<uint64_t>(made->getCode()));
		g_batch_routine_size.store(made->getSize());
		return made;
	}();
	return *routine;
}

uint64_t BatchRoutineAddress() {
	return reinterpret_cast<uint64_t>(GetBatchRoutine().getCode());
}

// KYTY_WALKER_MAP: the routine as a walker of its own, once, before the first walker that calls it.
void NoteBatchRoutineInMap() {
	static const bool written = [] {
		const auto&                        routine = GetBatchRoutine();
		const std::vector<WalkerMapRegion> regions {
		    {'R', "batch_loop", WalkerVariant::Batch, 0},
		    {'L', "d1", WalkerVariant::Batch, routine.load_offset},
		    {'R', "batch_cold", WalkerVariant::Batch, routine.cold_offset},
		    {'R', "end", WalkerVariant::Batch, routine.getSize()},
		};
		WriteWalkerMap({}, routine, regions);
		return true;
	}();
	static_cast<void>(written);
}

// The fast variant (AbSwitch SRT_WALKER_FAST) emits the same thunks, states, slots, captures and
// scratch stores as the reference, so both produce identical scratch, flat SRT and captures. It
// differs in:
// - rbx (saved at entry) holds the page number (address >> page_shift) of the last guest page this
//   walk found readable without the slow path, or -1. A load from that page skips the lookup. Only
//   verdicts that cannot change during the walk are kept: the load check is off, or the page's
//   region exists and its access-watcher byte is zero (read watchers are only added on the GPU
//   thread, which is running this walk; every slow-path call forgets the page anyway). Pages that
//   are cached lie below region_count << region_shift (2^44), so a hit also passes
//   LoadAddressU32's 48-bit test, which therefore moves to the miss path.
// - The lookup and the slow path run out of line; the guest load stays mov eax, [r10] in the thunk.
// - State bytes and the flat SRT are zeroed with SSE stores (WalkSrt resizes the flat SRT only).
// - KYTY_WALKER_PREFETCH=1: prefetcht0 of every 16-byte group of constant offsets read from each
//   user-data base pair, right after the base is formed (no architectural effect).
class WalkerCompiler {
public:
	// batch: KYTY_WALKER_BATCH, the fast variant with tables.
	WalkerCompiler(ResourcePlan& plan, Xbyak::CodeGenerator& code, bool fast = false,
	               bool batch = false)
	    : m_plan(plan), m_code(code), m_fast(fast), m_batch(fast && batch), m_memo(1) {}

	void Compile(std::span<const Value> values);

private:
	enum class Kind : uint8_t { Unknown, Constant, UserData, ShaderBase, Node };
	struct Operand {
		Kind     kind  = Kind::Unknown;
		uint64_t value = 0;

		bool operator==(const Operand& other) const = default;
	};
	// masked: the operand depends on its context's EXEC mask, so it is not the root context's.
	struct Ref {
		Operand operand;
		bool    masked = false;
	};
	struct Node {
		const Inst*          inst    = nullptr;
		uint32_t             context = 0;
		Operand              result;
		std::vector<Operand> args;
		uint32_t             slot = 0, state = 0;
		Xbyak::Label         label;
		bool                 pending = true, referenced = false, masked = false, called = false;
		// Only block conditions use the value, so it may read as unknown (EmitRead).
		bool optional = false;
	};
	// KYTY_WALKER_BATCH: one run of reads, emitted behind the code.
	struct Table {
		Xbyak::Label            begin;
		std::vector<BatchEntry> entries;
	};
	// An out-of-line thunk call for a walk body reference to a value the body referenced before.
	struct Stub {
		Operand             operand;
		const Xbyak::Label* unknown = nullptr;
		Xbyak::Label        entry, back;
	};
	// The fast variant's out-of-line page lookup of one guest load: miss is entered with r10 = the
	// address; it continues at load (the thunk's mov eax, [r10]) or, after the slow path, at done.
	struct ColdLoad {
		Xbyak::Label miss, load, done;
		bool         optional = false;
		bool         check48  = false; // LoadAddressU32's 48-bit test, implied on the hot path
	};

	static constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;

	// The scratch address at offset; offsets m_reach to m_reach + 255 take 8-bit displacements.
	Xbyak::RegExp At(size_t offset) const { return m_code.rdx - m_bias + offset; }

	bool Thunk(uint32_t index) const {
		const auto& node = m_nodes[index];
		return node.referenced || node.result == Operand {Kind::Node, index};
	}
	static bool MayBeUnknown(const Operand& operand) {
		return operand.kind == Kind::Unknown || operand.kind == Kind::Node;
	}
	WalkerVariant Variant() const {
		return m_batch  ? WalkerVariant::Batch
		       : m_fast ? WalkerVariant::Fast
		                : WalkerVariant::Reference;
	}

	uint32_t Context(Value mask) {
		mask = mask.Resolve();
		const auto found = std::ranges::find(m_masks, mask);
		if (found != m_masks.end()) return static_cast<uint32_t>(found - m_masks.begin());
		m_masks.push_back(mask);
		m_memo.emplace_back();
		return static_cast<uint32_t>(m_masks.size() - 1u);
	}

	void AddOutput(Value value, uint32_t gate);
	void Consume(std::vector<std::vector<uint32_t>>& gates);
	Ref Evaluate(Value value, uint32_t context);
	Operand Analyze(uint32_t index);
	Operand AnalyzeRead(Node& node, const auto& arg, Operand self);
	void Layout();
	void Gate(std::vector<uint32_t>& gates, const Xbyak::Label& skip);
	void Zero(uint32_t offset, uint32_t size);
	void Branch(const Operand& operand, const Xbyak::Label& unknown);
	void Load(const Xbyak::Reg64& reg, const Operand& operand);
	void Base(const Operand& low, const Operand& high);
	void Fetch(const Operand& operand, const Xbyak::Label& unknown);
	void Set(void (Xbyak::CodeGenerator::*condition)(const Xbyak::Operand&));
	void Store(const Node& node);
	void EmitNode(uint32_t index);
	void EmitRead(const Node& node);
	void EmitStrict(const Node& node);
	// KYTY_WALKER_MAP: through how many guest loads an operand's value comes (0: none).
	uint32_t ReadDepth(const Operand& operand);
	// Fast variant (m_fast) helpers.
	template <class Address>
	void ZeroFast(const Address& at, uint32_t offset, uint32_t size);
	void LoadGuestFast(bool optional, bool check48);
	void EmitColdLoads();
	void EmitPrefetches(uint64_t low, uint64_t high);
	// Whether a cached page (below region_count << region_shift) implies a clear bit 48+ address.
	static bool CachedPageImplies48();
	// KYTY_WALKER_BATCH (m_batch) helpers.
	bool BatchRead(const Operand& operand, BatchEntry& entry) const;
	void FlushBatch(std::vector<BatchEntry>& run, const Xbyak::Label& unknown);
	void EmitBatchTables();

	ResourcePlan&                                     m_plan;
	Xbyak::CodeGenerator&                             m_code;
	bool                                              m_fast = false;
	bool                                              m_batch = false;
	std::deque<Table>                                 m_tables;
	std::deque<ColdLoad>                              m_cold_loads;
	uint32_t                                          m_prefetches = 0;
	std::vector<Value>                                m_masks {Value {}};
	std::deque<Node>                                  m_nodes;
	// Node index per value, per mask context.
	std::vector<std::unordered_map<const Inst*, uint32_t>> m_memo;
	std::unordered_map<const Inst*, Value>               m_invariant_phis;
	std::vector<Value>                                m_outputs;
	std::vector<std::vector<uint32_t>>                m_output_gates;
	// Per user-data base pair of a read, the scratch slot holding the base for the walk.
	std::map<std::pair<uint64_t, uint64_t>, uint32_t> m_bases;
	std::deque<Stub>                                  m_stubs;
	Xbyak::Label                                      m_ret;
	uint32_t m_shader_base = 0, m_reach = 0, m_states = 0, m_states_end = 0, m_bias = 0;
	uint32_t m_user_data = 0, m_captures = 0;
	uint64_t m_user_mask = 0;     // user-data DWORDs Load reads (bit i = DWORD i), when all are < 64
	bool     m_user_wide = false; // a read DWORD is >= 64: m_user_mask is incomplete
	bool     m_body = true;
	// KYTY_WALKER_MAP (null without it): the map's sink, and ReadDepth's results per node.
	std::vector<WalkerMapRegion>* m_map = nullptr;
	std::vector<int32_t>          m_depths;
};

uint32_t WalkerCompiler::ReadDepth(const Operand& operand) {
	if (operand.kind != Kind::Node) return 0;
	const auto index = static_cast<size_t>(operand.value);
	if (m_depths.size() < m_nodes.size()) m_depths.resize(m_nodes.size(), -1);
	if (m_depths[index] >= 0) return static_cast<uint32_t>(m_depths[index]);
	m_depths[index]   = 0; // A value that refers to itself (a phi) adds nothing.
	const auto& node  = m_nodes[index];
	uint32_t    depth = 0;
	if (node.result != Operand {Kind::Node, static_cast<uint64_t>(index)}) {
		depth = ReadDepth(node.result); // Folded to another operand.
	} else {
		for (const auto& arg: node.args)
			depth = std::max(depth, ReadDepth(arg));
		const auto op = node.inst->GetOpcode();
		// The opcodes EmitRead emits a guest load for.
		if (op == ValueOpcode::LoadAddressU32 || op == ValueOpcode::ReadConstBuffer ||
		    op == ValueOpcode::LoadBufferU32) {
			depth++;
		}
	}
	m_depths[index] = static_cast<int32_t>(depth);
	return depth;
}

void WalkerCompiler::AddOutput(Value value, uint32_t gate) {
	const auto* inst = value.Resolve().TryInstruction();
	if (inst == nullptr) return;
	auto index = inst->WalkOutput();
	if (index >= m_outputs.size() || m_outputs[index].TryInstruction() != inst) {
		index = static_cast<uint32_t>(m_outputs.size());
		inst->SetWalkOutput(index);
		m_outputs.push_back(value.Resolve());
		m_output_gates.emplace_back();
	}
	m_output_gates[index].push_back(gate);
}

// Mirrors MaterializeResources: each descriptor it reads back is gated by the activity of the
// resource root that needs it, and so are an indirect root's selector values.
void WalkerCompiler::Consume(std::vector<std::vector<uint32_t>>& gates) {
	const auto& sources = m_plan.descriptor_sources;
	const auto  consume = [&](uint32_t root) {
		if (root >= sources.size()) return;
		const auto& indirect = sources[root].indirect_descriptor;
		if (!indirect) {
			gates[root].push_back(root);
			return;
		}
		const auto add = [&](uint32_t source) {
			if (source < sources.size()) gates[source].push_back(root);
		};
		if (indirect->sources.empty()) {
			add(indirect->table_source);
			if (indirect->selector) {
				add(indirect->selector->source);
				if (indirect->selector->rows) add(indirect->selector->rows->source);
			}
		}
		for (const auto source: indirect->sources) add(source);
		AddOutput(indirect->key_count, root);
		AddOutput(indirect->selector_first, root);
		AddOutput(indirect->selector_mask, root);
	};
	for (const auto& buffer: m_plan.info.buffers) consume(buffer.source);
	for (const auto& image: m_plan.info.images) consume(image.source);
	for (const auto& sampler: m_plan.info.samplers) {
		const auto* indirect = sampler.source < sources.size() && sources[sampler.source].indirect_descriptor
		    ? &*sources[sampler.source].indirect_descriptor : nullptr;
		if (indirect == nullptr || indirect->sources.empty()) {
			consume(sampler.source);
		} else if (indirect->sources[0] < sources.size()) {
			gates[indirect->sources[0]].push_back(indirect->sources[0]);
		}
	}
	const auto& fill = m_plan.uniform_fill;
	if (fill.fill.words != 0) {
		AddOutput(fill.pattern_size, UINT32_MAX);
		AddOutput(fill.element_count, UINT32_MAX);
		for (const auto value: fill.values) AddOutput(value, UINT32_MAX);
	}
}

WalkerCompiler::Ref WalkerCompiler::Evaluate(Value value, uint32_t context) {
	value = value.Resolve();
	if (value.IsEmpty()) return {};
	if (value.IsImmediate()) {
		uint64_t bits = 0;
		return ImmediateBits(value, bits) ? Ref {{Kind::Constant, bits}} : Ref {};
	}
	const auto mask = m_masks[context];
	if (context != 0 && value == mask) return {{Kind::Constant, 1u}, true};
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return {};
	const auto op = inst->GetOpcode();
	if (context != 0 && IsRuntimeSelect(op) && inst->NumArgs() == 3 && inst->Arg(0).Resolve() == mask) {
		return {Evaluate(inst->Arg(1), context).operand, true};
	}
	switch (op) {
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::ConditionRef: return Evaluate(inst->Arg(0), context);
		case ValueOpcode::CompositeExtractU32x2: {
			const auto* source = inst->Arg(0).ResolveInstruction();
			const auto  index  = inst->Arg(1).Resolve();
			if (source == nullptr || source->GetOpcode() != ValueOpcode::CompositeConstructU32x2 ||
			    !index.IsImmediate() || index.GetType() != Type::U32 || index.U32() >= 2u) return {};
			return Evaluate(source->Arg(index.U32()), context);
		}
		case ValueOpcode::ReadFirstLane:
			// The lane read does not depend on the EXEC mask it is read under.
			return {Evaluate(inst->Arg(0), Context(inst->Arg(1))).operand};
		case ValueOpcode::GetUserData: {
			const auto reg = RegIndex(inst->Arg(0).ScalarRegister());
			if (reg < m_plan.user_data_base || reg - m_plan.user_data_base >= m_plan.user_data_count) return {};
			return {{Kind::UserData, reg - m_plan.user_data_base}};
		}
		case ValueOpcode::GetShaderBase: return {{Kind::ShaderBase}};
		case ValueOpcode::Phi:
			if (!m_plan.control_phi_predecessors.contains(inst)) {
				const auto [invariant, inserted] = m_invariant_phis.try_emplace(inst);
				if (inserted) invariant->second = ResolveInvariantPhi(m_plan, value);
				return invariant->second.IsEmpty() ? Ref {} : Evaluate(invariant->second, context);
			}
			break;
		default: break;
	}
	const auto [found, inserted] = m_memo[context].try_emplace(inst, static_cast<uint32_t>(m_nodes.size()));
	const auto index = found->second;
	if (!inserted) {
		auto& node = m_nodes[index];
		if (!node.pending) return {node.result, node.masked};
		// A cycle: the thunk reads as unknown while it runs.
		node.referenced = true;
		return {{Kind::Node, index}, context != 0};
	}
	auto& node   = m_nodes.emplace_back();
	node.inst    = inst;
	node.context = context;
	node.result  = Analyze(index);
	node.pending = false;
	if (context != 0 && !node.masked && !node.referenced) {
		node.result = Evaluate(value, 0).operand;
		return {node.result};
	}
	return {node.result, node.masked};
}

WalkerCompiler::Operand WalkerCompiler::Analyze(uint32_t index) {
	auto&       node = m_nodes[index];
	const auto& inst = *node.inst;
	const auto  self = Operand {Kind::Node, index};
	const auto  arg  = [&](Value value) {
		const auto ref = Evaluate(value, node.context);
		node.masked |= ref.masked;
		return ref.operand;
	};
	const auto constant = [](uint64_t value) { return Operand {Kind::Constant, value}; };
	switch (inst.GetOpcode()) {
		case ValueOpcode::Phi: {
			bool known = false;
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				node.args.push_back(arg(inst.Arg(i)));
				known |= node.args.back().kind != Kind::Unknown;
			}
			return known ? self : Operand {};
		}
		case ValueOpcode::LoadAddressU32:
		case ValueOpcode::ReadConstBuffer:
		case ValueOpcode::LoadBufferU32: return AnalyzeRead(node, arg, self);
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32: {
			const auto predicate = arg(inst.Arg(0));
			if (predicate.kind == Kind::Unknown) return {};
			if (predicate.kind == Kind::Constant) return arg(inst.Arg(predicate.value != 0u ? 1 : 2));
			node.args = {predicate, arg(inst.Arg(1)), arg(inst.Arg(2))};
			return node.args[1].kind == Kind::Unknown && node.args[2].kind == Kind::Unknown ? Operand {} : self;
		}
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32: {
			// No U32 is below zero and every U32 is at least zero, including an unknown loop-carried
			// or varying lane value. args[0] is that zero-tested bound.
			const bool less  = inst.GetOpcode() == ValueOpcode::ULessThan32;
			const auto bound = arg(inst.Arg(less ? 1 : 0));
			if (bound.kind == Kind::Unknown) return {};
			if (bound.kind == Kind::Constant && static_cast<uint32_t>(bound.value) == 0u) return constant(!less);
			node.args = {bound, arg(inst.Arg(less ? 0 : 1))};
			return node.args[1].kind == Kind::Unknown && bound.kind == Kind::Constant ? Operand {} : self;
		}
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd: {
			// A deciding operand, nonzero for Or and zero for And, fixes the result.
			const bool conjunction = inst.GetOpcode() == ValueOpcode::LogicalAnd;
			const auto decides     = [&](const Operand& x) {
				return x.kind == Kind::Constant && (x.value == 0u) == conjunction;
			};
			const auto a = arg(inst.Arg(0));
			if (decides(a)) return constant(!conjunction);
			const auto b = arg(inst.Arg(1));
			if (decides(b)) return constant(!conjunction);
			if (a.kind == Kind::Constant && b.kind == Kind::Constant) return constant(conjunction);
			if (a.kind == Kind::Constant && b.kind == Kind::Unknown) return {};
			// Only lanes satisfying the left EXEC factor can make a conjunction true, so an
			// unknown left side retries the right one under that factor as its mask.
			Operand refined;
			if (conjunction && MayBeUnknown(a)) {
				refined = Evaluate(inst.Arg(1), Context(inst.Arg(0))).operand;
				if (refined == b || (refined.kind == Kind::Constant && refined.value != 0u)) refined = {};
				if (a.kind == Kind::Unknown && refined.kind == Kind::Constant) return constant(0u);
			}
			if (a.kind == Kind::Unknown && refined.kind == Kind::Unknown &&
			    (b.kind == Kind::Unknown || b.kind == Kind::Constant)) return {};
			node.args = {a, b, refined};
			return self;
		}
		case ValueOpcode::CompositeExtractU64: {
			const auto component = inst.Arg(1).Resolve();
			if (!component.IsImmediate() || component.GetType() != Type::U32 || component.U32() >= 2u) return {};
			[[fallthrough]];
		}
		default:
			// The other runtime-uniform ops are strict; a U32x2 pair is only read through its extracts.
			if (!IsRuntimeUniformOp(inst.GetOpcode()) || inst.GetOpcode() == ValueOpcode::CompositeConstructU32x2)
				return {};
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				node.args.push_back(arg(inst.Arg(i)));
				if (node.args.back().kind == Kind::Unknown) return {};
			}
			return self;
	}
}

WalkerCompiler::Operand WalkerCompiler::AnalyzeRead(Node& node, const auto& arg, Operand self) {
	const auto& inst = *node.inst;
	const auto* handle = inst.Arg(0).ResolveInstruction();
	if (!IsRawRead(m_plan, inst) || handle == nullptr) return {};
	const bool vector = inst.GetOpcode() == ValueOpcode::LoadBufferU32;
	if (vector) {
		const auto guard = arg(inst.Arg(4));
		if (guard.kind == Kind::Unknown) return {};
		if (guard.kind == Kind::Constant && guard.value == 0u) return {Kind::Constant, 0u};
		node.args.push_back(guard);
	}
	const bool buffer = inst.GetOpcode() != ValueOpcode::LoadAddressU32;
	const auto offset = static_cast<int32_t>(m_plan.memory_info[inst.Flags<MemoryFlags>().index].offset);
	bool failed = buffer && (handle->NumArgs() != 4u || offset < 0);
	for (const auto& word: {handle->Arg(0), handle->Arg(1), inst.Arg(1)}) {
		node.args.push_back(arg(word));
		failed |= node.args.back().kind == Kind::Unknown;
	}
	for (uint32_t word = 2; buffer && !failed && word < 4u; ++word) {
		node.args.push_back(arg(handle->Arg(word)));
		failed |= node.args.back().kind == Kind::Unknown;
	}
	if (!failed) return self;
	// A disabled vector lane still reads zero.
	if (!vector || node.args[0].kind == Kind::Constant) return {};
	node.args.resize(1);
	return self;
}

void WalkerCompiler::Layout() {
	uint32_t offset = OutputOffset(m_plan) + static_cast<uint32_t>(m_outputs.size()) * 8u;
	m_shader_base = offset;
	offset += 8u;
	for (uint32_t index = 0; index < m_nodes.size(); ++index) {
		if (!Thunk(index)) continue;
		auto& node = m_nodes[index];
		node.slot  = offset;
		offset += 8u;
		// EmitRead forms a read's base from the two operands after LoadBufferU32's leading test.
		const auto   op   = node.inst->GetOpcode();
		const size_t skip = op == ValueOpcode::LoadBufferU32 ? 1u : 0u;
		const bool read = op == ValueOpcode::LoadAddressU32 || op == ValueOpcode::ReadConstBuffer ||
		                  op == ValueOpcode::LoadBufferU32;
		if (read && node.result == Operand {Kind::Node, index} && node.args.size() > skip + 2u &&
		    node.args[skip].kind == Kind::UserData && node.args[skip + 1].kind == Kind::UserData) {
			m_bases.try_emplace({node.args[skip].value, node.args[skip + 1].value}, 0u);
		}
	}
	m_reach = offset;
	m_bias  = m_reach + 128u;
	offset += static_cast<uint32_t>(m_plan.control_flow.size());
	m_states = offset;
	for (uint32_t index = 0; index < m_nodes.size(); ++index) {
		if (Thunk(index)) m_nodes[index].state = offset++;
	}
	m_states_end = offset;
	offset       = (offset + 7u) & ~7u;
	for (auto& [pair, slot]: m_bases) {
		slot = offset;
		offset += 8u;
	}
	// Captured addresses come last; EmitRead counts them.
	m_plan.srt_captures = offset;
}

// Falls through when any gating source is active. The list is not empty.
void WalkerCompiler::Gate(std::vector<uint32_t>& gates, const Xbyak::Label& skip) {
	auto& c = m_code;
	std::ranges::sort(gates);
	if (gates.back() == UINT32_MAX) return;
	gates.erase(std::unique(gates.begin(), gates.end()), gates.end());
	Xbyak::Label active;
	for (size_t i = 0; i < gates.size(); ++i) {
		c.cmp(c.byte[At(ActiveOffset(m_plan) + gates[i])], 0);
		if (i + 1u < gates.size()) {
			c.jne(active, Near);
		} else {
			c.je(skip, Near);
		}
	}
	c.L(active);
}

void WalkerCompiler::Zero(uint32_t offset, uint32_t size) {
	auto& c = m_code;
	if (size == 0) return;
	if (m_fast && size <= 512u) {
		ZeroFast([this](uint32_t at) { return At(at); }, offset, size);
		return;
	}
	c.mov(c.r11, c.rdi);
	c.lea(c.rdi, c.ptr[At(offset)]);
	c.mov(c.ecx, size);
	c.xor_(c.eax, c.eax);
	c.rep();
	c.stosb();
	c.mov(c.rdi, c.r11);
}

// Zeroes exactly [offset, offset + size) of the memory that at(offset) addresses; the last store
// may overlap the one before it. Clobbers rax and xmm0.
template <class Address>
void WalkerCompiler::ZeroFast(const Address& at, uint32_t offset, uint32_t size) {
	auto& c = m_code;
	if (size == 0) return;
	if (size >= 16u) {
		c.pxor(c.xmm0, c.xmm0);
		uint32_t done = 0;
		for (; done + 16u <= size; done += 16u) c.movdqu(c.xword[at(offset + done)], c.xmm0);
		if (done != size) c.movdqu(c.xword[at(offset + size - 16u)], c.xmm0);
		return;
	}
	c.xor_(c.eax, c.eax);
	if (size >= 8u) {
		c.mov(c.qword[at(offset)], c.rax);
		if (size > 8u) c.mov(c.qword[at(offset + size - 8u)], c.rax);
	} else if (size >= 4u) {
		c.mov(c.dword[at(offset)], c.eax);
		if (size > 4u) c.mov(c.dword[at(offset + size - 4u)], c.eax);
	} else if (size >= 2u) {
		c.mov(c.word[at(offset)], c.ax);
		if (size > 2u) c.mov(c.word[at(offset + size - 2u)], c.ax);
	} else {
		c.mov(c.byte[at(offset)], c.al);
	}
}

bool WalkerCompiler::CachedPageImplies48() {
	const auto* lookup = PageManager::AccessLookup();
	return lookup->page_shift <= lookup->region_shift && lookup->region_shift <= 48u &&
	       lookup->region_count <= (uint64_t {1} << (48u - lookup->region_shift));
}

// KYTY_WALKER_BATCH: whether the operand is a read the shared routine evaluates, and its entry
// without the destination. The conditions are those under which EmitRead emits, for the value's
// thunk, exactly the code the routine stands for: a LoadAddressU32 that is its own result and
// not optional (no unknown result), whose base is a user-data pair kept in a base slot (Layout),
// whose offset is a constant that folds into the displacement, with the 48-bit test on the page
// lookup's miss path. Such a thunk calls no other value.
bool WalkerCompiler::BatchRead(const Operand& operand, BatchEntry& entry) const {
	if (!m_batch || operand.kind != Kind::Node || !CachedPageImplies48()) return false;
	const auto& node = m_nodes[operand.value];
	const auto& args = node.args;
	if (node.inst->GetOpcode() != ValueOpcode::LoadAddressU32 || node.optional ||
	    node.result != operand || args.size() != 3u || args[0].kind != Kind::UserData ||
	    args[1].kind != Kind::UserData || args[2].kind != Kind::Constant)
		return false;
	const auto base = m_bases.find({args[0].value, args[1].value});
	if (base == m_bases.end()) return false;
	// EmitRead's address arithmetic.
	const auto immediate = static_cast<int64_t>(static_cast<int32_t>(
	                           m_plan.memory_info[node.inst->Flags<MemoryFlags>().index].offset)) &
	                       ~int64_t {3};
	const auto constant = int64_t {static_cast<uint32_t>(args[2].value) & ~3u} + immediate;
	if (constant + 4 > INT32_MAX || constant < INT32_MIN) return false;
	// At(offset) is rdx - m_bias + offset.
	const auto displacement = [this](uint32_t offset) {
		return static_cast<int32_t>(static_cast<int64_t>(offset) - static_cast<int64_t>(m_bias));
	};
	entry.state    = displacement(node.state);
	entry.slot     = displacement(node.slot);
	entry.base     = displacement(base->second);
	entry.constant = static_cast<int32_t>(constant);
	return true;
}

// KYTY_WALKER_BATCH: the call of the shared routine for the reads collected in `run` (no code
// when there is none), and the jump to `unknown` when one of them has no result.
void WalkerCompiler::FlushBatch(std::vector<BatchEntry>& run, const Xbyak::Label& unknown) {
	if (run.empty()) return;
	auto& c       = m_code;
	auto& table   = m_tables.emplace_back();
	table.entries = std::move(run);
	run.clear();
	c.lea(c.r11, c.ptr[c.rip + table.begin]);
	c.lea(c.r9, c.ptr[c.r11 + table.entries.size() * sizeof(BatchEntry)]);
	c.mov(c.rax, BatchRoutineAddress());
	c.call(c.rax);
	c.test(c.eax, c.eax);
	c.jnz(unknown, Near);
	g_batch_runs.fetch_add(1, std::memory_order_relaxed);
	g_batch_reads.fetch_add(table.entries.size(), std::memory_order_relaxed);
}

// The tables' data, behind every piece of code of the variant.
void WalkerCompiler::EmitBatchTables() {
	auto& c = m_code;
	c.align(16);
	for (auto& table: m_tables) {
		c.L(table.begin);
		for (const auto& entry: table.entries) {
			for (const auto field:
			     {entry.state, entry.slot, entry.base, entry.constant, entry.dest}) {
				c.dd(static_cast<uint32_t>(field));
			}
		}
	}
}

// The fast variant's guest load, r10 = the address: on the cached page, mov eax, [r10] (41 8b 02,
// the form SrtWalkerLoadLength and the fault handler complete); otherwise the out-of-line lookup.
void WalkerCompiler::LoadGuestFast(bool optional, bool check48) {
	auto&       c      = m_code;
	const auto* lookup = PageManager::AccessLookup();
	auto&       cold   = m_cold_loads.emplace_back();
	cold.optional      = optional;
	cold.check48       = check48;
	c.mov(c.rcx, c.r10);
	c.shr(c.rcx, static_cast<int>(lookup->page_shift));
	c.cmp(c.rcx, c.rbx);
	c.jne(cold.miss, Near);
	c.L(cold.load);
	c.mov(c.eax, c.dword[c.r10]);
	c.L(cold.done);
}

// The out-of-line part of LoadGuestFast, after every thunk. Same decisions as LoadGuest: a direct
// load unless the load check is on, the PageManager exists, the address is in its table, the region
// exists and the page has a read watcher (then the slow-path call). The region range test comes
// first because a cached page must lie in the table; it only reorders tests that all lead to the
// direct load.
void WalkerCompiler::EmitColdLoads() {
	auto&       c      = m_code;
	const auto* lookup = PageManager::AccessLookup();
	const int   shift  = static_cast<int>(lookup->page_shift);
	for (auto& cold: m_cold_loads) {
		Xbyak::Label slow, cache;
		c.L(cold.miss);
		if (cold.check48) {
			// LoadAddressU32's 48-bit test (EmitRead), unknown when it fails: the jump returns from
			// the thunk, whose frame this code still runs in.
			c.mov(c.rcx, c.r10);
			c.shr(c.rcx, 48);
			c.jnz(m_ret, Near);
		}
		c.mov(c.rcx, c.r10);
		c.shr(c.rcx, static_cast<int>(lookup->region_shift));
		c.cmp(c.rcx, static_cast<uint32_t>(lookup->region_count));
		c.jae(cold.load, Near);
		c.mov(c.r11, reinterpret_cast<uint64_t>(&g_srt_load_check));
		c.cmp(c.byte[c.r11], 0);
		c.je(cache, Near);
		c.mov(c.r11, reinterpret_cast<uint64_t>(&lookup->regions));
		c.mov(c.r11, c.qword[c.r11]);
		c.test(c.r11, c.r11);
		c.jz(cold.load, Near);
		c.mov(c.r11, c.qword[c.r11 + c.rcx * 8]);
		c.test(c.r11, c.r11);
		c.jz(cold.load, Near);
		c.mov(c.rcx, c.r10);
		c.shr(c.rcx, shift);
		c.and_(c.ecx, lookup->page_mask);
		const auto page = c.rcx * static_cast<int>(lookup->page_stride);
		c.test(c.byte[c.r11 + page + lookup->pages_offset], lookup->access_mask);
		c.jnz(slow, Near);
		c.L(cache);
		c.mov(c.rbx, c.r10);
		c.shr(c.rbx, shift);
		c.jmp(cold.load, Near);
		c.L(slow);
		EmitGuestSlowCall(c, cold.optional);
		// The read helper may have changed page states: forget the cached page.
		c.mov(c.rbx, ~uint64_t {0});
		c.jmp(cold.done, Near);
	}
}

// KYTY_WALKER_PREFETCH: rax = the base of user-data pair (low, high). Prefetches each 16-byte group
// of the constant offsets that read thunks load from it (at most 32 per walker).
void WalkerCompiler::EmitPrefetches(uint64_t low, uint64_t high) {
	auto&                c = m_code;
	std::vector<int64_t> constants;
	for (uint32_t index = 0; index < m_nodes.size() && m_prefetches + constants.size() < 32u; ++index) {
		if (!Thunk(index)) continue;
		const auto& node = m_nodes[index];
		const auto  op   = node.inst->GetOpcode();
		if (op != ValueOpcode::LoadAddressU32 && op != ValueOpcode::ReadConstBuffer &&
		    op != ValueOpcode::LoadBufferU32) continue;
		const size_t skip = op == ValueOpcode::LoadBufferU32 ? 1u : 0u;
		if (node.result != Operand {Kind::Node, index} || node.args.size() <= skip + 2u ||
		    node.args[skip] != Operand {Kind::UserData, low} ||
		    node.args[skip + 1] != Operand {Kind::UserData, high} ||
		    node.args[skip + 2].kind != Kind::Constant) continue;
		const auto immediate =
		    static_cast<int64_t>(static_cast<int32_t>(m_plan.memory_info[node.inst->Flags<MemoryFlags>().index].offset)) &
		    ~int64_t {3};
		const auto constant = int64_t {static_cast<uint32_t>(node.args[skip + 2].value) & ~3u} + immediate;
		if (constant + 4 > INT32_MAX || constant < INT32_MIN) continue;
		if (std::ranges::none_of(constants, [&](int64_t other) { return (other >> 4) == (constant >> 4); }))
			constants.push_back(constant);
	}
	if (constants.empty()) return;
	// KYTY_WALKER_PREFETCH=ab: the group is skipped unless the carrier bit is set and bit 57 still
	// keeps the carrier's own reader off. The generated code reads the mask itself (bits 56 and 57
	// are bits 0 and 1 of its byte 7), so no C++ on the walk's path changes. r11 is scratch at the
	// walker's entry, as in LoadGuestFast.
	const bool   ab = WalkerPrefetchMode() == WalkerPrefetch::Ab;
	Xbyak::Label skip;
	if (ab) {
		static_assert(sizeof(Common::AbSwitch::g_mask) == sizeof(uint64_t));
		static_assert(Common::AbSwitch::DOWNLOAD_WINDOW_16K == 56);
		static_assert(Common::AbSwitch::DOWNLOAD_WINDOW_4K == 57);
		c.mov(c.r11, reinterpret_cast<uint64_t>(&Common::AbSwitch::g_mask));
		c.movzx(c.r11d, c.byte[c.r11 + 7]);
		c.and_(c.r11d, 3);
		c.cmp(c.r11d, 3);
		c.jne(skip, Near);
	}
	for (const auto constant: constants) c.prefetcht0(c.ptr[c.rax + static_cast<size_t>(constant)]);
	if (ab) c.L(skip);
	m_prefetches += static_cast<uint32_t>(constants.size());
}

// Jumps to unknown unless the operand has a value at run time.
void WalkerCompiler::Branch(const Operand& operand, const Xbyak::Label& unknown) {
	auto& c = m_code;
	if (operand.kind == Kind::Unknown) {
		c.jmp(unknown, Near);
	} else if (operand.kind == Kind::Node) {
		auto& node = m_nodes[operand.value];
		if (m_body && node.called) {
			auto& stub   = m_stubs.emplace_back();
			stub.operand = operand;
			stub.unknown = &unknown;
			c.cmp(c.byte[At(node.state)], 2);
			c.jne(stub.entry, Near);
			c.L(stub.back);
			return;
		}
		node.called |= m_body;
		c.call(node.label);
		c.cmp(c.byte[At(node.state)], 2);
		c.jne(unknown, Near);
	}
}

void WalkerCompiler::Load(const Xbyak::Reg64& reg, const Operand& operand) {
	auto& c = m_code;
	switch (operand.kind) {
		case Kind::Constant: c.mov(reg, operand.value); break;
		case Kind::UserData:
			m_user_data = std::max(m_user_data, static_cast<uint32_t>(operand.value) + 1u);
			if (operand.value < 64u) {
				m_user_mask |= uint64_t {1} << operand.value;
			} else {
				m_user_wide = true;
			}
			c.mov(reg.cvt32(), c.dword[c.rdi + operand.value * sizeof(uint32_t)]);
			break;
		case Kind::ShaderBase: c.mov(reg, c.qword[At(m_shader_base)]); break;
		case Kind::Node: c.mov(reg, c.qword[At(m_nodes[operand.value].slot)]); break;
		case Kind::Unknown: break;
	}
}

// rax = the 48-bit base (high << 32 | low) with its low two bits clear.
void WalkerCompiler::Base(const Operand& low, const Operand& high) {
	auto& c = m_code;
	Load(c.rax, high);
	c.shl(c.rax, 48);
	c.shr(c.rax, 16);
	Load(c.rcx, low);
	c.and_(c.ecx, ~3u);
	c.or_(c.rax, c.rcx);
}

// Loads the operand into rax, or jumps to unknown when it has no value at run time.
void WalkerCompiler::Fetch(const Operand& operand, const Xbyak::Label& unknown) {
	Branch(operand, unknown);
	Load(m_code.rax, operand);
}

// Sets eax to 1 when the condition holds, else 0.
void WalkerCompiler::Set(void (Xbyak::CodeGenerator::*condition)(const Xbyak::Operand&)) {
	(m_code.*condition)(m_code.al);
	m_code.movzx(m_code.eax, m_code.al);
}

void WalkerCompiler::Store(const Node& node) {
	auto& c = m_code;
	c.mov(c.qword[At(node.slot)], c.rax);
	c.mov(c.byte[At(node.state)], 2);
	c.ret();
}

void WalkerCompiler::EmitNode(uint32_t index) {
	auto&       c     = m_code;
	auto&       node  = m_nodes[index];
	const auto& args  = node.args;
	const auto  state = c.byte[At(node.state)];
	c.L(node.label);
	c.cmp(state, 0);
	c.jne(m_ret, Near);
	c.mov(state, 1);
	if (node.result != Operand {Kind::Node, index}) {
		// A cycle referenced this value before it folded to another operand.
		Fetch(node.result, m_ret);
		Store(node);
		return;
	}
	switch (node.inst->GetOpcode()) {
		case ValueOpcode::Phi: {
			// Only predecessors reached by this walk contribute, and they must agree. The state is 3
			// once one of them has stored the value; callers read it like 1, as unknown.
			const auto& blocks = m_plan.control_phi_predecessors.at(node.inst);
			for (size_t i = 0; i < args.size(); ++i) {
				Xbyak::Label next, first;
				c.cmp(c.byte[At(m_reach + blocks[i])], 0);
				c.je(next, Near);
				Fetch(args[i], m_ret);
				c.cmp(state, 1);
				c.je(first, Near);
				c.cmp(c.rax, c.qword[At(node.slot)]);
				c.jne(m_ret, Near);
				c.jmp(next, Near);
				c.L(first);
				c.mov(c.qword[At(node.slot)], c.rax);
				c.mov(state, 3);
				c.L(next);
			}
			c.cmp(state, 3);
			c.jne(m_ret, Near);
			c.mov(state, 2);
			c.ret();
			return;
		}
		case ValueOpcode::LoadAddressU32:
		case ValueOpcode::ReadConstBuffer:
		case ValueOpcode::LoadBufferU32: EmitRead(node); return;
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32: {
			Xbyak::Label other;
			Fetch(args[0], m_ret);
			c.test(c.rax, c.rax);
			c.jz(other, Near);
			Fetch(args[1], m_ret);
			Store(node);
			c.L(other);
			Fetch(args[2], m_ret);
			Store(node);
			return;
		}
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32: {
			const bool less = node.inst->GetOpcode() == ValueOpcode::ULessThan32;
			Xbyak::Label bound_zero;
			Fetch(args[0], m_ret);
			c.test(c.eax, c.eax);
			c.jz(bound_zero, Near);
			Branch(args[1], m_ret);
			Load(c.rax, args[0]);
			Load(c.rcx, args[1]);
			// ULT tests other < bound, ULE bound <= other.
			c.cmp(c.ecx, c.eax);
			Set(less ? &Xbyak::CodeGenerator::setb : &Xbyak::CodeGenerator::setae);
			Store(node);
			c.L(bound_zero);
			c.mov(c.eax, uint32_t {!less});
			Store(node);
			return;
		}
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd: {
			const bool conjunction = node.inst->GetOpcode() == ValueOpcode::LogicalAnd;
			Xbyak::Label unknown_left, refine, decided;
			const auto decide = [&] {
				if (conjunction) {
					c.jz(decided, Near);
				} else {
					c.jnz(decided, Near);
				}
			};
			Branch(args[0], unknown_left);
			if (args[0].kind != Kind::Unknown) {
				Load(c.rax, args[0]);
				c.test(c.rax, c.rax);
				decide();
				Fetch(args[1], m_ret);
				c.test(c.rax, c.rax);
				Set(&Xbyak::CodeGenerator::setne);
				Store(node);
			}
			c.L(unknown_left);
			if (MayBeUnknown(args[0])) {
				// Without the left side only a deciding right side, or a conjunction's zero
				// refined right side, is known.
				if (args[1].kind != Kind::Unknown) {
					Fetch(args[1], refine);
					c.test(c.rax, c.rax);
					decide();
				}
				c.L(refine);
				Fetch(args[2], m_ret);
				c.test(c.rax, c.rax);
				c.jnz(m_ret, Near);
			}
			c.L(decided);
			c.mov(c.eax, uint32_t {!conjunction});
			Store(node);
			return;
		}
		default: EmitStrict(node); return;
	}
}

// Raw scalar and uniform DWORD buffer loads; out-of-bounds reads are zero.
void WalkerCompiler::EmitRead(const Node& node) {
	auto&      c    = m_code;
	const auto& inst = *node.inst;
	const auto op = inst.GetOpcode();
	const bool vector = op == ValueOpcode::LoadBufferU32;
	auto args = std::span(node.args);
	Xbyak::Label zero;
	if (vector) {
		Fetch(args[0], m_ret);
		c.test(c.rax, c.rax);
		c.jz(zero, Near);
		args = args.subspan(1);
		if (args.empty()) c.jmp(m_ret, Near);
	}
	if (!args.empty()) {
		for (const auto& arg: args) Branch(arg, m_ret);
		const auto immediate =
		    static_cast<int64_t>(static_cast<int32_t>(m_plan.memory_info[inst.Flags<MemoryFlags>().index].offset)) &
		    ~int64_t {3};
		// A constant offset folds into the displacement; r10 = the address.
		const auto constant = int64_t {static_cast<uint32_t>(args[2].value) & ~3u} + immediate;
		const bool folded   = args[2].kind == Kind::Constant && constant + 4 <= INT32_MAX;
		const auto offset   = folded ? Xbyak::RegExp(static_cast<size_t>(constant))
		                             : c.r9 + static_cast<size_t>(immediate);
		if (args[0].kind == Kind::UserData && args[1].kind == Kind::UserData) {
			c.mov(c.rax, c.qword[At(m_bases.at({args[0].value, args[1].value}))]);
		} else {
			Base(args[0], args[1]);
		}
		if (!folded) {
			Load(c.r9, args[2]);
			c.and_(c.r9d, ~3u);
		}
		c.lea(c.r10, c.ptr[c.rax + offset]);
		// The fast variant tests bit 48+ on the lookup's miss path only: a cached page implies it.
		const bool check48_on_miss = m_fast && op == ValueOpcode::LoadAddressU32 && CachedPageImplies48();
		if (op == ValueOpcode::LoadAddressU32) {
			if (!check48_on_miss) {
				c.mov(c.rcx, c.r10);
				c.shr(c.rcx, 48);
				c.jnz(m_ret, Near);
			}
		} else {
			Load(c.r11, args[1]);
			c.shr(c.r11d, 16);
			if (vector) {
				// Only the uniform, unswizzled structured DWORD address is evaluated on the host.
				c.test(c.r11d, 1u << 15u);
				c.jnz(m_ret, Near);
				Load(c.rcx, args[4]);
				c.test(c.ecx, (1u << 23u) | 0xf0000000u);
				c.jnz(m_ret, Near);
				c.test(c.r11d, 0x3fffu);
				c.jz(zero, Near);
				c.test(c.ecx, 0x7fu << 12u);
				c.jz(zero, Near);
			}
			c.and_(c.r11d, 0x3fffu);
			Load(c.rcx, args[3]);
			if (vector) {
				c.test(c.ecx, c.ecx);
				c.jz(zero, Near);
			}
			Xbyak::Label sized;
			c.test(c.r11d, c.r11d);
			c.jz(sized, Near);
			c.imul(c.rcx, c.r11);
			c.L(sized);
			c.lea(c.r11, c.ptr[offset + 4u]);
			c.cmp(c.r11, c.rcx);
			c.ja(zero, Near);
		}
		if (m_map != nullptr) [[unlikely]] {
			// KYTY_WALKER_MAP: an L line where each guest load's code begins, named by the number
			// of guest loads its address comes through, this one included (d1: an address made of
			// user data alone).
			static constexpr std::array<std::string_view, 8> names {"d1", "d2", "d3", "d4",
			                                                        "d5", "d6", "d7", "d8+"};
			uint32_t                                         depth = 0;
			for (size_t i = 0; i < 3 && i < args.size(); i++)
				depth = std::max(depth, ReadDepth(args[i]));
			NoteWalkerMap(m_map, 'L', names[std::min<size_t>(depth, names.size() - 1)], Variant(),
			              c.getSize());
		}
		// The guest load (mov eax, [r10]) with the local SRT_LOAD_CHECK page test, see LoadGuest.
		if (m_fast) {
			LoadGuestFast(node.optional, check48_on_miss);
		} else {
			LoadGuest(c, c.r10, node.optional);
		}
		if (node.optional) {
			// Bit 32: unknown, a GPU write still in flight covers the DWORD (the state stays 1).
			c.bt(c.rax, 32);
			c.jc(m_ret, Near);
		}
		++m_captures;
		c.mov(c.qword[c.r8], c.r10);
		c.add(c.r8, 8);
		Store(node);
	}
	// Only buffer reads have a zero path.
	if (op == ValueOpcode::LoadAddressU32) return;
	c.L(zero);
	c.xor_(c.eax, c.eax);
	Store(node);
}

void WalkerCompiler::EmitStrict(const Node& node) {
	auto&       c    = m_code;
	const auto& inst = *node.inst;
	for (const auto& arg: node.args) Branch(arg, m_ret);
	const std::array regs {c.rax, c.rcx, c.r9, c.r11};
	for (size_t i = 0; i < node.args.size() && i < regs.size(); ++i) Load(regs[i], node.args[i]);
	// Field ops require offset + width <= 32. Leaves (1 << width) - 1 in r11, the offset in
	// cl and the former rcx (the offset or the inserted value) in r10.
	const auto field = [&](const Xbyak::Reg32& offset, const Xbyak::Reg32& width) {
		c.lea(c.r10, c.ptr[offset.cvt64() + width.cvt64()]);
		c.cmp(c.r10, 32);
		c.ja(m_ret, Near);
		c.mov(c.r10, c.rcx);
		c.mov(c.ecx, width);
		c.mov(c.r11d, 1);
		c.shl(c.r11, c.cl);
		c.dec(c.r11);
		c.mov(c.ecx, offset.getIdx() == Xbyak::Operand::RCX ? c.r10d : offset);
	};
	switch (inst.GetOpcode()) {
		case ValueOpcode::CompositeConstructU64:
			c.shl(c.rcx, 32);
			c.or_(c.rax, c.rcx);
			break;
		case ValueOpcode::CompositeExtractU64:
			if (inst.Arg(1).Resolve().U32() != 0u) c.shr(c.rax, 32);
			c.mov(c.eax, c.eax);
			break;
		case ValueOpcode::IAdd32: c.add(c.eax, c.ecx); break;
		case ValueOpcode::IAdd64: c.add(c.rax, c.rcx); break;
		case ValueOpcode::ISub32: c.sub(c.eax, c.ecx); break;
		case ValueOpcode::ISub64: c.sub(c.rax, c.rcx); break;
		case ValueOpcode::IMul32: c.imul(c.eax, c.ecx); break;
		case ValueOpcode::UMulHi:
			c.imul(c.rax, c.rcx);
			c.shr(c.rax, 32);
			break;
		case ValueOpcode::UMin32:
			c.cmp(c.eax, c.ecx);
			c.cmova(c.eax, c.ecx);
			break;
		case ValueOpcode::UMax32:
			c.cmp(c.eax, c.ecx);
			c.cmovb(c.eax, c.ecx);
			break;
		case ValueOpcode::SMin32:
			c.cmp(c.eax, c.ecx);
			c.cmovg(c.eax, c.ecx);
			break;
		case ValueOpcode::SMax32:
			c.cmp(c.eax, c.ecx);
			c.cmovl(c.eax, c.ecx);
			break;
		case ValueOpcode::ConvertF32U32:
			c.cvtsi2ss(c.xmm0, c.rax);
			c.movd(c.eax, c.xmm0);
			break;
		case ValueOpcode::ConvertU32F32: {
			// The conversion saturates and maps NaN to zero.
			Xbyak::Label done;
			c.movd(c.xmm0, c.eax);
			c.xorps(c.xmm1, c.xmm1);
			c.xor_(c.eax, c.eax);
			c.ucomiss(c.xmm0, c.xmm1);
			c.jbe(done, Near);
			c.mov(c.ecx, 0x4f800000u);
			c.movd(c.xmm1, c.ecx);
			c.mov(c.eax, UINT32_MAX);
			c.ucomiss(c.xmm0, c.xmm1);
			c.jae(done, Near);
			c.cvttss2si(c.rax, c.xmm0);
			c.L(done);
			break;
		}
		case ValueOpcode::ConvertS32F32: {
			// The conversion saturates and maps NaN to zero. cvttss2si's out-of-range result,
			// INT32_MIN, is already right for negative overflow.
			Xbyak::Label done;
			c.movd(c.xmm0, c.eax);
			c.xor_(c.eax, c.eax);
			c.ucomiss(c.xmm0, c.xmm0);
			c.jp(done, Near);
			c.mov(c.ecx, 0x4f000000u);
			c.movd(c.xmm1, c.ecx);
			c.mov(c.eax, INT32_MAX);
			c.ucomiss(c.xmm0, c.xmm1);
			c.jae(done, Near);
			c.cvttss2si(c.eax, c.xmm0);
			c.L(done);
			break;
		}
		case ValueOpcode::FPMul32:
			c.movd(c.xmm0, c.eax);
			c.movd(c.xmm1, c.ecx);
			c.mulss(c.xmm0, c.xmm1);
			c.movd(c.eax, c.xmm0);
			break;
		case ValueOpcode::FPTrunc32:
			c.movd(c.xmm0, c.eax);
			c.roundss(c.xmm0, c.xmm0, 3);
			c.movd(c.eax, c.xmm0);
			break;
		case ValueOpcode::FPRecipIFlag32:
			// Normal positive powers of two have exact normal reciprocals in every FP mode.
			c.test(c.eax, 0x807fffffu);
			c.jnz(m_ret, Near);
			c.shr(c.eax, 23);
			c.jz(m_ret, Near);
			c.cmp(c.eax, 254);
			c.jae(m_ret, Near);
			c.neg(c.eax);
			c.add(c.eax, 254);
			c.shl(c.eax, 23);
			break;
		case ValueOpcode::FPIsNan32:
			c.and_(c.eax, 0x7fffffffu);
			c.cmp(c.eax, 0x7f800000u);
			Set(&Xbyak::CodeGenerator::seta);
			break;
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
			if (inst.Flags<FPCompareFlags>().flush_input_denorms) {
				for (const auto& reg: {c.eax, c.ecx}) {
					Xbyak::Label normal;
					c.mov(c.r11d, reg);
					c.and_(c.r11d, 0x7fffffffu);
					c.cmp(c.r11d, 0x00800000u);
					c.jae(normal, Near);
					c.and_(reg, 0x80000000u);
					c.L(normal);
				}
			}
			c.movd(c.xmm0, c.eax);
			c.movd(c.xmm1, c.ecx);
			// Unordered operands set CF, so AE is false for NaN.
			if (inst.GetOpcode() == ValueOpcode::FPOrdLessThanEqual32) {
				c.ucomiss(c.xmm1, c.xmm0);
			} else {
				c.ucomiss(c.xmm0, c.xmm1);
			}
			Set(&Xbyak::CodeGenerator::setae);
			break;
		case ValueOpcode::BitwiseAnd32: c.and_(c.eax, c.ecx); break;
		case ValueOpcode::BitwiseAnd64: c.and_(c.rax, c.rcx); break;
		case ValueOpcode::BitwiseOr32: c.or_(c.eax, c.ecx); break;
		case ValueOpcode::BitwiseXor32: c.xor_(c.eax, c.ecx); break;
		case ValueOpcode::BitwiseNot32: c.not_(c.eax); break;
		case ValueOpcode::ShiftLeftLogical32: c.shl(c.eax, c.cl); break;
		case ValueOpcode::ShiftLeftLogical64: c.shl(c.rax, c.cl); break;
		case ValueOpcode::ShiftRightLogical32: c.shr(c.eax, c.cl); break;
		case ValueOpcode::ShiftRightLogical64: c.shr(c.rax, c.cl); break;
		case ValueOpcode::ShiftRightArithmetic32: c.sar(c.eax, c.cl); break;
		case ValueOpcode::ShiftRightArithmetic64: c.sar(c.rax, c.cl); break;
		case ValueOpcode::BitFieldUExtract:
			field(c.ecx, c.r9d);
			c.shr(c.rax, c.cl);
			c.and_(c.rax, c.r11);
			break;
		case ValueOpcode::BitFieldSExtract: {
			Xbyak::Label done;
			field(c.ecx, c.r9d);
			c.shr(c.rax, c.cl);
			c.and_(c.rax, c.r11);
			// Width zero tests bit 63, which is clear.
			c.lea(c.ecx, c.ptr[c.r9 - 1]);
			c.bt(c.rax, c.rcx);
			c.jnc(done, Near);
			c.not_(c.r11);
			c.or_(c.rax, c.r11);
			c.mov(c.eax, c.eax);
			c.L(done);
			break;
		}
		case ValueOpcode::BitFieldInsert:
			field(c.r9d, c.r11d);
			c.shl(c.r11, c.cl);
			c.shl(c.r10, c.cl);
			c.and_(c.r10, c.r11);
			c.not_(c.r11);
			c.and_(c.rax, c.r11);
			c.or_(c.rax, c.r10);
			c.mov(c.eax, c.eax);
			break;
		case ValueOpcode::IEqual32:
			c.cmp(c.eax, c.ecx);
			Set(&Xbyak::CodeGenerator::sete);
			break;
		case ValueOpcode::INotEqual32:
			c.cmp(c.eax, c.ecx);
			Set(&Xbyak::CodeGenerator::setne);
			break;
		case ValueOpcode::IEqual64:
			c.cmp(c.rax, c.rcx);
			Set(&Xbyak::CodeGenerator::sete);
			break;
		case ValueOpcode::INotEqual64:
			c.cmp(c.rax, c.rcx);
			Set(&Xbyak::CodeGenerator::setne);
			break;
		case ValueOpcode::UGreaterThan32:
			c.cmp(c.eax, c.ecx);
			Set(&Xbyak::CodeGenerator::seta);
			break;
		case ValueOpcode::SGreaterThanEqual32:
			c.cmp(c.eax, c.ecx);
			Set(&Xbyak::CodeGenerator::setge);
			break;
		case ValueOpcode::LogicalXor:
			c.test(c.rax, c.rax);
			c.setne(c.al);
			c.test(c.rcx, c.rcx);
			c.setne(c.cl);
			c.xor_(c.al, c.cl);
			c.movzx(c.eax, c.al);
			break;
		case ValueOpcode::LogicalNot:
			c.test(c.rax, c.rax);
			Set(&Xbyak::CodeGenerator::sete);
			break;
		default: EXIT("unexpected SRT walker opcode\n");
	}
	Store(node);
}

void WalkerCompiler::Compile(std::span<const Value> values) {
	if (auto* const walker_code = dynamic_cast<WalkerCode*>(&m_code); walker_code != nullptr) {
		m_map = walker_code->map;
	}
	auto&       c         = m_code;
	const auto& sources   = m_plan.descriptor_sources;
	const auto& blocks    = m_plan.control_flow;
	const bool  resources = values.empty();
	std::vector<std::vector<uint32_t>> gates(sources.size());
	if (resources) Consume(gates);
	for (const auto value: values) AddOutput(value, UINT32_MAX);
	// Analyze every root first, so thunk bodies only reuse finished operands.
	std::vector<Operand>              conditions, reads, outputs;
	std::vector<std::vector<Operand>> descriptors(sources.size());
	if (resources) {
		for (const auto& block: blocks) conditions.push_back(Evaluate(block.condition, 0).operand);
		for (const auto& read: m_plan.srt_reads) reads.push_back(Evaluate(read.value, 0).operand);
		for (uint32_t source = 0; source < sources.size(); ++source) {
			if (gates[source].empty()) continue;
			for (uint32_t word = 0; word < sources[source].dword_count; ++word)
				descriptors[source].push_back(Evaluate(sources[source].dwords[word], 0).operand);
		}
	}
	for (const auto value: m_outputs) outputs.push_back(Evaluate(value, 0).operand);
	// SRT reads, descriptors and outputs must be known; a value only block conditions use may read
	// as unknown, which reaches both successors (AbSwitch SRT_OPTIONAL_DIRTY_UNKNOWN, EmitRead).
	{
		std::vector<bool>     required(m_nodes.size(), false);
		std::vector<uint32_t> pending;
		const auto            require = [&](const Operand& operand) {
            if (operand.kind == Kind::Node && operand.value < required.size() &&
                !required[operand.value]) {
                required[operand.value] = true;
                pending.push_back(static_cast<uint32_t>(operand.value));
            }
		};
		for (const auto& read: reads) require(read);
		for (const auto& words: descriptors) {
			for (const auto& word: words) require(word);
		}
		for (const auto& output: outputs) require(output);
		while (!pending.empty()) {
			const auto& node = m_nodes[pending.back()];
			pending.pop_back();
			require(node.result);
			for (const auto& arg: node.args) require(arg);
		}
		for (uint32_t index = 0; index < m_nodes.size(); ++index) {
			m_nodes[index].optional = resources && !required[index];
		}
	}
	Layout();

	Xbyak::Label pass, fail, reset;
	// Unknown targets of walk body references; stubs jump to them after the body.
	std::deque<Xbyak::Label> exits;
	if (m_fast) {
		// rbx: the cached guest page (none yet); callee-saved in the walker's SysV ABI.
		c.push(c.rbx);
		c.mov(c.rbx, ~uint64_t {0});
	}
	c.add(c.rdx, m_bias);
	c.mov(c.qword[At(m_shader_base)], c.rcx);
	for (const auto& [pair, slot]: m_bases) {
		Base({Kind::UserData, pair.first}, {Kind::UserData, pair.second});
		c.mov(c.qword[At(slot)], c.rax);
		if (m_fast && WalkerPrefetchMode() != WalkerPrefetch::Off) {
			EmitPrefetches(pair.first, pair.second);
		}
	}
	Zero(m_reach, m_states_end - m_reach);
	if (m_fast) {
		// The flat SRT (WalkSrt only sizes it): zero, as vector::assign did before the walk.
		const auto bytes = static_cast<uint32_t>(m_plan.srt_reads.size() * sizeof(uint32_t));
		if (bytes <= 1024u) {
			ZeroFast([this](uint32_t at) { return m_code.rsi + at; }, 0u, bytes);
		} else {
			c.mov(c.r11, c.rdi);
			c.mov(c.rdi, c.rsi);
			c.mov(c.ecx, bytes);
			c.xor_(c.eax, c.eax);
			c.rep();
			c.stosb();
			c.mov(c.rdi, c.r11);
		}
	}
	c.lea(c.r8, c.ptr[At(m_plan.srt_captures)]);
	if (!resources) {
		for (uint32_t block = 0; block < blocks.size(); ++block)
			c.mov(c.byte[At(m_reach + block)], 1);
	} else if (!blocks.empty()) {
		// Reachability grows monotonically. A newly reached predecessor of an evaluated
		// control Phi restarts the walk with fresh values; a retreating edge resumes at its target.
		std::vector<std::vector<uint32_t>> rechecks(blocks.size());
		for (uint32_t index = 0; index < m_nodes.size(); ++index) {
			const auto& node = m_nodes[index];
			if (node.inst->GetOpcode() != ValueOpcode::Phi || node.result != Operand {Kind::Node, index}) continue;
			for (const auto block: m_plan.control_phi_predecessors.at(node.inst)) rechecks[block].push_back(node.state);
		}
		std::vector<Xbyak::Label> starts(blocks.size());
		c.mov(c.byte[At(m_reach)], 1);
		c.L(pass);
		for (uint32_t block = 0; block < blocks.size(); ++block) {
			Xbyak::Label next;
			const auto mark = [&](uint32_t target) {
				const auto reach = c.byte[At(m_reach + target)];
				// Reaching a later block without control Phis to recheck only sets its byte.
				if (target > block && rechecks[target].empty()) {
					c.mov(reach, 1);
					return;
				}
				Xbyak::Label reached;
				c.cmp(reach, 0);
				c.jne(reached, Near);
				c.mov(reach, 1);
				for (const auto state: rechecks[target]) {
					c.cmp(c.byte[At(state)], 0);
					c.jne(reset, Near);
				}
				if (target <= block) c.jmp(starts[target], Near);
				c.L(reached);
			};
			const auto& successors = blocks[block].successors;
			const auto  condition  = conditions[block];
			c.L(starts[block]);
			c.cmp(c.byte[At(m_reach + block)], 0);
			c.je(next, Near);
			if (condition.kind == Kind::Constant) {
				mark(successors[condition.value != 0u ? 0 : 1]);
			} else {
				if (condition.kind != Kind::Unknown) {
					auto&        both = exits.emplace_back();
					Xbyak::Label other;
					Fetch(condition, both);
					c.test(c.rax, c.rax);
					c.jz(other, Near);
					mark(successors[0]);
					c.jmp(next, Near);
					c.L(other);
					mark(successors[1]);
					c.jmp(next, Near);
					c.L(both);
				}
				for (const auto successor: successors) mark(successor);
			}
			c.L(next);
		}
	}
	if (resources) {
		// KYTY_WALKER_BATCH: the table reads collected since the last code of the block. A read
		// goes into the run when the routine can evaluate it (BatchRead) and the body has not
		// referenced its value before (a value referenced before is one state test and one load
		// here, less than an entry costs); anything else is emitted as before, behind the call
		// for the run so far, so the reads keep their order. The run never crosses a block.
		std::vector<BatchEntry> run;
		const auto flat = [&](uint32_t slot) {
			const auto offset = slot < reads.size() ? m_plan.srt_reads[slot].flat_offset : UINT32_MAX;
			if (offset >= reads.size()) {
				FlushBatch(run, fail);
				c.jmp(fail, Near);
				return;
			}
			if (m_batch) {
				BatchEntry entry {};
				if (BatchRead(reads[slot], entry) && !m_nodes[reads[slot].value].called) {
					entry.dest = static_cast<int32_t>(offset * sizeof(uint32_t));
					// As Branch notes a body reference: later ones test the state first.
					m_nodes[reads[slot].value].called = true;
					run.push_back(entry);
					return;
				}
				FlushBatch(run, fail);
				g_batch_code_reads.fetch_add(1, std::memory_order_relaxed);
			}
			Fetch(reads[slot], fail);
			c.mov(c.dword[c.rsi + offset * sizeof(uint32_t)], c.eax);
		};
		if (blocks.empty()) {
			for (uint32_t slot = 0; slot < reads.size(); ++slot) flat(slot);
			FlushBatch(run, fail);
		}
		for (uint32_t block = 0; block < blocks.size(); ++block) {
			if (blocks[block].srt_reads.empty()) continue;
			Xbyak::Label skip;
			c.cmp(c.byte[At(m_reach + block)], 0);
			c.je(skip, Near);
			for (const auto slot: blocks[block].srt_reads) flat(slot);
			FlushBatch(run, fail);
			c.L(skip);
		}
		// A source or image no block lists is always active.
		for (uint32_t index = 0; index < sources.size() + m_plan.info.images.size(); ++index) {
			const bool     image = index >= sources.size();
			const uint32_t id    = image ? index - static_cast<uint32_t>(sources.size()) : index;
			bool listed = false;
			for (uint32_t block = 0; block < blocks.size(); ++block) {
				const auto& list = image ? blocks[block].images : blocks[block].sources;
				if (std::ranges::find(list, id) == list.end()) continue;
				if (listed) {
					c.or_(c.al, c.byte[At(m_reach + block)]);
				} else {
					c.mov(c.al, c.byte[At(m_reach + block)]);
				}
				listed = true;
			}
			const auto active = c.byte[At(ActiveOffset(m_plan) + index)];
			if (listed) {
				c.mov(active, c.al);
			} else {
				c.mov(active, 1);
			}
		}
		for (uint32_t source = 0; source < sources.size(); ++source) {
			if (gates[source].empty()) continue;
			auto&      skip  = exits.emplace_back();
			const auto known = c.dword[At(source * DescriptorStride + 8u * sizeof(uint32_t))];
			c.mov(known, 0);
			Gate(gates[source], skip);
			for (uint32_t word = 0; word < descriptors[source].size(); ++word) {
				Fetch(descriptors[source][word], skip);
				c.mov(c.dword[At(source * DescriptorStride + word * sizeof(uint32_t))], c.eax);
			}
			c.mov(known, 1);
			c.L(skip);
		}
	}
	for (uint32_t index = 0; index < outputs.size(); ++index) {
		auto&      skip   = exits.emplace_back();
		const auto output = c.qword[At(OutputOffset(m_plan) + index * 8u)];
		c.mov(output, -1);
		Gate(m_output_gates[index], skip);
		Fetch(outputs[index], skip);
		c.mov(c.eax, c.eax);
		c.mov(output, c.rax);
		c.L(skip);
	}
	c.mov(c.rax, c.r8);
	if (m_fast) {
		// The walk's own exits restore rbx; m_ret stays the thunks' plain return.
		c.pop(c.rbx);
		c.ret();
		c.L(fail);
		c.xor_(c.eax, c.eax);
		c.pop(c.rbx);
		c.ret();
		c.L(m_ret);
		c.ret();
	} else {
		c.L(m_ret);
		c.ret();
		c.L(fail);
		c.xor_(c.eax, c.eax);
		c.ret();
	}
	if (resources && !blocks.empty()) {
		c.L(reset);
		Zero(m_states, m_states_end - m_states);
		c.lea(c.r8, c.ptr[At(m_plan.srt_captures)]);
		c.jmp(pass, Near);
	}
	m_body = false;
	// KYTY_WALKER_MAP: null unless the variable names a file.
	auto* const walker_code = dynamic_cast<WalkerCode*>(&m_code);
	auto* const map_sink    = walker_code != nullptr ? walker_code->map : nullptr;
	NoteWalkerMap(map_sink, 'R', "thunks", Variant(), c.getSize());
	for (uint32_t index = 0; index < m_nodes.size(); ++index) {
		if (Thunk(index)) {
			if (map_sink != nullptr) [[unlikely]] {
				NoteWalkerMap(map_sink, 'T', ValueOpcodeName(m_nodes[index].inst->GetOpcode()),
				              Variant(), c.getSize());
			}
			EmitNode(index);
		}
	}
	NoteWalkerMap(map_sink, 'R', "stubs", Variant(), c.getSize());
	for (auto& stub: m_stubs) {
		c.L(stub.entry);
		Branch(stub.operand, *stub.unknown);
		c.jmp(stub.back, Near);
	}
	NoteWalkerMap(map_sink, 'R', "cold_loads", Variant(), c.getSize());
	if (m_fast) EmitColdLoads();
	if (m_batch) {
		// Data, not code: the tools leave the region out of what they decode.
		NoteWalkerMap(map_sink, 'R', "tables", Variant(), c.getSize());
		EmitBatchTables();
		g_batch_walkers.fetch_add(1, std::memory_order_relaxed);
	}
	NoteWalkerMap(map_sink, 'R', "end", Variant(), c.getSize());
	m_plan.srt_scratch.assign(m_plan.srt_captures / 8u + m_captures, 0u);
	m_plan.srt_user_data = m_user_data;
	if (auto* code = dynamic_cast<WalkerCode*>(&m_code); code != nullptr) {
		code->user_data_mask = m_user_wide ? 0u : m_user_mask;
		code->user_data_mask_valid = !m_user_wide;
	}
	// CompileSrtWalker makes the code executable once every variant is emitted.
}

// KYTY_DUMP_PLAN=<hash>[,<hash>...] (diagnostic, 2026-11-19): WalkSrt prints each listed shader's
// plan once (descriptor sources, SRT reads, uniform fill, block conditions, buffers) as value trees.
std::string PlanValueString(Value value, std::unordered_map<const Inst*, uint32_t>& ids,
                            uint32_t depth) {
	value = value.Resolve();
	if (value.IsEmpty()) return "<null>";
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) {
		switch (value.GetType()) {
			case Type::ScalarReg: return fmt::format("s{}", RegIndex(value.ScalarRegister()));
			case Type::VectorReg: return fmt::format("v{}", RegIndex(value.VectorRegister()));
			case Type::U1: return value.U1() ? "true" : "false";
			case Type::U32: return fmt::format("0x{:x}", value.U32());
			case Type::U64: return fmt::format("0x{:x}", value.U64());
			default: return fmt::format("<{}>", TypeName(value.GetType()));
		}
	}
	if (const auto known = ids.find(inst); known != ids.end()) return fmt::format("%{}", known->second);
	if (depth > 32) return "...";
	const auto id = static_cast<uint32_t>(ids.size() + 1);
	ids.emplace(inst, id);
	std::string text = fmt::format("%{}={}(", id, ValueOpcodeName(inst->GetOpcode()));
	for (size_t i = 0; i < inst->NumArgs(); i++) {
		if (i != 0) text += ",";
		text += PlanValueString(inst->Arg(i), ids, depth + 1);
	}
	return text + ")";
}

void DumpPlanOnce(const ResourcePlan& plan) {
	static const std::vector<uint64_t> wanted = [] {
		std::vector<uint64_t> hashes;
		if (const char* list = std::getenv("KYTY_DUMP_PLAN"); list != nullptr) {
			for (const char* cursor = list; *cursor != '\0';) {
				char*      end  = nullptr;
				const auto hash = std::strtoull(cursor, &end, 16);
				if (end == cursor) break;
				hashes.push_back(hash);
				// ',' or ';' (the run scripts pass environment lists split at commas).
				cursor = *end == ',' || *end == ';' ? end + 1 : end;
			}
		}
		return hashes;
	}();
	if (wanted.empty() || std::ranges::find(wanted, plan.shader_hash) == wanted.end()) return;
	static std::mutex                              mutex;
	static std::unordered_set<const ResourcePlan*> printed;
	std::scoped_lock                               lock(mutex);
	if (!printed.insert(&plan).second) return;
	std::unordered_map<const Inst*, uint32_t> ids;
	std::string text = fmt::format(
	    "plan {:016x}: stage {} user_data {}+{} walker_user_data {} sources {} srt_reads {} "
	    "blocks {} fill words {} kind {} bounded {}\n",
	    plan.shader_hash, static_cast<int>(plan.stage), plan.user_data_base, plan.user_data_count,
	    plan.srt_user_data, plan.descriptor_sources.size(), plan.srt_reads.size(),
	    plan.control_flow.size(), plan.uniform_fill.fill.words,
	    static_cast<int>(plan.uniform_fill.fill.kind), plan.uniform_fill.fill.bounded_elements);
	for (size_t i = 0; i < plan.descriptor_sources.size(); i++) {
		const auto& source = plan.descriptor_sources[i];
		text += fmt::format("  source {} dwords {}{}:", i, source.dword_count,
		                    source.indirect_descriptor ? " indirect" : "");
		for (uint32_t word = 0; word < source.dword_count; word++) {
			text += " " + PlanValueString(source.dwords[word], ids, 0);
		}
		text += "\n";
	}
	for (size_t i = 0; i < plan.srt_reads.size(); i++) {
		text += fmt::format("  srt_read {} flat {}: {}\n", i, plan.srt_reads[i].flat_offset,
		                    PlanValueString(plan.srt_reads[i].value, ids, 0));
	}
	const auto& fill = plan.uniform_fill;
	if (fill.fill.words != 0 || !fill.element_count.IsEmpty()) {
		text += "  uniform_fill values:";
		for (const auto& value: fill.values) text += " " + PlanValueString(value, ids, 0);
		text += " pattern_size " + PlanValueString(fill.pattern_size, ids, 0) + " element_count " +
		        PlanValueString(fill.element_count, ids, 0) + "\n";
	}
	for (size_t i = 0; i < plan.control_flow.size(); i++) {
		if (!plan.control_flow[i].condition.IsEmpty()) {
			text += fmt::format("  block {} condition {}\n", i,
			                    PlanValueString(plan.control_flow[i].condition, ids, 0));
		}
	}
	for (const auto& [address, size]: plan.source_reads) {
		text += fmt::format("  source_read 0x{:x}+{}\n", address, size);
	}
	for (size_t i = 0; i < plan.info.buffers.size(); i++) {
		const auto& buffer = plan.info.buffers[i];
		text += fmt::format("  buffer {} source {} read {} written {} atomic {} scalar {} extent {}\n",
		                    i, buffer.source, buffer.read, buffer.written, buffer.atomic,
		                    buffer.scalar, buffer.max_byte_extent);
	}
	std::fputs(text.c_str(), stdout);
	std::fflush(stdout);
}

} // namespace

const char* SrtWaitFixState() noexcept {
	switch (WaitFixMode()) {
		case WaitFix::On: return "on";
		case WaitFix::Verify: return "verify";
		case WaitFix::VerifyInject: return "verify-inject";
		case WaitFix::Ab: return "ab";
		case WaitFix::Off: break;
	}
	return g_wait_fix_ab_refused ? "ab-refused" : "off";
}

void CompileSrtWalker(ResourcePlan& plan, std::span<const Value> values) {
	auto  owned = std::make_unique<WalkerCode>();
	auto& code  = *owned;
	plan.srt_code = std::move(owned);
	std::vector<WalkerMapRegion> map_regions;
	if (WalkerMapPath() != nullptr) [[unlikely]] {
		code.map = &map_regions;
		NoteWalkerMap(code.map, 'R', "body", WalkerVariant::Reference, 0);
	}
	WalkerCompiler(plan, code).Compile(values);
	if (FastWalkerWanted()) {
		// AbSwitch SRT_WALKER_FAST: the fast variant follows in the same buffer. Its analysis and
		// layout repeat the reference's exactly (same plan, deterministic passes); check that.
		const auto captures  = plan.srt_captures;
		const auto scratch   = plan.srt_scratch.size();
		const auto user_data = plan.srt_user_data;
		const auto mask      = code.user_data_mask;
		const bool valid     = code.user_data_mask_valid;
		const auto same      = [&] {
            return plan.srt_captures == captures && plan.srt_scratch.size() == scratch &&
                   plan.srt_user_data == user_data && code.user_data_mask == mask &&
                   code.user_data_mask_valid == valid;
		};
		// KYTY_WALKER_BATCH=1|verify: the fast variant is the one with tables; =ab: a third
		// variant follows the fast one.
		const auto batch  = WalkerBatchMode();
		const bool tables = batch == WalkerBatch::On || batch == WalkerBatch::Verify;
		if (batch != WalkerBatch::Off && code.map != nullptr) [[unlikely]] {
			NoteBatchRoutineInMap();
		}
		code.fast_entry = code.getSize();
		NoteWalkerMap(code.map, 'R', "body", tables ? WalkerVariant::Batch : WalkerVariant::Fast,
		              code.getSize());
		WalkerCompiler(plan, code, true, tables).Compile(values);
		if (!same() || code.fast_entry == 0) {
			EXIT("SRT walker: the fast variant's layout differs (hash=%016" PRIx64 ")\n",
			     plan.shader_hash);
		}
		if (batch == WalkerBatch::Ab) {
			code.batch_entry = code.getSize();
			NoteWalkerMap(code.map, 'R', "body", WalkerVariant::Batch, code.getSize());
			WalkerCompiler(plan, code, true, true).Compile(values);
			if (!same()) {
				EXIT("SRT walker: the layout of the variant with tables differs (hash=%016" PRIx64
				     ")\n",
				     plan.shader_hash);
			}
		}
	}
	code.readyRE();
	EXIT_IF(Xbyak::GetError() != 0);
	if (code.map != nullptr) [[unlikely]] {
		code.map    = nullptr;
		code.counts = WriteWalkerMap({.hash        = plan.shader_hash,
		                              .stage       = static_cast<int>(plan.stage),
		                              .plan        = reinterpret_cast<uint64_t>(&plan),
		                              .fast_entry  = code.fast_entry,
		                              .batch_entry = code.batch_entry},
		                             code, map_regions);
	}
}

bool SrtWalkerUserDataMask(const ResourcePlan& plan, uint64_t& mask) noexcept {
	const auto* code = dynamic_cast<const WalkerCode*>(plan.srt_code.get());
	if (code == nullptr || !code->user_data_mask_valid) return false;
	mask = code->user_data_mask;
	return true;
}

// KYTY_SRT_OPTIONAL_DIAG: the sources and images that a walk with unknown optional loads made active
// but the precise re-walk did not (printed with their descriptor words), and a 5 s summary.
static bool SrtOptionalDiagEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SRT_OPTIONAL_DIAG");
		return value != nullptr && *value == '1';
	}();
	return enabled;
}

static void LogOptionalDifferences(const ResourcePlan& plan, std::span<const uint8_t> optimistic) {
	static std::mutex mutex;
	static uint64_t   diff_walks = 0, unknown_walks = 0, logged = 0;
	static int64_t    window_start = 0;
	// At most 3 lines per (plan, index), 600 in all.
	static std::map<std::pair<uint64_t, uint32_t>, uint32_t> per_key;
	std::scoped_lock  lock(mutex);
	unknown_walks++;
	const auto* precise = Scratch(plan);
	const auto  sources = static_cast<uint32_t>(plan.descriptor_sources.size());
	const auto  count   = sources + static_cast<uint32_t>(plan.info.images.size());
	bool        differs = false;
	for (uint32_t index = 0; index < count; ++index) {
		const auto offset = ActiveOffset(plan) + index;
		const bool opt    = optimistic[offset] != 0;
		const bool exact  = precise[offset] != 0;
		if (opt == exact) continue;
		differs = true;
		if (logged >= 600 || per_key[{plan.shader_hash, index}]++ >= 3) continue;
		logged++;
		const bool     image  = index >= sources;
		const uint32_t source = image ? plan.info.images[index - sources].source : index;
		std::string    words;
		if (source < sources) {
			uint32_t dwords[9] {};
			std::memcpy(dwords, optimistic.data() + source * DescriptorStride, sizeof(dwords));
			for (uint32_t w = 0; w < 9; ++w) words += fmt::format(" {:08x}", dwords[w]);
		}
		std::printf("srt-optional-diff: plan %016" PRIx64 " %s %u (source %u) active optimistic %d "
		            "precise %d words%s\n",
		            plan.shader_hash, image ? "image" : "source",
		            image ? index - sources : index, source, opt ? 1 : 0, exact ? 1 : 0,
		            words.c_str());
	}
	diff_walks += differs ? 1 : 0;
	const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	if (window_start == 0) window_start = now;
	if (now - window_start >= 5'000'000'000) {
		const double s = static_cast<double>(now - window_start) / 1e9;
		std::printf("srt-optional-diag: %.1fs unknown_walks/s=%.1f diff_walks/s=%.1f\n", s,
		            static_cast<double>(unknown_walks) / s, static_cast<double>(diff_walks) / s);
		std::fflush(stdout);
		unknown_walks = diff_walks = 0;
		window_start  = now;
	}
}

namespace {

using WalkerEntry = const uint64_t* KYTY_SYSV_ABI (*)(const uint32_t*, uint32_t*, uint64_t*, uint64_t);

// One call of a walker variant; the reference starts at the code buffer, the fast one at fast_entry
// and, with KYTY_WALKER_BATCH=ab, the one with tables at batch_entry.
const uint64_t* CallWalker(const ResourcePlan& plan, const WalkerCode& code, size_t variant_entry,
                           const SrtRuntime& runtime, std::vector<uint32_t>& flat) {
	const auto entry = reinterpret_cast<uintptr_t>(code.getCode()) + variant_entry;
	return reinterpret_cast<WalkerEntry>(entry)(runtime.user_data.data(), flat.data(),
	                                            plan.srt_scratch.data(), runtime.shader_base);
}

// KYTY_VERIFY_WALKER: one walker run's complete result.
struct WalkerRun {
	size_t                end = SIZE_MAX; // capture end in scratch qwords; SIZE_MAX: the walk failed
	std::vector<uint64_t> scratch;
	std::vector<uint32_t> flat;
	uint32_t              unknowns = 0; // g_optional_unknowns after the run

	bool operator==(const WalkerRun& other) const = default;
};

// GPU-thread counters of the verify mode (plain globals: see the thread_local note above).
uint64_t g_verify_walker_equal    = 0;
uint64_t g_verify_walker_unstable = 0;
uint64_t g_verify_walker_skipped  = 0;

void ReportWalkerDifference(const ResourcePlan& plan, const WalkerRun& reference, const WalkerRun& fast) {
	const auto signed_end = [](size_t end) { return end == SIZE_MAX ? -1ll : static_cast<long long>(end); };
	std::printf("srt-walker-verify: plan %016" PRIx64 " stage %u differs: end %lld/%lld (qwords, -1 failed) "
	            "optional unknowns %u/%u (reference/fast)\n",
	            plan.shader_hash, static_cast<uint32_t>(plan.stage), signed_end(reference.end),
	            signed_end(fast.end), reference.unknowns, fast.unknowns);
	const auto* left  = reinterpret_cast<const uint8_t*>(reference.scratch.data());
	const auto* right = reinterpret_cast<const uint8_t*>(fast.scratch.data());
	const auto  bytes = std::min(reference.scratch.size(), fast.scratch.size()) * sizeof(uint64_t);
	for (size_t byte = 0, shown = 0; byte < bytes && shown < 16; ++byte) {
		if (left[byte] == right[byte]) continue;
		const char* region = byte < ActiveOffset(plan)      ? "descriptor words"
		                     : byte < OutputOffset(plan)    ? "activity"
		                     : byte < plan.srt_captures     ? "outputs/slots/reach/states/bases"
		                                                    : "captures";
		std::printf("  scratch byte %zu (%s): %02x/%02x\n", byte, region, left[byte], right[byte]);
		shown++;
	}
	for (size_t slot = 0, shown = 0; slot < reference.flat.size() && slot < fast.flat.size() && shown < 16; ++slot) {
		if (reference.flat[slot] == fast.flat[slot]) continue;
		std::printf("  flat %zu: %08x/%08x\n", slot, reference.flat[slot], fast.flat[slot]);
		shown++;
	}
	std::fflush(stdout);
}

// Runs the reference and the fast walker from the same scratch contents and optional-unknown count
// and exits when they differ while the reference reproduces its own result (a difference the
// reference does not reproduce comes from guest memory or GPU state changing between the runs,
// e.g. an optional load whose GPU write completed; such a walk is retried, at most three times).
// The result left in place is the last run's.
const uint64_t* VerifyWalk(const ResourcePlan& plan, const WalkerCode& code, size_t fast_entry,
                           const SrtRuntime& runtime, std::vector<uint32_t>& flat) {
	const auto                  count    = plan.srt_reads.size();
	const auto                  unknowns = g_optional_unknowns;
	const std::vector<uint64_t> before   = plan.srt_scratch;
	size_t                      last_end = SIZE_MAX;
	const auto                  run      = [&](bool fast) {
		std::copy(before.begin(), before.end(), plan.srt_scratch.begin());
		g_optional_unknowns = unknowns;
		// The fast walker zeroes the flat SRT itself: start it from garbage to check that.
		flat.assign(count, fast ? 0xcdcdcdcdu : 0u);
		const auto* end = CallWalker(plan, code, fast ? fast_entry : 0u, runtime, flat);
		WalkerRun   result;
		result.end   = end == nullptr ? SIZE_MAX : static_cast<size_t>(end - plan.srt_scratch.data());
		last_end     = result.end;
		result.scratch  = plan.srt_scratch;
		result.flat     = flat;
		result.unknowns = g_optional_unknowns;
		return result;
	};
	const auto finish = [&]() -> const uint64_t* {
		return last_end == SIZE_MAX ? nullptr : plan.srt_scratch.data() + last_end;
	};
	for (int attempt = 0; attempt < 3; ++attempt) {
		const auto reference = run(false);
		const auto fast      = run(true);
		if (fast == reference) {
			if ((g_verify_walker_equal++ & ((uint64_t {1} << 20u) - 1u)) == 0) {
				std::printf("srt-walker-verify: %" PRIu64 " walks equal, %" PRIu64 " unstable retries, %" PRIu64
				            " unverified\n",
				            g_verify_walker_equal, g_verify_walker_unstable, g_verify_walker_skipped);
				std::fflush(stdout);
			}
			return finish();
		}
		const auto again = run(false);
		if (again == reference) {
			ReportWalkerDifference(plan, reference, fast);
			EXIT("SRT walker verify: the fast walker differs from the reference (hash=%016" PRIx64 ")\n",
			     plan.shader_hash);
		}
		g_verify_walker_unstable++;
	}
	g_verify_walker_skipped++;
	return finish();
}

// One walk with the selected variant (the reference and the fast one at fast_entry under
// KYTY_VERIFY_WALKER).
const uint64_t* RunWalker(const ResourcePlan& plan, const WalkerCode& code, bool fast,
                          size_t fast_entry, const SrtRuntime& runtime,
                          std::vector<uint32_t>& flat) {
	if (code.fast_entry != 0 && VerifyWalkerEnabled()) [[unlikely]] {
		return VerifyWalk(plan, code, fast_entry, runtime, flat);
	}
	if (fast) {
		// The fast walker zeroes the flat SRT at entry.
		flat.resize(plan.srt_reads.size());
	} else {
		flat.assign(plan.srt_reads.size(), 0u);
	}
	return CallWalker(plan, code, fast ? fast_entry : 0u, runtime, flat);
}

} // namespace

bool WalkSrt(const ResourcePlan& plan, const SrtRuntime& runtime, std::vector<uint32_t>& flat,
             std::vector<std::pair<uint64_t, uint64_t>>* reads) {
	if (plan.srt_code == nullptr || runtime.user_data.size() < plan.srt_user_data) return false;
	DumpPlanOnce(plan);
	// CompileSrtWalker is the only producer of srt_code.
	const auto& code = static_cast<const WalkerCode&>(*plan.srt_code);
	const bool  fast = code.fast_entry != 0 &&
	                  Common::AbSwitch::Enabled(Common::AbSwitch::SRT_WALKER_FAST);
	// KYTY_WALKER_BATCH=ab: the variant with tables while the carrier bit is set.
	const size_t fast_entry =
	    code.batch_entry != 0 && CarrierBitSet() ? code.batch_entry : code.fast_entry;
	t_running_walker    = &code;
	t_walker_shader     = plan.shader_hash;
	t_walker_user_data  = runtime.user_data.data();
	t_walker_user_count = static_cast<uint32_t>(runtime.user_data.size());
	g_srt_load_check = Common::AbSwitch::Enabled(Common::AbSwitch::SRT_LOAD_CHECK) ? 1 : 0;
	g_optional_unknowns = 0;
	const auto* end = RunWalker(plan, code, fast, fast_entry, runtime, flat);
	if (end != nullptr && g_optional_unknowns != 0 && SrtOptionalDiagEnabled()) [[unlikely]] {
		// Keep this walk's descriptors and activity, then walk again waiting for the GPU (the
		// precise result is the one used, so the diagnostic behaves like bit 59 off).
		const auto* scratch = Scratch(plan);
		const std::vector<uint8_t> optimistic(scratch, scratch + OutputOffset(plan));
		g_force_precise = true;
		end = RunWalker(plan, code, fast, fast_entry, runtime, flat);
		g_force_precise = false;
		if (end != nullptr) LogOptionalDifferences(plan, optimistic);
	}
	t_running_walker = nullptr;
	if (code.counts != nullptr) [[unlikely]] {
		// KYTY_WALKER_MAP: this walk and the guest reads it captured.
		NoteWalkerMapWalk(*code.counts, end != nullptr
		                                    ? static_cast<uint64_t>(end - (plan.srt_scratch.data() +
		                                                                   plan.srt_captures / 8u))
		                                    : 0u);
	}
	if (end == nullptr) return false;
	if (reads != nullptr) {
		// Resizing first lets the copy vectorize; emplace_back reloads the vector's end per read.
		const std::span captured {plan.srt_scratch.data() + plan.srt_captures / 8u, end};
		const auto      first = reads->size();
		reads->resize(first + captured.size());
		std::ranges::transform(captured, reads->data() + first, [](uint64_t address) {
			return std::pair {address, uint64_t {sizeof(uint32_t)}};
		});
	}
	return true;
}

bool WalkedValue(const ResourcePlan& plan, Value value, uint32_t& result) {
	value = value.Resolve();
	uint64_t bits = 0;
	if (value.IsImmediate()) {
		if (!ImmediateBits(value, bits)) return false;
		result = static_cast<uint32_t>(bits);
		return true;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return false;
	EXIT_IF(inst->WalkOutput() == UINT32_MAX);
	std::memcpy(&bits, Scratch(plan) + OutputOffset(plan) + inst->WalkOutput() * 8u, sizeof(bits));
	result = static_cast<uint32_t>(bits);
	return bits <= UINT32_MAX;
}

bool WalkedDescriptor(const ResourcePlan& plan, uint32_t source, DescriptorValue& result) {
	if (source >= plan.descriptor_sources.size()) return false;
	std::array<uint32_t, 9> words {};
	std::memcpy(words.data(), Scratch(plan) + source * DescriptorStride, DescriptorStride);
	if (words[8] == 0u) return false;
	result = {};
	result.dword_count = plan.descriptor_sources[source].dword_count;
	std::copy_n(words.begin(), result.dword_count, result.dwords.begin());
	return true;
}

bool WalkedActive(const ResourcePlan& plan, uint32_t source) {
	return Scratch(plan)[ActiveOffset(plan) + source] != 0u;
}

bool WalkedImageActive(const ResourcePlan& plan, uint32_t image) {
	return Scratch(plan)[ActiveOffset(plan) + plan.descriptor_sources.size() + image] != 0u;
}

bool ValidateRuntimeValue(const ResourcePlan& program, Value value, RuntimeValueType type) {
	return RuntimeValidator(program, type).Run(value);
}

bool ValidateWaveUniformValue(const ResourcePlan& program, Value value) {
	return RuntimeValidator(program, RuntimeValueType::Any, true).Run(value);
}

namespace {
uint64_t g_walker_skipped_loads = 0;
} // namespace

uint32_t SrtWalkerLastOptionalUnknowns() noexcept {
	return g_optional_unknowns;
}

uint64_t SrtWalkerSkippedLoads() noexcept {
	return g_walker_skipped_loads;
}

void NoteSrtWalkerSkippedLoad() noexcept {
	g_walker_skipped_loads++;
}

uint64_t SrtWalkerGuardedLoads() noexcept {
	return g_walker_guarded_loads.load(std::memory_order_relaxed);
}

void NoteSrtWalkerGuardedLoad() noexcept {
	g_walker_guarded_loads.fetch_add(1, std::memory_order_relaxed);
}

bool SrtPageReadWatched(uint64_t address) noexcept {
	// The same test LoadGuest emits.
	const auto* lookup = PageManager::AccessLookup();
	const void* table  = lookup->regions;
	if (table == nullptr) return false;
	const uint64_t region = address >> lookup->region_shift;
	if (region >= lookup->region_count) return false;
	const auto* base = static_cast<const uint8_t* const*>(table)[region];
	if (base == nullptr) return false;
	const uint64_t page = (address >> lookup->page_shift) & lookup->page_mask;
	return (base[page * lookup->page_stride + lookup->pages_offset] & lookup->access_mask) != 0;
}

SrtWalkerBatchTotals SrtWalkerBatchStats() noexcept {
	return {.walkers      = g_batch_walkers.load(),
	        .runs         = g_batch_runs.load(),
	        .table_reads  = g_batch_reads.load(),
	        .code_reads   = g_batch_code_reads.load(),
	        .evaluated    = g_batch_evaluated,
	        .page_misses  = g_batch_misses,
	        .helper_reads = g_batch_slow,
	        .unknown      = g_batch_unknown};
}

uint32_t SrtWalkerLoadLength(uint64_t rip) {
	// The walker's own code, or the routine its table runs call (KYTY_WALKER_BATCH; base and size
	// are zero without it, which no address passes).
	if (t_running_walker == nullptr ||
	    (rip - reinterpret_cast<uint64_t>(t_running_walker->getCode()) >=
	         t_running_walker->getSize() &&
	     rip - g_batch_routine_base.load(std::memory_order_relaxed) >=
	         g_batch_routine_size.load(std::memory_order_relaxed)))
		return 0;
	const auto* code = reinterpret_cast<const uint8_t*>(rip);
	return code[0] == 0x41u && code[1] == 0x8bu && code[2] == 0x02u ? 3 : 0;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
