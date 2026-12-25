#ifndef KYTY_COMMON_FRAME_TRACE_H_
#define KYTY_COMMON_FRAME_TRACE_H_

#include "common/debugCounters.h"
#include "common/tsc.h"

#include <atomic>
#include <cstdint>
#include <type_traits>

// Diagnostic, off unless KYTY_FRAME_TRACE=<path> (2026-12-09): a timeline of the events that couple
// the guest's threads, the command processor, the record thread, the host GPU and the display.
// Events are kept only while the KYTY_SAMPLE_CONTROL file starts with '1' (the 4K harness opens it
// for the combat window; a missing file keeps the trace closed) and are written to <path> (then
// <path>.1, .2, ...) when the window closes, with <path>.threads.txt naming the threads.
// kyty-dev/handoff/2026-12-07/4k/tools/frame_trace.py reads them. No behaviour changes: while the
// window is closed each hook costs one relaxed load.
//
// Detail events (2026-12-23, events 30-38; kyty-dev/handoff/2026-12-23/impl-instrumentation reads
// them): slow PM4 packets, buffer-cache work, texture downloads, Vulkan memory and the source of
// synchronous readbacks. KYTY_FRAME_TRACE_DETAIL=<mask of Detail bits> picks them (default all;
// 0 records the 2026-12-22 event set only). KYTY_FRAME_TRACE_SLOW_US (default 1000) is the
// CpPacketSlow threshold, KYTY_FRAME_TRACE_UPLOAD_MIN_KIB (default 64) the smallest traced upload.
// A fatal exit (EXIT, device loss) or quick_exit writes the open window before the process ends.
//
// KYTY_FRAME_TRACE_TSC (2026-12-24, combat-60 package B0) picks the clock of the per-packet timing
// (TimeCpStep, DetailPackets): unset/0 two QueryPerformanceCounter readings per packet as before;
// 1 two rdtsc readings, and one QueryPerformanceCounter only for a packet over the threshold (its
// duration is converted to QPC ticks, so the file format is unchanged); verify both clocks on
// every packet, the records as with 0, and the first packet on which they disagree prints one
// line and ends the process; ab rdtsc only while AbSwitch bit 53 is set (TEXTURE_PLAN_MEMO, whose
// own reader is inert while bit 62 TEXTURE_MEMO_WIDE is set, as it is by default).
namespace Common::FrameTrace {

enum class Event : uint16_t {
	None = 0,
	GuestSubmit,       // a = queue id, b = submission type (guest thread or VideoOut)
	SuspendWaitBegin,  // guest thread waits for the command processor's previous suspend point
	SuspendWaitEnd,
	CpSubmitBegin,     // a = queue id, b = submission type
	CpSubmitEnd,       // a = queue id, b = 1 if the submission completed (0 = blocked, retried)
	CpCommandBegin,    // a host command another thread sent to the GPU thread (SendCommand*)
	CpCommandEnd,
	CpIdleBegin,       // the GPU thread waits for work
	CpIdleEnd,
	SemWaitBegin,      // a = tick waited for, b = last known completed tick
	SemWaitEnd,        // a = tick, b = 0 spin / 1 blocking wait
	TickPushed,        // a = tick handed to the record stream or submit queue
	TickSubmitted,     // a = tick, after vkQueueSubmit returned
	GpuCbStart,        // a = tick, b = GPU timestamp of the command buffer's start (ns, GPU clock)
	GpuCbEnd,          // a = tick, b = GPU timestamp of its end (ns, GPU clock)
	FlipRequest,       // a = request id, b = 1 from the GPU (end-of-pipe flip), 0 from a CPU call
	FlipReady,         // a = request id
	FlipPresented,     // a = group id
	Vblank,            // a = vblank count, b = 1 if a flip was presented at this vblank
	DisplayWait,       // a guest queue waits until a display buffer is no longer shown; a = 1
	                   // (KYTY_FLIP_EVENT_EARLY): it waits at a flip packet for a present
	ReadbackBegin,     // a = guest address, b = size | 1 << 63 on the GPU thread
	ReadbackEnd,
	EqueueWaitBegin,   // a = event queue, b = timeout in us (UINT64_MAX = none)
	EqueueWaitEnd,     // a = events returned, b = first event's (filter << 32) | ident (low 32)
	EopInterrupt,      // a = interrupt event id, b = context id
	CpFlush,           // a = tick submitted by a command-processor flush, b = reason
	BufferReadbackBegin,   // a = guest address, b = requested size | 1 << 63 for invalidation
	BufferReadbackPublish, // a = guest address, b = packed bytes | 1 << 63 for BAR
	BufferReadbackEnd,     // a = guest address
	// 2026-12-23 detail events. Append only: the parsers index events by number.
	CpPacketSlow,         // at the end of a PM4 packet or CP step that took >= the slow threshold:
	                      // a = SlowPacketA(op, submit id), b = duration in QPC ticks
	BufferWorkBegin,      // a = guest address, b = WithKind(bytes, BufferWork)
	BufferWorkEnd,        // a, b: see BufferWork
	TextureDownloadBegin, // a = guest address, b = WithKind(bytes, TextureSource)
	TextureDownloadEnd,   // a = tick holding the copy (0 = nothing downloaded),
	                      // b = WithKind(path | levels << 8, TextureSource)
	VkMemoryBegin,        // a = requested bytes (0 = not known yet), b = MemoryB(op, ...)
	VkMemoryEnd,          // a = allocation bytes, b = MemoryB(op, dedicated, failed, type, usage, result)
	ReadbackSource,       // a = guest address, b = SourceB(source, packet, bytes)
	TraceFlush,           // a = FlushReason; the last record of a window written by a fatal exit
	// 2026-12-24, KYTY_FLIP_EVENT_EARLY (event 39). FlipPresented stays the real present.
	FlipEventEarly,       // the flip event and status of a request were given to the title at the
	                      // request: a = request id, b = flips of its port in flight (this one
	                      // included). A request without this note is told at its FlipPresented.
};

// Detail bits of KYTY_FRAME_TRACE_DETAIL. g_open is 0 while the window is closed and
// DetailBase | <enabled detail bits> while it is open, so every hook tests one relaxed load.
enum Detail : uint32_t {
	DetailBase       = 1u << 0,
	DetailPackets    = 1u << 1, // CpPacketSlow
	DetailBufferWork = 1u << 2, // BufferWorkBegin/End
	DetailTexture    = 1u << 3, // TextureDownloadBegin/End
	DetailVkMemory   = 1u << 4, // VkMemoryBegin/End
	DetailSources    = 1u << 5, // ReadbackSource
	DetailAll = DetailPackets | DetailBufferWork | DetailTexture | DetailVkMemory | DetailSources,
};

// CpPacketSlow op: a PM4 IT opcode (0x00-0xff) or a command-processor step outside the packets.
enum SlowOp : uint32_t {
	SlowOpBdaSync      = 0x100, // RenderContext::RequestBdaSync at the start of a slice
	SlowOpSliceFlush   = 0x101, // BufferFlush after a command slice
	SlowOpGc           = 0x102, // SuspendPoint: RenderContext::RunGarbageCollector
	SlowOpSuspendFlush = 0x103, // SuspendPoint: BufferFlush
	SlowOpFlipPrep     = 0x104, // FlipPreparation slice
	SlowOpBufferInit   = 0x105, // BufferInit at the start of a slice
};

// BufferWork kinds (bits 56-63 of BufferWorkBegin/End b).
//   CreateBuffer: begin a = page-aligned request, b = bytes; end a = new buffer's guest base,
//                 b = buffer bytes (bits 0-39) | overlaps joined << 40 (bits 40-55).
//   JoinOverlap:  begin and end a = the old buffer's guest base, begin b = its bytes.
//   UploadCopies: begin a = first copy's guest address, b = total bytes; end a = total bytes,
//                 b = copies (bits 0-31) | 1 << 32 if a temporary upload buffer was allocated
//                 | 1 << 33 if chunked through the staging ring (KYTY_UPLOAD_CHUNK_MIB)
//                 | its batches (bits 34-49) | 1 << 50 if the caller is SynchronizeBda.
enum BufferWork : uint8_t {
	BufferWorkCreate = 1,
	BufferWorkJoin   = 2,
	BufferWorkUpload = 3,
};

// TextureDownload sources (bits 56-63) and paths (end b bits 0-7).
enum TextureSource : uint8_t {
	TextureSourceOther  = 0,
	TextureSourceGc     = 1, // pressured texture-cache eviction (RunGarbageCollector)
	TextureSourceQueued = 2, // DownloadQueuedImages (readback or storage write-back)
};
enum TexturePath : uint8_t {
	TexturePathLinear    = 0,
	TexturePathDepth     = 1,
	TexturePathTiled     = 2,
	TexturePathTransform = 3,
	TexturePathNone      = 0xff, // nothing downloaded (backing unreadable)
};

// VkMemory ops (b bits 0-7).
enum MemoryOp : uint8_t {
	MemoryBufferCreate  = 1, // vmaCreateBuffer (Buffer)
	MemoryBufferDestroy = 2, // vmaDestroyBuffer (Buffer)
	MemoryImageCreate   = 3, // vmaCreateImage (GraphicContext::CreateImage, pool misses)
	MemoryImageDestroy  = 4, // vmaDestroyImage (DeleteImage, pool trims)
	MemoryDeviceAlloc   = 5, // vkAllocateMemory called by VMA (a block or a dedicated allocation)
	MemoryDeviceFree    = 6, // vkFreeMemory called by VMA
};

// ReadbackSource sources (b bits 0-7): who asked for a synchronous readback or invalidation.
enum ReadbackSourceKind : uint8_t {
	SourceUnknown        = 0,
	SourceUnmap          = 1, // RenderContext::UnmapMemory (one record per unmap command, too)
	SourceWriteFault     = 2, // guest write to a protected page
	SourceReadFault      = 3, // read of a GPU-written page (guest thread or the CP itself)
	SourceHostInvalidate = 4, // RenderContext::InvalidateMemory (host I/O into guest memory)
	SourceCpRead         = 5, // Memory::TryReadBufferBacking (CP reads guest memory)
	SourceIndirectArgs   = 6, // dispatch indirect arguments
	SourceTextureRead    = 7, // texture cache reads GPU-written buffer bytes
	SourceTextureWrite   = 8, // texture cache publishes keys over a buffer
	SourceFill           = 9, // BufferCache::FillBuffer through the CPU
};

enum FlushReason : uint8_t {
	FlushFatal = 1, // EXIT, EXIT_IF, EXIT_NOT_IMPLEMENTED (a device loss ends in one of them)
	FlushExit  = 2, // quick_exit (Subsystems::EmergencyShutdownActive) with the window open
};

inline constexpr uint64_t KindShift      = 56;
inline constexpr uint64_t ValueMask      = (uint64_t {1} << KindShift) - 1;
inline constexpr uint32_t PacketValid    = 1u << 12; // t_packet: a traced packet is running
inline constexpr uint64_t SourceBytesMax = (uint64_t {1} << 40) - 1;

[[nodiscard]] constexpr uint64_t SlowPacketA(uint32_t op, uint64_t submit_id) noexcept {
	return (op & 0xfffu) | submit_id << 16u;
}
[[nodiscard]] constexpr uint64_t WithKind(uint64_t value, uint8_t kind) noexcept {
	return (value & ValueMask) | uint64_t {kind} << KindShift;
}
[[nodiscard]] constexpr uint64_t MemoryB(uint8_t op, bool dedicated, bool failed,
                                         uint32_t memory_type, uint32_t usage,
                                         int32_t result) noexcept {
	return uint64_t {op} | (dedicated ? uint64_t {1} << 8u : 0) |
	       (failed ? uint64_t {1} << 9u : 0) | uint64_t {memory_type & 0xffu} << 16u |
	       uint64_t {usage & 0xffu} << 24u | uint64_t {static_cast<uint32_t>(result)} << 32u;
}
[[nodiscard]] constexpr uint64_t SourceB(uint8_t source, uint32_t packet,
                                         uint64_t bytes) noexcept {
	return uint64_t {source} | uint64_t {packet & 0x1fffu} << 8u |
	       (bytes < SourceBytesMax ? bytes : SourceBytesMax) << 24u;
}

struct Record {
	int64_t  t;   // QueryPerformanceCounter
	uint32_t tid; // Windows thread id
	uint16_t type;
	uint16_t pad;
	uint64_t a;
	uint64_t b;
};
static_assert(sizeof(Record) == 32);

enum class StepClock : uint8_t { Qpc, Tsc, Verify, Ab };
// AbSwitch::TEXTURE_PLAN_MEMO carries KYTY_FRAME_TRACE_TSC=ab.
inline constexpr uint32_t TscAbCarrierBit = 53;

extern std::atomic<uint32_t> g_open;
extern int64_t               g_slow_ticks;       // CpPacketSlow threshold in QPC ticks
extern uint64_t              g_slow_tsc_ticks;   // the same threshold in TSC ticks
extern StepClock             g_step_clock;       // KYTY_FRAME_TRACE_TSC, read once
extern uint64_t              g_upload_min_bytes; // smallest UploadCopies traced as BufferWork

// The PM4 opcode | PacketValid of the packet this thread runs while a trace window is open, and
// the outermost SourceScope's source (both 0 otherwise).
inline thread_local uint32_t t_packet = 0;
inline thread_local uint8_t  t_source = SourceUnknown;

void Emit(Event event, uint64_t a, uint64_t b) noexcept;
// Emits a record stamped with `t` (a value of Now()).
void EmitAt(Event event, int64_t t, uint64_t a, uint64_t b) noexcept;
// QueryPerformanceCounter; only hooks inside an open window read it.
[[nodiscard]] int64_t Now() noexcept;

inline void Note(Event event, uint64_t a = 0, uint64_t b = 0) noexcept {
	if (g_open.load(std::memory_order_relaxed) != 0) [[unlikely]] {
		Emit(event, a, b);
	}
}

// Detail events: recorded only while the window is open and `detail` is enabled.
inline void Note(Detail detail, Event event, uint64_t a = 0, uint64_t b = 0) noexcept {
	if ((g_open.load(std::memory_order_relaxed) & detail) != 0) [[unlikely]] {
		Emit(event, a, b);
	}
}

[[nodiscard]] inline bool Open() noexcept {
	return g_open.load(std::memory_order_relaxed) != 0;
}

[[nodiscard]] inline bool Open(Detail detail) noexcept {
	return (g_open.load(std::memory_order_relaxed) & detail) != 0;
}

// Called at the end of a timed step: emits CpPacketSlow if it took at least the threshold.
void EndSlowStep(uint32_t op, uint64_t submit_id, int64_t start) noexcept;
// The same for a step timed with the TSC: `ticks` TSC ticks, already known to reach the threshold.
void EndSlowStepTsc(uint32_t op, uint64_t submit_id, uint64_t ticks) noexcept;

// The start of a timed step on the clock KYTY_FRAME_TRACE_TSC picked.
struct StepStart {
	int64_t   value = 0; // Now(), or the TSC
	StepClock clock = StepClock::Qpc;
	Tsc::Bracket bracket; // verify: a QPC reading between two TSC readings
};
[[nodiscard]] bool      StepUsesTscAb() noexcept;      // ab: the carrier bit is set
[[nodiscard]] StepStart BeginVerifyStep() noexcept;    // verify: both clocks
void EndVerifyStep(uint32_t op, uint64_t submit_id, const StepStart& start) noexcept;

inline thread_local uint32_t t_tsc_steps = 0;

[[nodiscard]] inline StepStart BeginStep() noexcept {
	const StepClock clock = g_step_clock;
	if (clock == StepClock::Qpc || (clock == StepClock::Ab && !StepUsesTscAb())) {
		return {Now(), StepClock::Qpc, {}};
	}
	if (clock == StepClock::Verify) [[unlikely]] {
		return BeginVerifyStep();
	}
	return {static_cast<int64_t>(Tsc::Ticks()), StepClock::Tsc, {}};
}

inline void EndStep(uint32_t op, uint64_t submit_id, const StepStart& start) noexcept {
	if (start.clock == StepClock::Qpc) {
		EndSlowStep(op, submit_id, start.value);
		return;
	}
	if (start.clock == StepClock::Verify) [[unlikely]] {
		EndVerifyStep(op, submit_id, start);
		return;
	}
	const uint64_t ticks = Tsc::Ticks() - static_cast<uint64_t>(start.value);
	// Life counter (perf.csv ft_tsc_packets), added in steps of 256.
	if ((++t_tsc_steps & 0xffu) == 0) {
		DebugCounters::Add(DebugCounters::Counter::FrameTraceTscPackets, 256);
	}
	if (ticks >= g_slow_tsc_ticks) [[unlikely]] {
		EndSlowStepTsc(op, submit_id, ticks);
	}
}

// Runs `step` (a PM4 packet handler or a CP step); with DetailPackets on, times it and emits
// CpPacketSlow when it was slow. A PM4 opcode (< 0x100) is also published in t_packet.
template <typename Step>
inline auto TimeCpStep(uint32_t op, uint64_t submit_id, Step&& step) {
	if (!Open(DetailPackets)) [[likely]] {
		return step();
	}
	const StepStart start  = BeginStep();
	const uint32_t  packet = t_packet;
	if (op < 0x100u) {
		t_packet = op | PacketValid;
	}
	if constexpr (std::is_void_v<decltype(step())>) {
		step();
		t_packet = packet;
		EndStep(op, submit_id, start);
	} else {
		auto result = step();
		t_packet    = packet;
		EndStep(op, submit_id, start);
		return result;
	}
}

// Names the source of the synchronous readbacks and invalidations under it, on this thread. The
// outermost scope wins (a CPU fill that invalidates through RenderContext stays a fill).
class SourceScope {
public:
	explicit SourceScope(ReadbackSourceKind source) noexcept: m_set(Open(DetailSources)) {
		if (m_set) [[unlikely]] {
			m_previous = t_source;
			if (m_previous == SourceUnknown) {
				t_source = source;
			}
		}
	}
	~SourceScope() {
		if (m_set) [[unlikely]] {
			t_source = m_previous;
		}
	}
	SourceScope(const SourceScope&)            = delete;
	SourceScope& operator=(const SourceScope&) = delete;

private:
	bool    m_set;
	uint8_t m_previous = SourceUnknown;
};

// Emits ReadbackSource for this thread's current source (or `source`) and PM4 packet.
inline void NoteSource(uint64_t address, uint64_t bytes) noexcept {
	if (Open(DetailSources)) [[unlikely]] {
		Emit(Event::ReadbackSource, address, SourceB(t_source, t_packet, bytes));
	}
}
inline void NoteSource(ReadbackSourceKind source, uint64_t address, uint64_t bytes) noexcept {
	if (Open(DetailSources)) [[unlikely]] {
		Emit(Event::ReadbackSource, address, SourceB(source, t_packet, bytes));
	}
}

// Reads KYTY_FRAME_TRACE once and starts the control thread when it is set. Safe to call often.
void Initialize();

// Writes the open window (if any) and stops the control thread: for exits that skip the control
// thread's close (EXIT, device loss, quick_exit). Safe to call from any thread, more than once.
void WriteOpenWindowForExit(FlushReason reason) noexcept;

} // namespace Common::FrameTrace

#endif /* KYTY_COMMON_FRAME_TRACE_H_ */
