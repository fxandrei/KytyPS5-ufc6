#ifndef KYTY_COMMON_FRAME_TRACE_H_
#define KYTY_COMMON_FRAME_TRACE_H_

#include <atomic>
#include <cstdint>

// Diagnostic, off unless KYTY_FRAME_TRACE=<path> (2026-12-09): a timeline of the events that couple
// the guest's threads, the command processor, the record thread, the host GPU and the display.
// Events are kept only while the KYTY_SAMPLE_CONTROL file starts with '1' (the 4K harness opens it
// for the combat window; a missing file keeps the trace closed) and are written to <path> (then
// <path>.1, .2, ...) when the window closes, with <path>.threads.txt naming the threads.
// kyty-dev/handoff/2026-12-07/4k/tools/frame_trace.py reads them. No behaviour changes: while the
// window is closed each hook costs one relaxed load.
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
	DisplayWait,       // a guest queue waits until a display buffer is no longer shown
	ReadbackBegin,     // a = guest address, b = size | 1 << 63 on the GPU thread
	ReadbackEnd,
	EqueueWaitBegin,   // a = event queue, b = timeout in us (UINT64_MAX = none)
	EqueueWaitEnd,     // a = events returned, b = first event's (filter << 32) | ident (low 32)
	EopInterrupt,      // a = interrupt event id, b = context id
	CpFlush,           // a = tick submitted by a command-processor flush, b = reason
};

struct Record {
	int64_t  t;   // QueryPerformanceCounter
	uint32_t tid; // Windows thread id
	uint16_t type;
	uint16_t pad;
	uint64_t a;
	uint64_t b;
};
static_assert(sizeof(Record) == 32);

extern std::atomic<bool> g_open;

void Emit(Event event, uint64_t a, uint64_t b) noexcept;

inline void Note(Event event, uint64_t a = 0, uint64_t b = 0) noexcept {
	if (g_open.load(std::memory_order_relaxed)) [[unlikely]] {
		Emit(event, a, b);
	}
}

[[nodiscard]] inline bool Open() noexcept {
	return g_open.load(std::memory_order_relaxed);
}

// Reads KYTY_FRAME_TRACE once and starts the control thread when it is set. Safe to call often.
void Initialize();

} // namespace Common::FrameTrace

#endif /* KYTY_COMMON_FRAME_TRACE_H_ */
