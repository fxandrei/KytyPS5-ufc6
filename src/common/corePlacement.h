#ifndef KYTY_COMMON_CORE_PLACEMENT_H_
#define KYTY_COMMON_CORE_PLACEMENT_H_

namespace Common::CorePlacement {

// Windows only: with AbSwitch RESERVE_CORE, a physical core is kept for the GPU command-processor
// thread, which limits UFC 6's fight: a game thread on the same core (the busy-waiting audio
// watchdog, the job workers) would take half of its execution resources. KYTY_GPU_CORE=<logical
// processor> picks the core (default 2, the second core).

// Called by the GPU thread whenever the switch changes: it moves to the reserved logical processor
// above normal priority and every other thread of the process off that core, or all back.
void SetReserved(bool reserved);

// AbSwitch OWN_CORES (bit 48): one physical core for the GPU thread and a second for the
// record-stream consumer, everything else off both (KYTY_GPU_CORE / KYTY_RECORD_CORE pick the
// logical processors; a record id of 0 means the consumer is not known yet or absent). Called by
// the GPU thread when the switch or the consumer's thread id changes.
void SetOwnCores(bool own, unsigned record_thread_id);

// Called when a guest thread starts: it stays off the reserved core(s) while any are reserved.
void KeepOffReservedCore();

// KYTY_CORE_GUARD (2026-12-24, Windows, default off): keeps the second logical processor of the command
// processor's core empty. The core is reserved with CPU sets (Common::Thread::ReserveCoreForCurrentThread),
// which keeps this process's other threads away but nobody else: in UFC 6's fights at 2560x1440 other
// threads ran on that second logical processor for about half of every frame, and the command processor's
// CPU time per frame followed that share (14.6 ms with it empty, 18.7 ms with it full, same draws and
// uploads; combat-60/prof4). With the guard, a thread of this process sits on that logical processor at
// time-critical priority and does nothing but wait in MWAITX, which leaves the core's execution resources
// to the command processor (measured: combat-60/pkg-guard/bench).
//   unset, 0: off.   1: on.   ab: on while AbSwitch bit 56 (DOWNLOAD_WINDOW_16K) is set; that bit's own
//   reader tests bit 57 first, which is in DEFAULT_MASK.
//   KYTY_CORE_GUARD_WAIT=0|1|2: MWAITX with the C0 hint (default), MWAITX with the C1 hint, a PAUSE loop
//   (also the fallback where MONITORX is missing).
// GuardWanted is one relaxed load when the switch is off. SetGuarded is called by the command
// processor's thread when the wanted state changes; it does nothing unless that thread holds a reserved
// core of exactly two logical processors.
bool GuardWanted();
void SetGuarded(bool guarded);

// KYTY_CP_CORE (2026-12-24, Windows, default unset): which core the command processor reserves.
// ReserveCoreForCurrentThread takes the core Windows ranks highest (scheduling class), which is also the
// core Windows prefers for every other program's threads: its second logical processor is as busy as the
// rest of the machine. "worst" moves the reservation to the core of the lowest scheduling class among the
// cores of the highest efficiency class (never the first core, which serves interrupts).
//   unset, best: as before.   worst: the lowest-ranked core.   ab: the lowest-ranked core while AbSwitch
//   bit 56 is set (not together with KYTY_CORE_GUARD=ab: one carrier, and the guard keeps the logical
//   processors it found when it first went on).
//   quiet: starts on the lowest-ranked core; a scout thread then measures every candidate core's load
//   without this process (a third of a second each, the candidate left out of the process default CPU
//   sets meanwhile) and the load beside the command processor, and moves the reservation to the
//   quietest core when that is better by 0.10 of a logical processor. quiet-ab: that while bit 56 is set.
// AlternateCoreWanted is one relaxed load when the switch is unset. SetAlternateCore is called by the
// command processor's thread when the wanted state changes.
bool AlternateCoreWanted();
void SetAlternateCore(bool alternate);

// KYTY_SINK_CORES=<n>[,ab] (n = 1 or 2; with KYTY_CP_CORE=worst): the n cores Windows ranks highest are left
// out of the process default CPU sets as well, so no thread of this process runs on them. Measured reason
// (2026-12-24, prof8): the load beside the command processor on its reserved core follows how busy the
// other logical processors are (0.03 of a logical processor below 5 busy ones, 0.60 above 10): whatever
// finds no other idle processor lands on the reserved core's free sibling. A core this process never
// uses is the idle place such a thread finds first. `,ab`: only while AbSwitch bit 56 is set
// (KYTY_CP_CORE must then be a fixed value, not `ab`). SinkWanted is one relaxed load when unset.
bool SinkWanted();
void SetSink(bool sink);

// KYTY_CP_FENCE=1|ab (with KYTY_CP_CORE=worst): every other thread of this process gets a hard affinity mask
// without the command processor's core, and a helper repeats that every two seconds for threads created
// since (new guest threads do it themselves, KeepOffReservedCore). Reason: CPU sets are a soft affinity; a
// thread may be scheduled outside its sets when they are busy, and the load beside the command processor
// rises with the load of the other logical processors (2026-12-24, prof8). `ab`: while AbSwitch bit 56 is set
// (KYTY_CP_CORE must then be fixed, and KYTY_SINK_CORES must not use `,ab`). FenceWanted is one relaxed
// load when unset.
bool FenceWanted();
void SetFence(bool fence);

// Bit 0: the guard is on. Bit 1: the alternate core is in use. Bit 2: the sink cores are left out.
// Bit 3: the fence is on. For per-frame diagnostics.
int TraceState();

// The calling thread's description (what KYTY_SAMPLE_THREAD and perf.csv's thread columns find it by).
void NameCurrentThread(const wchar_t* name);

// The calling thread runs above normal priority (AbSwitch GPU_THREAD_PRIORITY), or back at normal.
void SetCurrentThreadAboveNormal(bool above_normal);

} // namespace Common::CorePlacement

#endif /* KYTY_COMMON_CORE_PLACEMENT_H_ */
