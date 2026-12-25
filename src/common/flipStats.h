#ifndef KYTY_COMMON_FLIP_STATS_H_
#define KYTY_COMMON_FLIP_STATS_H_

#include "common/tsc.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Measurement only, off unless KYTY_FLIP_STATS is set (2026-12-24, combat-60 package B0): one CSV
// row per flip with what the command processor (CP) did since the previous flip, to regress the
// per-frame CP time on its causes (faults, protection calls, buffer sync, chain breaks, record
// thread). No decision of the emulator depends on anything here.
//
//   KYTY_FLIP_STATS=1       rows from the start
//   KYTY_FLIP_STATS=verify  rows, and every flip cross-checks the new counters against existing
//                           ones (handled faults, protection calls, the draw chain's serial at
//                           every draw packet, the draw counters) and the TSC against
//                           QueryPerformanceCounter; the first difference prints one line and
//                           ends the process. It needs DebugCounters on (KYTY_PERF_CSV does
//                           that): 1,024 rows in a row without them end the process as well.
//   KYTY_FLIP_STATS=ab      rows and counters only while AbSwitch bit 40 is set
//                           (DEFER_GUEST_COPIES: off by default, no code reads it), alternated
//                           through KYTY_AB_FILE. One `ab` switch per carrier per run: bit 40 also
//                           carries KYTY_CP_WRITE_NOFAULT, KYTY_SHADOW_RATE and KYTY_ORDERED_SERIAL.
//   KYTY_FLIP_STATS_OUT     the row file (default <KYTY_PERF_CSV>.flips.csv, else
//                           kyty-flip-stats.csv); <row file>.chain.txt holds the chain-break detail
//   KYTY_FLIP_STATS_CHAIN=0 leaves the chain-break classifier out (its hooks run once per PM4
//                           packet and register write, the costliest part); the cb_*, gap_*,
//                           cx_*, uc_* and packets columns are 0 then
//
// Cost while off: every hook is `if (Collecting()) [[unlikely]]`, a byte load that is never
// written. While on: the CP adds to plain (non-atomic) fields; the record thread and the guest's
// threads use relaxed atomics on the fault and protection paths only.
namespace Common::FlipStats {

enum class Mode : uint8_t { Off, On, Verify, Ab };

// AbSwitch::DEFER_GUEST_COPIES carries KYTY_FLIP_STATS=ab (flipStats.cpp asserts the number).
// Not bit 29: CP_DELAY_PROBE is live (DelayProbe() runs in every draw and dispatch).
inline constexpr uint32_t AbCarrierBit = 40;

enum ThreadClass : uint8_t { ClassGuest = 0, ClassRecord = 1, ClassCp = 2, ClassCount = 3 };

// Counted per thread class. *Ticks are TSC ticks.
enum ClassField : uint32_t {
	FaultRead,
	FaultReadTicks,
	FaultWrite,
	FaultWriteTicks,
	TightenCalls, // protection calls that add a watcher (pages lose access)
	TightenPages,
	TightenTicks,
	LoosenCalls,
	LoosenPages,
	LoosenTicks,
	WalkerDirty, // guarded SRT walker loads that went to the GPU's bytes
	WalkerDirtyTicks,
	ClassFieldCount
};

// Counted on the CP only.
enum CpField : uint32_t {
	IdleTicks, // waiting for work in GuestGpu::ThreadRun
	Packets,
	TightenHist0, // CP tightening calls by duration: < 1 us, 1-2, 2-4, 4-8, 8-16, >= 16 us
	TightenHist1,
	TightenHist2,
	TightenHist3,
	TightenHist4,
	TightenHist5,
	BdaCalls,
	BdaNonEmpty,
	BdaWalkTicks, // queue walk + ForEachUploadRange (protection included)
	BdaCopyTicks, // UploadCopies
	BdaQueuedRanges,
	BdaQueuedPages,
	BdaRanges, // upload ranges ForEachUploadRange reported
	BdaPages,
	BdaBytes,
	BdaCopies,
	BdaProtectCalls, // protection calls made inside SynchronizeBda
	BdaProtectPages,
	BdaProtectTicks,
	BdaRegions,    // tracker regions the upload ranges of a sync touch, summed over syncs
	BdaMergedRuns, // page runs left when a sync's upload ranges are merged per region
	CbDraws,       // draws seen by the chain-break classifier
	CbNone,        // ... with no serial bump since the previous draw
	CbSetCtx,      // ... first bump: SET_CONTEXT_REG
	CbCtxIndirect, // ... SET_CONTEXT_REG_INDIRECT
	CbUconfig,     // ... SET_UCONFIG_REG / _INDEX that writes registers
	CbUcIndirect,  // ... SET_UCONFIG_REG_INDIRECT
	CbUcTag,       // ... SET_UCONFIG_REG carrying a driver tag (flip, wait, workload, reset)
	CbNop,         // ... NOP (any R)
	CbDrawOp,      // ... the draw's own opcode is not exempt (indirect and multi draws)
	CbDispatch,    // ... DISPATCH_DIRECT / DISPATCH_INDIRECT
	CbAsync,       // ... a packet of an asynchronous compute queue
	CbReset,       // ... CommandProcessor::Reset
	CbOther,
	GapRegs,     // draws whose gap held only register packets and neutral NOPs
	GapTgtSame,  // ... in which no written value of the Targets class differed
	GapDynSame,  // ... Dynamic class
	GapPipeSame, // ... Pipeline class
	GapAllSame,  // ... no class at all
	CxWrites,
	CxChanged,
	UcWrites,
	UcChanged,
	// TakeTargetMemo, counting only: draws that missed on the serial and would have passed every
	// later test of the function (rendering instance, masks, structure generation, targets).
	TmSerialRestOk,
	// ... and whose gap held only register packets none of which changed a Targets-class value
	// (needs the chain classifier): what a per-class serial can recover at most.
	TmSerialRestTgtSame,
	// Resource materialization (MaterializeResources / MaterializeWalked) on the CP.
	MatCalls,      // calls with complete resource tracking
	MatNoMemo,     // ... without a memo object
	MatCooldown,   // post-walk calls skipped by the memo's miss cooldown
	MatIneligible, // post-walk calls of a plan the memo cannot serve (indirect descriptors)
	MatMissNoKey,  // eligible calls without a stored key
	MatMissKey,    // eligible calls whose key differs from the stored one
	MatMissW0,     // ... only in descriptor word 0 of some sources (low address word)
	MatMissW01,    // ... only in descriptor words 0 and 1 (address, and word 1's other fields)
	// Recorded Vulkan commands of the CP (commandHooks.cpp), counting only.
	EmitPdPackets, // push-descriptor packets
	EmitPdRepeat,  // ... equal to the previous one of that command buffer, bind point, layout, set
	EmitPdWrites,  // descriptor writes in them
	EmitPdRepeatWrites,
	EmitPcPackets, // push-constant packets
	EmitPcRepeat,  // ... equal to the previous one of that command buffer, layout, stages, range
	EmitPcBytes,
	// KYTY_FLIP_STATS=verify: draw packets whose gap was checked against g_target_state_serial.
	VfDraws,
	CpFieldCount
};

// What a PM4 packet is to the draw chain (the graphics layer classifies, see chainClass.h).
enum class PacketKind : uint8_t {
	Exempt,       // does not bump g_target_state_serial and is not a draw
	ExemptDraw,   // a draw whose opcode is exempt
	Register,     // bumps; writes context or UCONFIG registers through the register tables
	Neutral,      // bumps; touches no register (NOP, markers)
	Forget,       // bumps; replaces register state wholesale (the shadow is forgotten)
	Other,        // bumps; anything else
	BreakingDraw, // a draw whose opcode bumps
};

// Per-flip bucket of a first breaker.
enum class Bucket : uint8_t {
	SetCtx,
	CtxIndirect,
	Uconfig,
	UcIndirect,
	UcTag,
	Nop,
	DrawOp,
	Dispatch,
	Async,
	Reset,
	Other,
};

// Register class bits (chainClass.h); Unclassified registers count as all three.
inline constexpr uint8_t RegTargets      = 1;
inline constexpr uint8_t RegDynamic      = 2;
inline constexpr uint8_t RegPipeline     = 4;
inline constexpr uint8_t RegAll          = 7;
inline constexpr uint8_t RegUnclassified = 8;

inline constexpr uint32_t CxRegisters = 0x400;  // Pm4::CX_NUM
inline constexpr uint32_t UcRegisters = 0x4000; // Pm4::UC_NUM
// First-breaker codes: a PM4 opcode, or one of these ranges.
inline constexpr uint32_t CodeNop      = 0x100; // + R (0..63)
inline constexpr uint32_t CodeUcTag    = 0x140; // + tag >> 24 (0..255)
inline constexpr uint32_t CodeAsync    = 0x240; // + opcode (0..255)
inline constexpr uint32_t CodeReset    = 0x340;
inline constexpr uint32_t CodeCount    = 0x341;
inline constexpr uint32_t TightenEdges = 5;

namespace Detail {
// Cache-line layout. While collecting, the command processor writes its counters at packet and
// draw rate and other threads write theirs on the fault and protection paths; every hook on every
// thread reads the gate. Each group has whole cache lines of its own, so that a counter write
// never takes a line away from a reader: neither the gate nor an unrelated global the linker
// happens to place next to the counters (in the first build of this package that was
// Common::DebugCounters' enable flag, which every thread reads on every counter update).
inline constexpr size_t CacheLine = 64;

// Read by every hook; written only when collection starts or stops (the CP thread, and tests).
struct alignas(CacheLine) Gate {
	std::atomic<uint8_t> collect {0};
	std::atomic<uint8_t> collect_chain {0}; // collect and KYTY_FLIP_STATS_CHAIN != 0
	bool                 active = false;    // KYTY_FLIP_STATS is not off (set by the CP thread)
	// Incremented whenever collection starts (CP thread): shadows kept by hooks forget their state.
	uint32_t collect_epoch = 0;
	// TSC ticks of 1, 2, 4, 8 and 16 us (set with the calibration).
	uint64_t tighten_edges[TightenEdges] {};
};
static_assert(sizeof(Gate) == CacheLine);
inline Gate g_gate;

// Written by the command processor thread only.
struct alignas(CacheLine) CpOwned {
	uint64_t field[CpFieldCount] {};
	uint64_t by_class[ClassFieldCount] {};
	bool     in_bda = false;
	// The gap that ended at the latest draw packet: bit 0 = it held a breaker and only register
	// packets, bit 1 = no Targets-class value changed in it (0 while the classifier is off).
	uint8_t last_gap = 0;
};
inline CpOwned g_cp_owned;

// Written by the guest's threads and the record thread (by_class is indexed by ClassGuest and
// ClassRecord), relaxed atomics; the record thread's run totals have a line of their own.
struct alignas(CacheLine) Shared {
	std::atomic<uint64_t> by_class[2][ClassFieldCount] {};
	// Guarded walker loads (any thread) whose fault was handled and whose bytes could not be read
	// afterwards: handled faults DebugCounters::GpuFaults does not count (the verify mode's exact
	// allowance; expected to stay 0).
	std::atomic<uint64_t>                    walker_unread {0};
	alignas(CacheLine) std::atomic<uint64_t> record_run_ticks {0};
	std::atomic<uint64_t>                    record_runs {0};
};
inline Shared g_shared;

inline thread_local uint8_t t_class = ClassGuest;
} // namespace Detail

[[nodiscard]] inline bool Collecting() noexcept {
	return Detail::g_gate.collect.load(std::memory_order_relaxed) != 0;
}

// The chain-break classifier's hooks (per packet and per register write).
[[nodiscard]] inline bool CollectingChain() noexcept {
	return Detail::g_gate.collect_chain.load(std::memory_order_relaxed) != 0;
}

[[nodiscard]] inline bool OnCp() noexcept {
	return Detail::t_class == ClassCp;
}

[[nodiscard]] inline bool CollectingOnCp() noexcept {
	return Collecting() && OnCp();
}

inline void SetThreadClass(ThreadClass thread_class) noexcept {
	Detail::t_class = thread_class;
}

inline void AddCp(CpField field, uint64_t value = 1) noexcept {
	Detail::g_cp_owned.field[field] += value;
}

inline void AddClass(ClassField field, uint64_t value) noexcept {
	const auto thread_class = Detail::t_class;
	if (thread_class == ClassCp) {
		Detail::g_cp_owned.by_class[field] += value;
	} else {
		Detail::g_shared.by_class[thread_class][field].fetch_add(value, std::memory_order_relaxed);
	}
}

// A GPU page fault this thread handled (HandleGpuFault returned true).
inline void NoteFault(bool write, uint64_t ticks) noexcept {
	AddClass(write ? FaultWrite : FaultRead, 1);
	AddClass(write ? FaultWriteTicks : FaultReadTicks, ticks);
}

// One protection call of the page tracker (PageManager::Impl::Protect).
inline void NoteProtect(bool tighten, uint64_t pages, uint64_t ticks) noexcept {
	AddClass(tighten ? TightenCalls : LoosenCalls, 1);
	AddClass(tighten ? TightenPages : LoosenPages, pages);
	AddClass(tighten ? TightenTicks : LoosenTicks, ticks);
	if (Detail::t_class == ClassCp) {
		if (tighten) {
			uint32_t bucket = 0;
			while (bucket < TightenEdges && ticks >= Detail::g_gate.tighten_edges[bucket]) {
				bucket++;
			}
			Detail::g_cp_owned.field[TightenHist0 + bucket]++;
		}
		if (Detail::g_cp_owned.in_bda) {
			Detail::g_cp_owned.field[BdaProtectCalls]++;
			Detail::g_cp_owned.field[BdaProtectPages] += pages;
			Detail::g_cp_owned.field[BdaProtectTicks] += ticks;
		}
	}
}

// TakeTargetMemo (CP): see TmSerialRestOk.
inline void NoteSerialMissRestOk() noexcept {
	Detail::g_cp_owned.field[TmSerialRestOk]++;
	if (Detail::g_cp_owned.last_gap == 3) {
		Detail::g_cp_owned.field[TmSerialRestTgtSame]++;
	}
}

// A guarded walker load the backing store could not serve. `unread`: its fault was handled and
// the bytes could still not be read (the load completes as zero and GpuFaults does not count it).
inline void NoteWalkerDirty(uint64_t ticks, bool unread = false) noexcept {
	AddClass(WalkerDirty, 1);
	AddClass(WalkerDirtyTicks, ticks);
	if (unread) [[unlikely]] {
		Detail::g_shared.walker_unread.fetch_add(1, std::memory_order_relaxed);
	}
}

// The record thread worked for `ticks` between finding work and running out of it. One writer.
inline void NoteRecordRun(uint64_t ticks) noexcept {
	auto& total = Detail::g_shared.record_run_ticks;
	total.store(total.load(std::memory_order_relaxed) + ticks, std::memory_order_relaxed);
	auto& runs = Detail::g_shared.record_runs;
	runs.store(runs.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

// ---- Out of line (flipStats.cpp); callers test Collecting() or Active() first. ----

// KYTY_FLIP_STATS, read once.
[[nodiscard]] Mode GetMode() noexcept;
// True when the flip hook has anything to do (mode != Off); CP thread only.
[[nodiscard]] inline bool Active() noexcept {
	return Detail::g_gate.active;
}

// The CP thread, once: class, calibration, row file. The record thread, once: class and a handle
// the CP reads its cycle time through.
void InitializeCpThread();
void RegisterRecordThread();

// What the caller knows and this module cannot (it does not link the graphics layer).
struct FlipContext {
	uint8_t kind       = 0;     // 0 = end-of-pipe flip, 1 = CPU flip preparation
	bool    trace_open = false; // Common::FrameTrace window
	// The page manager's own count of protection calls (g_page_protect_calls), the verify mode's
	// reference. A reader, not a value: the verifier reads it itself, before and after its own
	// totals, so that calls other threads complete while the command processor is descheduled
	// between the two cannot look like a difference. Null: no reference (the check is skipped).
	uint64_t (*protect_calls)() = nullptr;
};
// CP thread, at a flip: refreshes the collection state (ab) and writes the row.
void OnFlip(const FlipContext& context);
// Writes buffered rows to the files (CP thread; rows are flushed every 8 rows anyway).
void Flush() noexcept;

// Buffer sync (CP thread).
void BdaBegin(uint64_t queued_ranges, uint64_t queued_bytes, uint64_t page_bytes,
              uint64_t region_bytes) noexcept;
void BdaRange(uint64_t address, uint64_t bytes) noexcept;
void BdaWalked(uint64_t copies, uint64_t bytes) noexcept;
void BdaCopied() noexcept;

// Draw chain (CP thread). `code` is a first-breaker code, `bucket` its per-flip column.
// `serial` is g_target_state_serial after this packet's own bump, if it has one: the verify mode
// requires, at every draw packet, "a breaker was seen since the previous draw packet" to equal
// "the serial moved since the previous draw packet" (the property the cb_* columns stand for).
void ChainPacket(PacketKind kind, uint32_t code, Bucket bucket, uint64_t serial) noexcept;
// A register write through the context (space 0) or UCONFIG (space 1) table of the graphics queue.
void ChainRegisterWrite(uint32_t space, uint32_t offset, uint32_t value,
                        uint8_t reg_class) noexcept;
// CommandProcessor::Reset: a serial bump outside the packet loop.
void ChainReset() noexcept;

// ---- For tests and the verify mode. ----

// The row the next flip would write, without writing it (cumulative values are differenced
// against the previous row). Used by the tests.
struct RowSnapshot {
	std::vector<std::string> names;
	std::vector<uint64_t>    values;
	[[nodiscard]] uint64_t   Get(std::string_view name) const noexcept;
};
// Invariants every row must satisfy; false and a reason otherwise.
[[nodiscard]] bool CheckRow(const RowSnapshot& row, std::string* why);
// Tests: start collecting on this thread as the CP without a file, and build a row. `verify`:
// with the per-draw serial check of the verify mode.
void                      TestBegin(bool verify = false);
[[nodiscard]] RowSnapshot TestRow(const FlipContext& context);
// Tests: TestRow, then everything KYTY_FLIP_STATS=verify checks at a flip; false and the reason
// where the verify mode would end the process.
[[nodiscard]] bool TestVerifyRow(const FlipContext& context, RowSnapshot* row, std::string* why);
void               TestEnd();
// Tests: the chain-break detail as the snapshot block the detail file gets.
[[nodiscard]] std::string TestChainSnapshot();
// Runs of pages left when page ranges are merged per region of `region_bytes`; `regions` gets the
// number of regions touched. Ranges are (address, bytes), any order.
[[nodiscard]] uint64_t MergedRuns(std::vector<std::pair<uint64_t, uint64_t>>& ranges,
                                  uint64_t page_bytes, uint64_t region_bytes, uint64_t* regions,
                                  uint64_t* pages) noexcept;

} // namespace Common::FlipStats

#endif /* KYTY_COMMON_FLIP_STATS_H_ */
