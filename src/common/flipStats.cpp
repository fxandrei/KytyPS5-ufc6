#define _CRT_SECURE_NO_WARNINGS // NOLINT: fopen and getenv are fine for this local profiling aid.

#include "common/flipStats.h"

#include "common/abSwitch.h"
#include "common/assert.h"
#include "common/config.h"
#include "common/debugCounters.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Common::FlipStats {

namespace {

using Counter = DebugCounters::Counter;

// How a cumulative source becomes a row value.
enum class Unit : uint8_t {
	Absolute, // written as it is
	Delta,    // difference to the previous row
	TscNs,    // difference, TSC ticks to ns
	QpcNs,    // difference, QPC ticks to ns
	Filetime, // difference, 100 ns units to ns
};

struct ChainState {
	uint32_t first     = 0; // first breaker of the open gap: code + 1, 0 = none
	Bucket   bucket    = Bucket::Other;
	bool     regs_only = true;
	uint8_t  changed   = 0;
	uint32_t epoch     = 1; // a shadow entry is known while its epoch matches
	std::array<uint32_t, CxRegisters + UcRegisters> shadow {};
	std::array<uint32_t, CxRegisters + UcRegisters> known {};
	std::array<uint64_t, CxRegisters + UcRegisters> writes {};
	std::array<uint64_t, CxRegisters + UcRegisters> changes {};
	std::array<uint8_t, CxRegisters + UcRegisters>  reg_class {};
	std::array<uint64_t, CodeCount>                 first_hist {};
	std::array<uint64_t, CodeCount>                 packet_hist {};
	// KYTY_FLIP_STATS=verify, per draw packet: g_target_state_serial at the previous draw packet,
	// and the draw packets whose gap the classifier and the serial saw differently.
	bool     verify            = false;
	bool     have_draw_serial  = false;
	uint64_t draw_serial       = 0;
	uint64_t serial_mismatches = 0;
	uint64_t mismatch_draw     = 0; // classified draws (CbDraws) before the first of them
	uint32_t mismatch_first    = 0; // its gap's first breaker: code + 1, 0 = none
	uint64_t mismatch_moved    = 0; // how far the serial moved in that gap
};

struct VerifyState {
	bool have_base  = false;
	bool fault_base = false; // the fault baselines were taken with DebugCounters on
	// Baselines. Each total of the hooks was read between two readings of its reference (the
	// protection calls) or around one reading of it (the faults), see VerifyCumulative.
	uint64_t base_faults_before = 0, base_faults_after = 0, base_faults_ref = 0;
	uint64_t base_unread = 0;
	uint64_t base_protect = 0, base_protect_ref_before = 0, base_protect_ref_after = 0;
	uint64_t last_protect_ref  = 0;
	bool     protect_ref_valid = true;
	Tsc::Bracket last_bracket;
	bool         have_bracket  = false;
	double       max_clock_err = 0.0;
	// What the checks covered (the progress line): a verify run counts for what ran, not for
	// what it was started as.
	uint64_t rows             = 0; // rows checked
	uint64_t rows_faults      = 0; // ... whose fault totals were compared with GpuFaults
	uint64_t rows_protect     = 0; // ... whose protection totals were compared with the page manager's
	uint64_t rows_draws       = 0; // ... whose draw inequalities had both sides (classifier and DebugCounters on)
	uint64_t rows_counters_off = 0; // ... with DebugCounters off
	uint32_t counters_off_run  = 0; // ... in a row, up to this one
};

// KYTY_FLIP_STATS=verify ends the process when DebugCounters has been off for this many rows in a
// row: the fault and the draw-counter checks compare with DebugCounters and would pass vacuously.
constexpr uint32_t COUNTERS_OFF_LIMIT = 1024;

// On cache lines of its own (Detail::CacheLine): the CP writes it while collecting.
struct alignas(Detail::CacheLine) State {
	Mode       mode       = Mode::Off;
	bool       collecting = false;
	bool       partial    = false; // the next row does not start at a flip
	bool       testing    = false;
	bool       test_verify = false; // tests: the verify mode's per-draw check without its exit
	bool       chain      = true; // KYTY_FLIP_STATS_CHAIN
	// False with KYTY_BDA_STATS=1, which exchanges g_page_protect_calls to 0 once a second: the
	// verify mode then has no protection reference.
	bool protect_ref_allowed = true;
	std::FILE* file       = nullptr;
	std::FILE* chain_file = nullptr;
	std::string path;
	uint64_t    rows            = 0;
	uint64_t    chain_snapshots = 0;
	bool        last_trace_open = false;
	double      qpc_ns          = 100.0;
	std::vector<std::string> names;
	std::vector<Unit>        units;
	std::vector<uint64_t>    current, previous, values;
	RowSnapshot              snapshot;
	VerifyState              verify;
	// Buffer sync.
	std::vector<std::pair<uint64_t, uint64_t>> bda_ranges;
	uint64_t bda_start = 0, bda_page = 4096, bda_region = 4096;
	// Life counters (perf.csv): totals at the previous row.
	uint64_t life_faults = 0, life_protect = 0, life_run_ticks = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	std::atomic<HANDLE> record_thread {nullptr};
#endif
};

State      g_state;
ChainState g_chain;

static_assert(AbCarrierBit == AbSwitch::DEFER_GUEST_COPIES);

[[nodiscard]] uint64_t UnixMs() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::system_clock::now().time_since_epoch())
	                                 .count());
}

[[nodiscard]] uint64_t ClassTotal(ClassField field) noexcept {
	return Detail::g_cp_owned.by_class[field] +
	       Detail::g_shared.by_class[ClassGuest][field].load(std::memory_order_relaxed) +
	       Detail::g_shared.by_class[ClassRecord][field].load(std::memory_order_relaxed);
}

[[nodiscard]] uint64_t FaultTotal() noexcept {
	return ClassTotal(FaultRead) + ClassTotal(FaultWrite);
}

[[nodiscard]] uint64_t ProtectTotal() noexcept {
	return ClassTotal(TightenCalls) + ClassTotal(LoosenCalls);
}

[[nodiscard]] uint64_t ClassValue(uint32_t thread_class, ClassField field) noexcept {
	return thread_class == ClassCp
	           ? Detail::g_cp_owned.by_class[field]
	           : Detail::g_shared.by_class[thread_class][field].load(std::memory_order_relaxed);
}

void SetTightenEdges() noexcept {
	const double ns_per_tick = Tsc::NsPerTick();
	for (uint32_t i = 0; i < TightenEdges; i++) {
		Detail::g_gate.tighten_edges[i] =
		    ns_per_tick > 0.0 ? static_cast<uint64_t>(1000.0 * (1u << i) / ns_per_tick) : 0;
	}
}

// Appends every column of a row in file order: the names once, the cumulative values each time.
class RowBuilder {
public:
	explicit RowBuilder(State& state): m_state(state), m_names(state.names.empty()) {
		state.current.clear();
	}
	void Put(std::string_view name, uint64_t value, Unit unit) {
		if (m_names) {
			m_state.names.emplace_back(name);
			m_state.units.push_back(unit);
		}
		m_state.current.push_back(value);
	}
	void Put(const std::string& prefix, std::string_view name, uint64_t value, Unit unit) {
		if (m_names) {
			m_state.names.push_back(prefix + std::string(name));
			m_state.units.push_back(unit);
		}
		m_state.current.push_back(value);
	}

private:
	State& m_state;
	bool   m_names;
};

struct NamedCounter {
	std::string_view name;
	Counter          counter;
};
// Existing DebugCounters, differenced per flip (0 while the counters are off: column dc).
constexpr NamedCounter COUNTERS[] = {
    {"draws", Counter::Draws},
    {"indirect_draws", Counter::IndirectDraws},
    {"dispatches", Counter::Dispatches},
    {"submits", Counter::QueueSubmits},
    {"gpu_waits", Counter::GpuWaits},
    {"gpu_wait_ns", Counter::GpuWaitNs},
    {"cp_gpu_waits", Counter::GpuThreadWaits},
    {"cp_gpu_wait_ns", Counter::GpuThreadWaitNs},
    {"flip_waits", Counter::FlipWaits},
    {"gpu_faults", Counter::GpuFaults},
    {"chain_taken", Counter::DrawChainTaken},
    {"chain_dyn_kept", Counter::DrawChainDynKept},
    {"chain_pipe_kept", Counter::DrawChainPipeKept},
    {"tm_structure_miss", Counter::TargetMemoStructureMiss},
    {"tm_target_miss", Counter::TargetMemoTargetMiss},
    {"tm_state_miss", Counter::TargetMemoStateMiss},
    {"tm_invalid_miss", Counter::TargetMemoInvalidMiss},
    {"tm_serial_miss", Counter::TargetMemoSerialMiss},
    {"tm_rendering_miss", Counter::TargetMemoRenderingMiss},
    {"tm_mask_miss", Counter::TargetMemoMaskMiss},
    {"srt_memo_calls", Counter::SrtMemoCalls},
    {"srt_memo_hits", Counter::SrtMemoHits},
    {"srt_prewalk_hits", Counter::SrtPrewalkHits},
    {"srt_prewalk_no_record", Counter::SrtPrewalkNoRecord},
    {"srt_prewalk_epoch_miss", Counter::SrtPrewalkEpochMiss},
    {"srt_prewalk_userdata_miss", Counter::SrtPrewalkUserDataMiss},
    {"srt_prewalk_watched_miss", Counter::SrtPrewalkWatchedMiss},
    {"srt_prewalk_value_miss", Counter::SrtPrewalkValueMiss},
    {"srt_prewalk_not_recorded", Counter::SrtPrewalkNotRecorded},
    {"walker_guarded", Counter::SrtWalkerFaults},
    {"walker_backing", Counter::SrtReadsFromBacking},
    {"walker_unknown", Counter::SrtOptionalUnknown},
    {"dirty_unchanged", Counter::DirtyReadsUnchanged},
    {"dirty_changed", Counter::DirtyReadsChanged},
    {"cp_reads_backing", Counter::CpReadsFromBacking},
    {"shreg_reads_dirty", Counter::ShRegTableReadsDirty},
    {"rec_packets", Counter::RecordStreamPackets},
    {"rec_bytes", Counter::RecordStreamBytes},
    {"rec_drains", Counter::RecordStreamDrains},
    {"rec_sleeps", Counter::RecordStreamSleeps},
    {"upload_bytes", Counter::BufferUploadBytes},
    {"tex_upload_bytes", Counter::TextureUploadBytes},
    {"eager_flushes", Counter::EagerFlushes},
};

struct NamedClassField {
	std::string_view name;
	ClassField       field;
	Unit             unit;
};
constexpr NamedClassField CLASS_FIELDS[] = {
    {"fault_r", FaultRead, Unit::Delta},
    {"fault_r_ns", FaultReadTicks, Unit::TscNs},
    {"fault_w", FaultWrite, Unit::Delta},
    {"fault_w_ns", FaultWriteTicks, Unit::TscNs},
    {"prot_tight", TightenCalls, Unit::Delta},
    {"prot_tight_pages", TightenPages, Unit::Delta},
    {"prot_tight_ns", TightenTicks, Unit::TscNs},
    {"prot_loose", LoosenCalls, Unit::Delta},
    {"prot_loose_pages", LoosenPages, Unit::Delta},
    {"prot_loose_ns", LoosenTicks, Unit::TscNs},
    {"walker_dirty", WalkerDirty, Unit::Delta},
    {"walker_dirty_ns", WalkerDirtyTicks, Unit::TscNs},
};
struct NamedClass {
	std::string_view prefix;
	uint32_t         thread_class;
};
constexpr NamedClass CLASSES[] = {{"cp_", ClassCp}, {"rec_", ClassRecord}, {"guest_", ClassGuest}};

struct NamedCpField {
	std::string_view name;
	CpField          field;
	Unit             unit;
};
constexpr NamedCpField CP_FIELDS[] = {
    {"cp_tight_lt1us", TightenHist0, Unit::Delta},
    {"cp_tight_1_2us", TightenHist1, Unit::Delta},
    {"cp_tight_2_4us", TightenHist2, Unit::Delta},
    {"cp_tight_4_8us", TightenHist3, Unit::Delta},
    {"cp_tight_8_16us", TightenHist4, Unit::Delta},
    {"cp_tight_ge16us", TightenHist5, Unit::Delta},
    {"bda_calls", BdaCalls, Unit::Delta},
    {"bda_nonempty", BdaNonEmpty, Unit::Delta},
    {"bda_walk_ns", BdaWalkTicks, Unit::TscNs},
    {"bda_copy_ns", BdaCopyTicks, Unit::TscNs},
    {"bda_queued_ranges", BdaQueuedRanges, Unit::Delta},
    {"bda_queued_pages", BdaQueuedPages, Unit::Delta},
    {"bda_ranges", BdaRanges, Unit::Delta},
    {"bda_pages", BdaPages, Unit::Delta},
    {"bda_bytes", BdaBytes, Unit::Delta},
    {"bda_copies", BdaCopies, Unit::Delta},
    {"bda_prot_calls", BdaProtectCalls, Unit::Delta},
    {"bda_prot_pages", BdaProtectPages, Unit::Delta},
    {"bda_prot_ns", BdaProtectTicks, Unit::TscNs},
    {"bda_regions", BdaRegions, Unit::Delta},
    {"bda_merged_runs", BdaMergedRuns, Unit::Delta},
    {"cb_draws", CbDraws, Unit::Delta},
    {"cb_none", CbNone, Unit::Delta},
    {"cb_setctx", CbSetCtx, Unit::Delta},
    {"cb_ctx_ind", CbCtxIndirect, Unit::Delta},
    {"cb_uconfig", CbUconfig, Unit::Delta},
    {"cb_uc_ind", CbUcIndirect, Unit::Delta},
    {"cb_uc_tag", CbUcTag, Unit::Delta},
    {"cb_nop", CbNop, Unit::Delta},
    {"cb_draw_op", CbDrawOp, Unit::Delta},
    {"cb_dispatch", CbDispatch, Unit::Delta},
    {"cb_async", CbAsync, Unit::Delta},
    {"cb_reset", CbReset, Unit::Delta},
    {"cb_other", CbOther, Unit::Delta},
    {"gap_regs", GapRegs, Unit::Delta},
    {"gap_tgt_same", GapTgtSame, Unit::Delta},
    {"gap_dyn_same", GapDynSame, Unit::Delta},
    {"gap_pipe_same", GapPipeSame, Unit::Delta},
    {"gap_all_same", GapAllSame, Unit::Delta},
    {"cx_writes", CxWrites, Unit::Delta},
    {"cx_changed", CxChanged, Unit::Delta},
    {"uc_writes", UcWrites, Unit::Delta},
    {"uc_changed", UcChanged, Unit::Delta},
    {"tm_serial_rest_ok", TmSerialRestOk, Unit::Delta},
    {"tm_serial_rest_tgt_same", TmSerialRestTgtSame, Unit::Delta},
    {"mat_calls", MatCalls, Unit::Delta},
    {"mat_no_memo", MatNoMemo, Unit::Delta},
    {"mat_cooldown", MatCooldown, Unit::Delta},
    {"mat_ineligible", MatIneligible, Unit::Delta},
    {"mat_miss_no_key", MatMissNoKey, Unit::Delta},
    {"mat_miss_key", MatMissKey, Unit::Delta},
    {"mat_miss_w0", MatMissW0, Unit::Delta},
    {"mat_miss_w01", MatMissW01, Unit::Delta},
    {"emit_pd_packets", EmitPdPackets, Unit::Delta},
    {"emit_pd_repeat", EmitPdRepeat, Unit::Delta},
    {"emit_pd_writes", EmitPdWrites, Unit::Delta},
    {"emit_pd_repeat_writes", EmitPdRepeatWrites, Unit::Delta},
    {"emit_pc_packets", EmitPcPackets, Unit::Delta},
    {"emit_pc_repeat", EmitPcRepeat, Unit::Delta},
    {"emit_pc_bytes", EmitPcBytes, Unit::Delta},
};

struct ThreadTimes {
	uint64_t cycles = 0, kernel = 0, user = 0;
};

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
[[nodiscard]] ThreadTimes ReadThreadTimes(HANDLE thread) noexcept {
	ThreadTimes times;
	ULONG64     cycles = 0;
	if (QueryThreadCycleTime(thread, &cycles) != 0) {
		times.cycles = cycles;
	}
	FILETIME creation {}, exit {}, kernel {}, user {};
	if (GetThreadTimes(thread, &creation, &exit, &kernel, &user) != 0) {
		times.kernel = (uint64_t {kernel.dwHighDateTime} << 32u) | kernel.dwLowDateTime;
		times.user   = (uint64_t {user.dwHighDateTime} << 32u) | user.dwLowDateTime;
	}
	return times;
}
#endif

// The cumulative state as one row; `bracket` is the clock reading of this flip.
void Collect(State& state, const FlipContext& context, const Tsc::Bracket& bracket) {
	RowBuilder row(state);
	row.Put("row", state.rows, Unit::Absolute);
	row.Put("unix_ms", UnixMs(), Unit::Absolute);
	row.Put("kind", context.kind, Unit::Absolute);
	row.Put("partial", state.partial ? 1 : 0, Unit::Absolute);
	row.Put("trace_open", context.trace_open ? 1 : 0, Unit::Absolute);
	row.Put("dc", DebugCounters::Enabled() ? 1 : 0, Unit::Absolute);
	ThreadTimes cp, record;
	uint64_t    cpu = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	cpu = GetCurrentProcessorNumber();
	cp  = ReadThreadTimes(GetCurrentThread());
	if (const HANDLE thread = state.record_thread.load(std::memory_order_acquire);
	    thread != nullptr) {
		ULONG64 cycles = 0;
		if (QueryThreadCycleTime(thread, &cycles) != 0) {
			record.cycles = cycles;
		}
	}
#endif
	row.Put("cpu", cpu, Unit::Absolute);
	row.Put("wall_ns", static_cast<uint64_t>(bracket.qpc), Unit::QpcNs);
	row.Put("tsc_wall_ns", bracket.before, Unit::TscNs);
	row.Put("cp_cycles", cp.cycles, Unit::Delta);
	row.Put("cp_kernel_ns", cp.kernel, Unit::Filetime);
	row.Put("cp_user_ns", cp.user, Unit::Filetime);
	row.Put("cp_idle_ns", Detail::g_cp_owned.field[IdleTicks], Unit::TscNs);
	row.Put("packets", Detail::g_cp_owned.field[Packets], Unit::Delta);
	for (const auto& counter: COUNTERS) {
		row.Put(counter.name, DebugCounters::Get(counter.counter), Unit::Delta);
	}
	for (const auto& thread_class: CLASSES) {
		const std::string prefix(thread_class.prefix);
		for (const auto& field: CLASS_FIELDS) {
			row.Put(prefix, field.name, ClassValue(thread_class.thread_class, field.field),
			        field.unit);
		}
	}
	for (const auto& field: CP_FIELDS) {
		row.Put(field.name, Detail::g_cp_owned.field[field.field], field.unit);
	}
	row.Put("rec_run_ns", Detail::g_shared.record_run_ticks.load(std::memory_order_relaxed),
	        Unit::TscNs);
	row.Put("rec_runs", Detail::g_shared.record_runs.load(std::memory_order_relaxed), Unit::Delta);
	row.Put("rec_cycles", record.cycles, Unit::Delta);
	// Appended after the review of 2026-12-24 (new columns go to the end of the row).
	row.Put("vf_draws", Detail::g_cp_owned.field[VfDraws], Unit::Delta);
	row.Put("walker_unread", Detail::g_shared.walker_unread.load(std::memory_order_relaxed),
	        Unit::Delta);
}

// current - previous in row units; previous becomes current.
void Difference(State& state) {
	const auto   count       = state.current.size();
	const double ns_per_tick = Tsc::NsPerTick();
	state.values.resize(count);
	if (state.previous.size() != count) {
		state.previous = state.current;
	}
	for (size_t i = 0; i < count; i++) {
		const uint64_t now   = state.current[i];
		const uint64_t delta = now - state.previous[i];
		switch (state.units[i]) {
			case Unit::Absolute: state.values[i] = now; break;
			case Unit::Delta: state.values[i] = delta; break;
			case Unit::TscNs:
				state.values[i] =
				    static_cast<uint64_t>(static_cast<double>(delta) * ns_per_tick + 0.5);
				break;
			case Unit::QpcNs:
				state.values[i] =
				    static_cast<uint64_t>(static_cast<double>(delta) * state.qpc_ns + 0.5);
				break;
			case Unit::Filetime: state.values[i] = delta * 100u; break;
		}
	}
	state.previous.swap(state.current);
}

void WriteLine(State& state) {
	if (state.file == nullptr) {
		return;
	}
	char buffer[8192];
	if (state.rows == 0) {
		std::string header;
		for (const auto& name: state.names) {
			header += name;
			header += ',';
		}
		header.back() = '\n';
		std::fwrite(header.data(), 1, header.size(), state.file);
	}
	char*       out = buffer;
	char* const end = buffer + sizeof(buffer) - 24;
	for (const uint64_t value: state.values) {
		if (out >= end) {
			break;
		}
		out    = std::to_chars(out, out + 21, value).ptr;
		*out++ = ',';
	}
	out[-1] = '\n';
	std::fwrite(buffer, 1, static_cast<size_t>(out - buffer), state.file);
	// A killed process (the harness ends the emulator that way) loses at most 7 rows; the
	// header and the first rows go out at once, so the start of a run shows the file alive.
	if (state.rows < 8 || (state.rows & 7u) == 7u) {
		std::fflush(state.file);
	}
}

[[nodiscard]] std::string ChainSnapshotText(const State& state, const char* reason) {
	std::string text;
	char        line[160];
	const auto  append = [&](int length) { text.append(line, static_cast<size_t>(length)); };
	append(std::snprintf(line, sizeof(line), "snapshot %llu row=%llu unix_ms=%llu reason=%s\n",
	                     static_cast<unsigned long long>(state.chain_snapshots),
	                     static_cast<unsigned long long>(state.rows),
	                     static_cast<unsigned long long>(UnixMs()), reason));
	for (const auto& field: CP_FIELDS) {
		if (field.field >= CbDraws && field.field <= UcChanged) {
			append(std::snprintf(line, sizeof(line), "total %.*s %llu\n",
			                     static_cast<int>(field.name.size()), field.name.data(),
			                     static_cast<unsigned long long>(Detail::g_cp_owned.field[field.field])));
		}
	}
	for (uint32_t code = 0; code < CodeCount; code++) {
		if (g_chain.first_hist[code] != 0 || g_chain.packet_hist[code] != 0) {
			append(std::snprintf(line, sizeof(line), "code %x first=%llu packets=%llu\n", code,
			                     static_cast<unsigned long long>(g_chain.first_hist[code]),
			                     static_cast<unsigned long long>(g_chain.packet_hist[code])));
		}
	}
	for (uint32_t index = 0; index < CxRegisters + UcRegisters; index++) {
		if (g_chain.writes[index] != 0) {
			const bool cx = index < CxRegisters;
			append(std::snprintf(line, sizeof(line), "%s %x class=%u writes=%llu changed=%llu\n",
			                     cx ? "cx" : "uc", cx ? index : index - CxRegisters,
			                     static_cast<unsigned>(g_chain.reg_class[index]),
			                     static_cast<unsigned long long>(g_chain.writes[index]),
			                     static_cast<unsigned long long>(g_chain.changes[index])));
		}
	}
	text += "end\n";
	return text;
}

void WriteChainSnapshot(State& state, const char* reason) {
	if (state.chain_file == nullptr) {
		return;
	}
	const auto text = ChainSnapshotText(state, reason);
	std::fwrite(text.data(), 1, text.size(), state.chain_file);
	std::fflush(state.chain_file);
	state.chain_snapshots++;
}

// Cross-checks of the verify mode that need more than one row, and the account of what they
// covered.
[[nodiscard]] bool VerifyCumulative(State& state, const FlipContext& context,
                                    const Tsc::Bracket& bracket, std::string* why) {
	auto& verify = state.verify;
	// Other threads may be between the two counters of one event.
	constexpr int64_t IN_FLIGHT = 64;
	// Every total of the hooks is read between two readings of the other side, in the order in
	// which the two counters of one event are incremented, so each comparison below holds however
	// long this thread is descheduled between the readings (other threads make about 78k
	// protection calls a second in the fight):
	//   protection: g_page_protect_calls, then the system call, then the hook (pageManager.cpp):
	//               reference, hook totals, reference;
	//   faults:     the hook (HandleGpuFault), then GpuFaults or walker_unread (its caller):
	//               hook totals, GpuFaults, hook totals.
	const bool have_protect_ref = context.protect_calls != nullptr && state.protect_ref_allowed;
	const uint64_t unread_before      = Detail::g_shared.walker_unread.load(std::memory_order_relaxed);
	const uint64_t protect_ref_before = have_protect_ref ? context.protect_calls() : 0;
	const uint64_t faults_before      = FaultTotal();
	const uint64_t faults_ref         = DebugCounters::Get(Counter::GpuFaults);
	const uint64_t protect            = ProtectTotal();
	const uint64_t faults_after       = FaultTotal();
	const uint64_t unread_after       = Detail::g_shared.walker_unread.load(std::memory_order_relaxed);
	const uint64_t protect_ref_after  = have_protect_ref ? context.protect_calls() : 0;
	const bool     counters_on        = DebugCounters::Enabled();
	char           text[320];
	const auto     fail = [&] {
		*why = text;
		return false;
	};
	const auto difference = [](uint64_t now, uint64_t base) {
		return static_cast<int64_t>(now - base);
	};
	const bool first = !verify.have_base;
	if (first) {
		verify.have_base               = true;
		verify.base_protect            = protect;
		verify.base_protect_ref_before = protect_ref_before;
		verify.base_protect_ref_after  = protect_ref_after;
		verify.last_protect_ref        = protect_ref_after;
		verify.protect_ref_valid       = have_protect_ref;
		verify.last_bracket            = bracket;
		verify.have_bracket            = true;
	}
	verify.rows++;
	// Exact, per draw packet (ChainPacket): a breaker in the gap <=> the serial moved in the gap.
	if (g_chain.serial_mismatches != 0) {
		char breaker[32] = "none";
		if (g_chain.mismatch_first != 0) {
			std::snprintf(breaker, sizeof(breaker), "code %x", g_chain.mismatch_first - 1);
		}
		std::snprintf(text, sizeof(text),
		              "%llu draw packets whose gap the classifier and g_target_state_serial see "
		              "differently (first: after %llu classified draws, first breaker %s, serial "
		              "moved by %llu)",
		              static_cast<unsigned long long>(g_chain.serial_mismatches),
		              static_cast<unsigned long long>(g_chain.mismatch_draw), breaker,
		              static_cast<unsigned long long>(g_chain.mismatch_moved));
		return fail();
	}
	// GpuFaults counts only while DebugCounters is on (the perf.csv thread turns it on a little
	// after the CP starts): the baselines are taken at the first row that sees it on. A run that
	// never has it on would pass the fault check and the draw-counter checks without making them.
	if (!counters_on) {
		verify.fault_base = false;
		verify.rows_counters_off++;
		if (++verify.counters_off_run >= COUNTERS_OFF_LIMIT) {
			std::snprintf(text, sizeof(text),
			              "DebugCounters has been off for %u rows in a row: the fault and the "
			              "draw-counter cross-checks cannot run (KYTY_PERF_CSV turns it on)",
			              verify.counters_off_run);
			return fail();
		}
	} else {
		verify.counters_off_run = 0;
		if (state.snapshot.Get("packets") != 0) {
			verify.rows_draws++; // CheckRow compared the draw counters with the classifier
		}
		if (!verify.fault_base) {
			verify.fault_base         = true;
			verify.base_faults_before = faults_before;
			verify.base_faults_after  = faults_after;
			verify.base_faults_ref    = faults_ref;
			verify.base_unread        = unread_before;
		} else {
			// With H the hook total, R GpuFaults and U walker_unread at one instant:
			// H = R + U + (events between their two counters), so over the interval since the
			// baseline  dR - IN_FLIGHT <= dH <= dR + dU + IN_FLIGHT.
			const int64_t mine_low  = difference(faults_before, verify.base_faults_after);
			const int64_t mine_high = difference(faults_after, verify.base_faults_before);
			const int64_t ref       = difference(faults_ref, verify.base_faults_ref);
			const int64_t unread    = difference(unread_after, verify.base_unread);
			if (mine_high + IN_FLIGHT < ref || mine_low > ref + unread + IN_FLIGHT) {
				std::snprintf(text, sizeof(text),
				              "faults handled %lld..%lld, DebugCounters GpuFaults %lld (unread "
				              "walker loads %lld)",
				              static_cast<long long>(mine_low), static_cast<long long>(mine_high),
				              static_cast<long long>(ref), static_cast<long long>(unread));
				return fail();
			}
			verify.rows_faults++;
		}
	}
	// KYTY_BDA_STATS exchanges the reference to 0 once a second: no reference from then on
	// (InitializeCpThread already drops it when the variable is set).
	if (have_protect_ref && protect_ref_before < verify.last_protect_ref) {
		verify.protect_ref_valid = false;
	}
	verify.last_protect_ref = protect_ref_after;
	if (have_protect_ref && verify.protect_ref_valid && !first) {
		// With G the page manager's count and H the hook total at one instant:
		// G = H + (calls between the two counters) + constant, so with the reference read
		// before and after the hook totals, here and at the baseline:
		// dG(before, base after) - IN_FLIGHT <= dH <= dG(after, base before) + IN_FLIGHT.
		const int64_t mine     = difference(protect, verify.base_protect);
		const int64_t ref_low  = difference(protect_ref_before, verify.base_protect_ref_after);
		const int64_t ref_high = difference(protect_ref_after, verify.base_protect_ref_before);
		if (mine + IN_FLIGHT < ref_low || mine > ref_high + IN_FLIGHT) {
			std::snprintf(text, sizeof(text),
			              "protection calls counted %lld, g_page_protect_calls %lld..%lld",
			              static_cast<long long>(mine), static_cast<long long>(ref_low),
			              static_cast<long long>(ref_high));
			return fail();
		}
		verify.rows_protect++;
	}
	double error = 0.0;
	if (!Tsc::BracketHolds(verify.last_bracket, bracket, Tsc::QpcPerTick(), 2.0, 100.0, &error)) {
		std::snprintf(text, sizeof(text),
		              "TSC and QueryPerformanceCounter disagree over one flip by %.1f QPC ticks "
		              "(QPC %lld, TSC %llu..%llu)",
		              error, static_cast<long long>(bracket.qpc - verify.last_bracket.qpc),
		              static_cast<unsigned long long>(bracket.before - verify.last_bracket.after),
		              static_cast<unsigned long long>(bracket.after - verify.last_bracket.before));
		return fail();
	}
	verify.last_bracket = bracket;
	// The life line: what was verified, next to the life counters of the same events (the row's
	// fault, protection and cb_draws columns; perf.csv fs_faults and fs_protect_calls).
	if ((state.rows & 1023u) == 1023u || state.rows == 63) {
		const bool faults = verify.fault_base;
		std::printf(
		    "flip-stats verify: %llu rows, 0 differences (faults %lld vs GpuFaults %lld over %llu "
		    "rows; protection calls %lld vs %lld over %llu rows; draw packets checked against the "
		    "serial %llu of %llu classified; rows with the draw counters compared %llu; rows with "
		    "DebugCounters off %llu)\n",
		    static_cast<unsigned long long>(state.rows + 1),
		    static_cast<long long>(faults ? difference(faults_after, verify.base_faults_before) : 0),
		    static_cast<long long>(faults ? difference(faults_ref, verify.base_faults_ref) : 0),
		    static_cast<unsigned long long>(verify.rows_faults),
		    static_cast<long long>(difference(protect, verify.base_protect)),
		    static_cast<long long>(have_protect_ref && verify.protect_ref_valid
		                               ? difference(protect_ref_after, verify.base_protect_ref_before)
		                               : 0),
		    static_cast<unsigned long long>(verify.rows_protect),
		    static_cast<unsigned long long>(Detail::g_cp_owned.field[VfDraws]),
		    static_cast<unsigned long long>(Detail::g_cp_owned.field[CbDraws]),
		    static_cast<unsigned long long>(verify.rows_draws),
		    static_cast<unsigned long long>(verify.rows_counters_off));
		std::fflush(stdout);
	}
	return true;
}

// Everything the verify mode checks on the row in state.values.
[[nodiscard]] bool VerifyRow(State& state, const FlipContext& context, const Tsc::Bracket& bracket,
                             std::string* why) {
	state.snapshot.values = state.values;
	if (state.snapshot.names.empty()) {
		state.snapshot.names = state.names;
	}
	return CheckRow(state.snapshot, why) && VerifyCumulative(state, context, bracket, why);
}

void BeginCollecting(State& state, bool partial) {
	state.partial = partial;
	state.previous.clear();
	state.verify     = {};
	g_chain.first     = 0;
	g_chain.regs_only = true;
	g_chain.changed   = 0;
	g_chain.epoch++;
	g_chain.verify            = state.mode == Mode::Verify || state.test_verify;
	g_chain.have_draw_serial  = false;
	g_chain.serial_mismatches = 0;
	Detail::g_cp_owned.in_bda = false;
	Detail::g_cp_owned.last_gap  = 0;
	Detail::g_gate.collect_epoch++;
	// The baseline every delta of the first row is taken against.
	Collect(state, {}, Tsc::TakeBracket());
	state.previous.swap(state.current);
	state.life_faults    = FaultTotal();
	state.life_protect   = ProtectTotal();
	state.life_run_ticks = Detail::g_shared.record_run_ticks.load(std::memory_order_relaxed);
	state.collecting = true;
	Detail::g_gate.collect.store(1, std::memory_order_relaxed);
	Detail::g_gate.collect_chain.store(state.chain ? 1 : 0, std::memory_order_relaxed);
}

void EndCollecting(State& state) {
	Detail::g_gate.collect.store(0, std::memory_order_relaxed);
	Detail::g_gate.collect_chain.store(0, std::memory_order_relaxed);
	state.collecting = false;
	if (state.file != nullptr) {
		std::fflush(state.file);
	}
	WriteChainSnapshot(state, "off");
}

// One row: collect, difference, check, write.
void Row(State& state, const FlipContext& context) {
	const auto bracket = Tsc::TakeBracket();
	Collect(state, context, bracket);
	Difference(state);
	if (state.mode == Mode::Verify) {
		std::string why;
		if (!VerifyRow(state, context, bracket, &why)) {
			if (state.file != nullptr) {
				std::fflush(state.file);
			}
			EXIT("flip-stats verify: row %" PRIu64 ": %s\n", state.rows, why.c_str());
		}
	}
	WriteLine(state);
	if (context.trace_open != state.last_trace_open) {
		WriteChainSnapshot(state, context.trace_open ? "trace_open" : "trace_close");
		state.last_trace_open = context.trace_open;
	} else if ((state.rows & 511u) == 511u) {
		WriteChainSnapshot(state, "periodic");
	}
	// Life counters for perf.csv.
	const uint64_t faults    = FaultTotal();
	const uint64_t protect   = ProtectTotal();
	const uint64_t run_ticks = Detail::g_shared.record_run_ticks.load(std::memory_order_relaxed);
	DebugCounters::Add(Counter::FlipStatsRows);
	DebugCounters::Add(Counter::FlipStatsFaults, faults - state.life_faults);
	DebugCounters::Add(Counter::FlipStatsProtectCalls, protect - state.life_protect);
	DebugCounters::Add(Counter::RecordRunNs, Tsc::ToNs(run_ticks - state.life_run_ticks));
	state.life_faults    = faults;
	state.life_protect   = protect;
	state.life_run_ticks = run_ticks;
	state.rows++;
	state.partial = false;
	if ((state.rows & 1023u) == 0) {
		Tsc::Calibrate(); // a longer base
		SetTightenEdges();
	}
}

} // namespace

uint64_t RowSnapshot::Get(std::string_view name) const noexcept {
	for (size_t i = 0; i < names.size() && i < values.size(); i++) {
		if (names[i] == name) {
			return values[i];
		}
	}
	return 0;
}

bool CheckRow(const RowSnapshot& row, std::string* why) {
	const auto fail = [&](const char* text) {
		if (why != nullptr) {
			*why = text;
		}
		return false;
	};
	const auto get = [&](std::string_view name) { return row.Get(name); };
	const auto draws = get("cb_draws");
	const auto broken = get("cb_setctx") + get("cb_ctx_ind") + get("cb_uconfig") +
	                    get("cb_uc_ind") + get("cb_uc_tag") + get("cb_nop") + get("cb_draw_op") +
	                    get("cb_dispatch") + get("cb_async") + get("cb_reset") + get("cb_other");
	if (get("cb_none") + broken != draws) {
		return fail("chain-break buckets do not sum to cb_draws");
	}
	if (get("gap_regs") > broken) {
		return fail("gap_regs exceeds the draws with a breaker");
	}
	if (get("gap_tgt_same") > get("gap_regs") || get("gap_dyn_same") > get("gap_regs") ||
	    get("gap_pipe_same") > get("gap_regs")) {
		return fail("a gap_*_same column exceeds gap_regs");
	}
	if (get("gap_all_same") > get("gap_tgt_same") || get("gap_all_same") > get("gap_dyn_same") ||
	    get("gap_all_same") > get("gap_pipe_same")) {
		return fail("gap_all_same exceeds a class column");
	}
	if (get("cx_changed") > get("cx_writes") || get("uc_changed") > get("uc_writes")) {
		return fail("more changed register writes than writes");
	}
	// Against the existing DebugCounters of the draw path (independent of the classifier; they
	// are flushed at the flip and count only while enabled, so they can only be the smaller
	// side). `packets` is 0 while the classifier is off.
	if (get("packets") != 0) {
		// A draw that took the previous draw's targets saw no serial bump since: the classifier
		// must have found no breaker before its packet. The exception is an indirect multi-draw
		// packet whose records the command processor draws one by one
		// (CommandProcessor::DrawIndirectMulti): its second and later draws can take the chain
		// inside the one packet, and IndirectDraws counts all its records.
		if (get("chain_taken") > get("cb_none") + get("indirect_draws")) {
			return fail("more draws took the chain (DrawChainTaken) than the classifier saw "
			            "without a breaker (cb_none) plus indirect draws");
		}
		// Every executed draw comes from a draw packet the classifier saw.
		if (get("draws") > draws + get("indirect_draws")) {
			return fail("more draws executed (Draws) than draw packets classified (cb_draws)");
		}
	}
	if (get("vf_draws") > draws) {
		return fail("more draw packets checked against the serial than classified");
	}
	if (get("tm_serial_rest_tgt_same") > get("tm_serial_rest_ok")) {
		return fail("tm_serial_rest_tgt_same exceeds tm_serial_rest_ok");
	}
	if (get("mat_miss_w0") > get("mat_miss_w01") || get("mat_miss_w01") > get("mat_miss_key") ||
	    get("mat_no_memo") > get("mat_calls")) {
		return fail("materialization counters are inconsistent");
	}
	if (get("emit_pd_repeat") > get("emit_pd_packets") ||
	    get("emit_pd_repeat_writes") > get("emit_pd_writes") ||
	    get("emit_pc_repeat") > get("emit_pc_packets")) {
		return fail("more repeated push packets than push packets");
	}
	const auto histogram = get("cp_tight_lt1us") + get("cp_tight_1_2us") + get("cp_tight_2_4us") +
	                       get("cp_tight_4_8us") + get("cp_tight_8_16us") + get("cp_tight_ge16us");
	if (histogram != get("cp_prot_tight")) {
		return fail("the CP tightening histogram does not sum to cp_prot_tight");
	}
	if (get("bda_prot_calls") > get("cp_prot_tight") + get("cp_prot_loose")) {
		return fail("more protection calls inside SynchronizeBda than on the CP");
	}
	if (get("bda_prot_pages") > get("cp_prot_tight_pages") + get("cp_prot_loose_pages")) {
		return fail("more protected pages inside SynchronizeBda than on the CP");
	}
	if (get("bda_nonempty") > get("bda_calls") || get("bda_merged_runs") > get("bda_pages") ||
	    get("bda_regions") > get("bda_merged_runs")) {
		return fail("buffer sync counters are inconsistent");
	}
	return true;
}

Mode GetMode() noexcept {
	static const Mode mode = [] {
		const char* value = std::getenv("KYTY_FLIP_STATS");
		if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0) {
			return Mode::Off;
		}
		if (std::strcmp(value, "1") == 0) {
			return Mode::On;
		}
		if (std::strcmp(value, "verify") == 0) {
			return Mode::Verify;
		}
		if (std::strcmp(value, "ab") == 0) {
			return Mode::Ab;
		}
		std::printf("flip-stats: KYTY_FLIP_STATS=%s is not 0, 1, verify or ab: off\n", value);
		return Mode::Off;
	}();
	return mode;
}

void InitializeCpThread() {
	SetThreadClass(ClassCp);
	auto& state = g_state;
	state.mode  = GetMode();
	if (state.mode == Mode::Off) {
		return;
	}
	if (Detail::g_gate.active) {
		// Another command processor thread (a test process creates several): its thread times
		// start anew, so the next row is partial.
		if (state.collecting) {
			BeginCollecting(state, true);
		}
		return;
	}
	if (const char* chain = std::getenv("KYTY_FLIP_STATS_CHAIN");
	    chain != nullptr && std::strcmp(chain, "0") == 0) {
		state.chain = false;
	}
	Tsc::Calibrate();
	SetTightenEdges();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	LARGE_INTEGER frequency {};
	QueryPerformanceFrequency(&frequency);
	state.qpc_ns = 1e9 / static_cast<double>(frequency.QuadPart);
#else
	state.qpc_ns = 1.0;
#endif
	const char* out = std::getenv("KYTY_FLIP_STATS_OUT");
	if (out != nullptr && *out != '\0') {
		state.path = out;
	} else if (const char* csv = std::getenv("KYTY_PERF_CSV"); csv != nullptr && *csv != '\0') {
		state.path = std::string(csv) + ".flips.csv";
	} else {
		state.path = "kyty-flip-stats.csv";
	}
	state.file = std::fopen(state.path.c_str(), "wb");
	if (state.file == nullptr) {
		std::printf("flip-stats: cannot write %s: off\n", state.path.c_str());
		return;
	}
	std::setvbuf(state.file, nullptr, _IOFBF, 1u << 16u);
	state.chain_file = std::fopen((state.path + ".chain.txt").c_str(), "wb");
	Detail::g_gate.active = true;
	const char* mode = state.mode == Mode::Verify ? "verify" : state.mode == Mode::Ab ? "ab" : "1";
	std::printf("flip-stats: mode %s, rows %s, chain classifier %s, TSC %.3f MHz%s\n", mode,
	            state.path.c_str(), state.chain ? "on" : "off",
	            Tsc::NsPerTick() > 0.0 ? 1000.0 / Tsc::NsPerTick() : 0.0,
	            state.mode == Mode::Ab ? ", on while AbSwitch bit 40 is set" : "");
	if (state.mode == Mode::Verify) {
		if (const char* bda = std::getenv("KYTY_BDA_STATS");
		    bda != nullptr && std::strcmp(bda, "1") == 0) {
			state.protect_ref_allowed = false;
		}
		std::printf("flip-stats verify: per-draw serial check %s; protection-call check %s; the "
		            "fault and the draw-counter checks need DebugCounters (%s now; %u rows in a "
		            "row without it end the run)\n",
		            state.chain ? "on" : "off (KYTY_FLIP_STATS_CHAIN=0)",
		            state.protect_ref_allowed
		                ? "on"
		                : "off (KYTY_BDA_STATS=1 resets g_page_protect_calls)",
		            DebugCounters::Enabled() ? "on" : "off", COUNTERS_OFF_LIMIT);
	}
	std::fflush(stdout);
	if (state.mode != Mode::Ab) {
		BeginCollecting(state, true);
	}
}

void RegisterRecordThread() {
	SetThreadClass(ClassRecord);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (GetMode() == Mode::Off) {
		return;
	}
	HANDLE duplicate = nullptr;
	if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &duplicate,
	                    0, FALSE, DUPLICATE_SAME_ACCESS) != 0) {
		const HANDLE previous = g_state.record_thread.exchange(duplicate, std::memory_order_acq_rel);
		if (previous != nullptr) {
			CloseHandle(previous);
		}
	}
#endif
}

void OnFlip(const FlipContext& context) {
	auto& state = g_state;
	if (state.mode == Mode::Ab) {
		const bool want = AbSwitch::Enabled(AbCarrierBit);
		if (want != state.collecting) {
			// The row that would straddle the change is not written.
			if (want) {
				BeginCollecting(state, false);
			} else {
				EndCollecting(state);
			}
			return;
		}
		if (!want) {
			return;
		}
	}
	Row(state, context);
}

void Flush() noexcept {
	if (g_state.file != nullptr) {
		std::fflush(g_state.file);
	}
	if (g_state.chain_file != nullptr) {
		std::fflush(g_state.chain_file);
	}
}

void BdaBegin(uint64_t queued_ranges, uint64_t queued_bytes, uint64_t page_bytes,
              uint64_t region_bytes) noexcept {
	auto& state = g_state;
	state.bda_ranges.clear();
	state.bda_page   = page_bytes != 0 ? page_bytes : 4096;
	state.bda_region = region_bytes != 0 ? region_bytes : state.bda_page;
	AddCp(BdaCalls);
	if (queued_ranges != 0) {
		AddCp(BdaNonEmpty);
	}
	AddCp(BdaQueuedRanges, queued_ranges);
	AddCp(BdaQueuedPages, (queued_bytes + state.bda_page - 1) / state.bda_page);
	Detail::g_cp_owned.in_bda = true;
	state.bda_start     = Tsc::Ticks();
}

void BdaRange(uint64_t address, uint64_t bytes) noexcept {
	g_state.bda_ranges.emplace_back(address, bytes);
}

void BdaWalked(uint64_t copies, uint64_t bytes) noexcept {
	auto& state = g_state;
	AddCp(BdaWalkTicks, Tsc::Ticks() - state.bda_start);
	Detail::g_cp_owned.in_bda = false;
	AddCp(BdaRanges, state.bda_ranges.size());
	AddCp(BdaBytes, bytes);
	AddCp(BdaCopies, copies);
	uint64_t regions = 0;
	uint64_t pages   = 0;
	AddCp(BdaMergedRuns,
	      MergedRuns(state.bda_ranges, state.bda_page, state.bda_region, &regions, &pages));
	AddCp(BdaRegions, regions);
	AddCp(BdaPages, pages);
	state.bda_start = Tsc::Ticks(); // the merge above belongs to neither interval
}

void BdaCopied() noexcept {
	AddCp(BdaCopyTicks, Tsc::Ticks() - g_state.bda_start);
}

uint64_t MergedRuns(std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t page_bytes,
                    uint64_t region_bytes, uint64_t* regions, uint64_t* pages) noexcept {
	uint64_t runs = 0, region_count = 0, page_count = 0;
	if (page_bytes == 0 || region_bytes < page_bytes) {
		region_bytes = page_bytes = 4096;
	}
	std::erase_if(ranges, [](const auto& range) { return range.second == 0; });
	std::sort(ranges.begin(), ranges.end());
	const uint64_t region_pages = region_bytes / page_bytes;
	uint64_t       last_region  = UINT64_MAX;
	size_t         i            = 0;
	while (i < ranges.size()) {
		uint64_t first = ranges[i].first / page_bytes;
		uint64_t last  = (ranges[i].first + ranges[i].second - 1) / page_bytes; // inclusive
		for (i++; i < ranges.size() && ranges[i].first / page_bytes <= last + 1; i++) {
			last = std::max(last, (ranges[i].first + ranges[i].second - 1) / page_bytes);
		}
		page_count += last - first + 1;
		// One run per region the merged range reaches into.
		const uint64_t first_region = first / region_pages;
		const uint64_t end_region   = last / region_pages;
		runs += end_region - first_region + 1;
		region_count += end_region - first_region + 1;
		if (first_region == last_region) {
			region_count--; // shares its first region with the previous run
		}
		last_region = end_region;
	}
	if (regions != nullptr) {
		*regions = region_count;
	}
	if (pages != nullptr) {
		*pages = page_count;
	}
	return runs;
}

namespace {

static_assert(CbOther - CbSetCtx == static_cast<uint32_t>(Bucket::Other));

void NoteBreaker(uint32_t code, Bucket bucket) noexcept {
	if (code < CodeCount) {
		g_chain.packet_hist[code]++;
	}
	if (g_chain.first == 0) {
		g_chain.first  = code + 1;
		g_chain.bucket = bucket;
	}
}

void EndGap(uint64_t serial) noexcept {
	auto& chain = g_chain;
	if (chain.verify) [[unlikely]] {
		// The property the cb_* columns stand for, checked at every draw packet against the
		// serial the draw chain itself compares: the gap held a breaker exactly when the serial
		// moved since the previous draw packet.
		if (chain.have_draw_serial) {
			const uint64_t moved = serial - chain.draw_serial;
			if ((moved != 0) != (chain.first != 0) && chain.serial_mismatches++ == 0) {
				chain.mismatch_draw  = Detail::g_cp_owned.field[CbDraws];
				chain.mismatch_first = chain.first;
				chain.mismatch_moved = moved;
			}
			AddCp(VfDraws);
		}
		chain.draw_serial      = serial;
		chain.have_draw_serial = true;
	}
	Detail::g_cp_owned.last_gap =
	    static_cast<uint8_t>((chain.first != 0 && chain.regs_only ? 1u : 0u) |
	                         ((chain.changed & RegTargets) == 0 ? 2u : 0u));
	AddCp(CbDraws);
	if (chain.first == 0) {
		AddCp(CbNone);
	} else {
		AddCp(static_cast<CpField>(CbSetCtx + static_cast<uint32_t>(chain.bucket)));
		if (chain.first - 1 < CodeCount) {
			chain.first_hist[chain.first - 1]++;
		}
		if (chain.regs_only) {
			AddCp(GapRegs);
			if ((chain.changed & RegTargets) == 0) {
				AddCp(GapTgtSame);
			}
			if ((chain.changed & RegDynamic) == 0) {
				AddCp(GapDynSame);
			}
			if ((chain.changed & RegPipeline) == 0) {
				AddCp(GapPipeSame);
			}
			if (chain.changed == 0) {
				AddCp(GapAllSame);
			}
		}
	}
	chain.first     = 0;
	chain.regs_only = true;
	chain.changed   = 0;
}

} // namespace

void ChainPacket(PacketKind kind, uint32_t code, Bucket bucket, uint64_t serial) noexcept {
	AddCp(Packets);
	switch (kind) {
		case PacketKind::Exempt: return;
		case PacketKind::ExemptDraw: EndGap(serial); return;
		case PacketKind::Register:
		case PacketKind::Neutral: NoteBreaker(code, bucket); return;
		case PacketKind::Forget:
			NoteBreaker(code, bucket);
			g_chain.regs_only = false;
			g_chain.epoch++;
			return;
		case PacketKind::Other:
			NoteBreaker(code, bucket);
			g_chain.regs_only = false;
			return;
		case PacketKind::BreakingDraw:
			NoteBreaker(code, bucket);
			g_chain.regs_only = false;
			EndGap(serial);
			return;
	}
}

void ChainRegisterWrite(uint32_t space, uint32_t offset, uint32_t value,
                        uint8_t reg_class) noexcept {
	const uint32_t limit = space == 0 ? CxRegisters : UcRegisters;
	if (offset >= limit) {
		return;
	}
	const uint32_t index = space == 0 ? offset : CxRegisters + offset;
	auto&          chain = g_chain;
	chain.writes[index]++;
	chain.reg_class[index] = reg_class;
	AddCp(space == 0 ? CxWrites : UcWrites);
	if (chain.known[index] != chain.epoch || chain.shadow[index] != value) {
		chain.changes[index]++;
		chain.shadow[index] = value;
		chain.known[index]  = chain.epoch;
		chain.changed |= (reg_class & RegUnclassified) != 0 ? RegAll : (reg_class & RegAll);
		AddCp(space == 0 ? CxChanged : UcChanged);
	}
}

void ChainReset() noexcept {
	NoteBreaker(CodeReset, Bucket::Reset);
	g_chain.regs_only = false;
	g_chain.epoch++;
}

void TestBegin(bool verify) {
	auto& state = g_state;
	SetThreadClass(ClassCp);
	Tsc::Calibrate();
	SetTightenEdges();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	LARGE_INTEGER frequency {};
	QueryPerformanceFrequency(&frequency);
	state.qpc_ns = 1e9 / static_cast<double>(frequency.QuadPart);
#endif
	state.testing     = true;
	state.test_verify = verify;
	state.rows        = 0;
	BeginCollecting(state, true);
}

RowSnapshot TestRow(const FlipContext& context) {
	auto& state = g_state;
	Collect(state, context, Tsc::TakeBracket());
	Difference(state);
	state.rows++;
	state.partial = false;
	RowSnapshot row;
	row.names  = state.names;
	row.values = state.values;
	return row;
}

bool TestVerifyRow(const FlipContext& context, RowSnapshot* row, std::string* why) {
	auto&      state   = g_state;
	const auto bracket = Tsc::TakeBracket();
	Collect(state, context, bracket);
	Difference(state);
	std::string reason;
	const bool  holds = VerifyRow(state, context, bracket, &reason);
	state.rows++;
	state.partial = false;
	if (row != nullptr) {
		row->names  = state.names;
		row->values = state.values;
	}
	if (why != nullptr) {
		*why = reason;
	}
	return holds;
}

void TestEnd() {
	Detail::g_gate.collect.store(0, std::memory_order_relaxed);
	Detail::g_gate.collect_chain.store(0, std::memory_order_relaxed);
	g_state.collecting  = false;
	g_state.testing     = false;
	g_state.test_verify = false;
	g_chain.verify      = false;
	SetThreadClass(ClassGuest);
}

std::string TestChainSnapshot() {
	return ChainSnapshotText(g_state, "test");
}

} // namespace Common::FlipStats
