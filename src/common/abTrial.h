#ifndef KYTY_COMMON_AB_TRIAL_H_
#define KYTY_COMMON_AB_TRIAL_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// KYTY_AB_TRIAL (measurement only, 2026-12-24): an A/B trial by flips.
//
// A match with the mask file (KYTY_AB_FILE) alternating every 10 s gives about 20 phases whose
// neighbours differ by some 5 % for reasons that are not the switch (machine state, the content
// of the fight), so an effect of 1-3 % cannot be decided. Here the emulator itself changes the
// trial's bits of the A/B mask every few dozen flips, on the command processor's thread at a
// flip, and writes one row per block of flips: a fight gives a few hundred blocks whose
// neighbours share machine state and content.
//
//   KYTY_AB_TRIAL=<factor>[,<factor>...]   1 to 5 factors. A factor is one AbSwitch bit number
//                                          (0-62) or several joined by '+' (at most 8) that
//                                          switch together: "35+56,39,40" has three factors.
//   KYTY_AB_TRIAL_FLIPS=<n>                flips per block (default 32, 4..4096)
//   KYTY_AB_TRIAL_SKIP=<n>                 first flips of a block that are not counted
//                                          (default 3, less than the flips per block)
//   KYTY_AB_TRIAL_SEED=<n>                 seed of the schedule (default 1)
//   KYTY_AB_TRIAL_FLUSH=<rows>             rows between two flushes of the file (default 1: every
//                                          row reaches the file when its block ends; 1..4096)
//   KYTY_AB_TRIAL_OUT=<file>               the rows (default <KYTY_PERF_CSV>.trial.csv). With
//                                          neither variable the trial stays off, with one line.
//
// Off unless KYTY_AB_TRIAL is set; off, the cost is one relaxed load per flip (Active()).
//
// Schedule: block b lasts KYTY_AB_TRIAL_FLIPS flips and has one combination of the factors (bit i
// of the combination = factor i set). The combinations come in rounds of 2^factors blocks; every
// round is a fresh shuffle of all combinations (xorshift64, seeded from KYTY_AB_TRIAL_SEED), and
// a round whose first combination equals the previous round's last is rotated by one, so no two
// neighbouring blocks have the same combination. At a block's first flip the mask becomes
// (mask & ~trial bits) | the combination's bits: every other bit stays as it is.
//
// While the trial is on, KYTY_AB_FILE is not read (performanceOverlay.cpp says so in one line).
//
// One row per finished block, measured from the block's flip number `skip` to the next block's
// first flip (flips - skip frames), all values read at those two flips on the command processor's
// thread:
//   block        number of the block, from 0
//   unix_ms      wall clock at the start of the counted flips
//   mask         the whole A/B mask in force (read at the block's end, before it changes)
//   combo        the scheduled combination (bit i = factor i set)
//   flips        counted flips (flips per block - skip)
//   wall_ns      time-stamp counter ticks between the two edges, as nanoseconds
//   cp_cycle_ns  QueryThreadCycleTime of the command processor's thread between the two edges, as
//                nanoseconds of the time-stamp counter (0 if the edges were on two threads)
//   draws, dispatches, gpu_waits, gpu_wait_ns, upload_bytes
//                differences of Common::DebugCounters Draws, Dispatches, GpuThreadWaits,
//                GpuThreadWaitNs and BufferUploadBytes (the counters behind perf.csv's draws,
//                dispatches, gpu_thread_waits, gpu_thread_wait_ms and buf_up_mb). They count only
//                while the debug counters are enabled, which KYTY_PERF_CSV does; without it the
//                trial enables them itself.
// Ticks become nanoseconds with Common::Tsc::NsPerTick() (common/tsc.h: the time-stamp counter
// against QueryPerformanceCounter, calibrated at the start and refined every 64 rows).
// The file is buffered and flushed every KYTY_AB_TRIAL_FLUSH rows (default: after every row) and
// when the process ends through exit or quick_exit; a process ended from outside (the harness
// stops the emulator that way) loses the rows since the last flush and the block in progress.
// A row and its flush are written at a block's first flip, before the mask changes and before
// that block's counted flips begin: never inside a counted span.
namespace Common::AbTrial {

inline constexpr uint32_t MAX_FACTORS     = 5;
inline constexpr uint32_t MAX_FACTOR_BITS = 8;
inline constexpr uint32_t MIN_FLIPS       = 4;
inline constexpr uint32_t MAX_FLIPS       = 4096;
inline constexpr uint32_t DEFAULT_FLIPS   = 32;
inline constexpr uint32_t DEFAULT_SKIP    = 3;
inline constexpr uint32_t DEFAULT_FLUSH   = 1;
inline constexpr uint32_t MAX_FLUSH       = 4096;
inline constexpr uint32_t CALIBRATE_ROWS  = 64; // The time-stamp counter's rate is refined.

inline constexpr const char* CSV_HEADER =
    "block,unix_ms,mask,combo,flips,wall_ns,cp_cycle_ns,draws,dispatches,gpu_waits,gpu_wait_ns,"
    "upload_bytes";

// The order of the combinations (no state besides its own: tests run it without a trial).
class Schedule {
public:
	Schedule() = default;
	// factors: 1 to MAX_FACTORS masks of AbSwitch bits, none empty, no bit in two of them.
	Schedule(const std::vector<uint64_t>& factors, uint64_t seed) noexcept;

	[[nodiscard]] uint32_t Factors() const noexcept { return m_factors; }
	[[nodiscard]] uint32_t Combinations() const noexcept { return 1u << m_factors; }
	// Every bit of every factor.
	[[nodiscard]] uint64_t TrialBits() const noexcept { return m_trial_bits; }
	// The mask bits a combination sets (bit i of `combo` = all bits of factor i).
	[[nodiscard]] uint64_t ComboBits(uint32_t combo) const noexcept {
		uint64_t bits = 0;
		for (uint32_t i = 0; i < m_factors; i++) {
			if ((combo >> i & 1u) != 0) {
				bits |= m_factor[i];
			}
		}
		return bits;
	}
	// `mask` with the trial's bits as `combo` says and every other bit as it is.
	[[nodiscard]] uint64_t Apply(uint64_t mask, uint32_t combo) const noexcept {
		return (mask & ~m_trial_bits) | ComboBits(combo);
	}
	// The combination of the next block.
	[[nodiscard]] uint32_t Next() noexcept;

private:
	[[nodiscard]] uint64_t Random() noexcept;

	std::array<uint64_t, MAX_FACTORS>      m_factor {};
	uint32_t                               m_factors    = 0;
	uint64_t                               m_trial_bits = 0;
	uint64_t                               m_state      = 0x9E3779B97F4A7C15ull;
	std::array<uint8_t, 1u << MAX_FACTORS> m_round {};
	uint32_t                               m_position = 1; // == Combinations(): a round is due.
	uint32_t                               m_last     = UINT32_MAX;
};

struct Config {
	std::vector<uint64_t> factors; // One mask of AbSwitch bits per factor.
	uint32_t              flips = DEFAULT_FLIPS;
	uint32_t              skip  = DEFAULT_SKIP;
	uint64_t              seed  = 1;
	uint32_t              flush = DEFAULT_FLUSH; // Rows between two flushes of the file.
	std::string           out;
	// Turn the debug counters on at the start (set when no KYTY_PERF_CSV does it).
	bool enable_counters = false;
};

// "35+56,39,40" -> one mask per factor. False, with the reason in *error, for anything else.
[[nodiscard]] bool ParseFactors(const char* text, std::vector<uint64_t>* factors,
                                std::string* error);
// The factors as KYTY_AB_TRIAL takes them (bits of a factor in rising order).
[[nodiscard]] std::string FormatFactors(const std::vector<uint64_t>& factors);
// Whether Start would accept the configuration.
[[nodiscard]] bool Validate(const Config& config, std::string* error);

enum class Read { Unset, Invalid, Ok };
// The configuration from the environment `env` (std::getenv in the emulator; tests pass their
// own). Unset: KYTY_AB_TRIAL is not set or empty. Invalid: *error says why the trial stays off.
[[nodiscard]] Read ReadConfig(const std::function<const char*(const char*)>& env, Config* config,
                              std::string* error);

namespace Detail {
inline std::atomic<uint32_t> g_active {0};
} // namespace Detail

// Whether a trial runs: the one load the flip pays while it is off.
[[nodiscard]] inline bool Active() noexcept {
	return Detail::g_active.load(std::memory_order_relaxed) != 0;
}

// Reads the environment at the first call (any thread; later calls only answer) and starts the
// trial it asks for. Returns Active().
bool Initialize();

// Starts a trial (Initialize, and tests): opens the file, writes the header, prints the
// "ab-trial:" line. False, with the reason in *error, if the configuration is invalid, the file
// cannot be written or a trial is running.
[[nodiscard]] bool Start(const Config& config, std::string* error);
// Ends the trial: the unfinished block gets no row, the file is flushed and closed. The mask
// stays as the last block left it.
void Stop() noexcept;

// Once per flip, on the command processor's thread; callers test Active() first.
void OnFlip() noexcept;

void Flush() noexcept;

// The running trial's configuration (empty factors if none) and the rows written so far.
[[nodiscard]] Config   Current();
[[nodiscard]] uint64_t Rows() noexcept;

} // namespace Common::AbTrial

#endif /* KYTY_COMMON_AB_TRIAL_H_ */
