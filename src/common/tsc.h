#ifndef KYTY_COMMON_TSC_H_
#define KYTY_COMMON_TSC_H_

#include <atomic>
#include <cstdint>

// __rdtsc: <intrin.h> is MSVC's (and clang-cl's); GCC and Clang elsewhere declare it in
// <x86intrin.h>.
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#else
#include <chrono>
#endif

// The time-stamp counter as an interval clock for measurement hooks (KYTY_FLIP_STATS,
// KYTY_FRAME_TRACE_TSC, 2026-12-24): about 7 ns a reading against some 25 ns for
// QueryPerformanceCounter. Hooks store ticks; the writer converts them with a factor calibrated
// against QueryPerformanceCounter. Assumes an invariant counter that is synchronised across the
// cores (every x86-64 CPU this emulator targets); the verify modes of both switches test that.
namespace Common::Tsc {

[[nodiscard]] inline uint64_t Ticks() noexcept {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
	return __rdtsc();
#else
	return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

namespace Detail {
// 0 until the first Calibrate().
inline std::atomic<double> g_ns_per_tick {0.0};
inline std::atomic<double> g_qpc_per_tick {0.0};
} // namespace Detail

[[nodiscard]] inline double NsPerTick() noexcept {
	return Detail::g_ns_per_tick.load(std::memory_order_relaxed);
}

// QueryPerformanceCounter ticks per TSC tick.
[[nodiscard]] inline double QpcPerTick() noexcept {
	return Detail::g_qpc_per_tick.load(std::memory_order_relaxed);
}

[[nodiscard]] inline uint64_t ToNs(uint64_t ticks) noexcept {
	return static_cast<uint64_t>(static_cast<double>(ticks) * NsPerTick() + 0.5);
}

// One QueryPerformanceCounter reading between two TSC readings.
struct Bracket {
	uint64_t before = 0;
	int64_t  qpc    = 0;
	uint64_t after  = 0;
};
[[nodiscard]] Bracket TakeBracket() noexcept;

// The first call blocks for about 20 ms and publishes the factors; later calls refine them over
// the time since the first one (they return at once). Any thread.
void Calibrate() noexcept;

// The QPC interval between two brackets must lie between the TSC interval that is certainly
// inside it and the one that certainly contains it; preemption between the readings only widens
// the bracket. `slack_qpc` covers the granularity of the two QPC readings, `ppm` the error of
// the factor. On failure `error_qpc` is the distance outside the bracket in QPC ticks.
[[nodiscard]] bool BracketHolds(const Bracket& start, const Bracket& end, double qpc_per_tick,
                                double slack_qpc, double ppm, double* error_qpc) noexcept;

// TSC ticks for a duration in QPC ticks (thresholds), saturating.
[[nodiscard]] uint64_t TicksForQpc(int64_t qpc_ticks) noexcept;

} // namespace Common::Tsc

#endif /* KYTY_COMMON_TSC_H_ */
