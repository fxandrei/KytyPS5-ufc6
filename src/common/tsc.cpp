#include "common/tsc.h"

#include "common/config.h"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Common::Tsc {

namespace {

[[nodiscard]] int64_t Qpc() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	LARGE_INTEGER value {};
	QueryPerformanceCounter(&value);
	return value.QuadPart;
#else
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
#endif
}

[[nodiscard]] double QpcFrequency() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	LARGE_INTEGER value {};
	QueryPerformanceFrequency(&value);
	return static_cast<double>(value.QuadPart);
#else
	return 1e9;
#endif
}

// The tightest of a few brackets: a preempted reading is wide and loses.
[[nodiscard]] Bracket TightBracket() noexcept {
	Bracket best = TakeBracket();
	for (int i = 0; i < 7; i++) {
		const Bracket next = TakeBracket();
		if (next.after - next.before < best.after - best.before) {
			best = next;
		}
	}
	return best;
}

std::mutex g_mutex;
Bracket    g_first;
bool       g_have_first = false;

void Publish(const Bracket& first, const Bracket& last) noexcept {
	const auto qpc = static_cast<double>(last.qpc - first.qpc);
	const auto tsc = (static_cast<double>(last.before - first.before) +
	                  static_cast<double>(last.after - first.after)) /
	                 2.0;
	if (qpc <= 0.0 || tsc <= 0.0) {
		return;
	}
	const double qpc_per_tick = qpc / tsc;
	Detail::g_qpc_per_tick.store(qpc_per_tick, std::memory_order_relaxed);
	Detail::g_ns_per_tick.store(qpc_per_tick * 1e9 / QpcFrequency(), std::memory_order_relaxed);
}

} // namespace

Bracket TakeBracket() noexcept {
	Bracket bracket;
	bracket.before = Ticks();
	bracket.qpc    = Qpc();
	bracket.after  = Ticks();
	return bracket;
}

void Calibrate() noexcept {
	const std::scoped_lock lock(g_mutex);
	if (!g_have_first) {
		g_first      = TightBracket();
		g_have_first = true;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		Publish(g_first, TightBracket());
		return;
	}
	const Bracket now = TightBracket();
	// A longer base only makes the factor better; a shorter one than the first is not used.
	if (static_cast<double>(now.qpc - g_first.qpc) >= 0.05 * QpcFrequency()) {
		Publish(g_first, now);
	}
}

bool BracketHolds(const Bracket& start, const Bracket& end, double qpc_per_tick, double slack_qpc,
                  double ppm, double* error_qpc) noexcept {
	const auto   qpc   = static_cast<double>(end.qpc - start.qpc);
	const double inner = end.before > start.after
	                         ? static_cast<double>(end.before - start.after) * qpc_per_tick
	                         : 0.0;
	// A counter that went backwards (another core's unsynchronised TSC) leaves no outer interval.
	const double outer = end.after > start.before
	                         ? static_cast<double>(end.after - start.before) * qpc_per_tick
	                         : 0.0;
	const double low   = inner * (1.0 - ppm * 1e-6) - slack_qpc;
	const double high  = outer * (1.0 + ppm * 1e-6) + slack_qpc;
	if (qpc < low) {
		if (error_qpc != nullptr) {
			*error_qpc = qpc - low;
		}
		return false;
	}
	if (qpc > high) {
		if (error_qpc != nullptr) {
			*error_qpc = qpc - high;
		}
		return false;
	}
	if (error_qpc != nullptr) {
		*error_qpc = 0.0;
	}
	return true;
}

uint64_t TicksForQpc(int64_t qpc_ticks) noexcept {
	const double factor = QpcPerTick();
	if (qpc_ticks <= 0) {
		return 0;
	}
	if (factor <= 0.0) {
		return UINT64_MAX;
	}
	const double ticks = static_cast<double>(qpc_ticks) / factor;
	return ticks >= 1.8e19 ? UINT64_MAX : static_cast<uint64_t>(ticks + 0.5);
}

} // namespace Common::Tsc
