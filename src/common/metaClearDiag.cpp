#define _CRT_SECURE_NO_WARNINGS // NOLINT: getenv is fine for this local diagnostic.

#include "common/metaClearDiag.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace Common::MetaClearDiag {

std::atomic<uint8_t> g_state {0};
std::atomic<uint8_t> g_guard {GuardUnknown};

namespace {

std::mutex g_init_mutex;

struct SiteState {
	std::mutex mutex;
	Limiter    limiter;
	uint64_t   last_tick = 0;
};
std::array<SiteState, static_cast<size_t>(Site::Count)> g_sites;

int64_t UnixMs() noexcept {
	return std::chrono::duration_cast<std::chrono::milliseconds>(
	           std::chrono::system_clock::now().time_since_epoch())
	    .count();
}

void PrintSummary(Site site, int64_t now_ms, uint64_t tick,
                  const Limiter::Summary& summary) noexcept {
	if (summary.second < 0) {
		return;
	}
	std::printf("meta-clear ms=%lld tick=%llu %s summary second=%lld printed=%u repeats=%llu "
	            "suppressed=%llu\n",
	            static_cast<long long>(now_ms), static_cast<unsigned long long>(tick),
	            SiteName(site), static_cast<long long>(summary.second), summary.printed,
	            static_cast<unsigned long long>(summary.repeats),
	            static_cast<unsigned long long>(summary.suppressed));
	std::fflush(stdout);
}

// The last second's dropped lines would otherwise never be reported.
void FlushAtExit() noexcept {
	const int64_t now = UnixMs();
	for (size_t i = 0; i < g_sites.size(); i++) {
		auto& state = g_sites[i];
		if (!state.mutex.try_lock()) {
			continue;
		}
		PrintSummary(static_cast<Site>(i), now, state.last_tick, state.limiter.Drain());
		state.mutex.unlock();
	}
}

} // namespace

Limiter::Decision Limiter::Admit(int64_t second, uint64_t key, Summary* flushed) noexcept {
	if (second != m_current.second) {
		if (flushed != nullptr) {
			*flushed = Drain();
		}
		m_current        = {};
		m_current.second = second;
	}
	const auto keys_end = m_keys.begin() + std::min<size_t>(m_current.printed, m_keys.size());
	if (key != 0 && std::find(m_keys.begin(), keys_end, key) != keys_end) {
		m_current.repeats++;
		return Decision::Repeat;
	}
	if (m_current.printed >= m_per_second) {
		m_current.suppressed++;
		return Decision::Suppress;
	}
	// A printed line's slot holds its key; key 0 matches no later event.
	m_keys[m_current.printed++] = key;
	return Decision::Print;
}

Limiter::Summary Limiter::Drain() noexcept {
	Summary summary {};
	if (m_current.second >= 0 && (m_current.repeats != 0 || m_current.suppressed != 0)) {
		summary = m_current;
	}
	m_current.repeats    = 0;
	m_current.suppressed = 0;
	return summary;
}

uint32_t ParseGuardMode(const char* text, bool* valid) noexcept {
	if (valid != nullptr) {
		*valid = true;
	}
	if (text == nullptr || text[0] == '\0' || (text[0] == '0' && text[1] == '\0')) {
		return 0;
	}
	if (text[0] >= '1' && text[0] <= '4' && text[1] == '\0') {
		return static_cast<uint32_t>(text[0] - '0');
	}
	if (valid != nullptr) {
		*valid = false;
	}
	return 0;
}

bool EnabledSlow(uint8_t state) noexcept {
	if (state == 2) {
		return true;
	}
	std::lock_guard lock {g_init_mutex};
	state = g_state.load(std::memory_order_relaxed);
	if (state != 0) {
		return state == 2;
	}
	const char* value = std::getenv("KYTY_DIAG_META_CLEAR");
	const bool  on    = value != nullptr && value[0] != '\0' && value[0] != '0';
	if (on) {
		std::printf("meta-clear: KYTY_DIAG_META_CLEAR on, %u lines/s per site (meta, "
		            "meta-oversize, image-clear, image-sync)\n",
		            LinesPerSecond);
		std::fflush(stdout);
		std::atexit(FlushAtExit);
	}
	g_state.store(on ? 2 : 1, std::memory_order_relaxed);
	return on;
}

uint32_t GuardModeSlow() noexcept {
	std::lock_guard lock {g_init_mutex};
	uint8_t         mode = g_guard.load(std::memory_order_relaxed);
	if (mode != GuardUnknown) {
		return mode;
	}
	const char* value = std::getenv("KYTY_META_CLEAR_GUARD");
	bool        valid = true;
	mode              = static_cast<uint8_t>(ParseGuardMode(value, &valid));
	if (!valid) {
		std::printf("meta-clear: KYTY_META_CLEAR_GUARD=\"%s\" is not 0, 1, 2, 3 or 4; the guard "
		            "stays off\n",
		            value);
		std::fflush(stdout);
	} else if (mode != 0) {
		std::printf("meta-clear: KYTY_META_CLEAR_GUARD=%u (%s)\n", mode,
		            mode == 1   ? "a write larger than the registered metadata erases the key and "
		                          "the dispatch runs"
		            : mode == 2 ? "metadata clears are recorded and the dispatch always runs"
		            : mode == 3 ? "only a write of exactly the registered metadata size is a "
		                          "metadata clear; any other runs and leaves the key and its "
		                          "clear state alone"
		                        : "only a write of exactly the registered metadata size or of "
		                          "whole array slices is a metadata clear; any other runs and "
		                          "leaves the key and its clear state alone");
		std::fflush(stdout);
	}
	g_guard.store(mode, std::memory_order_relaxed);
	return mode;
}

void Note(Site site, uint64_t key, uint64_t tick, std::string_view body) noexcept {
	auto&            state = g_sites[static_cast<size_t>(site)];
	const int64_t    now   = UnixMs();
	Limiter::Summary flushed {};
	std::lock_guard  lock {state.mutex};
	// Floor division: the clock is past the epoch.
	const auto decision = state.limiter.Admit(now / 1000, key, &flushed);
	state.last_tick     = tick;
	PrintSummary(site, now, tick, flushed);
	if (decision != Limiter::Decision::Print) {
		return;
	}
	std::printf("meta-clear ms=%lld tick=%llu %.*s\n", static_cast<long long>(now),
	            static_cast<unsigned long long>(tick), static_cast<int>(body.size()), body.data());
	std::fflush(stdout);
}

const char* SiteName(Site site) noexcept {
	switch (site) {
		case Site::MetaClear: return "meta";
		case Site::MetaOversize: return "meta-oversize";
		case Site::ImageClear: return "image-clear";
		case Site::ImageSync: return "image-sync";
		default: return "?";
	}
}

void SetForTest(bool diag, uint32_t guard) noexcept {
	std::lock_guard lock {g_init_mutex};
	g_state.store(diag ? 2 : 1, std::memory_order_relaxed);
	g_guard.store(static_cast<uint8_t>(guard <= 4 ? guard : 0), std::memory_order_relaxed);
}

} // namespace Common::MetaClearDiag
