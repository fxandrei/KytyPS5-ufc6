#define _CRT_SECURE_NO_WARNINGS // NOLINT: getenv is fine for this local diagnostic.

#include "common/coverageTrace.h"

#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace Common::CoverageTrace {

std::atomic<uint8_t> g_state {0};

namespace {

Window           g_window {};
std::mutex       g_init_mutex;
std::atomic_bool g_opened {false};
std::atomic_bool g_closed {false};

struct SiteState {
	std::mutex mutex;
	Limiter    limiter;
};
std::array<SiteState, static_cast<size_t>(Site::Count)> g_sites;

double UnixNow() noexcept {
	return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
	    .count();
}

void PrintSummary(Site site, const Limiter::Summary& summary) noexcept {
	if (summary.second < 0) {
		return;
	}
	std::printf("coverage %.3f %s summary second=%lld printed=%u repeats=%llu suppressed=%llu\n",
	            static_cast<double>(summary.second + 1), SiteName(site),
	            static_cast<long long>(summary.second), summary.printed,
	            static_cast<unsigned long long>(summary.repeats),
	            static_cast<unsigned long long>(summary.suppressed));
	std::fflush(stdout);
}

bool ParseNumber(const char*& p, double* value) noexcept {
	while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) != 0) {
		++p;
	}
	char*        end    = nullptr;
	const double parsed = std::strtod(p, &end);
	if (end == p || !std::isfinite(parsed) || parsed < 0.0) {
		return false;
	}
	*value = parsed;
	p      = end;
	return true;
}

} // namespace

bool ParseWindow(const char* text, Window* window) noexcept {
	if (text == nullptr || window == nullptr) {
		return false;
	}
	const char* p = text;
	Window      parsed {};
	if (!ParseNumber(p, &parsed.t0)) {
		return false;
	}
	bool separated = false;
	while (*p == ',' || *p == ';' || std::isspace(static_cast<unsigned char>(*p)) != 0) {
		separated = true;
		++p;
	}
	if (!separated || !ParseNumber(p, &parsed.t1)) {
		return false;
	}
	while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) != 0) {
		++p;
	}
	if (*p != '\0' || !(parsed.t0 < parsed.t1)) {
		return false;
	}
	*window = parsed;
	return true;
}

Limiter::Decision Limiter::Admit(double now, uint64_t key, Summary* flushed) noexcept {
	const auto second = static_cast<int64_t>(std::floor(now));
	if (second != m_current.second) {
		if (flushed != nullptr) {
			*flushed = Drain();
		}
		m_current        = {};
		m_current.second = second;
		m_last_key       = 0;
	}
	if (key != 0 && key == m_last_key) {
		m_current.repeats++;
		return Decision::Repeat;
	}
	if (m_current.printed >= m_per_second) {
		m_current.suppressed++;
		return Decision::Suppress;
	}
	m_current.printed++;
	m_last_key = key;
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

bool EnabledSlow(uint8_t state) noexcept {
	if (state == 2) {
		return true;
	}
	std::lock_guard lock {g_init_mutex};
	state = g_state.load(std::memory_order_relaxed);
	if (state != 0) {
		return state == 2;
	}
	const char* value = std::getenv("KYTY_TRACE_COVERAGE");
	bool        on    = false;
	if (value != nullptr && *value != '\0') {
		on = ParseWindow(value, &g_window);
		if (on) {
			// COMPUTE_START_* is a counter: one sample line per second, the rest in the summary.
			std::lock_guard site_lock {g_sites[static_cast<size_t>(Site::ComputeStart)].mutex};
			g_sites[static_cast<size_t>(Site::ComputeStart)].limiter = Limiter(1);
			std::printf("coverage: KYTY_TRACE_COVERAGE window %.3f-%.3f (%.1f s), %u lines/s per "
			            "site\n",
			            g_window.t0, g_window.t1, g_window.t1 - g_window.t0, LinesPerSecond);
		} else {
			std::printf("coverage: KYTY_TRACE_COVERAGE=\"%s\" is not <unix_t0>,<unix_t1> with "
			            "t0 < t1; tracing stays off\n",
			            value);
		}
		std::fflush(stdout);
	}
	g_state.store(on ? 2 : 1, std::memory_order_release);
	return on;
}

bool InWindowSlow() noexcept {
	const double now = UnixNow();
	if (now < g_window.t0) {
		return false;
	}
	if (now >= g_window.t1) {
		if (g_opened.load(std::memory_order_relaxed) && !g_closed.exchange(true)) {
			for (size_t i = 0; i < g_sites.size(); i++) {
				std::lock_guard lock {g_sites[i].mutex};
				PrintSummary(static_cast<Site>(i), g_sites[i].limiter.Drain());
			}
			std::printf("coverage %.3f window closed\n", now);
			std::fflush(stdout);
		}
		return false;
	}
	if (!g_opened.exchange(true, std::memory_order_relaxed)) {
		std::printf("coverage %.3f window open (until %.3f)\n", now, g_window.t1);
		std::fflush(stdout);
	}
	return true;
}

bool Admit(Site site, uint64_t key, double* now) noexcept {
	auto& state = g_sites[static_cast<size_t>(site)];
	*now        = UnixNow();
	Limiter::Summary flushed {};
	std::lock_guard  lock {state.mutex};
	const auto       decision = state.limiter.Admit(*now, key, &flushed);
	PrintSummary(site, flushed);
	return decision == Limiter::Decision::Print;
}

void Print(Site site, double now, std::string_view body) noexcept {
	std::printf("coverage %.3f %s %.*s\n", now, SiteName(site), static_cast<int>(body.size()),
	            body.data());
	std::fflush(stdout);
}

const char* SiteName(Site site) noexcept {
	switch (site) {
		case Site::Draw: return "draw";
		case Site::RenderArea: return "render-area";
		case Site::Dispatch: return "dispatch";
		case Site::DispatchUnknownGrid: return "dispatch-indirect";
		case Site::ComputeStart: return "compute-start";
		case Site::CopyImage: return "copy-image";
		case Site::ImageLoss: return "image-loss";
		default: return "?";
	}
}

} // namespace Common::CoverageTrace
