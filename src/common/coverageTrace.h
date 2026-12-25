#ifndef KYTY_COMMON_COVERAGE_TRACE_H_
#define KYTY_COMMON_COVERAGE_TRACE_H_

#include <atomic>
#include <cstdint>
#include <string_view>

// Diagnostic, off unless KYTY_TRACE_COVERAGE=<unix_t0>,<unix_t1> (2026-12-23, UFC 6 "left part only"
// replay frames; kyty-dev/handoff/2026-12-23/artifacts/verify E3). Inside the wall-clock window
// [t0, t1) (seconds since the Unix epoch, decimals allowed) the renderer prints passes whose
// coverage is narrower than their target: draws whose viewport or scissor ends left of the render
// area, render areas cut by a narrower attachment, dispatches whose grid ends left of a storage
// image, non-zero COMPUTE_START_*, extent-mismatched image copies and image losses. Lines go to
// stdout (console.log) as "coverage <unix s.ms> <site> ...", at most 200 per second per site (1 for
// compute-start), with a "coverage <t> <site> summary" line for each second that suppressed or
// repeated lines (written lazily: at the site's next line or when the window closes).
// No behaviour change: nothing is read back and no state is touched. Unset, every hook costs one
// load and one predictable branch.
namespace Common::CoverageTrace {

enum class Site : uint8_t {
	Draw = 0,      // draw viewport/scissor right edge < 0.98 * render width, full height
	RenderArea,    // bound attachments of different extents (render area = their minimum)
	Dispatch,      // storage image wider than the dispatch grid, full height
	DispatchUnknownGrid, // indirect dispatch over a wide storage image, grid only on the GPU
	ComputeStart,  // non-zero COMPUTE_START_X/Y/Z
	CopyImage,     // TextureCache::CopyImage with different source/destination extents
	ImageLoss,     // ReportImageLoss inside the window (the 3000-report cap does not apply)
	Count,
};

inline constexpr uint32_t LinesPerSecond = 200;

struct Window {
	double t0 = 0.0;
	double t1 = 0.0;
};

// Parses "<t0>,<t1>" (also ';' or whitespace between them). False unless both are finite,
// non-negative and t0 < t1.
[[nodiscard]] bool ParseWindow(const char* text, Window* window) noexcept;

// The per-site rate limit, kept free of clocks and I/O for the tests.
class Limiter {
public:
	enum class Decision : uint8_t { Print, Repeat, Suppress };
	struct Summary {
		int64_t  second     = -1; // the second the counts belong to (-1: nothing to report)
		uint32_t printed    = 0;
		uint64_t repeats    = 0; // same key as the last printed line of that second
		uint64_t suppressed = 0; // over the per-second cap
	};

	explicit Limiter(uint32_t per_second = LinesPerSecond) noexcept: m_per_second(per_second) {}

	// key 0 never counts as a repeat. When `now` starts a new second and the previous one dropped
	// lines, *flushed receives its counts (otherwise flushed->second stays -1).
	Decision Admit(double now, uint64_t key, Summary* flushed) noexcept;
	// The open second's counts if it dropped any lines; resets them.
	Summary  Drain() noexcept;

private:
	uint32_t m_per_second;
	Summary  m_current {};
	uint64_t m_last_key = 0;
};

// 0 unknown (env not read yet), 1 off, 2 on.
extern std::atomic<uint8_t> g_state;

bool EnabledSlow(uint8_t state) noexcept;

// True when KYTY_TRACE_COVERAGE named a valid window (it may not have opened yet).
[[nodiscard]] inline bool Enabled() noexcept {
	// Acquire (a plain load on x86-64) so the window written before state 2 is visible.
	const uint8_t state = g_state.load(std::memory_order_acquire);
	if (state == 1) [[likely]] {
		return false;
	}
	return EnabledSlow(state);
}

// True only while the window is open. Reads the wall clock when enabled.
[[nodiscard]] bool InWindowSlow() noexcept;
[[nodiscard]] inline bool Active() noexcept {
	return Enabled() && InWindowSlow();
}

// Counts a line for `site`; true if the caller should print it (then call Print). Prints the
// previous second's summary first when needed. Call only after Active().
[[nodiscard]] bool Admit(Site site, uint64_t key, double* now) noexcept;
// Writes "coverage <now> <site> <body>\n" to stdout and flushes.
void Print(Site site, double now, std::string_view body) noexcept;

[[nodiscard]] const char* SiteName(Site site) noexcept;

// FNV-1a style mixing for dedupe keys.
[[nodiscard]] constexpr uint64_t Mix(uint64_t hash, uint64_t value) noexcept {
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
	return hash * 0x100000001b3ull;
}

} // namespace Common::CoverageTrace

#endif /* KYTY_COMMON_COVERAGE_TRACE_H_ */
