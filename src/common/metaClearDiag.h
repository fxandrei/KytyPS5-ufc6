#ifndef KYTY_COMMON_META_CLEAR_DIAG_H_
#define KYTY_COMMON_META_CLEAR_DIAG_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <string_view>

// Two switches for the UFC 6 strand-hair count table (2026-12-23, hypothesis M1 of
// kyty-dev/handoff/2026-12-23/hair-root-cause/verdict: a fill dispatch whose target base equals
// a still-registered, stale HTile key is consumed as a metadata clear and never reaches the
// buffer). Both are off unless set, and unset nothing changes.
//
// KYTY_DIAG_META_CLEAR=1: prints, to stdout with a flush (console.log), a line for
//   - every compute dispatch taken as a metadata clear ("consumed") or, with the guard, run
//     instead ("guard-run-erased", "guard-run-kept", "guard-run-recorded", "guard-run-mismatch");
//   - every compute fill diverted to an image clear ("image-clear");
//   - every image-to-buffer sync over bytes the buffer cache tracks as GPU-written ("image-sync").
//   Lines are "meta-clear ms=<unix ms> tick=<scheduler tick> <event> ...". At most LinesPerSecond
//   lines a second per site; a site other than MetaOversize prints one line a second for each
//   distinct key (shader, address, sizes) and counts the rest as repeats. For each second that
//   dropped lines, "meta-clear ms= tick= <site> summary second=S printed=N repeats=R suppressed=K"
//   follows at the site's next event or at exit. Nothing is read back and no GPU command is added.
//
// KYTY_META_CLEAR_GUARD=1: a dispatch is taken as a metadata clear only when the size of every
//   written buffer is at most the registered metadata size (an unknown size, 0, still counts as a
//   clear); otherwise the oversized keys are erased and the dispatch runs.
// KYTY_META_CLEAR_GUARD=2: the dispatch always runs; the clear state is still recorded (as
//   upstream 01ce97388 did before 05d25ef28 reverted it).
// KYTY_META_CLEAR_GUARD=3: a dispatch is taken as a metadata clear only when the size of every
//   written buffer equals the registered metadata size exactly (an unknown size, 0, still counts
//   as a clear). Otherwise the dispatch runs ("guard-run-mismatch"), the key stays registered and
//   its clear state is not touched, also not by the fill that replaces a proven fill dispatch.
//   UFC 6 (run 20261223-164142): every genuine HTile clear writes exactly the HTile, while the
//   strand-hair tables that reuse a live depth target's HTile memory inside a frame do not.
// KYTY_META_CLEAR_GUARD=4: as 3, and a write of whole array slices of a layered target is a
//   metadata clear too: a multiple of the per-slice metadata size, at most the image's layer
//   count times it. UFC 6 (run 20261223-170138) clears its shadow array's HTile one slice at a
//   time (0x40000 of 0xc0000), which 3 runs, so that the host depth is never cleared.
namespace Common::MetaClearDiag {

enum class Site : uint8_t {
	MetaClear = 0, // a metadata clear whose write fits the registered metadata (or of unknown size)
	MetaOversize,  // a metadata clear writing more than the registered metadata: never a repeat
	ImageClear,    // a compute fill diverted to an image clear
	ImageSync,     // an image-to-buffer sync over GPU-written buffer bytes
	Count,
};

inline constexpr uint32_t LinesPerSecond = 50;

// The per-site rate limit, kept free of clocks and I/O for the tests.
class Limiter {
public:
	enum class Decision : uint8_t { Print, Repeat, Suppress };
	struct Summary {
		int64_t  second     = -1; // the second the counts belong to (-1: nothing to report)
		uint32_t printed    = 0;
		uint64_t repeats    = 0; // a key already printed in that second
		uint64_t suppressed = 0; // over the per-second cap
	};

	explicit Limiter(uint32_t per_second = LinesPerSecond) noexcept
	    : m_per_second(per_second < LinesPerSecond ? per_second : LinesPerSecond) {}

	// key 0 never counts as a repeat. When `second` differs from the open one and that one
	// dropped lines, *flushed receives its counts (otherwise flushed->second stays -1).
	Decision Admit(int64_t second, uint64_t key, Summary* flushed) noexcept;
	// The open second's counts if it dropped any lines; resets them.
	Summary Drain() noexcept;

private:
	uint32_t                             m_per_second;
	Summary                              m_current {};
	std::array<uint64_t, LinesPerSecond> m_keys {};
};

// "1" .. "4" -> 1 .. 4, unset or "0" -> 0; anything else is 0 with *valid false.
[[nodiscard]] uint32_t ParseGuardMode(const char* text, bool* valid = nullptr) noexcept;

// 0 unknown (env not read yet), 1 off, 2 on.
extern std::atomic<uint8_t> g_state;
inline constexpr uint8_t    GuardUnknown = 0xff;
extern std::atomic<uint8_t> g_guard;

bool     EnabledSlow(uint8_t state) noexcept;
uint32_t GuardModeSlow() noexcept;

// True with KYTY_DIAG_META_CLEAR set to anything but "" or "0...".
[[nodiscard]] inline bool Enabled() noexcept {
	const uint8_t state = g_state.load(std::memory_order_relaxed);
	if (state == 1) [[likely]] {
		return false;
	}
	return EnabledSlow(state);
}

// KYTY_META_CLEAR_GUARD: 0 (off), 1 (size guard), 2 (never consume), 3 (exact size only) or
// 4 (exact size or whole slices).
[[nodiscard]] inline uint32_t GuardMode() noexcept {
	const uint8_t mode = g_guard.load(std::memory_order_relaxed);
	if (mode == 0) [[likely]] {
		return 0;
	}
	return mode != GuardUnknown ? mode : GuardModeSlow();
}

// Counts an event of `site` and, unless it repeats or exceeds the cap, writes
// "meta-clear ms=<unix ms> tick=<tick> <body>\n" to stdout and flushes. key 0: never a repeat.
void Note(Site site, uint64_t key, uint64_t tick, std::string_view body) noexcept;

[[nodiscard]] const char* SiteName(Site site) noexcept;

// FNV-1a style mixing for the repeat keys.
[[nodiscard]] constexpr uint64_t Mix(uint64_t hash, uint64_t value) noexcept {
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
	return hash * 0x100000001b3ull;
}

// Tests only: override what the environment selected.
void SetForTest(bool diag, uint32_t guard) noexcept;

} // namespace Common::MetaClearDiag

#endif /* KYTY_COMMON_META_CLEAR_DIAG_H_ */
