#ifndef KYTY_COMMON_SHADOW_RATE_H_
#define KYTY_COMMON_SHADOW_RATE_H_

#include <array>
#include <cstdint>
#include <cstring>

// KYTY_SHADOW_RATE (2026-12-24, combat-60 package "shadow"): a shadow atlas at a reduced update
// rate. The title clears the whole atlas and renders every view (one viewport tile per light or
// cascade) each frame. With a rate n >= 2 a view is rendered every n-th frame: on the other frames
// its draws are dropped before their programs are looked up, and the title's whole-atlas clear is
// replaced by a clear of everything except the rectangles of the views that keep their content.
//
// This header holds what needs neither the renderer nor Vulkan, for the tests: the settings, the
// rectangle arithmetic and the view cache (which views exist and which of them are due). The
// renderer side (which draws are atlas draws, the persistence proof, the clears) is
// graphics/host_gpu/renderer/shadowRate.{h,cpp}; the switches are documented there.
namespace Common::ShadowRate {

enum class Mode : uint8_t {
	Off,    // nothing is tracked
	Fixed,  // the given rates
	Ab,     // rate 2 while the carrier AbSwitch bit is set, otherwise everything is rendered
	Census, // nothing is skipped; the views are printed at every flip
};

inline constexpr uint32_t MaxRate = 8;

struct Settings {
	Mode     mode    = Mode::Off;
	uint32_t rate    = 1; // views narrower than a quarter of the atlas
	uint32_t cascade = 1; // the others (the cascades of the title this was written for)
};

// One rate: "1" .. "8"; 0 if the text is not one.
[[nodiscard]] inline uint32_t ParseRate(const char* text) noexcept {
	if (text == nullptr || text[0] < '1' || text[0] > static_cast<char>('0' + MaxRate) ||
	    text[1] != '\0') {
		return 0;
	}
	return static_cast<uint32_t>(text[0] - '0');
}

// KYTY_SHADOW_RATE: unset, "", "0", "1" -> rate 1; "2" .. "8" -> that rate; "ab"; "census".
// KYTY_SHADOW_RATE_CASCADE: unset or "" -> the same rate; "1" .. "8".
// The mode is off unless one of the two rates is at least 2. A value that is none of these turns
// it off and clears *valid.
[[nodiscard]] inline Settings ParseSettings(const char* rate, const char* cascade,
                                            bool* valid = nullptr) noexcept {
	Settings settings;
	bool     ok = true;
	if (rate == nullptr || rate[0] == '\0' || std::strcmp(rate, "0") == 0) {
		settings.rate = 1;
	} else if (std::strcmp(rate, "ab") == 0) {
		settings.mode = Mode::Ab;
		settings.rate = 2;
	} else if (std::strcmp(rate, "census") == 0) {
		settings.mode = Mode::Census;
	} else if (const uint32_t n = ParseRate(rate); n != 0) {
		settings.rate = n;
	} else {
		ok = false;
	}
	settings.cascade = settings.rate;
	if (cascade != nullptr && cascade[0] != '\0') {
		if (const uint32_t n = ParseRate(cascade); n != 0) {
			settings.cascade = n;
		} else {
			ok = false;
		}
	}
	if (valid != nullptr) {
		*valid = ok;
	}
	if (!ok) {
		return {};
	}
	if (settings.mode == Mode::Off && (settings.rate >= 2 || settings.cascade >= 2)) {
		settings.mode = Mode::Fixed;
	}
	if (settings.mode == Mode::Off || settings.mode == Mode::Census) {
		settings.rate = settings.cascade = 1;
	}
	return settings;
}

// Pixels [left, right) x [top, bottom).
struct Rect {
	int32_t left   = 0;
	int32_t top    = 0;
	int32_t right  = 0;
	int32_t bottom = 0;

	[[nodiscard]] bool     Empty() const noexcept { return right <= left || bottom <= top; }
	[[nodiscard]] uint32_t Width() const noexcept {
		return Empty() ? 0u : static_cast<uint32_t>(right - left);
	}
	[[nodiscard]] uint32_t Height() const noexcept {
		return Empty() ? 0u : static_cast<uint32_t>(bottom - top);
	}
	[[nodiscard]] bool operator==(const Rect&) const noexcept = default;
};

[[nodiscard]] inline Rect Intersect(const Rect& a, const Rect& b) noexcept {
	return {a.left > b.left ? a.left : b.left, a.top > b.top ? a.top : b.top,
	        a.right < b.right ? a.right : b.right, a.bottom < b.bottom ? a.bottom : b.bottom};
}

[[nodiscard]] inline bool Overlap(const Rect& a, const Rect& b) noexcept {
	return !Intersect(a, b).Empty();
}

// The rectangle with `margin` pixels more on every side.
[[nodiscard]] inline Rect Expand(const Rect& rect, int32_t margin) noexcept {
	return rect.Empty() ? rect
	                    : Rect {rect.left - margin, rect.top - margin, rect.right + margin,
	                            rect.bottom + margin};
}

inline constexpr uint32_t MaxViews  = 32;
inline constexpr uint32_t MaxPieces = 4 * MaxViews + 1;

// `whole` without the holes, as disjoint rectangles in out[0 .. result). UINT32_MAX when they do
// not fit in min(capacity, MaxPieces). Holes may overlap each other and reach outside `whole`.
[[nodiscard]] inline uint32_t Subtract(const Rect& whole, const Rect* holes, uint32_t hole_count,
                                       Rect* out, uint32_t capacity) noexcept {
	if (whole.Empty()) {
		return 0;
	}
	if (capacity > MaxPieces) {
		capacity = MaxPieces;
	}
	if (capacity == 0) {
		return UINT32_MAX;
	}
	std::array<Rect, MaxPieces> next;
	uint32_t                    count = 1;
	out[0]                            = whole;
	for (uint32_t h = 0; h < hole_count; h++) {
		const Rect hole = Intersect(holes[h], whole);
		if (hole.Empty()) {
			continue;
		}
		uint32_t n = 0;
		for (uint32_t i = 0; i < count; i++) {
			const Rect piece = out[i];
			const Rect cut   = Intersect(piece, hole);
			if (cut.Empty()) {
				if (n == capacity) {
					return UINT32_MAX;
				}
				next[n++] = piece;
				continue;
			}
			// Above and below the cut over the piece's width, then left and right beside it.
			const Rect parts[4] = {{piece.left, piece.top, piece.right, cut.top},
			                       {piece.left, cut.bottom, piece.right, piece.bottom},
			                       {piece.left, cut.top, cut.left, cut.bottom},
			                       {cut.right, cut.top, piece.right, cut.bottom}};
			for (const Rect& part: parts) {
				if (part.Empty()) {
					continue;
				}
				if (n == capacity) {
					return UINT32_MAX;
				}
				next[n++] = part;
			}
		}
		for (uint32_t i = 0; i < n; i++) {
			out[i] = next[i];
		}
		count = n;
	}
	return count;
}

// Epochs rendered in full after the cache was reset, the persistence proof failed, the layout
// changed (a rectangle appeared, vanished or moved) or skipping was aborted.
inline constexpr uint32_t HoldEpochs = 3;
// A view without draws for this many epochs gives up its slot (and with it its stagger index).
inline constexpr uint32_t ForgetEpochs = 120;

inline constexpr uint8_t NoPhase = 0xff;

struct View {
	Rect     rect;         // the pixels its draws can reach
	uint64_t key      = 0; // what else identifies it (viewport, depth state)
	uint64_t rendered = 0; // the last epoch all of whose draws ran; 0: what it holds is not known
	uint64_t seen     = 0; // the last epoch with a draw
	uint64_t pinned   = 0; // rendered in every epoch up to this one (see Pin)
	uint32_t draws    = 0; // this epoch: draws that arrived
	uint32_t skipped  = 0; // this epoch: of those, dropped
	uint32_t weight   = 0; // draws of the last epoch it had draws in
	uint8_t  phase    = NoPhase; // rendered when (epoch + phase) is a multiple of its rate
	uint8_t  phase_of = 0;       // the rate the phase was chosen for
	bool     used     = false;
	bool     large    = false; // takes the cascade rate
	bool     skip     = false; // this epoch: not due, keeps what it holds
	bool     partial  = false; // this epoch: a draw ran over kept content, or after dropped ones
};

struct EpochStats {
	uint32_t views         = 0; // views with a draw
	uint32_t skipped_views = 0; // of those, views all of whose draws were dropped
	uint32_t draws         = 0;
	uint32_t skipped_draws = 0;
	uint32_t pinned_views  = 0; // of `views`, rendered because a draw outside the view model reached them
	bool     vanished      = false; // a view of the epoch before had no draw in the closed one
};

// The views of one atlas. An epoch is the time between two whole-atlas clears by the title (one
// frame of the atlas). All of this runs on the thread that records the draws.
//
// A view is skipped in an epoch only if all of this holds when the epoch begins:
//  - no hold is running and the caller's persistence proof holds;
//  - its rate n is at least 2 and (epoch + its phase) is not a multiple of n. The phases stagger
//    the views: each view takes, once, the phase of its rate that carries the fewest draws so far,
//    so about 1/n of the atlas draws run in every epoch;
//  - it had draws in the previous epoch (the title still renders it);
//  - all of its draws ran in one of the last n - 1 epochs, into the same rectangle with the
//    same key, and since then no draw ran over its kept content;
//  - no draw that belongs to no view reached it in the closed epoch (Pin).
class ViewCache {
public:
	// Forgets every view; the next HoldEpochs epochs are rendered in full.
	void Reset() noexcept {
		m_views    = {};
		m_last     = 0;
		m_skipping = false;
		m_hold     = HoldEpochs;
	}

	[[nodiscard]] uint64_t Epoch() const noexcept { return m_epoch; }
	// A view is skipped in this epoch.
	[[nodiscard]] bool     Skipping() const noexcept { return m_skipping; }
	// The title's clear of this epoch has not been applied yet.
	[[nodiscard]] bool     ClearPending() const noexcept { return m_clear_pending; }
	[[nodiscard]] uint32_t Hold() const noexcept { return m_hold; }
	[[nodiscard]] const std::array<View, MaxViews>& Views() const noexcept { return m_views; }

	// The title cleared the whole atlas: closes the epoch, returns its counts and decides which
	// views the next one skips. proof: the atlas still holds what the closed epoch left in it.
	EpochStats BeginEpoch(uint32_t rate, uint32_t cascade, bool proof) noexcept {
		EpochStats     stats;
		const uint64_t closed   = m_epoch;
		bool           vanished = false;
		for (auto& view: m_views) {
			if (!view.used) {
				continue;
			}
			if (view.seen == closed && closed != 0) {
				stats.views++;
				stats.pinned_views  += view.pinned >= closed ? 1u : 0u;
				stats.draws         += view.draws;
				stats.skipped_draws += view.skipped;
				view.weight          = view.draws;
				if (view.partial) {
					view.rendered = 0;
				} else if (!view.skip) {
					view.rendered = closed;
				} else {
					stats.skipped_views++;
				}
			} else if (closed - view.seen > ForgetEpochs) {
				view = {};
				continue;
			} else if (view.seen + 1 == closed) {
				// The title stopped rendering it: the layout changed.
				vanished = true;
			}
			view.draws   = 0;
			view.skipped = 0;
			view.skip    = false;
			view.partial = false;
		}
		m_epoch         = closed + 1;
		m_clear_pending = true;
		m_skipping      = false;
		if (!proof) {
			for (auto& view: m_views) {
				view.rendered = 0;
			}
			m_hold = HoldEpochs;
			return stats;
		}
		if (vanished) {
			stats.vanished = true;
			m_hold         = HoldEpochs;
		}
		if (m_hold != 0) {
			m_hold--;
			return stats;
		}
		for (auto& view: m_views) {
			const uint32_t n = view.large ? cascade : rate;
			if (!view.used || n < 2 || n > MaxRate || view.seen != closed || view.rendered == 0) {
				continue;
			}
			if (view.phase == NoPhase || view.phase_of != n) {
				view.phase    = LightestPhase(n);
				view.phase_of = static_cast<uint8_t>(n);
			}
			if (m_epoch - view.rendered >= n || (m_epoch + view.phase) % n == 0 ||
			    view.pinned >= m_epoch) {
				continue;
			}
			view.skip  = true;
			m_skipping = true;
		}
		return stats;
	}

	[[nodiscard]] View* Find(const Rect& rect) noexcept {
		if (m_views[m_last].used && m_views[m_last].rect == rect) {
			return &m_views[m_last];
		}
		for (uint32_t i = 0; i < MaxViews; i++) {
			if (m_views[i].used && m_views[i].rect == rect) {
				m_last = i;
				return &m_views[i];
			}
		}
		return nullptr;
	}

	// Before the programs are looked up: the view the draw belongs to if that view keeps its
	// content this epoch, otherwise nullptr. Changes nothing.
	[[nodiscard]] View* SkipCandidate(const Rect& rect, uint64_t key) noexcept {
		if (!m_skipping) {
			return nullptr;
		}
		View* view = Find(rect);
		return view != nullptr && view->skip && view->key == key ? view : nullptr;
	}

	// A draw whose pixels are not provably inside one view's rectangle may write anywhere in
	// `rect`. Every view it can reach is rendered in the next epoch too, so a view such draws keep
	// reaching runs at the full rate. Returns how many of those views keep their content in this
	// epoch: the draw runs over it.
	uint32_t Pin(const Rect& rect) noexcept {
		uint32_t kept = 0;
		for (auto& view: m_views) {
			if (!view.used || !Overlap(view.rect, rect)) {
				continue;
			}
			view.pinned = m_epoch + 1;
			if (view.skip) {
				view.partial = true;
				kept++;
			}
		}
		return kept;
	}

	// The draw was dropped.
	void NoteSkipped(View& view) noexcept {
		view.seen = m_epoch;
		view.draws++;
		view.skipped++;
	}

	// A view draw is about to be recorded; adds the view if its rectangle is new (the layout
	// changed: the next HoldEpochs epochs are rendered in full; views that keep their content in
	// this epoch still do). nullptr: no free slot (the caller aborts and resets).
	// *moved: the new rectangle overlapped known views, which were removed.
	// clear[0 .. *clear_count): rectangles of removed views that kept their content this epoch, to
	// be cleared before the draw (the whole clear did not cover them). `clear` has room for
	// MaxViews rectangles.
	// pin: the draw is one that is never dropped (see Pin); its view is rendered in the next epoch.
	[[nodiscard]] View* NoteDraw(const Rect& rect, uint64_t key, bool large, bool* moved,
	                             Rect* clear, uint32_t* clear_count, bool pin = false) noexcept {
		*moved       = false;
		*clear_count = 0;
		View* view   = Find(rect);
		if (view == nullptr) {
			for (auto& other: m_views) {
				if (!other.used || !Overlap(other.rect, rect)) {
					continue;
				}
				if (other.skip && !m_clear_pending) {
					clear[(*clear_count)++] = other.rect;
				}
				other  = {};
				*moved = true;
			}
			if (*moved) {
				m_hold     = HoldEpochs;
				m_skipping = false;
				for (const auto& other: m_views) {
					m_skipping = m_skipping || (other.used && other.skip);
				}
			}
			for (uint32_t i = 0; i < MaxViews && view == nullptr; i++) {
				if (!m_views[i].used) {
					view   = &m_views[i];
					m_last = i;
				}
			}
			if (view == nullptr) {
				// No free slot: the view the title left longest ago gives up its own. A view without
				// a draw in this epoch and the one before is never one that keeps its content.
				for (uint32_t i = 0; i < MaxViews; i++) {
					if (m_views[i].seen + 1 < m_epoch &&
					    (view == nullptr || m_views[i].seen < view->seen)) {
						view   = &m_views[i];
						m_last = i;
					}
				}
			}
			if (view == nullptr) {
				return nullptr;
			}
			*view       = {};
			view->used  = true;
			view->rect  = rect;
			view->key   = key;
			view->large = large;
			// A rectangle the atlas did not have: the layout changed.
			m_hold = HoldEpochs;
		}
		if (view->skip || view->key != key) {
			// Over kept content, or not the view that was rendered there: not complete.
			view->partial = true;
			view->key     = key;
		}
		if (pin) {
			view->pinned = m_epoch + 1;
		}
		view->large = large;
		view->seen  = m_epoch;
		view->draws++;
		return view;
	}

	// The title's clear is applied now. -1: clear the whole atlas as the title asked (no view is
	// skipped). Otherwise out[0 .. result) are the rectangles to clear instead: `whole` without
	// the skipped views. When they do not fit, skipping is aborted and the result is -1.
	[[nodiscard]] int32_t TakeClear(const Rect& whole, Rect* out, uint32_t capacity) noexcept {
		m_clear_pending = false;
		if (!m_skipping) {
			return -1;
		}
		std::array<Rect, MaxViews> holes;
		uint32_t                   hole_count = 0;
		for (const auto& view: m_views) {
			if (view.used && view.skip) {
				holes[hole_count++] = view.rect;
			}
		}
		const uint32_t count = Subtract(whole, holes.data(), hole_count, out, capacity);
		if (count == UINT32_MAX) {
			(void)Abort();
			return -1;
		}
		return static_cast<int32_t>(count);
	}

	// Nothing more is skipped in this epoch and the next HoldEpochs epochs are rendered in full.
	// Returns the number of views that already had draws dropped: for this epoch they miss them.
	uint32_t Abort() noexcept {
		uint32_t lost = 0;
		for (auto& view: m_views) {
			if (view.used && view.skip) {
				view.skip    = false;
				view.partial = true;
				lost        += view.skipped != 0 ? 1u : 0u;
			}
		}
		m_skipping = false;
		m_hold     = HoldEpochs;
		return lost;
	}

private:
	// The phase of rate n that carries the fewest draws among the views that have a phase of
	// that rate.
	[[nodiscard]] uint8_t LightestPhase(uint32_t n) const noexcept {
		std::array<uint64_t, MaxRate> load {};
		for (const auto& view: m_views) {
			if (view.used && view.phase != NoPhase && view.phase_of == n && view.phase < n) {
				load[view.phase] += view.weight != 0 ? view.weight : 1u;
			}
		}
		uint32_t best = 0;
		for (uint32_t phase = 1; phase < n; phase++) {
			if (load[phase] < load[best]) {
				best = phase;
			}
		}
		return static_cast<uint8_t>(best);
	}

	std::array<View, MaxViews> m_views {};
	uint64_t                   m_epoch         = 0;
	uint32_t                   m_last          = 0;
	uint32_t                   m_hold          = HoldEpochs;
	bool                       m_skipping      = false;
	bool                       m_clear_pending = false;
};

} // namespace Common::ShadowRate

#endif // KYTY_COMMON_SHADOW_RATE_H_
