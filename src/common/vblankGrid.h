#ifndef KYTY_COMMON_VBLANKGRID_H_
#define KYTY_COMMON_VBLANKGRID_H_

// KYTY_VBLANK_FINE, KYTY_VBLANK_FLIP0 and KYTY_FLIP_ON_READY: when a ready flip may be presented.
// This header holds the parts without a thread, a clock or a lock (tests/CommonTests.cpp); the
// present thread in src/graphics/presentation/videoOut.cpp uses them.
//
// The present thread ticks once per vblank period. A tick counts the vblank, sends the vblank
// events and presents at most one ready flip. With flip rate 0 a flip may go out at every vblank,
// so a frame that became ready just after a tick waits almost a whole period, and the title, which
// starts its next frame at the flip event, waits with it.
//
// With flip rate R above 0 a flip is due once R + 1 vblanks have been counted since the last
// flip, so a frame that needs a little more than R + 1 periods is presented a whole period later
// (flip rate 1 on 120 Hz: a frame of 20..22 ms is shown every 25 ms).
//
// KYTY_VBLANK_FINE=<Hz>[,ab]
//   At every flip rate each vblank period is divided into Divisor(Hz, vblank frequency) equal
//   parts and the present thread also ticks at the inner boundaries. Such a fine tick only
//   presents a ready flip. The vblank count, the vblank events and their times are those of the
//   vblank frequency, as without the switch. What changes is the instant of a flip:
//     flip rate 0   the next tick of the fine grid (as KYTY_VBLANK_FLIP0);
//     flip rate R   the first tick of the fine grid that is at least R + 1 vblank periods after
//                   the last flip (FlipDue). The least distance between two flips is the one of
//                   the vblank-count rule, R + 1 periods, so a phase is never faster than its
//                   flip rate allows: flip rate 1 on 120 Hz stays at 60 flips a second at most.
//   ,ab   only while AbSwitch bit FLIP0_AB_BIT is set (the bit is in the default mask).
//   With KYTY_VBLANK_FLIP0 set as well, that switch acts whenever this one does not (its bit
//   clear, or a frequency that does not divide the period).
// KYTY_VBLANK_FLIP0=<Hz>[,ab][,events]   (KYTY_VBLANK_FINE confined to flip rate 0)
//   While every open port has flip rate 0 (asked for by the title and applied), each vblank period
//   is divided into Divisor(Hz, vblank frequency) equal parts and the present thread also ticks at
//   the inner boundaries. Such a fine tick only presents a ready flip: the vblank count, the vblank
//   events and their times are those of the vblank frequency, in every phase. With a flip rate
//   above 0 there are no fine ticks at all.
//   ,events  the fine ticks are whole vblank ticks instead (count and events at the fine rate
//            while the flip rate is 0): what KYTY_VBLANK_ALT does, confined to flip rate 0.
//   ,ab      only while AbSwitch bit FLIP0_AB_BIT is set. The bit is in the default mask, so
//            without KYTY_AB_TRIAL, KYTY_AB_FILE or KYTY_AB this form is on.
// KYTY_FLIP_ON_READY=1|ab
//   While every open port has flip rate 0, the present thread is woken when a flip becomes ready
//   and presents it at once, between two ticks, unless the last flip was presented less than one
//   vblank period before (OnReadyDue). The ticks stay where they are; the present thread stays the
//   only caller of FlipQueue::Flip and of the presenter. ab: while bit ON_READY_AB_BIT is set
//   (also in the default mask).
// KYTY_FLIP_EVENT_EARLY=1|ab[,<flips>]
//   What the title is told about a flip, not when the flip is presented. Without the switch the
//   flip event, the flip status (count, flip argument, current buffer, process times) and the
//   pending counts change when the flip is presented, after the GPU finished its frame. With it,
//   while every open port has flip rate 0, they change when the command processor requests an
//   end-of-pipe flip (right after the copy of the display buffer into the presenter's frame is
//   recorded), so a title that starts its next frame at the flip event no longer waits for the
//   GPU. The present itself stays where it is, in the order of the requests.
//   <flips> (1..4, default 2): the flips of a port that may be in flight (requested and not yet
//   presented), the new one included. The command processor waits at the flip packet while the
//   port has that many (EarlySlotFree); 2 is what the wait packet's rule allows with AbSwitch
//   FLIP_RUNAHEAD. A flip is told at its request only if every older flip of its port has been
//   told (EarlyTellAtRequest), so counts, arguments and events keep the order of the requests
//   through every change of the switch, its bit and the flip rate. CPU flips
//   (VideoOutSubmitFlip) and ports with a flip master or slaves are told at the present.
//   ab: while bit EARLY_AB_BIT is set (in the default mask).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Common::VblankGrid {

// The range of every vblank frequency setting.
inline constexpr uint32_t MIN_HZ = 30;
// Of the configured frequency (as before).
inline constexpr uint32_t MAX_CONFIG_HZ = 360;
// Of KYTY_VBLANK_ALT, KYTY_VBLANK_FINE and KYTY_VBLANK_FLIP0.
inline constexpr uint32_t MAX_HZ = 480;

// AbSwitch bits 15 (BDA_SYNC_WRITE_RANGES) and 58 (BDA_SYNC_ALL_WRITES): both are in the default
// mask and neither has a reader left. Bit 15 carries KYTY_VBLANK_FINE=..,ab and
// KYTY_VBLANK_FLIP0=..,ab: one grid switch, two forms.
inline constexpr uint32_t FLIP0_AB_BIT    = 15;
inline constexpr uint32_t ON_READY_AB_BIT = 58;
// KYTY_FLIP_EVENT_EARLY=ab shares bit 15 with the ",ab" forms of the two grid switches (no bit
// without a reader is left): not both as `ab` in one run, the fixed forms do not read the bit.
inline constexpr uint32_t EARLY_AB_BIT = 15;

struct Flip0 {
	uint32_t hz     = 0; // 0: off.
	bool     ab     = false;
	bool     events = false;
	bool     bad    = false; // The value was not understood: off.
};

// "<Hz>", then ",ab" and ",events" in any order. Hz is clamped to MIN_HZ..MAX_HZ; 0 is off.
[[nodiscard]] inline Flip0 ParseFlip0(const char* value) noexcept {
	Flip0 result;
	if (value == nullptr || *value == '\0') {
		return result;
	}
	char*               end = nullptr;
	const unsigned long hz  = std::strtoul(value, &end, 10);
	if (end == value || *value < '0' || *value > '9') {
		result.bad = true;
		return result;
	}
	while (*end != '\0') {
		if (std::strncmp(end, ",ab", 3) == 0 && (end[3] == '\0' || end[3] == ',')) {
			result.ab = true;
			end += 3;
		} else if (std::strncmp(end, ",events", 7) == 0 && (end[7] == '\0' || end[7] == ',')) {
			result.events = true;
			end += 7;
		} else {
			return Flip0 {.bad = true};
		}
	}
	if (hz == 0) {
		return {}; // "0": off, like an unset value.
	}
	result.hz = static_cast<uint32_t>(std::clamp<unsigned long>(hz, MIN_HZ, MAX_HZ));
	return result;
}

struct Fine {
	uint32_t hz  = 0; // 0: off.
	bool     ab  = false;
	bool     bad = false; // The value was not understood: off.
};

// "<Hz>" or "<Hz>,ab", Hz as in ParseFlip0. There is no ",events" form: the vblanks stay as they
// are at every flip rate.
[[nodiscard]] inline Fine ParseFine(const char* value) noexcept {
	const Flip0 parsed = ParseFlip0(value);
	if (parsed.bad || parsed.events) {
		return Fine {.bad = true};
	}
	return {parsed.hz, parsed.ab, false};
}

enum class OnReady : uint8_t { Off, On, Ab, Bad };

// Unset, "" and "0": off. "1": on. "ab": by the bit.
[[nodiscard]] inline OnReady ParseOnReady(const char* value) noexcept {
	if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0) {
		return OnReady::Off;
	}
	if (std::strcmp(value, "1") == 0) {
		return OnReady::On;
	}
	return std::strcmp(value, "ab") == 0 ? OnReady::Ab : OnReady::Bad;
}

// Ticks per vblank period: whole, so that the vblank ticks keep their times. 240 on 120 is 2,
// 480 on 120 is 4, 300 on 120 is 2; a frequency at or below the vblank frequency is 1 (no change).
[[nodiscard]] constexpr uint32_t Divisor(uint32_t hz, uint32_t vblank_hz) noexcept {
	return vblank_hz == 0 || hz <= vblank_hz ? 1 : std::min(hz, MAX_HZ) / vblank_hz;
}

struct Tick {
	std::chrono::nanoseconds wait;   // From the tick that just ran to the next one.
	bool                     vblank; // The next one is a vblank tick.
};

// The schedule of the present thread's ticks. Next() is called once after every tick with the
// vblank period and the divisor in force at that moment; both may change from call to call.
//  - Divisor 1 always gives {period, vblank}: the schedule without this class.
//  - While the period stays the same, two vblank ticks are exactly one period apart whatever the
//    divisor does between them: a period that began divided ends at its own time when the
//    divisor falls back to 1 (no long tick, no vblank made up or left out), and a divisor that
//    rises takes effect at once for the rest of the period.
//  - A shorter period (KYTY_VBLANK_ALT switching) cuts the time left to the next vblank tick to
//    that period.
class Grid {
public:
	[[nodiscard]] Tick Next(std::chrono::nanoseconds period, uint32_t divisor) noexcept {
		if (m_to_vblank.count() <= 0) {
			m_to_vblank = period; // The tick that just ran was a vblank tick.
		}
		m_to_vblank     = std::min(m_to_vblank, period);
		const auto fine = period / std::max<uint32_t>(divisor, 1);
		// The last part of a period takes what is left, so the parts add up to the period.
		const auto wait = m_to_vblank <= fine + fine / 2 ? m_to_vblank : fine;
		m_to_vblank -= wait;
		return {wait, m_to_vblank.count() == 0};
	}

private:
	std::chrono::nanoseconds m_to_vblank {0};
};

// Whether a ready flip of a port with this flip rate may be presented at the tick in progress.
//   Without KYTY_VBLANK_FINE (`fine` false): the rule as it was, flip_rate + 1 vblanks counted
//   since the last flip.
//   With it: flip_rate + 1 vblank periods on the present thread's schedule since the tick of the
//   last flip (`grid_since_flip`: the sum of the waits Grid::Next gave between the two ticks, not
//   a clock reading, so a tick that runs a little late or early changes nothing). The parts of a
//   divided period add up to the period, so a flip two periods' worth of fine ticks after the
//   last one is exactly due.
// Both marks are kept at every flip whichever rule is in force, so the rule may change between
// any two flips: the distance between them is never less than flip_rate + 1 periods either way
// (tests/CommonTests.cpp VblankGrid.TheFlipRateCapHolds...).
[[nodiscard]] constexpr bool FlipDue(uint64_t flip_rate, uint64_t vblanks_since_flip, bool fine,
                                     std::chrono::nanoseconds grid_since_flip,
                                     std::chrono::nanoseconds period) noexcept {
	const uint64_t interval = flip_rate + 1;
	if (interval <= 1) {
		return true;
	}
	if (fine) {
		return grid_since_flip.count() >= 0 && static_cast<uint64_t>(grid_since_flip.count()) >=
		                                           interval * static_cast<uint64_t>(period.count());
	}
	return vblanks_since_flip >= interval;
}

// KYTY_FLIP_ON_READY: a flip that became ready between two ticks goes out at once only if the last
// flip was presented at least one vblank period before; otherwise it waits for the next tick, as
// it does without the switch. So a wake never adds a second flip to a vblank period.
[[nodiscard]] constexpr bool OnReadyDue(std::chrono::nanoseconds since_last_flip,
                                        std::chrono::nanoseconds period) noexcept {
	return since_last_flip >= period;
}

// KYTY_FLIP_EVENT_EARLY.
inline constexpr uint32_t EARLY_FLIPS_DEFAULT = 2;
inline constexpr uint32_t EARLY_FLIPS_MAX     = 4;

struct EarlyEvent {
	bool     on    = false;
	bool     ab    = false; // Only while AbSwitch bit EARLY_AB_BIT is set.
	uint32_t flips = EARLY_FLIPS_DEFAULT;
	bool     bad   = false; // The value was not understood: off.
};

// Unset, "" and "0": off. "1" or "ab", then optionally ",<flips>" with flips in
// 1..EARLY_FLIPS_MAX.
[[nodiscard]] inline EarlyEvent ParseEarlyEvent(const char* value) noexcept {
	EarlyEvent result;
	if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0) {
		return result;
	}
	const char* rest = nullptr;
	if (value[0] == '1') {
		rest = value + 1;
	} else if (std::strncmp(value, "ab", 2) == 0) {
		result.ab = true;
		rest      = value + 2;
	} else {
		return EarlyEvent {.bad = true};
	}
	if (*rest == ',') {
		if (rest[1] < '1' || rest[1] > static_cast<char>('0' + EARLY_FLIPS_MAX) ||
		    rest[2] != '\0') {
			return EarlyEvent {.bad = true};
		}
		result.flips = static_cast<uint32_t>(rest[1] - '0');
	} else if (*rest != '\0') {
		return EarlyEvent {.bad = true};
	}
	result.on = true;
	return result;
}

// Whether the command processor may request one more flip of a port that has `in_flight`
// prepared flips not yet presented. False: it waits at the flip packet for a present.
[[nodiscard]] constexpr bool EarlySlotFree(uint32_t in_flight, uint32_t flips) noexcept {
	return in_flight < flips;
}

// Whether a flip is told to the title at its request.
//   active        the switch acts: it is on, its bit is set and every open port has flip rate 0
//   gpu_eop       the request is an end-of-pipe flip (not VideoOutSubmitFlip)
//   synchronized  the port has a flip master or slaves
//   untold_older  requests of the port made before this one that are still to be told (at their
//                 present): telling this one now would put it before them
[[nodiscard]] constexpr bool EarlyTellAtRequest(bool active, bool gpu_eop, bool synchronized,
                                                uint32_t untold_older) noexcept {
	return active && gpu_eop && !synchronized && untold_older == 0;
}

} // namespace Common::VblankGrid

#endif // KYTY_COMMON_VBLANKGRID_H_
