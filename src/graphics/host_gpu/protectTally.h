#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PROTECTTALLY_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PROTECTTALLY_H_

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

// The page tracker's protection calls made by the calling thread (2026-12-24, package W3). The
// plain sums are kept on every thread: a caller reads them before and after a stretch of its own
// work (BufferCache::SynchronizeBda does). `report` marks the command processor's thread, whose
// calls also go to Common::DebugCounters; `timed` (KYTY_FAULT_STATS=1) adds two clock reads per
// call there. Header-only: the kernel's address space counts `host` without linking the tracker.
struct ProtectTally {
	uint64_t calls   = 0; // PageManager protection calls.
	uint64_t pages   = 0; // Tracker pages they covered.
	uint64_t tighten = 0; // ... of the calls, those to read-only or no-access.
	uint64_t host    = 0; // Host protection calls they became: one per guest mapping crossed.
	uint64_t ns      = 0; // Time inside them, when `timed`.
	bool     report  = false;
	bool     timed   = false;
};

inline thread_local ProtectTally t_protect_tally;

// KYTY_FAULT_STATS=1, read once: per-call timing of the command processor's protection calls, the
// replay of the per-range BDA walk beside the batched one, and the "bda-protect-stats:" line.
[[nodiscard]] inline bool FaultStatsEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_FAULT_STATS");
		return value != nullptr && value[0] == '1' && value[1] == 0;
	}();
	return enabled;
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PROTECTTALLY_H_
