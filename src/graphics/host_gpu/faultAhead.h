#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_FAULTAHEAD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_FAULTAHEAD_H_

#include "common/abSwitch.h"
#include "graphics/host_gpu/faultRecord.h"
#include "graphics/host_gpu/regionManager.h"

#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>

// Fault-ahead (combat-60 package "faults", D3). A guest write fault on GPU-tracked memory marks
// its page CPU-dirty and makes it writable with one protection call; the guest's job threads take
// 1,580-1,840 such faults per flip in a UFC 6 fight. With fault-ahead the fault also marks the
// clean pages around it and makes the whole run writable with the same call, so the writes that
// follow into the neighbours do not fault. The price is that every marked page is uploaded and
// protected again at the next synchronization whether or not it was written.
//
//   KYTY_FAULT_AHEAD_KB=<0|8|16|32|64|...>  window in KiB, rounded down to a power of two of 4 KiB
//                                           pages, at most one tracker region. 0, 4 or unset: off.
//   KYTY_FAULT_AHEAD_SHAPE=window|run|below which neighbours join (FaultAheadPolicy::Shape);
//                                           default window.
//   KYTY_FAULT_AHEAD_AB=1                   the window is active only while AbSwitch bit AB_BIT
//                                           is set (off in the default mask).
//   KYTY_FAULT_AHEAD_VERIFY=<1|2>           BufferCache compares pages with their last upload at
//                                           every BDA synchronization and exits on a difference
//                                           (FaultAheadVerify in bufferCache.cpp). 2 also samples
//                                           pages that were not marked ahead, and works with
//                                           fault-ahead off as a control.
//
// The rules that make marking ahead correct are at RegionManager::MarkWriteFault.
namespace Libs::Graphics::FaultAhead {

// The A/B carrier. DROP_SELECTED_STORES is read in one place, ResourceTracking.cpp, on a path
// that ends the emulator when the bit is off (a store through a buffer descriptor that is not a
// runtime value): a run that survives with the bit off never reached the read, so the bit's own
// function did nothing in it. If it ever acts, the shader recompiler prints "dropped (AbSwitch
// DROP_SELECTED_STORES)".
inline constexpr uint32_t AB_BIT = Common::AbSwitch::DROP_SELECTED_STORES;

namespace Detail {
// The one word the fault path tests: nonzero when a window is configured or KYTY_FAULT_RECORD
// records. 0 until Initialize, and for good when both are off.
inline std::atomic<uint32_t> g_slow {0};
// The configured window in pages; 0 when fault-ahead is off.
inline std::atomic<uint32_t> g_pages {0};
inline std::atomic<uint8_t>  g_shape {0};
inline std::atomic<bool>     g_ab {false};
inline std::atomic<uint32_t> g_verify {0};
} // namespace Detail

// For tests; Initialize reads the same from the environment. pages <= 1 turns fault-ahead off.
inline void Configure(uint32_t pages, FaultAheadPolicy::Shape shape, bool ab, uint32_t verify) noexcept {
	pages = pages <= 1 ? 0 : std::min<uint32_t>(std::bit_floor(pages), TRACKER_REGION_PAGES);
	Detail::g_shape.store(static_cast<uint8_t>(shape), std::memory_order_relaxed);
	Detail::g_ab.store(ab, std::memory_order_relaxed);
	Detail::g_verify.store(verify, std::memory_order_relaxed);
	Detail::g_pages.store(pages, std::memory_order_relaxed);
	Detail::g_slow.store(pages != 0 || FaultRecord::On() ? 1 : 0, std::memory_order_relaxed);
}

// Reads the environment. Called when a RenderContext is made, before any fault can reach it.
inline void Initialize() noexcept {
	FaultRecord::Initialize(); // KYTY_FAULT_RECORD.
	uint32_t pages = 0;
	if (const char* text = std::getenv("KYTY_FAULT_AHEAD_KB"); text != nullptr) {
		const auto kb = std::strtoull(text, nullptr, 10);
		pages         = static_cast<uint32_t>(std::min<uint64_t>(kb / (TRACKER_PAGE_SIZE / 1024u),
		                                                         TRACKER_REGION_PAGES));
	}
	auto shape = FaultAheadPolicy::Shape::Window;
	if (const char* text = std::getenv("KYTY_FAULT_AHEAD_SHAPE"); text != nullptr) {
		if (std::strcmp(text, "run") == 0) {
			shape = FaultAheadPolicy::Shape::Run;
		} else if (std::strcmp(text, "below") == 0) {
			shape = FaultAheadPolicy::Shape::Below;
		}
	}
	const char* ab     = std::getenv("KYTY_FAULT_AHEAD_AB");
	const char* verify = std::getenv("KYTY_FAULT_AHEAD_VERIFY");
	Configure(pages, shape, ab != nullptr && std::strcmp(ab, "1") == 0,
	          verify != nullptr ? static_cast<uint32_t>(std::strtoul(verify, nullptr, 10)) : 0);
}

// Whether a write fault leaves the old path at all: with fault-ahead and the recording off this
// is one load and one predictable branch, and the old InvalidateMemory call follows.
[[nodiscard]] inline bool SlowPath() noexcept {
	return Detail::g_slow.load(std::memory_order_relaxed) != 0;
}

// The window in pages when a write fault should mark ahead now, else 0.
[[nodiscard]] inline uint32_t ActivePages() noexcept {
	const auto pages = Detail::g_pages.load(std::memory_order_relaxed);
	if (pages == 0) {
		return 0;
	}
	if (Detail::g_ab.load(std::memory_order_relaxed) && !Common::AbSwitch::Enabled(AB_BIT)) {
		return 0;
	}
	return pages;
}

[[nodiscard]] inline FaultAheadPolicy::Shape Shape() noexcept {
	return static_cast<FaultAheadPolicy::Shape>(Detail::g_shape.load(std::memory_order_relaxed));
}

[[nodiscard]] inline uint32_t ConfiguredPages() noexcept {
	return Detail::g_pages.load(std::memory_order_relaxed);
}

[[nodiscard]] inline bool UsesAbSwitch() noexcept {
	return Detail::g_ab.load(std::memory_order_relaxed);
}

[[nodiscard]] inline uint32_t Verify() noexcept {
	return Detail::g_verify.load(std::memory_order_relaxed);
}

[[nodiscard]] inline const char* ShapeName(FaultAheadPolicy::Shape shape) noexcept {
	switch (shape) {
		case FaultAheadPolicy::Shape::Run: return "run";
		case FaultAheadPolicy::Shape::Below: return "below";
		default: return "window";
	}
}

} // namespace Libs::Graphics::FaultAhead

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_FAULTAHEAD_H_
