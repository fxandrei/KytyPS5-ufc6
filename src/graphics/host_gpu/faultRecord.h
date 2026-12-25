#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_FAULTRECORD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_FAULTRECORD_H_

#include "common/common.h"
#include "common/debugCounters.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#endif

// KYTY_FAULT_RECORD=<file> (combat-60 package "faults", diagnostic): the sequence of guest write
// faults on GPU-tracked memory and of BDA synchronizations, for replay outside the emulator
// (handoff/2026-12-23/combat-60/pkg-faults/tools/fault_replay.py: how many faults a window of
// 16 / 32 / 64 / 128 KiB, the sequential rule or a learned order would have removed, and what they
// would have uploaded in excess). Works with fault-ahead off (the recording to replay) and on.
//
// The file is a sequence of 32-byte little-endian entries; the first is the header.
//   fault:  ns | address of the faulting page + flags in bits 0-11 | mask | thread id | rip
//           mask: bit i set = page i of the aligned 128 KiB window that holds the fault could
//           have joined a fault-ahead run when the fault arrived (clean, watched by the tracker
//           alone, inside the GPU mapping); RegionManager::WindowMask.
//           flags: 1 the page was GPU-dirty (the fault flushes it), 2 it was CPU-dirty already
//           (the fault is another watcher's), 4 no tracker region, 8 fault-ahead was active,
//           bits 4-10 the pages fault-ahead marked beyond the faulting one (at most 127).
//   sync:   ns at its end | its duration in ns << 12, + flag 0x800 | pages the synchronization
//           uploaded | flips so far | draws so far
// Unset: nothing is allocated, opened or printed; the fault path does not test it separately
// (FaultAhead::SlowPath covers it).
namespace Libs::Graphics::FaultRecord {

struct Entry {
	uint64_t ns      = 0;
	uint64_t address = 0;
	uint32_t mask    = 0;
	uint32_t value   = 0;
	uint64_t extra   = 0;
};
static_assert(sizeof(Entry) == 32);

inline constexpr uint64_t FLAG_GPU_DIRTY = 1;
inline constexpr uint64_t FLAG_CPU_DIRTY = 2;
inline constexpr uint64_t FLAG_NO_REGION = 4;
inline constexpr uint64_t FLAG_AHEAD     = 8;
inline constexpr uint64_t FLAG_SYNC      = 0x800;
inline constexpr size_t   MAX_PENDING    = 4u << 20u; // Entries kept between two synchronizations.
inline constexpr uint64_t MAX_ENTRIES    = 48u << 20u; // 1.5 GiB of file; then the recording ends.

namespace Detail {
inline std::atomic<bool>     g_on {false};
inline std::mutex            g_mutex; // Fault handlers on guest threads append.
inline std::vector<Entry>    g_pending;
inline std::FILE*            g_file    = nullptr;
inline uint64_t              g_dropped = 0;
inline uint64_t              g_flushed_ns = 0; // The GPU thread's.
inline uint64_t              g_entries    = 0; // The GPU thread's.

[[nodiscard]] inline uint64_t Now() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}
} // namespace Detail

[[nodiscard]] inline bool On() noexcept {
	return Detail::g_on.load(std::memory_order_relaxed);
}

// Reads KYTY_FAULT_RECORD once per process.
inline void Initialize() {
	static const bool opened = [] {
		const char* path = std::getenv("KYTY_FAULT_RECORD");
		if (path == nullptr || *path == '\0') {
			return false;
		}
		Detail::g_file = std::fopen(path, "wb");
		if (Detail::g_file == nullptr) {
			std::printf("fault-record: could not open %s; nothing is recorded\n", path);
			std::fflush(stdout);
			return false;
		}
		Entry header;
		std::memcpy(&header.ns, "KYTYFLT1", 8);
		header.address = sizeof(Entry);
		header.mask    = 32;   // Pages of the mask window.
		header.value   = 4096; // Bytes per page.
		header.extra   = Detail::Now();
		std::fwrite(&header, sizeof(header), 1, Detail::g_file);
		Detail::g_pending.reserve(1u << 16u);
		Detail::g_on.store(true, std::memory_order_release);
		std::printf("fault-record: on, file=%s entry_bytes=%zu\n", path, sizeof(Entry));
		std::fflush(stdout);
		return true;
	}();
	(void)opened;
}

// Any thread, from the write-fault path.
inline void Fault(uint64_t address, uint64_t flags, uint32_t mask, uint64_t rip) {
	Entry entry;
	entry.ns      = Detail::Now();
	entry.address = (address & ~uint64_t {0xfff}) | (flags & 0xfff);
	entry.mask    = mask;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	entry.value = GetCurrentThreadId();
#endif
	entry.extra = rip;
	std::lock_guard lock(Detail::g_mutex);
	if (Detail::g_pending.size() < MAX_PENDING) {
		Detail::g_pending.push_back(entry);
	} else {
		Detail::g_dropped++;
	}
}

// The GPU thread, at the end of BufferCache::SynchronizeBda (begin_ns: Detail::Now() before it
// took its queue): the marker, then everything pending goes to the file.
inline void Sync(uint64_t uploaded_pages, uint64_t begin_ns) {
	using Common::DebugCounters::Counter;
	Entry marker;
	marker.ns      = Detail::Now();
	marker.address = (marker.ns - begin_ns) << 12u | FLAG_SYNC;
	marker.mask  = static_cast<uint32_t>(std::min<uint64_t>(uploaded_pages, UINT32_MAX));
	marker.value = static_cast<uint32_t>(Common::DebugCounters::Get(Counter::FlipsRequested));
	marker.extra = Common::DebugCounters::Get(Counter::Draws);
	static std::vector<Entry> writing;
	writing.clear();
	{
		std::lock_guard lock(Detail::g_mutex);
		Detail::g_pending.push_back(marker);
		writing.swap(Detail::g_pending);
	}
	std::fwrite(writing.data(), sizeof(Entry), writing.size(), Detail::g_file);
	Detail::g_entries += writing.size();
	if (marker.ns - Detail::g_flushed_ns >= 1000000000ull) {
		std::fflush(Detail::g_file); // Once a second: the emulator may end without closing it.
		Detail::g_flushed_ns = marker.ns;
	}
	if (Detail::g_entries >= MAX_ENTRIES) {
		// The fault path keeps its slow-path test set; it costs a load of g_on per fault from here.
		Detail::g_on.store(false, std::memory_order_release);
		std::fflush(Detail::g_file);
		std::printf("fault-record: %llu entries written, the recording ends here\n",
		            static_cast<unsigned long long>(Detail::g_entries));
		std::fflush(stdout);
	}
}

// For tests and at the end of a run.
inline void Flush() {
	if (On()) {
		std::lock_guard lock(Detail::g_mutex);
		std::fwrite(Detail::g_pending.data(), sizeof(Entry), Detail::g_pending.size(), Detail::g_file);
		Detail::g_pending.clear();
		std::fflush(Detail::g_file);
	}
}

} // namespace Libs::Graphics::FaultRecord

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_FAULTRECORD_H_
