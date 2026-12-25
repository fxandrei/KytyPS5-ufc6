#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <array>
#include <memory>
#include <span>

namespace Libs::Graphics {

enum class PageFaultAccess { Read, Write, Execute };

// KYTY_BDA_PROTECT_BATCH (2026-12-24, package W3): PageManager::WatchWritesBatched.
// One piece of a batched write-watch pass: pages [first, last) of the region. Pieces are ascending
// and share no page. Pieces of one `group` lie in one GPU-mapped range: only they may share a
// protection call, so a call never covers a page outside the mapping its pieces are in.
// No default member initializers: RegionManager::TakeCpuDirtyBatched keeps an array of 1,024 on
// its stack per region pass and fills only the pieces it has.
struct WatchSpan {
	uint16_t first;
	uint16_t last;
	uint32_t group;
};

struct WatchBatchOptions {
	// Pages a call may bridge between a changed page of one piece and the next changed page of
	// another piece (pages that already have the call's protection; the unchanged tail of the
	// first piece counts). Between two changed pages of one piece a call bridges any number, as
	// the per-piece walk does. 0: only changed pages that touch share a call across pieces.
	uint32_t max_gap = UINT32_MAX;
	// Replay the per-piece version on a copy of the page states and compare (WatchBatchReport).
	bool verify = false;
	// Replay the per-piece version only to count its calls.
	bool replay = false;
	// With verify or replay: also count the calls of the batched version at each of GAP_LIMITS.
	bool gap_table = false;
	// With replay: make no call and change no page, only count what the batched pass would do
	// (WatchBatchReport::calls, pages, host, merged). KYTY_FAULT_STATS=1 with the switch off.
	bool dry_run = false;
	// With verify or replay: also count the host protection calls of the replayed and simulated
	// calls (one per guest mapping a call crosses; the calls made are counted either way).
	bool count_host = false;
	// Tests and the negative control of the verify mode: RegionManager::TakeCpuDirtyBatched hands
	// the page manager a wrong mask. 1: one page that is not taken; 2: one taken page left out.
	uint8_t inject = 0;
};

struct WatchBatchReport {
	static constexpr std::array<uint32_t, 6> GAP_LIMITS {0, 4, 16, 64, 256, UINT32_MAX};

	uint32_t calls       = 0; // Protection calls made (dry_run: that would be), their pages,
	uint32_t pages       = 0; // and the host calls they became.
	uint32_t host        = 0;
	uint32_t merged      = 0; // Calls saved: a run went on into another piece. piece_calls - calls.
	uint32_t edge_pages  = 0; // Pages whose protection changed.
	uint32_t piece_calls = 0; // The per-piece version's (verify or replay).
	uint32_t piece_pages = 0;
	uint32_t piece_host  = 0; // (count_host)
	uint32_t injected    = 0; // Passes whose mask WatchBatchOptions::inject changed.
	std::array<uint32_t, GAP_LIMITS.size()> gap_calls {};
	std::array<uint32_t, GAP_LIMITS.size()> gap_pages {};
	std::array<uint32_t, GAP_LIMITS.size()> gap_host {};
	bool                                    verified = false;
	// The first difference the verify mode found; empty when there was none.
	char mismatch[192] {};
};

// Where generated code finds whether a page faults on reads (it has an access watcher): the byte
// at regions[address >> region_shift] + pages_offset +
// (((address >> page_shift) & page_mask) * page_stride),
// tested with access_mask, when the region pointer is not null and the index is in range.
// Code reads `regions` when it runs: it is null until a PageManager exists.
// The lookup has a cache line of its own (integrated build 11). The SRT walkers read `regions` at
// every page they look up; in the image of build 9 the object shared its line with
// g_page_protect_calls and g_page_protect_bytes, which every thread that changes a page
// protection writes, so each such call of another thread took the line from the reader.
struct alignas(64) PageAccessLookup {
	const void* volatile regions = nullptr;
	uint64_t region_count        = 0;
	uint32_t region_shift        = 0;
	uint32_t page_shift          = 0;
	uint32_t page_mask           = 0;
	uint32_t pages_offset        = 0;
	uint32_t page_stride         = 1;
	uint8_t  access_mask         = 0;
};

class PageManager final {
public:
	PageManager();
	// The owner must stop all PageManager callers before destruction.
	~PageManager();

	KYTY_CLASS_NO_COPY(PageManager);

	// The page table layout, with the regions of the live PageManager.
	[[nodiscard]] static PageAccessLookup* AccessLookup() noexcept;

	template <bool track, bool is_read = false>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size);
	template <bool track, bool is_read = false>
	void UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask);

	// Fault-ahead (RegionManager::MarkWriteFault): sets in `sole` every page in [first, last) of the
	// region at base_addr that has exactly one write watcher and no access watcher, so it is
	// read-only and becomes writable when that one watcher goes. A snapshot: another client may add
	// a watcher afterwards, and then the page simply stays protected when the first one goes.
	void SoleWriteWatched(uint64_t base_addr, size_t first, size_t last, RegionBits& sole) const noexcept;

	// KYTY_BDA_PROTECT_BATCH: adds one write watcher to every page of `mask` (pages of the region
	// at base_addr), as one UpdatePageWatchersForRegion<true, false> per piece would with the
	// piece's part of the mask, but in one pass under one hold of the region's lock: a run of pages
	// that become read-only is protected with one call even when it crosses pieces. Every bit of
	// `mask` lies in a piece. With options.verify and no report, a difference is fatal.
	void WatchWritesBatched(uint64_t base_addr, const RegionBits& mask,
	                        std::span<const WatchSpan> spans, const WatchBatchOptions& options,
	                        WatchBatchReport* report = nullptr);

	// KYTY_CP_WRITE_NOFAULT: whether the page has a watcher, which is when a store to it faults.
	// Reads the page's two counts without the region's lock: the answer can be stale either way.
	[[nodiscard]] bool IsWatched(uint64_t vaddr) const noexcept;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
