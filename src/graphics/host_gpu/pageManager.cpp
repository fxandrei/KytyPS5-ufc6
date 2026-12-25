#include "graphics/host_gpu/pageManager.h"

#include "common/alignment.h"
#include "common/debugCounters.h"
#include "common/flipStats.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/protectTally.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace Libs::Graphics {

// KYTY_BDA_STATS=1 (diagnostic): protection syscalls of the page tracker, printed by
// BufferCache::SynchronizeBda once a second.
std::atomic<uint64_t> g_page_protect_calls {0};
std::atomic<uint64_t> g_page_protect_bytes {0};
namespace {

constexpr uint64_t PAGE_SIZE    = TRACKER_PAGE_SIZE;
constexpr uint64_t REGION_SIZE  = TRACKER_REGION_SIZE;
constexpr uint64_t ADDRESS_SIZE = TRACKER_ADDRESS_SIZE;
constexpr uint64_t REGION_COUNT = ADDRESS_SIZE / REGION_SIZE;

constexpr uint64_t REGION_PAGES = REGION_SIZE / PAGE_SIZE;

[[noreturn]] void Fatal(const char* format, ...) {
	std::fputs("PageManager fatal: ", stderr);
	va_list args;
	va_start(args, format);
	std::vfprintf(stderr, format, args);
	va_end(args);
	std::fputc('\n', stderr);
	std::fflush(stderr);
	std::_Exit(322);
}

class SpinGuard final {
public:
	explicit SpinGuard(std::atomic_flag& lock): m_lock(lock) {
		while (m_lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
			_mm_pause();
#elif defined(_M_ARM64)
			__yield();
#elif defined(__aarch64__)
			asm volatile("yield");
#endif
		}
	}
	~SpinGuard() { m_lock.clear(std::memory_order_release); }
	KYTY_CLASS_NO_COPY(SpinGuard);

private:
	std::atomic_flag& m_lock;
};

void ValidateRange(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		Fatal("invalid range vaddr=0x%016" PRIx64 ", size=0x%016" PRIx64, vaddr, size);
	}
}

// KYTY_BDA_PROTECT_BATCH=verify: whether every committed page of the range has the tracker
// protection `mode` on the host. Otherwise *bad is the first page that has not and *found what it
// has. Pages the host cannot be asked about count as equal.
bool HostRangeIs(uint64_t address, uint64_t size, Common::VirtualMemory::Mode mode, uint64_t* bad,
                 uint32_t* found) noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	using Mode       = Common::VirtualMemory::Mode;
	const DWORD want = mode == Mode::NoAccess ? PAGE_NOACCESS
	                   : mode == Mode::Read   ? PAGE_READONLY
	                                          : PAGE_READWRITE;
	const auto  end  = address + size;
	while (address < end) {
		MEMORY_BASIC_INFORMATION info {};
		if (VirtualQuery(reinterpret_cast<LPCVOID>(static_cast<uintptr_t>(address)), &info,
		                 sizeof(info)) == 0) {
			return true;
		}
		if (info.State == MEM_COMMIT && (info.Protect & 0xffu) != want) {
			*bad   = address;
			*found = static_cast<uint32_t>(info.Protect);
			return false;
		}
		const auto next = reinterpret_cast<uint64_t>(info.BaseAddress) + info.RegionSize;
		if (next <= address) {
			return true;
		}
		address = next;
	}
#else
	(void)address;
	(void)size;
	(void)mode;
	(void)bad;
	(void)found;
#endif
	return true;
}

} // namespace

struct PageManager::Impl {
	struct PageState {
		uint8_t write_watchers  = 0;
		uint8_t access_watchers = 0;

		[[nodiscard]] Common::VirtualMemory::Mode Perms() const noexcept {
			if (access_watchers != 0) {
				return Common::VirtualMemory::Mode::NoAccess;
			}
			if (write_watchers != 0) {
				return Common::VirtualMemory::Mode::Read;
			}
			return Common::VirtualMemory::Mode::ReadWrite;
		}

		template <int delta, bool is_read>
		uint32_t AddDelta(uint64_t address) {
			static_assert(delta >= -1 && delta <= 1);
			if constexpr (is_read) {
				if constexpr (delta == 1) {
					if (access_watchers == UINT8_MAX) {
						Fatal("read-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++access_watchers;
				} else if constexpr (delta == -1) {
					if (access_watchers == 0) {
						Fatal("read-watcher underflow at 0x%016" PRIx64, address);
					}
					return --access_watchers;
				} else {
					return access_watchers;
				}
			} else {
				if constexpr (delta == 1) {
					if (write_watchers == UINT8_MAX) {
						Fatal("write-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++write_watchers;
				} else if constexpr (delta == -1) {
					if (write_watchers == 0) {
						Fatal("write-watcher underflow at 0x%016" PRIx64, address);
					}
					return --write_watchers;
				} else {
					return write_watchers;
				}
			}
		}
	};
	static_assert(sizeof(PageState) == 2);

	struct Region {
		std::atomic_flag                    lock = ATOMIC_FLAG_INIT;
		std::array<PageState, REGION_PAGES> pages;
	};

	Impl() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		SYSTEM_INFO info {};
		GetSystemInfo(&info);
		if (info.dwPageSize != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32,
			      static_cast<uint32_t>(info.dwPageSize));
		}
#elif defined(__APPLE__)
		// Under Rosetta the host page size is 4 KB, matching TRACKER_PAGE_SIZE.
		if (static_cast<uint64_t>(getpagesize()) != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32, static_cast<uint32_t>(getpagesize()));
		}
#else
		const auto host_page_size = ::sysconf(_SC_PAGESIZE);
		if (host_page_size < 0 || static_cast<uint64_t>(host_page_size) != PAGE_SIZE) {
			Fatal("unsupported host page size %ld", static_cast<long>(host_page_size));
		}
#endif
		regions = std::make_unique<std::atomic<Region*>[]>(REGION_COUNT);
	}

	~Impl() {
		for (const auto& region: region_storage) {
			SpinGuard lock(region->lock);
			for (auto& page: region->pages) {
				if (page.write_watchers != 0 || page.access_watchers != 0) {
					Fatal("destroyed with live page state");
				}
			}
		}
	}

	Region* FindRegion(uint64_t vaddr) const noexcept {
		return regions[vaddr / REGION_SIZE].load(std::memory_order_acquire);
	}

	Region* GetOrCreateRegion(uint64_t vaddr) {
		const auto index = vaddr / REGION_SIZE;
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		std::lock_guard lock(region_mutex);
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		auto  region = std::make_unique<Region>();
		auto* ptr    = region.get();
		region_storage.push_back(std::move(region));
		regions[index].store(ptr, std::memory_order_release);
		return ptr;
	}

	// `tighten`: the call follows a watcher being added (pages lose access); KYTY_FLIP_STATS only.
	void Protect(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode,
	             bool tighten) noexcept {
		g_page_protect_calls.fetch_add(1, std::memory_order_relaxed);
		g_page_protect_bytes.fetch_add(size, std::memory_order_relaxed);
		// Integration (c60-integ): three packages meet here. The faults package counts the call, the
		// pages package adds it to the calling thread's sums and, on a reporting thread, makes it
		// through ProtectReported; the counters package times it for KYTY_FLIP_STATS. Every call is
		// made once and all three see it. With KYTY_FLIP_STATS collecting on a reporting thread the
		// time it notes includes ProtectReported's own bookkeeping.
		if (Common::DebugCounters::Enabled()) {
			// perf.csv fa_protect_*: by thread class, see Counter::FaProtectCallsCp.
			using Common::DebugCounters::Counter;
			const bool cp = Common::DebugCounters::InBatch();
			Common::DebugCounters::Add(cp ? Counter::FaProtectCallsCp : Counter::FaProtectCallsOther);
			Common::DebugCounters::Add(cp ? Counter::FaProtectPagesCp : Counter::FaProtectPagesOther,
			                           size / PAGE_SIZE);
		}
		// The calling thread's own sums (protectTally.h); the command processor's also go to the
		// debug counters.
		auto& tally = t_protect_tally;
		tally.calls++;
		tally.pages += size / PAGE_SIZE;
		tally.tighten += mode != Common::VirtualMemory::Mode::ReadWrite ? 1u : 0u;
		const bool     flip_stats = Common::FlipStats::Collecting();
		const uint64_t flip_start = flip_stats ? Common::Tsc::Ticks() : 0;
		if (tally.report) {
			ProtectReported(tally, vaddr, size, mode);
		} else if (!Libs::LibKernel::Memory::ProtectGuestHostMemory(vaddr, size, mode)) {
			Fatal("address-space protection failed at 0x%016" PRIx64 ", mode=0x%08" PRIx32, vaddr,
			      static_cast<uint32_t>(mode));
		}
		if (flip_stats) [[unlikely]] {
			Common::FlipStats::NoteProtect(tighten, size / PAGE_SIZE,
			                               Common::Tsc::Ticks() - flip_start);
		}
	}

	// The same call on the command processor's thread, counted per flip (perf.csv cp_protect_*).
	void ProtectReported(ProtectTally& tally, uint64_t vaddr, uint64_t size,
	                     Common::VirtualMemory::Mode mode) noexcept {
		using Common::DebugCounters::Counter;
		using Clock      = std::chrono::steady_clock;
		const auto host  = tally.host;
		const auto start = tally.timed ? Clock::now() : Clock::time_point {};
		if (!Libs::LibKernel::Memory::ProtectGuestHostMemory(vaddr, size, mode)) {
			Fatal("address-space protection failed at 0x%016" PRIx64 ", mode=0x%08" PRIx32, vaddr,
			      static_cast<uint32_t>(mode));
		}
		if (tally.timed) {
			const auto ns = static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
			tally.ns += ns;
			Common::DebugCounters::Add(Counter::CpProtectNs, ns);
		}
		Common::DebugCounters::Add(Counter::CpProtectCalls);
		Common::DebugCounters::Add(Counter::CpProtectPages, size / PAGE_SIZE);
		Common::DebugCounters::Add(Counter::CpProtectHost, tally.host - host);
		if (mode != Common::VirtualMemory::Mode::ReadWrite) {
			Common::DebugCounters::Add(Counter::CpTightenCalls);
		}
	}

	template <bool track, bool is_read, bool masked>
	void UpdateRegionWatchers(Region& region, uint64_t base_addr, size_t first, size_t last,
	                          const RegionBits* mask = nullptr) {
		SpinGuard lock(region.lock);
		auto      perms                 = region.pages[first].Perms();
		uint64_t  range_begin           = 0;
		uint64_t  range_bytes           = 0;
		uint64_t  potential_range_bytes = 0;

		const auto release_pending = [&] {
			if (range_bytes != 0) {
				Protect(base_addr + range_begin * PAGE_SIZE, range_bytes, perms, track);
				range_bytes           = 0;
				potential_range_bytes = 0;
			}
		};

		constexpr int delta = track ? 1 : -1;
		for (size_t page_index = first; page_index < last; page_index++) {
			auto&      page    = region.pages[page_index];
			const auto address = base_addr + page_index * PAGE_SIZE;
			const bool update  = !masked || mask->Get(page_index);

			const auto old_perms = page.Perms();
			const auto new_count = update ? page.AddDelta<delta, is_read>(address)
			                              : page.AddDelta<0, is_read>(address);
			const auto new_perms = page.Perms();

			if (new_perms != perms) [[unlikely]] {
				release_pending();
				perms = new_perms;
			} else if (range_bytes != 0) {
				potential_range_bytes += PAGE_SIZE;
			}

			if (!update) {
				continue;
			}

			const bool watcher_edge = (track && new_count == 1) || (!track && new_count == 0);
			if (watcher_edge && old_perms != new_perms) {
				if (range_bytes == 0) {
					range_begin           = page_index;
					potential_range_bytes = PAGE_SIZE;
				}
				range_bytes = potential_range_bytes;
			}
		}

		release_pending();
	}

	template <bool track, bool is_read>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size) {
		ValidateRange(vaddr, size);
		const auto begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, PAGE_SIZE);
		for (auto chunk_begin = begin; chunk_begin < end;) {
			const auto chunk_end = std::min(end, Common::AlignUp(chunk_begin + 1, REGION_SIZE));
			const auto region_base = Common::AlignDown(chunk_begin, REGION_SIZE);
			auto*      region = track ? GetOrCreateRegion(chunk_begin) : FindRegion(chunk_begin);
			if (region == nullptr) {
				Fatal("untracking unknown page 0x%016" PRIx64, chunk_begin);
			}
			const auto first = static_cast<size_t>((chunk_begin - region_base) / PAGE_SIZE);
			const auto last  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
			UpdateRegionWatchers<track, is_read, false>(*region, region_base, first, last);
			chunk_begin = chunk_end;
		}
	}

	// KYTY_BDA_PROTECT_BATCH (2026-12-24). The walk of UpdateRegionWatchers<true, false, true> over
	// any copy of a region's pages, its protection calls handed to protect(first page, pages,
	// mode), so that the same code serves the real pass and the replays on copies. With one piece
	// it makes that function's calls. Three things are added for a mask of several pieces:
	// - with no range pending, pages outside the mask are skipped: there they only set `perms`,
	//   which the next page of the mask sets again;
	// - a pending range ends before a page of another group (WatchSpan);
	// - the gap rule: a pending range goes on from its last changed page to the next changed page
	//   of ANOTHER piece only when at most max_gap pages lie between the two. All of them already
	//   have the range's protection, so ending the range instead leaves every page as one long
	//   call would. Between two changed pages of one piece any number is bridged, as the
	//   per-piece walk does. The limit counts from the last changed page, not from the end of its
	//   piece: the unchanged tail of a piece is part of the gap (review S1, 2026-12-24; before,
	//   a changed first page of the adjacent piece joined across a tail of any length).
	// Returns the pages whose protection changed and the calls saved: each time a pending range
	// goes on into another piece, where the per-piece walk starts a call of its own.
	struct WalkResult {
		uint32_t edges  = 0;
		uint32_t merged = 0;
	};
	template <typename Sink>
	static WalkResult WalkWriteWatch(PageState* pages, uint64_t base_addr, size_t first,
	                                 size_t last, const RegionBits& mask,
	                                 std::span<const WatchSpan> spans, uint32_t max_gap,
	                                 Sink&& protect) {
		auto     perms       = pages[first].Perms();
		size_t   range_begin = 0;
		size_t   range_pages = 0; // From range_begin to the last page that changed.
		size_t   potential   = 0; // From range_begin to the current page.
		size_t   span        = 0; // The piece holding the current page, or the next one above.
		size_t   edge_span   = 0; // The piece of the pending range's last page.
		size_t   next_mask   = 0; // The next page of the mask, where the walk has looked ahead.
		uint32_t edges       = 0;
		uint32_t merged      = 0;

		const auto release_pending = [&] {
			if (range_pages != 0) {
				protect(range_begin, range_pages, perms);
				range_pages = 0;
				potential   = 0;
			}
		};

		for (size_t page_index = first; page_index < last; page_index++) {
			bool update = mask.Get(page_index);
			if (range_pages != 0 && !update && page_index >= next_mask) {
				// Once per run of pages outside the mask: no page changes before the next page of
				// the mask. When that page lies in another piece and further than max_gap from
				// the last changed page, no range can go on into it (the gap rule), so the range
				// ends here and its tail is not walked. Only an early end: the checks below make
				// the same calls without it.
				next_mask = mask.FirstRangeFrom(page_index).first;
				if (next_mask >= spans[edge_span].last &&
				    next_mask - (range_begin + range_pages) > max_gap) {
					release_pending();
				}
			}
			if (range_pages == 0 && !update) {
				page_index = mask.FirstRangeFrom(page_index).first;
				if (page_index >= last) {
					break;
				}
				update = true;
			}
			while (span + 1 < spans.size() && page_index >= spans[span].last) {
				span++;
			}
			auto&      page      = pages[page_index];
			const auto old_perms = page.Perms();
			const auto new_count =
			    update ? page.template AddDelta<1, false>(base_addr + page_index * PAGE_SIZE)
			           : uint32_t {page.write_watchers};
			const auto new_perms = page.Perms();

			if (new_perms != perms) [[unlikely]] {
				release_pending();
				perms = new_perms;
			} else if (range_pages != 0) {
				potential++;
			}

			if (update && new_count == 1 && old_perms != new_perms) {
				// A changed page. The pending range does not go on into it when it belongs to
				// another group, or to another piece with more than max_gap pages between it and
				// the range's last changed page (potential counts this page too).
				if (range_pages != 0 &&
				    (spans[span].group != spans[edge_span].group ||
				     (span != edge_span && potential - 1 - range_pages > max_gap))) {
					release_pending();
				}
				if (range_pages == 0) {
					range_begin = page_index;
					potential   = 1;
				} else if (span != edge_span) {
					merged++;
				}
				range_pages = potential;
				edge_span   = span;
				edges++;
			} else if (range_pages != 0 && page_index >= spans[edge_span].last &&
			           potential - range_pages > max_gap) {
				release_pending();
			}
		}

		release_pending();
		return {edges, merged};
	}

	void WatchWritesBatched(uint64_t base_addr, const RegionBits& mask,
	                        std::span<const WatchSpan> spans, const WatchBatchOptions& options,
	                        WatchBatchReport* report) {
		const auto first = mask.FirstRange().first;
		const auto last  = mask.LastRange().second;
		if (first >= last || spans.empty()) {
			return;
		}
		ValidateRange(base_addr + first * PAGE_SIZE, (last - first) * PAGE_SIZE);
		auto*            region = GetOrCreateRegion(base_addr);
		WatchBatchReport local;
		auto&            out = report != nullptr ? *report : local;
		SpinGuard        lock(region->lock);
		if (options.verify || options.replay || options.dry_run) [[unlikely]] {
			WatchWritesChecked(*region, base_addr, first, last, mask, spans, options, out);
			if (report == nullptr && out.mismatch[0] != 0) {
				Fatal("%s", out.mismatch);
			}
			return;
		}
		const auto host   = t_protect_tally.host;
		const auto result = WalkWriteWatch(
		    region->pages.data(), base_addr, first, last, mask, spans, options.max_gap,
		    [&](size_t begin, size_t pages, Common::VirtualMemory::Mode mode) {
			    Protect(base_addr + begin * PAGE_SIZE, pages * PAGE_SIZE, mode, true);
			    out.calls++;
			    out.pages += static_cast<uint32_t>(pages);
		    });
		out.edge_pages += result.edges;
		out.merged += result.merged;
		out.host += static_cast<uint32_t>(t_protect_tally.host - host);
	}

	// The batched pass with the per-piece version replayed on a copy of the page states, inside
	// the same hold of the region's lock, so nothing else changes the region in between.
	// verify compares: the page states after both; per page, the protection each version leaves
	// (the mode of the last call covering the page, else what the page had); on the host, that
	// every page a batched call covers and no per-piece call would already has the call's
	// protection before the call, and that every covered page has it afterwards.
	void WatchWritesChecked(Region& region, uint64_t base_addr, size_t first, size_t last,
	                        const RegionBits& mask, std::span<const WatchSpan> spans,
	                        const WatchBatchOptions& options, WatchBatchReport& out) {
		using Mode                  = Common::VirtualMemory::Mode;
		constexpr uint8_t UNTOUCHED = 0xff;
		const auto        before    = region.pages;
		auto              shadow    = before;
		std::array<uint8_t, REGION_PAGES> piece_mode;
		std::array<uint8_t, REGION_PAGES> batch_mode;
		piece_mode.fill(UNTOUCHED);
		batch_mode.fill(UNTOUCHED);

		const auto fail = [&](const char* what, uint64_t page, uint32_t expected, uint32_t actual) {
			if (out.mismatch[0] == 0) {
				std::snprintf(out.mismatch, sizeof(out.mismatch),
				              "%s, region=0x%" PRIx64 " page=%" PRIu64 " address=0x%" PRIx64
				              " per-range=0x%" PRIx32 " batched=0x%" PRIx32,
				              what, base_addr, page, base_addr + page * PAGE_SIZE, expected, actual);
			}
		};

		// The host calls a call that is not made would be.
		const auto host_calls = [&](size_t from, size_t pages) -> uint32_t {
			return options.count_host ? Libs::LibKernel::Memory::CountGuestHostMappings(
			                                base_addr + from * PAGE_SIZE, pages * PAGE_SIZE)
			                          : 0u;
		};

		for (const auto& span: spans) {
			const auto begin = mask.FirstRangeFrom(span.first).first;
			if (begin >= span.last) {
				continue;
			}
			const auto end = mask.LastRangeFrom(span.last).second;
			(void)WalkWriteWatch(shadow.data(), base_addr, begin, end, mask, std::span(&span, 1),
			                     UINT32_MAX, [&](size_t from, size_t pages, Mode mode) {
				                     out.piece_calls++;
				                     out.piece_pages += static_cast<uint32_t>(pages);
				                     out.piece_host += host_calls(from, pages);
				                     std::fill_n(piece_mode.begin() + static_cast<ptrdiff_t>(from),
				                                 pages, static_cast<uint8_t>(mode));
			                     });
		}
		if (options.gap_table) {
			for (size_t i = 0; i < WatchBatchReport::GAP_LIMITS.size(); i++) {
				auto copy = before;
				(void)WalkWriteWatch(copy.data(), base_addr, first, last, mask, spans,
				                     WatchBatchReport::GAP_LIMITS[i],
				                     [&](size_t from, size_t pages, Mode) {
					                     out.gap_calls[i]++;
					                     out.gap_pages[i] += static_cast<uint32_t>(pages);
					                     out.gap_host[i] += host_calls(from, pages);
				                     });
			}
		}
		if (options.dry_run) {
			// Nothing is changed: the batched pass at the configured limit, on a copy.
			auto       copy   = before;
			const auto result = WalkWriteWatch(copy.data(), base_addr, first, last, mask, spans,
			                                   options.max_gap,
			                                   [&](size_t from, size_t pages, Mode) {
				                                   out.calls++;
				                                   out.pages += static_cast<uint32_t>(pages);
				                                   out.host += host_calls(from, pages);
			                                   });
			out.edge_pages += result.edges;
			out.merged += result.merged;
			return;
		}

		const auto host_before = t_protect_tally.host;
		const auto result      = WalkWriteWatch(
		    region.pages.data(), base_addr, first, last, mask, spans, options.max_gap,
		    [&](size_t from, size_t pages, Mode mode) {
			    for (size_t page = from; options.verify && page < from + pages;) {
				    if (piece_mode[page] != UNTOUCHED) {
					    page++;
					    continue;
				    }
				    auto next = page + 1;
				    while (next < from + pages && piece_mode[next] == UNTOUCHED) {
					    next++;
				    }
				    uint64_t bad   = 0;
				    uint32_t found = 0;
				    if (!HostRangeIs(base_addr + page * PAGE_SIZE, (next - page) * PAGE_SIZE, mode,
				                     &bad, &found)) {
					    fail("host protection of a bridged page is not the tracker's",
					         (bad - base_addr) / PAGE_SIZE, static_cast<uint32_t>(mode), found);
				    }
				    page = next;
			    }
			    Protect(base_addr + from * PAGE_SIZE, pages * PAGE_SIZE, mode, true);
			    out.calls++;
			    out.pages += static_cast<uint32_t>(pages);
			    std::fill_n(batch_mode.begin() + static_cast<ptrdiff_t>(from), pages,
			                static_cast<uint8_t>(mode));
		    });
		out.edge_pages += result.edges;
		out.merged += result.merged;
		out.host += static_cast<uint32_t>(t_protect_tally.host - host_before);
		if (!options.verify) {
			return;
		}
		out.verified = true;
		for (size_t page = 0; page < REGION_PAGES; page++) {
			const auto& real = region.pages[page];
			const auto& want = shadow[page];
			if (real.write_watchers != want.write_watchers ||
			    real.access_watchers != want.access_watchers) {
				fail("page watchers differ", page,
				     uint32_t {want.write_watchers} | uint32_t {want.access_watchers} << 8u,
				     uint32_t {real.write_watchers} | uint32_t {real.access_watchers} << 8u);
			}
			const auto had   = static_cast<uint8_t>(before[page].Perms());
			const auto piece = piece_mode[page] == UNTOUCHED ? had : piece_mode[page];
			const auto batch = batch_mode[page] == UNTOUCHED ? had : batch_mode[page];
			if (piece != batch) {
				fail("page protection differs", page, piece, batch);
			}
			// Without any walk: a page of the mask has one watcher more and the protection its
			// watchers ask for; any other page has the watchers it had.
			const bool taken = mask.Get(page);
			if (real.write_watchers != before[page].write_watchers + (taken ? 1 : 0) ||
			    real.access_watchers != before[page].access_watchers) {
				fail("page watchers are not the mask's", page,
				     uint32_t {before[page].write_watchers} + (taken ? 1u : 0u),
				     uint32_t {real.write_watchers});
			}
			if (taken && batch != static_cast<uint8_t>(real.Perms())) {
				fail("page protection is not what its watchers ask", page,
				     static_cast<uint8_t>(real.Perms()), batch);
			}
		}
		for (size_t page = 0; page < REGION_PAGES;) {
			if (batch_mode[page] == UNTOUCHED) {
				page++;
				continue;
			}
			auto next = page + 1;
			while (next < REGION_PAGES && batch_mode[next] == batch_mode[page]) {
				next++;
			}
			uint64_t bad   = 0;
			uint32_t found = 0;
			if (!HostRangeIs(base_addr + page * PAGE_SIZE, (next - page) * PAGE_SIZE,
			                 static_cast<Mode>(batch_mode[page]), &bad, &found)) {
				fail("host protection after the pass is not the call's",
				     (bad - base_addr) / PAGE_SIZE, batch_mode[page], found);
			}
			page = next;
		}
	}

	std::unique_ptr<std::atomic<Region*>[]> regions;
	std::vector<std::unique_ptr<Region>>    region_storage;
	std::mutex                              region_mutex;
};

static_assert(std::atomic<void*>::is_always_lock_free);

PageAccessLookup* PageManager::AccessLookup() noexcept {
	static PageAccessLookup lookup = [] {
		PageAccessLookup result;
		// Read watchers are a full counter: every nonzero count prevents guest reads.
		result.access_mask = UINT8_MAX;
		result.region_count = REGION_COUNT;
		result.region_shift = static_cast<uint32_t>(std::countr_zero(REGION_SIZE));
		result.page_shift   = static_cast<uint32_t>(std::countr_zero(PAGE_SIZE));
		result.page_mask    = static_cast<uint32_t>(REGION_PAGES - 1);
		result.pages_offset = static_cast<uint32_t>(offsetof(Impl::Region, pages) +
		                                            offsetof(Impl::PageState, access_watchers));
		result.page_stride = static_cast<uint32_t>(sizeof(Impl::PageState));
		return result;
	}();
	static_assert(sizeof(std::atomic<Impl::Region*>) == sizeof(Impl::Region*));
	return &lookup;
}

PageManager::PageManager(): m_impl(std::make_unique<Impl>()) {
	AccessLookup()->regions = m_impl->regions.get();
}

PageManager::~PageManager() {
	AccessLookup()->regions = nullptr;
}

template <bool track, bool is_read>
void PageManager::UpdatePageWatchers(uint64_t vaddr, uint64_t size) {
	m_impl->UpdatePageWatchers<track, is_read>(vaddr, size);
}

void PageManager::SoleWriteWatched(uint64_t base_addr, size_t first, size_t last,
                                   RegionBits& sole) const noexcept {
	auto* region = m_impl->FindRegion(base_addr);
	if (region == nullptr) {
		return;
	}
	last = std::min<size_t>(last, REGION_PAGES);
	SpinGuard lock(region->lock);
	for (size_t page_index = first; page_index < last; page_index++) {
		const auto& page = region->pages[page_index];
		if (page.write_watchers == 1 && page.access_watchers == 0) {
			sole.Set(page_index);
		}
	}
}

template void PageManager::UpdatePageWatchers<true, true>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<true, false>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<false, true>(uint64_t, uint64_t);
template void PageManager::UpdatePageWatchers<false, false>(uint64_t, uint64_t);

template <bool track, bool is_read>
void PageManager::UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask) {
	const auto start_range = mask.FirstRange();
	const auto end_range   = mask.LastRange();
	const auto first       = start_range.first;
	const auto last        = end_range.second;
	if (start_range.second == end_range.second) {
		m_impl->UpdatePageWatchers<track, is_read>(base_addr + first * PAGE_SIZE,
		                                           (last - first) * PAGE_SIZE);
		return;
	}

	auto* region = track ? m_impl->GetOrCreateRegion(base_addr) : m_impl->FindRegion(base_addr);
	if (region == nullptr) {
		Fatal("untracking unknown region 0x%016" PRIx64, base_addr);
	}
	m_impl->UpdateRegionWatchers<track, is_read, true>(*region, base_addr, first, last, &mask);
}

template void PageManager::UpdatePageWatchersForRegion<true, true>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<true, false>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<false, true>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<false, false>(uint64_t, RegionBits&);

void PageManager::WatchWritesBatched(uint64_t base_addr, const RegionBits& mask,
                                     std::span<const WatchSpan> spans,
                                     const WatchBatchOptions& options, WatchBatchReport* report) {
	m_impl->WatchWritesBatched(base_addr, mask, spans, options, report);
}

bool PageManager::IsWatched(uint64_t vaddr) const noexcept {
	if (vaddr >= ADDRESS_SIZE) {
		return false;
	}
	const auto* region = m_impl->FindRegion(vaddr);
	if (region == nullptr) {
		return false;
	}
	// Relaxed loads of the two counts, as common/bitArray.h reads a word its writers lock.
	const auto& page  = region->pages[(vaddr % REGION_SIZE) / PAGE_SIZE];
	const auto  count = [](const uint8_t& value) {
		return std::atomic_ref(const_cast<uint8_t&>(value)).load(std::memory_order_relaxed);
	};
	return count(page.write_watchers) != 0 || count(page.access_watchers) != 0;
}

} // namespace Libs::Graphics
