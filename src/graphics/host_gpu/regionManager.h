#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "common/debugCounters.h"
#include "graphics/host_gpu/faultRecord.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <algorithm>
#include <memory>
#include <mutex>
#include <tuple>
#include <cinttypes>
#include <cstdio>
#include <span>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

class TrackingSpinLock final {
public:
	void lock() noexcept {
		while (m_lock.test_and_set(std::memory_order_acquire)) {
#if KYTY_BUILD == KYTY_BUILD_DEBUG
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == CurrentThread());
#endif
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
			}
		}
#if KYTY_BUILD == KYTY_BUILD_DEBUG
		m_owner.store(CurrentThread(), std::memory_order_relaxed);
#endif
	}
	void unlock() noexcept {
#if KYTY_BUILD == KYTY_BUILD_DEBUG
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
#endif
		m_lock.clear(std::memory_order_release);
	}

private:
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		// Cached: every page-tracking lock and unlock asks, and the call is not inlined.
		static thread_local const uint32_t tid = GetCurrentThreadId();
		return tid;
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

// Fault-ahead (KYTY_FAULT_AHEAD_KB, BufferCache::InvalidateWriteFault): how far the CPU-dirty mark
// of a guest write fault reaches beyond the faulting page (RegionManager::MarkWriteFault).
struct FaultAheadPolicy {
	enum class Shape : uint8_t {
		Window, // The aligned window of `pages` pages that holds the faulting page.
		Run,    // The same window, but only neighbours that faulted themselves in one of their last
		        // RUN_CREDIT uploads: "the run that was dirty together at the last sync".
		Below,  // Only when the page below is CPU-dirty already (a sequential fill): the `pages`
		        // pages from the faulting one on.
	};
	static constexpr uint8_t RUN_CREDIT = 3;

	uint32_t pages = 1; // A power of two up to TRACKER_REGION_PAGES; 1 = the faulting page only.
	Shape    shape = Shape::Window;
};

// KYTY_FAULT_AHEAD_VERIFY: what the regions of a tracker report to the verifier in the buffer
// cache. A region that has one remembers every page that becomes GPU-dirty (TakeGpuTouched).
struct FaultAheadWatch {
	// Pages marked by fault-ahead whose CPU-dirty bit an upload cleared. Uploads run on the GPU
	// thread only, which also reads and clears the list.
	std::vector<uint64_t> ahead_uploaded;
};

// KYTY_BDA_PROTECT_BATCH (2026-12-24, package W3): one piece of a batched upload walk. Pieces are
// ascending, do not overlap, and each lies in one tracker region. `group` is WatchSpan's.
struct UploadPart {
	uint64_t vaddr = 0;
	uint64_t size  = 0;
	uint32_t group = 0;
};

class RegionManager final {
public:
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (source == DirtySource::Gpu && enable) {
			if (m_watch != nullptr) [[unlikely]] {
				m_gpu_touched.SetRange(start, end);
			}
		}
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			UpdateProtection<!enable, false>(changed);
		} else {
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				if (m_ahead_any) [[unlikely]] {
					ConsumeAhead(start, end);
				}
				UpdateProtection<true, false>(mask);
			} else {
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// A guest write fault on the page at `offset`, which is not GPU-dirty (the caller looked under
	// this lock). The page becomes CPU-dirty exactly as ChangeState<Cpu, true> makes it. With a
	// policy of more than one page, clean neighbours become CPU-dirty with it: the widest run of
	// pages around the faulting one, inside the policy's window and inside
	// [clip_begin, clip_end) (offsets in this region), in which every page
	//  - is clean (neither CPU-dirty nor GPU-dirty), and
	//  - has this tracker's write watcher as its only watcher, so removing it makes the page
	//    writable (PageManager::SoleWriteWatched): a page an image still watches would stay
	//    protected and fault anyway, and it ends the run.
	// The run is contiguous and every page of it changes to writable, so the page manager issues
	// one protection call for it (one host call per guest mapping it crosses). The faulting page
	// itself must be such a page, or nothing beyond it is marked.
	// CPU-dirty means "may have been written": marking more pages than were written costs their
	// upload at the next synchronization, never correctness, provided whoever synchronizes learns
	// of them before a write can land. on_ahead(address, bytes) therefore receives the whole run
	// (the faulting page included) after its bits are set and before it becomes writable, still
	// under this lock. It is not called when only the faulting page is marked.
	// Returns the number of pages marked beyond the faulting one.
	template <typename Ahead>
	uint32_t MarkWriteFault(uint64_t offset, const FaultAheadPolicy& policy, uint64_t clip_begin,
	                        uint64_t clip_end, Ahead&& on_ahead) {
		const auto page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		if (m_gpu_dirty.Get(page)) {
			EXIT("CPU dirty state conflicts with GPU dirty state\n");
		}
		if (m_cpu_dirty.Get(page)) {
			// The fault belongs to another watcher of the page: nothing of this tracker changes.
			return 0;
		}
		const bool run_shape = policy.shape == FaultAheadPolicy::Shape::Run;
		size_t     first     = page;
		size_t     last      = page + 1;
		if (policy.pages > 1) {
			size_t window_first = page / policy.pages * policy.pages;
			size_t window_last  = window_first + policy.pages;
			if (policy.shape == FaultAheadPolicy::Shape::Below) {
				window_first = page;
				window_last  = page != 0 && m_cpu_dirty.Get(page - 1) ? page + policy.pages : page + 1;
			}
			window_first = std::max<size_t>(
			    window_first, static_cast<size_t>((clip_begin + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE));
			window_last = std::min<size_t>(
			    {window_last, static_cast<size_t>(clip_end / TRACKER_PAGE_SIZE), TRACKER_REGION_PAGES});
			if (window_first <= page && page < window_last && window_last - window_first > 1) {
				RegionBits sole;
				m_page_manager.SoleWriteWatched(m_cpu_addr, window_first, window_last, sole);
				const auto joins = [&](size_t index) {
					return sole.Get(index) && !m_cpu_dirty.Get(index) && !m_gpu_dirty.Get(index) &&
					       (!run_shape || (m_run_credit != nullptr && m_run_credit[index] != 0));
				};
				if (sole.Get(page)) {
					while (first > window_first && joins(first - 1)) {
						first--;
					}
					while (last < window_last && joins(last)) {
						last++;
					}
				}
			}
		}
		if (run_shape) {
			if (m_run_credit == nullptr) {
				m_run_credit = std::make_unique<uint8_t[]>(TRACKER_REGION_PAGES);
			}
			m_run_credit[page] = FaultAheadPolicy::RUN_CREDIT;
		}
		// From here on as ChangeState<Cpu, true> over [first, last), all of whose pages are clean.
		RegionBits changed;
		changed.SetRange(first, last);
		m_cpu_dirty.SetRange(first, last);
		if (last - first > 1) {
			m_ahead.SetRange(first, last);
			m_ahead.Unset(page);
			m_ahead_any = true;
			on_ahead(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
		UpdateProtection<false, false>(changed);
		return static_cast<uint32_t>(last - first - 1);
	}

	// KYTY_FAULT_RECORD: the pages of the aligned 32-page (128 KiB) window around the page at
	// `offset` that could join a fault-ahead run now: clean, watched by this tracker alone and
	// inside [clip_begin, clip_end). Bit i is page i of the window. `state` gets
	// FaultRecord::FLAG_GPU_DIRTY or FLAG_CPU_DIRTY for the page itself. The caller holds the lock.
	[[nodiscard]] uint32_t WindowMask(uint64_t offset, uint64_t clip_begin, uint64_t clip_end,
	                                  uint64_t& state) const {
		const auto page  = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first = page / 32 * 32;
		state = (m_gpu_dirty.Get(page) ? FaultRecord::FLAG_GPU_DIRTY : 0) |
		        (m_cpu_dirty.Get(page) ? FaultRecord::FLAG_CPU_DIRTY : 0);
		RegionBits sole;
		m_page_manager.SoleWriteWatched(m_cpu_addr, first, first + 32, sole);
		const auto clip_first = static_cast<size_t>((clip_begin + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
		const auto clip_last  = static_cast<size_t>(clip_end / TRACKER_PAGE_SIZE);
		uint32_t   mask       = 0;
		for (size_t i = 0; i < 32; i++) {
			const auto index = first + i;
			if (index >= clip_first && index < clip_last && sole.Get(index) && !m_cpu_dirty.Get(index) &&
			    !m_gpu_dirty.Get(index)) {
				mask |= uint32_t {1} << i;
			}
		}
		return mask;
	}

	// KYTY_FAULT_AHEAD_VERIFY. The caller holds the lock for all three.
	void SetWatch(FaultAheadWatch* watch) noexcept { m_watch = watch; }
	// Neither CPU-dirty nor GPU-dirty: the buffer holds the guest's bytes and the page is read-only.
	[[nodiscard]] bool IsClean(uint64_t offset) const noexcept {
		const auto page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		return !m_cpu_dirty.Get(page) && !m_gpu_dirty.Get(page);
	}
	// Whether the page became GPU-dirty since the last call for it.
	[[nodiscard]] bool TakeGpuTouched(uint64_t offset) noexcept {
		const auto page    = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const bool touched = m_gpu_touched.Get(page);
		if (touched) {
			m_gpu_touched.Unset(page);
		}
		return touched;
	}

	// KYTY_BDA_PROTECT_BATCH (2026-12-24, package W3). ForEachModifiedRange<DirtySource::Cpu, true>
	// for several pieces of this region: per piece, in order, the same dirty bits are cleared and
	// the same ranges go to func(first_index + piece, address, bytes). The page manager is then
	// asked once for all pieces instead of once per piece. The caller holds `lock`, so the bits
	// are cleared and the pages protected in one hold, as for a single piece.
	// The mask the page manager gets is exactly the bits cleared here: a page protected with its
	// bit still set would fault for ever (InvalidateRegion changes nothing for a dirty page), a
	// page whose bit is cleared and that stays writable would lose its later writes.
	// options.dry_run: nothing is cleared, protected or handed to func; the report counts what the
	// walk would do.
	template <typename Func>
	void TakeCpuDirtyBatched(std::span<const UploadPart> parts, size_t first_index,
	                         const WatchBatchOptions& options, WatchBatchReport* report,
	                         Func&& func) {
		struct Run {
			size_t   index;
			uint64_t address;
			uint64_t bytes;
		};
		std::vector<Run> emitted; // Verify only.
		const RegionBits before(m_cpu_dirty);
		RegionBits       scratch(m_cpu_dirty);
		RegionBits&      dirty = options.dry_run ? scratch : m_cpu_dirty;
		RegionBits       taken;
		// Not initialized (8 KiB): entries [0, count) are written below before anything reads them.
		std::array<WatchSpan, TRACKER_REGION_PAGES> spans;
		size_t                                      count   = 0;
		size_t                                      covered = 0;
		for (size_t i = 0; i < parts.size(); i++) {
			const auto offset = parts[i].vaddr - m_cpu_addr;
			if (parts[i].vaddr < m_cpu_addr || offset + parts[i].size > TRACKER_REGION_SIZE) {
				EXIT("RegionManager: batched upload piece outside its region\n");
			}
			const auto [start, end] = GetPageRange(offset, parts[i].size);
			// A boundary page shared with the piece below was that piece's.
			const auto begin = std::max(start, covered);
			covered          = std::max(covered, end);
			if (!dirty.Any(start, end)) {
				continue;
			}
			const RegionBits mask(dirty, start, end);
			dirty.UnsetRange(start, end);
			// Integration (c60-integ, build 5): the faults package's bookkeeping for pages marked ahead
			// whose CPU-dirty bit an upload clears, as ForEachModifiedRange<Cpu, true> does it. Without
			// it the batched walk left the marks set (fa_ahead_uploaded, the Run credit, the verifier).
			if (m_ahead_any && !options.dry_run) [[unlikely]] {
				ConsumeAhead(start, end);
			}
			for (const auto [first, last]: mask) {
				taken.SetRange(first, last);
				if (options.dry_run) [[unlikely]] {
					continue;
				}
				const auto address = m_cpu_addr + first * TRACKER_PAGE_SIZE;
				const auto bytes   = (last - first) * TRACKER_PAGE_SIZE;
				if (options.verify) [[unlikely]] {
					emitted.push_back({first_index + i, address, bytes});
				}
				func(first_index + i, address, bytes);
			}
			if (begin >= end || count == spans.size()) {
				EXIT("RegionManager: batched upload pieces overlap\n");
			}
			spans[count++] = {static_cast<uint16_t>(begin), static_cast<uint16_t>(end),
			                  parts[i].group};
		}
		if (count == 0) {
			return;
		}
		if (options.inject != 0) [[unlikely]] {
			// The fault the verify mode must find: the mask is no longer the bits cleared.
			// One page too many: a page of a piece that is not taken, else the page after a piece.
			bool widened = options.inject != 1;
			for (size_t i = 0; i < count && !widened; i++) {
				for (size_t page = spans[i].first; page < spans[i].last && !widened; page++) {
					if (!taken.Get(page)) {
						taken.Set(page);
						widened = true;
					}
				}
			}
			for (size_t i = 0; i < count && !widened; i++) {
				const size_t page = spans[i].last;
				if (page < TRACKER_REGION_PAGES && (i + 1 == count || spans[i + 1].first > page)) {
					spans[i].last++;
					taken.Set(page);
					widened = true;
				}
			}
			if (options.inject == 1 && widened && report != nullptr) {
				report->injected++;
			}
			if (options.inject == 2) {
				taken.Unset(taken.FirstRange().first);
				if (report != nullptr) {
					report->injected++;
				}
			}
		}
		m_page_manager.WatchWritesBatched(m_cpu_addr, taken, std::span(spans.data(), count),
		                                  options, report);
		if (!options.verify) [[likely]] {
			return;
		}
		// The per-range version of the walk above on the bits as they were, page by page: its
		// upload ranges, the bits it leaves and the pages it has write-watched.
		RegionBits shadow(before);
		RegionBits expected;
		size_t     at = 0;
		bool       ok = true;
		for (size_t i = 0; i < parts.size(); i++) {
			const auto [start, end] = GetPageRange(parts[i].vaddr - m_cpu_addr, parts[i].size);
			for (auto page = start; page < end;) {
				if (!shadow.Get(page)) {
					page++;
					continue;
				}
				auto last = page + 1;
				while (last < end && shadow.Get(last)) {
					last++;
				}
				ok = ok && at < emitted.size() && emitted[at].index == first_index + i &&
				     emitted[at].address == m_cpu_addr + page * TRACKER_PAGE_SIZE &&
				     emitted[at].bytes == (last - page) * TRACKER_PAGE_SIZE;
				at++;
				expected.SetRange(page, last);
				page = last;
			}
			shadow.UnsetRange(start, end);
		}
		ok = ok && at == emitted.size();
		for (size_t page = 0; ok && page < TRACKER_REGION_PAGES; page++) {
			ok = shadow.Get(page) == m_cpu_dirty.Get(page);
		}
		const auto fail = [&](const char* what, size_t page, unsigned per_range, unsigned batched) {
			if (report == nullptr) {
				EXIT("RegionManager: batched upload walk differs from the per-range walk: %s, "
				     "region=0x%" PRIx64 " page=%zu\n",
				     what, m_cpu_addr, page);
			}
			if (report->mismatch[0] == 0) {
				std::snprintf(report->mismatch, sizeof(report->mismatch),
				              "%s, region=0x%" PRIx64 " page=%zu address=0x%" PRIx64
				              " per-range=%u batched=%u pieces=%zu",
				              what, m_cpu_addr, page, m_cpu_addr + page * TRACKER_PAGE_SIZE,
				              per_range, batched, parts.size());
			}
		};
		if (!ok) {
			fail("dirty bits or upload ranges differ", 0, 0, 0);
		}
		for (size_t page = 0; page < TRACKER_REGION_PAGES; page++) {
			if (expected.Get(page) != taken.Get(page)) {
				fail("the pages protected are not the pages whose dirty bit was cleared", page,
				     expected.Get(page) ? 1 : 0, taken.Get(page) ? 1 : 0);
				break;
			}
			// A cleared bit means the next write must fault.
			if (expected.Get(page) &&
			    !m_page_manager.IsWatched(m_cpu_addr + page * TRACKER_PAGE_SIZE)) {
				fail("a page whose dirty bit was cleared is not watched", page, 1, 0);
				break;
			}
		}
	}

	TrackingSpinLock lock;

private:
	// The CPU-dirty bits of [start, end) are being cleared by an upload: pages among them that
	// fault-ahead marked are counted, lose their mark and, for the Run shape, one credit.
	void ConsumeAhead(size_t start, size_t end) noexcept {
		for (auto [first, last] = m_ahead.FirstRangeFrom(start); first < end;
		     std::tie(first, last) = m_ahead.FirstRangeFrom(last)) {
			last = std::min(last, end);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::FaAheadUploaded, last - first);
			if (m_run_credit != nullptr) {
				for (auto page = first; page < last; page++) {
					m_run_credit[page] -= m_run_credit[page] != 0 ? 1 : 0;
				}
			}
			if (m_watch != nullptr) [[unlikely]] {
				for (auto page = first; page < last; page++) {
					m_watch->ahead_uploaded.push_back(m_cpu_addr + page * TRACKER_PAGE_SIZE);
				}
			}
			m_ahead.UnsetRange(first, last);
		}
		m_ahead_any = m_ahead.Any();
	}

	// CPU-dirty pages are not write-watched; GPU-dirty pages are read-watched.
	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (!changed.None()) {
			m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
		}
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	RegionBits   m_gpu_dirty;
	// Fault-ahead. All of it is written under `lock`; without fault-ahead m_ahead_any stays false
	// and nothing else is touched.
	RegionBits                 m_ahead; // CPU-dirty by fault-ahead, not by a fault of its own.
	bool                       m_ahead_any = false;
	std::unique_ptr<uint8_t[]> m_run_credit; // Shape::Run: uploads left before a page must fault again.
	FaultAheadWatch*           m_watch = nullptr; // KYTY_FAULT_AHEAD_VERIFY.
	RegionBits                 m_gpu_touched;     // Only with m_watch, see TakeGpuTouched.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
