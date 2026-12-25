#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/abSwitch.h"
#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionManager.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

namespace Libs::Graphics {

class MemoryTracker final {
public:
	explicit MemoryTracker(PageManager& page_manager);
	~MemoryTracker();

	KYTY_CLASS_NO_COPY(MemoryTracker);

	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	// Removes protection from a range and flushes GPU-owned data when required.
	template <typename Flush>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			const bool should_flush = [&] {
				// Perform both the GPU modification check and CPU state change with the lock in
				// case the GPU thread is racing to mark the page modified. If a flush is needed,
				// on_flush performs the CPU state change.
				std::scoped_lock lock(manager->lock);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
					return true;
				}
				manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
				return false;
			}();
			if (should_flush) {
				on_flush();
			}
		});
	}
	// InvalidateRegion for the one page of a guest write fault, with fault-ahead: clean pages
	// around it inside [clip_begin, clip_end) and inside the page's tracker region are marked
	// CPU-dirty with it and become writable in the same protection call
	// (RegionManager::MarkWriteFault has the rules). on_ahead(address, bytes) receives the whole
	// marked run under the region lock, after the pages are marked and before they are writable.
	// A GPU-dirty faulting page is flushed exactly as InvalidateRegion flushes it, and nothing is
	// marked ahead. Returns the number of pages marked beyond the faulting one.
	template <typename Flush, typename Ahead>
	uint32_t InvalidateWriteFault(uint64_t vaddr, const FaultAheadPolicy& policy, uint64_t clip_begin,
	                              uint64_t clip_end, Flush&& on_flush, Ahead&& on_ahead) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		static_assert(std::is_nothrow_invocable_v<Ahead&, uint64_t, uint64_t>);
		ValidateRange(vaddr, 1);
		auto* manager = m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		if (manager == nullptr) {
			return 0; // As InvalidateRegion: no buffer was ever tracked here.
		}
		const auto region = vaddr - vaddr % TRACKER_REGION_SIZE;
		const auto offset = vaddr - region;
		// The clip in offsets of this region; a clip that does not hold the page allows no window.
		auto first = std::max(clip_begin, region);
		auto last  = std::min(clip_end, region + TRACKER_REGION_SIZE);
		if (first > vaddr || last <= vaddr) {
			first = last = vaddr;
		}
		uint32_t   ahead        = 0;
		const bool should_flush = [&] {
			std::scoped_lock lock(manager->lock);
			if (manager->IsModified<DirtySource::Gpu>(offset, 1)) {
				return true;
			}
			ahead = manager->MarkWriteFault(offset, policy, first - region, last - region, on_ahead);
			return false;
		}();
		if (should_flush) {
			on_flush();
		}
		return ahead;
	}

	// KYTY_FAULT_RECORD: RegionManager::WindowMask for the page of a write fault that is about to
	// be handled, with the clip InvalidateWriteFault would use.
	[[nodiscard]] uint32_t FaultWindowMask(uint64_t vaddr, uint64_t clip_begin, uint64_t clip_end,
	                                       uint64_t& state) {
		ValidateRange(vaddr, 1);
		auto* manager = m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		if (manager == nullptr) {
			state = FaultRecord::FLAG_NO_REGION;
			return 0;
		}
		const auto region = vaddr - vaddr % TRACKER_REGION_SIZE;
		auto       first  = std::max(clip_begin, region);
		auto       last   = std::min(clip_end, region + TRACKER_REGION_SIZE);
		if (first > vaddr || last <= vaddr) {
			first = last = vaddr;
		}
		std::scoped_lock lock(manager->lock);
		return manager->WindowMask(vaddr - region, first - region, last - region, state);
	}

	// KYTY_FAULT_AHEAD_VERIFY: every region, existing and future, reports to `watch`.
	void SetFaultAheadWatch(FaultAheadWatch* watch);
	// func(RegionManager&, offset) under the lock of the region that holds vaddr; false when the
	// region does not exist.
	template <typename Func>
	bool WithRegionLocked(uint64_t vaddr, Func&& func) {
		ValidateRange(vaddr, 1);
		auto* manager = m_regions[vaddr / TRACKER_REGION_SIZE].load(std::memory_order_acquire);
		if (manager == nullptr) {
			return false;
		}
		std::scoped_lock lock(manager->lock);
		func(*manager, vaddr % TRACKER_REGION_SIZE);
		return true;
	}

#if KYTY_BUILD == KYTY_BUILD_DEBUG
	void ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                           const char* operation) const noexcept;
	void ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                               const char* operation);
#else
	void ValidateGpuDirtyPages(const RangeSet&, uint64_t, uint64_t, const char*) const noexcept {}
	void ValidateGpuDirtyOwnership(const RangeSet&, uint64_t, uint64_t, const char*) {}
#endif

	template <bool clear, typename Func>
	void ForEachDownloadRange(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			manager->ForEachModifiedRange<DirtySource::Gpu, false>(offset, bytes, func);
			if constexpr (clear) {
				manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
			}
		});
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		// A read-only binding of pages the CPU has not written since their last upload has nothing
		// to upload: look without the region locks (AbSwitch UPLOAD_PRECHECK). A CPU write marks
		// its page before the guest submits the commands that read it, so the command processor
		// sees the mark; a write after the look waits for the next synchronization, as it would
		// with the locks.
		if (!is_written && Common::AbSwitch::Enabled(Common::AbSwitch::UPLOAD_PRECHECK) &&
		    IsUploaded(vaddr, size)) {
			upload_func();
			return;
		}
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!is_written && !manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			manager->lock.lock();
			manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
			if (!is_written) {
				manager->lock.unlock();
			}
		});
		upload_func();
		if (is_written) {
			Iterate<false>(vaddr, size,
			               [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
				               manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
				               manager->lock.unlock();
			               });
		}
	}

	// KYTY_BDA_PROTECT_BATCH (2026-12-24, package W3). ForEachUploadRange(part, false, ...) for
	// every part, in order, with the parts of one tracker region handled in one hold of the
	// region's lock and one page-manager pass (RegionManager::TakeCpuDirtyBatched). The ranges go
	// to range_func(part index, address, bytes) in the order the per-part calls would give them.
	// Like those calls it first looks without the lock; a write after the look waits for the next
	// synchronization. A missing region is created and starts CPU-dirty, as there.
	// Returns the region passes made.
	template <typename RangeFunc>
	uint32_t ForEachUploadRangeBatched(std::span<const UploadPart> parts,
	                                   const WatchBatchOptions& options, WatchBatchReport* report,
	                                   RangeFunc&& range_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, size_t, uint64_t, uint64_t>);
		uint32_t passes = 0;
		for (size_t begin = 0; begin < parts.size();) {
			const auto index = parts[begin].vaddr / TRACKER_REGION_SIZE;
			auto       end   = begin;
			for (; end < parts.size() && parts[end].vaddr / TRACKER_REGION_SIZE == index; end++) {
				ValidateRange(parts[end].vaddr, parts[end].size);
			}
			auto* manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr) {
				manager = GetOrCreateRegion(index);
			}
			const auto group    = parts.subspan(begin, end - begin);
			const bool modified = std::any_of(group.begin(), group.end(), [&](const UploadPart& part) {
				return manager->template IsModified<DirtySource::Cpu>(
				    part.vaddr % TRACKER_REGION_SIZE, part.size);
			});
			if (modified) {
				std::scoped_lock lock(manager->lock);
				manager->TakeCpuDirtyBatched(group, begin, options, report, range_func);
				passes++;
			}
			begin = end;
		}
		return passes;
	}

	// No CPU-modified page in the range, and every region tracked (a new region starts dirty).
	// Looks without the region locks.
	[[nodiscard]] bool IsUploaded(uint64_t vaddr, uint64_t size) const noexcept {
		ValidateRange(vaddr, size);
		uint64_t remaining = size;
		uint64_t index     = vaddr / TRACKER_REGION_SIZE;
		uint64_t offset    = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto  bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			const auto* manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr ||
			    manager->template IsModified<DirtySource::Cpu>(offset, bytes)) {
				return false;
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return true;
	}

	struct RegionState {
		bool cpu_modified = false;
		bool gpu_modified = false;
	};
	// The two dirty tests in one pass, one lock per region: a small read binding asked the same
	// bitsets three times (IsUploaded, IsRegionGpuModified, IsRegionCpuModified). A region created
	// here starts CPU-dirty, as IsRegionCpuModified would make it.
	[[nodiscard]] RegionState QueryRegionState(uint64_t vaddr, uint64_t size) {
		ValidateRange(vaddr, size);
		RegionState state;
		uint64_t    remaining = size;
		uint64_t    index     = vaddr / TRACKER_REGION_SIZE;
		uint64_t    offset    = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr) {
				manager = GetOrCreateRegion(index);
			}
			{
				std::scoped_lock lock(manager->lock);
				state.cpu_modified |= manager->template IsModified<DirtySource::Cpu>(offset, bytes);
				state.gpu_modified |= manager->template IsModified<DirtySource::Gpu>(offset, bytes);
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return state;
	}

private:
	static constexpr size_t REGION_COUNT = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;

	template <bool create, typename Func>
	bool Iterate(uint64_t vaddr, uint64_t size, Func&& func) {
		ValidateRange(vaddr, size);
		using Result = std::invoke_result_t<Func, RegionManager*, uint64_t, uint64_t>;
		constexpr bool returns_bool = std::is_same_v<Result, bool>;
		uint64_t       remaining    = size;
		uint64_t       index        = vaddr / TRACKER_REGION_SIZE;
		uint64_t       offset       = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr && create) {
				manager = GetOrCreateRegion(index);
			}
			if (manager != nullptr) {
				if constexpr (returns_bool) {
					if (func(manager, offset, bytes)) {
						return true;
					}
				} else {
					func(manager, offset, bytes);
				}
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return false;
	}

	static void    ValidateRange(uint64_t vaddr, uint64_t size);
	RegionManager* GetOrCreateRegion(uint64_t index);

	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	PageManager&                                   m_page_manager;
	FaultAheadWatch*                               m_fault_ahead_watch = nullptr; // Under m_region_mutex.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
