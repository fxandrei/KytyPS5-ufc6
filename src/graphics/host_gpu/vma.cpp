#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/abSwitch.h"
#include "common/assert.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/memoryGauges.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vulkan/vulkan_format_traits.hpp>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // IWYU pragma: keep (SetThreadDescription)
#endif

namespace Libs::Graphics {

namespace {

// KYTY_FRAME_TRACE (2026-12-23): VMA's own vkAllocateMemory / vkFreeMemory calls as VkMemory spans
// (a new memory block or a dedicated allocation). The wrappers forward unchanged; with the trace
// window closed they add one relaxed load to a driver call.
PFN_vkAllocateMemory  g_allocate_memory = nullptr;
PFN_vkFreeMemory      g_free_memory     = nullptr;
thread_local uint64_t t_free_bytes      = 0;
thread_local uint32_t t_free_type       = 0;

VKAPI_ATTR VkResult VKAPI_CALL TracedAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                                    const VkAllocationCallbacks* callbacks,
                                                    VkDeviceMemory*              memory) {
	namespace FT = Common::FrameTrace;
	if (!FT::Open(FT::DetailVkMemory)) [[likely]] {
		return g_allocate_memory(device, info, callbacks, memory);
	}
	bool dedicated = false;
	for (const auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr;
	     next             = next->pNext) {
		dedicated |= next->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
	}
	FT::Emit(FT::Event::VkMemoryBegin, info->allocationSize,
	         FT::MemoryB(FT::MemoryDeviceAlloc, dedicated, false, info->memoryTypeIndex, 0, 0));
	const VkResult result = g_allocate_memory(device, info, callbacks, memory);
	FT::Note(FT::DetailVkMemory, FT::Event::VkMemoryEnd, info->allocationSize,
	         FT::MemoryB(FT::MemoryDeviceAlloc, dedicated, result != VK_SUCCESS,
	                     info->memoryTypeIndex, 0, result));
	return result;
}

// VMA calls this right before its vkFreeMemory, on the same thread, with the size it freed.
void VKAPI_CALL NoteFreeMemory(VmaAllocator /*allocator*/, uint32_t memory_type,
                               VkDeviceMemory /*memory*/, VkDeviceSize size, void* /*user_data*/) {
	namespace FT = Common::FrameTrace;
	if (FT::Open(FT::DetailVkMemory)) [[unlikely]] {
		t_free_bytes = size;
		t_free_type  = memory_type;
		FT::Emit(FT::Event::VkMemoryBegin, size,
		         FT::MemoryB(FT::MemoryDeviceFree, false, false, memory_type, 0, 0));
	}
}

VKAPI_ATTR void VKAPI_CALL TracedFreeMemory(VkDevice device, VkDeviceMemory memory,
                                            const VkAllocationCallbacks* callbacks) {
	g_free_memory(device, memory, callbacks);
	namespace FT = Common::FrameTrace;
	if (FT::Open(FT::DetailVkMemory)) [[unlikely]] {
		FT::Emit(FT::Event::VkMemoryEnd, t_free_bytes,
		         FT::MemoryB(FT::MemoryDeviceFree, false, false, t_free_type, 0, 0));
	}
}

// An image VMA placed outside device-local memory counts as host memory (MemoryGauges).
[[nodiscard]] MemoryGauges::Kind ImageGaugeKind(VmaAllocator allocator, VmaAllocation allocation) {
	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(allocator, allocation, &properties);
	return (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 ? MemoryGauges::KindImage
	                                                                 : MemoryGauges::KindHostMemory;
}

// vmaDestroyImage as a VkMemory span (a freed block's vkFreeMemory nests inside).
void TracedDestroyImage(VmaAllocator allocator, VkImage image, VmaAllocation allocation,
                        uint64_t bytes) {
	namespace FT      = Common::FrameTrace;
	const bool traced = FT::Open(FT::DetailVkMemory);
	const auto b      = FT::MemoryB(FT::MemoryImageDestroy, false, false, 0, 0, 0);
	if (traced) [[unlikely]] {
		FT::Emit(FT::Event::VkMemoryBegin, bytes, b);
	}
	vmaDestroyImage(allocator, image, allocation);
	if (traced) [[unlikely]] {
		FT::Note(FT::DetailVkMemory, FT::Event::VkMemoryEnd, bytes, b);
	}
}

// KYTY_IMAGE_RECLAIM=<MiB>: the reclaim queue's byte limit, read once. Unset, 0 or not a number:
// off (GraphicContext::EnableImageReclaim is not called with a limit, no thread starts).
[[nodiscard]] uint64_t ImageReclaimLimitFromEnvironment() {
	static const uint64_t limit = [] {
		const char* value = std::getenv("KYTY_IMAGE_RECLAIM");
		if (value == nullptr) {
			return uint64_t {0};
		}
		constexpr uint64_t max_mib = 16384;
		return std::min<uint64_t>(std::strtoull(value, nullptr, 10), max_mib) << 20u;
	}();
	return limit;
}

// KYTY_IMAGE_RECLAIM_STATS=1: an "image-reclaim:" line at most once a second while the reclaim
// counters move (cumulative values), printed by the worker. Read once; no effect with reclaim off.
[[nodiscard]] bool ImageReclaimStatsEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_IMAGE_RECLAIM_STATS");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

// About the device bytes of an image, without asking the driver: texel blocks of every layer and
// sample, a mip chain as one third more, no alignment. Only DrainImageReclaimIfTight reads it.
[[nodiscard]] uint64_t EstimateImageBytes(const vk::ImageCreateInfo& info) {
	const auto     block    = vk::blockExtent(info.format);
	const uint64_t block_x  = std::max<uint64_t>(block[0], 1);
	const uint64_t block_y  = std::max<uint64_t>(block[1], 1);
	const uint64_t blocks_x = (info.extent.width + block_x - 1) / block_x;
	const uint64_t blocks_y = (info.extent.height + block_y - 1) / block_y;
	uint64_t       bytes    = blocks_x * blocks_y * info.extent.depth * info.arrayLayers *
	                          static_cast<uint32_t>(info.samples) * vk::blockSize(info.format);
	if (info.mipLevels > 1) {
		bytes += bytes / 3;
	}
	return bytes;
}

} // namespace

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	const auto native_device        = static_cast<VkDevice>(device);
	g_allocate_memory = reinterpret_cast<PFN_vkAllocateMemory>(
	    functions.vkGetDeviceProcAddr(native_device, "vkAllocateMemory"));
	g_free_memory = reinterpret_cast<PFN_vkFreeMemory>(
	    functions.vkGetDeviceProcAddr(native_device, "vkFreeMemory"));
	EXIT_IF(g_allocate_memory == nullptr || g_free_memory == nullptr);
	functions.vkAllocateMemory = TracedAllocateMemory;
	functions.vkFreeMemory     = TracedFreeMemory;
	static const VmaDeviceMemoryCallbacks memory_callbacks {.pfnAllocate = nullptr,
	                                                        .pfnFree     = NoteFreeMemory,
	                                                        .pUserData   = nullptr};

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions       = &functions;
	info.pDeviceMemoryCallbacks = &memory_callbacks;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	const auto* block_size = std::getenv("KYTY_VMA_BLOCK_MIB");
	if (block_size == nullptr || std::strcmp(block_size, "64") == 0) {
		// Senaxx ec6c3f184: smaller allocator blocks. Default since 2026-12-07 (every 4K run of
		// 2026-12-05..07 used it); KYTY_VMA_BLOCK_MIB=256 restores VMA's default block size.
		info.preferredLargeHeapBlockSize = 64ull * 1024 * 1024;
	}
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	// KYTY_IMAGE_RECLAIM: the worker starts here, before the first image and before any core
	// placement change (that moves only threads that exist).
	if (const uint64_t reclaim_limit = ImageReclaimLimitFromEnvironment(); reclaim_limit != 0) {
		EnableImageReclaim(reclaim_limit);
		// Without VK_EXT_memory_budget usage reads 0: no ceiling, no tight-budget drain.
		const char* note =
		    CanReportMemoryUsage() ? "" : " (no usage: only the limit bounds the queue)";
		std::printf("image-reclaim: on limit_bytes=%" PRIu64 " budget_ext=%d stats=%d%s\n",
		            reclaim_limit, CanReportMemoryUsage() ? 1 : 0,
		            ImageReclaimStatsEnabled() ? 1 : 0, note);
		std::fflush(stdout);
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	// First: no image may be left with the reclaim worker when the allocator goes.
	StopImageReclaim();
	if (allocator == nullptr) {
		return;
	}
	ReleaseImagePool();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::EnableImageReclaim(uint64_t limit_bytes) {
	EXIT_IF(allocator == nullptr || m_reclaim_thread.joinable());
	if (limit_bytes == 0 || allocator == nullptr || m_reclaim_thread.joinable()) {
		return;
	}
	{
		std::scoped_lock lock(m_reclaim_mutex);
		m_reclaim_limit.store(limit_bytes, std::memory_order_relaxed);
	}
	m_reclaim_thread = std::jthread([this](std::stop_token stop) { ReclaimLoop(stop); });
}

void GraphicContext::StopImageReclaim() {
	bool was_on = false;
	{
		std::scoped_lock lock(m_reclaim_mutex);
		was_on = m_reclaim_limit.load(std::memory_order_relaxed) != 0;
		// Closed: Retire reads the limit again under this mutex, so nothing is queued from here on
		// and a delete after the join destroys its image on the caller.
		m_reclaim_limit.store(0, std::memory_order_relaxed);
		m_reclaim_hold = false;
	}
	if (m_reclaim_thread.joinable()) {
		m_reclaim_thread.request_stop();
		m_reclaim_thread.join(); // The loop empties the queue before it returns.
	}
	EXIT_IF(!m_reclaim_queue.empty());
	if (was_on) {
		PrintImageReclaimStats(true);
	}
}

void GraphicContext::HoldImageReclaim(bool hold) {
	{
		std::scoped_lock lock(m_reclaim_mutex);
		m_reclaim_hold = hold;
	}
	m_reclaim_wake.notify_all();
}

void GraphicContext::Retire(vk::Image image, VmaAllocation allocation, uint64_t bytes,
                            bool dedicated) {
	// Off (KYTY_IMAGE_RECLAIM unset): the limit is 0 and what is left is the TracedDestroyImage
	// call DeleteImage made here before, at the same place and under the same lock.
	if (m_reclaim_limit.load(std::memory_order_relaxed) != 0) {
		auto&          counters = m_reclaim_counters;
		const uint64_t ceiling  = m_reclaim_ceiling.load(std::memory_order_relaxed);
		if (!dedicated) {
			// A sub-allocated image costs about 1 us to destroy, and its region has to be free
			// for the next small image: queued, VMA would allocate a block the switch-off run
			// never needs.
			counters.inline_small.fetch_add(1, std::memory_order_relaxed);
		} else if (ceiling != UINT64_MAX && GetDeviceMemoryUsage() >= ceiling) {
			// VMA's live usage, which counts the queue: at the ceiling nothing more may wait.
			// (VMA has no budget test for these allocations, so a later one would not fail.)
			counters.inline_ceiling.fetch_add(1, std::memory_order_relaxed);
		} else {
			std::unique_lock lock(m_reclaim_mutex);
			// Read again under the mutex: StopImageReclaim closes the queue there.
			const uint64_t limit = m_reclaim_limit.load(std::memory_order_relaxed);
			if (limit != 0 && bytes <= limit && m_reclaim_bytes <= limit - bytes) {
				const bool wake = m_reclaim_queue.empty();
				m_reclaim_queue.push_back({image, allocation, bytes});
				m_reclaim_bytes += bytes;
				m_reclaim_queued.store(m_reclaim_bytes, std::memory_order_relaxed);
				counters.queued.fetch_add(1, std::memory_order_relaxed);
				counters.queued_bytes.fetch_add(bytes, std::memory_order_relaxed);
				if (m_reclaim_bytes > counters.peak_bytes.load(std::memory_order_relaxed)) {
					counters.peak_bytes.store(m_reclaim_bytes, std::memory_order_relaxed);
				}
				lock.unlock();
				// Only an empty queue can have a sleeping worker: it tests the queue again under
				// the mutex before it sleeps (HoldImageReclaim or a drain wakes a held queue).
				if (wake) {
					m_reclaim_wake.notify_one();
				}
				return;
			}
			if (limit != 0) {
				counters.inline_overflow.fetch_add(1, std::memory_order_relaxed);
			}
		}
	}
	TracedDestroyImage(allocator, image, allocation, bytes);
}

void GraphicContext::ReclaimLoop(std::stop_token stop) {
	KYTY_PROFILER_THREAD("ImageReclaim");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// The frame trace's thread file and the per-thread CPU columns read this name.
	SetThreadDescription(GetCurrentThread(), L"KytyImageReclaim");
#endif
	using Clock            = std::chrono::steady_clock;
	auto&      counters    = m_reclaim_counters;
	const bool print_stats = ImageReclaimStatsEnabled();
	auto       next_print  = Clock::now() + std::chrono::seconds(1);
	uint64_t   printed     = 0; // The counters' sum at the last statistics line.
	// Called with the mutex held. A drain overrides a test hold.
	const auto ready = [this] {
		return !m_reclaim_queue.empty() && (!m_reclaim_hold || m_reclaim_drains != 0);
	};
	std::unique_lock lock(m_reclaim_mutex);
	for (;;) {
		if (print_stats) {
			(void)m_reclaim_wake.wait_until(lock, stop, next_print, ready);
			if (const auto now = Clock::now(); now >= next_print) {
				next_print           = now + std::chrono::seconds(1);
				const uint64_t moved = counters.queued.load(std::memory_order_relaxed) +
				                       counters.freed.load(std::memory_order_relaxed) +
				                       counters.inline_small.load(std::memory_order_relaxed) +
				                       counters.inline_overflow.load(std::memory_order_relaxed) +
				                       counters.inline_ceiling.load(std::memory_order_relaxed) +
				                       counters.drains.load(std::memory_order_relaxed);
				if (moved != printed) {
					printed = moved;
					lock.unlock();
					PrintImageReclaimStats(false);
					lock.lock();
				}
			}
		} else {
			(void)m_reclaim_wake.wait(lock, stop, ready);
		}
		const bool stopping = stop.stop_requested();
		if (m_reclaim_queue.empty() || (!stopping && !ready())) {
			if (stopping) {
				return; // Nothing left: a stop empties the queue first, whatever the hold.
			}
			continue; // A timed wake-up for the statistics line.
		}
		const RetiredImage item = m_reclaim_queue.front();
		m_reclaim_queue.pop_front();
		m_reclaim_busy = true;
		lock.unlock();
		const auto begin = Clock::now();
		TracedDestroyImage(allocator, item.image, item.allocation, item.bytes);
		const auto elapsed =
		    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin);
		lock.lock();
		// After the free, not at the pop: the bytes were allocated until now.
		m_reclaim_bytes -= item.bytes;
		m_reclaim_queued.store(m_reclaim_bytes, std::memory_order_relaxed);
		m_reclaim_busy = false;
		counters.freed.fetch_add(1, std::memory_order_relaxed);
		counters.freed_ns.fetch_add(static_cast<uint64_t>(elapsed.count()),
		                            std::memory_order_relaxed);
		if (m_reclaim_queue.empty()) {
			m_reclaim_idle.notify_all();
		}
	}
}

void GraphicContext::DrainImageReclaim() {
	std::unique_lock lock(m_reclaim_mutex);
	if (m_reclaim_queue.empty() && !m_reclaim_busy) {
		return; // Also the whole call with reclaim off or stopped.
	}
	const auto begin = std::chrono::steady_clock::now();
	++m_reclaim_drains; // The worker runs for a waiting caller even while a test holds it.
	m_reclaim_wake.notify_all();
	m_reclaim_idle.wait(lock, [this] { return m_reclaim_queue.empty() && !m_reclaim_busy; });
	--m_reclaim_drains;
	const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
	    std::chrono::steady_clock::now() - begin);
	m_reclaim_counters.drains.fetch_add(1, std::memory_order_relaxed);
	m_reclaim_counters.drain_ns.fetch_add(static_cast<uint64_t>(elapsed.count()),
	                                      std::memory_order_relaxed);
}

void GraphicContext::DrainImageReclaimWhenTight(uint64_t wanted_bytes) {
	// Usage counts the queued bytes too. Without VK_EXT_memory_budget it reads 0 and the budget is
	// the heap size, so only a request larger than the heap drains.
	const uint64_t usage  = GetDeviceMemoryUsage();
	const uint64_t budget = GetTotalMemoryBudget();
	if (wanted_bytes > budget || usage > budget - wanted_bytes) {
		DrainImageReclaim();
	}
}

GraphicContext::ImageReclaimStats GraphicContext::GetImageReclaimStats() const {
	const auto&       counters = m_reclaim_counters;
	ImageReclaimStats stats;
	std::scoped_lock  lock(m_reclaim_mutex);
	stats.queued          = counters.queued.load(std::memory_order_relaxed);
	stats.queued_bytes    = counters.queued_bytes.load(std::memory_order_relaxed);
	stats.freed           = counters.freed.load(std::memory_order_relaxed);
	stats.freed_ns        = counters.freed_ns.load(std::memory_order_relaxed);
	stats.inline_small    = counters.inline_small.load(std::memory_order_relaxed);
	stats.inline_overflow = counters.inline_overflow.load(std::memory_order_relaxed);
	stats.inline_ceiling  = counters.inline_ceiling.load(std::memory_order_relaxed);
	stats.drains          = counters.drains.load(std::memory_order_relaxed);
	stats.drain_ns        = counters.drain_ns.load(std::memory_order_relaxed);
	stats.peak_bytes      = counters.peak_bytes.load(std::memory_order_relaxed);
	stats.pending         = m_reclaim_queue.size() + (m_reclaim_busy ? 1u : 0u);
	stats.pending_bytes   = m_reclaim_bytes;
	return stats;
}

// "image-reclaim: unix_ms=..." with cumulative counters: once a second from the worker with
// KYTY_IMAGE_RECLAIM_STATS=1 (final=0), and once when the reclaim stops (final=1; a quick_exit
// never gets there).
void GraphicContext::PrintImageReclaimStats(bool at_stop) const {
	const auto stats   = GetImageReclaimStats();
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	std::printf("image-reclaim: unix_ms=%lld final=%d queued=%llu queued_bytes=%llu freed=%llu "
	            "freed_us=%llu inline_small=%llu inline_overflow=%llu inline_ceiling=%llu "
	            "drains=%llu drain_us=%llu pending=%llu pending_bytes=%llu peak_bytes=%llu\n",
	            static_cast<long long>(unix_ms), at_stop ? 1 : 0,
	            static_cast<unsigned long long>(stats.queued),
	            static_cast<unsigned long long>(stats.queued_bytes),
	            static_cast<unsigned long long>(stats.freed),
	            static_cast<unsigned long long>(stats.freed_ns / 1000),
	            static_cast<unsigned long long>(stats.inline_small),
	            static_cast<unsigned long long>(stats.inline_overflow),
	            static_cast<unsigned long long>(stats.inline_ceiling),
	            static_cast<unsigned long long>(stats.drains),
	            static_cast<unsigned long long>(stats.drain_ns / 1000),
	            static_cast<unsigned long long>(stats.pending),
	            static_cast<unsigned long long>(stats.pending_bytes),
	            static_cast<unsigned long long>(stats.peak_bytes));
	std::fflush(stdout);
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	static const bool trace_heaps = [] {
		const auto* setting = std::getenv("KYTY_VMA_HEAP_STATS");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	if (trace_heaps) {
		using namespace std::chrono;
		static thread_local auto next_sample = steady_clock::time_point::min();
		const auto now = steady_clock::now();
		if (now >= next_sample) {
			next_sample = now + seconds(1);
			const auto unix_ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch());
			for (uint32_t heap = 0; heap < count; ++heap) {
				const auto& budget = budgets[heap];
				std::printf("vma-heap: unix_ms=%" PRId64 " heap=%u usage=%" PRIu64
				            " budget=%" PRIu64 " allocated=%" PRIu64 " blocks=%" PRIu64 "\n",
				            static_cast<int64_t>(unix_ms.count()), heap, budget.usage, budget.budget,
				            budget.statistics.allocationBytes, budget.statistics.blockBytes);
			}
			// Live allocations by owner, bytes/count (MemoryGauges).
			static constexpr const char* names[MemoryGauges::KindCount] = {
			    "image", "pool", "guest", "device", "stream", "upload", "download", "host"};
			std::string line = fmt::format("vma-owners: unix_ms={}",
			                               static_cast<int64_t>(unix_ms.count()));
			for (uint32_t kind = 0; kind < MemoryGauges::KindCount; ++kind) {
				line += fmt::format(" {}={}/{}", names[kind],
				                    MemoryGauges::g_bytes[kind].load(std::memory_order_relaxed),
				                    MemoryGauges::g_count[kind].load(std::memory_order_relaxed));
			}
			// KYTY_IMAGE_RECLAIM: images waiting for the worker have left every gauge above but are
			// still allocated. The field exists only while the switch is on.
			if (ImageReclaimEnabled()) {
				const auto reclaim = GetImageReclaimStats();
				line += fmt::format(" reclaim={}/{}", reclaim.pending_bytes, reclaim.pending);
			}
			std::printf("%s\n", line.c_str());
		}
	}
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	// A pooled image has only these parameters; its contents are undefined, as for a new one.
	const bool poolable = image_info.pNext == nullptr &&
	                      image_info.tiling == vk::ImageTiling::eOptimal &&
	                      image_info.initialLayout == vk::ImageLayout::eUndefined &&
	                      image_info.sharingMode == vk::SharingMode::eExclusive;
	if (poolable) {
		std::scoped_lock lock(m_image_pool_mutex);
		const auto       pooled = std::ranges::find_if(m_image_pool, [&](const PooledImage& p) {
            return p.format == image_info.format && p.image_type == image_info.imageType &&
                   p.extent == image_info.extent && p.layers == image_info.arrayLayers &&
                   p.mip_levels == image_info.mipLevels &&
                   p.samples == static_cast<uint32_t>(image_info.samples) &&
                   p.usage == image_info.usage && p.flags == image_info.flags;
        });
		if (pooled != m_image_pool.end()) {
			image.image      = pooled->image;
			image.allocation = pooled->allocation;
			m_image_pool_bytes -= pooled->bytes;
			const auto bytes = static_cast<int64_t>(pooled->bytes);
			MemoryGauges::Add(MemoryGauges::KindImagePool, -bytes, -1);
			MemoryGauges::Add(ImageGaugeKind(allocator, image.allocation), bytes, 1);
			m_image_pool.erase(pooled);
		}
	}
	if (image.image == nullptr) {
		VmaAllocationCreateInfo alloc_info {};
		alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

		// KYTY_IMAGE_RECLAIM: images waiting for the worker still count against the budget, and
		// VMA has no budget test for this allocation that could fail it. Wait for the queue first
		// when the image would not fit. One relaxed load with the queue empty or the switch off.
		if (ImageReclaimQueuedBytes() != 0) [[unlikely]] {
			DrainImageReclaimIfTight(EstimateImageBytes(image_info));
		}

		// KYTY_FRAME_TRACE: begin a = 0 (the size is known once VMA has the requirements).
		namespace FT      = Common::FrameTrace;
		const bool traced = FT::Open(FT::DetailVkMemory);
		if (traced) [[unlikely]] {
			FT::Emit(FT::Event::VkMemoryBegin, 0,
			         FT::MemoryB(FT::MemoryImageCreate, false, false, 0, 0, 0));
		}
		vk::Image::CType native_image = VK_NULL_HANDLE;
		VmaAllocationInfo allocation_info {};
		auto             result       = static_cast<vk::Result>(vmaCreateImage(
            allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info,
            &native_image, &image.allocation, &allocation_info));
		if (result != vk::Result::eSuccess && ImageReclaimEnabled()) [[unlikely]] {
			// KYTY_IMAGE_RECLAIM: out of memory with images possibly still queued. Let the worker
			// free them and try once more (VMA left the image and the allocation null).
			DrainImageReclaim();
			result = static_cast<vk::Result>(
			    vmaCreateImage(allocator,
			                   static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
			                   &alloc_info, &native_image, &image.allocation, &allocation_info));
		}
		image.image                   = native_image;
		if (traced) [[unlikely]] {
			VmaAllocationInfo2 info {};
			if (result == vk::Result::eSuccess) {
				vmaGetAllocationInfo2(allocator, image.allocation, &info);
			}
			FT::Note(FT::DetailVkMemory, FT::Event::VkMemoryEnd, info.allocationInfo.size,
			         FT::MemoryB(FT::MemoryImageCreate, info.dedicatedMemory != VK_FALSE,
			                     result != vk::Result::eSuccess, info.allocationInfo.memoryType, 0,
			                     static_cast<int32_t>(result)));
		}
		if (result != vk::Result::eSuccess) {
			LogMemoryBudget();
			return false;
		}
		MemoryGauges::Add(ImageGaugeKind(allocator, image.allocation),
		                  static_cast<int64_t>(allocation_info.size), 1);
	}
	image.poolable = poolable;

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	// The GPU no longer uses the image: callers free it once its last tick has completed.
	VmaAllocationInfo allocation {};
	vmaGetAllocationInfo(allocator, image.allocation, &allocation);
	MemoryGauges::Add(ImageGaugeKind(allocator, image.allocation), -static_cast<int64_t>(allocation.size), -1);
	// KYTY_IMAGE_RECLAIM: only an image with its own VkDeviceMemory goes to the worker (that
	// vkFreeMemory is the cost). Off: false, never read; Retire is the destroy made here before.
	bool dedicated = false;
	if (ImageReclaimEnabled()) [[unlikely]] {
		VmaAllocationInfo2 info {};
		vmaGetAllocationInfo2(allocator, image.allocation, &info);
		dedicated = info.dedicatedMemory != VK_FALSE;
	}
	if (image.poolable && Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_POOL)) {
		std::scoped_lock lock(m_image_pool_mutex);
		m_image_pool.push_back({image.format, image.image_type, image.extent, image.layers,
		                        image.mip_levels, image.samples, image.usage, image.flags,
		                        image.image, image.allocation, allocation.size, dedicated});
		m_image_pool_bytes += allocation.size;
		MemoryGauges::Add(MemoryGauges::KindImagePool, static_cast<int64_t>(allocation.size), 1);
		while (m_image_pool_bytes > IMAGE_POOL_BYTES) {
			const auto& oldest = m_image_pool.front();
			Retire(oldest.image, oldest.allocation, oldest.bytes, oldest.dedicated);
			m_image_pool_bytes -= oldest.bytes;
			MemoryGauges::Add(MemoryGauges::KindImagePool, -static_cast<int64_t>(oldest.bytes), -1);
			m_image_pool.pop_front();
		}
	} else {
		Retire(image.image, image.allocation, allocation.size, dedicated);
	}
	image.image      = nullptr;
	image.allocation = nullptr;
}

void GraphicContext::ReleaseImagePool() {
	std::scoped_lock lock(m_image_pool_mutex);
	for (const auto& pooled: m_image_pool) {
		vmaDestroyImage(allocator, pooled.image, pooled.allocation);
		MemoryGauges::Add(MemoryGauges::KindImagePool, -static_cast<int64_t>(pooled.bytes), -1);
	}
	m_image_pool.clear();
	m_image_pool_bytes = 0;
}

} // namespace Libs::Graphics
