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
#include <string>

namespace Libs::Graphics {

namespace {

// An image VMA placed outside device-local memory counts as host memory (MemoryGauges).
[[nodiscard]] MemoryGauges::Kind ImageGaugeKind(VmaAllocator allocator, VmaAllocation allocation) {
	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(allocator, allocation, &properties);
	return (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 ? MemoryGauges::KindImage
	                                                                 : MemoryGauges::KindHostMemory;
}

} // namespace

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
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
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	ReleaseImagePool();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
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

		vk::Image::CType native_image = VK_NULL_HANDLE;
		VmaAllocationInfo allocation_info {};
		const auto       result       = static_cast<vk::Result>(vmaCreateImage(
            allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info,
            &native_image, &image.allocation, &allocation_info));
		image.image                   = native_image;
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
	if (image.poolable && Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_POOL)) {
		std::scoped_lock lock(m_image_pool_mutex);
		m_image_pool.push_back({image.format, image.image_type, image.extent, image.layers,
		                        image.mip_levels, image.samples, image.usage, image.flags,
		                        image.image, image.allocation, allocation.size});
		m_image_pool_bytes += allocation.size;
		MemoryGauges::Add(MemoryGauges::KindImagePool, static_cast<int64_t>(allocation.size), 1);
		while (m_image_pool_bytes > IMAGE_POOL_BYTES) {
			const auto& oldest = m_image_pool.front();
			vmaDestroyImage(allocator, oldest.image, oldest.allocation);
			m_image_pool_bytes -= oldest.bytes;
			MemoryGauges::Add(MemoryGauges::KindImagePool, -static_cast<int64_t>(oldest.bytes), -1);
			m_image_pool.pop_front();
		}
	} else {
		vmaDestroyImage(allocator, image.image, image.allocation);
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
