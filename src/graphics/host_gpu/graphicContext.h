#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h" // IWYU pragma: export

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <span>
#include <stop_token>
#include <thread>
#include <tuple>
#include <vector>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

struct VulkanImage;

inline constexpr uint32_t VULKAN_TARGET_API_VERSION = VK_API_VERSION_1_3;

struct GraphicContext {
	vk::Instance                       instance                              = nullptr;
	vk::DebugUtilsMessengerEXT         debug_messenger                       = nullptr;
	vk::PhysicalDevice                 physical_device                       = nullptr;
	vk::PhysicalDeviceProperties       physical_device_properties            = {};
	vk::PhysicalDeviceMemoryProperties physical_device_memory_properties     = {};
	vk::Device                         device                                = nullptr;
	VmaAllocator                       allocator                             = nullptr;
	bool                               memory_budget_ext_enabled             = false;
	bool                               compute_subgroup_size_control_enabled = false;
	bool                               shader_image_int64_atomics_enabled    = false;
	bool                               attachment_feedback_loop_enabled      = false;
	bool                               provoking_vertex_last_enabled         = false;
	bool                               maintenance8_enabled                  = false;
	bool                               robust_buffer_access_enabled          = false;
	bool                               ray_query_enabled                     = false;
	// shaderDenormFlushToZeroFloat32 with a 32-bit setting independent of the other widths:
	// modules may declare DenormFlushToZero for 32-bit floats alone (KYTY_RELAXED_FLOAT=3).
	bool                               denorm_flush_float32                  = false;
	bool                               r8_srgb_views                         = false;
	bool                               r8g8_srgb_views                       = false;
	bool                               r4g4b4a4_render_targets               = false;
	bool                               conditional_rendering_enabled         = false;
	bool                               sampler_filter_minmax_enabled         = false;
	bool                               occlusion_queries_enabled             = false;
	bool                               occlusion_query_precise_enabled       = false;
	bool                               host_query_reset_enabled              = false;
	bool                                      checkpoints_enabled                    = false;
	bool                               supports_block_texel_view              = false;
	bool                                      mesh_shader_enabled                   = false;
	vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_shader_properties                = {};
	uint32_t                           subgroup_size                         = 0;
	uint32_t                           min_subgroup_size                     = 0;
	uint32_t                           max_subgroup_size                     = 0;
	uint32_t                           max_push_descriptors                  = 0;
	uint32_t                           device_clock_period_ps                = 0;
	vk::DescriptorSetLayout            image_heap_layout                     = nullptr;
	Common::Mutex                      queue_mutex;
	uint32_t                           queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          queue        = nullptr;

	[[nodiscard]] const vk::PhysicalDeviceProperties& GetPhysicalDeviceProperties() const {
		return physical_device_properties;
	}

	[[nodiscard]] vk::FormatProperties GetFormatProperties(vk::Format format) const {
		std::scoped_lock lock(m_format_properties_mutex);
		auto [it, inserted] = m_format_properties.try_emplace(format);
		if (inserted) {
			physical_device.getFormatProperties(format, &it->second);
		}
		return it->second;
	}

	// Sampled views of format filter linearly, as guest samplers may.
	[[nodiscard]] bool SamplesFiltered(vk::Format format) const {
		constexpr vk::FormatFeatureFlags features =
		    vk::FormatFeatureFlagBits::eSampledImage |
		    vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
		return (GetFormatProperties(format).optimalTilingFeatures & features) == features;
	}

	[[nodiscard]] vk::Result GetImageFormatProperties(vk::Format format, vk::ImageType type,
	                                                  vk::ImageTiling            tiling,
	                                                  vk::ImageUsageFlags        usage,
	                                                  vk::ImageCreateFlags       flags,
	                                                  vk::ImageFormatProperties* properties) const {
		using Key = std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
		                       vk::ImageCreateFlags>;
		std::scoped_lock lock(m_image_format_properties_mutex);
		auto [it, inserted] =
		    m_image_format_properties.try_emplace(Key {format, type, tiling, usage, flags});
		if (inserted) {
			it->second.first = physical_device.getImageFormatProperties(format, type, tiling, usage,
			                                                            flags, &it->second.second);
		}
		if (properties != nullptr) {
			*properties = it->second.second;
		}
		return it->second.first;
	}

	[[nodiscard]] bool SupportsComputeWave64() const noexcept {
		return subgroup_size == 64u || compute_subgroup_size_control_enabled;
	}

	[[nodiscard]] vk::DeviceSize StorageMinAlignment() const {
		const auto alignment = physical_device_properties.limits.minStorageBufferOffsetAlignment;
		return alignment != 0 ? alignment : 1;
	}

	[[nodiscard]] bool CreateAllocator();
	void               DestroyAllocator();
	void               LogMemoryBudget() const;
	[[nodiscard]] bool CanReportMemoryUsage() const noexcept { return memory_budget_ext_enabled; }
	[[nodiscard]] uint64_t GetDeviceMemoryUsage() const;
	[[nodiscard]] uint64_t GetTotalMemoryBudget() const;

	struct HeapUsage {
		uint64_t usage        = 0; // Whole process, as reported by VK_EXT_memory_budget.
		uint64_t budget       = 0;
		uint32_t allocations  = 0;
		bool     device_local = false;
	};
	[[nodiscard]] uint32_t GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const;
	[[nodiscard]] bool     CreateImage(const vk::ImageCreateInfo& info, VulkanImage& image);
	void                   DeleteImage(VulkanImage& image);
	void                   ReleaseImagePool();

	// KYTY_IMAGE_RECLAIM=<MiB> (2026-12-23, default off): DeleteImage hands images with a dedicated
	// allocation to one worker thread instead of destroying them on the caller (the command
	// processor: vmaDestroyImage -> vkFreeMemory cost it 117-218 us each, in bursts of 27-62). The
	// value bounds the bytes waiting in the queue. The caller still destroys the image itself when
	// the queue is at that bound, when device usage is at the ceiling, and for every image VMA
	// sub-allocated. Queued bytes stay allocated until the worker frees them: allocations that
	// would not fit the budget wait for the queue first (DrainImageReclaimIfTight), and the
	// collectors subtract ImageReclaimQueuedBytes() from the usage they plan with. Off: no thread,
	// the limit is 0 and every call below returns at its first test.
	struct ImageReclaimStats {
		uint64_t queued          = 0; // Images handed to the worker,
		uint64_t queued_bytes    = 0; // ... and their bytes.
		uint64_t freed           = 0; // Images the worker destroyed,
		uint64_t freed_ns        = 0; // ... and its time in vmaDestroyImage.
		uint64_t inline_small    = 0; // Destroyed by the caller: not a dedicated allocation,
		uint64_t inline_overflow = 0; // ... the queue was at its byte limit,
		uint64_t inline_ceiling  = 0; // ... device usage was at or above the ceiling.
		uint64_t drains          = 0; // Callers that waited for an empty queue,
		uint64_t drain_ns        = 0; // ... and for how long.
		uint64_t peak_bytes      = 0; // Most bytes queued at once.
		uint64_t pending         = 0; // Images queued or being destroyed now,
		uint64_t pending_bytes   = 0; // ... and their bytes.
	};
	void EnableImageReclaim(uint64_t limit_bytes); // CreateAllocator (the variable) and tests.
	// Closes the queue (later deletes destroy on the caller), lets the worker empty it and joins.
	// DestroyAllocator calls it before anything else.
	void StopImageReclaim();
	// Returns with the queue empty and the worker idle. Not for the worker itself.
	void DrainImageReclaim();
	// Before an allocation of about wanted_bytes: drains when usage (which includes the queue)
	// plus the request would pass the budget. With an empty queue it is one relaxed load.
	void DrainImageReclaimIfTight(uint64_t wanted_bytes) {
		if (m_reclaim_queued.load(std::memory_order_relaxed) != 0) [[unlikely]] {
			DrainImageReclaimWhenTight(wanted_bytes);
		}
	}
	// Device usage (GetDeviceMemoryUsage) from which deletes stop queueing; UINT64_MAX = none.
	void SetImageReclaimCeiling(uint64_t usage_bytes) noexcept {
		m_reclaim_ceiling.store(usage_bytes, std::memory_order_relaxed);
	}
	[[nodiscard]] bool ImageReclaimEnabled() const noexcept {
		return m_reclaim_limit.load(std::memory_order_relaxed) != 0;
	}
	// Bytes still allocated only because the worker has not freed them yet; 0 when off.
	[[nodiscard]] uint64_t ImageReclaimQueuedBytes() const noexcept {
		return m_reclaim_queued.load(std::memory_order_relaxed);
	}
	[[nodiscard]] ImageReclaimStats GetImageReclaimStats() const;
	// Tests: while held the worker leaves the queue alone; a drain or a stop overrides the hold.
	void HoldImageReclaim(bool hold);

	uint32_t screen_width  = 0;
	uint32_t screen_height = 0;

private:
	// Images freed while AbSwitch IMAGE_POOL is on, for reuse by an identical CreateImage.
	struct PooledImage {
		vk::Format           format     = vk::Format::eUndefined;
		vk::ImageType        image_type = vk::ImageType::e2D;
		vk::Extent3D         extent     = {};
		uint32_t             layers     = 0;
		uint32_t             mip_levels = 0;
		uint32_t             samples    = 0;
		vk::ImageUsageFlags  usage      = {};
		vk::ImageCreateFlags flags      = {};
		vk::Image            image      = nullptr;
		VmaAllocation        allocation = nullptr;
		uint64_t             bytes      = 0;
		bool                 dedicated  = false; // Own VkDeviceMemory (KYTY_IMAGE_RECLAIM only).
	};
	static constexpr uint64_t IMAGE_POOL_BYTES = uint64_t {512} << 20u;

	std::mutex              m_image_pool_mutex;
	std::deque<PooledImage> m_image_pool; // Oldest first.
	uint64_t                m_image_pool_bytes = 0;

	mutable std::mutex                                 m_format_properties_mutex;
	mutable std::map<vk::Format, vk::FormatProperties> m_format_properties;
	mutable std::mutex                                 m_image_format_properties_mutex;
	mutable std::map<std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
	                            vk::ImageCreateFlags>,
	                 std::pair<vk::Result, vk::ImageFormatProperties>>
	    m_image_format_properties;

	// KYTY_IMAGE_RECLAIM (see EnableImageReclaim). Lock order: m_image_pool_mutex, then
	// m_reclaim_mutex; the worker never takes the pool mutex.
	struct RetiredImage {
		vk::Image     image      = nullptr;
		VmaAllocation allocation = nullptr;
		uint64_t      bytes      = 0;
	};
	struct ReclaimCounters {
		std::atomic<uint64_t> queued {0};
		std::atomic<uint64_t> queued_bytes {0};
		std::atomic<uint64_t> freed {0};
		std::atomic<uint64_t> freed_ns {0};
		std::atomic<uint64_t> inline_small {0};
		std::atomic<uint64_t> inline_overflow {0};
		std::atomic<uint64_t> inline_ceiling {0};
		std::atomic<uint64_t> drains {0};
		std::atomic<uint64_t> drain_ns {0};
		std::atomic<uint64_t> peak_bytes {0};
	};
	// DeleteImage's destroy: hands the image to the worker or destroys it on the caller.
	void Retire(vk::Image image, VmaAllocation allocation, uint64_t bytes, bool dedicated);
	void ReclaimLoop(std::stop_token stop);
	void DrainImageReclaimWhenTight(uint64_t wanted_bytes);
	void PrintImageReclaimStats(bool at_stop) const;

	mutable std::mutex          m_reclaim_mutex;
	std::condition_variable_any m_reclaim_wake; // The worker: work, a drain, a stop, no more hold.
	std::condition_variable_any m_reclaim_idle; // Drains: the queue is empty and the worker idle.
	std::deque<RetiredImage>    m_reclaim_queue;
	uint64_t                    m_reclaim_bytes  = 0; // Queued plus the one being destroyed.
	uint32_t                    m_reclaim_drains = 0; // Callers waiting in DrainImageReclaim.
	bool                        m_reclaim_busy   = false;
	bool                        m_reclaim_hold   = false;
	std::atomic<uint64_t>       m_reclaim_limit {0};  // 0 = off or closed; written under the mutex.
	std::atomic<uint64_t>       m_reclaim_queued {0}; // m_reclaim_bytes, read without the mutex.
	std::atomic<uint64_t>       m_reclaim_ceiling {UINT64_MAX};
	ReclaimCounters             m_reclaim_counters;
	std::jthread                m_reclaim_thread; // Keep last: it joins before the others die.
};

struct VulkanImageState {
	vk::PipelineStageFlags2 pl_stage    = vk::PipelineStageFlagBits2::eAllCommands;
	vk::AccessFlags2        access_mask = vk::AccessFlagBits2::eNone;
	vk::ImageLayout         layout      = vk::ImageLayout::eUndefined;
};

struct VulkanImage {
	VulkanImage() = default;
	KYTY_CLASS_NO_COPY(VulkanImage);

	vk::Format                    format      = vk::Format::eUndefined;
	vk::ImageType                 image_type  = vk::ImageType::e2D;
	vk::Extent3D                  extent      = {1, 1, 1};
	uint32_t                      layers      = 1;
	uint32_t                      mip_levels  = 1;
	uint32_t                      samples     = 1;
	vk::ImageUsageFlags           usage       = {};
	vk::ImageCreateFlags          flags       = {};
	vk::Image                     image       = nullptr;
	VulkanImageState              state;
	std::vector<VulkanImageState> subresource_states;
	VmaAllocation                allocation = nullptr;
	bool                          poolable = false; // Plain optimal image: DeleteImage may keep it.
};



} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_ */
