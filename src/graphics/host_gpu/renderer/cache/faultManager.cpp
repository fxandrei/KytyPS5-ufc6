#include "graphics/host_gpu/renderer/cache/faultManager.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "gpu_tiler_shaders/fault_buffer_process_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>

namespace Libs::Graphics {

namespace {

constexpr size_t MaxPageFaults    = 1024;
constexpr size_t PageFaultAreaSize = MaxPageFaults * sizeof(uint64_t);
constexpr size_t FaultBitmapSize   = BufferCache::CACHING_NUMPAGES / 8;
constexpr size_t LoopGuardSize     = ShaderRecompiler::Spirv::LoopGuardWords * sizeof(uint32_t);

} // namespace

FaultManager::FaultManager(GraphicContext& graphics, CommandScheduler& scheduler,
                           BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_buffer_cache(buffer_cache),
      m_fault_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                     FaultBitmapSize + LoopGuardSize),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
                        MaxPendingFaults * PageFaultAreaSize),
      m_guard_download(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
                       MaxPendingFaults * LoopGuardSize) {
	SetVulkanObjectNameF(m_graphics.device, m_fault_buffer.Handle(), "Fault Buffer");

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr,
	                                                &m_fault_process_desc_layout),
	    "create fault-buffer descriptor layout");

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount = 1;
	pipeline_layout_info.pSetLayouts    = &m_fault_process_desc_layout;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                           &m_fault_process_pipeline_layout),
	    "create fault-buffer pipeline layout");

	m_fault_process_pipeline =
	    CreateComputePipeline(m_graphics.device, FAULT_BUFFER_PROCESS_SPV,
		                      m_fault_process_pipeline_layout, "create fault-buffer pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_fault_process_pipeline, "Fault Buffer Parser");
}

FaultManager::~FaultManager() {
	m_graphics.device.destroyPipeline(m_fault_process_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_fault_process_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_fault_process_desc_layout, nullptr);
}

void FaultManager::ProcessFaultBuffer() {
	if (const auto wait_tick = m_fault_areas[m_current_area]; wait_tick != 0) {
		m_scheduler.Wait(wait_tick);
		m_scheduler.PopPendingOperations();
	}

	const auto offset = m_current_area * PageFaultAreaSize;
	auto*      mapped = m_download_buffer.Mapped().data() + offset;
	std::memset(mapped, 0, PageFaultAreaSize);
	m_download_buffer.Flush(offset, PageFaultAreaSize);

	vk::BufferMemoryBarrier2 pre_barrier {};
	pre_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	pre_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	pre_barrier.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.buffer        = m_fault_buffer.Handle();
	pre_barrier.offset        = 0;
	pre_barrier.size           = m_fault_buffer.Size();
	auto post_barrier         = pre_barrier;
	post_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	post_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;

	const vk::DescriptorBufferInfo infos[] {
	    {m_fault_buffer.Handle(), 0, m_fault_buffer.Size()},
	    {m_download_buffer.Handle(), offset, PageFaultAreaSize},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &pre_barrier;
	command.pipelineBarrier2(dependency);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_fault_process_pipeline);
	m_scheduler.GetDynamicState().bound_compute_pipeline = nullptr;
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
	                             m_fault_process_pipeline_layout, 0, writes);
	const auto num_threads    = BufferCache::CACHING_NUMPAGES / 128; // Four words per invocation.
	const auto num_workgroups = (num_threads + 63) / 64;
	if (GpuCheckpointsEnabled()) {
		MarkGpuCheckpoint(command, "fault buffer processing");
	}
	command.dispatch(static_cast<uint32_t>(num_workgroups), 1, 1);
	// The host reads the page list after the tick (deferred operation below): only a device-to-host
	// dependency makes the shader's writes visible to host reads; waiting for the tick alone does not
	// (2026-11-20, from Senaxx/KytyPS5 1e7597c01 via Jetsku 3fd14ddb). A stale list skips BDA syncs.
	vk::BufferMemoryBarrier2 host_barrier {};
	host_barrier.srcStageMask        = vk::PipelineStageFlagBits2::eComputeShader;
	host_barrier.srcAccessMask       = vk::AccessFlagBits2::eShaderWrite;
	host_barrier.dstStageMask        = vk::PipelineStageFlagBits2::eHost;
	host_barrier.dstAccessMask       = vk::AccessFlagBits2::eHostRead;
	host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	host_barrier.buffer              = m_download_buffer.Handle();
	host_barrier.offset              = offset;
	host_barrier.size                = PageFaultAreaSize;
	const vk::BufferMemoryBarrier2 post_barriers[] = {post_barrier, host_barrier};
	dependency.bufferMemoryBarrierCount = 2;
	dependency.pBufferMemoryBarriers    = post_barriers;
	command.pipelineBarrier2(dependency);

	const auto area = m_current_area;
	m_scheduler.DeferOperation([this, mapped, offset, area] {
		m_download_buffer.Invalidate(offset, PageFaultAreaSize);
		RangeSet    fault_ranges;
		const auto* faults = std::bit_cast<const uint64_t*>(mapped);
		// An overflowing scan keeps counting past the MaxPageFaults - 1 records the area holds.
		const auto count = std::min<uint64_t>(faults[0], MaxPageFaults - 1);
		for (uint32_t index = 1; index <= count; ++index) {
			const auto address = BufferCache::GuestAddress(faults[index]);
			fault_ranges.Add(address, BufferCache::CACHING_PAGESIZE);
			LOGF("Accessed non-GPU cached memory at 0x%016" PRIx64 "\n", address);
		}
		fault_ranges.ForEach([this](uint64_t start, uint64_t end) {
			EXIT_IF(end - start > std::numeric_limits<uint32_t>::max());
			(void)m_buffer_cache.FindBuffer(start, end - start);
		});
		m_fault_areas[area] = 0;
	});

	m_fault_areas[m_current_area++] = m_scheduler.CurrentTick();
	m_current_area %= MaxPendingFaults;
}

void FaultManager::ProcessLoopGuard() {
	if (ShaderRecompiler::Spirv::LoopGuardLimit() == 0 || m_guard_slots[m_guard_slot] != 0) {
		return; // Off, or the slot's copy has not been read yet: try again next time.
	}
	const auto slot   = m_guard_slot;
	const auto offset = slot * LoopGuardSize;
	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();

	vk::BufferMemoryBarrier2 pre {};
	pre.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	pre.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	pre.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	pre.dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite;
	pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	pre.buffer        = m_fault_buffer.Handle();
	pre.offset        = FaultBitmapSize;
	pre.size          = LoopGuardSize;
	vk::DependencyInfo dependency {};
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &pre;
	command.pipelineBarrier2(dependency);

	const vk::BufferCopy copy {FaultBitmapSize, offset, LoopGuardSize};
	command.copyBuffer(m_fault_buffer.Handle(), m_guard_download.Handle(), 1, &copy);
	// The copy reads before the clear writes (same-stage write-after-read needs an execution
	// dependency only).
	vk::MemoryBarrier2 order {};
	order.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	order.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	dependency.bufferMemoryBarrierCount = 0;
	dependency.memoryBarrierCount       = 1;
	dependency.pMemoryBarriers          = &order;
	command.pipelineBarrier2(dependency);
	// Words [0..2] start over; [3] keeps the limit.
	command.fillBuffer(m_fault_buffer.Handle(), FaultBitmapSize, LoopGuardSize - sizeof(uint32_t), 0);

	auto post          = pre;
	post.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	post.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
	post.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	post.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	auto host          = pre;
	host.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	host.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
	host.dstStageMask  = vk::PipelineStageFlagBits2::eHost;
	host.dstAccessMask = vk::AccessFlagBits2::eHostRead;
	host.buffer        = m_guard_download.Handle();
	host.offset        = offset;
	const vk::BufferMemoryBarrier2 posts[] = {post, host};
	dependency.memoryBarrierCount       = 0;
	dependency.pMemoryBarriers          = nullptr;
	dependency.bufferMemoryBarrierCount = 2;
	dependency.pBufferMemoryBarriers    = posts;
	command.pipelineBarrier2(dependency);

	const auto tick = m_scheduler.CurrentTick();
	m_scheduler.DeferOperation([this, slot, offset, tick] {
		m_guard_download.Invalidate(offset, LoopGuardSize);
		uint32_t words[ShaderRecompiler::Spirv::LoopGuardWords] {};
		std::memcpy(words, m_guard_download.Mapped().data() + offset, sizeof(words));
		if (words[2] != 0) {
			const auto hash = (static_cast<uint64_t>(words[1]) << 32u) | words[0];
			std::printf("loop-guard: tick=%" PRIu64 " shader=%016" PRIx64
			            " invocations=%u (limit %u; one hash per tick, the last writer's)\n",
			            tick, hash, words[2], ShaderRecompiler::Spirv::LoopGuardLimit());
			std::fflush(stdout);
		}
		m_guard_slots[slot] = 0;
	});
	m_guard_slots[m_guard_slot++] = tick;
	m_guard_slot %= MaxPendingFaults;
}

} // namespace Libs::Graphics
