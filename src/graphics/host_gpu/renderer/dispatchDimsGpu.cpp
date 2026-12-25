#include "graphics/host_gpu/renderer/dispatchDimsGpu.h"

#include "common/assert.h"
#include "common/dispatchDims.h"
#include "gpu_blit_shaders/gpu_dispatch_dims_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstring>

namespace Libs::Graphics {

namespace {

// gpu_dispatch_dims.comp's push constants.
struct Parameters {
	uint32_t group_size[3];
	uint32_t args_index;
	uint32_t data_index;
};
static_assert(sizeof(Parameters) == 20);

// Bytes the verification copies to host memory: the slot, then the arguments after the dispatch.
constexpr uint64_t VerifyAfterOffset = 8 * sizeof(uint32_t);
constexpr uint64_t VerifyBytes       = VerifyAfterOffset + 3 * sizeof(uint32_t);

} // namespace

DispatchDimsGpu::DispatchDimsGpu(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler),
      // The slots, then SLOT_BYTES a shader without a thread extent lets the step write to.
      m_scratch(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                (SLOTS + 1) * SLOT_BYTES),
      m_download(graphics, scheduler, MemoryUsage::Download, 0, AllFlags, SLOT_BYTES) {
	SetVulkanObjectNameF(m_graphics.device, m_scratch.Handle(), "Dispatch Dimensions");

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_descriptor_layout),
	    "create dispatch-dimensions descriptor layout");

	const vk::PushConstantRange range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Parameters)};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &m_descriptor_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &range;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr, &m_pipeline_layout),
	    "create dispatch-dimensions pipeline layout");

	m_pipeline = CreateComputePipeline(m_graphics.device, GPU_DISPATCH_DIMS_SPV, m_pipeline_layout,
	                                   "create dispatch-dimensions pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_pipeline, "Dispatch Dimensions");
}

DispatchDimsGpu::~DispatchDimsGpu() {
	m_graphics.device.destroyPipeline(m_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
}

DispatchDimsGpu::Command DispatchDimsGpu::Convert(vk::CommandBuffer command, vk::Buffer args_buffer,
                                                  uint64_t                        args_offset,
                                                  std::span<const uint32_t, 3>    group_sizes,
                                                  const vk::DescriptorBufferInfo* shader_data,
                                                  uint32_t                        thread_dword) {
	// A storage binding starts at a multiple of the device's alignment; the arguments start at a
	// multiple of four inside it.
	const uint64_t alignment = std::max<uint64_t>(
	    m_graphics.GetPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment, 4);
	EXIT_IF(!std::has_single_bit(alignment) || alignment > SLOT_BYTES || (args_offset & 3u) != 0);
	const uint64_t args_base   = args_offset & ~(alignment - 1);
	const uint64_t slot_offset = uint64_t {m_next_slot} * SLOT_BYTES;
	m_next_slot                = (m_next_slot + 1) % SLOTS;

	Parameters parameters {};
	std::copy(group_sizes.begin(), group_sizes.end(), parameters.group_size);
	parameters.args_index = static_cast<uint32_t>((args_offset - args_base) / sizeof(uint32_t));
	vk::DescriptorBufferInfo data {m_scratch.Handle(), SLOTS * SLOT_BYTES, SLOT_BYTES};
	if (shader_data != nullptr) {
		EXIT_IF(shader_data->buffer == nullptr || (shader_data->offset & (alignment - 1)) != 0 ||
		        (uint64_t {thread_dword} + 3) * sizeof(uint32_t) > shader_data->range);
		data                  = *shader_data;
		parameters.data_index = thread_dword;
	}
	const vk::DescriptorBufferInfo infos[] {
	    {args_buffer, args_base, args_offset - args_base + 3 * sizeof(uint32_t)},
	    {m_scratch.Handle(), slot_offset, SLOT_USED},
	    data,
	};
	std::array<vk::WriteDescriptorSet, 3> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}

	// Everything recorded so far finishes first: the arguments' writers (shaders or transfers),
	// and the previous reader of this slot.
	ShaderWriteHazardBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	m_scheduler.GetDynamicState().bound_compute_pipeline = nullptr;
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pipeline_layout, 0, writes);
	command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                      sizeof(parameters), &parameters);
	if (GpuCheckpointsEnabled()) {
		MarkGpuCheckpoint(command, "dispatch dimensions");
	}
	command.dispatch(1, 1, 1);
	// The group counts are read as an indirect command and the thread counts by the dispatched
	// shader: every later command sees them.
	ShaderAccessBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	return {m_scratch.Handle(), slot_offset};
}

void DispatchDimsGpu::RecordVerify(vk::CommandBuffer command, const Command& slot,
                                   vk::Buffer args_buffer, uint64_t args_offset,
                                   std::span<const uint32_t, 3> group_sizes, uint64_t shader_hash,
                                   uint64_t args_address) {
	EXIT_IF(m_verify.pending);
	// The step's and the dispatch's writes, before the copies read them.
	GuestFlushBarrier(command);
	const vk::BufferCopy slot_copy {slot.offset, 0, SLOT_USED};
	command.copyBuffer(slot.buffer, m_download.Handle(), 1, &slot_copy);
	const vk::BufferCopy args_copy {args_offset, VerifyAfterOffset, 3 * sizeof(uint32_t)};
	command.copyBuffer(args_buffer, m_download.Handle(), 1, &args_copy);
	// Only a device-to-host dependency makes the copies visible to the host read (faultManager).
	vk::BufferMemoryBarrier host {};
	host.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	host.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	host.buffer              = m_download.Handle();
	host.offset              = 0;
	host.size                = VerifyBytes;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        vk::DependencyFlags {}, 0, nullptr, 1, &host, 0, nullptr);
	m_verify.pending = true;
	m_verify.tick    = m_scheduler.CurrentTick();
	std::copy(group_sizes.begin(), group_sizes.end(), m_verify.group_sizes.begin());
	m_verify.shader_hash  = shader_hash;
	m_verify.args_address = args_address;
}

void DispatchDimsGpu::Check(std::span<const uint32_t, 3> cpu_args) {
	EXIT_IF(!m_verify.pending);
	m_verify.pending = false;
	// The command processor's read has usually submitted and waited for the copies' tick.
	m_scheduler.Wait(m_verify.tick);
	m_download.Invalidate(0, VerifyBytes);
	std::array<uint32_t, VerifyBytes / sizeof(uint32_t)> words {};
	std::memcpy(words.data(), m_download.Mapped().data(), VerifyBytes);
	const std::span<const uint32_t, 3> groups {words.data(), 3};
	const std::span<const uint32_t, 3> threads {words.data() + 4, 3};
	const std::span<const uint32_t, 3> after {words.data() + 8, 3};
	std::array<uint32_t, 3>            expected {};
	for (uint32_t axis = 0; axis < 3; ++axis) {
		expected[axis] = Common::DispatchDims::Groups(threads[axis], m_verify.group_sizes[axis]);
	}
	// The group counts are the conversion of the thread counts the step read; and the buffer the
	// step read holds, after the dispatch, what the command processor's read returns. The thread
	// counts may differ from that read only when the dispatch itself rewrote its arguments.
	const bool converted   = std::ranges::equal(groups, expected);
	const bool same_buffer = std::ranges::equal(after, cpu_args);
	if (!converted || !same_buffer) {
		EXIT("dispatch-dims: VERIFY MISMATCH (%s) shader=%016" PRIx64 " args=0x%" PRIx64
		     " local=%ux%ux%u gpu_threads=%u,%u,%u gpu_groups=%u,%u,%u expected_groups=%u,%u,%u"
		     " gpu_after=%u,%u,%u cpu_read=%u,%u,%u\n",
		     !converted ? "group counts are not the conversion of the thread counts"
		                : "the CPU read differs from the buffer the GPU path read",
		     m_verify.shader_hash, m_verify.args_address, m_verify.group_sizes[0],
		     m_verify.group_sizes[1], m_verify.group_sizes[2], threads[0], threads[1], threads[2],
		     groups[0], groups[1], groups[2], expected[0], expected[1], expected[2], after[0],
		     after[1], after[2], cpu_args[0], cpu_args[1], cpu_args[2]);
	}
	auto& state = Common::DispatchDims::g_state;
	state.verified.fetch_add(1, std::memory_order_relaxed);
	if (!std::ranges::equal(threads, cpu_args)) {
		state.self_modified.fetch_add(1, std::memory_order_relaxed);
	}
	if (threads[0] == 0 || threads[1] == 0 || threads[2] == 0) {
		state.zero.fetch_add(1, std::memory_order_relaxed);
	}
}

} // namespace Libs::Graphics
