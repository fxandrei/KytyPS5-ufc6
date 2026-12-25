#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHDIMSGPU_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHDIMSGPU_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>
#include <span>

namespace Libs::Graphics {

class CommandScheduler;
struct GraphicContext;

// KYTY_DISPATCH_DIMS_GPU (common/dispatchDims.h): the host compute step that turns the thread
// counts of a guest DISPATCH_INDIRECT into the group counts of a vkCmdDispatchIndirect without
// the command processor reading them, its scratch buffer, and the verification's readback.
class DispatchDimsGpu {
public:
	DispatchDimsGpu(GraphicContext& graphics, CommandScheduler& scheduler);
	~DispatchDimsGpu();
	KYTY_CLASS_NO_COPY(DispatchDimsGpu);

	// Where vkCmdDispatchIndirect reads the three group counts.
	struct Command {
		vk::Buffer buffer;
		uint64_t   offset = 0;
	};

	// Records the step into `command`, outside a render pass and before the dispatched shader's
	// bindings are committed (it binds a pipeline and a descriptor set of its own): reads three
	// DWORDs at `args_offset` of `args_buffer`, writes the group counts for `group_sizes` into a
	// scratch slot, and the thread counts into DWORDs [thread_dword, thread_dword + 3) of
	// `shader_data` (null: the shader reads no thread extent). Every earlier command finishes
	// first, and the step's writes are visible to every later command.
	[[nodiscard]] Command Convert(vk::CommandBuffer command, vk::Buffer args_buffer,
	                              uint64_t args_offset, std::span<const uint32_t, 3> group_sizes,
	                              const vk::DescriptorBufferInfo* shader_data,
	                              uint32_t                        thread_dword);

	// verify: after the dispatch, copies the slot (what the step read and wrote) and the
	// arguments as they are now to host memory. Check compares them with `cpu_args`, the
	// arguments the command processor then read the old way, and exits on a difference.
	void RecordVerify(vk::CommandBuffer command, const Command& slot, vk::Buffer args_buffer,
	                  uint64_t args_offset, std::span<const uint32_t, 3> group_sizes,
	                  uint64_t shader_hash, uint64_t args_address);
	[[nodiscard]] bool VerifyPending() const noexcept { return m_verify.pending; }
	void               Check(std::span<const uint32_t, 3> cpu_args);

private:
	// A slot is as large as the largest storage-buffer offset alignment Vulkan allows.
	static constexpr uint64_t SLOT_BYTES = 256;
	static constexpr uint32_t SLOTS      = 64;
	// The step writes four DWORDs of group counts, then four of thread counts.
	static constexpr uint64_t SLOT_USED = 8 * sizeof(uint32_t);

	struct Verify {
		bool                    pending = false;
		uint64_t                tick    = 0;
		std::array<uint32_t, 3> group_sizes {};
		uint64_t                shader_hash  = 0;
		uint64_t                args_address = 0;
	};

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	Buffer                  m_scratch;
	Buffer                  m_download;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::Pipeline            m_pipeline          = nullptr;
	uint32_t                m_next_slot         = 0;
	Verify                  m_verify;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHDIMSGPU_H_
