#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/renderer/upscaler/upscaler.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

// common/dispatchDims.h (KYTY_DISPATCH_DIMS_GPU).
namespace Common::DispatchDims {
enum class Outcome : uint8_t;
} // namespace Common::DispatchDims

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

struct GraphicContext;
class DispatchDimsGpu;
struct DrawCallInfo;
struct DrawEmitInfo;
struct DrawIndexBufferSource;
class RenderContext;
class CommandScheduler;
struct RenderExecutorTestAccess;

// Changes with every command that can change what a draw's render targets resolve to: every
// command but draws, shader register writes and index state (see CommandProcessor::ProcessPm4).
// The draw chain (AbSwitch DRAW_CHAIN) keeps a draw's targets for the next draw while this and
// the rendering instance stay the same.
extern uint64_t g_target_state_serial;

enum class CommandBufferDebugOp : uint32_t {
	DispatchDirect,
	DrawIndex,
	DrawIndexAuto,
	DispatchIndirect = 9,
	Unknown,
};

enum class DrawOffsetSource : uint8_t {
	DrawState,
	IndirectArgs,
};

// Nonzero address: the GPU reads count Vulkan indirect draw records, stride bytes apart.
struct DrawIndirectArgs {
	uint64_t              address = 0;
	uint32_t              count   = 0;
	uint32_t              stride  = 0;
	ShaderIndirectOffsets offsets;
};

struct DrawIndexArgs {
	uint32_t         index_count         = 0;
	const void*      index_addr          = nullptr;
	uint32_t         instance_count      = 0;
	uint32_t         index_type_and_size = 0;
	int32_t          base_vertex         = 0;
	uint32_t         first_instance      = 0;
	DrawOffsetSource offset_source       = DrawOffsetSource::DrawState;
	// With indirect records, index_count is INDEX_BUFFER_SIZE.
	DrawIndirectArgs indirect;
};

struct DrawAutoArgs {
	uint32_t         vertex_count   = 0;
	uint32_t         instance_count = 0;
	uint32_t         first_vertex   = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source  = DrawOffsetSource::DrawState;
	DrawIndirectArgs indirect;
};

struct SubmitInfo {
	static constexpr uint32_t MaxSemaphores = 3;

	std::array<vk::Semaphore, MaxSemaphores>          wait_semaphores {};
	std::array<uint64_t, MaxSemaphores>               wait_ticks {};
	std::array<vk::PipelineStageFlags, MaxSemaphores> wait_stages {};
	std::array<vk::Semaphore, MaxSemaphores>          signal_semaphores {};
	std::array<uint64_t, MaxSemaphores>               signal_ticks {};
	uint32_t                                          num_wait_semaphores   = 0;
	uint32_t                                          num_signal_semaphores = 0;

	void AddWait(vk::Semaphore semaphore, uint64_t tick = 1,
	             vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands) {
		EXIT_IF(semaphore == nullptr || num_wait_semaphores >= MaxSemaphores);
		wait_semaphores[num_wait_semaphores] = semaphore;
		wait_ticks[num_wait_semaphores]      = tick;
		wait_stages[num_wait_semaphores++]   = stage;
	}

	void AddSignal(vk::Semaphore semaphore, uint64_t tick = 1) {
		EXIT_IF(semaphore == nullptr || num_signal_semaphores >= MaxSemaphores);
		signal_semaphores[num_signal_semaphores] = semaphore;
		signal_ticks[num_signal_semaphores++]    = tick;
	}
};

class CommandBuffer {
public:
	~CommandBuffer() = default;

	KYTY_CLASS_NO_COPY(CommandBuffer);

	[[nodiscard]] bool IsInvalid() const noexcept { return m_buffer == nullptr; }

	void SetDebugInfo(uint32_t op, uint64_t submit_id, uint32_t arg0 = 0, uint32_t arg1 = 0,
	                  uint32_t arg2 = 0, uint32_t arg3 = 0, uint64_t arg4 = 0);
	void BeginRendering(const RenderState& state) const;
	void EndRendering() const;
	// Whether a rendering instance is open, and a number that changes whenever one begins or ends.
	[[nodiscard]] bool     IsRendering() const noexcept { return m_rendering; }
	[[nodiscard]] uint64_t RenderingSerial() const noexcept { return m_rendering_serial; }

	[[nodiscard]] vk::CommandBuffer Handle() const noexcept { return m_buffer; }
	[[nodiscard]] GraphicContext&   GetGraphics() const noexcept { return m_graphics; }
	[[nodiscard]] RenderContext&    GetContext() const noexcept { return m_context; }
	[[nodiscard]] HW::Context&      GetRegisters() const noexcept { return *m_registers; }
	[[nodiscard]] HW::UserConfig&   GetUserConfig() const noexcept { return *m_user_config; }
	[[nodiscard]] HW::Shader&       GetShaders() const noexcept { return *m_shaders; }

private:
	explicit CommandBuffer(CommandScheduler& scheduler);
	void Bind(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders) noexcept {
		m_registers   = &registers;
		m_user_config = &user_config;
		m_shaders     = &shaders;
	}

	void Begin();
	void End() const;

	RenderContext&      m_context;
	GraphicContext&     m_graphics;
	vk::CommandBuffer   m_buffer          = nullptr;
	uint32_t            m_debug_op        = 0;
	uint64_t            m_debug_submit_id = 0;
	uint32_t            m_debug_arg0      = 0;
	uint32_t            m_debug_arg1      = 0;
	uint32_t            m_debug_arg2      = 0;
	uint32_t            m_debug_arg3      = 0;
	uint64_t            m_debug_arg4      = 0;
	mutable RenderState m_render_state;
	mutable bool        m_rendering        = false;
	mutable uint64_t    m_rendering_serial = 0;
	HW::Context*        m_registers        = nullptr;
	HW::UserConfig*     m_user_config      = nullptr;
	HW::Shader*         m_shaders          = nullptr;

	friend class CommandScheduler;
};

namespace Pssr {
struct Request;
}

class RenderExecutor {
public:
	explicit RenderExecutor(RenderContext& context): m_context(context) {}
	~RenderExecutor();
	KYTY_CLASS_NO_COPY(RenderExecutor);

	void DispatchDirect(uint64_t submit_id, CommandBuffer& buffer, uint32_t thread_group_x,
	                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
	                    bool async_compute);
	void DispatchIndirect(uint64_t submit_id, CommandBuffer& buffer, uint64_t args_addr,
	                      uint32_t mode, bool async_compute);
	// KYTY_DISPATCH_DIMS_GPU (common/dispatchDims.h): a DISPATCH_INDIRECT with thread dimensions
	// whose arguments are GPU-written and not downloaded, dispatched without reading them. Any
	// fallback outcome: nothing was recorded, and the caller reads the arguments and dispatches
	// directly, as before. After Taken in the verify mode the caller reads the arguments the old
	// way and passes them to VerifyDispatchDims.
	[[nodiscard]] Common::DispatchDims::Outcome DispatchIndirectThreads(uint64_t       submit_id,
	                                                                     CommandBuffer& buffer,
	                                                                     uint64_t       args_addr,
	                                                                     uint32_t       mode,
	                                                                     bool async_compute);
	[[nodiscard]] bool DispatchDimsVerifyPending() const noexcept;
	void               VerifyDispatchDims(std::span<const uint32_t, 3> cpu_args);
	// A guest synchronization point under AbSwitch GUEST_BARRIERS: all earlier work finishes and
	// its memory becomes visible before later work starts.
	void GuestFlush();
	void ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request);

	void PrepareBindings(const ShaderStageRuntime& runtime, PreparedBindings& prepared);
	void FindBuffers(std::span<PreparedBindings* const> stages);
	void RebindBuffers(PreparedBindings& bindings);
	void RebindImages(PreparedBindings& bindings);
	void CommitBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
	                    const PipelineCache::Pipeline&     pipeline,
	                    std::span<PreparedBindings* const> bindings);
	[[nodiscard]] TextureBinding ResolveTexture(const ShaderRecompiler::IR::ImageResource& resource,
	                                            const ShaderRecompiler::IR::DescriptorValue& value,
	                                            uint64_t module_id      = 0,
	                                            uint32_t resource_index = UINT32_MAX,
	                                            bool materialize_stencil_storage = true);
	// ResolveTexture into an existing binding, which ends as a fresh one except that mip_views keeps
	// its storage: the description (about 1.2 KB) is written once instead of being copied through
	// the return value and an assignment.
	void ResolveTextureInto(TextureBinding& out, const ShaderRecompiler::IR::ImageResource& resource,
	                        const ShaderRecompiler::IR::DescriptorValue& value,
	                        uint64_t module_id = 0, uint32_t resource_index = UINT32_MAX,
	                        bool materialize_stencil_storage = true);

private:
	// False, with nothing drawn, when the draw's indirect records need CPU counts.
	bool DrawIndex(uint64_t submit_id, CommandBuffer& buffer, const DrawIndexArgs& args);
	bool DrawAuto(uint64_t submit_id, CommandBuffer& buffer, const DrawAutoArgs& args);

	struct GraphicsBindings {
		std::array<PreparedBindings, 3> vertex;
		PreparedBindings                pixel;
	};

	void PrepareGraphicsBindings(std::span<PreparedBindings* const> stages, DrawTargets& targets);
	void ResolveRenderColorTarget(CommandBuffer& buffer, RenderColorInfo& target,
	                              uint32_t render_target_slot, bool ignore_target_mask = false,
	                              bool exact_format = false);
	void ResolveRenderDepthTarget(CommandBuffer& buffer, RenderDepthInfo& target);
	[[nodiscard]] bool DepthStencilCopy(CommandBuffer& buffer);
	[[nodiscard]] bool CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawEmitInfo& emit, const DrawRenderState& state);
	// Binds a guest dispatch's pipeline unless the command buffer already has it bound.
	void BindComputePipeline(CommandBuffer& buffer, vk::Pipeline pipeline);
	// The state a draw fills: m_draw_state reset, or a fresh one in `local`.
	[[nodiscard]] DrawRenderState& BeginDrawState(std::optional<DrawRenderState>& local,
	                                              const DrawIndirectArgs& indirect, bool tessellation);
	[[nodiscard]] bool PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                          DrawRenderState& state);
	// KYTY_DRAW_PREP=inline: the programs of GetGraphicsPrograms from a register snapshot, prepared
	// and committed in place, or the serial path for a refused draw (renderDraw.cpp).
	void PrepareProgramsInline(CommandBuffer& buffer, DrawRenderState& state);
	void ExecutePreparedDraw(uint64_t submit_id, CommandBuffer& buffer, const DrawCallInfo& draw,
	                         DrawRenderState& state, const DrawEmitInfo& emit,
	                         const DrawIndexBufferSource& index_source);
	[[nodiscard]] RenderState AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
	                                               uint32_t color_count, RenderDepthInfo& depth,
	                                               vk::ImageAspectFlags& feedback_aspects,
	                                               std::span<PreparedBindings* const> stages = {});
	// The targets of the previous draw, for a draw that changes none of what they depend on (see
	// TargetMemo in renderDraw.cpp, AbSwitch DRAW_CHAIN).
	[[nodiscard]] bool TakeTargetMemo(CommandBuffer& buffer, DrawRenderState& state);
	void               ApplyTargetMemo();
	// The targets from the registers, and KYTY_CHAIN_CLASS=verify: taken targets against them.
	void ResolveDrawTargets(CommandBuffer& buffer, const DrawRenderState& state,
	                        DrawTargets& targets);
	void VerifyTakenTargets(CommandBuffer& buffer, const DrawRenderState& state);
	[[nodiscard]] std::string DeferredAcquireWork();
	[[nodiscard]] bool TargetMemoBound(const DrawRenderState& state) const;
	void               KeepTargetMemo(CommandBuffer& buffer, const DrawRenderState& state,
	                                  const RenderState& rendering, vk::ImageAspectFlags feedback_aspects);
	[[nodiscard]] bool ResolveColorTargets(CommandBuffer& buffer);
	[[nodiscard]] bool ConsumeMetadataColorOperation(CommandBuffer& buffer);
	void               BindImage(ImageId id, bool storage);
	void               BindRenderTarget(ImageId id);
	void               ResetBindings();
	[[nodiscard]] bool TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
	                                              const CommandBuffer&          buffer);
	[[nodiscard]] bool TryConsumeComputeFill(const ShaderComputeInputInfo& input,
	                                        CommandBuffer& command, uint32_t group_x,
	                                        uint32_t group_y, uint32_t group_z, uint32_t mode);
	[[nodiscard]] bool        Upscale(vk::CommandBuffer command, const Pssr::Request& request,
	                                  Dlss::Inputs& inputs);

	// A null feature is one the upscaler refused or failed.
	struct UpscalerContext {
		uint64_t                           context;
		Dlss::Creation                     creation;
		std::unique_ptr<Upscaler::Feature> feature;
	};

	// AbSwitch TARGET_LOOKUP_MEMO: the last resolution of each render-target slot.
	struct ColorTargetMemo {
		uint64_t        stamp               = 0;
		uint64_t        generation          = 0;
		uint32_t        target_mask         = 0;
		uint32_t        slice_offset        = 0;
		bool            ignore_target_mask  = false;
		bool            exact_format        = false;
		uint32_t        metadata_base_layer = 0;
		RenderColorInfo target;
	};
	struct DepthTargetMemo {
		uint64_t                stamp               = 0;
		uint64_t                generation          = 0;
		uint32_t                metadata_base_layer = 0;
		TextureCache::ImageDesc desc;
		ImageId                 image_id;
	};
	// AbSwitch TEXTURE_PLAN_MEMO: pure descriptor decoding only. The requested descriptor is
	// kept before FindImage remaps its mip/layer; no native image identity or view is cached.
	struct TextureResolvePlan {
		TextureCache::ImageDesc desc;
		vk::Format              pixel_format      = vk::Format::eUndefined;
		vk::Format              view_format       = vk::Format::eUndefined;
		bool                    shader_conversion = false;
		bool                    mapped            = true;
	};
	struct TexturePlanMemoEntry {
		uint64_t                module_id      = 0;
		uint32_t                resource_index = UINT32_MAX;
		std::array<uint32_t, 9> resource_key {};
		std::array<uint32_t, 8> fields {};
		bool                    valid = false;
		TextureResolvePlan      plan;
		ImageId                 found_id;             // AbSwitch TEXTURE_IMAGE_MEMO
		uint64_t                found_generation = 0; // 0: no reusable image
		ResolveStamp            found_stamp;
	};
	[[nodiscard]] TextureResolvePlan
	BuildTextureResolvePlan(const ShaderRecompiler::IR::ImageResource& resource,
	                        const ShaderTextureResource& descriptor, bool use_info_memo);
	[[nodiscard]] static bool SameTextureResolvePlan(const TextureResolvePlan& left,
	                                                 const TextureResolvePlan& right);

	RenderContext& m_context;
	// The draw state DrawIndex and DrawAuto reuse (AbSwitch EXACT_DRAW_STATE); draws do not nest.
	DrawRenderState                   m_draw_state;
	std::array<ColorTargetMemo, 8>    m_color_target_memo;
	DepthTargetMemo                   m_depth_target_memo;
	std::vector<TexturePlanMemoEntry> m_texture_plan_memo;
	std::vector<TexturePlanMemoEntry> m_texture_plan_memo_wide; // AbSwitch TEXTURE_MEMO_WIDE
	uint64_t                          m_texture_plan_probe_calls = 0;
	uint64_t                          m_texture_plan_probe_hits  = 0;
	// GET_LOD_STATS counters since their last reset. With --lod-stats a bound T# with counting
	// enabled counts as sampled at its BASE_LEVEL, clamped when its MIN_LOD lies above that level.
	struct MipStatsCounter {
		uint8_t finest_level = 15; // no samples
		bool    clamped      = false;
		bool    unclamped    = false;
	};

	bool                                 m_lod_stats = Config::LodStatsEnabled();
	GraphicsBindings                     m_graphics_bindings;
	// The current draw's targets; PrepareDrawRenderState resolves them again for each draw.
	DrawTargets                           m_targets;
	PreparedBindings                     m_compute_bindings;
	std::vector<ImageId>                  m_bound_images;
	std::vector<vk::DescriptorImageInfo>  m_descriptor_images;
	std::vector<vk::WriteDescriptorSet>   m_descriptor_writes;
	vk::DescriptorSetLayout               m_pssr_descriptor_layout = nullptr;
	vk::PipelineLayout                    m_pssr_pipeline_layout   = nullptr;
	vk::Pipeline                          m_pssr_pipeline          = nullptr;
	std::vector<UpscalerContext>          m_upscaler_contexts;
	std::array<MipStatsCounter, 256>      m_mip_stats {};
	// KYTY_DRAW_PREP: the register snapshot, the prepared outputs the draw state points into and
	// the statistics; created on the first prepared draw (renderDraw.cpp).
	struct DrawPrepState;
	struct DrawPrepStateDeleter {
		void operator()(DrawPrepState* state) const noexcept;
	};
	std::unique_ptr<DrawPrepState, DrawPrepStateDeleter> m_draw_prep;
	// KYTY_DISPATCH_DIMS_GPU: the host step and its buffers; created on the first such dispatch
	// (renderCompute.cpp).
	struct DispatchDimsDeleter {
		void operator()(DispatchDimsGpu* state) const noexcept;
	};
	std::unique_ptr<DispatchDimsGpu, DispatchDimsDeleter> m_dispatch_dims;
	[[nodiscard]] Common::DispatchDims::Outcome DispatchIndirectAt(uint64_t       submit_id,
	                                                                CommandBuffer& buffer,
	                                                                uint64_t       args_addr,
	                                                                uint32_t mode, bool async_compute,
	                                                                bool threads);

	friend class CommandProcessor;
	friend struct RenderExecutorTestAccess;
};

[[nodiscard]] bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                                            uint32_t group_y, uint32_t group_z, uint32_t mode,
                                            ShaderBufferResource& descriptor,
                                            uint32_t& packed_clear, uint64_t& size);

// KYTY_CPU_FILL_DWORD (renderCompute.cpp): how often each outcome of a one-DWORD fill dispatch
// occurred, and the outcome's name. The index is renderCompute.cpp's FillDwordNote.
inline constexpr uint32_t FILL_DWORD_NOTES = 11;
[[nodiscard]] uint64_t    FillDwordNoteCount(uint32_t note) noexcept;
[[nodiscard]] const char* FillDwordNoteName(uint32_t note) noexcept;

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_ */
