#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_COMMAND_PROCESSOR_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_COMMAND_PROCESSOR_H

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/renderer/chainClass.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics {

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func);

enum class Pm4ProcessResult { Complete, Blocked };

enum class ContextStateOperation : uint32_t {
	Clear     = 0,
	Push      = 1,
	Pop       = 2,
	PushClear = 3,
};

struct IndirectDrawRegisters {
	uint32_t vertex_offset;
	uint32_t instance_offset;
	uint32_t index_offset;
	uint32_t draw_index;
};

class Pm4Execution {
public:
	[[nodiscard]] bool MadeProgress() const noexcept { return m_made_progress; }

	// The packet that suspended the last slice (diagnostic, read by the KYTY_HANG_DIAG=1 report
	// of a queue blocked for long). For a wait on memory: the address, the test and the value seen.
	struct BlockNote {
		uint32_t opcode = 0;
		uint32_t func   = 0;
		uint32_t size   = 0; // Bytes of the waited value; 0 when the packet is not a memory wait.
		uint64_t addr   = 0;
		uint64_t ref    = 0;
		uint64_t mask   = 0;
		uint64_t value  = 0;
	};
	[[nodiscard]] const BlockNote& LastBlock() const noexcept { return m_block; }

private:
	friend class CommandProcessor;

	struct BufferCursor {
		std::span<const uint32_t> commands;
		uint32_t                  offset_dw = 0;
	};

	std::vector<BufferCursor> m_buffer_stack;
	std::span<const uint32_t> m_next_buffer;
	bool                      m_chain         = false;
	bool                      m_suspended     = false;
	bool                      m_made_progress = false;
	BlockNote                 m_block;
};

// IndirectCxRegs: SET_CONTEXT_REG_INDIRECT tables, only with KYTY_CX_REGS_CLEAN (pm4Dispatch.h).
enum class GuestReadSite { IndirectShRegs, DispatchArgs, IndirectCxRegs };
enum class GuestReadState { Untracked, TrackedClean, GpuDirty };

struct GuestRead {
	GuestReadState state  = GuestReadState::Untracked;
	bool           served = false; // The data was copied; otherwise read the address directly.
	// TrackedClean and not served because an image publication into guest memory was pending.
	bool publish_pending = false;
};

// KYTY_TRACE_CP_READS=<n> prints the first n traced reads of GPU-tracked memory: the site, the
// state and the dwords.
void TraceGuestRead(const char* what, uint64_t address, const GuestRead& read,
                    const uint32_t* dwords, uint32_t count);

class CommandProcessor {
public:
	CommandProcessor(RenderContext& renderer, int interrupt_event_id)
	    : m_renderer(renderer), m_interrupt_event_id(interrupt_event_id) {}
	~CommandProcessor() = default;

	KYTY_CLASS_NO_COPY(CommandProcessor);

	void Reset();
	void ResetQueue(uint32_t op);
	void ApplyContextStateOperation(ContextStateOperation operation);
	void NoteChainRegistersReplaced(ChainClass::AllReason reason);

	void            BufferInit();
	void            BufferFlush();
	void            BufferWait();
	// A guest synchronization point (RenderExecutor::GuestFlush).
	void            GuestFlush();
	HW::Context&    GetCtx() { return m_ctx; }
	HW::UserConfig& GetUcfg() { return m_ucfg; }
	HW::Shader&     GetShCtx() { return m_sh_ctx; }
	// KYTY_CHAIN_CLASS: the last raw value written to each context register of this processor.
	// Whatever writes m_ctx or m_ucfg without the register handlers must call Forget() on it.
	ChainClass::RegisterShadow& GetChainShadow() { return m_chain_shadow; }

	void SetIndexType(uint32_t index_type_and_size);
	void SetIndexBaseAddress(uint64_t index_base_addr);
	void SetIndexBufferSize(uint32_t index_buffer_size);
	void SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr);
	void SetDispatchIndirectArgsBaseAddress(uint64_t dispatch_indirect_args_base_addr);
	[[nodiscard]] uint64_t GetDispatchIndirectArgsBaseAddress() const {
		return m_dispatch_indirect_args_base_addr;
	}
	void SetNumInstances(uint32_t num_instances);
	void DrawIndex(DrawIndexArgs args);
	void DrawIndexOffset(uint32_t index_offset, uint32_t index_count);
	void DrawIndexAuto(DrawAutoArgs args);
	void DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
	                       const volatile uint32_t* count_addr, uint32_t stride_in_bytes,
	                       IndirectDrawRegisters registers, uint32_t draw_initiator, bool indexed);
	void ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address, uint64_t data,
	                uint32_t interrupt_context_id, bool gl2_writeback);
	void WriteBackImages();
	void Flip(int handle, int index, int flip_mode, int64_t flip_arg);
	void PrepareCpuFlip(uint64_t request_id);
	void DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y, uint32_t thread_group_z,
	                    uint32_t mode);
	void DispatchIndirect(uint64_t args_addr, uint32_t mode);
	void WaitFlipDone(const uint64_t* label);
	// KYTY_FLIP_EVENT_EARLY, before a flip packet: false when the port has its allowed number of
	// flips in flight; the queue is then suspended and the packet runs again after a present.
	[[nodiscard]] bool FlipSlotFree(int handle);
	void ProcessPssr(const Pssr::Request& request);
	void TriggerEvent(uint32_t event_type, uint32_t event_index, uint64_t event_address = 0);

	void WaitForRewind(bool valid);

	// A read of guest memory that the GPU may have written. A page the GPU wrote to faults on
	// any read and waits for the GPU; when none of these bytes are GPU-written, A/B bit
	// CP_READ_BACKING copies them from the backing store instead. Counts every read by state
	// (not those of IndirectCxRegs: its handler counts the tracked ones from the result).
	GuestRead ReadGuestMemory(uint64_t address, void* data, uint64_t size, GuestReadSite site);

	// GPU timing per guest debug marker (CommandScheduler::BeginGpuMarker).
	void PushGpuMarker(std::string_view name);
	void PopGpuMarker();

	template <typename T>
	void WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op);
	void MemSemaphore(uint64_t* counter, bool signal, bool write);
	void WriteData(uint64_t dst, const uint32_t* src, uint32_t dw_num, uint32_t write_control);
	void WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes);
	void GetLodStats(volatile uint32_t* dst, uint32_t size, bool reset);
	void DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
	             uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes, const char* packet);
	void SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
	                    const volatile void* address);
	[[nodiscard]] bool ShouldSkipPredicatedPackets() const { return m_predicate_skip; }

	Pm4ProcessResult Process(Pm4Execution& execution, std::span<const uint32_t> commands);
	void             ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain);

	[[nodiscard]] uint64_t GetSubmitId() const { return m_submit_id; }
	void                   SetSubmitId(uint64_t submit_id) { m_submit_id = submit_id; }
	[[nodiscard]] bool     IsAsyncComputeQueue() const { return m_interrupt_event_id >= 0x20; }

private:
	void ProcessPm4(Pm4Execution& execution);
	void SuspendPm4();
	// SuspendPm4 for a memory wait whose test failed; records the wait for the blocked-queue report.
	void SuspendOnWait(uint64_t addr, uint32_t size, uint32_t func, uint64_t ref, uint64_t mask,
	                   uint64_t value);
	void                CountDraw();
	uint32_t            NumInstances();
	const void*         IndexAddress(uint32_t first_index) const;
	CommandScheduler&   GetScheduler() const { return m_renderer.GetCommandScheduler(); }
	CommandBuffer&      CurrentBuffer() { return GetScheduler().Current(); }

	RenderContext& m_renderer;
	HW::Context    m_ctx;
	std::optional<HW::Context> m_saved_ctx;
	HW::UserConfig m_ucfg;
	HW::Shader     m_sh_ctx;
	ChainClass::RegisterShadow m_chain_shadow;
	uint32_t       m_index_type_and_size              = 0;
	uint32_t       m_index_buffer_size                = 0;
	uint64_t       m_index_base_addr                  = 0;
	uint64_t       m_draw_indirect_args_base_addr     = 0;
	uint64_t       m_dispatch_indirect_args_base_addr = 0;
	// Persistent draw state. Indirect draws leave the address of their last instance count,
	// read only when a later draw inherits it.
	uint32_t m_num_instances      = 1;
	uint64_t m_num_instances_addr = 0;

	const int      m_interrupt_event_id;
	uint64_t       m_submit_id = 0;
	std::vector<std::pair<uint32_t, std::string>> m_gpu_markers;
	const uint32_t m_flush_draws                 = Config::GetFlushDraws();
	uint32_t       m_draws                       = 0; // Since the buffer start or CountDraw's flush
	uint64_t       m_synthetic_occlusion_counter = 0;
	bool           m_predicate_skip              = false;
	// When the wait packet (WaitFlipDone) and the flip packet (FlipSlotFree) in progress first
	// failed, in steady-clock nanoseconds | 1; 0: not waiting.
	uint64_t m_flip_done_wait_start = 0;
	uint64_t m_flip_slot_wait_start = 0;
};

} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_COMMAND_PROCESSOR_H
