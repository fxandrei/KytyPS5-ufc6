#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_

#include "common/abSwitch.h"
#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/samplerCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "kernel/eventQueue.h"

#include <memory>
#include <shared_mutex>
#include <span>
#include <vector>

namespace Libs::VideoOut {
class VideoOutDriver;
}

namespace Libs::Graphics {

class GuestGpu;

class RenderContext {
public:
	explicit RenderContext(GraphicContext&              graphics,
	                       const std::filesystem::path& shader_store = ShaderStorePath());
	~RenderContext();
	KYTY_CLASS_NO_COPY(RenderContext);

	[[nodiscard]] GraphicContext&           GetGraphics() const noexcept { return m_graphics; }
	void                                    InitializeGpu(VideoOut::VideoOutDriver* video_out);
	void                                    ShutdownGpu();
	[[nodiscard]] GuestGpu&                 GetGpu() const;
	[[nodiscard]] VideoOut::VideoOutDriver& GetVideoOut() const;

	Common::Mutex&      GetMutex() { return m_mutex; }
	CommandScheduler&   GetCommandScheduler() { return m_command_scheduler; }
	PipelineCache&      GetPipelineCache() { return m_pipeline_cache; }
	DescriptorHeap&     GetDescriptorHeap() { return m_descriptor_heap; }
	ImageHeap&          GetImageHeap() { return m_image_heap; }
	SamplerCache&       GetSamplerCache() { return m_sampler_cache; }
	BufferCache&        GetBufferCache() { return m_buffer_cache; }
	TextureCache&       GetTextureCache() { return m_texture_cache; }
	ResolveCache&       GetResolveCache() { return m_resolve_cache; }
	RenderExecutor&     GetRenderExecutor() { return m_render_executor; }
	OcclusionQueries&   GetOcclusionQueries() { return m_occlusion_queries; }
	RayTracing*         GetRayTracing() { return m_ray_tracing.get(); } // With ray queries only.

	// `fault_rip` (the faulting instruction, 0 when unknown) goes to BufferCache::ReadMemory for
	// KYTY_READ_WAIT_STATS only.
	[[nodiscard]] bool HandleFault(PageFaultAccess access, uint64_t fault_vaddr,
	                               uint64_t fault_rip = 0) noexcept;
	// See LibKernel::Memory::TryReadGpuCleanBytes.
	[[nodiscard]] bool ReadCleanBytes(uint64_t vaddr, void* data, uint64_t size) noexcept;
	// See LibKernel::Memory::TryReadGpuExactDword (KYTY_SRT_WAIT_FIX).
	[[nodiscard]] LibKernel::Memory::GpuExactRead
	ReadExactDword(uint64_t vaddr, uint32_t& value, LibKernel::Memory::GpuExactMode mode,
	               LibKernel::Memory::GpuExactInfo* info = nullptr) noexcept;
	// KYTY_GUEST_READ_EXACT (BufferCache::ReadExact). Any thread: the bytes [vaddr, vaddr + size)
	// of a GPU-written page as one command of the GPU thread, without publishing the page. True:
	// `data` holds them. False: take the unchanged path (in verify mode always, after the bytes
	// were compared with the ordinary read's). `fault_rip`: the faulting instruction of a host
	// exception, else 0; `source`: the reader's FrameTrace::ReadbackSourceKind. Both only label
	// the read in KYTY_READ_WAIT_STATS.
	[[nodiscard]] bool ReadExact(uint64_t vaddr, void* data, uint64_t size, uint64_t fault_rip,
	                             uint8_t source) noexcept;
	// A read fault at `fault_vaddr` that ReadExact's caller could not turn into a load (not a
	// whitelisted instruction, or a context it cannot complete): counted, nothing else.
	void NoteExactUndecodable(uint64_t fault_vaddr, uint64_t fault_rip,
	                          bool store = false) noexcept;
	// KYTY_GUEST_READ_EXACT (BufferCache::WriteExact). A guest thread's store of the `size`
	// bytes `data` at vaddr into a GPU-written page, as one command of the GPU thread. True:
	// guest memory and the cached buffer hold the bytes, the page is as protected as before,
	// and the caller resumes behind the instruction. False: nothing was stored here, take the
	// unchanged path; in verify mode always, and `verify_native` then says that the store was
	// carried out and compared with the ordinary publication, and that the caller compares the
	// native store with `data`.
	[[nodiscard]] bool WriteExact(uint64_t vaddr, const void* data, uint64_t size,
	                              uint64_t fault_rip, bool* verify_native) noexcept;
	// Whether the page of vaddr is GPU-written in the buffer tracker; any thread, no lock.
	[[nodiscard]] bool IsGpuWrittenPageHint(uint64_t vaddr) noexcept;
	// KYTY_TRACE_WRITES diagnostics: the GPU-dirty range under a read that has to wait for it.
	void               TraceDirtyRead(const char* what, uint64_t vaddr) noexcept;
	[[nodiscard]] bool InvalidateMemory(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsMapped(uint64_t vaddr, uint64_t size) const noexcept;
	void               MapMemory(uint64_t vaddr, uint64_t size);
	// What the unmap does to the range's memory, as the kernel layer knows it: kept (direct
	// memory stays allocated and can be mapped again; also "not known"), zeroed (flexible
	// memory: its backing is zero-filled before it is mapped again), released (pooled memory:
	// the pages go back to the pool as they are).
	enum : uint8_t { UNMAP_BACKING_KEPT = 0, UNMAP_BACKING_ZEROED = 1, UNMAP_BACKING_RELEASED = 2 };
	// `downloaded` (KYTY_UNMAP_DEAD_CENSUS): receives the GPU-written buffer bytes the command
	// held, copied out or dropped. `defer` (KYTY_UNMAP_DEFER, kernel/memory.h): the direct memory
	// behind the range; with it the buffer cache may leave such bytes in their buffers.
	void UnmapMemory(uint64_t vaddr, uint64_t size, uint8_t backing = UNMAP_BACKING_KEPT,
	                 uint64_t*                                 downloaded = nullptr,
	                 const LibKernel::Memory::UnmapDeferOffer* defer      = nullptr);
	// KYTY_UNMAP_DEFER: the kernel layer needs the bytes of these records in the backing now (a
	// mapping of their direct memory or of their guest addresses follows; verify: a release).
	// A synchronous command on the GPU thread, as UnmapMemory.
	void ResolveDeferredUnmaps(std::span<const uint64_t>           ids,
	                           LibKernel::Memory::UnmapDeferReason reason);

	// combat-60 package "unmap" (2026-12-24), both off when unset; 0, 1, verify, ab as values.
	//
	// KYTY_UNMAP_RANGED: a guest unmap waits only for the priority operations that declare a
	// guest range overlapping its own (buffer and image publications) and for a pending storage
	// write-back over it; not for a flip completion or an interrupt, which are declared to touch
	// no guest memory (CommandScheduler::DeferHostPriorityOperation), and not for the open
	// command buffer. It is KYTY_UNMAP_TARGETED's rule without the operations that have no
	// range; while it is on it replaces that switch. verify: every unmap waits as without the
	// switch, and a write into the range through the guest backing (Memory::TryWriteBacking) by
	// an operation the rule would not have waited for prints one line and ends the process.
	// ab: on while AbSwitch bit 51 is set (BARRIER_LITE, whose own reader acts only under bit 50,
	// COMPUTE_CHAIN, which is clear by default and has to stay clear).
	//
	// KYTY_UNMAP_DISCARD: the GPU-written buffer bytes of an unmapped range are not copied into
	// guest memory when the unmap releases that memory: for zeroed backing always, for released
	// backing only with KYTY_UNMAP_DISCARD_POOL=1 (a later commit of the same pool pages shows
	// the bytes from before the GPU wrote, where the copy would show the GPU's). verify: copies
	// as without the switch and counts what =1 would have dropped. ab: bit 51 as well, so the
	// two switches are one factor when both are `ab`.
	enum : uint8_t { UNMAP_OFF = 0, UNMAP_ON = 1, UNMAP_VERIFY = 2, UNMAP_AB = 3 };
	[[nodiscard]] static uint8_t ParseUnmapMode(const char* text) noexcept;
	struct UnmapTotals {
		uint64_t commands         = 0; // Unmaps that reached the GPU thread.
		uint64_t ranged_skips     = 0; // On: returned at once where the full drain would wait.
		uint64_t ranged_waits     = 0; // On: waited for a publication into the range.
		uint64_t verify_checked   = 0; // verify: unmaps that drained,
		uint64_t verify_skips     = 0; // ... of them, those the rule would not have waited for,
		uint64_t verify_waits     = 0; // ... and those it would have (a publication was pending).
		uint64_t verify_writes    = 0; // verify: backing writes by operations inside a drain.
		uint64_t downloads        = 0; // Unmaps that held GPU-written buffer bytes,
		uint64_t download_bytes   = 0; // ... and those bytes.
		uint64_t discards         = 0; // Of them, dropped without the copy (verify: would be),
		uint64_t discard_bytes    = 0;
	};
	[[nodiscard]] UnmapTotals GetUnmapTotals() const noexcept;
	void SetUnmapModesForTest(uint8_t ranged, uint8_t discard, bool discard_pool) noexcept;
	[[nodiscard]] bool UnmapRanged() const noexcept {
		return m_unmap_ranged_mode == UNMAP_ON ||
		       (m_unmap_ranged_mode == UNMAP_AB &&
		        Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
	}
	[[nodiscard]] bool UnmapDiscard() const noexcept {
		return m_unmap_discard_mode == UNMAP_ON ||
		       (m_unmap_discard_mode == UNMAP_AB &&
		        Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
	}
	void               PrepareBda();
	// AbSwitch BDA_SYNC_PER_SUBMIT: the next PrepareBda synchronizes (a submission slice starts, or
	// the command processor wrote guest memory).
	void RequestBdaSync() noexcept { m_bda_sync_requested = true; }
	// The command processor wrote [vaddr, vaddr + size): see AbSwitch BDA_SYNC_WRITE_RANGES.
	void RequestBdaSync(uint64_t vaddr, uint64_t size);
	void RunGarbageCollector();

	// KYTY_CP_WRITE_NOFAULT (2026-12-24, package W3). The command processor's stores through the
	// guest mapping (WRITE_DATA, end-of-pipe labels, ...) fault when their page is tracked, and
	// the fault ends in HandleFault. With the switch on, the store asks the page manager first
	// and calls HandleFault itself for each page that would fault: the same call with the same
	// arguments on the same thread, without the exception. CpWriteScope wraps a store.
	// Values: unset or 0 off; 1 on; ab on only while AbSwitch bit 40 (DEFER_GUEST_COPIES,
	// otherwise unread) is set; verify keeps the hardware path for about half of the stores
	// (chosen by a mix of the store's number, not by its parity, so that no store site always
	// gets the same path) and compares what the page manager said with what the hardware did:
	// a store to a page it calls watched, before and after, that took no fault prints one line
	// and exits (there the new path would invalidate where the old one does not). The other
	// stores take the new path. The totals are printed at the first compared store, about once
	// a second after it, and when the process ends by itself.
	enum : uint8_t { CP_WRITE_OFF = 0, CP_WRITE_ON = 1, CP_WRITE_VERIFY = 2, CP_WRITE_AB = 3 };
	[[nodiscard]] static uint8_t ParseCpWriteMode(const char* text) noexcept;
	[[nodiscard]] bool           CpWriteNoFault() const noexcept {
		return m_cp_write_mode != CP_WRITE_OFF &&
		       (m_cp_write_mode != CP_WRITE_AB ||
		        Common::AbSwitch::Enabled(Common::AbSwitch::DEFER_GUEST_COPIES));
	}
	void BeginCpWrite(uint64_t vaddr, uint64_t size) noexcept;
	void EndCpWrite() noexcept;
	// Observables (the command processor's thread only), and the mode for tests.
	struct CpWriteTotals {
		uint64_t checks          = 0; // Stores looked at.
		uint64_t prepared        = 0; // Pages invalidated ahead of a store.
		uint64_t hardware_writes = 0; // Hardware write faults handled on the CP thread.
		uint64_t hardware_reads  = 0;
		uint64_t verified        = 0; // verify: stores compared,
		uint64_t old_stores      = 0; // ... of them, the stores that kept the hardware path,
		uint64_t predicted       = 0; // ... pages of old-path stores the page manager called watched,
		uint64_t matched         = 0; // ... of them, the pages that then faulted,
		uint64_t raced           = 0; // ... or that another thread released before the store.
		uint64_t new_watched     = 0; // ... pages of new-path stores the page manager called watched,
		uint64_t new_prepared    = 0; // ... of them, the pages invalidated ahead.
		uint64_t late            = 0; // Faults on a page called unwatched (tightened in between).
		uint64_t refaulted       = 0; // Faults on a page invalidated ahead (the same).
	};
	[[nodiscard]] const CpWriteTotals& GetCpWriteTotals() const noexcept { return m_cp_write_totals; }
	void SetCpWriteModeForTest(uint8_t mode) noexcept { m_cp_write_mode = mode; }
	[[nodiscard]] uint8_t CpWriteMode() const noexcept { return m_cp_write_mode; }

	void AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void TriggerInterrupt(int event_id, uint32_t context_id);

private:
	struct InterruptEqRegistration {
		LibKernel::EventQueue::KernelEqueue eq       = LibKernel::EventQueue::KERNEL_EQUEUE_INVALID;
		int                                 event_id = 0;
	};

	// Waits for the image write-backs over the range's pages; returns whether any overlapped.
	bool WaitWriteBacks(uint64_t vaddr, uint64_t size);
	// A fault HandleFault serves on the command processor's thread (perf.csv cp_*_faults).
	void NoteCpFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept;

	GraphicContext&           m_graphics;
	Common::Mutex             m_mutex;
	RenderExecutor            m_render_executor;
	CommandScheduler          m_command_scheduler;
	DescriptorHeap            m_descriptor_heap;
	SamplerCache              m_sampler_cache;
	PageManager               m_page_manager;
	BufferCache               m_buffer_cache;
	ResolveCache              m_resolve_cache;
	TextureCache              m_texture_cache;
	ImageHeap                 m_image_heap;
	PipelineCache             m_pipeline_cache; // Warm-up needs the image heap's descriptor layout.
	OcclusionQueries          m_occlusion_queries;
	mutable std::shared_mutex m_mapped_ranges_mutex;
	RangeSet                  m_mapped_ranges;
	std::unique_ptr<GuestGpu> m_gpu;
	VideoOut::VideoOutDriver* m_video_out             = nullptr;
	bool                      m_fault_process_pending = false;
	bool                      m_bda_logged            = false;
	bool                      m_bda_sync_requested    = true;
	RangeSet                  m_bda_written; // By the command processor (BDA_SYNC_WRITE_RANGES).
	uint8_t                   m_cp_write_mode = CP_WRITE_OFF; // KYTY_CP_WRITE_NOFAULT.
	uint8_t                   m_unmap_ranged_mode  = UNMAP_OFF; // KYTY_UNMAP_RANGED.
	uint8_t                   m_unmap_discard_mode = UNMAP_OFF; // KYTY_UNMAP_DISCARD.
	bool                      m_unmap_discard_pool = false;     // KYTY_UNMAP_DISCARD_POOL.
	CpWriteTotals             m_cp_write_totals;
	uint64_t                  m_cp_write_line_ns = 0; // verify: when the totals were last printed.

	std::unique_ptr<RayTracing> m_ray_tracing;

	Common::Mutex                        m_interrupt_mutex;
	std::vector<InterruptEqRegistration> m_interrupt_eqs;
};

// Around one store of the command processor through the guest mapping (KYTY_CP_WRITE_NOFAULT):
// [vaddr, vaddr + size) are the bytes the store writes, every page of them.
class CpWriteScope final {
public:
	CpWriteScope(RenderContext& renderer, uint64_t vaddr, uint64_t size) noexcept
	    : m_renderer(renderer.CpWriteNoFault() ? &renderer : nullptr) {
		if (m_renderer != nullptr) [[unlikely]] {
			m_renderer->BeginCpWrite(vaddr, size);
		}
	}
	~CpWriteScope() {
		if (m_renderer != nullptr) [[unlikely]] {
			m_renderer->EndCpWrite();
		}
	}
	KYTY_CLASS_NO_COPY(CpWriteScope);

private:
	RenderContext* m_renderer;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
