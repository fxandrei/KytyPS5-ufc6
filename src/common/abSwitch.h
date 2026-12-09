#ifndef KYTY_COMMON_AB_SWITCH_H_
#define KYTY_COMMON_AB_SWITCH_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>

// Switches for A/B performance experiments, one bit each (bits 0-62). KYTY_AB=<mask> sets them at
// startup. With KYTY_PERF_CSV, the file named by KYTY_AB_FILE is re-read once per second, so a
// test harness can alternate variants inside one run and compare them on the same scene.
namespace Common::AbSwitch {

// Bit 63 marks a mask not read yet. The mask is constant-initialized, so Mask() costs one load:
// a function-local static there cost 0.5% of the command processor (a thread-local epoch check
// on every call).
inline constexpr uint64_t    UNSET = uint64_t {1} << 63u;
inline std::atomic<uint64_t> g_mask {UNSET};

// The switches that measured faster and showed no problem: FLIP_RUNAHEAD, CP_READ_BACKING,
// SRT_READ_BACKING, LABEL_IN_ORDER, EAGER_FLUSH, EAGER_FLUSH_COARSE, IMAGE_POOL,
// QUEUED_SUBMIT, DIRECT_READBACK, BDA_SYNC_PER_SUBMIT, LAZY_GPU_POLL, BDA_SYNC_WRITE_RANGES,
// PIPELINE_BIND_DEDUPE, TARGET_LOOKUP_MEMO, SPIN_YIELD, SRT_LOAD_CHECK, SPIN_GPU_WAIT,
// DIRECT_URGENT_SUBMIT, EARLY_FLUSH_WRITERS, UPLOAD_PRECHECK, LRU_TOUCH_MEMO, TEXTURE_INFO_MEMO,
// EXACT_DRAW_STATE, COMPUTE_BIND_DEDUPE, RANGE_WRITE_TICKS, SHADER_MAP_CACHE, IMAGE_START_INDEX,
// RECORD_THREAD, DRAW_CHAIN, DRAW_CHAIN_DYNAMIC, DRAW_CHAIN_PIPELINE, SPIN_GPU_WAIT_TUNE and
// SRT_REFRESH_MEMO.
// KYTY_AB=0 turns them all off.
[[nodiscard]] constexpr uint64_t Bit(uint32_t bit) noexcept {
	return uint64_t {1} << bit;
}
inline constexpr uint64_t DEFAULT_MASK = Bit(0) | Bit(1) | Bit(2) | Bit(3) | Bit(6) |
                                         Bit(8) | Bit(9) | Bit(10) | Bit(11) | Bit(13) | Bit(14) |
                                         Bit(15) | Bit(16) | Bit(17) | Bit(19) | Bit(20) | Bit(21) |
                                         Bit(22) | Bit(23) | Bit(24) | Bit(27) | Bit(28) | Bit(31) |
                                         Bit(32) | Bit(33) | Bit(34) | Bit(36) | Bit(37) | Bit(45) |
                                         Bit(46) | Bit(47) | Bit(49) | Bit(52) | Bit(54) | Bit(55) | Bit(57) | Bit(58) |
                                         Bit(59) | Bit(60) | Bit(62) | Bit(7) | Bit(43) | Bit(44) | Bit(42);

// The first call reads KYTY_AB; a mask stored meanwhile (KYTY_AB_FILE) is kept.
[[nodiscard]] inline uint64_t ReadInitialMask() noexcept {
	const char* value = std::getenv("KYTY_AB");
	uint64_t    mask  = value != nullptr ? std::strtoull(value, nullptr, 0) & ~UNSET : DEFAULT_MASK;
	uint64_t    unset = UNSET;
	if (!g_mask.compare_exchange_strong(unset, mask, std::memory_order_relaxed)) {
		mask = unset;
	}
	return mask;
}

[[nodiscard]] inline uint64_t Mask() noexcept {
	const auto mask = g_mask.load(std::memory_order_relaxed);
	if (mask != UNSET) [[likely]] {
		return mask;
	}
	return ReadInitialMask();
}

[[nodiscard]] inline bool Enabled(uint32_t bit) noexcept {
	return (Mask() & (uint64_t {1} << bit)) != 0;
}

// Bits in use.
inline constexpr uint32_t FLIP_RUNAHEAD = 0; // Render into a display buffer once its flip is prepared.
// Command-processor reads of guest memory on a GPU-written page whose own bytes the GPU did not
// write come from the backing store, without the fault and the wait for the GPU.
inline constexpr uint32_t CP_READ_BACKING = 1;
// The same for the shader resource-table walker (SrtWalker JIT) loads: the fault handler completes
// a load of clean bytes from the backing store.
inline constexpr uint32_t SRT_READ_BACKING = 2;
// End-of-pipe labels over GPU-written bytes are written to guest memory and, in command order, to
// the cached GPU copy, instead of first downloading the GPU bytes under them.
inline constexpr uint32_t LABEL_IN_ORDER = 3;
// Experiment: a shader-written buffer that covers less than a quarter of an image starting at the
// same address does not make the whole image refresh from the buffer copy. Frostbite reuses
// render-target memory for small transient buffers; the bytes written there are lost to the image.
inline constexpr uint32_t PARTIAL_IMAGE_WRITES = 4;
// Compute dispatches are ordered by the guest's own synchronization (partial flushes, end-of-pipe
// and acquire events, submission starts), as on the hardware, instead of a full barrier around
// each dispatch. Dispatches with emulated LDS or GDS keep their barriers.
inline constexpr uint32_t GUEST_BARRIERS = 5;
// The open command buffer is submitted, without waiting, as soon as the GPU has run out of work
// (checked every 16 recorded draws or dispatches) or after 256 of them, so recording and GPU
// execution overlap instead of alternating at the sync points.
inline constexpr uint32_t EAGER_FLUSH = 6;
// Bit 7 was SKIP_DRAW_CHECKS (the per-draw proof that scalar specialization reads do not overlap
// image, attachment or shader-buffer writes). Upstream eb3cb472 removed the proof and its
// BufferResource::write_extent entirely (the shader is now written so the reads are exact), so the
// bit is reserved and unused.
// EAGER_FLUSH checks every 64 recorded draws or dispatches instead of 16: fewer and larger
// submits when the GPU is waiting for the command processor (each submit costs the driver
// about 13 us of CPU in the fight). Together with EARLY_FLUSH_WRITERS, which spends those submits
// on the writers that readbacks wait for, the fight ran ~3-5% faster.
inline constexpr uint32_t EAGER_FLUSH_COARSE = 8;
// In DEFAULT_MASK since 2026-11-20 (no crowd 1.024 9/13, crowd 1.021 12/17; verify clean): with TEXTURE_MEMO_WIDE, a texture plan memo entry also keeps the image
// FindImage returned for it and the texture cache's structure generation; while no image was
// registered or unregistered since, the next hit reuses that image (ReuseImage) without the region
// search. Only when FindImage did not move the view. KYTY_VERIFY_TEXTURE_IMAGE=1 checks every reuse.
inline constexpr uint32_t TEXTURE_IMAGE_MEMO = 7;
// Correctness experiment (2026-11-20): a guest mprotect sets the host protection of its pages
// directly (ProtectMemory -> GuestAddressSpace::Protect -> VirtualProtect) and so drops the GPU
// tracker's protections: CPU writes to write-watched pages stop faulting (the GPU keeps stale copies)
// and GPU-modified pages become readable with stale guest bytes. With this bit, a guest mprotect to
// any accessible mode first calls Memory::InvalidateMemory on the range (downloads GPU-written data,
// marks the pages CPU-written, untracks images), as host file reads do. Suspected cause of the
// intermittent page-sized tile corruption in UFC 6 (it imports sceKernelMprotect).
inline constexpr uint32_t MPROTECT_TRACKING = 30;
// Images that DeleteImage frees are kept, up to 512 MiB, for a CreateImage with the same
// parameters: Frostbite recreates its transient render targets every frame, and creating and
// freeing their dedicated memory costs the command processor about 3% in the fight.
inline constexpr uint32_t IMAGE_POOL = 9;
// Command buffers without semaphores are submitted by a scheduler thread, in order, instead of
// by the command processor: vkQueueSubmit costs the driver about 13 us of CPU each, 5,000 times a
// second in the fight.
inline constexpr uint32_t QUEUED_SUBMIT = 10;
// A read of GPU-written guest memory copies it straight from the guest buffer, mapped through the
// resizable BAR, once the commands that last wrote the buffer have completed, instead of
// recording a copy, submitting and waiting for all the work recorded so far.
inline constexpr uint32_t DIRECT_READBACK = 11;
// A physical core is kept for the GPU command-processor thread (see common/corePlacement.h).
inline constexpr uint32_t RESERVE_CORE = 12;
// Guest memory that game threads write reaches the buffers that shaders address directly (BDA)
// once per slice of a guest submission, and after each command-processor write, instead of before
// every such draw or dispatch: the CPU writes what a submission reads before submitting it.
inline constexpr uint32_t BDA_SYNC_PER_SUBMIT = 13;
// The timeline semaphore that tells which GPU work has completed is read (a driver call) on every
// 64th draw or dispatch instead of on each, and not again by the eager-flush check.
inline constexpr uint32_t LAZY_GPU_POLL = 14;
// With BDA_SYNC_PER_SUBMIT, a command-processor write synchronizes only the bytes it wrote (an
// end-of-pipe label, about 450 per frame in the fight), not everything game threads wrote since
// the slice began.
inline constexpr uint32_t BDA_SYNC_WRITE_RANGES = 15;
// A draw does not bind the graphics pipeline that the command buffer already has bound.
inline constexpr uint32_t PIPELINE_BIND_DEDUPE = 16;
// A render-target slot whose registers have not changed (HW::Context stamps) reuses its last
// resolved descriptor and image while the texture cache's image set is the same.
inline constexpr uint32_t TARGET_LOOKUP_MEMO = 17;
// Experiment: guest GPU timestamps run slower within each frame (Sync::ReadReferenceClock), so
// dynamic resolution stops reading command-processor time as GPU time.
inline constexpr uint32_t GPU_TIME_COMPRESS = 18;
// A guest thread that reads the clock in a tight loop sleeps 1 ms after every 4096 reads made
// within 2 ms (kernel/pthread.cpp, KernelClockGettime): UFC 6's audio watchdog spins a core.
inline constexpr uint32_t SPIN_YIELD = 19;
// The resource-table walker looks a page up before each guest load and reads GPU-written pages
// through a call instead of taking a page fault (SrtWalker.cpp, LoadGuest).
inline constexpr uint32_t SRT_LOAD_CHECK = 20;
// The command-processor thread polls the GPU timeline for up to 2 ms before a blocking wait
// (MasterSemaphore::Wait): its waits are mostly short readbacks.
inline constexpr uint32_t SPIN_GPU_WAIT = 21;
// A flush that the command processor waits for next (a readback of GPU-written bytes) is
// submitted on its own thread instead of through the submission thread.
inline constexpr uint32_t DIRECT_URGENT_SUBMIT = 22;
// A draw or dispatch that writes into a buffer whose readback once had to wait for the GPU is
// submitted as soon as it is recorded (CommandScheduler::RequestFlushAfterRecord).
inline constexpr uint32_t EARLY_FLUSH_WRITERS = 23;
// A read-only buffer binding first checks, without the region locks, whether the CPU modified
// any of its pages (MemoryTracker::ForEachUploadRange, and BufferCache::ObtainBuffer before its
// small-range stream copy): most bindings have nothing to upload.
inline constexpr uint32_t UPLOAD_PRECHECK = 24;
// The command-processor thread runs above normal priority (without RESERVE_CORE's pinning).
inline constexpr uint32_t GPU_THREAD_PRIORITY = 25;
// A readback whose writer is still being recorded copies through cached host memory (the copy
// rides the flush it needs anyway) instead of reading the resizable BAR afterwards.
inline constexpr uint32_t READBACK_COPY_WHEN_FLUSHING = 26;
// A buffer or image remembers the tick of its LRU entry, so touching it again in the same frame
// does not look the entry up (an allocation of its own in the LRU's deque) only to find it current.
inline constexpr uint32_t LRU_TOUCH_MEMO = 27;
// A texture binding reuses the image layout (ImageInfo, after UpdateSize) it decoded the last
// time it saw the same descriptor with the same resource flags (RenderExecutor::ResolveTexture).
inline constexpr uint32_t TEXTURE_INFO_MEMO = 28;
// Diagnostic: every draw and dispatch spins 0.6 us more on the command processor (DelayProbe), to
// measure how much frame time a microsecond of command-processor work costs.
inline constexpr uint32_t CP_DELAY_PROBE = 29;

// DrawIndex and DrawAuto reuse one draw state and reset only what a draw reads before writing,
// instead of value-initializing ~17 KB per draw (DrawRenderState::Reset; 2.1% of the command
// processor in memset).
inline constexpr uint32_t EXACT_DRAW_STATE = 31;
// A guest dispatch does not bind the compute pipeline that the command buffer already has bound
// (RenderExecutor::BindComputePipeline). The tiler and the fault manager reset the tracker.
inline constexpr uint32_t COMPUTE_BIND_DEDUPE = 32;
// A readback of GPU-written bytes waits for the newest write in flight that covers those bytes
// (BufferCache::ReadbackWriteTick), not for the newest write anywhere in the cached buffer, which
// merges overlapping guest buffers into ranges of hundreds of MiB.
inline constexpr uint32_t RANGE_WRITE_TICKS = 33;
// Shader map lookups (ShaderGetMappedData, per stage of every draw and dispatch) go through a
// per-thread cache validated by the map's generation instead of a mutex and a hash probe.
inline constexpr uint32_t SHADER_MAP_CACHE = 34;
// Diagnostic, never on by default: a buffer store through a descriptor the shader builds from
// GPU data (no static source) is dropped instead of ending the emulator. UFC 6's PS5 Pro path
// (--trinity) stores through such descriptors; this shows how far the Pro path gets.
inline constexpr uint32_t DROP_SELECTED_STORES = 35;
// The texture cache counts its images per start address: FindImageFromRange and
// InvalidateMemoryFromGPU, which run for formatted and written buffer bindings and only look for
// images starting at the bound address, return at once when none does, instead of walking every
// image page of the bound range (chenxiao07 fork, 05287b245).
inline constexpr uint32_t IMAGE_START_INDEX = 36;
// The GPU thread's Vulkan commands (vkCmd*, descriptor updates, begins, ends and submits) are
// deep-copied into a ring and recorded by the scheduler's submit thread, which also submits in
// order (CommandStream, commandHooks.cpp). The NVIDIA driver takes ~16% of the command processor,
// which this moves to a second thread.
inline constexpr uint32_t RECORD_THREAD = 37;
// A/B only: with RECORD_THREAD, a flush that DIRECT_URGENT_SUBMIT would submit on the command
// processor itself drains the stream and submits directly, instead of pushing through the stream.
inline constexpr uint32_t RECORD_URGENT_DIRECT = 38;
// A/B only: CommitBindings hands push constants plus the push-descriptor writes over as one
// payload call instead of three copied hooked calls (later step).
inline constexpr uint32_t RECORD_BINDINGS_PAYLOAD = 39;
// A/B only: the small per-draw copies of CPU-written ranges are made by the recording thread, in
// order with the commands (later step).
inline constexpr uint32_t DEFER_GUEST_COPIES = 40;
// The buffer cache collects buffers no draw or dispatch used for KYTY_BUFFER_IDLE_FRAMES frames
// (default 60), whatever the cache holds, not only under memory pressure. Every registered buffer
// keeps its pages write-tracked; a streaming title leaves thousands of stale ones over memory it
// rewrites each frame, and each write then faults and each BDA walk uploads and re-protects
// buffers nothing reads (Cozmaaa fork, 741ad572: +19% in UFC 5 fights).
inline constexpr uint32_t BUFFER_IDLE_GC = 41;
// The end-of-pipe interrupt of a RELEASE_MEM is raised on the command processor right after its
// label write, instead of as a priority operation that waits for the submission's tick (the
// private UFC 6 build does this). Reads of GPU-written memory still wait on their write ticks,
// so the guest cannot observe stale bytes; only the wake-up itself moves earlier.
// In DEFAULT_MASK since 2026-12-07 (4K fight, same-process A/B in two sessions: FPS median 1.154 9/9 and
// 1.141 8/8, 49.0 -> 56.6 and 49.7 -> 56.3 FPS; B-phase screenshots clean; runs 4k-7/4k-8 in
// kyty-dev/handoff/2026-12-07/4k). At 4K the guest's wake-up waited for the host GPU on the critical path.
inline constexpr uint32_t EOP_IRQ_AT_CP = 42;
// Experimental, default off (2026-11-21): the resource-table walker (SrtWalker JIT) runs a second
// code variant compiled next to the reference one, with the same results: the last page found
// without GPU-written bytes stays in a register, so a load from it skips the page-table lookup
// (one lookup per page and walk instead of one per DWORD); the lookup and the slow path run out
// of line; the walker zeroes its state bytes and the flat SRT with vector stores instead of
// rep stosb and vector::assign. Both variants are compiled when this bit is set at startup, with
// KYTY_AB_FILE or with KYTY_VERIFY_WALKER=1 (which runs both on every walk and exits on a
// difference); KYTY_WALKER_PREFETCH=1 also prefetches the walked descriptor lines at walk entry.
inline constexpr uint32_t SRT_WALKER_FAST = 43;
// A draw keeps its resolved render targets (descriptions, attachments and the rendering state)
// for the next draw while no command that could change them ran and the same rendering instance
// is open; that draw then skips resolving registers and acquiring the targets again (Bruno
// Cardenas Torres 28073f9ed; the same design is in the private UFC 6 build, KYTY_DRAW_CHAIN).
inline constexpr uint32_t DRAW_CHAIN = 45;
// A draw that took the previous draw's render targets (DRAW_CHAIN), with the same last
// pre-rasterization stage and no command since that could have changed a context register, keeps
// the dynamic state the previous draw recorded instead of working out sixteen viewports and
// scissors and a dozen values to record nothing (Bruno Cardenas Torres dc7524760).
inline constexpr uint32_t DRAW_CHAIN_DYNAMIC = 46;
// A draw with the previous draw's targets and target-state serial, the same stages and the same
// vertex input layout, topology and pixel input takes the previous pipeline without zeroing,
// filling and hashing its half-kilobyte key (Bruno Cardenas Torres 9153daf18).
inline constexpr uint32_t DRAW_CHAIN_PIPELINE = 47;
// One physical core for the GPU command-processor thread and a second for the record-stream
// consumer, every other thread of the process off both (corePlacement.cpp; KYTY_GPU_CORE and
// KYTY_RECORD_CORE pick the logical processors, 0 = no second core).
inline constexpr uint32_t OWN_CORES = 48;
// Within SPIN_GPU_WAIT, the GPU timeline is polled every four pauses instead of every sixteen:
// the thread has nothing else to do while it waits, and the looser poll lost 3% (it woke later).
inline constexpr uint32_t SPIN_GPU_WAIT_TUNE = 49;
// Consecutive compute dispatches are ordered by one deferred ShaderAccessBarrier instead of a
// pre-write hazard and a post-dispatch access barrier around each dispatch (private UFC 6 build).
inline constexpr uint32_t COMPUTE_CHAIN = 50;
// At a guest release/acquire point, flush the deferred compute barrier only, and only if one is
// pending, instead of a full all-commands GuestFlushBarrier (only meaningful with COMPUTE_CHAIN).
inline constexpr uint32_t BARRIER_LITE = 51;
// A shader whose resource table walked to the same descriptor bytes as its last refresh reuses
// the materialized resources, specialization and the last matching module instead of re-decoding
// every descriptor and re-searching the module list (pipelineCache.cpp, ResourceMaterialization.cpp).
// Diagnostic only, never on by default: KYTY_VERIFY_SRT_MEMO=1 re-materializes on every reuse and
// exits on any difference.
inline constexpr uint32_t SRT_REFRESH_MEMO = 52;
// Experimental, default off: cache the pure pre-FindImage plan for sampled nonheap textures.
// Dynamic image lookup, synchronization, view validation, acquisition and transitions still run.
// KYTY_VERIFY_TEXTURE_PLAN=1 recomputes each hit without either descriptor-plan cache.
inline constexpr uint32_t TEXTURE_PLAN_MEMO = 53;
// Experimental, default off: return an empty vertex binding before constructing guest ranges
// when the shader has no vertex-buffer slots. Disabled on the VI probe path; A/B with probes off.
inline constexpr uint32_t EMPTY_VERTEX_FAST_PATH = 54;
// Experimental, default off (2026-11-18): a readback of GPU-written guest memory widens to a 64 KiB
// window around the read instead of 512 KiB. The BAR copy of the wider window cost ~4.9 ms/flip
// in the UFC 6 fight (16 readbacks/flip, ~300 us each); a narrower one may fault more often.
inline constexpr uint32_t SMALL_DOWNLOAD_WINDOW = 55;
// Experimental, same idea: 16 KiB (bit 56) or 4 KiB (bit 57) windows; the smallest set bit wins.
inline constexpr uint32_t DOWNLOAD_WINDOW_16K = 56;
inline constexpr uint32_t DOWNLOAD_WINDOW_4K  = 57;
// Experimental (2026-11-18): a CPU write queues its pages for the BDA sync even when no DMA shader
// has accessed them yet. Without it, a shader's first read of such a page returns the GPU copy from
// before the write (only a fault is recorded); UFC 6's b059f33ca3077aac then walks stale lists and a
// dispatch takes up to ~130 ms ("GPU stall" episodes in localLightShadow).
inline constexpr uint32_t BDA_SYNC_ALL_WRITES = 58;
// Experimental (2026-11-19): an SRT walker load that only decides block conditions reads as
// unknown, instead of waiting, when a GPU write still in flight covers it; the unknown condition
// reaches both successors (the conservative resource set). In UFC 6's fight such loads (counters
// written by compute shaders ad1a9c77/085e9fdd/f9c1e0b0, tested by `count <= undef` conditions in
// b54f4ecc/9ad619ec/a2932b1d) waited ~90 ms/s of the GPU thread for a result that is unknown anyway.
inline constexpr uint32_t SRT_OPTIONAL_DIRTY_UNKNOWN = 59;
// Experimental (2026-11-19): WAIT_REG_MEM reads its value from the backing store when the page is
// GPU-written but the waited bytes are not (as CP_READ_BACKING does for other command-processor
// reads). In UFC 6 every such wait read clean bytes, and the fault's 4 KiB download waited only for
// writes still in flight to other bytes of the page (~4% of the GPU thread in the no-crowd fight).
inline constexpr uint32_t WAIT_REG_MEM_BACKING = 60;
// Experimental (2026-11-19): skip the SRT walk itself when a Program's walker inputs are unchanged
// since its last walk (user data, shader base, and every DWORD the walker loaded, on pages without
// GPU-written bytes, with no guest map change in between). Builds on SRT_REFRESH_MEMO (whose L1
// key hit 72% of the eligible materializations in UFC 6's no-crowd fight). KYTY_VERIFY_PREWALK=1
// walks anyway and exits on a difference.
inline constexpr uint32_t SRT_PREWALK_MEMO = 61;
// In DEFAULT_MASK since 2026-11-20 (no crowd FPS 1.033 16/17, crowd 1.013 8/12; verify clean): wider texture memos. TEXTURE_INFO_MEMO uses 4096 slots instead of 512,
// and the pre-FindImage texture plan memo (as TEXTURE_PLAN_MEMO, which it implies) is addressed by
// the plan's inputs - the resource fields it reads and the T# - in 4096 slots instead of by
// (module, resource index) in 128. UFC 6 binds more distinct textures per frame than either held.
// KYTY_VERIFY_TEXTURE_PLAN=1 still recomputes every plan hit.
inline constexpr uint32_t TEXTURE_MEMO_WIDE = 62;
// Correctness experiment (2026-11-20): the kernel's read, pread and readv read guest files through a
// host buffer and copy into guest memory (as AMPR reads already do). A host read straight into guest
// memory fails (ERROR_NOACCESS, ignored before) when the GPU thread write-protects its pages while
// it runs - InvalidateMemory queues them for BDA sync, which uploads and re-protects them - leaving
// the rest of the buffer unread. Suspected cause of the intermittent tile corruption under load.
inline constexpr uint32_t GUEST_READ_BOUNCE = 63;
// Experimental (2026-11-21): a read-only buffer binding none of whose pages the CPU wrote since their
// last upload (the lock-free UPLOAD_PRECHECK test, or the small-range region query ObtainBuffer has
// already made) returns from ObtainBuffer without entering SynchronizeBuffer, and a texel binding
// skips the image search when no image can start at its address (the IMAGE_START_INDEX bucket bit,
// read without the texture-cache lock: only the GPU thread registers images). Needs UPLOAD_PRECHECK.
// KYTY_VERIFY_READ_FAST_PATH=1 runs the full path as well and exits on a difference.
inline constexpr uint32_t READ_BINDING_FAST_PATH = 44;

// The CP_DELAY_PROBE spin.
inline void DelayProbe() noexcept {
	if (!Enabled(CP_DELAY_PROBE)) {
		return;
	}
	const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(600);
	while (std::chrono::steady_clock::now() < end) {
	}
}

} // namespace Common::AbSwitch

#endif /* KYTY_COMMON_AB_SWITCH_H_ */
