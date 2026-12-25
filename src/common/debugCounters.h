#ifndef KYTY_COMMON_DEBUG_COUNTERS_H_
#define KYTY_COMMON_DEBUG_COUNTERS_H_

#include <atomic>
#include <chrono>
#include <cstdint>

namespace Common::DebugCounters {

static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<bool>::is_always_lock_free);

// Collect events only while the panel is visible. Relaxed, lock-free atomics keep updates
// cheap and safe in signal handlers. Rates come from comparing two snapshots.
enum class Counter {
	// GPU work.
	Draws,
	DrawInstances,
	IndirectDraws,
	Dispatches,
	QueueSubmits,
	GpuWaits, // CPU blocked on a GPU timeline semaphore.
	GpuWaitNs,
	GpuThreadWaits, // The same, on the guest GPU thread only.
	GpuThreadWaitNs,
	UnmapWaits, // A guest unmap waited until the GPU was idle.
	UnmapWaitNs,
	UnmapWaitsUnregistered, // Only because priority operations were pending.
	FlipWaits,              // The command processor suspended on WaitFlipDone.
	ShRegTableReads,        // SET_SH_REG_INDIRECT tables the command processor read.
	ShRegTableReadsClean,   // On a GPU-written page, but none of their bytes GPU-written.
	ShRegTableReadsDirty,   // GPU-written bytes: the read waits for the GPU.
	DispatchArgReads,       // Thread-dimension DispatchIndirect arguments read on the CPU.
	DispatchArgReadsClean,
	DispatchArgReadsDirty,
	CpReadsFromBacking, // Served from the backing store instead (A/B CP_READ_BACKING).
	SrtWalkerFaults,    // SrtWalker JIT loads that faulted on GPU-tracked memory.
	SrtReadsFromBacking,
	LabelWrites, // End-of-pipe label writes by the command processor.
	LabelWritesClean,
	LabelWritesDirty, // Over GPU-written bytes: downloads them first unless written in order.
	LabelWritesInOrder,
	WrittenBindings, // Shader-written buffer bindings, each marking its whole range GPU-written.
	WrittenBindingBytes,
	DirtyReadsUnchanged, // A read that waited for GPU-dirty bytes found guest memory unchanged.
	DirtyReadsChanged,   // ... found that the GPU had changed them.
	SrtOptionalUnknown,  // Condition-only walker loads that read as unknown (AbSwitch bit 59).
	WaitRegMemBacking,   // WAIT_REG_MEM values read from the backing store (AbSwitch bit 60).
	SrtMemoCalls,        // Materializations with an eligible L1 SRT memo (AbSwitch SRT_REFRESH_MEMO).
	SrtMemoHits,         // ... that reused the previous result.
	SrtPrewalkHits,      // ... that also skipped the walk (AbSwitch SRT_PREWALK_MEMO).
	SrtPrewalkNoRecord,  // Prewalk-eligible materializations without a usable record,
	SrtPrewalkEpochMiss, // ... after a guest map change,
	SrtPrewalkUserDataMiss, // ... with different walker user data, shader base or workgroups,
	SrtPrewalkWatchedMiss,  // ... reading a page with GPU-written bytes,
	SrtPrewalkValueMiss,    // ... with a different loaded DWORD.
	SrtPrewalkNotRecorded,  // Walks not recorded (unknown/skipped loads, GPU-written page).
	TexturePlanMemoHits,    // Sampled texture plans reused (TEXTURE_PLAN_MEMO / TEXTURE_MEMO_WIDE).
	TexturePlanMemoMisses,
	TextureInfoMemoHits,    // Texture image layouts reused (TEXTURE_INFO_MEMO).
	TextureInfoMemoMisses,
	GuestExactServedClean, // KYTY_GUEST_READ_EXACT: reads served from guest memory, no wait,
	GuestExactServedOlder, // ... served from the mapping after their own, older write only,
	GuestExactUndecodable, // ... refused: not a load the handler can complete,
	GuestExactNoWait,      // ... refused: the ordinary read does not wait (or page published),
	GuestExactGenuine,     // ... refused: the read's own bytes are the ones in flight,
	GuestExactServeLimit,  // ... refused: the window was served often enough for this tick,
	GuestExactGuard,       // ... refused: not answered here (no buffer, pending publication).
	GuestExactOlderWaitNs, // The waits of the reads served after an older write.
	ReadbackWaitGuestNs,      // The GPU thread's waits inside synchronous readbacks, by caller:
	ReadbackWaitOwnNs,        // guest threads' read faults, its own reads,
	ReadbackWaitInvalidateNs, // and writes (invalidations).
	GuestExactServedCompare,    // Of the served exact reads: CMP/TEST with a memory operand.
	GuestExactStoreServed,      // KYTY_GUEST_READ_EXACT stores carried out without a wait,
	GuestExactStoreUndecodable, // ... refused: not a store the handler can carry out,
	GuestExactStoreNoWait,      // ... refused: the ordinary write fault does not wait,
	GuestExactStoreGenuine,     // ... refused: a byte of the store is GPU-dirty,
	GuestExactStoreLimit,       // ... refused: the window was served often enough,
	GuestExactStoreGuard,       // ... refused: not answered here.
	GuestExactFlush,            // Submits by the first serve of a window whose tick was open.
	ReadbackWaitsGuest,         // Readback commands that waited 20 us or longer, by caller
	ReadbackWaitsOwn,           // (the counts that belong to ReadbackWait*Ns).
	ReadbackWaitsInvalidate,
	ReadbackServedWindows, // Readback commands that published a window with exact serves,
	ReadbackWaitsServed,   // ... of them: waited 20 us or longer,
	ReadbackWaitServedNs,  // ... their waits,
	ReadbackWaitsLimit,    // ... of the waiting ones: the window had reached its serve limit,
	ReadbackWaitLimitNs,   // ... their waits.
	CpuGatherSeen,     // KYTY_CPU_GATHER: dispatches of the listed copy programs,
	CpuGatherConsumed, // ... carried out by the command processor,
	CpuGatherRefused,  // ... left to the GPU with the switch on (BufferCache::GatherNote),
	CpuGatherVerified, // ... verify: the GPU's bytes were the predicted ones,
	CpuGatherMismatch, // ... or were not.
	CpuFillDwordSeen,     // KYTY_CPU_FILL_DWORD: proven one-word fills left by the fill consumer,
	CpuFillDwordConsumed, // ... carried out by the command processor,
	CpuFillDwordRefused,  // ... left to the GPU with the switch on (FillDwordNote),
	CpuFillDwordVerified, // ... verify: the GPU's DWORD was the predicted one,
	CpuFillDwordMismatch, // ... or was not.
	ReadFastHits,       // Read-only buffer bindings that skipped SynchronizeBuffer (bit 44).
	ReadFastMisses,     // ... that had CPU-written pages to upload (bit 44 on).
	ReadFastImageSyncs, // Fast-path texel bindings that still searched for an image (bit 44).
	ComputeHintHits,     // Compute program lookups its shader's slot answered (KYTY_COMPUTE_HINT).
	ComputeHintStageHits, // ... hits the per-stage hint (KYTY_PROGRAM_HINT) would have answered too.
	ComputeHintMisses,   // ... that searched the program cache (slot empty, collision or new key).
	ComputePipeMemoHits, // Compute pipelines found in their module's slot (KYTY_COMPUTE_HINT).
	DispatchesTiny,      // Direct dispatches of one 1x1x1 workgroup (counted in Dispatches too).
	DispatchNs,          // GPU-thread time in dispatches after the lock (KYTY_DISPATCH_TIMING=1).
	DispatchProgramNs,   // ... of recorded ones: up to the end of GetComputeProgram.
	DispatchBindNs,      // ... then fill checks, pipeline lookup, binding preparation.
	DispatchCommitNs,    // ... then CommitBindings to the end (barriers, bind, dispatch).
	TextureRefreshesGpu, // Bytes of images refreshed after a GPU buffer write over them.
	TextureRefreshesCpu, // Bytes of images refreshed after guest CPU writes.
	GpuBusyNs,           // GPU execution time of command buffers, from timestamps.
	GpuTimedBuffers,
	GpuBusyUnionNs,     // GPU busy time without double-counting overlapping command buffers.
	GpuIdleGapNs,       // GPU time between command buffers with nothing queued (under 1 s each).
	TextureUploadGpuNs, // GPU time of texture refreshes (detile and copy), from timestamps.
	PartialImageWritesSkipped, // Image bytes not refreshed after a partial buffer write (bit 4).
	GuestFlushBarriers,        // Barriers at guest synchronization points (bit 5).
	EagerFlushes,              // Submits without a wait because the GPU ran dry (bit 6).
	GpuFaults,                 // Guest writes to GPU-tracked memory.
	ShadersCompiled,
	ShaderCompileNs,
	PipelinesCreated,
	PipelineCreateNs,
	// Caches.
	TextureUploadBytes,
	TextureDownloadBytes,
	TextureEvictions,
	ColorMetadataReadbacks, // CPU blocked reading back GPU-written DCC/CMASK metadata.
	ColorMetadataReadbackNs,
	ColorMetadataChecks, // GPU clear-key checks of DCC/CMASK metadata.
	BufferUploadBytes,
	BufferDownloadBytes,
	BufferEvictions,
	// Presentation.
	FlipsRequested,
	FlipsRejected, // Guest flip queue was full.
	LateVblanks,   // The present thread fell behind the vblank rate.
	SwapchainRecreations,
	DroppedPresents,
	// Emulator.
	EmulatedInstructions, // Host CPU lacked an instruction the guest used.
	UnresolvedImportCalls,
	GuestFileReadBytes,
	GuestFileWriteBytes,
	AudioUnderruns,
	// The record stream (AbSwitch RECORD_THREAD).
	RecordStreamPackets,     // Packets appended by the GPU thread.
	RecordStreamBytes,       // Bytes appended by the GPU thread.
	RecordStreamDrains,      // Drains (a caller waited for the consumer).
	RecordStreamDirectCalls, // Calls that drained and ran on the caller: a missing hook.
	RecordStreamSleeps,      // Times the consumer slept.
	// The draw chain (AbSwitch DRAW_CHAIN).
	DrawChainTaken,    // Draws that took the previous draw's render targets.
	DrawChainDynKept,  // ... whose dynamic state the previous draw's record covered (bit 46).
	DrawChainPipeKept, // ... that took the previous pipeline without building its key (bit 47).
	// Why a draw did not take the previous draw's render targets (DRAW_CHAIN on, memo rejected).
	TargetMemoStructureMiss, // An image was registered or unregistered since the memo was kept.
	TargetMemoTargetMiss,    // A kept target is unregistered or needs a rebind.
	TargetMemoStateMiss,     // Different registers, rendering instance, masks, slice or PS state.
	TargetMemoInvalidMiss,   // No memo from this executor and command buffer yet.
	TargetMemoSerialMiss,    // A command since changed a register the targets resolve from.
	TargetMemoRenderingMiss, // No rendering instance is open, or a command since began another.
	TargetMemoMaskMiss,      // Different attachment mask, slice or pixel-shader state.
	// Overlapping host elapsed timings, including waits.
	GpuThreadBusyNs,
	PresentNs, // Includes image acquire and overlay preparation.
	PresentAcquireNs,
	OverlayNs,
	// Package B0 (c60-counters): life counters of the measurement switches of 2026-12-24 (0 while
	// they are off).
	FlipStatsRows,         // KYTY_FLIP_STATS: per-flip rows written.
	FlipStatsFaults,       // ... GPU faults its hooks counted (all threads).
	FlipStatsProtectCalls, // ... page-protection calls its hooks counted (all threads).
	RecordRunNs,           // ... record thread time between finding work and running out of it.
	FrameTraceTscPackets,  // KYTY_FRAME_TRACE_TSC: CP steps timed with the TSC (in steps of 256).
	// Package c60-programs, KYTY_SRT_WAIT_FIX (2026-12-24), one block at the end of the enum.
	// SrtDirtyLoads and SrtDirtyLoadNs are counted in every mode, the others only with the switch.
	SrtDirtyLoads,        // Guarded walker loads AbSwitch SRT_READ_BACKING did not serve.
	SrtExactServed,       // ... that the exact read served instead of the download of the window.
	SrtExactWaited,       // ... of those, after waiting for the DWORD's own newest write only.
	SrtExactBacking,      // ... of those, a DWORD without GPU-written bytes: the backing's.
	SrtExactFallbacks,    // ... the exact read refused: the ordinary download ran.
	SrtDirtyLoadNs,       // Elapsed time of the SrtDirtyLoads (fixed cost and GPU wait together).
	SrtVerifyReads,       // verify: served reads compared with the download that followed.
	SrtVerifyInformative, // ... where that download waited for a GPU tick the exact read had not.
	// Guest write faults, fault-ahead and protection calls (combat-60 package "faults"; the fa_*
	// columns of perf.csv).
	FaWriteFaults,   // Guest write faults RenderContext::HandleFault handled.
	FaAheadFaults,   // ... that marked pages beyond their own (KYTY_FAULT_AHEAD_KB).
	FaAheadPages,    // Pages made CPU-dirty and writable without a fault of their own.
	FaAheadUploaded, // Such pages that an upload consumed before they faulted.
	FaSyncPages,     // Tracker pages BufferCache::SynchronizeBda uploaded.
	// The page tracker's protection calls and their pages, on a thread inside a counter batch
	// (the command processor's packet loop) and on every other thread (guest threads in the
	// fault handler, mostly).
	FaProtectCallsCp,
	FaProtectPagesCp,
	FaProtectCallsOther,
	FaProtectPagesOther,
	FaVerifiedPages, // KYTY_FAULT_AHEAD_VERIFY: pages compared with their last upload.
	// KYTY_SHADOW_RATE (graphics/host_gpu/renderer/shadowRate.h).
	ShadowViews,           // Atlas views with a draw, per atlas frame.
	ShadowViewsSkipped,    // Of those, views all of whose draws were dropped.
	ShadowDrawsSkipped,    // Draws dropped before their draw state was built.
	ShadowClearsConverted, // Whole-atlas clears applied as rectangle clears.
	ShadowFallbackLayout,  // A view rectangle appeared, vanished or moved; the atlas was remade.
	ShadowFallbackPersist, // The persistence proof failed.
	ShadowFallbackForeign, // Something that is not a view draw wrote or cleared the atlas.
	ShadowFallbackProgram, // A draw of a skipped view ran: unknown programs or an open query.
	ShadowFallbackOther,   // The view table or the clear rectangles overflowed.
	// Package c60-chain, KYTY_CHAIN_CLASS (graphics/host_gpu/renderer/chainClass.h): the draw chain
	// invalidated per register class.
	ChainClassKeptTargets,  // Draws that took the targets where the global serial would have missed.
	ChainClassKeptDynamic,  // ... kept the dynamic state where the global serial would have missed.
	ChainClassKeptPipeline, // ... kept the pipeline where the global serial would have missed.
	ChainClassBumpTargets,  // Changed register writes (and pending HTile clears) that moved the
	                        // targets serial.
	ChainClassBumpDynamic,  // ... the dynamic-state serial.
	ChainClassBumpPipeline, // ... the pipeline serial.
	ChainClassBumpAll,      // Packets, resets and unclassified registers that moved all three.
	ChainClassEqualWrites,  // Writes of a classified register with the value it already had.
	ChainClassNoneWrites,   // Writes of registers no kept result depends on.
	ChainClassVerified,     // KYTY_CHAIN_CLASS=verify: kept results checked, all three consumers.
	ChainClassVerifiedTargets,  // ... of those, the draws ChainClassKeptTargets counts.
	ChainClassVerifiedDynamic,  // ... ChainClassKeptDynamic counts.
	ChainClassVerifiedPipeline, // ... ChainClassKeptPipeline counts.
	// Page protection on the command processor's thread (package W3, 2026-12-24).
	CpProtectCalls, // Page tracker protection calls.
	CpProtectHost,  // The host calls they became: one per guest mapping a call crosses.
	CpProtectPages,
	CpProtectNs,    // Time inside them (KYTY_FAULT_STATS=1 only).
	CpTightenCalls, // ... of the calls, those to read-only or no-access.
	// BufferCache::SynchronizeBda.
	BdaSyncs,        // Calls with queued ranges.
	BdaSyncsBatched, // ... that took the per-region pass (KYTY_BDA_PROTECT_BATCH).
	BdaRegions,      // Tracker region passes of the batched path.
	BdaPages,        // Pages queued for upload (4 KiB each).
	BdaProtectCalls, // The protection calls made inside the walk, as CpProtect* count them.
	BdaProtectHost,
	BdaProtectPages,
	BdaProtectNs,     // KYTY_FAULT_STATS=1 only.
	BdaCallsPerRange, // Calls of the per-range version: made, or replayed (verify, FAULT_STATS).
	BdaCallsBatched,  // Calls of the batched version, made.
	BdaWalkNs,        // Collecting and protecting.
	BdaCopyNs,        // UploadCopies.
	BdaVerified,      // Region passes KYTY_BDA_PROTECT_BATCH=verify compared.
	// Hardware faults handled on the command processor's thread, and KYTY_CP_WRITE_NOFAULT.
	CpWriteFaults,
	CpReadFaults,
	CpWritePrepared, // Pages invalidated ahead of a store instead of faulting.
	CpWriteChecks,   // Stores looked at.
	// SynchronizeBda again: system calls rather than page-manager calls.
	BdaMergedRuns,    // Calls the batched walk saves: a run that went on into another piece.
	BdaHostPerRange,  // Host calls of the per-range version: made, or replayed.
	BdaHostBatched,   // Host calls of the batched version: made, or simulated (FAULT_STATS, off).
	// KYTY_SHADOW_TIME: command-processor time in draw packets (ns) and the packets, by class.
	ShadowCpDraws,     // Draw packets whose depth target is the tracked atlas.
	ShadowCpNs,        // Their handling, entry to return.
	ShadowCpHookNs,    // Of that, inside the hooks of KYTY_SHADOW_RATE (the census work).
	ShadowCpPreNs,     // From the previous draw packet's return to their entry (register writes).
	ShadowSkipCpDraws, // Atlas draw packets that were dropped (a reduced rate).
	ShadowSkipCpNs,
	ShadowSkipCpPreNs,
	OtherDrawCpDraws,  // Every other draw packet.
	OtherDrawCpNs,
	OtherDrawCpHookNs,
	OtherDrawCpPreNs,
	// KYTY_CHAIN_CLASS=verify: of the draws ChainClassVerifiedTargets counts, those whose repeated
	// acquire had work that =1 defers (a target untracked, CPU-dirty or buffer-modified, or the
	// rendering instance ended): where =1 and the base differ beyond the kept values.
	ChainClassVerifiedAcquireWork,
	// KYTY_VBLANK_FLIP0: ticks of the present thread between two vblanks, and the flips
	// presented on them.
	VblankFineTicks,
	VblankFineFlips,
	// KYTY_FLIP_ON_READY: the present thread was woken by a flip that became ready, and the flips
	// presented on such a wake.
	FlipReadyWakes,
	FlipReadyFlips,
	// KYTY_DISPATCH_DIMS_GPU (c60-dargs): thread-dimension DISPATCH_INDIRECTs with GPU-written
	// arguments that were dispatched from GPU memory, that dispatch nothing on either path, and
	// that fell back to the CPU read (reasons: the "dispatch-dims:" line).
	DispatchDimsGpuTaken,
	DispatchDimsGpuSkipped,
	DispatchDimsGpuFallback,
	// The command processor's readback waits (>= 20 us, as ReadbackWaitsOwn counts them) inside
	// the CPU read of thread-dimension DISPATCH_INDIRECT arguments, and their time. With or
	// without the switch.
	DispatchArgWaits,
	DispatchArgWaitNs,
	// combat-60 package "unmap": guest unmaps on the GPU thread.
	UnmapCommands,     // Unmap commands,
	UnmapCommandNs,    // ... and their whole time on the GPU thread (wait and cache work).
	UnmapRangedSkips,  // KYTY_UNMAP_RANGED: returned at once where the drain would have waited
	                   // (verify: drained, and the rule would not have waited),
	UnmapRangedSkipNs, // ... verify only: how long those drains took.
	UnmapInvalidateNs, // The buffer cache's part: tracker walk, downloads and their waits.
	UnmapDownloads,    // Downloads of GPU-written buffer bytes made by unmaps,
	UnmapDownloadBytesKept,     // ... their bytes where the memory stays allocated (or unknown),
	UnmapDownloadBytesZeroed,   // ... where it is flexible memory (zero-filled when reused),
	UnmapDownloadBytesReleased, // ... where it is pooled memory (released as it is).
	UnmapDiscards,     // KYTY_UNMAP_DISCARD: downloads dropped (verify: that would be dropped),
	UnmapDiscardBytes,
	// KYTY_RELAXED_FLOAT / --relaxed-shader-float: modules compiled (not loaded from the store)
	// under a relaxed float mode, the emitter sites in them at which that mode left out or
	// replaced exact code, and the modules that declared DenormFlushToZero (mode 3).
	RelaxedFloatModules,
	RelaxedFloatSites,
	HostFlushModules,
	// KYTY_FLIP_EVENT_EARLY: end-of-pipe flips whose flip event and status were given to the
	// title at the request, and those requested while the switch acted that stay at the present
	// (an older flip of the port still untold, or a synchronized port).
	FlipEventsEarly,
	FlipEventsEarlyHeld,
	// Wait packets for a display buffer (WaitFlipDone) that named a buffer, those that had to
	// wait (one per packet; FlipWaits counts every failed check), and the time they waited. With
	// or without the switch.
	FlipDoneChecks,
	FlipDoneWaits,
	FlipDoneWaitNs,
	// KYTY_FLIP_EVENT_EARLY: flip packets the command processor held back because the port had
	// its allowed number of flips in flight, and the time they waited.
	FlipSlotWaits,
	FlipSlotWaitNs,
	// KYTY_REFRESH_SKIP: guest bytes of image uploads left out (in verify with ",alias": cleared
	// to the poison color instead), by class; the uploads left out; and of verify the cover events
	// read back after their dispatch and those among them with a texel the dispatch did not store.
	RefreshSkipCoverBytes,
	RefreshSkipAliasTargetBytes,
	RefreshSkipAliasMetaBytes,
	RefreshSkipAliasStorageBytes,
	RefreshSkips,
	RefreshSkipVerified,
	RefreshSkipVerifyBad,
	// combat-60 package "unmap", build 2 (KYTY_STAGE_LARGE_INVALIDATION_READBACKS). Invalidation
	// readbacks holding at least the staging threshold of GPU-written bytes, by the way their
	// bytes reached guest memory, with or without the switch:
	InvalLargeInPlace,       // read in place from the buffer's own mapping,
	InvalLargeInPlaceBytes,  // ... their bytes,
	InvalLargeInPlaceNs,     // ... and the time of the read and the publication (no wait).
	InvalLargeStaged,        // copied on the GPU to cached staging memory and published from it,
	InvalLargeStagedBytes,   // ... their bytes,
	InvalLargeStagedNs,      // ... and the time from the reservation to the publication (wait included).
	InvalStageVerified,      // verify: in-place readbacks compared with their staged copy,
	InvalStageVerifiedBytes, // ... and the bytes compared.
	InvalStageRaced,         // staged readbacks that read bytes in place while their copy was queued,
	InvalStageRacedBytes,    // ... the bytes they read in place,
	InvalStageRaceDone,      // ... and those that had read everything before the copy completed.
	// combat-60 package "unmap", build 3 step A (KYTY_UNMAP_DEAD_CENSUS=1, zero without it):
	// unmap commands whose buffer download held GPU-written bytes, by what became of the
	// direct memory behind the range (counted when it is known, bytes = the GPU-written bytes).
	UnmapRbCommands,   // such commands,
	UnmapRbBytes,      // ... and their GPU-written bytes;
	UnmapRbDead,       // released before any new mapping, no other mapping at the unmap,
	UnmapRbDeadBytes,
	UnmapRbLive,       // mapped again before a release (also: partly released, partly mapped),
	UnmapRbLiveBytes,
	UnmapRbAlias,      // another mapping of the same pages was alive at the unmap.
	UnmapRbAliasBytes,
	// combat-60 package "unmap", build 3 step B1 (KYTY_UNMAP_DEFER, zero without it): unmap
	// commands whose GPU-written bytes stayed in their buffer (verify: would have stayed),
	UnmapDefer,
	UnmapDeferBytes,
	UnmapDeferDropped,        // ... records ended by the release of their direct memory,
	UnmapDeferDroppedBytes,   // ... and the bytes released;
	UnmapDeferPublished,      // records the buffer cache resolved (published; verify: compared),
	UnmapDeferPublishedBytes, // ... and the bytes it wrote into the backing;
	UnmapDeferVerified,       // verify: records compared with the backing,
	UnmapDeferVerifiedBytes,  // ... and the bytes compared.
	Count
};

enum class Peak { ShaderCompileNs, PipelineCreateNs, Count };

// Maxima since they were last taken (perf.csv takes them once per row).
enum class RowMax {
	FlipsInFlight, // Flips of one port requested and not yet presented, after a request.
	Count
};

namespace Detail {
inline std::atomic<bool>     g_enabled {false};
inline std::atomic<uint64_t> g_counters[static_cast<int>(Counter::Count)] {};
inline std::atomic<uint64_t> g_peaks[static_cast<int>(Peak::Count)] {};
inline std::atomic<uint64_t> g_row_max[static_cast<int>(RowMax::Count)] {};
// A submission's counters, accumulated on the submitting thread and added with one atomic per
// counter (BatchScope, used around the command processor's packet loop).
inline thread_local uint64_t g_batch[static_cast<int>(Counter::Count)] {};
inline thread_local uint32_t g_batch_depth = 0;
} // namespace Detail

[[nodiscard]] inline bool Enabled() noexcept {
	return Detail::g_enabled.load(std::memory_order_relaxed);
}

inline void SetEnabled(bool enabled) noexcept {
	Detail::g_enabled.store(enabled, std::memory_order_relaxed);
}

// Whether the calling thread is inside a BatchScope (the command processor in its packet loop).
[[nodiscard]] inline bool InBatch() noexcept {
	return Detail::g_batch_depth != 0;
}

inline void Add(Counter counter, uint64_t value = 1) noexcept {
	if (!Enabled()) {
		return;
	}
	const auto index = static_cast<uint32_t>(counter);
	if (Detail::g_batch_depth != 0) {
		Detail::g_batch[index] += value;
		return;
	}
	Detail::g_counters[index].fetch_add(value, std::memory_order_relaxed);
}

// Adds the calling thread's pending counters. Counters read from another thread see a batch only
// after the submitting thread flushes it; rate samples compare whole seconds, so this is invisible.
inline void FlushBatched() noexcept {
	auto& batch = Detail::g_batch;
	for (uint32_t i = 0; i < static_cast<uint32_t>(Counter::Count); i++) {
		const auto value = batch[i];
		if (value != 0) {
			batch[i] = 0;
			Detail::g_counters[i].fetch_add(value, std::memory_order_relaxed);
		}
	}
}

// Accumulates every Add() on this thread until the outermost scope ends (the command processor
// wraps its packet loop: a draw adds several counters, each was an atomic RMW on a shared line).
class BatchScope final {
public:
	BatchScope() noexcept {
		if (Enabled()) {
			Detail::g_batch_depth++;
		}
	}
	~BatchScope() {
		if (Detail::g_batch_depth != 0 && --Detail::g_batch_depth == 0) {
			FlushBatched();
		}
	}
	BatchScope(const BatchScope&)            = delete;
	BatchScope& operator=(const BatchScope&) = delete;
};

class ScopedTimer final {
public:
	explicit ScopedTimer(Counter duration): ScopedTimer(Counter::Count, duration) {}
	ScopedTimer(Counter count, Counter duration, Peak peak = Peak::Count)
	    : m_count(count), m_duration(duration), m_peak(peak),
	      m_start(Enabled() ? std::chrono::steady_clock::now()
	                        : std::chrono::steady_clock::time_point {}) {}
	~ScopedTimer() {
		if (m_start == std::chrono::steady_clock::time_point {} || !Enabled()) {
			return;
		}
		const auto elapsed =
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                              std::chrono::steady_clock::now() - m_start)
		                              .count());
		if (m_count != Counter::Count) {
			Add(m_count);
		}
		Add(m_duration, elapsed);
		if (m_peak != Peak::Count) {
			auto& peak     = Detail::g_peaks[static_cast<int>(m_peak)];
			auto  previous = peak.load(std::memory_order_relaxed);
			while (previous < elapsed &&
			       !peak.compare_exchange_weak(previous, elapsed, std::memory_order_relaxed)) {
			}
		}
	}
	ScopedTimer(const ScopedTimer&)            = delete;
	ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
	Counter                               m_count;
	Counter                               m_duration;
	Peak                                  m_peak;
	std::chrono::steady_clock::time_point m_start;
};

[[nodiscard]] inline uint64_t Get(Counter counter) noexcept {
	const auto index = static_cast<uint32_t>(counter);
	const auto value = Detail::g_counters[index].load(std::memory_order_relaxed);
	return Detail::g_batch_depth != 0 ? value + Detail::g_batch[index] : value;
}

[[nodiscard]] inline uint64_t Get(Peak peak) noexcept {
	return Detail::g_peaks[static_cast<int>(peak)].load(std::memory_order_relaxed);
}

inline void NoteMax(RowMax which, uint64_t value) noexcept {
	if (!Enabled()) {
		return;
	}
	auto& slot     = Detail::g_row_max[static_cast<int>(which)];
	auto  previous = slot.load(std::memory_order_relaxed);
	while (previous < value &&
	       !slot.compare_exchange_weak(previous, value, std::memory_order_relaxed)) {
	}
}

// The maximum noted since the last call, which starts a new one at 0.
[[nodiscard]] inline uint64_t TakeMax(RowMax which) noexcept {
	return Detail::g_row_max[static_cast<int>(which)].exchange(0, std::memory_order_relaxed);
}

} // namespace Common::DebugCounters

#endif /* KYTY_COMMON_DEBUG_COUNTERS_H_ */
