#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferWriteOrigin.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cpuGather.h"

#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	// A guest unmap (GPU thread): InvalidateMemory, with the range's GPU-written bytes counted
	// by what the unmap does to the memory (RenderContext::UNMAP_BACKING_*). Drop
	// (KYTY_UNMAP_DISCARD): those bytes are not copied into guest memory and nothing waits for
	// their write tick; the tracker and the dirty ranges end as after the copy. Count: copied,
	// and counted as Drop would drop them. Only a download that lies inside the unmapped range
	// is dropped: a readback window that reaches beyond it is copied whole.
	enum class UnmapDiscard : uint8_t { Copy, Count, Drop };
	// `defer`: KYTY_UNMAP_DEFER, below; null without it.
	void UnmapMemory(uint64_t vaddr, uint64_t size, uint8_t backing, UnmapDiscard discard,
	                 const LibKernel::Memory::UnmapDeferOffer* defer = nullptr);
	struct UnmapDownloadTotals {
		uint64_t downloads = 0, download_bytes = 0, discards = 0, discard_bytes = 0;
	};
	[[nodiscard]] UnmapDownloadTotals GetUnmapDownloadTotals() const noexcept {
		return m_unmap_totals;
	}
	// combat-60 package "unmap", build 2. KYTY_STAGE_LARGE_INVALIDATION_READBACKS=0|1|verify|ab,
	// read once at startup; off when unset, 0 or anything else.
	//   1       A synchronous invalidation readback holding at least the threshold of GPU-written
	//           bytes is copied on the GPU into cached staging memory and published from there,
	//           instead of being read in place from the buffer's own mapping (device memory
	//           behind the resizable BAR: 1.3-3.6 ms per MiB in UFC 6's unmaps).
	//   verify  The in-place read publishes, as without the switch. The staged copy of the same
	//           ranges is recorded where =1 would record it, waited for, and compared with the
	//           bytes the in-place read published, range by range. The first difference prints
	//           one "stage-inval-verify: UNSAFE" line and ends the process.
	//   ab      =1 while AbSwitch bit 51 is set (BARRIER_LITE, the carrier of KYTY_UNMAP_RANGED
	//           and KYTY_UNMAP_DISCARD: the three are one factor when more than one is `ab`).
	// The staged copies of this switch use a ring of their own (64 MiB, made by the constructor
	// while the switch is not off), not the download ring that image downloads and asynchronous
	// buffer downloads share: those keep their bytes in that ring until a later tick publishes
	// them, and the switch must not lap it.
	// KYTY_STAGE_INVALIDATION_MIN_KIB=<4..65536>: the threshold in KiB (default 1024, the value
	// of the switch as it was before build 2; unset, not a number or out of range: 1024).
	// KYTY_STAGE_INVALIDATION_RACE=0: the staged route as it was (record the copy, wait for its
	// tick, publish from the staging memory). Otherwise the wait is not idle: the copy's tick
	// is queued behind everything recorded before it, while the in-place route may read as
	// soon as the last writer's tick has completed. So, when that writer is in an earlier tick,
	// the readback submits the copy, reads in place 64 KiB at a time until the copy's tick has
	// completed, and takes the rest from the staged copy; a readback that has read everything
	// by then does not wait for the copy. Both sides read the same bytes (what verify checks).
	enum class StageInvalidations : uint8_t { Off, On, Verify, Ab };
	[[nodiscard]] static StageInvalidations ParseStageInvalidations(const char* text) noexcept;
	[[nodiscard]] static uint64_t ParseStageInvalidationBytes(const char* text) noexcept;
	// Synchronous invalidation readbacks of at least the threshold, by route (any mode).
	struct StageInvalidationTotals {
		uint64_t in_place = 0, in_place_bytes = 0; // Read in place.
		uint64_t staged = 0, staged_bytes = 0;     // Through a staged copy.
		uint64_t verified = 0, verified_bytes = 0; // verify: in-place readbacks compared.
		uint64_t dedicated = 0; // Staged copies that did not fit the ring (a buffer of their own).
		// Of the staged ones: those that read bytes in place while the copy was queued, those
		// bytes, and those that needed no byte of the copy.
		uint64_t raced = 0, raced_bytes = 0, race_done = 0;
	};
	[[nodiscard]] StageInvalidationTotals GetStageInvalidationTotals() const noexcept {
		return m_stage_totals;
	}
	// combat-60 package "unmap", build 3 step B1. KYTY_UNMAP_DEFER (kernel/memory.h, where the
	// switch and the books of the physical ranges are). An unmap command that comes with an offer
	// leaves the GPU-written bytes of a readback window in the buffer when the range's memory
	// keeps its bytes, the offer has direct memory of the unmapped range behind every one of them
	// and the buffer can be read in place: no submit, no wait and no copy, the dirty ranges and
	// the tracker end as after the copy. The bytes are a record here, by guest
	// address, with the tick of their last writer. A record is resolved (read in place after that
	// tick and published by physical offset; verify: compared with what the unmap published)
	//   - when the kernel layer asks, ahead of a mapping of the direct memory or of a new mapping
	//     at the guest addresses (ResolveDeferredUnmaps, a synchronous command);
	//   - before the cache is asked for a buffer, a fill or a copy over its guest addresses: an
	//     upload, a GPU write or a guest read of them could follow;
	//   - when the garbage collector has run twice since the unmap.
	// A release of the direct memory ends a record without a publication; the cache forgets it
	// at its next look (UnmapDeferGeneration). A buffer under a record is not collected, a join
	// moves the bytes into the new buffer and the record waits for that copy as well.
	void ResolveDeferredUnmaps(std::span<const uint64_t>           ids,
	                           LibKernel::Memory::UnmapDeferReason reason);
	[[nodiscard]] size_t DeferredUnmaps() const noexcept { return m_deferred.size(); }
	// A guest write fault at vaddr with fault-ahead (KYTY_FAULT_AHEAD_KB,
	// graphics/host_gpu/faultAhead.h): InvalidateMemory(vaddr, 1), and clean pages around the
	// faulting one inside [clip_begin, clip_end) become CPU-dirty and writable with it and are
	// queued for the next BDA synchronization before a write can reach them. Returns the number of
	// pages marked beyond the faulting one.
	uint32_t               InvalidateWriteFault(uint64_t vaddr, const FaultAheadPolicy& policy,
	                                            uint64_t clip_begin, uint64_t clip_end);
	// KYTY_FAULT_RECORD: MemoryTracker::FaultWindowMask.
	[[nodiscard]] uint32_t FaultWindowMask(uint64_t vaddr, uint64_t clip_begin, uint64_t clip_end,
	                                       uint64_t& state) {
		return m_memory_tracker.FaultWindowMask(vaddr, clip_begin, clip_end, state);
	}
	// `fault_rip`: the faulting instruction when a host exception asks, else 0. Only
	// KYTY_READ_WAIT_STATS reads it.
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false,
	                                  uint64_t fault_rip = 0);
	// KYTY_READBACK_GUEST_WAIT: the GPU write tick a guest thread's ReadMemory would wait for on the
	// GPU thread (0: none pending); submits the open command buffer if the writes are in it.
	[[nodiscard]] uint64_t PendingReadbackTick(uint64_t vaddr, uint64_t size, bool is_write);
	// KYTY_GUEST_READ_EXACT (2026-12-24, default off): the read of exactly the bytes a load reads.
	// A read fault on a GPU-written page names one byte, so ReadMemory downloads the page's window
	// and waits for the newest write in flight over ANY GPU-dirty range of it. ReadExact answers
	// for [vaddr, vaddr + size) alone, and only when that avoids a wait:
	//   - the window's tick is complete (the ordinary read would not wait): refused, so that the
	//     ordinary read publishes the window and later reads of it cost nothing;
	//   - no byte of the read is GPU-dirty: the bytes are guest memory, served without any wait;
	//   - its dirty bytes' newest write is older than the one the window waits for: that older
	//     tick is awaited (if still running) and the bytes come from the host-visible mapping;
	//   - its dirty bytes are written by the write the window waits for: refused (same wait).
	// A served value is therefore never predicted or reused: it is guest memory for bytes the GPU
	// did not write, or the mapping after every recorded write over those bytes has completed.
	// Nothing is published or unprotected and no dirty range changes: the window stays as it was,
	// which is why a window serves at most ExactServeLimit() reads per awaited tick; the next
	// read is refused and the ordinary read publishes the window. GPU thread only.
	enum class ExactRead : uint8_t {
		ServedClean,  // No GPU-dirty byte in the read: guest memory, without a wait.
		ServedOlder,  // Dirty bytes of an older write than the window's: the mapping, after that one.
		Undecodable,  // (The callers') the faulting instruction is not a load they can complete.
		NotTracked,   // The page is not GPU-modified (any more): the ordinary read does nothing.
		WouldNotWait, // The window's tick is complete: the ordinary read publishes without a wait.
		Genuine,      // The read's own bytes are written by the write the window waits for.
		ServeLimit,   // Served often enough from this window for this tick.
		Guard,        // Not answered here: switches, no cached buffer, a pending publication.
		Count
	};
	[[nodiscard]] static constexpr bool ExactServed(ExactRead result) noexcept {
		return result == ExactRead::ServedClean || result == ExactRead::ServedOlder;
	}
	[[nodiscard]] static const char* ExactReadName(ExactRead result) noexcept;
	// What ReadExact saw, for KYTY_READ_WAIT_STATS and the verify mode.
	struct ExactReadNote {
		uint64_t window_tick = 0; // ReadbackWriteTick over the window's GPU-dirty ranges.
		uint64_t exact_tick  = 0; // The same over the dirty parts of the read; 0: none.
		uint64_t known_tick  = 0; // The GPU tick known complete when the read was classified.
		int64_t  wait_ns     = 0; // ServedOlder: the wait for exact_tick.
		uint32_t dirty_bytes = 0; // GPU-dirty bytes of the read.
		uint32_t serves      = 0; // Serves of this window for window_tick, this one included.
	};
	static constexpr uint64_t ExactReadMaxBytes = 64;
	[[nodiscard]] ExactRead ReadExact(uint64_t vaddr, void* data, uint64_t size,
	                                  ExactReadNote* note = nullptr);
	// The store of a write fault on such a page, for exactly the bytes [vaddr, vaddr + size) it
	// writes. The ordinary write fault downloads the window first (the same wait) and makes the
	// page writable. WriteExact carries the store out instead, only when that avoids the wait
	// and NO byte of the store is GPU-dirty: the bytes go to guest memory through its backing
	// and, with an ordered copy at the current tick, into the cached buffer (the pair of
	// statements WriteLabelInOrder makes for a label). Tracker state, protection and dirty
	// ranges do not change, so the GPU's ranges are published later exactly as they would have
	// been, and that publication writes only dirty bytes: it cannot touch the store. A store
	// that overlaps a GPU-dirty byte is refused (Genuine): there the order of the GPU's write
	// and the store matters, and the ordinary path keeps it. The answers are ReadExact's;
	// ServedClean means stored. The caller then runs what a write fault runs after the buffer
	// cache (texture cache, image heap); nothing is queued for the BDA synchronization, which
	// uploads CPU-written pages: the page is not one, and the buffer already holds the bytes.
	// GPU thread only, between packets (a command of a guest thread).
	[[nodiscard]] ExactRead WriteExact(uint64_t vaddr, const void* data, uint64_t size,
	                                   ExactReadNote* note = nullptr);
	// The reader of an exact read, taken on its own thread.
	struct ExactReader {
		uint64_t rip    = 0;     // The faulting instruction; 0 when the reader is not an exception.
		uint32_t packet = 0;     // FrameTrace::t_packet, read only while KYTY_READ_WAIT_STATS is on.
		uint8_t  source = 0;     // FrameTrace::ReadbackSourceKind of the reader.
		bool     cp     = false; // The command processor itself reads.
		bool     store  = false; // A store (WriteExact), not a load.
	};
	// Counts one attempt (perf.csv columns gre_*; KYTY_READ_WAIT_STATS 'exact' lines). Any thread.
	void NoteExactRead(ExactRead result, const ExactReader& reader, const ExactReadNote& note);
	// KYTY_GUEST_READ_EXACT=verify, GPU thread, after ReadExact served `exact` (size bytes at
	// vaddr): runs the ordinary waiting read of the same bytes, which publishes the window, and
	// compares what it published. Ends the emulator with one line on the first difference.
	void VerifyExactRead(uint64_t vaddr, const void* exact, uint64_t size, ExactRead result,
	                     const ExactReadNote& note, const ExactReader& reader);
	// KYTY_GUEST_READ_EXACT=verify, GPU thread, in the command in which WriteExact stored the
	// `size` bytes `data` at vaddr. Three checks: (1) the window's GPU-dirty ranges are what
	// they were before the store, so none of the GPU's bytes is lost; (2) the ordinary write
	// fault's download, run here, waits for the window's tick and publishes those ranges, and
	// (3) guest memory under the store still holds the stored bytes afterwards, so the
	// publication did not clobber it. Ends the emulator with one line on a difference. The page
	// is CPU-written afterwards, as on the unchanged path, which the caller then takes: the
	// instruction stores natively, and the caller compares that store with `data`.
	void VerifyExactStore(uint64_t vaddr, const void* data, uint64_t size,
	                      const ExactReadNote& note, const ExactReader& reader);
	// The serves (loads and stores) a window gives per awaited tick
	// (KYTY_GUEST_READ_EXACT_LIMIT, default 512).
	[[nodiscard]] uint32_t ExactServeLimit() const noexcept { return m_exact_serve_limit; }
	[[nodiscard]] bool     ReadWaitStatsOn() const noexcept { return m_read_wait_top != 0; }
	// Ends the draw window, whose draws share the stream copies of CPU-written ranges.
	void                   EndDrawWindow() noexcept { m_draw_window++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {},
	                                                        const BufferWriteOrigin* origin = nullptr);
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
			case MemoryUsage::Guest: break; // Guest allocations are not utility streams.
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	// `clear_meta` false (KYTY_META_CLEAR_GUARD=3): the fill is not a clear of the metadata
	// registered at `vaddr`, whose clear state then stays as it is.
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds, uint64_t submit = 0,
	                const char* packet = "none", bool clear_meta = true);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds, uint64_t submit = 0, const char* packet = "none");
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	// A command-processor label over GPU-written bytes: writes it to guest memory and, after the
	// work recorded so far, to the cached copy, so the GPU bytes under it need no download.
	// False when it cannot; then store through the guest mapping.
	[[nodiscard]] bool WriteLabelInOrder(uint64_t vaddr, const void* value, uint64_t size);
	// KYTY_CPU_GATHER (2026-12-24, default off), GPU thread: a dispatch of a program that only
	// copies (CpuGather::FORMS) carried out at its place in command order. What happened to the
	// dispatches of those programs:
	enum class GatherNote : uint8_t {
		Seen,             // Dispatches of a listed shader.
		Memory,           // Carried out: the destination was CPU memory and is still.
		InOrder,          // Carried out: bytes of a GPU-written page replaced in command order.
		Module,           // Left to the GPU: another module of the shader than the known one,
		Shape,            // ... the program or the dispatch is not of the known shape,
		Size,             // ... no thread or more than CpuGather::MAX_BYTES,
		Bounds,           // ... a thread reaches outside a binding (or a binding without a size),
		Overlap,          // ... the loaded and the stored bytes overlap,
		Unmapped,         // ... a range is not mapped or not readable,
		Publish,          // ... an image has guest bytes still to publish,
		SourceDirty,      // ... a loaded byte is GPU-written: the CPU does not know it,
		SourceImage,      // ... an image starts at the source binding,
		DestinationImage, // ... the destination is image memory,
		Store,            // ... the store in command order was not possible.
		Verified,         // verify: the GPU's bytes were the predicted ones,
		Mismatch,         // ... or not.
		Count,
	};
	// The bytes the dispatch stores (CpuGather::DestinationBytes of them, to `data`) when every
	// byte it loads is one the CPU knows: not GPU-written (m_gpu_modified_ranges), so guest memory
	// holds what a binding recorded now reads there. Seen when it can be carried out, else why not.
	[[nodiscard]] GatherNote PlanGather(const CpuGather::Form& form, uint64_t threads,
	                                    GuestRange source, GuestRange destination, uint8_t* data);
	// Stores the planned bytes: into guest memory as a CPU fill does (FillBuffer) when the range
	// is not GPU-written memory, else as a label in command order (WriteLabelInOrder).
	[[nodiscard]] GatherNote StoreGather(uint64_t vaddr, const uint8_t* data, uint64_t size);
	void NoteGather(GatherNote note) noexcept { ++m_gather_notes[static_cast<size_t>(note)]; }
	[[nodiscard]] uint64_t GatherNotes(GatherNote note) const noexcept {
		return m_gather_notes[static_cast<size_t>(note)];
	}
	[[nodiscard]] static const char* GatherNoteName(GatherNote note) noexcept;
	// KYTY_GDS_STALL_NOTES (2026-12-03): the newest end-of-pipe labels and how each was stored,
	// so a GDS restore note can name the label that wrote its source. GPU thread only.
	struct LabelNote {
		enum class Path : uint8_t {
			Mapping,       // Through the guest mapping (its fault keeps the cached copy current).
			BackingOnly,   // Beside GPU-written bytes, guest memory only: the cached copy keeps
			               // its old bytes (KYTY_LABEL_BESIDE_BACKING_ONLY=1, upstream behavior).
			BesideInOrder, // Beside GPU-written bytes, guest memory and cached copy in order.
			DirtyInOrder,  // Over GPU-written bytes (AbSwitch LABEL_IN_ORDER).
		};
		uint64_t vaddr  = 0;
		uint64_t size   = 0;
		uint64_t value  = 0;
		uint64_t tick   = 0;
		uint64_t submit = 0;
		Path     path   = Path::Mapping;
	};
	void NoteLabel(LabelNote note);
	[[nodiscard]] const LabelNote* FindLabel(uint64_t vaddr) const;
	[[nodiscard]] static const char* LabelPathName(LabelNote::Path path);
	// KYTY_COUNT_TRACE=<file> (2026-12-04, diagnostic, no added GPU commands): every write the
	// cache makes or observes in guest buffer memory, in recording order, in a ring; a selected
	// consumer binding (KYTY_COUNT_TRACE_SLOT=<hex shader>:<slot>, default the UFC 6 hair counts
	// b37644325c6f10c6:5) reports the ones overlapping its range since its previous report.
	struct TraceEvent {
		uint64_t    begin    = 0;
		uint64_t    end      = 0;
		uint64_t    tick     = 0;
		uint64_t    sequence = 0;
		uint64_t    shader   = 0; // diag_writer when recorded.
		uint64_t    module   = 0; // diag_module when recorded.
		// Fill value, copy source, image read address, or an upload's first nonzero byte address.
		uint64_t    value    = 0;
		// Submit, a packed image description, or an upload's end of its last nonzero dword.
		uint64_t    detail   = 0;
		const char* kind     = "";
		const char* packet   = "";
		bool        gpu_thread = true;
	};
	[[nodiscard]] static bool CountTraceEnabled() noexcept;
	// The consumer selected by KYTY_COUNT_TRACE_SLOT, as {shader, slot}.
	[[nodiscard]] static std::pair<uint64_t, uint32_t> CountTraceConsumer() noexcept;
	void NoteTraceEvent(const char* kind, uint64_t begin, uint64_t end, uint64_t value = 0,
	                    uint64_t detail = 0, const char* packet = "");
	// A guest flip: a range seen for the first time reports from the start of the previous frame.
	void NoteTraceFlip();
	void ReportCountTrace(uint64_t shader, uint64_t submit, uint64_t vaddr, uint64_t size);
	// The module of the shader whose bindings RebindBuffers prepares, else 0 (KYTY_COUNT_TRACE).
	static inline uint64_t diag_module = 0;
	// The GPU-dirty range holding `vaddr` as {begin, end}, or {0, 0}. For diagnostics.
	[[nodiscard]] std::pair<uint64_t, uint64_t> GpuDirtyRangeAt(uint64_t vaddr) const {
		return m_gpu_modified_ranges.Containing(vaddr);
	}
	// KYTY_SRT_DIRTY_STATS diagnostics (2026-11-19): the newest recorded GPU write that covers
	// `vaddr` (end == 0 when none), tagged with the shader whose bindings were being prepared.
	struct CoveringWrite {
		uint64_t begin  = 0;
		uint64_t end    = 0;
		uint64_t tick   = 0;
		uint64_t writer = 0;
	};
	[[nodiscard]] CoveringWrite NewestCoveringWrite(uint64_t vaddr, BufferWriteOrigin* origin = nullptr) const;
	// KYTY_SHADOW_RATE=census: the number of GPU writes recorded so far, and how many of those
	// recorded after number `since` overlap [begin, end). *lost: some of them have left the ring,
	// so the count is a lower bound. GPU thread only.
	[[nodiscard]] uint64_t GpuWriteTotal() const noexcept { return m_gpu_write_total; }
	[[nodiscard]] uint32_t GpuWritesSince(uint64_t begin, uint64_t end, uint64_t since,
	                                      bool* lost) const noexcept;
	uint64_t NextWriteTraceSequence() { return ++m_write_trace_sequence; }
	// True when a recorded GPU write the GPU has not completed yet (as far as the CPU knows) may
	// cover `vaddr`, conservatively true when such a write left the ring (AbSwitch
	// SRT_OPTIONAL_DIRTY_UNKNOWN). GPU thread only.
	[[nodiscard]] bool HasInFlightWriteAt(uint64_t vaddr) const;
	// KYTY_SRT_WAIT_FIX (2026-12-24), see LibKernel::Memory::TryReadGpuExactDword. GPU thread only.
	// The download of the DWORD at `vaddr` alone. When all four bytes are GPU-written and every
	// recorded write over them has completed, they are final in the mapped guest buffer (AbSwitch
	// RANGE_WRITE_TICKS: each write that leaves guest bytes GPU-written has a ring entry at its
	// tick; with DIRECT_READBACK the mapping shows them). A write over the DWORD that is still
	// running is waited for, alone: submitted when its tick is still open, and its buffer marked
	// for EARLY_FLUSH_WRITERS, as DownloadBufferMemory does. A write over other bytes of the
	// readback window is not waited for.
	// GpuExactMode::Publish then does for these four bytes what DownloadBufferMemory does for its
	// window: they go to the backing store and leave the GPU-dirty ranges, and a tracker page left
	// without GPU-written bytes is unmarked (as WriteLabelInOrder does). Every other GPU-written
	// byte of the window stays as it was. The other modes change nothing.
	// A DWORD without any GPU-written byte on a GPU-modified page is the backing store's
	// (ServedBacking), as AbSwitch SRT_READ_BACKING serves it, but refused only while a
	// publication to guest memory is pending over its own page, not anywhere.
	[[nodiscard]] LibKernel::Memory::GpuExactRead
	ReadExactDword(uint64_t vaddr, uint32_t& value, LibKernel::Memory::GpuExactMode mode,
	               LibKernel::Memory::GpuExactInfo* info = nullptr);
	// The tick a synchronous download of the readback window around `vaddr` would wait for now,
	// when that tick is still running; else 0 (KYTY_SRT_WAIT_FIX=verify: was the comparison with
	// the download informative). Changes nothing.
	[[nodiscard]] uint64_t DiagReadbackWaitTick(const Buffer& buffer, uint64_t vaddr);
	// KYTY_SRT_DIRTY_STATS diagnostics: the newest in-flight write tick covering [vaddr, vaddr + size)
	// and the newest overlapping [window_begin, window_end), 0 when none; writer of the first.
	struct InFlightTicks {
		uint64_t exact = 0, window = 0, writer = 0, known = 0;
	};
	[[nodiscard]] InFlightTicks DiagInFlightTicks(uint64_t vaddr, uint64_t size,
	                                              uint64_t window_begin, uint64_t window_end) const;
	// The tag of later GPU writes: the shader hash RebindBuffers prepares, else 0.
	static inline uint64_t diag_writer = 0;
	// KYTY_READ_WAIT_STATS=<n> (2026-12-23, diagnostic; unset or 0: off and ReadMemory unchanged;
	// 1: on, reporting the 8 readers, pages and addresses that waited longest in each interval;
	// n >= 2: the n longest, at most 64). One synchronous read (not a write fault) of GPU-written
	// memory, as ReadMemory's command saw it on the GPU thread: what it had to wait for, and what
	// it would have waited for had only its own bytes counted. Both ticks come from
	// ReadbackWriteTick, the function the download asks, over the GPU-dirty ranges of the window
	// and over their parts inside the read; ring writes whose bytes are clean again do not count.
	struct ReadWaitSample {
		enum class Class : uint8_t {
			NoWait, // The window's tick was complete: the read does not wait today either.
			Clean,  // No GPU-dirty byte in the classified bytes; only their window has some.
			Older,  // Dirty, and their newest write is older than the one the window waits for.
			Same,   // Dirty, and their newest write is the one the window waits for.
		};
		uint64_t address      = 0; // The first byte read: a fault's address.
		uint64_t size         = 0; // As requested: 1 for a fault, which does not know its width.
		uint64_t exact_end    = 0; // Classified: [address, exact_end), 8 bytes or `size` if longer.
		uint64_t window_begin = 0; // The readback window this read downloaded.
		uint64_t window_end   = 0;
		uint64_t window_tick  = 0; // ReadbackWriteTick over the window's GPU-dirty ranges.
		uint64_t exact_tick   = 0; // The same over the dirty parts of the classified bytes; 0: none.
		uint64_t known_tick   = 0; // The GPU tick known complete when the read arrived.
		uint64_t waited_tick  = 0; // The tick the download did wait for (path B or S), else 0.
		int64_t  wait_ns      = 0; // Its flush, wait and priority operations.
		int64_t  total_ns     = 0; // The download with its copy and publication.
		// KYTY_READBACK_GUEST_WAIT: the tick a guest reader waited for on its own thread before
		// its command ran (0: none), and for how long. The command then found that tick complete,
		// so the class and wait_ns say what was left to wait for (usually nothing, NoWait): this
		// wait is reported beside them and is not classified. Only the first download of a read
		// carries it.
		uint64_t guest_tick    = 0;
		int64_t  guest_wait_ns = 0;
		CoveringWrite cover;        // The newest recorded GPU write over `address`; end 0: none.
		const char*   cover_site   = "";
		const char*   cover_packet = "";
		CoveringWrite window_cover; // The write in flight that set window_tick; end 0: not in the ring.
		const char*   window_site = "";
		uint64_t before = 0; // The backing bytes at `address` before and after the download.
		uint64_t after  = 0;
		uint64_t rip    = 0; // The faulting instruction; 0 when the reader is not a host exception.
		std::array<uint8_t, 16> code {}; // Its first code_bytes bytes.
		uint32_t packet      = 0; // FrameTrace::t_packet of the reader; 0 outside a trace window.
		uint32_t dirty_bytes = 0; // GPU-dirty bytes among the classified ones.
		uint8_t  source      = 0; // FrameTrace::t_source of the reader; 0 outside a trace window.
		uint8_t  code_bytes  = 0;
		uint8_t  value_bytes = 0; // Bytes of `before` and `after` that were read.
		Class    read_class  = Class::NoWait;
		char     path        = '-'; // The download: B in place (BAR), S staged copy, N nothing to copy.
		bool     dirty       = false; // A GPU-dirty byte lies in [address, address + size).
		bool     exact_done  = false; // exact_tick was complete: the bytes themselves need no wait.
		bool     value_known = false; // `before` and `after` were both read.
		bool     changed     = false; // They differ.
		bool     cp          = false; // The command processor itself read, not a guest thread.
		bool     evicted     = false; // A write that left the ring was in flight: both ticks hold it.
		bool     mismatch    = false; // The download waited for another tick than window_tick.
	};
	// The n of KYTY_READ_WAIT_STATS: 0 off, 1 gives 8, larger values are capped at 64.
	[[nodiscard]] static uint32_t ParseReadWaitStats(const char* text) noexcept;
	// Color metadata the GPU found free of the clear keys in `keys` (bits of code >> 5) stays so
	// until a GPU write or download.
	void               MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys);
	[[nodiscard]] bool IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const;
	void               ProcessFaultBuffer();
	void               ProcessLoopGuard() { m_fault_manager.ProcessLoopGuard(); }
	// Uploads the CPU-dirty bytes of the queued ranges `mapped` covers behind one barrier pair.
	void SynchronizeBda(const RangeSet& mapped);
	// Queue after the range's state change becomes visible, or a drain could consume it first.
	void                   QueueBdaSync(uint64_t vaddr, uint64_t size, bool is_write = false);
	// Every GPU write recorded since the last call now carries the current tick: a draw's or
	// dispatch's written bindings are marked during its preparation, and a flush there moves the
	// command into a later command buffer. Called right after each draw or dispatch is recorded.
	void RetagGpuWrites();
	// KYTY_UNMAP_TARGETED (2026-11-21): a program that may address guest buffers through BDA is
	// being prepared; it may use every registered buffer.
	void NoteBdaProgram() noexcept { m_bda_pending = m_track_uses; }
	// Use ticks are kept only for the unmap rule=use and the unmap verify mode.
	void SetUseTracking(bool enabled) noexcept { m_track_uses = enabled; }
	// An upper bound of the newest tick at which recorded GPU work may use a cached buffer
	// overlapping [vaddr, vaddr + size) (bindings, uploads, copies, BDA programs), or 0 when no
	// cached buffer overlaps it (the current tick when an overlapping buffer is cached and use
	// tracking is off). GPU thread only. Cached buffers are separate allocations, so this
	// work never touches guest memory; the unmap rule=use and its verify mode use it.
	[[nodiscard]] uint64_t NewestUseTick(uint64_t vaddr, uint64_t size);
	static constexpr uint64_t PENDING_USE = UINT64_MAX;
	// Bumped whenever JoinOverlap merges a buffer away (and deletes it).
	[[nodiscard]] uint64_t MergeCount() const { return m_merge_count; }
	// KYTY_STALE_REFRESH (2026-12-23), mode only: a GPU write history that outlives the 2048-entry
	// ring (2.4-5.3 UFC 6 frames at native 4K). EnableGpuWriteHistory turns it on; TextureCache
	// calls it when the mode is set, before the first GPU write. Until then RecordGpuWrite and
	// RetagGpuWrites do nothing for it, and nothing but MayHaveGpuWriteSince ever reads it.
	struct GpuWriteSince {
		enum class State : uint8_t {
			None,      // Every write into the range is known to be older than the tick.
			Known,     // A content write at or after the tick, or not re-tagged yet, intersects it.
			MergeOnly, // Only buffer-merge copies (JoinOverlap: bytes the cache already held) do.
			Unknown,   // The history cannot tell: off, enabled late, or a newer write elsewhere in
			           // a 1 MiB block displaced an older one that may intersect the range.
		};
		State       state   = State::Unknown;
		uint64_t    begin   = 0; // Known: the newest such write.
		uint64_t    end     = 0;
		uint64_t    tick    = 0;
		const char* site    = ""; // BufferWriteOrigin::site; "gpu-write" without an origin.
		bool        pending = false; // Not re-tagged yet: its tick can still rise.
		bool        exact   = false; // Answered from the ring, which held every write since the tick.
	};
	void EnableGpuWriteHistory();
	// KYTY_REFRESH_CENSUS (2026-12-24), census only: what the ring holds about the GPU writes
	// into a guest range. EnableWriteNotes keeps the site and the input (a fill's value, a copy's
	// source, a download's image) of every write beside its ring slot; until then RecordGpuWrite
	// does nothing for it. TextureCache calls it when the census is on.
	struct RangeWrite {
		uint64_t    begin      = 0;
		uint64_t    end        = 0; // 0: none.
		uint64_t    writer     = 0; // diag_writer: the shader of a written binding, else 0.
		uint64_t    input      = 0; // BufferWriteOrigin::input.
		const char* site       = ""; // BufferWriteOrigin::site; "gpu-write" without an origin.
		const char* packet     = ""; // BufferWriteOrigin::packet.
		uint32_t    fill_words = 0; // diag_fill_words and diag_fill_value when recorded.
		uint32_t    fill_value = 0;
	};
	struct RangeWrites {
		// Content writes: every write but buffer merges (bytes the cache already held) and image
		// downloads (bytes an image already held).
		uint32_t content   = 0;
		uint32_t fills     = 0; // "gpu-fill"
		uint32_t bindings  = 0; // "shader-binding"
		uint32_t copies    = 0; // "copy-from-memory", "copy-from-gds"
		uint32_t others    = 0;
		uint32_t downloads = 0; // "image-download"
		uint32_t merges    = 0; // "buffer-merge"
		// The hull and the union of the content writes, clipped to the range. union_bytes is exact
		// up to 64 writes and the hull's size beyond (approximate: set).
		uint64_t lo          = 0;
		uint64_t hi          = 0; // 0: no content write.
		uint64_t union_bytes = 0;
		bool     approximate = false;
		// Writes since `since` have left the ring: every count above is a lower bound.
		bool lost = false;
		// The newest content writes, newest first (unclipped).
		std::array<RangeWrite, 4> newest {};
	};
	void EnableWriteNotes();
	[[nodiscard]] RangeWrites WritesIntoRange(uint64_t begin, uint64_t end, uint64_t since) const;
	// KYTY_REFRESH_CENSUS: the shader whose bindings RebindBuffers prepares is a proven uniform
	// buffer fill (UniformFillKind::Buffer) of this many words with this value; 0 words: it is
	// not, or the census is off (RebindBuffers writes them only while it is on).
	static inline uint32_t diag_fill_words = 0;
	static inline uint32_t diag_fill_value = 0;
	// True unless every GPU write intersecting [vaddr, vaddr + size) is known to be older than
	// `tick`; a write at the same tick counts as newer. It does not consult the GPU-modified
	// ranges: a range that was downloaded or image-synchronized since was still written. Reads
	// only. GPU thread, like RecordGpuWrite.
	[[nodiscard]] bool MayHaveGpuWriteSince(uint64_t vaddr, uint64_t size, uint64_t tick,
	                                        GpuWriteSince* note = nullptr) const;
	void               RunGarbageCollector();

private:
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const { return !id || m_slot_buffers[id].is_deleted; }

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
		// For the KYTY_BUFFER_REGROW_LOG line: the padding the leap added below `begin` and above
		// `end` (0 without a leap), and whether it was the leap of a large buffer
		// (KYTY_BUFFER_REGROW bit 1) instead of the stream leap.
		uint64_t            leap_below  = 0;
		uint64_t            leap_above  = 0;
		bool                regrow_leap = false;
	};

	// KYTY_BUFFER_REGROW=<bits> (2026-12-23, opt-in; unset or 0 keeps every path as it was):
	//   bit 0 (value 1): a readback walks the cached buffers of its range and never creates one.
	//                    Not applied while KYTY_STAGE_LARGE_INVALIDATION_READBACKS=1 is set
	//                    (WalkReadbacks below);
	//   bit 1 (value 2): a buffer of at least `minimum` bytes takes `leap` bytes of padding in its
	//                    direction of growth the first time a request grows it. The direction is
	//                    known only when the buffer reaches past the request on the other side: a
	//                    request that holds the whole buffer grows it by the exact union, without
	//                    padding (the create line shows it as leap=none with largest >= minimum).
	// `leap` (KYTY_BUFFER_REGROW_LEAP_KIB, default 2 MiB, clamped to 2-64 MiB, a multiple of the
	// caching page) and `minimum` (KYTY_BUFFER_REGROW_MIN_MIB, default 64, at least 16) are read
	// only with bit 1 and stay 0 without it. `log_bytes`: the smallest created buffer that prints
	// a "buffer-regrow: create" line. KYTY_BUFFER_REGROW_LOG=<n >= 2>: n MiB. Without that value,
	// when a bit is set or KYTY_BUFFER_REGROW_LOG=1: 64 MiB, or `minimum` when that is smaller, so
	// that every buffer that can take the leap is logged. Else 0 (no line).
	struct RegrowConfig {
		uint32_t bits      = 0;
		uint64_t leap      = 0;
		uint64_t minimum   = 0;
		uint64_t log_bytes = 0;
	};
	[[nodiscard]] static RegrowConfig ParseRegrowConfig(const char* bits, const char* leap_kib,
	                                                    const char* min_mib,
	                                                    const char* log) noexcept;
	// KYTY_UPLOAD_CHUNK_MIB=<16..256> (2026-12-23, opt-in): the bytes per batch of a chunked BDA
	// upload (UploadCopies), before the clamp to a quarter of the staging ring. 0 (off) when unset,
	// 0 or not a number; other values are clamped to 16-256 MiB.
	[[nodiscard]] static uint64_t ParseUploadChunk(const char* text) noexcept;
	// KYTY_BUFFER_REGROW bit 0 as the readbacks apply it. The walk downloads part by part, so
	// KYTY_STAGE_LARGE_INVALIDATION_READBACKS would decide its 1 MiB threshold, its submit and its
	// wait per part where the hull decides them once per request (two buffers with 600 KiB of
	// GPU-dirty bytes each would be read in place instead of through one staged copy). Deciding
	// once over the parts needs one download reservation for several buffers, which the readback
	// path does not have: while the staging switch is on, readbacks keep the hull.
	[[nodiscard]] bool WalkReadbacks() const noexcept {
		return (m_regrow_bits & 1u) != 0 && m_stage_invalidations == StageInvalidations::Off;
	}
	// KYTY_BUFFER_REGROW bit 0: calls func(Buffer&, first address, bytes) for every part of
	// [vaddr, vaddr + size) that a cached buffer holds, in address order.
	template <typename Func>
	void ForEachReadbackPart(uint64_t vaddr, uint64_t size, Func&& func);

	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};

	// The stream copy of a CPU-written range, in a slot picked by its address.
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(Buffer& buffer);
	// A use by the draw, dispatch or command being prepared: its tick is known once RetagGpuWrites
	// runs after it is recorded (a flush during the preparation moves it to a later tick).
	void NoteUse(BufferId id, Buffer& buffer) {
		if (m_track_uses && buffer.use_tick != PENDING_USE) {
			buffer.use_tick = PENDING_USE;
			m_pending_uses.push_back(id);
		}
	}
	// A command recorded right now into the current command buffer uses the buffer.
	void NoteRecordedUse(Buffer& buffer);
	// A GPU write into [vaddr, vaddr + size) at the current tick (AbSwitch RANGE_WRITE_TICKS).
	void RecordGpuWrite(uint64_t vaddr, uint64_t size, const Buffer& dest, const BufferWriteOrigin* origin);
	// The tick a readback of `copies` must wait for: the newest write in flight that covers them.
	[[nodiscard]] uint64_t      ReadbackWriteTick(const Buffer& buffer, uint64_t buffer_address,
	                                              std::span<const vk::BufferCopy> copies);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer);
	// `bda_sync`: SynchronizeBda calls. Only then, with KYTY_UPLOAD_CHUNK_MIB set, a total above
	// the staging ring goes through the ring in batches with a submit between them instead of
	// through a temporary upload buffer.
	void UploadCopies(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                  uint64_t total_size, bool bda_sync = false);
	// One staging reservation, one barrier pair and one copy command per upload for `copies`
	// (source offsets relative to the reservation, `total_size` bytes in all). True when the
	// staging ring could not hold them and a temporary upload buffer was made.
	[[nodiscard]] bool UploadBatch(std::span<const BufferUpload> uploads,
	                               std::span<vk::BufferCopy> copies, uint64_t total_size);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                        bool invalidation = false);
	// Records, into the current command buffer, the copy of `copies` (destination offsets
	// absolute in the download buffer) out of `buffer` into `download`, between the barrier that
	// makes the buffer's writes visible to the copy and the one that hands `total_size` bytes at
	// the download's offset to the host.
	void RecordDownloadCopy(Buffer& buffer, const StreamBuffer::Download& download,
	                        std::span<const vk::BufferCopy> copies, uint64_t total_size);
	// KYTY_STAGE_LARGE_INVALIDATION_READBACKS: the switch stages now (1, or ab with its bit set).
	[[nodiscard]] bool StageInvalidationsNow() const noexcept;
	// The switch's own ring; made on first use when the constructor did not make it (tests).
	[[nodiscard]] StreamBuffer& InvalidationStage();
	// verify. Begin: reserves staging memory for `copies` (destination offsets packed from 0,
	// `total_size` bytes) and records their copy at the current tick. Finish: waits for that
	// tick and compares the staged bytes with `in_place`, the bytes the in-place read published
	// (packed as the copies' destination offsets); ends the process on a difference.
	struct StageCheck {
		StreamBuffer::Download download;
		uint64_t               tick = 0;
		std::vector<uint8_t>   in_place;
	};
	[[nodiscard]] StageCheck BeginStageCheck(Buffer& buffer, std::span<const vk::BufferCopy> copies,
	                                         uint64_t total_size);
	void FinishStageCheck(Buffer& buffer, uint64_t vaddr, uint64_t size, StageCheck& check,
	                      std::span<const vk::BufferCopy> copies, uint64_t total_size,
	                      uint64_t dirty_bytes, uint64_t write_tick);
	void               ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	RangeSet                                          m_gpu_modified_ranges;
	// One per TileManager::ColorClearSlots key slot.
	std::array<RangeSet, 8>                           m_checked_color_metadata;
	MemoryTracker                                     m_memory_tracker;
	std::mutex                                        m_bda_sync_mutex;
	// Guest buffers are mapped through the resizable BAR when the device-local heap is host-visible
	// (AbSwitch DIRECT_READBACK reads them in place).
	MemoryUsage                                       m_guest_usage = MemoryUsage::DeviceLocal;
	RangeSet                                          m_bda_sync;
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	std::array<StreamCopy, 1u << STREAM_COPY_BITS>    m_stream_copies {};
	uint64_t                                          m_draw_window = 0;
	TextureCache&                                     m_texture_cache;
	std::array<uint64_t, static_cast<size_t>(GatherNote::Count)> m_gather_notes {};
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
	// The latest GPU writes by guest range, oldest overwritten: a readback waits only for writes
	// that cover its bytes, not for the newest write anywhere in a merged buffer. Ticks never
	// decrease from oldest to newest: entries are recorded at the current tick, and RetagGpuWrites
	// raises every entry since the previous call to the same tick.
	struct GpuWrite {
		uint64_t begin  = 0;
		uint64_t end    = 0;
		uint64_t tick   = 0;
		uint64_t writer = 0; // diag_writer when recorded.
	};
	static constexpr size_t GPU_WRITE_RING   = 2048;
	uint64_t                m_gpu_write_total = 0; // RecordGpuWrite calls (KYTY_SHADOW_RATE=census)
	std::vector<GpuWrite>   m_gpu_writes     = std::vector<GpuWrite>(GPU_WRITE_RING);
	std::vector<BufferWriteOrigin> m_write_origins; // Same slots, allocated only for indirect copy notes.
	static constexpr size_t LABEL_NOTES = 4096;
	std::vector<LabelNote>  m_label_notes; // Allocated by the first NoteLabel.
	uint64_t                m_label_note_next = 0;
	std::array<uint64_t, 4> m_label_path_counts {};
	uint64_t m_write_trace_sequence = 0;
	// KYTY_COUNT_TRACE ring (allocated only when enabled); fault handlers on guest threads add
	// invalidations, so it has its own lock.
	std::mutex              m_trace_mutex;
	std::vector<TraceEvent> m_trace_events;
	// KYTY_FAULT_AHEAD_VERIFY (allocated only when set): pages against their last upload.
	struct FaultAheadVerify;
	std::unique_ptr<FaultAheadVerify> m_fa_verify;
	uint64_t                m_trace_next     = 0;
	// Sequence numbers of the last three flips, newest first.
	std::array<uint64_t, 3> m_trace_flips {};
	uint64_t                m_trace_flip_count = 0;
	// Per reported range ((vaddr, size) hashed): the sequence number its last report reached.
	std::unordered_map<uint64_t, uint64_t> m_trace_reported;
	size_t                  m_next_gpu_write = 0;
	// The newest tick of a write that left the ring.
	uint64_t m_evicted_write_tick = 0;
	// The first entry not re-tagged yet.
	size_t   m_first_unretagged = 0;
	uint64_t m_merge_count      = 0;
	// KYTY_UNMAP_TARGETED: buffers whose use_tick is PENDING_USE, retagged by RetagGpuWrites.
	std::vector<BufferId> m_pending_uses;
	// The tick of the newest recorded BDA program; m_bda_pending while one is being prepared.
	uint64_t m_bda_tick    = 0;
	bool     m_bda_pending = false;
	bool     m_track_uses  = false;
	// KYTY_STALE_REFRESH write history (EnableGpuWriteHistory); untouched while it is off. Per
	// 1 MiB block of guest memory: the newest content write intersecting the block; the hull
	// (inside the block) and the newest tick of the content writes it displaced without containing
	// them inside the block, forgotten again when a write contains that hull; and the newest
	// buffer-merge tick. The *_pending ticks still await RetagGpuWrites.
	struct BlockWrite {
		uint64_t    tick          = 0;
		uint64_t    begin         = 0;
		uint64_t    end           = 0; // 0: no content write yet.
		const char* site          = "";
		uint64_t    lost_begin    = 0;
		uint64_t    lost_end      = 0; // 0: nothing displaced.
		uint64_t    lost_tick     = 0;
		uint64_t    merge_tick    = 0;
		bool        pending       = false;
		bool        lost_pending  = false;
		bool        merge_pending = false;
		bool        has_merge     = false;
		bool        queued        = false; // In m_history_retag.
	};
	static constexpr uint32_t HISTORY_BLOCK_BITS = 20;
	void NoteWriteHistory(uint64_t vaddr, uint64_t size, const BufferWriteOrigin* origin);
	void RetagWriteHistory(uint64_t tick);
	bool m_write_history_on = false;
	// KYTY_REFRESH_CENSUS write notes (EnableWriteNotes): per ring slot the write's site and input.
	// Empty while the census is off. m_write_extras: the history or the notes are on (the one test
	// RecordGpuWrite makes for both).
	struct WriteNote {
		const char* site       = "";
		const char* packet     = "";
		uint64_t    input      = 0;
		uint32_t    fill_words = 0;
		uint32_t    fill_value = 0;
	};
	std::vector<WriteNote> m_write_notes;
	bool                   m_write_extras = false;
	// Writes were recorded before the history was enabled: every answer stays Unknown.
	bool m_history_incomplete = false;
	// A write left the ring before its re-tag; the ring is exact again above m_history_ring_floor.
	bool     m_history_ring_lost  = false;
	uint64_t m_history_ring_floor = 0;
	// Ring writes recorded since the last RetagGpuWrites, at most GPU_WRITE_RING.
	size_t m_history_unretagged = 0;
	// Per ring slot: the write's site, or null for a buffer merge.
	std::vector<const char*>                 m_history_sites;
	std::unordered_map<uint64_t, BlockWrite> m_history_blocks;
	std::vector<uint64_t>                    m_history_retag; // Blocks with a pending tick.
	// KYTY_BUFFER_REGROW (see RegrowConfig), set once by the constructor; tests set them through
	// BufferCacheTestAccess. All 0: off.
	uint32_t m_regrow_bits      = 0;
	uint64_t m_regrow_leap      = 0;
	uint64_t m_regrow_min       = 0;
	uint64_t m_regrow_log_bytes = 0;
	// A readback is looking up its buffer: the "buffer-regrow: create" line names it as the cause.
	bool m_readback_create = false;
	// KYTY_STAGE_LARGE_INVALIDATION_READBACKS and KYTY_STAGE_INVALIDATION_MIN_KIB as read once at
	// startup, copied by the constructor (tests set them through BufferCacheTestAccess): an
	// invalidation whose download holds at least the threshold of GPU-dirty bytes goes through a
	// staged copy instead of an in-place read (On, Ab with its bit), or is compared with one
	// (Verify).
	StageInvalidations            m_stage_invalidations      = StageInvalidations::Off;
	uint64_t                      m_stage_invalidation_bytes = 1024 * 1024;
	std::unique_ptr<StreamBuffer> m_invalidation_stage;
	StageInvalidationTotals       m_stage_totals;
	// Tests only: the staged copy reads its source one cache line off (the fault a wrong copy
	// list would make), so that verify can be shown to end the process.
	bool m_stage_fault = false;
	// KYTY_STAGE_INVALIDATION_RACE, and for tests the number of 64 KiB pieces a raced readback
	// reads in place whatever the copy's tick does (-1: until that tick has completed).
	bool    m_stage_race        = true;
	int64_t m_stage_race_pieces = -1;
	// verify: the last "stage-inval-verify:" line and the count it showed.
	std::chrono::steady_clock::time_point m_stage_line {};
	uint64_t                              m_stage_line_verified = 0;
	// KYTY_UPLOAD_CHUNK_MIB in bytes (0: off): the batch size of a chunked BDA upload, before the
	// clamp to a quarter of the staging ring.
	uint64_t m_upload_chunk_bytes = 0;
	// Observables for tests: the temporary upload buffers UploadCopies made, and the batches of
	// its chunked uploads.
	uint64_t m_temporary_uploads = 0;
	uint64_t m_chunked_batches   = 0;
	// KYTY_READ_WAIT_STATS (see ReadWaitSample). The reader as its own thread sees it, and one
	// download of a read with the fault record DownloadBufferMemory fills; both live on the
	// stack of a read and only while the switch is on.
	struct ReadWaitCaller;
	struct ReadWaitProbe;
	// Around one DownloadBufferMemory<false> of ReadMemory's command (GPU thread): the dry run
	// of the ticks before it, the measured wait and the record after it.
	void BeginReadWait(ReadWaitProbe& probe, ReadWaitCaller& caller, const Buffer& buffer,
	                   uint64_t vaddr, uint64_t size, uint64_t window_begin, uint64_t window_end);
	void EndReadWait(ReadWaitProbe& probe);
	// Prints the interval collected so far (the n longest waits per list) and starts a new one.
	static void FlushReadWaitStats(uint32_t top);
	// The n of KYTY_READ_WAIT_STATS, set once by the constructor (tests set it through
	// BufferCacheTestAccess). 0: off, and nothing below is touched.
	uint32_t m_read_wait_top = 0;
	// Observables for tests: the last recorded read, the reads by class, and the reads that found
	// their range published already.
	ReadWaitSample          m_read_wait_last;
	std::array<uint64_t, 4> m_read_wait_classes {};
	uint64_t                m_read_wait_misses = 0;
	// KYTY_GUEST_READ_EXACT. The serves of a readback window (by its first address) for the tick
	// it waits for; a new tick starts a new count. GPU thread only.
	struct ExactServes {
		uint64_t tick    = 0;
		uint32_t count   = 0;
		int64_t  last_ns = 0; // The last serve (KYTY_READ_WAIT_STATS 'window-end' lines).
	};
	// Ordered: a download forgets the served windows of its range.
	std::map<uint64_t, ExactServes> m_exact_serves;
	uint32_t                        m_exact_serve_limit = 512;
	// KYTY_GUEST_READ_EXACT_FLUSH (default 1): the first serve of a window whose tick is still
	// being recorded submits it, as the ordinary read does before it waits. Nobody waits for a
	// served window, so nothing else would submit its writes before the next flush; submitted,
	// they complete on their own and the next access after that publishes without a wait.
	bool m_exact_flush = true;
	// Scratch for ReadExact: the window's dirty ranges and their parts inside the read.
	std::vector<vk::BufferCopy> m_exact_window;
	std::vector<vk::BufferCopy> m_exact_parts;
	// Observables for tests and the verify mode's closing line: attempts by result (loads,
	// stores), the accesses the verify mode compared, and (tests only) a bit flipped in the
	// exact bytes it compares.
	std::array<std::atomic<uint64_t>, static_cast<size_t>(ExactRead::Count)> m_exact_results {};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(ExactRead::Count)> m_exact_store_results {};
	uint64_t m_exact_verified       = 0;
	uint64_t m_exact_verified_older = 0;
	uint64_t m_exact_store_verified = 0;
	bool     m_exact_verify_fault   = false;
	// What ReadExact and WriteExact find before they decide: the cached buffer and the window.
	struct ExactWindow {
		Buffer*  buffer = nullptr;
		uint64_t start  = 0;
		uint64_t end    = 0;
	};
	// Guard, NotTracked or WouldNotWait when that is the answer; ExactRead::Count when the
	// window's tick is in flight (m_exact_window and m_exact_parts then hold its dirty ranges
	// and their parts inside [vaddr, vaddr + size), `seen` the ticks).
	[[nodiscard]] ExactRead ClassifyExact(uint64_t vaddr, uint64_t size, ExactReadNote& seen,
	                                      ExactWindow& window);
	[[nodiscard]] bool      ExactPublicationPending(uint64_t start, uint64_t end);
	[[nodiscard]] ExactServes* ExactServesOf(uint64_t start, ExactReadNote& seen);
	void                    SubmitServedWindow(uint64_t window_tick);
	// A download publishes [vaddr, vaddr + size): its served windows start anew.
	void ForgetExactServes(uint64_t vaddr, uint64_t size);
	// perf.csv rb_*: one readback command's wait, by caller; see ReadMemory.
	void CountReadbackWait(int64_t waited_ns, bool is_write, bool own_read);
	// The GPU thread's waits inside synchronous downloads (flush, wait, priority operations),
	// accumulated while the debug counters are on; ReadMemory's command splits them by caller.
	int64_t m_readback_wait_ns = 0;
	// Set by the downloads of the current readback command: a window they published had served
	// exact accesses since its last publication (a "trap" window), how many, and how long ago.
	bool     m_readback_trap        = false;
	bool     m_readback_trap_limit  = false; // ... and one of them had reached its serve limit.
	uint32_t m_readback_trap_serves = 0;
	int64_t  m_readback_trap_gap_ns = 0;
	// BufferCache::UnmapMemory, while it runs: the unmapped range (end 0 outside), what the
	// unmap does to its memory, and what to do with its GPU-written bytes.
	uint64_t            m_unmap_begin   = 0;
	uint64_t            m_unmap_end     = 0;
	uint8_t             m_unmap_backing = 0;
	UnmapDiscard        m_unmap_discard = UnmapDiscard::Copy;
	UnmapDownloadTotals m_unmap_totals;
	// KYTY_UNMAP_DEFER (above). The offer of the running unmap command (GPU thread only), the
	// ranges of its windows that stay in their buffers, and the records.
	struct DeferredUnmap {
		uint64_t id    = 0;
		uint64_t begin = 0, end = 0; // The hull of the ranges.
		std::vector<std::pair<uint64_t, uint64_t>> ranges; // Guest address, size.
		uint64_t write_tick = 0; // The bytes are the GPU's once this tick has completed.
		uint64_t born       = 0; // m_gc_tick at the unmap.
		bool     verify     = false;
		bool     resolving  = false;
	};
	struct DeferCandidate {
		uint64_t vaddr = 0, size = 0, write_tick = 0;
	};
	const LibKernel::Memory::UnmapDeferOffer* m_unmap_offer = nullptr;
	std::vector<DeferCandidate>               m_defer_candidates;
	std::vector<DeferredUnmap>                m_deferred;
	uint64_t                                  m_deferred_generation = 0;
	bool m_defer_skip_use = false; // Tests: a use of the guest addresses resolves nothing.
	[[nodiscard]] bool DeferUnmapDownload(const Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                      std::span<const vk::BufferCopy> copies,
	                                      uint64_t                        write_tick);
	void               RegisterDeferred(const LibKernel::Memory::UnmapDeferOffer& offer);
	void               SyncDeferred();
	[[nodiscard]] bool DeferredOverlaps(uint64_t vaddr, uint64_t size);
	void ResolveDeferred(uint64_t id, LibKernel::Memory::UnmapDeferReason reason);
	void ResolveDeferredIn(uint64_t vaddr, uint64_t size,
	                       LibKernel::Memory::UnmapDeferReason reason);
	void ResolveDeferredAged();
	void DeferredJoin(const Buffer& old_buffer);

	// KYTY_BDA_PROTECT_BATCH (2026-12-24, package W3): SynchronizeBda in three stages with explicit
	// inputs, so that one protection pass per tracker region replaces one per queued piece.
	//   1 collect: the queue, the mapped ranges and the buffer map give the pieces to upload, in
	//     address order. Reads no tracker state.
	//   2 protect: per tracker region, the CPU-dirty pages of its pieces become clean and
	//     read-only in one hold of the region's lock and one page-manager pass
	//     (MemoryTracker::ForEachUploadRangeBatched); gives the copy list.
	//   3 copy: UploadCopies, unchanged.
	// Every protection precedes every read, as in the per-piece walk: a guest write after stage 2
	// faults and queues its page again, one before it is in the bytes stage 3 reads.
	// Values: unset or 0 off; 1 on; verify also replays the per-piece version on copies of the
	// tracker state and exits on a difference; ab on only while AbSwitch bit 39
	// (RECORD_BINDINGS_PAYLOAD, otherwise unread) is set.
	// KYTY_BDA_PROTECT_GAP=<pages>: how many pages that already are read-only a call may bridge
	// between two pieces (PageManager::WatchWritesBatched). No call bridges a writable or a
	// no-access page.
	// KYTY_FAULT_STATS=1 with the switch off: the per-range walk runs as always, and before it the
	// batched walk is counted on copies of the tracker state (dry run), so one run gives the calls
	// of both versions for the same queues.
	// KYTY_BDA_PROTECT_INJECT=widen|narrow (verify only; the verify mode's negative control): the
	// page manager is handed one page too many or too few, which verify must end the process on.
	enum : uint8_t { BDA_BATCH_OFF = 0, BDA_BATCH_ON = 1, BDA_BATCH_VERIFY = 2, BDA_BATCH_AB = 3 };
	static constexpr uint32_t BDA_BATCH_DEFAULT_GAP = 16;
	struct BdaBatchConfig {
		uint8_t  mode    = BDA_BATCH_OFF;
		uint32_t max_gap = BDA_BATCH_DEFAULT_GAP;
	};
	[[nodiscard]] static BdaBatchConfig ParseBdaBatchConfig(const char* mode,
	                                                        const char* gap) noexcept;
	[[nodiscard]] bool BdaBatchActive() const noexcept {
		return m_bda_batch_mode != BDA_BATCH_OFF &&
		       (m_bda_batch_mode != BDA_BATCH_AB ||
		        Common::AbSwitch::Enabled(Common::AbSwitch::RECORD_BINDINGS_PAYLOAD));
	}
	// The pieces both versions walk: func(buffer, first, last, begin of the mapped range).
	template <typename Func>
	void ForEachBdaSegment(const RangeSet& queued, const RangeSet& mapped, Func&& func);
	void CollectBdaParts(const RangeSet& queued, const RangeSet& mapped);
	void ProtectBdaParts(std::vector<BufferUpload>& uploads, std::vector<vk::BufferCopy>& copies,
	                     uint64_t& total_size, bool dry);
	// The "bda-protect-stats:" line; calls, pages and host are those the walk made.
	void ReportBdaProtectStats(bool dry, uint64_t calls, uint64_t pages, uint64_t host);
	uint8_t  m_bda_batch_mode   = BDA_BATCH_OFF;
	uint8_t  m_bda_batch_inject = 0; // WatchBatchOptions::inject.
	uint32_t m_bda_batch_gap    = BDA_BATCH_DEFAULT_GAP;
	bool     m_fault_stats      = false; // KYTY_FAULT_STATS=1.
	// What the last ProtectBdaParts counted, and its region passes.
	WatchBatchReport m_bda_report;
	uint32_t         m_bda_passes = 0;
	// Stage 1's output, kept for their capacity: the pieces, each cut at tracker region
	// boundaries, and the buffer of each.
	std::vector<UploadPart> m_bda_parts;
	std::vector<Buffer*>    m_bda_part_buffers;
	// Observables for tests: sums over the SynchronizeBda calls with queued ranges.
	struct BdaSyncTotals {
		uint64_t syncs         = 0;
		uint64_t batched       = 0; // ... through the batched path.
		uint64_t passes        = 0; // Region passes.
		uint64_t protect_calls = 0; // Page-manager protection calls inside the walk.
		uint64_t protect_pages = 0;
		uint64_t piece_calls   = 0; // The per-piece version's, replayed (verify or FAULT_STATS).
		uint64_t simulated     = 0; // The batched version's, counted by the dry run.
		uint64_t merged        = 0; // Calls the batched version saved or (dry run) would save.
		uint64_t verified      = 0; // Region passes compared.
		uint64_t copies        = 0;
		uint64_t bytes         = 0;
		uint64_t cmp_calls     = 0; // Calls of the compared passes: batched,
		uint64_t cmp_pieces    = 0; // ... and per-range.
	};
	BdaSyncTotals m_bda_totals;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
