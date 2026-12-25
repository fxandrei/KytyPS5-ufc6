#ifndef EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_
#define EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_

#include "common/abSwitch.h"
#include "common/abi.h"
#include "common/common.h"
#include "common/virtualMemory.h"

#include <atomic>
#include <vector>

namespace Libs::Graphics {
class RenderContext;
enum class PageFaultAccess;
} // namespace Libs::Graphics

namespace Libs::LibKernel::Memory {

void Initialize();
void Shutdown();

// Guest memory usage for the performance panel. Takes only bookkeeping locks, so it never
// waits on the GPU; call it only while the memory subsystem is initialized.
struct DebugStats {
	uint64_t direct_total        = 0;
	uint64_t direct_allocated    = 0; // sceKernelAllocateDirectMemory.
	uint64_t pooled_allocated    = 0; // Memory pool expansions.
	uint64_t automatic_allocated = 0; // Extended memory.
	uint64_t direct_mapped       = 0;
	uint64_t flexible_total      = 0;
	uint64_t flexible_used       = 0;
	uint64_t pool_committed      = 0;
	uint64_t cpu_page_entries       = 0; // 2 MiB page-table entries in use.
	uint64_t gpu_page_entries       = 0;
	uint64_t cpu_page_entries_total = 0;
	uint64_t gpu_page_entries_total = 0;
};
[[nodiscard]] DebugStats GetDebugStats();

struct Lifecycle {
	static constexpr const char* name       = "Memory";
	static constexpr auto        initialize = Libs::LibKernel::Memory::Initialize;
	static constexpr auto        shutdown   = Libs::LibKernel::Memory::Shutdown;
};

using callback_func_t = void (*)(uintptr_t addr, size_t size);

constexpr uint32_t KERNEL_MAXIMUM_NAME_LENGTH = 32;
constexpr uint64_t kExtendedMemoryBase       = 0x080000000000ull;
constexpr uint64_t kExtendedMemorySize       = 512ull * 1024 * 1024 * 1024;
constexpr int      AMM_ERROR_OUT_OF_PA_PAGES = static_cast<int>(0x8191200a);
constexpr int      AMM_ERROR_REGION_NOT_FULLY_MAPPED = static_cast<int>(0x81912011);

struct VirtualQueryInfo {
	uintptr_t start;
	uintptr_t end;
	uint64_t  offset;
	int32_t   protection;
	int32_t   memory_type;
	uint32_t  is_flexible  : 1;
	uint32_t  is_direct    : 1;
	uint32_t  is_stack     : 1;
	uint32_t  is_pooled    : 1;
	uint32_t  is_committed : 1;
	uint32_t  is_gpu_prt   : 1;
	uint32_t  amm_usage    : 1;
	uint32_t  reserved     : 1;
	char      name[KERNEL_MAXIMUM_NAME_LENGTH];
	uint8_t   gpu_mask_id;
	uint8_t   reserved2;
};

static_assert(sizeof(VirtualQueryInfo) == 72, "VirtualQueryInfo struct size is incorrect");

struct KernelBatchMapEntry {
	void*         start;
	uint64_t      offset;
	uint64_t      length;
	unsigned char protection;
	unsigned char type;
	int16_t       reserved;
	int32_t       operation;
};

static_assert(sizeof(KernelBatchMapEntry) == 32, "KernelBatchMapEntry struct size is incorrect");

struct KernelMemoryPoolBatchEntry {
	uint32_t op;
	uint32_t flags;
	union {
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
			uint8_t  type;
		} commit;
		struct {
			void*    addr;
			uint64_t len;
		} decommit;
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
		} protect;
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
			uint8_t  type;
		} type_protect;
		struct {
			void*    dst;
			void*    src;
			uint64_t len;
		} move;
		uintptr_t padding[3];
	};
};

static_assert(sizeof(KernelMemoryPoolBatchEntry) == 32,
              "KernelMemoryPoolBatchEntry struct size is incorrect");

struct KernelMemoryPoolBlockStats {
	int32_t available_flushed_blocks;
	int32_t available_cached_blocks;
	int32_t allocated_flushed_blocks;
	int32_t allocated_cached_blocks;
};

static_assert(sizeof(KernelMemoryPoolBlockStats) == 16,
              "KernelMemoryPoolBlockStats struct size is incorrect");

void                   RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func);
int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t size, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic = false);
bool IsAmmMemoryRange(uint64_t vaddr, size_t size);
int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot, bool require_prt = false);
int MapPrtMemory(uint64_t vaddr, size_t size);
int RemapIntoPrtMemory(uint64_t prt_vaddr, uint64_t old_vaddr, size_t size, int prot);
int UnmapAmmMemory(uint64_t vaddr, size_t size);
bool                   TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size);
// KYTY_FAULT_AHEAD_VERIFY: hook(context, vaddr, size, done) runs before (done = false) and after
// (done = true) every TryWriteBacking, the one way the emulator writes guest memory without a
// fault. Null removes it. Without a hook TryWriteBacking tests one pointer.
using BackingWriteHook = void (*)(void* context, uint64_t vaddr, uint64_t size, bool done);
void                   SetBackingWriteHook(BackingWriteHook hook, void* context) noexcept;
// KYTY_UNMAP_RANGED=verify (combat-60 package "unmap"): watch(vaddr, size) runs before every
// TryWriteBacking, next to the hook above (which KYTY_FAULT_AHEAD_VERIFY owns). Set once and
// never removed; without it TryWriteBacking tests one more pointer.
using BackingWriteWatch = void (*)(uint64_t vaddr, uint64_t size) noexcept;
void                   SetBackingWriteWatch(BackingWriteWatch watch) noexcept;
bool                   TryReadBacking(uint64_t vaddr, void* data, uint64_t size);
bool                   TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size);
// The GPU thread reads through the backing on GPU-dirty pages when no image write-back is pending.
// A buffer readback is needed only for GPU-written bytes in the requested range.
void                   ReadGuestMemory(uint64_t vaddr, void* data, uint64_t size);
bool                   TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size);
bool                   CopySparseMemory(uint64_t vaddr, void* data, uint64_t size);
// Stops at the first hole, or with span_holes at the end of the last committed range.
[[nodiscard]] uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size, bool span_holes = false);
void                   WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept;
void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
void                   InstallGpuResources(Graphics::RenderContext* renderer) noexcept;
// `fault_rip`: the faulting instruction when the host exception handler calls, else 0. It is only
// passed on to BufferCache::ReadMemory for KYTY_READ_WAIT_STATS; nothing else reads it.
[[nodiscard]] bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr,
                                  uint64_t fault_rip = 0) noexcept;
// On the guest GPU thread: copies bytes the GPU did not write from a page it did write, without
// downloading the GPU's bytes. False when not possible; then take the fault path.
[[nodiscard]] bool TryReadGpuCleanBytes(uint64_t vaddr, void* data, uint64_t size) noexcept;
// KYTY_GUEST_READ_EXACT (2026-12-24, default off): a read fault on a GPU-written page is answered
// for exactly the bytes its instruction loads (or compares: CMP, TEST) when that avoids a wait
// for another write of the page (Graphics::BufferCache::ReadExact), and a guest thread's write
// fault there is carried out for exactly the bytes its instruction stores when none of them is
// GPU-written (BufferCache::WriteExact); every other access takes the unchanged fault path.
//   unset, 0  off: the fault path runs the statements it ran before, plus one branch;
//   1         on;
//   verify    the exact bytes are computed, then the ordinary waiting read runs in the same
//             GPU-thread command and the bytes it publishes are compared; the first difference
//             ends the emulator with one 'guest-read-exact: verify difference' line. The
//             ordinary value is the one used. A store is carried out, then the ordinary
//             publication runs in the same command and must leave the window's GPU-written
//             ranges and the stored bytes as they were; the instruction then stores natively
//             under a single step and its bytes and next instruction are compared with the
//             decoded ones ('guest-read-exact: verify store difference');
//   ab        on only while AbSwitch bit 35 (DROP_SELECTED_STORES) is set. That bit's own
//             function only replaces a fatal exit of the shader recompiler, so it does nothing
//             in a run that completes without it; a 'buffer stores through GPU-built descriptors
//             dropped' warning in the console would say otherwise.
namespace GuestReadExact {
enum class Mode : uint8_t { Off, On, Verify, Ab };
[[nodiscard]] Mode ParseMode(const char* text) noexcept;
// Read once before main; tests store it.
extern std::atomic<Mode> g_mode;
[[nodiscard]] inline bool Active() noexcept {
	const auto mode = g_mode.load(std::memory_order_relaxed);
	if (mode == Mode::Off) [[likely]] {
		return false;
	}
	return mode != Mode::Ab ||
	       Common::AbSwitch::Enabled(Common::AbSwitch::DROP_SELECTED_STORES);
}
} // namespace GuestReadExact
// The renderer's ReadExact and NoteExactUndecodable (false and nothing without a renderer).
[[nodiscard]] bool ReadGpuExact(uint64_t vaddr, void* data, uint64_t size, uint64_t fault_rip,
                                uint8_t source) noexcept;
void               NoteGpuExactUndecodable(uint64_t fault_vaddr, uint64_t fault_rip,
                                           bool store = false) noexcept;
// The store of a write fault on a GPU-written page, for exactly the bytes its instruction
// writes (Graphics::BufferCache::WriteExact). True: the bytes are in guest memory and in the
// cached buffer, and the caller resumes behind the instruction. False: nothing changed, take
// the unchanged path; `verify_native` then says that the verify mode compared the publication
// and wants the natively executed store compared with `data` (VerifyGpuExactStore).
[[nodiscard]] bool WriteGpuExact(uint64_t vaddr, const void* data, uint64_t size,
                                 uint64_t fault_rip, bool* verify_native) noexcept;
// Whether a write fault at `vaddr` can be one on a GPU-written page at all: a look at the
// buffer tracker without its lock, so that the many write faults of pages the CPU alone
// writes cost one test. The GPU thread decides.
[[nodiscard]] bool IsGpuWrittenPageHint(uint64_t vaddr) noexcept;
// The verify mode's second half for a store, after the instruction ran natively: `matches`
// says whether guest memory holds the predicted bytes and execution stands behind the
// instruction. Counts, prints progress, and ends the emulator on the first difference.
void VerifyGpuExactStore(uint64_t vaddr, const uint8_t* predicted, const uint8_t* stored,
                         uint64_t size, uint64_t expected_rip, uint64_t rip, bool matches) noexcept;
// The stores VerifyGpuExactStore found equal so far (tests).
[[nodiscard]] uint64_t GpuExactNativeStoresCompared() noexcept;
// On the guest GPU thread: a recorded GPU write that may still be running covers `vaddr`
// (AbSwitch SRT_OPTIONAL_DIRTY_UNKNOWN; conservatively true when unsure).
[[nodiscard]] bool GpuWriteInFlightAt(uint64_t vaddr) noexcept;
// KYTY_SRT_WAIT_FIX (2026-12-24): on the guest GPU thread, the download of one DWORD alone. The
// GPU's own four bytes are read in place from the mapped guest buffer once every recorded GPU
// write over those four bytes has completed, and (GpuExactMode::Publish) written to the backing
// store, after which they are no longer GPU-written: the state the fault path leaves for them.
// Unlike the fault path it neither downloads the other GPU-written bytes of the DWORD's 4 KiB
// readback window nor waits for writes to them; those bytes stay GPU-written and their page
// stays watched. Never a predicted value: anything but the Served outcomes leaves `value` alone,
// and the caller takes the fault path.
enum class GpuExactRead : uint8_t {
	Served,         // Every recorded write over the DWORD was complete: read without a wait.
	ServedWaited,   // Waited for the DWORD's own newest write (submitted first if still open), then read.
	ServedBacking,  // None of the four bytes is GPU-written (only their page is) and nothing is
	                // about to be published over them: the backing store's bytes.
	ServedEarly,    // GpuExactMode::ProbeEarly only: a write over the DWORD was still running and
	                // was not waited for. The value may be stale; it is the negative control's.
	InFlight,       // GpuExactMode::Peek only: a recorded write over the DWORD is still running.
	NotGpuThread,   // Not the guest GPU thread, no renderer, or the DWORD is not mapped.
	Unsupported,    // AbSwitch DIRECT_READBACK or RANGE_WRITE_TICKS is off.
	PartlyDirty,    // Some of the four bytes are GPU-written and some are not: the download merges.
	NotTracked,     // No byte is GPU-written and the buffer cache does not hold the page either.
	NoBuffer,       // No live cached buffer holds the four bytes, or it is not host-mapped.
	PublishPending, // A publication to guest memory (an image write-back, an asynchronous
	                // download) is pending over the DWORD's page: the fault path waits for it.
	RingLost,       // A write that left the write ring may still be running.
	Count
};
[[nodiscard]] constexpr bool Served(GpuExactRead outcome) noexcept {
	return outcome == GpuExactRead::Served || outcome == GpuExactRead::ServedWaited ||
	       outcome == GpuExactRead::ServedBacking || outcome == GpuExactRead::ServedEarly;
}
enum class GpuExactMode : uint8_t {
	Publish,    // KYTY_SRT_WAIT_FIX=1: serve and publish the four bytes.
	Probe,      // verify: serve the same way and change no tracking state (the download follows).
	ProbeEarly, // verify-inject: as Probe, without the wait for a write still running over the DWORD.
	Peek,       // Tests: as Probe, but InFlight instead of the submit and the wait.
};
// Verify mode's context of one exact read.
struct GpuExactInfo {
	uint64_t writer      = 0; // Tag of the newest recorded write over the DWORD (BufferCache::diag_writer).
	uint64_t own_tick    = 0; // The write over the DWORD that was still running when the read came; 0: none.
	uint64_t window_tick = 0; // After the read: the tick a download of the DWORD's readback window
	                          // would still wait for (a write to other bytes); 0: none.
};
[[nodiscard]] GpuExactRead TryReadGpuExactDword(uint64_t vaddr, uint32_t& value, GpuExactMode mode,
                                                GpuExactInfo* info = nullptr) noexcept;
// Changes with every guest map, unmap or protection change (AbSwitch SRT_PREWALK_MEMO).
[[nodiscard]] uint64_t GuestMapEpoch() noexcept;
// KYTY_DIAG_IMAGE_LOSS=1: prints the recorded direct map/unmap/alias events (GPU thread).
void DrainDirectMapEvents() noexcept;
// KYTY_UNMAP_CALLERS=1 (diagnostic): prints who mapped and unmapped GPU ranges in the last 5 s
// as 'map-callers:' lines (GPU thread).
void DrainGpuRangeCallers() noexcept;
// KYTY_UNMAP_DEAD_CENSUS=1 (combat-60 package "unmap", build 3 step A; diagnostic, changes no
// behaviour): what becomes of the direct memory behind every unmap whose buffer download held
// GPU-written bytes. dead: released before any new mapping of it, and no other mapping of the
// same pages was alive at the unmap (nobody could read the copied bytes). live: mapped again
// before a release. alias: another mapping of the same pages was alive at the unmap. mixed:
// part released, part mapped again. other: not direct memory. open: neither so far.
// DrainUnmapDeadCensus prints 'unmap-dead:' lines on the GPU thread: one per 5 s window with
// events, the totals, and the first examples of each class; `force` prints at once.
struct UnmapDeadCensusTotals {
	uint64_t commands = 0, bytes = 0; // Unmap commands with GPU-written bytes, and those bytes.
	uint64_t dead = 0, dead_bytes = 0;
	uint64_t live = 0, live_bytes = 0;
	uint64_t alias = 0, alias_bytes = 0;
	uint64_t mixed = 0, mixed_bytes = 0;
	uint64_t other = 0, other_bytes = 0;
	uint64_t open = 0, open_bytes = 0;     // Not resolved yet.
	uint64_t reused = 0, reused_bytes = 0; // Released ranges of dead records mapped again later.
	uint64_t anomalies = 0;                // A new record over a range that was still open.
};
void                                DrainUnmapDeadCensus(bool force = false) noexcept;
[[nodiscard]] UnmapDeadCensusTotals GetUnmapDeadCensusTotals() noexcept;
// Tests: the census is otherwise switched by the environment, once.
void SetUnmapDeadCensusForTest(bool on) noexcept;
// KYTY_UNMAP_DEFER=0|1|verify|ab (combat-60 package "unmap", build 3 step B1), read once; off when
// unset, 0 or anything else. UFC 6 decommits GPU-written buffers by a reservation over the range
// followed, about 0.1 ms later, by sceKernelReleaseDirectMemory of the direct memory behind it
// (census of 2026-12-24: 409 of 409 unmap readbacks, 1.5 GiB in a match): the bytes the unmap
// copies out of the GPU's buffers can be read by nobody.
//   1       An unmap command that holds GPU-written buffer bytes of direct memory, backing kept,
//           with no other mapping of the same pages alive, copies nothing and waits for nothing:
//           the bytes stay in the buffer cache's buffer under a record, and the physical ranges
//           behind them are pending here. PhysicalMemory::Release drops what it releases. Before
//           a mapping of any part of a pending range becomes reachable (MapDirectMemory, ahead of
//           the backing view), the GPU thread publishes the record's bytes by physical offset, in
//           one synchronous command. The buffer cache publishes on its own before anything could
//           change the bytes in the buffer (a new mapping of the guest addresses, a bind, fill or
//           copy over them) and when a record is two frames old.
//   verify  The unmap publishes as today, and the record is kept as =1 would keep it. At its
//           resolution (the release, a mapping, the buffer cache's own reasons) the buffer's bytes
//           are read a second time and compared with the backing at the record's physical offset:
//           equal means the deferred publication would have written exactly today's bytes at the
//           right place and that nothing changed buffer or backing in between. The pages of the
//           backing alias behind pending ranges are no-access meanwhile, so an emulator access
//           to them by offset or through a stale address faults. Each failure ends the process
//           with an "unmap-defer-verify: UNSAFE" line. Options after a comma:
//             fill       what =1 would drop is overwritten in the backing with the dword
//                        0xDEFE22ED after the drop, so that a title that reads released and
//                        allocated-again memory before writing it shows it.
//             noprotect  leaves the alias pages accessible.
//   ab      =1 while AbSwitch bit 51 is set (BARRIER_LITE, the carrier of KYTY_UNMAP_RANGED,
//           KYTY_UNMAP_DISCARD and KYTY_STAGE_LARGE_INVALIDATION_READBACKS: one `ab` among the
//           four per run). The bit is read at the unmap; a record made with it set is resolved
//           as =1 resolves it whatever the bit is then.
// What the backing holds when a released range is allocated and mapped again: without the switch
// and with verify the GPU's last bytes; with =1 the bytes from before the GPU's writes; with
// verify,fill the pattern.
enum class UnmapDeferMode : uint8_t { Off, On, Verify, Ab };
[[nodiscard]] UnmapDeferMode GetUnmapDeferMode() noexcept;
// Why the buffer cache resolved a record. Release: verify's comparison ahead of a release.
enum class UnmapDeferReason : uint8_t { Map, Remap, Bind, Age, Release, Count };
// What the kernel layer hands to an unmap command (RenderContext::UnmapMemory): the direct memory
// behind the unmapped range, in guest address order. Valid during the command only.
struct UnmapDeferOffer {
	struct Piece {
		uint64_t vaddr = 0, phys = 0, size = 0;
	};
	uint64_t           id = 0;
	uint64_t           vaddr = 0, size = 0; // The unmapped range.
	bool               verify = false;      // The command publishes as without the switch.
	std::vector<Piece> pieces;
};
// The GPU thread, inside the unmap command. Covers: every byte of the guest range has direct
// memory behind it in the offer. Register: the range's GPU-written bytes stay in the buffer; its
// physical ranges are pending from here on (the record is made by the first call).
[[nodiscard]] bool UnmapDeferCovers(const UnmapDeferOffer& offer, uint64_t vaddr,
                                    uint64_t size) noexcept;
void UnmapDeferRegister(const UnmapDeferOffer& offer, uint64_t vaddr, uint64_t size) noexcept;
// The GPU thread, later. Generation changes whenever a record is resolved here (the buffer cache
// then forgets its records that are not pending any more). Open: the record is about to be read
// (verify: its alias pages become accessible). Publish: writes the bytes of the guest range that
// are still pending into the backing by physical offset, and returns how many. Compare (verify):
// ends the process when they differ from the backing. Finish: the record is resolved, nothing of
// it is pending any more (Release: only marks it compared, the release itself drops it); `read`:
// the buffer cache had the record and read its bytes. Abandon: the buffer cache is destroyed.
[[nodiscard]] uint64_t UnmapDeferGeneration() noexcept;
[[nodiscard]] bool     UnmapDeferIsPending(uint64_t id) noexcept;
void                   UnmapDeferOpen(uint64_t id) noexcept;
uint64_t UnmapDeferPublish(uint64_t id, uint64_t vaddr, const uint8_t* bytes,
                           uint64_t size) noexcept;
uint64_t UnmapDeferCompare(uint64_t id, uint64_t vaddr, const uint8_t* bytes, uint64_t size,
                           UnmapDeferReason reason) noexcept;
void     UnmapDeferFinish(uint64_t id, UnmapDeferReason reason, bool read) noexcept;
void     UnmapDeferAbandon(uint64_t id) noexcept;
struct UnmapDeferTotals {
	uint64_t offers = 0;      // Unmap commands that were offered a deferral.
	uint64_t aliased = 0;     // Not offered: another mapping of the pages was alive.
	uint64_t not_direct = 0;  // Not offered: not (only) plain direct allocations behind it.
	uint64_t records = 0, bytes = 0; // Deferred (verify: would be) commands, GPU-written bytes.
	uint64_t dropped = 0, dropped_bytes = 0; // Records ended by a release; bytes released.
	uint64_t partial = 0;                    // Releases that left part of a record pending.
	uint64_t unverified = 0; // verify: records dropped without a comparison ahead of the release.
	uint64_t abandoned = 0;  // Records forgotten with their buffer cache.
	// Records the buffer cache resolved, by UnmapDeferReason, and the bytes it wrote (verify:
	// compared) for them.
	uint64_t resolved[static_cast<size_t>(UnmapDeferReason::Count)] {};
	uint64_t published_bytes = 0;
	uint64_t verified = 0, verified_bytes = 0; // verify: records and bytes compared.
	uint64_t fills = 0, fill_bytes = 0;        // verify,fill.
	uint64_t pending = 0, pending_bytes = 0;   // Now.
	uint64_t peak_pending_bytes = 0;
	uint64_t protect_calls = 0;                // verify: protection changes of the alias.
};
[[nodiscard]] UnmapDeferTotals GetUnmapDeferTotals() noexcept;
// Prints 'unmap-defer:' lines on the GPU thread: one per 5 s window with events; `force` at once.
void DrainUnmapDefer(bool force = false) noexcept;
// Tests. The mode is otherwise read from the environment, once. Faults are what a wrong
// implementation would do, to show that verify ends the process: a record's physical offset one
// page off, the alias test left out, the publication ahead of a mapping left out.
enum : uint32_t {
	UnmapDeferFaultOffset = 1,
	UnmapDeferFaultAlias  = 2,
	UnmapDeferFaultMap    = 4,
};
void SetUnmapDeferForTest(UnmapDeferMode mode, bool fill, bool protect, uint32_t faults) noexcept;
// Tests: nothing pending, and the mode is read from the environment again at its next use.
void UnmapDeferFromEnvironmentForTest() noexcept;
// Tests: one byte of the backing alias by physical offset (the access verify's protection is for).
[[nodiscard]] uint8_t TestReadBackingByOffset(uint64_t offset) noexcept;
void               TraceGpuDirtyRead(const char* what, uint64_t vaddr) noexcept;
// KYTY_SRT_DIRTY_STATS=1 (diagnostic, 2026-11-19): the SRT walker's GPU-dirty reads by the newest
// GPU write that covers them (writer shader, bound size, in flight or done) as 'srt-dirty:' lines,
// and shader-written bindings by writer as 'write-stats:' lines, every 5 s.
struct SrtDirtyCover {
	uint64_t size      = 0;
	uint64_t offset    = 0;
	uint64_t writer    = 0;
	bool     found     = false;
	bool     in_flight = false;
};
struct SrtDirtyRead {
	uint64_t address      = 0;
	uint64_t reader       = 0; // The walker's shader hash.
	uint32_t before       = 0; // Backing value before the download.
	uint32_t after        = 0;
	bool     known_before = false;
	int64_t  wait_ns      = 0;
};
[[nodiscard]] bool          SrtDirtyStatsEnabled() noexcept;
[[nodiscard]] SrtDirtyCover SrtDirtyCoverAt(uint64_t vaddr) noexcept;
void                        NoteSrtDirtyRead(const SrtDirtyCover& cover, const SrtDirtyRead& read) noexcept;

int KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                                               const char* name);
int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags);
int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name);
int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len);
int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len);
size_t KYTY_SYSV_ABI KernelGetDirectMemorySize();
int KYTY_SYSV_ABI    KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                     size_t alignment, int64_t* phys_addr_out,
                                                     size_t* size_out);
int KYTY_SYSV_ABI    KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                             int* gpu_available);
int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len);
int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len);
int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment);
int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment);
int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name);
int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len);
int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len);
int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled();
int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot);
int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size);
int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size);
int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end);
int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment);
int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size);
int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size);
int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot);
int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot);
int KYTY_SYSV_ABI KernelWriteRemapIntoPrtCommand(uint32_t* record, uint64_t prt_vaddr,
                                                 uint64_t old_vaddr, uint64_t size, int prot,
                                                 int prot_mask, uint64_t* record_size);
int KYTY_SYSV_ABI KernelWriteUnmapToPrtCommand(uint32_t* record, uint64_t vaddr, uint64_t size,
                                               uint64_t* record_size);
int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out);
int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out);
int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size);

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size,
                               Common::VirtualMemory::Mode mode, const char* name);
// Loaded modules' segments use flexible memory without taking its backing.
void ChargeFlexibleMemory(uint64_t size);
void ReleaseFlexibleMemory(uint64_t size);
void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode);
uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size,
                               Common::VirtualMemory::Mode mode, const char* name,
                               bool fixed = false);
uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size,
                                  Common::VirtualMemory::Mode mode, const char* name);
bool     ProtectGuestMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode,
                            Common::VirtualMemory::Mode* old_mode = nullptr);
// Transient PageManager watch state; does not change the guest mapping's semantic protection.
bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode);
// The host protection calls ProtectGuestHostMemory makes for the range: one per mapping it crosses.
[[nodiscard]] uint32_t CountGuestHostMappings(uint64_t vaddr, uint64_t size);
bool FreeGuestMemory(uint64_t vaddr, uint64_t size);

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void     TestSetGpuRangeCallback(void (*callback)(bool mapped, uint64_t addr, size_t size));
void     TestBeforeNextBackingMap(callback_func_t callback);
void     TestSetBackingReadCallback(callback_func_t callback);
bool     TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size);
bool     TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size);
bool     TestGuestBackingOutsideAddressSpace();
uint64_t TestGuestBackingSize();
uint64_t TestFlexibleBackingHighWater();
uint64_t TestGuestFreeRangeVisits();
uint64_t TestDirectMappingCount();
uint64_t TestFlexibleMappingCount();
uint64_t TestBackingBytesZeroed();
bool     TestGuestFreeRangeBounds();
#endif

} // namespace Libs::LibKernel::Memory

#endif /* EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_ */
