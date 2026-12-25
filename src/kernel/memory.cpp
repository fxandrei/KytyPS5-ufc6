#include "kernel/memory.h"

#include "common/abSwitch.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/flipStats.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/protectTally.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <magic_enum.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
#ifndef MEM_COALESCE_PLACEHOLDERS
#define MEM_COALESCE_PLACEHOLDERS 0x00000001
#endif
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::LibKernel::Memory {

namespace VirtualMemory = Common::VirtualMemory;

LIB_NAME("libkernel", "libkernel");

constexpr int PROT_CPU_READ  = 0x01;
constexpr int PROT_CPU_WRITE = 0x02;
constexpr int PROT_CPU_EXEC  = 0x04;
constexpr int PROT_GPU_READ  = 0x10;
constexpr int PROT_GPU_WRITE = 0x20;

constexpr uint64_t PAGE_TABLE_GRANULARITY       = 2ull * 1024ull * 1024ull;
constexpr uint64_t DEFAULT_FLEXIBLE_MEMORY_SIZE = 448ull * 1024ull * 1024ull;
// A game gets 12.5 GiB. A fixed 64 MiB cache and mapping table memory past the 64 MiB included
// for each of the CPU, GPU and AMM tables come off the top; flexible and direct memory share what
// is left. One 4 KiB table maps 2 MiB.
constexpr uint64_t GUEST_MEMORY_BUDGET   = 12800ull * 1024ull * 1024ull;
constexpr uint64_t RESERVED_CACHE_SIZE   = 64ull * 1024ull * 1024ull;
constexpr uint64_t INCLUDED_TABLE_MEMORY = 64ull * 1024ull * 1024ull;
constexpr uint64_t MAPPING_TABLE_SIZE    = 4ull * 1024ull;

static uint64_t                 g_guest_memory_size    = GUEST_MEMORY_BUDGET - RESERVED_CACHE_SIZE;
static uint64_t                 g_flexible_memory_size = DEFAULT_FLEXIBLE_MEMORY_SIZE;
static uint64_t                 g_cpu_table_memory     = INCLUDED_TABLE_MEMORY;
static uint64_t                 g_gpu_table_memory     = INCLUDED_TABLE_MEMORY;
static Graphics::RenderContext* g_gpu_resources        = nullptr;
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static void (*g_test_gpu_range)(bool, uint64_t, size_t) = nullptr;
#endif

static Graphics::RenderContext& GetGpuResources() {
	EXIT_IF(g_gpu_resources == nullptr);
	return *g_gpu_resources;
}

static bool IsGpuAddressRange(uint64_t vaddr, uint64_t size) {
	return Graphics::GuestRange {vaddr, size}.Valid();
}

// Bumped by every guest map, unmap and protection change (AbSwitch SRT_PREWALK_MEMO revalidates
// remembered guest addresses only while it is unchanged).
static std::atomic<uint64_t> g_guest_map_epoch {1};

uint64_t GuestMapEpoch() noexcept {
	return g_guest_map_epoch.load(std::memory_order_acquire);
}

// KYTY_DIAG_IMAGE_LOSS=1 (2026-11-20 tile-corruption investigation): direct map (1), unmap (2) and
// physical alias (3: the same direct memory at a second guest address) events. Guest threads only
// store them - formatting text there overran a guest stack - and the GPU thread prints them
// (DrainDirectMapEvents, from RenderContext::RunGarbageCollector).
namespace {
struct DirectMapEvent {
	double   time;
	uint64_t vaddr, phys, size, other;
	uint32_t kind;
};
constexpr uint32_t                 DirectMapEventSlots = 8192;
DirectMapEvent                     g_direct_map_events[DirectMapEventSlots];
std::atomic<uint32_t>              g_direct_map_written {0};
std::atomic<uint32_t>              g_direct_map_published {0};
uint32_t                           g_direct_map_printed = 0;
} // namespace

static bool DirectMapDiagEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DIAG_IMAGE_LOSS");
		return value != nullptr && *value == '1';
	}();
	return enabled;
}

static void NoteDirectMapEvent(uint32_t kind, uint64_t vaddr, uint64_t phys, uint64_t size,
                               uint64_t other = 0) noexcept {
	if (!DirectMapDiagEnabled()) return;
	// Map and Unmap run under g_memory_state_mutex: one writer at a time.
	const auto index = g_direct_map_written.load(std::memory_order_relaxed);
	if (index >= DirectMapEventSlots) return;
	g_direct_map_events[index] = {
	    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(),
	    vaddr, phys, size, other, kind};
	g_direct_map_written.store(index + 1, std::memory_order_relaxed);
	g_direct_map_published.store(index + 1, std::memory_order_release);
}

void DrainDirectMapEvents() noexcept {
	if (!DirectMapDiagEnabled()) return;
	const auto published = g_direct_map_published.load(std::memory_order_acquire);
	for (; g_direct_map_printed < published; g_direct_map_printed++) {
		const auto& event = g_direct_map_events[g_direct_map_printed];
		static constexpr const char* Kinds[] = {"?", "map", "unmap", "alias", "mprotect"};
		std::printf("dmem-%s t=%.3f va=0x%016" PRIx64 " phys=0x%016" PRIx64 " len=0x%" PRIx64
		            " other_va=0x%016" PRIx64 "\n",
		            Kinds[event.kind <= 4 ? event.kind : 0], event.time, event.vaddr, event.phys,
		            event.size, event.other);
	}
	std::fflush(stdout);
}

// KYTY_UNMAP_CALLERS=1 (combat-60 package "unmap", diagnostic): who maps and unmaps GPU ranges.
// Guest threads only count (no text is formatted on a guest stack): rows keyed by operation,
// range type, size, the outermost emulator frame (the kernel entry point; `via` is the frame it
// called) and the first return address outside the emulator image (the guest caller). The GPU
// thread prints the busiest rows of each 5 s (DrainGpuRangeCallers, from
// RenderContext::RunGarbageCollector). The frames are image-relative: resolve them with the
// build's symbols (pkg-unmap/analysis/callers.py).
namespace {
struct GpuRangeCallerRow {
	uint64_t entry = 0, via = 0, caller = 0, size = 0, last_vaddr = 0, count = 0;
	uint8_t  op      = 0;  // 1 map, 2 unmap.
	int8_t   type    = -1; // VirtualRangeType of the run's first fragment; -1: not given.
	uint8_t  backing = 0;  // RenderContext::UNMAP_BACKING_*.
};
constexpr uint32_t GpuRangeCallerRows = 512;
struct GpuRangeCallers {
	std::mutex        mutex;
	GpuRangeCallerRow rows[GpuRangeCallerRows];
	uint64_t          maps = 0, unmaps = 0, unmap_bytes = 0, remap_same = 0, dropped = 0;
	// The last unmapped ranges: a map of exactly one of them counts as a remap.
	struct {
		uint64_t vaddr, size;
	} recent[16] {};
	uint32_t                              recent_next = 0;
	std::chrono::steady_clock::time_point printed     = std::chrono::steady_clock::now();
};
GpuRangeCallers& GetGpuRangeCallers() {
	static GpuRangeCallers callers;
	return callers;
}
} // namespace

static bool GpuRangeCallersEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_UNMAP_CALLERS");
		return value != nullptr && *value == '1';
	}();
	return enabled;
}

// The emulator frames of the calling thread's kernel call, image-relative: `entry` is the outermost
// emulator frame (the kernel entry point), `via` the frame it called; `caller` is the first return
// address outside the emulator image (the guest caller). Formats no text (guest stacks).
struct KernelCallFrames {
	uint64_t entry = 0, via = 0, caller = 0;
};

[[gnu::noinline]] static KernelCallFrames CaptureKernelCallFrames() noexcept {
	uint64_t entry = 0, via = 0, caller = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Unwinds by the image's unwind data (the stack may be a guest stack, which the system's
	// backtrace refuses) and stops at the first frame outside the emulator image.
	static const auto image = []() -> std::pair<uint64_t, uint64_t> {
		const auto  base = reinterpret_cast<uint64_t>(GetModuleHandleW(nullptr));
		const auto* dos  = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
		const auto* nt   = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
		return {base, base + nt->OptionalHeader.SizeOfImage};
	}();
	CONTEXT context;
	RtlCaptureContext(&context);
	for (int depth = 0; depth < 48; depth++) {
		const auto pc = context.Rip;
		if (pc < image.first || pc >= image.second) {
			caller = pc;
			break;
		}
		via   = entry;
		entry = pc - image.first;
		DWORD64 image_base = 0;
		auto*   function   = RtlLookupFunctionEntry(pc, &image_base, nullptr);
		if (function == nullptr) {
			break; // No unwind data inside the image: the frames so far are all there is.
		}
		void*   handler_data = nullptr;
		DWORD64 establisher  = 0;
		RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, pc, function, &context, &handler_data,
		                 &establisher, nullptr);
		if (context.Rip == 0) {
			break;
		}
	}
#endif
	return {entry, via, caller};
}

[[gnu::noinline]] static void NoteGpuRangeCaller(uint8_t op, uint64_t vaddr, uint64_t size,
                                                 uint8_t backing, int type) noexcept {
	const auto [entry, via, caller] = CaptureKernelCallFrames();
	auto&           callers = GetGpuRangeCallers();
	std::lock_guard lock(callers.mutex);
	if (op == 2) {
		callers.unmaps++;
		callers.unmap_bytes += size;
		callers.recent[callers.recent_next++ % std::size(callers.recent)] = {vaddr, size};
	} else {
		callers.maps++;
		for (auto& recent: callers.recent) {
			if (recent.size == size && recent.vaddr == vaddr && size != 0) {
				callers.remap_same++;
				recent = {};
				break;
			}
		}
	}
	uint64_t hash = (entry * 0x9e3779b97f4a7c15ull) ^ (caller * 0xc2b2ae3d27d4eb4full) ^
	                (size * 0x165667b19e3779f9ull) ^ (uint64_t {op} << 8) ^
	                static_cast<uint8_t>(type) ^ (uint64_t {backing} << 16);
	hash ^= hash >> 29;
	for (uint32_t probe = 0; probe < 24; probe++) {
		auto& row = callers.rows[(hash + probe) % GpuRangeCallerRows];
		if (row.count != 0 && (row.entry != entry || row.caller != caller || row.size != size ||
		                       row.op != op || row.type != type || row.backing != backing)) {
			continue;
		}
		if (row.count == 0) {
			row = {entry, via, caller, size, vaddr, 0, op, static_cast<int8_t>(type), backing};
		}
		row.count++;
		row.last_vaddr = vaddr;
		return;
	}
	callers.dropped++;
}

void DrainGpuRangeCallers() noexcept {
	if (!GpuRangeCallersEnabled()) return;
	auto&      callers = GetGpuRangeCallers();
	const auto now     = std::chrono::steady_clock::now();
	// Only the GPU thread drains: the copy needs no lock of its own.
	static GpuRangeCallerRow rows[GpuRangeCallerRows];
	uint64_t                 maps = 0, unmaps = 0, unmap_bytes = 0, remap_same = 0, dropped = 0;
	{
		std::lock_guard lock(callers.mutex);
		if (now - callers.printed < std::chrono::seconds(5) ||
		    (callers.maps == 0 && callers.unmaps == 0)) {
			return;
		}
		callers.printed = now;
		std::copy(std::begin(callers.rows), std::end(callers.rows), std::begin(rows));
		std::fill(std::begin(callers.rows), std::end(callers.rows), GpuRangeCallerRow {});
		maps        = std::exchange(callers.maps, 0);
		unmaps      = std::exchange(callers.unmaps, 0);
		unmap_bytes = std::exchange(callers.unmap_bytes, 0);
		remap_same  = std::exchange(callers.remap_same, 0);
		dropped     = std::exchange(callers.dropped, 0);
	}
	std::sort(std::begin(rows), std::end(rows),
	          [](const auto& a, const auto& b) { return a.count > b.count; });
	std::printf("map-callers: window unmaps=%" PRIu64 " (%.1f MiB) maps=%" PRIu64
	            " remapped_same_range=%" PRIu64 " uncounted=%" PRIu64 "\n",
	            unmaps, static_cast<double>(unmap_bytes) / (1024.0 * 1024.0), maps, remap_same,
	            dropped);
	static constexpr const char* Types[] = {"reserved", "prt",   "pool-reserved", "direct", "flexible",
	                                        "pooled",   "stack", "code",          "runtime"};
	for (uint32_t i = 0; i < 16 && rows[i].count != 0; i++) {
		const auto& row = rows[i];
		std::printf("map-callers:   %s n=%" PRIu64 " size=0x%" PRIx64 " type=%s backing=%u entry=+0x%"
		            PRIx64 " via=+0x%" PRIx64 " caller=0x%016" PRIx64 " last_va=0x%016" PRIx64 "\n",
		            row.op == 2 ? "unmap" : "map", row.count, row.size,
		            row.type >= 0 && row.type < static_cast<int>(std::size(Types)) ? Types[row.type]
		                                                                          : "-",
		            row.backing, row.entry, row.via, row.caller, row.last_vaddr);
	}
	std::fflush(stdout);
}

// KYTY_UNMAP_DEAD_CENSUS=1 (combat-60 package "unmap", build 3 step A; diagnostic, changes no
// behaviour; memory.h has the classes). An unmap command whose buffer download held GPU-written
// bytes opens a record over the direct memory behind its range (DeadCensusUnmap, further down);
// PhysicalMemory::Release and Map resolve it. Guest threads only keep the books, under the memory
// operation lock; the GPU thread prints (DrainUnmapDeadCensus).
namespace {
enum DeadCensusClass : uint8_t {
	CensusDead,
	CensusLive,
	CensusAlias,
	CensusMixed,
	CensusOther,
	CensusOpen, // Examples only.
	CensusClasses
};
constexpr uint32_t DeadCensusExamples    = 8;     // Printed per class.
constexpr size_t   DeadCensusReleasedMax = 16384; // Released ranges followed until mapped again.

struct DeadCensusRecord {
	uint64_t         id = 0, vaddr = 0, size = 0, phys = 0, dirty = 0;
	uint64_t         open = 0, dead = 0, live = 0; // Its direct memory, by what became of it.
	uint32_t         pieces     = 0;
	int8_t           type       = -1;
	uint8_t          backing    = 0;
	bool             noted_open = false;
	int64_t          unmap_ns   = 0;
	double           unmap_time = 0;
	KernelCallFrames frames;
};
struct DeadCensusExample {
	DeadCensusRecord record;
	uint8_t          cls = 0;
	// The release or the new mapping that resolved the record, or the other mapping of an alias.
	uint64_t         event_vaddr = 0, event_phys = 0, event_size = 0;
	int64_t          after_ns = 0;
	KernelCallFrames event;
};
struct DeadCensusSums {
	uint64_t commands = 0, bytes = 0;
	uint64_t classes[CensusOpen] {}, class_bytes[CensusOpen] {};
	uint64_t dead_big = 0, dead_big_bytes = 0; // dead, with 1 MiB or more of GPU-written bytes.
	// dead: from the unmap to the release that completed it: < 100 us, < 1 ms, < 10 ms, < 100 ms, more.
	uint64_t release_delay[5] {};
	uint64_t partial_releases = 0; // Releases that left part of a record's memory open.
	// Released memory of dead records mapped again, and the time from the release to that
	// mapping: < 1 ms, < 10 ms, < 100 ms, < 1 s, more.
	uint64_t reused = 0, reused_bytes = 0;
	uint64_t reuse_delay[5] {};
};
// The same, by who unmapped: the kernel entry point and the guest caller.
struct DeadCensusCallerRow {
	uint64_t commands = 0, bytes = 0;
	uint64_t classes[CensusOpen] {}, class_bytes[CensusOpen] {};
};
constexpr size_t DeadCensusCallerRows = 64; // Further callers share the row (0, 0).
struct DeadCensusState {
	std::mutex mutex;
	// The direct memory of the open records: begin -> (end, record). No two pieces overlap.
	std::map<uint64_t, std::pair<uint64_t, uint64_t>> pending;
	std::map<uint64_t, DeadCensusRecord>              open;
	// Released memory of dead records until it is mapped again: begin -> (end, release time).
	std::map<uint64_t, std::pair<uint64_t, int64_t>> released;
	uint64_t                                         next_id = 1, anomalies = 0, untracked = 0;
	DeadCensusSums                                   window, total;
	std::vector<DeadCensusExample>                   examples; // Not printed yet.
	std::map<std::pair<uint64_t, uint64_t>, DeadCensusCallerRow> callers; // (entry, guest caller)
	uint32_t                                         example_count[CensusClasses] {};
	bool                                             events  = false;
	std::chrono::steady_clock::time_point            printed = std::chrono::steady_clock::now();
};
DeadCensusState& GetDeadCensus() {
	static DeadCensusState census;
	return census;
}
std::atomic<int8_t> g_dead_census_mode {-1}; // -1: the environment has not been read.
// pending.size() + released.size(): the hooks leave at once while nothing is followed.
std::atomic<uint64_t> g_dead_census_followed {0};

int64_t DeadCensusNowNs() noexcept {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

DeadCensusCallerRow& DeadCensusCaller(DeadCensusState& census, const DeadCensusRecord& record) {
	const std::pair key {record.frames.entry, record.frames.caller};
	if (census.callers.size() >= DeadCensusCallerRows && !census.callers.contains(key)) {
		return census.callers[std::pair {uint64_t {0}, uint64_t {0}}];
	}
	return census.callers[key];
}

void DeadCensusCount(DeadCensusState& census, uint8_t cls, const DeadCensusRecord& record) {
	for (auto* sums: {&census.window, &census.total}) {
		sums->classes[cls]++;
		sums->class_bytes[cls] += record.dirty;
	}
	auto& caller = DeadCensusCaller(census, record);
	caller.classes[cls]++;
	caller.class_bytes[cls] += record.dirty;
	using Common::DebugCounters::Counter;
	if (cls == CensusDead) {
		Common::DebugCounters::Add(Counter::UnmapRbDead);
		Common::DebugCounters::Add(Counter::UnmapRbDeadBytes, record.dirty);
	} else if (cls == CensusLive || cls == CensusMixed) {
		Common::DebugCounters::Add(Counter::UnmapRbLive);
		Common::DebugCounters::Add(Counter::UnmapRbLiveBytes, record.dirty);
	} else if (cls == CensusAlias) {
		Common::DebugCounters::Add(Counter::UnmapRbAlias);
		Common::DebugCounters::Add(Counter::UnmapRbAliasBytes, record.dirty);
	}
	census.events = true;
}

// Visits the entries of an interval map (begin -> (end, payload)) that overlap [begin, end) and
// takes the overlap out of them: visit(first, last, payload).
template <typename Payload, typename Visit>
void DeadCensusCut(std::map<uint64_t, std::pair<uint64_t, Payload>>& ranges, uint64_t begin,
                   uint64_t end, Visit&& visit) {
	auto it = ranges.upper_bound(begin);
	if (it != ranges.begin() && std::prev(it)->second.first > begin) {
		--it;
	}
	while (it != ranges.end() && it->first < end) {
		const auto piece_begin = it->first;
		const auto piece_end   = it->second.first;
		const auto payload     = it->second.second;
		const auto first       = std::max(piece_begin, begin);
		const auto last        = std::min(piece_end, end);
		it                     = ranges.erase(it);
		if (piece_begin < first) {
			ranges.emplace(piece_begin, std::pair {first, payload});
		}
		if (last < piece_end) {
			ranges.emplace(last, std::pair {piece_end, payload}); // At or behind `end`: not visited.
		}
		visit(first, last, payload);
	}
}

// A release (vaddr 0) or a new mapping of direct memory [phys, phys + len). Census lock held.
void DeadCensusTouch(DeadCensusState& census, uint64_t vaddr, uint64_t phys, uint64_t len,
                     bool release) {
	const auto now = DeadCensusNowNs();
	const auto end = phys + len;
	DeadCensusCut(census.pending, phys, end, [&](uint64_t first, uint64_t last, uint64_t id) {
		const auto found = census.open.find(id);
		if (found == census.open.end()) {
			return;
		}
		auto&      record = found->second;
		const auto bytes  = last - first;
		record.open -= bytes;
		(release ? record.dead : record.live) += bytes;
		census.events = true;
		if (release) {
			if (census.released.size() < DeadCensusReleasedMax) {
				census.released.emplace(first, std::pair {last, now});
			} else {
				census.untracked++;
			}
			if (record.open != 0) {
				census.window.partial_releases++;
				census.total.partial_releases++;
			}
		}
		if (record.open != 0) {
			return;
		}
		const uint8_t cls = record.live == 0   ? CensusDead
		                    : record.dead == 0 ? CensusLive
		                                       : CensusMixed;
		const auto    after = now - record.unmap_ns;
		DeadCensusCount(census, cls, record);
		if (cls == CensusDead) {
			const int bucket = after < 100'000       ? 0
			                   : after < 1'000'000   ? 1
			                   : after < 10'000'000  ? 2
			                   : after < 100'000'000 ? 3
			                                         : 4;
			for (auto* sums: {&census.window, &census.total}) {
				sums->release_delay[bucket]++;
				if (record.dirty >= 1024 * 1024) {
					sums->dead_big++;
					sums->dead_big_bytes += record.dirty;
				}
			}
		}
		if (census.example_count[cls] < DeadCensusExamples) {
			census.example_count[cls]++;
			census.examples.push_back(
			    {record, cls, vaddr, phys, len, after, CaptureKernelCallFrames()});
		}
		census.open.erase(found);
	});
	if (!release) {
		DeadCensusCut(census.released, phys, end, [&](uint64_t first, uint64_t last, int64_t at) {
			const auto after  = now - at;
			const int  bucket = after < 1'000'000       ? 0
			                    : after < 10'000'000    ? 1
			                    : after < 100'000'000   ? 2
			                    : after < 1'000'000'000 ? 3
			                                            : 4;
			for (auto* sums: {&census.window, &census.total}) {
				sums->reused++;
				sums->reused_bytes += last - first;
				sums->reuse_delay[bucket]++;
			}
			census.events = true;
		});
	}
	g_dead_census_followed.store(census.pending.size() + census.released.size(),
	                             std::memory_order_relaxed);
}
} // namespace

static bool UnmapDeadCensusEnabled() noexcept {
	auto mode = g_dead_census_mode.load(std::memory_order_relaxed);
	if (mode < 0) [[unlikely]] {
		const char* value = std::getenv("KYTY_UNMAP_DEAD_CENSUS");
		mode              = value != nullptr && value[0] == '1' && value[1] == '\0' ? 1 : 0;
		g_dead_census_mode.store(mode, std::memory_order_relaxed);
	}
	return mode > 0;
}

void SetUnmapDeadCensusForTest(bool on) noexcept {
	g_dead_census_mode.store(on ? 1 : 0, std::memory_order_relaxed);
}

// PhysicalMemory::Release and the two places that map direct memory (the state lock is held).
static void DeadCensusRelease(uint64_t phys, uint64_t len) noexcept {
	if (g_dead_census_followed.load(std::memory_order_relaxed) == 0) {
		return;
	}
	auto&           census = GetDeadCensus();
	std::lock_guard lock(census.mutex);
	DeadCensusTouch(census, 0, phys, len, true);
}

static void DeadCensusMap(uint64_t vaddr, uint64_t phys, uint64_t len) noexcept {
	if (g_dead_census_followed.load(std::memory_order_relaxed) == 0) {
		return;
	}
	auto&           census = GetDeadCensus();
	std::lock_guard lock(census.mutex);
	DeadCensusTouch(census, vaddr, phys, len, false);
}

UnmapDeadCensusTotals GetUnmapDeadCensusTotals() noexcept {
	auto&                 census = GetDeadCensus();
	std::lock_guard       lock(census.mutex);
	const auto&           total = census.total;
	UnmapDeadCensusTotals totals;
	totals.commands    = total.commands;
	totals.bytes       = total.bytes;
	totals.dead        = total.classes[CensusDead];
	totals.dead_bytes  = total.class_bytes[CensusDead];
	totals.live        = total.classes[CensusLive];
	totals.live_bytes  = total.class_bytes[CensusLive];
	totals.alias       = total.classes[CensusAlias];
	totals.alias_bytes = total.class_bytes[CensusAlias];
	totals.mixed       = total.classes[CensusMixed];
	totals.mixed_bytes = total.class_bytes[CensusMixed];
	totals.other       = total.classes[CensusOther];
	totals.other_bytes = total.class_bytes[CensusOther];
	totals.open        = census.open.size();
	for (const auto& [id, record]: census.open) {
		totals.open_bytes += record.dirty;
	}
	totals.reused       = total.reused;
	totals.reused_bytes = total.reused_bytes;
	totals.anomalies    = census.anomalies;
	return totals;
}

void DrainUnmapDeadCensus(bool force) noexcept {
	if (!UnmapDeadCensusEnabled()) return;
	auto&                          census = GetDeadCensus();
	DeadCensusSums                 window, total;
	std::vector<DeadCensusExample> examples;
	std::vector<std::pair<std::pair<uint64_t, uint64_t>, DeadCensusCallerRow>> callers;
	uint64_t open = 0, open_bytes = 0, anomalies = 0, untracked = 0, followed = 0;
	int64_t  oldest_ns = 0;
	{
		std::lock_guard lock(census.mutex);
		const auto      now = std::chrono::steady_clock::now();
		if (!force && now - census.printed < std::chrono::seconds(5)) {
			return;
		}
		// A record still open after 10 s is shown once as an example of its own.
		const auto now_ns = DeadCensusNowNs();
		for (auto& [id, record]: census.open) {
			const auto age = now_ns - record.unmap_ns;
			open++;
			open_bytes += record.dirty;
			oldest_ns = std::max(oldest_ns, age);
			if (!record.noted_open && (force || age >= 10'000'000'000) &&
			    census.example_count[CensusOpen] < DeadCensusExamples) {
				record.noted_open = true;
				census.example_count[CensusOpen]++;
				census.examples.push_back({record, CensusOpen, 0, 0, 0, age, {}});
				census.events = true;
			}
		}
		if (!force && !census.events) {
			return;
		}
		census.printed = now;
		census.events  = false;
		window         = census.window;
		census.window  = {};
		total          = census.total;
		anomalies      = census.anomalies;
		untracked      = census.untracked;
		followed       = census.released.size();
		examples.swap(census.examples);
		callers.assign(census.callers.begin(), census.callers.end());
	}
	const double time =
	    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
	const auto kib = [](uint64_t bytes) { return bytes / 1024; };
	const auto sums = [&](const char* what, const DeadCensusSums& s) {
		std::printf("unmap-dead: t=%.3f %s readbacks=%" PRIu64 " kib=%" PRIu64 " | dead=%" PRIu64
		            "/%" PRIu64 " live=%" PRIu64 "/%" PRIu64 " alias=%" PRIu64 "/%" PRIu64
		            " mixed=%" PRIu64 "/%" PRIu64 " other=%" PRIu64 "/%" PRIu64 " | dead_1mib=%" PRIu64
		            "/%" PRIu64 " | release_us lt100=%" PRIu64 " lt1k=%" PRIu64 " lt10k=%" PRIu64
		            " lt100k=%" PRIu64 " more=%" PRIu64 " partial=%" PRIu64 " | reuse=%" PRIu64
		            "/%" PRIu64 " reuse_ms lt1=%" PRIu64 " lt10=%" PRIu64 " lt100=%" PRIu64
		            " lt1000=%" PRIu64 " more=%" PRIu64 "\n",
		            time, what, s.commands, kib(s.bytes), s.classes[CensusDead],
		            kib(s.class_bytes[CensusDead]), s.classes[CensusLive],
		            kib(s.class_bytes[CensusLive]), s.classes[CensusAlias],
		            kib(s.class_bytes[CensusAlias]), s.classes[CensusMixed],
		            kib(s.class_bytes[CensusMixed]), s.classes[CensusOther],
		            kib(s.class_bytes[CensusOther]), s.dead_big, kib(s.dead_big_bytes),
		            s.release_delay[0], s.release_delay[1], s.release_delay[2], s.release_delay[3],
		            s.release_delay[4], s.partial_releases, s.reused, kib(s.reused_bytes),
		            s.reuse_delay[0], s.reuse_delay[1], s.reuse_delay[2], s.reuse_delay[3],
		            s.reuse_delay[4]);
	};
	sums("window", window);
	sums("total", total);
	std::printf("unmap-dead: t=%.3f state open=%" PRIu64 "/%" PRIu64 " oldest_open_s=%.1f"
	            " released_followed=%" PRIu64 " released_not_followed=%" PRIu64 " anomalies=%" PRIu64
	            "\n",
	            time, open, kib(open_bytes), static_cast<double>(oldest_ns) / 1e9, followed,
	            untracked, anomalies);
	// Run totals by who unmapped, the largest first (open = not resolved yet).
	std::sort(callers.begin(), callers.end(),
	          [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
	for (size_t i = 0; i < callers.size() && i < 8; i++) {
		const auto& [key, row] = callers[i];
		uint64_t    resolved = 0, resolved_bytes = 0;
		for (int cls = 0; cls < CensusOpen; cls++) {
			resolved += row.classes[cls];
			resolved_bytes += row.class_bytes[cls];
		}
		std::printf("unmap-dead:   by-caller entry=+0x%" PRIx64 " caller=0x%016" PRIx64
		            " readbacks=%" PRIu64 "/%" PRIu64 " dead=%" PRIu64 "/%" PRIu64 " live=%" PRIu64
		            "/%" PRIu64 " alias=%" PRIu64 "/%" PRIu64 " mixed=%" PRIu64 "/%" PRIu64
		            " other=%" PRIu64 "/%" PRIu64 " open=%" PRIu64 "/%" PRIu64 "\n",
		            key.first, key.second, row.commands, kib(row.bytes), row.classes[CensusDead],
		            kib(row.class_bytes[CensusDead]), row.classes[CensusLive],
		            kib(row.class_bytes[CensusLive]), row.classes[CensusAlias],
		            kib(row.class_bytes[CensusAlias]), row.classes[CensusMixed],
		            kib(row.class_bytes[CensusMixed]), row.classes[CensusOther],
		            kib(row.class_bytes[CensusOther]), row.commands - resolved,
		            kib(row.bytes - resolved_bytes));
	}
	static constexpr const char* Classes[] = {"dead", "live", "alias", "mixed", "other", "open"};
	static constexpr const char* Types[]   = {"reserved", "prt",   "pool-reserved", "direct", "flexible",
	                                          "pooled",   "stack", "code",          "runtime"};
	for (const auto& example: examples) {
		const auto& record = example.record;
		std::printf("unmap-dead:   %s #%" PRIu64 " t=%.3f va=0x%016" PRIx64 "+0x%" PRIx64
		            " phys=0x%" PRIx64 " pieces=%u type=%s backing=%u dirty_kib=%" PRIu64
		            " released_kib=%" PRIu64 " mapped_again_kib=%" PRIu64 " unmap entry=+0x%" PRIx64
		            " via=+0x%" PRIx64 " caller=0x%016" PRIx64 " | after_us=%" PRId64
		            " event va=0x%016" PRIx64 " phys=0x%" PRIx64 "+0x%" PRIx64 " entry=+0x%" PRIx64
		            " via=+0x%" PRIx64 " caller=0x%016" PRIx64 "\n",
		            Classes[example.cls], record.id, record.unmap_time, record.vaddr, record.size,
		            record.phys, record.pieces,
		            record.type >= 0 && record.type < static_cast<int>(std::size(Types))
		                ? Types[record.type]
		                : "-",
		            record.backing, kib(record.dirty), kib(record.dead), kib(record.live),
		            record.frames.entry, record.frames.via, record.frames.caller,
		            example.after_ns / 1000, example.event_vaddr, example.event_phys,
		            example.event_size, example.event.entry, example.event.via,
		            example.event.caller);
	}
	std::fflush(stdout);
}

// KYTY_UNMAP_DEFER (memory.h): the mode and its options as read once (-1: not read yet), the
// number of pending physical ranges (the kernel's hooks leave at once while it is 0) and the
// count of resolutions made here. The books themselves stand behind PhysicalMemory.
namespace {
std::atomic<int8_t>   g_unmap_defer_mode {-1};
std::atomic<bool>     g_unmap_defer_fill {false};
std::atomic<bool>     g_unmap_defer_protect {false};
std::atomic<uint32_t> g_unmap_defer_faults {0};
std::atomic<uint64_t> g_unmap_defer_pending {0};
std::atomic<uint64_t> g_unmap_defer_generation {0};
std::atomic<uint64_t> g_unmap_defer_next_id {1};
// A release of direct memory is unmapping what is still mapped of it: verify compares those
// records right after their unmap command, the release drops them in the same call.
thread_local bool t_unmap_defer_releasing = false;
} // namespace

static int8_t ReadUnmapDeferEnvironment() noexcept {
	auto        mode    = UnmapDeferMode::Off;
	bool        fill    = false;
	bool        protect = false;
	const char* value   = std::getenv("KYTY_UNMAP_DEFER");
	if (value != nullptr) {
		std::string_view text(value);
		const auto       comma = text.find(',');
		const auto       head  = text.substr(0, comma);
		mode = head == "1"        ? UnmapDeferMode::On
		       : head == "verify" ? UnmapDeferMode::Verify
		       : head == "ab"     ? UnmapDeferMode::Ab
		                          : UnmapDeferMode::Off;
		text    = comma == std::string_view::npos ? std::string_view {} : text.substr(comma + 1);
		protect = mode == UnmapDeferMode::Verify;
		if (comma != std::string_view::npos && text.empty()) {
			mode = UnmapDeferMode::Off; // Not a form of the switch: off.
		}
		while (!text.empty()) {
			const auto next   = text.find(',');
			const auto option = text.substr(0, next);
			if (mode == UnmapDeferMode::Verify && option == "fill") {
				fill = true;
			} else if (mode == UnmapDeferMode::Verify && option == "noprotect") {
				protect = false;
			} else {
				mode = UnmapDeferMode::Off;
			}
			text = next == std::string_view::npos ? std::string_view {} : text.substr(next + 1);
		}
	}
	int8_t unread = -1;
	if (g_unmap_defer_mode.compare_exchange_strong(unread, static_cast<int8_t>(mode),
	                                               std::memory_order_relaxed)) {
		g_unmap_defer_fill.store(fill && mode == UnmapDeferMode::Verify, std::memory_order_relaxed);
		g_unmap_defer_protect.store(protect && mode == UnmapDeferMode::Verify,
		                            std::memory_order_relaxed);
		return static_cast<int8_t>(mode);
	}
	return unread;
}

UnmapDeferMode GetUnmapDeferMode() noexcept {
	auto mode = g_unmap_defer_mode.load(std::memory_order_relaxed);
	if (mode < 0) [[unlikely]] {
		mode = ReadUnmapDeferEnvironment();
	}
	return static_cast<UnmapDeferMode>(mode);
}

uint64_t UnmapDeferGeneration() noexcept {
	return g_unmap_defer_generation.load(std::memory_order_relaxed);
}

// Defined behind PhysicalMemory. MakeOffer: the unmapping thread, before the unmap command;
// AfterUnmap: after it. Release, Mapped: PhysicalMemory's own hooks (the state lock is held).
// BeforeMap, BeforeGuestMap, BeforeRelease: ahead of a mapping of the physical range, of a new
// mapping at the guest addresses and of a release, outside the state lock, where the GPU thread
// can be asked.
static bool UnmapDeferMakeOffer(UnmapDeferOffer& offer, uint64_t vaddr, uint64_t size);
static void UnmapDeferAfterUnmap(const UnmapDeferOffer& offer);
static void UnmapDeferRelease(uint64_t phys, uint64_t len) noexcept;
static void UnmapDeferMapped(uint64_t vaddr, uint64_t phys, uint64_t len) noexcept;
static void UnmapDeferBeforeMap(uint64_t phys, uint64_t len);
static void UnmapDeferBeforeGuestMap(uint64_t vaddr, uint64_t size);
static void UnmapDeferBeforeRelease(uint64_t phys, uint64_t len);

// Defined behind PhysicalMemory, whose mappings it reads.
static void DeadCensusUnmap(uint64_t vaddr, uint64_t size, uint8_t backing, int type,
                            uint64_t dirty);

static void MapGpuRange(uint64_t vaddr, uint64_t size) {
	g_guest_map_epoch.fetch_add(1, std::memory_order_acq_rel);
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(true, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	if (GpuRangeCallersEnabled()) [[unlikely]] {
		NoteGpuRangeCaller(1, vaddr, size, 0, -1);
	}
	UnmapDeferBeforeGuestMap(vaddr, size); // KYTY_UNMAP_DEFER.
	GetGpuResources().MapMemory(vaddr, size);
}

// `backing`: what the unmap does to the range's memory (RenderContext::UNMAP_BACKING_*; 0, kept,
// also stands for "not known"). `type`: the VirtualRangeType of the run's first fragment for the
// caller diagnostic, -1 where the caller has none (a range that is reserved or free already).
static void UnmapGpuRange(uint64_t vaddr, uint64_t size, uint8_t backing = 0, int type = -1) {
	g_guest_map_epoch.fetch_add(1, std::memory_order_acq_rel);
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(false, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	if (GpuRangeCallersEnabled()) [[unlikely]] {
		NoteGpuRangeCaller(2, vaddr, size, backing, type);
	}
	// KYTY_UNMAP_DEFER: the direct memory behind a range whose owner is being unmapped (`type` is
	// known) and whose memory keeps its bytes. Never for the cleanup ahead of a new mapping.
	UnmapDeferOffer offer;
	const bool      offered = g_unmap_defer_mode.load(std::memory_order_relaxed) != 0 &&
	                          type >= 0 && backing == Graphics::RenderContext::UNMAP_BACKING_KEPT &&
	                          UnmapDeferMakeOffer(offer, vaddr, size);
	const auto*     defer   = offered ? &offer : nullptr;
	if (UnmapDeadCensusEnabled()) [[unlikely]] {
		uint64_t dirty = 0;
		GetGpuResources().UnmapMemory(vaddr, size, backing, &dirty, defer);
		if (dirty != 0) {
			DeadCensusUnmap(vaddr, size, backing, type, dirty);
		}
	} else {
		GetGpuResources().UnmapMemory(vaddr, size, backing, nullptr, defer);
	}
	if (offered) [[unlikely]] {
		UnmapDeferAfterUnmap(offer);
	}
}

static bool DecodeMemoryProtection(int prot, VirtualMemory::Mode* mode) {
	EXIT_IF(mode == nullptr);

	constexpr int read_bits  = PROT_CPU_READ | PROT_GPU_READ | 0x40 | 0x100;
	constexpr int write_bits = PROT_CPU_WRITE | PROT_GPU_WRITE | 0x80 | 0x200;
	if ((prot & (read_bits | write_bits | PROT_CPU_EXEC)) == 0 && prot != 0) {
		return false;
	}

	// The host CPU also performs guest GPU, AMPR and ACP memory accesses.
	const bool host_write = (prot & write_bits) != 0;
	const bool host_read  = (prot & read_bits) != 0 || host_write;
	const bool cpu_exec   = (prot & PROT_CPU_EXEC) != 0;

	*mode = VirtualMemory::Mode::NoAccess;
	if (cpu_exec) {
		*mode = (host_write ? VirtualMemory::Mode::ExecuteReadWrite
		                    : (host_read ? VirtualMemory::Mode::ExecuteRead
		                                 : VirtualMemory::Mode::Execute));
	} else if (host_write) {
		*mode = VirtualMemory::Mode::ReadWrite;
	} else if (host_read) {
		*mode = VirtualMemory::Mode::Read;
	}

	return true;
}

static void CopyVirtualRangeName(char* dst, const char* name) {
	EXIT_IF(dst == nullptr);

	std::memset(dst, 0, KERNEL_MAXIMUM_NAME_LENGTH);

	if (name != nullptr) {
		std::strncpy(dst, name, KERNEL_MAXIMUM_NAME_LENGTH - 1);
	}
}

static bool VirtualRangesOverlap(uint64_t left_start, uint64_t left_size, uint64_t right_start,
                                 uint64_t right_size) {
	if (left_size == 0 || right_size == 0) {
		return false;
	}

	auto left_end = (UINT64_MAX - left_start < left_size ? UINT64_MAX : left_start + left_size);
	auto right_end =
	    (UINT64_MAX - right_start < right_size ? UINT64_MAX : right_start + right_size);

	return left_start < right_end && right_start < left_end;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static callback_func_t       g_test_before_backing_map   = nullptr;
static callback_func_t       g_test_backing_read         = nullptr;
static uint64_t              g_test_backing_bytes_zeroed = 0;
static std::atomic<uint64_t> g_test_free_range_visits {0};
#endif

// A memory operation holds g_memory_operation_mutex throughout and reads state under it; it takes
// g_memory_state_mutex exclusively only while it changes state, never across a graphics call, a
// callback or a guest memory access. Readers outside an operation take the state lock shared.
static std::recursive_mutex g_memory_operation_mutex;
static std::shared_mutex    g_memory_state_mutex;

#include "memoryAddressSpace.inc"

enum class VirtualRangeType {
	Reserved,
	Prt,
	PoolReserved,
	Direct,
	Flexible,
	Pooled,
	Stack,
	Code,
	Runtime,
};

static bool IsReservedRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Reserved || type == VirtualRangeType::Prt ||
	       type == VirtualRangeType::PoolReserved;
}

static bool IsPooledRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Pooled || type == VirtualRangeType::PoolReserved;
}

static bool IsCommittedRangeType(VirtualRangeType type) {
	return !IsReservedRangeType(type);
}

class VirtualRanges {
public:
	struct Range {
		uint64_t         start          = 0;
		uint64_t         size           = 0;
		uint64_t         offset         = 0;
		int              protection     = 0;
		int              memory_type    = 0;
		VirtualRangeType type           = VirtualRangeType::Reserved;
		bool             disallow_merge = false;
		char             name[KERNEL_MAXIMUM_NAME_LENGTH];
	};

	bool Add(uint64_t start, uint64_t size, uint64_t offset, int protection, int memory_type,
	         VirtualRangeType type, const char* name, bool disallow_merge = false) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}
		auto position = LowerBound(start);
		if ((position != m_ranges.end() &&
		     VirtualRangesOverlap(start, size, position->second.start, position->second.size)) ||
		    (position != m_ranges.begin() &&
		     VirtualRangesOverlap(start, size, std::prev(position)->second.start,
		                          std::prev(position)->second.size))) {
			return false;
		}

		Range r {};
		r.start          = start;
		r.size           = size;
		r.offset         = offset;
		r.protection     = protection;
		r.memory_type    = memory_type;
		r.type           = type;
		r.disallow_merge = disallow_merge;
		CopyVirtualRangeName(r.name, name);
		auto inserted = m_ranges.emplace_hint(position, start, r);
		UpdatePageTableEntries(inserted->second, true);
		MergeAroundUnlocked(inserted);
		return true;
	}

	bool Remove(uint64_t start, uint64_t size) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size) {
			EraseUnlocked(position);
			return true;
		}
		return RemoveUnlocked(start, size);
	}

	bool HasOverlap(uint64_t start, uint64_t size) {
		return FindOverlap(start, size) != nullptr;
	}

	bool QueryOverlap(uint64_t start, uint64_t size, Range* out) {
		EXIT_IF(out == nullptr);
		const auto* overlap = FindOverlap(start, size);
		if (overlap == nullptr) {
			return false;
		}
		*out = *overlap;
		return true;
	}

	bool ReleaseReserved(uint64_t start, uint64_t size) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size &&
		    IsReservedRangeType(position->second.type)) {
			EraseUnlocked(position);
		}
		return true;
	}

	bool ReplaceSpan(uint64_t start, uint64_t size, VirtualRangeType expected_type, uint64_t offset,
	                 int protection, int memory_type, VirtualRangeType type, const char* name,
	                 bool disallow_merge = false) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}

		auto       current = start;
		const auto end     = start + size;
		for (auto candidate = FindContaining(start); current < end; ++candidate) {
			if (candidate == m_ranges.end() || candidate->second.start > current ||
			    candidate->second.type != expected_type) {
				return false;
			}
			current = std::min(end, End(candidate->second.start, candidate->second.size));
		}

		Range replacement {};
		replacement.start          = start;
		replacement.size           = size;
		replacement.offset         = offset;
		replacement.protection     = protection;
		replacement.memory_type    = memory_type;
		replacement.type           = type;
		replacement.disallow_merge = disallow_merge;
		CopyVirtualRangeName(replacement.name, name);
		// Validation precedes all mutations. Keep the first node for the replacement so
		// replacing an existing arena does not allocate another tree node.
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(end);
		for (auto it = std::next(first); it != last;) {
			it = EraseUnlocked(it);
		}
		UpdatePageTableEntries(first->second, false);
		first->second = replacement;
		UpdatePageTableEntries(first->second, true);
		MergeAroundUnlocked(first);
		return true;
	}

	void Rename(uint64_t start, uint64_t size, const char* name) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size) {
			CopyVirtualRangeName(position->second.name, name);
			MergeAroundUnlocked(position);
			return;
		}
		EditUnlocked(start, size, [name](Range* r) { CopyVirtualRangeName(r->name, name); });
	}

	void Protect(uint64_t start, uint64_t size, int protection) {
		EditUnlocked(start, size, [protection](Range* r) { r->protection = protection; });
	}

	bool Query(uint64_t addr, int flags, Range* out) {
		EXIT_IF(out == nullptr);

		auto next = m_ranges.upper_bound(addr);
		if (next != m_ranges.begin()) {
			auto current = std::prev(next);
			if (addr < End(current->second.start, current->second.size)) {
				*out = current->second;
				return true;
			}
		}
		if (flags != 1 || next == m_ranges.end()) {
			return false;
		}

		*out = next->second;
		return true;
	}

	// Ranges overlapping the span, clipped to it; holes are skipped. Returns the bytes covered.
	uint64_t QueryFragments(uint64_t start, uint64_t size, std::vector<Range>* out) {
		EXIT_IF(out == nullptr);

		out->clear();
		const auto end     = End(start, size);
		uint64_t   covered = 0;
		auto       it      = FindContaining(start);
		if (it == m_ranges.end()) {
			it = m_ranges.upper_bound(start);
		}
		for (; it != m_ranges.end() && it->second.start < end; ++it) {
			const auto& range = it->second;
			Range       part  = range;
			part.start        = std::max(start, range.start);
			part.size         = std::min(end, End(range.start, range.size)) - part.start;
			if (part.type == VirtualRangeType::Direct) {
				part.offset += part.start - range.start;
			}
			covered += part.size;
			out->push_back(part);
		}
		return covered;
	}

	// Fragments of a span with no holes.
	bool QuerySpan(uint64_t start, uint64_t size, std::vector<Range>* out) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start ||
		    QueryFragments(start, size, out) != size) {
			out->clear();
			return false;
		}
		return true;
	}

	uint64_t ClampRangeSize(uint64_t virtual_addr, uint64_t size, bool span_holes) {
		if (virtual_addr == 0 || size == 0 || size > UINT64_MAX - virtual_addr) {
			return 0;
		}

		auto vma = FindContaining(virtual_addr);
		if (vma == m_ranges.end() || !IsCommittedRangeType(vma->second.type)) {
			return 0;
		}
		if (span_holes) {
			// The last committed range starting inside the span; vma stops the walk.
			auto last = m_ranges.lower_bound(virtual_addr + size);
			do {
				--last;
			} while (!IsCommittedRangeType(last->second.type));
			return std::min(End(last->second.start, last->second.size) - virtual_addr, size);
		}
		const auto vma_end = End(vma->second.start, vma->second.size);

		uint64_t clamped_size = std::min(size, vma_end - virtual_addr);
		uint64_t expected     = virtual_addr + clamped_size;
		++vma;

		while (vma != m_ranges.end() && vma->second.start == expected &&
		       IsCommittedRangeType(vma->second.type) && clamped_size < size) {
			const auto chunk = std::min(size - clamped_size, vma->second.size);
			clamped_size += chunk;
			expected += chunk;
			++vma;
		}

		return clamped_size;
	}

	uint64_t CountPageTableEntries(bool gpu) {
		return gpu ? m_gpu_page_table_entries : m_cpu_page_table_entries;
	}

private:
	static uint64_t End(uint64_t start, uint64_t size) {
		return (UINT64_MAX - start < size ? UINT64_MAX : start + size);
	}

	static bool SameMergeKey(const Range& left, const Range& right) {
		if (left.disallow_merge || right.disallow_merge || left.type == VirtualRangeType::Direct ||
		    right.type == VirtualRangeType::Direct) {
			return false;
		}

		return left.type == right.type && left.protection == right.protection &&
		       left.memory_type == right.memory_type &&
		       std::strncmp(left.name, right.name, KERNEL_MAXIMUM_NAME_LENGTH) == 0;
	}

	// Keys are range starts; ranges are nonempty, non-overlapping and locally coalesced.
	// A tree avoids shifting unrelated ranges when streaming edits split or remove an arena.
	using RangeMap = std::map<uint64_t, Range>;
	using Iterator = RangeMap::iterator;

	Iterator LowerBound(uint64_t start) { return m_ranges.lower_bound(start); }

	Iterator FindContaining(uint64_t address) {
		auto next = m_ranges.upper_bound(address);
		if (next == m_ranges.begin()) {
			return m_ranges.end();
		}
		auto current = std::prev(next);
		return address < End(current->second.start, current->second.size) ? current
		                                                                  : m_ranges.end();
	}

	static bool CanMerge(const Range& left, const Range& right) {
		return End(left.start, left.size) == right.start && SameMergeKey(left, right);
	}

	void UpdatePageTableEntries(const Range& range, bool add) {
		if (!IsCommittedRangeType(range.type)) {
			return;
		}
		// Preserve the statistics API's per-range accounting: splitting within a page-table
		// entry counts it for each fragment, and merging removes that duplicate contribution.
		const auto entries = (End(range.start, range.size) - 1) / PAGE_TABLE_GRANULARITY -
		                     range.start / PAGE_TABLE_GRANULARITY + 1;
		if ((range.protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
			m_cpu_page_table_entries =
			    add ? m_cpu_page_table_entries + entries : m_cpu_page_table_entries - entries;
		}
		if ((range.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0) {
			m_gpu_page_table_entries =
			    add ? m_gpu_page_table_entries + entries : m_gpu_page_table_entries - entries;
		}
	}

	Iterator EraseUnlocked(Iterator position) {
		UpdatePageTableEntries(position->second, false);
		return m_ranges.erase(position);
	}

	Iterator MergeNextUnlocked(Iterator left, Iterator right) {
		UpdatePageTableEntries(left->second, false);
		left->second.size += right->second.size;
		auto next = EraseUnlocked(right);
		UpdatePageTableEntries(left->second, true);
		return next;
	}

	void MergeAroundUnlocked(Iterator current) {
		if (current != m_ranges.begin()) {
			auto previous = std::prev(current);
			if (CanMerge(previous->second, current->second)) {
				MergeNextUnlocked(previous, current);
				current = previous;
			}
		}
		for (auto next = std::next(current); next != m_ranges.end();) {
			if (!CanMerge(current->second, next->second)) {
				break;
			}
			next = MergeNextUnlocked(current, next);
		}
	}

	Iterator SplitAtUnlocked(uint64_t address) {
		auto position = LowerBound(address);
		if (position != m_ranges.begin()) {
			auto&      previous     = std::prev(position)->second;
			const auto previous_end = End(previous.start, previous.size);
			if (previous.start < address && address < previous_end) {
				Range right = previous;
				right.start = address;
				right.size  = previous_end - address;
				if (right.type == VirtualRangeType::Direct) {
					right.offset += address - previous.start;
				}
				position = m_ranges.emplace_hint(position, address, right);
				UpdatePageTableEntries(previous, false);
				previous.size = address - previous.start;
				UpdatePageTableEntries(previous, true);
				UpdatePageTableEntries(right, true);
			}
		}
		return position;
	}

	void MergeSpanUnlocked(Iterator first, Iterator last) {
		if (first == last) {
			return;
		}
		// Include both neighbors. The right neighbor itself can be erased by a merge,
		// so the sentinel must be the node after it, which this loop never touches.
		const auto stop = last == m_ranges.end() ? last : std::next(last);
		if (first != m_ranges.begin()) {
			--first;
		}
		for (auto next = std::next(first); next != stop;) {
			if (CanMerge(first->second, next->second)) {
				next = MergeNextUnlocked(first, next);
			} else {
				first = next++;
			}
		}
	}

	template <typename EditFunc>
	void EditUnlocked(uint64_t start, uint64_t size, EditFunc edit) {
		if (size == 0) {
			return;
		}
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(End(start, size));
		for (auto it = first; it != last; ++it) {
			UpdatePageTableEntries(it->second, false);
			edit(&it->second);
			UpdatePageTableEntries(it->second, true);
		}
		MergeSpanUnlocked(first, last);
	}

	bool RemoveUnlocked(uint64_t start, uint64_t size) {
		if (size == 0) {
			return false;
		}
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(End(start, size));
		if (first == last) {
			return false;
		}
		while (first != last) {
			first = EraseUnlocked(first);
		}
		// Removal leaves an address gap, so it cannot make surviving ranges mergeable.
		return true;
	}

	Range* FindOverlap(uint64_t start, uint64_t size) {
		auto position = LowerBound(start);
		if (position != m_ranges.end() &&
		    VirtualRangesOverlap(start, size, position->second.start, position->second.size)) {
			return &position->second;
		}
		if (position != m_ranges.begin()) {
			auto previous = std::prev(position);
			if (VirtualRangesOverlap(start, size, previous->second.start, previous->second.size)) {
				return &previous->second;
			}
		}
		return nullptr;
	}

	RangeMap m_ranges;
	uint64_t m_cpu_page_table_entries = 0;
	uint64_t m_gpu_page_table_entries = 0;
};

static void RemoveFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       range = ranges.upper_bound(start);
	if (range != ranges.begin()) {
		--range;
	}
	while (range != ranges.end() && range->first < end) {
		const auto range_start = range->first;
		const auto range_end   = range_start + range->second;
		if (range_end <= start) {
			++range;
			continue;
		}
		range = ranges.erase(range);
		if (range_start < start) {
			ranges.emplace(range_start, start - range_start);
		}
		if (end < range_end) {
			ranges.emplace(end, range_end - end);
		}
	}
}

static void AddFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	auto end  = start + size;
	auto next = ranges.lower_bound(start);
	if (next != ranges.begin()) {
		auto previous = std::prev(next);
		if (previous->first + previous->second >= start) {
			start = previous->first;
			end   = std::max(end, previous->first + previous->second);
			next  = ranges.erase(previous);
		}
	}
	while (next != ranges.end() && next->first <= end) {
		end  = std::max(end, next->first + next->second);
		next = ranges.erase(next);
	}
	ranges.emplace(start, end - start);
}

class PhysicalMemory {
public:
	enum class AllocationKind { Direct, Pooled, Automatic };
	using PhysicalRanges = std::vector<std::pair<uint64_t, uint64_t>>;

	struct AllocatedBlock {
		uint64_t       start_addr;
		uint64_t       size;
		int            memory_type;
		AllocationKind kind;
	};

	struct Mapping {
		uint64_t start_addr;
		uint64_t size;
	};

	PhysicalMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(0, Size());
	}

	KYTY_CLASS_NO_COPY(PhysicalMemory);

	static uint64_t TotalSize() { return g_guest_memory_size; }
	static uint64_t Size() { return TotalSize() - g_flexible_memory_size; }

	bool Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
	           uint64_t* phys_addr_out, int memory_type,
	           AllocationKind kind = AllocationKind::Direct);
	bool ReserveAutomatic(uint64_t size, PhysicalRanges* ranges);
	void RestoreAutomatic(const PhysicalRanges& ranges);
	bool Available(uint64_t search_start, uint64_t search_end, size_t alignment,
	               uint64_t* phys_addr_out, uint64_t* size_out);
	bool Release(uint64_t start, size_t len);
	bool Map(uint64_t vaddr, uint64_t phys_addr, size_t len);
	bool Unmap(uint64_t vaddr, uint64_t size);
	bool Find(uint64_t phys_addr, PhysicalMemory::AllocatedBlock* out);
	bool CanMapDirect(uint64_t phys_addr, size_t len);
	bool ReleasePoolExpansion(uint64_t phys_addr, size_t len);
	bool GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
	                      std::vector<AllocatedBlock>* blocks);
	std::vector<VirtualRanges::Range> FindMappings(uint64_t phys_addr, size_t len);

	[[nodiscard]] const std::map<uint64_t, AllocatedBlock>& GetPhysicalBlocks() const {
		return m_physical;
	}
	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }

private:
	void                                  ReclaimAutomatic(uint64_t start, uint64_t size);
	std::map<uint64_t, Mapping>::iterator SplitMapping(uint64_t vaddr);

	std::map<uint64_t, AllocatedBlock> m_physical;
	std::map<uint64_t, uint64_t>       m_free;
	std::map<uint64_t, uint64_t>       m_automatic_free;
	// Track backing ownership while a transaction changes views before publishing VirtualRanges.
	// Names, protections and memory types live only in VirtualRanges. Physical offsets may alias.
	std::map<uint64_t, Mapping> m_mappings;
};

class FlexibleMemory {
public:
	struct Mapping {
		uint64_t vaddr;
		uint64_t size;
		uint64_t backing_offset;
	};

	FlexibleMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(PhysicalMemory::Size(), Size());
	}

	KYTY_CLASS_NO_COPY(FlexibleMemory);

	static uint64_t Size() { return g_flexible_memory_size; }
	uint64_t        Available();
	void            Charge(uint64_t size);
	void            Release(uint64_t size);

	// Picks the backing and zeroes its reused part, which no view maps, so only the operation lock
	// is needed; Map then commits the blocks.
	std::vector<Mapping> PrepareMap(uint64_t vaddr, size_t len);
	void                 Map(const std::vector<Mapping>& blocks, VirtualMemory::Mode mode);
	bool Unmap(uint64_t vaddr, uint64_t size);

	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	uint64_t TestBackingHighWater() const { return m_backing_high_water; }
#endif

private:
	std::map<uint64_t, Mapping>  m_mappings;
	std::map<uint64_t, uint64_t> m_free;
	uint64_t                     m_allocated_total = 0;
	// Only never-issued backing is guaranteed to retain its initial zero contents.
	uint64_t m_backing_high_water = PhysicalMemory::Size();
};

class PooledMemory {
public:
	struct Mapping {
		uint64_t vaddr;
		uint64_t size;
		uint64_t phys_addr;
	};

	void                   Expand(uint64_t phys_addr, uint64_t size);
	bool                   ReleaseExpansion(uint64_t phys_addr, uint64_t size);
	bool                   Allocate(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings);
	bool                   Release(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t Available();
	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }

private:
	std::map<uint64_t, uint64_t> m_free;
	std::map<uint64_t, Mapping>  m_mappings;
};

static std::unique_ptr<PhysicalMemory>    g_physical_memory;
static std::unique_ptr<FlexibleMemory>    g_flexible_memory;
static std::unique_ptr<PooledMemory>      g_pooled_memory;
static std::unique_ptr<VirtualRanges>     g_virtual_ranges;
static std::unique_ptr<GuestAddressSpace> g_guest_address_space;
static callback_func_t                    g_alloc_callback        = nullptr;
static callback_func_t                    g_free_callback         = nullptr;
static std::atomic<uint64_t>              g_memory_pool_committed = 0;
static void                               MemoryPoolSubtractCommitted(uint64_t len);

// The base address the PS5 kernel hands out for hint-less user mappings. Guest code can
// assume mappings it did not place explicitly are at or above this (Sony's libc rejects a
// heap below it), so hint-less searches must not fall back to the low system-managed range.
static constexpr uint64_t GUEST_DEFAULT_MAP_BASE = 0x200000000ull;

static uint64_t FindGuestFreeRange(uint64_t search_addr, uint64_t size, uint64_t alignment) {
	auto find_in = [&](uint64_t begin, uint64_t end) {
		auto current = begin;
		while (current < end && size <= end - current) {
			const auto candidate =
			    g_guest_address_space->FindFreeAligned(current, end, size, alignment);
			if (candidate == 0) {
				return uint64_t {0};
			}
			VirtualRanges::Range overlap {};
			if (!g_virtual_ranges->QueryOverlap(candidate, size, &overlap)) {
				return candidate;
			}
			current = overlap.start + overlap.size;
		}
		return uint64_t {0};
	};

	if (search_addr != 0) {
		return find_in(search_addr, HOST_USER_MAX + 1u);
	}
	auto addr = find_in(GUEST_DEFAULT_MAP_BASE, HOST_SYSTEM_MANAGED_MAX + 1u);
	if (addr == 0) {
		addr = find_in(HOST_USER_MIN, HOST_USER_MAX + 1u);
	}
	return addr;
}

static std::atomic<BackingWriteHook> g_backing_write_hook {nullptr};
static std::atomic<void*>            g_backing_write_context {nullptr};
static std::atomic<BackingWriteWatch> g_backing_write_watch {nullptr};

void SetBackingWriteWatch(BackingWriteWatch watch) noexcept {
	g_backing_write_watch.store(watch, std::memory_order_release);
}

void SetBackingWriteHook(BackingWriteHook hook, void* context) noexcept {
	if (hook == nullptr) {
		g_backing_write_hook.store(nullptr, std::memory_order_release);
		g_backing_write_context.store(nullptr, std::memory_order_release);
		return;
	}
	g_backing_write_context.store(context, std::memory_order_release);
	g_backing_write_hook.store(hook, std::memory_order_release);
}

bool TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size) {
	if (const auto watch = g_backing_write_watch.load(std::memory_order_acquire); watch != nullptr)
	    [[unlikely]] {
		watch(vaddr, size);
	}
	if (const auto hook = g_backing_write_hook.load(std::memory_order_acquire); hook != nullptr)
	    [[unlikely]] {
		auto* context = g_backing_write_context.load(std::memory_order_acquire);
		hook(context, vaddr, size, false);
		const bool written = g_guest_address_space->TryWriteBacking(vaddr, data, size);
		hook(context, vaddr, size, true);
		return written;
	}
	return g_guest_address_space->TryWriteBacking(vaddr, data, size);
}

bool TryReadBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->TryReadBacking(vaddr, data, size);
}

bool TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		if (!Graphics::GuestGpu::IsGpuThread()) {
			return false;
		}
		auto& buffers = GetGpuResources().GetBufferCache();
		if (buffers.HasGpuDirtyBytes(vaddr, size)) {
			// KYTY_GUEST_READ_EXACT: the command processor's own read of GPU-written bytes whose
			// write is older than the one their page waits for. The caller wants the value, so
			// no instruction has to be decoded.
			if (GuestReadExact::Active() && size <= Graphics::BufferCache::ExactReadMaxBytes &&
			    GetGpuResources().ReadExact(vaddr, data, size, 0,
			                                Common::FrameTrace::SourceCpRead)) [[unlikely]] {
				return true;
			}
			const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceCpRead);
			buffers.ReadMemory(vaddr, size);
		}
	}
	return TryReadBacking(vaddr, data, size);
}

void ReadGuestMemory(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size) ||
	    !Graphics::GuestGpu::IsGpuThread() ||
	    !GetGpuResources().GetBufferCache().IsRegionGpuModified(vaddr, size) ||
	    GetGpuResources().GetTextureCache().WriteBackTick(vaddr, size) != 0 ||
	    !TryReadBufferBacking(vaddr, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	}
}

uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size, bool span_holes) {
	// Backed pages lie in committed ranges, so a fully backed buffer needs no range walk. Up to
	// 16 MiB (1024 pages) the page walk costs about as much as the locked range walk.
	if (size <= (uint64_t {1} << 24u) && g_guest_address_space->IsBacked(vaddr, size)) {
		return size;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       clamped_size = g_virtual_ranges->ClampRangeSize(vaddr, size, span_holes);
	state.unlock();
	if (clamped_size == 0) {
		EXIT("Memory: attempted to access invalid address 0x%016" PRIx64 " with size 0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	return clamped_size;
}

void WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TryWriteBacking(vaddr, data, size)) {
		EXIT("Memory: required direct-backing write failed, addr=0x%016" PRIx64
		     " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
}

void InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	(void)GetGpuResources().InvalidateMemory(vaddr, size);
}

void InstallGpuResources(Graphics::RenderContext* resources) noexcept {
	EXIT_IF(resources != nullptr && g_gpu_resources != nullptr);
	g_gpu_resources = resources;
}

bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr,
                    uint64_t fault_rip) noexcept {
	// KYTY_FLIP_STATS: handled faults and their handler time, by thread class and access.
	if (Common::FlipStats::Collecting()) [[unlikely]] {
		const auto start   = Common::Tsc::Ticks();
		const bool handled = g_gpu_resources != nullptr &&
		                     g_gpu_resources->HandleFault(access, fault_vaddr, fault_rip);
		if (handled) {
			Common::FlipStats::NoteFault(access == Graphics::PageFaultAccess::Write,
			                             Common::Tsc::Ticks() - start);
		}
		return handled;
	}
	return g_gpu_resources != nullptr &&
	       g_gpu_resources->HandleFault(access, fault_vaddr, fault_rip);
}

bool TryReadGpuCleanBytes(uint64_t vaddr, void* data, uint64_t size) noexcept {
	return g_gpu_resources != nullptr && g_gpu_resources->ReadCleanBytes(vaddr, data, size);
}

namespace GuestReadExact {

Mode ParseMode(const char* text) noexcept {
	if (text == nullptr || *text == '\0' || std::strcmp(text, "0") == 0) {
		return Mode::Off;
	}
	if (std::strcmp(text, "1") == 0) {
		return Mode::On;
	}
	if (std::strcmp(text, "verify") == 0) {
		return Mode::Verify;
	}
	if (std::strcmp(text, "ab") == 0) {
		return Mode::Ab;
	}
	std::printf("KYTY_GUEST_READ_EXACT=%s is not one of 0, 1, verify, ab: off\n", text);
	return Mode::Off;
}

std::atomic<Mode> g_mode {ParseMode(std::getenv("KYTY_GUEST_READ_EXACT"))};

} // namespace GuestReadExact

bool ReadGpuExact(uint64_t vaddr, void* data, uint64_t size, uint64_t fault_rip,
                  uint8_t source) noexcept {
	return g_gpu_resources != nullptr &&
	       g_gpu_resources->ReadExact(vaddr, data, size, fault_rip, source);
}

void NoteGpuExactUndecodable(uint64_t fault_vaddr, uint64_t fault_rip, bool store) noexcept {
	if (g_gpu_resources != nullptr) {
		g_gpu_resources->NoteExactUndecodable(fault_vaddr, fault_rip, store);
	}
}

bool WriteGpuExact(uint64_t vaddr, const void* data, uint64_t size, uint64_t fault_rip,
                   bool* verify_native) noexcept {
	return g_gpu_resources != nullptr &&
	       g_gpu_resources->WriteExact(vaddr, data, size, fault_rip, verify_native);
}

bool IsGpuWrittenPageHint(uint64_t vaddr) noexcept {
	return g_gpu_resources != nullptr && g_gpu_resources->IsGpuWrittenPageHint(vaddr);
}

static std::atomic<uint64_t> g_exact_native_stores_compared {0};

uint64_t GpuExactNativeStoresCompared() noexcept {
	return g_exact_native_stores_compared.load(std::memory_order_relaxed);
}

void VerifyGpuExactStore(uint64_t vaddr, const uint8_t* predicted, const uint8_t* stored,
                         uint64_t size, uint64_t expected_rip, uint64_t rip, bool matches) noexcept {
	if (matches) {
		// Counted only: this runs inside the exception handler of a guest thread, on its stack.
		// The GPU thread's verify lines carry the count.
		g_exact_native_stores_compared.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	char predicted_text[65] = "";
	char stored_text[65]    = "";
	for (uint64_t i = 0; i < size && i < 32; i++) {
		std::snprintf(predicted_text + 2 * i, 3, "%02x", static_cast<unsigned>(predicted[i]));
		std::snprintf(stored_text + 2 * i, 3, "%02x", static_cast<unsigned>(stored[i]));
	}
	std::printf("guest-read-exact: verify store difference addr=0x%" PRIx64 " size=%" PRIu64
	            " predicted=%s native=%s expected_rip=0x%" PRIx64 " rip=0x%" PRIx64
	            " (bytes in memory order; compared after the instruction ran natively)\n",
	            vaddr, size, predicted_text, stored_text, expected_rip, rip);
	std::fflush(stdout);
	EXIT("guest-read-exact: the decoded store and the native store differ\n");
}

bool GpuWriteInFlightAt(uint64_t vaddr) noexcept {
	return g_gpu_resources == nullptr || !Graphics::GuestGpu::IsGpuThread() ||
	       g_gpu_resources->GetBufferCache().HasInFlightWriteAt(vaddr);
}

GpuExactRead TryReadGpuExactDword(uint64_t vaddr, uint32_t& value, GpuExactMode mode,
                                  GpuExactInfo* info) noexcept {
	return g_gpu_resources != nullptr ? g_gpu_resources->ReadExactDword(vaddr, value, mode, info)
	                                  : GpuExactRead::NotGpuThread;
}

void TraceGpuDirtyRead(const char* what, uint64_t vaddr) noexcept {
	if (g_gpu_resources != nullptr) {
		g_gpu_resources->TraceDirtyRead(what, vaddr);
	}
}

bool SrtDirtyStatsEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SRT_DIRTY_STATS");
		return value != nullptr && *value == '1';
	}();
	return enabled;
}

SrtDirtyCover SrtDirtyCoverAt(uint64_t vaddr) noexcept {
	SrtDirtyCover cover;
	if (g_gpu_resources == nullptr) {
		return cover;
	}
	const auto write = g_gpu_resources->GetBufferCache().NewestCoveringWrite(vaddr);
	if (write.end == 0) {
		return cover;
	}
	cover.found  = true;
	cover.size   = write.end - write.begin;
	cover.offset = vaddr - write.begin;
	cover.writer = write.writer;
	cover.in_flight =
	    write.tick > g_gpu_resources->GetCommandScheduler().GetMasterSemaphore().KnownGpuTick();
	return cover;
}

void NoteSrtDirtyRead(const SrtDirtyCover& cover, const SrtDirtyRead& read) noexcept {
	struct Entry {
		uint64_t n = 0, changed = 0, unchanged = 0, waited = 0;
		int64_t  wait_ns    = 0;
		uint64_t min_offset = UINT64_MAX, max_offset = 0;
		uint64_t sample_address = 0;
		uint32_t sample_before = 0, sample_after = 0;
	};
	const bool    known_before = read.known_before;
	const bool    changed      = read.before != read.after;
	const int64_t wait_ns      = read.wait_ns;
	// Writer shader, bit width of the covering write's size (0 = no recorded write), in flight,
	// reader (walker) shader.
	using Key = std::tuple<uint64_t, uint32_t, bool, uint64_t>;
	static std::mutex           mutex;
	static std::map<Key, Entry> entries;
	static Entry                total;
	static int64_t              window_start = 0;
	const int64_t               now          = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
	std::lock_guard lock(mutex);
	if (window_start == 0) {
		window_start = now;
	}
	const uint32_t bucket = cover.found ? static_cast<uint32_t>(std::bit_width(cover.size)) : 0u;
	auto&          entry  = entries[Key {cover.writer, bucket, cover.in_flight, read.reader}];
	entry.sample_address  = read.address;
	entry.sample_before   = read.before;
	entry.sample_after    = read.after;
	for (auto* e: {&entry, &total}) {
		e->n++;
		if (known_before) {
			(changed ? e->changed : e->unchanged)++;
		}
		e->waited += wait_ns > 20000 ? 1 : 0;
		e->wait_ns += wait_ns;
		if (cover.found) {
			e->min_offset = std::min(e->min_offset, cover.offset);
			e->max_offset = std::max(e->max_offset, cover.offset);
		}
	}
	if (now - window_start < 5'000'000'000) {
		return;
	}
	const double s = static_cast<double>(now - window_start) / 1e9;
	const double n = static_cast<double>(std::max<uint64_t>(total.n, 1));
	std::printf("srt-dirty: %.1fs reads/s=%.1f changed=%.0f%% unchanged=%.0f%% waited/s=%.1f "
	            "wait_ms/s=%.2f\n",
	            s, static_cast<double>(total.n) / s, 100.0 * static_cast<double>(total.changed) / n,
	            100.0 * static_cast<double>(total.unchanged) / n,
	            static_cast<double>(total.waited) / s, static_cast<double>(total.wait_ns) / 1e6 / s);
	std::vector<std::pair<Key, Entry>> sorted(entries.begin(), entries.end());
	std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
		return a.second.wait_ns != b.second.wait_ns ? a.second.wait_ns > b.second.wait_ns
		                                            : a.second.n > b.second.n;
	});
	for (size_t i = 0; i < sorted.size() && i < 16; i++) {
		const auto& [key, e] = sorted[i];
		std::printf("srt-dirty:   writer %016" PRIx64 " size<2^%u %s n/s=%.1f changed=%" PRIu64
		            " unchanged=%" PRIu64 " waited/s=%.1f wait_ms/s=%.2f offsets 0x%" PRIx64
		            "-0x%" PRIx64 " reader %016" PRIx64 " sample @0x%" PRIx64 " %08x->%08x\n",
		            std::get<0>(key), std::get<1>(key), std::get<2>(key) ? "in-flight" : "done",
		            static_cast<double>(e.n) / s, e.changed, e.unchanged,
		            static_cast<double>(e.waited) / s, static_cast<double>(e.wait_ns) / 1e6 / s,
		            e.min_offset == UINT64_MAX ? 0 : e.min_offset, e.max_offset, std::get<3>(key),
		            e.sample_address, e.sample_before, e.sample_after);
	}
	std::fflush(stdout);
	entries.clear();
	total        = {};
	window_start = now;
}

struct PrtAperture {
	uint64_t address = 0;
	uint64_t size    = 0;
};

constexpr int      PRT_APERTURE_MAX_INDEX = 2;
constexpr uint64_t PRT_PAGE_SIZE          = 0x4000;
constexpr uint64_t PRT_APERTURE_START     = 0x0f00000000ull;
constexpr uint64_t PRT_APERTURE_END       = 0xfc00000000ull;

static std::array<PrtAperture, PRT_APERTURE_MAX_INDEX + 1> g_prt_apertures {};

bool TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->CopySparseMemory<false>(vaddr, data, size);
}

bool CopySparseMemory(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->CopySparseMemory<true>(vaddr, data, size);
}

static bool SelfTestSub64SharedPlaceholderAlias() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	constexpr uint64_t PageSize    = 0x4000;
	const auto         granularity = g_guest_address_space->GetGranularity();
	if (granularity < PageSize * 2u) {
		LOGF_COLOR(
		    Log::Color::Yellow,
		    "\t direct-memory sub-64K placeholder self-test skipped: granularity too small\n");
		return true;
	}

	const auto base = FindGuestFreeRange(0, granularity, granularity);
	if (base == 0) {
		LOGF_COLOR(Log::Color::Red,
		           "\t direct-memory sub-64K placeholder self-test: reserve unavailable\n");
		return false;
	}

	const auto alias          = base + PageSize;
	bool       ok             = false;
	auto       failure_reason = GuestBackingStore::FailureReason::None;
	if (g_guest_address_space->MapBacking(alias, PageSize, PageSize, VirtualMemory::Mode::ReadWrite,
	                                      &failure_reason)) {
		auto* ptr = reinterpret_cast<uint64_t*>(alias);
		*ptr      = 0x4b59545953553634ull; // "KYTYSU64"
		ok        = (*ptr == 0x4b59545953553634ull);
		std::memset(ptr, 0, PageSize);

		ok = g_guest_address_space->UnmapBacking(alias, PageSize) && ok;
	}

	LOGF_COLOR(
	    ok ? Log::Color::Green : Log::Color::Red,
	    "\t direct-memory sub-64K placeholder self-test: %s%s%s\n", ok ? "ok" : "failed",
	    ok ? "" : ", reason = ", ok ? "" : GuestBackingStore::GetFailureReasonName(failure_reason));
	return ok;
#else
	return true;
#endif
}

static int ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size,
                                        VirtualRangeType type = VirtualRangeType::Reserved);

void Initialize() {
	const auto params = Loader::SystemContentGetMemoryParams();
	if (params.flexible_size != 0) {
		g_flexible_memory_size = params.flexible_size;
	}
	g_cpu_table_memory = std::max(params.cpu_table_memory, INCLUDED_TABLE_MEMORY);
	g_gpu_table_memory = std::max(params.gpu_table_memory, INCLUDED_TABLE_MEMORY);

	const auto table_overhead = g_cpu_table_memory + g_gpu_table_memory +
	                            std::max(params.amm_table_memory, INCLUDED_TABLE_MEMORY) -
	                            3 * INCLUDED_TABLE_MEMORY;
	const auto memory_budget = GUEST_MEMORY_BUDGET +
	                           (Loader::SystemContentIsTrinityMode() ? 1216ull * 1024ull * 1024ull : 0);
	EXIT_IF(g_flexible_memory_size + table_overhead >= memory_budget - RESERVED_CACHE_SIZE);
	g_guest_memory_size = memory_budget - RESERVED_CACHE_SIZE - table_overhead;
	LOGF("\t flexible memory size = %" PRIu64 " MiB, direct memory size = %" PRIu64 " MiB\n",
	     g_flexible_memory_size / (1024ull * 1024ull),
	     (g_guest_memory_size - g_flexible_memory_size) / (1024ull * 1024ull));

	g_guest_address_space = std::make_unique<GuestAddressSpace>(PhysicalMemory::TotalSize());
	g_physical_memory     = std::make_unique<PhysicalMemory>();
	g_flexible_memory     = std::make_unique<FlexibleMemory>();
	g_pooled_memory       = std::make_unique<PooledMemory>();
	g_virtual_ranges      = std::make_unique<VirtualRanges>();
	EXIT_IF(!g_guest_address_space->SelfTest());
	EXIT_IF(!SelfTestSub64SharedPlaceholderAlias());
}

void Shutdown() {
	g_pooled_memory.reset();
	g_flexible_memory.reset();
	g_physical_memory.reset();
	g_virtual_ranges.reset();
	g_guest_address_space.reset();
}

struct AlignedPos {
	uint64_t value = 0;
	bool     valid = false;
};

static constexpr AlignedPos GetAlignedPos(uint64_t pos, size_t alignment) {
	if (alignment == 0) {
		return {pos, true};
	}

	const auto remainder = pos % alignment;
	const auto increment = (remainder != 0 ? alignment - remainder : 0);
	if (increment > UINT64_MAX - pos) {
		return {};
	}

	return {pos + increment, true};
}

static_assert(!GetAlignedPos(UINT64_MAX - 1, 4).valid);

void RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func) {
	EXIT_IF(g_alloc_callback != nullptr || g_free_callback != nullptr);
	EXIT_IF(alloc_func == nullptr || free_func == nullptr);

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	g_alloc_callback = alloc_func;
	g_free_callback  = free_func;

	for (const auto& [vaddr, mapping]: g_physical_memory->GetMappings()) {
		g_alloc_callback(vaddr, mapping.size);
	}
	for (const auto& [_, block]: g_flexible_memory->GetMappings()) {
		g_alloc_callback(block.vaddr, block.size);
	}

	for (const auto& [_, mapping]: g_pooled_memory->GetMappings()) {
		g_alloc_callback(mapping.vaddr, mapping.size);
	}
}

bool PhysicalMemory::Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
                           uint64_t* phys_addr_out, int memory_type, AllocationKind kind) {
	if (phys_addr_out == nullptr) {
		return false;
	}

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) {
		range--;
	}
	for (; range != m_free.end() && range->first < search_end; ++range) {
		const auto range_end   = std::min<uint64_t>(range->first + range->second, search_end);
		const auto lower_bound = std::max(range->first, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (!aligned.valid || free_pos < lower_bound || free_pos > range_end ||
		    len > range_end - free_pos) {
			continue;
		}

		AllocatedBlock b {};
		b.size           = len;
		b.start_addr     = free_pos;
		b.memory_type    = memory_type;
		b.kind           = kind;

		RemoveFreeRange(m_free, free_pos, len);
		EXIT_IF(!m_physical.emplace(b.start_addr, b).second);
		if (kind == AllocationKind::Automatic) {
			AddFreeRange(m_automatic_free, free_pos, len);
		}

		*phys_addr_out = free_pos;
		return true;
	}

	return false;
}

bool PhysicalMemory::Available(uint64_t search_start, uint64_t search_end, size_t alignment,
                               uint64_t* phys_addr_out, uint64_t* size_out) {
	if (phys_addr_out == nullptr || size_out == nullptr) {
		return false;
	}

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	uint64_t best_addr = 0;
	uint64_t best_size = 0;

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) --range;
	for (; range != m_free.end(); ++range) {
		const auto [range_start, range_size] = *range;
		if (range_start >= search_end) {
			break;
		}
		const auto range_end   = std::min<uint64_t>(range_start + range_size, search_end);
		const auto lower_bound = std::max(range_start, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (aligned.valid && free_pos >= lower_bound && free_pos < range_end &&
		    range_end - free_pos > best_size) {
			best_addr = free_pos;
			best_size = range_end - free_pos;
		}
	}

	if (best_size == 0) {
		return false;
	}

	*phys_addr_out = best_addr;
	*size_out      = best_size;
	return true;
}

bool PhysicalMemory::ReserveAutomatic(uint64_t size, PhysicalRanges* ranges) {
	for (const auto& [start, available]: m_automatic_free) {
		const auto length = std::min(size, available);
		ranges->emplace_back(start, length);
		size -= length;
		if (size == 0) {
			for (const auto& [offset, length]: *ranges) {
				RemoveFreeRange(m_automatic_free, offset, length);
			}
			return true;
		}
	}
	ranges->clear();
	return false;
}

void PhysicalMemory::RestoreAutomatic(const PhysicalRanges& ranges) {
	for (const auto& [start, size]: ranges) {
		AddFreeRange(m_automatic_free, start, size);
	}
}

void PhysicalMemory::ReclaimAutomatic(uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       owner = m_physical.upper_bound(start);
	if (owner != m_physical.begin()) {
		--owner;
	}
	bool automatic = false;
	for (; owner != m_physical.end() && owner->first < end; ++owner) {
		const auto& block = owner->second;
		if (block.kind != AllocationKind::Automatic || block.start_addr + block.size <= start) {
			continue;
		}
		const auto first = std::max(start, block.start_addr);
		const auto last  = std::min(end, block.start_addr + block.size);
		AddFreeRange(m_automatic_free, first, last - first);
		automatic = true;
	}
	if (automatic) {
		for (const auto& [vaddr, mapping]: m_mappings) {
			const auto first = std::max(start, mapping.start_addr);
			const auto last  = std::min(end, mapping.start_addr + mapping.size);
			if (first < last) {
				RemoveFreeRange(m_automatic_free, first, last - first);
			}
		}
	}
}

bool PhysicalMemory::Release(uint64_t start, size_t len) {
	auto next = m_physical.upper_bound(start);
	if (next == m_physical.begin()) {
		return false;
	}
	auto       it    = std::prev(next);
	const auto block = it->second;
	if (len == 0 || block.kind == AllocationKind::Pooled || start < block.start_addr ||
	    start >= block.start_addr + block.size || len > block.start_addr + block.size - start) {
		return false;
	}

	if (block.kind == AllocationKind::Automatic) {
		RemoveFreeRange(m_automatic_free, start, len);
	}
	if (block.start_addr < start) {
		it->second.size = start - block.start_addr;
	} else {
		m_physical.erase(it);
	}
	if (start + len < block.start_addr + block.size) {
		auto right       = block;
		right.start_addr = start + len;
		right.size       = block.start_addr + block.size - right.start_addr;
		m_physical.emplace(right.start_addr, right);
	}
	AddFreeRange(m_free, start, len);
	DeadCensusRelease(start, len); // KYTY_UNMAP_DEAD_CENSUS.
	UnmapDeferRelease(start, len); // KYTY_UNMAP_DEFER: what is pending of it is dropped.
	return true;
}

bool PhysicalMemory::Map(uint64_t vaddr, uint64_t phys_addr, size_t len) {
	if (vaddr == 0 || len == 0 || UINT64_MAX - vaddr < len || !CanMapDirect(phys_addr, len)) {
		return false;
	}
	auto next = m_mappings.lower_bound(vaddr);
	if ((next != m_mappings.end() && next->first < vaddr + len) ||
	    (next != m_mappings.begin() &&
	     std::prev(next)->first + std::prev(next)->second.size > vaddr)) {
		return false;
	}

	UnmapDeferMapped(vaddr, phys_addr, len); // KYTY_UNMAP_DEFER: nothing of it may be pending.
	m_mappings.emplace_hint(next, vaddr, Mapping {phys_addr, len});
	RemoveFreeRange(m_automatic_free, phys_addr, len);
	DeadCensusMap(vaddr, phys_addr, len); // KYTY_UNMAP_DEAD_CENSUS.
	NoteDirectMapEvent(1, vaddr, phys_addr, len);
	for (const auto& [other_va, other]: m_mappings) {
		if (DirectMapDiagEnabled() && other_va != vaddr && other.start_addr < phys_addr + len &&
		    phys_addr < other.start_addr + other.size) {
			NoteDirectMapEvent(3, vaddr, phys_addr, len, other_va);
		}
	}
	return true;
}

bool PhysicalMemory::CanMapDirect(uint64_t phys_addr, size_t len) {
	return GetAllocatedSpan(phys_addr, len, false, nullptr);
}

bool PhysicalMemory::ReleasePoolExpansion(uint64_t phys_addr, size_t len) {
	const auto        it = m_physical.find(phys_addr);
	if (it == m_physical.end() || it->second.kind != AllocationKind::Pooled ||
	    it->second.size != len) {
		return false;
	}
	m_physical.erase(it);
	AddFreeRange(m_free, phys_addr, len);
	return true;
}

bool PhysicalMemory::GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
                                      std::vector<AllocatedBlock>* blocks) {
	if (blocks != nullptr) {
		blocks->clear();
	}
	if (len == 0 || UINT64_MAX - phys_addr < len) {
		return false;
	}

	const auto        end     = phys_addr + len;
	auto              current = phys_addr;
	auto              block   = m_physical.upper_bound(phys_addr);
	if (block != m_physical.begin()) {
		--block;
	}
	for (; block != m_physical.end() && block->second.start_addr < end; ++block) {
		const auto block_end = block->second.start_addr + block->second.size;
		if (block_end <= current) {
			continue;
		}
		if (block->second.kind == AllocationKind::Pooled ||
		    (!skip_gaps && current < block->second.start_addr)) {
			return false;
		}
		auto part       = block->second;
		part.start_addr = std::max(current, part.start_addr);
		current         = std::min(end, block_end);
		part.size       = current - part.start_addr;
		if (blocks != nullptr) {
			blocks->push_back(part);
		}
	}
	return skip_gaps || current == end;
}

// Return the first mapping beginning at or after vaddr, splitting a containing interval.
std::map<uint64_t, PhysicalMemory::Mapping>::iterator PhysicalMemory::SplitMapping(uint64_t vaddr) {
	auto next = m_mappings.lower_bound(vaddr);
	if (next != m_mappings.end() && next->first == vaddr) {
		return next;
	}
	if (next != m_mappings.begin()) {
		auto       previous = std::prev(next);
		const auto offset   = vaddr - previous->first;
		if (offset < previous->second.size) {
			const Mapping right {previous->second.start_addr + offset,
			                     previous->second.size - offset};
			next                  = m_mappings.emplace_hint(next, vaddr, right);
			previous->second.size = offset;
		}
	}
	return next;
}

bool PhysicalMemory::Unmap(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first != m_mappings.begin()) {
		--first;
	}
	// Validate the complete span before changing any ownership records.
	auto current = vaddr;
	for (auto it = first; current < end; ++it) {
		if (it == m_mappings.end() || it->first > current ||
		    current >= it->first + it->second.size) {
			return false;
		}
		current = std::min(end, it->first + it->second.size);
	}
	const auto last = SplitMapping(end);
	first           = SplitMapping(vaddr);
	NoteDirectMapEvent(2, vaddr, first != m_mappings.end() ? first->second.start_addr : 0, size);
	while (first != last) {
		const auto removed = first->second;
		first              = m_mappings.erase(first);
		ReclaimAutomatic(removed.start_addr, removed.size);
	}
	return true;
}

bool PhysicalMemory::Find(uint64_t phys_addr, AllocatedBlock* out) {
	EXIT_IF(out == nullptr);

	auto following = m_physical.upper_bound(phys_addr);
	if (following != m_physical.begin()) {
		const auto& block = std::prev(following)->second;
		if (phys_addr < block.start_addr + block.size) {
			*out = block;
			return true;
		}
	}

	return false;
}

std::vector<VirtualRanges::Range> PhysicalMemory::FindMappings(uint64_t phys_addr, size_t len) {
	std::vector<VirtualRanges::Range> mappings;
	std::vector<VirtualRanges::Range> parts;
	for (const auto& [vaddr, mapping]: m_mappings) {
		if (!VirtualRangesOverlap(phys_addr, len, mapping.start_addr, mapping.size)) {
			continue;
		}
		const auto overlap_start = std::max(phys_addr, mapping.start_addr);
		const auto overlap_end   = std::min(phys_addr + len, mapping.start_addr + mapping.size);
		EXIT_IF(!g_virtual_ranges->QuerySpan(vaddr + overlap_start - mapping.start_addr,
		                                     overlap_end - overlap_start, &parts));
		for (const auto& part: parts) {
			EXIT_IF(part.type != VirtualRangeType::Direct);
			mappings.push_back(part);
		}
	}
	return mappings;
}

// KYTY_UNMAP_DEFER (memory.h): the books of the deferral, which physical ranges hold bytes that
// are still only in the buffer cache's buffers. Kernel calls change them under the memory
// operation lock. The GPU thread registers inside the unmap command (the unmapping thread waits
// for it and holds that lock) and publishes later, when the lock may be anyone's: the mutex here
// makes a publication and a release exclusive, so nothing is ever written into released memory.
// It is a leaf lock; no graphics call is made under it.
namespace {
constexpr uint64_t DeferPage        = 0x4000;
constexpr uint32_t DeferFillPattern = 0xDEFE22EDu;
constexpr size_t   DeferReasons     = static_cast<size_t>(UnmapDeferReason::Count);

struct DeferTag {
	uint64_t id    = 0;
	uint64_t delta = 0; // Guest address minus physical offset (wraps); constant over a range.
};
struct DeferRecord {
	uint64_t vaddr = 0, size = 0; // The unmapped range.
	// What is still pending, by guest address: begin -> (end, guest address - physical offset).
	std::map<uint64_t, std::pair<uint64_t, uint64_t>> parts;
	uint64_t bytes = 0, pending = 0;
	int64_t  unmap_ns = 0;
	// verify: the unmap published. opened: being read, its alias pages are accessible.
	// compared: the comparison ahead of a release was made.
	bool verify = false, opened = false, compared = false;
};
struct DeferSums {
	uint64_t offers = 0, aliased = 0, not_direct = 0, records = 0, bytes = 0;
	uint64_t dropped = 0, dropped_bytes = 0, partial = 0, unverified = 0, abandoned = 0;
	uint64_t resolved[DeferReasons] {};
	uint64_t published_bytes = 0, verified = 0, verified_bytes = 0, fills = 0, fill_bytes = 0;
	// From the unmap to the release that ended the record: < 100 us, < 1 ms, < 10 ms, < 100 ms,
	// more.
	uint64_t drop_delay[5] {};
};
struct DeferState {
	std::mutex mutex;
	// Pending physical ranges: begin -> (end, record and address delta). No two overlap.
	std::map<uint64_t, std::pair<uint64_t, DeferTag>> pending;
	std::unordered_map<uint64_t, DeferRecord>         records;
	DeferSums                                         window, total;
	uint64_t pending_bytes = 0, peak_pending_bytes = 0, protect_calls = 0;
	bool     events = false, handler = false;
	std::chrono::steady_clock::time_point printed = std::chrono::steady_clock::now();
};
DeferState& GetDeferState() {
	static DeferState state;
	return state;
}

template <typename Change>
void DeferCount(DeferState& state, Change&& change) {
	change(state.window);
	change(state.total);
	state.events = true;
}

uint8_t* DeferAlias() noexcept {
	return reinterpret_cast<uint8_t*>(g_guest_address_space->GetBackingBase());
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// verify: nothing but the protection below makes a page of the backing alias inaccessible, so an
// access violation inside the alias is an emulator access to the page of a pending range.
LONG CALLBACK DeferProtectHandler(EXCEPTION_POINTERS* info) {
	const auto* record = info->ExceptionRecord;
	if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record->NumberParameters < 2 ||
	    g_guest_address_space == nullptr) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const auto address = static_cast<uint64_t>(record->ExceptionInformation[1]);
	const auto base    = g_guest_address_space->GetBackingBase();
	if (address < base || address - base >= g_guest_address_space->GetBackingSize()) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const auto image = reinterpret_cast<uint64_t>(GetModuleHandleW(nullptr));
	EXIT("unmap-defer-verify: UNSAFE: the emulator %s the backing of a pending range before its "
	     "resolution: physical offset 0x%016" PRIx64 ", instruction +0x%" PRIx64 "\n",
	     record->ExceptionInformation[0] == 1 ? "wrote" : "read", address - base,
	     reinterpret_cast<uint64_t>(record->ExceptionAddress) - image);
	return EXCEPTION_CONTINUE_SEARCH;
}
#endif

void DeferSetAccess(DeferState& state, uint64_t begin, uint64_t end, bool accessible) {
	if (begin >= end) {
		return;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	DWORD previous = 0;
	if (VirtualProtect(DeferAlias() + begin, end - begin,
	                   accessible ? PAGE_READWRITE : PAGE_NOACCESS, &previous) == 0) {
		EXIT("unmap-defer-verify: the backing alias could not be protected at 0x%016" PRIx64
		     "+0x%" PRIx64 ": 0x%08" PRIx32 "\n",
		     begin, end - begin, static_cast<uint32_t>(GetLastError()));
	}
	state.protect_calls++;
#else
	(void)state;
	(void)accessible;
#endif
}

// verify with protection: the alias pages over [begin, end) are no-access exactly where a pending
// range of a record that is not being read lies in them. Records do not share a page: an unmapped
// range and the direct mappings behind it are whole pages.
void DeferReprotect(DeferState& state, uint64_t begin, uint64_t end) {
	if (!g_unmap_defer_protect.load(std::memory_order_relaxed) || begin >= end) {
		return;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (!state.handler) {
		state.handler = true;
		AddVectoredExceptionHandler(1, DeferProtectHandler);
	}
#endif
	begin   = begin & ~(DeferPage - 1);
	end     = (end + DeferPage - 1) & ~(DeferPage - 1);
	auto it = state.pending.upper_bound(begin);
	if (it != state.pending.begin() && std::prev(it)->second.first > begin) {
		--it;
	}
	uint64_t cursor = begin;
	for (; it != state.pending.end() && it->first < end && cursor < end; ++it) {
		const auto record = state.records.find(it->second.second.id);
		if (record == state.records.end() || record->second.opened) {
			continue;
		}
		const auto first = std::max(cursor, it->first & ~(DeferPage - 1));
		const auto last  = std::min(end, (it->second.first + DeferPage - 1) & ~(DeferPage - 1));
		if (first >= last) {
			continue;
		}
		DeferSetAccess(state, cursor, first, true);
		DeferSetAccess(state, first, last, false);
		cursor = last;
	}
	DeferSetAccess(state, cursor, end, true);
}

// verify,fill: the dword 0xDEFE22ED at the multiples of four of the physical offset.
void DeferFill(uint64_t begin, uint64_t end) {
	static const auto block = [] {
		std::array<uint8_t, 4096> bytes {};
		for (size_t i = 0; i < bytes.size(); i++) {
			bytes[i] = static_cast<uint8_t>(DeferFillPattern >> (8u * (i & 3u)));
		}
		return bytes;
	}();
	auto* alias = DeferAlias();
	for (auto at = begin; at < end;) {
		const auto phase = at & (block.size() - 1);
		const auto count = std::min<uint64_t>(end - at, block.size() - phase);
		std::memcpy(alias + at, block.data() + phase, count);
		at += count;
	}
}

void DeferStorePending(DeferState& state) {
	g_unmap_defer_pending.store(state.pending.size(), std::memory_order_relaxed);
}

enum class DeferEnd : uint8_t { Release, Resolved, Abandoned };

// Takes [begin, end) of the physical ranges out of the books: a release drops it, a resolution by
// the buffer cache has published or compared it. The lock is held.
void DeferTake(DeferState& state, uint64_t begin, uint64_t end, DeferEnd how) {
	using Common::DebugCounters::Counter;
	const bool release = how == DeferEnd::Release;
	const auto now     = DeadCensusNowNs();
	std::vector<std::pair<uint64_t, uint64_t>> taken;
	DeadCensusCut(state.pending, begin, end, [&](uint64_t first, uint64_t last, DeferTag tag) {
		taken.emplace_back(first, last);
		const auto bytes = last - first;
		state.pending_bytes -= bytes;
		const auto found = state.records.find(tag.id);
		if (found == state.records.end()) {
			return;
		}
		auto& record = found->second;
		DeadCensusCut(record.parts, first + tag.delta, last + tag.delta,
		              [](uint64_t, uint64_t, uint64_t) {});
		record.pending -= bytes;
		if (release) {
			DeferCount(state, [&](DeferSums& sums) {
				sums.dropped_bytes += bytes;
				sums.partial += record.pending != 0 ? 1 : 0;
			});
			Common::DebugCounters::Add(Counter::UnmapDeferDroppedBytes, bytes);
		}
		if (record.pending != 0) {
			return;
		}
		if (release) {
			const auto after  = now - record.unmap_ns;
			const int  bucket = after < 100'000       ? 0
			                    : after < 1'000'000   ? 1
			                    : after < 10'000'000  ? 2
			                    : after < 100'000'000 ? 3
			                                          : 4;
			const bool unverified = record.verify && !record.compared;
			DeferCount(state, [&](DeferSums& sums) {
				sums.dropped++;
				sums.drop_delay[bucket]++;
				sums.unverified += unverified ? 1 : 0;
			});
			Common::DebugCounters::Add(Counter::UnmapDeferDropped);
		}
		state.records.erase(found);
		g_unmap_defer_generation.fetch_add(1, std::memory_order_relaxed);
	});
	for (const auto& [first, last]: taken) {
		DeferReprotect(state, first, last);
	}
	if (release && g_unmap_defer_fill.load(std::memory_order_relaxed)) {
		for (const auto& [first, last]: taken) {
			DeferFill(first, last);
			DeferCount(state, [&](DeferSums& sums) {
				sums.fills++;
				sums.fill_bytes += last - first;
			});
		}
	}
	DeferStorePending(state);
}

// The records with a pending range inside [phys, phys + len). The lock is held.
std::vector<uint64_t> DeferRecordsIn(DeferState& state, uint64_t phys, uint64_t len,
                                     bool uncompared_only) {
	std::vector<uint64_t> ids;
	const auto            end = phys + len;
	auto                  it  = state.pending.upper_bound(phys);
	if (it != state.pending.begin() && std::prev(it)->second.first > phys) {
		--it;
	}
	for (; it != state.pending.end() && it->first < end; ++it) {
		const auto id = it->second.second.id;
		if (std::find(ids.begin(), ids.end(), id) != ids.end()) {
			continue;
		}
		if (uncompared_only) {
			const auto record = state.records.find(id);
			if (record == state.records.end() || !record->second.verify ||
			    record->second.compared) {
				continue;
			}
		}
		ids.push_back(id);
	}
	return ids;
}

// The parts of a record's pending bytes inside the guest range: visit(guest address, physical
// offset, size). The lock is held.
template <typename Visit>
void DeferForEachPart(const DeferRecord& record, uint64_t vaddr, uint64_t size, Visit&& visit) {
	const auto end = vaddr + size;
	auto       it  = record.parts.upper_bound(vaddr);
	if (it != record.parts.begin() && std::prev(it)->second.first > vaddr) {
		--it;
	}
	for (; it != record.parts.end() && it->first < end; ++it) {
		const auto first = std::max(it->first, vaddr);
		const auto last  = std::min(it->second.first, end);
		if (first < last) {
			visit(first, first - it->second.second, last - first);
		}
	}
}

void DeferResolveOnGpu(std::span<const uint64_t> ids, UnmapDeferReason reason) {
	if (!ids.empty() && g_gpu_resources != nullptr) {
		GetGpuResources().ResolveDeferredUnmaps(ids, reason);
	}
}
} // namespace

static bool UnmapDeferMakeOffer(UnmapDeferOffer& offer, uint64_t vaddr, uint64_t size) {
	const auto mode = GetUnmapDeferMode();
	if (g_physical_memory == nullptr || g_guest_address_space == nullptr ||
	    mode == UnmapDeferMode::Off ||
	    (mode == UnmapDeferMode::Ab &&
	     !Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE))) {
		return false;
	}
	const auto  end      = vaddr + size;
	const auto& mappings = g_physical_memory->GetMappings();
	auto        it       = mappings.upper_bound(vaddr);
	if (it != mappings.begin()) {
		--it;
	}
	for (; it != mappings.end() && it->first < end; ++it) {
		const auto first = std::max(it->first, vaddr);
		const auto last  = std::min(it->first + it->second.size, end);
		if (first < last) {
			offer.pieces.push_back(
			    {first, it->second.start_addr + (first - it->first), last - first});
		}
	}
	if (offer.pieces.empty()) {
		return false; // No direct memory behind the range.
	}
	// Only plain direct allocations: their memory comes back through sceKernelReleaseDirectMemory
	// alone. Automatic and pool memory is handed out again without a release.
	bool not_direct = false;
	for (const auto& piece: offer.pieces) {
		std::vector<PhysicalMemory::AllocatedBlock> blocks;
		if (!g_physical_memory->GetAllocatedSpan(piece.phys, piece.size, false, &blocks) ||
		    std::any_of(blocks.begin(), blocks.end(), [](const auto& block) {
			    return block.kind != PhysicalMemory::AllocationKind::Direct;
		    })) {
			not_direct = true;
			break;
		}
	}
	// Another mapping of the same pages that the unmap leaves alive keeps the bytes readable, and
	// two addresses of the range itself over the same pages would be two records of one range.
	bool aliased = false;
	if (!not_direct &&
	    (g_unmap_defer_faults.load(std::memory_order_relaxed) & UnmapDeferFaultAlias) == 0) {
		for (size_t i = 0; i < offer.pieces.size() && !aliased; i++) {
			const auto& piece = offer.pieces[i];
			for (const auto& [other_va, other]: mappings) {
				const auto first = std::max(piece.phys, other.start_addr);
				const auto last  = std::min(piece.phys + piece.size, other.start_addr + other.size);
				if (first < last &&
				    other_va + (first - other.start_addr) != piece.vaddr + (first - piece.phys)) {
					aliased = true;
					break;
				}
			}
		}
	}
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	DeferCount(state, [&](DeferSums& sums) {
		(not_direct ? sums.not_direct : aliased ? sums.aliased : sums.offers)++;
	});
	if (not_direct || aliased) {
		return false;
	}
	offer.id     = g_unmap_defer_next_id.fetch_add(1, std::memory_order_relaxed);
	offer.vaddr  = vaddr;
	offer.size   = size;
	offer.verify = mode == UnmapDeferMode::Verify;
	return true;
}

bool UnmapDeferCovers(const UnmapDeferOffer& offer, uint64_t vaddr, uint64_t size) noexcept {
	const auto end = vaddr + size;
	auto       at  = vaddr;
	for (const auto& piece: offer.pieces) { // In guest address order.
		if (piece.vaddr > at) {
			break;
		}
		at = std::max(at, piece.vaddr + piece.size);
		if (at >= end) {
			return true;
		}
	}
	return at >= end;
}

void UnmapDeferRegister(const UnmapDeferOffer& offer, uint64_t vaddr, uint64_t size) noexcept {
	using Common::DebugCounters::Counter;
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto [found, created] = state.records.try_emplace(offer.id);
	auto&      record           = found->second;
	if (created) {
		record.vaddr    = offer.vaddr;
		record.size     = offer.size;
		record.verify   = offer.verify;
		record.unmap_ns = DeadCensusNowNs();
		DeferCount(state, [](DeferSums& sums) { sums.records++; });
		Common::DebugCounters::Add(Counter::UnmapDefer);
	}
	const auto end    = vaddr + size;
	const auto faults = g_unmap_defer_faults.load(std::memory_order_relaxed);
	for (const auto& piece: offer.pieces) {
		const auto first = std::max(piece.vaddr, vaddr);
		const auto last  = std::min(piece.vaddr + piece.size, end);
		if (first >= last) {
			continue;
		}
		const auto bytes = last - first;
		// Tests: the offset a wrong piece table would give.
		const auto phys = piece.phys + (first - piece.vaddr) +
		                  ((faults & UnmapDeferFaultOffset) != 0 ? DeferPage : 0);
		// A pending range has no mapping, so no unmap can hold bytes of it again.
		const auto following = state.pending.upper_bound(phys);
		if ((following != state.pending.begin() && std::prev(following)->second.first > phys) ||
		    (following != state.pending.end() && following->first < phys + bytes)) {
			EXIT("unmap-defer%s: UNSAFE: an unmap of 0x%016" PRIx64 "+0x%" PRIx64
			     " holds GPU-written bytes of direct memory 0x%016" PRIx64 "+0x%" PRIx64
			     " that is pending already\n",
			     record.verify ? "-verify" : "", offer.vaddr, offer.size, phys, bytes);
		}
		state.pending.emplace(phys, std::pair {phys + bytes, DeferTag {offer.id, first - phys}});
		record.parts.emplace(first, std::pair {last, first - phys});
		record.bytes += bytes;
		record.pending += bytes;
		state.pending_bytes += bytes;
		state.peak_pending_bytes = std::max(state.peak_pending_bytes, state.pending_bytes);
		DeferCount(state, [&](DeferSums& sums) { sums.bytes += bytes; });
		Common::DebugCounters::Add(Counter::UnmapDeferBytes, bytes);
		DeferReprotect(state, phys, phys + bytes);
	}
	DeferStorePending(state);
}

bool UnmapDeferIsPending(uint64_t id) noexcept {
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	return state.records.contains(id);
}

void UnmapDeferOpen(uint64_t id) noexcept {
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto      found = state.records.find(id);
	if (found == state.records.end() || found->second.opened) {
		return;
	}
	found->second.opened = true;
	for (const auto& [begin, part]: found->second.parts) {
		DeferReprotect(state, begin - part.second, part.first - part.second);
	}
}

uint64_t UnmapDeferPublish(uint64_t id, uint64_t vaddr, const uint8_t* bytes,
                           uint64_t size) noexcept {
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto      found = state.records.find(id);
	if (found == state.records.end()) {
		return 0;
	}
	uint64_t written = 0;
	DeferForEachPart(found->second, vaddr, size, [&](uint64_t at, uint64_t phys, uint64_t count) {
		std::memcpy(DeferAlias() + phys, bytes + (at - vaddr), count);
		written += count;
	});
	DeferCount(state, [&](DeferSums& sums) { sums.published_bytes += written; });
	Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapDeferPublishedBytes, written);
	return written;
}

uint64_t UnmapDeferCompare(uint64_t id, uint64_t vaddr, const uint8_t* bytes, uint64_t size,
                           UnmapDeferReason reason) noexcept {
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto      found = state.records.find(id);
	if (found == state.records.end()) {
		return 0;
	}
	uint64_t    compared = 0;
	const auto& record   = found->second;
	DeferForEachPart(record, vaddr, size, [&](uint64_t at, uint64_t phys, uint64_t count) {
		const auto* backing = DeferAlias() + phys;
		const auto* buffer  = bytes + (at - vaddr);
		if (std::memcmp(backing, buffer, count) != 0) [[unlikely]] {
			uint64_t first = 0;
			while (backing[first] == buffer[first]) {
				first++;
			}
			uint64_t different = 0;
			for (uint64_t i = first; i < count; i++) {
				different += backing[i] != buffer[i] ? 1 : 0;
			}
			const auto line       = first & ~uint64_t {3};
			uint32_t   in_buffer  = 0;
			uint32_t   in_backing = 0;
			const auto shown      = std::min<uint64_t>(sizeof(uint32_t), count - line);
			std::memcpy(&in_buffer, buffer + line, shown);
			std::memcpy(&in_backing, backing + line, shown);
			static constexpr const char* Reasons[] = {"a mapping of the direct memory",
			                                          "a new mapping of the guest addresses",
			                                          "a use of the guest addresses",
			                                          "the record's age", "the release"};
			EXIT("unmap-defer-verify: UNSAFE: the bytes that would be published later differ from "
			     "the bytes the unmap published. Unmap of 0x%016" PRIx64 "+0x%" PRIx64
			     ", record %" PRIu64 ", compared ahead of %s: guest address 0x%016" PRIx64
			     ", physical offset 0x%016" PRIx64 " (%" PRIu64 " of %" PRIu64
			     " bytes of this piece differ): buffer %08x, backing %08x; %" PRIu64
			     " records compared before\n",
			     record.vaddr, record.size, id, Reasons[static_cast<size_t>(reason)], at + first,
			     phys + first, different, count, in_buffer, in_backing, state.total.verified);
		}
		compared += count;
	});
	DeferCount(state, [&](DeferSums& sums) { sums.verified_bytes += compared; });
	Common::DebugCounters::Add(Common::DebugCounters::Counter::UnmapDeferVerifiedBytes, compared);
	return compared;
}

void UnmapDeferFinish(uint64_t id, UnmapDeferReason reason, bool read) noexcept {
	using Common::DebugCounters::Counter;
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto      found = state.records.find(id);
	if (found == state.records.end()) {
		return;
	}
	auto& record = found->second;
	if (read && record.verify && !record.compared) {
		DeferCount(state, [](DeferSums& sums) { sums.verified++; });
		Common::DebugCounters::Add(Counter::UnmapDeferVerified);
	}
	if (reason == UnmapDeferReason::Release) {
		// The release that follows drops the record; its pages stay accessible until then.
		record.compared = record.compared || read;
		return;
	}
	if (!read && !(record.verify && record.compared)) {
		// Bytes that no buffer record holds cannot be published any more.
		EXIT("unmap-defer%s: UNSAFE: record %" PRIu64 " of the unmap 0x%016" PRIx64 "+0x%" PRIx64
		     " has %" PRIu64 " pending bytes and no buffer record\n",
		     record.verify ? "-verify" : "", id, record.vaddr, record.size, record.pending);
	}
	DeferCount(state, [&](DeferSums& sums) { sums.resolved[static_cast<size_t>(reason)]++; });
	Common::DebugCounters::Add(Counter::UnmapDeferPublished);
	const auto parts = record.parts; // DeferTake changes the record and ends it.
	for (const auto& [begin, part]: parts) {
		DeferTake(state, begin - part.second, part.first - part.second, DeferEnd::Resolved);
	}
	if (state.records.erase(id) != 0) { // A record without pending bytes.
		g_unmap_defer_generation.fetch_add(1, std::memory_order_relaxed);
	}
}

void UnmapDeferAbandon(uint64_t id) noexcept {
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto      found = state.records.find(id);
	if (found == state.records.end()) {
		return;
	}
	found->second.opened = true;
	DeferCount(state, [](DeferSums& sums) { sums.abandoned++; });
	const auto parts = found->second.parts;
	for (const auto& [begin, part]: parts) {
		DeferTake(state, begin - part.second, part.first - part.second, DeferEnd::Abandoned);
	}
	if (state.records.erase(id) != 0) {
		g_unmap_defer_generation.fetch_add(1, std::memory_order_relaxed);
	}
}

static void UnmapDeferAfterUnmap(const UnmapDeferOffer& offer) {
	if (!offer.verify || g_unmap_defer_pending.load(std::memory_order_relaxed) == 0) {
		return;
	}
	{
		auto&           state = GetDeferState();
		std::lock_guard lock(state.mutex);
		const auto      found = state.records.find(offer.id);
		if (found == state.records.end()) {
			return;
		}
		// The alias test once more, from the record and the mappings as they are: the only
		// mapping of a pending page is the one this unmap is removing.
		for (const auto& [begin, part]: found->second.parts) {
			const auto phys = begin - part.second;
			const auto end  = part.first - part.second;
			for (const auto& [other_va, other]: g_physical_memory->GetMappings()) {
				const auto low  = std::max(phys, other.start_addr);
				const auto high = std::min(end, other.start_addr + other.size);
				if (low >= high) {
					continue;
				}
				const auto va = other_va + (low - other.start_addr);
				if (va != low + part.second) {
					EXIT("unmap-defer-verify: UNSAFE: the bytes of 0x%016" PRIx64 "+0x%" PRIx64
					     " (direct memory 0x%016" PRIx64 ") would be deferred although the pages "
					     "are mapped at 0x%016" PRIx64 " as well\n",
					     begin, part.first - begin, phys, va);
				}
			}
		}
	}
	if (t_unmap_defer_releasing) {
		const uint64_t ids[] = {offer.id};
		DeferResolveOnGpu(ids, UnmapDeferReason::Release);
	}
}

static void UnmapDeferRelease(uint64_t phys, uint64_t len) noexcept {
	if (g_unmap_defer_pending.load(std::memory_order_relaxed) == 0) {
		return;
	}
	auto&           state = GetDeferState();
	std::lock_guard lock(state.mutex);
	DeferTake(state, phys, phys + len, DeferEnd::Release);
}

static void UnmapDeferMapped(uint64_t vaddr, uint64_t phys, uint64_t len) noexcept {
	if (g_unmap_defer_pending.load(std::memory_order_relaxed) == 0) {
		return;
	}
	auto&           state     = GetDeferState();
	std::lock_guard lock(state.mutex);
	const auto      following = state.pending.upper_bound(phys);
	const bool      before =
	    following != state.pending.begin() && std::prev(following)->second.first > phys;
	if (before || (following != state.pending.end() && following->first < phys + len)) {
		const auto& range  = before ? *std::prev(following) : *following;
		const auto  record = state.records.find(range.second.second.id);
		EXIT("unmap-defer%s: UNSAFE: direct memory 0x%016" PRIx64 "+0x%" PRIx64
		     " was mapped at 0x%016" PRIx64 " while 0x%016" PRIx64 "-0x%016" PRIx64
		     " of it is pending (record %" PRIu64 "): its bytes are in a GPU buffer only\n",
		     record != state.records.end() && record->second.verify ? "-verify" : "", phys, len,
		     vaddr, range.first, range.second.first, range.second.second.id);
	}
}

static void UnmapDeferBeforeMap(uint64_t phys, uint64_t len) {
	if (g_unmap_defer_pending.load(std::memory_order_relaxed) == 0 ||
	    (g_unmap_defer_faults.load(std::memory_order_relaxed) & UnmapDeferFaultMap) != 0) {
		return;
	}
	std::vector<uint64_t> ids;
	{
		auto&           state = GetDeferState();
		std::lock_guard lock(state.mutex);
		ids = DeferRecordsIn(state, phys, len, false);
	}
	DeferResolveOnGpu(ids, UnmapDeferReason::Map);
}

static void UnmapDeferBeforeGuestMap(uint64_t vaddr, uint64_t size) {
	if (g_unmap_defer_pending.load(std::memory_order_relaxed) == 0) {
		return;
	}
	std::vector<uint64_t> ids;
	{
		auto&           state = GetDeferState();
		std::lock_guard lock(state.mutex);
		for (const auto& [id, record]: state.records) {
			bool inside = false;
			DeferForEachPart(record, vaddr, size,
			                 [&](uint64_t, uint64_t, uint64_t) { inside = true; });
			if (inside) {
				ids.push_back(id);
			}
		}
	}
	DeferResolveOnGpu(ids, UnmapDeferReason::Remap);
}

static void UnmapDeferBeforeRelease(uint64_t phys, uint64_t len) {
	if (g_unmap_defer_pending.load(std::memory_order_relaxed) == 0 ||
	    GetUnmapDeferMode() != UnmapDeferMode::Verify) {
		return;
	}
	std::vector<uint64_t> ids;
	{
		auto&           state = GetDeferState();
		std::lock_guard lock(state.mutex);
		ids = DeferRecordsIn(state, phys, len, true);
	}
	DeferResolveOnGpu(ids, UnmapDeferReason::Release);
}

void SetUnmapDeferForTest(UnmapDeferMode mode, bool fill, bool protect, uint32_t faults) noexcept {
	{
		// What is pending is forgotten, with the protection it had.
		auto&           state = GetDeferState();
		std::lock_guard lock(state.mutex);
		for (auto& [id, record]: state.records) {
			record.opened = true;
		}
		for (const auto& [begin, range]: state.pending) {
			DeferReprotect(state, begin, range.first);
		}
		state.pending.clear();
		state.records.clear();
		state.pending_bytes = 0;
		DeferStorePending(state);
		g_unmap_defer_generation.fetch_add(1, std::memory_order_relaxed);
	}
	g_unmap_defer_mode.store(static_cast<int8_t>(mode), std::memory_order_relaxed);
	g_unmap_defer_fill.store(fill && mode == UnmapDeferMode::Verify, std::memory_order_relaxed);
	g_unmap_defer_protect.store(protect && mode == UnmapDeferMode::Verify,
	                            std::memory_order_relaxed);
	g_unmap_defer_faults.store(faults, std::memory_order_relaxed);
}

void UnmapDeferFromEnvironmentForTest() noexcept {
	SetUnmapDeferForTest(UnmapDeferMode::Off, false, false, 0);
	g_unmap_defer_mode.store(-1, std::memory_order_relaxed);
}

UnmapDeferTotals GetUnmapDeferTotals() noexcept {
	auto&            state = GetDeferState();
	std::lock_guard  lock(state.mutex);
	const auto&      total = state.total;
	UnmapDeferTotals totals;
	totals.offers        = total.offers;
	totals.aliased       = total.aliased;
	totals.not_direct    = total.not_direct;
	totals.records       = total.records;
	totals.bytes         = total.bytes;
	totals.dropped       = total.dropped;
	totals.dropped_bytes = total.dropped_bytes;
	totals.partial       = total.partial;
	totals.unverified    = total.unverified;
	totals.abandoned     = total.abandoned;
	for (size_t i = 0; i < DeferReasons; i++) {
		totals.resolved[i] = total.resolved[i];
	}
	totals.published_bytes    = total.published_bytes;
	totals.verified           = total.verified;
	totals.verified_bytes     = total.verified_bytes;
	totals.fills              = total.fills;
	totals.fill_bytes         = total.fill_bytes;
	totals.pending            = state.records.size();
	totals.pending_bytes      = state.pending_bytes;
	totals.peak_pending_bytes = state.peak_pending_bytes;
	totals.protect_calls      = state.protect_calls;
	return totals;
}

void DrainUnmapDefer(bool force) noexcept {
	const auto mode = GetUnmapDeferMode();
	if (mode == UnmapDeferMode::Off) {
		return;
	}
	auto&     state = GetDeferState();
	DeferSums window, total;
	uint64_t  pending = 0, pending_bytes = 0, peak = 0, protect_calls = 0;
	{
		std::lock_guard lock(state.mutex);
		const auto      now = std::chrono::steady_clock::now();
		if (!state.events || (!force && now - state.printed < std::chrono::seconds(5))) {
			return;
		}
		state.printed = now;
		state.events  = false;
		window        = std::exchange(state.window, {});
		total         = state.total;
		pending       = state.records.size();
		pending_bytes = state.pending_bytes;
		peak          = state.peak_pending_bytes;
		protect_calls = state.protect_calls;
	}
	static constexpr const char* Modes[] = {"off", "1", "verify", "ab"};
	const double time =
	    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
	const auto print = [&](const char* what, const DeferSums& sums) {
		std::printf("unmap-defer: t=%.3f %s records=%" PRIu64 " kib=%" PRIu64 " | dropped=%" PRIu64
		            " kib=%" PRIu64 " partial=%" PRIu64 " | resolved map=%" PRIu64
		            " remap=%" PRIu64 " use=%" PRIu64 " age=%" PRIu64 " published_kib=%" PRIu64
		            " | verified=%" PRIu64 " kib=%" PRIu64 " unverified=%" PRIu64
		            " fills=%" PRIu64 " kib=%" PRIu64 " | drop_us lt100=%" PRIu64 " lt1k=%" PRIu64
		            " lt10k=%" PRIu64 " lt100k=%" PRIu64 " more=%" PRIu64 " | offers=%" PRIu64
		            " aliased=%" PRIu64 " not_direct=%" PRIu64 " abandoned=%" PRIu64 "\n",
		            time, what, sums.records, sums.bytes / 1024, sums.dropped,
		            sums.dropped_bytes / 1024, sums.partial,
		            sums.resolved[static_cast<size_t>(UnmapDeferReason::Map)],
		            sums.resolved[static_cast<size_t>(UnmapDeferReason::Remap)],
		            sums.resolved[static_cast<size_t>(UnmapDeferReason::Bind)],
		            sums.resolved[static_cast<size_t>(UnmapDeferReason::Age)],
		            sums.published_bytes / 1024, sums.verified, sums.verified_bytes / 1024,
		            sums.unverified, sums.fills, sums.fill_bytes / 1024, sums.drop_delay[0],
		            sums.drop_delay[1], sums.drop_delay[2], sums.drop_delay[3], sums.drop_delay[4],
		            sums.offers, sums.aliased, sums.not_direct, sums.abandoned);
	};
	print("window", window);
	print("total", total);
	std::printf("unmap-defer: t=%.3f state mode=%s fill=%s protect=%s pending=%" PRIu64
	            " kib=%" PRIu64 " peak_kib=%" PRIu64 " protect_calls=%" PRIu64 "%s\n",
	            time, Modes[static_cast<size_t>(mode)],
	            g_unmap_defer_fill.load(std::memory_order_relaxed) ? "on" : "off",
	            g_unmap_defer_protect.load(std::memory_order_relaxed) ? "on" : "off", pending,
	            pending_bytes / 1024, peak / 1024, protect_calls,
	            mode == UnmapDeferMode::Verify ? " mismatches=0" : "");
	std::fflush(stdout);
}

uint8_t TestReadBackingByOffset(uint64_t offset) noexcept {
	const volatile uint8_t* alias = DeferAlias();
	return alias[offset];
}

// KYTY_UNMAP_DEAD_CENSUS: the unmap command of [vaddr, vaddr + size) held `dirty` GPU-written
// buffer bytes. Runs before the range's owners are released, inside the memory operation, so the
// direct mappings read here are still the ones that are being unmapped.
static void DeadCensusUnmap(uint64_t vaddr, uint64_t size, uint8_t backing, int type,
                            uint64_t dirty) {
	struct Piece {
		uint64_t phys, size;
	};
	std::vector<Piece> pieces;
	uint64_t           alias_vaddr = 0, alias_phys = 0, alias_size = 0;
	const auto         end = vaddr + size;
	if (g_physical_memory != nullptr) {
		const auto& mappings = g_physical_memory->GetMappings();
		auto        it       = mappings.upper_bound(vaddr);
		if (it != mappings.begin()) {
			--it;
		}
		for (; it != mappings.end() && it->first < end; ++it) {
			const auto first = std::max(it->first, vaddr);
			const auto last  = std::min(it->first + it->second.size, end);
			if (first < last) {
				pieces.push_back({it->second.start_addr + (first - it->first), last - first});
			}
		}
		// Pages that the range maps twice count once.
		std::sort(pieces.begin(), pieces.end(),
		          [](const Piece& a, const Piece& b) { return a.phys < b.phys; });
		size_t merged = 0;
		for (size_t i = 1; i < pieces.size(); i++) {
			auto& last = pieces[merged];
			if (pieces[i].phys <= last.phys + last.size) {
				last.size = std::max(last.phys + last.size, pieces[i].phys + pieces[i].size) - last.phys;
			} else {
				pieces[++merged] = pieces[i];
			}
		}
		if (!pieces.empty()) {
			pieces.resize(merged + 1);
		}
		// Another mapping of the same pages that the unmap leaves alive.
		for (size_t i = 0; i < pieces.size() && alias_size == 0; i++) {
			for (const auto& [other_va, other]: mappings) {
				const auto first = std::max(pieces[i].phys, other.start_addr);
				const auto last =
				    std::min(pieces[i].phys + pieces[i].size, other.start_addr + other.size);
				if (first >= last) {
					continue;
				}
				const auto va = other_va + (first - other.start_addr);
				if (va >= vaddr && va + (last - first) <= end) {
					continue; // Inside the unmapped range: it goes with it.
				}
				alias_vaddr = va;
				alias_phys  = first;
				alias_size  = last - first;
				break;
			}
		}
	}
	DeadCensusRecord record;
	record.vaddr   = vaddr;
	record.size    = size;
	record.phys    = pieces.empty() ? 0 : pieces.front().phys;
	record.dirty   = dirty;
	record.pieces  = static_cast<uint32_t>(pieces.size());
	record.type    = static_cast<int8_t>(type);
	record.backing = backing;
	record.unmap_ns = DeadCensusNowNs();
	record.unmap_time =
	    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
	record.frames = CaptureKernelCallFrames();

	using Common::DebugCounters::Counter;
	Common::DebugCounters::Add(Counter::UnmapRbCommands);
	Common::DebugCounters::Add(Counter::UnmapRbBytes, dirty);
	auto&           census = GetDeadCensus();
	std::lock_guard lock(census.mutex);
	record.id = census.next_id++;
	for (auto* sums: {&census.window, &census.total}) {
		sums->commands++;
		sums->bytes += dirty;
	}
	census.events = true;
	{
		auto& caller = DeadCensusCaller(census, record);
		caller.commands++;
		caller.bytes += dirty;
	}
	if (pieces.empty() || alias_size != 0) {
		const uint8_t cls = pieces.empty() ? CensusOther : CensusAlias;
		DeadCensusCount(census, cls, record);
		if (census.example_count[cls] < DeadCensusExamples) {
			census.example_count[cls]++;
			census.examples.push_back({record, cls, alias_vaddr, alias_phys, alias_size, 0, {}});
		}
		return;
	}
	for (const auto& piece: pieces) {
		// Memory of a record that is still open cannot be mapped here without the map hook having
		// seen it: counted, and that record's part taken as mapped again.
		const auto following = census.pending.upper_bound(piece.phys);
		if ((following != census.pending.begin() &&
		     std::prev(following)->second.first > piece.phys) ||
		    (following != census.pending.end() && following->first < piece.phys + piece.size)) {
			census.anomalies++;
			DeadCensusTouch(census, vaddr, piece.phys, piece.size, false);
		}
		record.open += piece.size;
	}
	for (const auto& piece: pieces) {
		census.pending.emplace(piece.phys, std::pair {piece.phys + piece.size, record.id});
	}
	census.open.emplace(record.id, record);
	g_dead_census_followed.store(census.pending.size() + census.released.size(),
	                             std::memory_order_relaxed);
}

std::vector<FlexibleMemory::Mapping> FlexibleMemory::PrepareMap(uint64_t vaddr, size_t len) {
	std::vector<Mapping> blocks;
	auto                 current   = vaddr;
	auto                 remaining = static_cast<uint64_t>(len);
	for (const auto& [backing_offset, free_size]: m_free) {
		if (remaining == 0) break;
		const auto chunk  = std::min(remaining, free_size);
		const auto reused = backing_offset < m_backing_high_water
		                        ? std::min(chunk, m_backing_high_water - backing_offset)
		                        : 0;
		if (reused != 0) {
			g_guest_address_space->ZeroBacking(backing_offset, reused);
		}
		m_backing_high_water = std::max(m_backing_high_water, backing_offset + chunk);
		blocks.push_back({current, chunk, backing_offset});
		current += chunk;
		remaining -= chunk;
	}
	// The caller checked the budget, and free backing always covers it.
	EXIT_IF(remaining != 0);
	return blocks;
}

void FlexibleMemory::Map(const std::vector<Mapping>& blocks, VirtualMemory::Mode mode) {
	for (const auto& block: blocks) {
		// The caller validated the target; failing here is an emulator fault.
		EXIT_IF(!g_guest_address_space->MapBacking(block.vaddr, block.size, block.backing_offset,
		                                           mode));
		RemoveFreeRange(m_free, block.backing_offset, block.size);
		EXIT_IF(!m_mappings.emplace(block.vaddr, block).second);
		m_allocated_total += block.size;
	}
}

bool FlexibleMemory::Unmap(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return false;

	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first == m_mappings.begin()) return false;
	--first;
	auto current = vaddr;
	for (auto it = first; it != m_mappings.end() && current < end; ++it) {
		const auto& block = it->second;
		if (block.vaddr > current || current >= block.vaddr + block.size) return false;
		current = std::min(end, block.vaddr + block.size);
	}
	if (current != end || !g_guest_address_space->UnmapBacking(vaddr, size)) return false;

	for (auto it = first; it != m_mappings.end() && it->first < end;) {
		const auto block     = it->second;
		const auto block_end = block.vaddr + block.size;
		const auto cut_start = std::max(vaddr, block.vaddr);
		const auto cut_end   = std::min(end, block_end);
		it                   = m_mappings.erase(it);
		AddFreeRange(m_free, block.backing_offset + cut_start - block.vaddr, cut_end - cut_start);
		if (block.vaddr < cut_start) {
			m_mappings.emplace(
			    block.vaddr, Mapping {block.vaddr, cut_start - block.vaddr, block.backing_offset});
		}
		if (cut_end < block_end) {
			m_mappings.emplace(cut_end, Mapping {cut_end, block_end - cut_end,
			                                     block.backing_offset + cut_end - block.vaddr});
		}
	}
	EXIT_IF(size > m_allocated_total);
	m_allocated_total -= size;
	return true;
}

uint64_t FlexibleMemory::Available() {
	return (Size() >= m_allocated_total ? Size() - m_allocated_total : 0);
}

void FlexibleMemory::Charge(uint64_t size) {
	m_allocated_total += size;
}

void FlexibleMemory::Release(uint64_t size) {
	EXIT_IF(size > m_allocated_total);
	m_allocated_total -= size;
}

void PooledMemory::Expand(uint64_t phys_addr, uint64_t size) {
	AddFreeRange(m_free, phys_addr, size);
}

bool PooledMemory::ReleaseExpansion(uint64_t phys_addr, uint64_t size) {
	auto next = m_free.upper_bound(phys_addr);
	if (next == m_free.begin()) return false;
	const auto range = std::prev(next);
	if (!GuestFreeRangeContains(range->first, range->second, phys_addr, size)) return false;
	RemoveFreeRange(m_free, phys_addr, size);
	return true;
}

bool PooledMemory::Allocate(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings) {
	EXIT_IF(mappings == nullptr);
	mappings->clear();
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) return false;

	auto current   = vaddr;
	auto remaining = size;
	for (const auto& [start, free_size]: m_free) {
		if (remaining == 0) break;
		const auto part_size = std::min(free_size, remaining);
		mappings->push_back({current, part_size, start});
		current += part_size;
		remaining -= part_size;
	}
	if (remaining != 0) {
		mappings->clear();
		return false;
	}
	for (const auto& mapping: *mappings) {
		RemoveFreeRange(m_free, mapping.phys_addr, mapping.size);
		EXIT_IF(!m_mappings.emplace(mapping.vaddr, mapping).second);
	}
	return true;
}

bool PooledMemory::Release(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) return false;

	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first == m_mappings.begin()) return false;
	--first;
	auto current = vaddr;
	for (auto it = first; it != m_mappings.end() && current < end; ++it) {
		const auto& mapping = it->second;
		if (mapping.vaddr > current || current >= mapping.vaddr + mapping.size) return false;
		current = std::min(end, mapping.vaddr + mapping.size);
	}
	if (current != end) return false;

	for (auto it = first; it != m_mappings.end() && it->first < end;) {
		const auto mapping     = it->second;
		const auto mapping_end = mapping.vaddr + mapping.size;
		const auto cut_start   = std::max(vaddr, mapping.vaddr);
		const auto cut_end     = std::min(end, mapping_end);
		it                     = m_mappings.erase(it);
		AddFreeRange(m_free, mapping.phys_addr + cut_start - mapping.vaddr, cut_end - cut_start);
		if (mapping.vaddr < vaddr) {
			m_mappings.emplace(mapping.vaddr,
			                   Mapping {mapping.vaddr, vaddr - mapping.vaddr, mapping.phys_addr});
		}
		if (end < mapping_end) {
			m_mappings.emplace(
			    end, Mapping {end, mapping_end - end, mapping.phys_addr + end - mapping.vaddr});
		}
	}
	return true;
}

uint64_t PooledMemory::Available() {
	uint64_t available = 0;
	for (const auto& [_, size]: m_free)
		available += size;
	return available;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static bool IsReservedSpan(uint64_t start, uint64_t size,
                           VirtualRangeType expected = VirtualRangeType::Reserved) {
	std::vector<VirtualRanges::Range> ranges;
	return g_virtual_ranges->QuerySpan(start, size, &ranges) &&
	       std::all_of(ranges.begin(), ranges.end(),
	                   [expected](const auto& range) { return range.type == expected; });
}

static int MapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                             const char* name) {
	EXIT_NOT_IMPLEMENTED(addr_in_out == nullptr);

	constexpr size_t   PAGE_SIZE                = 0x4000;
	constexpr size_t   MAXIMUM_NAME_SIZE        = 32;
	constexpr uint64_t DEFAULT_PS5_BASE         = 0x200000000;
	constexpr uint32_t GUEST_MAP_FIXED          = 0x10;
	constexpr uint32_t GUEST_MAP_NO_OVERWRITE   = 0x80;
	constexpr uint32_t GUEST_MAP_DMEM_COMPAT    = 0x400;
	constexpr uint32_t GUEST_MAP_UNKNOWN_8000   = 0x8000;
	constexpr uint32_t GUEST_MAP_NO_COALESCE    = 0x400000;
	constexpr uint32_t GUEST_MAP_ALIGNMENT_MASK = 0xff000000;
	constexpr uint32_t SUPPORTED_MAP_BITS       = GUEST_MAP_FIXED | GUEST_MAP_NO_OVERWRITE |
	                                              GUEST_MAP_DMEM_COMPAT | GUEST_MAP_UNKNOWN_8000 |
	                                              GUEST_MAP_NO_COALESCE | GUEST_MAP_ALIGNMENT_MASK;

	if (len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len > g_flexible_memory->Available()) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= MAXIMUM_NAME_SIZE) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	const auto map_flags       = static_cast<uint32_t>(flags);
	const auto alignment_shift = (map_flags & GUEST_MAP_ALIGNMENT_MASK) >> 24u;
	if ((map_flags & ~SUPPORTED_MAP_BITS) != 0 ||
	    (alignment_shift != 0 && (alignment_shift < 14 || alignment_shift > 31))) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported flags = 0x%08" PRIx32 "\n", map_flags);
		return KERNEL_ERROR_EINVAL;
	}
	const uint64_t map_alignment =
	    alignment_shift != 0 ? uint64_t {1} << alignment_shift : PAGE_SIZE;

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		EXIT("unknown prot: %d\n", prot);
	}

	auto     in_addr         = reinterpret_cast<uint64_t>(*addr_in_out);
	uint64_t out_addr        = 0;
	bool     reserved_target = false;

	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0 ||
		    (in_addr & (map_alignment - 1u)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		if (!IsReservedSpan(in_addr, len)) {
			const int result = ReplaceFixedRangeWithReserved(in_addr, len);
			if (result != OK) {
				return result;
			}
		}
		UnmapGpuRange(in_addr, len);
		reserved_target = true;
		out_addr        = in_addr;
	} else {
		const auto search_addr = (in_addr != 0 ? in_addr : DEFAULT_PS5_BASE);
		out_addr               = FindGuestFreeRange(search_addr, len, map_alignment);
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
		}
	}

	*addr_in_out = reinterpret_cast<void*>(out_addr);

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto blocks = g_flexible_memory->PrepareMap(out_addr, len);
	char       range_name[KERNEL_MAXIMUM_NAME_LENGTH];
	CopyVirtualRangeName(range_name, name);
	{
		std::lock_guard state(g_memory_state_mutex);
		g_flexible_memory->Map(blocks, mode);
		const bool published =
		    reserved_target
		        ? g_virtual_ranges->ReplaceSpan(out_addr, len, VirtualRangeType::Reserved, 0, prot,
		                                        0, VirtualRangeType::Flexible, range_name,
		                                        (map_flags & GUEST_MAP_NO_COALESCE) != 0)
		        : g_virtual_ranges->Add(out_addr, len, 0, prot, 0, VirtualRangeType::Flexible,
		                                range_name, (map_flags & GUEST_MAP_NO_COALESCE) != 0);
		EXIT_IF(!published);
	}

	LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
	     "\t out_addr = 0x%016" PRIx64 "\n"
	     "\t size     = %" PRIu64 "\n"
	     "\t mode     = %s\n"
	     "\t flags    = 0x%08" PRIx32 "\n"
	     "\t name     = %s\n",
	     in_addr, out_addr, len, magic_enum::enum_name(mode), static_cast<uint32_t>(flags), name);

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}

	return OK;
}

int32_t KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot,
                                                   int flags, const char* name) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, name);
}

int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, "");
}

int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto address = reinterpret_cast<uint64_t>(addr);

	LOGF("\t index = %d\n"
	     "\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     index, address, static_cast<uint64_t>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (len != 0 && (address == 0 || (address & (PRT_PAGE_SIZE - 1u)) != 0 ||
	                 (len & (PRT_PAGE_SIZE - 1u)) != 0 || address < PRT_APERTURE_START ||
	                 len > PRT_APERTURE_END - address)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto old = g_prt_apertures[static_cast<size_t>(index)];
	if (old.size != 0) {
		UnmapGpuRange(old.address, old.size);
	}
	{
		std::lock_guard state(g_memory_state_mutex);
		g_prt_apertures[static_cast<size_t>(index)] =
		    len == 0 ? PrtAperture {} : PrtAperture {address, static_cast<uint64_t>(len)};
	}
	if (len != 0) {
		MapGpuRange(address, len);
	}

	LOGF_COLOR(Log::Color::Green, "\t[Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len) {
	PRINT_NAME();

	LOGF("\t index = %d\n"
	     "\t addr  = %p\n"
	     "\t len   = %p\n",
	     index, static_cast<void*>(addr), static_cast<void*>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (addr == nullptr || len == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       aperture = g_prt_apertures[static_cast<size_t>(index)];
	state.unlock();

	*addr = reinterpret_cast<void*>(aperture.address);
	*len  = static_cast<size_t>(aperture.size);

	LOGF_COLOR(Log::Color::Green,
	           "\t *addr = 0x%016" PRIx64 "\n"
	           "\t *len  = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           aperture.address, aperture.size);

	return OK;
}

// Names change in whole 16 KiB pages, like protections.
static int RenameVirtualRange(uint64_t vaddr, uint64_t len, const char* name) {
	constexpr uint64_t page_size   = 0x4000;
	const auto         start       = vaddr & ~(page_size - 1);
	const auto         page_offset = vaddr - start;
	if (len > UINT64_MAX - (page_size - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len != 0) {
		char range_name[KERNEL_MAXIMUM_NAME_LENGTH];
		CopyVirtualRangeName(range_name, name);
		std::lock_guard state(g_memory_state_mutex);
		g_virtual_ranges->Rename(start, (page_offset + len + page_size - 1) & ~(page_size - 1),
		                         range_name);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t name = %s\n",
	     vaddr, len, name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	return RenameVirtualRange(vaddr, len, name);
}

int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n",
	     vaddr, len);

	return RenameVirtualRange(vaddr, len, "");
}

// The caller validated the span, unmapped it from the GPU and holds the state lock exclusively;
// failing here is an emulator fault.
static void UnmapMemoryOwner(const VirtualRanges::Range& range, bool keep_pool_reserved = false) {
	const auto vaddr    = range.start;
	const auto len      = range.size;
	bool       unmapped = false;
	switch (range.type) {
		case VirtualRangeType::Reserved:
		case VirtualRangeType::Prt:
		case VirtualRangeType::PoolReserved:
			unmapped = g_guest_address_space->ContainsFree(vaddr, len);
			break;
		case VirtualRangeType::Direct:
			unmapped = g_guest_address_space->UnmapBacking(vaddr, len) &&
			           g_physical_memory->Unmap(vaddr, len);
			break;
		case VirtualRangeType::Flexible: unmapped = g_flexible_memory->Unmap(vaddr, len); break;
		case VirtualRangeType::Pooled:
			unmapped = g_guest_address_space->UnmapBacking(vaddr, len) &&
			           g_pooled_memory->Release(vaddr, len);
			break;
		case VirtualRangeType::Stack:
		case VirtualRangeType::Code:
		case VirtualRangeType::Runtime:
			unmapped = g_guest_address_space->ReleaseCommitted(vaddr, len);
			break;
	}
	if (!unmapped) {
		EXIT("failed to unmap guest memory: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n", vaddr,
		     len);
	}

	g_virtual_ranges->Remove(vaddr, len);
	if (range.type == VirtualRangeType::Code || range.type == VirtualRangeType::Runtime) {
		return;
	}
	if (keep_pool_reserved) {
		EXIT_IF(!g_virtual_ranges->Add(vaddr, len, 0, 0, 0, VirtualRangeType::PoolReserved,
		                               range.name));
	}
	if (range.type == VirtualRangeType::Pooled) {
		MemoryPoolSubtractCommitted(len);
	}
}

// Runs after the state change that released the ranges' owners.
static void FreeCallbacks(const std::vector<VirtualRanges::Range>& ranges) {
	if (g_free_callback == nullptr) {
		return;
	}
	for (const auto& range: ranges) {
		if (IsCommittedRangeType(range.type) && range.type != VirtualRangeType::Code &&
		    range.type != VirtualRangeType::Runtime) {
			g_free_callback(range.start, range.size);
		}
	}
}

// Reserved fragments and holes hold nothing the GPU can cache, so each run of adjacent committed
// fragments is unmapped from the GPU with one call.
//
// Both callers release the owner of every fragment right after (UnmapMemoryOwner), so the run
// carries what that does to its memory (combat-60 package "unmap", KYTY_UNMAP_DISCARD): flexible
// backing goes to the free list and is zero-filled before it is mapped again
// (FlexibleMemory::Unmap, PrepareMap); pooled pages go back to the pool as they are
// (PooledMemory::Release); direct memory stays allocated and everything else counts as kept. A
// run of mixed fragments takes the weakest promise.
static void UnmapGpuRanges(const std::vector<VirtualRanges::Range>& ranges) {
	using Graphics::RenderContext;
	const auto backing_of = [](VirtualRangeType type) -> uint8_t {
		return type == VirtualRangeType::Flexible ? RenderContext::UNMAP_BACKING_ZEROED
		       : type == VirtualRangeType::Pooled ? RenderContext::UNMAP_BACKING_RELEASED
		                                          : RenderContext::UNMAP_BACKING_KEPT;
	};
	const auto weakest = [](uint8_t a, uint8_t b) -> uint8_t {
		return a == b                                                                     ? a
		       : a == RenderContext::UNMAP_BACKING_KEPT || b == RenderContext::UNMAP_BACKING_KEPT
		             ? RenderContext::UNMAP_BACKING_KEPT
		             : RenderContext::UNMAP_BACKING_RELEASED;
	};
	for (size_t i = 0; i < ranges.size(); i++) {
		if (IsReservedRangeType(ranges[i].type)) continue;
		const auto start   = ranges[i].start;
		const auto type    = static_cast<int>(ranges[i].type);
		auto       end     = start + ranges[i].size;
		auto       backing = backing_of(ranges[i].type);
		while (i + 1 < ranges.size() && ranges[i + 1].start == end &&
		       !IsReservedRangeType(ranges[i + 1].type)) {
			end += ranges[++i].size;
			backing = weakest(backing, backing_of(ranges[i].type));
		}
		UnmapGpuRange(start, end - start, backing, type);
	}
}

// Unmaps the ranges from the GPU, releases their owners and applies the caller's commit in one
// state change, then runs the free callbacks.
template <typename Commit>
static void UnmapMemoryOwners(const std::vector<VirtualRanges::Range>& ranges, Commit&& commit) {
	UnmapGpuRanges(ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			UnmapMemoryOwner(range);
		}
		commit();
	}
	FreeCallbacks(ranges);
}

// The ABI entry point and batch operations hold g_memory_operation_mutex.
static int UnmapMemory(uint64_t vaddr, size_t len) {
	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     vaddr, len);

	constexpr uint64_t page_size = 0x4000;
	if (len == 0 || (vaddr & (page_size - 1)) != 0 || len > UINT64_MAX - vaddr - (page_size - 1)) {
		return KERNEL_ERROR_EINVAL;
	}
	len = (len + page_size - 1) & ~(page_size - 1);
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges)) {
		return KERNEL_ERROR_EACCES;
	}
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return UnmapMemory(vaddr, len);
}

bool IsAmmMemoryRange(uint64_t vaddr, size_t size) {
	constexpr uint64_t page_size = 0x4000;
	return size != 0 && ((vaddr | size) & (page_size - 1)) == 0 &&
	       vaddr >= kExtendedMemoryBase && vaddr < kExtendedMemoryBase + kExtendedMemorySize &&
	       size <= kExtendedMemoryBase + kExtendedMemorySize - vaddr;
}

// A PRT range holds its addresses without physical memory; CPU access faults.
int MapPrtMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;
	return ReplaceFixedRangeWithReserved(vaddr, size, VirtualRangeType::Prt);
}

int UnmapAmmMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	// AMM unmap accepts holes, including a completely unmapped range.
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(vaddr, size, &ranges);
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

size_t KYTY_SYSV_ABI KernelGetDirectMemorySize() {
	PRINT_NAME();

	return PhysicalMemory::Size();
}

int KYTY_SYSV_ABI KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                  size_t alignment, int64_t* phys_addr_out,
                                                  size_t* size_out) {
	PRINT_NAME();

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(alignment));

	if (phys_addr_out == nullptr || size_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*phys_addr_out = 0;
	*size_out      = 0;

	if (search_start < 0 || search_end < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	if (search_end <= search_start) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	uint64_t         phys_addr = 0;
	uint64_t         size      = 0;
	std::shared_lock state(g_memory_state_mutex);
	const bool       available = g_physical_memory->Available(static_cast<uint64_t>(search_start),
	                                                          static_cast<uint64_t>(search_end),
	                                                          alignment, &phys_addr, &size);
	state.unlock();
	if (!available) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	*phys_addr_out = static_cast<int64_t>(phys_addr);
	*size_out      = static_cast<size_t>(size);

	LOGF_COLOR(Log::Color::Green,
	           "\t phys_addr = 0x%016" PRIx64 "\n"
	           "\t size      = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           phys_addr, size);

	return OK;
}

int KYTY_SYSV_ABI KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                          int* gpu_available) {
	PRINT_NAME();

	if (cpu_total == nullptr || cpu_available == nullptr || gpu_total == nullptr ||
	    gpu_available == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       cpu_used = g_virtual_ranges->CountPageTableEntries(false);
	const auto       gpu_used = g_virtual_ranges->CountPageTableEntries(true);
	state.unlock();

	const auto cpu_tables = g_cpu_table_memory / MAPPING_TABLE_SIZE;
	const auto gpu_tables = g_gpu_table_memory / MAPPING_TABLE_SIZE;
	*cpu_total            = static_cast<int>(cpu_tables);
	*gpu_total            = static_cast<int>(gpu_tables);
	*cpu_available        = static_cast<int>(cpu_tables - std::min(cpu_used, cpu_tables));
	*gpu_available        = static_cast<int>(gpu_tables - std::min(gpu_used, gpu_tables));

	LOGF_COLOR(Log::Color::Green,
	           "\t cpu_total     = %d\n"
	           "\t cpu_available = %d\n"
	           "\t gpu_total     = %d\n"
	           "\t gpu_available = %d\n"
	           "\t[Ok]\n",
	           *cpu_total, *cpu_available, *gpu_total, *gpu_available);

	return OK;
}

int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size) {
	PRINT_NAME();

	LOGF("\t offset    = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     offset, flags, info_size);

	struct QueryInfo {
		int64_t start;
		int64_t end;
		int     memory_type;
	};

	if (offset < 0 || (flags != 0 && flags != 1) || info_size != sizeof(QueryInfo) ||
	    info == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	auto* query_info = static_cast<QueryInfo*>(info);

	PhysicalMemory::AllocatedBlock block {};
	std::shared_lock               state(g_memory_state_mutex);
	const auto&                    blocks  = g_physical_memory->GetPhysicalBlocks();
	auto                           current = blocks.upper_bound(static_cast<uint64_t>(offset));
	if (current != blocks.begin()) {
		auto previous = std::prev(current);
		if (static_cast<uint64_t>(offset) < previous->second.start_addr + previous->second.size) {
			current = previous;
		}
	}
	// current contains offset unless it is the first block past it.
	const bool found = current != blocks.end() &&
	                   (flags != 0 || static_cast<uint64_t>(offset) >= current->second.start_addr);
	if (found) {
		block        = current->second;
		uint64_t end = block.start_addr + block.size;
		for (auto following = std::next(current);
		     following != blocks.end() && following->second.start_addr == end &&
		     following->second.memory_type == block.memory_type;
		     ++following) {
			end += following->second.size;
		}
		block.size = end - block.start_addr;
	}
	state.unlock();
	if (!found) {
		if (flags == 1 && static_cast<uint64_t>(offset) < PhysicalMemory::Size()) {
			query_info->start       = static_cast<int64_t>(PhysicalMemory::Size());
			query_info->end         = static_cast<int64_t>(PhysicalMemory::Size());
			query_info->memory_type = 0;
			LOGF_COLOR(Log::Color::Green, "\t terminal    = true\n\t[Ok]\n");
			return OK;
		}

		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EACCES;
	}

	query_info->start       = static_cast<int64_t>(block.start_addr);
	query_info->end         = static_cast<int64_t>(block.start_addr + block.size);
	query_info->memory_type = block.memory_type;

	LOGF_COLOR(Log::Color::Green,
	           "\t start       = %016" PRIx64 "\n"
	           "\t end         = %016" PRIx64 "\n"
	           "\t memory_type = %d\n"
	           "\t[Ok]\n",
	           query_info->start, query_info->end, query_info->memory_type);

	return OK;
}

int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic) {

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     search_start, search_end, len, alignment, memory_type);

	constexpr uint64_t PAGE_SIZE = 0x4000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (PAGE_SIZE - 1u)) != 0 || (alignment != 0 && (alignment & (PAGE_SIZE - 1u)) != 0) ||
	    phys_addr_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t addr = 0;
	const auto kind = automatic ? PhysicalMemory::AllocationKind::Automatic
	                            : PhysicalMemory::AllocationKind::Direct;
	std::unique_lock state(g_memory_state_mutex);
	const bool allocated = g_physical_memory->Alloc(search_start, search_end, len, alignment, &addr,
	                                                memory_type, kind);
	state.unlock();
	if (!allocated) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EAGAIN;
	}

	*phys_addr_out = static_cast<int64_t>(addr);

	LOGF_COLOR(Log::Color::Green, "\tphys_addr    = %016" PRIx64 "\n\t[Ok]\n", addr);

	return OK;
}

int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out) {
	PRINT_NAME();
	return AllocateDirectMemory(search_start, search_end, len, alignment, memory_type,
	                            phys_addr_out);
}

int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     len, alignment, memory_type);

	return KernelAllocateDirectMemory(0, static_cast<int64_t>(PhysicalMemory::Size()), len,
	                                  alignment, memory_type, phys_addr_out);
}

static int ReleaseDirectMemoryInternal(int64_t start, size_t len, bool skip_gaps) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	PhysicalMemory::AllocatedBlock allocation {};
	if (g_physical_memory->Find(static_cast<uint64_t>(start), &allocation) &&
	    allocation.start_addr == static_cast<uint64_t>(start) && allocation.size == len &&
	    allocation.kind == PhysicalMemory::AllocationKind::Pooled) {
		std::lock_guard state(g_memory_state_mutex);
		if (!g_pooled_memory->ReleaseExpansion(static_cast<uint64_t>(start), len)) {
			return KERNEL_ERROR_EACCES;
		}
		if (!g_physical_memory->ReleasePoolExpansion(static_cast<uint64_t>(start), len)) {
			EXIT("failed to release physical pool expansion\n");
		}
		return OK;
	}

	std::vector<PhysicalMemory::AllocatedBlock> allocated_span;
	if (!g_physical_memory->GetAllocatedSpan(static_cast<uint64_t>(start), len, skip_gaps,
	                                         &allocated_span)) {
		return KERNEL_ERROR_EACCES;
	}

	// KYTY_UNMAP_DEFER=verify: what this release would drop is compared with the backing first,
	// here for the records there are and after its unmap command for what is still mapped.
	UnmapDeferBeforeRelease(static_cast<uint64_t>(start), len);
	const bool releasing = std::exchange(t_unmap_defer_releasing, true);
	// Validation precedes the first unmap; failing after it is an emulator fault.
	UnmapMemoryOwners(g_physical_memory->FindMappings(start, len), [&] {
		for (const auto& block: allocated_span) {
			EXIT_IF(!g_physical_memory->Release(block.start_addr, block.size));
		}
	});
	t_unmap_defer_releasing = releasing;
	return OK;
}

static int ValidateDirectReleaseRange(int64_t start, size_t len) {
	constexpr uint64_t PAGE_SIZE = 0x4000;
	return start < 0 || (static_cast<uint64_t>(start) & (PAGE_SIZE - 1u)) != 0 ||
	               (len & (PAGE_SIZE - 1u)) != 0
	           ? KERNEL_ERROR_EINVAL
	           : OK;
}

int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK) {
		return validation;
	}
	if (len != 0) {
		// An unchecked release frees the allocated parts and skips the unallocated ones.
		(void)ReleaseDirectMemoryInternal(start, len, true);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK || len == 0) {
		return validation;
	}

	const int result = ReleaseDirectMemoryInternal(start, len, false);
	return result == KERNEL_ERROR_EACCES ? KERNEL_ERROR_ENOENT : result;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int MapDirectMemory(void** addr, size_t len, int prot, int flags,
                           int64_t direct_memory_start, size_t alignment, const char* name,
                           int type = -1) {
	if (addr == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}
	constexpr uint64_t PAGE_SIZE              = 0x4000;
	constexpr int      GUEST_MAP_FIXED        = 0x10;
	constexpr int      GUEST_MAP_NO_OVERWRITE = 0x80;

	if (len == 0 || (len & (PAGE_SIZE - 1u)) != 0 || direct_memory_start < 0 ||
	    (static_cast<uint64_t>(direct_memory_start) & (PAGE_SIZE - 1u)) != 0 ||
	    (alignment != 0 && (alignment & (alignment - 1u)) != 0 &&
	     (alignment & (PAGE_SIZE - 1u)) != 0)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}

	bool fixed        = ((flags & GUEST_MAP_FIXED) != 0);
	bool no_overwrite = ((flags & GUEST_MAP_NO_OVERWRITE) != 0);

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (!g_physical_memory->CanMapDirect(static_cast<uint64_t>(direct_memory_start), len)) {
		return KERNEL_ERROR_ENOMEM;
	}

	auto                              in_addr        = reinterpret_cast<uint64_t>(*addr);
	uint64_t                          target         = 0;
	bool                              replace_target = false;
	auto                              replaced_type  = VirtualRangeType::Reserved;
	auto                              shared_failure = GuestBackingStore::FailureReason::None;
	std::vector<VirtualRanges::Range> replaced;
	if (fixed) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1u)) != 0 ||
		    (alignment != 0 && in_addr % alignment != 0)) {
			return KERNEL_ERROR_EINVAL;
		}
		if (no_overwrite && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}

		const bool homogeneous = g_virtual_ranges->QuerySpan(in_addr, len, &replaced) &&
		    std::all_of(replaced.begin(), replaced.end(), [&](const auto& range) {
			    return range.type == replaced.front().type;
		    });
		if (homogeneous && (replaced.front().type == VirtualRangeType::Reserved ||
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
		                    // mmap atomically replaces direct views and keeps the old PA accessible until then.
		                    replaced.front().type == VirtualRangeType::Direct ||
#endif
		                    replaced.front().type == VirtualRangeType::Prt)) {
			replaced_type = replaced.front().type;
		} else {
			const int result = ReplaceFixedRangeWithReserved(in_addr, len);
			if (result != OK) {
				return result;
			}
		}
		target         = in_addr;
		replace_target = true;
	} else {
		constexpr size_t DEFAULT_ALIGNMENT = 0x4000;
		alignment                          = (alignment != 0 ? alignment : DEFAULT_ALIGNMENT);
		replace_target                     = in_addr != 0 && IsReservedSpan(in_addr, len);
		target = replace_target ? in_addr : FindGuestFreeRange(in_addr, len, alignment);
	}

	PhysicalMemory::AllocatedBlock mapped_block {};
	g_physical_memory->Find(direct_memory_start, &mapped_block);
	const int memory_type = type == -1 ? mapped_block.memory_type : type;
	char      range_name[KERNEL_MAXIMUM_NAME_LENGTH];
	CopyVirtualRangeName(range_name, name);
	uint64_t out_addr = 0;
	if (target != 0) {
		UnmapGpuRange(target, len);
		// KYTY_UNMAP_DEFER: bytes of this direct memory that are still only in GPU buffers are
		// published before a view of it exists (the clean-up of the target above defers nothing).
		UnmapDeferBeforeMap(static_cast<uint64_t>(direct_memory_start), len);
		std::lock_guard state(g_memory_state_mutex);
		if (replaced_type == VirtualRangeType::Direct) {
			for (const auto& old: replaced) {
				EXIT_IF(!g_physical_memory->Unmap(old.start, old.size));
			}
		}
		// Direct mappings must remain views of the single backing object. Anonymous fallbacks
		// break aliasing and lose direct-memory contents when a range is unmapped and mapped again.
		if (g_guest_address_space->MapBacking(target, len, direct_memory_start, mode,
		                                      &shared_failure)) {
			out_addr = target;
			// CanMapDirect and the target were validated under the operation lock.
			EXIT_IF(!g_physical_memory->Map(out_addr, direct_memory_start, len));
			const bool published =
			    replace_target
			        ? g_virtual_ranges->ReplaceSpan(out_addr, len, replaced_type,
			                                        direct_memory_start, prot, memory_type,
			                                        VirtualRangeType::Direct, range_name)
			        : g_virtual_ranges->Add(out_addr, len, direct_memory_start, prot, memory_type,
			                                VirtualRangeType::Direct, range_name);
			EXIT_IF(!published);
		}
		// Failing to replace direct views after releasing their physical records is an emulator
		// fault.
		EXIT_IF(out_addr == 0 && replaced_type == VirtualRangeType::Direct);
	}

	*addr = reinterpret_cast<void*>(out_addr);

	LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
	     "\t out_addr = 0x%016" PRIx64 "\n"
	     "\t dmem     = 0x%016" PRIx64 "\n"
	     "\t size     = 0x%016" PRIx64 "\n"
	     "\t mode     = %s\n"
	     "\t flags    = 0x%08" PRIx32 "\n"
	     "\t align    = 0x%016" PRIx64 "\n"
	     "\t reason   = %s\n",
	     in_addr, out_addr, static_cast<uint64_t>(direct_memory_start), len,
	     magic_enum::enum_name(mode), static_cast<uint32_t>(flags), alignment,
	     GuestBackingStore::GetFailureReasonName(shared_failure));

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}
	// The replaced views stay accessible until here, so their callbacks follow the new one.
	if (g_free_callback != nullptr && replaced_type == VirtualRangeType::Direct) {
		for (const auto& old: replaced) {
			g_free_callback(old.start, old.size);
		}
	}

	LOGF_COLOR(Log::Color::Green, "\t [Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "");
}

int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "", type);
}

int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot, bool require_prt) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    page_size = 0x4000;
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	VirtualMemory::Mode mode = VirtualMemory::Mode::NoAccess;
	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}
	if (require_prt && !IsReservedSpan(vaddr, size, VirtualRangeType::Prt)) {
		return KERNEL_ERROR_EACCES;
	}
	PhysicalMemory::PhysicalRanges ranges;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_physical_memory->ReserveAutomatic(size, &ranges)) {
			return require_prt ? AMM_ERROR_OUT_OF_PA_PAGES : KERNEL_ERROR_EAGAIN;
		}
	}
	const int result = require_prt ? OK : ReplaceFixedRangeWithReserved(vaddr, size);
	if (result != OK) {
		std::lock_guard state(g_memory_state_mutex);
		g_physical_memory->RestoreAutomatic(ranges);
		return result;
	}
	// The pieces map into the validated reservation.
	uint64_t mapped = 0;
	for (const auto& [offset, length]: ranges) {
		void* address = reinterpret_cast<void*>(vaddr + mapped);
		EXIT_IF(MapDirectMemory(&address, length, prot, 0x10, static_cast<int64_t>(offset),
		                        page_size, "", type) != OK);
		mapped += length;
	}
	return OK;
}

// Moves a mapped range onto PRT addresses; the pages keep their memory type.
int RemapIntoPrtMemory(uint64_t prt_vaddr, uint64_t old_vaddr, size_t size, int prot) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(prt_vaddr, size) || !IsAmmMemoryRange(old_vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (!IsReservedSpan(prt_vaddr, size, VirtualRangeType::Prt)) {
		return KERNEL_ERROR_EACCES;
	}
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(old_vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Direct; })) {
		return AMM_ERROR_REGION_NOT_FULLY_MAPPED;
	}
	// The new mapping references the pages before the old one releases them.
	for (const auto& range: ranges) {
		void* address = reinterpret_cast<void*>(prt_vaddr + (range.start - old_vaddr));
		EXIT_IF(MapDirectMemory(&address, range.size, prot, 0x10,
		                        static_cast<int64_t>(range.offset), PRT_PAGE_SIZE, "",
		                        range.memory_type) != OK);
	}
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

int KYTY_SYSV_ABI KernelWriteRemapIntoPrtCommand(uint32_t* record, uint64_t prt_vaddr,
                                                 uint64_t old_vaddr, uint64_t size, int prot,
                                                 int prot_mask, uint64_t* record_size) {
	PRINT_NAME();
	if (!IsAmmMemoryRange(prt_vaddr, size) || !IsAmmMemoryRange(old_vaddr, size) ||
	    (prot & ~0x3f7) != 0 || prot_mask != 0x3f3) {
		return KERNEL_ERROR_EINVAL;
	}
	if (record != nullptr) {
		record[0] = 0x8327u | static_cast<uint32_t>(prot) << 12;
		record[1] = static_cast<uint32_t>(prt_vaddr >> 14);
		record[2] = static_cast<uint32_t>(old_vaddr >> 14);
		record[3] = static_cast<uint32_t>(size >> 14 << 5 | (old_vaddr >> 46 & 3) << 2 |
		                                  (prt_vaddr >> 46 & 3));
	}
	if (record_size != nullptr) {
		*record_size = 16;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelWriteUnmapToPrtCommand(uint32_t* record, uint64_t vaddr, uint64_t size,
                                               uint64_t* record_size) {
	PRINT_NAME();
	if (!IsAmmMemoryRange(vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (record != nullptr) {
		record[0] = 0x228u;
		record[1] = static_cast<uint32_t>(vaddr >> 14);
		record[2] = static_cast<uint32_t>(size >> 14 << 5 | (vaddr >> 46 & 3));
	}
	if (record_size != nullptr) {
		*record_size = 12;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t name = %s\n", name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, name);
}

int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled() {
	PRINT_NAME();

	return 0;
}

int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(addr == nullptr);

	VirtualRanges::Range range {};
	{
		std::shared_lock state(g_memory_state_mutex);
		if (!g_virtual_ranges->Query(reinterpret_cast<uint64_t>(addr), 0, &range)) {
			return KERNEL_ERROR_EACCES;
		}
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(range.start);
	}
	if (end != nullptr) {
		*end = reinterpret_cast<void*>(range.start + range.size);
	}
	if (prot != nullptr) {
		*prot = range.protection;
	}

	return OK;
}

// Validation precedes the first unmap; failing after it is an emulator fault.
static int ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size, VirtualRangeType type) {
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(start, size, &ranges);
	if (!g_guest_address_space->Owns(start, size) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EINVAL;
	}
	UnmapMemoryOwners(ranges, [&] {
		EXIT_IF(!g_virtual_ranges->Add(start, size, 0, 0, 0, type, "anon"));
	});
	return OK;
}

int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto in_addr = (addr != nullptr ? reinterpret_cast<uint64_t>(*addr) : 0);

	LOGF("\t in_addr   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n",
	     in_addr, len, flags, alignment);

	constexpr size_t PAGE_SIZE              = 0x4000;
	constexpr int    GUEST_MAP_FIXED        = 0x10;
	constexpr int    GUEST_MAP_NO_OVERWRITE = 0x80;

	if (addr == nullptr || len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 && (alignment & (alignment - 1)) != 0 &&
	    (alignment & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t out_addr            = 0;
	bool     range_already_added = false;
	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		const int result = ReplaceFixedRangeWithReserved(in_addr, len);
		if (result != OK) {
			return result;
		}
		out_addr            = in_addr;
		range_already_added = true;
	} else {
		alignment = (alignment != 0 ? alignment : PAGE_SIZE);
		out_addr  = FindGuestFreeRange(in_addr, len, alignment);
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
		}
	}

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (!range_already_added) {
		std::lock_guard state(g_memory_state_mutex);
		if (!g_virtual_ranges->Add(out_addr, len, 0, 0, 0, VirtualRangeType::Reserved, "anon")) {
			return KERNEL_ERROR_EBUSY;
		}
	}

	*addr = reinterpret_cast<void*>(out_addr);

	LOGF("\t out_addr  = 0x%016" PRIx64 "\n", out_addr);

	return OK;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void TestSetGpuRangeCallback(void (*callback)(bool, uint64_t, size_t)) {
	g_test_gpu_range = callback;
}

void TestBeforeNextBackingMap(callback_func_t callback) {
	g_test_before_backing_map = callback;
}

void TestSetBackingReadCallback(callback_func_t callback) {
	g_test_backing_read = callback;
}

bool TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size) {
	std::shared_lock state(g_memory_state_mutex);
	return g_guest_address_space->ContainsFree(vaddr, size);
}

bool TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->Owns(vaddr, size);
}

bool TestGuestBackingOutsideAddressSpace() {
	return !g_guest_address_space->OverlapsOwned(g_guest_address_space->GetBackingBase(),
	                                             g_guest_address_space->GetBackingSize());
}

uint64_t TestGuestFreeRangeVisits() {
	return g_test_free_range_visits.load(std::memory_order_relaxed);
}

uint64_t TestDirectMappingCount() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_physical_memory->GetMappings().size();
}

uint64_t TestFlexibleMappingCount() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_flexible_memory->GetMappings().size();
}

uint64_t TestFlexibleBackingHighWater() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_flexible_memory->TestBackingHighWater();
}

uint64_t TestBackingBytesZeroed() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_test_backing_bytes_zeroed;
}

uint64_t TestGuestBackingSize() {
	return g_guest_address_space->GetBackingSize();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool TestWindowsBackingViewModes() {
	constexpr uint64_t size = 0x10000;
	GuestBackingStore backing(size);
	void* placeholder = VirtualAlloc2(GetCurrentProcess(), nullptr, size,
	                                  MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
	                                  nullptr, 0);
	if (placeholder == nullptr) {
		return false;
	}
	const auto address = reinterpret_cast<uint64_t>(placeholder);
	bool valid = true;
	for (auto [mode, protection]: std::array {
	         std::pair {VirtualMemory::Mode::NoAccess, DWORD {PAGE_NOACCESS}},
	         std::pair {VirtualMemory::Mode::Read, DWORD {PAGE_READONLY}},
	         std::pair {VirtualMemory::Mode::ReadWrite, DWORD {PAGE_READWRITE}},
	         std::pair {VirtualMemory::Mode::ExecuteReadWrite, DWORD {PAGE_EXECUTE_READWRITE}}}) {
		if (!backing.MapFixed(address, size, 0, mode)) {
			valid = false;
			break;
		}
		MEMORY_BASIC_INFORMATION info {};
		// A no-access view is mapped read-write and then protected.
		const DWORD map_protection =
		    protection == PAGE_NOACCESS ? DWORD {PAGE_READWRITE} : protection;
		valid = VirtualQuery(placeholder, &info, sizeof(info)) != 0 && info.Type == MEM_MAPPED &&
		        info.Protect == protection && info.AllocationProtect == map_protection && valid;
		backing.Unmap(address, size);
	}
	return VirtualFree(placeholder, 0, MEM_RELEASE) != 0 && valid;
}
#endif

bool TestGuestFreeRangeBounds() {
	return GuestFreeRangeContains(0x10000, 0x20000, 0x18000, 0x4000) &&
	       !GuestFreeRangeContains(0x10000, 0x20000, 0x40000, 0x4000);
}
#endif

int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size) {
	PRINT_NAME();

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr      = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     vaddr, flags, info_size);

	if (info == nullptr || info_size != sizeof(VirtualQueryInfo) || (flags != 0 && flags != 1)) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualRanges::Range candidate {};
	std::shared_lock     state(g_memory_state_mutex);
	if (!g_virtual_ranges->Query(vaddr, flags, &candidate)) {
		return KERNEL_ERROR_EACCES;
	}
	PhysicalMemory::AllocatedBlock block {};
	const bool automatic = candidate.type == VirtualRangeType::Direct &&
	                       IsAmmMemoryRange(candidate.start, candidate.size) &&
	                       g_physical_memory->Find(candidate.offset, &block) &&
	                       block.kind == PhysicalMemory::AllocationKind::Automatic;
	state.unlock();

	std::memset(info, 0, sizeof(VirtualQueryInfo));
	info->start        = candidate.start;
	info->end          = candidate.start + candidate.size;
	info->offset       = candidate.offset;
	info->protection   = candidate.protection;
	info->memory_type  = candidate.memory_type;
	info->is_flexible  = (candidate.type == VirtualRangeType::Flexible ? 1 : 0);
	info->is_direct    = (candidate.type == VirtualRangeType::Direct ? 1 : 0);
	info->is_stack     = (candidate.type == VirtualRangeType::Stack ? 1 : 0);
	info->is_pooled    = (IsPooledRangeType(candidate.type) ? 1 : 0);
	info->is_committed = (IsCommittedRangeType(candidate.type) ? 1 : 0);
	info->is_gpu_prt   = candidate.type == VirtualRangeType::Prt;
	info->amm_usage    = automatic;
	CopyVirtualRangeName(info->name, candidate.name);

	static std::atomic<uint32_t> log_count {0};
	if (log_count.fetch_add(1) < 64) {
		LOGF("\t start       = 0x%016" PRIx64 "\n"
		     "\t end         = 0x%016" PRIx64 "\n"
		     "\t offset      = 0x%016" PRIx64 "\n"
		     "\t protection  = 0x%08" PRIx32 "\n"
		     "\t memory_type = %d\n"
		     "\t flexible    = %d\n"
		     "\t direct      = %d\n"
		     "\t name        = %s\n",
		     static_cast<uint64_t>(info->start), static_cast<uint64_t>(info->end), info->offset,
		     info->protection, info->memory_type, static_cast<int>(info->is_flexible),
		     static_cast<int>(info->is_direct), info->name);
	}

	return OK;
}

int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end) {
	PRINT_NAME();

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n", vaddr);

	VirtualRanges::Range candidate {};
	{
		std::shared_lock state(g_memory_state_mutex);
		if (!g_virtual_ranges->Query(vaddr, 0, &candidate)) {
			return KERNEL_ERROR_EACCES;
		}
	}

	uint64_t stack_start = 0;
	uint64_t stack_end   = 0;
	if (candidate.type == VirtualRangeType::Stack) {
		stack_start = candidate.start;
		stack_end   = candidate.start + candidate.size;
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(stack_start);
	}

	if (end != nullptr) {
		*end = reinterpret_cast<void*>(stack_end);
	}

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t end   = 0x%016" PRIx64 "\n",
	     stack_start, stack_end);

	return OK;
}

int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       available = g_flexible_memory->Available();
	state.unlock();
	*size = available;

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*size = FlexibleMemory::Size();

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

static int ProgramProtection(VirtualMemory::Mode mode) {
	const auto protection = static_cast<int>(mode);
	if ((protection & ~(PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
		EXIT("unsupported program-memory protection: 0x%08x\n", protection);
	}
	return protection;
}

static std::vector<VirtualRanges::Range> RequireGuestRuntimeMemory(uint64_t vaddr, uint64_t size) {
	std::vector<VirtualRanges::Range> ranges;
	if (g_virtual_ranges == nullptr || !g_virtual_ranges->QuerySpan(vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(), [](const auto& range) {
		    return range.type != VirtualRangeType::Code && range.type != VirtualRangeType::Runtime;
	    })) {
		EXIT("guest runtime range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	return ranges;
}

static uint64_t AllocateGuestRuntimeMemory(uint64_t search_addr, uint64_t size,
                                           VirtualMemory::Mode mode, const char* name,
                                           VirtualRangeType type, bool fixed) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (size == 0 || size > UINT64_MAX - (GuestPageSize - 1u) || name == nullptr ||
	    (fixed && (search_addr == 0 || (search_addr & (GuestPageSize - 1u)) != 0))) {
		return 0;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto vaddr =
	    fixed ? search_addr : FindGuestFreeRange(search_addr, mapped_size, GuestPageSize);
	if (vaddr == 0 || g_virtual_ranges->HasOverlap(vaddr, mapped_size)) {
		return 0;
	}
	UnmapGpuRange(vaddr, mapped_size);
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_guest_address_space->Commit(vaddr, mapped_size, mode)) {
			return 0;
		}
		if (!g_virtual_ranges->Add(vaddr, mapped_size, 0, ProgramProtection(mode), 0, type, name)) {
			EXIT_IF(!g_guest_address_space->ReleaseCommitted(vaddr, mapped_size));
			return 0;
		}
	}
	MapGpuRange(vaddr, mapped_size);
	return vaddr;
}

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Code, false);
}

void ChargeFlexibleMemory(uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	std::lock_guard                       state(g_memory_state_mutex);
	g_flexible_memory->Charge(size);
}

void ReleaseFlexibleMemory(uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	std::lock_guard                       state(g_memory_state_mutex);
	g_flexible_memory->Release(size);
}

void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto ranges = RequireGuestRuntimeMemory(vaddr, size);
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Code; })) {
		EXIT("program-memory range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}

	const auto host_mode = VirtualMemory::IsExecute(mode) ? VirtualMemory::Mode::ExecuteReadWrite
	                                                      : VirtualMemory::Mode::ReadWrite;
	std::lock_guard state(g_memory_state_mutex);
	EXIT_IF(!g_guest_address_space->Protect(vaddr, size, host_mode));
	g_virtual_ranges->Protect(vaddr, size, ProgramProtection(mode));
}

uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name, bool fixed) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Runtime,
	                                  fixed);
}

uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                                  const char* name) {
	const auto vaddr =
	    AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Stack, false);
	if (vaddr != 0 && g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, size);
	}
	return vaddr;
}

bool ProtectGuestMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode,
                        VirtualMemory::Mode* old_mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (vaddr & (GuestPageSize - 1u))) {
		return false;
	}
	const auto aligned_addr = vaddr & ~(GuestPageSize - 1u);
	const auto aligned_size =
	    (size + (vaddr - aligned_addr) + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto ranges = RequireGuestRuntimeMemory(aligned_addr, aligned_size);
	if (old_mode != nullptr) {
		*old_mode = static_cast<VirtualMemory::Mode>(
		    ranges.front().protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC));
	}
	std::lock_guard state(g_memory_state_mutex);
	if (!g_guest_address_space->Protect(aligned_addr, aligned_size, mode)) {
		return false;
	}
	g_virtual_ranges->Protect(aligned_addr, aligned_size, ProgramProtection(mode));
	return true;
}

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	return g_guest_address_space->ProtectTransient(vaddr, size, mode);
}

uint32_t CountGuestHostMappings(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->CountMappedTransient(vaddr, size);
}

bool FreeGuestMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (GuestPageSize - 1u)) {
		return false;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	(void)RequireGuestRuntimeMemory(vaddr, mapped_size);
	UnmapGpuRange(vaddr, mapped_size);
	std::lock_guard state(g_memory_state_mutex);
	return g_guest_address_space->ReleaseCommitted(vaddr, mapped_size) &&
	       g_virtual_ranges->Remove(vaddr, mapped_size);
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int ProtectMemory(const void* addr, size_t len, int prot) {
	g_guest_map_epoch.fetch_add(1, std::memory_order_acq_rel);
	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t prot = 0x%08" PRIx32 "\n",
	     vaddr, static_cast<uint64_t>(len), static_cast<uint32_t>(prot));

	constexpr uint64_t PAGE_SIZE    = 0x4000;
	auto               aligned_addr = vaddr & ~(PAGE_SIZE - 1);
	const auto         page_offset  = vaddr - aligned_addr;
	if (len > UINT64_MAX - (PAGE_SIZE - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	auto aligned_len = (len + page_offset + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);

	if (aligned_len == 0) {
		return OK;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode) ||
	    !g_guest_address_space->Owns(aligned_addr, aligned_len)) {
		return KERNEL_ERROR_EINVAL;
	}
	// AbSwitch MPROTECT_TRACKING: keep the GPU caches coherent before the host protection of these pages
	// is replaced (outside g_memory_state_mutex: InvalidateMemory may wait for the GPU thread).
	if (mode != VirtualMemory::Mode::NoAccess && g_gpu_resources != nullptr &&
	    Common::AbSwitch::Enabled(Common::AbSwitch::MPROTECT_TRACKING)) {
		(void)g_gpu_resources->InvalidateMemory(aligned_addr, aligned_len);
	}
	// Reserved ranges and holes have nothing to protect.
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(aligned_addr, aligned_len, &ranges);
	std::lock_guard state(g_memory_state_mutex);
	// KYTY_DIAG_IMAGE_LOSS: "dmem-mprotect va=<addr> phys=<guest prot> len=<bytes>" on the GPU thread.
	NoteDirectMapEvent(4, aligned_addr, static_cast<uint64_t>(static_cast<uint32_t>(prot)), aligned_len,
	                   static_cast<uint64_t>(mode));
	for (const auto& range: ranges) {
		if (!IsCommittedRangeType(range.type)) continue;
		if (!g_guest_address_space->Protect(range.start, range.size, mode)) {
			EXIT("host memory-protection update failed: addr=0x%016" PRIx64 " size=0x%016" PRIx64
			     " prot=0x%08x\n",
			     range.start, range.size, prot);
		}
		g_virtual_ranges->Protect(range.start, range.size, prot);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return ProtectMemory(addr, len, prot);
}

int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	LOGF("\t type = %d\n", type);
	return ProtectMemory(addr, len, prot);
}

int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t entries         = %p\n"
	     "\t num_entries     = %d\n"
	     "\t num_entries_out = %p\n"
	     "\t flags           = 0x%08" PRIx32 "\n",
	     static_cast<void*>(entries), num_entries, static_cast<void*>(num_entries_out),
	     static_cast<uint32_t>(flags));

	enum MemoryOpTypes {
		MAP_OP_MAP_DIRECT   = 0,
		MAP_OP_UNMAP        = 1,
		MAP_OP_PROTECT      = 2,
		MAP_OP_MAP_FLEXIBLE = 3,
		MAP_OP_TYPE_PROTECT = 4,
	};

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	int processed = 0;

	for (int i = 0; i < num_entries; i++, processed++) {
		auto* entry = &entries[i];

		LOGF("\t [%d] start = %p, offset = 0x%016" PRIx64 ", length = 0x%016" PRIx64
		     ", prot = 0x%02" PRIx32 ", type = 0x%02" PRIx32 ", op = %d\n",
		     i, entry->start, entry->offset, entry->length,
		     static_cast<uint32_t>(entry->protection), static_cast<uint32_t>(entry->type),
		     entry->operation);

		if (entry->length == 0 || entry->operation < MAP_OP_MAP_DIRECT ||
		    entry->operation > MAP_OP_TYPE_PROTECT) {
			break;
		}

		int result = OK;
		switch (entry->operation) {
			case MAP_OP_MAP_DIRECT:
				result = MapDirectMemory(&entry->start, entry->length, entry->protection, flags,
				                         static_cast<int64_t>(entry->offset), 0, "anon");
				break;
			case MAP_OP_UNMAP:
				result = UnmapMemory(reinterpret_cast<uint64_t>(entry->start), entry->length);
				break;
			case MAP_OP_PROTECT:
			case MAP_OP_TYPE_PROTECT:
				result = ProtectMemory(entry->start, entry->length, entry->protection);
				break;
			case MAP_OP_MAP_FLEXIBLE:
				result = MapFlexibleMemory(&entry->start, entry->length, entry->protection, flags,
				                           "anon");
				break;
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			if (num_entries_out != nullptr) {
				*num_entries_out = processed;
			}
			return result;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	return (processed == num_entries ? OK : KERNEL_ERROR_EINVAL);
}

int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out) {
	constexpr int GUEST_MAP_FIXED = 0x10;
	return KernelBatchMap2(entries, num_entries, num_entries_out, GUEST_MAP_FIXED);
}

static bool IsAligned(uint64_t value, uint64_t alignment) {
	return alignment == 0 || (value & (alignment - 1u)) == 0;
}

static void MemoryPoolSubtractCommitted(uint64_t len) {
	// Writers are serialized by g_memory_operation_mutex; readers take no lock.
	const auto current = g_memory_pool_committed.load(std::memory_order_relaxed);
	EXIT_IF(len > current);
	g_memory_pool_committed.store(current - len, std::memory_order_relaxed);
}

int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t POOL_PAGE_SIZE = 0x10000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (POOL_PAGE_SIZE - 1u)) != 0 || phys_addr_out == nullptr ||
	    (alignment != 0 &&
	     (!std::has_single_bit(alignment) || (alignment & (POOL_PAGE_SIZE - 1u)) != 0))) {
		return KERNEL_ERROR_EINVAL;
	}
	if (static_cast<uint64_t>(search_end - search_start) < len) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto effective_alignment = (alignment != 0 ? alignment : POOL_PAGE_SIZE);
	uint64_t   phys_addr           = 0;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_physical_memory->Alloc(static_cast<uint64_t>(search_start),
		                              static_cast<uint64_t>(search_end), len, effective_alignment,
		                              &phys_addr, 0, PhysicalMemory::AllocationKind::Pooled)) {
			return KERNEL_ERROR_ENOMEM;
		}
		g_pooled_memory->Expand(phys_addr, len);
	}
	*phys_addr_out = static_cast<int64_t>(phys_addr);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t phys_addr    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(len), static_cast<uint64_t>(alignment),
	     phys_addr);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr_in   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t addr_out  = %p\n",
	     reinterpret_cast<uint64_t>(addr_in), static_cast<uint64_t>(len),
	     static_cast<uint64_t>(alignment), static_cast<uint32_t>(flags),
	     static_cast<void*>(addr_out));

	constexpr uint64_t POOL_RESERVE_ALIGNMENT = 0x200000;

	if (addr_out == nullptr || len == 0 || !IsAligned(len, POOL_RESERVE_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 &&
	    (!std::has_single_bit(alignment) || !IsAligned(alignment, POOL_RESERVE_ALIGNMENT))) {
		return KERNEL_ERROR_EINVAL;
	}

	void*      out_addr          = addr_in;
	const auto reserve_alignment = (alignment != 0 ? alignment : POOL_RESERVE_ALIGNMENT);
	const int  ret = KernelReserveVirtualRange(&out_addr, len, flags, reserve_alignment);
	if (ret == OK) {
		{
			// The reservation may merge with a neighboring one, so only its own span changes type.
			std::lock_guard state(g_memory_state_mutex);
			EXIT_IF(!g_virtual_ranges->ReplaceSpan(reinterpret_cast<uint64_t>(out_addr), len,
			                                       VirtualRangeType::Reserved, 0, 0, 0,
			                                       VirtualRangeType::PoolReserved, "anon"));
		}
		*addr_out = out_addr;
		LOGF("\t out_addr  = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(out_addr));
	}

	return ret;
}

int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t type  = 0x%08" PRIx32 "\n"
	     "\t prot  = 0x%08" PRIx32 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len), static_cast<uint32_t>(type),
	     static_cast<uint32_t>(prot), static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;
	constexpr int      PROT_CPU_EXEC         = 0x04;

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT) ||
	    !IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || (prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}

	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EINVAL;
	}
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EBUSY;
	}

	{
		std::lock_guard                    state(g_memory_state_mutex);
		std::vector<PooledMemory::Mapping> mappings;
		if (!g_pooled_memory->Allocate(vaddr, len, &mappings)) {
			return KERNEL_ERROR_ENOMEM;
		}
		// Validation precedes the first backing map; failing after it is an emulator fault.
		for (const auto& mapping: mappings) {
			auto failure_reason = GuestBackingStore::FailureReason::None;
			if (!g_guest_address_space->MapBacking(mapping.vaddr, mapping.size, mapping.phys_addr,
			                                       mode, &failure_reason)) {
				EXIT("failed to map pooled memory: %s\n",
				     GuestBackingStore::GetFailureReasonName(failure_reason));
			}
			DeadCensusMap(mapping.vaddr, mapping.phys_addr, mapping.size); // KYTY_UNMAP_DEAD_CENSUS.
		}
		for (const auto& range: ranges) {
			EXIT_IF(!g_virtual_ranges->ReplaceSpan(range.start, range.size,
			                                       VirtualRangeType::PoolReserved, 0, prot, type,
			                                       VirtualRangeType::Pooled, range.name));
		}
	}

	MapGpuRange(vaddr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, len);
	}

	g_memory_pool_committed.fetch_add(len, std::memory_order_relaxed);

	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len),
	     static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;

	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (!IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || UINT64_MAX - vaddr < len) {
		return KERNEL_ERROR_EINVAL;
	}
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EACCES;
	}

	UnmapGpuRanges(ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			if (range.type == VirtualRangeType::Pooled) {
				UnmapMemoryOwner(range, true);
			}
		}
	}
	FreeCallbacks(ranges);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	enum MemoryPoolOp {
		POOL_OP_COMMIT       = 1,
		POOL_OP_DECOMMIT     = 2,
		POOL_OP_PROTECT      = 3,
		POOL_OP_TYPE_PROTECT = 4,
		POOL_OP_MOVE         = 5,
	};

	int processed = 0;
	int result    = OK;

	for (int i = 0; i < num_entries; i++, processed++) {
		const auto& entry = entries[i];
		switch (entry.op) {
			case POOL_OP_COMMIT:
				result = KernelMemoryPoolCommit(entry.commit.addr, entry.commit.len,
				                                entry.commit.type, entry.commit.prot, entry.flags);
				break;
			case POOL_OP_DECOMMIT:
				result =
				    KernelMemoryPoolDecommit(entry.decommit.addr, entry.decommit.len, entry.flags);
				break;
			case POOL_OP_PROTECT:
				result = KernelMprotect(entry.protect.addr, entry.protect.len, entry.protect.prot);
				break;
			case POOL_OP_TYPE_PROTECT:
				result = KernelMtypeprotect(entry.type_protect.addr, entry.type_protect.len,
				                            entry.type_protect.type, entry.type_protect.prot);
				break;
			case POOL_OP_MOVE:
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			break;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	(void)flags;
	return result;
}

int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size) {
	PRINT_NAME();

	if (output == nullptr && output_size != 0) {
		return KERNEL_ERROR_EFAULT;
	}

	KernelMemoryPoolBlockStats stats {};
	constexpr uint64_t         BLOCK_SIZE = 0x10000;
	const uint64_t             committed  = g_memory_pool_committed.load(std::memory_order_relaxed);
	std::shared_lock           state(g_memory_state_mutex);
	const uint64_t             available = g_pooled_memory->Available();
	state.unlock();

	stats.available_flushed_blocks = static_cast<int32_t>(available / BLOCK_SIZE);
	stats.available_cached_blocks  = 0;
	stats.allocated_flushed_blocks = static_cast<int32_t>(committed / BLOCK_SIZE);
	stats.allocated_cached_blocks  = 0;

	const auto copy_size = std::min(output_size, sizeof(stats));
	if (copy_size != 0) {
		std::memcpy(output, &stats, copy_size);
	}

	return OK;
}

DebugStats GetDebugStats() {
	DebugStats stats;
	stats.direct_total       = PhysicalMemory::Size();
	stats.flexible_total     = FlexibleMemory::Size();
	stats.pool_committed     = g_memory_pool_committed.load(std::memory_order_relaxed);
	stats.cpu_page_entries_total = g_cpu_table_memory / MAPPING_TABLE_SIZE;
	stats.gpu_page_entries_total = g_gpu_table_memory / MAPPING_TABLE_SIZE;
	std::shared_lock state(g_memory_state_mutex);
	if (g_physical_memory != nullptr) {
		for (const auto& [start, block]: g_physical_memory->GetPhysicalBlocks()) {
			switch (block.kind) {
				case PhysicalMemory::AllocationKind::Direct:
					stats.direct_allocated += block.size;
					break;
				case PhysicalMemory::AllocationKind::Pooled:
					stats.pooled_allocated += block.size;
					break;
				case PhysicalMemory::AllocationKind::Automatic:
					stats.automatic_allocated += block.size;
					break;
			}
		}
		for (const auto& [vaddr, mapping]: g_physical_memory->GetMappings()) {
			stats.direct_mapped += mapping.size;
		}
	}
	if (g_flexible_memory != nullptr) {
		stats.flexible_used = stats.flexible_total - g_flexible_memory->Available();
	}
	if (g_virtual_ranges != nullptr) {
		stats.cpu_page_entries = g_virtual_ranges->CountPageTableEntries(false);
		stats.gpu_page_entries = g_virtual_ranges->CountPageTableEntries(true);
	}
	return stats;
}

} // namespace Libs::LibKernel::Memory
