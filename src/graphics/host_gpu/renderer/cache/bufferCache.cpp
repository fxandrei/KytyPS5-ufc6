#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/abSwitch.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/flipStats.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/command_processor/uconfigReadbackProbe.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/faultAhead.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/protectProbe.h"
#include "graphics/host_gpu/protectTally.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <smmintrin.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB = 1024 * 1024;
constexpr uint64_t LargeInvalidationReadbackBytes = MiB;
// KYTY_STAGE_LARGE_INVALIDATION_READBACKS (bufferCache.h): the size of its own staging ring, and
// the bounds of KYTY_STAGE_INVALIDATION_MIN_KIB.
constexpr uint64_t InvalidationStageBytes  = 64 * MiB;
constexpr uint64_t StageInvalidationMinKib = 4;
constexpr uint64_t StageInvalidationMaxKib = 64 * 1024;

// Both variables, read once per process.
const BufferCache::StageInvalidations g_stage_invalidations =
    BufferCache::ParseStageInvalidations(std::getenv("KYTY_STAGE_LARGE_INVALIDATION_READBACKS"));
const uint64_t g_stage_invalidation_bytes =
    BufferCache::ParseStageInvalidationBytes(std::getenv("KYTY_STAGE_INVALIDATION_MIN_KIB"));
// KYTY_STAGE_INVALIDATION_RACE=0 turns the in-place read during the staged wait off.
const bool g_stage_invalidation_race = [] {
	const char* text = std::getenv("KYTY_STAGE_INVALIDATION_RACE");
	return text == nullptr || std::string_view(text) != "0";
}();
// The in-place pieces between two looks at the copy's tick.
constexpr uint64_t StageRacePiece = 64 * 1024;

// Tests only (BufferCache::m_stage_fault): the source of a staged copy one cache line off, inside
// the buffer.
void ShiftStagedSource(vk::BufferCopy& copy, uint64_t buffer_size) noexcept {
	if (copy.srcOffset + copy.size + 64 <= buffer_size) {
		copy.srcOffset += 64;
	} else if (copy.srcOffset >= 64) {
		copy.srcOffset -= 64;
	}
}

// KYTY_BUFFER_REGROW (BufferCache::RegrowConfig). The clamps keep a setting from corrupting or
// flooding the cache: a leap that is not a multiple of the caching page would shift every page
// table entry of the buffer by the remainder, and a minimum of 0 would pad every growing join
// until the neighbourhood is one allocation.
constexpr uint64_t RegrowLeapMin       = 2 * MiB; // The stream leap of ResolveOverlaps.
constexpr uint64_t RegrowLeapMax       = 64 * MiB;
constexpr uint64_t RegrowMinFloorMiB   = 16;
constexpr uint64_t RegrowMinDefaultMiB = 64;
// The create line's default threshold (buffer-regrow REVIEW D3: every create of at least 64 MiB),
// lowered to the leap's minimum size when that is smaller (BufferCache::ParseRegrowConfig).
constexpr uint64_t RegrowLogDefault    = 64 * MiB;
constexpr uint64_t RegrowMaxMiB        = 1024 * 1024; // Keeps the byte counts far from overflow.

// The decimal number `text` starts with; `fallback` when unset, empty or not a number.
uint64_t EnvironmentNumber(const char* text, uint64_t fallback) noexcept {
	if (text == nullptr || *text < '0' || *text > '9') {
		return fallback;
	}
	return std::strtoull(text, nullptr, 10);
}

// KYTY_COUNT_TRACE=<file>: the report file, opened by the first query.
std::FILE* CountTraceFile() noexcept {
	static std::FILE* file = [] {
		const char* path = std::getenv("KYTY_COUNT_TRACE");
		return path != nullptr && *path != '\0' ? std::fopen(path, "w") : nullptr;
	}();
	return file;
}

// KYTY_COUNT_TRACE: the offsets of the first nonzero byte and past the last one, {0, 0} if none.
std::pair<uint64_t, uint64_t> NonzeroBounds(const uint8_t* bytes, uint64_t size) noexcept {
	uint64_t begin = 0;
	for (uint64_t word = 0; begin + sizeof(word) <= size; begin += sizeof(word)) {
		std::memcpy(&word, bytes + begin, sizeof(word));
		if (word != 0) {
			break;
		}
	}
	while (begin < size && bytes[begin] == 0) {
		begin++;
	}
	if (begin == size) {
		return {0, 0};
	}
	uint64_t end = size;
	for (uint64_t word = 0; end >= begin + sizeof(word); end -= sizeof(word)) {
		std::memcpy(&word, bytes + end - sizeof(word), sizeof(word));
		if (word != 0) {
			break;
		}
	}
	while (end > begin && bytes[end - 1] == 0) {
		end--;
	}
	return {begin, end};
}

// Reads device memory mapped through the BAR, which is write-combined: plain loads are uncached
// one at a time (about 30 MB/s), while streaming loads fetch a whole 64-byte line per request.
// Hands the bytes to `sink` in pieces of at most 4 KiB, as (bytes, offset, size).
template <typename Sink>
void ReadWriteCombined(const uint8_t* source, uint64_t size, Sink&& sink) {
	// Written by the line loop below before sink() sees it; zero-filling 4 KiB per call cost about
	// a third of this function.
	alignas(64) std::array<uint8_t, 4096 + 128> lines;
	uint64_t                                    done = 0;
	while (done < size) {
		const auto  piece = std::min<uint64_t>(size - done, 4096);
		const auto* from  = source + done;
		const auto  first = reinterpret_cast<uintptr_t>(from) & ~uintptr_t {63};
		const auto  last  = (reinterpret_cast<uintptr_t>(from) + piece + 63) & ~uintptr_t {63};
		auto*       to    = reinterpret_cast<__m128i*>(lines.data());
		for (auto line = first; line < last; line += 64) {
			const auto* in = reinterpret_cast<__m128i*>(line);
			_mm_store_si128(to++, _mm_stream_load_si128(in));
			_mm_store_si128(to++, _mm_stream_load_si128(in + 1));
			_mm_store_si128(to++, _mm_stream_load_si128(in + 2));
			_mm_store_si128(to++, _mm_stream_load_si128(in + 3));
		}
		sink(lines.data() + (reinterpret_cast<uintptr_t>(from) - first), done, piece);
		done += piece;
	}
}
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

// KYTY_VERIFY_READ_FAST_PATH (AbSwitch READ_BINDING_FAST_PATH), read once at startup so the hot path
// tests no static guard.
const bool g_verify_read_fast_path = std::getenv("KYTY_VERIFY_READ_FAST_PATH") != nullptr;

// KYTY_VERIFY_READ_FAST_PATH: checked fast-path decisions, and those a CPU write overtook before the
// full path ran (the race UPLOAD_PRECHECK accepts: the write is for later commands). GPU thread only.
void NoteReadFastPathVerify(bool overtaken) {
	static uint64_t checked = 0;
	static uint64_t late    = 0;
	++checked;
	late += overtaken ? 1u : 0u;
	if ((checked & 0xfffffu) == 0) {
		std::printf("read-fast-path verify: %" PRIu64 " checked, %" PRIu64
		            " overtaken by a CPU write, 0 mismatches\n",
		            checked, late);
		std::fflush(stdout);
	}
}

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                          StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                          vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary =
	    std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0, usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

// KYTY_TRACE_WRITES=<n>: print the first n distinct shader-written buffer bindings, which mark
// their whole range GPU-written.
void TraceWrittenBinding(uint64_t vaddr, uint64_t size) {
	static const int limit = [] {
		const char* value = std::getenv("KYTY_TRACE_WRITES");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	if (limit <= 0) {
		return;
	}
	static std::mutex                              mutex;
	static std::set<std::pair<uint64_t, uint64_t>> seen;
	std::scoped_lock                               lock(mutex);
	if (static_cast<int>(seen.size()) >= limit || !seen.emplace(vaddr, size).second) {
		return;
	}
	std::printf("written binding 0x%" PRIx64 " size 0x%" PRIx64 " (%" PRIu64 " KiB)\n", vaddr, size,
	            size / 1024);
}

// KYTY_SRT_DIRTY_STATS (diagnostic, 2026-11-19): shader-written bindings by writer shader.
void NoteWrittenBindingStats(uint64_t writer, uint64_t size) {
	struct Entry {
		uint64_t n = 0, bytes = 0, max = 0;
	};
	static std::mutex                          mutex;
	static std::unordered_map<uint64_t, Entry> entries;
	static Entry                               total;
	static int64_t                             window_start = 0;
	const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	std::scoped_lock lock(mutex);
	if (window_start == 0) {
		window_start = now;
	}
	for (auto* e: {&entries[writer], &total}) {
		e->n++;
		e->bytes += size;
		e->max = std::max(e->max, size);
	}
	if (now - window_start < 5'000'000'000) {
		return;
	}
	const double s = static_cast<double>(now - window_start) / 1e9;
	std::printf("write-stats: %.1fs bindings/s=%.0f MB/s=%.0f max_kib=%" PRIu64 "\n", s,
	            static_cast<double>(total.n) / s, static_cast<double>(total.bytes) / 1e6 / s,
	            total.max / 1024);
	std::vector<std::pair<uint64_t, Entry>> sorted(entries.begin(), entries.end());
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
	for (size_t i = 0; i < sorted.size() && i < 12; i++) {
		const auto& [hash, e] = sorted[i];
		std::printf("write-stats:   writer %016" PRIx64 " n/s=%.1f MB/s=%.1f avg_kib=%.1f "
		            "max_kib=%" PRIu64 "\n",
		            hash, static_cast<double>(e.n) / s, static_cast<double>(e.bytes) / 1e6 / s,
		            static_cast<double>(e.bytes) / 1024.0 / static_cast<double>(e.n), e.max / 1024);
	}
	std::fflush(stdout);
	entries.clear();
	total        = {};
	window_start = now;
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset             = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto               command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = destination_offset;
		before.size                = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		NoteRecordedUse(buffer);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto&                buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	const auto size_pages   = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id   = m_lru_cache.Insert(id, m_gc_tick);
		buffer.lru_tick = m_gc_tick;
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset, size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

void BufferCache::RecordGpuWrite(uint64_t vaddr, uint64_t size, const Buffer& dest, const BufferWriteOrigin* origin) {
	// SynchronizeBufferFromImage notes its image copies as image-sync, with the image.
	if (!m_trace_events.empty() &&
	    (origin == nullptr || std::strcmp(origin->site, "image-download") != 0)) [[unlikely]] {
		NoteTraceEvent(origin != nullptr ? origin->site : "gpu-write", vaddr, vaddr + size,
		               origin != nullptr ? origin->input : 0, origin != nullptr ? origin->submit : 0,
		               origin != nullptr ? origin->packet : "");
	}
	if (!m_write_origins.empty()) [[unlikely]] {
		auto& trace = m_write_origins[m_next_gpu_write];
		trace = origin ? *origin : BufferWriteOrigin{};
		trace.native = std::bit_cast<uint64_t>(static_cast<VkBuffer>(dest.Handle()));
		trace.offset = dest.Offset(vaddr);
		trace.sequence = NextWriteTraceSequence();
		trace.record_tick = m_scheduler.CurrentTick();
	}
	if (m_write_extras) [[unlikely]] {
		if (!m_write_notes.empty()) {
			// KYTY_REFRESH_CENSUS: the site and input of the ring slot taken below.
			m_write_notes[m_next_gpu_write] = {origin != nullptr ? origin->site : "gpu-write",
			                                   origin != nullptr ? origin->packet : "none",
			                                   origin != nullptr ? origin->input : 0,
			                                   diag_fill_words, diag_fill_value};
		}
		if (m_write_history_on) {
			// KYTY_STALE_REFRESH, before the write takes its ring slot.
			NoteWriteHistory(vaddr, size, origin);
		}
	}
	auto& slot           = m_gpu_writes[m_next_gpu_write];
	m_evicted_write_tick = std::max(m_evicted_write_tick, slot.tick);
	slot                 = {vaddr, vaddr + size, m_scheduler.CurrentTick(), diag_writer};
	m_next_gpu_write     = (m_next_gpu_write + 1) % GPU_WRITE_RING;
	m_gpu_write_total++;
	if (m_next_gpu_write == m_first_unretagged) {
		// More than a ring of writes without a draw: the oldest unretagged one was just evicted.
		m_first_unretagged = m_next_gpu_write;
	}
}

uint32_t BufferCache::GpuWritesSince(uint64_t begin, uint64_t end, uint64_t since,
                                     bool* lost) const noexcept {
	const uint64_t recorded = m_gpu_write_total > since ? m_gpu_write_total - since : 0;
	*lost                   = recorded > GPU_WRITE_RING;
	const auto count        = static_cast<size_t>(std::min<uint64_t>(recorded, GPU_WRITE_RING));
	uint32_t   overlapping  = 0;
	for (size_t i = 0; i < count; i++) {
		const auto& write = m_gpu_writes[(m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING];
		overlapping      += write.begin < end && begin < write.end ? 1u : 0u;
	}
	return overlapping;
}

void BufferCache::RetagGpuWrites() {
	const auto tick = m_scheduler.CurrentTick();
	for (auto slot = m_first_unretagged; slot != m_next_gpu_write;
	     slot      = (slot + 1) % GPU_WRITE_RING) {
		m_gpu_writes[slot].tick = std::max(m_gpu_writes[slot].tick, tick);
	}
	m_first_unretagged = m_next_gpu_write;
	if (m_write_history_on) [[unlikely]] {
		RetagWriteHistory(tick); // KYTY_STALE_REFRESH
	}
	// The uses noted since the last call were recorded by now, at this tick or earlier. A reused
	// slot's new buffer only gets a later tick than needed.
	for (const auto id: m_pending_uses) {
		if (auto* buffer = m_slot_buffers.try_get(id);
		    buffer != nullptr && buffer->use_tick == PENDING_USE) {
			buffer->use_tick = tick;
		}
	}
	m_pending_uses.clear();
	if (std::exchange(m_bda_pending, false)) {
		m_bda_tick = tick;
	}
}

// KYTY_REFRESH_CENSUS (2026-12-24), see bufferCache.h. Writes recorded before this call keep an
// empty site and count as "others".
void BufferCache::EnableWriteNotes() {
	if (m_write_notes.empty()) {
		m_write_notes.assign(GPU_WRITE_RING, WriteNote {});
		m_write_extras = true;
	}
}

BufferCache::RangeWrites BufferCache::WritesIntoRange(uint64_t begin, uint64_t end,
                                                      uint64_t since) const {
	RangeWrites    result;
	const uint64_t recorded = m_gpu_write_total > since ? m_gpu_write_total - since : 0;
	result.lost             = recorded > GPU_WRITE_RING;
	const auto count        = static_cast<size_t>(std::min<uint64_t>(recorded, GPU_WRITE_RING));
	// The clipped content writes, for the union.
	std::array<std::pair<uint64_t, uint64_t>, 64> pieces;
	size_t                                        piece_count = 0;
	size_t                                        newest      = 0;
	uint64_t                                      lo          = UINT64_MAX;
	for (size_t i = 0; i < count; i++) {
		const size_t slot   = (m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING;
		const auto&  write  = m_gpu_writes[slot];
		if (write.begin >= end || begin >= write.end) {
			continue;
		}
		const auto note = !m_write_notes.empty() ? m_write_notes[slot] : WriteNote {};
		if (std::strcmp(note.site, "buffer-merge") == 0) {
			result.merges++;
			continue;
		}
		if (std::strcmp(note.site, "image-download") == 0) {
			result.downloads++;
			continue;
		}
		result.content++;
		if (std::strcmp(note.site, "gpu-fill") == 0) {
			result.fills++;
		} else if (std::strcmp(note.site, "shader-binding") == 0) {
			result.bindings++;
		} else if (std::strncmp(note.site, "copy-from-", 10) == 0) {
			result.copies++;
		} else {
			result.others++;
		}
		const uint64_t piece_begin = std::max(write.begin, begin);
		const uint64_t piece_end   = std::min(write.end, end);
		lo                         = std::min(lo, piece_begin);
		result.hi                  = std::max(result.hi, piece_end);
		if (piece_count < pieces.size()) {
			pieces[piece_count++] = {piece_begin, piece_end};
		} else {
			result.approximate = true;
		}
		if (newest < result.newest.size()) {
			result.newest[newest++] = {write.begin,     write.end,       write.writer,
			                           note.input,      note.site,       note.packet,
			                           note.fill_words, note.fill_value};
		}
	}
	if (result.content == 0) {
		return result;
	}
	result.lo = lo;
	if (result.approximate) {
		result.union_bytes = result.hi - result.lo;
		return result;
	}
	std::sort(pieces.begin(), pieces.begin() + piece_count);
	uint64_t covered_to = 0;
	for (size_t i = 0; i < piece_count; i++) {
		const auto [piece_begin, piece_end] = pieces[i];
		if (piece_end > covered_to) {
			result.union_bytes += piece_end - std::max(piece_begin, covered_to);
			covered_to          = piece_end;
		}
	}
	return result;
}

// KYTY_STALE_REFRESH (2026-12-23) write history, see bufferCache.h. Nothing below runs, and no
// member it writes is touched, until EnableGpuWriteHistory was called.
void BufferCache::EnableGpuWriteHistory() {
	if (m_write_history_on) {
		return;
	}
	m_write_history_on = true;
	m_write_extras     = true;
	m_history_sites.assign(GPU_WRITE_RING, nullptr);
	// Ring slots fill in order, so a used newest slot means writes were recorded before this call.
	// Those are in neither history: stay Unknown instead of answering from a part of the writes.
	m_history_incomplete =
	    m_gpu_writes[(m_next_gpu_write + GPU_WRITE_RING - 1) % GPU_WRITE_RING].end != 0;
	if (m_history_incomplete) {
		std::printf("stale-refresh: the GPU write history was enabled after the first GPU write; "
		            "every buffer-write answer stays unknown\n");
		std::fflush(stdout);
	}
}

void BufferCache::NoteWriteHistory(uint64_t vaddr, uint64_t size,
                                   const BufferWriteOrigin* origin) {
	const char* site  = origin != nullptr ? origin->site : "gpu-write";
	const bool  merge = std::strcmp(site, "buffer-merge") == 0;
	// The ring slot RecordGpuWrite takes right after this call.
	m_history_sites[m_next_gpu_write] = merge ? nullptr : site;
	if (m_history_unretagged == GPU_WRITE_RING) {
		// It replaces a write that was never re-tagged: the ring alone is no exact answer until
		// the next re-tag has bounded that write's tick.
		m_history_ring_lost = true;
	} else {
		m_history_unretagged++;
	}
	if (size == 0) {
		return;
	}
	const uint64_t tick       = m_scheduler.CurrentTick();
	const uint64_t end        = vaddr + size;
	const uint64_t block_size = uint64_t {1} << HISTORY_BLOCK_BITS;
	for (uint64_t block = vaddr >> HISTORY_BLOCK_BITS; block <= (end - 1) >> HISTORY_BLOCK_BITS;
	     block++) {
		auto& entry = m_history_blocks[block];
		if (merge) {
			entry.merge_tick    = std::max(entry.merge_tick, tick);
			entry.merge_pending = true;
			entry.has_merge     = true;
		} else {
			// A displaced write that the new one contains inside this block loses nothing: every
			// range that met it here meets the new one, whose tick is no older. Any other one joins
			// the hull of the displaced writes.
			const uint64_t block_begin = block << HISTORY_BLOCK_BITS;
			const uint64_t new_begin   = std::max(vaddr, block_begin);
			const uint64_t new_end     = std::min(end, block_begin + block_size);
			if (entry.end != 0) {
				const uint64_t old_begin = std::max(entry.begin, block_begin);
				const uint64_t old_end   = std::min(entry.end, block_begin + block_size);
				if (old_begin < new_begin || old_end > new_end) {
					entry.lost_begin =
					    entry.lost_end != 0 ? std::min(entry.lost_begin, old_begin) : old_begin;
					entry.lost_end  = std::max(entry.lost_end, old_end);
					entry.lost_tick = std::max(entry.lost_tick, entry.tick);
					entry.lost_pending |= entry.pending;
				}
			}
			if (entry.lost_end != 0 && entry.lost_begin >= new_begin && entry.lost_end <= new_end) {
				// The new write contains every displaced one inside this block.
				entry.lost_begin   = 0;
				entry.lost_end     = 0;
				entry.lost_tick    = 0;
				entry.lost_pending = false;
			}
			entry.tick    = tick;
			entry.begin   = vaddr;
			entry.end     = end;
			entry.site    = site;
			entry.pending = true;
		}
		if (!entry.queued) {
			entry.queued = true;
			m_history_retag.push_back(block);
		}
	}
}

void BufferCache::RetagWriteHistory(uint64_t tick) {
	for (const auto block: m_history_retag) {
		auto& entry = m_history_blocks[block];
		if (entry.pending) {
			entry.tick    = std::max(entry.tick, tick);
			entry.pending = false;
		}
		if (entry.lost_pending) {
			entry.lost_tick    = std::max(entry.lost_tick, tick);
			entry.lost_pending = false;
		}
		if (entry.merge_pending) {
			entry.merge_tick    = std::max(entry.merge_tick, tick);
			entry.merge_pending = false;
		}
		entry.queued = false;
	}
	m_history_retag.clear();
	if (m_history_ring_lost || m_history_unretagged == GPU_WRITE_RING) {
		// Writes left the ring before their re-tag, or (a full ring of them) RetagGpuWrites' loop
		// from m_first_unretagged to m_next_gpu_write was empty and raised none. All of them carry
		// at most this tick, so the ring is exact again for the ticks above it.
		m_history_ring_floor = std::max(m_history_ring_floor, tick);
		m_history_ring_lost  = false;
	}
	m_history_unretagged = 0;
}

bool BufferCache::MayHaveGpuWriteSince(uint64_t vaddr, uint64_t size, uint64_t tick,
                                       GpuWriteSince* note) const {
	GpuWriteSince result;
	const auto    answer = [&](GpuWriteSince::State state) {
		result.state = state;
		if (note != nullptr) {
			*note = result;
		}
		return state != GpuWriteSince::State::None;
	};
	if (!m_write_history_on || m_history_incomplete || size == 0) {
		return answer(GpuWriteSince::State::Unknown);
	}
	const uint64_t end   = vaddr + size;
	bool           merge = false;
	// The ring holds every write whose final tick is at least `tick` when the newest tick that
	// left it is older and no write left it before its re-tag since: an exact answer, newest
	// first. Ticks never decrease from oldest to newest; the newest m_history_unretagged entries
	// are not re-tagged yet and count as newer than any tick.
	if (!m_history_ring_lost && tick > m_history_ring_floor && tick > m_evicted_write_tick) {
		result.exact = true;
		for (size_t i = 0; i < GPU_WRITE_RING; i++) {
			const size_t slot  = (m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING;
			const auto&  write = m_gpu_writes[slot];
			if (write.end == 0) {
				break; // Never used: the ring has not wrapped yet.
			}
			const bool pending = i < m_history_unretagged;
			if (!pending && write.tick < tick) {
				break;
			}
			if (write.begin < end && vaddr < write.end) {
				if (m_history_sites[slot] == nullptr) {
					merge = true;
					continue;
				}
				result.begin   = write.begin;
				result.end     = write.end;
				result.tick    = write.tick;
				result.site    = m_history_sites[slot];
				result.pending = pending;
				return answer(GpuWriteSince::State::Known);
			}
		}
		return answer(merge ? GpuWriteSince::State::MergeOnly : GpuWriteSince::State::None);
	}
	// Older than the ring: the block history. Every write into a block that lies inside the range
	// intersects the range, so only the two edge blocks can leave the answer open, and only while
	// the hull of the writes displaced there reaches into the range.
	bool known   = false;
	bool unknown = false;
	for (uint64_t block = vaddr >> HISTORY_BLOCK_BITS; block <= (end - 1) >> HISTORY_BLOCK_BITS;
	     block++) {
		const auto found = m_history_blocks.find(block);
		if (found == m_history_blocks.end()) {
			continue;
		}
		const auto& entry = found->second;
		if (entry.end != 0 && (entry.pending || entry.tick >= tick)) {
			if (entry.begin < end && vaddr < entry.end) {
				if (!known || (entry.pending && !result.pending) ||
				    (entry.pending == result.pending && entry.tick > result.tick)) {
					result.begin   = entry.begin;
					result.end     = entry.end;
					result.tick    = entry.tick;
					result.site    = entry.site;
					result.pending = entry.pending;
				}
				known = true;
			} else if (entry.lost_end != 0 && entry.lost_begin < end && vaddr < entry.lost_end &&
			           (entry.lost_pending || entry.lost_tick >= tick)) {
				unknown = true;
			}
		}
		// Block-coarse: the merge's own range is not kept.
		merge |= entry.has_merge && (entry.merge_pending || entry.merge_tick >= tick);
	}
	if (known) {
		return answer(GpuWriteSince::State::Known);
	}
	if (unknown) {
		return answer(GpuWriteSince::State::Unknown);
	}
	return answer(merge ? GpuWriteSince::State::MergeOnly : GpuWriteSince::State::None);
}

void BufferCache::NoteRecordedUse(Buffer& buffer) {
	if (m_track_uses && buffer.use_tick != PENDING_USE) {
		buffer.use_tick = std::max(buffer.use_tick, m_scheduler.CurrentTick());
	}
}

uint64_t BufferCache::NewestUseTick(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		return 0;
	}
	const auto current = m_scheduler.CurrentTick();
	const auto end     = vaddr + size;
	uint64_t   tick    = 0;
	bool       found   = false;
	auto       it      = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() <= vaddr) {
			continue;
		}
		found = true;
		tick  = std::max({tick, buffer.use_tick == PENDING_USE ? current : buffer.use_tick,
		                  buffer.LastGpuWriteTick()});
	}
	if (!found) {
		return 0;
	}
	if (!m_track_uses) {
		return current;
	}
	// A BDA program can address every registered buffer.
	return std::min(current, std::max(tick, m_bda_pending ? current : m_bda_tick));
}

bool BufferCache::HasInFlightWriteAt(uint64_t vaddr) const {
	const auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	if (m_evicted_write_tick > known) {
		return true; // A write that left the ring may still be running.
	}
	// Newest first; ticks never decrease from oldest to newest, so the first completed write ends
	// the search: it and every older one are done.
	for (size_t i = 0; i < GPU_WRITE_RING; i++) {
		const auto& write =
		    m_gpu_writes[(m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING];
		if (write.tick <= known) {
			return false;
		}
		if (write.begin <= vaddr && vaddr < write.end) {
			return true;
		}
	}
	return true;
}

static std::pair<uint64_t, uint64_t> ReadbackWindow(const Buffer& buffer, uint64_t vaddr,
                                                    uint64_t size);

LibKernel::Memory::GpuExactRead BufferCache::ReadExactDword(uint64_t vaddr, uint32_t& value,
                                                            LibKernel::Memory::GpuExactMode mode,
                                                            LibKernel::Memory::GpuExactInfo* info) {
	using Result = LibKernel::Memory::GpuExactRead;
	using Mode   = LibKernel::Memory::GpuExactMode;
	constexpr uint64_t size = sizeof(uint32_t);
	if (!Common::AbSwitch::Enabled(Common::AbSwitch::DIRECT_READBACK) ||
	    !Common::AbSwitch::Enabled(Common::AbSwitch::RANGE_WRITE_TICKS)) {
		return Result::Unsupported;
	}
	// A publication to guest memory that is still pending over the DWORD's page (an image
	// write-back, which HandleFault waits for first, or an asynchronous download): the backing is
	// not final before it lands, and a publication made here would be overwritten by it.
	if (m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
	    m_scheduler.NewestGuestPublicationTick(vaddr, size) != 0) {
		return Result::PublishPending;
	}
	if (!m_gpu_modified_ranges.Contains(vaddr, size)) {
		// A DWORD of both kinds stays with the download, which merges them.
		if (m_gpu_modified_ranges.Intersects(vaddr, size)) {
			return Result::PartlyDirty;
		}
		// No GPU-written byte: the backing holds the DWORD, and the download of its window would
		// not touch it. Only on a page this cache holds GPU-modified; any other watcher of the
		// page keeps the fault path.
		uint32_t clean = 0;
		if (!m_memory_tracker.IsRegionGpuModified(vaddr, size) ||
		    !LibKernel::Memory::TryReadBacking(vaddr, &clean, sizeof(clean))) {
			return Result::NotTracked;
		}
		value = clean;
		return Result::ServedBacking;
	}
	// Buffers start and end on caching pages, so the page's owner is the only buffer that can hold
	// the DWORD. Nothing is created here (FindBuffer would build the hull of a range without one).
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return Result::NoBuffer;
	}
	auto& buffer = m_slot_buffers[*owner];
	if (buffer.is_deleted || !buffer.IsInBounds(vaddr, size) || buffer.Mapped().empty()) {
		return Result::NoBuffer;
	}
	const auto& master = m_scheduler.GetMasterSemaphore();
	// A write that left the ring has no range any more: while it may be running, every DWORD may
	// be its target. IsFree refreshes the known tick once before it answers.
	if (m_evicted_write_tick > master.KnownGpuTick() && !m_scheduler.IsFree(m_evicted_write_tick)) {
		return Result::RingLost;
	}
	// The newest write in flight over the DWORD. Newest first, down to the first write the GPU has
	// completed: ticks never decrease from oldest to newest, so all older ones are done too. An
	// entry not re-tagged yet carries the tick it was recorded at, which is at or after every
	// write recorded before it; that is the order a load of the command in preparation sees.
	const auto in_flight = [&](uint64_t known) {
		uint64_t tick = 0;
		for (size_t i = 0; i < GPU_WRITE_RING; i++) {
			const auto& write =
			    m_gpu_writes[(m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING];
			if (write.tick <= known) {
				break;
			}
			if (write.begin < vaddr + size && vaddr < write.end) {
				tick = std::max(tick, write.tick);
			}
		}
		return tick;
	};
	if (info != nullptr) [[unlikely]] {
		info->writer = NewestCoveringWrite(vaddr).writer;
	}
	auto       result = Result::Served;
	const auto tick   = in_flight(master.KnownGpuTick());
	if (tick != 0 && !m_scheduler.IsFree(tick)) {
		if (info != nullptr) [[unlikely]] {
			info->own_tick = tick;
		}
		if (mode == Mode::Peek) {
			return Result::InFlight;
		}
		if (mode == Mode::ProbeEarly) [[unlikely]] {
			// The negative control of the verify mode: the bytes are read while their writer may
			// still be running, which is the failure the in-flight test above exists to prevent.
			result = Result::ServedEarly;
		} else {
			// The DWORD's own writer, and nothing newer: no other write of the window is waited
			// for.
			KYTY_PROFILER_BLOCK("Readback: exact DWORD wait");
			if (tick >= m_scheduler.CurrentTick()) {
				m_scheduler.FlushUrgent(); // The write is still being recorded.
			}
			if (!m_scheduler.IsFree(tick)) {
				buffer.MarkWaitedForReadback();
			}
			m_scheduler.Wait(tick);
			result = Result::ServedWaited;
		}
	}
	// The flush and the wait run no deferred operation and queue no publication, so the buffer,
	// its mapping and the checks above still hold; the ticks up to `tick` carry the host-read
	// barrier that Submit records. A plain load, not the download's line reader: one uncached
	// DWORD from the write-combined mapping, independent of any line a streaming load fetched.
	uint32_t gpu_value = 0;
	std::memcpy(&gpu_value, buffer.Mapped().data() + buffer.Offset(vaddr), sizeof(gpu_value));
	value = gpu_value;
	if (mode == Mode::Publish) {
		// What DownloadBufferMemory does for its window, for these four bytes only: no older
		// publication is pending over them (checked above), so the backing takes them now and
		// they stop being GPU-written. Later loads read the backing, as after a download.
		if (!m_trace_events.empty()) [[unlikely]] {
			NoteTraceEvent("download", vaddr, vaddr + size);
		}
		LibKernel::Memory::WriteBacking(vaddr, &gpu_value, sizeof(gpu_value));
		m_gpu_modified_ranges.Subtract(vaddr, size);
		ForgetColorMetadataChecks(vaddr, size);
		// A GPU-modified tracker page must keep GPU-written bytes, or a read of it faults forever
		// (as in WriteLabelInOrder). The neighbours' bytes usually keep the page.
		const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto last  = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		for (auto page = first; page < last; page += TRACKER_PAGE_SIZE) {
			if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
				m_memory_tracker.UnmarkRegionAsGpuModified(page, TRACKER_PAGE_SIZE);
			}
		}
	} else if (info != nullptr) [[unlikely]] {
		info->window_tick = DiagReadbackWaitTick(buffer, vaddr);
	}
	return result;
}

uint64_t BufferCache::DiagReadbackWaitTick(const Buffer& buffer, uint64_t vaddr) {
	// ReadMemory's fault is one byte wide; its window and the window's GPU-dirty ranges are what
	// DownloadBufferMemory asks ReadbackWriteTick about.
	const auto [start, end]    = ReadbackWindow(buffer, vaddr, 1);
	const auto buffer_address  = buffer.CpuAddress();
	std::vector<vk::BufferCopy> copies;
	m_gpu_modified_ranges.ForEachInRange(start, end - start, [&](uint64_t begin, uint64_t last) {
		copies.emplace_back(begin - buffer_address, 0, last - begin);
	});
	if (copies.empty()) {
		return 0;
	}
	const auto tick = ReadbackWriteTick(buffer, buffer_address, copies);
	return tick != 0 && !m_scheduler.IsFree(tick) ? tick : 0;
}

BufferCache::InFlightTicks BufferCache::DiagInFlightTicks(uint64_t vaddr, uint64_t size,
                                                          uint64_t window_begin,
                                                          uint64_t window_end) const {
	InFlightTicks result;
	result.known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	for (size_t i = 0; i < GPU_WRITE_RING; i++) {
		const auto& write =
		    m_gpu_writes[(m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING];
		if (write.tick <= result.known) {
			break;
		}
		if (write.begin < vaddr + size && vaddr < write.end) {
			if (result.exact == 0) {
				result.writer = write.writer;
			}
			result.exact = std::max(result.exact, write.tick);
		}
		if (write.begin < window_end && window_begin < write.end) {
			result.window = std::max(result.window, write.tick);
		}
	}
	return result;
}

BufferCache::CoveringWrite BufferCache::NewestCoveringWrite(uint64_t vaddr, BufferWriteOrigin* origin) const {
	if (origin) *origin = {};
	for (size_t i = 0; i < GPU_WRITE_RING; i++) {
		const auto index = (m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING;
		const auto& write = m_gpu_writes[index];
		if (write.end == 0) {
			break; // Never used: the ring has not wrapped yet.
		}
		if (write.begin <= vaddr && vaddr < write.end) {
			if (origin && !m_write_origins.empty()) *origin = m_write_origins[index];
			return {write.begin, write.end, write.tick, write.writer};
		}
	}
	return {};
}

uint64_t BufferCache::ReadbackWriteTick(const Buffer& buffer, uint64_t buffer_address,
                                        std::span<const vk::BufferCopy> copies) {
	const auto buffer_tick = buffer.LastGpuWriteTick();
	if (buffer_tick == 0 || !Common::AbSwitch::Enabled(Common::AbSwitch::RANGE_WRITE_TICKS)) {
		return buffer_tick;
	}
	const auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	uint64_t   tick  = m_evicted_write_tick > known ? m_evicted_write_tick : 0;
	// Newest first, down to the first write the GPU has completed: all older ones are done too.
	for (size_t i = 0; i < GPU_WRITE_RING; i++) {
		const auto& write =
		    m_gpu_writes[(m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING];
		if (write.tick <= known) {
			break;
		}
		for (const auto& copy: copies) {
			const auto begin = buffer_address + copy.srcOffset;
			if (write.begin < begin + copy.size && begin < write.end) {
				tick = std::max(tick, write.tick);
				break;
			}
		}
	}
	if (tick != 0) {
		return tick;
	}
	// No write in flight covers the bytes: they are the GPU's as of the last completed tick.
	return known != 0 ? known : buffer_tick;
}

void BufferCache::TouchBuffer(Buffer& buffer) {
	if (buffer.is_deleted) {
		return;
	}
	if (Common::AbSwitch::Enabled(Common::AbSwitch::LRU_TOUCH_MEMO)) {
		if (buffer.lru_tick >= m_gc_tick) {
			return;
		}
		buffer.lru_tick = m_gc_tick;
	}
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_buffers.erase(id); });
	} else {
		m_slot_buffers.erase(id);
	}
}

BufferCache::StageInvalidations BufferCache::ParseStageInvalidations(const char* text) noexcept {
	if (text == nullptr) {
		return StageInvalidations::Off;
	}
	const std::string_view value(text);
	if (value == "1") {
		return StageInvalidations::On;
	}
	if (value == "verify") {
		return StageInvalidations::Verify;
	}
	return value == "ab" ? StageInvalidations::Ab : StageInvalidations::Off;
}

uint64_t BufferCache::ParseStageInvalidationBytes(const char* text) noexcept {
	if (text == nullptr || *text == '\0') {
		return LargeInvalidationReadbackBytes;
	}
	char*      end = nullptr;
	const auto kib = std::strtoull(text, &end, 10);
	if (end == text || *end != '\0' || kib < StageInvalidationMinKib ||
	    kib > StageInvalidationMaxKib) {
		return LargeInvalidationReadbackBytes;
	}
	return kib * 1024;
}

bool BufferCache::StageInvalidationsNow() const noexcept {
	return m_stage_invalidations == StageInvalidations::On ||
	       (m_stage_invalidations == StageInvalidations::Ab &&
	        Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
}

StreamBuffer& BufferCache::InvalidationStage() {
	if (m_invalidation_stage == nullptr) {
		m_invalidation_stage = std::make_unique<StreamBuffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, InvalidationStageBytes);
	}
	return *m_invalidation_stage;
}

void BufferCache::RecordDownloadCopy(Buffer& buffer, const StreamBuffer::Download& download,
                                     std::span<const vk::BufferCopy> copies, uint64_t total_size) {
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());
	NoteRecordedUse(buffer);

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
}

BufferCache::StageCheck BufferCache::BeginStageCheck(Buffer&                         buffer,
                                                     std::span<const vk::BufferCopy> copies,
                                                     uint64_t                        total_size) {
	StageCheck check;
	check.download = InvalidationStage().MapDownload(total_size, 64);
	if (check.download.owner != nullptr) {
		m_stage_totals.dedicated++;
	}
	std::vector<vk::BufferCopy> staged(copies.begin(), copies.end());
	for (auto& copy: staged) {
		copy.dstOffset += check.download.offset;
		if (m_stage_fault) [[unlikely]] {
			ShiftStagedSource(copy, buffer.Size());
		}
	}
	RecordDownloadCopy(buffer, check.download, staged, total_size);
	check.tick = m_scheduler.CurrentTick();
	check.in_place.resize(total_size);
	return check;
}

void BufferCache::FinishStageCheck(Buffer& buffer, uint64_t vaddr, uint64_t size, StageCheck& check,
                                   std::span<const vk::BufferCopy> copies, uint64_t total_size,
                                   uint64_t dirty_bytes, uint64_t write_tick) {
	const auto known_before = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	const auto open_before  = m_scheduler.CurrentTick();
	// Submits the open command buffer when the copy is still in it. No priority operation is run
	// here: what guest memory receives, and when, stays what the in-place read did.
	m_scheduler.Wait(check.tick);
	check.download.buffer->Invalidate(check.download.offset, total_size);
	const auto buffer_address = buffer.CpuAddress();
	for (const auto& copy: copies) {
		const auto* in_place = check.in_place.data() + copy.dstOffset;
		const auto* staged   = check.download.mapped + copy.dstOffset;
		if (std::memcmp(in_place, staged, copy.size) == 0) {
			continue;
		}
		uint64_t first = 0;
		while (in_place[first] == staged[first]) {
			first++;
		}
		uint64_t different = 0;
		for (uint64_t i = first; i < copy.size; i++) {
			different += in_place[i] != staged[i] ? 1 : 0;
		}
		// The buffer's bytes as they are now, with every recorded command done, say which of the
		// two reads is the old one.
		const auto              line  = first & ~uint64_t {63};
		const auto              count = std::min<uint64_t>(64, copy.size - line);
		std::array<uint8_t, 64> now {};
		ReadWriteCombined(buffer.Mapped().data() + copy.srcOffset + line, count,
		                  [&](const uint8_t* bytes, uint64_t offset, uint64_t piece) {
			                  std::memcpy(now.data() + offset, bytes, piece);
		                  });
		const bool now_staged   = std::memcmp(now.data(), staged + line, count) == 0;
		const bool now_in_place = std::memcmp(now.data(), in_place + line, count) == 0;
		const auto dword        = first & ~uint64_t {3};
		uint32_t   value_in_place = 0, value_staged = 0;
		std::memcpy(&value_in_place, in_place + dword,
		            std::min<uint64_t>(sizeof(uint32_t), copy.size - dword));
		std::memcpy(&value_staged, staged + dword,
		            std::min<uint64_t>(sizeof(uint32_t), copy.size - dword));
		EXIT("stage-inval-verify: UNSAFE: the staged copy differs from the in-place read. "
		     "Readback 0x%016" PRIx64 "+0x%" PRIx64 ", range 0x%016" PRIx64 "+0x%" PRIx64
		     ", first difference at guest 0x%016" PRIx64 " (%" PRIu64
		     " bytes of the range differ): in place %08x, staged %08x; the buffer now holds %s. "
		     "Staged tick %" PRIu64 ", write tick %" PRIu64 ", open tick %" PRIu64
		     " and known GPU tick %" PRIu64 " before the wait; %" PRIu64 " readbacks compared before\n",
		     vaddr, size, buffer_address + copy.srcOffset, static_cast<uint64_t>(copy.size),
		     buffer_address + copy.srcOffset + first, different, value_in_place, value_staged,
		     now_staged && !now_in_place   ? "the staged bytes (the in-place read was early)"
		     : now_in_place && !now_staged ? "the in-place bytes (the staged copy is wrong)"
		     : now_in_place                ? "both (equal in this cache line)"
		                                   : "neither",
		     check.tick, write_tick, open_before, known_before, m_stage_totals.verified);
	}
	using Common::DebugCounters::Counter;
	m_stage_totals.verified++;
	m_stage_totals.verified_bytes += dirty_bytes;
	Common::DebugCounters::Add(Counter::InvalStageVerified);
	Common::DebugCounters::Add(Counter::InvalStageVerifiedBytes, dirty_bytes);
	// One line every 5 s while comparisons are made (GPU thread).
	const auto now = std::chrono::steady_clock::now();
	if (now - m_stage_line >= std::chrono::seconds(5)) {
		m_stage_line          = now;
		m_stage_line_verified = m_stage_totals.verified;
		std::printf("stage-inval-verify: checked=%" PRIu64 " kib=%" PRIu64 " in_place=%" PRIu64
		            " staged=%" PRIu64 " dedicated=%" PRIu64 " threshold_kib=%" PRIu64
		            " mismatches=0\n",
		            m_stage_totals.verified, m_stage_totals.verified_bytes / 1024,
		            m_stage_totals.in_place, m_stage_totals.staged, m_stage_totals.dedicated,
		            m_stage_invalidation_bytes / 1024);
		std::fflush(stdout);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                       bool invalidation) {
	KYTY_PROFILER_BLOCK("Readback: buffer download");
	using Common::FrameTrace::Event;
	const bool trace_download = !async && (invalidation || size >= MiB) && Common::FrameTrace::Open();
	if (trace_download) {
		Common::FrameTrace::Note(Event::BufferReadbackBegin, vaddr,
		                         size | (invalidation ? uint64_t {1} << 63 : 0));
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	uint64_t                    dirty_bytes    = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    dirty_bytes += end - start;
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    ForgetColorMetadataChecks(address, bytes);
	    });
	auto* fault = async ? nullptr : UconfigReadbackProbe::current_fault;
	if (fault != nullptr && (fault->address < vaddr || fault->address - vaddr >= size)) {
		fault = nullptr;
	}
	if (fault != nullptr) [[unlikely]] {
		fault->path = 'N';
		fault->window_begin = vaddr;
		fault->window_size = size;
		fault->copy_bytes = total_size;
		fault->copy_count = copies.size();
		if (!copies.empty()) {
			const auto first = NewestCoveringWrite(buffer_address + copies.front().srcOffset);
			fault->copy_writer = first.writer;
			fault->copy_writer_tick = first.tick;
		}
	}
	if (copies.empty()) {
		if (trace_download) {
			Common::FrameTrace::Note(Event::BufferReadbackEnd, vaddr);
		}
		return false;
	}
	if (!m_trace_events.empty()) [[unlikely]] {
		for (const auto& copy: copies) {
			NoteTraceEvent(async ? "download-async" : "download", buffer_address + copy.srcOffset,
			               buffer_address + copy.srcOffset + copy.size);
		}
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	if (!m_exact_serves.empty()) [[unlikely]] {
		ForgetExactServes(vaddr, size); // KYTY_GUEST_READ_EXACT: this window is published now.
	}
	// KYTY_STAGE_LARGE_INVALIDATION_READBACKS: a synchronous invalidation with at least the
	// threshold of GPU-written bytes, and whether the switch stages it.
	bool large_invalidation = false;
	bool stage_invalidation = false;
	// The last writer's tick of a staged invalidation (0: none known), for the raced read.
	[[maybe_unused]] uint64_t stage_write_tick = 0;
	if constexpr (!async) {
		if (invalidation && m_unmap_end != 0) [[unlikely]] {
			// A guest unmap's download (BufferCache::UnmapMemory), by what happens to the memory.
			using Common::DebugCounters::Counter;
			m_unmap_totals.downloads++;
			m_unmap_totals.download_bytes += dirty_bytes;
			Common::DebugCounters::Add(Counter::UnmapDownloads);
			Common::DebugCounters::Add(m_unmap_backing == 1   ? Counter::UnmapDownloadBytesZeroed
			                           : m_unmap_backing == 2 ? Counter::UnmapDownloadBytesReleased
			                                                  : Counter::UnmapDownloadBytesKept,
			                           dirty_bytes);
			if (m_unmap_discard != UnmapDiscard::Copy && vaddr >= m_unmap_begin &&
			    vaddr + size <= m_unmap_end) {
				m_unmap_totals.discards++;
				m_unmap_totals.discard_bytes += dirty_bytes;
				Common::DebugCounters::Add(Counter::UnmapDiscards);
				Common::DebugCounters::Add(Counter::UnmapDiscardBytes, dirty_bytes);
				if (m_unmap_discard == UnmapDiscard::Drop) {
					// KYTY_UNMAP_DISCARD: the memory is released with the unmap, nobody can read
					// these bytes any more. The ranges left the dirty set above and the caller
					// clears the tracker, as after a copy; the buffer keeps the GPU's bytes
					// until the range is mapped again and its pages are uploaded.
					if (trace_download) {
						Common::FrameTrace::Note(Event::BufferReadbackEnd, vaddr);
					}
					return true;
				}
			}
		}
		// The ticks up to the last writer carry the host-read barrier that Submit records, so the
		// mapped bytes are the GPU's once that tick has completed; later work is not waited for.
		const auto write_tick = ReadbackWriteTick(buffer, buffer_address, copies);
		if (m_unmap_offer != nullptr && invalidation && m_unmap_end != 0 &&
		    DeferUnmapDownload(buffer, vaddr, size, copies, write_tick)) [[unlikely]] {
			// KYTY_UNMAP_DEFER=1: the bytes stay in the buffer under a record and are published
			// only if somebody could read them (bufferCache.h). The ranges left the dirty set
			// above and the caller clears the tracker, as after a copy.
			if (trace_download) {
				Common::FrameTrace::Note(Event::BufferReadbackEnd, vaddr);
			}
			return true;
		}
		// While the writes are still being recorded, the work has to be submitted anyway: a copy
		// to cached host memory recorded behind it is then cheaper than reading the resizable
		// BAR over PCIe afterwards (AbSwitch READBACK_COPY_WHEN_FLUSHING).
		large_invalidation = invalidation && dirty_bytes >= m_stage_invalidation_bytes;
		stage_invalidation = large_invalidation && StageInvalidationsNow();
		stage_write_tick   = stage_invalidation ? write_tick : 0;
		const bool copy_instead = stage_invalidation ||
		    (write_tick >= m_scheduler.CurrentTick() &&
		     Common::AbSwitch::Enabled(Common::AbSwitch::READBACK_COPY_WHEN_FLUSHING));
		if (!buffer.Mapped().empty() && write_tick != 0 && !copy_instead &&
		    Common::AbSwitch::Enabled(Common::AbSwitch::DIRECT_READBACK)) {
			// verify: the staged copy that =1 would make, recorded where =1 would record it.
			std::optional<StageCheck> check;
			if (large_invalidation && m_stage_invalidations == StageInvalidations::Verify)
			    [[unlikely]] {
				check.emplace(BeginStageCheck(buffer, copies, total_size));
			}
			// perf.csv inval_big_bar_ms: from here to the end of the publication, as the staged
			// route's inval_big_staged_ms (flush, wait, priority completion, read, backing writes).
			const int64_t large_ns = large_invalidation && Common::DebugCounters::Enabled()
			                             ? CommandScheduler::NowNs()
			                             : 0;
			{
			KYTY_PROFILER_BLOCK("Readback: direct wait and priority completion");
			const bool     timing   = CommandScheduler::ReadbackTimingEnabled();
			const int64_t  start_ns = timing || fault != nullptr ? CommandScheduler::NowNs() : 0;
			const bool     open     = write_tick >= m_scheduler.CurrentTick();
			const uint64_t in_flight =
			    timing ? m_scheduler.CurrentTick() - 1 -
			                 m_scheduler.GetMasterSemaphore().KnownGpuTick()
			           : 0;
			if (fault != nullptr) [[unlikely]] {
				fault->path = 'B';
				fault->wait_tick = write_tick;
				fault->known_before_wait = m_scheduler.GetMasterSemaphore().KnownGpuTick();
			}
			// perf.csv rb_wait_*: this flush, wait and priority completion, by caller.
			const int64_t counted_ns =
			    Common::DebugCounters::Enabled() ? CommandScheduler::NowNs() : 0;
			if (open) {
				m_scheduler.FlushUrgent(); // The writes are still being recorded.
			}
			const int64_t flushed_ns = timing ? CommandScheduler::NowNs() : 0;
			if (!m_scheduler.IsFree(write_tick)) {
				buffer.MarkWaitedForReadback();
			}
			m_scheduler.Wait(write_tick);
			const int64_t done_ns = timing ? CommandScheduler::NowNs() : 0;
			m_scheduler.WaitPriorityOperations(write_tick);
			if (fault != nullptr) [[unlikely]] {
				fault->wait_ns = CommandScheduler::NowNs() - start_ns;
			}
			if (counted_ns != 0) {
				m_readback_wait_ns += CommandScheduler::NowNs() - counted_ns;
			}
			if (timing) [[unlikely]] {
				m_scheduler.NoteReadbackWait(write_tick, open, in_flight, start_ns, flushed_ns,
				                             done_ns, CommandScheduler::NowNs());
			}
			}
			KYTY_PROFILER_BLOCK("Readback: BAR copy and backing publication");
			if (trace_download) {
				Common::FrameTrace::Note(Event::BufferReadbackPublish, vaddr,
				                         total_size | (uint64_t {1} << 63));
			}
			const auto* mapped = buffer.Mapped().data();
			for (const auto& copy: copies) {
				ReadWriteCombined(mapped + copy.srcOffset, copy.size,
				                  [&](const uint8_t* bytes, uint64_t offset, uint64_t size) {
					                  Libs::LibKernel::Memory::WriteBacking(
					                      buffer_address + copy.srcOffset + offset, bytes, size);
					                  if (check) [[unlikely]] {
						                  std::memcpy(check->in_place.data() + copy.dstOffset + offset,
						                              bytes, size);
					                  }
				                  });
			}
			if (large_invalidation) [[unlikely]] {
				using Common::DebugCounters::Counter;
				m_stage_totals.in_place++;
				m_stage_totals.in_place_bytes += dirty_bytes;
				Common::DebugCounters::Add(Counter::InvalLargeInPlace);
				Common::DebugCounters::Add(Counter::InvalLargeInPlaceBytes, dirty_bytes);
				if (large_ns != 0) {
					Common::DebugCounters::Add(
					    Counter::InvalLargeInPlaceNs,
					    static_cast<uint64_t>(CommandScheduler::NowNs() - large_ns));
				}
				if (check) {
					FinishStageCheck(buffer, vaddr, size, *check, copies, total_size, dirty_bytes,
					                 write_tick);
				}
			}
			if (trace_download) {
				Common::FrameTrace::Note(Event::BufferReadbackEnd, vaddr);
			}
			return true;
		}
	}

	[[maybe_unused]] const int64_t staged_ns =
	    large_invalidation && Common::DebugCounters::Enabled() ? CommandScheduler::NowNs() : 0;
	// The switch's staged copies go through its own ring (bufferCache.h).
	auto download =
	    (stage_invalidation ? InvalidationStage() : m_download_buffer).MapDownload(total_size, 64);
	if (stage_invalidation && download.owner != nullptr) [[unlikely]] {
		// Larger than the ring: MapDownload made a buffer for this readback alone.
		if (m_stage_totals.dedicated++ < 8) {
			std::printf("stage-inval: a readback of %" PRIu64 " KiB did not fit the %" PRIu64
			            " MiB ring: a staging buffer of its own was created (0x%016" PRIx64
			            "+0x%" PRIx64 ")\n",
			            total_size / 1024, InvalidationStage().Size() / MiB, vaddr, size);
		}
	}
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}
	if (stage_invalidation && m_stage_fault) [[unlikely]] {
		auto wrong = copies; // Tests: the publication below still uses the true ranges.
		for (auto& copy: wrong) {
			ShiftStagedSource(copy, buffer.Size());
		}
		RecordDownloadCopy(buffer, download, wrong, total_size);
	} else {
		RecordDownloadCopy(buffer, download, copies, total_size);
	}
	if constexpr (async) {
		auto publish = [total_size, buffer_address, copies = std::move(copies),
		                download = std::move(download)] {
			download.buffer->Invalidate(download.offset, total_size);
			for (const auto& copy: copies) {
				Libs::LibKernel::Memory::WriteBacking(
				    buffer_address + copy.srcOffset,
				    download.mapped + (copy.dstOffset - download.offset), copy.size);
			}
		};
		// Tagged with its guest range: an unmap of the range waits for it (KYTY_UNMAP_TARGETED).
		m_scheduler.DeferPriorityOperation(std::move(publish), vaddr, size);
	} else {
		// Publishes the ranges from the staging memory, beginning `skip` bytes into range `first`
		// (what a raced readback has already read in place).
		const auto publish = [&](size_t first, uint64_t skip) {
			download.buffer->Invalidate(download.offset, total_size);
			for (size_t i = first; i < copies.size(); i++) {
				const auto& copy = copies[i];
				const auto  from = i == first ? skip : 0;
				Libs::LibKernel::Memory::WriteBacking(
				    buffer_address + copy.srcOffset + from,
				    download.mapped + (copy.dstOffset - download.offset) + from, copy.size - from);
			}
		};
		const auto tick = m_scheduler.CurrentTick();
		const auto start_ns = fault != nullptr ? CommandScheduler::NowNs() : 0;
		if (fault != nullptr) [[unlikely]] {
			fault->path = 'S';
			fault->wait_tick = tick;
			fault->known_before_wait = m_scheduler.GetMasterSemaphore().KnownGpuTick();
		}
		// KYTY_STAGE_INVALIDATION_RACE: the copy's tick is queued behind everything recorded
		// before it; the bytes are in the buffer once the last writer's tick has completed
		// (ReadbackWriteTick, the in-place route's rule). With that writer in an earlier tick the
		// wait for the copy is spent reading in place, and ends when either side has everything.
		const bool race = stage_invalidation && m_stage_race && stage_write_tick != 0 &&
		                  stage_write_tick < tick && !buffer.Mapped().empty() &&
		                  Common::AbSwitch::Enabled(Common::AbSwitch::DIRECT_READBACK);
		size_t   raced_range = 0; // The first range not read in place completely,
		uint64_t raced_skip  = 0; // the bytes of it that were,
		uint64_t raced_bytes = 0; // and all bytes read in place.
		bool     published   = false;
		const auto& ranges   = copies;
		if (race) [[unlikely]] {
			{
				KYTY_PROFILER_BLOCK("Readback: staging wait and priority completion");
				const int64_t counted_ns =
				    Common::DebugCounters::Enabled() ? CommandScheduler::NowNs() : 0;
				m_scheduler.FlushUrgent(); // The copy starts its way through the queue.
				m_scheduler.Wait(stage_write_tick);
				m_scheduler.WaitPriorityOperations(stage_write_tick);
				if (counted_ns != 0) {
					m_readback_wait_ns += CommandScheduler::NowNs() - counted_ns;
				}
			}
			KYTY_PROFILER_BLOCK("Readback: in-place read while the staged copy is queued");
			if (trace_download) {
				Common::FrameTrace::Note(Event::BufferReadbackPublish, vaddr, total_size);
			}
			published          = true;
			const auto* mapped = buffer.Mapped().data();
			int64_t     pieces = m_stage_race_pieces;
			while (raced_range < ranges.size() &&
			       (pieces >= 0 ? pieces-- > 0 : !m_scheduler.IsFree(tick))) {
				const auto& copy  = ranges[raced_range];
				const auto  piece = std::min<uint64_t>(copy.size - raced_skip, StageRacePiece);
				const auto  at    = copy.srcOffset + raced_skip;
				ReadWriteCombined(mapped + at, piece,
				                  [&](const uint8_t* bytes, uint64_t offset, uint64_t count) {
					                  Libs::LibKernel::Memory::WriteBacking(
					                      buffer_address + at + offset, bytes, count);
				                  });
				raced_bytes += piece;
				raced_skip  += piece;
				if (raced_skip == copy.size) {
					raced_range++;
					raced_skip = 0;
				}
			}
			if (raced_range == ranges.size() && download.owner != nullptr) {
				// Everything is read, but the queued copy writes into a staging buffer that this
				// readback owns and destroys when it returns (a ring's bytes stay reserved until
				// the copy's tick has completed, a buffer of its own has to be waited for).
				m_scheduler.Wait(tick);
			}
		}
		if (raced_range < ranges.size()) {
			{
			KYTY_PROFILER_BLOCK("Readback: staging wait and priority completion");
			// perf.csv rb_wait_*, as in the direct path.
			const int64_t counted_ns =
			    Common::DebugCounters::Enabled() ? CommandScheduler::NowNs() : 0;
			if (!race && Common::AbSwitch::Enabled(Common::AbSwitch::READBACK_COPY_WHEN_FLUSHING)) {
				m_scheduler.FlushUrgent(); // Waited for next: submit on this thread.
			}
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
			if (counted_ns != 0) {
				m_readback_wait_ns += CommandScheduler::NowNs() - counted_ns;
			}
			}
			if (fault != nullptr) [[unlikely]] {
				fault->wait_ns = CommandScheduler::NowNs() - start_ns;
			}
			KYTY_PROFILER_BLOCK("Readback: staging publication");
			if (trace_download && !published) {
				Common::FrameTrace::Note(Event::BufferReadbackPublish, vaddr, total_size);
			}
			publish(raced_range, raced_skip);
		} else if (fault != nullptr) [[unlikely]] {
			fault->wait_ns = CommandScheduler::NowNs() - start_ns;
		}
		if (raced_bytes != 0) [[unlikely]] {
			using Common::DebugCounters::Counter;
			const bool done = raced_range == ranges.size();
			m_stage_totals.raced++;
			m_stage_totals.raced_bytes += raced_bytes;
			m_stage_totals.race_done   += done ? 1 : 0;
			Common::DebugCounters::Add(Counter::InvalStageRaced);
			Common::DebugCounters::Add(Counter::InvalStageRacedBytes, raced_bytes);
			if (done) {
				Common::DebugCounters::Add(Counter::InvalStageRaceDone);
			}
		}
		if (large_invalidation) [[unlikely]] {
			using Common::DebugCounters::Counter;
			m_stage_totals.staged++;
			m_stage_totals.staged_bytes += dirty_bytes;
			Common::DebugCounters::Add(Counter::InvalLargeStaged);
			Common::DebugCounters::Add(Counter::InvalLargeStagedBytes, dirty_bytes);
			if (staged_ns != 0) {
				Common::DebugCounters::Add(
				    Counter::InvalLargeStagedNs,
				    static_cast<uint64_t>(CommandScheduler::NowNs() - staged_ns));
			}
		}
		if (trace_download) {
			Common::FrameTrace::Note(Event::BufferReadbackEnd, vaddr);
		}
	}
	return true;
}

// KYTY_FAULT_AHEAD_VERIFY=<1|2>: the check that fault-ahead loses no guest write.
//
// A page the tracker holds clean (neither CPU-dirty nor GPU-dirty) is read-only for the guest and
// its bytes in the buffer are the guest's. Fault-ahead makes pages writable that did not fault, so
// its failure would be a page that is writable, or was written, while the tracker holds it clean:
// the write is then never uploaded. The verifier keeps the bytes of pages as they were last
// uploaded (taken from the same copy that goes to the staging memory) and, at the end of every
// BufferCache::SynchronizeBda, under the page's tracker region lock:
//  - a clean page's guest bytes must equal its last uploaded bytes, and
//  - a clean page must not be writable in the host (Windows: VirtualQuery).
// Either failure prints one line and ends the emulator.
// Which pages: level 1 keeps every page an upload took over from a fault-ahead mark (it never
// faulted itself); level 2 keeps every uploaded page, also with fault-ahead off, which makes the
// same run a control for the checks themselves. Up to CAPACITY pages are kept, the oldest are
// replaced. Every synchronization checks the fault-ahead pages uploaded since the previous one
// and ROUND_ROBIN others in turn.
// Not covered: pages in private guest mappings (their bytes are not read through the backing);
// pages the GPU wrote or the emulator wrote through the backing since their last upload (label
// writes in order, downloads, image write-backs: the kept bytes are dropped, because those bytes
// reach the buffer by another way than an upload); pages beyond the capacity; a write that is
// lost and then overwritten by an upload before the page's turn comes.
struct BufferCache::FaultAheadVerify {
	static constexpr size_t ROUND_ROBIN = 256;

	struct Shadow {
		std::unique_ptr<uint8_t[]> bytes;         // The page as last uploaded.
		std::atomic<bool>          valid {false}; // Cleared by a backing write, on any thread.
		bool                       ahead   = false; // The last upload took over a fault-ahead mark.
		uint32_t                   uploads = 0;
	};

	explicit FaultAheadVerify(uint32_t verify_level)
	    : level(verify_level), capacity(verify_level >= 2 ? 32768 : 8192) {}

	const uint32_t  level;
	const size_t    capacity;
	FaultAheadWatch watch;
	// The map and the slots: the backing-write hook looks pages up on other threads. Shadows are
	// made and erased on the GPU thread only, so a pointer it holds stays good without the mutex.
	std::mutex                                           mutex;
	std::unordered_map<uint64_t, std::unique_ptr<Shadow>> shadows;
	std::vector<uint64_t>                                slots;
	size_t                                               replace_next = 0;
	size_t                                               check_next   = 0;
	std::set<uint64_t>                                   ahead_pending; // Consumed, not yet uploaded.
	std::vector<uint64_t>                                fresh;         // Uploaded, not yet checked.
	std::atomic<uint64_t>                                backing_generation {0};
	std::atomic<uint32_t>                                backing_active {0};
	// Statistics since the last line.
	uint64_t syncs = 0, uploaded = 0, ahead_uploaded = 0, ahead_compared = 0, ahead_unchanged = 0;
	uint64_t checked = 0, still_dirty = 0, dropped = 0, unreadable = 0;
	uint64_t total_checked = 0, sync_number = 0;
	std::chrono::steady_clock::time_point last_line {};

	static void BackingWrite(void* context, uint64_t vaddr, uint64_t size, bool done) {
		auto& self = *static_cast<FaultAheadVerify*>(context);
		if (!done) {
			self.backing_active.fetch_add(1, std::memory_order_acq_rel);
		}
		self.backing_generation.fetch_add(1, std::memory_order_acq_rel);
		if (size != 0) {
			const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			std::lock_guard lock(self.mutex);
			if ((end - begin) / TRACKER_PAGE_SIZE <= self.shadows.size()) {
				for (auto page = begin; page < end; page += TRACKER_PAGE_SIZE) {
					if (const auto it = self.shadows.find(page); it != self.shadows.end()) {
						it->second->valid.store(false, std::memory_order_release);
					}
				}
			} else {
				for (const auto& [page, shadow]: self.shadows) {
					if (page >= begin && page < end) {
						shadow->valid.store(false, std::memory_order_release);
					}
				}
			}
		}
		if (done) {
			self.backing_active.fetch_sub(1, std::memory_order_acq_rel);
		}
	}

	// GPU thread, from UploadBatch: `data` is what goes to the buffer for [address, address + size).
	void Uploaded(uint64_t address, const uint8_t* data, uint64_t size) {
		for (const auto page: watch.ahead_uploaded) {
			ahead_pending.insert(page);
		}
		watch.ahead_uploaded.clear();
		const auto begin = Common::AlignUp(address, TRACKER_PAGE_SIZE);
		const auto end   = Common::AlignDown(address + size, TRACKER_PAGE_SIZE);
		for (auto page = begin; page < end; page += TRACKER_PAGE_SIZE) {
			const auto* bytes = data + (page - address);
			const bool  ahead = ahead_pending.erase(page) != 0;
			uploaded++;
			ahead_uploaded += ahead ? 1 : 0;
			Shadow* shadow = nullptr;
			{
				std::lock_guard lock(mutex);
				if (const auto it = shadows.find(page); it != shadows.end()) {
					shadow = it->second.get();
				} else if (ahead || level >= 2) {
					if (slots.size() < capacity) {
						slots.push_back(page);
					} else {
						auto& slot = slots[replace_next++ % slots.size()];
						shadows.erase(slot);
						slot = page;
					}
					auto made   = std::make_unique<Shadow>();
					made->bytes = std::make_unique<uint8_t[]>(TRACKER_PAGE_SIZE);
					shadow      = made.get();
					shadows.emplace(page, std::move(made));
				}
			}
			if (shadow == nullptr) {
				continue;
			}
			if (ahead && shadow->valid.load(std::memory_order_acquire)) {
				// The page was uploaded without a fault of its own: was the upload needed?
				ahead_compared++;
				ahead_unchanged += std::memcmp(shadow->bytes.get(), bytes, TRACKER_PAGE_SIZE) == 0 ? 1 : 0;
			}
			std::memcpy(shadow->bytes.get(), bytes, TRACKER_PAGE_SIZE);
			shadow->ahead = ahead;
			shadow->uploads++;
			shadow->valid.store(true, std::memory_order_release);
			if (ahead) {
				fresh.push_back(page);
			}
		}
	}

	static bool HostWritable(uint64_t page) noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		MEMORY_BASIC_INFORMATION info {};
		if (VirtualQuery(reinterpret_cast<const void*>(page), &info, sizeof(info)) != sizeof(info)) {
			return false;
		}
		return info.State == MEM_COMMIT &&
		       (info.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE | PAGE_WRITECOPY |
		                        PAGE_EXECUTE_WRITECOPY)) != 0 &&
		       (info.Protect & PAGE_GUARD) == 0;
#else
		(void)page;
		return false;
#endif
	}

	void Check(MemoryTracker& tracker, uint64_t page) {
		Shadow* shadow = nullptr;
		{
			std::lock_guard lock(mutex);
			if (const auto it = shadows.find(page); it != shadows.end()) {
				shadow = it->second.get();
			}
		}
		if (shadow == nullptr || !shadow->valid.load(std::memory_order_acquire) ||
		    backing_active.load(std::memory_order_acquire) != 0) {
			return;
		}
		const auto generation = backing_generation.load(std::memory_order_acquire);
		uint8_t    guest[TRACKER_PAGE_SIZE];
		enum class Result { Dirty, Dropped, Unreadable, Equal, Differs, Writable } result = Result::Dropped;
		tracker.WithRegionLocked(page, [&](RegionManager& region, uint64_t offset) {
			if (region.TakeGpuTouched(offset)) {
				result = Result::Dropped; // The GPU wrote the page since: the buffer leads.
			} else if (!region.IsClean(offset)) {
				result = Result::Dirty; // Written again, or being written: the next upload tells.
			} else if (!LibKernel::Memory::TryReadBacking(page, guest, TRACKER_PAGE_SIZE)) {
				result = Result::Unreadable;
			} else if (std::memcmp(guest, shadow->bytes.get(), TRACKER_PAGE_SIZE) != 0) {
				result = Result::Differs;
			} else {
				result = HostWritable(page) ? Result::Writable : Result::Equal;
			}
		});
		const bool backing_wrote = !shadow->valid.load(std::memory_order_acquire) ||
		                           backing_generation.load(std::memory_order_acquire) != generation ||
		                           backing_active.load(std::memory_order_acquire) != 0;
		switch (result) {
			case Result::Dirty: still_dirty++; return;
			case Result::Unreadable: unreadable++; [[fallthrough]];
			case Result::Dropped:
				dropped++;
				shadow->valid.store(false, std::memory_order_release);
				return;
			case Result::Equal:
				checked++;
				total_checked++;
				return;
			case Result::Writable:
				EXIT("fault-ahead verify: page 0x%016" PRIx64 " is clean in the tracker but writable "
				     "in the host (a write to it would not fault and would never be uploaded); "
				     "marked_ahead=%d uploads=%u sync=%" PRIu64 " kb=%u shape=%s\n",
				     page, static_cast<int>(shadow->ahead), shadow->uploads, sync_number,
				     FaultAhead::ConfiguredPages() * 4u, FaultAhead::ShapeName(FaultAhead::Shape()));
				return;
			case Result::Differs: break;
		}
		if (backing_wrote) {
			// The emulator wrote the page through the backing meanwhile: not a guest write.
			dropped++;
			shadow->valid.store(false, std::memory_order_release);
			return;
		}
		size_t at = 0;
		while (guest[at] == shadow->bytes[at]) {
			at++;
		}
		EXIT("fault-ahead verify: page 0x%016" PRIx64 " is clean in the tracker but its guest bytes "
		     "differ from the last upload, first at +0x%03x (uploaded 0x%02x, guest 0x%02x); "
		     "marked_ahead=%d uploads=%u sync=%" PRIu64 " kb=%u shape=%s\n",
		     page, static_cast<uint32_t>(at), static_cast<uint32_t>(shadow->bytes[at]),
		     static_cast<uint32_t>(guest[at]), static_cast<int>(shadow->ahead), shadow->uploads,
		     sync_number,
		     FaultAhead::ConfiguredPages() * 4u, FaultAhead::ShapeName(FaultAhead::Shape()));
	}

	// GPU thread, at the end of SynchronizeBda, with no tracker lock held.
	void CheckAfterSync(MemoryTracker& tracker) {
		syncs++;
		sync_number++;
		const auto before = total_checked;
		for (const auto page: std::exchange(fresh, {})) {
			Check(tracker, page);
		}
		for (size_t i = 0; i < std::min(ROUND_ROBIN, slots.size()); i++) {
			Check(tracker, slots[check_next++ % slots.size()]);
		}
		Common::DebugCounters::Add(Common::DebugCounters::Counter::FaVerifiedPages,
		                           total_checked - before);
		const auto now = std::chrono::steady_clock::now();
		if (now - last_line >= std::chrono::seconds(5)) {
			std::printf("fault-ahead-verify: level=%u syncs=%" PRIu64 " uploaded_pages=%" PRIu64
			            " ahead_uploaded=%" PRIu64 " ahead_unchanged=%" PRIu64 "/%" PRIu64
			            " clean_equal=%" PRIu64 " still_dirty=%" PRIu64 " dropped=%" PRIu64
			            " unreadable=%" PRIu64 " kept=%zu total_equal=%" PRIu64 "\n",
			            level, syncs, uploaded, ahead_uploaded, ahead_unchanged, ahead_compared,
			            checked, still_dirty, dropped, unreadable, slots.size(), total_checked);
			std::fflush(stdout);
			syncs = uploaded = ahead_uploaded = ahead_compared = ahead_unchanged = 0;
			checked = still_dirty = dropped = unreadable = 0;
			last_line                                     = now;
		}
	}
};

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	if (CommandScheduler::IndirectCopyNotesEnabled()) m_write_origins.resize(GPU_WRITE_RING);
	{
		// KYTY_FAULT_AHEAD_KB, _SHAPE, _AB and _VERIFY (graphics/host_gpu/faultAhead.h). Unset:
		// nothing is allocated or printed, and RenderContext::HandleFault takes its old path.
		FaultAhead::Initialize();
		ProtectProbe::StartFromEnvironment(); // KYTY_PROTECT_PROBE (protectProbe.h).
		if (FaultAhead::Verify() != 0) {
			m_fa_verify = std::make_unique<FaultAheadVerify>(FaultAhead::Verify());
			m_memory_tracker.SetFaultAheadWatch(&m_fa_verify->watch);
			LibKernel::Memory::SetBackingWriteHook(&FaultAheadVerify::BackingWrite, m_fa_verify.get());
		}
		static bool identity = false;
		if ((FaultAhead::ConfiguredPages() != 0 || FaultAhead::Verify() != 0) &&
		    !std::exchange(identity, true)) {
			std::printf("fault-ahead: kb=%u pages=%u shape=%s ab=%d ab_bit=%u verify=%u\n",
			            FaultAhead::ConfiguredPages() * 4u, FaultAhead::ConfiguredPages(),
			            FaultAhead::ShapeName(FaultAhead::Shape()), FaultAhead::UsesAbSwitch(),
			            FaultAhead::AB_BIT, FaultAhead::Verify());
			std::fflush(stdout);
		}
	}
	{
		// KYTY_READ_WAIT_STATS, read once per process. Unset: m_read_wait_top stays 0, ReadMemory
		// hands its command a null pointer, and nothing is allocated or printed.
		static const uint32_t read_wait_top =
		    ParseReadWaitStats(std::getenv("KYTY_READ_WAIT_STATS"));
		m_read_wait_top = read_wait_top;
		// KYTY_GUEST_READ_EXACT_LIMIT: the serves (loads and stores) a window gives per awaited
		// tick (1-1000000, default 512). Not a correctness bound: it caps what a densely
		// accessed window costs in faults while its tick is in flight (see ExactServesOf).
		static const uint32_t exact_serve_limit = [] {
			const char* text = std::getenv("KYTY_GUEST_READ_EXACT_LIMIT");
			const auto  value = text != nullptr ? std::strtoull(text, nullptr, 10) : 0;
			return static_cast<uint32_t>(value >= 1 && value <= 1000000 ? value : 512);
		}();
		m_exact_serve_limit = exact_serve_limit;
		// KYTY_GUEST_READ_EXACT_FLUSH=0: a served access does not submit the open command
		// buffer (see SubmitServedWindow). Default on.
		static const bool exact_flush = [] {
			const char* text = std::getenv("KYTY_GUEST_READ_EXACT_FLUSH");
			return text == nullptr || std::strcmp(text, "0") != 0;
		}();
		m_exact_flush = exact_flush;
		if (read_wait_top != 0) {
			// The site of the write that covers a read comes from the origins of the ring slots.
			if (m_write_origins.empty()) {
				m_write_origins.resize(GPU_WRITE_RING);
			}
			static bool identity = false;
			if (!std::exchange(identity, true)) {
				std::printf("read-wait: stats on, top=%u interval_ms=1000\n", read_wait_top);
				std::fflush(stdout);
			}
		}
	}
	{
		// KYTY_BUFFER_REGROW (with its LEAP_KIB, MIN_MIB and LOG) and KYTY_UPLOAD_CHUNK_MIB, read
		// once per process. With all of them unset the five members stay 0, every test of them
		// below is false, and nothing is printed. (The sixth member set here mirrors a switch of
		// its own, KYTY_STAGE_LARGE_INVALIDATION_READBACKS, whose test is unchanged.)
		static const RegrowConfig regrow = ParseRegrowConfig(
		    std::getenv("KYTY_BUFFER_REGROW"), std::getenv("KYTY_BUFFER_REGROW_LEAP_KIB"),
		    std::getenv("KYTY_BUFFER_REGROW_MIN_MIB"), std::getenv("KYTY_BUFFER_REGROW_LOG"));
		static const uint64_t upload_chunk = ParseUploadChunk(std::getenv("KYTY_UPLOAD_CHUNK_MIB"));
		m_regrow_bits        = regrow.bits;
		m_regrow_leap        = regrow.leap;
		m_regrow_min         = regrow.minimum;
		m_regrow_log_bytes   = regrow.log_bytes;
		m_upload_chunk_bytes = upload_chunk;
		// KYTY_STAGE_LARGE_INVALIDATION_READBACKS as the downloads test it; while it is not off
		// it also keeps KYTY_BUFFER_REGROW bit 0 from being applied (WalkReadbacks).
		m_stage_invalidations      = g_stage_invalidations;
		m_stage_invalidation_bytes = g_stage_invalidation_bytes;
		m_stage_race               = g_stage_invalidation_race;
		if (m_stage_invalidations != StageInvalidations::Off) {
			// The ring is made here, not inside the first unmap that needs it.
			const auto ring = InvalidationStage().Size();
			static bool stage_identity = false;
			if (!std::exchange(stage_identity, true)) {
				static constexpr const char* names[] = {"off", "on", "verify",
				                                        "ab (AbSwitch bit 51)"};
				std::printf("stage-inval: mode=%s threshold_kib=%" PRIu64 " ring_mib=%" PRIu64
				            " race=%s\n",
				            names[static_cast<int>(m_stage_invalidations)],
				            m_stage_invalidation_bytes / 1024, ring / MiB,
				            m_stage_race ? "on" : "off");
				std::fflush(stdout);
			}
		}
		// The effective values, once, as run identity.
		static bool identity = false;
		if ((regrow.bits != 0 || regrow.log_bytes != 0 || upload_chunk != 0) &&
		    !std::exchange(identity, true)) {
			if (regrow.bits != 0 || regrow.log_bytes != 0) {
				std::printf("buffer-regrow: bits=%u leap_kib=%" PRIu64 " min_mib=%" PRIu64
				            " log_mib=%" PRIu64 "\n",
				            regrow.bits, regrow.leap / 1024, regrow.minimum / MiB,
				            regrow.log_bytes / MiB);
			}
			if ((regrow.bits & 1u) != 0 && g_stage_invalidations != StageInvalidations::Off) {
				std::printf("buffer-regrow: bit 0 is not applied: "
				            "KYTY_STAGE_LARGE_INVALIDATION_READBACKS decides its staging once per "
				            "request, so readbacks keep creating the hull of their range\n");
			}
			if (upload_chunk != 0) {
				std::printf("upload-chunk: chunk_mib=%" PRIu64 " ring_mib=%" PRIu64
				            " batch_mib=%" PRIu64 "\n",
				            upload_chunk / MiB, m_staging_buffer.Size() / MiB,
				            std::min(upload_chunk, m_staging_buffer.Size() / 4) / MiB);
			}
			std::fflush(stdout);
		}
	}
	{
		// KYTY_BDA_PROTECT_BATCH, KYTY_BDA_PROTECT_GAP and KYTY_FAULT_STATS, read once per process
		// (bufferCache.h). With all unset the mode stays off and nothing is printed.
		static const BdaBatchConfig batch = ParseBdaBatchConfig(
		    std::getenv("KYTY_BDA_PROTECT_BATCH"), std::getenv("KYTY_BDA_PROTECT_GAP"));
		static const uint8_t inject = []() -> uint8_t {
			const char* value = std::getenv("KYTY_BDA_PROTECT_INJECT");
			if (batch.mode != BDA_BATCH_VERIFY || value == nullptr) {
				return 0;
			}
			return std::strcmp(value, "widen") == 0 ? 1 : std::strcmp(value, "narrow") == 0 ? 2 : 0;
		}();
		m_bda_batch_mode   = batch.mode;
		m_bda_batch_gap    = batch.max_gap;
		m_bda_batch_inject = inject;
		m_fault_stats      = FaultStatsEnabled();
		static bool identity = false;
		if ((batch.mode != BDA_BATCH_OFF || m_fault_stats) && !std::exchange(identity, true)) {
			static constexpr const char* names[] = {"off", "on", "verify", "ab (AbSwitch bit 39)"};
			std::printf("bda-protect-batch: mode=%s gap_pages=%" PRIu32
			            " fault_stats=%d dry_run=%d inject=%d\n",
			            names[batch.mode], batch.max_gap, m_fault_stats ? 1 : 0,
			            batch.mode == BDA_BATCH_OFF && m_fault_stats ? 1 : 0, inject);
			std::fflush(stdout);
		}
	}
	if (CountTraceEnabled()) {
		m_trace_events.resize(size_t {1} << 18u);
		static bool header = false;
		if (!std::exchange(header, true)) {
			const auto [shader, slot] = CountTraceConsumer();
			std::fprintf(
			    CountTraceFile(),
			    "count-trace: ring=%zu consumer=%016" PRIx64 ":%u\n"
			    "# F: one consumer dispatch; e: the cache writes overlapping its range R (or flips) since "
			    "the previous report of R, or since the previous frame for a new R; i: images overlapping "
			    "R; G: an image-to-buffer copy anywhere.\n"
			    "# flags: A after the last zero clear of R, a write other than the count writer's "
			    "stores (image bytes, merge, nonzero upload, copy, nonzero fill, another shader); P a CPU "
			    "zero clear whose bytes were not all uploaded before the count writer (missing=); Z the "
			    "count writer without a zero clear; I image bytes; U upload of nonzero guest bytes; D "
			    "download; V invalidation; M merge; C CPU fill or copy; S an overlapping image safe to "
			    "download; N new R; O ring overflow. In sig, + repeats, ~ covers R in part, | flip.\n",
			    m_trace_events.size(), shader, slot);
			std::fflush(CountTraceFile());
		}
	}
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	// KYTY_LOOP_GUARD: the limit that guarded programs load (last guard word).
	if (const auto guard = ShaderRecompiler::Spirv::LoopGuardLimit(); guard != 0) {
		auto* faults = m_fault_manager.GetFaultBuffer();
		faults->Fill(faults->Size() - sizeof(uint32_t), sizeof(uint32_t), guard);
	}
	// A host-visible type on a large device-local heap means a resizable BAR; a small (256 MiB) BAR
	// heap could not hold the guest buffers.
	const auto& memory = m_graphics.physical_device_memory_properties;
	const auto* device_only = std::getenv("KYTY_DEVICE_LOCAL_GUEST_BUFFERS");
	const bool force_device_only = device_only != nullptr && std::strcmp(device_only, "1") == 0;
	if (force_device_only) {
		Log::WriteToConsoleAndLog("Buffer cache diagnostic: unmapped device-local guest buffers (BAR path disabled)\n");
		const auto* host_ab = std::getenv("KYTY_HOST_BARRIER_AB");
		if (host_ab != nullptr && std::strcmp(host_ab, "1") == 0) {
			m_scheduler.SetHostReadBarrier(false, true);
			Log::WriteToConsoleAndLog("Host barrier diagnostic: bit 11 adds blanket host visibility; guest buffers stay unmapped\n");
		}
	}
	for (uint32_t i = 0; !force_device_only && i < memory.memoryTypeCount; i++) {
		const auto flags = memory.memoryTypes[i].propertyFlags;
		const auto heap  = memory.memoryHeaps[memory.memoryTypes[i].heapIndex];
		if ((flags & vk::MemoryPropertyFlagBits::eDeviceLocal) &&
		    (flags & vk::MemoryPropertyFlagBits::eHostVisible) &&
		    (flags & vk::MemoryPropertyFlagBits::eHostCoherent) && heap.size >= 4ull * 1024 * MiB) {
			m_guest_usage = MemoryUsage::Guest;
			m_scheduler.SetHostReadBarrier(true);
			break;
		}
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	// KYTY_UNMAP_DEFER: the records' buffers go with the cache; the kernel layer forgets them.
	for (const auto& record: m_deferred) {
		LibKernel::Memory::UnmapDeferAbandon(record.id);
	}
	LibKernel::Memory::DrainUnmapDefer(true);
	if (m_fa_verify != nullptr) [[unlikely]] {
		LibKernel::Memory::SetBackingWriteHook(nullptr, nullptr);
		m_memory_tracker.SetFaultAheadWatch(nullptr);
	}
	if (m_read_wait_top != 0) [[unlikely]] {
		FlushReadWaitStats(m_read_wait_top); // KYTY_READ_WAIT_STATS: the interval still open.
	}
	if (m_exact_verified != 0) [[unlikely]] {
		// KYTY_GUEST_READ_EXACT=verify: a difference would have ended the emulator before.
		std::printf("guest-read-exact: verify compared %" PRIu64 " reads (clean %" PRIu64
		            ", older %" PRIu64 "), no difference\n",
		            m_exact_verified, m_exact_verified - m_exact_verified_older,
		            m_exact_verified_older);
		std::fflush(stdout);
	}
	if (m_exact_store_verified != 0) [[unlikely]] {
		std::printf("guest-read-exact: verify compared %" PRIu64
		            " stores with the ordinary publication and %" PRIu64
		            " with their native execution, no difference\n",
		            m_exact_store_verified, Libs::LibKernel::Memory::GpuExactNativeStoresCompared());
		std::fflush(stdout);
	}
	if (m_gather_notes[static_cast<size_t>(GatherNote::Seen)] != 0) [[unlikely]] {
		// KYTY_CPU_GATHER: the dispatches of the listed programs by what happened to them.
		std::printf("cpu-gather:");
		for (size_t note = 0; note < m_gather_notes.size(); ++note) {
			std::printf(" %s=%" PRIu64, GatherNoteName(static_cast<GatherNote>(note)),
			            m_gather_notes[note]);
		}
		std::printf("\n");
		std::fflush(stdout);
	}
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (!m_trace_events.empty()) [[unlikely]] {
		NoteTraceEvent("invalidate", vaddr, vaddr + size);
	}
	m_memory_tracker.InvalidateRegion(vaddr, size,
	                                  [this, vaddr, size] { ReadMemory(vaddr, size, true); });
	QueueBdaSync(vaddr, size);
}

void BufferCache::UnmapMemory(uint64_t vaddr, uint64_t size, uint8_t backing,
                              UnmapDiscard discard,
                              const LibKernel::Memory::UnmapDeferOffer* defer) {
	// perf.csv unmap_inval_ms: the tracker walk and the downloads with their waits.
	const Common::DebugCounters::ScopedTimer timer(
	    Common::DebugCounters::Counter::UnmapInvalidateNs);
	m_unmap_begin   = vaddr;
	m_unmap_end     = vaddr + size;
	m_unmap_backing = backing;
	m_unmap_discard = discard;
	m_unmap_offer   = defer;
	InvalidateMemory(vaddr, size);
	m_unmap_end     = 0;
	m_unmap_discard = UnmapDiscard::Copy;
	m_unmap_offer   = nullptr;
	if (!m_defer_candidates.empty()) [[unlikely]] {
		RegisterDeferred(*defer); // KYTY_UNMAP_DEFER.
	}
}

// KYTY_UNMAP_DEFER (bufferCache.h). Whether the GPU-written ranges of this window of the running
// unmap command stay in the buffer; with =1 the caller then leaves without a download. verify
// notes the same ranges and lets the download go on.
bool BufferCache::DeferUnmapDownload(const Buffer& buffer, uint64_t vaddr, uint64_t size,
                                     std::span<const vk::BufferCopy> copies,
                                     uint64_t                        write_tick) {
	namespace Memory = Libs::LibKernel::Memory;
	const auto& offer = *m_unmap_offer;
	// The conditions of the readback in place, which is how the bytes are read later.
	if (m_unmap_backing != 0 || buffer.Mapped().empty() || write_tick == 0 ||
	    !Common::AbSwitch::Enabled(Common::AbSwitch::DIRECT_READBACK)) {
		return false;
	}
	// Every GPU-written range of the window has direct memory of the unmapped range behind it.
	// The window itself may reach beyond that range (it is cut to the buffer, not to the unmap):
	// what counts is that none of the bytes it would publish lies out there.
	(void)vaddr;
	(void)size;
	const auto base = buffer.CpuAddress();
	for (const auto& copy: copies) {
		if (!Memory::UnmapDeferCovers(offer, base + copy.srcOffset, copy.size)) {
			return false;
		}
	}
	for (const auto& copy: copies) {
		m_defer_candidates.push_back({base + copy.srcOffset, copy.size, write_tick});
	}
	return !offer.verify;
}

// After the unmap command's invalidation: verify's downloads have published by now.
void BufferCache::RegisterDeferred(const LibKernel::Memory::UnmapDeferOffer& offer) {
	namespace Memory = Libs::LibKernel::Memory;
	DeferredUnmap record;
	record.id     = offer.id;
	record.verify = offer.verify;
	record.born   = m_gc_tick;
	record.begin  = UINT64_MAX;
	for (const auto& candidate: m_defer_candidates) {
		Memory::UnmapDeferRegister(offer, candidate.vaddr, candidate.size);
		record.ranges.emplace_back(candidate.vaddr, candidate.size);
		record.begin      = std::min(record.begin, candidate.vaddr);
		record.end        = std::max(record.end, candidate.vaddr + candidate.size);
		record.write_tick = std::max(record.write_tick, candidate.write_tick);
	}
	m_defer_candidates.clear();
	m_deferred.push_back(std::move(record));
}

// Forgets the records that the kernel layer ended (a release of their direct memory).
void BufferCache::SyncDeferred() {
	namespace Memory = Libs::LibKernel::Memory;
	const auto generation = Memory::UnmapDeferGeneration();
	if (generation == m_deferred_generation) {
		return;
	}
	m_deferred_generation = generation;
	std::erase_if(m_deferred, [](const DeferredUnmap& record) {
		return !record.resolving && !Memory::UnmapDeferIsPending(record.id);
	});
}

static bool DeferredRecordOverlaps(const auto& record, uint64_t vaddr, uint64_t size) {
	if (vaddr >= record.end || record.begin >= vaddr + size) {
		return false;
	}
	return std::ranges::any_of(record.ranges, [&](const auto& range) {
		return range.first < vaddr + size && vaddr < range.first + range.second;
	});
}

bool BufferCache::DeferredOverlaps(uint64_t vaddr, uint64_t size) {
	SyncDeferred();
	return std::ranges::any_of(m_deferred, [&](const DeferredUnmap& record) {
		return DeferredRecordOverlaps(record, vaddr, size);
	});
}

// Reads the record's bytes from the buffers that hold them now and publishes them by physical
// offset (verify: compares them with the backing). Release (verify, ahead of a release): the
// record stays, the release ends it.
void BufferCache::ResolveDeferred(uint64_t id, LibKernel::Memory::UnmapDeferReason reason) {
	namespace Memory = Libs::LibKernel::Memory;
	const auto find = [&]() -> DeferredUnmap* {
		const auto found = std::ranges::find(m_deferred, id, &DeferredUnmap::id);
		return found != m_deferred.end() ? &*found : nullptr;
	};
	auto* record = find();
	if (record == nullptr || record->resolving) {
		return;
	}
	if (!Memory::UnmapDeferIsPending(id)) {
		std::erase_if(m_deferred, [id](const DeferredUnmap& other) { return other.id == id; });
		return;
	}
	KYTY_PROFILER_BLOCK("Readback: deferred unmap publication");
	record->resolving = true;
	// As the readback in place: the bytes are the GPU's once the last writer's tick has completed.
	// A completion that runs inside the waits can join the record's buffer into a new one, whose
	// copy is then the last writer (DeferredJoin).
	for (;;) {
		const auto tick = record->write_tick;
		if (tick >= m_scheduler.CurrentTick()) {
			m_scheduler.FlushUrgent();
		}
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		record = find();
		EXIT_IF(record == nullptr);
		if (record->write_tick == tick) {
			break;
		}
	}
	Memory::UnmapDeferOpen(id);
	const bool verify = record->verify;
	const auto ranges = record->ranges;
	for (const auto& [vaddr, size]: ranges) {
		const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
		if (owner == nullptr || !*owner || !m_slot_buffers[*owner].IsInBounds(vaddr, size) ||
		    m_slot_buffers[*owner].Mapped().empty()) {
			EXIT("unmap-defer%s: UNSAFE: no readable buffer holds 0x%016" PRIx64 "+0x%" PRIx64
			     " of record %" PRIu64 " any more\n",
			     verify ? "-verify" : "", vaddr, size, id);
		}
		const auto& buffer = m_slot_buffers[*owner];
		ReadWriteCombined(buffer.Mapped().data() + buffer.Offset(vaddr), size,
		                  [&](const uint8_t* bytes, uint64_t offset, uint64_t count) {
			                  if (verify) {
				                  (void)Memory::UnmapDeferCompare(id, vaddr + offset, bytes, count,
				                                                  reason);
			                  } else {
				                  (void)Memory::UnmapDeferPublish(id, vaddr + offset, bytes, count);
			                  }
		                  });
	}
	Memory::UnmapDeferFinish(id, reason, true);
	if (reason == Memory::UnmapDeferReason::Release) {
		record            = find();
		record->resolving = false;
		return;
	}
	std::erase_if(m_deferred, [id](const DeferredUnmap& other) { return other.id == id; });
}

void BufferCache::ResolveDeferredUnmaps(std::span<const uint64_t>           ids,
                                        LibKernel::Memory::UnmapDeferReason reason) {
	namespace Memory = Libs::LibKernel::Memory;
	SyncDeferred();
	for (const auto id: ids) {
		if (std::ranges::find(m_deferred, id, &DeferredUnmap::id) != m_deferred.end()) {
			ResolveDeferred(id, reason);
		} else if (Memory::UnmapDeferIsPending(id)) {
			Memory::UnmapDeferFinish(id, reason, false); // Ends the process unless compared.
		}
	}
}

void BufferCache::ResolveDeferredIn(uint64_t vaddr, uint64_t size,
                                    LibKernel::Memory::UnmapDeferReason reason) {
	SyncDeferred();
	for (size_t i = 0; i < m_deferred.size();) {
		const auto& record = m_deferred[i];
		if (record.resolving || !DeferredRecordOverlaps(record, vaddr, size)) {
			i++;
			continue;
		}
		ResolveDeferred(record.id, reason);
		i = 0; // The list changed.
	}
}

void BufferCache::ResolveDeferredAged() {
	SyncDeferred();
	for (size_t i = 0; i < m_deferred.size();) {
		const auto& record = m_deferred[i];
		if (record.resolving || m_gc_tick - record.born < 2) {
			i++;
			continue;
		}
		ResolveDeferred(record.id, LibKernel::Memory::UnmapDeferReason::Age);
		i = 0;
	}
}

// JoinOverlap is about to copy `old_buffer` into its new buffer in the open command buffer: the
// bytes of records, and of the running unmap command's candidates, move with it, and that copy
// is their last writer from now on. Nothing is waited for here: a join can run inside the
// completions of a wait. A new buffer without a host mapping cannot be read in place; a record
// that has to be published from one ends the process there (ResolveDeferred).
void BufferCache::DeferredJoin(const Buffer& old_buffer) {
	const auto base = old_buffer.CpuAddress();
	const auto size = old_buffer.Size();
	const auto tick = m_scheduler.CurrentTick();
	for (auto& candidate: m_defer_candidates) {
		if (candidate.vaddr < base + size && base < candidate.vaddr + candidate.size) {
			candidate.write_tick = std::max(candidate.write_tick, tick);
		}
	}
	for (auto& record: m_deferred) {
		if (DeferredRecordOverlaps(record, base, size)) {
			record.write_tick = std::max(record.write_tick, tick);
		}
	}
}

uint32_t BufferCache::InvalidateWriteFault(uint64_t vaddr, const FaultAheadPolicy& policy,
                                           uint64_t clip_begin, uint64_t clip_end) {
	if (!m_trace_events.empty()) [[unlikely]] {
		NoteTraceEvent("invalidate", vaddr, vaddr + 1);
	}
	// The run is queued under the tracker's region lock, after its pages are marked and before
	// they become writable (RegionManager::MarkWriteFault): a write into a page that did not fault
	// can then never precede its mark or its place in the queue. m_bda_sync_mutex is a leaf lock.
	const auto ahead = m_memory_tracker.InvalidateWriteFault(
	    vaddr, policy, clip_begin, clip_end, [this, vaddr] { ReadMemory(vaddr, 1, true); },
	    [this](uint64_t address, uint64_t bytes) noexcept { QueueBdaSync(address, bytes); });
	QueueBdaSync(vaddr, 1);
	return ahead;
}

// KYTY_READBACK_GUEST_WAIT (2026-12-07, default off until measured): =1 on, =ab while AbSwitch bit
// 39 is set (RECORD_BINDINGS_PAYLOAD, which no code reads; KYTY_VBLANK_ALT, KYTY_UNMAP_TARGETED and
// KYTY_RESOLVE_MULTI must stay unset). A guest thread reading GPU-written memory first asks the GPU
// thread only for the write tick it would wait for (submitting the writes if still recorded), waits
// for it itself, and then runs the unchanged synchronous readback, which finds the tick complete.
// 4K fight (run 4k-16): the command processor spent ~6% of its samples waiting inside guest
// readbacks (ReadMemory -> DownloadBufferMemory -> MasterSemaphore::Wait) instead of processing
// command buffers that were already queued.
static bool ReadbackGuestWait() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_READBACK_GUEST_WAIT");
		if (value == nullptr) return 0;
		if (std::strcmp(value, "1") == 0) return 1;
		if (std::strcmp(value, "ab") == 0) return 2;
		return 0;
	}();
	return mode == 1 ||
	       (mode == 2 && Common::AbSwitch::Enabled(Common::AbSwitch::RECORD_BINDINGS_PAYLOAD));
}

static std::pair<uint64_t, uint64_t> ReadbackWindow(const Buffer& buffer, uint64_t vaddr,
                                                    uint64_t size) {
	using namespace Common::AbSwitch;
	const uint64_t window = Enabled(DOWNLOAD_WINDOW_4K)      ? 4 * 1024
	                        : Enabled(DOWNLOAD_WINDOW_16K)   ? 16 * 1024
	                        : Enabled(SMALL_DOWNLOAD_WINDOW) ? 64 * 1024
	                                                         : DownloadWindowSize;
	const auto start = std::max(Common::AlignDown(vaddr, window), buffer.CpuAddress());
	const auto end   = std::min(std::max(start + window, vaddr + size),
	                            buffer.CpuAddress() + buffer.Size());
	return {start, end};
}

// KYTY_BUFFER_REGROW bit 0 (value 1): the walk a readback makes in place of FindBuffer, which
// would create the hull of the range and of every buffer it overlaps: a new allocation of the
// hull's size, a GPU copy of each old buffer, and a readback that waits for the tick of those
// copies. GPU-modified tracker pages exist only under cached buffers (ObtainBuffer marks them
// inside the bound buffer, a join carries them over, the collector deletes only clean or downloaded
// buffers), so the parts hold every byte the hull's download would publish. `func` may submit and
// wait: neither runs a deferred operation, so no buffer is created or deleted under the walk, and
// the map is searched again for every part all the same.
template <typename Func>
void BufferCache::ForEachReadbackPart(uint64_t vaddr, uint64_t size, Func&& func) {
	const auto end = vaddr + size;
	for (auto cursor = vaddr; cursor < end;) {
		auto it = m_buffers.upper_bound(cursor);
		if (it != m_buffers.begin()) {
			const auto  previous = std::prev(it);
			const auto& before   = m_slot_buffers[previous->second];
			if (before.CpuAddress() + before.Size() > cursor) {
				it = previous;
			}
		}
		if (it == m_buffers.end() || it->first >= end) {
			break;
		}
		auto&      buffer = m_slot_buffers[it->second];
		const auto first  = std::max(buffer.CpuAddress(), cursor);
		const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), end);
		cursor            = last;
		func(buffer, first, last - first);
	}
}

uint64_t BufferCache::PendingReadbackTick(uint64_t vaddr, uint64_t size, bool is_write) {
	if ((is_write && !IsRegionRegistered(vaddr, size)) || !IsRegionGpuModified(vaddr, size)) {
		return 0;
	}
	uint64_t tick = 0;
	if (WalkReadbacks() && vaddr != 0) {
		// The newest tick over the parts the readback will download, so a range over several
		// buffers keeps its guest-side wait. (Address 0 stays with FindBuffer's null buffer.)
		if (!GuestRange {vaddr, size}.Valid()) {
			EXIT("BufferCache: invalid buffer discovery request\n");
		}
		ForEachReadbackPart(vaddr, size, [&](Buffer& part, uint64_t first, uint64_t bytes) {
			if (!IsRegionGpuModified(first, bytes)) {
				return;
			}
			const auto [start, end] = ReadbackWindow(part, first, bytes);
			const vk::BufferCopy window {start - part.CpuAddress(), 0, end - start};
			tick = std::max(tick, ReadbackWriteTick(part, part.CpuAddress(), {&window, 1}));
		});
	} else {
		const bool  nested = std::exchange(m_readback_create, true);
		const auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		m_readback_create  = nested;
		const auto [start, end] = ReadbackWindow(buffer, vaddr, size);
		// The whole window: at least the writes the readback's copies overlap.
		const vk::BufferCopy window {start - buffer.CpuAddress(), 0, end - start};
		tick = ReadbackWriteTick(buffer, buffer.CpuAddress(), {&window, 1});
	}
	if (tick == 0 || m_scheduler.IsFree(tick)) {
		return 0;
	}
	if (tick >= m_scheduler.CurrentTick()) {
		m_scheduler.FlushUrgent(); // The writes are still being recorded.
	}
	return tick;
}

namespace {

// KYTY_READ_WAIT_STATS (BufferCache::ReadWaitSample): the reads of one interval by reader, by
// tracker page and by first address. One table for the process: the emulator has one BufferCache
// and records on the GPU thread; the lock serves the test fixtures and the destructor's flush.
struct ReadWaitTable {
	using Sample = BufferCache::ReadWaitSample;
	static constexpr int64_t IntervalNs = 1'000'000'000;
	// A read counts as a wait from 20 us on, as KYTY_SRT_DIRTY_STATS counts one.
	static constexpr int64_t WaitedNs = 20'000;

	struct Counts {
		uint64_t n = 0, waits = 0, dirty = 0, changed = 0, older_done = 0, staged = 0;
		int64_t  wait_ns = 0, total_ns = 0, max_ns = 0;
		// KYTY_READBACK_GUEST_WAIT: reads whose reader waited on its own thread first, and those
		// waits. They are not part of wait_ns, max_ns or the classes (the command's own wait).
		uint64_t guest    = 0;
		int64_t  guest_ns = 0;
		// By ReadWaitSample::Class, each with the wait its reads measured.
		std::array<uint64_t, 4> classes {};
		std::array<int64_t, 4>  class_ns {};

		// What the reads waited in all, on the command processor and on their own threads.
		[[nodiscard]] int64_t AllWaitNs() const noexcept { return wait_ns + guest_ns; }

		void Add(const Counts& other) noexcept {
			n += other.n;
			waits += other.waits;
			dirty += other.dirty;
			changed += other.changed;
			older_done += other.older_done;
			staged += other.staged;
			wait_ns += other.wait_ns;
			total_ns += other.total_ns;
			max_ns = std::max(max_ns, other.max_ns);
			guest += other.guest;
			guest_ns += other.guest_ns;
			for (size_t i = 0; i < classes.size(); i++) {
				classes[i] += other.classes[i];
				class_ns[i] += other.class_ns[i];
			}
		}
	};
	struct Reader {
		Counts counts;
	};
	struct Page {
		Counts   counts;
		uint64_t addresses = 0;
	};
	struct Entry {
		Counts counts;
		Sample worst; // The read of the interval that waited longest.
	};
	using AddressKey = std::pair<uint64_t, bool>; // {address, read by the command processor}

	// KYTY_GUEST_READ_EXACT: the attempts of the interval by result (BufferCache::ExactRead).
	struct Exact {
		std::array<uint64_t, static_cast<size_t>(BufferCache::ExactRead::Count)> results {};
		int64_t                                                                  older_wait_ns = 0;

		[[nodiscard]] uint64_t Attempts() const noexcept {
			uint64_t n = 0;
			for (const auto value: results) {
				n += value;
			}
			return n;
		}
		[[nodiscard]] uint64_t Served() const noexcept {
			return results[static_cast<size_t>(BufferCache::ExactRead::ServedClean)] +
			       results[static_cast<size_t>(BufferCache::ExactRead::ServedOlder)];
		}
		void Add(BufferCache::ExactRead result, int64_t wait_ns) noexcept {
			results[static_cast<size_t>(result)]++;
			older_wait_ns += wait_ns;
		}
	};
	struct ExactInstruction {
		Exact                   counts;
		std::array<uint8_t, 16> code {};
		uint8_t                 code_bytes = 0;
	};

	std::mutex                  mutex;
	std::map<uint64_t, Reader>  readers; // By cp << 40 | source << 32 | packet.
	std::map<AddressKey, Entry> entries;
	Counts                      total;
	uint64_t                    misses = 0, mismatches = 0, evicted = 0;
	int64_t                     first_ns = 0, last_ns = 0, first_unix_ms = 0;
	// Exact reads: all, by reader (the key of `readers`) and by {instruction, read by the CP}.
	Exact                                  exact_total;
	std::map<uint64_t, Exact>              exact_readers;
	std::map<AddressKey, ExactInstruction> exact_instructions;
	// Exact stores (BufferCache::WriteExact): all and by instruction.
	Exact                                  exact_store_total;
	std::map<AddressKey, ExactInstruction> exact_store_instructions;
	// Windows with exact serves at the moment a readback command published them, by who ran
	// that command: 0 a guest thread's read, 1 the command processor's own read, 2 a write.
	struct WindowEnd {
		uint64_t n = 0, waited = 0, at_limit = 0, at_limit_waited = 0, serves = 0;
		uint32_t max_serves = 0;
		int64_t  wait_ns = 0, gap_ns = 0;
	};
	std::array<WindowEnd, 3> exact_window_ends {};

	[[nodiscard]] bool Pending() const noexcept {
		return total.n != 0 || misses != 0 || exact_total.Attempts() != 0 ||
		       exact_store_total.Attempts() != 0;
	}
};

ReadWaitTable& GetReadWaitTable() {
	// Never destroyed: the cache's destructor flushes it, possibly during static destruction.
	static auto* const table = new ReadWaitTable;
	return *table;
}

const char* ReadWaitClassName(BufferCache::ReadWaitSample::Class read_class) noexcept {
	using Class = BufferCache::ReadWaitSample::Class;
	switch (read_class) {
		case Class::NoWait: return "nowait";
		case Class::Clean: return "clean";
		case Class::Older: return "older";
		case Class::Same: return "same";
	}
	return "unknown";
}

ReadWaitTable::Counts ReadWaitCounts(const BufferCache::ReadWaitSample& sample) noexcept {
	using Class = BufferCache::ReadWaitSample::Class;
	ReadWaitTable::Counts counts;
	const auto            index = static_cast<size_t>(sample.read_class);
	counts.n                    = 1;
	// A read waited when its command or (KYTY_READBACK_GUEST_WAIT) its own thread did.
	counts.waits =
	    sample.wait_ns + sample.guest_wait_ns >= ReadWaitTable::WaitedNs ? 1 : 0;
	counts.dirty                = sample.dirty ? 1 : 0;
	counts.changed              = sample.changed ? 1 : 0;
	counts.older_done           = sample.read_class == Class::Older && sample.exact_done ? 1 : 0;
	counts.staged               = sample.path == 'S' ? 1 : 0;
	counts.wait_ns              = sample.wait_ns;
	counts.total_ns             = sample.total_ns;
	counts.max_ns               = sample.wait_ns;
	counts.guest                = sample.guest_tick != 0 ? 1 : 0;
	counts.guest_ns             = sample.guest_wait_ns;
	counts.classes[index]       = 1;
	counts.class_ns[index]      = sample.wait_ns;
	return counts;
}

// The counters of one report line.
void FormatReadWaitCounts(const ReadWaitTable::Counts& counts, char* text, size_t size) noexcept {
	using Class   = BufferCache::ReadWaitSample::Class;
	const auto ms = [](int64_t ns) { return static_cast<double>(ns) / 1e6; };
	const auto of = [](Class read_class) { return static_cast<size_t>(read_class); };
	std::snprintf(text, size,
	              "n=%" PRIu64 " waits=%" PRIu64 " wait_ms=%.3f max_ms=%.3f total_ms=%.3f"
	              " nowait=%" PRIu64 " nowait_ms=%.3f clean=%" PRIu64 " clean_ms=%.3f"
	              " older=%" PRIu64 " older_ms=%.3f older_done=%" PRIu64 " same=%" PRIu64
	              " same_ms=%.3f dirty=%" PRIu64 " changed=%" PRIu64 " staged=%" PRIu64
	              " guest=%" PRIu64 " guest_ms=%.3f",
	              counts.n, counts.waits, ms(counts.wait_ns), ms(counts.max_ns),
	              ms(counts.total_ns), counts.classes[of(Class::NoWait)],
	              ms(counts.class_ns[of(Class::NoWait)]), counts.classes[of(Class::Clean)],
	              ms(counts.class_ns[of(Class::Clean)]), counts.classes[of(Class::Older)],
	              ms(counts.class_ns[of(Class::Older)]), counts.older_done,
	              counts.classes[of(Class::Same)], ms(counts.class_ns[of(Class::Same)]),
	              counts.dirty, counts.changed, counts.staged, counts.guest, ms(counts.guest_ns));
}

// The counters of one 'exact' report line.
void FormatExactCounts(const ReadWaitTable::Exact& exact, char* text, size_t size) noexcept {
	using Result  = BufferCache::ExactRead;
	const auto of = [&](Result result) { return exact.results[static_cast<size_t>(result)]; };
	std::snprintf(text, size,
	              "attempts=%" PRIu64 " served_clean=%" PRIu64 " served_older=%" PRIu64
	              " older_wait_ms=%.3f refused: undecodable=%" PRIu64 " untracked=%" PRIu64
	              " nowait=%" PRIu64 " genuine=%" PRIu64 " limit=%" PRIu64 " guard=%" PRIu64,
	              exact.Attempts(), of(Result::ServedClean), of(Result::ServedOlder),
	              static_cast<double>(exact.older_wait_ns) / 1e6, of(Result::Undecodable),
	              of(Result::NotTracked), of(Result::WouldNotWait), of(Result::Genuine),
	              of(Result::ServeLimit), of(Result::Guard));
}

// The `top` items of an exact-read map: the most attempts first, then the most serves.
template <typename Map, typename Counts>
std::vector<const typename Map::value_type*> ExactTop(const Map& map, uint32_t top, Counts&& counts) {
	std::vector<const typename Map::value_type*> items;
	items.reserve(map.size());
	for (const auto& item: map) {
		items.push_back(&item);
	}
	std::stable_sort(items.begin(), items.end(), [&](const auto* a, const auto* b) {
		const auto& x = counts(a->second);
		const auto& y = counts(b->second);
		return x.Attempts() != y.Attempts() ? x.Attempts() > y.Attempts() : x.Served() > y.Served();
	});
	if (items.size() > top) {
		items.resize(top);
	}
	return items;
}

// The `top` items of `map` that waited longest, on the command processor and (guest_ms) on the
// readers' own threads together; among equals the most reads, then map order.
template <typename Map>
std::vector<const typename Map::value_type*> ReadWaitTop(const Map& map, uint32_t top) {
	std::vector<const typename Map::value_type*> items;
	items.reserve(map.size());
	for (const auto& item: map) {
		items.push_back(&item);
	}
	std::stable_sort(items.begin(), items.end(), [](const auto* a, const auto* b) {
		const auto& x = a->second.counts;
		const auto& y = b->second.counts;
		return x.AllWaitNs() != y.AllWaitNs() ? x.AllWaitNs() > y.AllWaitNs() : x.n > y.n;
	});
	if (items.size() > top) {
		items.resize(top);
	}
	return items;
}

// Prints the interval and empties the table. The caller holds the table's lock.
void PrintReadWaitStats(ReadWaitTable& table, uint32_t top) {
	if (!table.Pending()) {
		return;
	}
	std::map<ReadWaitTable::AddressKey, ReadWaitTable::Page> pages;
	for (const auto& [key, entry]: table.entries) {
		auto& page = pages[{key.first & ~(TRACKER_PAGE_SIZE - 1), key.second}];
		page.counts.Add(entry.counts);
		page.addresses++;
	}
	const auto reader = [](bool cp) { return cp ? "cp" : "guest"; };
	// An empty name would leave a field without a value.
	const auto word = [](const char* value) {
		return value != nullptr && *value != '\0' ? value : "-";
	};
	char text[640];
	FormatReadWaitCounts(table.total, text, sizeof(text));
	std::printf("read-wait: unix_ms=%" PRId64 " span_ms=%.1f %s misses=%" PRIu64
	            " mismatch=%" PRIu64 " evicted=%" PRIu64 " readers=%zu pages=%zu addrs=%zu\n",
	            table.first_unix_ms,
	            static_cast<double>(table.last_ns - table.first_ns) / 1e6, text, table.misses,
	            table.mismatches, table.evicted, table.readers.size(), pages.size(),
	            table.entries.size());
	for (const auto* item: ReadWaitTop(table.readers, top)) {
		FormatReadWaitCounts(item->second.counts, text, sizeof(text));
		std::printf("read-wait:   reader thread=%s src=%u pm4=0x%x %s\n",
		            reader((item->first >> 40u) != 0),
		            static_cast<unsigned>((item->first >> 32u) & 0xffu),
		            static_cast<unsigned>(item->first & 0xffffffffu), text);
	}
	for (const auto* item: ReadWaitTop(pages, top)) {
		FormatReadWaitCounts(item->second.counts, text, sizeof(text));
		std::printf("read-wait:   page=0x%" PRIx64 " thread=%s addrs=%" PRIu64 " %s\n",
		            item->first.first, reader(item->first.second), item->second.addresses, text);
	}
	for (const auto* item: ReadWaitTop(table.entries, top)) {
		const auto& worst = item->second.worst;
		char        code[2 * 16 + 1] = ""; // Two digits for each of the 16 bytes kept.
		for (size_t i = 0; i < worst.code_bytes && i < worst.code.size(); i++) {
			std::snprintf(code + 2 * i, 3, "%02x", static_cast<unsigned>(worst.code[i]));
		}
		FormatReadWaitCounts(item->second.counts, text, sizeof(text));
		// After "worst:", the read of this address that waited longest in the interval.
		std::printf("read-wait:   addr=0x%" PRIx64 " thread=%s %s worst: size=%" PRIu64
		            " class=%s path=%c src=%u pm4=0x%x dirty_bytes=%u/%" PRIu64 " te=%" PRIu64
		            " te_done=%d tw=%" PRIu64 " waited=%" PRIu64 " known=%" PRIu64
		            " wait_ms=%.3f guest_tick=%" PRIu64 " guest_ms=%.3f cover=[0x%" PRIx64
		            ",0x%" PRIx64 ") cover_tick=%" PRIu64
		            " site=%s cover_packet=%s writer=%016" PRIx64 " wcover=[0x%" PRIx64
		            ",0x%" PRIx64 ") wsite=%s wwriter=%016" PRIx64 " before=%0*" PRIx64
		            " after=%0*" PRIx64 " value=%s rip=0x%" PRIx64 " code=%s\n",
		            item->first.first, reader(item->first.second), text, worst.size,
		            ReadWaitClassName(worst.read_class), worst.path,
		            static_cast<unsigned>(worst.source), static_cast<unsigned>(worst.packet),
		            static_cast<unsigned>(worst.dirty_bytes), worst.exact_end - worst.address,
		            worst.exact_tick, worst.exact_done ? 1 : 0, worst.window_tick,
		            worst.waited_tick, worst.known_tick,
		            static_cast<double>(worst.wait_ns) / 1e6, worst.guest_tick,
		            static_cast<double>(worst.guest_wait_ns) / 1e6, worst.cover.begin,
		            worst.cover.end, worst.cover.tick, word(worst.cover_site),
		            word(worst.cover_packet), worst.cover.writer, worst.window_cover.begin,
		            worst.window_cover.end, word(worst.window_site), worst.window_cover.writer,
		            2 * static_cast<int>(worst.value_bytes), worst.before,
		            2 * static_cast<int>(worst.value_bytes), worst.after,
		            !worst.value_known ? "unknown" : worst.changed ? "changed" : "same", worst.rip,
		            word(code));
	}
	// KYTY_GUEST_READ_EXACT: the exact reads of the interval, all, by reader and by instruction;
	// then the exact stores, all and by instruction ('exact-store' lines).
	const auto of_instruction =
	    [](const ReadWaitTable::ExactInstruction& entry) -> const ReadWaitTable::Exact& {
		return entry.counts;
	};
	const auto print_instructions = [&](const auto& instructions, const char* label) {
		for (const auto* item: ExactTop(instructions, top, of_instruction)) {
			const auto& entry            = item->second;
			char        code[2 * 16 + 1] = "";
			for (size_t i = 0; i < entry.code_bytes && i < entry.code.size(); i++) {
				std::snprintf(code + 2 * i, 3, "%02x", static_cast<unsigned>(entry.code[i]));
			}
			FormatExactCounts(entry.counts, text, sizeof(text));
			std::printf("read-wait:   %s rip=0x%" PRIx64 " thread=%s code=%s %s\n", label,
			            item->first.first, reader(item->first.second), word(code), text);
		}
	};
	if (table.exact_total.Attempts() != 0) {
		FormatExactCounts(table.exact_total, text, sizeof(text));
		std::printf("read-wait:   exact total %s readers=%zu instructions=%zu\n", text,
		            table.exact_readers.size(), table.exact_instructions.size());
		const auto plain = [](const ReadWaitTable::Exact& exact) -> const ReadWaitTable::Exact& {
			return exact;
		};
		for (const auto* item: ExactTop(table.exact_readers, top, plain)) {
			FormatExactCounts(item->second, text, sizeof(text));
			std::printf("read-wait:   exact reader thread=%s src=%u pm4=0x%x %s\n",
			            reader((item->first >> 40u) != 0),
			            static_cast<unsigned>((item->first >> 32u) & 0xffu),
			            static_cast<unsigned>(item->first & 0xffffffffu), text);
		}
		print_instructions(table.exact_instructions, "exact");
	}
	if (table.exact_store_total.Attempts() != 0) {
		FormatExactCounts(table.exact_store_total, text, sizeof(text));
		std::printf("read-wait:   exact-store total %s instructions=%zu\n", text,
		            table.exact_store_instructions.size());
		print_instructions(table.exact_store_instructions, "exact-store");
	}
	// The windows with exact serves that a readback command published in the interval: who
	// touched the served window next, whether that access still waited, and how long after the
	// last serve it came.
	static constexpr const char* enders[] = {"guest-read", "cp-read", "write"};
	for (size_t i = 0; i < table.exact_window_ends.size(); i++) {
		const auto& end = table.exact_window_ends[i];
		if (end.n == 0) {
			continue;
		}
		std::printf("read-wait:   exact window-end by=%s n=%" PRIu64 " waited=%" PRIu64
		            " wait_ms=%.3f at_limit=%" PRIu64 " at_limit_waited=%" PRIu64 " serves=%" PRIu64
		            " max_serves=%u avg_gap_ms=%.3f\n",
		            enders[i], end.n, end.waited, static_cast<double>(end.wait_ns) / 1e6,
		            end.at_limit, end.at_limit_waited, end.serves,
		            static_cast<unsigned>(end.max_serves),
		            static_cast<double>(end.gap_ns) / 1e6 / static_cast<double>(end.n));
	}
	std::fflush(stdout);
	table.readers.clear();
	table.entries.clear();
	table.total  = {};
	table.misses = table.mismatches = table.evicted = 0;
	table.first_ns = table.last_ns = table.first_unix_ms = 0;
	table.exact_total = {};
	table.exact_readers.clear();
	table.exact_instructions.clear();
	table.exact_store_total = {};
	table.exact_store_instructions.clear();
	table.exact_window_ends = {};
}

// An interval opens with its first read and is printed by the first read that arrives once it
// has run for IntervalNs (or by the cache's destructor).
void OpenReadWaitInterval(ReadWaitTable& table, int64_t now) {
	if (!table.Pending()) {
		table.first_ns      = now;
		table.first_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		                          std::chrono::system_clock::now().time_since_epoch())
		                          .count();
	}
	table.last_ns = now;
}

void RollReadWaitInterval(ReadWaitTable& table, int64_t now, uint32_t top) {
	if (table.Pending() && now - table.first_ns >= ReadWaitTable::IntervalNs) {
		PrintReadWaitStats(table, top);
	}
	OpenReadWaitInterval(table, now);
}

// KYTY_GUEST_READ_EXACT: a readback command published a window that had exact serves.
void NoteExactWindowEnd(uint32_t top, size_t ender, bool waited, int64_t waited_ns,
                        uint32_t serves, bool at_limit, int64_t gap_ns) {
	auto&            table = GetReadWaitTable();
	const auto       now   = CommandScheduler::NowNs();
	std::scoped_lock lock(table.mutex);
	RollReadWaitInterval(table, now, top);
	auto& end = table.exact_window_ends[ender < table.exact_window_ends.size() ? ender : 0];
	end.n++;
	end.waited += waited ? 1 : 0;
	end.at_limit += at_limit ? 1 : 0;
	end.at_limit_waited += at_limit && waited ? 1 : 0;
	end.serves += serves;
	end.max_serves = std::max(end.max_serves, serves);
	end.wait_ns += waited_ns;
	end.gap_ns += gap_ns;
}

void NoteReadWaitSample(const BufferCache::ReadWaitSample& sample, uint32_t top) {
	auto&            table = GetReadWaitTable();
	const auto       now   = CommandScheduler::NowNs();
	std::scoped_lock lock(table.mutex);
	RollReadWaitInterval(table, now, top);
	const auto counts = ReadWaitCounts(sample);
	table.total.Add(counts);
	table.mismatches += sample.mismatch ? 1 : 0;
	table.evicted += sample.evicted ? 1 : 0;
	const uint64_t reader = (sample.cp ? uint64_t {1} << 40u : 0) |
	                        static_cast<uint64_t>(sample.source) << 32u | sample.packet;
	table.readers[reader].counts.Add(counts);
	auto& entry = table.entries[{sample.address, sample.cp}];
	if (entry.counts.n == 0 || sample.wait_ns + sample.guest_wait_ns >
	                               entry.worst.wait_ns + entry.worst.guest_wait_ns) {
		entry.worst = sample;
	}
	entry.counts.Add(counts);
}

// A read whose range was no longer GPU-modified when its command ran: published meanwhile.
// `guest_waited`: its reader had waited on its own thread first (KYTY_READBACK_GUEST_WAIT), for
// guest_wait_ns; that wait has no sample to go to and is kept in the interval's totals.
void NoteReadWaitMiss(uint32_t top, bool guest_waited, int64_t guest_wait_ns) {
	auto&            table = GetReadWaitTable();
	const auto       now   = CommandScheduler::NowNs();
	std::scoped_lock lock(table.mutex);
	RollReadWaitInterval(table, now, top);
	table.misses++;
	if (guest_waited) {
		table.total.guest++;
		table.total.guest_ns += guest_wait_ns;
	}
}

} // namespace

uint32_t BufferCache::ParseReadWaitStats(const char* text) noexcept {
	constexpr unsigned long long top_default = 8;
	constexpr unsigned long long top_max     = 64;
	if (text == nullptr || *text < '0' || *text > '9') {
		return 0;
	}
	const auto value = std::strtoull(text, nullptr, 10);
	return static_cast<uint32_t>(value == 1 ? top_default : std::min(value, top_max));
}

void BufferCache::FlushReadWaitStats(uint32_t top) {
	auto&            table = GetReadWaitTable();
	std::scoped_lock lock(table.mutex);
	PrintReadWaitStats(table, top);
}

// KYTY_READ_WAIT_STATS: the reader, taken on its own thread before the command is sent.
struct BufferCache::ReadWaitCaller {
	uint64_t rip     = 0;     // The faulting instruction; 0 when the read is not a host exception.
	uint32_t packet  = 0;     // FrameTrace::t_packet: the PM4 packet around a read of the CP.
	uint32_t samples = 0;     // Downloads of this read that were recorded.
	uint8_t  source  = 0;     // FrameTrace::t_source.
	bool     cp      = false; // The command processor itself reads.
	// KYTY_READBACK_GUEST_WAIT: the tick the reader waited for on its own thread before the
	// command (0: none), and that wait.
	uint64_t guest_tick    = 0;
	int64_t  guest_wait_ns = 0;
};

struct BufferCache::ReadWaitProbe {
	ReadWaitSample               sample;
	UconfigReadbackProbe::Fault  fault;            // Filled by DownloadBufferMemory.
	UconfigReadbackProbe::Fault* outer = nullptr;  // KYTY_UCONFIG_FAULT_TRACE's own record, if any.
	int64_t                      start_ns  = 0;
	bool                         before_ok = false;
};

void BufferCache::BeginReadWait(ReadWaitProbe& probe, ReadWaitCaller& caller, const Buffer& buffer,
                                uint64_t vaddr, uint64_t size, uint64_t window_begin,
                                uint64_t window_end) {
	using Class  = ReadWaitSample::Class;
	auto& sample = probe.sample;
	caller.samples++;
	sample.address      = vaddr;
	sample.size         = size;
	sample.window_begin = window_begin;
	sample.window_end   = window_end;
	sample.rip          = caller.rip;
	sample.packet       = caller.packet;
	sample.source       = caller.source;
	sample.cp           = caller.cp;
	if (caller.samples == 1) {
		// The reader's own wait (KYTY_READBACK_GUEST_WAIT) goes to the first download of the read.
		sample.guest_tick    = caller.guest_tick;
		sample.guest_wait_ns = caller.guest_wait_ns;
	}
	// A fault names the first byte of the access, not its width: classify eight bytes (a qword
	// load), or the request when it is longer, up to the end of the window.
	sample.exact_end = std::min(vaddr + std::max<uint64_t>(size, 8), window_end);

	// The GPU-dirty ranges DownloadBufferMemory is about to collect for the window, and their
	// parts inside the classified bytes, as offsets into the buffer like its copies. Nothing is
	// cleared here: ForEachDownloadRange<false> only walks the tracker's pages.
	const auto                  base = buffer.CpuAddress();
	std::vector<vk::BufferCopy> window;
	std::vector<vk::BufferCopy> exact;
	m_memory_tracker.ForEachDownloadRange<false>(
	    window_begin, window_end - window_begin, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t begin, uint64_t end) {
			    window.emplace_back(begin - base, uint64_t {0}, end - begin);
			    const auto first = std::max(begin, vaddr);
			    const auto last  = std::min(end, sample.exact_end);
			    if (first < last) {
				    exact.emplace_back(first - base, uint64_t {0}, last - first);
				    sample.dirty_bytes += static_cast<uint32_t>(last - first);
				    sample.dirty = sample.dirty || first < vaddr + size;
			    }
		    });
	    });

	// Both ticks from the function the download asks: over the window (what ReadMemory waits
	// for) and over the read's own dirty bytes (what a read of those bytes alone would wait for).
	const auto& master = m_scheduler.GetMasterSemaphore();
	sample.known_tick  = master.KnownGpuTick();
	sample.evicted     = m_evicted_write_tick > sample.known_tick;
	sample.window_tick = window.empty() ? 0 : ReadbackWriteTick(buffer, base, window);
	sample.exact_tick  = exact.empty() ? 0 : ReadbackWriteTick(buffer, base, exact);
	// IsFree refreshes the known tick before it answers, as it does for the download.
	if (m_scheduler.IsFree(sample.window_tick)) {
		sample.read_class = Class::NoWait;
	} else if (exact.empty()) {
		sample.read_class = Class::Clean;
	} else if (sample.exact_tick < sample.window_tick) {
		sample.read_class = Class::Older;
	} else {
		sample.read_class = Class::Same;
	}
	sample.exact_done = master.IsFree(sample.exact_tick);

	BufferWriteOrigin origin;
	sample.cover = NewestCoveringWrite(vaddr, &origin);
	if (sample.cover.end != 0) {
		sample.cover_site   = origin.site;
		sample.cover_packet = origin.packet;
	}
	if (sample.read_class != Class::NoWait) {
		// The write in flight whose tick the window waits for, newest first.
		for (size_t i = 0; i < GPU_WRITE_RING; i++) {
			const auto  index = (m_next_gpu_write + GPU_WRITE_RING - 1 - i) % GPU_WRITE_RING;
			const auto& write = m_gpu_writes[index];
			if (write.tick <= sample.known_tick) {
				break; // It and every older write were complete.
			}
			if (write.tick != sample.window_tick) {
				continue;
			}
			const bool covers =
			    std::any_of(window.begin(), window.end(), [&](const vk::BufferCopy& copy) {
				    const auto begin = base + copy.srcOffset;
				    return write.begin < begin + copy.size && begin < write.end;
			    });
			if (covers) {
				sample.window_cover = {write.begin, write.end, write.tick, write.writer};
				sample.window_site =
				    m_write_origins.empty() ? "unknown" : m_write_origins[index].site;
				break;
			}
		}
	}

	sample.value_bytes = static_cast<uint8_t>(
	    std::min<uint64_t>(sizeof(sample.before), window_end - vaddr));
	probe.before_ok =
	    Libs::LibKernel::Memory::TryReadBacking(vaddr, &sample.before, sample.value_bytes);

	// DownloadBufferMemory reports the tick it waits for, its path and its wait through the fault
	// record of KYTY_UCONFIG_FAULT_TRACE. When that trace records this very fault, its record
	// stays in place and is read afterwards.
	probe.outer = UconfigReadbackProbe::current_fault;
	if (probe.outer == nullptr) {
		probe.fault.address                 = vaddr;
		UconfigReadbackProbe::current_fault = &probe.fault;
	}
	probe.start_ns = CommandScheduler::NowNs();
}

void BufferCache::EndReadWait(ReadWaitProbe& probe) {
	auto& sample    = probe.sample;
	sample.total_ns = CommandScheduler::NowNs() - probe.start_ns;
	const UconfigReadbackProbe::Fault* fault = &probe.fault;
	if (probe.outer == nullptr) {
		UconfigReadbackProbe::current_fault = nullptr;
	} else if (probe.outer->address >= sample.window_begin &&
	           probe.outer->address < sample.window_end) {
		fault = probe.outer;
	} else {
		fault = nullptr; // The other trace's fault lies in another part of the read.
	}
	if (fault == nullptr) {
		sample.wait_ns = sample.total_ns; // No record of this download: an upper bound.
	} else {
		sample.path = fault->path;
		if (fault->path == 'B' || fault->path == 'S') {
			sample.waited_tick = fault->wait_tick;
			sample.wait_ns     = fault->wait_ns;
			// In place, the download waits for the window's tick, unless that tick completed
			// between the dry run and the download.
			sample.mismatch = fault->path == 'B' && fault->wait_tick != sample.window_tick &&
			                  fault->wait_tick > fault->known_before_wait;
		}
	}
	uint64_t after = 0;
	if (probe.before_ok &&
	    Libs::LibKernel::Memory::TryReadBacking(sample.address, &after, sample.value_bytes)) {
		sample.after       = after;
		sample.value_known = true;
		sample.changed     = after != sample.before;
	}
	// The faulting instruction, for its form and width. Its thread is stopped inside it (or is
	// this thread), so its page is mapped; at most the rest of that page is read. An instruction
	// inside the window itself (an execute fault on GPU-written memory) is left alone.
	if (sample.rip != 0 && (sample.rip < sample.window_begin || sample.rip >= sample.window_end)) {
		const auto bytes =
		    std::min<uint64_t>(sample.code.size(), 0x1000 - (sample.rip & 0xfffu));
		std::memcpy(sample.code.data(), reinterpret_cast<const void*>(sample.rip), bytes);
		sample.code_bytes = static_cast<uint8_t>(bytes);
	}
	m_read_wait_last = sample;
	m_read_wait_classes[static_cast<size_t>(sample.read_class)]++;
	NoteReadWaitSample(sample, m_read_wait_top);
}

const char* BufferCache::ExactReadName(ExactRead result) noexcept {
	switch (result) {
		case ExactRead::ServedClean: return "served_clean";
		case ExactRead::ServedOlder: return "served_older";
		case ExactRead::Undecodable: return "undecodable";
		case ExactRead::NotTracked: return "untracked";
		case ExactRead::WouldNotWait: return "nowait";
		case ExactRead::Genuine: return "genuine";
		case ExactRead::ServeLimit: return "limit";
		case ExactRead::Guard: return "guard";
		case ExactRead::Count: break;
	}
	return "unknown";
}

// KYTY_GUEST_READ_EXACT, see bufferCache.h. The classification is BeginReadWait's dry run of the
// download ReadMemory would make: the same window, the same dirty ranges, the same tick function.
BufferCache::ExactRead BufferCache::ClassifyExact(uint64_t vaddr, uint64_t size,
                                                  ExactReadNote& seen, ExactWindow& window) {
	using namespace Common::AbSwitch;
	window = {};
	// The cache belongs to the GPU thread, and the access must stay inside one tracker page.
	if (!GuestGpu::IsGpuThread() || size == 0 || size > ExactReadMaxBytes ||
	    (vaddr & (TRACKER_PAGE_SIZE - 1)) + size > TRACKER_PAGE_SIZE) {
		return ExactRead::Guard;
	}
	// The read this one stands in for: in place from the mapping (DIRECT_READBACK), with a tick
	// per written range (RANGE_WRITE_TICKS; without it the tick is the buffer's and every read is
	// genuine), and never a staged copy recorded behind the writes.
	if (!Enabled(DIRECT_READBACK) || !Enabled(RANGE_WRITE_TICKS) ||
	    Enabled(READBACK_COPY_WHEN_FLUSHING)) {
		return ExactRead::Guard;
	}
	if (!IsRegionGpuModified(vaddr, size)) {
		return ExactRead::NotTracked;
	}
	// The cached buffer that owns the bytes: the one FindBuffer returns without creating one.
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return ExactRead::Guard;
	}
	auto& buffer = m_slot_buffers[*owner];
	if (buffer.is_deleted || !buffer.IsInBounds(vaddr, size) || buffer.Mapped().empty()) {
		return ExactRead::Guard;
	}
	const auto [start, end] = ReadbackWindow(buffer, vaddr, size);
	if (vaddr < start || vaddr + size > end) {
		return ExactRead::Guard;
	}
	if (ExactPublicationPending(start, end)) {
		return ExactRead::Guard;
	}

	// The GPU-dirty ranges the download would collect for the window, and their parts inside
	// the access, as offsets into the buffer like its copies. Nothing is cleared.
	const auto base = buffer.CpuAddress();
	m_exact_window.clear();
	m_exact_parts.clear();
	m_memory_tracker.ForEachDownloadRange<false>(
	    start, end - start, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t begin, uint64_t last) {
			    m_exact_window.emplace_back(begin - base, uint64_t {0}, last - begin);
			    const auto first = std::max(begin, vaddr);
			    const auto stop  = std::min(last, vaddr + size);
			    if (first < stop) {
				    m_exact_parts.emplace_back(first - base, uint64_t {0}, stop - first);
				    seen.dirty_bytes += static_cast<uint32_t>(stop - first);
			    }
		    });
	    });
	seen.known_tick  = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	seen.window_tick = m_exact_window.empty() ? 0 : ReadbackWriteTick(buffer, base, m_exact_window);
	// IsFree refreshes the known tick before it answers, as it does for the download.
	if (m_scheduler.IsFree(seen.window_tick)) {
		return ExactRead::WouldNotWait;
	}
	window = {&buffer, start, end};
	return ExactRead::Count;
}

// A publication that will still write this window's guest memory from another thread: an image
// write-back (the ordinary access waits for it before the instruction retries) or an
// asynchronous download. Both are queued by the GPU thread only, so none can appear while one
// of its commands runs.
bool BufferCache::ExactPublicationPending(uint64_t start, uint64_t end) {
	return m_texture_cache.WriteBackTick(start, end - start) != 0 ||
	       m_scheduler.NewestGuestPublicationTick(start, end - start) != 0;
}

// The serves of the window that starts at `start` for the tick it waits for now; null when it
// has given them all (KYTY_GUEST_READ_EXACT_LIMIT). The limit bounds what a densely accessed
// window costs: every served access is a fault and a command of the GPU thread, where one
// ordinary access pays the wait once and makes the window free until the GPU writes it again.
BufferCache::ExactServes* BufferCache::ExactServesOf(uint64_t start, ExactReadNote& seen) {
	if (m_exact_serves.size() >= 4096 && !m_exact_serves.contains(start)) {
		m_exact_serves.clear();
	}
	auto& serves = m_exact_serves[start];
	if (serves.tick != seen.window_tick) {
		serves = {seen.window_tick, 0, 0};
	}
	if (serves.count >= m_exact_serve_limit) {
		seen.serves = serves.count;
		return nullptr;
	}
	return &serves;
}

// The ordinary access submits the open command buffer before it waits. A served access waits
// for nothing, so the writes its window waits for would stay unsubmitted until something else
// flushes; submitted now, they complete on their own, and the next access after that publishes
// the window without a wait. Once per tick: afterwards the tick is no longer the open one.
void BufferCache::SubmitServedWindow(uint64_t window_tick) {
	if (m_exact_flush && window_tick >= m_scheduler.CurrentTick()) {
		m_scheduler.Flush();
		Common::DebugCounters::Add(Common::DebugCounters::Counter::GuestExactFlush);
	}
}

BufferCache::ExactRead BufferCache::ReadExact(uint64_t vaddr, void* data, uint64_t size,
                                              ExactReadNote* note) {
	ExactReadNote local;
	auto&         seen = note != nullptr ? *note : local;
	seen               = {};
	if (data == nullptr) {
		return ExactRead::Guard;
	}
	ExactWindow window;
	if (const auto early = ClassifyExact(vaddr, size, seen, window); early != ExactRead::Count) {
		return early;
	}
	auto&      buffer = *window.buffer;
	const auto base   = buffer.CpuAddress();
	seen.exact_tick = m_exact_parts.empty() ? 0 : ReadbackWriteTick(buffer, base, m_exact_parts);
	const bool clean = m_exact_parts.empty();
	// Dirty bytes whose newest write is the one the window waits for (or later: never, the
	// window holds them) need that very wait. A tick that is still being recorded is the
	// window's own, so the one waited for below is always submitted.
	if (!clean && (seen.exact_tick == 0 || seen.exact_tick >= seen.window_tick ||
	               seen.exact_tick >= m_scheduler.CurrentTick())) {
		return ExactRead::Genuine;
	}
	// A window serves a bounded number of accesses per awaited tick; then the ordinary read
	// publishes it.
	auto* serves = ExactServesOf(window.start, seen);
	if (serves == nullptr) {
		return ExactRead::ServeLimit;
	}

	if (!clean && !m_scheduler.IsFree(seen.exact_tick)) {
		// Only the read's own bytes are waited for: the write the window waits for runs on.
		KYTY_PROFILER_BLOCK("Readback: exact read wait");
		const int64_t start_ns = CommandScheduler::NowNs();
		buffer.MarkWaitedForReadback();
		m_scheduler.Wait(seen.exact_tick);
		m_scheduler.WaitPriorityOperations(seen.exact_tick);
		seen.wait_ns = CommandScheduler::NowNs() - start_ns;
		if (ExactPublicationPending(window.start, window.end)) {
			return ExactRead::Guard;
		}
	}
	// Guest memory for every byte, then the GPU's bytes over the dirty parts. The backing is
	// the guest's memory itself, read without its page protection.
	if (!Libs::LibKernel::Memory::TryReadBacking(vaddr, data, size)) {
		return ExactRead::Guard;
	}
	if (!clean) {
		const auto* mapped = buffer.Mapped().data();
		auto*       out    = static_cast<uint8_t*>(data);
		for (const auto& part: m_exact_parts) {
			const auto into = base + part.srcOffset - vaddr;
			ReadWriteCombined(mapped + part.srcOffset, part.size,
			                  [&](const uint8_t* bytes, uint64_t offset, uint64_t count) {
				                  std::memcpy(out + into + offset, bytes, count);
			                  });
		}
	}
	seen.serves     = ++serves->count;
	serves->last_ns = CommandScheduler::NowNs();
	SubmitServedWindow(seen.window_tick);
	return clean ? ExactRead::ServedClean : ExactRead::ServedOlder;
}

// The exact store, see bufferCache.h. What makes it right:
//  - No byte of the store is GPU-dirty (else: Genuine, the unchanged path). The store and the
//    GPU's writes of the window therefore touch disjoint bytes, and the two orders "publish the
//    GPU's ranges, then store" (the unchanged path) and "store, then publish the GPU's ranges"
//    (this path) leave the same guest memory: DownloadBufferMemory publishes exactly the ranges
//    of m_gpu_modified_ranges, and the store adds none and removes none.
//  - The cached buffer receives the same bytes behind everything recorded so far, where the
//    unchanged path uploads the page before the next use of the buffer: every draw recorded
//    after this command sees the stored bytes in both, and none recorded before it does.
//  - The page stays GPU-modified and protected: every later access to it faults as before, a
//    read of GPU-written bytes waits for their tick as before, and a later store over
//    GPU-written bytes is refused here and ordered by the unchanged path.
BufferCache::ExactRead BufferCache::WriteExact(uint64_t vaddr, const void* data, uint64_t size,
                                               ExactReadNote* note) {
	ExactReadNote local;
	auto&         seen = note != nullptr ? *note : local;
	seen               = {};
	if (data == nullptr) {
		return ExactRead::Guard;
	}
	ExactWindow window;
	if (const auto early = ClassifyExact(vaddr, size, seen, window); early != ExactRead::Count) {
		return early;
	}
	auto& buffer = *window.buffer;
	if (!m_exact_parts.empty()) {
		// A GPU-written byte under the store: the GPU's write and the store are ordered.
		seen.exact_tick = ReadbackWriteTick(buffer, buffer.CpuAddress(), m_exact_parts);
		return ExactRead::Genuine;
	}
	auto* serves = ExactServesOf(window.start, seen);
	if (serves == nullptr) {
		return ExactRead::ServeLimit;
	}
	// Guest memory through its backing (the page stays protected), then the cached buffer.
	if (!Libs::LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		return ExactRead::Guard;
	}
	if (!m_trace_events.empty()) [[unlikely]] {
		NoteTraceEvent("exact-store", vaddr, vaddr + size);
	}
	WriteDataBuffer(buffer, vaddr, data, size);
	ForgetColorMetadataChecks(vaddr, size);
	seen.serves     = ++serves->count;
	serves->last_ns = CommandScheduler::NowNs();
	SubmitServedWindow(seen.window_tick);
	return ExactRead::ServedClean;
}

// A download publishes [vaddr, vaddr + size): the served windows inside it start anew, and the
// readback command that runs it learns that it paid for (or ended for free) a served window.
void BufferCache::ForgetExactServes(uint64_t vaddr, uint64_t size) {
	auto       first = m_exact_serves.lower_bound(vaddr);
	const auto now   = CommandScheduler::NowNs();
	while (first != m_exact_serves.end() && first->first - vaddr < size) {
		const auto& serves = first->second;
		if (serves.count != 0) {
			m_readback_trap = true;
			m_readback_trap_serves += serves.count;
			m_readback_trap_limit = m_readback_trap_limit || serves.count >= m_exact_serve_limit;
			m_readback_trap_gap_ns = std::max(m_readback_trap_gap_ns, now - serves.last_ns);
		}
		first = m_exact_serves.erase(first);
	}
}

void BufferCache::NoteExactRead(ExactRead result, const ExactReader& reader,
                                const ExactReadNote& note) {
	using Counter = Common::DebugCounters::Counter;
	if (reader.store) {
		m_exact_store_results[static_cast<size_t>(result)].fetch_add(1, std::memory_order_relaxed);
		switch (result) {
			case ExactRead::ServedClean:
			case ExactRead::ServedOlder: Common::DebugCounters::Add(Counter::GuestExactStoreServed); break;
			case ExactRead::Undecodable: Common::DebugCounters::Add(Counter::GuestExactStoreUndecodable); break;
			case ExactRead::NotTracked:
			case ExactRead::WouldNotWait: Common::DebugCounters::Add(Counter::GuestExactStoreNoWait); break;
			case ExactRead::Genuine: Common::DebugCounters::Add(Counter::GuestExactStoreGenuine); break;
			case ExactRead::ServeLimit: Common::DebugCounters::Add(Counter::GuestExactStoreLimit); break;
			case ExactRead::Guard: Common::DebugCounters::Add(Counter::GuestExactStoreGuard); break;
			case ExactRead::Count: break;
		}
	} else {
	m_exact_results[static_cast<size_t>(result)].fetch_add(1, std::memory_order_relaxed);
	switch (result) {
		case ExactRead::ServedClean: Common::DebugCounters::Add(Counter::GuestExactServedClean); break;
		case ExactRead::ServedOlder:
			Common::DebugCounters::Add(Counter::GuestExactServedOlder);
			Common::DebugCounters::Add(Counter::GuestExactOlderWaitNs,
			                           static_cast<uint64_t>(note.wait_ns));
			break;
		case ExactRead::Undecodable: Common::DebugCounters::Add(Counter::GuestExactUndecodable); break;
		case ExactRead::NotTracked:
		case ExactRead::WouldNotWait: Common::DebugCounters::Add(Counter::GuestExactNoWait); break;
		case ExactRead::Genuine: Common::DebugCounters::Add(Counter::GuestExactGenuine); break;
		case ExactRead::ServeLimit: Common::DebugCounters::Add(Counter::GuestExactServeLimit); break;
		case ExactRead::Guard: Common::DebugCounters::Add(Counter::GuestExactGuard); break;
		case ExactRead::Count: break;
	}
	}
	if (m_read_wait_top == 0) [[likely]] {
		return;
	}
	// KYTY_READ_WAIT_STATS: by reader and by instruction. A faulting guest thread counts its
	// undecodable read here, inside its exception handler and on its own stack: it opens an
	// interval when none is open and never prints one. The GPU thread's next read prints.
	auto&            table = GetReadWaitTable();
	const auto       now   = CommandScheduler::NowNs();
	std::scoped_lock lock(table.mutex);
	if (GuestGpu::IsGpuThread()) {
		RollReadWaitInterval(table, now, m_read_wait_top);
	} else {
		OpenReadWaitInterval(table, now);
	}
	if (reader.store) {
		table.exact_store_total.Add(result, note.wait_ns);
	} else {
		table.exact_total.Add(result, note.wait_ns);
		const uint64_t key = (reader.cp ? uint64_t {1} << 40u : 0) |
		                     static_cast<uint64_t>(reader.source) << 32u | reader.packet;
		table.exact_readers[key].Add(result, note.wait_ns);
	}
	if (reader.rip != 0) {
		auto& entry = (reader.store ? table.exact_store_instructions
		                            : table.exact_instructions)[{reader.rip, reader.cp}];
		if (entry.counts.Attempts() == 0) {
			// The reader is stopped inside the instruction (or is this thread), so its page is
			// mapped; at most the rest of that page is read.
			const auto bytes =
			    std::min<uint64_t>(entry.code.size(), 0x1000 - (reader.rip & 0xfffu));
			std::memcpy(entry.code.data(), reinterpret_cast<const void*>(reader.rip), bytes);
			entry.code_bytes = static_cast<uint8_t>(bytes);
		}
		entry.counts.Add(result, note.wait_ns);
	}
}

void BufferCache::VerifyExactRead(uint64_t vaddr, const void* exact, uint64_t size,
                                  ExactRead result, const ExactReadNote& note,
                                  const ExactReader& reader) {
	if (!ExactServed(result) || size == 0 || size > ExactReadMaxBytes) {
		return;
	}
	std::array<uint8_t, ExactReadMaxBytes> served {};
	std::array<uint8_t, ExactReadMaxBytes> published {};
	std::memcpy(served.data(), exact, size);
	if (m_exact_verify_fault) [[unlikely]] {
		served[0] ^= 1u; // Tests: the comparison below must notice.
	}
	// The ordinary read of these bytes, in this command: it waits for the window's tick,
	// publishes the window's GPU-written bytes to guest memory and unprotects it.
	ReadMemory(vaddr, size, false, reader.rip);
	const bool read = Libs::LibKernel::Memory::TryReadBacking(vaddr, published.data(), size);
	if (read && std::memcmp(served.data(), published.data(), size) == 0) {
		const auto compared = ++m_exact_verified;
		m_exact_verified_older += result == ExactRead::ServedOlder ? 1 : 0;
		if (compared == 1) {
			std::printf("guest-read-exact: verify mode, first comparison matched (addr=0x%" PRIx64
			            " size=%" PRIu64 " class=%s)\n",
			            vaddr, size, ExactReadName(result));
			std::fflush(stdout);
		} else if (compared >= 1024 && (compared & (compared - 1)) == 0) {
			// A run that is stopped from outside never reaches the destructor's line.
			std::printf("guest-read-exact: verify compared %" PRIu64 " reads so far (clean %" PRIu64
			            ", older %" PRIu64 "), no difference\n",
			            compared, compared - m_exact_verified_older, m_exact_verified_older);
			std::fflush(stdout);
		}
		return;
	}
	char exact_text[2 * ExactReadMaxBytes + 1]     = "";
	char published_text[2 * ExactReadMaxBytes + 1] = "";
	for (uint64_t i = 0; i < size; i++) {
		std::snprintf(exact_text + 2 * i, 3, "%02x", static_cast<unsigned>(served[i]));
		std::snprintf(published_text + 2 * i, 3, "%02x", static_cast<unsigned>(published[i]));
	}
	std::printf("guest-read-exact: verify difference addr=0x%" PRIx64 " size=%" PRIu64
	            " class=%s exact=%s ordinary=%s ordinary_read=%d dirty_bytes=%u te=%" PRIu64
	            " tw=%" PRIu64 " known=%" PRIu64 " serves=%u wait_ms=%.3f thread=%s src=%u"
	            " pm4=0x%x rip=0x%" PRIx64 " (bytes in memory order; compared after the ordinary"
	            " read of the same command)\n",
	            vaddr, size, ExactReadName(result), exact_text, published_text, read ? 1 : 0,
	            static_cast<unsigned>(note.dirty_bytes), note.exact_tick, note.window_tick,
	            note.known_tick, static_cast<unsigned>(note.serves),
	            static_cast<double>(note.wait_ns) / 1e6, reader.cp ? "cp" : "guest",
	            static_cast<unsigned>(reader.source), static_cast<unsigned>(reader.packet),
	            reader.rip);
	std::fflush(stdout);
	EXIT("guest-read-exact: the exact read and the ordinary read differ\n");
}

void BufferCache::VerifyExactStore(uint64_t vaddr, const void* data, uint64_t size,
                                   const ExactReadNote& note, const ExactReader& reader) {
	if (size == 0 || size > ExactReadMaxBytes) {
		return;
	}
	std::array<uint8_t, ExactReadMaxBytes> stored {};
	std::array<uint8_t, ExactReadMaxBytes> after {};
	std::memcpy(stored.data(), data, size);
	if (m_exact_verify_fault) [[unlikely]] {
		stored[0] ^= 1u; // Tests: the comparison below must notice.
	}
	// (1) The window's GPU-dirty ranges, collected again: the store must not have changed them.
	const auto    before = m_exact_window;
	ExactReadNote again;
	ExactWindow   window;
	const auto    state = ClassifyExact(vaddr, size, again, window);
	const bool    ranges_kept =
	    (state == ExactRead::Count || state == ExactRead::WouldNotWait) && again.dirty_bytes == 0 &&
	    before.size() == m_exact_window.size() &&
	    std::equal(before.begin(), before.end(), m_exact_window.begin(),
	               [](const vk::BufferCopy& a, const vk::BufferCopy& b) {
		               return a.srcOffset == b.srcOffset && a.size == b.size;
	               });
	const auto ranges = before.size();
	// (2) The unchanged path's download of this write fault: waits for the tick, publishes the
	// GPU's ranges, and leaves the page CPU-written.
	ReadMemory(vaddr, size, true, reader.rip);
	// (3) The stored bytes are still there.
	const bool read = Libs::LibKernel::Memory::TryReadBacking(vaddr, after.data(), size);
	if (ranges_kept && read && std::memcmp(stored.data(), after.data(), size) == 0) {
		const auto compared = ++m_exact_store_verified;
		if (compared == 1 || (compared >= 256 && (compared & (compared - 1)) == 0)) {
			// The native count trails by the store of this command, which runs after it.
			std::printf("guest-read-exact: verify compared %" PRIu64 " stores with the ordinary"
			            " publication so far, no difference; %" PRIu64 " of them also with their"
			            " native execution (last addr=0x%" PRIx64 " size=%" PRIu64
			            " window ranges=%zu tw=%" PRIu64 ")\n",
			            compared, Libs::LibKernel::Memory::GpuExactNativeStoresCompared(), vaddr, size,
			            ranges, note.window_tick);
			std::fflush(stdout);
		}
		return;
	}
	char stored_text[2 * ExactReadMaxBytes + 1] = "";
	char after_text[2 * ExactReadMaxBytes + 1]  = "";
	for (uint64_t i = 0; i < size; i++) {
		std::snprintf(stored_text + 2 * i, 3, "%02x", static_cast<unsigned>(stored[i]));
		std::snprintf(after_text + 2 * i, 3, "%02x", static_cast<unsigned>(after[i]));
	}
	std::printf("guest-read-exact: verify store difference addr=0x%" PRIx64 " size=%" PRIu64
	            " stored=%s after_publication=%s read=%d ranges_kept=%d state=%s ranges=%zu->%zu"
	            " tw=%" PRIu64 " known=%" PRIu64 " serves=%u rip=0x%" PRIx64
	            " (bytes in memory order; compared after the ordinary publication of the window"
	            " in the same command)\n",
	            vaddr, size, stored_text, after_text, read ? 1 : 0, ranges_kept ? 1 : 0,
	            ExactReadName(state), ranges, m_exact_window.size(), note.window_tick,
	            note.known_tick, static_cast<unsigned>(note.serves), reader.rip);
	std::fflush(stdout);
	EXIT("guest-read-exact: the exact store and the ordinary publication differ\n");
}

// perf.csv rb_*: the wait of one readback command, by caller, and what it meant for a window
// that had served exact accesses. A command counts as having waited from 20 us on (a download
// whose tick is complete still takes a few microseconds between the two clock readings).
void BufferCache::CountReadbackWait(int64_t waited_ns, bool is_write, bool own_read) {
	using Counter = Common::DebugCounters::Counter;
	constexpr int64_t waited_from_ns = 20'000;
	const bool        waited         = waited_ns >= waited_from_ns;
	if (waited_ns != 0) {
		Common::DebugCounters::Add(is_write   ? Counter::ReadbackWaitInvalidateNs
		                           : own_read ? Counter::ReadbackWaitOwnNs
		                                      : Counter::ReadbackWaitGuestNs,
		                           static_cast<uint64_t>(waited_ns));
	}
	if (waited) {
		Common::DebugCounters::Add(is_write   ? Counter::ReadbackWaitsInvalidate
		                           : own_read ? Counter::ReadbackWaitsOwn
		                                      : Counter::ReadbackWaitsGuest);
	}
	if (!m_readback_trap) {
		return;
	}
	Common::DebugCounters::Add(Counter::ReadbackServedWindows);
	if (waited) {
		Common::DebugCounters::Add(Counter::ReadbackWaitsServed);
		Common::DebugCounters::Add(Counter::ReadbackWaitServedNs, static_cast<uint64_t>(waited_ns));
		if (m_readback_trap_limit) {
			Common::DebugCounters::Add(Counter::ReadbackWaitsLimit);
			Common::DebugCounters::Add(Counter::ReadbackWaitLimitNs,
			                           static_cast<uint64_t>(waited_ns));
		}
	}
	if (m_read_wait_top != 0) [[unlikely]] {
		NoteExactWindowEnd(m_read_wait_top, is_write ? 2 : own_read ? 1 : 0, waited, waited_ns,
		                   m_readback_trap_serves, m_readback_trap_limit, m_readback_trap_gap_ns);
	}
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write, uint64_t fault_rip) {
	// KYTY_FRAME_TRACE: who reads GPU-written guest memory, and for how long.
	struct TracedReadback {
		uint64_t address;
		TracedReadback(uint64_t a, uint64_t b): address(a) {
			Common::FrameTrace::Note(Common::FrameTrace::Event::ReadbackBegin, a, b);
		}
		~TracedReadback() {
			Common::FrameTrace::Note(Common::FrameTrace::Event::ReadbackEnd, address);
		}
		TracedReadback(const TracedReadback&)            = delete;
		TracedReadback& operator=(const TracedReadback&) = delete;
	} traced(vaddr, size | (GuestGpu::IsGpuThread() ? uint64_t {1} << 63 : 0) |
	                    (is_write ? uint64_t {1} << 62 : 0));
	// Who asked (FrameTrace::SourceScope) and, on the CP, inside which PM4 packet.
	Common::FrameTrace::NoteSource(vaddr, size);
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	auto& gpu = m_scheduler.Context().GetGpu();
	// KYTY_READ_WAIT_STATS with KYTY_READBACK_GUEST_WAIT: the tick this reader waits for on its
	// own thread just below, and for how long. Without the stats both stay 0 and the wait is the
	// statement it always was.
	uint64_t guest_tick    = 0;
	int64_t  guest_wait_ns = 0;
	if (!GuestGpu::IsGpuThread() && ReadbackGuestWait()) {
		uint64_t tick = 0;
		gpu.SendCommandSync([&] { tick = PendingReadbackTick(vaddr, size, is_write); });
		if (tick != 0) {
			KYTY_PROFILER_BLOCK("Readback: guest-thread wait");
			const bool    timed    = m_read_wait_top != 0 && !is_write;
			const int64_t start_ns = timed ? CommandScheduler::NowNs() : 0;
			m_scheduler.GetMasterSemaphore().Wait(tick);
			if (timed) [[unlikely]] {
				guest_tick    = tick;
				guest_wait_ns = CommandScheduler::NowNs() - start_ns;
			}
		}
	}
	// KYTY_READ_WAIT_STATS: the reader, taken here on its own thread. Off (and for a write
	// fault) the pointer stays null, and the command below runs the statements it always ran.
	ReadWaitCaller  stats_caller;
	ReadWaitCaller* stats = nullptr;
	if (m_read_wait_top != 0 && !is_write) [[unlikely]] {
		stats_caller.rip           = fault_rip;
		stats_caller.packet        = Common::FrameTrace::t_packet;
		stats_caller.source        = Common::FrameTrace::t_source;
		stats_caller.cp            = GuestGpu::IsGpuThread();
		stats_caller.guest_tick    = guest_tick;
		stats_caller.guest_wait_ns = guest_wait_ns;
		stats                      = &stats_caller;
	}
	// perf.csv rb_wait_*: who the command's waits belong to. Taken here, on the caller's thread.
	const bool own_read = GuestGpu::IsGpuThread();
	gpu.SendCommandSync([this, vaddr, size, is_write, stats, own_read] {
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		// The waits of this command's downloads (DownloadBufferMemory adds them up while the
		// debug counters are on), given to the caller's class when the command ends; and
		// whether a window it published had served exact accesses (ForgetExactServes).
		const int64_t waited_before = m_readback_wait_ns;
		m_readback_trap = m_readback_trap_limit = false;
		m_readback_trap_serves                  = 0;
		m_readback_trap_gap_ns                  = 0;
		if (WalkReadbacks() && vaddr != 0) {
			// KYTY_BUFFER_REGROW bit 0: download from the buffers that exist; no hull is created,
			// so each part waits for its own last writer and not for a join recorded just now.
			// What differs from the hull: a later binding or BDA fault across the parts creates
			// the buffer then, as on any unregistered range. Each part is its own download, which
			// is why WalkReadbacks is false while KYTY_STAGE_LARGE_INVALIDATION_READBACKS is on:
			// that switch decides its 1 MiB threshold, its submit and its wait once per request.
			// Address 0 stays with FindBuffer's null buffer.
			if (!GuestRange {vaddr, size}.Valid()) {
				EXIT("BufferCache: invalid buffer discovery request\n");
			}
			ForEachReadbackPart(vaddr, size, [&](Buffer& part, uint64_t first, uint64_t bytes) {
				if (!IsRegionGpuModified(first, bytes)) {
					return;
				}
				const auto [start, end] = ReadbackWindow(part, first, bytes);
				std::optional<ReadWaitProbe> probe; // KYTY_READ_WAIT_STATS; stays empty when off.
				if (stats != nullptr) [[unlikely]] {
					BeginReadWait(probe.emplace(), *stats, part, first, bytes, start, end);
				}
				if (DownloadBufferMemory<false>(part, start, end - start, is_write)) {
					m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
				}
				if (probe) [[unlikely]] {
					EndReadWait(*probe);
				}
			});
		} else {
			const bool nested = std::exchange(m_readback_create, true);
			auto&      buffer = m_slot_buffers[FindBuffer(vaddr, size)];
			m_readback_create = nested;
			if (IsRegionGpuModified(vaddr, size)) {
				const auto [start, end] = ReadbackWindow(buffer, vaddr, size);
				std::optional<ReadWaitProbe> probe; // KYTY_READ_WAIT_STATS; stays empty when off.
				if (stats != nullptr) [[unlikely]] {
					BeginReadWait(probe.emplace(), *stats, buffer, vaddr, size, start, end);
				}
				if (DownloadBufferMemory<false>(buffer, start, end - start, is_write)) {
					m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
				}
				if (probe) [[unlikely]] {
					EndReadWait(*probe);
				}
			}
		}
		if (stats != nullptr && stats->samples == 0) [[unlikely]] {
			// KYTY_READ_WAIT_STATS: nothing was GPU-modified any more when the command ran.
			m_read_wait_misses++;
			NoteReadWaitMiss(m_read_wait_top, stats->guest_tick != 0, stats->guest_wait_ns);
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			QueueBdaSync(vaddr, size);
		}
		if (m_readback_wait_ns != waited_before || m_readback_trap) {
			CountReadbackWait(m_readback_wait_ns - waited_before, is_write, own_read);
		}
	});
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

BufferCache::RegrowConfig BufferCache::ParseRegrowConfig(const char* bits, const char* leap_kib,
                                                         const char* min_mib,
                                                         const char* log) noexcept {
	RegrowConfig config;
	config.bits = static_cast<uint32_t>(EnvironmentNumber(bits, 0) & 3u);
	if ((config.bits & 2u) != 0) {
		// Only with the bit: an exported tunable alone leaves both at 0.
		const auto kib = std::min<uint64_t>(EnvironmentNumber(leap_kib, RegrowLeapMin / 1024),
		                                    RegrowLeapMax / 1024);
		config.leap = Common::AlignUp(std::clamp<uint64_t>(kib * 1024, RegrowLeapMin, RegrowLeapMax),
		                              CACHING_PAGESIZE);
		config.minimum = std::clamp<uint64_t>(EnvironmentNumber(min_mib, RegrowMinDefaultMiB),
		                                      RegrowMinFloorMiB, RegrowMaxMiB) *
		                 MiB;
	}
	const auto log_mib = std::min<uint64_t>(EnvironmentNumber(log, 0), RegrowMaxMiB);
	if (config.bits != 0 || log_mib != 0) {
		// Without a size of its own the line starts at 64 MiB, and no higher than the size at
		// which bit 1's leaps start (`minimum` is 0 without that bit): a leap must not be taken
		// by a buffer too small for the log that is there to show it.
		const auto fallback =
		    config.minimum != 0 ? std::min(RegrowLogDefault, config.minimum) : RegrowLogDefault;
		config.log_bytes = log_mib >= 2 ? log_mib * MiB : fallback;
	}
	return config;
}

uint64_t BufferCache::ParseUploadChunk(const char* text) noexcept {
	const auto mib = EnvironmentNumber(text, 0);
	return mib == 0 ? 0 : std::clamp<uint64_t>(mib, 16, 256) * MiB;
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	// What the leap added, for the KYTY_BUFFER_REGROW_LOG line.
	uint64_t leap_below  = 0;
	uint64_t leap_above  = 0;
	bool     regrow_leap = false;
	static_assert(RegrowLeapMin == StreamLeapSize);
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		// KYTY_BUFFER_REGROW bit 1 (value 2): a buffer of at least m_regrow_min bytes that the
		// request grows takes the leap now instead of once the join score passes the threshold,
		// so the next requests just past the same edge find room instead of re-creating (and
		// copying) the whole buffer each time. Off is the bit, not the leap: the tunables alone
		// change nothing. The padded pages become registered: an unmap of them drains, a block
		// mapped inside them is uploaded by the next BDA sync, and a request across the padded
		// edge re-creates the buffer again, with another leap.
		// The limit (the expression of the buffer-regrow REVIEW, D2): the leap needs a direction,
		// which is where the old buffer reaches past the request. A request that holds the whole
		// buffer (it starts at or below the base and ends at or past the end) sets neither flag
		// and grows a large buffer by the exact union, as without the bit. Whether UFC 6 makes
		// such requests is not known; the create line shows one as leap=none joined=1 with
		// largest at or above the minimum.
		const bool large = (m_regrow_bits & 2u) != 0 && buffer.Size() >= m_regrow_min &&
		                   (expands_left || expands_right);
		if (!has_stream_leap &&
		    ((stream_score += buffer.StreamScore()) > StreamLeapThreshold || large)) {
			has_stream_leap     = true;
			regrow_leap         = large;
			const uint64_t leap = large ? m_regrow_leap : StreamLeapSize;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice
			// versa.
			if (expands_left) {
				leap_above = std::min(leap, (vaddr < LOWER_ADDRESS_SIZE
				                                 ? LOWER_ADDRESS_SIZE
				                                 : LibKernel::Memory::kExtendedMemoryBase +
				                                       LibKernel::Memory::kExtendedMemorySize) -
				                                end);
				end += leap_above;
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					leap_below = std::min(leap, begin - minimum);
					begin -= leap_below;
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap, leap_below, leap_above, regrow_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	namespace FT = Common::FrameTrace;
	auto&          new_buffer   = m_slot_buffers[new_id];
	auto&          overlap      = m_slot_buffers[overlap_id];
	const uint64_t overlap_base = overlap.CpuAddress();
	FT::Note(FT::DetailBufferWork, FT::Event::BufferWorkBegin, overlap_base,
	         FT::WithKind(overlap.Size(), FT::BufferWorkJoin));
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	if (!m_deferred.empty() || !m_defer_candidates.empty()) [[unlikely]] {
		DeferredJoin(overlap); // KYTY_UNMAP_DEFER: the records' bytes move.
	}
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	new_buffer.MarkGpuWrite(m_scheduler.CurrentTick());
	NoteRecordedUse(new_buffer);
	static constexpr BufferWriteOrigin origin {.site = "buffer-merge"};
	RecordGpuWrite(overlap.CpuAddress(), overlap.Size(), new_buffer, &origin);
	m_merge_count++;
	DeleteBuffer(overlap_id);
	FT::Note(FT::DetailBufferWork, FT::Event::BufferWorkEnd, overlap_base,
	         FT::WithKind(0, FT::BufferWorkJoin));
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	namespace FT = Common::FrameTrace;
	// The request as it came, for the KYTY_BUFFER_REGROW_LOG line.
	const auto request_vaddr = vaddr;
	const auto request_size  = size;
	const auto end     = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr              = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	FT::Note(FT::DetailBufferWork, FT::Event::BufferWorkBegin, vaddr,
	         FT::WithKind(size, FT::BufferWorkCreate));
	const auto overlap = ResolveOverlaps(vaddr, size);
	// Register writes one page-table entry per caching page from the buffer's base: an unaligned
	// base or end would shift every BDA access to the buffer, and nothing else would notice. The
	// request, the cached buffers, both leaps and their address-space clamps are all multiples of
	// the caching page, so this holds unless a leap is given another size.
	if (((overlap.begin | overlap.end) & (CACHING_PAGESIZE - 1)) != 0) [[unlikely]] {
		EXIT("BufferCache: unaligned buffer extents 0x%016" PRIx64 "-0x%016" PRIx64 "\n",
		     overlap.begin, overlap.end);
	}

	const auto  id = m_slot_buffers.insert(m_graphics, m_scheduler, m_guest_usage, overlap.begin,
	                                       AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                       overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	// KYTY_BUFFER_REGROW_LOG: the hull of the buffers this create replaces, and the largest one.
	const bool log_create =
	    m_regrow_log_bytes != 0 && overlap.end - overlap.begin >= m_regrow_log_bytes;
	uint64_t old_begin   = 0;
	uint64_t old_end     = 0;
	uint64_t old_largest = 0;
	uint64_t joined = 0;
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		if (log_create) [[unlikely]] {
			const auto& old = m_slot_buffers[old_id];
			old_begin       = joined == 0 ? old.CpuAddress() : std::min(old_begin, old.CpuAddress());
			old_end         = std::max(old_end, old.CpuAddress() + old.Size());
			old_largest     = std::max(old_largest, old.Size());
		}
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
		joined++;
	}
	if (log_create) [[unlikely]] {
		// One line per large create, with or without the frame trace: the buffer's provenance from
		// process start. cause: readback (ReadMemory or PendingReadbackTick looked the range up),
		// fault (created inside a deferred operation: the BDA fault list), else bind (bindings,
		// copies, fills, index and dispatch discovery). leap: none, stream (join score) or regrow
		// (KYTY_BUFFER_REGROW bit 1), with the padding it added below and above. source and packet
		// are FrameTrace's ReadbackSourceKind and PM4 opcode, 0 unless a trace window is open.
		const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		                         std::chrono::system_clock::now().time_since_epoch())
		                         .count();
		std::printf("buffer-regrow: create unix_ms=%lld tick=%" PRIu64 " base=0x%" PRIx64
		            " size=0x%" PRIx64 " mib=%" PRIu64 " request=0x%" PRIx64 "+0x%" PRIx64
		            " old=0x%" PRIx64 "-0x%" PRIx64 " joined=%" PRIu64 " largest=0x%" PRIx64
		            " cause=%s leap=%s below=0x%" PRIx64 " above=0x%" PRIx64
		            " source=%u packet=0x%x\n",
		            static_cast<long long>(unix_ms), m_scheduler.CurrentTick(), overlap.begin,
		            overlap.end - overlap.begin, (overlap.end - overlap.begin) / MiB, request_vaddr,
		            request_size, old_begin, old_end, joined, old_largest,
		            m_readback_create                        ? "readback"
		            : CommandScheduler::InDeferredOperation() ? "fault"
		                                                      : "bind",
		            !overlap.has_stream_leap ? "none" : overlap.regrow_leap ? "regrow" : "stream",
		            overlap.leap_below, overlap.leap_above, static_cast<unsigned>(FT::t_source),
		            static_cast<unsigned>(FT::t_packet & 0xfffu));
		std::fflush(stdout);
	}
	Register(id);
	// End b: buffer bytes (bits 0-39) | overlaps joined (bits 40-55).
	FT::Note(FT::DetailBufferWork, FT::Event::BufferWorkEnd, overlap.begin,
	         FT::WithKind(std::min<uint64_t>(overlap.end - overlap.begin, (uint64_t {1} << 40) - 1) |
	                          std::min<uint64_t>(joined, 0xffff) << 40,
	                      FT::BufferWorkCreate));
	return id;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size);
	    });
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

// The body UploadCopies had before KYTY_UPLOAD_CHUNK_MIB, unchanged: UploadCopies calls it once
// for the whole upload, or once per batch of a chunked one. Fetches the current command buffer
// after the staging reservation, which may submit the open one to wait for ring space.
bool BufferCache::UploadBatch(std::span<const BufferUpload> uploads,
                              std::span<vk::BufferCopy> copies, uint64_t total_size) {
	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    const bool trace  = !m_trace_events.empty();
		    auto*      verify = m_fa_verify.get(); // KYTY_FAULT_AHEAD_VERIFY, else null.
		    size_t     first  = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				    // KYTY_COUNT_TRACE reads the guest bytes back from host memory: the staging
				    // memory is write-combined.
				    static std::vector<uint8_t> scratch;
				    if (trace || verify != nullptr) [[unlikely]] {
					    scratch.resize(copy.size);
				    }
				    if (!LibKernel::Memory::CopySparseMemory(
				            address,
				            trace || verify != nullptr ? scratch.data() : mapped + copy.srcOffset,
				            copy.size)) {
					    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				    }
				    if (verify != nullptr) [[unlikely]] {
					    if (!trace) {
						    std::memcpy(mapped + copy.srcOffset, scratch.data(), copy.size);
					    }
					    verify->Uploaded(address, scratch.data(), copy.size);
				    }
				    if (trace) [[unlikely]] {
					    std::memcpy(mapped + copy.srcOffset, scratch.data(), copy.size);
					    const auto [nonzero_begin, nonzero_end] = NonzeroBounds(scratch.data(), copy.size);
					    NoteTraceEvent("upload", address, address + copy.size,
					                   nonzero_end != 0 ? address + nonzero_begin : 0,
					                   nonzero_end != 0 ? address + nonzero_end : 0);
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                 vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       1, &before, 0, nullptr, 0, nullptr);
	size_t first = 0;
	for (const auto& upload: uploads) {
		native.copyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		NoteRecordedUse(*upload.buffer);
		first = upload.end;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
	return source.first != &m_staging_buffer;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size,
                               bool bda_sync) {
	if (copies.empty()) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
	// KYTY_FRAME_TRACE: uploads of at least KYTY_FRAME_TRACE_UPLOAD_MIN_KIB (the guest copy and
	// a temporary upload buffer's allocation are CP time with no other event).
	namespace FT = Common::FrameTrace;
	const bool traced = FT::Open(FT::DetailBufferWork) && total_size >= FT::g_upload_min_bytes;
	if (traced) [[unlikely]] {
		FT::Emit(FT::Event::BufferWorkBegin,
		         uploads.front().buffer->CpuAddress() + copies.front().dstOffset,
		         FT::WithKind(total_size, FT::BufferWorkUpload));
	}

	// KYTY_UPLOAD_CHUNK_MIB (2026-12-23, opt-in): a total above the staging ring cannot be mapped
	// there, so UploadBatch makes a temporary upload buffer of the whole size, copies the guest
	// bytes into its fresh memory and frees it later on this thread (run 151544: 660-958 MiB after
	// each remap, 99-642 ms of copy and 45-77 ms of free). Chunked, the same bytes go through the
	// ring in batches. Only for SynchronizeBda: SynchronizeBuffer can run inside an image refresh
	// and, for a written binding, under the tracker's region locks, where the extra submits and
	// ring waits were not examined; it keeps the temporary buffer.
	const bool chunked =
	    bda_sync && m_upload_chunk_bytes != 0 && total_size > m_staging_buffer.Size();
	bool     temporary = false;
	uint64_t batches   = 0;
	if (!chunked) [[likely]] {
		temporary = UploadBatch(uploads, copies, total_size);
	} else {
		// At most a quarter of the ring (and whole tracker pages): the ring space a batch reuses
		// then belongs to a batch at least three batches back, or to earlier work, never to the
		// tick pushed just before it, so the copy into the ring does not run at the GPU's pace.
		const auto limit = std::max<uint64_t>(
		    TRACKER_PAGE_SIZE,
		    Common::AlignDown(std::min(m_upload_chunk_bytes, m_staging_buffer.Size() / 4),
		                      TRACKER_PAGE_SIZE));
		// The batches hold Buffer pointers across submits. Flush and the waits inside the ring's
		// Map run no deferred operation, so no buffer is created, joined or deleted in between.
		const auto                  merges  = m_merge_count;
		const auto                  buffers = m_buffers.size();
		std::vector<vk::BufferCopy> batch;   // Source offsets relative to the batch.
		std::vector<BufferUpload>   targets; // Their ends index into `batch`.
		uint64_t                    bytes = 0;
		const auto                  emit  = [&] {
			if (batch.empty()) {
				return;
			}
			if (batches++ != 0) {
				// Submit the previous batch: the GPU copies it while this thread reads the next
				// one from guest memory, and its ring space is free again a lap later.
				// This must stay a plain Flush. Finish or PopPendingOperations would run deferred
				// operations (buffer deletes, the fault list's creates) under `uploads`.
				m_scheduler.EndRendering();
				m_scheduler.Flush();
			}
			temporary = UploadBatch(targets, batch, bytes) || temporary;
			batch.clear();
			targets.clear();
			bytes = 0;
		};
		size_t first = 0;
		for (const auto& upload: uploads) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				for (uint64_t done = 0; done < copy.size;) {
					const auto piece = std::min<uint64_t>(copy.size - done, limit - bytes);
					if (targets.empty() || targets.back().buffer != upload.buffer) {
						targets.push_back({upload.buffer, 0});
					}
					batch.emplace_back(bytes, copy.dstOffset + done, piece);
					targets.back().end = batch.size();
					bytes += piece;
					done += piece;
					if (bytes == limit) {
						emit();
					}
				}
			}
			first = upload.end;
		}
		emit();
		m_chunked_batches += batches;
		// The tripwire for the rule above; it fires after the fact.
		if (m_merge_count != merges || m_buffers.size() != buffers) [[unlikely]] {
			EXIT("BufferCache: the buffer set changed during a chunked upload\n");
		}
	}
	m_temporary_uploads += temporary ? 1 : 0;
	if (traced) [[unlikely]] {
		// End b: copies (bits 0-31) | 1 << 32 when the staging ring could not hold the bytes and
		// a temporary buffer was made | 1 << 33 when chunked | its batches (bits 34-49) |
		// 1 << 50 when SynchronizeBda called.
		FT::Note(FT::DetailBufferWork, FT::Event::BufferWorkEnd, total_size,
		         FT::WithKind(std::min<uint64_t>(copies.size(), 0xffffffffu) |
		                          (temporary ? uint64_t {1} << 32 : 0) |
		                          (chunked ? uint64_t {1} << 33 : 0) |
		                          std::min<uint64_t>(batches, 0xffff) << 34 |
		                          (bda_sync ? uint64_t {1} << 50 : 0),
		                      FT::BufferWorkUpload));
	}
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id, const BufferWriteOrigin* origin) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	if (!m_deferred.empty() && !m_defer_skip_use) [[unlikely]] {
		// KYTY_UNMAP_DEFER: an upload, a GPU write or a guest read of the range may follow.
		ResolveDeferredIn(vaddr, size, LibKernel::Memory::UnmapDeferReason::Bind);
	}

	// Whether the small-range query below found no CPU-written page (AbSwitch READ_BINDING_FAST_PATH);
	// it creates missing regions, which start CPU-written, so this is IsUploaded at that moment.
	bool known_uploaded = false;
	if (!is_written && size <= CACHING_PAGESIZE) {
		// One pass over the regions for the three questions the fast path used to ask separately.
		const auto region = m_memory_tracker.QueryRegionState(vaddr, size);
		known_uploaded    = !region.cpu_modified;
		if (region.cpu_modified && !region.gpu_modified) {
			// Within one draw window the guest has no signal to rewrite the range. A copy made in this
			// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
			// fresh copy, even if the draw's preparation submits the tick.
			auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
			const auto tick = m_scheduler.CurrentTick();
			if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
			    copy.tick == tick &&
			    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
				return {&m_stream_buffer, copy.offset};
			}
			const auto alignment = std::max<uint64_t>(
			    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
			auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
			if (mapped != nullptr) {
				if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
					EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				}
				m_stream_buffer.Commit();
				copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
				return {&m_stream_buffer, offset};
			}
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	NoteUse(id, buffer);
	if (!is_written && Common::AbSwitch::Enabled(Common::AbSwitch::READ_BINDING_FAST_PATH) &&
	    Common::AbSwitch::Enabled(Common::AbSwitch::UPLOAD_PRECHECK)) {
		// Nothing to upload: SynchronizeBuffer would take UPLOAD_PRECHECK's lock-free exit and then
		// only search for an image starting at the address, which FindImageFromRange rules out on
		// the same start-bucket test.
		if (known_uploaded || m_memory_tracker.IsUploaded(vaddr, size)) {
			const bool image_search =
			    is_texel_buffer &&
			    (!Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_START_INDEX) ||
			     m_texture_cache.MayStartAt(vaddr));
			Common::DebugCounters::Add(Common::DebugCounters::Counter::ReadFastHits);
			if (g_verify_read_fast_path) [[unlikely]] {
				// The full path as well (so a verify run behaves as with the bit off).
				const bool overtaken    = !m_memory_tracker.IsUploaded(vaddr, size);
				const bool image_synced = SynchronizeBuffer(buffer, vaddr, size, false, is_texel_buffer);
				if (image_synced && !image_search) {
					EXIT("read-fast-path verify: an image at 0x%016" PRIx64 " size 0x%" PRIx64
					     " was synchronized although the fast path skipped the search\n",
					     vaddr, size);
				}
				NoteReadFastPathVerify(overtaken);
			} else if (image_search) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ReadFastImageSyncs);
				(void)SynchronizeBufferFromImage(buffer, vaddr, size);
			}
			return {&buffer, buffer.Offset(vaddr)};
		}
		Common::DebugCounters::Add(Common::DebugCounters::Counter::ReadFastMisses);
	}
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (is_written) {
		// The whole bound range counts as GPU-written, whatever the shader stores to.
		Common::DebugCounters::Add(Common::DebugCounters::Counter::WrittenBindings);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::WrittenBindingBytes, size);
		TraceWrittenBinding(vaddr, size);
		if (LibKernel::Memory::SrtDirtyStatsEnabled()) [[unlikely]] {
			NoteWrittenBindingStats(diag_writer, size);
		}
		m_gpu_modified_ranges.Add(vaddr, size);
		buffer.MarkGpuWrite(m_scheduler.CurrentTick());
		RecordGpuWrite(vaddr, size, buffer, origin);
		ForgetColorMetadataChecks(vaddr, size);
		if (buffer.WaitedForReadback()) {
			// Submit this work as soon as it is recorded: a later read of what it writes will
			// then find it done or running instead of waiting for it from submission.
			m_scheduler.RequestFlushAfterRecord();
		}
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	if (!m_deferred.empty()) [[unlikely]] {
		ResolveDeferredIn(vaddr, size, LibKernel::Memory::UnmapDeferReason::Bind); // KYTY_UNMAP_DEFER.
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			NoteUse(*owner, buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		    if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			    EXIT("BufferCache: failed to read mapped guest image backing\n");
		    }
	    });
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds,
                             uint64_t submit, const char* packet, bool clear_meta) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		if (vaddr < 8 && CommandScheduler::GdsStallNotesEnabled()) [[unlikely]] {
			m_scheduler.NoteGdsOperation({
			    .kind = CommandScheduler::GdsNote::Kind::Fill, .submit = submit,
			    .offset = vaddr, .size = size, .words = {value}, .word_count = 1});
		}
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	if (!m_deferred.empty() && !m_defer_skip_use) [[unlikely]] {
		ResolveDeferredIn(vaddr, size, LibKernel::Memory::UnmapDeferReason::Bind); // KYTY_UNMAP_DEFER.
	}
	if (clear_meta) {
		(void)m_texture_cache.ClearMeta(vaddr);
	}
	if (!IsRegionGpuModified(vaddr, size)) {
		if (!m_trace_events.empty()) [[unlikely]] {
			NoteTraceEvent("cpu-fill", vaddr, vaddr + size, value, submit, packet);
		}
		const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceFill);
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size, TextureCache::GpuSourceFill);
	const BufferWriteOrigin origin {.site = "gpu-fill", .packet = packet, .submit = submit, .input = value};
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true, {}, &origin);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds, uint64_t submit, const char* packet) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	if (!m_deferred.empty()) [[unlikely]] {
		// KYTY_UNMAP_DEFER: the copy may read or write the guest bytes of either range.
		if (dst_memory) {
			ResolveDeferredIn(dst_vaddr, size, LibKernel::Memory::UnmapDeferReason::Bind);
		}
		if (src_memory) {
			ResolveDeferredIn(src_vaddr, size, LibKernel::Memory::UnmapDeferReason::Bind);
		}
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		if (!m_trace_events.empty()) [[unlikely]] {
			NoteTraceEvent("copy-to-image", dst_vaddr, dst_vaddr + size, src_vaddr, submit, packet);
		}
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) &&
	    !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		if (!m_trace_events.empty()) [[unlikely]] {
			NoteTraceEvent("cpu-copy", dst_vaddr, dst_vaddr + size, src_vaddr, submit, packet);
		}
		// KYTY_CP_WRITE_NOFAULT (package W3): the destination's watched pages are invalidated
		// ahead of the copy instead of by its faults.
		const CpWriteScope store(m_scheduler.Context(), dst_vaddr, size);
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size, TextureCache::GpuSourceCopy);
	}
	// KYTY_GDS_STALL_NOTES: the state of a GDS restore source (any GDS offset) before the cache
	// touches it.
	CommandScheduler::GdsNote restore {};
	if (dst_gds && src_memory && CommandScheduler::GdsStallNotesEnabled()) [[unlikely]] {
		restore.restore      = true;
		restore.cpu_ok       = LibKernel::Memory::TryReadBacking(src_vaddr, restore.cpu.data(),
		                                                         sizeof(restore.cpu));
		restore.registered   = IsRegionRegistered(src_vaddr, size);
		restore.cpu_modified = IsRegionCpuModified(src_vaddr, size);
		restore.gpu_modified = IsRegionGpuModified(src_vaddr, size);
		restore.gpu_dirty    = HasGpuDirtyBytes(src_vaddr, size);
		if (const auto* label = FindLabel(src_vaddr)) {
			restore.label        = true;
			restore.label_path   = LabelPathName(label->path);
			restore.label_tick   = label->tick;
			restore.label_submit = label->submit;
			restore.label_value  = label->value;
		}
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	BufferWriteOrigin origin {.site = src_gds ? "copy-from-gds" : "copy-from-memory",
	                          .packet = packet, .submit = submit, .input = src_vaddr};
	if (!m_write_origins.empty()) [[unlikely]] {
		origin.input_native = std::bit_cast<uint64_t>(static_cast<VkBuffer>(src->Handle()));
		origin.input_offset = src_offset;
		if (src == &m_stream_buffer && size >= sizeof(uint32_t)) {
			uint32_t word;
			std::memcpy(&word, src->Mapped().data() + src_offset, sizeof(word));
			origin.stream_word = word;
		}
	}
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id, &origin)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	// GDS words 0 and 1 (the hair limit and ticket) go to the stall-report ring; restores of other
	// GDS words are only printed when their source word changes.
	if (dst_gds && (dst_vaddr < 8 || restore.restore) && CommandScheduler::GdsStallNotesEnabled())
	    [[unlikely]] {
		CommandScheduler::GdsNote note = restore;
		note.kind          = CommandScheduler::GdsNote::Kind::Copy;
		note.submit        = submit;
		note.offset        = dst_offset;
		note.size          = size;
		note.source_guest  = src_vaddr;
		note.source_buffer = src->Handle();
		note.source_offset = src_offset;
		if (note.restore && src->IsCoherent() && src->Mapped().size() >= src_offset + 4) {
			std::memcpy(&note.mapped, src->Mapped().data() + src_offset, sizeof(note.mapped));
			note.mapped_ok = true;
		}
		if (!m_write_origins.empty() && size >= sizeof(uint32_t) && src != &m_stream_buffer) {
			const auto writer = NewestCoveringWrite(src_vaddr, &note.origin);
			if (writer.end <= src_vaddr || writer.end - src_vaddr < sizeof(uint32_t)) note.origin = {};
			note.source_sequence = NextWriteTraceSequence();
			note.packet = packet;
		}
		if (dst_vaddr >= 8) {
			m_scheduler.NoteGdsRestore(note);
			return;
		}
		// The upload stream is CPU-populated. Other source buffers can have
		// pending GPU writers, so only retain their binding here.
		if (src == &m_stream_buffer) {
			const auto bytes = std::min(size, 8 - dst_offset);
			std::memcpy(note.words.data(), src->Mapped().data() + src_offset, bytes);
			note.word_count = static_cast<uint32_t>(bytes / sizeof(uint32_t));
		}
		m_scheduler.NoteGdsOperation(note);
	}
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::WriteLabelInOrder(uint64_t vaddr, const void* value, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner || !m_slot_buffers[*owner].IsInBounds(vaddr, size) ||
	    m_texture_cache.HasPendingBackingPublish() ||
	    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
		return false;
	}
	if (!m_trace_events.empty()) [[unlikely]] {
		NoteTraceEvent("label-write", vaddr, vaddr + size);
	}
	WriteDataBuffer(m_slot_buffers[*owner], vaddr, value, size);
	m_gpu_modified_ranges.Subtract(vaddr, size);
	ForgetColorMetadataChecks(vaddr, size);
	// A GPU-modified tracker page must keep GPU-written bytes, or a read of it faults forever.
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = first; page < last; page += TRACKER_PAGE_SIZE) {
		if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			m_memory_tracker.UnmarkRegionAsGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
	return true;
}

const char* BufferCache::GatherNoteName(GatherNote note) noexcept {
	switch (note) {
		case GatherNote::Seen: return "seen";
		case GatherNote::Memory: return "memory";
		case GatherNote::InOrder: return "in-order";
		case GatherNote::Module: return "module";
		case GatherNote::Shape: return "shape";
		case GatherNote::Size: return "size";
		case GatherNote::Bounds: return "bounds";
		case GatherNote::Overlap: return "overlap";
		case GatherNote::Unmapped: return "unmapped";
		case GatherNote::Publish: return "publish";
		case GatherNote::SourceDirty: return "source-dirty";
		case GatherNote::SourceImage: return "source-image";
		case GatherNote::DestinationImage: return "destination-image";
		case GatherNote::Store: return "store";
		case GatherNote::Verified: return "verified";
		case GatherNote::Mismatch: return "mismatch";
		case GatherNote::Count: break;
	}
	return "unknown";
}

BufferCache::GatherNote BufferCache::PlanGather(const CpuGather::Form& form, uint64_t threads,
                                                GuestRange source, GuestRange destination,
                                                uint8_t* data) {
	const auto loaded = CpuGather::SourceBytes(form, threads);
	const auto stored = CpuGather::DestinationBytes(form, threads);
	if (threads == 0 || stored > CpuGather::MAX_BYTES) {
		return GatherNote::Size;
	}
	if (!source.Valid() || !destination.Valid() || source.address == 0 ||
	    destination.address == 0 || loaded > source.size || stored > destination.size) {
		return GatherNote::Bounds;
	}
	if (source.address < destination.address + stored &&
	    destination.address < source.address + loaded) {
		return GatherNote::Overlap;
	}
	const auto& context = m_scheduler.Context();
	if (!context.IsMapped(source.address, loaded) || !context.IsMapped(destination.address, stored)) {
		return GatherNote::Unmapped;
	}
	// Guest bytes an image still has to publish are older than the image.
	if (m_texture_cache.HasPendingBackingPublish()) {
		return GatherNote::Publish;
	}
	// A binding of the source takes an image's contents when one starts there
	// (SynchronizeBufferFromImage); guest memory need not have them.
	if (m_texture_cache.FindImageFromRange(source.address, source.size, false)) {
		return GatherNote::SourceImage;
	}
	// A CPU store into image memory is left to the dispatch, as TryConsumeComputeFill leaves it.
	if (m_texture_cache.IsRegionRegistered(destination.address, stored)) {
		return GatherNote::DestinationImage;
	}
	// The bytes between the elements are not loaded and may be GPU-written.
	for (uint64_t thread = 0; thread < threads; ++thread) {
		if (m_gpu_modified_ranges.Intersects(source.address + thread * form.step, form.bytes)) {
			return GatherNote::SourceDirty;
		}
	}
	// The backing store, not the mapping: a GPU-written page with clean elements is inaccessible,
	// and its clean bytes are the cached copy's (uploads are whole tracker pages).
	for (uint64_t thread = 0; thread < threads; ++thread) {
		if (!Libs::LibKernel::Memory::TryReadBacking(source.address + thread * form.step,
		                                             data + thread * form.bytes, form.bytes)) {
			return GatherNote::Unmapped;
		}
	}
	return GatherNote::Seen;
}

BufferCache::GatherNote BufferCache::StoreGather(uint64_t vaddr, const uint8_t* data,
                                                 uint64_t size) {
	if (!IsRegionGpuModified(vaddr, size)) {
		// As FillBuffer's CPU fill: the caches see a CPU write of the range, and a later binding
		// uploads it.
		if (!m_trace_events.empty()) [[unlikely]] {
			NoteTraceEvent("cpu-gather", vaddr, vaddr + size);
		}
		const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceFill);
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		std::memcpy(reinterpret_cast<void*>(vaddr), data, size);
		return GatherNote::Memory;
	}
	// A page with GPU-written bytes: guest memory and, after the work recorded so far, the cached
	// copy get the bytes; they stop being GPU-written, and a page left without any is released.
	return WriteLabelInOrder(vaddr, data, size) ? GatherNote::InOrder : GatherNote::Store;
}

const char* BufferCache::LabelPathName(LabelNote::Path path) {
	switch (path) {
		case LabelNote::Path::Mapping: return "mapping";
		case LabelNote::Path::BackingOnly: return "backing-only";
		case LabelNote::Path::BesideInOrder: return "beside-in-order";
		case LabelNote::Path::DirtyInOrder: return "dirty-in-order";
	}
	return "unknown";
}

void BufferCache::NoteLabel(LabelNote note) {
	if (m_label_notes.empty()) {
		m_label_notes.resize(LABEL_NOTES);
	}
	note.tick = m_scheduler.CurrentTick();
	m_label_notes[m_label_note_next % LABEL_NOTES] = note;
	const auto total = ++m_label_note_next;
	const auto path  = static_cast<size_t>(note.path);
	const auto count = ++m_label_path_counts[path];
	// The first few labels stored beside GPU-written bytes, then a summary every 4096 labels.
	if ((note.path == LabelNote::Path::BackingOnly || note.path == LabelNote::Path::BesideInOrder) &&
	    count <= 8) {
		std::printf("label-note: beside tick=%" PRIu64 " submit=%" PRIu64 " guest=%#" PRIx64
		            " size=%" PRIu64 " value=%#" PRIx64 " path=%s\n",
		            note.tick, note.submit, note.vaddr, note.size, note.value,
		            LabelPathName(note.path));
	}
	if (total % 4096 == 0) {
		std::printf("label-note: total=%" PRIu64 " mapping=%" PRIu64 " backing-only=%" PRIu64
		            " beside-in-order=%" PRIu64 " dirty-in-order=%" PRIu64 " tick=%" PRIu64 "\n",
		            total, m_label_path_counts[0], m_label_path_counts[1], m_label_path_counts[2],
		            m_label_path_counts[3], note.tick);
		std::fflush(stdout);
	}
}

const BufferCache::LabelNote* BufferCache::FindLabel(uint64_t vaddr) const {
	const auto count = std::min<uint64_t>(m_label_note_next, m_label_notes.size());
	for (uint64_t i = 0; i < count; ++i) {
		const auto& note = m_label_notes[(m_label_note_next - 1 - i) % LABEL_NOTES];
		if (vaddr >= note.vaddr && vaddr - note.vaddr < note.size) {
			return &note;
		}
	}
	return nullptr;
}

bool BufferCache::CountTraceEnabled() noexcept {
	return CountTraceFile() != nullptr;
}

std::pair<uint64_t, uint32_t> BufferCache::CountTraceConsumer() noexcept {
	static const auto consumer = [] {
		std::pair<uint64_t, uint32_t> result {0xb37644325c6f10c6ull, 5u};
		if (const char* value = std::getenv("KYTY_COUNT_TRACE_SLOT"); value != nullptr) {
			char*      colon  = nullptr;
			const auto shader = std::strtoull(value, &colon, 16);
			if (colon != value && *colon == ':') {
				char*      last = nullptr;
				const auto slot = std::strtoul(colon + 1, &last, 10);
				if (last != colon + 1 && *last == '\0') {
					result = {shader, static_cast<uint32_t>(slot)};
				}
			}
		}
		return result;
	}();
	return consumer;
}

void BufferCache::NoteTraceEvent(const char* kind, uint64_t begin, uint64_t end, uint64_t value,
                                 uint64_t detail, const char* packet) {
	if (m_trace_events.empty()) {
		return;
	}
	// Write faults of guest threads invalidate too; only the GPU thread owns the tick and tags.
	const bool gpu = GuestGpu::IsGpuThread();
	TraceEvent event {begin,  end,    gpu ? m_scheduler.CurrentTick() : 0,
	                  0,      gpu ? diag_writer : 0,
	                  gpu ? diag_module : 0,
	                  value,  detail, kind,
	                  packet != nullptr ? packet : "",
	                  gpu};
	{
		std::lock_guard lock(m_trace_mutex);
		event.sequence = m_trace_next++;
		m_trace_events[event.sequence % m_trace_events.size()] = event;
	}
	// Every image-to-buffer copy anywhere, the first few thousand: whether the path runs at all.
	if (gpu && (std::strcmp(kind, "image-sync") == 0 || std::strcmp(kind, "bc-publish") == 0)) {
		static uint64_t image_copies = 0;
		if (++image_copies <= 3000 || std::has_single_bit(image_copies)) {
			std::fprintf(CountTraceFile(),
			             "G %s n=%" PRIu64 " seq=%" PRIu64 " tick=%" PRIu64 " shader=%016" PRIx64
			             " [%#" PRIx64 ",%#" PRIx64 ") read-at=%#" PRIx64 " info=%016" PRIx64 "\n",
			             kind, image_copies, event.sequence, event.tick, event.shader, begin, end,
			             value, detail);
		}
	}
}

void BufferCache::NoteTraceFlip() {
	if (m_trace_events.empty()) {
		return;
	}
	const bool gpu = GuestGpu::IsGpuThread();
	TraceEvent event {0, 0, gpu ? m_scheduler.CurrentTick() : 0, 0, 0, 0, 0, 0, "flip", "", gpu};
	std::lock_guard lock(m_trace_mutex);
	event.sequence = m_trace_next++;
	m_trace_events[event.sequence % m_trace_events.size()] = event;
	m_trace_flips[2] = m_trace_flips[1];
	m_trace_flips[1] = m_trace_flips[0];
	m_trace_flips[0] = event.sequence;
	m_trace_flip_count++;
}

void BufferCache::ReportCountTrace(uint64_t shader, uint64_t submit, uint64_t vaddr, uint64_t size) {
	auto* file = CountTraceFile();
	if (file == nullptr || m_trace_events.empty() || vaddr == 0 || size == 0 ||
	    size > UINT64_MAX - vaddr) {
		return;
	}
	// UFC 6 (PPSA23566): the generic compute fill, its zero-filling module, and the count writer.
	constexpr uint64_t FILL_SHADER  = 0x1bc3f95f9a62d03bull;
	constexpr uint64_t ZERO_MODULE  = 0xf4d6a0ba914612baull;
	constexpr uint64_t COUNT_WRITER = 0x085e9fdd34251ae7ull;
	static uint64_t    report         = 0;
	static uint32_t    novel_details  = 0;
	static uint32_t    hazard_details = 0;
	static uint64_t    detail_bytes   = 0;
	static std::unordered_map<std::string, uint32_t> signatures;
	const auto end = vaddr + size;
	const auto key = (vaddr * 0x9e3779b97f4a7c15ull) ^ size;
	std::vector<TraceEvent> hits;
	bool     overflow  = false;
	bool     new_range = false;
	uint64_t first     = 0;
	uint64_t next      = 0;
	uint64_t flips     = 0;
	{
		std::lock_guard lock(m_trace_mutex);
		const auto ring = m_trace_events.size();
		next            = m_trace_next;
		flips           = m_trace_flip_count;
		const auto found = m_trace_reported.find(key);
		// A range last reported within the last two frames continues from there; any other starts
		// at the previous frame's flip.
		if (found != m_trace_reported.end() && found->second >= m_trace_flips[2]) {
			first = found->second;
		} else {
			new_range = true;
			first     = m_trace_flips[1];
		}
		if (next - first > ring) {
			overflow = found != m_trace_reported.end() || flips >= 2;
			first    = next - ring;
		}
		for (auto sequence = first; sequence < next; ++sequence) {
			const auto& event = m_trace_events[sequence % ring];
			const bool  flip  = event.begin == 0 && event.end == 0;
			if (flip || (event.begin < end && vaddr < event.end)) {
				hits.push_back(event);
			}
		}
		if (m_trace_reported.size() >= 4096) {
			m_trace_reported.clear();
		}
		m_trace_reported[key] = next;
	}
	const auto is_flip  = [](const TraceEvent& event) { return event.begin == 0 && event.end == 0; };
	const auto is_shader = [](std::string_view kind) {
		return kind == "shader-binding" || kind == "gpu-write";
	};
	const auto covers = [&](const TraceEvent& event) {
		return event.begin <= vaddr && event.end >= end;
	};
	// An upload whose guest bytes were not all zero inside the range.
	const auto nonzero_upload = [&](const TraceEvent& event) {
		return event.value != 0 && event.value < end && vaddr < event.detail;
	};
	ptrdiff_t last_clear = -1;
	for (size_t i = 0; i < hits.size(); ++i) {
		const auto&            event = hits[i];
		const std::string_view kind  = event.kind;
		if (is_flip(event) || !covers(event)) {
			continue;
		}
		if ((event.value == 0 && (kind == "cpu-fill" || kind == "gpu-fill")) ||
		    (is_shader(kind) && event.shader == FILL_SHADER && event.module == ZERO_MODULE)) {
			last_clear = static_cast<ptrdiff_t>(i);
		}
	}
	std::string flags;
	const auto  flag = [&](char c) {
		if (flags.find(c) == std::string::npos) {
			flags += c;
		}
	};
	// The signature: the kinds in order, a run of one token once with '+', '~' for a write that
	// covers the range only in part, '|' for a flip.
	std::string signature;
	std::string run;
	bool        repeated = false;
	const auto  close_run = [&] {
		if (!run.empty()) {
			signature += (signature.empty() ? "" : ">") + run + (repeated ? "+" : "");
		}
	};
	bool     writer_seen      = false;
	bool     writer_after     = false;
	uint64_t uploaded_cleared = 0; // Bytes of the range uploaded between a CPU clear and the writer.
	RangeSet uploaded;
	bool     cpu_clear = last_clear >= 0 && std::string_view {hits[last_clear].kind} == "cpu-fill";
	for (size_t i = 0; i < hits.size(); ++i) {
		const auto&            event = hits[i];
		const std::string_view kind  = event.kind;
		char                   token[64];
		if (is_flip(event)) {
			std::snprintf(token, sizeof(token), "|");
		} else if (is_shader(kind)) {
			if (event.shader == FILL_SHADER) {
				std::snprintf(token, sizeof(token), "w:1bc3/%04x",
				              static_cast<unsigned>(event.module >> 48u));
			} else {
				std::snprintf(token, sizeof(token), "w:%04x",
				              static_cast<unsigned>(event.shader >> 48u));
			}
		} else if (kind == "cpu-fill" || kind == "gpu-fill") {
			std::snprintf(token, sizeof(token), "%s(%" PRIx64 ")", event.kind, event.value);
		} else if (kind == "upload") {
			std::snprintf(token, sizeof(token), "%s", nonzero_upload(event) ? "upload!" : "upload");
		} else {
			std::snprintf(token, sizeof(token), "%s", event.kind);
		}
		std::string current = token;
		if (!is_flip(event) && !covers(event)) {
			current += '~';
		}
		if (current == run && current != "|") {
			repeated = true;
		} else {
			close_run();
			run      = current;
			repeated = false;
		}
		if (is_flip(event)) {
			continue;
		}
		const bool after = static_cast<ptrdiff_t>(i) > last_clear;
		const bool image = kind == "image-sync" || kind == "image-download" ||
		                   kind == "bc-publish" || kind == "color-metadata-expand";
		const bool copy  = kind == "cpu-copy" || kind == "copy-to-image" ||
		                  kind == "copy-from-memory" || kind == "copy-from-gds";
		if (image) {
			flag('I');
		} else if (kind == "upload") {
			if (nonzero_upload(event)) {
				flag('U');
			}
		} else if (kind == "download" || kind == "download-async") {
			flag('D');
		} else if (kind == "invalidate") {
			flag('V');
		} else if (kind == "buffer-merge") {
			flag('M');
		} else if (copy || kind == "cpu-fill") {
			flag('C');
		}
		if (is_shader(kind) && event.shader == COUNT_WRITER) {
			writer_seen = true;
			if (after && last_clear >= 0) {
				writer_after = true;
			}
		}
		// The clear of the range followed by anything but the count writer's stores: image bytes,
		// a merge, nonzero guest bytes, a copy, a fill of another value or another shader's stores.
		if (after && last_clear >= 0 &&
		    (image || copy || kind == "buffer-merge" || (kind == "upload" && nonzero_upload(event)) ||
		     ((kind == "cpu-fill" || kind == "gpu-fill") && event.value != 0) ||
		     (is_shader(kind) && event.shader != COUNT_WRITER))) {
			flag('A');
		}
		// A CPU clear writes guest memory only: each page must be uploaded before the writer, or the
		// writer accumulates on the buffer's previous bytes (upstream dfd10f6a9 invalidates the range).
		if (cpu_clear && after && !writer_after && kind == "upload") {
			const auto lo = std::max(event.begin, vaddr);
			const auto hi = std::min(event.end, end);
			if (lo < hi) {
				uploaded.Add(lo, hi - lo);
			}
		}
	}
	close_run();
	uint64_t missing_upload = 0;
	uint64_t first_missing  = 0;
	if (cpu_clear && writer_after) {
		uint64_t cursor = vaddr;
		uploaded.ForEachInRange(vaddr, size, [&](uint64_t lo, uint64_t hi) {
			if (lo > cursor) {
				missing_upload += lo - cursor;
				first_missing = first_missing != 0 ? first_missing : cursor;
			}
			cursor = std::max(cursor, hi);
		});
		if (cursor < end) {
			missing_upload += end - cursor;
			first_missing = first_missing != 0 ? first_missing : cursor;
		}
		uploaded_cleared = size - missing_upload;
		if (missing_upload != 0) {
			flag('P');
		}
	}
	if (writer_seen && last_clear < 0) {
		flag('Z');
	}
	if (new_range) {
		flag('N');
	}
	if (overflow) {
		flag('O');
	}
	std::array<TextureCache::ImageOverlapNote, 8> images {};
	const auto image_count  = m_texture_cache.DescribeImagesInRange(vaddr, size, images.data(),
	                                                                static_cast<uint32_t>(images.size()));
	const auto shown_images = std::min<uint32_t>(image_count, static_cast<uint32_t>(images.size()));
	for (uint32_t i = 0; i < shown_images; ++i) {
		if (images[i].safe) {
			flag('S');
		}
	}
	const bool cpu_modified = IsRegionCpuModified(vaddr, size);
	const bool gpu_modified = IsRegionGpuModified(vaddr, size);
	const int  dirty =
	    HasOnlyGpuDirtyBytes(vaddr, size) ? 2 : (HasGpuDirtyBytes(vaddr, size) ? 1 : 0);
	const auto tick = m_scheduler.CurrentTick();
	std::fprintf(file,
	             "F %" PRIu64 " tick=%" PRIu64 " submit=%" PRIu64 " shader=%016" PRIx64
	             " R=%#" PRIx64 "+%" PRIu64 " seq=%" PRIu64 "-%" PRIu64 " flips=%" PRIu64
	             " hits=%zu clear=%td flags=%s imgs=%u cpu=%d gpu=%d dirty=%d"
	             " cleared_upload=%" PRIu64 " missing=%" PRIu64 "@%#" PRIx64 " sig=%s\n",
	             report, tick, submit, shader, vaddr, size, first, next, flips, hits.size(),
	             last_clear, flags.empty() ? "-" : flags.c_str(), image_count, cpu_modified ? 1 : 0,
	             gpu_modified ? 1 : 0, dirty, uploaded_cleared, missing_upload, first_missing,
	             signature.c_str());
	// The map key keeps at most 512 characters of a long signature.
	const auto key_signature = signature.size() <= 512 ? signature : signature.substr(0, 512) + "...";
	uint32_t*  seen          = nullptr;
	if (signatures.size() < 65536) {
		seen = &signatures[key_signature];
	} else if (const auto found = signatures.find(key_signature); found != signatures.end()) {
		seen = &found->second;
	}
	const uint32_t occurrence = seen != nullptr ? ++*seen : UINT32_MAX;
	// Image bytes, nonzero guest bytes or a merge matter before the writer only without a clear.
	const bool hazard = flags.find_first_of("APO") != std::string::npos ||
	                    (flags.find('Z') != std::string::npos &&
	                     flags.find_first_of("IUM") != std::string::npos);
	const bool detail = detail_bytes < (uint64_t {512} << 20u) &&
	                    (report < 60 || (occurrence == 1 && novel_details++ < 5000) ||
	                     (hazard && occurrence <= 3 && hazard_details++ < 3000));
	if (detail) {
		const auto count = [&](int written) {
			detail_bytes += written > 0 ? static_cast<uint64_t>(written) : 0;
		};
		uint32_t lines = 0;
		for (const auto& event: hits) {
			if (++lines > 160) {
				count(std::fprintf(file, "  e ... %zu more\n", hits.size() - 160));
				break;
			}
			if (is_flip(event)) {
				count(std::fprintf(file, "  e seq=%" PRIu64 " tick=%" PRIu64 " flip\n",
				                   event.sequence, event.tick));
				continue;
			}
			count(std::fprintf(file,
			                   "  e seq=%" PRIu64 " tick=%" PRIu64 " %s [%#" PRIx64 ",%#" PRIx64
			                   ") shader=%016" PRIx64 " module=%016" PRIx64 " value=%#" PRIx64
			                   " detail=%#" PRIx64 " packet=%s thread=%s\n",
			                   event.sequence, event.tick, event.kind, event.begin, event.end,
			                   event.shader, event.module, event.value, event.detail, event.packet,
			                   event.gpu_thread ? "gpu" : "guest"));
		}
		for (uint32_t i = 0; i < shown_images; ++i) {
			const auto& image = images[i];
			count(std::fprintf(
			    file,
			    "  i [%#" PRIx64 ",%#" PRIx64 ") %ux%u bpb=%u fmt=%u tile=%u levels=%u layers=%u "
			    "gpu=%d buf=%d cpu=%d tracked=%d safe=%d rt=%d depth=%d\n",
			    image.address, image.address + image.size, image.width, image.height,
			    image.bytes_per_block, image.format, image.tile_mode, image.levels, image.layers,
			    image.gpu_modified ? 1 : 0, image.buffer_modified ? 1 : 0, image.cpu_dirty ? 1 : 0,
			    image.tracked ? 1 : 0, image.safe ? 1 : 0, image.render_target ? 1 : 0,
			    image.depth ? 1 : 0));
		}
	}
	report++;
	std::fflush(file);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::RunGarbageCollector() {
	if (!m_deferred.empty()) [[unlikely]] {
		ResolveDeferredAged(); // KYTY_UNMAP_DEFER: records the collector has seen twice.
	}
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		// KYTY_IMAGE_RECLAIM: images waiting for the reclaim worker are released already and must
		// not push this collector over its trigger. queued is 0 with the switch off (then this is
		// the value read before).
		const uint64_t usage  = m_graphics.GetDeviceMemoryUsage();
		const uint64_t queued = m_graphics.ImageReclaimQueuedBytes();
		m_total_used_memory   = usage - std::min(usage, queued);
	}
	// AbSwitch BUFFER_IDLE_GC: with an idle age the collector runs below the memory trigger too.
	// Under the trigger the sweep skips GPU-dirty buffers, so only clean, unused ones are freed;
	// one still needed is created again.
	static const uint64_t idle_frames = [] {
		const char* value = std::getenv("KYTY_BUFFER_IDLE_FRAMES");
		return value != nullptr ? std::strtoull(value, nullptr, 10) : uint64_t {60};
	}();
	const bool idle_collect =
	    Common::AbSwitch::Enabled(Common::AbSwitch::BUFFER_IDLE_GC) && idle_frames != 0;
	if (m_total_used_memory < m_trigger_gc_memory && !idle_collect) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age =
	    idle_collect && !aggressive ? idle_frames : std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t limit = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		if (!m_deferred.empty() && DeferredOverlaps(buffer.CpuAddress(), buffer.Size()))
		    [[unlikely]] {
			return false; // KYTY_UNMAP_DEFER: a record's bytes are in this buffer only.
		}
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(
			    !DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size, bool is_write) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	(void)is_write; // All CPU writes must be synchronized, including first BDA access.
	m_bda_sync.Add(begin, end - begin);
}

extern std::atomic<uint64_t> g_page_protect_calls;
extern std::atomic<uint64_t> g_page_protect_bytes;

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	// KYTY_FAULT_RECORD: when this synchronization took its queue.
	const uint64_t record_begin = FaultRecord::On() ? FaultRecord::Detail::Now() : 0;
	const auto     queued       = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		return std::exchange(m_bda_sync, {});
	}();
	// KYTY_BDA_STATS=1 (diagnostic, 2026-12-09): once a second, "bda-stats:" with the calls, the
	// queued page ranges, the uploads and the tracker's protection syscalls (all threads) since the
	// previous line. Sizes the cost of re-protecting the pages the guest rewrites every frame.
	static const bool bda_stats = [] {
		const char* value = std::getenv("KYTY_BDA_STATS");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	struct BdaStats {
		uint64_t calls = 0, nonempty = 0, ranges = 0, queued_bytes = 0, copies = 0, bytes = 0;
		uint64_t protect_calls = 0, protect_bytes = 0;
		std::chrono::steady_clock::time_point last {};
	};
	static BdaStats bda;
	if (bda_stats) {
		bda.calls++;
		if (!queued.Empty()) {
			bda.nonempty++;
		}
		queued.ForEach([&](uint64_t begin, uint64_t end) {
			bda.ranges++;
			bda.queued_bytes += end - begin;
		});
	}
	// KYTY_FLIP_STATS: the sync's time split into walk + protection and copy, and what a
	// per-region protection pass would have to issue (Common::FlipStats, CP thread only).
	const bool flip_stats = Common::FlipStats::CollectingOnCp();
	if (flip_stats) [[unlikely]] {
		uint64_t ranges = 0, bytes = 0;
		queued.ForEach([&](uint64_t begin, uint64_t end) {
			ranges++;
			bytes += end - begin;
		});
		Common::FlipStats::BdaBegin(ranges, bytes, TRACKER_PAGE_SIZE, TRACKER_REGION_SIZE);
	}
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	// Package W3 counters (perf.csv bda_*): what this walk costs in protection calls and time.
	using SyncClock    = std::chrono::steady_clock;
	const bool counted = !queued.Empty();
	const bool timed   = counted && Common::DebugCounters::Enabled();
	const bool batched = BdaBatchActive();
	const bool dry     = m_fault_stats && counted && !batched;
	if (dry) [[unlikely]] {
		// KYTY_FAULT_STATS=1 with the switch off: what the batched walk would do with this queue,
		// counted on copies of the tracker state. The per-range walk below then does the work.
		CollectBdaParts(queued, mapped);
		ProtectBdaParts(uploads, copies, total_size, true);
	}
	const auto tally   = t_protect_tally;
	const auto walk_at = timed ? SyncClock::now() : SyncClock::time_point {};
	if (batched) [[unlikely]] {
		// KYTY_BDA_PROTECT_BATCH: collect, then protect, then (below) copy.
		CollectBdaParts(queued, mapped);
		ProtectBdaParts(uploads, copies, total_size, false);
	} else {
		ForEachBdaSegment(queued, mapped,
		                  [&](Buffer& buffer, uint64_t first, uint64_t last, uint64_t) {
			                  // Reads follow every range's protection; a write in between
			                  // re-queues its page.
			                  m_memory_tracker.ForEachUploadRange(
			                      first, last - first, false,
			                      [&](uint64_t address, uint64_t bytes) noexcept {
				                      if (uploads.empty() || uploads.back().buffer != &buffer) {
					                      uploads.push_back({&buffer, 0});
				                      }
				                      copies.emplace_back(total_size, buffer.Offset(address), bytes);
				                      uploads.back().end = copies.size();
				                      total_size += bytes;
				                      if (flip_stats) [[unlikely]] {
					                      Common::FlipStats::BdaRange(address, bytes);
				                      }
			                      },
			                      []() noexcept {});
		                  });
	}
	if (flip_stats) [[unlikely]] {
		Common::FlipStats::BdaWalked(copies.size(), total_size);
	}
	if (counted) {
		using Common::DebugCounters::Counter;
		const auto& after = t_protect_tally;
		const auto  calls = after.calls - tally.calls;
		const auto  pages = after.pages - tally.pages;
		m_bda_totals.syncs++;
		m_bda_totals.batched += batched ? 1u : 0u;
		m_bda_totals.protect_calls += calls;
		m_bda_totals.protect_pages += pages;
		m_bda_totals.copies += copies.size();
		m_bda_totals.bytes += total_size;
		Common::DebugCounters::Add(Counter::BdaSyncs);
		Common::DebugCounters::Add(Counter::BdaPages, total_size / TRACKER_PAGE_SIZE);
		Common::DebugCounters::Add(Counter::BdaProtectCalls, calls);
		Common::DebugCounters::Add(Counter::BdaProtectPages, pages);
		const auto  host  = after.host - tally.host;
		Common::DebugCounters::Add(Counter::BdaProtectHost, host);
		Common::DebugCounters::Add(Counter::BdaProtectNs, after.ns - tally.ns);
		if (batched) {
			Common::DebugCounters::Add(Counter::BdaSyncsBatched);
			Common::DebugCounters::Add(Counter::BdaCallsBatched, calls);
			Common::DebugCounters::Add(Counter::BdaHostBatched, host);
		} else {
			Common::DebugCounters::Add(Counter::BdaCallsPerRange, calls);
			Common::DebugCounters::Add(Counter::BdaHostPerRange, host);
		}
		if (m_fault_stats && (batched || dry)) [[unlikely]] {
			ReportBdaProtectStats(dry, calls, pages, host);
		}
	}
	const auto copy_at = timed ? SyncClock::now() : SyncClock::time_point {};
	if (timed) {
		Common::DebugCounters::Add(
		    Common::DebugCounters::Counter::BdaWalkNs,
		    static_cast<uint64_t>(
		        std::chrono::duration_cast<std::chrono::nanoseconds>(copy_at - walk_at).count()));
	}
	if (bda_stats) {
		bda.copies += copies.size();
		bda.bytes += total_size;
		const auto now = std::chrono::steady_clock::now();
		if (now - bda.last >= std::chrono::seconds(1)) {
			const auto calls = g_page_protect_calls.exchange(0, std::memory_order_relaxed);
			const auto bytes = g_page_protect_bytes.exchange(0, std::memory_order_relaxed);
			const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			                         std::chrono::system_clock::now().time_since_epoch())
			                         .count();
			std::printf("bda-stats: unix_ms=%lld calls=%llu nonempty=%llu ranges=%llu queued_kb=%llu "
			            "copies=%llu upload_kb=%llu protect_calls=%llu protect_kb=%llu\n",
			            static_cast<long long>(unix_ms), static_cast<unsigned long long>(bda.calls),
			            static_cast<unsigned long long>(bda.nonempty),
			            static_cast<unsigned long long>(bda.ranges),
			            static_cast<unsigned long long>(bda.queued_bytes >> 10u),
			            static_cast<unsigned long long>(bda.copies),
			            static_cast<unsigned long long>(bda.bytes >> 10u),
			            static_cast<unsigned long long>(calls),
			            static_cast<unsigned long long>(bytes >> 10u));
			std::fflush(stdout);
			bda      = {};
			bda.last = now;
		}
	}
	// perf.csv fa_sync_pages: the tracker pages this synchronization uploads.
	Common::DebugCounters::Add(Common::DebugCounters::Counter::FaSyncPages,
	                           total_size / TRACKER_PAGE_SIZE);
	// The one caller whose upload may go through the staging ring in batches
	// (KYTY_UPLOAD_CHUNK_MIB): its position, before the draw's or dispatch's buffers are bound,
	// already allows a submit, and it holds no tracker lock here.
	UploadCopies(uploads, copies, total_size, true);
	if (flip_stats) [[unlikely]] {
		Common::FlipStats::BdaCopied();
	}
	if (timed) {
		Common::DebugCounters::Add(
		    Common::DebugCounters::Counter::BdaCopyNs,
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                              SyncClock::now() - copy_at)
		                              .count()));
	}
	if (m_fa_verify != nullptr) [[unlikely]] {
		m_fa_verify->CheckAfterSync(m_memory_tracker);
	}
	if (FaultRecord::On()) [[unlikely]] {
		FaultRecord::Sync(total_size / TRACKER_PAGE_SIZE, record_begin); // KYTY_FAULT_RECORD.
	}
}

BufferCache::BdaBatchConfig BufferCache::ParseBdaBatchConfig(const char* mode,
                                                             const char* gap) noexcept {
	BdaBatchConfig config;
	if (mode != nullptr) {
		if (std::strcmp(mode, "1") == 0) {
			config.mode = BDA_BATCH_ON;
		} else if (std::strcmp(mode, "verify") == 0) {
			config.mode = BDA_BATCH_VERIFY;
		} else if (std::strcmp(mode, "ab") == 0) {
			config.mode = BDA_BATCH_AB;
		}
	}
	if (gap != nullptr && gap[0] != 0) {
		char*      end   = nullptr;
		const auto value = std::strtoull(gap, &end, 10);
		if (end != gap && *end == 0) {
			config.max_gap = static_cast<uint32_t>(std::min<unsigned long long>(value, UINT32_MAX));
		}
	}
	return config;
}

template <typename Func>
void BufferCache::ForEachBdaSegment(const RangeSet& queued, const RangeSet& mapped, Func&& func) {
	queued.ForEach([&](uint64_t begin, uint64_t end) {
		mapped.ForEachInRangeOwned(
		    begin, end - begin, [&](uint64_t start, uint64_t finish, uint64_t map_begin) {
			    auto it = m_buffers.upper_bound(start);
			    if (it != m_buffers.begin()) {
				    --it;
			    }
			    for (; it != m_buffers.end() && it->first < finish; ++it) {
				    auto&      buffer = m_slot_buffers[it->second];
				    const auto first  = std::max(buffer.CpuAddress(), start);
				    const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				    if (first < last) {
					    func(buffer, first, last, map_begin);
				    }
			    }
		    });
	});
}

// Stage 1 of the batched walk: the pieces in address order, cut at tracker region boundaries, each
// with its buffer and the ordinal of its mapped range. Reads the queue, the mapped ranges and the
// buffer map; no tracker state, so nothing here can be stale when stage 2 takes the region locks.
void BufferCache::CollectBdaParts(const RangeSet& queued, const RangeSet& mapped) {
	m_bda_parts.clear();
	m_bda_part_buffers.clear();
	uint64_t owner = 0;
	uint32_t group = 0;
	ForEachBdaSegment(queued, mapped,
	                  [&](Buffer& buffer, uint64_t first, uint64_t last, uint64_t map_begin) {
		                  if (map_begin != owner) {
			                  owner = map_begin;
			                  group++;
		                  }
		                  for (auto address = first; address < last;) {
			                  const auto end = std::min(
			                      last, Common::AlignDown(address, TRACKER_REGION_SIZE) +
			                                TRACKER_REGION_SIZE);
			                  m_bda_parts.push_back({address, end - address, group});
			                  m_bda_part_buffers.push_back(&buffer);
			                  address = end;
		                  }
	                  });
}

// Stage 2: every protection of the synchronization, one page-manager pass per tracker region, and
// the copy list in the order the per-piece walk gives it. Stage 3 (UploadCopies) reads the bytes
// only after this returns.
// dry: nothing is cleared, protected or added to the copy list; the walk is only counted.
void BufferCache::ProtectBdaParts(std::vector<BufferUpload>&   uploads,
                                  std::vector<vk::BufferCopy>& copies, uint64_t& total_size,
                                  bool dry) {
	using Common::DebugCounters::Counter;
	const bool              verify = m_bda_batch_mode == BDA_BATCH_VERIFY && !dry;
	const WatchBatchOptions options {.max_gap    = m_bda_batch_gap,
	                                 .verify     = verify,
	                                 .replay     = m_fault_stats,
	                                 .gap_table  = m_fault_stats,
	                                 .dry_run    = dry,
	                                 .count_host = verify || m_fault_stats,
	                                 .inject     = verify ? m_bda_batch_inject : uint8_t {0}};
	m_bda_report = {};
	auto& report = m_bda_report;
	m_bda_passes = m_memory_tracker.ForEachUploadRangeBatched(
	    m_bda_parts, options, &report,
	    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
		    auto& buffer = *m_bda_part_buffers[index];
		    if (uploads.empty() || uploads.back().buffer != &buffer) {
			    uploads.push_back({&buffer, 0});
		    }
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    uploads.back().end = copies.size();
		    total_size += bytes;
		    if (Common::FlipStats::CollectingOnCp()) [[unlikely]] {
			    Common::FlipStats::BdaRange(address, bytes); // c60-integ, as the per-range walk
		    }
	    });
	const auto passes = m_bda_passes;
	m_bda_totals.merged += report.merged;
	Common::DebugCounters::Add(Counter::BdaMergedRuns, report.merged);
	if (dry) {
		// The per-range walk that follows counts its own calls.
		m_bda_totals.simulated += report.calls;
		Common::DebugCounters::Add(Counter::BdaCallsBatched, report.calls);
		Common::DebugCounters::Add(Counter::BdaHostBatched, report.host);
		return;
	}
	m_bda_totals.passes += passes;
	m_bda_totals.piece_calls += report.piece_calls;
	Common::DebugCounters::Add(Counter::BdaRegions, passes);
	Common::DebugCounters::Add(Counter::BdaCallsPerRange, report.piece_calls);
	Common::DebugCounters::Add(Counter::BdaHostPerRange, report.piece_host);
	if (report.mismatch[0] != 0) [[unlikely]] {
		std::printf("bda-protect-batch verify: MISMATCH %s (injected=%" PRIu32 ")\n",
		            report.mismatch, report.injected);
		std::fflush(stdout);
		EXIT("bda-protect-batch verify: the batched protection pass differs from the per-range "
		     "one: %s\n",
		     report.mismatch);
	}
	if (verify) {
		// One line at the first verified pass and then every 4096, as a sign of life.
		m_bda_totals.cmp_calls += report.calls;
		m_bda_totals.cmp_pieces += report.piece_calls;
		const auto before = m_bda_totals.verified;
		m_bda_totals.verified += passes;
		Common::DebugCounters::Add(Counter::BdaVerified, passes);
		if (passes != 0 && (before == 0 || (before >> 12u) != (m_bda_totals.verified >> 12u))) {
			std::printf("bda-protect-batch verify: %" PRIu64 " region passes, %" PRIu64
			            " batched calls for %" PRIu64 " per-range calls, 0 mismatches\n",
			            m_bda_totals.verified, m_bda_totals.cmp_calls, m_bda_totals.cmp_pieces);
			std::fflush(stdout);
		}
	}
}

// KYTY_FAULT_STATS=1: once a second, for the same walks, the calls / pages / host calls made, those
// of the per-range version, those of the batched version at the configured gap limit and at each
// limit of WatchBatchReport::GAP_LIMITS. mode=dry: the switch is off, "made" is the per-range walk
// and the batched figures are counted on copies; mode=batched: "made" is the batched walk and the
// per-range figures are replayed.
void BufferCache::ReportBdaProtectStats(bool dry, uint64_t calls, uint64_t pages, uint64_t host) {
	struct Triple {
		uint64_t calls = 0, pages = 0, host = 0;
		void     Add(uint64_t c, uint64_t p, uint64_t h) {
			calls += c;
			pages += p;
			host += h;
		}
	};
	struct Stats {
		uint64_t syncs = 0, passes = 0, edge_pages = 0, merged = 0;
		Triple   made, piece, batch;
		std::array<Triple, WatchBatchReport::GAP_LIMITS.size()> gaps {};
		std::chrono::steady_clock::time_point                   last {};
	};
	static Stats stats;
	const auto&  report = m_bda_report;
	stats.syncs++;
	stats.passes += m_bda_passes;
	stats.edge_pages += report.edge_pages;
	stats.merged += report.merged;
	stats.made.Add(calls, pages, host);
	stats.piece.Add(report.piece_calls, report.piece_pages, report.piece_host);
	stats.batch.Add(report.calls, report.pages, report.host);
	for (size_t i = 0; i < stats.gaps.size(); i++) {
		stats.gaps[i].Add(report.gap_calls[i], report.gap_pages[i], report.gap_host[i]);
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - stats.last < std::chrono::seconds(1)) {
		return;
	}
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	// One write for the whole line: other threads print too.
	std::array<char, 768> line {};
	size_t                used  = 0;
	const auto            print = [&](const char* name, const Triple& value) {
		const auto left = line.size() - used;
		const int  n    = std::snprintf(line.data() + used, left,
		                                " %s=%" PRIu64 "/%" PRIu64 "/%" PRIu64, name, value.calls,
		                                value.pages, value.host);
		used += n > 0 ? std::min<size_t>(static_cast<size_t>(n), left - 1) : 0;
	};
	{
		const int n = std::snprintf(
		    line.data(), line.size(),
		    "bda-protect-stats: unix_ms=%lld mode=%s gap_pages=%" PRIu32 " syncs=%" PRIu64
		    " passes=%" PRIu64 " changed_pages=%" PRIu64 " merged=%" PRIu64,
		    static_cast<long long>(unix_ms), dry ? "dry" : "batched", m_bda_batch_gap, stats.syncs,
		    stats.passes, stats.edge_pages, stats.merged);
		used = n > 0 ? std::min<size_t>(static_cast<size_t>(n), line.size() - 1) : 0;
	}
	print("made", stats.made);
	print("per_range", stats.piece);
	print("batched", stats.batch);
	for (size_t i = 0; i < stats.gaps.size(); i++) {
		char name[24];
		if (WatchBatchReport::GAP_LIMITS[i] == UINT32_MAX) {
			std::snprintf(name, sizeof(name), "gap_any");
		} else {
			std::snprintf(name, sizeof(name), "gap%" PRIu32, WatchBatchReport::GAP_LIMITS[i]);
		}
		print(name, stats.gaps[i]);
	}
	std::printf("%s\n", line.data());
	std::fflush(stdout);
	stats      = {};
	stats.last = now;
}

} // namespace Libs::Graphics
