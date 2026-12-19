#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/abSwitch.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <map>
#include <set>
#include <span>
#include <unordered_set>
#include <tuple>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

namespace Libs::Graphics {

// KYTY_GPU_MARKERS (diagnostic, 2026-11-21): GPU time of the emulator's own image work, keyed by
// kind and size class, next to the guest markers. Zero cost without the variable (BeginGpuMarker
// returns UINT32_MAX). An interval that spans a submit also contains the gap between the two
// command buffers.
static std::string EmuMarkerName(const char* kind, uint64_t bytes) {
	constexpr uint64_t MiB    = 1024ull * 1024ull;
	const char*        bucket = bytes < MiB        ? "<1MB"
	                            : bytes < 8 * MiB  ? "1-8MB"
	                            : bytes < 32 * MiB ? "8-32MB"
	                                               : "32MB+";
	return std::string(kind) + " " + bucket;
}

// KYTY_DIAG_IMAGE_LOSS=1 (2026-11-20 tile-corruption investigation): report images whose GPU-written
// contents are discarded (unmapped without a download) or overwritten by a CPU-dirty refresh.
static bool DiagImageLoss() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DIAG_IMAGE_LOSS");
		return value != nullptr && *value == '1';
	}();
	return enabled;
}

static void ReportImageLoss(const char* what, const ImageInfo& info, bool gpu_modified,
                            bool buffer_modified, bool cpu_dirty) {
	static std::atomic<uint32_t> reports {0};
	if (reports.fetch_add(1, std::memory_order_relaxed) >= 3000) return;
	std::printf("image-loss: %s t=%.3f addr=0x%016" PRIx64 " size=0x%" PRIx64
	            " fmt=%u extent=%ux%ux%u tile=%u gpu_mod=%d buf_mod=%d cpu_dirty=%d\n",
	            what,
	            std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
	                .count(),
	            info.data.address, info.data.size, static_cast<uint32_t>(info.pixel_format),
	            info.extent.width, info.extent.height, info.extent.depth,
	            static_cast<uint32_t>(info.tile_mode), gpu_modified ? 1 : 0,
	            buffer_modified ? 1 : 0, cpu_dirty ? 1 : 0);
	std::fflush(stdout);
}


namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;

// Hashes at most one tracker page of guest backing.
[[nodiscard]] uint64_t HashBackingMemory(uint64_t address, uint64_t size) {
	std::array<uint8_t, TRACKER_PAGE_SIZE> bytes;
	if (!LibKernel::Memory::TryReadBacking(address, bytes.data(), size)) {
		EXIT("TextureCache: failed to hash guest backing\n");
	}
	return XXH3_64bits(bytes.data(), size);
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                    vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : code == 0x20) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

// KYTY_TRACE_WRITES=<n>: print the first n distinct images refreshed from guest memory.
void TraceTextureRefresh(const ImageInfo& info, bool from_gpu) {
	static const int limit = [] {
		const char* value = std::getenv("KYTY_TRACE_WRITES");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	if (limit <= 0) {
		return;
	}
	static std::set<std::pair<uint64_t, bool>> seen;
	if (static_cast<int>(seen.size()) >= limit ||
	    !seen.emplace(info.data.address, from_gpu).second) {
		return;
	}
	std::printf("texture refresh (%s) 0x%" PRIx64 " %ux%ux%u %s %s, %" PRIu64 " KiB\n",
	            from_gpu ? "gpu buffer write" : "cpu write", info.data.address, info.extent.width,
	            info.extent.height, info.resources.layers, vk::to_string(info.pixel_format).c_str(),
	            info.IsTiled() ? "tiled" : "linear", info.data.size / 1024);
}

// KYTY_VMA_HEAP_STATS=1 (diagnostic, 2026-12-07): every 5 s, "tex-refresh:" totals and the 12
// largest "tex-refresh-group:" lines of the images InitializeImage filled from guest data: extent,
// format, source (a GPU buffer write over the image, or CPU writes) and whether the image was new.
// Menus and cutscenes at 4K refresh 8-11 GB/s (2026-12-07 runs); this names what is refreshed.
void NoteTextureRefresh(const Image& image, bool from_gpu) {
	static const bool enabled = [] {
		const auto* setting = std::getenv("KYTY_VMA_HEAP_STATS");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	if (!enabled) {
		return;
	}
	struct Key {
		uint32_t   width  = 0;
		uint32_t   height = 0;
		uint32_t   layers = 0;
		vk::Format format = vk::Format::eUndefined;
		bool       tiled  = false;
		bool       gpu    = false;
		bool       fresh  = false;
		auto       operator<=>(const Key&) const = default;
	};
	struct Value {
		uint64_t count = 0;
		uint64_t bytes = 0;
	};
	static std::mutex                                   mutex;
	static std::map<Key, Value>                         groups;
	static std::unordered_set<uint64_t>                 seen;
	static std::chrono::steady_clock::time_point        last = std::chrono::steady_clock::now();
	std::scoped_lock                                    lock {mutex};
	const bool fresh = seen.insert(image.serial).second;
	auto&      value = groups[Key {image.info.extent.width, image.info.extent.height,
                                image.info.resources.layers, image.info.pixel_format,
                                image.info.IsTiled(), from_gpu, fresh}];
	value.count++;
	value.bytes += image.info.data.size;
	const auto now = std::chrono::steady_clock::now();
	if (now - last < std::chrono::seconds(5)) {
		return;
	}
	const double seconds = std::chrono::duration<double>(now - last).count();
	last                 = now;
	uint64_t     totals[2][2] {}; // [gpu][fresh] bytes
	uint64_t     count = 0;
	std::vector<std::pair<Key, Value>> sorted(groups.begin(), groups.end());
	for (const auto& [key, v]: sorted) {
		totals[key.gpu ? 1 : 0][key.fresh ? 1 : 0] += v.bytes;
		count += v.count;
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	constexpr double MiB = 1024.0 * 1024.0;
	std::printf("tex-refresh: unix_ms=%lld seconds=%.1f n=%llu gpu_new_mb=%.0f gpu_old_mb=%.0f "
	            "cpu_new_mb=%.0f cpu_old_mb=%.0f\n",
	            static_cast<long long>(unix_ms), seconds, static_cast<unsigned long long>(count),
	            static_cast<double>(totals[1][1]) / MiB, static_cast<double>(totals[1][0]) / MiB,
	            static_cast<double>(totals[0][1]) / MiB, static_cast<double>(totals[0][0]) / MiB);
	for (size_t i = 0; i < sorted.size() && i < 12; i++) {
		const auto& [key, v] = sorted[i];
		std::printf("tex-refresh-group: unix_ms=%lld %ux%ux%u %s %s %s %s n=%llu mb=%.1f\n",
		            static_cast<long long>(unix_ms), key.width, key.height, key.layers,
		            vk::to_string(key.format).c_str(), key.tiled ? "tiled" : "linear",
		            key.gpu ? "gpu" : "cpu", key.fresh ? "new" : "old",
		            static_cast<unsigned long long>(v.count), static_cast<double>(v.bytes) / MiB);
	}
	std::fflush(stdout);
	groups.clear();
}

} // namespace

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache,
                           ResolveCache& resolve_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_resolve_cache(resolve_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
	if (m_graphics.CanReportMemoryUsage()) {
		constexpr int64_t GiB = 1024ll * 1024 * 1024;
		const auto        budget =
		    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		m_pressure_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB), GiB + GiB / 2));
		m_critical_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 2 * threshold / 10, budget - GiB / 2), 3 * GiB));
		m_trigger_gc_memory = static_cast<uint64_t>(std::max<int64_t>((budget - threshold) / 2, 0));
	}
}

TextureCache::~TextureCache() {
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	RegisterImage(id);
	return id;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	++m_structure_generation;
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
	});
	++m_image_starts[image.info.data.address];
	const auto bucket = StartBucket(image.info.data.address);
	if (m_start_bucket_counts[bucket]++ == 0) {
		m_start_bucket_bits[bucket / 64u] |= uint64_t {1} << (bucket % 64u);
	}
	image.registered = true;
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	m_resolve_cache.Invalidate();
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	++m_structure_generation;
	image.HeapChanged();
	UntrackImage(id);
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
	});
	const auto start = m_image_starts.find(image.info.data.address);
	if (start == m_image_starts.end()) {
		EXIT("TextureCache: image missing from start index\n");
	}
	if (--start->second == 0) {
		m_image_starts.erase(start);
	}
	const auto bucket = StartBucket(image.info.data.address);
	if (--m_start_bucket_counts[bucket] == 0) {
		m_start_bucket_bits[bucket / 64u] &= ~(uint64_t {1} << (bucket % 64u));
	}
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= image.AccountedSize();
	image.registered = false;
	m_resolve_cache.Invalidate();
}

void TextureCache::DeleteImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			if (m_slot_images[association].stencil_storage) {
				DetachStencilStorage(association);
			} else {
				FreeImage(association);
			}
		}
	}
	m_download_images.erase(id);
	if (image.info.IsDepth() && !image.depth_id) {
		// HTile clear state belongs to the guest depth surface, not to one native image: UFC 6
		// alternates D32 and D32S8 bindings with separate HTiles and clears each while the other
		// is bound. Keep the state while another HTile depth image of the surface remains; a
		// non-depth replacement still drops it. Entries another surface rebound are its own.
		const auto surface  = image.info.data.address;
		bool       retained = false;
		ForEachImageInRegion(surface, image.info.data.size, [&](ImageId other, Image& owner) {
			retained |= other != id && owner.registered && !owner.depth_id &&
			            owner.info.IsDepth() &&
			            owner.info.metadata.kind == ImageMetadataKind::Htile &&
			            owner.info.data.address == surface;
		});
		if (!retained) {
			ForgetMetaMemo();
			std::erase_if(m_surface_metas, [&](const auto& metadata) {
				return metadata.second.depth_address == surface &&
				       (!metadata.second.owner || metadata.second.owner == id);
			});
		}
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::FreeImage(ImageId id) {
	m_slot_images[id].ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	if (!image.registered) {
		return;
	}
	if (Common::AbSwitch::Enabled(Common::AbSwitch::LRU_TOUCH_MEMO)) {
		if (image.lru_tick >= m_gc_tick) {
			return;
		}
		image.lru_tick = m_gc_tick;
	}
	m_lru_cache.Touch(image.lru_id, m_gc_tick);
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
	} else {
		if (image_begin < image.track_addr) {
			m_page_manager.UpdatePageWatchers<true>(image_begin, image.track_addr - image_begin);
		}
		if (image.track_addr_end < image_end) {
			m_page_manager.UpdatePageWatchers<true>(image.track_addr_end,
			                                        image_end - image.track_addr_end);
		}
	}
	image.track_addr     = image_begin;
	image.track_addr_end = image_end;
	MarkDirtyIfEdgesModified(image);
	image.head_hash = 0;
	image.tail_hash = 0;
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.head_hash    = HashBackingMemory(begin, size);
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.tail_hash      = HashBackingMemory(address, size);
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::MarkDirtyIfEdgesModified(Image& image) {
	// PS5: readback writes a GPU-written image's own bytes over its edge pages without a fault.
	if (image.IsGpuModified() &&
	    (m_readback_linear_images || m_readback_tiled_images || m_readback_storage_images)) {
		return;
	}
	const auto begin = image.info.data.address;
	const auto end   = image.info.data.End();
	if (image.head_hash != 0) {
		const auto head_end = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(begin, head_end - begin) != image.head_hash) {
			image.MarkCpuDirty();
		}
	}
	if (image.tail_hash != 0) {
		const auto tail_begin = Common::AlignDown(end, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(tail_begin, end - tail_begin) != image.tail_hash) {
			image.MarkCpuDirty();
		}
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                    info.extent.depth * info.resources.layers;
	if (info.IsTiled() ? m_readback_tiled_images && texels <= SmallTiledReadbackTexels
	                   : m_readback_linear_images) {
		m_download_images.insert(id);
	}
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	// Converts guest D16 between a four-byte host depth aspect and two-byte color or D16 depth.
	const bool source_wide = DepthStencilTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide ==
	    (DepthStencilTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {vk::BufferImageCopy {
	    0,
	    narrow.info.pitch,
	    narrow.info.extent.height,
	    {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
	     0, 0, layers},
	    {},
	    narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

// maintenance8 allows bitwise copies between these color formats and a depth or stencil aspect.
static bool CanCopyAspectToColor(vk::Format depth, vk::Format color) {
	switch (DepthStencilTransferBytes(depth)) {
		case 1:
			return color == vk::Format::eR8Uint || color == vk::Format::eR8Sint ||
			       color == vk::Format::eR8Unorm || color == vk::Format::eR8Snorm;
		case 2:
			return color == vk::Format::eR16Uint || color == vk::Format::eR16Sint ||
			       color == vk::Format::eR16Unorm || color == vk::Format::eR16Snorm ||
			       color == vk::Format::eR16Sfloat;
		case 4:
			return color == vk::Format::eR32Uint || color == vk::Format::eR32Sint ||
			       color == vk::Format::eR32Sfloat;
		default: return false;
	}
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)) ||
	     (m_graphics.maintenance8_enabled && source_depth != dest_depth &&
	      source.backing.image_type == destination.backing.image_type &&
	      CanCopyAspectToColor(source_depth ? source.backing.format : destination.backing.format,
	                           source_depth ? destination.backing.format : source.backing.format)));
	const auto  marker = m_scheduler.BeginGpuMarker();
	const char* kind   = "emu: copy-image direct";
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
		kind = "emu: copy-image via-buffer";
	} else {
		kind = "emu: copy-image d16";
	}
	if (marker != UINT32_MAX) {
		m_scheduler.EndGpuMarker(marker, EmuMarkerName(kind, destination.info.data.size));
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModifiedByCopy();
	}
	destination.ClearBufferModified();
}

void TextureCache::CopyStencil(ImageId destination_id, ImageId source_id) {
	auto&      source = m_slot_images[source_id];
	const auto found  = std::ranges::find_if(source.stencil_ids, [&](ImageId id) {
        return m_slot_images[id].info.data == source.info.stencil;
    });
	// Without a bound stencil plane, guest memory is current.
	if (found == source.stencil_ids.end()) {
		return;
	}
	const auto source_stencil_id = *found;
	RefreshImage(source_stencil_id);
	auto& destination                = m_slot_images[destination_id];
	destination.stencil_subresources = source.stencil_subresources;
	const auto stencil_id            = AssociateStencil(destination_id, source.info.stencil);
	// The copy covers only the source extent; the rest comes from guest memory.
	RefreshImage(stencil_id);
	destination.CopyImage(source, true);
	if (m_slot_images[source_stencil_id].IsGpuModified()) {
		TrackImage(stencil_id);
		auto&      stencil = m_slot_images[stencil_id];
		const auto seq     = stencil.gpu_write_seq;
		CommitGpuWrite(stencil);
		// The source plane's data, not a newer write (CollectDeadAliases).
		stencil.gpu_write_seq = seq;
	}
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModifiedByCopy();
	}
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264, PPSA04288
	// A depth or storage view can cover a prefix of the same array. HTile describes the
	// depth view separately from the texel layout preserved in either direction.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 && cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() &&
	    (requested.metadata.kind == ImageMetadataKind::None ||
	     requested.metadata.kind == ImageMetadataKind::Htile) &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	// A padded pitch lets a larger depth target match a smaller one at the same address.
	const bool grown_depth_target = binding == BindingType::DepthTarget &&
	                                (requested.extent.width > cached.info.extent.width ||
	                                 requested.extent.height > cached.info.extent.height);
	// Depth bytes sampled through a color format no depth view provides (16_UINT, 8_8_UNORM)
	// need a color copy of the whole single-sample depth layout.
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasSeparateStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// PPSA18026
	// An image heap samples a whole depth array while a draw renders one of its slices. A view the
	// depth format can be sampled as, with more layers or levels, grows the depth image instead
	// of moving it to a color copy.
	const bool grow_depth =
	    binding == BindingType::Texture && cached.info.IsDepth() && !cached.info.HasStencil() &&
	    !requested.IsVolume() && requested.samples == cached.info.samples &&
	    IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			// The render area follows the requested extent, so the attachment must cover it.
			recreate |= grown_depth_target;
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	if (!recreate) {
		return cached_id;
	}
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data               = cached.info.data;
		info.resources          = cached.info.resources;
		info.mip_layout         = cached.info.mip_layout;
		info.tiling             = cached.info.tiling;
		info.tiled_slice_stride = cached.info.tiled_slice_stride;
		info.first_tail_level   = cached.info.first_tail_level;
	}
	if (grow_depth) {
		info.pixel_format = cached.info.pixel_format;
		info.guest_format = cached.info.guest_format;
		info.metadata     = cached.info.metadata;
	}
	info.htile_initial_clear  = false;
	const auto replacement_id = InsertImage(info);
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
	}
	// The last depth image to acquire an HTile range holds its pending clears. A texel alias has no
	// HTile and may write only some tiles before the next depth bind, so a single-subresource owner
	// first applies the clear that bind would load. Array clears may be stale or outside the HTile.
	const auto metadata  = m_surface_metas.find(cached.info.metadata.range.address);
	const bool owns_meta = metadata != m_surface_metas.end() && metadata->second.owner == cached_id;
	if (owns_meta && metadata->second.clear_mask.test(0) && !info.IsDepth() &&
	    cached.info.resources == ImageSubresources {} &&
	    (ImageAspectMask(cached.backing.format) & vk::ImageAspectFlagBits::eDepth)) {
		vk::ClearValue clear {};
		clear.depthStencil.depth =
		    std::bit_cast<float>(static_cast<uint32_t>(cached.info.metadata.clear_word));
		ClearImage(m_scheduler.Current(), cached_id, cached.backing.format,
		           {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}, clear);
	}
	// The copy below covers only the cached layers and levels; the rest start from guest memory.
	if (info.resources.levels > cached.info.resources.levels ||
	    info.resources.layers > cached.info.resources.layers) {
		InitializeImage(replacement_id);
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			if (grown_depth_target) {
				// The copy covers only the cached extent and marks the replacement current, so
				// upload the rest from guest memory first.
				RefreshImage(replacement_id);
			}
			CopyImage(replacement_id, cached_id);
			// Draws write stencil into the depth image only; it is lost when the image is freed.
			if (binding == BindingType::DepthTarget && cached.info.IsDepth() &&
			    cached.info.HasStencil() && requested.HasStencil() &&
			    requested.stencil == cached.info.stencil &&
			    cached.backing.format == replacement.backing.format) {
				CopyStencil(replacement_id, cached_id);
			}
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (grow_depth && owns_meta) {
		// The grown image keeps the pending HTile clears of every slice.
		metadata->second.owner = replacement_id;
	}
	FreeImage(cached_id);
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() && requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block && requested.samples == 1 &&
	       cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	static constexpr BufferWriteOrigin origin {.site = "bc-publish"};
	auto [buffer, offset] = cache.m_buffer_cache.ObtainBuffer(
	    image.info.data.address, image.info.data.size, true, false, {}, &origin);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified();
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cache.FreeImage(cached_id);
}

} // namespace BcAlias

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool exact_format) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	// PS5: image heaps keep BC images and raw block views of their layers resident together, so a
	// raw read of a layer subset with the same levels views the BC image instead of evicting it.
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	if (!raw_view && BcAlias::Matches(requested, cached.info) && !cached.IsCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool safe_to_delete = m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		// Compare the levels both layouts store. A new texture at a recycled address can
		// have the same extent and pitch but place mip zero after a different mip tail.
		const auto shared_levels =
		    std::min(requested.resources.levels, cached.info.resources.levels);
		const bool guest_texture = binding == BindingType::Texture &&
		                           (!cached.IsGpuModified() || cached.IsDefinitelyCpuDirty() ||
		                            cached.IsBufferModified());
		const bool compare_mips =
		    requested.resources == cached.info.resources ||
		    (guest_texture && requested.resources.levels != cached.info.resources.levels);
		if (requested.tile_mode != cached.info.tile_mode ||
		    (compare_mips && !std::equal(requested.mip_layout.begin(),
		                                 requested.mip_layout.begin() + shared_levels,
		                                 cached.info.mip_layout.begin()))) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width == cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id)};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		const bool compatible_format =
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format);
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources && compatible_format &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// Raw face writes can precede the first view of the full floating-point cube.
		const bool compatible_array = !exact_format && compatible_format && !cached.info.IsBlock() &&
		                              requested.extent == cached.info.extent &&
		                              requested.resources.levels == cached.info.resources.levels;
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if ((requested.pixel_format == cached.info.pixel_format || compatible_array) &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent && cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	if (const auto view = requested.SubresourceOf(cached.info); view.mip >= 0) {
		return {cached_id, view.mip, view.layer};
	}

	if (const auto view = cached.info.SubresourceOf(requested); view.mip >= 0) {
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
		FreeImage(cached_id);
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
	}
	InitializeImage(expanded_id);
	if (const auto view = source.info.SubresourceOf(info); view.mip >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	auto&       destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.LinearLayout().slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = DepthStencilTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload) {
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		// Diagnostics: GPU buffer writes over the image (refresh from the buffer copy) or guest
		// CPU writes.
		const bool from_gpu = image.IsBufferModified();
		if (DiagImageLoss() && image.IsGpuModified()) {
			ReportImageLoss(from_gpu ? "buffer-refresh-over-gpu-image" : "cpu-refresh-over-gpu-image",
			                image.info, true, image.IsBufferModified(), image.IsCpuDirty());
		}
		Common::DebugCounters::Add(from_gpu ? Common::DebugCounters::Counter::TextureRefreshesGpu
		                                    : Common::DebugCounters::Counter::TextureRefreshesCpu,
		                           image.info.data.size);
		TraceTextureRefresh(image.info, from_gpu);
		NoteTextureRefresh(image, from_gpu);
		const auto scope  = m_scheduler.BeginGpuScope();
		const auto marker = m_scheduler.BeginGpuMarker();
		UploadImage(image, *source, source_offset);
		if (marker != UINT32_MAX) {
			m_scheduler.EndGpuMarker(
			    marker, EmuMarkerName(from_gpu ? "emu: refresh after gpu write"
			                                   : "emu: refresh after cpu write",
			                          image.info.data.size));
		}
		m_scheduler.EndGpuScope(scope, Common::DebugCounters::Counter::TextureUploadGpuNs);
		image.ClearBufferModified();
	}
	image.RefreshComplete();
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                         uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto&            image = m_slot_images[id];
		image.info.metadata    = desc.info.metadata;
		// Native color metadata must not retain a reused HTile clear flag.
		ForgetMetaMemo(range.address);
		m_surface_metas.erase(range.address);
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// Color metadata slices consist of complete 4 KiB blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	// Each slice holds the viewed mip's metadata in one run; DCC mips past the first tail mip
	// have none. FindImage moves base_level only for one-mip descriptors, which keep the slice.
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto       run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t                                                      keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 5u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		// No selected key to clear, or none left since the last check.
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
		}
		if (checked) {
			return;
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			// Compressed images cannot upload, so they must already hold native contents.
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			// 2D-array attachment views select 2D layers or, of a volume, depth slices.
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				// The GPU selects each slice's clear, so the CPU never waits for the metadata.
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				InitializeImage(id);
				const bool expand = desc.type != BindingType::VideoOut;
				static constexpr BufferWriteOrigin origin {.site = "color-metadata-expand"};
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand, false, {}, &origin);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				const auto    command = m_scheduler.Current().Handle();
				const auto    area    = BeginColorRendering(image, view.format, view.base_level,
				                                            image_first, count, nullptr, command);
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(image);
				return;
			}
		}
		// Finish native metadata writes before reading backing bytes. This can submit the
		// scheduler, so discovery runs before final draw uploads and never holds the texture
		// lock across it.
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t    code    = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			continue;
		}
		std::array<uint8_t, MetadataBlockSize> block;
		std::array<uint8_t, MetadataBlockSize> codes;
		codes.fill(code);
		bool uniform = true;
		for (uint64_t offset = 0; uniform && offset < mip.size; offset += block.size()) {
			const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
			if (!LibKernel::Memory::TryReadBacking(address + offset, block.data(), size)) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			uniform = std::memcmp(block.data(), codes.data(), size) == 0;
		}
		if (!uniform) {
			continue;
		}
		{
			std::scoped_lock lock {m_lock};
			const auto&      image = m_slot_images[id];
			const bool       depth = image.info.IsDepth();
			if (depth) {
				const auto value   = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count, image_first + slice, 1},
			           clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data. Invalidate the buffer before updating its backing.
		if (desc.type != BindingType::VideoOut) {
			block.fill(0xff);
			m_buffer_cache.InvalidateMemory(address, mip.size);
			for (uint64_t offset = 0; offset < mip.size; offset += block.size()) {
				const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
				LibKernel::Memory::WriteBacking(address + offset, block.data(), size);
			}
		}
	}
}

void TextureCache::RefreshImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id && (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	                       m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

Buffer& TextureCache::StencilScratch() {
	if (!m_stencil_scratch) {
		// Image acquisition runs after LDS descriptors are prepared: do not reuse
		// the device utility allocation bound as shader shared memory.
		m_stencil_scratch = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 4 * 1024 * 1024);
		SetVulkanObjectNameF(m_graphics.device, m_stencil_scratch->Handle(), "Stencil Transfer Scratch");
	}
	return *m_stencil_scratch;
}

void TextureCache::DetachStencilStorage(ImageId id) {
	auto& plane = m_slot_images[id];
	EXIT_IF(!plane.depth_id || !plane.stencil_storage || plane.stencil_storage_pending);
	auto& owner = m_slot_images[plane.depth_id];
	RefreshImage(id);
	auto& scratch = StencilScratch();
	plane.CopyImageWithBuffer(owner, scratch, m_tiler, true);
	plane.MarkGpuModifiedByCopy();
	std::erase(owner.stencil_ids, id);
	plane.depth_id = {};
	plane.stencil_storage = false;
	plane.HeapChanged();
	++m_structure_generation;
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			// S8 plane records are depth formats too; they must be eligible for reparenting.
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.stencil_storage &&
	    (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources ||
	     record.info.extent != depth.info.extent)) {
		DetachStencilStorage(association);
	}
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		m_resolve_cache.Invalidate();
		// A standalone stencil target can become the stencil plane of this combined target.
		// Preserve its last GPU writes before the record begins referring to its new owner.
		if (!record.depth_id && record.backing.format == vk::Format::eS8Uint &&
		    record.IsGpuModified()) {
			RefreshImage(association);
			EXIT_NOT_IMPLEMENTED(record.backing.samples != 1 || depth.backing.samples != 1);
			const auto linear = m_tiler.GetScratchBuffer(record.info.LinearSize());
			auto       copies = record.info.BufferCopies(linear.offset);
			record.Download(copies, linear.buffer, linear.offset, linear.size);
			for (auto& copy: copies) {
				copy.imageSubresource.baseArrayLayer += depth.stencil_subresources.base_layer;
			}
			depth.Upload(copies, linear.buffer, linear.offset, linear.size);
		}
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		// A former storage plane (or ordinary R8 alias) can hold newer GPU bytes
		// than guest RAM when a depth attachment adopts it again.
		const bool retained_gpu_plane = record.backing.image != nullptr &&
		    record.backing.format == vk::Format::eR8Uint && record.backing.samples == 1 &&
		    record.backing.extent == plane.extent && record.backing.layers == 1 &&
		    record.backing.mip_levels == 1 && depth.backing.layers == 1 &&
		    depth.backing.mip_levels == 1 && depth.backing.samples == 1 &&
		    !depth.info.metadata.stencil_compressed && record.IsGpuModified() &&
		    !record.IsDefinitelyCpuDirty() && !record.IsBufferModified();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
		if (retained_gpu_plane) {
			record.info.pixel_format = vk::Format::eR8Uint;
			record.stencil_storage = true;
			auto& scratch = StencilScratch();
			depth.CopyImageWithBuffer(record, scratch, m_tiler, true);
			depth.MarkGpuModifiedByCopy();
		}
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool block_alias = false;
		// KYTY_RESOLVE_MULTI: with no stencil plane record, depth image or block-compression alias of
		// the request among several images, the loop's result is the last same-backing image in the
		// range's order, so it cannot change while the image set stays the same (ResolveCache::Stamp).
		bool multi_ok = candidates.size() > 1 &&
		                (desc.type == BindingType::RenderTarget ||
		                 (desc.type == BindingType::Texture && ResolveCache::MultiTextures())) &&
		                ResolveCache::MultiStampAllowed();

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			if (multi_ok && (image.depth_id || !image.stencil_ids.empty() || image.info.IsDepth() ||
			                 BcAlias::Matches(desc.info, image.info))) {
				multi_ok = false;
			}
			// Stencil descriptors name the associated plane; its depth owner supplies
			// the native image and the canonical guest tiling.
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				result = id;
				break;
			}
			// Even equal-sized allocations can place different mip chains within one tail tile.
			if (image.info.resources.levels == desc.info.resources.levels &&
			    SameBacking(image.info, desc.info, exact_format)) {
				result = id;
			} else if (image.SafeToDownload() && BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		desc.stamp = m_resolve_cache.Stamp(desc.info, candidates.size(), result, multi_ok);

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			// Later candidates resolve against a view's container and keep its layout, so
			// only a new view replaces the view's mip and layer.
			for (const auto candidate: candidates) {
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto overlap = ResolveOverlap(merged_info, desc.type, candidate, result, exact_format);
				if (overlap.image) {
					result = overlap.image;
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			// PS5: image heaps hold a descriptor per dynamic-resolution extent of a render target,
			// and only one extent at an address holds data, so heap lookups create no second one.
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
				           image->heap_refs.load(std::memory_order_relaxed) != 0u &&
				           image->info.data.address == desc.info.data.address &&
				           image->info.type == desc.info.type &&
				           image->info.extent != desc.info.extent;
			    })) {
				return {};
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			// Shader-converted color views need their raw texels even when the guest
			// address also has a depth image whose sampling view would return depth.
			const bool needs_color = resolved.info.IsDepth() &&
			                         Prospero::RemapTextureFormat(desc.info.guest_format) !=
			                             desc.info.guest_format;
			if (needs_color || (exact_format && resolved.info.pixel_format != desc.info.pixel_format)) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				FreeImage(result);
				result = {};
			}
		}
		if (!result) {
			result         = InsertImage(desc.info);
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			}
		}
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		if (desc.type == BindingType::DepthTarget && image.depth_id) {
			// The combined attachment already owns this stencil plane.
			desc.view_info.base_layer += image.stencil_subresources.base_layer;
			result                = image.depth_id;
			desc.view_info.format = m_slot_images[result].backing.format;
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto&      image       = m_slot_images[result];
		const bool       guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool       native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

void TextureCache::ReuseImage(ImageId id, ImageDesc& desc, uint32_t metadata_base_layer) {
	{
		std::scoped_lock lock {m_lock};
		auto&            image   = m_slot_images[id];
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(id, desc, metadata_base_layer);
}

void TextureCache::UpdateImage(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	if (!GuestRange {address, size}.Valid()) {
		return {};
	}
	std::scoped_lock lock {m_lock};
	const bool start_index = Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_START_INDEX);
	if (start_index && (!MayStartAt(address) || !m_image_starts.contains(address))) {
		return {};
	}
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id && !owner->stencil_storage) {
			owner = &m_slot_images[owner->depth_id];
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id &&
	    !m_slot_images[selected].stencil_storage) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

// A pending HTILE clear affects stencil only on the guest depth surface that owns the clear.
// FindDepthTarget resets clear state when the HTILE allocation changes surfaces. Requires m_lock.
void TextureCache::CheckStencilStorageMeta(const Image& owner) {
	if (!owner.info.metadata.stencil_compressed) return;
	const auto* metadata = FindMeta(owner.info.metadata.range.address);
	if (metadata != nullptr && metadata->depth_address == owner.info.data.address &&
	    metadata->clear_mask.test(0)) {
		EXIT("stencil storage over a pending HTILE stencil clear is unsupported: htile=0x%016"
		     PRIx64 " stencil=0x%016" PRIx64 " depth=0x%016" PRIx64
		     " metadata_depth=0x%016" PRIx64 " metadata_owner=%" PRIu32 "\n",
		     owner.info.metadata.range.address, owner.info.stencil.address, owner.info.data.address,
		     metadata->depth_address, metadata->owner.index);
	}
}

void TextureCache::MaterializeStencilStorage(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock{m_lock};
	auto& plane = m_slot_images[id];
	EXIT_IF(!plane.depth_id);
	auto& owner = m_slot_images[plane.depth_id];
	const auto& view = desc.view_info;
	// Other layouts require subresource-aware copies rather than silently clipping writes.
	if (owner.info.stencil != plane.info.data || owner.binding.is_target ||
	    owner.info.samples != 1 || owner.backing.samples != 1 ||
	    owner.info.IsVolume() ||
	    owner.backing.mip_levels != 1 || owner.backing.layers != 1 ||
	    plane.stencil_subresources != ImageSubresourceRange{0, 1, 0, 1} ||
	    plane.info.extent != owner.info.extent || desc.info.extent != plane.info.extent ||
	    view.base_level != 0 || view.level_count != 1 || view.base_layer != 0 ||
	    view.layer_count != 1 || view.format != vk::Format::eR8Uint) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Stencil storage layout diagnostic: plane=0x{:x}+0x{:x} owner_stencil=0x{:x}+0x{:x} "
		    "target={} samples={}/{} compressed={} volume={} native_mips={} layers={} "
		    "plane_extent={}x{}x{} owner_extent={}x{}x{} desc_extent={}x{}x{} "
		    "mapping={}+{},{}+{} view={}+{},{}+{} format={}\n",
		    plane.info.data.address, plane.info.data.size, owner.info.stencil.address, owner.info.stencil.size,
		    owner.binding.is_target, owner.info.samples, owner.backing.samples,
		    owner.info.metadata.stencil_compressed, owner.info.IsVolume(), owner.backing.mip_levels,
		    owner.backing.layers, plane.info.extent.width, plane.info.extent.height, plane.info.extent.depth,
		    owner.info.extent.width, owner.info.extent.height, owner.info.extent.depth,
		    desc.info.extent.width, desc.info.extent.height, desc.info.extent.depth,
		    plane.stencil_subresources.base_level, plane.stencil_subresources.level_count,
		    plane.stencil_subresources.base_layer, plane.stencil_subresources.layer_count,
		    view.base_level, view.level_count, view.base_layer, view.layer_count, static_cast<uint32_t>(view.format)));
		EXIT("unsupported stencil storage layout: address=0x%016" PRIx64 "\n",
		     plane.info.data.address);
	}
	CheckStencilStorageMeta(owner);
	if (plane.stencil_storage) return;
	const auto old_size = plane.AccountedSize();
	if (plane.backing.image != nullptr &&
	    (plane.backing.format != vk::Format::eR8Uint ||
	     !(plane.backing.usage & vk::ImageUsageFlagBits::eStorage) ||
	     plane.backing.extent != plane.info.extent || plane.backing.layers != 1 ||
	     plane.backing.mip_levels != 1)) {
		EXIT("unsupported existing stencil storage backing\n");
	}
	plane.info.pixel_format = vk::Format::eR8Uint;
	if (plane.backing.image == nullptr) plane.CreateBacking();
	plane.stencil_storage = true;
	m_total_used_memory += plane.AccountedSize() - old_size;
	plane.HeapChanged();
	owner.HeapChanged();
	++m_structure_generation;
	// An earlier sampled-stencil discovery may still name the native owner.
	if (owner.binding.is_bound || owner.binding.is_target) owner.binding.needs_rebind = true;
}

void TextureCache::FinishStencilStorage(ImageId id) {
	std::scoped_lock lock{m_lock};
	auto& plane = m_slot_images[id];
	if (!plane.stencil_storage || !plane.stencil_storage_pending) return;
	plane.stencil_storage_pending = false;
	if (!plane.binding.shader_write) return;
	auto& owner = m_slot_images[plane.depth_id];
	auto& scratch = StencilScratch();
	owner.CopyImageWithBuffer(plane, scratch, m_tiler, true);
	// Preserve independent CPU/buffer dirtiness of depth, and any CPU write that
	// arrived after acquisition. Do not call CommitGpuWrite here to clear it.
	owner.MarkGpuModified();
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || (image.depth_id && !image.stencil_storage) || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	// Storage readback also queues the first GPU write since the CPU last wrote the image: an
	// image rewritten every frame would otherwise be downloaded at every GL2 writeback. GPU data
	// in the buffer cache over the whole image is not a CPU write. Read before RefreshImage
	// uploads the CPU write.
	const bool first_write =
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	bool acquired_stencil = false;
	if (image.stencil_storage && !image.stencil_storage_pending) {
		auto& owner = m_slot_images[image.depth_id];
		EXIT_IF(owner.binding.is_target);
		CheckStencilStorageMeta(owner);
		RefreshImage(image.depth_id);
		RefreshImage(id);
		auto& scratch = StencilScratch();
		image.CopyImageWithBuffer(owner, scratch, m_tiler, true);
		image.stencil_storage_pending = image.binding.is_bound;
		acquired_stencil = true;
		if (image.binding.shader_write) CommitGpuWrite(image);
	} else if (!image.stencil_storage) {
		RefreshImage(id);
	}
	if (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			if (!image.stencil_storage || acquired_stencil) CommitGpuWrite(image);
			TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.usage.render_target = true;
	RefreshImage(id);
	CommitGpuWrite(image);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (desc.info.HasSeparateStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                              static_cast<uint32_t>(offset / slice_size),
		                              desc.info.resources.layers};
	}
	if (desc.info.pixel_format == image.info.pixel_format && image.info.stencil != desc.info.stencil) {
		for (const auto plane_id : std::vector<ImageId>(image.stencil_ids)) {
			if (m_slot_images[plane_id].stencil_storage) DetachStencilStorage(plane_id);
		}
	}
	if (desc.info.pixel_format == image.info.pixel_format) image.info.stencil = desc.info.stencil;
	image.info.metadata = desc.info.metadata;
	if (desc.info.HasMetadata()) {
		const auto address  = desc.info.metadata.range.address;
		auto*      metadata = FindMeta(address);
		const bool fresh    = metadata == nullptr;
		if (fresh) {
			m_resolve_cache.Invalidate();
			metadata            = &m_surface_metas[address];
			m_meta_memo_address = address;
			m_meta_memo         = metadata;
		}
		// Key by the native image base; a layered binding may start at a later slice. Clear state
		// kept for another surface does not carry over when this HTile changes surfaces.
		if (fresh || metadata->depth_address != image.info.data.address) {
			// A fresh node's bitset is already zero.
			if (!fresh) {
				metadata->clear_mask.reset();
			}
			if (image.info.htile_initial_clear) {
				metadata->clear_mask.set();
			}
			metadata->depth_address = image.info.data.address;
		}
		metadata->owner = id;
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		if (desc.info.HasSeparateStencil()) {
			RefreshImage(AssociateStencil(id, desc.info.stencil));
		} else {
			const auto plane = FindStencilPlane(image, desc.info.stencil);
			if (plane) RefreshImage(plane);
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified();
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = DataAspect(owner.info.pixel_format);
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = owner.depth_id ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear,
		                             clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count, subresources.base_layer,
	            subresources.layer_count},
	           clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	auto& image = m_slot_images[id];
	const auto aspects = ImageAspectMask(image.backing.format);
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasSeparateStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (GpuCheckpointsEnabled()) {
		MarkGpuCheckpoint(command.Handle(),
		                  fmt::format("clear image 0x{:x} {}x{}", image.info.data.address,
		                              image.info.extent.width, image.info.extent.height));
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             vk::CommandBuffer     command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.LinearLayout().slice_stride;
	const auto     transfer_bytes   = DepthStencilTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto             host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled  = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto&            image = m_texture_cache.m_slot_images[selected];
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	const auto marker = m_scheduler.BeginGpuMarker();
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	if (marker != UINT32_MAX) {
		m_scheduler.EndGpuMarker(marker, EmuMarkerName("emu: image->buffer sync", copy_size));
	}
	// Read the tick after DownloadImage, whose staging copy can submit.
	buffer.MarkGpuWrite(m_scheduler.CurrentTick());
	if (!m_trace_events.empty()) [[unlikely]] {
		// width:16 | height:16 | bytes per block:8 | tile mode:8 | levels:8 | format:8.
		const auto& info = image.info;
		NoteTraceEvent("image-sync", image.info.data.address, image.info.data.address + copy_size,
		               vaddr,
		               (uint64_t {info.extent.width} & 0xffffu) |
		                   ((uint64_t {info.extent.height} & 0xffffu) << 16u) |
		                   ((uint64_t {info.bytes_per_block} & 0xffu) << 32u) |
		                   ((static_cast<uint64_t>(info.tile_mode) & 0xffu) << 40u) |
		                   ((uint64_t {levels} & 0xffu) << 48u) |
		                   ((static_cast<uint64_t>(info.guest_format) & 0xffu) << 56u),
		               "read-at");
	}
	const BufferWriteOrigin origin {.site = "image-download", .input = image.info.data.address};
	RecordGpuWrite(image.info.data.address, copy_size, buffer, &origin);
	return true;
}

bool TextureCache::DownloadImageMemory(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id && !image.stencil_storage) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range = image.info.data;
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		return false;
	}
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	m_pending_publishes.fetch_add(1, std::memory_order_acq_rel);
	// With storage readback, guest accesses to its pages wait until the stored data lands.
	if (m_readback_storage_images) {
		{
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.push_back({range, m_scheduler.CurrentTick()});
		}
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	// Tagged with the pages it writes and re-protects: an unmap of them waits for it
	// (KYTY_UNMAP_TARGETED).
	const auto page_begin = Common::AlignDown(range.address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(range.End(), TRACKER_PAGE_SIZE);
	m_scheduler.DeferPriorityOperation([this, download = std::move(download), range,
	                                    trapped = m_readback_storage_images] {
		download.buffer->Invalidate(download.offset, range.size);
		LibKernel::Memory::WriteBacking(range.address, download.mapped, range.size);
		if (trapped) {
			m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
			// Priority operations run in queue order, so this write-back is the oldest.
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.erase(m_write_backs.begin());
		}
		m_pending_publishes.fetch_sub(1, std::memory_order_acq_rel);
	}, page_begin, page_end - page_begin);
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (!m_readback_storage_images) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

uint32_t TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid()) {
		return 0;
	}
	std::scoped_lock lock {m_lock};
	const bool start_index = Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_START_INDEX);
	if (start_index && (!MayStartAt(address) || !m_image_starts.contains(address))) {
		return 0;
	}
	uint32_t marked = 0;
	ForEachImageWithAddress(address, [&](ImageId, Image& image) {
		if (image.info.data.address != address) {
			return;
		}
		if (size < image.info.data.size / 4 &&
		    Common::AbSwitch::Enabled(Common::AbSwitch::PARTIAL_IMAGE_WRITES)) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::PartialImageWritesSkipped,
			                           image.info.data.size);
			return;
		}
		image.ClearGpuModified();
		image.MarkBufferModified();
		marked++;
	});
	return marked;
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	// Each layer holds its levels from the smallest up, and the tail levels share one block.
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.pitch        = std::max(info.pitch >> first, 1u);
	part.first_tail_level -= std::min(first, info.first_tail_level);
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	return true;
}

uint32_t TextureCache::DescribeImagesInRange(uint64_t address, uint64_t size,
                                             ImageOverlapNote* notes, uint32_t capacity) {
	if (!GuestRange {address, size}.Valid()) {
		return 0;
	}
	std::scoped_lock lock {m_lock};
	uint32_t         count = 0;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (!image.Overlaps(address, size)) {
			return;
		}
		if (count < capacity) {
			const auto& info = image.info;
			auto&       note = notes[count];
			note.address         = info.data.address;
			note.size            = info.data.size;
			note.width           = info.extent.width;
			note.height          = info.extent.height;
			note.bytes_per_block = info.bytes_per_block;
			note.format          = static_cast<uint32_t>(info.guest_format);
			note.tile_mode       = static_cast<uint32_t>(info.tile_mode);
			note.levels          = info.resources.levels;
			note.layers          = info.resources.layers;
			note.gpu_modified    = image.IsGpuModified();
			note.buffer_modified = image.IsBufferModified();
			note.cpu_dirty       = image.IsCpuDirty();
			note.tracked         = image.IsTracked();
			note.safe            = image.SafeToDownload();
			note.render_target   = image.usage.render_target;
			note.depth           = info.IsDepth();
		}
		count++;
	});
	return count;
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto       page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			owner.MarkCpuDirty();
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, owner);
		}
	}
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	return FindMeta(address) != nullptr;
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       metadata = FindMeta(address);
	if (metadata == nullptr || slice >= metadata->clear_mask.size()) {
		return false;
	}
	return metadata->clear_mask.test(slice);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       metadata = FindMeta(address);
	if (metadata == nullptr) {
		return false;
	}
	metadata->clear_mask.set();
	return true;
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       metadata = FindMeta(address);
	if (metadata == nullptr || slice >= metadata->clear_mask.size()) {
		return false;
	}
	metadata->clear_mask.set(slice, is_clear);
	return true;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	ForgetMetaMemo();
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		if (DiagImageLoss() && owner->IsGpuModified()) {
			ReportImageLoss("unmap-drops-gpu-image", owner->info, true, owner->IsBufferModified(),
			                owner->IsCpuDirty());
		}
		FreeImage(id);
	}
}

// Dead aliases (2026-12-07, on by default since runs 4k-7..4k-10; KYTY_TEX_GC_ALIAS=0 turns it off,
// KYTY_TEX_GC_ALIAS=1,<age>,<recheck>,<checks> tunes it): a GPU-written image that nothing used for
// <age> collector ticks (default 3), whose whole guest range is covered by images that took a GPU
// write (render target, storage, not a copy) after its own last write, holds no live contents: the
// newer writes own those bytes. It is freed without the download the
// collector otherwise needs first, and which it only does under memory pressure. UFC 6 at native
// 4K: dynamic resolution re-creates the frame-graph targets at each resolution step over the same
// guest memory, and every step left a generation of written targets behind (censuses: 13-16.5 GB
// of images unused for 2-16 ticks, VRAM near the budget, GPU stalled at ~100% use and ~115 W,
// menus at 2-25 FPS). An image found not covered waits <recheck> ticks (default 32) before the
// next check; at most <checks> coverage checks run per tick (default 64).
TextureCache::DeadAliasStats TextureCache::CollectDeadAliases(uint64_t tick) {
	static const std::array<uint64_t, 4> config = [] {
		std::array<uint64_t, 4> v {1, 3, 32, 64};
		if (const char* e = std::getenv("KYTY_TEX_GC_ALIAS"); e != nullptr) {
			std::sscanf(e, "%llu%*c%llu%*c%llu%*c%llu", reinterpret_cast<unsigned long long*>(&v[0]),
			            reinterpret_cast<unsigned long long*>(&v[1]),
			            reinterpret_cast<unsigned long long*>(&v[2]),
			            reinterpret_cast<unsigned long long*>(&v[3]));
			std::printf("tex-gc: dead-alias collection %s, age %llu, recheck %llu, checks %llu\n",
			            v[0] != 0 ? "on" : "off", static_cast<unsigned long long>(v[1]),
			            static_cast<unsigned long long>(v[2]), static_cast<unsigned long long>(v[3]));
		}
		return v;
	}();
	DeadAliasStats stats;
	const uint64_t age = std::max<uint64_t>(config[1], 1);
	if (config[0] == 0 || tick < age) {
		return stats;
	}
	std::vector<ImageId> candidates;
	m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
	std::vector<std::pair<uint64_t, uint64_t>> cover;
	for (const auto id: candidates) {
		if (stats.checks >= config[3]) {
			break;
		}
		auto* owner = m_slot_images.try_get(id);
		if (owner == nullptr || !owner->registered || owner->depth_id ||
		    !owner->stencil_ids.empty() || owner->info.HasStencil() || !owner->SafeToDownload() ||
		    owner->binding.is_bound || owner->binding.is_target ||
		    owner->heap_refs.load(std::memory_order_relaxed) != 0u ||
		    owner->tick_accessed_last + age > tick ||
		    (owner->alias_check_tick != 0 && owner->alias_check_tick + config[2] > tick)) {
			continue;
		}
		owner->alias_check_tick = tick;
		stats.checks++;
		const uint64_t begin = owner->info.data.address;
		const uint64_t end   = owner->info.data.End();
		const uint64_t seq   = owner->gpu_write_seq;
		cover.clear();
		ForEachImageInRegion(begin, end - begin, [&](ImageId other_id, Image& other) {
			if (other_id != id && other.registered && other.gpu_write_seq > seq) {
				cover.emplace_back(std::max(begin, other.info.data.address),
				                   std::min(end, other.info.data.End()));
			}
		});
		std::sort(cover.begin(), cover.end());
		uint64_t covered = begin;
		for (const auto& [from, to]: cover) {
			if (from > covered) {
				break;
			}
			covered = std::max(covered, to);
		}
		if (covered < end) {
			continue;
		}
		stats.freed++;
		stats.bytes += owner->info.data.size;
		FreeImage(id);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	return stats;
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	// KYTY_VMA_HEAP_STATS=1 (diagnostic, 2026-12-07): once a second, "tex-gc:" with the device
	// usage the collector saw, its thresholds, and the evictions since the previous line. GC ticks
	// run on the GPU thread only.
	static struct {
		uint64_t                              ticks         = 0;
		uint64_t                              pressured     = 0;
		uint64_t                              critical      = 0;
		uint64_t                              evicted       = 0;
		uint64_t                              evicted_bytes = 0;
		uint64_t                              downloaded    = 0;
		uint64_t                              alias_checks  = 0;
		uint64_t                              alias_freed   = 0;
		uint64_t                              alias_bytes   = 0;
		std::chrono::steady_clock::time_point last {};
	} gc_stats;
	static const bool gc_trace = [] {
		const auto* setting = std::getenv("KYTY_VMA_HEAP_STATS");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	if (gc_trace) {
		gc_stats.ticks++;
		gc_stats.pressured += m_total_used_memory >= m_pressure_gc_memory ? 1 : 0;
		gc_stats.critical += m_total_used_memory >= m_critical_gc_memory ? 1 : 0;
		const auto now = std::chrono::steady_clock::now();
		if (now - gc_stats.last >= std::chrono::seconds(1)) {
			const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			                         std::chrono::system_clock::now().time_since_epoch())
			                         .count();
			std::printf("tex-gc: unix_ms=%lld used=%llu trigger=%llu pressure=%llu critical=%llu "
			            "ticks=%llu pressured_ticks=%llu critical_ticks=%llu evicted=%llu "
			            "evicted_bytes=%llu downloaded=%llu alias_checks=%llu alias_freed=%llu "
			            "alias_bytes=%llu\n",
			            static_cast<long long>(unix_ms),
			            static_cast<unsigned long long>(m_total_used_memory),
			            static_cast<unsigned long long>(m_trigger_gc_memory),
			            static_cast<unsigned long long>(m_pressure_gc_memory),
			            static_cast<unsigned long long>(m_critical_gc_memory),
			            static_cast<unsigned long long>(gc_stats.ticks),
			            static_cast<unsigned long long>(gc_stats.pressured),
			            static_cast<unsigned long long>(gc_stats.critical),
			            static_cast<unsigned long long>(gc_stats.evicted),
			            static_cast<unsigned long long>(gc_stats.evicted_bytes),
			            static_cast<unsigned long long>(gc_stats.downloaded),
			            static_cast<unsigned long long>(gc_stats.alias_checks),
			            static_cast<unsigned long long>(gc_stats.alias_freed),
			            static_cast<unsigned long long>(gc_stats.alias_bytes));
			// Image census (same switch): every 5 s above the trigger, registered images by ticks since
			// their last use, GPU writes, render-target use, heap residency and aliasing (guest range
			// overlaps another registered image: frame-graph transients share guest memory, native
			// images do not), then the 12 largest native shape/format groups. Bytes = VMA sizes.
			static std::chrono::steady_clock::time_point last_census {};
			if (m_total_used_memory >= m_trigger_gc_memory &&
			    now - last_census >= std::chrono::seconds(5)) {
				last_census = now;
				struct Entry {
					uint64_t   address = 0, end = 0, bytes = 0, age = 0;
					bool       gpu = false, rt = false, heap = false;
					vk::Format format = vk::Format::eUndefined;
					uint32_t   w = 0, h = 0, d = 0, layers = 0, levels = 0, samples = 0;
				};
				std::vector<Entry> entries;
				m_slot_images.ForEach([&](ImageId, const Image& image) {
					if (!image.registered || image.backing.allocation == nullptr) {
						return;
					}
					VmaAllocationInfo allocation {};
					vmaGetAllocationInfo(m_graphics.allocator, image.backing.allocation, &allocation);
					entries.push_back({image.info.data.address, image.info.data.End(), allocation.size,
					                   m_gc_tick - std::min(m_gc_tick, image.tick_accessed_last),
					                   image.IsGpuModified(), image.usage.render_target,
					                   image.heap_refs.load(std::memory_order_relaxed) != 0u,
					                   image.backing.format, image.backing.extent.width,
					                   image.backing.extent.height, image.backing.extent.depth,
					                   image.backing.layers, image.backing.mip_levels,
					                   image.backing.samples});
				});
				std::sort(entries.begin(), entries.end(),
				          [](const Entry& a, const Entry& b) { return a.address < b.address; });
				uint64_t total = 0, recent = 0, mid = 0, old = 0, gpu = 0, rt = 0, heap = 0, alias = 0,
				         alias_n = 0, max_end = 0;
				using GroupKey = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
				                            uint32_t>;
				// count, bytes, used in the last tick, GPU-modified, aliased
				std::map<GroupKey, std::array<uint64_t, 5>> groups;
				for (size_t i = 0; i < entries.size(); ++i) {
					const auto& e       = entries[i];
					const bool  aliased = e.address < max_end ||
					                     (i + 1 < entries.size() && entries[i + 1].address < e.end);
					max_end = std::max(max_end, e.end);
					total += e.bytes;
					(e.age <= 1 ? recent : e.age <= 16 ? mid : old) += e.bytes;
					gpu += e.gpu ? e.bytes : 0;
					rt += e.rt ? e.bytes : 0;
					heap += e.heap ? e.bytes : 0;
					if (aliased) {
						alias += e.bytes;
						alias_n++;
					}
					auto& g = groups[{e.w, e.h, e.d, e.layers, e.levels, static_cast<uint32_t>(e.format),
					                  e.samples}];
					g[0]++;
					g[1] += e.bytes;
					g[2] += e.age <= 1 ? 1 : 0;
					g[3] += e.gpu ? 1 : 0;
					g[4] += aliased ? 1 : 0;
				}
				std::printf("tex-census: unix_ms=%lld images=%zu bytes=%llu age0_1=%llu age2_16=%llu "
				            "age17p=%llu gpu=%llu rt=%llu heap=%llu alias=%llu alias_n=%llu\n",
				            static_cast<long long>(unix_ms), entries.size(),
				            static_cast<unsigned long long>(total),
				            static_cast<unsigned long long>(recent),
				            static_cast<unsigned long long>(mid), static_cast<unsigned long long>(old),
				            static_cast<unsigned long long>(gpu), static_cast<unsigned long long>(rt),
				            static_cast<unsigned long long>(heap),
				            static_cast<unsigned long long>(alias),
				            static_cast<unsigned long long>(alias_n));
				std::vector<std::pair<uint64_t, const std::pair<const GroupKey, std::array<uint64_t, 5>>*>>
				    top;
				top.reserve(groups.size());
				for (const auto& group: groups) {
					top.emplace_back(group.second[1], &group);
				}
				std::sort(top.begin(), top.end(),
				          [](const auto& a, const auto& b) { return a.first > b.first; });
				for (size_t i = 0; i < std::min<size_t>(top.size(), 12); ++i) {
					const auto& [key, g] = *top[i].second;
					const auto [w, h, d, layers, levels, format, samples] = key;
					std::printf("tex-census-group: unix_ms=%lld %ux%ux%u l%u m%u s%u %s n=%llu bytes=%llu "
					            "recent=%llu gpu=%llu alias=%llu\n",
					            static_cast<long long>(unix_ms), w, h, d, layers, levels, samples,
					            vk::to_string(static_cast<vk::Format>(format)).c_str(),
					            static_cast<unsigned long long>(g[0]),
					            static_cast<unsigned long long>(g[1]),
					            static_cast<unsigned long long>(g[2]),
					            static_cast<unsigned long long>(g[3]),
					            static_cast<unsigned long long>(g[4]));
				}
			}
			std::fflush(stdout);
			const auto keep_last = now;
			gc_stats             = {};
			gc_stats.last        = keep_last;
		}
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	{
		const auto dead = CollectDeadAliases(tick);
		gc_stats.alias_checks += dead.checks;
		gc_stats.alias_freed += dead.freed;
		gc_stats.alias_bytes += dead.bytes;
	}
	const auto collect = [&](bool allow_aggressive) {
		bool     pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool     aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		// KYTY_TEX_GC=<age>,<pressured age>,<critical age>,<critical deletions> (2026-11-21, experiment):
		// GC ages in GC ticks. The defaults keep LONGER-unused images under pressure (16/80/160).
		static const std::array<uint64_t, 4> gc = [] {
			// Defaults since 2026-11-21 (were 16/80/160/40): under pressure evict sooner, not later; at 4K
			// the old ages let VRAM fill to the budget (driver paging, 1-6 FPS menus).
			std::array<uint64_t, 4> v {16, 8, 4, 200};
			if (const char* e = std::getenv("KYTY_TEX_GC"); e != nullptr) {
				std::sscanf(e, "%llu%*c%llu%*c%llu%*c%llu", reinterpret_cast<unsigned long long*>(&v[0]),
				            reinterpret_cast<unsigned long long*>(&v[1]),
				            reinterpret_cast<unsigned long long*>(&v[2]),
				            reinterpret_cast<unsigned long long*>(&v[3]));
			}
			return v;
		}();
		uint64_t age        = gc[0];
		size_t   deletions  = 10;
		if (aggressive) {
			age       = gc[2];
			deletions = static_cast<size_t>(gc[3]);
		} else if (pressured) {
			age       = gc[1];
			deletions = 20;
		}
		age = std::min(age, tick);
		std::vector<ImageId> candidates;
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			// An edge write means the guest reused the memory: free the image without download.
			MarkDirtyIfEdgesModified(*owner);
			if (owner->SafeToDownload() &&
			    (!pressured || owner->info.HasStencil() || !DownloadImageMemory(id))) {
				continue;
			}
			--deletions;
			gc_stats.evicted++;
			gc_stats.evicted_bytes += owner->info.data.size;
			gc_stats.downloaded += owner->SafeToDownload() ? 1 : 0;
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

bool TextureCache::DownloadQueuedImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
	}
	m_download_images.clear();
	return downloaded;
}

} // namespace Libs::Graphics
