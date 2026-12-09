#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "common/smallVector.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class ResolveCache;
class TextureCache;
struct TextureCacheTestAccess;

namespace BcAlias {
[[nodiscard]] bool Matches(const ImageInfo& requested, const ImageInfo& cached);
[[nodiscard]] bool Publish(TextureCache& cache, Image& image);
void               Resolve(TextureCache& cache, ImageId cached, ImageId merged);
} // namespace BcAlias

class TextureCache {
public:
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		bool          heap = false; // PS5: resolved for a resident image heap.
		// PS5: set by FindImage.
		ResolveStamp stamp;
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache, ResolveCache& resolve_cache);
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	[[nodiscard]] ImageId FindImage(ImageDesc& desc, bool exact_format = false);
	// Changes whenever an image is registered or unregistered, i.e. whenever FindImage could
	// resolve an unchanged render-target descriptor differently (AbSwitch TARGET_LOOKUP_MEMO).
	[[nodiscard]] uint64_t StructureGeneration() const noexcept { return m_structure_generation; }
	// FindImage's work after the lookup, for an image that an identical earlier lookup returned
	// while StructureGeneration was the same; desc is that lookup's (possibly remapped) descriptor.
	void                  ReuseImage(ImageId id, ImageDesc& desc, uint32_t metadata_base_layer);
	void                  UpdateImage(ImageId id);
	[[nodiscard]] ImageId FindImageFromRange(uint64_t address, uint64_t size,
	                                         bool ensure_valid = true);
	[[nodiscard]] vk::ImageView FindTexture(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] Image&        GetImage(ImageId id) {
        auto& image = m_slot_images[id];
        TouchImage(image);
        return image;
	}
	void MarkGpuWritten(ImageId id);
	// Materialize a stencil association as R8 storage; keep its native depth owner coherent.
	void MaterializeStencilStorage(ImageId id, const ImageDesc& desc);
	void FinishStencilStorage(ImageId id);

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	void               InvalidateMemory(uint64_t address, uint64_t size);
	uint32_t           InvalidateMemoryFromGPU(uint64_t address, uint64_t size); // Images marked.
	// Writes a copy into whole levels of one layer of a GPU-written image straight into it, and
	// returns false for any other copy.
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);
	// An image download still has to write guest memory: reads or writes of the backing store
	// that skip the fault path would race with it.
	[[nodiscard]] bool HasPendingBackingPublish() const {
		return m_pending_publishes.load(std::memory_order_acquire) != 0;
	}
	// The image downloads still to land in guest memory (KYTY_VERIFY_UNMAP_TARGETED).
	[[nodiscard]] uint32_t PendingBackingPublishes() const {
		return m_pending_publishes.load(std::memory_order_acquire);
	}
	// KYTY_COUNT_TRACE: the registered images overlapping a range and their state.
	struct ImageOverlapNote {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint32_t width = 0, height = 0, bytes_per_block = 0, format = 0, tile_mode = 0;
		uint32_t levels = 0, layers = 0;
		bool     gpu_modified = false, buffer_modified = false, cpu_dirty = false;
		bool     tracked = false, safe = false, render_target = false, depth = false;
	};
	// Fills at most `capacity` notes and returns the number of overlapping images.
	uint32_t DescribeImagesInRange(uint64_t address, uint64_t size, ImageOverlapNote* notes,
	                               uint32_t capacity);

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t slice);
	[[nodiscard]] bool ClearMeta(uint64_t address);
	[[nodiscard]] bool TouchMeta(uint64_t address, uint32_t slice, bool is_clear);

	void UnmapMemory(uint64_t address, uint64_t size);
	void ProcessDownloadImages();
	// With storage readback, a GL2 writeback makes GPU-written images visible to the CPU; returns
	// whether a download was recorded.
	[[nodiscard]] bool WriteBackImages();
	// The tick of the latest write-back pending over the range's pages, or 0 when none is.
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size);
	void RunGarbageCollector();

private:
	void DetachStencilStorage(ImageId id);
	void CheckStencilStorageMeta(const Image& owner);
	Buffer& StencilScratch();
	struct MetaDataInfo {
		// PS5 DB_DEPTH_VIEW encodes 13-bit base and last array-slice indices.
		std::bitset<8192> clear_mask;
		// Guest depth surface last bound with this HTile. One surface can use several HTile
		// allocations, such as depth-only and depth-stencil variants.
		uint64_t depth_address = 0;
		ImageId owner; // Native owner; a grown replacement can retain pending HTile clears.
	};

	struct OverlapResult {
		ImageId image;
		int32_t mip   = -1;
		int32_t layer = -1;
	};

	// A recorded image download whose guest pages stay inaccessible until it lands.
	struct WriteBack {
		GuestRange range;
		uint64_t   tick;
	};

	// PS5: guest addresses span 44 bits, so an entry keeps the whole image address.
	struct BucketEntry {
		uint64_t address;
		uint32_t size;
		ImageId  id;

		[[nodiscard]] bool Overlaps(uint64_t addr, size_t size) const noexcept {
			return address < addr + size && addr < address + this->size;
		}
	};

	struct alignas(64) Bucket {
		Common::SmallVector<BucketEntry, 3, uint32_t> entries;
	};
	static_assert(sizeof(Bucket) == 64);

	using ImagePageTable = MultiLevelPageTable<Bucket, 20, 44, 14>;

	// Callers pass a nonempty, valid guest range.
	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		static constexpr bool RETURNS_BOOL =
		    std::is_same_v<std::invoke_result_t<Func, uint64_t>, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	// The walks below iterate the page entries in place: func must not insert, register,
	// unregister or free images. Caller holds m_lock.

	// Calls func once per image overlapping the region, from the first page both share; a func
	// returning true stops the walk.
	template <typename Func>
	void ForEachImageInRegion(uint64_t address, size_t size, Func&& func) {
		static constexpr bool BOOL_BREAK =
		    std::is_same_v<std::invoke_result_t<Func, ImageId, Image&>, bool>;
		ImagePageTable::PageRange pages {};
		if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
			return;
		}
		const uint64_t first_page = address >> ImagePageTable::kPageBits;
		ForEachPage(address, size, [&](uint64_t page) {
			const auto* bucket = m_image_page_table.Find(page);
			if (bucket == nullptr) {
				if constexpr (BOOL_BREAK) {
					return false;
				} else {
					return;
				}
			}
			for (const auto& entry: bucket->entries) {
				const uint64_t base_page = entry.address >> ImagePageTable::kPageBits;
				if (page != std::max(first_page, base_page)) {
					continue;
				}
				if (!entry.Overlaps(address, size)) {
					continue;
				}
				Image& image = m_slot_images[entry.id];
				if constexpr (BOOL_BREAK) {
					if (func(entry.id, image)) {
						return true;
					}
				} else {
					func(entry.id, image);
				}
			}
			if constexpr (BOOL_BREAK) {
				return false;
			}
		});
	}

	// Calls func for each image registered at address.
	template <typename Func>
	void ForEachImageWithAddress(uint64_t address, Func&& func) {
		const auto* bucket = m_image_page_table.Find(address >> ImagePageTable::kPageBits);
		if (bucket == nullptr) {
			return;
		}
		for (const auto& entry: bucket->entries) {
			if (entry.address == address) {
				func(entry.id, m_slot_images[entry.id]);
			}
		}
	}

	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info);
	void                      RegisterImage(ImageId id);
	void                      UnregisterImage(ImageId id);
	void                      DeleteImage(ImageId id);
	void                      FreeImage(ImageId id);
	void                      TouchImage(Image& image);
	void                      TrackImage(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	// Marks the image CPU dirty if the guest wrote to its untracked head or tail page.
	void                      MarkDirtyIfEdgesModified(Image& image);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	void                      TrackImageDownload(ImageId id, Image& image);
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);

	uint64_t m_structure_generation = 1;
	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, BindingType binding,
	                                           ImageId cached, ImageId merged, bool exact_format);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
	                                                ImageId cached);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source);
	void                        RefreshImage(ImageId id);
	void MaterializeColorClear(ImageId id, const ImageDesc& desc, uint32_t metadata_base_layer);
	void InitializeImage(ImageId id);
	[[nodiscard]] bool CanDownload(const Image& image) const;
	void               UploadImage(Image& image, Buffer& source, uint64_t source_offset);
	void               DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                                 uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	void CommitGpuWrite(Image& image);
	// Caller holds m_lock. Volume layer ranges select depth slices.
	void ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear);
	// Caller holds m_lock and ends rendering. Begins rendering `layers` layers of one color mip
	// through a `format` view, clearing them or, when `clear` is null, loading them; returns the
	// render area.
	vk::Rect2D BeginColorRendering(Image& image, vk::Format format, uint32_t level, uint32_t layer,
	                               uint32_t layers, const vk::ClearValue* clear,
	                               vk::CommandBuffer command);
	void       RefreshCopySource(ImageId id);
	[[nodiscard]] bool    CopyD16(Image& destination, Image& source);
	void                  CopyImage(ImageId destination, ImageId source);
	void                  CopyStencil(ImageId destination, ImageId source);
	// The depth image's stencil plane record covering exactly range, or none.
	[[nodiscard]] ImageId FindStencilPlane(const Image& depth, GuestRange range) const;
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer);
	void ValidateImageDesc(const ImageDesc& desc) const;

	[[nodiscard]] bool DownloadImageMemory(ImageId id);
	[[nodiscard]] bool DownloadQueuedImages();
	// Frees GPU-written images whose contents are dead (see the definition); under m_lock.
	struct DeadAliasStats {
		uint64_t checks = 0;
		uint64_t freed  = 0;
		uint64_t bytes  = 0;
	};
	DeadAliasStats CollectDeadAliases(uint64_t tick);

	GraphicContext&           m_graphics;
	CommandScheduler&         m_scheduler;
	TrackingSpinLock          m_lock;
	std::atomic<uint32_t>     m_pending_publishes {0};
	PageManager&              m_page_manager;
	BlitHelper                m_blit_helper;
	TileManager               m_tiler;
	BufferCache&              m_buffer_cache;
	ResolveCache&             m_resolve_cache;
	std::unique_ptr<Buffer>   m_stencil_scratch;
	Common::SlotVector<Image> m_slot_images;
	ImagePageTable            m_image_page_table;
	// Registered images per start address (AbSwitch IMAGE_START_INDEX): FindImageFromRange and
	// InvalidateMemoryFromGPU only care about images that start at the bound address. A bit per
	// hashed start bucket answers most lookups, which miss, without touching the map.
	static constexpr uint32_t     START_BUCKET_BITS = 16;
	[[nodiscard]] static uint32_t StartBucket(uint64_t address) {
		return static_cast<uint32_t>(((address >> 8u) * 0x9E3779B97F4A7C15ull) >>
		                             (64u - START_BUCKET_BITS));
	}
	[[nodiscard]] bool MayStartAt(uint64_t address) const {
		const auto bucket = StartBucket(address);
		return ((m_start_bucket_bits[bucket / 64u] >> (bucket % 64u)) & 1u) != 0;
	}
	std::unordered_map<uint64_t, uint32_t> m_image_starts;
	std::vector<uint32_t> m_start_bucket_counts = std::vector<uint32_t>(1u << START_BUCKET_BITS);
	std::array<uint64_t, (1u << START_BUCKET_BITS) / 64u> m_start_bucket_bits {};
	Common::LeastRecentlyUsedCache<ImageId, uint64_t>     m_lru_cache;
	std::unordered_set<ImageId>                           m_download_images;
	std::mutex                                          m_write_back_mutex;
	std::vector<WriteBack>                               m_write_backs;
	std::map<uint64_t, MetaDataInfo>                      m_surface_metas;
	// The last metadata entry looked up: consecutive binds usually name the same HTile/CMASK
	// surface, and a tree walk plus a 1 KiB node per bind showed in the profile. Nodes are stable;
	// every erase drops the memo (ForgetMetaMemo), and it is only used with m_lock held.
	uint64_t                    m_meta_memo_address = 0;
	MetaDataInfo*               m_meta_memo         = nullptr;
	[[nodiscard]] MetaDataInfo* FindMeta(uint64_t address) {
		if (m_meta_memo != nullptr && m_meta_memo_address == address) {
			return m_meta_memo;
		}
		const auto found    = m_surface_metas.find(address);
		m_meta_memo_address = address;
		m_meta_memo         = found == m_surface_metas.end() ? nullptr : &found->second;
		return m_meta_memo;
	}
	void ForgetMetaMemo(uint64_t address) {
		if (m_meta_memo_address == address) {
			m_meta_memo = nullptr;
		}
	}
	void     ForgetMetaMemo() { m_meta_memo = nullptr; }
	uint64_t m_total_used_memory      = 0;
	uint64_t m_trigger_gc_memory      = 0;
	uint64_t m_pressure_gc_memory     = 1536ull * 1024 * 1024;
	uint64_t m_critical_gc_memory     = 3ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick                = 0;
	bool     m_readback_linear_images = false;
	bool     m_readback_tiled_images  = false;
	bool     m_readback_storage_images = false;

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend class ResolveCache;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, Image&);
	friend void BcAlias::Resolve(TextureCache&, ImageId, ImageId);
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
