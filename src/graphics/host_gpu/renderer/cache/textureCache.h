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
	// The image in a slot, untouched, or nullptr when the slot is free. Freed slots are reused:
	// compare Image::serial (KYTY_SHADOW_RATE's persistence proof).
	[[nodiscard]] const Image* PeekImage(ImageId id) const noexcept {
		return m_slot_images.try_get(id);
	}
	void MarkGpuWritten(ImageId id);
	// Materialize a stencil association as R8 storage; keep its native depth owner coherent.
	void MaterializeStencilStorage(ImageId id, const ImageDesc& desc);
	void FinishStencilStorage(ImageId id);

	// KYTY_DIAG_META_CLEAR: the image a buffer fill was diverted to.
	struct ImageClearNote {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint32_t width = 0, height = 0, depth = 0, levels = 0, layers = 0;
		uint32_t format = 0; // vk::Format of the native image
		uint32_t aspect = 0; // vk::ImageAspectFlags cleared
	};
	// `note`, when given, describes the cleared image (only when the result is true).
	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear, ImageClearNote* note = nullptr);
	void               InvalidateMemory(uint64_t address, uint64_t size);
	// Images marked. `source`: what wrote (GpuSource*; KYTY_REFRESH_SKIP's alias class reads it).
	uint32_t           InvalidateMemoryFromGPU(uint64_t address, uint64_t size,
	                                           uint8_t source = GpuSourceOther);
	static constexpr uint8_t GpuSourceBinding     = 1; // A written shader buffer binding,
	static constexpr uint8_t GpuSourceUniformFill = 2; // of a proven uniform buffer fill program.
	static constexpr uint8_t GpuSourceFill        = 4; // BufferCache::FillBuffer
	static constexpr uint8_t GpuSourceCopy        = 8; // BufferCache::CopyBuffer
	static constexpr uint8_t GpuSourceOther       = 16;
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
	// KYTY_DIAG_META_CLEAR / KYTY_META_CLEAR_GUARD: the metadata entry registered at `address`.
	struct MetaNote {
		bool              found = false;
		ImageMetadataKind kind  = ImageMetadataKind::None;
		uint64_t          size  = 0; // largest metadata range bound for the surface; 0: unknown
		uint64_t          slice = 0; // metadata of one array slice of that surface; 0: unknown
		uint64_t          depth_address = 0; // guest depth surface of the last bind
		uint32_t          width = 0, height = 0, layers = 0;
		uint32_t          format      = 0;     // vk::Format of that depth image
		bool              owner_live  = false; // the native owner is still registered there
		bool              pending     = false; // a clear is pending on some slice
	};
	[[nodiscard]] MetaNote DescribeMeta(uint64_t address);
	// KYTY_META_CLEAR_GUARD=1: drops the entry; true when one was registered.
	bool EraseMeta(uint64_t address);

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
		// KYTY_DIAG_META_CLEAR / KYTY_META_CLEAR_GUARD: the largest metadata range bound for the
		// surface (0: unknown) and the depth image of the last bind. Nothing else reads these.
		uint64_t          size   = 0;
		// KYTY_META_CLEAR_GUARD=4: the metadata of one array slice, the smallest bound for the
		// surface (0: unknown).
		uint64_t          slice  = 0;
		ImageMetadataKind kind   = ImageMetadataKind::None;
		uint32_t          width = 0, height = 0, layers = 0;
		uint32_t          format = 0;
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

	// trace_source: FrameTrace::TextureSource of the TextureDownloadBegin/End records.
	[[nodiscard]] bool DownloadImageMemory(ImageId id, uint8_t trace_source = 0);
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

	// KYTY_STALE_REFRESH=census[,<examples per outcome>] (2026-12-23; design, review and notes in
	// handoff/2026-12-23/fix-designs/stale-refresh; this is the census step only). Unset:
	// m_stale_refresh is Off, m_stale_census is null, and every statement of the feature sits
	// behind a test of m_stale_refresh. Census: at the first refresh of a never-filled image it
	// counts the acquisition path, and for a new colour target it evaluates the skip predicate P
	// and counts the outcome. It changes no decision: nothing is skipped, cleared or verified, and
	// the refresh runs as before. Everything here is used with m_lock held.
	enum class StaleRefresh : uint8_t { Off, Census };
	// Who asked for the refresh.
	enum class StalePath : uint8_t {
		Other,           // No scope: FindImage internals.
		ColorTarget,     // FindRenderTarget.
		ColorTargetMeta, // MaterializeColorClear (DCC/CMASK clear expansion) for a render target.
		MetaExpand,      // MaterializeColorClear for another binding.
		Storage,         // FindTexture, storage binding.
		Texture,         // FindTexture, sampled.
		Depth,           // FindDepthTarget, with its stencil plane.
		Update,          // UpdateImage: image heap, depth-target copies, the swapchain.
		PartialClear,    // ClearImage of a part of the image.
		CopySource,      // RefreshCopySource.
		Expand,          // ExpandImage's new image.
		Overlap,         // ResolveDepthOverlap.
		Count
	};
	// The outcome of P, in evaluation order. Hit: P holds (the design's skip would be allowed).
	enum class StaleRule : uint8_t {
		Hit,
		Ineligible,   // Rule 1: not a plain single-sample 2D colour image.
		Readback,     // Review D6: TrackImageDownload queues the image for a guest download.
		NoOwner,      // Rule 2: no accepted owner over the range.
		NoTwin,       // Rule 3: owners, but no DRS twin among them.
		Uncovered,    // Rule 4: the owners leave bytes of the range uncovered.
		ExportNewer,  // An image over the range whose pixels were copied out is as new as the owners.
		WriteUnknown, // Rule 5: the write history cannot rule a newer buffer write out.
		WriteNewer,   // Rule 5: a buffer write at or after the owners' tick intersects the range.
		WriteMerge,   // Rule 5: only buffer-merge copies do.
		Count
	};
	// Why an image over the range is not an owner (rule 2), in test order.
	enum class StaleFlaw : uint8_t {
		None,
		StencilPlane,
		BufferModified, // Also after InvalidateMemoryFromGPU: a GPU buffer write at its base.
		CpuDirty,
		NotGpuWritten,
		Exported, // Review D1: downloaded or image-to-buffer synchronized since its last write.
		CopyOnly, // No GPU write acquisition of its own (gpu_write_tick 0).
		Untracked,
		QueuedDownload,
		Count
	};
	struct StaleVerdict {
		StaleRule   rule   = StaleRule::Ineligible;
		const char* detail = ""; // The test of the rule that failed (a literal), "" when none.
		uint32_t    owners       = 0; // Accepted owners over the range.
		uint32_t    cover_owners = 0; // The newest of them that were needed to cover it (D2).
		uint64_t    min_tick     = 0; // gpu_write_tick of the oldest of those: rule 5's tick.
		// The accepted DRS twin with the newest write; without one, the newest image of a twin's
		// shape that rule 2 rejected (twin_flaw says why).
		bool      twin_found    = false;
		bool      twin_accepted = false;
		bool      same_pitch    = false; // Review D7/D8: its rows line up with the new image's.
		StaleFlaw twin_flaw     = StaleFlaw::None;
		uint32_t  twin_width    = 0;
		uint32_t  twin_height   = 0;
		uint32_t  twin_pitch    = 0;
		uint64_t  twin_tick     = 0;
		// Rule 5's answer when it was asked: BufferCache::GpuWriteSince and what the census
		// derives from it.
		uint8_t     write_state     = 0; // BufferCache::GpuWriteSince::State.
		bool        write_pending   = false;
		bool        write_exact     = false;
		bool        write_at_base   = false; // The write starts at the image's base address.
		bool        write_covers    = false; // The write covers the whole image.
		bool        write_same_tick = false; // Its tick equals min_tick: not strictly newer.
		uint64_t    write_begin     = 0;
		uint64_t    write_end       = 0;
		uint64_t    write_tick      = 0;
		const char* write_site      = "";
	};
	struct StaleCount {
		uint64_t n     = 0;
		uint64_t bytes = 0; // Guest bytes (ImageInfo::data.size), as the tex_refresh_* columns.
		void     Add(uint64_t size) noexcept {
			n++;
			bytes += size;
		}
	};
	struct StaleSite {
		const char* site = nullptr;
		StaleCount  count;
	};
	struct StaleTotals {
		// First refreshes of never-filled images by path.
		std::array<StaleCount, static_cast<size_t>(StalePath::Count)> path {};
		// The colour-target ones by P's outcome. [0]: CPU-dirty only, [1]: buffer-modified (the
		// class of perf.csv tex_refresh_gpu_mb).
		std::array<std::array<StaleCount, static_cast<size_t>(StaleRule::Count)>, 2> rule {};
		// Hits whose twin has the new image's pitch (review D8), by the same class.
		std::array<StaleCount, 2> hit_same_pitch {};
		// NoOwner and NoTwin by the flaw of the newest shape twin; None: no such image registered.
		std::array<StaleCount, static_cast<size_t>(StaleFlaw::Count)> twin_flaw {};
		// WriteNewer by what the newest write is (review D7).
		StaleCount newer_at_base;
		StaleCount newer_covers;
		StaleCount newer_same_tick;
		StaleCount newer_pending;
		// WriteNewer by BufferWriteOrigin::site; the last slot collects the overflow.
		std::array<StaleSite, 12> newer_site {};
	};
	struct StaleCensus {
		StaleTotals  second; // Since the last printed line.
		StaleTotals  total;  // Since the start; tests read it.
		StaleVerdict last;   // The last colour-target verdict; tests read it.
		uint64_t     last_serial       = 0; // Image::serial of that image.
		uint32_t     examples_per_rule = 0;
		std::array<uint32_t, static_cast<size_t>(StaleRule::Count)> examples {};
		std::unordered_set<uint64_t>                                 examples_seen;
		int64_t window_start_ns = 0; // steady_clock: when the mode was enabled, then the last line.
	};
	StaleRefresh m_stale_refresh = StaleRefresh::Off;
	StalePath    m_stale_path    = StalePath::Other;
	std::unique_ptr<StaleCensus> m_stale_census;
	// Names the path of the refreshes made while it lives. Does nothing while the mode is off.
	class StalePathScope {
	public:
		StalePathScope(TextureCache& cache, StalePath path) noexcept
		    : m_cache(cache), m_previous(cache.m_stale_path) {
			if (cache.m_path_scopes) [[unlikely]] {
				cache.m_stale_path = path;
			}
		}
		~StalePathScope() {
			if (m_cache.m_path_scopes) [[unlikely]] {
				m_cache.m_stale_path = m_previous;
			}
		}
		StalePathScope(const StalePathScope&)            = delete;
		StalePathScope& operator=(const StalePathScope&) = delete;

	private:
		TextureCache& m_cache;
		StalePath     m_previous;
	};
	// Turns the census on: the constructor with KYTY_STALE_REFRESH=census, and tests. Call it
	// before the first GPU buffer write (see BufferCache::EnableGpuWriteHistory).
	void EnableStaleCensus(uint32_t examples_per_rule);
	// TrackImageDownload's test without its effect (keep the two in step).
	[[nodiscard]] bool WouldTrackImageDownload(const Image& image) const;
	// Rule 2 for one image over the new image's range; None: an accepted owner.
	[[nodiscard]] StaleFlaw StaleOwnerFlaw(ImageId id, const Image& image) const;
	// P for a never-filled image about to be refreshed. Reads only.
	[[nodiscard]] StaleVerdict EvaluateStaleRefresh(ImageId id);
	// InitializeImage is about to fill the never-filled image `id` from guest data.
	void CensusFirstUse(ImageId id, bool from_gpu);
	// Prints the "stale-refresh:" line of the window that ended (`force`: whatever its length).
	void PrintStaleCensus(bool force);
	// A census is on (KYTY_STALE_REFRESH or KYTY_REFRESH_CENSUS): StalePathScope keeps m_stale_path.
	bool m_path_scopes = false;

	// KYTY_REFRESH_CENSUS=1[,<window seconds>[,<examples per row>]] (2026-12-24; design and result
	// in handoff/2026-12-23/combat-60/pkg-gpu). For every refresh of an image from guest data
	// (InitializeImage's upload) it records the image, the bytes, who asks for it (path, shader,
	// access) and, for a refresh after GPU buffer writes, what the write ring holds about the
	// writes into the image's range since the image's previous refresh: their kind, writer, hull
	// and union. Per window it prints the rows with their rates per flip. It changes no decision:
	// every refresh runs as without it. Unset: m_refresh_census is null and refresh_census_on is
	// false; the feature then costs two tests of the pointer per refresh, one read of the flag per
	// RebindImages and per RebindBuffers call (and a test of the copy per image binding) and one
	// per flip, and nothing else: RecordGpuWrite's test is the one KYTY_STALE_REFRESH had.
	// Everything here is used with m_lock held.
	enum class RefreshKind : uint8_t {
		Cpu,          // After guest CPU writes: no write ring to ask.
		First,        // The image's first refresh the census sees: no previous refresh to count from.
		Lost,         // More writes since the previous refresh than the ring holds.
		None,         // No write into the range in the ring, although the image was marked.
		DownloadOnly, // Only image downloads (bytes an image already held).
		Fill1,        // One fill that covers the whole image.
		Fill,         // Fills only, otherwise.
		Bind1,        // One written shader binding.
		Bind,         // Written shader bindings only.
		Copy,         // Copies only.
		Mixed,
		Count,
	};
	struct RefreshRowKey {
		uint64_t   address     = 0;
		uint32_t   width       = 0;
		uint32_t   height      = 0;
		uint32_t   depth       = 0;
		uint32_t   layers      = 0;
		vk::Format format      = vk::Format::eUndefined;
		bool       tiled       = false;
		bool       from_gpu    = false;
		uint8_t    kind        = 0;    // RefreshKind
		uint8_t    path        = 0;    // StalePath: who asked for the image.
		uint8_t    user_stage  = 0xff; // RefreshUser
		uint8_t    user_access = 0;
		uint64_t   user_shader = 0;
		// The newest content write: the shader of a written binding (else 0); a fill's value or a
		// copy's source address; and, when that shader is a proven uniform buffer fill, its words
		// and value (words 0: it is not).
		uint64_t writer     = 0;
		uint64_t input      = 0;
		uint32_t fill_words = 0;
		uint32_t fill_value = 0;
		// Build 3: the draw that asks, on the color target paths (RefreshDraw* bits; 0: no draw
		// was noted, or another path).
		uint8_t  draw       = 0;
		auto     operator<=>(const RefreshRowKey&) const = default;
	};
	struct RefreshRow {
		uint64_t n             = 0;
		uint64_t bytes         = 0; // Guest bytes (ImageInfo::data.size), as tex_refresh_*_mb.
		uint64_t hull_bytes    = 0; // Sums over the events with content writes.
		uint64_t union_bytes   = 0;
		uint64_t min_hull      = UINT64_MAX;
		uint64_t max_hull      = 0;
		uint64_t writes        = 0; // Content writes.
		uint64_t downloads     = 0;
		uint64_t merges        = 0;
		uint64_t whole         = 0; // Events whose content writes cover the whole image.
		uint64_t image_written = 0; // Events where the image was GPU-written since its previous refresh.
		uint64_t image_copied  = 0; // ... or took other content (upload, copy, resolve).
		uint64_t approximate   = 0; // Events with more than 64 content writes (union = hull).
		uint64_t flips_since   = 0; // Sum of the flips since the image's previous refresh.
		uint64_t write_size    = 0; // The newest content write's size, of the row's last event.
		uint32_t other_images  = 0; // Largest number of other registered images over the range,
		uint32_t same_base     = 0; // and of those that start at the image's address.
	};
	// One refresh; the last one is kept for the example line and for tests.
	struct RefreshEvent {
		RefreshRowKey key;
		uint64_t      serial        = 0;
		uint64_t      size          = 0;
		uint64_t      flip          = 0;
		uint64_t      hull_lo       = 0; // Guest addresses; hull_hi 0: no content write.
		uint64_t      hull_hi       = 0;
		uint64_t      union_bytes   = 0;
		uint64_t      write_size    = 0;
		uint64_t      flips_since   = 0;
		uint32_t      content       = 0;
		uint32_t      fills         = 0;
		uint32_t      bindings      = 0;
		uint32_t      copies        = 0;
		uint32_t      others        = 0;
		uint32_t      downloads     = 0;
		uint32_t      merges        = 0;
		uint32_t      other_images  = 0;
		uint32_t      same_base     = 0;
		bool          first         = false;
		bool          lost          = false;
		bool          approximate   = false;
		bool          whole         = false;
		bool          image_written = false;
		bool          image_copied  = false;
	};
	// Taken when a refresh is complete: where the next one of the same image counts from.
	struct RefreshStamp {
		uint64_t write_total    = 0; // BufferCache::GpuWriteTotal()
		uint64_t gpu_write_seq  = 0;
		uint64_t content_serial = 0;
		uint64_t flip           = 0;
	};
	struct RefreshCensus {
		static constexpr size_t MaxRows   = 4096; // Per window; further keys join one overflow row.
		static constexpr size_t MaxImages = 16384;
		uint32_t window_seconds  = 5;
		uint32_t examples        = 2;
		int64_t  window_start_ns = 0; // steady_clock
		uint64_t window_flip     = 0; // `flips` when the window began.
		uint64_t flips           = 0; // Since the census began.
		uint64_t events          = 0;
		uint64_t gpu_bytes       = 0;
		uint64_t cpu_bytes       = 0;
		uint64_t lines           = 0; // Windows printed.
		std::map<RefreshRowKey, RefreshRow>              rows;  // The window's.
		std::map<RefreshRowKey, RefreshRow>              total; // Since the census began; tests read it.
		std::map<RefreshRowKey, uint32_t>                examples_printed;
		// Build 3: rows of images of ExampleLargeBytes and more count their examples here, and
		// again from zero every ExampleEpochFlips flips, so that the keys of the many small
		// images of the first minutes cannot use up the examples of a later phase's large rows
		// (rcs1: all 4,549 example lines were printed before the fight).
		static constexpr uint64_t ExampleLargeBytes = 1u << 20;
		static constexpr uint64_t ExampleEpochFlips = 3600;
		std::map<RefreshRowKey, uint32_t>                examples_large;
		uint64_t                                         examples_epoch = 0;
		std::unordered_map<uint64_t, RefreshStamp>       images; // By Image::serial.
		RefreshEvent                                     last;
	};
	std::unique_ptr<RefreshCensus> m_refresh_census;
	// Turns the census on: the constructor with the variable, and tests.
	void EnableRefreshCensus(uint32_t window_seconds, uint32_t examples);
	// InitializeImage is about to refresh `id` from guest data / has done so.
	void CensusRefresh(ImageId id, bool from_gpu);
	void CensusRefreshDone(const Image& image);
	// Prints the "refresh-census" lines of the window that ended (`force`: whatever its length).
	void PrintRefreshCensus(bool force);

public:
	// KYTY_REFRESH_CENSUS: the shader whose image bindings are being prepared and how it uses the
	// image being looked up (RenderExecutor::RebindImages). Written only while refresh_census_on;
	// empty for every other lookup (draw targets, the image heap, internal copies).
	struct RefreshUser {
		uint64_t shader = 0;    // CompiledShaderInfo::shader_hash, 0: none.
		uint8_t  stage  = 0xff; // ShaderType, 0xff: none.
		uint8_t  access = 0;    // RefreshRead | RefreshWritten of the image resource.
	};
	static constexpr uint8_t  RefreshRead    = 1;
	static constexpr uint8_t  RefreshWritten = 2;
	// KYTY_REFRESH_CENSUS, build 3: the draw whose bindings and targets are being acquired
	// (RenderExecutor::ExecutePreparedDraw), for the refreshes on the color target paths: what
	// decides whether the draw stores every texel of a target without reading it. Written only
	// while refresh_census_on.
	struct RefreshDraw {
		bool     set        = false;
		bool     rect_list  = false;
		bool     kill       = false; // The pixel shader can discard.
		bool     depth_test = false;
		bool     stencil    = false;
		uint8_t  blend      = 0; // A bit per target slot with blending enabled.
		uint8_t  prim       = 0;
		uint32_t mask       = 0; // CB_TARGET_MASK: four write bits per slot.
		uint32_t count      = 0; // Vertices or indices,
		uint32_t instances  = 0;
		uint64_t vs         = 0;
		uint64_t ps         = 0; // 0: no pixel shader.
		int32_t  scissor[4] = {}; // Left, top, right, bottom: the final scissor of viewport 0.
		float    viewport[4] = {}; // The same of viewport 0's rectangle.
	};
	static constexpr uint8_t RefreshDrawKnown   = 1;
	static constexpr uint8_t RefreshDrawBlend   = 2;  // Blending is on for a slot it writes.
	static constexpr uint8_t RefreshDrawKill    = 4;
	static constexpr uint8_t RefreshDrawTest    = 8;  // Depth or stencil test.
	static constexpr uint8_t RefreshDrawScissor = 16; // The scissor holds the whole image.
	static constexpr uint8_t RefreshDrawRect    = 32; // One rectangle-list primitive.
	static constexpr uint8_t RefreshDrawMasked  = 64; // A slot it writes has a partial mask.
	static RefreshDraw        refresh_draw; // Defined below the class.
	static inline bool        refresh_census_on = false;
	static RefreshUser        refresh_user; // Defined below the class.
	[[nodiscard]] static bool RefreshCensusActive() noexcept { return refresh_census_on; }
	// A guest flip (CommandProcessor). Counts it and prints the window that ended.
	void NoteRefreshCensusFlip();

	// KYTY_REFRESH_SKIP=0|1|verify|ab[,alias] (2026-12-24, default off; design, proof and what a
	// run must show in handoff/2026-12-23/combat-60/pkg-gpu, RESULT.md part 3 and READY-3.txt).
	// InitializeImage leaves out the upload of an image from guest bytes for
	//   cover  (exact, always part of the switch): the image is the one a compute program stores
	//          whole before anything can read it. RenderExecutor names it with m_cover_hint for
	//          the one FindTexture call of that binding: the module is a proven cover form
	//          (refreshSkip.h), the dispatch is direct, in whole groups, is not left out, and
	//          none of its other bindings overlaps the image's guest range.
	//   alias  (NOT exact, only with ",alias": a picture trial): the image was rendered into
	//          since its last upload, only shader buffer bindings (no fill, no copy, no proven
	//          uniform fill) wrote its guest range since, the guest CPU did not, and the one who
	//          asks is about to write it: as a color target, as a color target with compression
	//          metadata, or as a storage image the program only writes. The title reuses the
	//          memory of such targets for compute buffers within a frame; what the upload would
	//          put into the image is another pass's buffer data.
	// 1: skip. ab: skip only while AbSwitch bit 4 (PARTIAL_IMAGE_WRITES) is set; that bit's own
	// reader is off in this mode. verify: skip nothing of cover; of its events the first
	// `verify_first` and then every `verify_every`-th are uploaded as always, then cleared to
	// alpha 0 before the dispatch and read back after it: a texel whose alpha is still 0 was not
	// stored (rskip_verify_bad). With ",alias", verify clears each alias event to a loud color in
	// place of the upload, so a reader of texels the writer leaves alone shows in the picture.
	// Unset or 0: m_refresh_skip.mode is Off and refresh_skip_on false; the cost is one test of
	// the mode per upload, one read of the flag per direct dispatch and per RebindImages call, and
	// two stores per upload and per GPU-side marking of an image.
	enum class RefreshSkipMode : uint8_t { Off, On, Verify, Ab };
	enum class RefreshSkipClass : uint8_t { None, Cover, AliasTarget, AliasMeta, AliasStorage };
	struct CoverHint {
		ImageId  image;
		uint32_t width     = 0; // Texels the dispatch stores from the origin of level 0.
		uint32_t height    = 0;
		bool     alpha_one = false;
	};
	static inline bool    refresh_skip_on = false;
	// The source of the written buffer bindings being prepared (RenderExecutor::RebindBuffers).
	static inline uint8_t binding_source  = GpuSourceBinding;
	// After the dispatch that an event sampled by verify belongs to has been recorded.
	[[nodiscard]] bool RefreshCoverVerifyPending() const noexcept {
		return static_cast<bool>(m_refresh_skip.verify_image);
	}
	void VerifyRefreshCover();

private:
	struct RefreshSkipState {
		RefreshSkipMode mode         = RefreshSkipMode::Off;
		bool            alias        = false;
		uint32_t        verify_first = 64;
		uint32_t        verify_every = 64;
		uint64_t        cover_events = 0;
		bool            poison_next  = false; // InitializeImage: clear after this upload.
		ImageId         verify_image;         // Cleared to alpha 0; the dispatch is next.
		uint32_t        lines        = 0;     // "refresh-skip:" event lines printed.
	};
	RefreshSkipState m_refresh_skip;
	CoverHint        m_cover_hint;
	void EnableRefreshSkip(RefreshSkipMode mode, bool alias, uint32_t verify_first,
	                       uint32_t verify_every);
	// InitializeImage: whether this upload is left out. Counts; in verify it arranges the check.
	[[nodiscard]] bool TryRefreshSkip(ImageId id, Image& image);
	void               PoisonImage(Image& image, bool loud);

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend class ResolveCache;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, Image&);
	friend void BcAlias::Resolve(TextureCache&, ImageId, ImageId);
};

inline TextureCache::RefreshUser TextureCache::refresh_user {};
inline TextureCache::RefreshDraw TextureCache::refresh_draw {};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
