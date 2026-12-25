#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_

#include "common/alignment.h"
#include "common/assert.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <atomic>
#include <compare>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class TileManager;
struct ImageTestAccess;

using ImageId = Common::SlotId;

struct CachedImageView {
	ImageViewInfo info;
	vk::ImageView view = nullptr;
};

struct ImageUsage {
	bool render_target = false;
	bool video_out     = false;
};

struct ImageBinding {
	vk::ImageLayout  attachment_layout = vk::ImageLayout::eUndefined;
	vk::AccessFlags2 attachment_access;
	bool             is_bound      = false;
	bool             is_target     = false;
	bool             needs_rebind  = false;
	bool             force_general = false;
	bool             shader_write  = false;
};

class Image final {
public:
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info);
	~Image();
	KYTY_CLASS_NO_COPY(Image);

	[[nodiscard]] vk::ImageView FindView(const ImageViewInfo& view_info);
	// Also used when a lightweight stencil association first needs native R8 storage.
	void CreateBacking();
	using Barriers = std::vector<vk::ImageMemoryBarrier2>;
	[[nodiscard]] Barriers GetBarriers(vk::ImageLayout                      destination_layout,
	                                   vk::AccessFlags2                     destination_access,
	                                   vk::PipelineStageFlags2              destination_stage,
	                                   std::optional<ImageSubresourceRange> range);
	void Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
	             std::optional<ImageSubresourceRange> range, vk::CommandBuffer command_buffer);
	void Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	            uint64_t size);
	void Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	              uint64_t size);
	// Copies the color or depth aspect, or with stencil=true only the stencil aspect.
	void CopyImage(Image& source, bool stencil = false);
	void Resolve(Image& source, const ImageSubresourceRange& source_range,
	             const ImageSubresourceRange& destination_range);
	void CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler,
	                         bool stencil = false);
	void CopyMip(Image& source, uint32_t mip, uint32_t layer);

	void MarkCpuDirty() {
		m_cpu_dirty       = true;
		m_maybe_cpu_dirty = false;
		HeapChanged();
	}

	[[nodiscard]] bool IsCpuDirty() const { return m_cpu_dirty || m_maybe_cpu_dirty; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const { return m_cpu_dirty; }
	[[nodiscard]] bool IsMaybeCpuDirty() const { return m_maybe_cpu_dirty; }
	void               MarkMaybeCpuDirty() {
		if (!IsCpuDirty()) {
			m_maybe_cpu_hash  = HashGuestEdges();
			m_maybe_cpu_dirty = true;
			HeapChanged();
		}
	}
	void ResolveMaybeCpuHash(uint64_t hash) {
		m_maybe_cpu_dirty = false;
		m_cpu_dirty       = hash != m_maybe_cpu_hash;
	}

	void RefreshComplete() {
		m_cpu_dirty       = false;
		m_maybe_cpu_dirty = false;
	}

	[[nodiscard]] bool IsGpuModified() const noexcept { return m_gpu_modified; }
	void               MarkGpuModified() noexcept {
		m_gpu_modified = true;
		gpu_write_seq  = gpu_write_serials.fetch_add(1u, std::memory_order_relaxed) + 1u;
	}
	// An image-to-image copy hands the source's (older) data over: GPU-written, but it does not take
	// a new gpu_write_seq, so it never counts as a newer write over the source (CollectDeadAliases).
	void MarkGpuModifiedByCopy() noexcept { m_gpu_modified = true; }
	void               ClearGpuModified() noexcept { m_gpu_modified = false; }

	[[nodiscard]] bool IsBufferModified() const noexcept { return m_buffer_modified; }
	void               MarkBufferModified() noexcept {
		m_buffer_modified = true;
		HeapChanged();
	}
	void               ClearBufferModified() noexcept { m_buffer_modified = false; }

	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const noexcept {
		return info.data.address < address + size && address < info.data.End();
	}
	[[nodiscard]] bool SafeToDownload() const noexcept {
		return IsGpuModified() && !IsBufferModified() && !IsCpuDirty();
	}
	[[nodiscard]] bool IsTracked() const noexcept { return track_addr != 0 && track_addr_end != 0; }
	[[nodiscard]] uint64_t AccountedSize() const noexcept {
		return backing.image == nullptr ? 0 : Common::AlignUp(info.data.size, 1024);
	}
	[[nodiscard]] uint64_t HashGuestEdges() const;
	[[nodiscard]] vk::ImageLayout ReadLayout() const noexcept {
		return info.IsDepth() ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
		                      : vk::ImageLayout::eShaderReadOnlyOptimal;
	}
	struct HeapChange {
		GuestRange data;
		uint64_t   serial = 0;
	};

	// Resident image heaps sample an image without rediscovering it until it changes its
	// contents, tracking, identity or layout, which queues a heap change.
	void HeapChanged() const {
		if (heap_refs.load(std::memory_order_relaxed) != 0u) {
			std::scoped_lock lock {heap_mutex};
			heap_changes.push_back({info.data, serial});
		}
	}

	static inline std::mutex              heap_mutex; // After TextureCache::m_lock.
	static inline std::vector<HeapChange> heap_changes;
	static inline std::atomic<uint64_t>   serials {0};

	// Unique per image, unlike ImageId: freed slots are reused.
	const uint64_t   serial = serials.fetch_add(1u, std::memory_order_relaxed) + 1u;
	ImageInfo        info;
	VulkanImage      backing;
	std::vector<CachedImageView> views;
	// Index of the last view FindView returned: a draw binds the same texture with the same view
	// description draw after draw, and the linear scan is over every view of the image.
	size_t last_view_index = SIZE_MAX;
	ImageUsage       usage;
	ImageBinding     binding;
	bool             registered     = false;
	uint64_t         track_addr     = 0;
	uint64_t         track_addr_end = 0;
	// XXH3 of the image's bytes on its untracked head and tail pages; 0 while tracked.
	uint64_t         head_hash      = 0;
	uint64_t         tail_hash      = 0;
	ImageId          depth_id {};
	// A materialized stencil association retains depth_id, but binds its own R8 image.
	bool stencil_storage = false;
	bool stencil_storage_pending = false;
	// Stencil associations that refer to this depth image.
	std::vector<ImageId> stencil_ids;
	// The current stencil plane's mapping into the depth image, also retained by its association.
	ImageSubresourceRange stencil_subresources;
	uint64_t         tick_accessed_last = 0;
	size_t           lru_id             = 0;
	// The tick of this image's LRU entry, so a repeated touch skips the LRU lookup.
	uint64_t lru_tick = 0;
	// Resident image heap elements that select this image.
	std::atomic<uint32_t> heap_refs {0};
	// Order of the latest GPU write acquisition (render target, storage binding, stencil plane):
	// every MarkGpuModified takes the next value of gpu_write_serials; copies do not (see
	// MarkGpuModifiedByCopy). The texture collector frees a
	// GPU-written image without a download when images written after it cover its guest range
	// (TextureCache::CollectDeadAliases); alias_check_tick limits how often it checks one image.
	static inline std::atomic<uint64_t> gpu_write_serials {0};
	uint64_t                            gpu_write_seq    = 0;
	uint64_t                            alias_check_tick = 0;
	// Counts the writes that take no gpu_write_seq: uploads from guest memory, image copies and
	// resolves into this image. With gpu_write_seq it tells whether anything wrote the image
	// since a known point (KYTY_SHADOW_RATE's persistence proof; nothing else reads it).
	uint64_t content_serial = 0;
	// KYTY_REFRESH_SKIP: what wrote the guest range since the image last took its data from it
	// (TextureCache::GpuSource* bits, set by InvalidateMemoryFromGPU), and gpu_write_seq as it
	// was then. Written always; read only by that switch's alias class.
	uint8_t  buffer_sources  = 0;
	uint64_t refresh_gpu_seq = 0;
	// KYTY_STALE_REFRESH (2026-12-23): written by TextureCache only while that mode is on, and
	// read by its census only; with the variable unset they keep these values and nothing reads
	// them. gpu_write_tick: scheduler tick of the last GPU write acquisition (CommitGpuWrite); 0
	// when there was none, or when the image last received its data by an image copy (the copy
	// hands older data over, see MarkGpuModifiedByCopy). fresh: no content has arrived by any path
	// (upload, image copy, clear, GPU write). exported: its pixels were copied out since that
	// write (DownloadImageMemory or BufferCache::SynchronizeBufferFromImage); CommitGpuWrite
	// clears it.
	uint64_t gpu_write_tick = 0;
	bool     fresh          = true;
	bool     exported       = false;

private:
	friend struct ImageTestAccess;

	[[nodiscard]] static uint32_t             CopyRows(uint64_t row_size, uint32_t rows,
	                                                   uint64_t capacity) noexcept;
	[[nodiscard]] static std::pair<uint32_t, uint32_t>
	SanitizeCopyLayers(const Image& source, const Image& destination, uint32_t depth);

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	uint64_t          m_maybe_cpu_hash  = 0;
	bool              m_cpu_dirty       = false;
	bool              m_maybe_cpu_dirty = false;
	bool              m_gpu_modified    = false;
	bool              m_buffer_modified = false;
};

namespace ImageOps {

void                                 Validate(const ImageInfo& info);
[[nodiscard]] Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element);

} // namespace ImageOps

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
