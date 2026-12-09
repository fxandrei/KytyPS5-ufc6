#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {

class RenderContext;

// PS5: checks kept FindImage results and keeps each render target's last resolve.
class ResolveCache {
public:
	explicit ResolveCache(RenderContext& context) noexcept: m_context(context) {}

	// The image set, a stencil plane record or the surface metadata changed.
	void Invalidate() noexcept {
		m_epoch++;
		NoteInvalidate();
	}
	// The stamp of a FindImage whose first loop matched `found` among `candidates` images;
	// multi_ok: several candidates, none a block-compression alias or stencil plane record of the
	// request (render targets only, KYTY_RESOLVE_MULTI).
	[[nodiscard]] ResolveStamp Stamp(const ImageInfo& info, size_t candidates, ImageId found,
	                                 bool multi_ok = false) const;
	// KYTY_RESOLVE_MULTI (2026-12-07, default off until verified): 4K fight, run 4k-11: 96% of the
	// ~1700 color-target lookups per frame missed because FindImage saw more than one image at the
	// target's range, so its result was never kept (FindImage under ResolveRenderColorTarget: 4.2%
	// of the CP thread in run 4k-5). =1 keeps and reuses such results, =ab only while AbSwitch bit
	// 39 is set (RECORD_BINDINGS_PAYLOAD, which no code reads; KYTY_VBLANK_ALT and
	// KYTY_UNMAP_TARGETED must stay unset), =verify keeps them but resolves every lookup in full and
	// counts the reuses that would have named another image ("resolve-multi-verify:").
	enum class MultiMode { Off, On, Ab, Verify };
	[[nodiscard]] static MultiMode GetMultiMode() noexcept;
	// Whether a stamp taken now may use multi_ok, and whether a multi stamp may be reused now.
	[[nodiscard]] static bool MultiStampAllowed() noexcept;
	// KYTY_RESOLVE_MULTI_TEX=1: sampled-texture lookups (TEXTURE_IMAGE_MEMO) take multi stamps too;
	// KYTY_VERIFY_TEXTURE_IMAGE=1 then checks every reuse against FindImage (exits on a mismatch).
	[[nodiscard]] static bool MultiTextures() noexcept;
	[[nodiscard]] static bool MultiReuseAllowed() noexcept;
	// KYTY_RESOLVE_MULTI=verify: the target FindColor would return if multi stamps were reusable
	// (no side effects), and the check of the full lookup's result against it.
	[[nodiscard]] bool PredictMultiColor(uint32_t slot, const HW::RenderTarget& rt,
	                                     bool exact_format, RenderColorInfo& r) const;
	static void        NoteMultiVerify(const RenderColorInfo& predicted, const RenderColorInfo& actual);
	// Whether FindImage, given the same inputs, would find `id` again; if so, accesses it as
	// FindImage does.
	[[nodiscard]] bool Reuse(ImageId id, const ResolveStamp& stamp);

	// The last target resolved from the same arguments, while Reuse holds.
	[[nodiscard]] bool FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                             RenderColorInfo& r);
	void               SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                            const RenderColorInfo& r);
	[[nodiscard]] bool FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
	                             ImageId& id);
	void SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc, ImageId id);

private:
	static void NoteInvalidate() noexcept; // KYTY_VMA_HEAP_STATS=1 counter (resolveCache.cpp)

	struct Color {
		HW::RenderTarget registers {};
		bool             exact_format = false;
		RenderColorInfo  target;
	};
	struct Depth {
		HW::DepthRenderTarget   registers {};
		TextureCache::ImageDesc desc;
		ImageId                 image_id;
	};

	RenderContext&                                  m_context;
	uint64_t                                        m_epoch = 1;
	std::array<Color, RENDER_COLOR_ATTACHMENTS_MAX> m_colors;
	Depth                                           m_depth;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
