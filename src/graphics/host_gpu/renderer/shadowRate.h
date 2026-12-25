#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADOWRATE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADOWRATE_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstdint>
#include <span>

namespace Libs::Graphics {

class CommandBuffer;
class Image;
class RenderContext;
struct DrawRenderState;
struct DrawTargets;
struct PreparedBindings;
struct RenderDepthInfo;

// KYTY_SHADOW_RATE (2026-12-24, combat-60 package "shadow"; off unless set): a shadow atlas at a
// reduced update rate. UFC 6 renders ~1,300 of its ~3,300 draws per frame into one 8192x8192 D16
// atlas (12 views: 1024x1024 tiles of local lights, 2048x2048 cascades), after clearing the whole
// atlas with one HTILE fill. With a rate n a view is rendered every n-th atlas frame; on the other
// frames its draws return before the draw state is built (no program lookup, no SRT walk) and the
// title's whole clear spares its rectangle, so the atlas keeps what the view last rendered.
//
//   KYTY_SHADOW_RATE=<n>          2 .. 8: a view is rendered every n-th frame. The views are
//                                 staggered so that about 1/n of the atlas draws run in every
//                                 frame. 1, 0 or unset: off.
//   KYTY_SHADOW_RATE_CASCADE=<n>  1 .. 8: the rate of the large views (at least a quarter of the
//                                 atlas wide or high; UFC 6: the 2048 cascades). Unset: the same.
//   KYTY_SHADOW_RATE=ab           rate 2 (and the cascade rate, if given) only while AbSwitch bit
//                                 40 is set (DEFER_GUEST_COPIES, which no code reads; it is also
//                                 the carrier of KYTY_ORDERED_SERIAL=ab: do not combine the two).
//   KYTY_SHADOW_RATE=census       skips nothing; prints one "shadow-census:" line per flip with
//                                 the atlas, its clears, its consumers and every view, and for
//                                 every view whether its inputs are those of the flip before
//                                 (the signature below); every 10 s a table per view.
//   KYTY_SHADOW_RATE_LINES=1      line draws count as confined to their viewport (see below);
//                                 unset or 0: a view with line draws is rendered at the full rate.
//   KYTY_SHADOW_CENSUS_SIG=<MiB>  census: guest bytes hashed per flip at most (default 128; 0: no
//                                 signature).
//   KYTY_SHADOW_CENSUS_TABLE=<s>  census: seconds between two tables (default 10).
//   KYTY_SHADOW_TIME=1            measures the command processor's time in draw packets, apart for
//                                 draws on the atlas, atlas draws that were dropped and all other
//                                 draws (see DrawTimer). On in the census unless it is 0; with a
//                                 rate or ab only when it is 1; never without KYTY_SHADOW_RATE.
//
// The atlas is found by properties, not by title. A draw is a view draw when it has no colour
// output, tests and writes depth without stencil or depth bounds, is no clear, copy or resolve and
// has a single non-mesh vertex stage without a viewport-index output (so the host uses viewport
// 0). A depth target without stencil, single-sampled, one layer, with HTILE, that takes view draws
// into two different rectangles, each at most half the target wide and high, is the atlas; one is
// tracked at a time. Its frames ("epochs") are delimited by the title's whole-HTILE clears
// (TextureCache::ClearMeta).
//
// The rectangle of a view draw is what the host can rasterize of it:
//  - the host scissor (screen, window, generic and, if enabled, viewport scissor and clip
//    rectangles: calc_final_scissor), and
//  - inside it, when the guest clips (PA_CL_CLIP_CNTL.CLIP_DISABLE = 0), the rectangle of host
//    viewport 0 rounded outwards. Vulkan clips every primitive to the clip volume, whose x and y
//    faces map onto the viewport rectangle, and a filled triangle produces a fragment only where
//    a pixel centre lies inside the clipped polygon: nothing outside the viewport rectangle. The
//    guest's guard-band, hardware-screen-offset and VTE registers do not reach the host viewport
//    (UpdateGraphicsDynamicState uses the scales and offsets only), so this holds whatever they
//    are. With CLIP_DISABLE = 1 the host viewport is 16384 wide and only the scissor counts.
// Filled triangles (lists, strips, fans; PA_SU_SC_MODE_CNTL polygon mode fill) are therefore
// confined to scissor and viewport. A line may deviate from the ideal line by one pixel (Vulkan,
// "Basic Line Segment Rasterization", non-strict lines; the host line width is always 1), so a
// line draw whose scissor is larger than its viewport is not provably confined; points, rectangle
// lists and polygon modes other than fill are not either. Such a draw is never dropped, and every
// view it can reach (lines: its own rectangle and one pixel around it; the others: the scissor) is
// rendered in that atlas frame and the next, i.e. at the full rate while such draws keep coming.
// KYTY_SHADOW_RATE_LINES=1 takes lines for confined instead (an assumption about the host, which
// the isolated case measures). A view draw whose rectangle is not a tile belongs to no view: it is
// rendered and pins the views under it the same way.
//
// A view is skipped only when Common::ShadowRate::ViewCache says so (rendered in full into the same
// rectangle with the same viewport and depth compare within the last n - 1 epochs, drawn in the
// previous epoch, no hold: the three epochs after a layout change, a failed proof or a foreign
// write are rendered in full) and the persistence proof holds: the image in the atlas's slot is the
// same image (Image::serial), nothing but the tracked draws wrote it (Image::content_serial for
// uploads, copies and resolves; Image::gpu_write_seq for every other GPU write acquisition) and
// it is neither CPU-dirty nor buffer-modified. A draw of a skipped view still runs when its
// programs are not known to be free of buffer and image writes, or while a guest occlusion query
// is open. Anything else that draws into the atlas resets the cache.
//
// The census signature of a view (census only): per view and flip, hashes over the ordered list of
// its draws, in components so that a difference names its cause:
//   D  programs (module ids and guest hashes), primitive type, draw arguments
//   S  host pipeline, viewport, scissor, depth test/write/compare, cull, front face, depth bias
//   U  the user-data registers the programs read as values
//   F  the scalars the programs read from their resource tables (the walker's flattened SRT)
//   B  the bytes of every buffer range bound to the stages (constants, structured buffers)
//   V  sizes, strides and bytes of the vertex ranges, the index range and indirect records
//   I  the bound images (identity, upload and GPU-write marks of the texture cache) and samplers
//   G  an input range the buffer cache holds as GPU-written was written again since the view last
//      used it (its guest bytes are stale and are not read)
//   X  unknown: a range was not hashed (over 16 MiB, over the per-flip limit, or not readable
//      through the backing of guest memory), or a program reads guest memory through addresses
//      it computes
// Addresses are left out of every component (ring-allocated constants move every frame), also the
// user-data and table words the program info marks as base addresses; sizes and contents are in.
// Bytes are read through the backing, so a protected page costs no fault.
// Not seen: the pixels of bound images (they are judged by the texture cache's marks: image
// identity, upload count, GPU-write count, dirty bits), which images a bindless program picks
// from an image heap (counted as sig_heap_draws), and a GPU write the buffer cache did not record.
//
// Off: one predictable branch per draw, per metadata clear and per flip.
namespace ShadowRate {

// -1: KYTY_SHADOW_RATE not read yet. Constant-initialized, so Active() costs one load and one
// compare; a function-local static would add a thread-local epoch check to every call (see
// common/abSwitch.h).
inline std::atomic<int8_t> g_active {-1};

// Reads the switch and stores g_active.
[[nodiscard]] bool ReadActive() noexcept;

[[nodiscard]] inline bool Active() noexcept {
	const auto active = g_active.load(std::memory_order_relaxed);
	if (active >= 0) [[likely]] {
		return active != 0;
	}
	return ReadActive();
}

// KYTY_SHADOW_TIME, as g_active.
inline std::atomic<int8_t> g_timing {-1};
[[nodiscard]] bool ReadTiming() noexcept;

[[nodiscard]] inline bool Timing() noexcept {
	const auto timing = g_timing.load(std::memory_order_relaxed);
	if (timing >= 0) [[likely]] {
		return timing != 0;
	}
	return ReadTiming();
}

// The time stamp counter when a draw packet's handling begins / the end of that handling: the
// packet's time goes to the class its draw turned out to have (its depth target is the tracked
// atlas, it was dropped by SkipDraw, or neither), and the time since the previous draw packet
// returned goes to the same class as its "pre" time (the register writes that set the draw up)
// unless NoteCpBoundary was called in between.
[[nodiscard]] uint64_t BeginDrawTime() noexcept;
void EndDrawTime(uint64_t begin) noexcept;
// Something that is neither a draw nor a register write ran on the command processor.
void NoteCpBoundary() noexcept;

// Around the handling of one draw packet on the command-processor thread. Off: one predictable
// branch.
class DrawTimer {
public:
	DrawTimer() noexcept: m_begin(Timing() ? BeginDrawTime() : 0) {}
	~DrawTimer() {
		if (m_begin != 0) [[unlikely]] {
			EndDrawTime(m_begin);
		}
	}
	DrawTimer(const DrawTimer&)            = delete;
	DrawTimer& operator=(const DrawTimer&) = delete;

private:
	uint64_t m_begin;
};

// Around work the renderer does for this switch outside the hooks below (a draw's census inputs):
// KYTY_SHADOW_TIME reports it with the hooks' own time, so that a draw's time without this
// switch is its time minus that.
class HookScope {
public:
	HookScope() noexcept;
	~HookScope();
	HookScope(const HookScope&)            = delete;
	HookScope& operator=(const HookScope&) = delete;

private:
	bool m_on;
};

// RenderExecutor::DrawIndex / DrawAuto, before the draw state is built: true if the draw belongs
// to a view that keeps its content in this epoch and is dropped.
[[nodiscard]] bool SkipDraw(const CommandBuffer& buffer, RenderContext& context);

// Census only: what a draw reads besides the bindings of its programs.
struct DrawInputs {
	struct Range {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint32_t stride  = 0;
	};
	static constexpr uint32_t MaxVertexRanges = 32;

	const void* pipeline        = nullptr; // identity of the host pipeline
	bool        indexed         = false;
	uint32_t    index_count     = 0;
	uint32_t    instance_count  = 0;
	uint32_t    first_instance  = 0;
	int32_t     vertex_offset   = 0;
	uint32_t    index_element   = 0;
	uint64_t    index_host_hash = 0; // indices the emulator expanded itself
	Range       index;
	Range       indirect; // GPU-read draw records; stride is the record stride
	uint32_t    indirect_count  = 0;
	uint32_t    vertex_count    = 0;
	Range       vertex[MaxVertexRanges];
};

// Whether BeforeAcquire wants DrawInputs (the census with the signature on).
[[nodiscard]] bool WantsInputs() noexcept;
[[nodiscard]] uint64_t HashHostBytes(const void* data, uint64_t size) noexcept;

// ExecutePreparedDraw, with programs, targets and bindings resolved and before the targets are
// acquired: learns the atlas, its views and the programs, and counts the atlas's consumers.
void BeforeAcquire(const CommandBuffer& buffer, RenderContext& context,
                   const DrawRenderState& state, const DrawTargets& targets,
                   std::span<PreparedBindings* const> stages, bool mesh,
                   const DrawInputs* inputs = nullptr);

// AcquireRenderTargets consumes a pending whole HTILE clear of `depth`: true if rectangle clears
// after BeginRendering replace the load clear of the depth aspect.
[[nodiscard]] bool TakeWholeClear(const RenderDepthInfo& depth, const Image& image);

// Whether the draw being recorded has rectangle clears to record.
[[nodiscard]] bool ClearsPending() noexcept;
// After BeginRendering of that draw: records them.
void RecordClears(vk::CommandBuffer command);

// The draw was recorded.
void AfterDraw(RenderContext& context, const DrawTargets& targets);

// TextureCache::ClearMeta set the clear state of the metadata at `address` (any thread that
// holds the cache lock; only notes it).
void NoteMetaClear(uint64_t address) noexcept;

// A recorded dispatch (census: dispatches that bind the atlas).
void NoteDispatch(const PreparedBindings& bindings);

// A guest flip.
void NoteFlip();

// Totals since the start, for the tests and the logs.
struct Totals {
	bool     tracked          = false; // an atlas is tracked
	uint32_t hold             = 0;     // epochs still rendered in full
	uint64_t epochs           = 0;     // atlas frames begun
	uint64_t views            = 0;     // views with a draw, summed over closed epochs
	uint64_t views_skipped    = 0;     // of those, views all of whose draws were dropped
	uint64_t draws_skipped    = 0;
	uint64_t clears_converted = 0;
	uint64_t fallback_layout  = 0;
	uint64_t fallback_persist = 0;
	uint64_t fallback_foreign = 0;
	uint64_t fallback_program = 0;
	uint64_t fallback_other   = 0;
	uint64_t views_pinned     = 0; // views rendered because a draw that is not confined reached them
	uint64_t unattributed     = 0; // view draws whose rectangle is not a tile
	uint64_t unconfined       = 0; // view draws not provably inside their view's rectangle
	uint64_t sig_compared     = 0; // census: view signatures compared with the flip before
	uint64_t sig_same         = 0; // census: of those, the same
	uint64_t sig_bytes_changed = 0; // census: of those, with other buffer, vertex or index bytes
	uint64_t sig_bytes         = 0; // census: guest bytes hashed
	// KYTY_SHADOW_TIME, over closed flips: timed draw packets by class, the command processor's
	// time in the atlas ones, of which in this switch's hooks, and packets with a "pre" time.
	uint64_t cp_atlas_draws   = 0;
	uint64_t cp_dropped_draws = 0;
	uint64_t cp_other_draws   = 0;
	uint64_t cp_atlas_ns      = 0;
	uint64_t cp_atlas_hook_ns = 0;
	uint64_t cp_pre_draws     = 0;
};
[[nodiscard]] Totals GetTotals() noexcept;

} // namespace ShadowRate

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADOWRATE_H_
