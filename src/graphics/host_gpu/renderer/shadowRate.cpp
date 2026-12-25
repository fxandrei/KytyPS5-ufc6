#include "graphics/host_gpu/renderer/shadowRate.h"

#include "common/abSwitch.h"
#include "common/debugCounters.h"
#include "common/shadowRate.h"
#include "common/threadSampler.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <xxhash.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

// See shadowRate.h. Output, all on stdout:
//   shadow-rate: mode= ...                 once, when the mode is read
//   shadow-rate: atlas depth= ...          when an atlas starts to be tracked
//   shadow-rate: fallback reason= ...      a fallback with its cause (at most 8 a second)
//   shadow-rate: t= flips= ...             totals, every 5 s (not in the census)
//   shadow-census: flip= ... | <views>     KYTY_SHADOW_RATE=census, every flip
//   shadow-census-table: / shadow-census-view:  the census, every 10 s: one row per view rectangle
// A census view is "<slot>:<left>,<top>,<width>x<height> d=<draws since the last flip> tri=<of
// those, filled triangles> line=<lines> oth=<other primitives> s=<dropped> k=<8 hex of the view
// key> c=<H: cleared by the whole HTILE clear, P: by rectangle clears, -: not cleared since the
// last flip> sc=<W: the host scissor is the whole atlas, T: it is the view's rectangle, else the
// scissor>[ vp=<viewport 0, when it is not the rectangle>] g=<the signature: '=' the inputs of
// the flip before, '?' no flip before, else the components that differ, see shadowRate.h>[ L:
// large][ N: new][ U: it took draws that are not confined to it, so it runs at the full rate]".
// The rectangle is the host scissor, inside viewport 0 when the guest clips.

namespace Libs::Graphics::ShadowRate {

namespace {

namespace Pure = Common::ShadowRate;
using Common::DebugCounters::Counter;
using Pure::Rect;

using Clock = std::chrono::steady_clock;

// The carrier of KYTY_SHADOW_RATE=ab: a bit that is off by default and that no code reads.
constexpr uint32_t CARRIER_BIT = Common::AbSwitch::DEFER_GUEST_COPIES;
// Flips an atlas frame with kept views may last before the missing clear counts as lost.
constexpr uint32_t STALLED_FLIPS = 3;

constexpr uint64_t Avalanche(uint64_t x) noexcept {
	x ^= x >> 30u;
	x *= 0xbf58476d1ce4e5b9ull;
	x ^= x >> 27u;
	x *= 0x94d049bb133111ebull;
	x ^= x >> 31u;
	return x;
}

constexpr uint64_t Mix(uint64_t hash, uint64_t value) noexcept {
	return Avalanche(hash ^ (value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u)));
}

// KYTY_SHADOW_RATE_LINES=1: line draws count as confined to their viewport rectangle.
bool LinesConfined() {
	const char* value = std::getenv("KYTY_SHADOW_RATE_LINES");
	return value != nullptr && std::strcmp(value, "1") == 0;
}

// KYTY_SHADOW_CENSUS_SIG: guest bytes the census hashes per flip at most; 0: no signature.
uint64_t SignatureBudget() {
	constexpr uint64_t MIB = 1024 * 1024;
	const char* value      = std::getenv("KYTY_SHADOW_CENSUS_SIG");
	if (value == nullptr || value[0] == '\0') {
		return 128 * MIB;
	}
	char*      end   = nullptr;
	const auto count = std::strtoull(value, &end, 10);
	return end == nullptr || *end != '\0' ? 128 * MIB : std::min<uint64_t>(count, 4096) * MIB;
}
// KYTY_SHADOW_CENSUS_TABLE: seconds between two census tables (default 10; 0: every flip).
double TableSeconds() {
	const char* value = std::getenv("KYTY_SHADOW_CENSUS_TABLE");
	if (value == nullptr || value[0] == '\0') {
		return 10.0;
	}
	char*        end     = nullptr;
	const double seconds = std::strtod(value, &end);
	return end == nullptr || *end != '\0' || !(seconds >= 0.0) ? 10.0 : seconds;
}
// KYTY_SHADOW_TIME: on in the census unless it is 0, with a rate or ab only when it is 1.
bool TimingWanted(Pure::Mode mode) {
	const char* value = std::getenv("KYTY_SHADOW_TIME");
	const bool  set   = value != nullptr && value[0] != '\0';
	if (mode == Pure::Mode::Off) {
		return false;
	}
	if (mode == Pure::Mode::Census) {
		return !set || std::strcmp(value, "0") != 0;
	}
	return set && std::strcmp(value, "1") == 0;
}
// A single range above this is not hashed.
constexpr uint64_t SIGNATURE_RANGE_CAP = 16ull * 1024 * 1024;

const Pure::Settings& GetSettings() {
	static const Pure::Settings settings = [] {
		const char* rate    = std::getenv("KYTY_SHADOW_RATE");
		const char* cascade = std::getenv("KYTY_SHADOW_RATE_CASCADE");
		bool        valid   = true;
		const auto  parsed  = Pure::ParseSettings(rate, cascade, &valid);
		if (!valid) {
			std::printf("shadow-rate: mode=off (KYTY_SHADOW_RATE=%s KYTY_SHADOW_RATE_CASCADE=%s is "
			            "not a setting: 2..8, ab or census, and 1..8)\n",
			            rate != nullptr ? rate : "", cascade != nullptr ? cascade : "");
		} else if (parsed.mode != Pure::Mode::Off) {
			std::printf("shadow-rate: mode=%s rate=%u cascade=%u carrier_bit=%u hold_epochs=%u "
			            "lines=%s census_signature_mib=%llu cp_time=%d\n",
			            parsed.mode == Pure::Mode::Census ? "census"
			            : parsed.mode == Pure::Mode::Ab   ? "ab"
			                                              : "fixed",
			            parsed.rate, parsed.cascade, CARRIER_BIT, Pure::HoldEpochs,
			            LinesConfined() ? "confined" : "full-rate",
			            static_cast<unsigned long long>(
			                parsed.mode == Pure::Mode::Census ? SignatureBudget() >> 20u : 0),
			            TimingWanted(parsed.mode) ? 1 : 0);
		}
		std::fflush(stdout);
		return parsed;
	}();
	return settings;
}

enum class Fallback : uint8_t { Layout, Persist, Foreign, Program, Other, Count };

constexpr const char* FallbackName(Fallback reason) noexcept {
	switch (reason) {
		case Fallback::Layout: return "layout";
		case Fallback::Persist: return "persist";
		case Fallback::Foreign: return "foreign";
		case Fallback::Program: return "program";
		default: return "other";
	}
}

constexpr Counter FallbackCounter(Fallback reason) noexcept {
	switch (reason) {
		case Fallback::Layout: return Counter::ShadowFallbackLayout;
		case Fallback::Persist: return Counter::ShadowFallbackPersist;
		case Fallback::Foreign: return Counter::ShadowFallbackForeign;
		case Fallback::Program: return Counter::ShadowFallbackProgram;
		default: return Counter::ShadowFallbackOther;
	}
}

// Why the atlas does not provably hold what the tracked draws left in it.
enum class ProofFail : uint8_t { None, Gone, Serial, Content, GpuWrite, Dirty };

constexpr const char* ProofName(ProofFail fail) noexcept {
	switch (fail) {
		case ProofFail::None: return "ok";
		case ProofFail::Gone: return "image-freed";
		case ProofFail::Serial: return "image-replaced";
		case ProofFail::Content: return "upload-or-copy";
		case ProofFail::GpuWrite: return "other-gpu-write";
		default: return "cpu-or-buffer-dirty";
	}
}

struct Atlas {
	bool     tracked = false;
	// Compared with every draw's depth write address: no register holds this while nothing is tracked.
	uint64_t depth_address = UINT64_MAX;
	uint64_t htile_address = 0;
	uint32_t width         = 0;
	uint32_t height        = 0;
	vk::Format            format = vk::Format::eUndefined;
	HW::DepthRenderTarget regs;
	ImageId               image_id;
	// The persistence proof's marks (see CheckProof).
	uint64_t image_serial   = 0;
	uint64_t content_serial = 0;
	uint64_t gpu_write_seq  = 0;
	uint64_t last_flip      = 0;
};

// What happened since the last flip, for the census line and the totals.
struct FlipCounts {
	uint32_t epochs          = 0;
	uint32_t meta_clears     = 0; // whole HTILE clears the title made
	uint32_t whole_clears    = 0; // applied as a load clear of the whole atlas
	uint32_t converted       = 0; // applied as rectangle clears
	uint32_t clear_draws     = 0; // guest depth-clear draws on the atlas
	uint32_t view_draws      = 0;
	uint32_t readonly_draws  = 0; // depth-tested draws that write nothing
	uint32_t foreign_draws   = 0;
	uint32_t other_targets   = 0; // view-like draws on another target while the atlas is live
	uint32_t texture_draws   = 0; // draws that bind the atlas as a texture
	uint32_t texture_disp    = 0; // dispatches that bind it
	uint32_t late_view_draws = 0; // view draws after the epoch's first consumer
	uint32_t regs_changes    = 0;
	uint32_t unplain_draws   = 0; // view draws whose programs may write memory (never dropped)
	uint32_t query_draws     = 0; // view draws while a guest occlusion query is open (never dropped)
	uint32_t table_full      = 0; // more view rectangles than slots
	uint32_t uncleared_draws = 0; // view draws recorded while the epoch's clear was still pending
	uint32_t unattributed    = 0; // view draws whose rectangle is not a tile (in no view)
	uint32_t unconfined      = 0; // view draws not provably inside their view's rectangle
	uint32_t proof_fails     = 0;
	ProofFail last_fail      = ProofFail::None;
	// The first four different kinds of unattributed draws: rectangle, primitive type,
	// CLIP_DISABLE, and how many.
	struct Unattributed {
		Rect     rect;
		uint32_t prim         = 0;
		bool     clip_disable = false;
		uint32_t count        = 0;
	};
	std::array<Unattributed, 4> unattr {};
};

// The census signature (see shadowRate.h).
enum Component : uint32_t { CompD, CompS, CompU, CompF, CompB, CompV, CompI, CompCount };
constexpr char COMPONENT_NAMES[CompCount + 1] = "DSUFBVI";

struct ViewSig {
	std::array<uint64_t, CompCount> now {};
	std::array<uint64_t, CompCount> prev {};
	bool     has_prev    = false;
	bool     gpu_changed = false; // a GPU-written input range was written again
	uint32_t gpu_ranges  = 0;
	uint32_t unhashed    = 0;
	uint32_t draws       = 0;
};

struct RangeSig {
	uint64_t hash    = 0;
	uint8_t  kind    = 0; // 0: bytes hashed, 1: GPU-written, 2: not hashed
	bool     changed = false;
};

// KYTY_SHADOW_TIME: draw packets of one class and the command processor's ticks in them.
enum TimeClass : uint8_t { TimeOther, TimeAtlas, TimeAtlasDropped, TimeClassCount };

struct DrawTime {
	uint64_t draws     = 0;
	uint64_t ticks     = 0; // entry to return
	uint64_t hook_ticks = 0; // of those, inside this switch's own hooks (the census work)
	uint64_t pre_draws = 0; // draws with a counted time since the previous draw's return
	uint64_t pre_ticks = 0;

	void Add(const DrawTime& other) noexcept {
		draws      += other.draws;
		ticks      += other.ticks;
		hook_ticks += other.hook_ticks;
		pre_draws += other.pre_draws;
		pre_ticks += other.pre_ticks;
	}
};

// One row of the census table: a view rectangle over the life of the tracked atlas.
struct TableRow {
	Rect     rect;
	bool     large      = false;
	uint64_t flips      = 0; // flips with a draw
	uint64_t draws      = 0;
	uint64_t tri        = 0;
	uint64_t line       = 0;
	uint64_t other      = 0;
	uint64_t unconfined = 0; // flips in which it took a draw that is not confined to it
	uint64_t compared   = 0; // flips whose signature had one of the flip before to compare with
	uint64_t same       = 0; // of those, all inputs the same
	uint64_t same_but_gpu = 0; // of those, the same but for a GPU-written range written again
	uint64_t unknown    = 0; // of those, a range was not hashed
	std::array<uint64_t, CompCount> changed {};
	uint64_t gpu_changed = 0;
};

struct State {
	Pure::Settings  settings;
	bool            census = false;
	bool            lines_confined = false;
	uint64_t        sig_budget     = 0; // census: bytes hashed per flip at most; 0: no signature
	double          table_seconds  = 10.0;
	Pure::ViewCache cache;
	Atlas           atlas;
	// A depth target that took a view draw: the atlas once a second rectangle shows up.
	uint64_t candidate_address = 0;
	Rect     candidate_rect;
	uint64_t candidate_flip = 0;
	// The last depth-only target that cannot be an atlas (the scene depth); forgotten at a flip.
	uint64_t rejected_address = 0;
	// Whole clears of the tracked atlas's HTILE not yet turned into an epoch, and its address for
	// NoteMetaClear, which may run under the texture cache's lock.
	std::atomic<uint32_t> meta_clears {0};
	std::atomic<uint64_t> meta_address {0};
	// Guest program pairs (ES, GS, active PS address) -> may be dropped.
	std::unordered_map<uint64_t, bool> programs;
	// Census: the (target, reason) pairs CensusUntracked has printed.
	std::unordered_set<uint64_t> census_notes;
	uint64_t                           programs_generation = 0;
	// The draw being recorded.
	bool  cur_view  = false; // a view draw of the tracked atlas
	bool  cur_proof = false; // the proof held before its targets were acquired
	float cur_clear_value = 0.0f;
	uint32_t                                             cur_rects = 0;
	std::array<Rect, Pure::MaxPieces + Pure::MaxViews> rects {};
	// Per flip, by view slot.
	std::array<uint32_t, Pure::MaxViews> flip_draws {};
	std::array<uint32_t, Pure::MaxViews> flip_skipped {};
	std::array<char, Pure::MaxViews>     flip_clear {};
	std::array<bool, Pure::MaxViews>     flip_new {};
	std::array<Rect, Pure::MaxViews>     flip_viewport {};
	std::array<Rect, Pure::MaxViews>     flip_scissor {};
	std::array<uint32_t, Pure::MaxViews> flip_tri {};
	std::array<uint32_t, Pure::MaxViews> flip_line {};
	std::array<uint32_t, Pure::MaxViews> flip_other {};
	std::array<bool, Pure::MaxViews>     flip_unconfined {};
	// Census: the guest's rasterizer registers at the last view draw (none reaches the host
	// viewport): guard bands (horizontal clip, vertical clip, horizontal discard, vertical
	// discard), viewport scissor enable, window offset, hardware screen offset.
	std::array<float, 4> guest_guard_band {};
	bool                 guest_vport_scissor = false;
	int32_t              guest_window_offset[2] {};
	uint32_t             guest_hw_offset[2] {};
	// Census signature.
	std::array<ViewSig, Pure::MaxViews>              sig {};
	std::array<std::array<char, 12>, Pure::MaxViews> sig_flags {};
	std::unordered_map<uint64_t, RangeSig>           sig_ranges;   // this flip, by range
	std::unordered_map<uint64_t, uint64_t>           sig_gpu_seen; // GPU write total at last use
	uint64_t sig_bytes      = 0; // this flip
	uint64_t sig_ns         = 0;
	uint32_t sig_draws      = 0;
	uint32_t sig_unhashed   = 0;
	uint32_t sig_gpu        = 0;
	uint32_t sig_heap_draws = 0; // draws with an image heap (bindless), which is not followed
	uint32_t sig_opaque     = 0; // draws whose programs read memory by address: not followed
	uint32_t sig_unbacked   = 0; // ranges that could not be read through the backing
	std::vector<uint8_t> sig_scratch;
	// Census table.
	std::map<uint64_t, TableRow> table;
	uint64_t                     table_flips      = 0;
	uint64_t                     table_first_flip = 0;
	Clock::time_point            last_table;
	bool       epoch_consumed = false; // a consumer bound the atlas in this epoch
	uint32_t   stalled_flips  = 0;     // flips since the epoch began while views keep content
	FlipCounts flip_counts;
	uint64_t   flip = 0;
	// Totals for the 5 s line.
	uint64_t total_epochs        = 0;
	uint64_t total_views         = 0;
	uint64_t total_views_skipped = 0;
	uint64_t total_draws         = 0;
	uint64_t total_draws_skipped = 0;
	uint64_t total_converted     = 0;
	uint64_t total_pinned        = 0;
	uint64_t total_unattributed  = 0;
	uint64_t total_unconfined    = 0;
	uint64_t total_sig_compared  = 0;
	uint64_t total_sig_same      = 0;
	uint64_t total_sig_bytes_changed = 0; // compared view signatures whose B or V differed
	uint64_t total_sig_bytes         = 0; // guest bytes hashed
	std::array<uint64_t, static_cast<size_t>(Fallback::Count)> total_fallbacks {};
	// KYTY_SHADOW_TIME. All of it on the command-processor thread of the graphics queue.
	bool      timing           = false;
	TimeClass time_class       = TimeOther; // of the draw packet in progress
	uint64_t  time_last_return = 0;         // TSC when the last draw packet returned; 0: none
	uint64_t  time_pre         = 0;         // of the draw packet in progress
	bool      time_has_pre     = false;
	uint64_t  time_hook        = 0;         // ticks in this switch's hooks since the packet began
	uint32_t  time_hook_depth  = 0;
	uint64_t  time_hook_begin  = 0;
	std::array<DrawTime, TimeClassCount> time_total {};  // since the start
	std::array<DrawTime, TimeClassCount> time_flip {};   // since the last flip
	std::array<DrawTime, TimeClassCount> time_shown {};  // the last closed flip (census line)
	std::array<DrawTime, TimeClassCount> time_report {}; // since the last shadow-cp-time line
	uint64_t          time_report_flips = 0;
	Clock::time_point last_time_report;
	uint64_t          tsc_start = 0; // with tsc_clock: measures the TSC rate
	Clock::time_point tsc_clock;
	double            ns_per_tick = 0.0; // 0: not measured yet
	bool              started = false;
	Clock::time_point start;
	Clock::time_point last_report;
	int64_t           fallback_second = -1;
	uint32_t          fallback_lines  = 0;
};

// Constant-initialized for the same reason as g_active: every hook starts here.
std::atomic<State*> g_state {nullptr};

State& MakeState() {
	auto* made      = new State;
	made->settings  = GetSettings();
	made->census    = made->settings.mode == Pure::Mode::Census;
	made->lines_confined = LinesConfined();
	made->sig_budget     = made->census ? SignatureBudget() : 0;
	made->table_seconds  = TableSeconds();
	made->timing         = TimingWanted(made->settings.mode);
	made->tsc_start      = __rdtsc();
	made->tsc_clock      = Clock::now();
	made->last_time_report = made->tsc_clock;
	State* expected = nullptr;
	if (!g_state.compare_exchange_strong(expected, made)) {
		delete made;
		return *expected;
	}
	return *made;
}

State& GetState() {
	auto* state = g_state.load(std::memory_order_acquire);
	if (state != nullptr) [[likely]] {
		return *state;
	}
	return MakeState();
}

double Seconds(State& s) {
	const auto now = Clock::now();
	if (!s.started) {
		s.started     = true;
		s.start       = now;
		s.last_report = now;
	}
	return std::chrono::duration<double>(now - s.start).count();
}

void CountFallback(State& s, Fallback reason, const char* detail, uint32_t lost = 0) {
	s.total_fallbacks[static_cast<size_t>(reason)]++;
	Common::DebugCounters::Add(FallbackCounter(reason));
	const double t      = Seconds(s);
	const auto   second = static_cast<int64_t>(t);
	if (second != s.fallback_second) {
		s.fallback_second = second;
		s.fallback_lines  = 0;
	}
	if (s.fallback_lines++ < 8) {
		std::printf("shadow-rate: fallback reason=%s detail=%s t=%.2f flip=%llu epoch=%llu "
		            "views_missing_draws=%u\n",
		            FallbackName(reason), detail, t, static_cast<unsigned long long>(s.flip),
		            static_cast<unsigned long long>(s.cache.Epoch()), lost);
		std::fflush(stdout);
	}
}

ProofFail CheckProof(const Atlas& atlas, const Image* image) noexcept {
	if (image == nullptr) {
		return ProofFail::Gone;
	}
	if (image->serial != atlas.image_serial) {
		return ProofFail::Serial;
	}
	if (image->content_serial != atlas.content_serial) {
		return ProofFail::Content;
	}
	if (image->gpu_write_seq != atlas.gpu_write_seq) {
		return ProofFail::GpuWrite;
	}
	if (!image->registered || image->IsCpuDirty() || image->IsBufferModified()) {
		return ProofFail::Dirty;
	}
	return ProofFail::None;
}

void Rebaseline(State& s, const Image* image) noexcept {
	if (image != nullptr) {
		s.atlas.image_serial   = image->serial;
		s.atlas.content_serial = image->content_serial;
		s.atlas.gpu_write_seq  = image->gpu_write_seq;
	}
}

// The proof failed: what the views hold is unknown. Nothing more is skipped, every view is
// forgotten and the marks start again from what the image is now.
void PersistFailure(State& s, ProofFail fail, const Image* image) {
	s.flip_counts.proof_fails++;
	s.flip_counts.last_fail = fail;
	const uint32_t lost     = s.cache.Abort();
	// Only a failure that cancels kept content is a fallback; without skipping it is a note.
	if (!s.census && s.settings.mode != Pure::Mode::Off) {
		CountFallback(s, Fallback::Persist, ProofName(fail), lost);
	}
	s.cache.Reset();
	Rebaseline(s, image);
}

uint32_t ColorOutputMask(const HW::Context& hw) noexcept {
	const auto& sh         = hw.GetShaderRegisters();
	const auto  write_mask = hw.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    mask       = hw.HasObjectPrimitiveIdOutput() ? 1u << 7u : 0;
	if (write_mask == 0) {
		return mask;
	}
	// As PipelineCache::GraphicsProgramsImpl.
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			mask |= 1u << slot;
		}
	}
	return mask;
}

// Clears, copies, decompressions and resolves.
bool SpecialDraw(const HW::Context& hw) noexcept {
	const auto& control = hw.GetRenderControl();
	const auto  mode    = hw.GetColorControl().mode;
	return control.depth_clear_enable || control.stencil_clear_enable ||
	       control.resummarize_enable || control.copy_depth_to_color ||
	       control.copy_stencil_to_color || (mode != 0 && mode != 1);
}

// From the registers alone: a draw that, once its programs are known to be plain, is a view draw.
bool PlainRegisters(const HW::Context& hw, const HW::UserConfig& ucfg) noexcept {
	const auto& dc = hw.GetDepthControl();
	return !SpecialDraw(hw) && dc.z_enable && dc.z_write_enable && !dc.stencil_enable &&
	       !dc.depth_bounds_enable && ucfg.GetPrimType() != Prospero::PrimitiveType::kPatch &&
	       ColorOutputMask(hw) == 0;
}

uint64_t FloatPair(float a, float b) noexcept {
	return (uint64_t {std::bit_cast<uint32_t>(a)} << 32u) | std::bit_cast<uint32_t>(b);
}

enum class Prim : uint8_t { Triangle, Line, Other };

struct Shape {
	Rect     rect;     // the view rectangle: host scissor, inside viewport 0 when the guest clips
	Rect     reach;    // every pixel the host may touch for the draw; rect when `confined`
	Rect     viewport; // viewport 0, rounded outwards; empty when it does not bound the draw
	Rect     scissor;  // the host scissor
	uint64_t key = 0;  // viewport transform and depth compare
	Prim     prim     = Prim::Other;
	bool     confined = false; // provably no fragment outside `rect`
};

// The same for the early and the late hook: registers only. See shadowRate.h for the argument.
Shape ViewOf(const HW::Context& hw, const HW::UserConfig& ucfg, uint32_t width, uint32_t height,
             bool lines_confined) {
	const auto& vp    = hw.GetScreenViewport();
	const auto  sc    = calc_final_scissor(vp, hw.GetScanModeControl(), vk::Extent2D {width, height}, 0);
	const auto& guest = vp.viewports[0];
	const auto& clip  = hw.GetClipControl();
	const auto& mode  = hw.GetModeControl();
	Shape shape;
	shape.scissor = {sc.left, sc.top, sc.right, sc.bottom};
	// As GetDrawTopology and ResolvePolygonMode: filled triangles, lines of width 1, or neither.
	const bool fill = mode.poly_mode == 0 ||
	                  (mode.polymode_front_ptype == 2 && mode.polymode_back_ptype == 2);
	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip: shape.prim = fill ? Prim::Triangle : Prim::Other; break;
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip: shape.prim = Prim::Line; break;
		default: shape.prim = Prim::Other; break;
	}
	// The host viewport (UpdateGraphicsDynamicState): x = xoffset - xscale, width = 2 * xscale,
	// and the same in y, where a negative yscale gives the flipped viewport Vulkan allows. With
	// CLIP_DISABLE it is 16384 wide and bounds nothing.
	const float x0 = guest.xoffset - guest.xscale;
	const float x1 = guest.xoffset + guest.xscale;
	const float y0 = guest.yoffset - std::fabs(guest.yscale);
	const float y1 = guest.yoffset + std::fabs(guest.yscale);
	const bool bounded = !clip.clip_disable && guest.xscale > 0.0f && guest.yscale != 0.0f &&
	                     std::isfinite(x0) && std::isfinite(x1) && std::isfinite(y0) &&
	                     std::isfinite(y1);
	if (bounded) {
		const auto bound = [](float value) {
			return static_cast<int32_t>(std::clamp(value, -65536.0f, 65536.0f));
		};
		shape.viewport = {bound(std::floor(x0)), bound(std::floor(y0)), bound(std::ceil(x1)),
		                  bound(std::ceil(y1))};
		shape.rect     = Pure::Intersect(shape.scissor, shape.viewport);
		if (shape.rect == shape.scissor || shape.prim == Prim::Triangle ||
		    (shape.prim == Prim::Line && lines_confined)) {
			// The scissor alone, or clipping of filled triangles, keeps every fragment inside.
			shape.confined = true;
			shape.reach    = shape.rect;
		} else if (shape.prim == Prim::Line) {
			shape.reach = Pure::Intersect(Pure::Expand(shape.rect, 1), shape.scissor);
		} else {
			shape.reach = shape.scissor;
		}
	} else {
		shape.rect     = shape.scissor;
		shape.reach    = shape.scissor;
		shape.confined = true;
	}
	uint64_t key = Mix(0x736861646f777274ull, FloatPair(guest.xscale, guest.xoffset));
	key          = Mix(key, FloatPair(guest.yscale, guest.yoffset));
	key          = Mix(key, FloatPair(guest.zscale, guest.zoffset));
	shape.key    = Mix(key, hw.GetDepthControl().zfunc | (bounded ? 0x100u : 0u) |
	                            (clip.dx_clip_space ? 0x200u : 0u));
	return shape;
}

uint64_t ProgramKey(const HW::Shader& shaders, bool pixel_active) noexcept {
	const auto& vs = shaders.GetVs();
	return Mix(Mix(vs.es_regs.data_addr, vs.gs_regs.data_addr),
	           pixel_active ? shaders.GetPs().ps_regs.data_addr : 0);
}

// As PipelineCache::GraphicsProgramsImpl, for a draw without colour outputs.
bool PixelActive(const HW::Context& hw, const HW::Shader& shaders) noexcept {
	const auto& sh = hw.GetShaderRegisters();
	const auto& db = sh.db_shader_control;
	return shaders.GetPs().ps_regs.data_addr != 0 &&
	       (db.shader_kill_enable || db.shader_z_export_enable || db.shader_mask_export_enable ||
	        db.shader_dual_export_enable || db.shader_execute_on_noop || sh.AlphaToMask());
}

// Nothing but its attachments can change when the stage runs, whatever is bound to it.
bool WritesNothing(const ShaderStageRuntime& stage) noexcept {
	const auto& program = stage.module->info;
	if (program.has_address_writes) {
		return false;
	}
	for (const auto& buffer: program.info.buffers) {
		if (buffer.written) {
			return false;
		}
	}
	for (const auto& image: program.info.images) {
		if (image.written) {
			return false;
		}
	}
	return true;
}

bool ViewportIndexOutput(const ShaderStageRuntime& stage) noexcept {
	const auto& outputs = stage.module->info.info.outputs;
	return std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
		return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
	});
}

// Whether the programs of this draw are ones a view draw may have and a skipped draw may lose.
bool PlainPrograms(const DrawRenderState& state, bool mesh) noexcept {
	const auto stages = state.VertexStages();
	if (mesh || stages.size() != 1 || !stages[0].stage || ViewportIndexOutput(stages[0].stage) ||
	    !WritesNothing(stages[0].stage)) {
		return false;
	}
	return !state.ps_active || !state.ps_input_info.stage ||
	       WritesNothing(state.ps_input_info.stage);
}

void DropStalePrograms(State& s) {
	const auto generation = ShaderMapGeneration();
	if (s.programs_generation != generation) {
		// Guest shader code was mapped or changed: an address may now name another program.
		s.programs.clear();
		s.programs_generation = generation;
	}
}

enum class Kind : uint8_t { View, ReadOnly, Foreign };

// With programs and targets resolved.
Kind Classify(const CommandBuffer& buffer, const DrawRenderState& state, const DrawTargets& targets,
              const char** why) noexcept {
	const auto& depth = targets.depth;
	const auto& hw    = buffer.GetRegisters();
	*why              = "";
	if (depth.depth_clear_enable || depth.stencil_clear_enable) {
		*why = "clear-draw";
		return Kind::Foreign;
	}
	if (SpecialDraw(hw)) {
		*why = "copy-or-resolve";
		return Kind::Foreign;
	}
	if (!depth.depth_write_enable && !depth.stencil_test_enable) {
		return Kind::ReadOnly;
	}
	if (targets.color_count != 0 || state.mrt_mask != 0) {
		*why = "colour-output";
		return Kind::Foreign;
	}
	if (!depth.depth_test_enable || depth.stencil_test_enable || depth.depth_bounds_test_enable) {
		*why = "depth-state";
		return Kind::Foreign;
	}
	if (buffer.GetUserConfig().GetPrimType() == Prospero::PrimitiveType::kPatch) {
		*why = "tessellation";
		return Kind::Foreign;
	}
	// A mesh, multi-stage or viewport-index program can reach any viewport.
	const auto stages = state.VertexStages();
	if (stages.size() != 1 || !stages[0].stage ||
	    stages[0].stage.module->info.stage == ShaderType::Mesh ||
	    ViewportIndexOutput(stages[0].stage)) {
		*why = "program-shape";
		return Kind::Foreign;
	}
	return Kind::View;
}

bool HasStencilAspect(vk::Format format) noexcept {
	return format == vk::Format::eD16UnormS8Uint || format == vk::Format::eD24UnormS8Uint ||
	       format == vk::Format::eD32SfloatS8Uint || format == vk::Format::eS8Uint;
}

// The properties of an atlas target (those of its draws are Classify's).
bool AtlasTarget(const RenderDepthInfo& depth, const Image& image) noexcept {
	const auto& info = depth.desc.info;
	const auto& view = depth.desc.view_info;
	return info.metadata.kind == ImageMetadataKind::Htile && !info.HasStencil() &&
	       !HasStencilAspect(view.format) && info.samples == 1 && info.resources.layers == 1 &&
	       view.base_layer == 0 && view.layer_count == 1 && view.base_level == 0 &&
	       info.extent.depth == 1 && image.info.data.address == info.data.address &&
	       image.info.extent == info.extent;
}

bool SubRectangle(const Rect& rect, uint32_t width, uint32_t height) noexcept {
	return !rect.Empty() && rect.left >= 0 && rect.top >= 0 && rect.Width() * 2u <= width &&
	       rect.Height() * 2u <= height;
}

bool LargeView(const Rect& rect, const Atlas& atlas) noexcept {
	return rect.Width() * 4u >= atlas.width || rect.Height() * 4u >= atlas.height;
}

void PrintTable(State& s, const char* why);

void Track(State& s, const CommandBuffer& buffer, const RenderDepthInfo& depth, const Image& image) {
	if (s.census) [[unlikely]] {
		PrintTable(s, "the atlas changes");
		s.table.clear();
		s.table_flips      = 0;
		s.table_first_flip = s.flip;
		s.last_table       = Clock::now();
		s.sig              = {};
		s.sig_gpu_seen.clear();
	}
	auto& atlas         = s.atlas;
	atlas               = {};
	atlas.tracked       = true;
	atlas.depth_address = depth.desc.info.data.address;
	atlas.htile_address = depth.desc.info.metadata.range.address;
	atlas.width         = depth.desc.info.extent.width;
	atlas.height        = depth.desc.info.extent.height;
	atlas.format        = depth.desc.view_info.format;
	atlas.image_id      = depth.image_id;
	atlas.last_flip     = s.flip;
	std::memcpy(&atlas.regs, &buffer.GetRegisters().GetDepthRenderTarget(), sizeof(atlas.regs));
	Rebaseline(s, &image);
	s.cache.Reset();
	s.meta_clears.store(0, std::memory_order_relaxed);
	s.meta_address.store(atlas.htile_address, std::memory_order_relaxed);
	s.flip_draws.fill(0);
	s.flip_skipped.fill(0);
	s.flip_clear.fill('-');
	s.flip_new.fill(false);
	s.flip_tri.fill(0);
	s.flip_line.fill(0);
	s.flip_other.fill(0);
	s.flip_unconfined.fill(false);
	std::printf("shadow-rate: atlas depth=0x%llx htile=0x%llx htile_size=0x%llx extent=%ux%u "
	            "format=%s image_serial=%llu flip=%llu t=%.2f\n",
	            static_cast<unsigned long long>(atlas.depth_address),
	            static_cast<unsigned long long>(atlas.htile_address),
	            static_cast<unsigned long long>(depth.desc.info.metadata.range.size), atlas.width,
	            atlas.height, vk::to_string(atlas.format).c_str(),
	            static_cast<unsigned long long>(atlas.image_serial),
	            static_cast<unsigned long long>(s.flip), Seconds(s));
	std::fflush(stdout);
}

void Untrack(State& s) {
	s.atlas = {};
	s.cache.Reset();
	s.meta_address.store(0, std::memory_order_relaxed);
	s.meta_clears.store(0, std::memory_order_relaxed);
	s.candidate_address = 0;
}

// The title cleared the whole atlas since the last epoch began. False: the tracking ended.
bool StartEpoch(State& s, const Image* image) {
	if (s.settings.mode == Pure::Mode::Ab && !Common::AbSwitch::Enabled(CARRIER_BIT)) {
		// The carrier bit went off. The atlas frame that began with it on ended as it began; from
		// this clear on nothing is tracked and the title's clear is the whole clear again.
		Untrack(s);
		return false;
	}
	const uint32_t clears = s.meta_clears.exchange(0, std::memory_order_relaxed);
	s.flip_counts.meta_clears += clears;
	s.stalled_flips = 0;
	// The census has rates of 1; with the carrier bit off the A/B mode tracks nothing at all.
	const uint32_t rate    = s.settings.rate;
	const uint32_t cascade = s.settings.cascade;
	const auto     fail    = CheckProof(s.atlas, image);
	const bool     held    = s.cache.Hold() != 0;
	const auto     stats   = s.cache.BeginEpoch(rate, cascade, fail == ProofFail::None);
	if (fail != ProofFail::None) {
		// After the old epoch closed: no draw of the new one was dropped, so no view misses any.
		PersistFailure(s, fail, image);
	} else if (stats.vanished && !held && !s.census) {
		CountFallback(s, Fallback::Layout, "view-vanished");
	}
	s.flip_counts.epochs++;
	s.epoch_consumed       = false;
	s.total_epochs++;
	s.total_views         += stats.views;
	s.total_pinned        += stats.pinned_views;
	s.total_views_skipped += stats.skipped_views;
	s.total_draws         += stats.draws;
	Common::DebugCounters::Add(Counter::ShadowViews, stats.views);
	Common::DebugCounters::Add(Counter::ShadowViewsSkipped, stats.skipped_views);
	return true;
}

uint32_t SlotOf(const State& s, const Pure::View* view) noexcept {
	return static_cast<uint32_t>(view - s.cache.Views().data());
}

void CountTextureUse(State& s, std::span<PreparedBindings* const> stages) noexcept {
	for (const auto* stage: stages) {
		for (const auto& binding: stage->images) {
			if (binding.image_id == s.atlas.image_id) {
				s.flip_counts.texture_draws++;
				s.epoch_consumed = true;
				return;
			}
		}
	}
}

// Census only: a depth-only target that takes draws through a tile-sized viewport and is not taken
// for an atlas, once per target and reason. Without this a title whose atlas misses one of the
// properties would leave the census silent.
void CensusUntracked(State& s, const char* reason, const CommandBuffer& buffer,
                     const RenderDepthInfo& depth, const Shape& shape) {
	const auto& info = depth.desc.info;
	if (!SubRectangle(shape.viewport, info.extent.width, info.extent.height) &&
	    !SubRectangle(shape.scissor, info.extent.width, info.extent.height)) {
		return;
	}
	uint64_t id = info.data.address;
	for (const char* c = reason; *c != '\0'; c++) {
		id = Mix(id, static_cast<uint8_t>(*c));
	}
	if (s.census_notes.size() >= 24 || !s.census_notes.insert(id).second) {
		return;
	}
	const auto& hw = buffer.GetRegisters();
	std::printf("shadow-census: untracked reason=%s depth=0x%llx extent=%ux%u format=%s htile=%d "
	            "stencil=%d samples=%u layers=%u rect=%d,%d,%ux%u scissor=%d,%d,%ux%u "
	            "viewport=%d,%d,%ux%u clip_disable=%d prim=%u confined=%d flip=%llu t=%.2f\n",
	            reason, static_cast<unsigned long long>(info.data.address), info.extent.width,
	            info.extent.height, vk::to_string(depth.desc.view_info.format).c_str(),
	            info.metadata.kind == ImageMetadataKind::Htile ? 1 : 0, info.HasStencil() ? 1 : 0,
	            static_cast<uint32_t>(info.samples), static_cast<uint32_t>(info.resources.layers),
	            shape.rect.left, shape.rect.top, shape.rect.Width(), shape.rect.Height(),
	            shape.scissor.left, shape.scissor.top, shape.scissor.Width(),
	            shape.scissor.Height(), shape.viewport.left, shape.viewport.top,
	            shape.viewport.Width(), shape.viewport.Height(),
	            hw.GetClipControl().clip_disable ? 1 : 0,
	            static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()), shape.confined ? 1 : 0,
	            static_cast<unsigned long long>(s.flip), Seconds(s));
	std::fflush(stdout);
}

// ---- The census signature -------------------------------------------------------------------

// The signature of one guest range, once per flip: its bytes, or for a range the buffer cache
// holds as GPU-written (whose guest bytes are stale) whether it was written again since it was
// last used. The bytes are read through the backing of guest memory, never through the guest
// address: a page may be protected (a GPU-written buffer, an image write-back on its way), and a
// fault on this thread would wait for work this thread has yet to do.
RangeSig SignRange(State& s, RenderContext& context, uint64_t address, uint64_t size) {
	auto& buffers = context.GetBufferCache();
	const uint64_t id = Mix(address, size);
	if (const auto known = s.sig_ranges.find(id); known != s.sig_ranges.end()) {
		return known->second;
	}
	RangeSig sig;
	if (buffers.IsRegionGpuModified(address, size)) {
		sig.kind             = 1;
		const uint64_t total = buffers.GpuWriteTotal();
		const auto [seen, added] = s.sig_gpu_seen.try_emplace(id, total);
		if (added) {
			sig.changed = true; // first use: not known
		} else {
			bool lost   = false;
			sig.changed = buffers.GpuWritesSince(address, address + size, seen->second, &lost) != 0 || lost;
			seen->second = total;
		}
		s.sig_gpu++;
	} else if (size > SIGNATURE_RANGE_CAP || s.sig_bytes + size > s.sig_budget) {
		sig.kind = 2;
		s.sig_unhashed++;
	} else {
		if (s.sig_scratch.size() < size) {
			s.sig_scratch.resize(size);
		}
		if (LibKernel::Memory::TryReadBacking(address, s.sig_scratch.data(), size)) {
			sig.hash           = XXH3_64bits(s.sig_scratch.data(), size);
			s.sig_bytes       += size;
			s.total_sig_bytes += size;
		} else {
			// Not mapped, or memory without a backing.
			sig.kind = 2;
			s.sig_unhashed++;
			s.sig_unbacked++;
		}
	}
	s.sig_ranges.emplace(id, sig);
	return sig;
}

void FoldRange(State& s, ViewSig& view, Component component, RenderContext& context,
               uint64_t address, uint64_t size) {
	if (address == 0 || size == 0) {
		return;
	}
	const auto sig      = SignRange(s, context, address, size);
	view.now[component] = Mix(view.now[component], size);
	if (sig.kind == 0) {
		view.now[component] = Mix(view.now[component], sig.hash);
	} else if (sig.kind == 1) {
		view.gpu_ranges++;
		view.gpu_changed = view.gpu_changed || sig.changed;
	} else {
		view.unhashed++;
	}
}

uint64_t HashWords(uint64_t hash, const uint32_t* words, size_t count) noexcept {
	hash = Mix(hash, count);
	return count == 0 ? hash : Mix(hash, XXH3_64bits(words, count * sizeof(uint32_t)));
}

// Folds one view draw into the signature of its view.
void AddSignature(State& s, uint32_t slot, const CommandBuffer& buffer, RenderContext& context,
                  const DrawRenderState& state, const DrawTargets& targets,
                  std::span<PreparedBindings* const> stages, const Shape& shape,
                  const DrawInputs& in) {
	const auto t0 = Clock::now();
	auto& view    = s.sig[slot];
	auto& images  = context.GetTextureCache();
	const auto& hw = buffer.GetRegisters();
	view.draws++;

	// D: programs, primitive type, draw arguments.
	uint64_t d = view.now[CompD];
	for (const auto& stage: state.VertexStages()) {
		d = Mix(Mix(d, stage.stage.module->id), stage.stage.module->info.shader_hash);
	}
	if (state.ps_active && state.ps_input_info.stage) {
		const auto* ps = state.ps_input_info.stage.module;
		d              = Mix(Mix(d, ps->id), ps->info.shader_hash);
	}
	d = Mix(d, static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()) |
	               (static_cast<uint32_t>(state.topology) << 8u) | (in.indexed ? 1u << 16u : 0u) |
	               (state.primitive_restart_enable ? 1u << 17u : 0u) |
	               (state.ps_active ? 1u << 18u : 0u));
	d = Mix(d, (uint64_t {in.index_count} << 32u) | in.instance_count);
	d = Mix(d, (uint64_t {in.first_instance} << 32u) | static_cast<uint32_t>(in.vertex_offset));
	d = Mix(d, (uint64_t {in.index_element} << 32u) | in.indirect_count);
	d = Mix(d, in.index_host_hash);
	view.now[CompD] = d;

	// S: what reaches the host pipeline and its dynamic state (UpdateGraphicsDynamicState).
	const auto& mode  = hw.GetModeControl();
	const auto& po    = hw.GetPolyOffset();
	const bool  front = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  back  = mode.poly_offset_back_enable && !mode.cull_back;
	uint64_t    st    = Mix(view.now[CompS], reinterpret_cast<uintptr_t>(in.pipeline));
	st = Mix(st, shape.key);
	st = Mix(st, (uint64_t {static_cast<uint32_t>(shape.scissor.left)} << 32u) |
	                 static_cast<uint32_t>(shape.scissor.top));
	st = Mix(st, (uint64_t {static_cast<uint32_t>(shape.scissor.right)} << 32u) |
	                 static_cast<uint32_t>(shape.scissor.bottom));
	st = Mix(st, (mode.cull_front ? 1u : 0u) | (mode.cull_back ? 2u : 0u) | (mode.face ? 4u : 0u) |
	                 (front ? 8u : 0u) | (back ? 16u : 0u) |
	                 (targets.depth.depth_test_enable ? 32u : 0u) |
	                 (targets.depth.depth_write_enable ? 64u : 0u) |
	                 (static_cast<uint32_t>(targets.depth.depth_compare_op) << 8u));
	if (front || back) {
		st = Mix(st, FloatPair(front ? po.front_offset : po.back_offset,
		                       front ? po.front_scale : po.back_scale));
		st = Mix(st, FloatPair(po.clamp, static_cast<float>(po.neg_num_db_bits)) ^
		                 (po.db_is_float_fmt ? 1u : 0u));
	}
	view.now[CompS] = st;

	// U, F, B, I: per stage, what its program reads.
	uint64_t u      = view.now[CompU];
	uint64_t f      = view.now[CompF];
	uint64_t i      = view.now[CompI];
	bool     heap   = false;
	bool     opaque = false;
	for (const auto* stage: stages) {
		const auto& program  = stage->runtime->module->info;
		const auto& info     = program.info;
		const auto& snapshot = *stage->runtime->resources;
		// The user-data registers the program reads as values (PrepareBindings), without those
		// that hold the base address of memory it reads.
		u = Mix(u, info.user_data_registers.size());
		for (const auto reg: info.user_data_registers) {
			const uint32_t index = reg - program.user_data_base;
			bool           base  = index >= snapshot.user_data.size();
			for (const auto& pair: info.user_address_bases) {
				base = base || pair[0] == index || pair[1] == index;
			}
			u = Mix(u, base ? 0 : snapshot.user_data[index]);
		}
		// The scalars the program reads from its resource tables (the walker's flat copy), again
		// without base addresses.
		if (info.uses_flattened_srt) {
			const auto& flat = snapshot.flattened_srt;
			if (info.address_bases.empty()) {
				f = HashWords(f, flat.data(), flat.size());
			} else {
				f = Mix(f, flat.size());
				for (uint32_t index = 0; index < flat.size(); index++) {
					bool base = false;
					for (const auto& pair: info.address_bases) {
						base = base || pair[0] == index || pair[1] == index;
					}
					f = Mix(f, base ? 0 : flat[index]);
				}
			}
		}
		heap   = heap || info.uses_image_heap;
		opaque = opaque || info.uses_device_address || info.uses_dma || info.uses_gds;
		for (const auto& source: stage->buffer_sources) {
			FoldRange(s, view, CompB, context, source.address, source.size);
		}
		for (const auto& binding: stage->images) {
			const Image* image = binding.image_id ? images.PeekImage(binding.image_id) : nullptr;
			if (image == nullptr) {
				i = Mix(i, 0);
				continue;
			}
			i = Mix(Mix(i, image->info.data.address), image->serial);
			i = Mix(Mix(i, image->content_serial), image->gpu_write_seq);
			i = Mix(i, (image->IsCpuDirty() ? 1u : 0u) | (image->IsBufferModified() ? 2u : 0u));
		}
		for (const auto& sampler: snapshot.samplers) {
			i = HashWords(i, sampler.dwords.data(), sampler.dword_count);
		}
	}
	view.now[CompU] = u;
	view.now[CompF] = f;
	view.now[CompI] = i;
	s.sig_heap_draws += heap ? 1u : 0u;
	if (opaque) {
		// The program reads guest memory through addresses it computes: not followed.
		s.sig_opaque++;
		view.unhashed++;
	}

	// V: vertex ranges, the index range, GPU-read draw records.
	for (uint32_t index = 0; index < in.vertex_count; index++) {
		view.now[CompV] = Mix(view.now[CompV], in.vertex[index].stride);
		FoldRange(s, view, CompV, context, in.vertex[index].address, in.vertex[index].size);
	}
	if (in.indexed) {
		FoldRange(s, view, CompV, context, in.index.address, in.index.size);
	}
	if (in.indirect.address != 0) {
		view.now[CompV] = Mix(view.now[CompV], in.indirect.stride);
		FoldRange(s, view, CompV, context, in.indirect.address, in.indirect.size);
	}
	s.sig_draws++;
	s.sig_ns += static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
}

uint64_t RowKey(const Rect& rect) noexcept {
	return (uint64_t {static_cast<uint16_t>(rect.left)} << 48u) |
	       (uint64_t {static_cast<uint16_t>(rect.top)} << 32u) |
	       (uint64_t {static_cast<uint16_t>(rect.right)} << 16u) | static_cast<uint16_t>(rect.bottom);
}

// At a flip of the census: compares every view's signature with the one of the flip before,
// fills sig_flags and the table. Returns {views compared, of those the same, of those the same
// but for GPU-written ranges}.
std::array<uint32_t, 3> CloseSignatures(State& s) {
	std::array<uint32_t, 3> counts {};
	const auto&             views = s.cache.Views();
	for (uint32_t slot = 0; slot < Pure::MaxViews; slot++) {
		auto& flags = s.sig_flags[slot];
		flags.fill('\0');
		if (!views[slot].used || s.flip_draws[slot] == 0) {
			continue;
		}
		auto& row = s.table[RowKey(views[slot].rect)];
		row.rect  = views[slot].rect;
		row.large = views[slot].large;
		row.flips++;
		row.draws      += s.flip_draws[slot];
		row.tri        += s.flip_tri[slot];
		row.line       += s.flip_line[slot];
		row.other      += s.flip_other[slot];
		row.unconfined += s.flip_unconfined[slot] ? 1u : 0u;
		auto& sig = s.sig[slot];
		if (s.sig_budget == 0 || sig.draws == 0) {
			flags[0] = '-';
			continue;
		}
		uint32_t n = 0;
		if (!sig.has_prev) {
			flags[n++] = '?';
		} else {
			bool differs = false;
			for (uint32_t c = 0; c < CompCount; c++) {
				if (sig.now[c] != sig.prev[c]) {
					flags[n++] = COMPONENT_NAMES[c];
					row.changed[c]++;
					differs = true;
				}
			}
			s.total_sig_bytes_changed +=
			    sig.now[CompB] != sig.prev[CompB] || sig.now[CompV] != sig.prev[CompV] ? 1u : 0u;
			if (sig.gpu_changed) {
				flags[n++] = 'G';
				row.gpu_changed++;
			}
			if (sig.unhashed != 0) {
				flags[n++] = 'X';
				row.unknown++;
			}
			row.compared++;
			counts[0]++;
			if (n == 0) {
				flags[n++] = '=';
				row.same++;
				counts[1]++;
			} else if (!differs && sig.unhashed == 0) {
				row.same_but_gpu++;
				counts[2]++;
			}
		}
		sig.prev        = sig.now;
		sig.has_prev    = true;
		sig.now         = {};
		sig.gpu_changed = false;
		sig.gpu_ranges  = 0;
		sig.unhashed    = 0;
		sig.draws       = 0;
	}
	s.table_flips++;
	s.total_sig_compared += counts[0];
	s.total_sig_same     += counts[1];
	return counts;
}

void PrintTable(State& s, const char* why) {
	if (s.table.empty()) {
		return;
	}
	std::string text = fmt::format(
	    "shadow-census-table: t={:.1f} flip={} atlas={:#x} first_flip={} flips={} rows={} "
	    "signature={} ({})\n",
	    Seconds(s), s.flip, s.atlas.depth_address, s.table_first_flip, s.table_flips,
	    s.table.size(), s.sig_budget != 0 ? "on" : "off", why);
	for (const auto& [key, row]: s.table) {
		const double n = row.flips != 0 ? static_cast<double>(row.flips) : 1.0;
		text += fmt::format(
		    "shadow-census-view: rect={},{},{}x{}{} flips={} draws_mean={:.1f} tri_mean={:.1f} "
		    "line_mean={:.1f} other_mean={:.1f} unconfined_flips={} compared={} same={} "
		    "same_but_gpu={} unknown={} chg_D={} chg_S={} chg_U={} chg_F={} chg_B={} chg_V={} "
		    "chg_I={} chg_G={}\n",
		    row.rect.left, row.rect.top, row.rect.Width(), row.rect.Height(), row.large ? " L" : "",
		    row.flips, static_cast<double>(row.draws) / n, static_cast<double>(row.tri) / n,
		    static_cast<double>(row.line) / n, static_cast<double>(row.other) / n, row.unconfined,
		    row.compared, row.same, row.same_but_gpu, row.unknown, row.changed[CompD],
		    row.changed[CompS], row.changed[CompU], row.changed[CompF], row.changed[CompB],
		    row.changed[CompV], row.changed[CompI], row.gpu_changed);
	}
	std::fwrite(text.data(), 1, text.size(), stdout);
	std::fflush(stdout);
}

std::string CensusLine(State& s, const char* proof, const std::array<uint32_t, 3>& same) {
	const auto& a = s.atlas;
	const auto& c = s.flip_counts;
	const auto& views = s.cache.Views();
	uint32_t    drawn = 0;
	uint32_t    recur = 0;
	for (uint32_t i = 0; i < Pure::MaxViews; i++) {
		if (views[i].used && s.flip_draws[i] != 0) {
			drawn++;
			recur += s.flip_new[i] ? 0u : 1u;
		}
	}
	std::string text = fmt::format(
	    "shadow-census: flip={} t={:.2f} atlas={:#x} htile={:#x} extent={}x{} format={} image={} "
	    "epoch={} epochs={} meta_clears={} whole_clears={} rect_clears={} clear_draws={} "
	    "view_draws={} ro_draws={} foreign={} other_targets={} tex_draws={} tex_disp={} "
	    "late_view_draws={} regs_changes={} programs={} unplain_draws={} query_draws={} "
	    "table_full={} uncleared_draws={} proof={} proof_fails={} hold={} views={} views_recur={} "
	    "unattributed={} unconfined={} gb={},{},{},{} vsc={} woff={},{} hwoff={},{}",
	    s.flip, Seconds(s), a.depth_address, a.htile_address, a.width, a.height,
	    vk::to_string(a.format), a.image_serial, s.cache.Epoch(), c.epochs, c.meta_clears,
	    c.whole_clears, c.converted, c.clear_draws, c.view_draws, c.readonly_draws, c.foreign_draws,
	    c.other_targets, c.texture_draws, c.texture_disp, c.late_view_draws, c.regs_changes,
	    s.programs.size(), c.unplain_draws, c.query_draws, c.table_full, c.uncleared_draws, proof,
	    c.proof_fails, s.cache.Hold(), drawn, recur, c.unattributed, c.unconfined,
	    s.guest_guard_band[0], s.guest_guard_band[1], s.guest_guard_band[2], s.guest_guard_band[3],
	    s.guest_vport_scissor ? 1 : 0, s.guest_window_offset[0], s.guest_window_offset[1],
	    s.guest_hw_offset[0], s.guest_hw_offset[1]);
	for (const auto& entry: c.unattr) {
		if (entry.count != 0) {
			text += fmt::format(" unattr={},{},{}x{}/prim{}/clip_disable{}/n{}", entry.rect.left,
			                    entry.rect.top, entry.rect.Width(), entry.rect.Height(), entry.prim,
			                    entry.clip_disable ? 1 : 0, entry.count);
		}
	}
	if (s.sig_budget != 0) {
		text += fmt::format(" sig_compared={} sig_same={} sig_same_but_gpu={} sig_ns={} sig_kb={} "
		                    "sig_gpu_ranges={} sig_unhashed={} sig_unbacked={} sig_heap_draws={} "
		                    "sig_opaque={}",
		                    same[0], same[1], same[2],
		                    s.sig_draws != 0 ? s.sig_ns / s.sig_draws : 0, s.sig_bytes / 1024,
		                    s.sig_gpu, s.sig_unhashed, s.sig_unbacked, s.sig_heap_draws,
		                    s.sig_opaque);
	}
	if (s.timing) {
		// Command-processor time in this flip's draw packets (KYTY_SHADOW_TIME): the packets with
		// the atlas as depth target and all others; mean ns per packet, of which inside this
		// switch's hooks, and the mean time since the previous draw packet returned.
		const auto part = [&](const char* name, const DrawTime& time) {
			const double draws = time.draws != 0 ? static_cast<double>(time.draws) : 1.0;
			const double pre   = time.pre_draws != 0 ? static_cast<double>(time.pre_draws) : 1.0;
			text += fmt::format(
			    " cp_{0}_draws={1} cp_{0}_us={2:.0f} cp_{0}_ns_draw={3:.0f} "
			    "cp_{0}_hook_ns_draw={4:.0f} cp_{0}_pre_us={5:.0f} cp_{0}_pre_ns_draw={6:.0f}",
			    name, time.draws, static_cast<double>(time.ticks) * s.ns_per_tick / 1e3,
			    static_cast<double>(time.ticks) * s.ns_per_tick / draws,
			    static_cast<double>(time.hook_ticks) * s.ns_per_tick / draws,
			    static_cast<double>(time.pre_ticks) * s.ns_per_tick / 1e3,
			    static_cast<double>(time.pre_ticks) * s.ns_per_tick / pre);
		};
		part("atlas", s.time_shown[TimeAtlas]);
		part("other", s.time_shown[TimeOther]);
	}
	text += " |";
	const Rect whole {0, 0, static_cast<int32_t>(a.width), static_cast<int32_t>(a.height)};
	for (uint32_t i = 0; i < Pure::MaxViews; i++) {
		const auto& view = views[i];
		if (!view.used || (s.flip_draws[i] == 0 && s.flip_skipped[i] == 0)) {
			continue;
		}
		text += fmt::format(" {}:{},{},{}x{} d={} tri={} line={} oth={} s={} k={:08x} c={}", i,
		                    view.rect.left, view.rect.top, view.rect.Width(), view.rect.Height(),
		                    s.flip_draws[i], s.flip_tri[i], s.flip_line[i], s.flip_other[i],
		                    s.flip_skipped[i], static_cast<uint32_t>(view.key), s.flip_clear[i]);
		if (const auto& sc = s.flip_scissor[i]; sc == whole) {
			text += " sc=W";
		} else if (sc == view.rect) {
			text += " sc=T";
		} else {
			text += fmt::format(" sc={},{},{}x{}", sc.left, sc.top, sc.Width(), sc.Height());
		}
		if (const auto& vp = s.flip_viewport[i]; !(vp == view.rect)) {
			text += fmt::format(" vp={},{},{}x{}", vp.left, vp.top, vp.Width(), vp.Height());
		}
		text += fmt::format(" g={}", s.sig_flags[i].data());
		text += view.large ? " L" : "";
		text += s.flip_new[i] ? " N" : "";
		text += s.flip_unconfined[i] ? " U" : "";
	}
	text += '\n';
	return text;
}

// KYTY_SHADOW_TIME: the time of one of this switch's hooks, to be told apart from the draw's.
// Hooks nest (HookScope around BeforeAcquire): the outermost one counts.
class HookTime {
public:
	explicit HookTime(State& s) noexcept: m_state(s.timing ? &s : nullptr) {
		if (m_state != nullptr && m_state->time_hook_depth++ == 0) [[unlikely]] {
			m_state->time_hook_begin = __rdtsc();
		}
	}
	~HookTime() {
		if (m_state != nullptr && --m_state->time_hook_depth == 0) [[unlikely]] {
			m_state->time_hook += __rdtsc() - m_state->time_hook_begin;
		}
	}
	HookTime(const HookTime&)            = delete;
	HookTime& operator=(const HookTime&) = delete;

private:
	State* m_state;
};

double NsPerTick(State& s) {
	const uint64_t ticks = __rdtsc() - s.tsc_start;
	const auto     ns    =
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - s.tsc_clock).count();
	// The rate is the mean since the state was made: after a second it is good to a few ppm.
	if (ticks != 0 && ns > 1'000'000) {
		s.ns_per_tick = static_cast<double>(ns) / static_cast<double>(ticks);
	}
	return s.ns_per_tick;
}

std::string TimeText(const char* name, const DrawTime& time, double ns_per_tick, uint64_t flips) {
	const double ns      = static_cast<double>(time.ticks) * ns_per_tick;
	const double hook_ns = static_cast<double>(time.hook_ticks) * ns_per_tick;
	const double pre_ns  = static_cast<double>(time.pre_ticks) * ns_per_tick;
	const double draws   = time.draws != 0 ? static_cast<double>(time.draws) : 1.0;
	const double pre     = time.pre_draws != 0 ? static_cast<double>(time.pre_draws) : 1.0;
	const double per     = flips != 0 ? static_cast<double>(flips) : 1.0;
	return fmt::format(" | {} draws={} ms={:.3f} ns_draw={:.0f} hook_ms={:.3f} hook_ns_draw={:.0f} "
	                   "pre_draws={} pre_ms={:.3f} pre_ns_draw={:.0f} draws_flip={:.1f} "
	                   "ms_flip={:.3f} hook_ms_flip={:.3f} pre_ms_flip={:.3f}",
	                   name, time.draws, ns / 1e6, ns / draws, hook_ns / 1e6, hook_ns / draws,
	                   time.pre_draws, pre_ns / 1e6, pre_ns / pre,
	                   static_cast<double>(time.draws) / per, ns / 1e6 / per, hook_ns / 1e6 / per,
	                   pre_ns / 1e6 / per);
}

// NoteFlip: closes the flip's draw times, feeds perf.csv and prints the line of the last second.
void CloseDrawTimes(State& s) {
	const double ns_per_tick = NsPerTick(s);
	const auto   ns          = [&](uint64_t ticks) {
        return static_cast<uint64_t>(static_cast<double>(ticks) * ns_per_tick);
	};
	const auto& atlas   = s.time_flip[TimeAtlas];
	const auto& dropped = s.time_flip[TimeAtlasDropped];
	const auto& other   = s.time_flip[TimeOther];
	Common::DebugCounters::Add(Counter::ShadowCpDraws, atlas.draws);
	Common::DebugCounters::Add(Counter::ShadowCpNs, ns(atlas.ticks));
	Common::DebugCounters::Add(Counter::ShadowCpHookNs, ns(atlas.hook_ticks));
	Common::DebugCounters::Add(Counter::ShadowCpPreNs, ns(atlas.pre_ticks));
	Common::DebugCounters::Add(Counter::ShadowSkipCpDraws, dropped.draws);
	Common::DebugCounters::Add(Counter::ShadowSkipCpNs, ns(dropped.ticks));
	Common::DebugCounters::Add(Counter::ShadowSkipCpPreNs, ns(dropped.pre_ticks));
	Common::DebugCounters::Add(Counter::OtherDrawCpDraws, other.draws);
	Common::DebugCounters::Add(Counter::OtherDrawCpNs, ns(other.ticks));
	Common::DebugCounters::Add(Counter::OtherDrawCpHookNs, ns(other.hook_ticks));
	Common::DebugCounters::Add(Counter::OtherDrawCpPreNs, ns(other.pre_ticks));
	for (uint32_t i = 0; i < TimeClassCount; i++) {
		s.time_report[i].Add(s.time_flip[i]);
		s.time_total[i].Add(s.time_flip[i]);
	}
	s.time_shown = s.time_flip;
	s.time_flip  = {};
	s.time_report_flips++;
	// The time from the last draw to the flip and on to the next frame's first draw is not a
	// draw's set-up.
	s.time_last_return = 0;
	const auto now = Clock::now();
	if (std::chrono::duration<double>(now - s.last_time_report).count() < 1.0) {
		return;
	}
	s.last_time_report = now;
	std::string text = fmt::format(
	    "shadow-cp-time: t={:.1f} flip={} flips={} tsc_mhz={:.1f} atlas={}", Seconds(s), s.flip,
	    s.time_report_flips, ns_per_tick > 0.0 ? 1000.0 / ns_per_tick : 0.0,
	    s.atlas.tracked ? "tracked" : "none");
	text += TimeText("atlas", s.time_report[TimeAtlas], ns_per_tick, s.time_report_flips);
	text += TimeText("dropped", s.time_report[TimeAtlasDropped], ns_per_tick, s.time_report_flips);
	text += TimeText("other", s.time_report[TimeOther], ns_per_tick, s.time_report_flips);
	text += '\n';
	std::fwrite(text.data(), 1, text.size(), stdout);
	std::fflush(stdout);
	s.time_report       = {};
	s.time_report_flips = 0;
}

} // namespace

bool ReadActive() noexcept {
	const bool active = GetSettings().mode != Pure::Mode::Off;
	g_active.store(active ? 1 : 0, std::memory_order_relaxed);
	return active;
}

bool ReadTiming() noexcept {
	const bool timing = TimingWanted(GetSettings().mode);
	g_timing.store(timing ? 1 : 0, std::memory_order_relaxed);
	return timing;
}

uint64_t BeginDrawTime() noexcept {
	auto&          s   = GetState();
	const uint64_t now = __rdtsc();
	s.time_class       = TimeOther;
	s.time_hook        = 0;
	s.time_has_pre     = s.time_last_return != 0;
	s.time_pre         = s.time_has_pre ? now - s.time_last_return : 0;
	return now != 0 ? now : 1;
}

void EndDrawTime(uint64_t begin) noexcept {
	auto&          s    = GetState();
	const uint64_t now  = __rdtsc();
	auto&          time = s.time_flip[s.time_class];
	time.draws++;
	time.ticks      += now - begin;
	time.hook_ticks += s.time_hook;
	if (s.time_has_pre) {
		time.pre_draws++;
		time.pre_ticks += s.time_pre;
	}
	s.time_class       = TimeOther;
	s.time_last_return = now;
}

void NoteCpBoundary() noexcept {
	if (auto* state = g_state.load(std::memory_order_acquire); state != nullptr) {
		state->time_last_return = 0;
	}
}

HookScope::HookScope() noexcept: m_on(Timing()) {
	if (m_on) [[unlikely]] {
		auto& s = GetState();
		if (s.time_hook_depth++ == 0) {
			s.time_hook_begin = __rdtsc();
		}
	}
}

HookScope::~HookScope() {
	if (m_on) [[unlikely]] {
		auto& s = GetState();
		if (--s.time_hook_depth == 0) {
			s.time_hook += __rdtsc() - s.time_hook_begin;
		}
	}
}

bool SkipDraw(const CommandBuffer& buffer, RenderContext& context) {
	auto&       s  = GetState();
	const HookTime hook_time(s);
	const auto& hw = buffer.GetRegisters();
	const auto& z  = hw.GetDepthRenderTarget();
	if (z.z_write_base_addr != s.atlas.depth_address) {
		return false;
	}
	auto& cache = context.GetTextureCache();
	if (s.meta_clears.load(std::memory_order_relaxed) != 0 &&
	    !StartEpoch(s, cache.PeekImage(s.atlas.image_id))) {
		return false;
	}
	if (!s.cache.Skipping()) {
		return false;
	}
	const auto& ucfg = buffer.GetUserConfig();
	if (std::memcmp(&z, &s.atlas.regs, sizeof(z)) != 0 || !PlainRegisters(hw, ucfg)) {
		return false;
	}
	const auto shape = ViewOf(hw, ucfg, s.atlas.width, s.atlas.height, s.lines_confined);
	// A draw that is not provably inside its view's rectangle is never dropped.
	auto* view = shape.confined ? s.cache.SkipCandidate(shape.rect, shape.key) : nullptr;
	if (view == nullptr) {
		return false;
	}
	// The view keeps its content in this epoch. The draw still runs when it may do more than
	// write the atlas: an open guest query counts its samples, unknown programs may write memory.
	DropStalePrograms(s);
	const auto program = s.programs.find(ProgramKey(buffer.GetShaders(), PixelActive(hw, buffer.GetShaders())));
	if (context.GetOcclusionQueries().Open() || program == s.programs.end() || !program->second) {
		CountFallback(s, Fallback::Program,
		              context.GetOcclusionQueries().Open() ? "open-query" : "programs");
		return false;
	}
	// The atlas must still hold the view.
	const auto* image = cache.PeekImage(s.atlas.image_id);
	if (const auto fail = CheckProof(s.atlas, image); fail != ProofFail::None) {
		PersistFailure(s, fail, image);
		return false;
	}
	s.flip_skipped[SlotOf(s, view)]++;
	s.total_draws_skipped++;
	s.cache.NoteSkipped(*view);
	Common::DebugCounters::Add(Counter::ShadowDrawsSkipped);
	s.time_class = TimeAtlasDropped;
	// KYTY_SAMPLE_FRAMES: the sampler's class of this draw packet.
	Common::ThreadSampler::NoteDrawClass(Common::ThreadSampler::ClassDroppedDraw);
	return true;
}

bool WantsInputs() noexcept {
	return GetState().sig_budget != 0;
}

uint64_t HashHostBytes(const void* data, uint64_t size) noexcept {
	return data == nullptr || size == 0 ? 0 : XXH3_64bits(data, size);
}

void BeforeAcquire(const CommandBuffer& buffer, RenderContext& context,
                   const DrawRenderState& state, const DrawTargets& targets,
                   std::span<PreparedBindings* const> stages, bool mesh,
                   const DrawInputs* inputs) {
	auto& s     = GetState();
	const HookTime hook_time(s);
	s.cur_view  = false;
	s.cur_proof = false;
	s.cur_rects = 0;
	if (s.settings.mode == Pure::Mode::Ab && !s.atlas.tracked &&
	    !Common::AbSwitch::Enabled(CARRIER_BIT)) [[unlikely]] {
		// The A side of an A/B: nothing is tracked, so every other hook returns at its first
		// test and this side costs what the switch costs when it is off, plus this test.
		return;
	}
	if (s.census && s.atlas.tracked) [[unlikely]] {
		CountTextureUse(s, stages);
	}
	const auto& depth = targets.depth;
	if (!depth.image_id) {
		return;
	}
	const auto address = depth.desc.info.data.address;
	const bool known   = s.atlas.tracked && address == s.atlas.depth_address;
	if (known) {
		// KYTY_SHADOW_TIME: the draw packet's depth target is the atlas.
		s.time_class = TimeAtlas;
		// KYTY_SAMPLE_FRAMES: the sampler's class of this draw packet.
		Common::ThreadSampler::NoteDrawClass(Common::ThreadSampler::ClassAtlasDraw);
	}
	if (!known && (targets.color_count != 0 || address == s.rejected_address)) {
		return;
	}
	const Image* image = context.GetTextureCache().PeekImage(depth.image_id);
	if (image == nullptr) {
		return;
	}
	const auto& hw   = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	const char* why  = "";
	const auto  kind = Classify(buffer, state, targets, &why);
	if (!known) {
		// Another depth-only target: the atlas if it takes view draws into two rectangles while
		// no atlas is tracked or the tracked one has had no draw for two flips.
		const auto& extent = depth.desc.info.extent;
		if (!AtlasTarget(depth, *image)) {
			if (s.census) [[unlikely]] {
				CensusUntracked(s, "target-shape", buffer, depth,
				                ViewOf(hw, ucfg, extent.width, extent.height, s.lines_confined));
			}
			s.rejected_address = address;
			return;
		}
		const auto shape = ViewOf(hw, ucfg, extent.width, extent.height, s.lines_confined);
		if (kind != Kind::View) {
			if (s.census && kind == Kind::Foreign) [[unlikely]] {
				CensusUntracked(s, why, buffer, depth, shape);
			}
			return;
		}
		if (!SubRectangle(shape.rect, extent.width, extent.height)) {
			if (s.census) [[unlikely]] {
				CensusUntracked(s, "rectangle-not-a-tile", buffer, depth, shape);
			}
			return;
		}
		if (s.atlas.tracked && s.flip - s.atlas.last_flip < 2) {
			s.flip_counts.other_targets++;
			return;
		}
		if (s.candidate_address != address || s.flip - s.candidate_flip > 1) {
			s.candidate_address = address;
			s.candidate_rect    = shape.rect;
			s.candidate_flip    = s.flip;
			return;
		}
		if (s.candidate_rect == shape.rect) {
			return;
		}
		Track(s, buffer, depth, *image);
	}
	s.atlas.last_flip = s.flip;
	if (s.meta_clears.load(std::memory_order_relaxed) != 0 && !StartEpoch(s, image)) {
		return;
	}
	// What a later draw with these programs may be dropped for.
	DropStalePrograms(s);
	const bool plain            = PlainPrograms(state, mesh);
	const auto [program, added] =
	    s.programs.try_emplace(ProgramKey(buffer.GetShaders(), state.ps_active), plain);
	if (!added) {
		program->second = program->second && plain;
	}
	if (kind == Kind::ReadOnly) {
		s.flip_counts.readonly_draws++;
		return;
	}
	const bool atlas_like  = AtlasTarget(depth, *image);
	const bool same_target = atlas_like && depth.desc.info.extent.width == s.atlas.width &&
	                         depth.desc.info.extent.height == s.atlas.height &&
	                         depth.desc.info.metadata.range.address == s.atlas.htile_address;
	if (kind == Kind::View && atlas_like && !same_target) {
		// The title made the atlas again at the same address with another size or HTILE.
		const uint32_t lost = s.cache.Abort();
		if (!s.census) {
			CountFallback(s, Fallback::Layout, "atlas-remade", lost);
		}
		Track(s, buffer, depth, *image);
	} else if (kind != Kind::View || !same_target) {
		// Something else writes the atlas: what its views hold is no longer known.
		s.flip_counts.foreign_draws++;
		if (depth.depth_clear_enable) {
			s.flip_counts.clear_draws++;
		}
		const uint32_t lost = s.cache.Abort();
		if (!s.census) {
			CountFallback(s, Fallback::Foreign, kind != Kind::View ? why : "target-changed", lost);
		}
		s.cache.Reset();
		return;
	}
	const auto& z = hw.GetDepthRenderTarget();
	if (std::memcmp(&z, &s.atlas.regs, sizeof(z)) != 0) {
		// The same target through other register values: the early test follows the latest.
		std::memcpy(&s.atlas.regs, &z, sizeof(z));
		s.flip_counts.regs_changes++;
	}
	s.atlas.image_id = depth.image_id;
	const auto fail  = CheckProof(s.atlas, image);
	if (fail != ProofFail::None) {
		PersistFailure(s, fail, image);
	}
	s.cur_proof      = fail == ProofFail::None;
	const auto shape = ViewOf(hw, ucfg, s.atlas.width, s.atlas.height, s.lines_confined);
	s.flip_counts.view_draws++;
	if (s.census) [[unlikely]] {
		const auto& vp          = hw.GetScreenViewport();
		s.guest_guard_band      = {vp.guard_band_horz_clip, vp.guard_band_vert_clip,
		                           vp.guard_band_horz_discard, vp.guard_band_vert_discard};
		s.guest_vport_scissor   = hw.GetScanModeControl().vport_scissor_enable;
		s.guest_window_offset[0] = vp.window_offset_x;
		s.guest_window_offset[1] = vp.window_offset_y;
		s.guest_hw_offset[0]     = vp.hw_offset_x;
		s.guest_hw_offset[1]     = vp.hw_offset_y;
	}
	if (!SubRectangle(shape.rect, s.atlas.width, s.atlas.height)) {
		// Not a tile: the draw belongs to no view. It is recorded, applies the title's clear like
		// a view draw, and every view it can reach is rendered now and in the next epoch.
		s.flip_counts.unattributed++;
		s.total_unattributed++;
		const auto prim = static_cast<uint32_t>(ucfg.GetPrimType());
		for (auto& entry: s.flip_counts.unattr) {
			if (entry.count == 0) {
				entry = {shape.rect, prim, hw.GetClipControl().clip_disable, 1};
				break;
			}
			if (entry.rect == shape.rect && entry.prim == prim) {
				entry.count++;
				break;
			}
		}
		if (const uint32_t kept = s.cache.Pin(shape.reach); kept != 0 && !s.census) {
			CountFallback(s, Fallback::Program, "unattributed-draw", kept);
		}
		s.cur_view = true;
		return;
	}
	const bool new_view = s.cache.Find(shape.rect) == nullptr;
	const bool held     = s.cache.Hold() != 0;
	bool       moved    = false;
	uint32_t   clear    = 0;
	auto*      view     = s.cache.NoteDraw(shape.rect, shape.key, LargeView(shape.rect, s.atlas),
	                                       &moved, s.rects.data(), &clear, !shape.confined);
	if (view == nullptr) {
		s.flip_counts.table_full++;
		const uint32_t lost = s.cache.Abort();
		if (!s.census) {
			CountFallback(s, Fallback::Other, "view-table-full", lost);
		}
		s.cache.Reset();
		return;
	}
	if (new_view && !held && !s.census) {
		CountFallback(s, Fallback::Layout, moved ? "view-moved" : "view-new");
	}
	const uint32_t slot = SlotOf(s, view);
	if (new_view) {
		s.flip_draws[slot]      = 0;
		s.flip_skipped[slot]    = 0;
		s.flip_tri[slot]        = 0;
		s.flip_line[slot]       = 0;
		s.flip_other[slot]      = 0;
		s.flip_unconfined[slot] = false;
		s.flip_clear[slot]      = s.cache.ClearPending() ? '-' : 'H';
		s.flip_new[slot]        = true;
		s.sig[slot]             = {};
	}
	if (!shape.confined) {
		// Never dropped (SkipDraw), and whatever it can reach besides its own view is pinned too.
		s.flip_counts.unconfined++;
		s.total_unconfined++;
		s.flip_unconfined[slot] = true;
		if (const uint32_t kept = s.cache.Pin(shape.reach); kept != 0 && !s.census) {
			CountFallback(s, Fallback::Program, "unconfined-draw", kept);
		}
	}
	s.flip_draws[slot]++;
	(shape.prim == Prim::Triangle ? s.flip_tri : shape.prim == Prim::Line ? s.flip_line
	                                                                     : s.flip_other)[slot]++;
	s.flip_viewport[slot] = shape.viewport;
	s.flip_scissor[slot]  = shape.scissor;
	if (!program->second) {
		s.flip_counts.unplain_draws++;
	}
	if (context.GetOcclusionQueries().Open()) {
		s.flip_counts.query_draws++;
	}
	if (s.epoch_consumed) {
		s.flip_counts.late_view_draws++;
	}
	if (inputs != nullptr) [[unlikely]] {
		AddSignature(s, slot, buffer, context, state, targets, stages, shape, *inputs);
	}
	s.cur_view = true;
	if (clear != 0) {
		s.cur_rects       = clear;
		s.cur_clear_value = depth.depth_clear_value;
	}
}

bool TakeWholeClear(const RenderDepthInfo& depth, const Image& image) {
	auto& s = GetState();
	const HookTime hook_time(s);
	if (!s.atlas.tracked || depth.desc.info.data.address != s.atlas.depth_address) {
		return false;
	}
	if (s.meta_clears.load(std::memory_order_relaxed) != 0 && !StartEpoch(s, &image)) {
		return false;
	}
	const auto mark = [&s](char kind) {
		const auto& views = s.cache.Views();
		for (uint32_t i = 0; i < Pure::MaxViews; i++) {
			if (views[i].used && !(kind == 'P' && views[i].skip)) {
				s.flip_clear[i] = kind;
			}
		}
	};
	if (!s.cur_view) {
		// A draw that is not a view draw applies the clear: to the whole atlas, as it asks.
		if (s.cache.Skipping()) {
			const uint32_t lost = s.cache.Abort();
			CountFallback(s, Fallback::Foreign, "clear-by-other-draw", lost);
		}
		(void)s.cache.TakeClear({}, nullptr, 0);
		s.flip_counts.whole_clears++;
		mark('H');
		return false;
	}
	if (s.cache.Skipping()) {
		// The acquisition of this draw's own target already took a new GPU write number, so the
		// marks were compared before it (cur_proof); an upload or a replacement shows here.
		const auto fail = !s.cur_proof                                  ? ProofFail::GpuWrite
		                  : image.serial != s.atlas.image_serial        ? ProofFail::Serial
		                  : image.content_serial != s.atlas.content_serial ? ProofFail::Content
		                                                                  : ProofFail::None;
		if (fail != ProofFail::None) {
			PersistFailure(s, fail, &image);
		}
	}
	const Rect     whole {0, 0, static_cast<int32_t>(s.atlas.width), static_cast<int32_t>(s.atlas.height)};
	const bool     was_skipping = s.cache.Skipping();
	const int32_t  count = s.cache.TakeClear(whole, s.rects.data() + s.cur_rects,
	                                          static_cast<uint32_t>(s.rects.size()) - s.cur_rects);
	if (count < 0) {
		if (was_skipping) {
			CountFallback(s, Fallback::Other, "clear-pieces");
		}
		s.flip_counts.whole_clears++;
		mark('H');
		return false;
	}
	s.cur_rects       += static_cast<uint32_t>(count);
	s.cur_clear_value  = depth.depth_clear_value;
	s.flip_counts.converted++;
	s.total_converted++;
	mark('P');
	Common::DebugCounters::Add(Counter::ShadowClearsConverted);
	return true;
}

bool ClearsPending() noexcept {
	return GetState().cur_rects != 0;
}

void RecordClears(vk::CommandBuffer command) {
	auto& s = GetState();
	const HookTime hook_time(s);
	std::array<vk::ClearRect, Pure::MaxPieces + Pure::MaxViews> rects;
	uint32_t                                                    count = 0;
	for (uint32_t i = 0; i < s.cur_rects; i++) {
		const auto& rect = s.rects[i];
		if (rect.Empty()) {
			continue;
		}
		rects[count++] = vk::ClearRect {
		    vk::Rect2D {{rect.left, rect.top}, {rect.Width(), rect.Height()}}, 0, 1};
	}
	s.cur_rects = 0;
	if (count == 0) {
		return;
	}
	vk::ClearAttachment attachment;
	attachment.aspectMask                    = vk::ImageAspectFlagBits::eDepth;
	attachment.clearValue.depthStencil.depth = s.cur_clear_value;
	command.clearAttachments(1, &attachment, count, rects.data());
}

void AfterDraw(RenderContext& context, const DrawTargets& targets) {
	auto& s = GetState();
	const HookTime hook_time(s);
	if (!s.atlas.tracked || !targets.depth.image_id ||
	    targets.depth.desc.info.data.address != s.atlas.depth_address) {
		return;
	}
	// The draw's own acquisition of the atlas is a known GPU write.
	const auto* image = context.GetTextureCache().PeekImage(targets.depth.image_id);
	if (image != nullptr && image->serial == s.atlas.image_serial) {
		s.atlas.gpu_write_seq = image->gpu_write_seq;
	}
	if (s.cur_view && s.cache.ClearPending()) {
		// The draw took the previous draw's targets (target memo) although the title had cleared
		// the atlas in between: the clear is still to come and will wipe this draw, as without
		// this switch. Never seen; the census would show it.
		s.flip_counts.uncleared_draws++;
	}
	s.cur_view  = false;
	s.cur_rects = 0;
}

void NoteMetaClear(uint64_t address) noexcept {
	auto& s = GetState();
	if (address == s.meta_address.load(std::memory_order_relaxed)) {
		s.meta_clears.fetch_add(1, std::memory_order_relaxed);
	}
}

void NoteDispatch(const PreparedBindings& bindings) {
	auto& s = GetState();
	if (!s.census || !s.atlas.tracked) {
		return;
	}
	for (const auto& binding: bindings.images) {
		if (binding.image_id == s.atlas.image_id) {
			s.flip_counts.texture_disp++;
			s.epoch_consumed = true;
			return;
		}
	}
}

void NoteFlip() {
	auto& s = GetState();
	s.flip++;
	if (s.timing) [[unlikely]] {
		CloseDrawTimes(s);
	}
	if (!s.atlas.tracked) {
		return;
	}
	const double t = Seconds(s);
	if (s.census) {
		const bool drew = s.flip_counts.view_draws != 0 || s.flip_counts.epochs != 0 ||
		                  s.flip_counts.foreign_draws != 0;
		if (drew) {
			const auto same = CloseSignatures(s);
			const auto text = CensusLine(s, s.flip_counts.proof_fails == 0
			                                    ? "ok"
			                                    : ProofName(s.flip_counts.last_fail), same);
			std::fwrite(text.data(), 1, text.size(), stdout);
			std::fflush(stdout);
		}
		s.sig_ranges.clear();
		if (s.sig_gpu_seen.size() > 65536) {
			s.sig_gpu_seen.clear();
		}
		s.sig_bytes      = 0;
		s.sig_ns         = 0;
		s.sig_draws      = 0;
		s.sig_unhashed   = 0;
		s.sig_gpu        = 0;
		s.sig_heap_draws = 0;
		s.sig_opaque     = 0;
		s.sig_unbacked   = 0;
		if (std::chrono::duration<double>(Clock::now() - s.last_table).count() >= s.table_seconds) {
			s.last_table = Clock::now();
			PrintTable(s, "periodic");
		}
	} else if (std::chrono::duration<double>(Clock::now() - s.last_report).count() >= 5.0) {
		s.last_report = Clock::now();
		std::printf("shadow-rate: t=%.1f flips=%llu epochs=%llu views=%llu views_skipped=%llu "
		            "draws=%llu draws_skipped=%llu clears_converted=%llu fb_layout=%llu "
		            "fb_persist=%llu fb_foreign=%llu fb_program=%llu fb_other=%llu "
		            "views_pinned=%llu unattributed=%llu unconfined=%llu hold=%u\n",
		            t, static_cast<unsigned long long>(s.flip),
		            static_cast<unsigned long long>(s.total_epochs),
		            static_cast<unsigned long long>(s.total_views),
		            static_cast<unsigned long long>(s.total_views_skipped),
		            static_cast<unsigned long long>(s.total_draws),
		            static_cast<unsigned long long>(s.total_draws_skipped),
		            static_cast<unsigned long long>(s.total_converted),
		            static_cast<unsigned long long>(s.total_fallbacks[0]),
		            static_cast<unsigned long long>(s.total_fallbacks[1]),
		            static_cast<unsigned long long>(s.total_fallbacks[2]),
		            static_cast<unsigned long long>(s.total_fallbacks[3]),
		            static_cast<unsigned long long>(s.total_fallbacks[4]),
		            static_cast<unsigned long long>(s.total_pinned),
		            static_cast<unsigned long long>(s.total_unattributed),
		            static_cast<unsigned long long>(s.total_unconfined), s.cache.Hold());
		std::fflush(stdout);
	}
	if (!s.cache.Skipping()) {
		s.stalled_flips = 0;
	} else if (++s.stalled_flips > STALLED_FLIPS) {
		// Views keep their content and the title's next clear does not come: it may clear the
		// atlas in a way this switch does not see. Everything is rendered again.
		const uint32_t lost = s.cache.Abort();
		CountFallback(s, Fallback::Other, "no-clear", lost);
		s.cache.Reset();
		s.stalled_flips = 0;
	}
	s.flip_counts      = {};
	s.rejected_address = 0;
	s.flip_draws.fill(0);
	s.flip_skipped.fill(0);
	s.flip_clear.fill('-');
	s.flip_new.fill(false);
	s.flip_tri.fill(0);
	s.flip_line.fill(0);
	s.flip_other.fill(0);
	s.flip_unconfined.fill(false);
}

Totals GetTotals() noexcept {
	const auto& s = GetState();
	Totals      totals;
	totals.tracked          = s.atlas.tracked;
	totals.hold             = s.cache.Hold();
	totals.epochs           = s.total_epochs;
	totals.views            = s.total_views;
	totals.views_skipped    = s.total_views_skipped;
	totals.draws_skipped    = s.total_draws_skipped;
	totals.clears_converted = s.total_converted;
	totals.fallback_layout  = s.total_fallbacks[static_cast<size_t>(Fallback::Layout)];
	totals.fallback_persist = s.total_fallbacks[static_cast<size_t>(Fallback::Persist)];
	totals.fallback_foreign = s.total_fallbacks[static_cast<size_t>(Fallback::Foreign)];
	totals.fallback_program = s.total_fallbacks[static_cast<size_t>(Fallback::Program)];
	totals.fallback_other   = s.total_fallbacks[static_cast<size_t>(Fallback::Other)];
	totals.views_pinned     = s.total_pinned;
	totals.unattributed     = s.total_unattributed;
	totals.unconfined       = s.total_unconfined;
	totals.sig_compared     = s.total_sig_compared;
	totals.sig_same         = s.total_sig_same;
	totals.sig_bytes_changed = s.total_sig_bytes_changed;
	totals.sig_bytes         = s.total_sig_bytes;
	totals.cp_atlas_draws    = s.time_total[TimeAtlas].draws;
	totals.cp_dropped_draws  = s.time_total[TimeAtlasDropped].draws;
	totals.cp_other_draws    = s.time_total[TimeOther].draws;
	totals.cp_atlas_ns       = static_cast<uint64_t>(
        static_cast<double>(s.time_total[TimeAtlas].ticks) * s.ns_per_tick);
	totals.cp_atlas_hook_ns  = static_cast<uint64_t>(
        static_cast<double>(s.time_total[TimeAtlas].hook_ticks) * s.ns_per_tick);
	totals.cp_pre_draws      = s.time_total[TimeAtlas].pre_draws +
	                           s.time_total[TimeAtlasDropped].pre_draws +
	                           s.time_total[TimeOther].pre_draws;
	return totals;
}

} // namespace Libs::Graphics::ShadowRate
