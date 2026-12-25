#include "graphics/host_gpu/renderer/chainClass.h"

#include "common/debugCounters.h"
#include "graphics/host_gpu/renderer/render.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace Libs::Graphics::ChainClass {

namespace {

// The class of every context register that has a handler (MakeContextIndirectTable,
// pm4Handlers.cpp), by the HW::Context member the handler stores and the consumers that read that
// member. Offsets not listed keep ALL. The consumers' reads:
//  TARGETS   ResolveRenderColorTarget, ResolveRenderDepthTarget and the sample-count drop of
//            PrepareDrawRenderState: the render targets, the target mask, the depth target, the
//            render, depth and stencil controls, the stencil masks, the clear values, the AA
//            configuration.
//  DYNAMIC   UpdateGraphicsDynamicState and calc_final_scissor: the screen viewport, the clip,
//            scan-mode and mode controls, the line width, the blend colour, the depth bounds,
//            the polygon offset.
//  PIPELINE  GetGraphicsPipeline's key: the mode and clip controls, the target mask, the blend
//            controls, the AA configuration, alpha to mask.
// 0: the member is read only by code that runs for every draw (GetGraphicsPrograms, the draw's
// push constants, the per-draw operations before the chain) or by logs, or the handler stores
// nothing.
constexpr auto MakeCxClassTable() {
	std::array<uint8_t, Pm4::CX_NUM> table {};
	for (auto& entry: table) {
		entry = ALL;
	}
	const auto range = [&](uint32_t first, uint32_t last, uint32_t step, uint8_t cls) {
		for (uint32_t offset = first; offset <= last; offset += step) {
			table[offset] = cls;
		}
	};

	// m_render_targets[slot].
	range(Pm4::CB_COLOR0_BASE, Pm4::CB_COLOR7_BASE, 15, TARGETS);
	range(Pm4::CB_COLOR0_BASE_EXT, Pm4::CB_COLOR7_BASE_EXT, 1, TARGETS);
	range(Pm4::CB_COLOR0_VIEW, Pm4::CB_COLOR7_VIEW, 15, TARGETS);
	range(Pm4::CB_COLOR0_INFO, Pm4::CB_COLOR7_INFO, 15, TARGETS);
	range(Pm4::CB_COLOR0_ATTRIB, Pm4::CB_COLOR7_ATTRIB, 15, TARGETS);
	range(Pm4::CB_COLOR0_DCC_CONTROL, Pm4::CB_COLOR7_DCC_CONTROL, 15, TARGETS);
	range(Pm4::CB_COLOR0_CMASK, Pm4::CB_COLOR7_CMASK, 15, TARGETS);
	range(Pm4::CB_COLOR0_CMASK_BASE_EXT, Pm4::CB_COLOR7_CMASK_BASE_EXT, 1, TARGETS);
	range(Pm4::CB_COLOR0_FMASK, Pm4::CB_COLOR7_FMASK, 15, TARGETS);
	range(Pm4::CB_COLOR0_FMASK_BASE_EXT, Pm4::CB_COLOR7_FMASK_BASE_EXT, 1, TARGETS);
	range(Pm4::CB_COLOR0_CLEAR_WORD0, Pm4::CB_COLOR7_CLEAR_WORD0, 15, TARGETS);
	range(Pm4::CB_COLOR0_CLEAR_WORD1, Pm4::CB_COLOR7_CLEAR_WORD1, 15, TARGETS);
	range(Pm4::CB_COLOR0_DCC_BASE, Pm4::CB_COLOR7_DCC_BASE, 15, TARGETS);
	range(Pm4::CB_COLOR0_DCC_BASE_EXT, Pm4::CB_COLOR7_DCC_BASE_EXT, 1, TARGETS);
	range(Pm4::CB_COLOR0_ATTRIB2, Pm4::CB_COLOR7_ATTRIB2, 1, TARGETS);
	range(Pm4::CB_COLOR0_ATTRIB3, Pm4::CB_COLOR7_ATTRIB3, 1, TARGETS);
	table[Pm4::CB_TARGET_MASK] = TARGETS | PIPELINE;

	// m_depth_render_target and what ResolveRenderDepthTarget reads with it.
	for (const auto offset:
	     {Pm4::DB_Z_INFO, Pm4::DB_STENCIL_INFO, Pm4::DB_Z_READ_BASE, Pm4::DB_Z_READ_BASE_HI,
	      Pm4::DB_STENCIL_READ_BASE, Pm4::DB_STENCIL_READ_BASE_HI, Pm4::DB_Z_WRITE_BASE,
	      Pm4::DB_Z_WRITE_BASE_HI, Pm4::DB_STENCIL_WRITE_BASE, Pm4::DB_STENCIL_WRITE_BASE_HI,
	      Pm4::DB_HTILE_DATA_BASE, Pm4::DB_HTILE_DATA_BASE_HI, Pm4::DB_SHADING_RATE_ENCODING,
	      Pm4::DB_DEPTH_VIEW, Pm4::DB_DEPTH_SIZE_XY, Pm4::DB_DEPTH_CLEAR, Pm4::DB_STENCIL_CLEAR,
	      Pm4::DB_STENCIL_CONTROL, Pm4::DB_RENDER_CONTROL, Pm4::DB_STENCILREFMASK,
	      Pm4::DB_STENCILREFMASK_BF, Pm4::DB_DEPTH_CONTROL}) {
		table[offset] = TARGETS;
	}
	table[Pm4::PA_SC_AA_CONFIG] = TARGETS | PIPELINE;

	// m_screen_viewport (the depth range, the guard bands, the hardware offset and the transform
	// control are fields no consumer reads; they are classed with their struct).
	range(Pm4::PA_CL_VPORT_XSCALE, Pm4::PA_CL_VPORT_ZOFFSET_15, 1, DYNAMIC);
	range(Pm4::PA_SC_VPORT_SCISSOR_0_TL, Pm4::PA_SC_VPORT_SCISSOR_15_BR, 1, DYNAMIC);
	range(Pm4::PA_SC_VPORT_ZMIN_0, Pm4::PA_SC_VPORT_ZMAX_15, 1, DYNAMIC);
	range(Pm4::PA_SC_CLIPRECT_RULE, Pm4::PA_SC_CLIPRECT_0_TL + 7u, 1, DYNAMIC);
	for (const auto offset:
	     {Pm4::PA_CL_GB_VERT_CLIP_ADJ, Pm4::PA_CL_GB_VERT_DISC_ADJ, Pm4::PA_CL_GB_HORZ_CLIP_ADJ,
	      Pm4::PA_CL_GB_HORZ_DISC_ADJ, Pm4::PA_SC_SCREEN_SCISSOR_TL, Pm4::PA_SC_SCREEN_SCISSOR_BR,
	      Pm4::PA_SC_GENERIC_SCISSOR_TL, Pm4::PA_SC_GENERIC_SCISSOR_BR,
	      Pm4::PA_SU_HARDWARE_SCREEN_OFFSET, Pm4::PA_SC_WINDOW_OFFSET, Pm4::PA_SC_WINDOW_SCISSOR_TL,
	      Pm4::PA_SC_WINDOW_SCISSOR_BR, Pm4::PA_CL_VTE_CNTL,
	      // m_scan_mode_control, m_line_width, m_depth_bounds_min/max.
	      Pm4::PA_SC_MODE_CNTL_0, Pm4::PA_SU_LINE_CNTL, Pm4::DB_DEPTH_BOUNDS_MIN,
	      Pm4::DB_DEPTH_BOUNDS_MAX,
	      // m_poly_offset.
	      Pm4::PA_SU_POLY_OFFSET_DB_FMT_CNTL, Pm4::PA_SU_POLY_OFFSET_CLAMP,
	      Pm4::PA_SU_POLY_OFFSET_FRONT_SCALE, Pm4::PA_SU_POLY_OFFSET_FRONT_OFFSET,
	      Pm4::PA_SU_POLY_OFFSET_BACK_SCALE, Pm4::PA_SU_POLY_OFFSET_BACK_OFFSET}) {
		table[offset] = DYNAMIC;
	}
	range(Pm4::CB_BLEND_RED, Pm4::CB_BLEND_ALPHA, 1, DYNAMIC); // m_blend_color.
	table[Pm4::PA_CL_CLIP_CNTL]    = DYNAMIC | PIPELINE;      // m_clip_control.
	table[Pm4::PA_SU_SC_MODE_CNTL] = DYNAMIC | PIPELINE;      // m_mode_control.

	range(Pm4::CB_BLEND0_CONTROL, Pm4::CB_BLEND0_CONTROL + 7u, 1, PIPELINE); // m_blend_control.
	// ShaderRegisters::AlphaToMask(); the rest of DB_SHADER_CONTROL feeds GetGraphicsPrograms.
	table[Pm4::DB_ALPHA_TO_MASK]  = PIPELINE;
	table[Pm4::DB_SHADER_CONTROL] = PIPELINE;

	// GetGraphicsPrograms reads these for every draw, before the chain is tried; what it makes
	// of them (the target mask of the draw, the modules, the alpha source) the consumers compare.
	range(Pm4::SPI_PS_INPUT_CNTL_0, Pm4::SPI_PS_INPUT_CNTL_31, 1, 0);
	for (const auto offset:
	     {Pm4::PA_CL_VS_OUT_CNTL, Pm4::GE_NGG_SUBGRP_CNTL, Pm4::GE_MAX_OUTPUT_PER_SUBGROUP,
	      Pm4::VGT_GS_MAX_VERT_OUT, Pm4::VGT_SHADER_STAGES_EN, Pm4::VGT_LS_HS_CONFIG,
	      Pm4::VGT_GS_OUT_PRIM_TYPE, Pm4::VGT_TF_PARAM, Pm4::VGT_PRIMITIVEID_EN,
	      Pm4::VGT_DRAW_PAYLOAD_CNTL, Pm4::PA_CL_OBJPRIM_ID_CNTL, Pm4::SPI_SHADER_COL_FORMAT,
	      Pm4::SPI_PS_INPUT_ENA, Pm4::SPI_PS_INPUT_ADDR, Pm4::SPI_PS_IN_CONTROL,
	      Pm4::SPI_BARYC_CNTL, Pm4::CB_SHADER_MASK,
	      // Read by every draw: the restart index (ResolvePrimitiveRestart; its result is
	      // compared by the pipeline keep) and, below, the user clip planes (push constants).
	      Pm4::VGT_MULTI_PRIM_IB_RESET_INDX,
	      // Read by the per-draw operations before the chain (DepthStencilCopy,
	      // ConsumeMetadataColorOperation, ResolveColorTargets) and by logs.
	      Pm4::DB_RENDER_OVERRIDE, Pm4::CB_COLOR_CONTROL,
	      // Read by logs only.
	      Pm4::DB_EQAA, Pm4::PA_SC_CENTROID_PRIORITY_0, Pm4::PA_SC_CENTROID_PRIORITY_1}) {
		table[offset] = 0;
	}
	range(Pm4::PA_CL_UCP_0_X, Pm4::PA_CL_UCP_5_W, 1, 0);
	range(Pm4::PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0, Pm4::PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0 + 15u, 1,
	      0);

	// IgnoreRegister: the handler stores nothing.
	for (const auto offset:
	     {Pm4::CB_DCC_CONTROL,
	      Pm4::DB_COUNT_CONTROL,
	      Pm4::DB_SRESULTS_COMPARE_STATE0,
	      Pm4::DB_SRESULTS_COMPARE_STATE1,
	      Pm4::DB_RENDER_OVERRIDE2,
	      Pm4::DB_DFSM_CONTROL,
	      Pm4::DB_RMI_L2_CACHE_CONTROL,
	      Pm4::CB_RMI_GL2_CACHE_CONTROL,
	      Pm4::TA_BC_BASE_ADDR,
	      Pm4::TA_BC_BASE_ADDR_HI,
	      Pm4::PA_SU_POINT_SIZE,
	      Pm4::PA_SU_POINT_MINMAX,
	      Pm4::SPI_VS_OUT_CONFIG,
	      Pm4::SPI_SHADER_POS_FORMAT,
	      Pm4::SPI_SHADER_IDX_FORMAT,
	      Pm4::VGT_GS_INSTANCE_CNT,
	      Pm4::VGT_GS_ONCHIP_CNTL,
	      Pm4::VGT_HOS_MAX_TESS_LEVEL,
	      Pm4::VGT_HOS_MIN_TESS_LEVEL,
	      Pm4::VGT_ESGS_RING_ITEMSIZE,
	      Pm4::VGT_REUSE_OFF,
	      Pm4::VGT_TESS_DISTRIBUTION,
	      Pm4::VGT_PRIMITIVEID_RESET,
	      Pm4::SPI_SHADER_Z_FORMAT,
	      Pm4::SPI_TMPRING_SIZE,
	      Pm4::PA_SC_FOV_WINDOW_LR,
	      Pm4::PA_SC_FOV_WINDOW_TB,
	      Pm4::PA_SC_FSR_ENABLE,
	      Pm4::FSR_RECURSIONS0,
	      Pm4::FSR_RECURSIONS1,
	      Pm4::PA_SC_MODE_CNTL_1,
	      Pm4::PA_SC_AA_MASK_X0Y0_X1Y0,
	      Pm4::PA_SC_AA_MASK_X0Y1_X1Y1,
	      Pm4::PA_SU_VTX_CNTL,
	      Pm4::PS_SHADER_SAMPLE_EXCLUSION_MASK,
	      Pm4::PA_SC_BINNER_CNTL_0,
	      Pm4::PA_SC_BINNER_CNTL_1,
	      Pm4::PA_SC_CONSERVATIVE_RASTERIZATION_CNTL,
	      Pm4::PA_SC_SHADER_CONTROL}) {
		table[offset] = 0;
	}

	return table;
}

// UCONFIG registers with a handler (MakeUconfigIndirectTable, pm4Handlers.cpp). Only the
// primitive type reaches a kept result (rectangle lists draw unculled and filled:
// UpdateGraphicsDynamicState, GetGraphicsPipeline); the others are read by every draw or not at
// all.
constexpr auto MakeUcClassTable() {
	std::array<uint8_t, Pm4::UC_NUM> table {};
	for (auto& entry: table) {
		entry = ALL;
	}
	table[Pm4::VGT_PRIMITIVE_TYPE] = DYNAMIC | PIPELINE;
	for (const auto offset:
	     {Pm4::GE_CNTL, Pm4::GE_USER_VGPR_EN, Pm4::VGT_INDEX_TYPE, Pm4::VGT_OBJECT_ID,
	      Pm4::GE_MULTI_PRIM_IB_RESET_EN, Pm4::GE_INDX_OFFSET,
	      // IgnoreRegister.
	      Pm4::TEXTURE_GRADIENT_FACTORS, Pm4::TEXTURE_GRADIENT_CONTROL, Pm4::IA_MULTI_VGT_PARAM,
	      Pm4::TA_CS_BC_BASE_ADDR, Pm4::TA_CS_BC_BASE_ADDR_HI, Pm4::UC_PARAMETER_OVERSUBSCRIPTION,
	      Pm4::GDS_OA_CNTL, Pm4::GDS_OA_COUNTER, Pm4::GDS_OA_ADDRESS, Pm4::GE_STEREO_CNTL}) {
		table[offset] = 0;
	}
	for (uint32_t i = 0; i < 4; ++i) {
		table[Pm4::FSR_CONTROL_POINTS_LEFT_X + i] = 0;
		table[Pm4::FSR_CONTROL_POINTS_LEFT_Y + i] = 0;
	}
	for (uint32_t i = 0; i < 2; ++i) {
		table[Pm4::FSR_ALPHA_LEFT_X + i] = 0;
		table[Pm4::FSR_ALPHA_LEFT_Y + i] = 0;
		table[Pm4::FSR_WINDOW_LEFT + i]  = 0;
	}
	return table;
}

// The packets whose handlers decide (register writes, NOP) or that touch nothing a consumer
// reads: the nine opcodes g_target_state_exempt already names, SET_BASE (two address members of
// the processor) and PFP_SYNC_ME (nothing). Every other packet moves all three serials, as it
// moves g_target_state_serial.
constexpr auto MakePacketAllTable() {
	std::array<bool, 256> table {};
	for (auto& entry: table) {
		entry = true;
	}
	for (const uint32_t opcode:
	     {uint32_t {Pm4::IT_SET_SH_REG}, uint32_t {Pm4::IT_SET_SH_REG_INDIRECT},
	      uint32_t {Pm4::IT_DRAW_INDEX_OFFSET_2}, uint32_t {Pm4::IT_DRAW_INDEX_AUTO},
	      uint32_t {Pm4::IT_DRAW_INDEX_2}, uint32_t {Pm4::IT_INDEX_BUFFER_SIZE},
	      uint32_t {Pm4::IT_INDEX_BASE}, uint32_t {Pm4::IT_INDEX_TYPE},
	      uint32_t {Pm4::IT_NUM_INSTANCES},
	      // Decided per register by the handlers.
	      uint32_t {Pm4::IT_SET_CONTEXT_REG}, uint32_t {Pm4::IT_SET_CONTEXT_REG_INDIRECT},
	      uint32_t {Pm4::IT_SET_UCONFIG_REG}, uint32_t {Pm4::IT_SET_UCONFIG_REG_INDEX},
	      uint32_t {Pm4::IT_SET_UCONFIG_REG_INDIRECT},
	      // Decided by CpOpNop: the plain NOP and the markers move nothing.
	      uint32_t {Pm4::IT_NOP},
	      // No register object and nothing a consumer reads.
	      uint32_t {Pm4::IT_SET_BASE}, uint32_t {Pm4::IT_PFP_SYNC_ME}}) {
		table[opcode] = false;
	}
	return table;
}

bool g_stats_enabled = false;
auto g_stats_interval = std::chrono::seconds(0);

const char* ClassName(uint8_t cls);

// The tables of the mode. =value: every register with a handler moves all three serials by
// value; a UCONFIG register without a remembered value moves them on every write, as every
// UCONFIG packet moves the global serial.
void ApplyModeToTables(Mode mode) {
	g_cx_class = MakeCxClassTable();
	g_uc_class = MakeUcClassTable();
	if (mode != Mode::Value) {
		return;
	}
	for (auto& cls: g_cx_class) {
		if (cls != ALL) {
			cls = ALL_BY_VALUE;
		}
	}
	for (auto& cls: g_uc_class) {
		if (cls == 0) {
			cls = ALL;
		}
	}
	g_uc_class[Pm4::VGT_PRIMITIVE_TYPE] = ALL_BY_VALUE;
}

Mode ReadMode() {
	const char* value = std::getenv("KYTY_CHAIN_CLASS");
	const auto  mode  = ParseMode(value);
	if (mode != Mode::Off) {
		std::printf("chain-class: KYTY_CHAIN_CLASS=%s\n", value);
		std::fflush(stdout);
	} else if (value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0) {
		std::printf("chain-class: KYTY_CHAIN_CLASS=\"%s\" is not 1, ab, verify or value; it stays "
		            "off\n",
		            value);
		std::fflush(stdout);
	}
	if (mode == Mode::Value) {
		// The tables are constant-initialized, so they exist before this runs.
		ApplyModeToTables(mode);
	}
	if (const char* injected = std::getenv("KYTY_CHAIN_CLASS_FAULT");
	    injected != nullptr && mode != Mode::Off) {
		char*      end    = nullptr;
		const auto offset = std::strtoul(injected, &end, 0);
		const auto cls    = end != injected && *end == ':' ? std::strtoul(end + 1, nullptr, 0) : 8ul;
		const uint8_t stripped = std::strcmp(injected, "noT") == 0   ? TARGETS
		                         : std::strcmp(injected, "noD") == 0 ? DYNAMIC
		                         : std::strcmp(injected, "noP") == 0 ? PIPELINE
		                                                             : uint8_t {0};
		if (stripped != 0) {
			// Every classified register loses the class; an unclassified one keeps moving all.
			uint32_t count = 0;
			for (auto& entry: g_cx_class) {
				if (entry != ALL && (entry & stripped) != 0) {
					entry = static_cast<uint8_t>(entry & ~stripped);
					count++;
				}
			}
			std::printf("chain-class: FAULT INJECTED by KYTY_CHAIN_CLASS_FAULT: %u context "
			            "registers lost class %s\n",
			            count, ClassName(stripped));
		} else if (offset < Pm4::CX_NUM && cls <= ALL) {
			std::printf("chain-class: FAULT INJECTED by KYTY_CHAIN_CLASS_FAULT: context register "
			            "0x%03lx has class %s instead of %s\n",
			            offset, ClassName(static_cast<uint8_t>(cls)), ClassName(g_cx_class[offset]));
			g_cx_class[offset] = static_cast<uint8_t>(cls);
		} else {
			std::printf("chain-class: KYTY_CHAIN_CLASS_FAULT=\"%s\" is not <offset>:<class 0-7>, "
			            "noT, noD or noP; ignored\n",
			            injected);
		}
		std::fflush(stdout);
	}
	if (const char* stats = std::getenv("KYTY_CHAIN_CLASS_STATS");
	    stats != nullptr && mode != Mode::Off) {
		const int seconds = std::atoi(stats);
		if (seconds > 0) {
			g_stats_enabled  = true;
			g_stats_interval = std::chrono::seconds(seconds);
		}
	}
	return mode;
}

// KYTY_CHAIN_CLASS_STATS. Only the GPU thread, which processes the PM4 stream, adds and prints.
struct Stats {
	std::array<uint32_t, Pm4::CX_NUM> cx_changed {};
	std::array<uint32_t, Pm4::CX_NUM> cx_equal {};
	std::array<uint32_t, 256>         packet_all {};
	std::array<uint32_t, static_cast<size_t>(AllReason::Count)> reason {};
	uint32_t                          primitive_type_changed = 0;
	uint32_t                          primitive_type_equal   = 0;
	uint32_t                          meta_clears            = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
Stats g_stats;

// Verify mode: the last register writes that changed a remembered value, for the exit message.
struct TracedWrite {
	uint64_t sequence   = 0;
	uint32_t offset     = 0;
	uint32_t old_value  = 0;
	uint32_t new_value  = 0;
	uint8_t  cls        = 0;
	bool     uconfig    = false;
	bool     remembered = false;
};
constexpr size_t                    TRACE_SIZE = 64;
std::array<TracedWrite, TRACE_SIZE> g_traced {};
uint64_t                            g_traced_count = 0;
std::array<uint64_t, 3>             g_verified {};
// Verify mode: kept draws whose repeated acquire had work, by the class rule only and in all.
std::array<uint64_t, 2>             g_acquire_work {};

const char* ClassName(uint8_t cls) {
	static constexpr std::array<const char*, 8> names {"none", "T",  "D",  "T+D",
	                                                   "P",    "T+P", "D+P", "all"};
	return names[cls & 7u];
}

} // namespace

Mode     g_mode     = ReadMode();
bool     g_trace    = g_mode == Mode::Verify || g_stats_enabled;
uint64_t g_targets  = 1;
uint64_t g_dynamic  = 1;
uint64_t g_pipeline = 1;
uint8_t  g_test_fault = 0;
VerifySink g_verify_sink = nullptr;

constinit std::array<uint8_t, Pm4::CX_NUM> g_cx_class   = MakeCxClassTable();
constinit std::array<uint8_t, Pm4::UC_NUM> g_uc_class   = MakeUcClassTable();
constinit const std::array<bool, 256>      g_packet_all = MakePacketAllTable();

Mode ParseMode(const char* value) noexcept {
	if (value == nullptr) return Mode::Off;
	if (std::strcmp(value, "1") == 0) return Mode::On;
	if (std::strcmp(value, "ab") == 0) return Mode::Ab;
	if (std::strcmp(value, "verify") == 0) return Mode::Verify;
	if (std::strcmp(value, "value") == 0) return Mode::Value;
	return Mode::Off;
}

Mode SetModeForTest(Mode mode) noexcept {
	const auto previous = g_mode;
	g_mode              = mode;
	g_trace             = mode == Mode::Verify || (g_stats_enabled && mode != Mode::Off);
	if ((mode == Mode::Value) != (previous == Mode::Value)) {
		ApplyModeToTables(mode);
	}
	// Records made under the other mode must not match.
	g_targets++;
	g_dynamic++;
	g_pipeline++;
	g_target_state_serial++;
	return previous;
}

void Flush(const WriteCounts& counts) noexcept {
	using Common::DebugCounters::Add;
	using Common::DebugCounters::Counter;
	if (counts.targets != 0) Add(Counter::ChainClassBumpTargets, counts.targets);
	if (counts.dynamic != 0) Add(Counter::ChainClassBumpDynamic, counts.dynamic);
	if (counts.pipeline != 0) Add(Counter::ChainClassBumpPipeline, counts.pipeline);
	if (counts.equal != 0) Add(Counter::ChainClassEqualWrites, counts.equal);
	if (counts.none != 0) Add(Counter::ChainClassNoneWrites, counts.none);
}

void BumpAll(AllReason reason, uint32_t detail) noexcept {
	if (g_test_fault != 0) [[unlikely]] {
		// Tests of the two moves below: the fault leaves one of them out.
		if ((reason == AllReason::Packet && (g_test_fault & FAULT_PACKET) != 0) ||
		    (reason == AllReason::BufferInit && (g_test_fault & FAULT_BUFFER_INIT) != 0)) {
			return;
		}
	}
	g_targets++;
	g_dynamic++;
	g_pipeline++;
	Common::DebugCounters::Add(Common::DebugCounters::Counter::ChainClassBumpAll);
	if (g_stats_enabled) [[unlikely]] {
		g_stats.reason[static_cast<size_t>(reason)]++;
		if (reason == AllReason::Packet) {
			g_stats.packet_all[detail & 0xffu]++;
		}
	}
}

void TraceChanged(bool uconfig, uint32_t offset, uint64_t old, bool remembered, uint32_t value,
                  uint8_t cls) noexcept {
	if (g_stats_enabled) {
		if (uconfig) {
			g_stats.primitive_type_changed += offset == Pm4::VGT_PRIMITIVE_TYPE ? 1u : 0u;
		} else {
			g_stats.cx_changed[offset]++;
		}
	}
	auto& entry      = g_traced[g_traced_count % TRACE_SIZE];
	entry.sequence   = g_traced_count++;
	entry.offset     = offset;
	entry.old_value  = static_cast<uint32_t>(old);
	entry.new_value  = value;
	entry.cls        = cls;
	entry.uconfig    = uconfig;
	entry.remembered = remembered;
}

void TraceNone(RegisterShadow& shadow, uint32_t offset, uint32_t value) noexcept {
	uint64_t old = 0;
	if (shadow.WriteCx(offset, value, &old)) {
		TraceChanged(false, offset, old, shadow.Remembered(old), value, 0);
	} else if (g_stats_enabled) {
		g_stats.cx_equal[offset]++;
	}
}

void TraceEqual(bool uconfig, uint32_t offset) noexcept {
	if (!g_stats_enabled) {
		return;
	}
	if (uconfig) {
		g_stats.primitive_type_equal++;
	} else {
		g_stats.cx_equal[offset]++;
	}
}

void NoteMetaClear() noexcept {
	if ((g_test_fault & FAULT_META_CLEAR) != 0) [[unlikely]] {
		return;
	}
	g_targets++;
	Common::DebugCounters::Add(Common::DebugCounters::Counter::ChainClassBumpTargets);
	if (g_stats_enabled) [[unlikely]] {
		g_stats.meta_clears++;
	}
}

void NoteVerified(uint8_t consumer, bool by_class_only) noexcept {
	using Common::DebugCounters::Counter;
	const auto index = static_cast<size_t>(std::countr_zero(consumer)) % g_verified.size();
	Common::DebugCounters::Add(Counter::ChainClassVerified);
	if (by_class_only) {
		static constexpr std::array counters {Counter::ChainClassVerifiedTargets,
		                                      Counter::ChainClassVerifiedDynamic,
		                                      Counter::ChainClassVerifiedPipeline};
		Common::DebugCounters::Add(counters[index]);
	}
	auto& count = g_verified[index];
	count++;
	const auto total = g_verified[0] + g_verified[1] + g_verified[2];
	if (std::has_single_bit(total) && total >= 1024) {
		std::printf("chain-class verify: %llu kept results checked (targets %llu, dynamic %llu, "
		            "pipeline %llu), no difference; repeated acquires that had work a kept draw "
		            "defers: %llu of the draws kept by class only, %llu of all kept draws\n",
		            static_cast<unsigned long long>(total),
		            static_cast<unsigned long long>(g_verified[0]),
		            static_cast<unsigned long long>(g_verified[1]),
		            static_cast<unsigned long long>(g_verified[2]),
		            static_cast<unsigned long long>(g_acquire_work[0]),
		            static_cast<unsigned long long>(g_acquire_work[1]));
		std::fflush(stdout);
	}
}

void NoteVerifyAcquireWork(bool by_class_only, const char* text) noexcept {
	g_acquire_work[1]++;
	if (!by_class_only) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::ChainClassVerifiedAcquireWork);
	if (g_acquire_work[0]++ < 16) {
		std::printf("chain-class verify: note %llu: the acquire repeated for a draw kept by class "
		            "found work that =1 leaves to the next acquiring draw:%s (kept targets checked "
		            "so far %llu)\n",
		            static_cast<unsigned long long>(g_acquire_work[0]), text,
		            static_cast<unsigned long long>(g_verified[0]));
		std::fflush(stdout);
	}
}

const char* DescribeForVerify(uint8_t consumer) noexcept {
	static std::string text;
	char               line[160];
	std::snprintf(line, sizeof(line),
	              "serials: global %llu, targets %llu, dynamic %llu, pipeline %llu; checked before: "
	              "targets %llu, dynamic %llu, pipeline %llu",
	              static_cast<unsigned long long>(g_target_state_serial),
	              static_cast<unsigned long long>(g_targets),
	              static_cast<unsigned long long>(g_dynamic),
	              static_cast<unsigned long long>(g_pipeline),
	              static_cast<unsigned long long>(g_verified[0]),
	              static_cast<unsigned long long>(g_verified[1]),
	              static_cast<unsigned long long>(g_verified[2]));
	text = line;
	text += "; last changed register writes, oldest first ('*': did not move this consumer's "
	        "serial):";
	const auto count = std::min<uint64_t>(g_traced_count, 24);
	if (count == 0) {
		text += " none";
	}
	for (uint64_t i = g_traced_count - count; i < g_traced_count; i++) {
		const auto& entry = g_traced[i % TRACE_SIZE];
		// A render-target register moves only the targets serial; the others follow it.
		const bool moved = (entry.cls & (consumer | TARGETS)) != 0;
		if (entry.remembered) {
			std::snprintf(line, sizeof(line), " %s%s 0x%03x %08x->%08x (%s)", moved ? "" : "*",
			              entry.uconfig ? "uc" : "cx", entry.offset, entry.old_value,
			              entry.new_value, ClassName(entry.cls));
		} else {
			std::snprintf(line, sizeof(line), " %s%s 0x%03x ?->%08x (%s)", moved ? "" : "*",
			              entry.uconfig ? "uc" : "cx", entry.offset, entry.new_value,
			              ClassName(entry.cls));
		}
		text += line;
	}
	return text.c_str();
}

void MaybePrintStats() noexcept {
	if (!g_stats_enabled) [[likely]] {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - g_stats.last < g_stats_interval) {
		return;
	}
	const double seconds = std::chrono::duration<double>(now - g_stats.last).count();
	std::string  text;
	char         line[200];
	std::snprintf(line, sizeof(line),
	              "chain-class stats: %.1f s, active=%d, serials T %llu D %llu P %llu\n", seconds,
	              Active() ? 1 : 0, static_cast<unsigned long long>(g_targets),
	              static_cast<unsigned long long>(g_dynamic),
	              static_cast<unsigned long long>(g_pipeline));
	text += line;
	// The registers with the most changed writes, then those with the most equal writes.
	struct Row {
		uint32_t offset;
		uint32_t changed;
		uint32_t equal;
	};
	std::vector<Row> rows;
	for (uint32_t offset = 0; offset < Pm4::CX_NUM; offset++) {
		if (g_stats.cx_changed[offset] != 0 || g_stats.cx_equal[offset] != 0) {
			rows.push_back({offset, g_stats.cx_changed[offset], g_stats.cx_equal[offset]});
		}
	}
	std::ranges::sort(rows, [](const Row& a, const Row& b) {
		return a.changed != b.changed ? a.changed > b.changed : a.equal > b.equal;
	});
	text += "  cx registers (offset class changed equal), by changed writes:";
	for (size_t i = 0; i < rows.size() && i < 48; i++) {
		std::snprintf(line, sizeof(line), "%s 0x%03x %s %u %u;", i % 6 == 0 ? "\n   " : "",
		              rows[i].offset, ClassName(g_cx_class[rows[i].offset]), rows[i].changed,
		              rows[i].equal);
		text += line;
	}
	std::snprintf(line, sizeof(line), "\n  uc VGT_PRIMITIVE_TYPE changed %u equal %u\n",
	              g_stats.primitive_type_changed, g_stats.primitive_type_equal);
	text += line;
	static constexpr std::array<const char*, static_cast<size_t>(AllReason::Count)> reasons {
	    "packet",      "unclassified-register", "reset",      "context-state",
	    "buffer-init", "user-data",             "custom-nop", "command"};
	text += "  all-serial bumps by reason:";
	for (size_t i = 0; i < reasons.size(); i++) {
		std::snprintf(line, sizeof(line), " %s %u;", reasons[i], g_stats.reason[i]);
		text += line;
	}
	std::snprintf(line, sizeof(line), " pending HTile clears (targets serial only) %u;",
	              g_stats.meta_clears);
	text += line;
	text += "\n  by opcode:";
	for (uint32_t opcode = 0; opcode < 256; opcode++) {
		if (g_stats.packet_all[opcode] != 0) {
			std::snprintf(line, sizeof(line), " 0x%02x %u;", opcode, g_stats.packet_all[opcode]);
			text += line;
		}
	}
	text += '\n';
	std::fputs(text.c_str(), stdout);
	std::fflush(stdout);
	g_stats      = {};
	g_stats.last = now;
}

} // namespace Libs::Graphics::ChainClass
