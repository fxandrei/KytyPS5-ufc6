#ifndef KYTY_GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_CHAIN_CLASS_H_
#define KYTY_GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_CHAIN_CLASS_H_

#include "common/flipStats.h"
#include "graphics/guest_gpu/pm4.h"

#include <array>
#include <cstdint>

// KYTY_FLIP_STATS (measurement only): what a PM4 packet and a register write are to the draw
// chain (g_target_state_serial, renderDraw.cpp). Nothing here decides anything in the emulator.
//
// The register classes are PROVISIONAL. They say which of the chain's three consumers reads the
// decoded value of a context register directly:
//   Targets  - the render-target resolve the target memo skips (ResolveRenderColorTarget,
//              ResolveRenderDepthTarget, ResolveColorTargets, the sample-count check of
//              PrepareDrawRenderState)
//   Dynamic  - UpdateGraphicsDynamicState
//   Pipeline - GetGraphicsPrograms / GetGraphicsPipeline
// derived from which HW::Context getter each of those functions calls (tools/cx_setters.py lists
// the setter behind every register). Readers reached through helpers were not followed, so a
// register may be read by a class not listed here. Registers without an entry are Unclassified
// and count as all three; the detail file keeps writes and changes per register offset, so the
// counts can be re-aggregated with a corrected table.
namespace Libs::Graphics::ChainClass {

using Common::FlipStats::RegAll;
using Common::FlipStats::RegDynamic;
using Common::FlipStats::RegPipeline;
using Common::FlipStats::RegTargets;
using Common::FlipStats::RegUnclassified;

static_assert(Common::FlipStats::CxRegisters == Pm4::CX_NUM);
static_assert(Common::FlipStats::UcRegisters == Pm4::UC_NUM);

constexpr std::array<uint8_t, Pm4::CX_NUM> MakeContextClassTable() {
	std::array<uint8_t, Pm4::CX_NUM> table {};
	for (auto& entry: table) {
		entry = RegAll | RegUnclassified;
	}
	const auto range = [&](uint32_t first, uint32_t last, uint8_t reg_class) {
		for (uint32_t offset = first; offset <= last; offset++) {
			table[offset] = reg_class;
		}
	};
	constexpr uint8_t T = RegTargets, D = RegDynamic, P = RegPipeline;

	// Colour targets (HW::Context::m_render_targets, every setter stamps the target): resolved by
	// ResolveRenderColorTarget; their formats are pipeline key.
	range(Pm4::CB_COLOR0_BASE, Pm4::CB_COLOR7_DCC_BASE, T | P);
	range(Pm4::CB_COLOR0_BASE_EXT, Pm4::CB_COLOR7_ATTRIB3, T | P);
	table[Pm4::CB_TARGET_MASK]   = T | P;
	table[Pm4::CB_COLOR_CONTROL] = T;
	// Depth target (m_depth_render_target) and what ResolveRenderDepthTarget reads with it.
	for (const auto offset:
	     {Pm4::DB_Z_INFO, Pm4::DB_STENCIL_INFO, Pm4::DB_Z_READ_BASE, Pm4::DB_STENCIL_READ_BASE,
	      Pm4::DB_Z_WRITE_BASE, Pm4::DB_STENCIL_WRITE_BASE, Pm4::DB_Z_READ_BASE_HI,
	      Pm4::DB_STENCIL_READ_BASE_HI, Pm4::DB_Z_WRITE_BASE_HI, Pm4::DB_STENCIL_WRITE_BASE_HI,
	      Pm4::DB_HTILE_DATA_BASE, Pm4::DB_HTILE_DATA_BASE_HI, Pm4::DB_SHADING_RATE_ENCODING,
	      Pm4::DB_DEPTH_VIEW, Pm4::DB_DEPTH_SIZE_XY, Pm4::DB_RENDER_CONTROL, Pm4::DB_DEPTH_CONTROL,
	      Pm4::DB_STENCIL_CONTROL, Pm4::DB_STENCILREFMASK, Pm4::DB_STENCILREFMASK_BF,
	      Pm4::DB_DEPTH_CLEAR, Pm4::DB_STENCIL_CLEAR, Pm4::DB_RENDER_OVERRIDE}) {
		table[offset] = T;
	}
	// Viewport, scissor, guard band, clip rectangles and window offset (m_screen_viewport):
	// dynamic state, and GetGraphicsPrograms reads the viewport.
	table[Pm4::PA_SC_SCREEN_SCISSOR_TL]      = D | P;
	table[Pm4::PA_SC_SCREEN_SCISSOR_BR]      = D | P;
	table[Pm4::PA_SC_WINDOW_OFFSET]          = D | P;
	table[Pm4::PA_SC_WINDOW_SCISSOR_TL]      = D | P;
	table[Pm4::PA_SC_WINDOW_SCISSOR_BR]      = D | P;
	table[Pm4::PA_SU_HARDWARE_SCREEN_OFFSET] = D | P;
	table[Pm4::PA_SC_GENERIC_SCISSOR_TL]     = D | P;
	table[Pm4::PA_SC_GENERIC_SCISSOR_BR]     = D | P;
	table[Pm4::PA_CL_VTE_CNTL]               = D | P;
	range(Pm4::PA_SC_CLIPRECT_RULE, Pm4::PA_SC_CLIPRECT_0_TL + 7u, D | P);
	range(Pm4::PA_SC_VPORT_SCISSOR_0_TL, Pm4::PA_SC_VPORT_SCISSOR_15_BR, D | P);
	range(Pm4::PA_SC_VPORT_ZMIN_0, Pm4::PA_SC_VPORT_ZMAX_15, D | P);
	range(Pm4::PA_CL_VPORT_XSCALE, Pm4::PA_CL_VPORT_ZOFFSET_15, D | P);
	range(Pm4::PA_CL_GB_VERT_CLIP_ADJ, Pm4::PA_CL_GB_HORZ_DISC_ADJ, D | P);
	table[Pm4::PA_CL_CLIP_CNTL]    = D | P;
	table[Pm4::PA_SU_SC_MODE_CNTL] = D | P;
	table[Pm4::PA_SC_MODE_CNTL_0]  = D;
	table[Pm4::PA_SU_LINE_CNTL]    = D;
	range(Pm4::CB_BLEND_RED, Pm4::CB_BLEND_ALPHA, D);
	table[Pm4::DB_DEPTH_BOUNDS_MIN] = D;
	table[Pm4::DB_DEPTH_BOUNDS_MAX] = D;
	range(Pm4::PA_SU_POLY_OFFSET_DB_FMT_CNTL, Pm4::PA_SU_POLY_OFFSET_BACK_OFFSET, D);
	// Pipeline key and program lookup only.
	range(Pm4::CB_BLEND0_CONTROL, Pm4::CB_BLEND0_CONTROL + 7u, P);
	table[Pm4::PA_SC_AA_CONFIG] = T | P; // the raster sample count also filters attachments
	// The shader registers (m_sh_regs) and the stage enables.
	range(Pm4::SPI_PS_INPUT_CNTL_0, Pm4::SPI_PS_INPUT_CNTL_31, P);
	for (const auto offset:
	     {Pm4::PA_CL_VS_OUT_CNTL, Pm4::GE_NGG_SUBGRP_CNTL, Pm4::GE_MAX_OUTPUT_PER_SUBGROUP,
	      Pm4::VGT_GS_MAX_VERT_OUT, Pm4::VGT_GS_OUT_PRIM_TYPE, Pm4::VGT_PRIMITIVEID_EN,
	      Pm4::VGT_DRAW_PAYLOAD_CNTL, Pm4::PA_CL_OBJPRIM_ID_CNTL, Pm4::VGT_LS_HS_CONFIG,
	      Pm4::VGT_TF_PARAM, Pm4::SPI_SHADER_COL_FORMAT, Pm4::SPI_PS_INPUT_ENA,
	      Pm4::SPI_PS_INPUT_ADDR, Pm4::SPI_PS_IN_CONTROL, Pm4::SPI_BARYC_CNTL, Pm4::CB_SHADER_MASK,
	      Pm4::DB_SHADER_CONTROL, Pm4::DB_ALPHA_TO_MASK, Pm4::VGT_SHADER_STAGES_EN}) {
		table[offset] = P;
	}
	// Primitive restart index: ResolvePrimitiveRestart (draw) and the pipeline's restart enable.
	table[Pm4::VGT_MULTI_PRIM_IB_RESET_INDX] = D | P;
	// Sample locations and EQAA: stored, read by diagnostics only.
	range(Pm4::PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0, Pm4::PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0 + 15u, 0);
	table[Pm4::PA_SC_CENTROID_PRIORITY_0] = 0;
	table[Pm4::PA_SC_CENTROID_PRIORITY_1] = 0;
	table[Pm4::DB_EQAA]                   = 0;
	// Not listed, so Unclassified: the user clip planes (ExecutePreparedDraw reads them per draw)
	// and every register without a handler of its own.
	return table;
}

inline constexpr std::array<uint8_t, Pm4::CX_NUM> CONTEXT_CLASS = MakeContextClassTable();

// UCONFIG registers the handlers decode (pm4Handlers.cpp, MakeUconfigIndirectTable).
[[nodiscard]] constexpr uint8_t UconfigClass(uint32_t offset) noexcept {
	switch (offset) {
		case Pm4::VGT_PRIMITIVE_TYPE: return RegDynamic | RegPipeline;
		case Pm4::GE_MULTI_PRIM_IB_RESET_EN: return RegDynamic | RegPipeline;
		// Index state and the object id are read by the draw itself, not by the chain's consumers.
		case Pm4::VGT_INDEX_TYPE:
		case Pm4::GE_INDX_OFFSET:
		case Pm4::VGT_OBJECT_ID: return 0;
		default: return RegAll | RegUnclassified;
	}
}

struct PacketClass {
	Common::FlipStats::PacketKind kind;
	Common::FlipStats::Bucket     bucket;
	uint32_t                      code;
};

// `packet` points at the header; `exempt` is g_target_state_exempt[opcode]; `async_queue` is
// CommandProcessor::IsAsyncComputeQueue().
[[nodiscard]] constexpr PacketClass ClassifyPacket(const uint32_t* packet, bool exempt,
                                                   bool async_queue) noexcept {
	using Common::FlipStats::Bucket;
	using Common::FlipStats::PacketKind;
	const uint32_t header = packet[0];
	const uint32_t opcode = (header >> 8u) & 0xffu;
	if (exempt) {
		const bool draw = opcode == Pm4::IT_DRAW_INDEX_2 || opcode == Pm4::IT_DRAW_INDEX_AUTO ||
		                  opcode == Pm4::IT_DRAW_INDEX_OFFSET_2;
		return {draw && !async_queue ? PacketKind::ExemptDraw : PacketKind::Exempt, Bucket::Other,
		        opcode};
	}
	if (async_queue) {
		return {PacketKind::Other, Bucket::Async, Common::FlipStats::CodeAsync + opcode};
	}
	switch (opcode) {
		case Pm4::IT_SET_CONTEXT_REG: return {PacketKind::Register, Bucket::SetCtx, opcode};
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			return {PacketKind::Register, Bucket::CtxIndirect, opcode};
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT:
			return {PacketKind::Register, Bucket::UcIndirect, opcode};
		case Pm4::IT_SET_UCONFIG_REG:
		case Pm4::IT_SET_UCONFIG_REG_INDEX:
			// A driver tag (flip, wait, workload marker, queue reset) rides on this register; the
			// handler decides by R and the queue, so every such packet is taken as a tag here.
			if (packet[1] == Pm4::SQ_THREAD_TRACE_USERDATA_2) {
				const uint32_t tag = KYTY_PM4_LEN(header) >= 3u ? packet[2] >> 24u : 0u;
				return {tag == (Pm4::USERDATA_TAG_RESET_QUEUE >> 24u) ? PacketKind::Forget
				                                                       : PacketKind::Other,
				        Bucket::UcTag, Common::FlipStats::CodeUcTag + tag};
			}
			return {PacketKind::Register, Bucket::Uconfig, opcode};
		case Pm4::IT_NOP: {
			const uint32_t r = KYTY_PM4_R(header);
			// The context-state and PSSR packets replace register state.
			const bool forget = r == Pm4::R_CONTEXT_STATE || r == Pm4::R_PSSR;
			return {forget ? PacketKind::Forget : PacketKind::Neutral, Bucket::Nop,
			        Common::FlipStats::CodeNop + r};
		}
		case Pm4::IT_CLEAR_STATE: return {PacketKind::Forget, Bucket::Other, opcode};
		case Pm4::IT_DISPATCH_DIRECT:
		case Pm4::IT_DISPATCH_INDIRECT: return {PacketKind::Other, Bucket::Dispatch, opcode};
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_MULTI_INST:
		case Pm4::IT_DISPATCH_DRAW: return {PacketKind::BreakingDraw, Bucket::DrawOp, opcode};
		default: return {PacketKind::Other, Bucket::Other, opcode};
	}
}

} // namespace Libs::Graphics::ChainClass

#endif /* KYTY_GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_CHAIN_CLASS_H_ */
