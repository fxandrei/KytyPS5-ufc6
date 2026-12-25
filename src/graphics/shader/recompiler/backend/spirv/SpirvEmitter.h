#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// The float mode (FloatExact, FloatRelaxed, FloatRelaxedExactCompare, FloatRelaxedHostFlush).
	// Not exact: native float ops, so NaN, signed-zero and denormal results may differ from the
	// guest. One byte with the values 0 and 1 of the bool it was, so the shader store header of
	// those two is unchanged.
	uint8_t relaxed_float = 0;
	// DS_INC/DS_DEC with an all-ones limit run as one native atomic add or subtract
	// (KYTY_GDS_FIX=1, A/B experiment; off emits the compare-exchange loop for every limit).
	bool inc_dec_add = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
};

inline constexpr Profile DefaultProfile {};

// Profile::relaxed_float (--relaxed-shader-float, KYTY_RELAXED_FLOAT).
// FloatExact: the guest's rules are emitted (denormal operands of compute compares, 1/x, sqrt,
// 1/sqrt and log2 flushed to signed zero; min, max and median with the guest's NaN and
// signed-zero results; sin(-0) = -0).
// FloatRelaxed: none of those sequences; NMin/NMax, the operand as it is, fract for sin.
// FloatRelaxedExactCompare: FloatRelaxed, but the operands of compares are flushed as in the
// exact mode, so a compare, and with it a branch or a loop exit, sees the exact mode's operands
// unless they came out of one of the other changed operations.
// FloatRelaxedHostFlush: FloatRelaxed, and the module declares DenormFlushToZero for 32-bit
// floats where the guest flushes them: the host then must flush denormal results and may flush
// denormal operands. Needs shaderDenormFlushToZeroFloat32 and an independent 32-bit setting.
inline constexpr uint8_t FloatExact               = 0;
inline constexpr uint8_t FloatRelaxed             = 1;
inline constexpr uint8_t FloatRelaxedExactCompare = 2;
inline constexpr uint8_t FloatRelaxedHostFlush    = 3;
inline constexpr uint8_t FloatModeCount           = 4;
// Emitter sites since the process started at which a relaxed mode left out or replaced exact
// code (one per skipped flush, native min or max, 64-bit min or max, sin without its fixup),
// and modules that declared DenormFlushToZero. Proof that the mode reached the emitter.
uint64_t RelaxedFloatSites();
uint64_t HostFlushModules();
// The float mode of the profile the renderer compiles with (set once by the pipeline cache),
// for run identity in perf.csv.
void    ReportFloatMode(uint8_t mode);
uint8_t ReportedFloatMode();

// KYTY_LOOP_GUARD=<N> (2026-12-11, diagnostic and mitigation, default off). Every invocation
// counts its passes through loop headers. Past N, each branch that can leave a loop takes the exit,
// and the invocation reports the program hash at its return into the fault buffer's words after
// the page bitmap (LoopGuardWords). For the 4K device losses, where one command buffer never
// finishes (a GPU loop bound read from bad data is the leading suspect). 0 = off. Programs read N
// from guard word [3] at entry, so the shader store header only records that the guard is on.
uint32_t LoopGuardLimit();
// Fault-buffer words after the page bitmap: [0] hash low, [1] hash high, [2] invocations past N,
// [3] N (written by the host).
inline constexpr uint32_t LoopGuardWords = 4;

// KYTY_LOOP_GUARD_HASH=<hex>[,<hex>...] (2026-12-23, diagnostic, default unset). With
// KYTY_LOOP_GUARD on, a set (non-blank) list guards only the programs with those hashes; every
// other program emits the SPIR-V of a guard-off build, so the shader store keeps its header and
// records. The store neither loads nor writes the listed programs' module records, which therefore
// compile again with the guard and never stand in for unguarded SPIR-V. Unset or blank: every
// program is guarded, as before.
struct LoopGuardFilter {
	bool                  selective = false; // The list is set: only `hashes` are guarded.
	std::vector<uint64_t> hashes;            // Sorted, unique.
	uint32_t              rejected  = 0;     // Tokens that are not 1 to 16 hex digits.
};
// Tokens split at commas, semicolons and blanks; each is hex with an optional 0x.
LoopGuardFilter ParseLoopGuardFilter(const char* text);
// KYTY_LOOP_GUARD_HASH, read once.
const LoopGuardFilter& LoopGuardHashFilter();
// Whether a program with this hash gets the guard (if it has a loop).
bool LoopGuardProgram(uint64_t hash);
// Whether the guard is on with a list that names this hash: the shader store skips it.
bool LoopGuardHashListed(uint64_t hash);

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
