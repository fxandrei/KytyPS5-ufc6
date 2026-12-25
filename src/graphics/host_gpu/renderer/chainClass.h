#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHAINCLASS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHAINCLASS_H_

#include "common/abSwitch.h"
#include "graphics/guest_gpu/pm4.h"

#include <array>
#include <cstdint>

// KYTY_CHAIN_CLASS=1|ab|verify|value (2026-12-24, default off until measured): when the draw chain
// (AbSwitch DRAW_CHAIN, DRAW_CHAIN_DYNAMIC, DRAW_CHAIN_PIPELINE) stops keeping.
//
// The chain keeps three results of a draw for the next one: the resolved and acquired render
// targets (TakeTargetMemo, renderDraw.cpp), the dynamic state (ExecutePreparedDraw) and the
// pipeline (PipelineCache::GetGraphicsPipeline). All three are dropped when g_target_state_serial
// moves, and every packet outside nine exempt opcodes moves it: in UFC 6's fight a
// SET_CONTEXT_REG_INDIRECT precedes nearly every draw, so about half of the draws recompute all
// three although nothing they depend on changed.
//
// With the switch on there is one serial per consumer, and it moves only
//  - when a context or UCONFIG register that the consumer reads (its class, the table below) is
//    written with a raw value other than the last one written to that offset;
//  - when the registers change outside the register handlers (queue reset, context-state push,
//    pop and clear) or the command buffer is bound to a processor's registers (BufferInit);
//  - for every packet that is not a register write, a draw, a plain NOP, a marker, SET_BASE or
//    PFP_SYNC_ME: as today;
//  - the targets' serial also when an HTile clear becomes pending (TextureCache::ClearMeta): the
//    next draw applies it while it acquires its targets, which a kept draw does not do. Without
//    the switch the packet that carried the clear (a dispatch, a DMA fill) moves the serial.
// The register handlers always run; nothing new is cached. The chain's own other conditions (the
// open rendering instance, the texture cache's structure generation, the bound targets) are as
// before.
//
// Why the raw value decides: every context-register handler stores a function of (offset, value)
// into bits that no other offset's handler stores, so writing the value a register already has
// changes nothing; anything else that writes HW::Context forgets the remembered values
// (RegisterShadow::Forget). tests/ShaderRecompilerComputeTests.cpp --chain-class-only checks the
// first claim for every pair of handlers.
//
//   =1       on.
//   =ab      on while AbSwitch bit 39 is set (RECORD_BINDINGS_PAYLOAD, which no code reads;
//            KYTY_VBLANK_ALT and the =ab modes of KYTY_CX_REGS_CLEAN, KYTY_RESOLVE_MULTI,
//            KYTY_READBACK_GUEST_WAIT and KYTY_UNMAP_TARGETED must stay unset). Both serial
//            families count all the time and every record holds both, so the rule can change
//            between two draws.
//   =verify  on, and every result the class rule keeps is worked out again the old way and
//            compared (the targets from the registers, the dynamic state, the pipeline key): the
//            first difference prints one line with the consumer, the field and the last register
//            writes that did not move that consumer's serial, and exits.
//   =value   a measurement arm: on, with one class. Every context register with a handler and
//            the primitive type move all three serials when their value changes and none when it
//            does not; the other UCONFIG registers move all three on every write. Against =1 it
//            separates "the value did not change" from "the register is another consumer's".
// KYTY_CHAIN_CLASS_STATS=<seconds> (diagnostic, with the switch on): every interval, the registers
// by changed and equal writes and the opcodes that moved all three serials.
// KYTY_CHAIN_CLASS_FAULT=<offset>:<class> (the negative control of the verify mode, never for
// use; with the switch on): that context register gets the class 0-7 (T = 1, D = 2, P = 4)
// instead of its own. A =verify run with a wrong class must exit, e.g. 0x200:2 (DB_DEPTH_CONTROL
// as dynamic state).
// KYTY_CHAIN_CLASS_FAULT=noT | noD | noP: every classified context register loses that class, so
// the first changed value of any such register inside a chain must end a =verify run in that
// consumer's check ("targets:", "dynamic state:", "pipeline:"): one control per verifier that
// does not depend on which single register a game happens to change.
namespace Libs::Graphics::ChainClass {

// The consumers a register feeds. A render-target register needs only TARGETS: the other two are
// kept only by a draw that took the targets.
inline constexpr uint8_t TARGETS  = 1;
inline constexpr uint8_t DYNAMIC  = 2;
inline constexpr uint8_t PIPELINE = 4;
inline constexpr uint8_t ALL      = 7;
// =value only: all three serials, when the value changes (ALL alone is "on every write").
inline constexpr uint8_t ALL_BY_VALUE = 0x0f;

enum class Mode : uint8_t {
	Off,    // Unset, "0" or any value not listed here.
	On,     // "1"
	Ab,     // "ab"
	Verify, // "verify"
	Value,  // "value"
};

// Why all three serials moved (KYTY_CHAIN_CLASS_STATS).
enum class AllReason : uint8_t {
	Packet,       // A packet that is not classified per register.
	Register,     // A changed write of a register without a class.
	Reset,        // CommandProcessor::Reset or ResetQueue.
	ContextState, // Context-state clear, push or pop.
	BufferInit,   // The command buffer was bound to a processor's registers.
	UserData,     // A tagged SQ_THREAD_TRACE_USERDATA_2 operation (flip, reset queue, ...).
	CustomNop,    // A NOP with a custom code other than the markers.
	Command,      // Work another thread sent to the GPU thread, run between two packets.
	Count
};

extern Mode     g_mode;
extern bool     g_trace; // Verify mode or the statistics: the slow notes below.
extern uint64_t g_targets;
extern uint64_t g_dynamic;
extern uint64_t g_pipeline;
// Per context-register offset; ALL where nothing is listed. Not const: a test declassifies one
// register to see the verify mode fire.
extern std::array<uint8_t, Pm4::CX_NUM> g_cx_class;
// Per UCONFIG offset. Only VGT_PRIMITIVE_TYPE has a remembered value: every other offset is
// either read by no consumer (0) or moves all three serials on every write. Not const: =value
// has its own tables.
extern std::array<uint8_t, Pm4::UC_NUM> g_uc_class;
// Per opcode: whether the packet loop moves all three serials (the register-write packets and
// the NOP decide in their handlers).
extern const std::array<bool, 256> g_packet_all;

[[nodiscard]] Mode ParseMode(const char* value) noexcept;
// Tests only: replaces the mode read from the environment and returns the previous one.
Mode SetModeForTest(Mode mode) noexcept;
// Tests only: leaves out one of the serial moves, to see the test of that move fail.
inline constexpr uint8_t FAULT_META_CLEAR    = 1; // NoteMetaClear does nothing.
inline constexpr uint8_t FAULT_CONTEXT_STATE = 2; // Context-state push, pop and clear move nothing.
inline constexpr uint8_t FAULT_PACKET        = 4; // No packet moves all three serials.
inline constexpr uint8_t FAULT_BUFFER_INIT   = 8; // BufferInit moves nothing.
extern uint8_t           g_test_fault;
// Tests only: when set, the verify mode hands a kept result that differs to this function
// instead of ending the process, and the draw goes on (with the result worked out now where the
// check has one). A test reads from it which consumers depend on a register.
using VerifySink = void (*)(uint8_t consumer, const char* text);
extern VerifySink g_verify_sink;

// Whether the remembered values and the class serials are maintained.
[[nodiscard]] inline bool Tracking() noexcept {
	return g_mode != Mode::Off;
}

// Whether the consumers decide by their class serial now.
[[nodiscard]] inline bool Active() noexcept {
	return g_mode != Mode::Off &&
	       (g_mode != Mode::Ab ||
	        Common::AbSwitch::Enabled(Common::AbSwitch::RECORD_BINDINGS_PAYLOAD));
}

[[nodiscard]] inline bool Verifying() noexcept {
	return g_mode == Mode::Verify;
}

// What a consumer records with its result: the global serial and its class serial then.
struct Stamp {
	uint64_t global = 0;
	uint64_t cls    = 0;
};

// Whether a record made at `stamp` still holds, by the rule in force now. `by_class_only` (when
// given) is set for a record that holds by its class serial although the global serial moved: the
// draws this switch adds to the chain.
[[nodiscard]] inline bool Holds(const Stamp& stamp, uint64_t global_now, uint64_t class_now,
                                bool* by_class_only = nullptr) noexcept {
	if (g_mode == Mode::Off) [[likely]] {
		return stamp.global == global_now;
	}
	if (!Active()) {
		return stamp.global == global_now;
	}
	const bool holds = stamp.cls == class_now;
	if (by_class_only != nullptr) {
		*by_class_only = holds && stamp.global != global_now;
	}
	return holds;
}

// The last raw value written to each context register of one command processor, and to
// VGT_PRIMITIVE_TYPE. An entry is the epoch in its high half and the value in its low half, so
// forgetting every value is one addition and a zeroed entry never matches.
class RegisterShadow {
public:
	// Remembers the value; false when the register already had it. `old` receives the previous
	// entry (its high half is zero or stale when nothing was remembered).
	[[nodiscard]] bool WriteCx(uint32_t offset, uint32_t value, uint64_t* old = nullptr) noexcept {
		const uint64_t entry = m_epoch | value;
		auto&          slot  = m_cx[offset];
		if (slot == entry) {
			return false;
		}
		if (old != nullptr) {
			*old = slot;
		}
		slot = entry;
		return true;
	}
	[[nodiscard]] bool WritePrimitiveType(uint32_t value, uint64_t* old = nullptr) noexcept {
		const uint64_t entry = m_epoch | value;
		if (m_primitive_type == entry) {
			return false;
		}
		if (old != nullptr) {
			*old = m_primitive_type;
		}
		m_primitive_type = entry;
		return true;
	}
	// Whether `entry` (as WriteCx returned it) was a remembered value.
	[[nodiscard]] bool Remembered(uint64_t entry) const noexcept {
		return (entry & ~uint64_t {0xffffffffu}) == m_epoch;
	}
	// The registers changed behind the handlers.
	void Forget() noexcept {
		m_epoch += EPOCH_STEP;
		if (m_epoch == 0) {
			m_cx.fill(0);
			m_primitive_type = 0;
			m_epoch          = EPOCH_STEP;
		}
	}

private:
	static constexpr uint64_t EPOCH_STEP = uint64_t {1} << 32u;

	uint64_t                          m_epoch = EPOCH_STEP;
	std::array<uint64_t, Pm4::CX_NUM> m_cx {};
	uint64_t                          m_primitive_type = 0;
};

// What one register packet did, added to the debug counters once per packet.
struct WriteCounts {
	uint32_t targets  = 0;
	uint32_t dynamic  = 0;
	uint32_t pipeline = 0;
	uint32_t equal    = 0;
	uint32_t none     = 0;
};
void Flush(const WriteCounts& counts) noexcept;

inline void Bump(uint8_t mask) noexcept {
	g_targets  += mask & 1u;
	g_dynamic  += (mask >> 1u) & 1u;
	g_pipeline += (mask >> 2u) & 1u;
}

// All three serials move. `detail` is the opcode for AllReason::Packet.
void BumpAll(AllReason reason, uint32_t detail = 0) noexcept;

// The packet loop, for every packet it runs.
inline void NotePacket(uint32_t opcode) noexcept {
	if (g_packet_all[opcode]) {
		BumpAll(AllReason::Packet, opcode);
	}
}

// Verify mode and statistics: a write that changed the remembered value (or, for class 0, any
// write: `shadow` is then consulted here), and a value-equal write.
void TraceChanged(bool uconfig, uint32_t offset, uint64_t old, bool remembered, uint32_t value,
                  uint8_t cls) noexcept;
void TraceNone(RegisterShadow& shadow, uint32_t offset, uint32_t value) noexcept;
void TraceEqual(bool uconfig, uint32_t offset) noexcept;

inline void Count(uint8_t cls, WriteCounts& counts) noexcept {
	counts.targets  += cls & 1u;
	counts.dynamic  += (cls >> 1u) & 1u;
	counts.pipeline += (cls >> 2u) & 1u;
}

// A context-register write, before its handler runs. offset < Pm4::CX_NUM.
inline void NoteCx(RegisterShadow& shadow, uint32_t offset, uint32_t value,
                   WriteCounts& counts) noexcept {
	const uint8_t cls = g_cx_class[offset];
	if (cls == 0) {
		counts.none++;
		if (g_trace) [[unlikely]] {
			TraceNone(shadow, offset, value);
		}
		return;
	}
	if (cls == ALL) [[unlikely]] {
		// Not classified: every write moves all three serials, whatever its value.
		BumpAll(AllReason::Register, offset);
		return;
	}
	uint64_t old = 0;
	if (!shadow.WriteCx(offset, value, &old)) {
		counts.equal++;
		if (g_trace) [[unlikely]] {
			TraceEqual(false, offset);
		}
		return;
	}
	Bump(cls);
	Count(cls, counts);
	if (g_trace) [[unlikely]] {
		TraceChanged(false, offset, old, shadow.Remembered(old), value, cls);
	}
}

// A UCONFIG register write, before its handler runs. offset < Pm4::UC_NUM.
inline void NoteUc(RegisterShadow& shadow, uint32_t offset, uint32_t value,
                   WriteCounts& counts) noexcept {
	const uint8_t cls = g_uc_class[offset];
	if (cls == 0) {
		counts.none++;
		return;
	}
	if (offset != Pm4::VGT_PRIMITIVE_TYPE) {
		BumpAll(AllReason::Register, offset);
		return;
	}
	uint64_t old = 0;
	if (!shadow.WritePrimitiveType(value, &old)) {
		counts.equal++;
		if (g_trace) [[unlikely]] {
			TraceEqual(true, offset);
		}
		return;
	}
	Bump(cls);
	Count(cls, counts);
	if (g_trace) [[unlikely]] {
		TraceChanged(true, offset, old, shadow.Remembered(old), value, cls);
	}
}

// An HTile clear became pending for the next draw on that depth target: the targets' serial
// moves, so that the draw acquires its targets and applies the clear.
// Called under the texture cache's lock, and only on the thread that processes PM4 (the callers
// of TextureCache::ClearMeta are dispatch and fill packets): the serials are plain globals, a
// caller on another thread would race the packet loop.
void NoteMetaClear() noexcept;

// Verify mode: one check of a kept result passed (consumer: TARGETS, DYNAMIC or PIPELINE).
// `by_class_only`: the result was one the global serial would not have kept (the draws the
// ChainClassKept* counters count).
void NoteVerified(uint8_t consumer, bool by_class_only) noexcept;
// Verify mode: the acquire repeated for a kept draw found work that the kept draw skips with =1
// and leaves to the next draw that acquires (`text`: a target image untracked, CPU-dirty or
// buffer-modified before it, or the rendering instance ended in it). The base skips the same for
// a draw that directly follows a draw; `by_class_only` marks the draws this switch adds, which
// the counter counts. The first few are printed.
void NoteVerifyAcquireWork(bool by_class_only, const char* text) noexcept;
// Verify mode: the text for the exit message of a kept result that differs: the serials and the
// last register writes, those that did not move this consumer's serial marked with '*'.
[[nodiscard]] const char* DescribeForVerify(uint8_t consumer) noexcept;

// KYTY_CHAIN_CLASS_STATS: prints and clears the statistics when the interval has passed (called
// once per command-buffer slice).
void MaybePrintStats() noexcept;

} // namespace Libs::Graphics::ChainClass

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHAINCLASS_H_
