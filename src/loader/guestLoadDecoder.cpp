#include "loader/guestLoadDecoder.h"

#include <Zydis/Zydis.h>
#include <cstring>

namespace Loader::GuestLoad {

namespace {

// How a whitelisted vector mnemonic reads its memory source.
struct VectorForm {
	uint8_t scalar_bytes; // 0: the whole register width (16 or 32 bytes); else 4 or 8.
	bool    aligned;      // The instruction raises #GP for an address that is not a multiple of its width.
};

bool VectorFormOf(ZydisMnemonic mnemonic, VectorForm& form) noexcept {
	switch (mnemonic) {
		case ZYDIS_MNEMONIC_MOVDQU:
		case ZYDIS_MNEMONIC_VMOVDQU:
		case ZYDIS_MNEMONIC_MOVUPS:
		case ZYDIS_MNEMONIC_VMOVUPS:
		case ZYDIS_MNEMONIC_MOVUPD:
		case ZYDIS_MNEMONIC_VMOVUPD:
		case ZYDIS_MNEMONIC_LDDQU:
		case ZYDIS_MNEMONIC_VLDDQU: form = {0, false}; return true;
		case ZYDIS_MNEMONIC_MOVDQA:
		case ZYDIS_MNEMONIC_VMOVDQA:
		case ZYDIS_MNEMONIC_MOVAPS:
		case ZYDIS_MNEMONIC_VMOVAPS:
		case ZYDIS_MNEMONIC_MOVAPD:
		case ZYDIS_MNEMONIC_VMOVAPD:
		case ZYDIS_MNEMONIC_MOVNTDQA:
		case ZYDIS_MNEMONIC_VMOVNTDQA: form = {0, true}; return true;
		case ZYDIS_MNEMONIC_MOVD:
		case ZYDIS_MNEMONIC_VMOVD:
		case ZYDIS_MNEMONIC_MOVSS:
		case ZYDIS_MNEMONIC_VMOVSS: form = {4, false}; return true;
		case ZYDIS_MNEMONIC_MOVQ:
		case ZYDIS_MNEMONIC_VMOVQ:
		// The SSE2 scalar load. The string instruction of the same name has no explicit
		// operands and fails the shape test.
		case ZYDIS_MNEMONIC_MOVSD:
		case ZYDIS_MNEMONIC_VMOVSD: form = {8, false}; return true;
		default: return false;
	}
}

bool IsGprLoad(ZydisMnemonic mnemonic) noexcept {
	return mnemonic == ZYDIS_MNEMONIC_MOV || mnemonic == ZYDIS_MNEMONIC_MOVZX ||
	       mnemonic == ZYDIS_MNEMONIC_MOVSX || mnemonic == ZYDIS_MNEMONIC_MOVSXD;
}

// The number of a 64-bit general-purpose register, or -1.
int Gpr64Index(ZydisRegister reg) noexcept {
	return reg >= ZYDIS_REGISTER_RAX && reg <= ZYDIS_REGISTER_R15 ? reg - ZYDIS_REGISTER_RAX : -1;
}

// How a whitelisted vector mnemonic writes its memory destination.
bool VectorStoreFormOf(ZydisMnemonic mnemonic, VectorForm& form) noexcept {
	switch (mnemonic) {
		case ZYDIS_MNEMONIC_MOVDQU:
		case ZYDIS_MNEMONIC_VMOVDQU:
		case ZYDIS_MNEMONIC_MOVUPS:
		case ZYDIS_MNEMONIC_VMOVUPS:
		case ZYDIS_MNEMONIC_MOVUPD:
		case ZYDIS_MNEMONIC_VMOVUPD: form = {0, false}; return true;
		case ZYDIS_MNEMONIC_MOVDQA:
		case ZYDIS_MNEMONIC_VMOVDQA:
		case ZYDIS_MNEMONIC_MOVAPS:
		case ZYDIS_MNEMONIC_VMOVAPS:
		case ZYDIS_MNEMONIC_MOVAPD:
		case ZYDIS_MNEMONIC_VMOVAPD:
		case ZYDIS_MNEMONIC_MOVNTDQ:
		case ZYDIS_MNEMONIC_VMOVNTDQ:
		case ZYDIS_MNEMONIC_MOVNTPS:
		case ZYDIS_MNEMONIC_VMOVNTPS:
		case ZYDIS_MNEMONIC_MOVNTPD:
		case ZYDIS_MNEMONIC_VMOVNTPD: form = {0, true}; return true;
		case ZYDIS_MNEMONIC_MOVD:
		case ZYDIS_MNEMONIC_VMOVD:
		case ZYDIS_MNEMONIC_MOVSS:
		case ZYDIS_MNEMONIC_VMOVSS: form = {4, false}; return true;
		case ZYDIS_MNEMONIC_MOVQ:
		case ZYDIS_MNEMONIC_VMOVQ:
		case ZYDIS_MNEMONIC_MOVSD:
		case ZYDIS_MNEMONIC_VMOVSD: form = {8, false}; return true;
		default: return false;
	}
}

// The prefixes, the encoding and the segment both decoders refuse.
Refusal CheckEncoding(const ZydisDecodedInstruction& instruction,
                      const ZydisDecodedOperand& memory) noexcept {
	constexpr ZydisInstructionAttributes refused_prefixes =
	    ZYDIS_ATTRIB_HAS_LOCK | ZYDIS_ATTRIB_HAS_REP | ZYDIS_ATTRIB_HAS_REPE |
	    ZYDIS_ATTRIB_HAS_REPNE | ZYDIS_ATTRIB_HAS_BND | ZYDIS_ATTRIB_HAS_XACQUIRE |
	    ZYDIS_ATTRIB_HAS_XRELEASE | ZYDIS_ATTRIB_HAS_ADDRESSSIZE;
	if ((instruction.attributes & refused_prefixes) != 0 || instruction.address_width != 64 ||
	    (instruction.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY &&
	     instruction.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX)) {
		return Refusal::Prefix;
	}
	// LOCK, REP and REPNE bytes that the instruction does not need as part of its opcode: the
	// processor ignores some of them on a move, and nothing here relies on that.
	for (unsigned i = 0; i < instruction.raw.prefix_count; i++) {
		const auto& prefix = instruction.raw.prefixes[i];
		if ((prefix.value == 0xf0 || prefix.value == 0xf2 || prefix.value == 0xf3) &&
		    prefix.type != ZYDIS_PREFIX_TYPE_MANDATORY) {
			return Refusal::Prefix;
		}
		if (prefix.value == 0x64 || prefix.value == 0x65) {
			return Refusal::Segment;
		}
		if (prefix.value == 0x67) {
			return Refusal::Prefix;
		}
	}
	// FS and GS have a base this decoder does not know. The other segments have base 0 in
	// 64-bit mode.
	if ((instruction.attributes & (ZYDIS_ATTRIB_HAS_SEGMENT_FS | ZYDIS_ATTRIB_HAS_SEGMENT_GS)) != 0 ||
	    memory.mem.segment == ZYDIS_REGISTER_FS || memory.mem.segment == ZYDIS_REGISTER_GS) {
		return Refusal::Segment;
	}
	return Refusal::None;
}

// The effective address. A displacement alone (moffs, or a SIB byte without base and index) is
// absolute; RIP-relative counts from the end of the instruction.
Refusal EffectiveAddress(const ZydisDecodedInstruction& instruction,
                         const ZydisDecodedOperand& memory, uint64_t rip, const uint64_t* gpr,
                         uint64_t& address) noexcept {
	const auto& mem = memory.mem;
	address         = static_cast<uint64_t>(mem.disp.value);
	if (mem.base == ZYDIS_REGISTER_RIP) {
		if (mem.index != ZYDIS_REGISTER_NONE) {
			return Refusal::Address;
		}
		address += rip + instruction.length;
	} else if (mem.base != ZYDIS_REGISTER_NONE) {
		const int base = Gpr64Index(mem.base);
		if (base < 0) {
			return Refusal::Address;
		}
		address += gpr[base];
	}
	if (mem.index != ZYDIS_REGISTER_NONE) {
		const int index = Gpr64Index(mem.index);
		if (index < 0 || (mem.scale != 1 && mem.scale != 2 && mem.scale != 4 && mem.scale != 8)) {
			return Refusal::Address;
		}
		address += gpr[index] * mem.scale;
	}
	return Refusal::None;
}

// CMP and TEST with one memory operand. Both visible operands are read; the hidden third
// operand, the flags register, is the only thing written.
Refusal DecodeCompare(const ZydisDecodedInstruction& instruction,
                      const ZydisDecodedOperand* operands, uint64_t rip, const uint64_t* gpr,
                      Load& load) noexcept {
	if (instruction.operand_count_visible != 2 || instruction.operand_count != 3 ||
	    operands[2].visibility != ZYDIS_OPERAND_VISIBILITY_HIDDEN ||
	    operands[2].type != ZYDIS_OPERAND_TYPE_REGISTER ||
	    ZydisRegisterGetClass(operands[2].reg.value) != ZYDIS_REGCLASS_FLAGS) {
		return Refusal::Shape;
	}
	const bool  memory_first = operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY;
	const auto& memory       = operands[memory_first ? 0 : 1];
	const auto& other        = operands[memory_first ? 1 : 0];
	if (memory.type != ZYDIS_OPERAND_TYPE_MEMORY || memory.mem.type != ZYDIS_MEMOP_TYPE_MEM ||
	    memory.actions != ZYDIS_OPERAND_ACTION_READ || other.actions != ZYDIS_OPERAND_ACTION_READ ||
	    (other.type != ZYDIS_OPERAND_TYPE_REGISTER &&
	     !(other.type == ZYDIS_OPERAND_TYPE_IMMEDIATE && memory_first))) {
		return Refusal::Shape;
	}
	if (const auto refusal = CheckEncoding(instruction, memory); refusal != Refusal::None) {
		return refusal;
	}
	if (instruction.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY) {
		return Refusal::Prefix;
	}
	if (memory.size != 8 && memory.size != 16 && memory.size != 32 && memory.size != 64) {
		return Refusal::Width;
	}
	if (other.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
		// Sign-extended to 64 bits where the instruction sign-extends (83 /7, 81 /7 with REX.W);
		// FlagsResult uses the low bytes of the memory operand's width.
		load.immediate         = other.imm.value.u;
		load.immediate_operand = true;
	} else {
		const auto reg_class = ZydisRegisterGetClass(other.reg.value);
		if (reg_class != ZYDIS_REGCLASS_GPR8 && reg_class != ZYDIS_REGCLASS_GPR16 &&
		    reg_class != ZYDIS_REGCLASS_GPR32 && reg_class != ZYDIS_REGCLASS_GPR64) {
			return Refusal::Register;
		}
		if (other.reg.value == ZYDIS_REGISTER_AH || other.reg.value == ZYDIS_REGISTER_CH ||
		    other.reg.value == ZYDIS_REGISTER_DH || other.reg.value == ZYDIS_REGISTER_BH) {
			return Refusal::Register; // Bits 15:8 of a register.
		}
		const int index = Gpr64Index(
		    ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, other.reg.value));
		if (index < 0) {
			return Refusal::Register;
		}
		if (other.size != memory.size) {
			return Refusal::Width;
		}
		load.reg = static_cast<uint8_t>(index);
	}
	uint64_t address = 0;
	if (const auto refusal = EffectiveAddress(instruction, memory, rip, gpr, address);
	    refusal != Refusal::None) {
		return refusal;
	}
	load.target       = Target::Flags;
	load.memory_first = memory_first;
	load.logical      = instruction.mnemonic == ZYDIS_MNEMONIC_TEST;
	load.address      = address;
	load.width        = static_cast<uint8_t>(memory.size / 8u);
	load.length       = instruction.length;
	return Refusal::None;
}

} // namespace

Refusal Decode(const uint8_t* code, size_t available, uint64_t rip, const uint64_t* gpr,
               Load& load) noexcept {
	static_assert(ZYDIS_REGISTER_R15 - ZYDIS_REGISTER_RAX == 15);
	load = {};
	if (code == nullptr || gpr == nullptr || available == 0) {
		return Refusal::Undecodable;
	}
	ZydisDecoder            decoder {};
	ZydisDecodedInstruction instruction {};
	ZydisDecodedOperand     operands[ZYDIS_MAX_OPERAND_COUNT] {};
	if (available > ZYDIS_MAX_INSTRUCTION_LENGTH) {
		available = ZYDIS_MAX_INSTRUCTION_LENGTH;
	}
	if (!ZYAN_SUCCESS(
	        ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)) ||
	    !ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, code, available, &instruction, operands))) {
		return Refusal::Undecodable;
	}
	if (instruction.mnemonic == ZYDIS_MNEMONIC_CMP || instruction.mnemonic == ZYDIS_MNEMONIC_TEST) {
		const auto refusal = DecodeCompare(instruction, operands, rip, gpr, load);
		if (refusal != Refusal::None) {
			load = {};
		}
		return refusal;
	}
	const bool gpr_load = IsGprLoad(instruction.mnemonic);
	VectorForm form {};
	if (!gpr_load && !VectorFormOf(instruction.mnemonic, form)) {
		return Refusal::Mnemonic;
	}
	// Exactly two operands, both written in the instruction: a hidden operand would be a second
	// effect (flags, a counter, an implicit register).
	if (instruction.operand_count != 2 || instruction.operand_count_visible != 2) {
		return Refusal::Shape;
	}
	const auto& dest   = operands[0];
	const auto& source = operands[1];
	if (dest.type != ZYDIS_OPERAND_TYPE_REGISTER || dest.actions != ZYDIS_OPERAND_ACTION_WRITE ||
	    source.type != ZYDIS_OPERAND_TYPE_MEMORY || source.actions != ZYDIS_OPERAND_ACTION_READ ||
	    source.mem.type != ZYDIS_MEMOP_TYPE_MEM) {
		return Refusal::Shape;
	}
	if (const auto refusal = CheckEncoding(instruction, source); refusal != Refusal::None) {
		return refusal;
	}
	if (source.size == 0 || (source.size & 7u) != 0 || source.size > 256) {
		return Refusal::Width;
	}
	const auto width = static_cast<uint8_t>(source.size / 8u);

	if (gpr_load) {
		if (instruction.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY) {
			return Refusal::Prefix;
		}
		const auto reg_class = ZydisRegisterGetClass(dest.reg.value);
		if (reg_class != ZYDIS_REGCLASS_GPR8 && reg_class != ZYDIS_REGCLASS_GPR16 &&
		    reg_class != ZYDIS_REGCLASS_GPR32 && reg_class != ZYDIS_REGCLASS_GPR64) {
			return Refusal::Register; // A segment, control, debug or MMX register.
		}
		if (dest.reg.value == ZYDIS_REGISTER_AH || dest.reg.value == ZYDIS_REGISTER_CH ||
		    dest.reg.value == ZYDIS_REGISTER_DH || dest.reg.value == ZYDIS_REGISTER_BH) {
			return Refusal::Register; // Bits 15:8 of a register.
		}
		const int index = Gpr64Index(
		    ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, dest.reg.value));
		if (index < 0) {
			return Refusal::Register;
		}
		if (dest.size != 8 && dest.size != 16 && dest.size != 32 && dest.size != 64) {
			return Refusal::Register;
		}
		if (width != 1 && width != 2 && width != 4 && width != 8) {
			return Refusal::Width;
		}
		// MOV reads as many bits as it writes; the extending forms read fewer, except MOVSXD
		// without REX.W, which is a plain move of its operand size.
		const bool same_size = source.size == dest.size;
		if (instruction.mnemonic == ZYDIS_MNEMONIC_MOV ? !same_size : source.size > dest.size) {
			return Refusal::Width;
		}
		load.target    = Target::Gpr;
		load.reg       = static_cast<uint8_t>(index);
		load.dest_bits = static_cast<uint8_t>(dest.size);
		load.sign      = instruction.mnemonic == ZYDIS_MNEMONIC_MOVSX ||
		                 instruction.mnemonic == ZYDIS_MNEMONIC_MOVSXD;
	} else {
		const auto reg_class = ZydisRegisterGetClass(dest.reg.value);
		const bool vex       = instruction.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX;
		const bool ymm       = reg_class == ZYDIS_REGCLASS_YMM;
		if (reg_class != ZYDIS_REGCLASS_XMM && !(ymm && vex)) {
			return Refusal::Register; // An MMX, ZMM or mask register, or a general one (MOVD/MOVQ).
		}
		const auto index = ZydisRegisterGetId(dest.reg.value);
		if (index < 0 || index > 15) {
			return Refusal::Register;
		}
		if (form.scalar_bytes != 0 ? (ymm || width != form.scalar_bytes)
		                           : width != (ymm ? 32 : 16)) {
			return Refusal::Width;
		}
		load.target = ymm ? Target::YmmVex : vex ? Target::XmmVex : Target::Xmm;
		load.reg    = static_cast<uint8_t>(index);
	}

	uint64_t address = 0;
	if (const auto refusal = EffectiveAddress(instruction, source, rip, gpr, address);
	    refusal != Refusal::None) {
		return refusal;
	}
	if (!gpr_load && form.aligned && (address & (uint64_t {width} - 1u)) != 0) {
		return Refusal::Alignment;
	}
	load.address = address;
	load.width   = width;
	load.length  = instruction.length;
	return Refusal::None;
}

Refusal DecodeStore(const uint8_t* code, size_t available, uint64_t rip, const uint64_t* gpr,
                    Store& store) noexcept {
	store = {};
	if (code == nullptr || gpr == nullptr || available == 0) {
		return Refusal::Undecodable;
	}
	ZydisDecoder            decoder {};
	ZydisDecodedInstruction instruction {};
	ZydisDecodedOperand     operands[ZYDIS_MAX_OPERAND_COUNT] {};
	if (available > ZYDIS_MAX_INSTRUCTION_LENGTH) {
		available = ZYDIS_MAX_INSTRUCTION_LENGTH;
	}
	if (!ZYAN_SUCCESS(
	        ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)) ||
	    !ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, code, available, &instruction, operands))) {
		return Refusal::Undecodable;
	}
	const bool gpr_store = instruction.mnemonic == ZYDIS_MNEMONIC_MOV ||
	                       instruction.mnemonic == ZYDIS_MNEMONIC_MOVNTI;
	VectorForm form {};
	if (!gpr_store && !VectorStoreFormOf(instruction.mnemonic, form)) {
		return Refusal::Mnemonic;
	}
	if (instruction.operand_count != 2 || instruction.operand_count_visible != 2) {
		return Refusal::Shape;
	}
	const auto& dest   = operands[0];
	const auto& source = operands[1];
	// The memory operand is written and not read; the source is read and not written.
	if (dest.type != ZYDIS_OPERAND_TYPE_MEMORY || dest.actions != ZYDIS_OPERAND_ACTION_WRITE ||
	    dest.mem.type != ZYDIS_MEMOP_TYPE_MEM || source.actions != ZYDIS_OPERAND_ACTION_READ ||
	    (source.type != ZYDIS_OPERAND_TYPE_REGISTER &&
	     source.type != ZYDIS_OPERAND_TYPE_IMMEDIATE)) {
		return Refusal::Shape;
	}
	if (const auto refusal = CheckEncoding(instruction, dest); refusal != Refusal::None) {
		return refusal;
	}
	if (dest.size == 0 || (dest.size & 7u) != 0 || dest.size > 256) {
		return Refusal::Width;
	}
	const auto width = static_cast<uint8_t>(dest.size / 8u);

	if (gpr_store) {
		if (instruction.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY) {
			return Refusal::Prefix;
		}
		if (width != 1 && width != 2 && width != 4 && width != 8) {
			return Refusal::Width;
		}
		if (source.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
			if (instruction.mnemonic != ZYDIS_MNEMONIC_MOV) {
				return Refusal::Shape;
			}
			// Zydis gives the immediate sign-extended to 64 bits where the instruction
			// sign-extends it (MOV r/m64, imm32); the store writes its low `width` bytes.
			store.source    = StoreSource::Immediate;
			store.immediate = source.imm.value.u;
		} else {
			const auto reg_class = ZydisRegisterGetClass(source.reg.value);
			if (reg_class != ZYDIS_REGCLASS_GPR8 && reg_class != ZYDIS_REGCLASS_GPR16 &&
			    reg_class != ZYDIS_REGCLASS_GPR32 && reg_class != ZYDIS_REGCLASS_GPR64) {
				return Refusal::Register; // A segment, control or debug register.
			}
			if (source.reg.value == ZYDIS_REGISTER_AH || source.reg.value == ZYDIS_REGISTER_CH ||
			    source.reg.value == ZYDIS_REGISTER_DH || source.reg.value == ZYDIS_REGISTER_BH) {
				return Refusal::Register; // Bits 15:8 of a register.
			}
			const int index = Gpr64Index(
			    ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, source.reg.value));
			if (index < 0) {
				return Refusal::Register;
			}
			if (source.size != dest.size) {
				return Refusal::Width;
			}
			store.source = StoreSource::Gpr;
			store.reg    = static_cast<uint8_t>(index);
		}
	} else {
		if (source.type != ZYDIS_OPERAND_TYPE_REGISTER) {
			return Refusal::Shape;
		}
		const auto reg_class = ZydisRegisterGetClass(source.reg.value);
		const bool vex       = instruction.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX;
		const bool ymm       = reg_class == ZYDIS_REGCLASS_YMM;
		if (reg_class != ZYDIS_REGCLASS_XMM && !(ymm && vex)) {
			return Refusal::Register; // An MMX, ZMM, mask or general register.
		}
		const auto index = ZydisRegisterGetId(source.reg.value);
		if (index < 0 || index > 15) {
			return Refusal::Register;
		}
		if (form.scalar_bytes != 0 ? (ymm || width != form.scalar_bytes)
		                           : width != (ymm ? 32 : 16)) {
			return Refusal::Width;
		}
		store.source = ymm ? StoreSource::Ymm : StoreSource::Xmm;
		store.reg    = static_cast<uint8_t>(index);
	}

	uint64_t address = 0;
	if (const auto refusal = EffectiveAddress(instruction, dest, rip, gpr, address);
	    refusal != Refusal::None) {
		return refusal;
	}
	if (!gpr_store && form.aligned && (address & (uint64_t {width} - 1u)) != 0) {
		return Refusal::Alignment;
	}
	store.address = address;
	store.width   = width;
	store.length  = instruction.length;
	return Refusal::None;
}

void StoreBytesGpr(const Store& store, const uint64_t* gpr, uint8_t* out) noexcept {
	const uint64_t value =
	    store.source == StoreSource::Immediate ? store.immediate : gpr[store.reg & 15u];
	std::memcpy(out, &value, store.width <= 8 ? store.width : 8);
}

uint64_t GprResult(const Load& load, uint64_t previous, const uint8_t* bytes) noexcept {
	uint64_t value = 0;
	std::memcpy(&value, bytes, load.width <= 8 ? load.width : 8);
	if (load.sign && load.width < 8) {
		const uint32_t bits = uint32_t {load.width} * 8u;
		const uint64_t top  = uint64_t {1} << (bits - 1u);
		value               = (value ^ top) - top;
	}
	switch (load.dest_bits) {
		case 64: return value;
		case 32: return value & 0xffffffffull; // A 32-bit destination zeroes bits 63:32.
		case 16: return (previous & ~0xffffull) | (value & 0xffffull);
		default: return (previous & ~0xffull) | (value & 0xffull);
	}
}

uint32_t FlagsResult(const Load& load, uint64_t other, const uint8_t* bytes) noexcept {
	const uint32_t bits = uint32_t {load.width <= 8 ? load.width : uint8_t {8}} * 8u;
	if (bits == 0) {
		return 0;
	}
	const uint64_t mask = bits >= 64 ? ~uint64_t {0} : (uint64_t {1} << bits) - 1u;
	const uint64_t top  = uint64_t {1} << (bits - 1u);
	uint64_t       memory = 0;
	std::memcpy(&memory, bytes, bits / 8u);
	const uint64_t operand = (load.immediate_operand ? load.immediate : other) & mask;
	const uint64_t a       = load.memory_first ? memory : operand;
	const uint64_t b       = load.memory_first ? operand : memory;
	uint64_t       result  = 0;
	uint32_t       flags   = 0;
	if (load.logical) {
		result = a & b; // TEST: CF and OF are cleared; AF (undefined) is cleared too.
	} else {
		result = (a - b) & mask; // CMP: the flags of a - b.
		flags |= a < b ? 0x001u : 0u;                                 // CF: borrow.
		flags |= ((a ^ b) & (a ^ result) & top) != 0 ? 0x800u : 0u;   // OF: signed overflow.
		flags |= ((a ^ b ^ result) & 0x10u) != 0 ? 0x010u : 0u;       // AF: borrow out of bit 3.
	}
	flags |= result == 0 ? 0x040u : 0u;         // ZF
	flags |= (result & top) != 0 ? 0x080u : 0u; // SF
	auto low = static_cast<uint8_t>(result);    // PF: the low byte has an even number of ones.
	low ^= static_cast<uint8_t>(low >> 4u);
	low ^= static_cast<uint8_t>(low >> 2u);
	low ^= static_cast<uint8_t>(low >> 1u);
	flags |= (low & 1u) == 0 ? 0x004u : 0u;
	return flags;
}

void VectorResult(const Load& load, const uint8_t* bytes, uint8_t* out) noexcept {
	std::memset(out, 0, 32);
	std::memcpy(out, bytes, load.width <= 32 ? load.width : 32);
}

const char* RefusalName(Refusal refusal) noexcept {
	switch (refusal) {
		case Refusal::None: return "none";
		case Refusal::Undecodable: return "undecodable";
		case Refusal::Mnemonic: return "mnemonic";
		case Refusal::Shape: return "shape";
		case Refusal::Prefix: return "prefix";
		case Refusal::Segment: return "segment";
		case Refusal::Register: return "register";
		case Refusal::Width: return "width";
		case Refusal::Address: return "address";
		case Refusal::Alignment: return "alignment";
		case Refusal::Count: break;
	}
	return "unknown";
}

} // namespace Loader::GuestLoad
