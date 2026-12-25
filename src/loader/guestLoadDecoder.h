#ifndef KYTY_LOADER_GUEST_LOAD_DECODER_H_
#define KYTY_LOADER_GUEST_LOAD_DECODER_H_

#include <cstddef>
#include <cstdint>

// KYTY_GUEST_READ_EXACT (2026-12-24): the decoder of the exact guest read. A read fault on a
// GPU-written page names one byte; the instruction says which bytes the load reads. Decode()
// accepts only loads without any other effect ("register <- memory"), and CMP and TEST of the
// bytes with a register or an immediate (whose only effect is the status flags), so the handler
// can ask for exactly those bytes, complete the instruction in the saved context and resume
// behind it.
// Everything else is refused and takes the unchanged fault path. Pure functions over the code
// bytes and the general-purpose registers: no global, no thread-local, no allocation.
namespace Loader::GuestLoad {

enum class Target : uint8_t {
	Gpr,    // A general-purpose register; GprResult() gives its new 64-bit value.
	Xmm,    // Legacy SSE encoding: bits 127:0 of an XMM register are written, the bits above stay.
	XmmVex, // VEX.128: bits 127:0 are written, every bit above becomes zero.
	YmmVex, // VEX.256: bits 255:0 are written, every bit above becomes zero.
	Flags,  // CMP or TEST with a memory operand: the six status flags are written, nothing else.
};

// CF, PF, AF, ZF, SF and OF in RFLAGS: what CMP and TEST write.
inline constexpr uint32_t StatusFlags = 0x8d5;

enum class Refusal : uint8_t {
	None,
	Undecodable, // Not an instruction, or it runs past the readable bytes given.
	Mnemonic,    // Not one of the whitelisted loads.
	Shape,       // Not exactly "register (written) <- memory (read)", or a hidden operand.
	Prefix,      // LOCK, REP/REPNE, BND, XACQUIRE/XRELEASE, an address-size override, EVEX/XOP/MVEX.
	Segment,     // FS or GS relative.
	Register,    // AH/BH/CH/DH, or a destination this decoder does not write.
	Width,       // A source width that does not belong to the form.
	Address,     // The address uses something other than 64-bit general registers or RIP.
	Alignment,   // An aligned-load form at an address where the instruction raises #GP itself.
	Count
};

struct Load {
	uint64_t address   = 0;     // The effective address of the memory source.
	uint8_t  width     = 0;     // Bytes read there: 1, 2, 4 or 8 (Gpr, scalar vector), 16 or 32.
	uint8_t  length    = 0;     // Length of the instruction in bytes.
	uint8_t  reg       = 0;     // Destination register number, 0-15.
	uint8_t  dest_bits = 0;     // Gpr: 8, 16, 32 or 64, the part of the register the load writes.
	Target   target    = Target::Gpr;
	bool     sign      = false; // Gpr: sign-extended to dest_bits (MOVSX, MOVSXD), else zero-extended.
	// Flags only. The other operand is `immediate` (sign-extended as the instruction does) or
	// the general register `reg`, of the memory operand's width.
	uint64_t immediate         = 0;
	bool     immediate_operand = false;
	bool     memory_first      = false; // CMP: memory - other; else other - memory.
	bool     logical           = false; // TEST (AND) and not CMP (SUB).
};

// Decodes the instruction at `code`, of which `available` bytes may be read, as it would run at
// `rip` with the general-purpose registers `gpr` (RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
// R8-R15). Fills `load` and returns Refusal::None only for a whitelisted load.
[[nodiscard]] Refusal Decode(const uint8_t* code, size_t available, uint64_t rip,
                             const uint64_t* gpr, Load& load) noexcept;

// Gpr targets: the 64-bit value of the destination register after the load of `bytes`
// (load.width of them), given its value before. A 32-bit destination zeroes bits 63:32; 8 and
// 16-bit destinations keep the bits above them.
[[nodiscard]] uint64_t GprResult(const Load& load, uint64_t previous, const uint8_t* bytes) noexcept;

// Vector targets: `out` receives bits 255:0 of the destination after the load. Bits 127:0 are
// the loaded bytes, zero-extended for the scalar forms (4 or 8 bytes); bits 255:128 are the
// second half of a 32-byte load and are otherwise zero (meaningful for the VEX targets only).
void VectorResult(const Load& load, const uint8_t* bytes, uint8_t* out) noexcept;

// Flags targets: the status flags (the bits of StatusFlags) after the CMP or TEST of `bytes`
// (load.width of them) with the other operand; `other` is the value of register load.reg and
// is not used with an immediate. TEST leaves AF undefined; here it becomes 0, as the
// processors this was compared with make it.
[[nodiscard]] uint32_t FlagsResult(const Load& load, uint64_t other, const uint8_t* bytes) noexcept;

[[nodiscard]] const char* RefusalName(Refusal refusal) noexcept;

// The same for a store ("memory <- register or immediate", nothing else): a write fault on a
// GPU-written page whose store touches no GPU-written byte. The memory operand is only written
// (ADD, XCHG, CMPXCHG and the like read it too and are refused), no string instruction, no
// stack operation.
enum class StoreSource : uint8_t {
	Gpr,       // The low `width` bytes of a general-purpose register.
	Immediate, // `immediate`, as the instruction stores it (sign-extended where it is).
	Xmm,       // The low `width` bytes of an XMM register (4, 8 or 16).
	Ymm,       // A YMM register, 32 bytes (VEX.256).
};

struct Store {
	uint64_t    address   = 0; // The effective address of the memory destination.
	uint64_t    immediate = 0; // Immediate sources: the value in its low `width` bytes.
	uint8_t     width     = 0; // Bytes written: 1, 2, 4 or 8 (general, immediate, scalar), 16, 32.
	uint8_t     length    = 0; // Length of the instruction in bytes.
	uint8_t     reg       = 0; // Source register number, 0-15 (not for Immediate).
	StoreSource source    = StoreSource::Gpr;
};

// As Decode, for a whitelisted store: MOV and MOVNTI from a general register, MOV of an
// immediate, and the vector moves with a memory destination (MOVDQU/MOVDQA/MOVUPS/MOVAPS/
// MOVUPD/MOVAPD/MOVNTDQ/MOVNTPS/MOVNTPD whole register, MOVD/MOVSS 4 bytes, MOVQ/MOVSD 8 bytes;
// legacy and VEX encodings).
[[nodiscard]] Refusal DecodeStore(const uint8_t* code, size_t available, uint64_t rip,
                                  const uint64_t* gpr, Store& store) noexcept;

// General-register and immediate sources: the `store.width` bytes the store writes.
void StoreBytesGpr(const Store& store, const uint64_t* gpr, uint8_t* out) noexcept;

// The fault handler may serve a decoded load only when the fault names the first byte the load
// reads (a load that starts on the page before and faults on its second page does not) and the
// load stays inside one 4 KiB page.
[[nodiscard]] inline bool ServeableAt(const Load& load, uint64_t fault_address) noexcept {
	return load.address == fault_address && (load.address & 0xfffu) + load.width <= 0x1000u;
}
[[nodiscard]] inline bool ServeableAt(const Store& store, uint64_t fault_address) noexcept {
	return store.address == fault_address && (store.address & 0xfffu) + store.width <= 0x1000u;
}

// The saved thread context of a host exception (Windows: CONTEXT*; other hosts are not
// supported yet and answer false, which leaves every read with the unchanged fault path).
//
// ReadContext: the instruction pointer and the general-purpose registers, in Decode's order.
[[nodiscard]] bool ReadContext(void* native_context, uint64_t& rip, uint64_t* gpr) noexcept;
// Whether the context can take the result of `load`. A general-purpose target always can. A
// vector target needs the saved SSE state, a VEX target also the extended state that tells what
// the registers hold above bit 127, and a VEX.256 target the AVX component present in it.
[[nodiscard]] bool CanComplete(void* native_context, const Load& load) noexcept;
// Completes the load: the destination register receives `bytes` (load.width of them) as the
// instruction would have stored them, with the upper bits its encoding defines, and execution
// resumes behind the instruction. After CanComplete said false it changes nothing.
void Complete(void* native_context, const Load& load, const uint8_t* bytes) noexcept;
// The bytes a decoded store writes (store.width of them, at most 32), from the registers `gpr`
// (as ReadContext gave them) and, for a vector source, the saved vector state. False when the
// context does not hold that state: the bits above 127 of a YMM source need the extended state.
[[nodiscard]] bool StoreBytes(void* native_context, const uint64_t* gpr, const Store& store,
                              uint8_t* out) noexcept;
// Resumes behind a store that was carried out for the thread. Changes the instruction pointer
// only.
void CompleteStore(void* native_context, const Store& store) noexcept;
// The trap flag of the saved context (the verify mode single-steps the store it compares).
void SetSingleStep(void* native_context, bool on) noexcept;
// The instruction pointer of the saved context; 0 when it is not readable.
[[nodiscard]] uint64_t InstructionPointer(void* native_context) noexcept;

} // namespace Loader::GuestLoad

#endif /* KYTY_LOADER_GUEST_LOAD_DECODER_H_ */
