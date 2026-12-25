// KYTY_GUEST_READ_EXACT: the saved thread context of a host exception, as the exact guest read
// uses it (loader/guestLoadDecoder.h). Kept apart from the decoder, which has no host dependency.
#include "loader/guestLoadDecoder.h"

#include <cstring>

#if defined(_WIN32)
#include <windows.h> // IWYU pragma: keep

namespace Loader::GuestLoad {

namespace {

// What a vector load writes besides bits 127:0 of its register.
enum class UpperBits {
	Preserve, // Nothing: legacy SSE.
	Zero,     // VEX.128: bits 255:128 and the ZMM bits above become zero.
	Write,    // VEX.256: bits 255:128 are loaded, the ZMM bits above become zero.
};

UpperBits UpperBitsOf(Target target) noexcept {
	switch (target) {
		case Target::XmmVex: return UpperBits::Zero;
		case Target::YmmVex: return UpperBits::Write;
		default: return UpperBits::Preserve;
	}
}

// The XSAVE components of the context that hold the bits above 127 of one register.
struct UpperState {
	M128A*   ymm_high = nullptr; // YMM_Hi128 of the register, when the component is present.
	uint8_t* zmm_high = nullptr; // ZMM_Hi256 of the register (32 bytes), when present.
};

// False when the context cannot take the result. A component that is absent from the context's
// feature mask is in its initial state (zero) and is restored as such, so a zeroing load has
// nothing to write there. A load into bits 255:128 needs the AVX component present; without it
// the load is refused and the unchanged fault path runs the instruction itself.
bool LocateUpper(PCONTEXT context, uint8_t index, UpperBits upper, UpperState& state) noexcept {
	state = {};
	if (index >= 16 ||
	    (context->ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) {
		return false;
	}
	if (upper == UpperBits::Preserve) {
		return true;
	}
	if ((context->ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE) {
		return false; // The context does not say what the registers hold above bit 127.
	}
	DWORD64 features = 0;
	if (!GetXStateFeaturesMask(context, &features)) {
		return false;
	}
	if ((features & XSTATE_MASK_AVX) != 0) {
		DWORD size = 0;
		auto* ymm  = static_cast<M128A*>(LocateXStateFeature(context, XSTATE_AVX, &size));
		if (ymm == nullptr || size < 16u * sizeof(M128A)) {
			return false;
		}
		state.ymm_high = ymm + index;
	} else if (upper == UpperBits::Write) {
		return false;
	}
	// ZMM_Hi256: bits 511:256 of ZMM0-ZMM15, 32 bytes each.
	constexpr DWORD64 zmm_high_mask = DWORD64 {1} << XSTATE_AVX512_ZMM_H;
	if ((features & zmm_high_mask) != 0) {
		DWORD size = 0;
		auto* zmm  = static_cast<uint8_t*>(LocateXStateFeature(context, XSTATE_AVX512_ZMM_H, &size));
		if (zmm == nullptr || size < 16u * 32u) {
			return false;
		}
		state.zmm_high = zmm + index * 32u;
	}
	return true;
}

DWORD64* GprOf(PCONTEXT context, uint8_t index) noexcept {
	DWORD64* registers[] = {&context->Rax, &context->Rcx, &context->Rdx, &context->Rbx,
	                        &context->Rsp, &context->Rbp, &context->Rsi, &context->Rdi,
	                        &context->R8,  &context->R9,  &context->R10, &context->R11,
	                        &context->R12, &context->R13, &context->R14, &context->R15};
	return registers[index];
}

} // namespace

bool ReadContext(void* native_context, uint64_t& rip, uint64_t* gpr) noexcept {
	auto* context = static_cast<PCONTEXT>(native_context);
	if (context == nullptr || gpr == nullptr ||
	    (context->ContextFlags & CONTEXT_CONTROL) != CONTEXT_CONTROL ||
	    (context->ContextFlags & CONTEXT_INTEGER) != CONTEXT_INTEGER) {
		return false;
	}
	rip = context->Rip;
	for (uint8_t i = 0; i < 16; i++) {
		gpr[i] = *GprOf(context, i);
	}
	return true;
}

bool CanComplete(void* native_context, const Load& load) noexcept {
	auto* context = static_cast<PCONTEXT>(native_context);
	if (context == nullptr || load.reg >= 16) {
		return false;
	}
	if (load.target == Target::Gpr) {
		return (context->ContextFlags & CONTEXT_INTEGER) == CONTEXT_INTEGER;
	}
	if (load.target == Target::Flags) {
		return (context->ContextFlags & CONTEXT_INTEGER) == CONTEXT_INTEGER &&
		       (context->ContextFlags & CONTEXT_CONTROL) == CONTEXT_CONTROL;
	}
	UpperState upper;
	return LocateUpper(context, load.reg, UpperBitsOf(load.target), upper);
}

void Complete(void* native_context, const Load& load, const uint8_t* bytes) noexcept {
	auto* context = static_cast<PCONTEXT>(native_context);
	if (context == nullptr || load.reg >= 16) {
		return;
	}
	if (load.target == Target::Gpr) {
		auto* reg = GprOf(context, load.reg);
		*reg      = GprResult(load, *reg, bytes);
		context->Rip += load.length;
		return;
	}
	if (load.target == Target::Flags) {
		// Only the six status flags change; every other bit of EFLAGS stays as the thread had it.
		context->EFlags = (context->EFlags & ~DWORD {StatusFlags}) |
		                  FlagsResult(load, *GprOf(context, load.reg), bytes);
		context->Rip += load.length;
		return;
	}
	const auto bits = UpperBitsOf(load.target);
	UpperState upper;
	if (!LocateUpper(context, load.reg, bits, upper)) {
		return;
	}
	uint8_t value[32];
	VectorResult(load, bytes, value);
	std::memcpy(&context->Xmm0 + load.reg, value, 16);
	if (bits != UpperBits::Preserve) {
		if (upper.ymm_high != nullptr) {
			std::memcpy(upper.ymm_high, value + 16, 16); // Zero for VEX.128.
		}
		if (upper.zmm_high != nullptr) {
			std::memset(upper.zmm_high, 0, 32);
		}
	}
	context->Rip += load.length;
}

bool StoreBytes(void* native_context, const uint64_t* gpr, const Store& store,
                uint8_t* out) noexcept {
	auto* context = static_cast<PCONTEXT>(native_context);
	if (context == nullptr || gpr == nullptr || out == nullptr || store.reg >= 16 ||
	    store.width == 0 || store.width > 32) {
		return false;
	}
	if (store.source == StoreSource::Gpr || store.source == StoreSource::Immediate) {
		if (store.width > 8) {
			return false;
		}
		StoreBytesGpr(store, gpr, out);
		return true;
	}
	if ((context->ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) {
		return false;
	}
	uint8_t value[32] {};
	std::memcpy(value, &context->Xmm0 + store.reg, 16);
	if (store.source == StoreSource::Ymm) {
		// Bits 255:128: the AVX component of the saved extended state. Absent from the feature
		// mask it is in its initial state, zero.
		if ((context->ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE) {
			return false;
		}
		DWORD64 features = 0;
		if (!GetXStateFeaturesMask(context, &features)) {
			return false;
		}
		if ((features & XSTATE_MASK_AVX) != 0) {
			DWORD size = 0;
			auto* ymm  = static_cast<M128A*>(LocateXStateFeature(context, XSTATE_AVX, &size));
			if (ymm == nullptr || size < 16u * sizeof(M128A)) {
				return false;
			}
			std::memcpy(value + 16, ymm + store.reg, 16);
		}
	}
	std::memcpy(out, value, store.width);
	return true;
}

void CompleteStore(void* native_context, const Store& store) noexcept {
	if (auto* context = static_cast<PCONTEXT>(native_context); context != nullptr) {
		context->Rip += store.length;
	}
}

void SetSingleStep(void* native_context, bool on) noexcept {
	if (auto* context = static_cast<PCONTEXT>(native_context); context != nullptr) {
		constexpr DWORD trap_flag = 0x100;
		context->EFlags = on ? context->EFlags | trap_flag : context->EFlags & ~trap_flag;
	}
}

uint64_t InstructionPointer(void* native_context) noexcept {
	const auto* context = static_cast<PCONTEXT>(native_context);
	return context != nullptr && (context->ContextFlags & CONTEXT_CONTROL) == CONTEXT_CONTROL
	           ? context->Rip
	           : 0;
}

} // namespace Loader::GuestLoad

#else // Other hosts: every read keeps the unchanged fault path.

namespace Loader::GuestLoad {

bool ReadContext(void*, uint64_t&, uint64_t*) noexcept {
	return false;
}

bool CanComplete(void*, const Load&) noexcept {
	return false;
}

void Complete(void*, const Load&, const uint8_t*) noexcept {}

bool StoreBytes(void*, const uint64_t*, const Store&, uint8_t*) noexcept {
	return false;
}

void CompleteStore(void*, const Store&) noexcept {}

void SetSingleStep(void*, bool) noexcept {}

uint64_t InstructionPointer(void*) noexcept {
	return 0;
}

} // namespace Loader::GuestLoad

#endif
