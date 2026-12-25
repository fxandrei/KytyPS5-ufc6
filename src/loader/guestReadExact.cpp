#include "loader/guestReadExact.h"

#include "common/debugCounters.h"
#include "common/frameTrace.h"
#include "kernel/memory.h"
#include "loader/guestLoadDecoder.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace Loader::GuestReadExact {

namespace {

// KYTY_GUEST_READ_EXACT=verify: the store this thread runs natively next, as decoded.
struct PendingStore {
	uint64_t address  = 0;
	uint64_t next_rip = 0;
	uint8_t  width    = 0;
	bool     armed    = false;
	uint8_t  bytes[32] {};
};
thread_local PendingStore t_pending_store;

} // namespace

bool TryServe(void* native_context, uint64_t fault_vaddr, uint64_t fault_rip) noexcept {
	namespace Memory = Libs::LibKernel::Memory;
	// The instruction as the faulting thread was about to run it. The thread is stopped inside
	// it (or is this thread), so its first page is mapped: the bytes up to the end of that page
	// are read, and an instruction that continues on the next page is left to the unchanged path.
	uint64_t        rip = 0;
	uint64_t        gpr[16];
	GuestLoad::Load load;
	bool            decoded = false;
	if (GuestLoad::ReadContext(native_context, rip, gpr) && rip == fault_rip && rip != 0) {
		const auto available = static_cast<size_t>(
		    std::min<uint64_t>(15, 0x1000 - (rip & 0xfffu)));
		decoded = GuestLoad::Decode(reinterpret_cast<const uint8_t*>(rip), available, rip, gpr,
		                            load) == GuestLoad::Refusal::None &&
		          // The fault names the first byte of the load, and the load stays in one page.
		          GuestLoad::ServeableAt(load, fault_vaddr) &&
		          GuestLoad::CanComplete(native_context, load);
	}
	if (!decoded) {
		Memory::NoteGpuExactUndecodable(fault_vaddr, fault_rip);
		return false;
	}
	uint8_t bytes[32];
	if (!Memory::ReadGpuExact(load.address, bytes, load.width, fault_rip,
	                          Common::FrameTrace::SourceReadFault)) {
		return false;
	}
	GuestLoad::Complete(native_context, load, bytes);
	if (load.target == GuestLoad::Target::Flags) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::GuestExactServedCompare);
	}
	return true;
}

bool TryServeStore(void* native_context, uint64_t fault_vaddr, uint64_t fault_rip) noexcept {
	namespace Memory = Libs::LibKernel::Memory;
	uint64_t         rip = 0;
	uint64_t         gpr[16];
	GuestLoad::Store store;
	uint8_t          bytes[32];
	bool             decoded = false;
	if (GuestLoad::ReadContext(native_context, rip, gpr) && rip == fault_rip && rip != 0) {
		const auto available = static_cast<size_t>(
		    std::min<uint64_t>(15, 0x1000 - (rip & 0xfffu)));
		decoded = GuestLoad::DecodeStore(reinterpret_cast<const uint8_t*>(rip), available, rip, gpr,
		                                 store) == GuestLoad::Refusal::None &&
		          // The fault names the first byte of the store, and the store stays in one page.
		          GuestLoad::ServeableAt(store, fault_vaddr) &&
		          GuestLoad::StoreBytes(native_context, gpr, store, bytes);
	}
	if (!decoded) {
		Memory::NoteGpuExactUndecodable(fault_vaddr, fault_rip, true);
		return false;
	}
	bool verify_native = false;
	if (!Memory::WriteGpuExact(store.address, bytes, store.width, fault_rip, &verify_native)) {
		if (verify_native) {
			// The unchanged path runs next and the instruction itself stores; one single step
			// later OnSingleStep compares what it stored with what was decoded here.
			auto& pending    = t_pending_store;
			pending.address  = store.address;
			pending.next_rip = rip + store.length;
			pending.width    = store.width;
			pending.armed    = true;
			std::memcpy(pending.bytes, bytes, store.width);
			GuestLoad::SetSingleStep(native_context, true);
		}
		return false;
	}
	GuestLoad::CompleteStore(native_context, store);
	return true;
}

bool OnSingleStep(void* native_context) noexcept {
	namespace Memory = Libs::LibKernel::Memory;
	auto& pending = t_pending_store;
	if (!pending.armed) {
		return false;
	}
	pending.armed = false;
	GuestLoad::SetSingleStep(native_context, false);
	uint8_t    stored[32] {};
	const auto rip  = GuestLoad::InstructionPointer(native_context);
	const bool read = Memory::TryReadBacking(pending.address, stored, pending.width);
	Memory::VerifyGpuExactStore(pending.address, pending.bytes, stored, pending.width,
	                            pending.next_rip, rip,
	                            read && rip == pending.next_rip &&
	                                std::memcmp(stored, pending.bytes, pending.width) == 0);
	return true;
}

} // namespace Loader::GuestReadExact
