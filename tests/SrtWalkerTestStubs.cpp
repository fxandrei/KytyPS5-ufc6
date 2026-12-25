// The resource tracking and materialization tests link the SRT walker (SrtWalker.cpp) without the
// emulator's guest memory. The walker's page-table fast path reads a PageAccessLookup whose
// `regions` stays null here, so generated code always takes its ordinary load, and the slow path
// (SrtWalkerReadGuestDword) is never reached. These stubs satisfy the link; keep them in step with
// kernel/memory.h and graphics/host_gpu/pageManager.h.
#include "graphics/host_gpu/pageManager.h"
#include "kernel/memory.h"

namespace Libs::Graphics {

PageAccessLookup* PageManager::AccessLookup() noexcept {
	static PageAccessLookup empty;
	return &empty;
}

} // namespace Libs::Graphics

namespace Libs::LibKernel::Memory {

bool TryReadBacking(uint64_t /*vaddr*/, void* /*data*/, uint64_t /*size*/) {
	return false;
}

bool HandleGpuFault(Graphics::PageFaultAccess /*access*/, uint64_t /*fault_vaddr*/,
                    uint64_t /*fault_rip*/) noexcept {
	return false;
}

bool TryReadGpuCleanBytes(uint64_t /*vaddr*/, void* /*data*/, uint64_t /*size*/) noexcept {
	return false;
}

void TraceGpuDirtyRead(const char* /*what*/, uint64_t /*vaddr*/) noexcept {}

uint64_t GuestMapEpoch() noexcept { return 0; }

bool GpuWriteInFlightAt(uint64_t /*vaddr*/) noexcept { return false; }

GpuExactRead TryReadGpuExactDword(uint64_t /*vaddr*/, uint32_t& /*value*/, GpuExactMode /*mode*/,
                                  GpuExactInfo* /*info*/) noexcept {
	return GpuExactRead::NotGpuThread;
}

bool SrtDirtyStatsEnabled() noexcept { return false; }

SrtDirtyCover SrtDirtyCoverAt(uint64_t /*vaddr*/) noexcept { return {}; }

void NoteSrtDirtyRead(const SrtDirtyCover& /*cover*/, const SrtDirtyRead& /*read*/) noexcept {}

} // namespace Libs::LibKernel::Memory
