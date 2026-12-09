#ifndef KYTY_GRAPHICS_HOST_GPU_MEMORY_GAUGES_H_
#define KYTY_GRAPHICS_HOST_GPU_MEMORY_GAUGES_H_

#include <atomic>
#include <cstdint>

// Live VMA allocation bytes and counts by owner (2026-12-07, diagnostic): which owner fills device
// memory at native 4K, where usage near the budget makes Windows page device memory and the GPU
// stall (utilization near 100% at a fraction of its power). Updated on every create and destroy
// with relaxed atomics; printed as "vma-owners:" lines next to "vma-heap:" (KYTY_VMA_HEAP_STATS=1).
namespace Libs::Graphics::MemoryGauges {

enum Kind : uint32_t {
	KindImage,          // Images in device-local memory: texture cache, swapchain, others.
	KindImagePool,      // Freed images kept for reuse (AbSwitch IMAGE_POOL).
	KindGuestBuffer,    // MemoryUsage::Guest buffers (guest memory mirrors on the BAR path).
	KindDeviceBuffer,   // MemoryUsage::DeviceLocal buffers (guest mirrors without BAR, utilities).
	KindStreamBuffer,   // MemoryUsage::Stream buffers.
	KindUploadBuffer,   // MemoryUsage::Upload buffers in device-local memory.
	KindDownloadBuffer, // MemoryUsage::Download buffers in device-local memory.
	KindHostMemory,     // Any image or buffer placed outside device-local memory.
	KindCount
};

inline std::atomic<int64_t> g_bytes[KindCount] {};
inline std::atomic<int64_t> g_count[KindCount] {};

inline void Add(Kind kind, int64_t bytes, int64_t count) noexcept {
	g_bytes[kind].fetch_add(bytes, std::memory_order_relaxed);
	g_count[kind].fetch_add(count, std::memory_order_relaxed);
}

} // namespace Libs::Graphics::MemoryGauges

#endif // KYTY_GRAPHICS_HOST_GPU_MEMORY_GAUGES_H_
