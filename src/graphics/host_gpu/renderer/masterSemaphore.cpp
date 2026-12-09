#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/abSwitch.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/frameTrace.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>
#include <immintrin.h>
#include <optional>
#include <string_view>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Libs::Graphics {

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &m_semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_semaphore == nullptr);
}

MasterSemaphore::~MasterSemaphore() {
	m_graphics.device.destroySemaphore(m_semaphore, nullptr);
}

void MasterSemaphore::Refresh() {
	uint64_t   counter = 0;
	const auto result  = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
	if (result != vk::Result::eSuccess) {
		const auto known = KnownGpuTick();
		std::fprintf(stderr, "Vulkan timeline counter query failed: %s (last confirmed tick %" PRIu64 ")\n",
		             vk::to_string(result).c_str(), known);
		if (m_stall_handler) m_stall_handler(known + 1);
		EXIT("Vulkan timeline counter query failed: %s\n", vk::to_string(result).c_str());
	}

	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

namespace {
// KYTY_FRAME_TRACE: one begin/end pair per wait that found the tick unfinished.
struct TracedWait {
	uint64_t tick;
	uint64_t blocking = 0;
	TracedWait(uint64_t t, uint64_t known): tick(t) {
		Common::FrameTrace::Note(Common::FrameTrace::Event::SemWaitBegin, t, known);
	}
	~TracedWait() { Common::FrameTrace::Note(Common::FrameTrace::Event::SemWaitEnd, tick, blocking); }
	TracedWait(const TracedWait&)            = delete;
	TracedWait& operator=(const TracedWait&) = delete;
};
} // namespace

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	if (IsFree(tick)) {
		return;
	}
	TracedWait traced(tick, KnownGpuTick());

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_semaphore;
	wait_info.pValues        = &tick;

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	std::optional<Common::DebugCounters::ScopedTimer> gpu_thread_timer;
	if (GuestGpu::IsGpuThread()) {
		gpu_thread_timer.emplace(Common::DebugCounters::Counter::GpuThreadWaits,
		                         Common::DebugCounters::Counter::GpuThreadWaitNs);
		// The command processor mostly waits here for a few hundred microseconds of GPU work
		// that reads back what a shader just wrote; polling the timeline avoids the wake-up
		// latency of a blocking wait (AbSwitch SPIN_GPU_WAIT, up to 2 ms). Every poll is a driver
		// call and a clock read: polled every eight rounds of pauses, it stays within ~20 us of the
		// GPU while costing an eighth of the calls (AbSwitch SPIN_GPU_WAIT_TUNE).
		if (Common::AbSwitch::Enabled(Common::AbSwitch::SPIN_GPU_WAIT)) {
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
			if (Common::AbSwitch::Enabled(Common::AbSwitch::SPIN_GPU_WAIT_TUNE)) {
				do {
					for (int i = 0; i < 4; i++) {
						_mm_pause();
					}
					Refresh();
					if (IsFree(tick)) {
						return;
					}
				} while (std::chrono::steady_clock::now() < deadline);
			} else {
				do {
					for (int i = 0; i < 16; i++) {
						_mm_pause();
					}
					Refresh();
					if (IsFree(tick)) {
						return;
					}
				} while (std::chrono::steady_clock::now() < deadline);
			}
		}
	}
	static const bool report_short_waits = [] {
		const auto* value = std::getenv("KYTY_GPU_REPORT_SHORT_WAITS");
		return value != nullptr && std::string_view(value) == "1";
	}();
	const auto report_ns = report_short_waits ? 250'000'000ULL : STALL_REPORT_NS;
	traced.blocking = 1;
	auto result = m_graphics.device.waitSemaphores(&wait_info,
	                                               m_stall_handler ? report_ns : UINT64_MAX);
	if (result == vk::Result::eTimeout) {
		const auto observed = std::chrono::system_clock::now();
		m_stall_handler(tick);
		if (report_short_waits) {
			const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			    observed.time_since_epoch()).count();
			auto line = fmt::format("GPU wait timeout: unix_ms={} tick={} cp={} threshold_ms=250",
			                        unix_ms, tick, GuestGpu::IsGpuThread());
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
			// Keep executable-relative return addresses for offline symbolization with the
			// matching PDB. Collect them after the time-sensitive queue checkpoint query.
			void* frames[24] {};
			const auto count = CaptureStackBackTrace(0, 24, frames, nullptr);
			const auto image = GetModuleHandleW(nullptr);
			for (USHORT i = 0; i < count; ++i) {
				MEMORY_BASIC_INFORMATION region {};
				if (VirtualQuery(frames[i], &region, sizeof(region)) && region.AllocationBase == image) {
					line += fmt::format(" {:#x}", reinterpret_cast<uintptr_t>(frames[i]) -
					                               reinterpret_cast<uintptr_t>(image));
				}
			}
#endif
			std::printf("%s\n", line.c_str());
			std::fflush(stdout);
		}
		result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
	}
	if (result != vk::Result::eSuccess) {
		std::fprintf(stderr, "Vulkan timeline wait for tick %" PRIu64 " failed: %s\n",
		             tick, vk::to_string(result).c_str());
		if (m_stall_handler) m_stall_handler(tick);
		EXIT("Vulkan timeline wait for tick %" PRIu64 " failed: %s\n",
		     tick, vk::to_string(result).c_str());
	}
	Refresh();
}

} // namespace Libs::Graphics
