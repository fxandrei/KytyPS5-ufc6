#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PROTECTPROBE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PROTECTPROBE_H_

#include "common/abSwitch.h"
#include "common/common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#include <intrin.h>
#endif

// Protect probe (combat-60 package "faults", FAULTS.md section 4 item 2). Diagnostic.
//
//   KYTY_PROTECT_PROBE=<calls per second>,<up|pair|fault>[,ab]
//
// A helper thread changes the protection of pages nobody else touches, in a view of its own of
// the kind of memory the guest uses (a pagefile-backed section mapped over a placeholder with
// MapViewOfFile3, as memoryAddressSpace.inc maps guest memory; not the guest's own section).
// It asks what one foreign protection call, or one foreign write fault, costs the command
// processor, with no tracker state involved:
//   pair   tighten (read-write -> read-only) and loosen one page: half the calls of each kind.
//   up     one tightening call over the whole pool (POOL_PAGES pages), then single-page loosening
//          calls at the rate, each followed by a write to the page: the guest's pattern.
//   fault  as up, but the helper writes the read-only page and takes a real write fault through
//          the emulator's exception handler (Loader::KytyExceptionHandler asks OwnsFault first),
//          which loosens the page with one call. The rate counts faults.
//   ,ab    the calls are made only while AbSwitch bit AB_BIT is set.
// The helper spins between events to keep its rate, so it occupies one processor whatever it
// does: rate 0, and the phases of ,ab with the bit clear, are the control (the same spinning
// thread, no call). Every five seconds it prints "protect-probe:" with what it made and what
// its calls cost.
namespace Libs::Graphics::ProtectProbe {

// The same carrier as fault-ahead (faultAhead.h): a probe run and a fault-ahead A/B run are
// different runs.
inline constexpr uint32_t AB_BIT       = Common::AbSwitch::DROP_SELECTED_STORES;
inline constexpr uint64_t PROBE_PAGE   = 4096;
inline constexpr uint64_t POOL_PAGES   = 1024;
inline constexpr uint64_t PROBE_REPORT = 5;

enum class Mode : uint8_t { Up, Pair, Fault };

struct Stats {
	std::atomic<uint64_t> tighten_calls {0};
	std::atomic<uint64_t> loosen_calls {0};
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> tighten_ticks {0};
	std::atomic<uint64_t> loosen_ticks {0}; // In fault mode: the whole fault round trip.
};

namespace Detail {
// The probe's own pages while it runs in fault mode, else 0: the exception handler tests the size.
inline std::atomic<uint64_t> g_fault_begin {0};
inline std::atomic<uint64_t> g_fault_size {0};
inline Stats                 g_stats;
inline std::atomic<bool>     g_stop {false};
inline std::thread*          g_thread = nullptr; // Never destroyed while it runs (process exit).
} // namespace Detail

// Called by the emulator's exception handler for every access violation, before the GPU caches
// see it: true when the fault is the probe's own and the page was made writable. With no probe in
// fault mode this is one load and one predictable branch.
[[nodiscard]] inline bool OwnsFault(uint64_t vaddr) noexcept {
	const auto size = Detail::g_fault_size.load(std::memory_order_relaxed);
	if (size == 0) [[likely]] {
		return false;
	}
	if (vaddr - Detail::g_fault_begin.load(std::memory_order_relaxed) >= size) {
		return false;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	DWORD old = 0;
	if (VirtualProtect(reinterpret_cast<void*>(vaddr & ~(PROBE_PAGE - 1)), PROBE_PAGE, PAGE_READWRITE,
	                   &old) == 0) {
		return false;
	}
	Detail::g_stats.faults.fetch_add(1, std::memory_order_relaxed);
	Detail::g_stats.loosen_calls.fetch_add(1, std::memory_order_relaxed);
	return true;
#else
	return false;
#endif
}

[[nodiscard]] inline const Stats& GetStats() noexcept {
	return Detail::g_stats;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
namespace Detail {

inline uint8_t* MapOwnView(uint64_t size) noexcept {
	using VirtualAlloc2Fn  = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, MEM_EXTENDED_PARAMETER*, ULONG);
	using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG,
	                                        MEM_EXTENDED_PARAMETER*, ULONG);
	const auto kernelbase = GetModuleHandleA("kernelbase.dll");
	const auto alloc2 = reinterpret_cast<VirtualAlloc2Fn>(
	    reinterpret_cast<void*>(GetProcAddress(kernelbase, "VirtualAlloc2")));
	const auto map3 = reinterpret_cast<MapViewOfFile3Fn>(
	    reinterpret_cast<void*>(GetProcAddress(kernelbase, "MapViewOfFile3")));
	if (alloc2 == nullptr || map3 == nullptr) {
		return nullptr;
	}
	auto* placeholder = alloc2(GetCurrentProcess(), nullptr, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
	                           PAGE_NOACCESS, nullptr, 0);
	const auto section =
	    CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE | SEC_COMMIT,
	                       static_cast<DWORD>(size >> 32u), static_cast<DWORD>(size & 0xffffffffu), nullptr);
	if (placeholder == nullptr || section == nullptr) {
		return nullptr;
	}
	auto* view = static_cast<uint8_t*>(map3(section, GetCurrentProcess(), placeholder, 0, size,
	                                        MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0));
	if (view != nullptr) {
		for (uint64_t offset = 0; offset < size; offset += PROBE_PAGE) {
			view[offset] = 1;
		}
	}
	return view;
}

inline void Run(uint64_t rate, Mode mode, bool ab) noexcept {
	const uint64_t size = POOL_PAGES * PROBE_PAGE;
	auto* volatile view = MapOwnView(size);
	if (view == nullptr) {
		std::printf("protect-probe: could not map its view; no probe runs\n");
		std::fflush(stdout);
		return;
	}
	LARGE_INTEGER frequency {};
	LARGE_INTEGER counter {};
	QueryPerformanceFrequency(&frequency);
	QueryPerformanceCounter(&counter);
	const auto tsc_begin = __rdtsc();
	Sleep(50);
	LARGE_INTEGER counter_end {};
	QueryPerformanceCounter(&counter_end);
	const double ticks_per_second = static_cast<double>(__rdtsc() - tsc_begin) *
	                                static_cast<double>(frequency.QuadPart) /
	                                static_cast<double>(counter_end.QuadPart - counter.QuadPart);
	const auto period = rate != 0 ? static_cast<uint64_t>(ticks_per_second / static_cast<double>(rate)) : 0;
	const auto report = static_cast<uint64_t>(ticks_per_second * PROBE_REPORT);
	if (mode == Mode::Fault) {
		g_fault_begin.store(reinterpret_cast<uint64_t>(view), std::memory_order_relaxed);
		g_fault_size.store(size, std::memory_order_release);
	}
	auto&    stats       = g_stats;
	uint64_t cursor      = POOL_PAGES; // up, fault: the pool is tightened before the first event.
	uint64_t next        = __rdtsc();
	uint64_t last_report = next;
	uint64_t shown[5] {};
	uint64_t active_ticks = 0;
	DWORD    old          = 0;
	while (!g_stop.load(std::memory_order_relaxed)) {
		const bool active = rate != 0 && (!ab || Common::AbSwitch::Enabled(AB_BIT));
		auto       now    = __rdtsc();
		if (!active) {
			// The control: the same spinning thread, no call.
			for (int i = 0; i < 64; i++) {
				_mm_pause();
			}
			next = __rdtsc();
		} else {
			while (now < next) {
				_mm_pause();
				now = __rdtsc();
			}
			if (now - next > 100 * period) {
				next = now; // Descheduled or just activated: no burst to catch up.
			}
			const auto begin = __rdtsc();
			if (mode == Mode::Pair) {
				cursor         = (cursor + 1) % POOL_PAGES;
				auto* page     = view + cursor * PROBE_PAGE;
				VirtualProtect(page, PROBE_PAGE, PAGE_READONLY, &old);
				const auto mid = __rdtsc();
				VirtualProtect(page, PROBE_PAGE, PAGE_READWRITE, &old);
				const auto end = __rdtsc();
				stats.tighten_calls.fetch_add(1, std::memory_order_relaxed);
				stats.loosen_calls.fetch_add(1, std::memory_order_relaxed);
				stats.tighten_ticks.fetch_add(mid - begin, std::memory_order_relaxed);
				stats.loosen_ticks.fetch_add(end - mid, std::memory_order_relaxed);
				next += 2 * period;
			} else {
				auto start = begin;
				if (cursor == POOL_PAGES) {
					VirtualProtect(view, size, PAGE_READONLY, &old);
					start = __rdtsc();
					stats.tighten_calls.fetch_add(1, std::memory_order_relaxed);
					stats.tighten_ticks.fetch_add(start - begin, std::memory_order_relaxed);
					cursor = 0;
				}
				auto* page = view + cursor * PROBE_PAGE;
				if (mode == Mode::Up) {
					VirtualProtect(page, PROBE_PAGE, PAGE_READWRITE, &old);
					stats.loosen_calls.fetch_add(1, std::memory_order_relaxed);
				}
				*page = static_cast<uint8_t>(cursor); // Fault mode: the write faults, OwnsFault loosens.
				stats.loosen_ticks.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
				cursor++;
				next += period;
			}
			active_ticks += __rdtsc() - now;
		}
		if (now - last_report >= report) {
			const uint64_t values[5] {stats.tighten_calls.load(std::memory_order_relaxed),
			                          stats.loosen_calls.load(std::memory_order_relaxed),
			                          stats.faults.load(std::memory_order_relaxed),
			                          stats.tighten_ticks.load(std::memory_order_relaxed),
			                          stats.loosen_ticks.load(std::memory_order_relaxed)};
			const double seconds = static_cast<double>(now - last_report) / ticks_per_second;
			const auto   tighten = values[0] - shown[0];
			const auto   loosen  = values[1] - shown[1];
			const double us      = 1e6 / ticks_per_second;
			std::printf("protect-probe: mode=%s asked_per_s=%llu ab=%d active=%d tighten_per_s=%.0f "
			            "loosen_per_s=%.0f faults_per_s=%.0f us_per_tighten=%.2f us_per_%s=%.2f "
			            "pool_pages=%llu\n",
			            mode == Mode::Up ? "up" : mode == Mode::Pair ? "pair" : "fault",
			            static_cast<unsigned long long>(rate), ab ? 1 : 0, active ? 1 : 0,
			            static_cast<double>(tighten) / seconds, static_cast<double>(loosen) / seconds,
			            static_cast<double>(values[2] - shown[2]) / seconds,
			            tighten != 0 ? static_cast<double>(values[3] - shown[3]) * us / static_cast<double>(tighten) : 0.0,
			            mode == Mode::Fault ? "fault" : "loosen",
			            loosen != 0 ? static_cast<double>(values[4] - shown[4]) * us / static_cast<double>(loosen) : 0.0,
			            static_cast<unsigned long long>(POOL_PAGES));
			std::fflush(stdout);
			std::memcpy(shown, values, sizeof(shown));
			last_report = now;
		}
	}
	g_fault_size.store(0, std::memory_order_release);
	VirtualProtect(view, size, PAGE_READWRITE, &old);
	(void)active_ticks;
}

} // namespace Detail
#endif

// "<calls per second>,<up|pair|fault>[,ab]". False when the text is not that, or a probe runs.
inline bool Start(const char* spec) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (spec == nullptr || Detail::g_thread != nullptr) {
		return false;
	}
	char*      end  = nullptr;
	const auto rate = std::strtoull(spec, &end, 10);
	if (end == spec || *end != ',' || rate > 2000000) {
		return false;
	}
	const char* text = end + 1;
	Mode        mode = Mode::Up;
	size_t      used = 0;
	if (std::strncmp(text, "up", 2) == 0) {
		used = 2;
	} else if (std::strncmp(text, "pair", 4) == 0) {
		mode = Mode::Pair;
		used = 4;
	} else if (std::strncmp(text, "fault", 5) == 0) {
		mode = Mode::Fault;
		used = 5;
	} else {
		return false;
	}
	const bool ab = std::strcmp(text + used, ",ab") == 0;
	if (!ab && text[used] != '\0') {
		return false;
	}
	std::printf("protect-probe: on, calls_per_s=%llu mode=%s ab=%d ab_bit=%u pool_pages=%llu\n",
	            static_cast<unsigned long long>(rate),
	            mode == Mode::Up ? "up" : mode == Mode::Pair ? "pair" : "fault", ab ? 1 : 0, AB_BIT,
	            static_cast<unsigned long long>(POOL_PAGES));
	std::fflush(stdout);
	Detail::g_stop.store(false, std::memory_order_relaxed);
	Detail::g_thread = new std::thread([rate, mode, ab] { Detail::Run(rate, mode, ab); });
	return true;
#else
	(void)spec;
	return false;
#endif
}

// For tests: the emulator lets the probe run until the process ends.
inline void Stop() {
	if (Detail::g_thread != nullptr) {
		Detail::g_stop.store(true, std::memory_order_relaxed);
		Detail::g_thread->join();
		delete Detail::g_thread;
		Detail::g_thread = nullptr;
	}
}

// Reads KYTY_PROTECT_PROBE once per process. Unset: nothing starts and nothing is printed.
inline void StartFromEnvironment() {
	static const bool started = [] {
		const char* spec = std::getenv("KYTY_PROTECT_PROBE");
		if (spec == nullptr || *spec == '\0') {
			return false;
		}
		if (!Start(spec)) {
			std::printf("protect-probe: KYTY_PROTECT_PROBE=%s is not <calls per second>,<up|pair|fault>[,ab] "
			            "(or this platform has no probe); no probe runs\n",
			            spec);
			std::fflush(stdout);
			return false;
		}
		return true;
	}();
	(void)started;
}

} // namespace Libs::Graphics::ProtectProbe

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PROTECTPROBE_H_
