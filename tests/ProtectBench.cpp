// Isolated micro-benchmark of page protection calls and write faults (no emulator, no GPU, no
// game). It answers, on the PC it runs on, the unit costs the UFC 6 combat program needs
// (kyty-dev/handoff/2026-12-23/combat-60/FAULTS.md, section 4, item 3):
//
//   calls   : microseconds per VirtualProtect call, RW -> RO (tighten) and RO -> RW (loosen), for
//             1 / 8 / 64 / 512 pages per call, alone and beside 4 or 8 other threads that only
//             compute or that take write faults on other pages of the same view.
//   faults  : microseconds per write-fault round trip (hardware exception through
//             Common::HostException, the emulator's vectored handler, plus one single-page
//             loosening call in the handler), with 1 / 4 / 8 faulting threads.
//   compute : what foreign protection calls cost a thread that makes none (hypothesis H2): a fixed
//             arithmetic loop, pinned nowhere, while helper threads issue 0 / 40k / 80k tightening
//             calls, loosening calls, pairs or real faults per second. Reported: loop throughput,
//             interruptions of the loop seen in the time-stamp counter, system interrupt count.
//   tlb     : what the caller's own call costs it afterwards (hypothesis H1): the time of a pass
//             over a working set of pages right after its own tightening or loosening call.
//
// The memory is the kind the emulator gives the guest (src/kernel/memoryAddressSpace.inc): a view
// of a pagefile-backed section mapped with MapViewOfFile3 over a placeholder, with a second
// permanent view of the same section ("section"), or VirtualAlloc2 commit over a placeholder
// ("private").
#include "common/common.h"
#include "common/hostException.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

#include <windows.h>

#include <immintrin.h>
#include <intrin.h>

namespace {

constexpr uint64_t PAGE = 4096;

[[noreturn]] void Die(const char* text) {
	std::fprintf(stderr, "protect_bench: %s (GetLastError=%lu)\n", text,
	             static_cast<unsigned long>(GetLastError()));
	std::_Exit(2);
}

// ---- time ----------------------------------------------------------------------------------

double g_ns_per_tick = 0.0;

inline uint64_t Ticks() noexcept {
	return __rdtsc();
}

double ToNs(uint64_t ticks) noexcept {
	return static_cast<double>(ticks) * g_ns_per_tick;
}

uint64_t FromSeconds(double seconds) noexcept {
	return static_cast<uint64_t>(seconds * 1e9 / g_ns_per_tick);
}

void Calibrate() {
	LARGE_INTEGER frequency {};
	LARGE_INTEGER a {};
	LARGE_INTEGER b {};
	QueryPerformanceFrequency(&frequency);
	QueryPerformanceCounter(&a);
	const auto t0 = Ticks();
	Sleep(300);
	QueryPerformanceCounter(&b);
	const auto t1 = Ticks();
	g_ns_per_tick = (static_cast<double>(b.QuadPart - a.QuadPart) * 1e9 /
	                 static_cast<double>(frequency.QuadPart)) /
	                static_cast<double>(t1 - t0);
}

// ---- memory --------------------------------------------------------------------------------

enum class Kind { Section, Private };

struct Mapping {
	uint8_t* view  = nullptr; // What the guest would use: the protections change here.
	uint8_t* alias = nullptr; // Section only: the emulator's permanent host view.
	uint64_t size  = 0;
};

using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, MEM_EXTENDED_PARAMETER*,
                                       ULONG);
using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG,
                                        MEM_EXTENDED_PARAMETER*, ULONG);

Mapping Map(Kind kind, uint64_t size) {
	// Resolved at run time: the import library that carries them differs between toolchains.
	const auto kernelbase = GetModuleHandleA("kernelbase.dll");
	const auto alloc2 =
	    reinterpret_cast<VirtualAlloc2Fn>(GetProcAddress(kernelbase, "VirtualAlloc2"));
	const auto map3 =
	    reinterpret_cast<MapViewOfFile3Fn>(GetProcAddress(kernelbase, "MapViewOfFile3"));
	if (alloc2 == nullptr || map3 == nullptr) {
		Die("VirtualAlloc2 / MapViewOfFile3 not found");
	}
	Mapping result;
	result.size       = size;
	auto* placeholder = alloc2(GetCurrentProcess(), nullptr, size,
	                           MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0);
	if (placeholder == nullptr) {
		Die("placeholder reservation failed");
	}
	if (kind == Kind::Section) {
		// As GuestBackingStore: memoryAddressSpace.inc, CreateFileMappingA + MapViewOfFile alias,
		// then ReplacePlaceholderView.
		const auto section =
		    CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE | SEC_COMMIT,
		                       static_cast<DWORD>(size >> 32u),
		                       static_cast<DWORD>(size & 0xffffffffu), nullptr);
		if (section == nullptr) {
			Die("CreateFileMapping failed");
		}
		result.alias = static_cast<uint8_t*>(
		    MapViewOfFile(section, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, size));
		if (result.alias == nullptr) {
			Die("alias view failed");
		}
		result.view =
		    static_cast<uint8_t*>(map3(section, GetCurrentProcess(), placeholder, 0, size,
		                               MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0));
	} else {
		// As GuestAddressSpace::Commit.
		result.view = static_cast<uint8_t*>(
		    alloc2(GetCurrentProcess(), placeholder, size,
		           MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0));
	}
	if (result.view == nullptr) {
		Die("guest view failed");
	}
	for (uint64_t offset = 0; offset < size; offset += PAGE) {
		result.view[offset] = static_cast<uint8_t>(offset >> 12u);
	}
	return result;
}

inline void Protect(uint8_t* address, uint64_t pages, DWORD protection) noexcept {
	DWORD old = 0;
	if (VirtualProtect(address, pages * PAGE, protection, &old) == 0) {
		Die("VirtualProtect failed");
	}
}

inline void Touch(uint8_t* address, uint64_t pages, uint8_t value) noexcept {
	for (uint64_t page = 0; page < pages; page++) {
		*static_cast<volatile uint8_t*>(address + page * PAGE) = value;
	}
}

// ---- statistics ----------------------------------------------------------------------------

struct Samples {
	std::vector<uint32_t> ticks;
	uint64_t              sum   = 0;
	uint64_t              count = 0;

	void Add(uint64_t value) {
		sum += value;
		count++;
		if (ticks.size() < 4'000'000) {
			ticks.push_back(static_cast<uint32_t>(std::min<uint64_t>(value, UINT32_MAX)));
		}
	}
	void Merge(const Samples& other) {
		sum += other.sum;
		count += other.count;
		ticks.insert(ticks.end(), other.ticks.begin(), other.ticks.end());
	}
	[[nodiscard]] double MeanUs() const {
		return count != 0 ? ToNs(sum) / static_cast<double>(count) / 1000.0 : 0.0;
	}
	[[nodiscard]] double PercentileUs(double percent) {
		if (ticks.empty()) {
			return 0.0;
		}
		const auto index = static_cast<size_t>(static_cast<double>(ticks.size() - 1) * percent);
		std::nth_element(ticks.begin(), ticks.begin() + static_cast<ptrdiff_t>(index), ticks.end());
		return ToNs(ticks[index]) / 1000.0;
	}
};

// ---- the write-fault path ------------------------------------------------------------------

std::atomic<uint64_t> g_fault_begin {0};
std::atomic<uint64_t> g_fault_end {0};
thread_local uint64_t t_faults = 0;

// What the emulator's handler does for a guest write to a tracked page, without the tracker: one
// single-page loosening call, then the write is retried.
bool BenchFaultHandler(const Common::HostException::ExceptionInfo& info) {
	using namespace Common::HostException;
	const auto address = info.access_violation_vaddr;
	if (info.type != ExceptionType::AccessViolation ||
	    info.access_violation_type != AccessViolationType::Write ||
	    address < g_fault_begin.load(std::memory_order_relaxed) ||
	    address >= g_fault_end.load(std::memory_order_relaxed)) {
		return false;
	}
	DWORD old = 0;
	if (VirtualProtect(reinterpret_cast<void*>(address & ~(PAGE - 1)), PAGE, PAGE_READWRITE,
	                   &old) == 0) {
		return false;
	}
	t_faults++;
	return true;
}

// Spins until `next`, then moves it one period on (0 = no pacing).
inline void Pace(uint64_t& next, uint64_t period) noexcept {
	if (period == 0) {
		return;
	}
	while (Ticks() < next) {
		_mm_pause();
	}
	next += period;
}

// ---- background workers --------------------------------------------------------------------

enum class Work {
	Spin,    // Paced like the others, no call: the control.
	Compute, // The arithmetic loop only.
	Tighten, // Single-page RW -> RO calls; one loosening call over the pool when it is used up.
	Loosen,  // One RW -> RO call over the pool, then single-page RO -> RW calls (the guest's
	         // pattern without the exception).
	Pair,    // RW -> RO then RO -> RW on one page.
	Fault,   // One RW -> RO call over the pool, then a write to each page: exception + loosening
	         // call in the handler (the guest's real pattern).
};

const char* Name(Work work) {
	switch (work) {
		case Work::Spin: return "spin";
		case Work::Compute: return "compute";
		case Work::Tighten: return "tighten";
		case Work::Loosen: return "loosen";
		case Work::Pair: return "pair";
		case Work::Fault: return "fault";
	}
	return "?";
}

inline uint64_t Arithmetic(uint64_t x) noexcept {
	for (int i = 0; i < 32; i++) {
		x ^= x << 13u;
		x ^= x >> 7u;
		x ^= x << 17u;
		x *= 0x9E3779B97F4A7C15ull;
	}
	return x;
}

struct Worker {
	Work              work   = Work::Spin;
	uint8_t*          pool   = nullptr;
	uint64_t          pages  = 0;
	uint64_t          period = 0; // Ticks between events, 0 = as fast as possible.
	int               cpu    = -1;
	std::atomic<bool> stop {false};
	std::atomic<bool> ready {false};
	// Results.
	uint64_t events     = 0; // Single-page calls or faults made.
	uint64_t bulk_calls = 0;
	uint64_t faults     = 0; // As counted by the handler.
	Samples  event_ticks;    // Fault round trips, or single calls.
	uint64_t sink = 0;
	std::thread thread;
};

void RunWorker(Worker& w) {
	if (w.cpu >= 0) {
		SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR {1} << static_cast<unsigned>(w.cpu));
	}
	uint64_t x    = 0x1234567ull + reinterpret_cast<uintptr_t>(&w);
	uint64_t next = Ticks();
	t_faults      = 0;
	w.ready.store(true, std::memory_order_release);
	const auto stopped = [&] { return w.stop.load(std::memory_order_relaxed); };
	switch (w.work) {
		case Work::Compute:
			while (!stopped()) {
				x = Arithmetic(x);
			}
			break;
		case Work::Spin:
			while (!stopped()) {
				Pace(next, w.period);
				*static_cast<volatile uint8_t*>(w.pool) = static_cast<uint8_t>(x++);
				w.events++;
			}
			break;
		case Work::Pair:
			for (uint64_t page = 0; !stopped(); page = (page + 1) % w.pages) {
				Pace(next, w.period);
				auto*      address = w.pool + page * PAGE;
				const auto a       = Ticks();
				Protect(address, 1, PAGE_READONLY);
				Protect(address, 1, PAGE_READWRITE);
				w.event_ticks.Add((Ticks() - a) / 2);
				Touch(address, 1, static_cast<uint8_t>(page));
				w.events += 2;
				Pace(next, w.period);
			}
			break;
		case Work::Tighten:
			while (!stopped()) {
				for (uint64_t page = 0; page < w.pages && !stopped(); page++) {
					Pace(next, w.period);
					const auto a = Ticks();
					Protect(w.pool + page * PAGE, 1, PAGE_READONLY);
					w.event_ticks.Add(Ticks() - a);
					w.events++;
				}
				Protect(w.pool, w.pages, PAGE_READWRITE);
				w.bulk_calls++;
				Touch(w.pool, w.pages, 1);
			}
			break;
		case Work::Loosen:
			while (!stopped()) {
				Protect(w.pool, w.pages, PAGE_READONLY);
				w.bulk_calls++;
				for (uint64_t page = 0; page < w.pages && !stopped(); page++) {
					Pace(next, w.period);
					const auto a = Ticks();
					Protect(w.pool + page * PAGE, 1, PAGE_READWRITE);
					w.event_ticks.Add(Ticks() - a);
					Touch(w.pool + page * PAGE, 1, 2);
					w.events++;
				}
				Protect(w.pool, w.pages, PAGE_READWRITE);
			}
			break;
		case Work::Fault:
			while (!stopped()) {
				Protect(w.pool, w.pages, PAGE_READONLY);
				w.bulk_calls++;
				for (uint64_t page = 0; page < w.pages && !stopped(); page++) {
					Pace(next, w.period);
					const auto a = Ticks();
					*static_cast<volatile uint8_t*>(w.pool + page * PAGE) = 3;
					w.event_ticks.Add(Ticks() - a);
					w.events++;
				}
				Protect(w.pool, w.pages, PAGE_READWRITE);
			}
			break;
	}
	w.faults = t_faults;
	w.sink   = x;
}

struct Background {
	std::vector<std::unique_ptr<Worker>> workers;

	// `rate` is the total over all workers, in events per second (0 = unpaced).
	void Start(Work work, int count, double rate, uint8_t* pools, uint64_t pool_pages,
	           const std::vector<int>& cpus) {
		for (int i = 0; i < count; i++) {
			auto w    = std::make_unique<Worker>();
			w->work   = work;
			w->pool   = pools + static_cast<uint64_t>(i) * pool_pages * PAGE;
			w->pages  = pool_pages;
			w->period = rate > 0.0 ? FromSeconds(static_cast<double>(count) / rate) : 0;
			w->cpu    = static_cast<size_t>(i) < cpus.size() ? cpus[static_cast<size_t>(i)] : -1;
			workers.push_back(std::move(w));
		}
		for (auto& w: workers) {
			w->thread = std::thread(RunWorker, std::ref(*w));
		}
		for (auto& w: workers) {
			while (!w->ready.load(std::memory_order_acquire)) {
				Sleep(0);
			}
		}
	}

	void Stop() {
		for (auto& w: workers) {
			w->stop.store(true, std::memory_order_relaxed);
		}
		for (auto& w: workers) {
			w->thread.join();
		}
	}

	[[nodiscard]] uint64_t Events() const {
		uint64_t total = 0;
		for (const auto& w: workers) {
			total += w->events;
		}
		return total;
	}
	[[nodiscard]] uint64_t BulkCalls() const {
		uint64_t total = 0;
		for (const auto& w: workers) {
			total += w->bulk_calls;
		}
		return total;
	}
	[[nodiscard]] Samples EventTicks() const {
		Samples all;
		for (const auto& w: workers) {
			all.Merge(w->event_ticks);
		}
		return all;
	}
};

// ---- system interrupt count ----------------------------------------------------------------

struct ProcessorPerformance { // SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION
	LARGE_INTEGER idle_time;
	LARGE_INTEGER kernel_time;
	LARGE_INTEGER user_time;
	LARGE_INTEGER dpc_time;
	LARGE_INTEGER interrupt_time;
	ULONG         interrupt_count;
};

// All interrupts taken by all logical processors since boot, or 0 when unavailable.
uint64_t SystemInterrupts() {
	using Query         = LONG(WINAPI*)(int, void*, ULONG, ULONG*);
	static const auto f = reinterpret_cast<Query>(
	    GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtQuerySystemInformation"));
	if (f == nullptr) {
		return 0;
	}
	ProcessorPerformance info[256] {};
	ULONG                length = 0;
	if (f(8 /* SystemProcessorPerformanceInformation */, info, sizeof(info), &length) != 0) {
		return 0;
	}
	uint64_t total = 0;
	for (ULONG i = 0; i < length / sizeof(ProcessorPerformance); i++) {
		total += info[i].interrupt_count;
	}
	return total;
}

// ---- options -------------------------------------------------------------------------------

struct Options {
	double      seconds = 1.0;
	int         reps    = 3;
	Kind        kind    = Kind::Section;
	std::string test    = "all";
	bool        pin     = false;
	double      rates[8] {40000.0, 80000.0};
	int         rate_count = 2;
	int         helpers    = 4;
	uint64_t    pool_pages = 1024;
};

const char* Name(Kind kind) {
	return kind == Kind::Section ? "section" : "private";
}

double Median(std::vector<double> values) {
	if (values.empty()) {
		return 0.0;
	}
	std::sort(values.begin(), values.end());
	return values[values.size() / 2];
}

// The background's pools start here; the first 16 MiB of the view belong to the measuring thread.
constexpr uint64_t MAIN_BYTES = 16ull * 1024 * 1024;

// ---- test: calls ---------------------------------------------------------------------------

struct CallResult {
	double tighten_us = 0, loosen_us = 0, touch_ns_per_page = 0;
	double tighten_p99 = 0, loosen_p99 = 0;
	double calls_per_s = 0, background_per_s = 0, background_us = 0;
};

CallResult MeasureCalls(uint8_t* base, uint64_t pages, double seconds, bool touch,
                        Background* background) {
	Samples  tighten;
	Samples  loosen;
	uint64_t touch_ticks = 0;
	uint64_t rounds      = 0;
	Touch(base, pages, 7);
	const auto before = background != nullptr ? background->Events() : 0;
	const auto start  = Ticks();
	const auto end    = start + FromSeconds(seconds);
	uint64_t   now    = start;
	while (now < end) {
		const auto a = Ticks();
		Protect(base, pages, PAGE_READONLY);
		const auto b = Ticks();
		Protect(base, pages, PAGE_READWRITE);
		const auto c = Ticks();
		tighten.Add(b - a);
		loosen.Add(c - b);
		if (touch) {
			Touch(base, pages, static_cast<uint8_t>(rounds));
			touch_ticks += Ticks() - c;
		}
		rounds++;
		now = Ticks();
	}
	const double elapsed = ToNs(now - start) / 1e9;
	CallResult   r;
	r.tighten_us        = tighten.MeanUs();
	r.loosen_us         = loosen.MeanUs();
	r.tighten_p99       = tighten.PercentileUs(0.99);
	r.loosen_p99        = loosen.PercentileUs(0.99);
	r.touch_ns_per_page = rounds != 0 ? ToNs(touch_ticks) / static_cast<double>(rounds * pages) : 0;
	r.calls_per_s       = static_cast<double>(rounds * 2) / elapsed;
	if (background != nullptr) {
		r.background_per_s = static_cast<double>(background->Events() - before) / elapsed;
	}
	return r;
}

void TestCalls(const Options& options, const Mapping& mapping) {
	std::printf("\n## calls: us per VirtualProtect call, %s mapping, %.1f s x %d per cell "
	            "(median of the repetitions)\n",
	            Name(options.kind), options.seconds, options.reps);
	std::printf("| other threads | pages per call | tighten us (p99) | loosen us (p99) | "
	            "first write after loosen, ns per page | measured calls/s | background events/s |\n");
	std::printf("|---|---|---|---|---|---|---|\n");
	struct Case {
		const char* label;
		Work        work;
		int         threads;
		double      rate;
		bool        touch;
	};
	const Case cases[] = {
	    {"none, no write between calls", Work::Spin, 0, 0, false},
	    {"none", Work::Spin, 0, 0, true},
	    {"4 compute", Work::Compute, 4, 0, true},
	    {"8 compute", Work::Compute, 8, 0, true},
	    {"4 faulting, 80k faults/s in total", Work::Fault, 4, 80000, true},
	    {"8 faulting, 80k faults/s in total", Work::Fault, 8, 80000, true},
	    {"4 faulting, unpaced", Work::Fault, 4, 0, true},
	    {"8 faulting, unpaced", Work::Fault, 8, 0, true},
	};
	for (const auto& c: cases) {
		for (const uint64_t pages: {1ull, 8ull, 64ull, 512ull}) {
			std::vector<double> tighten, loosen, tighten_p99, loosen_p99, touch, calls, bg;
			for (int rep = 0; rep < options.reps; rep++) {
				Background background;
				if (c.threads != 0) {
					background.Start(c.work, c.threads, c.rate, mapping.view + MAIN_BYTES,
					                 options.pool_pages, {});
				}
				const auto r = MeasureCalls(mapping.view, pages, options.seconds, c.touch,
				                            c.threads != 0 ? &background : nullptr);
				background.Stop();
				tighten.push_back(r.tighten_us);
				loosen.push_back(r.loosen_us);
				tighten_p99.push_back(r.tighten_p99);
				loosen_p99.push_back(r.loosen_p99);
				touch.push_back(r.touch_ns_per_page);
				calls.push_back(r.calls_per_s);
				bg.push_back(r.background_per_s);
			}
			std::printf("| %s | %llu | %.2f (%.2f) | %.2f (%.2f) | %.0f | %.0f | %.0f |\n", c.label,
			            static_cast<unsigned long long>(pages), Median(tighten),
			            Median(tighten_p99), Median(loosen), Median(loosen_p99), Median(touch),
			            Median(calls), Median(bg));
			std::fflush(stdout);
		}
	}
}

// ---- test: faults --------------------------------------------------------------------------

void TestFaults(const Options& options, const Mapping& mapping) {
	std::printf("\n## faults: us per write-fault round trip (exception through "
	            "Common::HostException + one single-page loosening call in the handler), %s "
	            "mapping, %.1f s x %d\n",
	            Name(options.kind), options.seconds, options.reps);
	std::printf("| faulting threads | pacing | round trip us, mean | p50 | p99 | faults/s in "
	            "total | single loosening call alone, us | exception part = round trip - call, "
	            "us |\n");
	std::printf("|---|---|---|---|---|---|---|---|\n");
	// The loosening call alone, on this thread, for the subtraction.
	double call_alone = 0.0;
	{
		std::vector<double> values;
		for (int rep = 0; rep < options.reps; rep++) {
			values.push_back(MeasureCalls(mapping.view, 1, options.seconds / 2, true, nullptr)
			                     .loosen_us);
		}
		call_alone = Median(values);
	}
	struct Case {
		int    threads;
		double rate;
	};
	const Case cases[] = {{1, 0}, {1, 10000}, {4, 0}, {4, 80000}, {8, 0}, {8, 80000}};
	for (const auto& c: cases) {
		std::vector<double> mean, p50, p99, rate;
		for (int rep = 0; rep < options.reps; rep++) {
			Background background;
			background.Start(Work::Fault, c.threads, c.rate, mapping.view + MAIN_BYTES,
			                 options.pool_pages, {});
			const auto start = Ticks();
			Sleep(static_cast<DWORD>(options.seconds * 1000.0));
			background.Stop();
			const double elapsed = ToNs(Ticks() - start) / 1e9;
			auto         all     = background.EventTicks();
			uint64_t     handled = 0;
			for (const auto& w: background.workers) {
				handled += w->faults;
			}
			if (handled != background.Events()) {
				std::printf("fault count mismatch: %llu writes, %llu handled\n",
				            static_cast<unsigned long long>(background.Events()),
				            static_cast<unsigned long long>(handled));
			}
			mean.push_back(all.MeanUs());
			p50.push_back(all.PercentileUs(0.50));
			p99.push_back(all.PercentileUs(0.99));
			rate.push_back(static_cast<double>(background.Events()) / elapsed);
		}
		char pacing[64];
		if (c.rate > 0) {
			std::snprintf(pacing, sizeof(pacing), "%.0f/s in total", c.rate);
		} else {
			std::snprintf(pacing, sizeof(pacing), "unpaced");
		}
		std::printf("| %d | %s | %.2f | %.2f | %.2f | %.0f | %.2f | %.2f |\n", c.threads, pacing,
		            Median(mean), Median(p50), Median(p99), Median(rate), call_alone,
		            Median(mean) - call_alone);
		std::fflush(stdout);
	}
}

// ---- test: compute (H2) --------------------------------------------------------------------

struct ComputeResult {
	double units_per_s = 0;  // Loop throughput.
	double gaps_per_s  = 0;  // Interruptions longer than 0.3 us beyond the unit time.
	double gap_us_per_s = 0; // Their summed excess: time taken from the loop.
	double max_gap_us  = 0;
	double events_per_s = 0, bulk_per_s = 0;
	double interrupts_per_s = 0;
	double event_us = 0;
};

ComputeResult MeasureCompute(double seconds, Background* background) {
	// The unit time without interruption: the smallest of a warm-up.
	uint64_t x       = 88172645463325252ull;
	uint64_t typical = UINT64_MAX;
	uint64_t last    = Ticks();
	for (int i = 0; i < 200000; i++) {
		x              = Arithmetic(x);
		const auto now = Ticks();
		typical        = std::min(typical, now - last);
		last           = now;
	}
	const uint64_t threshold = typical + FromSeconds(0.3e-6);
	uint64_t       units = 0, gaps = 0, gap_ticks = 0, max_gap = 0;
	const auto     events0     = background != nullptr ? background->Events() : 0;
	const auto     bulk0       = background != nullptr ? background->BulkCalls() : 0;
	const auto     interrupts0 = SystemInterrupts();
	const auto     start       = Ticks();
	const auto     end         = start + FromSeconds(seconds);
	last                       = start;
	for (;;) {
		x              = Arithmetic(x);
		const auto now = Ticks();
		const auto d   = now - last;
		last           = now;
		units++;
		if (d > threshold) {
			gaps++;
			gap_ticks += d - typical;
			max_gap = std::max(max_gap, d - typical);
		}
		if (now >= end) {
			break;
		}
	}
	const double  elapsed = ToNs(last - start) / 1e9;
	ComputeResult r;
	r.units_per_s  = static_cast<double>(units) / elapsed;
	r.gaps_per_s   = static_cast<double>(gaps) / elapsed;
	r.gap_us_per_s = ToNs(gap_ticks) / 1000.0 / elapsed;
	r.max_gap_us   = ToNs(max_gap) / 1000.0;
	r.interrupts_per_s = static_cast<double>(SystemInterrupts() - interrupts0) / elapsed;
	if (background != nullptr) {
		r.events_per_s = static_cast<double>(background->Events() - events0) / elapsed;
		r.bulk_per_s   = static_cast<double>(background->BulkCalls() - bulk0) / elapsed;
	}
	if (x == 0) {
		std::printf("unexpected\n");
	}
	return r;
}

void TestCompute(const Options& options, const Mapping& mapping) {
	std::printf("\n## compute (H2): a fixed arithmetic loop on a thread that makes no call, %s, "
	            "beside %d helper threads, %s mapping, %.1f s x %d, conditions interleaved\n",
	            options.pin ? "pinned to logical processor 2 (helpers on 4, 6, 8, 10, ...)"
	                        : "pinned nowhere",
	            options.helpers, Name(options.kind), options.seconds, options.reps);
	struct Condition {
		Work   work;
		double rate;
		int    helpers;
	};
	std::vector<Condition> conditions;
	conditions.push_back({Work::Spin, 0, 0});               // Alone.
	for (int i = 0; i < options.rate_count; i++) {
		conditions.push_back({Work::Spin, options.rates[i], options.helpers}); // Control.
	}
	for (const Work work: {Work::Tighten, Work::Loosen, Work::Pair, Work::Fault}) {
		for (int i = 0; i < options.rate_count; i++) {
			conditions.push_back({work, options.rates[i], options.helpers});
		}
	}
	std::vector<std::vector<ComputeResult>> results(conditions.size());
	if (options.pin) {
		SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR {1} << 2u);
	}
	std::vector<int> cpus;
	if (options.pin) {
		for (int i = 0; i < options.helpers; i++) {
			cpus.push_back(4 + 2 * i);
		}
	}
	for (int rep = 0; rep < options.reps; rep++) {
		for (size_t i = 0; i < conditions.size(); i++) {
			const auto& c = conditions[i];
			Background  background;
			if (c.helpers != 0) {
				background.Start(c.work, c.helpers, c.rate, mapping.view + MAIN_BYTES,
				                 options.pool_pages, cpus);
				Sleep(50);
			}
			auto r = MeasureCompute(options.seconds, c.helpers != 0 ? &background : nullptr);
			background.Stop();
			r.event_us = background.EventTicks().MeanUs();
			results[i].push_back(r);
		}
	}
	if (options.pin) {
		DWORD_PTR process_mask = 0, system_mask = 0;
		GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask);
		SetThreadAffinityMask(GetCurrentThread(), process_mask);
	}
	std::printf("| helpers do | asked events/s | made events/s | bulk calls/s | loop units/s | "
	            "loop time lost vs its control, %% | interruptions/s of the loop (> 0.3 us) | "
	            "us/s inside them | longest us | system interrupts/s | helper us per event |\n");
	std::printf("|---|---|---|---|---|---|---|---|---|---|---|\n");
	const auto median_of = [&](size_t i, double ComputeResult::*field) {
		std::vector<double> values;
		for (const auto& r: results[i]) {
			values.push_back(r.*field);
		}
		return Median(values);
	};
	for (size_t i = 0; i < conditions.size(); i++) {
		const auto& c = conditions[i];
		// The control of a paced condition: helpers spinning at the same rate without calls.
		size_t control = 0;
		for (size_t j = 0; j < conditions.size(); j++) {
			if (conditions[j].work == Work::Spin && conditions[j].helpers == c.helpers &&
			    conditions[j].rate == c.rate) {
				control = j;
			}
		}
		const double units         = median_of(i, &ComputeResult::units_per_s);
		const double control_units = median_of(control, &ComputeResult::units_per_s);
		const char*  label = c.helpers == 0 ? "no helper threads"
		                     : c.work == Work::Spin ? "spin only (control)" : Name(c.work);
		std::printf("| %s | %.0f | %.0f | %.1f | %.0f | %.2f | %.0f | %.0f | %.1f | %.0f | %.2f |\n",
		            label, c.rate, median_of(i, &ComputeResult::events_per_s),
		            median_of(i, &ComputeResult::bulk_per_s), units,
		            (1.0 - units / control_units) * 100.0,
		            median_of(i, &ComputeResult::gaps_per_s),
		            median_of(i, &ComputeResult::gap_us_per_s),
		            median_of(i, &ComputeResult::max_gap_us),
		            median_of(i, &ComputeResult::interrupts_per_s),
		            median_of(i, &ComputeResult::event_us));
	}
	std::fflush(stdout);
}

// ---- test: tlb (H1) ------------------------------------------------------------------------

void TestTlb(const Options& options, const Mapping& mapping) {
	std::printf("\n## tlb (H1): time of one pass over a working set (one read per page, fixed "
	            "random order) right after the thread's own call on other pages, %s mapping; "
	            "median of 2000 passes\n",
	            Name(options.kind));
	std::printf("| working set pages | action before the pass | pass us | extra vs no action, us "
	            "| extra per working-set page, ns |\n");
	std::printf("|---|---|---|---|---|\n");
	struct Action {
		const char* label;
		int         kind; // 0 none, 1 tighten, 2 loosen, 3 same protection, 4 VirtualQuery
		uint64_t    pages;
	};
	const Action actions[] = {
	    {"none", 0, 0},
	    {"VirtualQuery (a system call that changes nothing)", 4, 1},
	    {"RW -> RW, 1 page (same protection)", 3, 1},
	    {"loosen RO -> RW, 1 page", 2, 1},
	    {"tighten RW -> RO, 1 page", 1, 1},
	    {"tighten RW -> RO, 8 pages", 1, 8},
	    {"tighten RW -> RO, 64 pages", 1, 64},
	    {"tighten RW -> RO, 512 pages", 1, 512},
	    {"loosen RO -> RW, 512 pages", 2, 512},
	};
	for (const uint64_t set_pages: {1024ull, 3072ull}) {
		auto* set = static_cast<uint8_t*>(
		    VirtualAlloc(nullptr, set_pages * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
		if (set == nullptr) {
			Die("working set allocation failed");
		}
		std::vector<uint32_t> order(set_pages);
		for (uint32_t i = 0; i < set_pages; i++) {
			order[i]      = i;
			set[i * PAGE] = static_cast<uint8_t>(i);
		}
		uint64_t seed = 0x243F6A8885A308D3ull;
		for (size_t i = set_pages - 1; i > 0; i--) {
			seed = Arithmetic(seed);
			std::swap(order[i], order[seed % (i + 1)]);
		}
		const auto pass = [&]() noexcept {
			uint64_t   sum = 0;
			const auto a   = Ticks();
			for (const auto page: order) {
				sum += set[uint64_t {page} * PAGE + ((uint64_t {page} * 64u) & (PAGE - 1))];
			}
			const auto b = Ticks();
			*static_cast<volatile uint8_t*>(set) = static_cast<uint8_t>(sum);
			return b - a;
		};
		double baseline = 0.0;
		for (const auto& action: actions) {
			std::vector<double> values;
			values.reserve(2000);
			auto* target = mapping.view;
			for (int trial = 0; trial < 2000; trial++) {
				// Prepare: the state the action starts from, with written pages.
				if (action.kind == 2) {
					Touch(target, action.pages, 1);
					Protect(target, action.pages, PAGE_READONLY);
				} else if (action.kind == 1 || action.kind == 3) {
					Touch(target, action.pages, 1);
				}
				(void)pass();
				(void)pass();
				switch (action.kind) {
					case 1: Protect(target, action.pages, PAGE_READONLY); break;
					case 2: Protect(target, action.pages, PAGE_READWRITE); break;
					case 3: Protect(target, action.pages, PAGE_READWRITE); break;
					case 4: {
						MEMORY_BASIC_INFORMATION info {};
						VirtualQuery(target, &info, sizeof(info));
						break;
					}
					default: break;
				}
				values.push_back(ToNs(pass()) / 1000.0);
				if (action.kind == 1) {
					Protect(target, action.pages, PAGE_READWRITE);
				}
			}
			const double us = Median(values);
			if (action.kind == 0) {
				baseline = us;
			}
			std::printf("| %llu | %s | %.2f | %.2f | %.1f |\n",
			            static_cast<unsigned long long>(set_pages), action.label, us, us - baseline,
			            (us - baseline) * 1000.0 / static_cast<double>(set_pages));
			std::fflush(stdout);
		}
		VirtualFree(set, 0, MEM_RELEASE);
	}
}

void PrintEnvironment(const Options& options) {
	SYSTEM_INFO info {};
	GetSystemInfo(&info);
	int  cpu[4] {};
	char brand[49] {};
	for (int i = 0; i < 3; i++) {
		__cpuid(cpu, static_cast<int>(0x80000002u + static_cast<unsigned>(i)));
		std::memcpy(brand + i * 16, cpu, 16);
	}
	SYSTEMTIME time {};
	GetLocalTime(&time);
	std::printf("# protect_bench %04u-%02u-%02u %02u:%02u:%02u local\n", time.wYear, time.wMonth,
	            time.wDay, time.wHour, time.wMinute, time.wSecond);
	std::printf("cpu: %s, %lu logical processors, page %lu bytes\n", brand,
	            static_cast<unsigned long>(info.dwNumberOfProcessors),
	            static_cast<unsigned long>(info.dwPageSize));
	std::printf("time-stamp counter: %.4f ns per tick (%.1f MHz)\n", g_ns_per_tick,
	            1000.0 / g_ns_per_tick);
	std::printf("options: test=%s mapping=%s seconds=%.2f reps=%d helpers=%d pool_pages=%llu "
	            "pin=%d\n",
	            options.test.c_str(), Name(options.kind), options.seconds, options.reps,
	            options.helpers, static_cast<unsigned long long>(options.pool_pages),
	            options.pin ? 1 : 0);
}

} // namespace

int main(int argc, char** argv) {
	Options options;
	for (int i = 1; i < argc; i++) {
		const std::string arg  = argv[i];
		const auto        next = [&]() -> const char* {
			if (i + 1 >= argc) {
				std::fprintf(stderr, "protect_bench: %s needs a value\n", arg.c_str());
				std::exit(2);
			}
			return argv[++i];
		};
		if (arg == "--seconds") {
			options.seconds = std::atof(next());
		} else if (arg == "--reps") {
			options.reps = std::atoi(next());
		} else if (arg == "--mapping") {
			options.kind = std::strcmp(next(), "private") == 0 ? Kind::Private : Kind::Section;
		} else if (arg == "--test") {
			options.test = next();
		} else if (arg == "--pin") {
			options.pin = true;
		} else if (arg == "--helpers") {
			options.helpers = std::atoi(next());
		} else if (arg == "--pool-pages") {
			options.pool_pages = std::strtoull(next(), nullptr, 0);
		} else if (arg == "--rates") {
			options.rate_count = 0;
			std::string list   = next();
			for (size_t at = 0; at < list.size() && options.rate_count < 8;) {
				const auto comma                      = list.find(',', at);
				options.rates[options.rate_count++] = std::atof(list.substr(at, comma - at).c_str());
				if (comma == std::string::npos) {
					break;
				}
				at = comma + 1;
			}
		} else {
			std::printf("usage: protect_bench [--test all|calls|faults|compute|tlb] [--mapping "
			            "section|private] [--seconds S] [--reps N] [--rates a,b,...] [--helpers N] "
			            "[--pool-pages N] [--pin]\n");
			return arg == "--help" ? 0 : 2;
		}
	}
	if (options.reps < 1 || options.seconds <= 0.0 || options.helpers < 1 || options.helpers > 16 ||
	    options.pool_pages < 16 || options.pool_pages > 16384) {
		std::fprintf(stderr, "protect_bench: bad option value\n");
		return 2;
	}
	Calibrate();
	PrintEnvironment(options);
	// 16 MiB for the measuring thread, then one pool per background thread (up to 16).
	const uint64_t size    = MAIN_BYTES + 16ull * options.pool_pages * PAGE;
	const auto     mapping = Map(options.kind, size);
	g_fault_begin.store(reinterpret_cast<uint64_t>(mapping.view), std::memory_order_relaxed);
	g_fault_end.store(reinterpret_cast<uint64_t>(mapping.view) + size, std::memory_order_relaxed);
	if (!Common::HostException::InstallHandler(BenchFaultHandler)) {
		Die("exception handler installation failed");
	}
	const auto all = options.test == "all";
	if (all || options.test == "calls") {
		TestCalls(options, mapping);
	}
	if (all || options.test == "faults") {
		TestFaults(options, mapping);
	}
	if (all || options.test == "compute") {
		TestCompute(options, mapping);
	}
	if (all || options.test == "tlb") {
		TestTlb(options, mapping);
	}
	std::printf("\nprotect_bench: done\n");
	return 0;
}

#else

int main() {
	std::puts("protect_bench: Windows only");
	return 0;
}

#endif
