#include "common/corePlacement.h"

#include "common/abSwitch.h"
#include "common/config.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // IWYU pragma: keep
#include <tlhelp32.h>
#include <intrin.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Common::CorePlacement {

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

std::atomic_int g_reserved_processor {-1};
std::atomic_int g_record_processor {-1};

int ConfiguredProcessor() {
	static const int processor = [] {
		const char* value  = std::getenv("KYTY_GPU_CORE");
		const int   parsed = value != nullptr && value[0] != '\0' ? std::atoi(value) : 2;
		return parsed >= 0 && parsed < 64 ? parsed : 2;
	}();
	return processor;
}

// The record-stream consumer's core (AbSwitch OWN_CORES). 0 means none: logical processor 0 is
// the main thread's core and never a good own core.
int ConfiguredRecordProcessor() {
	static const int processor = [] {
		const char* value  = std::getenv("KYTY_RECORD_CORE");
		const int   parsed = value != nullptr && value[0] != '\0' ? std::atoi(value) : 4;
		return parsed > 0 && parsed < 64 ? parsed : 0;
	}();
	return processor;
}

DWORD_PTR ProcessMask() {
	DWORD_PTR process_mask = 0;
	DWORD_PTR system_mask  = 0;
	return GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) != 0
	           ? process_mask
	           : 0;
}

// Windows numbers the two logical processors of an SMT core next to each other.
DWORD_PTR CoreMask(int processor) {
	return DWORD_PTR {3} << (static_cast<unsigned>(processor) & ~1u);
}

// Every thread of the process except the caller and `skip_id`.
template <typename Func>
void ForEachOtherThread(Func&& func, DWORD skip_id = 0) {
	const auto snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snapshot == INVALID_HANDLE_VALUE) {
		return;
	}
	THREADENTRY32 entry {};
	entry.dwSize          = sizeof(entry);
	const auto process_id = GetCurrentProcessId();
	const auto self_id    = GetCurrentThreadId();
	for (BOOL more = Thread32First(snapshot, &entry); more != FALSE;
	     more      = Thread32Next(snapshot, &entry)) {
		if (entry.th32OwnerProcessID != process_id || entry.th32ThreadID == self_id ||
		    entry.th32ThreadID == skip_id) {
			continue;
		}
		if (const auto thread = OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, FALSE,
		                                   entry.th32ThreadID);
		    thread != nullptr) {
			func(thread);
			CloseHandle(thread);
		}
	}
	CloseHandle(snapshot);
}

} // namespace

void SetReserved(bool reserved) {
	const auto process_mask = ProcessMask();
	if (process_mask == 0) {
		return;
	}
	const int  processor = ConfiguredProcessor();
	const auto others    = reserved ? process_mask & ~CoreMask(processor) : process_mask;
	if (others == 0 || (reserved && (process_mask & (DWORD_PTR {1} << processor)) == 0)) {
		return;
	}
	g_reserved_processor.store(reserved ? processor : -1, std::memory_order_relaxed);
	SetThreadAffinityMask(GetCurrentThread(), reserved ? DWORD_PTR {1} << processor : process_mask);
	SetThreadPriority(GetCurrentThread(),
	                  reserved ? THREAD_PRIORITY_ABOVE_NORMAL : THREAD_PRIORITY_NORMAL);
	ForEachOtherThread([others](HANDLE thread) { SetThreadAffinityMask(thread, others); });
	std::printf("core placement: %s logical processor %d for the GPU thread\n",
	            reserved ? "reserved" : "released", processor);
	std::fflush(stdout);
}

void KeepOffReservedCore() {
	const int processor = g_reserved_processor.load(std::memory_order_relaxed);
	if (processor < 0) {
		return;
	}
	DWORD_PTR reserved = CoreMask(processor);
	if (const int record = g_record_processor.load(std::memory_order_relaxed); record > 0) {
		reserved |= CoreMask(record);
	}
	if (const auto mask = ProcessMask() & ~reserved; mask != 0) {
		SetThreadAffinityMask(GetCurrentThread(), mask);
	}
}

void SetOwnCores(bool own, unsigned record_thread_id) {
	const auto process_mask = ProcessMask();
	if (process_mask == 0) {
		return;
	}
	const auto restore_all = [&] {
		SetThreadAffinityMask(GetCurrentThread(), process_mask);
		ForEachOtherThread(
		    [process_mask](HANDLE thread) { SetThreadAffinityMask(thread, process_mask); });
	};
	if (!own) {
		restore_all();
		g_reserved_processor.store(-1, std::memory_order_relaxed);
		g_record_processor.store(-1, std::memory_order_relaxed);
		std::printf("core placement: own cores released\n");
		std::fflush(stdout);
		return;
	}

	const int  gpu      = ConfiguredProcessor();
	const auto gpu_bit  = DWORD_PTR {1} << gpu;
	if ((process_mask & gpu_bit) == 0) {
		return;
	}
	// The consumer's core, when configured and different from the GPU thread's physical core.
	int       record       = ConfiguredRecordProcessor();
	DWORD_PTR record_bit   = 0;
	DWORD_PTR reserved     = CoreMask(gpu);
	if (record > 0 && (record & ~1) != (gpu & ~1) &&
	    (process_mask & (DWORD_PTR {1} << record)) != 0) {
		record_bit = DWORD_PTR {1} << record;
		reserved |= CoreMask(record);
	} else {
		record = 0;
	}
	const auto others = process_mask & ~reserved;
	// The guest needs its threads somewhere: at least six logical processors left.
	int remaining = 0;
	for (auto bits = others; bits != 0; bits &= bits - 1) {
		remaining++;
	}
	if (others == 0 || remaining < 6) {
		return;
	}

	// Entering from RESERVE_CORE or from a previous placement: widen every mask first, then pin.
	restore_all();
	SetThreadAffinityMask(GetCurrentThread(), gpu_bit);
	if (record_bit != 0 && record_thread_id != 0) {
		if (const auto thread = OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, FALSE,
		                                   record_thread_id);
		    thread != nullptr) {
			SetThreadAffinityMask(thread, record_bit);
			CloseHandle(thread);
		} else {
			record     = 0;
			record_bit = 0;
		}
	}
	ForEachOtherThread([others](HANDLE thread) { SetThreadAffinityMask(thread, others); },
	                   record_thread_id);
	g_reserved_processor.store(gpu, std::memory_order_relaxed);
	g_record_processor.store(record, std::memory_order_relaxed);
	std::printf("core placement: own cores logical %d (GPU) and %d (record)%s\n", gpu, record,
	            record == 0 ? " - no consumer yet" : "");
	std::fflush(stdout);
}

void SetCurrentThreadAboveNormal(bool above_normal) {
	SetThreadPriority(GetCurrentThread(),
	                  above_normal ? THREAD_PRIORITY_ABOVE_NORMAL : THREAD_PRIORITY_NORMAL);
}

namespace {

enum class GuardMode : uint8_t { Off, On, Ab };

GuardMode ConfiguredGuard() {
	static const GuardMode mode = [] {
		const char* value = std::getenv("KYTY_CORE_GUARD");
		if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0) {
			return GuardMode::Off;
		}
		const auto parsed = std::strcmp(value, "ab") == 0 ? GuardMode::Ab : GuardMode::On;
		std::printf("core-guard: KYTY_CORE_GUARD=%s -> %s\n", value,
		            parsed == GuardMode::Ab ? "follows AbSwitch bit 56" : "on");
		std::fflush(stdout);
		return parsed;
	}();
	return mode;
}

using GuardWait = void (*)(void* address, uint32_t timeout_tsc, uint32_t hints);

struct Guard {
	HANDLE    thread        = nullptr;
	HANDLE    wake          = nullptr;
	GuardWait wait          = nullptr; // null: PAUSE loop
	uint32_t  timeout_tsc   = 0;
	uint32_t  hints         = 0xf0;
	ULONG     guard_set     = 0;
	ULONG     cp_set        = 0;
	ULONG     both_sets[2]  = {};
	int       guard_lp      = -1;
	int       cp_lp         = -1;
};

std::atomic_int g_alternate_core {0};
std::atomic_int g_alternate_lp {-1}; // The scout's current choice, for the log only.

// The monitored line: written when the guard has to stop waiting.
alignas(64) std::atomic<uint32_t> g_guard_on {0};

bool HasMonitorX() {
	int regs[4] {};
	__cpuid(regs, static_cast<int>(0x80000000u));
	if (static_cast<uint32_t>(regs[0]) < 0x80000001u) {
		return false;
	}
	__cpuid(regs, static_cast<int>(0x80000001u));
	return ((static_cast<uint32_t>(regs[2]) >> 29u) & 1u) != 0;
}

GuardWait MakeGuardWait() {
	// push rbx; mov rax, rcx; mov ebx, edx; xor ecx, ecx; xor edx, edx; monitorx;
	// mov eax, r8d; mov ecx, 2 (timer on, EBX = time-out in TSC ticks); mwaitx; pop rbx; ret
	static const uint8_t code[] = {0x53, 0x48, 0x89, 0xc8, 0x89, 0xd3, 0x31, 0xc9, 0x31,
	                               0xd2, 0x0f, 0x01, 0xfa, 0x44, 0x89, 0xc0, 0xb9, 0x02,
	                               0x00, 0x00, 0x00, 0x0f, 0x01, 0xfb, 0x5b, 0xc3};
	void* memory = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
	if (memory == nullptr) {
		return nullptr;
	}
	std::memcpy(memory, code, sizeof(code));
	FlushInstructionCache(GetCurrentProcess(), memory, sizeof(code));
	return reinterpret_cast<GuardWait>(memory);
}

DWORD WINAPI GuardRun(void* parameter) {
	const auto* guard = static_cast<const Guard*>(parameter);
	SetThreadDescription(GetCurrentThread(), L"KytyCoreGuard");
	for (;;) {
		WaitForSingleObject(guard->wake, INFINITE);
		while (g_guard_on.load(std::memory_order_relaxed) != 0) {
			if (guard->wait != nullptr) {
				guard->wait(&g_guard_on, guard->timeout_tsc, guard->hints);
			} else {
				for (int i = 0; i < 256; i++) {
					_mm_pause();
				}
			}
		}
	}
}

// The command processor's thread holds the two logical processors of its reserved core as its
// selected CPU sets. The guard takes the lower one, which also serves more device interrupts.
Guard* CreateGuard() {
	ULONG ids[4] {};
	ULONG count = 0;
	if (GetThreadSelectedCpuSets(GetCurrentThread(), ids, 4, &count) == 0 || count != 2) {
		std::printf("core-guard: off, the command processor holds no reserved core of two logical processors\n");
		std::fflush(stdout);
		return nullptr;
	}
	ULONG size = 0;
	GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
	std::vector<uint8_t> buffer(size);
	if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), size,
	                               &size, GetCurrentProcess(), 0) == 0) {
		return nullptr;
	}
	int lps[2] = {-1, -1};
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type != CpuSetInformation) {
			continue;
		}
		for (int i = 0; i < 2; i++) {
			if (entry.CpuSet.Id == ids[i]) {
				lps[i] = entry.CpuSet.LogicalProcessorIndex;
			}
		}
	}
	if (lps[0] < 0 || lps[1] < 0 || lps[0] == lps[1] || lps[0] >= 64 || lps[1] >= 64) {
		return nullptr;
	}
	auto*     guard = new Guard; // Lives as long as the process.
	const int low   = lps[0] < lps[1] ? 0 : 1;
	guard->guard_lp     = lps[low];
	guard->guard_set    = ids[low];
	guard->cp_lp        = lps[1 - low];
	guard->cp_set       = ids[1 - low];
	guard->both_sets[0] = ids[0];
	guard->both_sets[1] = ids[1];
	int wait_kind = 0;
	if (const char* value = std::getenv("KYTY_CORE_GUARD_WAIT"); value != nullptr) {
		wait_kind = std::atoi(value);
	}
	if (wait_kind != 2 && HasMonitorX()) {
		guard->wait  = MakeGuardWait();
		guard->hints = wait_kind == 1 ? 0x00 : 0xf0;
		// About one millisecond, from 20 ms of the performance counter.
		LARGE_INTEGER frequency {};
		LARGE_INTEGER a {};
		LARGE_INTEGER b {};
		QueryPerformanceFrequency(&frequency);
		QueryPerformanceCounter(&a);
		const uint64_t tsc_a = __rdtsc();
		Sleep(20);
		QueryPerformanceCounter(&b);
		const uint64_t tsc_b = __rdtsc();
		const double   hz    = static_cast<double>(tsc_b - tsc_a) * static_cast<double>(frequency.QuadPart) /
		                       static_cast<double>(b.QuadPart - a.QuadPart);
		guard->timeout_tsc   = static_cast<uint32_t>(hz / 1000.0);
	}
	guard->wake   = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	guard->thread = CreateThread(nullptr, 64 * 1024, GuardRun, guard, CREATE_SUSPENDED, nullptr);
	if (guard->wake == nullptr || guard->thread == nullptr) {
		return nullptr;
	}
	SetThreadSelectedCpuSets(guard->thread, &guard->guard_set, 1);
	SetThreadAffinityMask(guard->thread, DWORD_PTR {1} << static_cast<unsigned>(guard->guard_lp));
	SetThreadPriority(guard->thread, THREAD_PRIORITY_TIME_CRITICAL);
	ResumeThread(guard->thread);
	std::printf("core-guard: guard thread on logical processor %d (%s), command processor keeps %d\n",
	            guard->guard_lp,
	            guard->wait == nullptr ? "PAUSE loop" : guard->hints == 0 ? "MWAITX, C1 hint" : "MWAITX, C0 hint",
	            guard->cp_lp);
	std::fflush(stdout);
	return guard;
}

} // namespace

bool GuardWanted() {
	const auto mode = ConfiguredGuard();
	if (mode == GuardMode::Off) [[likely]] {
		return false;
	}
	return mode == GuardMode::On || Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_16K);
}

void SetGuarded(bool guarded) {
	static Guard* guard  = nullptr;
	static bool   failed = false;
	if (guard == nullptr && !failed) {
		guard  = CreateGuard();
		failed = guard == nullptr;
	}
	if (guard == nullptr) {
		return;
	}
	g_guard_on.store(guarded ? 1 : 0, std::memory_order_relaxed);
	if (guarded) {
		SetEvent(guard->wake);
		SetThreadSelectedCpuSets(GetCurrentThread(), &guard->cp_set, 1);
	} else {
		SetThreadSelectedCpuSets(GetCurrentThread(), guard->both_sets, 2);
	}
}

namespace {

enum class CoreChoice : uint8_t { Best, Worst, Ab, Quiet, QuietAb };

CoreChoice ConfiguredCore() {
	static const CoreChoice choice = [] {
		const char* value = std::getenv("KYTY_CP_CORE");
		if (value == nullptr || *value == '\0' || std::strcmp(value, "best") == 0) {
			return CoreChoice::Best;
		}
		const auto parsed = std::strcmp(value, "ab") == 0         ? CoreChoice::Ab
		                    : std::strcmp(value, "quiet") == 0    ? CoreChoice::Quiet
		                    : std::strcmp(value, "quiet-ab") == 0 ? CoreChoice::QuietAb
		                                                           : CoreChoice::Worst;
		std::printf("cp-core: KYTY_CP_CORE=%s -> %s\n", value,
		            parsed == CoreChoice::Ab        ? "lowest-ranked core while AbSwitch bit 56 is set"
		            : parsed == CoreChoice::Quiet   ? "the core with the least foreign load, by measurement"
		            : parsed == CoreChoice::QuietAb ? "the measured quietest core while AbSwitch bit 56 is set"
		                                            : "lowest-ranked core");
		std::fflush(stdout);
		return parsed;
	}();
	return choice;
}

struct CoreSets;

// KYTY_SINK_CORES=<n>[,ab]: see corePlacement.h. cores = 0 when unset.
struct SinkConfig {
	int  cores = 0;
	bool ab    = false;
};

SinkConfig ConfiguredSink() {
	static const SinkConfig config = [] {
		SinkConfig  parsed;
		const char* value = std::getenv("KYTY_SINK_CORES");
		if (value == nullptr || *value == '\0') {
			return parsed;
		}
		parsed.cores = std::clamp(std::atoi(value), 0, 2);
		parsed.ab    = std::strstr(value, ",ab") != nullptr;
		std::printf("cp-core: KYTY_SINK_CORES=%s -> %d highest-ranked core(s) left to other programs%s\n", value,
		            parsed.cores, parsed.ab ? " while AbSwitch bit 56 is set" : "");
		std::fflush(stdout);
		return parsed;
	}();
	return config;
}

std::atomic_int g_sink_on {0};
CoreSets*       g_core_sets = nullptr;

struct CoreSets {
	std::vector<ULONG> original;        // The command processor's reserved core.
	std::vector<ULONG> original_others; // The process default beside it.
	std::vector<ULONG> alternate;
	std::vector<ULONG> alternate_others;
	std::vector<ULONG> alternate_others_sink; // alternate_others without the sink cores (KYTY_SINK_CORES).
	int                original_lp  = -1;
	int                alternate_lp = -1;
};

CoreSets* FindCoreSets() {
	ULONG ids[4] {};
	ULONG count = 0;
	if (GetThreadSelectedCpuSets(GetCurrentThread(), ids, 4, &count) == 0 || count == 0 || count > 4) {
		std::printf("cp-core: unchanged, the command processor holds no reserved core\n");
		std::fflush(stdout);
		return nullptr;
	}
	ULONG size = 0;
	GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
	std::vector<uint8_t> buffer(size);
	if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), size,
	                               &size, GetCurrentProcess(), 0) == 0) {
		return nullptr;
	}
	using CpuSet = decltype(SYSTEM_CPU_SET_INFORMATION::CpuSet);
	std::vector<const CpuSet*> sets;
	int                        reserved_core = -1;
	int                        first_core    = 256;
	int                        efficiency    = 0;
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type != CpuSetInformation ||
		    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
			continue;
		}
		sets.push_back(&entry.CpuSet);
		first_core = std::min<int>(first_core, entry.CpuSet.CoreIndex);
		efficiency = std::max<int>(efficiency, entry.CpuSet.EfficiencyClass);
		if (entry.CpuSet.Id == ids[0]) {
			reserved_core = entry.CpuSet.CoreIndex;
		}
	}
	// The lowest scheduling class, then the highest core index.
	const CpuSet* worst = nullptr;
	for (const auto* set: sets) {
		if (set->CoreIndex == reserved_core || set->CoreIndex == first_core ||
		    set->EfficiencyClass != efficiency) {
			continue;
		}
		if (worst == nullptr || set->SchedulingClass < worst->SchedulingClass ||
		    (set->SchedulingClass == worst->SchedulingClass && set->CoreIndex > worst->CoreIndex)) {
			worst = set;
		}
	}
	if (reserved_core < 0 || worst == nullptr) {
		return nullptr;
	}
	// KYTY_SINK_CORES: the highest scheduling class first, then the highest core index; never the command
	// processor's new core.
	int       sink_core[2] {-1, -1};
	const int sink_count = ConfiguredSink().cores;
	for (int n = 0; n < sink_count; n++) {
		const CpuSet* best = nullptr;
		for (const auto* set: sets) {
			if (set->CoreIndex == worst->CoreIndex || set->CoreIndex == sink_core[0] ||
			    set->EfficiencyClass != efficiency) {
				continue;
			}
			if (best == nullptr || set->SchedulingClass > best->SchedulingClass ||
			    (set->SchedulingClass == best->SchedulingClass && set->CoreIndex > best->CoreIndex)) {
				best = set;
			}
		}
		if (best == nullptr) {
			break;
		}
		sink_core[n] = best->CoreIndex;
	}
	auto* result = new CoreSets; // Lives as long as the process.
	for (const auto* set: sets) {
		const bool is_original  = set->CoreIndex == reserved_core;
		const bool is_alternate = set->CoreIndex == worst->CoreIndex;
		const bool is_sink      = set->CoreIndex == sink_core[0] || set->CoreIndex == sink_core[1];
		(is_original ? result->original : result->original_others).push_back(set->Id);
		(is_alternate ? result->alternate : result->alternate_others).push_back(set->Id);
		if (!is_alternate && !is_sink) {
			result->alternate_others_sink.push_back(set->Id);
		}
		if (is_sink) {
			std::printf("cp-core: sink core %d, logical processor %d (scheduling class %d)\n",
			            static_cast<int>(set->CoreIndex), static_cast<int>(set->LogicalProcessorIndex),
			            static_cast<int>(set->SchedulingClass));
		}
		if (is_original && (result->original_lp < 0 || set->LogicalProcessorIndex < result->original_lp)) {
			result->original_lp = set->LogicalProcessorIndex;
		}
		if (is_alternate && (result->alternate_lp < 0 || set->LogicalProcessorIndex < result->alternate_lp)) {
			result->alternate_lp = set->LogicalProcessorIndex;
		}
	}
	std::printf("cp-core: reserved core at logical processor %d, lowest-ranked core at logical processor %d "
	            "(scheduling class %d)\n",
	            result->original_lp, result->alternate_lp, static_cast<int>(worst->SchedulingClass));
	std::fflush(stdout);
	return result;
}

// KYTY_CP_CORE=quiet: a scout thread measures, core by core, how busy a core is while no thread of
// this process may use it (the process default CPU sets leave the candidate out for a third of a
// second), and how busy the command processor's own core is beside the command processor. The
// reservation moves to the quietest core when that is clearly better than the current one.
struct ScoutCore {
	std::vector<ULONG> ids;
	std::vector<int>   lps;
	double             load    = -1.0; // Smoothed busy share of the core without this process, in logical processors.
	int                samples = 0;
};

struct Scout {
	CRITICAL_SECTION       lock {};
	std::vector<ScoutCore> cores;       // Candidates: every core of the highest efficiency class but the first.
	std::vector<ULONG>     all;         // Every usable CPU set.
	HANDLE                 cp_thread = nullptr;
	int                    current   = -1; // Index into cores of the command processor's core.
	std::atomic_bool       active {false};
};

Scout* g_scout = nullptr;

// Caller holds the lock. The command processor on cores[current], everybody else off it and off `without`.
void ApplyScout(const Scout& scout, int without) {
	std::vector<ULONG> others;
	for (const auto id: scout.all) {
		const auto& own = scout.cores[static_cast<size_t>(scout.current)].ids;
		bool        skip = std::find(own.begin(), own.end(), id) != own.end();
		if (!skip && without >= 0) {
			const auto& candidate = scout.cores[static_cast<size_t>(without)].ids;
			skip                  = std::find(candidate.begin(), candidate.end(), id) != candidate.end();
		}
		if (!skip) {
			others.push_back(id);
		}
	}
	const auto& own = scout.cores[static_cast<size_t>(scout.current)].ids;
	SetThreadSelectedCpuSets(scout.cp_thread, own.data(), static_cast<ULONG>(own.size()));
	SetProcessDefaultCpuSets(GetCurrentProcess(), others.data(), static_cast<ULONG>(others.size()));
}

struct ScoutSample {
	std::vector<ULONG64> idle;
	uint64_t             tsc       = 0;
	ULONG64              cp_cycles = 0;
};

ScoutSample TakeScoutSample(const Scout& scout) {
	ScoutSample sample;
	const DWORD processors = GetActiveProcessorCount(0);
	sample.idle.resize(processors);
	ULONG bytes = processors * sizeof(ULONG64);
	if (QueryIdleProcessorCycleTime(&bytes, sample.idle.data()) == 0) {
		sample.idle.clear();
	}
	sample.tsc = __rdtsc();
	QueryThreadCycleTime(scout.cp_thread, &sample.cp_cycles);
	return sample;
}

double BusyShare(const ScoutSample& a, const ScoutSample& b, const std::vector<int>& lps) {
	const auto elapsed = static_cast<double>(b.tsc - a.tsc);
	double     busy    = 0.0;
	for (const int lp: lps) {
		if (elapsed <= 0.0 || static_cast<size_t>(lp) >= a.idle.size() || static_cast<size_t>(lp) >= b.idle.size()) {
			return -1.0;
		}
		const auto idle = static_cast<double>(b.idle[static_cast<size_t>(lp)] - a.idle[static_cast<size_t>(lp)]);
		busy += std::clamp(1.0 - idle / elapsed, 0.0, 1.0);
	}
	return busy;
}

DWORD WINAPI ScoutRun(void* parameter) {
	auto* scout = static_cast<Scout*>(parameter);
	SetThreadDescription(GetCurrentThread(), L"KytyCoreScout");
	int    rounds    = 0;
	int    quiet     = 0;    // Rounds without a move.
	int    moves     = 0;
	double left_load = -1.0; // After a move: the load beside the command processor on the core it left.
	bool   frozen    = false;
	for (;;) {
		if (frozen || !scout->active.load(std::memory_order_relaxed)) {
			Sleep(200);
			continue;
		}
		const int count = static_cast<int>(scout->cores.size());
		for (int candidate = 0; candidate < count; candidate++) {
			EnterCriticalSection(&scout->lock);
			const bool run = scout->active.load(std::memory_order_relaxed) && candidate != scout->current;
			if (run) {
				ApplyScout(*scout, candidate);
			}
			const int current = scout->current;
			LeaveCriticalSection(&scout->lock);
			if (!run) {
				continue;
			}
			Sleep(60); // This process's threads leave the candidate.
			const auto a = TakeScoutSample(*scout);
			Sleep(240);
			const auto b = TakeScoutSample(*scout);
			EnterCriticalSection(&scout->lock);
			if (scout->active.load(std::memory_order_relaxed) && scout->current == current) {
				auto&        measured = scout->cores[static_cast<size_t>(candidate)];
				const double load     = BusyShare(a, b, measured.lps);
				if (load >= 0.0) {
					measured.load = measured.samples == 0 ? load : 0.5 * measured.load + 0.5 * load;
					measured.samples++;
				}
				// The command processor's core: what runs there beside the command processor.
				auto&        own      = scout->cores[static_cast<size_t>(current)];
				const double own_busy = BusyShare(a, b, own.lps);
				if (own_busy >= 0.0 && b.tsc > a.tsc) {
					const double beside = std::max(
					    0.0, own_busy - static_cast<double>(b.cp_cycles - a.cp_cycles) / static_cast<double>(b.tsc - a.tsc));
					own.load = own.samples == 0 ? beside : 0.8 * own.load + 0.2 * beside;
					own.samples++;
				}
			}
			LeaveCriticalSection(&scout->lock);
		}
		EnterCriticalSection(&scout->lock);
		if (scout->active.load(std::memory_order_relaxed)) {
			rounds++;
			const auto& own = scout->cores[static_cast<size_t>(scout->current)];
			// After a move: a candidate is measured without the command processor on it. When the new core is
			// no quieter beside the command processor than the old one was, the load follows the command
			// processor (threads that serve it), and moving again would only repeat that.
			if (left_load >= 0.0 && own.samples >= count - 1) {
				if (own.load > left_load - 0.05) {
					frozen = true;
					std::printf("cp-core scan: the load follows the command processor (%.2f beside it here, %.2f on the "
					            "core it left); it stays on logical processor %d\n",
					            own.load, left_load, own.lps[0]);
					std::fflush(stdout);
				}
				left_load = -1.0;
			}
			int best = -1;
			for (int i = 0; i < count; i++) {
				const auto& core = scout->cores[static_cast<size_t>(i)];
				if (i != scout->current && core.samples >= 2 &&
				    (best < 0 || core.load < scout->cores[static_cast<size_t>(best)].load)) {
					best = i;
				}
			}
			char   text[512];
			size_t used = 0;
			for (int i = 0; i < count && used + 24 < sizeof(text); i++) {
				const auto& core = scout->cores[static_cast<size_t>(i)];
				used += static_cast<size_t>(std::snprintf(text + used, sizeof(text) - used, " LP%d%s %.2f", core.lps[0],
				                                         i == scout->current ? "(cp)" : "", core.load));
			}
			const bool move = !frozen && moves < 6 && left_load < 0.0 && best >= 0 && own.samples >= 2 &&
			                  scout->cores[static_cast<size_t>(best)].load + 0.10 < own.load;
			if (move || rounds <= 6 || rounds % 12 == 0) {
				std::printf("cp-core scan %d:%s%s\n", rounds, text, move ? " -> moving" : "");
				std::fflush(stdout);
			}
			if (move) {
				left_load      = own.load;
				moves++;
				scout->current = best;
				// The new core's measurement was taken without the command processor; it starts again beside it.
				scout->cores[static_cast<size_t>(best)].samples = 0;
				quiet                                           = 0;
				g_alternate_lp.store(scout->cores[static_cast<size_t>(best)].lps[0], std::memory_order_relaxed);
			} else {
				quiet++;
			}
			ApplyScout(*scout, -1);
		}
		LeaveCriticalSection(&scout->lock);
		Sleep(quiet >= 4 ? 12000 : 2500);
	}
}

// Called by the command processor's thread. The scout starts on the lowest-ranked core.
Scout* CreateScout(const CoreSets& sets) {
	ULONG size = 0;
	GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
	std::vector<uint8_t> buffer(size);
	if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), size,
	                               &size, GetCurrentProcess(), 0) == 0) {
		return nullptr;
	}
	auto* scout      = new Scout; // Lives as long as the process.
	int   efficiency = 0;
	int   first_core = 256;
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type == CpuSetInformation) {
			efficiency = std::max<int>(efficiency, entry.CpuSet.EfficiencyClass);
			first_core = std::min<int>(first_core, entry.CpuSet.CoreIndex);
		}
	}
	std::vector<int> core_of;
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type != CpuSetInformation ||
		    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
			continue;
		}
		scout->all.push_back(entry.CpuSet.Id);
		if (entry.CpuSet.EfficiencyClass != efficiency || entry.CpuSet.CoreIndex == first_core ||
		    entry.CpuSet.LogicalProcessorIndex >= 64) {
			continue;
		}
		size_t index = 0;
		while (index < core_of.size() && core_of[index] != entry.CpuSet.CoreIndex) {
			index++;
		}
		if (index == core_of.size()) {
			core_of.push_back(entry.CpuSet.CoreIndex);
			scout->cores.emplace_back();
		}
		scout->cores[index].ids.push_back(entry.CpuSet.Id);
		scout->cores[index].lps.push_back(entry.CpuSet.LogicalProcessorIndex);
		if (std::find(sets.alternate.begin(), sets.alternate.end(), entry.CpuSet.Id) != sets.alternate.end()) {
			scout->current = static_cast<int>(index);
		}
	}
	if (scout->cores.size() < 2 || scout->current < 0 ||
	    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &scout->cp_thread, 0, FALSE,
	                    DUPLICATE_SAME_ACCESS) == 0) {
		return nullptr;
	}
	InitializeCriticalSection(&scout->lock);
	const HANDLE thread = CreateThread(nullptr, 128 * 1024, ScoutRun, scout, 0, nullptr);
	if (thread == nullptr) {
		return nullptr;
	}
	CloseHandle(thread);
	return scout;
}

} // namespace

bool AlternateCoreWanted() {
	const auto choice = ConfiguredCore();
	if (choice == CoreChoice::Best) [[likely]] {
		return false;
	}
	return choice == CoreChoice::Worst || choice == CoreChoice::Quiet ||
	       Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_16K);
}

namespace {

// KYTY_CP_FENCE: see corePlacement.h.
struct Fence {
	HANDLE          thread = nullptr;
	HANDLE          wake   = nullptr;
	std::atomic_int on {0};
	DWORD           cp_thread_id = 0;
	DWORD_PTR       all          = 0;
	DWORD_PTR       others       = 0;
	int             cp_lp        = -1;
};

Fence* g_fence = nullptr;

int ConfiguredFence() { // 0 off, 1 on, 2 while AbSwitch bit 56 is set
	static const int mode = [] {
		const char* value = std::getenv("KYTY_CP_FENCE");
		if (value == nullptr || *value == '\0' || std::strcmp(value, "0") == 0) {
			return 0;
		}
		const int parsed = std::strcmp(value, "ab") == 0 ? 2 : 1;
		std::printf("cp-core: KYTY_CP_FENCE=%s -> hard affinity keeps this process's other threads off the "
		            "command processor's core%s\n",
		            value, parsed == 2 ? " while AbSwitch bit 56 is set" : "");
		std::fflush(stdout);
		return parsed;
	}();
	return mode;
}

DWORD WINAPI FenceRun(void* parameter) {
	auto& fence   = *static_cast<Fence*>(parameter);
	int   applied = 0;
	for (;;) {
		WaitForSingleObject(fence.wake, 2000);
		const int on = fence.on.load(std::memory_order_relaxed);
		if (on == 0 && applied == 0) {
			continue;
		}
		const auto mask    = on != 0 ? fence.others : fence.all;
		int        changed = 0;
		SetThreadAffinityMask(GetCurrentThread(), mask);
		ForEachOtherThread(
		    [mask, &changed](HANDLE thread) {
			    // The previous mask comes back: count only the threads that were not fenced yet.
			    if (const auto previous = SetThreadAffinityMask(thread, mask); previous != 0 && previous != mask) {
				    changed++;
			    }
		    },
		    fence.cp_thread_id);
		if (on != applied) {
			std::printf("cp-core: fence %s, %d thread(s) changed, mask 0x%llx\n", on != 0 ? "on" : "off", changed,
			            static_cast<unsigned long long>(mask));
			std::fflush(stdout);
		}
		applied = on;
	}
}

} // namespace

bool FenceWanted() {
	const int mode = ConfiguredFence();
	if (mode == 0) [[likely]] {
		return false;
	}
	return mode == 1 || Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_16K);
}

// Called by the command processor's thread, after SetAlternateCore, while it is on the alternate core.
void SetFence(bool on) {
	if (g_core_sets == nullptr || g_core_sets->alternate_lp < 0) {
		return;
	}
	if (g_fence == nullptr) {
		auto* fence         = new Fence; // Lives as long as the process.
		fence->all          = ProcessMask();
		fence->cp_lp        = g_core_sets->alternate_lp;
		fence->others       = fence->all & ~CoreMask(fence->cp_lp);
		fence->cp_thread_id = GetCurrentThreadId();
		fence->wake         = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (fence->all == 0 || fence->others == 0 || fence->wake == nullptr) {
			delete fence;
			return;
		}
		fence->thread = CreateThread(nullptr, 0, FenceRun, fence, 0, nullptr);
		if (fence->thread == nullptr) {
			CloseHandle(fence->wake);
			delete fence;
			return;
		}
		SetThreadDescription(fence->thread, L"KytyCoreFence");
		g_fence = fence;
	}
	g_fence->on.store(on ? 1 : 0, std::memory_order_relaxed);
	// New guest threads keep off the core themselves (KeepOffReservedCore, pthread.cpp).
	g_reserved_processor.store(on ? g_fence->cp_lp : -1, std::memory_order_relaxed);
	SetEvent(g_fence->wake);
}

bool SinkWanted() {
	const auto config = ConfiguredSink();
	if (config.cores == 0) [[likely]] {
		return false;
	}
	return !config.ab || Common::AbSwitch::Enabled(Common::AbSwitch::DOWNLOAD_WINDOW_16K);
}

// Called by the command processor's thread, after SetAlternateCore. The sink applies only while the
// command processor is on the alternate core of the fixed modes (not with the scout).
void SetSink(bool sink) {
	g_sink_on.store(sink ? 1 : 0, std::memory_order_relaxed);
	const auto choice = ConfiguredCore();
	if (g_core_sets == nullptr || g_alternate_core.load(std::memory_order_relaxed) == 0 ||
	    choice == CoreChoice::Quiet || choice == CoreChoice::QuietAb) {
		return;
	}
	const auto& others = sink ? g_core_sets->alternate_others_sink : g_core_sets->alternate_others;
	SetProcessDefaultCpuSets(GetCurrentProcess(), others.data(), static_cast<ULONG>(others.size()));
}

void SetAlternateCore(bool alternate) {
	static bool failed = false;
	if (g_core_sets == nullptr && !failed) {
		g_core_sets = FindCoreSets();
		failed      = g_core_sets == nullptr;
	}
	CoreSets* const sets = g_core_sets;
	if (sets == nullptr) {
		return;
	}
	const auto choice = ConfiguredCore();
	if (choice == CoreChoice::Quiet || choice == CoreChoice::QuietAb) {
		static bool scout_failed = false;
		if (g_scout == nullptr && !scout_failed) {
			g_scout      = CreateScout(*sets);
			scout_failed = g_scout == nullptr;
		}
		if (g_scout != nullptr) {
			EnterCriticalSection(&g_scout->lock);
			g_scout->active.store(alternate, std::memory_order_relaxed);
			if (alternate) {
				ApplyScout(*g_scout, -1); // The core the scout chose last, at first the lowest-ranked one.
			} else {
				SetThreadSelectedCpuSets(GetCurrentThread(), sets->original.data(),
				                         static_cast<ULONG>(sets->original.size()));
				SetProcessDefaultCpuSets(GetCurrentProcess(), sets->original_others.data(),
				                         static_cast<ULONG>(sets->original_others.size()));
			}
			LeaveCriticalSection(&g_scout->lock);
			g_alternate_core.store(alternate ? 1 : 0, std::memory_order_relaxed);
			return;
		}
	}
	const bool  sink   = g_sink_on.load(std::memory_order_relaxed) != 0;
	const auto& core   = alternate ? sets->alternate : sets->original;
	const auto& others = !alternate ? sets->original_others
	                     : sink     ? sets->alternate_others_sink
	                                : sets->alternate_others;
	// The thread first, so that it never has an empty choice; then everybody else leaves its new core.
	SetThreadSelectedCpuSets(GetCurrentThread(), core.data(), static_cast<ULONG>(core.size()));
	SetProcessDefaultCpuSets(GetCurrentProcess(), others.data(), static_cast<ULONG>(others.size()));
	g_alternate_core.store(alternate ? 1 : 0, std::memory_order_relaxed);
}

void NameCurrentThread(const wchar_t* name) {
	SetThreadDescription(GetCurrentThread(), name);
}

int TraceState() {
	const bool alternate = g_alternate_core.load(std::memory_order_relaxed) != 0;
	return static_cast<int>(g_guard_on.load(std::memory_order_relaxed) != 0 ? 1 : 0) | (alternate ? 2 : 0) |
	       (alternate && g_sink_on.load(std::memory_order_relaxed) != 0 ? 4 : 0) |
	       (g_fence != nullptr && g_fence->on.load(std::memory_order_relaxed) != 0 ? 8 : 0);
}

#else

void SetReserved(bool /*reserved*/) {}
void SetOwnCores(bool /*own*/, unsigned /*record_thread_id*/) {}
void KeepOffReservedCore() {}
void SetCurrentThreadAboveNormal(bool /*above_normal*/) {}
bool GuardWanted() {
	return false;
}
void SetGuarded(bool /*guarded*/) {}
bool AlternateCoreWanted() {
	return false;
}
void SetAlternateCore(bool /*alternate*/) {}
bool SinkWanted() {
	return false;
}
void SetSink(bool /*sink*/) {}
bool FenceWanted() {
	return false;
}
void SetFence(bool /*fence*/) {}
void NameCurrentThread(const wchar_t* /*name*/) {}
int  TraceState() {
	return 0;
}

#endif

} // namespace Common::CorePlacement
