#define _CRT_SECURE_NO_WARNINGS // NOLINT: fopen and getenv are fine for this local profiling aid.

#include "common/threadSampler.h"

#include "common/config.h"
#include "common/corePlacement.h"
#include "common/debugCounters.h"
#include "common/hostException.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // IWYU pragma: keep

// clang-format off
#include <intrin.h>
#include <psapi.h>
#include <tlhelp32.h>
// clang-format on

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#endif

namespace Common::ThreadSampler {

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

constexpr int MAX_FRAMES = 64;

using Frames = std::array<uint64_t, MAX_FRAMES>;

// Walks the suspended thread's stack with the image unwind tables. Only the innermost frame may
// lack them (a leaf function). Nothing here allocates or locks, since the thread is suspended.
int UnwindGuarded(CONTEXT context, Frames& frames) {
	int count = 0;
	__try {
		while (count < MAX_FRAMES && context.Rip != 0) {
			frames[count++]  = context.Rip;
			DWORD64 image    = 0;
			auto*   function = RtlLookupFunctionEntry(context.Rip, &image, nullptr);
			if (function == nullptr) {
				if (count > 1) {
					break;
				}
				context.Rip = *reinterpret_cast<const DWORD64*>(context.Rsp);
				context.Rsp += 8;
				continue;
			}
			PVOID   handler_data = nullptr;
			DWORD64 establisher  = 0;
			RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, context.Rip, function, &context,
			                 &handler_data, &establisher, nullptr);
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		// Keep the frames walked so far.
	}
	return count;
}

int Unwind(const CONTEXT& context, Frames& frames) {
	// A bad unwind entry faults: let UnwindGuarded's __except take it, not the emulator's handler
	// (a vectored handler, which runs first and treats an unknown fault as fatal).
	const HostException::ScopedPassThrough pass_through;
	return UnwindGuarded(context, frames);
}

bool SamplingEnabled(const char* control) {
	if (control == nullptr) {
		return true;
	}
	std::FILE* file = std::fopen(control, "r");
	if (file == nullptr) {
		return true;
	}
	const int first = std::fgetc(file);
	std::fclose(file);
	return first != '0';
}

void Write(const std::string& path, const std::unordered_map<std::string, uint64_t>& stacks,
           uint64_t samples, uint64_t interval_us) {
	const auto temp = path + ".tmp";
	std::FILE* file = std::fopen(temp.c_str(), "w");
	if (file == nullptr) {
		return;
	}
	std::fprintf(file, "# samples %llu interval_us %llu\n", static_cast<unsigned long long>(samples),
	             static_cast<unsigned long long>(interval_us));
	std::array<HMODULE, 1024> modules {};
	DWORD                     needed = 0;
	if (K32EnumProcessModules(GetCurrentProcess(), modules.data(),
	                          static_cast<DWORD>(sizeof(modules)), &needed) != 0) {
		const auto count = std::min<size_t>(needed / sizeof(HMODULE), modules.size());
		for (size_t i = 0; i < count; i++) {
			MODULEINFO info {};
			char       name[MAX_PATH] {};
			if (K32GetModuleInformation(GetCurrentProcess(), modules[i], &info, sizeof(info)) != 0 &&
			    K32GetModuleFileNameExA(GetCurrentProcess(), modules[i], name, MAX_PATH) != 0) {
				std::fprintf(file, "module %llx %lx %s\n",
				             static_cast<unsigned long long>(
				                 reinterpret_cast<uintptr_t>(info.lpBaseOfDll)),
				             info.SizeOfImage, name);
			}
		}
	}
	for (const auto& [key, count]: stacks) {
		std::fprintf(file, "%llu", static_cast<unsigned long long>(count));
		const auto* frames = reinterpret_cast<const uint64_t*>(key.data());
		for (size_t i = 0; i < key.size() / sizeof(uint64_t); i++) {
			std::fprintf(file, " %llx", static_cast<unsigned long long>(frames[i]));
		}
		std::fputc('\n', file);
	}
	std::fclose(file);
	MoveFileExA(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
}

// The first thread of this process whose description (SetThreadDescription) contains `fragment`.
HANDLE FindThread(const char* fragment) {
	HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snapshot == INVALID_HANDLE_VALUE) {
		return nullptr;
	}
	HANDLE        found = nullptr;
	THREADENTRY32 entry {};
	entry.dwSize = sizeof(entry);
	for (BOOL next = Thread32First(snapshot, &entry); next != 0 && found == nullptr;
	     next      = Thread32Next(snapshot, &entry)) {
		if (entry.th32OwnerProcessID != GetCurrentProcessId()) {
			continue;
		}
		HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
		                               THREAD_QUERY_LIMITED_INFORMATION,
		                           FALSE, entry.th32ThreadID);
		if (thread == nullptr) {
			continue;
		}
		PWSTR description = nullptr;
		if (SUCCEEDED(GetThreadDescription(thread, &description)) && description != nullptr) {
			char name[128] {};
			WideCharToMultiByte(CP_UTF8, 0, description, -1, name, static_cast<int>(sizeof(name)),
			                    nullptr, nullptr);
			LocalFree(description);
			if (std::strstr(name, fragment) != nullptr) {
				found = thread;
				continue;
			}
		}
		CloseHandle(thread);
	}
	CloseHandle(snapshot);
	return found;
}

// KYTY_SAMPLE_FRAMES: the command processor's frame in progress (its flips so far), read by the
// sampler while the sampled thread is suspended.
std::atomic<uint64_t> g_cp_frame {0};

// With a `target` name the sampled thread is looked up by name, again whenever it goes away.
void Run(HANDLE thread, std::string path, const char* control, const char* target,
         uint64_t interval_us) {
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
	HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
	                                      TIMER_ALL_ACCESS);
	std::unordered_map<std::string, uint64_t> stacks;
	uint64_t                                  samples      = 0;
	uint64_t                                  last_write   = GetTickCount64();
	uint64_t                                  last_control = 0;
	bool                                      enabled      = true;
	std::FILE*                                raw          = nullptr;
	if (const char* raw_path = std::getenv("KYTY_SAMPLE_FRAMES");
	    raw_path != nullptr && *raw_path != '\0') {
		raw = std::fopen(raw_path, "w");
		if (raw != nullptr) {
			std::setvbuf(raw, nullptr, _IOFBF, 1u << 20u);
		}
	}
	// Draw classes (threadSampler.h): for the thread that started the sampler, which is the
	// command processor's, unless KYTY_SAMPLE_CLASS=0.
	const char* class_value = std::getenv("KYTY_SAMPLE_CLASS");
	const bool  tag_classes = raw != nullptr && target == nullptr &&
	                         (class_value == nullptr || std::strcmp(class_value, "0") != 0);
	struct HeldSample {
		uint64_t  cp_frame = 0;
		long long qpc      = 0;
		int       count    = 0;
		Frames    frames {};
	};
	std::vector<HeldSample> held(tag_classes ? ClassResolver::Capacity : 0);
	ClassResolver           resolver;
	const auto write_raw = [&](uint64_t cp_frame, long long qpc, const Frames& frames, int count) {
		std::fprintf(raw, "%llu %lld", static_cast<unsigned long long>(cp_frame), qpc);
		for (int i = 0; i < count; i++) {
			std::fprintf(raw, " %llx", static_cast<unsigned long long>(frames[i]));
		}
	};
	const auto write_held = [&](uint32_t slot, uint32_t packet_class) {
		const auto& sample = held[slot];
		write_raw(sample.cp_frame, sample.qpc, sample.frames, sample.count);
		std::fprintf(raw, " %llx\n", static_cast<unsigned long long>(ClassFrame(packet_class)));
	};
	if (tag_classes) {
		Detail::g_class_on.store(true, std::memory_order_relaxed);
		std::printf("sample-class: on; every KYTY_SAMPLE_FRAMES line ends with c1a5500000000<c>00, "
		            "c = 0 outside a packet, 1 shadow-atlas draw, 2 other draw, 3 dispatch, "
		            "4 dropped atlas draw, 5 unresolved\n");
		std::fflush(stdout);
	}
	for (;;) {
		if (timer != nullptr) {
			LARGE_INTEGER due {};
			due.QuadPart = -static_cast<LONGLONG>(interval_us * 10);
			SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
			WaitForSingleObject(timer, INFINITE);
		} else {
			Sleep(1);
		}
		const uint64_t now = GetTickCount64();
		if (now - last_control >= 1000) {
			enabled      = SamplingEnabled(control);
			last_control = now;
			if (thread == nullptr && target != nullptr) {
				thread = FindThread(target);
			}
		}
		// Tests ask for the files at once.
		const uint32_t flush_requests = Detail::g_flush_requests.load(std::memory_order_relaxed);
		const bool flush_now = flush_requests != Detail::g_flushes.load(std::memory_order_relaxed);
		if (now - last_write >= 10000 || flush_now) {
			Write(path, stacks, samples, interval_us);
			last_write = now;
			if (raw != nullptr) {
				std::fflush(raw);
			}
			if (flush_now) {
				Detail::g_flushes.store(flush_requests, std::memory_order_release);
			}
		}
		if (!enabled || thread == nullptr) {
			continue;
		}
		Frames frames {};
		int    count = 0;
		if (SuspendThread(thread) == static_cast<DWORD>(-1)) {
			if (target == nullptr) {
				break; // The thread is gone.
			}
			CloseHandle(thread);
			thread = nullptr;
			continue;
		}
		CONTEXT context {};
		context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
		uint64_t      cp_frame = 0;
		LARGE_INTEGER sampled_at {};
		uint64_t      packet  = 0;
		uint64_t      closed  = 0;
		const bool    stopped = GetThreadContext(thread, &context) != 0;
		if (stopped) {
			count    = Unwind(context, frames);
			cp_frame = g_cp_frame.load(std::memory_order_relaxed);
			QueryPerformanceCounter(&sampled_at);
			if (tag_classes) {
				// The packet in progress and the last class published, as they stand while the
				// thread cannot move; naming the packet makes its end publish its class.
				packet = Detail::g_packet.load(std::memory_order_relaxed);
				closed = Detail::g_closed.load(std::memory_order_relaxed);
				if (packet != 0) {
					Detail::g_sampled.store(packet >> 3u, std::memory_order_relaxed);
				}
			}
		}
		ResumeThread(thread);
		if (tag_classes && stopped) {
			if (count != 0) {
				const uint32_t slot = resolver.Push(packet, write_held);
				held[slot]          = {cp_frame, sampled_at.QuadPart, count, frames};
			}
			resolver.Resolve(packet, closed, write_held);
		}
		if (count == 0) {
			continue;
		}
		if (raw != nullptr && !tag_classes) {
			write_raw(cp_frame, sampled_at.QuadPart, frames, count);
			std::fputc('\n', raw);
		}
		stacks[std::string(reinterpret_cast<const char*>(frames.data()),
		                   static_cast<size_t>(count) * sizeof(uint64_t))]++;
		samples++;
	}
	if (tag_classes) {
		resolver.Drain(write_held);
	}
	Write(path, stacks, samples, interval_us);
}

void WriteModules(std::FILE* file) {
	std::array<HMODULE, 1024> modules {};
	DWORD                     needed = 0;
	if (K32EnumProcessModules(GetCurrentProcess(), modules.data(),
	                          static_cast<DWORD>(sizeof(modules)), &needed) == 0) {
		return;
	}
	const auto count = std::min<size_t>(needed / sizeof(HMODULE), modules.size());
	for (size_t i = 0; i < count; i++) {
		MODULEINFO info {};
		char       name[MAX_PATH] {};
		if (K32GetModuleInformation(GetCurrentProcess(), modules[i], &info, sizeof(info)) != 0 &&
		    K32GetModuleFileNameExA(GetCurrentProcess(), modules[i], name, MAX_PATH) != 0) {
			std::fprintf(file, "module %llx %lx %s\n",
			             static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(info.lpBaseOfDll)),
			             info.SizeOfImage, name);
		}
	}
}

// Every other thread's stack, one thread at a time: suspend, unwind (no allocation or lock while
// the thread is suspended), resume.
void DumpAllThreads(const std::string& path, uint64_t stall_ms, uint32_t index) {
	std::FILE* file = std::fopen(path.c_str(), "w");
	if (file == nullptr) {
		return;
	}
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	std::fprintf(file, "# stall dump %u: no flip for %llu ms, unix_ms %lld\n", index,
	             static_cast<unsigned long long>(stall_ms), static_cast<long long>(unix_ms));
	WriteModules(file);
	HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snapshot != INVALID_HANDLE_VALUE) {
		THREADENTRY32 entry {};
		entry.dwSize = sizeof(entry);
		for (BOOL next = Thread32First(snapshot, &entry); next != 0;
		     next      = Thread32Next(snapshot, &entry)) {
			if (entry.th32OwnerProcessID != GetCurrentProcessId() ||
			    entry.th32ThreadID == GetCurrentThreadId()) {
				continue;
			}
			HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
			                               THREAD_QUERY_LIMITED_INFORMATION,
			                           FALSE, entry.th32ThreadID);
			if (thread == nullptr) {
				continue;
			}
			char  name[128] {};
			PWSTR description = nullptr;
			if (SUCCEEDED(GetThreadDescription(thread, &description)) && description != nullptr) {
				WideCharToMultiByte(CP_UTF8, 0, description, -1, name, static_cast<int>(sizeof(name)),
				                    nullptr, nullptr);
				LocalFree(description);
			}
			Frames frames {};
			int    count = 0;
			if (SuspendThread(thread) != static_cast<DWORD>(-1)) {
				CONTEXT context {};
				context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
				if (GetThreadContext(thread, &context) != 0) {
					count = Unwind(context, frames);
				}
				ResumeThread(thread);
			}
			CloseHandle(thread);
			std::fprintf(file, "thread %lu '%s'", entry.th32ThreadID, name);
			for (int i = 0; i < count; i++) {
				std::fprintf(file, " %llx", static_cast<unsigned long long>(frames[i]));
			}
			std::fputc('\n', file);
		}
		CloseHandle(snapshot);
	}
	std::fclose(file);
}

std::atomic<uint64_t> g_flip_count {0};

void StallWatch(std::string directory) {
	constexpr uint64_t FIRST_MS = 700, SECOND_MS = 1600;
	constexpr uint32_t MAX_DUMPS = 24;
	uint64_t           seen      = 0;
	uint64_t           last_flip = GetTickCount64();
	uint32_t           dumps     = 0;
	uint32_t           episode   = 0; // Dumps taken in the current stall.
	while (dumps < MAX_DUMPS) {
		Sleep(50);
		const uint64_t now   = GetTickCount64();
		const uint64_t flips = g_flip_count.load(std::memory_order_relaxed);
		if (flips != seen) {
			seen      = flips;
			last_flip = now;
			episode   = 0;
			continue;
		}
		const uint64_t stall = now - last_flip;
		if ((episode == 0 && stall >= FIRST_MS) || (episode == 1 && stall >= SECOND_MS)) {
			const auto path = directory + "/stall-" + std::to_string(dumps) + ".txt";
			DumpAllThreads(path, stall, dumps);
			std::printf("stall-dump: %s (no flip for %llu ms)\n", path.c_str(),
			            static_cast<unsigned long long>(stall));
			std::fflush(stdout);
			dumps++;
			episode++;
		}
	}
}

} // namespace

void NoteFlip() {
	static const bool enabled = [] {
		const char* directory = std::getenv("KYTY_STALL_DUMPS");
		if (directory == nullptr || *directory == '\0') {
			return false;
		}
		CreateDirectoryA(directory, nullptr);
		std::thread(StallWatch, std::string(directory)).detach();
		return true;
	}();
	if (enabled) {
		g_flip_count.fetch_add(1, std::memory_order_relaxed);
	}
}

void NoteCpFrame(int kind) {
	static std::FILE* const file = []() -> std::FILE* {
		const char* path = std::getenv("KYTY_SAMPLE_FRAMES");
		if (path == nullptr || *path == '\0') {
			return nullptr;
		}
		std::FILE* out = std::fopen((std::string(path) + ".frames").c_str(), "w");
		if (out != nullptr) {
			LARGE_INTEGER frequency {};
			QueryPerformanceFrequency(&frequency);
			std::fprintf(out,
			             "# qpc_hz %lld columns: frame kind qpc cycles kernel_100ns user_100ns draws "
			             "dispatches gpu_thread_waits gpu_thread_wait_ns gpu_faults srt_walker_faults "
			             "written_bindings record_packets record_bytes chain_taken read_fast_hits "
			             "buffer_upload_bytes dirty_reads_changed dirty_reads_unchanged submits "
			             "srt_memo_calls srt_memo_hits lp tsc aperf mperf",
			             static_cast<long long>(frequency.QuadPart));
			// One idle cycle counter per logical processor of the thread's group (tsc units).
			const DWORD processors = std::min<DWORD>(GetActiveProcessorCount(0), 64);
			for (DWORD i = 0; i < processors; i++) {
				std::fprintf(out, " idle%lu", static_cast<unsigned long>(i));
			}
			// Interrupt count and interrupt + DPC time (100 ns, tick-sampled) per logical processor.
			for (DWORD i = 0; i < processors; i++) {
				std::fprintf(out, " irq%lu", static_cast<unsigned long>(i));
			}
			for (DWORD i = 0; i < processors; i++) {
				std::fprintf(out, " irqt%lu", static_cast<unsigned long>(i));
			}
			// Common::CorePlacement::TraceState at the flip (a level, not a running total).
			std::fprintf(out, " place");
			std::fprintf(out, "\n");
		}
		return out;
	}();
	if (file == nullptr) [[likely]] {
		return;
	}
	using Common::DebugCounters::Counter;
	using Common::DebugCounters::Get;
	static std::mutex mutex;
	const std::lock_guard lock(mutex);
	LARGE_INTEGER now {};
	QueryPerformanceCounter(&now);
	ULONG64 cycles = 0;
	QueryThreadCycleTime(GetCurrentThread(), &cycles);
	FILETIME created {}, exited {}, kernel {}, user {};
	GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user);
	const auto ticks = [](const FILETIME& time) {
		return (static_cast<unsigned long long>(time.dwHighDateTime) << 32u) | time.dwLowDateTime;
	};
	// Effective clock and core sharing of the frame. RDPRU (AMD, CPUID 8000_0008 EBX bit 4) reads
	// MPERF (0) and APERF (1) of the logical processor the thread is on: delta APERF / delta MPERF
	// is the clock the core really ran at, relative to its nominal one. The idle cycle counters
	// say how busy every logical processor was (the CP core's sibling included).
	using Rdpru = uint64_t (*)(uint32_t);
	static const Rdpru rdpru = []() -> Rdpru {
		int regs[4] {};
		__cpuid(regs, static_cast<int>(0x80000000u));
		if (static_cast<unsigned>(regs[0]) < 0x80000008u) {
			return nullptr;
		}
		__cpuid(regs, static_cast<int>(0x80000008u));
		if (((static_cast<unsigned>(regs[1]) >> 4u) & 1u) == 0) {
			return nullptr;
		}
		// rdpru; shl rdx, 32; or rax, rdx; ret (the register number arrives in ecx).
		static const uint8_t code[] = {0x0f, 0x01, 0xfd, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0xc3};
		void* stub = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
		if (stub == nullptr) {
			return nullptr;
		}
		std::memcpy(stub, code, sizeof(code));
		return reinterpret_cast<Rdpru>(stub);
	}();
	const DWORD    lp    = GetCurrentProcessorNumber();
	const uint64_t aperf = rdpru != nullptr ? rdpru(1) : 0;
	const uint64_t mperf = rdpru != nullptr ? rdpru(0) : 0;
	const uint64_t tsc   = __rdtsc();
	ULONG64        idle[64] {};
	ULONG          idle_bytes = sizeof(idle);
	static const DWORD processors = std::min<DWORD>(GetActiveProcessorCount(0), 64);
	if (QueryIdleProcessorCycleTime(&idle_bytes, idle) == 0) {
		idle_bytes = 0;
	}
	// SystemProcessorPerformanceInformation (class 8): per logical processor idle, kernel, user,
	// DPC and interrupt time and the interrupt count.
	struct ProcessorPerformance {
		LARGE_INTEGER idle, kernel, user, dpc, interrupt;
		ULONG         interrupt_count;
	};
	using QuerySystem = LONG(__stdcall*)(int, void*, ULONG, ULONG*);
	static const QuerySystem query_system = reinterpret_cast<QuerySystem>(reinterpret_cast<void*>(
	    GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtQuerySystemInformation")));
	ProcessorPerformance performance[64] {};
	ULONG                performance_bytes = 0;
	if (query_system == nullptr ||
	    query_system(8, performance, processors * sizeof(ProcessorPerformance), &performance_bytes) < 0) {
		performance_bytes = 0;
	}
	const auto frame = g_cp_frame.fetch_add(1, std::memory_order_relaxed);
	std::fprintf(file,
	             "%llu %d %lld %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu "
	             "%llu %llu %llu %llu %llu %llu",
	             static_cast<unsigned long long>(frame), kind, static_cast<long long>(now.QuadPart),
	             static_cast<unsigned long long>(cycles), ticks(kernel), ticks(user),
	             static_cast<unsigned long long>(Get(Counter::Draws)),
	             static_cast<unsigned long long>(Get(Counter::Dispatches)),
	             static_cast<unsigned long long>(Get(Counter::GpuThreadWaits)),
	             static_cast<unsigned long long>(Get(Counter::GpuThreadWaitNs)),
	             static_cast<unsigned long long>(Get(Counter::GpuFaults)),
	             static_cast<unsigned long long>(Get(Counter::SrtWalkerFaults)),
	             static_cast<unsigned long long>(Get(Counter::WrittenBindings)),
	             static_cast<unsigned long long>(Get(Counter::RecordStreamPackets)),
	             static_cast<unsigned long long>(Get(Counter::RecordStreamBytes)),
	             static_cast<unsigned long long>(Get(Counter::DrawChainTaken)),
	             static_cast<unsigned long long>(Get(Counter::ReadFastHits)),
	             static_cast<unsigned long long>(Get(Counter::BufferUploadBytes)),
	             static_cast<unsigned long long>(Get(Counter::DirtyReadsChanged)),
	             static_cast<unsigned long long>(Get(Counter::DirtyReadsUnchanged)),
	             static_cast<unsigned long long>(Get(Counter::QueueSubmits)),
	             static_cast<unsigned long long>(Get(Counter::SrtMemoCalls)),
	             static_cast<unsigned long long>(Get(Counter::SrtMemoHits)));
	std::fprintf(file, " %lu %llu %llu %llu", static_cast<unsigned long>(lp),
	             static_cast<unsigned long long>(tsc), static_cast<unsigned long long>(aperf),
	             static_cast<unsigned long long>(mperf));
	for (DWORD i = 0; i < processors; i++) {
		std::fprintf(file, " %llu",
		             static_cast<unsigned long long>(i < idle_bytes / sizeof(idle[0]) ? idle[i] : 0));
	}
	const DWORD measured = performance_bytes / sizeof(ProcessorPerformance);
	for (DWORD i = 0; i < processors; i++) {
		std::fprintf(file, " %lu",
		             static_cast<unsigned long>(i < measured ? performance[i].interrupt_count : 0));
	}
	for (DWORD i = 0; i < processors; i++) {
		std::fprintf(file, " %lld",
		             static_cast<long long>(i < measured ? performance[i].interrupt.QuadPart +
		                                                        performance[i].dpc.QuadPart
		                                                  : 0));
	}
	std::fprintf(file, " %d", Common::CorePlacement::TraceState());
	std::fprintf(file, "\n");
	if ((frame & 63u) == 63u) {
		std::fflush(file);
	}
}

void StartForCurrentThread() {
	static std::once_flag once;
	std::call_once(once, [] {
		const char* path = std::getenv("KYTY_SAMPLE_OUT");
		if (path == nullptr || *path == '\0') {
			return;
		}
		// KYTY_SAMPLE_THREAD=<name fragment> samples that thread instead, e.g. a guest thread.
		const char* target = std::getenv("KYTY_SAMPLE_THREAD");
		if (target != nullptr && *target == '\0') {
			target = nullptr;
		}
		HANDLE thread = nullptr;
		if (target == nullptr) {
			thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
			                    FALSE, GetCurrentThreadId());
			if (thread == nullptr) {
				return;
			}
		}
		uint64_t interval_us = 1000;
		if (const char* value = std::getenv("KYTY_SAMPLE_INTERVAL_US"); value != nullptr) {
			interval_us = std::max<uint64_t>(std::strtoull(value, nullptr, 10), 100);
		}
		std::thread(Run, thread, std::string(path), std::getenv("KYTY_SAMPLE_CONTROL"), target,
		            interval_us)
		    .detach();
	});
}

#else

void StartForCurrentThread() {}
void NoteFlip() {}
void NoteCpFrame(int /*kind*/) {}

#endif

} // namespace Common::ThreadSampler
