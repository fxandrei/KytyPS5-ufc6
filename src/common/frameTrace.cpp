#define _CRT_SECURE_NO_WARNINGS // NOLINT: fopen and getenv are fine for this local profiling aid.

#include "common/frameTrace.h"

#include "common/config.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace Common::FrameTrace {

std::atomic<bool> g_open {false};

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

// 2M records (64 MiB, committed when the first window opens): about a minute of the 4K fight.
constexpr uint64_t CAPACITY = uint64_t {1} << 21;

Record*               g_records = nullptr;
std::atomic<uint64_t> g_next {0};
thread_local uint32_t t_tid = 0;

bool ControlSaysOpen(const std::string& control) {
	std::FILE* file = std::fopen(control.c_str(), "r");
	if (file == nullptr) {
		return false;
	}
	const int first = std::fgetc(file);
	std::fclose(file);
	return first == '1';
}

void WriteThreadNames(const std::string& path) {
	std::FILE* file = std::fopen(path.c_str(), "w");
	if (file == nullptr) {
		return;
	}
	const DWORD pid      = GetCurrentProcessId();
	HANDLE      snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snapshot != INVALID_HANDLE_VALUE) {
		THREADENTRY32 entry {};
		entry.dwSize = sizeof(entry);
		for (BOOL ok = Thread32First(snapshot, &entry); ok; ok = Thread32Next(snapshot, &entry)) {
			if (entry.th32OwnerProcessID != pid) {
				continue;
			}
			std::string name;
			if (HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
			    thread != nullptr) {
				PWSTR description = nullptr;
				if (SUCCEEDED(GetThreadDescription(thread, &description)) && description != nullptr) {
					const int bytes = WideCharToMultiByte(CP_UTF8, 0, description, -1, nullptr, 0,
					                                      nullptr, nullptr);
					if (bytes > 1) {
						name.resize(static_cast<size_t>(bytes - 1));
						WideCharToMultiByte(CP_UTF8, 0, description, -1, name.data(), bytes,
						                    nullptr, nullptr);
					}
					LocalFree(description);
				}
				CloseHandle(thread);
			}
			std::fprintf(file, "%lu\t%s\n", static_cast<unsigned long>(entry.th32ThreadID),
			             name.c_str());
		}
		CloseHandle(snapshot);
	}
	std::fclose(file);
}

// File: "KYTYFTR1", u64 version, i64 QPC frequency, u64 records, u64 dropped, i64 unix ms at the
// window's open, i64 QPC at the open, then the records.
void WriteWindow(const std::string& path, uint64_t reserved, int64_t open_unix_ms, int64_t open_qpc) {
	const uint64_t count   = reserved < CAPACITY ? reserved : CAPACITY;
	const uint64_t dropped = reserved - count;
	LARGE_INTEGER  frequency {};
	QueryPerformanceFrequency(&frequency);
	const auto temp = path + ".tmp";
	if (std::FILE* file = std::fopen(temp.c_str(), "wb"); file != nullptr) {
		const char     magic[8] = {'K', 'Y', 'T', 'Y', 'F', 'T', 'R', '1'};
		const uint64_t version  = 1;
		const int64_t  qpf      = frequency.QuadPart;
		std::fwrite(magic, 1, sizeof(magic), file);
		std::fwrite(&version, sizeof(version), 1, file);
		std::fwrite(&qpf, sizeof(qpf), 1, file);
		std::fwrite(&count, sizeof(count), 1, file);
		std::fwrite(&dropped, sizeof(dropped), 1, file);
		std::fwrite(&open_unix_ms, sizeof(open_unix_ms), 1, file);
		std::fwrite(&open_qpc, sizeof(open_qpc), 1, file);
		std::fwrite(g_records, sizeof(Record), count, file);
		std::fclose(file);
		std::remove(path.c_str());
		std::rename(temp.c_str(), path.c_str());
	}
	WriteThreadNames(path + ".threads.txt");
	std::printf("frame-trace: wrote %llu events (%llu dropped) to %s\n",
	            static_cast<unsigned long long>(count), static_cast<unsigned long long>(dropped),
	            path.c_str());
	std::fflush(stdout);
}

void ControlThread(std::string path, std::string control) {
	SetThreadDescription(GetCurrentThread(), L"KytyFrameTrace");
	bool    open         = false;
	int     window       = 0;
	int64_t open_unix_ms = 0;
	int64_t open_qpc     = 0;
	for (;;) {
		Sleep(100);
		const bool want = ControlSaysOpen(control);
		if (want && !open) {
			if (g_records == nullptr) {
				g_records = static_cast<Record*>(VirtualAlloc(
				    nullptr, CAPACITY * sizeof(Record), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
				if (g_records == nullptr) {
					std::printf("frame-trace: cannot allocate the event buffer\n");
					return;
				}
			} else {
				std::memset(g_records, 0, CAPACITY * sizeof(Record));
			}
			g_next.store(0, std::memory_order_relaxed);
			open_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			                   std::chrono::system_clock::now().time_since_epoch())
			                   .count();
			LARGE_INTEGER now {};
			QueryPerformanceCounter(&now);
			open_qpc = now.QuadPart;
			open     = true;
			g_open.store(true, std::memory_order_release);
			std::printf("frame-trace: window %d open\n", window);
			std::fflush(stdout);
		} else if (!want && open) {
			g_open.store(false, std::memory_order_release);
			Sleep(50); // Lets a hook that saw the window open finish its record.
			const auto name = window == 0 ? path : path + "." + std::to_string(window);
			WriteWindow(name, g_next.load(std::memory_order_acquire), open_unix_ms, open_qpc);
			open = false;
			window++;
		}
	}
}

} // namespace

void Emit(Event event, uint64_t a, uint64_t b) noexcept {
	const uint64_t index = g_next.fetch_add(1, std::memory_order_relaxed);
	if (index >= CAPACITY || g_records == nullptr) {
		return;
	}
	LARGE_INTEGER now {};
	QueryPerformanceCounter(&now);
	if (t_tid == 0) {
		t_tid = GetCurrentThreadId();
	}
	auto& record = g_records[index];
	record.t     = now.QuadPart;
	record.tid   = t_tid;
	record.pad   = 0;
	record.a     = a;
	record.b     = b;
	record.type  = static_cast<uint16_t>(event);
}

void Initialize() {
	static std::once_flag once;
	std::call_once(once, [] {
		const char* path = std::getenv("KYTY_FRAME_TRACE");
		if (path == nullptr || *path == '\0') {
			return;
		}
		const char* control = std::getenv("KYTY_SAMPLE_CONTROL");
		if (control == nullptr || *control == '\0') {
			std::printf("frame-trace: KYTY_FRAME_TRACE needs KYTY_SAMPLE_CONTROL (window file)\n");
			return;
		}
		std::printf("frame-trace: %s, window file %s\n", path, control);
		std::thread(ControlThread, std::string(path), std::string(control)).detach();
	});
}

#else

void Emit(Event /*event*/, uint64_t /*a*/, uint64_t /*b*/) noexcept {}
void Initialize() {}

#endif

} // namespace Common::FrameTrace
