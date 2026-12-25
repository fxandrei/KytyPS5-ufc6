#define _CRT_SECURE_NO_WARNINGS // NOLINT: fopen and getenv are fine for this local profiling aid.

#include "common/frameTrace.h"

#include "common/abSwitch.h"
#include "common/assert.h"
#include "common/config.h"

#include <chrono>
#include <climits>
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

std::atomic<uint32_t> g_open {0};
int64_t               g_slow_ticks       = INT64_MAX;
uint64_t              g_slow_tsc_ticks   = UINT64_MAX;
StepClock             g_step_clock       = StepClock::Qpc;
uint64_t              g_upload_min_bytes = 64 * 1024;

bool StepUsesTscAb() noexcept {
	return AbSwitch::Enabled(TscAbCarrierBit);
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

// 2M records (64 MiB, committed when the first window opens): about a minute of the 4K fight.
constexpr uint64_t CAPACITY = uint64_t {1} << 21;

Record*               g_records = nullptr;
std::atomic<uint64_t> g_next {0};
thread_local uint32_t t_tid = 0;

// The value g_open takes while a window is open: DetailBase | KYTY_FRAME_TRACE_DETAIL.
uint32_t g_open_value = DetailBase | DetailAll;

// Window state, shared by the control thread and WriteOpenWindowForExit. The control thread holds
// the mutex while it opens or writes a window.
struct WindowState {
	std::string path;
	bool        initialized  = false;
	bool        open         = false;
	bool        stopped      = false; // an exit wrote the window; no window opens again
	int         window       = 0;
	int64_t     open_unix_ms = 0;
	int64_t     open_qpc     = 0;
};
std::timed_mutex g_window_mutex;
WindowState      g_window;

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
void WriteWindow(const std::string& path, uint64_t reserved, int64_t open_unix_ms, int64_t open_qpc,
                 const char* note) {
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
	std::printf("frame-trace: wrote %llu events (%llu dropped) to %s%s\n",
	            static_cast<unsigned long long>(count), static_cast<unsigned long long>(dropped),
	            path.c_str(), note);
	std::fflush(stdout);
}

std::string WindowPath(const WindowState& state) {
	return state.window == 0 ? state.path : state.path + "." + std::to_string(state.window);
}

void ControlThread(std::string control) {
	SetThreadDescription(GetCurrentThread(), L"KytyFrameTrace");
	for (;;) {
		Sleep(100);
		const bool                         want = ControlSaysOpen(control);
		std::unique_lock<std::timed_mutex> lock(g_window_mutex);
		auto&                              state = g_window;
		if (state.stopped) {
			return;
		}
		if (want && !state.open) {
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
			state.open_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			                         std::chrono::system_clock::now().time_since_epoch())
			                         .count();
			LARGE_INTEGER now {};
			QueryPerformanceCounter(&now);
			state.open_qpc = now.QuadPart;
			state.open     = true;
			if (g_step_clock != StepClock::Qpc) {
				// A longer calibration base than at start-up, before the first packet is timed.
				Tsc::Calibrate();
				g_slow_tsc_ticks = Tsc::TicksForQpc(g_slow_ticks);
			}
			g_open.store(g_open_value, std::memory_order_release);
			std::printf("frame-trace: window %d open\n", state.window);
			std::fflush(stdout);
		} else if (!want && state.open) {
			g_open.store(0, std::memory_order_release);
			Sleep(50); // Lets a hook that saw the window open finish its record.
			WriteWindow(WindowPath(state), g_next.load(std::memory_order_acquire),
			            state.open_unix_ms, state.open_qpc, "");
			state.open = false;
			state.window++;
		}
	}
}

uint64_t ReadUnsigned(const char* name, uint64_t fallback) {
	const char* value = std::getenv(name);
	if (value == nullptr || *value == '\0') {
		return fallback;
	}
	char*      end    = nullptr;
	const auto parsed = std::strtoull(value, &end, 0);
	return end != value ? parsed : fallback;
}

} // namespace

int64_t Now() noexcept {
	LARGE_INTEGER now {};
	QueryPerformanceCounter(&now);
	return now.QuadPart;
}

void EmitAt(Event event, int64_t t, uint64_t a, uint64_t b) noexcept {
	const uint64_t index = g_next.fetch_add(1, std::memory_order_relaxed);
	if (index >= CAPACITY || g_records == nullptr) {
		return;
	}
	if (t_tid == 0) {
		t_tid = GetCurrentThreadId();
	}
	auto& record = g_records[index];
	record.t     = t;
	record.tid   = t_tid;
	record.pad   = 0;
	record.a     = a;
	record.b     = b;
	record.type  = static_cast<uint16_t>(event);
}

void Emit(Event event, uint64_t a, uint64_t b) noexcept {
	EmitAt(event, Now(), a, b);
}

void EndSlowStep(uint32_t op, uint64_t submit_id, int64_t start) noexcept {
	const int64_t end = Now();
	// A window that closed during a long step is already being written: no record then.
	if (end - start >= g_slow_ticks && Open(DetailPackets)) [[unlikely]] {
		EmitAt(Event::CpPacketSlow, end, SlowPacketA(op, submit_id),
		       static_cast<uint64_t>(end - start));
	}
}

void EndSlowStepTsc(uint32_t op, uint64_t submit_id, uint64_t ticks) noexcept {
	// A window that closed during a long step is already being written: no record then.
	if (Open(DetailPackets)) [[likely]] {
		const auto duration =
		    static_cast<uint64_t>(static_cast<double>(ticks) * Tsc::QpcPerTick() + 0.5);
		EmitAt(Event::CpPacketSlow, Now(), SlowPacketA(op, submit_id), duration);
	}
}

StepStart BeginVerifyStep() noexcept {
	StepStart start;
	start.clock   = StepClock::Verify;
	start.bracket = Tsc::TakeBracket();
	start.value   = start.bracket.qpc;
	return start;
}

void EndVerifyStep(uint32_t op, uint64_t submit_id, const StepStart& start) noexcept {
	const Tsc::Bracket end = Tsc::TakeBracket();
	// The records are those of the QPC clock, as with KYTY_FRAME_TRACE_TSC unset.
	if (end.qpc - start.value >= g_slow_ticks && Open(DetailPackets)) [[unlikely]] {
		EmitAt(Event::CpPacketSlow, end.qpc, SlowPacketA(op, submit_id),
		       static_cast<uint64_t>(end.qpc - start.value));
	}
	// The QPC interval must lie inside the TSC bracket: 2 QPC ticks for the granularity of the
	// two readings, 100 ppm for the calibration.
	double error = 0.0;
	if (!Tsc::BracketHolds(start.bracket, end, Tsc::QpcPerTick(), 2.0, 100.0, &error))
	    [[unlikely]] {
		EXIT("frame-trace tsc verify: step 0x%x of submit %llu: QueryPerformanceCounter says "
		     "%lld ticks, the TSC between %llu and %llu ticks (%.3f QPC ticks per TSC tick), "
		     "%.1f QPC ticks outside\n",
		     op, static_cast<unsigned long long>(submit_id),
		     static_cast<long long>(end.qpc - start.value),
		     static_cast<unsigned long long>(end.before - start.bracket.after),
		     static_cast<unsigned long long>(end.after - start.bracket.before),
		     Tsc::QpcPerTick(), error);
	}
	static thread_local uint64_t t_checked = 0;
	if ((++t_checked & ((uint64_t {1} << 22u) - 1u)) == 0) {
		std::printf("frame-trace tsc verify: %llu steps, 0 differences\n",
		            static_cast<unsigned long long>(t_checked));
		std::fflush(stdout);
	}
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
		const auto detail =
		    static_cast<uint32_t>(ReadUnsigned("KYTY_FRAME_TRACE_DETAIL", DetailAll));
		g_open_value = DetailBase | (detail & DetailAll);
		LARGE_INTEGER frequency {};
		QueryPerformanceFrequency(&frequency);
		const auto slow_us = ReadUnsigned("KYTY_FRAME_TRACE_SLOW_US", 1000);
		g_slow_ticks =
		    static_cast<int64_t>(slow_us * static_cast<uint64_t>(frequency.QuadPart) / 1000000u);
		g_upload_min_bytes = ReadUnsigned("KYTY_FRAME_TRACE_UPLOAD_MIN_KIB", 64) * 1024u;
		const char* clock_name = "qpc";
		if (const char* tsc = std::getenv("KYTY_FRAME_TRACE_TSC");
		    tsc != nullptr && *tsc != '\0' && std::strcmp(tsc, "0") != 0) {
			StepClock clock = StepClock::Qpc;
			if (std::strcmp(tsc, "1") == 0) {
				clock      = StepClock::Tsc;
				clock_name = "tsc";
			} else if (std::strcmp(tsc, "verify") == 0) {
				clock      = StepClock::Verify;
				clock_name = "tsc verify";
			} else if (std::strcmp(tsc, "ab") == 0) {
				clock      = StepClock::Ab;
				clock_name = "tsc while AbSwitch bit 53 is set";
			} else {
				std::printf("frame-trace: KYTY_FRAME_TRACE_TSC=%s is not 0, 1, verify or ab\n", tsc);
			}
			if (clock != StepClock::Qpc) {
				Tsc::Calibrate();
				g_slow_tsc_ticks = Tsc::TicksForQpc(g_slow_ticks);
				g_step_clock     = clock;
			}
		}
		{
			std::lock_guard<std::timed_mutex> lock(g_window_mutex);
			g_window.path        = path;
			g_window.initialized = true;
		}
		std::printf("frame-trace: %s, window file %s, detail 0x%x, slow packet %llu us, "
		            "upload >= %llu KiB, packet clock %s\n",
		            path, control, g_open_value & DetailAll,
		            static_cast<unsigned long long>(slow_us),
		            static_cast<unsigned long long>(g_upload_min_bytes / 1024u), clock_name);
		std::thread(ControlThread, std::string(control)).detach();
	});
}

void WriteOpenWindowForExit(FlushReason reason) noexcept {
	// A fatal inside this function (or EXIT -> EmergencyShutdownActive on the same thread) must
	// not lock the mutex again. Another thread's fatal waits for this write under the mutex and
	// then finds the window written, so its quick_exit cannot cut the file short.
	static thread_local bool t_writing = false;
	if (t_writing) {
		return;
	}
	t_writing = true;
	// The control thread may be writing a window that just closed: that write finishes first.
	std::unique_lock<std::timed_mutex> lock(g_window_mutex, std::defer_lock);
	if (!lock.try_lock_for(std::chrono::seconds(5))) {
		return;
	}
	auto& state   = g_window;
	state.stopped = true;
	if (!state.initialized || !state.open) {
		return;
	}
	Emit(Event::TraceFlush, reason, 0);
	g_open.store(0, std::memory_order_release);
	Sleep(20); // Lets a hook that saw the window open finish its record.
	WriteWindow(WindowPath(state), g_next.load(std::memory_order_acquire), state.open_unix_ms,
	            state.open_qpc, " (exit)");
	state.open = false;
	state.window++;
}

#else

int64_t Now() noexcept {
	return 0;
}
void EmitAt(Event /*event*/, int64_t /*t*/, uint64_t /*a*/, uint64_t /*b*/) noexcept {}
void Emit(Event /*event*/, uint64_t /*a*/, uint64_t /*b*/) noexcept {}
void EndSlowStep(uint32_t /*op*/, uint64_t /*submit_id*/, int64_t /*start*/) noexcept {}
void EndSlowStepTsc(uint32_t /*op*/, uint64_t /*submit_id*/, uint64_t /*ticks*/) noexcept {}
StepStart BeginVerifyStep() noexcept {
	return {};
}
void EndVerifyStep(uint32_t /*op*/, uint64_t /*submit_id*/, const StepStart& /*start*/) noexcept {}
void Initialize() {}
void WriteOpenWindowForExit(FlushReason /*reason*/) noexcept {}

#endif

} // namespace Common::FrameTrace
