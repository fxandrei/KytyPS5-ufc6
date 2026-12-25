#include "FileTimeTestUtil.h"
#include "common/abSwitch.h"
#include "common/abTrial.h"
#include "common/assert.h"
#include "common/config.h"
#include "common/coverageTrace.h"
#include "common/debugCounters.h"
#include "common/dispatchDims.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/flipStats.h"
#include "common/frameTrace.h"
#include "common/hostException.h"
#include "common/logging/log.h"
#include "common/metaClearDiag.h"
#include "common/platform/sysDbg.h"
#include "common/shadowRate.h"
#include "common/stringUtils.h"
#include "common/threadSampler.h"
#include "common/threads.h"
#include "common/tsc.h"
#include "common/vblankGrid.h"
#include "common/virtualMemory.h"
#include "graphics/guest_gpu/command_processor/chainClass.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

namespace VirtualMemory = Common::VirtualMemory;

constexpr uint64_t PAGE = 0x10000;
constexpr uint64_t BASE = 0x0000'0600'0000'0000ull;

TEST(VirtualMemory, AllocFixedRefusesMappedPagesAndFreeReleasesOnlyItsRange) {
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::ReadWrite));
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE + PAGE, PAGE, VirtualMemory::Mode::ReadWrite));

	EXPECT_FALSE(VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::ReadWrite));
	EXPECT_FALSE(VirtualMemory::AllocFixed(BASE - PAGE, 2 * PAGE, VirtualMemory::Mode::ReadWrite));

	ASSERT_TRUE(VirtualMemory::Free(BASE, PAGE));
	EXPECT_FALSE(VirtualMemory::AllocFixed(BASE + PAGE, PAGE, VirtualMemory::Mode::ReadWrite));
	ASSERT_TRUE(VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::ReadWrite));

	EXPECT_TRUE(VirtualMemory::Free(BASE, PAGE));
	EXPECT_TRUE(VirtualMemory::Free(BASE + PAGE, PAGE));
}

volatile uint64_t g_fault_rsp = 0;

// Resolves the write fault on BASE by making the page writable.
bool MakeBaseWritable(const Common::HostException::ExceptionInfo& info) {
	g_fault_rsp = info.rsp;
	return info.type == Common::HostException::ExceptionType::AccessViolation &&
	       info.access_violation_type == Common::HostException::AccessViolationType::Write &&
	       info.access_violation_vaddr == BASE &&
	       VirtualMemory::Protect(BASE, PAGE, VirtualMemory::Mode::ReadWrite);
}

bool RefuseFault(const Common::HostException::ExceptionInfo& /*info*/) {
	return false;
}

TEST(HostException, TheFirstHandlerStaysInstalledAndResolvesFaults) {
	EXPECT_EXIT(
	    {
		    namespace HostException = Common::HostException;
		    const bool installs     = HostException::InstallHandler(MakeBaseWritable) &&
			                          HostException::InstallHandler(MakeBaseWritable) &&
			                          !HostException::InstallHandler(RefuseFault);
		    const bool mapped = VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::Read);
		    auto*      value  = reinterpret_cast<volatile uint32_t*>(BASE);
		    *value            = 7;
		    // The faulting frame's stack pointer lies just below this local.
		    const auto local  = reinterpret_cast<uint64_t>(&value);
		    const bool rsp_ok = g_fault_rsp <= local && local - g_fault_rsp < 0x10000;
		    std::_Exit(installs && mapped && *value == 7 && rsp_ok ? 0 : 1);
	    },
	    testing::ExitedWithCode(0), "");
}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
volatile sig_atomic_t g_dispatched = 0;

// Refuses the fault if the guest signal it raises was delivered before the handler returned.
bool RaiseDispatchDuringFault(const Common::HostException::ExceptionInfo& info) {
	std::raise(Common::HostException::GuestSignalDispatchSignal());
	return g_dispatched == 0 && info.access_violation_vaddr == BASE &&
	       VirtualMemory::Protect(BASE, PAGE, VirtualMemory::Mode::ReadWrite);
}

TEST(HostException, GuestSignalWaitsUntilTheFaultHandlerReturns) {
	EXPECT_EXIT(
	    {
		    std::signal(Common::HostException::GuestSignalDispatchSignal(),
			            [](int) { g_dispatched = 1; });
		    const bool installs = Common::HostException::InstallHandler(RaiseDispatchDuringFault);
		    const bool mapped   = VirtualMemory::AllocFixed(BASE, PAGE, VirtualMemory::Mode::Read);
		    *reinterpret_cast<volatile uint32_t*>(BASE) = 1;
		    std::_Exit(installs && mapped && g_dispatched == 1 ? 0 : 1);
	    },
	    testing::ExitedWithCode(0), "");
}
#endif

TEST(SysDbg, StackUsageReportsTheCallingThreadStackBase) {
	std::thread([] {
		const auto s = SysStackUsage();
		EXPECT_NE(s.reserved_addr, 0u);
		EXPECT_LT(s.reserved_addr, reinterpret_cast<uintptr_t>(&s));
	}).join();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
constexpr int FATAL_EXIT_STATUS = 321;
#else
// POSIX keeps the low 8 bits of the exit status.
constexpr int FATAL_EXIT_STATUS = 321 & 0xff;
#endif

TEST(Assert, ExitMacrosEvaluateOnceAndExitWithTheFatalStatus) {
	int evaluations = 0;
	EXIT_IF(++evaluations == 0);
	EXIT_NOT_IMPLEMENTED(++evaluations == 0);
	EXPECT_EQ(evaluations, 2);

	EXPECT_EXIT(EXIT_IF(evaluations == 2), testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	EXPECT_EXIT(EXIT_NOT_IMPLEMENTED(true), testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	EXPECT_EXIT(EXIT("%d\n", evaluations), testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
}

TEST(File, MissingFileStaysInvalidAndCreatedFileRoundTrips) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_common_file_test.bin";
	std::filesystem::remove(path);

	Common::File missing;
	EXPECT_FALSE(missing.Open(path, Common::File::Mode::Read));
	EXPECT_TRUE(missing.IsInvalid());

	const uint32_t value = 0x12345678u;
	{
		Common::File out;
		ASSERT_TRUE(out.Create(path));
		out.Write(&value, sizeof(value));
		EXPECT_EQ(out.Size(), sizeof(value));
	}

	Common::File in;
	ASSERT_TRUE(in.Open(path, Common::File::Mode::Read));
	uint32_t read_value = 0;
	in.Read(&read_value, sizeof(read_value));
	EXPECT_EQ(read_value, value);
	EXPECT_TRUE(in.Seek(2));
	EXPECT_EQ(in.Tell(), 2u);
	in.Close();
	std::filesystem::remove(path);
}

TEST(File, NativeExistenceQueriesFollowTheEntryType) {
	const auto dir  = std::filesystem::temp_directory_path();
	const auto file = dir / "kyty_common_exists_test.bin";
	{
		Common::File out;
		ASSERT_TRUE(out.Create(file));
		const uint8_t byte = 1;
		out.Write(&byte, sizeof(byte));
	}

	EXPECT_TRUE(Common::File::IsDirectoryExisting(dir));
	EXPECT_TRUE(Common::File::IsDirectoryExisting(dir / ""));
	EXPECT_FALSE(Common::File::IsFileExisting(dir));
	EXPECT_EQ(Common::File::Size(dir), 0u);

	EXPECT_TRUE(Common::File::IsFileExisting(file));
	EXPECT_FALSE(Common::File::IsFileExisting(file / ""));
	EXPECT_FALSE(Common::File::IsDirectoryExisting(file));
	EXPECT_EQ(Common::File::Size(file), 1u);

	std::filesystem::remove(file);
	EXPECT_FALSE(Common::File::IsFileExisting(file));
}

TEST(File, GetTimesReportsExactNanoseconds) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_common_time_test.bin";
	ASSERT_TRUE(Common::File().Create(path));
	// A multiple of 100 ns, the Windows file time unit.
	constexpr int64_t WRITE_NS = 1700000000123456700;
	SetUnixWriteTime(path, WRITE_NS);

	const auto times = Common::File::GetTimes(path);
	ASSERT_TRUE(times.has_value());
	EXPECT_EQ(times->write_ns, WRITE_NS);
	EXPECT_GT(times->access_ns, WRITE_NS);

	Common::File in(path, Common::File::Mode::Read);
	const auto   open_times = in.GetTimes();
	ASSERT_TRUE(open_times.has_value());
	EXPECT_EQ(open_times->write_ns, WRITE_NS);
	in.Close();
	std::filesystem::remove(path);
}

std::string ReadAll(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(file), {}};
}

TEST(Log, FileGetsPlainTextAndTheConsoleGetsEachLineOnce) {
	EXPECT_EXIT(
	    {
		    const auto dir =
		        std::filesystem::temp_directory_path() /
		        ("kyty_log_test_" +
				 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
		    std::filesystem::create_directories(dir);
		    const auto console_file = dir / "console.txt";
		    std::freopen(console_file.string().c_str(), "wb", stdout);
		    Log::Write({}, "p");
		    const auto log_file = dir / "log.txt";
		    std::ofstream(log_file) << "previous run";
		    Config::Initialize();
		    Config::ConfigOptions options;
		    options.printf_direction   = Config::LogDirection::File;
		    options.printf_output_file = log_file;
		    Config::Load(options);
		    Log::Initialize();
		    Log::Write(Log::Color::Red, "a");
		    Log::WriteToConsoleAndLog("b");
		    Log::Flush();
		    const bool file_ok = ReadAll(log_file) == "ab";

		    options.printf_direction = Config::LogDirection::Console;
		    Config::Load(options);
		    Log::Initialize();
		    Log::Write(Log::Color::Red, "c");
		    Log::WriteToConsoleAndLog("d");
		    const bool console_ok = ReadAll(console_file) == "pb\x1b[31mc\x1b[0md";

		    options.printf_direction = Config::LogDirection::Silent;
		    Config::Load(options);
		    Log::Initialize();
		    const bool      silent_ok = Log::IsSilent();
		    std::error_code ec;
		    std::filesystem::remove_all(dir, ec);
		    std::_Exit(file_ok && console_ok && silent_ok ? 0 : 1);
	    },
	    testing::ExitedWithCode(0), "");
}

TEST(StringUtils, PathRoundTripsUtf8) {
	constexpr std::string_view Utf8 = "dir/\xc3\xa9-\xe6\x97\xa5.bin";
	EXPECT_EQ(Common::PathToString(Common::PathFromUtf8(Utf8)), Utf8);
	EXPECT_EQ(Common::PathToGenericString(Common::PathFromUtf8(Utf8)), Utf8);
}

TEST(Thread, MutexIsRecursiveAndCondVarTimesOutOrWakes) {
	Common::Mutex   mutex;
	Common::CondVar cond_var;
	mutex.Lock();
	mutex.Lock();
	mutex.Unlock();
	EXPECT_FALSE(cond_var.WaitFor(&mutex, 1000));

	bool        ready = false;
	std::thread signaller([&] {
		Common::LockGuard lock(mutex);
		ready = true;
		cond_var.Signal();
	});
	while (!ready) {
		cond_var.Wait(&mutex);
	}
	mutex.Unlock();
	signaller.join();
}

TEST(Thread, SleepsAtLeastTheRequestedTimeAndIdsAreUniquePerThread) {
	Common::InitializeThreads();
	EXPECT_TRUE(Common::Thread::IsMainThread());

	const auto start = std::chrono::steady_clock::now();
	Common::Thread::SleepMicro(2000);
	EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::microseconds(2000));

	const int id = Common::Thread::GetThreadIdUnique();
	EXPECT_EQ(Common::Thread::GetThreadIdUnique(), id);
	int  other_id   = id;
	bool other_main = true;
	std::thread([&] {
		other_id   = Common::Thread::GetThreadIdUnique();
		other_main = Common::Thread::IsMainThread();
	}).join();
	EXPECT_NE(other_id, id);
	EXPECT_FALSE(other_main);
}

#ifdef __linux__
unsigned ReadCpuValue(int cpu, const char* file) {
	unsigned value = 0;
	std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + file) >> value;
	return value;
}

TEST(Thread, ReservesTheFastestCoreAndRestoresTheProcessAffinity) {
	Common::InitializeThreads();
	int       processor = -1;
	cpu_set_t reserved {};
	std::thread([&] {
		processor = Common::Thread::ReserveCoreForCurrentThread();
		ASSERT_EQ(sched_getaffinity(0, sizeof(reserved), &reserved), 0);
	}).join();
	cpu_set_t others {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(others), &others), 0);
	const auto rank = [](int cpu) {
		return std::tuple(ReadCpuValue(cpu, "acpi_cppc/highest_perf"),
		                  ReadCpuValue(cpu, "cpufreq/cpuinfo_max_freq"),
		                  ReadCpuValue(cpu, "topology/thread_siblings_list"));
	};
	if (processor < 0) {
		// No core is reserved only where fewer than eight cores report a performance or frequency.
		cpu_set_t cores {};
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (CPU_ISSET(cpu, &others)) {
				const auto [performance, frequency, first] = rank(cpu);
				if (performance != 0 || frequency != 0) {
					CPU_SET(first, &cores);
				}
			}
		}
		EXPECT_LT(CPU_COUNT(&cores), 8);
		return;
	}
	EXPECT_TRUE(CPU_ISSET(processor, &reserved));
	for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
		if (CPU_ISSET(cpu, &reserved)) {
			EXPECT_EQ(std::get<2>(rank(cpu)), std::get<2>(rank(processor))) << cpu;
		}
		if (CPU_ISSET(cpu, &others)) {
			EXPECT_LT(rank(cpu), rank(processor)) << cpu;
		}
	}

	cpu_set_t restored {};
	std::thread([&] {
		Common::Thread::RestoreProcessAffinity();
		ASSERT_EQ(sched_getaffinity(0, sizeof(restored), &restored), 0);
	}).join();
	CPU_OR(&reserved, &reserved, &others);
	EXPECT_TRUE(CPU_EQUAL(&restored, &reserved));
}
#endif

// KYTY_FRAME_TRACE detail events (2026-12-23): the numbers and field layouts the offline parsers
// (kyty-dev/handoff/2026-12-23/impl-instrumentation/frame_trace_v2.py, inspect-flip-gaps-v2.mjs)
// decode. Events are only ever appended.
namespace FrameTrace = Common::FrameTrace;

TEST(FrameTrace, EventNumbersAreAppendOnly) {
	using FrameTrace::Event;
	EXPECT_EQ(static_cast<int>(Event::CpFlush), 26);
	EXPECT_EQ(static_cast<int>(Event::BufferReadbackBegin), 27);
	EXPECT_EQ(static_cast<int>(Event::BufferReadbackEnd), 29);
	EXPECT_EQ(static_cast<int>(Event::CpPacketSlow), 30);
	EXPECT_EQ(static_cast<int>(Event::BufferWorkBegin), 31);
	EXPECT_EQ(static_cast<int>(Event::BufferWorkEnd), 32);
	EXPECT_EQ(static_cast<int>(Event::TextureDownloadBegin), 33);
	EXPECT_EQ(static_cast<int>(Event::TextureDownloadEnd), 34);
	EXPECT_EQ(static_cast<int>(Event::VkMemoryBegin), 35);
	EXPECT_EQ(static_cast<int>(Event::VkMemoryEnd), 36);
	EXPECT_EQ(static_cast<int>(Event::ReadbackSource), 37);
	EXPECT_EQ(static_cast<int>(Event::TraceFlush), 38);
}

TEST(FrameTrace, DetailFieldsDecodeAsTheParsersExpect) {
	// CpPacketSlow a: op bits 0-11, submit id from bit 16.
	constexpr uint64_t slow = FrameTrace::SlowPacketA(0x2d, 0x123456);
	EXPECT_EQ(slow & 0xfff, 0x2du);
	EXPECT_EQ(slow >> 16, 0x123456u);
	EXPECT_EQ(FrameTrace::SlowPacketA(FrameTrace::SlowOpGc, 1) & 0xfff, 0x102u);

	// Kind in bits 56-63, the value below it (the parsers mask 56 bits).
	constexpr uint64_t work = FrameTrace::WithKind(888ull << 20, FrameTrace::BufferWorkCreate);
	EXPECT_EQ(work >> 56, 1u);
	EXPECT_EQ(work & ((1ull << 56) - 1), 888ull << 20);
	EXPECT_EQ(FrameTrace::WithKind(~0ull, FrameTrace::BufferWorkUpload) >> 56, 3u);

	// VkMemory b: op 0-7, dedicated 8, failed 9, memory type 16-23, usage 24-31, VkResult 32-63.
	constexpr uint64_t memory =
	    FrameTrace::MemoryB(FrameTrace::MemoryDeviceAlloc, true, true, 7, 2, -2);
	EXPECT_EQ(memory & 0xff, 5u);
	EXPECT_EQ((memory >> 8) & 1, 1u);
	EXPECT_EQ((memory >> 9) & 1, 1u);
	EXPECT_EQ((memory >> 16) & 0xff, 7u);
	EXPECT_EQ((memory >> 24) & 0xff, 2u);
	EXPECT_EQ(static_cast<int32_t>(memory >> 32), -2);

	// ReadbackSource b: source 0-7, packet 8-20 (opcode 0-11, valid 12), bytes from bit 24.
	constexpr uint64_t source = FrameTrace::SourceB(
	    FrameTrace::SourceReadFault, 0x3c | FrameTrace::PacketValid, 8ull << 20);
	EXPECT_EQ(source & 0xff, 3u);
	EXPECT_EQ((source >> 8) & 0xfff, 0x3cu);
	EXPECT_EQ((source >> 20) & 1, 1u);
	EXPECT_EQ(source >> 24, 8ull << 20);
	EXPECT_EQ(FrameTrace::SourceB(FrameTrace::SourceUnmap, 0, ~0ull) >> 24,
	          FrameTrace::SourceBytesMax);
}

TEST(FrameTrace, ClosedWindowHooksRunTheStepAndRecordNothing) {
	ASSERT_FALSE(FrameTrace::Open());
	EXPECT_EQ(FrameTrace::TimeCpStep(0x2d, 1, [] { return 41 + 1; }), 42);
	int ran = 0;
	FrameTrace::TimeCpStep(FrameTrace::SlowOpGc, 1, [&] { ran++; });
	EXPECT_EQ(ran, 1);
	EXPECT_EQ(FrameTrace::t_packet, 0u);
	{
		const FrameTrace::SourceScope scope(FrameTrace::SourceUnmap);
		EXPECT_EQ(FrameTrace::t_source, FrameTrace::SourceUnknown);
		FrameTrace::NoteSource(0x1000, 1);
	}
	FrameTrace::Note(FrameTrace::DetailBufferWork, FrameTrace::Event::BufferWorkBegin, 1, 2);
	FrameTrace::Note(FrameTrace::Event::GuestSubmit, 1, 2);
}

// KYTY_FRAME_TRACE_TSC and KYTY_FLIP_STATS (2026-12-24, combat-60 package B0).
namespace Tsc       = Common::Tsc;
namespace FlipStats = Common::FlipStats;

TEST(Tsc, CalibratedTicksMatchTheSteadyClock) {
	Tsc::Calibrate();
	ASSERT_GT(Tsc::NsPerTick(), 0.0);
	ASSERT_GT(Tsc::QpcPerTick(), 0.0);
	const auto start_bracket = Tsc::TakeBracket();
	const auto start         = std::chrono::steady_clock::now();
	const auto start_ticks   = Tsc::Ticks();
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	const auto end_ticks   = Tsc::Ticks();
	const auto end         = std::chrono::steady_clock::now();
	const auto end_bracket = Tsc::TakeBracket();
	const auto clock_ns    = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
	const auto tsc_ns = static_cast<double>(Tsc::ToNs(end_ticks - start_ticks));
	// The two pairs are not read at the same instant: 0.1% and 20 us cover that.
	EXPECT_NEAR(tsc_ns, clock_ns, clock_ns * 1e-3 + 20000.0);
	double error = 1.0;
	EXPECT_TRUE(Tsc::BracketHolds(start_bracket, end_bracket, Tsc::QpcPerTick(), 2.0, 100.0, &error));
	EXPECT_EQ(error, 0.0);
	// A second calibration (longer base) keeps the factor within 100 ppm.
	const double first = Tsc::NsPerTick();
	Tsc::Calibrate();
	EXPECT_NEAR(Tsc::NsPerTick(), first, first * 1e-4);
	EXPECT_EQ(Tsc::TicksForQpc(0), 0u);
	EXPECT_NEAR(static_cast<double>(Tsc::TicksForQpc(10000)), 10000.0 / Tsc::QpcPerTick(), 1.0);
}

TEST(Tsc, BracketTestAcceptsPreemptionAndRejectsADifferentRate) {
	// 400 TSC ticks per QPC tick; a step of 1000 QPC ticks.
	constexpr double    factor = 1.0 / 400.0;
	const Tsc::Bracket  start {1000, 50, 1040};
	const Tsc::Bracket  exact {401000, 1050, 401040};
	EXPECT_TRUE(Tsc::BracketHolds(start, exact, factor, 2.0, 100.0, nullptr));
	// The thread was preempted for a long time between two readings: the bracket only widens.
	const Tsc::Bracket preempted {401000, 1050, 9401040};
	EXPECT_TRUE(Tsc::BracketHolds(start, preempted, factor, 2.0, 100.0, nullptr));
	// The TSC ran 1% fast or slow against QPC (or jumped between cores).
	double             error = 0.0;
	const Tsc::Bracket fast {405000, 1050, 405040};
	EXPECT_FALSE(Tsc::BracketHolds(start, fast, factor, 2.0, 100.0, &error));
	EXPECT_LT(error, 0.0); // QPC shorter than the TSC allows
	const Tsc::Bracket slow {397000, 1050, 397040};
	EXPECT_FALSE(Tsc::BracketHolds(start, slow, factor, 2.0, 100.0, &error));
	EXPECT_GT(error, 0.0);
	// A TSC that went backwards has an empty inner interval; the outer one still bounds QPC.
	const Tsc::Bracket backwards {900, 1050, 940};
	EXPECT_FALSE(Tsc::BracketHolds(start, backwards, factor, 2.0, 100.0, &error));
}

TEST(FrameTrace, StepClockFollowsTheSwitchAndItsCarrierBit) {
	ASSERT_FALSE(FrameTrace::Open());
	Tsc::Calibrate();
	const auto saved_clock = FrameTrace::g_step_clock;
	const auto saved_slow  = FrameTrace::g_slow_tsc_ticks;
	const auto saved_mask  = Common::AbSwitch::Mask();
	EXPECT_EQ(saved_clock, FrameTrace::StepClock::Qpc); // KYTY_FRAME_TRACE_TSC unset
	EXPECT_EQ(FrameTrace::BeginStep().clock, FrameTrace::StepClock::Qpc);

	FrameTrace::g_step_clock     = FrameTrace::StepClock::Tsc;
	FrameTrace::g_slow_tsc_ticks = UINT64_MAX;
	const auto steps             = FrameTrace::t_tsc_steps;
	auto       start             = FrameTrace::BeginStep();
	EXPECT_EQ(start.clock, FrameTrace::StepClock::Tsc);
	FrameTrace::EndStep(0x2d, 1, start);
	EXPECT_EQ(FrameTrace::t_tsc_steps, steps + 1);
	// A slow step with the window closed records nothing and does not fail.
	FrameTrace::g_slow_tsc_ticks = 0;
	FrameTrace::EndStep(0x2d, 1, FrameTrace::BeginStep());

	// ab: the TSC only while bit 53 is set.
	FrameTrace::g_step_clock = FrameTrace::StepClock::Ab;
	Common::AbSwitch::g_mask.store(saved_mask & ~Common::AbSwitch::Bit(53));
	EXPECT_EQ(FrameTrace::BeginStep().clock, FrameTrace::StepClock::Qpc);
	Common::AbSwitch::g_mask.store(saved_mask | Common::AbSwitch::Bit(53));
	EXPECT_EQ(FrameTrace::BeginStep().clock, FrameTrace::StepClock::Tsc);
	Common::AbSwitch::g_mask.store(saved_mask);

	// verify: both clocks on every step; real readings agree (a disagreement would EXIT).
	FrameTrace::g_step_clock = FrameTrace::StepClock::Verify;
	for (int i = 0; i < 2000; i++) {
		start = FrameTrace::BeginStep();
		ASSERT_EQ(start.clock, FrameTrace::StepClock::Verify);
		if (i % 500 == 0) {
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
		}
		FrameTrace::EndStep(0x2d, 1, start);
	}
	FrameTrace::g_step_clock     = saved_clock;
	FrameTrace::g_slow_tsc_ticks = saved_slow;
}

TEST(FlipStats, OffByDefaultAndCountersStayPut) {
	EXPECT_EQ(FlipStats::GetMode(), FlipStats::Mode::Off); // KYTY_FLIP_STATS unset
	EXPECT_FALSE(FlipStats::Collecting());
	EXPECT_FALSE(FlipStats::Active());
}

TEST(FlipStats, RowSplitsFaultsAndProtectionByThreadClass) {
	FlipStats::TestBegin();
	ASSERT_TRUE(FlipStats::Collecting());
	const auto us = static_cast<uint64_t>(1000.0 / Tsc::NsPerTick()); // TSC ticks per us
	// The command processor (this thread).
	FlipStats::NoteFault(false, 3 * us);
	FlipStats::NoteProtect(true, 1, us / 2);  // < 1 us
	FlipStats::NoteProtect(true, 7, 5 * us);  // 4-8 us
	FlipStats::NoteProtect(true, 2, 40 * us); // >= 16 us
	FlipStats::NoteProtect(false, 9, us);
	FlipStats::NoteWalkerDirty(2 * us);
	// A guest thread and the record thread.
	std::thread([&] {
		for (int i = 0; i < 3; i++) {
			FlipStats::NoteFault(true, us);
		}
		FlipStats::NoteProtect(true, 4, us);
	}).join();
	std::thread([&] {
		FlipStats::SetThreadClass(FlipStats::ClassRecord);
		FlipStats::NoteFault(false, us);
		FlipStats::NoteProtect(false, 2, us);
		FlipStats::NoteRecordRun(10 * us);
		FlipStats::NoteRecordRun(5 * us);
	}).join();

	auto row = FlipStats::TestRow({.kind = 1, .trace_open = true});
	EXPECT_EQ(row.Get("kind"), 1u);
	EXPECT_EQ(row.Get("partial"), 1u); // the first row does not start at a flip
	EXPECT_EQ(row.Get("trace_open"), 1u);
	EXPECT_EQ(row.Get("cp_fault_r"), 1u);
	EXPECT_EQ(row.Get("cp_fault_w"), 0u);
	EXPECT_NEAR(static_cast<double>(row.Get("cp_fault_r_ns")), 3000.0, 30.0);
	EXPECT_EQ(row.Get("guest_fault_w"), 3u);
	EXPECT_NEAR(static_cast<double>(row.Get("guest_fault_w_ns")), 3000.0, 30.0);
	EXPECT_EQ(row.Get("rec_fault_r"), 1u);
	EXPECT_EQ(row.Get("cp_prot_tight"), 3u);
	EXPECT_EQ(row.Get("cp_prot_tight_pages"), 10u);
	EXPECT_EQ(row.Get("cp_prot_loose"), 1u);
	EXPECT_EQ(row.Get("cp_prot_loose_pages"), 9u);
	EXPECT_EQ(row.Get("cp_tight_lt1us"), 1u);
	EXPECT_EQ(row.Get("cp_tight_4_8us"), 1u);
	EXPECT_EQ(row.Get("cp_tight_ge16us"), 1u);
	EXPECT_EQ(row.Get("guest_prot_tight"), 1u);
	EXPECT_EQ(row.Get("guest_prot_tight_pages"), 4u);
	EXPECT_EQ(row.Get("rec_prot_loose"), 1u);
	EXPECT_EQ(row.Get("rec_prot_loose_pages"), 2u);
	EXPECT_EQ(row.Get("cp_walker_dirty"), 1u);
	EXPECT_EQ(row.Get("rec_runs"), 2u);
	EXPECT_NEAR(static_cast<double>(row.Get("rec_run_ns")), 15000.0, 150.0);
	EXPECT_GT(row.Get("wall_ns"), 0u);
	EXPECT_GT(row.Get("cp_cycles"), 0u);
	// Two clocks over the same interval.
	EXPECT_NEAR(static_cast<double>(row.Get("tsc_wall_ns")), static_cast<double>(row.Get("wall_ns")),
	            static_cast<double>(row.Get("wall_ns")) * 1e-3 + 20000.0);
	std::string why;
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;

	// Nothing happened since: every difference is 0, and the row is no longer partial.
	row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("partial"), 0u);
	for (const char* name: {"cp_fault_r", "guest_fault_w", "cp_prot_tight", "rec_runs",
	                        "cp_tight_lt1us", "cp_walker_dirty", "guest_prot_tight_pages"}) {
		EXPECT_EQ(row.Get(name), 0u) << name;
	}
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;

	// A row that breaks an invariant is rejected with a reason.
	for (size_t i = 0; i < row.names.size(); i++) {
		if (row.names[i] == "cp_tight_lt1us") {
			row.values[i] = 5;
		}
	}
	EXPECT_FALSE(FlipStats::CheckRow(row, &why));
	EXPECT_NE(why.find("histogram"), std::string::npos);
	FlipStats::TestEnd();
	EXPECT_FALSE(FlipStats::Collecting());
}

TEST(FlipStats, BufferSyncSplitAndMergedRuns) {
	constexpr uint64_t page = 4096, region = 4096 * 1024;
	std::vector<std::pair<uint64_t, uint64_t>> ranges = {
	    {region + 5 * page, page},      // pages 5
	    {region + 6 * page, 2 * page},  // 6-7, adjacent: one run with 5
	    {region + 20 * page + 16, 8},   // 20, alone
	    {region + 7 * page, page},      // overlaps 6-7
	    {2 * region - page, 2 * page},  // crosses into the next region: two runs
	    {0x10, 0},                      // empty: ignored
	};
	uint64_t regions = 0, pages = 0;
	EXPECT_EQ(FlipStats::MergedRuns(ranges, page, region, &regions, &pages), 4u);
	EXPECT_EQ(regions, 2u);
	EXPECT_EQ(pages, 3u + 1u + 2u);

	FlipStats::TestBegin();
	FlipStats::BdaBegin(3, 5 * page + 1, page, region);
	FlipStats::NoteProtect(true, 3, 100); // inside the sync
	FlipStats::BdaRange(region + 5 * page, page);
	FlipStats::BdaRange(region + 6 * page, 2 * page);
	FlipStats::BdaRange(region + 20 * page, 64);
	FlipStats::BdaWalked(3, 3 * page + 64);
	FlipStats::NoteProtect(true, 1, 100); // after the walk: the CP's, not the sync's
	FlipStats::BdaCopied();
	FlipStats::BdaBegin(0, 0, page, region); // an empty sync
	FlipStats::BdaWalked(0, 0);
	FlipStats::BdaCopied();
	const auto row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("bda_calls"), 2u);
	EXPECT_EQ(row.Get("bda_nonempty"), 1u);
	EXPECT_EQ(row.Get("bda_queued_ranges"), 3u);
	EXPECT_EQ(row.Get("bda_queued_pages"), 6u);
	EXPECT_EQ(row.Get("bda_ranges"), 3u);
	EXPECT_EQ(row.Get("bda_pages"), 4u);
	EXPECT_EQ(row.Get("bda_bytes"), 3 * page + 64);
	EXPECT_EQ(row.Get("bda_copies"), 3u);
	EXPECT_EQ(row.Get("bda_merged_runs"), 2u);
	EXPECT_EQ(row.Get("bda_regions"), 1u);
	EXPECT_EQ(row.Get("bda_prot_calls"), 1u);
	EXPECT_EQ(row.Get("bda_prot_pages"), 3u);
	EXPECT_EQ(row.Get("cp_prot_tight"), 2u);
	std::string why;
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;
	FlipStats::TestEnd();
}

namespace ChainClass = Libs::Graphics::ChainClass;
namespace Pm4        = Libs::Graphics::Pm4;

// One packet to the chain statistics with the serial the command processor passes along
// (g_target_state_serial): every packet that is not exempt bumps it first.
static uint64_t g_test_serial = 1000;
static void ChainPacketWithSerial(FlipStats::PacketKind kind, uint32_t code,
                                  FlipStats::Bucket bucket) {
	if (kind != FlipStats::PacketKind::Exempt && kind != FlipStats::PacketKind::ExemptDraw) {
		g_test_serial++;
	}
	FlipStats::ChainPacket(kind, code, bucket, g_test_serial);
}

// The provisional register classes (chainClass.h).
static_assert(ChainClass::CONTEXT_CLASS[Pm4::CB_COLOR0_BASE] ==
              (FlipStats::RegTargets | FlipStats::RegPipeline));
static_assert(ChainClass::CONTEXT_CLASS[Pm4::CB_COLOR7_ATTRIB3] ==
              (FlipStats::RegTargets | FlipStats::RegPipeline));
static_assert(ChainClass::CONTEXT_CLASS[Pm4::DB_Z_INFO] == FlipStats::RegTargets);
static_assert(ChainClass::CONTEXT_CLASS[Pm4::PA_SU_LINE_CNTL] == FlipStats::RegDynamic);
static_assert(ChainClass::CONTEXT_CLASS[Pm4::PA_CL_VPORT_XSCALE] ==
              (FlipStats::RegDynamic | FlipStats::RegPipeline));
static_assert(ChainClass::CONTEXT_CLASS[Pm4::CB_BLEND0_CONTROL + 7] == FlipStats::RegPipeline);
static_assert(ChainClass::CONTEXT_CLASS[Pm4::DB_EQAA] == 0);
static_assert(ChainClass::CONTEXT_CLASS[Pm4::PA_CL_UCP_0_X] ==
              (FlipStats::RegAll | FlipStats::RegUnclassified));
static_assert(ChainClass::UconfigClass(Pm4::VGT_OBJECT_ID) == 0);

TEST(FlipStats, ChainBreakHistogramNamesTheFirstBreakerAndTheChangedClass) {
	using FlipStats::Bucket;
	using FlipStats::PacketKind;
	const auto header = [](uint32_t opcode, uint32_t payload_dw, uint32_t r = 0) {
		return 0xc0000000u | ((payload_dw - 1u) << 16u) | (opcode << 8u) | (r << 2u);
	};
	// One packet through the classifier, as CommandProcessor::ProcessPm4 does it.
	const auto packet = [&](std::initializer_list<uint32_t> words, bool exempt, bool async = false) {
		const std::vector<uint32_t> data(words);
		const auto c = ChainClass::ClassifyPacket(data.data(), exempt, async);
		ChainPacketWithSerial(c.kind, c.code, c.bucket);
		return c;
	};
	const auto draw    = [&] { packet({header(Pm4::IT_DRAW_INDEX_AUTO, 2), 3, 0}, true); };
	const auto set_ctx = [&](uint32_t offset, uint32_t value) {
		packet({header(Pm4::IT_SET_CONTEXT_REG, 2), offset, value}, false);
		FlipStats::ChainRegisterWrite(0, offset, value, ChainClass::CONTEXT_CLASS[offset]);
	};

	FlipStats::TestBegin();
	draw(); // nothing since the start: no breaker
	// A target register gets a value: the gap is registers only and the Targets class changed.
	set_ctx(Pm4::DB_Z_INFO, 5);
	draw();
	// The same value again: registers only, nothing changed (what a value-aware bump would keep).
	set_ctx(Pm4::DB_Z_INFO, 5);
	draw();
	// A dynamic-state register changes, the target register is rewritten with the same value.
	set_ctx(Pm4::PA_SU_LINE_CNTL, 8);
	set_ctx(Pm4::DB_Z_INFO, 5);
	draw();
	// A marker NOP only.
	packet({header(Pm4::IT_NOP, 2, Pm4::R_PUSH_MARKER), 0, 0}, false);
	draw();
	// A dispatch first, then a register: the first breaker is the dispatch, not registers only.
	packet({header(Pm4::IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0}, false);
	set_ctx(Pm4::DB_Z_INFO, 5);
	draw();
	// CLEAR_STATE forgets the shadow: the same raw value now counts as changed.
	auto c = packet({header(Pm4::IT_CLEAR_STATE, 2), 0, 0}, false);
	EXPECT_EQ(c.kind, PacketKind::Forget);
	draw();
	set_ctx(Pm4::DB_Z_INFO, 5);
	draw();
	// An indirect draw bumps the serial itself.
	c = packet({header(Pm4::IT_DRAW_INDEX_INDIRECT, 4), 0, 0, 0, 0}, false);
	EXPECT_EQ(c.kind, PacketKind::BreakingDraw);
	// A packet of an asynchronous compute queue.
	c = packet({header(Pm4::IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0}, false, true);
	EXPECT_EQ(c.bucket, Bucket::Async);
	draw();
	// A flip tag on SET_UCONFIG_REG, and a queue reset (which forgets the shadow).
	c = packet({header(Pm4::IT_SET_UCONFIG_REG, 3), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	            Pm4::USERDATA_TAG_FLIP, 0}, false);
	EXPECT_EQ(c.kind, PacketKind::Other);
	EXPECT_EQ(c.code, FlipStats::CodeUcTag + 0xc7u);
	draw();
	c = packet({header(Pm4::IT_SET_UCONFIG_REG, 3), Pm4::SQ_THREAD_TRACE_USERDATA_2,
	            Pm4::USERDATA_TAG_RESET_QUEUE | 7u, 0}, false);
	EXPECT_EQ(c.kind, PacketKind::Forget);
	draw();
	// CommandProcessor::Reset.
	FlipStats::ChainReset();
	draw();
	// A UCONFIG register write, and an exempt packet that is no draw (it changes nothing).
	packet({header(Pm4::IT_SET_UCONFIG_REG, 2), Pm4::VGT_OBJECT_ID, 9}, false);
	FlipStats::ChainRegisterWrite(1, Pm4::VGT_OBJECT_ID, 9, ChainClass::UconfigClass(Pm4::VGT_OBJECT_ID));
	packet({header(Pm4::IT_SET_SH_REG, 2), 0x10, 1}, true);
	draw();

	const auto row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("cb_draws"), 14u);
	EXPECT_EQ(row.Get("cb_none"), 1u);
	EXPECT_EQ(row.Get("cb_setctx"), 4u);
	EXPECT_EQ(row.Get("cb_nop"), 1u);
	EXPECT_EQ(row.Get("cb_dispatch"), 1u);
	EXPECT_EQ(row.Get("cb_other"), 1u); // CLEAR_STATE
	EXPECT_EQ(row.Get("cb_draw_op"), 1u);
	EXPECT_EQ(row.Get("cb_async"), 1u);
	EXPECT_EQ(row.Get("cb_uc_tag"), 2u);
	EXPECT_EQ(row.Get("cb_reset"), 1u);
	EXPECT_EQ(row.Get("cb_uconfig"), 1u);
	// Registers-only gaps: the four SET_CONTEXT_REG gaps, the NOP gap and the UCONFIG gap.
	EXPECT_EQ(row.Get("gap_regs"), 6u);
	// Targets changed in the first gap and in the one after CLEAR_STATE.
	EXPECT_EQ(row.Get("gap_tgt_same"), 4u);
	EXPECT_EQ(row.Get("gap_dyn_same"), 5u);
	EXPECT_EQ(row.Get("gap_pipe_same"), 6u);
	// Same value, the NOP gap and the UCONFIG gap (the object id belongs to no class).
	EXPECT_EQ(row.Get("gap_all_same"), 3u);
	EXPECT_EQ(row.Get("cx_writes"), 6u);
	EXPECT_EQ(row.Get("cx_changed"), 3u);
	EXPECT_EQ(row.Get("uc_writes"), 1u);
	EXPECT_EQ(row.Get("uc_changed"), 1u);
	std::string why;
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;

	// The detail block: first breakers by code and registers by offset.
	const auto text = FlipStats::TestChainSnapshot();
	EXPECT_NE(text.find("code 69 first=4"), std::string::npos) << text; // SET_CONTEXT_REG
	EXPECT_NE(text.find("code 10b first=1"), std::string::npos) << text; // NOP, R = PUSH_MARKER
	EXPECT_NE(text.find("code 207 first=1"), std::string::npos) << text; // flip tag 0xc7
	EXPECT_NE(text.find("code 255 first=1"), std::string::npos) << text; // async DISPATCH_DIRECT
	EXPECT_NE(text.find("code 340 first=1"), std::string::npos) << text; // Reset
	EXPECT_NE(text.find("cx 10 class=1 writes=5 changed=2"), std::string::npos) << text;
	FlipStats::TestEnd();
}

// The verify mode's row checks: a dropped bucket increment (the injected fault of the verify
// proof) and a disagreement with the draw path's own DebugCounters are rejected.
TEST(FlipStats, VerifierRejectsADroppedIncrementAndADisagreementWithTheDrawCounters) {
	using FlipStats::Bucket;
	using FlipStats::PacketKind;
	namespace DC                = Common::DebugCounters;
	const bool counters_were_on = DC::Enabled();
	DC::SetEnabled(true);
	const auto draw = [] {
		ChainPacketWithSerial(PacketKind::ExemptDraw, Pm4::IT_DRAW_INDEX_AUTO, Bucket::Other);
	};
	const auto breaker = [] {
		ChainPacketWithSerial(PacketKind::Register, Pm4::IT_SET_CONTEXT_REG, Bucket::SetCtx);
	};
	std::string why;
	FlipStats::TestBegin();
	// Three draws, one after a register packet; the draw path executed three and chained two.
	breaker();
	draw();
	draw();
	draw();
	DC::Add(DC::Counter::Draws, 3);
	DC::Add(DC::Counter::DrawChainTaken, 2);
	auto row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("cb_draws"), 3u);
	EXPECT_EQ(row.Get("cb_none"), 2u);
	EXPECT_EQ(row.Get("chain_taken"), 2u);
	EXPECT_EQ(row.Get("draws"), 3u);
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;
	// One bucket increment dropped: the buckets no longer sum to the classified draws.
	breaker();
	draw();
	draw();
	FlipStats::Detail::g_cp_owned.field[FlipStats::CbNone]--;
	row = FlipStats::TestRow({});
	EXPECT_FALSE(FlipStats::CheckRow(row, &why));
	EXPECT_NE(why.find("do not sum to cb_draws"), std::string::npos) << why;
	// The draw path chained two draws, the classifier saw one without a breaker.
	draw();
	DC::Add(DC::Counter::Draws, 1);
	DC::Add(DC::Counter::DrawChainTaken, 2);
	row = FlipStats::TestRow({});
	EXPECT_FALSE(FlipStats::CheckRow(row, &why));
	EXPECT_NE(why.find("took the chain"), std::string::npos) << why;
	// Two draws executed, one draw packet classified.
	draw();
	DC::Add(DC::Counter::Draws, 2);
	row = FlipStats::TestRow({});
	EXPECT_FALSE(FlipStats::CheckRow(row, &why));
	EXPECT_NE(why.find("more draws executed"), std::string::npos) << why;
	// An indirect packet may execute several draws (CommandProcessor::DrawIndirectMulti draws
	// the records one by one when the GPU cannot read them): the second and the third take the
	// chain inside the one packet, which the classifier counted as a breaking draw.
	ChainPacketWithSerial(PacketKind::BreakingDraw, Pm4::IT_DRAW_INDEX_INDIRECT_MULTI,
	                      Bucket::DrawOp);
	DC::Add(DC::Counter::Draws, 3);
	DC::Add(DC::Counter::IndirectDraws, 3);
	DC::Add(DC::Counter::DrawChainTaken, 2);
	row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("cb_none"), 0u);
	EXPECT_EQ(row.Get("chain_taken"), 2u);
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;
	// Without the classifier (no packets counted) the draw counters are not compared.
	DC::Add(DC::Counter::Draws, 5);
	DC::Add(DC::Counter::DrawChainTaken, 5);
	row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("packets"), 0u);
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;
	FlipStats::TestEnd();
	DC::SetEnabled(counters_were_on);
}

// TakeTargetMemo's counting hook: a serial miss whose other tests pass, and the part of those
// whose gap changed no Targets-class register.
TEST(FlipStats, SerialMissRestCountsWhatAPerClassSerialCanRecover) {
	using FlipStats::Bucket;
	using FlipStats::PacketKind;
	const auto draw = [] {
		ChainPacketWithSerial(PacketKind::ExemptDraw, Pm4::IT_DRAW_INDEX_AUTO, Bucket::Other);
	};
	const auto reg = [](uint32_t offset, uint32_t value) {
		ChainPacketWithSerial(PacketKind::Register, Pm4::IT_SET_CONTEXT_REG, Bucket::SetCtx);
		FlipStats::ChainRegisterWrite(0, offset, value, ChainClass::CONTEXT_CLASS[offset]);
	};
	FlipStats::TestBegin();
	// A dynamic-state register changed before the draw: the targets are untouched.
	reg(Pm4::PA_SU_LINE_CNTL, 3);
	draw();
	FlipStats::NoteSerialMissRestOk();
	// A target register changed.
	reg(Pm4::DB_Z_INFO, 9);
	draw();
	FlipStats::NoteSerialMissRestOk();
	// A dispatch in the gap: not registers only.
	ChainPacketWithSerial(PacketKind::Other, Pm4::IT_DISPATCH_DIRECT, Bucket::Dispatch);
	draw();
	FlipStats::NoteSerialMissRestOk();
	// No breaker since the previous draw packet (the miss is left over from an earlier gap).
	draw();
	FlipStats::NoteSerialMissRestOk();
	const auto row = FlipStats::TestRow({});
	EXPECT_EQ(row.Get("tm_serial_rest_ok"), 4u);
	EXPECT_EQ(row.Get("tm_serial_rest_tgt_same"), 1u);
	std::string why;
	EXPECT_TRUE(FlipStats::CheckRow(row, &why)) << why;
	FlipStats::TestEnd();
}

// ---- The verify mode's checks after the review of 2026-12-24 (S1, S2). ----

// The page manager's count of protection calls as the verify mode reads it: a reader function.
// `g_protect_between` calls complete on other threads after the first reading of a row (both
// counters move), as when the command processor loses the CPU between its reading of the
// reference and of its own totals.
static uint64_t g_protect_ref     = 0;
static uint64_t g_protect_between = 0;
static uint64_t g_protect_reads   = 0;
static uint64_t ReadProtectRef() {
	const uint64_t value = g_protect_ref;
	if ((g_protect_reads++ & 1u) == 0 && g_protect_between != 0) {
		g_protect_ref += g_protect_between;
		FlipStats::Detail::g_shared.by_class[FlipStats::ClassGuest][FlipStats::TightenCalls]
		    .fetch_add(g_protect_between, std::memory_order_relaxed);
	}
	return value;
}

// S1 of the review: 5,000 protection calls completing between the verifier's readings are no
// difference (with one reading of the reference, taken before the row was built, they were);
// calls the hooks miss or count twice still are.
TEST(FlipStats, VerifyProtectionCheckHoldsWhenOtherThreadsRunBetweenTheReadings) {
	FlipStats::FlipContext context;
	context.protect_calls = ReadProtectRef;
	std::string           why;
	FlipStats::RowSnapshot row;
	const auto calls = [](uint64_t reference, uint64_t hooks) {
		g_protect_ref += reference;
		for (uint64_t i = 0; i < hooks; i++) {
			FlipStats::NoteProtect((i & 1u) != 0, 1, 10);
		}
	};
	g_protect_reads   = 0;
	g_protect_between = 0;
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why; // the baseline
	calls(10, 10);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	EXPECT_EQ(row.Get("cp_prot_tight") + row.Get("cp_prot_loose"), 10u);
	g_protect_between = 5000;
	calls(3, 3);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	// The calls that ran during the previous row's check are in this row.
	EXPECT_EQ(row.Get("guest_prot_tight"), 5000u);
	g_protect_between = 0;
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	// 100 calls the hooks did not count (a closed gate, a missed site): more than the 64 that may
	// be between the two counters.
	calls(100, 0);
	EXPECT_FALSE(FlipStats::TestVerifyRow(context, &row, &why));
	EXPECT_NE(why.find("protection calls counted"), std::string::npos) << why;
	FlipStats::TestEnd();

	// The baseline row itself is read under the same load, and the next row holds.
	g_protect_between = 5000;
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	g_protect_between = 0;
	calls(7, 7);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	// 100 calls counted twice by the hooks.
	calls(0, 100);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why))
	    << "the baseline was taken while 5,000 calls ran: the upper side is that much looser";
	FlipStats::TestEnd();
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	calls(0, 100);
	EXPECT_FALSE(FlipStats::TestVerifyRow(context, &row, &why));
	EXPECT_NE(why.find("protection calls counted 100"), std::string::npos) << why;
	FlipStats::TestEnd();

	// A reference that goes backwards (KYTY_BDA_STATS=1 exchanges g_page_protect_calls to 0 once a
	// second) is no reference from then on: nothing is compared, and nothing is reported.
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	calls(500, 500);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	g_protect_ref = 0;
	calls(3, 300);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	calls(300, 3);
	EXPECT_TRUE(FlipStats::TestVerifyRow(context, &row, &why)) << why;
	FlipStats::TestEnd();

	// Without a reader there is no reference and nothing is compared.
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	calls(0, 100);
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	FlipStats::TestEnd();
}

// S2 of the review, item 1: at every draw packet "the classifier saw a breaker in the gap" must
// equal "g_target_state_serial moved in the gap".
TEST(FlipStats, VerifyChecksEveryDrawPacketAgainstTheSerial) {
	using FlipStats::Bucket;
	using FlipStats::PacketKind;
	uint64_t   serial = 500;
	const auto draw   = [&] {
		FlipStats::ChainPacket(PacketKind::ExemptDraw, Pm4::IT_DRAW_INDEX_AUTO, Bucket::Other,
		                       serial);
	};
	const auto breaker = [&](bool bump) {
		serial += bump ? 1 : 0;
		FlipStats::ChainPacket(PacketKind::Register, Pm4::IT_SET_CONTEXT_REG, Bucket::SetCtx,
		                       serial);
	};
	std::string            why;
	FlipStats::RowSnapshot row;
	FlipStats::TestBegin(true);
	draw(); // no previous draw packet: nothing to compare
	draw();
	breaker(true);
	breaker(true);
	draw();
	serial++; // an indirect draw bumps the serial itself
	FlipStats::ChainPacket(PacketKind::BreakingDraw, Pm4::IT_DRAW_INDEX_INDIRECT, Bucket::DrawOp,
	                       serial);
	draw();
	// An exempt packet that is no draw, and CommandProcessor::Reset (bump + hook).
	FlipStats::ChainPacket(PacketKind::Exempt, Pm4::IT_SET_SH_REG, Bucket::Other, serial);
	draw();
	serial++;
	FlipStats::ChainReset();
	draw();
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	EXPECT_EQ(row.Get("cb_draws"), 7u);
	EXPECT_EQ(row.Get("vf_draws"), 6u);
	EXPECT_EQ(row.Get("cb_none"), 4u);
	// A bump the classifier is not told about (a new bump site, a Reset on another thread).
	serial++;
	draw();
	EXPECT_FALSE(FlipStats::TestVerifyRow({}, &row, &why));
	EXPECT_NE(why.find("g_target_state_serial"), std::string::npos) << why;
	EXPECT_NE(why.find("first breaker none, serial moved by 1"), std::string::npos) << why;
	FlipStats::TestEnd();

	// A breaker the classifier counts although the serial did not move.
	FlipStats::TestBegin(true);
	draw();
	breaker(false);
	draw();
	EXPECT_FALSE(FlipStats::TestVerifyRow({}, &row, &why));
	EXPECT_NE(why.find("first breaker code 69, serial moved by 0"), std::string::npos) << why;
	FlipStats::TestEnd();

	// Outside the verify mode nothing is compared and nothing is counted.
	FlipStats::TestBegin();
	draw();
	serial++;
	draw();
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	EXPECT_EQ(row.Get("cb_draws"), 2u);
	EXPECT_EQ(row.Get("vf_draws"), 0u);
	FlipStats::TestEnd();
}

// S2 of the review, items 1 and 2: the handled faults against GpuFaults in both directions, the
// exact allowance for walker loads whose bytes could not be read, and no silent pass while
// DebugCounters is off.
TEST(FlipStats, VerifyFaultTotalsAndRefusesToRunWithoutDebugCounters) {
	namespace DC                = Common::DebugCounters;
	const bool counters_were_on = DC::Enabled();
	DC::SetEnabled(true);
	std::string            why;
	FlipStats::RowSnapshot row;
	const auto faults = [](uint64_t hooks, uint64_t reference) {
		for (uint64_t i = 0; i < hooks; i++) {
			FlipStats::NoteFault((i & 1u) != 0, 10);
		}
		DC::Add(DC::Counter::GpuFaults, reference);
	};
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why; // the baselines
	faults(5, 5);
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	EXPECT_EQ(row.Get("gpu_faults"), 5u);
	// 100 handled faults the hook did not see (a path around Memory::HandleGpuFault's hook).
	faults(0, 100);
	EXPECT_FALSE(FlipStats::TestVerifyRow({}, &row, &why));
	EXPECT_NE(why.find("faults handled 5..5, DebugCounters GpuFaults 105"), std::string::npos) << why;
	FlipStats::TestEnd();

	// 100 faults the hook counts and GpuFaults does not (counted twice).
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	faults(100, 0);
	EXPECT_FALSE(FlipStats::TestVerifyRow({}, &row, &why));
	EXPECT_NE(why.find("faults handled 100..100, DebugCounters GpuFaults 0"), std::string::npos) << why;
	FlipStats::TestEnd();

	// The same 100 as walker loads whose bytes could not be read afterwards: GpuFaults does not
	// count those, and the allowance is their own counter (not every guarded walker load).
	FlipStats::TestBegin(true);
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	faults(100, 0);
	for (int i = 0; i < 100; i++) {
		FlipStats::NoteWalkerDirty(10, true);
	}
	EXPECT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	EXPECT_EQ(row.Get("walker_unread"), 100u);
	EXPECT_EQ(row.Get("cp_walker_dirty"), 100u);
	// Guarded walker loads that completed are counted by GpuFaults: no allowance for them.
	faults(100, 0);
	for (int i = 0; i < 100; i++) {
		FlipStats::NoteWalkerDirty(10);
	}
	EXPECT_FALSE(FlipStats::TestVerifyRow({}, &row, &why));
	FlipStats::TestEnd();

	// DebugCounters off: the fault check and the draw-counter checks cannot run. A short stretch
	// is tolerated (the counters come on a little after the start); 1,024 rows in a row are not.
	FlipStats::TestBegin(true);
	DC::SetEnabled(false);
	for (int i = 0; i < 10; i++) {
		ASSERT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	}
	DC::SetEnabled(true);
	ASSERT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why; // new baselines
	faults(3, 3);
	ASSERT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << why;
	DC::SetEnabled(false);
	faults(50, 0); // not compared while the counters are off, and not carried into the next baseline
	for (int i = 0; i < 1023; i++) {
		ASSERT_TRUE(FlipStats::TestVerifyRow({}, &row, &why)) << "row " << i << ": " << why;
	}
	EXPECT_EQ(row.Get("dc"), 0u);
	EXPECT_FALSE(FlipStats::TestVerifyRow({}, &row, &why));
	EXPECT_NE(why.find("DebugCounters has been off for 1024 rows"), std::string::npos) << why;
	FlipStats::TestEnd();
	DC::SetEnabled(counters_were_on);
}

// What a hook site costs (printed; the limits are loose). Each site is a function call here, so
// the "off" numbers are an upper bound of the one load and branch a site adds in place.
[[gnu::noinline]] static void HookSiteProtect(uint64_t pages) {
	if (FlipStats::Collecting()) [[unlikely]] {
		const auto start = Common::Tsc::Ticks();
		FlipStats::NoteProtect(true, pages, Common::Tsc::Ticks() - start);
	}
}
[[gnu::noinline]] static void HookSitePacket(uint64_t value) {
	if (FlipStats::CollectingChain()) [[unlikely]] {
		FlipStats::ChainPacket(FlipStats::PacketKind::Register, Pm4::IT_SET_CONTEXT_REG,
		                       FlipStats::Bucket::SetCtx, value);
		FlipStats::ChainRegisterWrite(0, 0x80u + static_cast<uint32_t>(value & 7u),
		                              static_cast<uint32_t>(value >> 3u), FlipStats::RegDynamic);
	}
}
[[gnu::noinline]] static void HookSiteNone(uint64_t value) {
	[[maybe_unused]] static volatile uint64_t sink = 0;
	sink                                          = value;
}

TEST(FlipStats, HookCostOffAndOn) {
	constexpr uint64_t count = 4'000'000;
	Common::Tsc::Calibrate();
	const auto run = [&](void (*site)(uint64_t)) {
		double best = 1e30;
		for (int pass = 0; pass < 5; pass++) {
			const auto start = Common::Tsc::Ticks();
			for (uint64_t i = 0; i < count; i++) {
				site(i);
			}
			const auto ticks = Common::Tsc::Ticks() - start;
			best = std::min(best, static_cast<double>(ticks) * Common::Tsc::NsPerTick() /
			                          static_cast<double>(count));
		}
		return best;
	};
	ASSERT_FALSE(FlipStats::Collecting());
	const double call        = run(HookSiteNone);
	const double protect_off = run(HookSiteProtect);
	const double packet_off  = run(HookSitePacket);
	FlipStats::TestBegin();
	const double protect_on = run(HookSiteProtect);
	const double packet_on  = run(HookSitePacket);
	FlipStats::TestEnd();
	std::printf("flip-stats hook cost, ns per call (best of 5 x %llu): empty call %.2f; "
	            "protect site off %.2f, on %.2f; packet + register write site off %.2f, on %.2f\n",
	            static_cast<unsigned long long>(count), call, protect_off, protect_on, packet_off,
	            packet_on);
	EXPECT_LT(protect_off, call + 3.0);
	EXPECT_LT(packet_off, call + 3.0);
	EXPECT_LT(protect_on, 500.0);
	EXPECT_LT(packet_on, 500.0);
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// KYTY_FLIP_STATS=verify ends the process on the injected fault of its proof: a classified draw
// whose bucket increment is dropped. The clean row before it is accepted (it is in the file).
TEST(FlipStats, VerifyModeEndsTheProcessOnADroppedBucketIncrement) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_flip_stats_verify_test.csv";
	std::filesystem::remove(path);
	EXPECT_EXIT(
	    {
		    _putenv_s("KYTY_FLIP_STATS", "verify");
		    _putenv_s("KYTY_FLIP_STATS_OUT", path.string().c_str());
		    FlipStats::InitializeCpThread();
		    FlipStats::OnFlip({}); // row 0 (partial)
		    FlipStats::ChainPacket(FlipStats::PacketKind::ExemptDraw, Pm4::IT_DRAW_INDEX_AUTO,
		                           FlipStats::Bucket::Other, 7);
		    FlipStats::OnFlip({}); // row 1: one draw, one bucket
		    FlipStats::Detail::g_cp_owned.field[FlipStats::CbDraws]++; // a draw without its bucket increment
		    FlipStats::OnFlip({}); // row 2 must not be written
		    std::_Exit(0);
	    },
	    testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	std::ifstream file(path);
	std::string   line;
	int           lines = 0;
	while (std::getline(file, line)) {
		lines++;
	}
	EXPECT_EQ(lines, 3) << "header, the partial row and the clean row";
	file.close();
	std::filesystem::remove(path);
	std::filesystem::remove(path.string() + ".chain.txt");
}

// KYTY_FLIP_STATS=verify ends the process when a draw packet's gap is seen differently by the
// classifier and by the serial: here the serial moved and no packet was classified.
TEST(FlipStats, VerifyModeEndsTheProcessOnASerialBumpTheClassifierDidNotSee) {
	const auto path = std::filesystem::temp_directory_path() / "kyty_flip_stats_serial_test.csv";
	std::filesystem::remove(path);
	const auto draw = [](uint64_t serial) {
		FlipStats::ChainPacket(FlipStats::PacketKind::ExemptDraw, Pm4::IT_DRAW_INDEX_AUTO,
		                       FlipStats::Bucket::Other, serial);
	};
	EXPECT_EXIT(
	    {
		    _putenv_s("KYTY_FLIP_STATS", "verify");
		    _putenv_s("KYTY_FLIP_STATS_OUT", path.string().c_str());
		    FlipStats::InitializeCpThread();
		    FlipStats::OnFlip({}); // row 0 (partial)
		    draw(7);
		    draw(7);
		    FlipStats::OnFlip({}); // row 1: two draws, one checked
		    draw(8);               // the serial moved, no breaker was classified
		    FlipStats::OnFlip({}); // row 2 must not be written
		    std::_Exit(0);
	    },
	    testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	std::ifstream file(path);
	std::string   line;
	std::string   last;
	int           lines = 0;
	while (std::getline(file, line)) {
		lines++;
		last = line;
	}
	EXPECT_EQ(lines, 3) << "header, the partial row and the clean row";
	// The clean row ends with vf_draws = 1 and walker_unread = 0.
	EXPECT_TRUE(last.size() > 4 && last.substr(last.size() - 4) == ",1,0") << last;
	file.close();
	std::filesystem::remove(path);
	std::filesystem::remove(path.string() + ".chain.txt");
}

// KYTY_FRAME_TRACE_TSC=verify ends the process when the two clocks disagree: here the start's
// QueryPerformanceCounter reading is moved 10 ms back, as a TSC at another rate would look.
TEST(FrameTrace, TscVerifyEndsTheProcessWhenTheClocksDisagree) {
	Tsc::Calibrate();
	const auto saved_clock   = FrameTrace::g_step_clock;
	FrameTrace::g_step_clock = FrameTrace::StepClock::Verify;
	auto start               = FrameTrace::BeginStep();
	ASSERT_EQ(start.clock, FrameTrace::StepClock::Verify);
	FrameTrace::EndStep(0x2d, 1, start); // real readings agree
	EXPECT_EXIT(
	    {
		    auto moved = FrameTrace::BeginStep();
		    moved.bracket.qpc -= static_cast<int64_t>(0.010 / (Tsc::NsPerTick() * 1e-9) *
		                                              Tsc::QpcPerTick());
		    FrameTrace::EndStep(0x2d, 1, moved);
		    std::_Exit(0);
	    },
	    testing::ExitedWithCode(FATAL_EXIT_STATUS), "");
	FrameTrace::g_step_clock = saved_clock;
}

struct TraceRecord {
	int64_t  t;
	uint32_t tid;
	uint16_t type;
	uint16_t pad;
	uint64_t a;
	uint64_t b;
};

// EXIT with the window open writes it (the device-loss path), with the detail records in it.
TEST(FrameTrace, FatalExitWritesTheOpenWindow) {
	const auto dir = std::filesystem::temp_directory_path() / "kyty_frame_trace_test";
	std::filesystem::create_directories(dir);
	const auto trace   = dir / "frame-trace.bin";
	const auto control = dir / "frame-trace.control";
	std::filesystem::remove(trace);
	std::filesystem::remove(dir / "frame-trace.bin.threads.txt");
	std::ofstream(control) << '1';
	EXPECT_EXIT(
	    {
		    _putenv_s("KYTY_FRAME_TRACE", trace.string().c_str());
		    _putenv_s("KYTY_SAMPLE_CONTROL", control.string().c_str());
		    _putenv_s("KYTY_FRAME_TRACE_SLOW_US", "1000");
		    _putenv_s("KYTY_FRAME_TRACE_UPLOAD_MIN_KIB", "64");
		    FrameTrace::Initialize();
		    for (int i = 0; i < 300 && !FrameTrace::Open(); i++) {
			    std::this_thread::sleep_for(std::chrono::milliseconds(10));
		    }
		    if (!FrameTrace::Open(FrameTrace::DetailAll)) {
			    std::_Exit(2);
		    }
		    // A slow packet (3 ms >= 1 ms) and a fast one (no record).
		    const int value = FrameTrace::TimeCpStep(0x2d, 77, [] {
			    const bool inside = FrameTrace::t_packet == (0x2du | FrameTrace::PacketValid);
			    std::this_thread::sleep_for(std::chrono::milliseconds(3));
			    return inside ? 5 : -1;
		    });
		    FrameTrace::TimeCpStep(0x10, 78, [] {});
		    if (value != 5 || FrameTrace::t_packet != 0) {
			    std::_Exit(3);
		    }
		    {
			    const FrameTrace::SourceScope outer(FrameTrace::SourceFill);
			    const FrameTrace::SourceScope inner(FrameTrace::SourceHostInvalidate);
			    FrameTrace::NoteSource(0x11c0800000, 8ull << 20);
		    }
		    if (FrameTrace::t_source != FrameTrace::SourceUnknown) {
			    std::_Exit(4);
		    }
		    FrameTrace::Note(FrameTrace::DetailBufferWork, FrameTrace::Event::BufferWorkBegin,
		                     0x11c0800000,
		                     FrameTrace::WithKind(8ull << 20, FrameTrace::BufferWorkCreate));
		    EXIT("frame-trace test: fatal with the window open\n");
	    },
	    testing::ExitedWithCode(FATAL_EXIT_STATUS), "");

	std::ifstream file(trace, std::ios::binary);
	ASSERT_TRUE(file.good());
	char     magic[8] {};
	uint64_t version = 0, count = 0, dropped = 0;
	int64_t  qpf = 0, open_unix_ms = 0, open_qpc = 0;
	file.read(magic, 8);
	file.read(reinterpret_cast<char*>(&version), 8);
	file.read(reinterpret_cast<char*>(&qpf), 8);
	file.read(reinterpret_cast<char*>(&count), 8);
	file.read(reinterpret_cast<char*>(&dropped), 8);
	file.read(reinterpret_cast<char*>(&open_unix_ms), 8);
	file.read(reinterpret_cast<char*>(&open_qpc), 8);
	ASSERT_EQ(std::string_view(magic, 8), "KYTYFTR1");
	EXPECT_EQ(version, 1u);
	EXPECT_EQ(dropped, 0u);
	ASSERT_EQ(count, 4u); // CpPacketSlow, ReadbackSource, BufferWorkBegin, TraceFlush
	std::vector<TraceRecord> records(count);
	file.read(reinterpret_cast<char*>(records.data()),
	          static_cast<std::streamsize>(count * sizeof(TraceRecord)));
	ASSERT_TRUE(file.good());
	using FrameTrace::Event;
	EXPECT_EQ(records[0].type, static_cast<uint16_t>(Event::CpPacketSlow));
	EXPECT_EQ(records[0].a, FrameTrace::SlowPacketA(0x2d, 77));
	EXPECT_GE(records[0].b, static_cast<uint64_t>(qpf / 1000) * 3 - static_cast<uint64_t>(qpf / 10000));
	EXPECT_GT(records[0].t, open_qpc);
	EXPECT_EQ(records[1].type, static_cast<uint16_t>(Event::ReadbackSource));
	EXPECT_EQ(records[1].a, 0x11c0800000u);
	EXPECT_EQ(records[1].b, FrameTrace::SourceB(FrameTrace::SourceFill, 0, 8ull << 20));
	EXPECT_EQ(records[2].type, static_cast<uint16_t>(Event::BufferWorkBegin));
	EXPECT_EQ(records[2].b >> 56, uint64_t {FrameTrace::BufferWorkCreate});
	EXPECT_EQ(records[3].type, static_cast<uint16_t>(Event::TraceFlush));
	EXPECT_EQ(records[3].a, uint64_t {FrameTrace::FlushFatal});
	EXPECT_EQ(records[3].tid, records[0].tid);
	EXPECT_TRUE(std::filesystem::exists(dir / "frame-trace.bin.threads.txt"));
	file.close();
	std::filesystem::remove_all(dir);
}
#endif

namespace CoverageTrace = Common::CoverageTrace;

TEST(CoverageTrace, ParseWindowAcceptsTwoIncreasingUnixTimes) {
	CoverageTrace::Window window {};
	ASSERT_TRUE(CoverageTrace::ParseWindow("1766474580,1766474640", &window));
	EXPECT_DOUBLE_EQ(window.t0, 1766474580.0);
	EXPECT_DOUBLE_EQ(window.t1, 1766474640.0);
	ASSERT_TRUE(CoverageTrace::ParseWindow(" 1766474580.25 ; 1766474580.75 ", &window));
	EXPECT_DOUBLE_EQ(window.t0, 1766474580.25);
	EXPECT_DOUBLE_EQ(window.t1, 1766474580.75);
	ASSERT_TRUE(CoverageTrace::ParseWindow("10 20", &window));
	EXPECT_DOUBLE_EQ(window.t1, 20.0);

	const CoverageTrace::Window before = window;
	for (const char* bad: {"", "1766474580", "1766474580,", ",1766474640", "20,10", "10,10",
	                       "-1,5", "10,20x", "a,b", "10,,20,30", "nan,5", "10,inf"}) {
		EXPECT_FALSE(CoverageTrace::ParseWindow(bad, &window)) << bad;
		EXPECT_DOUBLE_EQ(window.t0, before.t0) << bad;
	}
	EXPECT_FALSE(CoverageTrace::ParseWindow(nullptr, &window));
}

TEST(CoverageTrace, LimiterCapsEachSecondAndFoldsRepeats) {
	using Decision = CoverageTrace::Limiter::Decision;
	CoverageTrace::Limiter           limiter(3);
	CoverageTrace::Limiter::Summary flushed {};
	EXPECT_EQ(limiter.Admit(100.1, 7, &flushed), Decision::Print);
	EXPECT_EQ(flushed.second, -1);
	EXPECT_EQ(limiter.Admit(100.2, 7, &flushed), Decision::Repeat);
	EXPECT_EQ(limiter.Admit(100.3, 8, &flushed), Decision::Print);
	EXPECT_EQ(limiter.Admit(100.4, 0, &flushed), Decision::Print); // key 0 never repeats
	EXPECT_EQ(limiter.Admit(100.5, 0, &flushed), Decision::Suppress);
	EXPECT_EQ(limiter.Admit(100.9, 9, &flushed), Decision::Suppress);
	EXPECT_EQ(flushed.second, -1);

	// The next second starts a new budget and hands back the previous second's drops.
	EXPECT_EQ(limiter.Admit(101.0, 7, &flushed), Decision::Print);
	EXPECT_EQ(flushed.second, 100);
	EXPECT_EQ(flushed.printed, 3u);
	EXPECT_EQ(flushed.repeats, 1u);
	EXPECT_EQ(flushed.suppressed, 2u);

	// A second without drops reports nothing; Drain reports and resets the open second.
	EXPECT_EQ(limiter.Admit(102.5, 1, &flushed), Decision::Print);
	EXPECT_EQ(flushed.second, -1);
	EXPECT_EQ(limiter.Admit(102.6, 1, &flushed), Decision::Repeat);
	const auto drained = limiter.Drain();
	EXPECT_EQ(drained.second, 102);
	EXPECT_EQ(drained.repeats, 1u);
	EXPECT_EQ(limiter.Drain().second, -1);
}

TEST(CoverageTrace, UnsetEnvironmentStaysOff) {
	// The test process does not set KYTY_TRACE_COVERAGE (CTest passes no such variable).
	if (std::getenv("KYTY_TRACE_COVERAGE") != nullptr) {
		GTEST_SKIP() << "KYTY_TRACE_COVERAGE is set in the environment";
	}
	EXPECT_FALSE(CoverageTrace::Enabled());
	EXPECT_EQ(CoverageTrace::g_state.load(), 1u);
	EXPECT_FALSE(CoverageTrace::Active());
	EXPECT_FALSE(CoverageTrace::Enabled());
}

namespace MetaClearDiag = Common::MetaClearDiag;

TEST(MetaClearDiag, ParseGuardModeAcceptsOnlyZeroToFour) {
	bool valid = false;
	EXPECT_EQ(MetaClearDiag::ParseGuardMode(nullptr, &valid), 0u);
	EXPECT_TRUE(valid);
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("", &valid), 0u);
	EXPECT_TRUE(valid);
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("0", &valid), 0u);
	EXPECT_TRUE(valid);
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("1", &valid), 1u);
	EXPECT_TRUE(valid);
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("2", &valid), 2u);
	EXPECT_TRUE(valid);
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("3", &valid), 3u);
	EXPECT_TRUE(valid);
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("4", &valid), 4u);
	EXPECT_TRUE(valid);
	for (const char* bad: {"5", "12", "1 ", " 1", "on", "-1", "2x", "3 ", "44"}) {
		valid = true;
		EXPECT_EQ(MetaClearDiag::ParseGuardMode(bad, &valid), 0u) << bad;
		EXPECT_FALSE(valid) << bad;
	}
	EXPECT_EQ(MetaClearDiag::ParseGuardMode("2"), 2u);
}

TEST(MetaClearDiag, LimiterPrintsEachKeyOncePerSecondUpToTheCap) {
	using Decision = MetaClearDiag::Limiter::Decision;
	MetaClearDiag::Limiter           limiter(3);
	MetaClearDiag::Limiter::Summary flushed {};
	EXPECT_EQ(limiter.Admit(100, 7, &flushed), Decision::Print);
	EXPECT_EQ(flushed.second, -1);
	EXPECT_EQ(limiter.Admit(100, 8, &flushed), Decision::Print);
	// Not only the last key: every key printed in the second repeats.
	EXPECT_EQ(limiter.Admit(100, 7, &flushed), Decision::Repeat);
	EXPECT_EQ(limiter.Admit(100, 8, &flushed), Decision::Repeat);
	EXPECT_EQ(limiter.Admit(100, 0, &flushed), Decision::Print); // key 0 never repeats
	EXPECT_EQ(limiter.Admit(100, 0, &flushed), Decision::Suppress);
	EXPECT_EQ(limiter.Admit(100, 9, &flushed), Decision::Suppress);
	EXPECT_EQ(limiter.Admit(100, 7, &flushed), Decision::Repeat); // still known over the cap
	EXPECT_EQ(flushed.second, -1);

	// The next second starts a new budget and hands back the previous second's drops.
	EXPECT_EQ(limiter.Admit(101, 7, &flushed), Decision::Print);
	EXPECT_EQ(flushed.second, 100);
	EXPECT_EQ(flushed.printed, 3u);
	EXPECT_EQ(flushed.repeats, 3u);
	EXPECT_EQ(flushed.suppressed, 2u);

	// A second without drops reports nothing; Drain reports and resets the open second.
	EXPECT_EQ(limiter.Admit(103, 1, &flushed), Decision::Print);
	EXPECT_EQ(flushed.second, -1);
	EXPECT_EQ(limiter.Admit(103, 1, &flushed), Decision::Repeat);
	const auto drained = limiter.Drain();
	EXPECT_EQ(drained.second, 103);
	EXPECT_EQ(drained.repeats, 1u);
	EXPECT_EQ(limiter.Drain().second, -1);

	// The default budget: LinesPerSecond distinct keys, then suppression; a larger request is capped.
	MetaClearDiag::Limiter wide(MetaClearDiag::LinesPerSecond * 4);
	for (uint64_t key = 1; key <= MetaClearDiag::LinesPerSecond; key++) {
		EXPECT_EQ(wide.Admit(5, key, nullptr), Decision::Print) << key;
	}
	EXPECT_EQ(wide.Admit(5, MetaClearDiag::LinesPerSecond + 1, nullptr), Decision::Suppress);
	EXPECT_EQ(wide.Admit(5, 1, nullptr), Decision::Repeat);
}

TEST(MetaClearDiag, UnsetEnvironmentStaysOff) {
	// The test process sets neither variable (CTest passes none).
	if (std::getenv("KYTY_DIAG_META_CLEAR") != nullptr ||
	    std::getenv("KYTY_META_CLEAR_GUARD") != nullptr) {
		GTEST_SKIP() << "KYTY_DIAG_META_CLEAR or KYTY_META_CLEAR_GUARD is set in the environment";
	}
	EXPECT_FALSE(MetaClearDiag::Enabled());
	EXPECT_EQ(MetaClearDiag::g_state.load(), 1u);
	EXPECT_EQ(MetaClearDiag::GuardMode(), 0u);
	EXPECT_EQ(MetaClearDiag::g_guard.load(), 0u);
	// The test override and back.
	MetaClearDiag::SetForTest(true, 2);
	EXPECT_TRUE(MetaClearDiag::Enabled());
	EXPECT_EQ(MetaClearDiag::GuardMode(), 2u);
	MetaClearDiag::SetForTest(true, 3);
	EXPECT_EQ(MetaClearDiag::GuardMode(), 3u);
	MetaClearDiag::SetForTest(true, 4);
	EXPECT_EQ(MetaClearDiag::GuardMode(), 4u);
	MetaClearDiag::SetForTest(true, 5); // not a mode: off
	EXPECT_EQ(MetaClearDiag::GuardMode(), 0u);
	MetaClearDiag::SetForTest(false, 0);
	EXPECT_FALSE(MetaClearDiag::Enabled());
	EXPECT_EQ(MetaClearDiag::GuardMode(), 0u);
}

namespace ShadowRate = Common::ShadowRate;

TEST(ShadowRate, ParseSettingsAcceptsRatesAbAndCensus) {
	using Mode = ShadowRate::Mode;
	bool valid = false;
	auto s     = ShadowRate::ParseSettings(nullptr, nullptr, &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Off);
	EXPECT_EQ(s.rate, 1u);
	EXPECT_EQ(s.cascade, 1u);
	for (const char* off: {"", "0", "1"}) {
		s = ShadowRate::ParseSettings(off, nullptr, &valid);
		EXPECT_TRUE(valid) << off;
		EXPECT_EQ(s.mode, Mode::Off) << off;
	}
	s = ShadowRate::ParseSettings("2", nullptr, &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Fixed);
	EXPECT_EQ(s.rate, 2u);
	EXPECT_EQ(s.cascade, 2u);
	s = ShadowRate::ParseSettings("3", "1", &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Fixed);
	EXPECT_EQ(s.rate, 3u);
	EXPECT_EQ(s.cascade, 1u);
	// Only the large views at a reduced rate.
	s = ShadowRate::ParseSettings("1", "2", &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Fixed);
	EXPECT_EQ(s.rate, 1u);
	EXPECT_EQ(s.cascade, 2u);
	s = ShadowRate::ParseSettings("8", "", &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.rate, 8u);
	EXPECT_EQ(s.cascade, 8u);
	s = ShadowRate::ParseSettings("ab", nullptr, &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Ab);
	EXPECT_EQ(s.rate, 2u);
	EXPECT_EQ(s.cascade, 2u);
	s = ShadowRate::ParseSettings("ab", "1", &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Ab);
	EXPECT_EQ(s.cascade, 1u);
	// The census skips nothing, whatever the cascade rate says.
	s = ShadowRate::ParseSettings("census", "4", &valid);
	EXPECT_TRUE(valid);
	EXPECT_EQ(s.mode, Mode::Census);
	EXPECT_EQ(s.rate, 1u);
	EXPECT_EQ(s.cascade, 1u);
	for (const char* bad: {"9", "-1", "2 ", " 2", "on", "AB", "10", "2x", "Census"}) {
		valid = true;
		s     = ShadowRate::ParseSettings(bad, nullptr, &valid);
		EXPECT_FALSE(valid) << bad;
		EXPECT_EQ(s.mode, Mode::Off) << bad;
	}
	for (const char* bad: {"0", "9", "x", "ab", "2 "}) {
		valid = true;
		s     = ShadowRate::ParseSettings("2", bad, &valid);
		EXPECT_FALSE(valid) << bad;
		EXPECT_EQ(s.mode, Mode::Off) << bad;
	}
	EXPECT_EQ(ShadowRate::ParseSettings("2", nullptr).mode, Mode::Fixed);
}

// Every pixel of `whole` outside the holes is in exactly one piece, and no pixel of a hole is.
void ExpectPiecesCoverTheRest(const ShadowRate::Rect&              whole,
                              const std::vector<ShadowRate::Rect>& holes,
                              const ShadowRate::Rect* pieces, uint32_t count) {
	const auto inside = [](const ShadowRate::Rect& r, int32_t x, int32_t y) {
		return x >= r.left && x < r.right && y >= r.top && y < r.bottom;
	};
	for (int32_t y = whole.top - 1; y <= whole.bottom; y++) {
		for (int32_t x = whole.left - 1; x <= whole.right; x++) {
			bool in_hole = false;
			for (const auto& hole: holes) {
				in_hole = in_hole || inside(hole, x, y);
			}
			uint32_t covered = 0;
			for (uint32_t i = 0; i < count; i++) {
				covered += inside(pieces[i], x, y) ? 1u : 0u;
			}
			const uint32_t expected = inside(whole, x, y) && !in_hole ? 1u : 0u;
			ASSERT_EQ(covered, expected) << "x=" << x << " y=" << y;
		}
	}
}

TEST(ShadowRate, SubtractLeavesDisjointPiecesThatCoverTheRest) {
	using Rect = ShadowRate::Rect;
	const Rect                              whole {0, 0, 32, 24};
	std::array<Rect, ShadowRate::MaxPieces> pieces;
	const std::vector<std::vector<Rect>>    cases = {
	    {},
	    {{0, 0, 8, 8}},
	    {{8, 8, 16, 16}},
	    {{0, 0, 32, 24}},
	    {{-4, -4, 40, 4}},                                  // reaches outside
	    {{0, 0, 8, 8}, {8, 0, 16, 8}, {24, 16, 32, 24}},    // tiles of a grid
	    {{4, 4, 12, 12}, {8, 8, 20, 20}},                   // overlapping holes
	    {{0, 0, 16, 16}, {16, 0, 32, 16}, {0, 16, 32, 24}}, // everything, in three tiles
	    {{40, 40, 50, 50}},                                 // outside
	    {{5, 5, 5, 9}},                                     // empty
	};
	for (const auto& holes: cases) {
		const uint32_t count =
		    ShadowRate::Subtract(whole, holes.data(), static_cast<uint32_t>(holes.size()),
		                         pieces.data(), ShadowRate::MaxPieces);
		ASSERT_NE(count, UINT32_MAX);
		ExpectPiecesCoverTheRest(whole, holes, pieces.data(), count);
	}
	// One hole in the middle needs four pieces.
	const Rect middle {8, 8, 16, 16};
	EXPECT_EQ(ShadowRate::Subtract(whole, &middle, 1, pieces.data(), 4), 4u);
	EXPECT_EQ(ShadowRate::Subtract(whole, &middle, 1, pieces.data(), 3), UINT32_MAX);
	EXPECT_EQ(ShadowRate::Subtract(whole, &middle, 1, pieces.data(), 0), UINT32_MAX);
	EXPECT_EQ(ShadowRate::Subtract({}, &middle, 1, pieces.data(), 4), 0u);
}

// The cache driven as the renderer drives it: the title's clear, then draws into rectangles.
struct ShadowFrames {
	ShadowRate::ViewCache  cache;
	uint32_t               rate    = 2;
	uint32_t               cascade = 2;
	ShadowRate::EpochStats last;

	// Whether the draw ran.
	bool Draw(const ShadowRate::Rect& rect, uint64_t key = 7, bool large = false) {
		if (auto* view = cache.SkipCandidate(rect, key); view != nullptr) {
			cache.NoteSkipped(*view);
			return false;
		}
		bool                                               moved = false;
		uint32_t                                           clear = 0;
		std::array<ShadowRate::Rect, ShadowRate::MaxViews> rects;
		EXPECT_NE(cache.NoteDraw(rect, key, large, &moved, rects.data(), &clear), nullptr);
		return true;
	}

	// One atlas frame with three draws per rectangle; per rectangle, whether its draws ran.
	std::vector<bool> Frame(const std::vector<ShadowRate::Rect>& rects, bool proof = true) {
		last = cache.BeginEpoch(rate, cascade, proof);
		std::vector<bool> ran;
		for (const auto& rect: rects) {
			bool all = true;
			bool any = false;
			for (uint32_t i = 0; i < 3; i++) {
				const bool r = Draw(rect);
				all          = all && r;
				any          = any || r;
			}
			EXPECT_EQ(all, any) << "a view's draws ran in part";
			ran.push_back(all);
		}
		return ran;
	}
};

constexpr ShadowRate::Rect SHADOW_A {0, 0, 64, 64};
constexpr ShadowRate::Rect SHADOW_B {64, 0, 128, 64};
constexpr ShadowRate::Rect SHADOW_C {128, 0, 192, 64};

TEST(ShadowRate, AViewIsSkippedOnlyWhenItIsNotDueAndWasRenderedBefore) {
	using Rect = ShadowRate::Rect;
	const std::vector<Rect> views {SHADOW_A, SHADOW_B};
	ShadowFrames            f;
	// The epoch in which the views appear and the HoldEpochs epochs after it are rendered in full.
	for (uint32_t i = 0; i < ShadowRate::HoldEpochs + 1; i++) {
		EXPECT_EQ(f.Frame(views), (std::vector<bool> {true, true})) << i;
		EXPECT_FALSE(f.cache.Skipping());
	}
	// Then each view is rendered every second epoch, and the two take turns.
	for (uint32_t i = 0; i < 6; i++) {
		const auto ran = f.Frame(views);
		const bool a   = f.cache.Epoch() % 2 == 0;
		EXPECT_EQ(ran, (std::vector<bool> {a, !a})) << f.cache.Epoch();
		EXPECT_TRUE(f.cache.Skipping());
	}
	// The counts of the epoch that just closed: one view rendered, one skipped, 3 draws each.
	(void)f.Frame(views);
	EXPECT_EQ(f.last.views, 2u);
	EXPECT_EQ(f.last.skipped_views, 1u);
	EXPECT_EQ(f.last.draws, 6u);
	EXPECT_EQ(f.last.skipped_draws, 3u);

	// A view the title did not draw in the previous epoch is rendered, due or not: its rectangle
	// was cleared, or holds content older than the rate allows.
	for (uint32_t i = 0; i < 4; i++) {
		(void)f.Frame({SHADOW_A});
		EXPECT_TRUE(f.Frame(views)[1]) << f.cache.Epoch();
	}

	// Rate 1 skips nothing; the large views have their own rate.
	ShadowFrames one;
	one.rate = one.cascade = 1;
	for (uint32_t i = 0; i < 8; i++) {
		EXPECT_EQ(one.Frame(views), (std::vector<bool> {true, true}));
	}
	ShadowFrames mixed;
	mixed.cascade        = 1;
	uint32_t small_skips = 0;
	for (uint32_t i = 0; i < 12; i++) {
		mixed.last   = mixed.cache.BeginEpoch(mixed.rate, mixed.cascade, true);
		small_skips += mixed.Draw(SHADOW_A, 7, false) ? 0u : 1u;
		EXPECT_TRUE(mixed.Draw(SHADOW_B, 7, true)) << i;
	}
	EXPECT_GE(small_skips, 4u);
	EXPECT_LE(small_skips, 5u);
}

TEST(ShadowRate, ThePhasesBalanceTheDrawsOfTheEpochs) {
	// Four views with 10, 1, 10 and 1 draws: by slot index the two heavy ones would share a phase.
	const std::array<ShadowRate::Rect, 4> rects {SHADOW_A, SHADOW_B, SHADOW_C,
	                                             ShadowRate::Rect {192, 0, 256, 64}};
	const std::array<uint32_t, 4>         draws {10, 1, 10, 1};
	ShadowFrames                          f;
	std::array<uint32_t, 2>               ran_by_parity {};
	for (uint32_t i = 0; i < 20; i++) {
		f.last = f.cache.BeginEpoch(2, 2, true);
		for (uint32_t v = 0; v < 4; v++) {
			for (uint32_t d = 0; d < draws[v]; d++) {
				const bool ran = f.Draw(rects[v]);
				if (i >= 10) {
					ran_by_parity[f.cache.Epoch() % 2] += ran ? 1u : 0u;
				}
			}
		}
	}
	// 22 draws arrive in every epoch and 11 of them run, whichever the epoch.
	EXPECT_EQ(ran_by_parity[0], 55u);
	EXPECT_EQ(ran_by_parity[1], 55u);

	// With a rate of their own, the large views are balanced among themselves.
	ShadowFrames g;
	g.rate    = 2;
	g.cascade = 3;
	std::array<uint32_t, 3> large_ran {};
	for (uint32_t i = 0; i < 40; i++) {
		g.last = g.cache.BeginEpoch(g.rate, g.cascade, true);
		(void)g.Draw(rects[3], 7, false);
		for (uint32_t v = 0; v < 3; v++) {
			const bool ran = g.Draw(rects[v], 7, true);
			if (i >= 10) {
				large_ran[g.cache.Epoch() % 3] += ran ? 1u : 0u;
			}
		}
	}
	EXPECT_EQ(large_ran[0], 10u);
	EXPECT_EQ(large_ran[1], 10u);
	EXPECT_EQ(large_ran[2], 10u);
}

TEST(ShadowRate, AtRateThreeNoViewIsOlderThanTwoEpochs) {
	const std::vector<ShadowRate::Rect> views {SHADOW_A, SHADOW_B, SHADOW_C};
	ShadowFrames                        f;
	f.rate = f.cascade = 3;
	std::array<uint64_t, 3> rendered {};
	std::array<uint32_t, 3> count {};
	for (uint32_t i = 0; i < 31; i++) {
		const auto ran = f.Frame(views);
		for (uint32_t v = 0; v < 3; v++) {
			if (ran[v]) {
				rendered[v] = f.cache.Epoch();
				count[v]   += i > ShadowRate::HoldEpochs ? 1u : 0u;
			}
			EXPECT_LE(f.cache.Epoch() - rendered[v], 2u) << "view " << v;
		}
		if (i > ShadowRate::HoldEpochs) {
			// The stagger: exactly one of the three is rendered in each epoch.
			EXPECT_EQ(static_cast<uint32_t>(ran[0]) + ran[1] + ran[2], 1u) << f.cache.Epoch();
		}
	}
	EXPECT_EQ(count[0], 9u);
	EXPECT_EQ(count[1], 9u);
	EXPECT_EQ(count[2], 9u);

	// A draw that runs in a view that keeps its content (unknown programs, an open query) leaves
	// the view incomplete: it is rendered in the next epoch although the stagger would skip it.
	ShadowFrames g;
	g.rate = g.cascade = 3;
	for (uint32_t i = 0; i < 12; i++) {
		(void)g.Frame(views);
	}
	g.last        = g.cache.BeginEpoch(3, 3, true);
	uint32_t kept = 3;
	for (uint32_t v = 0; v < 3; v++) {
		// The view that is skipped in this epoch and would be in the next one.
		if (g.cache.SkipCandidate(views[v], 7) != nullptr && (g.cache.Epoch() + 1 + v) % 3 != 0) {
			kept = v;
		}
	}
	ASSERT_LT(kept, 3u);
	bool                                               moved = false;
	uint32_t                                           clear = 0;
	std::array<ShadowRate::Rect, ShadowRate::MaxViews> rects;
	ASSERT_NE(g.cache.NoteDraw(views[kept], 7, false, &moved, rects.data(), &clear), nullptr);
	EXPECT_FALSE(moved);
	EXPECT_TRUE(g.Frame(views)[kept]);
}

TEST(ShadowRate, ALayoutChangeRendersEverythingForTheHold) {
	using Rect = ShadowRate::Rect;
	const std::vector<Rect>                 views {SHADOW_A, SHADOW_B};
	const Rect                              whole {0, 0, 256, 256};
	std::array<Rect, ShadowRate::MaxPieces> pieces;
	std::array<Rect, ShadowRate::MaxViews>  rects;
	bool                                    moved = false;
	uint32_t                                clear = 0;

	// Leaves the cache at the start of an epoch in which `skipped` keeps its content.
	const auto steady = [&](ShadowFrames& f, const Rect& skipped) {
		for (uint32_t i = 0; i < 8; i++) {
			(void)f.Frame(views);
		}
		for (uint32_t i = 0; i < 4; i++) {
			f.last = f.cache.BeginEpoch(2, 2, true);
			if (f.cache.SkipCandidate(skipped, 7) != nullptr) {
				return true;
			}
			for (const auto& rect: views) {
				(void)f.Draw(rect);
			}
		}
		return false;
	};

	// A rectangle that overlaps a view that keeps its content, after the clear spared that view:
	// the old view is removed and its rectangle is cleared before the new view's draw.
	ShadowFrames f;
	ASSERT_TRUE(steady(f, SHADOW_B));
	const int32_t count = f.cache.TakeClear(whole, pieces.data(), ShadowRate::MaxPieces);
	ASSERT_GT(count, 0);
	ExpectPiecesCoverTheRest(whole, {SHADOW_B}, pieces.data(), static_cast<uint32_t>(count));
	EXPECT_FALSE(f.cache.ClearPending());
	const Rect over_b {96, 32, 160, 96};
	ASSERT_NE(f.cache.NoteDraw(over_b, 7, false, &moved, rects.data(), &clear), nullptr);
	EXPECT_TRUE(moved);
	ASSERT_EQ(clear, 1u);
	EXPECT_EQ(rects[0], SHADOW_B);
	EXPECT_EQ(f.cache.Find(SHADOW_B), nullptr);
	EXPECT_FALSE(f.cache.Skipping());
	EXPECT_EQ(f.cache.Hold(), ShadowRate::HoldEpochs);
	// The first epochs after the change render everything; then skipping resumes.
	const std::vector<Rect> changed {SHADOW_A, over_b};
	for (uint32_t i = 0; i < ShadowRate::HoldEpochs; i++) {
		EXPECT_EQ(f.Frame(changed), (std::vector<bool> {true, true})) << i;
	}
	const auto after = f.Frame(changed);
	EXPECT_NE(after[0], after[1]);

	// The same before the clear was applied: the whole clear covers the old view, nothing extra.
	ShadowFrames g;
	ASSERT_TRUE(steady(g, SHADOW_B));
	EXPECT_TRUE(g.cache.ClearPending());
	ASSERT_NE(g.cache.NoteDraw(over_b, 7, false, &moved, rects.data(), &clear), nullptr);
	EXPECT_TRUE(moved);
	EXPECT_EQ(clear, 0u);
	EXPECT_EQ(g.cache.TakeClear(whole, pieces.data(), ShadowRate::MaxPieces), -1);

	// A new rectangle beside the known ones: the view that keeps its content in this epoch still
	// does (nothing touched it), and the next epochs are rendered in full.
	ShadowFrames h;
	ASSERT_TRUE(steady(h, SHADOW_B));
	ASSERT_NE(h.cache.NoteDraw(SHADOW_C, 7, false, &moved, rects.data(), &clear), nullptr);
	EXPECT_FALSE(moved);
	EXPECT_EQ(clear, 0u);
	EXPECT_EQ(h.cache.Hold(), ShadowRate::HoldEpochs);
	EXPECT_TRUE(h.cache.Skipping());
	EXPECT_NE(h.cache.SkipCandidate(SHADOW_B, 7), nullptr);
	EXPECT_FALSE(h.Draw(SHADOW_B));
	const std::vector<Rect> three {SHADOW_A, SHADOW_B, SHADOW_C};
	for (uint32_t i = 0; i < ShadowRate::HoldEpochs; i++) {
		EXPECT_EQ(h.Frame(three), (std::vector<bool> {true, true, true})) << i;
	}
	const auto     resumed = h.Frame(three);
	const uint32_t ran     = static_cast<uint32_t>(resumed[0]) + resumed[1] + resumed[2];
	EXPECT_TRUE(ran == 1 || ran == 2) << ran;

	// A view the title stops rendering: the HoldEpochs epochs after the one it is missing from
	// are rendered in full.
	ShadowFrames v;
	for (uint32_t i = 0; i < 8; i++) {
		(void)v.Frame(views);
	}
	(void)v.Frame({SHADOW_A});
	for (uint32_t i = 0; i < ShadowRate::HoldEpochs; i++) {
		EXPECT_EQ(v.Frame(views), (std::vector<bool> {true, true})) << i;
	}
	const auto back = v.Frame(views);
	EXPECT_NE(back[0], back[1]);

	// The same rectangle with another viewport or depth compare is not the view that was
	// rendered there: its draw is not skipped, and the view is rendered again in the next epoch.
	ShadowFrames k;
	ASSERT_TRUE(steady(k, SHADOW_B));
	EXPECT_EQ(k.cache.SkipCandidate(SHADOW_B, 8), nullptr);
	EXPECT_TRUE(k.Draw(SHADOW_B, 8));
	k.last = k.cache.BeginEpoch(2, 2, true);
	EXPECT_EQ(k.cache.SkipCandidate(SHADOW_B, 8), nullptr);
	EXPECT_EQ(k.cache.SkipCandidate(SHADOW_B, 7), nullptr);

	// More rectangles than slots in one epoch: the caller is told (and resets).
	ShadowFrames full;
	full.last = full.cache.BeginEpoch(2, 2, true);
	for (uint32_t i = 0; i < ShadowRate::MaxViews; i++) {
		const auto left = static_cast<int32_t>(i) * 8;
		ASSERT_NE(full.cache.NoteDraw({left, 0, left + 8, 8}, 7, false, &moved, rects.data(), &clear),
		          nullptr);
	}
	EXPECT_EQ(full.cache.NoteDraw({0, 100, 8, 108}, 7, false, &moved, rects.data(), &clear),
	          nullptr);
	// Two epochs later the views the title left give up their slots, the oldest first.
	full.last = full.cache.BeginEpoch(2, 2, true);
	ASSERT_NE(full.cache.NoteDraw({8, 0, 16, 8}, 7, false, &moved, rects.data(), &clear), nullptr);
	EXPECT_EQ(full.cache.NoteDraw({0, 100, 8, 108}, 7, false, &moved, rects.data(), &clear),
	          nullptr);
	full.last = full.cache.BeginEpoch(2, 2, true);
	ASSERT_NE(full.cache.NoteDraw({0, 100, 8, 108}, 7, false, &moved, rects.data(), &clear),
	          nullptr);
	EXPECT_FALSE(moved);
	EXPECT_NE(full.cache.Find({8, 0, 16, 8}), nullptr);
	EXPECT_NE(full.cache.Find({0, 100, 8, 108}), nullptr);
}

TEST(ShadowRate, APersistenceFailureRendersEverything) {
	using Rect = ShadowRate::Rect;
	const std::vector<Rect> views {SHADOW_A, SHADOW_B};
	ShadowFrames            f;
	for (uint32_t i = 0; i < 8; i++) {
		(void)f.Frame(views);
	}
	// The proof fails when the epoch begins: nothing is skipped in it or in the hold after it.
	EXPECT_EQ(f.Frame(views, false), (std::vector<bool> {true, true}));
	EXPECT_FALSE(f.cache.Skipping());
	EXPECT_EQ(f.cache.Hold(), ShadowRate::HoldEpochs);
	for (uint32_t i = 0; i < ShadowRate::HoldEpochs; i++) {
		EXPECT_EQ(f.Frame(views), (std::vector<bool> {true, true})) << i;
	}
	const auto resumed = f.Frame(views);
	EXPECT_NE(resumed[0], resumed[1]);

	// The proof fails in the middle of an epoch, after a draw of the skipped view was dropped.
	f.last           = f.cache.BeginEpoch(2, 2, true);
	const Rect& kept = f.cache.SkipCandidate(SHADOW_A, 7) != nullptr ? SHADOW_A : SHADOW_B;
	EXPECT_FALSE(f.Draw(kept));
	EXPECT_EQ(f.cache.Abort(), 1u); // one view misses draws in this epoch
	EXPECT_FALSE(f.cache.Skipping());
	EXPECT_TRUE(f.Draw(kept));
	EXPECT_EQ(f.cache.TakeClear({0, 0, 256, 256}, nullptr, 0), -1);
	for (uint32_t i = 0; i < ShadowRate::HoldEpochs; i++) {
		EXPECT_EQ(f.Frame(views), (std::vector<bool> {true, true})) << i;
	}
	// The incomplete view was rendered in full during the hold, so skipping resumes.
	const auto again = f.Frame(views);
	EXPECT_NE(again[0], again[1]);

	// A reset forgets the views: they come back as new ones, rendered.
	f.cache.Reset();
	EXPECT_EQ(f.cache.Find(SHADOW_A), nullptr);
	EXPECT_EQ(f.Frame(views), (std::vector<bool> {true, true}));

	// Clear rectangles that do not fit abort skipping and ask for the whole clear.
	ShadowFrames g;
	for (uint32_t i = 0; i < 8; i++) {
		(void)g.Frame(views);
	}
	g.last = g.cache.BeginEpoch(2, 2, true);
	ASSERT_TRUE(g.cache.Skipping());
	std::array<Rect, 1> one;
	EXPECT_EQ(g.cache.TakeClear({0, 0, 256, 256}, one.data(), 1), -1);
	EXPECT_FALSE(g.cache.Skipping());
	EXPECT_EQ(g.cache.Hold(), ShadowRate::HoldEpochs);
}

TEST(ShadowRate, AViewReachedByAnUnconfinedDrawIsRenderedUntilSuchDrawsStop) {
	using Rect = ShadowRate::Rect;
	EXPECT_EQ(ShadowRate::Expand({10, 12, 20, 24}, 1), (Rect {9, 11, 21, 25}));
	const std::vector<Rect> views {SHADOW_A, SHADOW_B};
	const auto skips = [&views](ShadowFrames& f, uint32_t frames, size_t view) {
		uint32_t count = 0;
		for (uint32_t i = 0; i < frames; i++) {
			count += f.Frame(views)[view] ? 0u : 1u;
		}
		return count;
	};
	ShadowFrames f;
	(void)skips(f, 8, 0);
	EXPECT_EQ(skips(f, 4, 0), 2u); // rate 2: A keeps its content in every other epoch

	// A draw that belongs to no view reaches A in every epoch. In the first one A may keep its
	// content (the draw runs over it); from the next on A is rendered, B keeps its rate.
	uint32_t b_skips = 0;
	for (uint32_t i = 0; i < 6; i++) {
		const auto ran = f.Frame(views);
		EXPECT_EQ(f.cache.Pin({32, 32, 60, 60}), ran[0] ? 0u : 1u) << i;
		EXPECT_TRUE(ran[0] || i == 0) << i;
		b_skips += ran[1] ? 0u : 1u;
		if (i > 0) {
			EXPECT_EQ(f.last.pinned_views, 1u) << i;
		}
	}
	EXPECT_EQ(b_skips, 3u);
	EXPECT_NE(f.cache.Find(SHADOW_A), nullptr); // such a draw removes no view
	// The epoch after the last such draw is still rendered, then A keeps its rate again.
	EXPECT_TRUE(f.Frame(views)[0]);
	EXPECT_EQ(f.last.pinned_views, 1u);
	EXPECT_EQ(skips(f, 4, 0), 2u);
	EXPECT_EQ(f.last.pinned_views, 0u);

	// It ran over content a view kept: that view is rendered in the next epoch whatever its
	// phase, and so is every other view under the draw.
	ShadowFrames g;
	(void)skips(g, 8, 0);
	while (g.Frame(views)[0]) {
	}
	EXPECT_EQ(g.cache.Pin({32, 32, 96, 96}), 1u);
	EXPECT_EQ(g.Frame(views), (std::vector<bool> {true, true}));
	EXPECT_EQ(g.last.pinned_views, 2u);
	// A draw that reaches no view changes nothing: both keep their rate from here on.
	EXPECT_EQ(g.cache.Pin({200, 200, 210, 210}), 0u);
	EXPECT_EQ(skips(g, 4, 0), 2u);
	EXPECT_EQ(skips(g, 4, 1), 2u);

	// A view that takes an unconfined draw of its own (a line strip with a larger scissor) in
	// every epoch: that draw is never dropped and from the second epoch on none of the view is.
	ShadowFrames h;
	(void)skips(h, 8, 0);
	b_skips = 0;
	for (uint32_t i = 0; i < 6; i++) {
		const auto ran = h.Frame(views);
		bool       moved = false;
		uint32_t   clear = 0;
		std::array<Rect, ShadowRate::MaxViews> rects;
		ASSERT_NE(h.cache.NoteDraw(SHADOW_A, 7, false, &moved, rects.data(), &clear, true),
		          nullptr);
		EXPECT_FALSE(moved);
		EXPECT_TRUE(ran[0] || i == 0) << i;
		b_skips += ran[1] ? 0u : 1u;
	}
	EXPECT_EQ(b_skips, 3u);
	EXPECT_TRUE(h.Frame(views)[0]);
	EXPECT_EQ(skips(h, 4, 0), 2u);
}

// ---- KYTY_AB_TRIAL (common/abTrial.h) ----

namespace AT = Common::AbTrial;

[[nodiscard]] uint64_t TrialBit(uint32_t bit) {
	return uint64_t {1} << bit;
}

TEST(AbTrial, FactorsAreBitsOrGroupsOfBitsAndNothingElse) {
	std::vector<uint64_t> factors;
	std::string           error;
	ASSERT_TRUE(AT::ParseFactors("35,56,39,40", &factors, &error)) << error;
	EXPECT_EQ(factors, (std::vector<uint64_t> {TrialBit(35), TrialBit(56), TrialBit(39), TrialBit(40)}));
	ASSERT_TRUE(AT::ParseFactors("35+56+39+40", &factors, &error)) << error;
	EXPECT_EQ(factors,
	          (std::vector<uint64_t> {TrialBit(35) | TrialBit(56) | TrialBit(39) | TrialBit(40)}));
	ASSERT_TRUE(AT::ParseFactors("35+56,39,40", &factors, &error)) << error;
	EXPECT_EQ(factors, (std::vector<uint64_t> {TrialBit(35) | TrialBit(56), TrialBit(39), TrialBit(40)}));
	EXPECT_EQ(AT::FormatFactors(factors), "35+56,39,40");
	ASSERT_TRUE(AT::ParseFactors("0", &factors, &error)) << error;
	EXPECT_EQ(factors, (std::vector<uint64_t> {TrialBit(0)}));
	ASSERT_TRUE(AT::ParseFactors("1,2,3,4,62", &factors, &error)) << error;
	EXPECT_EQ(factors.size(), 5u);
	ASSERT_TRUE(AT::ParseFactors("1+2+3+4+5+6+7+8", &factors, &error)) << error;
	EXPECT_EQ(factors.size(), 1u);
	for (const char* bad: {"", "63", "64", "35,35", "35+35", "35+56,56", "1,2,3,4,5,6",
	                       "1+2+3+4+5+6+7+8+9", "35,", ",35", "35+", "35++36", "35,,36", "a", "35 ,36",
	                       " 35", "-1", "35;36", "0x23"}) {
		error.clear();
		EXPECT_FALSE(AT::ParseFactors(bad, &factors, &error)) << '"' << bad << '"';
		EXPECT_FALSE(error.empty()) << '"' << bad << '"';
	}
	EXPECT_FALSE(AT::ParseFactors(nullptr, &factors, &error));
}

TEST(AbTrial, EveryRoundHoldsEachCombinationOnceAndNeighboursDiffer) {
	for (uint32_t count = 1; count <= AT::MAX_FACTORS; count++) {
		std::vector<uint64_t> factors;
		for (uint32_t i = 0; i < count; i++) {
			factors.push_back(TrialBit(30 + i));
		}
		for (const uint64_t seed: {uint64_t {0}, uint64_t {1}, uint64_t {2}, uint64_t {7},
		                           uint64_t {20261224}, ~uint64_t {0}}) {
			AT::Schedule schedule(factors, seed);
			const auto   size = schedule.Combinations();
			ASSERT_EQ(size, 1u << count);
			ASSERT_EQ(schedule.Factors(), count);
			uint32_t previous = UINT32_MAX;
			for (int round = 0; round < 300; round++) {
				uint32_t seen = 0;
				for (uint32_t i = 0; i < size; i++) {
					const auto combo = schedule.Next();
					ASSERT_LT(combo, size);
					ASSERT_EQ(seen >> combo & 1u, 0u)
					    << "factors " << count << " seed " << seed << " round " << round;
					seen |= 1u << combo;
					ASSERT_NE(combo, previous)
					    << "factors " << count << " seed " << seed << " round " << round;
					previous = combo;
				}
				ASSERT_EQ(seen, size == 32 ? ~uint32_t {0} : (1u << size) - 1u);
			}
		}
	}
}

TEST(AbTrial, TheSeedFixesTheOrderAndTheRoundsAreShuffled) {
	const std::vector<uint64_t> factors {TrialBit(35), TrialBit(39), TrialBit(40)};
	const auto                  run = [&](uint64_t seed) {
        AT::Schedule          schedule(factors, seed);
        std::vector<uint32_t> order;
        for (int i = 0; i < 8 * 200; i++) {
            order.push_back(schedule.Next());
        }
        return order;
	};
	const auto one = run(1);
	EXPECT_EQ(one, run(1));
	EXPECT_NE(one, run(2));
	EXPECT_NE(one, run(0));
	// Not one order repeated: the rounds differ, and every combination leads some round and
	// stands at every place of some round.
	std::array<std::array<uint32_t, 8>, 8> at {};
	uint32_t                               distinct_from_first = 0;
	for (int round = 0; round < 200; round++) {
		bool same = true;
		for (uint32_t i = 0; i < 8; i++) {
			at[i][one[static_cast<size_t>(round) * 8 + i]]++;
			same = same && one[static_cast<size_t>(round) * 8 + i] == one[i];
		}
		distinct_from_first += same ? 0 : 1;
	}
	EXPECT_GT(distinct_from_first, 150u);
	for (uint32_t place = 0; place < 8; place++) {
		for (uint32_t combo = 0; combo < 8; combo++) {
			// 200 rounds, 8 combinations: 25 expected at each place.
			EXPECT_GT(at[place][combo], 5u) << "place " << place << " combination " << combo;
			EXPECT_LT(at[place][combo], 60u) << "place " << place << " combination " << combo;
		}
	}
}

TEST(AbTrial, OnlyTheTrialBitsChangeAndAGroupSwitchesTogether) {
	const uint64_t              group = TrialBit(35) | TrialBit(56);
	const std::vector<uint64_t> factors {group, TrialBit(39), TrialBit(40)};
	const uint64_t              trial = group | TrialBit(39) | TrialBit(40);
	for (const uint64_t initial: {Common::AbSwitch::DEFAULT_MASK, uint64_t {0}, ~Common::AbSwitch::UNSET,
	                              uint64_t {0x5ed2f83799fbefcf}, trial, ~trial & ~Common::AbSwitch::UNSET}) {
		AT::Schedule schedule(factors, 5);
		ASSERT_EQ(schedule.TrialBits(), trial);
		uint64_t mask = initial;
		for (int block = 0; block < 400; block++) {
			const auto combo = schedule.Next();
			mask             = schedule.Apply(mask, combo);
			// Every other bit survives, whatever came before.
			ASSERT_EQ(mask & ~trial, initial & ~trial);
			// Each factor is entirely set or entirely clear, as its bit of the combination says.
			ASSERT_EQ((mask & group) == group, (combo & 1u) != 0);
			ASSERT_EQ((mask & group) == 0, (combo & 1u) == 0);
			ASSERT_EQ((mask & TrialBit(39)) != 0, (combo & 2u) != 0);
			ASSERT_EQ((mask & TrialBit(40)) != 0, (combo & 4u) != 0);
			ASSERT_EQ(mask & trial, schedule.ComboBits(combo));
			ASSERT_EQ(mask & Common::AbSwitch::UNSET, initial & Common::AbSwitch::UNSET);
		}
	}
}

TEST(AbTrial, TheEnvironmentGivesDefaultsRangesAndTheFile) {
	std::map<std::string, std::string> variables;
	const auto                         env = [&](const char* name) -> const char* {
        const auto found = variables.find(name);
        return found != variables.end() ? found->second.c_str() : nullptr;
	};
	AT::Config  config;
	std::string error;
	EXPECT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Unset);
	variables["KYTY_AB_TRIAL"] = "";
	EXPECT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Unset);
	// No file: off, with a reason to print.
	variables["KYTY_AB_TRIAL"] = "35+56,39,40";
	EXPECT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Invalid);
	EXPECT_NE(error.find("KYTY_AB_TRIAL_OUT"), std::string::npos) << error;
	// The perf CSV names the file and turns the counters on itself.
	variables["KYTY_PERF_CSV"] = "D:\\run\\perf.csv";
	ASSERT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Ok) << error;
	EXPECT_EQ(config.out, "D:\\run\\perf.csv.trial.csv");
	EXPECT_EQ(config.flips, 32u);
	EXPECT_EQ(config.skip, 3u);
	EXPECT_EQ(config.seed, 1u);
	EXPECT_EQ(config.flush, 1u); // Every row reaches the file: the harness ends the emulator.
	EXPECT_EQ(config.factors.size(), 3u);
	EXPECT_FALSE(config.enable_counters);
	variables["KYTY_AB_TRIAL_OUT"] = "D:\\run\\trial.csv";
	ASSERT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Ok) << error;
	EXPECT_EQ(config.out, "D:\\run\\trial.csv");
	EXPECT_FALSE(config.enable_counters);
	variables.erase("KYTY_PERF_CSV");
	ASSERT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Ok) << error;
	EXPECT_TRUE(config.enable_counters);
	variables["KYTY_AB_TRIAL_FLIPS"] = "48";
	variables["KYTY_AB_TRIAL_SKIP"]  = "5";
	variables["KYTY_AB_TRIAL_SEED"]  = "20261224";
	ASSERT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Ok) << error;
	EXPECT_EQ(config.flips, 48u);
	EXPECT_EQ(config.skip, 5u);
	EXPECT_EQ(config.seed, 20261224u);
	const auto with = [&](const char* name, const char* value) {
		auto saved      = variables;
		variables[name] = value;
		const auto read = AT::ReadConfig(env, &config, &error);
		variables       = saved;
		return read;
	};
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLIPS", "5"), AT::Read::Invalid); // skip 5 is not below it
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLIPS", "6"), AT::Read::Ok);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLIPS", "4096"), AT::Read::Ok);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLIPS", "4097"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLIPS", "many"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_SKIP", "48"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_SKIP", "47"), AT::Read::Ok);
	EXPECT_EQ(with("KYTY_AB_TRIAL_SKIP", "0"), AT::Read::Ok);
	EXPECT_EQ(with("KYTY_AB_TRIAL_SKIP", "-1"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_SEED", "x"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLUSH", "0"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLUSH", "4097"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLUSH", "rows"), AT::Read::Invalid);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLUSH", "4096"), AT::Read::Ok);
	EXPECT_EQ(with("KYTY_AB_TRIAL_FLUSH", "64"), AT::Read::Ok);
	EXPECT_EQ(config.flush, 64u);
	EXPECT_EQ(with("KYTY_AB_TRIAL", "35,63"), AT::Read::Invalid);
	variables["KYTY_AB_TRIAL_SKIP"] = "0";
	variables["KYTY_AB_TRIAL_FLIPS"] = "3";
	EXPECT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Invalid);
	variables["KYTY_AB_TRIAL_FLIPS"] = "4";
	EXPECT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Ok) << error;
}

// The trial itself, without a GPU: flips from this thread, the rows read back.
TEST(AbTrial, FinishedBlocksGetRowsAndTheMaskFollowsTheSchedule) {
	const auto     path    = std::filesystem::temp_directory_path() / "kyty_ab_trial_test.csv";
	const uint64_t initial = Common::AbSwitch::Mask();
	const bool     counters_were_on = Common::DebugCounters::Enabled();
	AT::Config     config;
	config.factors         = {TrialBit(35) | TrialBit(56), TrialBit(39)};
	config.flips           = 4;
	config.skip            = 1;
	config.seed            = 3;
	config.out             = path.string();
	config.enable_counters = true;
	const uint64_t trial   = TrialBit(35) | TrialBit(56) | TrialBit(39);
	std::string    error;
	ASSERT_FALSE(AT::Active());
	ASSERT_TRUE(AT::Start(config, &error)) << error;
	EXPECT_TRUE(AT::Active());
	EXPECT_TRUE(Common::DebugCounters::Enabled());
	EXPECT_FALSE(AT::Start(config, &error)); // One trial at a time.
	EXPECT_EQ(AT::Current().flips, 4u);
	AT::Schedule replay(config.factors, config.seed);
	constexpr int blocks = 8; // Two rounds of four combinations.
	uint32_t      combo  = 0;
	for (int flip = 0; flip < blocks * 4 + 1; flip++) {
		// A frame: counted work of this thread, visible in the row as draws and upload bytes.
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws, 10);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, 4096);
		AT::OnFlip();
		if (flip % 4 == 0) {
			combo = replay.Next();
		}
		// From a block's first flip on the mask has its combination; every other bit is as it was.
		ASSERT_EQ(Common::AbSwitch::Mask(), replay.Apply(initial, combo)) << "flip " << flip;
		ASSERT_EQ(Common::AbSwitch::Mask() & ~trial, initial & ~trial);
	}
	EXPECT_EQ(AT::Rows(), static_cast<uint64_t>(blocks));
	AT::Stop();
	EXPECT_FALSE(AT::Active());
	EXPECT_TRUE(AT::Current().factors.empty());
	Common::AbSwitch::g_mask.store(initial, std::memory_order_relaxed);
	Common::DebugCounters::SetEnabled(counters_were_on);

	std::ifstream file(path);
	std::string   line;
	ASSERT_TRUE(static_cast<bool>(std::getline(file, line)));
	EXPECT_EQ(line, "block,unix_ms,mask,combo,flips,wall_ns,cp_cycle_ns,draws,dispatches,gpu_waits,"
	                "gpu_wait_ns,upload_bytes");
	EXPECT_EQ(line, AT::CSV_HEADER);
	AT::Schedule expected(config.factors, config.seed);
	int          rows = 0;
	while (std::getline(file, line)) {
		std::vector<uint64_t> fields;
		std::stringstream     stream(line);
		for (std::string field; std::getline(stream, field, ',');) {
			fields.push_back(std::stoull(field));
		}
		ASSERT_EQ(fields.size(), 12u) << line;
		const auto scheduled = expected.Next();
		EXPECT_EQ(fields[0], static_cast<uint64_t>(rows)) << line;
		EXPECT_GT(fields[1], 1700000000000ull) << line; // unix_ms
		EXPECT_EQ(fields[2], expected.Apply(initial, scheduled)) << line;
		EXPECT_EQ(fields[3], scheduled) << line;
		EXPECT_EQ(fields[4], 3u) << line; // flips - skip
		EXPECT_GT(fields[5], 0u) << line; // wall_ns
		EXPECT_LE(fields[6], fields[5] * 2 + 1000000) << line; // this thread's cycles, as ns
		EXPECT_EQ(fields[7], 30u) << line;                     // three counted flips of 10 draws
		EXPECT_EQ(fields[8], 0u) << line;
		EXPECT_EQ(fields[11], 3u * 4096u) << line;
		rows++;
	}
	EXPECT_EQ(rows, blocks);
	file.close();
	std::error_code ignored;
	std::filesystem::remove(path, ignored);
}

// Five factors, no skipped flip, more than 64 blocks: the rows reach the file every 64 rows (and
// with Flush and Stop), so a process ended from outside loses at most the rows since then.
TEST(AbTrial, TheFileGetsTheRowsEverySixtyFourBlocksAndAtAFlush) {
	const auto     path    = std::filesystem::temp_directory_path() / "kyty_ab_trial_flush_test.csv";
	const uint64_t initial = Common::AbSwitch::Mask();
	const bool     counters_were_on = Common::DebugCounters::Enabled();
	AT::Config     config;
	config.factors         = {TrialBit(35), TrialBit(56), TrialBit(39), TrialBit(40), TrialBit(53)};
	config.flips           = 4;
	config.skip            = 0;
	config.seed            = 11;
	config.flush           = 64; // KYTY_AB_TRIAL_FLUSH=64: the buffered variant.
	config.out             = path.string();
	config.enable_counters = true;
	std::string error;
	ASSERT_TRUE(AT::Start(config, &error)) << error;
	// The lines of the file as another process would read it now.
	const auto lines_on_disk = [&] {
		std::ifstream file(path);
		int           lines = 0;
		for (std::string line; std::getline(file, line);) {
			lines++;
		}
		return lines;
	};
	EXPECT_EQ(lines_on_disk(), 1); // The header is there from the start.
	AT::Schedule replay(config.factors, config.seed);
	uint32_t     combo = 0;
	const auto   block = [&] {
        for (int flip = 0; flip < 4; flip++) {
            AT::OnFlip();
            if (flip == 0) {
                combo = replay.Next();
            }
            ASSERT_EQ(Common::AbSwitch::Mask(), replay.Apply(initial, combo));
            Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws, 10);
        }
	};
	// Block b's row is written at the first flip of block b + 1.
	for (int b = 0; b < 64; b++) {
		block();
	}
	EXPECT_EQ(AT::Rows(), 63u);
	EXPECT_EQ(lines_on_disk(), 1); // 63 rows are still in the buffer.
	block();
	EXPECT_EQ(AT::Rows(), 64u);
	EXPECT_EQ(lines_on_disk(), 65);
	for (int b = 0; b < 6; b++) {
		block();
	}
	EXPECT_EQ(AT::Rows(), 70u);
	EXPECT_EQ(lines_on_disk(), 65);
	AT::Flush();
	EXPECT_EQ(lines_on_disk(), 71);
	block();
	AT::Stop();
	Common::AbSwitch::g_mask.store(initial, std::memory_order_relaxed);
	Common::DebugCounters::SetEnabled(counters_were_on);

	std::ifstream file(path);
	std::string   line;
	ASSERT_TRUE(static_cast<bool>(std::getline(file, line)));
	AT::Schedule expected(config.factors, config.seed);
	int          rows = 0;
	uint32_t     seen = 0;
	while (std::getline(file, line)) {
		std::vector<uint64_t> fields;
		std::stringstream     stream(line);
		for (std::string field; std::getline(stream, field, ',');) {
			fields.push_back(std::stoull(field));
		}
		ASSERT_EQ(fields.size(), 12u) << line;
		const auto scheduled = expected.Next();
		EXPECT_EQ(fields[0], static_cast<uint64_t>(rows)) << line;
		EXPECT_EQ(fields[2], expected.Apply(initial, scheduled)) << line;
		EXPECT_EQ(fields[3], scheduled) << line;
		EXPECT_EQ(fields[4], 4u) << line;  // No flip is skipped.
		EXPECT_EQ(fields[7], 40u) << line; // Four counted flips of 10 draws.
		if (rows < 64) {
			// Two rounds of 32: every combination twice.
			seen ^= 1u << scheduled;
			if (rows == 31) {
				EXPECT_EQ(seen, ~uint32_t {0});
			}
		}
		rows++;
	}
	EXPECT_EQ(seen, 0u);
	EXPECT_EQ(rows, 71);
	file.close();
	std::error_code ignored;
	std::filesystem::remove(path, ignored);
}

// KYTY_AB_TRIAL_FLUSH unset: the harness ends the emulator from outside, so a row must be in the
// file as soon as its block has ended.
TEST(AbTrial, ByDefaultEveryRowIsInTheFileWhenItsBlockHasEnded) {
	const auto     path    = std::filesystem::temp_directory_path() / "kyty_ab_trial_row_test.csv";
	const uint64_t initial = Common::AbSwitch::Mask();
	const bool     counters_were_on              = Common::DebugCounters::Enabled();
	std::map<std::string, std::string> variables = {{"KYTY_AB_TRIAL", "39,40"},
	                                                {"KYTY_AB_TRIAL_FLIPS", "4"},
	                                                {"KYTY_AB_TRIAL_SKIP", "1"},
	                                                {"KYTY_AB_TRIAL_OUT", path.string()}};
	const auto                         env       = [&](const char* name) -> const char* {
        const auto found = variables.find(name);
        return found != variables.end() ? found->second.c_str() : nullptr;
	};
	AT::Config  config;
	std::string error;
	ASSERT_EQ(AT::ReadConfig(env, &config, &error), AT::Read::Ok) << error;
	ASSERT_EQ(config.flush, 1u);
	ASSERT_TRUE(AT::Start(config, &error)) << error;
	const auto rows_on_disk = [&] {
		std::ifstream file(path);
		std::string   last;
		int           lines = 0;
		for (std::string line; std::getline(file, line);) {
			last = line;
			lines++;
		}
		// A whole row: twelve fields.
		EXPECT_EQ(std::count(last.begin(), last.end(), ','), 11) << last;
		return lines - 1;
	};
	EXPECT_EQ(rows_on_disk(), 0);
	for (int block = 0; block < 70; block++) {
		for (int flip = 0; flip < 4; flip++) {
			AT::OnFlip();
			// Block b's row is written at the first flip of block b + 1, and is on disk then.
			ASSERT_EQ(rows_on_disk(), block) << "block " << block << " flip " << flip;
		}
	}
	EXPECT_EQ(AT::Rows(), 69u);
	AT::Stop();
	EXPECT_EQ(rows_on_disk(), 69);
	Common::AbSwitch::g_mask.store(initial, std::memory_order_relaxed);
	Common::DebugCounters::SetEnabled(counters_were_on);
	std::error_code ignored;
	std::filesystem::remove(path, ignored);
}

// ---- KYTY_SAMPLE_FRAMES draw classes (common/threadSampler.h) ----

namespace VG = Common::VblankGrid;

static_assert(VG::Divisor(240, 120) == 2 && VG::Divisor(360, 120) == 3 &&
              VG::Divisor(480, 120) == 4);
static_assert(VG::Divisor(300, 120) == 2 && VG::Divisor(120, 120) == 1 &&
              VG::Divisor(60, 120) == 1);
static_assert(VG::Divisor(480, 240) == 2 && VG::Divisor(480, 360) == 1 &&
              VG::Divisor(240, 60) == 4);
static_assert(VG::Divisor(9999, 120) == 4 && VG::Divisor(240, 0) == 1 && VG::Divisor(0, 120) == 1);

// KYTY_VBLANK_FLIP0=<Hz>[,ab][,events] and KYTY_FLIP_ON_READY=1|ab.
TEST(VblankGrid, TheSwitchValuesAreAFrequencyWithOptionsOrNothing) {
	for (const char* off: {static_cast<const char*>(nullptr), "", "0"}) {
		const auto value = VG::ParseFlip0(off);
		EXPECT_TRUE(value.hz == 0 && !value.bad && !value.ab && !value.events);
	}
	const auto fixed = VG::ParseFlip0("240");
	EXPECT_TRUE(fixed.hz == 240 && !fixed.ab && !fixed.events && !fixed.bad);
	const auto ab = VG::ParseFlip0("240,ab");
	EXPECT_TRUE(ab.hz == 240 && ab.ab && !ab.events && !ab.bad);
	const auto events = VG::ParseFlip0("480,events");
	EXPECT_TRUE(events.hz == 480 && !events.ab && events.events && !events.bad);
	for (const char* both: {"360,ab,events", "360,events,ab"}) {
		const auto value = VG::ParseFlip0(both);
		EXPECT_TRUE(value.hz == 360 && value.ab && value.events && !value.bad) << both;
	}
	// Clamped like the vblank frequency, up to 480.
	EXPECT_EQ(VG::ParseFlip0("1000").hz, 480u);
	EXPECT_EQ(VG::ParseFlip0("481,ab").hz, 480u);
	EXPECT_EQ(VG::ParseFlip0("10").hz, 30u);
	for (const char* bad: {"ab", "fast", "240,", "240,abc", "240 ab", "-240", "+240", " 240",
	                       "240,ab,", "240;ab", "240,event", "240,eventsx", ",ab", "0x1e0"}) {
		const auto value = VG::ParseFlip0(bad);
		EXPECT_TRUE(value.bad && value.hz == 0 && !value.ab && !value.events) << bad;
	}

	EXPECT_EQ(VG::ParseOnReady(nullptr), VG::OnReady::Off);
	EXPECT_EQ(VG::ParseOnReady(""), VG::OnReady::Off);
	EXPECT_EQ(VG::ParseOnReady("0"), VG::OnReady::Off);
	EXPECT_EQ(VG::ParseOnReady("1"), VG::OnReady::On);
	EXPECT_EQ(VG::ParseOnReady("ab"), VG::OnReady::Ab);
	for (const char* bad: {"2", "on", "AB", "1 ", "ab,1"}) {
		EXPECT_EQ(VG::ParseOnReady(bad), VG::OnReady::Bad) << bad;
	}
}

// KYTY_FLIP_EVENT_EARLY=1|ab[,<flips>].
TEST(VblankGrid, TheEarlyEventValueIsOnOrByTheBitWithAnOptionalNumberOfFlips) {
	for (const char* off: {static_cast<const char*>(nullptr), "", "0"}) {
		const auto value = VG::ParseEarlyEvent(off);
		EXPECT_TRUE(!value.on && !value.ab && !value.bad && value.flips == VG::EARLY_FLIPS_DEFAULT);
	}
	const auto fixed = VG::ParseEarlyEvent("1");
	EXPECT_TRUE(fixed.on && !fixed.ab && !fixed.bad && fixed.flips == 2);
	const auto ab = VG::ParseEarlyEvent("ab");
	EXPECT_TRUE(ab.on && ab.ab && !ab.bad && ab.flips == 2);
	for (uint32_t flips = 1; flips <= VG::EARLY_FLIPS_MAX; flips++) {
		const std::string digit = std::to_string(flips);
		const auto        one   = VG::ParseEarlyEvent(("1," + digit).c_str());
		EXPECT_TRUE(one.on && !one.ab && !one.bad && one.flips == flips) << digit;
		const auto bit = VG::ParseEarlyEvent(("ab," + digit).c_str());
		EXPECT_TRUE(bit.on && bit.ab && !bit.bad && bit.flips == flips) << digit;
	}
	for (const char* bad: {"2", "on", "AB", "1 ", "1,", "1,0", "1,5", "1,22", "1,2,ab", "ab,",
	                       "ab,0", "ab,9", "abc", "1ab", "a", ",2", "0,2", "-1", "1;2"}) {
		const auto value = VG::ParseEarlyEvent(bad);
		EXPECT_TRUE(value.bad && !value.on && !value.ab) << bad;
	}
	EXPECT_EQ(VG::EARLY_AB_BIT, 15u);
	EXPECT_TRUE(Common::AbSwitch::DEFAULT_MASK >> VG::EARLY_AB_BIT & 1u);
}

// The two rules of KYTY_FLIP_EVENT_EARLY on a model of one port's queue (requests in the order
// they were made, presented from the front): through every change of the switch and of the
// source of the flips, each flip is told once, the flips are told in the order they were
// requested, which is the order they are presented in, and while the switch acts no request is
// accepted beyond the allowed number in flight.
TEST(VblankGrid, EarlyEventsKeepTheOrderOfTheRequestsAndBoundTheFlipsInFlight) {
	struct Request {
		uint64_t id;
		bool     told;
	};
	for (uint32_t flips = 1; flips <= VG::EARLY_FLIPS_MAX; flips++) {
		std::deque<Request>   queue;
		std::vector<uint64_t> tells;
		std::vector<uint64_t> presents;
		uint64_t              next_id     = 1;
		uint64_t              random      = 0x9e3779b97f4a7c15ull + flips;
		uint64_t              early_tells = 0;
		uint64_t              refused     = 0;
		uint64_t              held        = 0;
		bool                  active      = false;
		const auto            next_random = [&random] {
            random ^= random << 13u;
            random ^= random >> 7u;
            random ^= random << 17u;
            return random;
		};
		const auto present = [&] {
			if (queue.empty()) {
				return;
			}
			if (!queue.front().told) {
				tells.push_back(queue.front().id); // Told at the present, as without the switch.
			}
			presents.push_back(queue.front().id);
			queue.pop_front();
		};
		for (int step = 0; step < 20000; step++) {
			const auto roll = next_random() % 100;
			if (roll < 3) {
				active = !active; // The switch's bit, or the flip rate leaving or reaching 0.
			} else if (roll < 45) {
				present();
			} else {
				const bool gpu_eop = next_random() % 8 != 0; // Now and then a CPU flip.
				// The command processor waits at the flip packet of an end-of-pipe flip.
				if (active && gpu_eop &&
				    !VG::EarlySlotFree(static_cast<uint32_t>(queue.size()), flips)) {
					refused++;
					continue;
				}
				const auto untold = static_cast<uint32_t>(std::count_if(
				    queue.begin(), queue.end(), [](const Request& r) { return !r.told; }));
				const bool told   = VG::EarlyTellAtRequest(active, gpu_eop, false, untold);
				queue.push_back({next_id++, told});
				if (told) {
					tells.push_back(queue.back().id);
					early_tells++;
					// The bound: this flip included, no more than `flips` in flight.
					ASSERT_LE(queue.size(), flips) << "step " << step;
				} else if (active && gpu_eop) {
					held++;
				}
			}
		}
		while (!queue.empty()) {
			present();
		}
		ASSERT_EQ(tells.size(), next_id - 1);
		ASSERT_EQ(presents.size(), next_id - 1);
		for (uint64_t i = 0; i < tells.size(); i++) {
			ASSERT_EQ(tells[i], i + 1) << "flips " << flips; // Once each, in request order,
			ASSERT_EQ(presents[i], i + 1);                   // which is the order of the presents.
		}
		// The model reached each of its cases (the more flips are allowed in flight, the longer
		// the queue the switch finds when it comes back on, and the fewer requests it tells early).
		EXPECT_GT(early_tells, 300u) << flips;
		EXPECT_GT(refused, 100u) << flips;
		if (flips == 1) {
			EXPECT_EQ(held, 0u); // A request is accepted only into an empty queue.
		} else {
			EXPECT_GT(held, 10u) << flips;
		}
	}
	// The rule's inputs one at a time.
	EXPECT_TRUE(VG::EarlyTellAtRequest(true, true, false, 0));
	EXPECT_FALSE(VG::EarlyTellAtRequest(false, true, false, 0)); // Off, bit clear or a flip rate.
	EXPECT_FALSE(VG::EarlyTellAtRequest(true, false, false, 0)); // VideoOutSubmitFlip.
	EXPECT_FALSE(VG::EarlyTellAtRequest(true, true, true, 0));   // Flip master or slaves.
	EXPECT_FALSE(VG::EarlyTellAtRequest(true, true, false, 1));  // An older flip still untold.
	EXPECT_TRUE(VG::EarlySlotFree(0, 1) && !VG::EarlySlotFree(1, 1));
	EXPECT_TRUE(VG::EarlySlotFree(1, 2) && !VG::EarlySlotFree(2, 2) && !VG::EarlySlotFree(3, 2));
}

// The tick period selection with both switches unset: what the present thread always did.
TEST(VblankGrid, WithoutADivisorEveryTickIsAVblankOnePeriodLater) {
	using namespace std::chrono_literals;
	VG::Grid grid;
	for (int i = 0; i < 400; i++) {
		// Also when the period changes from tick to tick (KYTY_VBLANK_ALT).
		const std::chrono::nanoseconds period = 1'000'000'000ns / (i % 7 == 3 ? 240 : 120);
		const auto                     tick   = grid.Next(period, 1);
		ASSERT_TRUE(tick.vblank) << i;
		ASSERT_EQ(tick.wait, period) << i;
	}
}

TEST(VblankGrid, AVblankPeriodIsDividedIntoEqualPartsThatAddUpToIt) {
	using namespace std::chrono_literals;
	for (const int hz: {60, 120, 240}) {
		const std::chrono::nanoseconds period = 1'000'000'000ns / hz;
		for (uint32_t divisor = 1; divisor <= 8; divisor++) {
			VG::Grid grid;
			for (int vblank = 0; vblank < 20; vblank++) {
				std::chrono::nanoseconds sum {};
				uint32_t                 ticks = 0;
				VG::Tick                 tick {};
				do {
					tick = grid.Next(period, divisor);
					sum += tick.wait;
					ticks++;
					ASSERT_GE(tick.wait, period / divisor);
					ASSERT_LE(tick.wait, period / divisor + std::chrono::nanoseconds(divisor));
				} while (!tick.vblank);
				// Exactly the period, to the nanosecond, and divisor - 1 ticks without a vblank.
				ASSERT_EQ(sum, period) << hz << " Hz / " << divisor;
				ASSERT_EQ(ticks, divisor) << hz << " Hz / " << divisor;
			}
		}
	}
}

// The transition between flip rates (and a carrier bit that changes): the divisor changes inside a
// vblank period and the vblank ticks stay one period apart, none added, none late.
TEST(VblankGrid, TheVblankTicksKeepTheirTimesWhenTheDivisorChangesInsideAPeriod) {
	using namespace std::chrono_literals;
	const std::chrono::nanoseconds period = 1'000'000'000ns / 120;
	// The flip rate leaves 0 after one, two or three of four parts: the next tick is the vblank,
	// at the end of the period that began divided.
	for (int parts = 1; parts <= 3; parts++) {
		VG::Grid                 grid;
		std::chrono::nanoseconds elapsed {};
		for (int i = 0; i < parts; i++) {
			const auto fine = grid.Next(period, 4);
			ASSERT_FALSE(fine.vblank);
			elapsed += fine.wait;
		}
		const auto last = grid.Next(period, 1);
		EXPECT_TRUE(last.vblank) << parts;
		EXPECT_EQ(elapsed + last.wait, period) << parts;
		// And the period after it is whole again.
		const auto whole = grid.Next(period, 1);
		EXPECT_TRUE(whole.vblank && whole.wait == period) << parts;
	}
	// The flip rate becomes 0: with divisor 1 the next tick is always the vblank, so the division
	// starts with a vblank tick.
	{
		VG::Grid grid;
		EXPECT_TRUE(grid.Next(period, 1).vblank);
		const auto first = grid.Next(period, 4);
		EXPECT_TRUE(!first.vblank && first.wait == period / 4);
	}
	// A finer division in the middle acts on the rest of the period.
	{
		VG::Grid   grid;
		const auto half = grid.Next(period, 2);
		const auto a    = grid.Next(period, 4);
		const auto b    = grid.Next(period, 4);
		EXPECT_TRUE(!half.vblank && !a.vblank && b.vblank);
		EXPECT_EQ(half.wait + a.wait + b.wait, period);
	}
	// Any sequence of divisors: every vblank tick is exactly one period after the last, no wait
	// is empty or longer than a period, and no part is shorter than half the finest part.
	VG::Grid                 grid;
	uint64_t                 random = 0x9e3779b97f4a7c15ull;
	std::chrono::nanoseconds since {};
	uint64_t                 vblanks = 0;
	uint32_t                 divisor = 1;
	for (int i = 0; i < 200000; i++) {
		random ^= random << 13u;
		random ^= random >> 7u;
		random ^= random << 17u;
		// Runs of one divisor, as a flip rate phase or a trial block has them, and single changes.
		if (random % 5 == 0) {
			divisor = 1 + static_cast<uint32_t>((random >> 8u) % 8);
		}
		const auto tick = grid.Next(period, divisor);
		ASSERT_GT(tick.wait, period / 16 - 1ns) << i;
		ASSERT_LE(tick.wait, period) << i;
		since += tick.wait;
		if (tick.vblank) {
			ASSERT_EQ(since, period) << i;
			since = {};
			vblanks++;
		}
	}
	EXPECT_GT(vblanks, 20000u);
}

TEST(VblankGrid, AShorterVblankPeriodCutsTheWaitAndNoWaitExceedsThePeriodInForce) {
	using namespace std::chrono_literals;
	const std::chrono::nanoseconds p120 = 1'000'000'000ns / 120;
	const std::chrono::nanoseconds p240 = 1'000'000'000ns / 240;
	// KYTY_VBLANK_ALT 120 -> 240 in the middle of a divided period.
	{
		VG::Grid   grid;
		const auto half = grid.Next(p120, 2);
		const auto next = grid.Next(p240, 1);
		EXPECT_FALSE(half.vblank);
		EXPECT_TRUE(next.vblank && next.wait <= p240 && next.wait > p240 / 2);
		const auto back = grid.Next(p120, 1);
		EXPECT_TRUE(back.vblank && back.wait == p120);
	}
	VG::Grid grid;
	uint64_t random = 88172645463325252ull;
	for (int i = 0; i < 100000; i++) {
		random ^= random << 13u;
		random ^= random >> 7u;
		random ^= random << 17u;
		const std::chrono::nanoseconds period  = 1'000'000'000ns / (60 << (random % 4)); // 60..480
		const uint32_t                 divisor = 1 + static_cast<uint32_t>((random >> 8u) % 8);
		const auto                     tick    = grid.Next(period, divisor);
		ASSERT_GT(tick.wait.count(), 0) << i;
		ASSERT_LE(tick.wait, period) << i;
	}
}

// KYTY_FLIP_ON_READY: a wake adds no second flip to a vblank period.
TEST(VblankGrid, AWakeFlipsOnlyAVblankPeriodAfterTheLastFlip) {
	using namespace std::chrono_literals;
	const std::chrono::nanoseconds period = 1'000'000'000ns / 120;
	EXPECT_TRUE(VG::OnReadyDue(period, period));
	EXPECT_TRUE(VG::OnReadyDue(10 * period, period));
	EXPECT_FALSE(VG::OnReadyDue(period - 1ns, period));
	EXPECT_FALSE(VG::OnReadyDue(0ns, period));
}

// The wait the present thread uses with KYTY_FLIP_ON_READY.
// KYTY_VBLANK_FINE.
TEST(VblankGrid, TheFineSwitchIsAFrequencyWithOrWithoutAb) {
	namespace Grid = Common::VblankGrid;
	for (const char* off: {static_cast<const char*>(nullptr), "", "0", "0,ab"}) {
		const auto fine = Grid::ParseFine(off);
		EXPECT_TRUE(fine.hz == 0 && !fine.bad) << (off != nullptr ? off : "(unset)");
	}
	EXPECT_EQ(Grid::ParseFine("240").hz, 240u);
	EXPECT_FALSE(Grid::ParseFine("240").ab);
	EXPECT_EQ(Grid::ParseFine("480,ab").hz, 480u);
	EXPECT_TRUE(Grid::ParseFine("480,ab").ab);
	EXPECT_EQ(Grid::ParseFine("1000").hz, Grid::MAX_HZ);
	EXPECT_EQ(Grid::ParseFine("10").hz, Grid::MIN_HZ);
	// The vblanks stay as they are at every flip rate: there is no ",events" form.
	for (const char* bad: {"fast", "240,events", "240,ab,events", ",ab", "240 ", "240,", "-240"}) {
		const auto fine = Grid::ParseFine(bad);
		EXPECT_TRUE(fine.bad && fine.hz == 0) << bad;
	}
}

TEST(VblankGrid, WithoutTheFineRuleAFlipIsDueByTheVblankCountAsItWas) {
	namespace Grid = Common::VblankGrid;
	using Ns       = std::chrono::nanoseconds;
	for (uint64_t rate = 0; rate <= 3; rate++) {
		for (uint64_t vblanks = 0; vblanks <= 8; vblanks++) {
			// The expression of IsFlipDueLocked before the switch existed.
			const uint64_t interval = rate + 1;
			const bool     was      = interval <= 1 || vblanks >= interval;
			for (const Ns since: {Ns {-1}, Ns {0}, Ns {1'000'000'000}}) {
				EXPECT_EQ(Grid::FlipDue(rate, vblanks, false, since, Ns {8'333'333}), was)
				    << rate << ' ' << vblanks;
			}
		}
	}
}

TEST(VblankGrid, WithTheFineRuleAFlipIsDueTheSameNumberOfPeriodsAfterTheLastOne) {
	namespace Grid = Common::VblankGrid;
	using Ns       = std::chrono::nanoseconds;
	const Ns period {8'333'333};
	// Flip rate 0: at every tick.
	EXPECT_TRUE(Grid::FlipDue(0, 0, true, Ns {0}, period));
	for (uint64_t rate = 1; rate <= 3; rate++) {
		const Ns least = period * static_cast<int64_t>(rate + 1);
		// The vblank count is not asked: neither a large one nor a small one decides.
		for (const uint64_t vblanks: {uint64_t {0}, uint64_t {100}}) {
			EXPECT_FALSE(Grid::FlipDue(rate, vblanks, true, least - Ns {1}, period)) << rate;
			EXPECT_TRUE(Grid::FlipDue(rate, vblanks, true, least, period)) << rate;
			EXPECT_FALSE(Grid::FlipDue(rate, vblanks, true, Ns {-1}, period)) << rate;
		}
	}
	// On the schedule: from any tick of a period divided into N parts, (R + 1) * N ticks later
	// is exactly R + 1 periods later, and one tick sooner is not enough.
	for (uint32_t divisor = 1; divisor <= 8; divisor++) {
		for (uint32_t start = 0; start < divisor; start++) {
			Grid::Grid grid;
			Ns         now {0};
			for (uint32_t i = 0; i < start; i++) {
				now += grid.Next(period, divisor).wait;
			}
			const Ns mark = now;
			for (uint32_t i = 0; i < 2 * divisor - 1; i++) {
				now += grid.Next(period, divisor).wait;
			}
			EXPECT_FALSE(Grid::FlipDue(1, 0, true, now - mark, period)) << divisor << ' ' << start;
			now += grid.Next(period, divisor).wait;
			EXPECT_EQ(now - mark, 2 * period) << divisor << ' ' << start;
			EXPECT_TRUE(Grid::FlipDue(1, 0, true, now - mark, period)) << divisor << ' ' << start;
		}
	}
}

namespace {

// The present thread's ticks and the flip queue's rule and marks as videoOut.cpp keeps them
// (PresentThread, ReadPacing, FlipQueue::Flip), without the thread, the clock and the presenter.
struct PacerModel {
	using Ns = std::chrono::nanoseconds;

	Common::VblankGrid::Grid grid;
	Ns                       period {8'333'333};
	Ns                       tick {0}; // Schedule time of the tick to come.
	bool                     vblank_tick = true;
	uint64_t                 vblanks     = 0; // The port's vblank count.
	uint64_t                 flip_vblank = 0; // The two marks of the last flip.
	Ns                       flip_grid {0};
	uint64_t                 rate = 0; // The port's flip rate, as it is now.
	// The switches as their values and the carrier bit give them now: the divisor of
	// KYTY_VBLANK_FINE and of KYTY_VBLANK_FLIP0, 1 = off.
	uint32_t fine_divisor  = 1;
	uint32_t flip0_divisor = 1;
	// What ReadPacing returned last.
	uint32_t divisor = 1;
	bool     fine    = false;

	void ReadPacing() {
		divisor = fine_divisor;
		fine    = divisor > 1;
		if (!fine && rate == 0) {
			divisor = flip0_divisor;
		}
	}
	bool Flip(Ns mark) {
		if (!Common::VblankGrid::FlipDue(rate, vblanks - flip_vblank, fine, mark - flip_grid,
		                                 period)) {
			return false;
		}
		flip_vblank = vblanks;
		flip_grid   = mark;
		return true;
	}
	// The tick to come; `ready`: a flip waits to be presented. True: it was.
	bool Tick(bool ready) {
		bool presented = false;
		if (!vblank_tick) {
			ReadPacing();
			presented = ready && divisor > 1 && Flip(tick);
		} else {
			presented = ready && Flip(tick); // With the pacing read at the end of the last tick.
			vblanks++;
			ReadPacing();
		}
		const auto next = grid.Next(period, divisor);
		vblank_tick     = next.vblank;
		tick += next.wait;
		return presented;
	}
	// KYTY_FLIP_ON_READY: a flip presented between two ticks (flip rate 0 only), marked with the
	// tick to come.
	void WakeFlip() {
		flip_vblank = vblanks;
		flip_grid   = tick;
	}
};

} // namespace

// The cap of a flip rate: two flips of a port with flip rate R are never closer than R + 1 vblank
// periods, whatever happens between them: the divisor, the rule (KYTY_VBLANK_FINE's bit set or
// cleared by a trial block), KYTY_VBLANK_FLIP0 and the flip rate all change at random here, and
// flips at flip rate 0 are also presented on wakes.
TEST(VblankGrid, TheFlipRateCapHoldsThroughEveryChangeOfTheGridTheRuleAndTheRate) {
	using Ns = std::chrono::nanoseconds;
	PacerModel m;
	uint64_t   random      = 0x9e3779b97f4a7c15ull;
	const auto next_random = [&random] {
		random ^= random << 13u;
		random ^= random >> 7u;
		random ^= random << 17u;
		return random;
	};
	Ns       last_present {-1'000'000'000};
	Ns       ready_at {0};
	uint64_t capped = 0, capped_on_fine_ticks = 0, fine_rule = 0, count_rule = 0, wakes = 0;
	for (int i = 0; i < 400000; i++) {
		const uint64_t r = next_random();
		if (r % 97 == 0) {
			m.rate = (r >> 8u) % 3;
		}
		if (r % 89 == 1) {
			m.fine_divisor = 1 + static_cast<uint32_t>((r >> 16u) % 4);
		}
		if (r % 83 == 2) {
			m.flip0_divisor = 1 + static_cast<uint32_t>((r >> 24u) % 4);
		}
		if (m.rate == 0 && ready_at < m.tick && r % 7 == 3) {
			// A wake just before the tick to come: the latest a wake can be.
			m.WakeFlip();
			last_present = m.tick - Ns {1};
			ready_at     = m.tick + Ns {static_cast<int64_t>(next_random() % 30'000'000)};
			wakes++;
		}
		const Ns       now         = m.tick;
		const bool     fine_tick   = !m.vblank_tick;
		const uint64_t rate        = m.rate;
		const bool     rule_before = m.fine;
		if (m.Tick(ready_at <= now)) {
			if (rate >= 1) {
				ASSERT_GE((now - last_present).count(),
				          static_cast<int64_t>(rate + 1) * m.period.count())
				    << "tick " << i << " rate " << rate << " fine tick " << fine_tick;
				capped++;
				capped_on_fine_ticks += fine_tick ? 1 : 0;
				// The rule this flip was presented under (a fine tick reads the pacing first).
				((fine_tick ? m.fine : rule_before) ? fine_rule : count_rule)++;
			}
			last_present = now;
			// The next frame: ready up to 3.6 periods later, at a time unrelated to the ticks.
			ready_at = now + Ns {static_cast<int64_t>(next_random() % 30'000'000)};
		}
	}
	// The run met every kind of flip the cap speaks of.
	EXPECT_GT(capped, 20000u);
	EXPECT_GT(capped_on_fine_ticks, 2000u);
	EXPECT_GT(fine_rule, 5000u);
	EXPECT_GT(count_rule, 5000u);
	EXPECT_GT(wakes, 1000u);
}

// What the fine grid is for. Flip rate 1 and frames that are always ready: exactly two periods
// between two flips with any divisor (the rate is neither exceeded nor lowered). Frames that need
// 2.4 to 2.64 periods (20..22 ms on 120 Hz, the main menu): three periods without the grid, two
// and a half or three on a grid twice as fine, two and a half or two and three quarters on one
// four times as fine.
TEST(VblankGrid, OnTheFineGridAFlipRateIsKeptExactlyAndALongerFrameWaitsLess) {
	using Ns = std::chrono::nanoseconds;
	for (const uint32_t divisor: {1u, 2u, 3u, 4u, 8u}) {
		for (const uint64_t rate: {uint64_t {1}, uint64_t {2}}) {
			PacerModel m;
			m.rate         = rate;
			m.fine_divisor = divisor;
			Ns  last {0};
			int flips = 0;
			for (int i = 0; i < 4000; i++) {
				const Ns now = m.tick;
				if (m.Tick(true)) {
					if (flips++ != 0) {
						ASSERT_EQ(now - last, m.period * static_cast<int64_t>(rate + 1))
						    << divisor << ' ' << rate;
					}
					last = now;
				}
			}
			EXPECT_GT(flips, 100) << divisor << ' ' << rate;
		}
	}
	uint64_t   random      = 0x2545f4914f6cdd1dull;
	const auto next_random = [&random] {
		random ^= random << 13u;
		random ^= random >> 7u;
		random ^= random << 17u;
		return random;
	};
	for (const uint32_t divisor: {1u, 2u, 4u}) {
		PacerModel m;
		m.rate         = 1;
		m.fine_divisor = divisor;
		Ns                 last {0};
		Ns                 ready_at {0};
		std::map<int, int> quarters; // Distance between two flips in quarter periods -> how often.
		int64_t            sum = 0;
		int                n   = 0;
		for (int i = 0; i < 40000; i++) {
			const Ns now = m.tick;
			if (m.Tick(ready_at <= now)) {
				if (ready_at.count() != 0) {
					const double quarter = static_cast<double>((now - last).count()) * 4.0 /
					                       static_cast<double>(m.period.count());
					ASSERT_NEAR(quarter, std::round(quarter), 1e-5) << divisor;
					quarters[static_cast<int>(std::lround(quarter))]++;
					sum += (now - last).count();
					n++;
				}
				last = now;
				// 2.4 periods and up to 0.24 more.
				ready_at = now + Ns {m.period.count() * 12 / 5 +
				                     static_cast<int64_t>(next_random() % 2'000'000)};
			}
		}
		ASSERT_GT(n, 1000) << divisor;
		const double mean = static_cast<double>(sum) / n / static_cast<double>(m.period.count());
		if (divisor == 1) {
			EXPECT_EQ(quarters.size(), 1u);
			EXPECT_EQ(quarters.count(12), 1u); // Three periods: 40 flips a second on 120 Hz.
		} else if (divisor == 2) {
			EXPECT_EQ(quarters.size(), 2u);
			EXPECT_GT(quarters[10], n / 4); // Two and a half: 48 a second.
			EXPECT_GT(quarters[12], n / 4);
			EXPECT_LT(mean, 2.85);
		} else {
			EXPECT_EQ(quarters.size(), 2u);
			EXPECT_GT(quarters[10], n / 4);
			EXPECT_GT(quarters[11], n / 4);
			EXPECT_LT(mean, 2.7);
		}
	}
}

TEST(Thread, AWakeEventEndsAWaitAtASetOrAfterItsTime) {
	using Clock = std::chrono::steady_clock;
	using namespace std::chrono_literals;
	Common::WakeEvent event;
	// No Set: false, after about the time.
	auto begin = Clock::now();
	EXPECT_FALSE(event.WaitFor(20'000'000));
	EXPECT_GE(Clock::now() - begin, 15ms);
	// Set before the wait, twice: true at once, and once only.
	event.Set();
	event.Set();
	begin = Clock::now();
	EXPECT_TRUE(event.WaitFor(2'000'000'000));
	EXPECT_LT(Clock::now() - begin, 500ms);
	begin = Clock::now();
	EXPECT_FALSE(event.WaitFor(5'000'000));
	EXPECT_GE(Clock::now() - begin, 3ms);
	// Set by another thread during the wait.
	begin = Clock::now();
	std::thread setter([&event] {
		std::this_thread::sleep_for(30ms);
		event.Set();
	});
	EXPECT_TRUE(event.WaitFor(5'000'000'000));
	const auto woken_after = Clock::now() - begin;
	setter.join();
	EXPECT_GE(woken_after, 20ms);
	EXPECT_LT(woken_after, 2s);
	// No time at all: only a Set already made counts.
	EXPECT_FALSE(event.WaitFor(0));
	event.Set();
	EXPECT_TRUE(event.WaitFor(0));
	EXPECT_FALSE(event.WaitFor(0));
}

namespace TS = Common::ThreadSampler;

static_assert(TS::ClassFrame(TS::ClassOutside) == 0xC1A5500000000000ull);
static_assert(TS::ClassFrame(TS::ClassAtlasDraw) == 0xC1A5500000000100ull);
static_assert(TS::ClassFrame(TS::ClassUnresolved) == 0xC1A5500000000500ull);

// What the sampler reads while the command processor's thread is suspended.
constexpr uint64_t SampledPacket(uint64_t serial, uint32_t packet_class) {
	return (serial << 3u) | packet_class;
}

struct Emitted {
	uint32_t slot;
	uint32_t packet_class;
	bool     operator==(const Emitted&) const = default;
};

TEST(ThreadSamplerClass, ASampleInsideAPacketWaitsForThePacketsFinalClass) {
	TS::ClassResolver    resolver;
	std::vector<Emitted> out;
	const auto           emit = [&](uint32_t slot, uint32_t packet_class) {
        out.push_back({slot, packet_class});
	};
	// Outside a packet: written at once.
	const auto first = resolver.Push(0, emit);
	resolver.Resolve(0, 0, emit);
	EXPECT_EQ(out, (std::vector<Emitted> {{first, TS::ClassOutside}}));
	out.clear();
	// Inside draw packet 5, which is "another draw" so far: held.
	const auto in_five = resolver.Push(SampledPacket(5, TS::ClassOtherDraw), emit);
	resolver.Resolve(SampledPacket(5, TS::ClassOtherDraw), 0, emit);
	EXPECT_TRUE(out.empty());
	EXPECT_EQ(resolver.Held(), 1u);
	// The next sample falls into packet 9; packet 5 has ended as an atlas draw.
	const auto in_nine = resolver.Push(SampledPacket(9, TS::ClassDispatch), emit);
	resolver.Resolve(SampledPacket(9, TS::ClassDispatch), SampledPacket(5, TS::ClassAtlasDraw),
	                 emit);
	EXPECT_EQ(out, (std::vector<Emitted> {{in_five, TS::ClassAtlasDraw}}));
	out.clear();
	// Outside again; packet 9 has ended. Its sample comes first, then the new one.
	const auto outside = resolver.Push(0, emit);
	resolver.Resolve(0, SampledPacket(9, TS::ClassDispatch), emit);
	EXPECT_EQ(out,
	          (std::vector<Emitted> {{in_nine, TS::ClassDispatch}, {outside, TS::ClassOutside}}));
	EXPECT_EQ(resolver.Held(), 0u);
	EXPECT_EQ(resolver.Unresolved(), 0u);
}

TEST(ThreadSamplerClass, SeveralSamplesOfOneLongPacketGetItsClassTogetherAndInOrder) {
	TS::ClassResolver    resolver;
	std::vector<Emitted> out;
	const auto           emit = [&](uint32_t slot, uint32_t packet_class) {
        out.push_back({slot, packet_class});
	};
	std::vector<Emitted> expected;
	for (int i = 0; i < 40; i++) {
		// The class so far changes while the packet runs (the atlas is recognised at sample 30).
		const auto so_far = SampledPacket(7, i < 30 ? TS::ClassOtherDraw : TS::ClassAtlasDraw);
		expected.push_back({resolver.Push(so_far, emit), TS::ClassAtlasDraw});
		resolver.Resolve(so_far, SampledPacket(3, TS::ClassOtherDraw), emit);
		EXPECT_TRUE(out.empty());
	}
	expected.push_back({resolver.Push(0, emit), TS::ClassOutside});
	resolver.Resolve(0, SampledPacket(7, TS::ClassAtlasDraw), emit);
	EXPECT_EQ(out, expected);
}

TEST(ThreadSamplerClass, AThreadBetweenLeavingAPacketAndPublishingItIsWaitedFor) {
	TS::ClassResolver    resolver;
	std::vector<Emitted> out;
	const auto           emit = [&](uint32_t slot, uint32_t packet_class) {
        out.push_back({slot, packet_class});
	};
	const auto inside = resolver.Push(SampledPacket(4, TS::ClassOtherDraw), emit);
	resolver.Resolve(SampledPacket(4, TS::ClassOtherDraw), 0, emit);
	// PacketScope::End has stored "no packet" and was suspended before publishing: this sample is
	// outside, the class of packet 4 is not there yet, and the thread may stand there for more
	// than one sample.
	const auto after = resolver.Push(0, emit);
	resolver.Resolve(0, 0, emit);
	resolver.Resolve(0, 0, emit);
	EXPECT_TRUE(out.empty());
	EXPECT_EQ(resolver.Held(), 2u);
	const auto next = resolver.Push(SampledPacket(6, TS::ClassDispatch), emit);
	resolver.Resolve(SampledPacket(6, TS::ClassDispatch), SampledPacket(4, TS::ClassDroppedDraw),
	                 emit);
	EXPECT_EQ(out,
	          (std::vector<Emitted> {{inside, TS::ClassDroppedDraw}, {after, TS::ClassOutside}}));
	EXPECT_EQ(resolver.Held(), 1u);
	out.clear();
	resolver.Drain(emit);
	EXPECT_EQ(out, (std::vector<Emitted> {{next, TS::ClassUnresolved}}));
	EXPECT_EQ(resolver.Unresolved(), 1u);
}

TEST(ThreadSamplerClass, APacketWhoseClassWasNeverPublishedAndAFullStoreAreUnresolved) {
	TS::ClassResolver    resolver;
	std::vector<Emitted> out;
	const auto           emit = [&](uint32_t slot, uint32_t packet_class) {
        out.push_back({slot, packet_class});
	};
	// Packet 2 is held, another packet runs and the published class is that of packet 1.
	const auto lost = resolver.Push(SampledPacket(2, TS::ClassOtherDraw), emit);
	const auto kept = resolver.Push(SampledPacket(8, TS::ClassOtherDraw), emit);
	resolver.Resolve(SampledPacket(8, TS::ClassOtherDraw), SampledPacket(1, TS::ClassAtlasDraw),
	                 emit);
	EXPECT_EQ(out, (std::vector<Emitted> {{lost, TS::ClassUnresolved}}));
	EXPECT_EQ(resolver.Unresolved(), 1u);
	out.clear();
	// One packet with more samples than the store holds: the oldest are given up, in order, and
	// every slot is in use only once at a time.
	const uint32_t        capacity = TS::ClassResolver::Capacity;
	std::vector<Emitted>  expected;
	std::vector<uint32_t> slots = {kept};
	for (uint32_t i = 0; i < capacity + 2; i++) {
		slots.push_back(resolver.Push(SampledPacket(8, TS::ClassOtherDraw), emit));
		resolver.Resolve(SampledPacket(8, TS::ClassOtherDraw), SampledPacket(1, TS::ClassAtlasDraw),
		                 emit);
	}
	// capacity + 3 samples of packet 8 were pushed: the first three were given up.
	EXPECT_EQ(out, (std::vector<Emitted> {{slots[0], TS::ClassUnresolved},
	                                      {slots[1], TS::ClassUnresolved},
	                                      {slots[2], TS::ClassUnresolved}}));
	EXPECT_EQ(resolver.Held(), capacity);
	EXPECT_EQ(resolver.Unresolved(), 4u);
	out.clear();
	resolver.Resolve(0, SampledPacket(8, TS::ClassOtherDraw), emit);
	ASSERT_EQ(out.size(), capacity);
	for (uint32_t i = 0; i < capacity; i++) {
		EXPECT_EQ(out[i], (Emitted {slots[i + 3], TS::ClassOtherDraw})) << i;
	}
	std::vector<uint32_t> held_slots(slots.begin() + 3, slots.end());
	std::sort(held_slots.begin(), held_slots.end());
	EXPECT_EQ(std::adjacent_find(held_slots.begin(), held_slots.end()), held_slots.end());
}

TEST(ThreadSamplerClass, APacketPublishesItsFinalClassOnlyWhenASampleNamedIt) {
	namespace D       = TS::Detail;
	const bool was_on = D::g_class_on.exchange(true);
	uint64_t   before[TS::ClassCount];
	std::copy(std::begin(D::g_class_packets), std::end(D::g_class_packets), before);
	const auto ended = [&](uint32_t packet_class) {
		return D::g_class_packets[packet_class] - before[packet_class];
	};
	ASSERT_EQ(D::g_packet.load(), 0u);
	const uint64_t closed_before = D::g_closed.load();
	uint64_t       serial        = 0;
	{
		const TS::PacketScope draw(TS::ClassOtherDraw);
		const auto            packet = D::g_packet.load();
		serial                       = packet >> 3u;
		EXPECT_NE(serial, 0u);
		EXPECT_EQ(packet & 7u, static_cast<uint64_t>(TS::ClassOtherDraw));
		// As the sampler does while this thread is suspended inside the packet.
		D::g_sampled.store(serial);
		TS::NoteDrawClass(TS::ClassAtlasDraw);
		EXPECT_EQ(D::g_packet.load(), SampledPacket(serial, TS::ClassAtlasDraw));
		{
			// A packet handled inside another one is the same packet.
			const TS::PacketScope nested(TS::ClassDispatch);
			EXPECT_EQ(D::g_packet.load(), SampledPacket(serial, TS::ClassAtlasDraw));
		}
		EXPECT_EQ(D::g_packet.load(), SampledPacket(serial, TS::ClassAtlasDraw));
		EXPECT_EQ(D::g_closed.load(), closed_before);
	}
	EXPECT_EQ(D::g_packet.load(), 0u);
	EXPECT_EQ(D::g_closed.load(), SampledPacket(serial, TS::ClassAtlasDraw));
	EXPECT_EQ(ended(TS::ClassAtlasDraw), 1u);
	{
		// No sample named this one; a dispatch packet stays a dispatch packet.
		const TS::PacketScope dispatch(TS::ClassDispatch);
		EXPECT_EQ(D::g_packet.load() >> 3u, serial + 1);
		TS::NoteDrawClass(TS::ClassAtlasDraw);
		EXPECT_EQ(D::g_packet.load() & 7u, static_cast<uint64_t>(TS::ClassDispatch));
	}
	EXPECT_EQ(D::g_closed.load(), SampledPacket(serial, TS::ClassAtlasDraw));
	EXPECT_EQ(ended(TS::ClassDispatch), 1u);
	{
		const TS::PacketScope dropped(TS::ClassOtherDraw);
		TS::NoteDrawClass(TS::ClassDroppedDraw);
	}
	EXPECT_EQ(ended(TS::ClassDroppedDraw), 1u);
	EXPECT_EQ(ended(TS::ClassOtherDraw), 0u);
	// Off: nothing moves, outside a packet nothing is noted.
	D::g_class_on.store(false);
	{
		const TS::PacketScope off(TS::ClassOtherDraw);
		EXPECT_EQ(D::g_packet.load(), 0u);
		TS::NoteDrawClass(TS::ClassAtlasDraw);
		EXPECT_EQ(D::g_packet.load(), 0u);
	}
	D::g_class_on.store(true);
	TS::NoteDrawClass(TS::ClassAtlasDraw);
	EXPECT_EQ(D::g_packet.load(), 0u);
	EXPECT_EQ(ended(TS::ClassOtherDraw), 0u);
	EXPECT_EQ(ended(TS::ClassAtlasDraw), 1u);
	D::g_class_on.store(was_on);
}

#ifdef _WIN32
// Busy for about `us` microseconds, in a function of its own.
__declspec(noinline) void SpinFor(int us) {
	const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
	while (std::chrono::steady_clock::now() < until) {
	}
}

// The real sampler on this thread, with real packet scopes: every sample taken inside a packet
// carries that packet's final class, also those taken before the class was known. The frame tag
// says which packet a sample belongs to (one NoteCpFrame per packet). This test must stay the last
// one of the sampler: the sampler thread lives on (paused through its control file).
TEST(ThreadSamplerClass, TheSamplerWritesThePacketsFinalClassOnEverySample) {
	namespace D          = TS::Detail;
	const auto directory = std::filesystem::temp_directory_path();
	const auto out       = directory / "kyty_sample_class_test.txt";
	const auto raw       = directory / "kyty_sample_class_test.raw";
	const auto control   = directory / "kyty_sample_class_test.control";
	{
		std::ofstream file(control);
		file << "1";
	}
	_putenv_s("KYTY_SAMPLE_OUT", out.string().c_str());
	_putenv_s("KYTY_SAMPLE_FRAMES", raw.string().c_str());
	_putenv_s("KYTY_SAMPLE_INTERVAL_US", "200");
	_putenv_s("KYTY_SAMPLE_CONTROL", control.string().c_str());
	_putenv_s("KYTY_SAMPLE_THREAD", "");
	_putenv_s("KYTY_SAMPLE_CLASS", "");
	ASSERT_EQ(D::g_packet.load(), 0u);
	TS::StartForCurrentThread();
	for (int i = 0; i < 500 && !D::g_class_on.load(); i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	ASSERT_TRUE(D::g_class_on.load()) << "the sampler did not start";
	uint64_t before[TS::ClassCount];
	std::copy(std::begin(D::g_class_packets), std::end(D::g_class_packets), before);

	// The class of the packet handled in frame k (the tag after the k-th NoteCpFrame); frame 0 is
	// what ran before.
	std::vector<uint32_t> frame_class = {TS::ClassOutside};
	uint64_t              packets[TS::ClassCount] {};
	const auto            phase = [&](uint32_t packet_class, int us) {
        TS::NoteCpFrame(0);
        frame_class.push_back(packet_class);
        packets[packet_class]++;
        switch (packet_class) {
            case TS::ClassOutside: SpinFor(us); break;
            case TS::ClassAtlasDraw: {
                // Three quarters of the packet pass before the atlas is recognised.
                const TS::PacketScope packet(TS::ClassOtherDraw);
                SpinFor(us * 3 / 4);
                TS::NoteDrawClass(TS::ClassAtlasDraw);
                SpinFor(us / 4);
                break;
            }
            case TS::ClassOtherDraw: {
                const TS::PacketScope packet(TS::ClassOtherDraw);
                SpinFor(us);
                break;
            }
            case TS::ClassDispatch: {
                const TS::PacketScope packet(TS::ClassDispatch);
                SpinFor(us / 2);
                const TS::PacketScope nested(TS::ClassDispatch);
                TS::NoteDrawClass(TS::ClassAtlasDraw);
                SpinFor(us / 2);
                break;
            }
            default: {
                const TS::PacketScope packet(TS::ClassOtherDraw);
                SpinFor(us / 2);
                TS::NoteDrawClass(TS::ClassDroppedDraw);
                SpinFor(us / 2);
                break;
            }
        }
	};
	for (int round = 0; round < 250; round++) {
		phase(TS::ClassAtlasDraw, 400);
		phase(TS::ClassOutside, 200);
		phase(TS::ClassOtherDraw, 400);
		phase(TS::ClassDispatch, 400);
		phase(TS::ClassDroppedDraw, 400);
	}
	// Many samples inside one packet, fewer than the sampler holds: 25 ms at 200 us.
	phase(TS::ClassAtlasDraw, 25000);
	phase(TS::ClassOutside, 20000); // The sampler writes what it still held.
	packets[TS::ClassOutside] = 0;  // No packet.
	for (uint32_t c = 0; c < TS::ClassCount; c++) {
		EXPECT_EQ(D::g_class_packets[c] - before[c], packets[c]) << "class " << c;
	}
	const uint32_t request = D::g_flush_requests.fetch_add(1) + 1;
	for (int i = 0; i < 500 && D::g_flushes.load() != request; i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	ASSERT_EQ(D::g_flushes.load(), request) << "the sampler did not write its files";
	{
		std::ofstream file(control);
		file << "0"; // Pauses the sampler for the rest of the process.
	}

	// Samples per packet class of the frame, by the class written.
	uint64_t      seen[TS::ClassCount][TS::ClassCount] {};
	uint64_t      lines = 0;
	std::ifstream file(raw);
	for (std::string line; std::getline(file, line);) {
		std::vector<std::string> tokens;
		std::stringstream        stream(line);
		for (std::string token; stream >> token;) {
			tokens.push_back(token);
		}
		ASSERT_GE(tokens.size(), 4u) << line; // frame, qpc, at least one address, the class
		const uint64_t frame = std::stoull(tokens[0]);
		const uint64_t token = std::stoull(tokens.back(), nullptr, 16);
		ASSERT_EQ(token & ~uint64_t {0x700}, TS::CLASS_FRAME_BASE) << line;
		const auto written = static_cast<uint32_t>((token >> 8u) & 7u);
		ASSERT_LT(written, static_cast<uint32_t>(TS::ClassCount)) << line;
		ASSERT_LT(frame, frame_class.size()) << line;
		// No other token is a class token.
		for (size_t i = 2; i + 1 < tokens.size(); i++) {
			ASSERT_NE(std::stoull(tokens[i], nullptr, 16) >> 44u, TS::CLASS_FRAME_BASE >> 44u)
			    << line;
		}
		seen[frame_class[frame]][written]++;
		lines++;
	}
	ASSERT_GT(lines, 200u);
	for (uint32_t c = 0; c < TS::ClassCount; c++) {
		uint64_t samples = 0;
		for (uint32_t w = 0; w < TS::ClassCount; w++) {
			samples += seen[c][w];
			// A sample of a packet's frame has the packet's final class, or was taken around the
			// packet (NoteCpFrame, the scope's own entry and return): never another class.
			if (w != c && w != TS::ClassOutside) {
				EXPECT_EQ(seen[c][w], 0u) << "frame class " << c << " written class " << w;
			}
		}
		if (c == TS::ClassUnresolved) {
			EXPECT_EQ(samples, 0u);
			continue;
		}
		std::printf("sample-class test: frame class %u: %llu samples, %llu with that class\n", c,
		            static_cast<unsigned long long>(samples),
		            static_cast<unsigned long long>(seen[c][c]));
		EXPECT_GE(seen[c][c], 20u) << "class " << c;
		// Most of a packet's frame is the packet.
		EXPECT_GE(seen[c][c] * 2, samples) << "class " << c;
	}
}
#endif

// KYTY_DISPATCH_DIMS_GPU: the thread-count to group-count conversion that the direct path, the
// host step (in GLSL) and the verification share.
TEST(DispatchDims, GroupsRoundUp) {
	using Common::DispatchDims::Groups;
	// One wave of 64 threads per group (NUM_THREAD_X = 64), the menu's shaders.
	EXPECT_EQ(Groups(1, 64), 1u);
	EXPECT_EQ(Groups(63, 64), 1u);
	EXPECT_EQ(Groups(64, 64), 1u);
	EXPECT_EQ(Groups(65, 64), 2u);
	EXPECT_EQ(Groups(128, 64), 2u);
	EXPECT_EQ(Groups(129, 64), 3u);
	EXPECT_EQ(Groups(0x6ab8, 64), 427u); // 27320 threads: 426 full groups and 56 threads.
	// A wave of 32, four waves per group, and two-dimensional groups of 8x8 and 16x16.
	EXPECT_EQ(Groups(33, 32), 2u);
	EXPECT_EQ(Groups(256, 256), 1u);
	EXPECT_EQ(Groups(257, 256), 2u);
	EXPECT_EQ(Groups(1920, 8), 240u);
	EXPECT_EQ(Groups(1081, 8), 136u);
	EXPECT_EQ(Groups(3840, 16), 240u);
	EXPECT_EQ(Groups(2161, 16), 136u);
	// A group of one thread: the counts are the same.
	EXPECT_EQ(Groups(7, 1), 7u);
	EXPECT_EQ(Groups(0xffffffffu, 1), 0xffffffffu);
}

TEST(DispatchDims, GroupsOfZeroThreadsAndZeroSize) {
	using Common::DispatchDims::Groups;
	// No threads on an axis: no groups, whatever the size (the dispatch then does nothing).
	for (const uint32_t size: {0u, 1u, 4u, 32u, 64u, 256u, 0xffffffffu}) {
		EXPECT_EQ(Groups(0, size), 0u) << size;
	}
	// A NUM_THREAD register of 0 counts as a group of one thread.
	for (const uint32_t threads: {1u, 2u, 63u, 64u, 65u, 0xffffffffu}) {
		EXPECT_EQ(Groups(threads, 0), threads) << threads;
		EXPECT_EQ(Groups(threads, 0), Groups(threads, 1)) << threads;
	}
}

TEST(DispatchDims, GroupsMatchCeilingWithoutOverflow) {
	using Common::DispatchDims::Groups;
	const uint32_t sizes[]   = {1, 2, 3, 4, 7, 8, 16, 31, 32, 33, 64, 128, 256, 1024, 0xffffffffu};
	const uint32_t threads[] = {1,      2,          3,          4,          5,          7,
	                            8,      31,         32,         33,         63,         64,
	                            65,     127,        128,        129,        255,        256,
	                            257,    4095,       4096,       4097,       0x6ab8,     0x10000,
	                            0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu};
	for (const uint32_t size: sizes) {
		for (const uint32_t count: threads) {
			// (count + size - 1) overflows 32 bits; the conversion must not.
			const uint64_t expected = (uint64_t {count} + size - 1) / size;
			ASSERT_EQ(Groups(count, size), expected) << count << " / " << size;
			// Enough groups for every thread, and not one group more.
			ASSERT_GE(uint64_t {Groups(count, size)} * size, count);
			ASSERT_LT(uint64_t {Groups(count, size) - 1} * size, count);
		}
	}
	static_assert(Groups(0xffffffffu, 64) == 0x04000000u);
	static_assert(Groups(0xffffffffu, 0xffffffffu) == 1u);
	static_assert(Groups(0xfffffffeu, 0xffffffffu) == 1u);
}

TEST(DispatchDims, ModeAndOutcomes) {
	using namespace Common::DispatchDims;
	EXPECT_EQ(ParseMode("1"), Mode::On);
	EXPECT_EQ(ParseMode("verify"), Mode::Verify);
	EXPECT_EQ(ParseMode("ab"), Mode::Ab);
	// Anything else leaves the switch off, like an unset variable.
	for (const char* value: {"", "0", "2", "on", "true", "Verify", "AB", "1 ", " verify", "11"}) {
		EXPECT_EQ(ParseMode(value), Mode::Off) << '"' << value << '"';
	}
	// Taken and Skipped record what the CPU path records; everything else is a fallback.
	EXPECT_FALSE(IsFallback(Outcome::Taken));
	EXPECT_FALSE(IsFallback(Outcome::Skipped));
	for (auto i = static_cast<size_t>(Outcome::Skipped) + 1; i < OUTCOME_NAMES.size(); i++) {
		EXPECT_TRUE(IsFallback(static_cast<Outcome>(i))) << OUTCOME_NAMES[i];
		EXPECT_NE(OUTCOME_NAMES[i], nullptr);
	}
	EXPECT_STREQ(OUTCOME_NAMES[static_cast<size_t>(Outcome::CallSource)], "call_source");
	EXPECT_STREQ(OUTCOME_NAMES[static_cast<size_t>(Outcome::UniformFill)], "uniform_fill");
	EXPECT_STREQ(OUTCOME_NAMES[static_cast<size_t>(Outcome::PushData)], "push_data");
	// Integrated build 9: KYTY_CPU_GATHER's programs keep the CPU path while that switch is set.
	EXPECT_STREQ(OUTCOME_NAMES[static_cast<size_t>(Outcome::CpuGather)], "cpu_gather");
	EXPECT_TRUE(IsFallback(Outcome::CpuGather));
	// The carrier bit is clear in the default mask, so "ab" starts on the CPU path.
	EXPECT_EQ(AB_BIT, 53u);
	EXPECT_EQ((Common::AbSwitch::DEFAULT_MASK >> AB_BIT) & 1u, 0u);
}

TEST(DispatchDims, CountersAndLine) {
	using namespace Common::DispatchDims;
	const auto before_taken    = g_state.outcomes[static_cast<size_t>(Outcome::Taken)].load();
	const auto before_fill     = g_state.outcomes[static_cast<size_t>(Outcome::UniformFill)].load();
	const auto before_attempts = g_state.attempts.load();
	// The panel's counters (perf.csv ddg_*) count the same outcomes while they are enabled.
	const auto counter_before =
	    Common::DebugCounters::Get(Common::DebugCounters::Counter::DispatchDimsGpuFallback);
	Note(Outcome::Taken);
	Note(Outcome::Taken);
	Note(Outcome::UniformFill);
	EXPECT_EQ(g_state.outcomes[static_cast<size_t>(Outcome::Taken)].load(), before_taken + 2);
	EXPECT_EQ(g_state.outcomes[static_cast<size_t>(Outcome::UniformFill)].load(), before_fill + 1);
	EXPECT_EQ(g_state.attempts.load(), before_attempts + 3);
	EXPECT_EQ(Common::DebugCounters::Get(Common::DebugCounters::Counter::DispatchDimsGpuFallback),
	          counter_before + (Common::DebugCounters::Enabled() ? 1u : 0u));
	const auto line = Describe("test");
	EXPECT_EQ(line.rfind("dispatch-dims: test mode=", 0), 0u) << line;
	for (const char* field:
	     {" attempts=", " taken=", " skipped=", " fallback=", " call_source=", " workgroup_source=",
	      " meta_clear=", " uniform_fill=", " shared_memory=", " ordered_append=", " diagnostics=",
	      " push_data=", " cpu_gather=", " verified=", " self_modified=", " zero="}) {
		EXPECT_NE(line.find(field), std::string::npos) << field << " in " << line;
	}
	// The test override selects the mode without the environment, and -1 returns to it.
	g_state.test_mode.store(static_cast<int>(Mode::Verify));
	EXPECT_EQ(ConfiguredMode(), Mode::Verify);
	EXPECT_TRUE(Active());
	g_state.test_mode.store(static_cast<int>(Mode::Off));
	EXPECT_FALSE(Active());
	g_state.test_mode.store(-1);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
