#include "common/abTrial.h"

#include "common/abSwitch.h"
#include "common/config.h"
#include "common/debugCounters.h"
#include "common/tsc.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace Common::AbTrial {

// ---- The schedule ----

Schedule::Schedule(const std::vector<uint64_t>& factors, uint64_t seed) noexcept {
	m_factors = static_cast<uint32_t>(std::min<size_t>(factors.size(), MAX_FACTORS));
	for (uint32_t i = 0; i < m_factors; i++) {
		m_factor[i] = factors[i];
		m_trial_bits |= factors[i];
	}
	// SplitMix64 of the seed: small seeds (the default is 1) would start xorshift64 with a few
	// low bits set, and its first numbers would shuffle the first rounds badly.
	uint64_t z = seed + 0x9E3779B97F4A7C15ull;
	z          = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
	z          = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
	z ^= z >> 31u;
	m_state    = z != 0 ? z : 0x9E3779B97F4A7C15ull;
	m_position = Combinations();
}

uint64_t Schedule::Random() noexcept {
	uint64_t x = m_state;
	x ^= x << 13u;
	x ^= x >> 7u;
	x ^= x << 17u;
	m_state = x;
	return x;
}

uint32_t Schedule::Next() noexcept {
	const uint32_t size = Combinations();
	if (m_position >= size) {
		// A new round: every combination once, in a fresh order (Fisher-Yates).
		for (uint32_t i = 0; i < size; i++) {
			m_round[i] = static_cast<uint8_t>(i);
		}
		for (uint32_t i = size - 1; i > 0; i--) {
			const auto j = static_cast<uint32_t>((Random() >> 32u) % (i + 1));
			std::swap(m_round[i], m_round[j]);
		}
		// Two neighbouring blocks never have the same combination: the round starts with its
		// second one instead (which differs, the round holds each once).
		if (size > 1 && m_round[0] == m_last) {
			std::rotate(m_round.begin(), m_round.begin() + 1, m_round.begin() + size);
		}
		m_position = 0;
	}
	m_last = m_round[m_position++];
	return m_last;
}

// ---- The configuration ----

bool ParseFactors(const char* text, std::vector<uint64_t>* factors, std::string* error) {
	factors->clear();
	if (text == nullptr || *text == '\0') {
		*error = "KYTY_AB_TRIAL names no bit";
		return false;
	}
	uint64_t    seen   = 0;
	uint64_t    factor = 0;
	const char* p      = text;
	for (;;) {
		if (*p < '0' || *p > '9') {
			*error = std::string("KYTY_AB_TRIAL=") + text + ": a bit number is expected at \"" + p +
			         "\"";
			return false;
		}
		char*      end = nullptr;
		const auto bit = std::strtoul(p, &end, 10);
		if (bit > 62) {
			*error = std::string("KYTY_AB_TRIAL=") + text + ": bit " + std::to_string(bit) +
			         " is not an AbSwitch bit (0-62)";
			return false;
		}
		const uint64_t value = uint64_t {1} << bit;
		if ((seen & value) != 0) {
			*error = std::string("KYTY_AB_TRIAL=") + text + ": bit " + std::to_string(bit) +
			         " is named twice";
			return false;
		}
		seen |= value;
		factor |= value;
		p = end;
		if (*p == '+') {
			p++;
			continue;
		}
		if (std::popcount(factor) > static_cast<int>(MAX_FACTOR_BITS)) {
			*error = std::string("KYTY_AB_TRIAL=") + text + ": a factor has more than " +
			         std::to_string(MAX_FACTOR_BITS) + " bits";
			return false;
		}
		factors->push_back(factor);
		factor = 0;
		if (*p == ',') {
			p++;
			continue;
		}
		if (*p == '\0') {
			break;
		}
		*error = std::string("KYTY_AB_TRIAL=") + text + ": unexpected \"" + p + "\"";
		return false;
	}
	if (factors->size() > MAX_FACTORS) {
		*error = std::string("KYTY_AB_TRIAL=") + text + ": more than " +
		         std::to_string(MAX_FACTORS) + " factors";
		return false;
	}
	return true;
}

std::string FormatFactors(const std::vector<uint64_t>& factors) {
	std::string text;
	for (size_t i = 0; i < factors.size(); i++) {
		if (i != 0) {
			text += ',';
		}
		bool first = true;
		for (uint32_t bit = 0; bit < 64; bit++) {
			if ((factors[i] >> bit & 1u) != 0) {
				if (!first) {
					text += '+';
				}
				text += std::to_string(bit);
				first = false;
			}
		}
	}
	return text;
}

bool Validate(const Config& config, std::string* error) {
	if (config.factors.empty() || config.factors.size() > MAX_FACTORS) {
		*error = "the trial needs 1 to " + std::to_string(MAX_FACTORS) + " factors";
		return false;
	}
	uint64_t seen = 0;
	for (const auto factor: config.factors) {
		if (factor == 0 || (factor & AbSwitch::UNSET) != 0 ||
		    std::popcount(factor) > static_cast<int>(MAX_FACTOR_BITS) || (factor & seen) != 0) {
			*error = "a factor is empty, has more than " + std::to_string(MAX_FACTOR_BITS) +
			         " bits, has bit 63 or shares a bit with another factor";
			return false;
		}
		seen |= factor;
	}
	if (config.flips < MIN_FLIPS || config.flips > MAX_FLIPS) {
		*error = "KYTY_AB_TRIAL_FLIPS=" + std::to_string(config.flips) + " is not in " +
		         std::to_string(MIN_FLIPS) + ".." + std::to_string(MAX_FLIPS);
		return false;
	}
	if (config.skip >= config.flips) {
		*error = "KYTY_AB_TRIAL_SKIP=" + std::to_string(config.skip) +
		         " must be less than the flips per block (" + std::to_string(config.flips) + ")";
		return false;
	}
	if (config.flush < 1 || config.flush > MAX_FLUSH) {
		*error = "KYTY_AB_TRIAL_FLUSH=" + std::to_string(config.flush) + " is not in 1.." +
		         std::to_string(MAX_FLUSH);
		return false;
	}
	if (config.out.empty()) {
		*error = "no file for the rows";
		return false;
	}
	return true;
}

Read ReadConfig(const std::function<const char*(const char*)>& env, Config* config,
                std::string* error) {
	const char* trial = env("KYTY_AB_TRIAL");
	if (trial == nullptr || *trial == '\0') {
		return Read::Unset;
	}
	*config = {};
	if (!ParseFactors(trial, &config->factors, error)) {
		return Read::Invalid;
	}
	// A whole number in the variable, or the reason why not.
	const auto number = [&](const char* name, uint64_t fallback, uint64_t* value) {
		const char* text = env(name);
		if (text == nullptr || *text == '\0') {
			*value = fallback;
			return true;
		}
		char* end = nullptr;
		*value    = std::strtoull(text, &end, 0);
		if (*text < '0' || *text > '9' || end == text || *end != '\0') {
			*error = std::string(name) + "=" + text + " is not a number";
			return false;
		}
		return true;
	};
	uint64_t flips = 0;
	uint64_t skip  = 0;
	uint64_t flush = 0;
	if (!number("KYTY_AB_TRIAL_FLIPS", DEFAULT_FLIPS, &flips) ||
	    !number("KYTY_AB_TRIAL_SKIP", DEFAULT_SKIP, &skip) ||
	    !number("KYTY_AB_TRIAL_SEED", 1, &config->seed) ||
	    !number("KYTY_AB_TRIAL_FLUSH", DEFAULT_FLUSH, &flush)) {
		return Read::Invalid;
	}
	config->flips        = static_cast<uint32_t>(std::min<uint64_t>(flips, UINT32_MAX));
	config->skip         = static_cast<uint32_t>(std::min<uint64_t>(skip, UINT32_MAX));
	config->flush        = static_cast<uint32_t>(std::min<uint64_t>(flush, UINT32_MAX));
	const char* out      = env("KYTY_AB_TRIAL_OUT");
	const char* csv      = env("KYTY_PERF_CSV");
	const bool  perf_csv = csv != nullptr && *csv != '\0';
	if (out != nullptr && *out != '\0') {
		config->out = out;
	} else if (perf_csv) {
		config->out = std::string(csv) + ".trial.csv";
	} else {
		*error =
		    "KYTY_AB_TRIAL is set, but neither KYTY_AB_TRIAL_OUT nor KYTY_PERF_CSV names a file";
		return Read::Invalid;
	}
	// KYTY_PERF_CSV turns the debug counters on (and the panel with them); without it the trial's
	// counter columns would stay 0.
	config->enable_counters = !perf_csv;
	return Validate(*config, error) ? Read::Ok : Read::Invalid;
}

// ---- The trial ----

namespace {

// What a block's row is the difference of.
struct Edge {
	uint64_t tsc        = 0;
	uint64_t cycles     = 0;
	uint64_t thread     = 0;
	uint64_t draws      = 0;
	uint64_t dispatches = 0;
	uint64_t waits      = 0;
	uint64_t wait_ns    = 0;
	uint64_t upload     = 0;
};

struct State {
	std::mutex mutex; // The flips come from one thread; Start, Stop and Current from any.
	Config     config;
	Schedule   schedule;
	std::FILE* file  = nullptr;
	uint32_t   index = 0;     // The next flip's number inside its block.
	bool       open  = false; // A block runs (the mask has its combination).
	uint64_t   block = 0;
	uint32_t   combo = 0;
	Edge       start;
	int64_t    unix_ms = 0;
};

State                   g_state;
std::atomic<std::FILE*> g_file {nullptr}; // For the exit handlers.
std::atomic<uint64_t>   g_rows {0};

[[nodiscard]] Edge TakeEdge() noexcept {
	using DebugCounters::Counter;
	Edge edge;
	edge.tsc = Tsc::Ticks();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	ULONG64 cycles = 0;
	QueryThreadCycleTime(GetCurrentThread(), &cycles);
	edge.cycles = cycles;
	edge.thread = GetCurrentThreadId();
#endif
	// Get() adds what this thread still holds in its batch (the packet loop's BatchScope).
	edge.draws      = DebugCounters::Get(Counter::Draws);
	edge.dispatches = DebugCounters::Get(Counter::Dispatches);
	edge.waits      = DebugCounters::Get(Counter::GpuThreadWaits);
	edge.wait_ns    = DebugCounters::Get(Counter::GpuThreadWaitNs);
	edge.upload     = DebugCounters::Get(Counter::BufferUploadBytes);
	return edge;
}

void WriteRow(State& state, const Edge& end) noexcept {
	const Edge& start  = state.start;
	const auto  cycles = end.thread == start.thread ? Tsc::ToNs(end.cycles - start.cycles) : 0;
	std::fprintf(state.file, "%llu,%lld,%llu,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
	             static_cast<unsigned long long>(state.block),
	             static_cast<long long>(state.unix_ms),
	             static_cast<unsigned long long>(AbSwitch::Mask()), state.combo,
	             state.config.flips - state.config.skip,
	             static_cast<unsigned long long>(Tsc::ToNs(end.tsc - start.tsc)),
	             static_cast<unsigned long long>(cycles),
	             static_cast<unsigned long long>(end.draws - start.draws),
	             static_cast<unsigned long long>(end.dispatches - start.dispatches),
	             static_cast<unsigned long long>(end.waits - start.waits),
	             static_cast<unsigned long long>(end.wait_ns - start.wait_ns),
	             static_cast<unsigned long long>(end.upload - start.upload));
	const uint64_t rows = g_rows.fetch_add(1, std::memory_order_relaxed) + 1;
	if (rows % state.config.flush == 0) {
		// KYTY_AB_TRIAL_FLUSH: a process ended from outside keeps the rows up to here.
		std::fflush(state.file);
	}
	if (rows % CALIBRATE_ROWS == 0) {
		Tsc::Calibrate(); // Refines the factor over the time since the start; returns at once.
	}
}

void SetCombination(const Schedule& schedule, uint32_t combo) noexcept {
	(void)AbSwitch::Mask(); // KYTY_AB is read before the first change.
	auto mask = AbSwitch::g_mask.load(std::memory_order_relaxed);
	while (!AbSwitch::g_mask.compare_exchange_weak(mask, schedule.Apply(mask, combo),
	                                               std::memory_order_relaxed)) {
	}
}

void FlushAtExit() {
	if (auto* file = g_file.load(std::memory_order_acquire); file != nullptr) {
		std::fflush(file);
	}
}

} // namespace

bool Start(const Config& config, std::string* error) {
	if (!Validate(config, error)) {
		return false;
	}
	auto&            state = g_state;
	std::scoped_lock lock(state.mutex);
	if (state.file != nullptr) {
		*error = "a trial is running";
		return false;
	}
	std::FILE* file = std::fopen(config.out.c_str(), "wb");
	if (file == nullptr) {
		*error = "cannot write " + config.out;
		return false;
	}
	std::setvbuf(file, nullptr, _IOFBF, 1u << 16u);
	std::fprintf(file, "%s\n", CSV_HEADER);
	std::fflush(file);
	Tsc::Calibrate();
	const bool counters = config.enable_counters && !DebugCounters::Enabled();
	if (counters) {
		DebugCounters::SetEnabled(true);
	}
	state.config   = config;
	state.schedule = Schedule(config.factors, config.seed);
	state.index    = 0;
	state.open     = false;
	state.block    = 0;
	state.combo    = 0;
	state.file     = file;
	g_rows.store(0, std::memory_order_relaxed);
	g_file.store(file, std::memory_order_release);
	static bool handlers = false;
	if (!std::exchange(handlers, true)) {
		// A process that ends by itself keeps its last rows; one ended from outside does not.
		std::atexit(FlushAtExit);
		std::at_quick_exit(FlushAtExit);
	}
	std::printf("ab-trial: bits=%s flips=%u skip=%u out=%s seed=%llu flush=%u (%u factor%s, %u "
	            "combinations a round, TSC %.3f MHz%s)\n",
	            FormatFactors(config.factors).c_str(), config.flips, config.skip,
	            config.out.c_str(), static_cast<unsigned long long>(config.seed), config.flush,
	            state.schedule.Factors(), state.schedule.Factors() == 1 ? "" : "s",
	            state.schedule.Combinations(),
	            Tsc::NsPerTick() > 0.0 ? 1000.0 / Tsc::NsPerTick() : 0.0,
	            counters ? "; debug counters turned on" : "");
	std::fflush(stdout);
	Detail::g_active.store(1, std::memory_order_relaxed);
	return true;
}

void Stop() noexcept {
	auto&            state = g_state;
	std::scoped_lock lock(state.mutex);
	Detail::g_active.store(0, std::memory_order_relaxed);
	if (state.file == nullptr) {
		return;
	}
	g_file.store(nullptr, std::memory_order_release);
	std::fclose(state.file);
	state.file = nullptr;
	state.open = false;
}

bool Initialize() {
	static std::once_flag once;
	std::call_once(once, [] {
		Config      config;
		std::string error;
		const auto  read = ReadConfig(
            [](const char* name) -> const char* { return std::getenv(name); }, &config, &error);
		if (read == Read::Unset) {
			return;
		}
		if (read == Read::Invalid || !Start(config, &error)) {
			std::printf("ab-trial: %s: the trial stays off\n", error.c_str());
			std::fflush(stdout);
		}
	});
	return Active();
}

void OnFlip() noexcept {
	auto&            state = g_state;
	std::scoped_lock lock(state.mutex);
	if (state.file == nullptr) {
		return; // Stopped since the caller looked.
	}
	if (state.index == 0) {
		// The first flip of a block ends the block before it. Its row is written (and the file
		// flushed) here, between the two blocks' counted flips.
		if (state.open) {
			WriteRow(state, TakeEdge());
			state.block++;
		}
		state.combo = state.schedule.Next();
		SetCombination(state.schedule, state.combo);
		state.open = true;
	}
	if (state.index == state.config.skip) {
		state.unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		                    std::chrono::system_clock::now().time_since_epoch())
		                    .count();
		state.start = TakeEdge();
	}
	if (++state.index == state.config.flips) {
		state.index = 0;
	}
}

void Flush() noexcept {
	FlushAtExit();
}

Config Current() {
	auto&            state = g_state;
	std::scoped_lock lock(state.mutex);
	return state.file != nullptr ? state.config : Config {};
}

uint64_t Rows() noexcept {
	return g_rows.load(std::memory_order_relaxed);
}

} // namespace Common::AbTrial
