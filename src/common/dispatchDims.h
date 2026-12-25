#ifndef KYTY_COMMON_DISPATCH_DIMS_H_
#define KYTY_COMMON_DISPATCH_DIMS_H_

#include "common/abSwitch.h"
#include "common/debugCounters.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

// KYTY_DISPATCH_DIMS_GPU=1|verify|ab (c60-dargs, 2026-12-24; default off).
//
// A DISPATCH_INDIRECT with COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS carries THREAD counts.
// The command processor reads them on the CPU, converts them to group counts and dispatches
// directly; when a shader of the same or the previous frame wrote them, that read waits for the
// GPU. With the switch on, arguments whose bytes are GPU-written and not downloaded stay on the
// GPU: a one-group host compute step converts them to group counts in a scratch buffer and stores
// the thread counts into the dispatched shader's data, and the dispatch is a vkCmdDispatchIndirect
// from that scratch buffer. Nothing is predicted: the step reads the same bytes the download would.
// Arguments whose bytes are clean on the CPU take the path they always took. A dispatch one of
// whose consumers needs the dimensions on the CPU falls back to that path too (Outcome).
//   1       on
//   verify  on; after the fact the command processor also reads the arguments the old way, and
//           the step's inputs and outputs are read back and compared (one line and exit on a
//           difference)
//   ab      on while AbSwitch bit 53 is set, read at each dispatch (a carrier: the bit's own
//           reader, descriptors.cpp TEXTURE_PLAN_MEMO, is inert while bit 62 is set)
// KYTY_DISPATCH_DIMS_GPU_EVERY=<n> (default 16384, 0 = never): a counter line every n attempts.
namespace Common::DispatchDims {

enum class Mode : uint8_t { Off, On, Verify, Ab };

inline constexpr uint32_t AB_BIT = 53;

[[nodiscard]] constexpr Mode ParseMode(std::string_view value) noexcept {
	if (value == "1") return Mode::On;
	if (value == "verify") return Mode::Verify;
	if (value == "ab") return Mode::Ab;
	return Mode::Off;
}

// Thread groups that cover `threads` threads of one axis: the conversion of the direct path, of
// the host step (gpu_dispatch_dims.comp states it again in GLSL) and of the verification. A
// group size of 0 in the shader's registers counts as 1.
[[nodiscard]] constexpr uint32_t Groups(uint32_t threads, uint32_t group_size) noexcept {
	const uint32_t size = group_size > 1u ? group_size : 1u;
	return threads / size + (threads % size != 0u ? 1u : 0u);
}

// What became of a dispatch that reached the GPU path. Everything after Skipped is a fallback:
// nothing was recorded and the caller reads the arguments as before.
enum class Outcome : uint8_t {
	Taken,   // Recorded as an indirect dispatch.
	Skipped, // No shader, or a program that dispatches nothing: as on the CPU, nothing recorded.
	// Fallbacks.
	CallSource,      // GPU-selected callables: the plan is refreshed per dispatch.
	WorkgroupSource, // A descriptor count is read with a workgroup count as its index.
	MetaClear,       // Candidate of the metadata-clear recogniser (the CPU path never runs it for
	                 // a zero dimension).
	UniformFill,     // Candidate of the fill recogniser (needs the invocation count).
	SharedMemory,    // LDS in a storage buffer, sized by the group counts.
	OrderedAppend,   // Ordered-append GDS dispatch, split into groups by the CPU.
	Diagnostics,     // A diagnostic that prints or tests the dimensions is on.
	PushData,        // The module reads the thread extent from push constants.
	CpuGather,       // Integrated build 9: a program of KYTY_CPU_GATHER's forms while that switch
	                 // is set (its recogniser in DispatchDirect needs the dimensions).
	Count
};

inline constexpr std::array<const char*, static_cast<size_t>(Outcome::Count)> OUTCOME_NAMES {
    "taken",        "skipped",       "call_source",    "workgroup_source", "meta_clear",
    "uniform_fill", "shared_memory", "ordered_append", "diagnostics",      "push_data",
    "cpu_gather"};

[[nodiscard]] constexpr bool IsFallback(Outcome outcome) noexcept {
	return outcome > Outcome::Skipped;
}

struct State {
	std::array<std::atomic<uint64_t>, static_cast<size_t>(Outcome::Count)> outcomes {};
	std::atomic<uint64_t> attempts {0};
	std::atomic<uint64_t> verified {0};      // verify: dispatches compared, none different.
	std::atomic<uint64_t> self_modified {0}; // ... whose arguments the dispatch itself changed.
	std::atomic<uint64_t> zero {0};          // ... with a zero dimension (the CPU path skips).
	std::atomic<uint64_t> printed_at {0};
	// Tests: a mode that replaces the environment's, or -1.
	std::atomic<int> test_mode {-1};
};

inline State g_state;

[[nodiscard]] inline Mode ConfiguredMode() noexcept {
	static const Mode mode = [] {
		const char* value  = std::getenv("KYTY_DISPATCH_DIMS_GPU");
		const Mode  result = value != nullptr ? ParseMode(value) : Mode::Off;
		// Integrated build 9: bit 53 has three riders. Two of them as `ab` in one run switch
		// together and cannot be told apart in a trial.
		for (const char* other: {"KYTY_CPU_FILL_DWORD", "KYTY_FRAME_TRACE_TSC"}) {
			const char* text = std::getenv(other);
			if (result == Mode::Ab && text != nullptr && std::string_view(text) == "ab") {
				std::printf("dispatch-dims: KYTY_DISPATCH_DIMS_GPU=ab and %s=ab share AbSwitch "
				            "bit %u: they switch together\n",
				            other, AB_BIT);
				std::fflush(stdout);
			}
		}
		return result;
	}();
	const int test = g_state.test_mode.load(std::memory_order_relaxed);
	return test >= 0 ? static_cast<Mode>(test) : mode;
}

// Whether a dispatch with GPU-written arguments takes the GPU path now.
[[nodiscard]] inline bool Active() noexcept {
	const Mode mode = ConfiguredMode();
	return mode == Mode::On || mode == Mode::Verify ||
	       (mode == Mode::Ab && AbSwitch::Enabled(AB_BIT));
}

[[nodiscard]] inline std::string Describe(const char* when) {
	const auto load = [](const std::atomic<uint64_t>& value) {
		return static_cast<unsigned long long>(value.load(std::memory_order_relaxed));
	};
	static constexpr std::array MODES {"off", "1", "verify", "ab"};
	unsigned long long fallbacks = 0;
	for (size_t i = static_cast<size_t>(Outcome::Skipped) + 1; i < g_state.outcomes.size(); i++) {
		fallbacks += load(g_state.outcomes[i]);
	}
	char text[160];
	std::snprintf(text, sizeof(text),
	              "dispatch-dims: %s mode=%s attempts=%llu taken=%llu skipped=%llu fallback=%llu",
	              when, MODES[static_cast<size_t>(ConfiguredMode())], load(g_state.attempts),
	              load(g_state.outcomes[static_cast<size_t>(Outcome::Taken)]),
	              load(g_state.outcomes[static_cast<size_t>(Outcome::Skipped)]), fallbacks);
	std::string line = text;
	for (size_t i = static_cast<size_t>(Outcome::Skipped) + 1; i < g_state.outcomes.size(); i++) {
		std::snprintf(text, sizeof(text), " %s=%llu", OUTCOME_NAMES[i], load(g_state.outcomes[i]));
		line += text;
	}
	std::snprintf(text, sizeof(text), " verified=%llu self_modified=%llu zero=%llu",
	              load(g_state.verified), load(g_state.self_modified), load(g_state.zero));
	line += text;
	return line;
}

inline void Print(const char* when) {
	std::printf("%s\n", Describe(when).c_str());
	std::fflush(stdout);
}

// Counts one dispatch that reached the GPU path; prints the counters every
// KYTY_DISPATCH_DIMS_GPU_EVERY attempts and, once the path was reached, at exit.
inline void Note(Outcome outcome) {
	static const uint64_t every = [] {
		const char* value = std::getenv("KYTY_DISPATCH_DIMS_GPU_EVERY");
		std::atexit([] { Print("exit"); });
		std::at_quick_exit([] { Print("exit"); });
		return value != nullptr ? std::strtoull(value, nullptr, 0) : uint64_t {16384};
	}();
	g_state.outcomes[static_cast<size_t>(outcome)].fetch_add(1, std::memory_order_relaxed);
	using Counter = DebugCounters::Counter;
	DebugCounters::Add(outcome == Outcome::Taken     ? Counter::DispatchDimsGpuTaken
	                   : outcome == Outcome::Skipped ? Counter::DispatchDimsGpuSkipped
	                                                 : Counter::DispatchDimsGpuFallback);
	const uint64_t attempts = g_state.attempts.fetch_add(1, std::memory_order_relaxed) + 1;
	if (every != 0 && attempts - g_state.printed_at.load(std::memory_order_relaxed) >= every) {
		g_state.printed_at.store(attempts, std::memory_order_relaxed);
		Print("periodic");
	}
}

} // namespace Common::DispatchDims

#endif /* KYTY_COMMON_DISPATCH_DIMS_H_ */
