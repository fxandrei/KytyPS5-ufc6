#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

} // namespace

namespace {
std::atomic<uint64_t> g_relaxed_float_sites {0};
std::atomic<uint64_t> g_host_flush_modules {0};
std::atomic<uint8_t>  g_reported_float_mode {0};
} // namespace

void ReportFloatMode(uint8_t mode) {
	g_reported_float_mode.store(mode, std::memory_order_relaxed);
}

uint8_t ReportedFloatMode() {
	return g_reported_float_mode.load(std::memory_order_relaxed);
}

uint64_t RelaxedFloatSites() {
	return g_relaxed_float_sites.load(std::memory_order_relaxed);
}

uint64_t HostFlushModules() {
	return g_host_flush_modules.load(std::memory_order_relaxed);
}

namespace Emitter {
void NoteRelaxedFloatSite() {
	g_relaxed_float_sites.fetch_add(1, std::memory_order_relaxed);
}

void NoteHostFlushModule() {
	g_host_flush_modules.fetch_add(1, std::memory_order_relaxed);
}
} // namespace Emitter

uint32_t LoopGuardLimit() {
	static const uint32_t limit = [] {
		const char* value = std::getenv("KYTY_LOOP_GUARD");
		const auto  parsed = value == nullptr ? 0ul : std::strtoul(value, nullptr, 0);
		// Stays below UINT32_MAX so the pass counter cannot wrap around to "under the limit".
		return static_cast<uint32_t>(std::min<unsigned long>(parsed, 0x7fffffffu));
	}();
	return limit;
}

LoopGuardFilter ParseLoopGuardFilter(const char* text) {
	LoopGuardFilter filter;
	if (text == nullptr) {
		return filter;
	}
	const std::string_view list = text;
	const auto separator = [](char c) { return c == ',' || c == ';' || c == ' ' || c == '\t'; };
	for (size_t start = 0; start < list.size();) {
		if (separator(list[start])) {
			start++;
			continue;
		}
		filter.selective = true;
		size_t end = start;
		while (end < list.size() && !separator(list[end])) {
			end++;
		}
		auto token = list.substr(start, end - start);
		start      = end;
		if (token.size() > 2 && token[0] == '0' && (token[1] == 'x' || token[1] == 'X')) {
			token.remove_prefix(2);
		}
		uint64_t   hash  = 0;
		const bool valid = !token.empty() && token.size() <= 16 &&
		                   std::ranges::all_of(token, [&](char c) {
			                   const auto digit = c >= '0' && c <= '9'   ? c - '0'
			                                      : c >= 'a' && c <= 'f' ? c - 'a' + 10
			                                      : c >= 'A' && c <= 'F' ? c - 'A' + 10
			                                                             : -1;
			                   hash = (hash << 4u) | static_cast<uint64_t>(digit);
			                   return digit >= 0;
		                   });
		if (valid) {
			filter.hashes.push_back(hash);
		} else {
			filter.rejected++;
		}
	}
	std::ranges::sort(filter.hashes);
	const auto duplicates = std::ranges::unique(filter.hashes);
	filter.hashes.erase(duplicates.begin(), duplicates.end());
	return filter;
}

const LoopGuardFilter& LoopGuardHashFilter() {
	static const LoopGuardFilter filter = [] {
		auto parsed = ParseLoopGuardFilter(std::getenv("KYTY_LOOP_GUARD_HASH"));
		if (parsed.selective) {
			std::printf("loop-guard: KYTY_LOOP_GUARD_HASH %s %zu program(s), %u token(s) rejected:",
			            LoopGuardLimit() != 0 ? "guards only" : "ignored (KYTY_LOOP_GUARD off),",
			            parsed.hashes.size(), parsed.rejected);
			for (const auto hash: parsed.hashes) {
				std::printf(" %016" PRIx64, hash);
			}
			std::printf("\n");
			std::fflush(stdout);
		}
		return parsed;
	}();
	return filter;
}

bool LoopGuardProgram(uint64_t hash) {
	if (LoopGuardLimit() == 0) {
		return false;
	}
	const auto& filter = LoopGuardHashFilter();
	return !filter.selective || std::ranges::binary_search(filter.hashes, hash);
}

bool LoopGuardHashListed(uint64_t hash) {
	return LoopGuardLimit() != 0 && LoopGuardHashFilter().selective &&
	       std::ranges::binary_search(LoopGuardHashFilter().hashes, hash);
}

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data, const Profile& profile,
                                  bool emit_debug_info) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {};
	EmitterState state(program, input_info, profile);
	state.push_data = push_data;
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u
	        ? 2u
	        : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	return state.builder.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
