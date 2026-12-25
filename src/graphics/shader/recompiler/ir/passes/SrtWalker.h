#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <span>

namespace Libs::Graphics::ShaderRecompiler::IR {

using SrtMemoryReader = bool (*)(void* userdata, uint64_t address, std::span<uint32_t> values);

// Image descriptors at base + first + k * step, k < count, within size bytes that a sampled
// root selects by GPU-computed byte offset. The host keeps them resident instead of
// materializing them.
struct ImageHeapRequest {
	uint64_t             base  = 0;
	uint64_t             size  = 0;
	uint64_t             step  = 0;
	uint64_t             first = 0;
	uint64_t             count = 0;
	const ImageResource* root  = nullptr;
};

struct ImageHeapView {
	uint64_t                         slots      = 0; // Device address of one slot per heap dword.
	uint32_t                         slot_count = 0; // Keys past it select a trailing null slot.
	std::span<const DescriptorValue> kinds; // One representative descriptor per kind.
};

class ImageHeapSource {
public:
	// False when the host does not keep the table resident.
	virtual bool Acquire(const ImageHeapRequest& request, ImageHeapView& view) = 0;

protected:
	~ImageHeapSource() = default;
};

struct SrtRuntime {
	std::span<const uint32_t> user_data;
	uint64_t                  shader_base                = 0;
	void*                     userdata                   = nullptr;
	SrtMemoryReader           read_specialization_memory = nullptr;
	std::span<const uint32_t> workgroup_counts;
	uint64_t                  indirect_args_address = 0;
	ImageHeapSource*          image_heap            = nullptr;
};

class SrtReadCapture {
public:
	SrtReadCapture(SrtRuntime source, std::vector<std::pair<uint64_t, uint64_t>>& ranges):
	    m_source(source), m_ranges(ranges) {}
	SrtRuntime ObservedRuntime();

private:
	static bool Read(void* userdata, uint64_t address, std::span<uint32_t> values);

	SrtRuntime                                  m_source;
	std::vector<std::pair<uint64_t, uint64_t>>& m_ranges;
};

enum class RuntimeValueType { Any, Integer, ImmutableInteger };

bool ValidateRuntimeValue(const ResourcePlan& program, Value value,
                          RuntimeValueType type = RuntimeValueType::Any);
// Uniform across a compute wave, including values derived from its workgroup ID.
// This does not imply that the host can evaluate the value.
bool ValidateWaveUniformValue(const ResourcePlan& program, Value value);
// KYTY_SRT_WAIT_FIX as parsed: "off", "on", "verify", "verify-inject", "ab", or "ab-refused" (ab
// asked for while its carrier bit was live or shared). The first call parses the variable, with
// the AbSwitch mask of that moment, as the first guarded load of GPU-written bytes would. For
// tests and diagnostics.
[[nodiscard]] const char* SrtWaitFixState() noexcept;
// Compiles the plan's x86 walker. Without values it walks the plan's resources; otherwise it
// only evaluates the values, with every block reachable.
void CompileSrtWalker(ResourcePlan& plan, std::span<const Value> values = {});
// Runs the walker. flat receives the scalar reads of reachable blocks and reads, when non-null,
// one DWORD range per guest load. False when a reachable read is unknown.
bool WalkSrt(const ResourcePlan& plan, const SrtRuntime& runtime, std::vector<uint32_t>& flat,
             std::vector<std::pair<uint64_t, uint64_t>>* reads);
// Results of the last walk; false when unknown.
bool WalkedValue(const ResourcePlan& plan, Value value, uint32_t& result);
bool WalkedDescriptor(const ResourcePlan& plan, uint32_t source, DescriptorValue& result);
bool WalkedActive(const ResourcePlan& plan, uint32_t source);
bool WalkedImageActive(const ResourcePlan& plan, uint32_t image);
// KYTY_WALKER_BATCH: totals since the start (tests, and the line at exit). Compile time: walker
// variants compiled with tables, their table runs, the reads in the tables, and the scalar SRT
// reads of those variants that stayed code. Run time, counted without a lock: table reads whose
// value was already evaluated, whose page was not the cached one, that went through the read
// helper, and that had an address above 48 bits (the walk fails).
struct SrtWalkerBatchTotals {
	uint64_t walkers      = 0;
	uint64_t runs         = 0;
	uint64_t table_reads  = 0;
	uint64_t code_reads   = 0;
	uint64_t evaluated    = 0;
	uint64_t page_misses  = 0;
	uint64_t helper_reads = 0;
	uint64_t unknown      = 0;
};
[[nodiscard]] SrtWalkerBatchTotals SrtWalkerBatchStats() noexcept;
// Length of the guest load at rip if it belongs to the walker running on this thread, else 0.
// The exception handler completes such a load from the backing, else as a zero read.
uint32_t SrtWalkerLoadLength(uint64_t rip);
// AbSwitch SRT_PREWALK_MEMO support (GPU thread): unknown optional loads of the last walk; loads the
// exception handler completed as zero (counted since start, see NoteSrtWalkerSkippedLoad); and the
// walker's own page test (true when the page faults on guest reads, i.e. it holds GPU-written bytes).
uint32_t SrtWalkerLastOptionalUnknowns() noexcept;
uint64_t SrtWalkerSkippedLoads() noexcept;
void     NoteSrtWalkerSkippedLoad() noexcept;
// Walker loads from pages that fault on guest reads (GPU-written bytes), counted since start on
// all threads: the slow-path reads with SRT_LOAD_CHECK and the exception handler's walker branch.
// KYTY_DRAW_PREP uses the difference around a preparation (a worker would refuse such a draw).
uint64_t SrtWalkerGuardedLoads() noexcept;
void     NoteSrtWalkerGuardedLoad() noexcept;
bool     SrtPageReadWatched(uint64_t address) noexcept;
// The user-data DWORDs the plan's walker reads (bit i = DWORD i); false when one is >= 64.
bool     SrtWalkerUserDataMask(const ResourcePlan& plan, uint64_t& mask) noexcept;

// Scratch byte layout the resource-materialization memo reads (SrtWalker.cpp:153-169): nine DWORDs
// per descriptor source (eight descriptor words plus the walker's `known` gate), one activity byte
// per source then per image, padded to eight bytes. WalkedResourceKey is the whole-plan memo key
// [0, OutputOffset(plan)); it does not cover the flat SRT slots, the walked outputs or the walker's
// own state, which are all refreshed independently of the memo.
inline constexpr uint32_t WalkedDescriptorStride = 9u * sizeof(uint32_t);

inline uint32_t WalkedActiveOffset(const ResourcePlan& plan) {
	return static_cast<uint32_t>(plan.descriptor_sources.size()) * WalkedDescriptorStride;
}

inline uint32_t WalkedOutputOffset(const ResourcePlan& plan) {
	const auto active = plan.descriptor_sources.size() + plan.info.images.size();
	return (WalkedActiveOffset(plan) + static_cast<uint32_t>(active) + 7u) & ~7u;
}

inline std::span<const uint8_t> WalkedResourceKey(const ResourcePlan& plan) {
	return {reinterpret_cast<const uint8_t*>(plan.srt_scratch.data()), WalkedOutputOffset(plan)};
}

// Nonnegative affine coefficients: element zero is constant, remaining elements are
// caller-selected leaves. Runtime range proofs must additionally exclude U32 wrap.
template <size_t Size>
std::optional<std::array<uint64_t, Size>> AffineIndex(
    Value value, const auto& resolve, const auto& leaf, uint32_t depth = 0) {
	value = resolve(value);
	if (depth > 32u || value.GetType() != Type::U32) return {};
	std::array<uint64_t, Size> result {};
	if (value.IsImmediate()) {
		result[0] = value.U32();
		return result;
	}
	if (const auto index = leaf(value)) {
		result[*index] = 1u;
		return result;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return {};
	const auto op = inst->GetOpcode();
	if (op != ValueOpcode::IAdd32 && op != ValueOpcode::IMul32 &&
	    op != ValueOpcode::ShiftLeftLogical32) return {};
	auto left = AffineIndex<Size>(inst->Arg(0), resolve, leaf, depth + 1u);
	auto right = AffineIndex<Size>(inst->Arg(1), resolve, leaf, depth + 1u);
	if (!left || !right) return {};
	const auto constant = [](const auto& coefficients) {
		return std::ranges::all_of(std::span(coefficients).subspan(1u),
		                          [](uint64_t coefficient) { return coefficient == 0u; });
	};
	if (op == ValueOpcode::IMul32 && !constant(*right)) std::swap(left, right);
	if (op != ValueOpcode::IAdd32 && !constant(*right)) return {};
	if (op == ValueOpcode::ShiftLeftLogical32) {
		if ((*right)[0] >= 32u) return {};
		(*right)[0] = uint64_t {1} << (*right)[0];
	}
	for (size_t index = 0; index < Size; ++index) {
		(*left)[index] = op == ValueOpcode::IAdd32
		    ? (*left)[index] + (*right)[index] : (*left)[index] * (*right)[0];
		if ((*left)[index] > UINT32_MAX) return {};
	}
	return left;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_ */
