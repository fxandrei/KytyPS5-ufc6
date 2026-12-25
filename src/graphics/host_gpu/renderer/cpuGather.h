#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CPUGATHER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CPUGATHER_H_

#include <array>
#include <cstdint>
#include <cstring>

// KYTY_CPU_GATHER (2026-12-24, default off): compute programs that only copy bytes. A dispatch of
// one, whose source bytes the CPU knows at that point of the command stream, is carried out by the
// command processor at that point instead of by the GPU (RenderExecutor::DispatchDirect), so its
// destination never becomes GPU-written memory a guest thread has to wait for.
namespace Libs::Graphics::CpuGather {

// With dispatch thread dimensions (threads x 1 x 1): thread i stores the `bytes` at
// source + i * step to destination + i * bytes; nothing else is read or written. `module` is the
// id of the recompiled module (PipelineCache::CompileModule: the hash of the stage, the shader
// hash, the static state, the buffer specialization and the function code), so another
// specialization of the same guest shader is not taken for this one.
struct Form {
	uint64_t hash;
	uint64_t module;
	uint32_t group_threads; // Guest threads of a group in x; y and z are 1.
	uint32_t step;
	uint32_t bytes;
};

// UFC 6 (PPSA23566, eboot 01.005.000). Read off the recompiled SPIR-V of the two modules
// (pkg-exactread/READY-3A.txt has the GLSL): buffer 0 is only loaded, buffer 1 only stored.
inline constexpr std::array FORMS {
    // Two dwords per thread, from record 4 * i of 8-byte records: the GPU timer values the game
    // reads at 0x903de3cfa after its own sync check.
    Form {0x64486d8e880dd547ull, 0x7a7bc77aa5e95f4dull, 16, 32, 8},
    // One dword per thread.
    Form {0x87ed4ea1bccbd79aull, 0xda3204eae0d32c56ull, 64, 4, 4},
};

// The carriers of KYTY_CPU_GATHER=ab and KYTY_CPU_FILL_DWORD=ab in the integrated build (build 8,
// 2026-12-24; the package's own exe used AbSwitch bits 40 and 39, which KYTY_SHADOW_RATE,
// KYTY_CP_WRITE_NOFAULT, KYTY_CHAIN_CLASS, KYTY_BDA_PROTECT_BATCH and KYTY_VBLANK_ALT ride). Each
// has a bit of its own, so one trial can have both as factors beside those. Neither bit is without
// a reader: the reader of each is switched off by another bit, which the default mask sets, and
// `ab` is on only while the carrier AND that bit are set (as KYTY_SRT_WAIT_FIX=ab with 56 and 57):
//   gather      bit 55 SMALL_DOWNLOAD_WINDOW: BufferCache's ReadbackWindow reads it only while
//               bits 57 (DOWNLOAD_WINDOW_4K) and 56 are clear. Set in the default mask.
//   fill dword  bit 53 TEXTURE_PLAN_MEMO: implied by bit 62 (TEXTURE_MEMO_WIDE). Clear in the
//               default mask. KYTY_FRAME_TRACE_TSC=ab rides it too (not in the same run).
inline constexpr uint32_t GATHER_AB_BIT           = 55;
inline constexpr uint32_t GATHER_AB_INERT_BIT     = 57;
inline constexpr uint32_t FILL_DWORD_AB_BIT       = 53;
inline constexpr uint32_t FILL_DWORD_AB_INERT_BIT = 62;

// The largest destination carried out here; a larger dispatch stays on the GPU.
inline constexpr uint64_t MAX_BYTES = 4096;

// The index in FORMS of the form of a shader hash, or FORMS.size().
[[nodiscard]] constexpr uint32_t Find(uint64_t hash) noexcept {
	uint32_t index = 0;
	while (index < FORMS.size() && FORMS[index].hash != hash) {
		++index;
	}
	return index;
}

// The bytes from the first to the last one the dispatch loads, and the bytes it stores.
[[nodiscard]] constexpr uint64_t SourceBytes(const Form& form, uint64_t threads) noexcept {
	return threads == 0 ? 0 : (threads - 1) * form.step + form.bytes;
}

[[nodiscard]] constexpr uint64_t DestinationBytes(const Form& form, uint64_t threads) noexcept {
	return threads * form.bytes;
}

// What the dispatch stores, from a copy of its SourceBytes.
inline void Copy(const Form& form, uint64_t threads, const uint8_t* source,
                 uint8_t* destination) noexcept {
	for (uint64_t thread = 0; thread < threads; ++thread) {
		std::memcpy(destination + thread * form.bytes, source + thread * form.step, form.bytes);
	}
}

} // namespace Libs::Graphics::CpuGather

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CPUGATHER_H_
