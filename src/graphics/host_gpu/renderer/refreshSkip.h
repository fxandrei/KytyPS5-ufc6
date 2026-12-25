#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_REFRESHSKIP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_REFRESHSKIP_H_

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>

// KYTY_REFRESH_SKIP (2026-12-24, default off; handoff/2026-12-23/combat-60/pkg-gpu, RESULT.md
// part 3): compute programs that store every texel of the grid they are dispatched over, into an
// image they never read. When such a program is dispatched over an image that is waiting for a
// refresh from guest bytes, that upload is dead: every texel of it is stored again before
// anything can read it. TextureCache::InitializeImage then leaves the upload out (class "cover").
// The proof is per recompiled module and was read off its SPIR-V, so a form names the module by
// the size and a hash of exactly those words.
namespace Libs::Graphics::RefreshSkip {

// For perf.csv: the mode of the texture cache that read the switch (0 off, 1 on, 2 verify, 3 ab),
// plus 4 with the alias class.
inline std::atomic<uint8_t> g_reported_mode {0};

// What a module's SPIR-V was proven to be; texels_x 0: nothing.
struct Cover {
	uint8_t texels_x  = 0;
	uint8_t texels_y  = 0;
	// Every store's alpha is the constant 1.0: a texel that still holds alpha 0 after the
	// dispatch was not stored (the poison test of KYTY_REFRESH_SKIP=verify).
	bool    alpha_one = false;
	[[nodiscard]] constexpr explicit operator bool() const noexcept { return texels_x != 0; }
};

// Of the module with this SPIR-V: every host invocation group (gx, gy, gz) stores, to the one
// image the module writes, all texels of [texels_x * gx, texels_x * (gx + 1)) x
// [texels_y * gy, texels_y * (gy + 1)) of the bound level, in the block every invocation ends
// with; the module holds no image read, no loop, no kill and one return.
struct CoverForm {
	uint64_t hash;  // The guest shader hash (CompiledShaderInfo::shader_hash).
	uint32_t words; // The module's SPIR-V words,
	uint64_t fnv;   // and their FNV-1a 64 (Fnv below), as the store holds them.
	Cover    cover;
};

// UFC 6 (PPSA23566, eboot 01.005.000).
inline constexpr std::array COVER_FORMS {
    // The dithered output pass (A2B10G10R10 at render resolution, one direct dispatch per flip of
    // (width / 8) x (height / 8) x 1 groups; 8x8 guest threads as two guest lanes per host
    // invocation, LocalSize 32x1x1). The SPIR-V is the same words in the exact float mode and in
    // KYTY_RELAXED_FLOAT=2; pkg-gpu/spirv/debfe11bb62494a5_0.spvasm:
    //   x = (WorkGroupID.x << 3) + (LocalInvocationIndex [+ 32]) % 8          (0..7, both lanes)
    //   y = (WorkGroupID.y << 3) + ((LocalInvocationIndex [+ 32]) / 8) % 8    (0..3 and 4..7)
    // one function, no call, no loop, one selection that only chooses values; its merge block
    // holds the module's two OpImageWrite, at (x & 0xffff, y & 0xffff) of each lane, to element
    // 0 of the one storage image (binding 31, never read: no OpImageRead, OpImageFetch or
    // sample of it), with alpha the constant 1.0, and then the only OpReturn.
    CoverForm {0xdebfe11bb62494a5ull, 2782, 0x4c2adc3ded59f7d8ull, {8, 8, true}},
};

[[nodiscard]] constexpr uint64_t Fnv(std::span<const uint32_t> words) noexcept {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (const uint32_t word: words) {
		for (uint32_t byte = 0; byte < 4; byte++) {
			hash ^= (word >> (byte * 8u)) & 0xffu;
			hash *= 0x100000001b3ull;
		}
	}
	return hash;
}

// The form of this module, or none. Hashes the words only for a guest shader a form names.
[[nodiscard]] constexpr Cover FindCover(uint64_t hash, std::span<const uint32_t> spirv) noexcept {
	for (const auto& form: COVER_FORMS) {
		if (form.hash == hash && form.words == spirv.size() && form.fnv == Fnv(spirv)) {
			return form.cover;
		}
	}
	return {};
}

// FindCover where a module is made (compiled or loaded from the store), with one line per module
// of a guest shader a form names: whether its words are the proven ones.
[[nodiscard]] inline Cover Lookup(uint64_t hash, std::span<const uint32_t> spirv,
                                  const char* origin) noexcept {
	for (const auto& form: COVER_FORMS) {
		if (form.hash != hash) {
			continue;
		}
		const auto cover = FindCover(hash, spirv);
		std::printf("refresh-skip: module of %016" PRIx64 " (%s) words=%zu fnv=%016" PRIx64
		            " %s\n",
		            hash, origin, spirv.size(), Fnv(spirv),
		            cover ? "is the proven cover form" : "is NOT the proven form: no skip for it");
		return cover;
	}
	return {};
}

} // namespace Libs::Graphics::RefreshSkip

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_REFRESHSKIP_H_ */
