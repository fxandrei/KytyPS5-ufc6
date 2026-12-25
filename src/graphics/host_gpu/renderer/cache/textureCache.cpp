#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/abSwitch.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/coverageTrace.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/metaClearDiag.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/chainClass.h"
#include "graphics/host_gpu/renderer/refreshSkip.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "graphics/host_gpu/renderer/shadowRate.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <tuple>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

namespace Libs::Graphics {

// KYTY_GPU_MARKERS (diagnostic, 2026-11-21): GPU time of the emulator's own image work, keyed by
// kind and size class, next to the guest markers. Zero cost without the variable (BeginGpuMarker
// returns UINT32_MAX). An interval that spans a submit also contains the gap between the two
// command buffers.
static std::string EmuMarkerName(const char* kind, uint64_t bytes) {
	constexpr uint64_t MiB    = 1024ull * 1024ull;
	const char*        bucket = bytes < MiB        ? "<1MB"
	                            : bytes < 8 * MiB  ? "1-8MB"
	                            : bytes < 32 * MiB ? "8-32MB"
	                                               : "32MB+";
	return std::string(kind) + " " + bucket;
}

// KYTY_DIAG_IMAGE_LOSS=1 (2026-11-20 tile-corruption investigation): report images whose GPU-written
// contents are discarded (unmapped without a download) or overwritten by a CPU-dirty refresh.
static bool DiagImageLoss() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DIAG_IMAGE_LOSS");
		return value != nullptr && *value == '1';
	}();
	return enabled;
}

// KYTY_TRACE_COVERAGE: inside its window every loss is reported (per-second rate cap only, also
// without KYTY_DIAG_IMAGE_LOSS); outside it only KYTY_DIAG_IMAGE_LOSS=1 reports, capped at 3000.
static bool ImageLossWanted() {
	return DiagImageLoss() || Common::CoverageTrace::Enabled();
}

static void ReportImageLoss(const char* what, const ImageInfo& info, bool gpu_modified,
                            bool buffer_modified, bool cpu_dirty) {
	namespace CT = Common::CoverageTrace;
	if (CT::Enabled() && CT::InWindowSlow()) {
		double now = 0.0;
		if (!CT::Admit(CT::Site::ImageLoss, 0, &now)) return;
		CT::Print(CT::Site::ImageLoss, now,
		          fmt::format("{} addr={:#018x} size={:#x} fmt={} extent={}x{}x{} tile={} "
		                      "gpu_mod={} buf_mod={} cpu_dirty={}",
		                      what, info.data.address, info.data.size,
		                      static_cast<uint32_t>(info.pixel_format), info.extent.width,
		                      info.extent.height, info.extent.depth,
		                      static_cast<uint32_t>(info.tile_mode), gpu_modified ? 1 : 0,
		                      buffer_modified ? 1 : 0, cpu_dirty ? 1 : 0));
		return;
	}
	if (!DiagImageLoss()) return;
	static std::atomic<uint32_t> reports {0};
	if (reports.fetch_add(1, std::memory_order_relaxed) >= 3000) return;
	std::printf("image-loss: %s t=%.3f addr=0x%016" PRIx64 " size=0x%" PRIx64
	            " fmt=%u extent=%ux%ux%u tile=%u gpu_mod=%d buf_mod=%d cpu_dirty=%d\n",
	            what,
	            std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
	                .count(),
	            info.data.address, info.data.size, static_cast<uint32_t>(info.pixel_format),
	            info.extent.width, info.extent.height, info.extent.depth,
	            static_cast<uint32_t>(info.tile_mode), gpu_modified ? 1 : 0,
	            buffer_modified ? 1 : 0, cpu_dirty ? 1 : 0);
	std::fflush(stdout);
}


namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;

// Hashes at most one tracker page of guest backing.
[[nodiscard]] uint64_t HashBackingMemory(uint64_t address, uint64_t size) {
	std::array<uint8_t, TRACKER_PAGE_SIZE> bytes;
	if (!LibKernel::Memory::TryReadBacking(address, bytes.data(), size)) {
		EXIT("TextureCache: failed to hash guest backing\n");
	}
	return XXH3_64bits(bytes.data(), size);
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                    vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : code == 0x20) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

// KYTY_TRACE_WRITES=<n>: print the first n distinct images refreshed from guest memory.
void TraceTextureRefresh(const ImageInfo& info, bool from_gpu) {
	static const int limit = [] {
		const char* value = std::getenv("KYTY_TRACE_WRITES");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	if (limit <= 0) {
		return;
	}
	static std::set<std::pair<uint64_t, bool>> seen;
	if (static_cast<int>(seen.size()) >= limit ||
	    !seen.emplace(info.data.address, from_gpu).second) {
		return;
	}
	std::printf("texture refresh (%s) 0x%" PRIx64 " %ux%ux%u %s %s, %" PRIu64 " KiB\n",
	            from_gpu ? "gpu buffer write" : "cpu write", info.data.address, info.extent.width,
	            info.extent.height, info.resources.layers, vk::to_string(info.pixel_format).c_str(),
	            info.IsTiled() ? "tiled" : "linear", info.data.size / 1024);
}

// KYTY_VMA_HEAP_STATS=1 (diagnostic, 2026-12-07): every 5 s, "tex-refresh:" totals and the 12
// largest "tex-refresh-group:" lines of the images InitializeImage filled from guest data: extent,
// format, source (a GPU buffer write over the image, or CPU writes) and whether the image was new.
// Menus and cutscenes at 4K refresh 8-11 GB/s (2026-12-07 runs); this names what is refreshed.
void NoteTextureRefresh(const Image& image, bool from_gpu) {
	static const bool enabled = [] {
		const auto* setting = std::getenv("KYTY_VMA_HEAP_STATS");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	if (!enabled) {
		return;
	}
	struct Key {
		uint32_t   width  = 0;
		uint32_t   height = 0;
		uint32_t   layers = 0;
		vk::Format format = vk::Format::eUndefined;
		bool       tiled  = false;
		bool       gpu    = false;
		bool       fresh  = false;
		auto       operator<=>(const Key&) const = default;
	};
	struct Value {
		uint64_t count = 0;
		uint64_t bytes = 0;
	};
	static std::mutex                                   mutex;
	static std::map<Key, Value>                         groups;
	static std::unordered_set<uint64_t>                 seen;
	static std::chrono::steady_clock::time_point        last = std::chrono::steady_clock::now();
	std::scoped_lock                                    lock {mutex};
	const bool fresh = seen.insert(image.serial).second;
	auto&      value = groups[Key {image.info.extent.width, image.info.extent.height,
                                image.info.resources.layers, image.info.pixel_format,
                                image.info.IsTiled(), from_gpu, fresh}];
	value.count++;
	value.bytes += image.info.data.size;
	const auto now = std::chrono::steady_clock::now();
	if (now - last < std::chrono::seconds(5)) {
		return;
	}
	const double seconds = std::chrono::duration<double>(now - last).count();
	last                 = now;
	uint64_t     totals[2][2] {}; // [gpu][fresh] bytes
	uint64_t     count = 0;
	std::vector<std::pair<Key, Value>> sorted(groups.begin(), groups.end());
	for (const auto& [key, v]: sorted) {
		totals[key.gpu ? 1 : 0][key.fresh ? 1 : 0] += v.bytes;
		count += v.count;
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	constexpr double MiB = 1024.0 * 1024.0;
	std::printf("tex-refresh: unix_ms=%lld seconds=%.1f n=%llu gpu_new_mb=%.0f gpu_old_mb=%.0f "
	            "cpu_new_mb=%.0f cpu_old_mb=%.0f\n",
	            static_cast<long long>(unix_ms), seconds, static_cast<unsigned long long>(count),
	            static_cast<double>(totals[1][1]) / MiB, static_cast<double>(totals[1][0]) / MiB,
	            static_cast<double>(totals[0][1]) / MiB, static_cast<double>(totals[0][0]) / MiB);
	for (size_t i = 0; i < sorted.size() && i < 12; i++) {
		const auto& [key, v] = sorted[i];
		std::printf("tex-refresh-group: unix_ms=%lld %ux%ux%u %s %s %s %s n=%llu mb=%.1f\n",
		            static_cast<long long>(unix_ms), key.width, key.height, key.layers,
		            vk::to_string(key.format).c_str(), key.tiled ? "tiled" : "linear",
		            key.gpu ? "gpu" : "cpu", key.fresh ? "new" : "old",
		            static_cast<unsigned long long>(v.count), static_cast<double>(v.bytes) / MiB);
	}
	std::fflush(stdout);
	groups.clear();
}

// KYTY_STALE_REFRESH (2026-12-23; handoff/2026-12-23/fix-designs/stale-refresh), read once.
// "census" or "census,<n>" (n: examples printed per outcome, at most 4096, default 16) selects the
// census. Unset or empty: off, and nothing is printed. Any other value is off as well and prints
// one line saying so ("off" and "0" name the off path; "1" and "verify" are not implemented by the
// census step). The line records the mode and the A/B bit for the run's identity (review D4): the
// census gates no decision, so KYTY_STALE_REFRESH_AB_BIT is only echoed.
struct StaleRefreshSetting {
	bool     census   = false;
	uint32_t examples = 16;
};

const StaleRefreshSetting& StaleRefreshEnv() {
	static const StaleRefreshSetting setting = [] {
		StaleRefreshSetting result;
		const char*         value = std::getenv("KYTY_STALE_REFRESH");
		if (value == nullptr || value[0] == '\0') {
			return result;
		}
		static constexpr char census[] = "census";
		constexpr size_t      length   = sizeof(census) - 1;
		const char*           ab_bit   = std::getenv("KYTY_STALE_REFRESH_AB_BIT");
		if (std::strncmp(value, census, length) == 0 &&
		    (value[length] == '\0' || value[length] == ',')) {
			result.census = true;
			if (value[length] == ',') {
				result.examples = static_cast<uint32_t>(
				    std::min<unsigned long long>(std::strtoull(value + length + 1, nullptr, 10), 4096));
			}
			std::printf("stale-refresh: mode=census examples_per_outcome=%u ab_bit=%s (not used: the "
			            "census skips, clears and verifies nothing; every refresh runs)\n",
			            result.examples, ab_bit != nullptr ? ab_bit : "none");
		} else if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0) {
			std::printf("stale-refresh: mode=off ab_bit=%s\n", ab_bit != nullptr ? ab_bit : "none");
		} else {
			std::printf("stale-refresh: mode=off ab_bit=%s (KYTY_STALE_REFRESH=%s is not "
			            "implemented; only \"census\" is)\n",
			            ab_bit != nullptr ? ab_bit : "none", value);
		}
		std::fflush(stdout);
		return result;
	}();
	return setting;
}

// Keys of the "stale-refresh:" lines, in the order of TextureCache::StalePath, StaleRule and
// StaleFlaw (CensusFirstUse checks the sizes).
constexpr std::array<const char*, 12> StalePathNames {"other",   "rt",      "rtmeta", "meta",
                                                      "storage", "texture", "depth",  "update",
                                                      "pclear",  "copysrc", "expand", "overlap"};
constexpr std::array<const char*, 10> StaleRuleNames {"hit",      "inel",     "readback", "noowner",
                                                      "notwin",   "uncov",    "expnewer", "wunknown",
                                                      "wnewer",   "wmerge"};
constexpr std::array<const char*, 9>  StaleFlawNames {"absent",   "stencil",   "bufmod",
                                                      "cpudirty", "notgpu",    "exported",
                                                      "copyonly", "untracked", "queued"};
constexpr std::array<const char*, 4>  StaleWriteNames {"none", "known", "merge", "unknown"};

// KYTY_REFRESH_SKIP (2026-12-24; textureCache.h), read once: "1", "verify" or "ab", each
// optionally followed by ",alias". Unset, empty or "0": off, and nothing is printed. Any other
// value is off as well and prints one line saying so. KYTY_REFRESH_SKIP_VERIFY=<first>,<every>
// sets which cover events verify reads back: the first <first>, then every <every>-th (16,32:
// each read-back is a download of the whole image).
struct RefreshSkipSetting {
	TextureCache::RefreshSkipMode mode         = TextureCache::RefreshSkipMode::Off;
	bool                          alias        = false;
	uint32_t                      verify_first = 16;
	uint32_t                      verify_every = 32;
};

const RefreshSkipSetting& RefreshSkipEnv() {
	static const RefreshSkipSetting setting = [] {
		using Mode = TextureCache::RefreshSkipMode;
		RefreshSkipSetting result;
		const char*        value = std::getenv("KYTY_REFRESH_SKIP");
		if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
			return result;
		}
		const std::string_view text {value};
		const auto             comma = text.find(',');
		const auto             mode  = text.substr(0, comma);
		const auto             rest  = comma == std::string_view::npos ? std::string_view {}
		                                                                : text.substr(comma + 1);
		if (mode == "1") {
			result.mode = Mode::On;
		} else if (mode == "verify") {
			result.mode = Mode::Verify;
		} else if (mode == "ab") {
			result.mode = Mode::Ab;
		}
		if (result.mode == Mode::Off || !(rest.empty() || rest == "alias")) {
			std::printf("refresh-skip: off (KYTY_REFRESH_SKIP=%s is not 1, verify or ab, each "
			            "optionally with \",alias\")\n",
			            value);
			std::fflush(stdout);
			return RefreshSkipSetting {};
		}
		result.alias = rest == "alias";
		if (const char* sampling = std::getenv("KYTY_REFRESH_SKIP_VERIFY"); sampling != nullptr) {
			char*      end   = nullptr;
			const auto first = std::strtoull(sampling, &end, 10);
			if (end != sampling && *end == ',') {
				result.verify_first = static_cast<uint32_t>(std::min<unsigned long long>(first, 1u << 20));
				result.verify_every = static_cast<uint32_t>(std::clamp<unsigned long long>(
				    std::strtoull(end + 1, nullptr, 10), 1, 1u << 20));
			}
		}
		static constexpr const char* names[] {"off", "on", "verify", "ab"};
		std::printf("refresh-skip: mode=%s classes=cover%s", names[static_cast<size_t>(result.mode)],
		            result.alias ? ",alias (alias is NOT exact: a picture trial)" : "");
		if (result.mode == Mode::Verify) {
			std::printf(" verify: cover events are uploaded as always; the first %u and then every "
			            "%u-th are cleared to alpha 0 before their dispatch and read back after it%s",
			            result.verify_first, result.verify_every,
			            result.alias ? "; each alias event is cleared to magenta instead of uploaded"
			                         : "");
		} else if (result.mode == Mode::Ab) {
			std::printf(" skipping only while AbSwitch bit %u is set (its own reader is off)",
			            Common::AbSwitch::PARTIAL_IMAGE_WRITES);
		}
		std::printf("\n");
		std::fflush(stdout);
		return result;
	}();
	return setting;
}

// KYTY_REFRESH_SKIP=verify: where a texel of this format holds its alpha.
struct AlphaBits {
	uint32_t texel = 0; // Bytes per texel; 0: no alpha the check knows.
	uint32_t at    = 0; // The byte offset of the little-endian word that holds it,
	uint32_t bytes = 0; // that word's size,
	uint64_t mask  = 0; // and the alpha bits in it.
};

constexpr AlphaBits AlphaBitsOf(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32: return {4, 0, 4, 0xc0000000u};
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb: return {4, 0, 4, 0xff000000u};
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR16G16B16A16Unorm: return {8, 6, 2, 0xffffu};
		case vk::Format::eR32G32B32A32Sfloat: return {16, 12, 4, 0xffffffffu};
		default: return {};
	}
}

constexpr bool IsIntegerColor(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eR8Uint:
		case vk::Format::eR8Sint:
		case vk::Format::eR8G8Uint:
		case vk::Format::eR8G8Sint:
		case vk::Format::eR8G8B8A8Uint:
		case vk::Format::eR8G8B8A8Sint:
		case vk::Format::eR16Uint:
		case vk::Format::eR16Sint:
		case vk::Format::eR16G16Uint:
		case vk::Format::eR16G16Sint:
		case vk::Format::eR16G16B16A16Uint:
		case vk::Format::eR16G16B16A16Sint:
		case vk::Format::eR32Uint:
		case vk::Format::eR32Sint:
		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32Sint:
		case vk::Format::eR32G32B32A32Uint:
		case vk::Format::eR32G32B32A32Sint:
		case vk::Format::eA2B10G10R10UintPack32:
		case vk::Format::eA2R10G10B10UintPack32: return true;
		default: return false;
	}
}

// KYTY_REFRESH_CENSUS (2026-12-24; handoff/2026-12-23/combat-60/pkg-gpu), read once. "1",
// "1,<window seconds>" or "1,<window seconds>,<examples per row>" turns the census on (defaults 5
// and 2; 1..3600 seconds, at most 64 examples). Unset, empty or "0": off, and nothing is printed.
// Any other value is off as well and prints one line saying so.
struct RefreshCensusSetting {
	bool     on       = false;
	uint32_t seconds  = 5;
	uint32_t examples = 2;
};

const RefreshCensusSetting& RefreshCensusEnv() {
	static const RefreshCensusSetting setting = [] {
		RefreshCensusSetting result;
		const char*          value = std::getenv("KYTY_REFRESH_CENSUS");
		if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
			return result;
		}
		if (value[0] == '1' && (value[1] == '\0' || value[1] == ',')) {
			result.on = true;
			if (value[1] == ',') {
				char*      end     = nullptr;
				const auto seconds = std::strtoull(value + 2, &end, 10);
				if (end != value + 2) {
					result.seconds =
					    static_cast<uint32_t>(std::clamp<unsigned long long>(seconds, 1, 3600));
				}
				if (*end == ',') {
					result.examples = static_cast<uint32_t>(
					    std::min<unsigned long long>(std::strtoull(end + 1, nullptr, 10), 64));
				}
			}
			std::printf("refresh-census: on window_s=%u examples_per_row=%u (it counts and prints; "
			            "every refresh runs as without it)\n",
			            result.seconds, result.examples);
		} else {
			std::printf("refresh-census: off (KYTY_REFRESH_CENSUS=%s is not 1[,<window seconds>"
			            "[,<examples per row>]])\n",
			            value);
		}
		std::fflush(stdout);
		return result;
	}();
	return setting;
}

// Keys of the "refresh-census" lines, in the order of TextureCache::RefreshKind (CensusRefresh
// checks the size).
constexpr std::array<const char*, 11> RefreshKindNames {"cpu",    "first", "lost",  "none",
                                                        "dlonly", "fill1", "fill",  "bind1",
                                                        "bind",   "copy",  "mixed"};
constexpr std::array<const char*, 8>  RefreshStageNames {"??", "vs", "ps", "cs",
                                                         "ms", "ls", "hs", "ds"};

// Build 3: the stage of a row whose user is the pixel shader of the draw that asked.
constexpr uint8_t RefreshDrawStage = 0xfe;

const char* RefreshStageName(uint8_t stage) {
	if (stage == RefreshDrawStage) {
		return "draw-ps";
	}
	return stage < RefreshStageNames.size() ? RefreshStageNames[stage] : "-";
}

// "-": no draw noted. Else what the draw that asked does, a letter per fact, each followed by 0
// or 1: b blending on a written slot, k the pixel shader can discard, t depth or stencil test, m
// a written slot has a partial write mask, s the scissor holds the whole image, r one
// rectangle-list primitive. A draw stores every texel of the target without reading it only with
// b0 k0 t0 m0 s1 and a primitive that covers the scissor (r1 is the usual full-screen one).
std::string RefreshDrawText(uint8_t draw) {
	if ((draw & TextureCache::RefreshDrawKnown) == 0) {
		return "-";
	}
	const auto bit = [&](uint8_t flag) { return (draw & flag) != 0 ? '1' : '0'; };
	return fmt::format("b{}k{}t{}m{}s{}r{}", bit(TextureCache::RefreshDrawBlend),
	                   bit(TextureCache::RefreshDrawKill), bit(TextureCache::RefreshDrawTest),
	                   bit(TextureCache::RefreshDrawMasked), bit(TextureCache::RefreshDrawScissor),
	                   bit(TextureCache::RefreshDrawRect));
}

// "s": a sampled (texture) binding; "r", "w", "rw": what the shader does with a storage image;
// "-": not a shader's image binding (a draw's target, the image heap, internal copies).
const char* RefreshAccessName(uint8_t access, bool sampled) {
	if (sampled) {
		return "s";
	}
	switch (access & (TextureCache::RefreshRead | TextureCache::RefreshWritten)) {
		case TextureCache::RefreshRead | TextureCache::RefreshWritten: return "rw";
		case TextureCache::RefreshWritten: return "w";
		case TextureCache::RefreshRead: return "r";
		default: return "-";
	}
}

} // namespace

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache,
                           ResolveCache& resolve_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_resolve_cache(resolve_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
	if (const auto& stale = StaleRefreshEnv(); stale.census) [[unlikely]] {
		EnableStaleCensus(stale.examples);
	}
	if (const auto& census = RefreshCensusEnv(); census.on) [[unlikely]] {
		EnableRefreshCensus(census.seconds, census.examples);
	}
	if (const auto& skip = RefreshSkipEnv(); skip.mode != RefreshSkipMode::Off) [[unlikely]] {
		EnableRefreshSkip(skip.mode, skip.alias, skip.verify_first, skip.verify_every);
	}
	if (m_graphics.CanReportMemoryUsage()) {
		constexpr int64_t GiB = 1024ll * 1024 * 1024;
		const auto        budget =
		    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		m_pressure_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB), GiB + GiB / 2));
		m_critical_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 2 * threshold / 10, budget - GiB / 2), 3 * GiB));
		m_trigger_gc_memory = static_cast<uint64_t>(std::max<int64_t>((budget - threshold) / 2, 0));
		// KYTY_IMAGE_RECLAIM: from the pressure line on, a freed image is destroyed by its caller
		// instead of waiting for the reclaim worker. One store; nothing reads it with the switch
		// off.
		m_graphics.SetImageReclaimCeiling(m_pressure_gc_memory);
	}
}

TextureCache::~TextureCache() {
	if (m_refresh_skip.mode != RefreshSkipMode::Off) {
		refresh_skip_on = false; // KYTY_REFRESH_SKIP: no cache reads the hints any more.
		RefreshSkip::g_reported_mode.store(0);
	}
	if (m_refresh_census != nullptr) {
		refresh_census_on = false; // KYTY_REFRESH_CENSUS: no cache reads refresh_user any more.
		refresh_user      = {};
	}
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	RegisterImage(id);
	return id;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	++m_structure_generation;
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
	});
	++m_image_starts[image.info.data.address];
	const auto bucket = StartBucket(image.info.data.address);
	if (m_start_bucket_counts[bucket]++ == 0) {
		m_start_bucket_bits[bucket / 64u] |= uint64_t {1} << (bucket % 64u);
	}
	image.registered = true;
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	m_resolve_cache.Invalidate();
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	++m_structure_generation;
	image.HeapChanged();
	UntrackImage(id);
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
	});
	const auto start = m_image_starts.find(image.info.data.address);
	if (start == m_image_starts.end()) {
		EXIT("TextureCache: image missing from start index\n");
	}
	if (--start->second == 0) {
		m_image_starts.erase(start);
	}
	const auto bucket = StartBucket(image.info.data.address);
	if (--m_start_bucket_counts[bucket] == 0) {
		m_start_bucket_bits[bucket / 64u] &= ~(uint64_t {1} << (bucket % 64u));
	}
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= image.AccountedSize();
	image.registered = false;
	m_resolve_cache.Invalidate();
}

void TextureCache::DeleteImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			if (m_slot_images[association].stencil_storage) {
				DetachStencilStorage(association);
			} else {
				FreeImage(association);
			}
		}
	}
	m_download_images.erase(id);
	if (image.info.IsDepth() && !image.depth_id) {
		// HTile clear state belongs to the guest depth surface, not to one native image: UFC 6
		// alternates D32 and D32S8 bindings with separate HTiles and clears each while the other
		// is bound. Keep the state while another HTile depth image of the surface remains; a
		// non-depth replacement still drops it. Entries another surface rebound are its own.
		const auto surface  = image.info.data.address;
		bool       retained = false;
		ForEachImageInRegion(surface, image.info.data.size, [&](ImageId other, Image& owner) {
			retained |= other != id && owner.registered && !owner.depth_id &&
			            owner.info.IsDepth() &&
			            owner.info.metadata.kind == ImageMetadataKind::Htile &&
			            owner.info.data.address == surface;
		});
		if (!retained) {
			ForgetMetaMemo();
			std::erase_if(m_surface_metas, [&](const auto& metadata) {
				return metadata.second.depth_address == surface &&
				       (!metadata.second.owner || metadata.second.owner == id);
			});
		}
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::FreeImage(ImageId id) {
	m_slot_images[id].ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	if (!image.registered) {
		return;
	}
	if (Common::AbSwitch::Enabled(Common::AbSwitch::LRU_TOUCH_MEMO)) {
		if (image.lru_tick >= m_gc_tick) {
			return;
		}
		image.lru_tick = m_gc_tick;
	}
	m_lru_cache.Touch(image.lru_id, m_gc_tick);
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
	} else {
		if (image_begin < image.track_addr) {
			m_page_manager.UpdatePageWatchers<true>(image_begin, image.track_addr - image_begin);
		}
		if (image.track_addr_end < image_end) {
			m_page_manager.UpdatePageWatchers<true>(image.track_addr_end,
			                                        image_end - image.track_addr_end);
		}
	}
	image.track_addr     = image_begin;
	image.track_addr_end = image_end;
	MarkDirtyIfEdgesModified(image);
	image.head_hash = 0;
	image.tail_hash = 0;
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.head_hash    = HashBackingMemory(begin, size);
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.tail_hash      = HashBackingMemory(address, size);
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::MarkDirtyIfEdgesModified(Image& image) {
	// PS5: readback writes a GPU-written image's own bytes over its edge pages without a fault.
	if (image.IsGpuModified() &&
	    (m_readback_linear_images || m_readback_tiled_images || m_readback_storage_images)) {
		return;
	}
	const auto begin = image.info.data.address;
	const auto end   = image.info.data.End();
	if (image.head_hash != 0) {
		const auto head_end = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(begin, head_end - begin) != image.head_hash) {
			image.MarkCpuDirty();
		}
	}
	if (image.tail_hash != 0) {
		const auto tail_begin = Common::AlignDown(end, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(tail_begin, end - tail_begin) != image.tail_hash) {
			image.MarkCpuDirty();
		}
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                    info.extent.depth * info.resources.layers;
	if (info.IsTiled() ? m_readback_tiled_images && texels <= SmallTiledReadbackTexels
	                   : m_readback_linear_images) {
		m_download_images.insert(id);
	}
}

// KYTY_STALE_REFRESH census (2026-12-23). The functions from here to PrintStaleCensus run only with
// the mode on (m_stale_refresh != Off, m_stale_census allocated). They read the two caches and
// write only the census and stdout.
void TextureCache::EnableStaleCensus(uint32_t examples_per_rule) {
	m_stale_census                    = std::make_unique<StaleCensus>();
	m_stale_census->examples_per_rule = examples_per_rule;
	m_stale_census->window_start_ns   = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                        std::chrono::steady_clock::now().time_since_epoch())
	                                        .count();
	m_stale_refresh = StaleRefresh::Census;
	m_path_scopes   = true;
	m_buffer_cache.EnableGpuWriteHistory();
}

bool TextureCache::WouldTrackImageDownload(const Image& image) const {
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                    info.extent.depth * info.resources.layers;
	return info.IsTiled() ? m_readback_tiled_images && texels <= SmallTiledReadbackTexels
	                      : m_readback_linear_images;
}

TextureCache::StaleFlaw TextureCache::StaleOwnerFlaw(ImageId id, const Image& image) const {
	if (image.depth_id) {
		return StaleFlaw::StencilPlane;
	}
	// The three tests of SafeToDownload, apart for the attribution.
	if (image.IsBufferModified()) {
		return StaleFlaw::BufferModified;
	}
	if (image.IsCpuDirty()) {
		return StaleFlaw::CpuDirty;
	}
	if (!image.IsGpuModified()) {
		return StaleFlaw::NotGpuWritten;
	}
	if (image.exported) {
		return StaleFlaw::Exported;
	}
	if (image.gpu_write_tick == 0) {
		return StaleFlaw::CopyOnly;
	}
	if (image.track_addr != image.info.data.address ||
	    image.track_addr_end != image.info.data.End()) {
		return StaleFlaw::Untracked;
	}
	if (m_download_images.contains(id)) {
		return StaleFlaw::QueuedDownload;
	}
	return StaleFlaw::None;
}

TextureCache::StaleVerdict TextureCache::EvaluateStaleRefresh(ImageId id) {
	StaleVerdict verdict;
	const auto&  image = m_slot_images[id];
	const auto&  info  = image.info;
	const auto   fail  = [&verdict](StaleRule rule, const char* detail) -> StaleVerdict {
		verdict.rule   = rule;
		verdict.detail = detail;
		return verdict;
	};
	// Rule 1: the image itself. The caller has established that it is new (fresh, not GPU-written).
	if (!image.IsDefinitelyCpuDirty()) {
		return fail(StaleRule::Ineligible, "not-cpu-dirty");
	}
	if (info.IsDepth()) {
		return fail(StaleRule::Ineligible, "depth");
	}
	if (info.IsBlock()) {
		return fail(StaleRule::Ineligible, "block-compressed");
	}
	if (info.IsVolume()) {
		return fail(StaleRule::Ineligible, "volume");
	}
	if (info.samples != 1 || image.backing.samples != 1) {
		return fail(StaleRule::Ineligible, "multisample");
	}
	if (image.backing.image == nullptr) {
		return fail(StaleRule::Ineligible, "no-native-image");
	}
	if (info.metadata.compression != VideoOutCompression::Uncompressed) {
		return fail(StaleRule::Ineligible, "video-compressed");
	}
	if (image.depth_id || !image.stencil_ids.empty()) {
		return fail(StaleRule::Ineligible, "stencil-link");
	}
	if (image.heap_refs.load(std::memory_order_relaxed) != 0u) {
		return fail(StaleRule::Ineligible, "heap-reference");
	}
	if (!(image.backing.usage & vk::ImageUsageFlagBits::eTransferDst)) {
		return fail(StaleRule::Ineligible, "no-transfer-dst");
	}
	// Review D6: a zero-filled target must not reach guest memory through a queued download.
	if (WouldTrackImageDownload(image)) {
		return fail(StaleRule::Readback, info.IsTiled() ? "small-tiled-readback" : "linear-readback");
	}
	// Rules 2 and 3: the accepted owners over the range, and the DRS twin among them.
	struct Owner {
		uint64_t tick  = 0;
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	std::vector<Owner> owners;
	const uint64_t     begin       = info.data.address;
	const uint64_t     end         = info.data.End();
	uint64_t           twin_serial = 0;
	// The newest content among the images over the range whose pixels were copied out (0: none).
	uint64_t exported_tick = 0;
	ForEachImageInRegion(begin, end - begin, [&](ImageId other_id, Image& other) {
		if (other_id == id || !other.registered) {
			return;
		}
		if (other.exported) {
			// Guest memory or a cached buffer holds content of this tick. Content that arrived by
			// an image copy has no tick of its own: as new as can be.
			exported_tick = std::max(exported_tick, other.gpu_write_tick != 0 ? other.gpu_write_tick
			                                                                 : UINT64_MAX);
		}
		const auto flaw     = StaleOwnerFlaw(other_id, other);
		const bool accepted = flaw == StaleFlaw::None;
		if (accepted) {
			owners.push_back({other.gpu_write_tick, std::max(begin, other.info.data.address),
			                  std::min(end, other.info.data.End())});
		}
		// The shape of a DRS twin: the same surface at another extent.
		if (other.info.data.address != begin || !other.usage.render_target ||
		    other.info.extent == info.extent || other.info.pixel_format != info.pixel_format ||
		    other.info.guest_format != info.guest_format || other.info.tile_mode != info.tile_mode ||
		    other.info.resources != info.resources) {
			return;
		}
		// Keep an accepted one before a rejected one, then the newest write, then the newest image.
		if (verdict.twin_found &&
		    (accepted != verdict.twin_accepted
		         ? !accepted
		         : other.gpu_write_tick != verdict.twin_tick ? other.gpu_write_tick < verdict.twin_tick
		                                                     : other.serial < twin_serial)) {
			return;
		}
		verdict.twin_found    = true;
		verdict.twin_accepted = accepted;
		verdict.twin_flaw     = flaw;
		verdict.same_pitch    = other.info.pitch == info.pitch;
		verdict.twin_width    = other.info.extent.width;
		verdict.twin_height   = other.info.extent.height;
		verdict.twin_pitch    = other.info.pitch;
		verdict.twin_tick     = other.gpu_write_tick;
		twin_serial           = other.serial;
	});
	verdict.owners = static_cast<uint32_t>(owners.size());
	if (!verdict.twin_accepted) {
		return fail(owners.empty() ? StaleRule::NoOwner : StaleRule::NoTwin,
		            verdict.twin_found ? StaleFlawNames[static_cast<size_t>(verdict.twin_flaw)]
		                               : "no-image-of-twin-shape");
	}
	// Rule 4 with review D2: the newest owners first, until they cover every byte; the tick of the
	// last one added is the oldest content the range can hold. The sweep of CollectDeadAliases.
	std::sort(owners.begin(), owners.end(),
	          [](const Owner& a, const Owner& b) { return a.tick > b.tick; });
	std::vector<std::pair<uint64_t, uint64_t>> cover;
	bool                                       covered = false;
	for (const auto& owner: owners) {
		cover.emplace_back(owner.begin, owner.end);
		verdict.cover_owners++;
		verdict.min_tick = owner.tick;
		std::sort(cover.begin(), cover.end());
		uint64_t reach = begin;
		for (const auto& [from, to]: cover) {
			if (from > reach) {
				break;
			}
			reach = std::max(reach, to);
		}
		if (reach >= end) {
			covered = true;
			break;
		}
	}
	if (!covered) {
		return fail(StaleRule::Uncovered, "owners-leave-a-gap");
	}
	// Beyond review D1: an exported image is no owner, and when its content is as new as the
	// covering owners' the copy the refresh would read is not older than they are. A texture
	// download (DownloadImageMemory) leaves no buffer write for rule 5 to find.
	if (exported_tick >= verdict.min_tick) {
		return fail(StaleRule::ExportNewer, "newer-image-was-copied-out");
	}
	// Rule 5 with reviews D1 and D2: the write history alone, never the GPU-modified ranges.
	BufferCache::GpuWriteSince write;
	const bool newer =
	    m_buffer_cache.MayHaveGpuWriteSince(begin, end - begin, verdict.min_tick, &write);
	verdict.write_state = static_cast<uint8_t>(write.state);
	verdict.write_exact = write.exact;
	if (!newer) {
		verdict.rule   = StaleRule::Hit;
		verdict.detail = "";
		return verdict;
	}
	switch (write.state) {
		case BufferCache::GpuWriteSince::State::Known:
			verdict.write_begin     = write.begin;
			verdict.write_end       = write.end;
			verdict.write_tick      = write.tick;
			verdict.write_site      = write.site;
			verdict.write_pending   = write.pending;
			verdict.write_at_base   = write.begin == begin;
			verdict.write_covers    = write.begin <= begin && write.end >= end;
			verdict.write_same_tick = !write.pending && write.tick == verdict.min_tick;
			return fail(StaleRule::WriteNewer, write.site);
		case BufferCache::GpuWriteSince::State::MergeOnly:
			return fail(StaleRule::WriteMerge, "buffer-merge");
		default: return fail(StaleRule::WriteUnknown, "history-cannot-tell");
	}
}

void TextureCache::CensusFirstUse(ImageId id, bool from_gpu) {
	static_assert(StalePathNames.size() == static_cast<size_t>(StalePath::Count));
	static_assert(StaleRuleNames.size() == static_cast<size_t>(StaleRule::Count));
	static_assert(StaleFlawNames.size() == static_cast<size_t>(StaleFlaw::Count));
	auto&          census = *m_stale_census;
	const auto&    image  = m_slot_images[id];
	const auto&    info   = image.info;
	const uint64_t bytes  = info.data.size;
	const auto     path   = static_cast<size_t>(m_stale_path);
	census.second.path[path].Add(bytes);
	census.total.path[path].Add(bytes);
	// P is the predicate of a first use as a colour attachment (design 2); the other paths are
	// counted with their bytes only (review D7).
	if (m_stale_path != StalePath::ColorTarget && m_stale_path != StalePath::ColorTargetMeta) {
		return;
	}
	const auto   verdict = EvaluateStaleRefresh(id);
	const size_t cls     = from_gpu ? 1 : 0;
	const auto   rule    = static_cast<size_t>(verdict.rule);
	for (auto* totals: {&census.second, &census.total}) {
		totals->rule[cls][rule].Add(bytes);
		switch (verdict.rule) {
			case StaleRule::Hit:
				if (verdict.same_pitch) {
					totals->hit_same_pitch[cls].Add(bytes);
				}
				break;
			case StaleRule::NoOwner:
			case StaleRule::NoTwin: {
				const auto flaw = verdict.twin_found ? verdict.twin_flaw : StaleFlaw::None;
				totals->twin_flaw[static_cast<size_t>(flaw)].Add(bytes);
				break;
			}
			case StaleRule::WriteNewer: {
				if (verdict.write_at_base) {
					totals->newer_at_base.Add(bytes);
				}
				if (verdict.write_covers) {
					totals->newer_covers.Add(bytes);
				}
				if (verdict.write_same_tick) {
					totals->newer_same_tick.Add(bytes);
				}
				if (verdict.write_pending) {
					totals->newer_pending.Add(bytes);
				}
				auto&  sites = totals->newer_site;
				size_t slot  = 0;
				for (; slot + 1 < sites.size(); slot++) {
					if (sites[slot].site == nullptr) {
						sites[slot].site = verdict.write_site;
						break;
					}
					if (std::strcmp(sites[slot].site, verdict.write_site) == 0) {
						break;
					}
				}
				if (sites[slot].site == nullptr) {
					sites[slot].site = "other";
				}
				sites[slot].count.Add(bytes);
				break;
			}
			default: break;
		}
	}
	census.last        = verdict;
	census.last_serial = image.serial;
	// The first examples_per_rule distinct images (address, extent) of each outcome.
	if (census.examples[rule] >= census.examples_per_rule) {
		return;
	}
	uint64_t key = info.data.address * 0x9E3779B97F4A7C15ull;
	key ^= ((uint64_t {info.extent.width} << 32u) | info.extent.height) * 0xC2B2AE3D27D4EB4Full;
	key ^= (uint64_t {rule} + 1u) * 0x165667B19E3779F9ull;
	if (!census.examples_seen.insert(key).second) {
		return;
	}
	census.examples[rule]++;
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	std::string line = fmt::format(
	    "stale-refresh-ex: unix_ms={} rule={} path={} class={} addr={:#x} size={:#x} "
	    "extent={}x{}x{} levels={} layers={} pitch={} fmt={} guest_fmt={} tile={} detail={} "
	    "owners={} cover={} min_tick={} tick={}",
	    static_cast<long long>(unix_ms), StaleRuleNames[rule], StalePathNames[path],
	    from_gpu ? "buf" : "cpu", info.data.address, info.data.size, info.extent.width,
	    info.extent.height, info.extent.depth, info.resources.levels, info.resources.layers,
	    info.pitch, vk::to_string(info.pixel_format), static_cast<uint32_t>(info.guest_format),
	    static_cast<uint32_t>(info.tile_mode), verdict.detail[0] != '\0' ? verdict.detail : "-",
	    verdict.owners, verdict.cover_owners, verdict.min_tick, m_scheduler.CurrentTick());
	if (verdict.twin_found) {
		line += fmt::format(
		    " twin={}x{} twin_pitch={} twin_tick={} twin_state={} same_pitch={}", verdict.twin_width,
		    verdict.twin_height, verdict.twin_pitch, verdict.twin_tick,
		    verdict.twin_accepted ? "accepted"
		                          : StaleFlawNames[static_cast<size_t>(verdict.twin_flaw)],
		    verdict.same_pitch ? 1 : 0);
	} else {
		line += " twin=absent";
	}
	if (verdict.rule == StaleRule::Hit || verdict.rule == StaleRule::WriteUnknown ||
	    verdict.rule == StaleRule::WriteNewer || verdict.rule == StaleRule::WriteMerge) {
		line += fmt::format(" write={} exact={}", StaleWriteNames[verdict.write_state],
		                    verdict.write_exact ? 1 : 0);
	} else {
		line += " write=notasked";
	}
	if (verdict.rule == StaleRule::WriteNewer) {
		line += fmt::format(" site={} write_range=[{:#x},{:#x}) write_tick={} pending={} "
		                    "at_base={} covers={} same_tick={}",
		                    verdict.write_site, verdict.write_begin, verdict.write_end,
		                    verdict.write_tick, verdict.write_pending ? 1 : 0,
		                    verdict.write_at_base ? 1 : 0, verdict.write_covers ? 1 : 0,
		                    verdict.write_same_tick ? 1 : 0);
	}
	std::printf("%s\n", line.c_str());
	std::fflush(stdout);
}

void TextureCache::PrintStaleCensus(bool force) {
	auto&      census = *m_stale_census;
	const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	if (!force && now_ns - census.window_start_ns < 1'000'000'000ll) {
		return;
	}
	const double seconds   = static_cast<double>(now_ns - census.window_start_ns) / 1e9;
	census.window_start_ns = now_ns;
	const auto unix_ms     = std::chrono::duration_cast<std::chrono::milliseconds>(
	                             std::chrono::system_clock::now().time_since_epoch())
	                             .count();
	constexpr double MiB    = 1024.0 * 1024.0;
	const auto&      totals = census.second;
	std::string      line;
	// Every count is <images>/<MiB of guest bytes> for the window of `s` seconds.
	const auto add = [&line](const char* prefix, const char* key, const StaleCount& count) {
		line += fmt::format(" {}{}={}/{:.1f}", prefix, key, count.n,
		                    static_cast<double>(count.bytes) / MiB);
	};
	const auto sum = [](const auto& counts) {
		StaleCount total;
		for (const auto& count: counts) {
			total.n += count.n;
			total.bytes += count.bytes;
		}
		return total;
	};
	// First refreshes of never-filled images, all paths and by path.
	add("", "first", sum(totals.path));
	for (size_t i = 0; i < totals.path.size(); i++) {
		add("", StalePathNames[i], totals.path[i]);
	}
	// The colour-target ones (rt + rtmeta) by P's outcome: cpu. were CPU-dirty only, buf. were
	// buffer-modified (the tex_refresh_gpu_mb class). h: hit bytes over candidate bytes.
	uint64_t hit_bytes  = 0;
	uint64_t cand_bytes = 0;
	for (size_t cls = 0; cls < totals.rule.size(); cls++) {
		const char* prefix = cls == 0 ? "cpu." : "buf.";
		const auto  cand   = sum(totals.rule[cls]);
		const auto& hit    = totals.rule[cls][static_cast<size_t>(StaleRule::Hit)];
		add(prefix, "cand", cand);
		for (size_t i = 0; i < totals.rule[cls].size(); i++) {
			add(prefix, StaleRuleNames[i], totals.rule[cls][i]);
		}
		add(prefix, "hit_samepitch", totals.hit_same_pitch[cls]);
		line += fmt::format(" {}h={:.3f}", prefix,
		                    cand.bytes != 0 ? static_cast<double>(hit.bytes) /
		                                          static_cast<double>(cand.bytes)
		                                    : 0.0);
		hit_bytes += hit.bytes;
		cand_bytes += cand.bytes;
	}
	line += fmt::format(" h={:.3f}", cand_bytes != 0 ? static_cast<double>(hit_bytes) /
	                                                       static_cast<double>(cand_bytes)
	                                                 : 0.0);
	// noowner + notwin by the state of the newest image of a twin's shape.
	for (size_t i = 0; i < totals.twin_flaw.size(); i++) {
		add("twin_", StaleFlawNames[i], totals.twin_flaw[i]);
	}
	// wnewer by what the newest write is; the groups overlap.
	add("", "wnewer_base", totals.newer_at_base);
	add("", "wnewer_cover", totals.newer_covers);
	add("", "wnewer_sametick", totals.newer_same_tick);
	add("", "wnewer_pending", totals.newer_pending);
	std::printf("stale-refresh: unix_ms=%lld s=%.2f%s\n", static_cast<long long>(unix_ms), seconds,
	            line.c_str());
	if (totals.newer_site[0].site != nullptr) {
		// wnewer by the origin of the newest write (BufferWriteOrigin::site).
		line.clear();
		for (const auto& site: totals.newer_site) {
			if (site.site != nullptr) {
				add("", site.site, site.count);
			}
		}
		std::printf("stale-refresh-writes: unix_ms=%lld%s\n", static_cast<long long>(unix_ms),
		            line.c_str());
	}
	std::fflush(stdout);
	census.second = {};
}

// KYTY_REFRESH_CENSUS (2026-12-24). The functions from here to NoteRefreshCensusFlip run only with
// the census on (m_refresh_census allocated). They read the two caches and write only the census
// and stdout.
void TextureCache::EnableRefreshSkip(RefreshSkipMode mode, bool alias, uint32_t verify_first,
                                     uint32_t verify_every) {
	m_refresh_skip              = {};
	m_refresh_skip.mode         = mode;
	m_refresh_skip.alias        = alias && mode != RefreshSkipMode::Off;
	m_refresh_skip.verify_first = verify_first;
	m_refresh_skip.verify_every = std::max(verify_every, 1u);
	m_cover_hint                = {};
	refresh_skip_on             = mode != RefreshSkipMode::Off;
	if (m_refresh_skip.alias) {
		m_path_scopes = true; // The alias class reads m_stale_path.
	}
	RefreshSkip::g_reported_mode.store(
	    static_cast<uint8_t>(static_cast<uint8_t>(mode) | (m_refresh_skip.alias ? 4u : 0u)));
}

bool TextureCache::TryRefreshSkip(ImageId id, Image& image) {
	using Counter = Common::DebugCounters::Counter;
	auto&       skip     = m_refresh_skip;
	const auto& info     = image.info;
	const bool  from_gpu = image.IsBufferModified();
	// One color plane with a native image of its own.
	const bool plain = !image.depth_id && image.backing.image != nullptr &&
	                   image.backing.samples == 1 && !info.IsDepth() && !info.HasStencil();
	auto        cls     = RefreshSkipClass::None;
	const char* refused = nullptr;
	if (m_cover_hint.image && m_cover_hint.image == id) {
		if (!plain || info.resources.levels != 1 || info.resources.layers != 1 ||
		    info.extent.depth != 1) {
			refused = "not one plain 2D level";
		} else if (m_cover_hint.width < info.extent.width ||
		           m_cover_hint.height < info.extent.height) {
			refused = "the dispatch grid is smaller than the image";
		} else {
			cls = RefreshSkipClass::Cover;
		}
	} else if (skip.alias && plain && from_gpu && !image.IsCpuDirty() &&
	           image.buffer_sources == GpuSourceBinding &&
	           image.gpu_write_seq > image.refresh_gpu_seq) {
		switch (m_stale_path) {
			case StalePath::ColorTarget: cls = RefreshSkipClass::AliasTarget; break;
			case StalePath::ColorTargetMeta: cls = RefreshSkipClass::AliasMeta; break;
			case StalePath::Storage:
				if (refresh_user.access == RefreshWritten) {
					cls = RefreshSkipClass::AliasStorage;
				}
				break;
			default: break;
		}
	}
	static constexpr const char* names[] {"none", "cover", "alias-rt", "alias-rtmeta",
	                                      "alias-storage"};
	const auto line = [&](const char* what) {
		if (skip.lines < 48) {
			skip.lines++;
			std::printf("refresh-skip: %s image=0x%" PRIx64 " %ux%u fmt=%s bytes=%" PRIu64
			            " after=%s sources=%u covered=%ux%u\n",
			            what, info.data.address, info.extent.width, info.extent.height,
			            vk::to_string(image.backing.format).c_str(), info.data.size,
			            from_gpu ? "gpu-writes" : "cpu-writes", image.buffer_sources,
			            m_cover_hint.width, m_cover_hint.height);
			std::fflush(stdout);
		}
	};
	if (cls == RefreshSkipClass::None) {
		if (refused != nullptr) {
			line(fmt::format("cover refused ({})", refused).c_str());
		}
		return false;
	}
	const bool cover = cls == RefreshSkipClass::Cover;
	if (skip.mode == RefreshSkipMode::Verify && cover) {
		// The upload runs. A sampled event is cleared after it and read back after the dispatch.
		const auto n       = skip.cover_events++;
		const bool sampled = n < skip.verify_first ||
		                     (n - skip.verify_first) % skip.verify_every == 0;
		if (sampled && !skip.verify_image && m_cover_hint.alpha_one &&
		    AlphaBitsOf(image.backing.format).texel != 0) {
			skip.poison_next = true;
			line("cover verify sample (upload, clear to alpha 0, read back after the dispatch)");
		} else if (sampled && !skip.verify_image) {
			line("cover verify CANNOT check this event (no constant alpha, or a format whose "
			     "alpha the check does not know)");
		}
		return false;
	}
	if (skip.mode == RefreshSkipMode::Ab &&
	    !Common::AbSwitch::Enabled(Common::AbSwitch::PARTIAL_IMAGE_WRITES)) {
		return false;
	}
	if (skip.mode == RefreshSkipMode::Verify) {
		// Alias: a reader of what the writer leaves alone is to show in the picture.
		PoisonImage(image, true);
		line(fmt::format("{} cleared to magenta instead of uploaded", names[static_cast<size_t>(cls)])
		         .c_str());
	} else {
		line(fmt::format("{} upload left out", names[static_cast<size_t>(cls)]).c_str());
	}
	static constexpr Counter counters[] {Counter::Count, Counter::RefreshSkipCoverBytes,
	                                     Counter::RefreshSkipAliasTargetBytes,
	                                     Counter::RefreshSkipAliasMetaBytes,
	                                     Counter::RefreshSkipAliasStorageBytes};
	Common::DebugCounters::Add(counters[static_cast<size_t>(cls)], info.data.size);
	Common::DebugCounters::Add(Counter::RefreshSkips);
	image.ClearBufferModified();
	image.buffer_sources  = 0;
	image.refresh_gpu_seq = image.gpu_write_seq;
	if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
		image.fresh = false;
	}
	return true;
}

void TextureCache::PoisonImage(Image& image, bool loud) {
	m_scheduler.EndRendering();
	const auto command = m_scheduler.Current().Handle();
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command);
	vk::ClearColorValue color {}; // All bits zero: alpha 0 in every format.
	if (loud && IsIntegerColor(image.backing.format)) {
		color.uint32[0] = color.uint32[2] = color.uint32[3] = 0xffu;
	} else if (loud) {
		color.float32[0] = color.float32[2] = color.float32[3] = 1.0f;
	}
	const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0,
	                                       VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
	command.clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal, &color, 1,
	                        &range);
	image.content_serial++;
}

void TextureCache::VerifyRefreshCover() {
	std::scoped_lock lock {m_lock};
	const auto       id = std::exchange(m_refresh_skip.verify_image, ImageId {});
	if (!id) {
		return;
	}
	auto&          image  = m_slot_images[id];
	const auto     alpha  = AlphaBitsOf(image.backing.format);
	const auto     extent = image.info.extent;
	const uint64_t texels = static_cast<uint64_t>(extent.width) * extent.height;
	const uint64_t size   = texels * alpha.texel;
	EXIT_IF(alpha.texel == 0 || size == 0);
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download).MapDownload(size, 16);
	const vk::BufferImageCopy copy {download.offset, 0, 0,
	                                {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
	                                {0, 0, 0},
	                                {extent.width, extent.height, 1}};
	image.Download({&copy, 1}, download.buffer->Handle(), download.offset, size);
	// Not a priority operation: it writes no guest memory, so no unmap has to wait for it.
	m_scheduler.DeferOperation([download = std::move(download), size, texels, alpha, extent,
	                            address = image.info.data.address] {
		using Counter = Common::DebugCounters::Counter;
		download.buffer->Invalidate(download.offset, size);
		uint64_t unstored = 0;
		uint64_t first    = UINT64_MAX;
		for (uint64_t texel = 0; texel < texels; texel++) {
			uint64_t word = 0;
			std::memcpy(&word, download.mapped + texel * alpha.texel + alpha.at, alpha.bytes);
			if ((word & alpha.mask) == 0) {
				first = std::min(first, texel);
				unstored++;
			}
		}
		Common::DebugCounters::Add(Counter::RefreshSkipVerified);
		static std::atomic<uint32_t> good_lines {0};
		static std::atomic<uint32_t> bad_lines {0};
		if (unstored != 0) {
			Common::DebugCounters::Add(Counter::RefreshSkipVerifyBad);
			if (bad_lines.fetch_add(1, std::memory_order_relaxed) < 64) {
				std::printf("refresh-skip: VERIFY BAD image=0x%" PRIx64 " %ux%u texels=%" PRIu64
				            " not stored by the dispatch=%" PRIu64 " first at (%" PRIu64 ",%" PRIu64
				            ")\n",
				            address, extent.width, extent.height, texels, unstored,
				            first % extent.width, first / extent.width);
				std::fflush(stdout);
			}
		} else if (good_lines.fetch_add(1, std::memory_order_relaxed) < 8) {
			std::printf("refresh-skip: verify ok image=0x%" PRIx64 " %ux%u: all %" PRIu64
			            " texels were stored by the dispatch\n",
			            address, extent.width, extent.height, texels);
			std::fflush(stdout);
		}
	});
}

void TextureCache::EnableRefreshCensus(uint32_t window_seconds, uint32_t examples) {
	m_refresh_census                  = std::make_unique<RefreshCensus>();
	m_refresh_census->window_seconds  = window_seconds;
	m_refresh_census->examples        = examples;
	m_refresh_census->window_start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                        std::chrono::steady_clock::now().time_since_epoch())
	                                        .count();
	m_path_scopes     = true;
	refresh_census_on = true;
	m_buffer_cache.EnableWriteNotes();
}

void TextureCache::CensusRefresh(ImageId id, bool from_gpu) {
	static_assert(RefreshKindNames.size() == static_cast<size_t>(RefreshKind::Count));
	auto&          census = *m_refresh_census;
	const auto&    image  = m_slot_images[id];
	const auto&    info   = image.info;
	const uint64_t begin  = info.data.address;
	const uint64_t size   = info.data.size;
	RefreshEvent   event;
	auto&          key = event.key;
	key.address        = begin;
	key.width          = info.extent.width;
	key.height         = info.extent.height;
	key.depth          = info.extent.depth;
	key.layers         = info.resources.layers;
	key.format         = info.pixel_format;
	key.tiled          = info.IsTiled();
	key.from_gpu       = from_gpu;
	key.path           = static_cast<uint8_t>(m_stale_path);
	key.user_shader    = refresh_user.shader;
	key.user_stage     = refresh_user.stage;
	key.user_access    = refresh_user.access;
	const bool target_path =
	    m_stale_path == StalePath::ColorTarget || m_stale_path == StalePath::ColorTargetMeta;
	if (target_path && refresh_draw.set) {
		// Build 3: the draw decides whether an exact form exists for this row.
		const auto& draw    = refresh_draw;
		uint32_t    written = 0; // Slots with a write bit.
		bool        partial = false;
		for (uint32_t slot = 0; slot < 8; slot++) {
			const auto bits = (draw.mask >> (slot * 4u)) & 0xfu;
			written |= bits != 0 ? 1u << slot : 0u;
			partial  = partial || (bits != 0 && bits != 0xfu);
		}
		key.draw = RefreshDrawKnown;
		key.draw |= (draw.blend & written) != 0 ? RefreshDrawBlend : 0;
		key.draw |= draw.kill ? RefreshDrawKill : 0;
		key.draw |= draw.depth_test || draw.stencil ? RefreshDrawTest : 0;
		key.draw |= draw.scissor[0] <= 0 && draw.scissor[1] <= 0 &&
		                    draw.scissor[2] >= static_cast<int32_t>(info.extent.width) &&
		                    draw.scissor[3] >= static_cast<int32_t>(info.extent.height)
		                ? RefreshDrawScissor
		                : 0;
		key.draw |= draw.rect_list && draw.count <= 4 && draw.instances <= 1 ? RefreshDrawRect : 0;
		key.draw |= partial ? RefreshDrawMasked : 0;
		if (key.user_shader == 0) {
			key.user_shader = draw.ps;
			key.user_stage  = RefreshDrawStage;
		}
	}
	event.serial       = image.serial;
	event.size         = size;
	event.flip         = census.flips;
	const auto known   = census.images.find(image.serial);
	event.first        = known == census.images.end();
	BufferCache::RangeWrites writes;
	if (!event.first) {
		const auto& stamp   = known->second;
		event.flips_since   = census.flips - stamp.flip;
		event.image_written = image.gpu_write_seq != stamp.gpu_write_seq;
		event.image_copied  = image.content_serial != stamp.content_serial;
		if (from_gpu) {
			writes = m_buffer_cache.WritesIntoRange(begin, begin + size, stamp.write_total);
		}
	}
	event.content     = writes.content;
	event.fills       = writes.fills;
	event.bindings    = writes.bindings;
	event.copies      = writes.copies;
	event.others      = writes.others;
	event.downloads   = writes.downloads;
	event.merges      = writes.merges;
	event.lost        = writes.lost;
	event.approximate = writes.approximate;
	event.hull_lo     = writes.lo;
	event.hull_hi     = writes.hi;
	event.union_bytes = writes.union_bytes;
	event.whole       = writes.content != 0 && writes.union_bytes == size;
	auto kind         = RefreshKind::Mixed;
	if (!from_gpu) {
		kind = RefreshKind::Cpu;
	} else if (event.first) {
		kind = RefreshKind::First;
	} else if (writes.lost) {
		kind = RefreshKind::Lost;
	} else if (writes.content == 0) {
		kind = writes.downloads != 0 ? RefreshKind::DownloadOnly : RefreshKind::None;
	} else if (writes.fills == writes.content) {
		kind = writes.content == 1 && event.whole ? RefreshKind::Fill1 : RefreshKind::Fill;
	} else if (writes.bindings == writes.content) {
		kind = writes.content == 1 ? RefreshKind::Bind1 : RefreshKind::Bind;
	} else if (writes.copies == writes.content) {
		kind = RefreshKind::Copy;
	}
	key.kind = static_cast<uint8_t>(kind);
	if (writes.content != 0) {
		key.writer       = writes.newest[0].writer;
		key.input        = writes.newest[0].input;
		key.fill_words   = writes.newest[0].fill_words;
		key.fill_value   = writes.newest[0].fill_value;
		event.write_size = writes.newest[0].end - writes.newest[0].begin;
	}
	// The other views of the same bytes: registered images over the range.
	std::string other_text;
	ForEachImageInRegion(begin, size, [&](ImageId other_id, Image& other) {
		if (other_id == id || !other.registered) {
			return;
		}
		event.other_images++;
		event.same_base += other.info.data.address == begin ? 1u : 0u;
		if (event.other_images <= 2) {
			other_text += fmt::format(
			    " other{}=0x{:x}+0x{:x}:{}x{}:{}:{}{}{}", event.other_images - 1,
			    other.info.data.address, other.info.data.size, other.info.extent.width,
			    other.info.extent.height, vk::to_string(other.info.pixel_format),
			    other.IsGpuModified() ? "G" : "-", other.IsBufferModified() ? "B" : "-",
			    other.IsCpuDirty() ? "C" : "-");
		}
	});

	census.events++;
	(from_gpu ? census.gpu_bytes : census.cpu_bytes) += size;
	census.last = event;
	const auto add = [&](std::map<RefreshRowKey, RefreshRow>& rows) {
		auto row_key = key;
		if (!rows.contains(row_key) && rows.size() >= RefreshCensus::MaxRows) {
			row_key          = {};
			row_key.from_gpu = from_gpu; // The overflow rows: address 0.
			row_key.kind     = key.kind;
		}
		auto& row = rows[row_key];
		row.n++;
		row.bytes += size;
		if (writes.content != 0) {
			const uint64_t hull = writes.hi - writes.lo;
			row.hull_bytes     += hull;
			row.union_bytes    += writes.union_bytes;
			row.min_hull        = std::min(row.min_hull, hull);
			row.max_hull        = std::max(row.max_hull, hull);
			row.write_size      = event.write_size;
		}
		row.writes        += writes.content;
		row.downloads     += writes.downloads;
		row.merges        += writes.merges;
		row.whole         += event.whole ? 1u : 0u;
		row.image_written += event.image_written ? 1u : 0u;
		row.image_copied  += event.image_copied ? 1u : 0u;
		row.approximate   += event.approximate ? 1u : 0u;
		row.flips_since   += event.flips_since;
		row.other_images   = std::max(row.other_images, event.other_images);
		row.same_base      = std::max(row.same_base, event.same_base);
	};
	add(census.rows);
	add(census.total);

	// The first events of every row, in full.
	if (census.examples == 0) {
		return;
	}
	const bool large = size >= RefreshCensus::ExampleLargeBytes;
	if (large && census.flips / RefreshCensus::ExampleEpochFlips != census.examples_epoch) {
		census.examples_epoch = census.flips / RefreshCensus::ExampleEpochFlips;
		census.examples_large.clear();
	}
	auto& counted = large ? census.examples_large : census.examples_printed;
	auto  printed = counted.find(key);
	if (printed == counted.end()) {
		if (counted.size() >= RefreshCensus::MaxRows) {
			return;
		}
		printed = counted.emplace(key, 0u).first;
	}
	if (printed->second >= census.examples) {
		return;
	}
	printed->second++;
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	std::string text = fmt::format(
	    "refresh-census-ex: unix_ms={} flip={} img=0x{:x} size=0x{:x} {}x{}x{} layers={} fmt={} {} "
	    "serial={} src={} kind={} path={} user={}:{:016x} access={} since_flips={} "
	    "img_written={} img_copied={}",
	    unix_ms, event.flip, begin, size, key.width, key.height, key.depth, key.layers,
	    vk::to_string(key.format), key.tiled ? "tiled" : "linear", event.serial,
	    from_gpu ? "gpu" : "cpu", RefreshKindNames[key.kind], StalePathNames[key.path],
	    RefreshStageName(key.user_stage), key.user_shader,
	    RefreshAccessName(key.user_access, m_stale_path == StalePath::Texture),
	    event.first ? std::string("first") : std::to_string(event.flips_since),
	    event.image_written ? 1 : 0, event.image_copied ? 1 : 0);
	text += fmt::format(" draw={}", RefreshDrawText(key.draw));
	if (target_path && refresh_draw.set) {
		const auto& draw = refresh_draw;
		text += fmt::format(" draw:vs={:016x}:ps={:016x}:prim={}:n={}:inst={}:mask=0x{:x}:"
		                    "blend=0x{:x}:kill={}:z={}:s={}:sc=[{},{},{},{}]:vp=[{:.1f},{:.1f},"
		                    "{:.1f},{:.1f}]",
		                    draw.vs, draw.ps, draw.prim, draw.count, draw.instances, draw.mask,
		                    draw.blend, draw.kill ? 1 : 0, draw.depth_test ? 1 : 0,
		                    draw.stencil ? 1 : 0, draw.scissor[0], draw.scissor[1], draw.scissor[2],
		                    draw.scissor[3], draw.viewport[0], draw.viewport[1], draw.viewport[2],
		                    draw.viewport[3]);
	}
	if (from_gpu && !event.first) {
		text += fmt::format(" writes={} fills={} binds={} copies={} others={} dl={} merges={} "
		                    "lost={}",
		                    writes.content, writes.fills, writes.bindings, writes.copies,
		                    writes.others, writes.downloads, writes.merges, writes.lost ? 1 : 0);
		if (writes.content != 0) {
			text += fmt::format(" hull=+0x{:x}..+0x{:x} union=0x{:x}{} whole={}", writes.lo - begin,
			                    writes.hi - begin, writes.union_bytes,
			                    writes.approximate ? "(approx)" : "", event.whole ? 1 : 0);
		}
		for (size_t i = 0; i < writes.newest.size() && writes.newest[i].end != 0; i++) {
			const auto& write = writes.newest[i];
			// Relative to the image: a write may begin before it.
			text += write.begin >= begin
			            ? fmt::format(" w{}={}:+0x{:x}", i, write.site, write.begin - begin)
			            : fmt::format(" w{}={}:-0x{:x}", i, write.site, begin - write.begin);
			text += fmt::format("+0x{:x}:writer={:016x}:input=0x{:x}:packet={}", write.end - write.begin,
			                    write.writer, write.input, write.packet);
			if (write.fill_words != 0) {
				text += fmt::format(":ufill={}x0x{:08x}", write.fill_words, write.fill_value);
			}
		}
	}
	text += fmt::format(" others={} same_base={}{}\n", event.other_images, event.same_base,
	                    other_text);
	std::fputs(text.c_str(), stdout);
	std::fflush(stdout);
}

void TextureCache::CensusRefreshDone(const Image& image) {
	auto& census = *m_refresh_census;
	if (census.images.size() >= RefreshCensus::MaxImages && !census.images.contains(image.serial)) {
		// Images that were not refreshed for a minute of flips: gone, or not of interest. One that
		// comes back counts as "first" once.
		std::erase_if(census.images,
		              [&](const auto& entry) { return entry.second.flip + 3600 < census.flips; });
		if (census.images.size() >= RefreshCensus::MaxImages) {
			census.images.clear();
		}
	}
	census.images[image.serial] = {m_buffer_cache.GpuWriteTotal(), image.gpu_write_seq,
	                               image.content_serial, census.flips};
}

void TextureCache::PrintRefreshCensus(bool force) {
	auto&      census = *m_refresh_census;
	const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	if (!force &&
	    now_ns - census.window_start_ns < static_cast<int64_t>(census.window_seconds) * 1'000'000'000ll) {
		return;
	}
	const double seconds   = static_cast<double>(now_ns - census.window_start_ns) / 1e9;
	const auto   flips     = census.flips - census.window_flip;
	census.window_start_ns = now_ns;
	census.window_flip     = census.flips;
	census.lines++;
	const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                         std::chrono::system_clock::now().time_since_epoch())
	                         .count();
	constexpr double MiB = 1024.0 * 1024.0;
	// Per flip; with no flip in the window (a loading screen, a test) per window.
	const double per = flips != 0 ? static_cast<double>(flips) : 1.0;
	std::array<uint64_t, static_cast<size_t>(RefreshKind::Count)> kind_bytes {};
	uint64_t gpu_bytes = 0;
	uint64_t cpu_bytes = 0;
	uint64_t events    = 0;
	std::vector<std::pair<RefreshRowKey, RefreshRow>> sorted(census.rows.begin(), census.rows.end());
	for (const auto& [key, row]: sorted) {
		kind_bytes[key.kind] += row.bytes;
		(key.from_gpu ? gpu_bytes : cpu_bytes) += row.bytes;
		events += row.n;
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
	std::string text = fmt::format(
	    "refresh-census: unix_ms={} flip={} flips={} seconds={:.2f} refreshes={} rows={} "
	    "gpu_mb_per_flip={:.2f} cpu_mb_per_flip={:.2f} |",
	    unix_ms, census.flips, flips, seconds, events, sorted.size(),
	    static_cast<double>(gpu_bytes) / MiB / per, static_cast<double>(cpu_bytes) / MiB / per);
	for (size_t i = 0; i < kind_bytes.size(); i++) {
		if (kind_bytes[i] != 0) {
			text += fmt::format(" {}={:.2f}", RefreshKindNames[i],
			                    static_cast<double>(kind_bytes[i]) / MiB / per);
		}
	}
	text += "\n";
	constexpr size_t MaxPrinted = 32;
	for (size_t i = 0; i < sorted.size() && i < MaxPrinted; i++) {
		const auto& [key, row] = sorted[i];
		const double n          = static_cast<double>(row.n);
		const double image_size = static_cast<double>(row.bytes) / n;
		text += fmt::format(
		    "refresh-census-row: unix_ms={} img=0x{:x} {}x{}x{} layers={} fmt={} {} src={} kind={} "
		    "n={} per_flip={:.2f} mb_per_flip={:.2f} path={} user={}:{:016x} access={}",
		    unix_ms, key.address, key.width, key.height, key.depth, key.layers,
		    vk::to_string(key.format), key.tiled ? "tiled" : "linear", key.from_gpu ? "gpu" : "cpu",
		    RefreshKindNames[key.kind], row.n, n / per, static_cast<double>(row.bytes) / MiB / per,
		    StalePathNames[key.path], RefreshStageName(key.user_stage), key.user_shader,
		    RefreshAccessName(key.user_access,
		                      key.path == static_cast<uint8_t>(StalePath::Texture)));
		text += fmt::format(" draw={}", RefreshDrawText(key.draw));
		if (row.writes != 0) {
			text += fmt::format(
			    " hull_pct={:.1f} hull_min_pct={:.1f} hull_max_pct={:.1f} union_pct={:.1f} "
			    "whole={} writes_per={:.2f} writer={:016x} input=0x{:x} wsize=0x{:x}",
			    100.0 * static_cast<double>(row.hull_bytes) / static_cast<double>(row.bytes),
			    100.0 * static_cast<double>(row.min_hull) / image_size,
			    100.0 * static_cast<double>(row.max_hull) / image_size,
			    100.0 * static_cast<double>(row.union_bytes) / static_cast<double>(row.bytes),
			    row.whole, static_cast<double>(row.writes) / n, key.writer, key.input,
			    row.write_size);
			// The newest writer is a proven uniform buffer fill: <words>x<value>.
			text += key.fill_words != 0
			            ? fmt::format(" ufill={}x0x{:08x}", key.fill_words, key.fill_value)
			            : std::string(" ufill=-");
		}
		text += fmt::format(" dl={} merges={} img_written={} img_copied={} approx={} "
		                    "since_flips={:.2f} others={} same_base={}\n",
		                    row.downloads, row.merges, row.image_written, row.image_copied,
		                    row.approximate, static_cast<double>(row.flips_since) / n,
		                    row.other_images, row.same_base);
	}
	if (sorted.size() > MaxPrinted) {
		uint64_t rest_bytes = 0;
		uint64_t rest_n     = 0;
		for (size_t i = MaxPrinted; i < sorted.size(); i++) {
			rest_bytes += sorted[i].second.bytes;
			rest_n     += sorted[i].second.n;
		}
		text += fmt::format("refresh-census-rest: unix_ms={} rows={} n={} mb_per_flip={:.2f}\n",
		                    unix_ms, sorted.size() - MaxPrinted, rest_n,
		                    static_cast<double>(rest_bytes) / MiB / per);
	}
	std::fputs(text.c_str(), stdout);
	std::fflush(stdout);
	census.rows.clear();
}

void TextureCache::NoteRefreshCensusFlip() {
	std::scoped_lock lock {m_lock};
	if (m_refresh_census == nullptr) {
		return;
	}
	m_refresh_census->flips++;
	PrintRefreshCensus(false);
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	const StalePathScope stale_scope(*this, StalePath::CopySource); // KYTY_STALE_REFRESH census
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	// Converts guest D16 between a four-byte host depth aspect and two-byte color or D16 depth.
	const bool source_wide = DepthStencilTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide ==
	    (DepthStencilTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {vk::BufferImageCopy {
	    0,
	    narrow.info.pitch,
	    narrow.info.extent.height,
	    {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
	     0, 0, layers},
	    {},
	    narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

// maintenance8 allows bitwise copies between these color formats and a depth or stencil aspect.
static bool CanCopyAspectToColor(vk::Format depth, vk::Format color) {
	switch (DepthStencilTransferBytes(depth)) {
		case 1:
			return color == vk::Format::eR8Uint || color == vk::Format::eR8Sint ||
			       color == vk::Format::eR8Unorm || color == vk::Format::eR8Snorm;
		case 2:
			return color == vk::Format::eR16Uint || color == vk::Format::eR16Sint ||
			       color == vk::Format::eR16Unorm || color == vk::Format::eR16Snorm ||
			       color == vk::Format::eR16Sfloat;
		case 4:
			return color == vk::Format::eR32Uint || color == vk::Format::eR32Sint ||
			       color == vk::Format::eR32Sfloat;
		default: return false;
	}
}

// KYTY_TRACE_COVERAGE: an image copy between different extents (Image::CopyImage copies the
// minimum extent; the rest of the destination keeps what it had).
static void TraceCopyImageExtent(const Image& destination, const Image& source) {
	namespace CT = Common::CoverageTrace;
	const auto& d = destination.info;
	const auto& s = source.info;
	if (d.extent == s.extent || !CT::InWindowSlow()) return;
	double now = 0.0;
	if (!CT::Admit(CT::Site::CopyImage,
	               CT::Mix(CT::Mix(d.data.address, s.data.address),
	                       d.extent.width | uint64_t {s.extent.width} << 32u) |
	                   1u,
	               &now)) {
		return;
	}
	CT::Print(CT::Site::CopyImage, now,
	          fmt::format("dst=[{:#x} {} {}x{}x{} levels={}] src=[{:#x} {} {}x{}x{} levels={}] "
	                      "src_buf_mod={} src_gpu_mod={}",
	                      d.data.address, vk::to_string(d.pixel_format), d.extent.width,
	                      d.extent.height, d.extent.depth, d.resources.levels, s.data.address,
	                      vk::to_string(s.pixel_format), s.extent.width, s.extent.height,
	                      s.extent.depth, s.resources.levels, source.IsBufferModified() ? 1 : 0,
	                      source.IsGpuModified() ? 1 : 0));
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	if (Common::CoverageTrace::Enabled()) [[unlikely]] {
		TraceCopyImageExtent(destination, source);
	}
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)) ||
	     (m_graphics.maintenance8_enabled && source_depth != dest_depth &&
	      source.backing.image_type == destination.backing.image_type &&
	      CanCopyAspectToColor(source_depth ? source.backing.format : destination.backing.format,
	                           source_depth ? destination.backing.format : source.backing.format)));
	const auto  marker = m_scheduler.BeginGpuMarker();
	const char* kind   = "emu: copy-image direct";
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
		kind = "emu: copy-image via-buffer";
	} else {
		kind = "emu: copy-image d16";
	}
	if (marker != UINT32_MAX) {
		m_scheduler.EndGpuMarker(marker, EmuMarkerName(kind, destination.info.data.size));
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModifiedByCopy();
	}
	destination.ClearBufferModified();
	if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
		// KYTY_STALE_REFRESH: the copy handed the source's older data over. The destination is not
		// new any more, and it is no owner until its next own GPU write.
		destination.fresh          = false;
		destination.gpu_write_tick = 0;
	}
}

void TextureCache::CopyStencil(ImageId destination_id, ImageId source_id) {
	auto&      source = m_slot_images[source_id];
	const auto found  = std::ranges::find_if(source.stencil_ids, [&](ImageId id) {
        return m_slot_images[id].info.data == source.info.stencil;
    });
	// Without a bound stencil plane, guest memory is current.
	if (found == source.stencil_ids.end()) {
		return;
	}
	const auto source_stencil_id = *found;
	RefreshImage(source_stencil_id);
	auto& destination                = m_slot_images[destination_id];
	destination.stencil_subresources = source.stencil_subresources;
	const auto stencil_id            = AssociateStencil(destination_id, source.info.stencil);
	// The copy covers only the source extent; the rest comes from guest memory.
	RefreshImage(stencil_id);
	destination.CopyImage(source, true);
	if (m_slot_images[source_stencil_id].IsGpuModified()) {
		TrackImage(stencil_id);
		auto&      stencil = m_slot_images[stencil_id];
		const auto seq     = stencil.gpu_write_seq;
		CommitGpuWrite(stencil);
		// The source plane's data, not a newer write (CollectDeadAliases).
		stencil.gpu_write_seq = seq;
	}
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModifiedByCopy();
	}
	if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
		// KYTY_STALE_REFRESH: as in CopyImage.
		destination.fresh          = false;
		destination.gpu_write_tick = 0;
	}
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264, PPSA04288
	// A depth or storage view can cover a prefix of the same array. HTile describes the
	// depth view separately from the texel layout preserved in either direction.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 && cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() &&
	    (requested.metadata.kind == ImageMetadataKind::None ||
	     requested.metadata.kind == ImageMetadataKind::Htile) &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	// A padded pitch lets a larger depth target match a smaller one at the same address.
	const bool grown_depth_target = binding == BindingType::DepthTarget &&
	                                (requested.extent.width > cached.info.extent.width ||
	                                 requested.extent.height > cached.info.extent.height);
	// Depth bytes sampled through a color format no depth view provides (16_UINT, 8_8_UNORM)
	// need a color copy of the whole single-sample depth layout.
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasSeparateStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// PPSA18026
	// An image heap samples a whole depth array while a draw renders one of its slices. A view the
	// depth format can be sampled as, with more layers or levels, grows the depth image instead
	// of moving it to a color copy.
	const bool grow_depth =
	    binding == BindingType::Texture && cached.info.IsDepth() && !cached.info.HasStencil() &&
	    !requested.IsVolume() && requested.samples == cached.info.samples &&
	    IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			// The render area follows the requested extent, so the attachment must cover it.
			recreate |= grown_depth_target;
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	if (!recreate) {
		return cached_id;
	}
	const StalePathScope stale_scope(*this, StalePath::Overlap); // KYTY_STALE_REFRESH census
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data               = cached.info.data;
		info.resources          = cached.info.resources;
		info.mip_layout         = cached.info.mip_layout;
		info.tiling             = cached.info.tiling;
		info.tiled_slice_stride = cached.info.tiled_slice_stride;
		info.first_tail_level   = cached.info.first_tail_level;
	}
	if (grow_depth) {
		info.pixel_format = cached.info.pixel_format;
		info.guest_format = cached.info.guest_format;
		info.metadata     = cached.info.metadata;
	}
	info.htile_initial_clear  = false;
	const auto replacement_id = InsertImage(info);
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
	}
	// The last depth image to acquire an HTile range holds its pending clears. A texel alias has no
	// HTile and may write only some tiles before the next depth bind, so a single-subresource owner
	// first applies the clear that bind would load. Array clears may be stale or outside the HTile.
	const auto metadata  = m_surface_metas.find(cached.info.metadata.range.address);
	const bool owns_meta = metadata != m_surface_metas.end() && metadata->second.owner == cached_id;
	if (owns_meta && metadata->second.clear_mask.test(0) && !info.IsDepth() &&
	    cached.info.resources == ImageSubresources {} &&
	    (ImageAspectMask(cached.backing.format) & vk::ImageAspectFlagBits::eDepth)) {
		vk::ClearValue clear {};
		clear.depthStencil.depth =
		    std::bit_cast<float>(static_cast<uint32_t>(cached.info.metadata.clear_word));
		ClearImage(m_scheduler.Current(), cached_id, cached.backing.format,
		           {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}, clear);
	}
	// The copy below covers only the cached layers and levels; the rest start from guest memory.
	if (info.resources.levels > cached.info.resources.levels ||
	    info.resources.layers > cached.info.resources.layers) {
		InitializeImage(replacement_id);
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			if (grown_depth_target) {
				// The copy covers only the cached extent and marks the replacement current, so
				// upload the rest from guest memory first.
				RefreshImage(replacement_id);
			}
			CopyImage(replacement_id, cached_id);
			// Draws write stencil into the depth image only; it is lost when the image is freed.
			if (binding == BindingType::DepthTarget && cached.info.IsDepth() &&
			    cached.info.HasStencil() && requested.HasStencil() &&
			    requested.stencil == cached.info.stencil &&
			    cached.backing.format == replacement.backing.format) {
				CopyStencil(replacement_id, cached_id);
			}
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
		if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
			replacement.gpu_write_tick = 0; // KYTY_STALE_REFRESH: the cached image's older data.
		}
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (grow_depth && owns_meta) {
		// The grown image keeps the pending HTile clears of every slice.
		metadata->second.owner = replacement_id;
	}
	FreeImage(cached_id);
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() && requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block && requested.samples == 1 &&
	       cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	static constexpr BufferWriteOrigin origin {.site = "bc-publish"};
	auto [buffer, offset] = cache.m_buffer_cache.ObtainBuffer(
	    image.info.data.address, image.info.data.size, true, false, {}, &origin);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified();
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cache.FreeImage(cached_id);
}

} // namespace BcAlias

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool exact_format) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	// PS5: image heaps keep BC images and raw block views of their layers resident together, so a
	// raw read of a layer subset with the same levels views the BC image instead of evicting it.
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	if (!raw_view && BcAlias::Matches(requested, cached.info) && !cached.IsCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool safe_to_delete = m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		// Compare the levels both layouts store. A new texture at a recycled address can
		// have the same extent and pitch but place mip zero after a different mip tail.
		const auto shared_levels =
		    std::min(requested.resources.levels, cached.info.resources.levels);
		const bool guest_texture = binding == BindingType::Texture &&
		                           (!cached.IsGpuModified() || cached.IsDefinitelyCpuDirty() ||
		                            cached.IsBufferModified());
		const bool compare_mips =
		    requested.resources == cached.info.resources ||
		    (guest_texture && requested.resources.levels != cached.info.resources.levels);
		if (requested.tile_mode != cached.info.tile_mode ||
		    (compare_mips && !std::equal(requested.mip_layout.begin(),
		                                 requested.mip_layout.begin() + shared_levels,
		                                 cached.info.mip_layout.begin()))) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width == cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id)};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		const bool compatible_format =
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format);
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources && compatible_format &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// Raw face writes can precede the first view of the full floating-point cube.
		const bool compatible_array = !exact_format && compatible_format && !cached.info.IsBlock() &&
		                              requested.extent == cached.info.extent &&
		                              requested.resources.levels == cached.info.resources.levels;
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if ((requested.pixel_format == cached.info.pixel_format || compatible_array) &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent && cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	if (const auto view = requested.SubresourceOf(cached.info); view.mip >= 0) {
		return {cached_id, view.mip, view.layer};
	}

	if (const auto view = cached.info.SubresourceOf(requested); view.mip >= 0) {
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
		FreeImage(cached_id);
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	const StalePathScope stale_scope(*this, StalePath::Expand); // KYTY_STALE_REFRESH census
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
	}
	InitializeImage(expanded_id);
	if (const auto view = source.info.SubresourceOf(info); view.mip >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	auto&       destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.LinearLayout().slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = DepthStencilTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload && m_refresh_skip.mode != RefreshSkipMode::Off) [[unlikely]] {
		// KYTY_REFRESH_SKIP: the upload is dead (cover) or, with ",alias", taken to be.
		if (TryRefreshSkip(id, image)) {
			image.RefreshComplete();
			return;
		}
	}
	if (upload) {
		if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
			// KYTY_STALE_REFRESH census, before ObtainBufferForImage (a buffer merge there records
			// a write over the range). It only counts: the refresh below runs whatever it finds.
			if (image.fresh && !image.IsGpuModified()) {
				CensusFirstUse(id, image.IsBufferModified());
			}
			image.fresh = false;
		}
		if (m_refresh_census != nullptr) [[unlikely]] {
			// KYTY_REFRESH_CENSUS, before ObtainBufferForImage for the same reason. It only counts.
			CensusRefresh(id, image.IsBufferModified());
		}
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		// Diagnostics: GPU buffer writes over the image (refresh from the buffer copy) or guest
		// CPU writes.
		const bool from_gpu = image.IsBufferModified();
		if (ImageLossWanted() && image.IsGpuModified()) {
			ReportImageLoss(from_gpu ? "buffer-refresh-over-gpu-image" : "cpu-refresh-over-gpu-image",
			                image.info, true, image.IsBufferModified(), image.IsCpuDirty());
		}
		Common::DebugCounters::Add(from_gpu ? Common::DebugCounters::Counter::TextureRefreshesGpu
		                                    : Common::DebugCounters::Counter::TextureRefreshesCpu,
		                           image.info.data.size);
		TraceTextureRefresh(image.info, from_gpu);
		NoteTextureRefresh(image, from_gpu);
		const auto scope  = m_scheduler.BeginGpuScope();
		const auto marker = m_scheduler.BeginGpuMarker();
		UploadImage(image, *source, source_offset);
		if (marker != UINT32_MAX) {
			m_scheduler.EndGpuMarker(
			    marker, EmuMarkerName(from_gpu ? "emu: refresh after gpu write"
			                                   : "emu: refresh after cpu write",
			                          image.info.data.size));
		}
		m_scheduler.EndGpuScope(scope, Common::DebugCounters::Counter::TextureUploadGpuNs);
		image.ClearBufferModified();
		image.buffer_sources  = 0; // KYTY_REFRESH_SKIP: the image holds its guest range's data.
		image.refresh_gpu_seq = image.gpu_write_seq;
		if (m_refresh_census != nullptr) [[unlikely]] {
			CensusRefreshDone(image); // KYTY_REFRESH_CENSUS: the next refresh counts from here.
		}
		if (m_refresh_skip.poison_next) [[unlikely]] {
			// KYTY_REFRESH_SKIP=verify: the dispatch that follows must store every texel again.
			m_refresh_skip.poison_next  = false;
			m_refresh_skip.verify_image = id;
			PoisonImage(image, false);
		}
	}
	image.RefreshComplete();
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                         uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto&            image = m_slot_images[id];
		image.info.metadata    = desc.info.metadata;
		// Native color metadata must not retain a reused HTile clear flag.
		ForgetMetaMemo(range.address);
		m_surface_metas.erase(range.address);
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// Color metadata slices consist of complete 4 KiB blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	// Each slice holds the viewed mip's metadata in one run; DCC mips past the first tail mip
	// have none. FindImage moves base_level only for one-mip descriptors, which keep the slice.
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto       run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t                                                      keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 5u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		// No selected key to clear, or none left since the last check.
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
		}
		if (checked) {
			return;
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			// Compressed images cannot upload, so they must already hold native contents.
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			// 2D-array attachment views select 2D layers or, of a volume, depth slices.
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				// The GPU selects each slice's clear, so the CPU never waits for the metadata.
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				// KYTY_STALE_REFRESH census; nothing else refreshes an image in this block.
				const StalePathScope stale_scope(*this, desc.type == BindingType::RenderTarget
				                                            ? StalePath::ColorTargetMeta
				                                            : StalePath::MetaExpand);
				InitializeImage(id);
				const bool expand = desc.type != BindingType::VideoOut;
				static constexpr BufferWriteOrigin origin {.site = "color-metadata-expand"};
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand, false, {}, &origin);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				const auto    command = m_scheduler.Current().Handle();
				const auto    area    = BeginColorRendering(image, view.format, view.base_level,
				                                            image_first, count, nullptr, command);
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(image);
				return;
			}
		}
		// Finish native metadata writes before reading backing bytes. This can submit the
		// scheduler, so discovery runs before final draw uploads and never holds the texture
		// lock across it.
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceTextureRead);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t    code    = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			continue;
		}
		std::array<uint8_t, MetadataBlockSize> block;
		std::array<uint8_t, MetadataBlockSize> codes;
		codes.fill(code);
		bool uniform = true;
		for (uint64_t offset = 0; uniform && offset < mip.size; offset += block.size()) {
			const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
			if (!LibKernel::Memory::TryReadBacking(address + offset, block.data(), size)) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			uniform = std::memcmp(block.data(), codes.data(), size) == 0;
		}
		if (!uniform) {
			continue;
		}
		{
			std::scoped_lock lock {m_lock};
			const auto&      image = m_slot_images[id];
			const bool       depth = image.info.IsDepth();
			if (depth) {
				const auto value   = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count, image_first + slice, 1},
			           clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data. Invalidate the buffer before updating its backing.
		if (desc.type != BindingType::VideoOut) {
			block.fill(0xff);
			const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceTextureWrite);
			m_buffer_cache.InvalidateMemory(address, mip.size);
			for (uint64_t offset = 0; offset < mip.size; offset += block.size()) {
				const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
				LibKernel::Memory::WriteBacking(address + offset, block.data(), size);
			}
		}
	}
}

void TextureCache::RefreshImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id && (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	                       m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

Buffer& TextureCache::StencilScratch() {
	if (!m_stencil_scratch) {
		// Image acquisition runs after LDS descriptors are prepared: do not reuse
		// the device utility allocation bound as shader shared memory.
		m_stencil_scratch = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 4 * 1024 * 1024);
		SetVulkanObjectNameF(m_graphics.device, m_stencil_scratch->Handle(), "Stencil Transfer Scratch");
	}
	return *m_stencil_scratch;
}

void TextureCache::DetachStencilStorage(ImageId id) {
	auto& plane = m_slot_images[id];
	EXIT_IF(!plane.depth_id || !plane.stencil_storage || plane.stencil_storage_pending);
	auto& owner = m_slot_images[plane.depth_id];
	RefreshImage(id);
	auto& scratch = StencilScratch();
	plane.CopyImageWithBuffer(owner, scratch, m_tiler, true);
	plane.MarkGpuModifiedByCopy();
	std::erase(owner.stencil_ids, id);
	plane.depth_id = {};
	plane.stencil_storage = false;
	plane.HeapChanged();
	++m_structure_generation;
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			// S8 plane records are depth formats too; they must be eligible for reparenting.
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.stencil_storage &&
	    (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources ||
	     record.info.extent != depth.info.extent)) {
		DetachStencilStorage(association);
	}
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		m_resolve_cache.Invalidate();
		// A standalone stencil target can become the stencil plane of this combined target.
		// Preserve its last GPU writes before the record begins referring to its new owner.
		if (!record.depth_id && record.backing.format == vk::Format::eS8Uint &&
		    record.IsGpuModified()) {
			RefreshImage(association);
			EXIT_NOT_IMPLEMENTED(record.backing.samples != 1 || depth.backing.samples != 1);
			const auto linear = m_tiler.GetScratchBuffer(record.info.LinearSize());
			auto       copies = record.info.BufferCopies(linear.offset);
			record.Download(copies, linear.buffer, linear.offset, linear.size);
			for (auto& copy: copies) {
				copy.imageSubresource.baseArrayLayer += depth.stencil_subresources.base_layer;
			}
			depth.Upload(copies, linear.buffer, linear.offset, linear.size);
		}
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		// A former storage plane (or ordinary R8 alias) can hold newer GPU bytes
		// than guest RAM when a depth attachment adopts it again.
		const bool retained_gpu_plane = record.backing.image != nullptr &&
		    record.backing.format == vk::Format::eR8Uint && record.backing.samples == 1 &&
		    record.backing.extent == plane.extent && record.backing.layers == 1 &&
		    record.backing.mip_levels == 1 && depth.backing.layers == 1 &&
		    depth.backing.mip_levels == 1 && depth.backing.samples == 1 &&
		    !depth.info.metadata.stencil_compressed && record.IsGpuModified() &&
		    !record.IsDefinitelyCpuDirty() && !record.IsBufferModified();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
		if (retained_gpu_plane) {
			record.info.pixel_format = vk::Format::eR8Uint;
			record.stencil_storage = true;
			auto& scratch = StencilScratch();
			depth.CopyImageWithBuffer(record, scratch, m_tiler, true);
			depth.MarkGpuModifiedByCopy();
		}
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool block_alias = false;
		// KYTY_RESOLVE_MULTI: with no stencil plane record, depth image or block-compression alias of
		// the request among several images, the loop's result is the last same-backing image in the
		// range's order, so it cannot change while the image set stays the same (ResolveCache::Stamp).
		bool multi_ok = candidates.size() > 1 &&
		                (desc.type == BindingType::RenderTarget ||
		                 (desc.type == BindingType::Texture && ResolveCache::MultiTextures())) &&
		                ResolveCache::MultiStampAllowed();

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			if (multi_ok && (image.depth_id || !image.stencil_ids.empty() || image.info.IsDepth() ||
			                 BcAlias::Matches(desc.info, image.info))) {
				multi_ok = false;
			}
			// Stencil descriptors name the associated plane; its depth owner supplies
			// the native image and the canonical guest tiling.
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				result = id;
				break;
			}
			// Even equal-sized allocations can place different mip chains within one tail tile.
			if (image.info.resources.levels == desc.info.resources.levels &&
			    SameBacking(image.info, desc.info, exact_format)) {
				result = id;
			} else if (image.SafeToDownload() && BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		desc.stamp = m_resolve_cache.Stamp(desc.info, candidates.size(), result, multi_ok);

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			// Later candidates resolve against a view's container and keep its layout, so
			// only a new view replaces the view's mip and layer.
			for (const auto candidate: candidates) {
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto overlap = ResolveOverlap(merged_info, desc.type, candidate, result, exact_format);
				if (overlap.image) {
					result = overlap.image;
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			// PS5: image heaps hold a descriptor per dynamic-resolution extent of a render target,
			// and only one extent at an address holds data, so heap lookups create no second one.
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
				           image->heap_refs.load(std::memory_order_relaxed) != 0u &&
				           image->info.data.address == desc.info.data.address &&
				           image->info.type == desc.info.type &&
				           image->info.extent != desc.info.extent;
			    })) {
				return {};
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			// Shader-converted color views need their raw texels even when the guest
			// address also has a depth image whose sampling view would return depth.
			const bool needs_color = resolved.info.IsDepth() &&
			                         Prospero::RemapTextureFormat(desc.info.guest_format) !=
			                             desc.info.guest_format;
			if (needs_color || (exact_format && resolved.info.pixel_format != desc.info.pixel_format)) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				FreeImage(result);
				result = {};
			}
		}
		if (!result) {
			result         = InsertImage(desc.info);
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			}
		}
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		if (desc.type == BindingType::DepthTarget && image.depth_id) {
			// The combined attachment already owns this stencil plane.
			desc.view_info.base_layer += image.stencil_subresources.base_layer;
			result                = image.depth_id;
			desc.view_info.format = m_slot_images[result].backing.format;
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto&      image       = m_slot_images[result];
		const bool       guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool       native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

void TextureCache::ReuseImage(ImageId id, ImageDesc& desc, uint32_t metadata_base_layer) {
	{
		std::scoped_lock lock {m_lock};
		auto&            image   = m_slot_images[id];
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(id, desc, metadata_base_layer);
}

void TextureCache::UpdateImage(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	const StalePathScope stale_scope(*this, StalePath::Update); // KYTY_STALE_REFRESH census
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	if (!GuestRange {address, size}.Valid()) {
		return {};
	}
	std::scoped_lock lock {m_lock};
	const bool start_index = Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_START_INDEX);
	if (start_index && (!MayStartAt(address) || !m_image_starts.contains(address))) {
		return {};
	}
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id && !owner->stencil_storage) {
			owner = &m_slot_images[owner->depth_id];
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id &&
	    !m_slot_images[selected].stencil_storage) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

// A pending HTILE clear affects stencil only on the guest depth surface that owns the clear.
// FindDepthTarget resets clear state when the HTILE allocation changes surfaces. Requires m_lock.
void TextureCache::CheckStencilStorageMeta(const Image& owner) {
	if (!owner.info.metadata.stencil_compressed) return;
	const auto* metadata = FindMeta(owner.info.metadata.range.address);
	if (metadata != nullptr && metadata->depth_address == owner.info.data.address &&
	    metadata->clear_mask.test(0)) {
		EXIT("stencil storage over a pending HTILE stencil clear is unsupported: htile=0x%016"
		     PRIx64 " stencil=0x%016" PRIx64 " depth=0x%016" PRIx64
		     " metadata_depth=0x%016" PRIx64 " metadata_owner=%" PRIu32 "\n",
		     owner.info.metadata.range.address, owner.info.stencil.address, owner.info.data.address,
		     metadata->depth_address, metadata->owner.index);
	}
}

void TextureCache::MaterializeStencilStorage(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock{m_lock};
	auto& plane = m_slot_images[id];
	EXIT_IF(!plane.depth_id);
	auto& owner = m_slot_images[plane.depth_id];
	const auto& view = desc.view_info;
	// Other layouts require subresource-aware copies rather than silently clipping writes.
	if (owner.info.stencil != plane.info.data || owner.binding.is_target ||
	    owner.info.samples != 1 || owner.backing.samples != 1 ||
	    owner.info.IsVolume() ||
	    owner.backing.mip_levels != 1 || owner.backing.layers != 1 ||
	    plane.stencil_subresources != ImageSubresourceRange{0, 1, 0, 1} ||
	    plane.info.extent != owner.info.extent || desc.info.extent != plane.info.extent ||
	    view.base_level != 0 || view.level_count != 1 || view.base_layer != 0 ||
	    view.layer_count != 1 || view.format != vk::Format::eR8Uint) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Stencil storage layout diagnostic: plane=0x{:x}+0x{:x} owner_stencil=0x{:x}+0x{:x} "
		    "target={} samples={}/{} compressed={} volume={} native_mips={} layers={} "
		    "plane_extent={}x{}x{} owner_extent={}x{}x{} desc_extent={}x{}x{} "
		    "mapping={}+{},{}+{} view={}+{},{}+{} format={}\n",
		    plane.info.data.address, plane.info.data.size, owner.info.stencil.address, owner.info.stencil.size,
		    owner.binding.is_target, owner.info.samples, owner.backing.samples,
		    owner.info.metadata.stencil_compressed, owner.info.IsVolume(), owner.backing.mip_levels,
		    owner.backing.layers, plane.info.extent.width, plane.info.extent.height, plane.info.extent.depth,
		    owner.info.extent.width, owner.info.extent.height, owner.info.extent.depth,
		    desc.info.extent.width, desc.info.extent.height, desc.info.extent.depth,
		    plane.stencil_subresources.base_level, plane.stencil_subresources.level_count,
		    plane.stencil_subresources.base_layer, plane.stencil_subresources.layer_count,
		    view.base_level, view.level_count, view.base_layer, view.layer_count, static_cast<uint32_t>(view.format)));
		EXIT("unsupported stencil storage layout: address=0x%016" PRIx64 "\n",
		     plane.info.data.address);
	}
	CheckStencilStorageMeta(owner);
	if (plane.stencil_storage) return;
	const auto old_size = plane.AccountedSize();
	if (plane.backing.image != nullptr &&
	    (plane.backing.format != vk::Format::eR8Uint ||
	     !(plane.backing.usage & vk::ImageUsageFlagBits::eStorage) ||
	     plane.backing.extent != plane.info.extent || plane.backing.layers != 1 ||
	     plane.backing.mip_levels != 1)) {
		EXIT("unsupported existing stencil storage backing\n");
	}
	plane.info.pixel_format = vk::Format::eR8Uint;
	if (plane.backing.image == nullptr) plane.CreateBacking();
	plane.stencil_storage = true;
	m_total_used_memory += plane.AccountedSize() - old_size;
	plane.HeapChanged();
	owner.HeapChanged();
	++m_structure_generation;
	// An earlier sampled-stencil discovery may still name the native owner.
	if (owner.binding.is_bound || owner.binding.is_target) owner.binding.needs_rebind = true;
}

void TextureCache::FinishStencilStorage(ImageId id) {
	std::scoped_lock lock{m_lock};
	auto& plane = m_slot_images[id];
	if (!plane.stencil_storage || !plane.stencil_storage_pending) return;
	plane.stencil_storage_pending = false;
	if (!plane.binding.shader_write) return;
	auto& owner = m_slot_images[plane.depth_id];
	auto& scratch = StencilScratch();
	owner.CopyImageWithBuffer(plane, scratch, m_tiler, true);
	// Preserve independent CPU/buffer dirtiness of depth, and any CPU write that
	// arrived after acquisition. Do not call CommitGpuWrite here to clear it.
	owner.MarkGpuModified();
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || (image.depth_id && !image.stencil_storage) || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	// KYTY_STALE_REFRESH census: the path of the refreshes below.
	const StalePathScope stale_scope(*this, desc.type == BindingType::Storage ? StalePath::Storage
	                                                                          : StalePath::Texture);
	// Storage readback also queues the first GPU write since the CPU last wrote the image: an
	// image rewritten every frame would otherwise be downloaded at every GL2 writeback. GPU data
	// in the buffer cache over the whole image is not a CPU write. Read before RefreshImage
	// uploads the CPU write.
	const bool first_write =
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	bool acquired_stencil = false;
	if (image.stencil_storage && !image.stencil_storage_pending) {
		auto& owner = m_slot_images[image.depth_id];
		EXIT_IF(owner.binding.is_target);
		CheckStencilStorageMeta(owner);
		RefreshImage(image.depth_id);
		RefreshImage(id);
		auto& scratch = StencilScratch();
		image.CopyImageWithBuffer(owner, scratch, m_tiler, true);
		image.stencil_storage_pending = image.binding.is_bound;
		acquired_stencil = true;
		if (image.binding.shader_write) CommitGpuWrite(image);
	} else if (!image.stencil_storage) {
		RefreshImage(id);
	}
	if (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			if (!image.stencil_storage || acquired_stencil) CommitGpuWrite(image);
			TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.usage.render_target = true;
	// KYTY_STALE_REFRESH census: a first refresh here is the one predicate P is about.
	const StalePathScope stale_scope(*this, StalePath::ColorTarget);
	RefreshImage(id);
	CommitGpuWrite(image);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	const StalePathScope stale_scope(*this, StalePath::Depth); // KYTY_STALE_REFRESH census
	TouchImage(image);
	if (desc.info.HasSeparateStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                              static_cast<uint32_t>(offset / slice_size),
		                              desc.info.resources.layers};
	}
	if (desc.info.pixel_format == image.info.pixel_format && image.info.stencil != desc.info.stencil) {
		for (const auto plane_id : std::vector<ImageId>(image.stencil_ids)) {
			if (m_slot_images[plane_id].stencil_storage) DetachStencilStorage(plane_id);
		}
	}
	if (desc.info.pixel_format == image.info.pixel_format) image.info.stencil = desc.info.stencil;
	image.info.metadata = desc.info.metadata;
	if (desc.info.HasMetadata()) {
		const auto address  = desc.info.metadata.range.address;
		auto*      metadata = FindMeta(address);
		const bool fresh    = metadata == nullptr;
		if (fresh) {
			m_resolve_cache.Invalidate();
			metadata            = &m_surface_metas[address];
			m_meta_memo_address = address;
			m_meta_memo         = metadata;
		}
		// Key by the native image base; a layered binding may start at a later slice. Clear state
		// kept for another surface does not carry over when this HTile changes surfaces.
		if (fresh || metadata->depth_address != image.info.data.address) {
			// A fresh node's bitset is already zero.
			if (!fresh) {
				metadata->clear_mask.reset();
			}
			if (image.info.htile_initial_clear) {
				metadata->clear_mask.set();
			}
			metadata->depth_address = image.info.data.address;
			metadata->size          = 0;
			metadata->slice         = 0;
		}
		metadata->owner = id;
		// For KYTY_DIAG_META_CLEAR / KYTY_META_CLEAR_GUARD only. The range of a layered target
		// ends at the bound view's last slice, so keep the largest one bound for the surface: a
		// clear of every layer after a bind of the first slice is not an oversized write.
		metadata->size   = std::max(metadata->size, desc.info.metadata.range.size);
		// KYTY_META_CLEAR_GUARD=4: the bound range covers `resources.layers` slices from the
		// base, so the quotient is the metadata of one slice.
		if (const uint64_t bound_layers = desc.info.resources.layers; bound_layers != 0) {
			const uint64_t slice = desc.info.metadata.range.size / bound_layers;
			if (slice != 0 && (metadata->slice == 0 || slice < metadata->slice)) {
				metadata->slice = slice;
			}
		}
		metadata->kind   = desc.info.metadata.kind;
		metadata->width  = image.info.extent.width;
		metadata->height = image.info.extent.height;
		metadata->layers = image.info.resources.layers;
		metadata->format = static_cast<uint32_t>(image.backing.format);
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		if (desc.info.HasSeparateStencil()) {
			RefreshImage(AssociateStencil(id, desc.info.stencil));
		} else {
			const auto plane = FindStencilPlane(image, desc.info.stencil);
			if (plane) RefreshImage(plane);
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.buffer_sources = 0; // KYTY_REFRESH_SKIP: the image owns its range's data again.
	image.RefreshComplete();
	image.MarkGpuModified();
	if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
		// KYTY_STALE_REFRESH: the tick the command buffer being recorded will carry. The write
		// itself is recorded at this tick or a later one, which only makes rule 5 stricter.
		image.gpu_write_tick = m_scheduler.CurrentTick();
		image.exported       = false;
		image.fresh          = false;
	}
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear, ImageClearNote* note) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = DataAspect(owner.info.pixel_format);
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = owner.depth_id ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear,
		                             clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	if (note != nullptr) [[unlikely]] {
		*note = {.address = image.info.data.address,
		         .size    = image.info.data.size,
		         .width   = image.info.extent.width,
		         .height  = image.info.extent.height,
		         .depth   = image.info.extent.depth,
		         .levels  = image.info.resources.levels,
		         .layers  = image.info.resources.layers,
		         .format  = static_cast<uint32_t>(image.backing.format),
		         .aspect  = static_cast<uint32_t>(static_cast<vk::ImageAspectFlags::MaskType>(aspect))};
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count, subresources.base_layer,
	            subresources.layer_count},
	           clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	auto& image = m_slot_images[id];
	const auto aspects = ImageAspectMask(image.backing.format);
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		const StalePathScope stale_scope(*this, StalePath::PartialClear); // KYTY_STALE_REFRESH census
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasSeparateStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (GpuCheckpointsEnabled()) {
		MarkGpuCheckpoint(command.Handle(),
		                  fmt::format("clear image 0x{:x} {}x{}", image.info.data.address,
		                              image.info.extent.width, image.info.extent.height));
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             vk::CommandBuffer     command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.LinearLayout().slice_stride;
	const auto     transfer_bytes   = DepthStencilTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto             host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled  = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto&            image = m_texture_cache.m_slot_images[selected];
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	if (Common::MetaClearDiag::Enabled() &&
	    m_gpu_modified_ranges.Intersects(image.info.data.address, copy_size)) [[unlikely]] {
		// KYTY_DIAG_META_CLEAR: the image's bytes replace buffer bytes a GPU write produced.
		namespace MCD        = Common::MetaClearDiag;
		uint64_t dirty_bytes = 0;
		uint64_t dirty_begin = 0;
		uint64_t dirty_end   = 0;
		m_gpu_modified_ranges.ForEachInRange(image.info.data.address, copy_size,
		                                     [&](uint64_t begin, uint64_t end) {
			                                     if (dirty_bytes == 0) {
				                                     dirty_begin = begin;
				                                     dirty_end   = end;
			                                     }
			                                     dirty_bytes += end - begin;
		                                     });
		const auto& info = image.info;
		MCD::Note(MCD::Site::ImageSync,
		          MCD::Mix(MCD::Mix(MCD::Mix(diag_writer, info.data.address), copy_size), vaddr) | 1u,
		          m_scheduler.CurrentTick(),
		          fmt::format("image-sync cs={:016x} image={:#x} copy={:#x} image_size={:#x} "
		                      "bind={:#x} bind_size={:#x} extent={}x{}x{} levels={}/{} fmt={} "
		                      "gpu_dirty_bytes={:#x} first_dirty=[{:#x},{:#x})",
		                      diag_writer, info.data.address, copy_size, info.data.size, vaddr, size,
		                      info.extent.width, info.extent.height, info.extent.depth, levels,
		                      info.resources.levels, vk::to_string(image.backing.format),
		                      dirty_bytes, dirty_begin, dirty_end));
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	const auto marker = m_scheduler.BeginGpuMarker();
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	if (marker != UINT32_MAX) {
		m_scheduler.EndGpuMarker(marker, EmuMarkerName("emu: image->buffer sync", copy_size));
	}
	// Read the tick after DownloadImage, whose staging copy can submit.
	buffer.MarkGpuWrite(m_scheduler.CurrentTick());
	if (!m_trace_events.empty()) [[unlikely]] {
		// width:16 | height:16 | bytes per block:8 | tile mode:8 | levels:8 | format:8.
		const auto& info = image.info;
		NoteTraceEvent("image-sync", image.info.data.address, image.info.data.address + copy_size,
		               vaddr,
		               (uint64_t {info.extent.width} & 0xffffu) |
		                   ((uint64_t {info.extent.height} & 0xffffu) << 16u) |
		                   ((uint64_t {info.bytes_per_block} & 0xffu) << 32u) |
		                   ((static_cast<uint64_t>(info.tile_mode) & 0xffu) << 40u) |
		                   ((uint64_t {levels} & 0xffu) << 48u) |
		                   ((static_cast<uint64_t>(info.guest_format) & 0xffu) << 56u),
		               "read-at");
	}
	if (m_texture_cache.m_stale_refresh != TextureCache::StaleRefresh::Off) [[unlikely]] {
		// KYTY_STALE_REFRESH (review D1): the cached buffer now holds this image's pixels.
		image.exported = true;
	}
	const BufferWriteOrigin origin {.site = "image-download", .input = image.info.data.address};
	RecordGpuWrite(image.info.data.address, copy_size, buffer, &origin);
	return true;
}

bool TextureCache::DownloadImageMemory(ImageId id, uint8_t trace_source) {
	namespace FT = Common::FrameTrace;
	auto& image = m_slot_images[id];
	if (image.depth_id && !image.stencil_storage) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range = image.info.data;
	// KYTY_FRAME_TRACE: a GC eviction's download fills the open command buffer, which later CP
	// waits queue behind (2026-12-23 B 267 ms gap). End a = that command buffer's tick.
	const bool traced = FT::Open(FT::DetailTexture);
	if (traced) [[unlikely]] {
		FT::Emit(FT::Event::TextureDownloadBegin, range.address,
		         FT::WithKind(range.size, trace_source));
	}
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		if (traced) [[unlikely]] {
			FT::Note(FT::DetailTexture, FT::Event::TextureDownloadEnd, 0,
			         FT::WithKind(FT::TexturePathNone, trace_source));
		}
		return false;
	}
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
		image.exported = true; // KYTY_STALE_REFRESH: guest memory receives these pixels.
	}
	if (traced) [[unlikely]] {
		const auto path = UploadBinding(image) == BindingType::DepthTarget ? FT::TexturePathDepth
		                  : image.info.IsTiled()                          ? FT::TexturePathTiled
		                  : image.info.GetColorTransform() != ColorTransform::None
		                      ? FT::TexturePathTransform
		                      : FT::TexturePathLinear;
		FT::Note(FT::DetailTexture, FT::Event::TextureDownloadEnd, m_scheduler.CurrentTick(),
		         FT::WithKind(uint64_t {path} | uint64_t {image.info.resources.levels & 0xffu} << 8,
		                      trace_source));
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	m_pending_publishes.fetch_add(1, std::memory_order_acq_rel);
	// With storage readback, guest accesses to its pages wait until the stored data lands.
	if (m_readback_storage_images) {
		{
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.push_back({range, m_scheduler.CurrentTick()});
		}
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	// Tagged with the pages it writes and re-protects: an unmap of them waits for it
	// (KYTY_UNMAP_TARGETED).
	const auto page_begin = Common::AlignDown(range.address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(range.End(), TRACKER_PAGE_SIZE);
	m_scheduler.DeferPriorityOperation([this, download = std::move(download), range,
	                                    trapped = m_readback_storage_images] {
		download.buffer->Invalidate(download.offset, range.size);
		LibKernel::Memory::WriteBacking(range.address, download.mapped, range.size);
		if (trapped) {
			m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
			// Priority operations run in queue order, so this write-back is the oldest.
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.erase(m_write_backs.begin());
		}
		m_pending_publishes.fetch_sub(1, std::memory_order_acq_rel);
	}, page_begin, page_end - page_begin);
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (!m_readback_storage_images) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

uint32_t TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size, uint8_t source) {
	if (!GuestRange {address, size}.Valid()) {
		return 0;
	}
	std::scoped_lock lock {m_lock};
	const bool start_index = Common::AbSwitch::Enabled(Common::AbSwitch::IMAGE_START_INDEX);
	if (start_index && (!MayStartAt(address) || !m_image_starts.contains(address))) {
		return 0;
	}
	uint32_t marked = 0;
	ForEachImageWithAddress(address, [&](ImageId, Image& image) {
		if (image.info.data.address != address) {
			return;
		}
		// KYTY_REFRESH_SKIP=ab rides this bit: its own reader is off then.
		if (size < image.info.data.size / 4 &&
		    Common::AbSwitch::Enabled(Common::AbSwitch::PARTIAL_IMAGE_WRITES) &&
		    m_refresh_skip.mode != RefreshSkipMode::Ab) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::PartialImageWritesSkipped,
			                           image.info.data.size);
			return;
		}
		image.ClearGpuModified();
		image.MarkBufferModified();
		image.buffer_sources |= source; // KYTY_REFRESH_SKIP
		marked++;
	});
	return marked;
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	// Each layer holds its levels from the smallest up, and the tail levels share one block.
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.pitch        = std::max(info.pitch >> first, 1u);
	part.first_tail_level -= std::min(first, info.first_tail_level);
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	return true;
}

uint32_t TextureCache::DescribeImagesInRange(uint64_t address, uint64_t size,
                                             ImageOverlapNote* notes, uint32_t capacity) {
	if (!GuestRange {address, size}.Valid()) {
		return 0;
	}
	std::scoped_lock lock {m_lock};
	uint32_t         count = 0;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (!image.Overlaps(address, size)) {
			return;
		}
		if (count < capacity) {
			const auto& info = image.info;
			auto&       note = notes[count];
			note.address         = info.data.address;
			note.size            = info.data.size;
			note.width           = info.extent.width;
			note.height          = info.extent.height;
			note.bytes_per_block = info.bytes_per_block;
			note.format          = static_cast<uint32_t>(info.guest_format);
			note.tile_mode       = static_cast<uint32_t>(info.tile_mode);
			note.levels          = info.resources.levels;
			note.layers          = info.resources.layers;
			note.gpu_modified    = image.IsGpuModified();
			note.buffer_modified = image.IsBufferModified();
			note.cpu_dirty       = image.IsCpuDirty();
			note.tracked         = image.IsTracked();
			note.safe            = image.SafeToDownload();
			note.render_target   = image.usage.render_target;
			note.depth           = info.IsDepth();
		}
		count++;
	});
	return count;
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto       page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			owner.MarkCpuDirty();
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, owner);
		}
	}
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	return FindMeta(address) != nullptr;
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       metadata = FindMeta(address);
	if (metadata == nullptr || slice >= metadata->clear_mask.size()) {
		return false;
	}
	return metadata->clear_mask.test(slice);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       metadata = FindMeta(address);
	if (metadata == nullptr) {
		return false;
	}
	metadata->clear_mask.set();
	// KYTY_SHADOW_RATE: a whole clear of the tracked atlas's metadata begins its next frame.
	if (ShadowRate::Active()) [[unlikely]] {
		ShadowRate::NoteMetaClear(address);
	}
	// KYTY_CHAIN_CLASS: the next draw on this depth target applies the clear while it acquires
	// its targets (RenderExecutor::AcquireRenderTargets), so it must not keep the previous draw's.
	if (ChainClass::Tracking()) {
		ChainClass::NoteMetaClear();
	}
	return true;
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       metadata = FindMeta(address);
	if (metadata == nullptr || slice >= metadata->clear_mask.size()) {
		return false;
	}
	metadata->clear_mask.set(slice, is_clear);
	if (is_clear && ChainClass::Tracking()) {
		ChainClass::NoteMetaClear(); // As ClearMeta.
	}
	return true;
}

TextureCache::MetaNote TextureCache::DescribeMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	MetaNote         note {};
	const auto*      metadata = FindMeta(address);
	if (metadata == nullptr) {
		return note;
	}
	note.found         = true;
	note.kind          = metadata->kind;
	note.size          = metadata->size;
	note.slice         = metadata->slice;
	note.depth_address = metadata->depth_address;
	note.width         = metadata->width;
	note.height        = metadata->height;
	note.layers        = metadata->layers;
	note.format        = metadata->format;
	note.pending       = metadata->clear_mask.any();
	// Slots are reused: the owner counts as live only while it is still this surface's HTile image.
	if (const auto* owner = metadata->owner ? m_slot_images.try_get(metadata->owner) : nullptr;
	    owner != nullptr) {
		note.owner_live = owner->registered && !owner->depth_id &&
		                  owner->info.data.address == metadata->depth_address &&
		                  owner->info.metadata.range.address == address;
	}
	return note;
}

bool TextureCache::EraseMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	ForgetMetaMemo(address);
	if (m_surface_metas.erase(address) == 0) {
		return false;
	}
	// The surface metadata changed (as when FindDepthTarget registers an entry).
	m_resolve_cache.Invalidate();
	return true;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	ForgetMetaMemo();
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		if (ImageLossWanted() && owner->IsGpuModified()) {
			ReportImageLoss("unmap-drops-gpu-image", owner->info, true, owner->IsBufferModified(),
			                owner->IsCpuDirty());
		}
		FreeImage(id);
	}
}

// Dead aliases (2026-12-07, on by default since runs 4k-7..4k-10; KYTY_TEX_GC_ALIAS=0 turns it off,
// KYTY_TEX_GC_ALIAS=1,<age>,<recheck>,<checks> tunes it): a GPU-written image that nothing used for
// <age> collector ticks (default 3), whose whole guest range is covered by images that took a GPU
// write (render target, storage, not a copy) after its own last write, holds no live contents: the
// newer writes own those bytes. It is freed without the download the
// collector otherwise needs first, and which it only does under memory pressure. UFC 6 at native
// 4K: dynamic resolution re-creates the frame-graph targets at each resolution step over the same
// guest memory, and every step left a generation of written targets behind (censuses: 13-16.5 GB
// of images unused for 2-16 ticks, VRAM near the budget, GPU stalled at ~100% use and ~115 W,
// menus at 2-25 FPS). An image found not covered waits <recheck> ticks (default 32) before the
// next check; at most <checks> coverage checks run per tick (default 64).
TextureCache::DeadAliasStats TextureCache::CollectDeadAliases(uint64_t tick) {
	static const std::array<uint64_t, 4> config = [] {
		std::array<uint64_t, 4> v {1, 3, 32, 64};
		if (const char* e = std::getenv("KYTY_TEX_GC_ALIAS"); e != nullptr) {
			std::sscanf(e, "%llu%*c%llu%*c%llu%*c%llu", reinterpret_cast<unsigned long long*>(&v[0]),
			            reinterpret_cast<unsigned long long*>(&v[1]),
			            reinterpret_cast<unsigned long long*>(&v[2]),
			            reinterpret_cast<unsigned long long*>(&v[3]));
			std::printf("tex-gc: dead-alias collection %s, age %llu, recheck %llu, checks %llu\n",
			            v[0] != 0 ? "on" : "off", static_cast<unsigned long long>(v[1]),
			            static_cast<unsigned long long>(v[2]), static_cast<unsigned long long>(v[3]));
		}
		return v;
	}();
	DeadAliasStats stats;
	const uint64_t age = std::max<uint64_t>(config[1], 1);
	if (config[0] == 0 || tick < age) {
		return stats;
	}
	std::vector<ImageId> candidates;
	m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
	std::vector<std::pair<uint64_t, uint64_t>> cover;
	for (const auto id: candidates) {
		if (stats.checks >= config[3]) {
			break;
		}
		auto* owner = m_slot_images.try_get(id);
		if (owner == nullptr || !owner->registered || owner->depth_id ||
		    !owner->stencil_ids.empty() || owner->info.HasStencil() || !owner->SafeToDownload() ||
		    owner->binding.is_bound || owner->binding.is_target ||
		    owner->heap_refs.load(std::memory_order_relaxed) != 0u ||
		    owner->tick_accessed_last + age > tick ||
		    (owner->alias_check_tick != 0 && owner->alias_check_tick + config[2] > tick)) {
			continue;
		}
		owner->alias_check_tick = tick;
		stats.checks++;
		const uint64_t begin = owner->info.data.address;
		const uint64_t end   = owner->info.data.End();
		const uint64_t seq   = owner->gpu_write_seq;
		cover.clear();
		ForEachImageInRegion(begin, end - begin, [&](ImageId other_id, Image& other) {
			if (other_id != id && other.registered && other.gpu_write_seq > seq) {
				cover.emplace_back(std::max(begin, other.info.data.address),
				                   std::min(end, other.info.data.End()));
			}
		});
		std::sort(cover.begin(), cover.end());
		uint64_t covered = begin;
		for (const auto& [from, to]: cover) {
			if (from > covered) {
				break;
			}
			covered = std::max(covered, to);
		}
		if (covered < end) {
			continue;
		}
		stats.freed++;
		stats.bytes += owner->info.data.size;
		FreeImage(id);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	return stats;
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	if (m_stale_refresh != StaleRefresh::Off) [[unlikely]] {
		PrintStaleCensus(false); // KYTY_STALE_REFRESH census: one line per second.
	}
	if (m_graphics.CanReportMemoryUsage()) {
		// KYTY_IMAGE_RECLAIM: images waiting for the reclaim worker are released already; counted
		// as usage they would make this tick evict what the switch-off run keeps, without lowering
		// usage any sooner. queued is 0 with the switch off (then this is the value read before).
		const uint64_t usage  = m_graphics.GetDeviceMemoryUsage();
		const uint64_t queued = m_graphics.ImageReclaimQueuedBytes();
		m_total_used_memory   = usage - std::min(usage, queued);
	}
	// KYTY_VMA_HEAP_STATS=1 (diagnostic, 2026-12-07): once a second, "tex-gc:" with the device
	// usage the collector saw, its thresholds, and the evictions since the previous line. GC ticks
	// run on the GPU thread only.
	static struct {
		uint64_t                              ticks         = 0;
		uint64_t                              pressured     = 0;
		uint64_t                              critical      = 0;
		uint64_t                              evicted       = 0;
		uint64_t                              evicted_bytes = 0;
		uint64_t                              downloaded    = 0;
		uint64_t                              alias_checks  = 0;
		uint64_t                              alias_freed   = 0;
		uint64_t                              alias_bytes   = 0;
		std::chrono::steady_clock::time_point last {};
	} gc_stats;
	static const bool gc_trace = [] {
		const auto* setting = std::getenv("KYTY_VMA_HEAP_STATS");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	if (gc_trace) {
		gc_stats.ticks++;
		gc_stats.pressured += m_total_used_memory >= m_pressure_gc_memory ? 1 : 0;
		gc_stats.critical += m_total_used_memory >= m_critical_gc_memory ? 1 : 0;
		const auto now = std::chrono::steady_clock::now();
		if (now - gc_stats.last >= std::chrono::seconds(1)) {
			const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			                         std::chrono::system_clock::now().time_since_epoch())
			                         .count();
			std::printf("tex-gc: unix_ms=%lld used=%llu trigger=%llu pressure=%llu critical=%llu "
			            "ticks=%llu pressured_ticks=%llu critical_ticks=%llu evicted=%llu "
			            "evicted_bytes=%llu downloaded=%llu alias_checks=%llu alias_freed=%llu "
			            "alias_bytes=%llu\n",
			            static_cast<long long>(unix_ms),
			            static_cast<unsigned long long>(m_total_used_memory),
			            static_cast<unsigned long long>(m_trigger_gc_memory),
			            static_cast<unsigned long long>(m_pressure_gc_memory),
			            static_cast<unsigned long long>(m_critical_gc_memory),
			            static_cast<unsigned long long>(gc_stats.ticks),
			            static_cast<unsigned long long>(gc_stats.pressured),
			            static_cast<unsigned long long>(gc_stats.critical),
			            static_cast<unsigned long long>(gc_stats.evicted),
			            static_cast<unsigned long long>(gc_stats.evicted_bytes),
			            static_cast<unsigned long long>(gc_stats.downloaded),
			            static_cast<unsigned long long>(gc_stats.alias_checks),
			            static_cast<unsigned long long>(gc_stats.alias_freed),
			            static_cast<unsigned long long>(gc_stats.alias_bytes));
			// Image census (same switch): every 5 s above the trigger, registered images by ticks since
			// their last use, GPU writes, render-target use, heap residency and aliasing (guest range
			// overlaps another registered image: frame-graph transients share guest memory, native
			// images do not), then the 12 largest native shape/format groups. Bytes = VMA sizes.
			static std::chrono::steady_clock::time_point last_census {};
			if (m_total_used_memory >= m_trigger_gc_memory &&
			    now - last_census >= std::chrono::seconds(5)) {
				last_census = now;
				struct Entry {
					uint64_t   address = 0, end = 0, bytes = 0, age = 0;
					bool       gpu = false, rt = false, heap = false;
					vk::Format format = vk::Format::eUndefined;
					uint32_t   w = 0, h = 0, d = 0, layers = 0, levels = 0, samples = 0;
				};
				std::vector<Entry> entries;
				m_slot_images.ForEach([&](ImageId, const Image& image) {
					if (!image.registered || image.backing.allocation == nullptr) {
						return;
					}
					VmaAllocationInfo allocation {};
					vmaGetAllocationInfo(m_graphics.allocator, image.backing.allocation, &allocation);
					entries.push_back({image.info.data.address, image.info.data.End(), allocation.size,
					                   m_gc_tick - std::min(m_gc_tick, image.tick_accessed_last),
					                   image.IsGpuModified(), image.usage.render_target,
					                   image.heap_refs.load(std::memory_order_relaxed) != 0u,
					                   image.backing.format, image.backing.extent.width,
					                   image.backing.extent.height, image.backing.extent.depth,
					                   image.backing.layers, image.backing.mip_levels,
					                   image.backing.samples});
				});
				std::sort(entries.begin(), entries.end(),
				          [](const Entry& a, const Entry& b) { return a.address < b.address; });
				uint64_t total = 0, recent = 0, mid = 0, old = 0, gpu = 0, rt = 0, heap = 0, alias = 0,
				         alias_n = 0, max_end = 0;
				using GroupKey = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
				                            uint32_t>;
				// count, bytes, used in the last tick, GPU-modified, aliased
				std::map<GroupKey, std::array<uint64_t, 5>> groups;
				for (size_t i = 0; i < entries.size(); ++i) {
					const auto& e       = entries[i];
					const bool  aliased = e.address < max_end ||
					                     (i + 1 < entries.size() && entries[i + 1].address < e.end);
					max_end = std::max(max_end, e.end);
					total += e.bytes;
					(e.age <= 1 ? recent : e.age <= 16 ? mid : old) += e.bytes;
					gpu += e.gpu ? e.bytes : 0;
					rt += e.rt ? e.bytes : 0;
					heap += e.heap ? e.bytes : 0;
					if (aliased) {
						alias += e.bytes;
						alias_n++;
					}
					auto& g = groups[{e.w, e.h, e.d, e.layers, e.levels, static_cast<uint32_t>(e.format),
					                  e.samples}];
					g[0]++;
					g[1] += e.bytes;
					g[2] += e.age <= 1 ? 1 : 0;
					g[3] += e.gpu ? 1 : 0;
					g[4] += aliased ? 1 : 0;
				}
				std::printf("tex-census: unix_ms=%lld images=%zu bytes=%llu age0_1=%llu age2_16=%llu "
				            "age17p=%llu gpu=%llu rt=%llu heap=%llu alias=%llu alias_n=%llu\n",
				            static_cast<long long>(unix_ms), entries.size(),
				            static_cast<unsigned long long>(total),
				            static_cast<unsigned long long>(recent),
				            static_cast<unsigned long long>(mid), static_cast<unsigned long long>(old),
				            static_cast<unsigned long long>(gpu), static_cast<unsigned long long>(rt),
				            static_cast<unsigned long long>(heap),
				            static_cast<unsigned long long>(alias),
				            static_cast<unsigned long long>(alias_n));
				std::vector<std::pair<uint64_t, const std::pair<const GroupKey, std::array<uint64_t, 5>>*>>
				    top;
				top.reserve(groups.size());
				for (const auto& group: groups) {
					top.emplace_back(group.second[1], &group);
				}
				std::sort(top.begin(), top.end(),
				          [](const auto& a, const auto& b) { return a.first > b.first; });
				for (size_t i = 0; i < std::min<size_t>(top.size(), 12); ++i) {
					const auto& [key, g] = *top[i].second;
					const auto [w, h, d, layers, levels, format, samples] = key;
					std::printf("tex-census-group: unix_ms=%lld %ux%ux%u l%u m%u s%u %s n=%llu bytes=%llu "
					            "recent=%llu gpu=%llu alias=%llu\n",
					            static_cast<long long>(unix_ms), w, h, d, layers, levels, samples,
					            vk::to_string(static_cast<vk::Format>(format)).c_str(),
					            static_cast<unsigned long long>(g[0]),
					            static_cast<unsigned long long>(g[1]),
					            static_cast<unsigned long long>(g[2]),
					            static_cast<unsigned long long>(g[3]),
					            static_cast<unsigned long long>(g[4]));
				}
			}
			std::fflush(stdout);
			const auto keep_last = now;
			gc_stats             = {};
			gc_stats.last        = keep_last;
		}
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	{
		const auto dead = CollectDeadAliases(tick);
		gc_stats.alias_checks += dead.checks;
		gc_stats.alias_freed += dead.freed;
		gc_stats.alias_bytes += dead.bytes;
	}
	const auto collect = [&](bool allow_aggressive) {
		bool     pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool     aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		// KYTY_TEX_GC=<age>,<pressured age>,<critical age>,<critical deletions> (2026-11-21, experiment):
		// GC ages in GC ticks. The defaults keep LONGER-unused images under pressure (16/80/160).
		static const std::array<uint64_t, 4> gc = [] {
			// Defaults since 2026-11-21 (were 16/80/160/40): under pressure evict sooner, not later; at 4K
			// the old ages let VRAM fill to the budget (driver paging, 1-6 FPS menus).
			std::array<uint64_t, 4> v {16, 8, 4, 200};
			if (const char* e = std::getenv("KYTY_TEX_GC"); e != nullptr) {
				std::sscanf(e, "%llu%*c%llu%*c%llu%*c%llu", reinterpret_cast<unsigned long long*>(&v[0]),
				            reinterpret_cast<unsigned long long*>(&v[1]),
				            reinterpret_cast<unsigned long long*>(&v[2]),
				            reinterpret_cast<unsigned long long*>(&v[3]));
			}
			return v;
		}();
		uint64_t age        = gc[0];
		size_t   deletions  = 10;
		if (aggressive) {
			age       = gc[2];
			deletions = static_cast<size_t>(gc[3]);
		} else if (pressured) {
			age       = gc[1];
			deletions = 20;
		}
		age = std::min(age, tick);
		std::vector<ImageId> candidates;
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			// An edge write means the guest reused the memory: free the image without download.
			MarkDirtyIfEdgesModified(*owner);
			if (owner->SafeToDownload() &&
			    (!pressured || owner->info.HasStencil() ||
			     !DownloadImageMemory(id, Common::FrameTrace::TextureSourceGc))) {
				continue;
			}
			--deletions;
			gc_stats.evicted++;
			gc_stats.evicted_bytes += owner->info.data.size;
			gc_stats.downloaded += owner->SafeToDownload() ? 1 : 0;
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

bool TextureCache::DownloadQueuedImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id, Common::FrameTrace::TextureSourceQueued);
		}
	}
	m_download_images.clear();
	return downloaded;
}

} // namespace Libs::Graphics
