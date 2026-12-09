#include "graphics/host_gpu/renderer/resolveCache.h"

#include "common/abSwitch.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace Libs::Graphics {

// Registers are compared and copied as bytes: a struct copy need not keep padding, and padding
// can only make unchanged registers miss.
template <typename T>
static bool SameRegisters(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

ResolveCache::MultiMode ResolveCache::GetMultiMode() noexcept {
	static const MultiMode mode = [] {
		const char* value = std::getenv("KYTY_RESOLVE_MULTI");
		if (value == nullptr) return MultiMode::Off;
		if (std::strcmp(value, "1") == 0) return MultiMode::On;
		if (std::strcmp(value, "ab") == 0) return MultiMode::Ab;
		if (std::strcmp(value, "verify") == 0) return MultiMode::Verify;
		return MultiMode::Off;
	}();
	return mode;
}

bool ResolveCache::MultiStampAllowed() noexcept {
	switch (GetMultiMode()) {
		case MultiMode::On:
		case MultiMode::Verify: return true;
		case MultiMode::Ab:
			return Common::AbSwitch::Enabled(Common::AbSwitch::RECORD_BINDINGS_PAYLOAD);
		default: return false;
	}
}

bool ResolveCache::MultiTextures() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_RESOLVE_MULTI_TEX");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

bool ResolveCache::MultiReuseAllowed() noexcept {
	switch (GetMultiMode()) {
		case MultiMode::On: return true;
		case MultiMode::Ab:
			return Common::AbSwitch::Enabled(Common::AbSwitch::RECORD_BINDINGS_PAYLOAD);
		default: return false;
	}
}

ResolveStamp ResolveCache::Stamp(const ImageInfo& info, size_t candidates, ImageId found,
                                 bool multi_ok) const {
	// Only the sole image at the range is found again, unless multi_ok: then FindImage's first loop
	// picks the last image with the same backing in the range's fixed order, which depends only on
	// the image set (the epoch) and on the images' infos. Textures bind a stencil plane record's
	// depth owner, so a reuse would not access the record.
	const bool multi = candidates > 1 && multi_ok && MultiStampAllowed();
	if ((candidates != 1 && !multi) || !found ||
	    m_context.GetTextureCache().m_slot_images[found].depth_id) {
		return {};
	}
	const auto kind = info.metadata.kind;
	return {m_epoch, m_context.GetBufferCache().DrawWindow(),
	        m_context.GetCommandScheduler().CurrentTick(),
	        kind == ImageMetadataKind::Dcc || kind == ImageMetadataKind::Cmask, multi};
}

bool ResolveCache::Reuse(ImageId id, const ResolveStamp& stamp) {
	if (stamp.epoch != m_epoch ||
	    (stamp.clear_keys && (stamp.window != m_context.GetBufferCache().DrawWindow() ||
	                          stamp.tick != m_context.GetCommandScheduler().CurrentTick())) ||
	    (stamp.multi && !MultiReuseAllowed())) {
		return false;
	}
	auto& cache                                = m_context.GetTextureCache();
	cache.m_slot_images[id].tick_accessed_last = cache.m_gc_tick;
	return true;
}

// KYTY_VMA_HEAP_STATS=1 (diagnostic, 2026-12-07): every 5 s, "resolve-color:" counts the color
// target lookups and why FindColor missed: other registers than the slot's last lookup (and how
// many of those an 8-entry history per slot would have found reusable), the same registers but a
// result that was never reusable (FindImage saw several images at the range, or a stencil plane
// owner), an image-set change (Invalidate), or a clear-key result outside its draw window/tick.
// Run 4k-5 (fight): FindImage under ResolveRenderColorTarget was 4.2% of the CP thread.
namespace {

bool ResolveStatsEnabled() {
	static const bool enabled = [] {
		const char* setting = std::getenv("KYTY_VMA_HEAP_STATS");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	return enabled;
}

struct ColorHistoryEntry {
	HW::RenderTarget registers {};
	bool             exact_format = false;
	ResolveStamp     stamp;
};

struct ColorResolveStats {
	uint64_t calls          = 0;
	uint64_t hits           = 0;
	uint64_t miss_regs      = 0;
	uint64_t miss_regs_hist = 0;
	uint64_t miss_unstamped = 0;
	uint64_t miss_epoch     = 0;
	uint64_t miss_clear     = 0;
	uint64_t miss_multi_off = 0;
	uint64_t hits_multi     = 0;
	uint64_t verify_checked = 0;
	uint64_t verify_mismatch = 0;
	uint64_t invalidations  = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	std::array<std::array<ColorHistoryEntry, 8>, RENDER_COLOR_ATTACHMENTS_MAX> history {};
	std::array<uint32_t, RENDER_COLOR_ATTACHMENTS_MAX> next {};
};

ColorResolveStats& Stats() {
	static ColorResolveStats stats;
	return stats;
}

void PrintColorStats() {
	auto& s = Stats();
	if ((s.calls & 1023u) != 0) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(5)) {
		return;
	}
	const double seconds = std::chrono::duration<double>(now - s.last).count();
	s.last               = now;
	const auto unix_ms   = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
	std::printf("resolve-color: unix_ms=%lld seconds=%.1f calls=%llu hits=%llu miss_regs=%llu "
	            "miss_regs_hist8=%llu miss_unstamped=%llu miss_epoch=%llu miss_clear=%llu "
	            "miss_multi_off=%llu hits_multi=%llu verify_checked=%llu verify_mismatch=%llu "
	            "invalidations=%llu\n",
	            static_cast<long long>(unix_ms), seconds, static_cast<unsigned long long>(s.calls),
	            static_cast<unsigned long long>(s.hits),
	            static_cast<unsigned long long>(s.miss_regs),
	            static_cast<unsigned long long>(s.miss_regs_hist),
	            static_cast<unsigned long long>(s.miss_unstamped),
	            static_cast<unsigned long long>(s.miss_epoch),
	            static_cast<unsigned long long>(s.miss_clear),
	            static_cast<unsigned long long>(s.miss_multi_off),
	            static_cast<unsigned long long>(s.hits_multi),
	            static_cast<unsigned long long>(s.verify_checked),
	            static_cast<unsigned long long>(s.verify_mismatch),
	            static_cast<unsigned long long>(s.invalidations));
	std::fflush(stdout);
	s.calls = s.hits = s.miss_regs = s.miss_regs_hist = s.miss_unstamped = s.miss_epoch =
	    s.miss_clear = s.miss_multi_off = s.hits_multi = s.verify_checked = s.verify_mismatch =
	        s.invalidations = 0;
}

} // namespace

void ResolveCache::NoteInvalidate() noexcept {
	if (ResolveStatsEnabled()) {
		Stats().invalidations++;
	}
}

bool ResolveCache::FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                             RenderColorInfo& r) {
	const auto& last      = m_colors[slot];
	const bool  same_regs = last.exact_format == exact_format && SameRegisters(last.registers, rt);
	if (!same_regs || !Reuse(last.target.image_id, last.target.desc.stamp)) {
		if (ResolveStatsEnabled()) {
			auto&       s     = Stats();
			const auto& stamp = last.target.desc.stamp;
			const auto  now_ok = [&](const ResolveStamp& st) {
                return st.epoch == m_epoch &&
                       (!st.clear_keys ||
                        (st.window == m_context.GetBufferCache().DrawWindow() &&
                         st.tick == m_context.GetCommandScheduler().CurrentTick()));
			};
			s.calls++;
			if (!same_regs) {
				s.miss_regs++;
				for (const auto& entry: s.history[slot]) {
					if (entry.exact_format == exact_format && entry.stamp.epoch != 0 &&
					    SameRegisters(entry.registers, rt) && now_ok(entry.stamp)) {
						s.miss_regs_hist++;
						break;
					}
				}
			} else if (stamp.epoch == 0) {
				s.miss_unstamped++;
			} else if (stamp.epoch != m_epoch) {
				s.miss_epoch++;
			} else if (stamp.multi && !MultiReuseAllowed()) {
				s.miss_multi_off++;
			} else {
				s.miss_clear++;
			}
			PrintColorStats();
		}
		return false;
	}
	if (ResolveStatsEnabled()) {
		Stats().calls++;
		Stats().hits++;
		Stats().hits_multi += last.target.desc.stamp.multi ? 1u : 0u;
		PrintColorStats();
	}
	r = last.target;
	return true;
}

bool ResolveCache::PredictMultiColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                                     RenderColorInfo& r) const {
	const auto& last  = m_colors[slot];
	const auto& stamp = last.target.desc.stamp;
	if (!stamp.multi || stamp.epoch != m_epoch || last.exact_format != exact_format ||
	    !SameRegisters(last.registers, rt) ||
	    (stamp.clear_keys && (stamp.window != m_context.GetBufferCache().DrawWindow() ||
	                          stamp.tick != m_context.GetCommandScheduler().CurrentTick()))) {
		return false;
	}
	r = last.target;
	return true;
}

void ResolveCache::NoteMultiVerify(const RenderColorInfo& predicted, const RenderColorInfo& actual) {
	auto&       s    = Stats();
	const auto& pv   = predicted.desc.view_info;
	const auto& av   = actual.desc.view_info;
	const bool  same = predicted.image_id == actual.image_id && pv.base_level == av.base_level &&
	                  pv.level_count == av.level_count && pv.base_layer == av.base_layer &&
	                  pv.layer_count == av.layer_count && pv.format == av.format &&
	                  pv.type == av.type && predicted.guest_mip_level == actual.guest_mip_level &&
	                  predicted.guest_array_layer == actual.guest_array_layer;
	s.verify_checked++;
	if (!same) {
		s.verify_mismatch++;
		static uint32_t reported = 0;
		if (reported++ < 16) {
			std::printf("resolve-multi-verify: MISMATCH address=0x%llx predicted_image=%u "
			            "actual_image=%u base_level %u/%u base_layer %u/%u\n",
			            static_cast<unsigned long long>(actual.desc.info.data.address),
			            predicted.image_id.index, actual.image_id.index, pv.base_level,
			            av.base_level, pv.base_layer, av.base_layer);
			std::fflush(stdout);
		}
	}
}

void ResolveCache::SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                            const RenderColorInfo& r) {
	auto& last = m_colors[slot];
	std::memcpy(&last.registers, &rt, sizeof(rt));
	last.exact_format = exact_format;
	last.target       = r;
	if (ResolveStatsEnabled()) {
		auto& s     = Stats();
		auto& entry = s.history[slot][s.next[slot]++ % 8u];
		std::memcpy(&entry.registers, &rt, sizeof(rt));
		entry.exact_format = exact_format;
		entry.stamp        = r.desc.stamp;
	}
}

bool ResolveCache::FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
                             ImageId& id) {
	if (!SameRegisters(m_depth.registers, z) || !Reuse(m_depth.image_id, m_depth.desc.stamp)) {
		return false;
	}
	desc = m_depth.desc;
	id   = m_depth.image_id;
	return true;
}

void ResolveCache::SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc,
                            ImageId id) {
	std::memcpy(&m_depth.registers, &z, sizeof(z));
	m_depth.desc     = desc;
	m_depth.image_id = id;
}

} // namespace Libs::Graphics
