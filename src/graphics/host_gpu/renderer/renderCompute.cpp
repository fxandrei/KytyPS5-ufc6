#include "common/abSwitch.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/dispatchDims.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/coverageTrace.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/metaClearDiag.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/dispatchDimsGpu.h"
#include "graphics/host_gpu/renderer/drawPassStats.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/shadowRate.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/window/streamline.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <bit>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>
#include <string>
#include <limits>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {
namespace {

// KYTY_GPU_MARKERS (diagnostic, 2026-12-07): GPU time of what a dispatch records before its own
// timer (texture refreshes, buffer syncs, barriers and, for ray queries, the TLAS mirror) as
// "prep cs h<hash>[ rq]". Without KYTY_GPU_MARKERS BeginGpuMarker returns UINT32_MAX.
class DispatchPrepMarker final {
public:
	DispatchPrepMarker(CommandScheduler& scheduler, uint64_t hash, bool ray_query)
	    : m_scheduler(scheduler), m_scope(scheduler.BeginGpuMarker()), m_hash(hash),
	      m_ray_query(ray_query) {}
	~DispatchPrepMarker() { End(); }
	DispatchPrepMarker(const DispatchPrepMarker&)            = delete;
	DispatchPrepMarker& operator=(const DispatchPrepMarker&) = delete;

	void End() {
		if (m_scope != UINT32_MAX) {
			m_scheduler.EndGpuMarker(
			    m_scope, fmt::format("prep cs h{:016x}{}", m_hash, m_ray_query ? " rq" : ""));
			m_scope = UINT32_MAX;
		}
	}

private:
	CommandScheduler& m_scheduler;
	uint32_t          m_scope;
	uint64_t          m_hash;
	bool              m_ray_query;
};

} // namespace

static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

// KYTY_META_CLEAR_GUARD=3 and 4: metadata of a known size (0: unknown) that a write of `write`
// bytes at its base is not a clear of. 3: any write of another size than the metadata. 4: one
// that is neither of that size nor of whole array slices of a layered target (a multiple of one
// slice's metadata, at most the image's layer count times it).
static bool MetaSizeMismatch(const TextureCache::MetaNote& note, uint64_t write, uint32_t guard) {
	if (!note.found || note.size == 0 || write == note.size) {
		return false;
	}
	return !(guard == 4 && note.slice != 0 && write >= note.slice && write % note.slice == 0 &&
	         write / note.slice <= std::max<uint64_t>(note.layers, 1));
}

// KYTY_DIAG_META_CLEAR / KYTY_META_CLEAR_GUARD (common/metaClearDiag.h): the second half of
// TryConsumeComputeMetaClear for a dispatch it classified as a metadata clear (every written
// buffer is write-only and starts at a registered metadata key). Without the guard the decision
// is the default one, so the diagnostic alone changes nothing.
static bool ConsumeComputeMetaClearChecked(RenderContext& context,
                                           const ShaderComputeInputInfo& input, uint32_t guard,
                                           bool diag) {
	namespace MCD         = Common::MetaClearDiag;
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	auto&       cache     = context.GetTextureCache();
	const auto  oversized = [](const TextureCache::MetaNote& note, uint64_t write) {
		// A registered size of 0 is unknown (never from a depth bind): the default applies.
		return note.found && note.size != 0 && write > note.size;
	};
	const auto note_event = [&](const char* action, const ShaderBufferResource& descriptor,
	                            const TextureCache::MetaNote& note) {
		if (!diag) return;
		const auto base  = descriptor.Base48();
		const auto write = descriptor.GetSize();
		const bool over  = oversized(note, write);
		auto&      buffers = context.GetBufferCache();
		const bool valid   = GuestRange {base, write}.Valid();
		const char* kind   = note.kind == ImageMetadataKind::Htile  ? "htile"
		                     : note.kind == ImageMetadataKind::Dcc   ? "dcc"
		                     : note.kind == ImageMetadataKind::Cmask ? "cmask"
		                                                             : "unknown";
		// An oversized write is the event M1 predicts, and guards 3 and 4 run every write that
		// is not a clear of the metadata: each of those prints (key 0).
		const bool     every =
		    over || ((guard == 3 || guard == 4) && MetaSizeMismatch(note, write, guard));
		const uint64_t key =
		    every ? uint64_t {0}
		          : MCD::Mix(MCD::Mix(MCD::Mix(program.shader_hash, base), write), note.size) | 1u;
		MCD::Note(over ? MCD::Site::MetaOversize : MCD::Site::MetaClear, key,
		          context.GetCommandScheduler().CurrentTick(),
		          fmt::format("{} cs={:016x} base={:#x} write={:#x} records={} stride={} "
		                      "meta_kind={} meta_size={:#x} oversize={} depth={:#x} "
		                      "extent={}x{}x{} fmt={} owner={} pending={} buf_registered={} "
		                      "gpu_dirty={} guard={} groups={}x{}x{} slice={:#x}",
		                      action, program.shader_hash, base, write, descriptor.NumRecords(),
		                      descriptor.Stride(), kind, note.size, over ? 1 : 0,
		                      note.depth_address, note.width, note.height, note.layers,
		                      vk::to_string(static_cast<vk::Format>(note.format)),
		                      note.owner_live ? "live" : "gone", note.pending ? 1 : 0,
		                      valid && buffers.IsRegionRegistered(base, write) ? 1 : 0,
		                      valid && buffers.HasGpuDirtyBytes(base, write) ? 1 : 0, guard,
		                      input.workgroup_counts[0], input.workgroup_counts[1],
		                      input.workgroup_counts[2], note.slice));
	};
	// Guard 1: one write larger than its registered metadata means the memory is not (only) that
	// metadata any more, so the whole dispatch runs. Guard 3: so does one write of any other size
	// than its registered metadata (a genuine clear covers the metadata exactly). Guard 4: as 3,
	// but a write of whole array slices of a layered target is a clear as well.
	bool run = guard == 2;
	if (guard == 1 || guard == 3 || guard == 4) {
		for (uint32_t i = 0; i < program.info.buffers.size() && !run; i++) {
			if (!program.info.buffers[i].written) continue;
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			const auto note = cache.DescribeMeta(descriptor.Base48());
			run = guard == 1 ? oversized(note, descriptor.GetSize())
			                 : MetaSizeMismatch(note, descriptor.GetSize(), guard);
		}
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (!program.info.buffers[i].written) continue;
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		const auto base       = descriptor.Base48();
		const auto note       = cache.DescribeMeta(base);
		if (!run) {
			// The default: the first registered key takes the clear and ends the dispatch.
			if (cache.ClearMeta(base)) {
				note_event("consumed", descriptor, note);
				return true;
			}
		} else if (guard == 2) {
			// As upstream 01ce97388: the clear state is recorded and the stores still happen.
			(void)cache.ClearMeta(base);
			note_event("guard-run-recorded", descriptor, note);
		} else if (guard == 3 || guard == 4) {
			// The key and its clear state stay as they are: the next write that is a clear of
			// the metadata is consumed again.
			note_event(MetaSizeMismatch(note, descriptor.GetSize(), guard) ? "guard-run-mismatch"
			                                                               : "guard-run-kept",
			           descriptor, note);
		} else if (oversized(note, descriptor.GetSize())) {
			(void)cache.EraseMeta(base);
			note_event("guard-run-erased", descriptor, note);
		} else {
			// Beside an oversized write: left as it is, like metadata beside a plain write.
			note_event("guard-run-kept", descriptor, note);
		}
	}
	return false;
}

// The classification of TryConsumeComputeMetaClear, without its effects: whether the dispatch is
// one that function may turn into a metadata clear (KYTY_DISPATCH_DIMS_GPU asks before it takes a
// dispatch whose dimensions the CPU does not know).
static bool ComputeMetaClearCandidate(const ShaderComputeInputInfo& input, TextureCache& cache) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	// A whole-surface clear needs no XOR-swizzled tile addresses, and image and address writes
	// reach memory other than metadata.
	if (program.info.has_bitwise_xor || program.has_address_writes ||
	    std::ranges::any_of(program.info.images, [](const auto& image) { return image.written; })) {
		return false;
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		const bool  meta       = cache.IsMeta(descriptor.Base48());
		// Only write-only metadata becomes a clear: metadata that is also read is not proven to be
		// fully overwritten, and writes to other memory must still happen.
		if (resource.written != meta || (meta && resource.read)) {
			return false;
		}
	}
	return true;
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	auto&       cache     = buffer.GetContext().GetTextureCache();
	if (!ComputeMetaClearCandidate(input, cache)) {
		return false;
	}

	const auto guard = Common::MetaClearDiag::GuardMode();
	const bool diag  = Common::MetaClearDiag::Enabled();
	if (guard != 0 || diag) [[unlikely]] {
		return ConsumeComputeMetaClearChecked(buffer.GetContext(), input, guard, diag);
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource = program.info.buffers[i];
		if (resource.written) {
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			if (cache.ClearMeta(descriptor.Base48())) {
				return true;
			}
		}
	}
	return false;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	// Offset-or-swizzle bounds do not describe the element range proved by the shader.
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto     elements    = descriptor.NumRecords();
	const bool     covered     = fill.bounded_elements != 0
	                                 ? fill.bounded_elements == elements && invocations >= elements
	                                 : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

// KYTY_TRACE_PASS_IMAGES=<seconds> (2026-11-20, frame-generation track): for that long, starting
// KYTY_TRACE_PASS_AT seconds after the first traced dispatch (default 150), prints every compute
// dispatch with its shader hash, grid and bound images (guest address, Vulkan format, extent,
// sampled/storage). Used to find the game's temporal AA / upscale pass and its depth and motion
// vector inputs.
static void TracePassImages(const char* path, const ShaderComputeInputInfo& input,
                            const PreparedBindings& bindings, uint32_t x, uint32_t y,
                            uint32_t z) {
	static const double window = [] {
		const char* value = std::getenv("KYTY_TRACE_PASS_IMAGES");
		return value != nullptr ? std::atof(value) : 0.0;
	}();
	if (window <= 0.0) return;
	static const double start_after = [] {
		const char* value = std::getenv("KYTY_TRACE_PASS_AT");
		return value != nullptr ? std::atof(value) : 150.0;
	}();
	static const auto first = std::chrono::steady_clock::now();
	const double      since =
	    std::chrono::duration<double>(std::chrono::steady_clock::now() - first).count();
	if (since < start_after || since > start_after + window) return;
	std::string line = fmt::format("pass-images: t={:.4f} {} cs={:016x} grid={}x{}x{}", since, path,
	                               input.stage.module->info.shader_hash, x, y, z);
	for (size_t i = 0; i < bindings.images.size(); ++i) {
		const auto& image = bindings.images[i];
		if (!image.image_id) continue;
		const auto& info = image.desc.info;
		line += fmt::format(" [{} {:x} f{} {}x{}x{} {}]", i, info.data.address,
		                    static_cast<uint32_t>(info.pixel_format), info.extent.width,
		                    info.extent.height, info.resources.layers,
		                    image.desc.type == TextureCache::BindingType::Storage ? "st" : "tx");
	}
	line += '\n';
	std::fputs(line.c_str(), stdout);
}

// KYTY_TRACE_COVERAGE (common/coverageTrace.h): a dispatch with a storage image >= 1280 wide whose
// grid (groups_x * local_x) ends left of 0.98 * the image width while covering >= 0.98 of its
// height. With grid_known false (indirect arguments only on the GPU; nothing is read back), every
// such wide storage binding is listed under "dispatch-indirect" instead.
static void TraceDispatchCoverage(const char* path, RenderContext& context,
                                  const ShaderComputeInputInfo& input,
                                  const PreparedBindings& bindings, uint32_t x, uint32_t y,
                                  uint32_t z, bool grid_known, const char* grid_source) {
	namespace CT = Common::CoverageTrace;
	const uint32_t local_x = std::max(input.threads_num[0], 1u);
	const uint32_t local_y = std::max(input.threads_num[1], 1u);
	const uint64_t cover_x = uint64_t {x} * local_x;
	const uint64_t cover_y = uint64_t {y} * local_y;
	std::string    images;
	uint64_t       key   = CT::Mix(input.stage.module->info.shader_hash, x | uint64_t {y} << 32u);
	bool           found = false;
	for (size_t i = 0; i < bindings.images.size(); ++i) {
		const auto& image = bindings.images[i];
		if (!image.image_id || image.desc.type != TextureCache::BindingType::Storage) continue;
		const auto&    info   = image.desc.info;
		const uint32_t level  = image.desc.view_info.base_level;
		const uint32_t width  = std::max(info.extent.width >> level, 1u);
		const uint32_t height = std::max(info.extent.height >> level, 1u);
		if (width < 1280u) continue;
		if (grid_known && (static_cast<double>(cover_x) >= 0.98 * width ||
		                   static_cast<double>(cover_y) < 0.98 * height)) {
			continue;
		}
		if (!found && !CT::InWindowSlow()) return;
		found           = true;
		const auto& host = context.GetTextureCache().GetImage(image.image_id).info;
		key              = CT::Mix(key, info.data.address);
		images += fmt::format(" st{}=[{:#x} {} guest={}x{} mip={} host={}x{}{}]", i, info.data.address,
		                      vk::to_string(image.desc.view_info.format), width, height, level,
		                      std::max(host.extent.width >> level, 1u),
		                      std::max(host.extent.height >> level, 1u),
		                      grid_known ? fmt::format(" cover_x={:.3f}",
		                                               static_cast<double>(cover_x) / width)
		                                 : std::string {});
	}
	double now = 0.0;
	if (!found) return;
	const auto site = grid_known ? CT::Site::Dispatch : CT::Site::DispatchUnknownGrid;
	if (!CT::Admit(site, key | 1u, &now)) return;
	std::string line =
	    grid_known
	        ? fmt::format("{} cs={:016x} grid={}x{}x{} ({}) local={}x{}x{} threads={}x{}", path,
	                      input.stage.module->info.shader_hash, x, y, z, grid_source, local_x,
	                      local_y, std::max(input.threads_num[2], 1u), cover_x, cover_y)
	        : fmt::format("{} cs={:016x} grid=gpu-only local={}x{}x{} args={:#x}", path,
	                      input.stage.module->info.shader_hash, local_x, local_y,
	                      std::max(input.threads_num[2], 1u), input.indirect_args_address);
	if (input.dispatch_thread_dimensions) {
		line += fmt::format(" thread_dims={}x{}x{}", input.dispatch_threads_num[0],
		                    input.dispatch_threads_num[1], input.dispatch_threads_num[2]);
	}
	line += images;
	CT::Print(site, now, line);
}

// KYTY_DLSSG=1 (frame generation, 2026-11-20): per frame, counts the R32_SFLOAT sampled images the
// compute passes bind (UFC 6 samples its depth that way in ~40 passes) and, at the game's temporal AA
// dispatch, tags its motion vectors and the most used R32F image of the same size as depth.
struct DlssgDepthCandidate {
	ImageId                       id;
	Streamline::TagImage          image;
	uint32_t                      uses = 0;
};
static std::vector<DlssgDepthCandidate> g_dlssg_depth;

static Streamline::TagImage DlssgTagImage(TextureCache& cache, const TextureBinding& binding) {
	Streamline::TagImage tag {};
	auto& image = cache.GetImage(binding.image_id);
	tag.image   = static_cast<VkImage>(image.backing.image);
	tag.view    = static_cast<VkImageView>(binding.image_view);
	tag.format  = static_cast<uint32_t>(image.backing.format);
	tag.width   = image.backing.extent.width;
	tag.height  = image.backing.extent.height;
	tag.layout  = static_cast<uint32_t>(image.backing.subresource_states.empty() ? image.backing.state.layout : image.backing.subresource_states[0].layout);
	return tag;
}

// Measurement only (2026-11-21): KYTY_SKIP_CS=<hash>[;<hash>] drops the dispatches of those compute
// shaders (shader_hash in hex, as the GPU timer labels print it). Rendering changes; never an FPS claim.
static bool SkipComputeShader(uint64_t hash) {
	static const std::vector<uint64_t> list = [] {
		std::vector<uint64_t> out;
		const char* v = std::getenv("KYTY_SKIP_CS");
		if (v == nullptr) return out;
		std::string text(v);
		size_t      begin = 0;
		while (begin < text.size()) {
			const auto end = text.find_first_of(";|+ ", begin);
			const auto tok = text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
			if (!tok.empty()) out.push_back(std::strtoull(tok.c_str(), nullptr, 16));
			begin = end == std::string::npos ? text.size() : end + 1;
		}
		std::printf("skip-cs: %zu shader hashes\n", out.size());
		return out;
	}();
	return !list.empty() && std::find(list.begin(), list.end(), hash) != list.end();
}

static void DlssgNoteDispatch(RenderContext& context, CommandBuffer& buffer,
                              const ShaderComputeInputInfo& input, const PreparedBindings& bindings) {
	if (!Streamline::Active()) return;
	auto& cache = context.GetTextureCache();
	for (const auto& binding: bindings.images) {
		if (!binding.image_id || binding.desc.type == TextureCache::BindingType::Storage ||
		    binding.desc.info.pixel_format != vk::Format::eR32Sfloat || !binding.image_view)
			continue;
		auto it = std::ranges::find(g_dlssg_depth, binding.image_id, &DlssgDepthCandidate::id);
		if (it == g_dlssg_depth.end()) {
			g_dlssg_depth.push_back({binding.image_id, {}, 0});
			it = std::prev(g_dlssg_depth.end());
		}
		it->image = DlssgTagImage(cache, binding);
		it->uses++;
	}
	if (input.stage.module->info.shader_hash != Streamline::TaaShaderHash()) return;
	const auto mvec_index = Streamline::MotionVectorBinding();
	if (mvec_index < bindings.images.size() && bindings.images[mvec_index].image_id &&
	    bindings.images[mvec_index].image_view) {
		const auto motion = DlssgTagImage(cache, bindings.images[mvec_index]);
		const DlssgDepthCandidate* best = nullptr;
		for (const auto& candidate: g_dlssg_depth) {
			if (candidate.image.width == motion.width && candidate.image.height == motion.height &&
			    (best == nullptr || candidate.uses > best->uses))
				best = &candidate;
		}
		if (best != nullptr) {
			// The TAA constant buffer (buffer 0): read at dispatch time - it is ring-allocated per frame.
			Streamline::FrameConstants constants {};
			const auto& snapshot = *input.stage.resources;
			if (!snapshot.buffers.empty()) {
				const auto vsharp = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[0]);
				const auto base   = vsharp.Base48();
				uint32_t   cb[40] {};
				if (base != 0 && vsharp.GetSize() >= sizeof(cb) &&
				    !context.GetBufferCache().HasGpuDirtyBytes(base, sizeof(cb)) &&
				    LibKernel::Memory::TryReadBacking(base, cb, sizeof(cb))) {
					const auto f        = [&](uint32_t i) { return std::bit_cast<float>(cb[i]); };
					const float a       = f(0);
					const float b       = f(1);
					constants.jitter_x  = f(28);
					constants.jitter_y  = f(29);
					constants.width     = cb[4];
					constants.height    = cb[5];
					constants.reset     = cb[39] == 0;
					constants.near_z    = (1.0f - a) != 0.0f ? b / (1.0f - a) : 0.1f;
					constants.far_z     = a < 0.0f ? -b / a : 100000.0f;
					constants.valid     = constants.near_z > 0.0f && constants.width != 0 &&
					                      constants.height != 0;
				}
			}
			Streamline::TagFrame(static_cast<VkCommandBuffer>(buffer.Handle()), motion, best->image,
			                     constants);
		}
	}
	g_dlssg_depth.clear();
}

// Opt-in attribution only. This logs the physical buffer actually bound (which can be a stream
// copy), and can surround selected dispatches with full dependencies. It is not an FPS mode.
static bool ComputeDiagnosticEnabled() {
	static const bool enabled = [] {
		const auto* path = std::getenv("KYTY_COMPUTE_DIAG");
		return path != nullptr && *path != '\0';
	}();
	return enabled;
}

static CommandScheduler::IndirectCopyNote DescribeIndirectCopy(RenderContext& context,
                                                               const PreparedBindings& bindings,
                                                               uint64_t module) {
	CommandScheduler::IndirectCopyNote note {};
	note.module = module;
	if (bindings.shader_data.size() >= note.extent.size()) {
		std::copy_n(bindings.shader_data.begin(), note.extent.size(), note.extent.begin());
	}
	auto& cache = context.GetBufferCache();
	const auto& stream = cache.GetUtilityBuffer(MemoryUsage::Stream);
	for (size_t i = 0; i < note.bindings.size(); ++i) {
		const auto& guest = bindings.buffer_sources[i];
		const auto& native = bindings.buffers[i];
		auto& binding = note.bindings[i];
		binding.buffer = native.buffer;
		binding.offset = native.offset;
		binding.range  = native.range;
		binding.guest  = guest.address;
		binding.size   = guest.size;
		if (!native.buffer) continue;
		if (native.buffer == stream.Handle()) {
			binding.memory_usage = static_cast<int>(MemoryUsage::Stream);
			// This buffer holds an upload made by the recording thread. Capture
			// its first guest word now, before the stream can recycle the range.
			if (guest.size >= sizeof(uint32_t) && native.range != vk::WholeSize &&
			    native.range >= guest.size) {
				const auto offset = native.offset + (native.range - guest.size);
				const auto mapped = stream.Mapped();
				if (offset <= mapped.size() && mapped.size() - offset >= sizeof(uint32_t)) {
					uint32_t word = 0;
					std::memcpy(&word, mapped.data() + offset, sizeof(word));
					binding.stream_first_word = word;
				}
			}
		} else if (guest.id) {
			const auto& buffer = cache.GetBuffer(guest.id);
			if (buffer.Handle() == native.buffer) {
				binding.memory_usage = static_cast<int>(buffer.Usage());
				binding.last_write_tick = buffer.LastGpuWriteTick();
				binding.object          = &buffer;
			}
		}
	}
	const auto& source = note.bindings[0];
	if (source.size == sizeof(uint32_t) &&
	    source.memory_usage == static_cast<int>(MemoryUsage::Guest)) {
		BufferWriteOrigin origin;
		const auto writer = cache.NewestCoveringWrite(source.guest, &origin);
		note.source_sequence = cache.NextWriteTraceSequence();
		if (writer.end > source.guest && writer.end - source.guest >= source.size) {
			note.origin              = origin;
			note.source_writer       = writer.writer;
			note.source_writer_tick  = writer.tick;
			note.source_write_begin  = writer.begin;
			note.source_write_end    = writer.end;
		}
	}
	return note;
}

// KYTY_BINDING_NOTES: the buffer bindings of a selected dispatch, for the stall report.
static void NoteSelectedBindings(RenderContext& context, CommandScheduler& scheduler,
                                 const PreparedBindings& bindings, uint64_t submit,
                                 uint64_t shader, uint64_t module, uint32_t x, uint32_t y,
                                 uint32_t z, bool indirect) {
	CommandScheduler::BindingNote note {};
	note.submit   = submit;
	note.shader   = shader;
	note.module   = module;
	note.groups   = {x, y, z};
	note.indirect = indirect;
	note.user_count =
	    static_cast<uint32_t>(std::min<size_t>(bindings.shader_data.size(), note.user.size()));
	std::copy_n(bindings.shader_data.begin(), note.user_count, note.user.begin());
	auto&       cache  = context.GetBufferCache();
	const auto& stream = cache.GetUtilityBuffer(MemoryUsage::Stream);
	const auto  count  = std::min(bindings.buffers.size(), bindings.buffer_sources.size());
	note.count         = static_cast<uint32_t>(std::min<size_t>(count, note.slots.size()));
	for (uint32_t i = 0; i < note.count; ++i) {
		const auto& guest  = bindings.buffer_sources[i];
		const auto& native = bindings.buffers[i];
		auto&       slot   = note.slots[i];
		slot.native        = native.buffer;
		slot.native_offset = native.offset;
		slot.range         = native.range;
		slot.guest         = guest.address;
		slot.size          = guest.size;
		if (!native.buffer) continue;
		if (native.range != vk::WholeSize && native.range >= guest.size) {
			slot.guest_offset = native.offset + (native.range - guest.size);
		}
		if (native.buffer == stream.Handle()) {
			slot.usage = static_cast<int>(MemoryUsage::Stream);
			// A CPU upload the stream may recycle: copy its first words now.
			const auto mapped = stream.Mapped();
			if (slot.guest_offset != UINT64_MAX && slot.guest_offset <= mapped.size()) {
				const auto words = static_cast<uint32_t>(std::min<uint64_t>(
				    {guest.size / 4u, slot.record_words.size(),
				     (mapped.size() - slot.guest_offset) / 4u}));
				std::memcpy(slot.record_words.data(), mapped.data() + slot.guest_offset, words * 4u);
				slot.record_count = words;
			}
		} else if (guest.id) {
			const auto& buffer = cache.GetBuffer(guest.id);
			if (buffer.Handle() == native.buffer) {
				slot.usage  = static_cast<int>(buffer.Usage());
				slot.object = &buffer;
			}
		}
		if (guest.address != 0 && guest.size >= 4u) {
			BufferWriteOrigin origin;
			const auto        writer = cache.NewestCoveringWrite(guest.address, &origin);
			slot.writer_begin        = writer.begin;
			slot.writer_end          = writer.end;
			slot.writer_tick         = writer.tick;
			slot.writer_shader       = writer.writer;
			slot.origin              = origin;
		}
	}
	scheduler.NoteBindings(note);
}

// This copy shader uses the same DWORD index for both bindings. Target small
// writes covering the instance word of the observed 256-byte-aligned records.
struct IndirectCopyProbe {
	struct Word {
		vk::Buffer buffer;
		uint64_t offset;
		uint64_t guest;
	};
	Word source {};
	Word destination {};

	static IndirectCopyProbe Find(const PreparedBindings& bindings) {
		if (bindings.buffer_sources.size() != 2 || bindings.buffers.size() != 2) return {};
		const auto& destination = bindings.buffer_sources[1];
		const auto relative = (4u - destination.address) & 255u;
		if (destination.size > sizeof(vk::DrawIndirectCommand) ||
		    relative + sizeof(uint32_t) > destination.size)
			return {};
		const auto word = [&](size_t index) -> Word {
			const auto& guest = bindings.buffer_sources[index];
			const auto& native = bindings.buffers[index];
			if (guest.address == 0 || relative + sizeof(uint32_t) > guest.size ||
			    native.buffer == nullptr || native.range == vk::WholeSize ||
			    native.range < guest.size)
				return {};
			const auto offset = native.offset + (native.range - guest.size) + relative;
			if ((offset & 3u) != 0) return {};
			return {native.buffer, offset, guest.address + relative};
		};
		return {word(0), word(1)};
	}

	void Capture(CommandScheduler& scheduler, vk::CommandBuffer command, bool before) const {
		if (source.buffer != nullptr)
			scheduler.ProbeIndirectWord(source.buffer, source.offset, source.guest,
			                            before ? "copy-source-before" : "copy-source-after");
		scheduler.ProbeIndirectWord(destination.buffer, destination.offset, destination.guest,
		                            before ? "copy-destination-before" : "copy-destination-after");
		// The instrumentation adds transfer reads. Keep subsequent writes behind them.
		GuestFlushBarrier(command);
	}
};

// Ordered GPU-side samples from the final Vulkan descriptor. The same guest range
// can move between native buffers between dispatches. Keep both identities in the CSV.
// KYTY_COUNT_TRACE: what reached the selected consumer binding since its previous dispatch, after
// its bindings are prepared and before its work is recorded.
static void ReportCountTrace(RenderContext& context, const PreparedBindings& bindings, uint64_t hash,
                             uint64_t submit) {
	if (!BufferCache::CountTraceEnabled()) [[likely]] return;
	const auto [shader, slot] = BufferCache::CountTraceConsumer();
	if (hash != shader || slot >= bindings.buffer_sources.size()) return;
	const auto& guest = bindings.buffer_sources[slot];
	context.GetBufferCache().ReportCountTrace(hash, submit, guest.address, guest.size);
}

struct ComputeBindingProbe {
	vk::Buffer buffer {};
	uint64_t offset {}, guest {}, size {}, hash {}, submit {};
	uint32_t slot {}, extra {};

	static ComputeBindingProbe Find(CommandScheduler& scheduler, const PreparedBindings& bindings,
	                                uint64_t hash, uint64_t submit) {
		if (!GpuComputeBindingProbeEnabled()) return {};
		static const auto slots = [] {
			std::unordered_map<uint64_t, uint32_t> result;
			const char* value = std::getenv("KYTY_GPU_BUFFER_WORD_SLOTS");
			std::string_view list = value ? value : "";
			// One hex shader hash and decimal buffer slot per entry, e.g. abcd:3+ef01:1.
			while (!list.empty()) {
				const auto end = list.find('+');
				const auto entry = list.substr(0, end);
				const auto colon = entry.find(':');
				if (colon == entry.npos) return decltype(result){};
				const auto* first = entry.data();
				const auto* last = first + entry.size();
				uint64_t shader {};
				uint32_t slot {};
				const auto h = std::from_chars(first, first + colon, shader, 16);
				const auto s = std::from_chars(first + colon + 1, last, slot);
				if (h.ec != std::errc{} || h.ptr != first + colon || s.ec != std::errc{} ||
				    s.ptr != last || !result.emplace(shader, slot).second) return decltype(result){};
				if (end == list.npos) break;
				list.remove_prefix(end + 1);
			}
			return result;
		}();
		const auto selected = slots.find(hash);
		if (selected == slots.end()) return {};
		const auto slot = selected->second;
		if (slot >= bindings.buffers.size() || slot >= bindings.buffer_sources.size()) return {};
		const auto& native = bindings.buffers[slot];
		const auto& guest = bindings.buffer_sources[slot];
		if (!native.buffer || !guest.address || guest.size < 4 || native.range == vk::WholeSize ||
		    native.range < guest.size || native.range > UINT64_MAX - native.offset) return {};
		const uint64_t offset = native.offset + (native.range - guest.size);
		if ((offset & 3u) != 0) return {};
		static const uint32_t extra_offset = [] {
			const char* value = std::getenv("KYTY_GPU_BUFFER_WORD_BYTE_OFFSET");
			if (!value) return 0u;
			uint32_t bytes {};
			const char* end = value + std::strlen(value);
			const auto parsed = std::from_chars(value, end, bytes);
			return parsed.ec == std::errc{} && parsed.ptr == end && (bytes & 3u) == 0 ? bytes : 0u;
		}();
		const uint32_t extra = extra_offset <= guest.size - 4 ? extra_offset : 0;
		if (!scheduler.ReserveBufferWordProbes(extra ? 4 : 2)) return {};
		return {native.buffer, offset, guest.address, guest.size, hash, submit, slot, extra};
	}

	void Capture(CommandScheduler& scheduler, vk::CommandBuffer command, const char* phase) const {
		if (!buffer) return;
		const auto handle = std::bit_cast<uint64_t>(static_cast<VkBuffer>(buffer));
		const auto sample = [&](uint32_t relative) {
			scheduler.ProbeBufferWord(buffer, offset + relative,
			    fmt::format("cs-binding h{:016x} {} submit={} slot={} guest={:#x} size={} native={:#x} rel={}",
			                hash, phase, submit, slot, guest, size, handle, relative));
		};
		sample(0);
		if (extra) sample(extra);
		GuestFlushBarrier(command);
	}
};

static bool TraceComputeDiagnostic(RenderContext& context, const ShaderComputeInputInfo& input,
                                   const PreparedBindings& bindings, bool indirect, bool& isolate) {
	struct Trace {
		std::FILE*                             file = nullptr;
		std::vector<uint64_t>                  hashes;
		std::unordered_map<uint64_t, uint64_t> last;
		bool                                   isolate = false;
		uint32_t                               rows    = 0;
		Trace() {
			const auto* path     = std::getenv("KYTY_COMPUTE_DIAG");
			file                 = path != nullptr ? std::fopen(path, "w") : nullptr;
			const auto* selected = std::getenv("KYTY_COMPUTE_DIAG_HASHES");
			if (selected != nullptr) {
				std::string list(selected);
				for (size_t begin = 0; begin < list.size();) {
					const auto end    = list.find(';', begin);
					const auto token  = list.substr(begin, end - begin);
					char*      parsed = nullptr;
					const auto hash   = std::strtoull(token.c_str(), &parsed, 16);
					if (parsed != token.c_str() && *parsed == '\0') hashes.push_back(hash);
					if (end == std::string::npos) break;
					begin = end + 1;
				}
			}
			const auto* serial = std::getenv("KYTY_COMPUTE_DIAG_ISOLATE");
			isolate            = serial != nullptr && std::strcmp(serial, "1") == 0;
			if (file != nullptr) {
				std::fprintf(
				    file, "monotonic_us,tick,hash,module,indirect,role,resource,descriptor,guest,"
				          "guest_size,stride,records,written,native,offset,range,allocation_size,"
				          "usage,memory_flags,mapped,coherent\n");
				std::fflush(file);
				std::printf(
				    "Compute diagnostic: enabled; isolate=%s selected=%zu timing_gates=2 (not an FPS run)\n",
				    isolate ? "true" : "false", hashes.size());
			}
		}
		~Trace() {
			if (file != nullptr) std::fclose(file);
		}
	};
	static Trace trace;
	const auto&  program = input.stage.module->info;
	if (trace.file == nullptr ||
	    (!trace.hashes.empty() &&
	     std::ranges::find(trace.hashes, program.shader_hash) == trace.hashes.end()))
		return false;
	const auto now  = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now().time_since_epoch())
	                                            .count());
	auto&      last = trace.last[program.shader_hash];
	if (trace.rows < 20000 && (last == 0 || now - last >= 1000000)) {
		last             = now;
		auto&      cache = context.GetBufferCache();
		const auto emit  = [&](const char* role, int resource, int descriptor, uint64_t guest,
                              uint64_t size, uint32_t stride, uint32_t records, bool written,
                              const vk::DescriptorBufferInfo& native, const Buffer* backing) {
            const auto raw    = static_cast<VkBuffer>(native.buffer);
            uint64_t   handle = 0;
            static_assert(sizeof(raw) == sizeof(handle));
            std::memcpy(&handle, &raw, sizeof(handle));
            const auto flags =
                backing != nullptr ? static_cast<uint32_t>(backing->MemoryProperties()) : 0u;
            std::fprintf(trace.file,
			              "%" PRIu64 ",%" PRIu64 ",%016" PRIx64 ",%" PRIu64
			              ",%u,%s,%d,%d,%016" PRIx64 ",%" PRIu64 ",%u,%u,%u,%016" PRIx64 ",%" PRIu64
			              ",%" PRIu64 ",%" PRIu64 ",%d,%u,%u,%u\n",
			              now, context.GetCommandScheduler().CurrentTick(), program.shader_hash,
			              input.stage.module->id, indirect ? 1u : 0u, role, resource, descriptor,
			              guest, size, stride, records, written ? 1u : 0u, handle,
			              uint64_t {native.offset}, uint64_t {native.range},
                         backing != nullptr ? backing->Size() : 0,
                         backing != nullptr ? static_cast<int>(backing->Usage()) : -1, flags,
			              backing != nullptr && !backing->Mapped().empty(),
			              backing != nullptr && backing->IsCoherent());
            ++trace.rows;
		};
		for (uint32_t i = 0; i < program.info.buffers.size(); ++i) {
			const auto& metadata = program.info.buffers[i];
			const auto  index    = metadata.descriptor_index;
			if (index == UINT32_MAX || index >= bindings.buffers.size() ||
			    index >= bindings.buffer_sources.size())
				continue;
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(input.stage.resources->buffers[i]);
			const auto&   native  = bindings.buffers[index];
			const Buffer* backing = nullptr;
			if (const auto id = bindings.buffer_sources[index].id; id) {
				const auto& candidate = cache.GetBuffer(id);
				if (candidate.Handle() == native.buffer) backing = &candidate;
			}
			if (backing == nullptr) {
				for (const auto usage: {MemoryUsage::Stream, MemoryUsage::Upload,
				                        MemoryUsage::Download, MemoryUsage::DeviceLocal}) {
					const auto& candidate = cache.GetUtilityBuffer(usage);
					if (candidate.Handle() == native.buffer) backing = &candidate;
				}
			}
			emit("buffer", static_cast<int>(i), static_cast<int>(index), descriptor.Base48(),
			     descriptor.GetSize(), descriptor.Stride(), descriptor.NumRecords(),
			     metadata.written, native, backing);
		}
		if (program.info.uses_gds) {
			const auto* gds = cache.GetGdsBuffer();
			emit("gds", -1, -1, 0, gds->Size(), 4, static_cast<uint32_t>(gds->Size() / 4), true,
			     vk::DescriptorBufferInfo {gds->Handle(), 0, gds->Size()}, gds);
		}
		std::fflush(trace.file);
	}
	isolate = trace.isolate;
	return true;
}

static void TraceByteStorageFallback(const char* path, const ShaderComputeInputInfo& input,
                                    uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
	static const bool enabled = std::getenv("KYTY_TRACE_STENCIL_STORAGE") != nullptr;
	if (!enabled) return;
	const auto& program = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	for (size_t i = 0; i < std::min(program.info.images.size(), resources.images.size()); ++i) {
		const auto& resource = program.info.images[i];
		const auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
		if (!resource.written ||
		    resource.resource_class != ShaderRecompiler::IR::ImageResourceClass::Storage ||
		    descriptor.Format() != Prospero::BufferFormat::k8UInt) continue;
		const auto& fill = resources.uniform_fill;
		Log::WriteToConsoleAndLog(fmt::format(
		    "Byte storage fallback: path={} shader=0x{:016x} module={} resource={} "
		    "address=0x{:016x} dispatch={}x{}x{} mode=0x{:x} threads={}x{}x{} "
		    "thread_dimensions={} fill_kind={} fill_value={} stride={}x{}x{} "
		    "specialization_reads={} type={} extent={}x{} layers={}+{} mip={}..{} "
		    "meta={} write_compress={} swizzle_x={}\n",
		    path, program.shader_hash, input.stage.module->id, i, descriptor.Base40(),
		    x, y, z, mode, input.threads_num[0], input.threads_num[1], input.threads_num[2],
		    input.dispatch_thread_dimensions, static_cast<uint32_t>(fill.kind), fill.value,
		    fill.group_stride[0], fill.group_stride[1], fill.group_stride[2],
		    resources.specialization_reads.size(), static_cast<uint32_t>(descriptor.Type()),
		    descriptor.Width5() + 1u, descriptor.Height5() + 1u, descriptor.BaseArray5(),
		    descriptor.Depth() + 1u, descriptor.BaseLevel(), descriptor.LastLevel(),
		    descriptor.MetaCompress(), descriptor.WriteCompress(), descriptor.DstSelX()));
	}
}

bool RenderExecutor::TryConsumeComputeFill(const ShaderComputeInputInfo& input,
                                           CommandBuffer& command, uint32_t group_x,
                                           uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX)
				return false;
		}
		// Proven native clears use the canonical stencil attachment, not an R8 alias.
		const auto  binding     = ResolveTexture(resource, resources.images[0], 0, UINT32_MAX, false);
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1])
			return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue                  clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	const bool                   diag = Common::MetaClearDiag::Enabled();
	TextureCache::ImageClearNote note {};
	const bool                   image_clear = cache.ClearImageFromBuffer(
	    command, descriptor.Base48(), size, packed_clear, diag ? &note : nullptr);
	if (image_clear && diag) [[unlikely]] {
		// KYTY_DIAG_META_CLEAR: the fill went to an image; the buffer at the address is not written.
		namespace MCD      = Common::MetaClearDiag;
		const auto hash    = input.stage.module->info.shader_hash;
		auto&      buffers = m_context.GetBufferCache();
		const auto aspect  = static_cast<vk::ImageAspectFlags>(note.aspect);
		MCD::Note(MCD::Site::ImageClear,
		          MCD::Mix(MCD::Mix(MCD::Mix(hash, descriptor.Base48()), size), note.format) | 1u,
		          m_context.GetCommandScheduler().CurrentTick(),
		          fmt::format("image-clear cs={:016x} base={:#x} size={:#x} value={:#010x} "
		                      "image={:#x} image_size={:#x} extent={}x{}x{} levels={} layers={} "
		                      "fmt={} aspect={} buf_registered={} gpu_dirty={}",
		                      hash, descriptor.Base48(), size, packed_clear, note.address,
		                      note.size, note.width, note.height, note.depth, note.levels,
		                      note.layers, vk::to_string(static_cast<vk::Format>(note.format)),
		                      vk::to_string(aspect),
		                      buffers.IsRegionRegistered(descriptor.Base48(), size) ? 1 : 0,
		                      buffers.HasGpuDirtyBytes(descriptor.Base48(), size) ? 1 : 0));
	}
	if (!image_clear) {
		// CPU fills invalidate overlapping cached images. Preserve the native dispatch for
		// partial or ambiguous image backings, including pooled metadata aliases.
		if ((descriptor.Base48() & 3u) != 0 || !m_context.IsMapped(descriptor.Base48(), size) ||
		    cache.IsRegionRegistered(descriptor.Base48(), size)) {
			return false;
		}
		// Metadata need not have an image backing yet. Keep proven fills in guest memory
		// when CPU-owned, so color-clear discovery can read them without a GPU download.
		// KYTY_META_CLEAR_GUARD=3 and 4: a fill that is not a clear of the metadata registered
		// at its base (another size; with 4, not whole array slices either) leaves that
		// metadata's clear state alone.
		const uint32_t meta_guard = Common::MetaClearDiag::GuardMode();
		const bool     keep_meta  =
		    (meta_guard == 3 || meta_guard == 4) &&
		    MetaSizeMismatch(cache.DescribeMeta(descriptor.Base48()), size, meta_guard);
		m_context.GetBufferCache().FillBuffer(descriptor.Base48(), size, packed_clear, false, 0,
		                                      "compute-fill", !keep_meta);
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute %s shader=0x%016" PRIx64 " addr=0x%016" PRIx64
		     " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     image_clear ? "image clear" : "buffer fill", input.stage.module->info.shader_hash,
		     descriptor.Base48(), size, packed_clear);
	}
	return true;
}

// Global loads read pages without a buffer as zero. Cache the 32 KiB after each base the shader
// takes from user data or scalar loads before the dispatch reads it.
static void CacheDmaBases(RenderContext& context, const ShaderStageRuntime& stage) {
	const auto back = [&context](uint32_t low, uint32_t high) {
		const auto base = low | uint64_t {high} << 32u;
		for (uint64_t index = 0; index <= 2; ++index) {
			const auto page = base + index * BufferCache::CACHING_PAGESIZE;
			if (context.IsMapped(page, 1)) (void)context.GetBufferCache().FindBuffer(page, 1);
		}
	};
	const auto& info = stage.module->info.info;
	const auto& flat = stage.resources->flattened_srt;
	const auto& user = stage.resources->user_data;
	for (const auto [low, high]: info.address_bases) back(flat[low], flat[high]);
	for (const auto [low, high]: info.user_address_bases) back(user[low], user[high]);
}

// Recognized traversals trace the mirror of the TLAS whose header address the shader loads from
// scalar data.
static void PrepareRayQuery(RenderContext& context, const ShaderStageRuntime& stage,
                            PreparedBindings& bindings) {
	const auto& program = stage.module->info;
	const auto  dword   = program.bindings.ray_query_dword;
	if (dword == ShaderRecompiler::IR::PushData::NoStart) return;
	const auto& flat       = stage.resources->flattened_srt;
	const auto [low, high] = program.info.ray_query_tlas;
	const auto address = context.GetRayTracing()->Prepare(flat[low] | uint64_t {flat[high]} << 32u);
	bindings.shader_data[dword]     = static_cast<uint32_t>(address);
	bindings.shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.module->info.bindings.descriptor_counts[static_cast<size_t>(
	        ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	if (indirect_args != 0) {
		const Common::FrameTrace::SourceScope source(Common::FrameTrace::SourceIndirectArgs);
		cache.ReadMemory(indirect_args, sizeof(vk::DispatchIndirectCommand));
		std::memcpy(input.workgroup_counts, reinterpret_cast<const void*>(indirect_args),
		            sizeof(input.workgroup_counts));
	}
	// LDS has no contents to preserve between dispatches. The existing shader hazard
	// barriers also order other users of this GPU-only utility buffer.
	auto&      storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit   = std::min<uint64_t>(
        storage.Size(),
        context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

static bool HasStorageWrites(const ShaderComputeInputInfo& input_info,
                             const PreparedBindings&       bindings) {
	const auto& images = input_info.stage.module->info.info.images;
	return bindings.shared_memory.buffer != nullptr || HasShaderBufferWrites(input_info.stage) ||
	       std::ranges::any_of(images, [](const auto& image) {
		       return image.written &&
		              image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage;
	       });
}

void RenderExecutor::BindComputePipeline(CommandBuffer& buffer, vk::Pipeline pipeline) {
	// The tracker belongs to the scheduler's current command buffer: bind into that one.
	auto& bound = m_context.GetCommandScheduler().GetDynamicState().bound_compute_pipeline;
	if (bound != pipeline || !Common::AbSwitch::Enabled(Common::AbSwitch::COMPUTE_BIND_DEDUPE)) {
		buffer.Handle().bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
		bound = pipeline;
	}
}

// KYTY_DISPATCH_TIMING=1 (measurement only, 2026-11-21): splits the GPU thread's time per dispatch
// into program lookup, binding preparation and commit/record (perf.csv disp_*_ms). Off by default:
// it reads the clock four times per dispatch (~0.1 us). DispatchNs also counts dispatches that end
// early (consumed as fills, skipped programs); the phases count only recorded ones.
static const bool g_dispatch_timing = [] {
	const char* value = std::getenv("KYTY_DISPATCH_TIMING");
	return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}();

class DispatchPhaseTimer final {
public:
	using Counter = Common::DebugCounters::Counter;
	DispatchPhaseTimer() noexcept {
		if (g_dispatch_timing && Common::DebugCounters::Enabled()) {
			m_start = m_last = Now();
		}
	}
	~DispatchPhaseTimer() {
		if (m_start != 0) {
			Common::DebugCounters::Add(Counter::DispatchNs, Now() - m_start);
		}
	}
	void Phase(Counter counter) noexcept {
		if (m_start == 0) return;
		const auto now = Now();
		Common::DebugCounters::Add(counter, now - m_last);
		m_last = now;
	}
	DispatchPhaseTimer(const DispatchPhaseTimer&)            = delete;
	DispatchPhaseTimer& operator=(const DispatchPhaseTimer&) = delete;

private:
	static uint64_t Now() noexcept {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                 std::chrono::steady_clock::now().time_since_epoch())
		                                 .count());
	}
	uint64_t m_start = 0;
	uint64_t m_last  = 0;
};

// KYTY_CPU_GATHER=0|1|verify|ab (2026-12-24, default off; ab follows AbSwitch bit 55 while bit 57
// is set, see CpuGather::GATHER_AB_BIT; no other switch rides that bit). A dispatch of a program
// that only copies (CpuGather::FORMS), whose loaded bytes the CPU knows, is carried out here at its
// place in command order: the bytes it stores are in guest memory when the command processor goes
// on, and its destination does not become GPU-written memory. UFC 6 reads the destination of
// 64486d8e880dd547 (GPU timer values) at 0x903de3cfa after its own sync check and waited for the
// queued GPU work of the frame each time (~5 ms), as did the guest stores to other objects of the
// same page (pkg-exactread/READY-3A.txt). verify: nothing is carried out here. The dispatch runs on
// the GPU, and the predicted bytes are compared with the GPU's after a synchronous readback (the
// first 512 dispatches that could be carried out and every eighth after them).
// KYTY_CPU_GATHER_FORMS=<mask> selects the forms carried out (bit i: FORMS[i]; default 1).
enum class GatherMode : uint8_t { Off, On, Verify, Ab };

// An `ab` form is on: its carrier bit is set, and so is the bit that keeps the carrier's own
// reader switched off (cpuGather.h).
static_assert(CpuGather::GATHER_AB_BIT == Common::AbSwitch::SMALL_DOWNLOAD_WINDOW &&
              CpuGather::GATHER_AB_INERT_BIT == Common::AbSwitch::DOWNLOAD_WINDOW_4K &&
              CpuGather::FILL_DWORD_AB_BIT == Common::AbSwitch::TEXTURE_PLAN_MEMO &&
              CpuGather::FILL_DWORD_AB_INERT_BIT == Common::AbSwitch::TEXTURE_MEMO_WIDE);
static bool AbCarrierSet(uint32_t carrier, uint32_t inert_while) noexcept {
	const uint64_t both = Common::AbSwitch::Bit(carrier) | Common::AbSwitch::Bit(inert_while);
	return (Common::AbSwitch::Mask() & both) == both;
}

static const GatherMode g_gather_mode = [] {
	const char* text = std::getenv("KYTY_CPU_GATHER");
	if (text == nullptr || *text == '\0' || std::strcmp(text, "0") == 0) return GatherMode::Off;
	if (std::strcmp(text, "1") == 0) return GatherMode::On;
	if (std::strcmp(text, "verify") == 0) return GatherMode::Verify;
	if (std::strcmp(text, "ab") == 0) return GatherMode::Ab;
	std::printf("KYTY_CPU_GATHER=%s is not one of 0, 1, verify, ab: off\n", text);
	return GatherMode::Off;
}();

static const uint32_t g_gather_forms = [] {
	const char* text = std::getenv("KYTY_CPU_GATHER_FORMS");
	return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 0)) : 1u;
}();

struct GatherPlan {
	uint32_t   form = UINT32_MAX;
	uint32_t   threads     = 0;
	uint64_t   module      = 0;
	GuestRange source {};
	GuestRange destination {};
	uint64_t   bytes = 0; // Stored bytes, in data.
	std::array<uint8_t, CpuGather::MAX_BYTES> data;
};

enum class GatherResult : uint8_t { Dispatch, Consumed, Verify };

// What the dispatch stores, when it has the known shape and the CPU knows what it loads
// (GatherNote::Seen), else why the GPU has to run it.
static BufferCache::GatherNote ResolveGather(RenderContext&                context,
                                             const ShaderComputeInputInfo& input,
                                             GatherPlan&                   plan) {
	using Note = BufferCache::GatherNote;
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	const auto& module    = *input.stage.module;
	const auto& program   = module.info;
	const auto& resources = *input.stage.resources;
	const auto& form      = CpuGather::FORMS[plan.form];
	plan.module           = module.id;
	plan.threads          = input.dispatch_threads_num[0];
	if (module.id != form.module) {
		return Note::Module;
	}
	const auto& buffers     = program.info.buffers;
	uint32_t    source      = UINT32_MAX;
	uint32_t    destination = UINT32_MAX;
	for (uint32_t index = 0; index < buffers.size(); ++index) {
		if (buffers[index].descriptor_index == 0) source = index;
		if (buffers[index].descriptor_index == 1) destination = index;
	}
	// The module loads descriptor 0 and stores to descriptor 1 for the threads below the
	// dispatched thread count in x; the other counts are 1.
	if (buffers.size() != 2 || source == UINT32_MAX || destination == UINT32_MAX ||
	    !buffers[source].read || buffers[source].written || buffers[destination].read ||
	    !buffers[destination].written || !program.info.images.empty() || program.info.uses_gds ||
	    program.info.uses_dma ||
	    program.bindings.descriptor_counts[static_cast<size_t>(Kind::SharedMemory)] != 0 ||
	    !resources.specialization_reads.empty() || !input.dispatch_thread_dimensions ||
	    input.threads_num[0] != form.group_threads || input.threads_num[1] != 1 ||
	    input.threads_num[2] != 1 || input.dispatch_threads_num[1] != 1 ||
	    input.dispatch_threads_num[2] != 1) {
		return Note::Shape;
	}
	const auto from = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[source]);
	const auto to   = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[destination]);
	// A binding without a record count has no size of its own (FindBuffers clamps it).
	if (from.NumRecords() == UINT32_MAX || to.NumRecords() == UINT32_MAX) {
		return Note::Bounds;
	}
	plan.source      = {from.Base48(), BufferBindingSize(buffers[source], from)};
	plan.destination = {to.Base48(), BufferBindingSize(buffers[destination], to)};
	plan.bytes       = CpuGather::DestinationBytes(form, plan.threads);
	return context.GetBufferCache().PlanGather(form, plan.threads, plan.source, plan.destination,
	                                           plan.data.data());
}

static GatherResult TryGather(RenderContext& context, const ShaderComputeInputInfo& input,
                              uint32_t mode, GatherPlan& plan) {
	using Note    = BufferCache::GatherNote;
	using Counter = Common::DebugCounters::Counter;
	auto& cache   = context.GetBufferCache();
	cache.NoteGather(Note::Seen);
	Common::DebugCounters::Add(Counter::CpuGatherSeen);
	const bool verify = g_gather_mode == GatherMode::Verify;
	const bool on     = g_gather_mode == GatherMode::On ||
	                (g_gather_mode == GatherMode::Ab &&
	                 AbCarrierSet(CpuGather::GATHER_AB_BIT, CpuGather::GATHER_AB_INERT_BIT));
	if (!verify && (!on || ((g_gather_forms >> plan.form) & 1u) == 0)) {
		return GatherResult::Dispatch;
	}
	auto note = ResolveGather(context, input, plan);
	if (note == Note::Seen) {
		if (verify) {
			return GatherResult::Verify;
		}
		note = cache.StoreGather(plan.destination.address, plan.data.data(), plan.bytes);
		if (note != Note::Store) {
			cache.NoteGather(note);
			Common::DebugCounters::Add(Counter::CpuGatherConsumed);
			return GatherResult::Consumed;
		}
	}
	cache.NoteGather(note);
	Common::DebugCounters::Add(Counter::CpuGatherRefused);
	// The first dispatch left to the GPU for each reason, with what decided it.
	static uint32_t printed = 0;
	if (const auto bit = 1u << static_cast<uint32_t>(note); (printed & bit) == 0) {
		printed |= bit;
		std::printf("cpu-gather: left to the GPU (%s): shader %016" PRIx64 " module %016" PRIx64
		            " mode 0x%x threads %ux%ux%u of %ux%ux%u source 0x%" PRIx64 "+0x%" PRIx64
		            " destination 0x%" PRIx64 "+0x%" PRIx64 "\n",
		            BufferCache::GatherNoteName(note), input.stage.module->info.shader_hash,
		            plan.module, mode, input.dispatch_threads_num[0], input.dispatch_threads_num[1],
		            input.dispatch_threads_num[2], input.threads_num[0], input.threads_num[1],
		            input.threads_num[2], plan.source.address, plan.source.size,
		            plan.destination.address, plan.destination.size);
		std::fflush(stdout);
	}
	return GatherResult::Dispatch;
}

// KYTY_CPU_GATHER=verify, after the dispatch is recorded: its bytes from the GPU against the plan.
static void VerifyGather(RenderContext& context, const GatherPlan& plan) {
	using Note    = BufferCache::GatherNote;
	using Counter = Common::DebugCounters::Counter;
	static uint64_t count = 0;
	if (const auto index = count++; index >= 512 && index % 8 != 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	// The dispatch's barrier belongs before the download.
	context.GetCommandScheduler().FlushDeferredShaderAccessBarrier(
	    !Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
	cache.ReadMemory(plan.destination.address, plan.bytes);
	std::array<uint8_t, CpuGather::MAX_BYTES> gpu;
	const bool read =
	    LibKernel::Memory::TryReadBacking(plan.destination.address, gpu.data(), plan.bytes);
	const bool equal = read && std::memcmp(gpu.data(), plan.data.data(), plan.bytes) == 0;
	cache.NoteGather(equal ? Note::Verified : Note::Mismatch);
	Common::DebugCounters::Add(equal ? Counter::CpuGatherVerified : Counter::CpuGatherMismatch);
	static uint32_t printed = 0;
	if (!equal && printed++ < 16) {
		uint64_t at = 0;
		while (read && at < plan.bytes && gpu[at] == plan.data[at]) {
			++at;
		}
		at &= ~uint64_t {7};
		uint64_t predicted = 0;
		uint64_t stored    = 0;
		const auto bytes   = std::min<uint64_t>(sizeof(predicted), plan.bytes - at);
		std::memcpy(&predicted, plan.data.data() + at, bytes);
		std::memcpy(&stored, gpu.data() + at, read ? bytes : 0);
		std::printf("cpu-gather: verify difference: shader %016" PRIx64 " module %016" PRIx64
		            " threads %u source 0x%" PRIx64 " destination 0x%" PRIx64 "+0x%" PRIx64
		            " readable %d at +0x%" PRIx64 " predicted %016" PRIx64 " gpu %016" PRIx64 "\n",
		            CpuGather::FORMS[plan.form].hash, plan.module, plan.threads,
		            plan.source.address, plan.destination.address, plan.bytes, read ? 1 : 0, at,
		            predicted, stored);
		std::fflush(stdout);
	}
}

// KYTY_CPU_FILL_DWORD=0|1|verify|ab (2026-12-24, default off; ab follows AbSwitch bit 53 while bit
// 62 is set, see CpuGather::FILL_DWORD_AB_BIT; KYTY_FRAME_TRACE_TSC must not be ab in the same
// run). A proven uniform fill (UniformFillKind::Buffer, one word) whose
// destination is one DWORD stores that DWORD and nothing else: FindBuffers narrows a zero-stride
// destination to it (descriptors.cpp:1072-1084), and a destination of one record is it.
// ResolveComputeBufferFill leaves both to the GPU (the stride is not the element size; one
// thread is not a whole workgroup), so the 4 bytes became GPU-written memory. In UFC 6 they lie
// in command buffer pages: every later read of the command stream on such a page faulted, and
// CpOpAcquireMem's `and eax,[rbx+0x18]`, which the exact read does not decode, waited for the
// queued GPU work each time (pkg-exactread/READY-3A.txt). Here the command processor stores the
// DWORD itself at the dispatch's place in command order, as TryConsumeComputeFill does for the
// fills it consumes, and the page keeps no GPU-written byte because of it.
// verify: nothing is stored here. The dispatch runs on the GPU and its DWORD is compared with
// the predicted one after a synchronous readback (the first 512 dispatches that could be
// carried out and every eighth after them).
enum class FillDwordNote : uint8_t {
	Seen,     // A proven one-word buffer fill that TryConsumeComputeFill left to the GPU.
	Memory,   // Carried out through the mapping (no GPU-written byte on the page).
	InOrder,  // Carried out in guest memory and the cached copy (BufferCache::WriteLabelInOrder).
	Form,     // Left to the GPU: the destination is not one DWORD of a known form,
	Dispatch, // ... the dispatch is not one whose first invocation stores element 0,
	Sources,  // ... another bound buffer overlaps the DWORD,
	Unmapped, // ... the DWORD is not mapped guest memory,
	Image,    // ... an image is registered over it,
	Store,    // ... or the in-order store was refused (no owning buffer, an image publish pending).
	Verified, // verify: the GPU stored the predicted DWORD,
	Mismatch, // ... or another one.
	Count
};

static_assert(static_cast<uint32_t>(FillDwordNote::Count) == FILL_DWORD_NOTES);

static std::array<std::atomic<uint64_t>, FILL_DWORD_NOTES> g_fill_dword_notes {};

uint64_t FillDwordNoteCount(uint32_t note) noexcept {
	return note < FILL_DWORD_NOTES ? g_fill_dword_notes[note].load(std::memory_order_relaxed) : 0;
}

const char* FillDwordNoteName(uint32_t note) noexcept {
	static constexpr std::array<const char*, FILL_DWORD_NOTES> names {
	    "seen",     "memory", "in-order", "form",     "dispatch", "sources",
	    "unmapped", "image",  "store",    "verified", "mismatch"};
	return note < FILL_DWORD_NOTES ? names[note] : "unknown";
}

static void NoteFillDword(FillDwordNote note) noexcept {
	g_fill_dword_notes[static_cast<size_t>(note)].fetch_add(1, std::memory_order_relaxed);
}

static const GatherMode g_fill_dword_mode = [] {
	const char* text = std::getenv("KYTY_CPU_FILL_DWORD");
	if (text == nullptr || *text == '\0' || std::strcmp(text, "0") == 0) return GatherMode::Off;
	if (std::strcmp(text, "1") == 0) return GatherMode::On;
	if (std::strcmp(text, "verify") == 0) return GatherMode::Verify;
	if (std::strcmp(text, "ab") == 0) return GatherMode::Ab;
	std::printf("KYTY_CPU_FILL_DWORD=%s is not one of 0, 1, verify, ab: off\n", text);
	return GatherMode::Off;
}();

// The outcomes at exit, when a dispatch was seen.
static const struct FillDwordSummary {
	~FillDwordSummary() {
		if (FillDwordNoteCount(0) == 0) return;
		std::printf("cpu-fill-dword:");
		for (uint32_t note = 0; note < FILL_DWORD_NOTES; ++note) {
			std::printf(" %s=%" PRIu64, FillDwordNoteName(note), FillDwordNoteCount(note));
		}
		std::printf("\n");
		std::fflush(stdout);
	}
} g_fill_dword_summary {};

struct FillDwordPlan {
	uint64_t address = 0;
	uint64_t module  = 0;
	uint32_t value   = 0;
	uint32_t form    = UINT32_MAX; // 0: zero stride; 1: one record.
};

// Whether the dispatch stores exactly plan.value to the DWORD at plan.address
// (FillDwordNote::Seen), else why the GPU has to run it. `group_*` and `mode` are the packet's,
// as TryConsumeComputeFill takes them.
static FillDwordNote ResolveFillDword(RenderContext& context, const ShaderComputeInputInfo& input,
                                      uint32_t group_x, uint32_t group_y, uint32_t group_z,
                                      uint32_t mode, FillDwordPlan& plan) {
	using Note = FillDwordNote;
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	plan.module           = input.stage.module->id;
	plan.value            = fill.value;
	if (fill.words != 1 || fill.resource >= program.info.buffers.size() ||
	    fill.resource >= resources.buffers.size()) {
		return Note::Form;
	}
	const auto& metadata = program.info.buffers[fill.resource];
	const auto  descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	plan.address = descriptor.Base48();
	// The destination as FindBuffers tests it before it narrows the binding to the first DWORD.
	if (metadata.descriptor_index == UINT32_MAX || !metadata.written || metadata.read ||
	    !metadata.formatted || metadata.scalar || metadata.max_byte_extent != 4 ||
	    metadata.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.Format() != Prospero::BufferFormat::k32UInt ||
	    descriptor.NumRecords() == UINT32_MAX || plan.address == 0 || (plan.address & 3u) != 0) {
		return Note::Form;
	}
	const auto size = BufferBindingSize(metadata, descriptor);
	if (descriptor.Stride() == 0 && size >= 4) {
		// Every invocation addresses element 0: the stores all write the first DWORD.
		plan.form = 0;
	} else if (descriptor.Stride() == 4 && descriptor.OutOfBounds() != 3 &&
	           descriptor.NumRecords() == 1 && size == 4) {
		// The binding is the DWORD: a store to another element is outside it and is discarded.
		plan.form = 1;
	} else {
		return Note::Form;
	}
	// The dispatch shapes ResolveComputeBufferFill accepts: x is the linear element index, and
	// the first invocation exists and passes every dispatch-bound predicate of the proof.
	const bool dimensions = input.dispatch_thread_dimensions;
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (dimensions ? 0x61u : 0x41u) ||
	    (dimensions && (input.dispatch_threads_num[0] != group_x ||
	                    input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return Note::Dispatch;
	}
	// One record: one thread fills it (ResolveComputeBufferFill's coverage rule), and that
	// dispatch is left to the GPU only because one thread is not a whole workgroup.
	if (plan.form == 1 && (!dimensions || group_x != 1 || fill.bounded_elements > 1)) {
		return Note::Dispatch;
	}
	if (!FillSourcesDisjoint(resources.buffers, {plan.address, 4}, fill.resource)) {
		return Note::Sources;
	}
	// As TryConsumeComputeFill: a CPU store into image memory is left to the dispatch.
	if (!context.IsMapped(plan.address, 4)) {
		return Note::Unmapped;
	}
	if (context.GetTextureCache().IsRegionRegistered(plan.address, 4)) {
		return Note::Image;
	}
	return Note::Seen;
}

static GatherResult TryFillDword(RenderContext& context, const ShaderComputeInputInfo& input,
                                 uint32_t group_x, uint32_t group_y, uint32_t group_z,
                                 uint32_t mode, FillDwordPlan& plan) {
	using Note    = FillDwordNote;
	using Counter = Common::DebugCounters::Counter;
	NoteFillDword(Note::Seen);
	Common::DebugCounters::Add(Counter::CpuFillDwordSeen);
	const bool verify = g_fill_dword_mode == GatherMode::Verify;
	const bool on =
	    g_fill_dword_mode == GatherMode::On ||
	    (g_fill_dword_mode == GatherMode::Ab &&
	     AbCarrierSet(CpuGather::FILL_DWORD_AB_BIT, CpuGather::FILL_DWORD_AB_INERT_BIT));
	if (!verify && !on) {
		return GatherResult::Dispatch;
	}
	auto note = ResolveFillDword(context, input, group_x, group_y, group_z, mode, plan);
	if (note == Note::Seen) {
		if (verify) {
			return GatherResult::Verify;
		}
		const auto stored = context.GetBufferCache().StoreGather(
		    plan.address, reinterpret_cast<const uint8_t*>(&plan.value), sizeof(plan.value));
		if (stored != BufferCache::GatherNote::Store) {
			NoteFillDword(stored == BufferCache::GatherNote::Memory ? Note::Memory : Note::InOrder);
			Common::DebugCounters::Add(Counter::CpuFillDwordConsumed);
			return GatherResult::Consumed;
		}
		note = Note::Store;
	}
	NoteFillDword(note);
	Common::DebugCounters::Add(Counter::CpuFillDwordRefused);
	// The first dispatch left to the GPU for each reason and module, with what decided it.
	static std::array<uint64_t, 16> printed_keys {};
	static uint32_t                 printed = 0;
	const uint64_t key = plan.module * 31u + static_cast<uint64_t>(note) + 1u;
	if (printed < printed_keys.size() &&
	    std::find(printed_keys.begin(), printed_keys.begin() + printed, key) ==
	        printed_keys.begin() + printed) {
		printed_keys[printed++] = key;
		const auto& fill = input.stage.resources->uniform_fill;
		ShaderBufferResource descriptor {};
		uint64_t             size = 0;
		if (fill.resource < input.stage.resources->buffers.size() &&
		    fill.resource < input.stage.module->info.info.buffers.size()) {
			descriptor = DecodeNativeDescriptor<ShaderBufferResource>(
			    input.stage.resources->buffers[fill.resource]);
			size = BufferBindingSize(input.stage.module->info.info.buffers[fill.resource],
			                         descriptor);
		}
		std::printf("cpu-fill-dword: left to the GPU (%s): shader %016" PRIx64 " module %016" PRIx64
		            " mode 0x%x groups %ux%ux%u threads %ux%ux%u thread-dimensions %d of %ux%ux%u"
		            " words %u group-stride %u bounded %u value 0x%08x address 0x%" PRIx64
		            " stride %u records %u size 0x%" PRIx64 " oob %u format %u\n",
		            FillDwordNoteName(static_cast<uint32_t>(note)),
		            input.stage.module->info.shader_hash, plan.module, mode, group_x, group_y,
		            group_z, input.threads_num[0], input.threads_num[1], input.threads_num[2],
		            input.dispatch_thread_dimensions ? 1 : 0, input.dispatch_threads_num[0],
		            input.dispatch_threads_num[1], input.dispatch_threads_num[2], fill.words,
		            fill.group_stride[0], fill.bounded_elements, fill.value, descriptor.Base48(),
		            static_cast<uint32_t>(descriptor.Stride()),
		            static_cast<uint32_t>(descriptor.NumRecords()), size,
		            static_cast<uint32_t>(descriptor.OutOfBounds()),
		            static_cast<uint32_t>(descriptor.Format()));
		std::fflush(stdout);
	}
	return GatherResult::Dispatch;
}

// KYTY_CPU_FILL_DWORD=verify, after the dispatch is recorded: its DWORD from the GPU against the
// plan.
static void VerifyFillDword(RenderContext& context, const FillDwordPlan& plan) {
	using Note    = FillDwordNote;
	using Counter = Common::DebugCounters::Counter;
	static uint64_t count = 0;
	if (const auto index = count++; index >= 512 && index % 8 != 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	// The dispatch's barrier belongs before the download.
	context.GetCommandScheduler().FlushDeferredShaderAccessBarrier(
	    !Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
	cache.ReadMemory(plan.address, sizeof(plan.value));
	uint32_t   gpu  = 0;
	const bool read = LibKernel::Memory::TryReadBacking(plan.address, &gpu, sizeof(gpu));
	const bool equal = read && gpu == plan.value;
	NoteFillDword(equal ? Note::Verified : Note::Mismatch);
	Common::DebugCounters::Add(equal ? Counter::CpuFillDwordVerified
	                                 : Counter::CpuFillDwordMismatch);
	static uint32_t printed = 0;
	if (!equal && printed++ < 16) {
		std::printf("cpu-fill-dword: verify difference: module %016" PRIx64 " form %u address 0x%"
		            PRIx64 " readable %d predicted %08x gpu %08x\n",
		            plan.module, plan.form, plan.address, read ? 1 : 0, plan.value, gpu);
		std::fflush(stdout);
	}
}

void RenderExecutor::DispatchDirect(uint64_t submit_id, CommandBuffer& buffer,
                                    uint32_t thread_group_x, uint32_t thread_group_y,
                                    uint32_t thread_group_z, uint32_t mode, bool async_compute) {
	EXIT_IF(buffer.IsInvalid());
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& sh_ctx = buffer.GetShaders();

	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchDirect), submit_id,
	                    thread_group_x, thread_group_y, thread_group_z, mode,
	                    sh_ctx.GetCs().cs_regs.data_addr);

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	DispatchPhaseTimer timer;
	Common::AbSwitch::DelayProbe();
	// A chained dispatch's barrier belongs before anything this one records.
	m_context.GetCommandScheduler().FlushDeferredShaderAccessBarrier(
	    !Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS     = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0]        = thread_group_x;
	input_info.workgroup_counts[1]        = thread_group_y;
	input_info.workgroup_counts[2]        = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			input_info.workgroup_counts[axis] = Common::DispatchDims::Groups(
			    input_info.workgroup_counts[axis], group_sizes[axis]);
		}
	}
	m_context.GetImageHeap().BeginDraw();
	if (!m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info)) return;
	timer.Phase(Common::DebugCounters::Counter::DispatchProgramNs);
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0] = thread_group_x;
		input_info.dispatch_threads_num[1] = thread_group_y;
		input_info.dispatch_threads_num[2] = thread_group_z;
	}

	const auto& program   = input_info.stage.module->info;
	const auto& resources = *input_info.stage.resources;
	if (resources.specialization_reads.empty() &&
	    (TryConsumeComputeMetaClear(input_info, buffer) ||
	     TryConsumeComputeFill(input_info, buffer, thread_group_x, thread_group_y, thread_group_z,
	                           mode))) {
		ResetBindings();
		return;
	}
	GatherPlan gather;
	bool       gather_verify = false;
	if (g_gather_mode != GatherMode::Off) {
		gather.form = CpuGather::Find(program.shader_hash);
		if (gather.form < CpuGather::FORMS.size()) {
			const auto result = TryGather(m_context, input_info, mode, gather);
			if (result == GatherResult::Consumed) {
				ResetBindings();
				return;
			}
			gather_verify = result == GatherResult::Verify;
		}
	}
	FillDwordPlan fill_dword;
	bool          fill_dword_verify = false;
	if (g_fill_dword_mode != GatherMode::Off &&
	    resources.uniform_fill.kind == ShaderRecompiler::IR::UniformFillKind::Buffer &&
	    resources.specialization_reads.empty()) {
		const auto result = TryFillDword(m_context, input_info, thread_group_x, thread_group_y,
		                                 thread_group_z, mode, fill_dword);
		if (result == GatherResult::Consumed) {
			ResetBindings();
			return;
		}
		fill_dword_verify = result == GatherResult::Verify;
	}

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}
	TraceByteStorageFallback("direct", input_info, thread_group_x, thread_group_y,
	                         thread_group_z, mode);

	buffer.EndRendering();
	DispatchPrepMarker prep_marker {
	    m_context.GetCommandScheduler(), program.shader_hash,
	    program.bindings.ray_query_dword != ShaderRecompiler::IR::PushData::NoStart};
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		std::copy(std::begin(input_info.dispatch_threads_num),
		          std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
	}
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	if (TextureCache::refresh_skip_on) [[unlikely]] {
		// KYTY_REFRESH_SKIP, class cover: this dispatch stores every texel of the grid below to
		// the image its program writes, if the module is a proven form (refreshSkip.h; the form
		// is per group of a dispatch in whole groups), nothing leaves the dispatch out (the one
		// test of `dispatch` further down) and the program reads no image through the heap.
		const auto cover = input_info.stage.module->cover;
		if (cover && !use_thread_dimensions && !program.info.uses_image_heap &&
		    !SkipComputeShader(program.shader_hash)) {
			constexpr uint64_t limit = std::numeric_limits<uint32_t>::max();
			bindings.cover_width     = static_cast<uint32_t>(
                std::min<uint64_t>(static_cast<uint64_t>(cover.texels_x) * thread_group_x, limit));
			bindings.cover_height = static_cast<uint32_t>(
			    std::min<uint64_t>(static_cast<uint64_t>(cover.texels_y) * thread_group_y, limit));
			bindings.cover_alpha_one = cover.alpha_one;
		}
	}
	RebindImages(bindings);
	bindings.cover_width  = 0; // The indirect dispatches prepare the same bindings object.
	bindings.cover_height = 0;
	TracePassImages("direct", input_info, bindings, thread_group_x, thread_group_y, thread_group_z);
	if (Common::CoverageTrace::Enabled()) [[unlikely]] {
		TraceDispatchCoverage("direct", m_context, input_info, bindings, thread_group_x,
		                      thread_group_y, thread_group_z, true, "regs");
	}
	DlssgNoteDispatch(m_context, buffer, input_info, bindings);
	BindSharedMemory(m_context, input_info, bindings);
	RebindBuffers(bindings);
	timer.Phase(Common::DebugCounters::Counter::DispatchBindNs);

	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	// After CommitBindings, which can begin the next command buffer.
	const auto vk_buffer = buffer.Handle();
	// Emulated LDS and GDS live in buffers every such dispatch shares, so those stay serialized.
	const bool lds_shared = bindings.shared_memory.buffer != nullptr || program.info.uses_gds;
	const bool chain =
	    Common::AbSwitch::Enabled(Common::AbSwitch::COMPUTE_CHAIN) && !lds_shared && !async_compute;
	const bool guest_ordered = Common::AbSwitch::Enabled(Common::AbSwitch::GUEST_BARRIERS) &&
	                           !Common::AbSwitch::Enabled(Common::AbSwitch::COMPUTE_CHAIN) &&
	                           !lds_shared;
	if (HasStorageWrites(input_info, bindings) && !guest_ordered && !chain) {
		// A host fence used to serialize every dispatch. Preserve its read-before-write ordering
		// while allowing the queue to execute asynchronously.
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64 " hash=0x%016" PRIx64
		     " tick=%" PRIu64 " completed_tick=%" PRIu64 " groups=%ux%ux%u mode=0x%08" PRIx32
		     " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(), thread_group_x,
		     thread_group_y, thread_group_z, mode, input_info.threads_num[0],
		     input_info.threads_num[1], input_info.threads_num[2], program.info.buffers.size(),
		     program.info.images.size(), sampled_images,
		     program.info.images.size() - sampled_images, program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			const auto  max_mip = image.r128 ? r.LastLevel() : r.MaxMip();
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(max_mip) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}

	BindComputePipeline(buffer, pipeline.pipeline);
	auto&      scheduler = m_context.GetCommandScheduler();
	bool isolate = false;
	const bool diagnostic = ComputeDiagnosticEnabled() &&
	                        TraceComputeDiagnostic(m_context, input_info, bindings, false, isolate);
	// Sample the first two GDS words around a selected direct dispatch. The GPU copies
	// preserve the ordering of DMA writes and shader atomics to this shared buffer.
	const bool probe_gds = diagnostic && program.info.uses_gds && GpuGdsWordProbeEnabled() &&
	                       scheduler.ReserveBufferWordProbes(4);
	IndirectCopyProbe indirect_copy {};
	if (GpuIndirectWordProbeEnabled() && program.shader_hash == 0x87ed4ea1bccbd79a &&
	    (thread_group_x | thread_group_y | thread_group_z) == 1u) [[unlikely]] {
		indirect_copy = IndirectCopyProbe::Find(bindings);
	}
	const bool probe_indirect_copy = indirect_copy.destination.buffer != nullptr &&
	                                 scheduler.ReserveBufferWordProbes(4);
	const auto sample_gds = [&](const char* phase) {
		const auto gds = bindings.gds.buffer;
		for (uint32_t word = 0; word < 2; ++word) {
			scheduler.ProbeBufferWord(gds, word * sizeof(uint32_t),
			    fmt::format("cs-h{:016x} {} gds[{}] groups={}x{}x{}", program.shader_hash,
			                phase, word, thread_group_x, thread_group_y, thread_group_z));
		}
		// Order reads by the transfer commands before subsequent GDS writes.
		GuestFlushBarrier(vk_buffer);
	};
	if (probe_gds) sample_gds("before");
	if (probe_indirect_copy) indirect_copy.Capture(scheduler, vk_buffer, true);
	const auto binding_probe = ComputeBindingProbe::Find(scheduler, bindings, program.shader_hash, submit_id);
	binding_probe.Capture(scheduler, vk_buffer, "before");
	ReportCountTrace(m_context, bindings, program.shader_hash, submit_id);
	if (isolate) GuestFlushBarrier(vk_buffer);
	prep_marker.End();
	const auto gpu_timer = diagnostic ? scheduler.BeginGpuMarker() : scheduler.BeginGpuShaderTimer();
	// A timestamp orders earlier work but does not gate later work. Keep the
	// diagnostic dispatch after its start stamp, and its successor after the end stamp.
	if (isolate && gpu_timer != UINT32_MAX) GuestFlushBarrier(vk_buffer);
	const auto label     = [&] {
        return fmt::format("cs {:#x} h{:016x} g{}x{}x{} t{}x{}x{} w{}{}{}",
		                       cs_regs.cs_regs.data_addr, program.shader_hash, thread_group_x,
		                       thread_group_y, thread_group_z, input_info.threads_num[0],
		                       input_info.threads_num[1], input_info.threads_num[2],
		                       input_info.wave_size, input_info.lds_storage ? " lds-storage" : "",
                           program.info.uses_gds ? " gds" : "");
	};
	scheduler.GpuCheckpoint(label);
	if (CommandScheduler::HangDiagEnabled()) [[unlikely]] {
		std::optional<CommandScheduler::IndirectCopyNote> copy;
		if (CommandScheduler::IndirectCopyNotesEnabled() && program.shader_hash == 0x87ed4ea1bccbd79a &&
		    (thread_group_x | thread_group_y | thread_group_z) == 1u &&
		    bindings.buffers.size() == 2 && bindings.buffer_sources.size() == 2) {
			copy = DescribeIndirectCopy(m_context, bindings, input_info.stage.module->id);
		}
		scheduler.NoteHangWork('C', program.shader_hash, cs_regs.cs_regs.data_addr, thread_group_x,
		                       thread_group_y, thread_group_z, nullptr, 0, false, false, 0,
		                       copy ? &*copy : nullptr);
		if (CommandScheduler::BindingNotesSelected(program.shader_hash)) {
			NoteSelectedBindings(m_context, scheduler, bindings, submit_id, program.shader_hash,
			                     input_info.stage.module->id, thread_group_x, thread_group_y,
			                     thread_group_z, false);
		}
	}
	constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
	const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
	                               std::max(input_info.threads_num[1], 1u) *
	                               std::max(input_info.threads_num[2], 1u);
	// KYTY_ORDERED_SERIAL=1 (2026-11-21, experiment): also run multi-wave ordered-append GDS groups one
	// after another. UFC 6's strand-hair rasterizer (b37644325c6f10c6, 16x16 groups) otherwise spins on
	// GPUs that do not launch groups in order (4K fighter-select screen at ~4.5 FPS).
	// KYTY_ORDERED_SERIAL=ab: on only while AbSwitch bit 40 (no other code) is set, for a same-process A/B.
	static const int ordered_serial_mode = [] {
		const char* v = std::getenv("KYTY_ORDERED_SERIAL");
		if (v == nullptr) return 0; // default OFF again (23:30): one group then takes every hair tile -> TDR risk
		if (std::strcmp(v, "ab") == 0) return 2;
		return std::atoi(v) != 0 ? 1 : 0;
	}();
	const bool ordered_serial = ordered_serial_mode == 1 ||
	                            (ordered_serial_mode == 2 && Common::AbSwitch::Enabled(40));
	const bool split_ordered = (mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 &&
	                           program.info.uses_gds &&
	                           (ordered_serial ||
	                            (group_threads <= input_info.wave_size && !input_info.lds_storage));
	const bool dispatch = split_ordered || !SkipComputeShader(program.shader_hash);
	if (dispatch && program.info.uses_gds && CommandScheduler::GdsStallNotesEnabled()) [[unlikely]] {
		scheduler.NoteGdsOperation({
		    .kind = CommandScheduler::GdsNote::Kind::Dispatch, .submit = submit_id,
		    .shader = program.shader_hash, .module = input_info.stage.module->id,
		    .groups = {thread_group_x, thread_group_y, thread_group_z}});
	}
	if (split_ordered) {
		// A single guest wave per group can run in launch order without a device-wide
		// spinlock. Keep the guest workgroup IDs when splitting the dispatch.
		for (uint32_t z = 0; z < thread_group_z; ++z) {
			for (uint32_t y = 0; y < thread_group_y; ++y) {
				for (uint32_t x = 0; x < thread_group_x; ++x) {
					if ((x | y | z) != 0u) {
						ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
					}
					vk_buffer.dispatchBase(x, y, z, 1, 1, 1);
				}
			}
		}
	} else if (dispatch) {
		vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z);
	}
	if (isolate) GuestFlushBarrier(vk_buffer);
	m_context.GetBufferCache().RetagGpuWrites();
	if (gpu_timer != UINT32_MAX) {
		scheduler.EndGpuMarker(gpu_timer, diagnostic ? (isolate ? "isolated " : "selected ") + label() : label());
		if (isolate) GuestFlushBarrier(vk_buffer);
	}
	if (probe_gds) {
		scheduler.GpuCheckpoint([&] { return "after " + label(); });
		sample_gds("after");
	}
	if (probe_indirect_copy) indirect_copy.Capture(scheduler, vk_buffer, false);
	binding_probe.Capture(scheduler, vk_buffer, "after");
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	// Groups are non-zero here, so an OR of 1 means 1x1x1.
	if ((thread_group_x | thread_group_y | thread_group_z) == 1u) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::DispatchesTiny);
	}
	if (DrawPassStats::Active()) [[unlikely]] {
		DrawPassStats::NoteDispatch(cs_regs.cs_regs.data_addr, program.shader_hash, thread_group_x,
		                            thread_group_y, thread_group_z, false);
	}
	if (ShadowRate::Active()) [[unlikely]] {
		ShadowRate::NoteDispatch(bindings);
	}

	// The removed host fence also ordered read-only dispatches before later writers.
	if (chain) {
		scheduler.DeferShaderAccessBarrier();
	} else if (!guest_ordered) {
		ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	ResetBindings();
	timer.Phase(Common::DebugCounters::Counter::DispatchCommitNs);
	if (TextureCache::refresh_skip_on && m_context.GetTextureCache().RefreshCoverVerifyPending())
	    [[unlikely]] {
		// KYTY_REFRESH_SKIP=verify: the dispatch is recorded; read the image it was to store.
		m_context.GetTextureCache().VerifyRefreshCover();
	}
	if (gather_verify) [[unlikely]] {
		VerifyGather(m_context, gather);
	}
	if (fill_dword_verify) [[unlikely]] {
		VerifyFillDword(m_context, fill_dword);
	}
}

void RenderExecutor::GuestFlush() {
	auto& scheduler = m_context.GetCommandScheduler();
	if (!scheduler.Active()) {
		return;
	}
	if (Common::AbSwitch::Enabled(Common::AbSwitch::COMPUTE_CHAIN)) {
		// The chained dispatches' policy owns the guest sync points: flush the one deferred
		// barrier (full unless BARRIER_LITE) only if a dispatch left one.
		scheduler.FlushDeferredShaderAccessBarrier(
		    !Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
		return;
	}
	if (!Common::AbSwitch::Enabled(Common::AbSwitch::GUEST_BARRIERS)) {
		return;
	}
	scheduler.EndRendering();
	GuestFlushBarrier(scheduler.Current().Handle());
	Common::DebugCounters::Add(Common::DebugCounters::Counter::GuestFlushBarriers);
}

void RenderExecutor::DispatchDimsDeleter::operator()(DispatchDimsGpu* state) const noexcept {
	delete state;
}

bool RenderExecutor::DispatchDimsVerifyPending() const noexcept {
	return m_dispatch_dims != nullptr && m_dispatch_dims->VerifyPending();
}

void RenderExecutor::VerifyDispatchDims(std::span<const uint32_t, 3> cpu_args) {
	Common::LockGuard lock(m_context.GetMutex());
	EXIT_IF(m_dispatch_dims == nullptr);
	m_dispatch_dims->Check(cpu_args);
}

// KYTY_DISPATCH_DIMS_GPU: diagnostics that select a dispatch by its dimensions or print them and
// exist only on the direct path, or print the path. While one is on, thread-dimension dispatches
// keep the CPU path. Not among them: the hang report, the GPU markers and the pass statistics,
// which name such a dispatch "indirect" and show no group counts for it.
static bool DispatchDiagnosticsNeedDimensions() {
	static const bool traces = std::getenv("KYTY_TRACE_PASS_IMAGES") != nullptr ||
	                           std::getenv("KYTY_TRACE_STENCIL_STORAGE") != nullptr;
	return traces || Config::GraphicsDebugDumpEnabled() || Common::CoverageTrace::Enabled() ||
	       ComputeDiagnosticEnabled() || GpuIndirectWordProbeEnabled() ||
	       CommandScheduler::IndirectCopyNotesEnabled();
}

void RenderExecutor::DispatchIndirect(uint64_t submit_id, CommandBuffer& buffer, uint64_t args_addr,
                                      uint32_t mode, bool async_compute) {
	(void)DispatchIndirectAt(submit_id, buffer, args_addr, mode, async_compute, false);
}

Common::DispatchDims::Outcome RenderExecutor::DispatchIndirectThreads(uint64_t       submit_id,
                                                                      CommandBuffer& buffer,
                                                                      uint64_t       args_addr,
                                                                      uint32_t       mode,
                                                                      bool async_compute) {
	const auto outcome = DispatchIndirectAt(submit_id, buffer, args_addr, mode, async_compute, true);
	Common::DispatchDims::Note(outcome);
	return outcome;
}

// DispatchIndirect (the arguments are group counts and vkCmdDispatchIndirect reads them where
// they are), and with `threads` the same dispatch for arguments that are THREAD counts
// (KYTY_DISPATCH_DIMS_GPU): a host step converts them into a scratch indirect command and stores
// them into the shader's data. Without `threads` the result is always Taken.
Common::DispatchDims::Outcome RenderExecutor::DispatchIndirectAt(uint64_t       submit_id,
                                                                 CommandBuffer& buffer,
                                                                 uint64_t args_addr, uint32_t mode,
                                                                 bool async_compute, bool threads) {
	using Outcome = Common::DispatchDims::Outcome;
	EXIT_IF(buffer.IsInvalid() || args_addr == 0 || (args_addr & 3u) != 0 ||
	        ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) != threads);
	m_context.GetCommandScheduler().PopPendingOperations();
	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchIndirect), submit_id,
	                    static_cast<uint32_t>(args_addr), static_cast<uint32_t>(args_addr >> 32u),
	                    0, mode, buffer.GetShaders().GetCs().cs_regs.data_addr);
	Common::LockGuard lock(m_context.GetMutex());
	DispatchPhaseTimer timer;
	Common::AbSwitch::DelayProbe();
	// A chained dispatch's barrier belongs before anything this one records.
	m_context.GetCommandScheduler().FlushDeferredShaderAccessBarrier(
	    !Common::AbSwitch::Enabled(Common::AbSwitch::BARRIER_LITE));
	vk::DispatchIndirectCommand args {};
	// With `threads` the caller found the arguments GPU-written: the CPU holds no dimensions.
	if (!threads && !m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	    LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args)) &&
	    (args.x == 0 || args.y == 0 || args.z == 0)) {
		return Outcome::Taken;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		// The direct path dispatches nothing either, whatever the dimensions.
		return threads ? Outcome::Skipped : Outcome::Taken;
	}
	if (threads && DispatchDiagnosticsNeedDimensions()) {
		return Outcome::Diagnostics;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	if (threads) {
		// The program's key is the direct path's. Nothing below reads workgroup_counts or
		// dispatch_threads_num, which stay zero: the lookup refuses a plan that would.
		input_info.dispatch_thread_dimensions = true;
		input_info.dims_on_gpu                = true;
	} else {
		input_info.indirect_args_address = args_addr;
	}
	m_context.GetImageHeap().BeginDraw();
	{
		KYTY_PROFILER_BLOCK("DispatchIndirect: program");
		if (!m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info)) {
			// Refused: the caller dispatches on the CPU path. Otherwise a program that
			// dispatches nothing, on either path.
			return !threads                      ? Outcome::Taken
			       : input_info.dims_refusal != 0 ? static_cast<Outcome>(input_info.dims_refusal)
			                                      : Outcome::Skipped;
		}
	}
	timer.Phase(Common::DebugCounters::Counter::DispatchProgramNs);
	if (threads) {
		// The other consumers of the dimensions on the CPU, before anything is prepared.
		using Kind            = ShaderRecompiler::IR::DescriptorBindingKind;
		const auto& layout    = input_info.stage.module->info.bindings;
		const auto& resources = *input_info.stage.resources;
		constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
		const bool         extent =
		    layout.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart;
		Outcome refusal = Outcome::Taken;
		if (layout.descriptor_counts[static_cast<size_t>(Kind::SharedMemory)] != 0) {
			refusal = Outcome::SharedMemory; // Sized by the group counts (BindSharedMemory).
		} else if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 &&
		           input_info.stage.module->info.info.uses_gds) {
			refusal = Outcome::OrderedAppend; // The direct path may split it into its groups.
		} else if (extent &&
		           (layout.UsesPushData() ||
		            layout.descriptor_counts[static_cast<size_t>(Kind::ShaderData)] == 0)) {
			refusal = Outcome::PushData; // The empty push window rules this out.
		} else if (g_gather_mode != GatherMode::Off &&
		           CpuGather::Find(input_info.stage.module->info.shader_hash) <
		               CpuGather::FORMS.size()) {
			// KYTY_CPU_GATHER's recogniser of DispatchDirect looks at every dispatch of these
			// programs while the switch is set (whatever its carrier bit says now): the command
			// processor reads the dimensions and takes that path, as without this switch.
			refusal = Outcome::CpuGather;
		} else if (resources.specialization_reads.empty()) {
			// The recognisers of DispatchDirect: a fill needs the invocation count, and a zero
			// dimension keeps the direct path from a metadata clear.
			if (resources.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None) {
				refusal = Outcome::UniformFill;
			} else if (ComputeMetaClearCandidate(input_info, m_context.GetTextureCache())) {
				refusal = Outcome::MetaClear;
			}
		}
		if (refusal != Outcome::Taken) {
			return refusal;
		}
	}
	TraceByteStorageFallback("indirect-unresolved", input_info, args.x, args.y, args.z, mode);
	buffer.EndRendering();
	DispatchPrepMarker prep_marker {
	    m_context.GetCommandScheduler(), input_info.stage.module->info.shader_hash,
	    input_info.stage.module->info.bindings.ray_query_dword !=
	        ShaderRecompiler::IR::PushData::NoStart};
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	const auto& program = input_info.stage.module->info;
	if (program.info.uses_dma) {
		KYTY_PROFILER_BLOCK("DispatchIndirect: BDA upload");
		m_context.PrepareBda();
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	// With `threads` no binding is LDS storage (refused above), and the arguments are no group
	// counts to read.
	BindSharedMemory(m_context, input_info, bindings, threads ? 0 : args_addr);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	TracePassImages("indirect", input_info, bindings, args.x, args.y, args.z);
	if (Common::CoverageTrace::Enabled()) [[unlikely]] {
		// args is non-zero only when the CPU backing held the arguments (not GPU-dirty);
		// BindSharedMemory reads them back for an LDS-emulating shader. Otherwise unknown.
		const bool from_backing = args.x != 0;
		const bool from_lds_read =
		    !from_backing && input_info.workgroup_counts[0] != 0 &&
		    input_info.workgroup_counts[1] != 0 && input_info.workgroup_counts[2] != 0;
		const uint32_t gx = from_backing ? args.x : input_info.workgroup_counts[0];
		const uint32_t gy = from_backing ? args.y : input_info.workgroup_counts[1];
		const uint32_t gz = from_backing ? args.z : input_info.workgroup_counts[2];
		TraceDispatchCoverage("indirect", m_context, input_info, bindings, gx, gy, gz,
		                      from_backing || from_lds_read,
		                      from_backing ? "cpu-backing" : "lds-readback");
	}
	DlssgNoteDispatch(m_context, buffer, input_info, bindings);
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	const auto [args_buffer, args_offset] = [&] {
		KYTY_PROFILER_BLOCK("DispatchIndirect: argument buffer");
		return m_context.GetBufferCache().ObtainBuffer(
		    args_addr, sizeof(vk::DispatchIndirectCommand), false);
	}();
	EXIT_IF((args_offset & 3u) != 0);
	RebindBuffers(bindings);
	// KYTY_DISPATCH_DIMS_GPU: the group counts and the shader's thread extent, from GPU memory.
	// Recorded before CommitBindings: the step binds a pipeline and descriptors of its own.
	const std::array<uint32_t, 3> group_sizes {cs_regs.cs_regs.num_thread_x,
	                                           cs_regs.cs_regs.num_thread_y,
	                                           cs_regs.cs_regs.num_thread_z};
	DispatchDimsGpu::Command      converted {};
	if (threads) {
		if (m_dispatch_dims == nullptr) {
			m_dispatch_dims.reset(
			    new DispatchDimsGpu(m_context.GetGraphics(), m_context.GetCommandScheduler()));
		}
		const auto dword  = program.bindings.dispatch_thread_dword;
		const bool extent = dword != ShaderRecompiler::IR::PushData::NoStart;
		converted         = m_dispatch_dims->Convert(buffer.Handle(), args_buffer->Handle(),
		                                             args_offset, group_sizes,
		                                             extent ? &bindings.shader_data_buffer : nullptr,
		                                             extent ? dword : 0);
	}
	timer.Phase(Common::DebugCounters::Counter::DispatchBindNs);
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const auto vk_buffer  = buffer.Handle();
	const bool lds_shared = bindings.shared_memory.buffer != nullptr || program.info.uses_gds;
	const bool chain =
	    Common::AbSwitch::Enabled(Common::AbSwitch::COMPUTE_CHAIN) && !lds_shared && !async_compute;
	const bool guest_ordered = Common::AbSwitch::Enabled(Common::AbSwitch::GUEST_BARRIERS) &&
	                           !Common::AbSwitch::Enabled(Common::AbSwitch::COMPUTE_CHAIN) &&
	                           !lds_shared;
	if (HasStorageWrites(input_info, bindings) && !guest_ordered && !chain) {
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	// Shader/transfer writers (and the deferred chain flush above) already publish arguments.
	BindComputePipeline(buffer, pipeline.pipeline);
	auto&      scheduler = m_context.GetCommandScheduler();
	bool isolate = false;
	const bool diagnostic = ComputeDiagnosticEnabled() &&
	                        TraceComputeDiagnostic(m_context, input_info, bindings, true, isolate);
	const auto binding_probe = ComputeBindingProbe::Find(scheduler, bindings, program.shader_hash, submit_id);
	binding_probe.Capture(scheduler, vk_buffer, "before");
	ReportCountTrace(m_context, bindings, program.shader_hash, submit_id);
	if (isolate) GuestFlushBarrier(vk_buffer);
	prep_marker.End();
	const auto gpu_timer = diagnostic ? scheduler.BeginGpuMarker() : scheduler.BeginGpuShaderTimer();
	if (isolate && gpu_timer != UINT32_MAX) GuestFlushBarrier(vk_buffer);
	const auto label = [&] {
		return fmt::format("cs {:#x} h{:016x} indirect", cs_regs.cs_regs.data_addr, program.shader_hash);
	};
	scheduler.GpuCheckpoint(label);
	if (CommandScheduler::HangDiagEnabled()) [[unlikely]] {
		// The args buffer stays alive while its tick is unfinished; the report reads it if mapped
		// and prints the guest's current words (2026-12-11: stuck ticks start with indirect dispatches).
		scheduler.NoteHangWork('C', program.shader_hash, cs_regs.cs_regs.data_addr, 0, 0, 0,
		                       args_buffer, args_offset, false, true, args_addr);
		if (CommandScheduler::BindingNotesSelected(program.shader_hash)) {
			NoteSelectedBindings(m_context, scheduler, bindings, submit_id, program.shader_hash,
			                     input_info.stage.module->id, 0, 0, 0, true);
		}
	}
	if (!SkipComputeShader(program.shader_hash)) {
		if (program.info.uses_gds && CommandScheduler::GdsStallNotesEnabled()) [[unlikely]] {
			scheduler.NoteGdsOperation({
			    .kind = CommandScheduler::GdsNote::Kind::DispatchIndirect, .submit = submit_id,
			    .shader = program.shader_hash, .module = input_info.stage.module->id});
		}
		if (threads) {
			vk_buffer.dispatchIndirect(converted.buffer, converted.offset);
		} else {
			vk_buffer.dispatchIndirect(args_buffer->Handle(), args_offset);
		}
	}
	binding_probe.Capture(scheduler, vk_buffer, "after");
	if (isolate) GuestFlushBarrier(vk_buffer);
	m_context.GetBufferCache().RetagGpuWrites();
	if (gpu_timer != UINT32_MAX) {
		scheduler.EndGpuMarker(gpu_timer, diagnostic ? (isolate ? "isolated " : "selected ") + label() : label());
		if (isolate) GuestFlushBarrier(vk_buffer);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	if (DrawPassStats::Active()) [[unlikely]] {
		DrawPassStats::NoteDispatch(cs_regs.cs_regs.data_addr, program.shader_hash, 0, 0, 0, true);
	}
	if (ShadowRate::Active()) [[unlikely]] {
		ShadowRate::NoteDispatch(bindings);
	}
	if (!guest_ordered) {
		ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (threads && Common::DispatchDims::ConfiguredMode() == Common::DispatchDims::Mode::Verify) {
		m_dispatch_dims->RecordVerify(vk_buffer, converted, args_buffer->Handle(), args_offset,
		                              group_sizes, program.shader_hash, args_addr);
	}
	ResetBindings();
	timer.Phase(Common::DebugCounters::Counter::DispatchCommitNs);
	return Outcome::Taken;
}

} // namespace Libs::Graphics
