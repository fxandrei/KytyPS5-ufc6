#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_EMIT_REPEAT_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_EMIT_REPEAT_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <cstring>
#include <vector>

// KYTY_FLIP_STATS, counting only (2026-12-24, combat-60 package B0): which recorded push packets
// repeat the previous one. Nothing is dropped; the counts are the gate of "emit only what
// changed". One thread (the command processor) uses a Tracker.
//
// A push-descriptor packet is a repeat when the previous push at the same bind point of the same
// command buffer had the same layout, the same set number and the same writes (binding, first
// element, type, count and every payload field, in the same order), and since then that command
// buffer saw no vkCmdBindDescriptorSets at this bind point and no new vkBeginCommandBuffer. This
// is a lower bound of the removable packets: a push whose writes equal state left by several
// earlier pushes is not counted.
// A push-constant packet is a repeat when the previous one of the same command buffer had the
// same layout, stages, offset, size and bytes.
namespace Libs::Graphics::EmitRepeat {

class Tracker final {
public:
	[[nodiscard]] bool PushDescriptors(VkCommandBuffer buffer, VkPipelineBindPoint point,
	                                   VkPipelineLayout layout, uint32_t set, uint32_t count,
	                                   const VkWriteDescriptorSet* writes) {
		auto& words = m_scratch;
		words.clear();
		for (uint32_t i = 0; i < count; i++) {
			const auto& write = writes[i];
			words.push_back((uint64_t {write.dstBinding} << 32u) | write.dstArrayElement);
			words.push_back((static_cast<uint64_t>(write.descriptorType) << 32u) |
			                write.descriptorCount);
			for (uint32_t element = 0; element < write.descriptorCount; element++) {
				switch (static_cast<uint32_t>(write.descriptorType)) {
					case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
					case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
						words.push_back(Word(write.pTexelBufferView[element]));
						break;
					case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
					case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
					case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
					case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
						words.push_back(Word(write.pBufferInfo[element].buffer));
						words.push_back(write.pBufferInfo[element].offset);
						words.push_back(write.pBufferInfo[element].range);
						break;
					default:
						words.push_back(Word(write.pImageInfo[element].sampler));
						words.push_back(Word(write.pImageInfo[element].imageView));
						words.push_back(
						    static_cast<uint64_t>(write.pImageInfo[element].imageLayout));
						break;
				}
			}
		}
		auto&      slot   = m_push[PointIndex(point)];
		const bool repeat = slot.valid && slot.buffer == buffer && slot.layout == layout &&
		                    slot.set == set && slot.words == words;
		if (!repeat) {
			slot.valid  = true;
			slot.buffer = buffer;
			slot.layout = layout;
			slot.set    = set;
			slot.words.swap(words);
		}
		return repeat;
	}

	[[nodiscard]] bool PushConstants(VkCommandBuffer buffer, VkPipelineLayout layout,
	                                 VkShaderStageFlags stages, uint32_t offset, uint32_t size,
	                                 const void* values) {
		auto&      slot   = m_constants;
		const bool repeat = slot.valid && slot.buffer == buffer && slot.layout == layout &&
		                    slot.stages == stages && slot.offset == offset &&
		                    slot.bytes.size() == size &&
		                    (size == 0 || std::memcmp(slot.bytes.data(), values, size) == 0);
		if (!repeat) {
			slot.valid  = true;
			slot.buffer = buffer;
			slot.layout = layout;
			slot.stages = stages;
			slot.offset = offset;
			const auto* bytes = static_cast<const uint8_t*>(values);
			slot.bytes.assign(bytes, bytes + size);
		}
		return repeat;
	}

	// vkCmdBindDescriptorSets may replace what a push left at that bind point.
	void BindDescriptorSets(VkCommandBuffer buffer, VkPipelineBindPoint point) noexcept {
		if (auto& slot = m_push[PointIndex(point)]; slot.buffer == buffer) {
			slot.valid = false;
		}
	}

	// vkBeginCommandBuffer: a new recording has no state.
	void Begin(VkCommandBuffer buffer) noexcept {
		for (auto& slot: m_push) {
			if (slot.buffer == buffer) {
				slot.valid = false;
			}
		}
		if (m_constants.buffer == buffer) {
			m_constants.valid = false;
		}
	}

	void Forget() noexcept {
		for (auto& slot: m_push) {
			slot.valid = false;
		}
		m_constants.valid = false;
	}

private:
	template <typename Handle>
	[[nodiscard]] static uint64_t Word(Handle handle) noexcept {
		static_assert(sizeof(Handle) == sizeof(uint64_t));
		uint64_t word = 0;
		std::memcpy(&word, &handle, sizeof(word));
		return word;
	}
	[[nodiscard]] static uint32_t PointIndex(VkPipelineBindPoint point) noexcept {
		return point == VK_PIPELINE_BIND_POINT_GRAPHICS  ? 0u
		       : point == VK_PIPELINE_BIND_POINT_COMPUTE ? 1u
		                                                 : 2u;
	}
	struct PushSlot {
		bool                  valid  = false;
		VkCommandBuffer       buffer = VK_NULL_HANDLE;
		VkPipelineLayout      layout = VK_NULL_HANDLE;
		uint32_t              set    = 0;
		std::vector<uint64_t> words;
	};
	struct ConstantSlot {
		bool                 valid  = false;
		VkCommandBuffer      buffer = VK_NULL_HANDLE;
		VkPipelineLayout     layout = VK_NULL_HANDLE;
		VkShaderStageFlags   stages = 0;
		uint32_t             offset = 0;
		std::vector<uint8_t> bytes;
	};
	PushSlot              m_push[3];
	ConstantSlot          m_constants;
	std::vector<uint64_t> m_scratch;
};

} // namespace Libs::Graphics::EmitRepeat

#endif /* KYTY_GRAPHICS_HOST_GPU_RENDERER_EMIT_REPEAT_H_ */
