#pragma once

#include <cstdint>

namespace Libs::Graphics {

// CPU recording order. Names are string literals and handles are retained as numbers.
struct BufferWriteOrigin {
	const char* site = "unknown";
	const char* packet = "none";
	uint64_t submit = 0;
	uint64_t input = 0;
	uint64_t input_native = 0;
	uint64_t input_offset = 0;
	int64_t stream_word = -1;
	uint64_t native = 0;
	uint64_t offset = 0;
	uint64_t sequence = 0;
	uint64_t record_tick = 0;
};

} // namespace Libs::Graphics
