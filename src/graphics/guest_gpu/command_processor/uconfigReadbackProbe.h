#pragma once

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::UconfigReadbackProbe {

inline const char* OutputPath() noexcept {
	static const char* const path = std::getenv("KYTY_UCONFIG_FAULT_TRACE");
	return path;
}

struct Table {
	uint64_t address;
	uint32_t pairs;
};

inline thread_local const Table* current_table = nullptr;

// Keep the original loads and associate only faults on this table with its packet.
class TableScope {
public:
	TableScope(uint64_t address, uint32_t pairs) noexcept: m_table {address, pairs} {
		if (const auto* path = OutputPath(); path != nullptr && *path != '\0') [[unlikely]] {
			m_active = true;
			m_previous = current_table;
			current_table = &m_table;
		}
	}
	~TableScope() {
		if (m_active) [[unlikely]] {
			current_table = m_previous;
		}
	}
	TableScope(const TableScope&) = delete;
	TableScope& operator=(const TableScope&) = delete;

private:
	Table m_table;
	const Table* m_previous = nullptr;
	bool m_active = false;
};

struct Fault {
	uint64_t address = 0;
	uint64_t image_tick = 0;
	uint64_t window_begin = 0;
	uint64_t window_size = 0;
	uint64_t copy_bytes = 0;
	uint64_t copy_count = 0;
	uint64_t copy_writer = 0;
	uint64_t copy_writer_tick = 0;
	uint64_t wait_tick = 0;
	uint64_t known_before_wait = 0;
	int64_t wait_ns = 0;
	char path = '-';
};

// Scoped to the synchronous fault handler. No pointer is stored in an asynchronous operation.
inline thread_local Fault* current_fault = nullptr;

} // namespace Libs::Graphics::UconfigReadbackProbe
