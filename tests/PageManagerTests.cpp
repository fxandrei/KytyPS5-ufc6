#include "common/flipStats.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/protectTally.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#elif defined(__APPLE__)
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach-o/dyld.h>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using Libs::Graphics::PageManager;
using Libs::Graphics::RegionBits;
using Libs::Graphics::TRACKER_PAGE_SIZE;
using Libs::Graphics::TRACKER_REGION_SIZE;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "PageManagerTests: failed: %s\n", text);
    std::abort();
  }
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
using DWORD = uint32_t;
constexpr uint32_t PAGE_NOACCESS = 1;
constexpr uint32_t PAGE_READONLY = 2;
constexpr uint32_t PAGE_READWRITE = 3;
constexpr uint32_t MEM_RELEASE = 0;

int ToHostProt(uint32_t protection) {
  switch (protection) {
  case PAGE_NOACCESS:
    return PROT_NONE;
  case PAGE_READONLY:
    return PROT_READ;
  default:
    return PROT_READ | PROT_WRITE;
  }
}

uint32_t Protection(const void *address) {
#if defined(__APPLE__)
  mach_vm_address_t region_address =
      reinterpret_cast<mach_vm_address_t>(address);
  mach_vm_size_t region_size = 0;
  vm_region_basic_info_data_64_t info{};
  mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
  mach_port_t object_name = MACH_PORT_NULL;
  Check(mach_vm_region(mach_task_self(), &region_address, &region_size,
                       VM_REGION_BASIC_INFO_64,
                       reinterpret_cast<vm_region_info_t>(&info), &info_count,
                       &object_name) == KERN_SUCCESS,
        "mach_vm_region failed");
  if (object_name != MACH_PORT_NULL) {
    mach_port_deallocate(mach_task_self(), object_name);
  }
  return (info.protection & VM_PROT_WRITE) != 0
             ? PAGE_READWRITE
             : (info.protection & VM_PROT_READ) != 0 ? PAGE_READONLY
                                                     : PAGE_NOACCESS;
#else
  const auto addr = reinterpret_cast<uintptr_t>(address);
  std::FILE *maps = std::fopen("/proc/self/maps", "r");
  Check(maps != nullptr, "open /proc/self/maps failed");
  char line[512];
  uint32_t result = 0;
  while (std::fgets(line, sizeof(line), maps) != nullptr) {
    unsigned long start = 0;
    unsigned long end = 0;
    char perms[8]{};
    if (std::sscanf(line, "%lx-%lx %7s", &start, &end, perms) != 3) {
      continue;
    }
    if (addr >= start && addr < end) {
      result = perms[1] == 'w'   ? PAGE_READWRITE
               : perms[0] == 'r' ? PAGE_READONLY
                                 : PAGE_NOACCESS;
      break;
    }
  }
  std::fclose(maps);
  return result;
#endif
}

std::map<void *, size_t> &AllocationSizes() {
  static std::map<void *, size_t> sizes;
  return sizes;
}

int VirtualFree(void *address, size_t, DWORD) {
  auto &sizes = AllocationSizes();
  auto it = sizes.find(address);
  if (it == sizes.end()) {
    return 0;
  }
#if defined(__APPLE__)
  const int ok = mach_vm_deallocate(mach_task_self(),
                                    reinterpret_cast<mach_vm_address_t>(address),
                                    it->second) == KERN_SUCCESS
                     ? 1
                     : 0;
#else
  const int ok = ::munmap(address, it->second) == 0 ? 1 : 0;
#endif
  sizes.erase(it);
  return ok;
}

int VirtualProtect(void *address, size_t size, uint32_t protection,
                   DWORD *old_protection) {
  if (old_protection != nullptr) {
    *old_protection = Protection(address);
  }
#if defined(__APPLE__)
  return mach_vm_protect(mach_task_self(),
                         reinterpret_cast<mach_vm_address_t>(address), size,
                         false, static_cast<vm_prot_t>(ToHostProt(protection))) ==
                 KERN_SUCCESS
             ? 1
             : 0;
#else
  return ::mprotect(address, size, ToHostProt(protection)) == 0 ? 1 : 0;
#endif
}
#else
uint32_t Protection(const void *address) {
  MEMORY_BASIC_INFORMATION info{};
  Check(VirtualQuery(address, &info, sizeof(info)) != 0, "VirtualQuery failed");
  return info.Protect;
}
#endif

bool IsWritable(const void *address) {
  return Protection(address) == PAGE_READWRITE;
}

uint64_t g_protection_calls = 0;
struct ProtectionCall {
  uint64_t address;
  uint64_t size;
};
std::vector<ProtectionCall> g_protection_ranges;
std::mutex g_protection_log_mutex;

// Package W3: where one guest mapping ends and the next begins. The kernel
// protects each mapping a range crosses with a host call of its own
// (GuestAddressSpace::ProtectMappedUnlocked); the stub does the same.
std::vector<uint64_t> g_mapping_boundaries;

uint32_t CountMappings(uint64_t vaddr, uint64_t size) {
  uint32_t count = 1;
  for (const auto boundary : g_mapping_boundaries) {
    count += boundary > vaddr && boundary < vaddr + size ? 1u : 0u;
  }
  return count;
}

bool ProtectAddressSpace(uint64_t vaddr, uint64_t size,
                         Common::VirtualMemory::Mode mode) {
  uint32_t protection = PAGE_NOACCESS;
  if (mode == Common::VirtualMemory::Mode::Read) {
    protection = PAGE_READONLY;
  } else if (mode == Common::VirtualMemory::Mode::ReadWrite) {
    protection = PAGE_READWRITE;
  }
  DWORD old_protection = 0;
  {
    std::lock_guard lock(g_protection_log_mutex);
    g_protection_calls++;
    g_protection_ranges.push_back({vaddr, size});
  }
  Libs::Graphics::t_protect_tally.host += CountMappings(vaddr, size);
  return VirtualProtect(reinterpret_cast<void *>(vaddr), size, protection,
                        &old_protection) != 0;
}

uint8_t *Allocate(uint64_t size, uint32_t protection = PAGE_READWRITE,
                  uintptr_t test_address = 0x0000000200010000ull) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  auto *memory = static_cast<uint8_t *>(
      VirtualAlloc(reinterpret_cast<void *>(test_address), size,
                   MEM_RESERVE | MEM_COMMIT, protection));
  Check(memory == reinterpret_cast<void *>(test_address),
        "fixed low VirtualAlloc failed");
#elif defined(__APPLE__)
  mach_vm_address_t raw = 0;
  bool allocated = false;
  constexpr uintptr_t stride = 0x0000000100000000ull;
  for (uintptr_t candidate = test_address;
       Libs::Graphics::GuestRange{candidate, size}.Valid(); candidate += stride) {
    raw = candidate;
    if (mach_vm_allocate(mach_task_self(), &raw, size, VM_FLAGS_FIXED) !=
        KERN_SUCCESS) {
      continue;
    }
    if (mach_vm_protect(mach_task_self(), raw, size, false,
                        static_cast<vm_prot_t>(ToHostProt(protection))) ==
        KERN_SUCCESS) {
      allocated = true;
      break;
    }
    mach_vm_deallocate(mach_task_self(), raw, size);
  }
  Check(allocated, "no free fixed guest address found");
  auto *memory = reinterpret_cast<uint8_t *>(raw);
  AllocationSizes()[memory] = static_cast<size_t>(size);
#else
  void *raw = ::mmap(reinterpret_cast<void *>(test_address), size,
                     ToHostProt(protection),
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  Check(raw == reinterpret_cast<void *>(test_address), "fixed low mmap failed");
  auto *memory = static_cast<uint8_t *>(raw);
  AllocationSizes()[raw] = static_cast<size_t>(size);
#endif
  return memory;
}

void TestWatchAndUnwatch(uint64_t base = 0x0000000200010000ull) {
  g_protection_calls = 0;
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size * 2, PAGE_READWRITE, base);
  const auto address = reinterpret_cast<uint64_t>(memory);

  manager.UpdatePageWatchers<true>(address, page_size);
  Check(Protection(memory) == PAGE_READONLY && IsWritable(memory + page_size),
        "write watch installed incorrect protections");
  Check(g_protection_calls != 0,
        "watch protection bypassed the address-space owner callback");
  manager.UpdatePageWatchers<false>(address, page_size);
  Check(IsWritable(memory), "write unwatch did not restore access");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// KYTY_FLIP_STATS: the protection counters against the address-space owner's own call count
// (g_protection_calls) and hand-counted pages, split by direction and by thread class.
void TestFlipStatsProtectCounters() {
  namespace FlipStats = Common::FlipStats;
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size * 8);
  const auto address = reinterpret_cast<uint64_t>(memory);

  Check(!FlipStats::Collecting(), "flip stats collect without the switch");
  FlipStats::TestBegin(); // this thread is the command processor
  g_protection_calls = 0;
  manager.UpdatePageWatchers<true>(address, page_size * 3);
  manager.UpdatePageWatchers<true>(address + page_size * 5, page_size);
  // A second watcher on a watched page changes no protection: no call.
  manager.UpdatePageWatchers<true>(address + page_size, page_size);
  auto row = FlipStats::TestRow({});
  Check(g_protection_calls == 2, "expected two protection calls for two new page runs");
  Check(row.Get("cp_prot_tight") == g_protection_calls,
        "cp_prot_tight differs from the owner callback's count");
  Check(row.Get("cp_prot_tight_pages") == 4, "cp_prot_tight_pages is not 3 + 1");
  Check(row.Get("cp_prot_loose") == 0 && row.Get("guest_prot_tight") == 0,
        "a tightening call was counted in another column");
  Check(row.Get("cp_tight_lt1us") + row.Get("cp_tight_1_2us") +
                row.Get("cp_tight_2_4us") + row.Get("cp_tight_4_8us") +
                row.Get("cp_tight_8_16us") + row.Get("cp_tight_ge16us") == 2,
        "the tightening histogram does not hold both calls");
  Check(row.Get("cp_prot_tight_ns") > 0, "a protection call took no time");

  g_protection_calls = 0;
  manager.UpdatePageWatchers<false>(address + page_size, page_size);
  manager.UpdatePageWatchers<false>(address, page_size * 3);
  manager.UpdatePageWatchers<false>(address + page_size * 5, page_size);
  row = FlipStats::TestRow({});
  Check(g_protection_calls == 2 && row.Get("cp_prot_loose") == 2,
        "cp_prot_loose differs from the owner callback's count");
  Check(row.Get("cp_prot_loose_pages") == 4 && row.Get("cp_prot_tight") == 0,
        "loosening calls were counted incorrectly");

  // A thread that is neither the command processor nor the record thread.
  g_protection_calls = 0;
  std::thread([&] {
    manager.UpdatePageWatchers<true>(address, page_size * 2);
    manager.UpdatePageWatchers<false>(address, page_size * 2);
  }).join();
  row = FlipStats::TestRow({});
  Check(g_protection_calls == 2 && row.Get("guest_prot_tight") == 1 &&
            row.Get("guest_prot_tight_pages") == 2 &&
            row.Get("guest_prot_loose") == 1 && row.Get("cp_prot_tight") == 0 &&
            row.Get("cp_prot_loose") == 0,
        "another thread's protection calls are not in the guest columns");
  std::string why;
  Check(FlipStats::CheckRow(row, &why), "a flip stats row breaks an invariant");
  FlipStats::TestEnd();

  // Off again: the calls still happen, nothing is counted.
  FlipStats::TestBegin();
  FlipStats::TestEnd();
  g_protection_calls = 0;
  manager.UpdatePageWatchers<true>(address, page_size);
  manager.UpdatePageWatchers<false>(address, page_size);
  FlipStats::TestBegin();
  row = FlipStats::TestRow({});
  FlipStats::TestEnd();
  Check(g_protection_calls == 2 && row.Get("guest_prot_tight") == 0 &&
            row.Get("cp_prot_tight") == 0 && row.Get("cp_prot_loose") == 0,
        "protection calls were counted while the statistics were off");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestSharedWatcherCounts() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page_size);
  const auto address = reinterpret_cast<uint64_t>(memory);

  manager.UpdatePageWatchers<true>(address + 8, 32);
  manager.UpdatePageWatchers<true>(address + 128, 64);
  manager.UpdatePageWatchers<false>(address + 8, 32);
  Check(Protection(memory) == PAGE_READONLY,
        "first unwatch released a shared watcher");
  manager.UpdatePageWatchers<false>(address + 128, 64);
  Check(IsWritable(memory), "last unwatch did not restore access");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// Fault-ahead asks which pages would become writable if their one write watcher went.
void TestSoleWriteWatched() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr uint64_t region_size = 4ull * 1024ull * 1024ull;
  auto *memory = Allocate(page_size * 8);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto region_base = address & ~(region_size - 1);
  const auto first = static_cast<size_t>((address - region_base) / page_size);
  Libs::Graphics::RegionBits sole;
  manager.SoleWriteWatched(region_base, first, first + 8, sole);
  Check(sole.None(), "an unknown region reported watched pages");

  manager.UpdatePageWatchers<true>(address, page_size * 6);              // Pages 0-5: one watcher.
  manager.UpdatePageWatchers<true>(address + page_size * 2, page_size);  // Page 2: two.
  manager.UpdatePageWatchers<true, true>(address + page_size * 4, page_size); // Page 4: read too.
  manager.SoleWriteWatched(region_base, first, first + 8, sole);
  Check(sole.Get(first) && sole.Get(first + 1) && !sole.Get(first + 2) && sole.Get(first + 3) &&
            !sole.Get(first + 4) && sole.Get(first + 5) && !sole.Get(first + 6) &&
            !sole.Get(first + 7),
        "sole write watchers were not told from shared, read-watched and unwatched pages");
  Libs::Graphics::RegionBits part;
  manager.SoleWriteWatched(region_base, first + 1, first + 4, part);
  Check(!part.Get(first) && part.Get(first + 1) && !part.Get(first + 2) && part.Get(first + 3) &&
            !part.Get(first + 5),
        "the query left its page range");

  manager.UpdatePageWatchers<false, true>(address + page_size * 4, page_size);
  manager.UpdatePageWatchers<false>(address + page_size * 2, page_size);
  manager.UpdatePageWatchers<false>(address, page_size * 6);
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestCrossRegionRange() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr uint64_t region_size = 4ull * 1024ull * 1024ull;
  auto *memory = Allocate(region_size * 2);
  const auto base = reinterpret_cast<uint64_t>(memory);
  const auto boundary = (base + region_size - 1) & ~(region_size - 1);
  Check(boundary >= base + page_size &&
            boundary + page_size <= base + region_size * 2,
        "test allocation does not contain a region boundary");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchers<true>(boundary - page_size, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == boundary - page_size &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address == boundary &&
            g_protection_ranges[1].size == page_size,
        "cross-region watch was not split only at the region boundary");
  Check(!IsWritable(reinterpret_cast<void *>(boundary - page_size)) &&
            !IsWritable(reinterpret_cast<void *>(boundary)),
        "cross-region watch did not protect both pages");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchers<false>(boundary - page_size, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == boundary - page_size &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address == boundary &&
            g_protection_ranges[1].size == page_size,
        "cross-region unwatch was not split only at the region boundary");
  Check(IsWritable(reinterpret_cast<void *>(boundary - page_size)) &&
            IsWritable(reinterpret_cast<void *>(boundary)),
        "cross-region unwatch did not restore both pages");
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestBatchedWatcherRanges() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr uint64_t region_size = 4ull * 1024ull * 1024ull;
  constexpr uint64_t allocation_size = region_size * 3;
  auto *memory = Allocate(allocation_size);
  const auto address = reinterpret_cast<uint64_t>(memory);

  manager.UpdatePageWatchers<true>(address + page_size, page_size);
  manager.UpdatePageWatchers<true>(address + page_size * 3, page_size);
  manager.UpdatePageWatchers<true>(address, page_size * 5);
  manager.UpdatePageWatchers<false>(address, page_size * 5);
  Check(IsWritable(memory) && Protection(memory + page_size) == PAGE_READONLY &&
            IsWritable(memory + page_size * 2) &&
            Protection(memory + page_size * 3) == PAGE_READONLY &&
            IsWritable(memory + page_size * 4),
        "fragmented unwatch lost overlapping watcher counts");
  manager.UpdatePageWatchers<false>(address + page_size, page_size);
  manager.UpdatePageWatchers<false>(address + page_size * 3, page_size);

  g_protection_calls = 0;
  manager.UpdatePageWatchers<true>(address, allocation_size);
  Check(g_protection_calls == 4 && Protection(memory) == PAGE_READONLY &&
            Protection(memory + region_size) == PAGE_READONLY &&
            Protection(memory + region_size * 2) == PAGE_READONLY &&
            Protection(memory + allocation_size - page_size) == PAGE_READONLY,
        "large watch was not batched and protected by tracking region");
  manager.UpdatePageWatchers<false>(address, allocation_size);
  Check(IsWritable(memory) && IsWritable(memory + region_size) &&
            IsWritable(memory + region_size * 2) &&
            IsWritable(memory + allocation_size - page_size),
        "large cross-region unwatch did not restore the full range");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestRegionMaskWatcherRanges() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr auto region_size = TRACKER_REGION_SIZE;
  auto *memory = Allocate(region_size * 2);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracking region");

  RegionBits full_mask;
  full_mask.Fill();
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, full_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "full region mask did not use one protection span");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, full_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "full region unmask did not use one protection span");

  RegionBits sparse_mask;
  sparse_mask.Set(1);
  sparse_mask.Set(3);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  Check(g_protection_calls == 2 &&
            Protection(reinterpret_cast<void *>(region_base + page_size)) ==
                PAGE_READONLY &&
            IsWritable(reinterpret_cast<void *>(region_base + page_size * 2)) &&
            Protection(reinterpret_cast<void *>(region_base + page_size * 3)) ==
                PAGE_READONLY,
        "sparse region mask installed incorrect write watchers");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base + page_size &&
            g_protection_ranges[0].size == page_size * 3,
        "sparse unmask did not bridge a compatible gap");

  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  g_protection_calls = 0;
  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  Check(g_protection_calls == 0,
        "duplicate sparse watch changed an already protected range");
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);
  Check(g_protection_calls == 0,
        "first sparse unwatch released a duplicate watcher");
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);

  manager.UpdatePageWatchers<true>(region_base + page_size * 2, page_size);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, sparse_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base + page_size &&
            g_protection_ranges[0].size == page_size * 3,
        "sparse mask did not bridge a compatible protected gap");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, sparse_mask);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == region_base + page_size &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address == region_base + page_size * 3 &&
            g_protection_ranges[1].size == page_size,
        "sparse unmask crossed an incompatible protected gap");
  manager.UpdatePageWatchers<false>(region_base + page_size * 2, page_size);

  g_protection_calls = 0;
  manager.UpdatePageWatchersForRegion<true, true>(region_base, sparse_mask);
  Check(g_protection_calls == 2 &&
            Protection(reinterpret_cast<void *>(region_base + page_size)) ==
                PAGE_NOACCESS &&
            Protection(reinterpret_cast<void *>(region_base + page_size * 3)) ==
                PAGE_NOACCESS,
        "sparse read mask did not deny access");
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false, true>(region_base, sparse_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].size == page_size * 3,
        "sparse read unmask did not bridge a compatible gap");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestRegionEndpointBatching() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr auto region_size = TRACKER_REGION_SIZE;
  constexpr auto last_page = region_size / page_size - 1;
  auto *memory = Allocate(region_size * 2);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracking region");

  RegionBits endpoints;
  endpoints.Set(0);
  endpoints.Set(last_page);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, endpoints);
  Check(g_protection_calls == 2 && g_protection_ranges.size() == 2 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == page_size &&
            g_protection_ranges[1].address ==
                region_base + region_size - page_size &&
            g_protection_ranges[1].size == page_size,
        "endpoint watch did not protect only the selected pages");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, endpoints);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "endpoint unwatch did not coalesce the compatible 4 MiB span");

  RegionBits full_mask;
  full_mask.Fill();
  manager.UpdatePageWatchersForRegion<true>(region_base, full_mask);
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, full_mask);
  Check(g_protection_calls == 0,
        "duplicate full-region watch issued a redundant protection call");
  manager.UpdatePageWatchersForRegion<false>(region_base, full_mask);
  Check(g_protection_calls == 0,
        "first full-region unwatch released overlapping watcher counts");
  manager.UpdatePageWatchersForRegion<false>(region_base, full_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base &&
            g_protection_ranges[0].size == region_size,
        "last full-region unwatch did not use one 4 MiB protection call");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// Read the same byte and mask as the SRT walker, without depending on PageState's layout.
void TestAccessLookup() {
  const auto *lookup = PageManager::AccessLookup();
  Check(lookup->regions == nullptr, "access lookup retained a destroyed manager");
  {
    PageManager manager;
    constexpr auto page_size = TRACKER_PAGE_SIZE;
    constexpr auto region_size = TRACKER_REGION_SIZE;
    constexpr auto page_count = region_size / page_size;
    auto *memory = Allocate(region_size * 2);
    const auto allocation_base = reinterpret_cast<uint64_t>(memory);
    const auto region_base =
        (allocation_base + region_size - 1) & ~(region_size - 1);
    Check(region_base + region_size <= allocation_base + region_size * 2,
          "test allocation does not contain a complete tracking region");
    const auto ReadWatchers = [&](uint64_t address) {
      const auto region_index = address >> lookup->region_shift;
      Check(lookup->regions != nullptr && region_index < lookup->region_count,
            "access lookup has no live region table for the address");
      uintptr_t region = 0;
      const auto *regions = static_cast<const uint8_t *>(lookup->regions);
      std::memcpy(&region, regions + region_index * sizeof(region), sizeof(region));
      if (region == 0) {
        return uint8_t{0};
      }
      const auto page_index = (address >> lookup->page_shift) & lookup->page_mask;
      const auto *state = reinterpret_cast<const uint8_t *>(region) +
                          lookup->pages_offset + page_index * lookup->page_stride;
      return static_cast<uint8_t>(*state & lookup->access_mask);
    };
    const auto CheckWatchers = [&](uint8_t expected) {
      for (uint64_t page = 0; page < page_count; ++page) {
        const auto count = page % 2 == 0 ? expected : uint8_t{0};
        Check(ReadWatchers(region_base + page * page_size) == count &&
                  ReadWatchers(region_base + (page + 1) * page_size - 1) == count,
              "access lookup confused adjacent pages or lost read-watcher counts");
      }
    };
    CheckWatchers(0);
    // Every odd page remains write-only watched, so reading a write counter or a neighbor's
    // state cannot pass as a read-watched page. Include the first and last pages of the region.
    manager.UpdatePageWatchers<true>(region_base, region_size);
    CheckWatchers(0);
    RegionBits reads;
    for (uint64_t page = 0; page < page_count; page += 2) {
      reads.Set(page);
    }
    manager.UpdatePageWatchersForRegion<true, true>(region_base, reads);
    CheckWatchers(1);
    manager.UpdatePageWatchersForRegion<true, true>(region_base, reads);
    CheckWatchers(2);
    manager.UpdatePageWatchersForRegion<false, true>(region_base, reads);
    CheckWatchers(1);
    manager.UpdatePageWatchersForRegion<false, true>(region_base, reads);
    CheckWatchers(0);
    manager.UpdatePageWatchers<false>(region_base, region_size);
    CheckWatchers(0);
    Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
  }
  Check(lookup->regions == nullptr, "access lookup did not clear the region table");
}

void TestReadWriteWatcherInteractions() {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  constexpr auto region_size = TRACKER_REGION_SIZE;
  auto *memory = Allocate(region_size * 2);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracking region");

  RegionBits write_mask;
  write_mask.SetRange(10, 15);
  RegionBits read_mask;
  read_mask.Set(11);
  read_mask.Set(13);

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true>(region_base, write_mask);
  Check(g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
            g_protection_ranges[0].address == region_base + page_size * 10 &&
            g_protection_ranges[0].size == page_size * 5,
        "contiguous write watch was not batched");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<true, true>(region_base, read_mask);
  Check(
      g_protection_calls == 2 &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 11)) ==
              PAGE_NOACCESS &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 12)) ==
              PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 13)) ==
              PAGE_NOACCESS,
      "read watchers did not compose with write-only watchers");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false>(region_base, write_mask);
  Check(
      g_protection_calls == 3 &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 10)) &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 11)) ==
              PAGE_NOACCESS &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 12)) &&
          Protection(reinterpret_cast<void *>(region_base + page_size * 13)) ==
              PAGE_NOACCESS &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 14)),
      "write unwatch changed pages still owned by read watchers");

  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.UpdatePageWatchersForRegion<false, true>(region_base, read_mask);
  Check(
      g_protection_calls == 1 && g_protection_ranges.size() == 1 &&
          g_protection_ranges[0].address == region_base + page_size * 11 &&
          g_protection_ranges[0].size == page_size * 3 &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 11)) &&
          IsWritable(reinterpret_cast<void *>(region_base + page_size * 13)),
      "read unwatch did not coalesce through compatible writable state");

  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestConcurrentSharedWatchers() {
  constexpr size_t worker_count = 8;
  PageManager manager;
  auto *memory = Allocate(TRACKER_PAGE_SIZE);
  const auto address = reinterpret_cast<uint64_t>(memory);
  bool watched = false;
  std::barrier phase(worker_count, [&]() noexcept {
    watched = !watched;
    Check(Protection(memory) == (watched ? PAGE_READONLY : PAGE_READWRITE),
          "concurrent watchers lost protection or failed to restore writes");
  });
  std::vector<std::jthread> workers;
  for (size_t i = 0; i < worker_count; i++) {
    workers.emplace_back([&] {
      for (size_t round = 0; round < 100; round++) {
        manager.UpdatePageWatchers<true>(address, TRACKER_PAGE_SIZE);
        phase.arrive_and_wait();
        manager.UpdatePageWatchers<false>(address, TRACKER_PAGE_SIZE);
        phase.arrive_and_wait();
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// --- Package W3 (2026-12-24): PageManager::WatchWritesBatched (KYTY_BDA_PROTECT_BATCH) and
// PageManager::IsWatched (KYTY_CP_WRITE_NOFAULT). ---

using Libs::Graphics::WatchBatchOptions;
using Libs::Graphics::WatchBatchReport;
using Libs::Graphics::WatchSpan;

constexpr uintptr_t BATCH_REGION_A = 0x0000000210000000ull;
constexpr uintptr_t BATCH_REGION_B = 0x0000000220000000ull;
constexpr uint32_t ANY_GAP = UINT32_MAX;

struct BatchPiece {
  size_t first;
  size_t last;
  uint32_t group;
  std::vector<size_t> dirty; // The pages of the mask, inside [first, last).
};

std::vector<size_t> Pages(size_t first, size_t last) {
  std::vector<size_t> pages;
  for (auto page = first; page < last; page++) {
    pages.push_back(page);
  }
  return pages;
}

// The pieces in one batched pass over the region at `base`, with the per-piece
// version replayed and compared (verify).
WatchBatchReport RunBatched(PageManager &manager, uint64_t base,
                            const std::vector<BatchPiece> &pieces,
                            uint32_t max_gap) {
  RegionBits mask;
  std::vector<WatchSpan> spans;
  for (const auto &piece : pieces) {
    for (const auto page : piece.dirty) {
      mask.Set(page);
    }
    spans.push_back({static_cast<uint16_t>(piece.first),
                     static_cast<uint16_t>(piece.last), piece.group});
  }
  WatchBatchReport report;
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.WatchWritesBatched(base, mask, spans,
                             WatchBatchOptions{.max_gap = max_gap,
                                               .verify = true,
                                               .replay = true,
                                               .gap_table = true},
                             &report);
  return report;
}

// What the batched pass would do, counted only (KYTY_FAULT_STATS=1 with the
// switch off): no call, no page changed.
WatchBatchReport RunDry(PageManager &manager, uint64_t base,
                        const std::vector<BatchPiece> &pieces,
                        uint32_t max_gap) {
  RegionBits mask;
  std::vector<WatchSpan> spans;
  for (const auto &piece : pieces) {
    for (const auto page : piece.dirty) {
      mask.Set(page);
    }
    spans.push_back({static_cast<uint16_t>(piece.first),
                     static_cast<uint16_t>(piece.last), piece.group});
  }
  WatchBatchReport report;
  g_protection_calls = 0;
  g_protection_ranges.clear();
  manager.WatchWritesBatched(base, mask, spans,
                             WatchBatchOptions{.max_gap = max_gap,
                                               .replay = true,
                                               .gap_table = true,
                                               .dry_run = true,
                                               .count_host = true},
                             &report);
  Check(g_protection_calls == 0, "the dry run made a protection call");
  return report;
}

// The same pieces one by one through the function the per-range walk calls.
void RunPerPiece(PageManager &manager, uint64_t base,
                 const std::vector<BatchPiece> &pieces) {
  g_protection_calls = 0;
  g_protection_ranges.clear();
  for (const auto &piece : pieces) {
    if (piece.dirty.empty()) {
      continue;
    }
    RegionBits mask;
    for (const auto page : piece.dirty) {
      mask.Set(page);
    }
    manager.UpdatePageWatchersForRegion<true>(base, mask);
  }
}

void Unwatch(PageManager &manager, uint64_t base,
             const std::vector<BatchPiece> &pieces) {
  for (const auto &piece : pieces) {
    for (const auto page : piece.dirty) {
      manager.UpdatePageWatchers<false>(base + page * TRACKER_PAGE_SIZE,
                                        TRACKER_PAGE_SIZE);
    }
  }
}

// Masks of several runs give the expected number of protection calls.
void TestBatchedCallCounts() {
  PageManager manager;
  constexpr auto page = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_A);
  const auto base = reinterpret_cast<uint64_t>(memory);
  const auto prot = [&](size_t index) {
    return Protection(memory + index * page);
  };

  // Two adjacent pieces: one call instead of two, whatever the gap limit.
  {
    const std::vector<BatchPiece> pieces{{0, 4, 1, Pages(0, 4)},
                                         {4, 8, 1, Pages(4, 8)}};
    const auto report = RunBatched(manager, base, pieces, 0);
    Check(report.mismatch[0] == 0 && report.verified,
          "adjacent pieces: verify reported a difference");
    Check(report.calls == 1 && report.pages == 8 && report.edge_pages == 8 &&
              report.piece_calls == 2 && report.piece_pages == 8,
          "adjacent pieces were not protected with one call");
    Check(g_protection_calls == 1 && g_protection_ranges[0].address == base &&
              g_protection_ranges[0].size == 8 * page,
          "adjacent pieces: wrong protection span");
    Check(prot(0) == PAGE_READONLY && prot(7) == PAGE_READONLY &&
              prot(8) == PAGE_READWRITE,
          "adjacent pieces: wrong protections");
    Unwatch(manager, base, pieces);
    Check(prot(0) == PAGE_READWRITE && prot(7) == PAGE_READWRITE,
          "adjacent pieces: unwatch did not restore access");
  }
  // A writable page between two pieces is never covered: two calls.
  {
    const std::vector<BatchPiece> pieces{{0, 2, 1, Pages(0, 2)},
                                         {4, 6, 1, Pages(4, 6)}};
    const auto report = RunBatched(manager, base, pieces, ANY_GAP);
    Check(report.mismatch[0] == 0 && report.calls == 2 && report.pages == 4 &&
              report.piece_calls == 2,
          "a writable gap was bridged");
    Check(prot(1) == PAGE_READONLY && prot(2) == PAGE_READWRITE &&
              prot(3) == PAGE_READWRITE && prot(4) == PAGE_READONLY,
          "writable gap: wrong protections");
    Unwatch(manager, base, pieces);
  }
  // Read-only pages between two pieces are bridged up to the gap limit, and
  // never between pieces of different mapped ranges.
  {
    manager.UpdatePageWatchers<true>(base + 2 * page, 2 * page);
    for (const uint32_t gap : {0u, 1u, 2u, ANY_GAP}) {
      const std::vector<BatchPiece> pieces{{0, 2, 1, Pages(0, 2)},
                                           {4, 6, 1, Pages(4, 6)}};
      const auto report = RunBatched(manager, base, pieces, gap);
      const uint32_t expected = gap >= 2 ? 1 : 2;
      Check(report.mismatch[0] == 0 && report.calls == expected &&
                report.pages == (expected == 1 ? 6u : 4u) &&
                report.piece_calls == 2 && report.piece_pages == 4,
            "read-only gap: wrong number of calls for the gap limit");
      // The table: limits 0, 4, 16, 64, 256, any.
      Check(report.gap_calls[0] == 2 && report.gap_pages[0] == 4 &&
                report.gap_calls[1] == 1 && report.gap_pages[1] == 6 &&
                report.gap_calls[5] == 1,
            "read-only gap: wrong gap table");
      for (size_t index = 0; index < 6; index++) {
        Check(prot(index) == PAGE_READONLY, "read-only gap: wrong protections");
      }
      Unwatch(manager, base, pieces);
      Check(prot(0) == PAGE_READWRITE && prot(2) == PAGE_READONLY &&
                prot(3) == PAGE_READONLY && prot(5) == PAGE_READWRITE,
            "read-only gap: unwatch changed the gap");
    }
    const std::vector<BatchPiece> pieces{{0, 2, 1, Pages(0, 2)},
                                         {4, 6, 2, Pages(4, 6)}};
    const auto report = RunBatched(manager, base, pieces, ANY_GAP);
    Check(report.mismatch[0] == 0 && report.calls == 2 && report.pages == 4,
          "pieces of different mapped ranges shared a call");
    Unwatch(manager, base, pieces);
    manager.UpdatePageWatchers<false>(base + 2 * page, 2 * page);
  }
  // A no-access page between two pieces ends the call and stays no-access.
  {
    manager.UpdatePageWatchers<true, true>(base + 2 * page, page);
    const std::vector<BatchPiece> pieces{{0, 2, 1, Pages(0, 2)},
                                         {3, 5, 1, Pages(3, 5)}};
    const auto report = RunBatched(manager, base, pieces, ANY_GAP);
    Check(report.mismatch[0] == 0 && report.calls == 2 && report.pages == 4,
          "a no-access page was bridged");
    Check(prot(1) == PAGE_READONLY && prot(2) == PAGE_NOACCESS &&
              prot(3) == PAGE_READONLY,
          "no-access gap: wrong protections");
    Unwatch(manager, base, pieces);
    manager.UpdatePageWatchers<false, true>(base + 2 * page, page);
  }
  // Inside one piece a hole of read-only pages is bridged whatever the limit,
  // as the per-piece walk does.
  {
    manager.UpdatePageWatchers<true>(base + 2 * page, 3 * page);
    const std::vector<BatchPiece> pieces{{0, 8, 1, {0, 1, 5, 6}}};
    const auto report = RunBatched(manager, base, pieces, 0);
    Check(report.mismatch[0] == 0 && report.calls == 1 && report.pages == 7 &&
              report.piece_calls == 1 && report.piece_pages == 7,
          "a hole inside one piece split the call");
    Unwatch(manager, base, pieces);
    manager.UpdatePageWatchers<false>(base + 2 * page, 3 * page);
  }
  // A page of the mask another watcher already made read-only joins the call.
  {
    manager.UpdatePageWatchers<true>(base + page, page);
    const std::vector<BatchPiece> pieces{{0, 3, 1, Pages(0, 3)}};
    const auto report = RunBatched(manager, base, pieces, 0);
    Check(report.mismatch[0] == 0 && report.calls == 1 && report.pages == 3 &&
              report.edge_pages == 2,
          "an already read-only page of the mask split the call");
    Unwatch(manager, base, pieces);
    Check(prot(0) == PAGE_READWRITE && prot(1) == PAGE_READONLY,
          "shared watcher released early");
    manager.UpdatePageWatchers<false>(base + page, page);
    Check(prot(1) == PAGE_READWRITE, "shared watcher not released");
  }
  // Pages that stay no-access (GPU-written) need no call.
  {
    manager.UpdatePageWatchers<true, true>(base, 2 * page);
    const std::vector<BatchPiece> pieces{{0, 2, 1, Pages(0, 2)}};
    const auto report = RunBatched(manager, base, pieces, ANY_GAP);
    Check(report.mismatch[0] == 0 && report.calls == 0 &&
              report.piece_calls == 0 && prot(0) == PAGE_NOACCESS,
          "a no-access piece was protected");
    Unwatch(manager, base, pieces);
    manager.UpdatePageWatchers<false, true>(base, 2 * page);
    Check(prot(0) == PAGE_READWRITE, "no-access piece not released");
  }
  // An empty mask does nothing.
  {
    const std::vector<BatchPiece> pieces{{0, 4, 1, {}}};
    const auto report = RunBatched(manager, base, pieces, ANY_GAP);
    Check(report.calls == 0 && g_protection_calls == 0 && !report.verified,
          "an empty mask made a call");
  }
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// For random page states, pieces, masks and gap limits, the batched pass leaves
// the protections of the per-piece version, and its replay of that version
// makes the calls UpdatePageWatchersForRegion makes.
// A protection call that crosses two guest mappings is two host calls: merging
// two pieces that lie in different mappings saves a page-manager call and no
// system call.
void TestBatchedHostCalls() {
  PageManager manager;
  constexpr auto page = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_A);
  const auto base = reinterpret_cast<uint64_t>(memory);
  const std::vector<BatchPiece> pieces{{0, 4, 1, Pages(0, 4)},
                                       {4, 8, 1, Pages(4, 8)}};
  // One mapping under both pieces: two host calls become one.
  {
    const auto dry = RunDry(manager, base, pieces, 0);
    Check(dry.calls == 1 && dry.host == 1 && dry.piece_calls == 2 &&
              dry.piece_host == 2 && dry.merged == 1,
          "one mapping: the dry run did not count 2 host calls becoming 1");
    const auto host = Libs::Graphics::t_protect_tally.host;
    const auto report = RunBatched(manager, base, pieces, 0);
    Check(report.mismatch[0] == 0 && report.calls == 1 && report.host == 1 &&
              Libs::Graphics::t_protect_tally.host - host == 1,
          "one mapping: the merged call was not one host call");
    Unwatch(manager, base, pieces);
  }
  // A mapping boundary between the pieces: the merged call is two host calls.
  {
    g_mapping_boundaries = {base + 4 * page};
    const auto dry = RunDry(manager, base, pieces, 0);
    Check(dry.calls == 1 && dry.host == 2 && dry.piece_calls == 2 &&
              dry.piece_host == 2,
          "two mappings: the dry run did not count 2 host calls staying 2");
    const auto host = Libs::Graphics::t_protect_tally.host;
    const auto report = RunBatched(manager, base, pieces, 0);
    Check(report.mismatch[0] == 0 && report.calls == 1 && report.host == 2 &&
              Libs::Graphics::t_protect_tally.host - host == 2,
          "two mappings: the merged call was not two host calls");
    Unwatch(manager, base, pieces);
    g_mapping_boundaries.clear();
  }
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// The gap limit counts from the last changed page, so the unchanged tail of a
// piece is part of the gap (review S1 of 2026-12-24: before, a changed first
// page of the adjacent piece joined the call across a tail of any length, at
// any limit). Piece A = [0, tail + 1) with only page 0 dirty and its other
// pages already read-only; piece B right after A with a dirty first page.
void TestBatchedTailGap() {
  PageManager manager;
  constexpr auto page = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_A);
  const auto base = reinterpret_cast<uint64_t>(memory);
  const auto prot = [&](size_t index) {
    return Protection(memory + index * page);
  };
  for (const size_t tail : {1u, 4u, 16u, 17u, 64u, 255u, 511u, 1000u}) {
    manager.UpdatePageWatchers<true>(base + page, tail * page);
    for (const uint32_t gap : {0u, 4u, 16u, 64u, ANY_GAP}) {
      const std::vector<BatchPiece> pieces{{0, tail + 1, 1, {0}},
                                           {tail + 1, tail + 9, 1, {tail + 1}}};
      const auto dry = RunDry(manager, base, pieces, gap);
      const auto report = RunBatched(manager, base, pieces, gap);
      const bool joined = tail <= gap;
      Check(report.mismatch[0] == 0 && report.verified,
            "tail gap: verify reported a difference");
      Check(report.piece_calls == 2 && report.piece_pages == 2,
            "tail gap: the per-piece walk does not make two calls of one page");
      Check(report.calls == (joined ? 1u : 2u) &&
                report.pages == (joined ? tail + 2 : 2) &&
                report.merged == (joined ? 1u : 0u) && report.edge_pages == 2,
            "tail gap: the unchanged tail of a piece was bridged beyond the "
            "gap limit, or not bridged within it");
      Check(dry.calls == report.calls && dry.pages == report.pages &&
                dry.merged == report.merged,
            "tail gap: the dry run counted another pass than the one made");
      for (size_t index = 0; index < WatchBatchReport::GAP_LIMITS.size();
           index++) {
        const bool at_limit = tail <= WatchBatchReport::GAP_LIMITS[index];
        Check(report.gap_calls[index] == (at_limit ? 1u : 2u) &&
                  report.gap_pages[index] == (at_limit ? tail + 2 : 2),
              "tail gap: wrong gap table");
      }
      Check(prot(0) == PAGE_READONLY && prot(tail) == PAGE_READONLY &&
                prot(tail + 1) == PAGE_READONLY &&
                prot(tail + 2) == PAGE_READWRITE,
            "tail gap: wrong protections");
      Unwatch(manager, base, pieces);
      Check(prot(0) == PAGE_READWRITE && prot(1) == PAGE_READONLY &&
                prot(tail) == PAGE_READONLY && prot(tail + 1) == PAGE_READWRITE,
            "tail gap: unwatch changed the tail");
    }
    manager.UpdatePageWatchers<false>(base + page, tail * page);
  }
  // A page of the mask that does not change (another watcher holds it
  // read-only) at the start of piece B and the changed page behind it: the
  // gap is counted between the changed pages, here pages 1..6.
  {
    manager.UpdatePageWatchers<true>(base + page, 6 * page);
    for (const uint32_t gap : {5u, 6u}) {
      const std::vector<BatchPiece> pieces{{0, 4, 1, {0}}, {4, 12, 1, {4, 7}}};
      const auto report = RunBatched(manager, base, pieces, gap);
      const bool joined = gap >= 6;
      Check(report.mismatch[0] == 0 && report.piece_calls == 2 &&
                report.piece_pages == 2 &&
                report.calls == (joined ? 1u : 2u) &&
                report.pages == (joined ? 8u : 2u) && report.edge_pages == 2,
            "tail gap: the gap is not counted between the changed pages");
      Unwatch(manager, base, pieces);
    }
    manager.UpdatePageWatchers<false>(base + page, 6 * page);
    Check(prot(0) == PAGE_READWRITE && prot(4) == PAGE_READWRITE &&
              prot(7) == PAGE_READWRITE,
          "tail gap: the second case did not release its pages");
  }
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void TestBatchedEqualsPerRange() {
  PageManager manager;
  constexpr auto page = TRACKER_PAGE_SIZE;
  constexpr size_t region_pages = Libs::Graphics::TRACKER_REGION_PAGES;
  auto *a = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_A);
  auto *b = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_B);
  const auto base_a = reinterpret_cast<uint64_t>(a);
  const auto base_b = reinterpret_cast<uint64_t>(b);
  std::mt19937 random(20261224u);
  const auto pick = [&](uint32_t count) {
    return static_cast<size_t>(random() % count);
  };
  uint64_t total_piece = 0;
  uint64_t total_batch = 0;
  uint64_t single = 0;
  // Pages the calls covered, and pages whose protection changed: the rest
  // already had the call's protection (bridged).
  uint64_t piece_covered = 0;
  uint64_t batch_covered = 0;
  uint64_t changed = 0;
  // The most unchanged pages a call bridged between two pieces (finite limits
  // and the unlimited one together).
  uint64_t longest_bridge = 0;
  constexpr int rounds = 400;
  for (int round = 0; round < rounds; round++) {
    // Mostly a small window, so that pieces and other watchers meet; every
    // eighth round the whole region.
    const bool whole = round % 8 == 7;
    const size_t window = whole ? region_pages : 96;
    const size_t origin = whole ? 0 : pick(region_pages - window);
    std::vector<uint8_t> write_watch(region_pages, 0);
    std::vector<uint8_t> access_watch(region_pages, 0);
    const auto write_density = pick(60);
    const auto access_density = pick(8);
    for (auto index = origin; index < origin + window; index++) {
      write_watch[index] = pick(100) < write_density ? 1 : 0;
      access_watch[index] = pick(100) < access_density ? 1 : 0;
    }
    const auto background = [&](uint64_t base, bool track) {
      for (auto index = origin; index < origin + window; index++) {
        const auto address = base + index * page;
        if (write_watch[index] != 0) {
          track ? manager.UpdatePageWatchers<true>(address, page)
                : manager.UpdatePageWatchers<false>(address, page);
        }
        if (access_watch[index] != 0) {
          track ? manager.UpdatePageWatchers<true, true>(address, page)
                : manager.UpdatePageWatchers<false, true>(address, page);
        }
      }
    };
    background(base_a, true);
    background(base_b, true);

    std::vector<BatchPiece> pieces;
    std::vector<uint8_t> dirty(region_pages, 0);
    uint32_t group = 1;
    const bool one_piece = round % 5 == 4;
    for (size_t at = origin; at < origin + window;) {
      at += pick(4) == 0 ? pick(12) : 0;
      if (at >= origin + window) {
        break;
      }
      const size_t last =
          std::min(origin + window, at + 1 + pick(one_piece ? 60 : 10));
      group += pick(6) == 0 ? 1 : 0;
      BatchPiece piece{at, last, group, {}};
      const auto density = 30 + pick(71);
      for (auto index = at; index < last; index++) {
        if (pick(100) < density) {
          piece.dirty.push_back(index);
          dirty[index] = 1;
        }
      }
      pieces.push_back(std::move(piece));
      at = last;
      if (one_piece) {
        break;
      }
    }
    static constexpr uint32_t gaps[] = {0, 1, 4, 16, ANY_GAP};
    const auto gap = gaps[pick(5)];

    RunPerPiece(manager, base_a, pieces);
    const auto piece_calls = g_protection_ranges;
    // The dry run first: it must leave every page as it was and count what
    // the pass after it then does.
    std::vector<DWORD> untouched;
    for (auto index = origin; index < origin + window; index++) {
      untouched.push_back(Protection(b + index * page));
    }
    const auto dry = RunDry(manager, base_b, pieces, gap);
    for (auto index = origin; index < origin + window; index++) {
      Check(Protection(b + index * page) == untouched[index - origin],
            "random case: the dry run changed a protection");
    }
    const auto report = RunBatched(manager, base_b, pieces, gap);
    const auto batch_calls = g_protection_ranges;
    Check(dry.calls == report.calls && dry.pages == report.pages &&
              dry.merged == report.merged &&
              dry.piece_calls == report.piece_calls &&
              dry.edge_pages == report.edge_pages && dry.host == report.host,
          "random case: the dry run counted another pass than the one made");
    Check(report.piece_calls - report.calls == report.merged,
          "random case: the calls saved are not the runs that went on into "
          "another piece");
    if (report.mismatch[0] != 0) {
      std::fprintf(stderr, "PageManagerTests: round %d: %s\n", round,
                   report.mismatch);
    }
    Check(report.mismatch[0] == 0, "random case: verify reported a difference");
    uint64_t piece_pages = 0;
    for (const auto &call : piece_calls) {
      piece_pages += call.size / page;
    }
    Check(report.piece_calls == piece_calls.size() &&
              report.piece_pages == piece_pages,
          "random case: the replayed per-piece walk differs from "
          "UpdatePageWatchersForRegion");
    Check(report.calls == batch_calls.size() &&
              report.calls <= report.piece_calls,
          "random case: the batched pass made more calls than the per-piece "
          "walk");
    // Every page a batched call covers changes or already was read-only, and
    // no call goes on from a changed page of one piece into a changed page of
    // another piece across more unchanged pages than the gap limit.
    {
      std::vector<int> piece_of(region_pages, -1);
      for (size_t index = 0; index < pieces.size(); index++) {
        for (auto at = pieces[index].first; at < pieces[index].last; at++) {
          piece_of[at] = static_cast<int>(index);
        }
      }
      for (const auto &call : batch_calls) {
        const size_t first = (call.address - base_b) / page;
        const size_t count = call.size / page;
        int last_piece = -1;
        size_t last_changed = 0;
        bool any = false;
        for (auto index = first; index < first + count; index++) {
          const auto was = untouched[index - origin];
          const bool changes = dirty[index] != 0 && was == PAGE_READWRITE;
          Check(changes || was == PAGE_READONLY,
                "random case: a batched call covers a page that neither "
                "changes nor already is read-only");
          if (!changes) {
            continue;
          }
          if (any && piece_of[index] != last_piece) {
            const auto bridged = index - last_changed - 1;
            Check(bridged <= gap,
                  "random case: a call bridges more unchanged pages between "
                  "two pieces than the gap limit");
            longest_bridge = std::max<uint64_t>(longest_bridge, bridged);
          }
          any = true;
          last_piece = piece_of[index];
          last_changed = index;
        }
        Check(any, "random case: a batched call changes no page");
      }
    }
    if (pieces.size() == 1) {
      // One piece: the same calls.
      single++;
      Check(batch_calls.size() == piece_calls.size(),
            "random case: one piece, another number of calls");
      for (size_t index = 0; index < batch_calls.size(); index++) {
        Check(batch_calls[index].address - base_b ==
                      piece_calls[index].address - base_a &&
                  batch_calls[index].size == piece_calls[index].size,
              "random case: one piece, another call");
      }
    }
    const size_t check_first = origin >= 2 ? origin - 2 : 0;
    const size_t check_last = std::min(region_pages, origin + window + 2);
    for (auto index = check_first; index < check_last; index++) {
      const DWORD expected =
          access_watch[index] != 0
              ? PAGE_NOACCESS
              : (write_watch[index] != 0 || dirty[index] != 0) ? PAGE_READONLY
                                                               : PAGE_READWRITE;
      Check(Protection(a + index * page) == expected,
            "random case: the per-piece walk left an unexpected protection");
      Check(Protection(b + index * page) == expected,
            "random case: the batched pass left another protection than the "
            "per-piece walk");
    }
    total_piece += piece_calls.size();
    total_batch += batch_calls.size();
    piece_covered += report.piece_pages;
    batch_covered += report.pages;
    changed += report.edge_pages;

    Unwatch(manager, base_a, pieces);
    Unwatch(manager, base_b, pieces);
    background(base_a, false);
    background(base_b, false);
    Check(Protection(a + origin * page) == PAGE_READWRITE &&
              Protection(b + (origin + window - 1) * page) == PAGE_READWRITE,
          "random case: the round did not release its pages");
  }
  Check(total_batch < total_piece && single != 0,
        "random cases: nothing was merged, or no single-piece case ran");
  std::printf("PageManagerTests: batched pass, %d random cases: %llu per-piece "
              "calls, %llu batched calls, %llu single-piece cases\n",
              rounds, static_cast<unsigned long long>(total_piece),
              static_cast<unsigned long long>(total_batch),
              static_cast<unsigned long long>(single));
  std::printf("PageManagerTests: batched pass, pages: %llu changed protection, "
              "the per-piece calls covered %llu, the batched calls %llu; "
              "longest bridge between two pieces %llu pages, none above its "
              "gap limit\n",
              static_cast<unsigned long long>(changed),
              static_cast<unsigned long long>(piece_covered),
              static_cast<unsigned long long>(batch_covered),
              static_cast<unsigned long long>(longest_bridge));
  Check(VirtualFree(a, 0, MEM_RELEASE) != 0, "VirtualFree failed");
  Check(VirtualFree(b, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

// The independent review's oracle (pkg-pages/review/rv_pm_tests.cpp,
// ReviewRandomOracle), taken over with its seeds: large pieces, sparse masks,
// other watchers with one or two counts, no-access pages, six gap limits, the
// whole region. Without any walker of the page manager as reference: after
// the pass every page of the region has the host protection its watchers ask
// for; every call begins and ends on a changed page, covers only pages that
// change or already were read-only, and holds changed pages of one group;
// and no call bridges more unchanged pages between two pieces than the limit
// (the review found 57 such calls in these 1,200 layouts before the fix).
void TestBatchedOracle(uint32_t seed, int rounds) {
  constexpr auto page = TRACKER_PAGE_SIZE;
  constexpr size_t region_pages = Libs::Graphics::TRACKER_REGION_PAGES;
  PageManager manager;
  auto *memory = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_A);
  const auto base = reinterpret_cast<uint64_t>(memory);
  std::mt19937 random(seed);
  const auto pick = [&](uint32_t count) {
    return static_cast<size_t>(random() % count);
  };
  uint64_t calls = 0, piece_calls = 0, pages = 0, piece_pages = 0;
  uint64_t longest = 0, across = 0;
  for (int round = 0; round < rounds; round++) {
    std::vector<uint8_t> write_watch(region_pages, 0);
    std::vector<uint8_t> access_watch(region_pages, 0);
    const auto write_density = pick(101);
    const auto access_density = pick(4) == 0 ? pick(10) : 0;
    for (size_t index = 0; index < region_pages; index++) {
      write_watch[index] =
          pick(100) < write_density ? static_cast<uint8_t>(1 + pick(2)) : 0;
      access_watch[index] = pick(100) < access_density ? 1 : 0;
    }
    const auto background = [&](bool track) {
      for (size_t index = 0; index < region_pages; index++) {
        const auto address = base + index * page;
        for (uint8_t count = 0; count < write_watch[index]; count++) {
          track ? manager.UpdatePageWatchers<true>(address, page)
                : manager.UpdatePageWatchers<false>(address, page);
        }
        if (access_watch[index] != 0) {
          track ? manager.UpdatePageWatchers<true, true>(address, page)
                : manager.UpdatePageWatchers<false, true>(address, page);
        }
      }
    };
    background(true);
    std::vector<BatchPiece> pieces;
    std::vector<uint8_t> taken(region_pages, 0);
    std::vector<uint32_t> group_of(region_pages, 0);
    uint32_t group = 1;
    for (size_t at = pick(40); at < region_pages;) {
      const size_t last =
          std::min(region_pages, at + 1 + pick(pick(3) == 0 ? 400 : 24));
      group += pick(8) == 0 ? 1 : 0;
      BatchPiece piece{at, last, group, {}};
      const auto density = pick(3) == 0 ? 1 + pick(5) : 20 + pick(81);
      for (auto index = at; index < last; index++) {
        if (pick(100) < density) {
          piece.dirty.push_back(index);
          taken[index] = 1;
        }
        group_of[index] = group;
      }
      if (!piece.dirty.empty()) {
        pieces.push_back(std::move(piece));
      }
      at = last + (pick(3) == 0 ? pick(40) : 0);
    }
    if (pieces.empty()) {
      background(false);
      continue;
    }
    std::vector<int> piece_of(region_pages, -1);
    for (size_t index = 0; index < pieces.size(); index++) {
      for (auto at = pieces[index].first; at < pieces[index].last; at++) {
        piece_of[at] = static_cast<int>(index);
      }
    }
    static constexpr uint32_t gaps[] = {0, 1, 4, 16, 64, ANY_GAP};
    const auto gap = gaps[pick(6)];
    std::vector<DWORD> before(region_pages);
    for (size_t index = 0; index < region_pages; index++) {
      before[index] = Protection(memory + index * page);
    }
    const auto report = RunBatched(manager, base, pieces, gap);
    if (report.mismatch[0] != 0) {
      std::fprintf(stderr, "PageManagerTests: oracle seed %u round %d: %s\n",
                   seed, round, report.mismatch);
    }
    Check(report.mismatch[0] == 0, "oracle: verify reported a difference");
    Check(report.calls == g_protection_ranges.size(), "oracle: call count");
    Check(report.calls <= report.piece_calls &&
              report.piece_calls - report.calls == report.merged,
          "oracle: merged is not the calls saved");
    for (size_t index = 0; index < region_pages; index++) {
      const DWORD expected =
          access_watch[index] != 0
              ? PAGE_NOACCESS
              : (write_watch[index] != 0 || taken[index] != 0) ? PAGE_READONLY
                                                               : PAGE_READWRITE;
      Check(Protection(memory + index * page) == expected,
            "oracle: a page does not have the protection its watchers ask for");
    }
    for (const auto &call : g_protection_ranges) {
      const size_t first = (call.address - base) / page;
      const size_t count = call.size / page;
      uint32_t call_group = 0;
      int last_piece = -1;
      size_t last_changed = 0;
      bool any = false;
      for (auto index = first; index < first + count; index++) {
        const bool changes =
            taken[index] != 0 && before[index] == PAGE_READWRITE;
        Check(changes || before[index] == PAGE_READONLY,
              "oracle: a call covers a page that neither changes nor already "
              "is read-only");
        if (!changes) {
          continue;
        }
        Check(call_group == 0 || call_group == group_of[index],
              "oracle: a call holds changed pages of two groups");
        call_group = group_of[index];
        if (any && piece_of[index] != last_piece) {
          const auto bridged = index - last_changed - 1;
          Check(bridged <= gap, "oracle: a call bridges more unchanged pages "
                                "between two pieces than the gap limit");
          longest = std::max<uint64_t>(longest, bridged);
          across++;
        }
        any = true;
        last_piece = piece_of[index];
        last_changed = index;
      }
      Check(any && taken[first] != 0 && taken[first + count - 1] != 0,
            "oracle: a call does not begin and end on a changed page");
    }
    calls += report.calls;
    piece_calls += report.piece_calls;
    pages += report.pages;
    piece_pages += report.piece_pages;
    Unwatch(manager, base, pieces);
    background(false);
    for (size_t index = 0; index < region_pages; index += 37) {
      Check(Protection(memory + index * page) == PAGE_READWRITE,
            "oracle: the round did not release its pages");
    }
  }
  std::printf("PageManagerTests: batched pass, oracle seed %u, %d layouts: "
              "%llu batched calls (%llu pages) for %llu per-piece calls (%llu "
              "pages); %llu joins across pieces, the longest over %llu "
              "unchanged pages, none above its gap limit\n",
              seed, rounds, static_cast<unsigned long long>(calls),
              static_cast<unsigned long long>(pages),
              static_cast<unsigned long long>(piece_calls),
              static_cast<unsigned long long>(piece_pages),
              static_cast<unsigned long long>(across),
              static_cast<unsigned long long>(longest));
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// A bridged page whose host protection is not the tracker's: the merged call
// changes it and the per-piece walk would not. `report` null makes it fatal.
void RunBatchHostMismatch(PageManager &manager, WatchBatchReport *report) {
  constexpr auto page = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(TRACKER_REGION_SIZE, PAGE_READWRITE, BATCH_REGION_A);
  const auto base = reinterpret_cast<uint64_t>(memory);
  manager.UpdatePageWatchers<true>(base + 2 * page, 2 * page);
  DWORD old_protection = 0;
  Check(VirtualProtect(memory + 2 * page, page, PAGE_READWRITE,
                       &old_protection) != 0,
        "VirtualProtect failed");
  RegionBits mask;
  mask.SetRange(0, 2);
  mask.SetRange(4, 6);
  const WatchSpan spans[] = {{0, 2, 1}, {4, 6, 1}};
  manager.WatchWritesBatched(
      base, mask, spans,
      WatchBatchOptions{.max_gap = ANY_GAP, .verify = true}, report);
  if (report != nullptr) {
    Check(report->calls == 1 && report->mismatch[0] != 0 &&
              std::strstr(report->mismatch, "bridged") != nullptr,
          "verify did not report a bridged page with another host protection");
    Check(Protection(memory + 2 * page) == PAGE_READONLY,
          "the merged call did not cover the bridged page");
    manager.UpdatePageWatchers<false>(base, 6 * page);
    Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
  }
}

void TestBatchVerifyDetects() {
  PageManager manager;
  WatchBatchReport report;
  RunBatchHostMismatch(manager, &report);
}

PageManager *g_fault_manager = nullptr;
uint64_t g_fault_begin = 0;
uint64_t g_fault_end = 0;
uint32_t g_fault_count = 0;

// What the emulator's write-fault handler does for a tracked page, reduced to
// the page manager: release the watcher and retry the store.
LONG CALLBACK WriteFaultHandler(EXCEPTION_POINTERS *info) {
  const auto *record = info->ExceptionRecord;
  if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
      record->NumberParameters < 2 || record->ExceptionInformation[0] != 1) {
    return EXCEPTION_CONTINUE_SEARCH;
  }
  const auto address = static_cast<uint64_t>(record->ExceptionInformation[1]);
  if (g_fault_manager == nullptr || address < g_fault_begin ||
      address >= g_fault_end) {
    return EXCEPTION_CONTINUE_SEARCH;
  }
  g_fault_count++;
  g_fault_manager->UpdatePageWatchers<false>(address & ~(TRACKER_PAGE_SIZE - 1),
                                             TRACKER_PAGE_SIZE);
  return EXCEPTION_CONTINUE_EXECUTION;
}
#else
void TestBatchVerifyDetects() {}
#endif

// IsWatched answers whether a store faults; a store that asks first and does
// the handler's work itself takes no exception and leaves the same state.
void TestIsWatchedAndPreparedStore() {
  PageManager manager;
  constexpr auto page = TRACKER_PAGE_SIZE;
  auto *memory = Allocate(page * 4);
  const auto address = reinterpret_cast<uint64_t>(memory);
  Check(!manager.IsWatched(address), "a page of an unknown region is watched");
  manager.UpdatePageWatchers<true>(address, page);
  Check(manager.IsWatched(address) && manager.IsWatched(address + page - 1) &&
            !manager.IsWatched(address + page),
        "IsWatched: wrong answer for a write watch");
  manager.UpdatePageWatchers<true, true>(address + 2 * page, page);
  Check(manager.IsWatched(address + 2 * page),
        "IsWatched: wrong answer for an access watch");
  manager.UpdatePageWatchers<false, true>(address + 2 * page, page);
  Check(!manager.IsWatched(address + 2 * page) &&
            !manager.IsWatched(~uint64_t{0}) && !manager.IsWatched(1ull << 45u),
        "IsWatched: wrong answer for an unwatched or invalid address");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  g_fault_manager = &manager;
  g_fault_begin = address;
  g_fault_end = address + page * 4;
  g_fault_count = 0;
  void *handler = AddVectoredExceptionHandler(1, WriteFaultHandler);
  Check(handler != nullptr, "AddVectoredExceptionHandler failed");
  auto *word = reinterpret_cast<volatile uint32_t *>(memory + 16);
  // The old path: the store faults once; the handler releases the page.
  *word = 0x11111111u;
  Check(g_fault_count == 1 && !manager.IsWatched(address) &&
            IsWritable(memory) && *word == 0x11111111u,
        "a store to a read-only tracked page did not fault once");
  // The new path: no exception, the same state.
  manager.UpdatePageWatchers<true>(address, page);
  Check(Protection(memory) == PAGE_READONLY, "the page was not tracked again");
  g_fault_count = 0;
  if (manager.IsWatched(address + 16)) {
    manager.UpdatePageWatchers<false>(address, page);
  }
  *word = 0x22222222u;
  Check(g_fault_count == 0 && !manager.IsWatched(address) &&
            IsWritable(memory) && *word == 0x22222222u,
        "a prepared store to a read-only tracked page took an exception");
  RemoveVectoredExceptionHandler(handler);
  g_fault_manager = nullptr;
#else
  manager.UpdatePageWatchers<false>(address, page);
#endif
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// --bench: what a host protection call costs on this PC against the pages it
// changes and the unchanged pages it covers (a cost model for the gap limit of
// the batched pass, not a frame-rate measurement).
int RunBench() {
  constexpr size_t pages = 2048;
  constexpr auto page = TRACKER_PAGE_SIZE;
  auto *private_memory = static_cast<uint8_t *>(VirtualAlloc(
      nullptr, pages * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  HANDLE section =
      CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                         static_cast<DWORD>(pages * page), nullptr);
  auto *view = section == nullptr
                   ? nullptr
                   : static_cast<uint8_t *>(MapViewOfFile(
                         section, FILE_MAP_ALL_ACCESS, 0, 0, pages * page));
  Check(private_memory != nullptr && view != nullptr, "bench allocation failed");
  LARGE_INTEGER frequency{};
  QueryPerformanceFrequency(&frequency);
  const auto now = [] {
    LARGE_INTEGER ticks{};
    QueryPerformanceCounter(&ticks);
    return ticks.QuadPart;
  };
  const auto ns = [&](int64_t ticks, int count) {
    return static_cast<double>(ticks) * 1e9 /
           static_cast<double>(frequency.QuadPart) / count;
  };
  struct Memory {
    const char *name;
    uint8_t *base;
  };
  for (const int spinners : {0, 8}) {
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int index = 0; index < spinners; index++) {
      threads.emplace_back([&] {
        volatile uint64_t value = 0;
        while (!stop.load(std::memory_order_relaxed)) {
          value = value + 1;
        }
      });
    }
    for (const Memory &memory :
         {Memory{"private", private_memory}, Memory{"section-view", view}}) {
      const auto protect = [&](size_t first, size_t count, DWORD mode) {
        DWORD old_protection = 0;
        Check(VirtualProtect(memory.base + first * page, count * page, mode,
                             &old_protection) != 0,
              "bench VirtualProtect failed");
      };
      const auto touch = [&](size_t first, size_t count) {
        for (size_t index = first; index < first + count; index++) {
          memory.base[index * page] = static_cast<uint8_t>(index);
        }
      };
      touch(0, pages);
      for (const size_t count : {size_t{1}, size_t{8}, size_t{64}, size_t{512}}) {
        const int iterations = count <= 64 ? 4000 : 500;
        int64_t tighten = 0;
        int64_t loosen = 0;
        for (int index = 0; index < iterations; index++) {
          touch(0, count);
          const auto t0 = now();
          protect(0, count, PAGE_READONLY);
          const auto t1 = now();
          protect(0, count, PAGE_READWRITE);
          const auto t2 = now();
          tighten += t1 - t0;
          loosen += t2 - t1;
        }
        std::printf("bench spinners=%d memory=%s pages=%zu tighten_ns=%.0f "
                    "loosen_ns=%.0f\n",
                    spinners, memory.name, count, ns(tighten, iterations),
                    ns(loosen, iterations));
      }
      // Two runs of 4 written pages with `gap` read-only pages between them:
      // two calls against one call over all of it.
      for (const size_t gap : {size_t{0}, size_t{4}, size_t{16}, size_t{64},
                               size_t{256}, size_t{1000}}) {
        constexpr int iterations = 3000;
        protect(0, 8 + gap, PAGE_READONLY);
        int64_t two = 0;
        int64_t one = 0;
        for (int index = 0; index < iterations; index++) {
          protect(0, 4, PAGE_READWRITE);
          protect(4 + gap, 4, PAGE_READWRITE);
          touch(0, 4);
          touch(4 + gap, 4);
          const auto t0 = now();
          protect(0, 4, PAGE_READONLY);
          protect(4 + gap, 4, PAGE_READONLY);
          const auto t1 = now();
          protect(0, 4, PAGE_READWRITE);
          protect(4 + gap, 4, PAGE_READWRITE);
          touch(0, 4);
          touch(4 + gap, 4);
          const auto t2 = now();
          protect(0, 8 + gap, PAGE_READONLY);
          const auto t3 = now();
          two += t1 - t0;
          one += t3 - t2;
        }
        protect(0, 8 + gap, PAGE_READWRITE);
        std::printf("bench spinners=%d memory=%s gap=%zu two_calls_ns=%.0f "
                    "one_call_ns=%.0f\n",
                    spinners, memory.name, gap, ns(two, iterations),
                    ns(one, iterations));
      }
    }
    stop.store(true);
    for (auto &thread : threads) {
      thread.join();
    }
  }
  std::fflush(stdout);
  return 0;
}
#endif

[[noreturn]] void RunDeathCase(const char *name) {
  PageManager manager;
  constexpr auto page_size = TRACKER_PAGE_SIZE;
  if (std::strcmp(name, "invalid-range") == 0) {
    manager.UpdatePageWatchers<true>((1ull << 40u) - 1, 2);
  } else if (std::strcmp(name, "unknown-untrack") == 0) {
    manager.UpdatePageWatchers<false>(0x1000, page_size);
  } else if (std::strcmp(name, "destructor-watch") == 0) {
    auto doomed = std::make_unique<PageManager>();
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    doomed->UpdatePageWatchers<true>(address, page_size);
    doomed.reset();
  } else if (std::strcmp(name, "known-write-underflow") == 0) {
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    manager.UpdatePageWatchers<true>(address, page_size);
    manager.UpdatePageWatchers<false>(address, page_size);
    manager.UpdatePageWatchers<false>(address, page_size);
  } else if (std::strcmp(name, "read-overflow") == 0) {
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    RegionBits mask;
    const auto region_base = address & ~(TRACKER_REGION_SIZE - 1);
    const auto page = static_cast<size_t>((address - region_base) / page_size);
    mask.Set(page);
    for (uint32_t count = 0; count < 256; count++) {
      manager.UpdatePageWatchersForRegion<true, true>(region_base, mask);
    }
  } else if (std::strcmp(name, "write-overflow") == 0) {
    auto *memory = Allocate(page_size);
    const auto address = reinterpret_cast<uint64_t>(memory);
    for (uint32_t count = 0; count < 256; count++) {
      manager.UpdatePageWatchers<true>(address, page_size);
    }
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  } else if (std::strcmp(name, "batch-verify-mismatch") == 0) {
    RunBatchHostMismatch(manager, nullptr);
#endif
  }
  std::_Exit(0x7f);
}

void CheckDeathCase(const char *name) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  char path[MAX_PATH]{};
  Check(GetModuleFileNameA(nullptr, path, MAX_PATH) != 0,
        "GetModuleFileName failed");
  std::string command = std::string("\"") + path + "\" --death " + name;
  std::vector<char> mutable_command(command.begin(), command.end());
  mutable_command.push_back('\0');
  STARTUPINFOA startup{sizeof(startup)};
  PROCESS_INFORMATION process{};
  Check(CreateProcessA(nullptr, mutable_command.data(), nullptr, nullptr, FALSE,
                       CREATE_NO_WINDOW, nullptr, nullptr, &startup,
                       &process) != 0,
        "CreateProcess failed");
  Check(WaitForSingleObject(process.hProcess, 10000) == WAIT_OBJECT_0,
        "death test timed out");
  DWORD exit_code = 0;
  Check(
      GetExitCodeProcess(process.hProcess, &exit_code) != 0 &&
          (exit_code == 322 || exit_code == EXCEPTION_NONCONTINUABLE_EXCEPTION),
      "death case did not use the PageManager fatal exit");
  CloseHandle(process.hThread);
  CloseHandle(process.hProcess);
#else
#if defined(__APPLE__)
  std::vector<char> path(PATH_MAX);
  uint32_t path_size = static_cast<uint32_t>(path.size());
  if (_NSGetExecutablePath(path.data(), &path_size) != 0) {
    path.resize(path_size);
    Check(_NSGetExecutablePath(path.data(), &path_size) == 0,
          "_NSGetExecutablePath failed");
  }
#endif
  const pid_t pid = ::fork();
  Check(pid >= 0, "fork failed");
  if (pid == 0) {
#if defined(__APPLE__)
    ::execl(path.data(), "PageManagerTests", "--death", name, nullptr);
#else
    ::execl("/proc/self/exe", "PageManagerTests", "--death", name, nullptr);
#endif
    std::_Exit(0x7e);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  const bool fatal_exit =
      WIFEXITED(status) && WEXITSTATUS(status) == (322 & 0xff);
  const bool fatal_signal = WIFSIGNALED(status);
  Check(fatal_exit || fatal_signal,
        "death case did not use the PageManager fatal exit");
#endif
}

void TestFatalPaths() {
  for (const char *name :
       {"invalid-range", "unknown-untrack", "destructor-watch",
        "known-write-underflow", "read-overflow", "write-overflow"}) {
    CheckDeathCase(name);
  }
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  CheckDeathCase("batch-verify-mismatch");
#endif
}

} // namespace

namespace Libs::LibKernel::Memory {

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size,
                            Common::VirtualMemory::Mode mode) {
  return ProtectAddressSpace(vaddr, size, mode);
}

uint32_t CountGuestHostMappings(uint64_t vaddr, uint64_t size) {
  return CountMappings(vaddr, size);
}

} // namespace Libs::LibKernel::Memory

int main(int argc, char **argv) {
  if (argc == 3 && std::strcmp(argv[1], "--death") == 0) {
    RunDeathCase(argv[2]);
  }
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
    return RunBench();
  }
#endif
  TestWatchAndUnwatch();
  TestWatchAndUnwatch(Libs::LibKernel::Memory::kExtendedMemoryBase);
  TestSharedWatcherCounts();
  TestFlipStatsProtectCounters();
  TestSoleWriteWatched();
  TestCrossRegionRange();
  TestBatchedWatcherRanges();
  TestRegionMaskWatcherRanges();
  TestRegionEndpointBatching();
  TestAccessLookup();
  TestReadWriteWatcherInteractions();
  TestConcurrentSharedWatchers();
  TestBatchedCallCounts();
  TestBatchedHostCalls();
  TestBatchedTailGap();
  TestBatchedEqualsPerRange();
  for (const uint32_t seed : {1u, 7u, 20261225u, 0xc0ffeeu}) {
    TestBatchedOracle(seed, 300);
  }
  TestBatchVerifyDetects();
  TestIsWatchedAndPreparedStore();
  TestFatalPaths();
  std::puts("PageManagerTests: all cases passed");
  return 0;
}
