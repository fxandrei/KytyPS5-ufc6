#include "common/hostException.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <semaphore>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach-o/dyld.h>
#include <csignal>
#include <limits.h>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <csignal>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using Libs::Graphics::GuestRange;
using Libs::Graphics::MemoryTracker;
using Libs::Graphics::PageManager;
using Libs::Graphics::RangeSet;
using Libs::Graphics::TRACKER_ADDRESS_SIZE;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "MemoryTrackerTests: failed: %s\n", text);
    std::abort();
  }
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
using DWORD = uint32_t;
constexpr uint32_t PAGE_NOACCESS = 1;
constexpr uint32_t PAGE_READONLY = 2;
constexpr uint32_t PAGE_READWRITE = 3;
constexpr uint32_t MEM_RESERVE = 0;
constexpr uint32_t MEM_COMMIT = 0;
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

void *VirtualAlloc(void *address, size_t size, DWORD, uint32_t protection) {
#if defined(__APPLE__)
  mach_vm_address_t raw_address = reinterpret_cast<mach_vm_address_t>(address);
  const auto flags = address != nullptr ? VM_FLAGS_FIXED : VM_FLAGS_ANYWHERE;
  if (mach_vm_allocate(mach_task_self(), &raw_address, size, flags) !=
      KERN_SUCCESS) {
    return nullptr;
  }
  if (mach_vm_protect(mach_task_self(), raw_address, size, false,
                      static_cast<vm_prot_t>(ToHostProt(protection))) !=
      KERN_SUCCESS) {
    mach_vm_deallocate(mach_task_self(), raw_address, size);
    return nullptr;
  }
  void *raw = reinterpret_cast<void *>(raw_address);
  AllocationSizes()[raw] = size;
  return raw;
#else
  const int extra = address != nullptr ? MAP_FIXED_NOREPLACE : 0;
  void *raw = ::mmap(address, size, ToHostProt(protection),
                     MAP_PRIVATE | MAP_ANONYMOUS | extra, -1, 0);
  if (raw == MAP_FAILED) {
    return nullptr;
  }
  AllocationSizes()[raw] = size;
  return raw;
#endif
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
  Common::VirtualMemory::Mode mode;
};

std::vector<ProtectionCall> g_protection_log;
std::mutex g_protection_log_mutex;

void ResetProtectionLog() {
  g_protection_calls = 0;
  g_protection_log.clear();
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
    g_protection_log.push_back({vaddr, size, mode});
  }
  return VirtualProtect(reinterpret_cast<void *>(vaddr), size, protection,
                        &old_protection) != 0;
}

struct TrackerHarness {
  TrackerHarness() : tracker(page_manager) {}

  PageManager page_manager;
  MemoryTracker tracker;
};

uint8_t *AllocateFixedGuestRange(uint64_t size, uintptr_t offset) {
  // Keep the mapping inside the tracker's guest address space and preserve the
  // requested region alignment. A fixed address can be occupied by the host
  // process (notably by the macOS runner's ASLR layout).
  constexpr uintptr_t first_base = 0x0000000200000000ull;
  constexpr uintptr_t stride = 0x0000000100000000ull;
  for (uintptr_t attempt = 0; attempt < 256; attempt++) {
    auto *wanted = reinterpret_cast<void *>(first_base + offset + attempt * stride);
    auto *memory = static_cast<uint8_t *>(
        VirtualAlloc(wanted, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (memory == wanted) {
      return memory;
    }
    if (memory != nullptr) {
      Check(VirtualFree(memory, 0, MEM_RELEASE) != 0,
            "release unexpected fixed allocation failed");
    }
  }
  Check(false, "no free fixed guest address found");
  return nullptr;
}

uint8_t *Allocate(uint64_t pages) {
  const auto size = Libs::Graphics::TRACKER_PAGE_SIZE * pages;
  return AllocateFixedGuestRange(size, 0x10000);
}

void Release(uint8_t *memory) {
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void MarkGpuModified(MemoryTracker &tracker, uint64_t address, uint64_t size) {
  tracker.ForEachUploadRange(
      address, size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
}

void TestRangeSet() {
  RangeSet ranges;
  ranges.Add(0x1000, 0x80);
  ranges.Add(0x1080, 0x80);
  ranges.Add(0x1200, 0x40);
  Check(ranges.Contains(0x1010, 0xe0) && !ranges.Contains(0x1010, 0x200),
        "range set containment did not require full coverage");
  Check(ranges.Intersects(0x0fff, 2) && ranges.Intersects(0x11ff, 2) &&
            !ranges.Intersects(0x1100, 0x100) &&
            !ranges.Intersects(0x1240, 1),
        "range set intersection did not preserve half-open boundaries");
  std::vector<std::pair<uint64_t, uint64_t>> intersections;
  ranges.ForEachInRange(0x1070, 0x1b0, [&](uint64_t start, uint64_t end) {
    intersections.emplace_back(start, end);
  });
  Check(intersections.size() == 2 && intersections[0].first == 0x1070 &&
            intersections[0].second == 0x1100 &&
            intersections[1].first == 0x1200 && intersections[1].second == 0x1220,
        "range set did not merge and intersect exact byte ranges");
  ranges.Subtract(0x1040, 0x1e0);
  intersections.clear();
  ranges.ForEachInRange(0x1000, 0x300, [&](uint64_t start, uint64_t end) {
    intersections.emplace_back(start, end);
  });
  Check(intersections.size() == 2 && intersections[0].first == 0x1000 &&
            intersections[0].second == 0x1040 &&
            intersections[1].first == 0x1220 && intersections[1].second == 0x1240,
        "range set subtraction did not preserve both exact tails");
}

void TestGuestRange() {
  constexpr GuestRange empty{};
  constexpr GuestRange first_byte{1, 1};
  constexpr uint64_t extended_end = Libs::LibKernel::Memory::kExtendedMemoryBase +
                                    Libs::LibKernel::Memory::kExtendedMemorySize;
  constexpr GuestRange last_byte{extended_end - 1, 1};

  static_assert(empty.Empty() && !empty.Valid() && empty.ValidOrEmpty());
  static_assert(!first_byte.Empty() && first_byte.Valid() &&
                first_byte.ValidOrEmpty() && first_byte.End() == 2);
  static_assert(last_byte.Valid() && last_byte.End() == extended_end);

  Check(!GuestRange{0, 1}.Empty() && !GuestRange{0, 1}.ValidOrEmpty(),
        "zero-address nonempty guest range is rejected");
  Check(!GuestRange{1, 0}.Empty() && !GuestRange{1, 0}.ValidOrEmpty(),
        "nonzero-address empty guest range is rejected");
  Check(GuestRange{Libs::LibKernel::Memory::kExtendedMemoryBase, 1}.Valid() &&
            !GuestRange{Libs::Graphics::LOWER_ADDRESS_SIZE, 1}.Valid() &&
            !GuestRange{Libs::LibKernel::Memory::kExtendedMemoryBase - 1, 2}.Valid() &&
            !GuestRange{extended_end - 1, 2}.Valid(),
        "extended range and gap boundaries are enforced");
  Check(!GuestRange{TRACKER_ADDRESS_SIZE, 1}.Valid(),
        "first address beyond the guest range is rejected");
  Check(!GuestRange{TRACKER_ADDRESS_SIZE - 1, 2}.Valid(),
        "guest range crossing the address-space end is rejected");
  Check(!GuestRange{UINT64_MAX, 2}.Valid(), "wrapping guest range is rejected");
}

void TestQueriesDoNotRequireMappedOwnership() {
  constexpr uint64_t address = 0x0000000203000000ull;
  TrackerHarness harness;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  Check(harness.tracker.IsRegionCpuModified(address, page_size) &&
            !harness.tracker.IsRegionGpuModified(address, page_size),
        "unowned tracker range did not expose its initial CPU-dirty state");
}

void TestConcurrentRegionPublication() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  std::binary_semaphore start_first{0};
  std::binary_semaphore start_second{0};
  std::atomic_uint32_t cpu_dirty_results{0};
  std::jthread first([&] {
    start_first.acquire();
    if (tracker.IsRegionCpuModified(address, page_size)) {
      cpu_dirty_results.fetch_add(1, std::memory_order_relaxed);
    }
  });
  std::jthread second([&] {
    start_second.acquire();
    if (tracker.IsRegionCpuModified(address, page_size)) {
      cpu_dirty_results.fetch_add(1, std::memory_order_relaxed);
    }
  });
  start_first.release();
  start_second.release();
  first.join();
  second.join();

  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
  Check(cpu_dirty_results.load(std::memory_order_relaxed) == 2,
        "concurrent region publication lost initial CPU ownership");
}

void TestCpuDirtyUpload() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  Check(tracker.IsRegionCpuModified(address + 16, 32),
        "new region was not CPU dirty");

  uint32_t ranges = 0;
  bool uploaded = false;
  tracker.ForEachUploadRange(
      address + 16, 32, false,
      [&](uint64_t upload_address, uint64_t upload_size) noexcept {
        Check(upload_address == address && upload_size == page_size,
              "upload range was not page aligned");
        ranges++;
      },
      [&]() noexcept { uploaded = true; });
  Check(ranges == 1 && uploaded &&
            !tracker.IsRegionCpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "upload did not clear CPU dirty state and arm protection");

  tracker.MarkRegionAsCpuModified(address + 16, 32);
  Check(tracker.IsRegionCpuModified(address, page_size) && IsWritable(memory),
        "explicit CPU dirtiness did not release write protection");
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestCleanUploadPreservesOwnership() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(region_size * 2, region_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(address, region_size * 2, false,
                             [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});

  for (const auto start : {address + 63 * page_size,
                           address + region_size - page_size}) {
    const auto before = start - page_size;
    const auto after = start + 2 * page_size;
    tracker.MarkRegionAsCpuModified(before, page_size);
    tracker.MarkRegionAsCpuModified(after, page_size);
    uint32_t ranges = 0;
    uint32_t completions = 0;
    ResetProtectionLog();
    tracker.ForEachUploadRange(
        start, 2 * page_size, false,
        [&](uint64_t, uint64_t) noexcept { ranges++; },
        [&]() noexcept { completions++; });
    Check(ranges == 0 && completions == 1 && g_protection_calls == 0 &&
              !tracker.IsRegionCpuModified(start, 2 * page_size),
          "clean read-only upload changed dirty state or protection");

    tracker.ForEachUploadRange(
        start, 2 * page_size, true,
        [&](uint64_t, uint64_t) noexcept { ranges++; },
        [&]() noexcept { completions++; });
    Check(ranges == 0 && completions == 2 &&
              tracker.IsRegionGpuModified(start, page_size) &&
              tracker.IsRegionGpuModified(start + page_size, page_size) &&
              Protection(reinterpret_cast<void *>(start)) == PAGE_NOACCESS &&
              Protection(reinterpret_cast<void *>(start + page_size)) ==
                  PAGE_NOACCESS &&
              tracker.IsRegionCpuModified(before, page_size) &&
              tracker.IsRegionCpuModified(after, page_size) &&
              !tracker.IsRegionGpuModified(before, page_size) &&
              !tracker.IsRegionGpuModified(after, page_size) &&
              IsWritable(reinterpret_cast<void *>(before)) &&
              IsWritable(reinterpret_cast<void *>(after)),
          "clean written upload lost GPU ownership or changed dirty neighbors");
    tracker.UnmarkRegionAsGpuModified(start, 2 * page_size);
  }
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

void BenchmarkCleanUploads() {
  constexpr uint64_t size = 256ull * 1024 * 1024;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(size, 0);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(address, size, false,
                             [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});
  std::puts("chunk_bytes,sweeps,calls,elapsed_ns,ns_per_sweep,ns_per_call");
  for (const uint64_t chunk : {size, Libs::Graphics::TRACKER_REGION_SIZE,
                               uint64_t{64 * 1024}}) {
    uint64_t ranges = 0;
    uint64_t completions = 0;
    uint64_t sweeps = 0;
    ResetProtectionLog();
    const auto start = std::chrono::steady_clock::now();
    std::chrono::nanoseconds elapsed{};
    do {
      for (uint64_t offset = 0; offset < size; offset += chunk) {
        tracker.ForEachUploadRange(
            address + offset, chunk, false,
            [&](uint64_t, uint64_t) noexcept { ranges++; },
            [&]() noexcept { completions++; });
      }
      sweeps++;
      elapsed = std::chrono::steady_clock::now() - start;
    } while (elapsed < std::chrono::milliseconds(250));
    Check(ranges == 0 && completions == sweeps * (size / chunk) &&
              g_protection_calls == 0,
          "clean upload benchmark changed ranges, completion, or protection");
    std::printf("%llu,%llu,%llu,%lld,%.2f,%.2f\n",
                static_cast<unsigned long long>(chunk),
                static_cast<unsigned long long>(sweeps),
                static_cast<unsigned long long>(completions),
                static_cast<long long>(elapsed.count()),
                static_cast<double>(elapsed.count()) / sweeps,
                static_cast<double>(elapsed.count()) / completions);
  }
  tracker.MarkRegionAsCpuModified(address, size);
  Release(memory);
}

void TestRangeInvalidation() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr uint64_t size = Libs::Graphics::TRACKER_REGION_SIZE * 2;
  auto *memory = AllocateFixedGuestRange(size, 0x1000000);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, size) && !IsWritable(memory),
        "range invalidation setup did not establish GPU ownership");
  uint32_t flushes = 0;
  tracker.InvalidateRegion(address + 16, size - 32, [&] {
    flushes++;
    tracker.ForEachDownloadRange<true>(address + 16, size - 32,
                                       [](uint64_t, uint64_t) noexcept {});
    tracker.MarkRegionAsCpuModified(address + 16, size - 32);
  });
  Check(flushes == 1 && !tracker.IsRegionGpuModified(address, size) &&
            tracker.IsRegionCpuModified(address, size) && IsWritable(memory) &&
            IsWritable(memory + size - 1),
        "range invalidation did not batch ownership transfer across regions");
  tracker.InvalidateRegion(address + 16, size - 32, [&] { flushes++; });
  Check(flushes == 1,
        "clean range invalidation unnecessarily requested a GPU flush");
  tracker.MarkRegionAsCpuModified(address, size);
  Release(memory);
}

void TestGpuReacquisitionAfterInvalidation() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionCpuModified(address, page_size),
        "reacquisition setup did not establish GPU ownership");

  uint32_t flushes = 0;
  uint32_t uploads = 0;
  std::binary_semaphore reacquire{0};
  std::binary_semaphore reacquired{0};
  std::jthread publisher([&] {
    reacquire.acquire();
    tracker.ForEachUploadRange(
        address + 16, 32, true,
        [&](uint64_t, uint64_t) noexcept { uploads++; }, []() noexcept {});
    reacquired.release();
  });
  tracker.InvalidateRegion(address + 16, 32, [&] {
    flushes++;
    tracker.ForEachDownloadRange<true>(address + 16, 32,
                                       [](uint64_t, uint64_t) noexcept {});
    tracker.MarkRegionAsCpuModified(address + 16, 32);
    reacquire.release();
    reacquired.acquire();
  });
  publisher.join();
  Check(flushes == 1 && uploads == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionCpuModified(address, page_size) &&
            !IsWritable(memory),
        "invalidation rejected a new generation of GPU ownership");

  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
}

void TestGpuDirtyBits() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionGpuModified(address + page_size, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "GPU dirty state escaped the requested range");
  // CPU-dirtying the next page does not conflict with the GPU-dirty one.
  tracker.MarkRegionAsCpuModified(address + page_size, page_size);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  Check(!tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "GPU dirty state did not restore write-only tracking");
  // Nor does CPU-dirtying the previous page.
  MarkGpuModified(tracker, address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.UnmarkRegionAsGpuModified(address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestExactDirtyIntervalsSharingTrackerPage() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  RangeSet exact_dirty;
  exact_dirty.Add(address + 64, 16);
  exact_dirty.Add(address + 192, 32);

  ResetProtectionLog();
  MarkGpuModified(tracker, address + 64, 16);
  MarkGpuModified(tracker, address + 192, 32);
  Check(g_protection_calls == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "disjoint byte dirtiness duplicated the page watcher");

  exact_dirty.Subtract(address + 64, 16);
  if (!exact_dirty.Intersects(address, page_size)) {
    tracker.UnmarkRegionAsGpuModified(address, page_size);
  }
  Check(g_protection_calls == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "draining one exact interval prematurely released its shared page");

  exact_dirty.Subtract(address + 192, 32);
  if (!exact_dirty.Intersects(address, page_size)) {
    tracker.UnmarkRegionAsGpuModified(address, page_size);
  }
  Check(g_protection_calls == 2 &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "draining the final exact interval did not release its tracker page");

  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
}

void TestGpuDownloadProtectionMirrors() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(4);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size * 4, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, address + 16, 32);
  MarkGpuModified(tracker, address + page_size * 2 + 16, 32);

  std::vector<std::pair<uint64_t, uint64_t>> visited;
  ResetProtectionLog();
  tracker.ForEachDownloadRange<false>(
      address, page_size * 3,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        visited.push_back({range_address, range_size});
      });
  Check(visited.size() == 2 && visited[0].first == address &&
            visited[0].second == page_size &&
            visited[1].first == address + page_size * 2 &&
            visited[1].second == page_size && g_protection_calls == 0 &&
            tracker.IsRegionGpuModified(address, page_size * 3),
        "non-clearing download changed protection or lost sparse ranges");

  visited.clear();
  bool protected_during_download = false;
  tracker.ForEachDownloadRange<true>(
      address + 16, 32,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        protected_during_download = Protection(memory) == PAGE_NOACCESS;
        visited.push_back({range_address, range_size});
      });
  Check(protected_during_download && visited.size() == 1 &&
            visited[0].first == address &&
            visited[0].second == page_size && g_protection_log.size() == 1 &&
            g_protection_log[0].address == address &&
            g_protection_log[0].size == page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            tracker.IsRegionGpuModified(address + page_size * 2, page_size) &&
            Protection(memory) == PAGE_READONLY &&
            Protection(memory + page_size * 2) == PAGE_NOACCESS,
        "partial download did not preserve the CPU/GPU protection mirrors");

  visited.clear();
  ResetProtectionLog();
  tracker.ForEachDownloadRange<true>(
      address + 16, 32,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        visited.push_back({range_address, range_size});
      });
  Check(visited.empty() && g_protection_calls == 0 &&
            tracker.IsRegionGpuModified(address + page_size * 2, page_size),
        "idempotent partial download disturbed another GPU-owned page");

  tracker.UnmarkRegionAsGpuModified(address, page_size * 3);
  Check(!tracker.IsRegionGpuModified(address, page_size * 3) &&
            Protection(memory + page_size * 2) == PAGE_READONLY,
        "broad final unmark did not restore write-only tracking");
  ResetProtectionLog();
  tracker.MarkRegionAsCpuModified(address + 16, 32);
  Check(
      g_protection_log.size() == 1 && g_protection_log[0].address == address &&
          g_protection_log[0].size == page_size &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::ReadWrite &&
          IsWritable(memory) && !IsWritable(memory + page_size),
      "CPU-dirty transition did not release only its write watcher");

  tracker.MarkRegionAsCpuModified(address, page_size * 4);
  Release(memory);
}

void TestCrossRegionUpload() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = AllocateFixedGuestRange(region_size * 2, 0x10000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto boundary = (address + region_size - 1) & ~(region_size - 1);
  for (const bool is_written : {false, true}) {
    TrackerHarness harness;
    auto &tracker = harness.tracker;
    uint32_t ranges = 0;
    tracker.ForEachUploadRange(
        boundary - page_size, page_size * 2, is_written,
        [&](uint64_t start, uint64_t size) noexcept {
          Check(start == boundary - page_size + ranges * page_size &&
                    size == page_size,
                "cold upload did not visit both region boundaries exactly");
          ranges++;
        },
        [&]() noexcept {
          Check(ranges == 2 &&
                    Protection(reinterpret_cast<void *>(boundary - page_size)) ==
                        PAGE_READONLY &&
                    Protection(reinterpret_cast<void *>(boundary)) == PAGE_READONLY,
                "cold upload completed before clearing and protecting both regions");
        });
    for (const auto page : {boundary - page_size, boundary}) {
      Check(!tracker.IsRegionCpuModified(page, page_size) &&
                tracker.IsRegionGpuModified(page, page_size) == is_written &&
                Protection(reinterpret_cast<void *>(page)) ==
                    (is_written ? PAGE_NOACCESS : PAGE_READONLY),
            "cross-region upload did not preserve final ownership and protection");
    }
    Check(IsWritable(reinterpret_cast<void *>(boundary - 2 * page_size)) &&
              IsWritable(reinterpret_cast<void *>(boundary + page_size)),
          "cross-region upload changed neighboring pages");
    tracker.UnmarkRegionAsGpuModified(boundary - page_size, 2 * page_size);
    tracker.MarkRegionAsCpuModified(address, region_size * 2);
  }
  Release(memory);
}

void TestConcurrentColdUploads() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(region_size * 2, region_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  std::counting_semaphore<2> start{0};
  std::counting_semaphore<2> upload_entered{0};
  std::counting_semaphore<2> finish_upload{0};
  std::vector<std::jthread> workers;
  for (const auto page : {address, address + region_size}) {
    workers.emplace_back([&, page] {
      start.acquire();
      uint32_t ranges = 0;
      tracker.ForEachUploadRange(
          page, page_size, true,
          [&](uint64_t upload_address, uint64_t upload_size) noexcept {
            Check(upload_address == page && upload_size == page_size,
                  "concurrent cold upload lost its dirty page");
            ranges++;
          },
          [&]() noexcept {
            Check(ranges == 1, "concurrent cold upload skipped its dirty page");
            upload_entered.release();
            finish_upload.acquire();
          });
    });
  }
  start.release(2);
  const bool first_entered = upload_entered.try_acquire_for(std::chrono::seconds(5));
  const bool second_entered = upload_entered.try_acquire_for(std::chrono::seconds(5));
  finish_upload.release(2);
  for (auto &worker : workers) {
    worker.join();
  }
  Check(first_entered && second_entered,
        "cold writable uploads serialized disjoint regions");
  for (const auto page : {address, address + region_size}) {
    Check(!tracker.IsRegionCpuModified(page, page_size) &&
              tracker.IsRegionGpuModified(page, page_size) &&
              Protection(reinterpret_cast<void *>(page)) == PAGE_NOACCESS,
          "concurrent cold upload did not retain GPU ownership");
    tracker.UnmarkRegionAsGpuModified(page, page_size);
  }
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

// Runs probe on a thread while an upload of the page at address is parked in
// its callback, holding that region's lock, and returns whether the probe
// finished within 5 s.
template <typename Probe>
bool RunDuringParkedUpload(MemoryTracker &tracker, uint64_t address,
                           Probe &&probe) {
  std::binary_semaphore upload_entered{0};
  std::binary_semaphore finish_upload{0};
  std::binary_semaphore probe_finished{0};
  std::jthread uploader([&] {
    tracker.ForEachUploadRange(
        address, Libs::Graphics::TRACKER_PAGE_SIZE, true,
        [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          upload_entered.release();
          finish_upload.acquire();
        });
  });
  upload_entered.acquire();
  std::jthread worker([&] {
    probe();
    probe_finished.release();
  });
  const bool finished = probe_finished.try_acquire_for(std::chrono::seconds(5));
  finish_upload.release();
  uploader.join();
  worker.join();
  return finished;
}

void TestUploadDoesNotSerializeDisjointRegion() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto second_region =
      (allocation_base & ~(region_size - 1)) + region_size;
  Check(second_region + page_size <= allocation_base + region_size * 2,
        "test allocation does not span two tracker regions");

  // Publish both managers before the concurrent section so this test measures
  // tracker access serialization rather than manager allocation.
  Check(tracker.IsRegionCpuModified(allocation_base, page_size) &&
            tracker.IsRegionCpuModified(second_region, page_size),
        "disjoint upload setup did not initialize both regions");

  const bool completed_while_upload_blocked =
      RunDuringParkedUpload(tracker, allocation_base, [&] {
        MarkGpuModified(tracker, second_region, page_size);
      });
  const bool second_marked =
      tracker.IsRegionGpuModified(second_region, page_size);

  tracker.UnmarkRegionAsGpuModified(allocation_base, page_size);
  tracker.UnmarkRegionAsGpuModified(second_region, page_size);
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
  Check(completed_while_upload_blocked && second_marked,
        "upload callback serialized an unrelated tracker region");
}

void TestQueriesSkipRegionLock() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  bool cpu_modified = true;
  bool gpu_modified = true;
  // The upload holds the region lock until its writes are marked.
  const bool completed_while_upload_blocked =
      RunDuringParkedUpload(tracker, address, [&] {
        cpu_modified = tracker.IsRegionCpuModified(address, page_size);
        gpu_modified = tracker.IsRegionGpuModified(address, page_size);
        tracker.ForEachUploadRange(
            address, page_size, false, [](uint64_t, uint64_t) noexcept {},
            []() noexcept {});
      });

  const bool marked = tracker.IsRegionGpuModified(address, page_size);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
  Check(completed_while_upload_blocked && !cpu_modified && !gpu_modified &&
            marked,
        "dirty queries or a clean read-only upload waited for the region lock");
}

void TestDownloadDoesNotSerializeDisjointRegion() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto second_region =
      (allocation_base & ~(region_size - 1)) + region_size;
  Check(second_region + page_size <= allocation_base + region_size * 2,
        "test allocation does not span two tracker regions");

  tracker.ForEachUploadRange(
      allocation_base, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  tracker.ForEachUploadRange(
      second_region, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});

  std::binary_semaphore download_entered{0};
  std::binary_semaphore finish_download{0};
  std::binary_semaphore mutation_finished{0};
  std::jthread downloader([&] {
    tracker.ForEachDownloadRange<false>(
        allocation_base, second_region + page_size - allocation_base,
        [&](uint64_t address, uint64_t) noexcept {
          if (address == allocation_base) {
            download_entered.release();
            finish_download.acquire();
          }
        });
  });
  download_entered.acquire();
  std::jthread mutation([&] {
    MarkGpuModified(tracker, second_region, page_size);
    mutation_finished.release();
  });

  const bool completed_while_download_blocked =
      mutation_finished.try_acquire_for(std::chrono::seconds(5));
  finish_download.release();
  downloader.join();
  mutation.join();

  const bool both_gpu_owned =
      tracker.IsRegionGpuModified(allocation_base, page_size) &&
      tracker.IsRegionGpuModified(second_region, page_size);
  tracker.UnmarkRegionAsGpuModified(allocation_base, page_size);
  tracker.UnmarkRegionAsGpuModified(second_region, page_size);
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
  Check(completed_while_download_blocked && both_gpu_owned,
        "download callback serialized an unrelated tracker region");
}

void TestGpuUnmarkUsesRegionMask() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size + page_size <=
            allocation_base + region_size * 2,
        "test allocation does not span two complete tracker regions");

  const auto sparse_begin = region_base + page_size;
  tracker.ForEachUploadRange(
      sparse_begin, page_size * 3, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, sparse_begin, page_size);
  MarkGpuModified(tracker, sparse_begin + page_size * 2, page_size);
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(sparse_begin, page_size * 3);
  Check(
      g_protection_calls == 1 && g_protection_log.size() == 1 &&
          g_protection_log[0].address == sparse_begin &&
          g_protection_log[0].size == page_size * 3 &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
          !tracker.IsRegionGpuModified(sparse_begin, page_size * 3) &&
          Protection(reinterpret_cast<void *>(sparse_begin)) == PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(sparse_begin + page_size)) ==
              PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(sparse_begin + page_size * 2)) ==
              PAGE_READONLY,
      "GPU unmark did not coalesce a sparse 4 MiB region mask");
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(sparse_begin, page_size * 3);
  Check(g_protection_calls == 0,
        "idempotent GPU unmark performed a protection call");

  const auto boundary = region_base + region_size;
  const auto cross_begin = boundary - page_size;
  tracker.ForEachUploadRange(
      cross_begin, page_size * 2, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, cross_begin, page_size * 2);
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(cross_begin, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_log.size() == 2 &&
            g_protection_log[0].address == cross_begin &&
            g_protection_log[0].size == page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            g_protection_log[1].address == boundary &&
            g_protection_log[1].size == page_size &&
            g_protection_log[1].mode == Common::VirtualMemory::Mode::Read &&
            !tracker.IsRegionGpuModified(cross_begin, page_size * 2),
        "cross-region GPU unmark did not use one update per 4 MiB region");

  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
}

void TestFullRegionGpuUnmarkBatching() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracker region");

  tracker.ForEachUploadRange(
      region_base, region_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, region_base, region_size);
  Check(tracker.IsRegionGpuModified(region_base, region_size) &&
            Protection(reinterpret_cast<void *>(region_base)) ==
                PAGE_NOACCESS &&
            Protection(reinterpret_cast<void *>(region_base + region_size -
                                                page_size)) == PAGE_NOACCESS,
        "full-region setup did not establish GPU read protection");

  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(region_base, region_size);
  Check(
      g_protection_log.size() == 1 &&
          g_protection_log[0].address == region_base &&
          g_protection_log[0].size == region_size &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
          !tracker.IsRegionGpuModified(region_base, region_size) &&
          Protection(reinterpret_cast<void *>(region_base)) == PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(region_base + region_size -
                                              page_size)) == PAGE_READONLY,
      "full-region GPU unmark did not use one exact 4 MiB protection request");

  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
}

[[noreturn]] void RunDeathCase(const char *name) {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);
  if (std::strcmp(name, "gpu-dirty-explicit-cpu") == 0) {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        []() noexcept {});
    tracker.MarkRegionAsCpuModified(address, page_size);
  } else if (std::strcmp(name, "reentrant-upload") == 0) {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          tracker.MarkRegionAsCpuModified(address, page_size);
        });
  } else if (std::strcmp(name, "recursive-tracking-lock") == 0) {
    Libs::Graphics::TrackingSpinLock lock;
    lock.lock();
    lock.lock();
  } else if (std::strcmp(name, "non-owner-tracking-unlock") == 0) {
    Libs::Graphics::TrackingSpinLock lock;
    lock.lock();
    std::thread worker([&] { lock.unlock(); });
    worker.join();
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
        "MemoryTracker death test timed out");
  DWORD exit_code = 0;
  Check(
      GetExitCodeProcess(process.hProcess, &exit_code) != 0 &&
          (exit_code == 321 || exit_code == EXCEPTION_NONCONTINUABLE_EXCEPTION),
      "MemoryTracker death path used the wrong exit");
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
    ::execl(path.data(), "MemoryTrackerTests", "--death", name, nullptr);
#else
    ::execl("/proc/self/exe", "MemoryTrackerTests", "--death", name, nullptr);
#endif
    std::_Exit(0x7e);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  const bool fatal_exit =
      WIFEXITED(status) && WEXITSTATUS(status) == (321 & 0xff);
  Check(fatal_exit || WIFSIGNALED(status),
        "MemoryTracker death path used the wrong exit");
#endif
}

// --- Package W3 (2026-12-24): MemoryTracker::ForEachUploadRangeBatched
// (KYTY_BDA_PROTECT_BATCH) against one ForEachUploadRange per piece. ---

struct UploadRun {
  size_t index;
  uint64_t offset;
  uint64_t bytes;
  bool operator==(const UploadRun &) const = default;
};

void TestBatchedUploadCallCount() {
  using Libs::Graphics::UploadPart;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = AllocateFixedGuestRange(region_size * 2, 0x10000000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  Check(address % region_size == 0, "test range is not region aligned");
  const auto boundary = address + region_size;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  // Three pieces: two adjacent ones in the first region, and one that the
  // caller cut at the region boundary (two parts).
  const std::vector<UploadPart> parts{
      {address + 4 * page_size, 4 * page_size, 1},
      {address + 8 * page_size, 4 * page_size, 1},
      {boundary - 2 * page_size, 2 * page_size, 1},
      {boundary, 2 * page_size, 1},
  };
  std::vector<UploadRun> runs;
  Libs::Graphics::WatchBatchReport report;
  ResetProtectionLog();
  const auto passes = tracker.ForEachUploadRangeBatched(
      parts, Libs::Graphics::WatchBatchOptions{.max_gap = 0, .verify = true},
      &report, [&](size_t index, uint64_t start, uint64_t bytes) noexcept {
        runs.push_back({index, start - address, bytes});
      });
  const std::vector<UploadRun> expected{
      {0, 4 * page_size, 4 * page_size},
      {1, 8 * page_size, 4 * page_size},
      {2, region_size - 2 * page_size, 2 * page_size},
      {3, region_size, 2 * page_size},
  };
  Check(passes == 2 && runs == expected,
        "batched upload did not give the per-piece ranges in order");
  // Per piece: four calls. Batched: the adjacent pieces share one, the region
  // boundary still splits.
  Check(report.mismatch[0] == 0 && report.verified && report.piece_calls == 4 &&
            report.calls == 3 && g_protection_calls == 3,
        "batched upload did not make three protection calls for four pieces");
  Check(g_protection_log[0].address == address + 4 * page_size &&
            g_protection_log[0].size == 8 * page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read,
        "adjacent pieces were not protected with one call");
  for (const auto &part : parts) {
    Check(!tracker.IsRegionCpuModified(part.vaddr, part.size) &&
              Protection(reinterpret_cast<void *>(part.vaddr)) == PAGE_READONLY,
          "batched upload did not clear CPU dirty state and arm protection");
  }
  Check(IsWritable(memory + 3 * page_size) && IsWritable(memory + 12 * page_size) &&
            tracker.IsRegionCpuModified(address + 12 * page_size, page_size),
        "batched upload changed neighboring pages");
  // A write after the pass faults; its handler makes the page CPU-dirty and
  // writable again, and the next pass takes exactly that page.
  tracker.InvalidateRegion(address + 9 * page_size + 8, 1, []() {});
  Check(IsWritable(memory + 9 * page_size) &&
            tracker.IsRegionCpuModified(address + 9 * page_size, page_size),
        "a write after the batched pass did not release its page");
  runs.clear();
  report = {};
  ResetProtectionLog();
  (void)tracker.ForEachUploadRangeBatched(
      parts, Libs::Graphics::WatchBatchOptions{.max_gap = 0, .verify = true},
      &report, [&](size_t index, uint64_t start, uint64_t bytes) noexcept {
        runs.push_back({index, start - address, bytes});
      });
  Check(runs == std::vector<UploadRun>{{1, 9 * page_size, page_size}} &&
            report.mismatch[0] == 0 && g_protection_calls == 1 &&
            Protection(memory + 9 * page_size) == PAGE_READONLY,
        "the next batched pass did not take the rewritten page alone");
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

// What the per-range walk of the base does for a written binding of a CPU-dirty
// page (package W3, a finding, not a change): how many protection calls, and
// to which modes. Printed, not required.
void ReportWrittenUploadProtections() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = AllocateFixedGuestRange(region_size, 0x10000000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  const auto modes = [] {
    std::string text;
    for (const auto &call : g_protection_log) {
      text += call.mode == Common::VirtualMemory::Mode::Read        ? " read-only"
              : call.mode == Common::VirtualMemory::Mode::NoAccess ? " no-access"
                                                                   : " read-write";
    }
    return text;
  };
  // The page is CPU-dirty (a new region is).
  ResetProtectionLog();
  tracker.ForEachUploadRange(
      address + 4 * page_size, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  std::printf("MemoryTrackerTests: written binding of one CPU-dirty page: %llu "
              "protection calls:%s\n",
              static_cast<unsigned long long>(g_protection_calls), modes().c_str());
  // The same page again: GPU-dirty now, nothing to upload.
  ResetProtectionLog();
  tracker.ForEachUploadRange(
      address + 4 * page_size, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  std::printf("MemoryTrackerTests: written binding of the same page again: %llu "
              "protection calls:%s\n",
              static_cast<unsigned long long>(g_protection_calls), modes().c_str());
  // A read binding of a CPU-dirty page, for comparison.
  ResetProtectionLog();
  tracker.ForEachUploadRange(
      address + 8 * page_size, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  std::printf("MemoryTrackerTests: read binding of one CPU-dirty page: %llu "
              "protection calls:%s\n",
              static_cast<unsigned long long>(g_protection_calls), modes().c_str());
  tracker.UnmarkRegionAsGpuModified(address + 4 * page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, region_size);
  Release(memory);
}

// The mask the page manager gets must be exactly the dirty bits cleared.
// - A page between two pieces whose bit is not cleared stays writable: the
//   call does not go across it, and a store to it neither faults nor is lost.
// - The same page clean (read-only): the two pieces share one call, the page
//   stays read-only and its next write faults.
// - Negative control of the verify mode: a mask with one page too many or one
//   too few is reported.
void TestBatchedUploadMaskIsTheBitsCleared() {
  using Libs::Graphics::UploadPart;
  using Libs::Graphics::WatchBatchOptions;
  using Libs::Graphics::WatchBatchReport;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = AllocateFixedGuestRange(region_size, 0x10000000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  const auto page = [&](size_t index) { return address + index * page_size; };
  const std::vector<UploadPart> parts{{page(4), 2 * page_size, 1},
                                      {page(7), 2 * page_size, 1}};
  const auto run = [&](const WatchBatchOptions &options, WatchBatchReport &report) {
    report = {};
    ResetProtectionLog();
    (void)tracker.ForEachUploadRangeBatched(
        parts, options, &report, [](size_t, uint64_t, uint64_t) noexcept {});
  };
  WatchBatchReport report;

  // Page 6 is CPU-dirty and in no piece.
  run({.max_gap = UINT32_MAX, .verify = true}, report);
  Check(report.mismatch[0] == 0 && report.calls == 2 && report.merged == 0 &&
            g_protection_calls == 2,
        "a writable page between two pieces did not split the call");
  Check(tracker.IsRegionCpuModified(page(6), page_size) && IsWritable(memory + 6 * page_size) &&
            !harness.page_manager.IsWatched(page(6)),
        "a page whose dirty bit was not cleared did not stay writable");
  memory[6 * page_size + 8] = 0x5a; // No fault: the page is writable.
  std::vector<UploadRun> runs;
  tracker.ForEachUploadRange(
      page(6), page_size, false,
      [&](uint64_t start, uint64_t bytes) noexcept { runs.push_back({0, start - address, bytes}); },
      []() noexcept {});
  Check(runs == std::vector<UploadRun>{{0, 6 * page_size, page_size}} &&
            memory[6 * page_size + 8] == 0x5a,
        "the store to the page left dirty was lost");

  // Page 6 is now clean and read-only: the pieces around it share one call.
  tracker.MarkRegionAsCpuModified(page(4), 2 * page_size);
  tracker.MarkRegionAsCpuModified(page(7), 2 * page_size);
  run({.max_gap = 1, .verify = true}, report);
  Check(report.mismatch[0] == 0 && report.calls == 1 && report.merged == 1 &&
            g_protection_calls == 1 && g_protection_log[0].address == page(4) &&
            g_protection_log[0].size == 5 * page_size,
        "a read-only page between two pieces was not bridged");
  Check(!tracker.IsRegionCpuModified(page(6), page_size) &&
            Protection(memory + 6 * page_size) == PAGE_READONLY &&
            harness.page_manager.IsWatched(page(6)),
        "the bridged page did not stay clean and read-only");
  tracker.InvalidateRegion(page(6) + 8, 1, []() {});
  Check(tracker.IsRegionCpuModified(page(6), page_size) && IsWritable(memory + 6 * page_size),
        "the fault handler did not release the bridged page");

  // One page too many: page 5 is taken, page 4 is clean and gets a second
  // watcher. Without the check its later write would fault for ever.
  tracker.MarkRegionAsCpuModified(page(5), page_size);
  run({.max_gap = 0, .verify = true, .inject = 1}, report);
  Check(report.injected == 1 &&
            std::strstr(report.mismatch, "the pages protected are not the pages whose "
                                         "dirty bit was cleared") != nullptr,
        "verify did not report a mask with one page too many");
  std::printf("MemoryTrackerTests: injected (one page too many): %s\n", report.mismatch);
  harness.page_manager.UpdatePageWatchers<false>(page(4), page_size);

  // One page too few: page 5's bit is cleared and the page stays writable.
  // Without the check its later writes would be lost.
  tracker.MarkRegionAsCpuModified(page(5), page_size);
  run({.max_gap = 0, .verify = true, .inject = 2}, report);
  Check(report.injected == 1 &&
            std::strstr(report.mismatch, "the pages protected are not the pages whose "
                                         "dirty bit was cleared") != nullptr &&
            !tracker.IsRegionCpuModified(page(5), page_size) &&
            IsWritable(memory + 5 * page_size),
        "verify did not report a mask with one page too few");
  std::printf("MemoryTrackerTests: injected (one page too few): %s\n", report.mismatch);
  harness.page_manager.UpdatePageWatchers<true>(page(5), page_size);

  tracker.MarkRegionAsCpuModified(address, region_size);
  Release(memory);
}

// The gap limit seen from the tracker (review S1 of 2026-12-24). Two adjacent
// pieces, the first page of each rewritten; the rest of the first piece is
// clean and read-only. The second piece's page joins the first call only when
// that clean tail is within the limit: before the fix it always did, and one
// call rewrote the whole tail.
void TestBatchedUploadTailGap() {
  using Libs::Graphics::UploadPart;
  using Libs::Graphics::WatchBatchOptions;
  using Libs::Graphics::WatchBatchReport;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr uint32_t limit = 16;
  auto *memory = AllocateFixedGuestRange(region_size, 0x10000000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  const auto page = [&](size_t index) { return address + index * page_size; };
  for (const size_t tail : {16u, 17u, 500u}) {
    const size_t second = 8 + tail + 1;
    const std::vector<UploadPart> parts{{page(8), (tail + 1) * page_size, 1},
                                        {page(second), 8 * page_size, 1}};
    WatchBatchReport report;
    // Everything once: the two pieces touch and are all dirty, one call.
    ResetProtectionLog();
    (void)tracker.ForEachUploadRangeBatched(
        parts, WatchBatchOptions{.max_gap = limit, .verify = true}, &report,
        [](size_t, uint64_t, uint64_t) noexcept {});
    Check(report.mismatch[0] == 0 && report.calls == 1 && report.piece_calls == 2 &&
              g_protection_calls == 1,
          "tail gap: two fully dirty adjacent pieces were not one call");
    tracker.MarkRegionAsCpuModified(page(8), page_size);
    tracker.MarkRegionAsCpuModified(page(second), page_size);
    report = {};
    std::vector<UploadRun> runs;
    ResetProtectionLog();
    (void)tracker.ForEachUploadRangeBatched(
        parts, WatchBatchOptions{.max_gap = limit, .verify = true}, &report,
        [&](size_t index, uint64_t start, uint64_t bytes) noexcept {
          runs.push_back({index, start - address, bytes});
        });
    const bool joined = tail <= limit;
    const std::vector<UploadRun> expected{{0, 8 * page_size, page_size},
                                          {1, second * page_size, page_size}};
    Check(runs == expected, "tail gap: the upload ranges are not the two rewritten pages");
    Check(report.mismatch[0] == 0 && report.verified && report.piece_calls == 2 &&
              report.piece_pages == 2 && report.calls == (joined ? 1u : 2u) &&
              report.pages == (joined ? tail + 2 : 2) && g_protection_calls == report.calls,
          "tail gap: the clean tail of a piece was bridged beyond the gap limit, or "
          "not bridged within it");
    if (!joined) {
      Check(g_protection_log[0].address == page(8) && g_protection_log[0].size == page_size &&
                g_protection_log[1].address == page(second) &&
                g_protection_log[1].size == page_size,
            "tail gap: the two calls are not the two rewritten pages");
    }
    for (size_t index = 8; index < second + 8; index++) {
      Check(!tracker.IsRegionCpuModified(page(index), page_size) &&
                Protection(memory + index * page_size) == PAGE_READONLY,
            "tail gap: a page of the pieces is not clean and read-only");
    }
    tracker.MarkRegionAsCpuModified(address, region_size);
  }
  Release(memory);
}

void TestBatchedUploadEqualsPerRange() {
  using Libs::Graphics::UploadPart;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr size_t region_pages = Libs::Graphics::TRACKER_REGION_PAGES;
  auto *a = AllocateFixedGuestRange(region_size * 2, 0x10000000);
  auto *b = AllocateFixedGuestRange(region_size * 2, 0x20000000);
  const auto base_a = reinterpret_cast<uint64_t>(a);
  const auto base_b = reinterpret_cast<uint64_t>(b);
  Check(base_a % region_size == 0 && base_b % region_size == 0,
        "test ranges are not region aligned");
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  // Everything clean and read-only first.
  for (const auto base : {base_a, base_b}) {
    tracker.ForEachUploadRange(
        base, region_size * 2, false, [](uint64_t, uint64_t) noexcept {},
        []() noexcept {});
  }
  uint32_t seed = 20261224u;
  const auto pick = [&](uint32_t count) {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<size_t>((seed >> 8u) % count);
  };
  uint64_t total_piece = 0;
  uint64_t total_batch = 0;
  constexpr int rounds = 300;
  for (int round = 0; round < rounds; round++) {
    // A window of 128 pages; every third round it straddles the region boundary.
    constexpr size_t window = 128;
    const size_t origin = round % 3 == 2 ? region_pages - 1 - pick(window - 2)
                                         : pick(2 * region_pages - window);
    // Random CPU writes, the same on both ranges.
    std::vector<uint8_t> dirty(2 * region_pages, 0);
    const auto density = 10 + pick(80);
    for (auto index = origin; index < origin + window; index++) {
      if (pick(100) < density) {
        dirty[index] = 1;
        tracker.MarkRegionAsCpuModified(base_a + index * page_size, page_size);
        tracker.MarkRegionAsCpuModified(base_b + index * page_size, page_size);
      }
    }
    // Pieces, cut at the region boundary as BufferCache::CollectBdaParts does.
    std::vector<UploadPart> parts_a;
    std::vector<UploadPart> parts_b;
    uint32_t group = 1;
    for (size_t at = origin; at < origin + window;) {
      at += pick(3) == 0 ? pick(10) : 0;
      if (at >= origin + window) {
        break;
      }
      const size_t last = std::min(origin + window, at + 1 + pick(12));
      group += pick(6) == 0 ? 1 : 0;
      for (auto first = at; first < last;) {
        const auto end = std::min(last, (first / region_pages + 1) * region_pages);
        parts_a.push_back({base_a + first * page_size, (end - first) * page_size, group});
        parts_b.push_back({base_b + first * page_size, (end - first) * page_size, group});
        first = end;
      }
      at = last;
    }
    static constexpr uint32_t gaps[] = {0, 1, 4, 16, UINT32_MAX};
    const auto gap = gaps[pick(5)];

    std::vector<UploadRun> runs_a;
    ResetProtectionLog();
    for (size_t index = 0; index < parts_a.size(); index++) {
      tracker.ForEachUploadRange(
          parts_a[index].vaddr, parts_a[index].size, false,
          [&](uint64_t start, uint64_t bytes) noexcept {
            runs_a.push_back({index, start - base_a, bytes});
          },
          []() noexcept {});
    }
    const auto piece_calls = g_protection_calls;

    std::vector<UploadRun> runs_b;
    Libs::Graphics::WatchBatchReport dry;
    ResetProtectionLog();
    const auto dry_passes = tracker.ForEachUploadRangeBatched(
        parts_b,
        Libs::Graphics::WatchBatchOptions{.max_gap = gap, .replay = true, .dry_run = true},
        &dry, [&](size_t index, uint64_t start, uint64_t bytes) noexcept {
          runs_b.push_back({index, start - base_b, bytes});
        });
    Check(runs_b.empty() && g_protection_calls == 0,
          "random case: the dry run gave an upload range or protected a page");
    Libs::Graphics::WatchBatchReport report;
    ResetProtectionLog();
    const auto passes = tracker.ForEachUploadRangeBatched(
        parts_b, Libs::Graphics::WatchBatchOptions{.max_gap = gap, .verify = true},
        &report, [&](size_t index, uint64_t start, uint64_t bytes) noexcept {
          runs_b.push_back({index, start - base_b, bytes});
        });
    if (report.mismatch[0] != 0) {
      std::fprintf(stderr, "MemoryTrackerTests: round %d: %s\n", round, report.mismatch);
    }
    Check(report.mismatch[0] == 0, "random case: verify reported a difference");
    Check(runs_a == runs_b,
          "random case: the batched walk gave other upload ranges than the "
          "per-piece walk");
    Check(report.piece_calls == piece_calls && report.calls == g_protection_calls &&
              report.calls <= report.piece_calls &&
              report.piece_calls - report.calls == report.merged,
          "random case: wrong number of protection calls");
    // The dry run made before the batched walk counted that walk and changed
    // nothing (checked above through runs, bits and protections being equal).
    Check(dry.calls == report.calls && dry.pages == report.pages &&
              dry.piece_calls == report.piece_calls && dry.merged == report.merged &&
              dry_passes == passes,
          "random case: the dry run counted another walk than the one made");
    // Invariant of the tracker, page by page: CPU-dirty means writable, clean
    // means the next write faults.
    for (auto index = origin; index < origin + window; index++) {
      const auto page_b = base_b + index * page_size;
      Check(tracker.IsRegionCpuModified(page_b, page_size) ==
                    IsWritable(reinterpret_cast<void *>(page_b)) &&
                harness.page_manager.IsWatched(page_b) !=
                    IsWritable(reinterpret_cast<void *>(page_b)),
            "random case: a page is dirty and protected, or clean and writable");
    }
    for (auto index = origin; index < origin + window; index++) {
      const auto page_a = base_a + index * page_size;
      const auto page_b = base_b + index * page_size;
      Check(tracker.IsRegionCpuModified(page_a, page_size) ==
                    tracker.IsRegionCpuModified(page_b, page_size) &&
                Protection(reinterpret_cast<void *>(page_a)) ==
                    Protection(reinterpret_cast<void *>(page_b)),
            "random case: the batched walk left another page state than the "
            "per-piece walk");
    }
    total_piece += piece_calls;
    total_batch += g_protection_calls;
    // Back to clean and read-only everywhere.
    for (const auto base : {base_a, base_b}) {
      tracker.ForEachUploadRange(
          base + origin * page_size, window * page_size, false,
          [](uint64_t, uint64_t) noexcept {}, []() noexcept {});
    }
  }
  Check(total_batch < total_piece, "random cases: nothing was merged");
  std::printf("MemoryTrackerTests: batched upload, %d random cases: %llu "
              "per-piece calls, %llu batched calls\n",
              rounds, static_cast<unsigned long long>(total_piece),
              static_cast<unsigned long long>(total_batch));
  tracker.MarkRegionAsCpuModified(base_a, region_size * 2);
  tracker.MarkRegionAsCpuModified(base_b, region_size * 2);
  Release(a);
  Release(b);
}

void TestFatalPaths() {
  CheckDeathCase("gpu-dirty-explicit-cpu");
#if KYTY_BUILD == KYTY_BUILD_DEBUG
  // Lock ownership diagnostics are compiled only in debug builds.
  for (const char *name : {"reentrant-upload", "recursive-tracking-lock",
                           "non-owner-tracking-unlock"}) {
    CheckDeathCase(name);
  }
#endif
}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
void *g_fault_stack = nullptr;
constexpr size_t FAULT_STACK_SIZE = 64 * 1024;
volatile sig_atomic_t g_stack_faults = 0;

bool HandleStackFault(const Common::HostException::ExceptionInfo &info) {
  using namespace Common::HostException;
  stack_t active_stack{};
  const auto fault_address = reinterpret_cast<uintptr_t>(g_fault_stack) +
                             FAULT_STACK_SIZE - sizeof(uintptr_t);
  if (info.type != ExceptionType::AccessViolation ||
      info.access_violation_type != AccessViolationType::Write ||
      info.access_violation_vaddr != fault_address ||
      ::sigaltstack(nullptr, &active_stack) != 0 ||
      (active_stack.ss_flags & SS_ONSTACK) == 0) {
    std::_Exit(1);
  }
  g_stack_faults = 1;
  return ::mprotect(g_fault_stack, FAULT_STACK_SIZE,
                    PROT_READ | PROT_WRITE) == 0;
}

// A stack write must fault before any signal frame can use the protected stack.
__attribute__((naked)) void WriteProtectedStack(void *) {
  asm volatile("mov %rsp, %rax\n"
               "mov %rdi, %rsp\n"
               "push %rax\n"
               "pop %rsp\n"
               "ret\n");
}

void TestFaultOnProtectedStack() {
  const pid_t pid = ::fork();
  Check(pid >= 0, "stack fault fork failed");
  if (pid == 0) {
    std::thread worker([] {
      Check(Common::HostException::InitializeThreadSignalStack(),
            "initialize thread signal stack failed");
      Check(Common::HostException::InstallHandler(HandleStackFault),
            "install stack fault handler failed");
      g_fault_stack = ::mmap(nullptr, FAULT_STACK_SIZE, PROT_READ,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      Check(g_fault_stack != MAP_FAILED, "allocate protected stack failed");
      WriteProtectedStack(static_cast<char *>(g_fault_stack) + FAULT_STACK_SIZE);
      Check(g_stack_faults == 1, "protected stack write did not resume");
      struct sigaction action{};
      Check(::sigaction(SIGSEGV, nullptr, &action) == 0 &&
                action.sa_handler != SIG_DFL,
            "stack fault reset the process handler");
      Check(::munmap(g_fault_stack, FAULT_STACK_SIZE) == 0,
            "release protected stack failed");
    });
    worker.join();
    std::_Exit(0);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "fault on a protected stack did not recover");
}
#endif


// ---- Fault-ahead (KYTY_FAULT_AHEAD_KB): RegionManager::MarkWriteFault through
// MemoryTracker::InvalidateWriteFault.

using Libs::Graphics::FaultAheadPolicy;
using QueuedRanges = std::vector<std::pair<uint64_t, uint64_t>>;

// A guest write fault at `address` as BufferCache::InvalidateWriteFault takes it. The faulting
// page must not be GPU-dirty unless `flushes` is given.
uint32_t WriteFault(MemoryTracker &tracker, uint64_t address,
                    const FaultAheadPolicy &policy, uint64_t clip_begin,
                    uint64_t clip_end, QueuedRanges *queued = nullptr,
                    uint32_t *flushes = nullptr) {
  return tracker.InvalidateWriteFault(
      address, policy, clip_begin, clip_end,
      [&] {
        Check(flushes != nullptr, "fault-ahead requested an unexpected flush");
        ++*flushes;
      },
      [&](uint64_t begin, uint64_t bytes) noexcept {
        if (queued != nullptr) {
          queued->emplace_back(begin, bytes);
        }
      });
}

// A synchronization of [address, address + size): returns the pages it uploads.
uint64_t UploadPages(MemoryTracker &tracker, uint64_t address, uint64_t size,
                     QueuedRanges *ranges = nullptr) {
  uint64_t pages = 0;
  tracker.ForEachUploadRange(
      address, size, false,
      [&](uint64_t begin, uint64_t bytes) noexcept {
        pages += bytes / Libs::Graphics::TRACKER_PAGE_SIZE;
        if (ranges != nullptr) {
          ranges->emplace_back(begin, bytes);
        }
      },
      []() noexcept {});
  return pages;
}

// Pages [first, last) of the allocation are CPU-dirty and writable, or clean and read-only.
bool PagesAre(MemoryTracker &tracker, uint8_t *memory, uint64_t first,
              uint64_t last, bool dirty) {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  for (auto page = first; page < last; page++) {
    const auto address = reinterpret_cast<uint64_t>(memory) + page * page_size;
    if (tracker.IsRegionCpuModified(address, page_size) != dirty ||
        IsWritable(memory + page * page_size) != dirty) {
      return false;
    }
  }
  return true;
}

void TestFaultAheadWindow() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr uint64_t pages = 64;
  auto *memory = AllocateFixedGuestRange(page_size * pages, 0);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto end = address + page_size * pages;
  Check(UploadPages(tracker, address, page_size * pages) == pages &&
            PagesAre(tracker, memory, 0, pages, false),
        "fault-ahead setup did not upload and protect every page");

  // One fault opens the aligned 32 KiB window with one protection call, and the run is handed
  // to the queue callback before that call.
  ResetProtectionLog();
  QueuedRanges queued;
  const FaultAheadPolicy window8{8, FaultAheadPolicy::Shape::Window};
  Check(WriteFault(tracker, address + 10 * page_size + 123, window8, address, end,
                   &queued) == 7,
        "a fault in a clean window did not mark its seven neighbours");
  Check(g_protection_log.size() == 1 &&
            g_protection_log[0].address == address + 8 * page_size &&
            g_protection_log[0].size == 8 * page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::ReadWrite,
        "the window was not made writable with one protection call");
  Check(queued.size() == 1 && queued[0].first == address + 8 * page_size &&
            queued[0].second == 8 * page_size,
        "the marked run was not handed to the queue callback once");
  Check(PagesAre(tracker, memory, 0, 8, false) &&
            PagesAre(tracker, memory, 8, 16, true) &&
            PagesAre(tracker, memory, 16, pages, false),
        "the window marked pages outside itself or missed pages inside");

  // A second fault in the window finds its page CPU-dirty: nothing changes.
  ResetProtectionLog();
  queued.clear();
  Check(WriteFault(tracker, address + 12 * page_size, window8, address, end, &queued) == 0 &&
            g_protection_calls == 0 && queued.empty(),
        "a fault on a page that is already CPU-dirty changed tracker state");

  // The synchronization uploads the whole run and protects it with one call.
  ResetProtectionLog();
  QueuedRanges uploaded;
  Check(UploadPages(tracker, address, page_size * pages, &uploaded) == 8 &&
            uploaded.size() == 1 && uploaded[0].first == address + 8 * page_size &&
            g_protection_log.size() == 1 &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            g_protection_log[0].size == 8 * page_size &&
            PagesAre(tracker, memory, 0, pages, false),
        "the run marked ahead was not uploaded and protected as one range");

  // An already dirty neighbour ends the run on its side: the pages beyond it would need a
  // second protection call.
  WriteFault(tracker, address + 20 * page_size, {1, FaultAheadPolicy::Shape::Window}, address, end);
  ResetProtectionLog();
  Check(WriteFault(tracker, address + 18 * page_size, window8, address, end) == 3 &&
            g_protection_log.size() == 1 &&
            g_protection_log[0].address == address + 16 * page_size &&
            g_protection_log[0].size == 4 * page_size &&
            PagesAre(tracker, memory, 16, 21, true) &&
            PagesAre(tracker, memory, 21, 24, false),
        "a dirty neighbour did not end the run");

  tracker.MarkRegionAsCpuModified(address, page_size * pages);
  Release(memory);
}

void TestFaultAheadClips() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr uint64_t pages = 32;
  // Pages 0-15 end one tracker region, pages 16-31 begin the next.
  auto *memory = AllocateFixedGuestRange(page_size * pages, region_size - 16 * page_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto end = address + page_size * pages;
  const auto clean = [&] {
    tracker.MarkRegionAsCpuModified(address, page_size * pages);
    Check(UploadPages(tracker, address, page_size * pages) == pages,
          "fault-ahead clip setup did not upload every page");
    ResetProtectionLog();
  };
  const FaultAheadPolicy window8{8, FaultAheadPolicy::Shape::Window};
  const FaultAheadPolicy region_window{
      static_cast<uint32_t>(Libs::Graphics::TRACKER_REGION_PAGES),
      FaultAheadPolicy::Shape::Window};

  // The tracker region ends the window, however large it is.
  clean();
  Check(WriteFault(tracker, address + 15 * page_size, window8, address, end) == 7 &&
            PagesAre(tracker, memory, 8, 16, true) &&
            PagesAre(tracker, memory, 16, pages, false) && g_protection_log.size() == 1,
        "a window crossed the end of its tracker region");
  clean();
  Check(WriteFault(tracker, address + 17 * page_size, region_window, address, end) == 15 &&
            PagesAre(tracker, memory, 0, 16, false) &&
            PagesAre(tracker, memory, 16, pages, true) && g_protection_log.size() == 1,
        "a region-sized window left its tracker region or missed pages of it");

  // The mapping that holds the fault (the clip) ends the window on both sides.
  clean();
  Check(WriteFault(tracker, address + 3 * page_size, window8, address + 2 * page_size,
                   address + 5 * page_size) == 2 &&
            PagesAre(tracker, memory, 0, 2, false) &&
            PagesAre(tracker, memory, 2, 5, true) &&
            PagesAre(tracker, memory, 5, pages, false),
        "a window crossed the ends of the mapping that holds the fault");
  // A clip that ends inside a page does not reach that page.
  clean();
  Check(WriteFault(tracker, address + 3 * page_size, window8, address + 2 * page_size + 1,
                   address + 6 * page_size - 1) == 1 &&
            PagesAre(tracker, memory, 3, 5, true) && PagesAre(tracker, memory, 0, 3, false) &&
            PagesAre(tracker, memory, 5, pages, false),
        "a window took a page the mapping covers only in part");
  // No mapping holds the fault (unmapped since it was tested): the faulting page only.
  clean();
  Check(WriteFault(tracker, address + 3 * page_size, window8, 0, 0) == 0 &&
            PagesAre(tracker, memory, 3, 4, true) && PagesAre(tracker, memory, 0, 3, false) &&
            PagesAre(tracker, memory, 4, pages, false) &&
            WriteFault(tracker, address + 20 * page_size, window8, address + 24 * page_size,
                       end) == 0 &&
            PagesAre(tracker, memory, 20, 21, true) &&
            PagesAre(tracker, memory, 21, pages, false),
        "a fault outside the clip marked more than its own page");

  // A GPU-dirty page ends the run and keeps its protection; a fault on one is flushed as before.
  clean();
  MarkGpuModified(tracker, address + 5 * page_size, page_size);
  ResetProtectionLog();
  uint32_t flushes = 0;
  Check(WriteFault(tracker, address + 2 * page_size, window8, address, end, nullptr,
                   &flushes) == 4 &&
            flushes == 0 && PagesAre(tracker, memory, 0, 5, true) &&
            tracker.IsRegionGpuModified(address + 5 * page_size, page_size) &&
            !tracker.IsRegionCpuModified(address + 5 * page_size, page_size) &&
            Protection(memory + 5 * page_size) == PAGE_NOACCESS &&
            PagesAre(tracker, memory, 6, 8, false) && g_protection_log.size() == 1,
        "a GPU-dirty page did not end the run, or lost its state");
  QueuedRanges queued;
  Check(WriteFault(tracker, address + 5 * page_size, window8, address, end, &queued,
                   &flushes) == 0 &&
            flushes == 1 && queued.empty() &&
            tracker.IsRegionGpuModified(address + 5 * page_size, page_size) &&
            PagesAre(tracker, memory, 6, 8, false),
        "a fault on a GPU-dirty page was not handed to the flush alone");
  tracker.ForEachDownloadRange<true>(address + 5 * page_size, page_size,
                                     [](uint64_t, uint64_t) noexcept {});

  // A page another client watches (the texture cache, the image heap) ends the run: it would
  // stay protected and fault anyway. So does a page with an access watcher.
  clean();
  harness.page_manager.UpdatePageWatchers<true, false>(address + 5 * page_size, page_size);
  harness.page_manager.UpdatePageWatchers<true, true>(address + 1 * page_size, page_size);
  ResetProtectionLog();
  Check(WriteFault(tracker, address + 3 * page_size, window8, address, end) == 2 &&
            PagesAre(tracker, memory, 2, 5, true) &&
            !tracker.IsRegionCpuModified(address + 5 * page_size, page_size) &&
            Protection(memory + 5 * page_size) == PAGE_READONLY &&
            !tracker.IsRegionCpuModified(address + 1 * page_size, page_size) &&
            Protection(memory + 1 * page_size) == PAGE_NOACCESS &&
            PagesAre(tracker, memory, 6, 8, false) && PagesAre(tracker, memory, 0, 1, false) &&
            g_protection_log.size() == 1,
        "a page with another watcher did not end the run");
  // A fault on the page with the second watcher marks that page alone, as without fault-ahead:
  // it stays protected for the other client, whose own handler follows.
  ResetProtectionLog();
  Check(WriteFault(tracker, address + 5 * page_size, window8, address, end) == 0 &&
            tracker.IsRegionCpuModified(address + 5 * page_size, page_size) &&
            Protection(memory + 5 * page_size) == PAGE_READONLY &&
            PagesAre(tracker, memory, 6, 8, false) && g_protection_calls == 0,
        "a fault on a page with a second watcher marked ahead");
  harness.page_manager.UpdatePageWatchers<false, false>(address + 5 * page_size, page_size);
  harness.page_manager.UpdatePageWatchers<false, true>(address + 1 * page_size, page_size);

  tracker.MarkRegionAsCpuModified(address, page_size * pages);
  Release(memory);
}

void TestFaultAheadShapes() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr uint64_t pages = 32;
  auto *memory = AllocateFixedGuestRange(page_size * pages, 0);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto end = address + page_size * pages;
  const auto sync = [&] { return UploadPages(tracker, address, page_size * pages); };
  Check(sync() == pages, "fault-ahead shape setup did not upload every page");

  // Below: only a fault right above a dirty page opens a window, forward from the faulting page.
  const FaultAheadPolicy below4{4, FaultAheadPolicy::Shape::Below};
  Check(WriteFault(tracker, address + 9 * page_size, below4, address, end) == 0 &&
            PagesAre(tracker, memory, 9, 10, true) && PagesAre(tracker, memory, 10, 16, false),
        "a first fault opened a window with the sequential shape");
  ResetProtectionLog();
  Check(WriteFault(tracker, address + 10 * page_size, below4, address, end) == 3 &&
            PagesAre(tracker, memory, 9, 14, true) && PagesAre(tracker, memory, 14, 16, false) &&
            PagesAre(tracker, memory, 0, 9, false) && g_protection_log.size() == 1,
        "a fault above a dirty page did not open the forward window");
  Check(sync() == 5, "the sequential window was not uploaded");

  // Run: a neighbour joins only while it has faulted itself in one of its last RUN_CREDIT uploads.
  const FaultAheadPolicy run8{8, FaultAheadPolicy::Shape::Run};
  for (const uint64_t page : {16, 17, 18}) {
    Check(WriteFault(tracker, address + page * page_size, run8, address, end) == 0,
          "a page without history joined a run");
  }
  Check(sync() == 3, "the first faults of the run were not uploaded");
  for (uint32_t upload = 1; upload <= FaultAheadPolicy::RUN_CREDIT; upload++) {
    ResetProtectionLog();
    Check(WriteFault(tracker, address + 17 * page_size, run8, address, end) == 2 &&
              PagesAre(tracker, memory, 16, 19, true) &&
              PagesAre(tracker, memory, 19, 24, false) && g_protection_log.size() == 1,
          "pages that were dirty together did not join the run");
    Check(sync() == 3, "the run was not uploaded");
  }
  // Pages 16 and 18 were uploaded RUN_CREDIT times without a fault of their own: they must fault
  // again before they join.
  Check(WriteFault(tracker, address + 17 * page_size, run8, address, end) == 0 &&
            PagesAre(tracker, memory, 17, 18, true) &&
            PagesAre(tracker, memory, 16, 17, false) && PagesAre(tracker, memory, 18, 19, false),
        "a page that stopped faulting stayed in the run");
  Check(WriteFault(tracker, address + 18 * page_size, run8, address, end) == 0 && sync() == 2,
        "a page of an ended run did not fault alone");
  Check(WriteFault(tracker, address + 17 * page_size, run8, address, end) == 1 &&
            PagesAre(tracker, memory, 17, 19, true) && PagesAre(tracker, memory, 16, 17, false),
        "a page that faulted again did not rejoin the run");

  tracker.MarkRegionAsCpuModified(address, page_size * pages);
  Release(memory);
}

// A guest that writes random bytes: every write to a page that is not writable takes the fault
// path first, as the exception handler would. After every fault no page may be writable without
// being CPU-dirty and queued; after every synchronization the uploaded copy must equal the
// guest's memory. Returns the faults taken.
uint64_t RunFaultAheadPattern(const FaultAheadPolicy &policy, uint32_t seed, bool use_base,
                              std::vector<ProtectionCall> *protection = nullptr,
                              std::vector<bool> *dirty_trace = nullptr) {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr uint64_t pages = 96;
  // Across a tracker region boundary (at a 64 KiB allocation boundary of the host); the
  // "mapping" leaves out the first and the last four pages.
  auto *memory = AllocateFixedGuestRange(page_size * pages, region_size - 48 * page_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto map_begin = address + 4 * page_size;
  const auto map_end = address + (pages - 4) * page_size;
  std::vector<uint8_t> uploaded(page_size * pages);
  std::vector<bool> queued(pages, true); // Mapping a range queues all of it.
  uint32_t state = seed;
  const auto random = [&] {
    state = state * 1664525u + 1013904223u;
    return state >> 8u;
  };
  const auto sync = [&] {
    // BDA synchronization: the queued pages of the mapping, then everything else a binding
    // would upload (the whole allocation), so the copy is complete.
    tracker.ForEachUploadRange(
        address, page_size * pages, false,
        [&](uint64_t begin, uint64_t bytes) noexcept {
          std::memcpy(uploaded.data() + (begin - address), reinterpret_cast<void *>(begin), bytes);
          for (auto page = (begin - address) / page_size;
               page < (begin + bytes - address) / page_size; page++) {
            Check(queued[page] || page < 4 || page >= pages - 4,
                  "a page of the mapping was CPU-dirty without being queued");
          }
        },
        []() noexcept {});
    std::fill(queued.begin(), queued.end(), false);
    Check(std::memcmp(uploaded.data(), memory, uploaded.size()) == 0,
          "after a synchronization the uploaded bytes differ from guest memory");
    for (uint64_t page = 0; page < pages; page++) {
      Check(!IsWritable(memory + page * page_size), "a page stayed writable after its upload");
    }
  };
  for (uint64_t page = 0; page < pages; page++) {
    std::memset(memory + page * page_size, static_cast<int>(page), page_size);
  }
  sync();
  ResetProtectionLog();
  uint64_t faults = 0;
  for (uint32_t step = 0; step < 3000; step++) {
    // Mostly short sequential fills (the game's pattern), some scattered single writes.
    const auto first = 4 + random() % (pages - 8);
    const auto count = random() % 4 == 0 ? 1 : 1 + random() % 12;
    for (uint64_t page = first; page < std::min<uint64_t>(first + count, pages - 4); page++) {
      auto *target = memory + page * page_size + random() % page_size;
      if (!IsWritable(target)) {
        faults++;
        const auto fault = reinterpret_cast<uint64_t>(target);
        if (use_base) {
          tracker.InvalidateRegion(fault, 1, [] { Check(false, "unexpected flush"); });
          queued[page] = true;
        } else {
          QueuedRanges ahead;
          WriteFault(tracker, fault, policy, map_begin, map_end, &ahead);
          queued[page] = true;
          for (const auto &[begin, bytes] : ahead) {
            Check(begin >= map_begin && begin + bytes <= map_end,
                  "a run marked ahead left the mapping");
            for (auto index = (begin - address) / page_size;
                 index < (begin + bytes - address) / page_size; index++) {
              queued[index] = true;
            }
          }
        }
        Check(IsWritable(target), "the faulting page did not become writable");
        for (uint64_t index = 0; index < pages; index++) {
          if (IsWritable(memory + index * page_size)) {
            Check(tracker.IsRegionCpuModified(address + index * page_size, page_size) &&
                      queued[index],
                  "a page is writable without being CPU-dirty and queued");
          }
        }
      }
      *target = static_cast<uint8_t>(random());
    }
    if (random() % 5 == 0) {
      sync();
    }
    if (dirty_trace != nullptr) {
      for (uint64_t page = 0; page < pages; page++) {
        dirty_trace->push_back(tracker.IsRegionCpuModified(address + page * page_size, page_size));
      }
    }
  }
  sync();
  if (protection != nullptr) {
    *protection = g_protection_log;
  }
  tracker.MarkRegionAsCpuModified(address, page_size * pages);
  Release(memory);
  return faults;
}

void TestFaultAheadRandomWrites() {
  // A window of one page is the old fault path: the same protection calls in the same order and
  // the same dirty pages after every step as InvalidateRegion gives.
  std::vector<ProtectionCall> base_calls;
  std::vector<ProtectionCall> off_calls;
  std::vector<bool> base_dirty;
  std::vector<bool> off_dirty;
  const auto base_faults = RunFaultAheadPattern({}, 12345, true, &base_calls, &base_dirty);
  const auto off_faults = RunFaultAheadPattern({1, FaultAheadPolicy::Shape::Window}, 12345, false,
                                               &off_calls, &off_dirty);
  Check(base_faults == off_faults && base_dirty == off_dirty &&
            base_calls.size() == off_calls.size(),
        "a one-page window changed the faults or the dirty pages of the old path");
  for (size_t i = 0; i < base_calls.size(); i++) {
    Check(base_calls[i].size == off_calls[i].size && base_calls[i].mode == off_calls[i].mode &&
              (base_calls[i].address & (Libs::Graphics::TRACKER_REGION_SIZE - 1)) ==
                  (off_calls[i].address & (Libs::Graphics::TRACKER_REGION_SIZE - 1)),
          "a one-page window changed the protection calls of the old path");
  }
  // Every shape and several window sizes keep the uploaded copy equal to guest memory, and take
  // fewer faults than the old path for the same writes.
  for (const auto shape : {FaultAheadPolicy::Shape::Window, FaultAheadPolicy::Shape::Run,
                           FaultAheadPolicy::Shape::Below}) {
    for (const uint32_t window : {2u, 8u, 64u, 1024u}) {
      const auto faults = RunFaultAheadPattern({window, shape}, 12345, false);
      Check(faults <= base_faults, "fault-ahead took more faults than the old path");
      if (shape == FaultAheadPolicy::Shape::Window && window >= 8) {
        Check(faults * 2 < base_faults, "an aligned window did not halve the faults of fills");
      }
    }
  }
}

} // namespace

namespace Libs::LibKernel::Memory {

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size,
                            Common::VirtualMemory::Mode mode) {
  return ProtectAddressSpace(vaddr, size, mode);
}

uint32_t CountGuestHostMappings(uint64_t, uint64_t) { return 1; }

} // namespace Libs::LibKernel::Memory

int main(int argc, char **argv) {
  if (argc == 3 && std::strcmp(argv[1], "--death") == 0) {
    RunDeathCase(argv[2]);
  }
  if (argc == 2 && std::strcmp(argv[1], "--benchmark-clean-upload") == 0) {
    BenchmarkCleanUploads();
    return 0;
  }
  TestGuestRange();
  TestRangeSet();
  TestQueriesDoNotRequireMappedOwnership();
  TestConcurrentRegionPublication();
  TestCpuDirtyUpload();
  TestCleanUploadPreservesOwnership();
  TestRangeInvalidation();
  TestGpuReacquisitionAfterInvalidation();
  TestGpuDirtyBits();
  TestExactDirtyIntervalsSharingTrackerPage();
  TestGpuDownloadProtectionMirrors();
  TestCrossRegionUpload();
  TestConcurrentColdUploads();
  TestUploadDoesNotSerializeDisjointRegion();
  TestQueriesSkipRegionLock();
  TestDownloadDoesNotSerializeDisjointRegion();
  TestGpuUnmarkUsesRegionMask();
  TestFullRegionGpuUnmarkBatching();
  TestFaultAheadWindow();
  TestFaultAheadClips();
  TestFaultAheadShapes();
  TestFaultAheadRandomWrites();
  TestBatchedUploadCallCount();
  ReportWrittenUploadProtections();
  TestBatchedUploadMaskIsTheBitsCleared();
  TestBatchedUploadTailGap();
  TestBatchedUploadEqualsPerRange();
  TestFatalPaths();
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
  TestFaultOnProtectedStack();
#endif
  std::puts("MemoryTrackerTests: all cases passed");
  return 0;
}
