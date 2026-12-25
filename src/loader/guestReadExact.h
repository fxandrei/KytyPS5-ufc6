#ifndef KYTY_LOADER_GUEST_READ_EXACT_H_
#define KYTY_LOADER_GUEST_READ_EXACT_H_

#include <cstdint>

// KYTY_GUEST_READ_EXACT (kernel/memory.h): the read fault of a GPU-written page, answered for
// exactly the bytes the faulting instruction loads.
namespace Loader::GuestReadExact {

// `native_context`: the saved context of the faulting thread; `fault_vaddr`: the address the
// host reported; `fault_rip`: the faulting instruction. True: the load is complete in the
// context and execution resumes behind it. False: nothing changed, take the unchanged path.
[[nodiscard]] bool TryServe(void* native_context, uint64_t fault_vaddr, uint64_t fault_rip) noexcept;

// The same for a write fault: a store that touches no GPU-written byte of its page is carried
// out for the thread (guest memory and the cached buffer), and execution resumes behind it.
// False: nothing changed. In the verify mode the store is never carried out here; where it
// would have been, the thread single-steps the instruction and OnSingleStep compares.
[[nodiscard]] bool TryServeStore(void* native_context, uint64_t fault_vaddr,
                                 uint64_t fault_rip) noexcept;

// A single-step trap of the host. True when this thread had armed it for the verify mode (the
// trap is consumed); false for every other one.
[[nodiscard]] bool OnSingleStep(void* native_context) noexcept;

} // namespace Loader::GuestReadExact

#endif /* KYTY_LOADER_GUEST_READ_EXACT_H_ */
