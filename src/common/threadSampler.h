#ifndef KYTY_COMMON_THREAD_SAMPLER_H_
#define KYTY_COMMON_THREAD_SAMPLER_H_

#include <atomic>
#include <cstdint>

namespace Common::ThreadSampler {

// Local profiling aid (Windows only). With KYTY_SAMPLE_OUT=<path>, a background thread samples
// the calling thread's call stack about every KYTY_SAMPLE_INTERVAL_US microseconds (default
// 1000) and rewrites <path> every 10 seconds: the loaded modules, then one line per distinct
// stack, "<count> <address>..." with the innermost frame first. While the file named by
// KYTY_SAMPLE_CONTROL holds 0, sampling pauses. KYTY_SAMPLE_THREAD=<name fragment> samples the
// thread with that description instead, such as a guest thread. Symbolize offline with
// llvm-symbolizer.
void StartForCurrentThread();

// KYTY_STALL_DUMPS=<directory> (diagnostic, default off, Windows only): once flips were seen, a
// watchdog writes the call stack of every thread of the process when no flip has been requested
// for 700 ms, and again at 1600 ms of the same stall (at most 24 files per run), to
// <directory>/stall-<n>.txt in the sampler format plus thread ids and names. The guest's own GPU
// watchdog ("GPU Stopped Working Breadcrumb analysis") fires after about 1 s without progress.
// Called for every flip request.
void NoteFlip();

// KYTY_SAMPLE_FRAMES=<path> (diagnostic, default off, Windows only; needs KYTY_SAMPLE_OUT): the
// sampler also appends every sample to <path> as "<cp frame> <qpc> <address>..." (innermost frame
// first; then the class token described below), and the command processor writes one line per
// flip to <path>.frames: frame index, kind
// (0 = GPU flip packet, 1 = CPU flip), QueryPerformanceCounter, the thread's cycle count and
// kernel / user time, and the totals of some counters at that moment. Offline, frames of equal
// draw count are split into fast and slow ones and their samples are compared
// (combat-60/tools/frame_split.py). Called on the command processor's thread for every flip.
void NoteCpFrame(int kind);

// KYTY_SAMPLE_FRAMES, draw classes (2026-12-24; off with KYTY_SAMPLE_CLASS=0, and not written for a
// thread picked with KYTY_SAMPLE_THREAD): every line of the raw sample file gets one more token at
// its end, after the outermost frame: the pseudo address ClassFrame(class), which lies in no
// module. It says which packet the command processor's thread was handling when the sample was
// taken:
//   0  c1a5500000000000  none: outside a draw or dispatch packet (register writes, flips, waits
//                        between packets, everything else)
//   1  c1a5500000000100  a draw packet whose depth target is the tracked shadow atlas (known only
//                        while KYTY_SHADOW_RATE tracks one: census, a rate, or ab with its bit set)
//   2  c1a5500000000200  any other draw packet
//   3  c1a5500000000300  a dispatch packet
//   4  c1a5500000000400  an atlas draw packet that KYTY_SHADOW_RATE dropped (a reduced rate only)
//   5  c1a5500000000500  a packet whose end the sampler did not see (more than
//                        ClassResolver::Capacity samples inside one packet)
// A packet runs from the entry to the return of CommandProcessor::DrawIndex, DrawIndirectMulti,
// DrawIndexAuto, DispatchDirect or DispatchIndirect. A draw's class is known only once its
// targets are resolved, so the sampler holds a sample taken inside a packet until that packet has
// ended and writes it with the packet's final class: the set-up of an atlas draw is class 1 too.
// Tools that take the tokens after the second one for the stack keep working: they see one more
// outermost frame (analysis/scripts/samples.py prints it as "guest@0xc1a55..."), which also
// splits a flame graph by class. combat-60/tools/class_profile.py prints the profile per class.
// One command processor thread is assumed, as everywhere in the packet loop.
// Off (no KYTY_SAMPLE_FRAMES): one relaxed load and one predictable branch per draw or dispatch
// packet. On: two stores at the entry and at the return and one more load at the return.
enum PacketClass : uint32_t {
	ClassOutside     = 0,
	ClassAtlasDraw   = 1,
	ClassOtherDraw   = 2,
	ClassDispatch    = 3,
	ClassDroppedDraw = 4,
	ClassUnresolved  = 5,
	ClassCount       = 6,
};

inline constexpr uint64_t        CLASS_FRAME_BASE = 0xC1A5500000000000ull;
[[nodiscard]] constexpr uint64_t ClassFrame(uint32_t packet_class) noexcept {
	return CLASS_FRAME_BASE | (static_cast<uint64_t>(packet_class) << 8u);
}

namespace Detail {
// The sampler writes classes (set by its thread once the raw file is open).
inline std::atomic<bool> g_class_on {false};
// (serial << 3) | class so far of the packet in progress; 0: none. Written by the command
// processor, read by the sampler while that thread is suspended.
inline std::atomic<uint64_t> g_packet {0};
// Serial of the packet the latest sample fell into. Written by the sampler while the command
// processor's thread is suspended.
inline std::atomic<uint64_t> g_sampled {0};
// g_packet of the last packet that ended and was named by g_sampled: its final class.
inline std::atomic<uint64_t> g_closed {0};
// Command processor thread only: packets begun, and packets ended by final class.
inline uint64_t g_serial = 0;
inline uint64_t g_class_packets[ClassCount] {};
// Tests: a request to write both files now, and the requests served.
inline std::atomic<uint32_t> g_flush_requests {0};
inline std::atomic<uint32_t> g_flushes {0};
} // namespace Detail

// Around the handling of one draw or dispatch packet on the command processor's thread.
class PacketScope {
public:
	explicit PacketScope(uint32_t packet_class) noexcept {
		if (Detail::g_class_on.load(std::memory_order_relaxed)) [[unlikely]] {
			Begin(packet_class);
		}
	}
	~PacketScope() {
		if (m_serial != 0) [[unlikely]] {
			End();
		}
	}
	PacketScope(const PacketScope&)            = delete;
	PacketScope& operator=(const PacketScope&) = delete;

private:
	void Begin(uint32_t packet_class) noexcept {
		if (Detail::g_packet.load(std::memory_order_relaxed) != 0) {
			// Handled inside another packet (DispatchIndirect calling DispatchDirect): one packet.
			return;
		}
		m_serial = ++Detail::g_serial;
		Detail::g_packet.store((m_serial << 3u) | packet_class, std::memory_order_relaxed);
	}
	void End() noexcept {
		const uint64_t packet = Detail::g_packet.load(std::memory_order_relaxed);
		// First "no packet": a sample from here on is not this packet's and cannot name it in
		// g_sampled, so the test below sees every sample that does.
		Detail::g_packet.store(0, std::memory_order_relaxed);
		Detail::g_class_packets[(packet & 7u) < ClassCount ? packet & 7u : ClassUnresolved]++;
		if (Detail::g_sampled.load(std::memory_order_relaxed) == m_serial) [[unlikely]] {
			Detail::g_closed.store(packet, std::memory_order_relaxed);
		}
	}

	uint64_t m_serial = 0;
};

// The draw packet in progress turned out to be an atlas draw or a dropped one (KYTY_SHADOW_RATE,
// on the command processor's thread).
inline void NoteDrawClass(uint32_t packet_class) noexcept {
	if (Detail::g_class_on.load(std::memory_order_relaxed)) [[unlikely]] {
		const uint64_t packet = Detail::g_packet.load(std::memory_order_relaxed);
		if (packet != 0 && (packet & 7u) != ClassDispatch) {
			Detail::g_packet.store((packet & ~uint64_t {7}) | packet_class,
			                       std::memory_order_relaxed);
		}
	}
}

// The order in which held samples get their class; pure, so that it can be tested without a
// sampled thread. The sampler holds a sample in the slot Push returns and writes it when Resolve
// (or Push, for the oldest of a full store) names that slot. `packet` and `closed` are
// Detail::g_packet and Detail::g_closed as read while the sampled thread was suspended.
class ClassResolver {
public:
	static constexpr uint32_t Capacity = 256;

	template <class Emit>
	[[nodiscard]] uint32_t Push(uint64_t packet, Emit&& emit) {
		if (m_count == Capacity) {
			m_unresolved++;
			emit(m_head, static_cast<uint32_t>(ClassUnresolved));
			Pop();
		}
		const uint32_t slot = (m_head + m_count) % Capacity;
		m_serial[slot]      = packet >> 3u;
		m_count++;
		return slot;
	}

	// Oldest first. A sample taken outside a packet waits only for the samples before it.
	template <class Emit>
	void Resolve(uint64_t packet, uint64_t closed, Emit&& emit) {
		while (m_count != 0) {
			const uint64_t serial       = m_serial[m_head];
			uint32_t       packet_class = ClassOutside;
			if (serial != 0) {
				if ((closed >> 3u) == serial) {
					packet_class = static_cast<uint32_t>(closed & 7u);
				} else if ((packet >> 3u) == serial || packet == 0) {
					// The packet is still being handled, or the thread stands between leaving it
					// and publishing its class (PacketScope::End).
					return;
				} else {
					// Another packet began and this one's class was never published.
					packet_class = ClassUnresolved;
					m_unresolved++;
				}
			}
			emit(m_head, packet_class);
			Pop();
		}
	}

	// The end of the sampling: what is still held has no class.
	template <class Emit>
	void Drain(Emit&& emit) {
		while (m_count != 0) {
			const bool outside = m_serial[m_head] == 0;
			m_unresolved += outside ? 0 : 1;
			emit(m_head, static_cast<uint32_t>(outside ? ClassOutside : ClassUnresolved));
			Pop();
		}
	}

	[[nodiscard]] uint32_t Held() const noexcept { return m_count; }
	[[nodiscard]] uint64_t Unresolved() const noexcept { return m_unresolved; }

private:
	void Pop() noexcept {
		m_head = (m_head + 1) % Capacity;
		m_count--;
	}

	uint64_t m_serial[Capacity] {};
	uint32_t m_head       = 0;
	uint32_t m_count      = 0;
	uint64_t m_unresolved = 0;
};

} // namespace Common::ThreadSampler

#endif /* KYTY_COMMON_THREAD_SAMPLER_H_ */
