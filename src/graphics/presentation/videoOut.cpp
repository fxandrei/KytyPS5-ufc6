#include "graphics/presentation/videoOut.h"

#include "common/abSwitch.h"
#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/frameTrace.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threadSampler.h"
#include "common/threads.h"
#include "common/timeProbe.h"
#include "common/vblankGrid.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/presentation/performanceOverlay.h"
#include "graphics/presentation/presenter.h"
#include "graphics/presentation/renderDoc.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "libs/hmd2.h"
#include "libs/libs.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>
#include <list>
#include <thread>
#include <vector>

namespace Libs::Graphics {
struct GraphicContext;
} // namespace Libs::Graphics

namespace Libs::VideoOut {

LIB_NAME("VideoOut", "VideoOut");

namespace EventQueue = LibKernel::EventQueue;

constexpr int      VIDEO_OUT_EVENT_FLIP                                  = 0;
constexpr int      VIDEO_OUT_EVENT_VBLANK                                = 1;
constexpr int      VIDEO_OUT_EVENT_PRE_VBLANK_START                      = 2;
constexpr int      VIDEO_OUT_EVENT_SET_MODE                              = 8;
constexpr int      VIDEO_OUT_TRUE                                        = 1;
constexpr int      VIDEO_OUT_FALSE                                       = 0;
constexpr int      VIDEO_OUT_BUS_TYPE_MAIN                               = 0;
constexpr int      VIDEO_OUT_BUS_TYPE_OVERLAY                            = 1;
constexpr int      VIDEO_OUT_BUS_TYPE_SUB                                = 2;
constexpr int      VIDEO_OUT_BUS_TYPE_HMD2_MAIN                          = 32;
constexpr int      VIDEO_OUT_FLIP_MODE_VSYNC                             = 1;
constexpr int      VIDEO_OUT_FLIP_MODE_VSYNC_MULTI                       = 4;
constexpr int      VIDEO_OUT_FLIP_MODE_SLAVE                             = 8;
constexpr int      VIDEO_OUT_FLIP_MODE_MASTER                            = 9;
constexpr int      VIDEO_OUT_BUFFER_INDEX_BLACK                          = -2;
constexpr int      VIDEO_OUT_BUFFER_INDEX_BLANK                          = -1;
constexpr int      VIDEO_OUT_BUFFER_NUM_MAX                              = 16;
constexpr size_t   VIDEO_OUT_FLIP_QUEUE_CAPACITY                         = 16;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX                    = 4;
constexpr uint64_t VIDEO_OUT_OUTPUT_MODE_DEFAULT                         = 0x0000000000000001ULL;
constexpr uint64_t VIDEO_OUT_OUTPUT_MODE_119_88HZ                        = 0x000000000000000FULL;
constexpr uint64_t VIDEO_OUT_REFRESH_RATE_59_94HZ                        = 3;
constexpr uint64_t VIDEO_OUT_REFRESH_RATE_119_88HZ                       = 13;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED      = 0;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_COMPRESSED        = 1;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_HMD2              = 0x10;
constexpr uint64_t VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_STRICT_COLORIMETRY  = 8;
constexpr uint64_t VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED = 32;

enum class VideoOutEventKind : uintptr_t {
	Flip           = VIDEO_OUT_EVENT_FLIP,
	Vblank         = VIDEO_OUT_EVENT_VBLANK,
	PreVblankStart = VIDEO_OUT_EVENT_PRE_VBLANK_START,
	OutputMode     = VIDEO_OUT_EVENT_SET_MODE,
};

enum class FlipRequestSource { Cpu, GpuEop };

struct VideoOutEventState;

struct VideoOutEventRegistration {
	EventQueue::KernelEqueue            handle = EventQueue::KERNEL_EQUEUE_INVALID;
	std::shared_ptr<VideoOutEventState> state;
	VideoOutEventKind                   kind = VideoOutEventKind::Flip;
};

using VideoOutEventRegistrationRef = std::shared_ptr<VideoOutEventRegistration>;
using VideoOutEventQueues          = std::vector<VideoOutEventRegistrationRef>;

struct VideoOutEventState {
	Common::Mutex       mutex;
	VideoOutEventQueues flip;
	VideoOutEventQueues pre_vblank;
	VideoOutEventQueues vblank;
	VideoOutEventQueues output_mode;
};

struct VideoOutBufferAttribute2 {
	uint32_t reserved0;
	uint32_t tiling_mode;
	uint32_t aspect_ratio;
	uint32_t width;
	uint32_t height;
	uint32_t pitch_in_pixel;
	uint64_t option;
	uint64_t pixel_format;
	uint64_t dcc_cb_register_clear_color;
	uint32_t dcc_control;
	uint32_t pad0;
	uint64_t reserved1[3];
};

// PS5 layout
struct VideoOutFlipStatus {
	uint64_t count                    = 0;
	uint64_t processTime              = 0;
	uint64_t reserved0                = 0;
	int64_t  flipArg                  = 0;
	uint64_t reserved1                = 0;
	uint64_t processTimeCounter       = 0;
	int32_t  gcQueueNum               = 0;
	int32_t  flipPendingNum           = 0;
	int32_t  currentBuffer            = 0;
	uint32_t reserved2                = 0;
	uint64_t submitProcessTimeCounter = 0;
	uint64_t reserved3[7]             = {};
};

// PS5 layout
struct VideoOutVblankStatus {
	uint64_t count              = 0;
	uint64_t processTime        = 0;
	uint64_t reserved           = 0;
	uint64_t processTimeCounter = 0;
	uint8_t  flags              = 0;
	uint8_t  phase              = 0;
	uint8_t  pad1[6]            = {};
};

struct VideoOutOutputStatus {
	uint32_t resolution   = 0;
	uint32_t dynamicRange = 0;
	uint64_t refreshRate  = 0;
	uint64_t flags        = 0;
	uint64_t reserved[3]  = {};
};
static_assert(sizeof(VideoOutOutputStatus) == 0x30); // Also used by VideoOutVrrStatus.

struct VideoOutOutputOptions {
	uint32_t internalData[16] = {};
};

struct VideoOutColorSettings {
	float    gamma       = 1.0f;
	uint32_t reserved[3] = {};
};

struct VideoOutBuffers {
	const void* data;
	const void* metadata;
	const void* reserved[2];
};

struct VideoOutBuffer {
	int      group_index      = -1;
	uint64_t data_address     = 0;
	uint64_t metadata_address = 0;

	[[nodiscard]] bool Occupied() const noexcept { return group_index >= 0; }
};

struct BufferAttributeGroup {
	VideoOutBufferAttribute2 attribute {};
	int                      category = VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED;
	bool                     occupied = false;

	[[nodiscard]] Graphics::ImageInfo ImageInfo(const VideoOutBuffer& buffer) const;
};

struct VideoOutConfig {
	Common::Mutex                       mutex;
	Common::CondVar                     vblank_cond;
	std::shared_ptr<VideoOutEventState> events      = std::make_shared<VideoOutEventState>();
	uint64_t                            generation  = 0; // Bumped on every open and close.
	bool                                opened      = false;
	int                                 bus         = 0;
	VideoOutConfig*                     master      = nullptr;
	uint32_t                            slave_count = 0;
	int                                 flip_rate   = 0;
	int                                 requested_flip_rate = 0; // Before KYTY_FLIP_RATE.
	uint64_t                            output_mode         = VIDEO_OUT_OUTPUT_MODE_DEFAULT;
	uint64_t                            pre_vblanks         = 0;
	uint64_t                            flip_vblank = 0; // vblank_status.count at the last flip.
	// The present thread's schedule time (FlipQueue::SetGrid) of the tick of the last flip, or
	// at which the port was opened. Read by the flip rule only with KYTY_VBLANK_FINE.
	int64_t                                                              flip_grid = 0;
	// The buffer on the screen: flip_status.currentBuffer unless KYTY_FLIP_EVENT_EARLY told the
	// title of a flip that is still to be presented.
	int shown_buffer = -1;
	// KYTY_FLIP_EVENT_EARLY: requests the title has been told of that are still in the queue.
	// They are no longer in flip_status.flipPendingNum.
	uint32_t told_in_flight = 0;
	// For VideoOutGetHostFlips: flips told and presented since the port was opened, the last
	// presented flip's argument, the most requests the port had in the queue, and the presents
	// whose place among the presents was not the place of their flip event among the events.
	uint64_t                                                             tells         = 0;
	uint64_t                                                             presents      = 0;
	int64_t                                                              presented_arg = -1;
	uint32_t                                                             in_flight_max = 0;
	uint32_t                                                             order_errors  = 0;
	VideoOutFlipStatus                  flip_status;
	VideoOutVblankStatus                vblank_status;
	std::array<VideoOutBuffer, VIDEO_OUT_BUFFER_NUM_MAX>                 buffers;
	std::array<BufferAttributeGroup, VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX> groups;
	// The flip and wait packets name a buffer by its label.
	std::array<uint64_t, VIDEO_OUT_BUFFER_NUM_MAX> labels {};
};

class FlipQueue {
public:
	FlipQueue(Graphics::Presenter& presenter, uint32_t width, uint32_t height)
	    : m_presenter(presenter), m_width(width), m_height(height) {}
	~FlipQueue();
	KYTY_CLASS_NO_COPY(FlipQueue);

	// `early`: KYTY_FLIP_EVENT_EARLY acts on this request (TellEarly follows its Prepare).
	bool Reserve(VideoOutConfig& cfg, int index, int64_t flip_arg, FlipRequestSource source,
	             bool early, uint64_t& request_id);
	// KYTY_FLIP_EVENT_EARLY, with the port locked: gives the title the flip event and status of
	// a request that was reserved with `early`, if the order allows (EarlyTellAtRequest).
	void TellEarly(VideoOutConfig& cfg, uint64_t request_id);
	// KYTY_FLIP_EVENT_EARLY, with the port locked: whether the command processor may request
	// one more flip of the port (EarlySlotFree). False: the next present wakes the GPU thread.
	bool HasSlot(VideoOutConfig& cfg, uint32_t flips);
	// With the port locked: its requests in the queue.
	[[nodiscard]] uint32_t InFlight(VideoOutConfig& cfg);
	void Cancel(VideoOutConfig& cfg);
	void Prepare(uint64_t request_id, Graphics::CommandBuffer& buffer);
	void Complete(uint64_t request_id);
	void WaitForSubmitSlot(VideoOutConfig& cfg);
	bool Flip();
	bool IsSafeForRendering(VideoOutConfig& cfg, int index);
	// For the present thread, before a tick or a wake presents: the schedule time of the tick (on
	// a wake, of the tick to come), and the vblank period while KYTY_VBLANK_FINE's flip rule is
	// in force (0: the vblank-count rule).
	void SetGrid(std::chrono::nanoseconds tick, std::chrono::nanoseconds fine_period) noexcept {
		m_grid_tick.store(tick.count(), std::memory_order_relaxed);
		m_fine_period.store(fine_period.count(), std::memory_order_relaxed);
	}
	[[nodiscard]] int64_t GridTick() const noexcept {
		return m_grid_tick.load(std::memory_order_relaxed);
	}
	// KYTY_FLIP_ON_READY, for the present thread: while `wake` is set, Complete() ends a
	// WaitReady() in progress (or the next one) when it makes a flip ready.
	void WakeOnReady(bool wake) noexcept { m_wake_on_ready.store(wake, std::memory_order_relaxed); }
	// True: a flip became ready before `time` had passed.
	bool WaitReady(std::chrono::nanoseconds time) {
		return m_ready_event.WaitFor(static_cast<uint64_t>(time.count()));
	}

private:
	enum class RequestState { Reserved, Ready, Presenting };

	struct Request {
		uint64_t                    id;
		uint64_t                    group;
		VideoOutConfig*             cfg;
		VideoOutConfig*             master;
		uint64_t                    generation;
		int                         index;
		int64_t                     flip_arg;
		uint64_t                    submit_ptc;
		FlipRequestSource           source;
		RequestState                state;
		Graphics::Presenter::Frame* frame;
		bool                        premultiplied_alpha;
		bool                        early;    // KYTY_FLIP_EVENT_EARLY acted when it was reserved.
		bool                        told;     // The title has its flip event and status already.
		uint64_t                    tell_seq; // Its place among the port's flip events.
	};
	void SignalDoneLocked();
	// The title's part of a flip, with the port and the queue locked: the flip status and the
	// flip event. At the present, or with KYTY_FLIP_EVENT_EARLY at the request.
	static void TellLocked(VideoOutConfig& cfg, Request& r);

	Graphics::Presenter& m_presenter;
	const uint32_t       m_width;
	const uint32_t       m_height;
	Common::Mutex        m_mutex;
	Common::CondVar      m_submit_slot_cond_var;
	Common::CondVar      m_done_cond_var;
	std::list<Request>   m_requests;
	std::list<Request>   m_cpu_requests;
	std::list<Request>   m_cancelled_requests;
	bool                 m_gpu_waiting     = false;
	bool                 m_slot_waiting    = false; // HasSlot failed: as m_gpu_waiting.
	uint64_t             m_next_request_id = 1;
	Common::WakeEvent    m_ready_event;
	std::atomic<bool>    m_wake_on_ready {false};
	std::atomic<int64_t> m_grid_tick {0};
	std::atomic<int64_t> m_fine_period {0};
};

// KYTY_VBLANK_FINE, KYTY_VBLANK_FLIP0 and KYTY_FLIP_ON_READY (common/vblankGrid.h), read once.
struct PacingSettings {
	Common::VblankGrid::Fine    fine;
	Common::VblankGrid::Flip0   flip0;
	Common::VblankGrid::OnReady on_ready = Common::VblankGrid::OnReady::Off;
	// KYTY_FLIP_EVENT_EARLY. Not part of Any(): the present thread does nothing for it.
	Common::VblankGrid::EarlyEvent early;

	[[nodiscard]] bool Any() const noexcept {
		return fine.hz != 0 || flip0.hz != 0 || on_ready != Common::VblankGrid::OnReady::Off;
	}
};

// What the switches ask of the present thread at this tick.
struct PacingState {
	uint32_t divisor  = 1;     // Ticks per vblank period.
	bool     on_ready = false; // A flip that becomes ready wakes the present thread.
	bool     fine     = false; // KYTY_VBLANK_FINE divides: its flip rule is in force.
	bool     events   = false; // KYTY_VBLANK_FLIP0=..,events divides: every tick is a vblank.
};

static const PacingSettings& GetPacingSettings() {
	static const PacingSettings settings = [] {
		namespace Grid = Common::VblankGrid;
		PacingSettings result;
		const char*    fine = std::getenv("KYTY_VBLANK_FINE");
		result.fine         = Grid::ParseFine(fine);
		if (result.fine.bad) {
			std::printf("video out: KYTY_VBLANK_FINE=%s is not <Hz>[,ab]: ignored\n", fine);
			result.fine = {};
		} else if (result.fine.hz != 0) {
			std::printf("video out: KYTY_VBLANK_FINE: flips on a %u Hz grid at every flip rate, "
			            "flip rate R not closer than R + 1 vblank periods; vblank counts and "
			            "events stay at the vblank frequency (%s)\n",
			            result.fine.hz, result.fine.ab ? "while AbSwitch bit 15 is set" : "fixed");
		}
		const char* flip0    = std::getenv("KYTY_VBLANK_FLIP0");
		result.flip0         = Grid::ParseFlip0(flip0);
		if (result.flip0.bad) {
			std::printf("video out: KYTY_VBLANK_FLIP0=%s is not <Hz>[,ab][,events]: ignored\n",
			            flip0);
			result.flip0 = {};
		} else if (result.flip0.hz != 0) {
			std::printf(
			    "video out: KYTY_VBLANK_FLIP0: a %u Hz grid while the flip rate is 0 (%s; "
			    "%s)\n",
			    result.flip0.hz,
			    result.flip0.events
			        ? "vblank counts and events at that rate too"
			        : "for flips only, vblank counts and events stay at the vblank frequency",
			    result.flip0.ab ? "while AbSwitch bit 15 is set" : "fixed");
		}
		const char* ready = std::getenv("KYTY_FLIP_ON_READY");
		result.on_ready   = Grid::ParseOnReady(ready);
		if (result.on_ready == Grid::OnReady::Bad) {
			std::printf("video out: KYTY_FLIP_ON_READY=%s is not 1 or ab: ignored\n", ready);
			result.on_ready = Grid::OnReady::Off;
		} else if (result.on_ready != Grid::OnReady::Off) {
			std::printf("video out: KYTY_FLIP_ON_READY: while the flip rate is 0 a flip is "
			            "presented when it becomes ready (%s)\n",
			            result.on_ready == Grid::OnReady::Ab ? "while AbSwitch bit 58 is set"
			                                                 : "fixed");
		}
		const char* early = std::getenv("KYTY_FLIP_EVENT_EARLY");
		result.early      = Grid::ParseEarlyEvent(early);
		if (result.early.bad) {
			std::printf("video out: KYTY_FLIP_EVENT_EARLY=%s is not 1 or ab, optionally with "
			            ",<flips in flight 1..%u>: ignored\n",
			            early, Grid::EARLY_FLIPS_MAX);
			result.early = {};
		} else if (result.early.on) {
			std::printf("video out: KYTY_FLIP_EVENT_EARLY: while the flip rate is 0 the title gets "
			            "the flip event and flip status of an end-of-pipe flip at the request, at "
			            "most %u flips of a port in flight (%s)\n",
			            result.early.flips,
			            result.early.ab ? "while AbSwitch bit 15 is set" : "fixed");
			if (result.early.ab && (result.fine.ab || result.flip0.ab)) {
				std::printf("video out: KYTY_FLIP_EVENT_EARLY=ab and the ,ab form of "
				            "KYTY_VBLANK_FINE / KYTY_VBLANK_FLIP0 share AbSwitch bit 15: they "
				            "switch together\n");
			}
		}
		std::fflush(stdout);
		return result;
	}();
	return settings;
}

struct VideoOutDriver::Impl {
public:
	static constexpr std::array VIDEO_OUT_BUSES {VIDEO_OUT_BUS_TYPE_MAIN,
	                                             VIDEO_OUT_BUS_TYPE_OVERLAY, VIDEO_OUT_BUS_TYPE_SUB,
	                                             VIDEO_OUT_BUS_TYPE_HMD2_MAIN};
	static constexpr int        VIDEO_OUT_NUM_MAX = VIDEO_OUT_BUSES.size() + 1;

	Impl(uint32_t width, uint32_t height, Graphics::Presenter& presenter)
	    : width(width), height(height), m_renderer(presenter.Renderer()), m_presenter(presenter),
	      m_flip_queue(presenter, width, height) {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_present_thread = std::jthread([this](std::stop_token token) { PresentThread(token); });
	}
	~Impl();
	KYTY_CLASS_NO_COPY(Impl);

	int             Open(int bus_type, int index);
	bool            Close(int handle);
	VideoOutConfig* Get(int handle);
	VideoOutConfig* GetByLabel(const uint64_t* label);
	int             SetFlipMaster(int slave_handle, int master_handle);

	FlipQueue&               GetFlipQueue() { return m_flip_queue; }
	Graphics::RenderContext& Renderer() const noexcept { return m_renderer; }
	bool IsHdrSupported() const noexcept { return m_presenter.IsHdrSupported(); }

	void VblankBegin();
	void VblankEnd();
	void PresentThread(std::stop_token token);
	[[nodiscard]] PacingState ReadPacing(const PacingSettings& settings, uint32_t vblank_hz);
	// A port is open and every open port has flip rate 0, asked for by the title and applied.
	[[nodiscard]] bool EveryOpenPortAtFlipRateZero();
	// KYTY_FLIP_EVENT_EARLY acts now: it is on, its bit is set and the flip rates are 0.
	[[nodiscard]] bool EarlyEventActive();
	void               TellFlipEarly(int handle, uint64_t request_id);

	const uint32_t width; // The output size of every port.
	const uint32_t height;

private:
	[[nodiscard]] bool IsOpenedLocked(int handle) const {
		return handle > 0 && handle < VIDEO_OUT_NUM_MAX && m_video_out_ctx[handle].opened;
	}

	Common::Mutex            m_mutex;
	VideoOutConfig           m_video_out_ctx[VIDEO_OUT_NUM_MAX];
	Graphics::RenderContext& m_renderer;
	Graphics::Presenter&     m_presenter;
	FlipQueue                m_flip_queue;
	std::jthread             m_present_thread;
};

static std::unique_ptr<VideoOutDriver> g_video_out_driver;

static VideoOutDriver::Impl& DriverState() {
	EXIT_IF(g_video_out_driver == nullptr);
	return g_video_out_driver->State();
}

static uintptr_t VideoOutEventId(VideoOutEventKind kind) {
	return static_cast<uintptr_t>(kind);
}

static VideoOutEventQueues& VideoOutEventQueuesFor(VideoOutEventState& state,
                                                   VideoOutEventKind   kind) {
	switch (kind) {
		case VideoOutEventKind::Flip: return state.flip;
		case VideoOutEventKind::Vblank: return state.vblank;
		case VideoOutEventKind::PreVblankStart: return state.pre_vblank;
		case VideoOutEventKind::OutputMode: return state.output_mode;
	}
	EXIT("unsupported video-out event kind\n");
	return state.flip;
}

static intptr_t MakeVideoOutEventData(intptr_t current_data, void* trigger_data) {
	const uint64_t old_data = static_cast<uint64_t>(current_data);
	uint64_t       counter  = (old_data >> 12u) & 0xfu;
	if (counter != 0xfu) {
		counter++;
	}

	const uint64_t time    = LibKernel::KernelReadTsc() & 0xfffu;
	const uint64_t payload = static_cast<uint64_t>(reinterpret_cast<intptr_t>(trigger_data));

	return static_cast<intptr_t>(time | (counter << 12u) |
	                             ((payload & 0x0000ffffffffffffULL) << 16u));
}

static void ResetVideoOutEvent(EventQueue::KernelEqueueEvent* event) {
	EXIT_IF(event == nullptr);
	event->triggered    = false;
	event->event.fflags = 0;
	event->event.data   = 0;
}

static void TriggerVideoOutEvent(EventQueue::KernelEqueueEvent* event, void* trigger_data) {
	EXIT_IF(event == nullptr);

	// One event counts every occurrence until it is delivered.
	event->event.fflags = std::min(event->event.fflags + 1u, 0xfu);
	event->event.data   = MakeVideoOutEventData(event->event.data, trigger_data);
	event->triggered    = true;
}

static void RemoveVideoOutEventQueue(EventQueue::KernelEqueue       eq,
                                     EventQueue::KernelEqueueEvent* event) {
	if (event == nullptr || event->filter.data == nullptr) {
		return;
	}

	auto* registration = static_cast<VideoOutEventRegistration*>(event->filter.data);
	auto  state        = registration->state;
	if (registration->handle != eq || !state) {
		return;
	}
	auto&             queues = VideoOutEventQueuesFor(*state, registration->kind);
	Common::LockGuard lock(state->mutex);
	const auto        entry =
	    std::find_if(queues.begin(), queues.end(), [registration](const auto& candidate) {
		    return candidate.get() == registration;
	    });
	if (entry != queues.end()) {
		queues.erase(entry);
	}
}

static void TriggerVideoOutEvents(VideoOutConfig& video_out, VideoOutEventKind kind,
                                  void* trigger_data) {
	VideoOutEventQueues queues;
	{
		Common::LockGuard lock(video_out.events->mutex);
		queues = VideoOutEventQueuesFor(*video_out.events, kind);
	}
	for (const auto& registration: queues) {
		const auto result =
		    EventQueue::KernelTriggerEvent(registration->handle, VideoOutEventId(kind),
		                                   EventQueue::KERNEL_EVFILT_VIDEO_OUT, trigger_data);
		EXIT_NOT_IMPLEMENTED(result != OK && result != LibKernel::KERNEL_ERROR_EBADF &&
		                     result != LibKernel::KERNEL_ERROR_ENOENT);
	}
}

static void DeleteVideoOutEvents(const VideoOutEventQueues& queues, VideoOutEventKind kind) {
	for (const auto& registration: queues) {
		const auto result = EventQueue::KernelDeleteEvent(
		    registration->handle, VideoOutEventId(kind), EventQueue::KERNEL_EVFILT_VIDEO_OUT);
		EXIT_NOT_IMPLEMENTED(result != OK && result != LibKernel::KERNEL_ERROR_EBADF &&
		                     result != LibKernel::KERNEL_ERROR_ENOENT);
	}
}

static int RegisterVideoOutEvent(int handle, EventQueue::KernelEqueue eq, VideoOutEventKind kind,
                                 void* udata) {
	auto* video_out = DriverState().Get(handle);
	if (video_out == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	Common::LockGuard lock(video_out->mutex);
	if (!video_out->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (kind == VideoOutEventKind::OutputMode) {
		LOGF("\t eq     = 0x%016" PRIx64 "\n"
		     "\t handle = %d\n"
		     "\t udata  = 0x%016" PRIx64 "\n",
		     static_cast<uint64_t>(eq), handle, reinterpret_cast<uint64_t>(udata));
	}
	if (eq == EventQueue::KERNEL_EQUEUE_INVALID) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	if (!EventQueue::KernelPinEqueue(eq)) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	auto        event_state         = video_out->events;
	auto&       queues              = VideoOutEventQueuesFor(*event_state, kind);
	const bool  initially_triggered = kind == VideoOutEventKind::OutputMode;
	void* const initial_trigger_data =
	    initially_triggered ? reinterpret_cast<void*>(video_out->output_mode) : nullptr;

	EventQueue::KernelEqueueEvent event {};
	event.triggered    = initially_triggered;
	event.event.ident  = VideoOutEventId(kind);
	event.event.filter = EventQueue::KERNEL_EVFILT_VIDEO_OUT;
	event.event.udata  = udata;
	event.event.fflags = initially_triggered ? 1u : 0u;
	event.event.data   = initially_triggered ? MakeVideoOutEventData(0, initial_trigger_data) : 0;
	event.filter.delete_event_func = RemoveVideoOutEventQueue;
	event.filter.reset_func        = ResetVideoOutEvent;
	event.filter.trigger_func      = TriggerVideoOutEvent;

	VideoOutEventRegistrationRef registration;
	bool                         add_queue = false;
	{
		Common::LockGuard event_lock(event_state->mutex);
		const auto        existing =
		    std::find_if(queues.begin(), queues.end(),
		                 [eq](const auto& candidate) { return candidate->handle == eq; });
		if (existing != queues.end()) {
			registration = *existing;
		} else {
			registration = std::make_shared<VideoOutEventRegistration>(
			    VideoOutEventRegistration {.handle = eq, .state = event_state, .kind = kind});
			queues.push_back(registration);
			add_queue = true;
		}
	}
	event.filter.data  = registration.get();
	event.filter.owner = registration;
	const int result   = EventQueue::KernelAddEvent(eq, event);
	if (result != OK && add_queue) {
		Common::LockGuard event_lock(event_state->mutex);
		const auto        added = std::find(queues.begin(), queues.end(), registration);
		if (added != queues.end()) {
			queues.erase(added);
		}
	}
	return result == LibKernel::KERNEL_ERROR_EBADF ? VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE : result;
}

static int DeleteVideoOutEvent(int handle, EventQueue::KernelEqueue eq, VideoOutEventKind kind) {
	auto* video_out = DriverState().Get(handle);
	if (video_out == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	Common::LockGuard lock(video_out->mutex);
	if (!video_out->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (!EventQueue::KernelPinEqueue(eq)) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	const int result = EventQueue::KernelDeleteEvent(eq, VideoOutEventId(kind),
	                                                 EventQueue::KERNEL_EVFILT_VIDEO_OUT);
	if (result == LibKernel::KERNEL_ERROR_EBADF) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	return result == LibKernel::KERNEL_ERROR_ENOENT ? OK : result;
}

// A flip is due once flip_rate + 1 vblanks have passed since the last flip, so a late frame flips
// at the next vblank.
// With KYTY_VBLANK_FINE (`fine_period` not 0) the same number of vblank periods is measured on
// the present thread's schedule, whose ticks are then finer than a vblank: Grid::FlipDue.
static bool IsFlipDueLocked(const VideoOutConfig& cfg, int64_t grid_tick, int64_t fine_period) {
	return Common::VblankGrid::FlipDue(static_cast<uint64_t>(cfg.flip_rate),
	                                   cfg.vblank_status.count - cfg.flip_vblank, fine_period != 0,
	                                   std::chrono::nanoseconds(grid_tick - cfg.flip_grid),
	                                   std::chrono::nanoseconds(fine_period));
}

static bool IsValidBufferIndex(int index) {
	return index >= VIDEO_OUT_BUFFER_INDEX_BLACK && index < VIDEO_OUT_BUFFER_NUM_MAX;
}

static bool IsSpecialBufferIndex(int index) {
	return index == VIDEO_OUT_BUFFER_INDEX_BLANK || index == VIDEO_OUT_BUFFER_INDEX_BLACK;
}

static bool IsValidFlipMode(int mode) {
	return (mode >= VIDEO_OUT_FLIP_MODE_VSYNC && mode <= VIDEO_OUT_FLIP_MODE_VSYNC_MULTI) ||
	       mode == VIDEO_OUT_FLIP_MODE_SLAVE || mode == VIDEO_OUT_FLIP_MODE_MASTER;
}

// Set once the headset port shows eye images. The window then shows them instead of the main port,
// so the picture is visible without a headset.
static std::atomic<bool> g_headset_mirror {false};

static int ReserveFlipRequest(VideoOutDriver::Impl& driver, int handle, int index, int flip_mode,
                              int64_t flip_arg, FlipRequestSource source, uint64_t& request_id) {
	auto* video_out = driver.Get(handle);
	if (video_out == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (!IsValidFlipMode(flip_mode)) {
		return VIDEO_OUT_ERROR_INVALID_FLIP_MODE;
	}
	if (!IsValidBufferIndex(index)) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	// KYTY_FLIP_EVENT_EARLY: read before the port is locked (the flip rates of every port).
	const bool early = source == FlipRequestSource::GpuEop && driver.EarlyEventActive();

	Common::LockGuard lock(video_out->mutex);
	if ((video_out->master != nullptr) != (flip_mode == VIDEO_OUT_FLIP_MODE_SLAVE) ||
	    (video_out->slave_count != 0) != (flip_mode == VIDEO_OUT_FLIP_MODE_MASTER)) {
		return VIDEO_OUT_ERROR_INVALID_FLIP_MODE;
	}
	// The headset port can flip before its reprojection buffers are registered; those show blank.
	if (!video_out->opened ||
	    (!IsSpecialBufferIndex(index) && !video_out->buffers[index].Occupied() &&
	     video_out->bus != VIDEO_OUT_BUS_TYPE_HMD2_MAIN)) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	if (!driver.GetFlipQueue().Reserve(*video_out, index, flip_arg, source, early, request_id)) {
		return VIDEO_OUT_ERROR_FLIP_QUEUE_FULL;
	}
	return OK;
}

Graphics::ImageInfo BufferAttributeGroup::ImageInfo(const VideoOutBuffer& buffer) const {
	const auto compression = Graphics::ClassifyVideoOutCompression(
	    category == VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_COMPRESSED, buffer.metadata_address,
	    attribute.dcc_control, attribute.dcc_cb_register_clear_color);
	if (attribute.reserved0 != 0 || attribute.aspect_ratio != 0 || attribute.width == 0 ||
	    attribute.height == 0 || attribute.width > 16384 || attribute.height > 16384 ||
	    attribute.pitch_in_pixel != 0 ||
	    (attribute.option & ~(VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_STRICT_COLORIMETRY |
	                          VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED)) != 0 ||
	    attribute.tiling_mode != 0 || attribute.pad0 != 0 || attribute.reserved1[0] != 0 ||
	    attribute.reserved1[1] != 0 || attribute.reserved1[2] != 0 || buffer.data_address == 0 ||
	    compression == Graphics::VideoOutCompression::Unsupported) {
		EXIT("unsupported or invalid video-out surface attributes\n");
	}
	Graphics::VideoOutPixelFormatInfo pixel_format {};
	if (!Graphics::DecodeVideoOutPixelFormat(attribute.pixel_format, pixel_format)) {
		EXIT("unsupported video-out pixel format: 0x%016" PRIx64 "\n", attribute.pixel_format);
	}
	const auto          tile_mode = Graphics::Prospero::TileMode::kRenderTarget;
	Graphics::ImageInfo info {};
	info.data            = {buffer.data_address, 0};
	info.pixel_format    = pixel_format.format;
	info.guest_format    = pixel_format.guest_format;
	info.type            = Graphics::Prospero::ImageType::kColor2D;
	info.extent          = {attribute.width, attribute.height, 1};
	info.resources       = {1, 1};
	info.bytes_per_block = pixel_format.bytes_per_element;
	info.samples         = 1;
	info.tile_mode       = tile_mode;
	info.bgra16          = pixel_format.bgra16;
	info.UpdateSize();
	if (info.data.size == 0 || info.tiling.block.block_size != 65536 ||
	    (buffer.data_address & 65535u) != 0) {
		EXIT("invalid video-out surface footprint or alignment\n");
	}
	if (compression != Graphics::VideoOutCompression::Uncompressed) {
		Graphics::TileSizeAlign dcc_size {};
		if (!Graphics::TileGetDccSize(attribute.width, attribute.height, 1,
		                              pixel_format.bytes_per_element, 1, tile_mode, dcc_size)) {
			EXIT("invalid video-out DCC footprint\n");
		}
		info.metadata.range       = {buffer.metadata_address, dcc_size.size};
		info.metadata.kind        = Graphics::ImageMetadataKind::Dcc;
		info.metadata.compression = compression;
	}
	Graphics::ImageOps::Validate(info);
	if (!Graphics::IsSupportedVideoOutFormat(info)) {
		EXIT("unsupported normalized video-out format\n");
	}
	return info;
}

VideoOutDriver::VideoOutDriver(uint32_t width, uint32_t height, Graphics::Presenter& presenter)
    : m_impl(std::make_unique<Impl>(width, height, presenter)) {}

VideoOutDriver::~VideoOutDriver() = default;

VideoOutDriver::Impl& VideoOutDriver::State() noexcept {
	return *m_impl;
}

VideoOutDriver& VideoOutInit(uint32_t width, uint32_t height, Graphics::Presenter& presenter) {
	EXIT_IF(g_video_out_driver != nullptr);
	g_video_out_driver = std::make_unique<VideoOutDriver>(width, height, presenter);
	return *g_video_out_driver;
}

void VideoOutShutdown() {
	g_video_out_driver.reset();
}

VideoOutDriver::Impl::~Impl() {
	if (m_present_thread.joinable()) {
		m_present_thread.request_stop();
		m_present_thread.join();
	}
	for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
		if (m_video_out_ctx[handle].master != nullptr) {
			(void)Close(handle);
		}
	}
	for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
		(void)Close(handle);
	}
}

int VideoOutDriver::Impl::Open(int bus_type, int index) {
	const auto bus = std::find(VIDEO_OUT_BUSES.begin(), VIDEO_OUT_BUSES.end(), bus_type);
	if (bus == VIDEO_OUT_BUSES.end()) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}
	EXIT_NOT_IMPLEMENTED(index != 0);
	Common::LockGuard lock(m_mutex);

	const int handle = static_cast<int>(bus - VIDEO_OUT_BUSES.begin()) + 1;
	if (m_video_out_ctx[handle].opened) {
		return VIDEO_OUT_ERROR_RESOURCE_BUSY;
	}
	auto&             config = m_video_out_ctx[handle];
	Common::LockGuard config_lock(config.mutex);

	{
		Common::LockGuard event_lock(config.events->mutex);
		EXIT_IF(!config.events->flip.empty());
		EXIT_IF(!config.events->pre_vblank.empty());
		EXIT_IF(!config.events->vblank.empty());
		EXIT_IF(!config.events->output_mode.empty());
	}
	EXIT_IF(config.flip_rate != 0);
	for (const auto& buffer: config.buffers) {
		EXIT_IF(buffer.Occupied());
	}
	for (const auto& group: config.groups) {
		EXIT_IF(group.occupied);
	}

	config.opened = true;
	config.bus    = bus_type;
	if (++config.generation == 0) {
		EXIT("video-out port generation wrapped\n");
	}
	config.output_mode               = VIDEO_OUT_OUTPUT_MODE_DEFAULT;
	config.flip_status               = VideoOutFlipStatus();
	config.flip_status.flipArg       = -1;
	config.flip_status.currentBuffer = -1;
	config.shown_buffer              = -1;
	config.told_in_flight            = 0;
	config.tells                     = 0;
	config.presents                  = 0;
	config.presented_arg             = -1;
	config.in_flight_max             = 0;
	config.order_errors              = 0;
	config.pre_vblanks               = 0;
	config.flip_vblank               = 0;
	// As the count above: the first flip of a port with a flip rate waits its vblank periods
	// from the tick after the open.
	config.flip_grid                 = m_flip_queue.GridTick();
	config.vblank_status             = VideoOutVblankStatus();

	return handle;
}

bool VideoOutDriver::Impl::Close(int handle) {
	Common::LockGuard lock(m_mutex);

	if (!IsOpenedLocked(handle)) {
		return false;
	}

	auto&               config = m_video_out_ctx[handle];
	VideoOutEventQueues flip_events;
	VideoOutEventQueues pre_vblank_events;
	VideoOutEventQueues vblank_events;
	VideoOutEventQueues output_mode_events;
	VideoOutConfig*     master = nullptr;
	{
		Common::LockGuard config_lock(config.mutex);
		EXIT_IF(config.slave_count != 0);
		config.opened = false;
		if (++config.generation == 0) {
			EXIT("video-out port generation wrapped\n");
		}
		{
			Common::LockGuard event_lock(config.events->mutex);
			flip_events        = std::move(config.events->flip);
			pre_vblank_events  = std::move(config.events->pre_vblank);
			vblank_events      = std::move(config.events->vblank);
			output_mode_events = std::move(config.events->output_mode);
		}
		config.flip_rate           = 0;
		config.requested_flip_rate = 0;
		master                     = config.master;
		config.master              = nullptr;

		for (auto& buffer: config.buffers) {
			buffer = VideoOutBuffer {};
		}
		for (auto& group: config.groups) {
			group = BufferAttributeGroup {};
		}
		config.vblank_cond.SignalAll();
	}
	if (master != nullptr) {
		Common::LockGuard master_lock(master->mutex);
		master->slave_count--;
	}
	m_flip_queue.Cancel(config);
	if (config.bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN) {
		g_headset_mirror = false;
	}
	m_presenter.ClearLayer(config.bus);
	DeleteVideoOutEvents(flip_events, VideoOutEventKind::Flip);
	DeleteVideoOutEvents(pre_vblank_events, VideoOutEventKind::PreVblankStart);
	DeleteVideoOutEvents(vblank_events, VideoOutEventKind::Vblank);
	DeleteVideoOutEvents(output_mode_events, VideoOutEventKind::OutputMode);
	return true;
}

VideoOutConfig* VideoOutDriver::Impl::Get(int handle) {
	Common::LockGuard lock(m_mutex);

	return IsOpenedLocked(handle) ? m_video_out_ctx + handle : nullptr;
}

VideoOutConfig* VideoOutDriver::Impl::GetByLabel(const uint64_t* label) {
	Common::LockGuard lock(m_mutex);

	for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
		const auto& labels = m_video_out_ctx[handle].labels;
		if (IsOpenedLocked(handle) && label >= labels.data() &&
		    label < labels.data() + labels.size()) {
			return m_video_out_ctx + handle;
		}
	}
	return nullptr;
}

int VideoOutDriver::Impl::SetFlipMaster(int slave_handle, int master_handle) {
	Common::LockGuard lock(m_mutex);
	if (!IsOpenedLocked(slave_handle) || !IsOpenedLocked(master_handle)) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	auto& slave  = m_video_out_ctx[slave_handle];
	auto& master = m_video_out_ctx[master_handle];
	if (&slave == &master) {
		return VIDEO_OUT_ERROR_UNSUPPORTED_OPERATION;
	}
	Common::LockGuard first_lock(m_video_out_ctx[std::min(slave_handle, master_handle)].mutex);
	Common::LockGuard second_lock(m_video_out_ctx[std::max(slave_handle, master_handle)].mutex);
	if (slave.master != nullptr || slave.slave_count != 0 || master.master != nullptr) {
		return VIDEO_OUT_ERROR_UNSUPPORTED_OPERATION;
	}
	if (slave.flip_status.flipPendingNum != 0 || master.flip_status.flipPendingNum != 0) {
		return VIDEO_OUT_ERROR_RESOURCE_BUSY;
	}
	slave.master = &master;
	master.slave_count++;
	return OK;
}

void VideoOutDriver::Impl::VblankBegin() {
	Common::LockGuard lock(m_mutex);

	for (int i = 1; i < VIDEO_OUT_NUM_MAX; i++) {
		auto& ctx = m_video_out_ctx[i];
		if (ctx.opened) {
			ctx.mutex.Lock();
			TriggerVideoOutEvents(ctx, VideoOutEventKind::PreVblankStart,
			                      reinterpret_cast<void*>(++ctx.pre_vblanks));
			ctx.mutex.Unlock();
		}
	}
}

void VideoOutDriver::Impl::VblankEnd() {
	Common::LockGuard lock(m_mutex);

	for (int i = 1; i < VIDEO_OUT_NUM_MAX; i++) {
		auto& ctx = m_video_out_ctx[i];
		if (ctx.opened) {
			ctx.mutex.Lock();
			ctx.vblank_status.count++;
			ctx.vblank_status.processTime        = LibKernel::KernelGetProcessTime();
			ctx.vblank_status.reserved           = LibKernel::KernelReadTsc();
			ctx.vblank_status.processTimeCounter = LibKernel::KernelGetProcessTimeCounter();

			TriggerVideoOutEvents(ctx, VideoOutEventKind::Vblank,
			                      reinterpret_cast<void*>(ctx.vblank_status.count));
			ctx.vblank_cond.SignalAll();
			ctx.mutex.Unlock();
		}
	}
}

// KYTY_VBLANK_FINE divides the period at every flip rate. KYTY_VBLANK_FLIP0 (where the first does
// not divide) and KYTY_FLIP_ON_READY change something only while every open port has flip rate 0,
// asked for by the title and applied (KYTY_FLIP_RATE may apply another one).
PacingState VideoOutDriver::Impl::ReadPacing(const PacingSettings& settings, uint32_t vblank_hz) {
	namespace Grid   = Common::VblankGrid;
	const bool carrier = Common::AbSwitch::Enabled(Grid::FLIP0_AB_BIT);
	const bool flip0   = settings.flip0.hz != 0 && (!settings.flip0.ab || carrier);
	const bool ready   = settings.on_ready == Grid::OnReady::On ||
	                   (settings.on_ready == Grid::OnReady::Ab &&
	                    Common::AbSwitch::Enabled(Grid::ON_READY_AB_BIT));
	PacingState state;
	if (settings.fine.hz != 0 && (!settings.fine.ab || carrier)) {
		state.divisor = Grid::Divisor(settings.fine.hz, vblank_hz);
		state.fine    = state.divisor > 1;
	}
	if ((!flip0 || state.fine) && !ready) {
		return state;
	}
	if (!EveryOpenPortAtFlipRateZero()) {
		return state;
	}
	if (flip0 && !state.fine) {
		state.divisor = Grid::Divisor(settings.flip0.hz, vblank_hz);
		state.events  = settings.flip0.events && state.divisor > 1;
	}
	state.on_ready = ready;
	return state;
}

bool VideoOutDriver::Impl::EveryOpenPortAtFlipRateZero() {
	bool              any_open = false;
	bool              all_zero = true;
	Common::LockGuard lock(m_mutex);
	for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
		auto& ctx = m_video_out_ctx[handle];
		if (ctx.opened) {
			Common::LockGuard port(ctx.mutex);
			any_open = true;
			all_zero &= ctx.flip_rate == 0 && ctx.requested_flip_rate == 0;
		}
	}
	return any_open && all_zero;
}

bool VideoOutDriver::Impl::EarlyEventActive() {
	const auto& early = GetPacingSettings().early;
	if (!early.on) [[likely]] {
		return false;
	}
	if (early.ab && !Common::AbSwitch::Enabled(Common::VblankGrid::EARLY_AB_BIT)) {
		return false;
	}
	return EveryOpenPortAtFlipRateZero();
}

void VideoOutDriver::Impl::TellFlipEarly(int handle, uint64_t request_id) {
	auto* cfg = Get(handle);
	if (cfg == nullptr) {
		return; // Closed since the request: Cancel removed it.
	}
	Common::LockGuard lock(cfg->mutex);
	m_flip_queue.TellEarly(*cfg, request_id);
}

void VideoOutDriver::Impl::PresentThread(std::stop_token token) {
	using Clock    = std::chrono::steady_clock;
	namespace Grid = Common::VblankGrid;
	using Counter  = Common::DebugCounters::Counter;

	// KYTY_VBLANK_FINE, KYTY_VBLANK_FLIP0 and KYTY_FLIP_ON_READY. With none set, `pacing` stays
	// {1, false, false, false}, every tick is a vblank tick one period after the last and the
	// thread sleeps as it always did.
	const PacingSettings& settings = GetPacingSettings();
	PacingState           pacing;
	Grid::Grid            grid;
	bool                  vblank_tick = true;
	Clock::time_point     last_flip {};
	// The schedule time of the tick to come (during a tick: of that tick): the sum of the waits
	// Grid::Next gave so far. The flip queue marks a flip with it; KYTY_VBLANK_FINE's flip rule
	// measures the distance between two flips on it.
	std::chrono::nanoseconds grid_tick {0};
	const auto               publish = [&](std::chrono::nanoseconds period) {
		m_flip_queue.SetGrid(grid_tick, pacing.fine ? period : std::chrono::nanoseconds {0});
	};

	std::chrono::nanoseconds total_wait {};
	while (!token.stop_requested()) {
		// Read per vblank: KYTY_VBLANK_ALT can switch the rate at run time (emulatorConfig.cpp).
		const uint32_t vblank_hz   = Config::GetVblankFrequency();
		const auto     period      = Clock::duration(std::chrono::seconds(1)) / vblank_hz;
		const auto     sleep_begin = Clock::now();
		bool           woken       = false;
		if (total_wait.count() > 0) {
			if (pacing.on_ready) [[unlikely]] {
				woken = m_flip_queue.WaitReady(total_wait);
			} else {
				Common::Thread::SleepNano(static_cast<uint64_t>(total_wait.count()));
			}
		}
		if (token.stop_requested()) {
			break;
		}
		const auto frame_begin = Clock::now();
		total_wait -= frame_begin - sleep_begin;

		if (woken) [[unlikely]] {
			// KYTY_FLIP_ON_READY: not a tick. A flip became ready; it goes out now unless the flip
			// rate is no longer 0 or the last flip went out less than a vblank period ago. The
			// next tick stays where it was.
			Common::DebugCounters::Add(Counter::FlipReadyWakes);
			pacing = ReadPacing(settings, vblank_hz);
			m_flip_queue.WakeOnReady(pacing.on_ready);
			publish(period); // A flip presented now is marked with the tick to come.
			if (pacing.on_ready && Grid::OnReadyDue(frame_begin - last_flip, period) &&
			    m_flip_queue.Flip()) {
				last_flip = frame_begin;
				Common::DebugCounters::Add(Counter::FlipReadyFlips);
			}
			total_wait -= Clock::now() - frame_begin;
			continue;
		}
		if (!vblank_tick) [[unlikely]] {
			// KYTY_VBLANK_FINE, KYTY_VBLANK_FLIP0: a tick between two vblanks. It presents a ready
			// flip that is due, with its flip event and flip status, and nothing else: no vblank
			// is counted or announced. If the switch stopped dividing since this tick was planned
			// (KYTY_VBLANK_FLIP0: the flip rate left 0; either: its bit was cleared), it presents
			// nothing either, and the vblank tick follows at its own time.
			pacing = ReadPacing(settings, vblank_hz);
			m_flip_queue.WakeOnReady(pacing.on_ready);
			publish(period);
			Common::DebugCounters::Add(Counter::VblankFineTicks);
			if (pacing.divisor > 1 && m_flip_queue.Flip()) {
				last_flip = frame_begin;
				Common::DebugCounters::Add(Counter::VblankFineFlips);
			}
			const auto next = grid.Next(period, pacing.divisor);
			vblank_tick     = next.vblank;
			grid_tick += next.wait;
			publish(period);
			total_wait += next.wait - (Clock::now() - frame_begin);
			if (total_wait.count() < 0) {
				Common::DebugCounters::Add(Counter::LateVblanks);
			}
			continue;
		}

		publish(period);
		VblankBegin();
		bool presented = m_flip_queue.Flip();
		if (presented) {
			last_flip = frame_begin;
		}
		if (!presented && m_presenter.NeedsSystemOverlayRefresh()) {
			if (!m_presenter.PresentLastFrame()) {
				m_presenter.Present(m_presenter.PrepareBlankFrame(width, height, true));
			}
			presented = true;
		}
		if (!presented && total_wait.count() < 0) {
			bool any_open = false;
			{
				Common::LockGuard lock(m_mutex);
				for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
					any_open |= m_video_out_ctx[handle].opened;
				}
			}
			if (!any_open) {
				m_presenter.Present(m_presenter.PrepareBlankFrame(width, height, true));
			}
		}
		VblankEnd();
		if (Common::FrameTrace::Open()) {
			uint64_t count = 0;
			{
				Common::LockGuard lock(m_mutex);
				for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
					if (m_video_out_ctx[handle].opened) {
						count = m_video_out_ctx[handle].vblank_status.count;
						break;
					}
				}
			}
			Common::FrameTrace::Note(Common::FrameTrace::Event::Vblank, count, presented ? 1 : 0);
		}

		if (settings.Any()) [[unlikely]] {
			// The flip rate and the carrier bits as they are now: a change acts from the next
			// tick on (Grid::Next keeps the vblank ticks one period apart through it).
			pacing = ReadPacing(settings, vblank_hz);
			m_flip_queue.WakeOnReady(pacing.on_ready);
		}
		// With ",events" the fine ticks are vblank ticks: the period itself is divided.
		const auto next = pacing.events ? grid.Next(period / pacing.divisor, 1)
		                                : grid.Next(period, pacing.divisor);
		vblank_tick     = next.vblank;
		grid_tick += next.wait;
		publish(period);
		total_wait += next.wait - (Clock::now() - frame_begin);
		if (total_wait.count() < 0) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::LateVblanks);
		}
	}
}

bool FlipQueue::Reserve(VideoOutConfig& cfg, int index, int64_t flip_arg, FlipRequestSource source,
                        bool early, uint64_t& request_id) {
	Common::LockGuard lock(m_mutex);

	// A newer slave request replaces the one not yet captured by a master flip.
	if (cfg.master != nullptr) {
		for (auto* queue: {&m_requests, &m_cpu_requests}) {
			for (auto it = queue->begin(); it != queue->end();) {
				if (it->cfg != &cfg || it->group != 0) {
					++it;
					continue;
				}
				cfg.flip_status.flipPendingNum--;
				cfg.flip_status.gcQueueNum -= it->source == FlipRequestSource::GpuEop;
				if (it->state == RequestState::Ready) {
					m_presenter.Discard(*it->frame);
					it = queue->erase(it);
				} else {
					auto cancelled = it++;
					m_cancelled_requests.splice(m_cancelled_requests.end(), *queue, cancelled);
				}
			}
		}
		SignalDoneLocked();
	}
	// The requests in the queue: the pending ones and those the title was told of already.
	if (static_cast<size_t>(cfg.flip_status.flipPendingNum) + cfg.told_in_flight >=
	    VIDEO_OUT_FLIP_QUEUE_CAPACITY) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::FlipsRejected);
		return false;
	}
	auto& pending = source == FlipRequestSource::GpuEop ? m_requests : m_cpu_requests;

	Request r {};
	r.id         = m_next_request_id++;
	r.group      = cfg.master == nullptr ? r.id : 0;
	r.cfg        = &cfg;
	r.master     = cfg.master;
	r.generation = cfg.generation;
	r.index      = index;
	r.flip_arg   = flip_arg;
	r.submit_ptc = LibKernel::KernelGetProcessTimeCounter();
	r.source     = source;
	r.state      = RequestState::Reserved;
	r.early      = early;
	if (cfg.slave_count != 0) {
		for (auto* queue: {&m_requests, &m_cpu_requests}) {
			for (auto& slave: *queue) {
				if (slave.master == &cfg && slave.group == 0) {
					slave.group = r.id;
				}
			}
		}
	}

	pending.push_back(r);
	request_id = r.id;
	Common::FrameTrace::Note(Common::FrameTrace::Event::FlipRequest, r.id,
	                         source == FlipRequestSource::GpuEop ? 1 : 0);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::FlipsRequested);
	Common::ThreadSampler::NoteFlip(); // KYTY_STALL_DUMPS watchdog.

	cfg.flip_status.flipPendingNum++;
	cfg.flip_status.submitProcessTimeCounter = r.submit_ptc;
	if (source == FlipRequestSource::GpuEop) {
		cfg.flip_status.gcQueueNum++;
	}
	if (Common::DebugCounters::Enabled()) {
		const auto belongs   = [&cfg](const auto& request) { return request.cfg == &cfg; };
		const auto in_flight = static_cast<uint32_t>(
		    std::count_if(m_requests.begin(), m_requests.end(), belongs) +
		    std::count_if(m_cpu_requests.begin(), m_cpu_requests.end(), belongs));
		cfg.in_flight_max = std::max(cfg.in_flight_max, in_flight);
		Common::DebugCounters::NoteMax(Common::DebugCounters::RowMax::FlipsInFlight, in_flight);
	}

	return true;
}

void FlipQueue::TellLocked(VideoOutConfig& cfg, Request& r) {
	r.tell_seq = ++cfg.tells;
	cfg.flip_status.count++;
	cfg.flip_status.processTime              = LibKernel::KernelGetProcessTime();
	cfg.flip_status.processTimeCounter       = LibKernel::KernelGetProcessTimeCounter();
	cfg.flip_status.submitProcessTimeCounter = r.submit_ptc;
	cfg.flip_status.flipArg                  = r.flip_arg;
	cfg.flip_status.currentBuffer            = r.index;
	cfg.flip_status.flipPendingNum--;
	cfg.flip_status.gcQueueNum -= r.source == FlipRequestSource::GpuEop;
	TriggerVideoOutEvents(cfg, VideoOutEventKind::Flip, reinterpret_cast<void*>(r.flip_arg));
}

void FlipQueue::TellEarly(VideoOutConfig& cfg, uint64_t request_id) {
	using Common::DebugCounters::Counter;
	Common::LockGuard lock(m_mutex);
	const auto        request = std::find_if(m_requests.begin(), m_requests.end(),
	                                         [request_id](const auto& r) { return r.id == request_id; });
	if (request == m_requests.end() || !request->early || request->cfg != &cfg ||
	    request->generation != cfg.generation) {
		return; // Not asked for, or cancelled while it was prepared.
	}
	uint32_t in_flight    = 0;
	uint32_t untold_older = 0;
	for (const auto* queue: {&m_requests, &m_cpu_requests}) {
		for (const auto& r: *queue) {
			if (r.cfg == &cfg) {
				in_flight++;
				untold_older += r.id < request_id && !r.told ? 1 : 0;
			}
		}
	}
	const bool synchronized =
	    request->master != nullptr || request->group != request->id || cfg.slave_count != 0;
	if (!Common::VblankGrid::EarlyTellAtRequest(request->early,
	                                            request->source == FlipRequestSource::GpuEop,
	                                            synchronized, untold_older)) {
		Common::DebugCounters::Add(Counter::FlipEventsEarlyHeld);
		return; // Told at its present, behind the older ones.
	}
	request->told = true;
	cfg.told_in_flight++;
	TellLocked(cfg, *request);
	Common::FrameTrace::Note(Common::FrameTrace::Event::FlipEventEarly, request_id, in_flight);
	Common::DebugCounters::Add(Counter::FlipEventsEarly);
}

bool FlipQueue::HasSlot(VideoOutConfig& cfg, uint32_t flips) {
	Common::LockGuard lock(m_mutex);
	// Prepared requests only: their presents need nothing more of the command processor. A port
	// with a flip master or slaves is not held: its flips can wait for a CPU flip that the GPU
	// thread still has to prepare.
	const auto in_flight = static_cast<uint32_t>(std::count_if(
	    m_requests.begin(), m_requests.end(), [&cfg](const auto& r) { return r.cfg == &cfg; }));
	const bool free      = cfg.master != nullptr || cfg.slave_count != 0 ||
	                  Common::VblankGrid::EarlySlotFree(in_flight, flips);
	m_slot_waiting = !free;
	return free;
}

uint32_t FlipQueue::InFlight(VideoOutConfig& cfg) {
	Common::LockGuard lock(m_mutex);
	const auto        belongs = [&cfg](const auto& request) { return request.cfg == &cfg; };
	return static_cast<uint32_t>(
	    std::count_if(m_requests.begin(), m_requests.end(), belongs) +
	    std::count_if(m_cpu_requests.begin(), m_cpu_requests.end(), belongs));
}

FlipQueue::~FlipQueue() {
	for (auto* queue: {&m_requests, &m_cpu_requests, &m_cancelled_requests}) {
		for (auto& request: *queue) {
			if (request.frame != nullptr) {
				m_presenter.Discard(*request.frame);
			}
		}
	}
}

void FlipQueue::Cancel(VideoOutConfig& cfg) {
	std::vector<Graphics::Presenter::Frame*> frames;
	m_mutex.Lock();
	while (std::any_of(m_requests.begin(), m_requests.end(), [&cfg](const auto& r) {
		return r.cfg == &cfg && r.state == RequestState::Presenting;
	})) {
		m_done_cond_var.Wait(&m_mutex);
	}
	for (auto* queue: {&m_requests, &m_cpu_requests}) {
		for (auto it = queue->begin(); it != queue->end();) {
			if (it->cfg != &cfg) {
				++it;
				continue;
			}
			if (it->state == RequestState::Reserved) {
				auto cancelled = it++;
				m_cancelled_requests.splice(m_cancelled_requests.end(), *queue, cancelled);
				continue;
			}
			if (it->frame != nullptr) {
				frames.push_back(it->frame);
			}
			it = queue->erase(it);
		}
	}
	SignalDoneLocked();
	m_submit_slot_cond_var.SignalAll();
	m_mutex.Unlock();
	for (auto* frame: frames) {
		m_presenter.Discard(*frame);
	}
	Common::LockGuard lock(cfg.mutex);
	cfg.flip_status.flipPendingNum = 0;
	cfg.flip_status.gcQueueNum     = 0;
	cfg.told_in_flight             = 0;
}

void FlipQueue::Prepare(uint64_t request_id, Graphics::CommandBuffer& buffer) {
	VideoOutConfig* cfg        = nullptr;
	uint64_t        generation = 0;
	int             index      = 0;
	{
		Common::LockGuard lock(m_mutex);
		auto              request = std::find_if(m_requests.begin(), m_requests.end(),
		                                         [request_id](const auto& r) { return r.id == request_id; });
		if (request == m_requests.end()) {
			auto pending = std::find_if(m_cpu_requests.begin(), m_cpu_requests.end(),
			                            [request_id](const auto& r) { return r.id == request_id; });
			if (pending == m_cpu_requests.end()) {
				return; // Cancelled before recording; Complete releases it.
			}
			request = m_requests.insert(m_requests.end(), *pending);
			m_cpu_requests.erase(pending);
		}
		cfg        = request->cfg;
		generation = request->generation;
		index      = request->index;
	}

	bool                special = IsSpecialBufferIndex(index);
	Graphics::ImageInfo source_info;
	bool                current             = false;
	bool                premultiplied_alpha = false;
	uint64_t            video_out_format    = 0;
	bool                headset             = false;
	{
		Common::LockGuard lock(cfg->mutex);
		current = cfg->generation == generation;
		headset = cfg->bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN;
		special = special || (headset && !cfg->buffers[index].Occupied());
		if (current && !special) {
			const auto& surface = cfg->buffers[index];
			if (!surface.Occupied()) {
				EXIT("cannot prepare flip from an unregistered surface, id=%" PRIu64 " index=%d\n",
				     request_id, index);
			}
			const auto& group   = cfg->groups[surface.group_index];
			source_info         = group.ImageInfo(surface);
			video_out_format    = group.attribute.pixel_format;
			premultiplied_alpha = (group.attribute.option &
			                       VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED) != 0;
		}
	}
	if (!current) {
		Common::LockGuard lock(m_mutex);
		const auto        request =
		    std::find_if(m_requests.begin(), m_requests.end(),
		                 [request_id](const auto& r) { return r.id == request_id; });
		if (request != m_requests.end()) {
			m_cancelled_requests.splice(m_cancelled_requests.end(), m_requests, request);
		}
		return;
	}
	Graphics::Presenter::Frame* frame = nullptr;
	if (special) {
		frame = &m_presenter.PrepareBlankFrame(m_width, m_height,
		                                       index == VIDEO_OUT_BUFFER_INDEX_BLACK, &buffer);
	} else {
		frame = &m_presenter.PrepareFrame(buffer, source_info, video_out_format, headset);
		if (headset) {
			g_headset_mirror = true;
		}
	}

	Common::LockGuard lock(m_mutex);
	auto              prepared = std::find_if(m_requests.begin(), m_requests.end(),
	                                          [request_id](const auto& r) { return r.id == request_id; });
	if (prepared == m_requests.end()) {
		prepared = std::find_if(m_cancelled_requests.begin(), m_cancelled_requests.end(),
		                        [request_id](const auto& r) { return r.id == request_id; });
	}
	prepared->frame               = frame;
	prepared->premultiplied_alpha = premultiplied_alpha;
}

void FlipQueue::Complete(uint64_t request_id) {
	m_mutex.Lock();
	auto request = std::find_if(m_requests.begin(), m_requests.end(),
	                            [request_id](const auto& r) { return r.id == request_id; });
	if (request != m_requests.end()) {
		request->state = RequestState::Ready;
		m_mutex.Unlock();
		Common::FrameTrace::Note(Common::FrameTrace::Event::FlipReady, request_id);
		if (m_wake_on_ready.load(std::memory_order_relaxed)) [[unlikely]] {
			m_ready_event.Set(); // KYTY_FLIP_ON_READY: the present thread presents it.
		}
		return;
	}
	auto  cancelled = std::find_if(m_cancelled_requests.begin(), m_cancelled_requests.end(),
	                               [request_id](const auto& r) { return r.id == request_id; });
	auto* frame     = cancelled->frame;
	m_cancelled_requests.erase(cancelled);
	m_done_cond_var.SignalAll();
	m_mutex.Unlock();
	if (frame != nullptr) {
		m_presenter.Discard(*frame);
	}
}

void FlipQueue::WaitForSubmitSlot(VideoOutConfig& cfg) {
	Common::LockGuard lock(m_mutex);
	auto              belongs_to_port = [&cfg](const auto& request) { return request.cfg == &cfg; };
	while (std::count_if(m_requests.begin(), m_requests.end(), belongs_to_port) +
	           std::count_if(m_cpu_requests.begin(), m_cpu_requests.end(), belongs_to_port) >=
	       VIDEO_OUT_FLIP_QUEUE_CAPACITY) {
		if (m_requests.empty()) {
			EXIT("video-out queue is saturated by CPU flips queued behind the current EOP\n");
		}
		m_submit_slot_cond_var.Wait(&m_mutex);
	}
}

void FlipQueue::SignalDoneLocked() {
	m_done_cond_var.SignalAll();
	// A stalled GPU cannot drain and shut down without re-checking under m_mutex, so it is alive
	// here.
	if (m_gpu_waiting || m_slot_waiting) {
		m_gpu_waiting  = false;
		m_slot_waiting = false;
		m_presenter.Renderer().GetGpu().Wake();
	}
}

// A display buffer is safe for rendering once it is neither displayed nor waiting to be.
bool FlipQueue::IsSafeForRendering(VideoOutConfig& cfg, int index) {
	Common::LockGuard lock(m_mutex);
	auto matches = [&cfg, index](const auto& r) { return r.cfg == &cfg && r.index == index; };
	bool safe    = cfg.shown_buffer != index &&
	            std::none_of(m_requests.begin(), m_requests.end(), matches) &&
	            std::none_of(m_cpu_requests.begin(), m_cpu_requests.end(), matches);
	// Run-ahead: Prepare records the copy of a display buffer into a presenter frame in the flip's
	// own command buffer, so later GPU writes cannot reach what is shown. Once every flip of the
	// buffer is prepared, only the queue depth bounds how far the GPU runs ahead of the display.
	if (!safe && Common::AbSwitch::Enabled(Common::AbSwitch::FLIP_RUNAHEAD)) {
		constexpr ptrdiff_t RUNAHEAD_FLIPS = 1;
		safe                               = std::count_if(m_requests.begin(), m_requests.end(),
		                                                   [&cfg](const auto& r) { return r.cfg == &cfg; }) <= RUNAHEAD_FLIPS &&
		       std::none_of(m_cpu_requests.begin(), m_cpu_requests.end(), matches) &&
		       std::none_of(m_requests.begin(), m_requests.end(),
		                    [&](const auto& r) { return matches(r) && r.frame == nullptr; });
	}
	m_gpu_waiting = !safe;
	return safe;
}

bool FlipQueue::Flip() {
	KYTY_PROFILER_BLOCK("FlipQueue::Flip");

	m_mutex.Lock();
	const auto owner = std::find_if(m_requests.begin(), m_requests.end(),
	                                [](const auto& r) { return r.group == r.id; });
	if (owner == m_requests.end()) {
		m_mutex.Unlock();
		return false;
	}
	const uint64_t group = owner->id;
	if (std::any_of(m_cpu_requests.begin(), m_cpu_requests.end(),
	                [group](const auto& r) { return r.group == group; }) ||
	    std::any_of(m_requests.begin(), m_requests.end(), [group](const auto& r) {
		    return r.group == group && r.state != RequestState::Ready;
	    })) {
		m_mutex.Unlock();
		return false;
	}
	std::array<Request, VideoOutDriver::Impl::VIDEO_OUT_BUSES.size()> requests {};
	size_t                                                            count = 0;
	for (auto& request: m_requests) {
		if (request.group == group) {
			EXIT_IF(count == requests.size());
			request.state     = RequestState::Presenting;
			requests[count++] = request;
		}
	}
	m_mutex.Unlock();

	// Present and complete the whole group at one Vblank, taking the port locks in bus order. The
	// present runs without them: Cancel waits for Presenting requests, so their frames and ports
	// stay valid.
	std::sort(requests.begin(), requests.begin() + count,
	          [](const auto& a, const auto& b) { return a.cfg->bus < b.cfg->bus; });
	const int64_t grid_tick   = m_grid_tick.load(std::memory_order_relaxed);
	const int64_t fine_period = m_fine_period.load(std::memory_order_relaxed);
	bool                                                                                 due = true;
	std::array<Graphics::Presenter::Layer, VideoOutDriver::Impl::VIDEO_OUT_BUSES.size()> layers {};
	size_t                      layer_count = 0;
	Graphics::Presenter::Frame* hidden      = nullptr; // The main port behind the headset image.
	for (size_t i = 0; i < count; i++) {
		auto&             r = requests[i];
		Common::LockGuard lock(r.cfg->mutex);
		due &= r.cfg->generation == r.generation;
		if (r.id == group) {
			due &= IsFlipDueLocked(*r.cfg, grid_tick, fine_period);
		}
		if (r.cfg->bus == VIDEO_OUT_BUS_TYPE_MAIN &&
		    g_headset_mirror.load(std::memory_order_relaxed)) {
			hidden = r.frame;
		} else {
			const bool headset    = r.cfg->bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN;
			layers[layer_count++] = {r.frame, headset ? VIDEO_OUT_BUS_TYPE_MAIN : r.cfg->bus,
			                         r.premultiplied_alpha};
		}
	}
	if (due) {
		if (hidden != nullptr) {
			m_presenter.Discard(*hidden);
		}
		if (layer_count != 0) {
			m_presenter.Present(std::span(layers.data(), layer_count));
		}
		if (requests[0].cfg->bus == 0) {
			Common::FrameTrace::Note(Common::FrameTrace::Event::FlipPresented, group);
			Graphics::PerformanceOverlayRecordFlip(m_width, m_height);
			if (tracy::ProfilerAvailable()) {
				FrameMarkNamed("guest flip");
			}
		}
	}

	for (size_t i = 0; i < count; i++) {
		requests[i].cfg->mutex.Lock();
	}
	m_mutex.Lock();
	for (auto it = m_requests.begin(); it != m_requests.end();) {
		if (it->group != group) {
			++it;
			continue;
		}
		if (!due) {
			it++->state = RequestState::Ready;
			continue;
		}
		auto& r = *it;
		r.cfg->flip_vblank  = r.cfg->vblank_status.count;
		r.cfg->flip_grid    = grid_tick;
		r.cfg->shown_buffer = r.index;
		if (r.told) {
			// KYTY_FLIP_EVENT_EARLY: the title has this flip's event and status since its request.
			EXIT_IF(r.cfg->told_in_flight == 0);
			r.cfg->told_in_flight--;
		} else {
			TellLocked(*r.cfg, r);
		}
		r.cfg->presented_arg = r.flip_arg;
		if (r.tell_seq != ++r.cfg->presents) {
			r.cfg->order_errors++;
		}
		it = m_requests.erase(it);
	}
	SignalDoneLocked();
	m_submit_slot_cond_var.SignalAll();
	m_mutex.Unlock();
	for (size_t i = count; i != 0; i--) {
		requests[i - 1].cfg->mutex.Unlock();
	}
	if (due) {
		Graphics::RenderDocOnGuestFlip(m_presenter.Renderer());
		if (Config::GraphicsDebugDumpEnabled() &&
		    Config::GetPrintfDirection() != Config::LogDirection::Silent) {
			LOGF("Flip done: %d\n", requests[0].index);
		}
	}
	return due;
}

KYTY_SYSV_ABI int VideoOutSetFlipMaster(int slave_handle, int master_handle) {
	PRINT_NAME();
	return DriverState().SetFlipMaster(slave_handle, master_handle);
}

KYTY_SYSV_ABI void VideoOutAddBufferAttributeOption(VideoOutBufferAttribute2* attribute,
                                                    uint64_t                  option) {
	PRINT_NAME();
	EXIT_IF(attribute == nullptr);
	attribute->option |= option;
}

KYTY_SYSV_ABI int VideoOutOpen(int user_id, int bus_type, int index, const void* param) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(user_id != 255 && user_id != 0);
	LOGF("\t param = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(param));

	return DriverState().Open(bus_type, index);
}

KYTY_SYSV_ABI int VideoOutClose(int handle) {
	PRINT_NAME();

	return DriverState().Close(handle) ? OK : VIDEO_OUT_ERROR_INVALID_HANDLE;
}

KYTY_SYSV_ABI void VideoOutSetBufferAttribute2(VideoOutBufferAttribute2* attribute,
                                               uint64_t pixel_format, uint32_t tiling_mode,
                                               uint32_t width, uint32_t height, uint64_t option,
                                               uint32_t dcc_control,
                                               uint64_t dcc_cb_register_clear_color) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(attribute == nullptr);

	LOGF("\t pixel_format                = %016" PRIx64 "\n"
	     "\t tiling_mode                 = %" PRIu32 "\n"
	     "\t width                       = %" PRIu32 "\n"
	     "\t height                      = %" PRIu32 "\n"
	     "\t option                      = %016" PRIx64 "\n"
	     "\t dcc_control                 = %08" PRIx32 "\n"
	     "\t dcc_cb_register_clear_color = %016" PRIx64 "\n",
	     pixel_format, tiling_mode, width, height, option, dcc_control,
	     dcc_cb_register_clear_color);

	memset(attribute, 0, sizeof(VideoOutBufferAttribute2));

	attribute->tiling_mode                 = tiling_mode;
	attribute->aspect_ratio                = 0;
	attribute->width                       = width;
	attribute->height                      = height;
	attribute->pitch_in_pixel              = 0;
	attribute->option                      = option;
	attribute->pixel_format                = pixel_format;
	attribute->dcc_cb_register_clear_color = dcc_cb_register_clear_color;
	attribute->dcc_control                 = dcc_control;
}

KYTY_SYSV_ABI int VideoOutSetFlipRate(int handle, int rate) {
	PRINT_NAME();

	LOGF("\trate = %d\n", rate);

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (rate < 0 || rate > 2) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	// Experiment: KYTY_FLIP_RATE=<0..2> replaces the rate the title asks for (0 = every vblank).
	static const int forced_rate = [] {
		const char* value = std::getenv("KYTY_FLIP_RATE");
		return value != nullptr && value[0] >= '0' && value[0] <= '2' ? value[0] - '0' : -1;
	}();
	Common::LockGuard lock(ctx->mutex);
	const int         applied = (forced_rate >= 0 ? forced_rate : rate);
	if (applied != ctx->flip_rate || rate != ctx->requested_flip_rate) {
		std::printf("video out: title sets flip rate %d, applied %d\n", rate, applied);
		std::fflush(stdout);
	}
	ctx->requested_flip_rate = rate;
	ctx->flip_rate           = applied;

	return OK;
}

KYTY_SYSV_ABI int VideoOutDeleteFlipEvent(EventQueue::KernelEqueue eq, int handle) {
	PRINT_NAME();
	return DeleteVideoOutEvent(handle, eq, VideoOutEventKind::Flip);
}

KYTY_SYSV_ABI int VideoOutAddFlipEvent(EventQueue::KernelEqueue eq, int handle, void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::Flip, udata);
}

KYTY_SYSV_ABI int VideoOutDeleteVblankEvent(EventQueue::KernelEqueue eq, int handle) {
	PRINT_NAME();
	return DeleteVideoOutEvent(handle, eq, VideoOutEventKind::Vblank);
}

KYTY_SYSV_ABI int VideoOutDeletePreVblankStartEvent(EventQueue::KernelEqueue eq, int handle) {
	PRINT_NAME();
	return DeleteVideoOutEvent(handle, eq, VideoOutEventKind::PreVblankStart);
}

KYTY_SYSV_ABI int VideoOutAddVblankEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                         void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::Vblank, udata);
}

KYTY_SYSV_ABI int VideoOutAddPreVblankStartEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                                 void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::PreVblankStart, udata);
}

KYTY_SYSV_ABI int VideoOutAddOutputModeEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                             void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::OutputMode, udata);
}

KYTY_SYSV_ABI int VideoOutRegisterBuffers2(int handle, int set_index, int buffer_index_start,
                                           const VideoOutBuffers* buffers, int buffer_num,
                                           const VideoOutBufferAttribute2* attribute, int category,
                                           void* option) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (buffers == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (attribute == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}

	if (set_index < 0 || set_index >= VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX ||
	    buffer_index_start < 0 || buffer_index_start >= VIDEO_OUT_BUFFER_NUM_MAX ||
	    buffer_num < 1 || buffer_num > VIDEO_OUT_BUFFER_NUM_MAX ||
	    buffer_index_start + buffer_num > VIDEO_OUT_BUFFER_NUM_MAX) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	LOGF("\t start_index    = %d\n"
	     "\t buffer_num     = %d\n"
	     "\t set_index      = %d\n"
	     "\t pixel_format   = 0x%016" PRIx64 "\n"
	     "\t tiling_mode    = %" PRIu32 "\n"
	     "\t aspect_ratio   = %" PRIu32 "\n"
	     "\t width          = %" PRIu32 "\n"
	     "\t height         = %" PRIu32 "\n"
	     "\t pitch_in_pixel = %" PRIu32 "\n"
	     "\t option         = %" PRIu64 "\n"
	     "\t category       = %d\n",
	     buffer_index_start, buffer_num, set_index, attribute->pixel_format, attribute->tiling_mode,
	     attribute->aspect_ratio, attribute->width, attribute->height, attribute->pitch_in_pixel,
	     attribute->option, category);
	std::printf("video out: set %d registers %d buffers of %" PRIu32 "x%" PRIu32 "\n", set_index,
	            buffer_num, attribute->width, attribute->height);
	std::fflush(stdout);

	if (option != nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}
	// The headset port takes reprojection buffers with a zeroed attribute. Each names its eye
	// texture, which is registered and flipped like a regular surface.
	const bool headset = ctx->bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN;
	if (headset != (category == VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_HMD2)) {
		return VIDEO_OUT_ERROR_INVALID_CATEGORY;
	}
	VideoOutBufferAttribute2                              headset_attribute {};
	std::array<VideoOutBuffers, VIDEO_OUT_BUFFER_NUM_MAX> headset_buffers {};
	if (headset) {
		for (int i = 0; i < buffer_num; i++) {
			Hmd2::ReprojectionSurface surface {};
			if (buffers[i].metadata != nullptr ||
			    !Hmd2::GetReprojectionSurface(buffers[i].data, surface) ||
			    (i != 0 && (surface.width != headset_attribute.width ||
			                surface.height != headset_attribute.height ||
			                surface.pixel_format != headset_attribute.pixel_format))) {
				return VIDEO_OUT_ERROR_INVALID_VALUE;
			}
			headset_attribute.pixel_format = surface.pixel_format;
			headset_attribute.width        = surface.width;
			headset_attribute.height       = surface.height;
			headset_buffers[i].data        = reinterpret_cast<const void*>(surface.address);
		}
		attribute = &headset_attribute;
		buffers   = headset_buffers.data();
		category  = VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED;
	}
	if (category != VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED &&
	    category != VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_COMPRESSED) {
		return VIDEO_OUT_ERROR_INVALID_CATEGORY;
	}

	BufferAttributeGroup group {
	    .attribute = *attribute,
	    .category  = category,
	    .occupied  = true,
	};
	std::vector<VideoOutBuffer> registrations;
	registrations.reserve(static_cast<size_t>(buffer_num));

	for (int i = 0; i < buffer_num; i++) {
		LOGF("\t buffers[%d]: data=%p metadata=%p\n", i, buffers[i].data, buffers[i].metadata);
		if (buffers[i].reserved[0] != nullptr || buffers[i].reserved[1] != nullptr) {
			LOGF("\t buffers[%d]: ignoring reserved fields {%p, %p}\n", i, buffers[i].reserved[0],
			     buffers[i].reserved[1]);
		}
		const auto data_address     = reinterpret_cast<uint64_t>(buffers[i].data);
		const auto metadata_address = reinterpret_cast<uint64_t>(buffers[i].metadata);
		registrations.push_back({
		    .group_index      = set_index,
		    .data_address     = data_address,
		    .metadata_address = metadata_address,
		});
		(void)group.ImageInfo(registrations.back());
	}

	Common::LockGuard lock(ctx->mutex);
	if (!ctx->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (ctx->groups[set_index].occupied) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	for (int i = 0; i < buffer_num; i++) {
		if (ctx->buffers[buffer_index_start + i].Occupied()) {
			return VIDEO_OUT_ERROR_SLOT_OCCUPIED;
		}
	}

	ctx->groups[set_index] = group;
	for (int i = 0; i < buffer_num; i++) {
		ctx->buffers[buffer_index_start + i] = registrations[static_cast<size_t>(i)];
		const auto& buffer                   = registrations[static_cast<size_t>(i)];
		LOGF("\tbuffers[%d] = %016" PRIx64 " metadata = %016" PRIx64 " dcc = %08" PRIx32 "\n",
		     buffer_index_start + i, buffer.data_address, buffer.metadata_address,
		     attribute->dcc_control);
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutSubmitChangeBufferAttribute2(int handle, int set_index,
                                                       const VideoOutBufferAttribute2* attribute,
                                                       void*                           option) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (attribute == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}
	if (set_index < 0 || set_index >= VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	if (option != nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}

	Common::LockGuard lock(ctx->mutex);
	const auto&       current = ctx->groups[set_index];
	if (!ctx->opened || !current.occupied) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	BufferAttributeGroup replacement {
	    .attribute = *attribute,
	    .category  = current.category,
	    .occupied  = true,
	};
	for (const auto& buffer: ctx->buffers) {
		if (buffer.group_index == set_index) {
			(void)replacement.ImageInfo(buffer);
		}
	}
	ctx->groups[set_index] = replacement;

	return OK;
}

KYTY_SYSV_ABI int VideoOutUnregisterBuffers(int handle, int set_index) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (set_index < 0 || set_index >= VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	Common::LockGuard lock(ctx->mutex);
	if (!ctx->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (!ctx->groups[set_index].occupied) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	ctx->groups[set_index] = BufferAttributeGroup {};
	for (auto& buffer: ctx->buffers) {
		if (buffer.group_index == set_index) {
			buffer = VideoOutBuffer {};
		}
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutSubmitFlip(int handle, int index, int flip_mode, int64_t flip_arg) {
	PRINT_NAME();

	auto&     driver     = DriverState();
	uint64_t  request_id = 0;
	const int result     = ReserveFlipRequest(driver, handle, index, flip_mode, flip_arg,
	                                          FlipRequestSource::Cpu, request_id);
	if (result == VIDEO_OUT_ERROR_INVALID_FLIP_MODE) {
		LOGF("\t unsupported flip_mode = %d\n", flip_mode);
	}
	if (result != OK) {
		return result;
	}
	driver.Renderer().GetGpu().SubmitFlipPreparation(request_id);

	return OK;
}

int VideoOutDriver::SubmitFlipFromGpu(Graphics::CommandBuffer& buffer, int handle, int index,
                                      int flip_mode, int64_t flip_arg, uint64_t& request_id) {
	EXIT_IF(buffer.IsInvalid());

	const int result = ReserveFlipRequest(*m_impl, handle, index, flip_mode, flip_arg,
	                                      FlipRequestSource::GpuEop, request_id);
	if (result != OK) {
		return result;
	}
	m_impl->GetFlipQueue().Prepare(request_id, buffer);
	// KYTY_FLIP_EVENT_EARLY: the copy of the display buffer is recorded; the title may be told.
	if (GetPacingSettings().early.on) [[unlikely]] {
		m_impl->TellFlipEarly(handle, request_id);
	}

	return OK;
}

bool VideoOutDriver::HasFlipSlot(int handle) {
	const auto& early = GetPacingSettings().early;
	if (!early.on) [[likely]] {
		return true;
	}
	if (!m_impl->EarlyEventActive()) {
		return true;
	}
	auto* cfg = m_impl->Get(handle);
	if (cfg == nullptr) {
		return true; // The flip itself reports the handle.
	}
	Common::LockGuard lock(cfg->mutex);
	return m_impl->GetFlipQueue().HasSlot(*cfg, early.flips);
}

bool VideoOutGetHostFlips(int handle, VideoOutHostFlips* flips) {
	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr || flips == nullptr) {
		return false;
	}
	Common::LockGuard lock(ctx->mutex);
	flips->told           = ctx->tells;
	flips->presented      = ctx->presents;
	flips->presented_arg  = ctx->presented_arg;
	flips->shown_buffer   = ctx->shown_buffer;
	flips->in_flight      = DriverState().GetFlipQueue().InFlight(*ctx);
	flips->in_flight_max  = ctx->in_flight_max;
	flips->told_in_flight = ctx->told_in_flight;
	flips->order_errors   = ctx->order_errors;
	return true;
}

void VideoOutDriver::PrepareFlip(uint64_t request_id, Graphics::CommandBuffer& buffer) {
	m_impl->GetFlipQueue().Prepare(request_id, buffer);
}

void VideoOutDriver::CompleteFlip(uint64_t request_id) {
	m_impl->GetFlipQueue().Complete(request_id);
}

void VideoOutDriver::WaitForSubmitSlot(int handle) {
	auto* cfg = m_impl->Get(handle);
	EXIT_IF(cfg == nullptr);
	m_impl->GetFlipQueue().WaitForSubmitSlot(*cfg);
}

bool VideoOutDriver::IsSafeForRendering(const uint64_t* label) {
	auto* ctx = m_impl->GetByLabel(label);
	EXIT_IF(ctx == nullptr);

	return m_impl->GetFlipQueue().IsSafeForRendering(*ctx, static_cast<int>(label - ctx->labels.data()));
}

uint64_t* VideoOutGetBufferLabels(int handle, int* bus) {
	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return nullptr;
	}

	*bus = ctx->bus;
	return ctx->labels.data();
}

KYTY_SYSV_ABI int VideoOutGetFlipStatus(int handle, VideoOutFlipStatus* status) {
	PRINT_NAME();
	KYTY_TIME_PROBE(FlipStatus, handle);

	if (status == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	*status = ctx->flip_status;
	ctx->mutex.Unlock();

	return OK;
}

KYTY_SYSV_ABI int VideoOutIsFlipPending(int handle) {
	PRINT_NAME();
	KYTY_TIME_PROBE(IsFlipPending, handle);

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	const int pending = ctx->flip_status.flipPendingNum;
	ctx->mutex.Unlock();

	if (Config::GraphicsDebugDumpEnabled()) {
		LOGF("\t flipPendingNum = %d\n", pending);
	}

	return pending;
}

KYTY_SYSV_ABI int VideoOutGetVblankStatus(int handle, VideoOutVblankStatus* status) {
	PRINT_NAME();
	KYTY_TIME_PROBE(VblankStatus, handle);

	if (status == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	*status = ctx->vblank_status;
	ctx->mutex.Unlock();

	return OK;
}

KYTY_SYSV_ABI int VideoOutGetEventId(const EventQueue::KernelEvent* ev) {
	PRINT_NAME();

	if (ev == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (ev->filter != EventQueue::KERNEL_EVFILT_VIDEO_OUT) {
		return VIDEO_OUT_ERROR_INVALID_EVENT;
	}

	switch (ev->ident) {
		case VIDEO_OUT_EVENT_FLIP:
		case VIDEO_OUT_EVENT_VBLANK:
		case VIDEO_OUT_EVENT_PRE_VBLANK_START:
		case VIDEO_OUT_EVENT_SET_MODE: return static_cast<int>(ev->ident);
		default: return VIDEO_OUT_ERROR_INVALID_EVENT;
	}
}

KYTY_SYSV_ABI int VideoOutGetEventData(const EventQueue::KernelEvent* ev, int64_t* data) {
	PRINT_NAME();

	if (ev == nullptr || data == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (ev->filter != EventQueue::KERNEL_EVFILT_VIDEO_OUT) {
		return VIDEO_OUT_ERROR_INVALID_EVENT;
	}

	uint64_t event_data = static_cast<uint64_t>(ev->data) >> 16u;
	if (ev->ident == VIDEO_OUT_EVENT_FLIP &&
	    (static_cast<uint64_t>(ev->data) & 0x8000000000000000ULL) != 0) {
		event_data |= 0xffff000000000000ULL;
	}

	*data = static_cast<int64_t>(event_data);

	return OK;
}

KYTY_SYSV_ABI int VideoOutGetEventCount(const EventQueue::KernelEvent* ev) {
	PRINT_NAME();

	if (ev == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (ev->filter != EventQueue::KERNEL_EVFILT_VIDEO_OUT) {
		return VIDEO_OUT_ERROR_INVALID_EVENT;
	}

	return static_cast<int>((static_cast<uint64_t>(ev->data) >> 12u) & 0xfu);
}

KYTY_SYSV_ABI int VideoOutWaitVblank(int handle) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	Common::LockGuard lock(ctx->mutex);
	const auto        count = ctx->vblank_status.count;
	while (ctx->opened && ctx->vblank_status.count == count) {
		ctx->vblank_cond.Wait(&ctx->mutex);
	}
	KYTY_TIME_PROBE(WaitVblank, handle);

	return OK;
}

KYTY_SYSV_ABI int VideoOutGetOutputStatus(int handle, VideoOutOutputStatus* status) {
	PRINT_NAME();

	if (status == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	auto& driver = DriverState();
	auto* ctx    = driver.Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	int32_t attribute  = 0x20000000; // Without a param file, HDR stays allowed.
	int32_t attribute3 = 0;
	Loader::SystemContentParamSfoGetInt("ATTRIBUTE", &attribute);
	Loader::SystemContentParamSfoGetInt("ATTRIBUTE3", &attribute3);
	const bool hdr_allowed = (attribute & 0x20000000) != 0;
	// A title sizes its output, and the range of its dynamic resolution, from this status. A screen
	// smaller than 4K reports 1080p, also to titles whose param.json does not enable resolution
	// detection: UFC 6 then renders its main menu with about a third less GPU work.
	// KYTY_OUTPUT_1080P=0 restores the console's rule (4K unless the title enables detection);
	// KYTY_OUTPUT_1080P=1 reports 1080p whatever the screen size.
	static const int output_1080p = [] {
		const char* value = std::getenv("KYTY_OUTPUT_1080P");
		return value == nullptr ? -1 : (value[0] == '1' ? 1 : 0);
	}();
	// KYTY_OUTPUT_RESOLUTION=<value> reports that value instead, to probe other output modes.
	static const int forced_resolution = [] {
		const char* value = std::getenv("KYTY_OUTPUT_RESOLUTION");
		return value != nullptr ? std::atoi(value) : -1;
	}();
	ctx->mutex.Lock();
	const bool detection    = output_1080p < 0 || (attribute3 & 4) != 0;
	const bool small_screen = driver.width < 3840 && driver.height < 2160;
	status->resolution      = (output_1080p == 1 || (detection && small_screen) ? 1u : 2u);
	if (forced_resolution >= 0) {
		status->resolution = static_cast<uint32_t>(forced_resolution);
	}
	static std::atomic_bool logged {false};
	if (!logged.exchange(true, std::memory_order_relaxed)) {
		std::printf("video out: output status reports resolution %" PRIu32 "\n",
		            status->resolution);
		std::fflush(stdout);
	}
	status->dynamicRange = hdr_allowed && driver.IsHdrSupported() ? 2u : 1u;
	status->refreshRate =
	    (ctx->output_mode == VIDEO_OUT_OUTPUT_MODE_119_88HZ || Config::GetVblankFrequency() >= 119
	         ? VIDEO_OUT_REFRESH_RATE_119_88HZ
	         : VIDEO_OUT_REFRESH_RATE_59_94HZ);
	status->flags       = 0;
	status->reserved[0] = 0;
	status->reserved[1] = 0;
	status->reserved[2] = 0;
	ctx->mutex.Unlock();

	return OK;
}

KYTY_SYSV_ABI int VideoOutAllowOutputResolutionWqhdDetection(int handle) {
	if (DriverState().Get(handle) == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	return OK;
}

KYTY_SYSV_ABI int VideoOutVrrPegToFixedRate(int handle, uint64_t arg1, uint64_t arg2) {
	PRINT_NAME();

	static std::atomic_bool logged {false};
	if (!logged.exchange(true, std::memory_order_relaxed)) {
		LOGF("\t handle = %d\n"
		     "\t arg1   = 0x%016" PRIx64 "\n"
		     "\t arg2   = 0x%016" PRIx64 "\n",
		     handle, arg1, arg2);
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutVrrUnpegFromFixedRate(int handle) {
	PRINT_NAME();

	static std::atomic_bool logged {false};
	if (!logged.exchange(true, std::memory_order_relaxed)) {
		LOGF("\t handle = %d\n", handle);
	}

	return OK;
}

static int ValidateOutputConfig(int handle, uint64_t mode, const VideoOutOutputOptions* options,
                                void* reserved_ptr, uint64_t reserved) {
	if (DriverState().Get(handle) == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (reserved_ptr != nullptr || reserved != 0) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	if (options != nullptr) {
		for (auto v: options->internalData) {
			if (v != 0) {
				return VIDEO_OUT_ERROR_INVALID_OPTION;
			}
		}
	}

	if (mode != VIDEO_OUT_OUTPUT_MODE_DEFAULT && mode != VIDEO_OUT_OUTPUT_MODE_119_88HZ &&
	    mode != Hmd2::OUTPUT_MODE_89_91HZ && mode != Hmd2::OUTPUT_MODE_119_88HZ) {
		return VIDEO_OUT_ERROR_UNSUPPORTED_OUTPUT_MODE;
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutInitializeOutputOptions(VideoOutOutputOptions* options) {
	PRINT_NAME();

	if (options == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	memset(options, 0, sizeof(VideoOutOutputOptions));

	return OK;
}

KYTY_SYSV_ABI int VideoOutIsOutputSupported(int handle, uint64_t mode,
                                            const VideoOutOutputOptions* options,
                                            void* reserved_ptr, uint64_t reserved) {
	PRINT_NAME();

	LOGF("\t mode = 0x%016" PRIx64 "\n", mode);

	int result = ValidateOutputConfig(handle, mode, options, reserved_ptr, reserved);
	if (result != OK) {
		return result;
	}

	if (mode == VIDEO_OUT_OUTPUT_MODE_119_88HZ) {
		return (Config::GetVblankFrequency() >= 119 ? VIDEO_OUT_TRUE : VIDEO_OUT_FALSE);
	}

	return VIDEO_OUT_TRUE;
}

KYTY_SYSV_ABI int VideoOutConfigureOutput(int handle, uint64_t mode,
                                          const VideoOutOutputOptions* options, void* reserved_ptr,
                                          uint64_t reserved) {
	PRINT_NAME();

	LOGF("\t mode = 0x%016" PRIx64 "\n", mode);

	int result = VideoOutIsOutputSupported(handle, mode, options, reserved_ptr, reserved);
	if (result < 0) {
		return result;
	}
	if (result == VIDEO_OUT_FALSE) {
		return VIDEO_OUT_ERROR_UNAVAILABLE_OUTPUT_MODE;
	}

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	ctx->output_mode = mode;
	TriggerVideoOutEvents(*ctx, VideoOutEventKind::OutputMode,
	                      reinterpret_cast<void*>(ctx->output_mode));
	ctx->mutex.Unlock();

	return OK;
}

KYTY_SYSV_ABI int VideoOutSetWindowModeMargins(int handle, int top, int bottom) {
	PRINT_NAME();

	[[maybe_unused]] auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	LOGF("\t top    = %d\n"
	     "\t bottom = %d\n",
	     top, bottom);

	return OK;
}

KYTY_SYSV_ABI int VideoOutLatencyControlWaitBeforeInput(int handle) {
	PRINT_NAME();

	[[maybe_unused]] auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutLatencyMeasureSetStartPoint(int handle, uint32_t point) {
	PRINT_NAME();

	[[maybe_unused]] auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	LOGF("\t point = %" PRIu32 "\n", point);

	return OK;
}

KYTY_SYSV_ABI int VideoOutColorSettingsSetGamma(VideoOutColorSettings* settings, float gamma) {
	PRINT_NAME();

	if (settings == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (gamma < 0.1f || gamma > 2.0f) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	settings->gamma = gamma;
	return OK;
}

KYTY_SYSV_ABI int VideoOutAdjustColor(int handle, const VideoOutColorSettings* settings) {
	PRINT_NAME();

	if (settings == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	return DriverState().Get(handle) == nullptr ? VIDEO_OUT_ERROR_INVALID_HANDLE : OK;
}

} // namespace Libs::VideoOut
