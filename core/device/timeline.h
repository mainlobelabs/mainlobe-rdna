/* timeline.h -- MAINLOBE: the GPU begin and end of every packet the engine queues, for a window of
 * steps (RADIANCE_TIMELINE=N[,SKIP]). Design, format and cost: mainlobe/TIMELINE.md.
 *
 * This is the half that needs no device: the switch, the window, each card's capture buffer and the
 * record format, so it is tested on the host (tests/timeline_test.cpp). The AQL backend gives each
 * packet a completion signal and reads the timestamps back (aql.cpp, "the kernel timeline"), the
 * run phase says which step and op a thread is issuing (Ctx::run_step, Ctx::issue_body), and the
 * engine opens the capture and writes it once the window's last step has committed
 * (engine_timeline.cpp).
 *
 * Off, every hook is behind on(): one relaxed load of a flag nothing sets.
 *
 * Threads: begin, arm and end run while no packet is being issued (bring-up, a test's own thread).
 * Records are taken by any thread issuing a packet, inside the queue lock it already holds; a
 * card's cursor is the only shared write.
 */
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {
namespace tl {

/* ------------------------------------------------------------------ the switch */
/* RADIANCE_TIMELINE=N[,SKIP], RADIANCE_TIMELINE_DIR and RADIANCE_TIMELINE_CAP, as given (null when
 * unset). `spec` unset, empty or "0" is off. Anything else must be N[,SKIP] with N > 0 and
 * SKIP >= 0, and a cap a positive count; otherwise `why` says what was refused. */
struct Config {
    bool        on = false;
    int         n = 0;              /* steps recorded */
    int         skip = 64;          /* steps before them */
    int64_t     cap = 0;            /* packets a card can hold */
    std::string dir = ".";
    std::string why;
};
Config parse(const char* spec, const char* dir, const char* cap);

/* The default cap: max(65536, N x 4096). A decode step at 8 users is ~1,500 packets a card. */
int64_t default_cap(int n);

/* ------------------------------------------------------------------ what a packet was */
enum : uint8_t { kKernel = 1, kBarrier = 2 };                              /* Rec::pk */
/* A barrier's job (Rec::what). */
enum : uint8_t { wNone = 0, wRecord, wWait, wDrain, wGate, wHold, wDmaIn, wDmaWait, wRideWait };
/* A pass's kind (Pass::kind). */
enum : uint8_t { kNone = 0, kPrompt, kDecode, kVerify, kMixed, kDraft, kGlue };
/* How a record is timed (Rec::src). */
enum : uint8_t {
    sOwn = 1,       /* a timeline signal, used once: read at collect */
    sPool,          /* an event-pool signal: copied when the pool recycles it, else read at collect */
    sDrain,         /* a host wait's signal: copied as the wait returns */
    sNone,          /* not timed (a link hold's counter) */
};
/* Where a record is (Rec::st): taken, noted, holding raw GPU ticks (copied from a signal about to
 * be reused) or system-clock ticks (the runtime's own reading), then ns or untimed. */
enum : uint8_t { stEmpty = 0, stNoted, stTicks, stSystem, stTimed, stUntimed };

const char* kind_name(uint8_t k);
const char* what_name(uint8_t w);

/* The step and pass a host thread is issuing for. */
struct Pass {
    int32_t step = -1;
    int32_t rows = 0;               /* the pass's token rows */
    int32_t seqs = 0;
    int8_t  draft = 0;              /* RadBatch::draft_pass: -1 the history pass, 2.. the rounds */
    uint8_t kind = kNone;
};
/* A pass's kind from its batch: phase (RAD_PHASE_*), draft pass and draft tokens a sequence. */
uint8_t pass_kind(int phase, int draft_pass, int n_spec);

/* One packet. `b` and `e` hold raw GPU ticks until collect, then ns on the system clock. */
struct Rec {
    uint64_t sig = 0;               /* the completion signal that times it */
    uint64_t kobj = 0;              /* kernel object; 0 for a barrier */
    uint64_t idx = 0;               /* the packet's index on its queue */
    int64_t  b = 0, e = 0;
    int32_t  step = -1;
    int32_t  op = -1;               /* the declared op it came from (a handle), -1 for none */
    int32_t  rows = 0, seqs = 0;
    uint32_t q = 0;                 /* the queue's id */
    int8_t   draft = 0;
    uint8_t  kind = kNone, pk = 0, what = wNone;
    uint8_t  ordered = 1;           /* the barrier bit */
    uint8_t  sys = 0;               /* bit 0 system-scope acquire, bit 1 system-scope release */
    uint8_t  src = 0;
    std::atomic<uint8_t> st{stEmpty};
};

/* A queue as the files name it. */
struct Queue {
    uint32_t    id = 0;
    int         lane = -1;          /* 0 or 1 for a rank's lanes, -1 otherwise */
    std::string role;               /* lane0, lane1, mover, xp, or q<id> */
};

/* One card's capture: `cap` records, and as many timeline signals, which the backend makes
 * (DeviceBackend::tl_open). Record i is timed by signal i when its packet had no signal. */
struct Card {
    int                         ord = -1;
    int64_t                     cap = 0;
    std::unique_ptr<Rec[]>      rec;
    std::unique_ptr<uint64_t[]> sig;
    std::atomic<int64_t>        n{0};           /* records taken, cap and over */
    /* Filled at collect, by the backend. */
    std::vector<Queue>          queues;
    std::unordered_map<uint64_t, std::string> kname;   /* kernel object -> short name */
    int64_t                     untimed = 0;
    /* Records read through the runtime whose raw ticks, converted as a recycled signal's are,
     * land more than a microsecond away: the check on the copies taken at recycle (0 expected). */
    int64_t                     raw_mismatch = 0;
    bool                        collected = false;
};

/* ------------------------------------------------------------------ the state */
enum : int { kOff = 0, kArmed, kRecording, kDone };

namespace detail {
extern std::atomic<int>     state;
extern std::atomic<int32_t> lo, hi;         /* the window, [lo, hi); hi falls when a card fills */
}

/* The step and op this thread is issuing for (Ctx::run_step, Ctx::issue_body, the scheduler). */
extern thread_local Pass    t_pass;
extern thread_local int32_t t_op;

/* Whether a capture is armed: from arm() until end(). The hooks' only test while off. */
inline bool on() { return detail::state.load(std::memory_order_relaxed) != kOff; }

/* Whether a packet this thread writes now is recorded: inside the window, or a thread with no step
 * while the window is open. */
inline bool want() {
    if (detail::state.load(std::memory_order_relaxed) != kRecording) return false;
    const int32_t s = t_pass.step;
    return s < 0 || (s >= detail::lo.load(std::memory_order_relaxed) &&
                     s < detail::hi.load(std::memory_order_relaxed));
}

/* Sets this thread's pass. The first pass of the window's first step opens it. */
void set_pass(const Pass& p);

/* A capture of `cfg.cap` records on each card in `cards` (ordinals), not yet armed. Replaces any
 * earlier capture. */
int  begin(const Config& cfg, const std::vector<int>& cards);
/* Turns the hooks on; the window opens at step `cfg.skip`. */
void arm();
/* Stops recording; the records stay for collect and the files. `partial`: the window did not run
 * to its end (the engine stopped inside it). */
void stop(bool partial);
/* Drops the capture. The backend's signals must be released first (DeviceBackend::tl_close). */
void end();

const Config& config();
int  state();
/* Whether the step just committed is the window's last (or past it, after a card filled). */
bool window_over(int32_t step);
bool partial();

/* The card's capture, null when it has none. */
Card* card(int ord);
/* Record `i` of card `ord`, null when out of range. */
Rec*  rec(int ord, int64_t i);
/* A record on card `ord` for one packet, or -1: no capture there, or the card is full, which ends
 * the window at this thread's step. */
int64_t take(int ord);
/* The step a full card ended the window at, -1 if none did. */
int32_t full_at();

/* ------------------------------------------------------------------ the files */
/* An op as --profile-ops prints it: name, declared geometry, declared index, first weight. */
struct OpLabel {
    std::string op, shape, weight;
    int32_t     index = -1;
};
struct RankInfo {
    int rank = 0, world = 1, card = 0;
    std::vector<OpLabel> ops;       /* by op handle */
};

/* "aql_copy16" from "_Z10aql_copy16PK15HIP_vector_typeIjLj4EEPS0_m": demangled, the return type,
 * the parameters and the anonymous namespace dropped, template arguments kept. A name that does not
 * demangle is returned as it is. */
std::string short_kernel_name(const std::string& mangled);
/* `s` as a JSON string literal, quotes included. */
std::string json_str(const std::string& s);
/* The file of rank `rank`: DIR/timeline-STAMP-rankR.jsonl. */
std::string file_path(const std::string& dir, const std::string& stamp, int rank);
/* One record's line (no newline); `q` and `op` may be null. */
std::string line(const Rec& r, int rank, const Queue* q, const OpLabel* op, const std::string& kern);
/* The header line of a card's file. */
std::string header(const RankInfo& ri, const Card& c, int64_t packets, int64_t ts_freq,
                   int32_t first, int32_t last);
/* Writes the card's collected records as rank ri.rank's file. Returns the packets written, or a
 * negative status with `why`. */
int64_t write_rank(const std::string& path, const RankInfo& ri, int64_t ts_freq, std::string* why);

}  // namespace tl
}  // namespace rad
