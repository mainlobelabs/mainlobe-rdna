/* timeline.cpp -- MAINLOBE: the kernel timeline's host half. See timeline.h and
 * mainlobe/TIMELINE.md. */
#include "timeline.h"

#include "../rad_internal.h"

#include <cxxabi.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace rad {
namespace tl {

namespace detail {
std::atomic<int>     state{kOff};
std::atomic<int32_t> lo{0}, hi{INT32_MAX};
}  // namespace detail

thread_local Pass    t_pass;
thread_local int32_t t_op = -1;

namespace {

Config                             g_cfg;
std::vector<std::unique_ptr<Card>> g_cards;          /* by ordinal; null for a card without one */
std::atomic<int32_t>               g_full_at{INT32_MAX};   /* the step a full card ended the window at */
std::atomic<int32_t>               g_latest{-1};     /* the latest step any thread set */
std::atomic<bool>                  g_partial{false};

/* The most steps and packets the switch accepts: a card's capture is cap x 72 bytes of records and
 * as many signals (a few hundred bytes each in the runtime). */
constexpr long long kMaxSteps = 1024;
constexpr long long kMaxCap   = 1LL << 22;

/* A decimal count, all of `s`. */
bool parse_count(const std::string& s, long long* out) {
    if (s.empty() || s.size() > 12) return false;
    long long v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + (ch - '0');
    }
    *out = v;
    return true;
}

void lower(std::atomic<int32_t>& a, int32_t v) {
    int32_t cur = a.load(std::memory_order_relaxed);
    while (v < cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

}  // namespace

/* ------------------------------------------------------------------ the switch */

int64_t default_cap(int n) { return std::max<int64_t>(65536, (int64_t)n * 4096); }

Config parse(const char* spec, const char* dir, const char* cap) {
    Config c;
    if (dir && *dir) c.dir = dir;
    if (!spec || !*spec || !std::strcmp(spec, "0")) return c;
    const std::string s(spec);
    const size_t comma = s.find(',');
    long long n = 0, skip = 64;
    const bool skip_ok = comma == std::string::npos ||
                         (parse_count(s.substr(comma + 1), &skip) && skip <= INT32_MAX / 2);
    if (!parse_count(s.substr(0, comma), &n) || n <= 0 || n > kMaxSteps || !skip_ok) {
        c.why = fmt("RADIANCE_TIMELINE=%s is not N[,SKIP]: N steps to record (1 to %lld) after SKIP "
                    "warm steps (default 64)", spec, kMaxSteps);
        return c;
    }
    c.n = (int)n;
    c.skip = (int)skip;
    c.cap = default_cap(c.n);
    if (cap && *cap) {
        long long v = 0;
        if (!parse_count(cap, &v) || v <= 0 || v > kMaxCap) {
            c.why = fmt("RADIANCE_TIMELINE_CAP=%s is not a packet count from 1 to %lld", cap, kMaxCap);
            return c;
        }
        c.cap = v;
    }
    c.on = true;
    return c;
}

const char* kind_name(uint8_t k) {
    switch (k) {
        case kPrompt: return "prompt";
        case kDecode: return "decode";
        case kVerify: return "verify";
        case kMixed:  return "mixed";
        case kDraft:  return "draft";
        case kGlue:   return "glue";
        default:      return "none";
    }
}

const char* what_name(uint8_t w) {
    switch (w) {
        case wRecord:   return "record";
        case wWait:     return "wait";
        case wDrain:    return "drain";
        case wGate:     return "gate";
        case wHold:     return "hold";
        case wDmaIn:    return "dma-in";
        case wDmaWait:  return "dma-wait";
        case wRideWait: return "ride-wait";
        default:        return nullptr;
    }
}

uint8_t pass_kind(int phase, int draft_pass, int n_spec) {
    if (draft_pass != 0) return kDraft;
    if (phase == RAD_PHASE_PREFILL) return kPrompt;
    if (phase == RAD_PHASE_MIXED) return kMixed;
    return n_spec > 0 ? kVerify : kDecode;
}

/* ------------------------------------------------------------------ the state */

void set_pass(const Pass& p) {
    t_pass = p;
    if (p.step < 0) return;
    int32_t cur = g_latest.load(std::memory_order_relaxed);
    while (p.step > cur && !g_latest.compare_exchange_weak(cur, p.step, std::memory_order_relaxed)) {}
    if (p.step >= detail::lo.load(std::memory_order_relaxed) &&
        detail::state.load(std::memory_order_relaxed) == kArmed) {
        int armed = kArmed;
        detail::state.compare_exchange_strong(armed, kRecording, std::memory_order_acq_rel);
    }
}

int begin(const Config& cfg, const std::vector<int>& cards) {
    if (!cfg.on || cfg.cap <= 0 || cfg.n <= 0 || cards.empty()) return RAD_E_INVAL;
    detail::state.store(kOff, std::memory_order_release);
    g_cards.clear();
    int top = -1;
    for (int d : cards) {
        if (d < 0) return RAD_E_INVAL;
        top = std::max(top, d);
    }
    g_cards.resize((size_t)top + 1);
    for (int d : cards) {
        if (g_cards[(size_t)d]) continue;
        auto c = std::make_unique<Card>();
        c->ord = d;
        c->cap = cfg.cap;
        c->rec.reset(new (std::nothrow) Rec[(size_t)cfg.cap]);
        c->sig.reset(new (std::nothrow) uint64_t[(size_t)cfg.cap]());
        if (!c->rec || !c->sig) {
            g_cards.clear();
            return RAD_E_NOMEM;
        }
        g_cards[(size_t)d] = std::move(c);
    }
    g_cfg = cfg;
    detail::lo.store(cfg.skip, std::memory_order_relaxed);
    detail::hi.store(cfg.skip + cfg.n, std::memory_order_relaxed);
    g_full_at.store(INT32_MAX, std::memory_order_relaxed);
    g_latest.store(-1, std::memory_order_relaxed);
    g_partial.store(false, std::memory_order_relaxed);
    return RAD_OK;
}

void arm() { detail::state.store(kArmed, std::memory_order_release); }

void stop(bool partial) {
    g_partial.store(partial, std::memory_order_relaxed);
    detail::state.store(kDone, std::memory_order_release);
}

void end() {
    detail::state.store(kOff, std::memory_order_release);
    g_cards.clear();
    g_cfg = Config{};
    t_pass = Pass{};
    t_op = -1;
}

const Config& config() { return g_cfg; }
int state() { return detail::state.load(std::memory_order_acquire); }
bool partial() { return g_partial.load(std::memory_order_relaxed); }
int32_t full_at() {
    const int32_t f = g_full_at.load(std::memory_order_relaxed);
    return f == INT32_MAX ? -1 : f;
}

bool window_over(int32_t step) {
    return detail::state.load(std::memory_order_acquire) == kRecording &&
           step >= detail::hi.load(std::memory_order_relaxed) - 1;
}

Card* card(int ord) {
    return ord >= 0 && ord < (int)g_cards.size() ? g_cards[(size_t)ord].get() : nullptr;
}

Rec* rec(int ord, int64_t i) {
    Card* c = card(ord);
    if (!c || i < 0 || i >= std::min(c->cap, c->n.load(std::memory_order_relaxed))) return nullptr;
    return &c->rec[i];
}

int64_t take(int ord) {
    Card* c = card(ord);
    if (!c) return -1;
    const int64_t i = c->n.fetch_add(1, std::memory_order_relaxed);
    if (i < c->cap) return i;
    /* Full: the window ends at the step that lost this packet, so every step the files call
     * complete was recorded whole on every card. With a step issued ahead, a later packet of an
     * earlier step can be the one lost, and the end moves back to it. */
    const int32_t s = std::max(t_pass.step >= 0 ? t_pass.step : g_latest.load(std::memory_order_relaxed),
                               detail::lo.load(std::memory_order_relaxed));
    lower(detail::hi, s);
    lower(g_full_at, s);
    return -1;
}

/* ------------------------------------------------------------------ the files */

std::string short_kernel_name(const std::string& mangled) {
    int st = 0;
    char* d = abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &st);
    if (!d || st != 0) {
        std::free(d);
        return mangled;
    }
    std::string s(d);
    std::free(d);
    static const char kAnon[] = "(anonymous namespace)::";
    for (size_t p; (p = s.find(kAnon)) != std::string::npos;) s.erase(p, sizeof kAnon - 1);
    /* The parameters start at the first '(' outside template arguments; a space outside them before
     * that ends a return type (a function template's demangled name carries one). */
    int depth = 0;
    size_t from = 0, to = s.size();
    for (size_t i = 0; i < s.size(); ++i) {
        const char ch = s[i];
        if (ch == '<') ++depth;
        else if (ch == '>') --depth;
        else if (depth == 0 && ch == '(') { to = i; break; }
        else if (depth == 0 && ch == ' ') from = i + 1;
    }
    return from < to ? s.substr(from, to - from) : s;
}

std::string json_str(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    o += '"';
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += (char)ch; }
        else if (ch < 0x20) o += fmt("\\u%04x", ch);
        else o += (char)ch;
    }
    o += '"';
    return o;
}

std::string file_path(const std::string& dir, const std::string& stamp, int rank) {
    std::string d = dir.empty() ? "." : dir;
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    return fmt("%s/timeline-%s-rank%d.jsonl", d.c_str(), stamp.c_str(), rank);
}

std::string line(const Rec& r, int rank, const Queue* q, const OpLabel* op, const std::string& kern) {
    const bool blit = r.pk == kKernel &&
                      (kern.rfind("aql_copy", 0) == 0 || kern.rfind("aql_fill", 0) == 0);
    const char* pk = r.pk == kBarrier ? "barrier" : blit ? "blit" : "kernel";
    const char* what = what_name(r.what);
    const bool timed = r.st.load(std::memory_order_acquire) == stTimed;
    std::string s = fmt("{\"step\":%d,\"kind\":\"%s\",\"draft\":%d,\"rows\":%d,\"seqs\":%d,\"rank\":%d,"
                        "\"q\":%u,\"lane\":%d,\"role\":%s,\"idx\":%llu,\"pk\":\"%s\",\"what\":%s,",
                        r.step, kind_name(r.kind), (int)r.draft, r.rows, r.seqs, rank, r.q,
                        q ? q->lane : -1, json_str(q ? q->role : fmt("q%u", r.q)).c_str(),
                        (unsigned long long)r.idx, pk,
                        what ? json_str(what).c_str() : "null");
    if (op)
        s += fmt("\"op\":%s,\"shape\":%s,\"opi\":%d,\"w\":%s,", json_str(op->op).c_str(),
                 json_str(op->shape).c_str(), op->index, json_str(op->weight).c_str());
    else
        s += "\"op\":null,\"shape\":null,\"opi\":null,\"w\":null,";
    s += fmt("\"kern\":%s,\"ord\":%d,\"sys\":%d,", kern.empty() ? "null" : json_str(kern).c_str(),
             (int)r.ordered, (int)r.sys);
    if (timed) s += fmt("\"b\":%lld,\"e\":%lld}", (long long)r.b, (long long)r.e);
    else       s += "\"b\":null,\"e\":null}";
    return s;
}

std::string header(const RankInfo& ri, const Card& c, int64_t packets, int64_t ts_freq,
                   int32_t first, int32_t last) {
    const int64_t taken = c.n.load(std::memory_order_relaxed);
    const int32_t full = full_at();
    std::string qs;
    for (const Queue& q : c.queues)
        qs += fmt("%s{\"q\":%u,\"lane\":%d,\"role\":%s}", qs.empty() ? "" : ",", q.id, q.lane,
                  json_str(q.role).c_str());
    return fmt("{\"format\":\"radiance-timeline/1\",\"rank\":%d,\"world\":%d,\"card\":%d,\"pid\":%d,"
               "\"window\":[%d,%d],\"requested\":[%d,%d],\"steps\":[%d,%d],\"partial\":%s,"
               "\"full_at\":%s,\"packets\":%lld,\"untimed\":%lld,\"dropped\":%lld,"
               "\"raw_mismatch\":%lld,\"ts_freq\":%lld,\"queues\":[%s]}",
               ri.rank, ri.world, ri.card, (int)getpid(), detail::lo.load(),
               detail::hi.load(), g_cfg.skip, g_cfg.skip + g_cfg.n, first, last,
               partial() ? "true" : "false", full >= 0 ? fmt("%d", full).c_str() : "null",
               (long long)packets, (long long)c.untimed,
               (long long)std::max<int64_t>(0, taken - c.cap), (long long)c.raw_mismatch,
               (long long)ts_freq, qs.c_str());
}

int64_t write_rank(const std::string& path, const RankInfo& ri, int64_t ts_freq, std::string* why) {
    const Card* c = card(ri.card);
    if (!c || !c->collected) {
        if (why) *why = fmt("card %d holds no collected capture", ri.card);
        return RAD_E_STATE;
    }
    const int64_t n = std::min(c->cap, c->n.load(std::memory_order_relaxed));
    const int32_t lo = detail::lo.load(), hi = detail::hi.load();
    int32_t first = -1, last = -1;
    int64_t packets = 0;
    for (int64_t i = 0; i < n; ++i) {
        const Rec& r = c->rec[i];
        if (r.st.load(std::memory_order_acquire) == stEmpty) continue;
        ++packets;
        if (r.step < lo || r.step >= hi) continue;
        if (first < 0 || r.step < first) first = r.step;
        if (r.step > last) last = r.step;
    }
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        if (why) *why = fmt("%s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    std::unordered_map<uint32_t, const Queue*> qs;
    for (const Queue& q : c->queues) qs[q.id] = &q;
    static const std::string none;
    std::string out = header(ri, *c, packets, ts_freq, first, last);
    out += '\n';
    int64_t written = 0;
    for (int64_t i = 0; i < n; ++i) {
        const Rec& r = c->rec[i];
        if (r.st.load(std::memory_order_acquire) == stEmpty) continue;
        const auto qi = qs.find(r.q);
        const OpLabel* op = r.op >= 0 && (size_t)r.op < ri.ops.size() ? &ri.ops[(size_t)r.op] : nullptr;
        const auto ki = r.kobj ? c->kname.find(r.kobj) : c->kname.end();
        out += line(r, ri.rank, qi != qs.end() ? qi->second : nullptr, op,
                    ki != c->kname.end() ? ki->second : none);
        out += '\n';
        ++written;
        if (out.size() >= ((size_t)1 << 20)) {
            if (std::fwrite(out.data(), 1, out.size(), f) != out.size()) break;
            out.clear();
        }
    }
    const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size() && std::fflush(f) == 0;
    const int err = errno;
    std::fclose(f);
    if (!ok) {
        if (why) *why = fmt("%s: %s", path.c_str(), std::strerror(err));
        return RAD_E_IO;
    }
    return written;
}

}  // namespace tl
}  // namespace rad
