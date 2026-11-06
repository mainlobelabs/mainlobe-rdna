/* tests/r4d_emu: MAINLOBE ar2, RADIANCE_AR_ONEREAD's ar_hc_write (libr4d/r4d_ar_1r.hip) on two
 * emulated ranks at once.
 *
 * Each rank is an OS thread running the kernel source through the emulator, so the two ranks'
 * blocks really wait for each other: the flags, the check words (r4d_ar_seq.h's push check) and
 * the mailboxes are shared memory written by one thread and read by the other, through the
 * emulator's atomics. A rank launches only once the other's block 0 has raised its flag, so the
 * emulator's per-launch bookkeeping (emu_emit, emu_run_grid) is never entered by both threads at
 * once; from then on each runs its blocks in grid order, and block b of one rank pairs with block b
 * of the other as on the cards.
 *
 * Held to:
 *   the two-read kernel's arithmetic   y = (__hip_bfloat16)(f32(y0) + f32(y1)) and, for every
 *                                      stream, h = f2bf(bf2f(h) + bf2f(inj) * bf2f(y)), as
 *                                      r4d_ar_hc_write_kernel's vadd and r4d_ar_hc_write_word
 *                                      compute them, byte for byte, on both ranks;
 *   both ranks holding the same y and h;
 *   nothing else written: inj, the pitch padding of inj and h, the bytes past y (every buffer
 *   ends, or in a second pass starts, at an inaccessible page);
 *   the push check's retry: one rank sees the other's flags raised before any byte of its push
 *   has landed (the race upstream #209 found over P2P) and must wait in the check, not sum the
 *   slot's stale contents;
 *   slots alternating over back-to-back launches of changing shapes on one instance, either rank
 *   arriving first;
 *   the shapes it refuses (hc other than 2 or 4, more than four words a thread) returning 1 with
 *   nothing launched, and the switch's pin.
 *
 * The rotated 6-bit wire's write (r4d_ar_oneshot_2rank_wht6.hip, the decode write past the 128 KiB
 * floor: eight sequences' verify) runs here as today's kernel and as the one-read form, both through
 * r4d_ar_hc_write_wht6 with each rank thread's pin (r4d_ar_pin_oneread_here): today's kernel on both
 * ranks gives the reference bytes, then the one-read form on both ranks, and on one rank beside
 * today's on the other each way, must give the same y and h on both ranks byte for byte (the same
 * bytes on the wire, the same push check), and each rank's launch count must name its kernel. Then
 * the one-read form with its peer's flags raised before the push lands. Shapes keep the group count
 * a multiple of four: a wave's last groups past the message skip the rotation's cross-lane steps
 * (as on the card), which this emulator reports as divergence.
 *
 * MAINLOBE pffix (RADIANCE_AR_STAGE, upstream #323): an instance with the host mailbox's VRAM mirror
 * (`stage`, r4d_ar_seq.h), the rotated wire's two-read kernel handing its push check's bytes on
 * through it. Against the reference run without the mirror: the same y and h on both ranks byte for
 * byte, on both ranks two-read, beside the one-read kernel (which must leave the mirror alone), and
 * with a flag raised before the push lands; the mirror (poisoned before each launch) holds exactly
 * the slot's final bytes wherever it was written, so a failed try's junk was overwritten. The exact
 * wire's, the gather's and the int8 kernels carry the same three helpers but their translation
 * units are not built into r4d_emu (triple-chevron launches, hipMalloc), and the fp8 norm's is built
 * but has no two-rank case here: they are compiled by the image and exercised on cards only. */
#include "rad_abi.h"
#include "r4d.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern int emu_grids;

namespace {

int fails = 0, cases = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { ++fails; std::printf("FAIL %s\n", what.c_str()); }
}

uint64_t rs = 0x243F6A8885A308D3ull;
uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
/* (__hip_bfloat16)f for a finite f: round to nearest even (the inputs here are never NaN). */
uint16_t rne(float f) {
    const uint32_t u = fbits(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
/* f2bf (r4d_gdn_wmma.h): round half away from zero. */
uint16_t away(float f) { return (uint16_t)((fbits(f) + 0x8000u) >> 16); }

/* A bf16 of either sign, magnitude 2^-6 .. 2^6, and now and then an exact zero or a value the
 * peer's cancels. */
uint16_t val() {
    const uint64_t v = rnd();
    if (v % 61 == 0) return (uint16_t)((v >> 8) & 1u ? 0x8000u : 0u);
    const int e = (int)((v >> 12) % 13) - 6;
    const float m = 1.0f + (float)((v >> 20) % 128) / 128.0f;
    return rne(((v >> 30) & 1u ? -1.0f : 1.0f) * std::ldexp(m, e));
}

/* A buffer flush against an inaccessible page: after its last byte, or (g_before) before its
 * first. */
bool g_before = false;
struct Guarded {
    char*  map = nullptr;
    size_t len = 0;
    void*  p = nullptr;
    size_t n = 0;
    explicit Guarded(size_t bytes) : n(bytes) {
        const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
        const size_t body = ((bytes ? bytes : 1) + pg - 1) / pg * pg;
        len = body + 2 * pg;
        map = (char*)mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map == (char*)MAP_FAILED || mprotect(map, pg, PROT_NONE) != 0 ||
            mprotect(map + pg + body, pg, PROT_NONE) != 0) {
            std::perror("guard page");
            std::abort();
        }
        /* 16-byte aligned either way: the kernel's words are 16-byte vectors. */
        p = g_before ? (void*)(map + pg) : (void*)(map + pg + body - ((bytes + 15) & ~(size_t)15));
        std::memset(p, 0, bytes);
    }
    template <class T> void from(const std::vector<T>& v) { std::memcpy(p, v.data(), v.size() * sizeof(T)); }
    template <class T> void to(std::vector<T>& v) const { std::memcpy(v.data(), p, v.size() * sizeof(T)); }
    ~Guarded() { munmap(map, len); }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
};

long P(const void* p) { return (long)(uintptr_t)p; }

/* The instance, as r4d_ar_entry.hip's build() lays it out for two ranks: two slots a rank; per
 * rank nbw flags and then two parity slots of nbw check words; 2 * nbw counters and the link's
 * block counter. */
constexpr long kNbw = 512;
constexpr long kSlot16 = 20480 + 64;   /* the largest message here (64 rows of 2560) and a margin */
struct Inst {
    Guarded* box[2];
    Guarded* flags[2];
    Guarded* ctr[2];
    Inst() {
        for (int r = 0; r < 2; ++r) {
            box[r] = new Guarded((size_t)(2 * kSlot16 * 16));
            flags[r] = new Guarded((size_t)(3 * kNbw * 4));
            ctr[r] = new Guarded((size_t)((2 * kNbw + 32) * 4));
        }
    }
    ~Inst() { for (int r = 0; r < 2; ++r) { delete box[r]; delete flags[r]; delete ctr[r]; } }
    unsigned* fl(int r) const { return (unsigned*)flags[r]->p; }
    unsigned* ct(int r) const { return (unsigned*)ctr[r]->p; }
};

struct Shape { long M, n, hc, ipad, hpad, nb, nt; };

/* r4d_ar_entry.hip's nb_for over the whole message at the two-rank ceiling (24): the engine's
 * block count for a decode write. */
long nb_rule(long n16) {
    long nb = n16 / 1400;
    if (nb < 4) nb = 4;
    if (nb > 24) nb = 24;
    if (nb > n16) nb = n16;
    return nb;
}

struct RankBufs {
    Guarded *y = nullptr, *inj = nullptr, *h = nullptr;
    std::vector<uint16_t> y0, inj0, h0;
    ~RankBufs() { delete y; delete inj; delete h; }
};

int launch(const Inst& I, int r, RankBufs& B, const Shape& s) {
    const int p = 1 - r;
    const long n16 = s.M * s.n / 8;
    return r4d_ar_hc_write_1r_launch(P(I.box[p]->p), P(I.box[r]->p), P(I.flags[p]->p),
                                     P(I.flags[r]->p), P(I.ctr[r]->p), kSlot16, P(B.y->p),
                                     P(B.inj->p), P(B.h->p), n16, s.n, s.hc, s.hc + s.ipad,
                                     s.hc * s.n + s.hpad, 0, s.nb, s.nt, 3, 0, kNbw, 0, 0);
}

/* `late`: before `first` launches, its flags for this launch are raised as if the other rank had
 * pushed, and the slot the other rank will push into holds junk; the other rank launches only
 * after `first` has been waiting in its check for `late_ms`. */
void run_case(Inst& I, const Shape& s, int first, int late_ms, const char* how) {
    ++cases;
    char tag[200];
    std::snprintf(tag, sizeof tag, "M=%ld n=%ld hc=%ld irow+%ld hrow+%ld nb=%ld nt=%ld (%d words a "
                  "thread), rank %d first%s%s", s.M, s.n, s.hc, s.ipad, s.hpad, s.nb, s.nt,
                  r4d_ar_hc_write_1r_words(s.M * s.n / 8, s.nb, s.nt), first,
                  late_ms ? ", its peer's flags raised before the push lands" : "", how);
    const long irow = s.hc + s.ipad, hrow = s.hc * s.n + s.hpad, E = s.M * s.n;
    RankBufs B[2];
    std::vector<uint16_t> inj((size_t)(s.M * irow)), h0((size_t)(s.M * hrow));
    for (auto& v : inj) v = rne(0.05f + 1.9f * (float)(rnd() % 1000) / 1000.0f);
    for (auto& v : h0) v = val();
    for (int r = 0; r < 2; ++r) {
        B[r].y0.resize((size_t)E);
        for (auto& v : B[r].y0) v = val();
        B[r].inj0 = inj; B[r].h0 = h0;
        B[r].y = new Guarded((size_t)E * 2);
        B[r].inj = new Guarded(inj.size() * 2);
        B[r].h = new Guarded(h0.size() * 2);
        B[r].y->from(B[r].y0); B[r].inj->from(inj); B[r].h->from(h0);
    }
    /* a word now and then the exact negative of its peer's: the sum's zero */
    for (long i = 0; i < E; i += 37) B[1].y0[(size_t)i] = B[0].y0[(size_t)i] ^ 0x8000u;
    B[1].y->from(B[1].y0);

    const int other = 1 - first;
    if (late_ms) {
        /* The values the other rank's blocks will take (its counters move in lockstep with
         * `first`'s), raised in `first`'s flags now; the slot it will push into, junk. */
        const unsigned* oc = I.ct(other);
        for (long b = 0; b < s.nb; ++b) I.fl(first)[b] = oc[b] + 1u;
        const unsigned slot = (oc[kNbw] + 1u) & 1u;
        unsigned* box = (unsigned*)I.box[first]->p + (size_t)slot * kSlot16 * 4;
        for (long i = 0; i < E / 2; ++i) box[i] = (unsigned)rnd();
    }
    /* `first`'s block 0 raises the other's flag 0 once it has pushed; the other launches then. */
    const unsigned* raised = I.fl(other);
    const unsigned before = __atomic_load_n(&raised[0], __ATOMIC_SEQ_CST);
    std::atomic<int> rc0{ -100 };
    std::atomic<bool> done{ false };
    std::thread t([&] { rc0 = launch(I, first, B[first], s); done = true; });
    while (__atomic_load_n(&raised[0], __ATOMIC_SEQ_CST) == before && !done.load())
        std::this_thread::yield();
    bool waited = false;
    if (late_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(late_ms));
        waited = !done.load();   /* still in its check: the junk did not pass */
    }
    const int rc1 = done.load() && rc0 != 0 ? -100 : launch(I, other, B[other], s);
    t.join();
    if (rc0 != 0 || rc1 != 0) {
        check(false, std::string(tag) + ": launch codes " + std::to_string(rc0.load()) + " / " +
                     std::to_string(rc1));
        return;
    }
    if (late_ms) check(waited, std::string(tag) + ": the rank with the early flags waited in its check");

    /* the two-read kernel's bytes */
    std::vector<uint16_t> ye((size_t)E), he = h0;
    for (long i = 0; i < E; ++i) {
        ye[(size_t)i] = rne(bf2f(B[0].y0[(size_t)i]) + bf2f(B[1].y0[(size_t)i]));
        const long row = i / s.n, e = i % s.n;
        const float yv = bf2f(ye[(size_t)i]);
        for (long c = 0; c < s.hc; ++c) {
            uint16_t& hv = he[(size_t)(row * hrow + c * s.n + e)];
            const float g = bf2f(inj[(size_t)(row * irow + c)]);
            hv = away(bf2f(hv) + g * yv);
        }
    }
    std::vector<uint16_t> y[2], h[2], ij[2];
    for (int r = 0; r < 2; ++r) {
        y[r].resize((size_t)E); h[r].resize(h0.size()); ij[r].resize(inj.size());
        B[r].y->to(y[r]); B[r].h->to(h[r]); B[r].inj->to(ij[r]);
        size_t by = 0, bh = 0, pad = 0;
        for (long i = 0; i < E; ++i) by += y[r][(size_t)i] != ye[(size_t)i];
        for (long row = 0; row < s.M; ++row)
            for (long j = 0; j < hrow; ++j) {
                const size_t o = (size_t)(row * hrow + j);
                if (j < s.hc * s.n) bh += h[r][o] != he[o];
                else pad += h[r][o] != h0[o];
            }
        if (by || bh || pad)
            std::printf("  %s rank %d: y %zu, h %zu, padding %zu elements differ\n", tag, r, by, bh, pad);
        check(by == 0 && bh == 0 && pad == 0,
              std::string(tag) + ": rank " + std::to_string(r) + " holds the two-read kernel's y and h");
        check(ij[r] == inj, std::string(tag) + ": inj untouched");
    }
    check(y[0] == y[1] && h[0] == h[1], std::string(tag) + ": both ranks hold the same y and h");
    std::printf("ok   %s\n", tag);
}

/* ---- the rotated wire: r4d_ar_hc_write_wht6, today's kernel against the one-read form */

/* The instance as build() makes it: a slot of slot_bytes per (parity) holds the packed payload and,
 * from slot_bytes / 2, the bf16 scales; loc_pack this rank's own copy (scales as f32 from the same
 * offset); flags and counters as the exact wire's. */
struct Inst6 {
    long slot_bytes;
    Guarded* box[2];
    Guarded* flags[2];
    Guarded* ctr[2];
    Guarded* loc[2];
    Guarded* stg[2] = { nullptr, nullptr };   /* the host mailbox's VRAM mirror (r4d_ar_seq.h), if staged */
    explicit Inst6(long sb, bool staged = false) : slot_bytes(sb) {
        for (int r = 0; r < 2; ++r) {
            if (staged) stg[r] = new Guarded((size_t)(2 * sb));
            box[r] = new Guarded((size_t)(2 * sb));
            flags[r] = new Guarded((size_t)(3 * kNbw * 4));
            ctr[r] = new Guarded((size_t)((2 * kNbw + 32) * 4));
            loc[r] = new Guarded((size_t)(sb / 2 + sb / 32 + 4096));
        }
    }
    ~Inst6() {
        for (int r = 0; r < 2; ++r) { delete box[r]; delete flags[r]; delete ctr[r]; delete loc[r]; delete stg[r]; }
    }
    unsigned* fl(int r) const { return (unsigned*)flags[r]->p; }
    unsigned* ct(int r) const { return (unsigned*)ctr[r]->p; }
};

struct Shape6 { long M, n, hc, ipad, hpad, nt; };

/* r4d_ar_entry.hip's block count for the rotated wire: nb_for over the message at 48. */
long nb6_rule(long M, long n) {
    const long w16 = M * n * 2 / 16;
    long nb = w16 / 1400;
    if (nb < 4) nb = 4;
    if (nb > 48) nb = 48;
    return nb;
}

/* Whether a launch hands its kernel the mirror (`stage`) of an instance that has one. */
bool g_stage_on = false;
constexpr unsigned kPoison = 0xA5A5A5A5u;

int launch6(const Inst6& I, int r, int pin, RankBufs& B, const Shape6& s, long* took) {
    const int p = 1 - r;
    const long stage = (g_stage_on && I.stg[r]) ? P(I.stg[r]->p) : 0L;
    r4d_ar_pin_oneread_here(pin);
    const long c0 = r4d_ar_hc_write_1r_count();
    const int rc = r4d_ar_hc_write_wht6(P(I.box[p]->p), P(I.box[r]->p), P(I.flags[p]->p),
                                        P(I.flags[r]->p), P(I.ctr[r]->p), P(I.loc[r]->p), I.slot_bytes,
                                        I.slot_bytes / 2, P(B.y->p), P(B.inj->p), P(B.h->p), s.M, s.n,
                                        s.hc, s.hc + s.ipad, s.hc * s.n + s.hpad, 0, 0, 0, 0, 0, 0, 0,
                                        0, 0, 0, 0, 0, nb6_rule(s.M, s.n), s.nt, 3, 0, 0, 0, stage);
    *took = r4d_ar_hc_write_1r_count() - c0;
    r4d_ar_pin_oneread_here(-1);
    return rc;
}

/* One pair of launches from the inputs in `B` (reset first): rank `first` launches, the other once
 * `first`'s block 0 has raised its flag. `pins` per rank. With `late_ms`, `first`'s flags are raised
 * and its slot (payload and scales) junk before it launches, as in run_case. Leaves y and h in
 * B[r].y / B[r].h; false on a launch failure. */
bool pair6(Inst6& I, const Shape6& s, RankBufs* B, const int pins[2], int first, int late_ms,
           bool* waited, long took[2], std::string* err) {
    for (int r = 0; r < 2; ++r) { B[r].y->from(B[r].y0); B[r].h->from(B[r].h0); }
    if (g_stage_on)
        for (int r = 0; r < 2; ++r)
            if (I.stg[r]) std::memset(I.stg[r]->p, 0xA5, (size_t)(2 * I.slot_bytes));
    const int other = 1 - first;
    if (late_ms) {
        /* the blocks this launch runs: r4d_ar_hc_write_wht6's clamp of the rule to the chunks */
        const long chunks = (s.M * s.n / 64 + 7) / 8, nb = std::min(nb6_rule(s.M, s.n), chunks);
        const unsigned* oc = I.ct(other);
        for (long b = 0; b < nb; ++b) I.fl(first)[b] = oc[b] + 1u;
        const unsigned slot = (oc[kNbw] + 1u) & 1u;
        unsigned* box = (unsigned*)((char*)I.box[first]->p + (size_t)slot * I.slot_bytes);
        for (long i = 0; i < I.slot_bytes / 4; ++i) box[i] = (unsigned)rnd();
    }
    const unsigned* raised = I.fl(other);
    const unsigned before = __atomic_load_n(&raised[0], __ATOMIC_SEQ_CST);
    std::atomic<int> rc0{ -100 };
    std::atomic<bool> done{ false };
    long t0 = 0, t1 = 0;
    std::thread t([&] { rc0 = launch6(I, first, pins[first], B[first], s, &t0); done = true; });
    while (__atomic_load_n(&raised[0], __ATOMIC_SEQ_CST) == before && !done.load())
        std::this_thread::yield();
    if (late_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(late_ms));
        *waited = !done.load();
    }
    const int rc1 = done.load() && rc0 != 0 ? -100 : launch6(I, other, pins[other], B[other], s, &t1);
    t.join();
    took[first] = t0; took[other] = t1;
    if (rc0 != 0 || rc1 != 0) {
        *err = "launch codes " + std::to_string(rc0.load()) + " / " + std::to_string(rc1);
        return false;
    }
    return true;
}

void run_case6(Inst6& I, const Shape6& s, int late_first, const char* how) {
    ++cases;
    char tag[200];
    std::snprintf(tag, sizeof tag, "wire 6: M=%ld n=%ld hc=%ld irow+%ld hrow+%ld nb=%ld nt=%ld%s", s.M, s.n,
                  s.hc, s.ipad, s.hpad, nb6_rule(s.M, s.n), s.nt, how);
    const long irow = s.hc + s.ipad, hrow = s.hc * s.n + s.hpad, E = s.M * s.n;
    RankBufs B[2];
    std::vector<uint16_t> inj((size_t)(s.M * irow)), h0((size_t)(s.M * hrow));
    for (auto& v : inj) v = rne(0.05f + 1.9f * (float)(rnd() % 1000) / 1000.0f);
    for (auto& v : h0) v = val();
    for (int r = 0; r < 2; ++r) {
        B[r].y0.resize((size_t)E);
        for (auto& v : B[r].y0) v = val();
        B[r].h0 = h0;
        B[r].y = new Guarded((size_t)E * 2);
        B[r].inj = new Guarded(inj.size() * 2);
        B[r].h = new Guarded(h0.size() * 2);
        B[r].inj->from(inj);
    }
    /* Today's kernel on both ranks: the reference. */
    std::vector<uint16_t> yref[2], href[2];
    bool waited = false;
    long took[2];
    std::string err;
    const int off[2] = { 0, 0 };
    g_stage_on = false;   /* the reference reads the host slot twice, as before the mirror */
    if (!pair6(I, s, B, off, 0, 0, &waited, took, &err)) { check(false, std::string(tag) + ": today's kernel: " + err); return; }
    check(took[0] == 0 && took[1] == 0, std::string(tag) + ": today's kernel on both ranks");
    for (int r = 0; r < 2; ++r) {
        yref[r].resize((size_t)E); href[r].resize(h0.size());
        B[r].y->to(yref[r]); B[r].h->to(href[r]);
    }
    check(yref[0] == yref[1] && href[0] == href[1], std::string(tag) + ": today's kernel: both ranks the same");
    /* The one-read form on both ranks, then beside today's each way; then (late_first >= 0) on both
     * ranks with one rank's flags raised before the push lands. */
    struct Run { int pins[2]; int first; int late; const char* what; };
    std::vector<Run> runs = { { { 1, 1 }, 0, 0, "both ranks one-read" },
                              { { 1, 1 }, 1, 0, "both ranks one-read, rank 1 first" },
                              { { 1, 0 }, 0, 0, "rank 0 one-read beside rank 1 today's" },
                              { { 0, 1 }, 1, 0, "rank 0 today's beside rank 1 one-read" } };
    if (late_first >= 0) runs.push_back({ { 1, 1 }, late_first, 20, "both one-read, the first's flags raised early" });
    /* An instance with a mirror (RADIANCE_AR_STAGE): today's two-read kernel hands its check's bytes
     * on through it, on both ranks and beside the one-read kernel (which does not use it), and with
     * a flag raised before the push lands (the check's failed tries copy junk the passing one
     * overwrites). The bytes must be the unstaged reference's. */
    const bool staged = I.stg[0] != nullptr;
    if (staged) {
        runs.push_back({ { 0, 0 }, 0, 0, "both two-read, through the mirror" });
        runs.push_back({ { 0, 0 }, 1, 0, "both two-read, through the mirror, rank 1 first" });
        if (late_first >= 0)
            runs.push_back({ { 0, 0 }, late_first, 20, "both two-read, through the mirror, the first's flags raised early" });
    }
    g_stage_on = staged;
    for (const Run& u : runs) {
        waited = false;
        if (!pair6(I, s, B, u.pins, u.first, u.late, &waited, took, &err)) {
            check(false, std::string(tag) + ", " + u.what + ": " + err);
            continue;
        }
        if (u.late) check(waited, std::string(tag) + ", " + u.what + ": the early rank waited in its check");
        check(took[0] == u.pins[0] && took[1] == u.pins[1],
              std::string(tag) + ", " + u.what + ": each rank ran the kernel it was pinned to");
        for (int r = 0; r < 2; ++r) {
            std::vector<uint16_t> y((size_t)E), h(h0.size());
            B[r].y->to(y); B[r].h->to(h);
            size_t by = 0, bh = 0;
            for (size_t i = 0; i < y.size(); ++i) by += y[i] != yref[r][i];
            for (size_t i = 0; i < h.size(); ++i) bh += h[i] != href[r][i];
            if (by || bh) std::printf("  %s, %s, rank %d: y %zu, h %zu elements differ\n", tag, u.what, r, by, bh);
            check(by == 0 && bh == 0, std::string(tag) + ", " + u.what + ": rank " + std::to_string(r) +
                                          " holds today's y and h");
            if (staged) {
                /* The mirror, poisoned before the launch: a rank on the two-read kernel filled it
                 * with what its check read from the slot (every copied word is the slot's final
                 * word, so a failed try's junk was overwritten); a rank on the one-read kernel
                 * left it alone. */
                const unsigned* m = (const unsigned*)I.stg[r]->p;
                const unsigned* bx = (const unsigned*)I.box[r]->p;
                size_t copied = 0, wrong = 0;
                for (long i = 0; i < 2 * I.slot_bytes / 4; ++i)
                    if (m[i] != kPoison) { ++copied; wrong += m[i] != bx[i]; }
                if (wrong) std::printf("  %s, %s, rank %d: %zu mirror words differ from the slot\n", tag, u.what, r, wrong);
                check(wrong == 0, std::string(tag) + ", " + u.what + ": rank " + std::to_string(r) +
                                      "'s mirror holds the slot's bytes");
                check(u.pins[r] ? copied == 0 : copied > 0,
                      std::string(tag) + ", " + u.what + ": rank " + std::to_string(r) +
                          (u.pins[r] ? " left the mirror alone" : " filled the mirror"));
            }
        }
    }
    g_stage_on = false;
    std::printf("ok   %s\n", tag);
}

}  /* namespace */

int main() {
    /* The switch's pin, read back. */
    r4d_ar_pin_oneread(1);
    check(r4d_ar_oneread_on() == 1, "pinned on");
    r4d_ar_pin_oneread(0);
    check(r4d_ar_oneread_on() == 0, "pinned off");
    r4d_ar_pin_oneread(-1);

    /* Flash-Next's decode writes (n 2560, hc 4, the engine's block rule, 1024 threads): one word a
     * thread up to 12 rows, two from 13; then other widths, stream counts, pitches, block counts
     * and thread counts, so a thread holds 1 to 4 words, a block's last word sits mid-wave, a block
     * owns no word at all, and a row is a single word. */
    std::vector<Shape> shapes;
    for (long M : { 1L, 2L, 3L, 4L, 7L, 8L, 12L, 13L, 16L, 25L, 32L, 64L })
        shapes.push_back({ M, 2560, 4, 0, 0, nb_rule(M * 2560 / 8), 1024 });
    shapes.push_back({ 16, 2560, 4, 3, 8, 4, 512 });      /* 3 words a thread (the 4-word kernel) */
    shapes.push_back({ 16, 2560, 4, 0, 0, 5, 256 });      /* exactly 4 */
    shapes.push_back({ 8, 1024, 2, 1, 16, 3, 1024 });     /* hc 2, uneven blocks, pitched */
    shapes.push_back({ 5, 512, 2, 0, 0, 2, 96 });         /* three waves a block */
    shapes.push_back({ 40, 8, 4, 2, 8, 7, 64 });          /* a row is one word */
    shapes.push_back({ 9, 8, 4, 0, 0, 4, 32 });           /* the last block owns no word */
    shapes.push_back({ 3, 2560, 4, 0, 0, 1, 1024 });      /* one block */

    {
        Inst I;
        int first = 0;
        for (const Shape& s : shapes) { run_case(I, s, first, 0, ""); first ^= 1; }
        /* The same instance on: the push check's wait, each rank once the early one. */
        run_case(I, { 4, 2560, 4, 0, 0, 4, 1024 }, 0, 20, "");
        run_case(I, { 16, 2560, 4, 0, 0, 4, 1024 }, 1, 20, "");
        run_case(I, { 13, 1024, 2, 1, 8, 3, 256 }, 0, 20, "");
        /* Back to back at changing shapes: the slots alternate whatever the block count. */
        for (int k = 0; k < 24; ++k) run_case(I, shapes[(size_t)(k * 7 % shapes.size())], k & 1, 0, "");
    }
    {
        /* The guard pages before every buffer instead of after. */
        g_before = true;
        Inst I;
        for (const Shape& s : { Shape{ 16, 2560, 4, 3, 8, 4, 1024 }, Shape{ 9, 8, 4, 0, 0, 4, 32 },
                                Shape{ 5, 512, 2, 0, 0, 2, 96 } })
            run_case(I, s, 1, 0, ", guard pages before every buffer");
        run_case(I, { 4, 2560, 4, 0, 0, 4, 1024 }, 1, 20, ", guard pages before every buffer");
        g_before = false;
    }

    /* Refused before anything launches: 1 for a shape the kernel does not serve, a negative code
     * for a geometry no caller passes. */
    {
        Inst I;
        Guarded y(16 * 2560 * 2), inj(16 * 8 * 2), h(16 * 8 * 2560 * 2);
        auto try_launch = [&](long M, long n, long hc, long nb, long nt) {
            const int g0 = emu_grids;
            const int rc = r4d_ar_hc_write_1r_launch(P(I.box[1]->p), P(I.box[0]->p), P(I.flags[1]->p),
                                                     P(I.flags[0]->p), P(I.ctr[0]->p), kSlot16,
                                                     P(y.p), P(inj.p), P(h.p), M * n / 8, n, hc, hc,
                                                     hc * n, 0, nb, nt, 3, 0, kNbw, 0, 0);
            return std::make_pair(rc, emu_grids - g0);
        };
        auto r = try_launch(4, 2560, 3, 4, 1024);
        check(r.first == 1 && r.second == 0, "hc 3 is not served, nothing launched");
        r = try_launch(4, 2560, 8, 4, 1024);
        check(r.first == 1 && r.second == 0, "hc 8 is not served, nothing launched");
        r = try_launch(16, 2560, 4, 4, 128);
        check(r.first == 1 && r.second == 0, "ten words a thread is not served, nothing launched");
        r = try_launch(64, 2560, 4, 5, 1024);
        check(r.first == 1 && r.second == 0, "four words a thread in a block of 1024 is not served");
        r = try_launch(4, 2560, 4, 4, 1000);
        check(r.first < 0 && r.second == 0, "a thread count not in whole waves is refused");
        r = try_launch(4, 2560, 4, 0, 1024);
        check(r.first < 0 && r.second == 0, "no blocks is refused");
        r = try_launch(4, 2560, 4, kNbw + 1, 1024);
        check(r.first < 0 && r.second == 0, "more blocks than the counters hold is refused");
        r = try_launch(4, 2564, 4, 4, 1024);
        check(r.first < 0 && r.second == 0, "a row not in whole 16-byte words is refused");
        r = try_launch(64 * 2, 2560, 4, 4, 1024);
        check(r.first < 0 && r.second == 0, "a message larger than a slot is refused");
        check(r4d_ar_hc_write_1r_words(5120, 4, 1024) == 2 && r4d_ar_hc_write_1r_words(1280, 4, 1024) == 1 &&
              r4d_ar_hc_write_1r_words(5120, 4, 256) == 5, "words a thread");
    }

    /* The rotated wire. Eight sequences' verify (32 rows: two chunks a wave), four (16, as two, at
     * the 128 KiB floor's other side when the floor is lowered), one (4: one chunk a wave), and
     * narrower rows, hc 2, pitches, 256 threads. */
    {
        Inst6 I(64 * 2560 * 2);
        const Shape6 s6[] = { { 32, 2560, 4, 0, 0, 512 }, { 16, 2560, 4, 0, 0, 512 },
                              { 4, 2560, 4, 0, 0, 512 }, { 8, 1024, 2, 3, 8, 512 },
                              { 24, 512, 4, 0, 16, 256 }, { 64, 2560, 4, 1, 8, 512 },
                              { 2, 2560, 2, 0, 0, 512 },
                              /* a chunk's second group-iteration past the message */
                              { 1, 256, 4, 0, 0, 512 }, { 3, 256, 2, 1, 8, 512 } };
        int k = 0;
        for (const Shape6& s : s6) run_case6(I, s, (k++ % 3 == 0) ? (k & 1) : -1, "");
        g_before = true;
        run_case6(I, { 32, 2560, 4, 0, 0, 512 }, 1, ", guard pages before every buffer");
        g_before = false;
    }

    /* The same shapes on an instance with the host mailbox's mirror (RADIANCE_AR_STAGE on). */
    {
        Inst6 I(64 * 2560 * 2, true);
        const Shape6 s6[] = { { 32, 2560, 4, 0, 0, 512 }, { 16, 2560, 4, 0, 0, 512 },
                              { 4, 2560, 4, 0, 0, 512 }, { 8, 1024, 2, 3, 8, 512 },
                              { 24, 512, 4, 0, 16, 256 }, { 64, 2560, 4, 1, 8, 512 },
                              { 1, 256, 4, 0, 0, 512 }, { 3, 256, 2, 1, 8, 512 } };
        int k = 0;
        for (const Shape6& s : s6) run_case6(I, s, (k++ % 2 == 0) ? (k & 1) : -1, ", mirror");
        g_before = true;
        run_case6(I, { 32, 2560, 4, 0, 0, 512 }, 1, ", mirror, guard pages before every buffer");
        g_before = false;
    }

    std::printf("%s: %d failure(s) in %d two-rank cases\n", fails ? "FAIL" : "PASS", fails, cases);
    return fails ? 1 : 0;
}
