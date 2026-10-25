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
 *   nothing launched, and the switch's pin. */
#include "rad_abi.h"
#include "r4d.h"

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

    std::printf("%s: %d failure(s) in %d two-rank cases\n", fails ? "FAIL" : "PASS", fails, cases);
    return fails ? 1 : 0;
}
