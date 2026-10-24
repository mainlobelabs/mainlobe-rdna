/* prefetch (libr4d/r4d_prefetch.hip, upstream v1.11.0's weight read with MAINLOBE's several
 * weights a launch): the device source and its launcher run by the emulator. A read takes `bytes`
 * from its weights in order, each at most what its tensor states, every 16-byte word of that once
 * and nothing past it, and writes nothing --
 *
 *   coverage   each lane's fold is collected through R4D_PREFETCH_SINK, and their XOR must equal
 *              the XOR of exactly the words the read should take (random bytes, so a word missed
 *              or read twice shows);
 *   bounds     what a read should not touch -- past a clamp, past the budget, a weight it skips --
 *              lies in PROT_NONE pages, so a stray load faults; and every weight's bytes are the
 *              same afterwards;
 *   refusals   a misaligned weight, a missing first one; a read of nothing launches nothing.
 *
 * The unit is compiled into this test rather than the shared kernel objects: its launcher reads
 * the tuned workgroup count through r4d_cfg_prefetch_nb, which lives in r4d_rows.cpp, so the stub
 * below stands in for it. */
#include <hip/hip_runtime.h>

static unsigned g_fold = 0;
#define R4D_PREFETCH_SINK(v) (g_fold ^= (v))
#include "r4d_prefetch.hip"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" int r4d_cfg_prefetch_nb(const RadArgs* a) { return (int)r4d_geti_or(a, "nb", 64); }

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++fails; std::printf("FAIL %s\n", what); }
}

std::mt19937 rng(20261025);

/* `readable` random bytes ending where `tail` bytes of PROT_NONE begin (at least a page of it),
 * page-aligned at that boundary, so a load of the first byte past `readable` faults. `readable`
 * must be a multiple of 16 so the data stays 16-byte aligned. */
struct Guarded {
    void*    base = nullptr;
    size_t   map = 0;
    uint8_t* p = nullptr;
    size_t   readable = 0;
    std::vector<uint8_t> copy;
    Guarded(size_t readable_, size_t tail) : readable(readable_) {
        const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
        const size_t body = (readable + pg - 1) / pg * pg;
        const size_t guard = ((tail > pg ? tail : pg) + pg - 1) / pg * pg;
        map = body + guard;
        base = mmap(nullptr, map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) { std::printf("FAIL mmap\n"); std::exit(1); }
        if (mprotect((char*)base + body, guard, PROT_NONE) != 0) {
            std::printf("FAIL mprotect\n");
            std::exit(1);
        }
        p = (uint8_t*)base + body - readable;
        for (size_t i = 0; i < readable; ++i) p[i] = (uint8_t)rng();
        copy.assign(p, p + readable);
    }
    ~Guarded() { munmap(base, map); }
    /* The XOR of the dword XOR of each 16-byte word in [0, bytes): what a read of them folds to. */
    unsigned fold(size_t bytes) const {
        unsigned f = 0;
        for (size_t i = 0; i + 16 <= bytes; i += 16) {
            int v[4];
            std::memcpy(v, p + i, 16);
            f ^= (unsigned)(v[0] ^ v[1] ^ v[2] ^ v[3]);
        }
        return f;
    }
    bool untouched() const { return std::memcmp(p, copy.data(), readable) == 0; }
};

RadTensor tensor(void* d, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t acc = 1;
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = acc; acc *= shape[i]; }
    return t;
}
RadParam pint(const char* k, long long v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p;
}

/* One launch over up to eight weights; returns the launcher's status. `launched` says whether a
 * grid ran. */
int run(std::vector<RadTensor> ws, long long bytes, int nb, bool* launched) {
    ws.resize(8, RadTensor{});
    RadParam p[2] = { pint("bytes", bytes), pint("nb", nb) };
    RadArgs a{};
    a.t = ws.data(); a.n_t = 8; a.p = p; a.n_p = nb > 0 ? 2 : 1;
    g_fold = 0;
    emu_last_kernel = nullptr;
    const int rc = r4d_rad_prefetch(&a, nullptr);
    *launched = emu_last_kernel != nullptr;
    return rc;
}

}  // namespace

int main() {
    bool launched = false;

    /* One weight, read whole: 64 KiB of u8 at the default 64 workgroups, then at 3. */
    for (int nb : { 0, 3 }) {
        Guarded w(64 << 10, 0);
        const int rc = run({ tensor(w.p, RAD_U8, { 64 << 10 }) }, 64 << 10, nb, &launched);
        check(rc == RAD_OK && launched, "one weight: launched");
        check(g_fold == w.fold(64 << 10), "one weight: every word once");
        check(w.untouched(), "one weight: nothing written");
    }

    /* `bytes` past the tensor: clamped to what its extents and dtype state (bf16 [64, 512]). */
    {
        Guarded w(64 << 10, 0);
        const int rc = run({ tensor(w.p, RAD_BF16, { 64, 512 }) }, 1 << 20, 4, &launched);
        check(rc == RAD_OK && launched && g_fold == w.fold(64 << 10), "clamped to the tensor");
    }

    /* `bytes` short of the tensor and not a whole word: 8200 reads the first 512 words, the rest
     * of the 64 KiB tensor unreadable. */
    {
        Guarded w(8192, (64 << 10) - 8192);
        const int rc = run({ tensor(w.p, RAD_U8, { 64 << 10 }) }, 8200, 4, &launched);
        check(rc == RAD_OK && launched && g_fold == w.fold(8192), "a short read stops at bytes");
    }

    /* Several weights in order, a budget that ends inside the third present one: a 40 KiB f32
     * gain, no w1, 32 KiB of E4M3, the first 4 KiB of 16 KiB of int8, and nothing of a bf16
     * weight after it (unreadable whole) nor of the 4-bit one after that. */
    {
        Guarded g(40960, 0), d(32 << 10, 0), i8(4096, (16 << 10) - 4096);
        Guarded none(0, 8192), w4(0, 8192);
        const long long bytes = 40960 + (32 << 10) + 4096;
        const int rc = run({ tensor(g.p, RAD_F32, { 10240 }), RadTensor{},
                             tensor(d.p, RAD_F8E4M3, { 32, 1024 }),
                             tensor(i8.p, RAD_I8, { 64, 256 }),
                             tensor(none.p, RAD_BF16, { 16, 256 }),
                             tensor(w4.p, RAD_I4, { 64, 256 }) },
                           bytes, 5, &launched);
        check(rc == RAD_OK && launched, "several weights: launched");
        check(g_fold == (g.fold(40960) ^ d.fold(32 << 10) ^ i8.fold(4096)),
              "several weights: in order, up to the budget");
        check(g.untouched() && d.untouched() && i8.untouched(), "several weights: nothing written");
    }

    /* A 4-bit weight states half a byte an element: I4 [64, 256] holds 8 KiB. */
    {
        Guarded w(8192, 0);
        const int rc = run({ tensor(w.p, RAD_I4, { 64, 256 }) }, 1 << 20, 2, &launched);
        check(rc == RAD_OK && launched && g_fold == w.fold(8192), "a 4-bit weight's bytes");
    }

    /* A width the tensor does not state (a plugin-private dtype) bounds nothing: skipped, and the
     * budget goes on to the next weight. */
    {
        Guarded priv(0, 8192), w(4096, 0);
        const int rc = run({ tensor(priv.p, RAD_DT_PLUGIN_BASE + 1, { 4096 }),
                             tensor(w.p, RAD_U8, { 4096 }) },
                           1 << 20, 2, &launched);
        check(rc == RAD_OK && launched && g_fold == w.fold(4096), "an unstated width is skipped");
    }

    /* Refusals, and reads of nothing. */
    {
        Guarded w(4096, 0);
        int rc = run({ tensor(w.p + 8, RAD_U8, { 1024 }) }, 1024, 2, &launched);
        check(rc == RAD_E_ALIGN && !launched, "a misaligned weight is refused");
        rc = run({ RadTensor{}, tensor(w.p, RAD_U8, { 4096 }) }, 4096, 2, &launched);
        check(rc == RAD_E_INVAL && !launched, "no first weight is refused");
        rc = run({ tensor(w.p, RAD_U8, { 4096 }) }, 0, 2, &launched);
        check(rc == RAD_OK && !launched, "bytes 0 launches nothing");
        rc = run({ tensor(w.p, RAD_U8, { 4096 }) }, 15, 2, &launched);
        check(rc == RAD_OK && !launched, "less than a word launches nothing");
        check(w.untouched(), "refusals: nothing written");
    }

    /* The layout hook takes any stored form and claims none. */
    check(r4d_rad_layout_any(nullptr, 0, 0, nullptr, nullptr, nullptr, 0, nullptr) ==
              RAD_LAYOUT_ANY,
          "layout hook answers RAD_LAYOUT_ANY");

    std::printf("%s: %d failure%s\n", fails ? "FAIL" : "PASS", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
