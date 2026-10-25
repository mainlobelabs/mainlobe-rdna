// r4d_ar_1r.hip: MAINLOBE ar2, RADIANCE_AR_ONEREAD=1 -- the two-rank ar_hc_write with one read
// of the peer's message.
//
// r4d_ar_hc_write_kernel (r4d_ar_oneshot_2rank_exact.hip) takes these steps after its push and
// handshake:
//   - the push check (r4d_ar_seq.h, upstream #209) reads every word of the peer's message;
//   - the reduce reads every word again, with this rank's own word of y;
//   - the hc write reads each word's `hc` stream words of h and its gains.
// Each step is a loop over the thread's words that waits for one word's loads before it asks for
// the next, and the write waits for each stream's word in turn. Under --p2p off the peer's message
// sits in pinned host memory (fine-grained, uncached), so every read of it is a PCIe round trip.
// At a 16-row verify (two words a thread, nb_for's 4 blocks of 1024 threads) that is four host
// round trips after the flag's (the check twice, the reduce twice) and eight dependent loads of h
// behind the handshake on every all-reduce, 96 a step, and the second read of the message is a
// whole crossing of the link that buys nothing.
//
// This kernel keeps the protocol and the arithmetic and changes only when the bytes are asked for:
//   - before the push: every word of y the thread owns, all at once;
//   - right after the flag goes out: behind each word its gains and its `HC` stream words of h,
//     all at once (this rank's VRAM; they land while thread 0 waits for the peer's flag, where the
//     old kernel had nothing in flight). Not before the flag: the push check's barrier and the
//     flag's release wait for every load a wave has in flight, so loads issued earlier would hold
//     the flag the peer is waiting for;
//   - after the handshake, inside the push check: every word of the peer's message the thread owns,
//     issued at once and kept in registers, so the bytes the check passed are the bytes reduced;
//   - then the reduce and the write from registers: no load after the check.
//
// The protocol is r4d_ar_hc_write_kernel's: the same sequence step and slot (r4d_ar_seq_take), the
// same words a block owns (w = ceil(n16 / nb) a block, word k at thread (k - start) % nt), the same
// push layout and check words (r4d_archk_put / r4d_archk_wait with the same indices), the same
// drain, flag and spin, the same link release. So the two kernels can serve the two ranks of one
// all-reduce in either combination, and share an instance's counters and slots with every other
// two-rank kernel. The arithmetic is the same expressions on the same bits: the sum as
// vadd<__hip_bfloat16, 8> (f32 add, (__hip_bfloat16) rounding), the write as r4d_ar_hc_write_word
// (f32 gain times y, f32 add, f2bf). So y and h are byte-identical to the two-read kernel's.
//
// Words a thread: W = ceil(w / nt), a template argument (1, 2 or 4; a dead word's loads take the
// block's last word, so no load is guarded and none waits apart; four words only in blocks of at
// most 512 threads, whose registers hold them). Streams: HC (2 or 4), so every word of h is a
// register. A shape outside those (another hc, more than four words a thread, four in a wider
// block) is not served, and the caller launches the two-read kernel.
#include "r4d.h"
#include "r4d_emit.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_hc.h"       // f2bf / bf2f through r4d_gdn_wmma.h: hc_write's arithmetic
#include <hip/hip_bf16.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

constexpr unsigned long long kAr1rSpinMax = 4000000000ULL;   // R4D_AR_SPIN_MAX's value

__device__ __forceinline__ void ar1r_store_rel(unsigned int* p, unsigned int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int ar1r_load_acq(const unsigned int* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void ar1r_store_drain() {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  __threadfence_system();
#endif
}

// vadd<__hip_bfloat16, 8> of r4d_ar_oneshot_2rank_exact.hip: eight bf16 sums in f32, each stored
// through (__hip_bfloat16).
__device__ __forceinline__ int4 ar1r_add_bf16x8(const int4& a, const int4& b) {
  int4 r;
  const __hip_bfloat16* pa = reinterpret_cast<const __hip_bfloat16*>(&a);
  const __hip_bfloat16* pb = reinterpret_cast<const __hip_bfloat16*>(&b);
  __hip_bfloat16* pr = reinterpret_cast<__hip_bfloat16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; ++j) pr[j] = (__hip_bfloat16)((float)pa[j] + (float)pb[j]);
  return r;
}

// r4d_ar_hc_write_word over a word of h already in a register: he[j] = f2bf(bf2f(he[j]) + g *
// bf2f(y[j])), the gain as hc_write reads it.
__device__ __forceinline__ int4 ar1r_write_word(int4 hv, unsigned short gain, const float* v) {
  const float g = bf2f(gain);
  unsigned short* he = reinterpret_cast<unsigned short*>(&hv);
#pragma unroll
  for (int j = 0; j < 8; ++j) he[j] = f2bf(bf2f(he[j]) + g * v[j]);
  return hv;
}

/* Four words a thread hold 4 * (2 + HC) 16-byte registers' worth, more than a 1024-thread block's
 * share of the register file at HC 4: that form takes at most 512 threads (the launcher's rule). */
constexpr int ar1r_max_threads(int W) { return W >= 4 ? 512 : 1024; }

template <int W, int HC>
__global__ __launch_bounds__(ar1r_max_threads(W)) void r4d_ar_hc_write_1r_kernel(
    int4* __restrict__ y4, int4* peer_base, const int4* my_base, unsigned int* peer_flags,
    unsigned int* my_flags, unsigned int* seq_ctrs, const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ h, int n16, int n, long irow, long hrow, int slot_stride16,
    int drain, int acq, unsigned int nbw, long long* gate, unsigned int* gate_ctr) {
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int slot = (int)s_slot;
  int4* ps = peer_base + (size_t)slot * slot_stride16;
  const int4* ms = my_base + (size_t)slot * slot_stride16;

  const int w = (n16 + nb - 1) / nb;      // 16B words per block, as the two-read kernel's
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;
  const int last = end - 1;               // >= 0, since n16 >= 1: a dead word's load address
  const int wpr = n >> 3;                 // 16B words a row

  /* This thread's words, the two-read kernel's k = start + tid + j * nt. A dead one (past the
   * block's end) loads the block's last word and is neither pushed, hashed nor stored. */
  int kk[W];
  bool live[W];
#pragma unroll
  for (int j = 0; j < W; ++j) {
    const int k = start + tid + j * nt;
    live[j] = k < end;
    kk[j] = live[j] ? k : last;
  }

  /* ---- every word of y at once, then the push and the push check's sum, as the two-read
   * kernel's */
  int4 yv[W];
#pragma unroll
  for (int j = 0; j < W; ++j) yv[j] = y4[kk[j]];
  unsigned int hck = 0u;
#pragma unroll
  for (int j = 0; j < W; ++j)
    if (live[j]) {
      ps[kk[j]] = yv[j];
      hck += r4d_archk_u4(yv[j], 4u * (unsigned)kk[j]);
    }
  r4d_archk_put(hck, peer_flags, nbw, (unsigned)slot, (unsigned)b, s);
  if (drain == 1) __threadfence_system();
  else if (drain == 3) ar1r_store_drain();
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    ar1r_store_rel(&peer_flags[b], s);
  }

  /* ---- the flag is out: each word's gains and stream words, all at once, landing under the wait
   * for the peer's flag (thread 0's first poll waits for its wave's, a VRAM round trip under a
   * PCIe one) and the barrier behind it */
  long hoff[W];
  unsigned short gv[W][HC];
  int4 hv[W][HC];
#pragma unroll
  for (int j = 0; j < W; ++j) {
    const int row = kk[j] / wpr, i0 = (kk[j] - row * wpr) * 8;
    hoff[j] = (long)row * hrow + i0;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      gv[j][c] = inj[(long)row * irow + c];
      hv[j][c] = *reinterpret_cast<const int4*>(h + hoff[j] + (long)c * n);
    }
  }
  if (tid == 0) {
    unsigned long long z = 0;
    while (r4d_ar_seq_behind(ar1r_load_acq(&my_flags[b]), s)) {
      if (++z > kAr1rSpinMax) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();

  /* ---- the one read: the check's loads, all at once, kept for the reduce. A try that fails
   * leaves pv to the next try, which loads every word again. */
  int4 pv[W];
  r4d_archk_wait(my_flags, nbw, (unsigned)slot, (unsigned)b, s, [&](unsigned int& hh) {
#pragma unroll
    for (int j = 0; j < W; ++j) pv[j] = ms[kk[j]];
#pragma unroll
    for (int j = 0; j < W; ++j)
      if (live[j]) hh += r4d_archk_u4(pv[j], 4u * (unsigned)kk[j]);
  });
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  /* ---- the reduce and the write, from registers */
#pragma unroll
  for (int j = 0; j < W; ++j) {
    if (!live[j]) continue;
    const int4 r = ar1r_add_bf16x8(yv[j], pv[j]);
    y4[kk[j]] = r;
    const unsigned short* re = reinterpret_cast<const unsigned short*>(&r);
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = bf2f(re[e]);
#pragma unroll
    for (int c = 0; c < HC; ++c)
      *reinterpret_cast<int4*>(h + hoff[j] + (long)c * n) = ar1r_write_word(hv[j][c], gv[j][c], v);
  }
}

/* ---- the switch: RADIANCE_AR_ONEREAD, read once a process. r4d_ar_pin_oneread sets it for the
 * process and r4d_ar_pin_oneread_here for the calling thread alone (a test's rank: one rank on each
 * kernel), both for tests. */
std::atomic<int> g_1r_pin{ -1 };   // -1: the environment
thread_local int t_1r_pin = -1;    // -1: the process's
thread_local long t_1r_count = 0;  // the calling thread's launches of this kernel, for tests

int oneread_env() {
  static const int v = [] {
    const char* e = std::getenv("RADIANCE_AR_ONEREAD");
    if (!e || !*e || !std::strcmp(e, "0")) return 0;
    if (!std::strcmp(e, "1")) {
      std::fprintf(stderr, "[r4d] RADIANCE_AR_ONEREAD=1: the two-rank ar_hc_write reads the "
                           "peer's message once, every load in flight at once (mainlobe/ar2)\n");
      return 1;
    }
    std::fprintf(stderr, "[r4d] RADIANCE_AR_ONEREAD=\"%s\" ignored (1 or 0): ar_hc_write keeps "
                         "the two-read kernel\n", e);
    return 0;
  }();
  return v;
}

std::once_flag g_1r_said;

template <int W, int HC>
int ar1r_emit(long stream, int nb, int nt, long y, long peer_scratch, long my_scratch,
              long peer_flags, long my_flags, long seq_ctrs, long inj, long h, int n16, int n,
              long irow, long hrow, int slot_stride16, int drain, int acq, unsigned nbw, long gate,
              long gate_ctr) {
  return R4D_EMIT((RadStream)stream, (r4d_ar_hc_write_1r_kernel<W, HC>), dim3(nb), dim3(nt), 0,
                  (int4*)y, (int4*)peer_scratch, (const int4*)my_scratch, (unsigned*)peer_flags,
                  (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj,
                  (unsigned short*)h, n16, n, irow, hrow, slot_stride16, drain, acq, nbw,
                  (long long*)gate, (unsigned int*)gate_ctr);
}

}  // namespace

extern "C" int r4d_ar_oneread_on(void) {
  if (t_1r_pin >= 0) return t_1r_pin;
  const int p = g_1r_pin.load(std::memory_order_relaxed);
  return p >= 0 ? p : oneread_env();
}

extern "C" void r4d_ar_pin_oneread(int on) {
  g_1r_pin.store(on < 0 ? -1 : (on ? 1 : 0), std::memory_order_relaxed);
}

extern "C" void r4d_ar_pin_oneread_here(int on) { t_1r_pin = on < 0 ? -1 : (on ? 1 : 0); }

extern "C" long r4d_ar_hc_write_1r_count(void) { return t_1r_count; }

extern "C" void r4d_ar_1r_launched(void) { ++t_1r_count; }

extern "C" int r4d_ar_hc_write_1r_words(long n16, long nb, long nt) {
  if (n16 < 1 || nb < 1 || nt < 1) return 0;
  const long w = (n16 + nb - 1) / nb;
  return (int)((w + nt - 1) / nt);
}

extern "C" int r4d_ar_hc_write_1r_launch(long peer_scratch, long my_scratch, long peer_flags,
                                         long my_flags, long seq_ctrs, long slot_stride16, long y,
                                         long inj, long h, long n16, long n, long hc, long irow,
                                         long hrow, long stream, long nb, long nt, long drain,
                                         long acq, long nbw, long gate, long gate_ctr) {
  /* The caller's geometry (r4d_ar_hc_write's clamps); refused here only where this kernel's
   * assumptions do not hold, which r4d_ar_hc_write has checked already. */
  if (n16 < 1 || n <= 0 || n % 8 || hrow % 8 || nb < 1 || nb > nbw || nt < 32 || nt > 1024 ||
      nt % 32 || n16 > slot_stride16)
    return -1;
  const int words = r4d_ar_hc_write_1r_words(n16, nb, nt);
  const int Wt = words <= 1 ? 1 : words <= 2 ? 2 : words <= 4 ? 4 : 0;
  if (!Wt || nt > ar1r_max_threads(Wt) || (hc != 2 && hc != 4)) {
    std::call_once(g_1r_said, [&] {
      std::fprintf(stderr, "[r4d] RADIANCE_AR_ONEREAD: ar_hc_write at %ld words, hc %ld, %d "
                           "words a thread is not served; the two-read kernel runs it (and any "
                           "like it)\n", n16, hc, words);
    });
    return 1;
  }
#define AR1R(WW, HH)                                                                          \
  ar1r_emit<WW, HH>(stream, (int)nb, (int)nt, y, peer_scratch, my_scratch, peer_flags, my_flags, \
                    seq_ctrs, inj, h, (int)n16, (int)n, irow, hrow, (int)slot_stride16,        \
                    (int)drain, (int)acq, (unsigned)nbw, gate, gate_ctr)
  int rc;
  if (hc == 4) rc = Wt == 1 ? AR1R(1, 4) : Wt == 2 ? AR1R(2, 4) : AR1R(4, 4);
  else         rc = Wt == 1 ? AR1R(1, 2) : Wt == 2 ? AR1R(2, 2) : AR1R(4, 2);
#undef AR1R
  if (rc != RAD_OK) return -2;
  ++t_1r_count;
  return 0;
}
