// r4d_prefetch.hip - r4d_rad_prefetch: read weights' leading bytes into the on-die cache.
//
// A decode step at a few rows streams each weight once from memory, and the all-reduce between two
// GEMMs leaves memory idle for its whole round trip: ~20 us at a DFlash2 verify's 8 rows on 4x
// R9700. A read issued on the second lane in that window puts the next GEMM's first bytes in the
// 64 MB Infinity Cache, and the GEMM then streams them from there. On four cards (a microbenchmark
// of the 8-row two-shot and a GEMM-like stream of a cold 29 MB weight) 16 MB read beside the
// all-reduce took a layer from 84.0 us to 70.1; the same read on the same stream gained nothing.
// (Upstream v1.11.0, ab2b3be.)
//
// It writes nothing at all. Each lane folds its loads into one word and hands it to an empty
// `asm volatile`, which the compiler can neither drop nor see into, so the loads stay.
//
// Nothing here reaches HIP's runtime: no allocation at launch and no `__device__` word, which HIP's
// runtime registers and places itself (the engine records only fat binaries and functions). Such a
// word cost ~8% of a DFlash2 step on 4x R9700, for a reason not pinned down.
//
// MAINLOBE, against upstream's single weight:
//   * up to kPfMax weights in one launch (`w`, then the optional `w1`..`w7`), read in that order,
//     `bytes` the read's total over all of them -- so the one read beside an all-reduce can cover
//     a gated-residual connection's norm, gains and two mixing matrices and the GEMM after them;
//   * four loads in flight a lane, not one: 64 workgroups of one load a lane keep ~256 KB in
//     flight, about a third of the card's memory rate at its latency;
//   * a weight whose element width the tensor does not state is skipped rather than read for
//     `bytes` (upstream read it unclamped);
//   * no chained form: this tree has no chained launches (upstream's RadKernelChainFn), so the
//     read goes on the second lane, behind a join (rad_arch.h prefetch_beside), or (arpf2) on the
//     first lane right after the kernel it sits beside, which the core launches without the AQL
//     barrier bit so the two run together (rad_arch.h prefetch_after, Ctx::issue_body).
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include <cstdint>
#if defined(__HIP__)
#include <hip/hip_ext.h>   // hipExtLaunchKernelGGL, for r4d_selftest's any-order launch below
#endif

// Where a lane's fold goes. On the card an empty asm keeps the loads; a test may define it to
// collect the folds (tests/r4d_emu/test_prefetch.cpp), as it may R4D_EMIT.
#ifndef R4D_PREFETCH_SINK
#if defined(__HIP_DEVICE_COMPILE__)
#define R4D_PREFETCH_SINK(v) asm volatile("" ::"v"(v))
#else
#define R4D_PREFETCH_SINK(v) asm volatile("" ::"r"(v))
#endif
#endif

namespace {

constexpr int kPfMax = 8;      // weights one read takes (the schema's `w` .. `w7`)
constexpr int kPfUnroll = 4;   // loads a lane keeps in flight

// The weights a launch reads, by value: each one's base and its count of 16-byte words; 0 words
// for an absent slot.
struct PfList {
  const int4* p[kPfMax];
  unsigned long long n16[kPfMax];
};

__device__ __forceinline__ unsigned pf_fold(int4 v) { return (unsigned)(v.x ^ v.y ^ v.z ^ v.w); }

__global__ __launch_bounds__(256) void prefetch_kernel(PfList L) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t nt  = (size_t)gridDim.x * blockDim.x;
  unsigned acc = 0;
  // Weight by weight, every lane over each: the grid reads the first weight before the second, as
  // the kernels after it do.
  for (int k = 0; k < kPfMax; ++k) {
    const int4* __restrict__ p = L.p[k];
    const size_t n = (size_t)L.n16[k];
    size_t i = tid;
    for (; i + (kPfUnroll - 1) * nt < n; i += kPfUnroll * nt) {
      int4 v[kPfUnroll];
#pragma unroll
      for (int u = 0; u < kPfUnroll; ++u) v[u] = p[i + (size_t)u * nt];
#pragma unroll
      for (int u = 0; u < kPfUnroll; ++u) acc ^= pf_fold(v[u]);
    }
    for (; i < n; i += nt) acc ^= pf_fold(p[i]);
  }
  R4D_PREFETCH_SINK(acc);
}

}  // namespace

extern "C" int r4d_rad_layout_any(const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, RadLayout*) {
  return RAD_LAYOUT_ANY;
}

namespace {

/* The launch's list and workgroup count from its arguments: RAD_OK with *words 0 for a read of
 * nothing, or a refusal. */
int pf_plan(const RadArgs* a, PfList* out, unsigned long long* out_words, int* out_nb) {
  *out_words = 0;
  const RadTensor* w0 = r4d_opt(a, 0);
  if (!w0 || !w0->data) return R4D_NO(RAD_E_INVAL);
  long long left = r4d_geti_or(a, "bytes", 0);
  if (left <= 0) return RAD_OK;
  PfList L{};
  unsigned long long words = 0;
  for (int k = 0; k < kPfMax && left >= 16; ++k) {
    const RadTensor* w = r4d_opt(a, k);
    if (!w || !w->data) continue;   // an absent optional weight
    // Never past what the tensor says it holds, its dtype giving an element's width; a width the
    // tensor does not state cannot bound the read, so that weight is left alone.
    const int bits = rad_dtype_bits(w->dtype);
    if (bits <= 0) continue;
    long long n = 1;
    for (uint32_t i = 0; i < w->rank; ++i) n *= w->shape[i];
    const long long have = n * bits / 8;
    if (have <= 0) continue;
    if ((uintptr_t)w->data % 16) return R4D_NO(RAD_E_ALIGN);
    const long long take = left < have ? left : have;
    L.p[k] = (const int4*)w->data;
    L.n16[k] = (unsigned long long)(take / 16);
    words += L.n16[k];
    left -= take;
  }
  int nb = r4d_cfg_prefetch_nb(a);
  if (nb < 1) nb = 64;
  *out = L;
  *out_words = words;
  *out_nb = nb;
  return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_prefetch(const RadArgs* a, RadStream stream) {
  PfList L{};
  unsigned long long words = 0;
  int nb = 0;
  const int rc = pf_plan(a, &L, &words, &nb);
  if (rc != RAD_OK || !words) return rc;
  return R4D_EMIT(stream, prefetch_kernel, dim3((unsigned)nb), dim3(256), 0, L);
}

#if defined(__HIP__)
/* MAINLOBE arpf2, r4d_selftest --perfarpf only: the same read launched through HIP's own runtime
 * with its any-order flag, so the packet goes without the AQL barrier bit and starts beside the
 * kernel before it on its stream -- what the engine's lane-0 form does through its own backend
 * (Ctx::issue_body, rad_dev_dispatch_beside), without the engine. HIP streams only: the engine's
 * AQL backend serves hipLaunchKernel and nothing calls this there. */
extern "C" int r4d_selftest_prefetch_any_order(const RadArgs* a, RadStream stream) {
  PfList L{};
  unsigned long long words = 0;
  int nb = 0;
  const int rc = pf_plan(a, &L, &words, &nb);
  if (rc != RAD_OK || !words) return rc;
  hipExtLaunchKernelGGL(prefetch_kernel, dim3((unsigned)nb), dim3(256), 0, (hipStream_t)stream,
                        nullptr, nullptr, hipExtAnyOrderLaunch, L);
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#endif
