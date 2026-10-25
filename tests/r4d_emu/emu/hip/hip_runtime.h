/* tests/r4d_emu: SIMT emulator shim that runs libr4d kernel source on the host. Each GPU thread
 * is a fiber on one OS thread; __syncthreads and cross-lane ops are barriers the scheduler
 * enforces, a barrier some threads never reach is reported as a deadlock, and lanes of a wave
 * that meet at different cross-lane ops as a divergence. Test-only.
 *
 * Blocks run one after another unless a test sets emu_resident (emu/emu.cpp): then that many
 * blocks run at once, each on its own OS thread, dispatched in grid order as the card dispatches
 * workgroups. A block's LDS is its thread's: __shared__ is static thread_local, which is the same
 * single instance as before when one thread runs every block. */
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __shared__ static thread_local
#define __constant__
#define __forceinline__ inline
#define __launch_bounds__(n)
/* R4D_WAVES (r4d_common.h) names a kernel attribute; on the host it becomes an empty attribute */
#define amdgpu_waves_per_eu(lo, hi)
#define __align__(n) __attribute__((aligned(n)))

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
typedef void* hipStream_t;
typedef int hipError_t;
enum { hipSuccess = 0 };
inline hipError_t hipGetLastError() { return 0; }
/* one device, with the R9700's 64 KiB of LDS a workgroup, which launchers size dynamic LDS by,
 * and its 32 WGPs (what multiProcessorCount reports on RDNA), which some launchers size grids by */
struct hipDeviceProp_t { size_t sharedMemPerBlock; int multiProcessorCount; };
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
/* no graphs: a stream never captures */
enum hipStreamCaptureStatus { hipStreamCaptureStatusNone = 0 };
inline hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* s) {
    *s = hipStreamCaptureStatusNone;
    return hipSuccess;
}
/* every launch runs to completion before it returns */
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
/* __device__ variables are host globals, so a symbol copy is a memcpy */
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
#define HIP_SYMBOL(s) (&(s))
inline hipError_t hipMemcpyFromSymbol(void* dst, const void* sym, size_t n, size_t off, hipMemcpyKind) {
    std::memcpy(dst, (const char*)sym + off, n);
    return hipSuccess;
}
inline hipError_t hipMemcpyToSymbol(const void* sym, const void* src, size_t n, size_t off, hipMemcpyKind) {
    std::memcpy((char*)sym + off, src, n);
    return hipSuccess;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) {
    *p = hipDeviceProp_t{};
    p->sharedMemPerBlock = 64 * 1024;
    p->multiProcessorCount = 32;
    return hipSuccess;
}

struct EmuIdx { unsigned x, y, z; };
EmuIdx& emu_thread_idx();
EmuIdx& emu_block_idx();
EmuIdx& emu_block_dim();
EmuIdx& emu_grid_dim();
#define threadIdx (emu_thread_idx())
#define blockIdx (emu_block_idx())
#define blockDim (emu_block_dim())
#define gridDim (emu_grid_dim())
void __syncthreads();
/* A barrier for the calling lane's wave. libr4d code whose lanes read LDS slots their neighbours
 * wrote just before, relying on the wave's lockstep (r4d_hc_bf16.hip's staged dots), calls it
 * through R4D_EMU_WAVE_SYNC, which a build leaves empty. */
void emu_wave_sync();
#define R4D_EMU_WAVE_SYNC() emu_wave_sync()
/* the block barrier, returning whether any thread passed a nonzero predicate */
int __syncthreads_or(int p);
int emu_bpermute(int addr, int v);
int emu_readlane(int v, int lane);
#define __builtin_amdgcn_ds_bpermute(a, v) emu_bpermute((a), (v))
#define __builtin_amdgcn_readlane(v, l) emu_readlane((v), (l))
unsigned emu_ballot(bool p);
#define __builtin_amdgcn_ballot_w32(p) emu_ballot((p))
/* HIP's __ballot: the wave32 mask, zero-extended */
inline unsigned long long __ballot(int p) { return emu_ballot(p != 0); }
inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
/* v_readfirstlane_b32: a cross-lane op is a wave barrier here, so every lane is active, lane 0 first */
#define __builtin_amdgcn_readfirstlane(v) emu_readlane((v), 0)
/* DPP16 row_shl, row_shr and row_xmask with every row and bank written; a source outside the row
 * reads 0 under bound_ctrl, else leaves `old`. Other controls and masks are reported. */
int emu_update_dpp(int old, int src, int ctrl, int row_mask, int bank_mask, bool bound_ctrl);
#define __builtin_amdgcn_update_dpp(o, s, c, rm, bm, bc) emu_update_dpp((o), (s), (c), (rm), (bm), (bc))
/* v_permlanex16_b32: lane L reads the lane of the other row of sixteen that L's selector names */
int emu_permlanex16(int old, int src, unsigned sel_lo, unsigned sel_hi, bool fi, bool bc);
#define __builtin_amdgcn_permlanex16(o, s, lo, hi, fi, bc) emu_permlanex16((o), (s), (lo), (hi), (fi), (bc))
/* v_perm_b32: result byte i is the byte of {a, b} (b low) that selector byte i names; 8-11 a sign
 * byte (bit 15 or 31 of b, then of a), 12 zero, 13 and up 0xff */
inline unsigned emu_perm(unsigned a, unsigned b, unsigned sel) {
    const unsigned long long d = ((unsigned long long)a << 32) | b;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned s = (sel >> (8 * i)) & 0xffu;
        unsigned v = s >= 13 ? 0xffu : s == 12 ? 0u : s >= 8 ? ((d >> (16 * (s - 8) + 15)) & 1u) * 0xffu
                                                           : (unsigned)(d >> (8 * s)) & 0xffu;
        r |= v << (8 * i);
    }
    return r;
}
#define __builtin_amdgcn_perm(a, b, s) emu_perm((a), (b), (s))
/* HIP's __byte_perm: result byte i is the byte of {y, x} (x low) that the low three bits of
 * nibble i of s name; only the low four nibbles are read */
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned long long d = ((unsigned long long)y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (unsigned)((d >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return r;
}
/* s_barrier is the workgroup barrier. Fibers share one memory and switch only at barriers, so a
 * fence or a scheduling barrier orders nothing more. */
#define __builtin_amdgcn_s_barrier() __syncthreads()
#define __builtin_amdgcn_fence(...) ((void)0)
#define __builtin_amdgcn_sched_barrier(m) ((void)0)
/* r4d_ar_seq.h's push check (the 2-rank all-reduce family, PR #209) sleeps and times out on the
 * card's 100 MHz wall clock. The fork's r4d_gemm_fp8a8.hip includes that header for its fused
 * all-reduce, so the emulator sees these; nothing it runs reaches the check. A spin's sleep is
 * emu_sleep: nothing when blocks run one at a time (a wait then finds its count already there),
 * a short OS sleep when blocks run at once, so the thread a waiter is on gives way to the rest. */
void emu_sleep();
#define __builtin_amdgcn_s_sleep(n) emu_sleep()
inline unsigned long long wall_clock64() { return 0ull; }
/* LDS atomics: fibers switch only at barriers, so a plain read-modify-write is indivisible */
template <class T>
inline T atomicAdd(T* p, T v) { const T o = *p; *p = o + v; return o; }
template <class T>
inline T atomicMin(T* p, T v) { const T o = *p; if (v < o) *p = v; return o; }
template <class T>
inline T atomicOr(T* p, T v) { const T o = *p; *p = o | v; return o; }
template <class T>
inline T atomicMax(T* p, T v) { const T o = *p; if (v > o) *p = v; return o; }
template <class T>
inline T atomicCAS(T* p, T expect, T v) { const T o = *p; if (o == expect) *p = v; return o; }
/* v_wmma_f32_16x16x16_bf16 (gfx12, wave32): A[M][K] lane M + 16 * (K / 8) element K % 8; B[K][N]
 * lane N + 16 * (K / 8) element K % 8; D[M][N] lane N + 16 * (M / 8) element M % 8 */
typedef short emu_v8s __attribute__((ext_vector_type(8)));
typedef float emu_v8f __attribute__((ext_vector_type(8)));
emu_v8f emu_wmma_bf16(emu_v8s a, emu_v8s b, emu_v8f c);
/* the __bf16 fragments of r4d_gdn_wmma.h, the same bits */
typedef __bf16 emu_v8bf __attribute__((ext_vector_type(8)));
inline emu_v8f emu_wmma_bf16(emu_v8bf a, emu_v8bf b, emu_v8f c) {
    return emu_wmma_bf16(__builtin_bit_cast(emu_v8s, a), __builtin_bit_cast(emu_v8s, b), c);
}
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c) emu_wmma_bf16((a), (b), (c))
typedef _Float16 emu_v8h __attribute__((ext_vector_type(8)));
emu_v8f emu_wmma_f16(emu_v8h a, emu_v8h b, emu_v8f c);
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c) emu_wmma_f16((a), (b), (c))
/* v_wmma_f32_16x16x16_fp8_fp8 (gfx12, wave32): the bf16 form's layout with eight E4M3 bytes a
 * lane, element e in byte e. Each output is c plus its 16 products in k order: not the hardware's
 * internal order, but a function of the output's own row, column and c alone, as the hardware's
 * is, which is what a comparison of two kernels over the same fragments relies on. */
typedef int emu_v2i __attribute__((ext_vector_type(2)));
emu_v8f emu_wmma_fp8(emu_v2i a, emu_v2i b, emu_v8f c);
#define __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c) emu_wmma_fp8((a), (b), (c))
/* v_wmma_i32_16x16x16_iu8 (gfx12, wave32): the fp8 form's layout, the bytes as int8 (both signed;
 * an unsigned operand or clamping is reported when reached), each output c plus its 16 integer
 * products. Exact: float holds every partial a 128-K block reaches (|sum| < 2^24). */
typedef int emu_v8i __attribute__((ext_vector_type(8)));
emu_v8i emu_wmma_iu8(bool sa, emu_v2i a, bool sb, emu_v2i b, emu_v8i c, bool clamp);
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa, a, sb, b, c, cl) \
    emu_wmma_iu8((sa), (a), (sb), (b), (c), (cl))
/* global_load_tr_b128: not emulated; reported when reached */
emu_v8s emu_load_tr_b128(const void* p);
#define __builtin_amdgcn_global_load_tr_b128_v8i16(p) emu_load_tr_b128((const void*)(p))
/* v_cvt_pk_fp8_f32 (gfx12, OCP E4M3): converts a and b into the low half of `old` (hi false) or
 * its high half, keeping the other half; round to nearest even. Matches the saturating encoder
 * rad_f32_to_fp8e4m3 on inputs a kernel has already clamped to +-448. */
int emu_cvt_pk_fp8(float a, float b, int old, bool hi);
#define __builtin_amdgcn_cvt_pk_fp8_f32(a, b, old, hi) emu_cvt_pk_fp8((a), (b), (old), (hi))
/* v_cvt_pk_f32_fp8 (gfx12, OCP E4M3): bytes 0 and 1 of `w` (hi false) or 2 and 3, exactly. */
typedef float emu_v2f __attribute__((ext_vector_type(2)));
emu_v2f emu_cvt_pk_f32_fp8(int w, bool hi);
#define __builtin_amdgcn_cvt_pk_f32_fp8(w, hi) emu_cvt_pk_f32_fp8((w), (hi))
extern int emu_last_block;     /* threads a block of the last grid had: which kernel ran */
extern dim3 emu_last_grid;     /* the last launch's grid, as the launcher sized it */
extern int emu_resident;       /* > 1: that many blocks run at once, on their own OS threads */
extern int emu_jitter_us;      /* with emu_resident: up to this many us before each block starts */

/* Global atomics are the host's sequentially consistent ones and a fence is a full fence. With
 * blocks one after another that is a plain read-modify-write in launch order, enough for the
 * split-K arrival pattern (r4d_lora_bf16.hip): the last block of a group in launch order is the
 * one that reduces. With blocks at once (emu_resident) the counters a kernel's workgroups share
 * work as they do across the card's CUs. */
inline void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#define __HIP_MEMORY_SCOPE_AGENT 3
#define __hip_atomic_fetch_add(p, v, order, scope) emu_atomic_fetch_add((p), (v))
template <typename T, typename V> inline T emu_atomic_fetch_add(T* p, V v) {
    return __atomic_fetch_add(p, (T)v, __ATOMIC_SEQ_CST);
}
/* The two-rank collectives' handshake (r4d_ar_seq.h and the kernels behind it): system-scope
 * loads and stores are atomic accesses and the fence a full one, as above. A test runs the ranks
 * one after another and seeds the flags a waiting rank reads (tests/r4d_emu/test_argemm.cpp), so a
 * spin finds its flag already raised. */
#define __HIP_MEMORY_SCOPE_SYSTEM 4
#define __hip_atomic_load(p, order, scope) emu_atomic_load((p))
#define __hip_atomic_store(p, v, order, scope) emu_atomic_store((p), (v))
template <typename T> inline T emu_atomic_load(const T* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
template <typename T, typename V> inline void emu_atomic_store(T* p, V v) {
    __atomic_store_n(p, (T)v, __ATOMIC_SEQ_CST);
}
inline void __threadfence_system() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
/* The device allocations a unit makes for itself (counter blocks): host memory ending at an
 * inaccessible page, so a counter or slot index past the block faults instead of landing in the
 * next allocation (the card would not fault there either, so this is the stronger check). The
 * block starts 16-byte aligned, at most 15 bytes short of the page; the mapping is recorded just
 * before it for hipFree. */
inline hipError_t hipMalloc(void** p, size_t n) {
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE), want = ((n ? n : 1) + 15) & ~(size_t)15;
    const size_t body = (want + 2 * sizeof(size_t) + pg - 1) / pg * pg;
    char* const m = (char*)mmap(nullptr, body + pg, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == (char*)MAP_FAILED) return 2;
    if (mprotect(m + body, pg, PROT_NONE) != 0) { munmap(m, body + pg); return 2; }
    char* const q = m + body - want;
    ((size_t*)q)[-2] = (size_t)m;
    ((size_t*)q)[-1] = body + pg;
    *p = q;
    return 0;
}
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { std::memset(p, v, n); return 0; }
inline hipError_t hipMemset(void* p, int v, size_t n) { std::memset(p, v, n); return 0; }
inline hipError_t hipFree(void* p) {
    if (p) munmap((void*)((size_t*)p)[-2], ((size_t*)p)[-1]);
    return 0;
}

struct alignas(4)  uchar4 { unsigned char x, y, z, w; };
inline uchar4 make_uchar4(unsigned char a, unsigned char b, unsigned char c, unsigned char d) {
    return uchar4{a, b, c, d};
}
/* The four-wide types at four-byte alignment, not HIP's sixteen: a kernel may move one through LDS
 * at a row pitch that is only 8-byte aligned (hc_read's decode tiles, 136-byte rows), which the
 * card serves and an aligned x86 move would fault on. */
struct alignas(8)  uint2  { unsigned x, y; };
struct uint4  { unsigned x, y, z, w; };
struct int4   { int x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a, b, c, d}; }
inline uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }   /* v_rsq_f32 is within an ulp of it */
/* The same for the correctly rounded form: a test compares two kernels that both take it. */
inline float __frsqrt_rn(float x) { return 1.0f / std::sqrt(x); }
/* The device's fast exponential is not bit-exact to expf; here it is expf, so a test compares two
 * kernels that both take it, never a kernel against a host value of it. */
inline float __expf(float x) { return std::exp(x); }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int u) { float f; std::memcpy(&f, &u, 4); return f; }
inline int __float_as_int(float f) { int u; std::memcpy(&u, &f, 4); return u; }
/* The float shuffles over ds_bpermute, for one-dimensional blocks, within groups of `width`
 * lanes: __shfl_xor reads lane L ^ mask, __shfl lane `src`, __shfl_down lane L + delta (its own
 * value past the group's end) */
inline float emu_shfl_from(float v, int src) {
    return __int_as_float(emu_bpermute(src << 2, __float_as_int(v)));
}
inline float __shfl_xor(float v, int mask, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_shfl_from(v, (lane & ~(width - 1)) | ((lane ^ mask) & (width - 1)));
}
inline float __shfl(float v, int src, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_shfl_from(v, (lane & ~(width - 1)) | (src & (width - 1)));
}
inline float __shfl_down(float v, unsigned delta, int width = 32) {
    const int lane = (int)threadIdx.x & 31, in_group = lane & (width - 1);
    return emu_shfl_from(v, in_group + (int)delta < width ? lane + (int)delta : lane);
}
/* HIP's integer __shfl_xor: the lane's bits, exactly. Without these an int or unsigned argument
 * would take the float form above by conversion, losing every value past 2^24 (r4d_ar_seq.h's push
 * check sums 32-bit hashes across the wave, MAINLOBE ar2). */
inline int __shfl_xor(int v, int mask, int width = 32) {
    const int lane = (int)threadIdx.x & 31;
    return emu_bpermute(((lane & ~(width - 1)) | ((lane ^ mask) & (width - 1))) << 2, v);
}
inline unsigned __shfl_xor(unsigned v, int mask, int width = 32) {
    return (unsigned)__shfl_xor((int)v, mask, width);
}
/* HIP declares the classification functions in the global namespace */
using std::isfinite;
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }

/* one block at a time, every thread a fiber; `dyn_lds` bytes of dynamic LDS */
void emu_run_grid(dim3 grid, dim3 block, void (*body)(void*), void* ctx, size_t dyn_lds = 0);
template <typename K, typename A>
struct EmuCall { K k; A a; static void run(void* p) { auto* c = (EmuCall*)p; c->k(c->a); } };
template <typename A>
void emu_launch(void (*k)(A), dim3 g, dim3 b, A a) {
    EmuCall<void (*)(A), A> c{k, a};
    emu_run_grid(g, b, &EmuCall<void (*)(A), A>::run, &c);
}
#define R4D_KLAUNCH(kernel, grid, block, stream, ...) emu_launch(&kernel, grid, block, __VA_ARGS__)

/* R4D_EMIT (r4d_emit.h): every argument converted to its parameter's type, as r4d_emit does, and
 * `lds` bytes of dynamic LDS; the kernel's name is kept in emu_last_kernel, and in emu_kernel_log
 * (the first 16 since a test last set emu_kernel_log_n to 0; the count goes on). Returns RAD_OK. */
extern const char* emu_last_kernel;
extern const char* emu_kernel_log[16];
extern int emu_kernel_log_n;
template <class... P, class... A>
int emu_emit(const char* name, void (*k)(P...), dim3 g, dim3 b, size_t lds, const A&... a) {
    static_assert(sizeof...(P) == sizeof...(A),
                  "a kernel argument list must match the kernel's parameter list");
    struct Call {
        void (*k)(P...);
        std::tuple<P...> v;
        static void run(void* p) { Call* c = (Call*)p; std::apply(c->k, c->v); }
    };
    Call c{k, std::tuple<P...>(static_cast<P>(a)...)};
    emu_last_kernel = name;
    if (emu_kernel_log_n >= 0 && emu_kernel_log_n < 16) emu_kernel_log[emu_kernel_log_n] = name;
    ++emu_kernel_log_n;
    emu_run_grid(g, b, &Call::run, &c, lds);
    return 0;
}
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) \
    emu_emit(#kernel, (kernel), (grid), (block), (size_t)(lds), __VA_ARGS__)
/* hipLaunchKernelGGL, for units that launch with it directly: the same call as R4D_EMIT. */
#define hipLaunchKernelGGL(kernel, grid, block, lds, stream, ...) \
    ((void)(stream), (void)emu_emit(#kernel, (kernel), (grid), (block), (size_t)(lds), __VA_ARGS__))
/* R4D_DYN_LDS (r4d_launch.h): the launch's dynamic LDS, poisoned at each block's start and ending
 * at an inaccessible page (its start 16-byte aligned), so a read before any write shows and one
 * past the end faults */
void* emu_dyn_lds();
#define R4D_DYN_LDS(type, name) type* const name = (type*)emu_dyn_lds()
#define R4D_DYN_LDS_A16(type, name) R4D_DYN_LDS(type, name)
