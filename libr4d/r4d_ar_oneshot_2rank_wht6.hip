// r4d_ar_oneshot_2rank_wht6.hip: translation unit for r4d_ar_oneshot_2rank_wht6, the all-reduce whose wire
// payload is Walsh-Hadamard rotated and quantised to 6 bits. Device code and launcher live in
// r4d_ar_oneshot_2rank_wht6.h so they also compile standalone without r4d; this file exports them
// through the library's C ABI with the packing constants for sizing scratch. It also holds the
// rotated wire's fused ar_hc_write and ar_gather_hc_write, which need r4d_ar_hc.h.
#include "r4d.h"
#include "r4d_launch.h"  // R4D_DYN_LDS: the gather's slot table (an `extern __shared__` in a build)
#include "r4d_ar_hc.h"   // the gather word and the hc write word, shared with the exact wire
#include "r4d_ar_oneshot_2rank_wht6.h"
#include <cstring>

void r4d_ar_oneshot_2rank_wht6(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                               long seq_ctrs, long loc_pack, long slot_stride_bytes,
                               long scale_off_bytes, long inp, long out, long n_elem, long dtype,
                               long stream, long nblocks, long nthreads, long drain, long acq,
                               long stage) {
  r4d_ar_wht6_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs, loc_pack,
                     slot_stride_bytes, scale_off_bytes, inp, out, n_elem, dtype, stream, nblocks,
                     nthreads, drain, acq, stage);
}

// Block cap of both all-reduce kernels (the flag array is sized from it).
int r4d_ar_max_blocks(void) { return R4D_AR_MAX_BLOCKS; }

// Rotated 6-bit wire format dimensions, for sizing the caller's packed scratch.
void r4d_ar_wht6_dims(int* group, int* bits, int* chunk_elems) {
  if (group)       *group       = GROUP;
  if (bits)        *bits        = BITS;
  if (chunk_elems) *chunk_elems = CHUNK_ELEMS;
}

// ---------------------------------------------------------------------------------------------
// The rotated wire with the gated residual write as epilogue and, with GATHER, the MoE gather as
// prologue: 6-bit counterparts of r4d_ar_hc_write_kernel and r4d_ar_gather_hc_write_kernel
// (r4d_ar_oneshot_2rank_exact.hip). Each matches the unfused chain (moe_gather,
// r4d_ar_oneshot_2rank_wht6, hc_write) byte for byte because every stage is the same code: the
// gather and write words from r4d_ar_hc.h, and wht6_push_chunk / wht6_reduce_chunk at a smaller
// chunk, which changes byte ownership but not values. Gathered words are rounded to bf16 as
// moe_gather stores them; the reduced sum is rounded to bf16, stored into `y` and read back as
// such by the write.
//
// A lane's EPL elements are one word, so a word and its write never straddle a row even where a
// group or chunk does: the rotation spans the flattened message, the write the word's row.
//
// The gather reads its slots from an LDS table the block builds in one pass over the sorted list,
// covering every row it owns (whole wave-chunks, so tens of rows at a prefill chunk); unlike the
// exact form it is sized by the launch, not fixed at R4D_ARG_ROWS. Reads of the routed rows then
// depend only on their own addresses, where an inverse table adds a dependent slot load before
// each. The launcher widens the grid until a block's table fits.
static_assert(EPL == 8, "a lane's share of a group is one 16B word of the message");

// The LDS a block's slot table may take; the handshake's two words sit beside it.
static constexpr size_t kWht6TableBytes = 60 * 1024;

// The fused forms use 8-group chunks (512 elements, two group-iterations per wave) instead of the
// standalone 32. A wave walks its groups serially, each waiting on its own reads (routed rows,
// streams), so a quarter-size chunk puts four times as many waves on the message: at a 2048-row
// chunk the gather form takes 403 us against 500 at 32 groups and 416 at 16. Both ranks run the
// same kernel, so they push and reduce under the same chunking.
static constexpr int kWht6FusedCG = 8;

// The rows block b's chunks of `ce` elements touch: [row_lo, row_lo + nrow).
__device__ __forceinline__ void wht6_block_rows(int c0, int c1, int ce, int n_groups, int n,
                                                int& row_lo, int& nrow) {
  const long e0 = (long)c0 * ce;
  long e1 = (long)c1 * ce;
  if (e1 > (long)n_groups * GROUP) e1 = (long)n_groups * GROUP;
  row_lo = (int)(e0 / n);
  nrow = e1 > e0 ? (int)((e1 - 1) / n) - row_lo + 1 : 0;
}

template <bool GATHER, int CG>
__global__ void r4d_ar_hc_write_wht6_kernel(
    unsigned short* __restrict__ y, char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h, int n, int hc,
    long irow, long hrow, int n_groups, int n_chunks, long slot_stride_bytes,
    long scale_off_bytes, int drain, int acq, unsigned int nbw, R4dArGather G, int rows_max,
    long long* gate, unsigned int* gate_ctr, long stage) {
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane = tid & (WAVE - 1), wid = tid / WAVE, nwarp = nt / WAVE;
  const int lig = lane & (LPG - 1), gw = lane / LPG;
  __shared__ unsigned int s_seq, s_slot;
  R4D_DYN_LDS(int, s_tab);   // slots, weights: [rows_max * top_k]; gates: [rows_max]
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   // device-resident, replay-safe
  const unsigned int s = s_seq;
  Wht6Slot w = wht6_slot(peer_scratch, my_scratch, loc_pack, (int)s_slot,
                         slot_stride_bytes, scale_off_bytes);
  const long md = r4d_archk_md(stage, my_scratch);   // the host mailbox's VRAM mirror

  const int cpb = (n_chunks + nb - 1) / nb;                 // block b owns chunks [c0,c1)
  const int c0 = b * cpb; int c1 = c0 + cpb; if (c1 > n_chunks) c1 = n_chunks;

  /* Slot table, as in the exact form: a slot no sorted row claims reads -1, so clear and scan are
   * separated by a barrier. */
  int* s_i = s_tab;
  float* s_w = reinterpret_cast<float*>(s_tab + rows_max * G.top_k);
  float* s_g = s_w + rows_max * G.top_k;
  int row_lo = 0, nrow = 0;
  if (GATHER) {
    wht6_block_rows(c0, c1, Wht6Chunk<CG>::ELEMS, n_groups, n, row_lo, nrow);
    const int K = G.top_k;
    for (int x = tid; x < nrow * K; x += nt) s_i[x] = -1;
    __syncthreads();
    {
      const int lo = row_lo * K, hi = (row_lo + nrow) * K;
      for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
      }
    }
    for (int x = tid; x < nrow * K; x += nt)
      s_w[x] = bf2f(G.ew[(long)(row_lo + x / K) * G.ew_ld + x % K]);
    if (G.sh)
      for (int r = tid; r < nrow; r += nt) {
        const float v0 = bf2f(G.sg[(long)(row_lo + r) * G.sg_ld]);
        s_g[r] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
      }
    __syncthreads();
  }

  const auto ld = [&](long off, float* v) {
    int4 q;
    if (GATHER) {
      const int row = (int)(off / n), i0 = (int)(off - (long)row * n);
      q = r4d_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, row, row - row_lo, i0);
    } else {
      q = *reinterpret_cast<const int4*>(y + off);
    }
    const unsigned short* e = reinterpret_cast<const unsigned short*>(&q);
#pragma unroll
    for (int i = 0; i < EPL; ++i) v[i] = bf2f(e[i]);
  };
  const auto st = [&](long off, const float* v) {
    int4 q;
    __hip_bfloat16* e = reinterpret_cast<__hip_bfloat16*>(&q);
#pragma unroll
    for (int i = 0; i < EPL; ++i) rd_from_f(v[i], e[i]);
    *reinterpret_cast<int4*>(y + off) = q;
    const int row = (int)(off / n), i0 = (int)(off - (long)row * n);
    r4d_ar_hc_write_word(inj, h, row, i0, n, hc, irow, hrow,
                         reinterpret_cast<const unsigned short*>(&q));
  };
  unsigned int hck = 0u;   // the push check (r4d_ar_seq.h)
  for (int c = c0 + wid; c < c1; c += nwarp)
    wht6_push_chunk<CG>(ld, c, n_groups, lane, lig, gw, w.p_pay, w.p_sc, w.l_pay, w.l_sc, hck);
  r4d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)b, s);

  wht6_handshake(peer_flags, my_flags, b, s, tid, drain, acq);
  r4d_archk_wait(my_flags, nbw, s_slot, (unsigned)b, s, [&](unsigned int& h) {
    for (int c = c0 + wid; c < c1; c += nwarp)
      wht6_rehash_chunk<CG>(h, c, n_groups, lane, lig, gw, w.m_pay, w.m_sc, md);
  });
  w.moved(md);
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  for (int c = c0 + wid; c < c1; c += nwarp)
    wht6_reduce_chunk<CG>(st, c, n_groups, lane, lig, gw, w.m_pay, w.m_sc, w.l_pay, w.l_sc);
}

// ---------------------------------------------------------------------------------------------
// MAINLOBE ar2, RADIANCE_AR_ONEREAD=1: r4d_ar_hc_write_wht6_kernel<false, CG> (the plain write on
// the rotated wire) with one read of the peer's packed message, as r4d_ar_1r.hip does on the exact
// wire. The two-read kernel, after its handshake, re-hashes each of a wave's chunks with a round
// trip of its own (the peer's payload words and scales, from pinned host memory under --p2p off),
// then for each chunk reads the peer's words and scales again with this rank's own copy, and for
// each group-iteration writes the word and waits for each stream's word of h in turn. Here:
//   - the push is wht6_push_chunk's arithmetic on the same chunks in the same order (the same bytes
//     on the wire, the same local copy), over every word of y the wave rotates asked for at once
//     (wht6_push_chunk waits for each group-iteration's word before the next: four L2 round trips
//     at two chunks a wave, ahead of the flag the peer is waiting for);
//   - right after the flag goes out, every word of h and every gain the lane will write, all at once
//     (loads issued before the flag would hold its release);
//   - inside the push check, every payload word and scale of the peer's for every chunk the lane
//     reduces, with this rank's own copy (local), all at once, kept in registers; the check sums
//     exactly what wht6_rehash_chunk sums (the payload words, the live groups' scales from their
//     first lane);
//   - then wht6_reduce_chunk's arithmetic from registers, and the write with r4d_ar_hc_write_word's.
// Same protocol, chunks a block and wave, and bytes in y and h as the two-read kernel; either can
// serve either rank. WC (chunks a wave: 1 or 2, which covers every decode and verify step: the
// launcher's block rule keeps a block near 23 chunks of 16 waves up to 256 rows) and HC (2 or 4) are
// template arguments; a shape outside them, or the gather form, is not served (the two-read kernel
// runs it).
// wht6_push_chunk over words already in registers (`yw[t]`, the group-iteration's word of y, read
// for a live group only), so a wave asks for all its chunks' words at once instead of waiting for
// each before the next. Its arithmetic and stores are wht6_push_chunk's, line for line: the same
// bytes on the wire and in this rank's copy.
template <int CG>
__device__ __forceinline__ void ar1r_wht6_push(const int4* yw, int c, int n_groups, int lane,
                                               int lig, int gw, uint4* p_pay, unsigned short* p_sc,
                                               uint4* l_pay, float* l_sc, unsigned int& hck) {
  using Ch = Wht6Chunk<CG>;
  const int qmin = -(1 << (BITS - 1)), qmax = (1 << (BITS - 1)) - 1;
  unsigned int acc[Ch::NW];
#pragma unroll
  for (int k = 0; k < Ch::NW; ++k) acc[k] = 0u;
#pragma unroll
  for (int t = 0; t < Ch::ITERS; ++t) {
    const int g = c * CG + t * GPW + gw;
    const bool live = (g < n_groups);                     // uniform across a group's lanes
    float v[EPL];
    if (live) {
      const unsigned short* e = reinterpret_cast<const unsigned short*>(&yw[t]);
#pragma unroll
      for (int i = 0; i < EPL; ++i) v[i] = bf2f(e[i]);
    } else {
#pragma unroll
      for (int i = 0; i < EPL; ++i) v[i] = 0.f;
    }
    wht(v, lig);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, r4d_xor_lane<1>(a));
    a = fmaxf(a, r4d_xor_lane<2>(a));
    a = fmaxf(a, r4d_xor_lane<4>(a));
    float sc = (a > 0.f) ? bf16_round(a * (1.0f / (float)qmax)) : 1.0f;
    if (!(sc > 0.f)) sc = 1.0f;
    if (lig == 0 && live) {
      const unsigned short sc16 = (unsigned short)(__float_as_uint(sc) >> 16);
      p_sc[g] = sc16;
      l_sc[g] = sc;
      hck += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned)g);
    }
    const float inv = 1.0f / sc;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      const int q = min(max((int)rintf(v[i] * inv), qmin), qmax) - qmin;
      const unsigned int sym = (unsigned int)q;
      const int bit = (t * EPL + i) * BITS, wi = bit >> 5, bo = bit & 31;
      acc[wi] |= sym << bo;
      if (bo + BITS > 32) acc[wi + 1] |= sym >> (32 - bo);
    }
  }
  if constexpr (Ch::U4) {
#pragma unroll
    for (int u = 0; u < Ch::NW / 4; ++u) {
      const uint4 q = make_uint4(acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3]);
      const long o = (long)c * (Ch::NW / 4 * WAVE) + (long)u * WAVE + lane;
      p_pay[o] = q;
      l_pay[o] = q;
      hck += r4d_archk_u4(q, 4u * (unsigned)o);
    }
  } else {
    unsigned int* pp = reinterpret_cast<unsigned int*>(p_pay);
    unsigned int* lp = reinterpret_cast<unsigned int*>(l_pay);
#pragma unroll
    for (int u = 0; u < Ch::NW; ++u) {
      const long o = (long)c * (Ch::NW * WAVE) + (long)u * WAVE + lane;
      pp[o] = acc[u];
      lp[o] = acc[u];
      hck += r4d_archk_mix(acc[u], (unsigned)o);
    }
  }
}

template <int WC, int HC, int CG>
__global__ __launch_bounds__(512) void r4d_ar_hc_write_wht6_1r_kernel(
    unsigned short* __restrict__ y, char* peer_scratch, const char* my_scratch, char* loc_pack,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    const unsigned short* __restrict__ inj, unsigned short* __restrict__ h, int n, long irow,
    long hrow, int n_groups, int n_chunks, long slot_stride_bytes, long scale_off_bytes,
    int drain, int acq, unsigned int nbw, long long* gate, unsigned int* gate_ctr) {
  using Ch = Wht6Chunk<CG>;
  constexpr int IT = Ch::ITERS, NW = Ch::NW;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lane = tid & (WAVE - 1), wid = tid / WAVE, nwarp = nt / WAVE;
  const int lig = lane & (LPG - 1), gw = lane / LPG;
  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   // device-resident, replay-safe
  const unsigned int s = s_seq;
  const Wht6Slot w = wht6_slot(peer_scratch, my_scratch, loc_pack, (int)s_slot,
                               slot_stride_bytes, scale_off_bytes);
  const int cpb = (n_chunks + nb - 1) / nb;                 // block b owns chunks [c0,c1)
  const int c0 = b * cpb; int c1 = c0 + cpb; if (c1 > n_chunks) c1 = n_chunks;

  /* The wave's chunks, the two-read kernel's c = c0 + wid + j * nwarp. A dead one's loads take the
   * message's last chunk; it is neither pushed, hashed nor reduced. */
  int cc[WC];
  bool live[WC];
#pragma unroll
  for (int j = 0; j < WC; ++j) {
    const int c = c0 + wid + j * nwarp;
    live[j] = c < c1;
    cc[j] = live[j] ? c : n_chunks - 1;
  }

  /* ---- the push: every word of y the wave rotates, all at once (a group past the message loads
   * group 0's and quantizes zeros), then wht6_push_chunk's arithmetic on the same chunks in the
   * same order */
  int4 yw[WC][IT];
#pragma unroll
  for (int j = 0; j < WC; ++j)
#pragma unroll
    for (int t = 0; t < IT; ++t) {
      const int g = cc[j] * CG + t * GPW + gw;
      yw[j][t] = *reinterpret_cast<const int4*>(y + (long)(g < n_groups ? g : 0) * GROUP +
                                                (long)lig * EPL);
    }
  unsigned int hck = 0u;   // the push check (r4d_ar_seq.h)
#pragma unroll
  for (int j = 0; j < WC; ++j)
    if (live[j])
      ar1r_wht6_push<CG>(yw[j], cc[j], n_groups, lane, lig, gw, w.p_pay, w.p_sc, w.l_pay, w.l_sc, hck);
  r4d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)b, s);
  do_drain(drain);
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    store_sys_rel(&peer_flags[b], s);
  }

  /* ---- the flag is out: every word of h and gain the lane writes, all at once. A group past the
   * message (only in a chunk's tail) loads group 0's and is skipped below. */
  long hoff[WC][IT];
  unsigned short gv[WC][IT][HC];
  int4 hv[WC][IT][HC];
#pragma unroll
  for (int j = 0; j < WC; ++j)
#pragma unroll
    for (int t = 0; t < IT; ++t) {
      const int g = cc[j] * CG + t * GPW + gw;
      const long off = (long)(g < n_groups ? g : 0) * GROUP + (long)lig * EPL;
      const int row = (int)(off / n), i0 = (int)(off - (long)row * n);
      hoff[j][t] = (long)row * hrow + i0;
#pragma unroll
      for (int c = 0; c < HC; ++c) {
        gv[j][t][c] = inj[(long)row * irow + c];
        hv[j][t][c] = *reinterpret_cast<const int4*>(h + hoff[j][t] + (long)c * n);
      }
    }
  if (tid == 0) {
    unsigned long long z = 0;
    while (r4d_ar_seq_behind(load_sys_acq(&my_flags[b]), s)) {
      if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  if (acq) __threadfence_system();

  /* ---- the one read: the peer's payload words and scales, this rank's own copy beside them, all
   * at once; the check sums what wht6_rehash_chunk sums */
  unsigned int pac[WC][NW], lac[WC][NW];
  unsigned short psc[WC][IT];
  float lsc[WC][IT];
  r4d_archk_wait(my_flags, nbw, s_slot, (unsigned)b, s, [&](unsigned int& hh) {
#pragma unroll
    for (int j = 0; j < WC; ++j) {
      if constexpr (Ch::U4) {
#pragma unroll
        for (int u = 0; u < NW / 4; ++u) {
          const long o = (long)cc[j] * (NW / 4 * WAVE) + (long)u * WAVE + lane;
          const uint4 pq = w.m_pay[o], lq = w.l_pay[o];
          pac[j][4 * u] = pq.x; pac[j][4 * u + 1] = pq.y; pac[j][4 * u + 2] = pq.z; pac[j][4 * u + 3] = pq.w;
          lac[j][4 * u] = lq.x; lac[j][4 * u + 1] = lq.y; lac[j][4 * u + 2] = lq.z; lac[j][4 * u + 3] = lq.w;
        }
      } else {
        const unsigned int* mp = reinterpret_cast<const unsigned int*>(w.m_pay);
        const unsigned int* lp = reinterpret_cast<const unsigned int*>(w.l_pay);
#pragma unroll
        for (int u = 0; u < NW; ++u) {
          const long o = (long)cc[j] * (NW * WAVE) + (long)u * WAVE + lane;
          pac[j][u] = mp[o];
          lac[j][u] = lp[o];
        }
      }
#pragma unroll
      for (int t = 0; t < IT; ++t) {
        const int g = cc[j] * CG + t * GPW + gw, gl = g < n_groups ? g : 0;
        psc[j][t] = w.m_sc[gl];
        lsc[j][t] = w.l_sc[gl];
      }
    }
#pragma unroll
    for (int j = 0; j < WC; ++j) {
      if (!live[j]) continue;
      if constexpr (Ch::U4) {
#pragma unroll
        for (int u = 0; u < NW / 4; ++u) {
          const long o = (long)cc[j] * (NW / 4 * WAVE) + (long)u * WAVE + lane;
          hh += r4d_archk_u4(make_uint4(pac[j][4 * u], pac[j][4 * u + 1], pac[j][4 * u + 2],
                                        pac[j][4 * u + 3]), 4u * (unsigned)o);
        }
      } else {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
          const long o = (long)cc[j] * (NW * WAVE) + (long)u * WAVE + lane;
          hh += r4d_archk_mix(pac[j][u], (unsigned)o);
        }
      }
#pragma unroll
      for (int t = 0; t < IT; ++t) {
        const int g = cc[j] * CG + t * GPW + gw;
        if (lig == 0 && g < n_groups) hh += r4d_archk_mix(psc[j][t], R4D_ARCHK_U16 + (unsigned)g);
      }
    }
  });
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);

  /* ---- wht6_reduce_chunk's arithmetic from registers, then the word and the write */
  const int qmin = -(1 << (BITS - 1));
  const unsigned int MASK = (1u << BITS) - 1u;
#pragma unroll
  for (int j = 0; j < WC; ++j) {
    if (!live[j]) continue;
#pragma unroll
    for (int t = 0; t < IT; ++t) {
      const int g = cc[j] * CG + t * GPW + gw;
      if (g >= n_groups) continue;                          // whole group: no shuffle is split
      const long off = (long)g * GROUP + (long)lig * EPL;
      const float ps_ = __uint_as_float((unsigned int)psc[j][t] << 16);
      const float ls_ = lsc[j][t];
      float v[EPL];
#pragma unroll
      for (int i = 0; i < EPL; ++i) {
        const int bit = (t * EPL + i) * BITS, wi = bit >> 5, bo = bit & 31;
        unsigned int pv = pac[j][wi] >> bo, lv = lac[j][wi] >> bo;
        if (bo + BITS > 32) { pv |= pac[j][wi + 1] << (32 - bo); lv |= lac[j][wi + 1] << (32 - bo); }
        v[i] = (float)((int)(pv & MASK) + qmin) * ps_ + (float)((int)(lv & MASK) + qmin) * ls_;
      }
      wht(v, lig);
      int4 q;
      __hip_bfloat16* e = reinterpret_cast<__hip_bfloat16*>(&q);
#pragma unroll
      for (int i = 0; i < EPL; ++i) rd_from_f(v[i], e[i]);
      *reinterpret_cast<int4*>(y + off) = q;
      const unsigned short* qe = reinterpret_cast<const unsigned short*>(&q);
      float yv[EPL];
#pragma unroll
      for (int i = 0; i < EPL; ++i) yv[i] = bf2f(qe[i]);
#pragma unroll
      for (int c = 0; c < HC; ++c) {
        int4 hw = hv[j][t][c];
        unsigned short* he = reinterpret_cast<unsigned short*>(&hw);
        const float gg = bf2f(gv[j][t][c]);
#pragma unroll
        for (int i = 0; i < EPL; ++i) he[i] = f2bf(bf2f(he[i]) + gg * yv[i]);
        *reinterpret_cast<int4*>(h + hoff[j][t] + (long)c * n) = hw;
      }
    }
  }
}

/* The one-read kernel at this launch's geometry: 0 launched, 1 not served. */
static int r4d_ar_hc_write_wht6_1r(long peer_scratch, long my_scratch, long peer_flags,
                                   long my_flags, long seq_ctrs, long loc_pack,
                                   long slot_stride_bytes, long scale_off_bytes, long y, long inj,
                                   long h, long n, long hc, long irow, long hrow, int n_groups,
                                   int n_chunks, int nb, int nt, long drain, long acq, long gate,
                                   long gate_ctr, hipStream_t st) {
  const int cpb = (n_chunks + nb - 1) / nb;
  const int per_wave = (cpb + nt / WAVE - 1) / (nt / WAVE);
  const int WC = per_wave <= 1 ? 1 : per_wave <= 2 ? 2 : 0;
  if (!WC || nt > 512 || (hc != 2 && hc != 4)) return 1;
#define LF1(WW, HH) hipLaunchKernelGGL((r4d_ar_hc_write_wht6_1r_kernel<WW, HH, kWht6FusedCG>), \
    dim3(nb), dim3(nt), 0, st, (unsigned short*)y, (char*)peer_scratch, (const char*)my_scratch, \
    (char*)loc_pack, (unsigned*)peer_flags, (unsigned*)my_flags, (unsigned*)seq_ctrs, \
    (const unsigned short*)inj, (unsigned short*)h, (int)n, irow, hrow, n_groups, n_chunks, \
    slot_stride_bytes, scale_off_bytes, (int)drain, (int)acq, (unsigned)R4D_AR_MAX_BLOCKS, \
    (long long*)gate, (unsigned int*)gate_ctr)
  if (hc == 4) { if (WC == 1) LF1(1, 4); else LF1(2, 4); }
  else         { if (WC == 1) LF1(1, 2); else LF1(2, 2); }
#undef LF1
  r4d_ar_1r_launched();
  return 0;
}

int r4d_ar_hc_write_wht6(long peer_scratch, long my_scratch, long peer_flags, long my_flags,
                         long seq_ctrs, long loc_pack, long slot_stride_bytes,
                         long scale_off_bytes, long y, long inj, long h, long M, long n, long hc,
                         long irow, long hrow, long ye, long ew, long sorted, long sh, long sg,
                         long ye_ld, long ew_ld, long sh_ld, long sg_ld, long top_k, long sig,
                         long stream_i, long nblocks, long nthreads, long drain, long acq,
                         long gate, long gate_ctr, long stage) {
  hipStream_t st = (hipStream_t)stream_i;
  if (n <= 0 || M <= 0 || n % 8 || hc < 1 || hrow % 8) return -1;
  if ((M * n) % GROUP) return -1;
  const bool gather = ye != 0;
  if (gather && (!ew || !sorted || top_k < 1 || top_k > R4D_ARG_SLOTS || ye_ld % 8 ||
                 (sh && sh_ld < n)))
    return -2;
  const int n_groups = (int)(M * n / GROUP);
  const int ce = Wht6Chunk<kWht6FusedCG>::ELEMS;
  const int n_chunks = (n_groups + kWht6FusedCG - 1) / kWht6FusedCG;
  int nb = clamp_blocks((int)nblocks, n_chunks);
  const int nt = clamp_threads((int)nthreads);
  /* Widen the grid until the table fits: a block of cpb chunks touches at most
   * (cpb * ce - 1) / n + 2 rows. Both ranks compute the same grid from the same M and n, as the
   * per-block handshake requires. */
  int rows_max = 0;
  size_t lds = 0;
  if (gather) {
    for (;;) {
      const long cpb = (n_chunks + nb - 1) / nb;
      rows_max = (int)((cpb * ce - 1) / n + 2);
      lds = (size_t)rows_max * (size_t)top_k * 8 + (size_t)rows_max * 4;
      if (lds <= kWht6TableBytes || nb >= n_chunks) break;
      ++nb;
    }
    if (lds > kWht6TableBytes || nb > R4D_AR_MAX_BLOCKS) return -3;
  }
  /* MAINLOBE ar2, RADIANCE_AR_ONEREAD=1: the plain write with one read of the peer's message, on
   * this geometry; a shape it does not serve comes back here. Same protocol and wire. */
  if (!gather && r4d_ar_oneread_on() &&
      r4d_ar_hc_write_wht6_1r(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs, loc_pack,
                              slot_stride_bytes, scale_off_bytes, y, inj, h, n, hc, irow, hrow,
                              n_groups, n_chunks, nb, nt, drain, acq, gate, gate_ctr, st) == 0)
    return (int)hipGetLastError();
  /* Zeroed including padding, as in r4d_ar_gather_hc_write: the tail padding is part of the
   * kernel-argument bytes a recorded pass's audit compares. */
  R4dArGather G;
  std::memset(&G, 0, sizeof G);
  if (gather) {
    G.ye = (const unsigned short*)ye;
    G.ew = (const unsigned short*)ew;
    G.sorted = (const int*)sorted;
    G.sh = (const unsigned short*)sh;
    G.sg = (const unsigned short*)sg;
    G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
    G.top_k = (int)top_k; G.T = (int)(M * top_k); G.sig = (int)sig;
  }
/* hipLaunchKernelGGL, so tests/r4d_emu runs this unit too (MAINLOBE ar2); the same launch. */
#define LF(GA, CG) hipLaunchKernelGGL((r4d_ar_hc_write_wht6_kernel<GA, CG>), dim3(nb), dim3(nt), \
    lds, st, \
    (unsigned short*)y, (char*)peer_scratch, (const char*)my_scratch, (char*)loc_pack, \
    (unsigned*)peer_flags, (unsigned*)my_flags, (unsigned*)seq_ctrs, (const unsigned short*)inj, \
    (unsigned short*)h, (int)n, (int)hc, irow, hrow, n_groups, n_chunks, slot_stride_bytes, \
    scale_off_bytes, (int)drain, (int)acq, (unsigned)R4D_AR_MAX_BLOCKS, G, rows_max, \
    (long long*)gate, (unsigned int*)gate_ctr, stage)
  if (gather) LF(true, kWht6FusedCG);
  else LF(false, kWht6FusedCG);
#undef LF
  return (int)hipGetLastError();
}
