// r4d_i6_frag.h -- where a code of a 6-bit weight lives in libr4d's i6a8 tile order, and how a
// lane turns its bytes back into the int8 fragments the iu8 WMMA reads (MAINLOBE). Pure C++ (no
// HIP, no r4d.h): the host layout hook packs with it, the emulator tests check against it, and the
// device kernels call the same constexpr unpack, which clang's HIP mode compiles for both sides.
//
// ---- what is stored ----------------------------------------------------------------------------
//
// The container holds the canonical encoding, `i6*bf16[1x128]`: a 6-bit two's-complement code a
// value (a bit stream along the row, rad_encoding.h), a bf16 scale per (row, 128 of K), value =
// code * scale. The layout hook rearranges the codes only; the scale plane takes the int8 twin's
// tile-major form (r4d_fp8_layout.cpp).
//
// ---- the tile -----------------------------------------------------------------------------------
//
// The unit is one (16 row, 128 k) tile -- a fragment row tile times one scale group -- of 1536
// bytes, tiles in (row tile, K group) order. Inside a tile, three 512-byte planes; lane `l` owns the
// 16 bytes at `plane * 512 + l * 16` of each, so a wave's three loads are each one contiguous,
// fully used 512-byte request (a b128 load a lane), and a lane's 48 bytes are the 64 codes of its
// eight fragments (r4d_fp8_frag.h's mapping, twice: row `l & 15`, k `t*16 + (l>>4)*8 + j`).
//
// Dword `g` (0..3) of the three planes, (A, B, C), carries fragments 2g and 2g+1, sixteen codes:
//
//     fragment 2g,   slots 0-3   A's bytes, the code in bits 7..2
//     fragment 2g,   slots 4-7   B's bytes, the code in bits 7..2
//     fragment 2g+1, slots 0-3   C's bytes, the code in bits 7..2
//     fragment 2g+1, slots 4-7   the spare low two bits of A, B and C byte by byte: a code's bits
//                                5..4 in A's, 3..2 in B's, 1..0 in C's
//
// ---- why the code sits in the top six bits -------------------------------------------------------
//
// A byte holding a 6-bit two's-complement code `c` in bits 7..2 and zeros below is the int8 4*c,
// sign included, so the unpack is masks and shifts with no sign extension: three dwords are one
// AND each, the fourth is three ANDs, three shifts and two ORs. The WMMA then sums 4 * code * a,
// and the fold takes the weight scale times 1/4, which is exact (a power of two), so the result is
// bit-identical to the int8 tile over an int8 weight holding the codes themselves.
//
// K must be a multiple of 128 and N of 16, as for every int8 weight.
#pragma once
#include <cstdint>

namespace r4d_i6 {

enum {
    kGroupK = 128,         /* K a tile covers: one scale group */
    kTileRows = 16,        /* a fragment row tile */
    kPlanes = 3,           /* A, B, C */
    kPlaneBytes = 512,     /* 32 lanes x 16 bytes */
    kLaneWord = 16,        /* bytes a lane loads from one plane */
    kTileBytes = 1536,     /* 16 x 128 codes at 6 bits */
};

constexpr uint32_t kCode = 0xFCFCFCFCu;   /* each byte's bits 7..2 */
constexpr uint32_t kLow2 = 0x03030303u;   /* each byte's spare bits 1..0 */

// Bytes one [N][K] weight occupies in tile order: exactly N*K*6/8, no padding.
inline int64_t tile_bytes(int64_t N, int64_t K) {
    return (N / kTileRows) * (K / kGroupK) * (int64_t)kTileBytes;
}

// The int8 dwords of one (A, B, C) triple, each byte four times its code. Fragment 2g is
// (q_a, q_b), fragment 2g+1 is (q_c, q_d).
constexpr uint32_t q_a(uint32_t a) { return a & kCode; }
constexpr uint32_t q_b(uint32_t b) { return b & kCode; }
constexpr uint32_t q_c(uint32_t c) { return c & kCode; }
constexpr uint32_t q_d(uint32_t a, uint32_t b, uint32_t c) {
    return ((a & kLow2) << 6) | ((b & kLow2) << 4) | ((c & kLow2) << 2);
}

// Where slot `j` (0..7) of fragment `t` (0..7) of a lane's tile sits: the k offset inside the
// 128-column group for lane-half `h` (lane >> 4). The same labelling as the int8 fragment order
// (r4d_fp8_frag.h frag_src), so the activation side is staged exactly as for the int8 tile.
constexpr int32_t slot_k(int32_t t, int32_t h, int32_t j) { return t * 16 + h * 8 + j; }

// Pack one lane's four triples from its 64 codes, given as the 6-bit two's-complement patterns
// `u[t][j]` (0..63) of fragment t, slot j. a/b/c receive the dwords of planes A, B and C.
inline void pack_lane(const uint8_t u[8][8], uint32_t a[4], uint32_t b[4], uint32_t c[4]) {
    for (int g = 0; g < 4; ++g) {
        uint32_t A = 0, B = 0, C = 0;
        for (int i = 0; i < 4; ++i) {
            const uint32_t ua = u[2 * g][i] & 63u, ub = u[2 * g][4 + i] & 63u;
            const uint32_t uc = u[2 * g + 1][i] & 63u, ud = u[2 * g + 1][4 + i] & 63u;
            A |= ((ua << 2) | (ud >> 4)) << (8 * i);
            B |= ((ub << 2) | ((ud >> 2) & 3u)) << (8 * i);
            C |= ((uc << 2) | (ud & 3u)) << (8 * i);
        }
        a[g] = A;
        b[g] = B;
        c[g] = C;
    }
}

// The inverse: the 64 code patterns of one lane from its three plane words.
inline void unpack_lane(const uint32_t a[4], const uint32_t b[4], const uint32_t c[4],
                        uint8_t u[8][8]) {
    for (int g = 0; g < 4; ++g)
        for (int i = 0; i < 4; ++i) {
            const uint32_t A = (a[g] >> (8 * i)) & 0xFFu, B = (b[g] >> (8 * i)) & 0xFFu,
                           C = (c[g] >> (8 * i)) & 0xFFu;
            u[2 * g][i]         = (uint8_t)(A >> 2);
            u[2 * g][4 + i]     = (uint8_t)(B >> 2);
            u[2 * g + 1][i]     = (uint8_t)(C >> 2);
            u[2 * g + 1][4 + i] = (uint8_t)(((A & 3u) << 4) | ((B & 3u) << 2) | (C & 3u));
        }
}

}  // namespace r4d_i6
