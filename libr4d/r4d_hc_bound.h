// r4d_hc_bound.h -- an f64 model of hc_read over E4M3 mixing matrices, and the bound a read's
// kernels are held to against it (MAINLOBE hcnorm, mainlobe/HCREAD.md §10). Pure C++, no HIP:
// tests/r4d_emu/test_hcread.cpp and r4d_selftest's hc_read_one share it.
//
// The exact read narrows nothing:
//
//     s_c  = 1 / sqrt(mean(h_c^2) + eps)        N* = h * s_c * (w + wadd)    (stream c of n)
//     z*_k = (1/hc) sum_j W_kj N*_j             d* = silu(z*)
//     g*_c = 2 sigmoid((1/hc) sum_j I_cj N*_j)  (the gains)
//     u*   = U d*                               x*_i = (1/hc) sum_c sigmoid(u*_ci) N*_ci
//
// with W and U the stored E4M3 codes times their group scales (exact in f64) and I the bf16
// inject weights. A kernel narrows to bf16 in a few places and sums in f32:
//
//   the down product's input   N = bf16(h s (w + wadd)) today, HW = bf16(h (w + wadd)) under the
//                              late norm; once in the per-row forms, and the decode tiles (8 rows
//                              and more) also stage mix_down as bf16(code * scale): twice
//   the up product's weight    exact in the per-row forms; bf16(code * scale) in the tiles
//   on the way out             d, sigmoid(u), N in the mix, x and the gains
//
// A narrowing of v errs by at most half a bf16 ulp, <= 2^-8 |v|, and evenly within that, so its
// standard deviation is at most 2^-8 |v| / sqrt(3). Each output element v gets
//
//   sigma_v   the root sum of squares of those deviations, carried through the read's linear maps
//             and the slopes |silu'| <= 1.1, sigmoid' <= 1/4 (2 sigmoid' <= 1/2), and
//   omega_v   what is not random: f32 sums (2^-14 of the summed magnitudes, a few hundred
//             roundings at most) and the curvature of silu and sigmoid (second order),
//
// and the bound is
//
//     |v_kernel - v*| <= 6 sigma_v + omega_v.
//
// It is the same for the default forms and the late ones (one narrowing of the down product's
// input either way: of N, or of h (w + wadd) with the scale applied in f32 later), so the two may
// differ by up to twice it; what they do differ by is reported, not bounded separately. A worst
// case with no cancellation (every rounding at its limit, the same sign: sums of magnitudes in place
// of roots of sums of squares) is also given; it holds by construction and catches gross faults,
// while 6 sigma is tight enough to catch a wrong scale or stream.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "r4d_hc_fp8.h"

namespace r4d_hcb {

constexpr double kU   = 1.0 / 256.0;          // bf16: half an ulp, relative
constexpr double kR3  = 0.57735026918962576;  // 1/sqrt(3): an even error's deviation per bound
constexpr double kSum = 1.0 / 16384.0;        // f32 sums, relative to the summed magnitudes
constexpr double kK   = 6.0;                  // standard deviations the bound allows
constexpr double kSilu1 = 1.1, kSilu2 = 0.25; // |silu'| <= 1.0998, |silu''| / 2 <= 0.25
constexpr double kSig1  = 0.25, kSig2 = 0.05; // sigmoid' <= 1/4, |sigmoid''| / 2 <= 0.0481

inline double bf(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return (double)f;
}

// An OCP E4M3 code, exactly as v_cvt_pk_f32_fp8 decodes it.
inline double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double)m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

inline double sigm(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// One element: the exact value, the 6-sigma bound, the worst case.
struct El { double v, b, w; };

// The read's elements. d [rows][lr], g [rows][hc] (empty without inject weights), x [rows][n].
struct Read {
    std::vector<El> d, g, x;
};

// The model at a read's inputs, as the kernels see them: `h` [rows] rows `hrow` apart, `w` [hc*n],
// mix_down `down` [lr] rows of `dld` bytes, mix_up `up` [hc*n] rows of `uld` bytes, the inject
// weights `injw` [hc][hc*n] or null. `tiled`: the decode tiles' kernels (8 rows and more).
inline Read model(const uint16_t* h, long long hrow, const float* w, const uint8_t* down,
                  long long dld, const uint8_t* up, long long uld, const uint16_t* injw,
                  long long rows, long long n, long long hc, long long lr, double eps, double wadd,
                  bool tiled) {
    const long long HN = hc * n, gd = r4d_hc8::down_group(HN), gu = r4d_hc8::up_group(lr);
    const double nA = tiled ? 2.0 : 1.0, nU = tiled ? 1.0 : 0.0;
    std::vector<double> W((size_t)(lr * HN)), U((size_t)(HN * lr));
    for (long long k = 0; k < lr; ++k) {
        const uint8_t* row = down + k * dld;
        const float* sc = (const float*)(row + HN);
        for (long long j = 0; j < HN; ++j) W[(size_t)(k * HN + j)] = e4m3(row[j]) * (double)sc[j / gd];
    }
    for (long long j = 0; j < HN; ++j) {
        const uint8_t* row = up + j * uld;
        const float* sc = (const float*)(row + lr);
        for (long long k = 0; k < lr; ++k) U[(size_t)(j * lr + k)] = e4m3(row[k]) * (double)sc[k / gu];
    }
    Read R;
    R.d.resize((size_t)(rows * lr));
    R.x.resize((size_t)(rows * n));
    if (injw) R.g.resize((size_t)(rows * hc));
    std::vector<double> N((size_t)HN), dv((size_t)lr), dsd((size_t)lr), dom((size_t)lr),
        dwc((size_t)lr), sg((size_t)HN), ssd((size_t)HN), som((size_t)HN), swc((size_t)HN);
    const double ihc = 1.0 / (double)hc;
    for (long long r = 0; r < rows; ++r) {
        const uint16_t* hr = h + r * hrow;
        for (long long c = 0; c < hc; ++c) {
            double ss = 0.0;
            for (long long i = 0; i < n; ++i) { const double v = bf(hr[c * n + i]); ss += v * v; }
            const double s = 1.0 / std::sqrt(ss / (double)n + eps);
            for (long long i = 0; i < n; ++i)
                N[(size_t)(c * n + i)] = bf(hr[c * n + i]) * s * ((double)w[c * n + i] + wadd);
        }
        // d: the dot's deviation (nA narrowings of its terms), silu, d's own narrowing.
        for (long long k = 0; k < lr; ++k) {
            const double* wr = W.data() + k * HN;
            double z = 0.0, a = 0.0, q = 0.0;
            for (long long j = 0; j < HN; ++j) {
                const double p = wr[j] * N[(size_t)j];
                z += p; a += std::fabs(p); q += p * p;
            }
            z *= ihc; a *= ihc; q *= ihc * ihc;
            const double sz = kU * kR3 * std::sqrt(nA * q), oz = kSum * a;
            const double ez = kK * sz + oz, wz = (nA * kU + kSum) * a;
            const double d = z * sigm(z);
            dv[(size_t)k] = d;
            dsd[(size_t)k] = std::sqrt(kSilu1 * kSilu1 * sz * sz + (kU * kR3 * d) * (kU * kR3 * d));
            /* d's narrowing of the dot's deviation (second order), silu's curvature. */
            dom[(size_t)k] = kSilu1 * oz * (1.0 + kU) + kU * kSilu1 * kK * sz + kSilu2 * ez * ez;
            dwc[(size_t)k] = kSilu1 * wz * (1.0 + kU) + kU * std::fabs(d) + kSilu2 * wz * wz;
            R.d[(size_t)(r * lr + k)] = { d, kK * dsd[(size_t)k] + dom[(size_t)k] + 1e-30,
                                          dwc[(size_t)k] + 1e-30 };
        }
        // The gains: one narrowing of the dot's terms in every form (the weights are stored bf16).
        if (injw)
            for (long long c = 0; c < hc; ++c) {
                const uint16_t* ir = injw + c * HN;
                double z = 0.0, a = 0.0, q = 0.0;
                for (long long j = 0; j < HN; ++j) {
                    const double p = bf(ir[j]) * N[(size_t)j];
                    z += p; a += std::fabs(p); q += p * p;
                }
                z *= ihc; a *= ihc; q *= ihc * ihc;
                const double sz = kU * kR3 * std::sqrt(q), oz = kSum * a;
                const double ez = kK * sz + oz, wz = (kU + kSum) * a;
                const double g = 2.0 * sigm(z);
                const double sd = std::sqrt(0.25 * sz * sz + (kU * kR3 * g) * (kU * kR3 * g));
                const double om = 0.5 * oz * (1.0 + kU) + kU * 0.5 * kK * sz + 2.0 * kSig2 * ez * ez;
                const double wg = 0.5 * wz * (1.0 + kU) + kU * g + 2.0 * kSig2 * wz * wz;
                R.g[(size_t)(r * hc + c)] = { g, kK * sd + om + 1e-30, wg + 1e-30 };
            }
        // u = U d, then sigmoid(u) narrowed.
        for (long long j = 0; j < HN; ++j) {
            const double* ur = U.data() + j * lr;
            double u = 0.0, v2 = 0.0, t2 = 0.0, ua = 0.0, om = 0.0, wc = 0.0;
            for (long long k = 0; k < lr; ++k) {
                const double uu = ur[k], p = uu * dv[(size_t)k];
                u += p; v2 += uu * uu * dsd[(size_t)k] * dsd[(size_t)k]; t2 += p * p;
                ua += std::fabs(p);
                om += std::fabs(uu) * dom[(size_t)k];
                wc += std::fabs(uu) * dwc[(size_t)k];
            }
            const double su = std::sqrt(v2 + nU * kU * kU * kR3 * kR3 * t2);
            const double ou = om + kSum * ua, eu = kK * su + ou, wu = wc + (nU * kU + kSum) * ua;
            const double s = sigm(u);
            sg[(size_t)j] = s;
            ssd[(size_t)j] = std::sqrt(kSig1 * kSig1 * su * su + (kU * kR3 * s) * (kU * kR3 * s));
            som[(size_t)j] = kSig1 * ou * (1.0 + kU) + kU * kSig1 * kK * su + kSig2 * eu * eu;
            swc[(size_t)j] = kSig1 * wu * (1.0 + kU) + kU * s + kSig2 * wu * wu;
        }
        // x: the mean over streams of sigmoid(u) times N (narrowed in the mix), then x's narrowing.
        for (long long i = 0; i < n; ++i) {
            double x = 0.0, v2 = 0.0, om = 0.0, wc = 0.0, mag = 0.0;
            for (long long c = 0; c < hc; ++c) {
                const size_t j = (size_t)(c * n + i);
                const double Nn = N[j], an = std::fabs(Nn);
                x += sg[j] * Nn;
                v2 += an * an * ssd[j] * ssd[j] + (sg[j] * kU * kR3 * an) * (sg[j] * kU * kR3 * an);
                /* N's narrowing times sigmoid's deviation: second order. */
                om += an * (som[j] * (1.0 + kU) + kU * kK * ssd[j]);
                wc += an * swc[j] * (1.0 + kU) + sg[j] * kU * an;
                mag += sg[j] * an;
            }
            x *= ihc;
            v2 *= ihc * ihc;
            om = om * ihc + kSum * mag * ihc;
            wc = wc * ihc + kSum * mag * ihc;
            const double sx = std::sqrt(v2 + (kU * kR3 * x) * (kU * kR3 * x));
            om = om * (1.0 + kU) + kU * kK * std::sqrt(v2);
            R.x[(size_t)(r * n + i)] = { x, kK * sx + om + 1e-30,
                                         wc * (1.0 + kU) + kU * std::fabs(x) + 1e-30 };
        }
    }
    return R;
}

// A kernel's elements against the model's: the largest error as a share of the bound and of the
// worst case, how many exceed the bound, the relative L2 error, and whether every value was finite.
struct Fit {
    double max_b = 0.0, max_w = 0.0, rel_l2 = 0.0;
    long long over = 0, n = 0;
    bool finite = true;
};

inline Fit fit(const std::vector<El>& m, const uint16_t* got, long long rows, long long cols,
               long long pitch) {
    Fit f;
    double e2 = 0.0, v2 = 0.0;
    for (long long r = 0; r < rows; ++r)
        for (long long c = 0; c < cols; ++c) {
            const El& e = m[(size_t)(r * cols + c)];
            const double v = bf(got[r * pitch + c]);
            if (!std::isfinite(v)) { f.finite = false; continue; }
            const double err = std::fabs(v - e.v);
            f.max_b = std::fmax(f.max_b, err / e.b);
            f.max_w = std::fmax(f.max_w, err / e.w);
            f.over += err > e.b;
            e2 += err * err;
            v2 += e.v * e.v;
            ++f.n;
        }
    f.rel_l2 = v2 > 0.0 ? std::sqrt(e2 / v2) : 0.0;
    return f;
}

// Two kernels' outputs against each other: the largest absolute difference, the largest relative
// to the model's magnitude (|v*| + its bound, so a value near zero does not dominate), and the
// relative L2 difference.
struct Diff { double max_abs = 0.0, max_rel = 0.0, rel_l2 = 0.0; long long differ = 0; };

inline Diff diff(const std::vector<El>& m, const uint16_t* a, const uint16_t* b, long long rows,
                 long long cols, long long pitch) {
    Diff d;
    double e2 = 0.0, v2 = 0.0;
    for (long long r = 0; r < rows; ++r)
        for (long long c = 0; c < cols; ++c) {
            const El& e = m[(size_t)(r * cols + c)];
            const double va = bf(a[r * pitch + c]), vb = bf(b[r * pitch + c]);
            const double t = std::fabs(va - vb);
            d.differ += a[r * pitch + c] != b[r * pitch + c];
            d.max_abs = std::fmax(d.max_abs, t);
            d.max_rel = std::fmax(d.max_rel, t / (std::fabs(e.v) + e.b));
            e2 += t * t;
            v2 += e.v * e.v;
        }
    d.rel_l2 = v2 > 0.0 ? std::sqrt(e2 / v2) : 0.0;
    return d;
}

}  // namespace r4d_hcb
