/* tests/r4d_emu: the part of HIP's <hip/hip_fp16.h> libr4d's units use, on the host. Test-only.
 *
 * `__half` is two bytes holding the IEEE binary16 bits, converted through the host compiler's
 * _Float16 (round to nearest even, as __float2half). The all-reduce units instantiate their fp16
 * payload forms beside the bf16 ones (r4d_ar_oneshot_2rank_wht6.h, MAINLOBE ar2); the tests run the
 * bf16 forms. */
#pragma once
#include <cstdint>
#include <cstring>

struct __half {
    uint16_t data;
};
static_assert(sizeof(__half) == 2, "a half is two bytes");

inline float __half2float(__half h) {
    _Float16 f;
    std::memcpy(&f, &h.data, 2);
    return (float)f;
}
inline __half __float2half(float v) {
    const _Float16 f = (_Float16)v;
    __half h;
    std::memcpy(&h.data, &f, 2);
    return h;
}
