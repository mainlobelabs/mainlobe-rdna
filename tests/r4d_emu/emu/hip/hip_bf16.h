/* tests/r4d_emu: the part of HIP's <hip/hip_bf16.h> libr4d's units use, on the host. Test-only.
 *
 * `__hip_bfloat16` is two bytes holding the bf16 bits. A float converts the way ROCm's
 * __float2bfloat16 does: round to nearest even, and a NaN keeps its high bits with the lowest of
 * them set, so it stays a NaN. A unit reaches this through `(__hip_bfloat16)v` stores (the router
 * GEMM's narrowing, r4d_moe.hip). */
#pragma once
#include <cstdint>
#include <cstring>

struct __hip_bfloat16 {
    uint16_t data;
    __hip_bfloat16() = default;
    __hip_bfloat16(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if (~u & 0x7f800000u)
            u += 0x7fffu + ((u >> 16) & 1u);
        else if (u & 0xffffu)
            u |= 0x10000u;
        data = (uint16_t)(u >> 16);
    }
    operator float() const {
        const uint32_t u = (uint32_t)data << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
};
static_assert(sizeof(__hip_bfloat16) == 2, "a bf16 is two bytes");
