/*
 * pga301.h — Wave E Pillar 5: Exact-Integer Projective Geometric Algebra R_{3,0,1}
 * Shared 64-byte motor ABI for denserender Metal / C11 / ObjC++ engine.
 * Bit-exact parity with engines/wgpu/src/pga301.rs and softshape_wave_e_pga301.h.
 */
#ifndef DENSERENDER_PGA301_H
#define DENSERENDER_PGA301_H

#include <stdint.h>
#include <stddef.h>

#if defined(__cplusplus)
#define DR_PGA_SA(c, m) static_assert(c, m)
#else
#define DR_PGA_SA(c, m) _Static_assert(c, m)
#endif

typedef struct {
    int32_t b[16];
} DrPga16;
DR_PGA_SA(sizeof(DrPga16) == 64u, "DrPga16 must be exact 64 B");

static inline uint64_t dr_pga_mix64(uint64_t x) {
    x ^= x >> 30u; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27u; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31u;
    return x;
}

static inline int32_t dr_pga_blade_sign(uint32_t a, uint32_t b) {
    if ((a & b & 1u) != 0u) return 0;
    uint32_t swaps = 0u;
    for (uint32_t i = 1u; i < 4u; ++i) {
        if ((a >> i) & 1u) {
            uint32_t lower = b & ((1u << i) - 1u);
            while (lower) { lower &= (lower - 1u); swaps++; }
        }
    }
    return (swaps & 1u) ? -1 : 1;
}

static inline int32_t dr_pga_rev_sign(uint32_t m) {
    uint32_t g = 0u, t = m;
    while (t) { t &= (t - 1u); g++; }
    return (((g * (g - 1u)) >> 1u) & 1u) ? -1 : 1;
}

static inline DrPga16 dr_pga_zero(void) {
    DrPga16 r;
    for (uint32_t i = 0u; i < 16u; ++i) r.b[i] = 0;
    return r;
}

static inline DrPga16 dr_pga_point(int32_t x_q12, int32_t y_q12, int32_t z_q12) {
    DrPga16 r = dr_pga_zero();
    r.b[14] = 4096; r.b[13] = -x_q12; r.b[11] = y_q12; r.b[7] = -z_q12;
    return r;
}

static inline DrPga16 dr_pga_translator(int32_t dx_q12, int32_t dy_q12, int32_t dz_q12) {
    DrPga16 r = dr_pga_zero();
    r.b[0] = 4096; r.b[3] = -(dx_q12 >> 1); r.b[5] = -(dy_q12 >> 1); r.b[9] = -(dz_q12 >> 1);
    return r;
}

static inline DrPga16 dr_pga_rotor_z(int32_t c_q12, int32_t s_q12) {
    DrPga16 r = dr_pga_zero();
    r.b[0] = c_q12; r.b[6] = s_q12;
    return r;
}

static inline DrPga16 dr_pga_mul(DrPga16 a, DrPga16 b) {
    int64_t acc[16];
    for (uint32_t i = 0u; i < 16u; ++i) acc[i] = 0;
    for (uint32_t ia = 0u; ia < 16u; ++ia) {
        if (a.b[ia] == 0) continue;
        for (uint32_t ib = 0u; ib < 16u; ++ib) {
            if (b.b[ib] == 0) continue;
            int32_t sgn = dr_pga_blade_sign(ia, ib);
            if (sgn != 0) acc[ia ^ ib] += (int64_t)sgn * (int64_t)a.b[ia] * (int64_t)b.b[ib];
        }
    }
    DrPga16 r;
    for (uint32_t i = 0u; i < 16u; ++i) r.b[i] = (int32_t)(acc[i] >> 12);
    return r;
}

static inline DrPga16 dr_pga_rev(DrPga16 a) {
    DrPga16 r;
    for (uint32_t i = 0u; i < 16u; ++i) r.b[i] = a.b[i] * dr_pga_rev_sign(i);
    return r;
}

static inline DrPga16 dr_pga_sandwich(DrPga16 m, DrPga16 x) {
    return dr_pga_mul(dr_pga_mul(m, x), dr_pga_rev(m));
}

static inline int32_t dr_pga_motor_valid(DrPga16 m) {
    DrPga16 mm = dr_pga_mul(m, dr_pga_rev(m));
    return (mm.b[0] > 2048) ? 1 : 0;
}

static inline uint64_t dr_pga301_selfcheck(void) {
    uint64_t digest = 0x5047413330315200ULL;
    DrPga16 e0 = dr_pga_zero(); e0.b[1] = 4096;
    DrPga16 e0sq = dr_pga_mul(e0, e0);
    for (uint32_t i = 0u; i < 16u; ++i) if (e0sq.b[i] != 0) return 0ULL;

    DrPga16 P = dr_pga_point(4096, 8192, -4096);
    DrPga16 T = dr_pga_translator(12288, -4096, 8192);
    DrPga16 PT = dr_pga_sandwich(T, P);
    if (PT.b[14] != 4096 || PT.b[13] != -16384 || PT.b[11] != 4096 || PT.b[7] != -4096) return 0ULL;

    DrPga16 R180 = dr_pga_rotor_z(0, 4096);
    DrPga16 PR = dr_pga_sandwich(R180, PT);
    if (PR.b[14] != 4096 || PR.b[13] != 16384 || PR.b[11] != -4096 || PR.b[7] != -4096) return 0ULL;

    DrPga16 M = dr_pga_mul(R180, T);
    if (!dr_pga_motor_valid(M)) return 0ULL;
    DrPga16 PM = dr_pga_sandwich(M, P);
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (PM.b[i] != PR.b[i]) return 0ULL;
        digest = dr_pga_mix64(digest ^ (uint64_t)(uint32_t)PM.b[i]);
    }
    DrPga16 badM = dr_pga_zero(); badM.b[3] = 4096; badM.b[5] = -4096;
    if (dr_pga_motor_valid(badM) != 0) return 0ULL;
    return digest;
}

#endif /* DENSERENDER_PGA301_H */
