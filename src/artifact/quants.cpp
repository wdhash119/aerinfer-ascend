// proto/artifact/quants.cpp — GGUF quantized block dequantization.
//
// Reference scalar implementations plus aarch64 NEON fast paths.
//
// Bit-exactness contract: the NEON kernels must reproduce the exact float bits
// of the scalar reference compiled by the project toolchain (aarch64 GCC -O3
// -std=gnu++20 -march=armv8.2-a). That build contracts "d1 * q - m1" into a
// single fused multiply-add (FMLA/FNMSUB), so the NEON Q4_K/Q5_K paths use
// vfmaq_f32(neg_m, q, d) (single rounding) rather than separate mul + sub.
// Q6_K / Q8_0 / Q4_0 / IQ4_NL only multiply, so plain vmulq_f32 matches.
#include "proto/artifact/quants.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace proto::artifact {

namespace {

// --- helpers ----------------------------------------------------------------

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

// f16 -> f32 (IEEE binary16)
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    int exp = static_cast<int>((h >> 10) & 0x1F);
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;  // +/- zero
        } else {
            // subnormal: normalize
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; exp--; }
            man &= 0x3FF;
            bits = sign | (static_cast<uint32_t>(exp) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (man << 13);  // inf/nan
    } else {
        bits = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

#if defined(__aarch64__)

#define PROTO_AI inline __attribute__((always_inline))

// Unsigned bytes (0..255) -> 4 x float32x4.
PROTO_AI void u8x16_to_f32(uint8x16_t v, float32x4_t& r0, float32x4_t& r1,
                           float32x4_t& r2, float32x4_t& r3) {
    uint16x8_t lo = vmovl_u8(vget_low_u8(v));
    uint16x8_t hi = vmovl_high_u8(v);
    r0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)));
    r1 = vcvtq_f32_u32(vmovl_high_u16(lo));
    r2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)));
    r3 = vcvtq_f32_u32(vmovl_high_u16(hi));
}

// Signed bytes (-128..127) -> 4 x float32x4.
PROTO_AI void s8x16_to_f32(int8x16_t v, float32x4_t& r0, float32x4_t& r1,
                           float32x4_t& r2, float32x4_t& r3) {
    int16x8_t lo = vmovl_s8(vget_low_s8(v));
    int16x8_t hi = vmovl_high_s8(v);
    r0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
    r1 = vcvtq_f32_s32(vmovl_high_s16(lo));
    r2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
    r3 = vcvtq_f32_s32(vmovl_high_s16(hi));
}

// out[0..15] = (float(bytes)) * s, with signed byte lanes.
PROTO_AI void store_s8_scaled(int8x16_t v, float s, float* out) {
    float32x4_t r0, r1, r2, r3;
    s8x16_to_f32(v, r0, r1, r2, r3);
    vst1q_f32(out + 0, vmulq_n_f32(r0, s));
    vst1q_f32(out + 4, vmulq_n_f32(r1, s));
    vst1q_f32(out + 8, vmulq_n_f32(r2, s));
    vst1q_f32(out + 12, vmulq_n_f32(r3, s));
}

// out[0..15] = fma(float(q), d, -m) for unsigned byte lanes q (fused, single
// rounding), matching the scalar build's contracted "d * q - m".
PROTO_AI void store_u8_fma(uint8x16_t q, float d, float neg_m, float* out) {
    float32x4_t r0, r1, r2, r3;
    u8x16_to_f32(q, r0, r1, r2, r3);
    const float32x4_t vd = vdupq_n_f32(d);
    const float32x4_t vm = vdupq_n_f32(neg_m);
    vst1q_f32(out + 0, vfmaq_f32(vm, r0, vd));
    vst1q_f32(out + 4, vfmaq_f32(vm, r1, vd));
    vst1q_f32(out + 8, vfmaq_f32(vm, r2, vd));
    vst1q_f32(out + 12, vfmaq_f32(vm, r3, vd));
}

#endif  // __aarch64__

// --- scalar types -----------------------------------------------------------

void dequant_f32(const uint8_t* src, float* dst, size_t n) {
    std::memcpy(dst, src, n * sizeof(float));
}

void dequant_f16(const uint8_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, src + i * 2, 2);
        dst[i] = f16_to_f32(h);
    }
}

void dequant_bf16(const uint8_t* src, float* dst, size_t n) {
#if defined(__aarch64__)
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t h = vreinterpretq_u16_u8(vld1q_u8(src + i * 2));
        vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(h, 16)));
    }
    for (; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, src + i * 2, 2);
        dst[i] = bf16_to_f32(h);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, src + i * 2, 2);
        dst[i] = bf16_to_f32(h);
    }
#endif
}

// Q4_0: 272 bytes = 32 values. d (f16) + 16 bytes of packed nibbles.
void dequant_q4_0(const uint8_t* src, float* dst, size_t n) {
    const size_t nb = n / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 272;
        const float d = f16_to_f32(load_u16(blk));
        const uint8_t* qs = blk + 2;
        float* out = dst + b * 32;
#if defined(__aarch64__)
        const uint8x16_t raw = vld1q_u8(qs);
        const uint8x16_t eight = vdupq_n_u8(8);
        const uint8x16_t lo = vsubq_u8(vandq_u8(raw, vdupq_n_u8(0x0F)), eight);
        const uint8x16_t hi = vsubq_u8(vshrq_n_u8(raw, 4), eight);
        store_s8_scaled(vreinterpretq_s8_u8(lo), d, out);
        store_s8_scaled(vreinterpretq_s8_u8(hi), d, out + 16);
#else
        for (int i = 0; i < 16; ++i) {
            int q0 = (qs[i] & 0x0F) - 8;
            int q1 = (qs[i] >> 4) - 8;
            out[i] = d * q0;
            out[16 + i] = d * q1;
        }
#endif
    }
    // tail: partial block is zero-filled (same convention as the K-quant paths)
    size_t done = nb * 32;
    if (done < n) std::memset(dst + done, 0, (n - done) * sizeof(float));
}

// Q8_0: 34 bytes = 32 values. d (f16) + 32 int8.
void dequant_q8_0(const uint8_t* src, float* dst, size_t n) {
    const size_t nb = n / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        const float d = f16_to_f32(load_u16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + b * 32;
#if defined(__aarch64__)
        store_s8_scaled(vreinterpretq_s8_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(qs))), d, out);
        store_s8_scaled(vreinterpretq_s8_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(qs) + 16)), d,
                        out + 16);
#else
        for (int i = 0; i < 32; ++i) out[i] = d * qs[i];
#endif
    }
    size_t done = nb * 32;
    if (done < n) std::memset(dst + done, 0, (n - done) * sizeof(float));
}

// Q4_K / Q5_K / Q6_K: super-blocks of QK_K=256 values.
// Layouts (verified against ggml-quants.c):
//   Q4_K (144B): d(f16) dmin(f16) scales[12] qs[128]
//   Q5_K (176B): d(f16) dmin(f16) scales[12] qh[32] qs[128]
//   Q6_K (210B): ql[128] qh[64] scales[16](int8) d(f16)
// Scales/mins for Q4_K/Q5_K are 6-bit packed pairs via get_scale_min_k4.

#define QK_K 256

// Extract a 6-bit scale `d` and 6-bit min `m` from the 12-byte scales array.
// Mirrors ggml's get_scale_min_k4.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

void dequant_q4_K(const uint8_t* src, float* dst, size_t n) {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 144;
        const uint8_t* q = blk + 16;   // qs after d(2)+dmin(2)+scales(12)
        const float d = f16_to_f32(load_u16(blk));
        const float min = f16_to_f32(load_u16(blk + 2));
        float* y = dst + i * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blk + 4, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, blk + 4, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
#if defined(__aarch64__)
            const uint8x16_t raw0 = vld1q_u8(q);
            const uint8x16_t raw1 = vld1q_u8(q + 16);
            const uint8x16_t mask = vdupq_n_u8(0x0F);
            const float nm1 = -m1;  // exact negation, as in the scalar build
            const float nm2 = -m2;
            store_u8_fma(vandq_u8(raw0, mask), d1, nm1, y + j);
            store_u8_fma(vandq_u8(raw1, mask), d1, nm1, y + j + 16);
            store_u8_fma(vshrq_n_u8(raw0, 4), d2, nm2, y + j + 32);
            store_u8_fma(vshrq_n_u8(raw1, 4), d2, nm2, y + j + 48);
#else
            for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
#endif
            q += 32;
            is += 2;
        }
    }
    size_t done = nb * QK_K;
    if (done < n) std::memset(dst + done, 0, (n - done) * sizeof(float));
}

void dequant_q5_K(const uint8_t* src, float* dst, size_t n) {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 176;
        // d(2)+dmin(2)+scales(12) => qh at offset 16, qs at offset 16+32=48
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const float d = f16_to_f32(load_u16(blk));
        const float min = f16_to_f32(load_u16(blk + 2));
        float* y = dst + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blk + 4, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, blk + 4, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
#if defined(__aarch64__)
            // ((qh & u) ? 16 : 0) == ((qh & u) shifted into bit 4)
            const int s1 = (u1 == 1) ? 0 : (u1 == 2) ? 1 : (u1 == 4) ? 2 : (u1 == 8) ? 3
                          : (u1 == 16) ? 4 : (u1 == 32) ? 5 : (u1 == 64) ? 6 : 7;
            const int s2 = s1 + 1;
            const uint8x16_t qh0 = vld1q_u8(qh);
            const uint8x16_t qh1 = vld1q_u8(qh + 16);
            const uint8x16_t ql0 = vld1q_u8(ql);
            const uint8x16_t ql1 = vld1q_u8(ql + 16);
            const uint8x16_t mask = vdupq_n_u8(0x0F);
            const uint8x16_t bit1 = vdupq_n_u8(u1);
            const uint8x16_t bit2 = vdupq_n_u8(u2);
            const int8x16_t sh1 = vdupq_n_s8(static_cast<int8_t>(4 - s1));
            const int8x16_t sh2 = vdupq_n_s8(static_cast<int8_t>(4 - s2));
            const uint8x16_t hb1_0 = vshlq_u8(vandq_u8(qh0, bit1), sh1);
            const uint8x16_t hb1_1 = vshlq_u8(vandq_u8(qh1, bit1), sh1);
            const uint8x16_t hb2_0 = vshlq_u8(vandq_u8(qh0, bit2), sh2);
            const uint8x16_t hb2_1 = vshlq_u8(vandq_u8(qh1, bit2), sh2);
            const float nm1 = -m1;
            const float nm2 = -m2;
            store_u8_fma(vaddq_u8(vandq_u8(ql0, mask), hb1_0), d1, nm1, y + j);
            store_u8_fma(vaddq_u8(vandq_u8(ql1, mask), hb1_1), d1, nm1, y + j + 16);
            store_u8_fma(vaddq_u8(vshrq_n_u8(ql0, 4), hb2_0), d2, nm2, y + j + 32);
            store_u8_fma(vaddq_u8(vshrq_n_u8(ql1, 4), hb2_1), d2, nm2, y + j + 48);
#else
            for (int l = 0; l < 32; ++l)
                y[j + l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l)
                y[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
#endif
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    size_t done = nb * QK_K;
    if (done < n) std::memset(dst + done, 0, (n - done) * sizeof(float));
}

void dequant_q6_K(const uint8_t* src, float* dst, size_t n) {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 210;
        // ql[128] qh[64] scales[16] d(2)
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 128 + 64);
        const float d = f16_to_f32(load_u16(blk + 128 + 64 + 16));
        float* y = dst + i * QK_K;
        for (int nn = 0; nn < QK_K; nn += 128) {
#if defined(__aarch64__)
            // Per 16-value chunk (c = 0,1 -> scale group is = c) of the four
            // 32-value streams. Mirrors the scalar layout:
            //   y[nn + l + 0/32/64/96] with sc[is + 0/2/4/6] and d.
            const uint8x16_t m3 = vdupq_n_u8(0x03);
            const uint8x16_t mf = vdupq_n_u8(0x0F);
            const uint8x16_t c32 = vdupq_n_u8(32);
            for (int c = 0; c < 2; ++c) {
                const uint8x16_t ql0 = vld1q_u8(ql + c * 16);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + c * 16);
                const uint8x16_t qhv = vld1q_u8(qh + c * 16);
                const int is = c;
                // stream 0: q1 = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)
                uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, mf),
                                         vshlq_n_u8(vandq_u8(qhv, m3), 4));
                // stream 1: q2 = (ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)
                uint8x16_t u1 = vorrq_u8(vandq_u8(ql1, mf),
                                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m3), 4));
                // stream 2: q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)
                uint8x16_t u2 = vorrq_u8(vshrq_n_u8(ql0, 4),
                                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m3), 4));
                // stream 3: q4 = (ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)
                uint8x16_t u3 = vorrq_u8(vshrq_n_u8(ql1, 4),
                                         vshlq_n_u8(vshrq_n_u8(qhv, 6), 4));
                // subtract 32 in the byte domain: (u - 32) reinterpreted int8
                const float ds0 = d * static_cast<float>(sc[is + 0]);
                const float ds1 = d * static_cast<float>(sc[is + 2]);
                const float ds2 = d * static_cast<float>(sc[is + 4]);
                const float ds3 = d * static_cast<float>(sc[is + 6]);
                store_s8_scaled(vreinterpretq_s8_u8(vsubq_u8(u0, c32)), ds0, y + nn + c * 16);
                store_s8_scaled(vreinterpretq_s8_u8(vsubq_u8(u1, c32)), ds1, y + nn + 32 + c * 16);
                store_s8_scaled(vreinterpretq_s8_u8(vsubq_u8(u2, c32)), ds2, y + nn + 64 + c * 16);
                store_s8_scaled(vreinterpretq_s8_u8(vsubq_u8(u3, c32)), ds3, y + nn + 96 + c * 16);
            }
            ql += 64;
            qh += 32;
            sc += 8;
#else
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[nn + l + 0] = d * sc[is + 0] * q1;
                y[nn + l + 32] = d * sc[is + 2] * q2;
                y[nn + l + 64] = d * sc[is + 4] * q3;
                y[nn + l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
#endif
        }
    }
    size_t done = nb * QK_K;
    if (done < n) std::memset(dst + done, 0, (n - done) * sizeof(float));
}

// IQ4_NL: non-linear 4-bit. QK4_NL=32, block = d(f16) + qs[16] = 18 bytes.
// Uses a fixed 16-entry codebook.
void dequant_iq4_nl(const uint8_t* src, float* dst, size_t n) {
    static const int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
        1, 13, 25, 38, 53, 69, 89, 113,
    };
    const size_t nb = n / 32;
#if defined(__aarch64__)
    const uint8x16_t tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(kvalues_iq4nl));
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 18;
        const uint8_t* qs = blk + 2;
        const float d = f16_to_f32(load_u16(blk));
        float* y = dst + i * 32;
        const uint8x16_t q = vld1q_u8(qs);
        const int8x16_t lo = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, vandq_u8(q, mask)));
        const int8x16_t hi = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, vshrq_n_u8(q, 4)));
        store_s8_scaled(lo, d, y);
        store_s8_scaled(hi, d, y + 16);
    }
#else
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 18;
        const uint8_t* qs = blk + 2;
        const float d = f16_to_f32(load_u16(blk));
        float* y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
        }
    }
#endif
    size_t done = nb * 32;
    if (done < n) std::memset(dst + done, 0, (n - done) * sizeof(float));
}

}  // namespace

BlockLayout block_layout(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return {4, 1};
        case GgmlType::F16: return {2, 1};
        case GgmlType::BF16: return {2, 1};
        case GgmlType::Q4_0: return {272, 32};
        case GgmlType::Q8_0: return {34, 32};
        case GgmlType::Q4_K: return {144, 256};
        case GgmlType::Q5_K: return {176, 256};
        case GgmlType::Q6_K: return {210, 256};
        case GgmlType::IQ4_NL: return {18, 32};
        default: return {0, 0};
    }
}

size_t dequantize(GgmlType t, const uint8_t* src, float* dst, size_t n) {
    switch (t) {
        case GgmlType::F32: dequant_f32(src, dst, n); break;
        case GgmlType::F16: dequant_f16(src, dst, n); break;
        case GgmlType::BF16: dequant_bf16(src, dst, n); break;
        case GgmlType::Q4_0: dequant_q4_0(src, dst, n); break;
        case GgmlType::Q8_0: dequant_q8_0(src, dst, n); break;
        case GgmlType::Q4_K: dequant_q4_K(src, dst, n); break;
        case GgmlType::Q5_K: dequant_q5_K(src, dst, n); break;
        case GgmlType::Q6_K: dequant_q6_K(src, dst, n); break;
        case GgmlType::IQ4_NL: dequant_iq4_nl(src, dst, n); break;
        default:
            // Unsupported: zero-fill so the engine can at least run shapes.
            std::memset(dst, 0, n * sizeof(float));
            break;
    }
    return n;
}

void dequantize_matrix(GgmlType t, const uint8_t* src, float* dst,
                       size_t rows, size_t cols) {
    const size_t n = rows * cols;
    dequantize(t, src, dst, n);
}

// ===========================================================================
// Fused quantized-row dot products (see quants.h).
// ===========================================================================

namespace {

#if defined(__GNUC__) && !defined(__clang__)
#define PROTO_NOCONTRACT __attribute__((noinline, optimize("fp-contract=off")))
#else
#define PROTO_NOCONTRACT
#endif

// Bit-exact sequential dot: separate multiply/add rounding, ascending order.
PROTO_NOCONTRACT float dot_seq(const float* __restrict a, const float* __restrict b, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
    return s;
}

// Bit-exact four-row dot sharing x: same arithmetic as dot_seq per row, with
// four independent accumulation chains for ILP.
PROTO_NOCONTRACT void dot4_seq(const float* __restrict r0, const float* __restrict r1,
                               const float* __restrict r2, const float* __restrict r3,
                               const float* __restrict x, size_t n, float* out) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        a0 = a0 + r0[i + 0] * x0;
        a0 = a0 + r0[i + 1] * x1;
        a0 = a0 + r0[i + 2] * x2;
        a0 = a0 + r0[i + 3] * x3;
        a1 = a1 + r1[i + 0] * x0;
        a1 = a1 + r1[i + 1] * x1;
        a1 = a1 + r1[i + 2] * x2;
        a1 = a1 + r1[i + 3] * x3;
        a2 = a2 + r2[i + 0] * x0;
        a2 = a2 + r2[i + 1] * x1;
        a2 = a2 + r2[i + 2] * x2;
        a2 = a2 + r2[i + 3] * x3;
        a3 = a3 + r3[i + 0] * x0;
        a3 = a3 + r3[i + 1] * x1;
        a3 = a3 + r3[i + 2] * x2;
        a3 = a3 + r3[i + 3] * x3;
    }
    for (; i < n; ++i) {
        const float xi = x[i];
        a0 = a0 + r0[i] * xi;
        a1 = a1 + r1[i] * xi;
        a2 = a2 + r2[i] * xi;
        a3 = a3 + r3[i] * xi;
    }
    out[0] = a0;
    out[1] = a1;
    out[2] = a2;
    out[3] = a3;
}

// Reference fallback: dequantize each row into a thread-local buffer then run
// the bit-exact sequential dot. Used for kExact on packed types and for types
// without a specialized fused kernel.
void rows_dot_reference(GgmlType t, const uint8_t* const* rows, const float* x, float* out,
                        size_t n, int nrows) {
    thread_local std::vector<float> buf;
    if (buf.size() < n) buf.resize(n);
    for (int k = 0; k < nrows; ++k) {
        dequantize(t, rows[k], buf.data(), n);
        out[k] = dot_seq(buf.data(), x, n);
    }
}

#if defined(__aarch64__)

// --- NEON fast path ---------------------------------------------------------
// Emits each decoded 16-value group (four float32x4) to a sink together with
// its element position in the row. Decode mirrors dequant_* above bit for bit
// (same vfmaq / vmulq sequences); only the accumulation is lane-parallel.

PROTO_AI void s8_scale_vec(int8x16_t v, float s, float32x4_t out[4]) {
    float32x4_t r0, r1, r2, r3;
    s8x16_to_f32(v, r0, r1, r2, r3);
    out[0] = vmulq_n_f32(r0, s);
    out[1] = vmulq_n_f32(r1, s);
    out[2] = vmulq_n_f32(r2, s);
    out[3] = vmulq_n_f32(r3, s);
}

PROTO_AI void u8_fma_vec(uint8x16_t q, float d, float neg_m, float32x4_t out[4]) {
    float32x4_t r0, r1, r2, r3;
    u8x16_to_f32(q, r0, r1, r2, r3);
    const float32x4_t vd = vdupq_n_f32(d);
    const float32x4_t vm = vdupq_n_f32(neg_m);
    out[0] = vfmaq_f32(vm, r0, vd);
    out[1] = vfmaq_f32(vm, r1, vd);
    out[2] = vfmaq_f32(vm, r2, vd);
    out[3] = vfmaq_f32(vm, r3, vd);
}

// Four lane-parallel FMA accumulators.
struct FastSink {
    const float* x;
    float32x4_t a0, a1, a2, a3;

    PROTO_AI void init(const float* xp) {
        x = xp;
        a0 = vdupq_n_f32(0.0f);
        a1 = vdupq_n_f32(0.0f);
        a2 = vdupq_n_f32(0.0f);
        a3 = vdupq_n_f32(0.0f);
    }
    PROTO_AI void put16(size_t pos, float32x4_t v0, float32x4_t v1, float32x4_t v2,
                        float32x4_t v3) {
        a0 = vfmaq_f32(a0, v0, vld1q_f32(x + pos));
        a1 = vfmaq_f32(a1, v1, vld1q_f32(x + pos + 4));
        a2 = vfmaq_f32(a2, v2, vld1q_f32(x + pos + 8));
        a3 = vfmaq_f32(a3, v3, vld1q_f32(x + pos + 12));
    }
    PROTO_AI float result() const {
        const float32x4_t s = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        return vaddvq_f32(s);
    }
};

// Q4_K super-block (144 B, 256 values), emitted in ascending order.
template <typename Sink>
PROTO_AI void q4k_block_fused(const uint8_t* blk, size_t base, Sink& s) {
    const uint8_t* q = blk + 16;
    const float d = f16_to_f32(load_u16(blk));
    const float mn = f16_to_f32(load_u16(blk + 2));
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    int is = 0;
    size_t pos = base;
    for (int j = 0; j < 4; ++j) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, blk + 4, &sc, &m);
        const float d1 = d * sc;
        const float nm1 = -(mn * m);
        get_scale_min_k4(is + 1, blk + 4, &sc, &m);
        const float d2 = d * sc;
        const float nm2 = -(mn * m);
        const uint8x16_t raw0 = vld1q_u8(q);
        const uint8x16_t raw1 = vld1q_u8(q + 16);
        float32x4_t v[4];
        u8_fma_vec(vandq_u8(raw0, mask), d1, nm1, v);
        s.put16(pos + 0, v[0], v[1], v[2], v[3]);
        u8_fma_vec(vandq_u8(raw1, mask), d1, nm1, v);
        s.put16(pos + 16, v[0], v[1], v[2], v[3]);
        u8_fma_vec(vshrq_n_u8(raw0, 4), d2, nm2, v);
        s.put16(pos + 32, v[0], v[1], v[2], v[3]);
        u8_fma_vec(vshrq_n_u8(raw1, 4), d2, nm2, v);
        s.put16(pos + 48, v[0], v[1], v[2], v[3]);
        q += 32;
        is += 2;
        pos += 64;
    }
}

// Q5_K super-block (176 B, 256 values), emitted in ascending order.
template <typename Sink>
PROTO_AI void q5k_block_fused(const uint8_t* blk, size_t base, Sink& s) {
    const uint8_t* qh = blk + 16;
    const uint8_t* ql = blk + 48;
    const float d = f16_to_f32(load_u16(blk));
    const float mn = f16_to_f32(load_u16(blk + 2));
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    size_t pos = base;
    for (int j = 0; j < 4; ++j) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, blk + 4, &sc, &m);
        const float d1 = d * sc;
        const float nm1 = -(mn * m);
        get_scale_min_k4(is + 1, blk + 4, &sc, &m);
        const float d2 = d * sc;
        const float nm2 = -(mn * m);
        const int s1 = (u1 == 1) ? 0 : (u1 == 2) ? 1 : (u1 == 4) ? 2 : (u1 == 8) ? 3
                       : (u1 == 16) ? 4 : (u1 == 32) ? 5 : (u1 == 64) ? 6 : 7;
        const int s2 = s1 + 1;
        const uint8x16_t qh0 = vld1q_u8(qh);
        const uint8x16_t qh1 = vld1q_u8(qh + 16);
        const uint8x16_t ql0 = vld1q_u8(ql);
        const uint8x16_t ql1 = vld1q_u8(ql + 16);
        const uint8x16_t bit1 = vdupq_n_u8(u1);
        const uint8x16_t bit2 = vdupq_n_u8(u2);
        const int8x16_t sh1 = vdupq_n_s8(static_cast<int8_t>(4 - s1));
        const int8x16_t sh2 = vdupq_n_s8(static_cast<int8_t>(4 - s2));
        const uint8x16_t hb1_0 = vshlq_u8(vandq_u8(qh0, bit1), sh1);
        const uint8x16_t hb1_1 = vshlq_u8(vandq_u8(qh1, bit1), sh1);
        const uint8x16_t hb2_0 = vshlq_u8(vandq_u8(qh0, bit2), sh2);
        const uint8x16_t hb2_1 = vshlq_u8(vandq_u8(qh1, bit2), sh2);
        float32x4_t v[4];
        u8_fma_vec(vaddq_u8(vandq_u8(ql0, mask), hb1_0), d1, nm1, v);
        s.put16(pos + 0, v[0], v[1], v[2], v[3]);
        u8_fma_vec(vaddq_u8(vandq_u8(ql1, mask), hb1_1), d1, nm1, v);
        s.put16(pos + 16, v[0], v[1], v[2], v[3]);
        u8_fma_vec(vaddq_u8(vshrq_n_u8(ql0, 4), hb2_0), d2, nm2, v);
        s.put16(pos + 32, v[0], v[1], v[2], v[3]);
        u8_fma_vec(vaddq_u8(vshrq_n_u8(ql1, 4), hb2_1), d2, nm2, v);
        s.put16(pos + 48, v[0], v[1], v[2], v[3]);
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
        pos += 64;
    }
}

// Q6_K super-block (210 B, 256 values). Values land at 16-wide interleaved
// offsets (streams 0..3 at +0/+32/+64/+96), so positions are explicit.
template <typename Sink>
PROTO_AI void q6k_block_fused(const uint8_t* blk, size_t base, Sink& s) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 128 + 64);
    const float d = f16_to_f32(load_u16(blk + 128 + 64 + 16));
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const uint8x16_t mf = vdupq_n_u8(0x0F);
    const uint8x16_t c32 = vdupq_n_u8(32);
    size_t pos = base;
    for (int nn = 0; nn < 2; ++nn) {
        for (int c = 0; c < 2; ++c) {
            const uint8x16_t ql0 = vld1q_u8(ql + c * 16);
            const uint8x16_t ql1 = vld1q_u8(ql + 32 + c * 16);
            const uint8x16_t qhv = vld1q_u8(qh + c * 16);
            const int is = c;
            const uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, mf), vshlq_n_u8(vandq_u8(qhv, m3), 4));
            const uint8x16_t u1 = vorrq_u8(vandq_u8(ql1, mf),
                                           vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m3), 4));
            const uint8x16_t u2 = vorrq_u8(vshrq_n_u8(ql0, 4),
                                           vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m3), 4));
            const uint8x16_t u3 = vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4));
            const float ds0 = d * static_cast<float>(sc[is + 0]);
            const float ds1 = d * static_cast<float>(sc[is + 2]);
            const float ds2 = d * static_cast<float>(sc[is + 4]);
            const float ds3 = d * static_cast<float>(sc[is + 6]);
            float32x4_t v[4];
            s8_scale_vec(vreinterpretq_s8_u8(vsubq_u8(u0, c32)), ds0, v);
            s.put16(pos + c * 16, v[0], v[1], v[2], v[3]);
            s8_scale_vec(vreinterpretq_s8_u8(vsubq_u8(u1, c32)), ds1, v);
            s.put16(pos + 32 + c * 16, v[0], v[1], v[2], v[3]);
            s8_scale_vec(vreinterpretq_s8_u8(vsubq_u8(u2, c32)), ds2, v);
            s.put16(pos + 64 + c * 16, v[0], v[1], v[2], v[3]);
            s8_scale_vec(vreinterpretq_s8_u8(vsubq_u8(u3, c32)), ds3, v);
            s.put16(pos + 96 + c * 16, v[0], v[1], v[2], v[3]);
        }
        ql += 64;
        qh += 32;
        sc += 8;
        pos += 128;
    }
}

// Q8_0 block (34 B, 32 values), emitted in ascending order.
template <typename Sink>
PROTO_AI void q8_0_block_fused(const uint8_t* blk, size_t base, Sink& s) {
    const float d = f16_to_f32(load_u16(blk));
    const int8x16_t q0 = vreinterpretq_s8_u8(vld1q_u8(blk + 2));
    const int8x16_t q1 = vreinterpretq_s8_u8(vld1q_u8(blk + 18));
    float32x4_t v[4];
    s8_scale_vec(q0, d, v);
    s.put16(base + 0, v[0], v[1], v[2], v[3]);
    s8_scale_vec(q1, d, v);
    s.put16(base + 16, v[0], v[1], v[2], v[3]);
}

// Multi-vector sink: same per-vector accumulation as FastSink (four independent
// float32x4 chains, combined as (a0+a1)+(a2+a3) then horizontal add), looped
// over NX input vectors. Every vector's arithmetic is independent of NX, so a
// row/vector dot is bit-identical for nx = 1 and nx = T.
template <int NX>
struct MultiSink {
    const float* x[NX];
    float32x4_t a[NX][4];

    PROTO_AI void init(const float* const* xp) {
        for (int j = 0; j < NX; ++j) {
            x[j] = xp[j];
            a[j][0] = vdupq_n_f32(0.0f);
            a[j][1] = vdupq_n_f32(0.0f);
            a[j][2] = vdupq_n_f32(0.0f);
            a[j][3] = vdupq_n_f32(0.0f);
        }
    }
    PROTO_AI void put16(size_t pos, float32x4_t v0, float32x4_t v1, float32x4_t v2,
                        float32x4_t v3) {
        for (int j = 0; j < NX; ++j) {
            const float* p = x[j] + pos;
            a[j][0] = vfmaq_f32(a[j][0], v0, vld1q_f32(p + 0));
            a[j][1] = vfmaq_f32(a[j][1], v1, vld1q_f32(p + 4));
            a[j][2] = vfmaq_f32(a[j][2], v2, vld1q_f32(p + 8));
            a[j][3] = vfmaq_f32(a[j][3], v3, vld1q_f32(p + 12));
        }
    }
    PROTO_AI void result(float* out) const {
        for (int j = 0; j < NX; ++j) {
            const float32x4_t s = vaddq_f32(vaddq_f32(a[j][0], a[j][1]),
                                            vaddq_f32(a[j][2], a[j][3]));
            out[j] = vaddvq_f32(s);
        }
    }
};

float f32_row_dot_fast(const uint8_t* row, const float* x, size_t n) {
    const float* r = reinterpret_cast<const float*>(row);
    FastSink s;
    s.init(x);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s.put16(i, vld1q_f32(r + i), vld1q_f32(r + i + 4), vld1q_f32(r + i + 8),
                vld1q_f32(r + i + 12));
    }
    float res = s.result();
    for (; i < n; ++i) res += r[i] * x[i];
    return res;
}

// One row dotted against NX vectors. Decodes each 16-value group once and
// feeds all NX accumulators; per-vector arithmetic matches row_dot_fast.
template <int NX>
void row_dot_fast_multi(GgmlType t, const uint8_t* row, const float* const* xs, size_t n,
                        float* out) {
    constexpr size_t kPfDist = 3;
    auto pf = [](const uint8_t* p, size_t bytes) {
        __builtin_prefetch(p);
        if (bytes > 64) __builtin_prefetch(p + 64);
        if (bytes > 128) __builtin_prefetch(p + 128);
        if (bytes > 192) __builtin_prefetch(p + 192);
    };
    switch (t) {
        case GgmlType::Q4_K: {
            const size_t blk = 144, elems = 256;
            if (n % elems != 0) break;
            const size_t nb = n / elems;
            MultiSink<NX> s;
            s.init(xs);
            for (size_t b = 0; b < nb; ++b) {
                if (b + kPfDist < nb) pf(row + (b + kPfDist) * blk, blk);
                q4k_block_fused(row + b * blk, b * elems, s);
            }
            s.result(out);
            return;
        }
        case GgmlType::Q5_K: {
            const size_t blk = 176, elems = 256;
            if (n % elems != 0) break;
            const size_t nb = n / elems;
            MultiSink<NX> s;
            s.init(xs);
            for (size_t b = 0; b < nb; ++b) {
                if (b + kPfDist < nb) pf(row + (b + kPfDist) * blk, blk);
                q5k_block_fused(row + b * blk, b * elems, s);
            }
            s.result(out);
            return;
        }
        case GgmlType::Q6_K: {
            const size_t blk = 210, elems = 256;
            if (n % elems != 0) break;
            const size_t nb = n / elems;
            MultiSink<NX> s;
            s.init(xs);
            for (size_t b = 0; b < nb; ++b) {
                if (b + kPfDist < nb) pf(row + (b + kPfDist) * blk, blk);
                q6k_block_fused(row + b * blk, b * elems, s);
            }
            s.result(out);
            return;
        }
        case GgmlType::Q8_0: {
            const size_t blk = 34, elems = 32;
            if (n % elems != 0) break;
            const size_t nb = n / elems;
            MultiSink<NX> s;
            s.init(xs);
            for (size_t b = 0; b < nb; ++b) {
                if (b + kPfDist < nb) pf(row + (b + kPfDist) * blk, blk);
                q8_0_block_fused(row + b * blk, b * elems, s);
            }
            s.result(out);
            return;
        }
        case GgmlType::F32: {
            for (int j = 0; j < NX; ++j) out[j] = f32_row_dot_fast(row, xs[j], n);
            return;
        }
        default:
            break;
    }
    thread_local std::vector<float> buf;
    if (buf.size() < n) buf.resize(n);
    dequantize(t, row, buf.data(), n);
    for (int j = 0; j < NX; ++j) out[j] = dot_seq(buf.data(), xs[j], n);
}

#endif  // __aarch64__

// One row, fast path when a specialized kernel exists for (type, n),
// otherwise the bit-exact reference (dequantize + dot).
// Software prefetch: each 16-value group decodes and consumes its load almost
// immediately, so the in-order core keeps only a couple of cache lines in
// flight; the fused loops are latency-bound on the mmap'd expert weights
// (measured ~7.5 GB/s with 16 threads). Prefetch a few blocks ahead keeps more
// streams outstanding without changing any arithmetic.
PROTO_AI void prefetch_block(const uint8_t* p, size_t bytes) {
    __builtin_prefetch(p);
    if (bytes > 64) __builtin_prefetch(p + 64);
    if (bytes > 128) __builtin_prefetch(p + 128);
    if (bytes > 192) __builtin_prefetch(p + 192);
}

void row_dot_fast(GgmlType t, const uint8_t* row, const float* x, size_t n, float& out) {
#if defined(__aarch64__)
    constexpr size_t kPfDist = 3;
    if (n > 0) {
        switch (t) {
            case GgmlType::F32:
                out = f32_row_dot_fast(row, x, n);
                return;
            case GgmlType::Q4_K: {
                const size_t blk = 144, elems = 256;
                if (n % elems == 0) {
                    const size_t nb = n / elems;
                    FastSink s;
                    s.init(x);
                    for (size_t b = 0; b < nb; ++b) {
                        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * blk, blk);
                        q4k_block_fused(row + b * blk, b * elems, s);
                    }
                    out = s.result();
                    return;
                }
                break;
            }
            case GgmlType::Q5_K: {
                const size_t blk = 176, elems = 256;
                if (n % elems == 0) {
                    const size_t nb = n / elems;
                    FastSink s;
                    s.init(x);
                    for (size_t b = 0; b < nb; ++b) {
                        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * blk, blk);
                        q5k_block_fused(row + b * blk, b * elems, s);
                    }
                    out = s.result();
                    return;
                }
                break;
            }
            case GgmlType::Q6_K: {
                const size_t blk = 210, elems = 256;
                if (n % elems == 0) {
                    const size_t nb = n / elems;
                    FastSink s;
                    s.init(x);
                    for (size_t b = 0; b < nb; ++b) {
                        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * blk, blk);
                        q6k_block_fused(row + b * blk, b * elems, s);
                    }
                    out = s.result();
                    return;
                }
                break;
            }
            case GgmlType::Q8_0: {
                const size_t blk = 34, elems = 32;
                if (n % elems == 0) {
                    const size_t nb = n / elems;
                    FastSink s;
                    s.init(x);
                    for (size_t b = 0; b < nb; ++b) {
                        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * blk, blk);
                        q8_0_block_fused(row + b * blk, b * elems, s);
                    }
                    out = s.result();
                    return;
                }
                break;
            }
            default:
                break;
        }
    }
#else
    (void)t;
    (void)row;
    (void)x;
    (void)n;
#endif
    thread_local std::vector<float> buf;
    if (buf.size() < n) buf.resize(n);
    dequantize(t, row, buf.data(), n);
    out = dot_seq(buf.data(), x, n);
}

}  // namespace

void rows_dot_f32(GgmlType t, const uint8_t* const* rows, const float* x, float* out,
                  size_t n, int nrows, DotMode mode) {
    if (nrows <= 0) return;
    if (t == GgmlType::F32) {
        // F32 rows are plain fp32: kExact reads them directly with four
        // accumulation chains (bit-identical to dot_f, no row copy).
        if (mode == DotMode::kExact) {
            int k = 0;
            for (; k + 4 <= nrows; k += 4) {
                dot4_seq(reinterpret_cast<const float*>(rows[k + 0]),
                         reinterpret_cast<const float*>(rows[k + 1]),
                         reinterpret_cast<const float*>(rows[k + 2]),
                         reinterpret_cast<const float*>(rows[k + 3]), x, n, out + k);
            }
            for (; k < nrows; ++k) {
                out[k] = dot_seq(reinterpret_cast<const float*>(rows[k]), x, n);
            }
            return;
        }
#if defined(__aarch64__)
        for (int k = 0; k < nrows; ++k) out[k] = f32_row_dot_fast(rows[k], x, n);
        return;
#else
        rows_dot_reference(t, rows, x, out, n, nrows);
        return;
#endif
    }
    if (mode == DotMode::kFast) {
        // Kick off the first cache lines of every row up front: the four rows
        // of a job are independent streams, so issuing their prefetches
        // together raises memory-level parallelism.
        for (int k = 0; k < nrows; ++k) {
            __builtin_prefetch(rows[k]);
            __builtin_prefetch(rows[k] + 64);
            __builtin_prefetch(rows[k] + 128);
        }
        for (int k = 0; k < nrows; ++k) row_dot_fast(t, rows[k], x, n, out[k]);
        return;
    }
    rows_dot_reference(t, rows, x, out, n, nrows);
}

namespace {

// dequantize each row once, then sequential exact dot against every vector.
void rows_dot_multi_reference(GgmlType t, const uint8_t* const* rows, const float* xs,
                              float* out, size_t n, int nrows, int nx) {
    thread_local std::vector<float> buf;
    const bool f32 = (t == GgmlType::F32);
    if (!f32 && buf.size() < n) buf.resize(n);
    for (int k = 0; k < nrows; ++k) {
        const float* rp;
        if (f32) {
            rp = reinterpret_cast<const float*>(rows[k]);
        } else {
            dequantize(t, rows[k], buf.data(), n);
            rp = buf.data();
        }
        for (int j = 0; j < nx; ++j) {
            out[static_cast<size_t>(k) * nx + j] =
                dot_seq(rp, xs + static_cast<size_t>(j) * n, n);
        }
    }
}

#if defined(__aarch64__)
template <int NX>
void rows_dot_multi_chunk(GgmlType t, const uint8_t* const* rows, const float* xs, float* out,
                          size_t n, int nrows, int nx_total, int col0) {
    for (int k = 0; k < nrows; ++k) {
        const float* p[NX];
        for (int j = 0; j < NX; ++j) p[j] = xs + static_cast<size_t>(col0 + j) * n;
        row_dot_fast_multi<NX>(t, rows[k], p, n,
                               out + static_cast<size_t>(k) * nx_total + col0);
    }
}
#endif

}  // namespace

void rows_dot_multi_x(GgmlType t, const uint8_t* const* rows, const float* xs, float* out,
                      size_t n, int nrows, int nx, DotMode mode) {
    if (nrows <= 0 || nx <= 0) return;
    if (mode != DotMode::kFast || n == 0) {
        rows_dot_multi_reference(t, rows, xs, out, n, nrows, nx);
        return;
    }
#if defined(__aarch64__)
    // Tokens beyond 8 are handled in groups of 8 (the row is re-read per
    // group; per-vector results are identical regardless of grouping).
    for (int c0 = 0; c0 < nx; c0 += 8) {
        switch (nx - c0 >= 8 ? 8 : nx - c0) {
            case 1: rows_dot_multi_chunk<1>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 2: rows_dot_multi_chunk<2>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 3: rows_dot_multi_chunk<3>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 4: rows_dot_multi_chunk<4>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 5: rows_dot_multi_chunk<5>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 6: rows_dot_multi_chunk<6>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 7: rows_dot_multi_chunk<7>(t, rows, xs, out, n, nrows, nx, c0); break;
            default: rows_dot_multi_chunk<8>(t, rows, xs, out, n, nrows, nx, c0); break;
        }
    }
#else
    rows_dot_multi_reference(t, rows, xs, out, n, nrows, nx);
#endif
}

// ===========================================================================
// int16/int24 activation / int8 packed weight dot fast path (ARMv8.2 dotprod)
// ===========================================================================
// Activation x is quantized with a single maxabs scale per vector and split
// exactly into signed int8 limbs (q = 256*hi + lo for 16-bit; q = 65536*hi +
// 256*mid + lo for the 24-bit mode used by HC). Packed weight values
// (Q4_K 0..15, Q5_K 0..31, Q6_K -32..31, Q8_0 -128..127) are already valid
// signed bytes, so each 16-value group is multiplied with two (or three) sdot
// instructions into int32. Every sub-block is accumulated exactly in int32 and
// scaled in fp32 with the weight block scale; the only error is the activation
// quantization (16-bit: ~1e-5 relative, 24-bit: ~1e-7 relative).

namespace {

#if defined(__aarch64__)

inline bool cpu_has_dotprod() {
#if defined(__linux__)
    static const bool ok = []() {
        const unsigned long hw = getauxval(AT_HWCAP);
        return (hw & (1UL << 20)) != 0;  // HWCAP_ASIMDDP
    }();
    return ok;
#else
    return false;
#endif
}

// GCC target attribute: enables the ARMv8.2 dotprod assembler for these
// kernels (the project builds with plain -march=armv8.2-a). Runtime gated by
// cpu_has_dotprod()/q16_dot_supported().
#define PROTO_DP __attribute__((target("arch=armv8.2-a+dotprod")))

PROTO_AI int32x4_t sdot_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    asm("sdot %0.4s, %1.16b, %2.16b" : "+w"(acc) : "w"(a), "w"(b));
    return acc;
}

struct QP {
    const int8_t* hi;
    const int8_t* mid;  // non-null only in 24-bit mode
    const int8_t* lo;
    const int32_t* sum16;
    float scale;
};

PROTO_AI void sdot16(int32x4_t& ahi, int32x4_t& alo, int8x16_t w, const QP& x, size_t pos) {
    const int8x16_t h = vld1q_s8(x.hi + pos);
    const int8x16_t l = vld1q_s8(x.lo + pos);
    ahi = sdot_s32(ahi, h, w);
    alo = sdot_s32(alo, l, w);
}

PROTO_AI void sdot16_3(int32x4_t& ahi, int32x4_t& amid, int32x4_t& alo, int8x16_t w,
                       const QP& x, size_t pos) {
    const int8x16_t h = vld1q_s8(x.hi + pos);
    const int8x16_t m = vld1q_s8(x.mid + pos);
    const int8x16_t l = vld1q_s8(x.lo + pos);
    ahi = sdot_s32(ahi, h, w);
    amid = sdot_s32(amid, m, w);
    alo = sdot_s32(alo, l, w);
}

// Combine the high/low dot accumulators: sum(q*x) = 256*sum(hi*w) + sum(lo*w).
PROTO_AI int32_t finish16(int32x4_t ahi, int32x4_t alo) {
    const int32x4_t c = vmlaq_n_s32(alo, ahi, 256);
    return vaddvq_s32(c);
}

PROTO_AI int32_t sum32_at(const QP& x, size_t pos) {
    const size_t b = pos >> 4;
    return x.sum16[b] + x.sum16[b + 1];
}

template <int NX>
PROTO_DP void q8_0_dot_q16(const uint8_t* row, const QP* x, size_t n, float* out) {
    constexpr size_t kPfDist = 3;
    const size_t nb = n / 32;
    float acc[NX];
    for (int j = 0; j < NX; ++j) acc[j] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * 34, 34);
        const uint8_t* blk = row + b * 34;
        const float d = f16_to_f32(load_u16(blk));
        const int8x16_t w0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
        const int8x16_t w1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
        const size_t pos = b * 32;
        for (int j = 0; j < NX; ++j) {
            int32x4_t ahi = vdupq_n_s32(0);
            int32x4_t alo = vdupq_n_s32(0);
            sdot16(ahi, alo, w0, x[j], pos);
            sdot16(ahi, alo, w1, x[j], pos + 16);
            acc[j] += d * static_cast<float>(finish16(ahi, alo));
        }
    }
    for (int j = 0; j < NX; ++j) out[j] = acc[j] * x[j].scale;
}

// 24-bit activation variant of Q8_0 (used by HC read): three int8 limbs per
// element, exact int32 per-limb sums combined in fp32 (each limb sum fits
// float mantissa exactly).
template <int NX>
PROTO_DP void q8_0_dot24(const uint8_t* row, const QP* x, size_t n, float* out) {
    constexpr size_t kPfDist = 3;
    const size_t nb = n / 32;
    float acc[NX];
    for (int j = 0; j < NX; ++j) acc[j] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * 34, 34);
        const uint8_t* blk = row + b * 34;
        const float d = f16_to_f32(load_u16(blk));
        const int8x16_t w0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
        const int8x16_t w1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
        const size_t pos = b * 32;
        for (int j = 0; j < NX; ++j) {
            int32x4_t ah = vdupq_n_s32(0);
            int32x4_t am = vdupq_n_s32(0);
            int32x4_t al = vdupq_n_s32(0);
            sdot16_3(ah, am, al, w0, x[j], pos);
            sdot16_3(ah, am, al, w1, x[j], pos + 16);
            const float total = 65536.0f * static_cast<float>(vaddvq_s32(ah)) +
                                256.0f * static_cast<float>(vaddvq_s32(am)) +
                                static_cast<float>(vaddvq_s32(al));
            acc[j] += d * total;
        }
    }
    for (int j = 0; j < NX; ++j) out[j] = acc[j] * x[j].scale;
}

template <int NX>
PROTO_DP void q4_k_dot_q16(const uint8_t* row, const QP* x, size_t n, float* out) {
    constexpr size_t kPfDist = 3;
    const size_t nb = n / 256;
    float acc[NX];
    for (int j = 0; j < NX; ++j) acc[j] = 0.0f;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (size_t b = 0; b < nb; ++b) {
        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * 144, 144);
        const uint8_t* blk = row + b * 144;
        const uint8_t* q = blk + 16;
        const float d = f16_to_f32(load_u16(blk));
        const float mn = f16_to_f32(load_u16(blk + 2));
        int is = 0;
        for (int jj = 0; jj < 4; ++jj) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blk + 4, &sc, &m);
            const float d1 = d * static_cast<float>(sc);
            const float nm1 = -(mn * static_cast<float>(m));
            get_scale_min_k4(is + 1, blk + 4, &sc, &m);
            const float d2 = d * static_cast<float>(sc);
            const float nm2 = -(mn * static_cast<float>(m));
            const uint8x16_t raw0 = vld1q_u8(q);
            const uint8x16_t raw1 = vld1q_u8(q + 16);
            const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask));
            const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask));
            const int8x16_t w2 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
            const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
            const size_t pos = b * 256 + static_cast<size_t>(jj) * 64;
            for (int j = 0; j < NX; ++j) {
                int32x4_t ahi = vdupq_n_s32(0);
                int32x4_t alo = vdupq_n_s32(0);
                sdot16(ahi, alo, w0, x[j], pos);
                sdot16(ahi, alo, w1, x[j], pos + 16);
                const int32_t s1 = finish16(ahi, alo);
                ahi = vdupq_n_s32(0);
                alo = vdupq_n_s32(0);
                sdot16(ahi, alo, w2, x[j], pos + 32);
                sdot16(ahi, alo, w3, x[j], pos + 48);
                const int32_t s2 = finish16(ahi, alo);
                float t = d1 * static_cast<float>(s1) +
                          nm1 * static_cast<float>(sum32_at(x[j], pos));
                t += d2 * static_cast<float>(s2) +
                     nm2 * static_cast<float>(sum32_at(x[j], pos + 32));
                acc[j] += t;
            }
            q += 32;
            is += 2;
        }
    }
    for (int j = 0; j < NX; ++j) out[j] = acc[j] * x[j].scale;
}

template <int NX>
PROTO_DP void q5_k_dot_q16(const uint8_t* row, const QP* x, size_t n, float* out) {
    constexpr size_t kPfDist = 3;
    const size_t nb = n / 256;
    float acc[NX];
    for (int j = 0; j < NX; ++j) acc[j] = 0.0f;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (size_t b = 0; b < nb; ++b) {
        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * 176, 176);
        const uint8_t* blk = row + b * 176;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const float d = f16_to_f32(load_u16(blk));
        const float mn = f16_to_f32(load_u16(blk + 2));
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int jj = 0; jj < 4; ++jj) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blk + 4, &sc, &m);
            const float d1 = d * static_cast<float>(sc);
            const float nm1 = -(mn * static_cast<float>(m));
            get_scale_min_k4(is + 1, blk + 4, &sc, &m);
            const float d2 = d * static_cast<float>(sc);
            const float nm2 = -(mn * static_cast<float>(m));
            const int s1 = (u1 == 1) ? 0 : (u1 == 2) ? 1 : (u1 == 4) ? 2 : (u1 == 8) ? 3
                          : (u1 == 16) ? 4 : (u1 == 32) ? 5 : (u1 == 64) ? 6 : 7;
            const int s2 = s1 + 1;
            const uint8x16_t qh0 = vld1q_u8(qh);
            const uint8x16_t qh1 = vld1q_u8(qh + 16);
            const uint8x16_t ql0 = vld1q_u8(ql);
            const uint8x16_t ql1 = vld1q_u8(ql + 16);
            const uint8x16_t bit1 = vdupq_n_u8(u1);
            const uint8x16_t bit2 = vdupq_n_u8(u2);
            const int8x16_t sh1 = vdupq_n_s8(static_cast<int8_t>(4 - s1));
            const int8x16_t sh2 = vdupq_n_s8(static_cast<int8_t>(4 - s2));
            const uint8x16_t hb1_0 = vshlq_u8(vandq_u8(qh0, bit1), sh1);
            const uint8x16_t hb1_1 = vshlq_u8(vandq_u8(qh1, bit1), sh1);
            const uint8x16_t hb2_0 = vshlq_u8(vandq_u8(qh0, bit2), sh2);
            const uint8x16_t hb2_1 = vshlq_u8(vandq_u8(qh1, bit2), sh2);
            const int8x16_t w0 = vreinterpretq_s8_u8(vaddq_u8(vandq_u8(ql0, mask), hb1_0));
            const int8x16_t w1 = vreinterpretq_s8_u8(vaddq_u8(vandq_u8(ql1, mask), hb1_1));
            const int8x16_t w2 = vreinterpretq_s8_u8(vaddq_u8(vshrq_n_u8(ql0, 4), hb2_0));
            const int8x16_t w3 = vreinterpretq_s8_u8(vaddq_u8(vshrq_n_u8(ql1, 4), hb2_1));
            const size_t pos = b * 256 + static_cast<size_t>(jj) * 64;
            for (int j = 0; j < NX; ++j) {
                int32x4_t ahi = vdupq_n_s32(0);
                int32x4_t alo = vdupq_n_s32(0);
                sdot16(ahi, alo, w0, x[j], pos);
                sdot16(ahi, alo, w1, x[j], pos + 16);
                const int32_t s1v = finish16(ahi, alo);
                ahi = vdupq_n_s32(0);
                alo = vdupq_n_s32(0);
                sdot16(ahi, alo, w2, x[j], pos + 32);
                sdot16(ahi, alo, w3, x[j], pos + 48);
                const int32_t s2v = finish16(ahi, alo);
                float t = d1 * static_cast<float>(s1v) +
                          nm1 * static_cast<float>(sum32_at(x[j], pos));
                t += d2 * static_cast<float>(s2v) +
                     nm2 * static_cast<float>(sum32_at(x[j], pos + 32));
                acc[j] += t;
            }
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    for (int j = 0; j < NX; ++j) out[j] = acc[j] * x[j].scale;
}

template <int NX>
PROTO_DP void q6_k_dot_q16(const uint8_t* row, const QP* x, size_t n, float* out) {
    constexpr size_t kPfDist = 3;
    const size_t nb = n / 256;
    float acc[NX];
    for (int j = 0; j < NX; ++j) acc[j] = 0.0f;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const uint8x16_t mf = vdupq_n_u8(0x0F);
    const uint8x16_t c32 = vdupq_n_u8(32);
    for (size_t b = 0; b < nb; ++b) {
        if (b + kPfDist < nb) prefetch_block(row + (b + kPfDist) * 210, 210);
        const uint8_t* blk = row + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 128 + 64);
        const float d = f16_to_f32(load_u16(blk + 128 + 64 + 16));
        for (int nn = 0; nn < 2; ++nn) {
            for (int c = 0; c < 2; ++c) {
                const uint8x16_t ql0 = vld1q_u8(ql + c * 16);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + c * 16);
                const uint8x16_t qhv = vld1q_u8(qh + c * 16);
                const uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, mf),
                                               vshlq_n_u8(vandq_u8(qhv, m3), 4));
                const uint8x16_t u1 = vorrq_u8(vandq_u8(ql1, mf),
                                               vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m3), 4));
                const uint8x16_t u2 = vorrq_u8(vshrq_n_u8(ql0, 4),
                                               vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m3), 4));
                const uint8x16_t u3 = vorrq_u8(vshrq_n_u8(ql1, 4),
                                               vshlq_n_u8(vshrq_n_u8(qhv, 6), 4));
                const int8x16_t w0 = vreinterpretq_s8_u8(vsubq_u8(u0, c32));
                const int8x16_t w1 = vreinterpretq_s8_u8(vsubq_u8(u1, c32));
                const int8x16_t w2 = vreinterpretq_s8_u8(vsubq_u8(u2, c32));
                const int8x16_t w3 = vreinterpretq_s8_u8(vsubq_u8(u3, c32));
                const int is = c;
                const float ds0 = d * static_cast<float>(sc[is + 0]);
                const float ds1 = d * static_cast<float>(sc[is + 2]);
                const float ds2 = d * static_cast<float>(sc[is + 4]);
                const float ds3 = d * static_cast<float>(sc[is + 6]);
                const size_t pos = b * 256 + static_cast<size_t>(nn) * 128 +
                                   static_cast<size_t>(c) * 16;
                for (int j = 0; j < NX; ++j) {
                    int32x4_t ahi = vdupq_n_s32(0);
                    int32x4_t alo = vdupq_n_s32(0);
                    sdot16(ahi, alo, w0, x[j], pos);
                    acc[j] += ds0 * static_cast<float>(finish16(ahi, alo));
                    ahi = vdupq_n_s32(0);
                    alo = vdupq_n_s32(0);
                    sdot16(ahi, alo, w1, x[j], pos + 32);
                    acc[j] += ds1 * static_cast<float>(finish16(ahi, alo));
                    ahi = vdupq_n_s32(0);
                    alo = vdupq_n_s32(0);
                    sdot16(ahi, alo, w2, x[j], pos + 64);
                    acc[j] += ds2 * static_cast<float>(finish16(ahi, alo));
                    ahi = vdupq_n_s32(0);
                    alo = vdupq_n_s32(0);
                    sdot16(ahi, alo, w3, x[j], pos + 96);
                    acc[j] += ds3 * static_cast<float>(finish16(ahi, alo));
                }
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    for (int j = 0; j < NX; ++j) out[j] = acc[j] * x[j].scale;
}

template <int NX>
void rows_dot_q16_impl(GgmlType t, const uint8_t* const* rows, const XQ16* xs, float* out,
                       size_t n, int nrows, int nx_total, int col0) {
    QP qp[NX];
    for (int j = 0; j < NX; ++j) {
        const XQ16& v = xs[col0 + j];
        qp[j].hi = v.hi.data();
        qp[j].mid = v.mid.empty() ? nullptr : v.mid.data();
        qp[j].lo = v.lo.data();
        qp[j].sum16 = v.sum16.data();
        qp[j].scale = v.scale;
    }
    for (int k = 0; k < nrows; ++k) {
        float o[NX];
        if (t == GgmlType::Q8_0 && xs[col0].limbs == 3) {
            q8_0_dot24<NX>(rows[k], qp, n, o);
        } else {
            switch (t) {
                case GgmlType::Q8_0: q8_0_dot_q16<NX>(rows[k], qp, n, o); break;
                case GgmlType::Q4_K: q4_k_dot_q16<NX>(rows[k], qp, n, o); break;
                case GgmlType::Q5_K: q5_k_dot_q16<NX>(rows[k], qp, n, o); break;
                case GgmlType::Q6_K: q6_k_dot_q16<NX>(rows[k], qp, n, o); break;
                default:
                    for (int j = 0; j < NX; ++j) o[j] = 0.0f;
                    break;
            }
        }
        for (int j = 0; j < NX; ++j) out[static_cast<size_t>(k) * nx_total + col0 + j] = o[j];
    }
}

#endif  // __aarch64__

}  // namespace

void XQ16::prepare(const float* x, size_t n) {
    hi.resize(n);
    lo.resize(n);
    mid.clear();
    limbs = 2;
    const size_t nb16 = (n + 15) / 16;
    sum16.assign(nb16, 0);
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0f)) {
        scale = 1.0f;
        if (n) {
            std::memset(hi.data(), 0, n * sizeof(int8_t));
            std::memset(lo.data(), 0, n * sizeof(int8_t));
        }
        return;
    }
    scale = mx / 32639.0f;
    const float inv = 32639.0f / mx;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vmaxq = vdupq_n_s32(32639);
    const int32x4_t vminq = vdupq_n_s32(-32639);
    const int16x8_t v128 = vdupq_n_s16(128);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        int32x4_t a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        a0 = vminq_s32(vmaxq_s32(a0, vminq), vmaxq);
        a1 = vminq_s32(vmaxq_s32(a1, vminq), vmaxq);
        const int16x8_t q0 = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        int32x4_t b0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        int32x4_t b1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        b0 = vminq_s32(vmaxq_s32(b0, vminq), vmaxq);
        b1 = vminq_s32(vmaxq_s32(b1, vminq), vmaxq);
        const int16x8_t q1 = vcombine_s16(vqmovn_s32(b0), vqmovn_s32(b1));
        // Signed split: hi = (q + 128) >> 8, lo = q - 256*hi (both -128..127).
        const int16x8_t h0 = vshrq_n_s16(vaddq_s16(q0, v128), 8);
        const int16x8_t h1 = vshrq_n_s16(vaddq_s16(q1, v128), 8);
        const int16x8_t l0 = vsubq_s16(q0, vshlq_n_s16(h0, 8));
        const int16x8_t l1 = vsubq_s16(q1, vshlq_n_s16(h1, 8));
        vst1_s8(hi.data() + i, vmovn_s16(h0));
        vst1_s8(hi.data() + i + 8, vmovn_s16(h1));
        vst1_s8(lo.data() + i, vmovn_s16(l0));
        vst1_s8(lo.data() + i + 8, vmovn_s16(l1));
        const int32x4_t p = vaddq_s32(vpaddlq_s16(q0), vpaddlq_s16(q1));
        sum16[i >> 4] = vaddvq_s32(p);
    }
    for (; i < n; ++i) {
        long qi = std::lrintf(x[i] * inv);
        if (qi > 32639) qi = 32639;
        else if (qi < -32639) qi = -32639;
        const int16_t q16 = static_cast<int16_t>(qi);
        const int16_t h16 = static_cast<int16_t>((static_cast<int>(q16) + 128) >> 8);
        hi[i] = static_cast<int8_t>(h16);
        lo[i] = static_cast<int8_t>(q16 - (h16 << 8));
        sum16[i >> 4] += q16;
    }
#else
    for (size_t i = 0; i < n; ++i) {
        long qi = std::lrintf(x[i] * inv);
        if (qi > 32639) qi = 32639;
        else if (qi < -32639) qi = -32639;
        const int16_t q16 = static_cast<int16_t>(qi);
        const int16_t h16 = static_cast<int16_t>((static_cast<int>(q16) + 128) >> 8);
        hi[i] = static_cast<int8_t>(h16);
        lo[i] = static_cast<int8_t>(q16 - (h16 << 8));
        sum16[i >> 4] += q16;
    }
#endif
}

void XQ16::prepare24(const float* x, size_t n) {
    hi.resize(n);
    mid.resize(n);
    lo.resize(n);
    limbs = 3;
    const size_t nb16 = (n + 15) / 16;
    sum16.assign(nb16, 0);
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0f)) {
        scale = 1.0f;
        if (n) {
            std::memset(hi.data(), 0, n * sizeof(int8_t));
            std::memset(mid.data(), 0, n * sizeof(int8_t));
            std::memset(lo.data(), 0, n * sizeof(int8_t));
        }
        return;
    }
    scale = mx / 8355711.0f;
    const float inv = 8355711.0f / mx;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int32x4_t vmaxq = vdupq_n_s32(8355711);
    const int32x4_t vminq = vdupq_n_s32(-8355711);
    const int32x4_t v128 = vdupq_n_s32(128);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t qv[4];
        for (int t = 0; t < 4; ++t) {
            int32x4_t v = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + t * 4), vinv));
            v = vminq_s32(vmaxq_s32(v, vminq), vmaxq);
            qv[t] = v;
        }
        const int32x4_t s = vaddq_s32(vaddq_s32(qv[0], qv[1]), vaddq_s32(qv[2], qv[3]));
        sum16[i >> 4] = vaddvq_s32(s);
        for (int half = 0; half < 2; ++half) {
            const int32x4_t qa = qv[half * 2 + 0];
            const int32x4_t qb = qv[half * 2 + 1];
            // b2 = (q1 + 128) >> 8, b1 = q1 - 256*b2, q1 = (q + 128) >> 8,
            // b0 = q - 256*q1  (all limbs in [-128, 127]).
            const int32x4_t q1a = vshrq_n_s32(vaddq_s32(qa, v128), 8);
            const int32x4_t q1b = vshrq_n_s32(vaddq_s32(qb, v128), 8);
            const int32x4_t b2a = vshrq_n_s32(vaddq_s32(q1a, v128), 8);
            const int32x4_t b2b = vshrq_n_s32(vaddq_s32(q1b, v128), 8);
            const int32x4_t b1a = vsubq_s32(q1a, vshlq_n_s32(b2a, 8));
            const int32x4_t b1b = vsubq_s32(q1b, vshlq_n_s32(b2b, 8));
            const int32x4_t b0a = vsubq_s32(qa, vshlq_n_s32(q1a, 8));
            const int32x4_t b0b = vsubq_s32(qb, vshlq_n_s32(q1b, 8));
            const int16x8_t h16 = vcombine_s16(vmovn_s32(b2a), vmovn_s32(b2b));
            const int16x8_t m16 = vcombine_s16(vmovn_s32(b1a), vmovn_s32(b1b));
            vst1_s8(hi.data() + i + half * 8, vmovn_s16(h16));
            vst1_s8(mid.data() + i + half * 8, vmovn_s16(m16));
            const int16x8_t l16 = vcombine_s16(vmovn_s32(b0a), vmovn_s32(b0b));
            vst1_s8(lo.data() + i + half * 8, vmovn_s16(l16));
        }
    }
    for (; i < n; ++i) {
        long qi = std::lrintf(x[i] * inv);
        if (qi > 8355711) qi = 8355711;
        else if (qi < -8355711) qi = -8355711;
        const int32_t q32 = static_cast<int32_t>(qi);
        const int32_t q1 = (q32 + 128) >> 8;
        const int32_t b0 = q32 - (q1 << 8);
        const int32_t b2 = (q1 + 128) >> 8;
        const int32_t b1 = q1 - (b2 << 8);
        hi[i] = static_cast<int8_t>(b2);
        mid[i] = static_cast<int8_t>(b1);
        lo[i] = static_cast<int8_t>(b0);
        sum16[i >> 4] += q32;
    }
#else
    for (size_t i = 0; i < n; ++i) {
        long qi = std::lrintf(x[i] * inv);
        if (qi > 8355711) qi = 8355711;
        else if (qi < -8355711) qi = -8355711;
        const int32_t q32 = static_cast<int32_t>(qi);
        const int32_t q1 = (q32 + 128) >> 8;
        const int32_t b0 = q32 - (q1 << 8);
        const int32_t b2 = (q1 + 128) >> 8;
        const int32_t b1 = q1 - (b2 << 8);
        hi[i] = static_cast<int8_t>(b2);
        mid[i] = static_cast<int8_t>(b1);
        lo[i] = static_cast<int8_t>(b0);
        sum16[i >> 4] += q32;
    }
#endif
}

bool q16_dot_supported(GgmlType t, size_t n) {
#if defined(__aarch64__)
    if (!cpu_has_dotprod()) return false;
    size_t elems = 0;
    switch (t) {
        case GgmlType::Q8_0: elems = 32; break;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K: elems = 256; break;
        default: return false;
    }
    return n != 0 && (n % elems) == 0;
#else
    (void)t;
    (void)n;
    return false;
#endif
}

void rows_dot_q16(GgmlType t, const uint8_t* const* rows, const XQ16& x, float* out,
                  size_t n, int nrows) {
    rows_dot_multi_q16(t, rows, &x, out, n, nrows, 1);
}

void rows_dot_multi_q16(GgmlType t, const uint8_t* const* rows, const XQ16* xs, float* out,
                        size_t n, int nrows, int nx) {
    if (nrows <= 0 || nx <= 0 || n == 0) return;
#if defined(__aarch64__)
    if (!cpu_has_dotprod()) return;
    for (int c0 = 0; c0 < nx; c0 += 8) {
        const int rem = nx - c0;
        switch (rem >= 8 ? 8 : rem) {
            case 1: rows_dot_q16_impl<1>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 2: rows_dot_q16_impl<2>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 3: rows_dot_q16_impl<3>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 4: rows_dot_q16_impl<4>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 5: rows_dot_q16_impl<5>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 6: rows_dot_q16_impl<6>(t, rows, xs, out, n, nrows, nx, c0); break;
            case 7: rows_dot_q16_impl<7>(t, rows, xs, out, n, nrows, nx, c0); break;
            default: rows_dot_q16_impl<8>(t, rows, xs, out, n, nrows, nx, c0); break;
        }
    }
#else
    (void)t;
    (void)rows;
    (void)xs;
    (void)out;
    (void)nrows;
    (void)nx;
#endif
}

}  // namespace proto::artifact
