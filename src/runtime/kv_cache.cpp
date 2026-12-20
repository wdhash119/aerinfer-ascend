// proto/runtime/kv_cache.cpp — KV cache + INT8 / RK8V4 / SealKV codecs.
#include "proto/runtime/kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace proto::runtime {

namespace {

// Portable IEEE-754 float32 <-> float16 bit helpers.
uint16_t f32_to_f16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline int8_t clamp_i8(float v) {
    int q = static_cast<int>(std::lrint(v));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

inline uint8_t clamp_i4_biased(float v) {
    int q = static_cast<int>(std::lrint(v));
    if (q < -8) q = -8;
    if (q > 7) q = 7;
    return static_cast<uint8_t>(q + 8);
}

inline uint8_t clamp_i2_biased(float v) {
    int q = static_cast<int>(std::lrint(v));
    if (q < -2) q = -2;
    if (q > 1) q = 1;
    return static_cast<uint8_t>(q + 2);
}

}  // namespace

KvDtype parse_kv_dtype(const std::string& name) {
    std::string s = to_lower(trim(name));
    if (s.empty() || s == "fp16" || s == "f16" || s == "half") return KvDtype::FP16;
    if (s == "int8" || s == "i8" || s == "q8" || s == "q8_0") return KvDtype::INT8;
    if (s == "rk8v4" || s == "rotor" || s == "rotorquant") return KvDtype::RK8V4;
    if (s == "sealkv" || s == "sk4v4") return KvDtype::SK4V4;
    if (s == "sk4v2") return KvDtype::SK4V2;
    if (s == "sk2v2") return KvDtype::SK2V2;
    throw std::runtime_error("unknown kv_dtype: '" + name +
                             "' (expected fp16|int8|rk8v4|sk4v4|sk4v2|sk2v2)");
}

const char* kv_dtype_name(KvDtype dt) {
    switch (dt) {
        case KvDtype::FP16:  return "fp16";
        case KvDtype::INT8:  return "int8";
        case KvDtype::RK8V4: return "rk8v4";
        case KvDtype::SK4V4: return "sk4v4";
        case KvDtype::SK4V2: return "sk4v2";
        case KvDtype::SK2V2: return "sk2v2";
    }
    return "fp16";
}

bool kv_dtype_is_sealed(KvDtype dt) {
    return dt == KvDtype::SK4V4 || dt == KvDtype::SK4V2 || dt == KvDtype::SK2V2;
}

size_t kv_bytes_per_token_kv_head(KvDtype dt, uint32_t head_dim) {
    switch (dt) {
        case KvDtype::FP16:
            return static_cast<size_t>(head_dim) * 4u;  // 2B K + 2B V
        case KvDtype::INT8:
            return static_cast<size_t>(head_dim) * 2u + 4u;  // 1B K + 1B V + 2*fp16 scale
        case KvDtype::RK8V4: {
            uint32_t v_groups = (head_dim + 31u) / 32u;
            return static_cast<size_t>(head_dim) + 2u +
                   static_cast<size_t>(head_dim) / 2u + static_cast<size_t>(v_groups) * 2u;
        }
        case KvDtype::SK4V4:
            return (head_dim == 256) ? 278u : (head_dim == 128 ? 142u : static_cast<size_t>(head_dim) + 22u);
        case KvDtype::SK4V2:
            return (head_dim == 256) ? 214u : (head_dim == 128 ? 110u : static_cast<size_t>(head_dim) * 3u / 4u + 22u);
        case KvDtype::SK2V2:
            return (head_dim == 256) ? 150u : (head_dim == 128 ? 78u : static_cast<size_t>(head_dim) / 2u + 22u);
    }
    return static_cast<size_t>(head_dim) * 4u;
}

void fwht_inplace(float* x, uint32_t dim) {
    if (dim <= 1 || (dim & (dim - 1)) != 0) {
        throw std::runtime_error("fwht_inplace: dim must be a power of 2");
    }
    for (uint32_t len = 1; len < dim; len <<= 1) {
        for (uint32_t i = 0; i < dim; i += len << 1) {
            for (uint32_t j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(dim));
    for (uint32_t i = 0; i < dim; ++i) x[i] *= inv;
}

QuantRowI8 quant_row_i8(const float* x, uint32_t dim) {
    QuantRowI8 q;
    q.codes.resize(dim);
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        float a = std::fabs(x[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
    q.scale_f16 = f32_to_f16(scale);
    float dec_scale = f16_to_f32(q.scale_f16);
    float inv = (dec_scale > 0.0f) ? (1.0f / dec_scale) : 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        q.codes[i] = clamp_i8(x[i] * inv);
    }
    return q;
}

void dequant_row_i8(const QuantRowI8& q, float* out) {
    float scale = f16_to_f32(q.scale_f16);
    for (size_t i = 0; i < q.codes.size(); ++i) {
        out[i] = static_cast<float>(q.codes[i]) * scale;
    }
}

Rk8v4Row quant_rk8v4_row(const float* k, const float* v, uint32_t dim) {
    Rk8v4Row r;
    // Key: WHT rotation + symmetric INT8
    std::vector<float> k_rot(k, k + dim);
    if ((dim & (dim - 1)) == 0) fwht_inplace(k_rot.data(), dim);
    QuantRowI8 kq = quant_row_i8(k_rot.data(), dim);
    r.k_rot_i8 = std::move(kq.codes);
    r.k_scale_f16 = kq.scale_f16;

    // Value: packed signed INT4 group-32
    constexpr uint32_t kGroup = 32;
    uint32_t ng = (dim + kGroup - 1) / kGroup;
    r.v_packed_i4.assign((dim + 1) / 2, 0);
    r.v_scales_f16.assign(ng, 0);
    for (uint32_t g = 0; g < ng; ++g) {
        uint32_t s = g * kGroup;
        uint32_t e = std::min(dim, s + kGroup);
        float max_abs = 0.0f;
        for (uint32_t i = s; i < e; ++i) {
            float a = std::fabs(v[i]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f;
        r.v_scales_f16[g] = f32_to_f16(scale);
        float ds = f16_to_f32(r.v_scales_f16[g]);
        float inv = (ds > 0.0f) ? (1.0f / ds) : 0.0f;
        for (uint32_t i = s; i < e; ++i) {
            uint8_t nib = clamp_i4_biased(v[i] * inv);
            if ((i & 1u) == 0) r.v_packed_i4[i / 2] |= (nib & 0x0Fu);
            else r.v_packed_i4[i / 2] |= static_cast<uint8_t>((nib & 0x0Fu) << 4);
        }
    }
    return r;
}

void dequant_rk8v4_row(const Rk8v4Row& q, float* k_out, float* v_out, uint32_t dim) {
    float ks = f16_to_f32(q.k_scale_f16);
    for (uint32_t i = 0; i < dim; ++i) {
        k_out[i] = static_cast<float>(q.k_rot_i8[i]) * ks;
    }
    if ((dim & (dim - 1)) == 0) fwht_inplace(k_out, dim);

    constexpr uint32_t kGroup = 32;
    for (uint32_t i = 0; i < dim; ++i) {
        uint8_t byte = q.v_packed_i4[i / 2];
        uint8_t nib = ((i & 1u) == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        int code = static_cast<int>(nib) - 8;
        float vs = f16_to_f32(q.v_scales_f16[i / kGroup]);
        v_out[i] = static_cast<float>(code) * vs;
    }
}

SealedPlanePage seal_kv_page(const float* rows_64xd, uint32_t dim, uint8_t bits) {
    if (bits != 4 && bits != 2) {
        throw std::runtime_error("seal_kv_page: bits must be 4 or 2");
    }
    constexpr uint32_t R = SealedPlanePage::kPageRows;
    constexpr uint32_t B = SealedPlanePage::kBlockRows;
    constexpr uint32_t NB = SealedPlanePage::kNumBlocks;

    SealedPlanePage page;
    page.dim = dim;
    page.bits = bits;

    // 1) Rotate every row via normalized Sylvester-Hadamard transform.
    std::vector<float> rot(R * dim);
    const bool pow2 = (dim & (dim - 1)) == 0;
    for (uint32_t r = 0; r < R; ++r) {
        std::memcpy(rot.data() + r * dim, rows_64xd + r * dim, dim * sizeof(float));
        if (pow2) fwht_inplace(rot.data() + r * dim, dim);
    }

    // 2) Block means (4 blocks of 16 rows) quantized to 4-bit + fp16 scale per block.
    uint32_t mean_row_bytes = (dim + 1) / 2;
    page.mean_packed_i4.assign(NB * mean_row_bytes, 0);
    page.mean_scales_f16.assign(NB, 0);
    std::vector<float> decoded_mean(R * dim, 0.0f);

    for (uint32_t b = 0; b < NB; ++b) {
        std::vector<float> mean(dim, 0.0f);
        for (uint32_t rr = 0; rr < B; ++rr) {
            const float* src = rot.data() + (b * B + rr) * dim;
            for (uint32_t d = 0; d < dim; ++d) mean[d] += src[d];
        }
        float max_abs = 0.0f;
        for (uint32_t d = 0; d < dim; ++d) {
            mean[d] /= static_cast<float>(B);
            float a = std::fabs(mean[d]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f;
        page.mean_scales_f16[b] = f32_to_f16(scale);
        float ds = f16_to_f32(page.mean_scales_f16[b]);
        float inv = (ds > 0.0f) ? (1.0f / ds) : 0.0f;
        uint8_t* dst = page.mean_packed_i4.data() + b * mean_row_bytes;
        for (uint32_t d = 0; d < dim; ++d) {
            uint8_t nib = clamp_i4_biased(mean[d] * inv);
            if ((d & 1u) == 0) dst[d / 2] |= (nib & 0x0Fu);
            else dst[d / 2] |= static_cast<uint8_t>((nib & 0x0Fu) << 4);
            float dm = static_cast<float>(static_cast<int>(nib) - 8) * ds;
            for (uint32_t rr = 0; rr < B; ++rr) {
                decoded_mean[(b * B + rr) * dim + d] = dm;
            }
        }
    }

    // 3) Row residuals quantized to `bits` (4-bit [-8,7] or 2-bit [-2,1]).
    uint32_t res_row_bytes = (bits == 4) ? ((dim + 1) / 2) : ((dim + 3) / 4);
    page.res_packed.assign(R * res_row_bytes, 0);
    page.res_scales_f16.assign(R, 0);
    float qmax = (bits == 4) ? 7.0f : 1.5f;

    for (uint32_t r = 0; r < R; ++r) {
        const float* x = rot.data() + r * dim;
        const float* m = decoded_mean.data() + r * dim;
        float max_abs = 0.0f;
        for (uint32_t d = 0; d < dim; ++d) {
            float a = std::fabs(x[d] - m[d]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs > 0.0f) ? (max_abs / qmax) : 1.0f;
        page.res_scales_f16[r] = f32_to_f16(scale);
        float ds = f16_to_f32(page.res_scales_f16[r]);
        float inv = (ds > 0.0f) ? (1.0f / ds) : 0.0f;
        uint8_t* dst = page.res_packed.data() + r * res_row_bytes;
        for (uint32_t d = 0; d < dim; ++d) {
            float res = x[d] - m[d];
            if (bits == 4) {
                uint8_t nib = clamp_i4_biased(res * inv);
                if ((d & 1u) == 0) dst[d / 2] |= (nib & 0x0Fu);
                else dst[d / 2] |= static_cast<uint8_t>((nib & 0x0Fu) << 4);
            } else {
                uint8_t code = clamp_i2_biased(res * inv);
                uint32_t shift = (d & 3u) * 2u;
                dst[d / 4] |= static_cast<uint8_t>((code & 0x03u) << shift);
            }
        }
    }
    return page;
}

void unseal_kv_page(const SealedPlanePage& page, float* out_64xd) {
    constexpr uint32_t R = SealedPlanePage::kPageRows;
    constexpr uint32_t B = SealedPlanePage::kBlockRows;
    const uint32_t dim = page.dim;
    const uint8_t bits = page.bits;
    uint32_t mean_row_bytes = (dim + 1) / 2;
    uint32_t res_row_bytes = (bits == 4) ? ((dim + 1) / 2) : ((dim + 3) / 4);
    const bool pow2 = (dim & (dim - 1)) == 0;

    for (uint32_t r = 0; r < R; ++r) {
        uint32_t b = r / B;
        float ms = f16_to_f32(page.mean_scales_f16[b]);
        float rs = f16_to_f32(page.res_scales_f16[r]);
        const uint8_t* mp = page.mean_packed_i4.data() + b * mean_row_bytes;
        const uint8_t* rp = page.res_packed.data() + r * res_row_bytes;
        float* dst = out_64xd + r * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            uint8_t mb = mp[d / 2];
            uint8_t mn = ((d & 1u) == 0) ? (mb & 0x0Fu) : ((mb >> 4) & 0x0Fu);
            float dm = static_cast<float>(static_cast<int>(mn) - 8) * ms;
            float dr = 0.0f;
            if (bits == 4) {
                uint8_t rb = rp[d / 2];
                uint8_t rn = ((d & 1u) == 0) ? (rb & 0x0Fu) : ((rb >> 4) & 0x0Fu);
                dr = static_cast<float>(static_cast<int>(rn) - 8) * rs;
            } else {
                uint8_t rb = rp[d / 4];
                uint8_t rc = (rb >> ((d & 3u) * 2u)) & 0x03u;
                dr = static_cast<float>(static_cast<int>(rc) - 2) * rs;
            }
            dst[d] = dm + dr;
        }
        if (pow2) fwht_inplace(dst, dim);
    }
}

void KvCache::init(uint32_t num_layers, uint32_t max_seq, uint32_t kv_heads,
                   uint32_t head_dim, uint32_t gdn_heads, uint32_t gdn_dim,
                   KvDtype dtype) {
    num_layers_ = num_layers;
    max_seq_ = max_seq;
    kv_heads_ = kv_heads;
    head_dim_ = head_dim;
    gdn_heads_ = gdn_heads;
    gdn_dim_ = gdn_dim;
    dtype_ = dtype;
    seq_len_ = 0;

    size_t kv_per_layer = static_cast<size_t>(max_seq) * 2 * kv_heads * head_dim;
    kv_.assign(static_cast<size_t>(num_layers) * kv_per_layer, 0.0f);

    size_t gdn_per_layer = static_cast<size_t>(gdn_heads) * gdn_dim;
    gdn_.assign(static_cast<size_t>(num_layers) * gdn_per_layer, 0.0f);
}

void KvCache::append(uint32_t layer, int pos, const float* k, const float* v) {
    if (pos < 0 || static_cast<uint32_t>(pos) >= max_seq_) {
        throw std::runtime_error("kv_cache: position out of range");
    }
    size_t layer_off = static_cast<size_t>(layer) * max_seq_ * 2 * kv_heads_ * head_dim_;
    size_t pos_off = layer_off + static_cast<size_t>(pos) * 2 * kv_heads_ * head_dim_;
    if (dtype_ == KvDtype::FP16) {
        std::memcpy(kv_.data() + pos_off, k, kv_heads_ * head_dim_ * sizeof(float));
        std::memcpy(kv_.data() + pos_off + kv_heads_ * head_dim_, v,
                    kv_heads_ * head_dim_ * sizeof(float));
    } else if (dtype_ == KvDtype::RK8V4) {
        for (uint32_t h = 0; h < kv_heads_; ++h) {
            Rk8v4Row q = quant_rk8v4_row(k + h * head_dim_, v + h * head_dim_, head_dim_);
            dequant_rk8v4_row(q, kv_.data() + pos_off + h * head_dim_,
                              kv_.data() + pos_off + (kv_heads_ + h) * head_dim_, head_dim_);
        }
    } else {
        // INT8 (and edge rows for SealKV)
        for (uint32_t h = 0; h < kv_heads_; ++h) {
            QuantRowI8 qk = quant_row_i8(k + h * head_dim_, head_dim_);
            QuantRowI8 qv = quant_row_i8(v + h * head_dim_, head_dim_);
            dequant_row_i8(qk, kv_.data() + pos_off + h * head_dim_);
            dequant_row_i8(qv, kv_.data() + pos_off + (kv_heads_ + h) * head_dim_);
        }
    }
}

const float* KvCache::k_ptr(uint32_t layer, int /*seq_len*/) const {
    size_t layer_off = static_cast<size_t>(layer) * max_seq_ * 2 * kv_heads_ * head_dim_;
    return kv_.data() + layer_off;
}

const float* KvCache::v_ptr(uint32_t layer, int /*seq_len*/) const {
    size_t layer_off = static_cast<size_t>(layer) * max_seq_ * 2 * kv_heads_ * head_dim_;
    return kv_.data() + layer_off + kv_heads_ * head_dim_;
}

float* KvCache::gdn_state(uint32_t layer) {
    size_t off = static_cast<size_t>(layer) * gdn_heads_ * gdn_dim_;
    return gdn_.data() + off;
}

const float* KvCache::gdn_state(uint32_t layer) const {
    size_t off = static_cast<size_t>(layer) * gdn_heads_ * gdn_dim_;
    return gdn_.data() + off;
}

void KvCache::gdn_reset(uint32_t layer) {
    size_t off = static_cast<size_t>(layer) * gdn_heads_ * gdn_dim_;
    std::fill(gdn_.begin() + off, gdn_.begin() + off + gdn_heads_ * gdn_dim_, 0.0f);
}

void KvCache::reset() {
    seq_len_ = 0;
    std::fill(gdn_.begin(), gdn_.end(), 0.0f);
}

}  // namespace proto::runtime
