// proto/models/qwen4_common.h — shared scalar helpers for the Qwen4 op files.
//
// Math / activation primitives and the CPU reference matmul used by the
// per-family operator translation units (qwen4_hc/gdn/qsa/moe/ple.cpp and
// qwen4_forward.cpp). Keep these free of model state; op implementations that
// need weights select them through Qwen4Forward::tv() / matmul_w().
#pragma once

#include "proto/models/qwen4.h"
#include "proto/models/qwen4_forward.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace proto::models {
namespace detail {


constexpr float kGdnQkNormEps = 1e-6f;

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_f(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

inline bool dbg_on() {
    static const bool on = std::getenv("PROTO_FWD_DEBUG") != nullptr;
    return on;
}
inline void dbg_stats(const char* name, const float* p, size_t n) {
    if (!dbg_on()) return;
    float mn = 1e30f, mx = -1e30f;
    int nf = 0;
    for (size_t i = 0; i < n; ++i) {
        const float v = p[i];
        if (!std::isfinite(v)) { ++nf; continue; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    std::fprintf(stderr, "  %-16s min=%.4g max=%.4g nonfinite=%d\n", name, mn, mx, nf);
}

inline void softmax_inplace(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    float s = 0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - m);
        s += x[i];
    }
    const float inv = 1.0f / s;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

inline float dot_f(const float* a, const float* b, size_t n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// y[o] = dot(W.row(row0 + o), x) for o in [0, out), parallel over rows.
inline void matvec_par(const TensorView& w, size_t row0, size_t out, const float* x, float* y) {
    const size_t in = static_cast<size_t>(w.info().cols());
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> buf(in);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t o = 0; o < out; ++o) {
            w.row_f32_into(static_cast<int64_t>(row0 + o), buf.data());
            y[o] = dot_f(buf.data(), x, in);
        }
    }
}

inline void matvec_rows(const TensorView& w, size_t row0, size_t out, const float* x, float* y,
                 std::vector<float>& scratch) {
    (void)scratch;
    matvec_par(w, row0, out, x, y);
}

// Y[t*out + o] = dot(W.row(row0 + o), X[t]) for t in [0, T), o in [0, out), parallel over rows.
inline void matmul_tokens(const TensorView& w, size_t row0, size_t out, const float* X, float* Y, int T,
                   std::vector<float>& scratch) {
    const size_t in = static_cast<size_t>(w.info().cols());
    (void)scratch;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> buf(in);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t o = 0; o < out; ++o) {
            w.row_f32_into(static_cast<int64_t>(row0 + o), buf.data());
            for (int t = 0; t < T; ++t) {
                const float* xt = X + static_cast<size_t>(t) * in;
                Y[static_cast<size_t>(t) * out + o] = dot_f(buf.data(), xt, in);
            }
        }
    }
}

// --- n-gram hash constants (mirrors ninfer's ngram_hash.cpp) ----------------

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    a %= m;
    b %= m;
    if (a < (1ULL << 32U) && b < (1ULL << 32U)) return a * b % m;
    uint64_t result = 0;
    while (b) {
        if (b & 1U) result = result >= m - a ? result - (m - a) : result + a;
        a = a >= m - a ? a - (m - a) : a + a;
        b >>= 1U;
    }
    return result;
}

inline uint64_t pow_mod(uint64_t base, uint64_t exponent, uint64_t m) {
    uint64_t result = 1;
    base %= m;
    while (exponent) {
        if (exponent & 1U) result = mul_mod(result, base, m);
        base = mul_mod(base, base, m);
        exponent >>= 1U;
    }
    return result;
}

inline bool is_prime(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : bases) {
        if (n % p == 0) return n == p;
    }
    uint64_t d = n - 1;
    unsigned s = 0;
    while ((d & 1U) == 0) {
        d >>= 1U;
        ++s;
    }
    for (uint64_t a : bases) {
        uint64_t x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (unsigned r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline uint64_t splitmix64(uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

struct NgramConstants {
    uint32_t order = 0;
    uint32_t heads_per_order = 0;
    std::vector<uint64_t> multipliers;   // per context position, newest first
    std::vector<uint64_t> head_vocab;    // rows of each head
    std::vector<uint64_t> head_offset;   // first table row of each head
    uint64_t rows = 0;

    uint32_t heads() const { return static_cast<uint32_t>(head_vocab.size()); }
};

inline NgramConstants derive_ngram_constants(uint32_t vocab_size, uint32_t order, uint32_t heads_per_order,
                                      uint32_t ple_layer_index, uint64_t vocab_base,
                                      uint64_t divisible_by, uint64_t seed) {
    if (vocab_size == 0 || order < 2 || heads_per_order == 0 || vocab_base < 2 ||
        divisible_by == 0) {
        throw std::runtime_error("ngram hash: invalid specification");
    }
    NgramConstants out;
    out.order = order;
    out.heads_per_order = heads_per_order;

    constexpr uint64_t kMaxLong = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half = (kMaxLong / vocab_size) / 2;
    const uint64_t base_seed = seed + 10007ULL * ple_layer_index;
    for (uint32_t i = 0; i < order; ++i) {
        const uint64_t mixed = splitmix64(base_seed + 0x9E3779B97F4A7C15ULL * (i + 1ULL));
        out.multipliers.push_back(2 * (mixed % half) + 1);
    }
    const uint32_t heads = (order - 1) * heads_per_order;
    const uint64_t skip = static_cast<uint64_t>(ple_layer_index) * heads;
    uint64_t candidate = vocab_base;
    for (uint64_t found = 0; found < skip + heads; ++candidate) {
        if (!is_prime(candidate)) continue;
        if (found++ >= skip) out.head_vocab.push_back(candidate);
    }
    uint64_t offset = 0;
    for (uint64_t vocab : out.head_vocab) {
        out.head_offset.push_back(offset);
        offset += vocab;
    }
    out.rows = (offset + divisible_by - 1) / divisible_by * divisible_by;
    return out;
}

// --- misc helpers -----------------------------------------------------------

// RMSNorm over `n` values with multiplicative gain (stored weight, unit offset).
inline void rmsnorm_row(const float* x, const float* gain, float* out, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * gain[i];
}

}  // namespace detail
}  // namespace proto::models
