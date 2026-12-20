// proto/artifact/quants.h — GGUF quantized block dequantization.
#pragma once

#include "proto/tensor.h"
#include <cstddef>
#include <cstdint>

namespace proto::artifact {

// Dequantize `n` elements of type `t` from `src` into `dst` (float).
// Handles partial trailing blocks. Returns elements written.
size_t dequantize(GgmlType t, const uint8_t* src, float* dst, size_t n);

// Row-wise dequantize helper for a [rows, cols] matrix stored row-major.
void dequantize_matrix(GgmlType t, const uint8_t* src, float* dst,
                       size_t rows, size_t cols);

// Block layout constants (must match ggml).
struct BlockLayout {
    size_t type_size;  // bytes per block
    size_t elem_size;  // elements per block (Q4_K=256 etc.)
};
BlockLayout block_layout(GgmlType t);

// --- Fused quantized-row dot products --------------------------------------
// out[k] = dot(dequant(row_k), x, n) for k in [0, nrows), where each row_k is
// `n` elements of type `t` starting at rows[k]. Lets callers (MoE routed
// experts, router) read packed weights once and accumulate in registers
// instead of materializing a full fp32 row and reading it back.
//
// kExact reproduces row_f32_into + dot_f bit for bit (separate multiply/add
// rounding, ascending accumulation order). kFast uses aarch64 NEON with
// lane-parallel FMA accumulation: block decode produces the same float bits
// as `dequantize`, only the summation order/FMA rounding differs (last bits).
// Types without a specialized kernel fall back to dequantize + kExact dot.
enum class DotMode { kExact, kFast };

void rows_dot_f32(GgmlType t, const uint8_t* const* rows, const float* x, float* out,
                  size_t n, int nrows, DotMode mode);

// Bit-exact explicit multiply-add accumulation, matching dot_f on this build
// (the project does not compile with fast-math and GCC does not contract the
// scalar loop into FMA here; verified bit-identical to row_f32_into+dot_f).
inline float row_dot_f32(GgmlType t, const uint8_t* row, const float* x, size_t n,
                         DotMode mode) {
    const uint8_t* rows[1] = {row};
    float out[1] = {0.0f};
    rows_dot_f32(t, rows, x, out, n, 1, mode);
    return out[0];
}

// --- Multi-vector variant ----------------------------------------------------
// out[k * nx + j] = dot(dequant(row_k), xs + j * n, n) for k in [0, nrows),
// j in [0, nx). The quantized row is decoded once and accumulated against all
// nx vectors, so T tokens share a single weight read. Each (row, vector) pair
// uses exactly the same arithmetic as the single-vector row_dot_f32 of the
// same mode, independent of nx: results are bit-identical for every T, which
// is what makes the hyper-connection read T-invariant. Caller parallelizes
// over rows (do not nest an OpenMP region here).
void rows_dot_multi_x(GgmlType t, const uint8_t* const* rows, const float* xs, float* out,
                      size_t n, int nrows, int nx, DotMode mode);

inline void row_dot_multi_x(GgmlType t, const uint8_t* row, const float* xs, float* out,
                            size_t n, int nx, DotMode mode) {
    const uint8_t* rows[1] = {row};
    rows_dot_multi_x(t, rows, xs, out, n, 1, nx, mode);
}

// --- int16/int24 activation fast path (ARMv8.2 dotprod sdot) ---------------
// Quantized activation vector for the integer kernels:
//   16-bit mode: x[i] ~= q[i] * scale, q in [-32639, 32639],
//                q split exactly into signed int8 limbs q = 256*hi + lo;
//   24-bit mode: q in [-8355711, 8355711], q = 65536*hi + 256*mid + lo
//                (near-fp32 precision, used by the HC Q8_0 projection).
//   sum16[b] = sum of q over elements [16*b, 16*b+16) (K-quant min offsets).
// Kernels keep every sub-block in exact int32 and apply the fp32 block scales
// at sub-block granularity. Per-vector arithmetic is independent of how many
// vectors are processed together, so results are bit-identical for nx=1 and
// nx=T (same T-invariance property as the float multi-x kernels).
struct XQ16 {
    std::vector<int8_t> hi;
    std::vector<int8_t> mid;  // 24-bit mode only (empty in 16-bit mode)
    std::vector<int8_t> lo;
    std::vector<int32_t> sum16;
    float scale = 1.0f;
    int limbs = 2;
    void prepare(const float* x, size_t n);    // 16-bit activation
    void prepare24(const float* x, size_t n);  // 24-bit activation (~1e-7)
};

// True when type/row length has a q16 kernel on this CPU (aarch64 with the
// ARMv8.2 dot-product extension). Callers fall back to the fp32 fused path
// when false.
bool q16_dot_supported(GgmlType t, size_t n);

// out[k] = dot(dequant(row_k), x, n) for k in [0, nrows), using pre-quantized
// x. Must only be called when q16_dot_supported(t, n) is true.
void rows_dot_q16(GgmlType t, const uint8_t* const* rows, const XQ16& x, float* out,
                  size_t n, int nrows);

// out[k * nx + j] = dot(dequant(row_k), xs[j], n); xs must hold nx prepared
// vectors of the same mode. Per-(row, vector) result is bit-identical
// regardless of nx.
void rows_dot_multi_q16(GgmlType t, const uint8_t* const* rows, const XQ16* xs, float* out,
                        size_t n, int nrows, int nx);

// True when rows_dot_fused_supported type has a specialized fused kernel;
// other types still work through the dequantize + reference fallback.
inline bool rows_dot_fused_supported(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_0:
            return true;
        default:
            return false;
    }
}

}  // namespace proto::artifact
