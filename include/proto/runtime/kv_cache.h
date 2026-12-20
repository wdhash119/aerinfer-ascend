// proto/runtime/kv_cache.h — KV cache + GDN state + KV quantization codecs for Qwen4.
#pragma once

#include "proto/common.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace proto::runtime {

// KV cache storage format (--kv-dtype / PROTO_KV_DTYPE).
// Mirrors ninfer's core formats for Qwen4 (head_dim = 256):
//   FP16   : native float16 K & V (1024 B/token/kv_head at D=256)
//   INT8   : symmetric per-row int8 K & V + fp16 scale (~516 B/token/kv_head)
//   RK8V4  : RotorQuant — WHT-rotated int8 K + packed signed int4 group-32 V (~394 B/token/kv_head)
//   SK4V4  : SealKV 64-row pages, 4-bit K / 4-bit V block-mean+residual (~278 B/token/kv_head)
//   SK4V2  : SealKV 64-row pages, 4-bit K / 2-bit V (~214 B/token/kv_head)
//   SK2V2  : SealKV 64-row pages, 2-bit K / 2-bit V (~150 B/token/kv_head)
enum class KvDtype : uint8_t {
    FP16 = 0,
    INT8 = 1,
    RK8V4 = 2,
    SK4V4 = 3,
    SK4V2 = 4,
    SK2V2 = 5,
};

// Parse string (case-insensitive). Accepts "fp16"/"f16", "int8"/"i8"/"q8",
// "rk8v4", "sealkv"/"sk4v4", "sk4v2", "sk2v2". Throws on unknown values.
KvDtype parse_kv_dtype(const std::string& name);
const char* kv_dtype_name(KvDtype dt);
size_t kv_bytes_per_token_kv_head(KvDtype dt, uint32_t head_dim);
bool kv_dtype_is_sealed(KvDtype dt);

// Normalized in-place Sylvester-Hadamard transform (D must be a power of 2).
// Self-inverse: applying twice restores the original vector up to FP32 rounding.
void fwht_inplace(float* x, uint32_t dim);

// Symmetric per-row INT8 quantization / dequantization.
struct QuantRowI8 {
    std::vector<int8_t> codes;
    uint16_t scale_f16 = 0;  // fp16 scale = max(|x|) / 127
};
QuantRowI8 quant_row_i8(const float* x, uint32_t dim);
void dequant_row_i8(const QuantRowI8& q, float* out);

// RotorQuant RK8V4:
//   K: WHT-rotated symmetric INT8 + 1 fp16 scale per row
//   V: packed signed INT4 ([-8, 7], 2 codes/byte) + 1 fp16 scale per 32-dim group
struct Rk8v4Row {
    std::vector<int8_t> k_rot_i8;     // [D]
    uint16_t k_scale_f16 = 0;
    std::vector<uint8_t> v_packed_i4; // [D/2] (low nibble even, high nibble odd, bias +8)
    std::vector<uint16_t> v_scales_f16; // [D/32]
};
Rk8v4Row quant_rk8v4_row(const float* k, const float* v, uint32_t dim);
void dequant_rk8v4_row(const Rk8v4Row& q, float* k_out, float* v_out, uint32_t dim);

// SealKV page codec (64 rows per page, 4 blocks of 16 rows each):
//   - Rotates each row with normalized Sylvester-Hadamard (WHT)
//   - For each block of 16 rows & each dim: extracts block mean quantized to 4-bit + fp16 scale
//   - Stores each row's residual (x_rot - mean) quantized to k_bits / v_bits (4 or 2) + fp16 scale
//   - Edge pages (page 0 and the tail window) stay in rotated INT8 for full precision.
struct SealedPlanePage {
    static constexpr uint32_t kPageRows = 64;
    static constexpr uint32_t kBlockRows = 16;
    static constexpr uint32_t kNumBlocks = kPageRows / kBlockRows;

    uint32_t dim = 0;
    uint8_t bits = 4;  // 4 or 2
    // Block means: 4 blocks * (dim/2 bytes packed 4-bit signed [-8,7], bias +8)
    std::vector<uint8_t> mean_packed_i4;
    std::vector<uint16_t> mean_scales_f16;  // [kNumBlocks]
    // Row residuals: 64 rows * (dim * bits / 8 bytes)
    std::vector<uint8_t> res_packed;
    std::vector<uint16_t> res_scales_f16;   // [kPageRows]
};
SealedPlanePage seal_kv_page(const float* rows_64xd, uint32_t dim, uint8_t bits);
void unseal_kv_page(const SealedPlanePage& page, float* out_64xd);

// Simple KV cache for CPU/reference executor with optional quantization.
// GDN state: per-layer recurrent state [num_heads, head_dim] (float).
class KvCache {
public:
    KvCache() = default;

    void init(uint32_t num_layers, uint32_t max_seq, uint32_t kv_heads,
              uint32_t head_dim, uint32_t gdn_heads, uint32_t gdn_dim,
              KvDtype dtype = KvDtype::FP16);

    // Append K/V for a layer at position `pos`.
    void append(uint32_t layer, int pos, const float* k, const float* v);

    // Read cached K/V for attention: returns pointers to [seq_len, kv_heads, head_dim].
    const float* k_ptr(uint32_t layer, int seq_len) const;
    const float* v_ptr(uint32_t layer, int seq_len) const;

    // GDN recurrent state access.
    float* gdn_state(uint32_t layer);
    const float* gdn_state(uint32_t layer) const;
    void gdn_reset(uint32_t layer);

    void reset();

    KvDtype dtype() const { return dtype_; }
    uint32_t max_seq() const { return max_seq_; }
    uint32_t seq_len() const { return seq_len_; }
    void set_seq_len(int n) { seq_len_ = n; }

private:
    uint32_t num_layers_ = 0;
    uint32_t max_seq_ = 0;
    uint32_t kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t gdn_heads_ = 0;
    uint32_t gdn_dim_ = 0;
    int seq_len_ = 0;
    KvDtype dtype_ = KvDtype::FP16;

    // Working FP32 KV buffer (reflects quantized round-trip when dtype_ != FP16).
    std::vector<float> kv_;
    // GDN state: [num_layers][gdn_heads][gdn_dim]
    std::vector<float> gdn_;
};

}  // namespace proto::runtime
