// proto/runtime/kv_cache.h — KV cache + GDN state for Qwen4.
#pragma once

#include "proto/common.h"
#include <vector>
#include <cstdint>

namespace proto::runtime {

// Simple paged-ish KV cache: one contiguous buffer per layer, [max_seq, 2, kv_heads, head_dim].
// GDN state: per-layer recurrent state [num_heads, head_dim] (float).
class KvCache {
public:
    KvCache() = default;

    void init(uint32_t num_layers, uint32_t max_seq, uint32_t kv_heads,
              uint32_t head_dim, uint32_t gdn_heads, uint32_t gdn_dim);

    // Append K/V for a layer at position `pos`.
    void append(uint32_t layer, int pos, const float* k, const float* v);

    // Read cached K/V for attention: returns pointers to [seq_len, head_dim] each.
    const float* k_ptr(uint32_t layer, int seq_len) const;
    const float* v_ptr(uint32_t layer, int seq_len) const;

    // GDN recurrent state access.
    float* gdn_state(uint32_t layer);
    const float* gdn_state(uint32_t layer) const;
    void gdn_reset(uint32_t layer);

    void reset();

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

    // KV: [num_layers][max_seq][2][kv_heads][head_dim]
    std::vector<float> kv_;
    // GDN state: [num_layers][gdn_heads][gdn_dim]
    std::vector<float> gdn_;
};

}  // namespace proto::runtime
