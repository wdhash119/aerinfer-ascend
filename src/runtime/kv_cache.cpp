// proto/runtime/kv_cache.cpp
#include "proto/runtime/kv_cache.h"
#include <cstring>
#include <stdexcept>

namespace proto::runtime {

void KvCache::init(uint32_t num_layers, uint32_t max_seq, uint32_t kv_heads,
                   uint32_t head_dim, uint32_t gdn_heads, uint32_t gdn_dim) {
    num_layers_ = num_layers;
    max_seq_ = max_seq;
    kv_heads_ = kv_heads;
    head_dim_ = head_dim;
    gdn_heads_ = gdn_heads;
    gdn_dim_ = gdn_dim;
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
    std::memcpy(kv_.data() + pos_off, k, kv_heads_ * head_dim_ * sizeof(float));
    std::memcpy(kv_.data() + pos_off + kv_heads_ * head_dim_, v,
                kv_heads_ * head_dim_ * sizeof(float));
}

const float* KvCache::k_ptr(uint32_t layer, int seq_len) const {
    size_t layer_off = static_cast<size_t>(layer) * max_seq_ * 2 * kv_heads_ * head_dim_;
    return kv_.data() + layer_off;  // K is at offset 0 within each position's [2,...]
}

const float* KvCache::v_ptr(uint32_t layer, int seq_len) const {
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
