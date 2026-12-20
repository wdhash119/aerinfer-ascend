// proto/models/qwen4.h — Qwen4 model config + tensor set.
#pragma once

#include "proto/common.h"
#include "proto/tensor.h"
#include "proto/artifact/gguf.h"

#include <string>
#include <vector>
#include <unordered_map>

namespace proto::models {

// Qwen4 family config, parsed from GGUF metadata (qwen4exp.* keys, matching
// ninfer-t10's Qwen4ExpForCausalLM / Qwen4MoeForCausalLM).
struct Qwen4Config {
    // Core dims
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings = false;

    // Attention (QSA full-attention layers)
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;          // query/value head dim (256)
    uint32_t key_head_dim = 0;      // key head dim
    float rms_norm_eps = 1e-6f;

    // GDN (linear attention) layers
    uint32_t linear_num_key_heads = 0;
    uint32_t linear_num_value_heads = 0;
    uint32_t linear_key_head_dim = 0;
    uint32_t linear_value_head_dim = 0;
    uint32_t linear_conv_kernel_dim = 0;

    // MoE
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    uint32_t shared_expert_intermediate_size = 0;

    // Hyper-connection
    uint32_t hc_count = 0;
    uint32_t hc_lowrank = 0;

    // RoPE
    float rope_theta = 1e7f;
    uint32_t rope_dim = 0;           // rotary portion of head_dim
    std::vector<uint32_t> mrope_section;

    // Layer pattern
    uint32_t full_attention_interval = 0;  // every Nth layer is full attention
    std::vector<std::string> layer_types;  // per-layer: "linear_attention" | "full_attention"
    std::vector<bool> recurrent_layers;    // per-block: true=GDN, false=QSA (GGUF bool array)
    uint32_t text_layers = 0;              // text transformer layers (excludes MTP block)

    // PLE (n-gram embedding) — optional
    uint32_t ple_embed_dim = 0;
    std::vector<uint32_t> ple_layer_ids;   // 0-based block indices that carry a PLE block
    uint32_t ple_row_width = 0;            // n-gram row width (embedding_length_per_layer_input)
    uint32_t ple_ngram_size = 0;           // n-gram order (3)
    uint32_t ple_heads_per_ngram = 0;      // 8
    uint32_t ple_conv_kernel = 0;          // 4
    uint32_t ple_eos_token_id = 0;
    uint64_t ple_vocab_base = 10000000;
    uint64_t ple_vocab_divisible = 512;
    uint64_t ple_ngram_seed = 1234;

    // Indexer (QSA sparse attention)
    uint32_t indexer_n_heads = 0;
    uint32_t indexer_head_dim = 0;
    uint32_t indexer_budget = 0;
    uint32_t indexer_compress_ratio = 0;

    // Vocabulary / tokenizer
    uint32_t bos_token_id = 0;
    uint32_t eos_token_id = 0;

    // Derived helpers
    bool is_full_attention(uint32_t layer) const {
        if (layer < recurrent_layers.size()) return !recurrent_layers[layer];
        if (!layer_types.empty()) {
            return layer < layer_types.size() && layer_types[layer] == "full_attention";
        }
        return full_attention_interval > 0 && (layer % full_attention_interval == full_attention_interval - 1);
    }
    bool is_ple_layer(uint32_t layer) const {
        for (uint32_t id : ple_layer_ids) if (id == layer) return true;
        return false;
    }
    // True when the FFN blocks are mixture-of-experts (Qwen4 MoE variant).
    bool is_moe() const { return num_experts > 0; }
    uint32_t q_proj_dim() const { return num_attention_heads * head_dim; }
    uint32_t kv_proj_dim() const { return num_key_value_heads * head_dim; }
};

// All model tensors keyed by GGUF name.
class Qwen4Weights {
public:
    // Load from a GGUF file. Throws on missing required tensors.
    void load(const std::string& gguf_path);

    const Qwen4Config& config() const { return config_; }
    const artifact::GgufFile& file() const { return file_; }

    // Tensor access by name (returns nullptr when absent).
    const TensorView* tensor(const std::string& name) const;

    // Dequantize a tensor into an owned float buffer (row-major).
    std::vector<float> to_float(const std::string& name) const;

    // Convenience: 2D matrix as row-major floats [rows, cols].
    std::vector<float> matrix(const std::string& name) const;

    // Layer tensor name helper: blk.{i}.{suffix}
    static std::string layer_name(uint32_t i, const std::string& suffix) {
        return "blk." + std::to_string(i) + "." + suffix;
    }

private:
    Qwen4Config config_;
    artifact::GgufFile file_;
    std::unordered_map<std::string, TensorView> views_;
    std::unordered_map<std::string, std::vector<float>> float_cache_;

    void parse_config();
    void build_views();
};

}  // namespace proto::models
