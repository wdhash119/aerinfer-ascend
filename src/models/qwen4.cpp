// proto/models/qwen4.cpp — Qwen4 config parsing + weight loading.
#include "proto/models/qwen4.h"

#include <cmath>
#include <stdexcept>

namespace proto::models {

namespace {

// Read a qwen4exp.* KV with fallback to qwen4_moe_text-style names.
int64_t kv_any(const artifact::GgufFile& f, const std::string& key, int64_t def = 0) {
    if (const Json* v = f.kv(key)) {
        if (v->is_number()) return static_cast<int64_t>(v->as_number());
    }
    return def;
}

double kvf_any(const artifact::GgufFile& f, const std::string& key, double def = 0) {
    if (const Json* v = f.kv(key)) {
        if (v->is_number()) return v->as_number();
    }
    return def;
}

std::vector<uint32_t> kv_u32_array(const artifact::GgufFile& f, const std::string& key) {
    std::vector<uint32_t> out;
    const Json* v = f.kv(key);
    if (v && v->is_array()) {
        for (const auto& e : v->as_array()) {
            if (e.is_number()) out.push_back(e.as_int());
        }
    }
    return out;
}

std::vector<std::string> kv_str_array(const artifact::GgufFile& f, const std::string& key) {
    std::vector<std::string> out;
    const Json* v = f.kv(key);
    if (v && v->is_array()) {
        for (const auto& e : v->as_array()) {
            if (e.is_string()) out.push_back(e.as_string());
        }
    }
    return out;
}

std::vector<bool> kv_bool_array(const artifact::GgufFile& f, const std::string& key) {
    std::vector<bool> out;
    const Json* v = f.kv(key);
    if (v && v->is_array()) {
        for (const auto& e : v->as_array()) {
            if (e.is_bool()) out.push_back(e.as_bool());
            else if (e.is_number()) out.push_back(e.as_number() != 0.0);
        }
    }
    return out;
}

}  // namespace

void Qwen4Weights::load(const std::string& gguf_path) {
    file_.open(gguf_path);
    parse_config();
    build_views();
}

void Qwen4Weights::parse_config() {
    auto& f = file_;
    auto& c = config_;

    // Architecture check
    std::string arch = f.kv_string("general.architecture");
    if (arch != "qwen4exp" && arch != "qwen4" && arch != "qwen4_moe") {
        LOG_WARN("unexpected architecture: " + arch + " (expected qwen4exp/qwen4)");
    }

    c.hidden_size = static_cast<uint32_t>(kv_any(f, "qwen4exp.embedding_length"));
    c.num_hidden_layers = static_cast<uint32_t>(kv_any(f, "qwen4exp.block_count"));
    c.max_position_embeddings = static_cast<uint32_t>(kv_any(f, "qwen4exp.context_length"));
    c.tie_word_embeddings = f.kv_bool("qwen4exp.tie_word_embeddings", false);

    // vocab_size: not always a KV; infer from token_embd.weight shape [hidden, vocab].
    c.vocab_size = static_cast<uint32_t>(kv_any(f, "qwen4exp.vocab_size"));
    if (c.vocab_size == 0) {
        if (const auto* t = f.tensor("token_embd.weight")) {
            if (t->shape.size() >= 2) c.vocab_size = static_cast<uint32_t>(t->shape[1]);
        }
    }
    if (c.vocab_size == 0) {
        // Fallback: count tokenizer tokens.
        c.vocab_size = static_cast<uint32_t>(f.kv_array("tokenizer.ggml.tokens").size());
    }

    // Attention
    c.num_attention_heads = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.head_count"));
    c.num_key_value_heads = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.head_count_kv"));
    c.head_dim = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.key_length"));
    c.key_head_dim = c.head_dim;
    c.rms_norm_eps = static_cast<float>(kvf_any(f, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));

    // GDN. GGUF keys: ssm.group_count = number of key heads (16);
    // ssm.state_size = per-head dim (128); ssm.inner_size = total value dim
    // (= num_value_heads * value_head_dim = 32*128 = 4096).
    c.linear_num_key_heads = static_cast<uint32_t>(kv_any(f, "qwen4exp.ssm.group_count", 16));
    c.linear_key_head_dim = static_cast<uint32_t>(kv_any(f, "qwen4exp.ssm.state_size", 128));
    c.linear_value_head_dim = c.linear_key_head_dim;
    {
        uint32_t inner = static_cast<uint32_t>(kv_any(f, "qwen4exp.ssm.inner_size", 4096));
        uint32_t vh = (c.linear_value_head_dim > 0) ? (inner / c.linear_value_head_dim) : 32;
        c.linear_num_value_heads = (vh > 0) ? vh : 32;
    }
    c.linear_conv_kernel_dim = static_cast<uint32_t>(kv_any(f, "qwen4exp.ssm.conv_kernel", 4));

    // MoE
    c.num_experts = static_cast<uint32_t>(kv_any(f, "qwen4exp.expert_count", 0));
    c.num_experts_per_tok = static_cast<uint32_t>(kv_any(f, "qwen4exp.expert_used_count", 8));
    c.moe_intermediate_size = static_cast<uint32_t>(kv_any(f, "qwen4exp.expert_feed_forward_length", 512));
    c.shared_expert_intermediate_size = static_cast<uint32_t>(
        kv_any(f, "qwen4exp.expert_shared_feed_forward_length", 0));

    // Hyper-connection
    c.hc_count = static_cast<uint32_t>(kv_any(f, "qwen4exp.hyper_connection.count", 4));
    c.hc_lowrank = static_cast<uint32_t>(kv_any(f, "qwen4exp.hyper_connection.low_rank", 256));

    // RoPE
    c.rope_theta = static_cast<float>(kvf_any(f, "qwen4exp.rope.freq_base", 1e7));
    c.rope_dim = static_cast<uint32_t>(kv_any(f, "qwen4exp.rope.dimension_count", 0));
    c.mrope_section = kv_u32_array(f, "qwen4exp.rope.dimension_sections");

    // Layer pattern
    c.full_attention_interval = static_cast<uint32_t>(kv_any(f, "qwen4exp.full_attention_interval", 4));
    c.recurrent_layers = kv_bool_array(f, "qwen4exp.attention.recurrent_layers");
    c.layer_types = kv_str_array(f, "qwen4exp.attention.recurrent_layers");

    // Text layers vs MTP block: the last block is the MTP (nextn) block when its
    // tensors are present (`blk.N.eh_proj.weight` / `blk.N.nextn.*`).
    c.text_layers = c.num_hidden_layers;
    if (c.num_hidden_layers > 1) {
        const uint32_t last = c.num_hidden_layers - 1;
        const std::string p = "blk." + std::to_string(last) + ".";
        if (f.tensor(p + "eh_proj.weight") || f.tensor(p + "nextn.eh_proj.weight")) {
            c.text_layers = last;
        }
    }

    // PLE (n-gram per-layer embedding)
    c.ple_layer_ids = kv_u32_array(f, "qwen4exp.ple.layers");
    c.ple_row_width = static_cast<uint32_t>(kv_any(f, "qwen4exp.embedding_length_per_layer_input", 0));
    c.ple_ngram_size = static_cast<uint32_t>(kv_any(f, "qwen4exp.ple.ngram_size", 0));
    c.ple_heads_per_ngram = static_cast<uint32_t>(kv_any(f, "qwen4exp.ple.heads_per_ngram", 0));
    c.ple_conv_kernel = static_cast<uint32_t>(kv_any(f, "qwen4exp.ple.conv_kernel", 0));
    c.ple_eos_token_id = static_cast<uint32_t>(kv_any(f, "qwen4exp.ple.eos_token_id", 0));
    c.ple_embed_dim = c.ple_row_width * (c.ple_ngram_size > 1 ? c.ple_ngram_size - 1 : 0) * c.ple_heads_per_ngram;
    c.ple_vocab_base = 10000000;
    c.ple_vocab_divisible = 512;
    c.ple_ngram_seed = 1234;

    // Indexer
    c.indexer_n_heads = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.indexer.head_count", 4));
    c.indexer_head_dim = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.indexer.key_length", 128));
    c.indexer_budget = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.indexer.top_k", 2048));
    c.indexer_compress_ratio = static_cast<uint32_t>(kv_any(f, "qwen4exp.attention.compress_ratios", 4));

    // Special tokens
    c.bos_token_id = static_cast<uint32_t>(kv_any(f, "qwen4exp.ple.eos_token_id", 0));
    c.eos_token_id = static_cast<uint32_t>(kv_any(f, "qwen4exp.ple.eos_token_id", 0));

    // Sanity
    if (c.hidden_size == 0 || c.num_hidden_layers == 0 || c.vocab_size == 0) {
        throw std::runtime_error("qwen4: incomplete config from GGUF");
    }
    LOG_INFO("qwen4 config: layers=" + std::to_string(c.text_layers) +
             " (blocks=" + std::to_string(c.num_hidden_layers) + ")" +
             " hidden=" + std::to_string(c.hidden_size) +
             " vocab=" + std::to_string(c.vocab_size) +
             " experts=" + std::to_string(c.num_experts) +
             " ple_layers=" + std::to_string(c.ple_layer_ids.size()) +
             " arch=" + arch);
}

void Qwen4Weights::build_views() {
    // Build views for all tensors (lazy dequant happens in TensorView).
    for (const auto& t : file_.tensors()) {
        views_[t.name] = file_.tensor_view(t.name);
    }
    LOG_INFO("qwen4: " + std::to_string(views_.size()) + " tensor views built");
}

const TensorView* Qwen4Weights::tensor(const std::string& name) const {
    auto it = views_.find(name);
    return it == views_.end() ? nullptr : &it->second;
}

std::vector<float> Qwen4Weights::to_float(const std::string& name) const {
    auto it = float_cache_.find(name);
    if (it != float_cache_.end()) return it->second;
    const TensorView* tv = tensor(name);
    if (!tv) throw std::runtime_error("qwen4: tensor not found: " + name);
    std::vector<float> out(tv->info().numel());
    if (!out.empty()) {
        size_t rows = tv->info().nrows();
        size_t cols = tv->info().cols();
        for (size_t r = 0; r < rows; ++r) {
            tv->row_f32_into(static_cast<int64_t>(r), out.data() + r * cols);
        }
    }
    const_cast<Qwen4Weights*>(this)->float_cache_[name] = std::move(out);
    return const_cast<Qwen4Weights*>(this)->float_cache_[name];
}

std::vector<float> Qwen4Weights::matrix(const std::string& name) const {
    return to_float(name);
}

}  // namespace proto::models
