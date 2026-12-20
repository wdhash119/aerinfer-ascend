// tools/gguf_dump.cpp — inspect a GGUF file: KV metadata + tensor table.
#include "proto/artifact/gguf.h"
#include "proto/common.h"

#include <iostream>

using namespace proto;
using namespace proto::artifact;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: gguf_dump <file.gguf> [--tensors] [--kv]\n";
        return 1;
    }
    std::string path = argv[1];
    bool show_tensors = argc < 3 || std::string(argv[2]) == "--tensors" ||
                        std::string(argv[2]) == "--all";
    bool show_kv = argc < 3 || std::string(argv[2]) == "--kv" ||
                   std::string(argv[2]) == "--all";

    try {
        GgufFile f;
        f.open(path);
        std::cout << "file: " << path << "\n";
        std::cout << "version: " << f.kv_int("general.version", 0) << "\n";
        std::cout << "architecture: " << f.kv_string("general.architecture") << "\n";
        std::cout << "tensors: " << f.tensor_count() << "\n";
        std::cout << "data size: " << f.data_size() / (1024.0 * 1024.0) << " MiB\n";

        if (show_kv) {
            std::cout << "\n--- KV metadata ---\n";
            // Print a curated set of keys.
            const char* keys[] = {
                "general.name", "general.architecture",
                "qwen4exp.embedding_length", "qwen4exp.block_count",
                "qwen4exp.vocab_size", "qwen4exp.context_length",
                "qwen4exp.attention.head_count", "qwen4exp.attention.head_count_kv",
                "qwen4exp.attention.key_length", "qwen4exp.attention.value_length",
                "qwen4exp.expert_count", "qwen4exp.expert_used_count",
                "qwen4exp.expert_feed_forward_length",
                "qwen4exp.expert_shared_feed_forward_length",
                "qwen4exp.ssm.group_count", "qwen4exp.ssm.state_size",
                "qwen4exp.ssm.inner_size", "qwen4exp.ssm.conv_kernel",
                "qwen4exp.hyper_connection.count", "qwen4exp.hyper_connection.low_rank",
                "qwen4exp.rope.freq_base", "qwen4exp.rope.dimension_count",
                "qwen4exp.full_attention_interval",
                "qwen4exp.attention.recurrent_layers",
                "qwen4exp.ple.layers",
                "tokenizer.ggml.model", "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                nullptr
            };
            for (int i = 0; keys[i]; ++i) {
                const Json* v = f.kv(keys[i]);
                if (v) {
                    std::string s = v->is_string() ? v->as_string() : v->dump();
                    if (s.size() > 200) s = s.substr(0, 200) + "...";
                    std::cout << keys[i] << " = " << s << "\n";
                }
            }
        }

        if (show_tensors) {
            std::cout << "\n--- tensors (first 40) ---\n";
            size_t n = std::min<size_t>(40, f.tensor_count());
            for (size_t i = 0; i < n; ++i) {
                const auto& t = f.tensors()[i];
                std::cout << t.name << "  [";
                for (size_t d = 0; d < t.shape.size(); ++d) {
                    if (d) std::cout << "x";
                    std::cout << t.shape[d];
                }
                std::cout << "]  type=" << static_cast<int>(t.type)
                          << "  off=" << t.offset << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
