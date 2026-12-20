// proto/models/qwen4_vision.h — Qwen4 ViT vision encoder (qwen4_moe_vision).
//
// Loads the exported Q4VF16 binary (qwen4-vision-f16.bin, 333 FP16 tensors)
// and supports two selectable execution backends:
//   * cpu    (Plan A): OpenMP FP32 on host, zero extra Ascend 310P3 HBM usage.
//   * ascend (Plan B): FP16 FRACTAL_NZ weights resident on Ascend 310P3 with
//                      Cube GEMMs (op_matmul_fp16_nz) for patch_embed, qkv,
//                      proj, mlp.fc1/fc2, and merger.fc1/fc2.
//   * auto            : prefers ascend when built with ACL and memory permits,
//                       otherwise falls back to cpu.
//   * none            : disables vision loading.
#pragma once

#include "proto/common.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace proto::models {

enum class VisionBackend {
    None,
    Cpu,
    Ascend,
    Auto,
};

VisionBackend parse_vision_backend(const std::string& name);
const char* vision_backend_name(VisionBackend b);

struct Qwen4VisionConfig {
    int depth = 27;
    int hidden_size = 1152;
    int num_heads = 16;
    int head_dim = 72;
    int intermediate_size = 4304;
    int in_channels = 3;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int spatial_merge_size = 2;
    int out_hidden_size = 2048;
    int num_position_embeddings = 2304;  // 48 * 48
    int pos_grid_size = 48;
    float eps = 1e-6f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    int64_t min_pixels = 65536;    // 256 * 256
    int64_t max_pixels = 1048576;  // capped default (1024*1024) for fast prefill
    int vision_start_token_id = 248053;
    int vision_end_token_id = 248054;
    int image_token_id = 248056;
    int video_token_id = 248057;
};

struct VisionOutput {
    std::vector<float> embeds;  // [num_tokens, out_hidden_size] FP32
    int num_tokens = 0;         // merged visual tokens = (grid_h/2) * (grid_w/2)
    int grid_h = 0;
    int grid_w = 0;
    double preprocess_ms = 0.0;
    double encode_ms = 0.0;
};

struct VisionOptions {
    std::string model_path;  // qwen4-vision-f16.bin
    VisionBackend backend = VisionBackend::Cpu;
    int device_id = 0;       // Ascend NPU device id for Plan B
    int64_t max_pixels = 1048576;
    int64_t min_pixels = 65536;
};

// RFC-4648 base64 decoder (ignores whitespace).
std::vector<uint8_t> decode_base64(const std::string& b64);

// Parse image source string: "data:image/...;base64,...", raw file path,
// or "file://...". Returns raw encoded image bytes (PNG/JPEG/BMP/etc.).
std::vector<uint8_t> load_image_source_bytes(const std::string& src);

class Qwen4VisionEncoder {
public:
    explicit Qwen4VisionEncoder(const VisionOptions& opts);
    ~Qwen4VisionEncoder();
    Qwen4VisionEncoder(const Qwen4VisionEncoder&) = delete;
    Qwen4VisionEncoder& operator=(const Qwen4VisionEncoder&) = delete;

    // Encode raw encoded image bytes (PNG/JPEG/etc.) into merged visual tokens.
    VisionOutput encode_image_bytes(const uint8_t* data, size_t size) const;

    // Convenience wrapper accepting data URL / file path.
    VisionOutput encode_image_source(const std::string& src) const;

    const Qwen4VisionConfig& config() const { return cfg_; }
    VisionBackend active_backend() const { return active_backend_; }
    int device_id() const { return device_id_; }
    size_t tensor_count() const;

private:
    Qwen4VisionConfig cfg_;
    VisionBackend active_backend_ = VisionBackend::Cpu;
    int device_id_ = 0;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace proto::models
