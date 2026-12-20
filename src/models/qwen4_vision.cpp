// proto/models/qwen4_vision.cpp — Qwen4 ViT vision encoder (Plan A: CPU, Plan B: Ascend 310P3).
#include "proto/models/qwen4_vision.h"

#include "proto/device/ascend_ops.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef PROTO_HAS_ASCEND
#include <acl/acl.h>
#endif

namespace proto::models {

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline float f16_to_f32(uint16_t h) {
    return device::ascend::f16_bits_to_f32(h);
}

inline uint16_t f32_to_f16(float v) {
    return device::ascend::f32_to_f16_bits(v);
}

inline float gelu_pytorch_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kKappa * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

struct TensorEntry {
    std::string name;
    uint32_t ndim = 0;
    int64_t dims[4] = {0, 0, 0, 0};
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    std::vector<uint16_t> fp16;  // host FP16 copy (always kept for small norms/biases, or full CPU)
    std::vector<float> f32;      // lazy/eager FP32 host copy

    int64_t numel() const {
        int64_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= dims[i];
        return n;
    }
};

void load_q4vf16(const std::string& path,
                 std::unordered_map<std::string, TensorEntry>& out_tensors,
                 std::vector<std::string>& out_order) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("qwen4_vision: failed to open " + path);

    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "Q4VF16\0\0", 8) != 0) {
        throw std::runtime_error("qwen4_vision: bad magic in " + path);
    }
    uint32_t n_tensors = 0, reserved = 0;
    f.read(reinterpret_cast<char*>(&n_tensors), 4);
    f.read(reinterpret_cast<char*>(&reserved), 4);

    out_tensors.clear();
    out_order.clear();
    out_order.reserve(n_tensors);

    for (uint32_t i = 0; i < n_tensors; ++i) {
        TensorEntry t;
        uint32_t name_len = 0;
        f.read(reinterpret_cast<char*>(&name_len), 4);
        t.name.resize(name_len);
        f.read(&t.name[0], name_len);
        f.read(reinterpret_cast<char*>(&t.ndim), 4);
        f.read(reinterpret_cast<char*>(t.dims), 4 * 8);
        f.read(reinterpret_cast<char*>(&t.data_offset), 8);
        f.read(reinterpret_cast<char*>(&t.data_bytes), 8);
        if (!f) throw std::runtime_error("qwen4_vision: truncated header in " + path);
        const std::string prefix = "model.visual.";
        if (t.name.rfind(prefix, 0) == 0) t.name.erase(0, prefix.size());
        out_order.push_back(t.name);
        out_tensors.emplace(t.name, std::move(t));
    }

    for (const auto& name : out_order) {
        auto& t = out_tensors.at(name);
        f.seekg(static_cast<std::streamoff>(t.data_offset), std::ios::beg);
        const size_t n_elems = t.data_bytes / 2u;
        t.fp16.resize(n_elems);
        f.read(reinterpret_cast<char*>(t.fp16.data()), static_cast<std::streamsize>(t.data_bytes));
        if (!f) throw std::runtime_error("qwen4_vision: truncated payload for " + name);
    }
}

void layer_norm_rows(const float* x, const float* w, const float* b, float* y,
                     int rows, int dim, float eps) {
    #pragma omp parallel for schedule(static) if(rows >= 8)
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* yr = y + static_cast<size_t>(r) * dim;
        double sum = 0.0;
        for (int i = 0; i < dim; ++i) sum += xr[i];
        const float mean = static_cast<float>(sum / dim);
        double var = 0.0;
        for (int i = 0; i < dim; ++i) {
            const float d = xr[i] - mean;
            var += static_cast<double>(d) * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
        for (int i = 0; i < dim; ++i) {
            yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
        }
    }
}

void gemm_cpu_nt_f32(const float* x, const float* w_nk, const float* bias, float* y,
                     int M, int K, int N) {
    #pragma omp parallel for schedule(static) if(M * N >= 65536)
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float* ym = y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wn = w_nk + static_cast<size_t>(n) * K;
            float acc = bias ? bias[n] : 0.0f;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                acc += xm[k] * wn[k] + xm[k + 1] * wn[k + 1] +
                       xm[k + 2] * wn[k + 2] + xm[k + 3] * wn[k + 3];
            }
            for (; k < K; ++k) acc += xm[k] * wn[k];
            ym[n] = acc;
        }
    }
}

void build_2d_rope_cos_sin(int grid_h, int grid_w, int merge, int head_dim,
                           std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int num_patches = grid_h * grid_w;
    const int rot_dim = head_dim / 2;   // 36
    const int half_rot = rot_dim / 2;   // 18
    std::vector<float> inv_freq(half_rot);
    for (int k = 0; k < half_rot; ++k) {
        inv_freq[k] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * k) / rot_dim);
    }

    cos_out.resize(static_cast<size_t>(num_patches) * head_dim);
    sin_out.resize(static_cast<size_t>(num_patches) * head_dim);

    const int bh = grid_h / merge;
    const int bw = grid_w / merge;
    int idx = 0;
    for (int gh = 0; gh < bh; ++gh) {
        for (int gw = 0; gw < bw; ++gw) {
            for (int mh = 0; mh < merge; ++mh) {
                for (int mw = 0; mw < merge; ++mw) {
                    const int ph = gh * merge + mh;
                    const int pw = gw * merge + mw;
                    float* c = cos_out.data() + static_cast<size_t>(idx) * head_dim;
                    float* s = sin_out.data() + static_cast<size_t>(idx) * head_dim;
                    for (int k = 0; k < half_rot; ++k) {
                        const float ah = ph * inv_freq[k];
                        const float aw = pw * inv_freq[k];
                        const float ch = std::cos(ah), sh = std::sin(ah);
                        const float cw = std::cos(aw), sw = std::sin(aw);
                        c[k] = ch;
                        s[k] = sh;
                        c[half_rot + k] = cw;
                        s[half_rot + k] = sw;
                        c[rot_dim + k] = ch;
                        s[rot_dim + k] = sh;
                        c[rot_dim + half_rot + k] = cw;
                        s[rot_dim + half_rot + k] = sw;
                    }
                    ++idx;
                }
            }
        }
    }
}

void apply_rope_vision(float* qkv, int num_patches, int num_heads, int head_dim,
                       const float* cos_tbl, const float* sin_tbl) {
    const int H = num_heads * head_dim;
    const int half = head_dim / 2;
    #pragma omp parallel for schedule(static) if(num_patches >= 16)
    for (int p = 0; p < num_patches; ++p) {
        const float* cp = cos_tbl + static_cast<size_t>(p) * head_dim;
        const float* sp = sin_tbl + static_cast<size_t>(p) * head_dim;
        float* row = qkv + static_cast<size_t>(p) * 3 * H;
        for (int h = 0; h < num_heads; ++h) {
            float* q = row + h * head_dim;
            float* k = row + H + h * head_dim;
            for (int d = 0; d < half; ++d) {
                const float q0 = q[d], q1 = q[d + half];
                q[d] = q0 * cp[d] - q1 * sp[d];
                q[d + half] = q1 * cp[d] + q0 * sp[d];
                const float k0 = k[d], k1 = k[d + half];
                k[d] = k0 * cp[d] - k1 * sp[d];
                k[d + half] = k1 * cp[d] + k0 * sp[d];
            }
        }
    }
}

void bidirectional_attention(const float* qkv, float* attn_out,
                             int num_patches, int num_heads, int head_dim) {
    const int H = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    #pragma omp parallel for collapse(2) schedule(static) if(num_patches >= 16)
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < num_patches; ++i) {
            const float* qi = qkv + static_cast<size_t>(i) * 3 * H + h * head_dim;
            std::vector<float> scores(static_cast<size_t>(num_patches));
            float mx = -1e30f;
            for (int j = 0; j < num_patches; ++j) {
                const float* kj = qkv + static_cast<size_t>(j) * 3 * H + H + h * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                const float sc = dot * scale;
                scores[static_cast<size_t>(j)] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int j = 0; j < num_patches; ++j) {
                const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
                scores[static_cast<size_t>(j)] = e;
                sum += e;
            }
            const float inv = 1.0f / sum;
            float* oi = attn_out + static_cast<size_t>(i) * H + h * head_dim;
            for (int d = 0; d < head_dim; ++d) oi[d] = 0.0f;
            for (int j = 0; j < num_patches; ++j) {
                const float w = scores[static_cast<size_t>(j)] * inv;
                const float* vj = qkv + static_cast<size_t>(j) * 3 * H + 2 * H + h * head_dim;
                for (int d = 0; d < head_dim; ++d) oi[d] += w * vj[d];
            }
        }
    }
}

void compute_target_size(int w, int h, int factor, int64_t min_pixels, int64_t max_pixels,
                         int& out_w, int& out_h) {
    if (w <= 0 || h <= 0) {
        out_w = factor;
        out_h = factor;
        return;
    }
    int64_t h_bar = std::max<int64_t>(factor, ((h + factor / 2) / factor) * factor);
    int64_t w_bar = std::max<int64_t>(factor, ((w + factor / 2) / factor) * factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(h * w) / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(h / beta / factor)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(w / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(h * w));
        h_bar = static_cast<int64_t>(std::ceil(h * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(w * beta / factor)) * factor;
    }
    out_w = static_cast<int>(w_bar);
    out_h = static_cast<int>(h_bar);
}

void resize_bilinear_rgb(const uint8_t* src, int sw, int sh,
                         std::vector<float>& dst_chw, int dw, int dh,
                         const float mean[3], const float stdv[3]) {
    dst_chw.resize(static_cast<size_t>(3) * dh * dw);
    const float sx = static_cast<float>(sw) / static_cast<float>(dw);
    const float sy = static_cast<float>(sh) / static_cast<float>(dh);
    #pragma omp parallel for schedule(static) if(dh >= 64)
    for (int y = 0; y < dh; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(sh - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, sh - 1);
        const float wy = fy - y0;
        for (int x = 0; x < dw; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(sw - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, sw - 1);
            const float wx = fx - x0;
            for (int c = 0; c < 3; ++c) {
                const float v00 = src[(static_cast<size_t>(y0) * sw + x0) * 3 + c];
                const float v01 = src[(static_cast<size_t>(y0) * sw + x1) * 3 + c];
                const float v10 = src[(static_cast<size_t>(y1) * sw + x0) * 3 + c];
                const float v11 = src[(static_cast<size_t>(y1) * sw + x1) * 3 + c];
                const float v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) +
                                (v10 * (1.0f - wx) + v11 * wx) * wy;
                const float norm = (v / 255.0f - mean[c]) / stdv[c];
                dst_chw[static_cast<size_t>(c) * dh * dw + static_cast<size_t>(y) * dw + x] = norm;
            }
        }
    }
}

void bilinear_pos_embed(const float* pos_table, int pos_grid, int hidden,
                        int grid_h, int grid_w, int merge,
                        std::vector<float>& out_patches) {
    const int num_patches = grid_h * grid_w;
    out_patches.resize(static_cast<size_t>(num_patches) * hidden);
    const int bh = grid_h / merge;
    const int bw = grid_w / merge;
    int idx = 0;
    for (int gh = 0; gh < bh; ++gh) {
        for (int gw = 0; gw < bw; ++gw) {
            for (int mh = 0; mh < merge; ++mh) {
                for (int mw = 0; mw < merge; ++mw) {
                    const int ph = gh * merge + mh;
                    const int pw = gw * merge + mw;
                    const float fy = (grid_h > 1)
                                         ? (static_cast<float>(ph) * (pos_grid - 1) / (grid_h - 1))
                                         : 0.0f;
                    const float fx = (grid_w > 1)
                                         ? (static_cast<float>(pw) * (pos_grid - 1) / (grid_w - 1))
                                         : 0.0f;
                    const int y0 = std::min(static_cast<int>(std::floor(fy)), pos_grid - 1);
                    const int y1 = std::min(y0 + 1, pos_grid - 1);
                    const int x0 = std::min(static_cast<int>(std::floor(fx)), pos_grid - 1);
                    const int x1 = std::min(x0 + 1, pos_grid - 1);
                    const float wy = fy - y0;
                    const float wx = fx - x0;
                    const float w00 = (1.0f - wy) * (1.0f - wx);
                    const float w01 = (1.0f - wy) * wx;
                    const float w10 = wy * (1.0f - wx);
                    const float w11 = wy * wx;
                    const float* r00 = pos_table + static_cast<size_t>(y0 * pos_grid + x0) * hidden;
                    const float* r01 = pos_table + static_cast<size_t>(y0 * pos_grid + x1) * hidden;
                    const float* r10 = pos_table + static_cast<size_t>(y1 * pos_grid + x0) * hidden;
                    const float* r11 = pos_table + static_cast<size_t>(y1 * pos_grid + x1) * hidden;
                    float* dst = out_patches.data() + static_cast<size_t>(idx) * hidden;
                    for (int d = 0; d < hidden; ++d) {
                        dst[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
                    }
                    ++idx;
                }
            }
        }
    }
}

}  // namespace

VisionBackend parse_vision_backend(const std::string& name) {
    std::string s;
    s.reserve(name.size());
    for (char c : name) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (s.empty() || s == "cpu") return VisionBackend::Cpu;
    if (s == "ascend" || s == "npu" || s == "device") return VisionBackend::Ascend;
    if (s == "auto") return VisionBackend::Auto;
    if (s == "none" || s == "off" || s == "0") return VisionBackend::None;
    throw std::runtime_error("unknown --vision-device: " + name + " (expected cpu|ascend|auto|none)");
}

const char* vision_backend_name(VisionBackend b) {
    switch (b) {
        case VisionBackend::None:   return "none";
        case VisionBackend::Cpu:    return "cpu";
        case VisionBackend::Ascend: return "ascend";
        case VisionBackend::Auto:   return "auto";
    }
    return "unknown";
}

std::vector<uint8_t> decode_base64(const std::string& b64) {
    static const int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=') break;
        const int8_t val = kTable[c];
        if (val < 0) continue;
        buf = (buf << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFF));
        }
    }
    return out;
}

std::vector<uint8_t> load_image_source_bytes(const std::string& src) {
    if (src.rfind("data:", 0) == 0) {
        const size_t comma = src.find(',');
        if (comma == std::string::npos) {
            throw std::runtime_error("qwen4_vision: malformed data URL");
        }
        return decode_base64(src.substr(comma + 1));
    }
    std::string path = src;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    if (path.rfind("http://", 0) == 0 || path.rfind("https://", 0) == 0) {
        throw std::runtime_error("qwen4_vision: remote HTTP(S) image URLs not supported; pass data:image/...;base64,... or a local file path");
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("qwen4_vision: failed to open image file: " + path);
    const std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (sz > 0) f.read(reinterpret_cast<char*>(bytes.data()), sz);
    return bytes;
}

struct Qwen4VisionEncoder::Impl {
    std::unordered_map<std::string, TensorEntry> tensors;
    std::vector<std::string> order;
    bool use_ascend = false;

#ifdef PROTO_HAS_ASCEND
    int dev_id = 0;
    aclrtContext ctx = nullptr;
    aclrtStream stream = nullptr;
    mutable std::mutex dev_mu;
    mutable device::ascend::DevWorkspace ws;
    mutable device::ascend::DevMem x_dev;
    mutable device::ascend::DevMem y_dev;
    mutable std::vector<uint16_t> x_h_buf;
    mutable std::vector<uint16_t> y_h_buf;
    std::unordered_map<std::string, device::ascend::DevMem> w_nz;
    std::unordered_map<std::string, std::pair<int, int>> w_nk;  // (N, K)

    bool init_ascend(int device_id, const Qwen4VisionConfig& cfg) {
        dev_id = device_id;
        // aclInit may already have been called by DeviceQwen4Executor.
        aclError rc = aclrtCreateContext(&ctx, dev_id);
        if (rc != ACL_SUCCESS) {
            rc = aclInit(nullptr);
            if (rc != ACL_SUCCESS && rc != ACL_ERROR_REPEAT_INITIALIZE) {
                LOG_WARN("qwen4_vision: aclInit failed (" + std::to_string(rc) + ")");
                return false;
            }
            rc = aclrtCreateContext(&ctx, dev_id);
            if (rc != ACL_SUCCESS) {
                LOG_WARN("qwen4_vision: aclrtCreateContext(" + std::to_string(dev_id) +
                         ") failed (" + std::to_string(rc) + ")");
                return false;
            }
        }
        rc = aclrtSetCurrentContext(ctx);
        if (rc != ACL_SUCCESS) {
            LOG_WARN("qwen4_vision: aclrtSetCurrentContext failed (" + std::to_string(rc) + ")");
            return false;
        }
        rc = aclrtCreateStream(&stream);
        if (rc != ACL_SUCCESS) {
            LOG_WARN("qwen4_vision: aclrtCreateStream failed (" + std::to_string(rc) + ")");
            return false;
        }

        // Check free HBM before uploading ~852 MiB weights.
        size_t free_bytes = 0, total_bytes = 0;
        if (aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes) == ACL_SUCCESS) {
            const size_t need_bytes = static_cast<size_t>(1100) * 1024 * 1024;  // ~1.1 GiB margin
            if (free_bytes < need_bytes) {
                LOG_WARN("qwen4_vision: insufficient HBM on dev " + std::to_string(dev_id) +
                         " (free=" + std::to_string(free_bytes / (1024 * 1024)) + " MiB, need~" +
                         std::to_string(need_bytes / (1024 * 1024)) + " MiB)");
                return false;
            }
        }

        // Pack all 2D Linear weights [N, K] into FP16 FRACTAL_NZ on device.
        size_t uploaded_bytes = 0;
        std::vector<uint16_t> nz_host;
        for (const auto& name : order) {
            auto& t = tensors.at(name);
            const bool is_linear_w = (t.ndim == 2) &&
                                     (name.find(".weight") != std::string::npos) &&
                                     (name != "pos_embed.weight");
            if (!is_linear_w) continue;
            const int N = static_cast<int>(t.dims[0]);
            const int K = static_cast<int>(t.dims[1]);
            if ((N % 16) != 0 || (K % 16) != 0) continue;

            // Ensure FP32 host copy temporarily for packing.
            if (t.f32.empty()) {
                t.f32.resize(t.fp16.size());
                for (size_t i = 0; i < t.fp16.size(); ++i) t.f32[i] = f16_to_f32(t.fp16[i]);
            }
            const size_t bytes = static_cast<size_t>(N) * K * 2u;
            nz_host.resize(static_cast<size_t>(N) * K);
            device::ascend::pack_fp16_nz_from_nk_f32(t.f32.data(), nz_host.data(), N, K);

            device::ascend::DevMem mem;
            if (!mem.alloc(bytes) || !mem.copy_h2d(nz_host.data(), bytes)) {
                LOG_WARN("qwen4_vision: failed to upload " + name + " (" +
                         std::to_string(bytes / (1024 * 1024)) + " MiB)");
                w_nz.clear();
                w_nk.clear();
                return false;
            }
            uploaded_bytes += bytes;
            w_nz.emplace(name, std::move(mem));
            w_nk.emplace(name, std::make_pair(N, K));
            // Drop host FP32 copy for resident weights to save RAM.
            std::vector<float>().swap(t.f32);
        }
        (void)cfg;
        LOG_INFO("qwen4_vision: Ascend backend ready on dev=" + std::to_string(dev_id) +
                 " (" + std::to_string(w_nz.size()) + " FP16-NZ weights, " +
                 std::to_string(uploaded_bytes / (1024 * 1024)) + " MiB HBM)");
        return true;
    }

    ~Impl() {
        w_nz.clear();
        x_dev.free();
        y_dev.free();
        ws.free();
        if (stream) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
        if (ctx) {
            aclrtDestroyContext(ctx);
            ctx = nullptr;
        }
    }

    bool linear_ascend(const std::string& wname, const float* x, const float* bias, float* y,
                       int M, int K, int N) const {
        auto it = w_nz.find(wname);
        if (it == w_nz.end()) return false;
        std::lock_guard<std::mutex> lk(dev_mu);
        if (aclrtSetCurrentContext(ctx) != ACL_SUCCESS) return false;
        const size_t x_elems = static_cast<size_t>(M) * K;
        const size_t y_elems = static_cast<size_t>(M) * N;
        if (!x_dev.ensure(x_elems * 2u) || !y_dev.ensure(y_elems * 2u)) return false;

        x_h_buf.resize(x_elems);
        y_h_buf.resize(y_elems);
        #pragma omp parallel for schedule(static) if(x_elems >= 65536)
        for (size_t i = 0; i < x_elems; ++i) x_h_buf[i] = f32_to_f16(x[i]);

        if (!x_dev.copy_h2d_async(x_h_buf.data(), x_elems * 2u, stream)) return false;
        if (!device::ascend::op_matmul_fp16_nz(stream, ws, x_dev.ptr(), it->second.ptr(),
                                               y_dev.ptr(), M, K, N)) {
            return false;
        }
        if (!y_dev.copy_d2h_async(y_h_buf.data(), y_elems * 2u, stream)) return false;
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;

        #pragma omp parallel for schedule(static) if(M * N >= 65536)
        for (int m = 0; m < M; ++m) {
            const uint16_t* ym_h = y_h_buf.data() + static_cast<size_t>(m) * N;
            float* ym = y + static_cast<size_t>(m) * N;
            if (bias) {
                for (int n = 0; n < N; ++n) ym[n] = f16_to_f32(ym_h[n]) + bias[n];
            } else {
                for (int n = 0; n < N; ++n) ym[n] = f16_to_f32(ym_h[n]);
            }
        }
        return true;
    }
#else
    ~Impl() = default;
    bool init_ascend(int, const Qwen4VisionConfig&) { return false; }
    bool linear_ascend(const std::string&, const float*, const float*, float*, int, int, int) const {
        return false;
    }
#endif

    const float* get_f32(const std::string& name) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("qwen4_vision: missing tensor " + name);
        }
        auto& t = it->second;
        if (t.f32.empty()) {
            t.f32.resize(t.fp16.size());
            #pragma omp parallel for schedule(static) if(t.fp16.size() >= 65536)
            for (size_t i = 0; i < t.fp16.size(); ++i) t.f32[i] = f16_to_f32(t.fp16[i]);
        }
        return t.f32.data();
    }

    const float* get_f32_const(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("qwen4_vision: missing tensor " + name);
        }
        return it->second.f32.data();
    }

    void ensure_cpu_f32() {
        for (const auto& name : order) {
            auto& t = tensors.at(name);
            if (t.f32.empty()) {
                t.f32.resize(t.fp16.size());
                for (size_t i = 0; i < t.fp16.size(); ++i) t.f32[i] = f16_to_f32(t.fp16[i]);
            }
        }
    }

    void linear(const std::string& wname, const std::string& bname,
                const float* x, float* y, int M, int K, int N) const {
        const float* bias = bname.empty() ? nullptr : get_f32_const(bname);
        if (use_ascend && linear_ascend(wname, x, bias, y, M, K, N)) {
            return;
        }
        const float* w = get_f32_const(wname);
        gemm_cpu_nt_f32(x, w, bias, y, M, K, N);
    }
};

Qwen4VisionEncoder::Qwen4VisionEncoder(const VisionOptions& opts)
    : device_id_(opts.device_id), impl_(std::make_unique<Impl>()) {
    cfg_.max_pixels = opts.max_pixels;
    cfg_.min_pixels = opts.min_pixels;
    if (opts.model_path.empty()) {
        throw std::runtime_error("qwen4_vision: model_path is empty");
    }
    const double t0 = now_ms();
    load_q4vf16(opts.model_path, impl_->tensors, impl_->order);

    // Always materialize small non-linear tensors (biases, norms, pos_embed).
    for (const auto& name : impl_->order) {
        auto& t = impl_->tensors.at(name);
        const bool is_linear_w = (t.ndim == 2) &&
                                 (name.find(".weight") != std::string::npos) &&
                                 (name != "pos_embed.weight");
        if (!is_linear_w) (void)impl_->get_f32(name);
    }

    if (opts.backend == VisionBackend::Ascend || opts.backend == VisionBackend::Auto) {
        if (impl_->init_ascend(opts.device_id, cfg_)) {
            impl_->use_ascend = true;
            active_backend_ = VisionBackend::Ascend;
        } else if (opts.backend == VisionBackend::Ascend) {
            throw std::runtime_error("qwen4_vision: requested --vision-device ascend failed to initialize");
        } else {
            LOG_INFO("qwen4_vision: auto backend falling back to CPU");
            impl_->ensure_cpu_f32();
            impl_->use_ascend = false;
            active_backend_ = VisionBackend::Cpu;
        }
    } else {
        impl_->ensure_cpu_f32();
        impl_->use_ascend = false;
        active_backend_ = VisionBackend::Cpu;
    }

    const double dt = now_ms() - t0;
    LOG_INFO("qwen4_vision: loaded " + std::to_string(impl_->order.size()) +
             " tensors from " + opts.model_path + " (backend=" +
             vision_backend_name(active_backend_) + ", " +
             std::to_string(static_cast<int>(dt)) + " ms)");
}

Qwen4VisionEncoder::~Qwen4VisionEncoder() = default;

size_t Qwen4VisionEncoder::tensor_count() const {
    return impl_ ? impl_->order.size() : 0;
}

VisionOutput Qwen4VisionEncoder::encode_image_source(const std::string& src) const {
    auto bytes = load_image_source_bytes(src);
    return encode_image_bytes(bytes.data(), bytes.size());
}

VisionOutput Qwen4VisionEncoder::encode_image_bytes(const uint8_t* data, size_t size) const {
    if (!data || size == 0) throw std::runtime_error("qwen4_vision: empty image bytes");
    const double t0 = now_ms();

    int sw = 0, sh = 0, comp = 0;
    stbi_uc* rgb = stbi_load_from_memory(data, static_cast<int>(size), &sw, &sh, &comp, 3);
    if (!rgb) throw std::runtime_error(std::string("qwen4_vision: image decode failed: ") + stbi_failure_reason());

    const int P = cfg_.patch_size;
    const int merge = cfg_.spatial_merge_size;
    const int T = cfg_.temporal_patch_size;
    const int factor = P * merge;

    int dw = 0, dh = 0;
    compute_target_size(sw, sh, factor, cfg_.min_pixels, cfg_.max_pixels, dw, dh);
    std::vector<float> chw;
    resize_bilinear_rgb(rgb, sw, sh, chw, dw, dh, cfg_.image_mean, cfg_.image_std);
    stbi_image_free(rgb);

    const int grid_h = dh / P;
    const int grid_w = dw / P;
    const int num_patches = grid_h * grid_w;
    const int num_merged = (grid_h / merge) * (grid_w / merge);
    const int patch_dim = cfg_.in_channels * T * P * P;  // 1536

    // Extract patches in spatial merge block order: [gh_b, gw_b, mh, mw]
    // Each patch vector is ordered [c, t, dy, dx] matching patch_embed.proj.weight [1152, 1536].
    std::vector<float> patches(static_cast<size_t>(num_patches) * patch_dim);
    const int bh = grid_h / merge;
    const int bw = grid_w / merge;
    const int hw = dh * dw;
    #pragma omp parallel for collapse(2) schedule(static) if(num_patches >= 16)
    for (int gh = 0; gh < bh; ++gh) {
        for (int gw = 0; gw < bw; ++gw) {
            for (int mh = 0; mh < merge; ++mh) {
                for (int mw = 0; mw < merge; ++mw) {
                    const int p_idx = ((gh * bw + gw) * merge + mh) * merge + mw;
                    const int ph = gh * merge + mh;
                    const int pw = gw * merge + mw;
                    float* dst = patches.data() + static_cast<size_t>(p_idx) * patch_dim;
                    for (int c = 0; c < 3; ++c) {
                        const float* ch_ptr = chw.data() + static_cast<size_t>(c) * hw;
                        for (int dy = 0; dy < P; ++dy) {
                            const int py = ph * P + dy;
                            const float* row = ch_ptr + static_cast<size_t>(py) * dw + pw * P;
                            for (int dx = 0; dx < P; ++dx) {
                                const float val = row[dx];
                                // Replicate single frame across t=0 and t=1.
                                dst[((c * T + 0) * P + dy) * P + dx] = val;
                                dst[((c * T + 1) * P + dy) * P + dx] = val;
                            }
                        }
                    }
                }
            }
        }
    }

    const double t1 = now_ms();

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int nh = cfg_.num_heads;
    const int hd = cfg_.head_dim;

    // 1. Patch embedding + interpolated positional embedding
    std::vector<float> hidden(static_cast<size_t>(num_patches) * H);
    impl_->linear("patch_embed.proj.weight", "patch_embed.proj.bias",
                  patches.data(), hidden.data(), num_patches, patch_dim, H);

    std::vector<float> pos_emb;
    bilinear_pos_embed(impl_->get_f32_const("pos_embed.weight"), cfg_.pos_grid_size, H,
                       grid_h, grid_w, merge, pos_emb);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += pos_emb[i];

    // 2. 2D RoPE tables
    std::vector<float> rope_cos, rope_sin;
    build_2d_rope_cos_sin(grid_h, grid_w, merge, hd, rope_cos, rope_sin);

    // Scratch buffers
    std::vector<float> norm_buf(static_cast<size_t>(num_patches) * H);
    std::vector<float> qkv(static_cast<size_t>(num_patches) * 3 * H);
    std::vector<float> attn_out(static_cast<size_t>(num_patches) * H);
    std::vector<float> proj_out(static_cast<size_t>(num_patches) * H);
    std::vector<float> ffn_mid(static_cast<size_t>(num_patches) * I);
    std::vector<float> ffn_out(static_cast<size_t>(num_patches) * H);

    // 3. 27 ViT transformer blocks
    for (int l = 0; l < cfg_.depth; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        layer_norm_rows(hidden.data(), impl_->get_f32_const(p + "norm1.weight"),
                        impl_->get_f32_const(p + "norm1.bias"),
                        norm_buf.data(), num_patches, H, cfg_.eps);
        impl_->linear(p + "attn.qkv.weight", p + "attn.qkv.bias",
                      norm_buf.data(), qkv.data(), num_patches, H, 3 * H);
        apply_rope_vision(qkv.data(), num_patches, nh, hd, rope_cos.data(), rope_sin.data());
        bidirectional_attention(qkv.data(), attn_out.data(), num_patches, nh, hd);
        impl_->linear(p + "attn.proj.weight", p + "attn.proj.bias",
                      attn_out.data(), proj_out.data(), num_patches, H, H);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

        layer_norm_rows(hidden.data(), impl_->get_f32_const(p + "norm2.weight"),
                        impl_->get_f32_const(p + "norm2.bias"),
                        norm_buf.data(), num_patches, H, cfg_.eps);
        impl_->linear(p + "mlp.linear_fc1.weight", p + "mlp.linear_fc1.bias",
                      norm_buf.data(), ffn_mid.data(), num_patches, H, I);
        #pragma omp parallel for schedule(static) if(ffn_mid.size() >= 65536)
        for (size_t i = 0; i < ffn_mid.size(); ++i) ffn_mid[i] = gelu_pytorch_tanh(ffn_mid[i]);
        impl_->linear(p + "mlp.linear_fc2.weight", p + "mlp.linear_fc2.bias",
                      ffn_mid.data(), ffn_out.data(), num_patches, I, H);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += ffn_out[i];
    }

    // 4. Patch Merger: norm (1152) -> reshape 2x2 (4608) -> fc1 (4608) -> gelu -> fc2 (2048)
    layer_norm_rows(hidden.data(), impl_->get_f32_const("merger.norm.weight"),
                    impl_->get_f32_const("merger.norm.bias"),
                    norm_buf.data(), num_patches, H, cfg_.eps);
    const int merge_dim = merge * merge * H;  // 4608
    std::vector<float> merged_mid(static_cast<size_t>(num_merged) * merge_dim);
    impl_->linear("merger.linear_fc1.weight", "merger.linear_fc1.bias",
                  norm_buf.data(), merged_mid.data(), num_merged, merge_dim, merge_dim);
    #pragma omp parallel for schedule(static) if(merged_mid.size() >= 65536)
    for (size_t i = 0; i < merged_mid.size(); ++i) merged_mid[i] = gelu_pytorch_tanh(merged_mid[i]);

    VisionOutput out;
    out.num_tokens = num_merged;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.embeds.resize(static_cast<size_t>(num_merged) * cfg_.out_hidden_size);
    impl_->linear("merger.linear_fc2.weight", "merger.linear_fc2.bias",
                  merged_mid.data(), out.embeds.data(),
                  num_merged, merge_dim, cfg_.out_hidden_size);

    const double t2 = now_ms();
    out.preprocess_ms = t1 - t0;
    out.encode_ms = t2 - t1;
    return out;
}

}  // namespace proto::models
