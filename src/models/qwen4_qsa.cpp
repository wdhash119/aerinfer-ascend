#include "proto/models/qwen4_forward.h"
#include "qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace proto::models {

using namespace detail;

namespace {

// Grow-only per-thread staging for the QSA layer buffers. Everything is
// overwritten before use; keeping one warm allocation per thread removes the
// per-layer heap churn/zero-fill from the decode hot path.
struct QsaScratch {
    std::vector<float> qkv_out;
    std::vector<float> fused;
    std::vector<float> Q;
    std::vector<float> Gate;
    std::vector<float> Kn;
    std::vector<float> attn;
    std::vector<float> cos_t;
    std::vector<float> wstage;

    static float* ensure(std::vector<float>& v, size_t n) {
        if (v.size() < n) v.resize(n);
        return v.data();
    }
};

QsaScratch& qsa_scratch() {
    static thread_local QsaScratch s;
    return s;
}

// PROTO_QSA_FUSE_QKV=0 restores the three separate attn_q/k/v device calls.
bool qsa_fuse_qkv() {
    static const bool on = []() {
        const char* e = std::getenv("PROTO_QSA_FUSE_QKV");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();
    return on;
}

}  // namespace

// ===========================================================================
// QSA attention layer (full causal; equivalent to sparse while <= budget)
// ===========================================================================

void Qwen4Forward::qsa_forward(uint32_t L, const float* x, int T, int pos0,
                               std::vector<float>& y) {
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int nq = static_cast<int>(c.num_attention_heads);
    const int nkv = static_cast<int>(c.num_key_value_heads);
    const int hd = static_cast<int>(c.head_dim);
    const int qdim = nq * hd;
    const int kvdim = nkv * hd;
    const int G = nq / nkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float eps = c.rms_norm_eps;

    QsaScratch& sc = qsa_scratch();
    // Combined output layout: rows 0..2*qdim = q+gate (attn_q.weight),
    // next kvdim = attn_k.weight, next kvdim = attn_v.weight.
    const size_t qkv_out = static_cast<size_t>(2 * qdim + 2 * kvdim);
    float* qkv_buf = QsaScratch::ensure(sc.qkv_out, static_cast<size_t>(T) * qkv_out);
    const float* qg_ptr = qkv_buf;                                  // [T, 2*qdim]
    const float* K_ptr = qkv_buf + static_cast<size_t>(T) * 2 * qdim;  // [T, kvdim]
    const float* V_ptr = K_ptr + static_cast<size_t>(T) * kvdim;       // [T, kvdim]

    bool fused_done = false;
    if (use_device_ && qsa_fuse_qkv()) {
        // Concatenate the three device-resident fp16 projections into one
        // [2*qdim + 2*kvdim, H] matrix so decode pays one matmul call instead
        // of three per QSA layer. The dequantized rows are the same fp32
        // values matmul_w would upload, cached per layer in weight_cache_.
        const TensorView* tq = tv(Qwen4Weights::layer_name(L, "attn_q.weight"));
        const TensorView* tk = tv(Qwen4Weights::layer_name(L, "attn_k.weight"));
        const TensorView* tvw = tv(Qwen4Weights::layer_name(L, "attn_v.weight"));
        const size_t in = static_cast<size_t>(tq->info().cols());
        const std::string key = "qsa_fused_qkv#" + std::to_string(L) + "#" +
                                std::to_string(qkv_out) + "#" + std::to_string(in);
        device::DeviceBuffer* dev = nullptr;
        auto it = weight_cache_.find(key);
        if (it != weight_cache_.end()) {
            dev = it->second.get();
        } else {
            const size_t n = qkv_out * in;
            float* wbuf = QsaScratch::ensure(sc.wstage, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long r = 0; r < 2 * qdim; ++r) {
                tq->row_f32_into(static_cast<int64_t>(r),
                                 wbuf + static_cast<size_t>(r) * in);
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long r = 0; r < kvdim; ++r) {
                tk->row_f32_into(static_cast<int64_t>(r),
                                 wbuf + static_cast<size_t>(2 * qdim + r) * in);
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long r = 0; r < kvdim; ++r) {
                tvw->row_f32_into(static_cast<int64_t>(r),
                                  wbuf + static_cast<size_t>(2 * qdim + kvdim + r) * in);
            }
            auto up = backend_->upload_f16(wbuf, n);
            if (up) {
                dev = up.get();
                weight_cache_.emplace(key, std::move(up));
            }
        }
        if (dev != nullptr) {
            // Device output [T, qkv_out] row-major, then scatter into the
            // qg / K / V planes.
            float* fused = QsaScratch::ensure(sc.fused, static_cast<size_t>(T) * qkv_out);
            matmul_dev(*dev, qkv_out, in, x, fused, T);
            for (int t = 0; t < T; ++t) {
                const float* src = fused + static_cast<size_t>(t) * qkv_out;
                std::memcpy(qkv_buf + static_cast<size_t>(t) * 2 * qdim, src,
                            sizeof(float) * static_cast<size_t>(2 * qdim));
                std::memcpy(qkv_buf + static_cast<size_t>(T) * 2 * qdim +
                                static_cast<size_t>(t) * kvdim,
                            src + static_cast<size_t>(2 * qdim),
                            sizeof(float) * static_cast<size_t>(kvdim));
                std::memcpy(qkv_buf + static_cast<size_t>(T) * 2 * qdim +
                                static_cast<size_t>(T) * kvdim +
                                static_cast<size_t>(t) * kvdim,
                            src + static_cast<size_t>(2 * qdim + kvdim),
                            sizeof(float) * static_cast<size_t>(kvdim));
            }
            fused_done = true;
        }
    }
    if (!fused_done) {
        float* qg = qkv_buf;
        float* K = qkv_buf + static_cast<size_t>(T) * 2 * qdim;
        float* V = K + static_cast<size_t>(T) * kvdim;
        std::vector<float> scratch;
        matmul_w(*tv(Qwen4Weights::layer_name(L, "attn_q.weight")), 0,
                 static_cast<size_t>(2 * qdim), x, qg, T, scratch);
        matmul_w(*tv(Qwen4Weights::layer_name(L, "attn_k.weight")), 0,
                 static_cast<size_t>(kvdim), x, K, T, scratch);
        matmul_w(*tv(Qwen4Weights::layer_name(L, "attn_v.weight")), 0,
                 static_cast<size_t>(kvdim), x, V, T, scratch);
    }
    const float* qg = qg_ptr;

    const std::vector<float>& qn = small_weight(Qwen4Weights::layer_name(L, "attn_q_norm.weight"));
    const std::vector<float>& kn = small_weight(Qwen4Weights::layer_name(L, "attn_k_norm.weight"));

    float* Q = QsaScratch::ensure(sc.Q, static_cast<size_t>(T) * qdim);
    float* Gate = QsaScratch::ensure(sc.Gate, static_cast<size_t>(T) * qdim);
    float* Kn = QsaScratch::ensure(sc.Kn, static_cast<size_t>(T) * kvdim);

    // q and gate are interleaved per head in attn_q rows: head h -> query [h*2*hd, +hd),
    // gate [h*2*hd + hd, +hd). The per-row work is tiny; avoid an OpenMP region
    // for short batches (decode T=1 has 32+4 heads).
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T * nq > 128)
#endif
    for (int th = 0; th < T * nq; ++th) {
        const int t = th / nq;
        const int h = th % nq;
        const float* sg = qg + static_cast<size_t>(t) * 2 * qdim;
        float* qd = Q + static_cast<size_t>(t) * qdim;
        float* gd = Gate + static_cast<size_t>(t) * qdim;
        rmsnorm_row(sg + static_cast<size_t>(h) * 2 * hd, qn.data(),
                    qd + static_cast<size_t>(h) * hd, hd, eps);
        std::memcpy(gd + static_cast<size_t>(h) * hd,
                    sg + static_cast<size_t>(h) * 2 * hd + hd, sizeof(float) * hd);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T * nkv > 128)
#endif
    for (int tkh = 0; tkh < T * nkv; ++tkh) {
        const int t = tkh / nkv;
        const int kh = tkh % nkv;
        const float* ksrc = K_ptr + static_cast<size_t>(t) * kvdim;
        float* kdst = Kn + static_cast<size_t>(t) * kvdim;
        rmsnorm_row(ksrc + static_cast<size_t>(kh) * hd, kn.data(),
                    kdst + static_cast<size_t>(kh) * hd, hd, eps);
    }

    // Partial RoPE: rotate-half over the first `rope_dim` dims (64) of each head.
    const int rot = static_cast<int>(c.rope_dim > 0 ? c.rope_dim : (hd / 4));
    const int half = rot / 2;
    const float theta = c.rope_theta;
    float* cos_t = QsaScratch::ensure(sc.cos_t, static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        cos_t[i] = std::pow(theta, -static_cast<float>(2 * i) / static_cast<float>(rot));
    }
    auto apply_rope = [&](float* v, int pos) {
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(pos) * cos_t[i];
            const float cs = std::cos(ang);
            const float sn = std::sin(ang);
            const float a = v[i];
            const float b = v[i + half];
            v[i] = a * cs - b * sn;
            v[i + half] = a * sn + b * cs;
        }
    };
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        float* qd = Q + static_cast<size_t>(t) * qdim;
        float* kd = Kn + static_cast<size_t>(t) * kvdim;
        const int nheads = nq + nkv;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T * (nq + nkv) > 128)
#endif
        for (int hh = 0; hh < nheads; ++hh) {
            if (hh < nq) {
                apply_rope(qd + static_cast<size_t>(hh) * hd, pos);
            } else {
                apply_rope(kd + static_cast<size_t>(hh - nq) * hd, pos);
            }
        }
    }

    // Causal attention per query head. Full causal while the context fits the
    // indexer budget (positions 0..pos0+T-1); K/V are cached per layer across
    // calls: K after RoPE, V raw, at position pos0+t. The cache grows on demand.
    const int kvrow = nkv * hd;
    const size_t need_pos = static_cast<size_t>(pos0 + T);
    if (qsa_k_[L].size() < need_pos * kvrow) {
        size_t cap = std::max<size_t>(need_pos, 64);
        if (cap < static_cast<size_t>(c.max_position_embeddings)) cap = std::min<size_t>(cap * 2, c.max_position_embeddings);
        qsa_k_[L].resize(cap * kvrow, 0.0f);
        qsa_v_[L].resize(cap * kvrow, 0.0f);
    }
    float* kc = qsa_k_[L].data() + static_cast<size_t>(pos0) * kvrow;
    float* vc = qsa_v_[L].data() + static_cast<size_t>(pos0) * kvrow;
    for (int t = 0; t < T; ++t) {
        std::memcpy(kc + static_cast<size_t>(t) * kvrow,
                    Kn + static_cast<size_t>(t) * kvdim, sizeof(float) * kvrow);
        std::memcpy(vc + static_cast<size_t>(t) * kvrow,
                    V_ptr + static_cast<size_t>(t) * kvdim, sizeof(float) * kvrow);
    }

    float* attn = QsaScratch::ensure(sc.attn, static_cast<size_t>(T) * qdim);
    const int slen = pos0 + T;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        // Per-thread grow-only score buffer (oldest at 0).
        thread_local std::vector<float> scores_tl;
        if (scores_tl.size() < static_cast<size_t>(slen)) scores_tl.resize(static_cast<size_t>(slen));
        float* scores = scores_tl.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int th = 0; th < T * nq; ++th) {
            const int t = th / nq;
            const int h = th % nq;
            const int kh = h / G;
            const float* qh = Q + static_cast<size_t>(t) * qdim +
                              static_cast<size_t>(h) * hd;
            const float* kbase = qsa_k_[L].data() + static_cast<size_t>(kh) * hd;
            const float* vbase = qsa_v_[L].data() + static_cast<size_t>(kh) * hd;
            const int spos = pos0 + t;
            for (int s = 0; s <= spos; ++s) {
                const float* ks = kbase + static_cast<size_t>(s) * kvrow;
                scores[s] = dot_f(qh, ks, hd) * scale;
            }
            softmax_inplace(scores, spos + 1);
            float* out = attn + static_cast<size_t>(t) * qdim +
                         static_cast<size_t>(h) * hd;
            for (int d = 0; d < hd; ++d) out[d] = 0.0f;
            for (int s = 0; s <= spos; ++s) {
                const float w = scores[s];
                const float* vs = vbase + static_cast<size_t>(s) * kvrow;
                for (int d = 0; d < hd; ++d) out[d] += w * vs[d];
            }
        }
    }

    // Output gate: attention_out *= sigmoid(gate).
    const size_t attn_n = static_cast<size_t>(T) * qdim;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (attn_n > 512)
#endif
    for (size_t i = 0; i < attn_n; ++i) {
        attn[i] *= sigmoid_f(Gate[i]);
    }

    // Output projection: attn_output [out=H, in=qdim].
    y.assign(static_cast<size_t>(T) * H, 0.0f);
    {
        std::vector<float> scratch;
        matmul_w(*tv(Qwen4Weights::layer_name(L, "attn_output.weight")), 0,
                 static_cast<size_t>(H), attn, y.data(), T, scratch);
    }
}


}  // namespace proto::models
