#include "proto/models/qwen4_forward.h"
#include "qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace proto::models {

using namespace detail;

namespace {

// Grow-only per-thread staging for the GDN layer's scratch buffers. The
// original path allocated ~12 vectors per layer per token (proj 48 KiB,
// conv/state temporaries, ...) and zero-initialized every one of them; these
// buffers are fully overwritten before use so one warm allocation per thread
// removes the allocator/page-fault churn from the decode hot path.
struct GdnScratch {
    std::vector<float> proj;
    std::vector<float> a_gate;
    std::vector<float> b_gate;
    std::vector<float> conv_out;
    std::vector<float> qn;
    std::vector<float> kn;
    std::vector<float> o_all;
    std::vector<float> gs;
    std::vector<float> fused;
    std::vector<float> wstage;

    static float* ensure(std::vector<float>& v, size_t n) {
        if (v.size() < n) v.resize(n);
        return v.data();
    }
};

GdnScratch& gdn_scratch() {
    static thread_local GdnScratch s;
    return s;
}

// PROTO_GDN_FUSE_QKVZ=0 restores the separate attn_qkv_gate matmul + CPU
// ssm_beta_alpha dot path.
bool gdn_fuse_qkvz() {
    static const bool on = []() {
        const char* e = std::getenv("PROTO_GDN_FUSE_QKVZ");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
    }();
    return on;
}

}  // namespace

// ===========================================================================
// Gated DeltaNet (GDN) linear-attention layer
// ===========================================================================

void Qwen4Forward::gdn_forward(uint32_t L, const float* x, int T, int pos0, std::vector<float>& y) {
    (void)pos0;  // GDN state is positional-agnostic; the cache is per-layer.
    const int gidx = gdn_layer_index(L);
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int nk = static_cast<int>(c.linear_num_key_heads);    // 16
    const int nv = static_cast<int>(c.linear_num_value_heads);  // 32
    const int dh = static_cast<int>(c.linear_key_head_dim);     // 128
    const int kd = nk * dh;                                     // 2048
    const int vd = nv * dh;                                     // 4096
    const int C = 2 * kd + vd;                                  // 8192
    const int taps = static_cast<int>(c.linear_conv_kernel_dim);
    const int G = nv / nk;                                      // 2
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    const float eps = c.rms_norm_eps;

    // stored_value_head(h) = (h % per_key) * key_heads + h / per_key
    auto stored_head = [&](int h) { return (h % G) * nk + h / G; };

    const int qkvz_out = 2 * kd + 2 * vd;  // 12288
    const int fused_out = qkvz_out + 2 * nv;  // + ssm_beta_alpha rows (b|a)
    GdnScratch& sc = gdn_scratch();
    float* proj = GdnScratch::ensure(sc.proj, static_cast<size_t>(T) * qkvz_out);
    float* a_gate = GdnScratch::ensure(sc.a_gate, static_cast<size_t>(T) * nv);
    float* b_gate = GdnScratch::ensure(sc.b_gate, static_cast<size_t>(T) * nv);

    bool fused_gates = false;
    if (use_device_ && gdn_fuse_qkvz()) {
        // Append the 2*nv ssm_beta_alpha rows to the device-resident
        // attn_qkv_gate projection: one device matmul produces the qkvz
        // projection plus the b/a gate rows (removes the CPU 64-row dot and
        // its OpenMP wake-up from the decode hot path).
        const TensorView* qkvz = tv(Qwen4Weights::layer_name(L, "attn_qkv_gate.weight"));
        const TensorView* ba_tv = tv(Qwen4Weights::layer_name(L, "ssm_beta_alpha.weight"));
        const size_t in = static_cast<size_t>(qkvz->info().cols());
        const std::string key = "gdn_fused_qkvz#" + std::to_string(L) + "#" +
                                std::to_string(fused_out) + "#" + std::to_string(in);
        device::DeviceBuffer* dev = nullptr;
        auto it = weight_cache_.find(key);
        if (it != weight_cache_.end()) {
            dev = it->second.get();
        } else {
            const size_t n = static_cast<size_t>(fused_out) * in;
            float* wbuf = GdnScratch::ensure(sc.wstage, n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long r = 0; r < qkvz_out; ++r) {
                qkvz->row_f32_into(static_cast<int64_t>(r),
                                   wbuf + static_cast<size_t>(r) * in);
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long r = 0; r < 2 * nv; ++r) {
                ba_tv->row_f32_into(static_cast<int64_t>(r),
                                    wbuf + static_cast<size_t>(qkvz_out + r) * in);
            }
            auto up = backend_->upload_f16(wbuf, n);
            if (up) {
                dev = up.get();
                weight_cache_.emplace(key, std::move(up));
            }
        }
        if (dev != nullptr) {
            float* fo = GdnScratch::ensure(sc.fused, static_cast<size_t>(T) * fused_out);
            matmul_dev(*dev, static_cast<size_t>(fused_out), in, x, fo, T);
            for (int t = 0; t < T; ++t) {
                const float* src = fo + static_cast<size_t>(t) * fused_out;
                std::memcpy(proj + static_cast<size_t>(t) * qkvz_out, src,
                            sizeof(float) * static_cast<size_t>(qkvz_out));
                const float* gsrc = src + qkvz_out;
                for (int h = 0; h < nv; ++h) {
                    const int sh = stored_head(h);
                    b_gate[static_cast<size_t>(t) * nv + h] = gsrc[sh];
                    a_gate[static_cast<size_t>(t) * nv + h] = gsrc[nv + sh];
                }
            }
            fused_gates = true;
        }
    }
    if (!fused_gates) {
        {
            const TensorView* qkvz = tv(Qwen4Weights::layer_name(L, "attn_qkv_gate.weight"));
            std::vector<float> scratch;
            matmul_w(*qkvz, 0, static_cast<size_t>(qkvz_out), x, proj, T, scratch);
        }
        // Gates: ssm_beta_alpha rows [0..nv) = b, [nv..2nv) = a (stored head order).
        // Cache the dequantized fp32 matrix once instead of dequantizing 64 rows
        // per layer per token (the small cache returns exactly the same floats as
        // row_f32_into, so the gate values stay bit-identical).
        const std::vector<float>& ba_rows =
            small_weight(Qwen4Weights::layer_name(L, "ssm_beta_alpha.weight"));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < nv; ++h) {
            const int sh = stored_head(h);
            const float* brow = ba_rows.data() + static_cast<size_t>(sh) * H;
            const float* arow = ba_rows.data() + static_cast<size_t>(nv + sh) * H;
            for (int t = 0; t < T; ++t) {
                b_gate[static_cast<size_t>(t) * nv + h] =
                    dot_f(brow, x + static_cast<size_t>(t) * H, H);
            }
            for (int t = 0; t < T; ++t) {
                a_gate[static_cast<size_t>(t) * nv + h] =
                    dot_f(arow, x + static_cast<size_t>(t) * H, H);
            }
        }
    }

    // Conv weights: stored layout [channel][tap].
    const std::vector<float>& convw = small_weight(Qwen4Weights::layer_name(L, "ssm_conv1d.weight"));
    const std::vector<float>& ssm_a = small_weight(Qwen4Weights::layer_name(L, "ssm_a"));
    const std::vector<float>& dt_bias = small_weight(Qwen4Weights::layer_name(L, "ssm_dt.bias"));

    // Conv rolling history: persistent per layer, last `taps-1` inputs per
    // channel (oldest first), [C, hist_n].
    const int hist_n = taps - 1;
    std::vector<float>& conv_hist = gdn_conv_[static_cast<size_t>(gidx)];
    float* conv_out = GdnScratch::ensure(sc.conv_out, static_cast<size_t>(C));
    float* qn = GdnScratch::ensure(sc.qn, static_cast<size_t>(kd));
    float* kn = GdnScratch::ensure(sc.kn, static_cast<size_t>(kd));
    // GDN state: per value head [value_dim=dh rows][key_dim=dh cols], FP32,
    // persistent [nv, dh, dh].
    std::vector<float>& state = gdn_state_[static_cast<size_t>(gidx)];
    float* o_all = GdnScratch::ensure(sc.o_all, static_cast<size_t>(T) * vd);
    float* gs = GdnScratch::ensure(sc.gs, static_cast<size_t>(T) * vd);

    for (int t = 0; t < T; ++t) {
        const float* p = proj + static_cast<size_t>(t) * qkvz_out;
        // Depthwise causal width-`taps` conv + SiLU over all C channels.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int ch = 0; ch < C; ++ch) {
            int stored;
            if (ch < 2 * kd) {
                stored = ch;
            } else {
                const int head = (ch - 2 * kd) / dh;
                const int d = (ch - 2 * kd) % dh;
                stored = 2 * kd + stored_head(head) * dh + d;
            }
            const float* w = convw.data() + static_cast<size_t>(stored) * taps;
            float* hist = conv_hist.data() + static_cast<size_t>(ch) * hist_n;
            const float uv = p[stored];
            float acc = 0;
            for (int j = 0; j < hist_n; ++j) acc += w[j] * hist[j];
            acc += w[hist_n] * uv;
            for (int j = 0; j + 1 < hist_n; ++j) hist[j] = hist[j + 1];
            hist[hist_n - 1] = uv;
            conv_out[ch] = silu_f(acc);
        }
        const float* qc = conv_out;
        const float* kc = conv_out + kd;
        const float* vc = conv_out + 2 * kd;

        // L2-normalise q and k per head: x / sqrt(sum(x^2) + 1e-6).
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (T * nk > 64)
#endif
        for (int h = 0; h < nk; ++h) {
            const float* qh = qc + static_cast<size_t>(h) * dh;
            const float* kh = kc + static_cast<size_t>(h) * dh;
            const float iq = 1.0f / std::sqrt(dot_f(qh, qh, dh) + kGdnQkNormEps);
            const float ik = 1.0f / std::sqrt(dot_f(kh, kh, dh) + kGdnQkNormEps);
            for (int d = 0; d < dh; ++d) {
                qn[static_cast<size_t>(h) * dh + d] = qh[d] * iq;
                kn[static_cast<size_t>(h) * dh + d] = kh[d] * ik;
            }
        }

        // Gated delta rule per value head. Each state row is read once for
        // Sk, updated in place, and its output dot is accumulated in the same
        // pass (the three original passes touched every row three times).
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < nv; ++h) {
            const int qh = h / G;
            const float* qv = qn + static_cast<size_t>(qh) * dh;
            const float* kv = kn + static_cast<size_t>(qh) * dh;
            const float* vv = vc + static_cast<size_t>(h) * dh;
            float* S = state.data() + static_cast<size_t>(h) * dh * dh;

            const int sh = stored_head(h);
            const float g =
                ssm_a[sh] * softplus_f(a_gate[static_cast<size_t>(t) * nv + h] + dt_bias[sh]);
            const float beta = sigmoid_f(b_gate[static_cast<size_t>(t) * nv + h]);
            const float alpha = std::exp(g);
            float* o = o_all + static_cast<size_t>(t) * vd + static_cast<size_t>(h) * dh;
            int i = 0;
            // Four state rows at a time: each row's dot sums stay in the
            // original ascending j order (bit-identical), but four independent
            // accumulators hide the scalar FMA latency chain. Rows are
            // independent in the delta rule so this does not change data flow.
            for (; i + 3 < dh; i += 4) {
                float* r0 = S + static_cast<size_t>(i) * dh;
                float* r1 = r0 + dh;
                float* r2 = r1 + dh;
                float* r3 = r2 + dh;
                float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
                for (int j = 0; j < dh; ++j) {
                    const float kj = kv[j];
                    sk0 += r0[j] * kj;
                    sk1 += r1[j] * kj;
                    sk2 += r2[j] * kj;
                    sk3 += r3[j] * kj;
                }
                const float d0 = beta * (vv[i] - alpha * sk0);
                const float d1 = beta * (vv[i + 1] - alpha * sk1);
                const float d2 = beta * (vv[i + 2] - alpha * sk2);
                const float d3 = beta * (vv[i + 3] - alpha * sk3);
                for (int j = 0; j < dh; ++j) r0[j] = alpha * r0[j] + d0 * kv[j];
                for (int j = 0; j < dh; ++j) r1[j] = alpha * r1[j] + d1 * kv[j];
                for (int j = 0; j < dh; ++j) r2[j] = alpha * r2[j] + d2 * kv[j];
                for (int j = 0; j < dh; ++j) r3[j] = alpha * r3[j] + d3 * kv[j];
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                for (int j = 0; j < dh; ++j) {
                    const float qj = qv[j];
                    o0 += r0[j] * qj;
                    o1 += r1[j] * qj;
                    o2 += r2[j] * qj;
                    o3 += r3[j] * qj;
                }
                o[i] = scale * o0;
                o[i + 1] = scale * o1;
                o[i + 2] = scale * o2;
                o[i + 3] = scale * o3;
            }
            for (; i < dh; ++i) {
                float* Sr = S + static_cast<size_t>(i) * dh;
                float sk = 0.0f;
                for (int j = 0; j < dh; ++j) sk += Sr[j] * kv[j];
                const float di = beta * (vv[i] - alpha * sk);
                for (int j = 0; j < dh; ++j) Sr[j] = alpha * Sr[j] + di * kv[j];
                float od = 0.0f;
                for (int j = 0; j < dh; ++j) od += Sr[j] * qv[j];
                o[i] = scale * od;
            }
        }
        // Speculative-verify checkpoint: recurrent state after token t.
        if (verify_recording_) record_gdn_state(static_cast<size_t>(gidx), t);
    }

    // Gated RMSNorm with the gate `z` (sigmoid for Qwen4-35B-A3B: gdn_gate_silu=false),
    // written straight into stored-value-head column order for the output
    // projection (no separate gated/permute buffers).
    const std::vector<float>& nw = small_weight(Qwen4Weights::layer_name(L, "ssm_norm.weight"));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int th = 0; th < T * nv; ++th) {
        const int t = th / nv;
        const int h = th % nv;
        const float* o = o_all + static_cast<size_t>(t) * vd + static_cast<size_t>(h) * dh;
        const float* p = proj + static_cast<size_t>(t) * qkvz_out;
        const int sh = stored_head(h);
        const float* z = p + static_cast<size_t>(2 * kd + vd) + static_cast<size_t>(sh) * dh;
        float* dst = gs + static_cast<size_t>(t) * vd + static_cast<size_t>(sh) * dh;
        const float inv = 1.0f / std::sqrt(dot_f(o, o, dh) / static_cast<float>(dh) + eps);
        for (int d = 0; d < dh; ++d) {
            dst[d] = o[d] * inv * nw[d] * sigmoid_f(z[d]);
        }
    }

    // Output projection: gs is already in stored-value-head column order.
    const TensorView* sout = tv(Qwen4Weights::layer_name(L, "ssm_out.weight"));
    y.assign(static_cast<size_t>(T) * H, 0.0f);
    std::vector<float> scratch;
    matmul_w(*sout, 0, static_cast<size_t>(H), gs, y.data(), T, scratch);
}


}  // namespace proto::models
