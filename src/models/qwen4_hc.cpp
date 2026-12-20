#include "proto/models/qwen4_forward.h"
#include "proto/artifact/quants.h"
#include "qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace proto::models {

using namespace detail;

// ===========================================================================
// Hyper-connection
// ===========================================================================

void Qwen4Forward::hc_read(const float* stack, int T, const std::string& prefix,
                           bool combined_down_inject, std::vector<float>& mixed,
                           std::vector<float>* inject) {
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int S = static_cast<int>(c.hc_count);
    const int R = static_cast<int>(c.hc_lowrank);
    const int W = S * H;
    const float eps = c.rms_norm_eps;

    const std::vector<float>& norm = small_weight(prefix + "norm.weight");   // [W]
    const TensorView* up = tv(prefix + "up.weight");                       // [W rows, R cols]
    const TensorView* down_tv = tv(prefix + (combined_down_inject ? "down_inject.weight"
                                                                 : "down.weight"));
    // down_tv: rows 0..R-1 = down (cols = W); when combined, rows R..R+S-1 = inject.

    mixed.assign(static_cast<size_t>(T) * H, 0.0f);
    if (inject) inject->assign(static_cast<size_t>(T) * S, 0.0f);

    std::vector<float> xn(static_cast<size_t>(T) * W);
    // xn[t, c, d] = xs[t, c, d] / sqrt(mean_d + eps) * gain[c * H + d]
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int ts = 0; ts < T * S; ++ts) {
        const int t = ts / S;
        const int s = ts % S;
        rmsnorm_row(stack + static_cast<size_t>(t) * W + static_cast<size_t>(s) * H,
                    norm.data() + static_cast<size_t>(s) * H,
                    xn.data() + static_cast<size_t>(t) * W + static_cast<size_t>(s) * H, H, eps);
    }
    // Hyper-connection read paths:
    //  default          = CPU fused quantized-row projections (R+S down rows
    //                     incl. inject, then W up rows read straight from the
    //                     mmap'd packed weights, fp32 accumulate). One weight
    //                     decode is shared by all T tokens, and each token's
    //                     arithmetic is identical for every T -> deterministic
    //                     (inc-vs-freshfull == 0) and no device calls or
    //                     640 MB fp16 HBM weight cache. Closest to the CPU
    //                     reference anchor. Unsupported tensor types fall
    //                     back to the old device path.
    //  PROTO_HC_DEVICE=1 (= PROTO_HC_LEGACY=1) = old default: per-token n=1
    //                     device projections (bit-stable, matches baseline
    //                     device top-8).
    //  PROTO_HC_BATCH=1 = T-3 opt-in: batched n=T down/up on device + inject
    //                     on CPU fp32 (2 device calls per hc_read; n=T fp16
    //                     rounding drifts 1e-2..0.4, not default).
    static const bool batch_mode = []() {
        const char* e = std::getenv("PROTO_HC_BATCH");
        return e != nullptr && *e != 0 && *e != '0';
    }();
    static const bool force_device = []() {
        const char* a = std::getenv("PROTO_HC_DEVICE");
        const char* b = std::getenv("PROTO_HC_LEGACY");
        const auto on = [](const char* e) { return e != nullptr && *e != 0 && *e != '0'; };
        return on(a) || on(b);
    }();
    // int24/sdot integer fast path for the CPU fused HC read. Default off:
    // the 24-bit Q8_0 kernel (needed to keep the HC logit drift <1e-2) was
    // measured slightly slower than the fp32 fused kernel on this host
    // (PROTO_PROFILE hc_read_attn+ffn 37.2 vs 32.8 ms/tok), while the 16-bit
    // variant drifts top-8 by 0.023. Setting PROTO_HC_INT16=1 opts in;
    // otherwise the fp32 fused kernel runs unchanged.
    static const bool int16 = []() {
        const char* e = std::getenv("PROTO_HC_INT16");
        return e != nullptr && *e != 0 && *e != '0';
    }();
    // CPU reference (use_device_ == false) always keeps the original
    // matmul_tokens path (bit-identical anchor); PROTO_HC_DEVICE overrides
    // PROTO_HC_BATCH.
    const bool try_fused = use_device_ && !force_device && !batch_mode;

    if (try_fused) {
        const GgmlType dt = down_tv->info().type;
        const GgmlType ut = up->info().type;
        const uint8_t* down_raw = weights_.file().tensor_data(down_tv->info());
        const uint8_t* up_raw = weights_.file().tensor_data(up->info());
        const size_t dcols = static_cast<size_t>(down_tv->info().cols());
        const size_t ucols = static_cast<size_t>(up->info().cols());
        const size_t drb = ggml_type_row_bytes(dt, dcols);
        const size_t urb = ggml_type_row_bytes(ut, ucols);
        const bool ok = down_raw != nullptr && up_raw != nullptr && drb != 0 && urb != 0 &&
                        dcols == static_cast<size_t>(W) && ucols == static_cast<size_t>(R) &&
                        artifact::rows_dot_fused_supported(dt) &&
                        artifact::rows_dot_fused_supported(ut);
        if (ok) {
            const bool q16 = int16 && dt == GgmlType::Q8_0 && ut == GgmlType::Q8_0 &&
                             artifact::q16_dot_supported(dt, dcols) &&
                             artifact::q16_dot_supported(ut, ucols);
            std::vector<artifact::XQ16> qxn, qlo;
            if (q16) {
                qxn.resize(static_cast<size_t>(T));
                for (int t = 0; t < T; ++t)
                    qxn[static_cast<size_t>(t)].prepare24(
                        xn.data() + static_cast<size_t>(t) * W, static_cast<size_t>(W));
            }
            const int n_down = R + ((combined_down_inject && inject != nullptr) ? S : 0);
            std::vector<float> lo_raw(static_cast<size_t>(T) * R);
            std::vector<float> inj_raw(static_cast<size_t>(T) * S, 0.0f);
            // down rows 0..R-1 + inject rows R..R+S-1 (same packed weight):
            // each row decoded once for all T tokens.
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<float> tmp(static_cast<size_t>(T));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int r = 0; r < n_down; ++r) {
                    const uint8_t* rp[1] = {down_raw + static_cast<size_t>(r) * drb};
                    if (q16) {
                        artifact::rows_dot_multi_q16(dt, rp, qxn.data(), tmp.data(),
                                                     static_cast<size_t>(W), 1, T);
                    } else {
                        artifact::rows_dot_multi_x(dt, rp, xn.data(), tmp.data(),
                                                   static_cast<size_t>(W), 1, T,
                                                   artifact::DotMode::kFast);
                    }
                    if (r < R) {
                        for (int t = 0; t < T; ++t)
                            lo_raw[static_cast<size_t>(t) * R + r] = tmp[static_cast<size_t>(t)];
                    } else {
                        const int s = r - R;
                        for (int t = 0; t < T; ++t)
                            inj_raw[static_cast<size_t>(t) * S + s] = tmp[static_cast<size_t>(t)];
                    }
                }
            }
            std::vector<float> lo(static_cast<size_t>(T) * R);
            for (size_t i = 0; i < lo.size(); ++i) lo[i] = silu_f(lo_raw[i] / static_cast<float>(S));
            if (q16) {
                qlo.resize(static_cast<size_t>(T));
                for (int t = 0; t < T; ++t)
                    qlo[static_cast<size_t>(t)].prepare24(
                        lo.data() + static_cast<size_t>(t) * R, static_cast<size_t>(R));
            }
            // gate_raw[t, o] = up row o . lo[t], W rows sharing one decode.
            std::vector<float> gate_raw(static_cast<size_t>(T) * W);
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<float> tmp(static_cast<size_t>(T));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int o = 0; o < W; ++o) {
                    const uint8_t* rp[1] = {up_raw + static_cast<size_t>(o) * urb};
                    if (q16) {
                        artifact::rows_dot_multi_q16(ut, rp, qlo.data(), tmp.data(),
                                                     static_cast<size_t>(R), 1, T);
                    } else {
                        artifact::rows_dot_multi_x(ut, rp, lo.data(), tmp.data(),
                                                   static_cast<size_t>(R), 1, T,
                                                   artifact::DotMode::kFast);
                    }
                    for (int t = 0; t < T; ++t)
                        gate_raw[static_cast<size_t>(t) * W + o] = tmp[static_cast<size_t>(t)];
                }
            }
            std::vector<float> gate(static_cast<size_t>(T) * W);
            for (size_t i = 0; i < gate.size(); ++i) gate[i] = sigmoid_f(gate_raw[i]);
            if (inject) {
                for (size_t i = 0; i < inj_raw.size(); ++i) {
                    (*inject)[i] = 2.0f * sigmoid_f(inj_raw[i] / static_cast<float>(S));
                }
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int td = 0; td < T * H; ++td) {
                const int t = td / H;
                const int d = td % H;
                float acc = 0;
                for (int s = 0; s < S; ++s) {
                    acc += gate[static_cast<size_t>(t) * W + static_cast<size_t>(s) * H + d] *
                           xn[static_cast<size_t>(t) * W + static_cast<size_t>(s) * H + d];
                }
                mixed[td] = acc / static_cast<float>(S);
            }
            return;
        }
        // Unsupported tensor type / layout: fall through to the old device
        // path below (legacy is true whenever try_fused is true).
    }
    const bool legacy = !batch_mode || force_device || !use_device_;
    std::vector<float> lo(static_cast<size_t>(T) * R);
    if (legacy) {
        std::vector<float> lo_raw(static_cast<size_t>(T) * R);
        std::vector<float> scratch;
        if (use_device_) {
            for (int t = 0; t < T; ++t) {
                matmul_w(*down_tv, 0, static_cast<size_t>(R),
                         xn.data() + static_cast<size_t>(t) * W,
                         lo_raw.data() + static_cast<size_t>(t) * R, 1, scratch);
            }
        } else {
            matmul_tokens(*down_tv, 0, static_cast<size_t>(R), xn.data(), lo_raw.data(), T, scratch);
        }
        for (size_t i = 0; i < lo.size(); ++i) lo[i] = silu_f(lo_raw[i] / static_cast<float>(S));
        std::vector<float> gate_raw(static_cast<size_t>(T) * W);
        if (use_device_) {
            for (int t = 0; t < T; ++t) {
                matmul_w(*up, 0, static_cast<size_t>(W),
                         lo.data() + static_cast<size_t>(t) * R,
                         gate_raw.data() + static_cast<size_t>(t) * W, 1, scratch);
            }
        } else {
            matmul_tokens(*up, 0, static_cast<size_t>(W), lo.data(), gate_raw.data(), T, scratch);
        }
        std::vector<float> gate(static_cast<size_t>(T) * W);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = sigmoid_f(gate_raw[i]);
        if (inject) {
            std::vector<float> inj_raw(static_cast<size_t>(T) * S);
            if (use_device_) {
                for (int t = 0; t < T; ++t) {
                    matmul_w(*down_tv, static_cast<size_t>(R), static_cast<size_t>(S),
                             xn.data() + static_cast<size_t>(t) * W,
                             inj_raw.data() + static_cast<size_t>(t) * S, 1, scratch);
                }
            } else {
                matmul_tokens(*down_tv, static_cast<size_t>(R), static_cast<size_t>(S), xn.data(),
                              inj_raw.data(), T, scratch);
            }
            for (size_t i = 0; i < inj_raw.size(); ++i) {
                (*inject)[i] = 2.0f * sigmoid_f(inj_raw[i] / static_cast<float>(S));
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int td = 0; td < T * H; ++td) {
            const int t = td / H;
            const int d = td % H;
            float acc = 0;
            for (int s = 0; s < S; ++s) {
                acc += gate[static_cast<size_t>(t) * W + static_cast<size_t>(s) * H + d] *
                       xn[static_cast<size_t>(t) * W + static_cast<size_t>(s) * H + d];
            }
            mixed[td] = acc / static_cast<float>(S);
        }
        return;
    }
    // lo[t, r] = silu((down . xn[t]) / n): one batched T projection over the
    // aligned R=256 down rows (device fp16 path, or local CPU helper).
    // inject[t, s] = 2*sigmoid((inject_row[s] . xn[t]) / n) is computed on CPU
    // fp32 from the 4 cached inject rows: only 4×8192 MACs per token, and it
    // avoids the m=4 / m=260 unaligned device shape which triggers the 310P
    // aclnnMatmul split-K fp16 non-determinism (occasional ±1 ulp, amplified
    // to ~0.4 logit drift across 80 hyper-connection mixes). This keeps the
    // device call count at 2 per hc_read (down + up) for all T tokens.
    {
        std::vector<float> lo_raw(static_cast<size_t>(T) * R);
        std::vector<float> scratch;
        matmul_w(*down_tv, 0, static_cast<size_t>(R), xn.data(), lo_raw.data(), T, scratch);
        for (size_t i = 0; i < lo.size(); ++i) lo[i] = silu_f(lo_raw[i] / static_cast<float>(S));
    }
    if (inject) {
        const std::vector<float>& iw = small_rows(prefix + "down_inject.weight",
                                                  static_cast<size_t>(R), static_cast<size_t>(S));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int ts = 0; ts < T * S; ++ts) {
            const int t = ts / S;
            const int s = ts % S;
            const float* x = xn.data() + static_cast<size_t>(t) * W;
            const float* w = iw.data() + static_cast<size_t>(s) * W;
            (*inject)[static_cast<size_t>(ts)] =
                2.0f * sigmoid_f(dot_f(w, x, static_cast<size_t>(W)) / static_cast<float>(S));
        }
    }
    // gate[t, j] = sigmoid(up . lo[t])
    std::vector<float> gate(static_cast<size_t>(T) * W);
    {
        std::vector<float> gate_raw(static_cast<size_t>(T) * W);
        std::vector<float> scratch;
        matmul_w(*up, 0, static_cast<size_t>(W), lo.data(), gate_raw.data(), T, scratch);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = sigmoid_f(gate_raw[i]);
    }
    // mixed[t, d] = (1 / n) * sum_c gate[t, c * H + d] * xn[t, c, d]
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int td = 0; td < T * H; ++td) {
        const int t = td / H;
        const int d = td % H;
        float acc = 0;
        for (int s = 0; s < S; ++s) {
            acc += gate[static_cast<size_t>(t) * W + static_cast<size_t>(s) * H + d] *
                   xn[static_cast<size_t>(t) * W + static_cast<size_t>(s) * H + d];
        }
        mixed[td] = acc / static_cast<float>(S);
    }
}

void Qwen4Forward::hc_write(float* stack, int T, const float* y, const float* inject) {
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int S = static_cast<int>(c.hc_count);
    const int W = S * H;
    for (int t = 0; t < T; ++t) {
        float* xs = stack + static_cast<size_t>(t) * W;
        const float* yt = y + static_cast<size_t>(t) * H;
        for (int s = 0; s < S; ++s) {
            const float w = inject[static_cast<size_t>(t) * S + s];
            float* dst = xs + static_cast<size_t>(s) * H;
            for (int d = 0; d < H; ++d) dst[d] += yt[d] * w;
        }
    }
}


}  // namespace proto::models
