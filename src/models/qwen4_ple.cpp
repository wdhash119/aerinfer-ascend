#include "proto/models/qwen4_forward.h"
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
// PLE: n-gram per-layer embedding inject
// ===========================================================================

std::vector<uint64_t> Qwen4Forward::ngram_rows_for(const std::vector<int>& ids,
                                                    const std::vector<int>& prev_context) const {
    const auto& c = weights_.config();
    const NgramConstants k = derive_ngram_constants(
        c.vocab_size, c.ple_ngram_size, c.ple_heads_per_ngram, 0 /* ple_layer_index */,
        c.ple_vocab_base, c.ple_vocab_divisible, c.ple_ngram_seed);
    const uint32_t order = k.order;
    const uint32_t hpo = k.heads_per_order;
    const uint32_t heads = k.heads();
    const int eos = static_cast<int>(c.ple_eos_token_id);

    std::vector<uint64_t> rows(ids.size() * heads);
    // n-gram context: prev[0] is the MOST RECENT token (matching the rolling
    // update below), prev_context is in sequence order (oldest first).
    std::vector<int32_t> prev(order - 1, eos);
    if (!prev_context.empty()) {
        const size_t take = std::min(prev_context.size(), prev.size());
        for (size_t i = 0; i < take; ++i) {
            prev[i] = prev_context[take - 1 - i];
        }
    }
    std::vector<int32_t> window(order, 0);
    for (size_t t = 0; t < ids.size(); ++t) {
        const int32_t token = ids[t];
        window[0] = token;
        bool cut = false;
        for (uint32_t s = 1; s < order; ++s) {
            const int32_t p = prev[s - 1];
            window[s] = cut ? eos : p;
            cut = cut || (p == eos);
        }
        uint64_t mixed = static_cast<uint64_t>(window[0]) * k.multipliers[0];
        for (uint32_t ord = 2; ord <= order; ++ord) {
            mixed ^= static_cast<uint64_t>(window[ord - 1]) * k.multipliers[ord - 1];
            for (uint32_t slot = 0; slot < hpo; ++slot) {
                const uint32_t head = (ord - 2) * hpo + slot;
                rows[t * heads + head] =
                    mixed % k.head_vocab[head] + k.head_offset[head];
            }
        }
        for (uint32_t s = order - 1; s > 1; --s) prev[s - 1] = prev[s - 2];
        prev[0] = window[0];
    }
    return rows;
}

void Qwen4Forward::ple_inject(uint32_t L, float* stack, int T, const std::vector<uint64_t>& rows) {
    // PLE conv history is owned by the GDN layer that carries this PLE layer
    // (see gdn_layer_index) so that incremental steps can continue it across
    // calls. Reset together with all state in reset().
    const int gidx = gdn_layer_index(L);
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int S = static_cast<int>(c.hc_count);
    const int W = S * H;
    const int width = static_cast<int>(c.ple_row_width);
    const int heads = static_cast<int>((c.ple_ngram_size - 1) * c.ple_heads_per_ngram);
    const int taps = static_cast<int>(c.ple_conv_kernel);
    const int dilation = static_cast<int>(c.ple_ngram_size);
    const float eps = c.rms_norm_eps;

    const TensorView* table = tv("per_layer_token_embd.weight");
    std::vector<float> emb(static_cast<size_t>(T) * H);
    std::vector<float> tmp(static_cast<size_t>(width));
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            table->row_f32_into(static_cast<int64_t>(rows[static_cast<size_t>(t) * heads + h]),
                                tmp.data());
            std::memcpy(emb.data() + static_cast<size_t>(t) * H + static_cast<size_t>(h) * width,
                        tmp.data(), sizeof(float) * static_cast<size_t>(width));
        }
    }

    std::vector<float> key(static_cast<size_t>(T) * W);
    std::vector<float> val(static_cast<size_t>(T) * H);
    {
        std::vector<float> scr;
        matmul_w(*tv(Qwen4Weights::layer_name(L, "ple_key.weight")), 0, static_cast<size_t>(W),
                 emb.data(), key.data(), T, scr);
        matmul_w(*tv(Qwen4Weights::layer_name(L, "ple_value.weight")), 0,
                 static_cast<size_t>(H), emb.data(), val.data(), T, scr);
    }
    if (dbg_on()) {
        uint64_t mxr = 0;
        for (auto r : rows) mxr = std::max<uint64_t>(mxr, r);
        std::fprintf(stderr, "  ple_table rows=%llu max_row_id=%llu\n",
                     (unsigned long long)table->info().nrows(), (unsigned long long)mxr);
        dbg_stats("ple_emb", emb.data(), emb.size());
        dbg_stats("ple_key", key.data(), key.size());
        dbg_stats("ple_val", val.data(), val.size());
    }

    const std::vector<float>& nk = small_weight(Qwen4Weights::layer_name(L, "ple_norm_key.weight"));
    const std::vector<float>& nq = small_weight(Qwen4Weights::layer_name(L, "ple_norm_query.weight"));
    const std::vector<float>& nc = small_weight(Qwen4Weights::layer_name(L, "ple_norm_conv.weight"));
    const std::vector<float>& cw = small_weight(Qwen4Weights::layer_name(L, "ple_conv1d.weight"));

    const int hist_len = (taps - 1) * dilation;
    std::vector<float>& hist = ple_conv_[gidx];
    std::vector<float> Kp(W), Qn(W), G(W), N(W);
    std::vector<float> sval(S);

    for (int t = 0; t < T; ++t) {
        float* st = stack + static_cast<size_t>(t) * W;
        // k = groupnorm(key, norm_key); q = groupnorm(stack, norm_query)
        for (int s = 0; s < S; ++s) {
            const float* ksrc = key.data() + static_cast<size_t>(t) * W + static_cast<size_t>(s) * H;
            const float* qsrc = st + static_cast<size_t>(s) * H;
            float kss = 0, qss = 0;
            for (int d = 0; d < H; ++d) {
                kss += ksrc[d] * ksrc[d];
                qss += qsrc[d] * qsrc[d];
            }
            const float kinv = 1.0f / std::sqrt(kss / static_cast<float>(H) + eps);
            const float qinv = 1.0f / std::sqrt(qss / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) {
                Kp[static_cast<size_t>(s) * H + d] = ksrc[d] * kinv * nk[static_cast<size_t>(s) * H + d];
                Qn[static_cast<size_t>(s) * H + d] = qsrc[d] * qinv * nq[static_cast<size_t>(s) * H + d];
            }
        }
        // s[c] = sum_d k[c, d] q[c, d] / sqrt(H);  s' = sign(s) sqrt(max(|s|, 1e-6))
        for (int s = 0; s < S; ++s) {
            const float* kp = Kp.data() + static_cast<size_t>(s) * H;
            const float* qp = Qn.data() + static_cast<size_t>(s) * H;
            const float sd = dot_f(kp, qp, H) / std::sqrt(static_cast<float>(H));
            const float mag = std::sqrt(std::max(std::fabs(sd), 1e-6f));
            sval[s] = (sd >= 0.0f ? 1.0f : -1.0f) * mag;
        }
        const float* vrow = val.data() + static_cast<size_t>(t) * H;
        for (int s = 0; s < S; ++s) {
            const float gs = sigmoid_f(sval[s]);
            for (int d = 0; d < H; ++d) {
                G[static_cast<size_t>(s) * H + d] = gs * vrow[d];
            }
        }
        if (dbg_on() && t == 0) {
            dbg_stats("ple_Kp", Kp.data(), Kp.size());
            dbg_stats("ple_Qn", Qn.data(), Qn.size());
            dbg_stats("ple_G", G.data(), G.size());
            std::fprintf(stderr, "  ple sval: %.4g %.4g %.4g %.4g\n", sval[0], sval[1], sval[2], sval[3]);
        }
        // N = groupnorm(G, norm_conv)
        for (int s = 0; s < S; ++s) {
            const float* gsrc = G.data() + static_cast<size_t>(s) * H;
            float ss = 0;
            for (int d = 0; d < H; ++d) ss += gsrc[d] * gsrc[d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) {
                N[static_cast<size_t>(s) * H + d] =
                    gsrc[d] * inv * nc[static_cast<size_t>(s) * H + d];
            }
        }
        // conv[c] = silu(sum_j w[c, j] * N[t - dilation * (taps - 1 - j)])
        // positions for j=0..taps-2 come from hist slots 3*j; j=taps-1 is current N.
        for (int ch = 0; ch < W; ++ch) {
            const float* w = cw.data() + static_cast<size_t>(ch) * taps;
            float acc = w[taps - 1] * N[ch];
            for (int j = 0; j < taps - 1; ++j) {
                const int slot = j * dilation;
                acc += w[j] * hist[static_cast<size_t>(slot) * W + ch];
            }
            st[ch] += G[ch] + silu_f(acc);
        }
        // Shift history: keep the last (taps-1)*dilation positions of N.
        std::memmove(hist.data(), hist.data() + W, sizeof(float) * static_cast<size_t>(hist_len - 1) * W);
        std::memcpy(hist.data() + static_cast<size_t>(hist_len - 1) * W, N.data(),
                    sizeof(float) * static_cast<size_t>(W));
        // Speculative-verify checkpoint: PLE conv history after token t.
        if (verify_recording_) record_ple_state(static_cast<size_t>(gidx), t);
    }
}


}  // namespace proto::models
