// proto/models/qwen4_mtp.cpp — Qwen4 (qwen4exp) MTP draft block (blk.<text_layers>).
//
// Mirrors the reference MTP (multi-token prediction) module that ships in the
// same GGUF as block `text_layers` (blk.40 for Qwen4-35B-A3B):
//
//   input cell for position p (pairing the main model's hidden at p with the
//   token id at p+1):
//     emb_n = rmsnorm(Emb(token[p+1]), enorm)
//     e     = fc_embedding * emb_n                     (eh_proj cols 0..H-1)
//     hid_n = rmsnorm(multi_hidden[p], hnorm)          (over hc_count*H)
//     h_s   = fc_hidden * hid_n[s*H:(s+1)*H]           (eh_proj cols H..2H-1)
//     z[p][s] = e + h_s                                (embedding residual per stream)
//   then one full Qwen4 decoder layer (QSA full attention with its own K/V
//   cache and positions, attn/ffn hyper-connections, MoE with shared expert,
//   no PLE), followed by the nextn.hc_head_* hyper-connection read (no inject)
//   that collapses the 4-stream stack into the LM-head input.
//
// The GGUF RMSNorm weights are stored as the effective gain (the reference
// applies (1 + w) to a centred checkpoint weight; the conversion folded the
// +1 in, exactly like every main-model norm that qwen4_forward already uses).
#include "proto/models/qwen4_forward.h"
#include "qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace proto::models {

using namespace detail;

std::string Qwen4Forward::mtp_nextn(uint32_t layer, const std::string& suffix) const {
    return "blk." + std::to_string(layer) + ".nextn." + suffix;
}

void Qwen4Forward::mtp_init() {
    if (mtp_init_done_) return;
    mtp_init_done_ = true;
    mtp_ok_ = false;
    const auto& c = weights_.config();
    if (c.num_hidden_layers <= c.text_layers) return;  // no MTP block in this file
    const uint32_t L = mtp_layer_index();
    const size_t H = static_cast<size_t>(c.hidden_size);

    const TensorView* eh = weights_.tensor(mtp_nextn(L, "eh_proj.weight"));
    if (!eh) eh = weights_.tensor("blk." + std::to_string(L) + ".eh_proj.weight");
    if (!eh) return;
    if (static_cast<size_t>(eh->info().nrows()) != H ||
        static_cast<size_t>(eh->info().cols()) != 2 * H) {
        LOG_WARN("qwen4 mtp: unexpected eh_proj shape, MTP disabled");
        return;
    }
    const std::vector<std::string> required = {
        "enorm.weight", "hnorm.weight", "hc_head_norm.weight", "hc_head_up.weight",
        "hc_head_down.weight",
    };
    for (const auto& suf : required) {
        if (!weights_.tensor(mtp_nextn(L, suf))) {
            LOG_WARN("qwen4 mtp: missing " + mtp_nextn(L, suf) + ", MTP disabled");
            return;
        }
    }
    for (const char* suf : {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                            "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                            "hc_attn_norm.weight", "hc_attn_up.weight",
                            "hc_attn_down_inject.weight", "hc_ffn_norm.weight",
                            "hc_ffn_up.weight", "hc_ffn_down_inject.weight",
                            "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                            "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                            "ffn_down_shexp.weight"}) {
        if (!weights_.tensor(Qwen4Weights::layer_name(L, suf))) {
            LOG_WARN(std::string("qwen4 mtp: missing blk.") + std::to_string(L) + "." + suf +
                     ", MTP disabled");
            return;
        }
    }

    // Split nextn.eh_proj [out=H, in=2H] along the input columns:
    // columns 0..H-1 -> fc_embedding, columns H..2H-1 -> fc_hidden.
    mtp_fc_embedding_.assign(H * H, 0.0f);
    mtp_fc_hidden_.assign(H * H, 0.0f);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> row(2 * H);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long r = 0; r < static_cast<long long>(H); ++r) {
            eh->row_f32_into(r, row.data());
            std::memcpy(mtp_fc_embedding_.data() + static_cast<size_t>(r) * H, row.data(),
                        sizeof(float) * H);
            std::memcpy(mtp_fc_hidden_.data() + static_cast<size_t>(r) * H, row.data() + H,
                        sizeof(float) * H);
        }
    }
    mtp_ok_ = true;
    LOG_INFO("qwen4 mtp: draft block blk." + std::to_string(L) + " enabled");
}

bool Qwen4Forward::mtp_available() const {
    if (!mtp_init_done_) const_cast<Qwen4Forward*>(this)->mtp_init();
    return mtp_ok_;
}

void Qwen4Forward::mtp_reset() {
    if (!mtp_init_done_ || !mtp_ok_) return;
    const uint32_t L = mtp_layer_index();
    if (L < qsa_k_.size()) {
        qsa_k_[L].clear();
        qsa_v_[L].clear();
        qsa_ready_[L] = 0;
    }
}

void Qwen4Forward::mtp_layer(const float* multi_hidden, const int* next_tokens, int T, int pos0,
                             std::vector<float>& sample_hidden, std::vector<float>& multi_out) {
    if (!mtp_available()) throw std::runtime_error("qwen4 mtp: weights unavailable");
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int S = static_cast<int>(c.hc_count);
    const int W = S * H;
    const float eps = c.rms_norm_eps;
    const uint32_t L = mtp_layer_index();

    const std::vector<float>& enorm = small_weight(mtp_nextn(L, "enorm.weight"));
    const std::vector<float>& hnorm = small_weight(mtp_nextn(L, "hnorm.weight"));

    // Hidden branch: rmsnorm over the full 4-stream width then the shared
    // fc_hidden per stream.
    std::vector<float> hn(static_cast<size_t>(T) * W);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; ++t) {
        rmsnorm_row(multi_hidden + static_cast<size_t>(t) * W, hnorm.data(),
                    hn.data() + static_cast<size_t>(t) * W, W, eps);
    }
    std::vector<float> hproj(static_cast<size_t>(T) * S * H);
    matmul_host(mtp_nextn(L, "eh_proj.weight") + "#hid", mtp_fc_hidden_.data(),
                static_cast<size_t>(H), static_cast<size_t>(H), hn.data(), hproj.data(), T * S);

    // Embedding branch: token embedding -> enorm -> fc_embedding.
    const TensorView* emb = tv("token_embd.weight");
    std::vector<float> em(static_cast<size_t>(T) * H);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; ++t) {
        emb->row_f32_into(static_cast<int64_t>(next_tokens[t]),
                          em.data() + static_cast<size_t>(t) * H);
    }
    std::vector<float> en(static_cast<size_t>(T) * H);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < T; ++t) {
        rmsnorm_row(em.data() + static_cast<size_t>(t) * H, enorm.data(),
                    en.data() + static_cast<size_t>(t) * H, H, eps);
    }
    std::vector<float> eproj(static_cast<size_t>(T) * H);
    matmul_host(mtp_nextn(L, "eh_proj.weight") + "#emb", mtp_fc_embedding_.data(),
                static_cast<size_t>(H), static_cast<size_t>(H), en.data(), eproj.data(), T);

    // Fold: z[t][s, d] = hproj[t, s, d] + eproj[t, d] (the embedding residual is
    // added to every hyper-connection stream).
    std::vector<float> stk(static_cast<size_t>(T) * W);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int ts = 0; ts < T * S; ++ts) {
        const int t = ts / S;
        const int s = ts % S;
        const float* hp = hproj.data() + (static_cast<size_t>(t) * S + static_cast<size_t>(s)) * H;
        const float* ep = eproj.data() + static_cast<size_t>(t) * H;
        float* dst = stk.data() + static_cast<size_t>(t) * W + static_cast<size_t>(s) * H;
        for (int d = 0; d < H; ++d) dst[d] = hp[d] + ep[d];
    }

    // One Qwen4 decoder layer (QSA + HC + MoE, no PLE) on the local stack.
    const std::string prefix_attn = "blk." + std::to_string(L) + ".hc_attn_";
    const std::string prefix_ffn = "blk." + std::to_string(L) + ".hc_ffn_";
    std::vector<float> mixed, inject, y, mixed2, inject2;
    hc_read(stk.data(), T, prefix_attn, true, mixed, &inject);
    qsa_forward(L, mixed.data(), T, pos0, y);
    hc_write(stk.data(), T, y.data(), inject.data());

    hc_read(stk.data(), T, prefix_ffn, true, mixed2, &inject2);
    moe_forward(L, mixed2.data(), T, y);
    hc_write(stk.data(), T, y.data(), inject2.data());

    // Final hyper-connection mixer (hc_head_*, no inject) -> LM head input.
    hc_read(stk.data(), T, mtp_nextn(L, "hc_head_"), false, sample_hidden, nullptr);
    multi_out = std::move(stk);
}

}  // namespace proto::models
