// proto/models/qwen4_forward.h — Qwen4 (qwen4exp) text-model forward pass.
#pragma once

#include "proto/models/qwen4.h"
#include "proto/device.h"

#include <memory>
#include <mutex>
#include <vector>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace proto::models {

// Shared thread-safe cache of device-resident fp16 weight buffers, keyed by
// "<tensor>#<row0>#<out>" (or the tensor's internal fused keys). It keeps the
// same small call surface the model op files already use on
// Qwen4Forward::weight_cache_ (find / end / emplace with it->second.get()),
// under the hood guarding a shared map with a recursive mutex and a
// find-miss reservation: a find() that misses holds the cache lock until its
// handle is destroyed, so two slots never upload the same weight twice and a
// losing uploader can never free a buffer another thread is using. Cache hits
// release the lock immediately (only the map lookup is serialized).
//
// WeightCache is a cheap copyable handle: copies share one cache instance.
class WeightCache {
    struct Impl;
public:
    class Handle {
    public:
        Handle() = default;
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        Handle(Handle&& o) noexcept;
        Handle& operator=(Handle&& o) noexcept;
        ~Handle();
        // `it->second.get()` yields the stable DeviceBuffer pointer.
        const Handle* operator->() const { return this; }
        bool operator!=(const Handle& o) const {
            return (second != nullptr) != (o.second != nullptr);
        }
        bool operator==(const Handle& o) const { return !(*this != o); }
        std::shared_ptr<device::DeviceBuffer> second;
    private:
        friend class WeightCache;
        Handle(Impl* impl, std::shared_ptr<device::DeviceBuffer> buf, bool locked)
            : second(std::move(buf)), impl_(impl), locked_(locked) {}
        void release();
        Impl* impl_ = nullptr;
        bool locked_ = false;
    };

    WeightCache();
    Handle find(const std::string& key) const;
    Handle end() const { return Handle(); }
    void emplace(const std::string& key, std::unique_ptr<device::DeviceBuffer> up);

private:
    std::shared_ptr<Impl> impl_;
};

// Qwen4 text-model forward, following ninfer-t10's Qwen4Exp executor:
// hyper-connection residual stack (4 streams), Gated DeltaNet linear-attention
// layers, QSA sparse-attention layers (full causal for contexts within the
// indexer budget), MoE with shared expert, PLE (n-gram per-layer embedding),
// final hyper-connection mixer and the LM head.
//
// The forward is stateful: per-layer caches (QSA K/V, GDN conv/delta-rule
// state, PLE conv history) and the hyper-connection stack are kept between
// calls. `forward` with `pos_offset == current_seq_len()` processes only the
// NEW tokens (incremental decode); any other call recomputes the whole
// sequence from position 0 (prefill / reference path). `reset()` clears all
// cached state.
class Qwen4Forward {
public:
    Qwen4Forward(Qwen4Weights& weights, device::Backend* backend,
                 const WeightCache& shared_cache = WeightCache());

    // Processes the tail of the sequence starting at `pos_offset`. When
    // `pos_offset == seq_len()` (the incremental case) only the new tokens are
    // computed and the caches advance; otherwise the full sequence [0,
    // pos_offset+T) is recomputed from scratch. Returns the logits (vocab
    // floats) for the last position.
    std::vector<float> forward(const std::vector<int>& token_ids, int pos_offset = 0);

    // Extended forward used by speculative (MTP) decoding:
    //  - `all_logits == false`: returns the last position's logits [vocab]
    //    (same layout as forward()).
    //  - `all_logits == true`: returns logits for every input position,
    //    [T * vocab] row-major (row t = logits predicting position pos_offset+t+1).
    //  - `multi_hidden_out` (optional): receives the pre-final-mixer 4-stream
    //    hyper-connection stack rows for the T positions, [T * W].
    //  - `record_checkpoints`: record a GDN/PLE recurrent-state checkpoint after
    //    every token so rollback_after_verify() can discard a rejected suffix.
    std::vector<float> forward_ex(const std::vector<int>& token_ids, int pos_offset,
                                  bool all_logits, std::vector<float>* multi_hidden_out,
                                  bool record_checkpoints = false);

    // Discards speculative verify tokens beyond the accepted prefix. `pos_before`
    // is the sequence length before the verify forward and `keep` the number of
    // verify tokens to keep (1..T, the accepted prefix). Restores the GDN/PLE
    // state from the checkpoint recorded after verify token `keep-1`, truncates
    // seq_ids_ and sets seq_len_ = pos_before + keep. QSA K/V and the HC stack
    // rows past the new length are simply overwritten by the next forward.
    void rollback_after_verify(int pos_before, int keep);

    // --- MTP (multi-token prediction) draft block (blk.<text_layers>) -------
    // True when the model file carries the nextn MTP weights.
    bool mtp_available() const;
    // Runs the MTP decoder layer over T cells. `multi_hidden` is the main
    // model's pre-final-mixer stack [T, W] for positions pos0..pos0+T-1;
    // `next_tokens[t]` is the token id at position pos0+t+1. Writes the MTP
    // layer's QSA K/V cache at positions pos0..pos0+T-1 and returns both the
    // LM-head input (post hc_head mixer) [T, H] and the pre-final-mixer multi
    // stream [T, W] used as the next draft cell's hidden input.
    void mtp_layer(const float* multi_hidden, const int* next_tokens, int T, int pos0,
                   std::vector<float>& sample_hidden, std::vector<float>& multi_out);
    // LM head for T rows of hidden [T, H] -> logits [T, vocab].
    void head_logits(const float* x, int T, std::vector<float>& logits);
    // Clears the MTP layer's QSA K/V cache.
    void mtp_reset();

    // Clears all per-layer caches and the hyper-connection stack.
    void reset();

    const Qwen4Config& config() const { return weights_.config(); }
    int seq_len() const { return seq_len_; }

private:
    Qwen4Weights& weights_;
    device::Backend* backend_;
    // True when backend_ is a real device backend (not the CPU reference).
    bool use_device_ = false;

    // --- tensor helpers ----------------------------------------------------
    const TensorView* tv(const std::string& name) const;
    // Dequantize a whole tensor into a row-major float buffer [nrows, cols].
    std::vector<float> load_floats(const std::string& name) const;
    // Cached fp32 copy of a small weight (norms, conv taps, ssm scalars, ...):
    // dequantized once and kept for the lifetime of the forward (not cleared
    // by reset()). The cache lives in the weights' tensor views, which outlive
    // the forward.
    const std::vector<float>& small_weight(const std::string& name) const;
    // Cached fp32 copy of rows [row0, row0+nrows) of a tensor ([nrows, cols]).
    // Used for the 4-row hc inject weights, which run on CPU fp32.
    const std::vector<float>& small_rows(const std::string& name, size_t row0, size_t nrows) const;

    // --- hyper-connection --------------------------------------------------
    // Read one hyper-connection block. `prefix` is e.g. "blk.3.hc_attn_" or
    // "output_hc_". When `combined_down_inject` is true the down and inject
    // matrices live in `<prefix>down_inject.weight` (rows 0..R-1 = down,
    // rows R..R+S-1 = inject); otherwise `<prefix>down.weight` only (final
    // mixer, no inject).
    void hc_read(const float* stack, int T, const std::string& prefix,
                 bool combined_down_inject, std::vector<float>& mixed,
                 std::vector<float>* inject);
    void hc_write(float* stack, int T, const float* y, const float* inject);

    // --- mixers ------------------------------------------------------------
    void gdn_forward(uint32_t layer, const float* x, int T, int pos0, std::vector<float>& y);
    void qsa_forward(uint32_t layer, const float* x, int T, int pos0, std::vector<float>& y);
    void moe_forward(uint32_t layer, const float* x, int T, std::vector<float>& y);

    // Device-aware matrix multiply: Y[T, out] = X[T, in] * W[row0..row0+out, in]^T.
    // On the NPU backend the weight rows are dequantized on the host into a
    // contiguous [out, in] buffer and the multiply runs via Backend::matmul
    // (aclnnMatmul); otherwise the local OpenMP CPU helper is used.
    void matmul_w(const TensorView& w, size_t row0, size_t out, const float* X, float* Y,
                  int T, std::vector<float>& scratch);
    // Y[T, out] = X[T, in] * W[out, in]^T for a host fp32 matrix `W` that is
    // not a plain TensorView (MTP fc_embedding/fc_hidden column slices).
    // Device-resident copies are cached by `key` in weight_cache_.
    void matmul_host(const std::string& key, const float* W, size_t out, size_t in,
                     const float* X, float* Y, int T);
    // Device-resident fp16 matmul on an already uploaded weight buffer.
    void matmul_dev(device::DeviceBuffer& dev, size_t out, size_t in, const float* X,
                    float* Y, int T);

    // --- MTP helpers (qwen4_mtp.cpp) ----------------------------------------
    void mtp_init();
    uint32_t mtp_layer_index() const { return weights_.config().text_layers; }
    std::string mtp_nextn(uint32_t layer, const std::string& suffix) const;

    // --- PLE (n-gram per-layer embedding) ----------------------------------
    void ple_inject(uint32_t layer, float* stack, int T, const std::vector<uint64_t>& rows);
    // n-gram hash rows for `ids` ([len*heads] table rows); `prev_context` is
    // the (order-1) tokens preceding `ids` (newest last), used to carry the
    // hash state across incremental steps.
    std::vector<uint64_t> ngram_rows_for(const std::vector<int>& ids,
                                         const std::vector<int>& prev_context) const;

    // --- state -------------------------------------------------------------
    // GDN layers are the first text_layers/2 layers; index L among them.
    int gdn_layer_index(uint32_t L) const;
    int count_gdn_layers() const;
    // Lazily allocates one layer's persistent state (zeroed on first use).
    void ensure_layer_state(uint32_t L);

    // Hyper-connection stack, [max_seq, W] row-major (persistent).
    std::vector<float> stack_;
    int seq_len_ = 0;
    // Processed token ids (for PLE n-gram context on incremental steps).
    std::vector<int> seq_ids_;

    // QSA K/V cache per layer: [max_seq, kv_heads, head_dim] each.
    std::vector<std::vector<float>> qsa_k_, qsa_v_;
    std::vector<char> qsa_ready_;

    // Device-resident fp16 copies of dequantized projection weights, keyed by
    // "<tensor>#<row0>#<out>". Built lazily by matmul_w on the device path.
    // Shared across the engine's forward slots (one upload for all slots).
    WeightCache weight_cache_;

    // Small fp32 weight cache (norms, ssm scalars, conv taps, MTP norms).
    mutable std::unordered_map<std::string, std::vector<float>> small_cache_;

    // --- speculative-verify checkpointing -----------------------------------
    // One checkpoint per verify token: snapshot of the GDN conv/delta state and
    // the PLE conv history after that token was processed.
    struct VerifyCheckpoint {
        std::vector<std::vector<float>> gdn_conv;
        std::vector<std::vector<float>> gdn_state;
        std::vector<std::vector<float>> ple_conv;
    };
    std::vector<VerifyCheckpoint> verify_ckpts_;
    int verify_ckpt_T_ = 0;  // number of valid checkpoint slots from the last verify
    bool verify_recording_ = false;
    void record_gdn_state(size_t gidx, int t);
    void record_ple_state(size_t gidx, int t);

    // --- MTP weights ---------------------------------------------------------
    bool mtp_init_done_ = false;
    bool mtp_ok_ = false;
    std::vector<float> mtp_fc_embedding_;  // [H, H]
    std::vector<float> mtp_fc_hidden_;     // [H, H]

    // GDN per-layer state, indexed by GDN-layer order (GDNs are the first
    // text_layers/2 layers): conv history [C, taps-1], delta-rule state
    // [nv, dim_k, dim_v], and the PLE conv history [hist_len, W] (owned by
    // the GDN layer so incremental steps can continue it even though PLE is
    // injected at a later layer).
    std::vector<std::vector<float>> gdn_conv_, gdn_state_, ple_conv_;
    std::vector<char> gdn_state_ready_;
};

}  // namespace proto::models