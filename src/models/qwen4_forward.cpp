// proto/models/qwen4_forward.cpp — full Qwen4 (qwen4exp) text-model forward.
//
// Mirrors ninfer-t10's Qwen4Exp executor (ops: hyper_connection, gated_delta_net,
// gdn_gating, causal_conv1d_silu, gated_rmsnorm, sparse_softmax_attention,
// sigmoid_mul, moe_route, silu_mul, ple_inject) in plain FP32 C++.
//
// Shape convention: GGUF ne[0] is the innermost dim (row length), so for a
// tensor of shape [ne0, ne1, ...] we have cols() == ne0 (values per row) and
// nrows() == ne1 * ne2 * ... (rows).  Matrices are [out_rows, in_cols].
//
// The forward is stateful across calls: per-layer caches (QSA K/V, GDN conv /
// delta-rule state, PLE conv history) and the hyper-connection stack are kept
// between calls. With `pos_offset == seq_len()` only the new tokens are
// computed (incremental decode); any other call recomputes the whole sequence
// from position 0 (prefill / reference path). See qwen4_forward.h.
//
// Per-layer order (matches executor.cpp run_segment):
//   1. PLE inject (PLE layers only; before the attention read)
//   2. attn hyper-connection read -> mixed, inject
//   3. mixer (GDN or QSA) -> y
//   4. attn hyper-connection write (stack += y * inject)
//   5. mlp hyper-connection read -> mixed, inject
//   6. MoE -> y
//   7. mlp hyper-connection write
// After the last layer: final (output_hc_*) mixer read -> hidden -> head.
#include "proto/models/qwen4_forward.h"
#include "proto/profile.h"
#include "qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace proto::models {

using namespace detail;

// ===========================================================================
// Shared device weight cache (thread-safe across forward slots)
// ===========================================================================

struct WeightCache::Impl {
    // Recursive so the thread that reserved a key at find() can insert it from
    // emplace() while its handle still holds the outer lock.
    std::recursive_mutex mu;
    std::unordered_map<std::string, std::shared_ptr<device::DeviceBuffer>> map;
    // Keepalive for a duplicate emplace (not reachable under the find-miss
    // reservation, but guarantees a caller's raw pointer is never freed).
    std::vector<std::shared_ptr<device::DeviceBuffer>> retired;
};

WeightCache::WeightCache() : impl_(std::make_shared<Impl>()) {}

WeightCache::Handle::Handle(Handle&& o) noexcept
    : second(std::move(o.second)), impl_(o.impl_), locked_(o.locked_) {
    o.impl_ = nullptr;
    o.locked_ = false;
}

WeightCache::Handle& WeightCache::Handle::operator=(Handle&& o) noexcept {
    if (this != &o) {
        release();
        second = std::move(o.second);
        impl_ = o.impl_;
        locked_ = o.locked_;
        o.impl_ = nullptr;
        o.locked_ = false;
    }
    return *this;
}

WeightCache::Handle::~Handle() { release(); }

void WeightCache::Handle::release() {
    if (locked_ && impl_) impl_->mu.unlock();
    locked_ = false;
    impl_ = nullptr;
}

WeightCache::Handle WeightCache::find(const std::string& key) const {
    impl_->mu.lock();
    auto it = impl_->map.find(key);
    if (it != impl_->map.end()) {
        auto buf = it->second;
        impl_->mu.unlock();
        return Handle(nullptr, std::move(buf), false);
    }
    // Missing: keep the reservation lock until this handle is destroyed (after
    // the caller has uploaded + emplaced + finished using the buffer).
    return Handle(impl_.get(), nullptr, true);
}

void WeightCache::emplace(const std::string& key, std::unique_ptr<device::DeviceBuffer> up) {
    std::lock_guard<std::recursive_mutex> g(impl_->mu);
    auto sp = std::shared_ptr<device::DeviceBuffer>(std::move(up));
    auto ins = impl_->map.emplace(key, sp);
    if (!ins.second) impl_->retired.push_back(std::move(sp));
}

// ===========================================================================
// Construction / helpers
// ===========================================================================

Qwen4Forward::Qwen4Forward(Qwen4Weights& weights, device::Backend* backend,
                           const WeightCache& shared_cache)
    : weights_(weights), backend_(backend), weight_cache_(shared_cache) {
    const auto& c = weights_.config();
    if (c.text_layers == 0) throw std::runtime_error("qwen4: no text layers");
    use_device_ = (backend_ != nullptr) && (backend_->name() != "cpu");
    if (c.hc_count == 0 || c.hc_lowrank == 0) throw std::runtime_error("qwen4: no hyper-connection");
#ifdef _OPENMP
    // Honor OMP_NUM_THREADS if set; otherwise cap at 16 threads (measured
    // optimum on the 96-core aarch64 host).
    if (std::getenv("OMP_NUM_THREADS") == nullptr && omp_get_max_threads() > 16) {
        omp_set_num_threads(16);
    } else {
        const char* n = std::getenv("OMP_NUM_THREADS");
        if (n && *n) {
            int t = std::atoi(n);
            if (t > 0) omp_set_num_threads(t);
        }
    }
#endif

    // Allocate persistent per-layer caches. QSA caches are sized for every
    // block (text layers + the MTP block, which uses its own QSA K/V slot).
    const uint32_t nl = std::max<uint32_t>(c.text_layers, c.num_hidden_layers);
    qsa_k_.assign(nl, {});
    qsa_v_.assign(nl, {});
    qsa_ready_.assign(nl, 0);
    const int gdn_layers = count_gdn_layers();
    const int taps = static_cast<int>(c.linear_conv_kernel_dim);
    const int nv = static_cast<int>(c.linear_num_value_heads);
    const int dh = static_cast<int>(c.linear_key_head_dim);
    gdn_conv_.assign(gdn_layers, {});
    gdn_state_.assign(gdn_layers, {});
    ple_conv_.assign(gdn_layers, {});
    gdn_state_ready_.assign(gdn_layers, 0);
    (void)taps;  // conv history length = taps - 1, allocated lazily per layer below
    (void)nv; (void)dh;  // state size nv*dh*dh, allocated lazily below
    LOG_INFO("qwen4 forward: text_layers=" + std::to_string(c.text_layers) +
             " hc_count=" + std::to_string(c.hc_count) +
             " hc_lowrank=" + std::to_string(c.hc_lowrank) +
             " ple=" + std::to_string(c.ple_layer_ids.size()));
}

// GDN layers are the first text_layers/2 layers (QSA layers follow the pattern
// layer % full_attention_interval == full_attention_interval - 1). Returns the
// 0-based index of layer L among the GDN layers; asserts L is a GDN layer.
int Qwen4Forward::gdn_layer_index(uint32_t L) const {
    int idx = 0;
    for (uint32_t i = 0; i < L; ++i) {
        if (!weights_.config().is_full_attention(i)) ++idx;
    }
    return idx;
}

int Qwen4Forward::count_gdn_layers() const {
    const auto& c = weights_.config();
    int n = 0;
    for (uint32_t i = 0; i < c.text_layers; ++i) {
        if (!c.is_full_attention(i)) ++n;
    }
    return n;
}

// Lazily allocates one layer's persistent state; zeroes it when it was not
// initialized yet (i.e. on the first use after construction/reset).
void Qwen4Forward::ensure_layer_state(uint32_t L) {
    const auto& c = weights_.config();
    if (!c.is_full_attention(L)) {
        const int gidx = gdn_layer_index(L);
        const int taps = static_cast<int>(c.linear_conv_kernel_dim);
        const int nv = static_cast<int>(c.linear_num_value_heads);
        const int dh = static_cast<int>(c.linear_key_head_dim);
        const int C = 2 * static_cast<int>(c.linear_num_key_heads) * dh + nv * dh;
        if (gdn_conv_[static_cast<size_t>(gidx)].empty()) {
            gdn_conv_[static_cast<size_t>(gidx)].assign(
                static_cast<size_t>(C) * (taps - 1), 0.0f);
            gdn_state_[static_cast<size_t>(gidx)].assign(
                static_cast<size_t>(nv) * dh * dh, 0.0f);
            gdn_state_ready_[static_cast<size_t>(gidx)] = 1;
        }
        if (ple_conv_[static_cast<size_t>(gidx)].empty()) {
            const int hist_len = (static_cast<int>(c.ple_conv_kernel) - 1) *
                                 static_cast<int>(c.ple_ngram_size);
            const int W = static_cast<int>(c.hc_count) * static_cast<int>(c.hidden_size);
            ple_conv_[static_cast<size_t>(gidx)].assign(
                static_cast<size_t>(hist_len) * W, 0.0f);
        }
    } else {
        if (!qsa_ready_[L]) {
            const int kvrow = static_cast<int>(c.num_key_value_heads) * static_cast<int>(c.head_dim);
            // Start small; qsa_forward grows the cache as the sequence grows
            // (reserving max_position_embeddings up front would allocate ~10 GB
            // for a 262144-token context across the 10 QSA layers).
            const size_t initial = std::min<size_t>(c.max_position_embeddings, 256);
            qsa_k_[L].assign(initial * kvrow, 0.0f);
            qsa_v_[L].assign(initial * kvrow, 0.0f);
            qsa_ready_[L] = 1;
        }
    }
}

const TensorView* Qwen4Forward::tv(const std::string& name) const {
    const TensorView* t = weights_.tensor(name);
    if (!t) throw std::runtime_error("qwen4: missing tensor " + name);
    return t;
}

std::vector<float> Qwen4Forward::load_floats(const std::string& name) const {
    const TensorView* t = tv(name);
    const size_t cols = static_cast<size_t>(t->info().cols());
    const size_t rows = static_cast<size_t>(t->info().nrows());
    std::vector<float> out(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        t->row_f32_into(static_cast<int64_t>(r), out.data() + r * cols);
    }
    return out;
}

const std::vector<float>& Qwen4Forward::small_weight(const std::string& name) const {
    auto it = small_cache_.find(name);
    if (it != small_cache_.end()) return it->second;
    std::vector<float> v = load_floats(name);
    auto res = small_cache_.emplace(name, std::move(v));
    return res.first->second;
}

const std::vector<float>& Qwen4Forward::small_rows(const std::string& name, size_t row0,
                                                   size_t nrows) const {
    const std::string key = name + "#rows#" + std::to_string(row0) + "#" + std::to_string(nrows);
    auto it = small_cache_.find(key);
    if (it != small_cache_.end()) return it->second;
    const TensorView* t = tv(name);
    const size_t cols = static_cast<size_t>(t->info().cols());
    std::vector<float> v(nrows * cols);
    for (size_t r = 0; r < nrows; ++r) {
        t->row_f32_into(static_cast<int64_t>(row0 + r), v.data() + r * cols);
    }
    auto res = small_cache_.emplace(key, std::move(v));
    return res.first->second;
}

void Qwen4Forward::record_gdn_state(size_t gidx, int t) {
    if (t < 0 || static_cast<size_t>(t) >= verify_ckpts_.size()) return;
    auto& ck = verify_ckpts_[static_cast<size_t>(t)];
    if (ck.gdn_conv.empty()) {
        ck.gdn_conv.resize(gdn_conv_.size());
        ck.gdn_state.resize(gdn_state_.size());
        ck.ple_conv.resize(ple_conv_.size());
    }
    ck.gdn_conv[gidx] = gdn_conv_[gidx];
    ck.gdn_state[gidx] = gdn_state_[gidx];
}

void Qwen4Forward::record_ple_state(size_t gidx, int t) {
    if (t < 0 || static_cast<size_t>(t) >= verify_ckpts_.size()) return;
    auto& ck = verify_ckpts_[static_cast<size_t>(t)];
    if (ck.ple_conv.empty()) {
        ck.gdn_conv.resize(gdn_conv_.size());
        ck.gdn_state.resize(gdn_state_.size());
        ck.ple_conv.resize(ple_conv_.size());
    }
    ck.ple_conv[gidx] = ple_conv_[gidx];
}

namespace {

// Grow-only staging buffer for the one-time fp32 weight dequantization in
// matmul_w(). The first forward dequantizes ~1.85G weight elements across
// ~220 tensors; allocating a fresh std::vector<float>(out * in) for each of
// them pays an unneeded zero-fill plus a brand-new mmap/munmap page-fault
// burst (up to 2 GB for the vocab head). Keeping one warm, uninitialized
// block per thread removes both costs without changing the dequantized
// values (the same row_f32_into writes the same layout). The block is dead as
// soon as upload_f16() has consumed it, so growing discards the old mapping
// instead of copying it. thread_local keeps concurrent forwards on different
// threads from sharing one block.
struct WeightStage {
    float* ptr = nullptr;
    size_t cap = 0;     // floats
    size_t mapped = 0;  // bytes of the mmap region (0 when malloc'ed)

    ~WeightStage() { release(); }

    void release() {
        if (!ptr) return;
#if defined(__linux__)
        if (mapped) {
            ::munmap(ptr, mapped);
            mapped = 0;
        } else
#endif
        {
            std::free(ptr);
        }
        ptr = nullptr;
        cap = 0;
    }

    float* get(size_t n) {
        if (ptr && n <= cap) return ptr;
        release();
        const size_t bytes = n * sizeof(float);
        void* p = nullptr;
#if defined(__linux__)
        p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            p = nullptr;
        } else {
            mapped = bytes;
#ifdef MADV_HUGEPAGE
            // 2 MiB pages: the 2 GB head tensor would otherwise need ~500k
            // first-touch faults on Linux (THP runs in "madvise" mode here).
            if (bytes >= (size_t(64) << 20)) ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
        }
#endif
        if (!p) p = std::malloc(bytes);
        if (!p) throw std::bad_alloc();
        ptr = static_cast<float*>(p);
        cap = n;
        return ptr;
    }
};

float* weight_stage(size_t n) {
    thread_local WeightStage stage;
    return stage.get(n);
}

}  // namespace

// C[out, T] = A[out, in] (device fp16) * X^T[in, T] (host fp32).
// The transposed X and the [out, T] result use grow-only thread-local buffers
// so the per-call host allocations disappear from the decode hot path.
void Qwen4Forward::matmul_dev(device::DeviceBuffer& dev, size_t out, size_t in,
                              const float* X, float* Y, int T) {
    struct MmStage {
        std::vector<float> xt;
        std::vector<float> cb;
    };
    thread_local MmStage st;
    const size_t xt_n = in * static_cast<size_t>(T);
    const size_t cb_n = out * static_cast<size_t>(T);
    if (st.xt.size() < xt_n) st.xt.resize(xt_n);
    if (st.cb.size() < cb_n) st.cb.resize(cb_n);
    float* xt = st.xt.data();
    float* cb = st.cb.data();
    for (int t = 0; t < T; ++t) {
        const float* xr = X + static_cast<size_t>(t) * in;
        for (size_t i = 0; i < in; ++i) xt[i * static_cast<size_t>(T) + static_cast<size_t>(t)] = xr[i];
    }
    if (!backend_->matmul_f16_a(dev, xt, cb, static_cast<int>(out), static_cast<int>(in), T)) {
        throw std::runtime_error("qwen4: device matmul_f16_a failed");
    }
    for (int t = 0; t < T; ++t) {
        float* yt = Y + static_cast<size_t>(t) * out;
        for (size_t o = 0; o < out; ++o) yt[o] = cb[o * static_cast<size_t>(T) + static_cast<size_t>(t)];
    }
}

// Y[T, out] = X[T, in] * W[row0..row0+out, in]^T.
// Device path: dequantize the weight rows once into a host [out, in] buffer,
// run W * X^T on the backend (m=out, k=in, n=T, trans_b=true: only the small
// X is transposed, the big W stays as-is), then transpose the [out, T] result
// into Y. Falls back to the local CPU helper when no device backend is set.
void Qwen4Forward::matmul_w(const TensorView& w, size_t row0, size_t out, const float* X,
                            float* Y, int T, std::vector<float>& scratch) {
    if (!use_device_) {
        matmul_tokens(w, row0, out, X, Y, T, scratch);
        return;
    }
    const size_t in = static_cast<size_t>(w.info().cols());

    // Device-resident fp16 weights: dequantize once, keep on the device and
    // reuse across decode steps (no per-step host dequant / weight upload).
    const std::string key = w.name() + "#" + std::to_string(row0) + "#" + std::to_string(out);
    device::DeviceBuffer* dev = nullptr;
    auto it = weight_cache_.find(key);
    if (it != weight_cache_.end()) {
        dev = it->second.get();
    } else {
        // Grow-only warm staging buffer: no zero-fill and no fresh
        // mmap/page-fault burst per tensor on the first forward.
        float* wbuf = weight_stage(out * in);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long r = 0; r < static_cast<long long>(out); ++r) {
            w.row_f32_into(static_cast<int64_t>(row0 + static_cast<size_t>(r)),
                           wbuf + static_cast<size_t>(r) * in);
        }
        auto up = backend_->upload_f16(wbuf, out * in);
        if (up) {
            dev = up.get();
            weight_cache_.emplace(key, std::move(up));
        } else {
            // Backend has no device-resident fp16 support: staged fp32 path.
            std::vector<float> cbuf(out * static_cast<size_t>(T));
            backend_->matmul(wbuf, X, cbuf.data(), static_cast<int>(out), static_cast<int>(in), T,
                             /*trans_a=*/false, /*trans_b=*/true);
            for (int t = 0; t < T; ++t) {
                float* yt = Y + static_cast<size_t>(t) * out;
                for (size_t o = 0; o < out; ++o) yt[o] = cbuf[o * static_cast<size_t>(T) + static_cast<size_t>(t)];
            }
            return;
        }
    }

    // C[out, T] = W[out, in] * X^T[in, T] (only the small X is transposed).
    matmul_dev(*dev, out, in, X, Y, T);
}

// Same math as matmul_w but for a host fp32 matrix held outside a TensorView
// (the MTP fc_embedding / fc_hidden column slices of nextn.eh_proj).
void Qwen4Forward::matmul_host(const std::string& key, const float* W, size_t out, size_t in,
                               const float* X, float* Y, int T) {
    if (!use_device_) {
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            const float* wptr = W;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (size_t o = 0; o < out; ++o) {
                const float* wr = wptr + o * in;
                for (int t = 0; t < T; ++t) {
                    Y[static_cast<size_t>(t) * out + o] = dot_f(wr, X + static_cast<size_t>(t) * in, in);
                }
            }
        }
        return;
    }
    device::DeviceBuffer* dev = nullptr;
    auto it = weight_cache_.find(key);
    if (it != weight_cache_.end()) {
        dev = it->second.get();
    } else {
        auto up = backend_->upload_f16(W, out * in);
        if (up) {
            dev = up.get();
            weight_cache_.emplace(key, std::move(up));
        } else {
            std::vector<float> cbuf(out * static_cast<size_t>(T));
            backend_->matmul(W, X, cbuf.data(), static_cast<int>(out), static_cast<int>(in), T,
                             /*trans_a=*/false, /*trans_b=*/true);
            for (int t = 0; t < T; ++t) {
                float* yt = Y + static_cast<size_t>(t) * out;
                for (size_t o = 0; o < out; ++o) yt[o] = cbuf[o * static_cast<size_t>(T) + static_cast<size_t>(t)];
            }
            return;
        }
    }
    matmul_dev(*dev, out, in, X, Y, T);
}

// ===========================================================================
// Top-level forward (stateful: incremental when pos_offset == seq_len(),
// full recompute otherwise)
// ===========================================================================

std::vector<float> Qwen4Forward::forward(const std::vector<int>& ids, int pos_offset) {
    return forward_ex(ids, pos_offset, false, nullptr, false);
}

std::vector<float> Qwen4Forward::forward_ex(const std::vector<int>& ids, int pos_offset,
                                            bool all_logits, std::vector<float>* multi_hidden_out,
                                            bool record_checkpoints) {
    const auto& c = weights_.config();
    const int T = static_cast<int>(ids.size());
    if (T <= 0) throw std::runtime_error("qwen4 forward: empty sequence");
    prof::ForwardScope prof_fwd(T);
    prof::Bucket* const pb = prof_fwd.bucket();
    const int H = static_cast<int>(c.hidden_size);
    const int S = static_cast<int>(c.hc_count);
    const int W = S * H;
    const uint32_t max_pos = c.max_position_embeddings;

    // Path selection: incremental iff we continue exactly where we left off.
    const bool incremental = (seq_len_ > 0) && (pos_offset == seq_len_);
    if (pos_offset != 0 && !incremental) {
        LOG_WARN("qwen4 forward: pos_offset != seq_len, full recompute from 0");
    }
    if (!incremental) {
        reset();  // clears caches + seq_len_ = 0
    }
    if (static_cast<uint64_t>(pos_offset) + T > max_pos) {
        throw std::runtime_error("qwen4 forward: sequence exceeds max_position_embeddings");
    }
    const int pos0 = incremental ? seq_len_ : 0;

    // Speculative-verify checkpoint recording is only meaningful on the
    // incremental path (it snapshots per-token recurrent state). The slots are
    // reused across rounds (only resized, never freed) so a verify round does
    // not pay page-fault churn for ~60 MB of GDN state per token.
    if (record_checkpoints) {
        if (!incremental) throw std::runtime_error("qwen4: checkpoints need incremental forward");
        if (static_cast<int>(verify_ckpts_.size()) < T) verify_ckpts_.resize(static_cast<size_t>(T));
        verify_ckpt_T_ = T;
    }
    verify_recording_ = record_checkpoints;
    struct RecordGuard {
        bool* flag;
        ~RecordGuard() { *flag = false; }
    } record_guard{&verify_recording_};

    // Grow the persistent stack when needed (resize keeps existing rows;
    // only the new positions are zero-initialized).
    const size_t need = static_cast<size_t>(pos_offset + T) * W;
    if (stack_.size() < need) stack_.resize(need, 0.0f);

    // 1. Embedding, expanded into the hyper-connection stack (all streams equal).
    {
        prof::Timer prof_t(pb, prof::F_embed);
        const TensorView* emb = weights_.tensor("token_embd.weight");
        if (!emb) throw std::runtime_error("qwen4: missing token_embd.weight");
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            std::vector<float> row(H);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int t = 0; t < T; ++t) {
                int id = ids[t];
                if (id < 0 || static_cast<uint32_t>(id) >= c.vocab_size) id = 0;
                emb->row_f32_into(id, row.data());
                float* st = stack_.data() + static_cast<size_t>(pos_offset + t) * W;
                for (int s = 0; s < S; ++s) {
                    std::memcpy(st + static_cast<size_t>(s) * H, row.data(),
                                sizeof(float) * static_cast<size_t>(H));
                }
            }
        }
    }

    // 2. PLE n-gram rows: incremental steps need the trailing context, so feed
    //    the last (ple_ngram_size - 1) tokens before the new ones and let
    //    ngram_rows_for carry the hash state across the boundary. Rows are
    //    produced for the NEW tokens only (T of them).
    std::vector<uint64_t> ngram_rows;
    if (!c.ple_layer_ids.empty()) {
        const int ctx = static_cast<int>(c.ple_ngram_size) - 1;
        std::vector<int> prev_ctx;
        if (incremental) {
            const size_t total = seq_ids_.size();
            const size_t from = total > static_cast<size_t>(ctx) ? total - ctx : 0;
            prev_ctx.assign(seq_ids_.begin() + static_cast<ptrdiff_t>(from), seq_ids_.end());
        }
        ngram_rows = ngram_rows_for(ids, prev_ctx);
    }

    // 3. Layers (only the new positions [pos0, pos0+T)).
    std::vector<float> mixed, inject, y, mixed2, inject2;
    for (uint32_t L = 0; L < c.text_layers; ++L) {
        ensure_layer_state(L);
        if (c.is_ple_layer(L)) {
            prof::Timer prof_t(pb, prof::F_ple_inject);
            ple_inject(L, stack_.data() + static_cast<size_t>(pos0) * W, T, ngram_rows);
        }
        const std::string prefix_attn = "blk." + std::to_string(L) + ".hc_attn_";
        const std::string prefix_ffn = "blk." + std::to_string(L) + ".hc_ffn_";
        if (dbg_on()) std::fprintf(stderr, "layer %u%s\n", L, c.is_full_attention(L) ? " (QSA)" : " (GDN)");

        {
            prof::Timer prof_t(pb, prof::F_hc_read_attn);
            hc_read(stack_.data() + static_cast<size_t>(pos0) * W, T, prefix_attn, true, mixed, &inject);
        }
        dbg_stats("attn_mixed", mixed.data(), mixed.size());
        dbg_stats("attn_inject", inject.data(), inject.size());
        if (c.is_full_attention(L)) {
            prof::Timer prof_t(pb, prof::F_mixer_qsa);
            qsa_forward(L, mixed.data(), T, pos0, y);
        } else {
            prof::Timer prof_t(pb, prof::F_mixer_gdn);
            gdn_forward(L, mixed.data(), T, pos0, y);
        }
        dbg_stats("mixer_y", y.data(), y.size());
        {
            prof::Timer prof_t(pb, prof::F_hc_write_attn);
            hc_write(stack_.data() + static_cast<size_t>(pos0) * W, T, y.data(), inject.data());
        }
        dbg_stats("stack_after_attn", stack_.data(), stack_.size());

        {
            prof::Timer prof_t(pb, prof::F_hc_read_ffn);
            hc_read(stack_.data() + static_cast<size_t>(pos0) * W, T, prefix_ffn, true, mixed2, &inject2);
        }
        dbg_stats("ffn_mixed", mixed2.data(), mixed2.size());
        {
            prof::Timer prof_t(pb, prof::F_moe);
            moe_forward(L, mixed2.data(), T, y);
        }
        dbg_stats("moe_y", y.data(), y.size());
        {
            prof::Timer prof_t(pb, prof::F_hc_write_ffn);
            hc_write(stack_.data() + static_cast<size_t>(pos0) * W, T, y.data(), inject2.data());
        }
        dbg_stats("stack_after_moe", stack_.data(), stack_.size());
    }

    // The pre-final-mixer 4-stream HC stack is the MTP draft's hidden input.
    if (multi_hidden_out) {
        const size_t n = static_cast<size_t>(T) * W;
        multi_hidden_out->assign(stack_.data() + static_cast<size_t>(pos0) * W,
                                 stack_.data() + static_cast<size_t>(pos0) * W + n);
    }

    // 4. Final hyper-connection mixer (no inject) -> final hidden for the new
    //    positions only; the head consumes the last one.
    std::vector<float> final_h;
    {
        prof::Timer prof_t(pb, prof::F_final_hc);
        hc_read(stack_.data() + static_cast<size_t>(pos0) * W, T, "output_hc_", false, final_h, nullptr);
    }
    dbg_stats("final_h", final_h.data(), final_h.size());

    // 5. Head: logits for the last position, or for every position when the
    //    caller verifies speculative drafts.
    const TensorView* head = weights_.tensor("output.weight");
    if (!head) throw std::runtime_error("qwen4: missing output.weight");
    std::vector<float> logits;
    if (all_logits) {
        logits.assign(static_cast<size_t>(T) * c.vocab_size, 0.0f);
        {
            prof::Timer prof_t(pb, prof::F_head);
            std::vector<float> scratch;
            matmul_w(*head, 0, static_cast<size_t>(c.vocab_size), final_h.data(), logits.data(), T,
                     scratch);
        }
    } else {
        const float* xs = final_h.data() + static_cast<size_t>(T - 1) * H;
        logits.assign(c.vocab_size, 0.0f);
        {
            prof::Timer prof_t(pb, prof::F_head);
            std::vector<float> scratch;
            matmul_w(*head, 0, static_cast<size_t>(c.vocab_size), xs, logits.data(), 1, scratch);
        }
    }

    // 6. Commit sequence state for the next incremental step.
    seq_ids_.insert(seq_ids_.end(), ids.begin(), ids.end());
    seq_len_ = pos0 + T;
    return logits;
}

void Qwen4Forward::rollback_after_verify(int pos_before, int keep) {
    if (keep < 1 || keep > verify_ckpt_T_ || static_cast<size_t>(keep) > verify_ckpts_.size()) {
        throw std::runtime_error("qwen4 rollback: invalid keep count");
    }
    const auto& ck = verify_ckpts_[static_cast<size_t>(keep - 1)];
    if (ck.gdn_conv.empty() || ck.gdn_conv[0].empty()) {
        throw std::runtime_error("qwen4 rollback: no checkpoint recorded");
    }
    for (size_t g = 0; g < gdn_conv_.size(); ++g) {
        if (!ck.gdn_conv[g].empty()) gdn_conv_[g] = ck.gdn_conv[g];
        if (!ck.gdn_state[g].empty()) gdn_state_[g] = ck.gdn_state[g];
        if (!ck.ple_conv[g].empty()) ple_conv_[g] = ck.ple_conv[g];
    }
    seq_len_ = pos_before + keep;
    if (seq_ids_.size() > static_cast<size_t>(seq_len_)) seq_ids_.resize(static_cast<size_t>(seq_len_));
}

void Qwen4Forward::head_logits(const float* x, int T, std::vector<float>& logits) {
    const auto& c = weights_.config();
    const TensorView* head = weights_.tensor("output.weight");
    if (!head) throw std::runtime_error("qwen4: missing output.weight");
    logits.assign(static_cast<size_t>(T) * c.vocab_size, 0.0f);
    std::vector<float> scratch;
    matmul_w(*head, 0, static_cast<size_t>(c.vocab_size), x, logits.data(), T, scratch);
}

void Qwen4Forward::reset() {
    seq_len_ = 0;
    seq_ids_.clear();
    stack_.clear();
    for (auto& v : qsa_k_) v.clear();
    for (auto& v : qsa_v_) v.clear();
    std::fill(qsa_ready_.begin(), qsa_ready_.end(), 0);
    for (auto& v : gdn_conv_) v.clear();
    for (auto& v : gdn_state_) v.clear();
    for (auto& v : ple_conv_) v.clear();
    std::fill(gdn_state_ready_.begin(), gdn_state_ready_.end(), 0);
}

}  // namespace proto::models
