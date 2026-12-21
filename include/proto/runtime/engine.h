// proto/runtime/engine.h — generation engine: prompt -> tokens loop.
#pragma once

#include "proto/models/qwen4.h"
#include "proto/models/qwen4_forward.h"
#include "proto/models/qwen4_device.h"
#include "proto/models/qwen4_vision.h"
#include "proto/runtime/tokenizer.h"
#include "proto/runtime/sampling.h"
#include "proto/runtime/chat_template.h"
#include "proto/device.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace proto::runtime {

class Scheduler;  // Phase 6B continuous-batching scheduler (scheduler.h)

struct EngineOptions {
    std::string model_path;
    std::string device = "cpu";  // "cpu" | "ascend"
    int device_id = 0;
    int max_seq_len = 4096;
    int threads = 0;  // 0 = hardware concurrency
    int sampling_seed_override = -1;
    // MTP speculative decoding: number of draft tokens per verify round
    // (0 = disabled, the original token-by-token loop; 1..3 = draft length).
    // Only active for greedy sampling (temperature <= 0); higher temperatures
    // fall back to the plain loop so the output distribution is unchanged.
    int spec_tokens = 0;
    // True when the caller explicitly set spec_tokens (including an explicit
    // 0 such as `--spec-k 0`), which suppresses the PROTO_SPEC_K env fallback
    // and the device K=1 default.
    bool spec_explicit = false;
    // Concurrent forward slots (PROTO_SLOTS env / --slots). 0 = default (8).
    // Legacy/CPU: each slot owns an independent Qwen4Forward state sharing the
    // read-only weights. Device: number of scheduler slots (<= 8). 1 is a valid
    // single-slot configuration.
    int slots = 0;
    // KV cache quantization dtype ("fp16" | "int8" | "rk8v4" | "sk4v4" | "sk4v2" | "sk2v2").
    // Empty = PROTO_KV_DTYPE env or "fp16".
    std::string kv_dtype;
    // PLE n-gram embedding table placement ("auto" | "ram" | "ssd").
    // Empty = PROTO_PLE_BACKEND env or "auto".
    std::string ple_backend;
    // Device tuning overrides (-1 = use env/default).
    int tp = -1;
    int aclgraph = -1;
    // Multimodal vision encoder (Plan A: cpu, Plan B: ascend, auto, none).
    std::string vision_model_path;
    std::string vision_device = "cpu";  // "cpu" | "ascend" | "auto" | "none"
    int vision_device_id = 0;
    int64_t vision_max_pixels = 1048576;
};

// Drives the MTP draft block and the main-model speculative verification round,
// keeping the main model's recurrent state and the MTP K/V cache in sync across
// accepted/rejected draft tokens. Sampling policy is injected by the caller
// (Engine for generation, proto-bench / proto-fwd-test for measurements).
//
// Templated over the forward implementation: Qwen4Forward (legacy hybrid CPU/
// NPU path) and DeviceQwen4Executor (Phase 2+ pure-device path) expose the same
// forward_ex / rollback_after_verify / mtp_* / head_logits surface, so one
// state machine drives both.
template <typename ForwardT>
class SpecRunnerT {
public:
    SpecRunnerT(ForwardT& fw, int k) : fw_(fw), k_(k) {
        const auto& c = fw_.config();
        vocab_ = static_cast<int>(c.vocab_size);
        width_ = static_cast<int>(c.hc_count) * static_cast<int>(c.hidden_size);
        if (k_ < 1 || k_ > 3) throw std::runtime_error("spec runner: k must be 1..3");
    }

    // Call after the main model has prefilled `prompt_ids` (positions 0..P-1,
    // multi_hidden = their pre-final-mixer HC stack [P, W]) and the first token
    // `first_token` (position P) has been sampled. Warms the MTP K/V cache over
    // the prompt positions.
    void begin(const std::vector<int>& prompt_ids, const std::vector<float>& multi_hidden,
               int first_token) {
        const int P = static_cast<int>(prompt_ids.size());
        if (P <= 0) throw std::runtime_error("spec runner: empty prompt");
        if (static_cast<int>(multi_hidden.size()) < P * width_)
            throw std::runtime_error("spec runner: multi_hidden too small");
        pos_ = P;
        first_token_ = first_token;
        anchor_.assign(multi_hidden.begin() + static_cast<size_t>(P - 1) * width_,
                       multi_hidden.begin() + static_cast<size_t>(P) * width_);
        // Warm the MTP K/V cache over positions 0..P-2 (cell p pairs the main
        // hidden at p with the prompt token at p+1); position P-1 is written by
        // the first draft cell (pairs main hidden P-1 with the new token u).
        if (P - 1 > 0) {
            std::vector<int> tok(static_cast<size_t>(P - 1));
            for (int t = 0; t < P - 1; ++t)
                tok[static_cast<size_t>(t)] = prompt_ids[static_cast<size_t>(t) + 1];
            fw_.mtp_layer(multi_hidden.data(), tok.data(), P - 1, 0, sample_h_, cell_multi_);
        }
        started_ = true;
    }

    // Runs the K chained draft cells; `pick` receives each cell's draft logits
    // row (vocab floats) and returns the sampled draft token, which is fed into
    // the next cell. Fills `drafts` (size K).
    void draft(const std::function<int(const float* logits_row)>& pick,
               std::vector<int>& drafts) {
        if (!started_) throw std::runtime_error("spec runner: begin() not called");
        drafts.clear();
        drafts.reserve(static_cast<size_t>(k_));
        for (int s = 0; s < k_; ++s) {
            const int cell_pos = pos_ - 1 + s;
            const float* hid = (s == 0) ? anchor_.data() : m_prev_.data();
            const int tok = (s == 0) ? first_token_ : drafts.back();
            fw_.mtp_layer(hid, &tok, 1, cell_pos, sample_h_, cell_multi_);
            // cell_multi_ is the pre-final-mixer stream for the next cell.
            m_prev_ = cell_multi_;
            fw_.head_logits(sample_h_.data(), 1, draft_logits_);
            drafts.push_back(pick(draft_logits_.data()));
        }
        drafts_ = drafts;
    }

    // Verifies the drafts with the main model: forward on [u, drafts...] at the
    // current position. Fills verify_logits_row(j) / verify_multi_row(j) for
    // j = 0..K (row j = position P+j).
    void verify(const std::vector<int>& drafts) {
        if (static_cast<int>(drafts.size()) != k_)
            throw std::runtime_error("spec runner: draft size");
        drafts_ = drafts;
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(k_ + 1));
        ids.push_back(first_token_);
        for (int d : drafts) ids.push_back(d);
        verify_logits_ = fw_.forward_ex(ids, pos_, /*all_logits=*/true, &verify_multi_,
                                        /*record_checkpoints=*/true);
    }

    const float* verify_logits_row(int j) const {
        return verify_logits_.data() + static_cast<size_t>(j) * vocab_;
    }
    const float* verify_multi_row(int j) const {
        return verify_multi_.data() + static_cast<size_t>(j) * width_;
    }

    // Accepts the first `accepted` drafts (0..K) and `next_token` (correction or
    // bonus token at position P+accepted+1): rolls the main model back to the
    // accepted prefix, advances the MTP cache, and prepares the next round.
    void commit(int accepted, int next_token) {
        if (accepted < 0 || accepted > k_)
            throw std::runtime_error("spec runner: accepted out of range");
        // Roll the main model back to the accepted prefix: keep tokens [u, d0..d_{A-1}].
        fw_.rollback_after_verify(pos_, accepted + 1);
        // Anchor for the next round: main hidden at position pos_ + A.
        const float* mrow = verify_multi_row(accepted);
        anchor_.assign(mrow, mrow + width_);
        if (accepted == k_) {
            // All K drafts accepted: the MTP cache is missing the cell at position
            // pos_ + K - 1 (pairs the last draft cell's multi stream with d_K).
            // Pasting it keeps the cache contiguous for the next round.
            const int tok = drafts_.back();
            std::vector<float> tmp_sh, tmp_multi;
            fw_.mtp_layer(m_prev_.data(), &tok, 1, pos_ + k_ - 1, tmp_sh, tmp_multi);
        }
        pos_ += accepted + 1;
        first_token_ = next_token;
    }

    int pos() const { return pos_; }            // positions processed by the main model
    int draft_count() const { return k_; }

private:
    ForwardT& fw_;
    int k_ = 0;
    int vocab_ = 0;
    int width_ = 0;
    int pos_ = 0;             // P: main processed positions 0..P-1
    int first_token_ = 0;     // u: token at position P
    bool started_ = false;
    std::vector<float> anchor_;  // main hidden at position P-1 [W]
    std::vector<float> m_prev_;  // previous MTP cell multi-stream output [W]
    std::vector<float> sample_h_;
    std::vector<float> cell_multi_;
    std::vector<float> draft_logits_;
    std::vector<int> drafts_;
    std::vector<float> verify_logits_;
    std::vector<float> verify_multi_;
};

using SpecRunner = SpecRunnerT<models::Qwen4Forward>;
using DeviceSpecRunner = SpecRunnerT<models::DeviceQwen4Executor>;

struct GenerateRequest {
    std::vector<ChatMessage> messages;
    std::string system_prompt;
    ChatOptions chat_opts;
    SamplingParams sampling;
    std::function<void(const std::string& token_text)> on_token;  // streaming callback
    std::function<bool()> should_abort;
};

struct GenerateResult {
    std::string text;
    std::vector<int> token_ids;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    bool aborted = false;
    std::string finish_reason = "stop";  // "stop" | "length" | "abort"
    std::string stop_sequence;           // non-empty when stopped by stop_strings
};

class Engine {
public:
    explicit Engine(const EngineOptions& opts);
    ~Engine();

    // Generate a completion for a chat request.
    GenerateResult generate(const GenerateRequest& req);

    // Raw text completion (no chat template).
    GenerateResult complete(const std::string& prompt, const SamplingParams& params);

    const models::Qwen4Config& config() const { return weights_.config(); }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }
    const EngineOptions& options() const { return opts_; }
    int active_slots() const;
    int active_world_size() const;
    std::string active_kv_dtype() const;
    bool vision_enabled() const { return vision_ != nullptr; }
    std::string active_vision_backend() const;

private:
    EngineOptions opts_;
    models::Qwen4Weights weights_;
    std::unique_ptr<device::Backend> backend_;
    std::unique_ptr<models::Qwen4VisionEncoder> vision_;
    // Phase 2 device engine (PROTO_ENGINE=device, --device ascend): one shared
    // pure-device executor whose weights are uploaded once. Phase 6B: requests
    // go through the continuous-batching Scheduler; PROTO_SCHED=0 falls back to
    // the serialized device_mu_ loop. Null on the CPU / legacy paths.
    std::unique_ptr<models::DeviceQwen4Executor> device_exec_;
    std::unique_ptr<Scheduler> scheduler_;
    mutable std::mutex device_mu_;
    // Forward pool: one independent stateful forward per concurrently active
    // request. All slots share the same Qwen4Weights (read-only) and the
    // device weight cache (built once, shared by every slot).
    std::vector<std::unique_ptr<models::Qwen4Forward>> forwards_;
    std::vector<char> slot_busy_;
    mutable std::mutex slot_mu_;
    std::condition_variable slot_cv_;
    BpeTokenizer tokenizer_;
    uint32_t master_seed_ = 0;
    std::atomic<uint64_t> request_seq_{0};

    // RAII lease on one forward slot; releases + wakes a waiter on scope exit.
    class SlotLease {
    public:
        SlotLease(Engine* eng, size_t idx, models::Qwen4Forward* fw)
            : eng_(eng), idx_(idx), fw_(fw) {}
        ~SlotLease();
        SlotLease(const SlotLease&) = delete;
        SlotLease& operator=(const SlotLease&) = delete;
        SlotLease(SlotLease&& o) noexcept : eng_(o.eng_), idx_(o.idx_), fw_(o.fw_) { o.eng_ = nullptr; }
        models::Qwen4Forward& fw() { return *fw_; }
    private:
        Engine* eng_;
        size_t idx_;
        models::Qwen4Forward* fw_;
    };

    SlotLease acquire_slot();
    void release_slot(size_t idx);
    uint32_t next_request_seed(const SamplingParams& params);

    GenerateResult run_loop(models::Qwen4Forward& fw, Sampler& sampler,
                            std::vector<int> prompt_ids, const SamplingParams& params,
                            const std::function<void(const std::string&)>& on_token,
                            const std::function<bool()>& should_abort);
    // Phase 2+ device-executor loop: same contract as run_loop; dispatches to
    // the MTP speculative loop when spec_tokens > 0, greedy sampling and the
    // device executor exposes a draft block.
    GenerateResult run_loop_dev(models::DeviceQwen4Executor& ex, Sampler& sampler,
                                std::vector<int> prompt_ids, const SamplingParams& params,
                                const std::function<void(const std::string&)>& on_token,
                                const std::function<bool()>& should_abort);
    // MTP speculative-decoding loop (greedy sampling only), shared by the
    // legacy Qwen4Forward and the device executor.
    template <typename ForwardT>
    GenerateResult run_loop_spec_impl(ForwardT& fw, Sampler& sampler,
                                      std::vector<int> prompt_ids, const SamplingParams& params,
                                      const std::function<void(const std::string&)>& on_token,
                                      const std::function<bool()>& should_abort);
};

}  // namespace proto::runtime
