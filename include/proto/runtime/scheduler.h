// proto/runtime/scheduler.h — Phase 6B/7 continuous-batching scheduler.
//
// One dedicated scheduling thread owns the DeviceQwen4Executor. Requests are
// submitted from any thread (Engine::generate / complete) and block on a
// per-request future; the scheduler maintains up to slot_capacity() (<= 8)
// independent device slots:
//
//   * new requests are admitted on a free slot and prefilled in chunks
//     (PROTO_PREFILL_CHUNK tokens per iteration, default 32) through
//     DeviceQwen4Executor::forward_rows() so long prompts do not starve
//     already-decoding requests; each iteration advances one chunk for every
//     prefilling request, then batch-warms all newly prefilled spec requests
//     (mtp_cells_batch, kv-only, per cell position across slots);
//   * plain decoding requests are stepped together with one
//     DeviceQwen4Executor::step_batch() call (width-N graph when the batch is
//     a packed slot prefix with free tail slots) or, for the fallback path
//     (tail slots busy / slots not packed), the row-batched eager dynamic-slot
//     DeviceQwen4Executor::forward_rows(steps=1, all_logits=true); a single
//     plain request on slot 0 uses legacy forward_ex (T=1 graph when present).
//     Non-greedy requests, --spec-k 0 and spec_k != 1 use this path;
//   * greedy requests with effective spec_k == 1 run multi-slot MTP K=1
//     speculative decoding: Phase A drafts every real slot of every wave of
//     the iteration in ONE mtp_cells_batch(_argmax) call (G_total <= 8, e.g.
//     c=5..8 two waves), Phase B verifies each wave of up to 4 real slots
//     padded with dummy slots through verify_pairs_step(_argmax) (pair-4
//     dynamic-slot ACLGraph) + rollback_verify_keep() and updates anchors/
//     positions, Phase C pastes all accepted slots' MTP cells in ONE kv-only
//     mtp_cells_batch call. simple greedy requests
//     (temperature <= 0 && repeat_penalty == 1, i.e. Sampler::sample is a pure
//     argmax) use the argmax APIs with persistent scheduler buffers, other
//     greedy requests fall back to full logits + Sampler. A single active
//     request on slot 0 runs the legacy slot-0 T=2 verify fast path
//     (forward_ex/mtp_layer/head_logits/rollback_after_verify), mirroring
//     SpecRunnerT K=1;
//   * each request is sampled independently with its own Sampler / RNG and
//     stop-token / max_tokens / abort semantics identical to the serial loop;
//   * on_token callbacks are invoked from the scheduler thread (the HTTP SSE
//     SseStream queue is thread-safe).
//
// `spec_tokens` is the effective device speculative K (EngineOptions): only
// K=1 enables scheduler MTP; K=0 or K=2/3 run plain batched decode.
#pragma once

#include "proto/models/qwen4_device.h"
#include "proto/runtime/engine.h"
#include "proto/runtime/sampling.h"
#include "proto/runtime/tokenizer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace proto::runtime {

class Scheduler {
public:
    // `ex` must outlive the scheduler. `spec_tokens` is accepted for future
    // MTP integration; the current scheduler runs plain batched decode.
    Scheduler(models::DeviceQwen4Executor& ex, const BpeTokenizer& tokenizer,
              int spec_tokens, uint32_t master_seed,
              std::function<uint32_t(const SamplingParams&)> seed_fn);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Submits one request and blocks until generation finishes (or is
    // aborted). Safe to call concurrently from multiple threads.
    GenerateResult run(std::vector<int> prompt_ids, const SamplingParams& params,
                       const std::function<void(const std::string&)>& on_token,
                       const std::function<bool()>& should_abort,
                       std::vector<int> embed_override_positions = {},
                       std::vector<float> embed_override_data = {});

    // Number of independent device slots available for concurrent requests.
    int slot_capacity() const;

    // Stops the scheduling thread and aborts any in-flight / queued requests
    // (their run() calls return an aborted GenerateResult). Idempotent.
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace proto::runtime
