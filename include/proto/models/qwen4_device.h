// proto/models/qwen4_device.h — Phase 2 pure-device Qwen4 dense executor.
//
// DeviceQwen4Executor runs the Qwen4-35B-A3B text layers with weights packed
// once at load time from GGUF TensorViews into device-resident FP16 FRACTAL_NZ
// (and selective INT8 FRACTAL_NZ for the 41 large projections: 30x GDN qkvz,
// 10x QSA qkv, lm_head), keeps all activations / HC stack / QSA KV / GDN conv
// & delta-rule state / PLE history on device, and executes every dense stage
// through Ascend 310P CANN 9.3 ACLNN / custom OPP operators on one or two
// chips (TP=1 / TP=2 via Tp2Context + HCCL AllReduce).
//
// Phase 2 scope (this file):
//   * Single-token device step (T=1) with a host-driven multi-token loop for
//     prefill / forward_ex; LM head is only evaluated for the last token unless
//     all_logits is requested.
//   * Phase 3 (PROTO_MOE_W4A8=1, default): the Mixture-of-Experts block runs
//     fully on device using the 310P native W4A8 INT4 Cube chain. At load time
//     all 40x256 routed experts are dequantized straight from the GGUF mmap
//     and packed with pack_w4_cube_from_nk_f32 into resident per-rank pools
//     (the intermediate dim Wm=512 is always split into 256-wide slices so
//     every W4A8 call uses the validated 310P tile shapes gate_up N_gu=512 x
//     K=2048 and down N=2048 x K=256: TP=2 maps one slice to each rank and
//     HCCL sums the partials, while TP=1 executes both slices sequentially on
//     the single rank and adds them locally — the Cube routed op is not
//     numerically correct for N_gu=1024/K=2048 or N=2048/K=512). Router,
//     shared expert (intermediate dim split the same way) and x are FP16-NZ.
//     Runtime
//     chain per layer (zero D2H, no per-layer host sync): router matmul ->
//     fp32 softmax -> op_topk_last(k=8) -> i32 expert ids -> renormalized
//     fp32 router weights -> op_w4a8_pack -> routed gate_up -> swiglu_pack ->
//     routed down -> fp32 weighted reduce over 8 -> shared gate/up/silu/down *
//     sigmoid(sgin.x) -> local add -> single tp.allreduce_sum_fp16 -> hc_ffn
//     write. PROTO_MOE_W4A8=0 keeps the Phase 2 host CPU MoE fallback
//     (two host round trips and one stream sync per layer).
//   * PLE@L1: n-gram hash + mmap table lookup on host (2KB/token H2D staging).
//     With moe_w4a8=1 the whole 4-stream gate/norm/dot/sval/sigmoid, dilated
//     4-tap short-conv and fp32 history update run on device with zero D2H
//     syncs (PROTO_MOE_W4A8=0 keeps the old host PLE path for fallback).
//   * Phase 4: fixed-shape device attention (BMM over full max_seq + additive
//     fp32 mask + op_scatter_nd_update_fp16 KV writes) and fixed-address
//     per-token H2D staging (embed/rope/PLE-emb/mask/KV indices). When
//     PROTO_ACLGRAPH=1 (default, requires moe_w4a8=1 and no profiling/debug)
//     the complete T=1 token step (40 layers + 80 HCCL AllReduce + head) is
//     captured once per rank into an AclGraphHandle and replayed; Eager and
//     Graph use the identical op sequence and produce bit-identical logits.
//     PROTO_GRAPH_SIZES is parsed for compatibility; Phase 4 captures the T=1
//     bucket only.
//   * Phase 5A: MTP draft block blk.40.nextn is packed/resident on device
//     (eh_proj split into fc_embedding/fc_hidden FP16-NZ, enorm/hnorm,
//     nextn.hc_head_*, and a full blk.40 QSA/HC/W4A8-MoE layer sliced like
//     the main model with its own QSA KV cache). mtp_layer() runs one or more
//     draft cells entirely on device; head_logits() reuses the main LM head.
//     Speculative rollback uses per-token device state checkpoints recorded
//     by forward_ex(record_checkpoints=true, T<=4) plus host PLE snapshots
//     for the CPU-PLE fallback path. MTP requires moe_w4a8=true.
//   * Phase 5B: batched T=2 body for MTP K=1 verification (forward_ex with
//     T==2 when moe_w4a8=true and PROTO_T2_BATCH!=0). Dense matmuls run with
//     M=2 (HC/GDN/QSA/MoE/head), TP=2 attention batches all 2*Gq query rows in
//     one BMM/softmax chain, W4A8 routed runs in_rows=2/out_rows=16, and GDN
//     conv/recurrent + PLE history stay per-token T=1 primitives so the
//     batched logits/multi/state are bit-identical to sequential T=1. A second
//     ACLGraph bucket (T=2, alongside the T=1 decode graph) is captured once
//     per rank when graph capture is active. For rollback the body copies the
//     post-token-0 conv/GDN state and PLE history into alt buffers (keep=1
//     restore without replay); keep=2 keeps the live post-token-1 state.
//     PROTO_T2_BATCH=0 falls back to sequential T=1 for T==2; PROTO_T2_GRAPH=0
//     keeps the T=2 path eager. PROTO_DEVICE_PROFILE=1 runs the T=2 path eager
//     with per-stage timing.
//
// Threading / device context:
//   The executor owns a Tp2Context with one dedicated worker thread per rank.
//   Every rank-local DevMem allocation, weight upload and operator launch
//   happens inside tp.run_all(...) on that rank's worker thread, which keeps
//   each rank bound to its own device. Callers drive forward() from the main
//   thread only (single-threaded use per executor instance).
//
// Options:
//   tp           0 = auto (2 if two devices visible, else 1), 1 or 2
//   dense_w8a8   true  -> GDN qkvz / QSA qkv / lm_head packed W8A8-NZ
//                false -> same matrices packed FP16-NZ (strictly lossless path)
//   use_cpu_moe  true  -> keep the host CPU MoE fallback code path compiled
//   moe_w4a8     true  -> Phase 3 device W4A8 Cube MoE (default); false uses
//                         the host CPU MoE fallback (PROTO_MOE_W4A8=0)
//   max_seq_len  KV / attention capacity per slot (default 4096)
//   slots        1..8 persistent sequence slots (default 8); Phase 6 adds the
//                multi-slot API (slot_reset / slot_forward_ex / step_batch) while
//                the legacy single-sequence API stays bound to slot 0.
//
// Environment (read by DeviceQwen4Options::from_env()):
//   PROTO_TP=0|1|2, PROTO_DENSE_W8A8=0|1, PROTO_MOE_W4A8=0|1,
//   PROTO_ACLGRAPH=0|1 (default 1; disabled when moe_w4a8=0 or profiling/debug),
//   PROTO_GRAPH_SIZES (comma list of graph buckets, default "1,2": 1 = legacy
//   T=1 single-slot token, 2 = legacy T=2 single-slot MTP verify, N>=3 =
//   multi-slot batch graph of width N over physical slots 0..N-1),
//   PROTO_T2_BATCH=0|1 (default 1), PROTO_T2_GRAPH=0|1 (default 1),
//   PROTO_DEVICE_MAX_SEQ, PROTO_SLOTS
//   PROTO_DEVICE_PROFILE=1 enables per-stage device timing synchronization.
//
// Phase 6 multi-slot API (slots 1..8):
//   * `slot_capacity()` returns the configured slot count; each slot owns
//     persistent QSA KV cache, GDN conv/delta-rule state, PLE history and
//     host-side sequence bookkeeping. `forward`/`forward_ex`/`mtp_*` stay
//     bound to slot 0 with identical behavior.
//   * `slot_reset(slot)` clears one slot; `slot_forward_ex(slot, ids, pos,
//     all_logits, multi_hidden)` is the slot-local forward_ex (prefill,
//     chunked append, decode) with the same incremental/reset contract.
//   * `step_batch(slots, tokens, positions, all_logits)` runs one token for
//     each of B<=slot_capacity() distinct slots in a single shared-weight
//     forward (dense M=B, batched MoE/GDN/attention) and returns B rows of
//     full-vocabulary logits. Requires moe_w4a8=true for multi-slot batches.
//   * Graph buckets: with PROTO_GRAPH_SIZES="2,8" the T=2 single-slot verify
//     graph and a width-8 batch graph are captured; the batch graph is used
//     by step_batch only when slots == {0,1,...,7} (rows map to physical
//     slots in order); any other slot set runs the eager batch body.
//
// Known Phase 2 limitations / notes:
//   * All activations flow in FP16 with FP32 gate math (GDN softplus/sigmoid,
//     QSA softmax); logits are close to (not bit-identical with) the FP16-ND
//     legacy device path (expected tolerance ~1e-2..1e-1 logits, top-1 stable).
//   * forward()/forward_ex() return the full [vocab] float logits (each rank's
//     half is D2H'd and concatenated); greedy local-argmax-only is left to a
//     later phase.
//   * rollback_after_verify() restores full per-token device state snapshots
//     for the sequential path (T=1 or T=3..4 verify) and uses the alt
//     post-token-0 state copies for the batched T=2 path (keep=1/2); QSA/MTP
//     KV caches are not rolled back (stale positions are masked out and
//     overwritten as positions advance).
//   * MTP draft execution is eager (main-model decode may still use ACLGraph).
#pragma once

#include "proto/models/qwen4.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace proto::models {

namespace detail {
// Phase 8-B: merge per-rank fp16 logits topk(k=2) into global argmax.
// Returns false if any rank has a tie at the top (top1 == top2), non-finite
// top values, malformed/misordered topk output, or an out-of-range index; the
// caller then falls back to the legacy full-logits D2H + host scan so the
// tie/NaN semantics are bit-identical to the old implementation.
bool merge_topk_argmax(int rows, int world, const int* vocab_l, const int* vocab_off,
                       const uint16_t* const* topk_vals, const int64_t* const* topk_idx,
                       std::vector<int>& argmax_out);
}  // namespace detail

struct DeviceQwen4Options {
    int tp = 0;               // 0 auto, 1, 2
    bool dense_w8a8 = true;   // selective W8A8-NZ for GDN qkvz / QSA qkv / lm_head
    bool hc_w8a8 = true;      // Phase 9: W8A8-NZ for HC down_inj/up (requires dense_w8a8)
    bool out_w8a8 = true;     // Phase 9: W8A8-NZ for GDN sout, QSA o_proj, MTP fc (requires dense_w8a8)
    bool shared_w8a8 = true;  // Phase 9: W8A8-NZ for MoE shared sgu/sd (requires dense_w8a8)
    bool use_cpu_moe = true;  // keep host CPU MoE fallback path
    bool moe_w4a8 = true;     // Phase 3 device W4A8 Cube MoE (false = CPU MoE)
    bool aclgraph = true;     // Phase 4 ACLGraph capture/replay (false = eager)
    int max_seq_len = 4096;   // KV cache / attention capacity per slot
    int slots = 8;            // persistent sequence slots (1..8)
    std::string kv_dtype = "fp16";  // fp16|int8|rk8v4|sk4v4|sk4v2|sk2v2
    std::string ple_backend = "auto";  // auto (OS mmap cache) | ram (prefault) | ssd (MADV_DONTNEED)

    // Reads PROTO_TP / PROTO_DENSE_W8A8 / PROTO_HC_W8A8 / PROTO_OUT_W8A8 /
    // PROTO_SHARED_W8A8 / PROTO_MOE_W4A8 / PROTO_ACLGRAPH /
    // PROTO_DEVICE_MAX_SEQ / PROTO_SLOTS / PROTO_KV_DTYPE / PROTO_PLE_BACKEND.
    static DeviceQwen4Options from_env();
};

class DeviceQwen4Executor {
public:
    // Maximum supported slot count (Options::slots is clamped/validated 1..16).
    static constexpr int kMaxSlots = 16;
    // Per-stage timing snapshot (milliseconds). Only populated when
    // PROTO_DEVICE_PROFILE=1; otherwise zero. Device stages include a stream
    // synchronize so they measure actual execution time.
    struct StageProfile {
        double hc_ms = 0.0;       // hc_attn + hc_ffn read/write (incl. final hc read)
        double gdn_ms = 0.0;      // 30 GDN layers incl. their HCCL AllReduce
        double qsa_ms = 0.0;      // 10 QSA layers incl. their HCCL AllReduce
        double ple_ms = 0.0;      // PLE@L1 device matmuls + host gate/short-conv
        double moe_ms = 0.0;      // host CPU MoE (router + shared + routed)
        double head_ms = 0.0;     // lm_head matmul + local logits D2H
        double allreduce_ms = 0.0;
        double sync_ms = 0.0;     // mixed D2H wait / final sync
        double total_ms = 0.0;    // wall time of the last forward call
        // Phase 8-A fine breakdown (PROTO_DEVICE_PROFILE=1 only; zero otherwise;
        // all extra fields are additions and leave existing fields compatible).
        double qsa_dense_ms = 0.0;      // qkv matmul + q/k norm + rope + gate + o_proj + AR
        double qsa_kv_ms = 0.0;         // K/V scatter + dynamic KV gather
        double qsa_attn_ms = 0.0;       // attention score/softmax/PV chains
        double gdn_conv_ms = 0.0;       // conv kernel(s) (+ alt conv snapshot)
        double gdn_recurrent_ms = 0.0;  // recurrent kernel(s) (+ alt gdn snapshot)
        double gdn_rest_ms = 0.0;       // compact/norm/gate/o_norm/wo/AR
        double alt_snapshot_ms = 0.0;   // alt mode gathers + PLE alt hist copies
        double moe_router_ms = 0.0;     // router matmul + softmax + topk + weights
        double moe_shared_ms = 0.0;     // shared expert sgin/sg/su/sd/scale
        double moe_routed_ms = 0.0;     // pack + routed gate_up/swiglu/down
        double moe_weighted_ms = 0.0;   // cast/weight/reduce/combine/AR
        double mtp_eh_ms = 0.0;         // MTP hnorm/hproj/enorm/eproj/stack
        double mtp_hc_ms = 0.0;         // MTP HC read/write (attn+ffn)
        double mtp_qsa_ms = 0.0;        // MTP QSA total
        double mtp_qsa_dense_ms = 0.0;
        double mtp_qsa_kv_ms = 0.0;
        double mtp_qsa_attn_ms = 0.0;
        double mtp_moe_ms = 0.0;        // MTP MoE total
        double mtp_head_ms = 0.0;       // MTP hc_head read + head matmul
        double staging_ms = 0.0;        // host staging + H2D (+ profile sync)
        double d2h_ms = 0.0;            // logits/multi/sample D2H
        double host_ms = 0.0;           // host fp32 conversion / output loops
        double argmax_ms = 0.0;         // host fp16 argmax scan
        double op_launches = 0.0;       // total device op launches by rank 0
        double cat_ops[32] = {};        // op launches per internal category
        double argmax_dev_calls = 0.0;  // Phase 8-B argmax calls served by device topk merge
        double argmax_fallback_calls = 0.0;  // argmax calls falling back to full-logits host scan
    };

    // `weights` must outlive the executor. Construction initializes Tp2Context,
    // packs/upload all device weights, and allocates device state; it throws
    // std::runtime_error on failure (including when built without Ascend).
    explicit DeviceQwen4Executor(Qwen4Weights& weights,
                                 const DeviceQwen4Options& opts = DeviceQwen4Options());
    ~DeviceQwen4Executor();
    DeviceQwen4Executor(const DeviceQwen4Executor&) = delete;
    DeviceQwen4Executor& operator=(const DeviceQwen4Executor&) = delete;

    // --- state -------------------------------------------------------------
    // Clears sequence state: zeroes GDN conv/delta state, PLE history and resets
    // seq_len_/seq_ids_ (QSA KV slots are overwritten as positions advance).
    void reset();
    int seq_len() const;
    const Qwen4Config& config() const;

    bool ok() const;
    int world_size() const;  // 1 or 2 (actual chips used)

    // --- forward -----------------------------------------------------------
    // Same contract as Qwen4Forward::forward: incremental when
    // pos_offset == seq_len() (continue the cached sequence); any other call
    // resets state and recomputes the whole sequence from position 0. Returns
    // full-vocabulary logits [vocab_size] for the last position.
    std::vector<float> forward(const std::vector<int>& token_ids, int pos_offset = 0);

    // Extended forward:
    //   all_logits=true   -> returns [T * vocab_size] row-major logits (row t
    //                        predicts position pos_offset + t + 1).
    //   all_logits=false  -> returns last position's [vocab_size] logits.
    //   multi_hidden_out  -> optional [T * W] pre-final-mixer 4-stream HC stack
    //                        rows (row-major fp32, same as Qwen4Forward).
    //   record_checkpoints=true records GDN conv/state and PLE history after
    //   every token (T <= 4) so rollback_after_verify() can discard a rejected
    //   speculative suffix.
    std::vector<float> forward_ex(const std::vector<int>& token_ids, int pos_offset,
                                  bool all_logits, std::vector<float>* multi_hidden_out,
                                  bool record_checkpoints = false);

    // Discards speculative verify tokens beyond the accepted prefix: restores
    // the per-token state checkpoint `keep` (1..recorded T) and truncates the
    // sequence to pos_before + keep.
    void rollback_after_verify(int pos_before, int keep);

    // --- multi-slot continuous batching (Phase 6) ---------------------------
    // Number of persistent slots configured in Options (1..kMaxSlots).
    int slot_capacity() const;
    // Maximum sequence length (KV cache capacity per slot) allocated on device.
    int max_seq_len() const;
    // Current token length tracked for slot (host-side; slot 0 == seq_len()).
    int slot_seq_len(int slot) const;
    // Clears only `slot` (GDN conv/delta state, PLE history, host sequence
    // bookkeeping); other slots are untouched. QSA KV slots are overwritten as
    // positions advance (stale positions are masked out).
    void slot_reset(int slot);
    // Slot-local forward_ex: incremental when pos_offset == slot_seq_len(slot)
    // and slot_seq_len(slot) > 0; otherwise that slot is reset and the sequence
    // is recomputed from position 0 (same contract as forward_ex). Returns the
    // last-position logits [vocab], or [T*vocab] when all_logits=true.
    // multi_hidden_out (optional) receives [T*W] pre-final-mixer HC stack rows.
    std::vector<float> slot_forward_ex(int slot, const std::vector<int>& token_ids,
                                       int pos_offset, bool all_logits = false,
                                       std::vector<float>* multi_hidden_out = nullptr);
    // Runs one token for each of B distinct slots in a single shared-weight
    // forward (B <= slot_capacity(), no duplicate slot ids, each slot in
    // [0, slot_capacity()), tokens/positions same length). positions[b] is the
    // absolute position of tokens[b] in slots[b]. Returns B rows of full-
    // vocabulary logits ([B][vocab], row b = slot slots[b]). Updates each
    // slot's device state and host seq_len/seq_ids (seq_len = position+1).
    // Multi-slot batches require moe_w4a8=true.
    std::vector<std::vector<float>> step_batch(const std::vector<int>& slots,
                                               const std::vector<int>& tokens,
                                               const std::vector<int>& positions,
                                               bool all_logits = true);

    // Phase 7 generic eager multi-slot / multi-token forward (slot-major row
    // layout). `slots` holds G distinct slot ids (< slot_capacity()); each
    // group runs `steps` (S >= 1) consecutive tokens; row r = g*S + t with
    // tokens/positions of length R = G*S (R <= 32, G <= slot_capacity()).
    // positions must be consecutive increasing within each group and in
    // [0, max_seq). Requires moe_w4a8=true.
    //
    // Returns:
    //   all_logits=true : [R][vocab_total] full logits for every row;
    //   all_logits=false: [G][vocab_total] logits of each group's last row
    //                     (g*S + S - 1).
    // multi_out (optional): [R * W] fp32 pre-final-mixer HC stack rows (same
    // row order) written flat.
    //
    // State: each slot's token chain advances with the group's S tokens
    // (slot_seq_ids truncated/padded with eos to positions[g*S], then the S
    // tokens appended; slot_seq_len[slot] = last position + 1); device state
    // (QSA KV, GDN conv/delta, PLE history) advances through dynamic-slot
    // gathers. Outputs are expected to match the per-token T=1 reference
    // within the device tolerance (top-1/greedy stable; maxabs reported).
    std::vector<std::vector<float>> forward_rows(
        const std::vector<int>& slots, int steps, const std::vector<int>& tokens,
        const std::vector<int>& positions, bool all_logits = false,
        std::vector<float>* multi_out = nullptr);

    // Phase 7 Core-2: multi-slot MTP K=1 verify (pair rows). G distinct slots
    // (G in [1, 4]), each group runs 2 consecutive tokens; row r = g*2 + t
    // (slot-major). tokens/positions length = 2G; positions[2g+1] must equal
    // positions[2g] + 1 and positions[2g+1] < max_seq. Requires moe_w4a8.
    //
    // logits_out is filled with [2G * vocab_total] fp32 rows (all rows);
    // multi_out (optional) with [2G * W] fp32 pre-final-mixer HC stack rows.
    // Host bookkeeping per slot: slot_seq_ids truncated/padded with eos to
    // positions[2g], then token0 and token1 appended; slot_seq_len=pos0+2.
    // Remembers the last verify (slots, pos0) for rollback_verify_keep().
    // When PROTO_PAIR_GRAPH=1, PROTO_GRAPH_SIZES carries batch bucket 8 and
    // graph capture is active, G==4 runs through the lazy captured pair-4
    // dynamic-slot ACLGraph (same staging/body as eager).
    void verify_pairs_step(const std::vector<int>& slots, const std::vector<int>& tokens,
                           const std::vector<int>& positions, std::vector<float>& logits_out,
                           std::vector<float>* multi_out = nullptr);

    // Phase 7c: same execution, host bookkeeping and last-verify record as
    // verify_pairs_step (rollback_verify_keep works immediately afterwards),
    // but skips materializing the [2G*vocab_total] fp32 logits; returns per-row
    // greedy argmax token ids [2G] scanned directly from the host fp16 logits
    // (first-max tie-break over ascending global token id, identical to
    // std::max_element on the fp32 logits / Sampler temperature<=0).
    void verify_pairs_step_argmax(const std::vector<int>& slots,
                                  const std::vector<int>& tokens,
                                  const std::vector<int>& positions,
                                  std::vector<int>& argmax_out,
                                  std::vector<float>* multi_out = nullptr);

    // Phase 7 Core-2: apply per-group rollback after verify_pairs_step.
    // keep[g] == 1 restores the post-token-0 state of slot slots[g] from the
    // per-group alt buffers (alt_gconv/alt_gdn/alt_ple_hist group g) via D2D
    // copies and truncates the host slot sequence to pos0+1; keep[g] == 2
    // keeps the live post-token-1 state (host already pos0+2). keep.size()
    // must equal the last verify group count; clears the last verify record.
    // Throws on invalid calls (no prior verify, wrong size, keep not in {1,2}).
    void rollback_verify_keep(const std::vector<int>& keep);

    // --- MTP (Phase 5A: blk.40.nextn draft block on device) ------------------
    // True when blk.40.* weights were found and packed (requires moe_w4a8).
    bool mtp_available() const;
    // Runs T draft cells (positions pos0..pos0+T-1): each cell consumes
    // multi_hidden[t] (pre-final-mixer HC stack [W]) and next_tokens[t], runs
    // hnorm/enorm + eh_proj split, one QSA/HC/W4A8-MoE layer (blk.40) and the
    // nextn.hc_head_ read -> sample_hidden[t] [H]; multi_out[t] is the pre-head
    // 4-stream stack [W]. sample_hidden/multi_out are sized T*H / T*W.
    void mtp_layer(const float* multi_hidden, const int* next_tokens, int T, int pos0,
                   std::vector<float>& sample_hidden, std::vector<float>& multi_out);
    // Main LM head (vocab-sharded across ranks) on x [T, H] -> logits [T, vocab].
    void head_logits(const float* x, int T, std::vector<float>& logits);
    // Clears the MTP QSA KV cache (all slots).
    void mtp_reset();
    // Phase 7 Core-3: clears only `slot`'s MTP QSA KV cache (all local KV
    // heads, max_seq*hd elements per head); other slots are untouched.
    // Throws if slot is out of [0, slot_capacity()); no-op when MTP unavailable.
    void mtp_reset_slot(int slot);
    // Phase 7 Core-3: batched MTP draft cells. Runs one draft cell per slot for
    // G distinct slots (G in [1, 8], G <= slot_capacity()), each with its own
    // anchor multi_hidden row (fp32 [G*W], pre-final-mixer HC stack),
    // next_tokens[g] and cell_positions[g] (MTP KV write/query position,
    // usually first_token_pos-1). Requires MTP available (moe_w4a8).
    //
    // Outputs:
    //   need_outputs=true : sample_hidden = [G*H] fp32, multi_out = [G*W] fp32
    //     (multi_out has the same pre-hc-head 4-stream stack semantics as
    //     mtp_layer's multi_out; rows are slot-major g).
    //   need_outputs=false: sample_hidden/multi_out are left untouched (may be
    //     empty). If logits_out == nullptr this is the KV-only warm fast path:
    //     it only computes through the QSA K/V scatter (HC attn read, qkv
    //     projection/norm/rope, KV scatter) and skips attention output and the
    //     whole ffn/MoE/hc_head; the scattered MTP KV is bit-identical to the
    //     full cell path.
    //   logits_out != nullptr: fills [G*vocab_total] fp32 with the main LM head
    //     applied to each row's sample_hidden (head matmul M=G + D2H + per-rank
    //     vocab concatenation); forces the full cell computation.
    //
    // Note: this call overwrites the shared H2D staging buffers (rope/mask/
    // kv_idx/embed/ple) and main row scratch; callers must re-stage main-model
    // inputs as usual before the next forward/graph replay (all existing main
    // entry points already re-stage every call).
    void mtp_cells_batch(const std::vector<int>& slots, const float* multi_hidden,
                         const int* next_tokens, const int* cell_positions,
                         std::vector<float>& sample_hidden, std::vector<float>& multi_out,
                         std::vector<float>* logits_out = nullptr,
                         bool need_outputs = true);

    // Phase 7c/8-B: same execution/validation/state as mtp_cells_batch with
    // need_outputs=true and logits_out=nullptr, except it always runs the head
    // matmul and fills argmax_out [G] via per-rank device topk(k=2) + small
    // D2H merge (automatic fallback to legacy full-logits D2H + host scan on
    // topk failure/tie/non-finite values; same tie-break as above) instead of
    // materializing [G*vocab_total] fp32 logits.
    // sample_hidden [G*H] and multi_out [G*W] are still filled fp32.
    void mtp_cells_batch_argmax(const std::vector<int>& slots, const float* multi_hidden,
                                const int* next_tokens, const int* cell_positions,
                                std::vector<float>& sample_hidden,
                                std::vector<float>& multi_out,
                                std::vector<int>& argmax_out);

    // Phase 12B: chained K-step MTP draft with device-to-device multi_hidden
    // handoff across steps k=0..K-1 (zero intermediate multi/sample D2H/H2D
    // round-trips; only final step's multi_out is copied D2H on rank 0 if
    // last_multi_out != nullptr). drafts_out is step-major [K * G].
    void mtp_draft_chain_argmax(const std::vector<int>& slots, const float* anchor_multi,
                                const int* first_tokens, const int* first_cell_positions, int K,
                                std::vector<int>& drafts_out,
                                std::vector<float>* last_multi_out = nullptr);

    // Phase 9: single-slot T=2 verify with device topk(k=2) argmax fast path.
    // Same state/checkpoint semantics as forward_ex(ids, pos, true, multi, true)
    // for T==2, reusing the T=2 ACLGraph bucket and returning argmax_out [2]
    // without materializing full [2*vocab] logits (auto-fallback on tie/NaN).
    void verify_t2_slot0_argmax(const std::vector<int>& token_ids, int pos_offset,
                                std::vector<float>* multi_hidden_out,
                                std::vector<int>& argmax_out);

    // Multimodal embedding override: replaces the token embedding at each
    // given sequence position `positions[i]` with `embeds_flat[i*H .. (i+1)*H)`
    // (broadcast across all HC streams). Cleared automatically on slot_reset().
    void set_slot_embed_overrides(int slot, const std::vector<int>& positions,
                                  const std::vector<float>& embeds_flat);
    void clear_slot_embed_overrides(int slot);

    // --- prefix cache / session hydration (lossless state snapshot) --------
    struct SlotStateSnapshot {
        int seq_len = 0;
        bool kv_i8 = false;
        bool has_mtp = false;
        std::string fingerprint;
        std::vector<int> token_ids;
        struct RankBlob {
            std::vector<uint8_t> gconv;
            std::vector<uint8_t> gdn;
            std::vector<uint8_t> ple_hist;
            std::vector<uint8_t> kv_k;
            std::vector<uint8_t> kv_v;
            std::vector<uint8_t> kv_ks;
            std::vector<uint8_t> kv_vs;
            std::vector<uint8_t> mtp_kv_k;
            std::vector<uint8_t> mtp_kv_v;
            std::vector<uint8_t> mtp_kv_ks;
            std::vector<uint8_t> mtp_kv_vs;
        };
        std::vector<RankBlob> ranks;
        std::vector<float> last_logits;
        std::vector<float> spec_anchor;
        size_t total_bytes() const {
            size_t b = token_ids.size() * sizeof(int) +
                       last_logits.size() * sizeof(float) +
                       spec_anchor.size() * sizeof(float);
            for (const auto& r : ranks) {
                b += r.gconv.size() + r.gdn.size() + r.ple_hist.size() +
                     r.kv_k.size() + r.kv_v.size() + r.kv_ks.size() + r.kv_vs.size() +
                     r.mtp_kv_k.size() + r.mtp_kv_v.size() + r.mtp_kv_ks.size() + r.mtp_kv_vs.size();
            }
            return b;
        }
    };
    std::string state_fingerprint() const;
    bool save_slot_snapshot(int slot, SlotStateSnapshot& out, bool include_mtp = false);
    bool restore_slot_snapshot(int slot, const SlotStateSnapshot& snap);

    // --- diagnostics -------------------------------------------------------
    const StageProfile& last_profile() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace proto::models
