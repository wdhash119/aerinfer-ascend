// proto/runtime/scheduler.cpp — Phase 7c continuous-batching scheduler:
//   * chunked multi-token prefill (DeviceQwen4Executor::forward_rows): every
//     iteration advances one chunk for EACH prefilling request (round-robin
//     slot order, at most one chunk per slot per iteration) so short prompts
//     finish in a single iteration and long prompts still let decoding advance;
//   * batched MTP warm: after the prefill round, all spec_active && !warmed
//     requests are warmed together, per cell position t across slots
//     (mtp_cells_batch, need_outputs=false kv-only), then prompt_multi freed;
//   * greedy requests with effective spec_k == 1 run multi-slot MTP K=1
//     speculative decode: waves of up to 4 real slots padded with dummy slots
//     to 4. With simple greedy (temperature <= 0 && repeat_penalty == 1, i.e.
//     Sampler::sample is a pure argmax) draft/verify use the argmax device APIs
//     (mtp_cells_batch_argmax / verify_pairs_step_argmax) and persistent
//     scheduler buffers; other greedy requests (repeat_penalty != 1) fall back
//     to full logits + Sampler. A single active request on slot 0 runs the
//     legacy slot-0 T=2 verify fast path (forward_ex/mtp_layer/head_logits/
//     rollback_after_verify), mirroring SpecRunnerT K=1;
//   * plain decode (non-greedy, --spec-k 0 or spec_k != 1) uses step_batch /
//     legacy slot-0 forward_ex.
#include "proto/runtime/scheduler.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <deque>
#include <future>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace proto::runtime {

namespace {

// Batch ACLGraph width selected through PROTO_GRAPH_SIZES (values >= 3 are the
// multi-slot batch bucket; width N requires the exact slot set {0..N-1}).
int parse_batch_bucket() {
    const char* gs = std::getenv("PROTO_GRAPH_SIZES");
    if (!gs || !*gs) return 0;
    const std::string str(gs);
    size_t pos = 0;
    int width = 0;
    while (pos <= str.size()) {
        const size_t comma = str.find(',', pos);
        const std::string tok =
            str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) {
            const int v = std::atoi(tok.c_str());
            if (v >= 3 && v <= 16) width = v;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return width;
}

bool env_is_one(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1' && e[1] == '\0';
}

int parse_int_env(const char* name, int def) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    char* endp = nullptr;
    const long v = std::strtol(e, &endp, 10);
    if (endp == e) return def;
    return static_cast<int>(v);
}

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

std::string fmt_rate(double rate) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.1f", rate);
    return b;
}

// Minimum spacing between prefill progress lines (per request / batch).
constexpr double kPrefillLogMs = 1000.0;

std::string join_ints(const std::vector<int>& v, size_t n) {
    std::string s;
    for (size_t i = 0; i < n && i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s;
}

}  // namespace

// ===========================================================================
// Scheduler::Impl
// ===========================================================================

struct Scheduler::Impl {
    struct Req {
        uint64_t id = 0;
        std::vector<int> prompt_ids;
        std::vector<int> embed_override_positions;
        std::vector<float> embed_override_data;
        SamplingParams params;
        std::function<void(const std::string&)> on_token;
        std::function<bool()> should_abort;
        std::mt19937 rng;
        std::vector<int> generated;  // prompt + generated (sampler history)
        std::string text_acc;
        int prompt_len = 0;
        int slot = -1;
        int prefill_done = 0;  // prompt tokens consumed so far
        bool prefill_finished = false;
        int feed_token = -1;  // last generated token to feed in the next step
        int feed_pos = 0;     // its position
        bool aborted = false;
        bool finished = false;
        std::string finish_reason;
        std::string stop_sequence;
        std::promise<GenerateResult> promise;

        // --- Phase 7 MTP K=1 speculative decode state (greedy only) ---------
        // spec_eligible: params.temperature <= 0 && scheduler spec mode (fixed
        // at admission). spec_active: prefill done and the spec state below is
        // initialized. spec_warmed: MTP KV warmed over the prompt.
        bool spec_eligible = false;
        bool spec_active = false;
        bool spec_warmed = false;
        int prompt_multi_base = 0;        // first prompt token index stored in prompt_multi
        std::vector<float> prompt_multi;  // [(prefill_done - prompt_multi_base) * W] during prefill
        std::vector<float> spec_anchor;   // [W] main hidden at spec_pos-1
        int spec_first_token = -1;        // u at spec_pos
        int spec_pos = 0;                 // position of spec_first_token
        int spec_draft = -1;              // last draft0 token (diagnostics)
        int spec_drafts[8] = {-1, -1, -1, -1, -1, -1, -1, -1};  // K-step drafts (Phase 13)
        int spec_draft_row = -1;          // row in Phase-8c batched draft outputs
        std::chrono::steady_clock::time_point t_admit{}, t_first_tok{};
        std::chrono::steady_clock::time_point t_last_pf_log{};  // prefill progress log throttle
        bool has_first_tok = false;
        int64_t spec_drafted = 0, spec_accepted = 0;
        std::vector<float> cached_last_logits;
        std::shared_ptr<models::DeviceQwen4Executor::SlotStateSnapshot> exact_hit_snap;
        bool need_prefix_save = false;
    };

    models::DeviceQwen4Executor& ex;
    const BpeTokenizer& tok;
    int spec_tokens = 0;        // requested spec k (0..3); only K=1 uses MTP here
    bool spec_mode_ = false;    // spec_tokens == 1 && MTP available
    uint32_t master_seed = 0;
    std::function<uint32_t(const SamplingParams&)> seed_fn;
    int nslots = 1;
    int batch_width = 0;   // width of the executor's batch ACLGraph bucket (0 = none)
    bool pair_graph_ = false;  // PROTO_PAIR_GRAPH=1: bucket N is the pair-4 verify graph
    int W_ = 0;            // pre-final-mixer HC stack width (hc_count * hidden_size)
    int H_ = 0;            // model hidden size
    int vocab_ = 0;        // total vocabulary
    int max_seq_ = 4096;   // device KV capacity (PROTO_DEVICE_MAX_SEQ / default 4096)
    // Synthetic dummy positions stay bounded (the device KV cache is max_seq
    // deep); a dummy slot is reset once its next position would reach the cap.
    int dummy_cap_ = 1024;
    int prefill_chunk = 32;  // PROTO_PREFILL_CHUNK (1..256)
    bool prefill_chunk_adaptive_ = true;  // Phase 16A: scale chunk up to min(256/G, max) for low-G long prompts
    int prefill_chunk_max_ = 128;         // PROTO_PREFILL_CHUNK_MAX (32..256)
    bool batch_prefill_ = true;  // Phase 10B: batch multi-slot prefill (PROTO_BATCH_PREFILL=0|1)
    int pair_max_g_ = 8;     // Phase 10: max groups per verify wave (PROTO_PAIR_MAX_G, 4 or 8)
    bool pair_g2_ = true;    // Phase 10: allow pair-2 graph for G_real<=2 (PROTO_PAIR_G2=0|1)
    int single_spec_k_ = 4;      // Phase 10C/11B/13: c=1 spec K (PROTO_SINGLE_SPEC_K, 1..7)
    int multi_spec_k_ = 4;       // Phase 11A/11B/13: multi-slot spec K (PROTO_MULTI_SPEC_K, 1..6)
    int multi_spec_k2_max_g_ = 4;  // Phase 11A: max G_total using K=2 (PROTO_MULTI_SPEC_K2_MAX_G)
    int multi_spec_k3_max_g_ = 4;  // Phase 11B/13: max G_total using K=3 (PROTO_MULTI_SPEC_K3_MAX_G)
    int multi_spec_k4_max_g_ = 2;  // Phase 13: max G_total using K=4 (PROTO_MULTI_SPEC_K4_MAX_G)
    int multi_spec_k5_max_g_ = 0;  // Phase 13: max G_total using K=5 (PROTO_MULTI_SPEC_K5_MAX_G)
    bool mtp_chain_ = true;        // Phase 12B: chained D2D MTP draft (PROTO_MTP_CHAIN=0|1)
    int mtp_warm_cap_ = 256;       // max tail prompt cells warmed for MTP (-1 = full, 0 = skip)
    bool prefix_cache_ = true;     // PROTO_PREFIX_CACHE=1 (lossless Host-RAM prefix / session hydration)
    size_t prefix_cache_max_bytes_ = 32ULL << 30;  // PROTO_PREFIX_CACHE_MB (default 32 GiB)
    int prefix_min_tokens_ = 64;   // PROTO_PREFIX_MIN_TOKENS
    std::string hydration_dir_;    // PROTO_HYDRATION_DIR (optional disk persistence)
    std::deque<std::shared_ptr<models::DeviceQwen4Executor::SlotStateSnapshot>> prefix_lru_;
    size_t prefix_cache_bytes_ = 0;
    float spec_lossy_g_ = 0.0f;    // OPT-IN LOSSY ONLY (PROTO_SPEC_LOSSY_G, default 0 = strictly lossless)
    bool trace = false;      // PROTO_SCHED_TRACE=1
    bool status_log_ = true; // PROTO_SCHED_LOG=0 to disable
    int status_interval_ms_ = 5000;  // PROTO_SCHED_STATUS_MS (default 5000)
    std::chrono::steady_clock::time_point last_status_t_{};
    int64_t status_decode_toks_ = 0, status_drafted_ = 0, status_accepted_ = 0;
    int64_t status_prefill_toks_ = 0;
    std::chrono::steady_clock::time_point last_pf_batch_log_t_{};
    int prefill_cursor = 0;  // round-robin cursor over slots for prefill chunks

    std::vector<int> free_slots;  // ascending: smallest slot id reused first
    std::vector<char> dummy_active;  // dummy state valid at dummy_pos[slot]
    std::vector<int> dummy_pos;
    std::vector<std::shared_ptr<Req>> active;  // scheduler thread only
    std::deque<std::shared_ptr<Req>> pending;  // guarded by mu
    std::mutex mu;
    std::condition_variable cv;
    bool stop_flag = false;
    bool started = false;
    std::thread thread;
    uint64_t next_id = 0;

    // --- persistent scratch buffers (Phase 7c: no per-wave allocation) -----
    // Prefill chunk staging.
    std::vector<int> prefill_toks_;
    std::vector<int> prefill_pos_;
    std::vector<int> one_slot_;
    std::vector<float> multi_tmp_;  // [n*W] forward_rows multi_out
    // Batched MTP warm staging (per cell position t across ready slots).
    std::vector<int> warm_slots_;
    std::vector<int> warm_toks_;
    std::vector<int> warm_pos_;
    std::vector<float> warm_multi_;  // [G*W]
    std::vector<float> warm_sh_;     // untouched (kv-only)
    std::vector<float> warm_mo_;     // untouched (kv-only)
    // Spec wave staging / outputs.
    std::vector<int> wave_real_slots_;
    std::vector<int> wave_cell_pos_;
    std::vector<int> wave_cell_tok_;
    std::vector<int> wave_drafts_;
    std::vector<float> wave_anchors_;  // [G_real*W]
    std::vector<float> draft_sample_;  // [G_real*H]
    std::vector<float> draft_multi_;   // [G_real*W]
    std::vector<float> draft_multi2_;  // [G_real*W] Phase 11A K=2 second draft multi
    std::vector<float> draft_logits_;  // [G_real*V] fallback only
    std::vector<int> draft_argmax_;    // [G_real] simple path
    std::vector<int> wave_slots_;      // verify slots [G4]
    std::vector<int> wave_tokens_;     // [2*G4]
    std::vector<int> wave_positions_;  // [2*G4]
    std::vector<int> wave_argmax_;     // [2*G4] simple path
    std::vector<float> wave_multi_;    // [2*G4*W]
    std::vector<float> wave_logits_;   // [2*G4*V] fallback only
    std::vector<int> wave_keep_;       // [G4]
    std::vector<int> wave_acc_;        // [G_real]
    std::vector<int> wave_corr_;       // [G_real]
    std::vector<int> wave_old_pos_;    // [G_real] pre-round spec_pos (trace)
    std::vector<int> wave_dslots_;     // dummy slots picked for a wave
    std::vector<Req*> wave_reqs_;      // up to 4 real requests of a wave
    std::vector<Req*> wave_ready_;     // ready spec requests for this iteration
    // Phase 8-C: cross-wave batched draft/paste staging (G_total <= 8).
    std::vector<Req*> all_real_;       // every real slot of every wave (wave-major)
    std::vector<int> batch_wave_ends_; // cumulative end index of each wave
    std::vector<int> batch_slots_;
    std::vector<int> batch_cell_pos_;
    std::vector<int> batch_cell_tok_;
    std::vector<float> batch_anchors_; // [G_total*W]
    int batch_gtotal_ = 0;
    std::vector<int> hist_buf_;        // fallback row1 sampler history (+draft)
    std::vector<int> paste_slots_;
    std::vector<int> paste_toks_;
    std::vector<int> paste_cells_;
    std::vector<float> paste_mprev_;   // [G*W]
    std::vector<float> paste_sh_;
    std::vector<float> paste_mo_;
    // c=1 fast path (slot-0 T=2/3 argmax + batched MTP argmax/kv-only) output buffers.
    std::vector<float> fast_sh_;
    std::vector<float> fast_multi_;
    std::vector<float> fast_multi2_;
    std::vector<float> fast_logits_;
    std::vector<float> fast_vmulti_;
    std::vector<int> fast_draft_argmax_;
    std::vector<int> fast_verify_argmax_;
    // Fallback single-row sampler scratch.
    std::vector<float> sample_lg_;

    Impl(models::DeviceQwen4Executor& ex_, const BpeTokenizer& tok_, int spec_tokens_,
         uint32_t master_seed_,
         std::function<uint32_t(const SamplingParams&)> seed_fn_)
        : ex(ex_), tok(tok_), spec_tokens(spec_tokens_), master_seed(master_seed_),
          seed_fn(std::move(seed_fn_)) {
        const int cap = ex.slot_capacity();
        nslots = std::min(cap > 0 ? cap : 1, 16);
        if (nslots < 1) nslots = 1;
        batch_width = parse_batch_bucket();
        if (batch_width > nslots) batch_width = 0;
        pair_graph_ = env_is_one("PROTO_PAIR_GRAPH");
        const auto& cfg = ex.config();
        W_ = static_cast<int>(cfg.hc_count) * static_cast<int>(cfg.hidden_size);
        H_ = static_cast<int>(cfg.hidden_size);
        vocab_ = static_cast<int>(cfg.vocab_size);
        if (W_ <= 0 || H_ <= 0 || vocab_ <= 0) {
            throw std::runtime_error("scheduler: invalid model config (W/H/vocab)");
        }
        max_seq_ = ex.max_seq_len();
        if (max_seq_ <= 0) max_seq_ = parse_int_env("PROTO_DEVICE_MAX_SEQ", 4096);
        if (max_seq_ <= 0) max_seq_ = 4096;
        dummy_active.assign(static_cast<size_t>(nslots), 0);
        dummy_pos.assign(static_cast<size_t>(nslots), 0);
        for (int s = 0; s < nslots; ++s) free_slots.push_back(s);

        const char* env_pc = std::getenv("PROTO_PREFILL_CHUNK");
        const bool pc_explicit = (env_pc && *env_pc);
        prefill_chunk = parse_int_env("PROTO_PREFILL_CHUNK", 32);
        if (prefill_chunk < 1) prefill_chunk = 1;
        if (prefill_chunk > 2048) prefill_chunk = 2048;
        prefill_chunk_adaptive_ =
            !pc_explicit && (parse_int_env("PROTO_PREFILL_CHUNK_ADAPTIVE", 1) != 0);
        prefill_chunk_max_ = parse_int_env("PROTO_PREFILL_CHUNK_MAX", 128);
        if (prefill_chunk_max_ < 32) prefill_chunk_max_ = 32;
        if (prefill_chunk_max_ > 2048) prefill_chunk_max_ = 2048;
        batch_prefill_ = (parse_int_env("PROTO_BATCH_PREFILL", 1) != 0);
        pair_max_g_ = parse_int_env("PROTO_PAIR_MAX_G", 16);
        if (pair_max_g_ > 16) pair_max_g_ = 16;
        if (pair_max_g_ < 4) pair_max_g_ = 4;
        if (pair_max_g_ > nslots) pair_max_g_ = nslots;
        pair_g2_ = (parse_int_env("PROTO_PAIR_G2", 1) != 0);
        single_spec_k_ = parse_int_env("PROTO_SINGLE_SPEC_K", 4);
        if (single_spec_k_ < 1) single_spec_k_ = 1;
        if (single_spec_k_ > 7) single_spec_k_ = 7;
        multi_spec_k_ = parse_int_env("PROTO_MULTI_SPEC_K", 4);
        if (multi_spec_k_ < 1) multi_spec_k_ = 1;
        if (multi_spec_k_ > 6) multi_spec_k_ = 6;
        multi_spec_k2_max_g_ = parse_int_env("PROTO_MULTI_SPEC_K2_MAX_G", 8);
        if (multi_spec_k2_max_g_ < 0) multi_spec_k2_max_g_ = 0;
        multi_spec_k3_max_g_ = parse_int_env("PROTO_MULTI_SPEC_K3_MAX_G", 8);
        if (multi_spec_k3_max_g_ < 0) multi_spec_k3_max_g_ = 0;
        multi_spec_k4_max_g_ = parse_int_env("PROTO_MULTI_SPEC_K4_MAX_G", 2);
        if (multi_spec_k4_max_g_ < 0) multi_spec_k4_max_g_ = 0;
        multi_spec_k5_max_g_ = parse_int_env("PROTO_MULTI_SPEC_K5_MAX_G", 0);
        if (multi_spec_k5_max_g_ < 0) multi_spec_k5_max_g_ = 0;
        mtp_chain_ = (parse_int_env("PROTO_MTP_CHAIN", 1) != 0);
        mtp_warm_cap_ = parse_int_env("PROTO_MTP_WARM_CAP", 256);
        if (mtp_warm_cap_ < -1) mtp_warm_cap_ = -1;
        prefix_cache_ = (parse_int_env("PROTO_PREFIX_CACHE", 1) != 0);
        {
            const int mb = parse_int_env("PROTO_PREFIX_CACHE_MB", 32768);
            prefix_cache_max_bytes_ = static_cast<size_t>(std::max(64, mb)) << 20;
        }
        prefix_min_tokens_ = std::max(16, parse_int_env("PROTO_PREFIX_MIN_TOKENS", 64));
        if (const char* hd = std::getenv("PROTO_HYDRATION_DIR"); hd && *hd) {
            hydration_dir_ = hd;
            std::error_code ec;
            std::filesystem::create_directories(hydration_dir_, ec);
        }
        if (const char* lg = std::getenv("PROTO_SPEC_LOSSY_G"); lg && *lg) {
            spec_lossy_g_ = std::max(0.0f, static_cast<float>(std::atof(lg)));
            if (spec_lossy_g_ > 0.0f) {
                LOG_WARN("scheduler: OPT-IN LOSSY speculative verification active (PROTO_SPEC_LOSSY_G=" +
                         std::to_string(spec_lossy_g_) + ")");
            }
        }
        {
            int cap_pos = parse_int_env("PROTO_DUMMY_CAP", 1024);
            if (cap_pos < 4) cap_pos = 1024;
            cap_pos -= (cap_pos % 2);  // even: pair waves advance by 2
            if (cap_pos < 4) cap_pos = 4;
            dummy_cap_ = cap_pos;
        }
        trace = env_is_one("PROTO_SCHED_TRACE");
        if (const char* sl = std::getenv("PROTO_SCHED_LOG")) status_log_ = (std::atoi(sl) != 0);
        status_interval_ms_ = parse_int_env("PROTO_SCHED_STATUS_MS", 5000);
        if (status_interval_ms_ < 100) status_interval_ms_ = 5000;
        last_status_t_ = std::chrono::steady_clock::now();
        last_pf_batch_log_t_ = last_status_t_;

        // Reserve persistent buffers once (steady-state waves never allocate).
        prefill_toks_.reserve(256);
        prefill_pos_.reserve(256);
        one_slot_.reserve(8);
        warm_slots_.reserve(8);
        warm_toks_.reserve(8);
        warm_pos_.reserve(8);
        warm_multi_.reserve(static_cast<size_t>(8) * W_);
        wave_real_slots_.reserve(4);
        wave_cell_pos_.reserve(4);
        wave_cell_tok_.reserve(4);
        wave_drafts_.reserve(4);
        wave_anchors_.reserve(static_cast<size_t>(4) * W_);
        draft_sample_.reserve(static_cast<size_t>(8) * H_);
        draft_multi_.reserve(static_cast<size_t>(8) * W_);
        draft_argmax_.reserve(8);
        wave_slots_.reserve(4);
        wave_tokens_.reserve(8);
        wave_positions_.reserve(8);
        wave_argmax_.reserve(8);
        wave_multi_.reserve(static_cast<size_t>(8) * W_);
        wave_keep_.reserve(4);
        wave_acc_.reserve(4);
        wave_corr_.reserve(4);
        wave_old_pos_.reserve(4);
        wave_dslots_.reserve(4);
        wave_reqs_.reserve(4);
        wave_ready_.reserve(8);
        all_real_.reserve(8);
        batch_wave_ends_.reserve(4);
        batch_slots_.reserve(8);
        batch_cell_pos_.reserve(8);
        batch_cell_tok_.reserve(8);
        batch_anchors_.reserve(static_cast<size_t>(8) * W_);
        hist_buf_.reserve(1024);
        paste_slots_.reserve(8);
        paste_toks_.reserve(8);
        paste_cells_.reserve(8);
        paste_mprev_.reserve(static_cast<size_t>(8) * W_);
        paste_sh_.reserve(static_cast<size_t>(8) * H_);
        paste_mo_.reserve(static_cast<size_t>(8) * W_);
        fast_sh_.reserve(H_);
        fast_multi_.reserve(W_);
        fast_multi2_.reserve(W_);
        fast_vmulti_.reserve(static_cast<size_t>(3) * W_);
        sample_lg_.reserve(vocab_);

        spec_mode_ = (spec_tokens == 1) && ex.mtp_available();
        if (spec_tokens == 1 && !spec_mode_) {
            LOG_WARN("scheduler: MTP K=1 requested but the executor has no draft block; "
                     "running plain batched decode");
        } else if (spec_tokens > 1) {
            LOG_INFO("scheduler: spec_k=" + std::to_string(spec_tokens) +
                     " is not used by the continuous-batching scheduler; running plain batched "
                     "decode (use --spec-k 1 for scheduler MTP)");
        }
        LOG_INFO("scheduler: slots=" + std::to_string(nslots) + " prefill_chunk=" +
                 std::to_string(prefill_chunk) + " dummy_cap=" + std::to_string(dummy_cap_) +
                 " spec_k=" + std::to_string(spec_tokens) +
                 " sched_mtp=" + std::to_string(spec_mode_ ? 1 : 0) +
                 " mtp_warm_cap=" + std::to_string(mtp_warm_cap_) +
                 " pair_graph=" + std::to_string(pair_graph_ ? 1 : 0) +
                 " trace=" + std::to_string(trace ? 1 : 0));
    }

    void start() {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (started) return;
            started = true;
        }
        thread = std::thread([this] { thread_main(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_flag = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();

        std::deque<std::shared_ptr<Req>> pend;
        {
            std::lock_guard<std::mutex> lk(mu);
            pend.swap(pending);
        }
        for (auto& r : pend) {
            if (r->finished) continue;
            r->aborted = true;
            r->finish_reason = "abort";
            r->finished = true;
            try {
                r->promise.set_value(make_result(*r));
            } catch (...) {
            }
        }
        for (auto& r : active) {
            if (r->finished) continue;
            r->aborted = true;
            r->finish_reason = "abort";
            r->finished = true;
            try {
                r->promise.set_value(make_result(*r));
            } catch (...) {
            }
        }
        active.clear();
        free_slots.clear();
        for (int s = 0; s < nslots; ++s) free_slots.push_back(s);
        std::fill(dummy_active.begin(), dummy_active.end(), 0);
        std::fill(dummy_pos.begin(), dummy_pos.end(), 0);
    }

    GenerateResult make_result(const Req& r) const {
        GenerateResult res;
        res.text = r.text_acc;
        const size_t P = static_cast<size_t>(r.prompt_len);
        if (r.generated.size() > P) {
            res.token_ids.assign(r.generated.begin() + static_cast<long>(P), r.generated.end());
        }
        res.prompt_tokens = r.prompt_len;
        res.completion_tokens = static_cast<int>(res.token_ids.size());
        res.aborted = r.aborted;
        res.finish_reason =
            r.finish_reason.empty() ? (r.aborted ? std::string("abort") : std::string("stop"))
                                    : r.finish_reason;
        res.stop_sequence = r.stop_sequence;
        return res;
    }

    GenerateResult run(std::vector<int> prompt_ids, const SamplingParams& params,
                       const std::function<void(const std::string&)>& on_token,
                       const std::function<bool()>& should_abort,
                       std::vector<int> embed_override_positions = {},
                       std::vector<float> embed_override_data = {}) {
        auto r = std::make_shared<Req>();
        r->prompt_ids = std::move(prompt_ids);
        r->embed_override_positions = std::move(embed_override_positions);
        r->embed_override_data = std::move(embed_override_data);
        r->prompt_len = static_cast<int>(r->prompt_ids.size());
        r->params = params;
        r->on_token = on_token;
        r->should_abort = should_abort;
        r->generated = r->prompt_ids;
        const uint32_t seed = seed_fn ? seed_fn(params) : master_seed;
        r->rng.seed(static_cast<std::mt19937::result_type>(seed));

        // Empty prompt or zero token budget: same empty-result semantics as the
        // serial loop (no forward needed).
        if (r->prompt_len <= 0 || params.max_tokens <= 0) {
            r->finish_reason = "stop";
            r->finished = true;
            return make_result(*r);
        }

        auto fut = r->promise.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stop_flag) {
                r->aborted = true;
                r->finish_reason = "abort";
                r->finished = true;
                return make_result(*r);
            }
            r->id = ++next_id;
            pending.push_back(r);
        }
        cv.notify_one();
        return fut.get();
    }

    // --- scheduler thread --------------------------------------------------
    void thread_main() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this] {
                    return stop_flag || !pending.empty() || !active.empty();
                });
                if (stop_flag) break;
            }
            try {
                step_iteration();
            } catch (const std::exception& e) {
                LOG_ERROR(std::string("scheduler: step error: ") + e.what());
                fail_all(std::string("scheduler: ") + e.what());
            } catch (...) {
                LOG_ERROR("scheduler: unknown step error");
                fail_all("scheduler: unknown error");
            }
        }
    }

    void mark_abort(Req& r) {
        r.aborted = true;
        r.finish_reason = "abort";
        r.finished = true;
    }

    void mark_length(Req& r) {
        r.finish_reason = "length";
        r.finished = true;
    }

    void release_prompt_multi(Req& r) {
        if (!r.prompt_multi.empty()) {
            r.prompt_multi.clear();
            r.prompt_multi.shrink_to_fit();
        }
    }

    void step_iteration() {
        // 1) Mark aborted active requests and abort queued pending ones.
        for (auto& r : active) {
            if (!r->finished && r->should_abort && r->should_abort()) mark_abort(*r);
        }
        sweep_pending_aborts();

        // 2) Admit pending requests into every free slot so they can be batched
        //    together with the already-active requests.
        admit_pending();

        // 3) Prefill: one chunk for EACH prefilling request this iteration
        //    (round-robin slot order), then batch-warm all newly ready spec
        //    requests, then decode: plain (step_batch / T=1 graph) followed by
        //    spec waves (or the c=1 slot-0 T=2 fast path).
        if (!active.empty()) {
            prefill_round();
            warm_ready_specs();
            plain_decode_step();
            bool fast = false;
            if (active.size() == 1) {
                Req& r = *active[0];
                if (!r.finished && r.prefill_finished && r.spec_active && r.spec_warmed &&
                    r.slot == 0) {
                    if (r.spec_pos + 1 >= max_seq_) {
                        mark_length(r);
                    } else if (r.should_abort && r.should_abort()) {
                        mark_abort(r);
                    } else {
                        spec_single_fast_path(r);
                    }
                    fast = true;
                }
            }
            if (!fast) process_spec_waves();
        }

        // 4) Deliver finished requests and recycle their slots.
        reap_finished();
        maybe_log_status();
    }

    // Clears one slot's main-model state (GDN/conv/PLE/host seq) and its MTP
    // K/V cache, and invalidates any dummy bookkeeping.
    void reset_slot_device(int slot) {
        ex.slot_reset(slot);
        if (ex.mtp_available()) ex.mtp_reset_slot(slot);
        dummy_active[static_cast<size_t>(slot)] = 0;
        dummy_pos[static_cast<size_t>(slot)] = 0;
    }

    static uint64_t hash_tokens_fnv1a(const std::vector<int>& ids, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(ids[i]));
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    }

    static bool write_vec_bin(std::ofstream& f, const std::vector<uint8_t>& v) {
        uint64_t n = v.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        if (n > 0) f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n));
        return f.good();
    }
    static bool read_vec_bin(std::ifstream& f, std::vector<uint8_t>& v) {
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        if (!f.good() || n > (4ULL << 30)) return false;
        v.resize(static_cast<size_t>(n));
        if (n > 0) f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n));
        return f.good();
    }

    void save_snap_to_disk(const models::DeviceQwen4Executor::SlotStateSnapshot& snap) {
        if (hydration_dir_.empty()) return;
        const uint64_t h = hash_tokens_fnv1a(snap.token_ids, snap.token_ids.size());
        char fname[128];
        std::snprintf(fname, sizeof(fname), "snap_%d_%016llx.aersnp", snap.seq_len,
                      static_cast<unsigned long long>(h));
        const std::string final_p = hydration_dir_ + "/" + fname;
        const std::string tmp_p = final_p + ".tmp";
        std::ofstream f(tmp_p, std::ios::binary | std::ios::trunc);
        if (!f) return;
        const char magic[8] = {'A','E','R','S','N','P','0','1'};
        f.write(magic, 8);
        uint32_t slen = static_cast<uint32_t>(snap.seq_len);
        uint32_t flags = (snap.kv_i8 ? 1u : 0u) | (snap.has_mtp ? 2u : 0u);
        uint32_t nranks = static_cast<uint32_t>(snap.ranks.size());
        uint32_t fplen = static_cast<uint32_t>(snap.fingerprint.size());
        f.write(reinterpret_cast<const char*>(&slen), 4);
        f.write(reinterpret_cast<const char*>(&flags), 4);
        f.write(reinterpret_cast<const char*>(&nranks), 4);
        f.write(reinterpret_cast<const char*>(&fplen), 4);
        f.write(snap.fingerprint.data(), fplen);
        uint64_t nt = snap.token_ids.size();
        f.write(reinterpret_cast<const char*>(&nt), 8);
        f.write(reinterpret_cast<const char*>(snap.token_ids.data()), static_cast<std::streamsize>(nt * 4));
        uint64_t nl = snap.last_logits.size(), na = snap.spec_anchor.size();
        f.write(reinterpret_cast<const char*>(&nl), 8);
        if (nl) f.write(reinterpret_cast<const char*>(snap.last_logits.data()), static_cast<std::streamsize>(nl * 4));
        f.write(reinterpret_cast<const char*>(&na), 8);
        if (na) f.write(reinterpret_cast<const char*>(snap.spec_anchor.data()), static_cast<std::streamsize>(na * 4));
        for (const auto& rb : snap.ranks) {
            if (!write_vec_bin(f, rb.gconv) || !write_vec_bin(f, rb.gdn) ||
                !write_vec_bin(f, rb.ple_hist) || !write_vec_bin(f, rb.kv_k) ||
                !write_vec_bin(f, rb.kv_v) || !write_vec_bin(f, rb.kv_ks) ||
                !write_vec_bin(f, rb.kv_vs) || !write_vec_bin(f, rb.mtp_kv_k) ||
                !write_vec_bin(f, rb.mtp_kv_v) || !write_vec_bin(f, rb.mtp_kv_ks) ||
                !write_vec_bin(f, rb.mtp_kv_vs)) {
                f.close();
                std::error_code ec;
                std::filesystem::remove(tmp_p, ec);
                return;
            }
        }
        f.flush();
        if (!f.good()) {
            f.close();
            std::error_code ec;
            std::filesystem::remove(tmp_p, ec);
            return;
        }
        f.close();
        std::error_code ec;
        std::filesystem::rename(tmp_p, final_p, ec);
    }

    std::shared_ptr<models::DeviceQwen4Executor::SlotStateSnapshot> try_load_snap_from_disk(
        const std::vector<int>& prompt_ids) {
        if (hydration_dir_.empty()) return nullptr;
        const uint64_t h = hash_tokens_fnv1a(prompt_ids, prompt_ids.size());
        char fname[128];
        std::snprintf(fname, sizeof(fname), "snap_%zu_%016llx.aersnp", prompt_ids.size(),
                      static_cast<unsigned long long>(h));
        const std::string p = hydration_dir_ + "/" + fname;
        std::ifstream f(p, std::ios::binary);
        if (!f) return nullptr;
        char magic[8] = {};
        f.read(magic, 8);
        if (std::memcmp(magic, "AERSNP01", 8) != 0) return nullptr;
        uint32_t slen = 0, flags = 0, nranks = 0, fplen = 0;
        f.read(reinterpret_cast<char*>(&slen), 4);
        f.read(reinterpret_cast<char*>(&flags), 4);
        f.read(reinterpret_cast<char*>(&nranks), 4);
        f.read(reinterpret_cast<char*>(&fplen), 4);
        if (!f.good() || fplen > 256 || nranks == 0 || nranks > 8) return nullptr;
        auto snap = std::make_shared<models::DeviceQwen4Executor::SlotStateSnapshot>();
        snap->seq_len = static_cast<int>(slen);
        snap->kv_i8 = (flags & 1u) != 0;
        snap->has_mtp = (flags & 2u) != 0;
        snap->fingerprint.resize(fplen);
        f.read(snap->fingerprint.data(), fplen);
        if (snap->fingerprint != ex.state_fingerprint()) return nullptr;
        uint64_t nt = 0;
        f.read(reinterpret_cast<char*>(&nt), 8);
        if (nt != prompt_ids.size()) return nullptr;
        snap->token_ids.resize(static_cast<size_t>(nt));
        f.read(reinterpret_cast<char*>(snap->token_ids.data()), static_cast<std::streamsize>(nt * 4));
        if (snap->token_ids != prompt_ids) return nullptr;
        uint64_t nl = 0, na = 0;
        f.read(reinterpret_cast<char*>(&nl), 8);
        if (nl > (16ULL << 20)) return nullptr;
        snap->last_logits.resize(static_cast<size_t>(nl));
        if (nl) f.read(reinterpret_cast<char*>(snap->last_logits.data()), static_cast<std::streamsize>(nl * 4));
        f.read(reinterpret_cast<char*>(&na), 8);
        if (na > (16ULL << 20)) return nullptr;
        snap->spec_anchor.resize(static_cast<size_t>(na));
        if (na) f.read(reinterpret_cast<char*>(snap->spec_anchor.data()), static_cast<std::streamsize>(na * 4));
        snap->ranks.resize(nranks);
        for (uint32_t r = 0; r < nranks; ++r) {
            auto& rb = snap->ranks[r];
            if (!read_vec_bin(f, rb.gconv) || !read_vec_bin(f, rb.gdn) ||
                !read_vec_bin(f, rb.ple_hist) || !read_vec_bin(f, rb.kv_k) ||
                !read_vec_bin(f, rb.kv_v) || !read_vec_bin(f, rb.kv_ks) ||
                !read_vec_bin(f, rb.kv_vs) || !read_vec_bin(f, rb.mtp_kv_k) ||
                !read_vec_bin(f, rb.mtp_kv_v) || !read_vec_bin(f, rb.mtp_kv_ks) ||
                !read_vec_bin(f, rb.mtp_kv_vs)) {
                return nullptr;
            }
        }
        return snap;
    }

    std::shared_ptr<models::DeviceQwen4Executor::SlotStateSnapshot> lookup_prefix_cache(
        const std::vector<int>& prompt_ids) {
        if (!prefix_cache_ || static_cast<int>(prompt_ids.size()) < prefix_min_tokens_) return nullptr;
        std::shared_ptr<models::DeviceQwen4Executor::SlotStateSnapshot> best;
        for (auto it = prefix_lru_.rbegin(); it != prefix_lru_.rend(); ++it) {
            const auto& s = *it;
            const size_t sl = static_cast<size_t>(s->seq_len);
            if (sl > prompt_ids.size()) continue;
            if (best && s->seq_len <= best->seq_len) continue;
            if (s->token_ids.size() == sl &&
                std::memcmp(s->token_ids.data(), prompt_ids.data(), sl * sizeof(int)) == 0) {
                best = s;
                if (sl == prompt_ids.size()) break;
            }
        }
        if (!best && !hydration_dir_.empty()) {
            best = try_load_snap_from_disk(prompt_ids);
            if (best) insert_prefix_cache(best, /*persist_disk=*/false);
        }
        return best;
    }

    void insert_prefix_cache(std::shared_ptr<models::DeviceQwen4Executor::SlotStateSnapshot> snap,
                             bool persist_disk = true) {
        if (!prefix_cache_ || !snap || snap->seq_len < prefix_min_tokens_) return;
        for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
            if ((*it)->seq_len == snap->seq_len && (*it)->token_ids == snap->token_ids) {
                prefix_cache_bytes_ -= (*it)->total_bytes();
                prefix_lru_.erase(it);
                break;
            }
        }
        const size_t sb = snap->total_bytes();
        while (!prefix_lru_.empty() && prefix_cache_bytes_ + sb > prefix_cache_max_bytes_) {
            prefix_cache_bytes_ -= prefix_lru_.front()->total_bytes();
            prefix_lru_.pop_front();
        }
        if (sb <= prefix_cache_max_bytes_) {
            prefix_lru_.push_back(snap);
            prefix_cache_bytes_ += sb;
        }
        if (persist_disk) save_snap_to_disk(*snap);
    }

    void admit_pending() {
        for (;;) {
            std::shared_ptr<Req> r;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (pending.empty() || free_slots.empty()) return;
                r = pending.front();
                pending.pop_front();
            }
            if (r->should_abort && r->should_abort()) {
                r->aborted = true;
                r->finish_reason = "abort";
                r->finished = true;
                try {
                    r->promise.set_value(make_result(*r));
                } catch (...) {
                }
                continue;
            }
            const int slot = free_slots.front();
            free_slots.erase(free_slots.begin());
            // Residual boundary: a prompt longer than the device KV capacity
            // cannot be prefilled at all. Finish this request cleanly with an
            // empty length result instead of letting the device throw and
            // fail_all() unrelated active/pending requests.
            if (r->prompt_len > max_seq_) {
                r->finish_reason = "length";
                r->finished = true;
                LOG_WARN("scheduler: req=" + std::to_string(r->id) + " prompt_len=" +
                         std::to_string(r->prompt_len) + " exceeds max_seq=" +
                         std::to_string(max_seq_) + "; finishing with length (empty)");
                try {
                    r->promise.set_value(make_result(*r));
                } catch (...) {
                }
                free_slots.insert(free_slots.begin(), slot);
                continue;
            }
            r->slot = slot;
            r->t_admit = std::chrono::steady_clock::now();
            r->t_last_pf_log = r->t_admit;
            r->has_first_tok = false; r->spec_drafted = 0; r->spec_accepted = 0;
            r->prefill_done = 0;
            r->prefill_finished = false;
            r->feed_token = -1;
            r->feed_pos = 0;
            // Allow non-greedy requests onto the ACLGraph MTP verify path as well
            // (verify_pairs_step replays the captured pair-G graph with full logits
            // and host sampling, avoiding the ~173 ms/tok eager forward_rows fallback).
            r->spec_eligible = spec_mode_;
            r->spec_active = false;
            r->spec_warmed = false;
            r->spec_first_token = -1;
            r->spec_pos = 0;
            r->spec_draft = -1;
            r->spec_draft_row = -1;
            r->prompt_multi.clear();
            r->spec_anchor.clear();
            r->prompt_multi_base = 0;
            if (r->spec_eligible) {
                if (mtp_warm_cap_ >= 0 && r->prompt_len > mtp_warm_cap_ + 1) {
                    r->prompt_multi_base = r->prompt_len - mtp_warm_cap_ - 1;
                }
                const int keep_rows = std::max(0, r->prompt_len - r->prompt_multi_base);
                // One allocation up front for [keep_rows*W] prefill multi rows;
                // freed right after the batched MTP warm.
                r->prompt_multi.reserve(static_cast<size_t>(keep_rows) *
                                        static_cast<size_t>(W_));
                r->spec_anchor.reserve(static_cast<size_t>(W_));
            }
            // Clears stale state from a previous request or from dummy padding.
            reset_slot_device(slot);
            if (!r->embed_override_positions.empty()) {
                ex.set_slot_embed_overrides(slot, r->embed_override_positions,
                                            r->embed_override_data);
            } else if (prefix_cache_) {
                auto snap = lookup_prefix_cache(r->prompt_ids);
                if (snap) {
                    const auto tr0 = std::chrono::steady_clock::now();
                    if (ex.restore_slot_snapshot(slot, *snap)) {
                        const double rms = ms_since(tr0);
                        if (snap->seq_len == r->prompt_len && !snap->last_logits.empty()) {
                            r->prefill_done = r->prompt_len;
                            r->exact_hit_snap = snap;
                            if (status_log_) {
                                char pb[200];
                                std::snprintf(pb, sizeof(pb),
                                              "sched: prefix_hit_exact req=%llu slot=%d matched=%d/%d restore=%.1fms (%.1fMB)",
                                              (unsigned long long)r->id, slot, snap->seq_len, r->prompt_len,
                                              rms, snap->total_bytes() / (1024.0 * 1024.0));
                                LOG_INFO(pb);
                            }
                        } else if (snap->seq_len < r->prompt_len) {
                            r->prefill_done = snap->seq_len;
                            if (r->spec_eligible) {
                                if (snap->has_mtp && !snap->spec_anchor.empty()) {
                                    const int min_base = std::max(r->prompt_multi_base, snap->seq_len - 1);
                                    r->prompt_multi_base = min_base;
                                    r->prompt_multi.clear();
                                    if (min_base == snap->seq_len - 1) {
                                        r->prompt_multi.assign(snap->spec_anchor.begin(), snap->spec_anchor.end());
                                    }
                                } else {
                                    r->prompt_multi_base = std::max(r->prompt_multi_base, snap->seq_len);
                                    r->prompt_multi.clear();
                                }
                            }
                            if (status_log_) {
                                char pb[200];
                                std::snprintf(pb, sizeof(pb),
                                              "sched: prefix_hit_partial req=%llu slot=%d matched=%d/%d restore=%.1fms (%.1fMB)",
                                              (unsigned long long)r->id, slot, snap->seq_len, r->prompt_len,
                                              rms, snap->total_bytes() / (1024.0 * 1024.0));
                                LOG_INFO(pb);
                            }
                        }
                    }
                }
            }
            if (status_log_) {
                char buf[256];
                std::snprintf(buf, sizeof(buf), "sched: admit req=%llu slot=%d prompt=%d max_new=%d temp=%.2f spec=%d active=%zu", (unsigned long long)r->id, slot, r->prompt_len, r->params.max_tokens, r->params.temperature, r->spec_eligible ? 1 : 0, active.size() + 1);
                LOG_INFO(buf);
            }
            if (active.empty()) {
                // Start a fresh status window at admission so an idle gap does
                // not skew the first rate sample or emit a premature line.
                last_status_t_ = std::chrono::steady_clock::now();
                status_decode_toks_ = status_drafted_ = status_accepted_ = status_prefill_toks_ = 0;
            }
            if (trace) {
                LOG_INFO("sched trace: admit req=" + std::to_string(r->id) + " slot=" +
                         std::to_string(slot) + " prompt_len=" + std::to_string(r->prompt_len) +
                         " spec=" + std::to_string(r->spec_eligible ? 1 : 0) +
                         " active=" + std::to_string(active.size() + 1));
            }
            active.push_back(r);
        }
    }

    void sweep_pending_aborts() {
        std::deque<std::shared_ptr<Req>> all;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (pending.empty()) return;
            all.swap(pending);
        }
        for (auto& r : all) {
            if (r->should_abort && r->should_abort()) {
                r->aborted = true;
                r->finish_reason = "abort";
                r->finished = true;
                try {
                    r->promise.set_value(make_result(*r));
                } catch (...) {
                }
            } else {
                std::lock_guard<std::mutex> lk(mu);
                pending.push_back(r);
            }
        }
    }

    int sample_token(Req& r, std::vector<float> logits) const {
        Sampler sampler(r.rng);
        return sampler.sample(logits, r.generated, r.params);
    }

    // Greedy / penalised sampling from one raw logits row (row .. row+vocab_)
    // via the persistent scratch buffer (no allocation per call).
    int sample_row(Req& r, const float* row, const std::vector<int>& history) {
        const size_t V = static_cast<size_t>(vocab_);
        sample_lg_.resize(V);
        std::memcpy(sample_lg_.data(), row, V * sizeof(float));
        Sampler sampler(r.rng);
        return sampler.sample(sample_lg_, history, r.params);
    }

    // Exact-equivalence predicate for the argmax device fast path:
    // Sampler::sample returns std::max_element(logits) when temperature <= 0
    // (first maximum, before any top_k/top_p/nucleus handling); with
    // repeat_penalty == 1.0f the logits are left untouched first. Any other
    // greedy request (repeat_penalty != 1) needs full logits + Sampler.
    static bool simple_greedy(const Req& r) {
        return r.params.is_pure_greedy();
    }

    // Applies one generated token with the engine's stop/length semantics.
    // Returns true when the request finishes.
    bool handle_token(Req& r, int tok_id) {
        if (!r.has_first_tok) { r.has_first_tok = true; r.t_first_tok = std::chrono::steady_clock::now(); } else ++status_decode_toks_;
        r.generated.push_back(tok_id);
        bool stop = false;
        if (!r.params.ignore_eos) {
            for (int st : r.params.stop_tokens) {
                if (tok_id == st) {
                    stop = true;
                    break;
                }
            }
        }
        const std::string token_text = tok.decode_token(tok_id);
        if (!stop) {
            r.text_acc += token_text;
            if (!r.params.stop_strings.empty()) {
                std::string matched;
                size_t spos = find_stop_string(r.text_acc, r.params.stop_strings, &matched);
                if (spos != std::string::npos) {
                    r.text_acc.resize(spos);
                    r.stop_sequence = std::move(matched);
                    stop = true;
                } else if (r.on_token) {
                    r.on_token(token_text);
                }
            } else if (r.on_token) {
                r.on_token(token_text);
            }
        }
        if (stop) {
            r.finish_reason = "stop";
            r.finished = true;
            return true;
        }
        const int done_tokens = static_cast<int>(r.generated.size()) - r.prompt_len;
        if (done_tokens >= r.params.max_tokens) {
            r.finish_reason = "length";
            r.finished = true;
            return true;
        }
        return false;
    }

    // SpecRunner commit_token semantics: abort check + handle_token.
    bool spec_commit_token(Req& r, int tok_id) {
        if (r.should_abort && r.should_abort()) {
            mark_abort(r);
            return true;
        }
        return handle_token(r, tok_id);
    }

    // --- prefill: batched multi-slot or one chunk per request --------------
    void prefill_round() {
        std::vector<Req*> waiting;
        waiting.reserve(active.size());
        for (auto& rp : active) {
            Req& r = *rp;
            if (r.finished || r.prefill_finished) continue;
            if (r.exact_hit_snap) {
                auto snap = r.exact_hit_snap;
                r.exact_hit_snap.reset();
                std::vector<float> lg = snap->last_logits;
                r.prefill_finished = true;
                if (status_log_) {
                    double ms = ms_since(r.t_admit), tps = ms > 0 ? r.prompt_len * 1e3 / ms : 0;
                    char b[200];
                    std::snprintf(b, 200, "sched: prefill done (cached) req=%llu slot=%d toks=%d %.1fms (eff %.1f tok/s)",
                                  (unsigned long long)r.id, r.slot, r.prompt_len, ms, tps);
                    LOG_INFO(b);
                }
                const int tok_id = sample_token(r, std::move(lg));
                const bool done = handle_token(r, tok_id);
                if (!done) {
                    if (r.spec_eligible && !snap->spec_anchor.empty()) {
                        r.spec_active = true;
                        r.spec_warmed = snap->has_mtp;
                        r.spec_pos = r.prompt_len;
                        r.spec_first_token = tok_id;
                        r.spec_anchor = snap->spec_anchor;
                        release_prompt_multi(r);
                    } else {
                        r.feed_token = tok_id;
                        r.feed_pos = r.prompt_len;
                    }
                } else {
                    release_prompt_multi(r);
                }
                continue;
            }
            waiting.push_back(&r);
        }
        if (waiting.empty()) return;
        std::sort(waiting.begin(), waiting.end(),
                  [](const Req* a, const Req* b) { return a->slot < b->slot; });
        // Build round-robin ordered list starting at prefill_cursor.
        std::vector<Req*> ordered;
        ordered.reserve(waiting.size());
        for (int pass = 0; pass < 2; ++pass) {
            for (Req* r : waiting) {
                const bool first = (r->slot >= prefill_cursor);
                if ((pass == 0) != first) continue;
                ordered.push_back(r);
            }
        }
        if (batch_prefill_ && ordered.size() >= 2) {
            advance_prefill_batch(ordered);
            return;
        }
        Req* last = nullptr;
        for (Req* r : ordered) {
            if (r->finished || r->prefill_finished) continue;
            advance_prefill_chunk(*r);
            last = r;
        }
        if (last) prefill_cursor = (last->slot + 1) % nslots;
    }

    void finish_prefill_req(Req& r, std::vector<float>&& last_logits) {
        r.prefill_finished = true;
        if (status_log_) {
            double ms = ms_since(r.t_admit), tps = ms > 0 ? r.prompt_len * 1e3 / ms : 0;
            char b[200]; std::snprintf(b, 200, "sched: prefill done req=%llu slot=%d toks=%d %.1fms (avg %.1f tok/s)", (unsigned long long)r.id, r.slot, r.prompt_len, ms, tps);
            LOG_INFO(b);
        }
        if (r.should_abort && r.should_abort()) {
            mark_abort(r);
            release_prompt_multi(r);
            return;
        }
        if (prefix_cache_ && r.prompt_len >= prefix_min_tokens_ && r.embed_override_positions.empty()) {
            r.cached_last_logits = last_logits;
            r.need_prefix_save = true;
        }
        const int tok_id = sample_token(r, std::move(last_logits));
        const bool done = handle_token(r, tok_id);
        if (done) {
            release_prompt_multi(r);
            return;
        }
        if (r.spec_eligible) {
            const int P = r.prompt_len;
            const int expected_rows = P - r.prompt_multi_base;
            const size_t W = static_cast<size_t>(W_);
            if (static_cast<int>(r.prompt_multi.size()) != expected_rows * static_cast<int>(W)) {
                throw std::runtime_error("scheduler: prompt_multi size mismatch at prefill end");
            }
            r.spec_active = true;
            r.spec_warmed = false;
            r.spec_pos = P;
            r.spec_first_token = tok_id;
            r.spec_anchor.resize(W);
            const size_t anchor_row = static_cast<size_t>((P - 1) - r.prompt_multi_base);
            std::memcpy(r.spec_anchor.data(),
                        r.prompt_multi.data() + anchor_row * W,
                        W * sizeof(float));
            if (trace) {
                LOG_INFO("sched trace: prefill complete spec req=" + std::to_string(r.id) +
                         " slot=" + std::to_string(r.slot) + " u=" + std::to_string(tok_id) +
                         " pos=" + std::to_string(r.spec_pos) + " warmed=0");
            }
        } else {
            r.feed_token = tok_id;
            r.feed_pos = r.prompt_len;
            if (r.need_prefix_save && !r.finished) {
                r.need_prefix_save = false;
                auto snap = std::make_shared<models::DeviceQwen4Executor::SlotStateSnapshot>();
                if (ex.save_slot_snapshot(r.slot, *snap, /*include_mtp=*/false)) {
                    snap->last_logits = std::move(r.cached_last_logits);
                    insert_prefix_cache(snap, true);
                }
                r.cached_last_logits.clear();
                r.cached_last_logits.shrink_to_fit();
            }
        }
    }

    void advance_prefill_batch(const std::vector<Req*>& ordered) {
        std::vector<Req*> grp;
        grp.reserve(8);
        for (Req* r : ordered) {
            if (r->finished || r->prefill_finished) continue;
            if (r->should_abort && r->should_abort()) {
                mark_abort(*r);
                release_prompt_multi(*r);
                continue;
            }
            if (r->prompt_len - r->prefill_done <= 0) continue;
            grp.push_back(r);
            if (static_cast<int>(grp.size()) >= std::min(16, nslots)) break;
        }
        if (grp.empty()) return;
        if (grp.size() == 1) {
            advance_prefill_chunk(*grp[0]);
            prefill_cursor = (grp[0]->slot + 1) % nslots;
            return;
        }
        const int G = static_cast<int>(grp.size());
        int min_rem = grp[0]->prompt_len - grp[0]->prefill_done;
        for (Req* r : grp) {
            const int rem = r->prompt_len - r->prefill_done;
            if (rem < min_rem) min_rem = rem;
        }
        const int max_steps_for_g = 2048 / G;
        const int target_chunk = prefill_chunk_adaptive_
                                     ? std::min(prefill_chunk_max_, max_steps_for_g)
                                     : std::min(prefill_chunk, max_steps_for_g);
        int steps = std::min(target_chunk, min_rem);
        if (steps <= 0) return;
        bool want_multi = false;
        for (Req* r : grp) {
            if (r->spec_eligible && r->prefill_done + steps > r->prompt_multi_base) {
                want_multi = true;
                break;
            }
        }

        const int R = G * steps;
        one_slot_.clear();
        prefill_toks_.clear();
        prefill_pos_.clear();
        one_slot_.reserve(static_cast<size_t>(G));
        prefill_toks_.reserve(static_cast<size_t>(R));
        prefill_pos_.reserve(static_cast<size_t>(R));
        for (int g = 0; g < G; ++g) {
            Req& r = *grp[static_cast<size_t>(g)];
            one_slot_.push_back(r.slot);
            for (int t = 0; t < steps; ++t) {
                prefill_toks_.push_back(r.prompt_ids[static_cast<size_t>(r.prefill_done + t)]);
                prefill_pos_.push_back(r.prefill_done + t);
            }
        }
        if (want_multi) multi_tmp_.resize(static_cast<size_t>(R) * static_cast<size_t>(W_));
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> rows =
            ex.forward_rows(one_slot_, steps, prefill_toks_, prefill_pos_, /*all_logits=*/false,
                            want_multi ? &multi_tmp_ : nullptr);
        const double fwd_ms = ms_since(t0);
        if (static_cast<int>(rows.size()) != G) {
            throw std::runtime_error("scheduler: forward_rows batch returned " +
                                     std::to_string(rows.size()) + " rows for " +
                                     std::to_string(G) + " groups");
        }
        const size_t stride_w = static_cast<size_t>(steps) * static_cast<size_t>(W_);
        if (trace) {
            LOG_INFO("sched trace: prefill batch G=" + std::to_string(G) + " steps=" +
                     std::to_string(steps) + " R=" + std::to_string(R) + " slots=[" +
                     join_ints(one_slot_, one_slot_.size()) + "] ms=" +
                     std::to_string(static_cast<long long>(fwd_ms)));
        }
        for (int g = 0; g < G; ++g) {
            Req& r = *grp[static_cast<size_t>(g)];
            const int chunk_start = r.prefill_done;
            r.prefill_done += steps;
            if (r.spec_eligible && r.prefill_done > r.prompt_multi_base) {
                const int skip = std::max(0, r.prompt_multi_base - chunk_start);
                const size_t base = static_cast<size_t>(g) * stride_w +
                                    static_cast<size_t>(skip) * static_cast<size_t>(W_);
                const size_t end = static_cast<size_t>(g) * stride_w + stride_w;
                r.prompt_multi.insert(r.prompt_multi.end(),
                                      multi_tmp_.begin() + static_cast<long>(base),
                                      multi_tmp_.begin() + static_cast<long>(end));
            }
        }
        status_prefill_toks_ += R;
        if (status_log_) {
            const auto now_pf = std::chrono::steady_clock::now();
            const double since_log_ms =
                std::chrono::duration<double, std::milli>(now_pf - last_pf_batch_log_t_)
                    .count();
            if (since_log_ms >= kPrefillLogMs) {
                last_pf_batch_log_t_ = now_pf;
                const double rate = fwd_ms > 0 ? static_cast<double>(R) * 1e3 / fwd_ms : 0.0;
                std::string line = "sched: prefill batch slots=[" +
                    join_ints(one_slot_, one_slot_.size()) + "] steps=" + std::to_string(steps) +
                    " rows=" + std::to_string(R) + " " +
                    std::to_string(static_cast<long long>(fwd_ms)) + "ms (" + fmt_rate(rate) +
                    " tok/s)";
                for (int g = 0; g < G; ++g) {
                    Req& r = *grp[static_cast<size_t>(g)];
                    line += " | req=" + std::to_string(r.id) + " " +
                            std::to_string(r.prefill_done) + "/" + std::to_string(r.prompt_len);
                }
                LOG_INFO(line);
            }
        }
        for (int g = 0; g < G; ++g) {
            Req& r = *grp[static_cast<size_t>(g)];
            if (r.prefill_done >= r.prompt_len) {
                finish_prefill_req(r, std::move(rows[static_cast<size_t>(g)]));
            }
        }
        prefill_cursor = (grp.back()->slot + 1) % nslots;
    }

    void advance_prefill_chunk(Req& r) {
        if (r.should_abort && r.should_abort()) {
            mark_abort(r);
            release_prompt_multi(r);
            return;
        }
        const int remaining = r.prompt_len - r.prefill_done;
        const int target_chunk = prefill_chunk_adaptive_ ? prefill_chunk_max_ : prefill_chunk;
        int n = std::min(target_chunk, remaining);
        if (n > 2048) n = 2048;  // device forward_rows rows G*S <= 512
        if (n <= 0) return;
        prefill_toks_.clear();
        prefill_pos_.clear();
        prefill_toks_.reserve(static_cast<size_t>(n));
        prefill_pos_.reserve(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            prefill_toks_.push_back(r.prompt_ids[static_cast<size_t>(r.prefill_done + t)]);
            prefill_pos_.push_back(r.prefill_done + t);
        }
        one_slot_.clear();
        one_slot_.push_back(r.slot);
        const int chunk_start = r.prefill_done;
        const bool want_multi = r.spec_eligible && (chunk_start + n > r.prompt_multi_base);
        if (want_multi) multi_tmp_.resize(static_cast<size_t>(n) * static_cast<size_t>(W_));
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> rows =
            ex.forward_rows(one_slot_, n, prefill_toks_, prefill_pos_, /*all_logits=*/false,
                            want_multi ? &multi_tmp_ : nullptr);
        const double fwd_ms = ms_since(t0);
        if (rows.size() != 1) {
            throw std::runtime_error("scheduler: forward_rows returned " +
                                     std::to_string(rows.size()) + " rows for 1 group");
        }
        r.prefill_done += n;
        status_prefill_toks_ += n;
        if (want_multi) {
            const int skip = std::max(0, r.prompt_multi_base - chunk_start);
            const size_t off = static_cast<size_t>(skip) * static_cast<size_t>(W_);
            const size_t got = static_cast<size_t>(n) * static_cast<size_t>(W_);
            r.prompt_multi.insert(r.prompt_multi.end(),
                                  multi_tmp_.begin() + static_cast<long>(off),
                                  multi_tmp_.begin() + static_cast<long>(got));
        }
        const bool prefill_done = (r.prefill_done >= r.prompt_len);
        if (status_log_ && !prefill_done) {
            const auto now_pf = std::chrono::steady_clock::now();
            const double since_log_ms =
                std::chrono::duration<double, std::milli>(now_pf - r.t_last_pf_log).count();
            if (since_log_ms >= kPrefillLogMs) {
                r.t_last_pf_log = now_pf;
                const double chunk_rate = fwd_ms > 0 ? n * 1e3 / fwd_ms : 0.0;
                const double avg_ms = ms_since(r.t_admit);
                const double avg_rate = avg_ms > 0 ? r.prefill_done * 1e3 / avg_ms : 0.0;
                char b[240];
                std::snprintf(b, sizeof(b),
                              "sched: prefill req=%llu slot=%d %d/%d (%.0f%%) chunk=%d %.0fms (%s tok/s) avg=%.1f tok/s",
                              (unsigned long long)r.id, r.slot, r.prefill_done, r.prompt_len,
                              100.0 * r.prefill_done / r.prompt_len, n, fwd_ms,
                              fmt_rate(chunk_rate).c_str(), avg_rate);
                LOG_INFO(b);
                const auto& pf = ex.last_profile();
                if (pf.op_launches > 0.0) {
                    char pb[440];
                    std::snprintf(pb, sizeof(pb),
                                  "sched: pf_prof staging=%.1f hc=%.1f gdn=%.1f(c=%.1f r=%.1f o=%.1f) "
                                  "qsa=%.1f(d=%.1f kv=%.1f a=%.1f) moe=%.1f(rt=%.1f sh=%.1f ro=%.1f wt=%.1f) "
                                  "ple=%.1f head=%.1f d2h=%.1f sync=%.1f host=%.1f ops=%.0f",
                                  pf.staging_ms, pf.hc_ms, pf.gdn_ms, pf.gdn_conv_ms, pf.gdn_recurrent_ms, pf.gdn_rest_ms,
                                  pf.qsa_ms, pf.qsa_dense_ms, pf.qsa_kv_ms, pf.qsa_attn_ms,
                                  pf.moe_ms, pf.moe_router_ms, pf.moe_shared_ms, pf.moe_routed_ms, pf.moe_weighted_ms,
                                  pf.ple_ms, pf.head_ms, pf.d2h_ms, pf.sync_ms, pf.host_ms, pf.op_launches);
                    LOG_INFO(pb);
                }
            }
        }
        if (trace) {
            LOG_INFO("sched trace: prefill req=" + std::to_string(r.id) + " slot=" +
                     std::to_string(r.slot) + " T=" + std::to_string(n) + " pos=" +
                     std::to_string(r.prefill_done - n) + " done=" +
                     std::to_string(r.prefill_done) + "/" + std::to_string(r.prompt_len) +
                     " ms=" + std::to_string(static_cast<long long>(fwd_ms)));
        }
        if (!prefill_done) {
            if (prefix_cache_ && r.prefill_done >= 2048 && r.embed_override_positions.empty()) {
                auto snap = std::make_shared<models::DeviceQwen4Executor::SlotStateSnapshot>();
                if (ex.save_slot_snapshot(r.slot, *snap, /*include_mtp=*/false)) {
                    insert_prefix_cache(snap, /*persist_disk=*/false);
                }
            }
            return;
        }
        finish_prefill_req(r, std::move(rows[0]));
    }

    // Batched MTP warm for every spec_active && !spec_warmed && !finished
    // request: at cell position t, one mtp_cells_batch call covers all slots
    // with prompt_len > t+1 (G <= 8, kv-only, need_outputs=false), then the
    // accumulated prompt_multi buffers are released.
    void warm_ready_specs() {
        std::vector<Req*> ready;
        ready.reserve(active.size());
        for (auto& rp : active) {
            Req& r = *rp;
            if (r.finished) {
                release_prompt_multi(r);
                continue;
            }
            // Still prefilling (prompt_multi accumulating) or already warmed:
            // never touch prompt_multi here.
            if (!r.spec_active || r.spec_warmed) continue;
            ready.push_back(&r);
        }
        if (ready.empty()) return;
        std::sort(ready.begin(), ready.end(),
                  [](const Req* a, const Req* b) { return a->slot < b->slot; });
        const size_t W = static_cast<size_t>(W_);
        int maxP = 0;
        int min_base = ready[0]->prompt_multi_base;
        for (Req* r : ready) {
            maxP = std::max(maxP, r->prompt_len);
            min_base = std::min(min_base, r->prompt_multi_base);
        }
        if (min_base < 0) min_base = 0;
        const auto t0 = std::chrono::steady_clock::now();
        int cells = 0;
        int batches = 0;
        int gmax = 0;
        std::vector<Req*> grp;
        grp.reserve(ready.size());
        for (int t = min_base; t + 1 < maxP; ++t) {
            grp.clear();
            for (Req* r : ready) {
                if (t >= r->prompt_multi_base && t + 1 < r->prompt_len) grp.push_back(r);
            }
            if (grp.empty()) continue;
            const int G = static_cast<int>(grp.size());
            warm_slots_.clear();
            warm_toks_.clear();
            warm_pos_.clear();
            warm_multi_.resize(static_cast<size_t>(G) * W);
            for (int g = 0; g < G; ++g) {
                Req* r = grp[static_cast<size_t>(g)];
                const size_t row = static_cast<size_t>(t - r->prompt_multi_base);
                std::memcpy(warm_multi_.data() + static_cast<size_t>(g) * W,
                            r->prompt_multi.data() + row * W,
                            W * sizeof(float));
                warm_slots_.push_back(r->slot);
                warm_toks_.push_back(r->prompt_ids[static_cast<size_t>(t) + 1]);
                warm_pos_.push_back(t);
            }
            ex.mtp_cells_batch(warm_slots_, warm_multi_.data(), warm_toks_.data(),
                               warm_pos_.data(), warm_sh_, warm_mo_, nullptr,
                               /*need_outputs=*/false);
            cells += G;
            ++batches;
            gmax = std::max(gmax, G);
        }
        const double warm_ms = ms_since(t0);
        std::string slot_list;
        for (size_t i = 0; i < ready.size(); ++i) {
            if (i) slot_list += ",";
            slot_list += std::to_string(ready[i]->slot);
        }
        for (Req* r : ready) {
            r->spec_warmed = true;
            release_prompt_multi(*r);
            if (r->need_prefix_save && !r->finished) {
                r->need_prefix_save = false;
                auto snap = std::make_shared<models::DeviceQwen4Executor::SlotStateSnapshot>();
                if (ex.save_slot_snapshot(r->slot, *snap, /*include_mtp=*/true)) {
                    snap->last_logits = std::move(r->cached_last_logits);
                    snap->spec_anchor = r->spec_anchor;
                    insert_prefix_cache(snap, true);
                }
                r->cached_last_logits.clear();
                r->cached_last_logits.shrink_to_fit();
            }
        }
        if (status_log_ || trace) {
            char wb[192];
            std::snprintf(wb, sizeof(wb),
                          "sched: mtp warm slots=[%s] maxP=%d cells=%d batches=%d Gmax=%d %.1fms",
                          slot_list.c_str(), maxP, cells, batches, gmax, warm_ms);
            LOG_INFO(wb);
        }
    }

    // --- plain decode (non-spec requests) -----------------------------------
    void process_plain_row(Req& r, std::vector<float> logits) {
        if (r.should_abort && r.should_abort()) {
            mark_abort(r);
            return;
        }
        const int tok_id = sample_token(r, std::move(logits));
        const bool done = handle_token(r, tok_id);
        if (!done) {
            r.feed_token = tok_id;
            r.feed_pos += 1;
        }
    }

    static bool active_slots_packed_arrays(const std::vector<int>& slots) {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i] != static_cast<int>(i)) return false;
        }
        return true;
    }

    void plain_decode_step() {
        // Every active slot (prefilling, plain-decoding, spec-decoding or
        // finished-but-not-yet-reaped) is busy. Synthetic width-8 padding must
        // never reset or feed a slot owned by another request: a prefilling
        // request on a tail slot would otherwise lose its GDN/conv/PLE state
        // and keep prefilling at stale positions (T-42 deterministic bug).
        std::vector<char> busy(static_cast<size_t>(nslots), 0);
        for (auto& rp : active) {
            if (rp->slot >= 0 && rp->slot < nslots) busy[static_cast<size_t>(rp->slot)] = 1;
        }
        std::vector<std::pair<int, Req*>> pairs;
        for (auto& rp : active) {
            Req& r = *rp;
            if (r.finished || !r.prefill_finished || r.spec_active) continue;
            if (r.feed_token < 0) continue;
            if (r.should_abort && r.should_abort()) {
                mark_abort(r);
                continue;
            }
            // Same conservative decode boundary as the spec path
            // (r.spec_pos + 1 >= max_seq_): finish cleanly with
            // finish_reason=length instead of letting the device throw
            // "sequence exceeds max_seq_len" and fail_all() every other
            // active/pending request.
            if (r.feed_pos + 1 >= max_seq_) {
                mark_length(r);
                continue;
            }
            pairs.emplace_back(r.slot, &r);
        }
        if (pairs.empty()) return;
        std::sort(pairs.begin(), pairs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        // Single plain request on slot 0: legacy slot-0 forward_ex (hits the
        // T=1 ACLGraph when the bucket exists, e.g. --spec-k 0 / PROTO_SCHED).
        if (pairs.size() == 1 && pairs[0].first == 0) {
            Req& r = *pairs[0].second;
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> logits =
                ex.forward_ex({r.feed_token}, r.feed_pos, /*all_logits=*/false, nullptr, false);
            if (trace) {
                LOG_INFO("sched trace: plain slot=0 B=1 pos=" + std::to_string(r.feed_pos) +
                         " ms=" + std::to_string(static_cast<long long>(ms_since(t0))));
            }
            process_plain_row(r, std::move(logits));
            return;
        }

        std::vector<int> slots, toks, poss;
        std::vector<Req*> reqs;
        slots.reserve(pairs.size());
        toks.reserve(pairs.size());
        poss.reserve(pairs.size());
        reqs.reserve(pairs.size());
        for (auto& pr : pairs) {
            Req& r = *pr.second;
            slots.push_back(pr.first);
            toks.push_back(r.feed_token);
            poss.push_back(r.feed_pos);
            reqs.push_back(&r);
        }
        const size_t real_b = reqs.size();

        // Width-N plain batch ACLGraph (bucket 8) is used when the slot set is
        // the packed prefix 0..real_b-1 and either real_b == batch_width (full
        // width, identity batch graph) or real_b < batch_width with EVERY tail
        // slot free (synthetic dummy padding; all-or-nothing, a busy tail slot
        // owned by another request is never touched). Everything else uses the
        // row-batched eager forward_rows fallback below.
        const bool packed_real = active_slots_packed_arrays(slots);
        bool use_batch_graph = false;
        bool padded = false;
        if (batch_width > 0 && !pair_graph_ && packed_real) {
            if (static_cast<int>(real_b) == batch_width) {
                use_batch_graph = true;
            } else if (static_cast<int>(real_b) >= 2) {
                bool tail_free = true;
                for (int s = static_cast<int>(real_b); s < batch_width; ++s) {
                    if (busy[static_cast<size_t>(s)]) {
                        tail_free = false;
                        break;
                    }
                }
                if (tail_free) {
                    for (int s = static_cast<int>(real_b); s < batch_width; ++s) {
                        const size_t si = static_cast<size_t>(s);
                        if (!dummy_active[si] || dummy_pos[si] + 1 >= dummy_cap_) {
                            reset_slot_device(s);
                            dummy_active[si] = 1;
                            dummy_pos[si] = 0;
                        }
                        slots.push_back(s);
                        toks.push_back(0);
                        poss.push_back(dummy_pos[si]);
                    }
                    padded = true;
                    use_batch_graph = true;
                }
            }
        }
        const auto tb0 = std::chrono::steady_clock::now();
        if (use_batch_graph) {
            // Width-N plain batch ACLGraph: identity slots 0..N-1 (full width,
            // or real slots 0..real_b-1 padded with free dummies to N).
            auto rows = ex.step_batch(slots, toks, poss, /*all_logits=*/true);
            if (rows.size() != slots.size()) {
                throw std::runtime_error("scheduler: step_batch returned wrong row count (" +
                                         std::to_string(rows.size()) + " vs " +
                                         std::to_string(slots.size()) + ")");
            }
            if (padded) {
                for (int s = static_cast<int>(real_b); s < batch_width; ++s) {
                    dummy_pos[static_cast<size_t>(s)] += 1;
                }
            }
            if (trace) {
                LOG_INFO("sched trace: plain B=" + std::to_string(real_b) +
                         (padded ? (" pad=" + std::to_string(slots.size()))
                                 : (" graph=" + std::to_string(slots.size()))) +
                         " slots=[" + join_ints(slots, slots.size()) + "] ms=" +
                         std::to_string(static_cast<long long>(ms_since(tb0))));
            }
            for (size_t i = 0; i < real_b; ++i) {
                process_plain_row(*reqs[i], std::move(rows[i]));
            }
            return;
        }
        // Fallback (tail slots busy / slots not packed / pair-4 verify graph
        // mode where the width-8 plain graph is disabled): row-batched eager
        // dynamic-slot forward_rows (G = real_b <= 8, steps = 1, all rows'
        // logits) instead of the legacy eager step_batch _B body. Same host
        // slot_seq_ids/len bookkeeping (truncate/pad to pos then append token,
        // slot_seq_len = pos+1); bitwise-equal logits.
        auto rows = ex.forward_rows(slots, 1, toks, poss, /*all_logits=*/true, nullptr);
        if (rows.size() != slots.size()) {
            throw std::runtime_error("scheduler: forward_rows returned wrong row count (" +
                                     std::to_string(rows.size()) + " vs " +
                                     std::to_string(slots.size()) + ")");
        }
        if (trace) {
            LOG_INFO("sched trace: plain B=" + std::to_string(real_b) + " fallback=rows slots=[" +
                     join_ints(slots, slots.size()) + "] ms=" +
                     std::to_string(static_cast<long long>(ms_since(tb0))));
        }
        for (size_t i = 0; i < real_b; ++i) {
            process_plain_row(*reqs[i], std::move(rows[i]));
        }
    }

    // --- spec waves (pair-4 verify, Phase 8-C) ------------------------------
    // Phase A: one batched MTP draft across every real slot of every wave of
    // this iteration (G_total <= 8, e.g. 1 call for c=5..8 instead of one per
    // wave). Phase B: per-wave verify (pair-4 padded with dummies) + greedy
    // accept/commit + rollback_verify_keep + state update; accepted slots only
    // record paste candidates. Phase C: one kv-only mtp_cells_batch paste for
    // all accepted slots of the iteration.
    void process_spec_waves() {
        std::vector<char> busy(static_cast<size_t>(nslots), 0);
        std::vector<char> used_dummy(static_cast<size_t>(nslots), 0);
        for (auto& rp : active) {
            if (rp->slot >= 0 && rp->slot < nslots) busy[static_cast<size_t>(rp->slot)] = 1;
        }
        std::vector<Req*>& ready = wave_ready_;
        ready.clear();
        for (auto& rp : active) {
            Req& r = *rp;
            if (r.finished || !r.prefill_finished || !r.spec_active || !r.spec_warmed) continue;
            ready.push_back(&r);
        }
        if (ready.empty()) return;
        std::sort(ready.begin(), ready.end(),
                  [](const Req* a, const Req* b) { return a->slot < b->slot; });

        // Wave membership (up to pair_max_g_ real slots per wave) for this iteration.
        all_real_.clear();
        batch_wave_ends_.clear();
        size_t idx = 0;
        while (idx < ready.size()) {
            const int before = static_cast<int>(all_real_.size());
            while (idx < ready.size() &&
                   static_cast<int>(all_real_.size()) - before < pair_max_g_) {
                Req* r = ready[idx++];
                if (r->finished || !r->spec_active) continue;
                if (r->should_abort && r->should_abort()) {
                    mark_abort(*r);
                    continue;
                }
                if (r->spec_pos + 1 >= max_seq_) {
                    mark_length(*r);
                    continue;
                }
                all_real_.push_back(r);
            }
            if (static_cast<int>(all_real_.size()) - before == 0) break;
            batch_wave_ends_.push_back(static_cast<int>(all_real_.size()));
        }
        if (all_real_.empty()) return;
        const int G_total = static_cast<int>(all_real_.size());
        batch_gtotal_ = G_total;
        const int nwaves = static_cast<int>(batch_wave_ends_.size());
        const size_t W = static_cast<size_t>(W_);
        const size_t H = static_cast<size_t>(H_);
        const size_t V = static_cast<size_t>(vocab_);

        // ---- Phase A: cross-wave batched draft (G_total <= 8) -------------
        bool simple_all = true;
        int K_wave = 1;
        if (multi_spec_k_ >= 5 && G_total <= multi_spec_k5_max_g_) {
            K_wave = 5;
        } else if (multi_spec_k_ >= 4 && G_total <= multi_spec_k4_max_g_) {
            K_wave = 4;
        } else if (multi_spec_k_ >= 3 && G_total <= multi_spec_k3_max_g_) {
            K_wave = 3;
        } else if (multi_spec_k_ >= 2 && G_total <= multi_spec_k2_max_g_) {
            K_wave = 2;
        }
        for (int i = 0; i < G_total; ++i) {
            Req& r = *all_real_[static_cast<size_t>(i)];
            if (!simple_greedy(r)) simple_all = false;
            while (K_wave > 1 && r.spec_pos + K_wave >= max_seq_) --K_wave;
        }
        batch_slots_.clear();
        batch_cell_pos_.clear();
        batch_cell_tok_.clear();
        batch_anchors_.resize(static_cast<size_t>(G_total) * W);
        for (int i = 0; i < G_total; ++i) {
            Req& r = *all_real_[static_cast<size_t>(i)];
            if (r.spec_anchor.size() != W) {
                throw std::runtime_error("scheduler: spec_anchor size mismatch");
            }
            batch_slots_.push_back(r.slot);
            std::memcpy(batch_anchors_.data() + static_cast<size_t>(i) * W,
                        r.spec_anchor.data(), W * sizeof(float));
            batch_cell_pos_.push_back(r.spec_pos - 1);
            batch_cell_tok_.push_back(r.spec_first_token);
            r.spec_draft_row = i;
        }
        const auto td0 = std::chrono::steady_clock::now();
        if (simple_all && mtp_chain_) {
            ex.mtp_draft_chain_argmax(batch_slots_, batch_anchors_.data(), batch_cell_tok_.data(),
                                      batch_cell_pos_.data(), K_wave, draft_argmax_, &draft_multi_);
            for (int i = 0; i < G_total; ++i) {
                Req& r = *all_real_[static_cast<size_t>(i)];
                for (int k = 0; k < K_wave; ++k) {
                    r.spec_drafts[k] =
                        draft_argmax_[static_cast<size_t>(k) * static_cast<size_t>(G_total) +
                                      static_cast<size_t>(i)];
                }
                r.spec_draft = r.spec_drafts[0];
            }
        } else if (simple_all) {
            draft_sample_.resize(static_cast<size_t>(G_total) * H);
            draft_multi_.resize(static_cast<size_t>(G_total) * W);
            if (K_wave >= 2) draft_multi2_.resize(static_cast<size_t>(G_total) * W);
            draft_argmax_.resize(static_cast<size_t>(G_total));
            for (int k = 0; k < K_wave; ++k) {
                if (k > 0) {
                    for (int i = 0; i < G_total; ++i) {
                        Req& r = *all_real_[static_cast<size_t>(i)];
                        batch_cell_pos_[static_cast<size_t>(i)] = r.spec_pos - 1 + k;
                        batch_cell_tok_[static_cast<size_t>(i)] = r.spec_drafts[k - 1];
                    }
                }
                const float* in_m =
                    (k == 0) ? batch_anchors_.data()
                             : ((k % 2 == 1) ? draft_multi_.data() : draft_multi2_.data());
                std::vector<float>& out_m = (k % 2 == 0) ? draft_multi_ : draft_multi2_;
                ex.mtp_cells_batch_argmax(batch_slots_, in_m, batch_cell_tok_.data(),
                                          batch_cell_pos_.data(), draft_sample_, out_m,
                                          draft_argmax_);
                for (int i = 0; i < G_total; ++i) {
                    Req& r = *all_real_[static_cast<size_t>(i)];
                    const int tok = draft_argmax_[static_cast<size_t>(i)];
                    r.spec_drafts[k] = tok;
                    if (k == 0) r.spec_draft = tok;
                }
            }
            if ((K_wave - 1) % 2 == 1) draft_multi_.swap(draft_multi2_);
        } else {
            draft_sample_.resize(static_cast<size_t>(G_total) * H);
            draft_multi_.resize(static_cast<size_t>(G_total) * W);
            if (K_wave >= 2) draft_multi2_.resize(static_cast<size_t>(G_total) * W);
            draft_logits_.resize(static_cast<size_t>(G_total) * V);
            for (int k = 0; k < K_wave; ++k) {
                if (k > 0) {
                    for (int i = 0; i < G_total; ++i) {
                        Req& r = *all_real_[static_cast<size_t>(i)];
                        batch_cell_pos_[static_cast<size_t>(i)] = r.spec_pos - 1 + k;
                        batch_cell_tok_[static_cast<size_t>(i)] = r.spec_drafts[k - 1];
                    }
                }
                const float* in_m =
                    (k == 0) ? batch_anchors_.data()
                             : ((k % 2 == 1) ? draft_multi_.data() : draft_multi2_.data());
                std::vector<float>& out_m = (k % 2 == 0) ? draft_multi_ : draft_multi2_;
                ex.mtp_cells_batch(batch_slots_, in_m, batch_cell_tok_.data(),
                                   batch_cell_pos_.data(), draft_sample_, out_m,
                                   &draft_logits_, /*need_outputs=*/true);
                for (int i = 0; i < G_total; ++i) {
                    Req& r = *all_real_[static_cast<size_t>(i)];
                    if (k == 0) {
                        const int tok = sample_row(
                            r, draft_logits_.data() + static_cast<size_t>(i) * V, r.generated);
                        r.spec_draft = tok;
                        r.spec_drafts[0] = tok;
                    } else {
                        hist_buf_.assign(r.generated.begin(), r.generated.end());
                        for (int j = 0; j < k; ++j) hist_buf_.push_back(r.spec_drafts[j]);
                        const int tok = sample_row(
                            r, draft_logits_.data() + static_cast<size_t>(i) * V, hist_buf_);
                        r.spec_drafts[k] = tok;
                    }
                }
            }
            if ((K_wave - 1) % 2 == 1) draft_multi_.swap(draft_multi2_);
        }
        const double draft_ms = ms_since(td0);
        if (trace) {
            LOG_INFO("sched trace: draft batch G=" + std::to_string(G_total) + " K=" +
                     std::to_string(K_wave) + " waves=" + std::to_string(nwaves) + " simple=" +
                     std::to_string(simple_all ? 1 : 0) + " slots=[" +
                     join_ints(batch_slots_, batch_slots_.size()) + "] ms=" +
                     std::to_string(static_cast<long long>(draft_ms)));
        }

        // ---- Phase B: per-wave verify + commit + rollback + update --------
        paste_slots_.clear();
        paste_toks_.clear();
        paste_cells_.clear();
        paste_mprev_.clear();
        int w_begin = 0;
        for (int wi = 0; wi < nwaves; ++wi) {
            const int w_end = batch_wave_ends_[static_cast<size_t>(wi)];
            run_spec_verify_wave(w_begin, w_end, wi, nwaves, K_wave, busy, used_dummy);
            w_begin = w_end;
        }

        // ---- Phase C: cross-wave batched paste (accepted && !done) --------
        double paste_ms = 0.0;
        if (!paste_slots_.empty()) {
            const auto tp0 = std::chrono::steady_clock::now();
            ex.mtp_cells_batch(paste_slots_, paste_mprev_.data(), paste_toks_.data(),
                               paste_cells_.data(), paste_sh_, paste_mo_, nullptr,
                               /*need_outputs=*/false);
            paste_ms = ms_since(tp0);
        }
        if (trace) {
            LOG_INFO("sched trace: paste batch G=" + std::to_string(paste_slots_.size()) +
                     " slots=[" + join_ints(paste_slots_, paste_slots_.size()) + "] ms=" +
                     std::to_string(static_cast<long long>(paste_ms)));
        }
    }

    void run_spec_verify_wave(const int w_begin, const int w_end, const int wave_idx,
                              const int nwaves, const int K_wave, const std::vector<char>& busy,
                              std::vector<char>& used_dummy) {
        const int steps = K_wave + 1;
        const size_t W = static_cast<size_t>(W_);
        const size_t V = static_cast<size_t>(vocab_);
        const auto tw0 = std::chrono::steady_clock::now();
        std::vector<Req*>& wr = wave_reqs_;
        wr.clear();
        for (int i = w_begin; i < w_end; ++i) {
            Req* r = all_real_[static_cast<size_t>(i)];
            if (r->finished || !r->spec_active) continue;
            if (r->should_abort && r->should_abort()) {
                mark_abort(*r);
                continue;
            }
            if (r->spec_pos + K_wave >= max_seq_) {
                mark_length(*r);
                continue;
            }
            wr.push_back(r);
        }
        const int G_real = static_cast<int>(wr.size());
        if (G_real == 0) return;

        // Per-wave fast-path predicate: every real slot's Sampler is a pure
        // argmax (temperature <= 0 && repeat_penalty == 1).
        bool use_argmax = (spec_lossy_g_ <= 0.0f);
        for (int g = 0; g < G_real && use_argmax; ++g) {
            if (!simple_greedy(*wr[static_cast<size_t>(g)])) {
                use_argmax = false;
                break;
            }
        }
        wave_drafts_.clear();
        wave_acc_.clear();
        wave_corr_.clear();
        for (int g = 0; g < G_real; ++g) {
            wave_drafts_.push_back(wr[static_cast<size_t>(g)]->spec_draft);
            wave_acc_.push_back(0);
            wave_corr_.push_back(-1);
        }

        // Phase 10/11A/Round2: pick smallest supported verify-G bucket (2, 4, 8, or 16) >= G_real.
        int G_target = 4;
        if (G_real <= 2 && pair_g2_) {
            G_target = 2;
        } else if (G_real <= 4) {
            G_target = 4;
        } else if (G_real <= 8) {
            G_target = 8;
        } else {
            G_target = 16;
        }
        std::vector<int>& dslots = wave_dslots_;
        dslots.clear();
        for (int s = 0; s < nslots && static_cast<int>(dslots.size()) < G_target - G_real; ++s) {
            const size_t si = static_cast<size_t>(s);
            if (busy[si] || used_dummy[si]) continue;
            dslots.push_back(s);
            used_dummy[si] = 1;
        }
        const int G4 = G_real + static_cast<int>(dslots.size());

        wave_slots_.clear();
        wave_tokens_.clear();
        wave_positions_.clear();
        for (int g = 0; g < G_real; ++g) {
            Req& r = *wr[static_cast<size_t>(g)];
            wave_slots_.push_back(r.slot);
            wave_tokens_.push_back(r.spec_first_token);
            for (int k = 0; k < steps - 1; ++k) wave_tokens_.push_back(r.spec_drafts[k]);
            for (int t = 0; t < steps; ++t) wave_positions_.push_back(r.spec_pos + t);
        }
        for (int s : dslots) {
            const size_t si = static_cast<size_t>(s);
            if (!dummy_active[si] || dummy_pos[si] + steps >= dummy_cap_) {
                reset_slot_device(s);
                dummy_active[si] = 1;
                dummy_pos[si] = 0;
                if (trace) LOG_INFO("sched trace: dummy reset slot=" + std::to_string(s));
            }
            const int dp = dummy_pos[si];
            wave_slots_.push_back(s);
            for (int t = 0; t < steps; ++t) {
                wave_tokens_.push_back(0);
                wave_positions_.push_back(dp + t);
            }
        }

        // Verify: G4 groups x steps tokens (pair-G / triple-G dynamic-slot graph).
        const auto tv0 = std::chrono::steady_clock::now();
        wave_multi_.resize(static_cast<size_t>(steps * G4) * W);
        if (use_argmax) {
            wave_argmax_.resize(static_cast<size_t>(steps * G4));
            ex.verify_pairs_step_argmax(wave_slots_, wave_tokens_, wave_positions_, wave_argmax_,
                                        &wave_multi_);
        } else {
            wave_logits_.resize(static_cast<size_t>(steps * G4) * V);
            ex.verify_pairs_step(wave_slots_, wave_tokens_, wave_positions_, wave_logits_,
                                 &wave_multi_);
        }
        const double verify_ms = ms_since(tv0);

        // Greedy accept + commit (generic K = steps - 1).
        wave_keep_.resize(static_cast<size_t>(G4));
        std::fill(wave_keep_.begin(), wave_keep_.end(), steps);  // dummies always keep=steps
        for (int g = 0; g < G_real; ++g) {
            Req& r = *wr[static_cast<size_t>(g)];
            int acc = 0;
            int correction = -1;
            if (use_argmax) {
                const int base = steps * g;
                while (acc < steps - 1 &&
                       wave_argmax_[static_cast<size_t>(base + acc)] == r.spec_drafts[acc]) {
                    ++acc;
                }
                correction = wave_argmax_[static_cast<size_t>(base + acc)];
            } else {
                const float* row0 =
                    wave_logits_.data() + static_cast<size_t>(steps * g) * V;
                hist_buf_.assign(r.generated.begin(), r.generated.end());
                for (int k = 0; k < steps; ++k) {
                    const float* rpk = row0 + static_cast<size_t>(k) * V;
                    const int tok = sample_row(r, rpk, hist_buf_);
                    correction = tok;
                    bool accept_k = (k < steps - 1 && tok == r.spec_drafts[k]);
                    if (!accept_k && k < steps - 1 && spec_lossy_g_ > 0.0f && simple_greedy(r)) {
                        const int d = r.spec_drafts[k];
                        if (d >= 0 && static_cast<size_t>(d) < V &&
                            (rpk[static_cast<size_t>(tok)] - rpk[static_cast<size_t>(d)]) <= spec_lossy_g_) {
                            accept_k = true;
                        }
                    }
                    if (accept_k) {
                        acc = k + 1;
                        hist_buf_.push_back(r.spec_drafts[k]);
                    } else {
                        break;
                    }
                }
            }
            wave_acc_[static_cast<size_t>(g)] = acc;
            wave_corr_[static_cast<size_t>(g)] = correction;
            wave_keep_[static_cast<size_t>(g)] = acc + 1;
            r.spec_drafted += steps - 1; r.spec_accepted += acc;
            status_drafted_ += steps - 1; status_accepted_ += acc;
            bool stop = false;
            for (int k = 0; k < acc && !stop; ++k) stop = spec_commit_token(r, r.spec_drafts[k]);
            if (!stop) stop = spec_commit_token(r, correction);
            (void)stop;
        }

        // Rollback right after verify (host token commits already applied).
        const auto tr0 = std::chrono::steady_clock::now();
        ex.rollback_verify_keep(wave_keep_);
        const double rb_ms = ms_since(tr0);

        // State update for unfinished real slots; slots with acc == K_wave record
        // paste candidates (Phase C batches them).
        wave_old_pos_.resize(static_cast<size_t>(G_real));
        for (int g = 0; g < G_real; ++g) {
            Req& r = *wr[static_cast<size_t>(g)];
            wave_old_pos_[static_cast<size_t>(g)] = r.spec_pos;
            if (r.finished) continue;
            const int acc = wave_acc_[static_cast<size_t>(g)];
            const int mrow = steps * g + acc;
            r.spec_anchor.assign(wave_multi_.begin() + static_cast<size_t>(mrow) * W,
                                 wave_multi_.begin() + static_cast<size_t>(mrow + 1) * W);
            r.spec_first_token = wave_corr_[static_cast<size_t>(g)];
            const int old_pos = r.spec_pos;
            r.spec_pos = old_pos + acc + 1;
            if (acc == K_wave) {
                const int drow = r.spec_draft_row;
                if (drow < 0 || drow >= batch_gtotal_) {
                    throw std::runtime_error("scheduler: bad spec_draft_row");
                }
                paste_slots_.push_back(r.slot);
                paste_toks_.push_back(r.spec_drafts[K_wave - 1]);
                paste_cells_.push_back(old_pos + K_wave - 1);
                const float* mp = draft_multi_.data() + static_cast<size_t>(drow) * W;
                paste_mprev_.insert(paste_mprev_.end(), mp, mp + W);
            }
        }
        for (int s : dslots) dummy_pos[static_cast<size_t>(s)] += steps;

        if (trace) {
            LOG_INFO("sched trace: wave slots=[" + join_ints(wave_slots_, wave_slots_.size()) +
                     "] drafts=[" + join_ints(wave_drafts_, wave_drafts_.size()) +
                     "] accepted=[" + join_ints(wave_acc_, wave_acc_.size()) + "] keep=[" +
                     join_ints(wave_keep_, static_cast<size_t>(G4)) + "] pos=[" +
                     join_ints(wave_old_pos_, wave_old_pos_.size()) + "] real=" +
                     std::to_string(G_real) + " dummies=" + std::to_string(dslots.size()) +
                     " simple=" + std::to_string(use_argmax ? 1 : 0) + " wave=" +
                     std::to_string(wave_idx) + "/" + std::to_string(nwaves) +
                     " verify_ms=" + std::to_string(static_cast<long long>(verify_ms)) +
                     " rb_ms=" + std::to_string(static_cast<long long>(rb_ms)) +
                     " total_ms=" + std::to_string(static_cast<long long>(ms_since(tw0))));
        }
    }

    // --- c=1 single-slot T=2/3/4 fast path (legacy slot-0 API) --------------
    void spec_single_fast_path(Req& r) {
        const size_t W = static_cast<size_t>(W_);
        const auto tw0 = std::chrono::steady_clock::now();
        const int old_pos = r.spec_pos;
        static const std::vector<int> slot0_vec = {0};
        int K = single_spec_k_;
        while (K > 1 && old_pos + K >= max_seq_) --K;
        const int T = K + 1;

        // Phase 9/10C/11B/12B/13: K-step chained MTP draft (K in {1..7}) via device argmax.
        const auto td0 = std::chrono::steady_clock::now();
        int drafts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (mtp_chain_) {
            int cell_pos0 = old_pos - 1;
            ex.mtp_draft_chain_argmax(slot0_vec, r.spec_anchor.data(), &r.spec_first_token,
                                      &cell_pos0, K, fast_draft_argmax_, &fast_multi_);
            if (static_cast<int>(fast_draft_argmax_.size()) != K) {
                throw std::runtime_error("scheduler: fast draft chain argmax size mismatch");
            }
            for (int k = 0; k < K; ++k) drafts[k] = fast_draft_argmax_[static_cast<size_t>(k)];
        } else {
            int prev_tok = r.spec_first_token;
            for (int k = 0; k < K; ++k) {
                const float* in_m =
                    (k == 0) ? r.spec_anchor.data()
                             : ((k % 2 == 1) ? fast_multi_.data() : fast_multi2_.data());
                std::vector<float>& out_m = (k % 2 == 0) ? fast_multi_ : fast_multi2_;
                int cell_pos = old_pos - 1 + k;
                ex.mtp_cells_batch_argmax(slot0_vec, in_m, &prev_tok, &cell_pos, fast_sh_, out_m,
                                          fast_draft_argmax_);
                if (fast_draft_argmax_.size() != 1) {
                    throw std::runtime_error("scheduler: fast draft argmax size mismatch");
                }
                drafts[k] = fast_draft_argmax_[0];
                prev_tok = drafts[k];
            }
            if ((K - 1) % 2 == 1) fast_multi_.swap(fast_multi2_);
        }
        r.spec_draft = drafts[0];
        const double draft_ms = ms_since(td0);

        // Verify [u, d0, ..., d_{K-1}] through slot-0 T=(K+1) ACLGraph + device topk argmax.
        std::vector<int> ids;
        ids.reserve(static_cast<size_t>(T));
        ids.push_back(r.spec_first_token);
        for (int k = 0; k < K; ++k) ids.push_back(drafts[k]);
        const auto tv0 = std::chrono::steady_clock::now();
        int accepted = 0;
        int correction = 0;
        if (spec_lossy_g_ > 0.0f) {
            std::vector<float> vlg =
                ex.forward_ex(ids, old_pos, /*all_logits=*/true, &fast_vmulti_,
                              /*record_checkpoints=*/true);
            const size_t V = static_cast<size_t>(vocab_);
            std::vector<int> top_ids(static_cast<size_t>(T), 0);
            std::vector<float> top_vals(static_cast<size_t>(T), -1e30f);
            for (int row = 0; row < T; ++row) {
                const float* rp = vlg.data() + static_cast<size_t>(row) * V;
                int bi = 0;
                float bv = rp[0];
                for (size_t vi = 1; vi < V; ++vi) {
                    if (rp[vi] > bv) { bv = rp[vi]; bi = static_cast<int>(vi); }
                }
                top_ids[static_cast<size_t>(row)] = bi;
                top_vals[static_cast<size_t>(row)] = bv;
            }
            while (accepted < K) {
                const int d = drafts[accepted];
                const float* rp = vlg.data() + static_cast<size_t>(accepted) * V;
                if (d == top_ids[static_cast<size_t>(accepted)] ||
                    (d >= 0 && static_cast<size_t>(d) < V &&
                     (top_vals[static_cast<size_t>(accepted)] - rp[static_cast<size_t>(d)]) <= spec_lossy_g_)) {
                    ++accepted;
                } else {
                    break;
                }
            }
            correction = top_ids[static_cast<size_t>(accepted)];
        } else {
            ex.verify_t2_slot0_argmax(ids, old_pos, &fast_vmulti_, fast_verify_argmax_);
            if (static_cast<int>(fast_verify_argmax_.size()) != T ||
                fast_vmulti_.size() < static_cast<size_t>(T) * W) {
                throw std::runtime_error("scheduler: fast verify argmax output size mismatch");
            }
            while (accepted < K &&
                   fast_verify_argmax_[static_cast<size_t>(accepted)] == drafts[accepted]) {
                ++accepted;
            }
            correction = fast_verify_argmax_[static_cast<size_t>(accepted)];
        }
        const double verify_ms = ms_since(tv0);
        bool stop = false;
        for (int k = 0; k < accepted && !stop; ++k) {
            stop = spec_commit_token(r, drafts[k]);
        }
        if (!stop) stop = spec_commit_token(r, correction);

        const auto tr0 = std::chrono::steady_clock::now();
        ex.rollback_after_verify(old_pos, accepted + 1);
        const double rb_ms = ms_since(tr0);

        double paste_ms = 0.0;
        if (!r.finished) {
            r.spec_anchor.assign(
                fast_vmulti_.begin() + static_cast<size_t>(accepted) * W,
                fast_vmulti_.begin() + static_cast<size_t>(accepted + 1) * W);
            r.spec_first_token = correction;
            r.spec_pos = old_pos + accepted + 1;
            if (accepted == K) {
                const auto tp0 = std::chrono::steady_clock::now();
                int tok = drafts[K - 1];
                int cp = old_pos + K - 1;  // SpecRunner: pos_ + K - 1
                ex.mtp_cells_batch(slot0_vec, fast_multi_.data(), &tok, &cp, paste_sh_, paste_mo_,
                                   nullptr, /*need_outputs=*/false);
                paste_ms = ms_since(tp0);
            }
        }
        if (trace) {
            std::string dstr = std::to_string(drafts[0]);
            for (int k = 1; k < K; ++k) dstr += "," + std::to_string(drafts[k]);
            LOG_INFO("sched trace: wave slots=[0] drafts=[" + dstr + "] accepted=[" +
                     std::to_string(accepted) + "] keep=[" + std::to_string(accepted + 1) +
                     "] pos=[" + std::to_string(old_pos) + "] real=1 fast=1 k=" +
                     std::to_string(K) + " draft_ms=" +
                     std::to_string(static_cast<long long>(draft_ms)) + " verify_ms=" +
                     std::to_string(static_cast<long long>(verify_ms)) + " rb_ms=" +
                     std::to_string(static_cast<long long>(rb_ms)) + " paste_ms=" +
                     std::to_string(static_cast<long long>(paste_ms)) + " total_ms=" +
                     std::to_string(static_cast<long long>(ms_since(tw0))));
        }
    }

    void maybe_log_status() {
        if (!status_log_) return;
        auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now - last_status_t_).count();
        if (ms < static_cast<double>(status_interval_ms_)) return;
        last_status_t_ = now;
        if (active.empty()) {
            status_decode_toks_ = status_drafted_ = status_accepted_ = status_prefill_toks_ = 0;
            return;
        }
        int np = 0, nd = 0; for (auto& rp : active) if (!rp->finished) (!rp->prefill_finished ? ++np : ++nd);
        char b[320];
        std::snprintf(b, sizeof(b),
                      "sched: status active=%zu prefill=%d decode=%d | prefill %.1f tok/s | decode %.1f tok/s (tpot=%.1fms) | mtp_acc=%.1f%%",
                      active.size(), np, nd, status_prefill_toks_ * 1e3 / ms,
                      status_decode_toks_ * 1e3 / ms,
                      status_decode_toks_ ? ms / status_decode_toks_ : 0.0,
                      status_drafted_ ? 100.0 * status_accepted_ / status_drafted_ : 0.0);
        LOG_INFO(b);
        status_decode_toks_ = status_drafted_ = status_accepted_ = status_prefill_toks_ = 0;
    }
    void reap_finished() {
        for (auto it = active.begin(); it != active.end();) {
            Req& r = **it;
            if (!r.finished) { ++it; continue; }
            if (status_log_) {
                auto now = std::chrono::steady_clock::now();
                int g = std::max(0, (int)r.generated.size() - r.prompt_len);
                double tot = std::chrono::duration<double, std::milli>(now - r.t_admit).count();
                double ttft = r.has_first_tok ? std::chrono::duration<double, std::milli>(r.t_first_tok - r.t_admit).count() : tot;
                double dec = std::max(0.0, tot - ttft);
                char b[256]; std::snprintf(b, 256, "sched: done req=%llu slot=%d reason=%s p=%d g=%d ttft=%.0fms tpot=%.1fms dec=%.1f tok/s tot=%.0fms mtp=%.1f%%", (unsigned long long)r.id, r.slot, r.finish_reason.c_str(), r.prompt_len, g, ttft, g>1?dec/(g-1):0, (g>1&&dec>0)?(g-1)*1e3/dec:0, tot, r.spec_drafted?100.0*r.spec_accepted/r.spec_drafted:0);
                LOG_INFO(b);
            }
            release_prompt_multi(r);
            try {
                r.promise.set_value(make_result(r));
            } catch (...) {
            }
            if (r.slot >= 0) {
                free_slots.push_back(r.slot);
                std::sort(free_slots.begin(), free_slots.end());
            }
            it = active.erase(it);
        }
    }

    void fail_all(const std::string& msg) {
        auto eptr = std::make_exception_ptr(std::runtime_error(msg));
        for (auto& r : active) {
            if (r->finished) continue;
            r->finished = true;
            try {
                r->promise.set_exception(eptr);
            } catch (...) {
            }
        }
        active.clear();
        std::deque<std::shared_ptr<Req>> pend;
        {
            std::lock_guard<std::mutex> lk(mu);
            pend.swap(pending);
        }
        for (auto& r : pend) {
            r->finished = true;
            try {
                r->promise.set_exception(eptr);
            } catch (...) {
            }
        }
        free_slots.clear();
        for (int s = 0; s < nslots; ++s) free_slots.push_back(s);
        std::fill(dummy_active.begin(), dummy_active.end(), 0);
        std::fill(dummy_pos.begin(), dummy_pos.end(), 0);
    }
};

// ===========================================================================
// Scheduler
// ===========================================================================

Scheduler::Scheduler(models::DeviceQwen4Executor& ex, const BpeTokenizer& tokenizer,
                     int spec_tokens, uint32_t master_seed,
                     std::function<uint32_t(const SamplingParams&)> seed_fn)
    : impl_(std::make_unique<Impl>(ex, tokenizer, spec_tokens, master_seed, std::move(seed_fn))) {
    impl_->start();
}

Scheduler::~Scheduler() {
    if (impl_) impl_->stop();
}

GenerateResult Scheduler::run(std::vector<int> prompt_ids, const SamplingParams& params,
                              const std::function<void(const std::string&)>& on_token,
                              const std::function<bool()>& should_abort,
                              std::vector<int> embed_override_positions,
                              std::vector<float> embed_override_data) {
    return impl_->run(std::move(prompt_ids), params, on_token, should_abort,
                      std::move(embed_override_positions), std::move(embed_override_data));
}

int Scheduler::slot_capacity() const { return impl_->nslots; }

void Scheduler::stop() {
    if (impl_) impl_->stop();
}

}  // namespace proto::runtime
