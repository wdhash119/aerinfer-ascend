// proto/runtime/engine.cpp
#include "proto/runtime/engine.h"
#include "proto/runtime/scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <thread>
#include <stdexcept>

namespace proto::runtime {

// ===========================================================================
// Engine
// ===========================================================================

namespace {

// Slot count resolution: EngineOptions::slots (CLI --slots) > PROTO_SLOTS env
// > default 8 (Phase 6 plan). Invalid / non-positive values fall back to the
// default; 1 is a valid single-slot configuration.
int resolve_slot_count(int opt_slots) {
    int n = opt_slots;
    if (n <= 0) {
        if (const char* e = std::getenv("PROTO_SLOTS")) {
            if (*e) {
                char* endp = nullptr;
                const long v = std::strtol(e, &endp, 10);
                if (endp != e && v > 0) n = static_cast<int>(v);
            }
        }
    }
    if (n <= 0) n = 8;
    if (n > 16) n = 16;
    return n;
}

// PROTO_ENGINE=device|legacy (default device). "legacy" keeps the original
// Qwen4Forward + Backend path; otherwise the Phase 2 DeviceQwen4Executor is
// used when the requested device is ascend.
std::string engine_mode_from_env() {
    const char* e = std::getenv("PROTO_ENGINE");
    if (e && std::string(e) == "legacy") return "legacy";
    return "device";
}

// True when a comma-separated PROTO_GRAPH_SIZES list contains the bucket `want`.
bool graph_sizes_has(const char* s, int want) {
    if (!s || !*s) return false;
    const std::string str(s);
    size_t pos = 0;
    while (pos <= str.size()) {
        const size_t comma = str.find(',', pos);
        const std::string tok =
            str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty() && std::atoi(tok.c_str()) == want) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

}  // namespace

Engine::Engine(const EngineOptions& opts)
    : opts_(opts) {
    // Load weights
    weights_.load(opts_.model_path);

    // Optional MTP speculative draft length (PROTO_SPEC_K env fallback).
    // Precedence: explicit opts_.spec_tokens (spec_explicit, incl. --spec-k 0)
    // > PROTO_SPEC_K (0..3) > engine default (device K=1, legacy/cpu 0).
    bool spec_explicit = opts_.spec_explicit || opts_.spec_tokens > 0;
    if (!spec_explicit) {
        if (const char* e = std::getenv("PROTO_SPEC_K")) {
            if (*e) {
                char* endp = nullptr;
                const long v = std::strtol(e, &endp, 10);
                if (endp != e && v >= 0) {
                    opts_.spec_tokens = static_cast<int>(v);
                    spec_explicit = true;
                }
            }
        }
    }
    if (opts_.spec_tokens < 0) opts_.spec_tokens = 0;
    if (opts_.spec_tokens > 3) opts_.spec_tokens = 3;

    // Sampling master seed: per-request RNGs derive from it (or use the
    // request's explicit SamplingParams::seed).
    master_seed_ = (opts_.sampling_seed_override >= 0)
                       ? static_cast<uint32_t>(opts_.sampling_seed_override)
                       : static_cast<uint32_t>(std::random_device{}());

    // Phase 2 pure-device engine: --device ascend and PROTO_ENGINE != legacy.
    // One shared DeviceQwen4Executor owns the whole HBM weight copy; requests
    // serialize on device_mu_. The legacy Backend is not initialized here so no
    // second device context / weight upload is created.
    if (opts_.device == "ascend" && engine_mode_from_env() != "legacy") {
        // Phase 5 device default: K=1 (balanced serving setting per the plan)
        // when neither --spec-k nor PROTO_SPEC_K was given. Explicitly disable
        // with --spec-k 0 / PROTO_SPEC_K=0 (or --device cpu / PROTO_ENGINE=legacy).
        // Phase 7: resolved BEFORE the executor is created so the graph-bucket
        // defaults below can pick the MTP K=1 pair-4 verify configuration.
        if (opts_.spec_tokens == 0 && !spec_explicit) opts_.spec_tokens = 1;

        // Phase 6B scheduler enablement: PROTO_SCHED=0 falls back to the
        // serialized single-executor loop; PROTO_MOE_W4A8=0 also disables it
        // (multi-slot step_batch requires the W4A8 device MoE).
        bool sched_enabled = true;
        if (const char* e = std::getenv("PROTO_SCHED")) {
            if (e[0] == '0' && e[1] == '\0') sched_enabled = false;
        }
        if (const char* e = std::getenv("PROTO_MOE_W4A8")) {
            if (e[0] == '0' && e[1] == '\0') sched_enabled = false;
        }
        // Serving default graph buckets (310P allows at most two ACLGraphs per
        // process). Explicit PROTO_GRAPH_SIZES / PROTO_PAIR_GRAPH always win.
        //   * scheduler + MTP K=1: bucket 2 = legacy T=2 single-slot verify
        //     graph (c=1 fast path), bucket 8 = pair-4 dynamic-slot verify
        //     graph (PROTO_PAIR_GRAPH=1, used by scheduler decode waves).
        //   * plain scheduler (spec_k 0/2/3): T=1 decode graph + width-8 plain
        //     batch graph (unchanged Phase 6 behavior).
        if (sched_enabled) {
            const bool spec_k1 = (opts_.spec_tokens == 1);
            if (!std::getenv("PROTO_GRAPH_SIZES")) {
                if (spec_k1) {
                    setenv("PROTO_GRAPH_SIZES", "2,8", 1);
                    LOG_INFO("engine: default PROTO_GRAPH_SIZES=2,8 for scheduler MTP K=1 "
                             "(T=2 verify graph + pair-4 dynamic-slot verify graph)");
                } else {
                    setenv("PROTO_GRAPH_SIZES", "1,8", 1);
                    LOG_INFO("engine: default PROTO_GRAPH_SIZES=1,8 for continuous batching "
                             "(T=1 graph + width-8 batch graph)");
                }
            } else if (spec_k1 && !graph_sizes_has(std::getenv("PROTO_GRAPH_SIZES"), 8)) {
                LOG_WARN(std::string("engine: PROTO_GRAPH_SIZES='") +
                         std::getenv("PROTO_GRAPH_SIZES") +
                         "' has no bucket 8; scheduler pair-4 verify will run eager (slow)");
            }
            if (!std::getenv("PROTO_PAIR_GRAPH")) {
                setenv("PROTO_PAIR_GRAPH", spec_k1 ? "1" : "0", 1);
                if (spec_k1) {
                    LOG_INFO("engine: default PROTO_PAIR_GRAPH=1 (pair-4 dynamic-slot "
                             "verify graph on bucket 8)");
                }
            } else if (spec_k1) {
                const char* pg = std::getenv("PROTO_PAIR_GRAPH");
                if (!(pg[0] == '1' && pg[1] == '\0')) {
                    LOG_WARN(std::string("engine: PROTO_PAIR_GRAPH='") + pg +
                             "' disables the pair-4 graph; scheduler verify will run eager (slow)");
                }
            } else {
                const char* pg = std::getenv("PROTO_PAIR_GRAPH");
                if (pg[0] == '1' && pg[1] == '\0') {
                    LOG_WARN("engine: PROTO_PAIR_GRAPH=1 with spec_k!=1 disables the plain "
                             "width-8 batch graph; scheduler plain decode runs eager");
                }
            }
        }
        models::DeviceQwen4Options dopts = models::DeviceQwen4Options::from_env();
        if (opts_.tp >= 0) dopts.tp = opts_.tp;
        if (opts_.aclgraph >= 0) dopts.aclgraph = (opts_.aclgraph != 0);
        if (opts_.max_seq_len > 0) {
            dopts.max_seq_len = opts_.max_seq_len;
            setenv("PROTO_DEVICE_MAX_SEQ", std::to_string(opts_.max_seq_len).c_str(), 1);
        }
        if (!opts_.kv_dtype.empty()) {
            dopts.kv_dtype = opts_.kv_dtype;
            setenv("PROTO_KV_DTYPE", opts_.kv_dtype.c_str(), 1);
        }
        if (!opts_.ple_backend.empty()) {
            dopts.ple_backend = opts_.ple_backend;
            setenv("PROTO_PLE_BACKEND", opts_.ple_backend.c_str(), 1);
        }
        int want_slots = resolve_slot_count(opts_.slots);
        if (want_slots > 8) want_slots = 8;  // device executor supports up to 8 slots
        dopts.slots = want_slots;
        device_exec_ = std::make_unique<models::DeviceQwen4Executor>(weights_, dopts);
        if (!device_exec_ || !device_exec_->ok()) {
            throw std::runtime_error("engine: device executor init failed");
        }
        if (opts_.spec_tokens > 0 && !device_exec_->mtp_available()) {
            LOG_WARN("engine: device executor has no MTP draft block; "
                     "ignoring spec_tokens=" + std::to_string(opts_.spec_tokens));
            opts_.spec_tokens = 0;
        }
        tokenizer_.load_from_gguf(weights_.file());

        // Phase 6B continuous-batching scheduler.
        int active_slots = 1;
        if (sched_enabled) {
            scheduler_ = std::make_unique<Scheduler>(
                *device_exec_, tokenizer_, opts_.spec_tokens, master_seed_,
                [this](const SamplingParams& p) { return next_request_seed(p); });
            active_slots = scheduler_->slot_capacity();
        }
        LOG_INFO("engine ready: model=" + opts_.model_path +
                 " device=ascend(device-executor) tp=" +
                 std::to_string(device_exec_->world_size()) +
                 " slots=" + std::to_string(active_slots) +
                 (scheduler_ ? " (continuous-batching)" : " (serialized)") +
                 " spec_k=" + std::to_string(opts_.spec_tokens) +
                 " sched=" + std::to_string(scheduler_ ? 1 : 0));
        if (!opts_.vision_model_path.empty()) {
            const auto vb = models::parse_vision_backend(opts_.vision_device);
            if (vb != models::VisionBackend::None) {
                models::VisionOptions vopts;
                vopts.model_path = opts_.vision_model_path;
                vopts.backend = vb;
                vopts.device_id = opts_.vision_device_id;
                vopts.max_pixels = opts_.vision_max_pixels;
                vision_ = std::make_unique<models::Qwen4VisionEncoder>(vopts);
            }
        }
        return;
    }

    // Backend
    backend_ = device::Backend::create(opts_.device);
    if (!backend_) throw std::runtime_error("engine: no backend");
    if (!backend_->init(opts_.device_id)) {
        throw std::runtime_error("engine: backend init failed");
    }

    // Forward pool: one stateful Qwen4Forward per concurrent request; all
    // slots share the read-only weights and one device weight cache.
    const int nslots = resolve_slot_count(opts_.slots);
    models::WeightCache shared_cache;
    forwards_.reserve(static_cast<size_t>(nslots));
    for (int i = 0; i < nslots; ++i) {
        forwards_.push_back(
            std::make_unique<models::Qwen4Forward>(weights_, backend_.get(), shared_cache));
    }
    slot_busy_.assign(static_cast<size_t>(nslots), 0);

    // Pre-dequantize the shared router/shared-gate tensors whose lazy
    // TensorView::dequantized() cache is not internally locked: initializing
    // them once here keeps concurrent first requests race-free.
    {
        const auto& c = weights_.config();
        const uint32_t nl = std::max(c.text_layers, c.num_hidden_layers);
        for (uint32_t L = 0; L < nl; ++L) {
            for (const char* suf : {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"}) {
                if (const TensorView* t = weights_.tensor(models::Qwen4Weights::layer_name(L, suf))) {
                    const_cast<TensorView*>(t)->dequantized();
                }
            }
        }
    }

    // Tokenizer from GGUF
    tokenizer_.load_from_gguf(weights_.file());

    LOG_INFO("engine ready: model=" + opts_.model_path + " device=" + backend_->name() +
             " slots=" + std::to_string(nslots));
    if (!opts_.vision_model_path.empty()) {
        const auto vb = models::parse_vision_backend(opts_.vision_device);
        if (vb != models::VisionBackend::None) {
            models::VisionOptions vopts;
            vopts.model_path = opts_.vision_model_path;
            vopts.backend = vb;
            vopts.device_id = opts_.vision_device_id;
            vopts.max_pixels = opts_.vision_max_pixels;
            vision_ = std::make_unique<models::Qwen4VisionEncoder>(vopts);
        }
    }
}

Engine::~Engine() {
    // Stop the scheduler thread first (it drives device_exec_), then release
    // the device executor (it holds its own rank threads / HBM), then the
    // legacy slot forwards while the backend context is alive.
    scheduler_.reset();
    device_exec_.reset();
    forwards_.clear();
    if (backend_) backend_->shutdown();
}

Engine::SlotLease::~SlotLease() {
    if (eng_) eng_->release_slot(idx_);
}

Engine::SlotLease Engine::acquire_slot() {
    std::unique_lock<std::mutex> lk(slot_mu_);
    for (;;) {
        for (size_t i = 0; i < forwards_.size(); ++i) {
            if (!slot_busy_[i]) {
                slot_busy_[i] = 1;
                return SlotLease(this, i, forwards_[i].get());
            }
        }
        slot_cv_.wait(lk);
    }
}

void Engine::release_slot(size_t idx) {
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        if (idx < slot_busy_.size()) slot_busy_[idx] = 0;
    }
    slot_cv_.notify_one();
}

uint32_t Engine::next_request_seed(const SamplingParams& params) {
    if (params.seed >= 0) return static_cast<uint32_t>(params.seed);
    const uint64_t seq = request_seq_.fetch_add(1, std::memory_order_relaxed);
    uint64_t x = (static_cast<uint64_t>(master_seed_) << 32) ^ (seq + 0x9E3779B97F4A7C15ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return static_cast<uint32_t>(x ^ (x >> 32));
}

GenerateResult Engine::generate(const GenerateRequest& req) {
    // Render chat template + tokenize before taking a slot (read-only tokenizer).
    std::string prompt = render_qwen4_chat_ex(req.messages, req.chat_opts, true, req.system_prompt);

    std::vector<std::string> all_images;
    for (const auto& m : req.messages) {
        for (const auto& img : m.images) all_images.push_back(img);
    }

    std::vector<int> ids;
    std::vector<int> embed_ov_pos;
    std::vector<float> embed_ov_data;

    if (!all_images.empty() && vision_) {
        const auto& vc = vision_->config();
        const int H = static_cast<int>(weights_.config().hidden_size);
        const std::string marker = "<|image_pad|>";
        size_t pos_str = 0;
        size_t img_idx = 0;
        bool first_seg = true;
        while (pos_str <= prompt.size()) {
            size_t found = (img_idx < all_images.size()) ? prompt.find(marker, pos_str)
                                                         : std::string::npos;
            std::string seg = (found == std::string::npos) ? prompt.substr(pos_str)
                                                           : prompt.substr(pos_str, found - pos_str);
            if (!seg.empty() || first_seg) {
                auto seg_ids = tokenizer_.encode(seg, first_seg);
                ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
            }
            first_seg = false;
            if (found == std::string::npos) break;

            models::VisionOutput vo = vision_->encode_image_source(all_images[img_idx]);
            char vbuf[160];
            std::snprintf(vbuf, sizeof(vbuf),
                          "vision: encoded img#%zu (%s) grid=%dx%d tokens=%d prep=%.1fms enc=%.1fms",
                          img_idx, models::vision_backend_name(vision_->active_backend()),
                          vo.grid_h, vo.grid_w, vo.num_tokens, vo.preprocess_ms, vo.encode_ms);
            LOG_INFO(vbuf);

            ids.push_back(vc.vision_start_token_id);
            const int base_pos = static_cast<int>(ids.size());
            for (int t = 0; t < vo.num_tokens; ++t) {
                ids.push_back(vc.image_token_id);
                embed_ov_pos.push_back(base_pos + t);
            }
            ids.push_back(vc.vision_end_token_id);
            if (vo.embeds.size() == static_cast<size_t>(vo.num_tokens) * static_cast<size_t>(H)) {
                embed_ov_data.insert(embed_ov_data.end(), vo.embeds.begin(), vo.embeds.end());
            } else {
                throw std::runtime_error("vision: output hidden size mismatch with LLM");
            }
            pos_str = found + marker.size();
            ++img_idx;
        }
    } else {
        ids = tokenizer_.encode(prompt, true);
    }

    // Apply sampling params
    SamplingParams params = req.sampling;
    if (!params.ignore_eos && params.stop_tokens.empty()) {
        params.stop_tokens.push_back(static_cast<int>(tokenizer_.eos_id()));
    }
    if (!params.ignore_eos) {
        auto im_end = tokenizer_.encode("<|im_end|>", false);
        if (im_end.size() == 1) {
            int id = im_end[0];
            if (std::find(params.stop_tokens.begin(), params.stop_tokens.end(), id) ==
                params.stop_tokens.end()) {
                params.stop_tokens.push_back(id);
            }
        }
    }

    if (device_exec_) {
        if (scheduler_) {
            return scheduler_->run(std::move(ids), params, req.on_token, req.should_abort,
                                   std::move(embed_ov_pos), std::move(embed_ov_data));
        }
        std::lock_guard<std::mutex> lk(device_mu_);
        if (!embed_ov_pos.empty()) {
            device_exec_->set_slot_embed_overrides(0, embed_ov_pos, embed_ov_data);
        } else {
            device_exec_->clear_slot_embed_overrides(0);
        }
        std::mt19937 rng(next_request_seed(params));
        Sampler sampler(rng);
        return run_loop_dev(*device_exec_, sampler, std::move(ids), params,
                            req.on_token, req.should_abort);
    }

    SlotLease lease = acquire_slot();
    std::mt19937 rng(next_request_seed(params));
    Sampler sampler(rng);
    return run_loop(lease.fw(), sampler, std::move(ids), params, req.on_token, req.should_abort);
}

int Engine::active_slots() const {
    if (scheduler_) return scheduler_->slot_capacity();
    if (!forwards_.empty()) return static_cast<int>(forwards_.size());
    return 1;
}

int Engine::active_world_size() const {
    if (device_exec_) return device_exec_->world_size();
    return 1;
}

std::string Engine::active_kv_dtype() const {
    if (!opts_.kv_dtype.empty()) return opts_.kv_dtype;
    if (const char* e = std::getenv("PROTO_KV_DTYPE")) {
        if (*e) return std::string(e);
    }
    return "fp16";
}

std::string Engine::active_vision_backend() const {
    if (!vision_) return "none";
    return models::vision_backend_name(vision_->active_backend());
}

GenerateResult Engine::complete(const std::string& prompt, const SamplingParams& params) {
    auto ids = tokenizer_.encode(prompt, false);
    SamplingParams p = params;
    if (!p.ignore_eos && p.stop_tokens.empty()) {
        p.stop_tokens.push_back(static_cast<int>(tokenizer_.eos_id()));
    }
    if (device_exec_) {
        if (scheduler_) {
            return scheduler_->run(std::move(ids), p, nullptr, nullptr);
        }
        std::lock_guard<std::mutex> lk(device_mu_);
        std::mt19937 rng(next_request_seed(p));
        Sampler sampler(rng);
        return run_loop_dev(*device_exec_, sampler, std::move(ids), p, nullptr, nullptr);
    }
    SlotLease lease = acquire_slot();
    std::mt19937 rng(next_request_seed(p));
    Sampler sampler(rng);
    return run_loop(lease.fw(), sampler, std::move(ids), p, nullptr, nullptr);
}

GenerateResult Engine::run_loop_dev(
    models::DeviceQwen4Executor& ex, Sampler& sampler,
    std::vector<int> prompt_ids, const SamplingParams& params,
    const std::function<void(const std::string&)>& on_token,
    const std::function<bool()>& should_abort) {
    // MTP speculative decoding: greedy sampling only and only when the device
    // executor actually exposes the blk.40 draft block.
    if (opts_.spec_tokens > 0 && params.temperature <= 0.0f && ex.mtp_available()) {
        return run_loop_spec_impl(ex, sampler, std::move(prompt_ids), params, on_token,
                                  should_abort);
    }
    GenerateResult result;
    result.prompt_tokens = static_cast<int>(prompt_ids.size());

    ex.reset();

    // Process prompt (batch=1, full sequence)
    std::vector<float> logits = ex.forward(prompt_ids, 0);

    std::vector<int> generated = prompt_ids;
    std::string text_acc;

    for (int step = 0; step < params.max_tokens; ++step) {
        if (should_abort && should_abort()) {
            result.aborted = true;
            result.finish_reason = "abort";
            break;
        }

        int next = sampler.sample(logits, generated, params);
        generated.push_back(next);

        bool stop = false;
        for (int st : params.stop_tokens) {
            if (next == st) { stop = true; break; }
        }

        std::string token_text = tokenizer_.decode_token(next);
        if (!stop) {
            text_acc += token_text;
            if (on_token) on_token(token_text);
        }

        if (stop) {
            result.finish_reason = "stop";
            break;
        }

        if (step == params.max_tokens - 1) {
            result.finish_reason = "length";
            break;
        }

        // Incremental device forward for the new token only.
        logits = ex.forward({next}, static_cast<int>(generated.size()) - 1);
    }

    result.text = text_acc;
    result.token_ids = std::vector<int>(generated.begin() + prompt_ids.size(), generated.end());
    result.completion_tokens = static_cast<int>(result.token_ids.size());
    return result;
}

GenerateResult Engine::run_loop(
    models::Qwen4Forward& forward, Sampler& sampler,
    std::vector<int> prompt_ids, const SamplingParams& params,
    const std::function<void(const std::string&)>& on_token,
    const std::function<bool()>& should_abort) {
    if (opts_.spec_tokens > 0 && params.temperature <= 0.0f && forward.mtp_available()) {
        return run_loop_spec_impl(forward, sampler, std::move(prompt_ids), params, on_token,
                                  should_abort);
    }
    GenerateResult result;
    result.prompt_tokens = static_cast<int>(prompt_ids.size());

    forward.reset();

    // Process prompt (batch=1, full sequence)
    std::vector<float> logits = forward.forward(prompt_ids, 0);

    std::vector<int> generated = prompt_ids;
    std::string text_acc;

    for (int step = 0; step < params.max_tokens; ++step) {
        if (should_abort && should_abort()) {
            result.aborted = true;
            result.finish_reason = "abort";
            break;
        }

        int next = sampler.sample(logits, generated, params);
        generated.push_back(next);

        // Stop conditions
        bool stop = false;
        for (int st : params.stop_tokens) {
            if (next == st) { stop = true; break; }
        }

        std::string token_text = tokenizer_.decode_token(next);
        if (!stop) {
            text_acc += token_text;
            if (!params.stop_strings.empty()) {
                std::string matched;
                size_t spos = find_stop_string(text_acc, params.stop_strings, &matched);
                if (spos != std::string::npos) {
                    text_acc.resize(spos);
                    result.stop_sequence = std::move(matched);
                    stop = true;
                } else if (on_token) {
                    on_token(token_text);
                }
            } else if (on_token) {
                on_token(token_text);
            }
        }

        if (stop) {
            result.finish_reason = "stop";
            break;
        }

        if (step == params.max_tokens - 1) {
            result.finish_reason = "length";
            break;
        }

        // Incremental forward: only the new token (pos_offset == seq_len()
        // takes the cached-state path inside Qwen4Forward::forward).
        logits = forward.forward({next}, static_cast<int>(generated.size()) - 1);
    }

    result.text = text_acc;
    result.token_ids = std::vector<int>(generated.begin() + prompt_ids.size(), generated.end());
    result.completion_tokens = static_cast<int>(result.token_ids.size());
    return result;
}

template <typename ForwardT>
GenerateResult Engine::run_loop_spec_impl(
    ForwardT& forward, Sampler& sampler,
    std::vector<int> prompt_ids, const SamplingParams& params,
    const std::function<void(const std::string&)>& on_token,
    const std::function<bool()>& should_abort) {
    GenerateResult result;
    result.prompt_tokens = static_cast<int>(prompt_ids.size());
    const int K = opts_.spec_tokens;
    const int vocab = static_cast<int>(config().vocab_size);
    forward.reset();
    forward.mtp_reset();

    std::vector<int> generated = prompt_ids;
    std::string text_acc;

    // Greedy sampler with the same repeat-penalty semantics as Sampler::sample
    // (temperature <= 0 is guaranteed by the dispatch in run_loop).
    auto greedy = [&](const float* row, const std::vector<int>& history) -> int {
        std::vector<float> lg(row, row + vocab);
        return sampler.sample(lg, history, params);
    };
    // Commit one token with the engine's stop / length / abort semantics.
    // Returns true when generation must stop.
    auto commit_token = [&](int tok) -> bool {
        if (should_abort && should_abort()) {
            result.aborted = true;
            result.finish_reason = "abort";
            return true;
        }
        generated.push_back(tok);
        bool stop = false;
        for (int st : params.stop_tokens) {
            if (tok == st) { stop = true; break; }
        }
        if (!stop) {
            std::string token_text = tokenizer_.decode_token(tok);
            text_acc += token_text;
            if (on_token) on_token(token_text);
        }
        if (stop) {
            result.finish_reason = "stop";
            return true;
        }
        if (static_cast<int>(generated.size()) - result.prompt_tokens >= params.max_tokens) {
            result.finish_reason = "length";
            return true;
        }
        return false;
    };

    // Prefill: last-position logits + the pre-final-mixer multi stream for the
    // MTP warm-up.
    std::vector<float> prefill_multi;
    std::vector<float> logits = forward.forward_ex(prompt_ids, 0, false, &prefill_multi, false);

    // First token u (position P): emitted before the speculative rounds so every
    // round starts with "u already committed, main processed 0..P-1".
    int u = greedy(logits.data(), generated);
    if (params.max_tokens > 0 && commit_token(u)) {
        result.text = text_acc;
        result.token_ids = std::vector<int>(generated.begin() + prompt_ids.size(), generated.end());
        result.completion_tokens = static_cast<int>(result.token_ids.size());
        return result;
    }

    SpecRunnerT<ForwardT> runner(forward, K);
    runner.begin(prompt_ids, prefill_multi, u);

    while (true) {
        if (should_abort && should_abort()) {
            result.aborted = true;
            result.finish_reason = "abort";
            break;
        }
        const int remaining = params.max_tokens -
                              (static_cast<int>(generated.size()) - result.prompt_tokens);
        if (remaining <= 0) {
            result.finish_reason = "length";
            break;
        }

        // Draft chain: d_s uses history = generated + d_0..d_{s-1}.
        std::vector<int> hist = generated;
        std::vector<int> drafts;
        runner.draft([&](const float* row) -> int {
            const int tok = greedy(row, hist);
            hist.push_back(tok);
            return tok;
        }, drafts);
        runner.verify(drafts);

        // Greedy verification: accept drafts while the target's greedy token at
        // each position equals the draft (row j -> position P+j+1, history =
        // generated + drafts[0..j-1]).
        int accepted = 0;
        int correction = -1;
        std::vector<int> vhist = generated;
        for (int j = 0; j < K; ++j) {
            const int target = greedy(runner.verify_logits_row(j), vhist);
            if (target == drafts[static_cast<size_t>(j)]) {
                ++accepted;
                vhist.push_back(drafts[static_cast<size_t>(j)]);
            } else {
                correction = target;
                break;
            }
        }
        if (correction < 0) {
            // All drafts accepted: bonus token from the last row.
            correction = greedy(runner.verify_logits_row(K), vhist);
        }

        bool stop = false;
        for (int j = 0; j < accepted && !stop; ++j) {
            stop = commit_token(drafts[static_cast<size_t>(j)]);
        }
        if (!stop) stop = commit_token(correction);
        // Commit the round's state (not needed after a stop, but cheap and
        // keeps the forward state consistent for diagnostics).
        runner.commit(accepted, correction);
        if (stop) break;
    }

    result.text = text_acc;
    result.token_ids = std::vector<int>(generated.begin() + prompt_ids.size(), generated.end());
    result.completion_tokens = static_cast<int>(result.token_ids.size());
    return result;
}

}  // namespace proto::runtime
