// tools/bench.cpp — fixed-workload baseline benchmark (aerinfer-bench).
//
// Follows the engine-tuning-kit baseline-record methodology: a fixed prompt,
// greedy decode, a warm-up pass, repeated runs, median reported. Kept separate
// from the engine so the measurement driver never goes through the code being
// measured (only the model forward).
//
// Usage: aerinfer-bench <model.gguf> [--device cpu|ascend] [--prompt "..."]
//                    [--decode N] [--runs R] [--warmup W] [--spec-k K]
//
// Engine selection: with --device ascend and PROTO_ENGINE != legacy (default
// device) the Phase 2 DeviceQwen4Executor runs the 40 text layers on device
// (CPU MoE fallback); PROTO_ENGINE=legacy or --device cpu keep the original
// Qwen4Forward path bit-for-bit.
#include "proto/device.h"
#include "proto/models/qwen4.h"
#include "proto/models/qwen4_forward.h"
#include "proto/models/qwen4_device.h"
#include "proto/runtime/engine.h"
#include "proto/runtime/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace proto;

namespace {

int argmax_ptr(const float* p, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (p[i] > p[best]) best = i;
    }
    return best;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// PROTO_ENGINE=device|legacy (default device).
std::string engine_mode_from_env() {
    const char* e = std::getenv("PROTO_ENGINE");
    if (e && std::string(e) == "legacy") return "legacy";
    return "device";
}

// Plain (non-speculative) prefill + greedy decode benchmark. Shared by the
// legacy Qwen4Forward and the Phase 2 DeviceQwen4Executor; both expose
// forward(ids, pos_offset) with identical semantics.
template <typename ForwardT>
void run_plain_bench(ForwardT& fw, const std::vector<int>& ids, int decode_steps, int runs,
                     int warmup) {
    for (int i = 0; i < warmup; ++i) (void)fw.forward(ids, 0);

    std::vector<double> prefill_s, decode_ms;
    for (int r = 0; r < runs; ++r) {
        const auto a = std::chrono::steady_clock::now();
        auto logits = fw.forward(ids, 0);
        const auto b = std::chrono::steady_clock::now();
        const double pf = std::chrono::duration<double>(b - a).count();

        double dec_ms_sum = 0.0;
        std::vector<int> gen = ids;
        for (int s = 0; s < decode_steps; ++s) {
            int best = 0;
            for (size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > logits[best]) best = static_cast<int>(i);
            }
            gen.push_back(best);
            const auto c = std::chrono::steady_clock::now();
            logits = fw.forward({best}, static_cast<int>(gen.size()) - 1);
            const auto d = std::chrono::steady_clock::now();
            dec_ms_sum += std::chrono::duration<double, std::milli>(d - c).count();
        }
        const double ms_per_tok = decode_steps > 0 ? dec_ms_sum / decode_steps : 0.0;
        prefill_s.push_back(pf);
        decode_ms.push_back(ms_per_tok);
        std::printf("run %d: prefill=%.3f s (%.2f tok/s)  decode=%.1f ms/tok (%.2f tok/s)\n",
                    r, pf, ids.size() / (pf > 0 ? pf : 1.0), ms_per_tok,
                    ms_per_tok > 0 ? 1000.0 / ms_per_tok : 0.0);
    }
    std::printf("median: prefill=%.3f s  decode=%.1f ms/tok\n", median_of(prefill_s),
                median_of(decode_ms));
}

// Phase 6B concurrency smoke: C concurrent greedy requests through the Engine
// (device => continuous-batching Scheduler, cpu/legacy => forward pool). Reports
// per-request TTFT / TPOT and aggregate decode throughput.
void run_concurrency_bench(const std::string& model, const std::string& device,
                           const std::string& prompt, int decode_steps, int concurrency,
                           int spec_k, int slots) {
    runtime::EngineOptions eo;
    eo.model_path = model;
    eo.device = device;
    eo.slots = slots;
    eo.spec_explicit = true;
    eo.spec_tokens = spec_k;
    runtime::Engine eng(eo);
    runtime::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = decode_steps;
    sp.stop_tokens.push_back(static_cast<int>(eng.tokenizer().eos_id()));

    // Warmup one full request through the same chat path (triggers first-use
    // ACLGraph captures before the measured concurrent runs).
    {
        runtime::GenerateRequest greq;
        runtime::ChatMessage msg;
        msg.role = "user";
        msg.content = prompt;
        greq.messages.push_back(msg);
        greq.sampling = sp;
        auto r = eng.generate(greq);
        std::printf("concurrency warmup: prompt_tokens=%d completion_tokens=%d\n",
                    r.prompt_tokens, r.completion_tokens);
    }

    std::vector<double> total_ms(static_cast<size_t>(concurrency), 0.0);
    std::vector<int> toks(static_cast<size_t>(concurrency), 0);
    std::vector<std::string> texts(static_cast<size_t>(concurrency));
    std::mutex mu;
    std::condition_variable cv;
    int ready = 0;
    bool go = false;
    std::vector<std::thread> threads;
    const auto wall0 = std::chrono::steady_clock::now();
    for (int i = 0; i < concurrency; ++i) {
        threads.emplace_back([&, i]() {
            {
                std::unique_lock<std::mutex> lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] { return go; });
            }
            const auto a = std::chrono::steady_clock::now();
            runtime::GenerateRequest greq;
            runtime::ChatMessage msg;
            msg.role = "user";
            msg.content = prompt;
            greq.messages.push_back(msg);
            greq.sampling = sp;
            auto r = eng.generate(greq);
            const auto b = std::chrono::steady_clock::now();
            total_ms[static_cast<size_t>(i)] =
                std::chrono::duration<double, std::milli>(b - a).count();
            toks[static_cast<size_t>(i)] = r.completion_tokens;
            texts[static_cast<size_t>(i)] = r.text;
        });
    }
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return ready == concurrency; });
        go = true;
    }
    cv.notify_all();
    for (auto& t : threads) t.join();
    const auto wall1 = std::chrono::steady_clock::now();

    int total_tokens = 0;
    for (int t : toks) total_tokens += t;
    const double wall_s = std::chrono::duration<double>(wall1 - wall0).count();
    std::printf("concurrency=%d  wall=%.3f s  tokens=%d  aggregate=%.2f tok/s\n",
                concurrency, wall_s, total_tokens, wall_s > 0 ? total_tokens / wall_s : 0.0);
    for (int i = 0; i < concurrency; ++i) {
        const int n = toks[static_cast<size_t>(i)];
        const double tot = total_ms[static_cast<size_t>(i)];
        std::printf("  req %d: tokens=%d  total=%.1f ms  tpot=%.2f ms/tok  text=\"%s\"\n", i, n,
                    tot, n > 0 ? tot / n : 0.0, texts[static_cast<size_t>(i)].c_str());
    }
}

// Speculative-decoding benchmark shared by the legacy Qwen4Forward and the
// device executor: each round drafts K tokens and verifies them in one T=K+1
// main forward; decode ms/tok is the round time divided by the tokens the round
// commits.
template <typename ForwardT>
void run_spec_bench(ForwardT& fw, const std::vector<int>& ids, int decode_steps, int runs,
                    int warmup, int spec) {
    const int vocab = static_cast<int>(fw.config().vocab_size);
    // One full speculative generation pass: prefill + greedy spec rounds. Used
    // for both warmup (timings discarded) and the measured runs so the warmup
    // really enters the spec path. The previous warmup only ran a plain
    // prefill, so run 0 paid one-off costs on first use (T=2 verify ACLGraph
    // capture, lazy MTP/T2 buffers) and its per-token number was inflated.
    auto spec_pass = [&](bool timed, int r, double* pf_out, double* ms_out,
                         double* acc_out, double* avg_out) {
        fw.reset();
        fw.mtp_reset();
        std::vector<float> multi;
        const auto a = std::chrono::steady_clock::now();
        auto logits = fw.forward_ex(ids, 0, false, &multi, false);
        const auto b = std::chrono::steady_clock::now();
        const double pf = std::chrono::duration<double>(b - a).count();

        const int u = argmax_ptr(logits.data(), vocab);
        runtime::SpecRunnerT<ForwardT> runner(fw, spec);
        runner.begin(ids, multi, u);
        int gen = 0;  // tokens committed by the measured rounds
        int rounds = 0, accepted_sum = 0;
        double round_ms = 0.0;
        std::vector<int> drafts;
        while (gen < decode_steps) {
            const auto c0 = std::chrono::steady_clock::now();
            runner.draft([&](const float* row) { return argmax_ptr(row, vocab); }, drafts);
            runner.verify(drafts);
            int acc = 0;
            int correction = -1;
            for (int j = 0; j < spec; ++j) {
                const int target = argmax_ptr(runner.verify_logits_row(j), vocab);
                if (target == drafts[static_cast<size_t>(j)]) acc++;
                else { correction = target; break; }
            }
            if (correction < 0) correction = argmax_ptr(runner.verify_logits_row(spec), vocab);
            runner.commit(acc, correction);
            const auto c1 = std::chrono::steady_clock::now();
            round_ms += std::chrono::duration<double, std::milli>(c1 - c0).count();
            gen += acc + 1;
            accepted_sum += acc;
            rounds++;
        }
        const double ms_per_tok = round_ms / gen;
        const double acc_rate =
            rounds > 0 ? static_cast<double>(accepted_sum) / (rounds * spec) : 0.0;
        const double avg_accept =
            rounds > 0 ? static_cast<double>(accepted_sum) / rounds : 0.0;
        if (timed) {
            std::printf("run %d: prefill=%.3f s (%.2f tok/s)  decode=%.1f ms/tok (%.2f tok/s)  "
                        "spec_k=%d acc=%.1f%% avg_accept=%.2f rounds=%d tokens=%d\n",
                        r, pf, ids.size() / (pf > 0 ? pf : 1.0), ms_per_tok,
                        ms_per_tok > 0 ? 1000.0 / ms_per_tok : 0.0, spec,
                        100.0 * acc_rate, avg_accept, rounds, gen);
        }
        *pf_out = pf;
        *ms_out = ms_per_tok;
        *acc_out = acc_rate;
        *avg_out = avg_accept;
    };

    for (int i = 0; i < warmup; ++i) {
        double wp = 0.0, wm = 0.0, wa = 0.0, wavg = 0.0;
        spec_pass(false, -1, &wp, &wm, &wa, &wavg);
    }
    std::vector<double> prefill_s, decode_ms, acc_rate, avg_accept;
    for (int r = 0; r < runs; ++r) {
        double pf = 0.0, ms_per_tok = 0.0, ar = 0.0, aa = 0.0;
        spec_pass(true, r, &pf, &ms_per_tok, &ar, &aa);
        prefill_s.push_back(pf);
        decode_ms.push_back(ms_per_tok);
        acc_rate.push_back(ar);
        avg_accept.push_back(aa);
    }
    std::printf("median: prefill=%.3f s  decode=%.1f ms/tok (%.2f tok/s)  acc=%.1f%%  avg_accept=%.2f\n",
                median_of(prefill_s), median_of(decode_ms),
                median_of(decode_ms) > 0 ? 1000.0 / median_of(decode_ms) : 0.0,
                100.0 * median_of(acc_rate), median_of(avg_accept));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: aerinfer-bench <model.gguf> [--device cpu|ascend] [--prompt \"...\"]\n"
                     "                   [--decode N] [--runs R] [--warmup W] [--spec-k K]\n"
                     "                   [--slots S] [--concurrency C]\n");
        return 1;
    }
    std::string model = argv[1];
    std::string device = "cpu";
    std::string prompt = "The capital of France is";
    int decode_steps = 8;
    int runs = 3;
    int warmup = 1;
    int spec_k = 0;
    int slots = 0;
    int concurrency = 0;
    if (const char* e = std::getenv("PROTO_SPEC_K")) {
        const int v = std::atoi(e);
        if (v > 0) spec_k = v;
    }
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--device") device = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--decode") decode_steps = std::atoi(next().c_str());
        else if (a == "--runs") runs = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--spec-k") spec_k = std::atoi(next().c_str());
        else if (a == "--slots") slots = std::atoi(next().c_str());
        else if (a == "--concurrency") concurrency = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); return 1; }
    }
    if (spec_k < 0) spec_k = 0;
    if (spec_k > 3) spec_k = 3;
    try {
        if (concurrency > 0) {
            run_concurrency_bench(model, device, prompt, decode_steps, concurrency, spec_k, slots);
            return 0;
        }
        auto t0 = std::chrono::steady_clock::now();
        models::Qwen4Weights w;
        w.load(model);
        auto t1 = std::chrono::steady_clock::now();
        runtime::BpeTokenizer tok;
        tok.load_from_gguf(w.file());
        auto ids = tok.encode(prompt, true);

        // Phase 2 pure-device engine (--device ascend, PROTO_ENGINE != legacy).
        if (device == "ascend" && engine_mode_from_env() != "legacy") {
            models::DeviceQwen4Options dopts = models::DeviceQwen4Options::from_env();
            auto tp0 = std::chrono::steady_clock::now();
            models::DeviceQwen4Executor ex(w, dopts);
            auto tp1 = std::chrono::steady_clock::now();
            const int spec = (spec_k > 0 && ex.mtp_available()) ? spec_k : 0;
            std::printf("model=%s\n", model.c_str());
            std::printf("device=%s  prompt_tokens=%zu  decode_tokens=%d  runs=%d  warmup=%d  spec_k=%d\n",
                        "ascend", ids.size(), decode_steps, runs, warmup, spec);
            std::printf("engine=device-executor  tp=%d  pack=%.2f s\n", ex.world_size(),
                        std::chrono::duration<double>(tp1 - tp0).count());
            std::printf("load=%.2f s\n", std::chrono::duration<double>(t1 - t0).count());
            if (spec > 0) {
                run_spec_bench(ex, ids, decode_steps, runs, warmup, spec);
            } else {
                if (spec_k > 0) {
                    std::printf("spec skipped: device executor has no MTP draft block\n");
                }
                run_plain_bench(ex, ids, decode_steps, runs, warmup);
            }
            return 0;
        }

        std::unique_ptr<device::Backend> dev;
        device::Backend* devp = nullptr;
        if (device != "cpu" && !device.empty()) {
            dev = device::Backend::create(device);
            if (!dev || !dev->init(0)) {
                std::fprintf(stderr, "bench: device %s init failed\n", device.c_str());
                return 2;
            }
            devp = dev.get();
        }
        models::Qwen4Forward fw(w, devp);
        const int spec = (spec_k > 0 && fw.mtp_available()) ? spec_k : 0;

        std::printf("model=%s\n", model.c_str());
        std::printf("device=%s  prompt_tokens=%zu  decode_tokens=%d  runs=%d  warmup=%d  spec_k=%d\n",
                    devp ? dev->name().c_str() : "cpu", ids.size(), decode_steps, runs, warmup, spec);
        std::printf("load=%.2f s\n", std::chrono::duration<double>(t1 - t0).count());

        if (spec > 0) {
            run_spec_bench(fw, ids, decode_steps, runs, warmup, spec);
            if (dev) dev->shutdown();
            return 0;
        }

        run_plain_bench(fw, ids, decode_steps, runs, warmup);
        if (dev) dev->shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench error: %s\n", e.what());
        return 2;
    }
}
