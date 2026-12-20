// tools/fwd_test.cpp — standalone forward smoke test: encode a prompt, run one
// forward, print timing + top-k logits/tokens.
//
// Engine selection: PROTO_DEVICE=ascend and PROTO_ENGINE != legacy (default
// device) run the Phase 2 DeviceQwen4Executor (pure-device text layers + CPU
// MoE fallback); PROTO_DEVICE unset/cpu or PROTO_ENGINE=legacy keep the
// original Qwen4Forward path unchanged.
#include "proto/device.h"
#include "proto/models/qwen4.h"
#include "proto/models/qwen4_forward.h"
#include "proto/models/qwen4_device.h"
#include "proto/runtime/engine.h"
#include "proto/runtime/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace proto;

namespace {

int argmax_row(const float* p, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (p[i] > p[best]) best = i;
    }
    return best;
}

// PROTO_ENGINE=device|legacy (default device).
std::string engine_mode_from_env() {
    const char* e = std::getenv("PROTO_ENGINE");
    if (e && std::string(e) == "legacy") return "legacy";
    return "device";
}

void print_top8(const std::vector<float>& logits, const runtime::BpeTokenizer& tok) {
    std::vector<int> idx(logits.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::printf("top-8:");
    for (int i = 0; i < 8; ++i) {
        std::printf(" [%d]=%.3f", idx[i], logits[idx[i]]);
    }
    std::printf("\n");
    std::printf("top-1 text: '%s'\n", tok.decode_token(idx[0]).c_str());
}

// Plain greedy decode of `n` tokens (no speculation).
template <typename ForwardT>
std::vector<int> greedy_plain(ForwardT& f, const std::vector<int>& prompt, int n,
                              int vocab) {
    f.reset();
    std::vector<float> logits = f.forward(prompt, 0);
    std::vector<int> seq;
    for (int s = 0; s < n; ++s) {
        const int tok = argmax_row(logits.data(), vocab);
        seq.push_back(tok);
        if (s + 1 < n) logits = f.forward({tok}, static_cast<int>(prompt.size()) + s);
    }
    return seq;
}

struct SpecStats {
    std::vector<int> seq;
    int rounds = 0;
    int accepted = 0;
    int k = 0;
    float row0_maxdiff = 0.0f;  // verify row0 logits vs plain decode logits for [u]
};

// Greedy speculative decode of `n` tokens with MTP draft length K.
template <typename ForwardT>
SpecStats greedy_spec(ForwardT& f, const std::vector<int>& prompt, int n, int K,
                      int vocab, const std::vector<int>& plain, const std::vector<int>& prompt_ids) {
    (void)prompt_ids;
    SpecStats st;
    st.k = K;
    f.reset();
    f.mtp_reset();
    std::vector<float> multi;
    std::vector<float> logits = f.forward_ex(prompt, 0, false, &multi, false);
    const int u = argmax_row(logits.data(), vocab);
    st.seq.push_back(u);
    runtime::SpecRunnerT<ForwardT> runner(f, K);
    runner.begin(prompt, multi, u);
    std::vector<int> drafts;
    while (static_cast<int>(st.seq.size()) < n) {
        runner.draft([&](const float* row) { return argmax_row(row, vocab); }, drafts);
        runner.verify(drafts);
        int acc = 0;
        int corr = -1;
        for (int j = 0; j < K; ++j) {
            const int target = argmax_row(runner.verify_logits_row(j), vocab);
            if (target == drafts[static_cast<size_t>(j)]) acc++;
            else { corr = target; break; }
        }
        if (corr < 0) corr = argmax_row(runner.verify_logits_row(K), vocab);
        runner.commit(acc, corr);
        for (int j = 0; j < acc; ++j) st.seq.push_back(drafts[static_cast<size_t>(j)]);
        st.seq.push_back(corr);
        st.accepted += acc;
        st.rounds++;
    }
    st.seq.resize(static_cast<size_t>(n));
    (void)plain;
    return st;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: aerinfer-fwd-test <model.gguf> [prompt] [decode_steps]\n");
        return 1;
    }
    try {
        std::string path = argv[1];
        auto t0 = std::chrono::steady_clock::now();
        models::Qwen4Weights w;
        w.load(path);
        auto t1 = std::chrono::steady_clock::now();
        std::printf("load: %.2f s (%d tensors)\n",
                    std::chrono::duration<double>(t1 - t0).count(), w.file().tensor_count());

        runtime::BpeTokenizer tok;
        tok.load_from_gguf(w.file());
        std::string prompt = argc > 2 ? argv[2] : "The capital of France is";
        auto ids = tok.encode(prompt, true);
        std::printf("prompt: %s  (%zu tokens:", prompt.c_str(), ids.size());
        for (int id : ids) std::printf(" %d", id);
        std::printf(")\n");

        // PROTO_DEVICE=ascend routes the forward through the device backend.
        // Default engine: Phase 2 pure-device executor. PROTO_ENGINE=legacy:
        // original Qwen4Forward + Backend path.
        const char* dn = std::getenv("PROTO_DEVICE");
        const bool want_dev = (dn != nullptr && *dn != 0 && std::string(dn) != "cpu");
        const bool use_device_engine =
            want_dev && std::string(dn) == "ascend" && engine_mode_from_env() != "legacy";

        const int n_steps = argc > 3 ? std::atoi(argv[3]) : 4;

        if (use_device_engine) {
            models::DeviceQwen4Options dopts = models::DeviceQwen4Options::from_env();
            models::DeviceQwen4Executor ex(w, dopts);
            std::printf("device: ascend (device-executor, tp=%d)\n", ex.world_size());

            auto t2 = std::chrono::steady_clock::now();
            auto prompt_logits = ex.forward(ids, 0);
            auto t3 = std::chrono::steady_clock::now();
            std::printf("forward: %.2f s (T=%zu, vocab=%zu)\n",
                        std::chrono::duration<double>(t3 - t2).count(), ids.size(),
                        prompt_logits.size());

            std::vector<float> logits = prompt_logits;
            if (n_steps > 0) {
                std::vector<int> gen = ids;
                for (int step = 0; step < n_steps; ++step) {
                    const int best = argmax_row(logits.data(), static_cast<int>(logits.size()));
                    gen.push_back(best);
                    auto td0 = std::chrono::steady_clock::now();
                    auto inc = ex.forward({best}, static_cast<int>(gen.size()) - 1);
                    auto td1 = std::chrono::steady_clock::now();
                    // Reference: full recompute of the extended sequence on the
                    // same executor (pos_offset 0 != seq_len() resets state).
                    auto ref = ex.forward(gen, 0);
                    float maxdiff = 0.0f;
                    for (size_t i = 0; i < inc.size(); ++i) {
                        maxdiff = std::max(maxdiff, std::fabs(inc[i] - ref[i]));
                    }
                    std::printf("step %d: token=%d inc=%.0f ms  inc-vs-freshfull=%.3g %s\n",
                                step, best,
                                std::chrono::duration<double, std::milli>(td1 - td0).count(),
                                maxdiff, maxdiff < 1e-2f ? "OK" : "MISMATCH");
                    logits = inc;
                }
                std::string out;
                for (size_t i = ids.size(); i < gen.size(); ++i) out += tok.decode_token(gen[i]);
                std::printf("generated: '%s'\n", out.c_str());
            }

            // Multi-token incremental check (T=2), same contract as legacy.
            {
                const int t0_tok = 11751;
                std::vector<int> gen2 = ids;
                gen2.push_back(t0_tok);
                ex.reset();
                auto l1 = ex.forward(ids, 0);
                const int t1_tok = argmax_row(l1.data(), static_cast<int>(l1.size()));
                gen2.push_back(t1_tok);
                auto inc2 = ex.forward({t0_tok, t1_tok}, static_cast<int>(ids.size()));
                ex.reset();
                auto ref2 = ex.forward(gen2, 0);
                float md2 = 0.0f;
                for (size_t i = 0; i < inc2.size(); ++i) {
                    md2 = std::max(md2, std::fabs(inc2[i] - ref2[i]));
                }
                std::printf("multi-token incremental (T=2): inc-vs-freshfull=%.3g %s\n", md2,
                            md2 < 1e-2f ? "OK" : "MISMATCH");
            }

            // MTP speculative-decoding self-test: greedy output with K=1/2/3
            // drafts must equal the plain greedy decode token for token.
            if (!ex.mtp_available()) {
                std::printf("mtp: skipped (device executor has no MTP draft block)\n");
            } else {
                const int n_tok = argc > 4 ? std::atoi(argv[4]) : 12;
                const int vocab = static_cast<int>(prompt_logits.size());
                ex.reset();
                ex.mtp_reset();
                auto plain = greedy_plain(ex, ids, n_tok, vocab);
                std::string plain_txt;
                for (int t : plain) plain_txt += tok.decode_token(t);
                std::printf("mtp plain greedy: [");
                for (int t : plain) std::printf(" %d", t);
                std::printf(" ] '%s'\n", plain_txt.c_str());
                for (int K = 1; K <= 3; ++K) {
                    ex.reset();
                    ex.mtp_reset();
                    SpecStats st = greedy_spec(ex, ids, n_tok, K, vocab, plain, ids);
                    bool match = (st.seq == plain);
                    std::printf("mtp K=%d: match=%s acc=%.1f%% avg_accept=%.2f rounds=%d [", K,
                                match ? "OK" : "MISMATCH",
                                st.rounds > 0 ? 100.0 * st.accepted / (st.rounds * K) : 0.0,
                                st.rounds > 0 ? static_cast<double>(st.accepted) / st.rounds : 0.0,
                                st.rounds);
                    for (int t : st.seq) std::printf(" %d", t);
                    std::printf(" ]\n");
                }
            }

            print_top8(prompt_logits, tok);
            return 0;
        }

        std::unique_ptr<device::Backend> dev;
        device::Backend* devp = nullptr;
        if (want_dev) {
            dev = device::Backend::create(dn);
            if (!dev || !dev->init(0)) {
                std::fprintf(stderr, "fwd-test: device %s init failed\n", dn);
                return 2;
            }
            devp = dev.get();
            std::printf("device: %s\n", dev->name().c_str());
        }

        models::Qwen4Forward fw(w, devp);
        auto t2 = std::chrono::steady_clock::now();
        auto logits = fw.forward(ids, 0);
        auto t3 = std::chrono::steady_clock::now();
        std::printf("forward: %.2f s (T=%zu, vocab=%zu)\n",
                    std::chrono::duration<double>(t3 - t2).count(), ids.size(), logits.size());

        // Incremental decode check: feed the prompt, then greedily decode N
        // steps; each incremental step must match a full recompute of the
        // extended sequence within tolerance.
        if (n_steps > 0) {
            std::vector<int> gen = ids;
            for (int step = 0; step < n_steps; ++step) {
                int best = 0;
                for (size_t i = 1; i < logits.size(); ++i) {
                    if (logits[i] > logits[best]) best = static_cast<int>(i);
                }
                gen.push_back(best);
                auto td0 = std::chrono::steady_clock::now();
                auto inc = fw.forward({best}, static_cast<int>(gen.size()) - 1);
                auto td1 = std::chrono::steady_clock::now();
                // Reference: fresh instance, full recompute of the extended sequence.
                models::Qwen4Forward fw2(w, devp);
                auto ref = fw2.forward(gen, 0);
                float maxdiff = 0.0f;
                for (size_t i = 0; i < inc.size(); ++i) {
                    maxdiff = std::max(maxdiff, std::fabs(inc[i] - ref[i]));
                }
                std::printf("step %d: token=%d inc=%.0f ms  inc-vs-freshfull=%.3g %s\n",
                            step, best, std::chrono::duration<double, std::milli>(td1 - td0).count(),
                            maxdiff, maxdiff < 1e-2f ? "OK" : "MISMATCH");
            }
            std::string out;
            for (size_t i = ids.size(); i < gen.size(); ++i) out += tok.decode_token(gen[i]);
            std::printf("generated: '%s'\n", out.c_str());
        }

        // Multi-token incremental check (needed by MTP verification): prefill
        // the prompt, then extend by T=2 tokens in one incremental forward and
        // compare with a fresh full recompute of the extended sequence.
        {
            const int t0 = 11751;
            std::vector<int> gen2 = ids;
            gen2.push_back(t0);
            models::Qwen4Forward fwa(w, devp);
            (void)fwa.forward(ids, 0);
            models::Qwen4Forward fwb(w, devp);
            auto l1 = fwb.forward(ids, 0);
            const int t1 = argmax_row(l1.data(), static_cast<int>(l1.size()));
            gen2.push_back(t1);
            auto inc2 = fwa.forward({t0, t1}, static_cast<int>(ids.size()));
            models::Qwen4Forward fwc(w, devp);
            auto ref2 = fwc.forward(gen2, 0);
            float md2 = 0.0f;
            for (size_t i = 0; i < inc2.size(); ++i) md2 = std::max(md2, std::fabs(inc2[i] - ref2[i]));
            std::printf("multi-token incremental (T=2): inc-vs-freshfull=%.3g %s\n", md2,
                        md2 < 1e-2f ? "OK" : "MISMATCH");
        }

        // MTP speculative-decoding self-test: greedy output with K=1/2/3 drafts
        // must equal the plain greedy decode token for token.
        if (fw.mtp_available()) {
            const int n_tok = argc > 4 ? std::atoi(argv[4]) : 12;
            const int vocab = static_cast<int>(logits.size());
            models::Qwen4Forward fwp(w, devp);
            auto plain = greedy_plain(fwp, ids, n_tok, vocab);
            std::string plain_txt;
            for (int t : plain) plain_txt += tok.decode_token(t);
            std::printf("mtp plain greedy: [");
            for (int t : plain) std::printf(" %d", t);
            std::printf(" ] '%s'\n", plain_txt.c_str());
            for (int K = 1; K <= 3; ++K) {
                models::Qwen4Forward fws(w, devp);
                SpecStats st = greedy_spec(fws, ids, n_tok, K, vocab, plain, ids);
                bool match = (st.seq == plain);
                std::printf("mtp K=%d: match=%s acc=%.1f%% avg_accept=%.2f rounds=%d [", K,
                            match ? "OK" : "MISMATCH",
                            st.rounds > 0 ? 100.0 * st.accepted / (st.rounds * K) : 0.0,
                            st.rounds > 0 ? static_cast<double>(st.accepted) / st.rounds : 0.0,
                            st.rounds);
                for (int t : st.seq) std::printf(" %d", t);
                std::printf(" ]\n");
            }
        }

        // top-8
        print_top8(logits, tok);
        if (dev) dev->shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fwd-test error: %s\n", e.what());
        return 2;
    }
}
