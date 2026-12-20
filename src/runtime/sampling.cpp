// proto/runtime/sampling.cpp
#include "proto/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace proto::runtime {

int Sampler::sample(std::vector<float>& logits, const std::vector<int>& generated,
                    const SamplingParams& params) const {
    int n = static_cast<int>(logits.size());
    if (n == 0) return 0;

    // Repeat penalty
    if (params.repeat_penalty != 1.0f && !generated.empty()) {
        int window = std::min(params.repeat_window, static_cast<int>(generated.size()));
        for (size_t i = generated.size() - window; i < generated.size(); ++i) {
            int id = generated[i];
            if (id >= 0 && id < n) {
                if (logits[id] > 0) logits[id] /= params.repeat_penalty;
                else logits[id] *= params.repeat_penalty;
            }
        }
    }

    // Temperature
    if (params.temperature <= 0.0f) {
        // Greedy
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (params.temperature != 1.0f) {
        for (auto& l : logits) l /= params.temperature;
    }

    // Top-k
    if (params.top_k > 0 && params.top_k < n) {
        // Find the threshold on a copy: nth_element permutes its range, and the
        // logits array index IS the token id, so reordering would corrupt the
        // id <-> logit mapping (sampled ids would land in the tail of the vocab).
        std::vector<float> tmp = logits;
        std::nth_element(tmp.begin(), tmp.begin() + (n - params.top_k), tmp.end());
        float threshold = tmp[n - params.top_k];
        for (auto& l : logits) {
            if (l < threshold) l = -INFINITY;
        }
    }

    // Softmax
    float maxv = *std::max_element(logits.begin(), logits.end());
    float sum = 0;
    for (auto& l : logits) {
        l = std::exp(l - maxv);
        sum += l;
    }
    for (auto& l : logits) l /= sum;

    // Top-p (nucleus)
    if (params.top_p < 1.0f) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return logits[a] > logits[b]; });
        float cum = 0;
        int keep = 0;
        for (int idx : order) {
            cum += logits[idx];
            ++keep;
            if (cum >= params.top_p) break;
        }
        // Zero out beyond keep
        if (keep < n) {
            std::vector<bool> allowed(n, false);
            for (int i = 0; i < keep; ++i) allowed[order[i]] = true;
            for (int i = 0; i < n; ++i) {
                if (!allowed[i]) logits[i] = 0;
            }
            sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
            if (sum > 0) {
                for (auto& l : logits) l /= sum;
            }
        }
    }

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cum = 0;
    for (int i = 0; i < n; ++i) {
        cum += logits[i];
        if (r <= cum) return i;
    }
    return n - 1;
}

}  // namespace proto::runtime
