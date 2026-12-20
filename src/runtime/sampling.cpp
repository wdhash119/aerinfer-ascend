// proto/runtime/sampling.cpp
#include "proto/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace proto::runtime {

size_t find_stop_string(const std::string& text,
                        const std::vector<std::string>& stop_strings,
                        std::string* matched) {
    size_t best_pos = std::string::npos;
    std::string best_s;
    for (const auto& s : stop_strings) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && pos < best_pos) {
            best_pos = pos;
            best_s = s;
        }
    }
    if (best_pos != std::string::npos && matched) {
        *matched = std::move(best_s);
    }
    return best_pos;
}

size_t stop_string_holdback(const std::string& text,
                            const std::vector<std::string>& stop_strings) {
    size_t hold = 0;
    for (const auto& s : stop_strings) {
        if (s.size() <= 1) continue;
        size_t max_k = std::min(text.size(), s.size() - 1);
        for (size_t k = max_k; k > hold; --k) {
            if (text.compare(text.size() - k, k, s, 0, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

int Sampler::sample(std::vector<float>& logits, const std::vector<int>& generated,
                    const SamplingParams& params) const {
    int n = static_cast<int>(logits.size());
    if (n == 0) return 0;

    // Penalties (repeat / presence / frequency)
    const bool has_repeat = (params.repeat_penalty != 1.0f);
    const bool has_pres = (params.presence_penalty != 0.0f);
    const bool has_freq = (params.frequency_penalty != 0.0f);
    if ((has_repeat || has_pres || has_freq) && !generated.empty()) {
        int window = params.repeat_window > 0
                         ? std::min(params.repeat_window, static_cast<int>(generated.size()))
                         : static_cast<int>(generated.size());
        size_t start = generated.size() - static_cast<size_t>(window);
        if (has_pres || has_freq) {
            std::unordered_map<int, int> counts;
            counts.reserve(static_cast<size_t>(window));
            for (size_t i = start; i < generated.size(); ++i) {
                int id = generated[i];
                if (id >= 0 && id < n) counts[id] += 1;
            }
            for (const auto& kv : counts) {
                int id = kv.first;
                int c = kv.second;
                if (has_repeat) {
                    if (logits[id] > 0) logits[id] /= params.repeat_penalty;
                    else logits[id] *= params.repeat_penalty;
                }
                if (has_pres) logits[id] -= params.presence_penalty;
                if (has_freq) logits[id] -= params.frequency_penalty * static_cast<float>(c);
            }
        } else {
            // Classic repeat-penalty only
            for (size_t i = start; i < generated.size(); ++i) {
                int id = generated[i];
                if (id >= 0 && id < n) {
                    if (logits[id] > 0) logits[id] /= params.repeat_penalty;
                    else logits[id] *= params.repeat_penalty;
                }
            }
        }
    }

    // Temperature <= 0 -> greedy
    if (params.temperature <= 0.0f) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (params.temperature != 1.0f) {
        for (auto& l : logits) l /= params.temperature;
    }

    // Top-k
    if (params.top_k > 0 && params.top_k < n) {
        std::vector<float> tmp = logits;
        std::nth_element(tmp.begin(), tmp.begin() + (n - params.top_k), tmp.end());
        float threshold = tmp[n - params.top_k];
        for (auto& l : logits) {
            if (l < threshold) l = -INFINITY;
        }
    }

    // Softmax
    float maxv = *std::max_element(logits.begin(), logits.end());
    float sum = 0.0f;
    for (auto& l : logits) {
        l = std::exp(l - maxv);
        sum += l;
    }
    if (sum > 0.0f) {
        for (auto& l : logits) l /= sum;
    }

    // Min-p filtering (relative to peak probability)
    if (params.min_p > 0.0f && params.min_p < 1.0f) {
        float peak = *std::max_element(logits.begin(), logits.end());
        float threshold = peak * params.min_p;
        float new_sum = 0.0f;
        for (auto& l : logits) {
            if (l < threshold) l = 0.0f;
            else new_sum += l;
        }
        if (new_sum > 0.0f) {
            for (auto& l : logits) l /= new_sum;
        }
    }

    // Top-p (nucleus)
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return logits[a] > logits[b]; });
        float cum = 0.0f;
        int keep = 0;
        for (int idx : order) {
            cum += logits[idx];
            ++keep;
            if (cum >= params.top_p) break;
        }
        if (keep < n) {
            std::vector<bool> allowed(n, false);
            for (int i = 0; i < keep; ++i) allowed[order[i]] = true;
            for (int i = 0; i < n; ++i) {
                if (!allowed[i]) logits[i] = 0.0f;
            }
            sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
            if (sum > 0.0f) {
                for (auto& l : logits) l /= sum;
            }
        }
    }

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cum = 0.0f;
    for (int i = 0; i < n; ++i) {
        cum += logits[i];
        if (r <= cum) return i;
    }
    return n - 1;
}

}  // namespace proto::runtime
