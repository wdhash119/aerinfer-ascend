// proto/runtime/sampling.h — sampling strategies.
#pragma once

#include "proto/common.h"
#include <random>
#include <string>
#include <vector>

namespace proto::runtime {

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int repeat_window = 64;
    int seed = -1;  // -1 = random
    int max_tokens = 512;
    bool ignore_eos = false;
    std::vector<int> stop_tokens;
    std::vector<std::string> stop_strings;

    // True when Sampler::sample is strictly equivalent to argmax(logits).
    bool is_pure_greedy() const {
        return temperature <= 0.0f &&
               repeat_penalty == 1.0f &&
               presence_penalty == 0.0f &&
               frequency_penalty == 0.0f;
    }
};

// Returns the length of the prefix before the earliest matching stop string,
// or std::string::npos if no stop string is found. Sets `matched` to the stop
// string that matched.
size_t find_stop_string(const std::string& text,
                        const std::vector<std::string>& stop_strings,
                        std::string* matched = nullptr);

// Returns the length of the longest suffix of `text` that is a proper prefix
// of any stop string (used to avoid leaking partial stop strings in streaming).
size_t stop_string_holdback(const std::string& text,
                            const std::vector<std::string>& stop_strings);

class Sampler {
public:
    explicit Sampler(std::mt19937& rng) : rng_(rng) {}

    // Sample one token id from logits (in-place modifies logits).
    int sample(std::vector<float>& logits, const std::vector<int>& generated,
               const SamplingParams& params) const;

private:
    std::mt19937& rng_;
};

}  // namespace proto::runtime
