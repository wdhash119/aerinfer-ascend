// proto/runtime/sampling.h — sampling strategies.
#pragma once

#include "proto/common.h"
#include <vector>
#include <random>

namespace proto::runtime {

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float repeat_penalty = 1.0f;
    int repeat_window = 64;
    int seed = -1;  // -1 = random
    int max_tokens = 512;
    std::vector<int> stop_tokens;
    std::vector<std::string> stop_strings;
};

class Sampler {
public:
    explicit Sampler(std::mt19937& rng) : rng_(rng) {}

    // Sample one token id from logits (in-place modifies a copy).
    int sample(std::vector<float>& logits, const std::vector<int>& generated,
               const SamplingParams& params) const;

private:
    std::mt19937& rng_;
};

}  // namespace proto::runtime
