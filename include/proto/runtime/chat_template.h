// proto/runtime/chat_template.h — Qwen4 chat template rendering.
#pragma once

#include "proto/common.h"
#include <string>
#include <vector>

namespace proto::runtime {

struct ChatMessage {
    std::string role;     // "system" | "user" | "assistant" | "tool"
    std::string content;  // text content (multimodal parts flattened for now)
    std::string name;
    std::string tool_call_id;
};

// Render messages into the Qwen4 chat prompt.
// Uses the official template structure (Qwen3/Qwen4 style):
//   <|im_start|>system\n{content}<|im_end|>\n
//   <|im_start|>user\n{content}<|im_end|>\n
//   <|im_start|>assistant\n
// Returns the full prompt string. `add_generation_prompt` appends the
// assistant header so the model continues from there.
std::string render_qwen4_chat(const std::vector<ChatMessage>& messages,
                              bool add_generation_prompt = true,
                              const std::string& system_prompt = "");

}  // namespace proto::runtime
