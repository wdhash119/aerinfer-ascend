// proto/runtime/chat_template.h — Qwen4 chat template rendering.
#pragma once

#include "proto/common.h"
#include <string>
#include <vector>

namespace proto::runtime {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // JSON object string, e.g. {"city":"Singapore"}
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;  // JSON schema string
};

struct ChatMessage {
    std::string role;     // "system" | "developer" | "user" | "assistant" | "tool"
    std::string content;  // text content (multimodal parts flattened)
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string name;
    std::string tool_call_id;
    std::vector<std::string> images;  // data:image/...;base64,... or local file paths
};

struct ChatOptions {
    bool enable_thinking = true;
    std::string reasoning_effort = "high";  // "off" | "low" | "high" | "xhigh"
    bool preserve_thinking = true;
    std::vector<ToolDef> tools;
    std::string tool_choice;  // "" | "auto" | "none" | "required" | tool name
};

// Render messages into the official Qwen4 chat prompt matching the GGUF template:
//   <|im_start|>system\nReasoning effort is set to {effort}.\n\n# Tools\n...<|im_end|>\n
//   <|im_start|>user\n{content}<|im_end|>\n
//   <|im_start|>assistant\n<think>{reasoning}</think>{content}<tool_call>...</tool_call><|im_end|>\n
//   <|im_start|>tool\n{content}\n<|im_end|>\n
//   <|im_start|>assistant\n<think>  (or <think></think> when effort == "off")
std::string render_qwen4_chat_ex(const std::vector<ChatMessage>& messages,
                                 const ChatOptions& opts,
                                 bool add_generation_prompt = true,
                                 const std::string& system_prompt = "");

// Backward-compatible wrapper.
std::string render_qwen4_chat(const std::vector<ChatMessage>& messages,
                              bool add_generation_prompt = true,
                              const std::string& system_prompt = "");

// Resolve effective reasoning effort string ("off" | "low" | "high" | "xhigh").
std::string resolve_reasoning_effort(bool enable_thinking,
                                     const std::string& requested_effort);

}  // namespace proto::runtime
