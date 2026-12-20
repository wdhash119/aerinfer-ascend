// proto/runtime/chat_template.cpp — Qwen4 chat template rendering.
#include "proto/runtime/chat_template.h"

namespace proto::runtime {

// Mirrors the release's jinja template for text-only conversations:
//   <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n
//   <|im_start|>user\n...<|im_end|>\n
//   <|im_start|>assistant\n<think>
// Assistant turns keep their last content after a <think> block.
std::string render_qwen4_chat(const std::vector<ChatMessage>& messages,
                              bool add_generation_prompt,
                              const std::string& system_prompt) {
    std::string out;
    out += "<|im_start|>system\n";
    if (!system_prompt.empty()) {
        out += system_prompt;
    } else {
        out += "Reasoning effort is set to high.";
    }
    out += "<|im_end|>\n";

    for (const auto& msg : messages) {
        if (msg.role == "assistant") {
            out += "<|im_start|>assistant\n<think>" + msg.content + "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + msg.role + "\n" + msg.content + "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
    }
    return out;
}

}  // namespace proto::runtime
