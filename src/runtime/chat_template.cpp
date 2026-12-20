// proto/runtime/chat_template.cpp — Qwen4 chat template rendering.
#include "proto/runtime/chat_template.h"

#include <algorithm>

namespace proto::runtime {

namespace {

std::string render_tools_block(const std::vector<ToolDef>& tools) {
    if (tools.empty()) return "";
    std::string out;
    out += "# Tools\n\n";
    out += "You may call one or more functions to assist with the user query.\n\n";
    out += "You are provided with function signatures within <tools></tools> XML tags:\n";
    out += "<tools>\n";
    for (const auto& t : tools) {
        Json fn = Json::object();
        fn["name"] = t.name;
        if (!t.description.empty()) fn["description"] = t.description;
        if (!t.parameters_json.empty()) {
            try {
                fn["parameters"] = Json::parse(t.parameters_json);
            } catch (...) {
                fn["parameters"] = Json::object();
            }
        } else {
            fn["parameters"] = Json::object();
        }
        Json wrapper = Json::object();
        wrapper["type"] = "function";
        wrapper["function"] = fn;
        out += wrapper.dump();
        out += "\n";
    }
    out += "</tools>\n\n";
    out += "If you choose to call a function, use exactly this format:\n";
    out += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n";
    out += "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    return out;
}

std::string render_tool_calls_xml(const std::vector<ToolCall>& calls) {
    std::string out;
    for (const auto& call : calls) {
        out += "<tool_call>\n<function=" + call.name + ">\n";
        if (!call.arguments_json.empty()) {
            try {
                Json args = Json::parse(call.arguments_json);
                if (args.is_object()) {
                    // Use Json::dump on parsed fields via raw text scan?
                    // Note: proto::Json keeps insertion order internally; add a
                    // minimal object serializer using dump/parse or iterate.
                    // Since proto::Json has no public object iterator, emit
                    // a compact fallback if we can't iterate keys.
                    std::string dumped = args.dump();
                    // Simple key-value extraction for top-level JSON object:
                    size_t i = 0;
                    while (i < dumped.size() && dumped[i] != '{') ++i;
                    if (i < dumped.size()) ++i;
                    auto skip_ws = [&]() {
                        while (i < dumped.size() &&
                               (dumped[i] == ' ' || dumped[i] == '\t' ||
                                dumped[i] == '\r' || dumped[i] == '\n'))
                            ++i;
                    };
                    while (i < dumped.size()) {
                        skip_ws();
                        if (i >= dumped.size() || dumped[i] == '}') break;
                        if (dumped[i] == ',') { ++i; continue; }
                        if (dumped[i] != '"') break;
                        // parse key string
                        size_t kstart = i;
                        ++i;
                        while (i < dumped.size()) {
                            if (dumped[i] == '\\') { i += 2; continue; }
                            if (dumped[i] == '"') { ++i; break; }
                            ++i;
                        }
                        std::string key_json = dumped.substr(kstart, i - kstart);
                        std::string key;
                        try { key = Json::parse(key_json).as_string(); } catch (...) { key = key_json; }
                        skip_ws();
                        if (i >= dumped.size() || dumped[i] != ':') break;
                        ++i;
                        skip_ws();
                        size_t vstart = i;
                        if (dumped[i] == '"') {
                            ++i;
                            while (i < dumped.size()) {
                                if (dumped[i] == '\\') { i += 2; continue; }
                                if (dumped[i] == '"') { ++i; break; }
                                ++i;
                            }
                        } else if (dumped[i] == '{' || dumped[i] == '[') {
                            char open_c = dumped[i];
                            char close_c = (open_c == '{') ? '}' : ']';
                            int depth = 1;
                            ++i;
                            while (i < dumped.size() && depth > 0) {
                                if (dumped[i] == '"') {
                                    ++i;
                                    while (i < dumped.size()) {
                                        if (dumped[i] == '\\') { i += 2; continue; }
                                        if (dumped[i] == '"') { ++i; break; }
                                        ++i;
                                    }
                                    continue;
                                }
                                if (dumped[i] == open_c) ++depth;
                                else if (dumped[i] == close_c) --depth;
                                ++i;
                            }
                        } else {
                            while (i < dumped.size() && dumped[i] != ',' && dumped[i] != '}') ++i;
                        }
                        std::string val_raw = trim(dumped.substr(vstart, i - vstart));
                        std::string val_str = val_raw;
                        if (!val_raw.empty() && val_raw[0] == '"') {
                            try { val_str = Json::parse(val_raw).as_string(); } catch (...) {}
                        }
                        out += "<parameter=" + key + ">\n" + val_str + "\n</parameter>\n";
                    }
                }
            } catch (...) {
                // ignore malformed arguments_json
            }
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

}  // namespace

std::string resolve_reasoning_effort(bool enable_thinking,
                                     const std::string& requested_effort) {
    std::string req = to_lower(trim(requested_effort));
    if (!enable_thinking) return "off";
    if (req == "off" || req == "none") return "off";
    if (req == "low" || req == "minimal") return "low";
    if (req == "xhigh") return "xhigh";
    if (req == "medium" || req == "high" || req.empty()) return "high";
    return "high";
}

std::string render_qwen4_chat_ex(const std::vector<ChatMessage>& messages,
                                 const ChatOptions& opts,
                                 bool add_generation_prompt,
                                 const std::string& system_prompt) {
    const std::string effort =
        resolve_reasoning_effort(opts.enable_thinking, opts.reasoning_effort);

    std::string out;
    out += "<|im_start|>system\n";
    out += "Reasoning effort is set to " + effort + ".";
    if (!system_prompt.empty()) {
        out += "\n\n" + system_prompt;
    }
    if (!opts.tools.empty() && opts.tool_choice != "none") {
        out += "\n\n" + render_tools_block(opts.tools);
        if (opts.tool_choice == "required") {
            out += "\n\nYou must call at least one tool in your response.";
        } else if (!opts.tool_choice.empty() && opts.tool_choice != "auto") {
            out += "\n\nYou must call the tool `" + opts.tool_choice + "` in your response.";
        }
    }
    out += "<|im_end|>\n";

    // When preserve_thinking is false, keep reasoning only after the last user turn.
    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (int i = 0; i < static_cast<int>(messages.size()); ++i) {
            if (messages[static_cast<size_t>(i)].role == "user") last_user = i;
        }
    }

    for (int i = 0; i < static_cast<int>(messages.size()); ++i) {
        const auto& msg = messages[static_cast<size_t>(i)];
        std::string role = (msg.role == "developer") ? "system" : msg.role;
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n" + msg.content + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning =
                (!opts.preserve_thinking && i < last_user) ? "" : trim(msg.reasoning_content);
            std::string content = trim(msg.content);
            out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content;
            if (!msg.tool_calls.empty()) {
                out += render_tool_calls_xml(msg.tool_calls);
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n" + msg.content + "\n<|im_end|>\n";
        } else {
            out += "<|im_start|>" + role + "\n" + msg.content + "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (effort == "off") {
            out += "</think>";
        }
    }
    return out;
}

std::string render_qwen4_chat(const std::vector<ChatMessage>& messages,
                              bool add_generation_prompt,
                              const std::string& system_prompt) {
    ChatOptions opts;
    opts.enable_thinking = true;
    opts.reasoning_effort = "high";
    opts.preserve_thinking = true;
    return render_qwen4_chat_ex(messages, opts, add_generation_prompt, system_prompt);
}

}  // namespace proto::runtime
