// proto/runtime/output_parser.h — Qwen4 <think> and <tool_call> parser (batch + streaming).
#pragma once

#include "proto/runtime/chat_template.h"

#include <functional>
#include <string>
#include <vector>

namespace proto::runtime {

struct ParsedOutput {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// Parse complete Qwen4 assistant output.
//   started_in_thinking: true when the prompt ended with "<think>" (effort != "off").
//   parse_tools:         true to extract <tool_call>...</tool_call> blocks.
ParsedOutput parse_qwen4_output(const std::string& raw_text,
                                bool started_in_thinking = true,
                                bool parse_tools = true);

// Parse a single <tool_call> inner body (supports both Qwen4 XML
// <function=NAME><parameter=K>V</parameter></function> and JSON
// {"name":..., "arguments":...}). Returns true on success.
bool parse_single_tool_call(const std::string& body, ToolCall& out);

// Stateful streaming parser that separates thinking, text content, and tool
// calls without leaking partial XML tags across token boundaries.
class StreamingOutputParser {
public:
    enum class EventKind {
        ThinkingDelta,
        ContentDelta,
        ToolCall,
    };

    struct Event {
        EventKind kind;
        std::string text;      // for ThinkingDelta / ContentDelta
        ToolCall tool_call;    // for ToolCall
    };

    using EmitFn = std::function<void(const Event&)>;

    explicit StreamingOutputParser(bool started_in_thinking = true,
                                   bool parse_tools = true,
                                   EmitFn emit = nullptr);

    void feed(const std::string& chunk);
    void flush();

    bool in_thinking() const { return state_ == State::Thinking; }
    bool saw_tool_call() const { return saw_tool_call_; }

private:
    enum class State {
        Thinking,
        Content,
        InToolCall,
    };

    State state_;
    bool parse_tools_;
    bool saw_tool_call_ = false;
    std::string buf_;
    std::string tool_buf_;
    EmitFn emit_;

    void process(bool final_flush);
    void emit_text(EventKind kind, const std::string& s);
    static size_t partial_tag_holdback(const std::string& s, const char* tag);
};

}  // namespace proto::runtime
