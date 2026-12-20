// proto/runtime/output_parser.cpp — Qwen4 <think> and <tool_call> parser.
#include "proto/runtime/output_parser.h"

#include <algorithm>
#include <cctype>

namespace proto::runtime {

namespace {

constexpr const char* kThinkOpen = "<think>";
constexpr const char* kThinkClose = "</think>";
constexpr const char* kToolOpen = "<tool_call>";
constexpr const char* kToolClose = "</tool_call>";

// Parse a parameter value string into a Json value (numbers/bools/null/objects/arrays
// when valid JSON, otherwise raw string).
Json coerce_param_value(const std::string& raw) {
    std::string t = trim(raw);
    if (t.empty()) return Json("");
    if (t == "true") return Json(true);
    if (t == "false") return Json(false);
    if (t == "null") return Json();
    if (t[0] == '{' || t[0] == '[') {
        try { return Json::parse(t); } catch (...) {}
    }
    // Check if integer / float
    bool numeric = true;
    size_t i = (t[0] == '-' || t[0] == '+') ? 1 : 0;
    bool has_digit = false;
    bool has_dot_or_exp = false;
    for (; i < t.size(); ++i) {
        char c = t[i];
        if (std::isdigit(static_cast<unsigned char>(c))) {
            has_digit = true;
        } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
            if ((c == '+' || c == '-') && i > 0 && t[i - 1] != 'e' && t[i - 1] != 'E') {
                numeric = false;
                break;
            }
            has_dot_or_exp = true;
        } else {
            numeric = false;
            break;
        }
    }
    if (numeric && has_digit) {
        try {
            return Json::parse(t);
        } catch (...) {
            (void)has_dot_or_exp;
        }
    }
    return Json(t);
}

std::string strip_leading_newlines(const std::string& s) {
    size_t p = 0;
    while (p < s.size() && (s[p] == '\n' || s[p] == '\r')) ++p;
    return s.substr(p);
}

}  // namespace

bool parse_single_tool_call(const std::string& body, ToolCall& out) {
    std::string b = trim(body);
    if (b.empty()) return false;

    // 1) Qwen4 XML format:
    //    <function=NAME>
    //    <parameter=KEY>
    //    VALUE
    //    </parameter>
    //    </function>
    const std::string fn_prefix = "<function=";
    size_t fn_pos = b.find(fn_prefix);
    if (fn_pos != std::string::npos) {
        size_t name_start = fn_pos + fn_prefix.size();
        size_t name_end = b.find('>', name_start);
        if (name_end == std::string::npos) return false;
        std::string name = trim(b.substr(name_start, name_end - name_start));
        if (name.empty()) return false;

        size_t fn_close = b.find("</function>", name_end + 1);
        std::string inner = (fn_close == std::string::npos)
                                ? b.substr(name_end + 1)
                                : b.substr(name_end + 1, fn_close - (name_end + 1));

        Json args = Json::object();
        const std::string p_prefix = "<parameter=";
        const std::string p_close = "</parameter>";
        size_t pos = 0;
        while (true) {
            size_t ps = inner.find(p_prefix, pos);
            if (ps == std::string::npos) break;
            size_t ks = ps + p_prefix.size();
            size_t ke = inner.find('>', ks);
            if (ke == std::string::npos) break;
            std::string key = trim(inner.substr(ks, ke - ks));
            size_t vs = ke + 1;
            size_t pe = inner.find(p_close, vs);
            std::string val = (pe == std::string::npos) ? inner.substr(vs)
                                                        : inner.substr(vs, pe - vs);
            // Remove single surrounding newline introduced by template formatting.
            if (!val.empty() && val.front() == '\n') val.erase(val.begin());
            if (!val.empty() && val.back() == '\n') val.pop_back();
            if (!key.empty()) {
                args[key] = coerce_param_value(val);
            }
            if (pe == std::string::npos) break;
            pos = pe + p_close.size();
        }
        out.id = make_id("call");
        out.name = name;
        out.arguments_json = args.dump();
        return true;
    }

    // 2) JSON fallback: {"name": "...", "arguments": {...}}
    if (b.front() == '{') {
        try {
            Json j = Json::parse(b);
            if (j.is_object() && j.contains("name")) {
                out.id = j.get_string("id", make_id("call"));
                out.name = j.get_string("name");
                const Json* a = j.find("arguments");
                if (!a) {
                    out.arguments_json = "{}";
                } else if (a->is_string()) {
                    out.arguments_json = a->as_string();
                } else {
                    out.arguments_json = a->dump();
                }
                return !out.name.empty();
            }
        } catch (...) {
            return false;
        }
    }
    return false;
}

ParsedOutput parse_qwen4_output(const std::string& raw_text,
                                bool started_in_thinking,
                                bool parse_tools) {
    ParsedOutput res;
    std::string rest;

    if (started_in_thinking) {
        size_t close_pos = raw_text.find(kThinkClose);
        if (close_pos == std::string::npos) {
            // Model stopped before closing </think>.
            res.reasoning_content = trim(raw_text);
            return res;
        }
        res.reasoning_content = trim(raw_text.substr(0, close_pos));
        rest = raw_text.substr(close_pos + std::strlen(kThinkClose));
    } else {
        // Check if the model emitted an explicit <think>...</think> block anyway.
        size_t open_pos = raw_text.find(kThinkOpen);
        if (open_pos != std::string::npos) {
            size_t close_pos = raw_text.find(kThinkClose, open_pos + std::strlen(kThinkOpen));
            if (close_pos != std::string::npos) {
                res.reasoning_content =
                    trim(raw_text.substr(open_pos + std::strlen(kThinkOpen),
                                         close_pos - (open_pos + std::strlen(kThinkOpen))));
                rest = raw_text.substr(0, open_pos) +
                       raw_text.substr(close_pos + std::strlen(kThinkClose));
            } else {
                res.content = raw_text.substr(0, open_pos);
                res.reasoning_content = trim(raw_text.substr(open_pos + std::strlen(kThinkOpen)));
                return res;
            }
        } else {
            rest = raw_text;
        }
    }

    if (!parse_tools) {
        res.content = strip_leading_newlines(rest);
        return res;
    }

    // Extract all <tool_call>...</tool_call> blocks from `rest`.
    std::string clean_content;
    size_t pos = 0;
    const size_t open_len = std::strlen(kToolOpen);
    const size_t close_len = std::strlen(kToolClose);
    while (pos < rest.size()) {
        size_t ts = rest.find(kToolOpen, pos);
        if (ts == std::string::npos) {
            clean_content += rest.substr(pos);
            break;
        }
        clean_content += rest.substr(pos, ts - pos);
        size_t te = rest.find(kToolClose, ts + open_len);
        if (te == std::string::npos) {
            // Incomplete tool call at end of stream; keep as text so nothing is lost.
            clean_content += rest.substr(ts);
            break;
        }
        std::string body = rest.substr(ts + open_len, te - (ts + open_len));
        ToolCall tc;
        if (parse_single_tool_call(body, tc)) {
            res.tool_calls.push_back(std::move(tc));
        } else {
            clean_content += rest.substr(ts, (te + close_len) - ts);
        }
        pos = te + close_len;
    }

    res.content = trim(clean_content);
    return res;
}

StreamingOutputParser::StreamingOutputParser(bool started_in_thinking,
                                             bool parse_tools,
                                             EmitFn emit)
    : state_(started_in_thinking ? State::Thinking : State::Content),
      parse_tools_(parse_tools),
      emit_(std::move(emit)) {}

size_t StreamingOutputParser::partial_tag_holdback(const std::string& s, const char* tag) {
    size_t tlen = std::strlen(tag);
    if (tlen <= 1 || s.empty()) return 0;
    size_t max_k = std::min(s.size(), tlen - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
            return k;
        }
    }
    return 0;
}

void StreamingOutputParser::emit_text(EventKind kind, const std::string& s) {
    if (s.empty() || !emit_) return;
    Event ev;
    ev.kind = kind;
    ev.text = s;
    emit_(ev);
}

void StreamingOutputParser::feed(const std::string& chunk) {
    if (chunk.empty()) return;
    buf_ += chunk;
    process(false);
}

void StreamingOutputParser::flush() {
    process(true);
}

void StreamingOutputParser::process(bool final_flush) {
    const size_t think_close_len = std::strlen(kThinkClose);
    const size_t tool_open_len = std::strlen(kToolOpen);
    const size_t tool_close_len = std::strlen(kToolClose);

    while (!buf_.empty()) {
        if (state_ == State::Thinking) {
            size_t pos = buf_.find(kThinkClose);
            if (pos != std::string::npos) {
                emit_text(EventKind::ThinkingDelta, buf_.substr(0, pos));
                buf_.erase(0, pos + think_close_len);
                // Strip leading newline right after </think>
                if (!buf_.empty() && buf_[0] == '\n') buf_.erase(0, 1);
                state_ = State::Content;
                continue;
            }
            if (final_flush) {
                emit_text(EventKind::ThinkingDelta, buf_);
                buf_.clear();
                return;
            }
            size_t hold = partial_tag_holdback(buf_, kThinkClose);
            if (buf_.size() > hold) {
                emit_text(EventKind::ThinkingDelta, buf_.substr(0, buf_.size() - hold));
                buf_.erase(0, buf_.size() - hold);
            }
            return;
        } else if (state_ == State::Content) {
            if (!parse_tools_) {
                emit_text(EventKind::ContentDelta, buf_);
                buf_.clear();
                return;
            }
            size_t pos = buf_.find(kToolOpen);
            if (pos != std::string::npos) {
                emit_text(EventKind::ContentDelta, buf_.substr(0, pos));
                buf_.erase(0, pos + tool_open_len);
                tool_buf_.clear();
                state_ = State::InToolCall;
                continue;
            }
            if (final_flush) {
                emit_text(EventKind::ContentDelta, buf_);
                buf_.clear();
                return;
            }
            size_t hold = partial_tag_holdback(buf_, kToolOpen);
            if (buf_.size() > hold) {
                emit_text(EventKind::ContentDelta, buf_.substr(0, buf_.size() - hold));
                buf_.erase(0, buf_.size() - hold);
            }
            return;
        } else {
            // State::InToolCall
            size_t pos = buf_.find(kToolClose);
            if (pos != std::string::npos) {
                tool_buf_ += buf_.substr(0, pos);
                buf_.erase(0, pos + tool_close_len);
                ToolCall tc;
                if (parse_single_tool_call(tool_buf_, tc)) {
                    saw_tool_call_ = true;
                    if (emit_) {
                        Event ev;
                        ev.kind = EventKind::ToolCall;
                        ev.tool_call = std::move(tc);
                        emit_(ev);
                    }
                } else {
                    emit_text(EventKind::ContentDelta,
                              std::string(kToolOpen) + tool_buf_ + kToolClose);
                }
                tool_buf_.clear();
                state_ = State::Content;
                continue;
            }
            if (final_flush) {
                tool_buf_ += buf_;
                buf_.clear();
                ToolCall tc;
                if (parse_single_tool_call(tool_buf_, tc)) {
                    saw_tool_call_ = true;
                    if (emit_) {
                        Event ev;
                        ev.kind = EventKind::ToolCall;
                        ev.tool_call = std::move(tc);
                        emit_(ev);
                    }
                } else if (!tool_buf_.empty()) {
                    emit_text(EventKind::ContentDelta, std::string(kToolOpen) + tool_buf_);
                }
                tool_buf_.clear();
                state_ = State::Content;
                return;
            }
            size_t hold = partial_tag_holdback(buf_, kToolClose);
            if (buf_.size() > hold) {
                tool_buf_ += buf_.substr(0, buf_.size() - hold);
                buf_.erase(0, buf_.size() - hold);
            }
            return;
        }
    }
}

}  // namespace proto::runtime
