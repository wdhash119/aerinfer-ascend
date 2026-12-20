// proto/serve/http_server.cpp — OpenAI (Chat + Responses + Completions) + Anthropic Messages
// over cpp-httplib with live SSE streaming, <think> reasoning separation, and <tool_call> parsing.
#include "proto/serve/http_server.h"
#include "proto/runtime/output_parser.h"

#include "cpp-httplib/httplib.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

namespace proto::serve {

namespace {

long long unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string json_error(const std::string& message,
                       const std::string& type = "invalid_request_error",
                       const std::string& code = "") {
    Json err = Json::object();
    Json e = Json::object();
    e["message"] = message;
    e["type"] = type;
    if (!code.empty()) e["code"] = code;
    err["error"] = e;
    return err.dump();
}

std::string anthropic_error(const std::string& message,
                            const std::string& type = "invalid_request_error") {
    Json err = Json::object();
    err["type"] = "error";
    Json e = Json::object();
    e["type"] = type;
    e["message"] = message;
    err["error"] = e;
    return err.dump();
}

// Parse OpenAI-style tools array: [{type:"function", function:{name, description, parameters}}]
// Also accepts Responses API flat style: [{type:"function", name, description, parameters}].
std::vector<runtime::ToolDef> parse_openai_tools(const Json* tools_json) {
    std::vector<runtime::ToolDef> out;
    if (!tools_json || !tools_json->is_array()) return out;
    for (const auto& t : tools_json->as_array()) {
        if (!t.is_object()) continue;
        const Json* fn = t.find("function");
        const Json& src = (fn && fn->is_object()) ? *fn : t;
        runtime::ToolDef td;
        td.name = src.get_string("name");
        if (td.name.empty()) continue;
        td.description = src.get_string("description");
        const Json* params = src.find("parameters");
        if (params && !params->is_null()) {
            td.parameters_json = params->is_string() ? params->as_string() : params->dump();
        }
        out.push_back(std::move(td));
    }
    return out;
}

// Parse Anthropic-style tools array: [{name, description, input_schema}].
std::vector<runtime::ToolDef> parse_anthropic_tools(const Json* tools_json) {
    std::vector<runtime::ToolDef> out;
    if (!tools_json || !tools_json->is_array()) return out;
    for (const auto& t : tools_json->as_array()) {
        if (!t.is_object()) continue;
        runtime::ToolDef td;
        td.name = t.get_string("name");
        if (td.name.empty()) continue;
        td.description = t.get_string("description");
        const Json* schema = t.find("input_schema");
        if (schema && !schema->is_null()) {
            td.parameters_json = schema->is_string() ? schema->as_string() : schema->dump();
        }
        out.push_back(std::move(td));
    }
    return out;
}

std::string parse_tool_choice(const Json* tc) {
    if (!tc || tc->is_null()) return "";
    if (tc->is_string()) return tc->as_string();
    if (tc->is_object()) {
        std::string type = tc->get_string("type");
        if (type == "auto" || type == "none" || type == "required") return type;
        if (type == "any") return "required";
        if (type == "tool") return tc->get_string("name");
        if (type == "function") {
            const Json* fn = tc->find("function");
            if (fn && fn->is_object()) return fn->get_string("name");
            return tc->get_string("name");
        }
    }
    return "";
}

// Parse OpenAI-style messages array into ChatMessages (incl. reasoning_content, tool_calls, tool).
std::vector<runtime::ChatMessage> parse_openai_messages(const Json& messages) {
    std::vector<runtime::ChatMessage> out;
    if (!messages.is_array()) return out;
    for (const auto& m : messages.as_array()) {
        if (!m.is_object()) continue;
        runtime::ChatMessage msg;
        msg.role = m.get_string("role", "user");
        msg.name = m.get_string("name");
        msg.tool_call_id = m.get_string("tool_call_id");
        if (m.contains("reasoning_content")) {
            msg.reasoning_content = m.get_string("reasoning_content");
        } else if (m.contains("reasoning")) {
            msg.reasoning_content = m.get_string("reasoning");
        }
        const Json* content = m.find("content");
        if (content) {
            if (content->is_string()) {
                msg.content = content->as_string();
            } else if (content->is_array()) {
                for (const auto& part : content->as_array()) {
                    if (part.is_string()) {
                        msg.content += part.as_string();
                    } else if (part.is_object()) {
                        std::string ptype = part.get_string("type");
                        if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                            msg.content += part.get_string("text");
                        } else if (ptype == "image_url" || ptype == "input_image") {
                            std::string url;
                            const Json* iu = part.find("image_url");
                            if (iu) {
                                if (iu->is_string()) url = iu->as_string();
                                else if (iu->is_object()) url = iu->get_string("url");
                            }
                            if (url.empty()) url = part.get_string("url");
                            if (!url.empty()) {
                                msg.content += "<|image_pad|>";
                                msg.images.push_back(std::move(url));
                            }
                        }
                    }
                }
            }
        }
        const Json* tcs = m.find("tool_calls");
        if (tcs && tcs->is_array()) {
            for (const auto& tc_j : tcs->as_array()) {
                if (!tc_j.is_object()) continue;
                runtime::ToolCall tc;
                tc.id = tc_j.get_string("id", make_id("call"));
                const Json* fn = tc_j.find("function");
                if (fn && fn->is_object()) {
                    tc.name = fn->get_string("name");
                    const Json* args = fn->find("arguments");
                    if (args) {
                        tc.arguments_json = args->is_string() ? args->as_string() : args->dump();
                    }
                } else {
                    tc.name = tc_j.get_string("name");
                    const Json* args = tc_j.find("arguments");
                    if (args) {
                        tc.arguments_json = args->is_string() ? args->as_string() : args->dump();
                    }
                }
                if (!tc.name.empty()) msg.tool_calls.push_back(std::move(tc));
            }
        }
        out.push_back(std::move(msg));
    }
    return out;
}

// Parse Anthropic-style messages (incl. text, thinking, tool_use, tool_result blocks).
std::vector<runtime::ChatMessage> parse_anthropic_messages(const Json& messages) {
    std::vector<runtime::ChatMessage> out;
    if (!messages.is_array()) return out;
    for (const auto& m : messages.as_array()) {
        if (!m.is_object()) continue;
        std::string role = m.get_string("role", "user");
        const Json* content = m.find("content");
        if (!content || content->is_string()) {
            runtime::ChatMessage msg;
            msg.role = role;
            if (content) msg.content = content->as_string();
            out.push_back(std::move(msg));
            continue;
        }
        if (!content->is_array()) continue;

        runtime::ChatMessage msg;
        msg.role = role;
        std::vector<runtime::ChatMessage> tool_results;
        for (const auto& block : content->as_array()) {
            if (block.is_string()) {
                msg.content += block.as_string();
                continue;
            }
            if (!block.is_object()) continue;
            std::string type = block.get_string("type");
            if (type == "text") {
                msg.content += block.get_string("text");
            } else if (type == "image") {
                const Json* src = block.find("source");
                if (src && src->is_object()) {
                    std::string stype = src->get_string("type");
                    if (stype == "base64") {
                        std::string mt = src->get_string("media_type", "image/png");
                        std::string data = src->get_string("data");
                        if (!data.empty()) {
                            msg.content += "<|image_pad|>";
                            msg.images.push_back("data:" + mt + ";base64," + data);
                        }
                    } else if (stype == "url") {
                        std::string url = src->get_string("url");
                        if (!url.empty()) {
                            msg.content += "<|image_pad|>";
                            msg.images.push_back(std::move(url));
                        }
                    }
                }
            } else if (type == "thinking") {
                if (!msg.reasoning_content.empty()) msg.reasoning_content += "\n";
                msg.reasoning_content += block.get_string("thinking");
            } else if (type == "tool_use") {
                runtime::ToolCall tc;
                tc.id = block.get_string("id", make_id("toolu"));
                tc.name = block.get_string("name");
                const Json* inp = block.find("input");
                tc.arguments_json = (inp && !inp->is_null()) ? inp->dump() : "{}";
                if (!tc.name.empty()) msg.tool_calls.push_back(std::move(tc));
            } else if (type == "tool_result") {
                runtime::ChatMessage tr;
                tr.role = "tool";
                tr.tool_call_id = block.get_string("tool_use_id");
                const Json* trc = block.find("content");
                if (trc) {
                    if (trc->is_string()) {
                        tr.content = trc->as_string();
                    } else if (trc->is_array()) {
                        for (const auto& part : trc->as_array()) {
                            if (part.is_string()) tr.content += part.as_string();
                            else if (part.is_object() && part.get_string("type") == "text")
                                tr.content += part.get_string("text");
                        }
                    } else {
                        tr.content = trc->dump();
                    }
                }
                tool_results.push_back(std::move(tr));
            }
        }
        if (!msg.content.empty() || !msg.reasoning_content.empty() || !msg.tool_calls.empty()) {
            out.push_back(std::move(msg));
        }
        for (auto& tr : tool_results) {
            out.push_back(std::move(tr));
        }
    }
    return out;
}

std::string parse_anthropic_system(const Json& body) {
    const Json* sys = body.find("system");
    if (!sys || sys->is_null()) return "";
    if (sys->is_string()) return sys->as_string();
    if (sys->is_array()) {
        std::string out;
        for (const auto& b : sys->as_array()) {
            if (b.is_string()) {
                if (!out.empty()) out += "\n";
                out += b.as_string();
            } else if (b.is_object() && b.get_string("type") == "text") {
                if (!out.empty()) out += "\n";
                out += b.get_string("text");
            }
        }
        return out;
    }
    return "";
}

// Parse OpenAI Responses API `input` (string or array of message / function_call / function_call_output).
std::vector<runtime::ChatMessage> parse_responses_input(const Json* input) {
    std::vector<runtime::ChatMessage> out;
    if (!input || input->is_null()) return out;
    if (input->is_string()) {
        runtime::ChatMessage msg;
        msg.role = "user";
        msg.content = input->as_string();
        out.push_back(std::move(msg));
        return out;
    }
    if (!input->is_array()) return out;
    for (const auto& item : input->as_array()) {
        if (item.is_string()) {
            runtime::ChatMessage msg;
            msg.role = "user";
            msg.content = item.as_string();
            out.push_back(std::move(msg));
            continue;
        }
        if (!item.is_object()) continue;
        std::string type = item.get_string("type");
        if (type == "function_call") {
            runtime::ChatMessage msg;
            msg.role = "assistant";
            runtime::ToolCall tc;
            tc.id = item.get_string("call_id", item.get_string("id", make_id("call")));
            tc.name = item.get_string("name");
            const Json* args = item.find("arguments");
            tc.arguments_json = (args && !args->is_null())
                                    ? (args->is_string() ? args->as_string() : args->dump())
                                    : "{}";
            if (!tc.name.empty()) {
                msg.tool_calls.push_back(std::move(tc));
                out.push_back(std::move(msg));
            }
        } else if (type == "function_call_output") {
            runtime::ChatMessage msg;
            msg.role = "tool";
            msg.tool_call_id = item.get_string("call_id");
            const Json* o = item.find("output");
            if (o) msg.content = o->is_string() ? o->as_string() : o->dump();
            out.push_back(std::move(msg));
        } else if (type == "reasoning") {
            // Skip or attach to prior assistant message
            continue;
        } else {
            // Standard message item
            runtime::ChatMessage msg;
            msg.role = item.get_string("role", "user");
            const Json* c = item.find("content");
            if (c) {
                if (c->is_string()) {
                    msg.content = c->as_string();
                } else if (c->is_array()) {
                    for (const auto& part : c->as_array()) {
                        if (part.is_string()) msg.content += part.as_string();
                        else if (part.is_object()) {
                            std::string pt = part.get_string("type");
                            if (pt == "input_text" || pt == "output_text" || pt == "text") {
                                msg.content += part.get_string("text");
                            }
                        }
                    }
                }
            }
            out.push_back(std::move(msg));
        }
    }
    return out;
}

void parse_stop_list(const Json* stop_j, std::vector<std::string>& out) {
    if (!stop_j || stop_j->is_null()) return;
    if (stop_j->is_string()) {
        std::string s = stop_j->as_string();
        if (!s.empty()) out.push_back(std::move(s));
    } else if (stop_j->is_array()) {
        for (const auto& el : stop_j->as_array()) {
            if (el.is_string() && !el.as_string().empty()) out.push_back(el.as_string());
        }
    }
}

runtime::SamplingParams parse_sampling(const Json& body, const ServerOptions& opts,
                                       int default_max) {
    runtime::SamplingParams p;
    p.temperature = opts.default_temperature;
    p.top_p = opts.default_top_p;
    p.top_k = opts.default_top_k;
    p.min_p = opts.default_min_p;
    p.repeat_penalty = opts.default_repeat_penalty;
    p.max_tokens = default_max;

    if (body.contains("temperature"))
        p.temperature = static_cast<float>(body.get_number("temperature", p.temperature));
    if (body.contains("top_p"))
        p.top_p = static_cast<float>(body.get_number("top_p", p.top_p));
    if (body.contains("top_k"))
        p.top_k = body.get_int("top_k", p.top_k);
    if (body.contains("min_p"))
        p.min_p = static_cast<float>(body.get_number("min_p", p.min_p));
    if (body.contains("repeat_penalty"))
        p.repeat_penalty = static_cast<float>(body.get_number("repeat_penalty", p.repeat_penalty));
    if (body.contains("repetition_penalty"))
        p.repeat_penalty = static_cast<float>(body.get_number("repetition_penalty", p.repeat_penalty));
    if (body.contains("presence_penalty"))
        p.presence_penalty = static_cast<float>(body.get_number("presence_penalty", 0.0));
    if (body.contains("frequency_penalty"))
        p.frequency_penalty = static_cast<float>(body.get_number("frequency_penalty", 0.0));
    if (body.contains("repeat_window"))
        p.repeat_window = body.get_int("repeat_window", p.repeat_window);
    if (body.contains("seed"))
        p.seed = body.get_int("seed", -1);
    if (body.contains("ignore_eos"))
        p.ignore_eos = body.get_bool("ignore_eos", false);
    if (body.contains("max_tokens"))
        p.max_tokens = body.get_int("max_tokens", default_max);
    if (body.contains("max_completion_tokens"))
        p.max_tokens = body.get_int("max_completion_tokens", default_max);
    if (body.contains("max_output_tokens"))
        p.max_tokens = body.get_int("max_output_tokens", default_max);
    if (p.max_tokens < 1) p.max_tokens = 1;

    parse_stop_list(body.find("stop"), p.stop_strings);
    parse_stop_list(body.find("stop_sequences"), p.stop_strings);
    return p;
}

runtime::ChatOptions parse_chat_options(const Json& body, const ServerOptions& opts,
                                        bool is_anthropic, bool is_responses) {
    runtime::ChatOptions co;
    co.enable_thinking = opts.default_enable_thinking;
    co.reasoning_effort = opts.default_reasoning_effort;
    co.preserve_thinking = true;

    // chat_template_kwargs (vLLM / llama.cpp style)
    const Json* kwargs = body.find("chat_template_kwargs");
    if (kwargs && kwargs->is_object()) {
        if (kwargs->contains("enable_thinking"))
            co.enable_thinking = kwargs->get_bool("enable_thinking", co.enable_thinking);
        if (kwargs->contains("reasoning_effort"))
            co.reasoning_effort = kwargs->get_string("reasoning_effort", co.reasoning_effort);
        if (kwargs->contains("preserve_thinking"))
            co.preserve_thinking = kwargs->get_bool("preserve_thinking", co.preserve_thinking);
    }
    if (body.contains("enable_thinking"))
        co.enable_thinking = body.get_bool("enable_thinking", co.enable_thinking);
    if (body.contains("reasoning_effort"))
        co.reasoning_effort = body.get_string("reasoning_effort", co.reasoning_effort);

    // Anthropic thinking: {type: "enabled"|"disabled"}
    if (is_anthropic) {
        const Json* th = body.find("thinking");
        if (th && th->is_object()) {
            std::string t = th->get_string("type");
            if (t == "disabled") {
                co.enable_thinking = false;
                co.reasoning_effort = "off";
            } else if (t == "enabled") {
                co.enable_thinking = true;
            }
        }
        co.tools = parse_anthropic_tools(body.find("tools"));
    } else if (is_responses) {
        const Json* r = body.find("reasoning");
        if (r && r->is_object()) {
            std::string eff = r->get_string("effort");
            if (!eff.empty()) {
                co.reasoning_effort = eff;
                co.enable_thinking = (eff != "none" && eff != "off");
            }
        }
        co.tools = parse_openai_tools(body.find("tools"));
    } else {
        co.tools = parse_openai_tools(body.find("tools"));
    }

    co.tool_choice = parse_tool_choice(body.find("tool_choice"));
    co.reasoning_effort = runtime::resolve_reasoning_effort(co.enable_thinking, co.reasoning_effort);
    if (co.reasoning_effort == "off") co.enable_thinking = false;
    return co;
}

std::string build_openai_tool_calls_json_array_str(const std::vector<runtime::ToolCall>& tcs,
                                                   Json& arr_out) {
    arr_out = Json::array();
    for (const auto& tc : tcs) {
        Json j = Json::object();
        j["id"] = tc.id;
        j["type"] = "function";
        Json fn = Json::object();
        fn["name"] = tc.name;
        fn["arguments"] = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
        j["function"] = fn;
        arr_out.push_back(j);
    }
    return "";
}

// Thread-safe queue bridging Engine::generate() token callbacks to httplib's
// chunked SSE content provider so every token is flushed immediately on arrival.
struct SseStream {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> chunks;
    bool finished = false;
    std::atomic<bool> closed{false};
    std::thread worker;

    void push(std::string chunk) {
        if (closed.load(std::memory_order_relaxed)) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (closed.load(std::memory_order_relaxed)) return;
            chunks.push_back(std::move(chunk));
        }
        cv.notify_one();
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(mu);
            finished = true;
        }
        cv.notify_all();
    }

    void abort_and_join() {
        closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    bool pop(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] {
            return !chunks.empty() || finished || closed.load(std::memory_order_relaxed);
        });
        if (closed.load(std::memory_order_relaxed)) return false;
        if (!chunks.empty()) {
            out = std::move(chunks.front());
            chunks.pop_front();
            return true;
        }
        return false;
    }
};

void set_sse_headers(httplib::Response& res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");
}

void attach_sse_provider(httplib::Response& res, std::shared_ptr<SseStream> st) {
    set_sse_headers(res);
    res.set_chunked_content_provider(
        "text/event-stream",
        [st](size_t /*offset*/, httplib::DataSink& sink) -> bool {
            std::string chunk;
            if (!st->pop(chunk)) {
                sink.done();
                return false;
            }
            if (!sink.is_writable() || !sink.write(chunk.data(), chunk.size())) {
                st->closed.store(true, std::memory_order_relaxed);
                st->cv.notify_all();
                return false;
            }
            return true;
        },
        [st](bool /*success*/) {
            st->abort_and_join();
        });
}

void add_cors_headers(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers",
                   "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta");
}

bool check_auth(const httplib::Request& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    auto auth = req.get_header_value("Authorization");
    if (starts_with(auth, "Bearer ") && auth.substr(7) == api_key) return true;
    auto xkey = req.get_header_value("x-api-key");
    if (xkey == api_key) return true;
    return false;
}

}  // namespace

HttpServer::HttpServer(runtime::Engine& engine, const ServerOptions& opts)
    : engine_(engine), opts_(opts) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::store_response(StoredResponse rec) {
    std::lock_guard<std::mutex> lk(resp_mu_);
    std::string id = rec.id;
    auto it = resp_store_.find(id);
    if (it != resp_store_.end()) {
        it->second = std::move(rec);
        return;
    }
    resp_store_[id] = std::move(rec);
    resp_order_.push_back(id);
    while (resp_order_.size() > kMaxStoredResponses) {
        std::string old = resp_order_.front();
        resp_order_.pop_front();
        resp_store_.erase(old);
    }
}

bool HttpServer::get_response(const std::string& id, StoredResponse& out) {
    std::lock_guard<std::mutex> lk(resp_mu_);
    auto it = resp_store_.find(id);
    if (it == resp_store_.end()) return false;
    out = it->second;
    return true;
}

bool HttpServer::delete_response(const std::string& id) {
    std::lock_guard<std::mutex> lk(resp_mu_);
    return resp_store_.erase(id) > 0;
}

void HttpServer::run() {
    httplib::Server svr;
    setup_routes();
    running_ = true;

    if (opts_.cors) {
        svr.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
            add_cors_headers(res);
            if (req.method == "OPTIONS") {
                res.status = 204;
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
    }

    auto require_auth = [this](const httplib::Request& req, httplib::Response& res,
                               bool anthropic = false) -> bool {
        if (check_auth(req, opts_.api_key)) return true;
        res.status = 401;
        res.set_content(anthropic ? anthropic_error("invalid api key", "authentication_error")
                                  : json_error("invalid api key", "authentication_error", "invalid_api_key"),
                        "application/json");
        return false;
    };

    // GET /health
    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        std::string out;
        handle_health(out);
        res.set_content(out, "application/json");
    });

    // GET /v1/models & GET /v1/models/:id
    svr.Get("/v1/models", [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        std::string out;
        handle_models(out);
        res.set_content(out, "application/json");
    });
    svr.Get(R"(/v1/models/([^/]+))", [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        std::string id = req.matches[1];
        if (id != opts_.model_name) {
            res.status = 404;
            res.set_content(json_error("model not found: " + id, "invalid_request_error", "model_not_found"),
                            "application/json");
            return;
        }
        Json m = Json::object();
        m["id"] = opts_.model_name;
        m["object"] = "model";
        m["owned_by"] = "aerinfer-ascend";
        m["max_model_len"] = engine_.options().max_seq_len;
        m["kv_dtype"] = engine_.active_kv_dtype();
        m["spec_k"] = engine_.options().spec_tokens;
        m["slots"] = engine_.active_slots();
        res.set_content(m.dump(), "application/json");
    });

    // =========================================================================
    // OpenAI POST /v1/chat/completions
    // =========================================================================
    svr.Post("/v1/chat/completions",
             [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json_error(std::string("invalid json: ") + e.what()), "application/json");
            return;
        }
        auto messages = parse_openai_messages(body["messages"]);
        if (messages.empty()) {
            res.status = 400;
            res.set_content(json_error("messages required"), "application/json");
            return;
        }

        const bool stream = body.get_bool("stream", false);
        if (!stream) {
            std::string response;
            bool is_sse = false;
            int status = 200;
            handle_chat_completions(req.body, response, is_sse, status);
            res.status = status;
            res.set_content(response, "application/json");
            return;
        }

        const Json* so = body.find("stream_options");
        const bool include_usage = (so && so->is_object() && so->get_bool("include_usage", false));

        auto gen = std::make_shared<runtime::GenerateRequest>();
        gen->messages = std::move(messages);
        gen->sampling = parse_sampling(body, opts_, opts_.default_max_tokens);
        gen->chat_opts = parse_chat_options(body, opts_, false, false);

        const bool started_in_thinking = gen->chat_opts.enable_thinking;
        const bool parse_tools = !gen->chat_opts.tools.empty() && gen->chat_opts.tool_choice != "none";

        const std::string id = make_id("chatcmpl");
        const long long created = unix_now();
        const std::string model_name = opts_.model_name;

        auto st = std::make_shared<SseStream>();
        auto emit_json = [st](const std::string& data) {
            st->push("data: " + data + "\n\n");
        };

        auto make_chunk = [&](const Json& delta, const Json& finish_reason,
                              const Json* usage = nullptr) {
            Json chunk = Json::object();
            chunk["id"] = id;
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<double>(created);
            chunk["model"] = model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            choice["delta"] = delta;
            if (!finish_reason.is_null()) choice["finish_reason"] = finish_reason;
            Json choices = Json::array();
            choices.push_back(choice);
            chunk["choices"] = choices;
            if (usage) chunk["usage"] = *usage;
            emit_json(chunk.dump());
        };

        {
            Json delta = Json::object();
            delta["role"] = "assistant";
            make_chunk(delta, Json());
        }

        st->worker = std::thread([this, st, gen, started_in_thinking, parse_tools,
                                  include_usage, id, created, model_name, emit_json]() {
            int tool_idx = 0;
            bool emitted_tool = false;
            auto send_chunk = [&](const Json& delta, const Json& finish_reason,
                                  const Json* usage = nullptr) {
                Json chunk = Json::object();
                chunk["id"] = id;
                chunk["object"] = "chat.completion.chunk";
                chunk["created"] = static_cast<double>(created);
                chunk["model"] = model_name;
                Json choice = Json::object();
                choice["index"] = 0;
                choice["delta"] = delta;
                if (!finish_reason.is_null()) choice["finish_reason"] = finish_reason;
                Json choices = Json::array();
                choices.push_back(choice);
                chunk["choices"] = choices;
                if (usage) chunk["usage"] = *usage;
                emit_json(chunk.dump());
            };
            try {
                runtime::StreamingOutputParser parser(
                    started_in_thinking, parse_tools,
                    [&](const runtime::StreamingOutputParser::Event& ev) {
                        if (st->closed.load(std::memory_order_relaxed)) return;
                        if (ev.kind == runtime::StreamingOutputParser::EventKind::ThinkingDelta) {
                            Json d = Json::object();
                            d["reasoning_content"] = ev.text;
                            send_chunk(d, Json());
                        } else if (ev.kind == runtime::StreamingOutputParser::EventKind::ContentDelta) {
                            Json d = Json::object();
                            d["content"] = ev.text;
                            send_chunk(d, Json());
                        } else {
                            emitted_tool = true;
                            Json tc = Json::object();
                            tc["index"] = tool_idx++;
                            tc["id"] = ev.tool_call.id;
                            tc["type"] = "function";
                            Json fn = Json::object();
                            fn["name"] = ev.tool_call.name;
                            fn["arguments"] = ev.tool_call.arguments_json.empty()
                                                  ? "{}"
                                                  : ev.tool_call.arguments_json;
                            tc["function"] = fn;
                            Json arr = Json::array();
                            arr.push_back(tc);
                            Json d = Json::object();
                            d["tool_calls"] = arr;
                            send_chunk(d, Json());
                        }
                    });
                gen->should_abort = [st]() { return st->closed.load(std::memory_order_relaxed); };
                gen->on_token = [&parser](const std::string& tok) { parser.feed(tok); };
                auto result = engine_.generate(*gen);
                parser.flush();
                if (!st->closed.load(std::memory_order_relaxed)) {
                    std::string fin = emitted_tool ? "tool_calls" : result.finish_reason;
                    if (include_usage) {
                        Json usage = Json::object();
                        usage["prompt_tokens"] = result.prompt_tokens;
                        usage["completion_tokens"] = result.completion_tokens;
                        usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
                        send_chunk(Json::object(), Json(fin), &usage);
                    } else {
                        send_chunk(Json::object(), Json(fin), nullptr);
                    }
                    emit_json("[DONE]");
                }
            } catch (const std::exception& e) {
                LOG_ERROR(std::string("openai chat sse error: ") + e.what());
            }
            st->finish();
        });

        attach_sse_provider(res, st);
    });

    // =========================================================================
    // OpenAI POST /v1/responses, GET /v1/responses/:id, DELETE /v1/responses/:id
    // =========================================================================
    svr.Post("/v1/responses",
             [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json_error(std::string("invalid json: ") + e.what()), "application/json");
            return;
        }
        const bool stream = body.get_bool("stream", false);
        if (!stream) {
            std::string response;
            bool is_sse = false;
            int status = 200;
            handle_responses(req.body, response, is_sse, status);
            res.status = status;
            res.set_content(response, "application/json");
            return;
        }

        // Streaming Responses API
        auto gen = std::make_shared<runtime::GenerateRequest>();
        std::string instructions = body.get_string("instructions");
        std::string prev_id = body.get_string("previous_response_id");
        if (!prev_id.empty()) {
            StoredResponse prev;
            if (!get_response(prev_id, prev)) {
                res.status = 404;
                res.set_content(json_error("previous_response_id not found: " + prev_id),
                                "application/json");
                return;
            }
            gen->messages = prev.history;
            if (instructions.empty()) instructions = prev.instructions;
        }
        auto new_msgs = parse_responses_input(body.find("input"));
        if (new_msgs.empty() && gen->messages.empty()) {
            res.status = 400;
            res.set_content(json_error("input required"), "application/json");
            return;
        }
        for (auto& m : new_msgs) gen->messages.push_back(std::move(m));
        gen->system_prompt = instructions;
        gen->sampling = parse_sampling(body, opts_, opts_.default_max_tokens);
        gen->chat_opts = parse_chat_options(body, opts_, false, true);
        const bool should_store = body.get_bool("store", true);
        const bool started_in_thinking = gen->chat_opts.enable_thinking;
        const bool parse_tools = !gen->chat_opts.tools.empty() && gen->chat_opts.tool_choice != "none";

        const std::string resp_id = make_id("resp");
        const std::string msg_item_id = make_id("msg");
        const std::string rsn_item_id = make_id("rs");
        const long long created = unix_now();
        const std::string model_name = opts_.model_name;

        auto st = std::make_shared<SseStream>();
        auto emit_ev = [st](const std::string& type, const Json& data) {
            st->push("event: " + type + "\ndata: " + data.dump() + "\n\n");
        };

        auto base_resp = [&](const std::string& status_str, const Json& output_arr,
                             const Json* usage = nullptr) {
            Json r = Json::object();
            r["id"] = resp_id;
            r["object"] = "response";
            r["created_at"] = static_cast<double>(created);
            r["status"] = status_str;
            r["model"] = model_name;
            r["output"] = output_arr;
            if (usage) r["usage"] = *usage;
            return r;
        };

        {
            Json ev = Json::object();
            ev["type"] = "response.created";
            ev["response"] = base_resp("in_progress", Json::array());
            emit_ev("response.created", ev);
        }
        {
            Json ev = Json::object();
            ev["type"] = "response.in_progress";
            ev["response"] = base_resp("in_progress", Json::array());
            emit_ev("response.in_progress", ev);
        }

        st->worker = std::thread([this, st, gen, instructions, should_store, started_in_thinking,
                                  parse_tools, resp_id, msg_item_id, rsn_item_id, created,
                                  model_name, emit_ev]() {
            std::string rsn_acc, txt_acc;
            std::vector<runtime::ToolCall> tcs;
            int out_idx = 0;
            int rsn_idx = -1, msg_idx = -1;
            Json output_items = Json::array();

            auto close_reasoning = [&]() {
                if (rsn_idx < 0) return;
                Json item = Json::object();
                item["id"] = rsn_item_id;
                item["type"] = "reasoning";
                item["status"] = "completed";
                Json summary = Json::array();
                Json part = Json::object();
                part["type"] = "summary_text";
                part["text"] = rsn_acc;
                summary.push_back(part);
                item["summary"] = summary;
                output_items.push_back(item);
                Json ev = Json::object();
                ev["type"] = "response.output_item.done";
                ev["output_index"] = rsn_idx;
                ev["item"] = item;
                emit_ev("response.output_item.done", ev);
                rsn_idx = -1;
            };
            auto close_message = [&]() {
                if (msg_idx < 0) return;
                Json item = Json::object();
                item["id"] = msg_item_id;
                item["type"] = "message";
                item["status"] = "completed";
                item["role"] = "assistant";
                Json content = Json::array();
                Json part = Json::object();
                part["type"] = "output_text";
                part["text"] = txt_acc;
                content.push_back(part);
                item["content"] = content;
                output_items.push_back(item);
                Json done_t = Json::object();
                done_t["type"] = "response.output_text.done";
                done_t["item_id"] = msg_item_id;
                done_t["output_index"] = msg_idx;
                done_t["content_index"] = 0;
                done_t["text"] = txt_acc;
                emit_ev("response.output_text.done", done_t);
                Json ev = Json::object();
                ev["type"] = "response.output_item.done";
                ev["output_index"] = msg_idx;
                ev["item"] = item;
                emit_ev("response.output_item.done", ev);
                msg_idx = -1;
            };

            try {
                runtime::StreamingOutputParser parser(
                    started_in_thinking, parse_tools,
                    [&](const runtime::StreamingOutputParser::Event& ev) {
                        if (st->closed.load(std::memory_order_relaxed)) return;
                        if (ev.kind == runtime::StreamingOutputParser::EventKind::ThinkingDelta) {
                            if (rsn_idx < 0) {
                                rsn_idx = out_idx++;
                                Json item = Json::object();
                                item["id"] = rsn_item_id;
                                item["type"] = "reasoning";
                                item["status"] = "in_progress";
                                item["summary"] = Json::array();
                                Json a = Json::object();
                                a["type"] = "response.output_item.added";
                                a["output_index"] = rsn_idx;
                                a["item"] = item;
                                emit_ev("response.output_item.added", a);
                            }
                            rsn_acc += ev.text;
                            Json d = Json::object();
                            d["type"] = "response.reasoning_summary_text.delta";
                            d["item_id"] = rsn_item_id;
                            d["output_index"] = rsn_idx;
                            d["summary_index"] = 0;
                            d["delta"] = ev.text;
                            emit_ev("response.reasoning_summary_text.delta", d);
                        } else if (ev.kind == runtime::StreamingOutputParser::EventKind::ContentDelta) {
                            close_reasoning();
                            if (msg_idx < 0) {
                                msg_idx = out_idx++;
                                Json item = Json::object();
                                item["id"] = msg_item_id;
                                item["type"] = "message";
                                item["status"] = "in_progress";
                                item["role"] = "assistant";
                                item["content"] = Json::array();
                                Json a = Json::object();
                                a["type"] = "response.output_item.added";
                                a["output_index"] = msg_idx;
                                a["item"] = item;
                                emit_ev("response.output_item.added", a);
                                Json p = Json::object();
                                p["type"] = "response.content_part.added";
                                p["item_id"] = msg_item_id;
                                p["output_index"] = msg_idx;
                                p["content_index"] = 0;
                                Json part = Json::object();
                                part["type"] = "output_text";
                                part["text"] = "";
                                p["part"] = part;
                                emit_ev("response.content_part.added", p);
                            }
                            txt_acc += ev.text;
                            Json d = Json::object();
                            d["type"] = "response.output_text.delta";
                            d["item_id"] = msg_item_id;
                            d["output_index"] = msg_idx;
                            d["content_index"] = 0;
                            d["delta"] = ev.text;
                            emit_ev("response.output_text.delta", d);
                        } else {
                            close_reasoning();
                            close_message();
                            int fidx = out_idx++;
                            tcs.push_back(ev.tool_call);
                            std::string fcid = make_id("fc");
                            std::string args = ev.tool_call.arguments_json.empty()
                                                   ? "{}"
                                                   : ev.tool_call.arguments_json;
                            Json item = Json::object();
                            item["id"] = fcid;
                            item["type"] = "function_call";
                            item["status"] = "completed";
                            item["call_id"] = ev.tool_call.id;
                            item["name"] = ev.tool_call.name;
                            item["arguments"] = args;
                            Json a = Json::object();
                            a["type"] = "response.output_item.added";
                            a["output_index"] = fidx;
                            a["item"] = item;
                            emit_ev("response.output_item.added", a);
                            Json d = Json::object();
                            d["type"] = "response.function_call_arguments.delta";
                            d["item_id"] = fcid;
                            d["output_index"] = fidx;
                            d["delta"] = args;
                            emit_ev("response.function_call_arguments.delta", d);
                            Json done = Json::object();
                            done["type"] = "response.output_item.done";
                            done["output_index"] = fidx;
                            done["item"] = item;
                            emit_ev("response.output_item.done", done);
                            output_items.push_back(item);
                        }
                    });
                gen->should_abort = [st]() { return st->closed.load(std::memory_order_relaxed); };
                gen->on_token = [&parser](const std::string& tok) { parser.feed(tok); };
                auto result = engine_.generate(*gen);
                parser.flush();
                close_reasoning();
                close_message();

                if (!st->closed.load(std::memory_order_relaxed)) {
                    Json usage = Json::object();
                    usage["input_tokens"] = result.prompt_tokens;
                    usage["output_tokens"] = result.completion_tokens;
                    usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
                    Json full = Json::object();
                    full["id"] = resp_id;
                    full["object"] = "response";
                    full["created_at"] = static_cast<double>(created);
                    full["status"] = "completed";
                    full["model"] = model_name;
                    full["output"] = output_items;
                    full["usage"] = usage;
                    if (should_store) {
                        StoredResponse sr;
                        sr.id = resp_id;
                        sr.json_body = full.dump();
                        sr.history = gen->messages;
                        runtime::ChatMessage am;
                        am.role = "assistant";
                        am.reasoning_content = rsn_acc;
                        am.content = txt_acc;
                        am.tool_calls = tcs;
                        sr.history.push_back(std::move(am));
                        sr.instructions = instructions;
                        store_response(std::move(sr));
                    }
                    Json comp = Json::object();
                    comp["type"] = "response.completed";
                    comp["response"] = full;
                    emit_ev("response.completed", comp);
                }
            } catch (const std::exception& e) {
                LOG_ERROR(std::string("openai responses sse error: ") + e.what());
            }
            st->finish();
        });

        attach_sse_provider(res, st);
    });

    svr.Get(R"(/v1/responses/([^/]+))",
            [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        std::string id = req.matches[1];
        StoredResponse sr;
        if (!get_response(id, sr)) {
            res.status = 404;
            res.set_content(json_error("response not found: " + id), "application/json");
            return;
        }
        res.set_content(sr.json_body, "application/json");
    });

    svr.Delete(R"(/v1/responses/([^/]+))",
               [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        std::string id = req.matches[1];
        if (!delete_response(id)) {
            res.status = 404;
            res.set_content(json_error("response not found: " + id), "application/json");
            return;
        }
        Json out = Json::object();
        out["id"] = id;
        out["object"] = "response";
        out["deleted"] = true;
        res.set_content(out.dump(), "application/json");
    });

    // =========================================================================
    // OpenAI legacy POST /v1/completions
    // =========================================================================
    svr.Post("/v1/completions",
             [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        std::string response;
        bool is_sse = false;
        int status = 200;
        handle_completions(req.body, response, is_sse, status);
        res.status = status;
        res.set_content(response, is_sse ? "text/event-stream" : "application/json");
    });

    // =========================================================================
    // Anthropic POST /v1/messages & POST /v1/messages/count_tokens
    // =========================================================================
    svr.Post("/v1/messages/count_tokens",
             [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res, true)) return;
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(anthropic_error(std::string("invalid json: ") + e.what()),
                            "application/json");
            return;
        }
        auto messages = parse_anthropic_messages(body["messages"]);
        std::string sys = parse_anthropic_system(body);
        auto co = parse_chat_options(body, opts_, true, false);
        std::string rendered = runtime::render_qwen4_chat_ex(messages, co, true, sys);
        auto ids = engine_.tokenizer().encode(rendered, true);
        Json out = Json::object();
        out["input_tokens"] = static_cast<int>(ids.size());
        res.set_content(out.dump(), "application/json");
    });

    svr.Post("/v1/messages",
             [this, require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res, true)) return;
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(anthropic_error(std::string("invalid json: ") + e.what()),
                            "application/json");
            return;
        }
        auto messages = parse_anthropic_messages(body["messages"]);
        if (messages.empty()) {
            res.status = 400;
            res.set_content(anthropic_error("messages required"), "application/json");
            return;
        }

        const bool stream = body.get_bool("stream", false);
        if (!stream) {
            std::string response;
            bool is_sse = false;
            int status = 200;
            handle_messages(req.body, response, is_sse, status);
            res.status = status;
            res.set_content(response, "application/json");
            return;
        }

        auto gen = std::make_shared<runtime::GenerateRequest>();
        gen->messages = std::move(messages);
        gen->system_prompt = parse_anthropic_system(body);
        gen->sampling = parse_sampling(body, opts_, 1024);
        gen->chat_opts = parse_chat_options(body, opts_, true, false);
        const bool started_in_thinking = gen->chat_opts.enable_thinking;
        const bool parse_tools = !gen->chat_opts.tools.empty() && gen->chat_opts.tool_choice != "none";

        const std::string rendered =
            runtime::render_qwen4_chat_ex(gen->messages, gen->chat_opts, true, gen->system_prompt);
        const int input_tokens = static_cast<int>(engine_.tokenizer().encode(rendered, true).size());

        const std::string msg_id = make_id("msg");
        const std::string model_name = opts_.model_name;
        auto st = std::make_shared<SseStream>();
        auto emit_event = [st](const std::string& event, const Json& data) {
            st->push("event: " + event + "\ndata: " + data.dump() + "\n\n");
        };

        {
            Json msg = Json::object();
            msg["id"] = msg_id;
            msg["type"] = "message";
            msg["role"] = "assistant";
            msg["content"] = Json::array();
            msg["model"] = model_name;
            msg["stop_reason"] = Json();
            Json usage = Json::object();
            usage["input_tokens"] = input_tokens;
            usage["output_tokens"] = 0;
            msg["usage"] = usage;
            Json data = Json::object();
            data["type"] = "message_start";
            data["message"] = msg;
            emit_event("message_start", data);
        }

        st->worker = std::thread([this, st, gen, started_in_thinking, parse_tools, emit_event]() {
            int next_idx = 0;
            int active_idx = -1;
            std::string active_type;
            bool emitted_tool = false;

            auto close_block = [&]() {
                if (active_idx < 0) return;
                if (active_type == "thinking") {
                    Json sig = Json::object();
                    sig["type"] = "content_block_delta";
                    sig["index"] = active_idx;
                    Json sd = Json::object();
                    sd["type"] = "signature_delta";
                    sd["signature"] = "";
                    sig["delta"] = sd;
                    emit_event("content_block_delta", sig);
                }
                Json data = Json::object();
                data["type"] = "content_block_stop";
                data["index"] = active_idx;
                emit_event("content_block_stop", data);
                active_idx = -1;
                active_type.clear();
            };

            try {
                runtime::StreamingOutputParser parser(
                    started_in_thinking, parse_tools,
                    [&](const runtime::StreamingOutputParser::Event& ev) {
                        if (st->closed.load(std::memory_order_relaxed)) return;
                        if (ev.kind == runtime::StreamingOutputParser::EventKind::ThinkingDelta) {
                            if (active_type != "thinking") {
                                close_block();
                                active_idx = next_idx++;
                                active_type = "thinking";
                                Json blk = Json::object();
                                blk["type"] = "thinking";
                                blk["thinking"] = "";
                                Json s = Json::object();
                                s["type"] = "content_block_start";
                                s["index"] = active_idx;
                                s["content_block"] = blk;
                                emit_event("content_block_start", s);
                            }
                            Json delta = Json::object();
                            delta["type"] = "content_block_delta";
                            delta["index"] = active_idx;
                            Json td = Json::object();
                            td["type"] = "thinking_delta";
                            td["thinking"] = ev.text;
                            delta["delta"] = td;
                            emit_event("content_block_delta", delta);
                        } else if (ev.kind == runtime::StreamingOutputParser::EventKind::ContentDelta) {
                            if (active_type != "text") {
                                close_block();
                                active_idx = next_idx++;
                                active_type = "text";
                                Json blk = Json::object();
                                blk["type"] = "text";
                                blk["text"] = "";
                                Json s = Json::object();
                                s["type"] = "content_block_start";
                                s["index"] = active_idx;
                                s["content_block"] = blk;
                                emit_event("content_block_start", s);
                            }
                            Json delta = Json::object();
                            delta["type"] = "content_block_delta";
                            delta["index"] = active_idx;
                            Json td = Json::object();
                            td["type"] = "text_delta";
                            td["text"] = ev.text;
                            delta["delta"] = td;
                            emit_event("content_block_delta", delta);
                        } else {
                            close_block();
                            emitted_tool = true;
                            int tidx = next_idx++;
                            Json blk = Json::object();
                            blk["type"] = "tool_use";
                            blk["id"] = ev.tool_call.id;
                            blk["name"] = ev.tool_call.name;
                            blk["input"] = Json::object();
                            Json s = Json::object();
                            s["type"] = "content_block_start";
                            s["index"] = tidx;
                            s["content_block"] = blk;
                            emit_event("content_block_start", s);

                            Json d = Json::object();
                            d["type"] = "content_block_delta";
                            d["index"] = tidx;
                            Json idelta = Json::object();
                            idelta["type"] = "input_json_delta";
                            idelta["partial_json"] = ev.tool_call.arguments_json.empty()
                                                         ? "{}"
                                                         : ev.tool_call.arguments_json;
                            d["delta"] = idelta;
                            emit_event("content_block_delta", d);

                            Json stp = Json::object();
                            stp["type"] = "content_block_stop";
                            stp["index"] = tidx;
                            emit_event("content_block_stop", stp);
                        }
                    });
                gen->should_abort = [st]() { return st->closed.load(std::memory_order_relaxed); };
                gen->on_token = [&parser](const std::string& tok) { parser.feed(tok); };
                auto result = engine_.generate(*gen);
                parser.flush();
                close_block();

                if (!st->closed.load(std::memory_order_relaxed)) {
                    std::string stop_reason = "end_turn";
                    if (emitted_tool) stop_reason = "tool_use";
                    else if (result.finish_reason == "length") stop_reason = "max_tokens";
                    else if (!result.stop_sequence.empty()) stop_reason = "stop_sequence";

                    Json data = Json::object();
                    data["type"] = "message_delta";
                    Json d = Json::object();
                    d["stop_reason"] = stop_reason;
                    if (!result.stop_sequence.empty()) d["stop_sequence"] = result.stop_sequence;
                    data["delta"] = d;
                    Json usage = Json::object();
                    usage["output_tokens"] = result.completion_tokens;
                    data["usage"] = usage;
                    emit_event("message_delta", data);

                    Json stop_ev = Json::object();
                    stop_ev["type"] = "message_stop";
                    emit_event("message_stop", stop_ev);
                }
            } catch (const std::exception& e) {
                LOG_ERROR(std::string("anthropic sse worker error: ") + e.what());
            }
            st->finish();
        });

        attach_sse_provider(res, st);
    });

    LOG_INFO("http server listening on " + opts_.host + ":" + std::to_string(opts_.port) +
             " model=" + opts_.model_name +
             " kv_dtype=" + engine_.active_kv_dtype() +
             " max_seq=" + std::to_string(engine_.options().max_seq_len) +
             " slots=" + std::to_string(engine_.active_slots()) +
             " tp=" + std::to_string(engine_.active_world_size()) +
             " spec_k=" + std::to_string(engine_.options().spec_tokens));
    svr.listen(opts_.host.c_str(), opts_.port);
    running_ = false;
}

void HttpServer::stop() { running_ = false; }

void HttpServer::setup_routes() {}

void HttpServer::handle_chat_completions(const std::string& body,
                                         std::string& response, bool& is_sse, int& status) {
    status = 200;
    is_sse = false;
    Json req;
    try {
        req = Json::parse(body);
    } catch (const std::exception& e) {
        status = 400;
        response = json_error(std::string("invalid json: ") + e.what());
        return;
    }

    auto messages = parse_openai_messages(req["messages"]);
    if (messages.empty()) {
        status = 400;
        response = json_error("messages required");
        return;
    }

    runtime::GenerateRequest gen;
    gen.messages = std::move(messages);
    gen.sampling = parse_sampling(req, opts_, opts_.default_max_tokens);
    gen.chat_opts = parse_chat_options(req, opts_, false, false);

    auto result = engine_.generate(gen);
    const bool parse_tools = !gen.chat_opts.tools.empty() && gen.chat_opts.tool_choice != "none";
    auto parsed = runtime::parse_qwen4_output(result.text, gen.chat_opts.enable_thinking, parse_tools);

    Json resp = Json::object();
    resp["id"] = make_id("chatcmpl");
    resp["object"] = "chat.completion";
    resp["created"] = static_cast<double>(unix_now());
    resp["model"] = opts_.model_name;
    Json choice = Json::object();
    choice["index"] = 0;
    Json message = Json::object();
    message["role"] = "assistant";
    if (!parsed.content.empty() || parsed.tool_calls.empty()) {
        message["content"] = parsed.content;
    } else {
        message["content"] = Json();
    }
    if (!parsed.reasoning_content.empty()) {
        message["reasoning_content"] = parsed.reasoning_content;
    }
    if (!parsed.tool_calls.empty()) {
        Json tc_arr;
        build_openai_tool_calls_json_array_str(parsed.tool_calls, tc_arr);
        message["tool_calls"] = tc_arr;
    }
    choice["message"] = message;
    choice["finish_reason"] = parsed.tool_calls.empty() ? result.finish_reason : "tool_calls";
    Json choices = Json::array();
    choices.push_back(choice);
    resp["choices"] = choices;
    Json usage = Json::object();
    usage["prompt_tokens"] = result.prompt_tokens;
    usage["completion_tokens"] = result.completion_tokens;
    usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
    resp["usage"] = usage;
    response = resp.dump();
}

void HttpServer::handle_messages(const std::string& body,
                                 std::string& response, bool& is_sse, int& status) {
    status = 200;
    is_sse = false;
    Json req;
    try {
        req = Json::parse(body);
    } catch (const std::exception& e) {
        status = 400;
        response = anthropic_error(std::string("invalid json: ") + e.what());
        return;
    }

    auto messages = parse_anthropic_messages(req["messages"]);
    if (messages.empty()) {
        status = 400;
        response = anthropic_error("messages required");
        return;
    }

    runtime::GenerateRequest gen;
    gen.messages = std::move(messages);
    gen.system_prompt = parse_anthropic_system(req);
    gen.sampling = parse_sampling(req, opts_, 1024);
    gen.chat_opts = parse_chat_options(req, opts_, true, false);

    auto result = engine_.generate(gen);
    const bool parse_tools = !gen.chat_opts.tools.empty() && gen.chat_opts.tool_choice != "none";
    auto parsed = runtime::parse_qwen4_output(result.text, gen.chat_opts.enable_thinking, parse_tools);

    Json resp = Json::object();
    resp["id"] = make_id("msg");
    resp["type"] = "message";
    resp["role"] = "assistant";
    Json content = Json::array();
    if (!parsed.reasoning_content.empty()) {
        Json tb = Json::object();
        tb["type"] = "thinking";
        tb["thinking"] = parsed.reasoning_content;
        tb["signature"] = "";
        content.push_back(tb);
    }
    if (!parsed.content.empty() || parsed.tool_calls.empty()) {
        Json block = Json::object();
        block["type"] = "text";
        block["text"] = parsed.content;
        content.push_back(block);
    }
    for (const auto& tc : parsed.tool_calls) {
        Json tu = Json::object();
        tu["type"] = "tool_use";
        tu["id"] = tc.id;
        tu["name"] = tc.name;
        try {
            tu["input"] = tc.arguments_json.empty() ? Json::object() : Json::parse(tc.arguments_json);
        } catch (...) {
            tu["input"] = Json::object();
        }
        content.push_back(tu);
    }
    resp["content"] = content;
    resp["model"] = opts_.model_name;
    std::string stop_reason = "end_turn";
    if (!parsed.tool_calls.empty()) stop_reason = "tool_use";
    else if (result.finish_reason == "length") stop_reason = "max_tokens";
    else if (!result.stop_sequence.empty()) stop_reason = "stop_sequence";
    resp["stop_reason"] = stop_reason;
    if (!result.stop_sequence.empty()) resp["stop_sequence"] = result.stop_sequence;
    Json usage = Json::object();
    usage["input_tokens"] = result.prompt_tokens;
    usage["output_tokens"] = result.completion_tokens;
    resp["usage"] = usage;
    response = resp.dump();
}

void HttpServer::handle_responses(const std::string& body,
                                  std::string& response, bool& is_sse, int& status) {
    status = 200;
    is_sse = false;
    Json req;
    try {
        req = Json::parse(body);
    } catch (const std::exception& e) {
        status = 400;
        response = json_error(std::string("invalid json: ") + e.what());
        return;
    }

    runtime::GenerateRequest gen;
    std::string instructions = req.get_string("instructions");
    std::string prev_id = req.get_string("previous_response_id");
    if (!prev_id.empty()) {
        StoredResponse prev;
        if (!get_response(prev_id, prev)) {
            status = 404;
            response = json_error("previous_response_id not found: " + prev_id);
            return;
        }
        gen.messages = prev.history;
        if (instructions.empty()) instructions = prev.instructions;
    }
    auto new_msgs = parse_responses_input(req.find("input"));
    if (new_msgs.empty() && gen.messages.empty()) {
        status = 400;
        response = json_error("input required");
        return;
    }
    for (auto& m : new_msgs) gen.messages.push_back(std::move(m));
    gen.system_prompt = instructions;
    gen.sampling = parse_sampling(req, opts_, opts_.default_max_tokens);
    gen.chat_opts = parse_chat_options(req, opts_, false, true);

    auto result = engine_.generate(gen);
    const bool parse_tools = !gen.chat_opts.tools.empty() && gen.chat_opts.tool_choice != "none";
    auto parsed = runtime::parse_qwen4_output(result.text, gen.chat_opts.enable_thinking, parse_tools);

    std::string resp_id = make_id("resp");
    Json output = Json::array();
    if (!parsed.reasoning_content.empty()) {
        Json item = Json::object();
        item["id"] = make_id("rs");
        item["type"] = "reasoning";
        item["status"] = "completed";
        Json summary = Json::array();
        Json sp = Json::object();
        sp["type"] = "summary_text";
        sp["text"] = parsed.reasoning_content;
        summary.push_back(sp);
        item["summary"] = summary;
        output.push_back(item);
    }
    if (!parsed.content.empty() || parsed.tool_calls.empty()) {
        Json item = Json::object();
        item["id"] = make_id("msg");
        item["type"] = "message";
        item["status"] = "completed";
        item["role"] = "assistant";
        Json content = Json::array();
        Json part = Json::object();
        part["type"] = "output_text";
        part["text"] = parsed.content;
        content.push_back(part);
        item["content"] = content;
        output.push_back(item);
    }
    for (const auto& tc : parsed.tool_calls) {
        Json item = Json::object();
        item["id"] = make_id("fc");
        item["type"] = "function_call";
        item["status"] = "completed";
        item["call_id"] = tc.id;
        item["name"] = tc.name;
        item["arguments"] = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
        output.push_back(item);
    }

    Json resp = Json::object();
    resp["id"] = resp_id;
    resp["object"] = "response";
    resp["created_at"] = static_cast<double>(unix_now());
    resp["status"] = "completed";
    resp["model"] = opts_.model_name;
    resp["output"] = output;
    Json usage = Json::object();
    usage["input_tokens"] = result.prompt_tokens;
    usage["output_tokens"] = result.completion_tokens;
    usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
    resp["usage"] = usage;
    response = resp.dump();

    if (req.get_bool("store", true)) {
        StoredResponse sr;
        sr.id = resp_id;
        sr.json_body = response;
        sr.history = gen.messages;
        runtime::ChatMessage am;
        am.role = "assistant";
        am.reasoning_content = parsed.reasoning_content;
        am.content = parsed.content;
        am.tool_calls = parsed.tool_calls;
        sr.history.push_back(std::move(am));
        sr.instructions = instructions;
        store_response(std::move(sr));
    }
}

void HttpServer::handle_completions(const std::string& body,
                                    std::string& response, bool& is_sse, int& status) {
    status = 200;
    is_sse = false;
    Json req;
    try {
        req = Json::parse(body);
    } catch (const std::exception& e) {
        status = 400;
        response = json_error(std::string("invalid json: ") + e.what());
        return;
    }
    const Json* prompt_j = req.find("prompt");
    if (!prompt_j || !prompt_j->is_string()) {
        status = 400;
        response = json_error("prompt string required");
        return;
    }
    auto params = parse_sampling(req, opts_, opts_.default_max_tokens);
    auto result = engine_.complete(prompt_j->as_string(), params);

    Json resp = Json::object();
    resp["id"] = make_id("cmpl");
    resp["object"] = "text_completion";
    resp["created"] = static_cast<double>(unix_now());
    resp["model"] = opts_.model_name;
    Json choice = Json::object();
    choice["index"] = 0;
    choice["text"] = result.text;
    choice["finish_reason"] = result.finish_reason;
    Json choices = Json::array();
    choices.push_back(choice);
    resp["choices"] = choices;
    Json usage = Json::object();
    usage["prompt_tokens"] = result.prompt_tokens;
    usage["completion_tokens"] = result.completion_tokens;
    usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
    resp["usage"] = usage;
    response = resp.dump();
}

void HttpServer::handle_models(std::string& response) {
    Json models = Json::object();
    models["object"] = "list";
    Json data = Json::array();
    Json m = Json::object();
    m["id"] = opts_.model_name;
    m["object"] = "model";
    m["owned_by"] = "aerinfer-ascend";
    m["max_model_len"] = engine_.options().max_seq_len;
    m["kv_dtype"] = engine_.active_kv_dtype();
    m["spec_k"] = engine_.options().spec_tokens;
    m["slots"] = engine_.active_slots();
    data.push_back(m);
    models["data"] = data;
    response = models.dump();
}

void HttpServer::handle_health(std::string& response) {
    Json h = Json::object();
    h["status"] = "ok";
    h["model"] = opts_.model_name;
    h["max_seq_len"] = engine_.options().max_seq_len;
    h["kv_dtype"] = engine_.active_kv_dtype();
    h["slots"] = engine_.active_slots();
    h["tp"] = engine_.active_world_size();
    h["spec_k"] = engine_.options().spec_tokens;
    response = h.dump();
}

}  // namespace proto::serve
