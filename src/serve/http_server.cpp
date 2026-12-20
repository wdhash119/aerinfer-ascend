// proto/serve/http_server.cpp — OpenAI + Anthropic API over cpp-httplib with live SSE streaming.
#include "proto/serve/http_server.h"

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

// Parse an OpenAI-style messages array into ChatMessages.
std::vector<runtime::ChatMessage> parse_openai_messages(const Json& messages) {
    std::vector<runtime::ChatMessage> out;
    if (!messages.is_array()) return out;
    for (const auto& m : messages.as_array()) {
        runtime::ChatMessage msg;
        msg.role = m.get_string("role", "user");
        const Json* content = m.find("content");
        if (content) {
            if (content->is_string()) {
                msg.content = content->as_string();
            } else if (content->is_array()) {
                for (const auto& part : content->as_array()) {
                    if (part.is_string()) {
                        msg.content += part.as_string();
                    } else if (part.is_object() && part.get_string("type") == "text") {
                        msg.content += part.get_string("text");
                    }
                }
            }
        }
        out.push_back(std::move(msg));
    }
    return out;
}

// Parse Anthropic-style messages (content blocks).
std::vector<runtime::ChatMessage> parse_anthropic_messages(const Json& messages) {
    std::vector<runtime::ChatMessage> out;
    if (!messages.is_array()) return out;
    for (const auto& m : messages.as_array()) {
        runtime::ChatMessage msg;
        msg.role = m.get_string("role", "user");
        const Json* content = m.find("content");
        if (content) {
            if (content->is_string()) {
                msg.content = content->as_string();
            } else if (content->is_array()) {
                for (const auto& block : content->as_array()) {
                    if (block.is_object()) {
                        std::string type = block.get_string("type");
                        if (type == "text") {
                            msg.content += block.get_string("text");
                        }
                    } else if (block.is_string()) {
                        msg.content += block.as_string();
                    }
                }
            }
        }
        out.push_back(std::move(msg));
    }
    return out;
}

runtime::SamplingParams parse_sampling(const Json& body, int default_max) {
    runtime::SamplingParams p;
    if (body.contains("temperature")) p.temperature = static_cast<float>(body.get_number("temperature", 0.7));
    if (body.contains("top_p")) p.top_p = static_cast<float>(body.get_number("top_p", 0.9));
    if (body.contains("top_k")) p.top_k = body.get_int("top_k", 40);
    if (body.contains("max_tokens")) p.max_tokens = body.get_int("max_tokens", default_max);
    if (body.contains("max_completion_tokens")) p.max_tokens = body.get_int("max_completion_tokens", default_max);
    if (body.contains("repeat_penalty")) p.repeat_penalty = static_cast<float>(body.get_number("repeat_penalty", 1.0));
    if (body.contains("seed")) p.seed = body.get_int("seed", -1);
    return p;
}

std::string json_error(const std::string& message, int code = 400) {
    (void)code;
    Json err = Json::object();
    Json e = Json::object();
    e["message"] = message;
    e["type"] = "invalid_request_error";
    err["error"] = e;
    return err.dump();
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

    // Pop next chunk (blocking until available or finished). Returns false when
    // stream is done or aborted.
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

}  // namespace

HttpServer::HttpServer(runtime::Engine& engine, const ServerOptions& opts)
    : engine_(engine), opts_(opts) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::run() {
    httplib::Server svr;
    setup_routes();
    running_ = true;

    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        (void)this;
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        Json models = Json::object();
        models["object"] = "list";
        Json data = Json::array();
        Json m = Json::object();
        m["id"] = opts_.model_name;
        m["object"] = "model";
        m["owned_by"] = "ascendllm";
        data.push_back(m);
        models["data"] = data;
        res.set_content(models.dump(), "application/json");
    });

    // OpenAI /v1/chat/completions
    svr.Post("/v1/chat/completions",
             [this](const httplib::Request& req, httplib::Response& res) {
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
            handle_chat_completions(req.body, response, is_sse);
            res.set_content(response, "application/json");
            return;
        }

        auto gen = std::make_shared<runtime::GenerateRequest>();
        gen->messages = std::move(messages);
        gen->sampling = parse_sampling(body, 512);

        const std::string id = make_id("chatcmpl");
        const long long created = std::chrono::duration_cast<std::chrono::seconds>(
                                      std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string model_name = opts_.model_name;

        auto st = std::make_shared<SseStream>();
        auto emit_json = [st](const std::string& data) {
            st->push("data: " + data + "\n\n");
        };

        // Emit initial role chunk immediately.
        {
            Json chunk = Json::object();
            chunk["id"] = id;
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<double>(created);
            chunk["model"] = model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            Json delta = Json::object();
            delta["role"] = "assistant";
            choice["delta"] = delta;
            Json choices = Json::array();
            choices.push_back(choice);
            chunk["choices"] = choices;
            emit_json(chunk.dump());
        }

        st->worker = std::thread([this, st, gen, id, created, model_name, emit_json]() {
            try {
                gen->should_abort = [st]() {
                    return st->closed.load(std::memory_order_relaxed);
                };
                gen->on_token = [id, created, model_name, emit_json](const std::string& token) {
                    Json chunk = Json::object();
                    chunk["id"] = id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = static_cast<double>(created);
                    chunk["model"] = model_name;
                    Json choice = Json::object();
                    choice["index"] = 0;
                    Json delta = Json::object();
                    delta["content"] = token;
                    choice["delta"] = delta;
                    Json choices = Json::array();
                    choices.push_back(choice);
                    chunk["choices"] = choices;
                    emit_json(chunk.dump());
                };
                auto result = engine_.generate(*gen);
                if (!st->closed.load(std::memory_order_relaxed)) {
                    Json chunk = Json::object();
                    chunk["id"] = id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = static_cast<double>(created);
                    chunk["model"] = model_name;
                    Json choice = Json::object();
                    choice["index"] = 0;
                    choice["delta"] = Json::object();
                    choice["finish_reason"] = result.finish_reason;
                    Json choices = Json::array();
                    choices.push_back(choice);
                    chunk["choices"] = choices;
                    emit_json(chunk.dump());
                    emit_json("[DONE]");
                }
            } catch (const std::exception& e) {
                LOG_ERROR(std::string("openai sse worker error: ") + e.what());
            }
            st->finish();
        });

        attach_sse_provider(res, st);
    });

    // Anthropic /v1/messages
    svr.Post("/v1/messages",
             [this](const httplib::Request& req, httplib::Response& res) {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json_error(std::string("invalid json: ") + e.what()), "application/json");
            return;
        }
        auto messages = parse_anthropic_messages(body["messages"]);
        if (messages.empty()) {
            res.status = 400;
            res.set_content(json_error("messages required"), "application/json");
            return;
        }

        const bool stream = body.get_bool("stream", false);
        if (!stream) {
            std::string response;
            bool is_sse = false;
            handle_messages(req.body, response, is_sse);
            res.set_content(response, "application/json");
            return;
        }

        auto gen = std::make_shared<runtime::GenerateRequest>();
        gen->messages = std::move(messages);
        gen->sampling = parse_sampling(body, 1024);
        if (body.contains("system")) {
            const Json* sys = body.find("system");
            if (sys && sys->is_string()) gen->system_prompt = sys->as_string();
        }

        const std::string msg_id = make_id("msg");
        const std::string model_name = opts_.model_name;
        auto st = std::make_shared<SseStream>();
        auto emit_event = [st](const std::string& event, const Json& data) {
            st->push("event: " + event + "\ndata: " + data.dump() + "\n\n");
        };

        // message_start + content_block_start
        {
            Json msg = Json::object();
            msg["id"] = msg_id;
            msg["type"] = "message";
            msg["role"] = "assistant";
            msg["content"] = Json::array();
            msg["model"] = model_name;
            msg["stop_reason"] = Json();
            Json usage = Json::object();
            usage["input_tokens"] = 0;
            usage["output_tokens"] = 0;
            msg["usage"] = usage;
            Json data = Json::object();
            data["type"] = "message_start";
            data["message"] = msg;
            emit_event("message_start", data);
        }
        {
            Json block = Json::object();
            block["type"] = "text";
            block["text"] = "";
            Json data = Json::object();
            data["type"] = "content_block_start";
            data["index"] = 0;
            data["content_block"] = block;
            emit_event("content_block_start", data);
        }

        st->worker = std::thread([this, st, gen, emit_event]() {
            try {
                gen->should_abort = [st]() {
                    return st->closed.load(std::memory_order_relaxed);
                };
                gen->on_token = [emit_event](const std::string& token) {
                    Json delta = Json::object();
                    delta["type"] = "content_block_delta";
                    delta["index"] = 0;
                    Json text_delta = Json::object();
                    text_delta["type"] = "text_delta";
                    text_delta["text"] = token;
                    delta["delta"] = text_delta;
                    emit_event("content_block_delta", delta);
                };
                auto result = engine_.generate(*gen);
                if (!st->closed.load(std::memory_order_relaxed)) {
                    {
                        Json data = Json::object();
                        data["type"] = "content_block_stop";
                        data["index"] = 0;
                        emit_event("content_block_stop", data);
                    }
                    {
                        Json data = Json::object();
                        data["type"] = "message_delta";
                        data["delta"] = Json::object();
                        data["delta"]["stop_reason"] =
                            result.finish_reason == "length" ? "max_tokens" : "end_turn";
                        Json usage = Json::object();
                        usage["output_tokens"] = result.completion_tokens;
                        data["usage"] = usage;
                        emit_event("message_delta", data);
                    }
                    {
                        Json data = Json::object();
                        data["type"] = "message_stop";
                        emit_event("message_stop", data);
                    }
                }
            } catch (const std::exception& e) {
                LOG_ERROR(std::string("anthropic sse worker error: ") + e.what());
            }
            st->finish();
        });

        attach_sse_provider(res, st);
    });

    LOG_INFO("http server listening on " + opts_.host + ":" + std::to_string(opts_.port));
    svr.listen(opts_.host.c_str(), opts_.port);
    running_ = false;
}

void HttpServer::stop() {
    running_ = false;
}

void HttpServer::setup_routes() {
    // Routes are registered inline in run(); this is a hook for future use.
}

void HttpServer::handle_chat_completions(const std::string& body,
                                         std::string& response, bool& is_sse) {
    Json req;
    try {
        req = Json::parse(body);
    } catch (const std::exception& e) {
        response = json_error(std::string("invalid json: ") + e.what());
        return;
    }

    auto messages = parse_openai_messages(req["messages"]);
    if (messages.empty()) {
        response = json_error("messages required");
        return;
    }

    bool stream = req.get_bool("stream", false);
    is_sse = stream;

    runtime::GenerateRequest gen;
    gen.messages = std::move(messages);
    gen.sampling = parse_sampling(req, 512);

    if (stream) {
        std::ostringstream ss;
        std::string id = make_id("chatcmpl");
        long long created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();
        auto emit = [&](const std::string& data) { ss << "data: " << data << "\n\n"; };

        {
            Json chunk = Json::object();
            chunk["id"] = id;
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<double>(created);
            chunk["model"] = opts_.model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            Json delta = Json::object();
            delta["role"] = "assistant";
            choice["delta"] = delta;
            Json choices = Json::array();
            choices.push_back(choice);
            chunk["choices"] = choices;
            emit(chunk.dump());
        }

        gen.on_token = [&](const std::string& token) {
            Json chunk = Json::object();
            chunk["id"] = id;
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<double>(created);
            chunk["model"] = opts_.model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            Json delta = Json::object();
            delta["content"] = token;
            choice["delta"] = delta;
            Json choices = Json::array();
            choices.push_back(choice);
            chunk["choices"] = choices;
            emit(chunk.dump());
        };

        auto result = engine_.generate(gen);

        {
            Json chunk = Json::object();
            chunk["id"] = id;
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<double>(created);
            chunk["model"] = opts_.model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            choice["delta"] = Json::object();
            choice["finish_reason"] = result.finish_reason;
            Json choices = Json::array();
            choices.push_back(choice);
            chunk["choices"] = choices;
            emit(chunk.dump());
        }
        emit("[DONE]");
        response = ss.str();
    } else {
        auto result = engine_.generate(gen);
        Json resp = Json::object();
        resp["id"] = make_id("chatcmpl");
        resp["object"] = "chat.completion";
        resp["created"] = static_cast<double>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        resp["model"] = opts_.model_name;
        Json choice = Json::object();
        choice["index"] = 0;
        Json message = Json::object();
        message["role"] = "assistant";
        message["content"] = result.text;
        choice["message"] = message;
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
}

void HttpServer::handle_messages(const std::string& body, std::string& response,
                                 bool& is_sse) {
    Json req;
    try {
        req = Json::parse(body);
    } catch (const std::exception& e) {
        response = json_error(std::string("invalid json: ") + e.what());
        return;
    }

    auto messages = parse_anthropic_messages(req["messages"]);
    if (messages.empty()) {
        response = json_error("messages required");
        return;
    }

    bool stream = req.get_bool("stream", false);
    is_sse = stream;

    runtime::GenerateRequest gen;
    gen.messages = std::move(messages);
    gen.sampling = parse_sampling(req, 1024);
    if (req.contains("system")) {
        const Json* sys = req.find("system");
        if (sys && sys->is_string()) gen.system_prompt = sys->as_string();
    }

    std::string msg_id = make_id("msg");

    if (stream) {
        std::ostringstream ss;
        auto emit_event = [&](const std::string& event, const Json& data) {
            ss << "event: " << event << "\n";
            ss << "data: " << data.dump() << "\n\n";
        };
        {
            Json msg = Json::object();
            msg["id"] = msg_id;
            msg["type"] = "message";
            msg["role"] = "assistant";
            msg["content"] = Json::array();
            msg["model"] = opts_.model_name;
            msg["stop_reason"] = Json();
            Json usage = Json::object();
            usage["input_tokens"] = 0;
            usage["output_tokens"] = 0;
            msg["usage"] = usage;
            Json data = Json::object();
            data["type"] = "message_start";
            data["message"] = msg;
            emit_event("message_start", data);
        }
        {
            Json block = Json::object();
            block["type"] = "text";
            block["text"] = "";
            Json data = Json::object();
            data["type"] = "content_block_start";
            data["index"] = 0;
            data["content_block"] = block;
            emit_event("content_block_start", data);
        }
        gen.on_token = [&](const std::string& token) {
            Json delta = Json::object();
            delta["type"] = "content_block_delta";
            delta["index"] = 0;
            Json text_delta = Json::object();
            text_delta["type"] = "text_delta";
            text_delta["text"] = token;
            delta["delta"] = text_delta;
            emit_event("content_block_delta", delta);
        };
        auto result = engine_.generate(gen);
        {
            Json data = Json::object();
            data["type"] = "content_block_stop";
            data["index"] = 0;
            emit_event("content_block_stop", data);
        }
        {
            Json data = Json::object();
            data["type"] = "message_delta";
            data["delta"] = Json::object();
            data["delta"]["stop_reason"] = result.finish_reason == "length" ? "max_tokens" : "end_turn";
            Json usage = Json::object();
            usage["output_tokens"] = result.completion_tokens;
            data["usage"] = usage;
            emit_event("message_delta", data);
        }
        {
            Json data = Json::object();
            data["type"] = "message_stop";
            emit_event("message_stop", data);
        }
        response = ss.str();
    } else {
        auto result = engine_.generate(gen);
        Json resp = Json::object();
        resp["id"] = msg_id;
        resp["type"] = "message";
        resp["role"] = "assistant";
        Json content = Json::array();
        Json block = Json::object();
        block["type"] = "text";
        block["text"] = result.text;
        content.push_back(block);
        resp["content"] = content;
        resp["model"] = opts_.model_name;
        resp["stop_reason"] = result.finish_reason == "length" ? "max_tokens" : "end_turn";
        Json usage = Json::object();
        usage["input_tokens"] = result.prompt_tokens;
        usage["output_tokens"] = result.completion_tokens;
        resp["usage"] = usage;
        response = resp.dump();
    }
}

void HttpServer::handle_models(std::string& response) {
    Json models = Json::object();
    models["object"] = "list";
    Json data = Json::array();
    Json m = Json::object();
    m["id"] = opts_.model_name;
    m["object"] = "model";
    data.push_back(m);
    models["data"] = data;
    response = models.dump();
}

void HttpServer::handle_health(std::string& response) {
    response = "{\"status\":\"ok\"}";
}

}  // namespace proto::serve
