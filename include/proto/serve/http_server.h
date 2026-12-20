// proto/serve/http_server.h — HTTP API server (OpenAI Chat + Responses, Anthropic Messages).
#pragma once

#include "proto/runtime/engine.h"
#include "proto/common.h"

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace proto::serve {

struct ServerOptions {
    std::string host = "0.0.0.0";
    int port = 8008;
    std::string model_name = "qwen4";
    std::string api_key;                  // empty = no auth required
    bool cors = true;
    int default_max_tokens = 512;
    float default_temperature = 0.7f;
    float default_top_p = 0.9f;
    int default_top_k = 40;
    float default_min_p = 0.0f;
    float default_repeat_penalty = 1.0f;
    bool default_enable_thinking = true;
    std::string default_reasoning_effort = "high";  // off | low | high | xhigh
};

struct StoredResponse {
    std::string id;
    std::string json_body;
    std::vector<runtime::ChatMessage> history;
    std::string instructions;
};

class HttpServer {
public:
    HttpServer(runtime::Engine& engine, const ServerOptions& opts);
    ~HttpServer();

    // Start serving (blocking).
    void run();
    // Request stop from another thread.
    void stop();

private:
    runtime::Engine& engine_;
    ServerOptions opts_;
    std::atomic<bool> running_{false};

    // Bounded in-memory store for OpenAI /v1/responses (supports previous_response_id).
    static constexpr size_t kMaxStoredResponses = 256;
    std::mutex resp_mu_;
    std::unordered_map<std::string, StoredResponse> resp_store_;
    std::deque<std::string> resp_order_;

    void store_response(StoredResponse rec);
    bool get_response(const std::string& id, StoredResponse& out);
    bool delete_response(const std::string& id);

    void setup_routes();
    void handle_chat_completions(const std::string& body,
                                 std::string& response, bool& is_sse, int& status);
    void handle_messages(const std::string& body,
                         std::string& response, bool& is_sse, int& status);
    void handle_responses(const std::string& body,
                          std::string& response, bool& is_sse, int& status);
    void handle_completions(const std::string& body,
                            std::string& response, bool& is_sse, int& status);
    void handle_models(std::string& response);
    void handle_health(std::string& response);
};

}  // namespace proto::serve
