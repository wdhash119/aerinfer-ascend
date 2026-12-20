// proto/serve/http_server.h — HTTP API server (OpenAI + Anthropic).
#pragma once

#include "proto/runtime/engine.h"
#include "proto/common.h"

#include <string>
#include <memory>
#include <thread>
#include <atomic>

namespace proto::serve {

struct ServerOptions {
    std::string host = "0.0.0.0";
    int port = 8008;
    std::string model_name = "qwen4";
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
    std::thread thread_;

    void setup_routes();
    void handle_chat_completions(const std::string& body,
                                 std::string& response, bool& is_sse);
    void handle_messages(const std::string& body, std::string& response, bool& is_sse);
    void handle_models(std::string& response);
    void handle_health(std::string& response);
};

}  // namespace proto::serve
