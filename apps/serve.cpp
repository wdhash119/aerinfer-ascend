// apps/serve.cpp — proto-serve entry point.
#include "proto/common.h"
#include "proto/runtime/engine.h"
#include "proto/serve/http_server.h"

#include <cstdlib>
#include <iostream>
#include <string>

using namespace proto;

namespace {

void usage(const char* argv0) {
    std::cerr <<
        "Usage: " << argv0 << " --model <path.gguf> [options]\n"
        "\n"
        "Options:\n"
        "  --model <path>     GGUF model file (required)\n"
        "  --host <addr>      bind address (default 0.0.0.0)\n"
        "  --port <n>         bind port (default 8008)\n"
        "  --device <name>    cpu | ascend (default cpu)\n"
        "  --device-id <n>    NPU device id (default 0)\n"
        "  --max-seq <n>      max sequence length (default 4096)\n"
        "  --spec-k <n>       MTP speculative draft tokens 0..3 (device default 1; 0 = off; greedy only)\n"
        "  --slots <n>        concurrent scheduler slots (default 8; env PROTO_SLOTS)\n"
        "  --model-name <s>   model name reported by the API (default qwen4)\n"
        "  --log-level <n>    0=debug 1=info 2=warn 3=error (default 1)\n"
        "  --help             show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string host = "0.0.0.0";
    int port = 8008;
    std::string device = "cpu";
    int device_id = 0;
    int max_seq = 4096;
    int spec_k = -1;  // <0 = not given (env PROTO_SPEC_K / engine default)
    int slots = 0;
    std::string model_name = "qwen4";
    int log_level = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--model") model_path = next("--model");
        else if (arg == "--host") host = next("--host");
        else if (arg == "--port") port = std::atoi(next("--port").c_str());
        else if (arg == "--device") device = next("--device");
        else if (arg == "--device-id") device_id = std::atoi(next("--device-id").c_str());
        else if (arg == "--max-seq") max_seq = std::atoi(next("--max-seq").c_str());
        else if (arg == "--spec-k") spec_k = std::atoi(next("--spec-k").c_str());
        else if (arg == "--slots") slots = std::atoi(next("--slots").c_str());
        else if (arg == "--model-name") model_name = next("--model-name");
        else if (arg == "--log-level") log_level = std::atoi(next("--log-level").c_str());
        else if (arg == "--help" || arg == "-h") { usage(argv[0]); return 0; }
        else {
            std::cerr << "unknown argument: " << arg << "\n";
            usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        std::cerr << "error: --model is required\n";
        usage(argv[0]);
        return 1;
    }

    log_set_level(static_cast<LogLevel>(log_level));

    try {
        runtime::EngineOptions opts;
        opts.model_path = model_path;
        opts.device = device;
        opts.device_id = device_id;
        opts.max_seq_len = max_seq;
        if (spec_k >= 0) {
            if (spec_k > 3) spec_k = 3;
            opts.spec_tokens = spec_k;
            opts.spec_explicit = true;  // --spec-k 0 explicitly disables MTP
        }
        opts.slots = slots;

        runtime::Engine engine(opts);

        serve::ServerOptions sopts;
        sopts.host = host;
        sopts.port = port;
        sopts.model_name = model_name;

        serve::HttpServer server(engine, sopts);
        server.run();
    } catch (const std::exception& e) {
        LOG_ERROR(std::string("fatal: ") + e.what());
        return 1;
    }
    return 0;
}
