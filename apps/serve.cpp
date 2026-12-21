// apps/serve.cpp — aerinfer-serve entry point.
#include "proto/common.h"
#include "proto/runtime/engine.h"
#include "proto/runtime/kv_cache.h"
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
        "Model & Server:\n"
        "  --model <path>         GGUF model file (required)\n"
        "  --host <addr>          bind address (default 0.0.0.0)\n"
        "  --port <n>             bind port (default 8008)\n"
        "  --model-name <s>       model name reported by the API (default qwen4)\n"
        "  --api-key <s>          require Bearer / x-api-key auth when set\n"
        "  --no-cors              disable permissive CORS headers\n"
        "  --log-level <n>        0=debug 1=info 2=warn 3=error (default 1)\n"
        "\n"
        "Engine & Memory:\n"
        "  --device <name>        cpu | ascend (default cpu)\n"
        "  --device-id <n>        NPU device id (default 0)\n"
        "  --tp <0|1|2>           tensor parallel world size (0=auto, default env)\n"
        "  --aclgraph <0|1>       enable/disable ACLGraph capture (default env)\n"
        "  --max-seq <n>          max sequence length (alias --ctx-size, default 4096)\n"
        "  --slots <n>            concurrent scheduler slots (default 8; env PROTO_SLOTS)\n"
        "  --kv-dtype <fmt>       fp16 | int8 | rk8v4 | sk4v4 | sk4v2 | sk2v2 (default fp16)\n"
        "  --ple-backend <mode>   auto | ram | ssd (PLE table placement, default auto)\n"
        "  --spec-k <n>           MTP speculative draft tokens 0..3 (device default 1; 0=off)\n"
        "\n"
        "Default Generation & Reasoning:\n"
        "  --max-tokens <n>       default max completion tokens (default 512)\n"
        "  --temperature <f>      default temperature (default 0.7)\n"
        "  --top-p <f>            default top_p (default 0.9)\n"
        "  --top-k <n>            default top_k (default 40)\n"
        "  --min-p <f>            default min_p (default 0.0)\n"
        "  --repeat-penalty <f>   default repeat_penalty (default 1.0)\n"
        "  --enable-thinking <0|1> default Qwen4 <think> mode (default 1)\n"
        "  --reasoning-effort <s> off | low | high | xhigh (default high)\n"
        "\n"
        "Vision (Multimodal):\n"
        "  --mmproj <path>        vision weights file qwen4-vision-f16.bin (alias --vision-model)\n"
        "  --vision-device <name> cpu | ascend | auto | none (default cpu)\n"
        "  --vision-device-id <n> Ascend device id for --vision-device ascend (default 0)\n"
        "  --vision-max-pixels <n> max resized image pixels (default 1048576)\n"
        "  --help                 show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string host = "0.0.0.0";
    int port = 8008;
    std::string device = "cpu";
    int device_id = 0;
    int tp = -1;
    int aclgraph = -1;
    int max_seq = 4096;
    int spec_k = -1;
    int slots = 0;
    std::string kv_dtype;
    std::string ple_backend;
    std::string model_name = "qwen4";
    std::string api_key;
    bool cors = true;
    int log_level = 1;
    std::string vision_model_path;
    std::string vision_device = "cpu";
    int vision_device_id = 0;
    int64_t vision_max_pixels = 1048576;

    serve::ServerOptions sopts;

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
        else if (arg == "--tp") tp = std::atoi(next("--tp").c_str());
        else if (arg == "--aclgraph") aclgraph = std::atoi(next("--aclgraph").c_str());
        else if (arg == "--max-seq" || arg == "--ctx-size") max_seq = std::atoi(next(arg.c_str()).c_str());
        else if (arg == "--spec-k") spec_k = std::atoi(next("--spec-k").c_str());
        else if (arg == "--slots") slots = std::atoi(next("--slots").c_str());
        else if (arg == "--kv-dtype") kv_dtype = next("--kv-dtype");
        else if (arg == "--ple-backend") ple_backend = next("--ple-backend");
        else if (arg == "--model-name") model_name = next("--model-name");
        else if (arg == "--api-key") api_key = next("--api-key");
        else if (arg == "--no-cors") cors = false;
        else if (arg == "--max-tokens") sopts.default_max_tokens = std::atoi(next("--max-tokens").c_str());
        else if (arg == "--temperature") sopts.default_temperature = std::stof(next("--temperature"));
        else if (arg == "--top-p") sopts.default_top_p = std::stof(next("--top-p"));
        else if (arg == "--top-k") sopts.default_top_k = std::atoi(next("--top-k").c_str());
        else if (arg == "--min-p") sopts.default_min_p = std::stof(next("--min-p"));
        else if (arg == "--repeat-penalty") sopts.default_repeat_penalty = std::stof(next("--repeat-penalty"));
        else if (arg == "--enable-thinking") sopts.default_enable_thinking = (std::atoi(next("--enable-thinking").c_str()) != 0);
        else if (arg == "--reasoning-effort") sopts.default_reasoning_effort = next("--reasoning-effort");
        else if (arg == "--mmproj" || arg == "--vision-model") vision_model_path = next(arg.c_str());
        else if (arg == "--vision-device") vision_device = next("--vision-device");
        else if (arg == "--vision-device-id") vision_device_id = std::atoi(next("--vision-device-id").c_str());
        else if (arg == "--vision-max-pixels") vision_max_pixels = std::atoll(next("--vision-max-pixels").c_str());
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

    // Validate kv_dtype early before spending time loading model weights.
    if (!kv_dtype.empty()) {
        try {
            auto dt = runtime::parse_kv_dtype(kv_dtype);
            kv_dtype = runtime::kv_dtype_name(dt);
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }

    if (!ple_backend.empty() &&
        ple_backend != "auto" && ple_backend != "ram" && ple_backend != "ssd") {
        std::cerr << "error: --ple-backend must be auto, ram, or ssd (got: "
                  << ple_backend << ")\n";
        return 1;
    }

    log_set_level(static_cast<LogLevel>(log_level));

    try {
        runtime::EngineOptions opts;
        opts.model_path = model_path;
        opts.device = device;
        opts.device_id = device_id;
        opts.max_seq_len = max_seq;
        opts.tp = tp;
        opts.aclgraph = aclgraph;
        opts.kv_dtype = kv_dtype;
        opts.ple_backend = ple_backend;
        if (spec_k >= 0) {
            if (spec_k > 3) spec_k = 3;
            opts.spec_tokens = spec_k;
            opts.spec_explicit = true;
        }
        opts.slots = slots;
        opts.vision_model_path = vision_model_path;
        opts.vision_device = vision_device;
        opts.vision_device_id = vision_device_id;
        opts.vision_max_pixels = vision_max_pixels;

        runtime::Engine engine(opts);

        sopts.host = host;
        sopts.port = port;
        sopts.model_name = model_name;
        sopts.api_key = api_key;
        sopts.cors = cors;

        serve::HttpServer server(engine, sopts);
        server.run();
    } catch (const std::exception& e) {
        LOG_ERROR(std::string("fatal: ") + e.what());
        return 1;
    }
    return 0;
}
