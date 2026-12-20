// tools/vision_test.cpp — Standalone smoke & parity test for Qwen4VisionEncoder
// (Plan A: --vision-device cpu, Plan B: --vision-device ascend).
#include "proto/models/qwen4_vision.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace proto::models;

int main(int argc, char** argv) {
    std::string mmproj = "/root/llm/models/qwen4-35b-a3b-gguf/qwen4-vision-f16.bin";
    std::string image_path;
    std::string backend_str = "cpu";
    int dev_id = 0;
    int64_t max_pixels = 262144;
    bool compare = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--image") image_path = next();
        else if (a == "--vision-device") backend_str = next();
        else if (a == "--device-id") dev_id = std::atoi(next().c_str());
        else if (a == "--max-pixels") max_pixels = std::atoll(next().c_str());
        else if (a == "--compare") compare = true;
    }

    if (image_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --image <path.png|data:...> [--mmproj <bin>] [--vision-device cpu|ascend|auto] [--compare]\n";
        return 1;
    }

    try {
        if (compare) {
            VisionOptions vo_cpu;
            vo_cpu.model_path = mmproj;
            vo_cpu.backend = VisionBackend::Cpu;
            vo_cpu.max_pixels = max_pixels;
            Qwen4VisionEncoder enc_cpu(vo_cpu);
            auto out_cpu = enc_cpu.encode_image_source(image_path);

            VisionOptions vo_asc;
            vo_asc.model_path = mmproj;
            vo_asc.backend = VisionBackend::Ascend;
            vo_asc.device_id = dev_id;
            vo_asc.max_pixels = max_pixels;
            Qwen4VisionEncoder enc_asc(vo_asc);
            auto out_asc = enc_asc.encode_image_source(image_path);

            if (out_cpu.embeds.size() != out_asc.embeds.size()) {
                std::cerr << "size mismatch!\n";
                return 2;
            }
            double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < out_cpu.embeds.size(); ++i) {
                double a = out_cpu.embeds[i], b = out_asc.embeds[i];
                max_abs = std::max(max_abs, std::abs(a - b));
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            std::printf("grid=%dx%d tokens=%d\n", out_cpu.grid_h, out_cpu.grid_w, out_cpu.num_tokens);
            std::printf("CPU   : prep=%.1f ms  enc=%.1f ms\n", out_cpu.preprocess_ms, out_cpu.encode_ms);
            std::printf("Ascend: prep=%.1f ms  enc=%.1f ms\n", out_asc.preprocess_ms, out_asc.encode_ms);
            std::printf("Parity: max_abs=%.6f  cosine=%.6f\n", max_abs, cos_sim);
            return (cos_sim > 0.99) ? 0 : 3;
        }

        VisionOptions vo;
        vo.model_path = mmproj;
        vo.backend = parse_vision_backend(backend_str);
        vo.device_id = dev_id;
        vo.max_pixels = max_pixels;
        Qwen4VisionEncoder enc(vo);
        auto out = enc.encode_image_source(image_path);

        double sum = 0.0, sum2 = 0.0, mx = -1e30;
        for (float v : out.embeds) {
            sum += v;
            sum2 += static_cast<double>(v) * v;
            if (std::abs(v) > mx) mx = std::abs(v);
        }
        double mean = sum / out.embeds.size();
        double rms = std::sqrt(sum2 / out.embeds.size());
        std::printf("backend=%s grid=%dx%d tokens=%d prep=%.1fms enc=%.1fms mean=%.5f rms=%.5f maxabs=%.5f\n",
                    vision_backend_name(enc.active_backend()),
                    out.grid_h, out.grid_w, out.num_tokens,
                    out.preprocess_ms, out.encode_ms, mean, rms, mx);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
