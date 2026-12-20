// tools/engine_feat_test.cpp — unit tests for output_parser, chat_template, sampling, and KV codecs.
#include "proto/runtime/chat_template.h"
#include "proto/runtime/kv_cache.h"
#include "proto/runtime/output_parser.h"
#include "proto/runtime/sampling.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace proto;
using namespace proto::runtime;

namespace {

float cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

void test_output_parser() {
    // 1. Standard thinking + content + Qwen4 XML tool call
    std::string raw =
        "Let me check the weather.\n</think>\nSure, calling tool.\n"
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nSingapore\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "<parameter=metric>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>";
    auto p = parse_qwen4_output(raw, true, true);
    assert(p.reasoning_content == "Let me check the weather.");
    assert(p.content == "Sure, calling tool.");
    assert(p.tool_calls.size() == 1);
    assert(p.tool_calls[0].name == "get_weather");
    Json args = Json::parse(p.tool_calls[0].arguments_json);
    assert(args.get_string("city") == "Singapore");
    assert(args.get_int("days") == 3);
    assert(args.get_bool("metric") == true);

    // 2. JSON fallback tool call
    std::string raw_json =
        "ok</think><tool_call>{\"name\":\"ping\",\"arguments\":{\"host\":\"1.1.1.1\"}}</tool_call>";
    auto pj = parse_qwen4_output(raw_json, true, true);
    assert(pj.tool_calls.size() == 1);
    assert(pj.tool_calls[0].name == "ping");

    // 3. Effort off (not started in thinking)
    auto po = parse_qwen4_output("Hello world!", false, true);
    assert(po.reasoning_content.empty());
    assert(po.content == "Hello world!");
    assert(po.tool_calls.empty());

    // 4. Streaming parser fed 2 bytes at a time (partial tag holdback)
    std::string s_think, s_content;
    std::vector<ToolCall> s_tools;
    StreamingOutputParser sp(true, true, [&](const StreamingOutputParser::Event& ev) {
        if (ev.kind == StreamingOutputParser::EventKind::ThinkingDelta) s_think += ev.text;
        else if (ev.kind == StreamingOutputParser::EventKind::ContentDelta) s_content += ev.text;
        else s_tools.push_back(ev.tool_call);
    });
    for (size_t i = 0; i < raw.size(); i += 2) {
        sp.feed(raw.substr(i, std::min<size_t>(2, raw.size() - i)));
    }
    sp.flush();
    assert(trim(s_think) == "Let me check the weather.");
    assert(trim(s_content) == "Sure, calling tool.");
    assert(s_content.find("<tool_call>") == std::string::npos);
    assert(s_content.find("</think>") == std::string::npos);
    assert(s_tools.size() == 1);
    assert(s_tools[0].name == "get_weather");
    std::cout << "[PASS] output_parser\n";
}

void test_chat_template() {
    ChatOptions co;
    co.enable_thinking = true;
    co.reasoning_effort = "low";
    ToolDef td;
    td.name = "get_weather";
    td.description = "Get weather";
    td.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}}})";
    co.tools.push_back(td);

    std::vector<ChatMessage> msgs;
    ChatMessage u; u.role = "user"; u.content = "Weather in SG?";
    msgs.push_back(u);
    std::string rendered = render_qwen4_chat_ex(msgs, co, true, "Be concise.");
    assert(rendered.find("Reasoning effort is set to low.") != std::string::npos);
    assert(rendered.find("<tools>") != std::string::npos);
    assert(rendered.find("get_weather") != std::string::npos);
    assert(rendered.find("<|im_start|>assistant\n<think>") != std::string::npos);

    ChatOptions off;
    off.enable_thinking = false;
    std::string rendered_off = render_qwen4_chat_ex(msgs, off, true);
    assert(rendered_off.find("Reasoning effort is set to off.") != std::string::npos);
    assert(rendered_off.find("<|im_start|>assistant\n<think></think>") != std::string::npos);
    std::cout << "[PASS] chat_template\n";
}

void test_sampling() {
    SamplingParams p;
    p.temperature = 0.0f;
    assert(p.is_pure_greedy());
    p.presence_penalty = 0.5f;
    assert(!p.is_pure_greedy());

    std::mt19937 rng(42);
    Sampler s(rng);
    std::vector<float> logits = {1.0f, 5.0f, 4.8f, 0.5f};
    p.temperature = 0.0f;
    p.presence_penalty = 2.0f;
    p.frequency_penalty = 0.0f;
    p.repeat_penalty = 1.0f;
    // Token 1 appeared before -> penalized 5.0 - 2.0 = 3.0 < 4.8 (token 2)
    int pick = s.sample(logits, {1}, p);
    assert(pick == 2);
    (void)pick;

    std::string matched;
    size_t pos = find_stop_string("hello END world", {"STOP", "END"}, &matched);
    assert(pos == 6 && matched == "END");
    (void)pos;
    assert(stop_string_holdback("hello EN", {"END"}) == 2);
    std::cout << "[PASS] sampling\n";
}

void test_kv_codecs() {
    assert(parse_kv_dtype("int8") == KvDtype::INT8);
    assert(parse_kv_dtype("rk8v4") == KvDtype::RK8V4);
    assert(parse_kv_dtype("sealkv") == KvDtype::SK4V4);
    assert(parse_kv_dtype("sk4v2") == KvDtype::SK4V2);
    assert(parse_kv_dtype("sk2v2") == KvDtype::SK2V2);

    constexpr uint32_t D = 256;
    assert(kv_bytes_per_token_kv_head(KvDtype::FP16, D) == 1024u);
    assert(kv_bytes_per_token_kv_head(KvDtype::INT8, D) == 516u);
    assert(kv_bytes_per_token_kv_head(KvDtype::SK4V4, D) == 278u);
    assert(kv_bytes_per_token_kv_head(KvDtype::SK4V2, D) == 214u);
    assert(kv_bytes_per_token_kv_head(KvDtype::SK2V2, D) == 150u);

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> k(D), v(D);
    for (uint32_t i = 0; i < D; ++i) { k[i] = nd(rng); v[i] = nd(rng); }

    // FWHT involution
    std::vector<float> w = k;
    fwht_inplace(w.data(), D);
    fwht_inplace(w.data(), D);
    assert(cosine_sim(k.data(), w.data(), D) > 0.999999f);

    // INT8
    auto qi8 = quant_row_i8(k.data(), D);
    std::vector<float> k_dec(D);
    dequant_row_i8(qi8, k_dec.data());
    float c_i8 = cosine_sim(k.data(), k_dec.data(), D);
    assert(c_i8 > 0.9999f);

    // RK8V4
    auto rk = quant_rk8v4_row(k.data(), v.data(), D);
    std::vector<float> rk_k(D), rk_v(D);
    dequant_rk8v4_row(rk, rk_k.data(), rk_v.data(), D);
    float c_rk_k = cosine_sim(k.data(), rk_k.data(), D);
    float c_rk_v = cosine_sim(v.data(), rk_v.data(), D);
    assert(c_rk_k > 0.999f && c_rk_v > 0.99f);

    // SealKV 64-row page (with shared mean across blocks + Gaussian residual)
    constexpr uint32_t R = 64;
    std::vector<float> base(D), rows(R * D), out4(R * D), out2(R * D);
    for (uint32_t d = 0; d < D; ++d) base[d] = nd(rng) * 2.0f;
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t d = 0; d < D; ++d) rows[r * D + d] = base[d] + nd(rng) * 0.3f;
    }
    auto p4 = seal_kv_page(rows.data(), D, 4);
    unseal_kv_page(p4, out4.data());
    float c_s4 = cosine_sim(rows.data(), out4.data(), R * D);
    assert(c_s4 > 0.99f);

    auto p2 = seal_kv_page(rows.data(), D, 2);
    unseal_kv_page(p2, out2.data());
    float c_s2 = cosine_sim(rows.data(), out2.data(), R * D);
    assert(c_s2 > 0.97f);

    std::cout << "[PASS] kv_codecs"
              << " int8_cos=" << c_i8
              << " rk8v4_k=" << c_rk_k << " rk8v4_v=" << c_rk_v
              << " sk4_cos=" << c_s4 << " sk2_cos=" << c_s2 << "\n";
}

void test_json_whitespace() {
    auto j = proto::Json::parse(R"({"msg": "Say hello briefly.\tLine 2", "sp": "   "})");
    if (j.get_string("msg") != "Say hello briefly.\tLine 2" || j.get_string("sp") != "   ") {
        std::cerr << "[FAIL] json_whitespace: got '" << j.get_string("msg") << "'\n";
        std::exit(1);
    }
    std::cout << "[PASS] json_whitespace\n";
}

}  // namespace

int main() {
    test_json_whitespace();
    test_output_parser();
    test_chat_template();
    test_sampling();
    test_kv_codecs();
    std::cout << "ALL ENGINE FEATURE TESTS OK\n";
    return 0;
}
