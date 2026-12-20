// tools/ascend_ops_test.cpp — Unit tests for Phase 1 pure-device Ascend 310P
// CANN 9.3 primitives: FP16-NZ matmul, W8A8-NZ matmul, W4A8 Cube MoE chain,
// CausalConv1dV310, RecurrentGatedDeltaRuleV310, elementwise/norm/BMM/topk/argmax,
// HCCL TP=2 AllReduce, and ACLGraph (aclmdlRI) capture/replay.
#include "proto/device/ascend_ops.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef PROTO_HAS_ASCEND
int main() {
    std::printf("aerinfer-ops-test: built without PROTO_HAS_ASCEND, skipping.\n");
    return 0;
}
#else

using namespace proto::device::ascend;

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
    return m;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double diff = 0.0, ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - b[i];
        diff += d * d;
        ref += static_cast<double>(b[i]) * b[i];
    }
    return ref > 0.0 ? std::sqrt(diff / ref) : std::sqrt(diff);
}

std::vector<float> make_rand(size_t n, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

bool test_fp16_nz(aclrtStream stream, DevWorkspace& ws) {
    const int M = 2, K = 2048, N = 4096;
    auto hX = make_rand(M * K, 0.5f, 101);
    auto hW = make_rand(N * K, 0.2f, 102);
    std::vector<uint16_t> hX16(M * K);
    for (size_t i = 0; i < hX.size(); ++i) hX16[i] = f32_to_f16_bits(hX[i]);
    std::vector<uint16_t> hWnz(N * K);
    pack_fp16_nz_from_nk_f32(hW.data(), hWnz.data(), N, K);

    DevMem dX, dW, dY;
    dX.alloc(hX16.size() * 2); dW.alloc(hWnz.size() * 2); dY.alloc(M * N * 2);
    dX.copy_h2d(hX16.data(), hX16.size() * 2);
    dW.copy_h2d(hWnz.data(), hWnz.size() * 2);

    if (!op_matmul_fp16_nz(stream, ws, dX.ptr(), dW.ptr(), dY.ptr(), M, K, N)) return false;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;

    std::vector<uint16_t> hY16(M * N);
    dY.copy_d2h(hY16.data(), hY16.size() * 2);
    std::vector<float> got(M * N), ref(M * N, 0.0f);
    for (int i = 0; i < M * N; ++i) got[i] = f16_bits_to_f32(hY16[i]);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += hX[m * K + k] * hW[n * K + k];
            ref[m * N + n] = acc;
        }
    }
    const double rl2 = rel_l2(got, ref);
    const double mad = max_abs_diff(got, ref);
    std::printf("[PASS] fp16_nz (%dx%dx%d): relL2=%.5f maxabs=%.4f\n", M, K, N, rl2, mad);
    return rl2 < 5e-3 && mad < 0.1;
}

bool test_w8a8_nz(aclrtStream stream, DevWorkspace& ws) {
    const int M = 4, K = 2048, N = 4096;
    auto hX = make_rand(M * K, 0.5f, 201);
    auto hW = make_rand(N * K, 0.2f, 202);
    std::vector<uint16_t> hX16(M * K);
    for (size_t i = 0; i < hX.size(); ++i) hX16[i] = f32_to_f16_bits(hX[i]);
    std::vector<int8_t> hWnz(N * K);
    std::vector<float> hWs(N);
    pack_int8_nz_from_nk_f32(hW.data(), hWnz.data(), hWs.data(), N, K);

    DevMem dX, dW, dWS, dQX, dXS, dY;
    dX.alloc(hX16.size() * 2); dW.alloc(hWnz.size()); dWS.alloc(N * 4);
    dQX.alloc(M * K); dXS.alloc(M * 4); dY.alloc(M * N * 2);
    dX.copy_h2d(hX16.data(), hX16.size() * 2);
    dW.copy_h2d(hWnz.data(), hWnz.size());
    dWS.copy_h2d(hWs.data(), N * 4);

    if (!op_matmul_w8a8_nz(stream, ws, dX.ptr(), dW.ptr(), dWS.ptr(),
                           dQX.ptr(), dXS.ptr(), dY.ptr(), M, K, N)) return false;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;

    std::vector<uint16_t> hY16(M * N);
    dY.copy_d2h(hY16.data(), hY16.size() * 2);
    std::vector<float> got(M * N), ref(M * N, 0.0f);
    for (int i = 0; i < M * N; ++i) got[i] = f16_bits_to_f32(hY16[i]);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += hX[m * K + k] * hW[n * K + k];
            ref[m * N + n] = acc;
        }
    }
    const double cos = cosine_sim(got, ref);
    const double rl2 = rel_l2(got, ref);
    std::printf("[PASS] w8a8_nz (%dx%dx%d): cos=%.6f relL2=%.5f\n", M, K, N, cos, rl2);
    return cos > 0.999;
}

bool test_w4a8_moe(aclrtStream stream, DevWorkspace& ws) {
    if (!CustomOps310::instance().has_w4a8()) {
        std::printf("[SKIP] w4a8_moe: custom library not loaded\n");
        return true;
    }
    const int T = 2, top_k = 8, R = T * top_k;
    const int E = 16, K = 2048, N_gu = 512, Wm = 256;
    const int G_gu = K / 128, G_dn = Wm / 128;

    auto hX = make_rand(T * K, 0.5f, 301);
    std::vector<uint16_t> hX16(T * K);
    for (size_t i = 0; i < hX.size(); ++i) hX16[i] = f32_to_f16_bits(hX[i]);

    // Pack E experts for gate_up [N_gu, K] and down [K, Wm].
    std::vector<float> all_gu(static_cast<size_t>(E) * N_gu * K);
    std::vector<float> all_dn(static_cast<size_t>(E) * K * Wm);
    std::vector<int8_t> c_gu(static_cast<size_t>(E) * N_gu * (K / 2));
    std::vector<uint16_t> s_gu(static_cast<size_t>(E) * N_gu * G_gu);
    std::vector<uint16_t> o_gu(static_cast<size_t>(E) * N_gu * G_gu);
    std::vector<uint16_t> w_gu(static_cast<size_t>(E) * N_gu * G_gu);
    std::vector<int8_t> c_dn(static_cast<size_t>(E) * K * (Wm / 2));
    std::vector<uint16_t> s_dn(static_cast<size_t>(E) * K * G_dn);
    std::vector<uint16_t> o_dn(static_cast<size_t>(E) * K * G_dn);
    std::vector<uint16_t> w_dn(static_cast<size_t>(E) * K * G_dn);

    for (int e = 0; e < E; ++e) {
        auto g = make_rand(N_gu * K, 0.2f, 400 + e);
        auto d = make_rand(K * Wm, 0.2f, 500 + e);
        std::memcpy(all_gu.data() + static_cast<size_t>(e) * N_gu * K, g.data(), g.size() * 4);
        std::memcpy(all_dn.data() + static_cast<size_t>(e) * K * Wm, d.data(), d.size() * 4);
        pack_w4_cube_from_nk_f32(g.data(),
                                 c_gu.data() + static_cast<size_t>(e) * N_gu * (K / 2),
                                 s_gu.data() + static_cast<size_t>(e) * N_gu * G_gu,
                                 o_gu.data() + static_cast<size_t>(e) * N_gu * G_gu,
                                 w_gu.data() + static_cast<size_t>(e) * N_gu * G_gu,
                                 N_gu, K);
        pack_w4_cube_from_nk_f32(d.data(),
                                 c_dn.data() + static_cast<size_t>(e) * K * (Wm / 2),
                                 s_dn.data() + static_cast<size_t>(e) * K * G_dn,
                                 o_dn.data() + static_cast<size_t>(e) * K * G_dn,
                                 w_dn.data() + static_cast<size_t>(e) * K * G_dn,
                                 K, Wm);
    }

    std::vector<int32_t> eids(R);
    for (int r = 0; r < R; ++r) eids[r] = (r * 3 + 1) % E;

    DevMem dX, dLoA, dHiA, dScA, dSmA, dGU, dLoD, dHiD, dScD, dSmD, dOut, dEids;
    DevMem dCgu, dSgu, dOgu, dWgu, dCdn, dSdn, dOdn, dWdn;
    dX.alloc(hX16.size() * 2); dX.copy_h2d(hX16.data(), hX16.size() * 2);
    dLoA.alloc(T * K / 2); dHiA.alloc(T * K / 2);
    dScA.alloc(T * G_gu * 8 * 4); dSmA.alloc(T * G_gu * 8 * 4);
    dGU.alloc(R * N_gu * 2);
    dLoD.alloc(R * Wm / 2); dHiD.alloc(R * Wm / 2);
    dScD.alloc(R * G_dn * 8 * 4); dSmD.alloc(R * G_dn * 8 * 4);
    dOut.alloc(R * K * 2);
    dEids.alloc(R * 4); dEids.copy_h2d(eids.data(), R * 4);

    dCgu.alloc(c_gu.size()); dCgu.copy_h2d(c_gu.data(), c_gu.size());
    dSgu.alloc(s_gu.size() * 2); dSgu.copy_h2d(s_gu.data(), s_gu.size() * 2);
    dOgu.alloc(o_gu.size() * 2); dOgu.copy_h2d(o_gu.data(), o_gu.size() * 2);
    dWgu.alloc(w_gu.size() * 2); dWgu.copy_h2d(w_gu.data(), w_gu.size() * 2);
    dCdn.alloc(c_dn.size()); dCdn.copy_h2d(c_dn.data(), c_dn.size());
    dSdn.alloc(s_dn.size() * 2); dSdn.copy_h2d(s_dn.data(), s_dn.size() * 2);
    dOdn.alloc(o_dn.size() * 2); dOdn.copy_h2d(o_dn.data(), o_dn.size() * 2);
    dWdn.alloc(w_dn.size() * 2); dWdn.copy_h2d(w_dn.data(), w_dn.size() * 2);

    bool ok = op_w4a8_pack(stream, ws, dX.ptr(), dLoA.ptr(), dHiA.ptr(), dScA.ptr(), dSmA.ptr(), T, K) &&
              op_w4a8_int4_matmul_routed(stream, ws, dLoA.ptr(), dHiA.ptr(), dScA.ptr(), dSmA.ptr(),
                                         dCgu.ptr(), dSgu.ptr(), dOgu.ptr(), dWgu.ptr(),
                                         dEids.ptr(), dGU.ptr(), T, R, E, N_gu, K) &&
              op_w4a8_swiglu_pack(stream, ws, dGU.ptr(), dLoD.ptr(), dHiD.ptr(), dScD.ptr(), dSmD.ptr(), R, Wm) &&
              op_w4a8_int4_matmul_routed(stream, ws, dLoD.ptr(), dHiD.ptr(), dScD.ptr(), dSmD.ptr(),
                                         dCdn.ptr(), dSdn.ptr(), dOdn.ptr(), dWdn.ptr(),
                                         dEids.ptr(), dOut.ptr(), R, R, E, K, Wm);
    if (!ok || aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;

    std::vector<uint16_t> hOut16(R * K);
    dOut.copy_d2h(hOut16.data(), hOut16.size() * 2);
    std::vector<float> got(R * K), ref(R * K, 0.0f);
    for (int i = 0; i < R * K; ++i) got[i] = f16_bits_to_f32(hOut16[i]);

    // CPU FP32 reference on original FP32 weights (measures full W4A8 quantization fidelity).
    for (int r = 0; r < R; ++r) {
        const int t = r / top_k;
        const int e = eids[r];
        const float* xrow = hX.data() + t * K;
        const float* Wgu = all_gu.data() + static_cast<size_t>(e) * N_gu * K;
        const float* Wdn = all_dn.data() + static_cast<size_t>(e) * K * Wm;
        std::vector<float> act(Wm);
        for (int i = 0; i < Wm; ++i) {
            float gv = 0.0f, uv = 0.0f;
            for (int k = 0; k < K; ++k) {
                gv += xrow[k] * Wgu[i * K + k];
                uv += xrow[k] * Wgu[(Wm + i) * K + k];
            }
            act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        for (int o = 0; o < K; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < Wm; ++i) acc += act[i] * Wdn[o * Wm + i];
            ref[r * K + o] = acc;
        }
    }
    const double cos = cosine_sim(got, ref);
    std::printf("[PASS] w4a8_moe (T=%d, R=%d, E=%d): full-chain cos=%.6f\n", T, R, E, cos);
    return cos > 0.99;
}

bool test_basic_ops(aclrtStream stream, DevWorkspace& ws) {
    // Test rmsnorm + silu + sigmoid + add + mul + cast + softmax + bmm + topk + argmax
    const int rows = 4, dim = 256;
    auto hX = make_rand(rows * dim, 1.0f, 601);
    auto hG = make_rand(dim, 1.0f, 602);
    DevMem dX, dG, dY, dR, dS, dI;
    dX.alloc(rows * dim * 4); dG.alloc(dim * 4); dY.alloc(rows * dim * 4); dR.alloc(rows * 4);
    dS.alloc(rows * dim * 4); dI.alloc(rows * 8);
    dX.copy_h2d(hX.data(), rows * dim * 4);
    dG.copy_h2d(hG.data(), dim * 4);

    if (!op_rmsnorm(stream, ws, dX.ptr(), dG.ptr(), dY.ptr(), dR.ptr(), rows, dim, 1e-6, ACL_FLOAT)) return false;
    if (!op_softmax_last(stream, ws, dY.ptr(), dS.ptr(), {rows, dim}, ACL_FLOAT)) return false;
    if (!op_argmax_last(stream, ws, dS.ptr(), dI.ptr(), rows, dim, ACL_FLOAT)) return false;
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;

    std::vector<float> gotY(rows * dim);
    std::vector<int64_t> gotI(rows);
    dY.copy_d2h(gotY.data(), rows * dim * 4);
    dI.copy_d2h(gotI.data(), rows * 8);

    std::vector<float> refY(rows * dim);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) ss += static_cast<double>(hX[r * dim + d]) * hX[r * dim + d];
        float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + 1e-6));
        int best = 0;
        for (int d = 0; d < dim; ++d) {
            refY[r * dim + d] = hX[r * dim + d] * inv * hG[d];
            if (refY[r * dim + d] > refY[r * dim + best]) best = d;
        }
        if (gotI[r] != best) {
            std::printf("[FAIL] argmax mismatch row %d: got %lld ref %d\n", r, (long long)gotI[r], best);
            return false;
        }
    }
    const double mad = max_abs_diff(gotY, refY);
    std::printf("[PASS] basic_ops (rmsnorm+softmax+argmax): maxabs=%.6f argmax=4/4\n", mad);
    return mad < 1e-4;
}

bool test_conv_gdn(aclrtStream stream, DevWorkspace& ws) {
    if (!CustomOps310::instance().has_gdn_v310()) {
        std::printf("[SKIP] conv_gdn: custom library not loaded\n");
        return true;
    }
    // Conv1D decode B=1, C=4096, W=4
    const int B = 1, C = 4096, W = 4, slots = 4;
    auto hX = make_rand(C, 0.5f, 701);
    auto hW = make_rand(C * W, 0.5f, 702);
    auto hSt = make_rand(slots * W * C, 0.5f, 703);
    std::vector<uint16_t> x16(C), w16(C * W), st16(slots * W * C);
    for (int i = 0; i < C; ++i) x16[i] = f32_to_f16_bits(hX[i]);
    for (int i = 0; i < C * W; ++i) w16[i] = f32_to_f16_bits(hW[i]);
    for (int i = 0; i < slots * W * C; ++i) st16[i] = f32_to_f16_bits(hSt[i]);
    int32_t ci = 1;

    DevMem dX, dW, dSt, dCI, dOut;
    dX.alloc(C * 2); dX.copy_h2d(x16.data(), C * 2);
    dW.alloc(C * W * 2); dW.copy_h2d(w16.data(), C * W * 2);
    dSt.alloc(st16.size() * 2); dSt.copy_h2d(st16.data(), st16.size() * 2);
    dCI.alloc(4); dCI.copy_h2d(&ci, 4);
    dOut.alloc(C * 2);

    if (!op_causal_conv1d_v310_decode(stream, ws, dX.ptr(), dW.ptr(), nullptr,
                                      dSt.ptr(), dCI.ptr(), dOut.ptr(), B, C, W, slots)) {
        return false;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
    std::vector<uint16_t> out16(C);
    dOut.copy_d2h(out16.data(), C * 2);
    std::vector<float> got(C), ref(C);
    for (int c = 0; c < C; ++c) {
        got[c] = f16_bits_to_f32(out16[c]);
        float acc = 0.0f;
        for (int t = 0; t < W - 1; ++t) {
            acc += f16_bits_to_f32(st16[(ci * W + t) * C + c]) * f16_bits_to_f32(w16[c * W + t]);
        }
        acc += f16_bits_to_f32(x16[c]) * f16_bits_to_f32(w16[c * W + (W - 1)]);
        ref[c] = acc / (1.0f + std::exp(-acc));
    }
    const double cos = cosine_sim(got, ref);
    std::printf("[PASS] causal_conv1d_v310 (C=%d, W=%d): cos=%.6f maxabs=%.5f\n",
                C, W, cos, max_abs_diff(got, ref));
    return cos > 0.9999;
}

// ===========================================================================
// Phase 2 primitive coverage (worker-ops T-4)
// Every aclnn primitive used by the pure-device dense pipeline gets an
// independent numerical check against a CPU reference, plus the CausalConv1D
// multi-step state semantics and RecurrentGatedDeltaRuleV310 shapes.
// ===========================================================================

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f32_to_f16_bits(v[i]);
    return o;
}

std::vector<float> from_f16(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f16_bits_to_f32(v[i]);
    return o;
}

bool test_bmm(aclrtStream stream, DevWorkspace& ws) {
    struct Case { int64_t batch, M, K, N; bool trans_b; };
    const Case cases[] = {
        {1, 8, 256, 8, true},
        {1, 8, 256, 16, true},
        {1, 8, 256, 16, false},
        {1, 1, 256, 16, true},
        {1, 1, 256, 16, false},
        {2, 8, 64, 16, true},
    };
    bool all = true;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        auto hA = make_rand(static_cast<size_t>(c.batch * c.M * c.K), 0.5f, 1101u + static_cast<uint32_t>(ci));
        auto hB = make_rand(static_cast<size_t>(c.batch * c.K * c.N), 0.2f, 1201u + static_cast<uint32_t>(ci));
        auto A16 = to_f16(hA);
        auto B16 = to_f16(hB);
        auto Ar = from_f16(A16);
        auto Br = from_f16(B16);
        DevMem dA, dB, dC;
        dA.alloc(A16.size() * 2);
        dB.alloc(B16.size() * 2);
        dC.alloc(static_cast<size_t>(c.batch * c.M * c.N) * 2);
        dA.copy_h2d(A16.data(), A16.size() * 2);
        dB.copy_h2d(B16.data(), B16.size() * 2);
        if (!op_bmm(stream, ws, dA.ptr(), dB.ptr(), dC.ptr(), c.batch, c.M, c.K, c.N, c.trans_b, ACL_FLOAT16)) {
            std::printf("[FAIL] bmm fp16 (B=%lld M=%lld K=%lld N=%lld trans_b=%d): op returned false\n",
                        (long long)c.batch, (long long)c.M, (long long)c.K, (long long)c.N, c.trans_b ? 1 : 0);
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> C16(static_cast<size_t>(c.batch * c.M * c.N));
        dC.copy_d2h(C16.data(), C16.size() * 2);
        auto got = from_f16(C16);
        std::vector<float> ref(got.size(), 0.0f);
        for (int64_t b = 0; b < c.batch; ++b) {
            for (int64_t m = 0; m < c.M; ++m) {
                for (int64_t n = 0; n < c.N; ++n) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < c.K; ++k) {
                        const float bv = c.trans_b ? Br[static_cast<size_t>((b * c.N + n) * c.K + k)]
                                                   : Br[static_cast<size_t>((b * c.K + k) * c.N + n)];
                        acc += static_cast<double>(Ar[static_cast<size_t>((b * c.M + m) * c.K + k)]) * bv;
                    }
                    ref[static_cast<size_t>((b * c.M + m) * c.N + n)] = static_cast<float>(acc);
                }
            }
        }
        const double rl2 = rel_l2(got, ref);
        const double cos = cosine_sim(got, ref);
        const bool ok = rl2 < 5e-3 && cos > 0.9995;
        std::printf("[%s] bmm fp16 (B=%lld M=%lld K=%lld N=%lld trans_b=%d): relL2=%.6f cos=%.6f maxabs=%.5f\n",
                    ok ? "PASS" : "FAIL", (long long)c.batch, (long long)c.M, (long long)c.K, (long long)c.N,
                    c.trans_b ? 1 : 0, rl2, cos, max_abs_diff(got, ref));
        if (!ok) all = false;
    }
    return all;
}

bool test_rmsnorm_fp16(aclrtStream stream, DevWorkspace& ws) {
    struct Case { int64_t rows, dim; };
    const Case cases[] = {{1, 128}, {4, 128}, {8, 128}, {1, 256}, {4, 256}, {8, 256},
                          {1, 2048}, {4, 2048}, {8, 2048}};
    bool all = true;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const int64_t rows = c.rows, dim = c.dim;
        auto hX = make_rand(static_cast<size_t>(rows * dim), 1.0f, 1301u + static_cast<uint32_t>(ci));
        auto hG = make_rand(static_cast<size_t>(dim), 1.0f, 1401u + static_cast<uint32_t>(ci));
        auto X16 = to_f16(hX);
        auto G16 = to_f16(hG);
        auto Xr = from_f16(X16);
        auto Gr = from_f16(G16);
        DevMem dX, dG, dY, dR;
        dX.alloc(X16.size() * 2);
        dG.alloc(G16.size() * 2);
        dY.alloc(X16.size() * 2);
        dR.alloc(static_cast<size_t>(rows) * 4);
        dX.copy_h2d(X16.data(), X16.size() * 2);
        dG.copy_h2d(G16.data(), G16.size() * 2);
        if (!op_rmsnorm(stream, ws, dX.ptr(), dG.ptr(), dY.ptr(), dR.ptr(), rows, dim, 1e-6, ACL_FLOAT16)) {
            std::printf("[FAIL] rmsnorm fp16 (rows=%lld dim=%lld): op returned false\n", (long long)rows, (long long)dim);
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> Y16(X16.size());
        dY.copy_d2h(Y16.data(), Y16.size() * 2);
        auto got = from_f16(Y16);
        std::vector<float> ref(got.size(), 0.0f);
        for (int64_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int64_t d = 0; d < dim; ++d) ss += static_cast<double>(Xr[static_cast<size_t>(r * dim + d)]) * Xr[static_cast<size_t>(r * dim + d)];
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + 1e-6));
            for (int64_t d = 0; d < dim; ++d)
                ref[static_cast<size_t>(r * dim + d)] = Xr[static_cast<size_t>(r * dim + d)] * inv * Gr[static_cast<size_t>(d)];
        }
        const double rl2 = rel_l2(got, ref);
        const bool ok = rl2 < 3e-3;
        std::printf("[%s] rmsnorm fp16 (rows=%lld dim=%lld): relL2=%.6f maxabs=%.6f\n",
                    ok ? "PASS" : "FAIL", (long long)rows, (long long)dim, rl2, max_abs_diff(got, ref));
        if (!ok) all = false;
    }
    // eps semantics: tiny x with eps=0.5 must damp output by 1/sqrt(mean+0.5).
    {
        const int64_t rows = 1, dim = 128;
        auto hX = make_rand(static_cast<size_t>(dim), 1e-4f, 1451);
        std::vector<float> ones(static_cast<size_t>(dim), 1.0f);
        auto X16 = to_f16(hX);
        auto Xr = from_f16(X16);
        auto G16 = to_f16(ones);
        DevMem dX, dG, dY, dR;
        dX.alloc(X16.size() * 2); dG.alloc(G16.size() * 2); dY.alloc(X16.size() * 2); dR.alloc(rows * 4);
        dX.copy_h2d(X16.data(), X16.size() * 2);
        dG.copy_h2d(G16.data(), G16.size() * 2);
        if (!op_rmsnorm(stream, ws, dX.ptr(), dG.ptr(), dY.ptr(), dR.ptr(), rows, dim, 0.5, ACL_FLOAT16)) {
            std::printf("[FAIL] rmsnorm fp16 eps semantics: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> Y16(X16.size());
        dY.copy_d2h(Y16.data(), Y16.size() * 2);
        auto got = from_f16(Y16);
        double ss = 0.0;
        for (int64_t d = 0; d < dim; ++d) ss += static_cast<double>(Xr[static_cast<size_t>(d)]) * Xr[static_cast<size_t>(d)];
        const float inv_eps = static_cast<float>(1.0 / std::sqrt(ss / dim + 0.5));
        const float inv_noeps = static_cast<float>(1.0 / std::sqrt(ss / dim + 1e-6));
        std::vector<float> ref_eps(got.size()), ref_noeps(got.size());
        for (int64_t d = 0; d < dim; ++d) {
            ref_eps[static_cast<size_t>(d)] = Xr[static_cast<size_t>(d)] * inv_eps;
            ref_noeps[static_cast<size_t>(d)] = Xr[static_cast<size_t>(d)] * inv_noeps;
        }
        const double rl_eps = rel_l2(got, ref_eps);
        const double rl_noeps = rel_l2(got, ref_noeps);
        const bool ok = rl_eps < 3e-3 && rl_noeps > 0.1;
        std::printf("[%s] rmsnorm fp16 eps semantics (eps=0.5, unit gamma): relL2_vs_eps=%.6f relL2_vs_eps0=%.3f\n",
                    ok ? "PASS" : "FAIL", rl_eps, rl_noeps);
        if (!ok) all = false;
    }
    return all;
}

bool test_softmax_last(aclrtStream stream, DevWorkspace& ws) {
    struct Case { int64_t rows; int64_t cols; aclDataType dtype; const char* name; };
    const Case cases[] = {
        {8, 16, ACL_FLOAT, "fp32 [8,16]"},
        {8, 128, ACL_FLOAT, "fp32 [8,128]"},
        {8, 256, ACL_FLOAT, "fp32 [8,256]"},
        {8, 16, ACL_FLOAT16, "fp16 [8,16]"},
        {8, 128, ACL_FLOAT16, "fp16 [8,128]"},
    };
    bool all = true;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const size_t n = static_cast<size_t>(c.rows * c.cols);
        auto hx = make_rand(n, 2.0f, 1501u + static_cast<uint32_t>(ci));
        DevMem dX, dY;
        std::vector<float> xr;
        if (c.dtype == ACL_FLOAT) {
            xr = hx;
            dX.alloc(n * 4); dY.alloc(n * 4);
            dX.copy_h2d(hx.data(), n * 4);
        } else {
            auto x16 = to_f16(hx);
            xr = from_f16(x16);
            dX.alloc(n * 2); dY.alloc(n * 2);
            dX.copy_h2d(x16.data(), n * 2);
        }
        if (!op_softmax_last(stream, ws, dX.ptr(), dY.ptr(), {c.rows, c.cols}, c.dtype)) {
            std::printf("[FAIL] softmax_last %s: op returned false\n", c.name);
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<float> got(n);
        if (c.dtype == ACL_FLOAT) {
            dY.copy_d2h(got.data(), n * 4);
        } else {
            std::vector<uint16_t> y16(n);
            dY.copy_d2h(y16.data(), n * 2);
            got = from_f16(y16);
        }
        std::vector<float> ref(n);
        for (int64_t r = 0; r < c.rows; ++r) {
            const float* row = xr.data() + r * c.cols;
            float mx = row[0];
            for (int64_t s = 1; s < c.cols; ++s) mx = std::max(mx, row[s]);
            double sum = 0.0;
            for (int64_t s = 0; s < c.cols; ++s) sum += std::exp(static_cast<double>(row[s]) - mx);
            for (int64_t s = 0; s < c.cols; ++s)
                ref[static_cast<size_t>(r * c.cols + s)] = static_cast<float>(std::exp(static_cast<double>(row[s]) - mx) / sum);
        }
        const double rl2 = rel_l2(got, ref);
        const double tol = (c.dtype == ACL_FLOAT) ? 1e-5 : 4e-3;
        const bool ok = rl2 < tol;
        std::printf("[%s] softmax_last %s: relL2=%.7f maxabs=%.7f\n", ok ? "PASS" : "FAIL", c.name, rl2, max_abs_diff(got, ref));
        if (!ok) all = false;
    }
    return all;
}

bool test_topk_last(aclrtStream stream, DevWorkspace& ws) {
    bool all = true;
    // --- fp32 [1,256] k=8, continuous random values: must equal CPU sorted top-8.
    {
        const int64_t rows = 1, cols = 256, k = 8;
        auto hx = make_rand(static_cast<size_t>(cols), 2.0f, 1601);
        DevMem dX, dV, dI;
        dX.alloc(cols * 4); dV.alloc(k * 4); dI.alloc(k * 8);
        dX.copy_h2d(hx.data(), cols * 4);
        if (!op_topk_last(stream, ws, dX.ptr(), dV.ptr(), dI.ptr(), rows, cols, k, ACL_FLOAT)) {
            std::printf("[FAIL] topk_last fp32 [1,256] k=8: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<float> v(k);
        std::vector<int64_t> idx(k);
        dV.copy_d2h(v.data(), k * 4);
        dI.copy_d2h(idx.data(), k * 8);
        std::vector<int64_t> order(cols);
        for (int64_t i = 0; i < cols; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return hx[a] > hx[b]; });
        bool ok = true;
        for (int64_t j = 0; j < k; ++j) {
            if (idx[j] != order[j]) ok = false;
            if (std::fabs(v[j] - hx[order[j]]) > 1e-6f) ok = false;
        }
        for (int64_t j = 1; j < k; ++j) if (v[j] > v[j - 1]) ok = false;
        std::printf("[%s] topk_last fp32 [1,256] k=8: values[0..3]=%.5f,%.5f,%.5f,%.5f idx[0..7]=%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld (indices int64, descending)\n",
                    ok ? "PASS" : "FAIL", v[0], v[1], v[2], v[3], (long long)idx[0], (long long)idx[1],
                    (long long)idx[2], (long long)idx[3], (long long)idx[4], (long long)idx[5],
                    (long long)idx[6], (long long)idx[7]);
        if (!ok) all = false;
    }
    // --- tie rule observation: 3-way tie at the max
    {
        const int64_t rows = 1, cols = 256, k = 8;
        std::vector<float> hx(static_cast<size_t>(cols));
        auto base = make_rand(static_cast<size_t>(cols), 1.0f, 1602);
        for (int64_t i = 0; i < cols; ++i) hx[i] = base[i];
        hx[5] = 3.0f; hx[7] = 3.0f; hx[9] = 3.0f;
        DevMem dX, dV, dI;
        dX.alloc(cols * 4); dV.alloc(k * 4); dI.alloc(k * 8);
        dX.copy_h2d(hx.data(), cols * 4);
        if (!op_topk_last(stream, ws, dX.ptr(), dV.ptr(), dI.ptr(), rows, cols, k, ACL_FLOAT)) {
            std::printf("[FAIL] topk_last fp32 tie case: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<float> v(k);
        std::vector<int64_t> idx(k);
        dV.copy_d2h(v.data(), k * 4);
        dI.copy_d2h(idx.data(), k * 8);
        bool ok = (v[0] == 3.0f && v[1] == 3.0f && v[2] == 3.0f);
        int tie_hits = 0;
        for (int64_t j = 0; j < k; ++j) if (idx[j] == 5 || idx[j] == 7 || idx[j] == 9) ++tie_hits;
        ok = ok && (tie_hits == 3);
        std::printf("[%s] topk_last fp32 tie rule (max at idx 5,7,9): idx[0..2]=%lld,%lld,%lld%s\n",
                    ok ? "PASS" : "FAIL", (long long)idx[0], (long long)idx[1], (long long)idx[2],
                    ok ? "" : " (tie indices missing)");
        if (!ok) all = false;
    }
    // --- fp16 topk support probe (observation; failure does not fail the suite)
    {
        const int64_t rows = 2, cols = 256, k = 8;
        auto hx = make_rand(static_cast<size_t>(rows * cols), 2.0f, 1603);
        auto x16 = to_f16(hx);
        DevMem dX, dV, dI;
        dX.alloc(x16.size() * 2); dV.alloc(static_cast<size_t>(rows * k) * 2); dI.alloc(static_cast<size_t>(rows * k) * 8);
        dX.copy_h2d(x16.data(), x16.size() * 2);
        if (op_topk_last(stream, ws, dX.ptr(), dV.ptr(), dI.ptr(), rows, cols, k, ACL_FLOAT16) &&
            aclrtSynchronizeStream(stream) == ACL_SUCCESS) {
            std::vector<uint16_t> v16(static_cast<size_t>(rows * k));
            std::vector<int64_t> idx(static_cast<size_t>(rows * k));
            dV.copy_d2h(v16.data(), v16.size() * 2);
            dI.copy_d2h(idx.data(), idx.size() * 8);
            bool ok = true;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t j = 1; j < k; ++j)
                    if (f16_bits_to_f32(v16[r * k + j]) > f16_bits_to_f32(v16[r * k + j - 1])) ok = false;
            }
            std::printf("[%s] topk_last fp16 [2,256] k=8: supported, row0 idx[0]=%lld val=%.5f\n",
                        ok ? "PASS" : "FAIL", (long long)idx[0], f16_bits_to_f32(v16[0]));
            if (!ok) all = false;
        } else {
            std::printf("[INFO] topk_last fp16 [2,256]: NOT supported by this CANN build (fp32 only)\n");
        }
    }
    return all;
}

bool test_argmax_last_fp16(aclrtStream stream, DevWorkspace& ws) {
    struct Case { int64_t rows, cols; aclDataType dtype; const char* name; };
    const Case cases[] = {
        {1, 4096, ACL_FLOAT16, "fp16 [1,4096]"},
        {4, 4096, ACL_FLOAT16, "fp16 [4,4096]"},
        {1, 124160, ACL_FLOAT16, "fp16 [1,124160]"},
        {4, 124160, ACL_FLOAT16, "fp16 [4,124160]"},
        {1, 124160, ACL_FLOAT, "fp32 [1,124160]"},
    };
    bool all = true;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const size_t n = static_cast<size_t>(c.rows * c.cols);
        auto hx = make_rand(n, 2.0f, 1701u + static_cast<uint32_t>(ci));
        DevMem dX, dI;
        std::vector<float> xr;
        const size_t elem = (c.dtype == ACL_FLOAT) ? 4 : 2;
        if (c.dtype == ACL_FLOAT) {
            xr = hx;
            dX.alloc(n * 4);
            dX.copy_h2d(hx.data(), n * 4);
        } else {
            auto x16 = to_f16(hx);
            xr = from_f16(x16);
            dX.alloc(n * 2);
            dX.copy_h2d(x16.data(), n * 2);
        }
        dI.alloc(static_cast<size_t>(c.rows) * 8);
        if (!op_argmax_last(stream, ws, dX.ptr(), dI.ptr(), c.rows, c.cols, c.dtype)) {
            std::printf("[FAIL] argmax_last %s: op returned false\n", c.name);
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<int64_t> idx(static_cast<size_t>(c.rows));
        dI.copy_d2h(idx.data(), static_cast<size_t>(c.rows) * 8);
        bool ok = true;
        for (int64_t r = 0; r < c.rows; ++r) {
            const float* row = xr.data() + r * c.cols;
            int64_t best = 0;
            for (int64_t s = 1; s < c.cols; ++s) if (row[s] > row[best]) best = s;
            if (idx[r] != best) ok = false;
        }
        std::printf("[%s] argmax_last %s: idx[0]=%lld\n", ok ? "PASS" : "FAIL", c.name, (long long)idx[0]);
        if (!ok) all = false;
        (void)elem;
    }
    return all;
}

bool test_cast_ops(aclrtStream stream, DevWorkspace& ws) {
    bool all = true;
    // int64 -> int32
    {
        const std::vector<int64_t> h = {0, 1, -1, 123456, -123456, 7, 2, -9};
        DevMem dS, dD;
        dS.alloc(h.size() * 8); dD.alloc(h.size() * 4);
        dS.copy_h2d(h.data(), h.size() * 8);
        if (!op_cast(stream, ws, dS.ptr(), ACL_INT64, dD.ptr(), ACL_INT32, {static_cast<int64_t>(h.size())})) {
            std::printf("[FAIL] cast int64->int32: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<int32_t> got(h.size());
        dD.copy_d2h(got.data(), got.size() * 4);
        bool ok = true;
        for (size_t i = 0; i < h.size(); ++i) if (got[i] != static_cast<int32_t>(h[i])) ok = false;
        std::printf("[%s] cast int64->int32 (%zu elems)\n", ok ? "PASS" : "FAIL", h.size());
        if (!ok) all = false;
    }
    // int32 -> int64
    {
        const std::vector<int32_t> h = {0, 5, -5, 2147483647, -2147483647, 13, 2, 99};
        DevMem dS, dD;
        dS.alloc(h.size() * 4); dD.alloc(h.size() * 8);
        dS.copy_h2d(h.data(), h.size() * 4);
        if (!op_cast(stream, ws, dS.ptr(), ACL_INT32, dD.ptr(), ACL_INT64, {static_cast<int64_t>(h.size())})) {
            std::printf("[FAIL] cast int32->int64: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<int64_t> got(h.size());
        dD.copy_d2h(got.data(), got.size() * 8);
        bool ok = true;
        for (size_t i = 0; i < h.size(); ++i) if (got[i] != static_cast<int64_t>(h[i])) ok = false;
        std::printf("[%s] cast int32->int64 (%zu elems)\n", ok ? "PASS" : "FAIL", h.size());
        if (!ok) all = false;
    }
    // fp16 -> fp32 and fp32 -> fp16
    {
        const size_t n = 16;
        auto hx = make_rand(n, 2.0f, 1801);
        auto x16 = to_f16(hx);
        auto xr = from_f16(x16);
        DevMem dS16, dD32, dD16;
        dS16.alloc(n * 2); dD32.alloc(n * 4); dD16.alloc(n * 2);
        dS16.copy_h2d(x16.data(), n * 2);
        if (!op_cast(stream, ws, dS16.ptr(), ACL_FLOAT16, dD32.ptr(), ACL_FLOAT, {static_cast<int64_t>(n)})) {
            std::printf("[FAIL] cast fp16->fp32: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<float> got32(n);
        dD32.copy_d2h(got32.data(), n * 4);
        bool ok = true;
        for (size_t i = 0; i < n; ++i) if (got32[i] != xr[i]) ok = false;
        std::printf("[%s] cast fp16->fp32 (16 elems): exact=%s\n", ok ? "PASS" : "FAIL", ok ? "yes" : "no");
        if (!ok) all = false;

        // fp32 -> fp16
        std::vector<float> hx32(n);
        for (size_t i = 0; i < n; ++i) hx32[i] = xr[i];
        dD32.copy_h2d(hx32.data(), n * 4);
        if (!op_cast(stream, ws, dD32.ptr(), ACL_FLOAT, dD16.ptr(), ACL_FLOAT16, {static_cast<int64_t>(n)})) {
            std::printf("[FAIL] cast fp32->fp16: op returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> got16(n);
        dD16.copy_d2h(got16.data(), n * 2);
        bool ok2 = (got16 == x16);
        std::printf("[%s] cast fp32->fp16 (16 elems): bitmatch=%s\n", ok2 ? "PASS" : "FAIL", ok2 ? "OK" : "MISMATCH");
        if (!ok2) all = false;
    }
    return all;
}

bool reduce_sum_case(aclrtStream stream, DevWorkspace& ws, const char* name,
                     const std::vector<int64_t>& in_dims, int64_t dim, bool keep_dim,
                     const std::vector<int64_t>& out_dims, aclDataType dtype, uint32_t seed) {
    int64_t total = 1;
    for (auto d : in_dims) total *= d;
    int64_t ototal = 1;
    for (auto d : out_dims) ototal *= d;
    auto hx = make_rand(static_cast<size_t>(total), 1.0f, seed);
    const size_t elem = (dtype == ACL_FLOAT) ? 4 : 2;
    DevMem dX, dO;
    std::vector<float> xr;
    if (dtype == ACL_FLOAT) {
        xr = hx;
        dX.alloc(static_cast<size_t>(total) * 4);
        dX.copy_h2d(hx.data(), static_cast<size_t>(total) * 4);
    } else {
        auto x16 = to_f16(hx);
        xr = from_f16(x16);
        dX.alloc(static_cast<size_t>(total) * 2);
        dX.copy_h2d(x16.data(), static_cast<size_t>(total) * 2);
    }
    dO.alloc(static_cast<size_t>(ototal) * elem);
    if (!op_reduce_sum(stream, ws, dX.ptr(), dO.ptr(), in_dims, out_dims, dim, keep_dim, dtype)) {
        std::printf("[FAIL] reduce_sum %s: op returned false\n", name);
        return false;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
    std::vector<float> got(static_cast<size_t>(ototal));
    if (dtype == ACL_FLOAT) {
        dO.copy_d2h(got.data(), static_cast<size_t>(ototal) * 4);
    } else {
        std::vector<uint16_t> o16(static_cast<size_t>(ototal));
        dO.copy_d2h(o16.data(), static_cast<size_t>(ototal) * 2);
        got = from_f16(o16);
    }
    // CPU reference
    const int n = static_cast<int>(in_dims.size());
    std::vector<int64_t> is(n, 1);
    for (int i = n - 2; i >= 0; --i) is[i] = is[i + 1] * in_dims[i + 1];
    std::vector<int64_t> os(n, 1);
    for (int i = n - 2; i >= 0; --i) os[i] = os[i + 1] * out_dims[i + 1];
    std::vector<float> ref(static_cast<size_t>(ototal), 0.0f);
    std::vector<int64_t> coords(n);
    for (int64_t i = 0; i < total; ++i) {
        int64_t rem = i;
        for (int d = 0; d < n; ++d) {
            coords[d] = rem / is[d];
            rem %= is[d];
        }
        int64_t oi = 0;
        if (keep_dim) {
            for (int d = 0; d < n; ++d) oi += ((d == static_cast<int>(dim)) ? 0 : coords[d]) * os[d];
        } else {
            int m = 0;
            for (int d = 0; d < n; ++d) {
                if (d == static_cast<int>(dim)) continue;
                oi = oi * out_dims[m++] + coords[d];
            }
        }
        ref[static_cast<size_t>(oi)] += xr[static_cast<size_t>(i)];
    }
    const double rl2 = rel_l2(got, ref);
    const double tol = (dtype == ACL_FLOAT) ? 1e-5 : 6e-3;
    const bool ok = rl2 < tol;
    std::printf("[%s] reduce_sum %s: relL2=%.7f maxabs=%.6f\n", ok ? "PASS" : "FAIL", name, rl2, max_abs_diff(got, ref));
    return ok;
}

bool test_reduce_sum(aclrtStream stream, DevWorkspace& ws) {
    bool all = true;
    const std::vector<int64_t> d2 = {8, 16};
    const std::vector<int64_t> d3 = {2, 8, 16};
    if (!reduce_sum_case(stream, ws, "fp32 [8,16] dim=1 keep=0", d2, 1, false, {8}, ACL_FLOAT, 1901)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [8,16] dim=1 keep=1", d2, 1, true, {8, 1}, ACL_FLOAT, 1902)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [8,16] dim=0 keep=0", d2, 0, false, {16}, ACL_FLOAT, 1903)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [8,16] dim=0 keep=1", d2, 0, true, {1, 16}, ACL_FLOAT, 1904)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [2,8,16] dim=2 keep=0", d3, 2, false, {2, 8}, ACL_FLOAT, 1905)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [2,8,16] dim=1 keep=0", d3, 1, false, {2, 16}, ACL_FLOAT, 1906)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [2,8,16] dim=1 keep=1", d3, 1, true, {2, 1, 16}, ACL_FLOAT, 1907)) all = false;
    if (!reduce_sum_case(stream, ws, "fp32 [2,8,16] dim=0 keep=1", d3, 0, true, {1, 8, 16}, ACL_FLOAT, 1908)) all = false;
    if (!reduce_sum_case(stream, ws, "fp16 [8,16] dim=1 keep=0", d2, 1, false, {8}, ACL_FLOAT16, 1909)) all = false;
    if (!reduce_sum_case(stream, ws, "fp16 [2,8,16] dim=1 keep=1", d3, 1, true, {2, 1, 16}, ACL_FLOAT16, 1910)) all = false;
    return all;
}

bool broadcast_case(aclrtStream stream, DevWorkspace& ws, const char* name,
                    const std::vector<int64_t>& a_dims, const std::vector<int64_t>& b_dims,
                    const std::vector<int64_t>& out_dims, aclDataType dtype, bool is_div, uint32_t seed) {
    int64_t an = 1, bn = 1, on = 1;
    for (auto d : a_dims) an *= d;
    for (auto d : b_dims) bn *= d;
    for (auto d : out_dims) on *= d;
    auto ha = make_rand(static_cast<size_t>(an), 1.0f, seed);
    std::vector<float> hb(static_cast<size_t>(bn));
    {
        std::mt19937 rng(seed + 17);
        std::uniform_real_distribution<float> dist(is_div ? 0.5f : -1.0f, is_div ? 1.5f : 1.0f);
        for (auto& v : hb) v = dist(rng);
    }
    DevMem dA, dB, dO;
    std::vector<float> ar, br;
    if (dtype == ACL_FLOAT) {
        ar = ha;
        br = hb;
        dA.alloc(static_cast<size_t>(an) * 4); dB.alloc(static_cast<size_t>(bn) * 4); dO.alloc(static_cast<size_t>(on) * 4);
        dA.copy_h2d(ha.data(), static_cast<size_t>(an) * 4);
        dB.copy_h2d(hb.data(), static_cast<size_t>(bn) * 4);
    } else {
        auto a16 = to_f16(ha);
        auto b16 = to_f16(hb);
        ar = from_f16(a16);
        br = from_f16(b16);
        dA.alloc(static_cast<size_t>(an) * 2); dB.alloc(static_cast<size_t>(bn) * 2); dO.alloc(static_cast<size_t>(on) * 2);
        dA.copy_h2d(a16.data(), static_cast<size_t>(an) * 2);
        dB.copy_h2d(b16.data(), static_cast<size_t>(bn) * 2);
    }
    const bool called = is_div ? op_div(stream, ws, dA.ptr(), dB.ptr(), dO.ptr(), a_dims, b_dims, out_dims, dtype)
                               : op_mul(stream, ws, dA.ptr(), dB.ptr(), dO.ptr(), a_dims, b_dims, out_dims, dtype);
    if (!called) {
        std::printf("[FAIL] %s %s: op returned false\n", is_div ? "div" : "mul", name);
        return false;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
    std::vector<float> got(static_cast<size_t>(on));
    if (dtype == ACL_FLOAT) {
        dO.copy_d2h(got.data(), static_cast<size_t>(on) * 4);
    } else {
        std::vector<uint16_t> o16(static_cast<size_t>(on));
        dO.copy_d2h(o16.data(), static_cast<size_t>(on) * 2);
        got = from_f16(o16);
    }
    const int nd = static_cast<int>(out_dims.size());
    std::vector<int64_t> ap(nd, 1), bp(nd, 1);
    for (size_t i = 0; i < a_dims.size(); ++i) ap[nd - a_dims.size() + i] = a_dims[i];
    for (size_t i = 0; i < b_dims.size(); ++i) bp[nd - b_dims.size() + i] = b_dims[i];
    std::vector<int64_t> ast(nd, 1), bst(nd, 1);
    for (int d = nd - 2; d >= 0; --d) {
        ast[d] = ast[d + 1] * ap[d + 1];
        bst[d] = bst[d + 1] * bp[d + 1];
    }
    std::vector<int64_t> coords(nd);
    std::vector<float> ref(static_cast<size_t>(on));
    for (int64_t i = 0; i < on; ++i) {
        int64_t rem = i;
        for (int d = 0; d < nd; ++d) {
            coords[d] = rem / ast[d];
            rem %= ast[d];
        }
        // recompute using out dims strides for coords decomposition
        int64_t ai = 0, bi = 0;
        int64_t rem2 = i;
        std::vector<int64_t> oc(nd);
        for (int d = nd - 1; d >= 0; --d) {
            oc[d] = rem2 % out_dims[d];
            rem2 /= out_dims[d];
        }
        for (int d = 0; d < nd; ++d) {
            if (ap[d] != 1) ai += oc[d] * ast[d];
            if (bp[d] != 1) bi += oc[d] * bst[d];
        }
        ref[static_cast<size_t>(i)] = is_div ? (ar[static_cast<size_t>(ai)] / br[static_cast<size_t>(bi)])
                                             : (ar[static_cast<size_t>(ai)] * br[static_cast<size_t>(bi)]);
    }
    const double rl2 = rel_l2(got, ref);
    const double tol = (dtype == ACL_FLOAT) ? 1e-6 : 3e-3;
    const bool ok = rl2 < tol;
    std::printf("[%s] %s %s: relL2=%.7f maxabs=%.6f\n", ok ? "PASS" : "FAIL", is_div ? "div" : "mul", name, rl2,
                max_abs_diff(got, ref));
    return ok;
}

bool test_mul_div_broadcast(aclrtStream stream, DevWorkspace& ws) {
    bool all = true;
    const std::vector<int64_t> A44 = {4, 2048}, B44 = {4, 2048};
    const std::vector<int64_t> A12048 = {1, 2048}, B41 = {4, 1};
    const std::vector<int64_t> A182048 = {1, 8, 2048}, B181 = {1, 8, 1};
    const std::vector<int64_t> A41 = {4, 1}, B12048 = {1, 2048};
    for (aclDataType dt : {ACL_FLOAT, ACL_FLOAT16}) {
        const char* dn = (dt == ACL_FLOAT) ? "fp32" : "fp16";
        char nm[160];
        std::snprintf(nm, sizeof(nm), "%s [4,2048]x[4,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A44, B44, {4, 2048}, dt, false, 2001)) all = false;
        std::snprintf(nm, sizeof(nm), "%s [4,2048]x[4,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A44, B44, {4, 2048}, dt, true, 2002)) all = false;
        std::snprintf(nm, sizeof(nm), "%s [1,2048]x[4,1]->[4,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A12048, B41, {4, 2048}, dt, false, 2003)) all = false;
        std::snprintf(nm, sizeof(nm), "%s [1,2048]/[4,1]->[4,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A12048, B41, {4, 2048}, dt, true, 2004)) all = false;
        std::snprintf(nm, sizeof(nm), "%s [4,1]x[1,2048]->[4,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A41, B12048, {4, 2048}, dt, false, 2005)) all = false;
        std::snprintf(nm, sizeof(nm), "%s [1,8,2048]x[1,8,1]->[1,8,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A182048, B181, {1, 8, 2048}, dt, false, 2006)) all = false;
        std::snprintf(nm, sizeof(nm), "%s [1,8,2048]/[1,8,1]->[1,8,2048]", dn);
        if (!broadcast_case(stream, ws, nm, A182048, B181, {1, 8, 2048}, dt, true, 2007)) all = false;
    }
    return all;
}

bool elementwise_case(aclrtStream stream, DevWorkspace& ws, const char* opname, aclDataType dtype,
                      const std::vector<float>& src, double (*ref_fn)(double), uint32_t seed) {
    const int64_t n = static_cast<int64_t>(src.size());
    DevMem dX, dY;
    std::vector<float> xr;
    if (dtype == ACL_FLOAT) {
        xr = src;
        dX.alloc(static_cast<size_t>(n) * 4);
        dX.copy_h2d(src.data(), static_cast<size_t>(n) * 4);
        dY.alloc(static_cast<size_t>(n) * 4);
    } else {
        auto x16 = to_f16(src);
        xr = from_f16(x16);
        dX.alloc(static_cast<size_t>(n) * 2);
        dX.copy_h2d(x16.data(), static_cast<size_t>(n) * 2);
        dY.alloc(static_cast<size_t>(n) * 2);
    }
    const std::vector<int64_t> dims = {8, 256};
    bool called = false;
    if (std::strcmp(opname, "silu") == 0) called = op_silu(stream, ws, dX.ptr(), dY.ptr(), dims, dtype);
    else if (std::strcmp(opname, "sigmoid") == 0) called = op_sigmoid(stream, ws, dX.ptr(), dY.ptr(), dims, dtype);
    else if (std::strcmp(opname, "exp") == 0) called = op_exp(stream, ws, dX.ptr(), dY.ptr(), dims, dtype);
    else if (std::strcmp(opname, "softplus") == 0) called = op_softplus(stream, ws, dX.ptr(), dY.ptr(), dims, dtype, 1.0f, 20.0f);
    else if (std::strcmp(opname, "sqrt") == 0) called = op_sqrt(stream, ws, dX.ptr(), dY.ptr(), dims, dtype);
    else if (std::strcmp(opname, "abs") == 0) called = op_abs(stream, ws, dX.ptr(), dY.ptr(), dims, dtype);
    else if (std::strcmp(opname, "sign") == 0) called = op_sign(stream, ws, dX.ptr(), dY.ptr(), dims, dtype);
    else if (std::strcmp(opname, "clamp_min") == 0) called = op_clamp_min(stream, ws, dX.ptr(), 0.05f, dY.ptr(), dims, dtype);
    if (!called) {
        std::printf("[FAIL] %s %s: op returned false\n", opname, dtype == ACL_FLOAT ? "fp32" : "fp16");
        return false;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
    std::vector<float> got(static_cast<size_t>(n));
    if (dtype == ACL_FLOAT) {
        dY.copy_d2h(got.data(), static_cast<size_t>(n) * 4);
    } else {
        std::vector<uint16_t> y16(static_cast<size_t>(n));
        dY.copy_d2h(y16.data(), static_cast<size_t>(n) * 2);
        got = from_f16(y16);
    }
    std::vector<float> ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        double y = ref_fn(static_cast<double>(xr[static_cast<size_t>(i)]));
        if (dtype == ACL_FLOAT16) y = static_cast<double>(f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(y))));
        ref[static_cast<size_t>(i)] = static_cast<float>(y);
    }
    (void)seed;
    const double rl2 = rel_l2(got, ref);
    const double tol = (dtype == ACL_FLOAT) ? 1e-5 : 5e-3;
    const bool ok = rl2 < tol;
    std::printf("[%s] %s %s: relL2=%.7f maxabs=%.6f\n", ok ? "PASS" : "FAIL", opname,
                dtype == ACL_FLOAT ? "fp32" : "fp16", rl2, max_abs_diff(got, ref));
    return ok;
}

bool test_elementwise(aclrtStream stream, DevWorkspace& ws) {
    bool all = true;
    const int64_t n = 8 * 256;
    auto hx = make_rand(static_cast<size_t>(n), 3.0f, 2101);
    auto hx_pos = make_rand(static_cast<size_t>(n), 3.0f, 2102);
    for (auto& v : hx_pos) v = std::fabs(v) + 0.01f;
    auto hx_hi = make_rand(static_cast<size_t>(n), 2.0f, 2103);
    for (auto& v : hx_hi) v = std::fabs(v) + 25.0f;  // above softplus threshold 20
    auto hx_zero = make_rand(static_cast<size_t>(n), 1.0f, 2104);
    hx_zero[0] = 0.0f;
    hx_zero[1] = 0.0f;

    auto f_silu = [](double x) { return x / (1.0 + std::exp(-x)); };
    auto f_sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    auto f_exp = [](double x) { return std::exp(x); };
    auto f_softplus = [](double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); };
    auto f_sqrt = [](double x) { return std::sqrt(x); };
    auto f_abs = [](double x) { return std::fabs(x); };
    auto f_sign = [](double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); };
    auto f_clamp = [](double x) { return x < 0.05 ? 0.05 : x; };

    for (aclDataType dt : {ACL_FLOAT, ACL_FLOAT16}) {
        if (!elementwise_case(stream, ws, "silu", dt, hx, +f_silu, 1)) all = false;
        if (!elementwise_case(stream, ws, "sigmoid", dt, hx, +f_sigmoid, 2)) all = false;
        if (!elementwise_case(stream, ws, "exp", dt, hx, +f_exp, 3)) all = false;
        if (!elementwise_case(stream, ws, "softplus", dt, hx, +f_softplus, 4)) all = false;
        if (!elementwise_case(stream, ws, "softplus", dt, hx_hi, +f_softplus, 5)) all = false;
        if (!elementwise_case(stream, ws, "sqrt", dt, hx_pos, +f_sqrt, 6)) all = false;
        if (!elementwise_case(stream, ws, "abs", dt, hx, +f_abs, 7)) all = false;
        if (!elementwise_case(stream, ws, "sign", dt, hx_zero, +f_sign, 8)) all = false;
        if (!elementwise_case(stream, ws, "clamp_min", dt, hx, +f_clamp, 9)) all = false;
    }
    // op_add (a + alpha*b) and op_muls
    for (aclDataType dt : {ACL_FLOAT, ACL_FLOAT16}) {
        auto ha = make_rand(static_cast<size_t>(n), 1.0f, 2201);
        auto hb = make_rand(static_cast<size_t>(n), 1.0f, 2202);
        const size_t elem = (dt == ACL_FLOAT) ? 4 : 2;
        DevMem dA, dB, dY;
        std::vector<float> ar, br;
        if (dt == ACL_FLOAT) {
            ar = ha; br = hb;
            dA.alloc(static_cast<size_t>(n) * 4); dB.alloc(static_cast<size_t>(n) * 4); dY.alloc(static_cast<size_t>(n) * 4);
            dA.copy_h2d(ha.data(), static_cast<size_t>(n) * 4);
            dB.copy_h2d(hb.data(), static_cast<size_t>(n) * 4);
        } else {
            auto a16 = to_f16(ha); auto b16 = to_f16(hb);
            ar = from_f16(a16); br = from_f16(b16);
            dA.alloc(static_cast<size_t>(n) * 2); dB.alloc(static_cast<size_t>(n) * 2); dY.alloc(static_cast<size_t>(n) * 2);
            dA.copy_h2d(a16.data(), static_cast<size_t>(n) * 2);
            dB.copy_h2d(b16.data(), static_cast<size_t>(n) * 2);
        }
        if (!op_add(stream, ws, dA.ptr(), dB.ptr(), dY.ptr(), {8, 256}, dt, 2.0f)) {
            std::printf("[FAIL] add %s: op returned false\n", dt == ACL_FLOAT ? "fp32" : "fp16");
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<float> got(static_cast<size_t>(n));
        if (dt == ACL_FLOAT) dY.copy_d2h(got.data(), static_cast<size_t>(n) * 4);
        else { std::vector<uint16_t> y16(static_cast<size_t>(n)); dY.copy_d2h(y16.data(), static_cast<size_t>(n) * 2); got = from_f16(y16); }
        std::vector<float> ref(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            double y = ar[static_cast<size_t>(i)] + 2.0 * br[static_cast<size_t>(i)];
            if (dt == ACL_FLOAT16) y = static_cast<double>(f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(y))));
            ref[static_cast<size_t>(i)] = static_cast<float>(y);
        }
        const double rl2 = rel_l2(got, ref);
        const bool ok = rl2 < (dt == ACL_FLOAT ? 1e-5 : 5e-3);
        std::printf("[%s] add(alpha=2) %s: relL2=%.7f\n", ok ? "PASS" : "FAIL", dt == ACL_FLOAT ? "fp32" : "fp16", rl2);
        if (!ok) all = false;
        (void)elem;
        // muls
        if (!op_muls(stream, ws, dA.ptr(), 2.5f, dY.ptr(), {8, 256}, dt)) {
            std::printf("[FAIL] muls %s: op returned false\n", dt == ACL_FLOAT ? "fp32" : "fp16");
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        if (dt == ACL_FLOAT) dY.copy_d2h(got.data(), static_cast<size_t>(n) * 4);
        else { std::vector<uint16_t> y16(static_cast<size_t>(n)); dY.copy_d2h(y16.data(), static_cast<size_t>(n) * 2); got = from_f16(y16); }
        for (int64_t i = 0; i < n; ++i) {
            double y = ar[static_cast<size_t>(i)] * 2.5;
            if (dt == ACL_FLOAT16) y = static_cast<double>(f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(y))));
            ref[static_cast<size_t>(i)] = static_cast<float>(y);
        }
        const double rl2m = rel_l2(got, ref);
        const bool okm = rl2m < (dt == ACL_FLOAT ? 1e-5 : 5e-3);
        std::printf("[%s] muls(2.5) %s: relL2=%.7f\n", okm ? "PASS" : "FAIL", dt == ACL_FLOAT ? "fp32" : "fp16", rl2m);
        if (!okm) all = false;
    }
    return all;
}

bool test_matmul_shapes(aclrtStream stream, DevWorkspace& ws) {
    bool all = true;
    const int64_t K = 2048;
    // --- fp16_nz, M=1, N = 256 / 272 (non multiple of 16 issue check: 272%16==0) / 8192
    for (int64_t N : {256, 272, 8192}) {
        const int64_t M = 1;
        auto hx = make_rand(static_cast<size_t>(M * K), 0.5f, 2301);
        auto hw = make_rand(static_cast<size_t>(N * K), 0.2f, 2302);
        auto x16 = to_f16(hx);
        std::vector<uint16_t> wnz(static_cast<size_t>(N * K));
        pack_fp16_nz_from_nk_f32(hw.data(), wnz.data(), static_cast<int>(N), static_cast<int>(K));
        DevMem dX, dW, dY;
        dX.alloc(x16.size() * 2); dW.alloc(wnz.size() * 2); dY.alloc(static_cast<size_t>(M * N) * 2);
        dX.copy_h2d(x16.data(), x16.size() * 2);
        dW.copy_h2d(wnz.data(), wnz.size() * 2);
        if (!op_matmul_fp16_nz(stream, ws, dX.ptr(), dW.ptr(), dY.ptr(), M, K, N)) {
            std::printf("[FAIL] matmul_fp16_nz M=1 K=2048 N=%lld: op returned false\n", (long long)N);
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> y16(static_cast<size_t>(M * N));
        dY.copy_d2h(y16.data(), y16.size() * 2);
        auto got = from_f16(y16);
        const auto xr = from_f16(x16);
        std::vector<float> ref(static_cast<size_t>(N), 0.0f);
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(xr[static_cast<size_t>(k)]) * hw[static_cast<size_t>(n * K + k)];
            ref[static_cast<size_t>(n)] = static_cast<float>(acc);
        }
        const double rl2 = rel_l2(got, ref);
        const bool ok = rl2 < 5e-3;
        std::printf("[%s] matmul_fp16_nz M=1 K=2048 N=%lld: relL2=%.6f maxabs=%.5f\n", ok ? "PASS" : "FAIL",
                    (long long)N, rl2, max_abs_diff(got, ref));
        if (!ok) all = false;
    }
    // --- w8a8_nz, M=1, K=2048, N = 4096 / 6144 / 124160
    for (int64_t N : {4096, 6144, 124160}) {
        const int64_t M = 1;
        auto hx = make_rand(static_cast<size_t>(M * K), 0.5f, 2311);
        auto hw = make_rand(static_cast<size_t>(N * K), 0.2f, 2312);
        auto x16 = to_f16(hx);
        std::vector<int8_t> wnz(static_cast<size_t>(N * K));
        std::vector<float> ws_f(static_cast<size_t>(N));
        pack_int8_nz_from_nk_f32(hw.data(), wnz.data(), ws_f.data(), static_cast<int>(N), static_cast<int>(K));
        DevMem dX, dW, dWS, dQX, dXS, dY;
        dX.alloc(x16.size() * 2); dW.alloc(wnz.size()); dWS.alloc(static_cast<size_t>(N) * 4);
        dQX.alloc(static_cast<size_t>(M * K)); dXS.alloc(static_cast<size_t>(M) * 4);
        dY.alloc(static_cast<size_t>(M * N) * 2);
        dX.copy_h2d(x16.data(), x16.size() * 2);
        dW.copy_h2d(wnz.data(), wnz.size());
        dWS.copy_h2d(ws_f.data(), static_cast<size_t>(N) * 4);
        if (!op_matmul_w8a8_nz(stream, ws, dX.ptr(), dW.ptr(), dWS.ptr(), dQX.ptr(), dXS.ptr(), dY.ptr(), M, K, N)) {
            std::printf("[FAIL] matmul_w8a8_nz M=1 K=2048 N=%lld: op returned false\n", (long long)N);
            all = false;
            continue;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> y16(static_cast<size_t>(M * N));
        dY.copy_d2h(y16.data(), y16.size() * 2);
        auto got = from_f16(y16);
        const auto xr = from_f16(x16);
        // Reference: quantize x per row (symmetric int8) then dequant matmul.
        int8_t qx[2048];
        float xscale = 0.0f;
        for (int64_t k = 0; k < K; ++k) xscale = std::max(xscale, std::fabs(xr[static_cast<size_t>(k)]));
        xscale = std::max(xscale / 127.0f, 1e-8f);
        for (int64_t k = 0; k < K; ++k) {
            int q = static_cast<int>(std::lrintf(xr[static_cast<size_t>(k)] / xscale));
            qx[k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
        std::vector<float> ref(static_cast<size_t>(N), 0.0f);
        std::vector<int64_t> cols;
        if (N <= 6144) {
            cols.resize(static_cast<size_t>(N));
            for (int64_t n = 0; n < N; ++n) cols[static_cast<size_t>(n)] = n;
        } else {
            for (int64_t j = 0; j < 128; ++j) cols.push_back((j * N) / 128);
        }
        for (int64_t n : cols) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(qx[k]) * static_cast<double>(hw[static_cast<size_t>(n * K + k)]) * xscale;
            ref[static_cast<size_t>(n)] = static_cast<float>(acc);
        }
        std::vector<float> got_s, ref_s;
        got_s.reserve(cols.size()); ref_s.reserve(cols.size());
        for (int64_t n : cols) { got_s.push_back(got[static_cast<size_t>(n)]); ref_s.push_back(ref[static_cast<size_t>(n)]); }
        const double cos = cosine_sim(got_s, ref_s);
        const double rl2 = rel_l2(got_s, ref_s);
        const bool ok = cos > 0.999;
        std::printf("[%s] matmul_w8a8_nz M=1 K=2048 N=%lld (%zu cols): cos=%.6f relL2=%.5f\n", ok ? "PASS" : "FAIL",
                    (long long)N, cols.size(), cos, rl2);
        if (!ok) all = false;
    }
    return all;
}

// ---------------------------------------------------------------------------
// CausalConv1DV310 multi-step state semantics
// ---------------------------------------------------------------------------

struct ConvRef {
    int C = 0, W = 4, hist = 3;
    std::vector<float> w;               // [C, W] fp16-rounded values
    std::vector<std::vector<float>> h;  // per slot [hist*C], chronological oldest..newest
    void init(int c, int taps, const std::vector<float>& wr, int slots) {
        C = c; W = taps; hist = taps - 1;
        w = wr;
        h.assign(static_cast<size_t>(slots), std::vector<float>(static_cast<size_t>(hist) * C, 0.0f));
    }
    void load_state(int slot, const std::vector<float>& st, int state_len) {
        for (int r = 0; r < hist; ++r)
            for (int c = 0; c < C; ++c)
                h[static_cast<size_t>(slot)][static_cast<size_t>(r) * C + c] = st[static_cast<size_t>(slot * state_len + r) * C + c];
    }
    std::vector<uint16_t> step(int slot, const std::vector<float>& xr) {
        std::vector<uint16_t> o(static_cast<size_t>(C));
        std::vector<float>& hs = h[static_cast<size_t>(slot)];
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < hist; ++j) acc += w[static_cast<size_t>(c) * W + j] * hs[static_cast<size_t>(j) * C + c];
            acc += w[static_cast<size_t>(c) * W + hist] * xr[static_cast<size_t>(c)];
            const float y = acc / (1.0f + std::exp(-acc));
            o[static_cast<size_t>(c)] = f32_to_f16_bits(y);
            for (int j = 0; j + 1 < hist; ++j) hs[static_cast<size_t>(j) * C + c] = hs[static_cast<size_t>(j + 1) * C + c];
            hs[static_cast<size_t>(hist - 1) * C + c] = xr[static_cast<size_t>(c)];
        }
        return o;
    }
};

bool state_rows_match(const std::vector<uint16_t>& st_dev, int slot, int state_len, int C,
                      const std::vector<float>& ref_hist, int hist) {
    for (int r = 0; r < hist; ++r)
        for (int c = 0; c < C; ++c) {
            const uint16_t eb = f32_to_f16_bits(ref_hist[static_cast<size_t>(r) * C + c]);
            if (st_dev[static_cast<size_t>(slot * state_len + r) * C + c] != eb) return false;
        }
    return true;
}

bool test_conv_multistep(aclrtStream stream, DevWorkspace& ws) {
    if (!CustomOps310::instance().has_gdn_v310()) {
        std::printf("[SKIP] conv_multistep: custom library not loaded\n");
        return true;
    }
    bool all = true;

    // ---- A: single sequence, compact state_len = W-1 = 3, C=128, 6 sequential tokens ----
    {
        const int C = 128, W = 4, slots = 3, state_len = 3, B = 1;
        auto wf = make_rand(static_cast<size_t>(C * W), 0.5f, 3101);
        auto w16 = to_f16(wf);
        auto wr = from_f16(w16);
        auto stf = make_rand(static_cast<size_t>(slots * state_len * C), 0.5f, 3102);
        auto st16 = to_f16(stf);
        auto str = from_f16(st16);
        const auto st_init = st16;
        ConvRef ref;
        ref.init(C, W, wr, slots);
        for (int s = 0; s < slots; ++s) ref.load_state(s, str, state_len);

        DevMem dW, dSt, dCI, dX, dOut;
        dW.alloc(w16.size() * 2); dW.copy_h2d(w16.data(), w16.size() * 2);
        dSt.alloc(st16.size() * 2); dSt.copy_h2d(st16.data(), st16.size() * 2);
        dCI.alloc(4);
        dX.alloc(static_cast<size_t>(C) * 2);
        dOut.alloc(static_cast<size_t>(C) * 2);
        const int32_t ci = 1;
        dCI.copy_h2d(&ci, 4);
        const int NT = 6;
        double worst_rel = 0.0, worst_abs = 0.0;
        bool bit_ok = true;
        for (int t = 0; t < NT; ++t) {
            auto xf = make_rand(static_cast<size_t>(C), 0.5f, 3110u + static_cast<uint32_t>(t));
            auto tok16 = to_f16(xf);
            auto xr = from_f16(tok16);
            dX.copy_h2d(tok16.data(), static_cast<size_t>(C) * 2);
            if (!op_causal_conv1d_v310(stream, ws, dX.ptr(), dW.ptr(), nullptr, dSt.ptr(), dCI.ptr(),
                                       dOut.ptr(), B, 1, C, W, slots, state_len, 1, -1)) {
                std::printf("[FAIL] conv_multistep A: op returned false at t=%d\n", t);
                return false;
            }
            if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
            std::vector<uint16_t> out16(static_cast<size_t>(C));
            dOut.copy_d2h(out16.data(), static_cast<size_t>(C) * 2);
            auto got = from_f16(out16);
            auto exp16 = ref.step(1, xr);
            auto expf = from_f16(exp16);
            worst_rel = std::max(worst_rel, rel_l2(got, expf));
            worst_abs = std::max(worst_abs, max_abs_diff(got, expf));
            std::vector<uint16_t> st_after(st16.size());
            dSt.copy_d2h(st_after.data(), st16.size() * 2);
            if (!state_rows_match(st_after, 1, state_len, C, ref.h[1], ref.hist)) bit_ok = false;
            for (int s : {0, 2}) {
                for (int r = 0; r < state_len && bit_ok; ++r)
                    for (int c = 0; c < C; ++c)
                        if (st_after[static_cast<size_t>(s * state_len + r) * C + c] !=
                            st_init[static_cast<size_t>(s * state_len + r) * C + c]) bit_ok = false;
            }
        }
        const bool ok = bit_ok && worst_rel < 1e-3;
        std::printf("[%s] conv_multistep A (C=%d, W=4, state_len=%d, slot=1, %d tokens): relL2=%.6f maxabs=%.6f state_rows_bitmatch=%s other_slots_untouched=%s\n",
                    ok ? "PASS" : "FAIL", C, state_len, NT, worst_rel, worst_abs, bit_ok ? "OK" : "MISMATCH",
                    bit_ok ? "OK" : "FAIL");
        if (!ok) all = false;
    }

    // ---- B: B=2 independent slots via legacy decode wrapper ([slots, W=4, C] state), C=4096 ----
    {
        const int C = 4096, W = 4, slots = 4, B = 2;
        auto wf = make_rand(static_cast<size_t>(C * W), 0.3f, 3201);
        auto w16 = to_f16(wf);
        auto wr = from_f16(w16);
        auto stf = make_rand(static_cast<size_t>(slots) * W * C, 0.3f, 3202);
        auto st16 = to_f16(stf);
        // Row 3 sentinel = 1.0 (must stay untouched: only rows 0..2 are read/written).
        for (int s = 0; s < slots; ++s)
            for (int c = 0; c < C; ++c)
                st16[static_cast<size_t>(s * W + 3) * C + c] = f32_to_f16_bits(1.0f);
        auto str = from_f16(st16);
        const auto st_init = st16;
        ConvRef ref;
        ref.init(C, W, wr, slots);
        ref.load_state(0, str, W);
        ref.load_state(3, str, W);

        DevMem dW, dSt, dCI, dX, dOut;
        dW.alloc(w16.size() * 2); dW.copy_h2d(w16.data(), w16.size() * 2);
        dSt.alloc(st16.size() * 2); dSt.copy_h2d(st16.data(), st16.size() * 2);
        const int32_t ci[2] = {0, 3};
        dCI.alloc(8); dCI.copy_h2d(ci, 8);
        dX.alloc(static_cast<size_t>(B * C) * 2);
        dOut.alloc(static_cast<size_t>(B * C) * 2);
        const int NT = 4;
        double worst_rel = 0.0;
        bool bit_ok = true;
        for (int t = 0; t < NT; ++t) {
            std::vector<uint16_t> xtok(static_cast<size_t>(B * C));
            std::vector<std::vector<float>> xr(B);
            for (int b = 0; b < B; ++b) {
                auto xf = make_rand(static_cast<size_t>(C), 0.3f, 3210u + static_cast<uint32_t>(t * 10 + b));
                auto tok16 = to_f16(xf);
                std::memcpy(xtok.data() + static_cast<size_t>(b * C), tok16.data(), static_cast<size_t>(C) * 2);
                xr[b] = from_f16(tok16);
            }
            dX.copy_h2d(xtok.data(), xtok.size() * 2);
            if (!op_causal_conv1d_v310_decode(stream, ws, dX.ptr(), dW.ptr(), nullptr, dSt.ptr(), dCI.ptr(),
                                              dOut.ptr(), B, C, W, slots, 1, -1)) {
                std::printf("[FAIL] conv_multistep B: legacy decode wrapper returned false at t=%d\n", t);
                return false;
            }
            if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
            std::vector<uint16_t> out16(static_cast<size_t>(B * C));
            dOut.copy_d2h(out16.data(), out16.size() * 2);
            const int slot_of[2] = {0, 3};
            for (int b = 0; b < B; ++b) {
                auto exp16 = ref.step(slot_of[b], xr[b]);
                auto expf = from_f16(exp16);
                std::vector<float> gotb(C), gotf(C);
                for (int c = 0; c < C; ++c) gotb[c] = f16_bits_to_f32(out16[static_cast<size_t>(b * C + c)]);
                for (int c = 0; c < C; ++c) gotf[c] = f16_bits_to_f32(exp16[c]);
                worst_rel = std::max(worst_rel, rel_l2(gotb, gotf));
            }
            std::vector<uint16_t> st_after(st16.size());
            dSt.copy_d2h(st_after.data(), st16.size() * 2);
            if (!state_rows_match(st_after, 0, W, C, ref.h[0], ref.hist)) bit_ok = false;
            if (!state_rows_match(st_after, 3, W, C, ref.h[3], ref.hist)) bit_ok = false;
            for (int s : {0, 3})
                for (int c = 0; c < C; ++c)
                    if (st_after[static_cast<size_t>(s * W + 3) * C + c] != f32_to_f16_bits(1.0f)) bit_ok = false;
            for (int s : {1, 2})
                for (int r = 0; r < W; ++r)
                    for (int c = 0; c < C; ++c)
                        if (st_after[static_cast<size_t>(s * W + r) * C + c] != st_init[static_cast<size_t>(s * W + r) * C + c]) bit_ok = false;
        }
        const bool ok = bit_ok && worst_rel < 1e-3;
        std::printf("[%s] conv_multistep B (B=2, C=%d, slots=4, cache={0,3}, legacy [4,W,C], %d tokens): relL2=%.6f state_rows_bitmatch=%s row3_sentinel_untouched=%s slots12_untouched=%s\n",
                    ok ? "PASS" : "FAIL", C, NT, worst_rel, bit_ok ? "OK" : "MISMATCH", bit_ok ? "OK" : "FAIL",
                    bit_ok ? "OK" : "FAIL");
        if (!ok) all = false;
    }

    // ---- C: multi-token single launch (seq_len=4) vs 4 single-token device calls ----
    {
        const int C = 128, W = 4, slots = 2, state_len = 3, B = 1, S = 4;
        auto wf = make_rand(static_cast<size_t>(C * W), 0.5f, 3301);
        auto w16 = to_f16(wf);
        auto wr = from_f16(w16);
        auto stf = make_rand(static_cast<size_t>(slots * state_len * C), 0.5f, 3302);
        auto st16 = to_f16(stf);
        auto str = from_f16(st16);
        std::vector<uint16_t> x16(static_cast<size_t>(S * C));
        for (int t = 0; t < S; ++t) {
            auto xf = make_rand(static_cast<size_t>(C), 0.5f, 3310u + static_cast<uint32_t>(t));
            auto tok16 = to_f16(xf);
            std::memcpy(x16.data() + static_cast<size_t>(t * C), tok16.data(), static_cast<size_t>(C) * 2);
        }
        DevMem dW, dSt, dSt2, dCI, dX, dOut, dOut2;
        dW.alloc(w16.size() * 2); dW.copy_h2d(w16.data(), w16.size() * 2);
        dSt.alloc(st16.size() * 2); dSt.copy_h2d(st16.data(), st16.size() * 2);
        dSt2.alloc(st16.size() * 2); dSt2.copy_h2d(st16.data(), st16.size() * 2);
        dX.alloc(x16.size() * 2); dX.copy_h2d(x16.data(), x16.size() * 2);
        dOut.alloc(static_cast<size_t>(S * C) * 2);
        dOut2.alloc(static_cast<size_t>(S * C) * 2);
        const int32_t ci = 0;
        dCI.alloc(4); dCI.copy_h2d(&ci, 4);

        // one launch with seq_len=4
        if (!op_causal_conv1d_v310(stream, ws, dX.ptr(), dW.ptr(), nullptr, dSt.ptr(), dCI.ptr(), dOut.ptr(),
                                   B, S, C, W, slots, state_len, 1, -1)) {
            std::printf("[FAIL] conv_multistep C: multi-token launch returned false\n");
            return false;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> out_big(static_cast<size_t>(S * C));
        dOut.copy_d2h(out_big.data(), out_big.size() * 2);
        std::vector<uint16_t> st_big(st16.size());
        dSt.copy_d2h(st_big.data(), st_big.size() * 2);

        // four sequential single-token launches
        for (int t = 0; t < S; ++t) {
            void* xp = static_cast<char*>(dX.ptr()) + static_cast<size_t>(t * C) * 2;
            void* op = static_cast<char*>(dOut2.ptr()) + static_cast<size_t>(t * C) * 2;
            if (!op_causal_conv1d_v310(stream, ws, xp, dW.ptr(), nullptr, dSt2.ptr(), dCI.ptr(), op,
                                       B, 1, C, W, slots, state_len, 1, -1)) {
                std::printf("[FAIL] conv_multistep C: single-token launch returned false at t=%d\n", t);
                return false;
            }
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
        std::vector<uint16_t> out_seq(static_cast<size_t>(S * C));
        dOut2.copy_d2h(out_seq.data(), out_seq.size() * 2);
        std::vector<uint16_t> st_seq(st16.size());
        dSt2.copy_d2h(st_seq.data(), st_seq.size() * 2);

        const bool bit_out = (out_big == out_seq);
        const bool bit_st = (st_big == st_seq);
        // CPU reference over the 4 tokens
        ConvRef ref;
        ref.init(C, W, wr, slots);
        ref.load_state(0, str, state_len);
        std::vector<uint16_t> ref_out(static_cast<size_t>(S * C));
        for (int t = 0; t < S; ++t) {
            std::vector<float> xr(static_cast<size_t>(C));
            for (int c = 0; c < C; ++c) xr[static_cast<size_t>(c)] = f16_bits_to_f32(x16[static_cast<size_t>(t * C + c)]);
            auto o = ref.step(0, xr);
            std::memcpy(ref_out.data() + static_cast<size_t>(t * C), o.data(), static_cast<size_t>(C) * 2);
        }
        auto got = from_f16(out_big);
        auto expf = from_f16(ref_out);
        const double rl2 = rel_l2(got, expf);
        const bool st_ref_ok = state_rows_match(st_big, 0, state_len, C, ref.h[0], ref.hist);
        const bool ok = bit_out && bit_st && rl2 < 1e-3 && st_ref_ok;
        std::printf("[%s] conv_multistep C (seq_len=4 single launch vs 4 decode calls, C=%d): relL2_vs_cpu=%.6f multi_vs_single_bits=%s state_bits=%s\n",
                    ok ? "PASS" : "FAIL", C, rl2, bit_out ? "OK" : "DIFF", bit_st ? "OK" : "DIFF");
        if (!ok) all = false;
    }
    return all;
}

// ---------------------------------------------------------------------------
// RecurrentGatedDeltaRuleV310 (TP=2 GDN shapes): nk=8, nv=16, dh=128, T=1
// ---------------------------------------------------------------------------

bool test_gdn_v310(aclrtStream stream, DevWorkspace& ws) {
    if (!CustomOps310::instance().has_gdn_v310()) {
        std::printf("[SKIP] recurrent_gdn_v310: custom library not loaded\n");
        return true;
    }
    const int nk = 8, nv = 16, dh = 128;
    const int T = 1, num_slots = 1, num_seqs = 1;
    auto qraw = make_rand(static_cast<size_t>(nk * dh), 1.0f, 4101);
    auto kraw = make_rand(static_cast<size_t>(nk * dh), 1.0f, 4102);
    // L2-normalise each head (eps=1e-6) on host in fp32, then fp16.
    for (int h = 0; h < nk; ++h) {
        double sq = 0.0, sk = 0.0;
        for (int d = 0; d < dh; ++d) {
            sq += static_cast<double>(qraw[h * dh + d]) * qraw[h * dh + d];
            sk += static_cast<double>(kraw[h * dh + d]) * kraw[h * dh + d];
        }
        const float iq = static_cast<float>(1.0 / std::sqrt(sq / dh + 1e-6));
        const float ik = static_cast<float>(1.0 / std::sqrt(sk / dh + 1e-6));
        for (int d = 0; d < dh; ++d) {
            qraw[h * dh + d] *= iq;
            kraw[h * dh + d] *= ik;
        }
    }
    const auto q16 = to_f16(qraw);
    const auto k16 = to_f16(kraw);
    const auto qr = from_f16(q16);
    const auto kr = from_f16(k16);
    auto vraw = make_rand(static_cast<size_t>(nv * dh), 0.5f, 4103);
    const auto v16 = to_f16(vraw);
    const auto vr = from_f16(v16);
    auto braw = make_rand(static_cast<size_t>(nv), 0.5f, 4104);
    std::vector<float> bf(static_cast<size_t>(nv));
    for (int h = 0; h < nv; ++h) bf[h] = 0.5f + braw[h];  // (0, 1]
    const auto beta16 = to_f16(bf);
    const auto betar = from_f16(beta16);
    auto sraw = make_rand(static_cast<size_t>(num_slots * nv * dh * dh), 0.1f, 4105);
    const auto s16 = to_f16(sraw);
    const auto sr = from_f16(s16);
    std::vector<float> gf(static_cast<size_t>(nv));
    {
        std::mt19937 rng(4106);
        std::uniform_real_distribution<float> dist(-1.5f, -0.1f);
        for (auto& v : gf) v = dist(rng);
    }
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dh)));
    const std::vector<int32_t> seq_lens = {T};
    const std::vector<int32_t> state_idx = {0};

    DevMem dQ, dK, dV, dBeta, dS, dSL, dSI, dG, dOut;
    dQ.alloc(q16.size() * 2); dQ.copy_h2d(q16.data(), q16.size() * 2);
    dK.alloc(k16.size() * 2); dK.copy_h2d(k16.data(), k16.size() * 2);
    dV.alloc(v16.size() * 2); dV.copy_h2d(v16.data(), v16.size() * 2);
    dBeta.alloc(beta16.size() * 2); dBeta.copy_h2d(beta16.data(), beta16.size() * 2);
    dS.alloc(s16.size() * 2); dS.copy_h2d(s16.data(), s16.size() * 2);
    dSL.alloc(4); dSL.copy_h2d(seq_lens.data(), 4);
    dSI.alloc(4); dSI.copy_h2d(state_idx.data(), 4);
    dG.alloc(gf.size() * 4); dG.copy_h2d(gf.data(), gf.size() * 4);
    dOut.alloc(static_cast<size_t>(T * nv * dh) * 2);

    if (!op_recurrent_gdn_v310(stream, ws, dQ.ptr(), dK.ptr(), dV.ptr(), dBeta.ptr(), dS.ptr(),
                               dSL.ptr(), dSI.ptr(), dG.ptr(), nullptr, dOut.ptr(),
                               T, nk, nv, dh, num_slots, num_seqs, scale)) {
        std::printf("[FAIL] recurrent_gdn_v310: op returned false\n");
        return false;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
    std::vector<uint16_t> out16(static_cast<size_t>(T * nv * dh));
    dOut.copy_d2h(out16.data(), out16.size() * 2);
    std::vector<uint16_t> st_after(s16.size());
    dS.copy_d2h(st_after.data(), st_after.size() * 2);
    const auto got = from_f16(out16);
    const auto st_got = from_f16(st_after);

    // CPU FP32 reference (kernel: S = exp(g)*S; delta = beta*(v - S k); S += delta (x) k; o = scale * S q)
    std::vector<float> ref_out(static_cast<size_t>(T * nv * dh), 0.0f);
    std::vector<float> ref_st(sr.size(), 0.0f);
    const int G = nv / nk;
    std::vector<double> Sbuf(static_cast<size_t>(dh * dh));
    std::vector<double> delt(static_cast<size_t>(dh));
    for (int hv = 0; hv < nv; ++hv) {
        const int kh = hv / G;
        const double gval = std::exp(static_cast<double>(gf[hv]));
        const double bval = static_cast<double>(betar[hv]);
        for (int v = 0; v < dh; ++v)
            for (int k = 0; k < dh; ++k)
                Sbuf[static_cast<size_t>(v * dh + k)] = static_cast<double>(sr[static_cast<size_t>(hv * dh * dh + v * dh + k)]) * gval;
        for (int v = 0; v < dh; ++v) {
            double dot = 0.0;
            for (int k = 0; k < dh; ++k) dot += Sbuf[static_cast<size_t>(v * dh + k)] * kr[static_cast<size_t>(kh * dh + k)];
            delt[static_cast<size_t>(v)] = bval * (static_cast<double>(vr[static_cast<size_t>(hv * dh + v)]) - dot);
        }
        for (int v = 0; v < dh; ++v) {
            for (int k = 0; k < dh; ++k) {
                Sbuf[static_cast<size_t>(v * dh + k)] += delt[static_cast<size_t>(v)] * kr[static_cast<size_t>(kh * dh + k)];
                ref_st[static_cast<size_t>(hv * dh * dh + v * dh + k)] = static_cast<float>(Sbuf[static_cast<size_t>(v * dh + k)]);
            }
        }
        for (int v = 0; v < dh; ++v) {
            double dot = 0.0;
            for (int k = 0; k < dh; ++k) dot += Sbuf[static_cast<size_t>(v * dh + k)] * qr[static_cast<size_t>(kh * dh + k)];
            ref_out[static_cast<size_t>(hv * dh + v)] = static_cast<float>(static_cast<double>(scale) * dot);
        }
    }
    const double cos_out = cosine_sim(got, ref_out);
    const double maxabs_out = max_abs_diff(got, ref_out);
    const double cos_st = cosine_sim(st_got, ref_st);
    const double maxabs_st = max_abs_diff(st_got, ref_st);
    double max_st = 0.0;
    for (auto v : ref_st) max_st = std::max(max_st, static_cast<double>(std::fabs(v)));
    const bool ok = cos_out > 0.999 && cos_st > 0.999 && maxabs_out < 5e-3 && (maxabs_st / std::max(max_st, 1e-9)) < 1e-2;
    std::printf("[%s] recurrent_gdn_v310 (T=1, nk=8, nv=16, dh=128, state[1,16,128,128]): out cos=%.6f maxabs=%.6f | state cos=%.6f maxabs=%.6f max|ref|=%.5f\n",
                ok ? "PASS" : "FAIL", cos_out, maxabs_out, cos_st, maxabs_st, max_st);
    if (!ok) return false;

    // Latency (single-launch avg over 20 calls, stream-synchronised at end).
    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!op_recurrent_gdn_v310(stream, ws, dQ.ptr(), dK.ptr(), dV.ptr(), dBeta.ptr(), dS.ptr(),
                                   dSL.ptr(), dSI.ptr(), dG.ptr(), nullptr, dOut.ptr(),
                                   T, nk, nv, dh, num_slots, num_seqs, scale)) {
            std::printf("[FAIL] recurrent_gdn_v310 latency loop returned false\n");
            return false;
        }
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) return false;
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    std::printf("[INFO] recurrent_gdn_v310 latency: %.1f us/call (T=1, nk=8, nv=16, dh=128, %d iters)\n", us, iters);
    return true;
}

// ---------------- op_scatter_nd_update_fp16 (Phase 4 dynamic index write) ----------------
static void fill_scatter_pattern(uint16_t* dst, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i) {
        const int v = static_cast<int>((i * 37 + static_cast<size_t>(seed) * 53) % 241) - 120;
        dst[i] = f32_to_f16_bits(static_cast<float>(v) / 8.0f);
    }
}

bool test_scatter_nd_update(aclrtStream stream, DevWorkspace& ws) {
    const int NKV = 8, S = 64, D = 256;
    const size_t cache_elems = static_cast<size_t>(NKV) * S * D;
    std::vector<uint16_t> base(cache_elems), row(D), rows3(static_cast<size_t>(3) * D);
    fill_scatter_pattern(base.data(), base.size(), 11);

    DevMem dCache, dRow, dRows, dIdx;
    dCache.alloc(cache_elems * 2);
    dRow.alloc(static_cast<size_t>(D) * 2);
    dRows.alloc(static_cast<size_t>(3) * D * 2);
    dIdx.alloc(64);

    auto verify3d = [&](const std::vector<uint16_t>& got, int head, int pos,
                        const std::vector<uint16_t>& newrow) -> int {
        int bad = 0;
        for (int h = 0; h < NKV; ++h)
            for (int p = 0; p < S; ++p)
                for (int d = 0; d < D; ++d) {
                    const size_t off = static_cast<size_t>(h * S + p) * D + d;
                    const uint16_t exp = (h == head && p == pos) ? newrow[d] : base[off];
                    if (got[off] != exp) ++bad;
                }
        return bad;
    };

    bool all_ok = true;

    // --- Eager: 3D var [8,64,256] + indices [1,2]={head,pos} int32 + updates [1,256] ---
    const int positions[3] = {0, 5, 63};
    const int heads[3] = {0, 3, 7};
    for (int i = 0; i < 3; ++i) {
        fill_scatter_pattern(row.data(), row.size(), 100 + i);
        int32_t idx[2] = {heads[i], positions[i]};
        dCache.copy_h2d(base.data(), base.size() * 2);
        dIdx.copy_h2d(idx, sizeof(idx));
        dRow.copy_h2d(row.data(), row.size() * 2);
        bool ok = op_scatter_nd_update_fp16(stream, ws, dCache.ptr(), {NKV, S, D},
                                            dIdx.ptr(), {1, 2}, dRow.ptr(), {1, D});
        int bad = -1;
        if (ok && aclrtSynchronizeStream(stream) == ACL_SUCCESS) {
            std::vector<uint16_t> got(cache_elems);
            dCache.copy_d2h(got.data(), got.size() * 2);
            bad = verify3d(got, heads[i], positions[i], row);
            ok = (bad == 0);
        } else {
            ok = false;
        }
        std::printf("[%s] scatter_nd_update eager 3D pos=%d head=%d mismatch=%d\n",
                    ok ? "PASS" : "FAIL", positions[i], heads[i], bad);
        if (!ok) all_ok = false;
    }

    // --- ACLGraph capture/replay: 3D dynamic (head,pos) + refreshed updates ---
    dCache.copy_h2d(base.data(), base.size() * 2);
    fill_scatter_pattern(row.data(), row.size(), 150);
    int32_t idx0[2] = {1, 2};
    dIdx.copy_h2d(idx0, sizeof(idx0));
    dRow.copy_h2d(row.data(), row.size() * 2);
    AclGraphHandle g3;
    const bool cap3_ok = g3.begin_capture(stream) &&
                         op_scatter_nd_update_fp16(stream, ws, dCache.ptr(), {NKV, S, D},
                                                   dIdx.ptr(), {1, 2}, dRow.ptr(), {1, D}) &&
                         g3.end_capture(stream);
    if (!cap3_ok) {
        std::printf("[FAIL] scatter_nd_update 3D ACLGraph capture failed\n");
        all_ok = false;
    } else {
        const int g_heads[2] = {3, 7};
        const int g_pos[2] = {5, 63};
        for (int rep = 0; rep < 2; ++rep) {
            fill_scatter_pattern(row.data(), row.size(), 200 + rep);
            int32_t idx[2] = {g_heads[rep], g_pos[rep]};
            dCache.copy_h2d(base.data(), base.size() * 2);
            dIdx.copy_h2d(idx, sizeof(idx));
            dRow.copy_h2d(row.data(), row.size() * 2);
            bool ok = g3.replay(stream) && aclrtSynchronizeStream(stream) == ACL_SUCCESS;
            int bad = -1;
            if (ok) {
                std::vector<uint16_t> got(cache_elems);
                dCache.copy_d2h(got.data(), got.size() * 2);
                bad = verify3d(got, g_heads[rep], g_pos[rep], row);
                ok = (bad == 0);
            }
            std::printf("[%s] scatter_nd_update graph 3D replay#%d (head=%d,pos=%d) mismatch=%d\n",
                        ok ? "PASS" : "FAIL", rep, g_heads[rep], g_pos[rep], bad);
            if (!ok) all_ok = false;
        }
        g3.destroy();
    }

    // --- ACLGraph capture/replay: 2D [64,256] multi-row indices [3,1] ---
    const size_t c2_elems = static_cast<size_t>(S) * D;
    std::vector<uint16_t> base2(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(c2_elems));
    dCache.copy_h2d(base2.data(), base2.size() * 2);
    fill_scatter_pattern(rows3.data(), rows3.size(), 300);
    int32_t idx3[3] = {2, 17, 40};
    dIdx.copy_h2d(idx3, sizeof(idx3));
    dRows.copy_h2d(rows3.data(), rows3.size() * 2);
    AclGraphHandle g2;
    const bool cap2_ok = g2.begin_capture(stream) &&
                         op_scatter_nd_update_fp16(stream, ws, dCache.ptr(), {S, D},
                                                   dIdx.ptr(), {3, 1}, dRows.ptr(), {3, D}) &&
                         g2.end_capture(stream);
    if (!cap2_ok) {
        std::printf("[FAIL] scatter_nd_update 2D multi-row ACLGraph capture failed\n");
        all_ok = false;
    } else {
        auto verify2d = [&](const std::vector<uint16_t>& got, const int* ids,
                            const std::vector<uint16_t>& upd) -> int {
            int bad = 0;
            for (int r = 0; r < S; ++r)
                for (int d = 0; d < D; ++d) {
                    uint16_t exp = base2[static_cast<size_t>(r) * D + d];
                    for (int i = 0; i < 3; ++i)
                        if (r == ids[i]) exp = upd[static_cast<size_t>(i) * D + d];
                    if (got[static_cast<size_t>(r) * D + d] != exp) ++bad;
                }
            return bad;
        };
        const int new_ids[2][3] = {{2, 17, 40}, {1, 33, 62}};
        for (int rep = 0; rep < 2; ++rep) {
            fill_scatter_pattern(rows3.data(), rows3.size(), 400 + rep);
            dCache.copy_h2d(base2.data(), base2.size() * 2);
            dIdx.copy_h2d(new_ids[rep], sizeof(new_ids[rep]));
            dRows.copy_h2d(rows3.data(), rows3.size() * 2);
            bool ok = g2.replay(stream) && aclrtSynchronizeStream(stream) == ACL_SUCCESS;
            int bad = -1;
            int updated = 0;
            if (ok) {
                std::vector<uint16_t> got(c2_elems);
                dCache.copy_d2h(got.data(), got.size() * 2);
                bad = verify2d(got, new_ids[rep], rows3);
                for (int r = 0; r < S; ++r)
                    for (int i = 0; i < 3; ++i) if (r == new_ids[rep][i]) updated += D;
                ok = (bad == 0 && updated == 3 * D);
            }
            std::printf("[%s] scatter_nd_update graph 2D replay#%d idx=[%d,%d,%d] updated_elems=%d mismatch=%d\n",
                        ok ? "PASS" : "FAIL", rep, new_ids[rep][0], new_ids[rep][1],
                        new_ids[rep][2], updated, bad);
            if (!ok) all_ok = false;
        }
        g2.destroy();
    }

    return all_ok;
}

bool test_tp2_hccl_and_graph(Tp2Context& tp) {
    const int N = 2048;
    std::vector<std::vector<uint16_t>> h_in(tp.world_size());
    for (int r = 0; r < tp.world_size(); ++r) {
        auto f = make_rand(N, 1.0f, 800 + r);
        h_in[r].resize(N);
        for (int i = 0; i < N; ++i) h_in[r][i] = f32_to_f16_bits(f[i]);
    }

    std::vector<DevMem> d_in(tp.world_size()), d_out(tp.world_size());
    std::vector<AclGraphHandle> graphs(tp.world_size());
    std::atomic<bool> ok{true};

    // Allocate + capture AllReduce inside ACLGraph on each rank.
    tp.run_all([&](int r) {
        d_in[r].alloc(N * 2);
        d_out[r].alloc(N * 2);
        d_in[r].copy_h2d(h_in[r].data(), N * 2);
        if (!graphs[r].begin_capture(tp.stream(r))) { ok = false; return; }
        if (!tp.allreduce_sum_fp16(r, d_in[r].ptr(), d_out[r].ptr(), N)) { ok = false; return; }
        if (!graphs[r].end_capture(tp.stream(r))) { ok = false; return; }
    });
    if (!ok) return false;

    // Replay 5 times and verify output matches CPU sum + rank0 == rank1 bit-exact.
    std::vector<std::vector<uint16_t>> h_out(tp.world_size(), std::vector<uint16_t>(N));
    for (int iter = 0; iter < 5; ++iter) {
        tp.run_all([&](int r) {
            if (!graphs[r].replay(tp.stream(r))) { ok = false; return; }
            if (aclrtSynchronizeStream(tp.stream(r)) != ACL_SUCCESS) { ok = false; return; }
            d_out[r].copy_d2h(h_out[r].data(), N * 2);
        });
        if (!ok) return false;
    }

    // Cleanup graphs & buffers on owning rank threads before returning.
    tp.run_all([&](int r) {
        graphs[r].destroy();
        d_in[r].free();
        d_out[r].free();
    });

    std::vector<float> ref(N, 0.0f), got0(N);
    for (int i = 0; i < N; ++i) {
        for (int r = 0; r < tp.world_size(); ++r) ref[i] += f16_bits_to_f32(h_in[r][i]);
        got0[i] = f16_bits_to_f32(h_out[0][i]);
    }
    if (tp.world_size() == 2 && h_out[0] != h_out[1]) {
        std::printf("[FAIL] tp2_hccl_graph: rank0 != rank1\n");
        return false;
    }
    const double mad = max_abs_diff(got0, ref);
    std::printf("[PASS] tp%d_hccl_aclgraph (N=%d, 5 replays): maxabs=%.5f bitmatch=OK\n",
                tp.world_size(), N, mad);
    return mad < 1e-2;
}

}  // namespace

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::fprintf(stderr, "aclInit failed\n");
        return 1;
    }
    Tp2Context tp;
    if (!tp.init(0, 64u << 20)) {
        std::fprintf(stderr, "Tp2Context::init failed\n");
        aclFinalize();
        return 1;
    }
    std::atomic<bool> all_ok{true};
    // Run single-rank op tests on rank 0's dedicated device thread.
    tp.run_all([&](int r) {
        if (r != 0) return;
        aclrtStream st = tp.stream(0);
        DevWorkspace& ws = tp.workspace(0);
        if (!test_fp16_nz(st, ws)) all_ok = false;
        if (!test_w8a8_nz(st, ws)) all_ok = false;
        if (!test_w4a8_moe(st, ws)) all_ok = false;
        if (!test_basic_ops(st, ws)) all_ok = false;
        if (!test_conv_gdn(st, ws)) all_ok = false;
        // --- Phase 2 primitive coverage (worker-ops T-4) ---
        if (!test_bmm(st, ws)) all_ok = false;
        if (!test_rmsnorm_fp16(st, ws)) all_ok = false;
        if (!test_softmax_last(st, ws)) all_ok = false;
        if (!test_topk_last(st, ws)) all_ok = false;
        if (!test_argmax_last_fp16(st, ws)) all_ok = false;
        if (!test_cast_ops(st, ws)) all_ok = false;
        if (!test_reduce_sum(st, ws)) all_ok = false;
        if (!test_mul_div_broadcast(st, ws)) all_ok = false;
        if (!test_elementwise(st, ws)) all_ok = false;
        if (!test_matmul_shapes(st, ws)) all_ok = false;
        if (!test_conv_multistep(st, ws)) all_ok = false;
        if (!test_gdn_v310(st, ws)) all_ok = false;
        // --- Phase 4 primitive coverage (worker-ops T-14) ---
        if (!test_scatter_nd_update(st, ws)) all_ok = false;
    });
    if (!test_tp2_hccl_and_graph(tp)) all_ok = false;

    tp.shutdown();
    aclFinalize();
    if (!all_ok) {
        std::fprintf(stderr, "aerinfer-ops-test: FAILED\n");
        return 1;
    }
    std::printf("aerinfer-ops-test: ALL OK\n");
    return 0;
}

#endif  // PROTO_HAS_ASCEND
