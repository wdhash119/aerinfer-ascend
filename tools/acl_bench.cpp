// tools/acl_bench.cpp — Ascend 310P micro-benchmarks for the small-shape
// device path used during decode:
//   * matmul_f16_a latency (fixed call overhead included) at decode shapes
//     (m, k, n=1) used by Qwen4 matmul_w / hc / moe.
//   * upload_f16 end-to-end throughput for 2MB / 4MB host tensors, plus raw
//     pinned H2D copy bandwidth for comparison.
#include "proto/common.h"
#include "proto/device.h"

#ifdef PROTO_HAS_ASCEND
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnnop/aclnn_matmul.h"
#include <sched.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace proto;

namespace {

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

using clk = std::chrono::steady_clock;

#ifdef PROTO_HAS_ASCEND
// ---- weight-layout microbenchmark helpers (T-14, optional --layout) --------
// Compares the current layout A: device weight W[out,in] (fp16) x host
// X^T[in,T] -> C[out,T] -> host transpose, against layout B: device weight
// Wt[in,out] (fp16) x host X[T,in] -> Y[T,out] (no host transpose), including
// every per-call cost (host prep/convert, blocking H2D, tensor creation,
// GetWorkspaceSize, aclnnMatmul, stream-query polling wait, blocking D2H,
// host convert/transpose). Only run when --layout is passed.
struct LayoutBufs {
    void* dW = nullptr;
    void* dWt = nullptr;
    void* dIn = nullptr;
    void* dOut = nullptr;
    void* dWs = nullptr;
    size_t dWCap = 0, dWtCap = 0, dInCap = 0, dOutCap = 0, dWsCap = 0;
    uint16_t* pinIn = nullptr;
    uint16_t* pinOut = nullptr;
    size_t pinInCap = 0, pinOutCap = 0;
    ~LayoutBufs() {
        if (dW) aclrtFree(dW);
        if (dWt) aclrtFree(dWt);
        if (dIn) aclrtFree(dIn);
        if (dOut) aclrtFree(dOut);
        if (dWs) aclrtFree(dWs);
        if (pinIn) aclrtFreeHost(pinIn);
        if (pinOut) aclrtFreeHost(pinOut);
    }
    void* ensureDev(void*& p, size_t& cap, size_t bytes) {
        if (cap < bytes) {
            if (p) aclrtFree(p);
            p = nullptr;
            if (aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) p = nullptr;
            cap = p ? bytes : 0;
        }
        return p;
    }
    uint16_t* ensurePin(uint16_t*& p, size_t& cap, size_t bytes) {
        if (cap < bytes) {
            if (p) aclrtFreeHost(p);
            p = nullptr;
            void* np = nullptr;
            if (aclrtMallocHost(&np, bytes) != ACL_ERROR_NONE) np = nullptr;
            p = static_cast<uint16_t*>(np);
            cap = p ? bytes : 0;
        }
        return p;
    }
};

static inline uint16_t layout_f2h(float f) {
    const __fp16 h = static_cast<__fp16>(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
static inline float layout_h2f(uint16_t b) {
    __fp16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
}

static aclError layout_wait_stream() {
    constexpr int kMaxPolls = 65536;  // ~90 ms bound, same as AscendBackend
    for (int i = 0; i < kMaxPolls; ++i) {
        aclrtStreamStatus st = ACL_STREAM_STATUS_NOT_READY;
        if (aclrtStreamQuery(nullptr, &st) != ACL_ERROR_NONE) break;
        if (st == ACL_STREAM_STATUS_COMPLETE) return ACL_ERROR_NONE;
        if ((i & 31) == 31) sched_yield();
    }
    return aclrtSynchronizeStream(nullptr);
}

// One matmul with full production-equivalent per-call overhead.
// transposed=false: A layout W[out,in] * B[in,T] -> C[out,T] -> Y[T,out] transpose.
// transposed=true : B layout X[T,in] * Wt[in,out] -> Y[T,out] direct.
// ph (9 accumulators): prep,h2d,maket,getws,launch,wait,d2h,conv,total (us).
static bool layout_call(bool transposed, int out, int in, int T, void* dW,
                        const float* X, float* Y, LayoutBufs& b, float* stage,
                        uint16_t* bitsOut, double* ph) {
    const size_t inBytes = static_cast<size_t>(in) * T * 2;
    const size_t outBytes = static_cast<size_t>(out) * T * 2;
    uint16_t* pinIn = b.ensurePin(b.pinIn, b.pinInCap, inBytes);
    uint16_t* pinOut = b.ensurePin(b.pinOut, b.pinOutCap, outBytes);
    void* dIn = b.ensureDev(b.dIn, b.dInCap, inBytes);
    void* dOut = b.ensureDev(b.dOut, b.dOutCap, outBytes);
    if (!pinIn || !pinOut || !dIn || !dOut) return false;
    auto tick = [&](int k, clk::time_point& t0) {
        if (ph) { const auto now = clk::now(); ph[k] += std::chrono::duration<double, std::micro>(now - t0).count(); t0 = now; }
    };
    const auto start = clk::now();
    auto p0 = start;
    // ---- host prep ----
    if (!transposed) {
        for (int t = 0; t < T; ++t) {
            const float* xr = X + static_cast<size_t>(t) * in;
            for (int i = 0; i < in; ++i) stage[static_cast<size_t>(i) * T + t] = xr[i];
        }
        const size_t bn = static_cast<size_t>(in) * T;
        for (size_t i = 0; i < bn; ++i) pinIn[i] = layout_f2h(stage[i]);
    } else {
        const size_t bn = static_cast<size_t>(in) * T;
        for (size_t i = 0; i < bn; ++i) pinIn[i] = layout_f2h(X[i]);
    }
    tick(0, p0);
    if (aclrtMemcpy(dIn, inBytes, pinIn, inBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE) return false;
    tick(1, p0);
    aclTensor *tA = nullptr, *tB = nullptr, *tC = nullptr;
    int64_t dA[2], sA[2], dB[2], sB[2], dC[2], sC[2];
    if (!transposed) {
        dA[0] = out; dA[1] = in; sA[0] = in; sA[1] = 1;
        dB[0] = in; dB[1] = T; sB[0] = T; sB[1] = 1;
        dC[0] = out; dC[1] = T; sC[0] = T; sC[1] = 1;
        tA = aclCreateTensor(dA, 2, ACL_FLOAT16, sA, 0, ACL_FORMAT_ND, dA, 2, dW);
        tB = aclCreateTensor(dB, 2, ACL_FLOAT16, sB, 0, ACL_FORMAT_ND, dB, 2, dIn);
        tC = aclCreateTensor(dC, 2, ACL_FLOAT16, sC, 0, ACL_FORMAT_ND, dC, 2, dOut);
    } else {
        dA[0] = T; dA[1] = in; sA[0] = in; sA[1] = 1;
        dB[0] = in; dB[1] = out; sB[0] = out; sB[1] = 1;
        dC[0] = T; dC[1] = out; sC[0] = out; sC[1] = 1;
        tA = aclCreateTensor(dA, 2, ACL_FLOAT16, sA, 0, ACL_FORMAT_ND, dA, 2, dIn);
        tB = aclCreateTensor(dB, 2, ACL_FLOAT16, sB, 0, ACL_FORMAT_ND, dB, 2, dW);
        tC = aclCreateTensor(dC, 2, ACL_FLOAT16, sC, 0, ACL_FORMAT_ND, dC, 2, dOut);
    }
    if (!tA || !tB || !tC) {
        if (tA) aclDestroyTensor(tA);
        if (tB) aclDestroyTensor(tB);
        if (tC) aclDestroyTensor(tC);
        return false;
    }
    tick(2, p0);
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus st = aclnnMatmulGetWorkspaceSize(tA, tB, tC, 0, &ws, &ex);
    if (st != 0) {
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return false;
    }
    void* dws = b.ensureDev(b.dWs, b.dWsCap, ws > 16 ? static_cast<size_t>(ws) : 16);
    if (!dws) { aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC); return false; }
    tick(3, p0);
    st = aclnnMatmul(dws, ws, ex, nullptr);
    if (st != 0) {
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return false;
    }
    tick(4, p0);
    aclError werr = layout_wait_stream();
    tick(5, p0);
    aclError cerr = (werr == ACL_ERROR_NONE)
        ? aclrtMemcpy(pinOut, outBytes, dOut, outBytes, ACL_MEMCPY_DEVICE_TO_HOST)
        : werr;
    tick(6, p0);
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    if (cerr != ACL_ERROR_NONE) return false;
    if (bitsOut) std::memcpy(bitsOut, pinOut, outBytes);
    const size_t cn = static_cast<size_t>(out) * T;
    if (!transposed) {
        for (size_t i = 0; i < cn; ++i) stage[i] = layout_h2f(pinOut[i]);
        for (int t = 0; t < T; ++t) {
            float* yt = Y + static_cast<size_t>(t) * out;
            for (int o = 0; o < out; ++o) yt[o] = stage[static_cast<size_t>(o) * T + t];
        }
    } else {
        for (size_t i = 0; i < cn; ++i) Y[i] = layout_h2f(pinOut[i]);
    }
    tick(7, p0);
    if (ph) ph[8] += std::chrono::duration<double, std::micro>(clk::now() - start).count();
    return true;
}

// Run the layout comparison for the decode/prefill shapes and print medians.
static void bench_weight_layout(int iters, int det_iters) {
    std::printf("\n== weight layout comparison (A=W[out,in] x X^T + host transpose, B=X x Wt[in,out] direct) ==\n");
    std::printf("   full per-call cost incl. host prep/convert, blocking H2D, tensor/ws, launch, poll wait, D2H, convert\n");
    struct LShape { int out, in; const char* name; };
    const LShape shapes[] = {
        {248320, 2048, "head"}, {12288, 2048, "gdn_qkvz"}, {2048, 4096, "gdn_sout"},
        {8192, 2048, "qsa_q"}, {512, 2048, "moe_shexp"},
    };
    const int Ts[] = {1, 5};
    LayoutBufs b;
    std::mt19937 rng(4321);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const auto& s : shapes) {
        const size_t wn = static_cast<size_t>(s.out) * s.in;
        std::vector<uint16_t> W(wn), Wt(wn);
        uint32_t r = static_cast<uint32_t>(s.out * 131 + s.in) | 1u;
        auto nxt = [&]() { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
        for (size_t i = 0; i < wn; ++i) {
            const float v = ((nxt() & 7u) ? dist(rng) : ((static_cast<float>(nxt() % 2001u) - 1000.0f) / 500.0f));
            W[i] = layout_f2h(v);
        }
        for (int o = 0; o < s.out; ++o)
            for (int k = 0; k < s.in; ++k) Wt[static_cast<size_t>(k) * s.out + o] = W[static_cast<size_t>(o) * s.in + k];
        const size_t wbytes = wn * 2;
        b.ensureDev(b.dW, b.dWCap, wbytes);
        b.ensureDev(b.dWt, b.dWtCap, wbytes);
        if (!b.dW || !b.dWt) { std::printf("%s: device alloc failed\n", s.name); return; }
        if (aclrtMemcpy(b.dW, wbytes, W.data(), wbytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE ||
            aclrtMemcpy(b.dWt, wbytes, Wt.data(), wbytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE) {
            std::printf("%s: weight H2D failed\n", s.name);
            return;
        }
        std::vector<uint16_t>().swap(W);
        std::vector<uint16_t>().swap(Wt);
        std::printf("\nshape %-10s out=%d in=%d (%.1f MiB fp16)\n", s.name, s.out, s.in, wbytes / 1048576.0);
        std::printf("%-3s %-8s %10s %10s %10s %10s | %7s %7s %7s %7s %7s %7s %7s  %s\n",
                    "T", "layout", "median_us", "mean_us", "min_us", "p90_us", "prep", "h2d", "getws", "launch", "wait", "d2h", "conv", "det");
        for (int T : Ts) {
            const size_t xn = static_cast<size_t>(T) * s.in;
            const size_t yn = static_cast<size_t>(T) * s.out;
            std::vector<float> X(xn);
            uint32_t xr = static_cast<uint32_t>(T * 997 + s.out) | 1u;
            for (auto& v : X) {
                xr ^= xr << 13; xr ^= xr >> 17; xr ^= xr << 5;
                v = ((xr & 0x8000u) ? -1.0f : 1.0f) * (0.25f + static_cast<float>(xr % 512u) / 1024.0f);
            }
            std::vector<float> Y(yn);
            std::vector<float> stage(std::max(xn, yn));
            std::vector<uint16_t> bits(yn), refBits(yn);
            for (int tr = 0; tr < 2; ++tr) {
                const bool transposed = tr == 1;
                void* dWuse = transposed ? b.dWt : b.dW;
                bool ok = true;
                for (int w = 0; w < 3 && ok; ++w)
                    ok = layout_call(transposed, s.out, s.in, T, dWuse, X.data(), Y.data(), b, stage.data(), nullptr, nullptr);
                if (!ok) { std::printf("%-3d %-8s FAILED\n", T, transposed ? "B_trans" : "A_cur"); continue; }
                std::vector<double> us;
                double ph[9] = {0};
                int mism = 0;
                const int nrun = std::max(1, std::min(iters, det_iters > 0 ? det_iters : iters));
                for (int it = 0; it < nrun; ++it) {
                    const auto t0 = clk::now();
                    ok = layout_call(transposed, s.out, s.in, T, dWuse, X.data(), Y.data(), b, stage.data(), bits.data(), ph);
                    us.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
                    if (!ok) break;
                    if (it == 0) refBits = bits;
                    else if (bits != refBits) ++mism;
                }
                if (!ok) { std::printf("%-3d %-8s FAILED mid-run\n", T, transposed ? "B_trans" : "A_cur"); continue; }
                std::vector<double> srt = us;
                std::sort(srt.begin(), srt.end());
                const double med = median_of(us);
                double mean = 0.0;
                for (double v : us) mean += v;
                mean /= static_cast<double>(us.size());
                const double mn = srt.front();
                const double p90 = srt[static_cast<size_t>(0.9 * static_cast<double>(srt.size() - 1))];
                std::printf("%-3d %-8s %10.1f %10.1f %10.1f %10.1f | %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f  %d/%d\n",
                            T, transposed ? "B_trans" : "A_cur", med, mean, mn, p90,
                            ph[0] / nrun, ph[1] / nrun, ph[3] / nrun, ph[4] / nrun,
                            ph[5] / nrun, ph[6] / nrun, ph[7] / nrun, nrun - mism, nrun);
            }
        }
    }
}
#endif  // PROTO_HAS_ASCEND

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::printf("Usage: aerinfer-acl-bench [--iters N] [--det N] [--shape MxKxN] [--layout]\n");
            return 0;
        }
    }
    int iters = 200;
    int det_iters = 100;
    bool layout_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--det" && i + 1 < argc) det_iters = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--layout") layout_bench = true;
    }
    // Optional filter: only benchmark the matmul_f16_a shape "m,k,n" (e.g.
    // --shape 16x16x1). Used to read PROTO_OP_PROF stage timings per shape.
    int only_m = 0, only_k = 0, only_n = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shape" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%dx%dx%d", &only_m, &only_k, &only_n) != 3) {
                std::fprintf(stderr, "acl-bench: --shape expects MxKxN (e.g. 16x16x1)\n");
                return 2;
            }
        }
    }

    auto asc = device::make_ascend_backend();
    if (!asc) {
        std::fprintf(stderr, "acl-bench: no Ascend backend (ACL missing or no device)\n");
        return 2;
    }
    if (!asc->init(0)) {
        std::fprintf(stderr, "acl-bench: ascend init failed\n");
        return 2;
    }
    std::printf("backend: %s  iters=%d\n", asc->name().c_str(), iters);

    std::mt19937 rng(4321);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // ---- matmul_f16_a latency (n=1 decode shapes) -------------------------
    struct Shape { int m, k, n; };
    const Shape shapes[] = {{512, 2048, 1},  {2048, 512, 1}, {256, 8192, 1},
                            {8192, 256, 1},  {4096, 2048, 1}, {16, 16, 1},
                            {2048, 2048, 5}};
    std::printf("\n== matmul_f16_a latency (A device fp16 [m,k], B host fp32 [k,n]) ==\n");
    std::printf("%-18s %10s %10s %10s %10s\n", "shape(m,k,n)", "median_us", "mean_us", "min_us", "p90_us");
    for (const auto& s : shapes) {
        if (only_m > 0 && (s.m != only_m || s.k != only_k || s.n != only_n)) continue;
        std::vector<float> a(static_cast<size_t>(s.m) * s.k);
        for (auto& v : a) v = dist(rng);
        std::vector<float> b(static_cast<size_t>(s.k) * s.n);
        for (auto& v : b) v = dist(rng);
        std::vector<float> c(static_cast<size_t>(s.m) * s.n, 0.0f);
        auto a_dev = asc->upload_f16(a.data(), a.size());
        if (!a_dev) {
            std::fprintf(stderr, "acl-bench: upload_f16 failed for %dx%d\n", s.m, s.k);
            return 2;
        }
        // Correctness spot check: top-left element vs fp16-rounded dot.
        if (!asc->matmul_f16_a(*a_dev, b.data(), c.data(), s.m, s.k, s.n)) {
            std::fprintf(stderr, "acl-bench: matmul_f16_a failed for %dx%dx%d\n", s.m, s.k, s.n);
            return 2;
        }
        double ref0 = 0.0;
        for (int p = 0; p < s.k; ++p) {
            const __fp16 ha = static_cast<__fp16>(a[p]);
            const __fp16 hb = static_cast<__fp16>(b[static_cast<size_t>(p) * s.n]);
            ref0 += static_cast<double>(static_cast<float>(ha)) * static_cast<double>(static_cast<float>(hb));
        }
        const double err0 = std::fabs(static_cast<double>(c[0]) - ref0);
        const double rel0 = err0 / (std::fabs(ref0) + 1e-9);

        const int warmup = 20;
        for (int i = 0; i < warmup; ++i)
            (void)asc->matmul_f16_a(*a_dev, b.data(), c.data(), s.m, s.k, s.n);
        std::vector<double> us;
        us.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            const auto t0 = clk::now();
            (void)asc->matmul_f16_a(*a_dev, b.data(), c.data(), s.m, s.k, s.n);
            const auto t1 = clk::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        double mean = 0.0;
        for (double v : us) mean += v;
        mean /= static_cast<double>(us.size());
        const double med = median_of(us);
        const double mn = *std::min_element(us.begin(), us.end());
        std::vector<double> sorted = us;
        std::sort(sorted.begin(), sorted.end());
        const double p90 = sorted[static_cast<size_t>(sorted.size() * 0.9)];
        char sh[64];
        std::snprintf(sh, sizeof(sh), "(%d,%d,%d)", s.m, s.k, s.n);
        std::printf("%-18s %10.1f %10.1f %10.1f %10.1f  c0rel=%.2e\n", sh, med, mean, mn, p90, rel0);

        // Determinism check: repeat the same call det_iters times with fixed A/B
        // and compare the fp16 output bits against the first result. 310P /
        // CANN 9.0.1 aclnnMatmul has been suspected of +-1 ulp split-K
        // nondeterminism on large-K narrow shapes; this prints a bitwise verdict
        // per shape.
        if (det_iters > 1) {
            std::vector<uint16_t> base(static_cast<size_t>(s.m) * s.n);
            for (size_t i = 0; i < base.size(); ++i) { const __fp16 h = static_cast<__fp16>(c[i]); std::memcpy(&base[i], &h, 2); }
            int mism = 0;
            size_t max_bit_diff = 0;
            for (int i = 0; i < det_iters; ++i) {
                (void)asc->matmul_f16_a(*a_dev, b.data(), c.data(), s.m, s.k, s.n);
                bool bad = false;
                for (size_t j = 0; j < base.size(); ++j) {
                    uint16_t bits = 0;
                    const __fp16 h = static_cast<__fp16>(c[j]);
                    std::memcpy(&bits, &h, 2);
                    if (bits != base[j]) {
                        bad = true;
                        const size_t d = bits > base[j] ? bits - base[j] : base[j] - bits;
                        if (d > max_bit_diff) max_bit_diff = d;
                    }
                }
                if (bad) ++mism;
            }
            std::printf("%-18s determinism %d/%d bit-identical (%s, max_bits_diff=%zu)\n", sh, det_iters - mism,
                        det_iters, mism == 0 ? "DET" : "NONDET", max_bit_diff);
        }
    }

    // ---- upload_f16 throughput (2MB / 4MB host tensors) -------------------
    std::printf("\n== upload_f16 (fp32 host -> fp16 device) ==\n");
    std::printf("%-12s %10s %10s %10s %10s\n", "dev_bytes", "median_ms", "min_ms", "med_GB/s", "total_bytes");
    const size_t up_elems[] = {1u << 20, 2u << 20};  // 2MB / 4MB fp16 output
    for (size_t n : up_elems) {
        std::vector<float> src(n);
        for (auto& v : src) v = dist(rng);
        const size_t dev_bytes = n * 2;
        // warmup
        for (int i = 0; i < 5; ++i) {
            auto b = asc->upload_f16(src.data(), n);
            if (!b) { std::fprintf(stderr, "acl-bench: upload_f16 failed\n"); return 2; }
        }
        std::vector<double> ms;
        for (int i = 0; i < 30; ++i) {
            const auto t0 = clk::now();
            auto b = asc->upload_f16(src.data(), n);
            const auto t1 = clk::now();
            if (!b) { std::fprintf(stderr, "acl-bench: upload_f16 failed\n"); return 2; }
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double med = median_of(ms);
        const double mn = *std::min_element(ms.begin(), ms.end());
        char sz[32];
        std::snprintf(sz, sizeof(sz), "%.1f MB", dev_bytes / 1048576.0);
        std::printf("%-12s %10.3f %10.3f %10.2f %10zu\n", sz, med, mn, (dev_bytes / 1e9) / (med / 1e3),
                    dev_bytes);
    }

#ifdef PROTO_HAS_ASCEND
    // ---- raw pinned H2D copy (for bandwidth reference) --------------------
    std::printf("\n== raw pinned H2D (aclrtMemcpyAsync + sync vs blocking aclrtMemcpy) ==\n");
    std::printf("%-12s %12s %12s %10s %10s\n", "bytes", "async+sync", "blocking", "async GB/s", "block GB/s");
    for (size_t bytes : {2u << 20, 4u << 20}) {
        void* h = nullptr;
        void* d = nullptr;
        if (aclrtMallocHost(&h, bytes) != ACL_ERROR_NONE || aclrtMalloc(&d, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) {
            std::fprintf(stderr, "acl-bench: raw alloc failed\n");
            return 2;
        }
        std::memset(h, 1, bytes);
        std::vector<double> ms_async, ms_block;
        for (int i = 0; i < 5; ++i) {
            aclrtMemcpyAsync(d, bytes, h, bytes, ACL_MEMCPY_HOST_TO_DEVICE, nullptr);
            aclrtSynchronizeStream(nullptr);
            aclrtMemcpy(d, bytes, h, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        }
        for (int i = 0; i < 30; ++i) {
            auto t0 = clk::now();
            aclrtMemcpyAsync(d, bytes, h, bytes, ACL_MEMCPY_HOST_TO_DEVICE, nullptr);
            aclrtSynchronizeStream(nullptr);
            ms_async.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            t0 = clk::now();
            aclrtMemcpy(d, bytes, h, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
            ms_block.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        }
        const double med_a = median_of(ms_async), med_b = median_of(ms_block);
        char sz[32];
        std::snprintf(sz, sizeof(sz), "%.1f MB", bytes / 1048576.0);
        std::printf("%-12s %9.3f ms %9.3f ms %10.2f %10.2f\n", sz, med_a, med_b,
                    (bytes / 1e9) / (med_a / 1e3), (bytes / 1e9) / (med_b / 1e3));
        aclrtFree(d);
        aclrtFreeHost(h);
    }

    // ---- small D2H copy latency sweep: async+sync vs blocking ------------
    std::printf("\n== small D2H copy latency (async+sync vs blocking aclrtMemcpy) ==\n");
    std::printf("%-12s %14s %12s\n", "bytes", "async+sync us", "block us");
    for (size_t bytes : {size_t(32), size_t(2048), size_t(16384), size_t(65536), size_t(262144)}) {
        void* h = nullptr;
        void* d = nullptr;
        if (aclrtMallocHost(&h, bytes) != ACL_ERROR_NONE || aclrtMalloc(&d, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) {
            std::fprintf(stderr, "acl-bench: small D2H alloc failed\n");
            return 2;
        }
        std::memset(h, 1, bytes);
        aclrtMemcpy(d, bytes, h, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        std::vector<double> us_async, us_block;
        for (int i = 0; i < 5; ++i) {
            aclrtMemcpyAsync(h, bytes, d, bytes, ACL_MEMCPY_DEVICE_TO_HOST, nullptr);
            aclrtSynchronizeStream(nullptr);
        }
        for (int i = 0; i < 50; ++i) {
            auto t0 = clk::now();
            aclrtMemcpyAsync(h, bytes, d, bytes, ACL_MEMCPY_DEVICE_TO_HOST, nullptr);
            aclrtSynchronizeStream(nullptr);
            us_async.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
            t0 = clk::now();
            aclrtMemcpy(h, bytes, d, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            us_block.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
        }
        std::printf("%-12zu %14.1f %12.1f\n", bytes, median_of(us_async), median_of(us_block));
        aclrtFree(d);
        aclrtFreeHost(h);
    }
#endif

#ifdef PROTO_HAS_ASCEND
    if (layout_bench && only_m == 0) bench_weight_layout(iters, det_iters);
#endif

    asc->shutdown();
    return 0;
}
