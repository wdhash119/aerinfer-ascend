// tools/acl_test.cpp — Ascend backend smoke test: verify the ACLNN matmul and
// rmsnorm kernels against the CPU reference backend.
#include "proto/common.h"
#include "proto/device.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace proto;

namespace {

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (d > m) m = d;
    }
    return m;
}

double max_abs(const std::vector<float>& a) {
    double m = 0.0;
    for (float v : a) {
        const double d = std::fabs(static_cast<double>(v));
        if (d > m) m = d;
    }
    return m;
}

}  // namespace

int main() {
    auto asc = device::make_ascend_backend();
    if (!asc) {
        std::fprintf(stderr, "acl-test: no Ascend backend (ACL missing or no device)\n");
        return 2;
    }
    if (!asc->init(0)) {
        std::fprintf(stderr, "acl-test: ascend init failed\n");
        return 2;
    }
    auto cpu = device::make_cpu_backend();
    std::printf("backend: %s  (reference: %s)\n", asc->name().c_str(), cpu->name().c_str());

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    int failures = 0;
    auto report = [&](const char* what, double maxdiff, double maxval, double tol) {
        const double rel = maxval > 0 ? maxdiff / maxval : maxdiff;
        const bool ok = rel <= tol;
        if (!ok) ++failures;
        std::printf("%-42s maxdiff=%.3e rel=%.3e %s\n", what, maxdiff, rel, ok ? "OK" : "FAIL");
    };
    auto dump4 = [](const char* tag, const std::vector<float>& v) {
        std::printf("    %s:", tag);
        for (size_t i = 0; i < v.size() && i < 6; ++i) std::printf(" %.4f", v[i]);
        std::printf("\n");
    };

    // ---- matmul (with transpose variants) ---------------------------------
    struct Shape { int m, k, n; };
    const Shape shapes[] = {{1, 8, 6}, {4, 16, 8}, {3, 2048, 64}, {2, 2048, 4096},
                            {4, 16, 1}, {8, 32, 5}, {1, 2048, 1}};
    for (const auto& s : shapes) {
        for (int trans = 0; trans < 4; ++trans) {
            const bool ta = (trans & 1) != 0, tb = (trans & 2) != 0;
            std::vector<float> a(static_cast<size_t>(s.m) * s.k);
            std::vector<float> b(static_cast<size_t>(s.k) * s.n);
            for (auto& v : a) v = dist(rng);
            for (auto& v : b) v = dist(rng);
            std::vector<float> ref(static_cast<size_t>(s.m) * s.n, 0.0f);
            std::vector<float> got(static_cast<size_t>(s.m) * s.n, 0.0f);
            cpu->matmul(a.data(), b.data(), ref.data(), s.m, s.k, s.n, ta, tb);
            asc->matmul(a.data(), b.data(), got.data(), s.m, s.k, s.n, ta, tb);
            char label[96];
            std::snprintf(label, sizeof(label), "matmul %dx%dx%d ta=%d tb=%d", s.m, s.k, s.n, (int)ta, (int)tb);
            const double md = max_abs_diff(ref, got);
            const double mv = max_abs(ref);
            report(label, md, mv, 2e-2);
            if (mv > 0 && md > 2e-2 * mv) { dump4("ref", ref); dump4("got", got); }
        }
    }

    // ---- rmsnorm ----------------------------------------------------------
    for (int n : {64, 2048}) {
        std::vector<float> x(static_cast<size_t>(n)), w(static_cast<size_t>(n));
        std::vector<float> ref(static_cast<size_t>(n), 0.0f), got(static_cast<size_t>(n), 0.0f);
        for (auto& v : x) v = dist(rng);
        for (auto& v : w) v = dist(rng);
        cpu->rmsnorm(x.data(), w.data(), ref.data(), n, 1e-6f);
        asc->rmsnorm(x.data(), w.data(), got.data(), n, 1e-6f);
        char label[96];
        std::snprintf(label, sizeof(label), "rmsnorm n=%d", n);
        report(label, max_abs_diff(ref, got), max_abs(ref), 1e-3);
    }

    // ---- upload_f16 + matmul_f16_a ---------------------------------------
    // (a) Correctness against the CPU reference (fp16-rounded inputs).
    struct MShape { int m, k, n; };
    const MShape mshapes[] = {{512, 2048, 1}, {64, 256, 4}, {3, 1024, 1}};
    for (const auto& s : mshapes) {
        std::vector<float> a(static_cast<size_t>(s.m) * s.k);
        std::vector<float> b(static_cast<size_t>(s.k) * s.n);
        for (auto& v : a) v = dist(rng);
        for (auto& v : b) v = dist(rng);
        // Reference: round both operands to fp16, accumulate in fp32.
        std::vector<float> ar(a.size()), br(b.size());
        for (size_t i = 0; i < a.size(); ++i) { const __fp16 h = static_cast<__fp16>(a[i]); ar[i] = static_cast<float>(h); }
        for (size_t i = 0; i < b.size(); ++i) { const __fp16 h = static_cast<__fp16>(b[i]); br[i] = static_cast<float>(h); }
        std::vector<float> ref(static_cast<size_t>(s.m) * s.n, 0.0f);
        std::vector<float> got(static_cast<size_t>(s.m) * s.n, 0.0f);
        cpu->matmul(ar.data(), br.data(), ref.data(), s.m, s.k, s.n, false, false);
        auto a_dev = asc->upload_f16(a.data(), a.size());
        bool ok = a_dev != nullptr;
        if (ok) ok = asc->matmul_f16_a(*a_dev, b.data(), got.data(), s.m, s.k, s.n);
        char label[96];
        std::snprintf(label, sizeof(label), "matmul_f16_a %dx%dx%d", s.m, s.k, s.n);
        if (ok) {
            report(label, max_abs_diff(ref, got), max_abs(ref), 2e-2);
        } else {
            ++failures;
            std::printf("%-42s FAIL (upload/matmul_f16_a returned false)\n", label);
        }
    }
    // (b) upload_f16 conversion bit-exactness: C = A_f16 * I must reproduce the
    // scalar __fp16 conversion of A bit-for-bit. m*k = 131072 >= 65536 so the
    // upload takes the NEON vector path (with OpenMP) rather than the scalar
    // fallback.
    {
        const int m = 64, k = 2048, n = k;
        std::vector<float> a(static_cast<size_t>(m) * k);
        for (auto& v : a) {
            std::uniform_real_distribution<float> wide(-65504.0f, 65504.0f);
            v = (rng() & 7) ? dist(rng) : wide(rng);
        }
        std::vector<float> ident(static_cast<size_t>(k) * n, 0.0f);
        for (int i = 0; i < k; ++i) ident[static_cast<size_t>(i) * n + i] = 1.0f;
        std::vector<float> got(static_cast<size_t>(m) * n, 0.0f);
        auto a_dev = asc->upload_f16(a.data(), a.size());
        bool ok = a_dev != nullptr;
        if (ok) ok = asc->matmul_f16_a(*a_dev, ident.data(), got.data(), m, k, n);
        size_t bit_bad = 0;
        if (ok) {
            for (size_t i = 0; i < a.size(); ++i) {
                const __fp16 want = static_cast<__fp16>(a[i]);
                const __fp16 got_h = static_cast<__fp16>(got[i]);
                uint16_t wbits, gbits;
                std::memcpy(&wbits, &want, 2);
                std::memcpy(&gbits, &got_h, 2);
                if (gbits != wbits) ++bit_bad;
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "upload_f16 bit-exact (64x2048)");
        if (!ok) {
            ++failures;
            std::printf("%-42s FAIL (upload/matmul_f16_a returned false)\n", label);
        } else {
            const bool pass = bit_bad == 0;
            if (!pass) ++failures;
            std::printf("%-42s mismatches=%zu %s\n", label, bit_bad, pass ? "OK" : "FAIL");
        }
    }

    // (c) Multi-chunk upload path (n > 4M elements): C[i] = sum_j A_f16[i,j]
    // with B = ones, checked against the scalar fp16-rounded reference sum.
    {
        const int m = 4;
        const int k = 1048577;  // n = 4,194,308 elements -> 3 upload chunks
        std::vector<float> a(static_cast<size_t>(m) * k);
        for (auto& v : a) v = dist(rng);
        std::vector<float> ones(static_cast<size_t>(k) * 1, 1.0f);
        std::vector<float> got(static_cast<size_t>(m) * 1, 0.0f);
        auto a_dev = asc->upload_f16(a.data(), a.size());
        bool ok = a_dev != nullptr;
        if (ok) ok = asc->matmul_f16_a(*a_dev, ones.data(), got.data(), m, k, 1);
        char label[96];
        std::snprintf(label, sizeof(label), "upload_f16 multi-chunk 4x%dx1", k);
        if (!ok) {
            ++failures;
            std::printf("%-42s FAIL (upload/matmul_f16_a returned false)\n", label);
        } else {
            std::vector<float> ref(static_cast<size_t>(m), 0.0f);
            for (int i = 0; i < m; ++i) {
                double acc = 0.0;
                for (int j = 0; j < k; ++j) {
                    const __fp16 h = static_cast<__fp16>(a[static_cast<size_t>(i) * k + j]);
                    acc += static_cast<double>(static_cast<float>(h));
                }
                ref[static_cast<size_t>(i)] = static_cast<float>(acc);
            }
            report(label, max_abs_diff(ref, got), max_abs(ref), 2e-2);
        }
    }

    // (d) Multi-shape alternating / repeated calls on the cached device-weight
    // path: several distinct A buffers with different shapes, interleaved so
    // that the per-call scratch buffers (B/C/workspace) grow and shrink as the
    // forward pass alternates shapes. Every call is checked element-wise
    // against the fp16-rounded CPU reference (no state from a previous call
    // may leak into the next).
    {
        struct Case {
            int m, k, n;
            unsigned seed;
        };
        const Case cases[] = {
            {512, 2048, 1, 11}, {256, 8192, 1, 12}, {64, 256, 4, 13}, {512, 2048, 1, 14},
            {16, 16, 1, 15},   {3, 1024, 1, 16},   {256, 8192, 2, 17}, {64, 256, 4, 18},
            {4096, 512, 1, 19}, {16, 16, 1, 20},
        };
        const int ncases = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
        std::vector<std::vector<float>> a_host(ncases), b_host(ncases), ref_host(ncases);
        std::vector<std::unique_ptr<device::DeviceBuffer>> a_dev(ncases);
        bool all_up = true;
        for (int c = 0; c < ncases; ++c) {
            std::mt19937 crng(cases[c].seed);
            std::uniform_real_distribution<float> cdist(-1.0f, 1.0f);
            const size_t an = static_cast<size_t>(cases[c].m) * cases[c].k;
            const size_t bn = static_cast<size_t>(cases[c].k) * cases[c].n;
            a_host[c].resize(an);
            b_host[c].resize(bn);
            for (auto& v : a_host[c]) v = cdist(crng);
            for (auto& v : b_host[c]) v = cdist(crng);
            a_dev[c] = asc->upload_f16(a_host[c].data(), an);
            if (!a_dev[c]) { all_up = false; break; }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "matmul_f16_a alt-shape x3 rounds (%d shapes)", ncases);
        if (!all_up) {
            ++failures;
            std::printf("%-42s FAIL (upload_f16)\n", label);
        } else {
            double worst = 0.0, worst_val = 0.0;
            size_t bad_calls = 0;
            for (int round = 0; round < 3; ++round) {
                for (int c = 0; c < ncases; ++c) {
                    const Case& cs = cases[c];
                    const size_t an = static_cast<size_t>(cs.m) * cs.k;
                    const size_t bn = static_cast<size_t>(cs.k) * cs.n;
                    const size_t cn = static_cast<size_t>(cs.m) * cs.n;
                    // Fresh random B every call: catches stale C/D2H data.
                    if (round > 0) {
                        std::mt19937 brng(cs.seed * 131u + static_cast<unsigned>(round) * 17u);
                        std::uniform_real_distribution<float> bdist(-1.0f, 1.0f);
                        for (auto& v : b_host[c]) v = bdist(brng);
                    }
                    std::vector<float> ar(an), br(bn);
                    for (size_t i = 0; i < an; ++i) { const __fp16 h = static_cast<__fp16>(a_host[c][i]); ar[i] = static_cast<float>(h); }
                    for (size_t i = 0; i < bn; ++i) { const __fp16 h = static_cast<__fp16>(b_host[c][i]); br[i] = static_cast<float>(h); }
                    std::vector<float> ref(cn, 0.0f), got(cn, 0.0f);
                    cpu->matmul(ar.data(), br.data(), ref.data(), cs.m, cs.k, cs.n, false, false);
                    if (!asc->matmul_f16_a(*a_dev[c], b_host[c].data(), got.data(), cs.m, cs.k, cs.n)) {
                        ++bad_calls;
                        continue;
                    }
                    const double md = max_abs_diff(ref, got);
                    const double mv = max_abs(ref);
                    if (md > worst) worst = md;
                    if (mv > worst_val) worst_val = mv;
                    if (mv > 0 && md > 2e-2 * mv) ++bad_calls;
                }
            }
            const double rel = worst_val > 0 ? worst / worst_val : worst;
            const bool pass = bad_calls == 0 && rel <= 2e-2;
            if (!pass) ++failures;
            std::printf("%-42s maxdiff=%.3e rel=%.3e bad=%zu %s\n", label, worst, rel, bad_calls,
                        pass ? "OK" : "FAIL");
        }
    }

    // (e) T-20 dual-device row-split path: weights >= 4M fp16 elements get a
    // deferred upload and are split by output rows across device 0 / device 1
    // on the first matmul_f16_a. Check sampled rows (including the split
    // boundary) against an fp64 CPU reference of the fp16-rounded operands and
    // require consecutive calls to be bit-identical.
    {
        struct SplitCase {
            int m, k, n;
        };
        const SplitCase scases[] = {{4096, 1024, 1}, {8192, 2048, 1}, {4616, 2048, 5}};
        for (const auto& s : scases) {
            const size_t an = static_cast<size_t>(s.m) * s.k;
            const size_t bn = static_cast<size_t>(s.k) * s.n;
            const size_t cn = static_cast<size_t>(s.m) * s.n;
            std::vector<float> a(an), b(bn);
            for (auto& v : a) v = dist(rng);
            for (auto& v : b) v = dist(rng);
            auto a_dev = asc->upload_f16(a.data(), an);
            char label[128];
            std::snprintf(label, sizeof(label), "split matmul %dx%dx%d", s.m, s.k, s.n);
            std::vector<float> got(cn, 0.0f), got2(cn, 0.0f);
            bool ok = a_dev != nullptr;
            if (ok) ok = asc->matmul_f16_a(*a_dev, b.data(), got.data(), s.m, s.k, s.n);
            if (ok) ok = asc->matmul_f16_a(*a_dev, b.data(), got2.data(), s.m, s.k, s.n);
            if (!ok) {
                ++failures;
                std::printf("%-42s FAIL (upload/matmul_f16_a returned false)\n", label);
                continue;
            }
            size_t nondet = 0;
            for (size_t i = 0; i < cn; ++i) {
                if (std::memcmp(&got[i], &got2[i], sizeof(float)) != 0) ++nondet;
            }
            const int m0 = s.m / 2;
            const int rows[] = {0, 1, m0 - 1, m0, s.m - 1};
            double maxdiff = 0.0, maxval = 0.0;
            for (int rr : rows) {
                if (rr < 0 || rr >= s.m) continue;
                for (int t = 0; t < s.n; ++t) {
                    double acc = 0.0;
                    for (int p = 0; p < s.k; ++p) {
                        const __fp16 ha = static_cast<__fp16>(a[static_cast<size_t>(rr) * s.k + p]);
                        const __fp16 hb = static_cast<__fp16>(b[static_cast<size_t>(p) * s.n + t]);
                        acc += static_cast<double>(static_cast<float>(ha)) *
                               static_cast<double>(static_cast<float>(hb));
                    }
                    const double g = static_cast<double>(got[static_cast<size_t>(rr) * s.n + t]);
                    const double d = std::fabs(acc - g);
                    if (d > maxdiff) maxdiff = d;
                    if (std::fabs(acc) > maxval) maxval = std::fabs(acc);
                }
            }
            const double rel = maxval > 0 ? maxdiff / maxval : maxdiff;
            const bool pass = nondet == 0 && rel <= 2e-2;
            if (!pass) ++failures;
            std::printf("%-42s maxdiff=%.3e rel=%.3e nondet=%zu %s\n", label, maxdiff, rel, nondet,
                        pass ? "OK" : "FAIL");
        }
    }

    asc->shutdown();
    std::printf(failures == 0 ? "acl-test: ALL OK\n" : "acl-test: %d FAILURES\n", failures);
    return failures == 0 ? 0 : 1;
}
