// proto/profile.h — opt-in coarse-grained forward profiler (header-only).
//
// Enabled only when the environment variable PROTO_PROFILE is set to a
// non-empty value other than "0" (checked once on first use).  When disabled
// every call is a single cached-bool/null check: no clocks are read and
// nothing is printed.
//
// Usage (see qwen4_forward.cpp):
//   prof::ForwardScope fs(T);                 // one per forward() call
//   auto* pb = fs.bucket();                   // nullptr when disabled
//   { prof::Timer tm(pb, prof::F_embed); ... } // RAII segment
//
// Accumulation is keyed by (T, first-call) so prefill (T>1) and decode (T=1)
// are summarized separately; the very first forward of the process gets its
// own "cold" bucket so one-time weight upload does not pollute steady-state
// numbers.  At process exit a stable table is printed to stdout:
// family, total ms, ms/token, percentage of the measured total.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>

namespace proto::prof {

enum Family : int {
    F_embed = 0,
    F_ple_inject,
    F_hc_read_attn,
    F_mixer_gdn,
    F_mixer_qsa,
    F_hc_write_attn,
    F_hc_read_ffn,
    F_moe,
    F_hc_write_ffn,
    F_final_hc,
    F_head,
    kNumFamilies
};

inline const char* const kFamilyNames[kNumFamilies] = {
    "embed", "ple_inject", "hc_read_attn", "mixer_gdn", "mixer_qsa",
    "hc_write_attn", "hc_read_ffn", "moe", "hc_write_ffn", "final_hc",
    "head"
};

struct Bucket {
    int T = 0;
    bool cold = false;
    long long fwd_calls = 0;
    double ms[kNumFamilies] = {};
};

class Collector {
public:
    explicit Collector(bool enabled) : enabled_(enabled) {}

    bool enabled() const { return enabled_; }

    Bucket* bucket_for(int T) {
        const bool cold = !any_forward_;
        any_forward_ = true;
        for (auto& b : buckets_) {
            if (b.T == T && b.cold == cold) return &b;
        }
        buckets_.emplace_back();
        Bucket& b = buckets_.back();
        b.T = T;
        b.cold = cold;
        return &b;
    }

    void add(Bucket* b, int fam, double ms) {
        if (b) b->ms[fam] += ms;
    }

    void print() const {
        if (!enabled_) return;
        std::printf("\n=== PROTO_PROFILE: Qwen4Forward::forward segment breakdown ===\n");
        std::printf("(PROTO_PROFILE=1; totals include warm-up calls; first forward is marked cold)\n");
        for (const auto& b : buckets_) {
            const long long tokens = b.fwd_calls * static_cast<long long>(b.T);
            const char* role = b.T == 1 ? "decode" : "prefill";
            std::printf("\n[%s T=%d%s] forward_calls=%lld tokens=%lld\n", role, b.T,
                        b.cold ? " cold(first forward, includes weight upload)" : "",
                        b.fwd_calls, tokens);
            double total = 0.0;
            for (int f = 0; f < kNumFamilies; ++f) total += b.ms[f];
            std::printf("  %-16s %12s %12s %8s\n", "family", "total_ms", "ms/token", "pct");
            for (int f = 0; f < kNumFamilies; ++f) {
                const double m = b.ms[f];
                const double mt = tokens > 0 ? m / static_cast<double>(tokens) : 0.0;
                const double pct = total > 0.0 ? 100.0 * m / total : 0.0;
                std::printf("  %-16s %12.3f %12.3f %7.2f%%\n", kFamilyNames[f], m, mt, pct);
            }
            const double mtot = tokens > 0 ? total / static_cast<double>(tokens) : 0.0;
            std::printf("  %-16s %12.3f %12.3f %7.2f%%\n", "TOTAL", total, mtot,
                        total > 0.0 ? 100.0 : 0.0);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

private:
    bool enabled_ = false;
    bool any_forward_ = false;
    std::deque<Bucket> buckets_;
};

inline bool parse_enabled() {
    const char* v = std::getenv("PROTO_PROFILE");
    if (v == nullptr || *v == 0) return false;
    return std::strcmp(v, "0") != 0;
}

inline Collector& collector() {
    static Collector c(parse_enabled());
    return c;
}

inline bool enabled() { return collector().enabled(); }

// Registers the atexit printer once (only when profiling is enabled).
inline void ensure_atexit() {
    static bool done = false;
    if (!done) {
        done = true;
        if (collector().enabled()) std::atexit([] { collector().print(); });
    }
}

class ForwardScope {
public:
    explicit ForwardScope(int T) : bucket_(nullptr) {
        if (enabled()) {
            ensure_atexit();
            bucket_ = collector().bucket_for(T);
        }
    }
    ~ForwardScope() {
        if (bucket_) bucket_->fwd_calls++;
    }
    ForwardScope(const ForwardScope&) = delete;
    ForwardScope& operator=(const ForwardScope&) = delete;
    Bucket* bucket() const { return bucket_; }

private:
    Bucket* bucket_;
};

class Timer {
public:
    Timer(Bucket* b, Family fam) : b_(b), fam_(fam) {
        if (b_) t0_ = std::chrono::steady_clock::now();
    }
    ~Timer() {
        if (b_) {
            const auto t1 = std::chrono::steady_clock::now();
            collector().add(b_, static_cast<int>(fam_),
                            std::chrono::duration<double, std::milli>(t1 - t0_).count());
        }
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

private:
    Bucket* b_;
    Family fam_;
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace proto::prof
