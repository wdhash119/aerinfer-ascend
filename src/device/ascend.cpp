// proto/device/ascend.cpp — Ascend 310P backend via ACL.
//
// Device/session management and the hot kernels that run on the NPU:
//   - matmul  : aclnnMatmul (fp32 tensors, cubeMathType=ALLOW_FP32_DOWN_PRECISION
//               -> the cube unit computes in fp16; 310P does not accept fp32
//               cube math directly)
//   - rmsnorm : aclnnRmsNorm (fp32)
// The elementwise helpers (softmax/silu/add/scale_add) stay on the CPU for now.
//
// All kernels take host float pointers (the Backend interface is host-based):
// inputs are copied to device scratch buffers (kept and grown per backend),
// the aclnn op runs on the backend stream, the result is copied back. On any
// ACL failure the op logs the error and falls back to the CPU reference so the
// engine keeps working.
#include "proto/device.h"

#ifdef PROTO_HAS_ASCEND
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_rms_norm.h"
#endif

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#ifdef PROTO_HAS_ASCEND
#include <sched.h>
#endif

namespace proto::device {

#ifdef PROTO_HAS_ASCEND

namespace {

class AscendBuffer : public DeviceBuffer {
public:
    AscendBuffer(uint32_t device_id, size_t bytes, bool host_mem)
        : device_id_(device_id), size_(bytes), host_(host_mem) {
        if (host_mem) {
            aclrtMallocHost(&ptr_, bytes);
        } else {
            aclrtMalloc(&ptr_, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        }
    }
    ~AscendBuffer() override {
        if (!ptr_) return;
        if (host_) aclrtFreeHost(ptr_);
        else aclrtFree(ptr_);
    }
    void* ptr() override { return ptr_; }
    size_t size() const override { return size_; }
    bool is_host() const override { return host_; }

private:
    uint32_t device_id_;
    size_t size_;
    bool host_;
    void* ptr_ = nullptr;
};

// ---- T-20: dual-device row-split GEMV/matmul -------------------------
// ACL contexts are per-thread, so the second 310P gets one dedicated worker
// thread that binds device 1 once. Large weights are split along their output
// rows: the calling thread runs rows [0, m/2) on device 0 while the worker
// runs rows [m/2, m) on device 1 (blocking H2D, stream-query polling wait,
// blocking D2H). Each half is an independent aclnnMatmul over the same k
// reduction, so the concatenated fp16 result is bit-identical to the single-
// device full-matrix result (probe: 8 shapes, diff_bits = 0).
//
// Switches: PROTO_TP=2 (default) enables; PROTO_TP=0 or 1 forces single
// device; PROTO_TP_MIN_ELEMS sets the split threshold in fp16 elements
// (default 4M = 8 MiB); PROTO_TP_PROF prints split stats at shutdown.
static bool tp_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("PROTO_TP");
        if (e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "1") == 0)) return false;
        return true;
    }();
    return on;
}
static size_t tp_min_elems() {
    static const size_t v = [] {
        const char* e = std::getenv("PROTO_TP_MIN_ELEMS");
        return e != nullptr ? static_cast<size_t>(std::strtoull(e, nullptr, 10)) : size_t(4194304);
    }();
    return v;
}
static bool tp_prof_on() {
    static const bool on = std::getenv("PROTO_TP_PROF") != nullptr;
    return on;
}
static int tp_io_mode() {
    // 0 = blocking copies + stream-query poll, 1 = blocking + sync, 2 = async.
    static const int mode = [] {
        const char* e = std::getenv("PROTO_DEV_IO");
        if (e != nullptr && std::strcmp(e, "async") == 0) return 2;
        if (e != nullptr && std::strcmp(e, "sync") == 0) return 1;
        return 0;
    }();
    return mode;
}
static void tp_convert_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const __fp16 v = static_cast<__fp16>(src[i]);
        std::memcpy(dst + i, &v, sizeof(uint16_t));
    }
}

struct Dev1Scratch {
    void* dB = nullptr;
    size_t dBcap = 0;
    void* dC = nullptr;
    size_t dCcap = 0;
    void* dWs = nullptr;
    size_t dWscap = 0;
    uint16_t* pinB = nullptr;
    size_t pinBcap = 0;
    uint16_t* pinC = nullptr;
    size_t pinCcap = 0;
};

static bool tp_dev_alloc(void** p, size_t& cap, size_t bytes) {
    if (*p != nullptr && cap >= bytes) return true;
    if (*p) { aclrtFree(*p); *p = nullptr; cap = 0; }
    if (bytes == 0) bytes = 1;
    if (aclrtMalloc(p, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) { *p = nullptr; return false; }
    cap = bytes;
    return true;
}
static uint16_t* tp_pin_host(uint16_t** p, size_t& cap, size_t bytes) {
    if (*p == nullptr || cap < bytes) {
        if (*p) { aclrtFreeHost(*p); *p = nullptr; cap = 0; }
        void* q = nullptr;
        if (bytes == 0) bytes = 1;
        if (aclrtMallocHost(&q, bytes) != ACL_ERROR_NONE || q == nullptr) return nullptr;
        *p = static_cast<uint16_t*>(q);
        cap = bytes;
    }
    return *p;
}

// Runs one fp16 matmul [m,k] x [k,n] on the device-1 worker thread. All
// buffers stay on that thread's device-1 context.
static bool tp_dev1_run_f16(Dev1Scratch& s, void* dA, const float* b, float* c,
                            int m, int k, int n) {
    const size_t bbytes = sizeof(uint16_t) * static_cast<size_t>(k) * n;
    const size_t cbytes = sizeof(uint16_t) * static_cast<size_t>(m) * n;
    if (!tp_dev_alloc(&s.dB, s.dBcap, bbytes) || !tp_dev_alloc(&s.dC, s.dCcap, cbytes)) {
        LOG_ERROR("tp2 dev1: scratch allocation failed");
        return false;
    }
    uint16_t* bh = tp_pin_host(&s.pinB, s.pinBcap, bbytes);
    uint16_t* ch = tp_pin_host(&s.pinC, s.pinCcap, cbytes);
    if (!bh || !ch) {
        LOG_ERROR("tp2 dev1: pinned staging allocation failed");
        return false;
    }
    tp_convert_f32_to_f16(b, bh, static_cast<size_t>(k) * n);
    const int mode = tp_io_mode();
    aclrtStream stream = nullptr;
    if (mode == 2) {
        if (aclrtMemcpyAsync(s.dB, bbytes, bh, bbytes, ACL_MEMCPY_HOST_TO_DEVICE, stream) != ACL_ERROR_NONE) {
            LOG_ERROR("tp2 dev1: async B H2D failed");
            (void)aclrtSynchronizeStream(stream);
            return false;
        }
    } else if (aclrtMemcpy(s.dB, bbytes, bh, bbytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE) {
        LOG_ERROR("tp2 dev1: B H2D failed");
        return false;
    }
    const int64_t dimsA[2] = {m, k}, stridesA[2] = {k, 1};
    const int64_t dimsB[2] = {k, n}, stridesB[2] = {n, 1};
    const int64_t dimsC[2] = {m, n}, stridesC[2] = {n, 1};
    aclTensor* tA = aclCreateTensor(dimsA, 2, ACL_FLOAT16, stridesA, 0, ACL_FORMAT_ND, dimsA, 2, dA);
    aclTensor* tB = aclCreateTensor(dimsB, 2, ACL_FLOAT16, stridesB, 0, ACL_FORMAT_ND, dimsB, 2, s.dB);
    aclTensor* tC = aclCreateTensor(dimsC, 2, ACL_FLOAT16, stridesC, 0, ACL_FORMAT_ND, dimsC, 2, s.dC);
    if (!tA || !tB || !tC) {
        LOG_ERROR("tp2 dev1: aclCreateTensor failed");
        (void)aclrtSynchronizeStream(stream);
        if (tA) aclDestroyTensor(tA);
        if (tB) aclDestroyTensor(tB);
        if (tC) aclDestroyTensor(tC);
        return false;
    }
    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus st = aclnnMatmulGetWorkspaceSize(tA, tB, tC, 0, &ws, &ex);
    if (st != 0) {
        LOG_ERROR("tp2 dev1: aclnnMatmulGetWorkspaceSize failed: " + std::to_string(static_cast<int>(st)));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return false;
    }
    if (!tp_dev_alloc(&s.dWs, s.dWscap, ws)) {
        LOG_ERROR("tp2 dev1: workspace allocation failed");
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return false;
    }
    st = aclnnMatmul(s.dWs, ws, ex, stream);
    if (st != 0) {
        LOG_ERROR("tp2 dev1: aclnnMatmul failed: " + std::to_string(static_cast<int>(st)));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return false;
    }
    bool io_ok = true;
    if (mode == 2) {
        io_ok = aclrtMemcpyAsync(ch, cbytes, s.dC, cbytes, ACL_MEMCPY_DEVICE_TO_HOST, stream) ==
                    ACL_ERROR_NONE &&
                aclrtSynchronizeStream(stream) == ACL_ERROR_NONE;
    } else {
        if (mode == 0) {
            constexpr int kMaxPolls = 65536;
            bool complete = false;
            for (int i = 0; i < kMaxPolls; ++i) {
                aclrtStreamStatus ss = ACL_STREAM_STATUS_NOT_READY;
                if (aclrtStreamQuery(stream, &ss) != ACL_ERROR_NONE) break;
                if (ss == ACL_STREAM_STATUS_COMPLETE) { complete = true; break; }
                if ((i & 31) == 31) sched_yield();
            }
            if (!complete) io_ok = aclrtSynchronizeStream(stream) == ACL_ERROR_NONE;
        } else {
            io_ok = aclrtSynchronizeStream(stream) == ACL_ERROR_NONE;
        }
        if (io_ok) {
            io_ok = aclrtMemcpy(ch, cbytes, s.dC, cbytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_ERROR_NONE;
        }
    }
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    if (!io_ok) {
        LOG_ERROR("tp2 dev1: D2H failed");
        (void)aclrtSynchronizeStream(stream);
        return false;
    }
    const size_t cn = static_cast<size_t>(m) * n;
    for (size_t i = 0; i < cn; ++i) {
        __fp16 v;
        std::memcpy(&v, &ch[i], sizeof(uint16_t));
        c[i] = static_cast<float>(v);
    }
    return true;
}

// Dedicated device-1 worker: starts lazily on first use, binds device 1 on
// its own thread, executes one submitted task at a time. Lives until process
// exit (static singleton) so split-weight buffers can always be freed on the
// device-1 context that allocated them.
class Tp2Pool {
public:
    static Tp2Pool& instance() {
        static Tp2Pool p;
        return p;
    }
    bool available() {
        std::call_once(once_, [this] { start(); });
        return ok_;
    }
    bool submit(const std::function<void()>& fn) {
        if (!available()) return false;
        op_mu_.lock();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ || !ok_) {
                op_mu_.unlock();
                return false;
            }
            task_ = fn;
            has_task_ = true;
            done_ = false;
        }
        cv_.notify_one();
        return true;
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return done_; });
        task_ = nullptr;
        lk.unlock();
        op_mu_.unlock();
    }
    bool run(const std::function<void()>& fn) {
        if (!submit(fn)) return false;
        wait();
        return true;
    }
    void free_remote(void* p) {
        if (!p || !available()) return;
        run([p] { aclrtFree(p); });
    }

    // Device-1 scratch, touched only on the worker thread (or by task
    // lambdas executed there).
    Dev1Scratch dev1;

private:
    Tp2Pool() = default;
    ~Tp2Pool() {
        if (th_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            th_.join();
        }
    }
    void start() {
        uint32_t cnt = 0;
        if (aclrtGetDeviceCount(&cnt) != ACL_ERROR_NONE || cnt < 2) {
            LOG_INFO("tp2: fewer than 2 ACL devices, dual-device row split disabled");
            ok_ = false;
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        bool init_done = false;
        bool bound_ok = false;
        th_ = std::thread([this, &init_done, &bound_ok] {
            const bool bound = aclrtSetDevice(1) == ACL_ERROR_NONE;
            {
                std::lock_guard<std::mutex> g(mu_);
                ok_ = bound;
                bound_ok = bound;
                init_done = true;
            }
            cv_.notify_all();
            if (!bound) return;
            std::unique_lock<std::mutex> lk2(mu_);
            for (;;) {
                cv_.wait(lk2, [this] { return has_task_ || stop_; });
                if (stop_) break;
                auto fn = task_;
                has_task_ = false;
                lk2.unlock();
                fn();
                lk2.lock();
                done_ = true;
                cv_.notify_all();
            }
        });
        cv_.wait(lk, [&] { return init_done; });
        if (bound_ok) {
            LOG_INFO("tp2: device 1 worker ready (dual-device row split enabled)");
        } else {
            LOG_INFO("tp2: device 1 init failed, falling back to single device");
        }
        lk.unlock();
    }

    std::once_flag once_;
    std::mutex mu_;
    std::mutex op_mu_;
    std::condition_variable cv_;
    std::thread th_;
    std::function<void()> task_;
    bool has_task_ = false, done_ = false, stop_ = false, ok_ = false;
};

// Deferred fp16 weight: upload_f16 converts to fp16 immediately but leaves the
// device placement until the first matmul_f16_a, which knows [rows=m, cols=k]
// and can split rows across device 0 / device 1. Freed on destruction (part0
// on device 0 like any AscendBuffer, part1 through the device-1 worker).
class AscendLazyF16Buffer : public DeviceBuffer {
public:
    AscendLazyF16Buffer(uint32_t device_id, uint16_t* host, size_t n)
        : device_id_(device_id), host_(host), n_(n) {}
    ~AscendLazyF16Buffer() override {
        if (host_) {
            std::free(host_);
            host_ = nullptr;
        }
        if (p0_) aclrtFree(p0_);
        if (p1_) Tp2Pool::instance().free_remote(p1_);
    }
    void* ptr() override { return p0_; }
    size_t size() const override { return n_ * sizeof(uint16_t); }
    bool is_host() const override { return false; }

    uint32_t device_id_ = 0;
    uint16_t* host_ = nullptr;
    size_t n_ = 0;
    void* p0_ = nullptr;
    void* p1_ = nullptr;
    size_t rows0_ = 0;  // 0 => single-device (p0_ holds all rows)
    size_t rows_ = 0;
    size_t cols_ = 0;
};

}  // namespace

class AscendBackend : public Backend {
public:
    std::string name() const override { return "ascend310p"; }

    bool init(int device_id) override {
        device_id_ = static_cast<uint32_t>(device_id);
        aclError err = aclrtSetDevice(device_id_);
        if (err != ACL_ERROR_NONE) {
            LOG_ERROR("aclrtSetDevice failed: " + std::to_string(err));
            return false;
        }
        // Use the default stream (nullptr). A created stream_ showed flaky
        // results on 310P / CANN 9.0.1 (aclnn ops intermittently return the
        // wrong values); the default stream is reliable.
        stream_ = nullptr;
        size_t free_bytes = 0, total_bytes = 0;
        if (aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes) == ACL_ERROR_NONE) {
            LOG_INFO("ascend device " + std::to_string(device_id_) + " ready (HBM free " +
                     std::to_string(free_bytes >> 20) + " MiB / total " +
                     std::to_string(total_bytes >> 20) + " MiB)");
        } else {
            LOG_INFO("ascend device " + std::to_string(device_id_) + " ready");
        }
        return true;
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lock(mu_);
        if (prof_on()) {
            std::fprintf(stderr,
                         "[upload-prof] calls=%zu bytes=%.2f MiB conv=%.3f s alloc=%.3f s copy=%.3f s\n",
                         prof_calls_, prof_bytes_ / 1048576.0, prof_conv_s_, prof_alloc_s_, prof_copy_s_);
        }
        if (op_prof_on() && op_prof_calls_ > 0) {
            const double n = static_cast<double>(op_prof_calls_);
            std::fprintf(stderr,
                         "[op-prof] matmul_f16_a calls=%zu  per-call us: prep=%.1f convB=%.1f h2d=%.1f "
                         "make_t=%.1f getws=%.1f launch=%.1f d2h_sync=%.1f convC=%.1f total=%.1f\n",
                         op_prof_calls_, op_prep_ / n * 1e6, op_convb_ / n * 1e6, op_h2d_ / n * 1e6,
                         op_maket_ / n * 1e6, op_getws_ / n * 1e6, op_launch_ / n * 1e6,
                         op_d2h_ / n * 1e6, op_convc_ / n * 1e6, op_total_ / n * 1e6);
        }
        if (tp_prof_on()) {
            std::fprintf(stderr, "[tp2-prof] split_weights=%zu split_bytes=%.2f MiB split_ops=%zu\n",
                         tp_splits_, tp_split_bytes_ / 1048576.0, tp_split_ops_);
        }
        for (auto& b : scratch_) b.reset();
        for (auto& c : scratch_cap_) c = 0;
        if (staging_ptr_) { aclrtFreeHost(staging_ptr_); staging_ptr_ = nullptr; staging_cap_ = 0; }
        if (pin_b_) { aclrtFreeHost(pin_b_); pin_b_ = nullptr; pin_b_cap_ = 0; }
        if (pin_c_) { aclrtFreeHost(pin_c_); pin_c_ = nullptr; pin_c_cap_ = 0; }
        if (stream_) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        aclrtResetDevice(device_id_);
    }

    std::unique_ptr<DeviceBuffer> alloc(size_t bytes) override {
        return std::make_unique<AscendBuffer>(device_id_, bytes, false);
    }
    std::unique_ptr<DeviceBuffer> alloc_host(size_t bytes) override {
        return std::make_unique<AscendBuffer>(device_id_, bytes, true);
    }

    // ---- matmul -----------------------------------------------------------
    // c[m,n] = op(a) * op(b), op = transpose when trans_* is set.
    // Host pointers; data is staged through device scratch buffers.
    void matmul(const float* a, const float* b, float* c,
                int m, int k, int n, bool trans_a, bool trans_b) override {
        if (m <= 0 || k <= 0 || n <= 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (acl_matmul(a, b, c, m, k, n, trans_a, trans_b)) return;
        cpu_matmul(a, b, c, m, k, n, trans_a, trans_b);
    }

    void rmsnorm(const float* x, const float* w, float* out, int n, float eps) override {
        if (n <= 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (acl_rmsnorm(x, w, out, n, eps)) return;
        cpu_rmsnorm(x, w, out, n, eps);
    }

    // ---- device-resident fp16 weights -------------------------------------
    std::unique_ptr<DeviceBuffer> upload_f16(const float* src, size_t n) override {
        if (n == 0 || src == nullptr) return nullptr;
        std::lock_guard<std::mutex> lock(mu_);
        if (!bind_thread()) return nullptr;
        if (tp_enabled() && n >= tp_min_elems() && Tp2Pool::instance().available()) {
            // T-20: defer the device upload until the first matmul_f16_a knows
            // the [m,k] shape, then split the output rows across devices 0/1.
            // The host fp16 copy only lives until that first call. On any
            // split/upload failure materialize() falls back to a single-device
            // upload, so numerics stay identical to the non-split path.
            const bool prof = prof_on();
            using clk = std::chrono::steady_clock;
            auto t0 = prof ? clk::now() : clk::time_point();
            uint16_t* h = static_cast<uint16_t*>(std::malloc(n * sizeof(uint16_t)));
            if (h != nullptr) {
                convert_f32_to_f16(src, h, n);
                if (prof) {
                    prof_calls_++;
                    prof_bytes_ += n * sizeof(uint16_t);
                    prof_conv_s_ += std::chrono::duration<double>(clk::now() - t0).count();
                }
                return std::make_unique<AscendLazyF16Buffer>(device_id_, h, n);
            }
        }
        const bool prof = prof_on();
        using clk = std::chrono::steady_clock;
        auto t0 = prof ? clk::now() : clk::time_point();
        auto buf = alloc(n * sizeof(uint16_t));
        if (!buf || buf->ptr() == nullptr) return nullptr;
        auto t1 = prof ? clk::now() : clk::time_point();
        const size_t bytes = n * sizeof(uint16_t);
        // Reuse a grow-only pinned host staging buffer: a fresh std::vector per
        // tensor paid mmap + page-fault + zero-fill cost on every upload, and
        // pageable memory also slows the H2D copy.
        uint16_t* h = staging(bytes);
        std::vector<uint16_t> h_fallback;
        if (!h) {
            h_fallback.resize(n);
            h = h_fallback.data();
        }
        // Pipeline large tensors in a few disjoint chunks: convert chunk k+1
        // on the host while the H2D copy of chunk k is in flight. All chunks
        // live in disjoint staging regions, so no extra buffer is needed and
        // the single final sync covers every copy on the stream.
        const size_t kChunkElems = 2u << 20;  // 4 MiB fp16 per chunk
        const size_t n_chunks = (n >= kChunkElems * 2) ? ((n + kChunkElems - 1) / kChunkElems) : 1;
        const size_t chunk_n = ((n + n_chunks - 1) / n_chunks + 7) & ~static_cast<size_t>(7);
        char* dev = static_cast<char*>(buf->ptr());
        double conv_acc = 0.0;
        for (size_t start = 0; start < n; start += chunk_n) {
            const size_t len = (start + chunk_n < n) ? chunk_n : (n - start);
            auto c0 = prof ? clk::now() : clk::time_point();
            convert_f32_to_f16(src + start, h + start, len);
            if (prof) conv_acc += std::chrono::duration<double>(clk::now() - c0).count();
            if (aclrtMemcpyAsync(dev + start * sizeof(uint16_t), len * sizeof(uint16_t),
                                 h + start, len * sizeof(uint16_t),
                                 ACL_MEMCPY_HOST_TO_DEVICE, stream_) != ACL_ERROR_NONE) {
                LOG_ERROR("ascend upload_f16: copy failed");
                return nullptr;
            }
        }
        auto t2 = prof ? clk::now() : clk::time_point();
        if (aclrtSynchronizeStream(stream_) != ACL_ERROR_NONE) {
            LOG_ERROR("ascend upload_f16: copy failed");
            return nullptr;
        }
        if (prof) {
            auto t3 = clk::now();
            prof_calls_++;
            prof_bytes_ += bytes;
            prof_alloc_s_ += std::chrono::duration<double>(t1 - t0).count();
            prof_conv_s_ += conv_acc;
            prof_copy_s_ += std::chrono::duration<double>(t3 - t2).count();
        }
        return buf;
    }

    // C[m, n] = A[m, k] (device fp16, row-major contiguous) * B[k, n] (host fp32).
    bool matmul_f16_a(DeviceBuffer& a_dev, const float* b, float* c,
                      int m, int k, int n) override {
        if (m <= 0 || k <= 0 || n <= 0) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (!bind_thread()) return false;
        if (auto* lb = dynamic_cast<AscendLazyF16Buffer*>(&a_dev)) {
            const size_t need = sizeof(uint16_t) * static_cast<size_t>(m) * k;
            if (lb->size() < need) {
                LOG_ERROR("ascend matmul_f16_a: A buffer too small");
                return false;
            }
            if (lb->host_ != nullptr && !materialize(*lb, m, k)) return false;
            if (lb->p0_ == nullptr) {
                LOG_ERROR("ascend matmul_f16_a: A buffer not materialized");
                return false;
            }
            if (lb->rows0_ > 0) return matmul_split(*lb, b, c, m, k, n);
            return matmul_f16_core(lb->p0_, b, c, m, k, n);
        }
        const size_t abytes = sizeof(uint16_t) * static_cast<size_t>(m) * k;
        if (a_dev.size() < abytes || a_dev.ptr() == nullptr) {
            LOG_ERROR("ascend matmul_f16_a: A buffer too small");
            return false;
        }
        return matmul_f16_core(a_dev.ptr(), b, c, m, k, n);
    }

    // Single-device fp16 matmul core on the calling thread's device context.
    bool matmul_f16_core(void* dA, const float* b, float* c, int m, int k, int n) {
        const bool oprof = op_prof_on();
        using clk = std::chrono::steady_clock;
        const auto pstart = oprof ? clk::now() : clk::time_point();
        auto p0 = pstart;
        auto pt = [&](double& acc) {
            if (oprof) { auto now = clk::now(); acc += std::chrono::duration<double>(now - p0).count(); p0 = now; }
        };
        const size_t bbytes = sizeof(uint16_t) * static_cast<size_t>(k) * n;
        const size_t cbytes = sizeof(uint16_t) * static_cast<size_t>(m) * n;
        void* dB = scratch(1, bbytes);
        void* dC = scratch(2, cbytes);
        if (!dB || !dC) {
            LOG_ERROR("ascend matmul_f16_a: scratch allocation failed");
            return false;
        }
        // Reuse grow-only pinned staging buffers for the small B/C tensors: a
        // fresh std::vector per call paid mmap + page-fault cost and pageable
        // copies on every matmul (hundreds of calls per token).
        uint16_t* bh = pin_stage(&pin_b_, &pin_b_cap_, bbytes);
        std::vector<uint16_t> bh_fallback;
        if (!bh) { bh_fallback.resize(static_cast<size_t>(k) * n); bh = bh_fallback.data(); }
        pt(op_prep_);
        convert_f32_to_f16(b, bh, static_cast<size_t>(k) * n);
        pt(op_convb_);
        const bool blocking = blocking_io();
        const aclError h2d_err = blocking
            ? aclrtMemcpy(dB, bbytes, bh, bbytes, ACL_MEMCPY_HOST_TO_DEVICE)
            : aclrtMemcpyAsync(dB, bbytes, bh, bbytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_);
        if (h2d_err != ACL_ERROR_NONE) {
            LOG_ERROR("ascend matmul_f16_a: B H2D copy failed");
            if (!blocking) (void)aclrtSynchronizeStream(stream_);
            return false;
        }
        pt(op_h2d_);
        const int64_t dimsA[2] = {m, k}, stridesA[2] = {k, 1};
        const int64_t dimsB[2] = {k, n}, stridesB[2] = {n, 1};
        const int64_t dimsC[2] = {m, n}, stridesC[2] = {n, 1};
        aclTensor* tA = aclCreateTensor(dimsA, 2, ACL_FLOAT16, stridesA, 0, ACL_FORMAT_ND, dimsA, 2, dA);
        aclTensor* tB = aclCreateTensor(dimsB, 2, ACL_FLOAT16, stridesB, 0, ACL_FORMAT_ND, dimsB, 2, dB);
        aclTensor* tC = aclCreateTensor(dimsC, 2, ACL_FLOAT16, stridesC, 0, ACL_FORMAT_ND, dimsC, 2, dC);
        if (!tA || !tB || !tC) {
            LOG_ERROR("ascend matmul_f16_a: aclCreateTensor failed");
            // Drain the in-flight B H2D before returning: the caller may reuse
            // or free the pinned staging buffer on the next call.
            (void)aclrtSynchronizeStream(stream_);
            if (tA) aclDestroyTensor(tA);
            if (tB) aclDestroyTensor(tB);
            if (tC) aclDestroyTensor(tC);
            return false;
        }
        pt(op_maket_);
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        aclnnStatus st = aclnnMatmulGetWorkspaceSize(tA, tB, tC, /*cubeMathType=*/0, &ws, &ex);
        if (st != 0) {
            LOG_ERROR("aclnnMatmulGetWorkspaceSize failed: " + std::to_string(static_cast<int>(st)));
            (void)aclrtSynchronizeStream(stream_);
            aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
            return false;
        }
        pt(op_getws_);
        void* dws = scratch(3, ws);
        st = aclnnMatmul(dws, ws, ex, stream_);
        if (st != 0) {
            LOG_ERROR("aclnnMatmul failed: " + std::to_string(static_cast<int>(st)));
            (void)aclrtSynchronizeStream(stream_);
            aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
            return false;
        }
        pt(op_launch_);
        uint16_t* ch = pin_stage(&pin_c_, &pin_c_cap_, cbytes);
        std::vector<uint16_t> ch_fallback;
        if (!ch) { ch_fallback.resize(static_cast<size_t>(m) * n); ch = ch_fallback.data(); }
        bool io_ok = true;
        if (blocking) {
            // Wait for the kernel before the blocking D2H. The C values are
            // visible on the host as soon as aclrtMemcpy returns, so no
            // trailing sync (and no implicit sync: a blocking D2H issued right
            // after the launch races with the running kernel and can return
            // stale data; verified in exp_t6c, 524/540 mismatches).
            io_ok = wait_stream() == ACL_ERROR_NONE;
            if (io_ok) {
                io_ok = aclrtMemcpy(ch, cbytes, dC, cbytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_ERROR_NONE;
            }
        } else {
            // One stream sync for both the kernel and the D2H copy: same-stream
            // ordering makes the D2H wait for the kernel and the earlier B H2D.
            io_ok = aclrtMemcpyAsync(ch, cbytes, dC, cbytes, ACL_MEMCPY_DEVICE_TO_HOST, stream_) ==
                        ACL_ERROR_NONE &&
                    aclrtSynchronizeStream(stream_) == ACL_ERROR_NONE;
        }
        if (!io_ok) {
            LOG_ERROR("ascend matmul_f16_a: D2H copy failed");
            (void)aclrtSynchronizeStream(stream_);
        }
        // Descriptors are destroyed after the stream has drained (matching
        // the CANN samples and the acl_matmul path above).
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        if (!io_ok) return false;
        pt(op_d2h_);
        const size_t cn = static_cast<size_t>(m) * n;
        for (size_t i = 0; i < cn; ++i) {
            __fp16 v;
            std::memcpy(&v, &ch[i], sizeof(uint16_t));
            c[i] = static_cast<float>(v);
        }
        pt(op_convc_);
        if (oprof) {
            op_prof_calls_++;
            op_total_ += std::chrono::duration<double>(clk::now() - pstart).count();
        }
        return true;
    }

    // First matmul on a deferred weight: split rows across device 0 and device
    // 1 (both uploads run concurrently), or fall back to a single-device full
    // upload if the split is not possible (device 1 unavailable, upload error,
    // non-matching shape).
    bool materialize(AscendLazyF16Buffer& lb, size_t m, size_t k) {
        const bool can_split = tp_enabled() && lb.device_id_ == 0 && m >= 2 && m * k == lb.n_;
        Tp2Pool& pool = Tp2Pool::instance();
        if (can_split && pool.available()) {
            const size_t rows0 = m / 2;
            const size_t rows1 = m - rows0;
            const size_t b0 = rows0 * k * sizeof(uint16_t);
            const size_t b1 = rows1 * k * sizeof(uint16_t);
            uint16_t* host = lb.host_;
            void* p0 = nullptr;
            if (aclrtMalloc(&p0, b0, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) p0 = nullptr;
            struct Remote {
                void* p = nullptr;
                bool ok = false;
            } r;
            bool submitted = false;
            if (p0 != nullptr) {
                submitted = pool.submit([&r, host, rows0, k, b1] {
                    void* q = nullptr;
                    if (aclrtMalloc(&q, b1, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_ERROR_NONE) {
                        if (aclrtMemcpy(q, b1, host + rows0 * k, b1, ACL_MEMCPY_HOST_TO_DEVICE) ==
                            ACL_ERROR_NONE) {
                            r.p = q;
                            r.ok = true;
                        } else {
                            aclrtFree(q);
                        }
                    }
                });
            }
            bool ok0 = false;
            if (submitted) {
                ok0 = aclrtMemcpy(p0, b0, host, b0, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_ERROR_NONE;
                pool.wait();
            }
            if (p0 != nullptr && submitted && ok0 && r.ok) {
                lb.p0_ = p0;
                lb.p1_ = r.p;
                lb.rows0_ = rows0;
                lb.rows_ = m;
                lb.cols_ = k;
                std::free(lb.host_);
                lb.host_ = nullptr;
                tp_splits_++;
                tp_split_bytes_ += lb.n_ * sizeof(uint16_t);
                if (tp_prof_on()) {
                    LOG_INFO("tp2: split weight " + std::to_string(m) + "x" + std::to_string(k) +
                             " rows 0.." + std::to_string(rows0) + " dev0 / " +
                             std::to_string(rows0) + ".." + std::to_string(m) + " dev1");
                }
                return true;
            }
            if (r.ok && r.p != nullptr) pool.free_remote(r.p);
            if (p0 != nullptr) aclrtFree(p0);
            LOG_ERROR("tp2: split upload failed, falling back to single device");
        }
        // Single-device full upload.
        const size_t bytes = lb.n_ * sizeof(uint16_t);
        void* p0 = nullptr;
        if (aclrtMalloc(&p0, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE || p0 == nullptr) {
            LOG_ERROR("tp2: deferred weight upload failed");
            return false;
        }
        if (aclrtMemcpy(p0, bytes, lb.host_, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE) {
            LOG_ERROR("tp2: deferred weight H2D failed");
            aclrtFree(p0);
            return false;
        }
        lb.p0_ = p0;
        lb.p1_ = nullptr;
        lb.rows0_ = 0;
        lb.rows_ = m;
        lb.cols_ = k;
        std::free(lb.host_);
        lb.host_ = nullptr;
        return true;
    }

    // Run both halves concurrently: rows [0, rows0) on the calling thread /
    // device 0, rows [rows0, m) on the device-1 worker thread.
    bool matmul_split(AscendLazyF16Buffer& lb, const float* b, float* c, int m, int k, int n) {
        const int m0 = static_cast<int>(lb.rows0_);
        const int m1 = m - m0;
        if (m0 <= 0 || m1 <= 0) return false;
        Tp2Pool& pool = Tp2Pool::instance();
        Dev1Scratch* s = &pool.dev1;
        void* p1 = lb.p1_;
        float* c1 = c + static_cast<size_t>(m0) * n;
        bool wok = false;
        if (!pool.submit([s, p1, b, c1, m1, k, n, &wok] {
                wok = tp_dev1_run_f16(*s, p1, b, c1, m1, k, n);
            })) {
            LOG_ERROR("tp2: device-1 worker submit failed");
            return false;
        }
        const bool mok = matmul_f16_core(lb.p0_, b, c, m0, k, n);
        pool.wait();
        if (!mok || !wok) {
            LOG_ERROR("tp2: split matmul half failed (dev0=" + std::to_string(mok) +
                      " dev1=" + std::to_string(wok) + ")");
            return false;
        }
        tp_split_ops_++;
        return true;
    }

    // ---- remaining kernels: CPU fallback ----------------------------------
    void softmax(const float* x, float* out, int n) override { cpu_softmax(x, out, n); }
    void silu(const float* x, float* out, int n) override { cpu_silu(x, out, n); }
    void add(const float* a, const float* b, float* out, int n) override {
        for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
    }
    void scale_add(const float* a, float sa, const float* b, float sb,
                   float* out, int n) override {
        for (int i = 0; i < n; ++i) out[i] = a[i] * sa + b[i] * sb;
    }

    aclrtStream stream() const { return stream_; }

private:
    // ---- fp32 -> fp16 conversion (bit-identical to static_cast<__fp16>) ----
#if defined(__aarch64__) && defined(__GNUC__)
    __attribute__((target("+fp16")))
    static void convert_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
        // NEON vcvt_f16_f32 uses the same round-to-nearest-even as the scalar
        // __fp16 cast; verified bit-identical in acl-test's upload check.
        if (n >= 65536) {
            const long long nvec = static_cast<long long>(n / 8);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long long b = 0; b < nvec; ++b) {
                const size_t i = static_cast<size_t>(b) * 8;
                const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
                const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
                vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
            }
            for (size_t i = static_cast<size_t>(nvec) * 8; i < n; ++i) {
                const __fp16 v = static_cast<__fp16>(src[i]);
                std::memcpy(dst + i, &v, sizeof(uint16_t));
            }
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            const __fp16 v = static_cast<__fp16>(src[i]);
            std::memcpy(dst + i, &v, sizeof(uint16_t));
        }
    }
#else
    static void convert_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long i = 0; i < static_cast<long long>(n); ++i) {
            const __fp16 v = static_cast<__fp16>(src[i]);
            std::memcpy(dst + static_cast<size_t>(i), &v, sizeof(uint16_t));
        }
    }
#endif

    // I/O and wait-mode selection. On 310P / CANN 9.0.1 the async copy tasks are
    // ~5-10x slower than the blocking aclrtMemcpy (raw D2H: 64 KiB 380 us as
    // aclrtMemcpyAsync+sync vs 30 us blocking), and staging the copy inside the
    // stream also inflates the aclrtSynchronizeStream wait. Default to blocking
    // H2D/D2H copies. PROTO_DEV_IO=async restores the previous async-copy path;
    // PROTO_DEV_IO=sync keeps blocking copies but waits with
    // aclrtSynchronizeStream instead of aclrtStreamQuery polling.
    enum IoMode { kIoBlockingPoll = 0, kIoBlockingSync = 1, kIoAsync = 2 };
    static int io_mode() {
        static const int mode = [] {
            const char* e = std::getenv("PROTO_DEV_IO");
            if (e != nullptr && std::strcmp(e, "async") == 0) return static_cast<int>(kIoAsync);
            if (e != nullptr && std::strcmp(e, "sync") == 0) return static_cast<int>(kIoBlockingSync);
            return static_cast<int>(kIoBlockingPoll);
        }();
        return mode;
    }
    static bool blocking_io() { return io_mode() != kIoAsync; }

    // Wait for all queued stream work to finish. In the default blocking mode
    // poll aclrtStreamQuery until COMPLETE instead of calling
    // aclrtSynchronizeStream: on 310P / CANN 9.0.1 the latter adds ~65 us of
    // fixed latency over the real kernel completion (exp_t6d, 512x2048x1:
    // sync wait 107 us vs query-spin wait 42 us, same correctness). Falls back
    // to aclrtSynchronizeStream on query error or after ~90 ms of polling so a
    // stuck stream cannot spin forever. Returns ACL_ERROR_NONE on success.
    aclError wait_stream() {
        if (io_mode() != kIoBlockingPoll) {
            return aclrtSynchronizeStream(stream_);
        }
        constexpr int kMaxPolls = 65536;  // ~1.4 us per poll => ~90 ms bound
        for (int i = 0; i < kMaxPolls; ++i) {
            aclrtStreamStatus st = ACL_STREAM_STATUS_NOT_READY;
            if (aclrtStreamQuery(stream_, &st) != ACL_ERROR_NONE) break;
            if (st == ACL_STREAM_STATUS_COMPLETE) return ACL_ERROR_NONE;
            if ((i & 31) == 31) sched_yield();
        }
        return aclrtSynchronizeStream(stream_);
    }

    // Grow-only pinned host staging buffer. The forward pass drives uploads
    // and matmuls from a single thread, so no locking is needed.
    static uint16_t* pin_stage(void** ptr, size_t* cap, size_t bytes) {
        if (*cap < bytes) {
            if (*ptr) { aclrtFreeHost(*ptr); *ptr = nullptr; *cap = 0; }
            void* p = nullptr;
            if (aclrtMallocHost(&p, bytes) != ACL_ERROR_NONE || p == nullptr) return nullptr;
            *ptr = p;
            *cap = bytes;
        }
        return static_cast<uint16_t*>(*ptr);
    }
    uint16_t* staging(size_t bytes) { return pin_stage(&staging_ptr_, &staging_cap_, bytes); }

    // Grow-only device scratch buffer (indexed slots avoid re-malloc churn).
    void* scratch(int idx, size_t bytes) {
        if (bytes == 0) return nullptr;
        if (scratch_cap_[idx] < bytes) {
            scratch_[idx].reset();  // free the old buffer before allocating the new one
            scratch_[idx] = alloc(bytes);
            scratch_cap_[idx] = scratch_[idx] ? bytes : 0;
        }
        return scratch_[idx] ? scratch_[idx]->ptr() : nullptr;
    }

    static constexpr int kScratchSlots = 5;

    // ---- matmul on ACLNN --------------------------------------------------
    // ACL device context is per-thread: a worker thread (e.g. the HTTP handler) that
    // never called aclrtSetDevice cannot allocate/launch on the device. Bind the
    // calling thread once (thread_local guard).
    bool bind_thread() {
        static thread_local int bound = -1;
        if (bound == static_cast<int>(device_id_)) return true;
        aclError err = aclrtSetDevice(device_id_);
        if (err != ACL_ERROR_NONE) {
            LOG_ERROR("ascend: aclrtSetDevice on worker thread failed: " + std::to_string(err));
            return false;
        }
        bound = static_cast<int>(device_id_);
        return true;
    }

    bool acl_matmul(const float* a, const float* b, float* c,
                    int m, int k, int n, bool trans_a, bool trans_b) {
        if (!bind_thread()) return false;
        const size_t abytes = sizeof(float) * static_cast<size_t>(m) * k;
        const size_t bbytes = sizeof(float) * static_cast<size_t>(k) * n;
        const size_t cbytes = sizeof(float) * static_cast<size_t>(m) * n;

        // aclnnMatmul takes row-major [m,k] x [k,n]; transpose on the host
        // side if the caller passed the transposed layout.
        const float* hA = a;
        const float* hB = b;
        std::vector<float> ta, tb;
        if (trans_a) {
            ta.resize(static_cast<size_t>(m) * k);
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < k; ++j) ta[static_cast<size_t>(i) * k + j] = a[static_cast<size_t>(j) * m + i];
            hA = ta.data();
        }
        if (trans_b) {
            tb.resize(static_cast<size_t>(k) * n);
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < n; ++j) tb[static_cast<size_t>(i) * n + j] = b[static_cast<size_t>(j) * k + i];
            hB = tb.data();
        }

        void* dA = scratch(0, abytes);
        void* dB = scratch(1, bbytes);
        void* dC = scratch(2, cbytes);
        if (!dA || !dB || !dC) {
            LOG_ERROR("ascend matmul: device scratch allocation failed");
            return false;
        }
        const bool blocking = blocking_io();
        const aclError h2d_err =
            blocking ? (aclrtMemcpy(dA, abytes, hA, abytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_ERROR_NONE
                            ? aclrtMemcpy(dB, bbytes, hB, bbytes, ACL_MEMCPY_HOST_TO_DEVICE)
                            : ACL_ERROR_RT_MEMORY_ALLOCATION)
                     : (aclrtMemcpyAsync(dA, abytes, hA, abytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_) ==
                                ACL_ERROR_NONE
                            ? aclrtMemcpyAsync(dB, bbytes, hB, bbytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_)
                            : ACL_ERROR_RT_MEMORY_ALLOCATION);
        if (h2d_err != ACL_ERROR_NONE) {
            LOG_ERROR("ascend matmul: H2D copy failed");
            if (!blocking) (void)aclrtSynchronizeStream(stream_);
            return false;
        }

        const int64_t dimsA[2] = {m, k}, stridesA[2] = {k, 1};
        const int64_t dimsB[2] = {k, n}, stridesB[2] = {n, 1};
        const int64_t dimsC[2] = {m, n}, stridesC[2] = {n, 1};
        aclTensor* tA = aclCreateTensor(dimsA, 2, ACL_FLOAT, stridesA, 0, ACL_FORMAT_ND, dimsA, 2, dA);
        aclTensor* tB = aclCreateTensor(dimsB, 2, ACL_FLOAT, stridesB, 0, ACL_FORMAT_ND, dimsB, 2, dB);
        aclTensor* tC = aclCreateTensor(dimsC, 2, ACL_FLOAT, stridesC, 0, ACL_FORMAT_ND, dimsC, 2, dC);
        if (!tA || !tB || !tC) {
            LOG_ERROR("ascend matmul: aclCreateTensor failed");
            if (tA) aclDestroyTensor(tA);
            if (tB) aclDestroyTensor(tB);
            if (tC) aclDestroyTensor(tC);
            return false;
        }

        // cubeMathType = 1: ALLOW_FP32_DOWN_PRECISION. 310P's cube unit has no
        // fp32 math; with this flag fp32 inputs run through fp16 on the cube.
        constexpr int8_t kCubeMathFp32DownPrecision = 1;
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        aclnnStatus st = aclnnMatmulGetWorkspaceSize(tA, tB, tC, kCubeMathFp32DownPrecision, &ws, &ex);
        if (st != 0) {
            LOG_ERROR("aclnnMatmulGetWorkspaceSize failed: " + std::to_string(static_cast<int>(st)));
            aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
            return false;
        }
        void* dws = scratch(3, ws);
        st = aclnnMatmul(dws, ws, ex, stream_);
        // NOTE: deliberately no aclDestroyAclOpExecutor(ex): on CANN 9.0.1 /
        // 310P destroying the executor corrupts the next op (shape change =>
        // crash in op::mem::KernelTensor::SetOwnerNode). Matches the CANN
        // samples, which never destroy the executor.
        if (st != 0) {
            LOG_ERROR("aclnnMatmul failed: " + std::to_string(static_cast<int>(st)));
            aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
            return false;
        }
        aclError sync = wait_stream();
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        if (sync != ACL_ERROR_NONE) {
            LOG_ERROR("ascend matmul: stream sync failed: " + std::to_string(sync));
            return false;
        }
        if (blocking) {
            if (aclrtMemcpy(c, cbytes, dC, cbytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_ERROR_NONE) {
                LOG_ERROR("ascend matmul: D2H copy failed");
                return false;
            }
            return true;
        }
        if (aclrtMemcpyAsync(c, cbytes, dC, cbytes, ACL_MEMCPY_DEVICE_TO_HOST, stream_) != ACL_ERROR_NONE) {
            LOG_ERROR("ascend matmul: D2H copy failed");
            return false;
        }
        if (aclrtSynchronizeStream(stream_) != ACL_ERROR_NONE) {
            LOG_ERROR("ascend matmul: D2H sync failed");
            return false;
        }
        return true;
    }

    // ---- rmsnorm on ACLNN -------------------------------------------------
    // x is a single vector [1, n]; gamma [n]; eps as in the CPU reference:
    // out[i] = x[i] * rsqrt(mean(x^2) + eps) * gamma[i].
    bool acl_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
        if (!bind_thread()) return false;
        const size_t bytes = sizeof(float) * static_cast<size_t>(n);
        void* dX = scratch(0, bytes);
        void* dW = scratch(1, bytes);
        void* dY = scratch(2, bytes);
        void* dR = scratch(3, sizeof(float));
        if (!dX || !dW || !dY || !dR) {
            LOG_ERROR("ascend rmsnorm: device scratch allocation failed");
            return false;
        }
        const bool blocking = blocking_io();
        const aclError h2d_err =
            blocking ? (aclrtMemcpy(dX, bytes, x, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_ERROR_NONE
                            ? aclrtMemcpy(dW, bytes, w, bytes, ACL_MEMCPY_HOST_TO_DEVICE)
                            : ACL_ERROR_RT_MEMORY_ALLOCATION)
                     : (aclrtMemcpyAsync(dX, bytes, x, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_) ==
                                ACL_ERROR_NONE
                            ? aclrtMemcpyAsync(dW, bytes, w, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_)
                            : ACL_ERROR_RT_MEMORY_ALLOCATION);
        if (h2d_err != ACL_ERROR_NONE) {
            LOG_ERROR("ascend rmsnorm: H2D copy failed");
            if (!blocking) (void)aclrtSynchronizeStream(stream_);
            return false;
        }
        const int64_t dimsX[2] = {1, n}, stridesX[2] = {n, 1};
        const int64_t dimsG[1] = {n}, stridesG[1] = {1};
        const int64_t dimsR[1] = {1}, stridesR[1] = {1};
        aclTensor* tX = aclCreateTensor(dimsX, 2, ACL_FLOAT, stridesX, 0, ACL_FORMAT_ND, dimsX, 2, dX);
        aclTensor* tG = aclCreateTensor(dimsG, 1, ACL_FLOAT, stridesG, 0, ACL_FORMAT_ND, dimsG, 1, dW);
        aclTensor* tY = aclCreateTensor(dimsX, 2, ACL_FLOAT, stridesX, 0, ACL_FORMAT_ND, dimsX, 2, dY);
        aclTensor* tR = aclCreateTensor(dimsR, 1, ACL_FLOAT, stridesR, 0, ACL_FORMAT_ND, dimsR, 1, dR);
        if (!tX || !tG || !tY || !tR) {
            LOG_ERROR("ascend rmsnorm: aclCreateTensor failed");
            if (tX) aclDestroyTensor(tX);
            if (tG) aclDestroyTensor(tG);
            if (tY) aclDestroyTensor(tY);
            if (tR) aclDestroyTensor(tR);
            return false;
        }
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        aclnnStatus st = aclnnRmsNormGetWorkspaceSize(tX, tG, static_cast<double>(eps), tY, tR, &ws, &ex);
        if (st != 0) {
            LOG_ERROR("aclnnRmsNormGetWorkspaceSize failed: " + std::to_string(static_cast<int>(st)));
            aclDestroyTensor(tX); aclDestroyTensor(tG); aclDestroyTensor(tY); aclDestroyTensor(tR);
            return false;
        }
        void* dws = scratch(4, ws);
        st = aclnnRmsNorm(dws, ws, ex, stream_);
        if (st != 0) {
            LOG_ERROR("aclnnRmsNorm failed: " + std::to_string(static_cast<int>(st)));
            aclDestroyTensor(tX); aclDestroyTensor(tG); aclDestroyTensor(tY); aclDestroyTensor(tR);
            return false;
        }
        aclError sync = wait_stream();
        aclDestroyTensor(tX); aclDestroyTensor(tG); aclDestroyTensor(tY); aclDestroyTensor(tR);
        if (sync != ACL_ERROR_NONE) {
            LOG_ERROR("ascend rmsnorm: stream sync failed: " + std::to_string(sync));
            return false;
        }
        if (blocking) {
            if (aclrtMemcpy(out, bytes, dY, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_ERROR_NONE) {
                LOG_ERROR("ascend rmsnorm: D2H copy failed");
                return false;
            }
            return true;
        }
        if (aclrtMemcpyAsync(out, bytes, dY, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream_) != ACL_ERROR_NONE ||
            aclrtSynchronizeStream(stream_) != ACL_ERROR_NONE) {
            LOG_ERROR("ascend rmsnorm: D2H copy failed");
            return false;
        }
        return true;
    }

    // ---- CPU reference kernels (fallback) ---------------------------------
    static void cpu_matmul(const float* a, const float* b, float* c,
                           int m, int k, int n, bool trans_a, bool trans_b) {
        std::vector<float> A(m * k), B(k * n);
        if (trans_a) {
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < k; ++j) A[i * k + j] = a[j * m + i];
        } else {
            std::memcpy(A.data(), a, static_cast<size_t>(m) * k * sizeof(float));
        }
        if (trans_b) {
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < n; ++j) B[i * n + j] = b[j * k + i];
        } else {
            std::memcpy(B.data(), b, static_cast<size_t>(k) * n * sizeof(float));
        }
        for (int i = 0; i < m; ++i) {
            const float* ar = A.data() + static_cast<size_t>(i) * k;
            float* cr = c + static_cast<size_t>(i) * n;
            for (int j = 0; j < n; ++j) {
                float sum = 0;
                for (int p = 0; p < k; ++p) sum += ar[p] * B[static_cast<size_t>(p) * n + j];
                cr[j] = sum;
            }
        }
    }
    static void cpu_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
        float sum = 0;
        for (int i = 0; i < n; ++i) sum += x[i] * x[i];
        float inv = 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    }
    static void cpu_softmax(const float* x, float* out, int n) {
        float maxv = x[0];
        for (int i = 1; i < n; ++i) maxv = std::max(maxv, x[i]);
        float sum = 0;
        for (int i = 0; i < n; ++i) { out[i] = std::exp(x[i] - maxv); sum += out[i]; }
        float inv = 1.0f / sum;
        for (int i = 0; i < n; ++i) out[i] *= inv;
    }
    static void cpu_silu(const float* x, float* out, int n) {
        for (int i = 0; i < n; ++i) out[i] = x[i] / (1.0f + std::exp(-x[i]));
    }

    static bool prof_on() {
        static const bool on = std::getenv("PROTO_UPLOAD_PROF") != nullptr;
        return on;
    }
    static bool op_prof_on() {
        static const bool on = std::getenv("PROTO_OP_PROF") != nullptr;
        return on;
    }
    size_t op_prof_calls_ = 0;
    double op_prep_ = 0, op_convb_ = 0, op_h2d_ = 0, op_maket_ = 0, op_getws_ = 0;
    double op_launch_ = 0, op_d2h_ = 0, op_convc_ = 0, op_total_ = 0;
    size_t prof_calls_ = 0;
    size_t prof_bytes_ = 0;
    double prof_alloc_s_ = 0, prof_conv_s_ = 0, prof_copy_s_ = 0;
    void* staging_ptr_ = nullptr;
    size_t staging_cap_ = 0;
    void* pin_b_ = nullptr;
    size_t pin_b_cap_ = 0;
    void* pin_c_ = nullptr;
    size_t pin_c_cap_ = 0;
    // Serializes kernel launches and the per-backend scratch/pin buffers
    // across concurrent forward slots (the CPU phases of other slots overlap
    // with a device call; device calls themselves run one at a time).
    std::mutex mu_;
    size_t tp_splits_ = 0;
    size_t tp_split_bytes_ = 0;
    size_t tp_split_ops_ = 0;
    uint32_t device_id_ = 0;
    aclrtStream stream_ = nullptr;
    std::unique_ptr<DeviceBuffer> scratch_[kScratchSlots];
    size_t scratch_cap_[kScratchSlots] = {};
};

std::unique_ptr<Backend> make_ascend_backend() {
    // aclInit is process-global; tolerate a repeated call. Without it
    // aclrtSetDevice fails, which is why the old probe always returned null.
    aclError err = aclInit(nullptr);
    if (err != ACL_ERROR_NONE && err != ACL_ERROR_REPEAT_INITIALIZE) return nullptr;
    // Probe: try to set device 0. If ACL is missing or no device, return null.
    err = aclrtSetDevice(0);
    if (err != ACL_ERROR_NONE) return nullptr;
    // NOTE: do NOT aclrtResetDevice here: a reset between the probe and the
    // backend's own aclrtSetDevice leaves the op state broken (the first call
    // after a shape change then returns wrong results). init() owns the
    // device session and shutdown() resets it.
    auto be = std::make_unique<AscendBackend>();
    return be;
}

#else  // !PROTO_HAS_ASCEND

std::unique_ptr<Backend> make_ascend_backend() { return nullptr; }

#endif  // PROTO_HAS_ASCEND

}  // namespace proto::device