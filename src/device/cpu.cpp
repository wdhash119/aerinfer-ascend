// proto/device/cpu.cpp — CPU/NEON reference backend.
#include "proto/device.h"

#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <vector>

namespace proto::device {

namespace {

class HostBuffer : public DeviceBuffer {
public:
    explicit HostBuffer(size_t bytes) : data_(std::make_unique<unsigned char[]>(bytes)), size_(bytes) {}
    void* ptr() override { return data_.get(); }
    size_t size() const override { return size_; }
    bool is_host() const override { return true; }

private:
    std::unique_ptr<unsigned char[]> data_;
    size_t size_;
};

void matmul_ref(const float* a, const float* b, float* c,
                int m, int k, int n, bool trans_a, bool trans_b) {
    // c[m,n] = op(a)[m,k] * op(b)[k,n]
    std::vector<float> A(m * k), B(k * n);
    if (trans_a) {
        // a is [k,m] row-major -> A[m,k]
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < k; ++j) A[i * k + j] = a[j * m + i];
    } else {
        std::memcpy(A.data(), a, static_cast<size_t>(m) * k * sizeof(float));
    }
    if (trans_b) {
        // b is [n,k] row-major -> B[k,n]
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

void matmul_neon(const float* a, const float* b, float* c,
                 int m, int k, int n, bool trans_a, bool trans_b) {
    if (trans_a || trans_b || k % 4 != 0 || n % 4 != 0) {
        matmul_ref(a, b, c, m, k, n, trans_a, trans_b);
        return;
    }
    // c[i,j] = sum_p a[i,p]*b[p,j], vectorized over j with NEON.
    for (int i = 0; i < m; ++i) {
        const float* ar = a + static_cast<size_t>(i) * k;
        float* cr = c + static_cast<size_t>(i) * n;
        std::fill(cr, cr + n, 0.0f);
        for (int p = 0; p < k; ++p) {
            float32x4_t av = vdupq_n_f32(ar[p]);
            const float* br = b + static_cast<size_t>(p) * n;
            for (int j = 0; j < n; j += 4) {
                float32x4_t bv = vld1q_f32(br + j);
                float32x4_t acc = vld1q_f32(cr + j);
                // vfmaq_f32(a, b, c) = a + b*c
                vst1q_f32(cr + j, vfmaq_f32(acc, bv, av));
            }
        }
    }
}

void rmsnorm_neon(const float* x, const float* weight, float* out, int n, float eps) {
    // sum of squares
    float32x4_t sumsq = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        sumsq = vfmaq_f32(sumsq, v, v);
    }
    float sum = vaddvq_f32(sumsq);
    for (; i < n; ++i) sum += x[i] * x[i];
    float rms = std::sqrt(sum / static_cast<float>(n) + eps);
    float inv = 1.0f / rms;
    for (int j = 0; j < n; ++j) out[j] = x[j] * inv * weight[j];
}

void softmax_neon(const float* x, float* out, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; ++i) maxv = std::max(maxv, x[i]);
    float sum = 0;
    for (int i = 0; i < n; ++i) {
        out[i] = std::exp(x[i] - maxv);
        sum += out[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) out[i] *= inv;
}

void silu_neon(const float* x, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = x[i] / (1.0f + std::exp(-x[i]));
}

void add_ref(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

void scale_add_ref(const float* a, float sa, const float* b, float sb, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = a[i] * sa + b[i] * sb;
}

class CpuBackend : public Backend {
public:
    std::string name() const override { return "cpu"; }
    bool init(int) override { return true; }
    void shutdown() override {}

    std::unique_ptr<DeviceBuffer> alloc(size_t bytes) override {
        return std::make_unique<HostBuffer>(bytes);
    }
    std::unique_ptr<DeviceBuffer> alloc_host(size_t bytes) override {
        return std::make_unique<HostBuffer>(bytes);
    }

    void matmul(const float* a, const float* b, float* c,
                int m, int k, int n, bool trans_a, bool trans_b) override {
        matmul_neon(a, b, c, m, k, n, trans_a, trans_b);
    }
    void rmsnorm(const float* x, const float* weight, float* out, int n, float eps) override {
        rmsnorm_neon(x, weight, out, n, eps);
    }
    void softmax(const float* x, float* out, int n) override { softmax_neon(x, out, n); }
    void silu(const float* x, float* out, int n) override { silu_neon(x, out, n); }
    void add(const float* a, const float* b, float* out, int n) override {
        add_ref(a, b, out, n);
    }
    void scale_add(const float* a, float sa, const float* b, float sb,
                   float* out, int n) override {
        scale_add_ref(a, sa, b, sb, out, n);
    }
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend() {
    return std::make_unique<CpuBackend>();
}

// DeviceBuffer copy helpers.
void DeviceBuffer::copy_from_host(const void* src, size_t bytes) {
    if (is_host()) {
        std::memcpy(ptr(), src, bytes);
    } else {
        // NPU path: later, via aclrtMemcpy.
        std::memcpy(ptr(), src, bytes);
    }
}

void DeviceBuffer::copy_to_host(void* dst, size_t bytes) const {
    if (const_cast<DeviceBuffer*>(this)->is_host()) {
        std::memcpy(dst, const_cast<DeviceBuffer*>(this)->ptr(), bytes);
    } else {
        std::memcpy(dst, const_cast<DeviceBuffer*>(this)->ptr(), bytes);
    }
}

std::unique_ptr<Backend> Backend::create(const std::string& name) {
    if (name == "cpu" || name.empty()) return make_cpu_backend();
    if (name == "ascend" || name == "npu") {
        auto be = make_ascend_backend();
        if (be) return be;
        LOG_WARN("ascend backend unavailable, falling back to cpu");
        return make_cpu_backend();
    }
    return make_cpu_backend();
}

}  // namespace proto::device
