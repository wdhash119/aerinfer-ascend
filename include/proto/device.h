// proto/device.h — device backend abstraction: Ascend 310P (ACL) and CPU/NEON.
#pragma once

#include "proto/common.h"
#include "proto/tensor.h"

#include <cstddef>
#include <vector>
#include <memory>
#include <string>

namespace proto::device {

// A contiguous device memory region (NPU or host).
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    virtual ~DeviceBuffer() = default;

    virtual void* ptr() = 0;
    virtual size_t size() const = 0;
    virtual bool is_host() const = 0;

    // Copy helpers (synchronous for the prototype).
    void copy_from_host(const void* src, size_t bytes);
    void copy_to_host(void* dst, size_t bytes) const;
};

// Backend capability + lifecycle.
class Backend {
public:
    virtual ~Backend() = default;

    static std::unique_ptr<Backend> create(const std::string& name);

    virtual std::string name() const = 0;
    virtual bool init(int device_id) = 0;
    virtual void shutdown() = 0;

    // Memory
    virtual std::unique_ptr<DeviceBuffer> alloc(size_t bytes) = 0;
    virtual std::unique_ptr<DeviceBuffer> alloc_host(size_t bytes) = 0;

    // Kernels (all operate on float32 for the prototype; NPU path later).
    virtual void matmul(const float* a, const float* b, float* c,
                        int m, int k, int n, bool trans_a, bool trans_b) = 0;
    virtual void rmsnorm(const float* x, const float* weight, float* out,
                         int n, float eps) = 0;
    virtual void softmax(const float* x, float* out, int n) = 0;
    virtual void silu(const float* x, float* out, int n) = 0;
    virtual void add(const float* a, const float* b, float* out, int n) = 0;
    virtual void scale_add(const float* a, float sa, const float* b, float sb,
                           float* out, int n) = 0;

    // --- device-resident weights (optional; default = unsupported) ----------
    // Upload host floats to device memory as fp16 (returns nullptr when the
    // backend does not support it). Used to keep dequantized weight matrices
    // resident across decode steps.
    virtual std::unique_ptr<DeviceBuffer> upload_f16(const float* src, size_t n) {
        (void)src;
        (void)n;
        return nullptr;
    }
    // C[m, n] = A[m, k] * B[k, n] where A is a device-resident fp16 matrix
    // (row-major contiguous, from upload_f16) and B / C are host float32.
    // Returns false when unsupported or the op fails.
    virtual bool matmul_f16_a(DeviceBuffer& a_dev, const float* b, float* c,
                              int m, int k, int n) {
        (void)a_dev;
        (void)b;
        (void)c;
        (void)m;
        (void)k;
        (void)n;
        return false;
    }
};

// CPU/NEON backend (always available; reference implementation).
std::unique_ptr<Backend> make_cpu_backend();

// Ascend 310P backend via ACL. Returns nullptr when ACL is unavailable.
std::unique_ptr<Backend> make_ascend_backend();

}  // namespace proto::device
