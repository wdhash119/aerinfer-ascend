// proto/device/ascend_ops.cpp — Pure-device Ascend 310P CANN 9.3 primitives.
#include "proto/device/ascend_ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef PROTO_HAS_ASCEND
#include <dlfcn.h>
#include "aclnnop/aclnn_abs.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_argmax.h"
#include "aclnnop/aclnn_batch_matmul.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_clamp.h"
#include "aclnnop/aclnn_div.h"
#include "aclnnop/aclnn_exp.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_reduce_sum.h"
#include "aclnnop/aclnn_rms_norm.h"
#include "aclnnop/aclnn_sigmoid.h"
#include "aclnnop/aclnn_sign.h"
#include "aclnnop/aclnn_silu.h"
#include "aclnnop/aclnn_softmax.h"
#include "aclnnop/aclnn_softplus.h"
#include "aclnnop/aclnn_sqrt.h"
#include "aclnnop/aclnn_scatter_nd_update.h"
#include "aclnnop/aclnn_topk.h"
#ifdef PROTO_HAS_CANN93
#include "aclnnop/aclnn_dynamic_quant.h"
#include "aclnnop/aclnn_quant_matmul_v4.h"
#endif
#endif

namespace proto::device::ascend {

// ---------------------------------------------------------------------------
// FP16 conversion helpers
// ---------------------------------------------------------------------------

uint16_t f32_to_f16_bits(float v) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

float f16_bits_to_f32(uint16_t h) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// ---------------------------------------------------------------------------
// Host Weight Packers
// ---------------------------------------------------------------------------

void pack_fp16_nz_from_nk_f32(const float* w_nk, uint16_t* dst_nz, int N, int K) {
    // Logical [K, N] -> physical [N/16, K/16, 16, 16]:
    // Element (r=k, c=n) comes from w_nk[n * K + k].
    const int n16 = N / 16;
    const int k16 = K / 16;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
    for (int nb = 0; nb < n16; ++nb) {
        for (int kb = 0; kb < k16; ++kb) {
            uint16_t* block = dst_nz + (static_cast<size_t>(nb) * k16 + kb) * 256;
            const int n0 = nb * 16;
            const int k0 = kb * 16;
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    block[r * 16 + c] = f32_to_f16_bits(
                        w_nk[static_cast<size_t>(n0 + c) * K + (k0 + r)]);
                }
            }
        }
    }
}

void pack_int8_nz_from_nk_f32(const float* w_nk, int8_t* dst_nz, float* dst_scale_n, int N, int K) {
    // Step 1: compute per-output-channel symmetric scale[N].
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float a = std::fabs(row[k]);
            if (a > amax) amax = a;
        }
        dst_scale_n[n] = std::max(amax / 127.0f, 1e-8f);
    }

    // Step 2: quantize and pack into INT8 FRACTAL_NZ [K/32, N/16, 16, 32].
    // Physical offset for (n, k): (((k/32)*(N/16) + (n/16))*16 + (n%16))*32 + (k%32).
    const int n16 = N / 16;
    const int k32 = K / 32;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
    for (int kb = 0; kb < k32; ++kb) {
        for (int nb = 0; nb < n16; ++nb) {
            int8_t* block = dst_nz + (static_cast<size_t>(kb) * n16 + nb) * 512;
            const int n0 = nb * 16;
            const int k0 = kb * 32;
            for (int rn = 0; rn < 16; ++rn) {
                const int n = n0 + rn;
                const float inv_s = 1.0f / dst_scale_n[n];
                const float* row = w_nk + static_cast<size_t>(n) * K + k0;
                int8_t* dst = block + rn * 32;
                for (int ck = 0; ck < 32; ++ck) {
                    int q = static_cast<int>(std::lrintf(row[ck] * inv_s));
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    dst[ck] = static_cast<int8_t>(q);
                }
            }
        }
    }
}

void pack_w4_cube_from_nk_f32(const float* w_nk, int8_t* dst_codes,
                              uint16_t* dst_scale, uint16_t* dst_offset,
                              uint16_t* dst_wsum, int N, int K) {
    // Physical codes: [N/16, G, 2, 16, 32] int8 (low nibble = even k, high nibble = odd k).
    // Physical metadata: [N/16, G, 16] fp16.
    constexpr int GSIZE = 128;
    const int n16 = N / 16;
    const int G = K / GSIZE;
    static const bool kPerChan = []() {
        const char* e = std::getenv("PROTO_MOE_W4_PERCHAN");
        return e && e[0] == '1';
    }();

    if (kPerChan) {
        // Per-channel symmetric W4 (offset=0), same scale across all K groups.
        std::vector<uint16_t> ch_sbits(static_cast<size_t>(N));
        std::vector<uint16_t> ch_obits(static_cast<size_t>(N));
        std::vector<float> ch_seff(static_cast<size_t>(N));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int n = 0; n < N; ++n) {
            const float* row_full = w_nk + static_cast<size_t>(n) * K;
            float amax = 0.0f;
            for (int i = 0; i < K; ++i) {
                const float v = std::fabs(row_full[i]);
                if (v > amax) amax = v;
            }
            const uint16_t s_bits = f32_to_f16_bits(amax < 1e-8f ? 1.0f : amax / 7.0f);
            const uint16_t o_bits = f32_to_f16_bits(0.0f);
            ch_sbits[static_cast<size_t>(n)] = s_bits;
            ch_obits[static_cast<size_t>(n)] = o_bits;
            ch_seff[static_cast<size_t>(n)] = std::max(f16_bits_to_f32(s_bits), 1e-7f);
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
        for (int nb = 0; nb < n16; ++nb) {
            for (int g = 0; g < G; ++g) {
                const int n0 = nb * 16;
                const int k0 = g * GSIZE;
                const size_t meta_base = (static_cast<size_t>(nb) * G + g) * 16;
                int8_t* code_tile = dst_codes + (static_cast<size_t>(nb) * G + g) * (2 * 16 * 32);
                for (int rn = 0; rn < 16; ++rn) {
                    const int n = n0 + rn;
                    const uint16_t s_bits = ch_sbits[static_cast<size_t>(n)];
                    const uint16_t o_bits = ch_obits[static_cast<size_t>(n)];
                    const float s_eff = ch_seff[static_cast<size_t>(n)];
                    const float inv_s = 1.0f / s_eff;
                    const float* row = w_nk + static_cast<size_t>(n) * K + k0;
                    int sum_q = 0;
                    for (int sub = 0; sub < 2; ++sub) {
                        int8_t* dst32 = code_tile + (sub * 16 + rn) * 32;
                        const float* src64 = row + sub * 64;
                        for (int b = 0; b < 32; ++b) {
                            int q0 = static_cast<int>(std::lrintf(src64[2 * b] * inv_s));
                            int q1 = static_cast<int>(std::lrintf(src64[2 * b + 1] * inv_s));
                            q0 = std::max(-8, std::min(7, q0));
                            q1 = std::max(-8, std::min(7, q1));
                            sum_q += q0 + q1;
                            const uint8_t packed = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                            dst32[b] = static_cast<int8_t>(packed);
                        }
                    }
                    dst_scale[meta_base + rn] = s_bits;
                    dst_offset[meta_base + rn] = o_bits;
                    dst_wsum[meta_base + rn] = f32_to_f16_bits(static_cast<float>(sum_q));
                }
            }
        }
        return;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
    for (int nb = 0; nb < n16; ++nb) {
        for (int g = 0; g < G; ++g) {
            const int n0 = nb * 16;
            const int k0 = g * GSIZE;
            const size_t meta_base = (static_cast<size_t>(nb) * G + g) * 16;
            int8_t* code_tile = dst_codes + (static_cast<size_t>(nb) * G + g) * (2 * 16 * 32);

            for (int rn = 0; rn < 16; ++rn) {
                const float* row = w_nk + static_cast<size_t>(n0 + rn) * K + k0;
                float vmin = row[0], vmax = row[0];
                for (int i = 1; i < GSIZE; ++i) {
                    if (row[i] < vmin) vmin = row[i];
                    if (row[i] > vmax) vmax = row[i];
                }
                const float range = vmax - vmin;
                uint16_t s_bits = 0, o_bits = 0;
                float s_eff = 1.0f, o_eff = 0.0f;
                if (range < 1e-8f) {
                    if (std::fabs(vmin) < 1e-8f) {
                        s_bits = f32_to_f16_bits(1.0f);
                        o_bits = f32_to_f16_bits(0.0f);
                        s_eff = 1.0f;
                        o_eff = 0.0f;
                    } else {
                        s_bits = f32_to_f16_bits(std::fabs(vmin) / 7.0f);
                        s_eff = f16_bits_to_f32(s_bits);
                        if (s_eff < 1e-7f) s_eff = 1e-7f;
                        o_bits = f32_to_f16_bits(0.0f);
                        o_eff = 0.0f;
                    }
                } else {
                    s_bits = f32_to_f16_bits(range / 15.0f);
                    s_eff = f16_bits_to_f32(s_bits);
                    if (s_eff < 1e-7f) {
                        s_bits = f32_to_f16_bits(1e-7f);
                        s_eff = f16_bits_to_f32(s_bits);
                    }
                    const float off_f = -8.0f - vmin / s_eff;
                    o_bits = f32_to_f16_bits(off_f);
                    o_eff = f16_bits_to_f32(o_bits);
                }

                int sum_q = 0;
                const float inv_s = 1.0f / s_eff;
                // Two 64-element (32-byte) sub-blocks per 128-element group.
                for (int sub = 0; sub < 2; ++sub) {
                    int8_t* dst32 = code_tile + (sub * 16 + rn) * 32;
                    const float* src64 = row + sub * 64;
                    for (int b = 0; b < 32; ++b) {
                        int q0 = static_cast<int>(std::lrintf(src64[2 * b] * inv_s + o_eff));
                        int q1 = static_cast<int>(std::lrintf(src64[2 * b + 1] * inv_s + o_eff));
                        q0 = std::max(-8, std::min(7, q0));
                        q1 = std::max(-8, std::min(7, q1));
                        sum_q += q0 + q1;
                        const uint8_t packed = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                        dst32[b] = static_cast<int8_t>(packed);
                    }
                }
                dst_scale[meta_base + rn] = s_bits;
                dst_offset[meta_base + rn] = o_bits;
                dst_wsum[meta_base + rn] = f32_to_f16_bits(static_cast<float>(sum_q));
            }
        }
    }
}

#ifdef PROTO_HAS_ASCEND

// ---------------------------------------------------------------------------
// DevMem
// ---------------------------------------------------------------------------

bool DevMem::alloc(size_t bytes) {
    free();
    if (bytes == 0) return true;
    void* p = nullptr;
    aclError e = aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS || !p) {
        LOG_ERROR("DevMem::alloc(" + std::to_string(bytes) + ") failed: " + std::to_string(e));
        return false;
    }
    ptr_ = p;
    bytes_ = bytes;
    return true;
}

bool DevMem::ensure(size_t bytes) {
    if (bytes <= bytes_ && (bytes == 0 || ptr_ != nullptr)) return true;
    return alloc(bytes);
}

void DevMem::free() {
    if (ptr_) {
        aclrtFree(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
    }
}

bool DevMem::copy_h2d(const void* src, size_t bytes) const {
    if (bytes == 0) return true;
    return aclrtMemcpy(ptr_, bytes_, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

bool DevMem::copy_d2h(void* dst, size_t bytes) const {
    if (bytes == 0) return true;
    return aclrtMemcpy(dst, bytes, ptr_, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

bool DevMem::copy_h2d_async(const void* src, size_t bytes, aclrtStream stream) const {
    if (bytes == 0) return true;
    return aclrtMemcpyAsync(ptr_, bytes_, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream) == ACL_SUCCESS;
}

bool DevMem::copy_d2h_async(void* dst, size_t bytes, aclrtStream stream) const {
    if (bytes == 0) return true;
    return aclrtMemcpyAsync(dst, bytes, ptr_, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream) == ACL_SUCCESS;
}

bool DevMem::copy_d2d_async(const void* src_dev, size_t bytes, aclrtStream stream) const {
    if (bytes == 0) return true;
    return aclrtMemcpyAsync(ptr_, bytes_, src_dev, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream) == ACL_SUCCESS;
}

bool DevMem::zero_async(aclrtStream stream) const {
    if (!ptr_ || bytes_ == 0) return true;
    return aclrtMemsetAsync(ptr_, bytes_, 0, bytes_, stream) == ACL_SUCCESS;
}

// ---------------------------------------------------------------------------
// Tensor Descriptor Helpers
// ---------------------------------------------------------------------------

AclTensorPtr make_nd(const std::vector<int64_t>& dims, aclDataType dtype, void* data) {
    std::vector<int64_t> strides(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    return AclTensorPtr(aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(),
                                        0, ACL_FORMAT_ND, dims.data(), dims.size(), data));
}

AclTensorPtr make_strided(const std::vector<int64_t>& dims,
                          const std::vector<int64_t>& strides,
                          const std::vector<int64_t>& storage_dims,
                          aclDataType dtype, void* data) {
    return AclTensorPtr(aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(),
                                        0, ACL_FORMAT_ND, storage_dims.data(),
                                        storage_dims.size(), data));
}

AclTensorPtr make_strided_offset(const std::vector<int64_t>& dims,
                                 const std::vector<int64_t>& strides,
                                 const std::vector<int64_t>& storage_dims,
                                 aclDataType dtype, void* data, int64_t offset) {
    return AclTensorPtr(aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), offset,
                                        ACL_FORMAT_ND, storage_dims.data(),
                                        storage_dims.size(), data));
}

NdView nd_dense(void* data, const std::vector<int64_t>& dims) {
    NdView v;
    v.data = data;
    v.dims = dims;
    v.strides.assign(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
        v.strides[static_cast<size_t>(i)] =
            v.strides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    v.storage_dims = dims;
    v.offset = 0;
    return v;
}

NdView nd_strided(void* data, const std::vector<int64_t>& dims,
                  const std::vector<int64_t>& strides,
                  const std::vector<int64_t>& storage_dims, int64_t offset) {
    NdView v;
    v.data = data;
    v.dims = dims;
    v.strides = strides;
    v.storage_dims = storage_dims;
    v.offset = offset;
    return v;
}

namespace {
AclTensorPtr make_view_tensor(const NdView& v, aclDataType dtype) {
    if (!v.data || v.dims.empty() || v.dims.size() != v.strides.size() ||
        v.storage_dims.empty())
        return AclTensorPtr();
    return AclTensorPtr(aclCreateTensor(
        v.dims.data(), v.dims.size(), dtype, v.strides.data(), v.offset, ACL_FORMAT_ND,
        v.storage_dims.data(), v.storage_dims.size(), v.data));
}
}  // namespace

namespace {
bool check_op(const char* name, aclnnStatus st);
}

bool op_muls_v(aclrtStream stream, DevWorkspace& ws, const NdView& a, float scalar,
               const NdView& out, aclDataType dtype) {
    auto tA = make_view_tensor(a, dtype);
    auto tY = make_view_tensor(out, dtype);
    aclScalar* sc = aclCreateScalar(&scalar, ACL_FLOAT);
    if (!tA || !tY || !sc) {
        if (sc) aclDestroyScalar(sc);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus st = aclnnMulsGetWorkspaceSize(tA.p, sc, tY.p, &wsz, &ex);
    aclDestroyScalar(sc);
    if (!check_op("MulsVGetWs", st)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("MulsV", aclnnMuls(wp, wsz, ex, stream));
}

bool op_mul_v(aclrtStream stream, DevWorkspace& ws, const NdView& a, const NdView& b,
              const NdView& out, aclDataType dtype) {
    auto tA = make_view_tensor(a, dtype);
    auto tB = make_view_tensor(b, dtype);
    auto tY = make_view_tensor(out, dtype);
    if (!tA || !tB || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("MulVGetWs", aclnnMulGetWorkspaceSize(tA.p, tB.p, tY.p, &wsz, &ex)))
        return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("MulV", aclnnMul(wp, wsz, ex, stream));
}

bool op_add_v(aclrtStream stream, DevWorkspace& ws, const NdView& a, const NdView& b,
              const NdView& out, aclDataType dtype, float alpha) {
    auto tA = make_view_tensor(a, dtype);
    auto tB = make_view_tensor(b, dtype);
    auto tY = make_view_tensor(out, dtype);
    aclScalar* sc = aclCreateScalar(&alpha, ACL_FLOAT);
    if (!tA || !tB || !tY || !sc) {
        if (sc) aclDestroyScalar(sc);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus rc = aclnnAddGetWorkspaceSize(tA.p, tB.p, sc, tY.p, &wsz, &ex);
    aclDestroyScalar(sc);
    if (!check_op("AddVGetWs", rc)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("AddV", aclnnAdd(wp, wsz, ex, stream));
}

bool op_cast_v(aclrtStream stream, DevWorkspace& ws, const NdView& src, aclDataType src_dtype,
               const NdView& dst, aclDataType dst_dtype) {
    auto tX = make_view_tensor(src, src_dtype);
    auto tY = make_view_tensor(dst, dst_dtype);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("CastVGetWs", aclnnCastGetWorkspaceSize(tX.p, dst_dtype, tY.p, &wsz, &ex)))
        return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("CastV", aclnnCast(wp, wsz, ex, stream));
}

bool op_sigmoid_v(aclrtStream stream, DevWorkspace& ws, const NdView& x, const NdView& out,
                  aclDataType dtype) {
    auto tX = make_view_tensor(x, dtype);
    auto tY = make_view_tensor(out, dtype);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("SigmoidVGetWs", aclnnSigmoidGetWorkspaceSize(tX.p, tY.p, &wsz, &ex)))
        return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("SigmoidV", aclnnSigmoid(wp, wsz, ex, stream));
}

bool op_silu_v(aclrtStream stream, DevWorkspace& ws, const NdView& x, const NdView& out,
               aclDataType dtype) {
    auto tX = make_view_tensor(x, dtype);
    auto tY = make_view_tensor(out, dtype);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("SiluVGetWs", aclnnSiluGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("SiluV", aclnnSilu(wp, wsz, ex, stream));
}

AclTensorPtr make_fp16_nz(int64_t K, int64_t N, void* data) {
    const int64_t dims[2] = {K, N};
    const int64_t strides[2] = {N, 1};
    const int64_t sdims[4] = {N / 16, K / 16, 16, 16};
    return AclTensorPtr(aclCreateTensor(dims, 2, ACL_FLOAT16, strides, 0,
                                        ACL_FORMAT_FRACTAL_NZ, sdims, 4, data));
}

AclTensorPtr make_int8_nz(int64_t N, int64_t K, void* data) {
    const int64_t dims[2] = {N, K};
    const int64_t strides[2] = {K, 1};
    const int64_t sdims[4] = {K / 32, N / 16, 16, 32};
    return AclTensorPtr(aclCreateTensor(dims, 2, ACL_INT8, strides, 0,
                                        ACL_FORMAT_FRACTAL_NZ, sdims, 4, data));
}

// ---------------------------------------------------------------------------
// CustomOps310 Dynamic Loader
// ---------------------------------------------------------------------------

CustomOps310& CustomOps310::instance() {
    static CustomOps310 inst;
    return inst;
}

CustomOps310::CustomOps310() {
    const char* w4_path = std::getenv("PROTO_W4A8_LIB");
    if (!w4_path || !*w4_path) {
        w4_path = "/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer/op_api/lib/libcust_opapi.so";
    }
    h_w4_ = dlopen(w4_path, RTLD_LAZY | RTLD_LOCAL);
    if (h_w4_) {
        w4_pack_ws = reinterpret_cast<FnPackGetWs>(dlsym(h_w4_, "aclnnQwenW4A8PackV310GetWorkspaceSize"));
        w4_pack_exec = reinterpret_cast<FnExec>(dlsym(h_w4_, "aclnnQwenW4A8PackV310"));
        w4_swiglu_pack_ws = reinterpret_cast<FnPackGetWs>(dlsym(h_w4_, "aclnnQwenW4A8SwigluPackV310GetWorkspaceSize"));
        w4_swiglu_pack_exec = reinterpret_cast<FnExec>(dlsym(h_w4_, "aclnnQwenW4A8SwigluPackV310"));
        w4_mm_ws = reinterpret_cast<FnInt4MMGetWs>(dlsym(h_w4_, "aclnnQwenW4A8Int4MatmulV310GetWorkspaceSize"));
        w4_mm_exec = reinterpret_cast<FnExec>(dlsym(h_w4_, "aclnnQwenW4A8Int4MatmulV310"));
        w4a8_ok_ = w4_pack_ws && w4_pack_exec && w4_swiglu_pack_ws &&
                   w4_swiglu_pack_exec && w4_mm_ws && w4_mm_exec;
    }

    const char* gdn_path = std::getenv("PROTO_GDN_LIB");
    if (!gdn_path || !*gdn_path) {
        gdn_path = "/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so";
    }
    h_gdn_ = dlopen(gdn_path, RTLD_LAZY | RTLD_LOCAL);
    if (h_gdn_) {
        conv1d_ws = reinterpret_cast<FnConvGetWs>(dlsym(h_gdn_, "aclnnCausalConv1dV310GetWorkspaceSize"));
        conv1d_exec = reinterpret_cast<FnExec>(dlsym(h_gdn_, "aclnnCausalConv1dV310"));
        gdn_ws = reinterpret_cast<FnGdnGetWs>(dlsym(h_gdn_, "aclnnRecurrentGatedDeltaRuleV310GetWorkspaceSize"));
        gdn_exec = reinterpret_cast<FnExec>(dlsym(h_gdn_, "aclnnRecurrentGatedDeltaRuleV310"));
        gdn_ok_ = conv1d_ws && conv1d_exec && gdn_ws && gdn_exec;
        gdn_wy_ws = reinterpret_cast<FnChunkWyGetWs>(dlsym(h_gdn_, "aclnnChunkGatedDeltaRuleComputeWyGetWorkspaceSize"));
        gdn_wy_exec = reinterpret_cast<FnExec>(dlsym(h_gdn_, "aclnnChunkGatedDeltaRuleComputeWy"));
        gdn_fwdh_ws = reinterpret_cast<FnChunkFwdHGetWs>(dlsym(h_gdn_, "aclnnChunkGatedDeltaRuleFwdHVllmGetWorkspaceSize"));
        gdn_fwdh_exec = reinterpret_cast<FnExec>(dlsym(h_gdn_, "aclnnChunkGatedDeltaRuleFwdHVllm"));
        gdn_fwdo_ws = reinterpret_cast<FnChunkFwdOGetWs>(dlsym(h_gdn_, "aclnnChunkFwdOVllmGetWorkspaceSize"));
        gdn_fwdo_exec = reinterpret_cast<FnExec>(dlsym(h_gdn_, "aclnnChunkFwdOVllm"));
        gdn_wy_ok_ = gdn_wy_ws && gdn_wy_exec && gdn_fwdh_ws && gdn_fwdh_exec &&
                     gdn_fwdo_ws && gdn_fwdo_exec;
    }

    LOG_INFO(std::string("custom310 ops: w4a8=") + (w4a8_ok_ ? "ready" : "unavailable") +
             " gdn_v310=" + (gdn_ok_ ? "ready" : "unavailable") +
             " gdn_wy=" + (gdn_wy_ok_ ? "ready" : "unavailable"));
}

// ---------------------------------------------------------------------------
// Core Async Stream Ops
// ---------------------------------------------------------------------------

namespace {

bool check_op(const char* name, aclnnStatus st) {
    if (st == 0) return true;
    LOG_ERROR(std::string("ascend_ops: ") + name + " failed with status " + std::to_string(st));
    return false;
}

}  // namespace

bool op_matmul_fp16_nz(aclrtStream stream, DevWorkspace& ws,
                       void* x_fp16, void* w_nz_kn, void* out_fp16,
                       int64_t M, int64_t K, int64_t N) {
#ifdef PROTO_HAS_CANN93
    auto tA = make_nd({M, K}, ACL_FLOAT16, x_fp16);
    auto tB = make_fp16_nz(K, N, w_nz_kn);
    auto tC = make_nd({M, N}, ACL_FLOAT16, out_fp16);
    if (!tA || !tB || !tC) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("MatmulWeightNzGetWs",
                  aclnnMatmulWeightNzGetWorkspaceSize(tA.p, tB.p, tC.p, 0, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("MatmulWeightNz", aclnnMatmulWeightNz(wp, wsz, ex, stream));
#else
    (void)stream; (void)ws; (void)x_fp16; (void)w_nz_kn; (void)out_fp16; (void)M; (void)K; (void)N;
    return false;
#endif
}

bool op_matmul_fp16_nd(aclrtStream stream, DevWorkspace& ws,
                       void* x_fp16, void* w_nd_kn, void* out_fp16,
                       int64_t M, int64_t K, int64_t N) {
    auto tA = make_nd({M, K}, ACL_FLOAT16, x_fp16);
    auto tB = make_nd({K, N}, ACL_FLOAT16, w_nd_kn);
    auto tC = make_nd({M, N}, ACL_FLOAT16, out_fp16);
    if (!tA || !tB || !tC) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("MatmulGetWs",
                  aclnnMatmulGetWorkspaceSize(tA.p, tB.p, tC.p, 0, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Matmul", aclnnMatmul(wp, wsz, ex, stream));
}

bool op_dynamic_quant(aclrtStream stream, DevWorkspace& ws,
                      void* x_fp16, void* y_i8, void* scale_f32,
                      int64_t rows, int64_t dim) {
#ifdef PROTO_HAS_CANN93
    auto tX = make_nd({rows, dim}, ACL_FLOAT16, x_fp16);
    auto tY = make_nd({rows, dim}, ACL_INT8, y_i8);
    auto tS = make_nd({rows}, ACL_FLOAT, scale_f32);
    if (!tX || !tY || !tS) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("DynamicQuantGetWs",
                  aclnnDynamicQuantGetWorkspaceSize(tX.p, nullptr, tY.p, tS.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("DynamicQuant", aclnnDynamicQuant(wp, wsz, ex, stream));
#else
    (void)stream; (void)ws; (void)x_fp16; (void)y_i8; (void)scale_f32; (void)rows; (void)dim;
    LOG_ERROR("ascend_ops: op_dynamic_quant requires CANN 9.3");
    return false;
#endif
}

bool op_matmul_w8a8_nz(aclrtStream stream, DevWorkspace& ws,
                       void* x_fp16, void* w_int8_nz_nk, void* w_scale_f32_n,
                       void* qx_int8_mk, void* xs_f32_m, void* out_fp16_mn,
                       int64_t M, int64_t K, int64_t N) {
#ifdef PROTO_HAS_CANN93
    auto tX = make_nd({M, K}, ACL_FLOAT16, x_fp16);
    auto tQX = make_nd({M, K}, ACL_INT8, qx_int8_mk);
    auto tXS = make_nd({M}, ACL_FLOAT, xs_f32_m);
    if (!tX || !tQX || !tXS) return false;

    uint64_t wsz1 = 0;
    aclOpExecutor* ex1 = nullptr;
    if (!check_op("DynamicQuantGetWs",
                  aclnnDynamicQuantGetWorkspaceSize(tX.p, nullptr, tQX.p, tXS.p, &wsz1, &ex1))) {
        return false;
    }
    void* wp1 = ws.ensure(wsz1);
    if (wsz1 > 0 && !wp1) return false;
    if (!check_op("DynamicQuant", aclnnDynamicQuant(wp1, wsz1, ex1, stream))) return false;

    auto tW = make_int8_nz(N, K, w_int8_nz_nk);
    auto tWS = make_nd({N}, ACL_FLOAT, w_scale_f32_n);
    auto tOut = make_nd({M, N}, ACL_FLOAT16, out_fp16_mn);
    if (!tW || !tWS || !tOut) return false;

    uint64_t wsz2 = 0;
    aclOpExecutor* ex2 = nullptr;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    if (!check_op("QuantMatmulV4GetWs",
                  aclnnQuantMatmulV4GetWorkspaceSize(tQX.p, tW.p, tWS.p, nullptr, tXS.p, nullptr,
                                                     /*transposeX1=*/false, /*transposeX2=*/true,
                                                     tOut.p, &wsz2, &ex2))) {
        return false;
    }
    void* wp2 = ws.ensure(wsz2);
    if (wsz2 > 0 && !wp2) return false;
    const aclnnStatus st2 = aclnnQuantMatmulV4(wp2, wsz2, ex2, stream);
#pragma GCC diagnostic pop
    return check_op("QuantMatmulV4", st2);
#else
    (void)stream; (void)ws; (void)x_fp16; (void)w_int8_nz_nk; (void)w_scale_f32_n;
    (void)qx_int8_mk; (void)xs_f32_m; (void)out_fp16_mn; (void)M; (void)K; (void)N;
    return false;
#endif
}

bool op_rmsnorm(aclrtStream stream, DevWorkspace& ws,
                void* x, void* gamma, void* out, void* rstd_scratch,
                int64_t rows, int64_t dim, double eps, aclDataType dtype) {
    auto tX = make_nd({rows, dim}, dtype, x);
    auto tG = make_nd({dim}, dtype, gamma);
    auto tY = make_nd({rows, dim}, dtype, out);
    auto tR = make_nd({rows, 1}, ACL_FLOAT, rstd_scratch);
    if (!tX || !tG || !tY || !tR) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("RmsNormGetWs",
                  aclnnRmsNormGetWorkspaceSize(tX.p, tG.p, eps, tY.p, tR.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("RmsNorm", aclnnRmsNorm(wp, wsz, ex, stream));
}

bool op_bmm(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out,
            int64_t batch, int64_t M, int64_t K, int64_t N,
            bool trans_b, aclDataType dtype) {
    auto tA = make_nd({batch, M, K}, dtype, a);
    AclTensorPtr tB;
    if (!trans_b) {
        tB = make_nd({batch, K, N}, dtype, b);
    } else {
        // Logical [batch, K, N] view over contiguous [batch, N, K] storage.
        tB = make_strided({batch, K, N}, {N * K, 1, K}, {batch, N, K}, dtype, b);
    }
    auto tC = make_nd({batch, M, N}, dtype, out);
    if (!tA || !tB || !tC) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("BatchMatMulGetWs",
                  aclnnBatchMatMulGetWorkspaceSize(tA.p, tB.p, tC.p, 0, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("BatchMatMul", aclnnBatchMatMul(wp, wsz, ex, stream));
}

bool op_softmax_last(aclrtStream stream, DevWorkspace& ws,
                     void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    const int64_t dim = static_cast<int64_t>(dims.size()) - 1;
    if (!check_op("SoftmaxGetWs", aclnnSoftmaxGetWorkspaceSize(tX.p, dim, tY.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Softmax", aclnnSoftmax(wp, wsz, ex, stream));
}

bool op_silu(aclrtStream stream, DevWorkspace& ws,
             void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("SiluGetWs", aclnnSiluGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Silu", aclnnSilu(wp, wsz, ex, stream));
}

bool op_sigmoid(aclrtStream stream, DevWorkspace& ws,
                void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("SigmoidGetWs", aclnnSigmoidGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Sigmoid", aclnnSigmoid(wp, wsz, ex, stream));
}

bool op_add(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out, const std::vector<int64_t>& dims,
            aclDataType dtype, float alpha) {
    auto tA = make_nd(dims, dtype, a);
    auto tB = make_nd(dims, dtype, b);
    auto tY = make_nd(dims, dtype, out);
    aclScalar* sc = aclCreateScalar(&alpha, ACL_FLOAT);
    if (!tA || !tB || !tY || !sc) {
        if (sc) aclDestroyScalar(sc);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus st = aclnnAddGetWorkspaceSize(tA.p, tB.p, sc, tY.p, &wsz, &ex);
    aclDestroyScalar(sc);
    if (!check_op("AddGetWs", st)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Add", aclnnAdd(wp, wsz, ex, stream));
}

bool op_mul(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out,
            const std::vector<int64_t>& dims_a,
            const std::vector<int64_t>& dims_b,
            const std::vector<int64_t>& dims_out,
            aclDataType dtype) {
    auto tA = make_nd(dims_a, dtype, a);
    auto tB = make_nd(dims_b, dtype, b);
    auto tY = make_nd(dims_out, dtype, out);
    if (!tA || !tB || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("MulGetWs", aclnnMulGetWorkspaceSize(tA.p, tB.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Mul", aclnnMul(wp, wsz, ex, stream));
}

bool op_muls(aclrtStream stream, DevWorkspace& ws,
             void* a, float scalar, void* out,
             const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tA = make_nd(dims, dtype, a);
    auto tY = make_nd(dims, dtype, out);
    aclScalar* sc = aclCreateScalar(&scalar, ACL_FLOAT);
    if (!tA || !tY || !sc) {
        if (sc) aclDestroyScalar(sc);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus st = aclnnMulsGetWorkspaceSize(tA.p, sc, tY.p, &wsz, &ex);
    aclDestroyScalar(sc);
    if (!check_op("MulsGetWs", st)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Muls", aclnnMuls(wp, wsz, ex, stream));
}

bool op_div(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out,
            const std::vector<int64_t>& dims_a,
            const std::vector<int64_t>& dims_b,
            const std::vector<int64_t>& dims_out,
            aclDataType dtype) {
    auto tA = make_nd(dims_a, dtype, a);
    auto tB = make_nd(dims_b, dtype, b);
    auto tY = make_nd(dims_out, dtype, out);
    if (!tA || !tB || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("DivGetWs", aclnnDivGetWorkspaceSize(tA.p, tB.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Div", aclnnDiv(wp, wsz, ex, stream));
}

bool op_exp(aclrtStream stream, DevWorkspace& ws,
            void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ExpGetWs", aclnnExpGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Exp", aclnnExp(wp, wsz, ex, stream));
}

bool op_sqrt(aclrtStream stream, DevWorkspace& ws,
             void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("SqrtGetWs", aclnnSqrtGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Sqrt", aclnnSqrt(wp, wsz, ex, stream));
}

bool op_abs(aclrtStream stream, DevWorkspace& ws,
            void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("AbsGetWs", aclnnAbsGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Abs", aclnnAbs(wp, wsz, ex, stream));
}

bool op_sign(aclrtStream stream, DevWorkspace& ws,
             void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("SignGetWs", aclnnSignGetWorkspaceSize(tX.p, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Sign", aclnnSign(wp, wsz, ex, stream));
}

bool op_clamp_min(aclrtStream stream, DevWorkspace& ws,
                  void* x, float min_val, void* out,
                  const std::vector<int64_t>& dims, aclDataType dtype) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    aclScalar* sc = aclCreateScalar(&min_val, ACL_FLOAT);
    if (!tX || !tY || !sc) {
        if (sc) aclDestroyScalar(sc);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus st = aclnnClampMinGetWorkspaceSize(tX.p, sc, tY.p, &wsz, &ex);
    aclDestroyScalar(sc);
    if (!check_op("ClampMinGetWs", st)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ClampMin", aclnnClampMin(wp, wsz, ex, stream));
}

bool op_softplus(aclrtStream stream, DevWorkspace& ws,
                 void* x, void* out, const std::vector<int64_t>& dims,
                 aclDataType dtype, float beta, float threshold) {
    auto tX = make_nd(dims, dtype, x);
    auto tY = make_nd(dims, dtype, out);
    aclScalar* sb = aclCreateScalar(&beta, ACL_FLOAT);
    aclScalar* st = aclCreateScalar(&threshold, ACL_FLOAT);
    if (!tX || !tY || !sb || !st) {
        if (sb) aclDestroyScalar(sb);
        if (st) aclDestroyScalar(st);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus rc = aclnnSoftplusGetWorkspaceSize(tX.p, sb, st, tY.p, &wsz, &ex);
    aclDestroyScalar(sb);
    aclDestroyScalar(st);
    if (!check_op("SoftplusGetWs", rc)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Softplus", aclnnSoftplus(wp, wsz, ex, stream));
}

bool op_cast(aclrtStream stream, DevWorkspace& ws,
             void* src, aclDataType src_dtype,
             void* dst, aclDataType dst_dtype,
             const std::vector<int64_t>& dims) {
    auto tX = make_nd(dims, src_dtype, src);
    auto tY = make_nd(dims, dst_dtype, dst);
    if (!tX || !tY) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("CastGetWs", aclnnCastGetWorkspaceSize(tX.p, dst_dtype, tY.p, &wsz, &ex))) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Cast", aclnnCast(wp, wsz, ex, stream));
}

bool op_reduce_sum(aclrtStream stream, DevWorkspace& ws,
                   void* x, void* out,
                   const std::vector<int64_t>& in_dims,
                   const std::vector<int64_t>& out_dims,
                   int64_t dim, bool keep_dim, aclDataType dtype) {
    auto tX = make_nd(in_dims, dtype, x);
    auto tY = make_nd(out_dims, dtype, out);
    aclIntArray* dims_arr = aclCreateIntArray(&dim, 1);
    if (!tX || !tY || !dims_arr) {
        if (dims_arr) aclDestroyIntArray(dims_arr);
        return false;
    }
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    aclnnStatus rc = aclnnReduceSumGetWorkspaceSize(tX.p, dims_arr, keep_dim, dtype, tY.p, &wsz, &ex);
    aclDestroyIntArray(dims_arr);
    if (!check_op("ReduceSumGetWs", rc)) return false;
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ReduceSum", aclnnReduceSum(wp, wsz, ex, stream));
}

bool op_topk_last(aclrtStream stream, DevWorkspace& ws,
                  void* x, void* values_out, void* indices_i64_out,
                  int64_t rows, int64_t cols, int64_t k, aclDataType dtype) {
    auto tX = make_nd({rows, cols}, dtype, x);
    auto tV = make_nd({rows, k}, dtype, values_out);
    auto tI = make_nd({rows, k}, ACL_INT64, indices_i64_out);
    if (!tX || !tV || !tI) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("TopkGetWs", aclnnTopkGetWorkspaceSize(tX.p, k, 1, true, true, tV.p, tI.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("Topk", aclnnTopk(wp, wsz, ex, stream));
}

bool op_argmax_last(aclrtStream stream, DevWorkspace& ws,
                    void* x, void* indices_i64_out,
                    int64_t rows, int64_t cols, aclDataType dtype) {
    auto tX = make_nd({rows, cols}, dtype, x);
    auto tI = make_nd({rows}, ACL_INT64, indices_i64_out);
    if (!tX || !tI) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ArgMaxGetWs", aclnnArgMaxGetWorkspaceSize(tX.p, 1, false, tI.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ArgMax", aclnnArgMax(wp, wsz, ex, stream));
}

bool op_scatter_nd_update_fp16(aclrtStream stream, DevWorkspace& ws,
                               void* var_ref_fp16, const std::vector<int64_t>& var_dims,
                               void* indices_i32, const std::vector<int64_t>& indices_dims,
                               void* updates_fp16, const std::vector<int64_t>& updates_dims) {
    if (!var_ref_fp16 || !indices_i32 || !updates_fp16) {
        LOG_ERROR("ascend_ops: ScatterNdUpdate invalid null tensor pointer");
        return false;
    }
    if (var_dims.empty() || indices_dims.empty()) {
        LOG_ERROR("ascend_ops: ScatterNdUpdate empty dims (var_rank=" +
                  std::to_string(var_dims.size()) + " indices_rank=" +
                  std::to_string(indices_dims.size()) + ")");
        return false;
    }
    const size_t var_rank = var_dims.size();
    const size_t idx_rank = indices_dims.size();
    if (indices_dims.back() < 0 || static_cast<size_t>(indices_dims.back()) > var_rank) {
        LOG_ERROR("ascend_ops: ScatterNdUpdate bad indices last dim " +
                  std::to_string(indices_dims.back()) + " for var rank " +
                  std::to_string(var_rank));
        return false;
    }
    const size_t coord_rank = static_cast<size_t>(indices_dims.back());
    const size_t expect_upd_rank = idx_rank - 1 + (var_rank - coord_rank);
    bool dims_ok = updates_dims.size() == expect_upd_rank;
    for (size_t i = 0; dims_ok && i + 1 < idx_rank; ++i) {
        dims_ok = updates_dims[i] == indices_dims[i];
    }
    for (size_t i = 0; dims_ok && i + coord_rank < var_rank; ++i) {
        dims_ok = updates_dims[idx_rank - 1 + i] == var_dims[i + coord_rank];
    }
    for (size_t i = 0; dims_ok && i < var_dims.size(); ++i) dims_ok = var_dims[i] > 0;
    for (size_t i = 0; dims_ok && i < updates_dims.size(); ++i) dims_ok = updates_dims[i] >= 0;
    if (!dims_ok) {
        LOG_ERROR("ascend_ops: ScatterNdUpdate updates_dims inconsistent with indices/var");
        return false;
    }
    auto tVar = make_nd(var_dims, ACL_FLOAT16, var_ref_fp16);
    auto tIdx = make_nd(indices_dims, ACL_INT32, indices_i32);
    auto tUpd = make_nd(updates_dims, ACL_FLOAT16, updates_fp16);
    if (!tVar || !tIdx || !tUpd) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ScatterNdUpdateGetWs",
                  aclnnScatterNdUpdateGetWorkspaceSize(tVar.p, tIdx.p, tUpd.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ScatterNdUpdate", aclnnScatterNdUpdate(wp, wsz, ex, stream));
}

bool op_scatter_nd_update_i8(aclrtStream stream, DevWorkspace& ws,
                             void* var_ref_i8, const std::vector<int64_t>& var_dims,
                             void* indices_i32, const std::vector<int64_t>& indices_dims,
                             void* updates_i8, const std::vector<int64_t>& updates_dims) {
    if (!var_ref_i8 || !indices_i32 || !updates_i8) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateI8 invalid null tensor pointer");
        return false;
    }
    if (var_dims.empty() || indices_dims.empty()) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateI8 empty dims");
        return false;
    }
    const size_t var_rank = var_dims.size();
    const size_t idx_rank = indices_dims.size();
    if (indices_dims.back() < 0 || static_cast<size_t>(indices_dims.back()) > var_rank) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateI8 bad indices last dim");
        return false;
    }
    const size_t coord_rank = static_cast<size_t>(indices_dims.back());
    const size_t expect_upd_rank = idx_rank - 1 + (var_rank - coord_rank);
    bool dims_ok = updates_dims.size() == expect_upd_rank;
    for (size_t i = 0; dims_ok && i + 1 < idx_rank; ++i) {
        dims_ok = updates_dims[i] == indices_dims[i];
    }
    for (size_t i = 0; dims_ok && i + coord_rank < var_rank; ++i) {
        dims_ok = updates_dims[idx_rank - 1 + i] == var_dims[i + coord_rank];
    }
    for (size_t i = 0; dims_ok && i < var_dims.size(); ++i) dims_ok = var_dims[i] > 0;
    for (size_t i = 0; dims_ok && i < updates_dims.size(); ++i) dims_ok = updates_dims[i] >= 0;
    if (!dims_ok) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateI8 updates_dims inconsistent with indices/var");
        return false;
    }
    if (var_dims.back() % 2 != 0 || updates_dims.back() % 2 != 0) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateI8 requires even trailing dim for FP16 byte-view");
        return false;
    }
    // Ascend 310P CANN 9.3 aclnnScatterNdUpdate supports [DT_FLOAT, DT_FLOAT16, DT_BOOL].
    // Pack pairs of INT8 bytes as ACL_FLOAT16 (pure scatter copy; avoid ACL_BOOL nonzero clamping).
    std::vector<int64_t> v16 = var_dims;
    std::vector<int64_t> u16 = updates_dims;
    v16.back() /= 2;
    u16.back() /= 2;
    auto tVar = make_nd(v16, ACL_FLOAT16, var_ref_i8);
    auto tIdx = make_nd(indices_dims, ACL_INT32, indices_i32);
    auto tUpd = make_nd(u16, ACL_FLOAT16, updates_i8);
    if (!tVar || !tIdx || !tUpd) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ScatterNdUpdateI8GetWs",
                  aclnnScatterNdUpdateGetWorkspaceSize(tVar.p, tIdx.p, tUpd.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ScatterNdUpdateI8", aclnnScatterNdUpdate(wp, wsz, ex, stream));
}

bool op_scatter_nd_update_fp32(aclrtStream stream, DevWorkspace& ws,
                               void* var_ref_fp32, const std::vector<int64_t>& var_dims,
                               void* indices_i32, const std::vector<int64_t>& indices_dims,
                               void* updates_fp32, const std::vector<int64_t>& updates_dims) {
    if (!var_ref_fp32 || !indices_i32 || !updates_fp32) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateFp32 invalid null tensor pointer");
        return false;
    }
    if (var_dims.empty() || indices_dims.empty()) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateFp32 empty dims (var_rank=" +
                  std::to_string(var_dims.size()) + " indices_rank=" +
                  std::to_string(indices_dims.size()) + ")");
        return false;
    }
    const size_t var_rank = var_dims.size();
    const size_t idx_rank = indices_dims.size();
    if (indices_dims.back() < 0 || static_cast<size_t>(indices_dims.back()) > var_rank) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateFp32 bad indices last dim " +
                  std::to_string(indices_dims.back()) + " for var rank " +
                  std::to_string(var_rank));
        return false;
    }
    const size_t coord_rank = static_cast<size_t>(indices_dims.back());
    const size_t expect_upd_rank = idx_rank - 1 + (var_rank - coord_rank);
    bool dims_ok = updates_dims.size() == expect_upd_rank;
    for (size_t i = 0; dims_ok && i + 1 < idx_rank; ++i) {
        dims_ok = updates_dims[i] == indices_dims[i];
    }
    for (size_t i = 0; dims_ok && i + coord_rank < var_rank; ++i) {
        dims_ok = updates_dims[idx_rank - 1 + i] == var_dims[i + coord_rank];
    }
    for (size_t i = 0; dims_ok && i < var_dims.size(); ++i) dims_ok = var_dims[i] > 0;
    for (size_t i = 0; dims_ok && i < updates_dims.size(); ++i) dims_ok = updates_dims[i] >= 0;
    if (!dims_ok) {
        LOG_ERROR("ascend_ops: ScatterNdUpdateFp32 updates_dims inconsistent with indices/var");
        return false;
    }
    auto tVar = make_nd(var_dims, ACL_FLOAT, var_ref_fp32);
    auto tIdx = make_nd(indices_dims, ACL_INT32, indices_i32);
    auto tUpd = make_nd(updates_dims, ACL_FLOAT, updates_fp32);
    if (!tVar || !tIdx || !tUpd) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ScatterNdUpdateFp32GetWs",
                  aclnnScatterNdUpdateGetWorkspaceSize(tVar.p, tIdx.p, tUpd.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ScatterNdUpdateFp32", aclnnScatterNdUpdate(wp, wsz, ex, stream));
}

bool op_index_select_rows(aclrtStream stream, DevWorkspace& ws,
                          void* x, int64_t rows, int64_t cols, aclDataType dtype,
                          void* idx_i32, int64_t n, void* out) {
    if (!x || !idx_i32 || !out) {
        LOG_ERROR("ascend_ops: IndexSelectRows invalid null tensor pointer");
        return false;
    }
    if (dtype != ACL_FLOAT && dtype != ACL_FLOAT16 && dtype != ACL_INT32 && dtype != ACL_INT8) {
        LOG_ERROR("ascend_ops: IndexSelectRows unsupported dtype " +
                  std::to_string(static_cast<int>(dtype)));
        return false;
    }
    if (rows <= 0 || cols <= 0 || n < 0) {
        LOG_ERROR("ascend_ops: IndexSelectRows bad shapes rows=" + std::to_string(rows) +
                  " cols=" + std::to_string(cols) + " n=" + std::to_string(n));
        return false;
    }
    if (n == 0) return true;
    auto tX = make_nd({rows, cols}, dtype, x);
    // 1D index tensor: make_nd emits stride {1} (stride {n} is rejected with 561103).
    auto tIdx = make_nd({n}, ACL_INT32, idx_i32);
    auto tOut = make_nd({n, cols}, dtype, out);
    if (!tX || !tIdx || !tOut) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("IndexSelectGetWs",
                  aclnnIndexSelectGetWorkspaceSize(tX.p, /*dim=*/0, tIdx.p, tOut.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("IndexSelect", aclnnIndexSelect(wp, wsz, ex, stream));
}

// ---------------------------------------------------------------------------
// Custom 310P W4A8 MoE Ops
// ---------------------------------------------------------------------------

bool op_w4a8_pack(aclrtStream stream, DevWorkspace& ws,
                  void* x_fp16, void* low_i8, void* high_i8,
                  void* act_scale_f32, void* act_sum_f32,
                  int64_t rows, int64_t K) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_w4a8()) return false;
    auto tX = make_nd({rows, K}, ACL_FLOAT16, x_fp16);
    auto tLo = make_nd({rows, K / 2}, ACL_INT8, low_i8);
    auto tHi = make_nd({rows, K / 2}, ACL_INT8, high_i8);
    auto tSc = make_nd({rows, K / 128, 8}, ACL_FLOAT, act_scale_f32);
    auto tSm = make_nd({rows, K / 128, 8}, ACL_FLOAT, act_sum_f32);
    if (!tX || !tLo || !tHi || !tSc || !tSm) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("W4A8PackGetWs", ops.w4_pack_ws(tX.p, tLo.p, tHi.p, tSc.p, tSm.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("W4A8Pack", ops.w4_pack_exec(wp, wsz, ex, stream));
}

bool op_w4a8_swiglu_pack(aclrtStream stream, DevWorkspace& ws,
                         void* gate_up_fp16, void* low_i8, void* high_i8,
                         void* act_scale_f32, void* act_sum_f32,
                         int64_t rows, int64_t half_width) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_w4a8()) return false;
    auto tGU = make_nd({rows, 2 * half_width}, ACL_FLOAT16, gate_up_fp16);
    auto tLo = make_nd({rows, half_width / 2}, ACL_INT8, low_i8);
    auto tHi = make_nd({rows, half_width / 2}, ACL_INT8, high_i8);
    auto tSc = make_nd({rows, half_width / 128, 8}, ACL_FLOAT, act_scale_f32);
    auto tSm = make_nd({rows, half_width / 128, 8}, ACL_FLOAT, act_sum_f32);
    if (!tGU || !tLo || !tHi || !tSc || !tSm) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("W4A8SwigluPackGetWs",
                  ops.w4_swiglu_pack_ws(tGU.p, tLo.p, tHi.p, tSc.p, tSm.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("W4A8SwigluPack", ops.w4_swiglu_pack_exec(wp, wsz, ex, stream));
}

bool op_w4a8_int4_matmul_routed(aclrtStream stream, DevWorkspace& ws,
                                void* low_i8, void* high_i8,
                                void* act_scale_f32, void* act_sum_f32,
                                void* codes_i8, void* scale_fp16,
                                void* offset_fp16, void* wsum_fp16,
                                void* expert_ids_i32, void* out_fp16,
                                int64_t in_rows, int64_t out_rows,
                                int64_t num_experts, int64_t N, int64_t K) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_w4a8()) return false;
    const int64_t G = K / 128;
    auto tLo = make_nd({in_rows, K / 2}, ACL_INT8, low_i8);
    auto tHi = make_nd({in_rows, K / 2}, ACL_INT8, high_i8);
    auto tAS = make_nd({in_rows, G, 8}, ACL_FLOAT, act_scale_f32);
    auto tAM = make_nd({in_rows, G, 8}, ACL_FLOAT, act_sum_f32);
    auto tCo = make_nd({num_experts, N, K / 2}, ACL_INT8, codes_i8);
    auto tSc = make_nd({num_experts, N, G}, ACL_FLOAT16, scale_fp16);
    auto tOf = make_nd({num_experts, N, G}, ACL_FLOAT16, offset_fp16);
    auto tWS = make_nd({num_experts, N, G}, ACL_FLOAT16, wsum_fp16);
    auto tGE = make_nd({out_rows}, ACL_INT32, expert_ids_i32);
    auto tOu = make_nd({out_rows, N}, ACL_FLOAT16, out_fp16);
    if (!tLo || !tHi || !tAS || !tAM || !tCo || !tSc || !tOf || !tWS || !tGE || !tOu) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("W4A8Int4MMGetWs(routed)",
                  ops.w4_mm_ws(tLo.p, tHi.p, tAS.p, tAM.p, tCo.p, tSc.p, tOf.p, tWS.p,
                               tGE.p, tOu.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("W4A8Int4MM(routed)", ops.w4_mm_exec(wp, wsz, ex, stream));
}

bool op_w4a8_int4_matmul_grouped(aclrtStream stream, DevWorkspace& ws,
                                 void* low_i8, void* high_i8,
                                 void* act_scale_f32, void* act_sum_f32,
                                 void* codes_i8, void* scale_fp16,
                                 void* offset_fp16, void* wsum_fp16,
                                 void* group_ends_i64, void* out_fp16,
                                 int64_t rows, int64_t num_experts,
                                 int64_t N, int64_t K) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_w4a8()) return false;
    const int64_t G = K / 128;
    auto tLo = make_nd({rows, K / 2}, ACL_INT8, low_i8);
    auto tHi = make_nd({rows, K / 2}, ACL_INT8, high_i8);
    auto tAS = make_nd({rows, G, 8}, ACL_FLOAT, act_scale_f32);
    auto tAM = make_nd({rows, G, 8}, ACL_FLOAT, act_sum_f32);
    auto tCo = make_nd({num_experts, N, K / 2}, ACL_INT8, codes_i8);
    auto tSc = make_nd({num_experts, N, G}, ACL_FLOAT16, scale_fp16);
    auto tOf = make_nd({num_experts, N, G}, ACL_FLOAT16, offset_fp16);
    auto tWS = make_nd({num_experts, N, G}, ACL_FLOAT16, wsum_fp16);
    auto tGE = make_nd({num_experts}, ACL_INT64, group_ends_i64);
    auto tOu = make_nd({rows, N}, ACL_FLOAT16, out_fp16);
    if (!tLo || !tHi || !tAS || !tAM || !tCo || !tSc || !tOf || !tWS || !tGE || !tOu) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("W4A8Int4MMGetWs(grouped)",
                  ops.w4_mm_ws(tLo.p, tHi.p, tAS.p, tAM.p, tCo.p, tSc.p, tOf.p, tWS.p,
                               tGE.p, tOu.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("W4A8Int4MM(grouped)", ops.w4_mm_exec(wp, wsz, ex, stream));
}

// ---------------------------------------------------------------------------
// Custom 310P GDN / CausalConv1D Ops
// ---------------------------------------------------------------------------

bool op_causal_conv1d_v310(aclrtStream stream, DevWorkspace& ws,
                           void* x_fp16, void* weight_cw_fp16, void* bias_opt_fp16,
                           void* conv_states_fp16, void* cache_indices_i32,
                           void* out_fp16,
                           int64_t B, int64_t seq_len, int64_t C, int64_t W,
                           int64_t num_slots, int64_t state_len,
                           int64_t activation_mode, int64_t pad_slot_id) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_gdn_v310()) return false;
    // Verified convention (Phase 0/1 + kernel audit): x [B, seq_len, C] (3D ->
    // inputMode=1), weight logical [W, C] with strides [1, W] over physical
    // [C, W] contiguous, convStates [slots, state_len, C] with state_len>=W-1.
    // The kernel only reads/writes state rows 0..W-2 (InitRing/WriteBackState),
    // holding the last W-1 inputs oldest..newest. Extra rows are untouched.
    if (state_len < W - 1) {
        LOG_ERROR("op_causal_conv1d_v310: state_len(" + std::to_string(state_len) +
                  ") must be >= W-1(" + std::to_string(W - 1) + ")");
        return false;
    }
    auto tX = make_nd({B, seq_len, C}, ACL_FLOAT16, x_fp16);
    auto tW = make_strided({W, C}, {1, W}, {W, C}, ACL_FLOAT16, weight_cw_fp16);
    AclTensorPtr tBias;
    if (bias_opt_fp16) tBias = make_nd({C}, ACL_FLOAT16, bias_opt_fp16);
    auto tSt = make_nd({num_slots, state_len, C}, ACL_FLOAT16, conv_states_fp16);
    auto tCI = make_nd({B}, ACL_INT32, cache_indices_i32);
    auto tOu = make_nd({B, seq_len, C}, ACL_FLOAT16, out_fp16);
    if (!tX || !tW || !tSt || !tCI || !tOu) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("CausalConv1dV310GetWs",
                  ops.conv1d_ws(tX.p, tW.p, tBias.p, tSt.p, nullptr, tCI.p, nullptr, nullptr,
                                activation_mode, pad_slot_id, /*runMode=*/1, tOu.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("CausalConv1dV310", ops.conv1d_exec(wp, wsz, ex, stream));
}

bool op_causal_conv1d_v310_decode(aclrtStream stream, DevWorkspace& ws,
                                  void* x_fp16, void* weight_cw_fp16, void* bias_opt_fp16,
                                  void* conv_states_fp16, void* cache_indices_i32,
                                  void* out_fp16,
                                  int64_t B, int64_t C, int64_t W, int64_t num_slots,
                                  int64_t activation_mode, int64_t pad_slot_id) {
    return op_causal_conv1d_v310(stream, ws, x_fp16, weight_cw_fp16, bias_opt_fp16,
                                 conv_states_fp16, cache_indices_i32, out_fp16,
                                 B, /*seq_len=*/1, C, W, num_slots, /*state_len=*/W,
                                 activation_mode, pad_slot_id);
}

bool op_recurrent_gdn_v310(aclrtStream stream, DevWorkspace& ws,
                           void* q_fp16, void* k_fp16, void* v_fp16,
                           void* beta_fp16, void* state_fp16,
                           void* actual_seq_lens_i32, void* ssm_state_indices_i32,
                           void* g_f32, void* num_accepted_i32_opt,
                           void* out_fp16,
                           int64_t T, int64_t nk, int64_t nv, int64_t dh,
                           int64_t num_slots, int64_t num_seqs, float scale) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_gdn_v310()) return false;
    auto tQ = make_nd({T, nk, dh}, ACL_FLOAT16, q_fp16);
    auto tK = make_nd({T, nk, dh}, ACL_FLOAT16, k_fp16);
    auto tV = make_nd({T, nv, dh}, ACL_FLOAT16, v_fp16);
    auto tB = make_nd({T, nv}, ACL_FLOAT16, beta_fp16);
    auto tS = make_nd({num_slots, nv, dh, dh}, ACL_FLOAT16, state_fp16);
    auto tSL = make_nd({num_seqs}, ACL_INT32, actual_seq_lens_i32);
    auto tSI = make_nd({T}, ACL_INT32, ssm_state_indices_i32);
    auto tG = make_nd({T, nv}, ACL_FLOAT, g_f32);
    AclTensorPtr tAcc;
    if (num_accepted_i32_opt) tAcc = make_nd({num_seqs}, ACL_INT32, num_accepted_i32_opt);
    auto tOu = make_nd({T, nv, dh}, ACL_FLOAT16, out_fp16);
    if (!tQ || !tK || !tV || !tB || !tS || !tSL || !tSI || !tG || !tOu) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("RecurrentGdnV310GetWs",
                  ops.gdn_ws(tQ.p, tK.p, tV.p, tB.p, tS.p, tSL.p, tSI.p, tG.p, nullptr,
                             tAcc.p, scale, tOu.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("RecurrentGdnV310", ops.gdn_exec(wp, wsz, ex, stream));
}

bool op_chunk_gdn_wy_v310(aclrtStream stream, DevWorkspace& ws,
                          void* q_fp16, void* k_fp16, void* v_fp16,
                          void* g_f32, void* beta_fp16,
                          void* q_k_fp16, void* k_k_fp16, void* w_k_fp16,
                          void* u_k_fp16, void* g_k_f32,
                          int64_t B, int64_t T, int64_t nk, int64_t nv,
                          int64_t dh, int64_t chunk_size) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_gdn_wy_v310()) return false;
    auto tQ = make_nd({B, T, nk, dh}, ACL_FLOAT16, q_fp16);
    auto tK = make_nd({B, T, nk, dh}, ACL_FLOAT16, k_fp16);
    auto tV = make_nd({B, T, nv, dh}, ACL_FLOAT16, v_fp16);
    auto tG = make_nd({B, T, nv}, ACL_FLOAT, g_f32);
    auto tB = make_nd({B, T, nv}, ACL_FLOAT16, beta_fp16);
    auto tQK = make_nd({B, nk, T, dh}, ACL_FLOAT16, q_k_fp16);
    auto tKK = make_nd({B, nk, T, dh}, ACL_FLOAT16, k_k_fp16);
    auto tWK = make_nd({B, nv, T, dh}, ACL_FLOAT16, w_k_fp16);
    auto tUK = make_nd({B, nv, T, dh}, ACL_FLOAT16, u_k_fp16);
    auto tGK = make_nd({B, nv, T}, ACL_FLOAT, g_k_f32);
    if (!tQ || !tK || !tV || !tG || !tB || !tQK || !tKK || !tWK || !tUK || !tGK) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ChunkGdnWyGetWs",
                  ops.gdn_wy_ws(tQ.p, tK.p, tV.p, tG.p, tB.p, chunk_size,
                                tQK.p, tKK.p, tWK.p, tUK.p, tGK.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ChunkGdnWy", ops.gdn_wy_exec(wp, wsz, ex, stream));
}

bool op_chunk_gdn_fwd_h_v310(aclrtStream stream, DevWorkspace& ws,
                             void* k_k_fp16, void* w_k_fp16, void* u_k_fp16,
                             void* g_k_f32, void* init_state_f32,
                             void* h_out_fp16, void* v_new_fp16, void* final_state_f32,
                             int64_t B, int64_t T, int64_t nk, int64_t nv,
                             int64_t dh, int64_t chunk_size) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_gdn_wy_v310()) return false;
    const int64_t n_chunks = T / chunk_size;
    auto tKK = make_nd({B, nk, T, dh}, ACL_FLOAT16, k_k_fp16);
    auto tWK = make_nd({B, nv, T, dh}, ACL_FLOAT16, w_k_fp16);
    auto tUK = make_nd({B, nv, T, dh}, ACL_FLOAT16, u_k_fp16);
    auto tGK = make_nd({B, nv, T}, ACL_FLOAT, g_k_f32);
    auto tS0 = make_nd({B, nv, dh, dh}, ACL_FLOAT, init_state_f32);
    auto tH = make_nd({B, nv, n_chunks, dh, dh}, ACL_FLOAT16, h_out_fp16);
    auto tVn = make_nd({B, nv, T, dh}, ACL_FLOAT16, v_new_fp16);
    auto tSf = make_nd({B, nv, dh, dh}, ACL_FLOAT, final_state_f32);
    if (!tKK || !tWK || !tUK || !tGK || !tS0 || !tH || !tVn || !tSf) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ChunkGdnFwdHGetWs",
                  ops.gdn_fwdh_ws(tKK.p, tWK.p, tUK.p, tGK.p, nullptr, tS0.p,
                                  /*outputFinalState=*/true, chunk_size, /*saveNewValue=*/true,
                                  nullptr, nullptr, /*useExp2=*/false, /*transposeStateLayout=*/false,
                                  tH.p, tVn.p, tSf.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ChunkGdnFwdH", ops.gdn_fwdh_exec(wp, wsz, ex, stream));
}

bool op_chunk_gdn_fwd_o_v310(aclrtStream stream, DevWorkspace& ws,
                             void* q_k_fp16, void* k_k_fp16, void* v_new_fp16,
                             void* h_out_fp16, void* g_k_f32, void* o_out_fp16,
                             int64_t B, int64_t T, int64_t nk, int64_t nv,
                             int64_t dh, double scale, int64_t chunk_size) {
    auto& ops = CustomOps310::instance();
    if (!ops.has_gdn_wy_v310()) return false;
    const int64_t n_chunks = T / chunk_size;
    auto tQK = make_nd({B, nk, T, dh}, ACL_FLOAT16, q_k_fp16);
    auto tKK = make_nd({B, nk, T, dh}, ACL_FLOAT16, k_k_fp16);
    auto tVn = make_nd({B, nv, T, dh}, ACL_FLOAT16, v_new_fp16);
    auto tH = make_nd({B, nv, n_chunks, dh, dh}, ACL_FLOAT16, h_out_fp16);
    auto tGK = make_nd({B, nv, T}, ACL_FLOAT, g_k_f32);
    auto tO = make_nd({B, nv, T, dh}, ACL_FLOAT16, o_out_fp16);
    if (!tQK || !tKK || !tVn || !tH || !tGK || !tO) return false;
    uint64_t wsz = 0;
    aclOpExecutor* ex = nullptr;
    if (!check_op("ChunkGdnFwdOGetWs",
                  ops.gdn_fwdo_ws(tQK.p, tKK.p, tVn.p, tH.p, tGK.p,
                                  nullptr, nullptr, scale, chunk_size, tO.p, &wsz, &ex))) {
        return false;
    }
    void* wp = ws.ensure(wsz);
    if (wsz > 0 && !wp) return false;
    return check_op("ChunkGdnFwdO", ops.gdn_fwdo_exec(wp, wsz, ex, stream));
}

// ---------------------------------------------------------------------------
// AclGraphHandle
// ---------------------------------------------------------------------------

bool AclGraphHandle::begin_capture(aclrtStream stream) {
#ifdef PROTO_HAS_CANN93
    destroy();
    aclError e = aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL);
    if (e != ACL_SUCCESS) {
        LOG_ERROR("aclmdlRICaptureBegin failed: " + std::to_string(e));
        return false;
    }
    return true;
#else
    (void)stream;
    return false;
#endif
}

bool AclGraphHandle::end_capture(aclrtStream stream) {
#ifdef PROTO_HAS_CANN93
    aclmdlRI ri = nullptr;
    aclError e = aclmdlRICaptureEnd(stream, &ri);
    if (e != ACL_SUCCESS || !ri) {
        LOG_ERROR("aclmdlRICaptureEnd failed: " + std::to_string(e));
        return false;
    }
    ri_ = ri;
    return true;
#else
    (void)stream;
    return false;
#endif
}

bool AclGraphHandle::replay(aclrtStream stream) const {
#ifdef PROTO_HAS_CANN93
    if (!ri_) return false;
    aclError e = aclmdlRIExecuteAsync(ri_, stream);
    if (e != ACL_SUCCESS) {
        LOG_ERROR("aclmdlRIExecuteAsync failed: " + std::to_string(e));
        return false;
    }
    return true;
#else
    (void)stream;
    return false;
#endif
}

void AclGraphHandle::destroy() {
#ifdef PROTO_HAS_CANN93
    if (ri_) {
        aclmdlRIDestroy(ri_);
        ri_ = nullptr;
    }
#endif
}

// ---------------------------------------------------------------------------
// Tp2Context
// ---------------------------------------------------------------------------

struct Tp2Context::RankWorker {
    int rank = 0;
    int dev_id = 0;
    aclrtStream stream = nullptr;
    aclrtStream comm_stream = nullptr;
    aclrtEvent ev_comm_ready = nullptr;
    aclrtEvent ev_comm_done = nullptr;
    DevWorkspace ws;
#ifdef PROTO_HAS_HCCL
    HcclComm comm = nullptr;
#endif
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void(int)> task;
    bool has_task = false;
    bool done = false;
    bool stop = false;
    bool init_ok = false;
};

Tp2Context::Tp2Context() = default;
Tp2Context::~Tp2Context() { shutdown(); }

bool Tp2Context::init(int desired_tp, size_t initial_workspace_bytes) {
    shutdown();
    uint32_t dev_cnt = 0;
    if (aclrtGetDeviceCount(&dev_cnt) != ACL_SUCCESS || dev_cnt == 0) {
        LOG_ERROR("Tp2Context: no Ascend devices found");
        return false;
    }
    int tp = desired_tp;
    if (tp <= 0) tp = (dev_cnt >= 2) ? 2 : 1;
    if (tp > 2) tp = 2;
    if (static_cast<uint32_t>(tp) > dev_cnt) {
        LOG_WARN("Tp2Context: requested tp=" + std::to_string(tp) +
                 " > visible devices=" + std::to_string(dev_cnt) + ", clamping");
        tp = static_cast<int>(dev_cnt);
    }

    workers_.resize(static_cast<size_t>(tp));
    for (int r = 0; r < tp; ++r) {
        auto w = std::make_unique<RankWorker>();
        w->rank = r;
        w->dev_id = r;
        workers_[static_cast<size_t>(r)] = std::move(w);
    }

    // Start dedicated worker threads that bind device `r` permanently.
    for (int r = 0; r < tp; ++r) {
        RankWorker* w = workers_[static_cast<size_t>(r)].get();
        std::unique_lock<std::mutex> lk(w->mu);
        bool init_done = false;
        w->th = std::thread([w, initial_workspace_bytes, &init_done]() {
            bool ok = (aclrtSetDevice(static_cast<uint32_t>(w->dev_id)) == ACL_SUCCESS);
            if (ok) ok = (aclrtCreateStream(&w->stream) == ACL_SUCCESS && w->stream != nullptr);
            if (ok) ok = (aclrtCreateStream(&w->comm_stream) == ACL_SUCCESS && w->comm_stream != nullptr);
            if (ok) ok = (aclrtCreateEvent(&w->ev_comm_ready) == ACL_SUCCESS && aclrtCreateEvent(&w->ev_comm_done) == ACL_SUCCESS);
            if (ok && initial_workspace_bytes > 0) ok = w->ws.reserve(initial_workspace_bytes);
            {
                std::lock_guard<std::mutex> g(w->mu);
                w->init_ok = ok;
                init_done = true;
            }
            w->cv.notify_all();
            if (!ok) return;

            std::unique_lock<std::mutex> lk2(w->mu);
            for (;;) {
                w->cv.wait(lk2, [w] { return w->has_task || w->stop; });
                if (w->stop) break;
                auto fn = std::move(w->task);
                w->has_task = false;
                lk2.unlock();
                if (fn) fn(w->rank);
                lk2.lock();
                w->done = true;
                w->cv.notify_all();
            }
            // Cleanup on the owning device thread.
            w->ws.free();
            if (w->comm_stream) { aclrtSynchronizeStream(w->comm_stream); aclrtDestroyStream(w->comm_stream); w->comm_stream = nullptr; }
            if (w->ev_comm_ready) { aclrtDestroyEvent(w->ev_comm_ready); w->ev_comm_ready = nullptr; }
            if (w->ev_comm_done) { aclrtDestroyEvent(w->ev_comm_done); w->ev_comm_done = nullptr; }
            if (w->stream) { aclrtSynchronizeStream(w->stream); aclrtDestroyStream(w->stream); w->stream = nullptr; }
        });
        w->cv.wait(lk, [&] { return init_done; });
        if (!w->init_ok) {
            lk.unlock();
            LOG_ERROR("Tp2Context: rank " + std::to_string(r) + " init failed");
            shutdown();
            return false;
        }
        lk.unlock();
    }

    world_size_ = tp;
    hccl_ready_ = false;

#ifdef PROTO_HAS_HCCL
    if (tp == 2) {
        int32_t devs[2] = {0, 1};
        HcclComm comms[2] = {nullptr, nullptr};
        // Phase 0 probe E: HcclCommInitAll requires the calling thread to have
        // bound every device in devs[] (each aclrtSetDevice); otherwise HCCL
        // returns 15 (HCCL_E_RUNTIME). Bind them here on the main thread.
        for (int i = 0; i < 2; ++i) {
            aclError se = aclrtSetDevice(static_cast<uint32_t>(devs[i]));
            if (se != ACL_SUCCESS) {
                LOG_ERROR("Tp2Context: aclrtSetDevice(" + std::to_string(devs[i]) +
                          ") before HCCL init failed: " + std::to_string(se));
                shutdown();
                return false;
            }
        }
        HcclResult hr = HcclCommInitAll(2, devs, comms);
        if (hr == HCCL_SUCCESS && comms[0] && comms[1]) {
            workers_[0]->comm = comms[0];
            workers_[1]->comm = comms[1];
            hccl_ready_ = true;
            LOG_INFO("Tp2Context: HCCL TP=2 ready (devices 0, 1)");
        } else {
            LOG_ERROR("Tp2Context: HcclCommInitAll failed: " + std::to_string(static_cast<int>(hr)));
            shutdown();
            return false;
        }
    }
#else
    if (tp == 2) {
        LOG_ERROR("Tp2Context: built without PROTO_HAS_HCCL, cannot run TP=2");
        shutdown();
        return false;
    }
#endif
    if (tp == 1) {
        LOG_INFO("Tp2Context: single-chip TP=1 ready (device 0)");
    }
    return true;
}

void Tp2Context::shutdown() {
    if (workers_.empty()) return;
#ifdef PROTO_HAS_HCCL
    if (hccl_ready_) {
        // Destroy comms on each rank thread before streams go away.
        run_all([this](int r) {
            if (workers_[static_cast<size_t>(r)]->comm) {
                HcclCommDestroy(workers_[static_cast<size_t>(r)]->comm);
                workers_[static_cast<size_t>(r)]->comm = nullptr;
            }
        });
        hccl_ready_ = false;
    }
#endif
    for (auto& w : workers_) {
        if (!w) continue;
        {
            std::lock_guard<std::mutex> lk(w->mu);
            w->stop = true;
        }
        w->cv.notify_all();
        if (w->th.joinable()) w->th.join();
    }
    workers_.clear();
    world_size_ = 0;
}

aclrtStream Tp2Context::stream(int rank) const {
    return workers_[static_cast<size_t>(rank)]->stream;
}

DevWorkspace& Tp2Context::workspace(int rank) {
    return workers_[static_cast<size_t>(rank)]->ws;
}

int Tp2Context::device_id(int rank) const {
    return workers_[static_cast<size_t>(rank)]->dev_id;
}

bool Tp2Context::run_all(const std::function<void(int rank)>& fn) {
    if (world_size_ <= 0) return false;
    for (int r = 0; r < world_size_; ++r) {
        RankWorker* w = workers_[static_cast<size_t>(r)].get();
        {
            std::lock_guard<std::mutex> lk(w->mu);
            w->task = fn;
            w->has_task = true;
            w->done = false;
        }
        w->cv.notify_one();
    }
    for (int r = 0; r < world_size_; ++r) {
        RankWorker* w = workers_[static_cast<size_t>(r)].get();
        std::unique_lock<std::mutex> lk(w->mu);
        w->cv.wait(lk, [w] { return w->done; });
        w->task = nullptr;
    }
    return true;
}

bool Tp2Context::sync_all() {
    std::atomic<bool> ok{true};
    run_all([this, &ok](int r) {
        if (aclrtSynchronizeStream(workers_[static_cast<size_t>(r)]->stream) != ACL_SUCCESS) {
            ok.store(false);
        }
    });
    return ok.load();
}

bool Tp2Context::allreduce_sum_fp16(int rank, void* send_buf, void* recv_buf,
                                    uint64_t count, aclrtStream st) {
    aclrtStream s = st ? st : workers_[static_cast<size_t>(rank)]->stream;
    if (world_size_ == 1) {
        if (send_buf == recv_buf) return true;
        return aclrtMemcpyAsync(recv_buf, count * 2, send_buf, count * 2,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, s) == ACL_SUCCESS;
    }
#ifdef PROTO_HAS_HCCL
    if (!hccl_ready_) return false;
    HcclResult hr = HcclAllReduce(send_buf, recv_buf, count,
                                  HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM,
                                  workers_[static_cast<size_t>(rank)]->comm, s);
    if (hr != HCCL_SUCCESS) {
        LOG_ERROR("HcclAllReduce failed on rank " + std::to_string(rank) +
                  ": " + std::to_string(static_cast<int>(hr)));
        return false;
    }
    return true;
#else
    (void)send_buf; (void)recv_buf; (void)count; (void)s;
    return false;
#endif
}


bool Tp2Context::allreduce_sum_fp16_async(int rank, void* send_buf, void* recv_buf,
                                          uint64_t count, aclrtStream compute_st) {
    RankWorker* w = workers_[static_cast<size_t>(rank)].get();
    if (!w->comm_stream || !w->ev_comm_ready || !w->ev_comm_done)
        return allreduce_sum_fp16(rank, send_buf, recv_buf, count, compute_st);
    aclrtStream cs = compute_st ? compute_st : w->stream;
    if (aclrtRecordEvent(w->ev_comm_ready, cs) != ACL_SUCCESS) return false;
    if (aclrtStreamWaitEvent(w->comm_stream, w->ev_comm_ready) != ACL_SUCCESS) return false;
    if (!allreduce_sum_fp16(rank, send_buf, recv_buf, count, w->comm_stream)) return false;
    return aclrtRecordEvent(w->ev_comm_done, w->comm_stream) == ACL_SUCCESS;
}

bool Tp2Context::wait_comm(int rank, aclrtStream compute_st) {
    RankWorker* w = workers_[static_cast<size_t>(rank)].get();
    if (!w->ev_comm_done) return true;
    aclrtStream cs = compute_st ? compute_st : w->stream;
    return aclrtStreamWaitEvent(cs, w->ev_comm_done) == ACL_SUCCESS;
}

#endif  // PROTO_HAS_ASCEND

}  // namespace proto::device::ascend
