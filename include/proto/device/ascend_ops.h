// proto/device/ascend_ops.h — Pure-device Ascend 310P CANN 9.3 primitives,
// custom 310P OPP dynamic loader (W4A8 MoE + Conv1D/GDN), HCCL TP=2 context,
// and ACLGraph (aclmdlRI) capture/replay helpers.
#pragma once

#include "proto/common.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef PROTO_HAS_ASCEND
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#ifdef PROTO_HAS_HCCL
#include <hccl/hccl.h>
#endif
#endif

namespace proto::device::ascend {

// IEEE-754 float32 <-> float16 bit helpers (safe on both aarch64 and x86).
uint16_t f32_to_f16_bits(float v);
float f16_bits_to_f32(uint16_t h);

// ---------------------------------------------------------------------------
// Host Weight Packers (OpenMP-parallelized, verified on 310P CANN 9.3)
// ---------------------------------------------------------------------------

// Packs row-major W[N, K] (GGUF [out, in]) -> transposed logical [K, N] in
// FP16 FRACTAL_NZ storage [N/16, K/16, 16, 16]. Requires N%16==0, K%16==0.
void pack_fp16_nz_from_nk_f32(const float* w_nk, uint16_t* dst_nz, int N, int K);

// Packs row-major W[N, K] -> per-output-channel symmetric INT8 in FRACTAL_NZ
// storage [K/32, N/16, 16, 32] (for aclnnQuantMatmulV4 with transposeX2=true)
// plus FP32 scale[N]. Requires N%16==0, K%32==0.
void pack_int8_nz_from_nk_f32(const float* w_nk, int8_t* dst_nz, float* dst_scale_n, int N, int K);

// Packs row-major W[N, K] -> per-group-128 asymmetric signed INT4 Cube B-tile
// layout [N/16, G, 2, 16, 32] int8 + FP16 metadata [N/16, G, 16] (scale,
// offset, weight_sum) for aclnnQwenW4A8Int4MatmulV310.
// Dequant formula: w ≈ (q - offset) * scale, q in [-8, 7], G = K / 128.
// Requires N%16==0, K%128==0.
void pack_w4_cube_from_nk_f32(const float* w_nk, int8_t* dst_codes,
                              uint16_t* dst_scale, uint16_t* dst_offset,
                              uint16_t* dst_wsum, int N, int K);

#ifdef PROTO_HAS_ASCEND

// ---------------------------------------------------------------------------
// Device Memory, Workspace & Tensor Descriptor RAII
// ---------------------------------------------------------------------------

class DevMem {
public:
    DevMem() = default;
    ~DevMem() { free(); }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    DevMem(DevMem&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_) {
        o.ptr_ = nullptr;
        o.bytes_ = 0;
    }
    DevMem& operator=(DevMem&& o) noexcept {
        if (this != &o) {
            free();
            ptr_ = o.ptr_;
            bytes_ = o.bytes_;
            o.ptr_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }

    bool alloc(size_t bytes);
    bool ensure(size_t bytes);
    void free();

    bool copy_h2d(const void* src, size_t bytes) const;
    bool copy_d2h(void* dst, size_t bytes) const;
    bool copy_h2d_async(const void* src, size_t bytes, aclrtStream stream) const;
    bool copy_d2h_async(void* dst, size_t bytes, aclrtStream stream) const;
    bool copy_d2d_async(const void* src_dev, size_t bytes, aclrtStream stream) const;
    bool zero_async(aclrtStream stream) const;

    void* ptr() const { return ptr_; }
    size_t bytes() const { return bytes_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class DevWorkspace {
public:
    bool reserve(size_t bytes) {
        if (bytes > mem_.bytes() && frozen_) {
            throw std::runtime_error(
                "DevWorkspace::reserve: forbidden mid-run realloc requested=" +
                std::to_string(bytes) + " capacity=" + std::to_string(mem_.bytes()));
        }
        return mem_.ensure(bytes);
    }
    void* ensure(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > mem_.bytes() && frozen_) {
            throw std::runtime_error(
                "DevWorkspace::ensure: forbidden mid-run realloc requested=" +
                std::to_string(bytes) + " capacity=" + std::to_string(mem_.bytes()) +
                " (preallocate a larger workspace via tp.init/reserve before freeze)");
        }
        if (!mem_.ensure(bytes)) return nullptr;
        return mem_.ptr();
    }
    void freeze() { frozen_ = true; }
    bool is_frozen() const { return frozen_; }
    size_t capacity() const { return mem_.bytes(); }
    void free() {
        mem_.free();
        frozen_ = false;
    }

private:
    DevMem mem_;
    bool frozen_ = false;
};

struct AclTensorPtr {
    aclTensor* p = nullptr;
    AclTensorPtr() = default;
    explicit AclTensorPtr(aclTensor* t) : p(t) {}
    ~AclTensorPtr() { if (p) aclDestroyTensor(p); }
    AclTensorPtr(const AclTensorPtr&) = delete;
    AclTensorPtr& operator=(const AclTensorPtr&) = delete;
    AclTensorPtr(AclTensorPtr&& o) noexcept : p(o.p) { o.p = nullptr; }
    AclTensorPtr& operator=(AclTensorPtr&& o) noexcept {
        if (this != &o) {
            if (p) aclDestroyTensor(p);
            p = o.p;
            o.p = nullptr;
        }
        return *this;
    }
    explicit operator bool() const { return p != nullptr; }
};

AclTensorPtr make_nd(const std::vector<int64_t>& dims, aclDataType dtype, void* data);
AclTensorPtr make_strided(const std::vector<int64_t>& dims,
                          const std::vector<int64_t>& strides,
                          const std::vector<int64_t>& storage_dims,
                          aclDataType dtype, void* data);
AclTensorPtr make_strided_offset(const std::vector<int64_t>& dims,
                                 const std::vector<int64_t>& strides,
                                 const std::vector<int64_t>& storage_dims,
                                 aclDataType dtype, void* data, int64_t offset);
// Phase 7b: N-D view descriptor (dense or strided, optional element offset)
// for batched elementwise/cast ops. dense views use row-major strides.
struct NdView {
    void* data = nullptr;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    std::vector<int64_t> storage_dims;
    int64_t offset = 0;
};
NdView nd_dense(void* data, const std::vector<int64_t>& dims);
NdView nd_strided(void* data, const std::vector<int64_t>& dims,
                  const std::vector<int64_t>& strides,
                  const std::vector<int64_t>& storage_dims, int64_t offset = 0);
bool op_muls_v(aclrtStream stream, DevWorkspace& ws, const NdView& a, float scalar,
               const NdView& out, aclDataType dtype);
bool op_mul_v(aclrtStream stream, DevWorkspace& ws, const NdView& a, const NdView& b,
              const NdView& out, aclDataType dtype);
bool op_add_v(aclrtStream stream, DevWorkspace& ws, const NdView& a, const NdView& b,
              const NdView& out, aclDataType dtype, float alpha = 1.0f);
bool op_cast_v(aclrtStream stream, DevWorkspace& ws, const NdView& src, aclDataType src_dtype,
               const NdView& dst, aclDataType dst_dtype);
bool op_sigmoid_v(aclrtStream stream, DevWorkspace& ws, const NdView& x, const NdView& out,
                  aclDataType dtype);
bool op_silu_v(aclrtStream stream, DevWorkspace& ws, const NdView& x, const NdView& out,
               aclDataType dtype);
AclTensorPtr make_fp16_nz(int64_t K, int64_t N, void* data);
AclTensorPtr make_int8_nz(int64_t N, int64_t K, void* data);

// ---------------------------------------------------------------------------
// Custom 310P OPP Dynamic Loader (dlopen)
// ---------------------------------------------------------------------------

class CustomOps310 {
public:
    static CustomOps310& instance();

    bool has_w4a8() const { return w4a8_ok_; }
    bool has_gdn_v310() const { return gdn_ok_; }
    bool has_gdn_wy_v310() const { return gdn_wy_ok_; }

    // W4A8 native INT4 MoE function pointers
    using FnPackGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                        const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**);
    using FnExec = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
    using FnInt4MMGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                          const aclTensor*, const aclTensor*, const aclTensor*,
                                          const aclTensor*, const aclTensor*, const aclTensor*,
                                          const aclTensor*, uint64_t*, aclOpExecutor**);

    // CausalConv1dV310 & RecurrentGatedDeltaRuleV310 function pointers
    using FnConvGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                        const aclTensor*, const aclTensor*, const aclTensor*,
                                        const aclTensor*, const aclTensor*, int64_t, int64_t,
                                        int64_t, const aclTensor*, uint64_t*, aclOpExecutor**);
    using FnGdnGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                       const aclTensor*, aclTensor*, const aclTensor*,
                                       const aclTensor*, const aclTensor*, const aclTensor*,
                                       const aclTensor*, float, aclTensor*, uint64_t*,
                                       aclOpExecutor**);

    // Chunked WY GDN prefill ops (Cube-accelerated on Ascend 310P)
    using FnChunkWyGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                           const aclTensor*, const aclTensor*, int64_t,
                                           const aclTensor*, const aclTensor*, const aclTensor*,
                                           const aclTensor*, const aclTensor*, uint64_t*,
                                           aclOpExecutor**);
    using FnChunkFwdHGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                             const aclTensor*, const aclTensor*, const aclTensor*,
                                             bool, int64_t, bool, const aclIntArray*,
                                             const aclIntArray*, bool, bool,
                                             const aclTensor*, const aclTensor*, const aclTensor*,
                                             uint64_t*, aclOpExecutor**);
    using FnChunkFwdOGetWs = aclnnStatus (*)(const aclTensor*, const aclTensor*, const aclTensor*,
                                             const aclTensor*, const aclTensor*,
                                             const aclIntArray*, const aclIntArray*,
                                             double, int64_t, const aclTensor*,
                                             uint64_t*, aclOpExecutor**);

    FnPackGetWs w4_pack_ws = nullptr;
    FnExec w4_pack_exec = nullptr;
    FnPackGetWs w4_swiglu_pack_ws = nullptr;
    FnExec w4_swiglu_pack_exec = nullptr;
    FnInt4MMGetWs w4_mm_ws = nullptr;
    FnExec w4_mm_exec = nullptr;

    FnConvGetWs conv1d_ws = nullptr;
    FnExec conv1d_exec = nullptr;
    FnGdnGetWs gdn_ws = nullptr;
    FnExec gdn_exec = nullptr;
    FnChunkWyGetWs gdn_wy_ws = nullptr;
    FnExec gdn_wy_exec = nullptr;
    FnChunkFwdHGetWs gdn_fwdh_ws = nullptr;
    FnExec gdn_fwdh_exec = nullptr;
    FnChunkFwdOGetWs gdn_fwdo_ws = nullptr;
    FnExec gdn_fwdo_exec = nullptr;

private:
    CustomOps310();
    void* h_w4_ = nullptr;
    void* h_gdn_ = nullptr;
    bool w4a8_ok_ = false;
    bool gdn_ok_ = false;
    bool gdn_wy_ok_ = false;
};

// ---------------------------------------------------------------------------
// Async Device-to-Device ACLNN Ops (all enqueue on `stream`, zero sync!)
// ---------------------------------------------------------------------------

bool op_matmul_fp16_nz(aclrtStream stream, DevWorkspace& ws,
                       void* x_fp16, void* w_nz_kn, void* out_fp16,
                       int64_t M, int64_t K, int64_t N);

bool op_matmul_fp16_nd(aclrtStream stream, DevWorkspace& ws,
                       void* x_fp16, void* w_nd_kn, void* out_fp16,
                       int64_t M, int64_t K, int64_t N);

bool op_matmul_w8a8_nz(aclrtStream stream, DevWorkspace& ws,
                       void* x_fp16, void* w_int8_nz_nk, void* w_scale_f32_n,
                       void* qx_int8_mk, void* xs_f32_m, void* out_fp16_mn,
                       int64_t M, int64_t K, int64_t N);

// Per-row symmetric dynamic INT8 quantization via aclnnDynamicQuant:
//   x_fp16 [rows, dim] FP16 -> y_i8 [rows, dim] INT8 + scale_f32 [rows] FP32.
bool op_dynamic_quant(aclrtStream stream, DevWorkspace& ws,
                      void* x_fp16, void* y_i8, void* scale_f32,
                      int64_t rows, int64_t dim);

bool op_rmsnorm(aclrtStream stream, DevWorkspace& ws,
                void* x, void* gamma, void* out, void* rstd_scratch,
                int64_t rows, int64_t dim, double eps, aclDataType dtype);

bool op_bmm(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out,
            int64_t batch, int64_t M, int64_t K, int64_t N,
            bool trans_b, aclDataType dtype);

bool op_softmax_last(aclrtStream stream, DevWorkspace& ws,
                     void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

bool op_silu(aclrtStream stream, DevWorkspace& ws,
             void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

bool op_sigmoid(aclrtStream stream, DevWorkspace& ws,
                void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

bool op_add(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out, const std::vector<int64_t>& dims,
            aclDataType dtype, float alpha = 1.0f);

bool op_mul(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out,
            const std::vector<int64_t>& dims_a,
            const std::vector<int64_t>& dims_b,
            const std::vector<int64_t>& dims_out,
            aclDataType dtype);

bool op_muls(aclrtStream stream, DevWorkspace& ws,
             void* a, float scalar, void* out,
             const std::vector<int64_t>& dims, aclDataType dtype);

bool op_div(aclrtStream stream, DevWorkspace& ws,
            void* a, void* b, void* out,
            const std::vector<int64_t>& dims_a,
            const std::vector<int64_t>& dims_b,
            const std::vector<int64_t>& dims_out,
            aclDataType dtype);

bool op_exp(aclrtStream stream, DevWorkspace& ws,
            void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

// Additive Phase 2 elementwise ops (CANN 9.3 aclnnSqrt/Abs/Sign/ClampMin).
// All out-of-place: `x` and `out` must not alias. Support FLOAT and FLOAT16.
// op_sign: -1 / 0 / +1 (0 maps to 0). op_clamp_min: out = max(x, min_val).
bool op_sqrt(aclrtStream stream, DevWorkspace& ws,
             void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

bool op_abs(aclrtStream stream, DevWorkspace& ws,
            void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

bool op_sign(aclrtStream stream, DevWorkspace& ws,
             void* x, void* out, const std::vector<int64_t>& dims, aclDataType dtype);

bool op_clamp_min(aclrtStream stream, DevWorkspace& ws,
                  void* x, float min_val, void* out,
                  const std::vector<int64_t>& dims, aclDataType dtype);

bool op_softplus(aclrtStream stream, DevWorkspace& ws,
                 void* x, void* out, const std::vector<int64_t>& dims,
                 aclDataType dtype, float beta = 1.0f, float threshold = 20.0f);

bool op_cast(aclrtStream stream, DevWorkspace& ws,
             void* src, aclDataType src_dtype,
             void* dst, aclDataType dst_dtype,
             const std::vector<int64_t>& dims);

bool op_reduce_sum(aclrtStream stream, DevWorkspace& ws,
                   void* x, void* out,
                   const std::vector<int64_t>& in_dims,
                   const std::vector<int64_t>& out_dims,
                   int64_t dim, bool keep_dim, aclDataType dtype);

bool op_topk_last(aclrtStream stream, DevWorkspace& ws,
                  void* x, void* values_out, void* indices_i64_out,
                  int64_t rows, int64_t cols, int64_t k, aclDataType dtype);

bool op_argmax_last(aclrtStream stream, DevWorkspace& ws,
                    void* x, void* indices_i64_out,
                    int64_t rows, int64_t cols, aclDataType dtype);

// In-place scatter update on an FP16 ND tensor (aclnnScatterNdUpdate):
//   var_ref[indices] = updates
// var_ref_fp16 : [d0, d1, ...] FP16 ND, written in place.
// indices_i32  : [N, R] INT32 ND (1 <= R <= var rank), each row selects the
//                leading R coordinates of var_ref. Indices are always INT32
//                (int64 index tensors must not be mixed into the same process:
//                CANN 9.3 hits 161002 + segfault; fixed-int32 only).
// updates_fp16 : [N, dR, ..., d_last] FP16 ND matching indices' outer dims
//                and var_ref's trailing dims. Capturable inside ACLGraph;
//                dynamic indices take effect on replay when the index buffer
//                contents change. Workspace is 0 on 310P.
bool op_scatter_nd_update_fp16(aclrtStream stream, DevWorkspace& ws,
                               void* var_ref_fp16, const std::vector<int64_t>& var_dims,
                               void* indices_i32, const std::vector<int64_t>& indices_dims,
                               void* updates_fp16, const std::vector<int64_t>& updates_dims);

// Same aclnnScatterNdUpdate path as op_scatter_nd_update_fp16, but var_ref and
// updates are FP32 ND tensors (e.g. PLE hist pool scatter-back).
bool op_scatter_nd_update_fp32(aclrtStream stream, DevWorkspace& ws,
                               void* var_ref_fp32, const std::vector<int64_t>& var_dims,
                               void* indices_i32, const std::vector<int64_t>& indices_dims,
                               void* updates_fp32, const std::vector<int64_t>& updates_dims);

// Same aclnnScatterNdUpdate path for INT8 ND tensors (INT8 KV cache writes).
bool op_scatter_nd_update_i8(aclrtStream stream, DevWorkspace& ws,
                             void* var_ref_i8, const std::vector<int64_t>& var_dims,
                             void* indices_i32, const std::vector<int64_t>& indices_dims,
                             void* updates_i8, const std::vector<int64_t>& updates_dims);

// Row gather via aclnnIndexSelect (dim=0) on a 2D ND tensor:
//   out[r, :] = x[idx[r], :], r in [0, n)
// x: ND [rows, cols] row-major, dtype FP16 or FP32; idx_i32: device int32 [n],
// values in [0, rows); out: ND [n, cols], same dtype. Capturable inside
// ACLGraph (index contents staged in a device buffer can change between
// replays).
bool op_index_select_rows(aclrtStream stream, DevWorkspace& ws,
                          void* x, int64_t rows, int64_t cols, aclDataType dtype,
                          void* idx_i32, int64_t n, void* out);

// Custom 310P W4A8 MoE ops
bool op_w4a8_pack(aclrtStream stream, DevWorkspace& ws,
                  void* x_fp16, void* low_i8, void* high_i8,
                  void* act_scale_f32, void* act_sum_f32,
                  int64_t rows, int64_t K);

bool op_w4a8_swiglu_pack(aclrtStream stream, DevWorkspace& ws,
                         void* gate_up_fp16, void* low_i8, void* high_i8,
                         void* act_scale_f32, void* act_sum_f32,
                         int64_t rows, int64_t half_width);

bool op_w4a8_int4_matmul_routed(aclrtStream stream, DevWorkspace& ws,
                                void* low_i8, void* high_i8,
                                void* act_scale_f32, void* act_sum_f32,
                                void* codes_i8, void* scale_fp16,
                                void* offset_fp16, void* wsum_fp16,
                                void* expert_ids_i32, void* out_fp16,
                                int64_t in_rows, int64_t out_rows,
                                int64_t num_experts, int64_t N, int64_t K);

bool op_w4a8_int4_matmul_grouped(aclrtStream stream, DevWorkspace& ws,
                                 void* low_i8, void* high_i8,
                                 void* act_scale_f32, void* act_sum_f32,
                                 void* codes_i8, void* scale_fp16,
                                 void* offset_fp16, void* wsum_fp16,
                                 void* group_ends_i64, void* out_fp16,
                                 int64_t rows, int64_t num_experts,
                                 int64_t N, int64_t K);

// Custom 310P GDN / CausalConv1D ops
//
// Generalized CausalConv1dV310 (runMode=1 decode/update, activation_mode=1 = SiLU).
//   x_fp16 / out_fp16 : [B, seq_len, C] fp16 (contiguous). seq_len == 1 is
//                       single-token decode; seq_len > 1 processes that many
//                       consecutive tokens of each of the B sequences in one
//                       launch (validated against 4 sequential decode calls).
//   weight_cw_fp16    : physical [C, W] fp16 (w[ch*W + j]); logical [W, C] view
//                       with strides {1, W}. w[ch, j] multiplies the input at
//                       lag (W-1-j): j = W-1 is the current token, j = 0 the
//                       oldest history row.
//   bias_opt_fp16     : optional [C] fp16 (nullptr = no bias).
//   conv_states_fp16  : [num_slots, state_len, C] fp16, in-place updated.
//                       state_len >= W-1 (must be >= 3 for W=4; larger is
//                       ignored). Rows 0..W-2 are used and hold the last
//                       W-1 inputs of the slot in chronological order
//                       (row 0 = oldest = x[t-W+1], row W-2 = newest = x[t]).
//   cache_indices_i32 : [B] int32 slot ids (pad_slot_id entries are skipped).
bool op_causal_conv1d_v310(aclrtStream stream, DevWorkspace& ws,
                           void* x_fp16, void* weight_cw_fp16, void* bias_opt_fp16,
                           void* conv_states_fp16, void* cache_indices_i32,
                           void* out_fp16,
                           int64_t B, int64_t seq_len, int64_t C, int64_t W,
                           int64_t num_slots, int64_t state_len,
                           int64_t activation_mode = 1, int64_t pad_slot_id = -1);

// Single-token decode convenience wrapper over op_causal_conv1d_v310 with
// seq_len = 1 and state_len = W (legacy [num_slots, W, C] state layout; only
// rows 0..W-2 are read/written, row W-1 is untouched).
bool op_causal_conv1d_v310_decode(aclrtStream stream, DevWorkspace& ws,
                                  void* x_fp16, void* weight_cw_fp16, void* bias_opt_fp16,
                                  void* conv_states_fp16, void* cache_indices_i32,
                                  void* out_fp16,
                                  int64_t B, int64_t C, int64_t W, int64_t num_slots,
                                  int64_t activation_mode = 1, int64_t pad_slot_id = -1);

bool op_recurrent_gdn_v310(aclrtStream stream, DevWorkspace& ws,
                           void* q_fp16, void* k_fp16, void* v_fp16,
                           void* beta_fp16, void* state_fp16,
                           void* actual_seq_lens_i32, void* ssm_state_indices_i32,
                           void* g_f32, void* num_accepted_i32_opt,
                           void* out_fp16,
                           int64_t T, int64_t nk, int64_t nv, int64_t dh,
                           int64_t num_slots, int64_t num_seqs, float scale);

bool op_chunk_gdn_wy_v310(aclrtStream stream, DevWorkspace& ws,
                          void* q_fp16, void* k_fp16, void* v_fp16,
                          void* g_f32, void* beta_fp16,
                          void* q_k_fp16, void* k_k_fp16, void* w_k_fp16,
                          void* u_k_fp16, void* g_k_f32,
                          int64_t B, int64_t T, int64_t nk, int64_t nv,
                          int64_t dh, int64_t chunk_size = 64);

bool op_chunk_gdn_fwd_h_v310(aclrtStream stream, DevWorkspace& ws,
                             void* k_k_fp16, void* w_k_fp16, void* u_k_fp16,
                             void* g_k_f32, void* init_state_f32,
                             void* h_out_fp16, void* v_new_fp16, void* final_state_f32,
                             int64_t B, int64_t T, int64_t nk, int64_t nv,
                             int64_t dh, int64_t chunk_size = 64);

bool op_chunk_gdn_fwd_o_v310(aclrtStream stream, DevWorkspace& ws,
                             void* q_k_fp16, void* k_k_fp16, void* v_new_fp16,
                             void* h_out_fp16, void* g_k_f32, void* o_out_fp16,
                             int64_t B, int64_t T, int64_t nk, int64_t nv,
                             int64_t dh, double scale, int64_t chunk_size = 64);

// ---------------------------------------------------------------------------
// ACLGraph (aclmdlRI) RAII Handle
// ---------------------------------------------------------------------------

class AclGraphHandle {
public:
    AclGraphHandle() = default;
    ~AclGraphHandle() { destroy(); }
    AclGraphHandle(const AclGraphHandle&) = delete;
    AclGraphHandle& operator=(const AclGraphHandle&) = delete;
    AclGraphHandle(AclGraphHandle&& o) noexcept : ri_(o.ri_) { o.ri_ = nullptr; }
    AclGraphHandle& operator=(AclGraphHandle&& o) noexcept {
        if (this != &o) {
            destroy();
            ri_ = o.ri_;
            o.ri_ = nullptr;
        }
        return *this;
    }

    bool begin_capture(aclrtStream stream);
    bool end_capture(aclrtStream stream);
    bool replay(aclrtStream stream) const;
    void destroy();
    bool valid() const { return ri_ != nullptr; }

private:
#ifdef PROTO_HAS_CANN93
    aclmdlRI ri_ = nullptr;
#else
    void* ri_ = nullptr;
#endif
};

// ---------------------------------------------------------------------------
// Multi-Rank (TP=1 or TP=2) Dedicated Worker + HCCL Context
// ---------------------------------------------------------------------------

class Tp2Context {
public:
    Tp2Context();
    ~Tp2Context();
    Tp2Context(const Tp2Context&) = delete;
    Tp2Context& operator=(const Tp2Context&) = delete;

    // Initialize with desired world_size (1 or 2; 0 = auto-detect up to 2).
    // Each rank gets a permanently bound worker thread, dedicated aclrtStream,
    // pre-allocated DevWorkspace, and (when world_size == 2) HcclComm.
    bool init(int desired_tp = 0, size_t initial_workspace_bytes = 64u << 20);
    void shutdown();

    int world_size() const { return world_size_; }
    bool ready() const { return world_size_ > 0; }
    bool has_hccl() const { return hccl_ready_; }

    aclrtStream stream(int rank) const;
    DevWorkspace& workspace(int rank);
    int device_id(int rank) const;

    // Run `fn(rank)` concurrently on all ranks and wait until all complete.
    bool run_all(const std::function<void(int rank)>& fn);
    // Synchronize all rank streams.
    bool sync_all();

    // Must be called from rank's worker thread (e.g., inside run_all).
    bool allreduce_sum_fp16(int rank, void* send_buf, void* recv_buf,
                            uint64_t count, aclrtStream st = nullptr);
    bool allreduce_sum_fp16_async(int rank, void* send_buf, void* recv_buf,
                                  uint64_t count, aclrtStream compute_st);
    bool wait_comm(int rank, aclrtStream compute_st);

private:
    struct RankWorker;
    std::vector<std::unique_ptr<RankWorker>> workers_;
    int world_size_ = 0;
    bool hccl_ready_ = false;
};

#endif  // PROTO_HAS_ASCEND

}  // namespace proto::device::ascend
