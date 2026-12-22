// proto/models/qwen4_device.cpp — Phase 2 pure-device Qwen4 dense executor.
//
// Implements DeviceQwen4Executor (see qwen4_device.h):
//   * Load-time GGUF direct-read packing (no disk conversion): every dense
//     projection is dequantized from its Qwen4Weights TensorView and packed on
//     the fly into FP16 FRACTAL_NZ, or selective INT8 FRACTAL_NZ (30x GDN
//     qkvz, 10x QSA qkv, lm_head when dense_w8a8=true). GDN stored-head
//     permutations and QSA q/gate de-interleaving are folded into the load-time
//     row maps, so the runtime has zero permutation work.
//   * TP=1 / TP=2: all rank-local device memory and operators run on the rank's
//     dedicated Tp2Context worker thread; GDN / QSA outputs are reduced with
//     one fp16 HCCL AllReduce per layer (80 collectives per token at TP=2).
//   * Per token: prologue (embedding + RoPE matrix + PLE n-gram table rows on
//     host -> H2D), then each text layer
//       [PLE@L1] -> hc_attn read -> mixer(GDN|QSA) -> hc_attn write
//                -> hc_ffn read -> host CPU MoE -> hc_ffn write
//     and finally output_hc_ read -> lm_head (last token / all_logits only).
//   * HC / GDN / QSA / PLE matmuls, norms, Conv1D V310, RecurrentGDNV310,
//     BMM attention and elementwise math all run on device; the MoE block and
//     the small PLE gate/short-conv math run on the host CPU in Phase 2.
#include "proto/models/qwen4_device.h"

#include "proto/artifact/quants.h"
#include "proto/device/ascend_ops.h"
#include "proto/runtime/kv_cache.h"
#include "qwen4_common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace proto::models {

#ifdef PROTO_HAS_ASCEND

namespace {
// Lightweight per-thread launch counter (used only to report captured ops).
thread_local uint64_t g_op_launches = 0;
}  // namespace
#define op_abs(...) (++g_op_launches, ::proto::device::ascend::op_abs(__VA_ARGS__))
#define op_add(...) (++g_op_launches, ::proto::device::ascend::op_add(__VA_ARGS__))
#define op_bmm(...) (++g_op_launches, ::proto::device::ascend::op_bmm(__VA_ARGS__))
#define op_cast(...) (++g_op_launches, ::proto::device::ascend::op_cast(__VA_ARGS__))
#define op_causal_conv1d_v310_decode(...) (++g_op_launches, ::proto::device::ascend::op_causal_conv1d_v310_decode(__VA_ARGS__))
#define op_clamp_min(...) (++g_op_launches, ::proto::device::ascend::op_clamp_min(__VA_ARGS__))
#define op_div(...) (++g_op_launches, ::proto::device::ascend::op_div(__VA_ARGS__))
#define op_matmul_fp16_nz(...) (++g_op_launches, ::proto::device::ascend::op_matmul_fp16_nz(__VA_ARGS__))
#define op_matmul_w8a8_nz(...) (++g_op_launches, ::proto::device::ascend::op_matmul_w8a8_nz(__VA_ARGS__))
#define op_mul(...) (++g_op_launches, ::proto::device::ascend::op_mul(__VA_ARGS__))
#define op_mul_v(...) (++g_op_launches, ::proto::device::ascend::op_mul_v(__VA_ARGS__))
#define op_muls(...) (++g_op_launches, ::proto::device::ascend::op_muls(__VA_ARGS__))
#define op_muls_v(...) (++g_op_launches, ::proto::device::ascend::op_muls_v(__VA_ARGS__))
#define op_add_v(...) (++g_op_launches, ::proto::device::ascend::op_add_v(__VA_ARGS__))
#define op_cast_v(...) (++g_op_launches, ::proto::device::ascend::op_cast_v(__VA_ARGS__))
#define op_sigmoid_v(...) (++g_op_launches, ::proto::device::ascend::op_sigmoid_v(__VA_ARGS__))
#define op_silu_v(...) (++g_op_launches, ::proto::device::ascend::op_silu_v(__VA_ARGS__))
#define op_recurrent_gdn_v310(...) (++g_op_launches, ::proto::device::ascend::op_recurrent_gdn_v310(__VA_ARGS__))
#define op_chunk_gdn_wy_v310(...) (++g_op_launches, ::proto::device::ascend::op_chunk_gdn_wy_v310(__VA_ARGS__))
#define op_chunk_gdn_fwd_h_v310(...) (++g_op_launches, ::proto::device::ascend::op_chunk_gdn_fwd_h_v310(__VA_ARGS__))
#define op_chunk_gdn_fwd_o_v310(...) (++g_op_launches, ::proto::device::ascend::op_chunk_gdn_fwd_o_v310(__VA_ARGS__))
#define op_reduce_sum(...) (++g_op_launches, ::proto::device::ascend::op_reduce_sum(__VA_ARGS__))
#define op_rmsnorm(...) (++g_op_launches, ::proto::device::ascend::op_rmsnorm(__VA_ARGS__))
#define op_scatter_nd_update_fp16(...) (++g_op_launches, ::proto::device::ascend::op_scatter_nd_update_fp16(__VA_ARGS__))
#define op_scatter_nd_update_fp32(...) (++g_op_launches, ::proto::device::ascend::op_scatter_nd_update_fp32(__VA_ARGS__))
#define op_index_select_rows(...) (++g_op_launches, ::proto::device::ascend::op_index_select_rows(__VA_ARGS__))
#define op_sigmoid(...) (++g_op_launches, ::proto::device::ascend::op_sigmoid(__VA_ARGS__))
#define op_sign(...) (++g_op_launches, ::proto::device::ascend::op_sign(__VA_ARGS__))
#define op_silu(...) (++g_op_launches, ::proto::device::ascend::op_silu(__VA_ARGS__))
#define op_softmax(...) (++g_op_launches, ::proto::device::ascend::op_softmax(__VA_ARGS__))
#define op_softmax_last(...) (++g_op_launches, ::proto::device::ascend::op_softmax_last(__VA_ARGS__))
#define op_softplus(...) (++g_op_launches, ::proto::device::ascend::op_softplus(__VA_ARGS__))
#define op_sqrt(...) (++g_op_launches, ::proto::device::ascend::op_sqrt(__VA_ARGS__))
#define op_topk_last(...) (++g_op_launches, ::proto::device::ascend::op_topk_last(__VA_ARGS__))
#define op_w4a8_int4_matmul_routed(...) (++g_op_launches, ::proto::device::ascend::op_w4a8_int4_matmul_routed(__VA_ARGS__))
#define op_w4a8_pack(...) (++g_op_launches, ::proto::device::ascend::op_w4a8_pack(__VA_ARGS__))
#define op_w4a8_swiglu_pack(...) (++g_op_launches, ::proto::device::ascend::op_w4a8_swiglu_pack(__VA_ARGS__))

namespace {

using namespace proto::device::ascend;

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
inline uint16_t f2h(float v) { return f32_to_f16_bits(v); }
inline float h2f(uint16_t h) { return f16_bits_to_f32(h); }

struct HcNormArgs { void* stack; void* norm; void* xn; int64_t Tb; float eps; float pad; };
struct HcLoInjArgs { void* down; void* lo_b; void* inj; int64_t Tb; int64_t Npad; int64_t Rr; int64_t has_inject; };
struct HcGateArgs { void* gate_raw; void* xn; void* mixed_out; int64_t Tb; };
struct HcWriteArgs { void* stack_in; void* y; void* inj; void* stack_out; int64_t Tb; };

inline bool launch_hc_norm(aclrtFuncHandle fn, aclrtStream st, void* stack, void* norm, void* xn,
                           int64_t Tb, float eps) {
  HcNormArgs a{stack, norm, xn, Tb, eps, 0.0f};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_hc_lo_inj(aclrtFuncHandle fn, aclrtStream st, void* down, void* lo_b, void* inj,
                             int64_t Tb, int64_t Npad, int64_t Rr, int64_t has_inject) {
  HcLoInjArgs a{down, lo_b, inj, Tb, Npad, Rr, has_inject};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_hc_gate(aclrtFuncHandle fn, aclrtStream st, void* gate_raw, void* xn,
                           void* mixed_out, int64_t Tb) {
  HcGateArgs a{gate_raw, xn, mixed_out, Tb};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_hc_write(aclrtFuncHandle fn, aclrtStream st, void* stack_in, void* y, void* inj,
                            void* stack_out, int64_t Tb) {
  HcWriteArgs a{stack_in, y, inj, stack_out, Tb};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
struct GdnConvPfArgs { void* x; void* w; void* state; void* out; int64_t steps; int64_t slot; int64_t x_stride; };
struct GdnConvAltArgs { void* x; void* w; void* state; void* slots; void* out; void* alt; int64_t G; int64_t steps; int64_t x_stride; int64_t max_slots; };
struct GdnSplitArgs { void* conv_out; void* q; void* k; void* v; int64_t R; };
struct GdnGateArgs { void* ba; void* dt_bias; void* ssm_a; void* gate_d; void* gate_beta; int64_t R; };
struct GdnOutNormArgs { void* o; void* ssm_norm; void* qkvz; void* out; int64_t R; int64_t Nqkv; int64_t z_off; float eps; float pad; };

inline bool launch_gdn_conv1d_prefill(aclrtFuncHandle fn, aclrtStream st, void* x, void* w,
                                      void* state, void* out, int64_t steps, int64_t slot,
                                      int64_t x_stride) {
  GdnConvPfArgs a{x, w, state, out, steps, slot, x_stride};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_gdn_conv1d_alt(aclrtFuncHandle fn, aclrtStream st, void* x, void* w,
                                  void* state, void* slots, void* out, void* alt,
                                  int64_t G, int64_t steps, int64_t x_stride, int64_t max_slots) {
  GdnConvAltArgs a{x, w, state, slots, out, alt, G, steps, x_stride, max_slots};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_gdn_split_l2norm(aclrtFuncHandle fn, aclrtStream st, void* conv_out,
                                    void* q, void* k, void* v, int64_t R) {
  GdnSplitArgs a{conv_out, q, k, v, R};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_gdn_gate_ba(aclrtFuncHandle fn, aclrtStream st, void* ba, void* dt_bias,
                               void* ssm_a, void* gate_d, void* gate_beta, int64_t R) {
  GdnGateArgs a{ba, dt_bias, ssm_a, gate_d, gate_beta, R};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_gdn_out_norm_z(aclrtFuncHandle fn, aclrtStream st, void* o, void* ssm_norm,
                                  void* qkvz, void* out, int64_t R, int64_t Nqkv,
                                  int64_t z_off, float eps) {
  GdnOutNormArgs a{o, ssm_norm, qkvz, out, R, Nqkv, z_off, eps, 0.0f};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
struct QsaQknArgs { void* qkv; void* qn; void* kn; void* cs; void* qr; void* kr; void* vo; int64_t R; float eps; float pad; };
struct QsaGateArgs { void* attn; void* qkv; void* out; int64_t R; };
struct MoeShSwiArgs { void* sgu; void* out; int64_t Tb; };
struct MoeCbArgs { void* dn; void* w; void* sd; void* sg; void* out; int64_t Tb; };
struct MoeCbIdxArgs { void* dn; void* ip; void* w; void* sd; void* sg; void* out; int64_t Tb; int64_t R_tot; };
struct QsaKvGatherArgs {
  void* k; void* ks; void* v; void* vs; void* slots;
  void* ok; void* ov; void* oks; void* ovs;
  int64_t G; int64_t Sm; int64_t max_seq; int64_t nslots; int64_t dequant;
};
struct GdnAltSnapArgs { void* state; void* slots; void* alt; int64_t G; int64_t max_slots; };

inline bool launch_qsa_qknorm_rope(aclrtFuncHandle fn, aclrtStream st, void* qkv, void* qn,
                                   void* kn, void* cs, void* qr, void* kr, void* vo,
                                   int64_t R, float eps) {
  QsaQknArgs a{qkv, qn, kn, cs, qr, kr, vo, R, eps, 0.0f};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_qsa_gate_mul(aclrtFuncHandle fn, aclrtStream st, void* attn, void* qkv,
                                void* out, int64_t R) {
  QsaGateArgs a{attn, qkv, out, R};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_moe_shared_swiglu(aclrtFuncHandle fn, aclrtStream st, void* sgu, void* out,
                                     int64_t Tb) {
  MoeShSwiArgs a{sgu, out, Tb};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_moe_weighted_combine(aclrtFuncHandle fn, aclrtStream st, void* dn, void* w,
                                        void* sd, void* sg, void* out, int64_t Tb) {
  MoeCbArgs a{dn, w, sd, sg, out, Tb};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_moe_weighted_combine_indexed(aclrtFuncHandle fn, aclrtStream st, void* dn,
                                                void* ip, void* w, void* sd, void* sg, void* out,
                                                int64_t Tb, int64_t R_tot) {
  MoeCbIdxArgs a{dn, ip, w, sd, sg, out, Tb, R_tot};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_qsa_kv_gather_i8(aclrtFuncHandle fn, aclrtStream st,
                                    void* k, void* ks, void* v, void* vs, void* slots,
                                    void* ok, void* ov, void* oks, void* ovs,
                                    int64_t G, int64_t Sm, int64_t max_seq, int64_t nslots,
                                    int64_t dequant) {
  QsaKvGatherArgs a{k, ks, v, vs, slots, ok, ov, oks, ovs, G, Sm, max_seq, nslots, dequant};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool launch_gdn_alt_snap(aclrtFuncHandle fn, aclrtStream st, void* state, void* slots,
                                void* alt, int64_t G, int64_t max_slots) {
  GdnAltSnapArgs a{state, slots, alt, G, max_slots};
  ++g_op_launches;
  return aclrtLaunchKernelWithHostArgs(fn, 8, st, nullptr, &a, sizeof(a), nullptr, 0) == ACL_SUCCESS;
}
inline bool qm_fused_env_enabled() {
  const char* e = std::getenv("PROTO_QM_FUSED");
  return !(e && e[0] == '0');
}
inline uint8_t* off16(void* p, int64_t elems) {
    return static_cast<uint8_t*>(p) + static_cast<size_t>(elems) * 2u;
}
inline const uint8_t* off16(const void* p, int64_t elems) {
    return static_cast<const uint8_t*>(p) + static_cast<size_t>(elems) * 2u;
}
inline uint8_t* off32(void* p, int64_t elems) {
    return static_cast<uint8_t*>(p) + static_cast<size_t>(elems) * 4u;
}
inline const uint8_t* off32(const void* p, int64_t elems) {
    return static_cast<const uint8_t*>(p) + static_cast<size_t>(elems) * 4u;
}
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Maximum speculative verify batch recorded per-token state checkpoints.
constexpr int kMaxCkpt = 8;
// Phase 5B: batched multi-token body rows (T=2 graph bucket).
constexpr int kBatchT = 2;
// Phase 6/7: maximum batch rows (slots <= 8; Phase 7 generic row batches up
// to 32 rows). Only scratch/staging capacities scale with this constant.
constexpr int kMaxBatch = 2048;
// Phase 7/11A: per-group rollback alt state (up to 8 groups x 2 snapshots for
// K=2 / steps=3 multi-slot verify).
constexpr int kAltGroups = 16;
constexpr int kAltMaxSnaps = 32;

// Row source descriptor for load-time packing: row `row` of tensor `t` (all
// zeros when t == nullptr); optional col_map selects K columns of the row.
struct RowSrc {
    const TensorView* t = nullptr;
    int64_t row = 0;
    const int32_t* col_map = nullptr;
};

// Reads one logical row of K floats (dequantized on demand, zero padded).
void read_row(const RowSrc& rs, int K, float* dst, std::vector<float>& tmp) {
    if (!rs.t) {
        std::memset(dst, 0, sizeof(float) * static_cast<size_t>(K));
        return;
    }
    const size_t cols = static_cast<size_t>(rs.t->info().cols());
    if (!rs.col_map && static_cast<int>(cols) == K) {
        rs.t->row_f32_into(rs.row, dst);
        return;
    }
    if (tmp.size() < cols) tmp.resize(cols);
    rs.t->row_f32_into(rs.row, tmp.data());
    if (rs.col_map) {
        for (int k = 0; k < K; ++k) dst[k] = tmp[static_cast<size_t>(rs.col_map[k])];
    } else {
        for (int k = 0; k < K; ++k)
            dst[k] = (k < static_cast<int>(cols)) ? tmp[static_cast<size_t>(k)] : 0.0f;
    }
}

// Packs W[N, K] (rows given by `rows`, N == rows.size()) into FP16 FRACTAL_NZ
// [N/16, K/16, 16, 16] (same layout as pack_fp16_nz_from_nk_f32).
void pack_fp16_nz_rows(const std::vector<RowSrc>& rows, int K, std::vector<uint16_t>& out) {
    const int N = static_cast<int>(rows.size());
    const int n16 = N / 16;
    const int k16 = K / 16;
    out.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> buf(static_cast<size_t>(16) * static_cast<size_t>(K));
        std::vector<float> tmp;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int nb = 0; nb < n16; ++nb) {
            for (int c = 0; c < 16; ++c) {
                read_row(rows[static_cast<size_t>(nb) * 16 + c], K,
                         buf.data() + static_cast<size_t>(c) * K, tmp);
            }
            for (int kb = 0; kb < k16; ++kb) {
                uint16_t* block =
                    out.data() + (static_cast<size_t>(nb) * k16 + kb) * 256;
                const int k0 = kb * 16;
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        block[r * 16 + c] =
                            f2h(buf[static_cast<size_t>(c) * K + k0 + r]);
                    }
                }
            }
        }
    }
}

// Packs W[N, K] into per-output-channel symmetric INT8 FRACTAL_NZ
// [K/32, N/16, 16, 32] plus FP32 scale[N] (same layout as
// pack_int8_nz_from_nk_f32).
void pack_int8_nz_rows(const std::vector<RowSrc>& rows, int K, std::vector<int8_t>& out,
                       std::vector<float>& scale) {
    const int N = static_cast<int>(rows.size());
    const int n16 = N / 16;
    const int k32 = K / 32;
    out.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0);
    scale.assign(static_cast<size_t>(N), 1.0f);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> buf(static_cast<size_t>(K));
        std::vector<float> tmp;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int n = 0; n < N; ++n) {
            read_row(rows[static_cast<size_t>(n)], K, buf.data(), tmp);
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float a = std::fabs(buf[static_cast<size_t>(k)]);
                if (a > amax) amax = a;
            }
            const float s = std::max(amax / 127.0f, 1e-8f);
            scale[static_cast<size_t>(n)] = s;
            const float inv = 1.0f / s;
            const int nb = n / 16;
            const int rn = n % 16;
            for (int kb = 0; kb < k32; ++kb) {
                int8_t* blk = out.data() +
                              (static_cast<size_t>(kb) * n16 + nb) * 512;
                int8_t* dst = blk + rn * 32;
                const int k0 = kb * 32;
                for (int ck = 0; ck < 32; ++ck) {
                    int q = static_cast<int>(std::lrintf(buf[k0 + ck] * inv));
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    dst[ck] = static_cast<int8_t>(q);
                }
            }
        }
    }
}

std::vector<float> load_flat(const TensorView& t) {
    const size_t rows = static_cast<size_t>(t.info().nrows());
    const size_t cols = static_cast<size_t>(t.info().cols());
    std::vector<float> out(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        t.row_f32_into(static_cast<int64_t>(r), out.data() + r * cols);
    }
    return out;
}

// Single-token n-gram hash rows (mirrors Qwen4Forward::ngram_rows_for with
// ids = {token} and the trailing context from prev_seq_ids).
std::vector<uint64_t> ngram_rows_one(const detail::NgramConstants& k, const Qwen4Config& c,
                                     int token, const std::vector<int>& prev_seq_ids) {
    const uint32_t order = k.order;
    const uint32_t hpo = k.heads_per_order;
    const uint32_t heads = k.heads();
    const int eos = static_cast<int>(c.ple_eos_token_id);
    std::vector<uint64_t> rows(heads, 0);
    std::vector<int32_t> prev(order - 1, eos);
    if (!prev_seq_ids.empty()) {
        // prev[0] is the MOST RECENT token (matches qwen4_ple.cpp's
        // prev[i] = prev_context[take - 1 - i]).
        const size_t take = std::min(prev_seq_ids.size(), prev.size());
        for (size_t i = 0; i < take; ++i) {
            prev[i] = prev_seq_ids[prev_seq_ids.size() - 1 - i];
        }
    }
    std::vector<int32_t> window(order, 0);
    window[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < order; ++s) {
        const int32_t p = prev[s - 1];
        window[s] = cut ? eos : p;
        cut = cut || (p == eos);
    }
    uint64_t mixed = static_cast<uint64_t>(window[0]) * k.multipliers[0];
    for (uint32_t ord = 2; ord <= order; ++ord) {
        mixed ^= static_cast<uint64_t>(window[ord - 1]) * k.multipliers[ord - 1];
        for (uint32_t slot = 0; slot < hpo; ++slot) {
            const uint32_t head = (ord - 2) * hpo + slot;
            rows[head] = mixed % k.head_vocab[head] + k.head_offset[head];
        }
    }
    return rows;
}

// --- device weight / state bundles -----------------------------------------

struct DevMatW {
    DevMem w;
    DevMem scale;
    int64_t N = 0;
    int64_t K = 0;
    bool w8a8 = false;
};

struct HcDevW {
    DevMatW down_inj;  // FP16-NZ: [272, 8192] (down 0..255, inject 256..259, pad)
                        // or [256, 8192] for the final output_hc_ mixer
    DevMatW up;         // FP16-NZ: [8192, 256]
    DevMem norm;        // fp16 [W]
};

struct GdnDevW {
    DevMatW qkvz;        // N=2*kd_l+2*vd_l, K=H  (W8A8 or FP16, natural local order)
    DevMatW ba;          // N=2*nv_l, K=H (FP16-NZ, [b_local | a_local])
    DevMatW sout;        // N=H, K=vd_l (FP16-NZ, stored-order column map folded in)
    DevMem conv_w;       // fp16 [C_conv_l, 4] physical
    DevMem ssm_norm;     // fp16 [dh]
    DevMem dt_bias;      // fp32 [nv_l] (natural local order)
    DevMem ssm_a;        // fp32 [nv_l] (natural local order)
};

struct QsaDevW {
    DevMatW qkv;         // N=2*qdim_l+2*kvdim_l, K=H ([q|gate|k|v] local)
    DevMatW o_proj;      // N=H, K=qdim_l (FP16-NZ)
    DevMem q_norm;       // fp16 [hd]
    DevMem k_norm;       // fp16 [hd]
};

struct PleDevW {
    DevMatW key;         // N=W, K=H (FP16-NZ)
    DevMatW value;       // N=H, K=H (FP16-NZ)
};

// Phase 3 device W4A8 MoE weights (per layer, per rank).
struct MoeDevW {
    DevMem codes_gu;     // int8 [E, N_gu, H/2]
    DevMem scale_gu;     // fp16 [E, N_gu, G_gu]
    DevMem offset_gu;    // fp16 [E, N_gu, G_gu]
    DevMem wsum_gu;      // fp16 [E, N_gu, G_gu]
    DevMem codes_dn;     // int8 [E, H, Wm_l/2]
    DevMem scale_dn;     // fp16 [E, H, G_dn]
    DevMem offset_dn;    // fp16 [E, H, G_dn]
    DevMem wsum_dn;      // fp16 [E, H, G_dn]
    DevMatW router;      // FP16-NZ [E, H]
    DevMatW sgin;        // FP16-NZ [16, H] (row0 = ffn_gate_inp_shexp, rest 0)
    DevMatW sgu;         // Phase 9: fused shared gate+up [2*SW_l, H] (W8A8-NZ or FP16-NZ)
    DevMatW sd;          // shared down [H, SW_l] (W8A8-NZ or FP16-NZ)
};

struct DbgStat {
    double mn = 1e30;
    double mx = -1e30;
    int nf = 0;
    void add_value(float v) {
        if (!std::isfinite(v)) {
            ++nf;
            return;
        }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
};

struct RankState {
    // geometry
    int rank = 0;
    int world = 1;
    int H = 0, S = 0, W = 8192, Rr = 256;
    int nk_l = 0, nv_l = 0, dh = 0, kd_l = 0, vd_l = 0, C_conv_l = 0, G_gdn = 0;
    int nq_l = 0, nkv_l = 0, hd_q = 0, qdim_l = 0, kvdim_l = 0, G_q = 8, qkv_rows = 0;
    int vocab_l = 0, vocab_off = 0;
    int max_seq = 0;
    int slots = 1;
    int text_layers = 0;
    int n_gdn = 0, n_qsa = 0, n_ple = 0;
    bool dense_w8a8 = false;
    bool ple_enabled = false;
    bool profile = false;
    bool err = false;

    // weights
    std::vector<HcDevW> hc_attn, hc_ffn;
    HcDevW output_hc;
    std::vector<GdnDevW> gdn;
    std::vector<QsaDevW> qsa;
    std::vector<PleDevW> ple;
    DevMatW head;

    // Phase 3 device W4A8 MoE
    bool moe_w4a8 = false;
    int moe_chunks = 1;
    int Wm_l = 0, SW_l = 0, N_gu = 0, G_gu = 0, G_dn = 0;
    int E_moe = 0, K_moe = 0, topk_moe = 0;
    std::vector<MoeDevW> moe;

    // small device constants / scalars
    DevMem ones_h;       // fp16 [H] ones
    DevMem gdn_l2_gamma; // fp16 [dh] 1/sqrt(dh)
    DevMem rstd_scratch; // fp32 [128]
    DevMem qx_int8;      // int8 [H]
    DevMem xs_f32;       // fp32 [8]
    DevMem conv_idx_i32; // int32 {0} (slot 0)
    DevMem gdn_seq_i32;  // int32 {1}
    DevMem gdn_sidx_i32; // int32 {0}
    DevMem gdn_seq2_i32; // int32 {2} (Phase 5B batched GDN)
    DevMem gdn_sidx2_i32; // int32 {0, 0}
    DevMem rope_mat;     // fp16 [kMaxBatch, hd_q, hd_q]
    DevMem rope_cs;      // fp16 [kMaxBatch, 64] compact cos/sin
    DevMem embed_stage;  // fixed staging fp16 [kMaxBatch, W] (H2D refreshed per step)
    DevMem attn_mask_dev; // fixed staging fp32 [min(kMaxBatch,64), G_q, max_seq]
    DevMem attn_mask_tail_dev; // lazy 2nd tile slot for >16K prefill (avoids 22x thrash)
    std::vector<float> attn_mask_tile_host; // lazy per-rank host tile when Sm > 16384
    int mask_tile_g[2] = {-1, -1};
    int mask_tile_s0[2] = {-1, -1};
    int mask_tile_scur[2] = {-1, -1};
    int mask_tile_sm[2] = {-1, -1};
    aclrtBinHandle tail_mask_bin = nullptr;
    aclrtFuncHandle tail_mask_fn = nullptr;
    bool tail_mask_tried = false;
    aclrtBinHandle hc_fused_bin = nullptr;
    aclrtFuncHandle hc_norm_fn = nullptr;
    aclrtFuncHandle hc_lo_fn = nullptr;
    aclrtFuncHandle hc_gate_fn = nullptr;
    aclrtFuncHandle hc_write_fn = nullptr;
    bool hc_fused_tried = false;
    bool hc_fused_ok = false;
    aclrtBinHandle gdn_fused_bin = nullptr;
    aclrtFuncHandle gdn_conv_pf_fn = nullptr;
    aclrtFuncHandle gdn_conv_alt_fn = nullptr;
    aclrtFuncHandle gdn_split_fn = nullptr;
    aclrtFuncHandle gdn_gate_fn = nullptr;
    aclrtFuncHandle gdn_out_fn = nullptr;
    aclrtFuncHandle gdn_out_tr_fn = nullptr;
    aclrtFuncHandle gdn_snap_fn = nullptr;
    bool gdn_fused_tried = false;
    bool gdn_fused_ok = false;
    aclrtBinHandle qm_fused_bin = nullptr;
    aclrtFuncHandle qsa_qkn_fn = nullptr;
    aclrtFuncHandle qsa_gate_fn = nullptr;
    aclrtFuncHandle moe_shswi_fn = nullptr;
    aclrtFuncHandle moe_cb_fn = nullptr;
    aclrtFuncHandle moe_cb_idx_fn = nullptr;
    aclrtFuncHandle qsa_kv_fn = nullptr;
    bool qm_fused_tried = false;
    bool qm_fused_ok = false;
    DevMem kv_idx_i32;    // fixed staging int32 [kMaxBatch, nkv_l, 3] {head, slot, pos}
    DevMem gconv_idx_slot_i32;  // staged int32 [kMaxBatch] slot per row (conv cache idx)
    DevMem gdn_sidx_slot_i32;   // staged int32 [kMaxBatch] slot per row (GDN state idx)
    DevMem gdn_seq_ones_i32;    // constant int32 [kMaxBatch] {1,...} actual seq lens
    DevMem gdn_seq_chunk_i32;   // constant int32 [kMaxBatch+1, kMaxBatch] row k={k,...} (row 0=zeros)
    DevMem gdn_sidx_chunk_i32;  // staged int32 [2, kMaxBatch] slot idx for cs_max & rem chunks
    DevMem zero_pad;            // zero-filled scratch (>= largest per-slot state slice)

    // Phase 7 generic row-batch scratch (slot-major rows r = g*S + t):
    // fixed-address dynamic-slot KV gather targets, PLE history gather/scatter
    // blocks and per-step GDN compaction buffers.
    DevMem row_kv_k, row_kv_v;  // fp16 [nkv_l*slots, max_seq*hd_q] gathered KV
    DevMem row_kv_i8_tmp;       // int8 [nkv_l*slots, max_seq*hd_q] when kv_i8
    DevMem row_kv_s_tmp;        // fp16 [nkv_l*slots, max_seq] when kv_i8 (K scale)
    DevMem row_kv_vs_tmp;       // fp16 [nkv_l*slots, max_seq] when kv_i8 (V scale for read-side scaling)
    DevMem kv_q_i8_tmp;         // int8 [kMaxBatch*nkv_l, hd_q] when kv_i8
    DevMem kv_s_f32_tmp;        // fp32 [kMaxBatch*nkv_l] when kv_i8
    DevMem kv_s_f16_tmp;        // fp16 [kMaxBatch*nkv_l] when kv_i8
    bool kv_i8 = false;         // true when --kv-dtype int8 (device-side INT8 KV cache)
    DevMem* cur_kv_ks = nullptr;
    DevMem* cur_kv_vs = nullptr;
    std::vector<DevMem> kv_ks, kv_vs;  // per QSA layer when kv_i8: fp16 [nkv_l, slots, max_seq]
    DevMem mtp_kv_ks, mtp_kv_vs;       // when kv_i8 && mtp: fp16 [nkv_l, slots, max_seq]
    DevMem kv_gather_idx_i32;   // staged int32 [nkv_l*G] {lkh*slots + slot_g}
    DevMem kv_gather_idx_win_i32;  // Phase 9B: staged int32 [nkv_l*G*Sm_eff] windowed KV gather
    DevMem row_ple_hist;        // fp32 [G*hist_len, W] gathered PLE history
    DevMem ple_hist_idx_i32;    // staged int32 [G*hist_len] {slot_g*hist_len+r}
    DevMem gdn_step_q, gdn_step_k, gdn_step_v, gdn_step_beta, gdn_step_out;
    DevMem gdn_step_g;
    // Phase 7 Core-2: per-step conv compaction buffers (alt/verify mode),
    // staged group slot ids (used by alt gathers) and pair-4 ACLGraph handle.
    DevMem gdn_step_conv_in, gdn_step_conv_out;
    DevMem group_slots_i32;     // staged int32 [G] slot ids for alt gathers

    // persistent sequence state
    DevMem stack_buf[2];
    int stack_cur = 0;
    std::vector<DevMem> kv_k, kv_v;       // per QSA layer: fp16 [nkv_l, slots, max_seq, hd]
    std::vector<DevMem> gconv_state;      // per GDN layer: fp16 [slots, 4, C_conv_l]
    std::vector<DevMem> gdn_state;        // per GDN layer: fp16 [slots, nv_l, dh, dh]
    // Phase 5B/7: rollback state after the first verify token (keep=1): the
    // batched bodies copy post-token-0 conv/GDN state and PLE history here so
    // rollback is a cheap restore without a replay. Core-1 T=2 uses group 0
    // only (offset 0); Core-2 pair verify stores kAltGroups groups packed
    // contiguously ([group, ...]) via device-side dynamic gathers.
    std::vector<DevMem> alt_gconv, alt_gdn;
    DevMem alt_ple_hist;
    std::vector<float> ple_hist;          // host [slots, hist_len, W] (CPU PLE path)

    // scratch device buffers
    DevMem xn_unit, xn, hc_down_out, lo_a, lo_b, hc_gate_raw, hc_gate, hc_prod,
        hc_mixed, hc_delta, inject_buf, final_h, moe_y_dev;
    DevMem gdn_qkvz_out, gdn_ba_out, gdn_conv_out, gdn_l2q, gdn_l2k, gdn_rn,
        gdn_zsig, gdn_gs, gdn_o_out;
    // Phase 5B batched GDN scratch: contiguous [T, C] conv input and per-token
    // compact q/k/v/z rows ([T, kd_l]/[T, vd_l]).
    DevMem gdn_conv_in, gdn_bq, gdn_bk, gdn_bv, gdn_bz;
    // Chunked WY GDN Cube prefill scratch (lazily allocated when PROTO_GDN_WY_PREFILL=1)
    DevMem gdn_wy_qk, gdn_wy_kk, gdn_wy_wk, gdn_wy_uk, gdn_wy_gk;
    DevMem gdn_wy_h, gdn_wy_vnew, gdn_wy_o, gdn_wy_s0, gdn_wy_sf, gdn_wy_st16;
    DevMem gdn_wy_tq, gdn_wy_tk, gdn_wy_tv, gdn_wy_tg, gdn_wy_tb;
    bool gdn_wy_tail_ready = false;
    int gdn_wy_cap_t = 0;
    int wy_slots[16] = {0};
    DevMem gate_a_f32, gate_b_f32, gate_c_f32, gate_d_f32, gate_beta_f16;
    DevMem y_send, y_recv;
    DevMem qkv_out, q_norm_b, q_rope_b, k_norm_b, k_rope_b;
    // Phase 7b: compact q/k projection slices for batched RMSNorm (rows=R*nk).
    DevMem q_norm_in, k_norm_in;  // fp16 [BT*qdim_l], [BT*kvdim_l]
    DevMem v_scatter_b;           // fp16 [BT*kvdim_l] compact V rows for batched scatter
    DevMem scores_f16, scores_s, scores_f32, scores_masked_f32, probs_f32, probs_f16;
    DevMem attn_b, qsa_gate_sig, attn_gated;
    DevMem ple_emb_dev, ple_key_out, ple_value_out, ple_delta_dev;
    DevMem logits_local;
    // Phase 8-B: per-rank device topk(k=2) scratch for argmax fast path.
    DevMem logits_topk_val;  // fp16 [kMaxBatch*2]
    DevMem logits_topk_idx;  // int64 [kMaxBatch*2]
    bool argmax_call_ok = false;
    bool argmax_full_copied = false;
    // Phase 4 device PLE (fp32 math, fixed-address buffers)
    DevMem ple_d_norm_key, ple_d_norm_query, ple_d_norm_conv;
    DevMem ple_d_w0, ple_d_w1, ple_d_w2, ple_d_w3;
    DevMem ple_d_hist;         // fp32 [9, W]
    DevMem ple_d_hist_shift;   // fp32 [8, W] fixed copy scratch
    DevMem ple_d_stack_f32, ple_d_key_f32, ple_d_kp_f32, ple_d_qn_f32,
        ple_d_G_f32, ple_d_N_f32, ple_d_tmp_f32, ple_d_tmp2_f32,
        ple_d_acc0_f32, ple_d_acc1_f32;
    DevMem ple_d_val_f32;      // fp32 [H]
    DevMem ple_d_delta_f16;    // fp16 [W]
    DevMem ple_d_s0_f32, ple_d_s1_f32, ple_d_s2_f32, ple_d_s3_f32; // fp32 [4]
    DevMem ple_d_ones4_f32, ple_d_eps4_f32; // fp32 [S]

    // Phase 3 W4A8 MoE scratch
    DevMem moe_router_f16, moe_router_f32, moe_probs_f32, moe_topk_vals_f32;
    DevMem moe_topk_idx_i64, moe_topk_idx_i32, moe_sum_f32, moe_w_f32;
    DevMem moe_x_low, moe_x_high, moe_x_scale, moe_x_sum;
    DevMem moe_gx_low, moe_gx_high, moe_gx_scale, moe_gx_sum;
    DevMem moe_sorted_tok_i32, moe_inv_perm_i32, moe_group_ends_i64;
    DevMem moe_gu_out, moe_d_low, moe_d_high, moe_d_scale, moe_d_sum;
    DevMem moe_down_out_f16, moe_routed_f32, moe_weighted_f32,
        moe_routed_sum_f32, moe_routed_sum_f16;
    DevMem moe_sgu_out, moe_sg_silu, moe_sh_act, moe_sd_out;
    DevMem moe_sgin_f16, moe_sgin_f32, moe_sgin_sig_f32, moe_sgin_sig_f16,
        moe_shared_scaled, moe_chunk_a, moe_chunk_b;

    // host scratch (per rank; accessed on rank thread inside run_all or on the
    // main thread only while rank workers are idle)
    std::vector<uint16_t> host_mixed_h;   // [H]
    std::vector<uint16_t> host_logits_h;  // [vocab_l]
    std::vector<uint16_t> host_logits_topk_val;  // [kMaxBatch*2]
    std::vector<int64_t> host_logits_topk_idx;   // [kMaxBatch*2]
    std::vector<uint16_t> host_stack_h;   // [W]
    std::vector<uint16_t> host_ple_stack_h, host_ple_key_h, host_ple_val_h,
        host_ple_delta_h;
    std::vector<float> ple_stack_f, ple_key_f, ple_val_f, ple_delta_f;
    std::vector<float> ple_kp, ple_qn, ple_G, ple_N;
    // Phase 14: host scratch for grouped W4A8 MoE prefill counting-sort
    std::vector<int32_t> host_moe_topk_idx;
    std::vector<int32_t> host_moe_sorted_tok;
    std::vector<int32_t> host_moe_inv_perm;
    std::vector<int64_t> host_moe_group_ends;
    std::vector<int32_t> host_moe_counts;
    std::vector<int32_t> host_moe_cursor;

    // Phase 4 ACLGraph / state snapshot
    std::vector<DevMem> gconv_snap, gdn_snap;
    DevMem ple_hist_snap;

    // Phase 5A per-token state checkpoints (verify rollback)
    std::vector<std::vector<DevMem>> ckpt_gconv, ckpt_gdn;
    std::vector<DevMem> ckpt_ple;

    // Phase 5A MTP (blk.40.nextn) weights + device state/scratch
    bool mtp = false;
    DevMatW mtp_fc_emb;     // FP16-NZ [H, H] eh_proj cols 0..H-1
    DevMatW mtp_fc_hid;     // FP16-NZ [H, H] eh_proj cols H..2H-1
    DevMem mtp_enorm;       // fp16 [H]
    DevMem mtp_hnorm;       // fp32 [W]
    HcDevW mtp_hc_attn, mtp_hc_ffn, mtp_hc_head;
    QsaDevW mtp_qsa;
    DevMem mtp_kv_k, mtp_kv_v;  // fp16 [nkv_l, slots, max_seq, hd_q]
    // Phase 7 Core-3: MTP scratch buffers are sized for kMaxBatch rows so the
    // legacy single-row path (row 0) and batched mtp_cells_batch share them.
    DevMem mtp_multi_stage;    // fp16 [kMaxBatch, W] staged multi_hidden rows
    DevMem mtp_emb_stage;      // fp16 [kMaxBatch, H] staged token embedding rows
    DevMem mtp_head_stage;     // fp16 [H] staged head_logits input (legacy)
    DevMem mtp_en;             // fp16 [kMaxBatch, H]
    DevMem mtp_eproj;          // fp16 [kMaxBatch, H]
    DevMem mtp_hproj;          // fp16 [kMaxBatch, W]
    DevMem mtp_hn;             // fp16 [kMaxBatch, W]
    DevMem mtp_x_f32;          // fp32 [kMaxBatch, W]
    DevMem mtp_tmp_f32;        // fp32 [kMaxBatch, W]
    DevMem mtp_s[4];           // fp32 [kMaxBatch] per-row scalars
    DevMem mtp_eps1, mtp_ones1;  // fp32 [1] (legacy single-row scalars)
    DevMem mtp_eps_g, mtp_ones_g;  // fp32 [kMaxBatch] per-row eps / ones
    DevMem mtp_hnorm_batch;    // fp32 [kMaxBatch, W] tiled hnorm gamma
    DevMem mtp_stack[2];       // fp16 [kMaxBatch, W]
    DevMem mtp_sample;         // fp16 [kMaxBatch, H]
    std::vector<uint16_t> host_mtp_sample_h;  // [kMaxBatch * H]
    std::vector<uint16_t> host_mtp_multi_h;   // [kMaxBatch * W]
    double prof[40] = {0};
    double prof_ops[40] = {0};
    uint64_t prof_op_snap = 0;
    uint64_t prof_op_start = 0;
    // Declared last so the graphs are destroyed before any device buffer when
    // the RankState is reset/destroyed on the owning rank thread.
    AclGraphHandle graph;
    bool graph_valid = false;
    uint64_t captured_ops = 0;
    AclGraphHandle graph2;      // Phase 5B T=2 batched bucket
    bool graph2_valid = false;
    int graph2_T = 0;
    bool graph2_has_topk = false;
    uint64_t captured_ops2 = 0;
    AclGraphHandle graphB;      // Phase 6 multi-slot batch bucket (rows = slots 0..Wb-1)
    bool graphB_valid = false;
    uint64_t captured_opsB = 0;
    // Phase 7/10: dynamic-slot pair-G verify graph (PROTO_PAIR_GRAPH=1,
    // G in {2, 4, 8} x 2 tokens; lazily re-captured if G changes to stay within
    // the 310P 2-graph hardware limit).
    AclGraphHandle graphP;
    bool graphP_valid = false;
    bool graphP_has_topk = false;
    int graphP_G = 0;
    int graphP_steps = 0;
    uint64_t captured_opsP = 0;
    int graphP_stack_cur = 0;  // final multi-stack buffer index of the captured body
    // Phase 12A: dynamic-slot MTP draft ACLGraph (PROTO_MTP_GRAPH=1).
    // Shares the 310P 2-graph hardware limit with the active verify graph
    // (graph2 for c=1 or graphP for c>=2, mutually exclusive).
    AclGraphHandle graphM;
    bool graphM_valid = false;
    int graphM_G = 0;
    int graphM_Sm = 0;
    uint64_t captured_opsM = 0;
    // snapshot buffers for batch-graph capture (slots x state full copy; only
    // allocated when a multi-slot batch bucket is configured).
    std::vector<DevMem> full_gconv_snap, full_gdn_snap;
    DevMem full_ple_snap;
};

}  // namespace

// ===========================================================================
// Impl
// ===========================================================================

struct DeviceQwen4Executor::Impl {
    Qwen4Weights* weights = nullptr;
    Qwen4Config cfg;
    DeviceQwen4Options opts;
    Tp2Context tp;
    int world = 0;
    bool ok_flag = false;
    bool profile = false;
    std::atomic<bool> argmax_dev_disabled{false};
    bool cleanup_done = false;

    // full-model geometry
    int H = 0, S = 0, W = 0, Rr = 0;
    int nk = 0, nv = 0, dh = 0, G_gdn = 0, kd = 0, vd = 0;
    int nq = 0, nkv = 0, hd_q = 0, G_q = 0, qdim = 0, kvdim = 0;
    int rope_dim = 0;
    int text_layers = 0, n_gdn = 0, n_qsa = 0;
    int vocab_total = 0;
    int max_seq = 4096;
    int slots = 1;
    int batch_bucket = 0;  // multi-slot batch graph width (0 = none)
    bool has_bucket1 = true;
    bool has_bucket2 = true;
    // Phase 7 Core-2: PROTO_PAIR_GRAPH=1 reuses the batch bucket (=8) as the
    // pair-4 dynamic-slot verify graph (4 groups x 2 tokens); plain batch graph
    // is then disabled (step_batch runs eager _B).
    bool pair_graph = false;
    bool topk_in_graph = true;  // Phase 9: capture op_topk_last(k=2) inside graph2/graphP
    bool ple_vec = true;        // Phase 9B: vectorized PLE rows (PROTO_PLE_VEC=0|1)
    bool mtp_graph = true;      // Phase 12A: MTP draft ACLGraph (PROTO_MTP_GRAPH=0|1)
    int pair_kv_window = 1024;  // Phase 9B: QSA KV window for graphP (PROTO_PAIR_KV_WINDOW; 0=max_seq)
    double rms_eps = 1e-6;
    int eos_token = 0;
    bool moe_w4a8 = true;
    bool aclgraph = true;
    bool graph_active = false;
    int moe_Wm = 0, moe_SW = 0, moe_topk = 0;
    int moe_chunks = 1;
    int nkv_local = 0;

    std::vector<int> layer_gdn_idx, layer_qsa_idx, layer_ple_idx;
    std::vector<int> ple_layer_ids;
    bool ple_enabled = false;
    int ple_layer_id = -1;
    int ple_heads = 0;
    int ple_width = 0;
    int ple_taps = 0;
    int ple_dilation = 0;
    int ple_hist_len = 0;
    detail::NgramConstants ngram;
    std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w;

    // shared host staging (written on main thread before run_all)
    std::vector<uint16_t> embed_host;    // [W]
    std::vector<uint16_t> rope_host;     // [kMaxBatch, hd_q * hd_q]
    std::vector<uint16_t> rope_cs_host;  // [kMaxBatch, 64]
    std::vector<uint16_t> rope_cos_tbl;  // Phase 9B: [max_seq * (rope_dim/2)] fp16 cos
    std::vector<uint16_t> rope_sin_tbl;  // Phase 9B: [max_seq * (rope_dim/2)] fp16 sin
    std::vector<uint16_t> rope_nsin_tbl; // Phase 9B: [max_seq * (rope_dim/2)] fp16 -sin
    std::vector<uint16_t> ple_emb_host;  // [H]
    std::vector<float> attn_mask_host;   // [min(kMaxBatch,64), G_q, max_seq] fp32
    std::vector<int> rows_pos_host;      // current forward_rows positions (for tiled >16K mask)
    std::vector<int32_t> kv_idx_host;    // [nkv_local, 2] {head, pos}
    // Phase 5A MTP
    bool mtp_enabled = false;
    bool t2_batch = true;   // Phase 5B: route T=2 forward through batched body
    bool t2_graph = true;   // Phase 5B: capture the T=2 graph bucket
    bool ckpt_from_batch = false;  // last record_checkpoints came from T=2 batch
    std::vector<uint16_t> mtp_multi_host;  // [W] fp16 staged multi_hidden
    std::vector<uint16_t> mtp_emb_host;    // [H] fp16 staged embedding
    std::vector<uint16_t> mtp_head_host;   // [H] fp16 staged head input
    int ckpt_T = 0;
    std::vector<std::vector<float>> host_ple_ckpt;  // [kMaxCkpt][hist_len*W]
    // CPU MoE scratch
    std::vector<float> moe_x_f32, moe_y_f32;
    std::vector<uint16_t> moe_y_f16;
    std::vector<float> moe_logits, moe_hbuf, moe_sh, moe_w;
    std::vector<int> moe_idx;
    std::vector<float> tmp_row_f32;

    std::unique_ptr<RankState> ranks[2];
    // Phase 6: per-slot host sequence bookkeeping (slot 0 is the legacy seq).
    std::vector<int> slot_seq_len;
    std::vector<std::vector<int>> slot_seq_ids;
    // Multimodal embedding overrides per slot: flat [N * H] FP32 plus sorted
    // position -> row index map (empty for text-only requests).
    std::vector<std::vector<float>> slot_embed_ov_data;
    std::vector<std::vector<std::pair<int, int>>> slot_embed_ov_map;
    std::vector<int32_t> gconv_idx_host, gdn_sidx_host;  // [kMaxBatch]
    std::vector<int32_t> gdn_sidx_chunk_host;            // [2 * kMaxBatch]
    // Phase 7 generic row-batch staging.
    std::vector<int32_t> kv_gather_idx_host;  // [nkv_local * slots]
    std::vector<int32_t> kv_gather_idx_win_host;  // [nkv_local * slots * max_seq]
    std::vector<int32_t> ple_hist_idx_host;   // [slots * hist_len]
    std::vector<int32_t> group_slots_host;    // [kMaxBatch] staged group slots
    // Phase 7 Core-2: last verify_pairs_step record (for rollback_verify_keep).
    bool last_verify_valid = false;
    int last_verify_G = 0;
    int last_verify_steps = 0;
    std::vector<int> last_verify_slots;
    std::vector<int> last_verify_pos0;
    DeviceQwen4Executor::StageProfile last_prof;

    // optional per-layer diagnostic stats (PROTO_DEV_DEBUG=1, rank 0)
    bool debug_stats = false;
    std::vector<uint16_t> dbg_host;
    std::vector<DbgStat> d_attn_mixed, d_attn_inject, d_mixer_y, d_stack_attn,
        d_ffn_mixed, d_moe_y, d_stack_moe;
    DbgStat d_final;

    // ---------------------------------------------------------------- setup
    Impl(Qwen4Weights& w, const DeviceQwen4Options& o)
        : weights(&w), cfg(w.config()), opts(o) {
        try {
#ifdef _OPENMP
            if (std::getenv("OMP_NUM_THREADS") == nullptr && omp_get_max_threads() > 16) {
                omp_set_num_threads(16);
            } else if (const char* n = std::getenv("OMP_NUM_THREADS")) {
                if (*n) {
                    const int t = std::atoi(n);
                    if (t > 0) omp_set_num_threads(t);
                }
            }
#endif
            if (const char* e = std::getenv("PROTO_DEVICE_PROFILE")) {
                profile = !(e[0] == '0' && e[1] == '\0');
            }
            if (const char* e = std::getenv("PROTO_DEV_DEBUG")) {
                debug_stats = !(e[0] == '0' && e[1] == '\0');
            }
            max_seq = opts.max_seq_len > 0 ? opts.max_seq_len : 4096;
            slots = opts.slots;
            if (slots < 1 || slots > kMaxSlots) {
                throw std::runtime_error("qwen4_device: Options::slots must be 1.." +
                                         std::to_string(kMaxSlots));
            }
            moe_w4a8 = opts.moe_w4a8;
            aclgraph = opts.aclgraph;
            bool want_pair_graph = false;
            if (const char* e = std::getenv("PROTO_PAIR_GRAPH")) {
                want_pair_graph = !(e[0] == '0' && e[1] == '\0');
            }
            if (const char* e = std::getenv("PROTO_TOPK_IN_GRAPH")) {
                topk_in_graph = !(e[0] == '0' && e[1] == '\0');
            }
            if (const char* e = std::getenv("PROTO_PLE_VEC")) {
                ple_vec = !(e[0] == '0' && e[1] == '\0');
            }
            if (const char* e = std::getenv("PROTO_MTP_GRAPH")) {
                mtp_graph = !(e[0] == '0' && e[1] == '\0');
            }
            if (const char* e = std::getenv("PROTO_PAIR_KV_WINDOW")) {
                const int v = std::atoi(e);
                pair_kv_window = (v >= 0) ? v : 1024;
            }
            const char* gs = std::getenv("PROTO_GRAPH_SIZES");
            {
                // Graph buckets: default legacy "1,2". Values 1/2 are the
                // single-slot T=1 token and T=2 verify graphs; any value N>=3
                // selects a multi-slot batch graph of width N (rows map to
                // physical slots 0..N-1). At most 2 graphs per process (310P).
                // PROTO_PAIR_GRAPH=1 reuses batch bucket 8 as the pair-4
                // (4 groups x 2 tokens) dynamic-slot verify graph and disables
                // the plain batch graph on that bucket.
                if (gs && *gs) {
                    has_bucket1 = false;
                    has_bucket2 = false;
                    batch_bucket = 0;
                    const std::string str(gs);
                    size_t pos = 0;
                    bool any_valid = false;
                    while (pos <= str.size()) {
                        const size_t comma = str.find(',', pos);
                        const std::string tok =
                            str.substr(pos, comma == std::string::npos ? std::string::npos
                                                                       : comma - pos);
                        if (!tok.empty()) {
                            const int v = std::atoi(tok.c_str());
                            if (v == 1) { has_bucket1 = true; any_valid = true; }
                            else if (v == 2) { has_bucket2 = true; any_valid = true; }
                            else if (v >= 3 && v <= kMaxSlots) {
                                batch_bucket = v;
                                any_valid = true;
                            } else {
                                LOG_WARN("qwen4_device: ignoring invalid PROTO_GRAPH_SIZES value " +
                                         tok);
                            }
                        }
                        if (comma == std::string::npos) break;
                        pos = comma + 1;
                    }
                    if (!any_valid) {
                        has_bucket1 = true;
                        has_bucket2 = true;
                    }
                    if (batch_bucket > slots) {
                        if (want_pair_graph && batch_bucket == 8 && slots >= 2) {
                            // pair-G needs at least 2 distinct slots
                        } else {
                            LOG_WARN("qwen4_device: batch graph width " +
                                     std::to_string(batch_bucket) +
                                     " > slots; disabling batch graph");
                            batch_bucket = 0;
                        }
                    }
                    const int ngraph = (has_bucket1 ? 1 : 0) + (has_bucket2 ? 1 : 0) +
                                       (batch_bucket > 0 ? 1 : 0);
                    if (ngraph > 2) {
                        throw std::runtime_error(
                            "qwen4_device: PROTO_GRAPH_SIZES selects more than 2 graph "
                            "buckets (310P limit)");
                    }
                }
            }
            if (want_pair_graph) {
                if (batch_bucket == 8 && slots >= 2) {
                    pair_graph = true;
                    LOG_INFO("qwen4_device: PROTO_PAIR_GRAPH=1 -> pair-G (G=2/4/8) dynamic-slot "
                             "verify graph on bucket 8 (plain batch graph disabled)");
                } else {
                    LOG_WARN("qwen4_device: PROTO_PAIR_GRAPH=1 requires PROTO_GRAPH_SIZES "
                             "batch bucket 8 and slots>=2; pair graph disabled (eager "
                             "pair path)");
                }
            }
            if (gs && *gs) {
                LOG_INFO(std::string("qwen4_device: PROTO_GRAPH_SIZES='") + gs +
                         "' -> buckets" + (has_bucket1 ? " 1" : "") +
                         (has_bucket2 ? " 2" : "") +
                         (batch_bucket > 0 ? " " + std::to_string(batch_bucket) : "") +
                         (pair_graph ? " (pair-4)" : ""));
            }
            if (const char* e = std::getenv("PROTO_T2_BATCH")) {
                t2_batch = !(e[0] == '0' && e[1] == '\0');
            }
            if (const char* e = std::getenv("PROTO_T2_GRAPH")) {
                t2_graph = !(e[0] == '0' && e[1] == '\0');
            }
            graph_active = aclgraph && moe_w4a8 && !profile && !debug_stats;
            slot_seq_len.assign(static_cast<size_t>(slots), 0);
            slot_seq_ids.assign(static_cast<size_t>(slots), {});
            slot_embed_ov_data.assign(static_cast<size_t>(slots), {});
            slot_embed_ov_map.assign(static_cast<size_t>(slots), {});
            gconv_idx_host.assign(static_cast<size_t>(kMaxBatch), 0);
            gdn_sidx_host.assign(static_cast<size_t>(kMaxBatch), 0);
            gdn_sidx_chunk_host.assign(static_cast<size_t>(2 * kMaxBatch), 0);
            group_slots_host.assign(static_cast<size_t>(kMaxBatch), 0);
            setup_geometry();
            detect_mtp();
            if (debug_stats) {
                const size_t n = static_cast<size_t>(text_layers);
                d_attn_mixed.assign(n, DbgStat());
                d_attn_inject.assign(n, DbgStat());
                d_mixer_y.assign(n, DbgStat());
                d_stack_attn.assign(n, DbgStat());
                d_ffn_mixed.assign(n, DbgStat());
                d_moe_y.assign(n, DbgStat());
                d_stack_moe.assign(n, DbgStat());
                dbg_host.assign(static_cast<size_t>(W) + 64, 0);
            }
            build_host_constants();

            {
                const aclError aerr = aclInit(nullptr);
                if (aerr != ACL_SUCCESS && aerr != ACL_ERROR_REPEAT_INITIALIZE) {
                    throw std::runtime_error("aclInit failed: " + std::to_string(aerr));
                }
            }
            const double t_build0 = now_ms();
            if (!tp.init(opts.tp, 512u << 20)) {
                throw std::runtime_error("Tp2Context::init failed");
            }
            world = tp.world_size();
            if (world < 1 || world > 2) {
                throw std::runtime_error("unsupported world_size " + std::to_string(world));
            }
            nkv_local = nkv / world;
            if (nkv_local <= 0) throw std::runtime_error("invalid local nkv heads");
            const size_t mask_tile_rows = std::min<size_t>(static_cast<size_t>(kMaxBatch), 64u);
            attn_mask_host.assign(mask_tile_rows * static_cast<size_t>(G_q) *
                                      static_cast<size_t>(max_seq),
                                  0.0f);
            kv_idx_host.assign(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(nkv_local) *
                                   3u,
                               0);
            kv_gather_idx_host.assign(
                static_cast<size_t>(nkv_local) * static_cast<size_t>(slots), 0);
            kv_gather_idx_win_host.assign(static_cast<size_t>(nkv_local) *
                                              static_cast<size_t>(slots) *
                                              static_cast<size_t>(max_seq),
                                          0);
            ple_hist_idx_host.assign(
                static_cast<size_t>(slots) *
                    static_cast<size_t>(ple_enabled ? ple_hist_len : 1),
                0);
            if ((nk % world) || (nv % world) || (nq % world) || (nkv % world) ||
                (vocab_total % world)) {
                throw std::runtime_error("model dimensions not divisible by TP=" +
                                         std::to_string(world));
            }
            if (moe_w4a8) {
                // The 310P W4A8 Cube routed op is only numerically correct for the
                // validated tile shapes N_gu=512 (gate+up 256+256), N_down=2048,
                // K_down=256 (see probe: N=1024/K=2048 and N=2048/K=512 lose the
                // group offset correction).  Always split the intermediate dim
                // into two 256-wide slices: TP=2 puts one slice per rank (HCCL
                // sums them), TP=1 computes both slices sequentially on rank 0.
                moe_chunks = (world == 1) ? 2 : 1;
                const int total_slices = world * moe_chunks;
                const int Wm_l = (total_slices > 0) ? (moe_Wm / total_slices) : 0;
                const int SW_l = (total_slices > 0) ? (moe_SW / total_slices) : 0;
                const int N_gu = 2 * Wm_l;
                const int E = static_cast<int>(cfg.num_experts);
                if (cfg.num_experts == 0 || (moe_Wm % total_slices) ||
                    (moe_SW % total_slices) || (Wm_l != 256) || (N_gu % 128) ||
                    (H % 128) || (SW_l % 16) || (E % 16) || (moe_topk > 128)) {
                    throw std::runtime_error(
                        "qwen4_device: W4A8 MoE dimension constraints not met for TP=" +
                        std::to_string(world));
                }
            }
            std::mutex emu;
            std::string emsg;
            tp.run_all([&](int r) {
                try {
                    build_rank(r);
                    tp.workspace(r).freeze();
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> g(emu);
                    if (emsg.empty()) emsg = e.what();
                } catch (...) {
                    std::lock_guard<std::mutex> g(emu);
                    if (emsg.empty()) emsg = "unknown error";
                }
            });
            if (!emsg.empty()) {
                throw std::runtime_error("device weight build failed: " + emsg);
            }
            if (ranks[0] && ranks[0]->err) {
                throw std::runtime_error("device build reported op failure");
            }
            const double t_build1 = now_ms();
            LOG_INFO(std::string("qwen4_device: ready tp=") + std::to_string(world) +
                     " dense_w8a8=" + (opts.dense_w8a8 ? "1" : "0") +
                     " moe_w4a8=" + (moe_w4a8 ? "1" : "0") +
                     " aclgraph=" + (graph_active ? "1" : "0") +
                     " slots=" + std::to_string(slots) +
                     (batch_bucket > 0 ? " batch_graph=" + std::to_string(batch_bucket) : "") +
                     (pair_graph ? " pair_graph=1" : "") +
                     " H=" + std::to_string(H) + " S=" + std::to_string(S) +
                     " nk_l=" + std::to_string(nk / world) + " nv_l=" + std::to_string(nv / world) +
                     " nq_l=" + std::to_string(nq / world) + " nkv_l=" + std::to_string(nkv / world) +
                     " vocab_l=" + std::to_string(vocab_total / world) +
                     " ple=" + (ple_enabled ? std::to_string(ple_layer_id) : std::string("off")) +
                     " mtp=" + (mtp_enabled ? std::string("1") : std::string("0")) +
                     " build_ms=" + std::to_string(static_cast<long long>(t_build1 - t_build0)));
            ok_flag = true;
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Impl() { cleanup(); }

    void cleanup() {
        if (cleanup_done) return;
        cleanup_done = true;
        if (tp.ready()) {
            tp.run_all([&](int r) {
                if (r < 2) ranks[r].reset();
            });
            tp.shutdown();
        }
        ranks[0].reset();
        ranks[1].reset();
    }

    void setup_geometry() {
        H = static_cast<int>(cfg.hidden_size);
        S = static_cast<int>(cfg.hc_count);
        W = S * H;
        Rr = static_cast<int>(cfg.hc_lowrank);
        nk = static_cast<int>(cfg.linear_num_key_heads);
        nv = static_cast<int>(cfg.linear_num_value_heads);
        dh = static_cast<int>(cfg.linear_key_head_dim);
        G_gdn = nv / nk;
        kd = nk * dh;
        vd = nv * dh;
        nq = static_cast<int>(cfg.num_attention_heads);
        nkv = static_cast<int>(cfg.num_key_value_heads);
        moe_Wm = static_cast<int>(cfg.moe_intermediate_size);
        moe_SW = static_cast<int>(cfg.shared_expert_intermediate_size);
        moe_topk = static_cast<int>(cfg.num_experts_per_tok);
        hd_q = static_cast<int>(cfg.head_dim);
        G_q = nq / nkv;
        qdim = nq * hd_q;
        kvdim = nkv * hd_q;
        rope_dim = cfg.rope_dim > 0 ? static_cast<int>(cfg.rope_dim) : hd_q / 4;
        text_layers = static_cast<int>(cfg.text_layers);
        vocab_total = static_cast<int>(cfg.vocab_size);
        rms_eps = cfg.rms_norm_eps;
        eos_token = static_cast<int>(cfg.ple_eos_token_id);
        if (S != 4 || (rope_dim % 2) != 0 || rope_dim > hd_q) {
            throw std::runtime_error("qwen4_device: requires hc_count=4 and valid rope_dim");
        }
        layer_gdn_idx.assign(static_cast<size_t>(text_layers), -1);
        layer_qsa_idx.assign(static_cast<size_t>(text_layers), -1);
        layer_ple_idx.assign(static_cast<size_t>(text_layers), -1);
        int gi = 0, qi = 0;
        for (int L = 0; L < text_layers; ++L) {
            if (cfg.is_full_attention(static_cast<uint32_t>(L))) {
                layer_qsa_idx[static_cast<size_t>(L)] = qi++;
            } else {
                layer_gdn_idx[static_cast<size_t>(L)] = gi++;
            }
        }
        n_gdn = gi;
        n_qsa = qi;
        for (uint32_t id : cfg.ple_layer_ids) {
            if (static_cast<int>(id) < text_layers) {
                ple_layer_ids.push_back(static_cast<int>(id));
            }
        }
        if (ple_layer_ids.size() > 1) {
            throw std::runtime_error("qwen4_device: Phase 2 supports a single PLE layer");
        }
        if (!ple_layer_ids.empty()) {
            ple_enabled = true;
            ple_layer_id = ple_layer_ids[0];
            layer_ple_idx[static_cast<size_t>(ple_layer_id)] = 0;
            ple_width = static_cast<int>(cfg.ple_row_width);
            ple_taps = static_cast<int>(cfg.ple_conv_kernel);
            ple_dilation = static_cast<int>(cfg.ple_ngram_size);
            ple_heads = (static_cast<int>(cfg.ple_ngram_size) - 1) *
                        static_cast<int>(cfg.ple_heads_per_ngram);
            ple_hist_len = (ple_taps - 1) * ple_dilation;
            if (ple_width * ple_heads != H || ple_taps < 2 || ple_hist_len < 1) {
                throw std::runtime_error("qwen4_device: PLE dim mismatch");
            }
        }
        embed_host.assign(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(W), 0);
        rope_host.assign(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(hd_q) *
                             static_cast<size_t>(hd_q),
                         0);
        rope_cs_host.assign(static_cast<size_t>(kMaxBatch) * 64u, 0);
        // Phase 9B: pre-populate constant identity tail (n >= rope_dim) once for
        // all kMaxBatch slots and precompute fp16 cos/sin tables for [0..max_seq).
        {
            const uint16_t h_one = f2h(1.0f);
            const size_t hd2 = static_cast<size_t>(hd_q) * static_cast<size_t>(hd_q);
            for (int b = 0; b < kMaxBatch; ++b) {
                uint16_t* mat = rope_host.data() + static_cast<size_t>(b) * hd2;
                for (int n = rope_dim; n < hd_q; ++n) {
                    mat[static_cast<size_t>(n) * hd_q + n] = h_one;
                }
            }
            const int half = rope_dim / 2;
            std::vector<float> inv_freq(static_cast<size_t>(half));
            for (int i = 0; i < half; ++i) {
                inv_freq[static_cast<size_t>(i)] = std::pow(
                    cfg.rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
            }
            rope_cos_tbl.resize(static_cast<size_t>(max_seq) * static_cast<size_t>(half));
            rope_sin_tbl.resize(static_cast<size_t>(max_seq) * static_cast<size_t>(half));
            rope_nsin_tbl.resize(static_cast<size_t>(max_seq) * static_cast<size_t>(half));
            for (int p = 0; p < max_seq; ++p) {
                const size_t base = static_cast<size_t>(p) * static_cast<size_t>(half);
                for (int i = 0; i < half; ++i) {
                    const float ang = static_cast<float>(p) * inv_freq[static_cast<size_t>(i)];
                    const float cs = std::cos(ang);
                    const float sn = std::sin(ang);
                    rope_cos_tbl[base + static_cast<size_t>(i)] = f2h(cs);
                    rope_sin_tbl[base + static_cast<size_t>(i)] = f2h(sn);
                    rope_nsin_tbl[base + static_cast<size_t>(i)] = f2h(-sn);
                }
            }
        }
        ple_emb_host.assign(static_cast<size_t>(kMaxBatch) * static_cast<size_t>(H), 0);
        mtp_multi_host.assign(static_cast<size_t>(W) * static_cast<size_t>(kMaxBatch), 0);
        mtp_emb_host.assign(static_cast<size_t>(H) * static_cast<size_t>(kMaxBatch), 0);
        mtp_head_host.assign(static_cast<size_t>(H), 0);
        host_ple_ckpt.assign(static_cast<size_t>(kMaxCkpt), {});
        moe_x_f32.assign(static_cast<size_t>(H), 0.0f);
        moe_y_f32.assign(static_cast<size_t>(H), 0.0f);
        moe_y_f16.assign(static_cast<size_t>(H), 0);
        moe_logits.assign(static_cast<size_t>(cfg.num_experts), 0.0f);
        moe_w.assign(static_cast<size_t>(cfg.num_experts_per_tok), 0.0f);
        moe_idx.assign(static_cast<size_t>(cfg.num_experts), 0);
        moe_hbuf.assign(static_cast<size_t>(cfg.num_experts_per_tok) *
                            static_cast<size_t>(cfg.moe_intermediate_size),
                        0.0f);
        moe_sh.assign(static_cast<size_t>(cfg.shared_expert_intermediate_size), 0.0f);
    }

    void build_host_constants() {
        if (!ple_enabled) return;
        ngram = detail::derive_ngram_constants(
            cfg.vocab_size, cfg.ple_ngram_size, cfg.ple_heads_per_ngram,
            0 /* ple_layer_index */, cfg.ple_vocab_base, cfg.ple_vocab_divisible,
            cfg.ple_ngram_seed);
        const std::string ln = "blk." + std::to_string(ple_layer_id) + ".";
        auto load = [&](const std::string& name) {
            const TensorView* t = weights->tensor(ln + name);
            if (!t) throw std::runtime_error("qwen4_device: missing " + ln + name);
            return load_flat(*t);
        };
        ple_norm_key = load("ple_norm_key.weight");
        ple_norm_query = load("ple_norm_query.weight");
        ple_norm_conv = load("ple_norm_conv.weight");
        ple_conv_w = load("ple_conv1d.weight");
        if (static_cast<int>(ple_norm_key.size()) != W ||
            static_cast<int>(ple_norm_query.size()) != W ||
            static_cast<int>(ple_norm_conv.size()) != W ||
            static_cast<int>(ple_conv_w.size()) != W * ple_taps) {
            throw std::runtime_error("qwen4_device: unexpected PLE tensor sizes");
        }
        // Apply PLE table placement policy (auto | ram | ssd).
        std::string pb = opts.ple_backend.empty() ? "auto" : opts.ple_backend;
        if (pb != "auto" && pb != "ram" && pb != "ssd") {
            LOG_WARN("qwen4_device: unknown ple_backend='" + pb + "', falling back to auto");
            pb = "auto";
        }
        const TensorView* ple_tv = weights->tensor("per_layer_token_embd.weight");
        const size_t ple_bytes = ple_tv ? ple_tv->raw_bytes() : 0;
#ifdef __linux__
        if (ple_tv && ple_tv->raw_data() && ple_bytes > 0) {
            const long pg = ::sysconf(_SC_PAGESIZE);
            const size_t page_sz = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(ple_tv->raw_data());
            const uintptr_t aligned_addr = raw_addr & ~(static_cast<uintptr_t>(page_sz) - 1u);
            const size_t aligned_len = static_cast<size_t>(raw_addr - aligned_addr) + ple_bytes;
            void* mptr = reinterpret_cast<void*>(aligned_addr);
            if (pb == "ram") {
                const double t0 = now_ms();
                ::madvise(mptr, aligned_len, MADV_RANDOM);
                ::madvise(mptr, aligned_len, MADV_WILLNEED);
                volatile uint8_t sink = 0;
                const uint8_t* base = ple_tv->raw_data();
                const size_t step = page_sz;
                for (size_t off = 0; off < ple_bytes; off += step) {
                    sink ^= base[off];
                }
                (void)sink;
                const double ms = now_ms() - t0;
                LOG_INFO("qwen4_device: PLE backend=ram bytes=" +
                         std::to_string(ple_bytes >> 20) + "MB prefault_ms=" +
                         std::to_string(static_cast<long long>(ms)));
            } else if (pb == "ssd") {
                ::madvise(mptr, aligned_len, MADV_RANDOM);
                ::madvise(mptr, aligned_len, MADV_DONTNEED);
                LOG_INFO("qwen4_device: PLE backend=ssd bytes=" +
                         std::to_string(ple_bytes >> 20) + "MB (MADV_RANDOM + MADV_DONTNEED)");
            } else {
                LOG_INFO("qwen4_device: PLE backend=auto bytes=" +
                         std::to_string(ple_bytes >> 20) + "MB (OS mmap page cache)");
            }
        }
#else
        LOG_INFO("qwen4_device: PLE backend=" + pb + " bytes=" +
                 std::to_string(ple_bytes >> 20) + "MB");
#endif
    }

    const TensorView* tensor_of(const std::string& name) const {
        const TensorView* t = weights->tensor(name);
        if (!t) throw std::runtime_error("qwen4_device: missing tensor " + name);
        return t;
    }

    void detect_mtp() {
        mtp_enabled = false;
        if (!moe_w4a8) return;  // MTP draft layer runs the device W4A8 MoE block
        if (cfg.num_hidden_layers <= cfg.text_layers) return;
        const std::string blk = "blk." + std::to_string(text_layers) + ".";
        const std::string nextn = blk + "nextn.";
        const TensorView* eh = weights->tensor(nextn + "eh_proj.weight");
        if (!eh) eh = weights->tensor(blk + "eh_proj.weight");
        if (!eh) return;
        if (static_cast<int>(eh->info().nrows()) != H ||
            static_cast<int>(eh->info().cols()) != 2 * H) {
            LOG_WARN("qwen4_device: unexpected blk." + std::to_string(text_layers) +
                     ".nextn.eh_proj shape; MTP disabled");
            return;
        }
        const char* req_nextn[] = {"enorm.weight", "hnorm.weight", "hc_head_norm.weight",
                                   "hc_head_up.weight", "hc_head_down.weight"};
        const char* req_layer[] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "attn_q_norm.weight", "attn_k_norm.weight", "hc_attn_norm.weight",
            "hc_attn_up.weight", "hc_attn_down_inject.weight", "hc_ffn_norm.weight",
            "hc_ffn_up.weight", "hc_ffn_down_inject.weight", "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
            "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
            "ffn_down_shexp.weight"};
        for (const char* suf : req_nextn) {
            if (!weights->tensor(nextn + suf)) {
                LOG_WARN(std::string("qwen4_device: missing ") + nextn + suf +
                         "; MTP disabled");
                return;
            }
        }
        for (const char* suf : req_layer) {
            if (!weights->tensor(blk + suf)) {
                LOG_WARN(std::string("qwen4_device: missing ") + blk + suf +
                         "; MTP disabled");
                return;
            }
        }
        mtp_enabled = true;
        LOG_INFO("qwen4_device: MTP draft block " + blk + "nextn enabled");
    }

    void build_rank(int r);
    void prepare_pos_host(int pos);
    void prepare_token_host(int token, int pos, bool need_ple);
    void host_ple_compute(RankState& rs);
    void moe_cpu_layer(uint32_t L, const float* x, float* y);
    bool fail(RankState& rs, const char* what);
    bool matmul_run(RankState& rs, aclrtStream st, DevWorkspace& ws, const DevMatW& m,
                    void* x, void* out, int64_t M = 1);
    bool rmsnorm_run(RankState& rs, aclrtStream st, DevWorkspace& ws, void* x, void* gamma,
                     void* out, int64_t rows, int64_t dim, double eps);
    bool ensure_hc_fused(RankState& rs);
    bool ensure_gdn_fused(RankState& rs);
    bool ensure_qm_fused(RankState& rs);
    bool hc_read(RankState& rs, aclrtStream st, DevWorkspace& ws, const HcDevW& hc,
                 bool has_inject, void* stack_ptr, void* mixed_out, void* inject_out);
    bool hc_write(RankState& rs, aclrtStream st, DevWorkspace& ws, void* stack_ptr,
                  void* y_ptr, void* inject_ptr);
    bool hc_write_bufs(RankState& rs, aclrtStream st, DevWorkspace& ws, DevMem* bufs, int& cur,
                       void* y_ptr, void* inject_ptr);
    // Phase 5B batched (T=kBatchT) counterparts.
    bool hc_read_T(RankState& rs, aclrtStream st, DevWorkspace& ws, const HcDevW& hc,
                   bool has_inject, void* stack_ptr, void* mixed_out, void* inject_out, int Tb);
    bool hc_write_T(RankState& rs, aclrtStream st, DevWorkspace& ws, void* stack_cur,
                    void* stack_other, void* y_ptr, void* inject_ptr, int Tb);
    bool gdn_forward_T(RankState& rs, int r, int gidx, void* x, int Tb, aclrtStream st,
                       DevWorkspace& ws);
    bool qsa_forward_core_T(RankState& rs, int r, const QsaDevW& qw, DevMem& kvk, DevMem& kvv,
                            void* x, int Tb, int Sm_eff, aclrtStream st, DevWorkspace& ws);
    bool moe_w4a8_forward_T(RankState& rs, int r, uint32_t L, void* x, int Tb,
                            aclrtStream st, DevWorkspace& ws);
    bool ple_token_math(RankState& rs, aclrtStream st, DevWorkspace& ws, void* stack_row,
                        void* key_row, void* val_row, void* delta_out, void* hist_ptr);
    bool ple_device_inject_B(RankState& rs, aclrtStream st, DevWorkspace& ws, int B,
                             const int* row_slot);
    bool gdn_forward_B(RankState& rs, int r, int gidx, void* x, int B, const int* row_slot,
                       aclrtStream st, DevWorkspace& ws);
    bool qsa_forward_core_B(RankState& rs, int r, const QsaDevW& qw, DevMem& kvk, DevMem& kvv,
                            void* x, int B, const int* row_slot, aclrtStream st,
                            DevWorkspace& ws);
    bool w4a8_layer_body_B(RankState& rs, int r, int L, int B, const int* row_slot,
                           aclrtStream st, DevWorkspace& ws);
    bool w4a8_full_body_B(RankState& rs, int r, int B, const int* row_slot, aclrtStream st,
                          DevWorkspace& ws);
    // Phase 7 generic eager row-batch body (slot-major rows r = g*S + t).
    void prepare_rows_host(const std::vector<int>& slotv, int G, int S,
                           const std::vector<int>& tokens, const std::vector<int>& positions,
                           bool need_ple, int Sm_eff);
    bool ple_device_inject_rows(RankState& rs, aclrtStream st, DevWorkspace& ws, int G, int S,
                                int R, bool alt_mode);
    bool gdn_forward_rows(RankState& rs, int r, int gidx, void* x, int G, int S, int R,
                          bool alt_mode, aclrtStream st, DevWorkspace& ws);
    bool qsa_forward_core_rows(RankState& rs, int r, const QsaDevW& qw, DevMem& kvk,
                               DevMem& kvv, void* x, int G, int S, int R, int Sm_eff,
                               aclrtStream st, DevWorkspace& ws);
    bool w4a8_layer_body_rows(RankState& rs, int r, int L, int G, int S, int R, int Sm_eff,
                              bool alt_mode, aclrtStream st, DevWorkspace& ws);
    bool w4a8_full_body_rows(RankState& rs, int r, int G, int S, int R, int Sm_eff,
                             bool all_logits, bool alt_mode, aclrtStream st, DevWorkspace& ws);
    void run_rows(const std::vector<int>& slotv, int S, const std::vector<int>& tokens,
                  const std::vector<int>& positions, bool all_logits, bool alt_mode,
                  bool allow_pair_graph, std::vector<float>* out_flat, int& out_rows,
                  std::vector<float>* multi_out, int argmax_mode = 0,
                  std::vector<int>* argmax_out = nullptr);
    // Phase 7c: shared implementation for mtp_cells_batch / *_argmax.
    void mtp_cells_batch_impl(const std::vector<int>& slots, const float* multi_hidden,
                              const int* next_tokens, const int* cell_positions,
                              std::vector<float>* sample_hidden, std::vector<float>* multi_out,
                              std::vector<float>* logits_out, std::vector<int>* argmax_out,
                              bool need_outputs);
    // Phase 7c: greedy argmax per row from host fp16 logits (global token-id
    // ascending first-max, same tie-break as std::max_element on fp32 logits).
    void host_logits_argmax(int rows, std::vector<int>& argmax_out) const;
    bool ensure_pair_graph(int G, int steps, int Sm_graph);
    void prepare_batch_slots_host(const std::vector<int>& slots, const std::vector<int>& ids,
                                  const std::vector<int>& positions, bool need_ple);
    void run_batch_slots_step(const std::vector<int>& slots, const std::vector<int>& ids,
                              const std::vector<int>& positions,
                              std::vector<float>& out_logits,
                              std::vector<float>* multi_out);
    bool ensure_batch_graph(int Wb);
    void snapshot_states_full_rank(RankState& rs, aclrtStream st);
    void restore_states_full_rank(RankState& rs, aclrtStream st);
    void reset_slot_state(int slot, bool reset_mtp);
    void slot_step_forward(int slot, int token, int pos, bool compute_head,
                           std::vector<float>* out_logits_row, float* multi_out);
    bool ple_device_inject_T(RankState& rs, aclrtStream st, DevWorkspace& ws, int Tb);
    bool w4a8_layer_body_T(RankState& rs, int r, int L, int Tb, int Sm_eff, aclrtStream st,
                           DevWorkspace& ws);
    bool w4a8_full_body_T(RankState& rs, int r, int Tb, int Sm_eff, aclrtStream st,
                          DevWorkspace& ws);
    void run_batch_forward(const std::vector<int>& ids, int pos0, int Tb, bool all_logits,
                           std::vector<float>* out_logits, std::vector<float>* multi_out,
                           bool record_checkpoints, std::vector<int>* argmax_out = nullptr);
    void fill_rope_host(int pos, uint16_t* dst);
    void fill_rope_cs_host(int pos, uint16_t* dst);
    void fill_mask_kv_host(int pos, float* mask_dst, int32_t* kv_dst);
    void fill_embed_host(int token, uint16_t* dst);
    void fill_embed_slot_pos(int slot, int pos, int token, uint16_t* dst);
    void fill_ple_host(int token, const std::vector<int>& hist, uint16_t* ple_dst);
    void prepare_batch_host(const std::vector<int>& ids, int pos0, int Tb, bool need_ple,
                            int Sm_eff);
    bool gdn_forward(RankState& rs, int r, int gidx, void* x, aclrtStream st,
                     DevWorkspace& ws);
    bool qsa_forward(RankState& rs, int r, int qidx, void* x, aclrtStream st,
                     DevWorkspace& ws);
    bool qsa_forward_core(RankState& rs, int r, const QsaDevW& qw, DevMem& kvk, DevMem& kvv,
                          void* x, aclrtStream st, DevWorkspace& ws);
    bool mtp_cell_body(RankState& rs, int r, aclrtStream st, DevWorkspace& ws,
                       int& final_stack);
    // Phase 7 Core-3: batched MTP cell (G slot-major rows). `kv_only` stops
    // right after the QSA K/V scatter. `slots_host` holds G slot ids read-only
    // for the QSA attention block addressing (not captured into any graph).
    bool mtp_qsa_rows(RankState& rs, int r, void* x, int G, const int* slots_host,
                      bool kv_only, int Sm_eff, aclrtStream st, DevWorkspace& ws,
                      bool dynamic_slots = false);
    bool mtp_cell_body_batch(RankState& rs, int r, int G, const int* slots_host,
                             bool kv_only, int Sm_eff, aclrtStream st, DevWorkspace& ws,
                             int& final_stack, bool dynamic_slots = false);
    bool ple_device_inject(RankState& rs, aclrtStream st, DevWorkspace& ws);
    bool w4a8_layer_body(RankState& rs, int r, int L, int pos, aclrtStream st,
                         DevWorkspace& ws);
    bool w4a8_full_body(RankState& rs, int r, int pos, aclrtStream st, DevWorkspace& ws);
    bool final_rank_body(RankState& rs, int r, aclrtStream st, DevWorkspace& ws,
                         bool with_head);
    void snapshot_states_rank(RankState& rs, aclrtStream st);
    void restore_states_rank(RankState& rs, aclrtStream st);
    void snapshot_ckpt_rank(RankState& rs, int slot, aclrtStream st);
    void restore_ckpt_rank(RankState& rs, int slot, aclrtStream st);
    bool run_graph_capture(aclrtStream st, int r, int pos);
    bool ple_inject_rank(RankState& rs, int r, int pidx, aclrtStream st, DevWorkspace& ws);
    bool moe_w4a8_forward(RankState& rs, int r, uint32_t L, void* x, aclrtStream st,
                          DevWorkspace& ws);
    void zero_and_reset();
    void check_errors(const char* where);
    void prof_mark(RankState& rs, aclrtStream st, int cat, double& prev);
    void step_token(int token, int pos, bool compute_head, bool capture_multi,
                    std::vector<float>* out_logits_row, float* multi_out, int ckpt_slot = -1);
    void reset_prof();
    void dbg_add_dev(const DevMem& m, size_t elems_fp16, aclrtStream st, DbgStat& d);
    void dbg_reset_stats();
    void dbg_print_stats() const;
};
// ===========================================================================
// Impl: load-time weight packing + setup
// ===========================================================================

void DeviceQwen4Executor::Impl::build_rank(int r) {
    auto rsp = std::make_unique<RankState>();
    RankState& rs = *rsp;
    rs.rank = r;
    rs.world = world;
    rs.H = H;
    rs.S = S;
    rs.W = W;
    rs.Rr = Rr;
    rs.nk_l = nk / world;
    rs.nv_l = nv / world;
    rs.dh = dh;
    rs.G_gdn = G_gdn;
    rs.kd_l = rs.nk_l * dh;
    rs.vd_l = rs.nv_l * dh;
    rs.C_conv_l = 2 * rs.kd_l + rs.vd_l;
    rs.nq_l = nq / world;
    rs.nkv_l = nkv / world;
    rs.hd_q = hd_q;
    rs.G_q = G_q;
    rs.qdim_l = rs.nq_l * hd_q;
    rs.kvdim_l = rs.nkv_l * hd_q;
    rs.qkv_rows = 2 * rs.qdim_l + 2 * rs.kvdim_l;
    rs.vocab_l = vocab_total / world;
    rs.vocab_off = r * rs.vocab_l;
    rs.max_seq = max_seq;
    rs.slots = slots;
    rs.text_layers = text_layers;
    rs.n_gdn = n_gdn;
    rs.n_qsa = n_qsa;
    rs.n_ple = ple_enabled ? 1 : 0;
    rs.dense_w8a8 = opts.dense_w8a8;
    rs.ple_enabled = ple_enabled;
    rs.moe_w4a8 = moe_w4a8;
    rs.moe_chunks = moe_chunks;
    rs.Wm_l = moe_Wm / (world * moe_chunks);
    rs.SW_l = moe_SW / (world * moe_chunks);
    rs.N_gu = 2 * rs.Wm_l;
    rs.G_gu = H / 128;
    rs.G_dn = rs.Wm_l / 128;
    rs.E_moe = static_cast<int>(cfg.num_experts);
    rs.K_moe = H;
    rs.topk_moe = moe_topk;
    rs.profile = profile;
    rs.err = false;

    const int nk_l = rs.nk_l, nv_l = rs.nv_l, kd_l = rs.kd_l, vd_l = rs.vd_l;
    const int nq_l = rs.nq_l, nkv_l = rs.nkv_l, qdim_l = rs.qdim_l, kvdim_l = rs.kvdim_l;

    auto A16 = [&](DevMem& m, size_t elems) {
        if (!m.alloc(elems * 2u)) throw std::runtime_error("device alloc fp16 failed");
    };
    auto A32 = [&](DevMem& m, size_t elems) {
        if (!m.alloc(elems * 4u)) throw std::runtime_error("device alloc fp32 failed");
    };
    auto up_f32_vec = [&](DevMem& m, const std::vector<float>& vals) {
        std::vector<uint16_t> h(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) h[i] = f2h(vals[i]);
        if (!m.alloc(h.size() * 2u)) throw std::runtime_error("device alloc failed");
        if (!m.copy_h2d(h.data(), h.size() * 2u))
            throw std::runtime_error("H2D copy failed");
    };
    auto up_f32_raw = [&](DevMem& m, const std::vector<float>& vals) {
        if (!m.alloc(vals.size() * 4u)) throw std::runtime_error("device alloc failed");
        if (!m.copy_h2d(vals.data(), vals.size() * 4u))
            throw std::runtime_error("H2D copy failed");
    };
    auto build_fp16 = [&](DevMatW& m, const std::vector<RowSrc>& rows, int N, int K) {
        if (static_cast<int>(rows.size()) != N)
            throw std::runtime_error("row count mismatch");
        std::vector<uint16_t> nz;
        pack_fp16_nz_rows(rows, K, nz);
        m.N = N;
        m.K = K;
        m.w8a8 = false;
        if (!m.w.alloc(nz.size() * 2u)) throw std::runtime_error("weight alloc failed");
        if (!m.w.copy_h2d(nz.data(), nz.size() * 2u))
            throw std::runtime_error("weight H2D failed");
    };
    auto build_auto = [&](DevMatW& m, const std::vector<RowSrc>& rows, int N, int K,
                          bool w8a8_ok) {
        if (opts.dense_w8a8 && w8a8_ok) {
            std::vector<int8_t> nz;
            std::vector<float> sc;
            pack_int8_nz_rows(rows, K, nz, sc);
            m.N = N;
            m.K = K;
            m.w8a8 = true;
            if (!m.w.alloc(nz.size())) throw std::runtime_error("weight alloc failed");
            if (!m.w.copy_h2d(nz.data(), nz.size()))
                throw std::runtime_error("weight H2D failed");
            if (!m.scale.alloc(sc.size() * 4u))
                throw std::runtime_error("scale alloc failed");
            if (!m.scale.copy_h2d(sc.data(), sc.size() * 4u))
                throw std::runtime_error("scale H2D failed");
        } else {
            build_fp16(m, rows, N, K);
        }
    };

    // --- small constants -----------------------------------------------------
    up_f32_vec(rs.ones_h, std::vector<float>(static_cast<size_t>(H), 1.0f));
    up_f32_vec(rs.gdn_l2_gamma,
               std::vector<float>(static_cast<size_t>(dh),
                                  1.0f / std::sqrt(static_cast<float>(dh))));
    A32(rs.rstd_scratch,
        static_cast<size_t>(kMaxBatch) *
            static_cast<size_t>(std::max({16, nv_l, nk_l, nq_l, S})));
    // Phase 9: size qx_int8 for max(H, W) so HC down_inj (K=W=8192) can run W8A8-NZ.
    if (!rs.qx_int8.alloc(static_cast<size_t>(std::max(H, W)) * static_cast<size_t>(kMaxBatch)))
        throw std::runtime_error("alloc failed");
    A32(rs.xs_f32, 8 * kMaxBatch);
    int32_t one = 1, zero = 0;
    int32_t two = 2, zeros2[2] = {0, 0};
    if (!rs.conv_idx_i32.alloc(4) || !rs.conv_idx_i32.copy_h2d(&zero, 4))
        throw std::runtime_error("alloc failed");
    if (!rs.gdn_seq_i32.alloc(4) || !rs.gdn_seq_i32.copy_h2d(&one, 4))
        throw std::runtime_error("alloc failed");
    if (!rs.gdn_sidx_i32.alloc(4) || !rs.gdn_sidx_i32.copy_h2d(&zero, 4))
        throw std::runtime_error("alloc failed");
    if (!rs.gdn_seq2_i32.alloc(4) || !rs.gdn_seq2_i32.copy_h2d(&two, 4))
        throw std::runtime_error("alloc failed");
    if (!rs.gdn_sidx2_i32.alloc(8) || !rs.gdn_sidx2_i32.copy_h2d(zeros2, 8))
        throw std::runtime_error("alloc failed");
    A16(rs.rope_mat, static_cast<size_t>(kMaxBatch) * static_cast<size_t>(hd_q) *
                          static_cast<size_t>(hd_q));
    A16(rs.rope_cs, static_cast<size_t>(kMaxBatch) * 64u);
    {
        int32_t ones[kMaxBatch];
        for (int i = 0; i < kMaxBatch; ++i) ones[i] = 1;
        if (!rs.gconv_idx_slot_i32.alloc(static_cast<size_t>(kMaxBatch) * 4u) ||
            !rs.gconv_idx_slot_i32.copy_h2d(ones, static_cast<size_t>(kMaxBatch) * 4u) ||
            !rs.gdn_seq_ones_i32.alloc(static_cast<size_t>(kMaxBatch) * 4u) ||
            !rs.gdn_seq_ones_i32.copy_h2d(ones, static_cast<size_t>(kMaxBatch) * 4u) ||
            !rs.gdn_sidx_slot_i32.alloc(static_cast<size_t>(kMaxBatch) * 4u) ||
            !rs.gdn_sidx_slot_i32.copy_h2d(ones, static_cast<size_t>(kMaxBatch) * 4u))
            throw std::runtime_error("multi-slot index alloc failed");
        std::vector<int32_t> seq_chunk(static_cast<size_t>((kMaxBatch + 1) * kMaxBatch), 0);
        for (int k = 0; k <= kMaxBatch; ++k) {
            for (int i = 0; i < kMaxBatch; ++i)
                seq_chunk[static_cast<size_t>(k * kMaxBatch + i)] = k;
        }
        if (!rs.gdn_seq_chunk_i32.alloc(seq_chunk.size() * 4u) ||
            !rs.gdn_seq_chunk_i32.copy_h2d(seq_chunk.data(), seq_chunk.size() * 4u) ||
            !rs.gdn_sidx_chunk_i32.alloc(static_cast<size_t>(2 * kMaxBatch) * 4u))
            throw std::runtime_error("gdn chunk index alloc failed");
    }

    // --- per-layer weights ---------------------------------------------------
    rs.hc_attn.resize(static_cast<size_t>(text_layers));
    rs.hc_ffn.resize(static_cast<size_t>(text_layers));
    rs.gdn.resize(static_cast<size_t>(n_gdn));
    rs.qsa.resize(static_cast<size_t>(n_qsa));
    rs.ple.resize(static_cast<size_t>(rs.n_ple));

    auto build_hc = [&](HcDevW& hc, const std::string& prefix, bool combined) {
        const TensorView* dn =
            tensor_of(prefix + (combined ? "down_inject.weight" : "down.weight"));
        const int Ndown = combined ? (Rr + S) : Rr;  // 260 or 256
        const int Npad = ((Ndown + 15) / 16) * 16;   // 272 or 256
        std::vector<RowSrc> rows;
        rows.reserve(static_cast<size_t>(Npad));
        for (int i = 0; i < Ndown; ++i) rows.push_back({dn, i, nullptr});
        for (int i = Ndown; i < Npad; ++i) rows.push_back({nullptr, 0, nullptr});
        build_auto(hc.down_inj, rows, Npad, W, opts.hc_w8a8);
        const TensorView* up = tensor_of(prefix + "up.weight");
        std::vector<RowSrc> uprows;
        uprows.reserve(static_cast<size_t>(W));
        for (int i = 0; i < W; ++i) uprows.push_back({up, i, nullptr});
        build_auto(hc.up, uprows, W, Rr, opts.hc_w8a8);
        auto ng = load_flat(*tensor_of(prefix + "norm.weight"));
        if (static_cast<int>(ng.size()) != W)
            throw std::runtime_error("hc norm size mismatch");
        up_f32_vec(hc.norm, ng);
    };

    auto stored_head = [&](int h) { return (h % G_gdn) * nk + h / G_gdn; };

    auto build_qsa_layer = [&](int L, QsaDevW& qw) {
        const std::string ln = "blk." + std::to_string(L) + ".";
        const TensorView* tq = tensor_of(ln + "attn_q.weight");
        const TensorView* tk = tensor_of(ln + "attn_k.weight");
        const TensorView* tv_ = tensor_of(ln + "attn_v.weight");
        const TensorView* to = tensor_of(ln + "attn_output.weight");
        const TensorView* qn_t = tensor_of(ln + "attn_q_norm.weight");
        const TensorView* kn_t = tensor_of(ln + "attn_k_norm.weight");
        std::vector<RowSrc> qkv;
        qkv.reserve(static_cast<size_t>(rs.qkv_rows));
        for (int hl = 0; hl < nq_l; ++hl) {
            const int h = r * nq_l + hl;
            for (int d = 0; d < hd_q; ++d)
                qkv.push_back({tq, static_cast<int64_t>(h) * 2 * hd_q + d, nullptr});
        }
        for (int hl = 0; hl < nq_l; ++hl) {
            const int h = r * nq_l + hl;
            for (int d = 0; d < hd_q; ++d)
                qkv.push_back(
                    {tq, static_cast<int64_t>(h) * 2 * hd_q + hd_q + d, nullptr});
        }
        for (int hl = 0; hl < nkv_l; ++hl) {
            const int kh = r * nkv_l + hl;
            for (int d = 0; d < hd_q; ++d)
                qkv.push_back({tk, static_cast<int64_t>(kh) * hd_q + d, nullptr});
        }
        for (int hl = 0; hl < nkv_l; ++hl) {
            const int kh = r * nkv_l + hl;
            for (int d = 0; d < hd_q; ++d)
                qkv.push_back({tv_, static_cast<int64_t>(kh) * hd_q + d, nullptr});
        }
        build_auto(qw.qkv, qkv, rs.qkv_rows, H, true);

        std::vector<int32_t> om(static_cast<size_t>(qdim_l));
        for (int c = 0; c < qdim_l; ++c) om[static_cast<size_t>(c)] = r * qdim_l + c;
        std::vector<RowSrc> orows;
        orows.reserve(static_cast<size_t>(H));
        for (int o = 0; o < H; ++o) orows.push_back({to, o, om.data()});
        build_auto(qw.o_proj, orows, H, qdim_l, opts.out_w8a8);

        auto qnw = load_flat(*qn_t);
        auto knw = load_flat(*kn_t);
        if (static_cast<int>(qnw.size()) != hd_q ||
            static_cast<int>(knw.size()) != hd_q)
            throw std::runtime_error("qsa norm size mismatch");
        up_f32_vec(qw.q_norm, qnw);
        up_f32_vec(qw.k_norm, knw);
    };

    for (int L = 0; L < text_layers; ++L) {
        build_hc(rs.hc_attn[static_cast<size_t>(L)],
                 Qwen4Weights::layer_name(static_cast<uint32_t>(L), "hc_attn_"), true);
        build_hc(rs.hc_ffn[static_cast<size_t>(L)],
                 Qwen4Weights::layer_name(static_cast<uint32_t>(L), "hc_ffn_"), true);

        if (layer_gdn_idx[static_cast<size_t>(L)] >= 0) {
            GdnDevW& gw = rs.gdn[static_cast<size_t>(layer_gdn_idx[static_cast<size_t>(L)])];
            const std::string ln = "blk." + std::to_string(L) + ".";
            const TensorView* qkvz_t = tensor_of(ln + "attn_qkv_gate.weight");
            const TensorView* ba_t = tensor_of(ln + "ssm_beta_alpha.weight");
            const TensorView* conv_t = tensor_of(ln + "ssm_conv1d.weight");
            const TensorView* norm_t = tensor_of(ln + "ssm_norm.weight");
            const TensorView* a_t = tensor_of(ln + "ssm_a");
            const TensorView* dt_t = tensor_of(ln + "ssm_dt.bias");
            const TensorView* sout_t = tensor_of(ln + "ssm_out.weight");

            std::vector<RowSrc> qr;
            qr.reserve(static_cast<size_t>(2 * kd_l + 2 * vd_l));
            for (int hl = 0; hl < nk_l; ++hl) {
                const int qh = r * nk_l + hl;
                for (int d = 0; d < dh; ++d)
                    qr.push_back({qkvz_t, static_cast<int64_t>(qh) * dh + d, nullptr});
            }
            for (int hl = 0; hl < nk_l; ++hl) {
                const int qh = r * nk_l + hl;
                for (int d = 0; d < dh; ++d)
                    qr.push_back({qkvz_t, static_cast<int64_t>(kd) + qh * dh + d, nullptr});
            }
            for (int hl = 0; hl < nv_l; ++hl) {
                const int h = r * nv_l + hl;
                const int sh = stored_head(h);
                for (int d = 0; d < dh; ++d)
                    qr.push_back({qkvz_t, static_cast<int64_t>(2 * kd + sh * dh + d), nullptr});
            }
            for (int hl = 0; hl < nv_l; ++hl) {
                const int h = r * nv_l + hl;
                const int sh = stored_head(h);
                for (int d = 0; d < dh; ++d)
                    qr.push_back({qkvz_t, static_cast<int64_t>(2 * kd + vd + sh * dh + d),
                                  nullptr});
            }
            build_auto(gw.qkvz, qr, 2 * kd_l + 2 * vd_l, H, true);

            std::vector<RowSrc> br;
            br.reserve(static_cast<size_t>(2 * nv_l));
            for (int hl = 0; hl < nv_l; ++hl) {
                const int h = r * nv_l + hl;
                const int sh = stored_head(h);
                br.push_back({ba_t, sh, nullptr});
            }
            for (int hl = 0; hl < nv_l; ++hl) {
                const int h = r * nv_l + hl;
                const int sh = stored_head(h);
                br.push_back({ba_t, nv + sh, nullptr});
            }
            build_fp16(gw.ba, br, 2 * nv_l, H);

            const auto convf = load_flat(*conv_t);
            if (static_cast<int>(convf.size()) < (2 * kd + vd) * 4)
                throw std::runtime_error("conv weight size mismatch");
            std::vector<float> cw(static_cast<size_t>(rs.C_conv_l) * 4u, 0.0f);
            for (int c = 0; c < rs.C_conv_l; ++c) {
                int sc = 0;
                if (c < kd_l) {
                    sc = r * kd_l + c;
                } else if (c < 2 * kd_l) {
                    sc = kd + r * kd_l + (c - kd_l);
                } else {
                    const int vi = c - 2 * kd_l;
                    const int hl = vi / dh;
                    const int d = vi % dh;
                    const int h = r * nv_l + hl;
                    const int sh = stored_head(h);
                    sc = 2 * kd + sh * dh + d;
                }
                for (int j = 0; j < 4; ++j)
                    cw[static_cast<size_t>(c) * 4 + j] =
                        convf[static_cast<size_t>(sc) * 4 + j];
            }
            up_f32_vec(gw.conv_w, cw);

            auto nww = load_flat(*norm_t);
            if (static_cast<int>(nww.size()) != dh)
                throw std::runtime_error("ssm_norm size mismatch");
            up_f32_vec(gw.ssm_norm, nww);

            const auto dts = load_flat(*dt_t);
            const auto as = load_flat(*a_t);
            std::vector<float> dtl(static_cast<size_t>(nv_l), 0.0f);
            std::vector<float> al(static_cast<size_t>(nv_l), 0.0f);
            for (int hl = 0; hl < nv_l; ++hl) {
                const int h = r * nv_l + hl;
                const int sh = stored_head(h);
                dtl[static_cast<size_t>(hl)] = dts[static_cast<size_t>(sh)];
                al[static_cast<size_t>(hl)] = as[static_cast<size_t>(sh)];
            }
            up_f32_raw(gw.dt_bias, dtl);
            up_f32_raw(gw.ssm_a, al);

            std::vector<int32_t> colmap(static_cast<size_t>(vd_l));
            for (int c = 0; c < vd_l; ++c) {
                const int hl = c / dh;
                const int d = c % dh;
                const int h = r * nv_l + hl;
                const int sh = stored_head(h);
                colmap[static_cast<size_t>(c)] = sh * dh + d;
            }
            std::vector<RowSrc> sr;
            sr.reserve(static_cast<size_t>(H));
            for (int o = 0; o < H; ++o) sr.push_back({sout_t, o, colmap.data()});
            build_auto(gw.sout, sr, H, vd_l, opts.out_w8a8);
        }

        if (layer_qsa_idx[static_cast<size_t>(L)] >= 0) {
            build_qsa_layer(L, rs.qsa[static_cast<size_t>(layer_qsa_idx[static_cast<size_t>(L)])]);
        }
    }

    // final mixer (no inject)
    build_hc(rs.output_hc, "output_hc_", false);

    // Phase 5A MTP (blk.<text_layers>.nextn) weights
    rs.mtp = mtp_enabled;
    if (rs.mtp) {
        const int Lm = text_layers;
        const std::string blk = "blk." + std::to_string(Lm) + ".";
        const std::string nextn = blk + "nextn.";
        const TensorView* eh = weights->tensor(nextn + "eh_proj.weight");
        if (!eh) eh = tensor_of(blk + "eh_proj.weight");
        if (static_cast<int>(eh->info().nrows()) != H ||
            static_cast<int>(eh->info().cols()) != 2 * H)
            throw std::runtime_error("qwen4_device: bad nextn.eh_proj shape");
        std::vector<int32_t> col_emb(static_cast<size_t>(H)), col_hid(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) {
            col_emb[static_cast<size_t>(i)] = i;
            col_hid[static_cast<size_t>(i)] = H + i;
        }
        std::vector<RowSrc> erows, hrows;
        erows.reserve(static_cast<size_t>(H));
        hrows.reserve(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) {
            erows.push_back({eh, i, col_emb.data()});
            hrows.push_back({eh, i, col_hid.data()});
        }
        build_auto(rs.mtp_fc_emb, erows, H, H, opts.out_w8a8);
        build_auto(rs.mtp_fc_hid, hrows, H, H, opts.out_w8a8);
        auto enw = load_flat(*tensor_of(nextn + "enorm.weight"));
        auto hnw = load_flat(*tensor_of(nextn + "hnorm.weight"));
        if (static_cast<int>(enw.size()) != H || static_cast<int>(hnw.size()) != W)
            throw std::runtime_error("qwen4_device: nextn norm size mismatch");
        up_f32_vec(rs.mtp_enorm, enw);
        up_f32_raw(rs.mtp_hnorm, hnw);
        build_hc(rs.mtp_hc_attn, blk + "hc_attn_", true);
        build_hc(rs.mtp_hc_ffn, blk + "hc_ffn_", true);
        build_hc(rs.mtp_hc_head, nextn + "hc_head_", false);
        build_qsa_layer(Lm, rs.mtp_qsa);
    }

    // PLE weights
    if (ple_enabled) {
        PleDevW& pw = rs.ple[0];
        const std::string ln = "blk." + std::to_string(ple_layer_id) + ".";
        const TensorView* kt = tensor_of(ln + "ple_key.weight");
        const TensorView* vt = tensor_of(ln + "ple_value.weight");
        std::vector<RowSrc> krows;
        krows.reserve(static_cast<size_t>(W));
        for (int i = 0; i < W; ++i) krows.push_back({kt, i, nullptr});
        build_fp16(pw.key, krows, W, H);
        std::vector<RowSrc> vrows;
        vrows.reserve(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) vrows.push_back({vt, i, nullptr});
        build_fp16(pw.value, vrows, H, H);
    }

    // head
    {
        const TensorView* ht = tensor_of("output.weight");
        std::vector<RowSrc> hr;
        hr.reserve(static_cast<size_t>(rs.vocab_l));
        for (int i = 0; i < rs.vocab_l; ++i)
            hr.push_back({ht, static_cast<int64_t>(rs.vocab_off) + i, nullptr});
        build_auto(rs.head, hr, rs.vocab_l, H, true);
    }

    // --- Phase 3 device W4A8 MoE weights (load-time GGUF direct pack) ---------
    if (rs.moe_w4a8) {
        const int E = rs.E_moe;
        const int Wm_full = moe_Wm;
        const int Wm_l = rs.Wm_l;
        const int SW_l = rs.SW_l;
        const int N_gu = rs.N_gu;
        const int G_gu = rs.G_gu;
        const int G_dn = rs.G_dn;
        const int K = H;
        const int nchunks = rs.moe_chunks;
        const int moe_layers = text_layers + (mtp_enabled ? 1 : 0);
        rs.moe.resize(static_cast<size_t>(moe_layers) * static_cast<size_t>(nchunks));
        const size_t bytes_codes_gu = static_cast<size_t>(E) * N_gu * (K / 2);
        const size_t bytes_meta_gu = static_cast<size_t>(E) * N_gu * G_gu * 2u;
        const size_t bytes_codes_dn = static_cast<size_t>(E) * K * (Wm_l / 2);
        const size_t bytes_meta_dn = static_cast<size_t>(E) * K * G_dn * 2u;
        const size_t elems_meta_gu = static_cast<size_t>(E) * N_gu * G_gu;
        const size_t elems_meta_dn = static_cast<size_t>(E) * K * G_dn;
        std::vector<int8_t> h_codes_gu(bytes_codes_gu);
        std::vector<uint16_t> h_scale_gu(elems_meta_gu), h_off_gu(elems_meta_gu),
            h_wsum_gu(elems_meta_gu);
        std::vector<int8_t> h_codes_dn(bytes_codes_dn);
        std::vector<uint16_t> h_scale_dn(elems_meta_dn), h_off_dn(elems_meta_dn),
            h_wsum_dn(elems_meta_dn);
        const int chunk = 8;
        std::vector<float> chunk_gu(static_cast<size_t>(chunk) * N_gu * K);
        std::vector<float> chunk_dn(static_cast<size_t>(chunk) * K * Wm_l);
        for (int L = 0; L < moe_layers; ++L) {
            const std::string ln = "blk." + std::to_string(L) + ".";
            const TensorView* gate_tv = tensor_of(ln + "ffn_gate_exps.weight");
            const TensorView* up_tv = tensor_of(ln + "ffn_up_exps.weight");
            const TensorView* down_tv = tensor_of(ln + "ffn_down_exps.weight");
            const TensorView* router_tv = tensor_of(ln + "ffn_gate_inp.weight");
            const TensorView* sgin_tv = tensor_of(ln + "ffn_gate_inp_shexp.weight");
            const TensorView* sg_tv = tensor_of(ln + "ffn_gate_shexp.weight");
            const TensorView* su_tv = tensor_of(ln + "ffn_up_shexp.weight");
            const TensorView* sd_tv2 = tensor_of(ln + "ffn_down_shexp.weight");
            for (int sc = 0; sc < nchunks; ++sc) {
                const int slice = r * nchunks + sc;
                MoeDevW& mw = rs.moe[static_cast<size_t>(L) * nchunks + sc];
                if (!mw.codes_gu.alloc(bytes_codes_gu) || !mw.scale_gu.alloc(bytes_meta_gu) ||
                    !mw.offset_gu.alloc(bytes_meta_gu) || !mw.wsum_gu.alloc(bytes_meta_gu) ||
                    !mw.codes_dn.alloc(bytes_codes_dn) || !mw.scale_dn.alloc(bytes_meta_dn) ||
                    !mw.offset_dn.alloc(bytes_meta_dn) || !mw.wsum_dn.alloc(bytes_meta_dn)) {
                    throw std::runtime_error("w4a8 MoE weight alloc failed");
                }
                // gate_up: [gate(Wm_l rows) | up(Wm_l rows)] x K for this slice
                for (int e0 = 0; e0 < E; e0 += chunk) {
                    const int cs = std::min(chunk, E - e0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for (int rr = 0; rr < cs * N_gu; ++rr) {
                        const int ei = rr / N_gu;
                        const int nr = rr % N_gu;
                        const int e = e0 + ei;
                        float* dst = chunk_gu.data() + static_cast<size_t>(rr) * K;
                        if (nr < Wm_l) {
                            const int64_t srow = static_cast<int64_t>(e) * Wm_full +
                                                 static_cast<int64_t>(slice) * Wm_l + nr;
                            gate_tv->row_f32_into(srow, dst);
                        } else {
                            const int j = nr - Wm_l;
                            const int64_t srow = static_cast<int64_t>(e) * Wm_full +
                                                 static_cast<int64_t>(slice) * Wm_l + j;
                            up_tv->row_f32_into(srow, dst);
                        }
                    }
                    for (int ei = 0; ei < cs; ++ei) {
                        const int e = e0 + ei;
                        pack_w4_cube_from_nk_f32(
                            chunk_gu.data() + static_cast<size_t>(ei) * N_gu * K,
                            h_codes_gu.data() + static_cast<size_t>(e) * N_gu * (K / 2),
                            h_scale_gu.data() + static_cast<size_t>(e) * N_gu * G_gu,
                            h_off_gu.data() + static_cast<size_t>(e) * N_gu * G_gu,
                            h_wsum_gu.data() + static_cast<size_t>(e) * N_gu * G_gu, N_gu, K);
                    }
                }
                // down: H x Wm_l (columns [slice*Wm_l, +Wm_l) of H x Wm)
                for (int e0 = 0; e0 < E; e0 += chunk) {
                    const int cs = std::min(chunk, E - e0);
#ifdef _OPENMP
#pragma omp parallel
#endif
                    {
                        std::vector<float> fullrow(static_cast<size_t>(Wm_full));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (int rr = 0; rr < cs * K; ++rr) {
                            const int ei = rr / K;
                            const int o = rr % K;
                            const int e = e0 + ei;
                            down_tv->row_f32_into(static_cast<int64_t>(e) * K + o, fullrow.data());
                            std::memcpy(chunk_dn.data() + static_cast<size_t>(rr) * Wm_l,
                                        fullrow.data() + static_cast<size_t>(slice) * Wm_l,
                                        sizeof(float) * static_cast<size_t>(Wm_l));
                        }
                    }
                    for (int ei = 0; ei < cs; ++ei) {
                        const int e = e0 + ei;
                        pack_w4_cube_from_nk_f32(
                            chunk_dn.data() + static_cast<size_t>(ei) * K * Wm_l,
                            h_codes_dn.data() + static_cast<size_t>(e) * K * (Wm_l / 2),
                            h_scale_dn.data() + static_cast<size_t>(e) * K * G_dn,
                            h_off_dn.data() + static_cast<size_t>(e) * K * G_dn,
                            h_wsum_dn.data() + static_cast<size_t>(e) * K * G_dn, K, Wm_l);
                    }
                }
                if (!mw.codes_gu.copy_h2d(h_codes_gu.data(), bytes_codes_gu) ||
                    !mw.scale_gu.copy_h2d(h_scale_gu.data(), bytes_meta_gu) ||
                    !mw.offset_gu.copy_h2d(h_off_gu.data(), bytes_meta_gu) ||
                    !mw.wsum_gu.copy_h2d(h_wsum_gu.data(), bytes_meta_gu) ||
                    !mw.codes_dn.copy_h2d(h_codes_dn.data(), bytes_codes_dn) ||
                    !mw.scale_dn.copy_h2d(h_scale_dn.data(), bytes_meta_dn) ||
                    !mw.offset_dn.copy_h2d(h_off_dn.data(), bytes_meta_dn) ||
                    !mw.wsum_dn.copy_h2d(h_wsum_dn.data(), bytes_meta_dn))
                    throw std::runtime_error("w4a8 MoE weight H2D failed");

                if (sc == 0) {
                    // router / shared-gate input row (built once per layer)
                    std::vector<RowSrc> rr;
                    rr.reserve(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) rr.push_back({router_tv, e, nullptr});
                    build_fp16(mw.router, rr, E, K);
                    std::vector<RowSrc> srows;
                    srows.reserve(16);
                    srows.push_back({sgin_tv, 0, nullptr});
                    for (int i = 1; i < 16; ++i) srows.push_back({nullptr, 0, nullptr});
                    build_fp16(mw.sgin, srows, 16, K);
                }
                // Phase 9: fused shared expert gate+up [2*SW_l, K] and down [H, SW_l]
                std::vector<RowSrc> sgur;
                sgur.reserve(static_cast<size_t>(2 * SW_l));
                for (int i = 0; i < SW_l; ++i) {
                    sgur.push_back({sg_tv, static_cast<int64_t>(slice) * SW_l + i, nullptr});
                }
                for (int i = 0; i < SW_l; ++i) {
                    sgur.push_back({su_tv, static_cast<int64_t>(slice) * SW_l + i, nullptr});
                }
                build_auto(mw.sgu, sgur, 2 * SW_l, K, opts.shared_w8a8);
                std::vector<int32_t> swcol(static_cast<size_t>(SW_l));
                for (int c = 0; c < SW_l; ++c)
                    swcol[static_cast<size_t>(c)] = slice * SW_l + c;
                std::vector<RowSrc> sdr;
                sdr.reserve(static_cast<size_t>(H));
                for (int o = 0; o < H; ++o) sdr.push_back({sd_tv2, o, swcol.data()});
                build_auto(mw.sd, sdr, H, SW_l, opts.shared_w8a8);
            }
        }
    }

    // --- persistent state ----------------------------------------------------
    A16(rs.stack_buf[0], static_cast<size_t>(kMaxBatch) * static_cast<size_t>(W));
    A16(rs.stack_buf[1], static_cast<size_t>(kMaxBatch) * static_cast<size_t>(W));
    const proto::runtime::KvDtype req_dt = opts.kv_dtype.empty()
                                               ? proto::runtime::KvDtype::FP16
                                               : proto::runtime::parse_kv_dtype(opts.kv_dtype);
    rs.kv_i8 = (req_dt == proto::runtime::KvDtype::INT8);
    rs.kv_k.resize(static_cast<size_t>(n_qsa));
    rs.kv_v.resize(static_cast<size_t>(n_qsa));
    if (rs.kv_i8) {
        rs.kv_ks.resize(static_cast<size_t>(n_qsa));
        rs.kv_vs.resize(static_cast<size_t>(n_qsa));
    }
    for (int q = 0; q < n_qsa; ++q) {
        const size_t elems = static_cast<size_t>(nkv_l) * static_cast<size_t>(slots) *
                             static_cast<size_t>(max_seq) * static_cast<size_t>(hd_q);
        if (rs.kv_i8) {
            if (!rs.kv_k[static_cast<size_t>(q)].alloc(elems) ||
                !rs.kv_v[static_cast<size_t>(q)].alloc(elems))
                throw std::runtime_error("kv i8 alloc failed");
            const size_t selems = static_cast<size_t>(nkv_l) * static_cast<size_t>(slots) *
                                  static_cast<size_t>(max_seq);
            A16(rs.kv_ks[static_cast<size_t>(q)], selems);
            A16(rs.kv_vs[static_cast<size_t>(q)], selems);
        } else {
            A16(rs.kv_k[static_cast<size_t>(q)], elems);
            A16(rs.kv_v[static_cast<size_t>(q)], elems);
        }
    }
    if (r == 0) {
        const int kv_layers = n_qsa + (rs.mtp ? 1 : 0);
        const size_t total_tok_heads = static_cast<size_t>(kv_layers) *
                                       static_cast<size_t>(nkv_l) *
                                       static_cast<size_t>(slots) *
                                       static_cast<size_t>(max_seq);
        const double fp16_gib = static_cast<double>(total_tok_heads) *
                                static_cast<double>(proto::runtime::kv_bytes_per_token_kv_head(
                                    proto::runtime::KvDtype::FP16, hd_q)) /
                                (1024.0 * 1024.0 * 1024.0);
        if (rs.kv_i8) {
            const double i8_gib = static_cast<double>(total_tok_heads) *
                                  static_cast<double>(proto::runtime::kv_bytes_per_token_kv_head(
                                      proto::runtime::KvDtype::INT8, hd_q)) /
                                  (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[qwen4_device] kv_dtype=int8 ACTIVE on 310P3 (%.2f GiB/rank vs %.2f GiB/rank FP16, "
                         "%d KV layers, slots=%d, max_seq=%d)\n",
                         i8_gib, fp16_gib, kv_layers, slots, max_seq);
        } else if (req_dt != proto::runtime::KvDtype::FP16) {
            const double est_gib = static_cast<double>(total_tok_heads) *
                                   static_cast<double>(proto::runtime::kv_bytes_per_token_kv_head(
                                       req_dt, hd_q)) /
                                   (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[qwen4_device] kv_dtype=%s requested (est %.2f GiB/rank vs %.2f GiB/rank FP16); "
                         "310P3 packed trellis kernels not yet implemented, keeping FP16 KV storage\n",
                         proto::runtime::kv_dtype_name(req_dt), est_gib, fp16_gib);
        } else {
            std::fprintf(stderr,
                         "[qwen4_device] kv_dtype=fp16 (%.2f GiB/rank across %d KV layers, slots=%d, max_seq=%d)\n",
                         fp16_gib, kv_layers, slots, max_seq);
        }
    }
    rs.gconv_state.resize(static_cast<size_t>(n_gdn));
    rs.gdn_state.resize(static_cast<size_t>(n_gdn));
    for (int g = 0; g < n_gdn; ++g) {
        A16(rs.gconv_state[static_cast<size_t>(g)],
            static_cast<size_t>(slots) * 4u * static_cast<size_t>(rs.C_conv_l));
        A16(rs.gdn_state[static_cast<size_t>(g)],
            static_cast<size_t>(slots) * static_cast<size_t>(nv_l) *
                static_cast<size_t>(dh) * static_cast<size_t>(dh));
    }
    rs.alt_gconv.resize(static_cast<size_t>(n_gdn));
    rs.alt_gdn.resize(static_cast<size_t>(n_gdn));
    const size_t slot0_gconv_bytes = 4u * static_cast<size_t>(rs.C_conv_l) * 2u;
    const size_t slot0_gdn_bytes = static_cast<size_t>(nv_l) * static_cast<size_t>(dh) *
                                   static_cast<size_t>(dh) * 2u;
    const size_t slot0_ple_bytes =
        ple_enabled ? static_cast<size_t>(ple_hist_len) * static_cast<size_t>(W) * 4u : 0u;
    for (int g = 0; g < n_gdn; ++g) {
        // Phase 7 Core-2: kAltGroups per-group rollback slices; group 0 starts
        // at offset 0 so the legacy T=2 slot-0 alt path is unchanged.
        if (!rs.alt_gconv[static_cast<size_t>(g)].alloc(kAltMaxSnaps * slot0_gconv_bytes) ||
            !rs.alt_gdn[static_cast<size_t>(g)].alloc(kAltMaxSnaps * slot0_gdn_bytes))
            throw std::runtime_error("alt state alloc failed");
    }
    rs.ple_hist.assign(static_cast<size_t>(slots) *
                           static_cast<size_t>(ple_enabled ? ple_hist_len : 1) *
                           static_cast<size_t>(W),
                       0.0f);

    // Phase 5A per-token checkpoints (speculative verify rollback)
    rs.ckpt_gconv.resize(static_cast<size_t>(kMaxCkpt));
    rs.ckpt_gdn.resize(static_cast<size_t>(kMaxCkpt));
    rs.ckpt_ple.resize(static_cast<size_t>(kMaxCkpt));
    for (int s = 0; s < kMaxCkpt; ++s) {
        rs.ckpt_gconv[static_cast<size_t>(s)].resize(static_cast<size_t>(n_gdn));
        rs.ckpt_gdn[static_cast<size_t>(s)].resize(static_cast<size_t>(n_gdn));
        for (int g = 0; g < n_gdn; ++g) {
            if (!rs.ckpt_gconv[static_cast<size_t>(s)][static_cast<size_t>(g)].alloc(
                    slot0_gconv_bytes))
                throw std::runtime_error("ckpt alloc failed");
            if (!rs.ckpt_gdn[static_cast<size_t>(s)][static_cast<size_t>(g)].alloc(
                    slot0_gdn_bytes))
                throw std::runtime_error("ckpt alloc failed");
        }
    }

    // Phase 5A MTP persistent KV and scratch
    if (rs.mtp) {
        const size_t kv_elems = static_cast<size_t>(nkv_l) * static_cast<size_t>(slots) *
                                static_cast<size_t>(max_seq) * static_cast<size_t>(hd_q);
        if (rs.kv_i8) {
            if (!rs.mtp_kv_k.alloc(kv_elems) || !rs.mtp_kv_v.alloc(kv_elems))
                throw std::runtime_error("mtp kv i8 alloc failed");
            const size_t selems = static_cast<size_t>(nkv_l) * static_cast<size_t>(slots) *
                                  static_cast<size_t>(max_seq);
            A16(rs.mtp_kv_ks, selems);
            A16(rs.mtp_kv_vs, selems);
        } else {
            A16(rs.mtp_kv_k, kv_elems);
            A16(rs.mtp_kv_v, kv_elems);
        }
        const size_t MT = static_cast<size_t>(kMaxBatch);
        A16(rs.mtp_multi_stage, MT * static_cast<size_t>(W));
        A16(rs.mtp_emb_stage, MT * static_cast<size_t>(H));
        A16(rs.mtp_head_stage, static_cast<size_t>(H));
        A16(rs.mtp_en, MT * static_cast<size_t>(H));
        A16(rs.mtp_eproj, MT * static_cast<size_t>(H));
        A16(rs.mtp_hproj, MT * static_cast<size_t>(W));
        A16(rs.mtp_hn, MT * static_cast<size_t>(W));
        A32(rs.mtp_x_f32, MT * static_cast<size_t>(W));
        A32(rs.mtp_tmp_f32, MT * static_cast<size_t>(W));
        for (int i = 0; i < 4; ++i) A32(rs.mtp_s[i], MT);
        A32(rs.mtp_eps1, 1);
        A32(rs.mtp_ones1, 1);
        float epsf = static_cast<float>(rms_eps), onef = 1.0f;
        if (!rs.mtp_eps1.copy_h2d(&epsf, 4u) || !rs.mtp_ones1.copy_h2d(&onef, 4u))
            throw std::runtime_error("mtp scalar h2d failed");
        up_f32_raw(rs.mtp_eps_g, std::vector<float>(MT, epsf));
        up_f32_raw(rs.mtp_ones_g, std::vector<float>(MT, 1.0f));
        {
            const std::string hn_name = "blk." + std::to_string(text_layers) +
                                        ".nextn.hnorm.weight";
            const std::vector<float> hnw = load_flat(*tensor_of(hn_name));
            if (static_cast<int>(hnw.size()) != W)
                throw std::runtime_error("mtp hnorm size mismatch");
            std::vector<float> tiled(MT * static_cast<size_t>(W));
            for (size_t g = 0; g < MT; ++g)
                std::memcpy(tiled.data() + g * static_cast<size_t>(W), hnw.data(),
                            sizeof(float) * static_cast<size_t>(W));
            up_f32_raw(rs.mtp_hnorm_batch, tiled);
        }
        A16(rs.mtp_stack[0], MT * static_cast<size_t>(W));
        A16(rs.mtp_stack[1], MT * static_cast<size_t>(W));
        A16(rs.mtp_sample, MT * static_cast<size_t>(H));
    }

    {
        // zero source for per-slot state clears (bytes = largest slice size)
        size_t zbytes = static_cast<size_t>(slots) * static_cast<size_t>(nv_l) *
                        static_cast<size_t>(dh) * static_cast<size_t>(dh) * 2u;
        if (!rs.zero_pad.alloc(std::max<size_t>(zbytes, 1u << 20))) 
            throw std::runtime_error("zero_pad alloc failed");
        std::vector<uint8_t> zb(rs.zero_pad.bytes(), 0);
        if (!rs.zero_pad.copy_h2d(zb.data(), zb.size()))
            throw std::runtime_error("zero_pad upload failed");
    }

    // --- scratch buffers -----------------------------------------------------
    // Phase 5B: activation/scratch buffers are sized for up to kBatchT rows so
    // the T=2 batched body can alias the same fixed addresses inside its graph.
    const size_t qkvz_elems = static_cast<size_t>(2 * kd_l + 2 * vd_l);
    const size_t sc_elems = static_cast<size_t>(G_q) * static_cast<size_t>(max_seq);
    const int Npad = ((Rr + S + 15) / 16) * 16;
    const size_t BT = static_cast<size_t>(kMaxBatch);
    // Size the 6 temporary QSA score/prob buffers for kAttnTileRows (64) at full
    // max_seq rather than BT (512). At TP=2 / max_seq=131072 this saves ~7.9 GiB
    // per chip; at runtime qsa_forward_core_rows / qsa_forward_core_T tile
    // automatically when G*steps*Gq*Sm exceeds this capacity (zero tiling for
    // Sm <= 16384 at chunk=512).
    const size_t kAttnTileRows = std::min<size_t>(BT, 64u);
    const size_t sc_tile_elems = sc_elems * kAttnTileRows;
    A16(rs.xn_unit, static_cast<size_t>(W) * BT);
    A16(rs.xn, static_cast<size_t>(W) * BT);
    A16(rs.hc_down_out, static_cast<size_t>(Npad) * BT);
    A16(rs.lo_a, static_cast<size_t>(Rr) * BT);
    A16(rs.lo_b, static_cast<size_t>(Rr) * BT);
    A16(rs.hc_gate_raw, static_cast<size_t>(W) * BT);
    A16(rs.hc_gate, static_cast<size_t>(W) * BT);
    A16(rs.hc_prod, static_cast<size_t>(W) * BT);
    A16(rs.hc_mixed, static_cast<size_t>(H) * BT);
    A16(rs.hc_delta, static_cast<size_t>(W) * BT);
    A16(rs.inject_buf, 16u * BT);
    A16(rs.final_h, static_cast<size_t>(H) * BT);
    A16(rs.moe_y_dev, static_cast<size_t>(H));
    A16(rs.gdn_qkvz_out, qkvz_elems * BT);
    A16(rs.gdn_ba_out, static_cast<size_t>(2 * nv_l) * BT);
    A16(rs.gdn_conv_out, static_cast<size_t>(rs.C_conv_l) * BT);
    A16(rs.gdn_conv_in, static_cast<size_t>(rs.C_conv_l) * BT);
    A16(rs.gdn_bq, static_cast<size_t>(kd_l) * BT);
    A16(rs.gdn_bk, static_cast<size_t>(kd_l) * BT);
    A16(rs.gdn_bv, static_cast<size_t>(vd_l) * BT);
    A16(rs.gdn_bz, static_cast<size_t>(vd_l) * BT);
    A16(rs.gdn_l2q, static_cast<size_t>(kd_l) * BT);
    A16(rs.gdn_l2k, static_cast<size_t>(kd_l) * BT);
    A16(rs.gdn_rn, static_cast<size_t>(vd_l) * BT);
    A16(rs.gdn_zsig, static_cast<size_t>(vd_l) * BT);
    A16(rs.gdn_gs, static_cast<size_t>(vd_l) * BT);
    A16(rs.gdn_o_out, static_cast<size_t>(vd_l) * BT);
    A32(rs.gate_a_f32, 64u * BT);
    A32(rs.gate_b_f32, 64u * BT);
    A32(rs.gate_c_f32, 64u * BT);
    A32(rs.gate_d_f32, 64u * BT);
    A16(rs.gate_beta_f16, 64u * BT);
    A16(rs.y_send, static_cast<size_t>(H) * BT);
    A16(rs.y_recv, static_cast<size_t>(H) * BT);
    A16(rs.qkv_out, static_cast<size_t>(rs.qkv_rows) * BT);
    A16(rs.q_norm_b, static_cast<size_t>(qdim_l) * BT);
    A16(rs.q_rope_b, static_cast<size_t>(qdim_l) * BT);
    A16(rs.k_norm_b, static_cast<size_t>(kvdim_l) * BT);
    A16(rs.k_rope_b, static_cast<size_t>(kvdim_l) * BT);
    A16(rs.q_norm_in, static_cast<size_t>(qdim_l) * BT);
    A16(rs.k_norm_in, static_cast<size_t>(kvdim_l) * BT);
    A16(rs.v_scatter_b, static_cast<size_t>(kvdim_l) * BT);
    A16(rs.scores_f16, sc_tile_elems);
    A16(rs.scores_s, sc_tile_elems);
    A32(rs.scores_f32, sc_tile_elems);
    A32(rs.probs_f32, sc_tile_elems);
    A16(rs.probs_f16, sc_tile_elems);
    A16(rs.attn_b, static_cast<size_t>(qdim_l) * BT);
    A16(rs.qsa_gate_sig, static_cast<size_t>(qdim_l) * BT);
    A16(rs.attn_gated, static_cast<size_t>(qdim_l) * BT);
    A16(rs.ple_emb_dev, static_cast<size_t>(H) * BT);
    A16(rs.ple_key_out, static_cast<size_t>(W) * BT);
    A16(rs.ple_value_out, static_cast<size_t>(H) * BT);
    A16(rs.ple_delta_dev, static_cast<size_t>(W));
    A16(rs.logits_local, static_cast<size_t>(rs.vocab_l) * BT);
    A16(rs.logits_topk_val, BT * 2u);
    if (!rs.logits_topk_idx.alloc(BT * 2u * 8u))
        throw std::runtime_error("alloc failed");
    A16(rs.embed_stage, static_cast<size_t>(W) * BT);
    A32(rs.attn_mask_dev, sc_tile_elems);
    if (!rs.kv_idx_i32.alloc(static_cast<size_t>(nkv_l) * 3u * 4u * BT))
        throw std::runtime_error("alloc failed");
    A32(rs.scores_masked_f32, sc_tile_elems);

    // Phase 4 device PLE buffers (used when W4A8 path is active)
    if (ple_enabled && rs.moe_w4a8) {
        up_f32_raw(rs.ple_d_norm_key, ple_norm_key);
        up_f32_raw(rs.ple_d_norm_query, ple_norm_query);
        up_f32_raw(rs.ple_d_norm_conv, ple_norm_conv);
        std::vector<float> w0(static_cast<size_t>(W)), w1(w0.size()), w2(w0.size()), w3(w0.size());
        for (int ch = 0; ch < W; ++ch) {
            w0[static_cast<size_t>(ch)] = ple_conv_w[static_cast<size_t>(ch) * 4 + 0];
            w1[static_cast<size_t>(ch)] = ple_conv_w[static_cast<size_t>(ch) * 4 + 1];
            w2[static_cast<size_t>(ch)] = ple_conv_w[static_cast<size_t>(ch) * 4 + 2];
            w3[static_cast<size_t>(ch)] = ple_conv_w[static_cast<size_t>(ch) * 4 + 3];
        }
        up_f32_raw(rs.ple_d_w0, w0);
        up_f32_raw(rs.ple_d_w1, w1);
        up_f32_raw(rs.ple_d_w2, w2);
        up_f32_raw(rs.ple_d_w3, w3);
        A32(rs.ple_d_hist, static_cast<size_t>(slots) * static_cast<size_t>(ple_hist_len) *
                               static_cast<size_t>(W));
        if (!rs.alt_ple_hist.alloc(kAltMaxSnaps * slot0_ple_bytes))
            throw std::runtime_error("alt ple hist alloc failed");
        A32(rs.ple_d_hist_shift, static_cast<size_t>(8) * static_cast<size_t>(W));
        A32(rs.ple_d_stack_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_key_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_kp_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_qn_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_G_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_N_f32, (static_cast<size_t>(ple_hist_len) + BT) * static_cast<size_t>(W));
        A32(rs.ple_d_tmp_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_tmp2_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_acc0_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_acc1_f32, BT * static_cast<size_t>(W));
        A32(rs.ple_d_val_f32, BT * static_cast<size_t>(H));
        A16(rs.ple_d_delta_f16, BT * static_cast<size_t>(W));
        A32(rs.ple_d_s0_f32, BT * static_cast<size_t>(S));
        A32(rs.ple_d_s1_f32, BT * static_cast<size_t>(S));
        A32(rs.ple_d_s2_f32, BT * static_cast<size_t>(S));
        A32(rs.ple_d_s3_f32, BT * static_cast<size_t>(S));
        up_f32_raw(rs.ple_d_ones4_f32, std::vector<float>(BT * static_cast<size_t>(S), 1.0f));
        up_f32_raw(rs.ple_d_eps4_f32,
                   std::vector<float>(BT * static_cast<size_t>(S), static_cast<float>(rms_eps)));
        for (int s = 0; s < kMaxCkpt; ++s) {
            if (!rs.ckpt_ple[static_cast<size_t>(s)].alloc(slot0_ple_bytes))
                throw std::runtime_error("ckpt alloc failed");
        }
    }

    // Phase 3 W4A8 MoE scratch
    if (rs.moe_w4a8) {
        const size_t E = static_cast<size_t>(rs.E_moe);
        const size_t K = static_cast<size_t>(rs.K_moe);
        const size_t tk = static_cast<size_t>(rs.topk_moe);
        const size_t Wml = static_cast<size_t>(rs.Wm_l);
        const size_t SWl = static_cast<size_t>(rs.SW_l);
        const size_t Ngu = static_cast<size_t>(rs.N_gu);
        auto Araw = [&](DevMem& m, size_t bytes) {
            if (!m.alloc(bytes)) throw std::runtime_error("w4a8 scratch alloc failed");
        };
        const size_t M2 = BT;
        A16(rs.moe_router_f16, E * M2);
        A32(rs.moe_router_f32, E * M2);
        A32(rs.moe_probs_f32, E * M2);
        A32(rs.moe_topk_vals_f32, tk * M2);
        Araw(rs.moe_topk_idx_i64, tk * M2 * 8u);
        Araw(rs.moe_topk_idx_i32, tk * M2 * 4u);
        A32(rs.moe_sum_f32, M2);
        A32(rs.moe_w_f32, tk * M2);
        Araw(rs.moe_x_low, (K / 2u) * M2);
        Araw(rs.moe_x_high, (K / 2u) * M2);
        A32(rs.moe_x_scale, (K / 128u) * 8u * M2);
        A32(rs.moe_x_sum, (K / 128u) * 8u * M2);
        // Phase 14: grouped W4A8 MoE prefill scratch (up to tk * M2 routes)
        Araw(rs.moe_gx_low, tk * (K / 2u) * M2);
        Araw(rs.moe_gx_high, tk * (K / 2u) * M2);
        A32(rs.moe_gx_scale, tk * (K / 128u) * 8u * M2);
        A32(rs.moe_gx_sum, tk * (K / 128u) * 8u * M2);
        Araw(rs.moe_sorted_tok_i32, tk * M2 * 4u);
        Araw(rs.moe_inv_perm_i32, tk * M2 * 4u);
        Araw(rs.moe_group_ends_i64, E * 8u);
        rs.host_moe_topk_idx.resize(tk * M2);
        rs.host_moe_sorted_tok.resize(tk * M2);
        rs.host_moe_inv_perm.resize(tk * M2);
        rs.host_moe_group_ends.resize(E);
        rs.host_moe_counts.resize(E);
        rs.host_moe_cursor.resize(E);
        A16(rs.moe_gu_out, tk * Ngu * M2);
        Araw(rs.moe_d_low, tk * Wml / 2u * M2);
        Araw(rs.moe_d_high, tk * Wml / 2u * M2);
        A32(rs.moe_d_scale, tk * (Wml / 128u) * 8u * M2);
        A32(rs.moe_d_sum, tk * (Wml / 128u) * 8u * M2);
        A16(rs.moe_down_out_f16, tk * K * M2);
        A32(rs.moe_routed_f32, tk * K * M2);
        A32(rs.moe_weighted_f32, tk * K * M2);
        A32(rs.moe_routed_sum_f32, K * M2);
        A16(rs.moe_routed_sum_f16, K * M2);
        A16(rs.moe_sgu_out, 2u * SWl * M2);
        A16(rs.moe_sg_silu, SWl * M2);
        A16(rs.moe_sh_act, SWl * M2);
        A16(rs.moe_sd_out, K * M2);
        A16(rs.moe_sgin_f16, 16u * M2);
        A32(rs.moe_sgin_f32, 16u * M2);
        A32(rs.moe_sgin_sig_f32, 16u * M2);
        A16(rs.moe_sgin_sig_f16, 16u * M2);
        A16(rs.moe_shared_scaled, K * M2);
        A16(rs.moe_chunk_a, K * M2);
        A16(rs.moe_chunk_b, K * M2);

        // Phase 7 generic row-batch scratch: dynamic-slot KV gather targets
        // (shared fixed scratch across QSA layers), PLE history gather/scatter
        // blocks and per-step GDN compaction buffers.
        const size_t kv_rows = static_cast<size_t>(nkv_l) * static_cast<size_t>(slots);
        const size_t kv_cols = static_cast<size_t>(max_seq) * static_cast<size_t>(hd_q);
        A16(rs.row_kv_k, kv_rows * kv_cols);
        A16(rs.row_kv_v, kv_rows * kv_cols);
        if (rs.kv_i8) {
            const size_t max_rows_q = static_cast<size_t>(kMaxBatch) * static_cast<size_t>(nkv_l);
            Araw(rs.kv_q_i8_tmp, max_rows_q * static_cast<size_t>(hd_q));
            A32(rs.kv_s_f32_tmp, max_rows_q);
            A16(rs.kv_s_f16_tmp, max_rows_q);
            Araw(rs.row_kv_i8_tmp, kv_rows * kv_cols);
            A16(rs.row_kv_s_tmp, kv_rows * static_cast<size_t>(max_seq));
            A16(rs.row_kv_vs_tmp, kv_rows * static_cast<size_t>(max_seq));
        }
        Araw(rs.kv_gather_idx_i32, kv_rows * 4u);
        Araw(rs.kv_gather_idx_win_i32, kv_rows * static_cast<size_t>(max_seq) * 4u);
        if (ple_enabled) {
            A32(rs.row_ple_hist,
                static_cast<size_t>(slots) * static_cast<size_t>(ple_hist_len) *
                    static_cast<size_t>(W));
            Araw(rs.ple_hist_idx_i32,
                 static_cast<size_t>(slots) * static_cast<size_t>(ple_hist_len) * 4u);
        }
        A16(rs.gdn_step_q, static_cast<size_t>(slots) * static_cast<size_t>(kd_l));
        A16(rs.gdn_step_k, static_cast<size_t>(slots) * static_cast<size_t>(kd_l));
        A16(rs.gdn_step_v, static_cast<size_t>(slots) * static_cast<size_t>(vd_l));
        A16(rs.gdn_step_beta, static_cast<size_t>(slots) * static_cast<size_t>(nv_l));
        A32(rs.gdn_step_g, static_cast<size_t>(slots) * static_cast<size_t>(nv_l));
        A16(rs.gdn_step_out, static_cast<size_t>(slots) * static_cast<size_t>(vd_l));
        // Phase 7 Core-2: per-step conv buffers + staged group slot ids.
        A16(rs.gdn_step_conv_in, static_cast<size_t>(slots) * static_cast<size_t>(rs.C_conv_l));
        A16(rs.gdn_step_conv_out, static_cast<size_t>(slots) * static_cast<size_t>(rs.C_conv_l));
        Araw(rs.group_slots_i32, static_cast<size_t>(kMaxBatch) * 4u);
    }

    // --- host scratch ---------------------------------------------------------
    rs.host_mixed_h.assign(static_cast<size_t>(H), 0);
    rs.host_logits_h.assign(static_cast<size_t>(rs.vocab_l) * static_cast<size_t>(kMaxBatch), 0);
    rs.host_logits_topk_val.assign(static_cast<size_t>(kMaxBatch) * 2u, 0);
    rs.host_logits_topk_idx.assign(static_cast<size_t>(kMaxBatch) * 2u, 0);
    rs.host_stack_h.assign(static_cast<size_t>(W) * static_cast<size_t>(kMaxBatch), 0);
    rs.host_ple_stack_h.assign(static_cast<size_t>(W), 0);
    rs.host_ple_key_h.assign(static_cast<size_t>(W), 0);
    rs.host_ple_val_h.assign(static_cast<size_t>(H), 0);
    rs.host_ple_delta_h.assign(static_cast<size_t>(W), 0);
    rs.ple_stack_f.assign(static_cast<size_t>(W), 0.0f);
    rs.ple_key_f.assign(static_cast<size_t>(W), 0.0f);
    rs.ple_val_f.assign(static_cast<size_t>(H), 0.0f);
    rs.ple_delta_f.assign(static_cast<size_t>(W), 0.0f);
    rs.ple_kp.assign(static_cast<size_t>(W), 0.0f);
    rs.ple_qn.assign(static_cast<size_t>(W), 0.0f);
    rs.ple_G.assign(static_cast<size_t>(W), 0.0f);
    rs.ple_N.assign(static_cast<size_t>(W), 0.0f);
    if (rs.mtp) {
        rs.host_mtp_sample_h.assign(static_cast<size_t>(H) * static_cast<size_t>(kMaxBatch), 0);
        rs.host_mtp_multi_h.assign(static_cast<size_t>(W) * static_cast<size_t>(kMaxBatch), 0);
    }

    // state snapshots for ACLGraph warm-up restore (slot 0 only; the legacy
    // T=1/T=2 graphs operate on slot 0)
    if (graph_active) {
        rs.gconv_snap.resize(static_cast<size_t>(n_gdn));
        for (int g = 0; g < n_gdn; ++g) {
            if (!rs.gconv_snap[static_cast<size_t>(g)].alloc(slot0_gconv_bytes))
                throw std::runtime_error("snapshot alloc failed");
        }
        rs.gdn_snap.resize(static_cast<size_t>(n_gdn));
        for (int g = 0; g < n_gdn; ++g) {
            if (!rs.gdn_snap[static_cast<size_t>(g)].alloc(slot0_gdn_bytes))
                throw std::runtime_error("snapshot alloc failed");
        }
        if (ple_enabled && rs.moe_w4a8) {
            if (!rs.ple_hist_snap.alloc(slot0_ple_bytes))
                throw std::runtime_error("snapshot alloc failed");
        }
        if (batch_bucket > 0) {
            // full per-slot state snapshots for batch-graph warm-up/capture
            rs.full_gconv_snap.resize(static_cast<size_t>(n_gdn));
            rs.full_gdn_snap.resize(static_cast<size_t>(n_gdn));
            for (int g = 0; g < n_gdn; ++g) {
                if (!rs.full_gconv_snap[static_cast<size_t>(g)].alloc(
                        rs.gconv_state[static_cast<size_t>(g)].bytes()) ||
                    !rs.full_gdn_snap[static_cast<size_t>(g)].alloc(
                        rs.gdn_state[static_cast<size_t>(g)].bytes()))
                    throw std::runtime_error("full snapshot alloc failed");
            }
            if (ple_enabled && rs.moe_w4a8) {
                if (!rs.full_ple_snap.alloc(rs.ple_d_hist.bytes()))
                    throw std::runtime_error("full snapshot alloc failed");
            }
        }
    }

    // zero persistent state / KV cache on the rank stream (ordered before use)
    aclrtStream st = tp.stream(r);
    for (auto& m : rs.gconv_state) m.zero_async(st);
    for (auto& m : rs.gdn_state) m.zero_async(st);
    for (auto& m : rs.kv_k) m.zero_async(st);
    for (auto& m : rs.kv_v) m.zero_async(st);
    if (rs.kv_i8) {
        for (auto& m : rs.kv_ks) m.zero_async(st);
        for (auto& m : rs.kv_vs) m.zero_async(st);
    }
    if (ple_enabled && rs.moe_w4a8) rs.ple_d_hist.zero_async(st);
    if (rs.mtp) {
        rs.mtp_kv_k.zero_async(st);
        rs.mtp_kv_v.zero_async(st);
        if (rs.kv_i8) {
            rs.mtp_kv_ks.zero_async(st);
            rs.mtp_kv_vs.zero_async(st);
        }
    }

    ranks[r] = std::move(rsp);
}

// ===========================================================================
// Impl: device operator helpers
// ===========================================================================

bool DeviceQwen4Executor::Impl::fail(RankState& rs, const char* what) {
    LOG_ERROR(std::string("qwen4_device: ") + what + " failed");
    rs.err = true;
    return false;
}

bool DeviceQwen4Executor::Impl::matmul_run(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                           const DevMatW& m, void* x, void* out, int64_t M) {
    bool ok;
    if (m.w8a8) {
        ok = op_matmul_w8a8_nz(st, ws, x, m.w.ptr(), m.scale.ptr(), rs.qx_int8.ptr(),
                               rs.xs_f32.ptr(), out, M, m.K, m.N);
    } else {
        ok = op_matmul_fp16_nz(st, ws, x, m.w.ptr(), out, M, m.K, m.N);
    }
    return ok ? true : fail(rs, "matmul");
}

bool DeviceQwen4Executor::Impl::rmsnorm_run(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                            void* x, void* gamma, void* out, int64_t rows,
                                            int64_t dim, double eps) {
    if (rows <= 0) return true;
    const bool ok = op_rmsnorm(st, ws, x, gamma, out, rs.rstd_scratch.ptr(), rows, dim, eps,
                               ACL_FLOAT16);
    return ok ? true : fail(rs, "rmsnorm");
}

bool DeviceQwen4Executor::Impl::ensure_hc_fused(RankState& rs) {
    const char* env = std::getenv("PROTO_HC_FUSED");
    if (env && env[0] == '0') return false;
    if (rs.hc_fused_tried) return rs.hc_fused_ok;
    rs.hc_fused_tried = true;
    const char* obj = std::getenv("PROTO_HC_FUSED_OBJ");
    if (!obj || !obj[0]) obj = "/root/llm/build-ascend310p-native/artifacts/hc_fused.o";
    if (aclrtBinaryLoadFromFile(obj, nullptr, &rs.hc_fused_bin) != ACL_SUCCESS) return false;
    if (aclrtBinaryGetFunction(rs.hc_fused_bin, "hc_norm_mul_f16", &rs.hc_norm_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.hc_fused_bin, "hc_lo_inj_silu_f16", &rs.hc_lo_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.hc_fused_bin, "hc_gate_mix_reduce_f16", &rs.hc_gate_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.hc_fused_bin, "hc_write_fused_f16", &rs.hc_write_fn) != ACL_SUCCESS) {
        return false;
    }
    rs.hc_fused_ok = true;
    LOG_INFO(std::string("qwen4_device: hc_fused loaded from ") + obj);
    return true;
}

bool DeviceQwen4Executor::Impl::ensure_gdn_fused(RankState& rs) {
    const char* env = std::getenv("PROTO_GDN_FUSED");
    if (env && env[0] == '0') return false;
    if (rs.gdn_fused_tried) return rs.gdn_fused_ok;
    rs.gdn_fused_tried = true;
    const char* obj = std::getenv("PROTO_GDN_FUSED_OBJ");
    if (!obj || !obj[0]) obj = "/root/llm/build-ascend310p-native/artifacts/gdn_fused.o";
    if (aclrtBinaryLoadFromFile(obj, nullptr, &rs.gdn_fused_bin) != ACL_SUCCESS) return false;
    if (aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_conv1d_prefill_f16", &rs.gdn_conv_pf_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_conv1d_alt_f16", &rs.gdn_conv_alt_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_split_l2norm_f16", &rs.gdn_split_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_gate_ba_f16", &rs.gdn_gate_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_out_norm_z_f16", &rs.gdn_out_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_out_norm_z_transposed_f16", &rs.gdn_out_tr_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.gdn_fused_bin, "gdn_alt_snap_f16", &rs.gdn_snap_fn) != ACL_SUCCESS) {
        return false;
    }
    rs.gdn_fused_ok = true;
    LOG_INFO(std::string("qwen4_device: gdn_fused loaded from ") + obj);
    return true;
}

bool DeviceQwen4Executor::Impl::ensure_qm_fused(RankState& rs) {
    if (!qm_fused_env_enabled()) return false;
    if (rs.qm_fused_tried) return rs.qm_fused_ok;
    rs.qm_fused_tried = true;
    const char* obj = std::getenv("PROTO_QM_FUSED_OBJ");
    if (!obj || !obj[0]) obj = "/root/llm/build-ascend310p-native/artifacts/qsa_moe_fused.o";
    if (aclrtBinaryLoadFromFile(obj, nullptr, &rs.qm_fused_bin) != ACL_SUCCESS) return false;
    if (aclrtBinaryGetFunction(rs.qm_fused_bin, "qsa_qknorm_rope_f16", &rs.qsa_qkn_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.qm_fused_bin, "qsa_gate_mul_f16", &rs.qsa_gate_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.qm_fused_bin, "moe_shared_swiglu_f16", &rs.moe_shswi_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.qm_fused_bin, "moe_weighted_combine_f16", &rs.moe_cb_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.qm_fused_bin, "moe_weighted_combine_indexed_f16", &rs.moe_cb_idx_fn) != ACL_SUCCESS ||
        aclrtBinaryGetFunction(rs.qm_fused_bin, "qsa_kv_gather_i8_f16", &rs.qsa_kv_fn) != ACL_SUCCESS) {
        return false;
    }
    rs.qm_fused_ok = true;
    LOG_INFO(std::string("qwen4_device: qsa_moe_fused loaded from ") + obj);
    return true;
}

bool DeviceQwen4Executor::Impl::hc_read(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                        const HcDevW& hc, bool has_inject, void* stack_ptr,
                                        void* mixed_out, void* inject_out) {
    const int Sn = S;
    const bool fused = ensure_hc_fused(rs);
    if (fused) {
        if (!launch_hc_norm(rs.hc_norm_fn, st, stack_ptr, hc.norm.ptr(), rs.xn.ptr(), 1,
                            static_cast<float>(rms_eps)))
            return fail(rs, "hc_norm_mul_f16");
    } else {
        if (!rmsnorm_run(rs, st, ws, stack_ptr, rs.ones_h.ptr(), rs.xn_unit.ptr(), Sn, H, rms_eps))
            return false;
        if (!op_mul(st, ws, rs.xn_unit.ptr(), hc.norm.ptr(), rs.xn.ptr(), {Sn, H}, {Sn, H},
                    {Sn, H}, ACL_FLOAT16))
            return fail(rs, "op_mul(hc norm)");
    }
    if (!matmul_run(rs, st, ws, hc.down_inj, rs.xn.ptr(), rs.hc_down_out.ptr(), 1)) return false;
    if (fused) {
        void* inj_dst = inject_out ? inject_out : rs.inject_buf.ptr();
        if (!launch_hc_lo_inj(rs.hc_lo_fn, st, rs.hc_down_out.ptr(), rs.lo_b.ptr(), inj_dst,
                              1, static_cast<int64_t>(hc.down_inj.N), Rr,
                              has_inject ? 1 : 0))
            return fail(rs, "hc_lo_inj_silu_f16");
    } else {
        if (!op_muls(st, ws, rs.hc_down_out.ptr(), 1.0f / static_cast<float>(Sn), rs.lo_a.ptr(),
                     {Rr}, ACL_FLOAT16))
            return fail(rs, "op_muls(hc lo)");
        if (!op_silu(st, ws, rs.lo_a.ptr(), rs.lo_b.ptr(), {Rr}, ACL_FLOAT16))
            return fail(rs, "op_silu(hc lo)");
        if (has_inject) {
            void* inj_src = off16(rs.hc_down_out.ptr(), Rr);
            if (!op_muls(st, ws, inj_src, 1.0f / static_cast<float>(Sn), rs.inject_buf.ptr(),
                         {Sn}, ACL_FLOAT16))
                return fail(rs, "op_muls(hc inject)");
            if (!op_sigmoid(st, ws, rs.inject_buf.ptr(), rs.lo_a.ptr(), {Sn}, ACL_FLOAT16))
                return fail(rs, "op_sigmoid(hc inject)");
            if (!op_muls(st, ws, rs.lo_a.ptr(), 2.0f, inject_out, {Sn}, ACL_FLOAT16))
                return fail(rs, "op_muls(hc inject2)");
        }
    }
    if (!matmul_run(rs, st, ws, hc.up, rs.lo_b.ptr(), rs.hc_gate_raw.ptr(), 1)) return false;
    if (fused) {
        if (!launch_hc_gate(rs.hc_gate_fn, st, rs.hc_gate_raw.ptr(), rs.xn.ptr(), mixed_out, 1))
            return fail(rs, "hc_gate_mix_reduce_f16");
        return true;
    }
    if (!op_sigmoid(st, ws, rs.hc_gate_raw.ptr(), rs.hc_gate.ptr(), {Sn, H}, ACL_FLOAT16))
        return fail(rs, "op_sigmoid(hc gate)");
    if (!op_mul(st, ws, rs.hc_gate.ptr(), rs.xn.ptr(), rs.hc_prod.ptr(), {Sn, H}, {Sn, H},
                {Sn, H}, ACL_FLOAT16))
        return fail(rs, "op_mul(hc mix)");
    if (!op_add(st, ws, rs.hc_prod.ptr(), off16(rs.hc_prod.ptr(), H), mixed_out, {H},
                ACL_FLOAT16))
        return fail(rs, "op_add(hc sum01)");
    if (!op_add(st, ws, off16(rs.hc_prod.ptr(), 2 * H), off16(rs.hc_prod.ptr(), 3 * H),
                rs.xn.ptr(), {H}, ACL_FLOAT16))
        return fail(rs, "op_add(hc sum23)");
    if (!op_add(st, ws, mixed_out, rs.xn.ptr(), rs.hc_gate_raw.ptr(), {H}, ACL_FLOAT16))
        return fail(rs, "op_add(hc sum)");
    if (!op_muls(st, ws, rs.hc_gate_raw.ptr(), 1.0f / static_cast<float>(Sn), mixed_out, {H},
                 ACL_FLOAT16))
        return fail(rs, "op_muls(hc mix)");
    return true;
}

bool DeviceQwen4Executor::Impl::hc_write(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                         void* stack_ptr, void* y_ptr, void* inject_ptr) {
    const int other = rs.stack_cur ^ 1;
    if (ensure_hc_fused(rs)) {
        if (!launch_hc_write(rs.hc_write_fn, st, stack_ptr, y_ptr, inject_ptr,
                             rs.stack_buf[other].ptr(), 1))
            return fail(rs, "hc_write_fused_f16");
        rs.stack_cur = other;
        return true;
    }
    if (!op_mul(st, ws, y_ptr, inject_ptr, rs.hc_delta.ptr(), {1, H}, {S, 1}, {S, H},
                ACL_FLOAT16))
        return fail(rs, "op_mul(hc write)");
    if (!op_add(st, ws, stack_ptr, rs.hc_delta.ptr(), rs.stack_buf[other].ptr(), {S, H},
                ACL_FLOAT16))
        return fail(rs, "op_add(hc write)");
    rs.stack_cur = other;
    return true;
}

bool DeviceQwen4Executor::Impl::hc_write_bufs(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                              DevMem* bufs, int& cur, void* y_ptr,
                                              void* inject_ptr) {
    const int other = cur ^ 1;
    if (ensure_hc_fused(rs)) {
        if (!launch_hc_write(rs.hc_write_fn, st, bufs[cur].ptr(), y_ptr, inject_ptr,
                             bufs[other].ptr(), 1))
            return fail(rs, "hc_write_fused_f16");
        cur = other;
        return true;
    }
    if (!op_mul(st, ws, y_ptr, inject_ptr, rs.hc_delta.ptr(), {1, H}, {S, 1}, {S, H},
                ACL_FLOAT16))
        return fail(rs, "op_mul(hc write)");
    if (!op_add(st, ws, bufs[cur].ptr(), rs.hc_delta.ptr(), bufs[other].ptr(), {S, H},
                ACL_FLOAT16))
        return fail(rs, "op_add(hc write)");
    cur = other;
    return true;
}
// ------------------------------------------------------------------- GDN
bool DeviceQwen4Executor::Impl::hc_read_T(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                          const HcDevW& hc, bool has_inject, void* stack_ptr,
                                          void* mixed_out, void* inject_out, int Tb) {
    const int Sn = S;
    const float inv_s = 1.0f / static_cast<float>(Sn);
    const int Npad = static_cast<int>(hc.down_inj.N);
    const int64_t Tb64 = Tb;
    const bool fused = ensure_hc_fused(rs);
    if (fused) {
        if (!launch_hc_norm(rs.hc_norm_fn, st, stack_ptr, hc.norm.ptr(), rs.xn.ptr(), Tb64,
                            static_cast<float>(rms_eps)))
            return fail(rs, "hc_norm_mul_f16");
    } else {
        if (!rmsnorm_run(rs, st, ws, stack_ptr, rs.ones_h.ptr(), rs.xn_unit.ptr(), Tb * Sn, H,
                         rms_eps))
            return false;
        if (!op_mul_v(st, ws, nd_dense(rs.xn_unit.ptr(), {Tb64, Sn, H}),
                      nd_dense(hc.norm.ptr(), {1, Sn, H}),
                      nd_dense(rs.xn.ptr(), {Tb64, Sn, H}), ACL_FLOAT16))
            return fail(rs, "op_mul(hc norm T)");
    }
    if (!matmul_run(rs, st, ws, hc.down_inj, rs.xn.ptr(), rs.hc_down_out.ptr(), Tb)) return false;
    if (fused) {
        void* inj_dst = inject_out ? inject_out : rs.inject_buf.ptr();
        if (!launch_hc_lo_inj(rs.hc_lo_fn, st, rs.hc_down_out.ptr(), rs.lo_b.ptr(), inj_dst,
                              Tb64, Npad, Rr, has_inject ? 1 : 0))
            return fail(rs, "hc_lo_inj_silu_f16");
    } else {
        if (!op_muls_v(st, ws,
                       nd_strided(rs.hc_down_out.ptr(), {Tb64, Rr}, {Npad, 1}, {Tb64, Npad}, 0),
                       inv_s, nd_dense(rs.lo_a.ptr(), {Tb64, Rr}), ACL_FLOAT16))
            return fail(rs, "op_muls(hc lo T)");
        if (has_inject) {
            if (!op_muls_v(st, ws,
                           nd_strided(rs.hc_down_out.ptr(), {Tb64, Sn}, {Npad, 1},
                                      {Tb64, Npad}, Rr),
                           inv_s, nd_dense(rs.inject_buf.ptr(), {Tb64, Sn}), ACL_FLOAT16))
                return fail(rs, "op_muls(hc inject T)");
            if (!op_sigmoid_v(st, ws, nd_dense(rs.inject_buf.ptr(), {Tb64, Sn}),
                              nd_dense(rs.hc_delta.ptr(), {Tb64, Sn}), ACL_FLOAT16))
                return fail(rs, "op_sigmoid(hc inject T)");
            if (!op_muls_v(st, ws, nd_dense(rs.hc_delta.ptr(), {Tb64, Sn}), 2.0f,
                           nd_dense(rs.inject_buf.ptr(), {Tb64, Sn}), ACL_FLOAT16))
                return fail(rs, "op_muls(hc inject2 T)");
        }
        if (!op_silu(st, ws, rs.lo_a.ptr(), rs.lo_b.ptr(), {Tb, Rr}, ACL_FLOAT16))
            return fail(rs, "op_silu(hc lo T)");
    }
    if (!matmul_run(rs, st, ws, hc.up, rs.lo_b.ptr(), rs.hc_gate_raw.ptr(), Tb)) return false;
    if (fused) {
        if (!launch_hc_gate(rs.hc_gate_fn, st, rs.hc_gate_raw.ptr(), rs.xn.ptr(), mixed_out, Tb64))
            return fail(rs, "hc_gate_mix_reduce_f16");
        (void)inject_out;
        return true;
    }
    if (!op_sigmoid(st, ws, rs.hc_gate_raw.ptr(), rs.hc_gate.ptr(), {Tb, W}, ACL_FLOAT16))
        return fail(rs, "op_sigmoid(hc gate T)");
    if (!op_mul(st, ws, rs.hc_gate.ptr(), rs.xn.ptr(), rs.hc_prod.ptr(), {Tb, W}, {Tb, W},
                {Tb, W}, ACL_FLOAT16))
        return fail(rs, "op_mul(hc mix T)");
    auto pv = [&](int s) {
        return nd_strided(rs.hc_prod.ptr(), {Tb64, H}, {W, 1}, {Tb64, W}, s * H);
    };
    if (!op_add_v(st, ws, pv(0), pv(1), nd_dense(mixed_out, {Tb64, H}), ACL_FLOAT16))
        return fail(rs, "op_add(hc sum01 T)");
    if (!op_add_v(st, ws, pv(2), pv(3), nd_dense(rs.xn.ptr(), {Tb64, H}), ACL_FLOAT16))
        return fail(rs, "op_add(hc sum23 T)");
    if (!op_add_v(st, ws, nd_dense(mixed_out, {Tb64, H}),
                  nd_dense(rs.xn.ptr(), {Tb64, H}),
                  nd_dense(rs.hc_gate_raw.ptr(), {Tb64, H}), ACL_FLOAT16))
        return fail(rs, "op_add(hc sum T)");
    if (!op_muls_v(st, ws, nd_dense(rs.hc_gate_raw.ptr(), {Tb64, H}), inv_s,
                   nd_dense(mixed_out, {Tb64, H}), ACL_FLOAT16))
        return fail(rs, "op_muls(hc mix T)");
    (void)inject_out;
    return true;
}

bool DeviceQwen4Executor::Impl::hc_write_T(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                           void* stack_cur, void* stack_other, void* y_ptr,
                                           void* inject_ptr, int Tb) {
    const int64_t Tb64 = Tb;
    if (ensure_hc_fused(rs)) {
        if (!launch_hc_write(rs.hc_write_fn, st, stack_cur, y_ptr, inject_ptr, stack_other, Tb64))
            return fail(rs, "hc_write_fused_f16");
        return true;
    }
    if (!op_mul_v(st, ws, nd_dense(y_ptr, {Tb64, 1, H}),
                  nd_dense(inject_ptr, {Tb64, S, 1}),
                  nd_dense(rs.hc_delta.ptr(), {Tb64, S, H}), ACL_FLOAT16))
        return fail(rs, "op_mul(hc write T)");
    if (!op_add_v(st, ws, nd_dense(stack_cur, {Tb64, W}),
                  nd_dense(rs.hc_delta.ptr(), {Tb64, W}),
                  nd_dense(stack_other, {Tb64, W}), ACL_FLOAT16))
        return fail(rs, "op_add(hc write T)");
    return true;
}
bool DeviceQwen4Executor::Impl::gdn_forward_T(RankState& rs, int r, int gidx, void* x, int Tb,
                                              aclrtStream st, DevWorkspace& ws) {
    GdnDevW& gw = rs.gdn[static_cast<size_t>(gidx)];
    const int nk_l = rs.nk_l, nv_l = rs.nv_l, kd_l = rs.kd_l, vd_l = rs.vd_l;
    const int Cc = rs.C_conv_l;
    const int Nqkv = 2 * kd_l + 2 * vd_l;
    if (!matmul_run(rs, st, ws, gw.qkvz, x, rs.gdn_qkvz_out.ptr(), Tb)) return false;
    if (!matmul_run(rs, st, ws, gw.ba, x, rs.gdn_ba_out.ptr(), Tb)) return false;
    static const bool kVecTBody = []() {
        const char* e = std::getenv("PROTO_VEC_T_BODY");
        return !(e && e[0] == '0');
    }();
    const int64_t Tb64 = Tb;
    const bool fused_gdn = ensure_gdn_fused(rs) && nk_l == 8 && nv_l == 16 && dh == 128 && Cc == 4096;
    if (fused_gdn && Tb >= 32) {
        if (!launch_gdn_conv1d_prefill(rs.gdn_conv_pf_fn, st, rs.gdn_qkvz_out.ptr(),
                                       gw.conv_w.ptr(),
                                       rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                                       rs.gdn_conv_out.ptr(), Tb64, 0, Nqkv))
            return fail(rs, "gdn_conv1d_prefill_f16 T");
    } else if (fused_gdn && Tb >= 2 && Tb <= 8) {
        if (!launch_gdn_conv1d_alt(rs.gdn_conv_alt_fn, st, rs.gdn_qkvz_out.ptr(),
                                   gw.conv_w.ptr(),
                                   rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                                   rs.conv_idx_i32.ptr(), rs.gdn_conv_out.ptr(),
                                   rs.alt_gconv[static_cast<size_t>(gidx)].ptr(),
                                   1, Tb64, Nqkv, rs.slots))
            return fail(rs, "gdn_conv1d_alt_f16 T");
    } else {
        if (kVecTBody && Tb > 1) {
            if (!op_muls_v(st, ws,
                           nd_strided(rs.gdn_qkvz_out.ptr(), {Tb64, Cc}, {Nqkv, 1}, {Tb64, Nqkv}, 0),
                           1.0f, nd_dense(rs.gdn_conv_in.ptr(), {Tb64, Cc}), ACL_FLOAT16))
                return fail(rs, "gdn conv input compact T vec");
        } else {
            for (int t = 0; t < Tb; ++t) {
                if (!op_muls(st, ws, off16(rs.gdn_qkvz_out.ptr(), static_cast<int64_t>(t) * Nqkv),
                             1.0f, off16(rs.gdn_conv_in.ptr(), static_cast<int64_t>(t) * Cc),
                             {Cc}, ACL_FLOAT16))
                    return fail(rs, "gdn conv input compact T");
            }
        }
        if (kVecTBody && Tb > 8) {
            if (!op_causal_conv1d_v310(st, ws, rs.gdn_conv_in.ptr(), gw.conv_w.ptr(), nullptr,
                                       rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                                       rs.conv_idx_i32.ptr(), rs.gdn_conv_out.ptr(), 1, Tb, Cc, 4,
                                       rs.slots, /*state_len=*/4, 1, -1))
                return fail(rs, "causal_conv1d_v310 T vec");
        } else {
            for (int t = 0; t < Tb; ++t) {
                if (!op_causal_conv1d_v310_decode(
                        st, ws, off16(rs.gdn_conv_in.ptr(), static_cast<int64_t>(t) * Cc),
                        gw.conv_w.ptr(), nullptr, rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                        rs.conv_idx_i32.ptr(),
                        off16(rs.gdn_conv_out.ptr(), static_cast<int64_t>(t) * Cc), 1, Cc, 4,
                        rs.slots))
                    return fail(rs, "causal_conv1d_v310 T");
                if (t < Tb - 1 && Tb >= 2 && Tb <= 8) {
                    if (!op_muls(st, ws, rs.gconv_state[static_cast<size_t>(gidx)].ptr(), 1.0f,
                                 off16(rs.alt_gconv[static_cast<size_t>(gidx)].ptr(),
                                       static_cast<int64_t>(t) * 4 * Cc),
                                 {4, Cc}, ACL_FLOAT16))
                        return fail(rs, "alt conv state copy");
                }
            }
        }
    }
    // compact q/k/v (conv outputs) and z (qkvz projection), l2 norm, and g/beta
    if (fused_gdn) {
        if (!launch_gdn_split_l2norm(rs.gdn_split_fn, st, rs.gdn_conv_out.ptr(), rs.gdn_l2q.ptr(),
                                     rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(), Tb64))
            return fail(rs, "gdn_split_l2norm_f16 T");
        if (!launch_gdn_gate_ba(rs.gdn_gate_fn, st, rs.gdn_ba_out.ptr(), gw.dt_bias.ptr(),
                                gw.ssm_a.ptr(), rs.gate_d_f32.ptr(), rs.gate_beta_f16.ptr(), Tb64))
            return fail(rs, "gdn_gate_ba_f16 T");
    } else if (kVecTBody && Tb > 1) {
        if (!op_muls_v(st, ws,
                       nd_strided(rs.gdn_conv_out.ptr(), {Tb64, kd_l}, {Cc, 1}, {Tb64, Cc}, 0),
                       1.0f, nd_dense(rs.gdn_bq.ptr(), {Tb64, kd_l}), ACL_FLOAT16) ||
            !op_muls_v(st, ws,
                       nd_strided(rs.gdn_conv_out.ptr(), {Tb64, kd_l}, {Cc, 1}, {Tb64, Cc}, kd_l),
                       1.0f, nd_dense(rs.gdn_bk.ptr(), {Tb64, kd_l}), ACL_FLOAT16) ||
            !op_muls_v(st, ws,
                       nd_strided(rs.gdn_conv_out.ptr(), {Tb64, vd_l}, {Cc, 1}, {Tb64, Cc},
                                  2 * kd_l),
                       1.0f, nd_dense(rs.gdn_bv.ptr(), {Tb64, vd_l}), ACL_FLOAT16) ||
            !op_muls_v(st, ws,
                       nd_strided(rs.gdn_qkvz_out.ptr(), {Tb64, vd_l}, {Nqkv, 1}, {Tb64, Nqkv},
                                  2 * kd_l + vd_l),
                       1.0f, nd_dense(rs.gdn_bz.ptr(), {Tb64, vd_l}), ACL_FLOAT16))
            return fail(rs, "gdn compact qkvz T vec");
        if (!rmsnorm_run(rs, st, ws, rs.gdn_bq.ptr(), rs.gdn_l2_gamma.ptr(), rs.gdn_l2q.ptr(),
                         Tb64 * nk_l, dh, 1e-6 / static_cast<double>(dh)))
            return false;
        if (!rmsnorm_run(rs, st, ws, rs.gdn_bk.ptr(), rs.gdn_l2_gamma.ptr(), rs.gdn_l2k.ptr(),
                         Tb64 * nk_l, dh, 1e-6 / static_cast<double>(dh)))
            return false;
        if (!op_cast_v(st, ws,
                       nd_strided(rs.gdn_ba_out.ptr(), {Tb64, nv_l}, {2 * nv_l, 1},
                                  {Tb64, 2 * nv_l}, nv_l),
                       ACL_FLOAT16, nd_dense(rs.gate_a_f32.ptr(), {Tb64, nv_l}), ACL_FLOAT) ||
            !op_add_v(st, ws, nd_dense(rs.gate_a_f32.ptr(), {Tb64, nv_l}),
                      nd_dense(gw.dt_bias.ptr(), {1, nv_l}),
                      nd_dense(rs.gate_b_f32.ptr(), {Tb64, nv_l}), ACL_FLOAT) ||
            !op_softplus(st, ws, rs.gate_b_f32.ptr(), rs.gate_c_f32.ptr(), {Tb64, nv_l},
                         ACL_FLOAT) ||
            !op_mul_v(st, ws, nd_dense(rs.gate_c_f32.ptr(), {Tb64, nv_l}),
                      nd_dense(gw.ssm_a.ptr(), {1, nv_l}),
                      nd_dense(rs.gate_d_f32.ptr(), {Tb64, nv_l}), ACL_FLOAT) ||
            !op_cast_v(st, ws,
                       nd_strided(rs.gdn_ba_out.ptr(), {Tb64, nv_l}, {2 * nv_l, 1},
                                  {Tb64, 2 * nv_l}, 0),
                       ACL_FLOAT16, nd_dense(rs.gate_a_f32.ptr(), {Tb64, nv_l}), ACL_FLOAT) ||
            !op_sigmoid_v(st, ws, nd_dense(rs.gate_a_f32.ptr(), {Tb64, nv_l}),
                          nd_dense(rs.gate_b_f32.ptr(), {Tb64, nv_l}), ACL_FLOAT) ||
            !op_cast_v(st, ws, nd_dense(rs.gate_b_f32.ptr(), {Tb64, nv_l}), ACL_FLOAT,
                       nd_dense(rs.gate_beta_f16.ptr(), {Tb64, nv_l}), ACL_FLOAT16))
            return fail(rs, "gdn gate T vec");
    } else {
        for (int t = 0; t < Tb; ++t) {
            const int64_t coff = static_cast<int64_t>(t) * Cc;
            if (!op_muls(st, ws, off16(rs.gdn_conv_out.ptr(), coff), 1.0f,
                         off16(rs.gdn_bq.ptr(), static_cast<int64_t>(t) * kd_l), {kd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact q T");
            if (!op_muls(st, ws, off16(rs.gdn_conv_out.ptr(), coff + kd_l), 1.0f,
                         off16(rs.gdn_bk.ptr(), static_cast<int64_t>(t) * kd_l), {kd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact k T");
            if (!op_muls(st, ws, off16(rs.gdn_conv_out.ptr(), coff + 2 * kd_l), 1.0f,
                         off16(rs.gdn_bv.ptr(), static_cast<int64_t>(t) * vd_l), {vd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact v T");
            if (!op_muls(st, ws,
                         off16(rs.gdn_qkvz_out.ptr(),
                               static_cast<int64_t>(t) * Nqkv + 2 * kd_l + vd_l),
                         1.0f, off16(rs.gdn_bz.ptr(), static_cast<int64_t>(t) * vd_l), {vd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact z T");
        }
        for (int t = 0; t < Tb; ++t) {
            if (!rmsnorm_run(rs, st, ws,
                             off16(rs.gdn_bq.ptr(), static_cast<int64_t>(t) * kd_l),
                             rs.gdn_l2_gamma.ptr(),
                             off16(rs.gdn_l2q.ptr(), static_cast<int64_t>(t) * kd_l), nk_l, dh,
                             1e-6 / static_cast<double>(dh)))
                return false;
            if (!rmsnorm_run(rs, st, ws,
                             off16(rs.gdn_bk.ptr(), static_cast<int64_t>(t) * kd_l),
                             rs.gdn_l2_gamma.ptr(),
                             off16(rs.gdn_l2k.ptr(), static_cast<int64_t>(t) * kd_l), nk_l, dh,
                             1e-6 / static_cast<double>(dh)))
                return false;
        }
        // g/beta per token (ba_out rows are [Tb, 2*nv_l]: [b | a])
        for (int t = 0; t < Tb; ++t) {
            const int64_t boff = static_cast<int64_t>(t) * 2 * nv_l;
            const int64_t goff = static_cast<int64_t>(t) * nv_l;
            if (!op_cast(st, ws, off16(rs.gdn_ba_out.ptr(), boff + nv_l), ACL_FLOAT16,
                         off32(rs.gate_a_f32.ptr(), goff), ACL_FLOAT, {nv_l}))
                return fail(rs, "op_cast(gdn a T)");
            if (!op_add(st, ws, off32(rs.gate_a_f32.ptr(), goff), gw.dt_bias.ptr(),
                        off32(rs.gate_b_f32.ptr(), goff), {nv_l}, ACL_FLOAT))
                return fail(rs, "op_add(gdn dt T)");
            if (!op_softplus(st, ws, off32(rs.gate_b_f32.ptr(), goff),
                             off32(rs.gate_c_f32.ptr(), goff), {nv_l}, ACL_FLOAT))
                return fail(rs, "op_softplus(gdn T)");
            if (!op_mul(st, ws, off32(rs.gate_c_f32.ptr(), goff), gw.ssm_a.ptr(),
                        off32(rs.gate_d_f32.ptr(), goff), {nv_l}, {nv_l}, {nv_l}, ACL_FLOAT))
                return fail(rs, "op_mul(gdn ssm_a T)");
            if (!op_cast(st, ws, off16(rs.gdn_ba_out.ptr(), boff), ACL_FLOAT16,
                         off32(rs.gate_a_f32.ptr(), goff), ACL_FLOAT, {nv_l}))
                return fail(rs, "op_cast(gdn b T)");
            if (!op_sigmoid(st, ws, off32(rs.gate_a_f32.ptr(), goff),
                            off32(rs.gate_b_f32.ptr(), goff), {nv_l}, ACL_FLOAT))
                return fail(rs, "op_sigmoid(gdn b T)");
            if (!op_cast(st, ws, off32(rs.gate_b_f32.ptr(), goff), ACL_FLOAT,
                         off16(rs.gate_beta_f16.ptr(), goff), ACL_FLOAT16, {nv_l}))
                return fail(rs, "op_cast(gdn beta T)");
        }
    }
    static const int kGdnPrefillChunk = []() {
        const char* e = std::getenv("PROTO_GDN_PREFILL_CHUNK");
        if (e && *e) {
            int v = std::atoi(e);
            return std::max(1, std::min(8, v));
        }
        return 8;
    }();
    if (kVecTBody && Tb > 8 && kGdnPrefillChunk > 1) {
        // Phase 15B: multi-token chunked GDN recurrent for eager c=1 prefill
        // (MAX_MTP=8 in RecurrentGatedDeltaRuleV310). Row 0 of gdn_seq_chunk_i32
        // is all zeros (slot 0); row cs is {cs,...}.
        for (int t0 = 0; t0 < Tb; t0 += kGdnPrefillChunk) {
            const int cs = std::min(kGdnPrefillChunk, Tb - t0);
            if (!op_recurrent_gdn_v310(
                    st, ws, off16(rs.gdn_l2q.ptr(), static_cast<int64_t>(t0) * kd_l),
                    off16(rs.gdn_l2k.ptr(), static_cast<int64_t>(t0) * kd_l),
                    off16(rs.gdn_bv.ptr(), static_cast<int64_t>(t0) * vd_l),
                    off16(rs.gate_beta_f16.ptr(), static_cast<int64_t>(t0) * nv_l),
                    rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                    off32(rs.gdn_seq_chunk_i32.ptr(), static_cast<int64_t>(cs) * kMaxBatch),
                    rs.gdn_seq_chunk_i32.ptr(),
                    off32(rs.gate_d_f32.ptr(), static_cast<int64_t>(t0) * nv_l), nullptr,
                    off16(rs.gdn_o_out.ptr(), static_cast<int64_t>(t0) * vd_l), cs, nk_l,
                    nv_l, dh, rs.slots, 1, 1.0f / std::sqrt(static_cast<float>(dh))))
                return fail(rs, "recurrent_gdn_v310 T chunk");
        }
    } else {
    for (int t = 0; t < Tb; ++t) {
        if (!op_recurrent_gdn_v310(
                st, ws, off16(rs.gdn_l2q.ptr(), static_cast<int64_t>(t) * kd_l),
                off16(rs.gdn_l2k.ptr(), static_cast<int64_t>(t) * kd_l),
                off16(rs.gdn_bv.ptr(), static_cast<int64_t>(t) * vd_l),
                off16(rs.gate_beta_f16.ptr(), static_cast<int64_t>(t) * nv_l),
                rs.gdn_state[static_cast<size_t>(gidx)].ptr(), rs.gdn_seq_i32.ptr(),
                rs.gdn_sidx_i32.ptr(), off32(rs.gate_d_f32.ptr(), static_cast<int64_t>(t) * nv_l),
                nullptr, off16(rs.gdn_o_out.ptr(), static_cast<int64_t>(t) * vd_l), 1, nk_l,
                nv_l, dh, rs.slots, 1, 1.0f / std::sqrt(static_cast<float>(dh))))
            return fail(rs, "recurrent_gdn_v310 T");
        if (t < Tb - 1 && Tb >= 2 && Tb <= 8) {
            // preserve post-token-t delta-rule state for keep=(t+1) rollback
            const int64_t gdn_elems = static_cast<int64_t>(nv_l) * dh * dh;
            if (!op_muls(st, ws, rs.gdn_state[static_cast<size_t>(gidx)].ptr(), 1.0f,
                         off16(rs.alt_gdn[static_cast<size_t>(gidx)].ptr(),
                               static_cast<int64_t>(t) * gdn_elems),
                         {static_cast<int64_t>(nv_l) * dh, dh}, ACL_FLOAT16))
                return fail(rs, "alt gdn state copy");
        }
    }
    }
    if (fused_gdn) {
        if (!launch_gdn_out_norm_z(rs.gdn_out_fn, st, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(),
                                   rs.gdn_qkvz_out.ptr(), rs.gdn_gs.ptr(), Tb64, Nqkv,
                                   2 * kd_l + vd_l, static_cast<float>(rms_eps)))
            return fail(rs, "gdn_out_norm_z_f16 T");
    } else {
        if (kVecTBody && Tb > 1) {
            if (!rmsnorm_run(rs, st, ws, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(), rs.gdn_rn.ptr(),
                             Tb64 * nv_l, dh, rms_eps))
                return false;
        } else {
            for (int t = 0; t < Tb; ++t) {
                if (!rmsnorm_run(rs, st, ws,
                                 off16(rs.gdn_o_out.ptr(), static_cast<int64_t>(t) * vd_l),
                                 gw.ssm_norm.ptr(),
                                 off16(rs.gdn_rn.ptr(), static_cast<int64_t>(t) * vd_l), nv_l, dh,
                                 rms_eps))
                    return false;
            }
        }
        if (!op_sigmoid(st, ws, rs.gdn_bz.ptr(), rs.gdn_zsig.ptr(), {Tb * vd_l}, ACL_FLOAT16))
            return fail(rs, "op_sigmoid(gdn z T)");
        if (!op_mul(st, ws, rs.gdn_rn.ptr(), rs.gdn_zsig.ptr(), rs.gdn_gs.ptr(), {Tb, vd_l},
                    {Tb, vd_l}, {Tb, vd_l}, ACL_FLOAT16))
            return fail(rs, "op_mul(gdn gated T)");
    }
    if (!matmul_run(rs, st, ws, gw.sout, rs.gdn_gs.ptr(), rs.y_send.ptr(), Tb)) return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(Tb), st))
        return fail(rs, "allreduce(gdn T)");
    return true;
}

// ------------------------------------------------------------------- GDN
bool DeviceQwen4Executor::Impl::gdn_forward(RankState& rs, int r, int gidx, void* x,
                                            aclrtStream st, DevWorkspace& ws) {
    GdnDevW& gw = rs.gdn[static_cast<size_t>(gidx)];
    const int nk_l = rs.nk_l, nv_l = rs.nv_l, kd_l = rs.kd_l, vd_l = rs.vd_l;
    if (!matmul_run(rs, st, ws, gw.qkvz, x, rs.gdn_qkvz_out.ptr(), 1)) return false;
    if (!matmul_run(rs, st, ws, gw.ba, x, rs.gdn_ba_out.ptr(), 1)) return false;
    if (!op_causal_conv1d_v310_decode(
            st, ws, rs.gdn_qkvz_out.ptr(), gw.conv_w.ptr(), nullptr,
            rs.gconv_state[static_cast<size_t>(gidx)].ptr(), rs.conv_idx_i32.ptr(),
            rs.gdn_conv_out.ptr(), 1, rs.C_conv_l, 4, rs.slots))
        return fail(rs, "causal_conv1d_v310");
    const bool fused_gdn = ensure_gdn_fused(rs) && nk_l == 8 && nv_l == 16 && dh == 128 && rs.C_conv_l == 4096;
    if (fused_gdn) {
        if (!launch_gdn_split_l2norm(rs.gdn_split_fn, st, rs.gdn_conv_out.ptr(), rs.gdn_l2q.ptr(),
                                     rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(), 1))
            return fail(rs, "gdn_split_l2norm_f16");
        if (!launch_gdn_gate_ba(rs.gdn_gate_fn, st, rs.gdn_ba_out.ptr(), gw.dt_bias.ptr(),
                                gw.ssm_a.ptr(), rs.gate_d_f32.ptr(), rs.gate_beta_f16.ptr(), 1))
            return fail(rs, "gdn_gate_ba_f16");
    } else {
        if (!rmsnorm_run(rs, st, ws, rs.gdn_conv_out.ptr(), rs.gdn_l2_gamma.ptr(),
                         rs.gdn_l2q.ptr(), nk_l, dh, 1e-6 / static_cast<double>(dh)))
            return false;
        if (!rmsnorm_run(rs, st, ws, off16(rs.gdn_conv_out.ptr(), kd_l),
                         rs.gdn_l2_gamma.ptr(), rs.gdn_l2k.ptr(), nk_l, dh,
                         1e-6 / static_cast<double>(dh)))
            return false;
        // g = ssm_a * softplus(a + dt_bias) in fp32 (ba_out = [b_local | a_local])
        if (!op_cast(st, ws, off16(rs.gdn_ba_out.ptr(), nv_l), ACL_FLOAT16, rs.gate_a_f32.ptr(),
                     ACL_FLOAT, {nv_l}))
            return fail(rs, "op_cast(gdn a)");
        if (!op_add(st, ws, rs.gate_a_f32.ptr(), gw.dt_bias.ptr(), rs.gate_b_f32.ptr(), {nv_l},
                    ACL_FLOAT))
            return fail(rs, "op_add(gdn dt)");
        if (!op_softplus(st, ws, rs.gate_b_f32.ptr(), rs.gate_c_f32.ptr(), {nv_l}, ACL_FLOAT))
            return fail(rs, "op_softplus(gdn)");
        if (!op_mul(st, ws, rs.gate_c_f32.ptr(), gw.ssm_a.ptr(), rs.gate_d_f32.ptr(), {nv_l},
                    {nv_l}, {nv_l}, ACL_FLOAT))
            return fail(rs, "op_mul(gdn ssm_a)");
        // beta = sigmoid(b) -> fp16
        if (!op_cast(st, ws, rs.gdn_ba_out.ptr(), ACL_FLOAT16, rs.gate_a_f32.ptr(), ACL_FLOAT,
                     {nv_l}))
            return fail(rs, "op_cast(gdn b)");
        if (!op_sigmoid(st, ws, rs.gate_a_f32.ptr(), rs.gate_b_f32.ptr(), {nv_l}, ACL_FLOAT))
            return fail(rs, "op_sigmoid(gdn b)");
        if (!op_cast(st, ws, rs.gate_b_f32.ptr(), ACL_FLOAT, rs.gate_beta_f16.ptr(), ACL_FLOAT16,
                     {nv_l}))
            return fail(rs, "op_cast(gdn beta)");
    }
    void* v_ptr = fused_gdn ? rs.gdn_bv.ptr() : off16(rs.gdn_conv_out.ptr(), 2 * kd_l);
    if (!op_recurrent_gdn_v310(st, ws, rs.gdn_l2q.ptr(), rs.gdn_l2k.ptr(), v_ptr,
                               rs.gate_beta_f16.ptr(),
                               rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                               rs.gdn_seq_i32.ptr(), rs.gdn_sidx_i32.ptr(),
                               rs.gate_d_f32.ptr(), nullptr, rs.gdn_o_out.ptr(), 1, nk_l, nv_l,
                               dh, rs.slots, 1, 1.0f / std::sqrt(static_cast<float>(dh))))
        return fail(rs, "recurrent_gdn_v310");
    if (fused_gdn) {
        if (!launch_gdn_out_norm_z(rs.gdn_out_fn, st, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(),
                                   rs.gdn_qkvz_out.ptr(), rs.gdn_gs.ptr(), 1,
                                   2 * kd_l + 2 * vd_l, 2 * kd_l + vd_l,
                                   static_cast<float>(rms_eps)))
            return fail(rs, "gdn_out_norm_z_f16");
    } else {
        if (!rmsnorm_run(rs, st, ws, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(), rs.gdn_rn.ptr(), nv_l,
                         dh, rms_eps))
            return false;
        void* z_ptr = off16(rs.gdn_qkvz_out.ptr(), 2 * kd_l + vd_l);
        if (!op_sigmoid(st, ws, z_ptr, rs.gdn_zsig.ptr(), {nv_l, dh}, ACL_FLOAT16))
            return fail(rs, "op_sigmoid(gdn z)");
        if (!op_mul(st, ws, rs.gdn_rn.ptr(), rs.gdn_zsig.ptr(), rs.gdn_gs.ptr(), {nv_l, dh},
                    {nv_l, dh}, {nv_l, dh}, ACL_FLOAT16))
            return fail(rs, "op_mul(gdn gated)");
    }
    if (!matmul_run(rs, st, ws, gw.sout, rs.gdn_gs.ptr(), rs.y_send.ptr(), 1)) return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H), st))
        return fail(rs, "allreduce(gdn)");
    return true;
}

// ------------------------------------------------------------------- QSA
static inline bool kv_scatter_maybe_i8(aclrtStream st, DevWorkspace& ws,
                                       bool kv_i8, DevMem& q_i8_tmp, DevMem& s_f32_tmp,
                                       DevMem& s_f16_tmp, DevMem& kv, DevMem* kv_s,
                                       const std::vector<int64_t>& kv_var_dims,
                                       void* idx_i32, const std::vector<int64_t>& idx_dims,
                                       void* upd_fp16, int64_t n_rows, int64_t hd) {
    if (!kv_i8) {
        return op_scatter_nd_update_fp16(st, ws, kv.ptr(), kv_var_dims, idx_i32, idx_dims,
                                         upd_fp16, {n_rows, hd});
    }
    if (!kv_s) return false;
    if (!op_dynamic_quant(st, ws, upd_fp16, q_i8_tmp.ptr(), s_f32_tmp.ptr(), n_rows, hd))
        return false;
    if (!op_cast(st, ws, s_f32_tmp.ptr(), ACL_FLOAT, s_f16_tmp.ptr(), ACL_FLOAT16, {n_rows}))
        return false;
    if (!op_scatter_nd_update_i8(st, ws, kv.ptr(), kv_var_dims, idx_i32, idx_dims,
                                 q_i8_tmp.ptr(), {n_rows, hd}))
        return false;
    const std::vector<int64_t> s_var_dims = {kv_var_dims[0], kv_var_dims[1], kv_var_dims[2]};
    return op_scatter_nd_update_fp16(st, ws, kv_s->ptr(), s_var_dims, idx_i32, idx_dims,
                                     s_f16_tmp.ptr(), {n_rows});
}

static inline bool kv_dequant_rows_i8(aclrtStream st, DevWorkspace& ws,
                                      const void* q_i8_ptr, const void* s_f16_ptr,
                                      void* out_f16_ptr, int64_t rows, int64_t hd) {
    if (!op_cast(st, ws, const_cast<void*>(q_i8_ptr), ACL_INT8, out_f16_ptr, ACL_FLOAT16,
                 {rows, hd}))
        return false;
    return op_mul(st, ws, out_f16_ptr, const_cast<void*>(s_f16_ptr), out_f16_ptr,
                  {rows, hd}, {rows, 1}, {rows, hd}, ACL_FLOAT16);
}

bool DeviceQwen4Executor::Impl::qsa_forward(RankState& rs, int r, int qidx, void* x,
                                            aclrtStream st, DevWorkspace& ws) {
    if (rs.kv_i8) {
        rs.cur_kv_ks = &rs.kv_ks[static_cast<size_t>(qidx)];
        rs.cur_kv_vs = &rs.kv_vs[static_cast<size_t>(qidx)];
    }
    return qsa_forward_core(rs, r, rs.qsa[static_cast<size_t>(qidx)],
                            rs.kv_k[static_cast<size_t>(qidx)],
                            rs.kv_v[static_cast<size_t>(qidx)], x, st, ws);
}

bool DeviceQwen4Executor::Impl::qsa_forward_core(RankState& rs, int r, const QsaDevW& qw,
                                                 DevMem& kvk, DevMem& kvv, void* x,
                                                 aclrtStream st, DevWorkspace& ws) {
    const int nq_l = rs.nq_l, nkv_l = rs.nkv_l, hd = rs.hd_q, Gq = rs.G_q;
    const int qdim_l = rs.qdim_l, kvdim_l = rs.kvdim_l;
    if (!matmul_run(rs, st, ws, qw.qkv, x, rs.qkv_out.ptr(), 1)) return false;
    if (!rmsnorm_run(rs, st, ws, rs.qkv_out.ptr(), qw.q_norm.ptr(), rs.q_norm_b.ptr(), nq_l,
                     hd, rms_eps))
        return false;
    if (!rmsnorm_run(rs, st, ws, off16(rs.qkv_out.ptr(), 2 * qdim_l), qw.k_norm.ptr(),
                     rs.k_norm_b.ptr(), nkv_l, hd, rms_eps))
        return false;
    if (!op_bmm(st, ws, rs.q_norm_b.ptr(), rs.rope_mat.ptr(), rs.q_rope_b.ptr(), 1, nq_l, hd,
                hd, false, ACL_FLOAT16))
        return fail(rs, "bmm(rope q)");
    if (!op_bmm(st, ws, rs.k_norm_b.ptr(), rs.rope_mat.ptr(), rs.k_rope_b.ptr(), 1, nkv_l,
                hd, hd, false, ACL_FLOAT16))
        return fail(rs, "bmm(rope k)");
    // Fixed-shape KV cache scatter: var [nkv_l, slots, max_seq, hd], indices
    // [nkv_l, 3] {head, slot, pos} from the fixed H2D staging buffer, updates
    // [nkv_l, hd]. Slot 0 for the legacy single-sequence graphs.
    const std::vector<int64_t> kv_var_dims = {nkv_l, rs.slots, max_seq, hd};
    const std::vector<int64_t> kv_idx_dims = {nkv_l, 3};
    const std::vector<int64_t> kv_upd_dims = {nkv_l, hd};
    if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                             kvk, rs.cur_kv_ks, kv_var_dims, rs.kv_idx_i32.ptr(), kv_idx_dims,
                             rs.k_rope_b.ptr(), nkv_l, hd))
        return fail(rs, "scatter kv k");
    if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                             kvv, rs.cur_kv_vs, kv_var_dims, rs.kv_idx_i32.ptr(), kv_idx_dims,
                             off16(rs.qkv_out.ptr(), 2 * qdim_l + kvdim_l), nkv_l, hd))
        return fail(rs, "scatter kv v");
    const int S = max_seq;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int lkh = 0; lkh < nkv_l; ++lkh) {
        void* qgrp = off16(rs.q_rope_b.ptr(), static_cast<int64_t>(lkh) * Gq * hd);
        const size_t blk_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(rs.slots)) *
                               static_cast<size_t>(S);
        uint8_t* kcache = nullptr;
        uint8_t* vcache = nullptr;
        if (rs.kv_i8) {
            const uint8_t* kq = static_cast<const uint8_t*>(kvk.ptr()) + blk_tok * static_cast<size_t>(hd);
            const uint8_t* vq = static_cast<const uint8_t*>(kvv.ptr()) + blk_tok * static_cast<size_t>(hd);
            const uint8_t* ks = static_cast<const uint8_t*>(rs.cur_kv_ks->ptr()) + blk_tok * 2u;
            const uint8_t* vs = static_cast<const uint8_t*>(rs.cur_kv_vs->ptr()) + blk_tok * 2u;
            if (!kv_dequant_rows_i8(st, ws, kq, ks, rs.row_kv_k.ptr(), S, hd) ||
                !kv_dequant_rows_i8(st, ws, vq, vs, rs.row_kv_v.ptr(), S, hd))
                return fail(rs, "dequant kv i8");
            kcache = static_cast<uint8_t*>(rs.row_kv_k.ptr());
            vcache = static_cast<uint8_t*>(rs.row_kv_v.ptr());
        } else {
            const size_t blk = blk_tok * static_cast<size_t>(hd) * 2u;
            kcache = static_cast<uint8_t*>(kvk.ptr()) + blk;
            vcache = static_cast<uint8_t*>(kvv.ptr()) + blk;
        }
        if (!op_bmm(st, ws, qgrp, kcache, rs.scores_f16.ptr(), 1, Gq, hd, S, true,
                    ACL_FLOAT16))
            return fail(rs, "bmm(scores)");
        if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Gq, S},
                     ACL_FLOAT16))
            return fail(rs, "op_muls(scores)");
        if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(), ACL_FLOAT,
                     {Gq, S}))
            return fail(rs, "op_cast(scores)");
        if (!op_add(st, ws, rs.scores_f32.ptr(), rs.attn_mask_dev.ptr(),
                    rs.scores_masked_f32.ptr(), {Gq, S}, ACL_FLOAT))
            return fail(rs, "op_add(attn mask)");
        if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(), {Gq, S},
                             ACL_FLOAT))
            return fail(rs, "op_softmax(scores)");
        if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(), ACL_FLOAT16,
                     {Gq, S}))
            return fail(rs, "op_cast(probs)");
        if (!op_bmm(st, ws, rs.probs_f16.ptr(), vcache,
                    off16(rs.attn_b.ptr(), static_cast<int64_t>(lkh) * Gq * hd), 1, Gq, S, hd,
                    false, ACL_FLOAT16))
            return fail(rs, "bmm(pv)");
    }
    void* gate_ptr = off16(rs.qkv_out.ptr(), qdim_l);
    if (!op_sigmoid(st, ws, gate_ptr, rs.qsa_gate_sig.ptr(), {nq_l, hd}, ACL_FLOAT16))
        return fail(rs, "op_sigmoid(qsa gate)");
    if (!op_mul(st, ws, rs.attn_b.ptr(), rs.qsa_gate_sig.ptr(), rs.attn_gated.ptr(), {nq_l, hd},
                {nq_l, hd}, {nq_l, hd}, ACL_FLOAT16))
        return fail(rs, "op_mul(qsa gate)");
    if (!matmul_run(rs, st, ws, qw.o_proj, rs.attn_gated.ptr(), rs.y_send.ptr(), 1)) return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(), static_cast<uint64_t>(H),
                               st))
        return fail(rs, "allreduce(qsa)");
    return true;
}

bool DeviceQwen4Executor::Impl::qsa_forward_core_T(RankState& rs, int r, const QsaDevW& qw,
                                                   DevMem& kvk, DevMem& kvv, void* x, int Tb,
                                                   int Sm_eff, aclrtStream st, DevWorkspace& ws) {
    const int nq_l = rs.nq_l, nkv_l = rs.nkv_l, hd = rs.hd_q, Gq = rs.G_q;
    const int qdim_l = rs.qdim_l, kvdim_l = rs.kvdim_l, Nqkv = rs.qkv_rows;
    if (!matmul_run(rs, st, ws, qw.qkv, x, rs.qkv_out.ptr(), Tb)) return false;
    static const bool kVecTBody = []() {
        const char* e = std::getenv("PROTO_VEC_T_BODY");
        return !(e && e[0] == '0');
    }();
    const int64_t Tb64 = Tb;
    const std::vector<int64_t> kv_var_dims = {nkv_l, rs.slots, max_seq, hd};
    const bool fused_qm = ensure_qm_fused(rs) && nq_l == 8 && nkv_l == 1 && hd == 256 &&
                          rope_dim == 64 && Nqkv == 4608;
    if (fused_qm) {
        if (!launch_qsa_qknorm_rope(rs.qsa_qkn_fn, st, rs.qkv_out.ptr(), qw.q_norm.ptr(),
                                    qw.k_norm.ptr(), rs.rope_cs.ptr(), rs.q_rope_b.ptr(),
                                    rs.k_rope_b.ptr(), rs.v_scatter_b.ptr(), Tb64,
                                    static_cast<float>(rms_eps)))
            return fail(rs, "qsa_qknorm_rope_f16 T");
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                                 kvk, rs.cur_kv_ks, kv_var_dims, rs.kv_idx_i32.ptr(),
                                 {Tb64 * nkv_l, 3}, rs.k_rope_b.ptr(), Tb64 * nkv_l, hd))
            return fail(rs, "scatter kv k T fused");
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                                 kvv, rs.cur_kv_vs, kv_var_dims, rs.kv_idx_i32.ptr(),
                                 {Tb64 * nkv_l, 3}, rs.v_scatter_b.ptr(), Tb64 * nkv_l, hd))
            return fail(rs, "scatter kv v T fused");
    } else if (kVecTBody && Tb > 1) {
        if (!op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {Tb64, qdim_l}, {Nqkv, 1}, {Tb64, Nqkv}, 0),
                       1.0f, nd_dense(rs.q_norm_in.ptr(), {Tb64, qdim_l}), ACL_FLOAT16) ||
            !op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {Tb64, kvdim_l}, {Nqkv, 1}, {Tb64, Nqkv},
                                  2 * qdim_l),
                       1.0f, nd_dense(rs.k_norm_in.ptr(), {Tb64, kvdim_l}), ACL_FLOAT16))
            return fail(rs, "qsa compact qk T vec");
        if (!rmsnorm_run(rs, st, ws, rs.q_norm_in.ptr(), qw.q_norm.ptr(), rs.q_norm_b.ptr(),
                         Tb64 * nq_l, hd, rms_eps))
            return false;
        if (!rmsnorm_run(rs, st, ws, rs.k_norm_in.ptr(), qw.k_norm.ptr(), rs.k_norm_b.ptr(),
                         Tb64 * nkv_l, hd, rms_eps))
            return false;
        if (!op_bmm(st, ws, rs.q_norm_b.ptr(), rs.rope_mat.ptr(), rs.q_rope_b.ptr(), Tb, nq_l,
                    hd, hd, false, ACL_FLOAT16))
            return fail(rs, "bmm(rope q T vec)");
        if (!op_bmm(st, ws, rs.k_norm_b.ptr(), rs.rope_mat.ptr(), rs.k_rope_b.ptr(), Tb, nkv_l,
                    hd, hd, false, ACL_FLOAT16))
            return fail(rs, "bmm(rope k T vec)");
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                                 kvk, rs.cur_kv_ks, kv_var_dims, rs.kv_idx_i32.ptr(),
                                 {Tb64 * nkv_l, 3}, rs.k_rope_b.ptr(), Tb64 * nkv_l, hd))
            return fail(rs, "scatter kv k T vec");
        if (!op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {Tb64, kvdim_l}, {Nqkv, 1}, {Tb64, Nqkv},
                                  2 * qdim_l + kvdim_l),
                       1.0f, nd_dense(rs.v_scatter_b.ptr(), {Tb64, kvdim_l}), ACL_FLOAT16))
            return fail(rs, "qsa compact v T vec");
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                                 kvv, rs.cur_kv_vs, kv_var_dims, rs.kv_idx_i32.ptr(),
                                 {Tb64 * nkv_l, 3}, rs.v_scatter_b.ptr(), Tb64 * nkv_l, hd))
            return fail(rs, "scatter kv v T vec");
    } else {
        for (int t = 0; t < Tb; ++t) {
            const int64_t qoff = static_cast<int64_t>(t) * qdim_l;
            const int64_t koff = static_cast<int64_t>(t) * kvdim_l;
            if (!rmsnorm_run(rs, st, ws,
                             off16(rs.qkv_out.ptr(), static_cast<int64_t>(t) * Nqkv),
                             qw.q_norm.ptr(), off16(rs.q_norm_b.ptr(), qoff), nq_l, hd, rms_eps))
                return false;
            if (!rmsnorm_run(rs, st, ws,
                             off16(rs.qkv_out.ptr(),
                                   static_cast<int64_t>(t) * Nqkv + 2 * qdim_l),
                             qw.k_norm.ptr(), off16(rs.k_norm_b.ptr(), koff), nkv_l, hd, rms_eps))
                return false;
            void* rope_t = off16(rs.rope_mat.ptr(),
                                 static_cast<int64_t>(t) * hd * hd);
            if (!op_bmm(st, ws, off16(rs.q_norm_b.ptr(), qoff), rope_t,
                        off16(rs.q_rope_b.ptr(), qoff), 1, nq_l, hd, hd, false, ACL_FLOAT16))
                return fail(rs, "bmm(rope q T)");
            if (!op_bmm(st, ws, off16(rs.k_norm_b.ptr(), koff), rope_t,
                        off16(rs.k_rope_b.ptr(), koff), 1, nkv_l, hd, hd, false, ACL_FLOAT16))
                return fail(rs, "bmm(rope k T)");
        }
        const std::vector<int64_t> kv_idx_dims = {nkv_l, 3};
        const std::vector<int64_t> kv_upd_dims = {nkv_l, hd};
        for (int t = 0; t < Tb; ++t) {
            uint8_t* idx_t = static_cast<uint8_t*>(rs.kv_idx_i32.ptr()) +
                             static_cast<size_t>(t) * static_cast<size_t>(nkv_l) * 3u * 4u;
            if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp,
                                     rs.kv_s_f16_tmp, kvk, rs.cur_kv_ks, kv_var_dims, idx_t,
                                     kv_idx_dims,
                                     off16(rs.k_rope_b.ptr(), static_cast<int64_t>(t) * kvdim_l),
                                     nkv_l, hd))
                return fail(rs, "scatter kv k T");
            if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp,
                                     rs.kv_s_f16_tmp, kvv, rs.cur_kv_vs, kv_var_dims, idx_t,
                                     kv_idx_dims,
                                     off16(rs.qkv_out.ptr(),
                                           static_cast<int64_t>(t) * Nqkv + 2 * qdim_l + kvdim_l),
                                     nkv_l, hd))
                return fail(rs, "scatter kv v T");
        }
    }
    const int S = Sm_eff;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    if (nkv_l == 1) {
        // TP=2 (single local KV head): slot 0's [0..S-1] is contiguous at
        // offset 0 of kvk/kvv, so windowed S=Sm_eff reads directly in place.
        // For INT8 KV on decode/verify (Tb*Gq <= 64 << hd=256), skip the [S,hd]
        // dequant multiply and instead scale scores/probs by [1,S] s_k/s_v
        // (6.4x-32x less bandwidth).
        void* kptr = kvk.ptr();
        void* vptr = kvv.ptr();
        const bool kv_read_scale = rs.kv_i8 && (static_cast<int64_t>(Tb) * Gq <= 64);
        if (kv_read_scale) {
            if (!op_cast(st, ws, kvk.ptr(), ACL_INT8, rs.row_kv_k.ptr(), ACL_FLOAT16, {S, hd}) ||
                !op_cast(st, ws, kvv.ptr(), ACL_INT8, rs.row_kv_v.ptr(), ACL_FLOAT16, {S, hd}))
                return fail(rs, "cast kv i8 T2");
            kptr = rs.row_kv_k.ptr();
            vptr = rs.row_kv_v.ptr();
        } else if (rs.kv_i8) {
            if (!kv_dequant_rows_i8(st, ws, kvk.ptr(), rs.cur_kv_ks->ptr(), rs.row_kv_k.ptr(), S, hd) ||
                !kv_dequant_rows_i8(st, ws, kvv.ptr(), rs.cur_kv_vs->ptr(), rs.row_kv_v.ptr(), S, hd))
                return fail(rs, "dequant kv i8 T2");
            kptr = rs.row_kv_k.ptr();
            vptr = rs.row_kv_v.ptr();
        }
        const size_t cap = rs.scores_f16.bytes() / 2u;
        const int tile_t = std::max(
            1, static_cast<int>(cap / (static_cast<size_t>(Gq) * static_cast<size_t>(S))));
        if (kv_read_scale) {
            if (!op_muls(st, ws, rs.cur_kv_ks->ptr(), scale, rs.row_kv_s_tmp.ptr(),
                         {S}, ACL_FLOAT16))
                return fail(rs, "op_muls(ks scale T2)");
        }
        for (int t0 = 0; t0 < Tb; t0 += tile_t) {
            const int t_cur = std::min(tile_t, Tb - t0);
            const int64_t Mrows = static_cast<int64_t>(t_cur) * Gq;
            const int64_t qoff = static_cast<int64_t>(t0) * qdim_l;
            void* qptr = off16(rs.q_rope_b.ptr(), qoff);
            void* aptr = off16(rs.attn_b.ptr(), qoff);
            uint8_t* mptr = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                            static_cast<size_t>(t0) * static_cast<size_t>(Gq) *
                                static_cast<size_t>(S) * 4u;
            if (!op_bmm(st, ws, qptr, kptr, rs.scores_f16.ptr(), 1, Mrows, hd,
                        S, true, ACL_FLOAT16))
                return fail(rs, "bmm(scores T2)");
            if (kv_read_scale) {
                if (!op_mul(st, ws, rs.scores_f16.ptr(), rs.row_kv_s_tmp.ptr(),
                            rs.scores_s.ptr(), {Mrows, S}, {1, S}, {Mrows, S}, ACL_FLOAT16))
                    return fail(rs, "op_mul(scores ks T2)");
            } else {
                if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Mrows, S},
                             ACL_FLOAT16))
                    return fail(rs, "op_muls(scores T2)");
            }
            if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(), ACL_FLOAT,
                         {Mrows, S}))
                return fail(rs, "op_cast(scores T2)");
            if (!op_add(st, ws, rs.scores_f32.ptr(), mptr,
                        rs.scores_masked_f32.ptr(), {Mrows, S}, ACL_FLOAT))
                return fail(rs, "op_add(attn mask T2)");
            if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                 {Mrows, S}, ACL_FLOAT))
                return fail(rs, "op_softmax(scores T2)");
            if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(), ACL_FLOAT16,
                         {Mrows, S}))
                return fail(rs, "op_cast(probs T2)");
            if (kv_read_scale) {
                if (!op_mul(st, ws, rs.probs_f16.ptr(), rs.cur_kv_vs->ptr(),
                            rs.scores_s.ptr(), {Mrows, S}, {1, S}, {Mrows, S}, ACL_FLOAT16))
                    return fail(rs, "op_mul(probs vs T2)");
                if (!op_bmm(st, ws, rs.scores_s.ptr(), vptr, aptr, 1, Mrows, S, hd,
                            false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv T2)");
            } else {
                if (!op_bmm(st, ws, rs.probs_f16.ptr(), vptr, aptr, 1, Mrows, S, hd,
                            false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv T2)");
            }
        }
    } else {
        for (int t = 0; t < Tb; ++t) {
            const int64_t qoff = static_cast<int64_t>(t) * qdim_l;
            uint8_t* mask_t = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                              static_cast<size_t>(t) * static_cast<size_t>(Gq) *
                                  static_cast<size_t>(S) * 4u;
            for (int lkh = 0; lkh < nkv_l; ++lkh) {
                void* qgrp =
                    off16(rs.q_rope_b.ptr(), qoff + static_cast<int64_t>(lkh) * Gq * hd);
                const size_t blk_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(rs.slots)) *
                                       static_cast<size_t>(max_seq);
                uint8_t* kcache = nullptr;
                uint8_t* vcache = nullptr;
                if (rs.kv_i8) {
                    const uint8_t* kq = static_cast<const uint8_t*>(kvk.ptr()) + blk_tok * static_cast<size_t>(hd);
                    const uint8_t* vq = static_cast<const uint8_t*>(kvv.ptr()) + blk_tok * static_cast<size_t>(hd);
                    const uint8_t* ks = static_cast<const uint8_t*>(rs.cur_kv_ks->ptr()) + blk_tok * 2u;
                    const uint8_t* vs = static_cast<const uint8_t*>(rs.cur_kv_vs->ptr()) + blk_tok * 2u;
                    if (!kv_dequant_rows_i8(st, ws, kq, ks, rs.row_kv_k.ptr(), S, hd) ||
                        !kv_dequant_rows_i8(st, ws, vq, vs, rs.row_kv_v.ptr(), S, hd))
                        return fail(rs, "dequant kv i8 T");
                    kcache = static_cast<uint8_t*>(rs.row_kv_k.ptr());
                    vcache = static_cast<uint8_t*>(rs.row_kv_v.ptr());
                } else {
                    const size_t blk = blk_tok * static_cast<size_t>(hd) * 2u;
                    kcache = static_cast<uint8_t*>(kvk.ptr()) + blk;
                    vcache = static_cast<uint8_t*>(kvv.ptr()) + blk;
                }
                if (!op_bmm(st, ws, qgrp, kcache, rs.scores_f16.ptr(), 1, Gq, hd, S, true,
                            ACL_FLOAT16))
                    return fail(rs, "bmm(scores T)");
                if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Gq, S},
                             ACL_FLOAT16))
                    return fail(rs, "op_muls(scores T)");
                if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                             ACL_FLOAT, {Gq, S}))
                    return fail(rs, "op_cast(scores T)");
                if (!op_add(st, ws, rs.scores_f32.ptr(), mask_t, rs.scores_masked_f32.ptr(),
                            {Gq, S}, ACL_FLOAT))
                    return fail(rs, "op_add(attn mask T)");
                if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                     {Gq, S}, ACL_FLOAT))
                    return fail(rs, "op_softmax(scores T)");
                if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                             ACL_FLOAT16, {Gq, S}))
                    return fail(rs, "op_cast(probs T)");
                if (!op_bmm(st, ws, rs.probs_f16.ptr(), vcache,
                            off16(rs.attn_b.ptr(), qoff + static_cast<int64_t>(lkh) * Gq * hd),
                            1, Gq, S, hd, false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv T)");
            }
        }
    }
    if (fused_qm) {
        if (!launch_qsa_gate_mul(rs.qsa_gate_fn, st, rs.attn_b.ptr(), rs.qkv_out.ptr(),
                                 rs.attn_gated.ptr(), Tb64))
            return fail(rs, "qsa_gate_mul_f16 T");
    } else if (kVecTBody && Tb > 1) {
        if (!op_sigmoid_v(st, ws,
                          nd_strided(rs.qkv_out.ptr(), {Tb64, qdim_l}, {Nqkv, 1}, {Tb64, Nqkv},
                                     qdim_l),
                          nd_dense(rs.qsa_gate_sig.ptr(), {Tb64, qdim_l}), ACL_FLOAT16))
            return fail(rs, "op_sigmoid(qsa gate T vec)");
        if (!op_mul(st, ws, rs.attn_b.ptr(), rs.qsa_gate_sig.ptr(), rs.attn_gated.ptr(),
                    {Tb64, qdim_l}, {Tb64, qdim_l}, {Tb64, qdim_l}, ACL_FLOAT16))
            return fail(rs, "op_mul(qsa gate T vec)");
    } else {
        for (int t = 0; t < Tb; ++t) {
            const int64_t qoff = static_cast<int64_t>(t) * qdim_l;
            if (!op_sigmoid(st, ws,
                            off16(rs.qkv_out.ptr(),
                                  static_cast<int64_t>(t) * Nqkv + qdim_l),
                            off16(rs.qsa_gate_sig.ptr(), qoff), {nq_l, hd}, ACL_FLOAT16))
                return fail(rs, "op_sigmoid(qsa gate T)");
            if (!op_mul(st, ws, off16(rs.attn_b.ptr(), qoff),
                        off16(rs.qsa_gate_sig.ptr(), qoff),
                        off16(rs.attn_gated.ptr(), qoff), {nq_l, hd}, {nq_l, hd}, {nq_l, hd},
                        ACL_FLOAT16))
                return fail(rs, "op_mul(qsa gate T)");
        }
    }
    if (!matmul_run(rs, st, ws, qw.o_proj, rs.attn_gated.ptr(), rs.y_send.ptr(), Tb))
        return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(Tb), st))
        return fail(rs, "allreduce(qsa T)");
    return true;
}

// ------------------------------------------------------------------- MTP cell
bool DeviceQwen4Executor::Impl::mtp_cell_body(RankState& rs, int r, aclrtStream st,
                                              DevWorkspace& ws, int& final_stack) {
    const int Hn = H;
    const int Wn = W;
    const std::vector<int64_t> d1W = {1, Wn};
    const std::vector<int64_t> d11 = {1, 1};
    const std::vector<int64_t> dW = {Wn};
    const std::vector<int64_t> dH = {Hn};
    // 1) hn = rmsnorm(multi_hidden[W], hnorm) in fp32 -> fp16 [W]
    if (!op_cast(st, ws, rs.mtp_multi_stage.ptr(), ACL_FLOAT16, rs.mtp_x_f32.ptr(),
                 ACL_FLOAT, dW))
        return fail(rs, "mtp cast multi");
    if (!op_mul(st, ws, rs.mtp_x_f32.ptr(), rs.mtp_x_f32.ptr(), rs.mtp_tmp_f32.ptr(), d1W,
                d1W, d1W, ACL_FLOAT))
        return fail(rs, "mtp sq");
    if (!op_reduce_sum(st, ws, rs.mtp_tmp_f32.ptr(), rs.mtp_s[0].ptr(), d1W, d11, 1, true,
                       ACL_FLOAT))
        return fail(rs, "mtp sumsq");
    if (!op_muls(st, ws, rs.mtp_s[0].ptr(), 1.0f / static_cast<float>(Wn), rs.mtp_s[1].ptr(),
                 d11, ACL_FLOAT))
        return fail(rs, "mtp mean");
    if (!op_add(st, ws, rs.mtp_s[1].ptr(), rs.mtp_eps1.ptr(), rs.mtp_s[2].ptr(), d11,
                ACL_FLOAT))
        return fail(rs, "mtp eps");
    if (!op_sqrt(st, ws, rs.mtp_s[2].ptr(), rs.mtp_s[3].ptr(), d11, ACL_FLOAT))
        return fail(rs, "mtp sqrt");
    if (!op_div(st, ws, rs.mtp_ones1.ptr(), rs.mtp_s[3].ptr(), rs.mtp_s[0].ptr(), d11, d11,
                d11, ACL_FLOAT))
        return fail(rs, "mtp rstd");
    if (!op_mul(st, ws, rs.mtp_x_f32.ptr(), rs.mtp_s[0].ptr(), rs.mtp_tmp_f32.ptr(), d1W, d11,
                d1W, ACL_FLOAT))
        return fail(rs, "mtp norm");
    if (!op_mul(st, ws, rs.mtp_tmp_f32.ptr(), rs.mtp_hnorm.ptr(), rs.mtp_x_f32.ptr(), d1W, d1W,
                d1W, ACL_FLOAT))
        return fail(rs, "mtp hn gamma");
    if (!op_cast(st, ws, rs.mtp_x_f32.ptr(), ACL_FLOAT, rs.mtp_hn.ptr(), ACL_FLOAT16, dW))
        return fail(rs, "mtp cast hn");
    // 2) hproj[s] = fc_hidden * hn[s*H:(s+1)*H], s = 0..S-1
    for (int s = 0; s < S; ++s) {
        if (!matmul_run(rs, st, ws, rs.mtp_fc_hid, off16(rs.mtp_hn.ptr(), s * Hn),
                        off16(rs.mtp_hproj.ptr(), s * Hn), 1))
            return false;
    }
    // 3) en = rmsnorm(Emb(token), enorm); eproj = fc_embedding * en
    if (!rmsnorm_run(rs, st, ws, rs.mtp_emb_stage.ptr(), rs.mtp_enorm.ptr(), rs.mtp_en.ptr(),
                     1, Hn, rms_eps))
        return false;
    if (!matmul_run(rs, st, ws, rs.mtp_fc_emb, rs.mtp_en.ptr(), rs.mtp_eproj.ptr(), 1))
        return false;
    // 4) stk[s] = hproj[s] + eproj -> mtp_stack[0]
    for (int s = 0; s < S; ++s) {
        if (!op_add(st, ws, off16(rs.mtp_hproj.ptr(), s * Hn), rs.mtp_eproj.ptr(),
                    off16(rs.mtp_stack[0].ptr(), s * Hn), dH, ACL_FLOAT16))
            return fail(rs, "mtp stk add");
    }
    int cur = 0;
    // 5) HC attn read
    if (!hc_read(rs, st, ws, rs.mtp_hc_attn, true, rs.mtp_stack[cur].ptr(),
                 rs.hc_mixed.ptr(), rs.inject_buf.ptr()))
        return false;
    // 6) MTP QSA (own KV cache, staged mask/rope/kv_idx)
    if (rs.kv_i8) {
        rs.cur_kv_ks = &rs.mtp_kv_ks;
        rs.cur_kv_vs = &rs.mtp_kv_vs;
    }
    if (!qsa_forward_core(rs, r, rs.mtp_qsa, rs.mtp_kv_k, rs.mtp_kv_v, rs.hc_mixed.ptr(), st,
                          ws))
        return false;
    if (!hc_write_bufs(rs, st, ws, rs.mtp_stack, cur, rs.y_recv.ptr(), rs.inject_buf.ptr()))
        return false;
    // 7) HC ffn read -> blk.40 W4A8 MoE -> hc write
    if (!hc_read(rs, st, ws, rs.mtp_hc_ffn, true, rs.mtp_stack[cur].ptr(), rs.hc_mixed.ptr(),
                 rs.inject_buf.ptr()))
        return false;
    if (!moe_w4a8_forward(rs, r, static_cast<uint32_t>(text_layers), rs.hc_mixed.ptr(), st,
                          ws))
        return false;
    if (!hc_write_bufs(rs, st, ws, rs.mtp_stack, cur, rs.y_recv.ptr(), rs.inject_buf.ptr()))
        return false;
    // 8) nextn.hc_head read (no inject) -> sample_hidden [H]
    if (!hc_read(rs, st, ws, rs.mtp_hc_head, false, rs.mtp_stack[cur].ptr(),
                 rs.mtp_sample.ptr(), nullptr))
        return false;
    final_stack = cur;
    return true;
}

// --------------------------------------------------- Phase 7 Core-3 batch MTP
// Batched MTP QSA (M=G rows against the per-slot MTP KV cache mtp_kv_k/v
// [nkv_l, slots, max_seq, hd_q]). `kv_only` stops right after the K/V scatter
// (the warm fast path only needs the MTP KV state). Block addressing uses the
// host slot ids (eager only; never captured into a graph).
bool DeviceQwen4Executor::Impl::mtp_qsa_rows(RankState& rs, int r, void* x, int G,
                                             const int* slots_host, bool kv_only, int Sm_eff,
                                             aclrtStream st, DevWorkspace& ws,
                                             bool dynamic_slots) {
    const QsaDevW& qw = rs.mtp_qsa;
    const int nq_l = rs.nq_l, nkv_l = rs.nkv_l, hd = rs.hd_q, Gq = rs.G_q;
    const int qdim_l = rs.qdim_l, kvdim_l = rs.kvdim_l, Nqkv = rs.qkv_rows;
    const int nslots = rs.slots;
    const int Sm = Sm_eff;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    double pprev = rs.profile ? now_ms() : 0.0;
    if (!matmul_run(rs, st, ws, qw.qkv, x, rs.qkv_out.ptr(), G)) return false;
    // Phase 8-B: compact all G rows' q/k slices and batch RMSNorm + rope BMM.
    {
        const int64_t G64 = G;
        if (!op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {G64, static_cast<int64_t>(qdim_l)},
                                  {static_cast<int64_t>(Nqkv), 1},
                                  {G64, static_cast<int64_t>(Nqkv)}, 0),
                       1.0f, nd_dense(rs.q_norm_in.ptr(), {G64, static_cast<int64_t>(qdim_l)}),
                       ACL_FLOAT16) ||
            !op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {G64, static_cast<int64_t>(kvdim_l)},
                                  {static_cast<int64_t>(Nqkv), 1},
                                  {G64, static_cast<int64_t>(Nqkv)}, 2 * qdim_l),
                       1.0f, nd_dense(rs.k_norm_in.ptr(), {G64, static_cast<int64_t>(kvdim_l)}),
                       ACL_FLOAT16))
            return fail(rs, "mtp compact qk rows");
    }
    if (!rmsnorm_run(rs, st, ws, rs.q_norm_in.ptr(), qw.q_norm.ptr(), rs.q_norm_b.ptr(),
                     static_cast<int64_t>(G) * nq_l, hd, rms_eps))
        return false;
    if (!rmsnorm_run(rs, st, ws, rs.k_norm_in.ptr(), qw.k_norm.ptr(), rs.k_norm_b.ptr(),
                     static_cast<int64_t>(G) * nkv_l, hd, rms_eps))
        return false;
    if (!op_bmm(st, ws, rs.q_norm_b.ptr(), rs.rope_mat.ptr(), rs.q_rope_b.ptr(), G, nq_l, hd,
                hd, false, ACL_FLOAT16))
        return fail(rs, "bmm(rope q mtp batch)");
    if (!op_bmm(st, ws, rs.k_norm_b.ptr(), rs.rope_mat.ptr(), rs.k_rope_b.ptr(), G, nkv_l, hd,
                hd, false, ACL_FLOAT16))
        return fail(rs, "bmm(rope k mtp batch)");
    prof_mark(rs, st, 27, pprev);  // mtp qsa dense: qkv/norm/rope
    const std::vector<int64_t> kv_var_dims = {nkv_l, nslots, max_seq, hd};
    if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                             rs.mtp_kv_k, rs.kv_i8 ? &rs.mtp_kv_ks : nullptr, kv_var_dims,
                             rs.kv_idx_i32.ptr(), {static_cast<int64_t>(G) * nkv_l, 3},
                             rs.k_rope_b.ptr(), static_cast<int64_t>(G) * nkv_l, hd))
        return fail(rs, "scatter mtp kv k batch");
    {
        const int64_t G64 = G;
        if (!op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {G64, static_cast<int64_t>(kvdim_l)},
                                  {static_cast<int64_t>(Nqkv), 1},
                                  {G64, static_cast<int64_t>(Nqkv)},
                                  2 * qdim_l + kvdim_l),
                       1.0f, nd_dense(rs.v_scatter_b.ptr(),
                                      {G64, static_cast<int64_t>(kvdim_l)}),
                       ACL_FLOAT16))
            return fail(rs, "mtp compact v rows");
    }
    if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                             rs.mtp_kv_v, rs.kv_i8 ? &rs.mtp_kv_vs : nullptr, kv_var_dims,
                             rs.kv_idx_i32.ptr(), {static_cast<int64_t>(G) * nkv_l, 3},
                             rs.v_scatter_b.ptr(), static_cast<int64_t>(G) * nkv_l, hd))
        return fail(rs, "scatter mtp kv v batch");
    prof_mark(rs, st, 28, pprev);  // mtp qsa KV scatter
    if (kv_only) return true;
    if (dynamic_slots) {
        // Phase 12A: dynamic-slot KV gather into row_kv_k/v [nkv_l*G, Sm, hd]
        // so one captured graphM(G, Sm) replays for any slot permutation.
        const int64_t kv_cols = static_cast<int64_t>(Sm) * hd;
        const bool mtp_read_scale = rs.kv_i8 && (nkv_l == 1 && G > 1);
        if (Sm < max_seq) {
            const int64_t kv_src_rows = static_cast<int64_t>(nkv_l) * nslots * max_seq;
            const int64_t n_win = static_cast<int64_t>(nkv_l) * G * Sm;
            if (mtp_read_scale) {
                if (!op_index_select_rows(st, ws, rs.mtp_kv_k.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_ks.ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_s_tmp.ptr()) ||
                    !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_k.ptr(), ACL_FLOAT16,
                             {n_win, hd}))
                    return fail(rs, "index_select+cast(mtp kv k win)");
                if (!op_index_select_rows(st, ws, rs.mtp_kv_v.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_vs.ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_vs_tmp.ptr()) ||
                    !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_v.ptr(), ACL_FLOAT16,
                             {n_win, hd}))
                    return fail(rs, "index_select+cast(mtp kv v win)");
            } else if (rs.kv_i8) {
                if (!op_index_select_rows(st, ws, rs.mtp_kv_k.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_ks.ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_s_tmp.ptr()) ||
                    !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                        rs.row_kv_k.ptr(), n_win, hd))
                    return fail(rs, "index_select+dequant(mtp kv k win)");
                if (!op_index_select_rows(st, ws, rs.mtp_kv_v.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_vs.ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_s_tmp.ptr()) ||
                    !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                        rs.row_kv_v.ptr(), n_win, hd))
                    return fail(rs, "index_select+dequant(mtp kv v win)");
            } else {
                if (!op_index_select_rows(st, ws, rs.mtp_kv_k.ptr(), kv_src_rows, hd, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_k.ptr()))
                    return fail(rs, "index_select(mtp kv k win)");
                if (!op_index_select_rows(st, ws, rs.mtp_kv_v.ptr(), kv_src_rows, hd, ACL_FLOAT16,
                                          rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_v.ptr()))
                    return fail(rs, "index_select(mtp kv v win)");
            }
        } else {
            const int64_t kv_src_rows = static_cast<int64_t>(nkv_l) * nslots;
            const int64_t n_grp = static_cast<int64_t>(nkv_l) * G;
            if (mtp_read_scale) {
                if (!op_index_select_rows(st, ws, rs.mtp_kv_k.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_ks.ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_s_tmp.ptr()) ||
                    !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_k.ptr(), ACL_FLOAT16,
                             {n_grp * Sm, hd}))
                    return fail(rs, "index_select+cast(mtp kv k)");
                if (!op_index_select_rows(st, ws, rs.mtp_kv_v.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_vs.ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_vs_tmp.ptr()) ||
                    !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_v.ptr(), ACL_FLOAT16,
                             {n_grp * Sm, hd}))
                    return fail(rs, "index_select+cast(mtp kv v)");
            } else if (rs.kv_i8) {
                if (!op_index_select_rows(st, ws, rs.mtp_kv_k.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_ks.ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_s_tmp.ptr()) ||
                    !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                        rs.row_kv_k.ptr(), n_grp * Sm, hd))
                    return fail(rs, "index_select+dequant(mtp kv k)");
                if (!op_index_select_rows(st, ws, rs.mtp_kv_v.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                    !op_index_select_rows(st, ws, rs.mtp_kv_vs.ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_s_tmp.ptr()) ||
                    !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                        rs.row_kv_v.ptr(), n_grp * Sm, hd))
                    return fail(rs, "index_select+dequant(mtp kv v)");
            } else {
                if (!op_index_select_rows(st, ws, rs.mtp_kv_k.ptr(), kv_src_rows, kv_cols, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp,
                                          rs.row_kv_k.ptr()))
                    return fail(rs, "index_select(mtp kv k)");
                if (!op_index_select_rows(st, ws, rs.mtp_kv_v.ptr(), kv_src_rows, kv_cols, ACL_FLOAT16,
                                          rs.kv_gather_idx_i32.ptr(), n_grp,
                                          rs.row_kv_v.ptr()))
                    return fail(rs, "index_select(mtp kv v)");
            }
        }
        if (nkv_l == 1 && G > 1) {
            const int64_t G64 = G, M64 = Gq, Sm64 = Sm, H64 = hd;
            const std::vector<int64_t> dims3 = {G64, M64, Sm64};
            if (!op_bmm(st, ws, rs.q_rope_b.ptr(), rs.row_kv_k.ptr(), rs.scores_f16.ptr(),
                        G64, M64, H64, Sm64, true, ACL_FLOAT16))
                return fail(rs, "bmm(scores mtp dyn)");
            if (mtp_read_scale) {
                if (!op_mul(st, ws, rs.scores_f16.ptr(), rs.row_kv_s_tmp.ptr(),
                            rs.scores_s.ptr(), dims3, {G64, 1, Sm64}, dims3, ACL_FLOAT16) ||
                    !op_muls(st, ws, rs.scores_s.ptr(), scale, rs.scores_f16.ptr(), dims3,
                             ACL_FLOAT16) ||
                    !op_cast(st, ws, rs.scores_f16.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                             ACL_FLOAT, dims3))
                    return fail(rs, "scale+cast(scores mtp dyn)");
            } else {
                if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), dims3,
                             ACL_FLOAT16))
                    return fail(rs, "op_muls(scores mtp dyn)");
                if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                             ACL_FLOAT, dims3))
                    return fail(rs, "op_cast(scores mtp dyn)");
            }
            if (!op_add_v(st, ws, nd_dense(rs.scores_f32.ptr(), dims3),
                          nd_dense(rs.attn_mask_dev.ptr(), dims3),
                          nd_dense(rs.scores_masked_f32.ptr(), dims3), ACL_FLOAT))
                return fail(rs, "op_add(attn mask mtp dyn)");
            if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                 dims3, ACL_FLOAT))
                return fail(rs, "op_softmax(scores mtp dyn)");
            if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                         ACL_FLOAT16, dims3))
                return fail(rs, "op_cast(probs mtp dyn)");
            if (mtp_read_scale) {
                if (!op_mul(st, ws, rs.probs_f16.ptr(), rs.row_kv_vs_tmp.ptr(),
                            rs.scores_s.ptr(), dims3, {G64, 1, Sm64}, dims3, ACL_FLOAT16) ||
                    !op_bmm(st, ws, rs.scores_s.ptr(), rs.row_kv_v.ptr(), rs.attn_b.ptr(),
                            G64, M64, Sm64, H64, false, ACL_FLOAT16))
                    return fail(rs, "scale+bmm(pv mtp dyn)");
            } else {
                if (!op_bmm(st, ws, rs.probs_f16.ptr(), rs.row_kv_v.ptr(), rs.attn_b.ptr(),
                            G64, M64, Sm64, H64, false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv mtp dyn)");
            }
        } else {
            for (int g = 0; g < G; ++g) {
                const int64_t qoff = static_cast<int64_t>(g) * qdim_l;
                uint8_t* mask_g = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                                  static_cast<size_t>(g) * static_cast<size_t>(Gq) *
                                      static_cast<size_t>(Sm) * 4u;
                for (int lkh = 0; lkh < nkv_l; ++lkh) {
                    void* qgrp = off16(rs.q_rope_b.ptr(),
                                       qoff + static_cast<int64_t>(lkh) * Gq * hd);
                    const int64_t blk = (static_cast<int64_t>(lkh) * G + g) * kv_cols;
                    void* kcache = off16(rs.row_kv_k.ptr(), blk);
                    void* vcache = off16(rs.row_kv_v.ptr(), blk);
                    if (!op_bmm(st, ws, qgrp, kcache, rs.scores_f16.ptr(), 1, Gq, hd, Sm, true,
                                ACL_FLOAT16))
                        return fail(rs, "bmm(scores mtp dyn1)");
                    if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Gq, Sm},
                                 ACL_FLOAT16))
                        return fail(rs, "op_muls(scores mtp dyn1)");
                    if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                                 ACL_FLOAT, {Gq, Sm}))
                        return fail(rs, "op_cast(scores mtp dyn1)");
                    if (!op_add(st, ws, rs.scores_f32.ptr(), mask_g, rs.scores_masked_f32.ptr(),
                                {Gq, Sm}, ACL_FLOAT))
                        return fail(rs, "op_add(attn mask mtp dyn1)");
                    if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                         {Gq, Sm}, ACL_FLOAT))
                        return fail(rs, "op_softmax(scores mtp dyn1)");
                    if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                                 ACL_FLOAT16, {Gq, Sm}))
                        return fail(rs, "op_cast(probs mtp dyn1)");
                    if (!op_bmm(st, ws, rs.probs_f16.ptr(), vcache,
                                off16(rs.attn_b.ptr(),
                                      qoff + static_cast<int64_t>(lkh) * Gq * hd),
                                1, Gq, Sm, hd, false, ACL_FLOAT16))
                        return fail(rs, "bmm(pv mtp dyn1)");
                }
            }
        }
    } else {
        const int64_t kv_elems = static_cast<int64_t>(max_seq) * hd;
        for (int g = 0; g < G; ++g) {
            const int slot = slots_host[g];
            const int64_t qoff = static_cast<int64_t>(g) * qdim_l;
            uint8_t* mask_g = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                              static_cast<size_t>(g) * static_cast<size_t>(Gq) *
                                  static_cast<size_t>(Sm) * 4u;
            for (int lkh = 0; lkh < nkv_l; ++lkh) {
                void* qgrp = off16(rs.q_rope_b.ptr(), qoff + static_cast<int64_t>(lkh) * Gq * hd);
                const int64_t blk_tok = (static_cast<int64_t>(lkh) * nslots + slot) * max_seq;
                uint8_t* kcache = nullptr;
                uint8_t* vcache = nullptr;
                if (rs.kv_i8) {
                    const uint8_t* kq = static_cast<const uint8_t*>(rs.mtp_kv_k.ptr()) + static_cast<size_t>(blk_tok) * static_cast<size_t>(hd);
                    const uint8_t* vq = static_cast<const uint8_t*>(rs.mtp_kv_v.ptr()) + static_cast<size_t>(blk_tok) * static_cast<size_t>(hd);
                    const uint8_t* ks = static_cast<const uint8_t*>(rs.mtp_kv_ks.ptr()) + static_cast<size_t>(blk_tok) * 2u;
                    const uint8_t* vs = static_cast<const uint8_t*>(rs.mtp_kv_vs.ptr()) + static_cast<size_t>(blk_tok) * 2u;
                    if (!kv_dequant_rows_i8(st, ws, kq, ks, rs.row_kv_k.ptr(), Sm, hd) ||
                        !kv_dequant_rows_i8(st, ws, vq, vs, rs.row_kv_v.ptr(), Sm, hd))
                        return fail(rs, "dequant mtp kv i8 batch");
                    kcache = static_cast<uint8_t*>(rs.row_kv_k.ptr());
                    vcache = static_cast<uint8_t*>(rs.row_kv_v.ptr());
                } else {
                    const int64_t blk_elems = (static_cast<int64_t>(lkh) * nslots + slot) * kv_elems;
                    kcache =
                        static_cast<uint8_t*>(rs.mtp_kv_k.ptr()) + static_cast<size_t>(blk_elems) * 2u;
                    vcache =
                        static_cast<uint8_t*>(rs.mtp_kv_v.ptr()) + static_cast<size_t>(blk_elems) * 2u;
                }
                if (!op_bmm(st, ws, qgrp, kcache, rs.scores_f16.ptr(), 1, Gq, hd, Sm, true,
                            ACL_FLOAT16))
                    return fail(rs, "bmm(scores mtp batch)");
                if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Gq, Sm},
                             ACL_FLOAT16))
                    return fail(rs, "op_muls(scores mtp batch)");
                if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                             ACL_FLOAT, {Gq, Sm}))
                    return fail(rs, "op_cast(scores mtp batch)");
                if (!op_add(st, ws, rs.scores_f32.ptr(), mask_g, rs.scores_masked_f32.ptr(),
                            {Gq, Sm}, ACL_FLOAT))
                    return fail(rs, "op_add(attn mask mtp batch)");
                if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                     {Gq, Sm}, ACL_FLOAT))
                    return fail(rs, "op_softmax(scores mtp batch)");
                if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                             ACL_FLOAT16, {Gq, Sm}))
                    return fail(rs, "op_cast(probs mtp batch)");
                if (!op_bmm(st, ws, rs.probs_f16.ptr(), vcache,
                            off16(rs.attn_b.ptr(), qoff + static_cast<int64_t>(lkh) * Gq * hd), 1,
                            Gq, Sm, hd, false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv mtp batch)");
            }
        }
    }
    prof_mark(rs, st, 29, pprev);  // mtp qsa attention
    {
        const int64_t G64 = G;
        if (!op_sigmoid_v(
                st, ws,
                nd_strided(rs.qkv_out.ptr(), {G64, static_cast<int64_t>(qdim_l)},
                           {static_cast<int64_t>(Nqkv), 1},
                           {G64, static_cast<int64_t>(Nqkv)}, qdim_l),
                nd_dense(rs.qsa_gate_sig.ptr(), {G64, static_cast<int64_t>(qdim_l)}),
                ACL_FLOAT16))
            return fail(rs, "op_sigmoid(mtp qsa gate batch)");
        if (!op_mul_v(st, ws,
                      nd_dense(rs.attn_b.ptr(), {G64, static_cast<int64_t>(qdim_l)}),
                      nd_dense(rs.qsa_gate_sig.ptr(), {G64, static_cast<int64_t>(qdim_l)}),
                      nd_dense(rs.attn_gated.ptr(), {G64, static_cast<int64_t>(qdim_l)}),
                      ACL_FLOAT16))
            return fail(rs, "op_mul(mtp qsa gate batch)");
    }
    if (!matmul_run(rs, st, ws, qw.o_proj, rs.attn_gated.ptr(), rs.y_send.ptr(), G))
        return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(G), st))
        return fail(rs, "allreduce(mtp qsa batch)");
    prof_mark(rs, st, 27, pprev);  // mtp qsa dense: gate + o_proj + AR
    return true;
}

bool DeviceQwen4Executor::Impl::mtp_cell_body_batch(RankState& rs, int r, int G,
                                                    const int* slots_host, bool kv_only,
                                                    int Sm_eff, aclrtStream st, DevWorkspace& ws,
                                                    int& final_stack, bool dynamic_slots) {
    const int Hn = H;
    const int Wn = W;
    const int Sn = S;
    const std::vector<int64_t> dimsGW = {G, Wn};
    const std::vector<int64_t> dimsG1 = {G, 1};
    const std::vector<int64_t> dimsH = {Hn};
    double pprev = rs.profile ? now_ms() : 0.0;
    // 1) per-row fp32 hnorm (same math as the legacy single-row chain)
    if (!op_cast(st, ws, rs.mtp_multi_stage.ptr(), ACL_FLOAT16, rs.mtp_x_f32.ptr(),
                 ACL_FLOAT, dimsGW))
        return fail(rs, "mtp batch cast multi");
    if (!op_mul(st, ws, rs.mtp_x_f32.ptr(), rs.mtp_x_f32.ptr(), rs.mtp_tmp_f32.ptr(), dimsGW,
                dimsGW, dimsGW, ACL_FLOAT))
        return fail(rs, "mtp batch sq");
    if (!op_reduce_sum(st, ws, rs.mtp_tmp_f32.ptr(), rs.mtp_s[0].ptr(), dimsGW, dimsG1, 1,
                       true, ACL_FLOAT))
        return fail(rs, "mtp batch sumsq");
    if (!op_muls(st, ws, rs.mtp_s[0].ptr(), 1.0f / static_cast<float>(Wn),
                 rs.mtp_s[1].ptr(), dimsG1, ACL_FLOAT))
        return fail(rs, "mtp batch mean");
    if (!op_add(st, ws, rs.mtp_s[1].ptr(), rs.mtp_eps_g.ptr(), rs.mtp_s[2].ptr(), dimsG1,
                ACL_FLOAT))
        return fail(rs, "mtp batch eps");
    if (!op_sqrt(st, ws, rs.mtp_s[2].ptr(), rs.mtp_s[3].ptr(), dimsG1, ACL_FLOAT))
        return fail(rs, "mtp batch sqrt");
    if (!op_div(st, ws, rs.mtp_ones_g.ptr(), rs.mtp_s[3].ptr(), rs.mtp_s[0].ptr(), dimsG1,
                dimsG1, dimsG1, ACL_FLOAT))
        return fail(rs, "mtp batch rstd");
    if (!op_mul(st, ws, rs.mtp_x_f32.ptr(), rs.mtp_s[0].ptr(), rs.mtp_tmp_f32.ptr(), dimsGW,
                dimsG1, dimsGW, ACL_FLOAT))
        return fail(rs, "mtp batch norm");
    if (!op_mul(st, ws, rs.mtp_tmp_f32.ptr(), rs.mtp_hnorm_batch.ptr(), rs.mtp_x_f32.ptr(),
                dimsGW, dimsGW, dimsGW, ACL_FLOAT))
        return fail(rs, "mtp batch hn gamma");
    if (!op_cast(st, ws, rs.mtp_x_f32.ptr(), ACL_FLOAT, rs.mtp_hn.ptr(), ACL_FLOAT16, dimsGW))
        return fail(rs, "mtp batch cast hn");
    // 2) hproj: fc_hidden over (row, stream) chunks = single matmul M=G*S over
    //    mtp_hn viewed as [G*S, H] rows.
    if (!matmul_run(rs, st, ws, rs.mtp_fc_hid, rs.mtp_hn.ptr(), rs.mtp_hproj.ptr(),
                    static_cast<int64_t>(G) * Sn))
        return false;
    // 3) en = rmsnorm(emb, enorm) [G,H]; eproj = fc_emb * en [G,H]
    if (!rmsnorm_run(rs, st, ws, rs.mtp_emb_stage.ptr(), rs.mtp_enorm.ptr(), rs.mtp_en.ptr(),
                     G, Hn, rms_eps))
        return false;
    if (!matmul_run(rs, st, ws, rs.mtp_fc_emb, rs.mtp_en.ptr(), rs.mtp_eproj.ptr(), G))
        return false;
    // 4) stk[g, s] = hproj[g, s] + eproj[g] (one 3D broadcast add)
    {
        const int64_t G64 = G, S64 = Sn, H64 = Hn;
        if (!op_add_v(st, ws,
                      nd_dense(rs.mtp_hproj.ptr(), {G64, S64, H64}),
                      nd_dense(rs.mtp_eproj.ptr(), {G64, 1, H64}),
                      nd_dense(rs.mtp_stack[0].ptr(), {G64, S64, H64}), ACL_FLOAT16))
            return fail(rs, "mtp batch stk add");
    }
    prof_mark(rs, st, 22, pprev);  // mtp eh_proj
    // 5) HC attn read (batched)
    if (!hc_read_T(rs, st, ws, rs.mtp_hc_attn, true, rs.mtp_stack[0].ptr(),
                   rs.hc_mixed.ptr(), rs.inject_buf.ptr(), G))
        return false;
    prof_mark(rs, st, 23, pprev);  // mtp hc attn read
    // 6) MTP QSA (batched; kv_only stops after K/V scatter)
    if (!mtp_qsa_rows(rs, r, rs.hc_mixed.ptr(), G, slots_host, kv_only, Sm_eff, st, ws,
                      dynamic_slots))
        return false;
    prof_mark(rs, st, 24, pprev);  // mtp qsa total
    if (kv_only) {
        final_stack = 0;
        return true;
    }
    if (!hc_write_T(rs, st, ws, rs.mtp_stack[0].ptr(), rs.mtp_stack[1].ptr(), rs.y_recv.ptr(),
                    rs.inject_buf.ptr(), G))
        return false;
    // 7) HC ffn read -> blk.40 W4A8 MoE -> HC write
    if (!hc_read_T(rs, st, ws, rs.mtp_hc_ffn, true, rs.mtp_stack[1].ptr(), rs.hc_mixed.ptr(),
                   rs.inject_buf.ptr(), G))
        return false;
    prof_mark(rs, st, 23, pprev);  // mtp hc attn write + ffn read
    if (!moe_w4a8_forward_T(rs, r, static_cast<uint32_t>(text_layers), rs.hc_mixed.ptr(), G, st,
                            ws))
        return false;
    prof_mark(rs, st, 25, pprev);  // mtp moe
    if (!hc_write_T(rs, st, ws, rs.mtp_stack[1].ptr(), rs.mtp_stack[0].ptr(), rs.y_recv.ptr(),
                    rs.inject_buf.ptr(), G))
        return false;
    prof_mark(rs, st, 23, pprev);  // mtp hc ffn write
    // 8) nextn.hc_head read (no inject) -> sample_hidden [G,H]
    if (!hc_read_T(rs, st, ws, rs.mtp_hc_head, false, rs.mtp_stack[0].ptr(),
                   rs.mtp_sample.ptr(), nullptr, G))
        return false;
    prof_mark(rs, st, 26, pprev);  // mtp hc_head read
    final_stack = 0;
    return true;
}

// ------------------------------------------------------------------- PLE
void DeviceQwen4Executor::Impl::host_ple_compute(RankState& rs) {
    float* stk = rs.ple_stack_f.data();
    for (int i = 0; i < W; ++i) stk[i] = h2f(rs.host_ple_stack_h[static_cast<size_t>(i)]);
    float* key = rs.ple_key_f.data();
    for (int i = 0; i < W; ++i) key[i] = h2f(rs.host_ple_key_h[static_cast<size_t>(i)]);
    float* val = rs.ple_val_f.data();
    for (int i = 0; i < H; ++i) val[i] = h2f(rs.host_ple_val_h[static_cast<size_t>(i)]);
    float* kp = rs.ple_kp.data();
    float* qn = rs.ple_qn.data();
    float* G = rs.ple_G.data();
    float* Nn = rs.ple_N.data();
    const float epsf = static_cast<float>(rms_eps);
    for (int s = 0; s < S; ++s) {
        detail::rmsnorm_row(stk + static_cast<size_t>(s) * H,
                            ple_norm_query.data() + static_cast<size_t>(s) * H,
                            qn + static_cast<size_t>(s) * H, H, epsf);
        detail::rmsnorm_row(key + static_cast<size_t>(s) * H,
                            ple_norm_key.data() + static_cast<size_t>(s) * H,
                            kp + static_cast<size_t>(s) * H, H, epsf);
    }
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    for (int s = 0; s < S; ++s) {
        const float* kps = kp + static_cast<size_t>(s) * H;
        const float* qns = qn + static_cast<size_t>(s) * H;
        const float sd = detail::dot_f(kps, qns, static_cast<size_t>(H)) * inv_sqrt_h;
        const float mag = std::sqrt(std::max(std::fabs(sd), 1e-6f));
        const float sval = (sd >= 0.0f ? 1.0f : -1.0f) * mag;
        const float gs = detail::sigmoid_f(sval);
        float* Gs = G + static_cast<size_t>(s) * H;
        for (int d = 0; d < H; ++d) Gs[d] = gs * val[d];
        detail::rmsnorm_row(Gs, ple_norm_conv.data() + static_cast<size_t>(s) * H,
                            Nn + static_cast<size_t>(s) * H, H, epsf);
    }
    float* hist = rs.ple_hist.data();
    for (int ch = 0; ch < W; ++ch) {
        const float* w = ple_conv_w.data() + static_cast<size_t>(ch) * ple_taps;
        float acc = w[ple_taps - 1] * Nn[ch];
        for (int j = 0; j < ple_taps - 1; ++j) {
            const int slot = j * ple_dilation;
            acc += w[j] * hist[static_cast<size_t>(slot) * W + ch];
        }
        const float d = G[ch] + silu_f(acc);
        rs.ple_delta_f[static_cast<size_t>(ch)] = d;
        rs.host_ple_delta_h[static_cast<size_t>(ch)] = f2h(d);
    }
    if (ple_hist_len > 1) {
        std::memmove(hist, hist + W,
                     sizeof(float) * static_cast<size_t>(ple_hist_len - 1) *
                         static_cast<size_t>(W));
    }
    std::memcpy(hist + static_cast<size_t>(ple_hist_len - 1) * W, Nn,
                sizeof(float) * static_cast<size_t>(W));
}

bool DeviceQwen4Executor::Impl::ple_inject_rank(RankState& rs, int r, int pidx,
                                                aclrtStream st, DevWorkspace& ws) {
    (void)r;
    PleDevW& pw = rs.ple[static_cast<size_t>(pidx)];
    if (!matmul_run(rs, st, ws, pw.key, rs.ple_emb_dev.ptr(), rs.ple_key_out.ptr(), 1))
        return false;
    if (!matmul_run(rs, st, ws, pw.value, rs.ple_emb_dev.ptr(), rs.ple_value_out.ptr(), 1))
        return false;
    if (!rs.stack_buf[rs.stack_cur].copy_d2h_async(rs.host_ple_stack_h.data(),
                                                   static_cast<size_t>(W) * 2u, st))
        return fail(rs, "ple d2h stack");
    if (!rs.ple_key_out.copy_d2h_async(rs.host_ple_key_h.data(),
                                       static_cast<size_t>(W) * 2u, st))
        return fail(rs, "ple d2h key");
    if (!rs.ple_value_out.copy_d2h_async(rs.host_ple_val_h.data(),
                                         static_cast<size_t>(H) * 2u, st))
        return fail(rs, "ple d2h val");
    if (aclrtSynchronizeStream(st) != ACL_SUCCESS) return fail(rs, "ple sync");
    host_ple_compute(rs);
    if (!rs.ple_delta_dev.copy_h2d_async(rs.host_ple_delta_h.data(),
                                         static_cast<size_t>(W) * 2u, st))
        return fail(rs, "ple h2d delta");
    const int other = rs.stack_cur ^ 1;
    if (!op_add(st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.ple_delta_dev.ptr(),
                rs.stack_buf[other].ptr(), {S, H}, ACL_FLOAT16))
        return fail(rs, "op_add(ple)");
    rs.stack_cur = other;
    return true;
}

// ------------------------------------------------------------ device PLE
bool DeviceQwen4Executor::Impl::ple_token_math(RankState& rs, aclrtStream st, DevWorkspace& ws,
                                              void* stack_row, void* key_row, void* val_row,
                                              void* delta_out, void* hist_ptr) {
    const int Hn = H;
    const int Wn = W;
    const std::vector<int64_t> dimsW = {S, Hn};
    const std::vector<int64_t> dims4 = {S};
    const std::vector<int64_t> dimsS1 = {S, 1};
    const std::vector<int64_t> dims1H = {1, Hn};
    if (!op_cast(st, ws, stack_row, ACL_FLOAT16, rs.ple_d_stack_f32.ptr(), ACL_FLOAT, {Wn}))
        return fail(rs, "ple cast stack");
    if (!op_cast(st, ws, key_row, ACL_FLOAT16, rs.ple_d_key_f32.ptr(), ACL_FLOAT, {Wn}))
        return fail(rs, "ple cast key");
    if (!op_cast(st, ws, val_row, ACL_FLOAT16, rs.ple_d_val_f32.ptr(), ACL_FLOAT, {Hn}))
        return fail(rs, "ple cast val");
    auto norm_4xH = [&](DevMem& x, DevMem& gamma, DevMem& out, const char* what) -> bool {
        if (!op_mul(st, ws, x.ptr(), x.ptr(), rs.ple_d_tmp_f32.ptr(), dimsW, dimsW, dimsW,
                    ACL_FLOAT))
            return fail(rs, what);
        if (!op_reduce_sum(st, ws, rs.ple_d_tmp_f32.ptr(), rs.ple_d_s0_f32.ptr(), dimsW,
                           dims4, 1, false, ACL_FLOAT))
            return fail(rs, what);
        if (!op_muls(st, ws, rs.ple_d_s0_f32.ptr(), 1.0f / static_cast<float>(Hn),
                     rs.ple_d_s1_f32.ptr(), dims4, ACL_FLOAT))
            return fail(rs, what);
        if (!op_add(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_eps4_f32.ptr(),
                    rs.ple_d_s2_f32.ptr(), dims4, ACL_FLOAT))
            return fail(rs, what);
        if (!op_sqrt(st, ws, rs.ple_d_s2_f32.ptr(), rs.ple_d_s3_f32.ptr(), dims4, ACL_FLOAT))
            return fail(rs, what);
        if (!op_div(st, ws, rs.ple_d_ones4_f32.ptr(), rs.ple_d_s3_f32.ptr(),
                    rs.ple_d_s0_f32.ptr(), dims4, dims4, dims4, ACL_FLOAT))
            return fail(rs, what);
        if (!op_mul(st, ws, x.ptr(), rs.ple_d_s0_f32.ptr(), rs.ple_d_tmp_f32.ptr(), dimsW,
                    dimsS1, dimsW, ACL_FLOAT))
            return fail(rs, what);
        if (!op_mul(st, ws, rs.ple_d_tmp_f32.ptr(), gamma.ptr(), out.ptr(), dimsW, dimsW,
                    dimsW, ACL_FLOAT))
            return fail(rs, what);
        return true;
    };
    if (!norm_4xH(rs.ple_d_key_f32, rs.ple_d_norm_key, rs.ple_d_kp_f32, "ple key norm"))
        return false;
    if (!norm_4xH(rs.ple_d_stack_f32, rs.ple_d_norm_query, rs.ple_d_qn_f32, "ple query norm"))
        return false;
    // dot(Kp, Qn) / sqrt(H) per stream -> sd in ple_d_s1_f32
    if (!op_mul(st, ws, rs.ple_d_kp_f32.ptr(), rs.ple_d_qn_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                dimsW, dimsW, dimsW, ACL_FLOAT))
        return fail(rs, "ple dot mul");
    if (!op_reduce_sum(st, ws, rs.ple_d_tmp_f32.ptr(), rs.ple_d_s0_f32.ptr(), dimsW, dims4,
                       1, false, ACL_FLOAT))
        return fail(rs, "ple dot reduce");
    if (!op_muls(st, ws, rs.ple_d_s0_f32.ptr(), 1.0f / std::sqrt(static_cast<float>(Hn)),
                 rs.ple_d_s1_f32.ptr(), dims4, ACL_FLOAT))
        return fail(rs, "ple dot scale");
    if (!op_abs(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_s2_f32.ptr(), dims4, ACL_FLOAT))
        return fail(rs, "ple sval abs");
    if (!op_clamp_min(st, ws, rs.ple_d_s2_f32.ptr(), 1e-6f, rs.ple_d_s3_f32.ptr(), dims4,
                      ACL_FLOAT))
        return fail(rs, "ple sval clamp");
    if (!op_sqrt(st, ws, rs.ple_d_s3_f32.ptr(), rs.ple_d_s2_f32.ptr(), dims4, ACL_FLOAT))
        return fail(rs, "ple sval sqrt");
    if (!op_sign(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_s0_f32.ptr(), dims4, ACL_FLOAT))
        return fail(rs, "ple sval sign");
    if (!op_mul(st, ws, rs.ple_d_s0_f32.ptr(), rs.ple_d_s2_f32.ptr(), rs.ple_d_s1_f32.ptr(),
                dims4, dims4, dims4, ACL_FLOAT))
        return fail(rs, "ple sval mul");
    // gs = sigmoid(sval) in ple_d_s2_f32; G = gs[4,1] * val[1,H]
    if (!op_sigmoid(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_s2_f32.ptr(), dims4, ACL_FLOAT))
        return fail(rs, "ple sigmoid");
    if (!op_mul(st, ws, rs.ple_d_s2_f32.ptr(), rs.ple_d_val_f32.ptr(), rs.ple_d_G_f32.ptr(),
                dimsS1, dims1H, dimsW, ACL_FLOAT))
        return fail(rs, "ple G mul");
    if (!norm_4xH(rs.ple_d_G_f32, rs.ple_d_norm_conv, rs.ple_d_N_f32, "ple conv norm"))
        return false;
    // dilated 4-tap short-conv over old history (rows 0,3,6) + current N row
    DevMem* acc_cur = &rs.ple_d_acc0_f32;
    DevMem* acc_other = &rs.ple_d_acc1_f32;
    if (!op_mul(st, ws, rs.ple_d_N_f32.ptr(), rs.ple_d_w3.ptr(), acc_cur->ptr(), dimsW, dimsW,
                dimsW, ACL_FLOAT))
        return fail(rs, "ple conv w3");
    const DevMem* wjs[3] = {&rs.ple_d_w0, &rs.ple_d_w1, &rs.ple_d_w2};
    const int dil = ple_dilation;
    for (int j = 0; j < 3; ++j) {
        const uint8_t* hrow = static_cast<const uint8_t*>(hist_ptr) +
                              static_cast<size_t>(j * dil) * static_cast<size_t>(Wn) * 4u;
        if (!op_mul(st, ws, const_cast<uint8_t*>(hrow), wjs[j]->ptr(), rs.ple_d_tmp_f32.ptr(),
                    dimsW, dimsW, dimsW, ACL_FLOAT))
            return fail(rs, "ple conv tap");
        if (!op_add(st, ws, acc_cur->ptr(), rs.ple_d_tmp_f32.ptr(), acc_other->ptr(), dimsW,
                    ACL_FLOAT))
            return fail(rs, "ple conv add");
        DevMem* t = acc_cur;
        acc_cur = acc_other;
        acc_other = t;
    }
    if (!op_silu(st, ws, acc_cur->ptr(), rs.ple_d_tmp_f32.ptr(), dimsW, ACL_FLOAT))
        return fail(rs, "ple conv silu");
    if (!op_add(st, ws, rs.ple_d_G_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                rs.ple_d_tmp2_f32.ptr(), dimsW, ACL_FLOAT))
        return fail(rs, "ple delta add");
    if (!op_cast(st, ws, rs.ple_d_tmp2_f32.ptr(), ACL_FLOAT, delta_out, ACL_FLOAT16, {Wn}))
        return fail(rs, "ple delta cast");
    // Fixed-address history shift: rows 1..8 -> 0..7, row 8 = N (fp32)
    uint8_t* hist_u8 = static_cast<uint8_t*>(hist_ptr);
    const size_t row_bytes = static_cast<size_t>(Wn) * 4u;
    if (!op_muls(st, ws, hist_u8 + row_bytes, 1.0f,
                 rs.ple_d_hist_shift.ptr(), {8, Wn}, ACL_FLOAT))
        return fail(rs, "ple hist shift read");
    if (!op_muls(st, ws, rs.ple_d_hist_shift.ptr(), 1.0f, hist_u8, {8, Wn}, ACL_FLOAT))
        return fail(rs, "ple hist shift write");
    if (!op_muls(st, ws, rs.ple_d_N_f32.ptr(), 1.0f,
                 hist_u8 + 8u * row_bytes, {Wn}, ACL_FLOAT))
        return fail(rs, "ple hist row8");
    return true;
}

bool DeviceQwen4Executor::Impl::ple_device_inject(RankState& rs, aclrtStream st,
                                                  DevWorkspace& ws) {
    PleDevW& pw = rs.ple[0];
    if (!matmul_run(rs, st, ws, pw.key, rs.ple_emb_dev.ptr(), rs.ple_key_out.ptr(), 1))
        return false;
    if (!matmul_run(rs, st, ws, pw.value, rs.ple_emb_dev.ptr(), rs.ple_value_out.ptr(), 1))
        return false;
    if (!ple_token_math(rs, st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.ple_key_out.ptr(),
                        rs.ple_value_out.ptr(), rs.ple_d_delta_f16.ptr(),
                        rs.ple_d_hist.ptr()))
        return false;
    const int other = rs.stack_cur ^ 1;
    if (!op_add(st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.ple_d_delta_f16.ptr(),
                rs.stack_buf[other].ptr(), {S, H}, ACL_FLOAT16))
        return fail(rs, "ple stack add");
    rs.stack_cur = other;
    return true;
}

bool DeviceQwen4Executor::Impl::ple_device_inject_T(RankState& rs, aclrtStream st,
                                                    DevWorkspace& ws, int Tb) {
    PleDevW& pw = rs.ple[0];
    if (!matmul_run(rs, st, ws, pw.key, rs.ple_emb_dev.ptr(), rs.ple_key_out.ptr(), Tb))
        return false;
    if (!matmul_run(rs, st, ws, pw.value, rs.ple_emb_dev.ptr(), rs.ple_value_out.ptr(), Tb))
        return false;
    const int cur = rs.stack_cur;
    const int other = cur ^ 1;
    for (int t = 0; t < Tb; ++t) {
        if (!ple_token_math(rs, st, ws,
                            off16(rs.stack_buf[cur].ptr(), static_cast<int64_t>(t) * W),
                            off16(rs.ple_key_out.ptr(), static_cast<int64_t>(t) * W),
                            off16(rs.ple_value_out.ptr(), static_cast<int64_t>(t) * H),
                            rs.ple_d_delta_f16.ptr(), rs.ple_d_hist.ptr()))
            return false;
        if (!op_add(st, ws,
                    off16(rs.stack_buf[cur].ptr(), static_cast<int64_t>(t) * W),
                    rs.ple_d_delta_f16.ptr(),
                    off16(rs.stack_buf[other].ptr(), static_cast<int64_t>(t) * W), {S, H},
                    ACL_FLOAT16))
            return fail(rs, "ple stack add T");
        if (t < Tb - 1 && Tb >= 2 && Tb <= 8 && rs.alt_ple_hist.bytes() > 0) {
            if (!op_muls(st, ws, rs.ple_d_hist.ptr(), 1.0f,
                         off32(rs.alt_ple_hist.ptr(),
                               static_cast<int64_t>(t) * static_cast<int64_t>(ple_hist_len) * W),
                         {ple_hist_len, W}, ACL_FLOAT))
                return fail(rs, "alt ple hist copy");
        }
    }
    rs.stack_cur = other;
    return true;
}

// ------------------------------------------------------- Phase 6 multi-slot
bool DeviceQwen4Executor::Impl::ple_device_inject_B(RankState& rs, aclrtStream st,
                                                    DevWorkspace& ws, int B,
                                                    const int* row_slot) {
    PleDevW& pw = rs.ple[0];
    if (!matmul_run(rs, st, ws, pw.key, rs.ple_emb_dev.ptr(), rs.ple_key_out.ptr(), B))
        return false;
    if (!matmul_run(rs, st, ws, pw.value, rs.ple_emb_dev.ptr(), rs.ple_value_out.ptr(), B))
        return false;
    const int cur = rs.stack_cur;
    const int other = cur ^ 1;
    const int64_t hist_elems = static_cast<int64_t>(ple_hist_len) * W;
    for (int b = 0; b < B; ++b) {
        void* hist_ptr = off32(rs.ple_d_hist.ptr(),
                               static_cast<int64_t>(row_slot[b]) * hist_elems);
        if (!ple_token_math(rs, st, ws,
                            off16(rs.stack_buf[cur].ptr(), static_cast<int64_t>(b) * W),
                            off16(rs.ple_key_out.ptr(), static_cast<int64_t>(b) * W),
                            off16(rs.ple_value_out.ptr(), static_cast<int64_t>(b) * H),
                            rs.ple_d_delta_f16.ptr(), hist_ptr))
            return false;
        if (!op_add(st, ws,
                    off16(rs.stack_buf[cur].ptr(), static_cast<int64_t>(b) * W),
                    rs.ple_d_delta_f16.ptr(),
                    off16(rs.stack_buf[other].ptr(), static_cast<int64_t>(b) * W), {S, H},
                    ACL_FLOAT16))
            return fail(rs, "ple stack add B");
    }
    rs.stack_cur = other;
    return true;
}

bool DeviceQwen4Executor::Impl::gdn_forward_B(RankState& rs, int r, int gidx, void* x, int B,
                                              const int* row_slot, aclrtStream st,
                                              DevWorkspace& ws) {
    (void)row_slot;  // slot ids arrive through the staged index buffers
    GdnDevW& gw = rs.gdn[static_cast<size_t>(gidx)];
    const int nk_l = rs.nk_l, nv_l = rs.nv_l, kd_l = rs.kd_l, vd_l = rs.vd_l;
    const int Cc = rs.C_conv_l;
    const int Nqkv = 2 * kd_l + 2 * vd_l;
    if (!matmul_run(rs, st, ws, gw.qkvz, x, rs.gdn_qkvz_out.ptr(), B)) return false;
    if (!matmul_run(rs, st, ws, gw.ba, x, rs.gdn_ba_out.ptr(), B)) return false;
    for (int b = 0; b < B; ++b) {
        if (!op_muls(st, ws,
                     off16(rs.gdn_qkvz_out.ptr(), static_cast<int64_t>(b) * Nqkv), 1.0f,
                     off16(rs.gdn_conv_in.ptr(), static_cast<int64_t>(b) * Cc), {Cc},
                     ACL_FLOAT16))
            return fail(rs, "gdn conv input compact B");
    }
    // one batched conv launch: the staged cache index buffer selects each
    // row's slot ([slots, 4, C] state, per-sequence independent, verified
    // bit-identical to separate T=1 launches).
    if (!op_causal_conv1d_v310_decode(
            st, ws, rs.gdn_conv_in.ptr(), gw.conv_w.ptr(), nullptr,
            rs.gconv_state[static_cast<size_t>(gidx)].ptr(), rs.gconv_idx_slot_i32.ptr(),
            rs.gdn_conv_out.ptr(), B, Cc, 4, rs.slots, 1, -1))
        return fail(rs, "causal_conv1d_v310 B");
    const bool fused_gdn = ensure_gdn_fused(rs) && nk_l == 8 && nv_l == 16 && dh == 128 && Cc == 4096;
    if (fused_gdn) {
        if (!launch_gdn_split_l2norm(rs.gdn_split_fn, st, rs.gdn_conv_out.ptr(), rs.gdn_l2q.ptr(),
                                     rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(), B))
            return fail(rs, "gdn_split_l2norm_f16 B");
        if (!launch_gdn_gate_ba(rs.gdn_gate_fn, st, rs.gdn_ba_out.ptr(), gw.dt_bias.ptr(),
                                gw.ssm_a.ptr(), rs.gate_d_f32.ptr(), rs.gate_beta_f16.ptr(), B))
            return fail(rs, "gdn_gate_ba_f16 B");
    } else {
        for (int b = 0; b < B; ++b) {
            const int64_t coff = static_cast<int64_t>(b) * Cc;
            if (!op_muls(st, ws, off16(rs.gdn_conv_out.ptr(), coff), 1.0f,
                         off16(rs.gdn_bq.ptr(), static_cast<int64_t>(b) * kd_l), {kd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact q B");
            if (!op_muls(st, ws, off16(rs.gdn_conv_out.ptr(), coff + kd_l), 1.0f,
                         off16(rs.gdn_bk.ptr(), static_cast<int64_t>(b) * kd_l), {kd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact k B");
            if (!op_muls(st, ws, off16(rs.gdn_conv_out.ptr(), coff + 2 * kd_l), 1.0f,
                         off16(rs.gdn_bv.ptr(), static_cast<int64_t>(b) * vd_l), {vd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact v B");
            if (!op_muls(st, ws,
                         off16(rs.gdn_qkvz_out.ptr(),
                               static_cast<int64_t>(b) * Nqkv + 2 * kd_l + vd_l),
                         1.0f, off16(rs.gdn_bz.ptr(), static_cast<int64_t>(b) * vd_l), {vd_l},
                         ACL_FLOAT16))
                return fail(rs, "gdn compact z B");
        }
        for (int b = 0; b < B; ++b) {
            if (!rmsnorm_run(rs, st, ws, off16(rs.gdn_bq.ptr(), static_cast<int64_t>(b) * kd_l),
                             rs.gdn_l2_gamma.ptr(),
                             off16(rs.gdn_l2q.ptr(), static_cast<int64_t>(b) * kd_l), nk_l, dh,
                             1e-6 / static_cast<double>(dh)))
                return false;
            if (!rmsnorm_run(rs, st, ws, off16(rs.gdn_bk.ptr(), static_cast<int64_t>(b) * kd_l),
                             rs.gdn_l2_gamma.ptr(),
                             off16(rs.gdn_l2k.ptr(), static_cast<int64_t>(b) * kd_l), nk_l, dh,
                             1e-6 / static_cast<double>(dh)))
                return false;
        }
        for (int b = 0; b < B; ++b) {
            const int64_t boff = static_cast<int64_t>(b) * 2 * nv_l;
            const int64_t goff = static_cast<int64_t>(b) * nv_l;
            if (!op_cast(st, ws, off16(rs.gdn_ba_out.ptr(), boff + nv_l), ACL_FLOAT16,
                         off32(rs.gate_a_f32.ptr(), goff), ACL_FLOAT, {nv_l}))
                return fail(rs, "op_cast(gdn a B)");
            if (!op_add(st, ws, off32(rs.gate_a_f32.ptr(), goff), gw.dt_bias.ptr(),
                        off32(rs.gate_b_f32.ptr(), goff), {nv_l}, ACL_FLOAT))
                return fail(rs, "op_add(gdn dt B)");
            if (!op_softplus(st, ws, off32(rs.gate_b_f32.ptr(), goff),
                             off32(rs.gate_c_f32.ptr(), goff), {nv_l}, ACL_FLOAT))
                return fail(rs, "op_softplus(gdn B)");
            if (!op_mul(st, ws, off32(rs.gate_c_f32.ptr(), goff), gw.ssm_a.ptr(),
                        off32(rs.gate_d_f32.ptr(), goff), {nv_l}, {nv_l}, {nv_l}, ACL_FLOAT))
                return fail(rs, "op_mul(gdn ssm_a B)");
            if (!op_cast(st, ws, off16(rs.gdn_ba_out.ptr(), boff), ACL_FLOAT16,
                         off32(rs.gate_a_f32.ptr(), goff), ACL_FLOAT, {nv_l}))
                return fail(rs, "op_cast(gdn b B)");
            if (!op_sigmoid(st, ws, off32(rs.gate_a_f32.ptr(), goff),
                            off32(rs.gate_b_f32.ptr(), goff), {nv_l}, ACL_FLOAT))
                return fail(rs, "op_sigmoid(gdn b B)");
            if (!op_cast(st, ws, off32(rs.gate_b_f32.ptr(), goff), ACL_FLOAT,
                         off16(rs.gate_beta_f16.ptr(), goff), ACL_FLOAT16, {nv_l}))
                return fail(rs, "op_cast(gdn beta B)");
        }
    }
    // one batched recurrent launch (T=B tokens, num_seqs=B, each sequence 1
    // token in its own slot via the staged ssm_state_indices; verified
    // bit-identical to B separate T=1 launches).
    if (!op_recurrent_gdn_v310(
            st, ws, rs.gdn_l2q.ptr(), rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(),
            rs.gate_beta_f16.ptr(), rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
            rs.gdn_seq_ones_i32.ptr(), rs.gdn_sidx_slot_i32.ptr(), rs.gate_d_f32.ptr(),
            nullptr, rs.gdn_o_out.ptr(), B, nk_l, nv_l, dh, rs.slots, B,
            1.0f / std::sqrt(static_cast<float>(dh))))
        return fail(rs, "recurrent_gdn_v310 B");
    if (fused_gdn) {
        if (!launch_gdn_out_norm_z(rs.gdn_out_fn, st, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(),
                                   rs.gdn_qkvz_out.ptr(), rs.gdn_gs.ptr(), B, Nqkv,
                                   2 * kd_l + vd_l, static_cast<float>(rms_eps)))
            return fail(rs, "gdn_out_norm_z_f16 B");
    } else {
        for (int b = 0; b < B; ++b) {
            if (!rmsnorm_run(rs, st, ws, off16(rs.gdn_o_out.ptr(), static_cast<int64_t>(b) * vd_l),
                             gw.ssm_norm.ptr(),
                             off16(rs.gdn_rn.ptr(), static_cast<int64_t>(b) * vd_l), nv_l, dh,
                             rms_eps))
                return false;
        }
        if (!op_sigmoid(st, ws, rs.gdn_bz.ptr(), rs.gdn_zsig.ptr(),
                        {static_cast<int64_t>(B) * vd_l}, ACL_FLOAT16))
            return fail(rs, "op_sigmoid(gdn z B)");
        if (!op_mul(st, ws, rs.gdn_rn.ptr(), rs.gdn_zsig.ptr(), rs.gdn_gs.ptr(), {B, vd_l},
                    {B, vd_l}, {B, vd_l}, ACL_FLOAT16))
            return fail(rs, "op_mul(gdn gated B)");
    }
    if (!matmul_run(rs, st, ws, gw.sout, rs.gdn_gs.ptr(), rs.y_send.ptr(), B)) return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(B), st))
        return fail(rs, "allreduce(gdn B)");
    return true;
}

bool DeviceQwen4Executor::Impl::qsa_forward_core_B(RankState& rs, int r, const QsaDevW& qw,
                                                   DevMem& kvk, DevMem& kvv, void* x, int B,
                                                   const int* row_slot, aclrtStream st,
                                                   DevWorkspace& ws) {
    (void)r;
    const int nq_l = rs.nq_l, nkv_l = rs.nkv_l, hd = rs.hd_q, Gq = rs.G_q;
    const int qdim_l = rs.qdim_l, kvdim_l = rs.kvdim_l, Nqkv = rs.qkv_rows;
    const int nslots = rs.slots;
    const int S = max_seq;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    if (!matmul_run(rs, st, ws, qw.qkv, x, rs.qkv_out.ptr(), B)) return false;
    for (int b = 0; b < B; ++b) {
        const int64_t qoff = static_cast<int64_t>(b) * qdim_l;
        const int64_t koff = static_cast<int64_t>(b) * kvdim_l;
        if (!rmsnorm_run(rs, st, ws,
                         off16(rs.qkv_out.ptr(), static_cast<int64_t>(b) * Nqkv),
                         qw.q_norm.ptr(), off16(rs.q_norm_b.ptr(), qoff), nq_l, hd, rms_eps))
            return false;
        if (!rmsnorm_run(rs, st, ws,
                         off16(rs.qkv_out.ptr(),
                               static_cast<int64_t>(b) * Nqkv + 2 * qdim_l),
                         qw.k_norm.ptr(), off16(rs.k_norm_b.ptr(), koff), nkv_l, hd, rms_eps))
            return false;
        void* rope_b = off16(rs.rope_mat.ptr(), static_cast<int64_t>(b) * hd * hd);
        if (!op_bmm(st, ws, off16(rs.q_norm_b.ptr(), qoff), rope_b,
                    off16(rs.q_rope_b.ptr(), qoff), 1, nq_l, hd, hd, false, ACL_FLOAT16))
            return fail(rs, "bmm(rope q B)");
        if (!op_bmm(st, ws, off16(rs.k_norm_b.ptr(), koff), rope_b,
                    off16(rs.k_rope_b.ptr(), koff), 1, nkv_l, hd, hd, false, ACL_FLOAT16))
            return fail(rs, "bmm(rope k B)");
    }
    // KV scatter: var [nkv_l, slots, max_seq, hd], indices [N, 3] {head, slot,
    // pos}, updates [N, hd]. K for all rows in one launch (k_rope_b is
    // contiguous [B, nkv_l, hd]); V per row (qkv_out rows are strided).
    const std::vector<int64_t> kv_var_dims = {nkv_l, nslots, max_seq, hd};
    const std::vector<int64_t> kv_upd_dims = {nkv_l, hd};
    if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                             kvk, rs.cur_kv_ks, kv_var_dims, rs.kv_idx_i32.ptr(),
                             {static_cast<int64_t>(B) * nkv_l, 3}, rs.k_rope_b.ptr(),
                             static_cast<int64_t>(B) * nkv_l, hd))
        return fail(rs, "scatter kv k B");
    for (int b = 0; b < B; ++b) {
        uint8_t* idx_b = static_cast<uint8_t*>(rs.kv_idx_i32.ptr()) +
                         static_cast<size_t>(b) * static_cast<size_t>(nkv_l) * 3u * 4u;
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp,
                                 rs.kv_s_f16_tmp, kvv, rs.cur_kv_vs, kv_var_dims, idx_b,
                                 {nkv_l, 3},
                                 off16(rs.qkv_out.ptr(),
                                       static_cast<int64_t>(b) * Nqkv + 2 * qdim_l + kvdim_l),
                                 nkv_l, hd))
            return fail(rs, "scatter kv v B");
    }
    // attention per row over that row's slot KV block (scratch reused at 0)
    for (int b = 0; b < B; ++b) {
        const int slot = row_slot[b];
        const int64_t qoff_row = static_cast<int64_t>(b) * qdim_l;
        uint8_t* mask_b = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                          static_cast<size_t>(b) * static_cast<size_t>(Gq) *
                              static_cast<size_t>(S) * 4u;
        for (int lkh = 0; lkh < nkv_l; ++lkh) {
            void* qgrp =
                off16(rs.q_rope_b.ptr(), qoff_row + static_cast<int64_t>(lkh) * Gq * hd);
            const size_t blk_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(nslots) +
                                    static_cast<size_t>(slot)) *
                                   static_cast<size_t>(S);
            uint8_t* kcache = nullptr;
            uint8_t* vcache = nullptr;
            if (rs.kv_i8) {
                const uint8_t* kq = static_cast<const uint8_t*>(kvk.ptr()) + blk_tok * static_cast<size_t>(hd);
                const uint8_t* vq = static_cast<const uint8_t*>(kvv.ptr()) + blk_tok * static_cast<size_t>(hd);
                const uint8_t* ks = static_cast<const uint8_t*>(rs.cur_kv_ks->ptr()) + blk_tok * 2u;
                const uint8_t* vs = static_cast<const uint8_t*>(rs.cur_kv_vs->ptr()) + blk_tok * 2u;
                if (!kv_dequant_rows_i8(st, ws, kq, ks, rs.row_kv_k.ptr(), S, hd) ||
                    !kv_dequant_rows_i8(st, ws, vq, vs, rs.row_kv_v.ptr(), S, hd))
                    return fail(rs, "dequant kv i8 B");
                kcache = static_cast<uint8_t*>(rs.row_kv_k.ptr());
                vcache = static_cast<uint8_t*>(rs.row_kv_v.ptr());
            } else {
                const size_t blk = blk_tok * static_cast<size_t>(hd) * 2u;
                kcache = static_cast<uint8_t*>(kvk.ptr()) + blk;
                vcache = static_cast<uint8_t*>(kvv.ptr()) + blk;
            }
            if (!op_bmm(st, ws, qgrp, kcache, rs.scores_f16.ptr(), 1, Gq, hd, S, true,
                        ACL_FLOAT16))
                return fail(rs, "bmm(scores B)");
            if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Gq, S},
                         ACL_FLOAT16))
                return fail(rs, "op_muls(scores B)");
            if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                         ACL_FLOAT, {Gq, S}))
                return fail(rs, "op_cast(scores B)");
            if (!op_add(st, ws, rs.scores_f32.ptr(), mask_b, rs.scores_masked_f32.ptr(),
                        {Gq, S}, ACL_FLOAT))
                return fail(rs, "op_add(attn mask B)");
            if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                 {Gq, S}, ACL_FLOAT))
                return fail(rs, "op_softmax(scores B)");
            if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                         ACL_FLOAT16, {Gq, S}))
                return fail(rs, "op_cast(probs B)");
            if (!op_bmm(st, ws, rs.probs_f16.ptr(), vcache,
                        off16(rs.attn_b.ptr(), qoff_row + static_cast<int64_t>(lkh) * Gq * hd),
                        1, Gq, S, hd, false, ACL_FLOAT16))
                return fail(rs, "bmm(pv B)");
        }
        if (!op_sigmoid(st, ws,
                        off16(rs.qkv_out.ptr(), static_cast<int64_t>(b) * Nqkv + qdim_l),
                        off16(rs.qsa_gate_sig.ptr(), qoff_row), {nq_l, hd}, ACL_FLOAT16))
            return fail(rs, "op_sigmoid(qsa gate B)");
        if (!op_mul(st, ws, off16(rs.attn_b.ptr(), qoff_row),
                    off16(rs.qsa_gate_sig.ptr(), qoff_row),
                    off16(rs.attn_gated.ptr(), qoff_row), {nq_l, hd}, {nq_l, hd}, {nq_l, hd},
                    ACL_FLOAT16))
            return fail(rs, "op_mul(qsa gate B)");
    }
    if (!matmul_run(rs, st, ws, qw.o_proj, rs.attn_gated.ptr(), rs.y_send.ptr(), B))
        return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(B), st))
        return fail(rs, "allreduce(qsa B)");
    return true;
}

// --------------------------------------------------------------- W4A8 MoE
bool DeviceQwen4Executor::Impl::moe_w4a8_forward(RankState& rs, int r, uint32_t L, void* x,
                                                 aclrtStream st, DevWorkspace& ws) {
    (void)r;
    const int E = rs.E_moe;
    const int Hn = H;
    const int tk = rs.topk_moe;
    const int Ngu = rs.N_gu;
    const int Wml = rs.Wm_l;
    const int SWl = rs.SW_l;
    const int nchunks = rs.moe_chunks;
    MoeDevW& mw0 = rs.moe[static_cast<size_t>(L) * nchunks];
    // --- router: FP16-NZ matmul -> fp32 softmax -> top-k -> i32 ids ->
    //     renormalized fp32 router weights (shared across intermediate slices)
    if (!matmul_run(rs, st, ws, mw0.router, x, rs.moe_router_f16.ptr(), 1)) return false;
    if (!op_cast(st, ws, rs.moe_router_f16.ptr(), ACL_FLOAT16, rs.moe_router_f32.ptr(),
                 ACL_FLOAT, {1, E}))
        return fail(rs, "moe cast router");
    if (!op_softmax_last(st, ws, rs.moe_router_f32.ptr(), rs.moe_probs_f32.ptr(), {1, E},
                         ACL_FLOAT))
        return fail(rs, "moe softmax router");
    if (!op_topk_last(st, ws, rs.moe_probs_f32.ptr(), rs.moe_topk_vals_f32.ptr(),
                      rs.moe_topk_idx_i64.ptr(), 1, E, tk, ACL_FLOAT))
        return fail(rs, "moe topk");
    if (!op_cast(st, ws, rs.moe_topk_idx_i64.ptr(), ACL_INT64, rs.moe_topk_idx_i32.ptr(),
                 ACL_INT32, {1, tk}))
        return fail(rs, "moe cast idx");
    if (!op_reduce_sum(st, ws, rs.moe_topk_vals_f32.ptr(), rs.moe_sum_f32.ptr(), {1, tk},
                       {1, 1}, 1, true, ACL_FLOAT))
        return fail(rs, "moe reduce topk sum");
    if (!op_div(st, ws, rs.moe_topk_vals_f32.ptr(), rs.moe_sum_f32.ptr(), rs.moe_w_f32.ptr(),
                {1, tk}, {1, 1}, {1, tk}, ACL_FLOAT))
        return fail(rs, "moe div topk weights");
    // shared-expert sigmoid gate score (once per layer)
    if (!matmul_run(rs, st, ws, mw0.sgin, x, rs.moe_sgin_f16.ptr(), 1)) return false;
    if (!op_cast(st, ws, rs.moe_sgin_f16.ptr(), ACL_FLOAT16, rs.moe_sgin_f32.ptr(), ACL_FLOAT,
                 {1, 16}))
        return fail(rs, "moe cast sgin");
    if (!op_sigmoid(st, ws, rs.moe_sgin_f32.ptr(), rs.moe_sgin_sig_f32.ptr(), {1, 16},
                    ACL_FLOAT))
        return fail(rs, "moe sigmoid sgin");
    if (!op_cast(st, ws, rs.moe_sgin_sig_f32.ptr(), ACL_FLOAT, rs.moe_sgin_sig_f16.ptr(),
                 ACL_FLOAT16, {1, 16}))
        return fail(rs, "moe cast sgin sig");
    // pack MoE input activations once (K = H, same for every intermediate slice)
    if (!op_w4a8_pack(st, ws, x, rs.moe_x_low.ptr(), rs.moe_x_high.ptr(),
                      rs.moe_x_scale.ptr(), rs.moe_x_sum.ptr(), 1, Hn))
        return fail(rs, "w4a8_pack(x)");
    // intermediate-dimension slices: TP=2 has one slice per rank (HCCL sums after
    // the layer), TP=1 executes both 256-wide slices sequentially and adds them.
    for (int sc = 0; sc < nchunks; ++sc) {
        MoeDevW& mw = rs.moe[static_cast<size_t>(L) * nchunks + sc];
        if (!op_w4a8_int4_matmul_routed(
                st, ws, rs.moe_x_low.ptr(), rs.moe_x_high.ptr(), rs.moe_x_scale.ptr(),
                rs.moe_x_sum.ptr(), mw.codes_gu.ptr(), mw.scale_gu.ptr(), mw.offset_gu.ptr(),
                mw.wsum_gu.ptr(), rs.moe_topk_idx_i32.ptr(), rs.moe_gu_out.ptr(), 1, tk, E,
                Ngu, Hn))
            return fail(rs, "w4a8 routed gate_up");
        if (!op_w4a8_swiglu_pack(st, ws, rs.moe_gu_out.ptr(), rs.moe_d_low.ptr(),
                                 rs.moe_d_high.ptr(), rs.moe_d_scale.ptr(), rs.moe_d_sum.ptr(),
                                 tk, Wml))
            return fail(rs, "w4a8 swiglu_pack");
        if (!op_w4a8_int4_matmul_routed(
                st, ws, rs.moe_d_low.ptr(), rs.moe_d_high.ptr(), rs.moe_d_scale.ptr(),
                rs.moe_d_sum.ptr(), mw.codes_dn.ptr(), mw.scale_dn.ptr(),
                mw.offset_dn.ptr(), mw.wsum_dn.ptr(), rs.moe_topk_idx_i32.ptr(),
                rs.moe_down_out_f16.ptr(), tk, tk, E, Hn, Wml))
            return fail(rs, "w4a8 routed down");
        void* out_ptr = (nchunks == 1)
                            ? rs.y_send.ptr()
                            : (sc == 0 ? rs.moe_chunk_a.ptr() : rs.moe_chunk_b.ptr());
        const bool fused_moe_cb = ensure_qm_fused(rs) && Hn == 2048 && tk == 8 && SWl == 256;
        if (fused_moe_cb) {
            if (!matmul_run(rs, st, ws, mw.sgu, x, rs.moe_sgu_out.ptr(), 1)) return false;
            if (!launch_moe_shared_swiglu(rs.moe_shswi_fn, st, rs.moe_sgu_out.ptr(),
                                          rs.moe_sh_act.ptr(), 1))
                return fail(rs, "moe_shared_swiglu_f16");
            if (!matmul_run(rs, st, ws, mw.sd, rs.moe_sh_act.ptr(), rs.moe_sd_out.ptr(), 1))
                return false;
            if (!launch_moe_weighted_combine(rs.moe_cb_fn, st, rs.moe_down_out_f16.ptr(),
                                             rs.moe_w_f32.ptr(), rs.moe_sd_out.ptr(),
                                             rs.moe_sgin_sig_f16.ptr(), out_ptr, 1))
                return fail(rs, "moe_weighted_combine_f16");
        } else {
            // fp32 weighted reduction over the tk selected experts
            if (!op_cast(st, ws, rs.moe_down_out_f16.ptr(), ACL_FLOAT16, rs.moe_routed_f32.ptr(),
                         ACL_FLOAT, {1, tk, Hn}))
                return fail(rs, "moe cast down out");
            if (!op_mul(st, ws, rs.moe_routed_f32.ptr(), rs.moe_w_f32.ptr(),
                        rs.moe_weighted_f32.ptr(), {1, tk, Hn}, {1, tk, 1}, {1, tk, Hn},
                        ACL_FLOAT))
                return fail(rs, "moe mul router weights");
            if (!op_reduce_sum(st, ws, rs.moe_weighted_f32.ptr(), rs.moe_routed_sum_f32.ptr(),
                               {1, tk, Hn}, {1, Hn}, 1, false, ACL_FLOAT))
                return fail(rs, "moe reduce routed sum");
            if (!op_cast(st, ws, rs.moe_routed_sum_f32.ptr(), ACL_FLOAT,
                         rs.moe_routed_sum_f16.ptr(), ACL_FLOAT16, {1, Hn}))
                return fail(rs, "moe cast routed sum");
            // shared expert slice: fused gate_up -> silu(g)*u -> down * sigmoid(sgin.x)
            if (!matmul_run(rs, st, ws, mw.sgu, x, rs.moe_sgu_out.ptr(), 1)) return false;
            if (!op_silu(st, ws, rs.moe_sgu_out.ptr(), rs.moe_sg_silu.ptr(), {1, SWl}, ACL_FLOAT16))
                return fail(rs, "moe shared silu");
            if (!op_mul(st, ws, rs.moe_sg_silu.ptr(), off16(rs.moe_sgu_out.ptr(), SWl),
                        rs.moe_sh_act.ptr(), {1, SWl}, {1, SWl}, {1, SWl}, ACL_FLOAT16))
                return fail(rs, "moe shared mul");
            if (!matmul_run(rs, st, ws, mw.sd, rs.moe_sh_act.ptr(), rs.moe_sd_out.ptr(), 1))
                return false;
            if (!op_mul(st, ws, rs.moe_sd_out.ptr(), rs.moe_sgin_sig_f16.ptr(),
                        rs.moe_shared_scaled.ptr(), {1, Hn}, {1, 1}, {1, Hn}, ACL_FLOAT16))
                return fail(rs, "moe shared scale");
            if (!op_add(st, ws, rs.moe_routed_sum_f16.ptr(), rs.moe_shared_scaled.ptr(), out_ptr,
                        {1, Hn}, ACL_FLOAT16))
                return fail(rs, "moe add routed+shared");
        }
    }
    if (nchunks == 2) {
        if (!op_add(st, ws, rs.moe_chunk_a.ptr(), rs.moe_chunk_b.ptr(), rs.y_send.ptr(),
                    {1, Hn}, ACL_FLOAT16))
            return fail(rs, "moe add slices");
    }
    // one AllReduce per layer (TP=1: plain D2D copy; TP=2: HCCL sum)
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(), static_cast<uint64_t>(H),
                               st))
        return fail(rs, "allreduce(moe)");
    return true;
}

bool DeviceQwen4Executor::Impl::moe_w4a8_forward_T(RankState& rs, int r, uint32_t L, void* x,
                                                   int Tb, aclrtStream st, DevWorkspace& ws) {
    (void)r;
    const int E = rs.E_moe;
    const int Hn = H;
    const int tk = rs.topk_moe;
    const int Ngu = rs.N_gu;
    const int Wml = rs.Wm_l;
    const int SWl = rs.SW_l;
    const int nchunks = rs.moe_chunks;
    MoeDevW& mw0 = rs.moe[static_cast<size_t>(L) * nchunks];
    double pprev = rs.profile ? now_ms() : 0.0;
    if (!matmul_run(rs, st, ws, mw0.router, x, rs.moe_router_f16.ptr(), Tb)) return false;
    if (!op_cast(st, ws, rs.moe_router_f16.ptr(), ACL_FLOAT16, rs.moe_router_f32.ptr(),
                 ACL_FLOAT, {Tb, E}))
        return fail(rs, "moe cast router T");
    // Mathematically identical to softmax->topk->renorm: softmax is strictly
    // monotonic, so topk(logits) followed by softmax([Tb, tk]) gives the exact
    // same expert indices and normalized weights with a 32x smaller softmax
    // and without the separate reduce_sum + div launches.
    if (!op_topk_last(st, ws, rs.moe_router_f32.ptr(), rs.moe_topk_vals_f32.ptr(),
                      rs.moe_topk_idx_i64.ptr(), Tb, E, tk, ACL_FLOAT))
        return fail(rs, "moe topk T");
    if (!op_cast(st, ws, rs.moe_topk_idx_i64.ptr(), ACL_INT64, rs.moe_topk_idx_i32.ptr(),
                 ACL_INT32, {Tb, tk}))
        return fail(rs, "moe cast idx T");
    if (!op_softmax_last(st, ws, rs.moe_topk_vals_f32.ptr(), rs.moe_w_f32.ptr(), {Tb, tk},
                         ACL_FLOAT))
        return fail(rs, "moe softmax topk T");
    prof_mark(rs, st, 18, pprev);  // moe router/topk/weights
    if (!matmul_run(rs, st, ws, mw0.sgin, x, rs.moe_sgin_f16.ptr(), Tb)) return false;
    if (!op_sigmoid(st, ws, rs.moe_sgin_f16.ptr(), rs.moe_sgin_sig_f16.ptr(), {Tb, 16},
                    ACL_FLOAT16))
        return fail(rs, "moe sigmoid sgin T");
    static const bool kMoeGroupedPrefill = []() {
        const char* e = std::getenv("PROTO_MOE_GROUPED_PREFILL");
        return !(e && e[0] == '0');
    }();
    static const int kMoeGroupedMinRows = []() {
        const char* e = std::getenv("PROTO_MOE_GROUPED_MIN_ROWS");
        if (e && *e) {
            int v = std::atoi(e);
            if (v > 0) return v;
        }
        return 33;
    }();
    const int R_tot = Tb * tk;
    const bool use_grouped =
        kMoeGroupedPrefill && Tb >= kMoeGroupedMinRows && R_tot <= 16384 && (Wml >= 256);

    if (use_grouped) {
        // Phase 14: eager multi-row prefill grouped MoE path.
        // D2H topk_idx (~<=8 KB), O(R_tot+E) host counting-sort by expert id,
        // H2D sorted_tok / inv_perm / group_ends, then 1 grouped gate_up +
        // 1 grouped down launch per layer (reading each expert weight once).
        double sp = rs.profile ? now_ms() : 0.0;
        if (aclrtMemcpyAsync(rs.host_moe_topk_idx.data(),
                             static_cast<size_t>(R_tot) * sizeof(int32_t),
                             rs.moe_topk_idx_i32.ptr(),
                             static_cast<size_t>(R_tot) * sizeof(int32_t),
                             ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS ||
            aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            return fail(rs, "moe grouped d2h topk");
        }
        std::fill(rs.host_moe_counts.begin(), rs.host_moe_counts.end(), 0);
        for (int i = 0; i < R_tot; ++i) {
            int e = rs.host_moe_topk_idx[static_cast<size_t>(i)];
            if (e < 0 || e >= E) e = 0;
            rs.host_moe_counts[static_cast<size_t>(e)]++;
        }
        int64_t acc = 0;
        for (int e = 0; e < E; ++e) {
            rs.host_moe_cursor[static_cast<size_t>(e)] = static_cast<int32_t>(acc);
            acc += rs.host_moe_counts[static_cast<size_t>(e)];
            rs.host_moe_group_ends[static_cast<size_t>(e)] = acc;
        }
        for (int i = 0; i < R_tot; ++i) {
            int e = rs.host_moe_topk_idx[static_cast<size_t>(i)];
            if (e < 0 || e >= E) e = 0;
            const int dst = rs.host_moe_cursor[static_cast<size_t>(e)]++;
            rs.host_moe_sorted_tok[static_cast<size_t>(dst)] = i / tk;
            rs.host_moe_inv_perm[static_cast<size_t>(i)] = dst;
        }
        if (aclrtMemcpyAsync(rs.moe_sorted_tok_i32.ptr(),
                             static_cast<size_t>(R_tot) * sizeof(int32_t),
                             rs.host_moe_sorted_tok.data(),
                             static_cast<size_t>(R_tot) * sizeof(int32_t),
                             ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
            aclrtMemcpyAsync(rs.moe_inv_perm_i32.ptr(),
                             static_cast<size_t>(R_tot) * sizeof(int32_t),
                             rs.host_moe_inv_perm.data(),
                             static_cast<size_t>(R_tot) * sizeof(int32_t),
                             ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
            aclrtMemcpyAsync(rs.moe_group_ends_i64.ptr(),
                             static_cast<size_t>(E) * sizeof(int64_t),
                             rs.host_moe_group_ends.data(),
                             static_cast<size_t>(E) * sizeof(int64_t),
                             ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
            return fail(rs, "moe grouped h2d meta");
        }
        prof_mark(rs, st, 33, sp);  // moe_sub: d2h+sync+sort+h2d
        static const bool kMoePackDedup = []() {
            const char* e = std::getenv("PROTO_MOE_GROUPED_PACK_DEDUP");
            return !(e && e[0] == '0');
        }();
        if (kMoePackDedup && (Hn % 8) == 0 && (Hn % 128) == 0) {
            // Phase 16B: pack unique Tb input rows once (~8x less w4a8_pack work),
            // then gather compact int8/fp32 packed rows into expert-sorted order.
            const int64_t low_i32_cols = Hn / 8;          // Hn/2 bytes as int32 (bit-exact)
            const int64_t sc_f32_cols = (Hn / 128) * 8;   // (Hn/128)*8 fp32 per row
            if (!op_w4a8_pack(st, ws, x, rs.moe_x_low.ptr(), rs.moe_x_high.ptr(),
                              rs.moe_x_scale.ptr(), rs.moe_x_sum.ptr(), Tb, Hn))
                return fail(rs, "w4a8_pack(x grouped dedup)");
            if (!op_index_select_rows(st, ws, rs.moe_x_low.ptr(), Tb, low_i32_cols, ACL_INT32,
                                      rs.moe_sorted_tok_i32.ptr(), R_tot, rs.moe_gx_low.ptr()) ||
                !op_index_select_rows(st, ws, rs.moe_x_high.ptr(), Tb, low_i32_cols, ACL_INT32,
                                      rs.moe_sorted_tok_i32.ptr(), R_tot, rs.moe_gx_high.ptr()) ||
                !op_index_select_rows(st, ws, rs.moe_x_scale.ptr(), Tb, sc_f32_cols, ACL_FLOAT,
                                      rs.moe_sorted_tok_i32.ptr(), R_tot, rs.moe_gx_scale.ptr()) ||
                !op_index_select_rows(st, ws, rs.moe_x_sum.ptr(), Tb, sc_f32_cols, ACL_FLOAT,
                                      rs.moe_sorted_tok_i32.ptr(), R_tot, rs.moe_gx_sum.ptr()))
                return fail(rs, "moe grouped gather packed x");
        } else {
            // Reuse moe_routed_f32 (tk*Hn*M2*4 bytes) as temporary x_g_f16 [R_tot, Hn].
            if (!op_index_select_rows(st, ws, x, Tb, Hn, ACL_FLOAT16,
                                      rs.moe_sorted_tok_i32.ptr(), R_tot,
                                      rs.moe_routed_f32.ptr()))
                return fail(rs, "moe grouped gather x");
            if (!op_w4a8_pack(st, ws, rs.moe_routed_f32.ptr(), rs.moe_gx_low.ptr(),
                              rs.moe_gx_high.ptr(), rs.moe_gx_scale.ptr(), rs.moe_gx_sum.ptr(),
                              R_tot, Hn))
                return fail(rs, "w4a8_pack(x grouped)");
        }
        prof_mark(rs, st, 34, sp);  // moe_sub: pack+gather x
    } else {
        if (!op_w4a8_pack(st, ws, x, rs.moe_x_low.ptr(), rs.moe_x_high.ptr(),
                          rs.moe_x_scale.ptr(), rs.moe_x_sum.ptr(), Tb, Hn))
            return fail(rs, "w4a8_pack(x T)");
    }
    prof_mark(rs, st, 20, pprev);  // moe routed pack
    for (int sc = 0; sc < nchunks; ++sc) {
        MoeDevW& mw = rs.moe[static_cast<size_t>(L) * nchunks + sc];
        if (use_grouped) {
            double sp = rs.profile ? now_ms() : 0.0;
            if (!op_w4a8_int4_matmul_grouped(
                    st, ws, rs.moe_gx_low.ptr(), rs.moe_gx_high.ptr(),
                    rs.moe_gx_scale.ptr(), rs.moe_gx_sum.ptr(), mw.codes_gu.ptr(),
                    mw.scale_gu.ptr(), mw.offset_gu.ptr(), mw.wsum_gu.ptr(),
                    rs.moe_group_ends_i64.ptr(), rs.moe_gu_out.ptr(), R_tot, E, Ngu, Hn))
                return fail(rs, "w4a8 grouped gate_up T");
            prof_mark(rs, st, 35, sp);  // moe_sub: grouped gate_up
            static const bool kMoeGroupedSwigluPack = []() {
                const char* e = std::getenv("PROTO_MOE_GROUPED_SWIGLU_PACK");
                return !(e && e[0] == '0');
            }();
            if (kMoeGroupedSwigluPack) {
                // Fused SwiGLU + pack (tiling MAX_ROUTES raised to 5120; override with PROTO_MOE_SWIGLU_CHUNK=128 on older .so).
                static const int kMoeSwigluChunk = []() {
                    const char* e = std::getenv("PROTO_MOE_SWIGLU_CHUNK");
                    if (e && *e) return std::max(1, std::atoi(e));
                    return 5120;
                }();
                for (int r0 = 0; r0 < R_tot; r0 += kMoeSwigluChunk) {
                    const int rc = std::min(kMoeSwigluChunk, R_tot - r0);
                    const int64_t gu_off = static_cast<int64_t>(r0) * Ngu;
                    const size_t dlo_off = static_cast<size_t>(r0) * static_cast<size_t>(Wml / 2);
                    const int64_t dsc_off = static_cast<int64_t>(r0) * (Wml / 128) * 8;
                    if (!op_w4a8_swiglu_pack(
                            st, ws, off16(rs.moe_gu_out.ptr(), gu_off),
                            static_cast<uint8_t*>(rs.moe_d_low.ptr()) + dlo_off,
                            static_cast<uint8_t*>(rs.moe_d_high.ptr()) + dlo_off,
                            off32(rs.moe_d_scale.ptr(), dsc_off),
                            off32(rs.moe_d_sum.ptr(), dsc_off), rc, Wml))
                        return fail(rs, "w4a8 grouped swiglu_pack T");
                }
            } else {
                // SwiGLU + pack for R_tot > 128 (swiglu_pack kernel limit is 128 rows).
                // Reuse moe_down_out_f16 (tk*Hn*M2*2 bytes) for silu_buf and act_buf.
                void* silu_buf = rs.moe_down_out_f16.ptr();
                void* act_buf = off16(rs.moe_down_out_f16.ptr(),
                                      static_cast<int64_t>(R_tot) * Wml);
                if (!op_silu_v(st, ws,
                               nd_strided(rs.moe_gu_out.ptr(), {R_tot, Wml}, {2 * Wml, 1},
                                          {R_tot, 2 * Wml}, 0),
                               nd_dense(silu_buf, {R_tot, Wml}), ACL_FLOAT16))
                    return fail(rs, "moe grouped silu T");
                if (!op_mul_v(st, ws, nd_dense(silu_buf, {R_tot, Wml}),
                              nd_strided(rs.moe_gu_out.ptr(), {R_tot, Wml}, {2 * Wml, 1},
                                         {R_tot, 2 * Wml}, Wml),
                              nd_dense(act_buf, {R_tot, Wml}), ACL_FLOAT16))
                    return fail(rs, "moe grouped mul T");
                if (!op_w4a8_pack(st, ws, act_buf, rs.moe_d_low.ptr(), rs.moe_d_high.ptr(),
                                  rs.moe_d_scale.ptr(), rs.moe_d_sum.ptr(), R_tot, Wml))
                    return fail(rs, "w4a8_pack(mid grouped)");
            }
            prof_mark(rs, st, 36, sp);  // moe_sub: swiglu+pack
            // Reuse moe_routed_f32 as temporary dn_grouped_f16 [R_tot, Hn].
            if (!op_w4a8_int4_matmul_grouped(
                    st, ws, rs.moe_d_low.ptr(), rs.moe_d_high.ptr(),
                    rs.moe_d_scale.ptr(), rs.moe_d_sum.ptr(), mw.codes_dn.ptr(),
                    mw.scale_dn.ptr(), mw.offset_dn.ptr(), mw.wsum_dn.ptr(),
                    rs.moe_group_ends_i64.ptr(), rs.moe_routed_f32.ptr(), R_tot, E, Hn, Wml))
                return fail(rs, "w4a8 grouped down T");
            prof_mark(rs, st, 37, sp);  // moe_sub: grouped down
            const bool skip_unpermute =
                !(std::getenv("PROTO_HCCL_OVERLAP") && std::getenv("PROTO_HCCL_OVERLAP")[0] == '1' &&
                  nchunks == 1 && tp.world_size() == 2 && Tb >= 64) &&
                ensure_qm_fused(rs) && Hn == 2048 && tk == 8 && SWl == 256;
            if (!skip_unpermute) {
                if (!op_index_select_rows(st, ws, rs.moe_routed_f32.ptr(), R_tot, Hn,
                                          ACL_FLOAT16, rs.moe_inv_perm_i32.ptr(), R_tot,
                                          rs.moe_down_out_f16.ptr()))
                    return fail(rs, "moe grouped unpermute T");
            }
            prof_mark(rs, st, 38, sp);  // moe_sub: unpermute
        } else {
        // Round 2: W4A8 v5c stack-fixed routed kernel supports up to 256 routes
        // (mc <= 32 rows for topk=8), enabling single-chunk quad-8 and pair-16!
        constexpr int kMaxRowsPerChunk = 32;
        for (int m0 = 0; m0 < Tb; m0 += kMaxRowsPerChunk) {
            const int mc = std::min(kMaxRowsPerChunk, Tb - m0);
            const int rows_tk_c = mc * tk;
            const size_t xlo_off = static_cast<size_t>(m0) * static_cast<size_t>(Hn / 2);
            const int64_t xsc_off = static_cast<int64_t>(m0) * (Hn / 128) * 8;
            const int64_t topk_off = static_cast<int64_t>(m0) * tk;
            const int64_t gu_off = static_cast<int64_t>(m0) * tk * Ngu;
            const size_t dlo_off =
                static_cast<size_t>(m0) * static_cast<size_t>(tk) * static_cast<size_t>(Wml / 2);
            const int64_t dsc_off = static_cast<int64_t>(m0) * tk * (Wml / 128) * 8;
            const int64_t dout_off = static_cast<int64_t>(m0) * tk * Hn;
            void* x_lo = static_cast<uint8_t*>(rs.moe_x_low.ptr()) + xlo_off;
            void* x_hi = static_cast<uint8_t*>(rs.moe_x_high.ptr()) + xlo_off;
            void* d_lo = static_cast<uint8_t*>(rs.moe_d_low.ptr()) + dlo_off;
            void* d_hi = static_cast<uint8_t*>(rs.moe_d_high.ptr()) + dlo_off;
            if (!op_w4a8_int4_matmul_routed(
                    st, ws, x_lo, x_hi, off32(rs.moe_x_scale.ptr(), xsc_off),
                    off32(rs.moe_x_sum.ptr(), xsc_off), mw.codes_gu.ptr(),
                    mw.scale_gu.ptr(), mw.offset_gu.ptr(), mw.wsum_gu.ptr(),
                    off32(rs.moe_topk_idx_i32.ptr(), topk_off),
                    off16(rs.moe_gu_out.ptr(), gu_off), mc, rows_tk_c, E, Ngu, Hn))
                return fail(rs, "w4a8 routed gate_up T");
            if (!op_w4a8_swiglu_pack(st, ws, off16(rs.moe_gu_out.ptr(), gu_off), d_lo, d_hi,
                                     off32(rs.moe_d_scale.ptr(), dsc_off),
                                     off32(rs.moe_d_sum.ptr(), dsc_off), rows_tk_c, Wml))
                return fail(rs, "w4a8 swiglu_pack T");
            if (!op_w4a8_int4_matmul_routed(
                    st, ws, d_lo, d_hi, off32(rs.moe_d_scale.ptr(), dsc_off),
                    off32(rs.moe_d_sum.ptr(), dsc_off), mw.codes_dn.ptr(),
                    mw.scale_dn.ptr(), mw.offset_dn.ptr(), mw.wsum_dn.ptr(),
                    off32(rs.moe_topk_idx_i32.ptr(), topk_off),
                    off16(rs.moe_down_out_f16.ptr(), dout_off), rows_tk_c, rows_tk_c, E,
                    Hn, Wml))
                return fail(rs, "w4a8 routed down T");
        }
        }
        prof_mark(rs, st, 20, pprev);  // moe routed gate_up/swiglu/down
        static const bool kHcclOverlap = [] {
            const char* e = std::getenv("PROTO_HCCL_OVERLAP");
            return e && e[0] == '1';
        }();
        const bool do_hccl_ovl = kHcclOverlap && (nchunks == 1) && (tp.world_size() == 2) && (Tb >= 64);
        void* out_ptr = (nchunks == 1)
                            ? rs.y_send.ptr()
                            : (sc == 0 ? rs.moe_chunk_a.ptr() : rs.moe_chunk_b.ptr());
        const bool fused_moe_cb =
            !do_hccl_ovl && ensure_qm_fused(rs) && Hn == 2048 && tk == 8 && SWl == 256;
        if (fused_moe_cb) {
            if (!matmul_run(rs, st, ws, mw.sgu, x, rs.moe_sgu_out.ptr(), Tb)) return false;
            if (!launch_moe_shared_swiglu(rs.moe_shswi_fn, st, rs.moe_sgu_out.ptr(),
                                          rs.moe_sh_act.ptr(), Tb))
                return fail(rs, "moe_shared_swiglu_f16 T");
            if (!matmul_run(rs, st, ws, mw.sd, rs.moe_sh_act.ptr(), rs.moe_sd_out.ptr(), Tb))
                return false;
            prof_mark(rs, st, 19, pprev);  // moe shared expert
            if (use_grouped) {
                if (!launch_moe_weighted_combine_indexed(rs.moe_cb_idx_fn, st,
                                                         rs.moe_routed_f32.ptr(),
                                                         rs.moe_inv_perm_i32.ptr(),
                                                         rs.moe_w_f32.ptr(), rs.moe_sd_out.ptr(),
                                                         rs.moe_sgin_sig_f16.ptr(), out_ptr, Tb,
                                                         R_tot))
                    return fail(rs, "moe_weighted_combine_indexed_f16 T");
            } else {
                if (!launch_moe_weighted_combine(rs.moe_cb_fn, st, rs.moe_down_out_f16.ptr(),
                                                 rs.moe_w_f32.ptr(), rs.moe_sd_out.ptr(),
                                                 rs.moe_sgin_sig_f16.ptr(), out_ptr, Tb))
                    return fail(rs, "moe_weighted_combine_f16 T");
            }
            prof_mark(rs, st, 21, pprev);  // moe combine
        } else {
            if (!op_cast(st, ws, rs.moe_w_f32.ptr(), ACL_FLOAT,
                         rs.moe_routed_f32.ptr(), ACL_FLOAT16, {Tb, tk}))
                return fail(rs, "moe cast router weights f16 T");
            if (!op_bmm(st, ws, rs.moe_routed_f32.ptr(), rs.moe_down_out_f16.ptr(),
                        rs.moe_routed_sum_f16.ptr(), Tb, 1, tk, Hn, false, ACL_FLOAT16))
                return fail(rs, "moe weighted sum bmm T");
            prof_mark(rs, st, 21, pprev);  // moe weighted sum
            if (do_hccl_ovl) {
                if (!tp.allreduce_sum_fp16_async(r, rs.moe_routed_sum_f16.ptr(), rs.y_recv.ptr(),
                                                 static_cast<uint64_t>(Hn) * static_cast<uint64_t>(Tb), st))
                    return fail(rs, "allreduce_async(moe routed T)");
            }
            if (!matmul_run(rs, st, ws, mw.sgu, x, rs.moe_sgu_out.ptr(), Tb)) return false;
            if (!op_silu_v(st, ws,
                           nd_strided(rs.moe_sgu_out.ptr(), {Tb, SWl}, {2 * SWl, 1}, {Tb, 2 * SWl}, 0),
                           nd_dense(rs.moe_sg_silu.ptr(), {Tb, SWl}), ACL_FLOAT16))
                return fail(rs, "moe shared silu T");
            if (!op_mul_v(st, ws, nd_dense(rs.moe_sg_silu.ptr(), {Tb, SWl}),
                          nd_strided(rs.moe_sgu_out.ptr(), {Tb, SWl}, {2 * SWl, 1}, {Tb, 2 * SWl},
                                     SWl),
                          nd_dense(rs.moe_sh_act.ptr(), {Tb, SWl}), ACL_FLOAT16))
                return fail(rs, "moe shared mul T");
            if (!matmul_run(rs, st, ws, mw.sd, rs.moe_sh_act.ptr(), rs.moe_sd_out.ptr(), Tb))
                return false;
            if (!op_mul_v(st, ws, nd_dense(rs.moe_sd_out.ptr(), {Tb, Hn}),
                          nd_strided(rs.moe_sgin_sig_f16.ptr(), {Tb, 1}, {16, 1}, {Tb, 16}, 0),
                          nd_dense(rs.moe_shared_scaled.ptr(), {Tb, Hn}), ACL_FLOAT16))
                return fail(rs, "moe shared scale T");
            prof_mark(rs, st, 19, pprev);  // moe shared expert
            if (do_hccl_ovl) {
                if (!tp.wait_comm(r, st)) return fail(rs, "wait_comm(moe routed T)");
                if (!tp.allreduce_sum_fp16(r, rs.moe_shared_scaled.ptr(), rs.y_send.ptr(),
                                           static_cast<uint64_t>(Hn) * static_cast<uint64_t>(Tb), st))
                    return fail(rs, "allreduce(moe shared T)");
                if (!op_add(st, ws, rs.y_recv.ptr(), rs.y_send.ptr(), rs.y_recv.ptr(),
                            {Tb, Hn}, ACL_FLOAT16))
                    return fail(rs, "moe add ar(routed+shared) T");
                prof_mark(rs, st, 21, pprev);
                return true;
            }
            if (!op_add(st, ws, rs.moe_routed_sum_f16.ptr(), rs.moe_shared_scaled.ptr(), out_ptr,
                        {Tb, Hn}, ACL_FLOAT16))
                return fail(rs, "moe add routed+shared T");
            prof_mark(rs, st, 21, pprev);  // moe combine
        }
    }
    if (nchunks == 2) {
        if (!op_add(st, ws, rs.moe_chunk_a.ptr(), rs.moe_chunk_b.ptr(), rs.y_send.ptr(),
                    {Tb, Hn}, ACL_FLOAT16))
            return fail(rs, "moe add slices T");
    }
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(Hn) * static_cast<uint64_t>(Tb), st))
        return fail(rs, "allreduce(moe T)");
    prof_mark(rs, st, 21, pprev);  // moe final add/AR
    return true;
}

// --------------------------------------------------------------- host prep
void DeviceQwen4Executor::Impl::fill_rope_host(int pos, uint16_t* dst) {
    // Phase 9B: rope_host is pre-initialized with zeros and identity on
    // n >= rope_dim; only the 4*(rope_dim/2) rotation entries change per pos.
    const int hd = hd_q;
    const int half = rope_dim / 2;
    if (pos >= 0 && pos < max_seq) {
        const size_t base = static_cast<size_t>(pos) * static_cast<size_t>(half);
        const uint16_t* cs = rope_cos_tbl.data() + base;
        const uint16_t* sn = rope_sin_tbl.data() + base;
        const uint16_t* nsn = rope_nsin_tbl.data() + base;
        for (int i = 0; i < half; ++i) {
            const size_t r0 = static_cast<size_t>(i) * hd;
            const size_t r1 = static_cast<size_t>(i + half) * hd;
            dst[r0 + i] = cs[i];
            dst[r1 + i] = nsn[i];
            dst[r0 + (i + half)] = sn[i];
            dst[r1 + (i + half)] = cs[i];
        }
        return;
    }
    for (int i = 0; i < half; ++i) {
        const float inv = std::pow(
            cfg.rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = static_cast<float>(pos) * inv;
        const float cs = std::cos(ang);
        const float sn = std::sin(ang);
        dst[static_cast<size_t>(i) * hd + i] = f2h(cs);
        dst[static_cast<size_t>(i + half) * hd + i] = f2h(-sn);
        dst[static_cast<size_t>(i) * hd + (i + half)] = f2h(sn);
        dst[static_cast<size_t>(i + half) * hd + (i + half)] = f2h(cs);
    }
}

void DeviceQwen4Executor::Impl::fill_rope_cs_host(int pos, uint16_t* dst) {
    const int half = rope_dim / 2;
    if (pos >= 0 && pos < max_seq) {
        const size_t base = static_cast<size_t>(pos) * static_cast<size_t>(half);
        std::memcpy(dst, rope_cos_tbl.data() + base, static_cast<size_t>(half) * 2u);
        std::memcpy(dst + half, rope_sin_tbl.data() + base, static_cast<size_t>(half) * 2u);
        return;
    }
    for (int i = 0; i < half; ++i) {
        const float inv = std::pow(
            cfg.rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = static_cast<float>(pos) * inv;
        dst[i] = f2h(std::cos(ang));
        dst[half + i] = f2h(std::sin(ang));
    }
}

void DeviceQwen4Executor::Impl::fill_mask_kv_host(int pos, float* mask_dst, int32_t* kv_dst) {
    // QSA fixed-shape additive attention mask [G_q, max_seq] fp32 (0 for <= pos,
    // -1e9 for > pos) and KV scatter indices [nkv_local, 2] {head, pos}.
    const float neg = -1.0e9f;
    const int upto = (pos < max_seq) ? pos : max_seq - 1;
    for (int g = 0; g < G_q; ++g) {
        float* row = mask_dst + static_cast<size_t>(g) * max_seq;
        for (int sp = 0; sp <= upto; ++sp) row[sp] = 0.0f;
        for (int sp = upto + 1; sp < max_seq; ++sp) row[sp] = neg;
    }
    for (int h = 0; h < nkv_local; ++h) {
        kv_dst[static_cast<size_t>(h) * 3] = h;
        kv_dst[static_cast<size_t>(h) * 3 + 1] = 0;  // slot 0 (legacy single-slot paths)
        kv_dst[static_cast<size_t>(h) * 3 + 2] = pos;
    }
}

void DeviceQwen4Executor::Impl::prepare_pos_host(int pos) {
    fill_rope_host(pos, rope_host.data());
    fill_mask_kv_host(pos, attn_mask_host.data(), kv_idx_host.data());
}

void DeviceQwen4Executor::Impl::fill_embed_host(int token, uint16_t* dst) {
    const TensorView* emb = weights->tensor("token_embd.weight");
    if (!emb) throw std::runtime_error("qwen4_device: missing token_embd.weight");
    int id = token;
    if (id < 0 || id >= vocab_total) id = 0;
    thread_local std::vector<float> row_f32;
    if (row_f32.size() < static_cast<size_t>(H)) {
        row_f32.resize(static_cast<size_t>(H));
    }
    emb->row_f32_into(static_cast<int64_t>(id), row_f32.data());
    for (int d = 0; d < H; ++d) {
        const uint16_t h = f2h(row_f32[static_cast<size_t>(d)]);
        for (int s = 0; s < S; ++s) dst[static_cast<size_t>(s) * H + d] = h;
    }
}

void DeviceQwen4Executor::Impl::fill_embed_slot_pos(int slot, int pos, int token, uint16_t* dst) {
    if (slot >= 0 && slot < static_cast<int>(slot_embed_ov_map.size())) {
        const auto& mp = slot_embed_ov_map[static_cast<size_t>(slot)];
        if (!mp.empty()) {
            const auto& dat = slot_embed_ov_data[static_cast<size_t>(slot)];
            for (const auto& kv : mp) {
                if (kv.first == pos) {
                    const float* vec = dat.data() + static_cast<size_t>(kv.second) * static_cast<size_t>(H);
                    for (int d = 0; d < H; ++d) {
                        const uint16_t h = f2h(vec[d]);
                        for (int s = 0; s < S; ++s) dst[static_cast<size_t>(s) * H + d] = h;
                    }
                    return;
                }
            }
        }
    }
    fill_embed_host(token, dst);
}

void DeviceQwen4Executor::Impl::fill_ple_host(int token, const std::vector<int>& hist,
                                              uint16_t* ple_dst) {
    const std::vector<uint64_t> rows = ngram_rows_one(ngram, cfg, token, hist);
    const TensorView* table = weights->tensor("per_layer_token_embd.weight");
    if (!table) {
        throw std::runtime_error("qwen4_device: missing per_layer_token_embd.weight");
    }
    std::vector<float> rowbuf(static_cast<size_t>(ple_width));
    for (int h = 0; h < ple_heads; ++h) {
        table->row_f32_into(static_cast<int64_t>(rows[static_cast<size_t>(h)]), rowbuf.data());
        for (int d = 0; d < ple_width; ++d) {
            ple_dst[static_cast<size_t>(h) * ple_width + d] = f2h(rowbuf[static_cast<size_t>(d)]);
        }
    }
}

void DeviceQwen4Executor::Impl::prepare_token_host(int token, int pos, bool need_ple) {
    fill_embed_slot_pos(0, pos, token, embed_host.data());
    prepare_pos_host(pos);
    if (need_ple && ple_enabled) fill_ple_host(token, slot_seq_ids[0], ple_emb_host.data());
}

void DeviceQwen4Executor::Impl::prepare_batch_host(const std::vector<int>& ids, int pos0, int Tb,
                                                   bool need_ple, int Sm_eff) {
    std::vector<int> hist = slot_seq_ids[0];
    hist.reserve(hist.size() + static_cast<size_t>(Tb));
    const float neg = -1.0e9f;
    for (int t = 0; t < Tb; ++t) {
        const int token = ids[static_cast<size_t>(t)];
        const int pos = pos0 + t;
        fill_embed_slot_pos(0, pos, token, embed_host.data() + static_cast<size_t>(t) * static_cast<size_t>(W));
        fill_rope_cs_host(pos, rope_cs_host.data() + static_cast<size_t>(t) * 64u);
        if (!(qm_fused_env_enabled() && G_q == 8 && nkv_local == 1 && hd_q == 256 &&
              rope_dim == 64)) {
            fill_rope_host(pos, rope_host.data() +
                                    static_cast<size_t>(t) * static_cast<size_t>(hd_q) *
                                        static_cast<size_t>(hd_q));
        }
        const int upto = (pos < Sm_eff) ? pos : Sm_eff - 1;
        float* mask_dst = attn_mask_host.data() +
                          static_cast<size_t>(t) * static_cast<size_t>(G_q) *
                              static_cast<size_t>(Sm_eff);
        for (int gq = 0; gq < G_q; ++gq) {
            float* row = mask_dst + static_cast<size_t>(gq) * static_cast<size_t>(Sm_eff);
            for (int sp = 0; sp <= upto; ++sp) row[sp] = 0.0f;
            for (int sp = upto + 1; sp < Sm_eff; ++sp) row[sp] = neg;
        }
        for (int h = 0; h < nkv_local; ++h) {
            int32_t* idx = kv_idx_host.data() +
                           static_cast<size_t>(t) * static_cast<size_t>(nkv_local) * 3u +
                           static_cast<size_t>(h) * 3u;
            idx[0] = h;
            idx[1] = 0;
            idx[2] = pos;
        }
        if (need_ple && ple_enabled) {
            fill_ple_host(token, hist,
                          ple_emb_host.data() +
                              static_cast<size_t>(t) * static_cast<size_t>(H));
        }
        hist.push_back(token);
    }
}

// ------------------------------------------------------------------ CPU MoE
void DeviceQwen4Executor::Impl::moe_cpu_layer(uint32_t L, const float* x, float* y) {
    const int Hn = H;
    const int E = static_cast<int>(cfg.num_experts);
    const int Kk = static_cast<int>(cfg.num_experts_per_tok);
    const int Wm = static_cast<int>(cfg.moe_intermediate_size);
    const int SW = static_cast<int>(cfg.shared_expert_intermediate_size);
    std::fill(y, y + Hn, 0.0f);

    const std::string ln = "blk." + std::to_string(L) + ".";
    const TensorView* router_tv = tensor_of(ln + "ffn_gate_inp.weight");
    const TensorView* sgin_tv = tensor_of(ln + "ffn_gate_inp_shexp.weight");
    const TensorView* g_tv = tensor_of(ln + "ffn_gate_exps.weight");
    const TensorView* u_tv = tensor_of(ln + "ffn_up_exps.weight");
    const TensorView* d_tv = tensor_of(ln + "ffn_down_exps.weight");
    const TensorView* sg_tv = tensor_of(ln + "ffn_gate_shexp.weight");
    const TensorView* su_tv = tensor_of(ln + "ffn_up_shexp.weight");
    const TensorView* sd_tv = tensor_of(ln + "ffn_down_shexp.weight");

    const float* router_f32 = const_cast<TensorView*>(router_tv)->dequantized();
    const float* sgin_row = const_cast<TensorView*>(sgin_tv)->dequantized();

    // --- router logits + softmax + top-K (tie -> smaller index) ---------------
    float* logits = moe_logits.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < E; ++e) {
        const float* row = router_f32 + static_cast<size_t>(e) * Hn;
        float acc = 0.0f;
        for (int i = 0; i < Hn; ++i) acc += row[i] * x[i];
        logits[e] = acc;
    }
    {
        float mx = logits[0];
        for (int e = 1; e < E; ++e) mx = std::max(mx, logits[e]);
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) {
            logits[e] = std::exp(logits[e] - mx);
            sum += logits[e];
        }
        const float inv = 1.0f / sum;
        for (int e = 0; e < E; ++e) logits[e] *= inv;
    }
    std::iota(moe_idx.begin(), moe_idx.end(), 0);
    std::partial_sort(moe_idx.begin(), moe_idx.begin() + Kk, moe_idx.end(),
                      [&](int a, int b) {
                          return logits[a] > logits[b] ||
                                 (logits[a] == logits[b] && a < b);
                      });
    float denom = 0.0f;
    for (int j = 0; j < Kk; ++j) denom += logits[moe_idx[static_cast<size_t>(j)]];
    for (int j = 0; j < Kk; ++j) {
        moe_w[static_cast<size_t>(j)] =
            logits[moe_idx[static_cast<size_t>(j)]] / denom;
    }

    // --- routed experts: raw quantized rows straigh from the mmap -----------
    const GgmlType gt = g_tv->info().type;
    const GgmlType ut = u_tv->info().type;
    const GgmlType dt = d_tv->info().type;
    const uint8_t* graw = weights->file().tensor_data(g_tv->info());
    const uint8_t* uraw = weights->file().tensor_data(u_tv->info());
    const uint8_t* draw = weights->file().tensor_data(d_tv->info());
    if (!graw || !uraw || !draw)
        throw std::runtime_error("qwen4_device: MoE raw tensor data unavailable");
    const size_t g_rb = ggml_type_row_bytes(gt, static_cast<size_t>(Hn));
    const size_t u_rb = ggml_type_row_bytes(ut, static_cast<size_t>(Hn));
    const size_t d_rb = ggml_type_row_bytes(dt, static_cast<size_t>(Wm));
    if (!g_rb || !u_rb || !d_rb)
        throw std::runtime_error("qwen4_device: MoE row bytes invalid");

    float* hbuf = moe_hbuf.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2)
#endif
    for (int j = 0; j < Kk; ++j) {
        for (int i = 0; i < Wm; ++i) {
            const int e = moe_idx[static_cast<size_t>(j)];
            const size_t erow = static_cast<size_t>(e) * static_cast<size_t>(Wm);
            const uint8_t* rg = graw + (erow + static_cast<size_t>(i)) * g_rb;
            const uint8_t* ru = uraw + (erow + static_cast<size_t>(i)) * u_rb;
            const float gv =
                artifact::row_dot_f32(gt, rg, x, static_cast<size_t>(Hn), artifact::DotMode::kFast);
            const float uv =
                artifact::row_dot_f32(ut, ru, x, static_cast<size_t>(Hn), artifact::DotMode::kFast);
            hbuf[static_cast<size_t>(j) * Wm + i] = silu_f(gv) * uv;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int o = 0; o < Hn; ++o) {
        float acc = 0.0f;
        for (int j = 0; j < Kk; ++j) {
            const int e = moe_idx[static_cast<size_t>(j)];
            const size_t erow = static_cast<size_t>(e) * static_cast<size_t>(Hn);
            const uint8_t* rd = draw + (erow + static_cast<size_t>(o)) * d_rb;
            const float s = artifact::row_dot_f32(
                dt, rd, hbuf + static_cast<size_t>(j) * Wm, static_cast<size_t>(Wm),
                artifact::DotMode::kFast);
            acc += moe_w[static_cast<size_t>(j)] * s;
        }
        y[o] = acc;
    }

    // --- shared expert -------------------------------------------------------
    {
        float sg_dot = 0.0f;
        for (int i = 0; i < Hn; ++i) sg_dot += sgin_row[i] * x[i];
        const float score = sigmoid_f(sg_dot);
        const GgmlType sgt = sg_tv->info().type;
        const GgmlType sut = su_tv->info().type;
        const GgmlType sdt = sd_tv->info().type;
        const uint8_t* sgr = weights->file().tensor_data(sg_tv->info());
        const uint8_t* sur = weights->file().tensor_data(su_tv->info());
        const uint8_t* sdr = weights->file().tensor_data(sd_tv->info());
        if (!sgr || !sur || !sdr)
            throw std::runtime_error("qwen4_device: shared expert data unavailable");
        const size_t sgrb = ggml_type_row_bytes(sgt, static_cast<size_t>(Hn));
        const size_t surb = ggml_type_row_bytes(sut, static_cast<size_t>(Hn));
        const size_t sdrb = ggml_type_row_bytes(sdt, static_cast<size_t>(SW));
        if (!sgrb || !surb || !sdrb)
            throw std::runtime_error("qwen4_device: shared expert row bytes invalid");
        float* sh = moe_sh.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < SW; ++i) {
            const float gv = artifact::row_dot_f32(
                sgt, sgr + static_cast<size_t>(i) * sgrb, x, static_cast<size_t>(Hn),
                artifact::DotMode::kFast);
            const float uv = artifact::row_dot_f32(
                sut, sur + static_cast<size_t>(i) * surb, x, static_cast<size_t>(Hn),
                artifact::DotMode::kFast);
            sh[i] = silu_f(gv) * uv;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int o = 0; o < Hn; ++o) {
            const float dv = artifact::row_dot_f32(
                sdt, sdr + static_cast<size_t>(o) * sdrb, sh, static_cast<size_t>(SW),
                artifact::DotMode::kFast);
            y[o] += score * dv;
        }
    }
}

// ------------------------------------------------------------------ forward
void DeviceQwen4Executor::Impl::reset_slot_state(int slot, bool reset_mtp) {
    if (slot < 0 || slot >= slots) return;
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        DevWorkspace& ws = tp.workspace(r);
        const int Cc = rs.C_conv_l;
        const int64_t gconv_elems = 4LL * Cc;
        const int64_t gdn_elems = static_cast<int64_t>(rs.nv_l) * rs.dh * rs.dh;
        for (int g = 0; g < rs.n_gdn; ++g) {
            void* gcs = off16(rs.gconv_state[static_cast<size_t>(g)].ptr(),
                              static_cast<int64_t>(slot) * gconv_elems);
            if (!op_muls(st, ws, rs.zero_pad.ptr(), 0.0f, gcs, {gconv_elems}, ACL_FLOAT16))
                rs.err = true;
            void* gds = off16(rs.gdn_state[static_cast<size_t>(g)].ptr(),
                              static_cast<int64_t>(slot) * gdn_elems);
            if (!op_muls(st, ws, rs.zero_pad.ptr(), 0.0f, gds, {gdn_elems}, ACL_FLOAT16))
                rs.err = true;
        }
        if (ple_enabled && rs.moe_w4a8) {
            const int64_t pe = static_cast<int64_t>(ple_hist_len) * W;
            void* ph = off32(rs.ple_d_hist.ptr(), static_cast<int64_t>(slot) * pe);
            if (!op_muls(st, ws, rs.zero_pad.ptr(), 0.0f, ph, {pe}, ACL_FLOAT))
                rs.err = true;
        }
        if (reset_mtp && rs.mtp) {
            // Phase 7 Core-3: clear only this slot's MTP KV slices (all local
            // KV heads, max_seq*hd elements per head); other slots untouched.
            const size_t slice_elems =
                static_cast<size_t>(rs.max_seq) * static_cast<size_t>(rs.hd_q);
            const size_t slice_bytes = slice_elems * (rs.kv_i8 ? 1u : 2u);
            for (int lkh = 0; lkh < rs.nkv_l; ++lkh) {
                const int64_t off_elems =
                    (static_cast<int64_t>(lkh) * rs.slots + slot) *
                    static_cast<int64_t>(slice_elems);
                void* pk = static_cast<uint8_t*>(rs.mtp_kv_k.ptr()) + off_elems * (rs.kv_i8 ? 1 : 2);
                void* pv = static_cast<uint8_t*>(rs.mtp_kv_v.ptr()) + off_elems * (rs.kv_i8 ? 1 : 2);
                if (aclrtMemsetAsync(pk, slice_bytes, 0, slice_bytes, st) != ACL_SUCCESS ||
                    aclrtMemsetAsync(pv, slice_bytes, 0, slice_bytes, st) != ACL_SUCCESS)
                    rs.err = true;
                if (rs.kv_i8) {
                    const int64_t off_s = (static_cast<int64_t>(lkh) * rs.slots + slot) * rs.max_seq;
                    const size_t sb = static_cast<size_t>(rs.max_seq) * 2u;
                    if (aclrtMemsetAsync(off16(rs.mtp_kv_ks.ptr(), off_s), sb, 0, sb, st) != ACL_SUCCESS ||
                        aclrtMemsetAsync(off16(rs.mtp_kv_vs.ptr(), off_s), sb, 0, sb, st) != ACL_SUCCESS)
                        rs.err = true;
                }
            }
        }
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) rs.err = true;
    });
    check_errors("reset slot state");
    for (int r = 0; r < world; ++r) {
        if (!ranks[r]) continue;
        if (ple_enabled) {
            const size_t pe = static_cast<size_t>(ple_hist_len) * static_cast<size_t>(W);
            auto& h = ranks[r]->ple_hist;
            if (h.size() >= (static_cast<size_t>(slot) + 1) * pe)
                std::fill(h.begin() + static_cast<size_t>(slot) * pe,
                          h.begin() + (static_cast<size_t>(slot) + 1) * pe, 0.0f);
        }
    }
    slot_seq_len[static_cast<size_t>(slot)] = 0;
    slot_seq_ids[static_cast<size_t>(slot)].clear();
    slot_embed_ov_data[static_cast<size_t>(slot)].clear();
    slot_embed_ov_map[static_cast<size_t>(slot)].clear();
}

void DeviceQwen4Executor::Impl::zero_and_reset() {
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        aclrtStream st = tp.stream(r);
        for (auto& m : rs.gconv_state) m.zero_async(st);
        for (auto& m : rs.gdn_state) m.zero_async(st);
        if (ple_enabled && rs.moe_w4a8) rs.ple_d_hist.zero_async(st);
        if (rs.mtp) {
            rs.mtp_kv_k.zero_async(st);
            rs.mtp_kv_v.zero_async(st);
            if (rs.kv_i8) {
                rs.mtp_kv_ks.zero_async(st);
                rs.mtp_kv_vs.zero_async(st);
            }
        }
    });
    for (int r = 0; r < world; ++r) {
        if (ranks[r]) {
            std::fill(ranks[r]->ple_hist.begin(), ranks[r]->ple_hist.end(), 0.0f);
            std::fill(ranks[r]->prof, ranks[r]->prof + 40, 0.0);
        }
    }
    for (int s = 0; s < slots; ++s) {
        slot_seq_len[static_cast<size_t>(s)] = 0;
        slot_seq_ids[static_cast<size_t>(s)].clear();
    }
}

void DeviceQwen4Executor::Impl::check_errors(const char* where) {
    for (int r = 0; r < world; ++r) {
        if (ranks[r] && ranks[r]->err) {
            ok_flag = false;
            throw std::runtime_error(std::string("qwen4_device: device op failure at ") + where);
        }
    }
}

void DeviceQwen4Executor::Impl::prof_mark(RankState& rs, aclrtStream st, int cat, double& prev) {
    if (!rs.profile) return;
    if (aclrtSynchronizeStream(st) != ACL_SUCCESS) rs.err = true;
    const double t = now_ms();
    rs.prof[cat] += t - prev;
    prev = t;
    const uint64_t ops = g_op_launches;
    rs.prof_ops[cat] += static_cast<double>(ops - rs.prof_op_snap);
    rs.prof_ops[38] += static_cast<double>(ops - rs.prof_op_snap);
    rs.prof_op_snap = ops;
}

void DeviceQwen4Executor::Impl::reset_prof() {
    last_prof = DeviceQwen4Executor::StageProfile();
}

void DeviceQwen4Executor::Impl::dbg_add_dev(const DevMem& m, size_t elems_fp16, aclrtStream st,
                                            DbgStat& d) {
    if (elems_fp16 > dbg_host.size()) dbg_host.resize(elems_fp16);
    if (!m.copy_d2h_async(dbg_host.data(), elems_fp16 * 2u, st)) return;
    if (aclrtSynchronizeStream(st) != ACL_SUCCESS) return;
    for (size_t i = 0; i < elems_fp16; ++i) d.add_value(h2f(dbg_host[i]));
}

void DeviceQwen4Executor::Impl::dbg_reset_stats() {
    if (!debug_stats) return;
    for (auto* v : {&d_attn_mixed, &d_attn_inject, &d_mixer_y, &d_stack_attn, &d_ffn_mixed,
                     &d_moe_y, &d_stack_moe}) {
        for (auto& s : *v) s = DbgStat();
    }
    d_final = DbgStat();
}

void DeviceQwen4Executor::Impl::dbg_print_stats() const {
    if (!debug_stats) return;
    auto pr = [](const char* name, const DbgStat& d) {
        std::fprintf(stderr, "  %-16s min=%.4g max=%.4g nonfinite=%d\n", name, d.mn, d.mx,
                     d.nf);
    };
    for (int L = 0; L < text_layers; ++L) {
        std::fprintf(stderr, "layer %d%s\n", L,
                     cfg.is_full_attention(static_cast<uint32_t>(L)) ? " (QSA)" : " (GDN)");
        const size_t i = static_cast<size_t>(L);
        pr("attn_mixed", d_attn_mixed[i]);
        pr("attn_inject", d_attn_inject[i]);
        pr("mixer_y", d_mixer_y[i]);
        pr("stack_after_attn", d_stack_attn[i]);
        pr("ffn_mixed", d_ffn_mixed[i]);
        pr("moe_y", d_moe_y[i]);
        pr("stack_after_moe", d_stack_moe[i]);
    }
    pr("final_h", d_final);
}

void DeviceQwen4Executor::Impl::snapshot_states_rank(RankState& rs, aclrtStream st) {
    // Slot-0 slices only (legacy T=1/T=2 single-slot graphs and MTP rollback).
    for (size_t i = 0; i < rs.gconv_snap.size(); ++i) {
        if (!rs.gconv_snap[i].copy_d2d_async(rs.gconv_state[i].ptr(),
                                             rs.gconv_snap[i].bytes(), st))
            rs.err = true;
    }
    for (size_t i = 0; i < rs.gdn_snap.size(); ++i) {
        if (!rs.gdn_snap[i].copy_d2d_async(rs.gdn_state[i].ptr(), rs.gdn_snap[i].bytes(),
                                           st))
            rs.err = true;
    }
    if (ple_enabled && rs.moe_w4a8 && rs.ple_hist_snap.bytes() > 0 &&
        rs.ple_hist_snap.bytes() <= rs.ple_d_hist.bytes()) {
        if (!rs.ple_hist_snap.copy_d2d_async(rs.ple_d_hist.ptr(), rs.ple_hist_snap.bytes(), st))
            rs.err = true;
    }
}

void DeviceQwen4Executor::Impl::restore_states_rank(RankState& rs, aclrtStream st) {
    for (size_t i = 0; i < rs.gconv_snap.size(); ++i) {
        if (!rs.gconv_state[i].copy_d2d_async(rs.gconv_snap[i].ptr(), rs.gconv_snap[i].bytes(),
                                              st))
            rs.err = true;
    }
    for (size_t i = 0; i < rs.gdn_snap.size(); ++i) {
        if (!rs.gdn_state[i].copy_d2d_async(rs.gdn_snap[i].ptr(), rs.gdn_snap[i].bytes(), st))
            rs.err = true;
    }
    if (ple_enabled && rs.moe_w4a8 && rs.ple_hist_snap.bytes() > 0 &&
        rs.ple_hist_snap.bytes() <= rs.ple_d_hist.bytes()) {
        if (!rs.ple_d_hist.copy_d2d_async(rs.ple_hist_snap.ptr(), rs.ple_hist_snap.bytes(), st))
            rs.err = true;
    }
}

void DeviceQwen4Executor::Impl::snapshot_states_full_rank(RankState& rs, aclrtStream st) {
    for (size_t i = 0; i < rs.full_gconv_snap.size(); ++i) {
        if (!rs.full_gconv_snap[i].copy_d2d_async(rs.gconv_state[i].ptr(),
                                                  rs.full_gconv_snap[i].bytes(), st))
            rs.err = true;
    }
    for (size_t i = 0; i < rs.full_gdn_snap.size(); ++i) {
        if (!rs.full_gdn_snap[i].copy_d2d_async(rs.gdn_state[i].ptr(),
                                                rs.full_gdn_snap[i].bytes(), st))
            rs.err = true;
    }
    if (ple_enabled && rs.moe_w4a8 && rs.full_ple_snap.bytes() > 0 &&
        rs.full_ple_snap.bytes() == rs.ple_d_hist.bytes()) {
        if (!rs.full_ple_snap.copy_d2d_async(rs.ple_d_hist.ptr(), rs.full_ple_snap.bytes(), st))
            rs.err = true;
    }
}

void DeviceQwen4Executor::Impl::restore_states_full_rank(RankState& rs, aclrtStream st) {
    for (size_t i = 0; i < rs.full_gconv_snap.size(); ++i) {
        if (!rs.gconv_state[i].copy_d2d_async(rs.full_gconv_snap[i].ptr(),
                                              rs.full_gconv_snap[i].bytes(), st))
            rs.err = true;
    }
    for (size_t i = 0; i < rs.full_gdn_snap.size(); ++i) {
        if (!rs.gdn_state[i].copy_d2d_async(rs.full_gdn_snap[i].ptr(),
                                            rs.full_gdn_snap[i].bytes(), st))
            rs.err = true;
    }
    if (ple_enabled && rs.moe_w4a8 && rs.full_ple_snap.bytes() > 0 &&
        rs.full_ple_snap.bytes() == rs.ple_d_hist.bytes()) {
        if (!rs.ple_d_hist.copy_d2d_async(rs.full_ple_snap.ptr(), rs.full_ple_snap.bytes(), st))
            rs.err = true;
    }
}

void DeviceQwen4Executor::Impl::snapshot_ckpt_rank(RankState& rs, int slot, aclrtStream st) {
    if (slot < 0 || slot >= kMaxCkpt) {
        rs.err = true;
        return;
    }
    auto& cg = rs.ckpt_gconv[static_cast<size_t>(slot)];
    auto& cd = rs.ckpt_gdn[static_cast<size_t>(slot)];
    for (size_t i = 0; i < rs.gconv_state.size(); ++i) {
        if (!cg[i].copy_d2d_async(rs.gconv_state[i].ptr(), cg[i].bytes(), st))
            rs.err = true;
    }
    for (size_t i = 0; i < rs.gdn_state.size(); ++i) {
        if (!cd[i].copy_d2d_async(rs.gdn_state[i].ptr(), cd[i].bytes(), st))
            rs.err = true;
    }
    if (ple_enabled && rs.moe_w4a8 &&
        rs.ckpt_ple[static_cast<size_t>(slot)].bytes() > 0 &&
        rs.ckpt_ple[static_cast<size_t>(slot)].bytes() <= rs.ple_d_hist.bytes()) {
        if (!rs.ckpt_ple[static_cast<size_t>(slot)].copy_d2d_async(
                rs.ple_d_hist.ptr(), rs.ckpt_ple[static_cast<size_t>(slot)].bytes(), st))
            rs.err = true;
    }
}

void DeviceQwen4Executor::Impl::restore_ckpt_rank(RankState& rs, int slot, aclrtStream st) {
    if (slot < 0 || slot >= kMaxCkpt) {
        rs.err = true;
        return;
    }
    auto& cg = rs.ckpt_gconv[static_cast<size_t>(slot)];
    auto& cd = rs.ckpt_gdn[static_cast<size_t>(slot)];
    for (size_t i = 0; i < rs.gconv_state.size(); ++i) {
        if (!rs.gconv_state[i].copy_d2d_async(cg[i].ptr(), cg[i].bytes(), st)) rs.err = true;
    }
    for (size_t i = 0; i < rs.gdn_state.size(); ++i) {
        if (!rs.gdn_state[i].copy_d2d_async(cd[i].ptr(), cd[i].bytes(), st)) rs.err = true;
    }
    if (ple_enabled && rs.moe_w4a8 &&
        rs.ckpt_ple[static_cast<size_t>(slot)].bytes() > 0 &&
        rs.ckpt_ple[static_cast<size_t>(slot)].bytes() <= rs.ple_d_hist.bytes()) {
        if (!rs.ple_d_hist.copy_d2d_async(
                rs.ckpt_ple[static_cast<size_t>(slot)].ptr(),
                rs.ckpt_ple[static_cast<size_t>(slot)].bytes(), st))
            rs.err = true;
    }
}

bool DeviceQwen4Executor::Impl::w4a8_layer_body(RankState& rs, int r, int L, int pos,
                                                aclrtStream st, DevWorkspace& ws) {
    (void)pos;
    const bool is_qsa = layer_qsa_idx[static_cast<size_t>(L)] >= 0;
    const int li = is_qsa ? layer_qsa_idx[static_cast<size_t>(L)]
                          : layer_gdn_idx[static_cast<size_t>(L)];
    const int pidx = layer_ple_idx[static_cast<size_t>(L)];
    const bool has_ple = pidx >= 0;
    double prev = rs.profile ? now_ms() : 0.0;
    if (has_ple) {
        if (!ple_device_inject(rs, st, ws)) return false;
        prof_mark(rs, st, 3, prev);
    }
    if (!hc_read(rs, st, ws, rs.hc_attn[static_cast<size_t>(L)], true,
                 rs.stack_buf[rs.stack_cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr()))
        return false;
    if (debug_stats && r == 0 && !rs.err) {
        dbg_add_dev(rs.hc_mixed, static_cast<size_t>(H), st,
                    d_attn_mixed[static_cast<size_t>(L)]);
        dbg_add_dev(rs.inject_buf, static_cast<size_t>(S), st,
                    d_attn_inject[static_cast<size_t>(L)]);
    }
    prof_mark(rs, st, 0, prev);
    if (is_qsa) {
        if (!qsa_forward(rs, r, li, rs.hc_mixed.ptr(), st, ws)) return false;
        prof_mark(rs, st, 2, prev);
    } else {
        if (!gdn_forward(rs, r, li, rs.hc_mixed.ptr(), st, ws)) return false;
        prof_mark(rs, st, 1, prev);
    }
    if (debug_stats && r == 0 && !rs.err)
        dbg_add_dev(rs.y_recv, static_cast<size_t>(H), st, d_mixer_y[static_cast<size_t>(L)]);
    if (!hc_write(rs, st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.y_recv.ptr(),
                  rs.inject_buf.ptr()))
        return false;
    if (debug_stats && r == 0 && !rs.err)
        dbg_add_dev(rs.stack_buf[rs.stack_cur], static_cast<size_t>(W), st,
                    d_stack_attn[static_cast<size_t>(L)]);
    prof_mark(rs, st, 0, prev);
    if (!hc_read(rs, st, ws, rs.hc_ffn[static_cast<size_t>(L)], true,
                 rs.stack_buf[rs.stack_cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr()))
        return false;
    if (debug_stats && r == 0 && !rs.err)
        dbg_add_dev(rs.hc_mixed, static_cast<size_t>(H), st, d_ffn_mixed[static_cast<size_t>(L)]);
    prof_mark(rs, st, 0, prev);
    if (!moe_w4a8_forward(rs, r, static_cast<uint32_t>(L), rs.hc_mixed.ptr(), st, ws))
        return false;
    prof_mark(rs, st, 6, prev);
    if (debug_stats && r == 0 && !rs.err)
        dbg_add_dev(rs.y_recv, static_cast<size_t>(H), st, d_moe_y[static_cast<size_t>(L)]);
    if (!hc_write(rs, st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.y_recv.ptr(),
                  rs.inject_buf.ptr()))
        return false;
    if (debug_stats && r == 0 && !rs.err)
        dbg_add_dev(rs.stack_buf[rs.stack_cur], static_cast<size_t>(W), st,
                    d_stack_moe[static_cast<size_t>(L)]);
    prof_mark(rs, st, 0, prev);
    return true;
}

bool DeviceQwen4Executor::Impl::final_rank_body(RankState& rs, int r, aclrtStream st,
                                                DevWorkspace& ws, bool with_head) {
    if (!with_head) return true;
    double prev = rs.profile ? now_ms() : 0.0;
    if (!hc_read(rs, st, ws, rs.output_hc, false, rs.stack_buf[rs.stack_cur].ptr(),
                 rs.final_h.ptr(), nullptr))
        return false;
    if (debug_stats && r == 0 && !rs.err)
        dbg_add_dev(rs.final_h, static_cast<size_t>(H), st, d_final);
    prof_mark(rs, st, 10, prev);
    if (!matmul_run(rs, st, ws, rs.head, rs.final_h.ptr(), rs.logits_local.ptr(), 1))
        return false;
    prof_mark(rs, st, 5, prev);
    return true;
}

bool DeviceQwen4Executor::Impl::w4a8_full_body(RankState& rs, int r, int pos, aclrtStream st,
                                               DevWorkspace& ws) {
    if (!op_muls(st, ws, rs.embed_stage.ptr(), 1.0f, rs.stack_buf[0].ptr(),
                 {static_cast<int64_t>(W)}, ACL_FLOAT16))
        return fail(rs, "embed stage copy");
    rs.stack_cur = 0;
    if (rs.profile) {
        std::fill(rs.prof, rs.prof + 40, 0.0);
        std::fill(rs.prof_ops, rs.prof_ops + 40, 0.0);
        rs.prof_op_snap = g_op_launches;
        rs.prof_op_start = g_op_launches;
    }
    for (int L = 0; L < text_layers; ++L) {
        if (!w4a8_layer_body(rs, r, L, pos, st, ws)) return false;
    }
    if (!final_rank_body(rs, r, st, ws, true)) return false;
    return true;
}

// Phase 5B: batched T=2 body (M=Tb dense matmuls, per-token elementwise/
// attention/state updates, one AllReduce of Tb*H per mixer/MoE layer).
bool DeviceQwen4Executor::Impl::w4a8_layer_body_T(RankState& rs, int r, int L, int Tb,
                                                  int Sm_eff, aclrtStream st, DevWorkspace& ws) {
    const bool is_qsa = layer_qsa_idx[static_cast<size_t>(L)] >= 0;
    const int li = is_qsa ? layer_qsa_idx[static_cast<size_t>(L)]
                          : layer_gdn_idx[static_cast<size_t>(L)];
    const int pidx = layer_ple_idx[static_cast<size_t>(L)];
    double prev = rs.profile ? now_ms() : 0.0;
    if (pidx >= 0) {
        if (!ple_device_inject_T(rs, st, ws, Tb)) return false;
        prof_mark(rs, st, 3, prev);
    }
    int cur = rs.stack_cur;
    if (!hc_read_T(rs, st, ws, rs.hc_attn[static_cast<size_t>(L)], true,
                   rs.stack_buf[cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr(), Tb))
        return false;
    prof_mark(rs, st, 0, prev);
    if (is_qsa) {
        if (rs.kv_i8) {
            rs.cur_kv_ks = &rs.kv_ks[static_cast<size_t>(li)];
            rs.cur_kv_vs = &rs.kv_vs[static_cast<size_t>(li)];
        }
        if (!qsa_forward_core_T(rs, r, rs.qsa[static_cast<size_t>(li)],
                                rs.kv_k[static_cast<size_t>(li)],
                                rs.kv_v[static_cast<size_t>(li)], rs.hc_mixed.ptr(), Tb, Sm_eff,
                                st, ws))
            return false;
        prof_mark(rs, st, 2, prev);
    } else {
        if (!gdn_forward_T(rs, r, li, rs.hc_mixed.ptr(), Tb, st, ws)) return false;
        prof_mark(rs, st, 1, prev);
    }
    if (!hc_write_T(rs, st, ws, rs.stack_buf[cur].ptr(), rs.stack_buf[cur ^ 1].ptr(),
                    rs.y_recv.ptr(), rs.inject_buf.ptr(), Tb))
        return false;
    rs.stack_cur = cur ^ 1;
    cur = rs.stack_cur;
    prof_mark(rs, st, 0, prev);
    if (!hc_read_T(rs, st, ws, rs.hc_ffn[static_cast<size_t>(L)], true,
                   rs.stack_buf[cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr(), Tb))
        return false;
    prof_mark(rs, st, 0, prev);
    if (!moe_w4a8_forward_T(rs, r, static_cast<uint32_t>(L), rs.hc_mixed.ptr(), Tb, st, ws))
        return false;
    prof_mark(rs, st, 6, prev);
    if (!hc_write_T(rs, st, ws, rs.stack_buf[cur].ptr(), rs.stack_buf[cur ^ 1].ptr(),
                    rs.y_recv.ptr(), rs.inject_buf.ptr(), Tb))
        return false;
    rs.stack_cur = cur ^ 1;
    prof_mark(rs, st, 0, prev);
    return true;
}

bool DeviceQwen4Executor::Impl::w4a8_full_body_T(RankState& rs, int r, int Tb, int Sm_eff,
                                                 aclrtStream st, DevWorkspace& ws) {
    if (!op_muls(st, ws, rs.embed_stage.ptr(), 1.0f, rs.stack_buf[0].ptr(),
                 {static_cast<int64_t>(Tb) * static_cast<int64_t>(W)}, ACL_FLOAT16))
        return fail(rs, "embed stage copy T");
    rs.stack_cur = 0;
    if (rs.profile) {
        std::fill(rs.prof, rs.prof + 40, 0.0);
        std::fill(rs.prof_ops, rs.prof_ops + 40, 0.0);
        rs.prof_op_snap = g_op_launches;
        rs.prof_op_start = g_op_launches;
    }
    for (int L = 0; L < text_layers; ++L) {
        if (!w4a8_layer_body_T(rs, r, L, Tb, Sm_eff, st, ws)) return false;
    }
    double prev = rs.profile ? now_ms() : 0.0;
    if (!hc_read_T(rs, st, ws, rs.output_hc, false, rs.stack_buf[rs.stack_cur].ptr(),
                   rs.final_h.ptr(), nullptr, Tb))
        return false;
    prof_mark(rs, st, 10, prev);
    if (!matmul_run(rs, st, ws, rs.head, rs.final_h.ptr(), rs.logits_local.ptr(), Tb))
        return false;
    if (topk_in_graph && Tb >= 2 && Tb <= 8 && !argmax_dev_disabled.load()) {
        if (!op_topk_last(st, ws, rs.logits_local.ptr(), rs.logits_topk_val.ptr(),
                          rs.logits_topk_idx.ptr(), Tb, rs.vocab_l, 2, ACL_FLOAT16)) {
            argmax_dev_disabled.store(true);
        }
    }
    prof_mark(rs, st, 5, prev);
    return true;
}

// Phase 6: multi-slot batch body (B rows; row b processes one token for the
// slot row_slot[b]). Dense projections / HC / MoE / head run with M=B; GDN
// conv + recurrent run as single batched launches with slot indices staged on
// device; QSA attention runs per row over that row's slot KV block.
bool DeviceQwen4Executor::Impl::w4a8_layer_body_B(RankState& rs, int r, int L, int B,
                                                  const int* row_slot, aclrtStream st,
                                                  DevWorkspace& ws) {
    const bool is_qsa = layer_qsa_idx[static_cast<size_t>(L)] >= 0;
    const int li = is_qsa ? layer_qsa_idx[static_cast<size_t>(L)]
                          : layer_gdn_idx[static_cast<size_t>(L)];
    const int pidx = layer_ple_idx[static_cast<size_t>(L)];
    double prev = rs.profile ? now_ms() : 0.0;
    if (pidx >= 0) {
        if (!ple_device_inject_B(rs, st, ws, B, row_slot)) return false;
        prof_mark(rs, st, 3, prev);
    }
    int cur = rs.stack_cur;
    if (!hc_read_T(rs, st, ws, rs.hc_attn[static_cast<size_t>(L)], true,
                   rs.stack_buf[cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr(), B))
        return false;
    prof_mark(rs, st, 0, prev);
    if (is_qsa) {
        if (rs.kv_i8) {
            rs.cur_kv_ks = &rs.kv_ks[static_cast<size_t>(li)];
            rs.cur_kv_vs = &rs.kv_vs[static_cast<size_t>(li)];
        }
        if (!qsa_forward_core_B(rs, r, rs.qsa[static_cast<size_t>(li)],
                                rs.kv_k[static_cast<size_t>(li)],
                                rs.kv_v[static_cast<size_t>(li)], rs.hc_mixed.ptr(), B,
                                row_slot, st, ws))
            return false;
        prof_mark(rs, st, 2, prev);
    } else {
        if (!gdn_forward_B(rs, r, li, rs.hc_mixed.ptr(), B, row_slot, st, ws)) return false;
        prof_mark(rs, st, 1, prev);
    }
    if (!hc_write_T(rs, st, ws, rs.stack_buf[cur].ptr(), rs.stack_buf[cur ^ 1].ptr(),
                    rs.y_recv.ptr(), rs.inject_buf.ptr(), B))
        return false;
    rs.stack_cur = cur ^ 1;
    cur = rs.stack_cur;
    prof_mark(rs, st, 0, prev);
    if (!hc_read_T(rs, st, ws, rs.hc_ffn[static_cast<size_t>(L)], true,
                   rs.stack_buf[cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr(), B))
        return false;
    prof_mark(rs, st, 0, prev);
    if (!moe_w4a8_forward_T(rs, r, static_cast<uint32_t>(L), rs.hc_mixed.ptr(), B, st, ws))
        return false;
    prof_mark(rs, st, 6, prev);
    if (!hc_write_T(rs, st, ws, rs.stack_buf[cur].ptr(), rs.stack_buf[cur ^ 1].ptr(),
                    rs.y_recv.ptr(), rs.inject_buf.ptr(), B))
        return false;
    rs.stack_cur = cur ^ 1;
    prof_mark(rs, st, 0, prev);
    return true;
}

bool DeviceQwen4Executor::Impl::w4a8_full_body_B(RankState& rs, int r, int B,
                                                 const int* row_slot, aclrtStream st,
                                                 DevWorkspace& ws) {
    if (!op_muls(st, ws, rs.embed_stage.ptr(), 1.0f, rs.stack_buf[0].ptr(),
                 {static_cast<int64_t>(B) * static_cast<int64_t>(W)}, ACL_FLOAT16))
        return fail(rs, "embed stage copy B");
    rs.stack_cur = 0;
    if (rs.profile) {
        std::fill(rs.prof, rs.prof + 40, 0.0);
        std::fill(rs.prof_ops, rs.prof_ops + 40, 0.0);
        rs.prof_op_snap = g_op_launches;
        rs.prof_op_start = g_op_launches;
    }
    for (int L = 0; L < text_layers; ++L) {
        if (!w4a8_layer_body_B(rs, r, L, B, row_slot, st, ws)) return false;
    }
    double prev = rs.profile ? now_ms() : 0.0;
    if (!hc_read_T(rs, st, ws, rs.output_hc, false, rs.stack_buf[rs.stack_cur].ptr(),
                   rs.final_h.ptr(), nullptr, B))
        return false;
    prof_mark(rs, st, 10, prev);
    if (!matmul_run(rs, st, ws, rs.head, rs.final_h.ptr(), rs.logits_local.ptr(), B))
        return false;
    prof_mark(rs, st, 5, prev);
    return true;
}

// ---------------------------------------------------------------------------
// Phase 7: generic eager row-batch primitives (slot-major rows r = g*steps+t)
// ---------------------------------------------------------------------------
// Dynamic slot selection everywhere goes through device-side staged index
// buffers: QSA KV gathers via op_index_select_rows into the fixed scratch rows
// row_kv_k/v [nkv_l*G, max_seq*hd], PLE history via op_index_select_rows /
// op_scatter_nd_update_fp32 around the fixed row_ple_hist block, GDN conv via
// one multi-token launch and recurrent via per-step B=G launches. Numerically
// each row behaves like the single-token T=1 path.

bool DeviceQwen4Executor::Impl::ple_device_inject_rows(RankState& rs, aclrtStream st,
                                                       DevWorkspace& ws, int G, int steps,
                                                       int R, bool alt_mode) {
    PleDevW& pw = rs.ple[0];
    if (!matmul_run(rs, st, ws, pw.key, rs.ple_emb_dev.ptr(), rs.ple_key_out.ptr(), R))
        return false;
    if (!matmul_run(rs, st, ws, pw.value, rs.ple_emb_dev.ptr(), rs.ple_value_out.ptr(), R))
        return false;
    // Gather each group's PLE history rows [slot_g*hist_len + rr] into the fixed
    // block [g*hist_len + rr, W] with a device-side dynamic index buffer.
    const int64_t hist_rows = static_cast<int64_t>(rs.slots) * ple_hist_len;
    const int n_gather = G * ple_hist_len;
    if (!op_index_select_rows(st, ws, rs.ple_d_hist.ptr(), hist_rows, W, ACL_FLOAT,
                              rs.ple_hist_idx_i32.ptr(), n_gather, rs.row_ple_hist.ptr()))
        return fail(rs, "index_select(ple hist rows)");
    const int cur = rs.stack_cur;
    const int other = cur ^ 1;
    const int64_t hist_elems = static_cast<int64_t>(ple_hist_len) * W;
    if (ple_vec && R > 1) {
        // Phase 9B (9.3B): vectorized PLE across all R rows.
        const int64_t R64 = R, S64 = S, H64 = H, W64 = W;
        const std::vector<int64_t> dimsRSH = {R64, S64, H64};
        const std::vector<int64_t> dimsRS = {R64, S64};
        const std::vector<int64_t> dimsRS1 = {R64, S64, 1};
        const std::vector<int64_t> dimsR1H = {R64, 1, H64};
        const std::vector<int64_t> dims1SH = {1, S64, H64};
        const std::vector<int64_t> dimsRW = {R64, W64};
        const std::vector<int64_t> dims1W = {1, W64};
        const std::vector<int64_t> dimsW = {S64, H64};
        if (!op_cast(st, ws, rs.stack_buf[cur].ptr(), ACL_FLOAT16, rs.ple_d_stack_f32.ptr(),
                     ACL_FLOAT, {R64 * W64}))
            return fail(rs, "ple vec cast stack");
        if (!op_cast(st, ws, rs.ple_key_out.ptr(), ACL_FLOAT16, rs.ple_d_key_f32.ptr(),
                     ACL_FLOAT, {R64 * W64}))
            return fail(rs, "ple vec cast key");
        if (!op_cast(st, ws, rs.ple_value_out.ptr(), ACL_FLOAT16, rs.ple_d_val_f32.ptr(),
                     ACL_FLOAT, {R64 * H64}))
            return fail(rs, "ple vec cast val");
        auto norm_RxSH = [&](void* x, void* gamma, void* out, const char* what) -> bool {
            if (!op_mul(st, ws, x, x, rs.ple_d_tmp_f32.ptr(), dimsRSH, dimsRSH, dimsRSH,
                        ACL_FLOAT))
                return fail(rs, what);
            if (!op_reduce_sum(st, ws, rs.ple_d_tmp_f32.ptr(), rs.ple_d_s0_f32.ptr(), dimsRSH,
                               dimsRS, 2, false, ACL_FLOAT))
                return fail(rs, what);
            if (!op_muls(st, ws, rs.ple_d_s0_f32.ptr(), 1.0f / static_cast<float>(H),
                         rs.ple_d_s1_f32.ptr(), dimsRS, ACL_FLOAT))
                return fail(rs, what);
            if (!op_add(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_eps4_f32.ptr(),
                        rs.ple_d_s2_f32.ptr(), dimsRS, ACL_FLOAT))
                return fail(rs, what);
            if (!op_sqrt(st, ws, rs.ple_d_s2_f32.ptr(), rs.ple_d_s3_f32.ptr(), dimsRS,
                         ACL_FLOAT))
                return fail(rs, what);
            if (!op_div(st, ws, rs.ple_d_ones4_f32.ptr(), rs.ple_d_s3_f32.ptr(),
                        rs.ple_d_s0_f32.ptr(), dimsRS, dimsRS, dimsRS, ACL_FLOAT))
                return fail(rs, what);
            if (!op_mul(st, ws, x, rs.ple_d_s0_f32.ptr(), rs.ple_d_tmp_f32.ptr(), dimsRSH,
                        dimsRS1, dimsRSH, ACL_FLOAT))
                return fail(rs, what);
            if (!op_mul(st, ws, rs.ple_d_tmp_f32.ptr(), gamma, out, dimsRSH, dims1SH, dimsRSH,
                        ACL_FLOAT))
                return fail(rs, what);
            return true;
        };
        if (!norm_RxSH(rs.ple_d_key_f32.ptr(), rs.ple_d_norm_key.ptr(), rs.ple_d_kp_f32.ptr(),
                       "ple vec key norm"))
            return false;
        if (!norm_RxSH(rs.ple_d_stack_f32.ptr(), rs.ple_d_norm_query.ptr(),
                       rs.ple_d_qn_f32.ptr(), "ple vec query norm"))
            return false;
        if (!op_mul(st, ws, rs.ple_d_kp_f32.ptr(), rs.ple_d_qn_f32.ptr(),
                    rs.ple_d_tmp_f32.ptr(), dimsRSH, dimsRSH, dimsRSH, ACL_FLOAT))
            return fail(rs, "ple vec dot mul");
        if (!op_reduce_sum(st, ws, rs.ple_d_tmp_f32.ptr(), rs.ple_d_s0_f32.ptr(), dimsRSH,
                           dimsRS, 2, false, ACL_FLOAT))
            return fail(rs, "ple vec dot reduce");
        if (!op_muls(st, ws, rs.ple_d_s0_f32.ptr(), 1.0f / std::sqrt(static_cast<float>(H)),
                     rs.ple_d_s1_f32.ptr(), dimsRS, ACL_FLOAT))
            return fail(rs, "ple vec dot scale");
        if (!op_abs(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_s2_f32.ptr(), dimsRS, ACL_FLOAT))
            return fail(rs, "ple vec sval abs");
        if (!op_clamp_min(st, ws, rs.ple_d_s2_f32.ptr(), 1e-6f, rs.ple_d_s3_f32.ptr(), dimsRS,
                          ACL_FLOAT))
            return fail(rs, "ple vec sval clamp");
        if (!op_sqrt(st, ws, rs.ple_d_s3_f32.ptr(), rs.ple_d_s2_f32.ptr(), dimsRS, ACL_FLOAT))
            return fail(rs, "ple vec sval sqrt");
        if (!op_sign(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_s0_f32.ptr(), dimsRS, ACL_FLOAT))
            return fail(rs, "ple vec sval sign");
        if (!op_mul(st, ws, rs.ple_d_s0_f32.ptr(), rs.ple_d_s2_f32.ptr(), rs.ple_d_s1_f32.ptr(),
                    dimsRS, dimsRS, dimsRS, ACL_FLOAT))
            return fail(rs, "ple vec sval mul");
        if (!op_sigmoid(st, ws, rs.ple_d_s1_f32.ptr(), rs.ple_d_s2_f32.ptr(), dimsRS,
                        ACL_FLOAT))
            return fail(rs, "ple vec sigmoid");
        if (!op_mul(st, ws, rs.ple_d_s2_f32.ptr(), rs.ple_d_val_f32.ptr(), rs.ple_d_G_f32.ptr(),
                    dimsRS1, dimsR1H, dimsRSH, ACL_FLOAT))
            return fail(rs, "ple vec G mul");
        const bool fast_prefill_g1 = (G == 1 && !alt_mode);
        const bool fast_prefill_multi = (G > 1 && !alt_mode);
        void* n_dst = fast_prefill_g1 ? off32(rs.ple_d_N_f32.ptr(), hist_elems)
                                      : (fast_prefill_multi ? rs.ple_d_tmp2_f32.ptr()
                                                            : rs.ple_d_N_f32.ptr());
        if (!norm_RxSH(rs.ple_d_G_f32.ptr(), rs.ple_d_norm_conv.ptr(), n_dst,
                       "ple vec conv norm"))
            return false;
        const DevMem* wjs[3] = {&rs.ple_d_w0, &rs.ple_d_w1, &rs.ple_d_w2};
        const int dil = ple_dilation;
        void* conv_out_ptr = nullptr;
        if (fast_prefill_g1) {
            // Contiguous [ple_hist_len + R, W] 4-tap dilated conv for G==1 prefill.
            if (!op_muls(st, ws, rs.row_ple_hist.ptr(), 1.0f, rs.ple_d_N_f32.ptr(),
                         {ple_hist_len, W64}, ACL_FLOAT))
                return fail(rs, "ple vec hist prefix");
            DevMem* acc_cur = &rs.ple_d_acc0_f32;
            DevMem* acc_other = &rs.ple_d_acc1_f32;
            if (!op_mul(st, ws, n_dst, rs.ple_d_w3.ptr(), acc_cur->ptr(), dimsRW, dims1W,
                        dimsRW, ACL_FLOAT))
                return fail(rs, "ple vec conv w3");
            for (int j = 0; j < 3; ++j) {
                void* tap_ptr =
                    off32(rs.ple_d_N_f32.ptr(), static_cast<int64_t>(j * dil) * W64);
                if (!op_mul(st, ws, tap_ptr, wjs[j]->ptr(), rs.ple_d_tmp_f32.ptr(), dimsRW,
                            dims1W, dimsRW, ACL_FLOAT))
                    return fail(rs, "ple vec conv tap");
                if (!op_add(st, ws, acc_cur->ptr(), rs.ple_d_tmp_f32.ptr(), acc_other->ptr(),
                            dimsRW, ACL_FLOAT))
                    return fail(rs, "ple vec conv add");
                DevMem* t = acc_cur;
                acc_cur = acc_other;
                acc_other = t;
            }
            conv_out_ptr = acc_cur->ptr();
            if (!op_muls(st, ws, off32(rs.ple_d_N_f32.ptr(), R64 * W64), 1.0f,
                         rs.row_ple_hist.ptr(), {ple_hist_len, W64}, ACL_FLOAT))
                return fail(rs, "ple vec hist suffix");
        } else if (fast_prefill_multi) {
            // Phase 10B: per-group contiguous [ple_hist_len + steps, W] 4-tap dilated conv
            // for batched prefill (G > 1, !alt_mode): G * 7 ops instead of R * 10 ops.
            const int64_t st64 = steps;
            const std::vector<int64_t> dimsSW = {st64, W64};
            void* n_win = off32(rs.ple_d_N_f32.ptr(), hist_elems);
            for (int g = 0; g < G; ++g) {
                void* hist_g =
                    off32(rs.row_ple_hist.ptr(), static_cast<int64_t>(g) * hist_elems);
                void* n_src =
                    off32(rs.ple_d_tmp2_f32.ptr(), static_cast<int64_t>(g) * st64 * W64);
                void* out_g =
                    off32(rs.ple_d_acc0_f32.ptr(), static_cast<int64_t>(g) * st64 * W64);
                if (!op_muls(st, ws, hist_g, 1.0f, rs.ple_d_N_f32.ptr(), {ple_hist_len, W64},
                             ACL_FLOAT) ||
                    !op_muls(st, ws, n_src, 1.0f, n_win, dimsSW, ACL_FLOAT))
                    return fail(rs, "ple vec grp prefix");
                if (!op_mul(st, ws, n_win, rs.ple_d_w3.ptr(), rs.ple_d_acc1_f32.ptr(), dimsSW,
                            dims1W, dimsSW, ACL_FLOAT))
                    return fail(rs, "ple vec grp w3");
                if (!op_mul(st, ws, rs.ple_d_N_f32.ptr(), wjs[0]->ptr(), rs.ple_d_tmp_f32.ptr(),
                            dimsSW, dims1W, dimsSW, ACL_FLOAT) ||
                    !op_add(st, ws, rs.ple_d_acc1_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                            rs.ple_d_key_f32.ptr(), dimsSW, ACL_FLOAT))
                    return fail(rs, "ple vec grp tap0");
                if (!op_mul(st, ws, off32(rs.ple_d_N_f32.ptr(), static_cast<int64_t>(dil) * W64),
                            wjs[1]->ptr(), rs.ple_d_tmp_f32.ptr(), dimsSW, dims1W, dimsSW,
                            ACL_FLOAT) ||
                    !op_add(st, ws, rs.ple_d_key_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                            rs.ple_d_acc1_f32.ptr(), dimsSW, ACL_FLOAT))
                    return fail(rs, "ple vec grp tap1");
                if (!op_mul(st, ws,
                            off32(rs.ple_d_N_f32.ptr(), static_cast<int64_t>(2 * dil) * W64),
                            wjs[2]->ptr(), rs.ple_d_tmp_f32.ptr(), dimsSW, dims1W, dimsSW,
                            ACL_FLOAT) ||
                    !op_add(st, ws, rs.ple_d_acc1_f32.ptr(), rs.ple_d_tmp_f32.ptr(), out_g,
                            dimsSW, ACL_FLOAT))
                    return fail(rs, "ple vec grp tap2");
                if (!op_muls(st, ws, off32(rs.ple_d_N_f32.ptr(), st64 * W64), 1.0f, hist_g,
                             {ple_hist_len, W64}, ACL_FLOAT))
                    return fail(rs, "ple vec grp suffix");
            }
            conv_out_ptr = rs.ple_d_acc0_f32.ptr();
        } else {
            const size_t row_bytes = static_cast<size_t>(W) * 4u;
            for (int rr = 0; rr < R; ++rr) {
                const int g = rr / steps;
                uint8_t* hist_u8 = static_cast<uint8_t*>(
                    off32(rs.row_ple_hist.ptr(), static_cast<int64_t>(g) * hist_elems));
                void* n_row = off32(rs.ple_d_N_f32.ptr(), static_cast<int64_t>(rr) * W64);
                void* out_row = off32(rs.ple_d_acc0_f32.ptr(), static_cast<int64_t>(rr) * W64);
                if (!op_mul(st, ws, n_row, rs.ple_d_w3.ptr(), rs.ple_d_acc1_f32.ptr(), dimsW,
                            dimsW, dimsW, ACL_FLOAT))
                    return fail(rs, "ple vec row conv w3");
                if (!op_mul(st, ws, hist_u8, wjs[0]->ptr(), rs.ple_d_tmp_f32.ptr(), dimsW,
                            dimsW, dimsW, ACL_FLOAT) ||
                    !op_add(st, ws, rs.ple_d_acc1_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                            rs.ple_d_tmp2_f32.ptr(), dimsW, ACL_FLOAT))
                    return fail(rs, "ple vec row conv tap0");
                if (!op_mul(st, ws, hist_u8 + static_cast<size_t>(dil) * row_bytes,
                            wjs[1]->ptr(), rs.ple_d_tmp_f32.ptr(), dimsW, dimsW, dimsW,
                            ACL_FLOAT) ||
                    !op_add(st, ws, rs.ple_d_tmp2_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                            rs.ple_d_acc1_f32.ptr(), dimsW, ACL_FLOAT))
                    return fail(rs, "ple vec row conv tap1");
                if (!op_mul(st, ws, hist_u8 + static_cast<size_t>(2 * dil) * row_bytes,
                            wjs[2]->ptr(), rs.ple_d_tmp_f32.ptr(), dimsW, dimsW, dimsW,
                            ACL_FLOAT) ||
                    !op_add(st, ws, rs.ple_d_acc1_f32.ptr(), rs.ple_d_tmp_f32.ptr(), out_row,
                            dimsW, ACL_FLOAT))
                    return fail(rs, "ple vec row conv tap2");
                if (!op_muls(st, ws, hist_u8 + row_bytes, 1.0f, rs.ple_d_hist_shift.ptr(),
                             {8, W64}, ACL_FLOAT) ||
                    !op_muls(st, ws, rs.ple_d_hist_shift.ptr(), 1.0f, hist_u8, {8, W64},
                             ACL_FLOAT) ||
                    !op_muls(st, ws, n_row, 1.0f, hist_u8 + 8u * row_bytes, {W64}, ACL_FLOAT))
                    return fail(rs, "ple vec row hist shift");
                const int st_t = rr % steps;
                if (alt_mode && st_t < steps - 1) {
                    double a0 = rs.profile ? now_ms() : 0.0;
                    if (!op_muls(st, ws, hist_u8, 1.0f,
                                 off32(rs.alt_ple_hist.ptr(),
                                       (static_cast<int64_t>(st_t) * G + g) * hist_elems),
                                 {ple_hist_len, W64}, ACL_FLOAT))
                        return fail(rs, "alt ple hist copy rows");
                    prof_mark(rs, st, 17, a0);
                }
            }
            conv_out_ptr = rs.ple_d_acc0_f32.ptr();
        }
        if (!op_silu(st, ws, conv_out_ptr, rs.ple_d_tmp_f32.ptr(), dimsRW, ACL_FLOAT))
            return fail(rs, "ple vec conv silu");
        if (!op_add(st, ws, rs.ple_d_G_f32.ptr(), rs.ple_d_tmp_f32.ptr(),
                    rs.ple_d_tmp2_f32.ptr(), dimsRW, ACL_FLOAT))
            return fail(rs, "ple vec delta add");
        if (!op_cast(st, ws, rs.ple_d_tmp2_f32.ptr(), ACL_FLOAT, rs.ple_d_delta_f16.ptr(),
                     ACL_FLOAT16, {R64 * W64}))
            return fail(rs, "ple vec delta cast");
        if (!op_add(st, ws, rs.stack_buf[cur].ptr(), rs.ple_d_delta_f16.ptr(),
                    rs.stack_buf[other].ptr(), dimsRW, ACL_FLOAT16))
            return fail(rs, "ple vec stack add");
    } else {
        for (int rr = 0; rr < R; ++rr) {
            const int g = rr / steps;
            void* hist_ptr = off32(rs.row_ple_hist.ptr(), static_cast<int64_t>(g) * hist_elems);
            if (!ple_token_math(rs, st, ws,
                                off16(rs.stack_buf[cur].ptr(), static_cast<int64_t>(rr) * W),
                                off16(rs.ple_key_out.ptr(), static_cast<int64_t>(rr) * W),
                                off16(rs.ple_value_out.ptr(), static_cast<int64_t>(rr) * H),
                                rs.ple_d_delta_f16.ptr(), hist_ptr))
                return false;
            if (!op_add(st, ws,
                        off16(rs.stack_buf[cur].ptr(), static_cast<int64_t>(rr) * W),
                        rs.ple_d_delta_f16.ptr(),
                        off16(rs.stack_buf[other].ptr(), static_cast<int64_t>(rr) * W), {S, H},
                        ACL_FLOAT16))
                return fail(rs, "ple stack add rows");
            // Core-2 verify mode: after each group's first token (t=0) the group's
            // updated history block [hist_len, W] is copied to alt_ple_hist[g]
            // (fixed offset, visible inside a captured graph).
            const int st_t = rr % steps;
            if (alt_mode && st_t < steps - 1) {
                double a0 = rs.profile ? now_ms() : 0.0;
                if (!op_muls(st, ws,
                             off32(rs.row_ple_hist.ptr(), static_cast<int64_t>(g) * hist_elems),
                             1.0f,
                             off32(rs.alt_ple_hist.ptr(),
                                   (static_cast<int64_t>(st_t) * G + g) * hist_elems),
                             {ple_hist_len, W}, ACL_FLOAT))
                    return fail(rs, "alt ple hist copy rows");
                prof_mark(rs, st, 17, a0);
            }
        }
    }
    // Write the updated history blocks back into ple_d_hist ([slots*hist_len, W]).
    if (!op_scatter_nd_update_fp32(st, ws, rs.ple_d_hist.ptr(), {hist_rows, W},
                                   rs.ple_hist_idx_i32.ptr(), {n_gather, 1},
                                   rs.row_ple_hist.ptr(), {n_gather, W}))
        return fail(rs, "scatter_nd_update(ple hist rows)");
    rs.stack_cur = other;
    return true;
}

bool DeviceQwen4Executor::Impl::gdn_forward_rows(RankState& rs, int r, int gidx, void* x,
                                                 int G, int steps, int R, bool alt_mode,
                                                 aclrtStream st, DevWorkspace& ws) {
    GdnDevW& gw = rs.gdn[static_cast<size_t>(gidx)];
    const int nk_l = rs.nk_l, nv_l = rs.nv_l, kd_l = rs.kd_l, vd_l = rs.vd_l;
    const int Cc = rs.C_conv_l;
    const int Nqkv = 2 * kd_l + 2 * vd_l;
    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(rs.dh));
    const int64_t gdn_state_elems = static_cast<int64_t>(nv_l) * dh * dh;
    double pprev = rs.profile ? now_ms() : 0.0;
    if (!matmul_run(rs, st, ws, gw.qkvz, x, rs.gdn_qkvz_out.ptr(), R)) return false;
    if (!matmul_run(rs, st, ws, gw.ba, x, rs.gdn_ba_out.ptr(), R)) return false;
    const bool fused_gdn = ensure_gdn_fused(rs) && nk_l == 8 && nv_l == 16 && dh == 128 && Cc == 4096;
    if (alt_mode && fused_gdn && G <= 16 && steps <= 8) {
        if (!launch_gdn_conv1d_alt(rs.gdn_conv_alt_fn, st, rs.gdn_qkvz_out.ptr(),
                                   gw.conv_w.ptr(),
                                   rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                                   rs.group_slots_i32.ptr(), rs.gdn_conv_out.ptr(),
                                   rs.alt_gconv[static_cast<size_t>(gidx)].ptr(),
                                   G, steps, Nqkv, rs.slots))
            return fail(rs, "gdn_conv1d_alt_f16 rows");
    } else if (!alt_mode && fused_gdn && G == 1 && steps >= 32) {
        const int64_t slot0 = std::max(0, std::min(rs.slots - 1, rs.wy_slots[0]));
        if (!launch_gdn_conv1d_prefill(rs.gdn_conv_pf_fn, st, rs.gdn_qkvz_out.ptr(),
                                       gw.conv_w.ptr(),
                                       rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                                       rs.gdn_conv_out.ptr(), steps, slot0, Nqkv))
            return fail(rs, "gdn_conv1d_prefill_f16 rows");
    } else {
        if (!op_muls_v(st, ws,
                       nd_strided(rs.gdn_qkvz_out.ptr(), {static_cast<int64_t>(R), Cc},
                                  {Nqkv, 1}, {static_cast<int64_t>(R), Nqkv}, 0),
                       1.0f, nd_dense(rs.gdn_conv_in.ptr(), {static_cast<int64_t>(R), Cc}),
                       ACL_FLOAT16))
            return fail(rs, "gdn conv input compact rows");
        if (alt_mode) {
            const int64_t G64 = G, R64 = R, Cc64 = Cc;
            for (int t = 0; t < steps; ++t) {
                if (!op_muls_v(st, ws,
                               nd_strided(rs.gdn_conv_in.ptr(), {G64, Cc64},
                                          {static_cast<int64_t>(steps) * Cc, 1}, {R64, Cc64},
                                          static_cast<int64_t>(t) * Cc),
                               1.0f, nd_dense(rs.gdn_step_conv_in.ptr(), {G64, Cc64}),
                               ACL_FLOAT16))
                    return fail(rs, "gdn alt conv in compact");
                if (!op_causal_conv1d_v310(
                        st, ws, rs.gdn_step_conv_in.ptr(), gw.conv_w.ptr(), nullptr,
                        rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                        static_cast<int32_t*>(rs.gconv_idx_slot_i32.ptr()) +
                            static_cast<int64_t>(t) * G,
                        rs.gdn_step_conv_out.ptr(), G, 1, Cc, 4, rs.slots, /*state_len=*/4, 1, -1))
                    return fail(rs, "causal_conv1d_v310 alt step");
                if (!op_muls_v(st, ws,
                               nd_dense(rs.gdn_step_conv_out.ptr(), {G64, Cc64}), 1.0f,
                               nd_strided(rs.gdn_conv_out.ptr(), {G64, Cc64},
                                          {static_cast<int64_t>(steps) * Cc, 1}, {R64, Cc64},
                                          static_cast<int64_t>(t) * Cc),
                               ACL_FLOAT16))
                    return fail(rs, "gdn alt conv out writeback");
                if (t < steps - 1) {
                    double a0 = rs.profile ? now_ms() : 0.0;
                    if (!op_index_select_rows(
                            st, ws, rs.gconv_state[static_cast<size_t>(gidx)].ptr(), rs.slots,
                            static_cast<int64_t>(4) * Cc, ACL_FLOAT16, rs.group_slots_i32.ptr(),
                            G,
                            off16(rs.alt_gconv[static_cast<size_t>(gidx)].ptr(),
                                  static_cast<int64_t>(t) * G * 4 * Cc)))
                        return fail(rs, "alt conv state gather");
                    prof_mark(rs, st, 17, a0);
                }
            }
        } else if (!op_causal_conv1d_v310(st, ws, rs.gdn_conv_in.ptr(), gw.conv_w.ptr(), nullptr,
                                          rs.gconv_state[static_cast<size_t>(gidx)].ptr(),
                                          rs.gconv_idx_slot_i32.ptr(), rs.gdn_conv_out.ptr(), G,
                                          steps, Cc, 4, rs.slots, /*state_len=*/4, 1, -1))
            return fail(rs, "causal_conv1d_v310 rows");
    }
    prof_mark(rs, st, 14, pprev);  // gdn conv (+ alt conv snapshot)
    if (fused_gdn) {
        if (!launch_gdn_split_l2norm(rs.gdn_split_fn, st, rs.gdn_conv_out.ptr(), rs.gdn_l2q.ptr(),
                                     rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(), R))
            return fail(rs, "gdn_split_l2norm_f16 rows");
        if (!launch_gdn_gate_ba(rs.gdn_gate_fn, st, rs.gdn_ba_out.ptr(), gw.dt_bias.ptr(),
                                gw.ssm_a.ptr(), rs.gate_d_f32.ptr(), rs.gate_beta_f16.ptr(), R))
            return fail(rs, "gdn_gate_ba_f16 rows");
    } else {
        // Phase 7b: compact q/k/v (conv output) and z (qkvz projection) for all
        // rows via strided views.
        {
            const int64_t R64 = R;
            if (!op_muls_v(st, ws,
                           nd_strided(rs.gdn_conv_out.ptr(), {R64, kd_l}, {Cc, 1}, {R64, Cc}, 0),
                           1.0f, nd_dense(rs.gdn_bq.ptr(), {R64, kd_l}), ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gdn_conv_out.ptr(), {R64, kd_l}, {Cc, 1}, {R64, Cc}, kd_l),
                           1.0f, nd_dense(rs.gdn_bk.ptr(), {R64, kd_l}), ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gdn_conv_out.ptr(), {R64, vd_l}, {Cc, 1}, {R64, Cc},
                                      2 * kd_l),
                           1.0f, nd_dense(rs.gdn_bv.ptr(), {R64, vd_l}), ACL_FLOAT16))
                return fail(rs, "gdn compact qkvz rows");
        }
        // Phase 7b: batched RMSNorm over all rows/heads (bit-exact per t38).
        if (!rmsnorm_run(rs, st, ws, rs.gdn_bq.ptr(), rs.gdn_l2_gamma.ptr(), rs.gdn_l2q.ptr(),
                         static_cast<int64_t>(R) * nk_l, dh, 1e-6 / static_cast<double>(dh)))
            return false;
        if (!rmsnorm_run(rs, st, ws, rs.gdn_bk.ptr(), rs.gdn_l2_gamma.ptr(), rs.gdn_l2k.ptr(),
                         static_cast<int64_t>(R) * nk_l, dh, 1e-6 / static_cast<double>(dh)))
            return false;
        // Phase 7b: batched gate b/a (strided slices of [R,2*nv_l] ba_out).
        {
            const int64_t R64 = R;
            if (!op_cast_v(st, ws,
                           nd_strided(rs.gdn_ba_out.ptr(), {R64, nv_l}, {2 * nv_l, 1},
                                      {R64, 2 * nv_l}, nv_l),
                           ACL_FLOAT16, nd_dense(rs.gate_a_f32.ptr(), {R64, nv_l}), ACL_FLOAT) ||
                !op_add_v(st, ws, nd_dense(rs.gate_a_f32.ptr(), {R64, nv_l}),
                          nd_dense(gw.dt_bias.ptr(), {1, nv_l}),
                          nd_dense(rs.gate_b_f32.ptr(), {R64, nv_l}), ACL_FLOAT) ||
                !op_softplus(st, ws, rs.gate_b_f32.ptr(), rs.gate_c_f32.ptr(), {R64, nv_l},
                             ACL_FLOAT) ||
                !op_mul_v(st, ws, nd_dense(rs.gate_c_f32.ptr(), {R64, nv_l}),
                          nd_dense(gw.ssm_a.ptr(), {1, nv_l}),
                          nd_dense(rs.gate_d_f32.ptr(), {R64, nv_l}), ACL_FLOAT) ||
                !op_sigmoid_v(st, ws,
                              nd_strided(rs.gdn_ba_out.ptr(), {R64, nv_l}, {2 * nv_l, 1},
                                         {R64, 2 * nv_l}, 0),
                              nd_dense(rs.gate_beta_f16.ptr(), {R64, nv_l}), ACL_FLOAT16))
                return fail(rs, "gdn gate rows");
        }
    }
    prof_mark(rs, st, 16, pprev);  // gdn prep (compact/norm/gate)
    // recurrent: advance the delta-rule state token by token (t = 0..steps-1)
    // so each launch matches a single T=1 call bit for bit (multi-token single
    // launches round the intermediate state differently on 310P).
    static const int kGdnPrefillChunkRows = []() {
        const char* e = std::getenv("PROTO_GDN_PREFILL_CHUNK");
        if (e && *e) {
            int v = std::atoi(e);
            return std::max(1, std::min(kMaxBatch, v));
        }
        return kMaxBatch;
    }();
    bool wy_o_transposed = false;
    if (steps == 1) {
        // Slot-major rows == group order; step-major index t=0 also == slot_g.
        if (!op_recurrent_gdn_v310(
                st, ws, rs.gdn_l2q.ptr(), rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(),
                rs.gate_beta_f16.ptr(), rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                rs.gdn_seq_ones_i32.ptr(), rs.gdn_sidx_slot_i32.ptr(), rs.gate_d_f32.ptr(),
                nullptr, rs.gdn_o_out.ptr(), G, nk_l, nv_l, dh, rs.slots, G, inv_sqrt_dh))
            return fail(rs, "recurrent_gdn_v310 rows S1");
    } else if (!alt_mode && kGdnPrefillChunkRows > 1 && G >= 1 && G <= 16 && (G == 1 || (steps >= 64 && CustomOps310::instance().has_gdn_wy_v310()))) {
        static const bool kGdnWyPrefill = []() {
            const char* e = std::getenv("PROTO_GDN_WY_PREFILL");
            return !(e && e[0] == '0');
        }();
        bool wy_done = false;
        if (kGdnWyPrefill && steps >= 64 && CustomOps310::instance().has_gdn_wy_v310()) {
            constexpr int64_t kWyChunk = 64;
            const int64_t n_full = steps / kWyChunk;
            const int64_t T_wy = n_full * kWyChunk;
            const int64_t cap_need = std::max<int64_t>(T_wy, kMaxBatch);
            bool buf_ok = true;
            if (rs.gdn_wy_cap_t < cap_need) {
                const int64_t max_chunks = (cap_need + kWyChunk - 1) / kWyChunk;
                const size_t s_elems = static_cast<size_t>(nv_l) * dh * dh;
                rs.gdn_wy_qk.free();
                rs.gdn_wy_kk.free();
                rs.gdn_wy_wk.free();
                rs.gdn_wy_uk.free();
                rs.gdn_wy_gk.free();
                rs.gdn_wy_h.free();
                rs.gdn_wy_vnew.free();
                rs.gdn_wy_o.free();
                rs.gdn_wy_s0.free();
                rs.gdn_wy_sf.free();
                rs.gdn_wy_st16.free();
                buf_ok = rs.gdn_wy_qk.alloc(static_cast<size_t>(cap_need) * kd_l * 2u) &&
                         rs.gdn_wy_kk.alloc(static_cast<size_t>(cap_need) * kd_l * 2u) &&
                         rs.gdn_wy_wk.alloc(static_cast<size_t>(cap_need) * vd_l * 2u) &&
                         rs.gdn_wy_uk.alloc(static_cast<size_t>(cap_need) * vd_l * 2u) &&
                         rs.gdn_wy_gk.alloc(static_cast<size_t>(cap_need) * nv_l * 4u) &&
                         rs.gdn_wy_h.alloc(static_cast<size_t>(max_chunks) * s_elems * 2u) &&
                         rs.gdn_wy_vnew.alloc(static_cast<size_t>(cap_need) * vd_l * 2u) &&
                         rs.gdn_wy_o.alloc(static_cast<size_t>(cap_need) * vd_l * 2u) &&
                         rs.gdn_wy_s0.alloc(s_elems * 4u) &&
                         rs.gdn_wy_sf.alloc(s_elems * 4u) &&
                         rs.gdn_wy_st16.alloc(s_elems * 2u);
                if (buf_ok) rs.gdn_wy_cap_t = static_cast<int>(cap_need);
            }
            if (buf_ok) {
                const int64_t s_elems = static_cast<int64_t>(nv_l) * dh * dh;
                for (int gg = 0; gg < G; ++gg) {
                const int64_t ro = static_cast<int64_t>(gg) * steps;
                const int64_t slot0 = std::max(0, std::min(rs.slots - 1, rs.wy_slots[gg]));
                void* s_ptr = off16(rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                                    slot0 * s_elems);
                if (!op_muls_v(st, ws,
                               nd_strided(s_ptr, {nv_l, dh, dh}, {dh * dh, 1, dh},
                                          {nv_l, dh, dh}, 0),
                               1.0f, nd_dense(rs.gdn_wy_st16.ptr(), {nv_l, dh, dh}),
                               ACL_FLOAT16) ||
                    !op_cast_v(st, ws, nd_dense(rs.gdn_wy_st16.ptr(), {nv_l, dh, dh}),
                               ACL_FLOAT16, nd_dense(rs.gdn_wy_s0.ptr(), {nv_l, dh, dh}),
                               ACL_FLOAT))
                    return fail(rs, "gdn wy init state prep");
                if (!op_chunk_gdn_wy_v310(st, ws, off16(rs.gdn_l2q.ptr(), ro*kd_l), off16(rs.gdn_l2k.ptr(), ro*kd_l),
                                          off16(rs.gdn_bv.ptr(), ro*vd_l), off32(rs.gate_d_f32.ptr(), ro*nv_l),
                                          off16(rs.gate_beta_f16.ptr(), ro*nv_l), rs.gdn_wy_qk.ptr(),
                                          rs.gdn_wy_kk.ptr(), rs.gdn_wy_wk.ptr(),
                                          rs.gdn_wy_uk.ptr(), rs.gdn_wy_gk.ptr(),
                                          1, T_wy, nk_l, nv_l, dh, kWyChunk))
                    return fail(rs, "chunk_gdn_wy_v310");
                if (!op_chunk_gdn_fwd_h_v310(st, ws, rs.gdn_wy_kk.ptr(), rs.gdn_wy_wk.ptr(),
                                             rs.gdn_wy_uk.ptr(), rs.gdn_wy_gk.ptr(),
                                             rs.gdn_wy_s0.ptr(), rs.gdn_wy_h.ptr(),
                                             rs.gdn_wy_vnew.ptr(), rs.gdn_wy_sf.ptr(),
                                             1, T_wy, nk_l, nv_l, dh, kWyChunk))
                    return fail(rs, "chunk_gdn_fwd_h_v310");
                if (!op_chunk_gdn_fwd_o_v310(st, ws, rs.gdn_wy_qk.ptr(), rs.gdn_wy_kk.ptr(),
                                             rs.gdn_wy_vnew.ptr(), rs.gdn_wy_h.ptr(),
                                             rs.gdn_wy_gk.ptr(), rs.gdn_wy_o.ptr(),
                                             1, T_wy, nk_l, nv_l, dh, inv_sqrt_dh, kWyChunk))
                    return fail(rs, "chunk_gdn_fwd_o_v310");
                const int rem = static_cast<int>(steps - T_wy);
                if (G == 1 && rem == 0 && fused_gdn) {
                    wy_o_transposed = true;
                } else {
                    // Transpose o [1, nv_l, T_wy, dh] -> [T_wy, nv_l, dh] into gdn_o_out
                    if (!op_muls_v(st, ws,
                                   nd_strided(rs.gdn_wy_o.ptr(), {T_wy, nv_l, dh},
                                              {dh, T_wy * dh, 1}, {nv_l, T_wy, dh}, 0),
                                   1.0f, nd_dense(off16(rs.gdn_o_out.ptr(), ro*vd_l), {T_wy, nv_l, dh}),
                                   ACL_FLOAT16))
                        return fail(rs, "gdn wy out transpose");
                }
                bool tail_wy_ok = false;
                if (rem >= 16) {
                    if (!rs.gdn_wy_tail_ready) {
                        rs.gdn_wy_tail_ready =
                            rs.gdn_wy_tq.alloc(static_cast<size_t>(kWyChunk) * kd_l * 2u) &&
                            rs.gdn_wy_tk.alloc(static_cast<size_t>(kWyChunk) * kd_l * 2u) &&
                            rs.gdn_wy_tv.alloc(static_cast<size_t>(kWyChunk) * vd_l * 2u) &&
                            rs.gdn_wy_tg.alloc(static_cast<size_t>(kWyChunk) * nv_l * 4u) &&
                            rs.gdn_wy_tb.alloc(static_cast<size_t>(kWyChunk) * nv_l * 2u) &&
                            rs.gdn_wy_tq.zero_async(st) && rs.gdn_wy_tk.zero_async(st) &&
                            rs.gdn_wy_tv.zero_async(st) && rs.gdn_wy_tg.zero_async(st) &&
                            rs.gdn_wy_tb.zero_async(st);
                    }
                    if (rs.gdn_wy_tail_ready) {
                        const size_t rq = static_cast<size_t>(rem) * kd_l * 2u;
                        const size_t rv = static_cast<size_t>(rem) * vd_l * 2u;
                        const size_t rg = static_cast<size_t>(rem) * nv_l * 4u;
                        const size_t rb = static_cast<size_t>(rem) * nv_l * 2u;
                        // Zero gate_d (exp(0)=1) and beta (0 delta update) for padded rows [rem..63].
                        if (!rs.gdn_wy_tg.zero_async(st) || !rs.gdn_wy_tb.zero_async(st) ||
                            !rs.gdn_wy_tq.copy_d2d_async(off16(rs.gdn_l2q.ptr(), (ro + T_wy) * kd_l), rq, st) ||
                            !rs.gdn_wy_tk.copy_d2d_async(off16(rs.gdn_l2k.ptr(), (ro + T_wy) * kd_l), rq, st) ||
                            !rs.gdn_wy_tv.copy_d2d_async(off16(rs.gdn_bv.ptr(), (ro + T_wy) * vd_l), rv, st) ||
                            !rs.gdn_wy_tg.copy_d2d_async(off32(rs.gate_d_f32.ptr(), (ro + T_wy) * nv_l), rg, st) ||
                            !rs.gdn_wy_tb.copy_d2d_async(off16(rs.gate_beta_f16.ptr(), (ro + T_wy) * nv_l), rb, st))
                            return fail(rs, "gdn wy tail stage");
                        if (!op_chunk_gdn_wy_v310(st, ws, rs.gdn_wy_tq.ptr(), rs.gdn_wy_tk.ptr(),
                                                  rs.gdn_wy_tv.ptr(), rs.gdn_wy_tg.ptr(),
                                                  rs.gdn_wy_tb.ptr(), rs.gdn_wy_qk.ptr(),
                                                  rs.gdn_wy_kk.ptr(), rs.gdn_wy_wk.ptr(),
                                                  rs.gdn_wy_uk.ptr(), rs.gdn_wy_gk.ptr(),
                                                  1, kWyChunk, nk_l, nv_l, dh, kWyChunk))
                            return fail(rs, "chunk_gdn_wy_v310 tail");
                        if (!op_chunk_gdn_fwd_h_v310(st, ws, rs.gdn_wy_kk.ptr(), rs.gdn_wy_wk.ptr(),
                                                     rs.gdn_wy_uk.ptr(), rs.gdn_wy_gk.ptr(),
                                                     rs.gdn_wy_sf.ptr(), rs.gdn_wy_h.ptr(),
                                                     rs.gdn_wy_vnew.ptr(), rs.gdn_wy_s0.ptr(),
                                                     1, kWyChunk, nk_l, nv_l, dh, kWyChunk))
                            return fail(rs, "chunk_gdn_fwd_h_v310 tail");
                        if (!op_chunk_gdn_fwd_o_v310(st, ws, rs.gdn_wy_qk.ptr(), rs.gdn_wy_kk.ptr(),
                                                     rs.gdn_wy_vnew.ptr(), rs.gdn_wy_h.ptr(),
                                                     rs.gdn_wy_gk.ptr(), rs.gdn_wy_o.ptr(),
                                                     1, kWyChunk, nk_l, nv_l, dh, inv_sqrt_dh, kWyChunk))
                            return fail(rs, "chunk_gdn_fwd_o_v310 tail");
                        if (!op_muls_v(st, ws,
                                       nd_strided(rs.gdn_wy_o.ptr(), {rem, nv_l, dh},
                                                  {dh, kWyChunk * dh, 1}, {nv_l, kWyChunk, dh}, 0),
                                       1.0f, nd_dense(off16(rs.gdn_o_out.ptr(), (ro + T_wy) * vd_l), {rem, nv_l, dh}),
                                       ACL_FLOAT16))
                            return fail(rs, "gdn wy tail out transpose");
                        tail_wy_ok = true;
                    }
                }
                // Write back final state from the last WY pass (sf for full, s0 for tail).
                void* final_sf = tail_wy_ok ? rs.gdn_wy_s0.ptr() : rs.gdn_wy_sf.ptr();
                if (!op_cast_v(st, ws, nd_dense(final_sf, {nv_l, dh, dh}),
                               ACL_FLOAT, nd_dense(rs.gdn_wy_st16.ptr(), {nv_l, dh, dh}),
                               ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gdn_wy_st16.ptr(), {nv_l, dh, dh},
                                          {dh * dh, 1, dh}, {nv_l, dh, dh}, 0),
                               1.0f, nd_dense(s_ptr, {nv_l, dh, dh}), ACL_FLOAT16))
                    return fail(rs, "gdn wy final state writeback");
                if (rem > 0 && !tail_wy_ok) {
                    int32_t* sidx = reinterpret_cast<int32_t*>(off32(rs.gdn_sidx_slot_i32.ptr(), ro));
                    if (!op_recurrent_gdn_v310(
                            st, ws, off16(rs.gdn_l2q.ptr(), (ro+T_wy) * kd_l),
                            off16(rs.gdn_l2k.ptr(), (ro+T_wy) * kd_l),
                            off16(rs.gdn_bv.ptr(), (ro+T_wy) * vd_l),
                            off16(rs.gate_beta_f16.ptr(), (ro+T_wy) * nv_l),
                            rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                            off32(rs.gdn_seq_chunk_i32.ptr(),
                                  static_cast<int64_t>(rem) * kMaxBatch),
                            sidx, off32(rs.gate_d_f32.ptr(), (ro+T_wy) * nv_l), nullptr,
                            off16(rs.gdn_o_out.ptr(), (ro+T_wy) * vd_l), rem, nk_l, nv_l,
                            dh, rs.slots, 1, inv_sqrt_dh))
                        return fail(rs, "recurrent_gdn_v310 rows G1 wy tail");
                }
                }
                wy_done = true;
            }
        }
        if (!wy_done) {
        // Phase 15B: chunked multi-token GDN recurrent for G=1 prefill.
        int32_t* sidx = static_cast<int32_t*>(rs.gdn_sidx_slot_i32.ptr());
        for (int t0 = 0; t0 < steps; t0 += kGdnPrefillChunkRows) {
            const int cs = std::min(kGdnPrefillChunkRows, steps - t0);
            if (!op_recurrent_gdn_v310(
                    st, ws, off16(rs.gdn_l2q.ptr(), static_cast<int64_t>(t0) * kd_l),
                    off16(rs.gdn_l2k.ptr(), static_cast<int64_t>(t0) * kd_l),
                    off16(rs.gdn_bv.ptr(), static_cast<int64_t>(t0) * vd_l),
                    off16(rs.gate_beta_f16.ptr(), static_cast<int64_t>(t0) * nv_l),
                    rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                    off32(rs.gdn_seq_chunk_i32.ptr(), static_cast<int64_t>(cs) * kMaxBatch),
                    sidx, off32(rs.gate_d_f32.ptr(), static_cast<int64_t>(t0) * nv_l), nullptr,
                    off16(rs.gdn_o_out.ptr(), static_cast<int64_t>(t0) * vd_l), cs, nk_l, nv_l,
                    dh, rs.slots, 1, inv_sqrt_dh))
                return fail(rs, "recurrent_gdn_v310 rows G1 chunk");
        }
        }
    } else if (!alt_mode && kGdnPrefillChunkRows > 1 && G > 1) {
        const int gdn_gm_chunk = std::min(8, kGdnPrefillChunkRows);
        // Phase 15B: chunked multi-token GDN recurrent for multi-slot prefill.
        // Processes up to gdn_gm_chunk (8) tokens per group in 1 launch,
        // keeping GDN state on-chip across the chunk (~8x less state HBM traffic).
        // When steps <= chunk, [G, steps, D] is already contiguous (0 copies).
        // Otherwise, 1 pre-loop 4D transpose packs all n_full full chunks at once
        // ([G, n_full, cs, D] -> [n_full, G, cs, D]), avoiding per-chunk copies.
        const int64_t G64 = G, S64 = steps;
        if (steps <= gdn_gm_chunk) {
            void* sidx_ptr = (steps == gdn_gm_chunk)
                                 ? rs.gdn_sidx_chunk_i32.ptr()
                                 : off32(rs.gdn_sidx_chunk_i32.ptr(), kMaxBatch);
            if (!op_recurrent_gdn_v310(
                    st, ws, rs.gdn_l2q.ptr(), rs.gdn_l2k.ptr(), rs.gdn_bv.ptr(),
                    rs.gate_beta_f16.ptr(), rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                    off32(rs.gdn_seq_chunk_i32.ptr(), S64 * kMaxBatch), sidx_ptr,
                    rs.gate_d_f32.ptr(), nullptr, rs.gdn_o_out.ptr(), G64 * S64, nk_l, nv_l, dh,
                    rs.slots, G, inv_sqrt_dh))
                return fail(rs, "recurrent_gdn_v310 rows GM single chunk");
        } else {
            const int cs_full = gdn_gm_chunk;
            const int n_full = steps / cs_full;
            const int rem = steps % cs_full;
            const int64_t nf64 = n_full, cf64 = cs_full;
            const int64_t Tchunk = G64 * cf64;
            if (!op_muls_v(st, ws,
                           nd_strided(rs.gdn_l2q.ptr(), {nf64, G64, cf64, kd_l},
                                      {cf64 * kd_l, S64 * kd_l, kd_l, 1}, {G64, S64, kd_l}, 0),
                           1.0f, nd_dense(rs.gdn_bq.ptr(), {nf64, G64, cf64, kd_l}),
                           ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gdn_l2k.ptr(), {nf64, G64, cf64, kd_l},
                                      {cf64 * kd_l, S64 * kd_l, kd_l, 1}, {G64, S64, kd_l}, 0),
                           1.0f, nd_dense(rs.gdn_bk.ptr(), {nf64, G64, cf64, kd_l}),
                           ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gdn_bv.ptr(), {nf64, G64, cf64, vd_l},
                                      {cf64 * vd_l, S64 * vd_l, vd_l, 1}, {G64, S64, vd_l}, 0),
                           1.0f, nd_dense(rs.gdn_rn.ptr(), {nf64, G64, cf64, vd_l}),
                           ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gate_beta_f16.ptr(), {nf64, G64, cf64, nv_l},
                                      {cf64 * nv_l, S64 * nv_l, nv_l, 1}, {G64, S64, nv_l}, 0),
                           1.0f, nd_dense(rs.gate_b_f32.ptr(), {nf64, G64, cf64, nv_l}),
                           ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gate_d_f32.ptr(), {nf64, G64, cf64, nv_l},
                                      {cf64 * nv_l, S64 * nv_l, nv_l, 1}, {G64, S64, nv_l}, 0),
                           1.0f, nd_dense(rs.gate_c_f32.ptr(), {nf64, G64, cf64, nv_l}),
                           ACL_FLOAT))
                return fail(rs, "gdn chunk 4d pack in rows");
            for (int c = 0; c < n_full; ++c) {
                const int64_t roff = static_cast<int64_t>(c) * Tchunk;
                if (!op_recurrent_gdn_v310(
                        st, ws, off16(rs.gdn_bq.ptr(), roff * kd_l),
                        off16(rs.gdn_bk.ptr(), roff * kd_l), off16(rs.gdn_rn.ptr(), roff * vd_l),
                        off16(rs.gate_b_f32.ptr(), roff * nv_l),
                        rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                        off32(rs.gdn_seq_chunk_i32.ptr(), cf64 * kMaxBatch),
                        rs.gdn_sidx_chunk_i32.ptr(), off32(rs.gate_c_f32.ptr(), roff * nv_l),
                        nullptr, off16(rs.gdn_zsig.ptr(), roff * vd_l), Tchunk, nk_l, nv_l, dh,
                        rs.slots, G, inv_sqrt_dh))
                    return fail(rs, "recurrent_gdn_v310 rows GM full chunk");
            }
            if (!op_muls_v(st, ws, nd_dense(rs.gdn_zsig.ptr(), {nf64, G64, cf64, vd_l}), 1.0f,
                           nd_strided(rs.gdn_o_out.ptr(), {nf64, G64, cf64, vd_l},
                                      {cf64 * vd_l, S64 * vd_l, vd_l, 1}, {G64, S64, vd_l}, 0),
                           ACL_FLOAT16))
                return fail(rs, "gdn chunk 4d unpack out rows");
            if (rem > 0) {
                const int t0 = n_full * cs_full;
                const int64_t r64 = rem;
                const int64_t Trem = G64 * r64;
                if (!op_muls_v(st, ws,
                               nd_strided(rs.gdn_l2q.ptr(), {G64, r64, kd_l},
                                          {S64 * kd_l, kd_l, 1}, {G64, S64, kd_l},
                                          static_cast<int64_t>(t0) * kd_l),
                               1.0f, nd_dense(rs.gdn_bq.ptr(), {G64, r64, kd_l}), ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gdn_l2k.ptr(), {G64, r64, kd_l},
                                          {S64 * kd_l, kd_l, 1}, {G64, S64, kd_l},
                                          static_cast<int64_t>(t0) * kd_l),
                               1.0f, nd_dense(rs.gdn_bk.ptr(), {G64, r64, kd_l}), ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gdn_bv.ptr(), {G64, r64, vd_l},
                                          {S64 * vd_l, vd_l, 1}, {G64, S64, vd_l},
                                          static_cast<int64_t>(t0) * vd_l),
                               1.0f, nd_dense(rs.gdn_rn.ptr(), {G64, r64, vd_l}), ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gate_beta_f16.ptr(), {G64, r64, nv_l},
                                          {S64 * nv_l, nv_l, 1}, {G64, S64, nv_l},
                                          static_cast<int64_t>(t0) * nv_l),
                               1.0f, nd_dense(rs.gate_b_f32.ptr(), {G64, r64, nv_l}),
                               ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gate_d_f32.ptr(), {G64, r64, nv_l},
                                          {S64 * nv_l, nv_l, 1}, {G64, S64, nv_l},
                                          static_cast<int64_t>(t0) * nv_l),
                               1.0f, nd_dense(rs.gate_c_f32.ptr(), {G64, r64, nv_l}), ACL_FLOAT))
                    return fail(rs, "gdn chunk rem compact in rows");
                if (!op_recurrent_gdn_v310(
                        st, ws, rs.gdn_bq.ptr(), rs.gdn_bk.ptr(), rs.gdn_rn.ptr(),
                        rs.gate_b_f32.ptr(), rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                        off32(rs.gdn_seq_chunk_i32.ptr(), r64 * kMaxBatch),
                        off32(rs.gdn_sidx_chunk_i32.ptr(), kMaxBatch), rs.gate_c_f32.ptr(), nullptr,
                        rs.gdn_zsig.ptr(), Trem, nk_l, nv_l, dh, rs.slots, G, inv_sqrt_dh))
                    return fail(rs, "recurrent_gdn_v310 rows GM rem chunk");
                if (!op_muls_v(st, ws, nd_dense(rs.gdn_zsig.ptr(), {G64, r64, vd_l}), 1.0f,
                               nd_strided(rs.gdn_o_out.ptr(), {G64, r64, vd_l},
                                          {S64 * vd_l, vd_l, 1}, {G64, S64, vd_l},
                                          static_cast<int64_t>(t0) * vd_l),
                               ACL_FLOAT16))
                    return fail(rs, "gdn chunk rem writeback out rows");
            }
        }
    } else if (G == 1) {
        // Single group: slot-major row r == t == step-major index t*1+0.
        int32_t* sidx = static_cast<int32_t*>(rs.gdn_sidx_slot_i32.ptr());
        for (int t = 0; t < steps; ++t) {
            if (!op_recurrent_gdn_v310(
                    st, ws, off16(rs.gdn_l2q.ptr(), static_cast<int64_t>(t) * kd_l),
                    off16(rs.gdn_l2k.ptr(), static_cast<int64_t>(t) * kd_l),
                    off16(rs.gdn_bv.ptr(), static_cast<int64_t>(t) * vd_l),
                    off16(rs.gate_beta_f16.ptr(), static_cast<int64_t>(t) * nv_l),
                    rs.gdn_state[static_cast<size_t>(gidx)].ptr(), rs.gdn_seq_i32.ptr(),
                    sidx + t,
                    off32(rs.gate_d_f32.ptr(), static_cast<int64_t>(t) * nv_l), nullptr,
                    off16(rs.gdn_o_out.ptr(), static_cast<int64_t>(t) * vd_l), 1, nk_l,
                    nv_l, dh, rs.slots, 1, inv_sqrt_dh))
                return fail(rs, "recurrent_gdn_v310 rows G1");
            if (alt_mode && t == 0) {
                double a0 = rs.profile ? now_ms() : 0.0;
                if (fused_gdn && G <= 16 && nv_l == 16 && dh == 128) {
                    if (!launch_gdn_alt_snap(rs.gdn_snap_fn, st,
                                             rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                                             rs.group_slots_i32.ptr(),
                                             rs.alt_gdn[static_cast<size_t>(gidx)].ptr(), G,
                                             rs.slots))
                        return fail(rs, "gdn_alt_snap_f16 G1");
                } else if (!op_index_select_rows(
                        st, ws, rs.gdn_state[static_cast<size_t>(gidx)].ptr(), rs.slots,
                        gdn_state_elems, ACL_FLOAT16, rs.group_slots_i32.ptr(), G,
                        rs.alt_gdn[static_cast<size_t>(gidx)].ptr()))
                    return fail(rs, "alt gdn state gather G1");
                prof_mark(rs, st, 17, a0);
            }
        }
    } else {
        int32_t* sidx = static_cast<int32_t*>(rs.gdn_sidx_slot_i32.ptr());
        const int64_t G64 = G, S64 = steps, R64g = R;
        static const bool use_batch_transpose = []() {
            const char* e = std::getenv("PROTO_GDN_BATCH_TRANSPOSE");
            return !e || std::atoi(e) != 0;
        }();
        if (use_batch_transpose) {
            // Phase 10D: 5 pre-loop 3D transposes [G, steps, D] -> [steps, G, D]
            // into already-free scratch buffers (gdn_bq/bk/rn, gate_b/c_f32),
            // eliminating 6*(steps-1) strided Muls per GDN layer (~5,400 eager
            // ops in c=8 batched prefill and 180 ops in pair-G ACLGraph).
            if (!op_muls_v(st, ws,
                           nd_strided(rs.gdn_l2q.ptr(), {S64, G64, kd_l},
                                      {kd_l, S64 * kd_l, 1}, {G64, S64, kd_l}, 0),
                           1.0f, nd_dense(rs.gdn_bq.ptr(), {S64, G64, kd_l}), ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gdn_l2k.ptr(), {S64, G64, kd_l},
                                      {kd_l, S64 * kd_l, 1}, {G64, S64, kd_l}, 0),
                           1.0f, nd_dense(rs.gdn_bk.ptr(), {S64, G64, kd_l}), ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gdn_bv.ptr(), {S64, G64, vd_l},
                                      {vd_l, S64 * vd_l, 1}, {G64, S64, vd_l}, 0),
                           1.0f, nd_dense(rs.gdn_rn.ptr(), {S64, G64, vd_l}), ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gate_beta_f16.ptr(), {S64, G64, nv_l},
                                      {nv_l, S64 * nv_l, 1}, {G64, S64, nv_l}, 0),
                           1.0f, nd_dense(rs.gate_b_f32.ptr(), {S64, G64, nv_l}),
                           ACL_FLOAT16) ||
                !op_muls_v(st, ws,
                           nd_strided(rs.gate_d_f32.ptr(), {S64, G64, nv_l},
                                      {nv_l, S64 * nv_l, 1}, {G64, S64, nv_l}, 0),
                           1.0f, nd_dense(rs.gate_c_f32.ptr(), {S64, G64, nv_l}), ACL_FLOAT))
                return fail(rs, "gdn batch transpose in rows");
            for (int t = 0; t < steps; ++t) {
                const int64_t tg = static_cast<int64_t>(t) * G64;
                if (!op_recurrent_gdn_v310(
                        st, ws, off16(rs.gdn_bq.ptr(), tg * kd_l),
                        off16(rs.gdn_bk.ptr(), tg * kd_l), off16(rs.gdn_rn.ptr(), tg * vd_l),
                        off16(rs.gate_b_f32.ptr(), tg * nv_l),
                        rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                        rs.gdn_seq_ones_i32.ptr(), sidx + tg,
                        off32(rs.gate_c_f32.ptr(), tg * nv_l), nullptr,
                        off16(rs.gdn_zsig.ptr(), tg * vd_l), G, nk_l, nv_l, dh, rs.slots, G,
                        inv_sqrt_dh))
                    return fail(rs, "recurrent_gdn_v310 rows GM");
                if (alt_mode && t < steps - 1) {
                    double a0 = rs.profile ? now_ms() : 0.0;
                    if (fused_gdn && G <= 16 && nv_l == 16 && dh == 128) {
                        if (!launch_gdn_alt_snap(
                                rs.gdn_snap_fn, st,
                                rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                                rs.group_slots_i32.ptr(),
                                off16(rs.alt_gdn[static_cast<size_t>(gidx)].ptr(),
                                      static_cast<int64_t>(t) * G * gdn_state_elems),
                                G, rs.slots))
                            return fail(rs, "gdn_alt_snap_f16 GM");
                    } else if (!op_index_select_rows(
                            st, ws, rs.gdn_state[static_cast<size_t>(gidx)].ptr(), rs.slots,
                            gdn_state_elems, ACL_FLOAT16, rs.group_slots_i32.ptr(), G,
                            off16(rs.alt_gdn[static_cast<size_t>(gidx)].ptr(),
                                  static_cast<int64_t>(t) * G * gdn_state_elems)))
                        return fail(rs, "alt gdn state gather GM");
                    prof_mark(rs, st, 17, a0);
                }
            }
            if (!op_muls_v(st, ws,
                           nd_strided(rs.gdn_zsig.ptr(), {G64, S64, vd_l},
                                      {vd_l, G64 * vd_l, 1}, {S64, G64, vd_l}, 0),
                           1.0f, nd_dense(rs.gdn_o_out.ptr(), {G64, S64, vd_l}), ACL_FLOAT16))
                return fail(rs, "gdn batch transpose out rows");
        } else {
            for (int t = 0; t < steps; ++t) {
                // Phase 7b: one strided Muls per tensor compacts step t's G
                // group rows (slot-major stride steps*width) into the step buffer.
                if (!op_muls_v(st, ws,
                               nd_strided(rs.gdn_l2q.ptr(), {G, kd_l},
                                          {static_cast<int64_t>(steps) * kd_l, 1},
                                          {R64g, kd_l}, static_cast<int64_t>(t) * kd_l),
                               1.0f, nd_dense(rs.gdn_step_q.ptr(), {G, kd_l}), ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gdn_l2k.ptr(), {G, kd_l},
                                          {static_cast<int64_t>(steps) * kd_l, 1},
                                          {R64g, kd_l}, static_cast<int64_t>(t) * kd_l),
                               1.0f, nd_dense(rs.gdn_step_k.ptr(), {G, kd_l}), ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gdn_bv.ptr(), {G, vd_l},
                                          {static_cast<int64_t>(steps) * vd_l, 1},
                                          {R64g, vd_l}, static_cast<int64_t>(t) * vd_l),
                               1.0f, nd_dense(rs.gdn_step_v.ptr(), {G, vd_l}), ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gate_beta_f16.ptr(), {G, nv_l},
                                          {static_cast<int64_t>(steps) * nv_l, 1},
                                          {R64g, nv_l}, static_cast<int64_t>(t) * nv_l),
                               1.0f, nd_dense(rs.gdn_step_beta.ptr(), {G, nv_l}),
                               ACL_FLOAT16) ||
                    !op_muls_v(st, ws,
                               nd_strided(rs.gate_d_f32.ptr(), {G, nv_l},
                                          {static_cast<int64_t>(steps) * nv_l, 1},
                                          {R64g, nv_l}, static_cast<int64_t>(t) * nv_l),
                               1.0f, nd_dense(rs.gdn_step_g.ptr(), {G, nv_l}), ACL_FLOAT))
                    return fail(rs, "gdn step compact rows");
                if (!op_recurrent_gdn_v310(
                        st, ws, rs.gdn_step_q.ptr(), rs.gdn_step_k.ptr(), rs.gdn_step_v.ptr(),
                        rs.gdn_step_beta.ptr(), rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                        rs.gdn_seq_ones_i32.ptr(), sidx + static_cast<int64_t>(t) * G,
                        rs.gdn_step_g.ptr(), nullptr, rs.gdn_step_out.ptr(), G, nk_l, nv_l, dh,
                        rs.slots, G, inv_sqrt_dh))
                    return fail(rs, "recurrent_gdn_v310 rows GM");
                if (alt_mode && t < steps - 1) {
                    double a0 = rs.profile ? now_ms() : 0.0;
                    if (fused_gdn && G <= 16 && nv_l == 16 && dh == 128) {
                        if (!launch_gdn_alt_snap(
                                rs.gdn_snap_fn, st,
                                rs.gdn_state[static_cast<size_t>(gidx)].ptr(),
                                rs.group_slots_i32.ptr(),
                                off16(rs.alt_gdn[static_cast<size_t>(gidx)].ptr(),
                                      static_cast<int64_t>(t) * G * gdn_state_elems),
                                G, rs.slots))
                            return fail(rs, "gdn_alt_snap_f16 GM");
                    } else if (!op_index_select_rows(
                            st, ws, rs.gdn_state[static_cast<size_t>(gidx)].ptr(), rs.slots,
                            gdn_state_elems, ACL_FLOAT16, rs.group_slots_i32.ptr(), G,
                            off16(rs.alt_gdn[static_cast<size_t>(gidx)].ptr(),
                                  static_cast<int64_t>(t) * G * gdn_state_elems)))
                        return fail(rs, "alt gdn state gather GM");
                    prof_mark(rs, st, 17, a0);
                }
                {
                    const int64_t R64 = R, V64 = vd_l;
                    if (!op_muls_v(st, ws,
                                   nd_dense(rs.gdn_step_out.ptr(), {G64, V64}), 1.0f,
                                   nd_strided(rs.gdn_o_out.ptr(), {G64, V64},
                                              {static_cast<int64_t>(steps) * V64, 1},
                                              {R64, V64}, static_cast<int64_t>(t) * V64),
                                   ACL_FLOAT16))
                        return fail(rs, "gdn step out writeback rows");
                }
            }
        }
    }
    prof_mark(rs, st, 15, pprev);  // gdn recurrent (+ alt gdn snapshot)
    if (fused_gdn) {
        if (wy_o_transposed) {
            if (!launch_gdn_out_norm_z(rs.gdn_out_tr_fn, st, rs.gdn_wy_o.ptr(), gw.ssm_norm.ptr(),
                                       rs.gdn_qkvz_out.ptr(), rs.gdn_gs.ptr(), R, Nqkv,
                                       2 * kd_l + vd_l, static_cast<float>(rms_eps)))
                return fail(rs, "gdn_out_norm_z_transposed_f16 rows");
        } else {
            if (!launch_gdn_out_norm_z(rs.gdn_out_fn, st, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(),
                                       rs.gdn_qkvz_out.ptr(), rs.gdn_gs.ptr(), R, Nqkv,
                                       2 * kd_l + vd_l, static_cast<float>(rms_eps)))
                return fail(rs, "gdn_out_norm_z_f16 rows");
        }
    } else {
        // Phase 7b: batched o_norm RMSNorm over all rows/heads.
        if (!rmsnorm_run(rs, st, ws, rs.gdn_o_out.ptr(), gw.ssm_norm.ptr(), rs.gdn_rn.ptr(),
                         static_cast<int64_t>(R) * nv_l, dh, rms_eps))
            return false;
        if (!op_sigmoid_v(st, ws,
                          nd_strided(rs.gdn_qkvz_out.ptr(), {static_cast<int64_t>(R), vd_l},
                                     {Nqkv, 1}, {static_cast<int64_t>(R), Nqkv}, 2 * kd_l + vd_l),
                          nd_dense(rs.gdn_zsig.ptr(), {static_cast<int64_t>(R), vd_l}), ACL_FLOAT16))
            return fail(rs, "op_sigmoid(gdn z rows)");
        if (!op_mul(st, ws, rs.gdn_rn.ptr(), rs.gdn_zsig.ptr(), rs.gdn_gs.ptr(), {R, vd_l},
                    {R, vd_l}, {R, vd_l}, ACL_FLOAT16))
            return fail(rs, "op_mul(gdn gated rows)");
    }
    if (!matmul_run(rs, st, ws, gw.sout, rs.gdn_gs.ptr(), rs.y_send.ptr(), R)) return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(R), st))
        return fail(rs, "allreduce(gdn rows)");
    prof_mark(rs, st, 16, pprev);  // gdn rest (o_norm/z/wo/AR)
    return true;
}

bool DeviceQwen4Executor::Impl::qsa_forward_core_rows(RankState& rs, int r, const QsaDevW& qw,
                                                      DevMem& kvk, DevMem& kvv, void* x,
                                                      int G, int steps, int R, int Sm_eff,
                                                      aclrtStream st, DevWorkspace& ws) {
    (void)r;
    const int nq_l = rs.nq_l, nkv_l = rs.nkv_l, hd = rs.hd_q, Gq = rs.G_q;
    const int qdim_l = rs.qdim_l, kvdim_l = rs.kvdim_l, Nqkv = rs.qkv_rows;
    const int nslots = rs.slots;
    const int Sm = Sm_eff;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    double pprev = rs.profile ? now_ms() : 0.0;
    if (!matmul_run(rs, st, ws, qw.qkv, x, rs.qkv_out.ptr(), R)) return false;
    const int64_t R64 = R;
    const bool fused_qm = ensure_qm_fused(rs) && nq_l == 8 && nkv_l == 1 && hd == 256 &&
                          rope_dim == 64 && Nqkv == 4608;
    const std::vector<int64_t> kv_var_dims = {nkv_l, nslots, max_seq, hd};
    if (fused_qm) {
        if (!launch_qsa_qknorm_rope(rs.qsa_qkn_fn, st, rs.qkv_out.ptr(), qw.q_norm.ptr(),
                                    qw.k_norm.ptr(), rs.rope_cs.ptr(), rs.q_rope_b.ptr(),
                                    rs.k_rope_b.ptr(), rs.v_scatter_b.ptr(), R64,
                                    static_cast<float>(rms_eps)))
            return fail(rs, "qsa_qknorm_rope_f16 rows");
        prof_mark(rs, st, 11, pprev);  // qsa dense: qkv/norm/rope
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                                 kvk, rs.cur_kv_ks, kv_var_dims, rs.kv_idx_i32.ptr(),
                                 {static_cast<int64_t>(R) * nkv_l, 3}, rs.k_rope_b.ptr(),
                                 static_cast<int64_t>(R) * nkv_l, hd))
            return fail(rs, "scatter kv k rows");
    } else {
        // Phase 7b: compact q/k slices with strided Muls, batched RMSNorm over
        // R*nq_l / R*nkv_l rows, and one BMM for q rope + one for k rope.
        if (!op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {R64, qdim_l}, {Nqkv, 1}, {R64, Nqkv}, 0),
                       1.0f, nd_dense(rs.q_norm_in.ptr(), {R64, qdim_l}), ACL_FLOAT16) ||
            !op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {R64, kvdim_l}, {Nqkv, 1}, {R64, Nqkv},
                                  2 * qdim_l),
                       1.0f, nd_dense(rs.k_norm_in.ptr(), {R64, kvdim_l}), ACL_FLOAT16))
            return fail(rs, "qsa compact qk rows");
        if (!rmsnorm_run(rs, st, ws, rs.q_norm_in.ptr(), qw.q_norm.ptr(), rs.q_norm_b.ptr(),
                         R64 * nq_l, hd, rms_eps))
            return false;
        if (!rmsnorm_run(rs, st, ws, rs.k_norm_in.ptr(), qw.k_norm.ptr(), rs.k_norm_b.ptr(),
                         R64 * nkv_l, hd, rms_eps))
            return false;
        if (!op_bmm(st, ws, rs.q_norm_b.ptr(), rs.rope_mat.ptr(), rs.q_rope_b.ptr(), R, nq_l, hd,
                    hd, false, ACL_FLOAT16))
            return fail(rs, "bmm(rope q rows)");
        if (!op_bmm(st, ws, rs.k_norm_b.ptr(), rs.rope_mat.ptr(), rs.k_rope_b.ptr(), R, nkv_l, hd,
                    hd, false, ACL_FLOAT16))
            return fail(rs, "bmm(rope k rows)");
        prof_mark(rs, st, 11, pprev);  // qsa dense: qkv/norm/rope
        if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                                 kvk, rs.cur_kv_ks, kv_var_dims, rs.kv_idx_i32.ptr(),
                                 {static_cast<int64_t>(R) * nkv_l, 3}, rs.k_rope_b.ptr(),
                                 static_cast<int64_t>(R) * nkv_l, hd))
            return fail(rs, "scatter kv k rows");
        // Phase 7b: compact all V rows (strided slice of qkv_out) and scatter
        // them in one batched update (same dynamic slot/head/pos index buffer).
        if (!op_muls_v(st, ws,
                       nd_strided(rs.qkv_out.ptr(), {R64, kvdim_l}, {Nqkv, 1}, {R64, Nqkv},
                                  2 * qdim_l + kvdim_l),
                       1.0f, nd_dense(rs.v_scatter_b.ptr(), {R64, kvdim_l}), ACL_FLOAT16))
            return fail(rs, "qsa compact v rows");
    }
    if (!kv_scatter_maybe_i8(st, ws, rs.kv_i8, rs.kv_q_i8_tmp, rs.kv_s_f32_tmp, rs.kv_s_f16_tmp,
                             kvv, rs.cur_kv_vs, kv_var_dims, rs.kv_idx_i32.ptr(),
                             {static_cast<int64_t>(R) * nkv_l, 3}, rs.v_scatter_b.ptr(),
                             static_cast<int64_t>(R) * nkv_l, hd))
        return fail(rs, "scatter kv v rows");
    // Dynamic-slot KV gather into the fixed scratch rows [lkh*G + g, Sm, hd].
    const int64_t kv_cols = static_cast<int64_t>(Sm) * hd;
    const size_t sc_cap = rs.scores_f16.bytes() / 2u;
    const size_t sc_need = static_cast<size_t>(G) * static_cast<size_t>(steps) *
                           static_cast<size_t>(Gq) * static_cast<size_t>(Sm);
    const bool rows_read_scale = rs.kv_i8 && (nkv_l == 1 && G > 1 && sc_need <= sc_cap && steps <= 8);
    const bool fused_kv = rs.kv_i8 && nkv_l == 1 && hd == 256 && (Sm % 16 == 0) && G <= 16 &&
                          ensure_qm_fused(rs);
    if (fused_kv) {
        if (!launch_qsa_kv_gather_i8(rs.qsa_kv_fn, st, kvk.ptr(), rs.cur_kv_ks->ptr(), kvv.ptr(),
                                     rs.cur_kv_vs->ptr(), rs.group_slots_i32.ptr(),
                                     rs.row_kv_k.ptr(), rs.row_kv_v.ptr(), rs.row_kv_s_tmp.ptr(),
                                     rs.row_kv_vs_tmp.ptr(), G, Sm, max_seq, nslots,
                                     rows_read_scale ? 0 : 1))
            return fail(rs, "qsa_kv_gather_i8_f16 rows");
    } else if (Sm < max_seq) {
        // Phase 9B (9.4): windowed KV gather — only fetch positions [0, Sm).
        const int64_t kv_src_rows = static_cast<int64_t>(nkv_l) * nslots * max_seq;
        const int64_t n_win = static_cast<int64_t>(nkv_l) * G * Sm;
        if (rows_read_scale) {
            if (!op_index_select_rows(st, ws, kvk.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_ks->ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_s_tmp.ptr()) ||
                !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_k.ptr(), ACL_FLOAT16,
                         {n_win, hd}))
                return fail(rs, "index_select+cast(kv k win rows)");
            if (!op_index_select_rows(st, ws, kvv.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_vs->ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_vs_tmp.ptr()) ||
                !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_v.ptr(), ACL_FLOAT16,
                         {n_win, hd}))
                return fail(rs, "index_select+cast(kv v win rows)");
        } else if (rs.kv_i8) {
            if (!op_index_select_rows(st, ws, kvk.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_ks->ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_s_tmp.ptr()) ||
                !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                    rs.row_kv_k.ptr(), n_win, hd))
                return fail(rs, "index_select+dequant(kv k win rows)");
            if (!op_index_select_rows(st, ws, kvv.ptr(), kv_src_rows, hd / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_vs->ptr(), kv_src_rows, 1, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_s_tmp.ptr()) ||
                !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                    rs.row_kv_v.ptr(), n_win, hd))
                return fail(rs, "index_select+dequant(kv v win rows)");
        } else {
            if (!op_index_select_rows(st, ws, kvk.ptr(), kv_src_rows, hd, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_k.ptr()))
                return fail(rs, "index_select(kv k win rows)");
            if (!op_index_select_rows(st, ws, kvv.ptr(), kv_src_rows, hd, ACL_FLOAT16,
                                      rs.kv_gather_idx_win_i32.ptr(), n_win, rs.row_kv_v.ptr()))
                return fail(rs, "index_select(kv v win rows)");
        }
    } else {
        const int64_t kv_src_rows = static_cast<int64_t>(nkv_l) * nslots;
        const int64_t n_grp = static_cast<int64_t>(nkv_l) * G;
        if (rows_read_scale) {
            if (!op_index_select_rows(st, ws, kvk.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_ks->ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_s_tmp.ptr()) ||
                !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_k.ptr(), ACL_FLOAT16,
                         {n_grp * Sm, hd}))
                return fail(rs, "index_select+cast(kv k rows)");
            if (!op_index_select_rows(st, ws, kvv.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_vs->ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_vs_tmp.ptr()) ||
                !op_cast(st, ws, rs.row_kv_i8_tmp.ptr(), ACL_INT8, rs.row_kv_v.ptr(), ACL_FLOAT16,
                         {n_grp * Sm, hd}))
                return fail(rs, "index_select+cast(kv v rows)");
        } else if (rs.kv_i8) {
            if (!op_index_select_rows(st, ws, kvk.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_ks->ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_s_tmp.ptr()) ||
                !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                    rs.row_kv_k.ptr(), n_grp * Sm, hd))
                return fail(rs, "index_select+dequant(kv k rows)");
            if (!op_index_select_rows(st, ws, kvv.ptr(), kv_src_rows, kv_cols / 2, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_i8_tmp.ptr()) ||
                !op_index_select_rows(st, ws, rs.cur_kv_vs->ptr(), kv_src_rows, Sm, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp, rs.row_kv_s_tmp.ptr()) ||
                !kv_dequant_rows_i8(st, ws, rs.row_kv_i8_tmp.ptr(), rs.row_kv_s_tmp.ptr(),
                                    rs.row_kv_v.ptr(), n_grp * Sm, hd))
                return fail(rs, "index_select+dequant(kv v rows)");
        } else {
            if (!op_index_select_rows(st, ws, kvk.ptr(), kv_src_rows, kv_cols, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp,
                                      rs.row_kv_k.ptr()))
                return fail(rs, "index_select(kv k rows)");
            if (!op_index_select_rows(st, ws, kvv.ptr(), kv_src_rows, kv_cols, ACL_FLOAT16,
                                      rs.kv_gather_idx_i32.ptr(), n_grp,
                                      rs.row_kv_v.ptr()))
                return fail(rs, "index_select(kv v rows)");
        }
    }
    prof_mark(rs, st, 12, pprev);  // qsa KV scatter + gather
    if (nkv_l == 1 && G > 1 && sc_need <= sc_cap) {
        // Phase 8-B: batch all G groups (each steps*Gq rows) into one chain when it fits.
        const int64_t G64 = G, M64 = static_cast<int64_t>(steps) * Gq,
                      Sm64 = Sm, H64 = hd;
        const std::vector<int64_t> dims3 = {G64, M64, Sm64};
        if (!op_bmm(st, ws, rs.q_rope_b.ptr(), rs.row_kv_k.ptr(), rs.scores_f16.ptr(),
                    G64, M64, H64, Sm64, true, ACL_FLOAT16))
            return fail(rs, "bmm(scores rows)");
        if (rows_read_scale) {
            if (!op_mul(st, ws, rs.scores_f16.ptr(), rs.row_kv_s_tmp.ptr(),
                        rs.scores_s.ptr(), dims3, {G64, 1, Sm64}, dims3, ACL_FLOAT16) ||
                !op_muls(st, ws, rs.scores_s.ptr(), scale, rs.scores_f16.ptr(), dims3,
                         ACL_FLOAT16) ||
                !op_cast(st, ws, rs.scores_f16.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                         ACL_FLOAT, dims3))
                return fail(rs, "scale+cast(scores rows)");
        } else {
            if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), dims3,
                         ACL_FLOAT16))
                return fail(rs, "op_muls(scores rows)");
            if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                         ACL_FLOAT, dims3))
                return fail(rs, "op_cast(scores rows)");
        }
        if (!op_add_v(st, ws, nd_dense(rs.scores_f32.ptr(), dims3),
                      nd_dense(rs.attn_mask_dev.ptr(), dims3),
                      nd_dense(rs.scores_masked_f32.ptr(), dims3), ACL_FLOAT))
            return fail(rs, "op_add(attn mask rows)");
        if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                             dims3, ACL_FLOAT))
            return fail(rs, "op_softmax(scores rows)");
        if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                     ACL_FLOAT16, dims3))
            return fail(rs, "op_cast(probs rows)");
        if (rows_read_scale) {
            if (!op_mul(st, ws, rs.probs_f16.ptr(), rs.row_kv_vs_tmp.ptr(),
                        rs.scores_s.ptr(), dims3, {G64, 1, Sm64}, dims3, ACL_FLOAT16) ||
                !op_bmm(st, ws, rs.scores_s.ptr(), rs.row_kv_v.ptr(), rs.attn_b.ptr(),
                        G64, M64, Sm64, H64, false, ACL_FLOAT16))
                return fail(rs, "scale+bmm(pv rows)");
        } else {
            if (!op_bmm(st, ws, rs.probs_f16.ptr(), rs.row_kv_v.ptr(), rs.attn_b.ptr(),
                        G64, M64, Sm64, H64, false, ACL_FLOAT16))
                return fail(rs, "bmm(pv rows)");
        }
    } else if (nkv_l == 1) {
        const size_t row_mask_elems = static_cast<size_t>(Gq) * static_cast<size_t>(Sm);
        const bool mask_tiled = (sc_need > attn_mask_host.size()) || (G == 1 && steps >= 32);
        static const bool s_env_tm = [](){const char* e=std::getenv("PROTO_QSA_TAIL_MASK");return !e||e[0]!='0';}();
        bool use_tail_mask = false; int64_t tail_pos0 = 0;
        if (s_env_tm && mask_tiled && G == 1 && (Sm % 16 == 0) && steps >= 32 &&
            static_cast<int>(rows_pos_host.size()) >= steps &&
            rows_pos_host[static_cast<size_t>(steps - 1)] - rows_pos_host[0] == steps - 1) {
            bool cg = true; const int p0 = rows_pos_host[0];
            for (int rr = 1; rr < steps; ++rr) if (rows_pos_host[static_cast<size_t>(rr)] != p0 + rr) { cg = false; break; }
            if (cg) {
                if (!rs.tail_mask_tried) {
                    rs.tail_mask_tried = true;
                    const char* ob = std::getenv("PROTO_QSA_TAIL_MASK_OBJ");
                    if (!ob || !ob[0]) ob = "/root/llm/build-ascend310p-native/artifacts/qsa_tail_mask.o";
                    if (aclrtBinaryLoadFromFile(ob, nullptr, &rs.tail_mask_bin) == ACL_SUCCESS)
                        aclrtBinaryGetFunction(rs.tail_mask_bin, "qsa_tail_mask_f16", &rs.tail_mask_fn);
                }
                if (rs.tail_mask_fn) { use_tail_mask = true; tail_pos0 = p0; }
            }
        }
        static const bool s_env_bp = [](){const char* e=std::getenv("PROTO_QSA_BMM_PAD");return !e||e[0]!='0';}();
        int sm_bmm = Sm;
        if (use_tail_mask && s_env_bp) {
            int pad = 0;
            switch (Sm) {
                case 39936: case 40960: case 43008: case 46080: case 50176: case 51200:
                case 52224: case 55296: case 56320: case 57344: case 58368: case 61440:
                case 66560: case 73728: case 76800: case 78848: case 81920: case 82944:
                case 86016: case 90112: case 92160: case 93184: case 98304: case 100352:
                case 102400: case 107520: case 112640: case 116736: case 121856: case 122880:
                case 37376: case 38400: case 53760: case 59904: case 65024: case 69120:
                case 73216: case 75264: case 84480: case 87552: case 89600: case 99840:
                case 113152: case 115200: case 124416: case 125440: case 126464: case 130560:
                    pad = 64; break;
                case 78336:
                    pad = 128; break;
                case 49152: case 71680: case 79872: case 110592: case 114688:
                    pad = 256; break;
                case 104448: case 106496: case 119808: case 128000:
                    pad = 512; break;
                default: break;
            }
            if (pad > 0 && Sm + pad <= max_seq &&
                static_cast<size_t>(Gq) * static_cast<size_t>(Sm + pad) <= sc_cap)
                sm_bmm = Sm + pad;
        }
        int tile_steps = std::max(1, static_cast<int>(
            sc_cap / (static_cast<size_t>(Gq) * static_cast<size_t>(sm_bmm))));
        // Lock Mrows=512 (tile_steps=64) when tail_mask + bmm_pad are active so every
        // chunk divides evenly with no uneven M=936/904 tiling cliffs in QK^T or PV.
        if (use_tail_mask && s_env_bp && tile_steps > 64) tile_steps = 64;
        // Pre-scale Q once out-of-place into dead q_norm_b scratch instead of
        // scaling the huge [Mrows, Sm] scores_f16 tensor on every tile.
        if (!op_muls(st, ws, rs.q_rope_b.ptr(), scale, rs.q_norm_b.ptr(),
                     {static_cast<int64_t>(R), qdim_l}, ACL_FLOAT16))
            return fail(rs, "op_muls(q prescale rows)");
        for (int g = 0; g < G; ++g) {
            const void* krow = off16(rs.row_kv_k.ptr(), static_cast<int64_t>(g) * kv_cols);
            const void* vrow = off16(rs.row_kv_v.ptr(), static_cast<int64_t>(g) * kv_cols);
            for (int s0 = 0; s0 < steps; s0 += tile_steps) {
                const int s_cur = std::min(tile_steps, steps - s0);
                const int64_t Mrows = static_cast<int64_t>(s_cur) * Gq;
                const int64_t qoff = (static_cast<int64_t>(g) * steps + s0) * qdim_l;
                void* qgrp = off16(rs.q_norm_b.ptr(), qoff);
                uint8_t* mask_g = nullptr;
                if (use_tail_mask) {
                    mask_g = nullptr;
                } else if (mask_tiled) {
                    // When the full [steps, 1, Sm] mask fits in rs.attn_mask_dev (up to 128K
                    // at chunk=512), build & upload it ONCE per group/chunk and slice per tile
                    // to avoid cache thrashing when steps > 2 * tile_steps (e.g. >32K).
                    const size_t full_1h_elems = static_cast<size_t>(steps) * static_cast<size_t>(Sm);
                    constexpr uint16_t kNegMaskF16 = 0xf0e2u;
                    const size_t full_1h_bytes = full_1h_elems * 2u;
                    if (full_1h_bytes <= rs.attn_mask_dev.bytes()) {
                        if (!(rs.mask_tile_g[0] == g && rs.mask_tile_s0[0] == 0 &&
                              rs.mask_tile_scur[0] == steps && rs.mask_tile_sm[0] == Sm)) {
                            if (rs.attn_mask_tile_host.size() < (full_1h_elems + 1u) / 2u) {
                                rs.attn_mask_tile_host.resize((full_1h_elems + 1u) / 2u);
                            }
                            aclrtSynchronizeStream(st);
                            const int row_base_g = g * steps;
                            for (int rr = 0; rr < steps; ++rr) {
                                const int pos = rows_pos_host[static_cast<size_t>(row_base_g + rr)];
                                const int upto = (pos < Sm) ? pos : Sm - 1;
                                uint16_t* md = reinterpret_cast<uint16_t*>(rs.attn_mask_tile_host.data()) +
                                               static_cast<size_t>(rr) * static_cast<size_t>(Sm);
                                const size_t n_valid = static_cast<size_t>(upto + 1);
                                const size_t n_masked = static_cast<size_t>(Sm - (upto + 1));
                                std::memset(md, 0, n_valid * sizeof(uint16_t));
                                if (n_masked > 0) std::fill_n(md + n_valid, n_masked, kNegMaskF16);
                            }
                            if (aclrtMemcpy(rs.attn_mask_dev.ptr(), rs.attn_mask_dev.bytes(),
                                            rs.attn_mask_tile_host.data(), full_1h_bytes,
                                            ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
                                return fail(rs, "attn_mask full1h h2d");
                            rs.mask_tile_g[0] = g;
                            rs.mask_tile_s0[0] = 0;
                            rs.mask_tile_scur[0] = steps;
                            rs.mask_tile_sm[0] = Sm;
                        }
                        mask_g = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                                 static_cast<size_t>(s0) * static_cast<size_t>(Sm) * 2u;
                    } else {
                        const int row_base = g * steps + s0;
                        // Store only 1 causal mask row per step ([s_cur, 1, Sm]); broadcast
                        // across all Gq heads in op_add_v (8x less fill & H2D bandwidth).
                        const size_t tile_elems = static_cast<size_t>(s_cur) * static_cast<size_t>(Sm);
                        const size_t tile_bytes = tile_elems * 2u;
                        int hit = -1;
                        for (int cs = 0; cs < 2; ++cs) {
                            if (rs.mask_tile_g[cs] == g && rs.mask_tile_s0[cs] == s0 &&
                                rs.mask_tile_scur[cs] == s_cur && rs.mask_tile_sm[cs] == Sm) {
                                hit = cs;
                                break;
                            }
                        }
                        if (hit < 0) {
                            hit = (g == 0 && s0 == 0) ? 0 : 1;
                            DevMem& dst_dev = (hit == 0) ? rs.attn_mask_dev : rs.attn_mask_tail_dev;
                            if (hit == 1 && dst_dev.bytes() < tile_bytes) {
                                if (!dst_dev.alloc(tile_bytes))
                                    return fail(rs, "attn_mask_tail_dev alloc");
                            }
                            if (rs.attn_mask_tile_host.size() < (tile_elems + 1u) / 2u) {
                                rs.attn_mask_tile_host.resize((tile_elems + 1u) / 2u);
                            }
                            aclrtSynchronizeStream(st);
                            for (int rr = 0; rr < s_cur; ++rr) {
                                const int pos = rows_pos_host[static_cast<size_t>(row_base + rr)];
                                const int upto = (pos < Sm) ? pos : Sm - 1;
                                uint16_t* md = reinterpret_cast<uint16_t*>(rs.attn_mask_tile_host.data()) +
                                               static_cast<size_t>(rr) * static_cast<size_t>(Sm);
                                const size_t n_valid = static_cast<size_t>(upto + 1);
                                const size_t n_masked = static_cast<size_t>(Sm - (upto + 1));
                                std::memset(md, 0, n_valid * sizeof(uint16_t));
                                if (n_masked > 0) std::fill_n(md + n_valid, n_masked, kNegMaskF16);
                            }
                            if (aclrtMemcpy(dst_dev.ptr(), dst_dev.bytes(),
                                            rs.attn_mask_tile_host.data(), tile_bytes,
                                            ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
                                return fail(rs, "attn_mask tiled h2d");
                            rs.mask_tile_g[hit] = g;
                            rs.mask_tile_s0[hit] = s0;
                            rs.mask_tile_scur[hit] = s_cur;
                            rs.mask_tile_sm[hit] = Sm;
                        }
                        mask_g = static_cast<uint8_t*>(
                            (hit == 0) ? rs.attn_mask_dev.ptr() : rs.attn_mask_tail_dev.ptr());
                    }
                } else {
                    mask_g = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                             (static_cast<size_t>(g) * static_cast<size_t>(steps) +
                              static_cast<size_t>(s0)) * row_mask_elems * 4u;
                }
                const int sm_cur = use_tail_mask ? sm_bmm : Sm;
                if (!op_bmm(st, ws, qgrp, const_cast<void*>(krow), rs.scores_f16.ptr(), 1, Mrows,
                            hd, sm_cur, true, ACL_FLOAT16))
                    return fail(rs, "bmm(scores rows)");
                void* pv_p = rs.probs_f16.ptr();
                if (use_tail_mask) {
                    struct TMArgs { void* s; int64_t M, Sm, Gq, pos0; };
                    if (sm_cur > Sm && g == 0 && s0 == 0) {
                        const size_t pb = static_cast<size_t>(sm_cur - Sm) * hd * 2u;
                        aclrtMemsetAsync(const_cast<uint8_t*>(off16(vrow, static_cast<int64_t>(Sm) * hd)), pb, 0, pb, st);
                    }
                    TMArgs tma{rs.scores_f16.ptr(), Mrows, static_cast<int64_t>(sm_cur),
                               static_cast<int64_t>(Gq), tail_pos0 + s0};
                    if (aclrtLaunchKernelWithHostArgs(rs.tail_mask_fn, 8, st, nullptr,
                                                      &tma, sizeof(tma), nullptr, 0) != ACL_SUCCESS)
                        return fail(rs, "qsa_tail_mask_f16");
                    if (!op_softmax_last(st, ws, rs.scores_f16.ptr(), rs.scores_f16.ptr(),
                                         {Mrows, sm_cur}, ACL_FLOAT16))
                        return fail(rs, "op_softmax(scores f16)");
                    pv_p = rs.scores_f16.ptr();
                } else if (mask_tiled) {
                    const std::vector<int64_t> sc3 = {static_cast<int64_t>(s_cur), Gq, Sm};
                    if (!op_add_v(st, ws, nd_dense(rs.scores_f16.ptr(), sc3),
                                  nd_dense(mask_g, {static_cast<int64_t>(s_cur), 1, Sm}),
                                  nd_dense(rs.scores_f16.ptr(), sc3), ACL_FLOAT16))
                        return fail(rs, "op_add(attn mask tiled f16)");
                    if (!op_softmax_last(st, ws, rs.scores_f16.ptr(), rs.scores_f16.ptr(),
                                         {Mrows, Sm}, ACL_FLOAT16))
                        return fail(rs, "op_softmax(scores f16)");
                    pv_p = rs.scores_f16.ptr();
                } else {
                    if (!op_cast(st, ws, rs.scores_f16.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                                 ACL_FLOAT, {Mrows, Sm}))
                        return fail(rs, "op_cast(scores rows)");
                    if (!op_add(st, ws, rs.scores_f32.ptr(), mask_g, rs.scores_masked_f32.ptr(),
                                {Mrows, Sm}, ACL_FLOAT))
                        return fail(rs, "op_add(attn mask rows)");
                    if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                         {Mrows, Sm}, ACL_FLOAT))
                        return fail(rs, "op_softmax(scores rows)");
                    if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                                 ACL_FLOAT16, {Mrows, Sm}))
                        return fail(rs, "op_cast(probs rows)");
                }
                if (!op_bmm(st, ws, pv_p, const_cast<void*>(vrow),
                            off16(rs.attn_b.ptr(), qoff), 1, Mrows, sm_cur, hd, false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv rows)");
            }
        }
    } else {
        for (int rr = 0; rr < R; ++rr) {
            const int g = rr / steps;
            const int64_t qoff = static_cast<int64_t>(rr) * qdim_l;
            uint8_t* mask_r = static_cast<uint8_t*>(rs.attn_mask_dev.ptr()) +
                              static_cast<size_t>(rr) * static_cast<size_t>(Gq) *
                                  static_cast<size_t>(Sm) * 4u;
            for (int lkh = 0; lkh < nkv_l; ++lkh) {
                void* qgrp = off16(rs.q_rope_b.ptr(),
                                   qoff + static_cast<int64_t>(lkh) * Gq * hd);
                const int64_t kv_row = static_cast<int64_t>(lkh) * G + g;
                const void* krow = off16(rs.row_kv_k.ptr(), kv_row * kv_cols);
                const void* vrow = off16(rs.row_kv_v.ptr(), kv_row * kv_cols);
                if (!op_bmm(st, ws, qgrp, const_cast<void*>(krow), rs.scores_f16.ptr(), 1,
                            Gq, hd, Sm, true, ACL_FLOAT16))
                    return fail(rs, "bmm(scores rows)");
                if (!op_muls(st, ws, rs.scores_f16.ptr(), scale, rs.scores_s.ptr(), {Gq, Sm},
                             ACL_FLOAT16))
                    return fail(rs, "op_muls(scores rows)");
                if (!op_cast(st, ws, rs.scores_s.ptr(), ACL_FLOAT16, rs.scores_f32.ptr(),
                             ACL_FLOAT, {Gq, Sm}))
                    return fail(rs, "op_cast(scores rows)");
                if (!op_add(st, ws, rs.scores_f32.ptr(), mask_r, rs.scores_masked_f32.ptr(),
                            {Gq, Sm}, ACL_FLOAT))
                    return fail(rs, "op_add(attn mask rows)");
                if (!op_softmax_last(st, ws, rs.scores_masked_f32.ptr(), rs.probs_f32.ptr(),
                                     {Gq, Sm}, ACL_FLOAT))
                    return fail(rs, "op_softmax(scores rows)");
                if (!op_cast(st, ws, rs.probs_f32.ptr(), ACL_FLOAT, rs.probs_f16.ptr(),
                             ACL_FLOAT16, {Gq, Sm}))
                    return fail(rs, "op_cast(probs rows)");
                if (!op_bmm(st, ws, rs.probs_f16.ptr(), const_cast<void*>(vrow),
                            off16(rs.attn_b.ptr(),
                                  qoff + static_cast<int64_t>(lkh) * Gq * hd),
                            1, Gq, Sm, hd, false, ACL_FLOAT16))
                    return fail(rs, "bmm(pv rows)");
            }
        }
    }
    prof_mark(rs, st, 13, pprev);  // qsa attention chains
    if (fused_qm) {
        if (!launch_qsa_gate_mul(rs.qsa_gate_fn, st, rs.attn_b.ptr(), rs.qkv_out.ptr(),
                                 rs.attn_gated.ptr(), R64))
            return fail(rs, "qsa_gate_mul_f16 rows");
    } else {
        // Phase 7b: batched gate sigmoid (strided qkv gate slice) + mul.
        if (!op_sigmoid_v(st, ws,
                          nd_strided(rs.qkv_out.ptr(), {R64, qdim_l}, {Nqkv, 1}, {R64, Nqkv},
                                     qdim_l),
                          nd_dense(rs.qsa_gate_sig.ptr(), {R64, qdim_l}), ACL_FLOAT16))
            return fail(rs, "op_sigmoid(qsa gate rows)");
        if (!op_mul_v(st, ws, nd_dense(rs.attn_b.ptr(), {R64, qdim_l}),
                      nd_dense(rs.qsa_gate_sig.ptr(), {R64, qdim_l}),
                      nd_dense(rs.attn_gated.ptr(), {R64, qdim_l}), ACL_FLOAT16))
            return fail(rs, "op_mul(qsa gate rows)");
    }
    if (!matmul_run(rs, st, ws, qw.o_proj, rs.attn_gated.ptr(), rs.y_send.ptr(), R))
        return false;
    if (!tp.allreduce_sum_fp16(r, rs.y_send.ptr(), rs.y_recv.ptr(),
                               static_cast<uint64_t>(H) * static_cast<uint64_t>(R), st))
        return fail(rs, "allreduce(qsa rows)");
    prof_mark(rs, st, 11, pprev);  // qsa dense: gate + o_proj + AR
    return true;
}

bool DeviceQwen4Executor::Impl::w4a8_layer_body_rows(RankState& rs, int r, int L, int G,
                                                     int steps, int R, int Sm_eff,
                                                     bool alt_mode, aclrtStream st,
                                                     DevWorkspace& ws) {
    const bool is_qsa = layer_qsa_idx[static_cast<size_t>(L)] >= 0;
    const int li = is_qsa ? layer_qsa_idx[static_cast<size_t>(L)]
                          : layer_gdn_idx[static_cast<size_t>(L)];
    const int pidx = layer_ple_idx[static_cast<size_t>(L)];
    double prev = rs.profile ? now_ms() : 0.0;
    if (pidx >= 0) {
        if (!ple_device_inject_rows(rs, st, ws, G, steps, R, alt_mode)) return false;
        prof_mark(rs, st, 3, prev);
    }
    int cur = rs.stack_cur;
    if (!hc_read_T(rs, st, ws, rs.hc_attn[static_cast<size_t>(L)], true,
                   rs.stack_buf[cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr(), R))
        return false;
    prof_mark(rs, st, 0, prev);
    if (is_qsa) {
        if (rs.kv_i8) {
            rs.cur_kv_ks = &rs.kv_ks[static_cast<size_t>(li)];
            rs.cur_kv_vs = &rs.kv_vs[static_cast<size_t>(li)];
        }
        if (!qsa_forward_core_rows(rs, r, rs.qsa[static_cast<size_t>(li)],
                                   rs.kv_k[static_cast<size_t>(li)],
                                   rs.kv_v[static_cast<size_t>(li)], rs.hc_mixed.ptr(), G,
                                   steps, R, Sm_eff, st, ws))
            return false;
        prof_mark(rs, st, 2, prev);
    } else {
        if (!gdn_forward_rows(rs, r, li, rs.hc_mixed.ptr(), G, steps, R, alt_mode, st, ws))
            return false;
        prof_mark(rs, st, 1, prev);
    }
    if (!hc_write_T(rs, st, ws, rs.stack_buf[cur].ptr(), rs.stack_buf[cur ^ 1].ptr(),
                    rs.y_recv.ptr(), rs.inject_buf.ptr(), R))
        return false;
    rs.stack_cur = cur ^ 1;
    cur = rs.stack_cur;
    prof_mark(rs, st, 0, prev);
    if (!hc_read_T(rs, st, ws, rs.hc_ffn[static_cast<size_t>(L)], true,
                   rs.stack_buf[cur].ptr(), rs.hc_mixed.ptr(), rs.inject_buf.ptr(), R))
        return false;
    prof_mark(rs, st, 0, prev);
    if (!moe_w4a8_forward_T(rs, r, static_cast<uint32_t>(L), rs.hc_mixed.ptr(), R, st, ws))
        return false;
    prof_mark(rs, st, 6, prev);
    if (!hc_write_T(rs, st, ws, rs.stack_buf[cur].ptr(), rs.stack_buf[cur ^ 1].ptr(),
                    rs.y_recv.ptr(), rs.inject_buf.ptr(), R))
        return false;
    rs.stack_cur = cur ^ 1;
    prof_mark(rs, st, 0, prev);
    return true;
}

bool DeviceQwen4Executor::Impl::w4a8_full_body_rows(RankState& rs, int r, int G, int steps,
                                                    int R, int Sm_eff, bool all_logits,
                                                    bool alt_mode, aclrtStream st,
                                                    DevWorkspace& ws) {
    if (!op_muls(st, ws, rs.embed_stage.ptr(), 1.0f, rs.stack_buf[0].ptr(),
                 {static_cast<int64_t>(R) * W}, ACL_FLOAT16))
        return fail(rs, "embed stage copy rows");
    rs.stack_cur = 0;
    if (rs.profile) {
        std::fill(rs.prof, rs.prof + 40, 0.0);
        std::fill(rs.prof_ops, rs.prof_ops + 40, 0.0);
        rs.prof_op_snap = g_op_launches;
        rs.prof_op_start = g_op_launches;
    }
    for (int L = 0; L < text_layers; ++L) {
        if (!w4a8_layer_body_rows(rs, r, L, G, steps, R, Sm_eff, alt_mode, st, ws))
            return false;
    }
    double prev = rs.profile ? now_ms() : 0.0;
    if (!hc_read_T(rs, st, ws, rs.output_hc, false, rs.stack_buf[rs.stack_cur].ptr(),
                   rs.final_h.ptr(), nullptr, R))
        return false;
    prof_mark(rs, st, 10, prev);
    if (all_logits) {
        if (!matmul_run(rs, st, ws, rs.head, rs.final_h.ptr(), rs.logits_local.ptr(), R))
            return false;
        if (topk_in_graph && alt_mode && !argmax_dev_disabled.load()) {
            if (!op_topk_last(st, ws, rs.logits_local.ptr(), rs.logits_topk_val.ptr(),
                              rs.logits_topk_idx.ptr(), R, rs.vocab_l, 2, ACL_FLOAT16)) {
                argmax_dev_disabled.store(true);
            }
        }
    } else {
        // Head only on each group's last row (r = g*steps + steps-1), compacted
        // to [G, H] (hc_mixed is dead scratch at this point).
        for (int g = 0; g < G; ++g) {
            const int64_t src_row = static_cast<int64_t>(g) * steps + (steps - 1);
            if (!op_muls(st, ws, off16(rs.final_h.ptr(), src_row * H), 1.0f,
                         off16(rs.hc_mixed.ptr(), static_cast<int64_t>(g) * H), {H},
                         ACL_FLOAT16))
                return fail(rs, "final row compact");
        }
        if (!matmul_run(rs, st, ws, rs.head, rs.hc_mixed.ptr(), rs.logits_local.ptr(), G))
            return false;
    }
    prof_mark(rs, st, 5, prev);
    if (rs.profile && r == 0 && !alt_mode) {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "profile_rows G=%d steps=%d R=%d ops=%llu | hc=%.1f gdn=%.1f(conv=%.1f prep=%.1f rec=%.1f) "
            "qsa=%.1f(dn=%.1f kv=%.1f att=%.1f) ple=%.1f moe=%.1f(rt=%.1f rd=%.1f sh=%.1f cb=%.1f) "
            "moe_sub(meta=%.1f px=%.1f gu=%.1f swp=%.1f dn=%.1f unp=%.1f) head=%.1f",
            G, steps, R,
            static_cast<unsigned long long>(g_op_launches - rs.prof_op_start),
            rs.prof[0], rs.prof[1], rs.prof[14], rs.prof[16], rs.prof[15],
            rs.prof[2], rs.prof[11], rs.prof[12], rs.prof[13], rs.prof[3],
            rs.prof[6], rs.prof[18], rs.prof[20], rs.prof[19], rs.prof[21],
            rs.prof[33], rs.prof[34], rs.prof[35], rs.prof[36], rs.prof[37], rs.prof[38],
            rs.prof[5]);
        LOG_INFO(std::string("qwen4_device: ") + buf);
    }
    return true;
}

void DeviceQwen4Executor::Impl::prepare_rows_host(const std::vector<int>& slotv, int G,
                                                  int steps, const std::vector<int>& tokens,
                                                  const std::vector<int>& positions,
                                                  bool need_ple, int Sm_eff) {
    const int hd2 = hd_q * hd_q;
    const float neg = -1.0e9f;
    const int R_all = G * steps;
    const bool skip_rope_mat =
        qm_fused_env_enabled() && G_q == 8 && nkv_local == 1 && hd_q == 256 && rope_dim == 64;
    #pragma omp parallel for schedule(static) if(R_all >= 32)
    for (int rr = 0; rr < R_all; ++rr) {
        const int g = rr / steps;
        const int t = rr % steps;
        const int slot = slotv[static_cast<size_t>(g)];
        const int token = tokens[static_cast<size_t>(rr)];
        const int pos = positions[static_cast<size_t>(rr)];
        fill_embed_slot_pos(slot, pos, token,
                            embed_host.data() + static_cast<size_t>(rr) * static_cast<size_t>(W));
        fill_rope_cs_host(pos, rope_cs_host.data() + static_cast<size_t>(rr) * 64u);
        if (!skip_rope_mat) {
            fill_rope_host(pos, rope_host.data() + static_cast<size_t>(rr) *
                                        static_cast<size_t>(hd2));
        }
        for (int h = 0; h < nkv_local; ++h) {
            int32_t* idx = kv_idx_host.data() +
                           static_cast<size_t>(rr) * static_cast<size_t>(nkv_local) * 3u +
                           static_cast<size_t>(h) * 3u;
            idx[0] = h;
            idx[1] = slot;
            idx[2] = pos;
        }
        const int step_idx = t * G + g;
        gconv_idx_host[static_cast<size_t>(step_idx)] = slot;
        gdn_sidx_host[static_cast<size_t>(step_idx)] = slot;
    }
    if (need_ple && ple_enabled) {
        const TensorView* ple_table = weights->tensor("per_layer_token_embd.weight");
        if (!ple_table) {
            throw std::runtime_error("qwen4_device: missing per_layer_token_embd.weight");
        }
        const int kNgramCtx = std::max(8, static_cast<int>(ngram.order));
        for (int g = 0; g < G; ++g) {
            const int slot = slotv[static_cast<size_t>(g)];
            const auto& base_hist = slot_seq_ids[static_cast<size_t>(slot)];
            const size_t base_len = base_hist.size();
            std::vector<int> full_seq(base_len + static_cast<size_t>(steps));
            if (base_len > 0) {
                std::memcpy(full_seq.data(), base_hist.data(), base_len * sizeof(int));
            }
            for (int t = 0; t < steps; ++t) {
                full_seq[base_len + static_cast<size_t>(t)] =
                    tokens[static_cast<size_t>(g * steps + t)];
            }
            #pragma omp parallel for schedule(static) if(steps >= 32)
            for (int t = 0; t < steps; ++t) {
                const size_t cur_len = base_len + static_cast<size_t>(t);
                const size_t start =
                    (cur_len > static_cast<size_t>(kNgramCtx))
                        ? (cur_len - static_cast<size_t>(kNgramCtx))
                        : 0;
                std::vector<int> hslice(full_seq.begin() + static_cast<long>(start),
                                        full_seq.begin() + static_cast<long>(cur_len));
                const int rr = g * steps + t;
                const int token = tokens[static_cast<size_t>(rr)];
                const std::vector<uint64_t> rows = ngram_rows_one(ngram, cfg, token, hslice);
                uint16_t* ple_dst = ple_emb_host.data() +
                                    static_cast<size_t>(rr) * static_cast<size_t>(H);
                thread_local std::vector<float> rowbuf;
                if (rowbuf.size() < static_cast<size_t>(ple_width))
                    rowbuf.resize(static_cast<size_t>(ple_width));
                for (int h = 0; h < ple_heads; ++h) {
                    ple_table->row_f32_into(static_cast<int64_t>(rows[static_cast<size_t>(h)]),
                                            rowbuf.data());
                    for (int d = 0; d < ple_width; ++d) {
                        ple_dst[static_cast<size_t>(h) * ple_width + d] =
                            f2h(rowbuf[static_cast<size_t>(d)]);
                    }
                }
            }
        }
    }
    // Parallel causal attention mask fill: build gq=0 once via memset/fill_n,
    // then memcpy to gq=1..G_q-1 (all query heads share the same causal mask).
    // When R_mask*G_q*Sm_eff exceeds the tiled mask capacity (Sm_eff > 16384 at
    // chunk=512), skip the upfront full-chunk fill/upload and fill per tile in
    // qsa_forward_core_rows using rows_pos_host.
    const int R_mask = G * steps;
    rows_pos_host.assign(positions.data(), positions.data() + R_mask);
    for (int rr_i = 0; rr_i < world; ++rr_i) {
        for (int cs = 0; cs < 2; ++cs) {
            ranks[rr_i]->mask_tile_g[cs] = -1;
            ranks[rr_i]->mask_tile_s0[cs] = -1;
            ranks[rr_i]->mask_tile_scur[cs] = -1;
            ranks[rr_i]->mask_tile_sm[cs] = -1;
        }
    }
    const size_t mask_need_elems = static_cast<size_t>(R_mask) * static_cast<size_t>(G_q) *
                                   static_cast<size_t>(Sm_eff);
    const bool mask_1head_tiled = (G == 1 && nkv_local == 1 && steps >= 32);
    const bool mask_fits_upfront = !mask_1head_tiled && (mask_need_elems <= attn_mask_host.size());
    if (mask_fits_upfront) {
        #pragma omp parallel for schedule(static) if(R_mask >= 8 && Sm_eff >= 256)
        for (int rr = 0; rr < R_mask; ++rr) {
            const int pos = positions[static_cast<size_t>(rr)];
            const int upto = (pos < Sm_eff) ? pos : Sm_eff - 1;
            float* mask_dst = attn_mask_host.data() +
                              static_cast<size_t>(rr) * static_cast<size_t>(G_q) *
                                  static_cast<size_t>(Sm_eff);
            const size_t n_valid = static_cast<size_t>(upto + 1);
            const size_t n_masked = static_cast<size_t>(Sm_eff - (upto + 1));
            std::memset(mask_dst, 0, n_valid * sizeof(float));
            if (n_masked > 0) std::fill_n(mask_dst + n_valid, n_masked, neg);
            const size_t row_bytes = static_cast<size_t>(Sm_eff) * sizeof(float);
            for (int gq = 1; gq < G_q; ++gq) {
                std::memcpy(mask_dst + static_cast<size_t>(gq) * static_cast<size_t>(Sm_eff),
                            mask_dst, row_bytes);
            }
        }
    }
    // Phase 15B: chunk-major slot index rows for multi-token GDN prefill.
    {
        static const int kGdnChunk = []() {
            const char* e = std::getenv("PROTO_GDN_PREFILL_CHUNK");
            if (e && *e) return std::max(1, std::min(8, std::atoi(e)));
            return 8;
        }();
        if (kGdnChunk > 1 && steps > 1 && G > 1) {
            const int rem = steps % kGdnChunk;
            for (int g = 0; g < G; ++g) {
                const int slot = slotv[static_cast<size_t>(g)];
                for (int k = 0; k < kGdnChunk; ++k)
                    gdn_sidx_chunk_host[static_cast<size_t>(g * kGdnChunk + k)] = slot;
                for (int k = 0; k < rem; ++k)
                    gdn_sidx_chunk_host[static_cast<size_t>(kMaxBatch + g * rem + k)] = slot;
            }
        }
    }
    if (need_ple && ple_enabled) {
        for (int g = 0; g < G; ++g) {
            for (int h = 0; h < ple_hist_len; ++h) {
                ple_hist_idx_host[static_cast<size_t>(g) * static_cast<size_t>(ple_hist_len) +
                                  static_cast<size_t>(h)] =
                    slotv[static_cast<size_t>(g)] * ple_hist_len + h;
            }
        }
    }
    if (Sm_eff < max_seq) {
        for (int lkh = 0; lkh < nkv_local; ++lkh) {
            for (int g = 0; g < G; ++g) {
                const int32_t base =
                    (lkh * slots + slotv[static_cast<size_t>(g)]) * max_seq;
                int32_t* dst = kv_gather_idx_win_host.data() +
                               (static_cast<size_t>(lkh) * static_cast<size_t>(G) +
                                static_cast<size_t>(g)) *
                                   static_cast<size_t>(Sm_eff);
                for (int sp = 0; sp < Sm_eff; ++sp) dst[sp] = base + sp;
            }
        }
    } else {
        for (int lkh = 0; lkh < nkv_local; ++lkh) {
            for (int g = 0; g < G; ++g) {
                kv_gather_idx_host[static_cast<size_t>(lkh) * static_cast<size_t>(G) +
                                   static_cast<size_t>(g)] =
                    lkh * slots + slotv[static_cast<size_t>(g)];
            }
        }
    }
}

bool DeviceQwen4Executor::Impl::ensure_pair_graph(int G, int steps, int Sm_graph) {
    // Phase 7/10/11A: lazy capture of the dynamic-slot verify graph
    // (G in {2, 4, 8} groups x steps in {2, 3} tokens = steps*G slot-major rows).
    // If G or steps changes, the previous graphP is destroyed first so we stay
    // within the 310P 2-graph hardware limit.
    bool need_capture = false;
    for (int r = 0; r < world; ++r) {
        if (ranks[r] && (!ranks[r]->graphP_valid || ranks[r]->graphP_G != G ||
                         ranks[r]->graphP_steps != steps))
            need_capture = true;
    }
    if (!need_capture) return true;
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (rs.graphP_valid) {
            rs.graphP.destroy();
            rs.graphP_valid = false;
            rs.graphP_G = 0;
            rs.graphP_steps = 0;
        }
        // Phase 12A: keep graph2 & graphP mutually exclusive so {verify, graphM} <= 2 graphs.
        if (rs.graph2_valid) {
            rs.graph2.destroy();
            rs.graph2_valid = false;
            rs.graph2_T = 0;
        }
        snapshot_states_full_rank(rs, tp.stream(r));
    });
    check_errors("pair graph snapshot");
    const int R = G * steps;
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (!w4a8_full_body_rows(rs, r, G, steps, R, Sm_graph, true, true, tp.stream(r),
                                 tp.workspace(r)))
            rs.err = true;
    });
    check_errors("pair graph warmup");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            fail(rs, "pair graph warmup sync");
            return;
        }
        restore_states_full_rank(rs, st);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "pair graph restore sync");
    });
    check_errors("pair graph warmup restore");
    const double t_cap0 = now_ms();
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        g_op_launches = 0;
        if (!rs.graphP.begin_capture(tp.stream(r))) fail(rs, "pair graph begin_capture");
    });
    check_errors("pair graph begin_capture");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (!w4a8_full_body_rows(rs, r, G, steps, R, Sm_graph, true, true, tp.stream(r),
                                 tp.workspace(r)))
            rs.err = true;
    });
    check_errors("pair graph capture body");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (!rs.graphP.end_capture(tp.stream(r))) {
            fail(rs, "pair graph end_capture");
            return;
        }
        rs.captured_opsP = g_op_launches;
        rs.graphP_stack_cur = rs.stack_cur;
        rs.graphP_has_topk = topk_in_graph && !argmax_dev_disabled.load();
        rs.graphP_G = G;
        rs.graphP_steps = steps;
        rs.graphP_valid = true;
    });
    check_errors("pair graph end_capture");
    LOG_INFO(std::string("qwen4_device: ") +
             (steps == 2 ? std::string("pair-")
                         : (steps == 3 ? std::string("triple-")
                                       : (steps == 4 ? std::string("quad-")
                                                     : ("steps" + std::to_string(steps) + "-")))) +
             std::to_string(G) + " (G=" + std::to_string(G) +
             ", steps=" + std::to_string(steps) + ", Sm=" + std::to_string(Sm_graph) +
             ") ACLGraph captured per rank in " +
             std::to_string(static_cast<long long>(now_ms() - t_cap0)) + " ms, " +
             std::to_string(ranks[0] ? ranks[0]->captured_opsP : 0ull) +
             " device op launches");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        restore_states_full_rank(rs, st);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
            fail(rs, "pair graph post-capture sync");
    });
    check_errors("pair graph post-capture restore");
    return true;
}

void DeviceQwen4Executor::Impl::run_rows(const std::vector<int>& slotv, int steps,
                                         const std::vector<int>& tokens,
                                         const std::vector<int>& positions, bool all_logits,
                                         bool alt_mode, bool allow_pair_graph,
                                         std::vector<float>* out_flat, int& out_rows,
                                         std::vector<float>* multi_out, int argmax_mode,
                                         std::vector<int>* argmax_out) {
    const int G = static_cast<int>(slotv.size());
    const int R = G * steps;
    const int logit_rows = all_logits ? R : G;
    const bool dev_argmax = (argmax_mode == 1);
    int max_pos = 0;
    for (int rr = 0; rr < R; ++rr) {
        if (positions[static_cast<size_t>(rr)] > max_pos)
            max_pos = positions[static_cast<size_t>(rr)];
    }
    const int Sm_graph =
        (pair_kv_window > 0 && pair_kv_window < max_seq) ? pair_kv_window : max_seq;
    const bool valid_pair_g = (G == 2 || G == 4 || G == 8 || G == 16);
    const bool use_pair_graph = allow_pair_graph && alt_mode && pair_graph && graph_active &&
                                valid_pair_g && (steps >= 2 && steps <= 7) &&
                                (G * (steps - 1) <= kAltMaxSnaps) && max_pos < Sm_graph;
    int Sm_eff = max_seq;
    if (use_pair_graph) {
        Sm_eff = Sm_graph;
    } else {
        Sm_eff = ((max_pos + 1 + 63) / 64) * 64;
        if (Sm_eff < 64) Sm_eff = 64;
        if (Sm_eff > max_seq) Sm_eff = max_seq;
    }
    const double t_stage0 = profile ? now_ms() : 0.0;
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (aclrtSynchronizeStream(tp.stream(r)) != ACL_SUCCESS) fail(rs, "pre-rows sync");
    });
    check_errors("pre-rows sync");
    prepare_rows_host(slotv, G, steps, tokens, positions, ple_enabled, Sm_eff);
    for (int g = 0; g < G; ++g)
        group_slots_host[static_cast<size_t>(g)] = slotv[static_cast<size_t>(g)];
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        const bool kv_idx_ok =
            (Sm_eff < max_seq)
                ? rs.kv_gather_idx_win_i32.copy_h2d_async(
                      kv_gather_idx_win_host.data(),
                      static_cast<size_t>(nkv_local) * static_cast<size_t>(G) *
                          static_cast<size_t>(Sm_eff) * 4u,
                      st)
                : rs.kv_gather_idx_i32.copy_h2d_async(
                      kv_gather_idx_host.data(),
                      static_cast<size_t>(nkv_local) * static_cast<size_t>(G) * 4u, st);
        for (int g = 0; g < std::min(G, 16); ++g) { size_t ix = (size_t)g * (size_t)steps; rs.wy_slots[g] = ix < gdn_sidx_host.size() ? gdn_sidx_host[ix] : 0; }
        if (!rs.embed_stage.copy_h2d_async(
                embed_host.data(), static_cast<size_t>(R) * static_cast<size_t>(W) * 2u,
                st) ||
            !rs.rope_cs.copy_h2d_async(rope_cs_host.data(),
                                       static_cast<size_t>(R) * 64u * 2u, st) ||
            (!(qm_fused_env_enabled() && G_q == 8 && nkv_local == 1 && hd_q == 256 &&
               rope_dim == 64) &&
             !rs.rope_mat.copy_h2d_async(
                 rope_host.data(),
                 static_cast<size_t>(R) * static_cast<size_t>(hd_q) *
                     static_cast<size_t>(hd_q) * 2u,
                 st)) ||
            (!(G == 1 && nkv_local == 1 && steps >= 32) &&
             (static_cast<size_t>(R) * static_cast<size_t>(G_q) *
                  static_cast<size_t>(Sm_eff) <= attn_mask_host.size()) &&
             !rs.attn_mask_dev.copy_h2d_async(
                 attn_mask_host.data(),
                 static_cast<size_t>(R) * static_cast<size_t>(G_q) *
                     static_cast<size_t>(Sm_eff) * 4u,
                 st)) ||
            !rs.kv_idx_i32.copy_h2d_async(
                kv_idx_host.data(),
                static_cast<size_t>(R) * static_cast<size_t>(nkv_local) * 3u * 4u, st) ||
            !rs.gconv_idx_slot_i32.copy_h2d_async(gconv_idx_host.data(),
                                                  static_cast<size_t>(R) * 4u, st) ||
            !rs.gdn_sidx_slot_i32.copy_h2d_async(gdn_sidx_host.data(),
                                                 static_cast<size_t>(R) * 4u, st) ||
            (!alt_mode && steps > 1 && G > 1 &&
             !rs.gdn_sidx_chunk_i32.copy_h2d_async(gdn_sidx_chunk_host.data(),
                                                   static_cast<size_t>(2 * kMaxBatch) * 4u, st)) ||
            !kv_idx_ok) {
            fail(rs, "rows staging h2d");
            return;
        }
        if (ple_enabled &&
            (!rs.ple_emb_dev.copy_h2d_async(ple_emb_host.data(),
                                            static_cast<size_t>(R) *
                                                static_cast<size_t>(H) * 2u,
                                            st) ||
             !rs.ple_hist_idx_i32.copy_h2d_async(
                 ple_hist_idx_host.data(),
                 static_cast<size_t>(G) * static_cast<size_t>(ple_hist_len) * 4u, st))) {
            fail(rs, "rows ple staging h2d");
            return;
        }
        if (!rs.group_slots_i32.copy_h2d_async(group_slots_host.data(),
                                               static_cast<size_t>(G) * 4u, st)) {
            fail(rs, "rows group slots staging h2d");
            return;
        }
    });
    check_errors("rows staging h2d");
    if (profile) {
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            if (aclrtSynchronizeStream(tp.stream(r)) != ACL_SUCCESS)
                fail(rs, "rows profile stage sync");
        });
        check_errors("rows profile stage sync");
        last_prof.staging_ms += now_ms() - t_stage0;
    }
    if (use_pair_graph) {
        if (!ensure_pair_graph(G, steps, Sm_graph))
            throw std::runtime_error("qwen4_device: pair graph capture failed");
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            rs.argmax_call_ok = false;
            rs.argmax_full_copied = false;
            if (!rs.graphP.replay(st)) {
                fail(rs, "pair graph replay");
                return;
            }
            bool topk_enqueued = false;
            if (dev_argmax && !argmax_dev_disabled.load()) {
                if (rs.graphP_has_topk) {
                    topk_enqueued = true;
                } else if (op_topk_last(st, tp.workspace(r), rs.logits_local.ptr(),
                                        rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(),
                                        logit_rows, rs.vocab_l, 2, ACL_FLOAT16)) {
                    topk_enqueued = true;
                } else {
                    argmax_dev_disabled.store(true);
                }
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                fail(rs, "pair graph replay sync");
                return;
            }
            // The captured body leaves the final multi stack in the buffer
            // captured at its end (graphP_stack_cur; PLE also toggles it).
            rs.stack_cur = rs.graphP_stack_cur;
            if (topk_enqueued) {
                if (!rs.logits_topk_val.copy_d2h(
                        rs.host_logits_topk_val.data(),
                        static_cast<size_t>(logit_rows) * 2u * 2u) ||
                    !rs.logits_topk_idx.copy_d2h(
                        rs.host_logits_topk_idx.data(),
                        static_cast<size_t>(logit_rows) * 2u * 8u)) {
                    fail(rs, "pair topk d2h");
                    return;
                }
                rs.argmax_call_ok = true;
            } else {
                if (!rs.logits_local.copy_d2h(
                        rs.host_logits_h.data(),
                        static_cast<size_t>(logit_rows) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                    fail(rs, "pair logits d2h");
                    return;
                }
                rs.argmax_full_copied = true;
            }
            if (multi_out &&
                !rs.stack_buf[rs.stack_cur].copy_d2h(
                    rs.host_stack_h.data(),
                    static_cast<size_t>(R) * static_cast<size_t>(W) * 2u)) {
                fail(rs, "pair stack d2h");
            }
        });
        check_errors("pair graph replay");
    } else {
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            rs.argmax_call_ok = false;
            rs.argmax_full_copied = false;
            if (!w4a8_full_body_rows(rs, r, G, steps, R, Sm_eff, all_logits, alt_mode, st,
                                     tp.workspace(r))) {
                rs.err = true;
                return;
            }
            const double d0 = rs.profile ? now_ms() : 0.0;
            bool topk_enqueued = false;
            if (dev_argmax && !argmax_dev_disabled.load()) {
                if (topk_in_graph && alt_mode && all_logits) {
                    topk_enqueued = true;
                } else if (op_topk_last(st, tp.workspace(r), rs.logits_local.ptr(),
                                        rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(),
                                        logit_rows, rs.vocab_l, 2, ACL_FLOAT16)) {
                    topk_enqueued = true;
                } else {
                    argmax_dev_disabled.store(true);
                }
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                fail(rs, "rows eager sync");
                return;
            }
            if (topk_enqueued) {
                if (!rs.logits_topk_val.copy_d2h(
                        rs.host_logits_topk_val.data(),
                        static_cast<size_t>(logit_rows) * 2u * 2u) ||
                    !rs.logits_topk_idx.copy_d2h(
                        rs.host_logits_topk_idx.data(),
                        static_cast<size_t>(logit_rows) * 2u * 8u)) {
                    fail(rs, "rows topk d2h");
                    return;
                }
                rs.argmax_call_ok = true;
            } else {
                if (!rs.logits_local.copy_d2h(
                        rs.host_logits_h.data(),
                        static_cast<size_t>(logit_rows) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                    fail(rs, "rows logits d2h");
                    return;
                }
                rs.argmax_full_copied = true;
            }
            if (multi_out &&
                !rs.stack_buf[rs.stack_cur].copy_d2h(
                    rs.host_stack_h.data(),
                    static_cast<size_t>(R) * static_cast<size_t>(W) * 2u)) {
                fail(rs, "rows stack d2h");
                return;
            }
            if (rs.profile) {
                rs.prof[31] += now_ms() - d0;
                rs.prof_ops[39] = static_cast<double>(g_op_launches - rs.prof_op_start);
            }
        });
        check_errors("rows eager");
    }
    if (dev_argmax && argmax_out) {
        const double ta0 = profile ? now_ms() : 0.0;
        bool all_ok = true;
        for (int r = 0; r < world; ++r)
            if (!ranks[r] || !ranks[r]->argmax_call_ok) all_ok = false;
        bool merged = false;
        if (all_ok) {
            std::vector<const uint16_t*> tv(static_cast<size_t>(world));
            std::vector<const int64_t*> ti(static_cast<size_t>(world));
            std::vector<int> vl(static_cast<size_t>(world)), vo(static_cast<size_t>(world));
            for (int r = 0; r < world; ++r) {
                const RankState& rs = *ranks[r];
                vl[static_cast<size_t>(r)] = rs.vocab_l;
                vo[static_cast<size_t>(r)] = rs.vocab_off;
                tv[static_cast<size_t>(r)] = rs.host_logits_topk_val.data();
                ti[static_cast<size_t>(r)] = rs.host_logits_topk_idx.data();
            }
            merged = detail::merge_topk_argmax(logit_rows, world, vl.data(), vo.data(),
                                               tv.data(), ti.data(), *argmax_out);
        }
        if (!merged) {
            bool need_copy = false;
            for (int r = 0; r < world; ++r)
                if (!ranks[r] || !ranks[r]->argmax_full_copied) need_copy = true;
            if (need_copy) {
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err || rs.argmax_full_copied) return;
                    if (!rs.logits_local.copy_d2h(
                            rs.host_logits_h.data(),
                            static_cast<size_t>(logit_rows) *
                                static_cast<size_t>(rs.vocab_l) * 2u)) {
                        fail(rs, "argmax fallback logits d2h");
                        return;
                    }
                    rs.argmax_full_copied = true;
                });
                check_errors("argmax fallback logits d2h");
            }
            host_logits_argmax(logit_rows, *argmax_out);
        }
        if (merged) last_prof.argmax_dev_calls += 1.0;
        else last_prof.argmax_fallback_calls += 1.0;
        if (profile) last_prof.argmax_ms += now_ms() - ta0;
    }
    out_rows = logit_rows;
    const double th0 = profile ? now_ms() : 0.0;
    if (out_flat) {
        // Phase 7c: resize only (no zero fill); every rank writes its own
        // disjoint [vocab_off, vocab_off+vocab_l) columns for every row, so the
        // whole [logit_rows, vocab_total] output is overwritten exactly once.
        const size_t n = static_cast<size_t>(logit_rows) * static_cast<size_t>(vocab_total);
        if (out_flat->size() != n) out_flat->resize(n);
        for (int r = 0; r < world; ++r) {
            const RankState& rs = *ranks[r];
            for (int row = 0; row < logit_rows; ++row) {
                float* dst =
                    out_flat->data() +
                    static_cast<size_t>(row) * static_cast<size_t>(vocab_total) +
                    static_cast<size_t>(rs.vocab_off);
                const uint16_t* src = rs.host_logits_h.data() +
                                      static_cast<size_t>(row) * static_cast<size_t>(rs.vocab_l);
                for (int i = 0; i < rs.vocab_l; ++i) dst[i] = h2f(src[i]);
            }
        }
    }
    if (multi_out) {
        const size_t n = static_cast<size_t>(R) * static_cast<size_t>(W);
        if (multi_out->size() != n) multi_out->resize(n);
        const RankState& rs0 = *ranks[0];
        for (size_t i = 0; i < n; ++i) (*multi_out)[i] = h2f(rs0.host_stack_h[i]);
    }
    if (profile) last_prof.host_ms += now_ms() - th0;
    for (int g = 0; g < G; ++g) {
        const int slot = slotv[static_cast<size_t>(g)];
        const int pos_first = positions[static_cast<size_t>(g) * static_cast<size_t>(steps)];
        auto& sv = slot_seq_ids[static_cast<size_t>(slot)];
        if (static_cast<int>(sv.size()) > pos_first)
            sv.resize(static_cast<size_t>(pos_first));
        while (static_cast<int>(sv.size()) < pos_first) sv.push_back(eos_token);
        for (int t = 0; t < steps; ++t)
            sv.push_back(tokens[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                                static_cast<size_t>(t)]);
        slot_seq_len[static_cast<size_t>(slot)] =
            positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                      static_cast<size_t>(steps - 1)] +
            1;
    }
    if (profile && ranks[0]) {
        const RankState& rs0 = *ranks[0];
        last_prof.hc_ms += rs0.prof[0] + rs0.prof[10];
        last_prof.gdn_ms += rs0.prof[1];
        last_prof.qsa_ms += rs0.prof[2];
        last_prof.ple_ms += rs0.prof[3];
        last_prof.sync_ms += rs0.prof[4];
        last_prof.head_ms += rs0.prof[5];
        if (moe_w4a8) last_prof.moe_ms += rs0.prof[6];
        last_prof.qsa_dense_ms += rs0.prof[11];
        last_prof.qsa_kv_ms += rs0.prof[12];
        last_prof.qsa_attn_ms += rs0.prof[13];
        last_prof.gdn_conv_ms += rs0.prof[14];
        last_prof.gdn_recurrent_ms += rs0.prof[15];
        last_prof.gdn_rest_ms += rs0.prof[16];
        last_prof.alt_snapshot_ms += rs0.prof[17];
        last_prof.moe_router_ms += rs0.prof[18];
        last_prof.moe_shared_ms += rs0.prof[19];
        last_prof.moe_routed_ms += rs0.prof[20];
        last_prof.moe_weighted_ms += rs0.prof[21];
        last_prof.d2h_ms += rs0.prof[31];
        last_prof.op_launches += rs0.prof_ops[39];
        for (int i = 0; i < 32; ++i) last_prof.cat_ops[i] += rs0.prof_ops[i];
    }
}

void DeviceQwen4Executor::Impl::prepare_batch_slots_host(const std::vector<int>& slotv,
                                                         const std::vector<int>& ids,
                                                         const std::vector<int>& positions,
                                                         bool need_ple) {
    const int B = static_cast<int>(slotv.size());
    const int hd2 = hd_q * hd_q;
    for (int b = 0; b < B; ++b) {
        const int token = ids[static_cast<size_t>(b)];
        const int slot = slotv[static_cast<size_t>(b)];
        const int pos = positions[static_cast<size_t>(b)];
        fill_embed_host(token, embed_host.data() + static_cast<size_t>(b) * static_cast<size_t>(W));
        fill_rope_host(pos, rope_host.data() + static_cast<size_t>(b) * static_cast<size_t>(hd2));
        fill_mask_kv_host(pos,
                          attn_mask_host.data() + static_cast<size_t>(b) *
                                                      static_cast<size_t>(G_q) *
                                                      static_cast<size_t>(max_seq),
                          kv_idx_host.data() + static_cast<size_t>(b) *
                                                   static_cast<size_t>(nkv_local) * 3u);
        for (int h = 0; h < nkv_local; ++h) {
            int32_t* idx = kv_idx_host.data() +
                           static_cast<size_t>(b) * static_cast<size_t>(nkv_local) * 3u +
                           static_cast<size_t>(h) * 3u;
            idx[0] = h;
            idx[1] = slot;
            idx[2] = pos;
        }
        if (need_ple && ple_enabled) {
            fill_ple_host(token, slot_seq_ids[static_cast<size_t>(slot)],
                          ple_emb_host.data() + static_cast<size_t>(b) * static_cast<size_t>(H));
        }
        gconv_idx_host[static_cast<size_t>(b)] = slot;
        gdn_sidx_host[static_cast<size_t>(b)] = slot;
    }
}

bool DeviceQwen4Executor::Impl::ensure_batch_graph(int Wb) {
    bool need_capture = false;
    for (int r = 0; r < world; ++r) {
        if (ranks[r] && !ranks[r]->graphB_valid) need_capture = true;
    }
    if (!need_capture) return true;
    int row_slot[kMaxBatch];
    for (int b = 0; b < Wb; ++b) row_slot[b] = b;
    // Warm-up: run the body eagerly once (initializes every op executor),
    // restore all slot states, then capture one fixed-shape graph per rank.
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        snapshot_states_full_rank(rs, tp.stream(r));
    });
    check_errors("batch graph snapshot");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (!w4a8_full_body_B(rs, r, Wb, row_slot, tp.stream(r), tp.workspace(r)))
            rs.err = true;
    });
    check_errors("batch graph warmup");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            fail(rs, "batch graph warmup sync");
            return;
        }
        restore_states_full_rank(rs, st);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "batch graph restore sync");
    });
    check_errors("batch graph warmup restore");
    const double t_cap0 = now_ms();
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        g_op_launches = 0;
        if (!rs.graphB.begin_capture(tp.stream(r))) fail(rs, "batch graph begin_capture");
    });
    check_errors("batch graph begin_capture");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (!w4a8_full_body_B(rs, r, Wb, row_slot, tp.stream(r), tp.workspace(r)))
            rs.err = true;
    });
    check_errors("batch graph capture body");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (!rs.graphB.end_capture(tp.stream(r))) {
            fail(rs, "batch graph end_capture");
            return;
        }
        rs.captured_opsB = g_op_launches;
        rs.graphB_valid = true;
    });
    check_errors("batch graph end_capture");
    LOG_INFO(std::string("qwen4_device: batch B=") + std::to_string(Wb) +
             " ACLGraph captured per rank in " +
             std::to_string(static_cast<long long>(now_ms() - t_cap0)) + " ms, " +
             std::to_string(ranks[0] ? ranks[0]->captured_opsB : 0ull) +
             " device op launches");
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        restore_states_full_rank(rs, st);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "batch graph post-capture sync");
    });
    check_errors("batch graph post-capture restore");
    return true;
}

void DeviceQwen4Executor::Impl::run_batch_slots_step(const std::vector<int>& slotv,
                                                     const std::vector<int>& ids,
                                                     const std::vector<int>& positions,
                                                     std::vector<float>& out_logits,
                                                     std::vector<float>* multi_out) {
    const int B = static_cast<int>(slotv.size());
    int row_slot[kMaxBatch];
    bool identity = (batch_bucket > 0 && !pair_graph && B == batch_bucket);
    if (identity) {
        for (int b = 0; b < B; ++b) {
            if (slotv[static_cast<size_t>(b)] != b) identity = false;
        }
    }
    const bool use_graph = graph_active && identity;
    for (int b = 0; b < B; ++b)
        row_slot[b] = use_graph ? b : slotv[static_cast<size_t>(b)];

    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (aclrtSynchronizeStream(tp.stream(r)) != ACL_SUCCESS)
            fail(rs, "pre-batch-slot sync");
    });
    check_errors("pre-batch-slot sync");
    prepare_batch_slots_host(slotv, ids, positions, ple_enabled);
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        if (!rs.embed_stage.copy_h2d_async(
                embed_host.data(),
                static_cast<size_t>(B) * static_cast<size_t>(W) * 2u, st) ||
            !rs.rope_mat.copy_h2d_async(
                rope_host.data(),
                static_cast<size_t>(B) * static_cast<size_t>(hd_q) *
                    static_cast<size_t>(hd_q) * 2u,
                st)) {
            fail(rs, "batch-slot staging h2d");
            return;
        }
        if (ple_enabled &&
            !rs.ple_emb_dev.copy_h2d_async(
                ple_emb_host.data(),
                static_cast<size_t>(B) * static_cast<size_t>(H) * 2u, st)) {
            fail(rs, "batch-slot ple staging h2d");
            return;
        }
        if (!rs.attn_mask_dev.copy_h2d_async(
                attn_mask_host.data(),
                static_cast<size_t>(B) * static_cast<size_t>(G_q) *
                    static_cast<size_t>(max_seq) * 4u,
                st) ||
            !rs.kv_idx_i32.copy_h2d_async(
                kv_idx_host.data(),
                static_cast<size_t>(B) * static_cast<size_t>(nkv_local) * 3u * 4u, st) ||
            !rs.gconv_idx_slot_i32.copy_h2d_async(
                gconv_idx_host.data(), static_cast<size_t>(B) * 4u, st) ||
            !rs.gdn_sidx_slot_i32.copy_h2d_async(
                gdn_sidx_host.data(), static_cast<size_t>(B) * 4u, st)) {
            fail(rs, "batch-slot staging indices h2d");
            return;
        }
    });
    check_errors("batch-slot staging h2d");

    if (use_graph) {
        if (!ensure_batch_graph(B))
            throw std::runtime_error("qwen4_device: batch graph capture failed");
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            if (!rs.graphB.replay(st)) {
                fail(rs, "batch graph replay");
                return;
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                fail(rs, "batch graph replay sync");
                return;
            }
            if (!rs.logits_local.copy_d2h(
                    rs.host_logits_h.data(),
                    static_cast<size_t>(B) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                fail(rs, "batch logits d2h");
                return;
            }
            if (multi_out &&
                !rs.stack_buf[rs.stack_cur].copy_d2h(
                    rs.host_stack_h.data(),
                    static_cast<size_t>(B) * static_cast<size_t>(W) * 2u))
                fail(rs, "batch stack d2h");
        });
        check_errors("batch graph replay");
    } else {
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            if (!w4a8_full_body_B(rs, r, B, row_slot, st, tp.workspace(r))) {
                rs.err = true;
                return;
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                fail(rs, "batch eager sync");
                return;
            }
            if (!rs.logits_local.copy_d2h(
                    rs.host_logits_h.data(),
                    static_cast<size_t>(B) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                fail(rs, "batch logits d2h");
                return;
            }
            if (multi_out &&
                !rs.stack_buf[rs.stack_cur].copy_d2h(
                    rs.host_stack_h.data(),
                    static_cast<size_t>(B) * static_cast<size_t>(W) * 2u))
                fail(rs, "batch stack d2h");
        });
        check_errors("batch eager");
    }
    out_logits.assign(static_cast<size_t>(B) * static_cast<size_t>(vocab_total), 0.0f);
    for (int r = 0; r < world; ++r) {
        const RankState& rs = *ranks[r];
        for (int b = 0; b < B; ++b) {
            float* dst = out_logits.data() +
                         static_cast<size_t>(b) * static_cast<size_t>(vocab_total) +
                         static_cast<size_t>(rs.vocab_off);
            const uint16_t* src =
                rs.host_logits_h.data() + static_cast<size_t>(b) * static_cast<size_t>(rs.vocab_l);
            for (int i = 0; i < rs.vocab_l; ++i) dst[i] = h2f(src[i]);
        }
    }
    if (multi_out) {
        multi_out->assign(static_cast<size_t>(B) * static_cast<size_t>(W), 0.0f);
        const RankState& rs0 = *ranks[0];
        for (size_t i = 0; i < static_cast<size_t>(B) * static_cast<size_t>(W); ++i)
            (*multi_out)[i] = h2f(rs0.host_stack_h[i]);
    }
    for (int b = 0; b < B; ++b) {
        const int slot = slotv[static_cast<size_t>(b)];
        const int pos = positions[static_cast<size_t>(b)];
        auto& sv = slot_seq_ids[static_cast<size_t>(slot)];
        if (static_cast<int>(sv.size()) > pos) sv.resize(static_cast<size_t>(pos));
        while (static_cast<int>(sv.size()) < pos) sv.push_back(eos_token);
        sv.push_back(ids[static_cast<size_t>(b)]);
        slot_seq_len[static_cast<size_t>(slot)] = pos + 1;
    }
    if (profile && ranks[0]) {
        const RankState& rs0 = *ranks[0];
        last_prof.hc_ms += rs0.prof[0] + rs0.prof[10];
        last_prof.gdn_ms += rs0.prof[1];
        last_prof.qsa_ms += rs0.prof[2];
        last_prof.ple_ms += rs0.prof[3];
        last_prof.sync_ms += rs0.prof[4];
        last_prof.head_ms += rs0.prof[5];
        if (moe_w4a8) last_prof.moe_ms += rs0.prof[6];
    }
}

void DeviceQwen4Executor::Impl::run_batch_forward(const std::vector<int>& ids, int pos0, int Tb,
                                                  bool all_logits, std::vector<float>* out_logits,
                                                  std::vector<float>* multi_out,
                                                  bool record_checkpoints,
                                                  std::vector<int>* argmax_out) {
    // Rollback state (alt_gconv/alt_gdn/alt_ple_hist) is captured inside the
    // batched body on every T=2 run, so record_checkpoints needs no extra work.
    (void)record_checkpoints;
    const bool dev_argmax = (argmax_out != nullptr) && (out_logits == nullptr) && all_logits;
    const int max_pos = pos0 + Tb - 1;
    const int Sm_graph =
        (pair_kv_window > 0 && pair_kv_window < max_seq) ? pair_kv_window : max_seq;
    const bool use_graph = graph_active && has_bucket2 && t2_graph && (max_pos < Sm_graph);
    int Sm_eff = max_seq;
    if (use_graph) {
        Sm_eff = Sm_graph;
    } else {
        Sm_eff = ((max_pos + 1 + 63) / 64) * 64;
        if (Sm_eff < 64) Sm_eff = 64;
        if (Sm_eff > max_seq) Sm_eff = max_seq;
    }
    // Pre-sync allows the host staging buffers to be refreshed safely.
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (aclrtSynchronizeStream(tp.stream(r)) != ACL_SUCCESS) fail(rs, "pre-batch sync");
    });
    check_errors("pre-batch sync");
    prepare_batch_host(ids, pos0, Tb, ple_enabled, Sm_eff);
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        if (!rs.embed_stage.copy_h2d_async(embed_host.data(),
                                           static_cast<size_t>(Tb) * static_cast<size_t>(W) * 2u,
                                           st)) {
            fail(rs, "staging embed h2d T");
            return;
        }
        if (!rs.rope_cs.copy_h2d_async(rope_cs_host.data(),
                                       static_cast<size_t>(Tb) * 64u * 2u, st)) {
            fail(rs, "staging rope_cs h2d T");
            return;
        }
        if (!(qm_fused_env_enabled() && G_q == 8 && nkv_local == 1 && hd_q == 256 &&
              rope_dim == 64) &&
            !rs.rope_mat.copy_h2d_async(
                rope_host.data(),
                static_cast<size_t>(Tb) * static_cast<size_t>(hd_q) *
                    static_cast<size_t>(hd_q) * 2u,
                st)) {
            fail(rs, "staging rope h2d T");
            return;
        }
        if (ple_enabled &&
            !rs.ple_emb_dev.copy_h2d_async(
                ple_emb_host.data(),
                static_cast<size_t>(Tb) * static_cast<size_t>(H) * 2u, st)) {
            fail(rs, "staging ple emb h2d T");
            return;
        }
        if (!rs.attn_mask_dev.copy_h2d_async(
                attn_mask_host.data(),
                static_cast<size_t>(Tb) * static_cast<size_t>(G_q) *
                    static_cast<size_t>(Sm_eff) * 4u,
                st)) {
            fail(rs, "staging mask h2d T");
            return;
        }
        if (!rs.kv_idx_i32.copy_h2d_async(
                kv_idx_host.data(),
                static_cast<size_t>(Tb) * static_cast<size_t>(nkv_local) * 3u * 4u, st)) {
            fail(rs, "staging kv idx h2d T");
            return;
        }
    });
    check_errors("staging h2d T");
    // Phase 5B rollback state is maintained inside the batched body itself
    // (alt_gconv/alt_gdn/alt_ple_hist hold the post-token-0 state for keep=1;
    // the live state is post-token-1 for keep=2), so no per-verify state
    // snapshot copies are needed here.
    if (use_graph) {
        bool need_capture = false;
        for (int r = 0; r < world; ++r) {
            if (ranks[r] && (!ranks[r]->graph2_valid || ranks[r]->graph2_T != Tb))
                need_capture = true;
        }
        if (need_capture) {
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                if (rs.graph2_valid) {
                    rs.graph2.destroy();
                    rs.graph2_valid = false;
                    rs.graph2_T = 0;
                }
                // Phase 12A: keep graph2 & graphP mutually exclusive so {verify, graphM} <= 2 graphs.
                if (rs.graphP_valid) {
                    rs.graphP.destroy();
                    rs.graphP_valid = false;
                    rs.graphP_G = 0;
                    rs.graphP_steps = 0;
                }
                snapshot_states_rank(rs, tp.stream(r));
            });
            check_errors("T2 graph snapshot");
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                if (!w4a8_full_body_T(rs, r, Tb, Sm_graph, st, tp.workspace(r)))
                    rs.err = true;
            });
            check_errors("T2 graph warmup");
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                    fail(rs, "T2 graph warmup sync");
                    return;
                }
                restore_states_rank(rs, st);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
                    fail(rs, "T2 graph restore sync");
            });
            check_errors("T2 graph warmup restore");
            const double t_cap0 = now_ms();
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                g_op_launches = 0;
                if (!rs.graph2.begin_capture(tp.stream(r))) fail(rs, "T2 graph begin_capture");
            });
            check_errors("T2 graph begin_capture");
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                if (!w4a8_full_body_T(rs, r, Tb, Sm_graph, st, tp.workspace(r)))
                    rs.err = true;
            });
            check_errors("T2 graph capture body");
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                if (!rs.graph2.end_capture(tp.stream(r))) {
                    fail(rs, "T2 graph end_capture");
                    return;
                }
                rs.captured_ops2 = g_op_launches;
                rs.graph2_has_topk = topk_in_graph && !argmax_dev_disabled.load();
                rs.graph2_T = Tb;
                rs.graph2_valid = true;
            });
            check_errors("T2 graph end_capture");
            LOG_INFO(std::string("qwen4_device: T=") + std::to_string(Tb) +
                     " (Sm=" + std::to_string(Sm_graph) + ") ACLGraph captured per rank in " +
                     std::to_string(static_cast<long long>(now_ms() - t_cap0)) + " ms, " +
                     std::to_string(ranks[0] ? ranks[0]->captured_ops2 : 0ull) +
                     " device op launches" +
                     (ranks[0] && ranks[0]->graph2_has_topk ? " (with in-graph topk)" : ""));
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                restore_states_rank(rs, st);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
                    fail(rs, "T2 graph post-capture sync");
            });
            check_errors("T2 graph post-capture restore");
        }
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            rs.argmax_call_ok = false;
            rs.argmax_full_copied = false;
            if (!rs.graph2.replay(st)) {
                fail(rs, "T2 graph replay");
                return;
            }
            bool topk_enqueued = false;
            if (dev_argmax && !argmax_dev_disabled.load()) {
                if (rs.graph2_has_topk) {
                    topk_enqueued = true;
                } else if (op_topk_last(st, tp.workspace(r), rs.logits_local.ptr(),
                                        rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), Tb,
                                        rs.vocab_l, 2, ACL_FLOAT16)) {
                    topk_enqueued = true;
                } else {
                    argmax_dev_disabled.store(true);
                }
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                fail(rs, "T2 graph replay sync");
                return;
            }
            if (topk_enqueued) {
                if (!rs.logits_topk_val.copy_d2h(rs.host_logits_topk_val.data(),
                                                 static_cast<size_t>(Tb) * 2u * 2u) ||
                    !rs.logits_topk_idx.copy_d2h(rs.host_logits_topk_idx.data(),
                                                 static_cast<size_t>(Tb) * 2u * 8u)) {
                    fail(rs, "T2 topk d2h");
                    return;
                }
                rs.argmax_call_ok = true;
            } else {
                if (!rs.logits_local.copy_d2h(
                        rs.host_logits_h.data(),
                        static_cast<size_t>(Tb) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                    fail(rs, "logits d2h T");
                    return;
                }
                rs.argmax_full_copied = true;
            }
            if (multi_out &&
                !rs.stack_buf[rs.stack_cur].copy_d2h(
                    rs.host_stack_h.data(),
                    static_cast<size_t>(Tb) * static_cast<size_t>(W) * 2u)) {
                fail(rs, "stack d2h T");
            }
        });
        check_errors("T2 graph replay");
    } else {
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            rs.argmax_call_ok = false;
            rs.argmax_full_copied = false;
            if (!w4a8_full_body_T(rs, r, Tb, Sm_eff, st, tp.workspace(r))) {
                rs.err = true;
                return;
            }
            bool topk_enqueued = false;
            if (dev_argmax && !argmax_dev_disabled.load()) {
                if (topk_in_graph && Tb >= 2 && Tb <= 8) {
                    topk_enqueued = true;
                } else if (op_topk_last(st, tp.workspace(r), rs.logits_local.ptr(),
                                        rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), Tb,
                                        rs.vocab_l, 2, ACL_FLOAT16)) {
                    topk_enqueued = true;
                } else {
                    argmax_dev_disabled.store(true);
                }
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                fail(rs, "batch eager sync");
                return;
            }
            if (topk_enqueued) {
                if (!rs.logits_topk_val.copy_d2h(rs.host_logits_topk_val.data(),
                                                 static_cast<size_t>(Tb) * 2u * 2u) ||
                    !rs.logits_topk_idx.copy_d2h(rs.host_logits_topk_idx.data(),
                                                 static_cast<size_t>(Tb) * 2u * 8u)) {
                    fail(rs, "batch topk d2h");
                    return;
                }
                rs.argmax_call_ok = true;
            } else {
                if (!rs.logits_local.copy_d2h(
                        rs.host_logits_h.data(),
                        static_cast<size_t>(Tb) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                    fail(rs, "logits d2h T");
                    return;
                }
                rs.argmax_full_copied = true;
            }
            if (multi_out &&
                !rs.stack_buf[rs.stack_cur].copy_d2h(
                    rs.host_stack_h.data(),
                    static_cast<size_t>(Tb) * static_cast<size_t>(W) * 2u)) {
                fail(rs, "stack d2h T");
            }
        });
        check_errors("batch eager");
    }
    if (profile && ranks[0]) {
        const RankState& rs0 = *ranks[0];
        last_prof.hc_ms += rs0.prof[0] + rs0.prof[10];
        last_prof.gdn_ms += rs0.prof[1];
        last_prof.qsa_ms += rs0.prof[2];
        last_prof.ple_ms += rs0.prof[3];
        last_prof.sync_ms += rs0.prof[4];
        last_prof.head_ms += rs0.prof[5];
        if (moe_w4a8) last_prof.moe_ms += rs0.prof[6];
    }
    if (dev_argmax && argmax_out) {
        const double ta0 = profile ? now_ms() : 0.0;
        bool all_ok = true;
        for (int r = 0; r < world; ++r)
            if (!ranks[r] || !ranks[r]->argmax_call_ok) all_ok = false;
        bool merged = false;
        if (all_ok) {
            std::vector<const uint16_t*> tv(static_cast<size_t>(world));
            std::vector<const int64_t*> ti(static_cast<size_t>(world));
            std::vector<int> vl(static_cast<size_t>(world)), vo(static_cast<size_t>(world));
            for (int r = 0; r < world; ++r) {
                const RankState& rs = *ranks[r];
                vl[static_cast<size_t>(r)] = rs.vocab_l;
                vo[static_cast<size_t>(r)] = rs.vocab_off;
                tv[static_cast<size_t>(r)] = rs.host_logits_topk_val.data();
                ti[static_cast<size_t>(r)] = rs.host_logits_topk_idx.data();
            }
            merged = detail::merge_topk_argmax(Tb, world, vl.data(), vo.data(), tv.data(),
                                               ti.data(), *argmax_out);
        }
        if (!merged) {
            bool need_copy = false;
            for (int r = 0; r < world; ++r)
                if (!ranks[r] || !ranks[r]->argmax_full_copied) need_copy = true;
            if (need_copy) {
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err || rs.argmax_full_copied) return;
                    if (!rs.logits_local.copy_d2h(
                            rs.host_logits_h.data(),
                            static_cast<size_t>(Tb) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                        fail(rs, "T2 argmax fallback logits d2h");
                        return;
                    }
                    rs.argmax_full_copied = true;
                });
                check_errors("T2 argmax fallback logits d2h");
            }
            host_logits_argmax(Tb, *argmax_out);
        }
        if (merged) last_prof.argmax_dev_calls += 1.0;
        else last_prof.argmax_fallback_calls += 1.0;
        if (profile) last_prof.argmax_ms += now_ms() - ta0;
    }
    if (out_logits) {
        if (all_logits) {
            out_logits->assign(static_cast<size_t>(Tb) * static_cast<size_t>(vocab_total), 0.0f);
            for (int r = 0; r < world; ++r) {
                const RankState& rs = *ranks[r];
                for (int t = 0; t < Tb; ++t) {
                    float* dst = out_logits->data() +
                                 static_cast<size_t>(t) * static_cast<size_t>(vocab_total) +
                                 rs.vocab_off;
                    const uint16_t* src =
                        rs.host_logits_h.data() + static_cast<size_t>(t) * rs.vocab_l;
                    for (int i = 0; i < rs.vocab_l; ++i) dst[i] = h2f(src[i]);
                }
            }
        } else {
            out_logits->assign(static_cast<size_t>(vocab_total), 0.0f);
            const int tlast = Tb - 1;
            for (int r = 0; r < world; ++r) {
                const RankState& rs = *ranks[r];
                float* dst = out_logits->data() + rs.vocab_off;
                const uint16_t* src =
                    rs.host_logits_h.data() + static_cast<size_t>(tlast) * rs.vocab_l;
                for (int i = 0; i < rs.vocab_l; ++i) dst[i] = h2f(src[i]);
            }
        }
    }
    if (multi_out) {
        multi_out->assign(static_cast<size_t>(Tb) * static_cast<size_t>(W), 0.0f);
        const RankState& rs0 = *ranks[0];
        for (size_t i = 0; i < static_cast<size_t>(Tb) * static_cast<size_t>(W); ++i)
            (*multi_out)[i] = h2f(rs0.host_stack_h[i]);
    }
    for (int t = 0; t < Tb; ++t) slot_seq_ids[0].push_back(ids[static_cast<size_t>(t)]);
    slot_seq_len[0] = pos0 + Tb;
}

void DeviceQwen4Executor::Impl::step_token(int token, int pos, bool compute_head,
                                           bool capture_multi,
                                           std::vector<float>* out_logits_row, float* multi_out,
                                           int ckpt_slot) {
    // Wait for the previous token (if any) so host staging buffers can be
    // refreshed safely and any D2H copies are complete.
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        if (aclrtSynchronizeStream(tp.stream(r)) != ACL_SUCCESS) fail(rs, "pre-token sync");
    });
    check_errors("pre-token sync");

    prepare_token_host(token, pos, ple_enabled);

    // Refresh fixed-address device staging buffers via async H2D (always
    // outside any captured graph).
    tp.run_all([&](int r) {
        RankState& rs = *ranks[r];
        if (rs.err) return;
        aclrtStream st = tp.stream(r);
        if (!rs.embed_stage.copy_h2d_async(embed_host.data(), static_cast<size_t>(W) * 2u, st)) {
            fail(rs, "staging embed h2d");
            return;
        }
        if (!rs.rope_mat.copy_h2d_async(
                rope_host.data(),
                static_cast<size_t>(hd_q) * static_cast<size_t>(hd_q) * 2u, st)) {
            fail(rs, "staging rope h2d");
            return;
        }
        if (ple_enabled) {
            if (!rs.ple_emb_dev.copy_h2d_async(ple_emb_host.data(), static_cast<size_t>(H) * 2u,
                                               st)) {
                fail(rs, "staging ple emb h2d");
                return;
            }
        }
        if (!rs.attn_mask_dev.copy_h2d_async(
                attn_mask_host.data(),
                static_cast<size_t>(G_q) * static_cast<size_t>(max_seq) * 4u, st)) {
            fail(rs, "staging mask h2d");
            return;
        }
        if (!rs.kv_idx_i32.copy_h2d_async(
                kv_idx_host.data(), static_cast<size_t>(nkv_local) * 3u * 4u, st)) {
            fail(rs, "staging kv idx h2d");
            return;
        }
    });
    check_errors("staging h2d");

    if (moe_w4a8) {
        if (graph_active && has_bucket1) {
            bool need_capture = false;
            for (int r = 0; r < world; ++r) {
                if (ranks[r] && !ranks[r]->graph_valid) need_capture = true;
            }
            if (need_capture) {
                // Snapshot recurrent/PLE state, run one eager warm-up body so
                // every op workspace/executor is initialized, restore state,
                // then capture one fixed-shape T=1 graph per rank.
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    snapshot_states_rank(rs, tp.stream(r));
                });
                check_errors("graph snapshot");
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    aclrtStream st = tp.stream(r);
                    if (!w4a8_full_body(rs, r, pos, st, tp.workspace(r))) rs.err = true;
                });
                check_errors("graph warmup");
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    aclrtStream st = tp.stream(r);
                    if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                        fail(rs, "graph warmup sync");
                        return;
                    }
                    restore_states_rank(rs, st);
                    if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "graph restore sync");
                });
                check_errors("graph warmup restore");
                const double t_cap0 = now_ms();
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    g_op_launches = 0;
                    if (!rs.graph.begin_capture(tp.stream(r))) fail(rs, "graph begin_capture");
                });
                check_errors("graph begin_capture");
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    aclrtStream st = tp.stream(r);
                    if (!w4a8_full_body(rs, r, pos, st, tp.workspace(r))) rs.err = true;
                });
                check_errors("graph capture body");
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    if (!rs.graph.end_capture(tp.stream(r))) {
                        fail(rs, "graph end_capture");
                        return;
                    }
                    rs.captured_ops = g_op_launches;
                    rs.graph_valid = true;
                });
                check_errors("graph end_capture");
                LOG_INFO(std::string("qwen4_device: T=1 ACLGraph captured per rank in ") +
                         std::to_string(static_cast<long long>(now_ms() - t_cap0)) + " ms, " +
                         std::to_string(ranks[0] ? ranks[0]->captured_ops : 0ull) +
                         " device op launches");
                // Capture must not have advanced recurrent state; restore once
                // more before the first replay (defensive, cheap, one-time).
                tp.run_all([&](int r) {
                    RankState& rs = *ranks[r];
                    if (rs.err) return;
                    aclrtStream st = tp.stream(r);
                    restore_states_rank(rs, st);
                    if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "graph post-capture sync");
                });
                check_errors("graph post-capture restore");
            }
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                if (!rs.graph.replay(st)) {
                    fail(rs, "graph replay");
                    return;
                }
                if (ckpt_slot >= 0) snapshot_ckpt_rank(rs, ckpt_slot, st);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                    fail(rs, "graph replay sync");
                    return;
                }
                if (compute_head &&
                    !rs.logits_local.copy_d2h(rs.host_logits_h.data(),
                                              static_cast<size_t>(rs.vocab_l) * 2u)) {
                    fail(rs, "logits d2h");
                    return;
                }
                if (capture_multi &&
                    !rs.stack_buf[rs.stack_cur].copy_d2h(rs.host_stack_h.data(),
                                                         static_cast<size_t>(W) * 2u)) {
                    fail(rs, "stack d2h");
                    return;
                }
            });
            check_errors("graph replay");
        } else {
            // Eager W4A8 path (PROTO_ACLGRAPH=0, profiling/debug, or env off).
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                if (!w4a8_full_body(rs, r, pos, st, tp.workspace(r))) {
                    rs.err = true;
                } else if (ckpt_slot >= 0) {
                    snapshot_ckpt_rank(rs, ckpt_slot, st);
                }
            });
            check_errors("eager body");
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                    fail(rs, "eager sync");
                    return;
                }
                if (compute_head &&
                    !rs.logits_local.copy_d2h(rs.host_logits_h.data(),
                                              static_cast<size_t>(rs.vocab_l) * 2u)) {
                    fail(rs, "logits d2h");
                    return;
                }
                if (capture_multi &&
                    !rs.stack_buf[rs.stack_cur].copy_d2h(rs.host_stack_h.data(),
                                                         static_cast<size_t>(W) * 2u)) {
                    fail(rs, "stack d2h");
                    return;
                }
            });
            check_errors("eager output");
        }
    } else {
        // ---- Phase 2 CPU MoE fallback path (forced eager, host PLE) --------
        tp.run_all([&](int r) {
            RankState& rs = *ranks[r];
            if (rs.err) return;
            aclrtStream st = tp.stream(r);
            DevWorkspace& ws = tp.workspace(r);
            if (!op_muls(st, ws, rs.embed_stage.ptr(), 1.0f, rs.stack_buf[0].ptr(),
                         {static_cast<int64_t>(W)}, ACL_FLOAT16)) {
                fail(rs, "prologue embed copy");
                return;
            }
            rs.stack_cur = 0;
            if (rs.profile) {
        std::fill(rs.prof, rs.prof + 40, 0.0);
        std::fill(rs.prof_ops, rs.prof_ops + 40, 0.0);
        rs.prof_op_snap = g_op_launches;
        rs.prof_op_start = g_op_launches;
    }
        });
        check_errors("prologue");

        for (int L = 0; L < text_layers; ++L) {
            const bool is_qsa = layer_qsa_idx[static_cast<size_t>(L)] >= 0;
            const int li = is_qsa ? layer_qsa_idx[static_cast<size_t>(L)]
                                  : layer_gdn_idx[static_cast<size_t>(L)];
            const int pidx = layer_ple_idx[static_cast<size_t>(L)];
            const bool has_ple = pidx >= 0;
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                DevWorkspace& ws = tp.workspace(r);
                double prev = rs.profile ? now_ms() : 0.0;
                if (has_ple) {
                    if (!ple_inject_rank(rs, r, pidx, st, ws)) return;
                    prof_mark(rs, st, 3, prev);
                }
                if (!hc_read(rs, st, ws, rs.hc_attn[static_cast<size_t>(L)], true,
                             rs.stack_buf[rs.stack_cur].ptr(), rs.hc_mixed.ptr(),
                             rs.inject_buf.ptr()))
                    return;
                if (debug_stats && r == 0 && !rs.err) {
                    dbg_add_dev(rs.hc_mixed, static_cast<size_t>(H), st,
                                d_attn_mixed[static_cast<size_t>(L)]);
                    dbg_add_dev(rs.inject_buf, static_cast<size_t>(S), st,
                                d_attn_inject[static_cast<size_t>(L)]);
                }
                prof_mark(rs, st, 0, prev);
                if (is_qsa) {
                    if (!qsa_forward(rs, r, li, rs.hc_mixed.ptr(), st, ws)) return;
                    prof_mark(rs, st, 2, prev);
                } else {
                    if (!gdn_forward(rs, r, li, rs.hc_mixed.ptr(), st, ws)) return;
                    prof_mark(rs, st, 1, prev);
                }
                if (debug_stats && r == 0 && !rs.err)
                    dbg_add_dev(rs.y_recv, static_cast<size_t>(H), st,
                                d_mixer_y[static_cast<size_t>(L)]);
                if (!hc_write(rs, st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.y_recv.ptr(),
                              rs.inject_buf.ptr()))
                    return;
                if (debug_stats && r == 0 && !rs.err)
                    dbg_add_dev(rs.stack_buf[rs.stack_cur], static_cast<size_t>(W), st,
                                d_stack_attn[static_cast<size_t>(L)]);
                prof_mark(rs, st, 0, prev);
                if (!hc_read(rs, st, ws, rs.hc_ffn[static_cast<size_t>(L)], true,
                             rs.stack_buf[rs.stack_cur].ptr(), rs.hc_mixed.ptr(),
                             rs.inject_buf.ptr()))
                    return;
                if (debug_stats && r == 0 && !rs.err)
                    dbg_add_dev(rs.hc_mixed, static_cast<size_t>(H), st,
                                d_ffn_mixed[static_cast<size_t>(L)]);
                prof_mark(rs, st, 0, prev);
                if (!rs.hc_mixed.copy_d2h_async(rs.host_mixed_h.data(),
                                                static_cast<size_t>(H) * 2u, st)) {
                    fail(rs, "hc mixed d2h");
                    return;
                }
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                    fail(rs, "phase1 sync");
                    return;
                }
                prof_mark(rs, st, 4, prev);
            });
            check_errors("phase1");
            const RankState& rs0 = *ranks[0];
            for (int i = 0; i < H; ++i)
                moe_x_f32[static_cast<size_t>(i)] = h2f(rs0.host_mixed_h[static_cast<size_t>(i)]);
            const double tm0 = profile ? now_ms() : 0.0;
            moe_cpu_layer(static_cast<uint32_t>(L), moe_x_f32.data(), moe_y_f32.data());
            const double tm1 = profile ? now_ms() : 0.0;
            if (profile) last_prof.moe_ms += tm1 - tm0;
            if (debug_stats) {
                for (int i = 0; i < H; ++i)
                    d_moe_y[static_cast<size_t>(L)].add_value(moe_y_f32[static_cast<size_t>(i)]);
            }
            for (int i = 0; i < H; ++i)
                moe_y_f16[static_cast<size_t>(i)] = f2h(moe_y_f32[static_cast<size_t>(i)]);
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                DevWorkspace& ws = tp.workspace(r);
                double prev = rs.profile ? now_ms() : 0.0;
                if (!rs.moe_y_dev.copy_h2d_async(moe_y_f16.data(),
                                                 static_cast<size_t>(H) * 2u, st)) {
                    fail(rs, "moe y h2d");
                    return;
                }
                if (!hc_write(rs, st, ws, rs.stack_buf[rs.stack_cur].ptr(), rs.moe_y_dev.ptr(),
                              rs.inject_buf.ptr()))
                    return;
                if (debug_stats && r == 0 && !rs.err)
                    dbg_add_dev(rs.stack_buf[rs.stack_cur], static_cast<size_t>(W), st,
                                d_stack_moe[static_cast<size_t>(L)]);
                prof_mark(rs, st, 0, prev);
            });
            check_errors("phase2");
        }
        if (ckpt_slot >= 0) {
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                snapshot_ckpt_rank(rs, ckpt_slot, st);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "ckpt sync");
            });
            check_errors("checkpoint");
        }
        if (compute_head || capture_multi) {
            tp.run_all([&](int r) {
                RankState& rs = *ranks[r];
                if (rs.err) return;
                aclrtStream st = tp.stream(r);
                DevWorkspace& ws = tp.workspace(r);
                double prev = rs.profile ? now_ms() : 0.0;
                if (compute_head) {
                    if (!hc_read(rs, st, ws, rs.output_hc, false,
                                 rs.stack_buf[rs.stack_cur].ptr(), rs.final_h.ptr(), nullptr))
                        return;
                    if (debug_stats && r == 0 && !rs.err)
                        dbg_add_dev(rs.final_h, static_cast<size_t>(H), st, d_final);
                    prof_mark(rs, st, 10, prev);
                    if (!matmul_run(rs, st, ws, rs.head, rs.final_h.ptr(),
                                    rs.logits_local.ptr(), 1))
                        return;
                    if (!rs.logits_local.copy_d2h_async(
                            rs.host_logits_h.data(), static_cast<size_t>(rs.vocab_l) * 2u, st)) {
                        fail(rs, "logits d2h");
                        return;
                    }
                    prof_mark(rs, st, 5, prev);
                }
                if (capture_multi) {
                    if (!rs.stack_buf[rs.stack_cur].copy_d2h_async(
                            rs.host_stack_h.data(), static_cast<size_t>(W) * 2u, st)) {
                        fail(rs, "stack d2h");
                        return;
                    }
                }
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) fail(rs, "final sync");
                prof_mark(rs, st, 4, prev);
            });
            check_errors("final");
        }
    }

    if (compute_head && out_logits_row) {
        out_logits_row->assign(static_cast<size_t>(vocab_total), 0.0f);
        for (int r = 0; r < world; ++r) {
            const RankState& rs = *ranks[r];
            const size_t base = static_cast<size_t>(rs.vocab_off);
            for (int i = 0; i < rs.vocab_l; ++i) {
                (*out_logits_row)[base + static_cast<size_t>(i)] =
                    h2f(rs.host_logits_h[static_cast<size_t>(i)]);
            }
        }
    }
    if (capture_multi && multi_out) {
        const RankState& rs0 = *ranks[0];
        for (int i = 0; i < W; ++i)
            multi_out[i] = h2f(rs0.host_stack_h[static_cast<size_t>(i)]);
    }
    if (profile && ranks[0]) {
        const RankState& rs0 = *ranks[0];
        last_prof.hc_ms += rs0.prof[0] + rs0.prof[10];
        last_prof.gdn_ms += rs0.prof[1];
        last_prof.qsa_ms += rs0.prof[2];
        last_prof.ple_ms += rs0.prof[3];
        last_prof.sync_ms += rs0.prof[4];
        last_prof.head_ms += rs0.prof[5];
        if (moe_w4a8) last_prof.moe_ms += rs0.prof[6];
    }
}

#else  // !PROTO_HAS_ASCEND

struct DeviceQwen4Executor::Impl {
    Impl(Qwen4Weights&, const DeviceQwen4Options&) {
        throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
    }
};

#endif  // PROTO_HAS_ASCEND

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

DeviceQwen4Options DeviceQwen4Options::from_env() {
    DeviceQwen4Options o;
    if (const char* e = std::getenv("PROTO_TP")) {
        if (*e) o.tp = std::atoi(e);
    }
    if (const char* e = std::getenv("PROTO_DENSE_W8A8")) {
        o.dense_w8a8 = !(e[0] == '0' && e[1] == '\0');
    }
    if (const char* e = std::getenv("PROTO_HC_W8A8")) {
        o.hc_w8a8 = !(e[0] == '0' && e[1] == '\0');
    }
    if (const char* e = std::getenv("PROTO_OUT_W8A8")) {
        o.out_w8a8 = !(e[0] == '0' && e[1] == '\0');
    }
    if (const char* e = std::getenv("PROTO_SHARED_W8A8")) {
        o.shared_w8a8 = !(e[0] == '0' && e[1] == '\0');
    }
    if (const char* e = std::getenv("PROTO_MOE_W4A8")) {
        o.moe_w4a8 = !(e[0] == '0' && e[1] == '\0');
    }
    if (const char* e = std::getenv("PROTO_ACLGRAPH")) {
        o.aclgraph = !(e[0] == '0' && e[1] == '\0');
    }
    if (const char* e = std::getenv("PROTO_DEVICE_MAX_SEQ")) {
        const int v = std::atoi(e);
        if (v > 0) o.max_seq_len = v;
    }
    if (const char* e = std::getenv("PROTO_SLOTS")) {
        const int v = std::atoi(e);
        if (v > 0) o.slots = v;
    }
    if (const char* e = std::getenv("PROTO_KV_DTYPE")) {
        if (*e) o.kv_dtype = e;
    }
    if (const char* e = std::getenv("PROTO_PLE_BACKEND")) {
        if (*e) o.ple_backend = e;
    }
    return o;
}

DeviceQwen4Executor::DeviceQwen4Executor(Qwen4Weights& weights,
                                         const DeviceQwen4Options& opts)
    : impl_(std::make_unique<Impl>(weights, opts)) {}

DeviceQwen4Executor::~DeviceQwen4Executor() = default;

#ifdef PROTO_HAS_ASCEND
bool DeviceQwen4Executor::ok() const { return impl_ && impl_->ok_flag; }
int DeviceQwen4Executor::world_size() const { return impl_ ? impl_->world : 0; }
const Qwen4Config& DeviceQwen4Executor::config() const { return impl_->cfg; }
int DeviceQwen4Executor::seq_len() const {
    return (impl_ && !impl_->slot_seq_len.empty()) ? impl_->slot_seq_len[0] : 0;
}
bool DeviceQwen4Executor::mtp_available() const {
    return impl_ && impl_->ok_flag && impl_->mtp_enabled;
}
const DeviceQwen4Executor::StageProfile& DeviceQwen4Executor::last_profile() const {
    return impl_->last_prof;
}

void DeviceQwen4Executor::reset() {
    if (!impl_) return;
    impl_->zero_and_reset();
}

std::vector<float> DeviceQwen4Executor::forward(const std::vector<int>& token_ids,
                                                int pos_offset) {
    return forward_ex(token_ids, pos_offset, false, nullptr, false);
}

std::vector<float> DeviceQwen4Executor::forward_ex(const std::vector<int>& token_ids,
                                                   int pos_offset, bool all_logits,
                                                   std::vector<float>* multi_hidden_out,
                                                   bool record_checkpoints) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    int& im_seq_len = im.slot_seq_len[0];
    std::vector<int>& im_seq_ids = im.slot_seq_ids[0];
    const int T = static_cast<int>(token_ids.size());
    if (T <= 0) throw std::runtime_error("DeviceQwen4Executor: empty sequence");
    if (record_checkpoints && T > kMaxCkpt) {
        throw std::runtime_error("DeviceQwen4Executor: record_checkpoints supports T<=4");
    }
    const bool incremental = (im_seq_len > 0) && (pos_offset == im_seq_len);
    if (pos_offset != 0 && !incremental) {
        LOG_WARN("qwen4_device: pos_offset != seq_len, full recompute from 0");
    }
    if (!incremental) im.reset_slot_state(0, true);
    const int pos0 = incremental ? im_seq_len : 0;
    if (static_cast<int64_t>(pos0) + T > static_cast<int64_t>(im.max_seq)) {
        throw std::runtime_error("DeviceQwen4Executor: sequence exceeds max_seq_len");
    }
    im.reset_prof();
    im.dbg_reset_stats();
    im.ckpt_T = 0;
    im.ckpt_from_batch = false;
    const double t_start = now_ms();
    std::vector<float> out;
    if (all_logits) {
        out.assign(static_cast<size_t>(T) * static_cast<size_t>(im.vocab_total), 0.0f);
    }
    if (multi_hidden_out) {
        multi_hidden_out->assign(static_cast<size_t>(T) * static_cast<size_t>(im.W), 0.0f);
    }

    // Phase 5B/10C/11B: T=2..5 requests (MTP K=1..4 verify) run through the
    // batched body (ACLGraph bucket when graph_active; eager batched body otherwise).
    const bool use_batch =
        (T >= 2 && T <= 8) && im.t2_batch && im.moe_w4a8 && !im.debug_stats;
    if (use_batch) {
        std::vector<float> bout;
        std::vector<float> bmulti;
        im.run_batch_forward(token_ids, pos0, T, all_logits, &bout,
                             multi_hidden_out ? &bmulti : nullptr, record_checkpoints);
        out = std::move(bout);
        if (multi_hidden_out) *multi_hidden_out = std::move(bmulti);
        if (record_checkpoints) {
            im.ckpt_T = T;
            im.ckpt_from_batch = true;
        }
        im.last_prof.total_ms = now_ms() - t_start;
        im.dbg_print_stats();
        return out;
    }

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const bool is_last = (t == T - 1);
        const bool need_head = all_logits || is_last;
        const bool need_multi = (multi_hidden_out != nullptr);
        std::vector<float> row;
        std::vector<float> multi_tmp(need_multi ? static_cast<size_t>(im.W) : 0, 0.0f);
        im.step_token(token_ids[static_cast<size_t>(t)], pos, need_head, need_multi,
                      need_head ? &row : nullptr, need_multi ? multi_tmp.data() : nullptr,
                      record_checkpoints ? t : -1);
        if (record_checkpoints && im.ple_enabled && !im.moe_w4a8 && im.ranks[0]) {
            im.host_ple_ckpt[static_cast<size_t>(t)] = im.ranks[0]->ple_hist;
        }
        if (all_logits) {
            std::copy(row.begin(), row.end(),
                      out.begin() + static_cast<size_t>(t) * im.vocab_total);
        } else if (is_last) {
            out = std::move(row);
        }
        if (multi_hidden_out) {
            std::copy(multi_tmp.begin(), multi_tmp.end(),
                      multi_hidden_out->begin() + static_cast<size_t>(t) * im.W);
        }
        im_seq_ids.push_back(token_ids[static_cast<size_t>(t)]);
        im_seq_len = pos + 1;
    }
    if (record_checkpoints) im.ckpt_T = T;
    im.last_prof.total_ms = now_ms() - t_start;
    im.dbg_print_stats();
    return out;
}

int DeviceQwen4Executor::slot_capacity() const { return impl_ ? impl_->slots : 0; }
int DeviceQwen4Executor::max_seq_len() const { return impl_ ? impl_->max_seq : 0; }

int DeviceQwen4Executor::slot_seq_len(int slot) const {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (slot < 0 || slot >= im.slots)
        throw std::runtime_error("slot_seq_len: slot out of range");
    return im.slot_seq_len[static_cast<size_t>(slot)];
}

void DeviceQwen4Executor::slot_reset(int slot) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (slot < 0 || slot >= im.slots)
        throw std::runtime_error("slot_reset: slot out of range");
    im.reset_slot_state(slot, false);
}

void DeviceQwen4Executor::set_slot_embed_overrides(int slot, const std::vector<int>& positions,
                                                   const std::vector<float>& embeds_flat) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (slot < 0 || slot >= im.slots)
        throw std::runtime_error("set_slot_embed_overrides: slot out of range");
    if (embeds_flat.size() != positions.size() * static_cast<size_t>(im.H))
        throw std::runtime_error("set_slot_embed_overrides: embeds_flat size mismatch");
    im.slot_embed_ov_data[static_cast<size_t>(slot)] = embeds_flat;
    auto& mp = im.slot_embed_ov_map[static_cast<size_t>(slot)];
    mp.clear();
    mp.reserve(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        mp.emplace_back(positions[i], static_cast<int>(i));
    }
}

void DeviceQwen4Executor::clear_slot_embed_overrides(int slot) {
    Impl& im = *impl_;
    if (!im.ok_flag) return;
    if (slot < 0 || slot >= im.slots) return;
    im.slot_embed_ov_data[static_cast<size_t>(slot)].clear();
    im.slot_embed_ov_map[static_cast<size_t>(slot)].clear();
}

std::string DeviceQwen4Executor::state_fingerprint() const {
    if (!impl_ || !impl_->ok_flag) return "";
    const Impl& im = *impl_;
    const char* pc = std::getenv("PROTO_MOE_W4_PERCHAN");
    const bool perchan = (pc && pc[0] == '1');
    return "qwen4_tp" + std::to_string(im.world) +
           "_H" + std::to_string(im.H) +
           "_L" + std::to_string(im.text_layers) +
           "_kv" + std::string(im.ranks[0] && im.ranks[0]->kv_i8 ? "i8" : "f16") +
           "_pc" + (perchan ? "1" : "0");
}

bool DeviceQwen4Executor::save_slot_snapshot(int slot, SlotStateSnapshot& out, bool include_mtp) {
    if (!impl_ || !impl_->ok_flag) return false;
    Impl& im = *impl_;
    if (slot < 0 || slot >= im.slots) return false;
    const int slen = im.slot_seq_len[static_cast<size_t>(slot)];
    if (slen <= 0 || slen > im.max_seq) return false;
    out = SlotStateSnapshot{};
    out.seq_len = slen;
    out.kv_i8 = im.ranks[0] && im.ranks[0]->kv_i8;
    out.has_mtp = include_mtp && im.ranks[0] && im.ranks[0]->mtp;
    out.fingerprint = state_fingerprint();
    out.token_ids = im.slot_seq_ids[static_cast<size_t>(slot)];
    if (static_cast<int>(out.token_ids.size()) > slen) out.token_ids.resize(static_cast<size_t>(slen));
    out.ranks.resize(static_cast<size_t>(im.world));

    bool ok = true;
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) { ok = false; return; }
        aclrtStream st = im.tp.stream(r);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) { ok = false; return; }
        auto& rb = out.ranks[static_cast<size_t>(r)];
        const size_t gconv_b = static_cast<size_t>(4) * static_cast<size_t>(rs.C_conv_l) * 2u;
        const size_t gdn_b = static_cast<size_t>(rs.nv_l) * static_cast<size_t>(rs.dh) * static_cast<size_t>(rs.dh) * 2u;
        rb.gconv.resize(static_cast<size_t>(rs.n_gdn) * gconv_b);
        rb.gdn.resize(static_cast<size_t>(rs.n_gdn) * gdn_b);
        for (int g = 0; g < rs.n_gdn; ++g) {
            const void* src_c = static_cast<const uint8_t*>(rs.gconv_state[static_cast<size_t>(g)].ptr()) +
                                static_cast<size_t>(slot) * gconv_b;
            const void* src_d = static_cast<const uint8_t*>(rs.gdn_state[static_cast<size_t>(g)].ptr()) +
                                static_cast<size_t>(slot) * gdn_b;
            if (aclrtMemcpyAsync(rb.gconv.data() + static_cast<size_t>(g) * gconv_b, gconv_b, src_c, gconv_b,
                                 ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS ||
                aclrtMemcpyAsync(rb.gdn.data() + static_cast<size_t>(g) * gdn_b, gdn_b, src_d, gdn_b,
                                 ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS) {
                ok = false; return;
            }
        }
        if (im.ple_enabled && rs.moe_w4a8) {
            const size_t ple_b = static_cast<size_t>(im.ple_hist_len) * static_cast<size_t>(im.W) * 4u;
            rb.ple_hist.resize(ple_b);
            const void* src_p = static_cast<const uint8_t*>(rs.ple_d_hist.ptr()) +
                                static_cast<size_t>(slot) * ple_b;
            if (aclrtMemcpyAsync(rb.ple_hist.data(), ple_b, src_p, ple_b,
                                 ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS) {
                ok = false; return;
            }
        }
        const size_t elem_sz = rs.kv_i8 ? 1u : 2u;
        const size_t kv_slice_b = static_cast<size_t>(slen) * static_cast<size_t>(rs.hd_q) * elem_sz;
        const size_t kv_sc_b = static_cast<size_t>(slen) * 2u;
        const size_t n_heads_tot = static_cast<size_t>(rs.n_qsa) * static_cast<size_t>(rs.nkv_l);
        rb.kv_k.resize(n_heads_tot * kv_slice_b);
        rb.kv_v.resize(n_heads_tot * kv_slice_b);
        if (rs.kv_i8) {
            rb.kv_ks.resize(n_heads_tot * kv_sc_b);
            rb.kv_vs.resize(n_heads_tot * kv_sc_b);
        }
        size_t hi = 0;
        for (int q = 0; q < rs.n_qsa; ++q) {
            for (int lkh = 0; lkh < rs.nkv_l; ++lkh, ++hi) {
                const size_t off_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(rs.slots) +
                                        static_cast<size_t>(slot)) * static_cast<size_t>(rs.max_seq);
                const void* pk = static_cast<const uint8_t*>(rs.kv_k[static_cast<size_t>(q)].ptr()) +
                                 off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                const void* pv = static_cast<const uint8_t*>(rs.kv_v[static_cast<size_t>(q)].ptr()) +
                                 off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                if (aclrtMemcpyAsync(rb.kv_k.data() + hi * kv_slice_b, kv_slice_b, pk, kv_slice_b,
                                     ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS ||
                    aclrtMemcpyAsync(rb.kv_v.data() + hi * kv_slice_b, kv_slice_b, pv, kv_slice_b,
                                     ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS) {
                    ok = false; return;
                }
                if (rs.kv_i8) {
                    const void* pks = static_cast<const uint8_t*>(rs.kv_ks[static_cast<size_t>(q)].ptr()) + off_tok * 2u;
                    const void* pvs = static_cast<const uint8_t*>(rs.kv_vs[static_cast<size_t>(q)].ptr()) + off_tok * 2u;
                    if (aclrtMemcpyAsync(rb.kv_ks.data() + hi * kv_sc_b, kv_sc_b, pks, kv_sc_b,
                                         ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS ||
                        aclrtMemcpyAsync(rb.kv_vs.data() + hi * kv_sc_b, kv_sc_b, pvs, kv_sc_b,
                                         ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS) {
                        ok = false; return;
                    }
                }
            }
        }
        if (out.has_mtp && rs.mtp) {
            const size_t mtp_heads = static_cast<size_t>(rs.nkv_l);
            rb.mtp_kv_k.resize(mtp_heads * kv_slice_b);
            rb.mtp_kv_v.resize(mtp_heads * kv_slice_b);
            if (rs.kv_i8) {
                rb.mtp_kv_ks.resize(mtp_heads * kv_sc_b);
                rb.mtp_kv_vs.resize(mtp_heads * kv_sc_b);
            }
            for (int lkh = 0; lkh < rs.nkv_l; ++lkh) {
                const size_t off_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(rs.slots) +
                                        static_cast<size_t>(slot)) * static_cast<size_t>(rs.max_seq);
                const void* pk = static_cast<const uint8_t*>(rs.mtp_kv_k.ptr()) +
                                 off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                const void* pv = static_cast<const uint8_t*>(rs.mtp_kv_v.ptr()) +
                                 off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                if (aclrtMemcpyAsync(rb.mtp_kv_k.data() + static_cast<size_t>(lkh) * kv_slice_b, kv_slice_b, pk, kv_slice_b,
                                     ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS ||
                    aclrtMemcpyAsync(rb.mtp_kv_v.data() + static_cast<size_t>(lkh) * kv_slice_b, kv_slice_b, pv, kv_slice_b,
                                     ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS) {
                    ok = false; return;
                }
                if (rs.kv_i8) {
                    const void* pks = static_cast<const uint8_t*>(rs.mtp_kv_ks.ptr()) + off_tok * 2u;
                    const void* pvs = static_cast<const uint8_t*>(rs.mtp_kv_vs.ptr()) + off_tok * 2u;
                    if (aclrtMemcpyAsync(rb.mtp_kv_ks.data() + static_cast<size_t>(lkh) * kv_sc_b, kv_sc_b, pks, kv_sc_b,
                                         ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS ||
                        aclrtMemcpyAsync(rb.mtp_kv_vs.data() + static_cast<size_t>(lkh) * kv_sc_b, kv_sc_b, pvs, kv_sc_b,
                                         ACL_MEMCPY_DEVICE_TO_HOST, st) != ACL_SUCCESS) {
                        ok = false; return;
                    }
                }
            }
        }
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) ok = false;
    });
    return ok;
}

bool DeviceQwen4Executor::restore_slot_snapshot(int slot, const SlotStateSnapshot& snap) {
    if (!impl_ || !impl_->ok_flag) return false;
    Impl& im = *impl_;
    if (slot < 0 || slot >= im.slots) return false;
    if (snap.seq_len <= 0 || snap.seq_len > im.max_seq) return false;
    if (snap.fingerprint != state_fingerprint()) return false;
    if (static_cast<int>(snap.ranks.size()) != im.world) return false;

    const int slen = snap.seq_len;
    bool ok = true;
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) { ok = false; return; }
        aclrtStream st = im.tp.stream(r);
        const auto& rb = snap.ranks[static_cast<size_t>(r)];
        const size_t gconv_b = static_cast<size_t>(4) * static_cast<size_t>(rs.C_conv_l) * 2u;
        const size_t gdn_b = static_cast<size_t>(rs.nv_l) * static_cast<size_t>(rs.dh) * static_cast<size_t>(rs.dh) * 2u;
        if (rb.gconv.size() != static_cast<size_t>(rs.n_gdn) * gconv_b ||
            rb.gdn.size() != static_cast<size_t>(rs.n_gdn) * gdn_b) {
            ok = false; return;
        }
        for (int g = 0; g < rs.n_gdn; ++g) {
            void* dst_c = static_cast<uint8_t*>(rs.gconv_state[static_cast<size_t>(g)].ptr()) +
                          static_cast<size_t>(slot) * gconv_b;
            void* dst_d = static_cast<uint8_t*>(rs.gdn_state[static_cast<size_t>(g)].ptr()) +
                          static_cast<size_t>(slot) * gdn_b;
            if (aclrtMemcpyAsync(dst_c, gconv_b, rb.gconv.data() + static_cast<size_t>(g) * gconv_b, gconv_b,
                                 ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
                aclrtMemcpyAsync(dst_d, gdn_b, rb.gdn.data() + static_cast<size_t>(g) * gdn_b, gdn_b,
                                 ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
                ok = false; return;
            }
        }
        if (im.ple_enabled && rs.moe_w4a8) {
            const size_t ple_b = static_cast<size_t>(im.ple_hist_len) * static_cast<size_t>(im.W) * 4u;
            if (rb.ple_hist.size() != ple_b) { ok = false; return; }
            void* dst_p = static_cast<uint8_t*>(rs.ple_d_hist.ptr()) + static_cast<size_t>(slot) * ple_b;
            if (aclrtMemcpyAsync(dst_p, ple_b, rb.ple_hist.data(), ple_b,
                                 ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
                ok = false; return;
            }
        }
        const size_t elem_sz = rs.kv_i8 ? 1u : 2u;
        const size_t kv_slice_b = static_cast<size_t>(slen) * static_cast<size_t>(rs.hd_q) * elem_sz;
        const size_t kv_sc_b = static_cast<size_t>(slen) * 2u;
        const size_t n_heads_tot = static_cast<size_t>(rs.n_qsa) * static_cast<size_t>(rs.nkv_l);
        if (rb.kv_k.size() != n_heads_tot * kv_slice_b || rb.kv_v.size() != n_heads_tot * kv_slice_b) {
            ok = false; return;
        }
        size_t hi = 0;
        for (int q = 0; q < rs.n_qsa; ++q) {
            for (int lkh = 0; lkh < rs.nkv_l; ++lkh, ++hi) {
                const size_t off_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(rs.slots) +
                                        static_cast<size_t>(slot)) * static_cast<size_t>(rs.max_seq);
                void* pk = static_cast<uint8_t*>(rs.kv_k[static_cast<size_t>(q)].ptr()) +
                           off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                void* pv = static_cast<uint8_t*>(rs.kv_v[static_cast<size_t>(q)].ptr()) +
                           off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                if (aclrtMemcpyAsync(pk, kv_slice_b, rb.kv_k.data() + hi * kv_slice_b, kv_slice_b,
                                     ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
                    aclrtMemcpyAsync(pv, kv_slice_b, rb.kv_v.data() + hi * kv_slice_b, kv_slice_b,
                                     ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
                    ok = false; return;
                }
                if (rs.kv_i8) {
                    void* pks = static_cast<uint8_t*>(rs.kv_ks[static_cast<size_t>(q)].ptr()) + off_tok * 2u;
                    void* pvs = static_cast<uint8_t*>(rs.kv_vs[static_cast<size_t>(q)].ptr()) + off_tok * 2u;
                    if (aclrtMemcpyAsync(pks, kv_sc_b, rb.kv_ks.data() + hi * kv_sc_b, kv_sc_b,
                                         ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
                        aclrtMemcpyAsync(pvs, kv_sc_b, rb.kv_vs.data() + hi * kv_sc_b, kv_sc_b,
                                         ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
                        ok = false; return;
                    }
                }
            }
        }
        if (snap.has_mtp && rs.mtp && rb.mtp_kv_k.size() == static_cast<size_t>(rs.nkv_l) * kv_slice_b) {
            for (int lkh = 0; lkh < rs.nkv_l; ++lkh) {
                const size_t off_tok = (static_cast<size_t>(lkh) * static_cast<size_t>(rs.slots) +
                                        static_cast<size_t>(slot)) * static_cast<size_t>(rs.max_seq);
                void* pk = static_cast<uint8_t*>(rs.mtp_kv_k.ptr()) +
                           off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                void* pv = static_cast<uint8_t*>(rs.mtp_kv_v.ptr()) +
                           off_tok * static_cast<size_t>(rs.hd_q) * elem_sz;
                if (aclrtMemcpyAsync(pk, kv_slice_b, rb.mtp_kv_k.data() + static_cast<size_t>(lkh) * kv_slice_b, kv_slice_b,
                                     ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
                    aclrtMemcpyAsync(pv, kv_slice_b, rb.mtp_kv_v.data() + static_cast<size_t>(lkh) * kv_slice_b, kv_slice_b,
                                     ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
                    ok = false; return;
                }
                if (rs.kv_i8) {
                    void* pks = static_cast<uint8_t*>(rs.mtp_kv_ks.ptr()) + off_tok * 2u;
                    void* pvs = static_cast<uint8_t*>(rs.mtp_kv_vs.ptr()) + off_tok * 2u;
                    if (aclrtMemcpyAsync(pks, kv_sc_b, rb.mtp_kv_ks.data() + static_cast<size_t>(lkh) * kv_sc_b, kv_sc_b,
                                         ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS ||
                        aclrtMemcpyAsync(pvs, kv_sc_b, rb.mtp_kv_vs.data() + static_cast<size_t>(lkh) * kv_sc_b, kv_sc_b,
                                         ACL_MEMCPY_HOST_TO_DEVICE, st) != ACL_SUCCESS) {
                        ok = false; return;
                    }
                }
            }
        }
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) ok = false;
    });
    if (!ok) return false;
    im.slot_seq_len[static_cast<size_t>(slot)] = slen;
    im.slot_seq_ids[static_cast<size_t>(slot)] = snap.token_ids;
    im.slot_embed_ov_data[static_cast<size_t>(slot)].clear();
    im.slot_embed_ov_map[static_cast<size_t>(slot)].clear();
    return true;
}

std::vector<float> DeviceQwen4Executor::slot_forward_ex(int slot,
                                                        const std::vector<int>& token_ids,
                                                        int pos_offset, bool all_logits,
                                                        std::vector<float>* multi_hidden_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (slot < 0 || slot >= im.slots)
        throw std::runtime_error("slot_forward_ex: slot out of range");
    if (slot == 0) return forward_ex(token_ids, pos_offset, all_logits, multi_hidden_out, false);
    if (!im.moe_w4a8)
        throw std::runtime_error("slot_forward_ex: slot != 0 requires moe_w4a8");
    const int T = static_cast<int>(token_ids.size());
    if (T <= 0) throw std::runtime_error("slot_forward_ex: empty sequence");
    int& slen = im.slot_seq_len[static_cast<size_t>(slot)];
    const bool incremental = (slen > 0) && (pos_offset == slen);
    if (pos_offset != 0 && !incremental)
        LOG_WARN("qwen4_device: pos_offset != slot seq_len, full recompute from 0");
    if (!incremental) im.reset_slot_state(slot, false);
    const int pos0 = incremental ? slen : 0;
    if (static_cast<int64_t>(pos0) + T > static_cast<int64_t>(im.max_seq))
        throw std::runtime_error("slot_forward_ex: sequence exceeds max_seq_len");
    im.reset_prof();
    const double t_start = now_ms();
    std::vector<float> out;
    if (all_logits) out.assign(static_cast<size_t>(T) * static_cast<size_t>(im.vocab_total), 0.0f);
    if (multi_hidden_out)
        multi_hidden_out->assign(static_cast<size_t>(T) * static_cast<size_t>(im.W), 0.0f);
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const std::vector<int> slotv = {slot};
        const std::vector<int> toks = {token_ids[static_cast<size_t>(t)]};
        const std::vector<int> poss = {pos};
        std::vector<float> row, mtmp;
        im.run_batch_slots_step(slotv, toks, poss, row,
                                multi_hidden_out ? &mtmp : nullptr);
        if (all_logits) {
            std::copy(row.begin(), row.end(),
                      out.begin() + static_cast<size_t>(t) * static_cast<size_t>(im.vocab_total));
        } else if (t == T - 1) {
            out = std::move(row);
        }
        if (multi_hidden_out) {
            std::copy(mtmp.begin(), mtmp.end(),
                      multi_hidden_out->begin() + static_cast<size_t>(t) * static_cast<size_t>(im.W));
        }
    }
    im.last_prof.total_ms = now_ms() - t_start;
    return out;
}

std::vector<std::vector<float>> DeviceQwen4Executor::step_batch(
    const std::vector<int>& slots, const std::vector<int>& tokens,
    const std::vector<int>& positions, bool all_logits) {
    (void)all_logits;  // each slot processes a single token -> one full logits row
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    const int B = static_cast<int>(slots.size());
    if (B <= 0 || B > im.slots || B > kMaxSlots)
        throw std::runtime_error("step_batch: bad batch size");
    if (static_cast<int>(tokens.size()) != B || static_cast<int>(positions.size()) != B)
        throw std::runtime_error("step_batch: slots/tokens/positions size mismatch");
    if (!im.moe_w4a8) throw std::runtime_error("step_batch: requires moe_w4a8");
    for (int b = 0; b < B; ++b) {
        const int s = slots[static_cast<size_t>(b)];
        if (s < 0 || s >= im.slots)
            throw std::runtime_error("step_batch: slot out of range");
        for (int c = 0; c < b; ++c) {
            if (slots[static_cast<size_t>(c)] == s)
                throw std::runtime_error("step_batch: duplicate slot");
        }
        const int p = positions[static_cast<size_t>(b)];
        if (p < 0 || p >= im.max_seq)
            throw std::runtime_error("step_batch: position out of range");
    }
    im.reset_prof();
    const double t_start = now_ms();
    std::vector<float> flat;
    im.run_batch_slots_step(slots, tokens, positions, flat, nullptr);
    im.last_prof.total_ms = now_ms() - t_start;
    std::vector<std::vector<float>> rows(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        rows[static_cast<size_t>(b)].assign(
            flat.begin() + static_cast<size_t>(b) * static_cast<size_t>(im.vocab_total),
            flat.begin() + static_cast<size_t>(b + 1) * static_cast<size_t>(im.vocab_total));
    }
    return rows;
}

std::vector<std::vector<float>> DeviceQwen4Executor::forward_rows(
    const std::vector<int>& slots, int steps, const std::vector<int>& tokens,
    const std::vector<int>& positions, bool all_logits, std::vector<float>* multi_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    const int G = static_cast<int>(slots.size());
    if (G <= 0 || steps <= 0)
        throw std::runtime_error("forward_rows: bad slots/steps");
    if (G > im.slots || G > kMaxSlots)
        throw std::runtime_error("forward_rows: too many groups (max slot_capacity/8)");
    const int64_t R64 = static_cast<int64_t>(G) * static_cast<int64_t>(steps);
    if (R64 <= 0 || R64 > kMaxBatch)
        throw std::runtime_error("forward_rows: rows G*steps out of range (<=256)");
    const int R = static_cast<int>(R64);
    if (static_cast<int>(tokens.size()) != R || static_cast<int>(positions.size()) != R)
        throw std::runtime_error("forward_rows: tokens/positions size mismatch");
    if (!im.moe_w4a8) throw std::runtime_error("forward_rows: requires moe_w4a8");
    for (int g = 0; g < G; ++g) {
        const int s = slots[static_cast<size_t>(g)];
        if (s < 0 || s >= im.slots)
            throw std::runtime_error("forward_rows: slot out of range");
        for (int c = 0; c < g; ++c) {
            if (slots[static_cast<size_t>(c)] == s)
                throw std::runtime_error("forward_rows: duplicate slot");
        }
        for (int t = 0; t < steps; ++t) {
            const int pos =
                positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                          static_cast<size_t>(t)];
            if (pos < 0 || pos >= im.max_seq)
                throw std::runtime_error("forward_rows: position out of range");
            if (t > 0 &&
                pos != positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                                 static_cast<size_t>(t - 1)] +
                           1)
                throw std::runtime_error(
                    "forward_rows: positions within a group must be consecutive");
        }
    }
    im.reset_prof();
    const double t_start = now_ms();
    std::vector<float> flat, multi;
    int out_rows = 0;
    im.run_rows(slots, steps, tokens, positions, all_logits, /*alt_mode=*/false,
                /*allow_pair_graph=*/false, &flat, out_rows, multi_out ? &multi : nullptr);
    im.last_prof.total_ms = now_ms() - t_start;
    std::vector<std::vector<float>> out(static_cast<size_t>(out_rows));
    for (int row = 0; row < out_rows; ++row) {
        out[static_cast<size_t>(row)].assign(
            flat.begin() + static_cast<size_t>(row) * static_cast<size_t>(im.vocab_total),
            flat.begin() + static_cast<size_t>(row + 1) * static_cast<size_t>(im.vocab_total));
    }
    if (multi_out) *multi_out = std::move(multi);
    return out;
}

void DeviceQwen4Executor::verify_pairs_step(const std::vector<int>& slots,
                                            const std::vector<int>& tokens,
                                            const std::vector<int>& positions,
                                            std::vector<float>& logits_out,
                                            std::vector<float>* multi_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    const int G = static_cast<int>(slots.size());
    if (G <= 0 || G > kAltGroups)
        throw std::runtime_error("verify_pairs_step: groups must be 1..8");
    if (G > im.slots) throw std::runtime_error("verify_pairs_step: too many slots");
    if (!im.moe_w4a8) throw std::runtime_error("verify_pairs_step: requires moe_w4a8");
    const int steps =
        (static_cast<int>(tokens.size()) % G == 0) ? (static_cast<int>(tokens.size()) / G) : 0;
    if (steps < 2 || steps > 7 || G * (steps - 1) > kAltMaxSnaps)
        throw std::runtime_error("verify_pairs_step: invalid steps for group count");
    const int R = steps * G;
    if (static_cast<int>(tokens.size()) != R || static_cast<int>(positions.size()) != R)
        throw std::runtime_error("verify_pairs_step: tokens/positions size must be steps*G");
    for (int g = 0; g < G; ++g) {
        const int s = slots[static_cast<size_t>(g)];
        if (s < 0 || s >= im.slots)
            throw std::runtime_error("verify_pairs_step: slot out of range");
        for (int c = 0; c < g; ++c) {
            if (slots[static_cast<size_t>(c)] == s)
                throw std::runtime_error("verify_pairs_step: duplicate slot");
        }
        for (int t = 0; t < steps; ++t) {
            const int pos =
                positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                          static_cast<size_t>(t)];
            if (pos < 0 || pos >= im.max_seq)
                throw std::runtime_error("verify_pairs_step: position out of range");
            if (t > 0 &&
                pos != positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                                 static_cast<size_t>(t - 1)] +
                           1)
                throw std::runtime_error(
                    "verify_pairs_step: positions within a group must be consecutive");
        }
    }
    im.reset_prof();
    const double t_start = now_ms();
    int out_rows = 0;
    // Phase 7c/11A: write directly into the caller's logits_out / multi_out.
    im.run_rows(slots, steps, tokens, positions, /*all_logits=*/true, /*alt_mode=*/true,
                /*allow_pair_graph=*/true, &logits_out, out_rows, multi_out);
    if (out_rows != R)
        throw std::runtime_error("verify_pairs_step: internal row count mismatch");
    im.last_verify_valid = true;
    im.last_verify_G = G;
    im.last_verify_steps = steps;
    im.last_verify_slots = slots;
    im.last_verify_pos0.resize(static_cast<size_t>(G));
    for (int g = 0; g < G; ++g)
        im.last_verify_pos0[static_cast<size_t>(g)] =
            positions[static_cast<size_t>(g) * static_cast<size_t>(steps)];
    im.last_prof.total_ms = now_ms() - t_start;
}

void DeviceQwen4Executor::Impl::host_logits_argmax(int rows, std::vector<int>& argmax_out) const {
    if (static_cast<int>(argmax_out.size()) != rows) argmax_out.resize(static_cast<size_t>(rows));
    for (int row = 0; row < rows; ++row) {
        float best = -std::numeric_limits<float>::infinity();
        int bestid = -1;
        for (int r = 0; r < world; ++r) {
            const RankState& rs = *ranks[r];
            const uint16_t* src =
                rs.host_logits_h.data() + static_cast<size_t>(row) * static_cast<size_t>(rs.vocab_l);
            const int base = rs.vocab_off;
            for (int i = 0; i < rs.vocab_l; ++i) {
                const float v = h2f(src[i]);
                if (v > best) {
                    best = v;
                    bestid = base + i;
                }
            }
        }
        argmax_out[static_cast<size_t>(row)] = bestid;
    }
}

namespace detail {
bool merge_topk_argmax(int rows, int world, const int* vocab_l, const int* vocab_off,
                       const uint16_t* const* topk_vals, const int64_t* const* topk_idx,
                       std::vector<int>& argmax_out) {
    if (rows < 0 || world <= 0 || !vocab_l || !vocab_off || !topk_vals || !topk_idx)
        return false;
    std::vector<int> order(static_cast<size_t>(world));
    for (int r = 0; r < world; ++r) order[static_cast<size_t>(r)] = r;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return vocab_off[a] < vocab_off[b];
    });
    if (static_cast<int>(argmax_out.size()) != rows)
        argmax_out.resize(static_cast<size_t>(rows));
    for (int row = 0; row < rows; ++row) {
        float best = -std::numeric_limits<float>::infinity();
        int bestid = -1;
        bool have = false;
        for (int oi = 0; oi < world; ++oi) {
            const int r = order[static_cast<size_t>(oi)];
            if (!topk_vals[r] || !topk_idx[r]) return false;
            const size_t off = static_cast<size_t>(row) * 2u;
            const float v0 = h2f(topk_vals[r][off]);
            const float v1 = h2f(topk_vals[r][off + 1u]);
            if (!std::isfinite(v0) || !std::isfinite(v1)) return false;
            if (!(v0 > v1)) return false;  // tie or misordered topk
            const int64_t idx0 = topk_idx[r][off];
            if (idx0 < 0 || idx0 >= static_cast<int64_t>(vocab_l[r])) return false;
            if (!have || v0 > best) {
                best = v0;
                bestid = vocab_off[r] + static_cast<int>(idx0);
                have = true;
            }
            // Equal v0 across ranks keeps the lower vocab_off (global ascending
            // id order), which matches the legacy host max_element first-max.
        }
        if (!have) return false;
        argmax_out[static_cast<size_t>(row)] = bestid;
    }
    return true;
}
}  // namespace detail

void DeviceQwen4Executor::verify_pairs_step_argmax(
    const std::vector<int>& slots, const std::vector<int>& tokens,
    const std::vector<int>& positions, std::vector<int>& argmax_out,
    std::vector<float>* multi_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    const int G = static_cast<int>(slots.size());
    if (G <= 0 || G > kAltGroups)
        throw std::runtime_error("verify_pairs_step_argmax: groups must be 1..8");
    if (G > im.slots) throw std::runtime_error("verify_pairs_step_argmax: too many slots");
    if (!im.moe_w4a8) throw std::runtime_error("verify_pairs_step_argmax: requires moe_w4a8");
    const int steps =
        (static_cast<int>(tokens.size()) % G == 0) ? (static_cast<int>(tokens.size()) / G) : 0;
    if (steps < 2 || steps > 7 || G * (steps - 1) > kAltMaxSnaps)
        throw std::runtime_error("verify_pairs_step_argmax: invalid steps for group count");
    const int R = steps * G;
    if (static_cast<int>(tokens.size()) != R || static_cast<int>(positions.size()) != R)
        throw std::runtime_error("verify_pairs_step_argmax: tokens/positions size must be steps*G");
    for (int g = 0; g < G; ++g) {
        const int s = slots[static_cast<size_t>(g)];
        if (s < 0 || s >= im.slots)
            throw std::runtime_error("verify_pairs_step_argmax: slot out of range");
        for (int c = 0; c < g; ++c) {
            if (slots[static_cast<size_t>(c)] == s)
                throw std::runtime_error("verify_pairs_step_argmax: duplicate slot");
        }
        for (int t = 0; t < steps; ++t) {
            const int pos =
                positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                          static_cast<size_t>(t)];
            if (pos < 0 || pos >= im.max_seq)
                throw std::runtime_error("verify_pairs_step_argmax: position out of range");
            if (t > 0 &&
                pos != positions[static_cast<size_t>(g) * static_cast<size_t>(steps) +
                                 static_cast<size_t>(t - 1)] +
                           1)
                throw std::runtime_error(
                    "verify_pairs_step_argmax: positions within a group must be consecutive");
        }
    }
    im.reset_prof();
    const double t_start = now_ms();
    int out_rows = 0;
    im.run_rows(slots, steps, tokens, positions, /*all_logits=*/true, /*alt_mode=*/true,
                /*allow_pair_graph=*/true, /*out_flat=*/nullptr, out_rows, multi_out,
                /*argmax_mode=*/1, &argmax_out);
    if (out_rows != R)
        throw std::runtime_error("verify_pairs_step_argmax: internal row count mismatch");
    im.last_verify_valid = true;
    im.last_verify_G = G;
    im.last_verify_steps = steps;
    im.last_verify_slots = slots;
    im.last_verify_pos0.resize(static_cast<size_t>(G));
    for (int g = 0; g < G; ++g)
        im.last_verify_pos0[static_cast<size_t>(g)] =
            positions[static_cast<size_t>(g) * static_cast<size_t>(steps)];
    im.last_prof.total_ms = now_ms() - t_start;
}

void DeviceQwen4Executor::rollback_verify_keep(const std::vector<int>& keep) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (!im.last_verify_valid)
        throw std::runtime_error("rollback_verify_keep: no prior verify_pairs_step");
    const int G = im.last_verify_G;
    const int steps = im.last_verify_steps;
    if (static_cast<int>(keep.size()) != G)
        throw std::runtime_error(
            "rollback_verify_keep: keep size must equal last verify group count");
    bool any_restore = false;
    for (int g = 0; g < G; ++g) {
        const int k = keep[static_cast<size_t>(g)];
        if (k < 1 || k > steps)
            throw std::runtime_error("rollback_verify_keep: keep value out of range");
        if (k < steps) any_restore = true;
    }
    if (any_restore) {
        im.tp.run_all([&](int r) {
            RankState& rs = *im.ranks[r];
            if (rs.err) return;
            aclrtStream st = im.tp.stream(r);
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "rollback_verify_keep pre-sync");
                return;
            }
            const int64_t gconv_elems = static_cast<int64_t>(4) * rs.C_conv_l;
            const int64_t gdn_elems =
                static_cast<int64_t>(rs.nv_l) * rs.dh * rs.dh;
            const size_t gconv_bytes = static_cast<size_t>(gconv_elems) * 2u;
            const size_t gdn_bytes = static_cast<size_t>(gdn_elems) * 2u;
            const int64_t hist_elems = static_cast<int64_t>(im.ple_hist_len) * im.W;
            const size_t ple_bytes = static_cast<size_t>(hist_elems) * 4u;
            for (int g = 0; g < G; ++g) {
                const int k = keep[static_cast<size_t>(g)];
                if (k >= steps) continue;
                const int64_t snap = static_cast<int64_t>(k - 1) * G + g;
                const int slot = im.last_verify_slots[static_cast<size_t>(g)];
                for (int li = 0; li < rs.n_gdn; ++li) {
                    const size_t lii = static_cast<size_t>(li);
                    void* gdst = off16(rs.gconv_state[lii].ptr(),
                                       static_cast<int64_t>(slot) * gconv_elems);
                    const void* gsrc = off16(rs.alt_gconv[lii].ptr(),
                                             snap * gconv_elems);
                    void* ddst = off16(rs.gdn_state[lii].ptr(),
                                       static_cast<int64_t>(slot) * gdn_elems);
                    const void* dsrc = off16(rs.alt_gdn[lii].ptr(),
                                             snap * gdn_elems);
                    if (aclrtMemcpyAsync(gdst, gconv_bytes, gsrc, gconv_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, st) != ACL_SUCCESS ||
                        aclrtMemcpyAsync(ddst, gdn_bytes, dsrc, gdn_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, st) != ACL_SUCCESS) {
                        im.fail(rs, "rollback_verify_keep state copy");
                        return;
                    }
                }
                if (rs.ple_enabled && rs.moe_w4a8 && ple_bytes > 0) {
                    void* pdst = off32(rs.ple_d_hist.ptr(),
                                       static_cast<int64_t>(slot) * hist_elems);
                    const void* psrc = off32(rs.alt_ple_hist.ptr(),
                                             snap * hist_elems);
                    if (aclrtMemcpyAsync(pdst, ple_bytes, psrc, ple_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE, st) != ACL_SUCCESS) {
                        im.fail(rs, "rollback_verify_keep ple copy");
                        return;
                    }
                }
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
                im.fail(rs, "rollback_verify_keep sync");
        });
        im.check_errors("rollback_verify_keep");
    }
    for (int g = 0; g < G; ++g) {
        const int slot = im.last_verify_slots[static_cast<size_t>(g)];
        const int pos0 = im.last_verify_pos0[static_cast<size_t>(g)];
        const int target = pos0 + keep[static_cast<size_t>(g)];
        auto& sv = im.slot_seq_ids[static_cast<size_t>(slot)];
        if (static_cast<int>(sv.size()) > target)
            sv.resize(static_cast<size_t>(target));
        else if (static_cast<int>(sv.size()) < target)
            sv.resize(static_cast<size_t>(target), im.eos_token);
        im.slot_seq_len[static_cast<size_t>(slot)] = target;
    }
    im.last_verify_valid = false;
    im.last_verify_G = 0;
    im.last_verify_steps = 0;
    im.last_verify_slots.clear();
    im.last_verify_pos0.clear();
}

void DeviceQwen4Executor::rollback_after_verify(int pos_before, int keep) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    int& im_seq_len = im.slot_seq_len[0];
    std::vector<int>& im_seq_ids = im.slot_seq_ids[0];
    if (pos_before < 0) throw std::runtime_error("rollback_after_verify: bad pos_before");
    if (keep < 1 || keep > im.ckpt_T) {
        throw std::runtime_error("rollback_after_verify: keep out of range");
    }
    const int slot = keep - 1;
    if (im.ckpt_from_batch) {
        // Phase 5B/10C T=2/3 batched verify: alt_*[keep-1] holds post-token-(keep-1)
        // state for keep < ckpt_T; live state is post-verify for keep == ckpt_T.
        if (keep < im.ckpt_T) {
            const int alt_slot = keep - 1;
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                aclrtStream st = im.tp.stream(r);
                DevWorkspace& ws = im.tp.workspace(r);
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                    im.fail(rs, "rollback batch pre-sync");
                    return;
                }
                const int64_t gdn_elems = static_cast<int64_t>(rs.nv_l) * rs.dh * rs.dh;
                for (int g = 0; g < rs.n_gdn; ++g) {
                    const size_t gi = static_cast<size_t>(g);
                    if (!op_muls(st, ws,
                                 off16(rs.alt_gconv[gi].ptr(),
                                       static_cast<int64_t>(alt_slot) * 4 * rs.C_conv_l),
                                 1.0f, rs.gconv_state[gi].ptr(), {4, rs.C_conv_l},
                                 ACL_FLOAT16)) {
                        im.fail(rs, "rollback batch conv restore");
                        return;
                    }
                    if (!op_muls(st, ws,
                                 off16(rs.alt_gdn[gi].ptr(),
                                       static_cast<int64_t>(alt_slot) * gdn_elems),
                                 1.0f, rs.gdn_state[gi].ptr(),
                                 {static_cast<int64_t>(rs.nv_l) * rs.dh, rs.dh},
                                 ACL_FLOAT16)) {
                        im.fail(rs, "rollback batch gdn restore");
                        return;
                    }
                }
                if (rs.ple_enabled && rs.moe_w4a8 && rs.alt_ple_hist.bytes() > 0) {
                    if (!op_muls(st, ws,
                                 off32(rs.alt_ple_hist.ptr(),
                                       static_cast<int64_t>(alt_slot) *
                                           static_cast<int64_t>(im.ple_hist_len) * im.W),
                                 1.0f, rs.ple_d_hist.ptr(), {im.ple_hist_len, im.W},
                                 ACL_FLOAT)) {
                        im.fail(rs, "rollback batch ple restore");
                        return;
                    }
                }
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) im.fail(rs, "rollback batch sync");
            });
            im.check_errors("rollback_after_verify");
            im_seq_len = pos_before + keep;
            if (static_cast<int>(im_seq_ids.size()) > im_seq_len)
                im_seq_ids.resize(static_cast<size_t>(im_seq_len));
            else if (static_cast<int>(im_seq_ids.size()) < im_seq_len)
                im_seq_ids.resize(static_cast<size_t>(im_seq_len), 0);
            return;
        }
        // keep == 2 (all tokens accepted): the live device state is already the
        // post-verify state; only the sequence bookkeeping needs updating.
        im_seq_len = pos_before + keep;
        if (static_cast<int>(im_seq_ids.size()) > im_seq_len)
            im_seq_ids.resize(static_cast<size_t>(im_seq_len));
        else if (static_cast<int>(im_seq_ids.size()) < im_seq_len)
            im_seq_ids.resize(static_cast<size_t>(im_seq_len), 0);
        return;
    }
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) return;
        aclrtStream st = im.tp.stream(r);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            im.fail(rs, "rollback pre-sync");
            return;
        }
        im.restore_ckpt_rank(rs, slot, st);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) im.fail(rs, "rollback sync");
    });
    im.check_errors("rollback_after_verify");
    if (im.ple_enabled && !im.moe_w4a8 &&
        static_cast<size_t>(slot) < im.host_ple_ckpt.size() &&
        !im.host_ple_ckpt[static_cast<size_t>(slot)].empty()) {
        for (int r = 0; r < im.world; ++r) {
            if (im.ranks[r]) im.ranks[r]->ple_hist = im.host_ple_ckpt[static_cast<size_t>(slot)];
        }
    }
    im_seq_len = pos_before + keep;
    if (static_cast<int>(im_seq_ids.size()) > im_seq_len)
        im_seq_ids.resize(static_cast<size_t>(im_seq_len));
    else if (static_cast<int>(im_seq_ids.size()) < im_seq_len)
        im_seq_ids.resize(static_cast<size_t>(im_seq_len), 0);
}

void DeviceQwen4Executor::mtp_layer(const float* multi_hidden, const int* next_tokens, int T,
                                    int pos0, std::vector<float>& sample_hidden,
                                    std::vector<float>& multi_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (!im.mtp_enabled) throw std::runtime_error("DeviceQwen4Executor: MTP unavailable");
    if (T < 0) throw std::runtime_error("mtp_layer: negative T");
    sample_hidden.assign(static_cast<size_t>(T) * static_cast<size_t>(im.H), 0.0f);
    multi_out.assign(static_cast<size_t>(T) * static_cast<size_t>(im.W), 0.0f);
    if (T == 0) return;
    if (pos0 < 0 || static_cast<int64_t>(pos0) + T > static_cast<int64_t>(im.max_seq))
        throw std::runtime_error("mtp_layer: position out of range");
    const TensorView* emb = im.tensor_of("token_embd.weight");
    for (int t = 0; t < T; ++t) {
        const int token = next_tokens[static_cast<size_t>(t)];
        const int id = (token >= 0 && token < im.vocab_total) ? token : 0;
        const float* mrow = multi_hidden + static_cast<size_t>(t) * im.W;
        for (int i = 0; i < im.W; ++i)
            im.mtp_multi_host[static_cast<size_t>(i)] = f2h(mrow[i]);
        if (im.tmp_row_f32.size() < static_cast<size_t>(im.H))
            im.tmp_row_f32.resize(static_cast<size_t>(im.H));
        emb->row_f32_into(static_cast<int64_t>(id), im.tmp_row_f32.data());
        for (int i = 0; i < im.H; ++i)
            im.mtp_emb_host[static_cast<size_t>(i)] = f2h(im.tmp_row_f32[static_cast<size_t>(i)]);
        im.prepare_pos_host(pos0 + t);
        im.tp.run_all([&](int r) {
            RankState& rs = *im.ranks[r];
            if (rs.err) return;
            aclrtStream st = im.tp.stream(r);
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "mtp pre-sync");
                return;
            }
            if (!rs.mtp_multi_stage.copy_h2d_async(im.mtp_multi_host.data(),
                                                   static_cast<size_t>(im.W) * 2u, st) ||
                !rs.mtp_emb_stage.copy_h2d_async(im.mtp_emb_host.data(),
                                                 static_cast<size_t>(im.H) * 2u, st) ||
                !rs.rope_mat.copy_h2d_async(
                    im.rope_host.data(),
                    static_cast<size_t>(im.hd_q) * static_cast<size_t>(im.hd_q) * 2u, st) ||
                !rs.attn_mask_dev.copy_h2d_async(
                    im.attn_mask_host.data(),
                    static_cast<size_t>(im.G_q) * static_cast<size_t>(im.max_seq) * 4u, st) ||
                !rs.kv_idx_i32.copy_h2d_async(
                    im.kv_idx_host.data(), static_cast<size_t>(im.nkv_local) * 3u * 4u, st)) {
                im.fail(rs, "mtp staging h2d");
                return;
            }
            int fstack = 0;
            if (!im.mtp_cell_body(rs, r, st, im.tp.workspace(r), fstack)) return;
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "mtp sync");
                return;
            }
            if (!rs.mtp_sample.copy_d2h(rs.host_mtp_sample_h.data(),
                                        static_cast<size_t>(im.H) * 2u) ||
                !rs.mtp_stack[fstack].copy_d2h(rs.host_mtp_multi_h.data(),
                                               static_cast<size_t>(im.W) * 2u)) {
                im.fail(rs, "mtp d2h");
            }
        });
        im.check_errors("mtp_layer");
        const RankState& rs0 = *im.ranks[0];
        for (int i = 0; i < im.H; ++i)
            sample_hidden[static_cast<size_t>(t) * im.H + i] =
                h2f(rs0.host_mtp_sample_h[static_cast<size_t>(i)]);
        for (int i = 0; i < im.W; ++i)
            multi_out[static_cast<size_t>(t) * im.W + i] =
                h2f(rs0.host_mtp_multi_h[static_cast<size_t>(i)]);
    }
}

void DeviceQwen4Executor::head_logits(const float* x, int T, std::vector<float>& logits) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (T < 0) throw std::runtime_error("head_logits: negative T");
    logits.assign(static_cast<size_t>(T) * static_cast<size_t>(im.vocab_total), 0.0f);
    if (T == 0) return;
    for (int t = 0; t < T; ++t) {
        const float* row = x + static_cast<size_t>(t) * im.H;
        for (int i = 0; i < im.H; ++i)
            im.mtp_head_host[static_cast<size_t>(i)] = f2h(row[i]);
        im.tp.run_all([&](int r) {
            RankState& rs = *im.ranks[r];
            if (rs.err) return;
            aclrtStream st = im.tp.stream(r);
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "head pre-sync");
                return;
            }
            if (!rs.mtp_head_stage.copy_h2d_async(im.mtp_head_host.data(),
                                                  static_cast<size_t>(im.H) * 2u, st)) {
                im.fail(rs, "head h2d");
                return;
            }
            if (!im.matmul_run(rs, st, im.tp.workspace(r), rs.head, rs.mtp_head_stage.ptr(),
                               rs.logits_local.ptr(), 1))
                return;
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "head sync");
                return;
            }
            if (!rs.logits_local.copy_d2h(rs.host_logits_h.data(),
                                          static_cast<size_t>(rs.vocab_l) * 2u))
                im.fail(rs, "head d2h");
        });
        im.check_errors("head_logits");
        float* dst = logits.data() + static_cast<size_t>(t) * im.vocab_total;
        for (int r = 0; r < im.world; ++r) {
            const RankState& rs = *im.ranks[r];
            for (int i = 0; i < rs.vocab_l; ++i)
                dst[static_cast<size_t>(rs.vocab_off) + static_cast<size_t>(i)] =
                    h2f(rs.host_logits_h[static_cast<size_t>(i)]);
        }
    }
}

void DeviceQwen4Executor::Impl::mtp_cells_batch_impl(
    const std::vector<int>& slots, const float* multi_hidden, const int* next_tokens,
    const int* cell_positions, std::vector<float>* sample_hidden,
    std::vector<float>* multi_out, std::vector<float>* logits_out,
    std::vector<int>* argmax_out, bool need_outputs) {
    Impl& im = *this;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (!im.mtp_enabled || !im.moe_w4a8)
        throw std::runtime_error("mtp_cells_batch: MTP unavailable (requires moe_w4a8)");
    const int G = static_cast<int>(slots.size());
    if (G <= 0 || G > kMaxSlots)
        throw std::runtime_error("mtp_cells_batch: groups must be 1..8");
    if (G > im.slots) throw std::runtime_error("mtp_cells_batch: too many slots");
    if (!multi_hidden || !next_tokens || !cell_positions)
        throw std::runtime_error("mtp_cells_batch: null input pointer");
    for (int g = 0; g < G; ++g) {
        const int s = slots[static_cast<size_t>(g)];
        if (s < 0 || s >= im.slots)
            throw std::runtime_error("mtp_cells_batch: slot out of range");
        for (int c = 0; c < g; ++c) {
            if (slots[static_cast<size_t>(c)] == s)
                throw std::runtime_error("mtp_cells_batch: duplicate slot");
        }
        const int pos = cell_positions[static_cast<size_t>(g)];
        if (pos < 0 || pos >= im.max_seq)
            throw std::runtime_error("mtp_cells_batch: position out of range");
    }
    const bool want_logits = logits_out != nullptr;
    const bool want_argmax = argmax_out != nullptr;
    const bool need_head = want_logits || want_argmax;
    const bool want_outputs = need_outputs;
    const bool kv_only = !want_outputs && !need_head;
    if (want_outputs) {
        if (sample_hidden) {
            const size_t n = static_cast<size_t>(G) * static_cast<size_t>(im.H);
            if (sample_hidden->size() != n) sample_hidden->resize(n);
        }
        if (multi_out) {
            const size_t n = static_cast<size_t>(G) * static_cast<size_t>(im.W);
            if (multi_out->size() != n) multi_out->resize(n);
        }
    }
    if (want_logits) {
        const size_t n = static_cast<size_t>(G) * static_cast<size_t>(im.vocab_total);
        if (logits_out->size() != n) logits_out->resize(n);
    }
    im.reset_prof();
    const double t_begin = im.profile ? now_ms() : 0.0;
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) return;
        if (rs.profile) {
        std::fill(rs.prof, rs.prof + 40, 0.0);
        std::fill(rs.prof_ops, rs.prof_ops + 40, 0.0);
        rs.prof_op_snap = g_op_launches;
        rs.prof_op_start = g_op_launches;
    }
        if (aclrtSynchronizeStream(im.tp.stream(r)) != ACL_SUCCESS)
            im.fail(rs, "mtp batch pre-sync");
    });
    im.check_errors("mtp batch pre-sync");
    int max_pos = 0;
    for (int g = 0; g < G; ++g) {
        if (cell_positions[static_cast<size_t>(g)] > max_pos)
            max_pos = cell_positions[static_cast<size_t>(g)];
    }
    const int Sm_graph =
        (im.pair_kv_window > 0 && im.pair_kv_window < im.max_seq) ? im.pair_kv_window : im.max_seq;
    const bool dev_argmax_req = want_argmax && !want_logits;
    const bool use_mtp_graph = im.mtp_graph && im.graph_active && !kv_only && need_head &&
                               dev_argmax_req && !im.argmax_dev_disabled.load() &&
                               (max_pos < Sm_graph);
    int Sm_eff = use_mtp_graph ? Sm_graph : (((max_pos + 1 + 63) / 64) * 64);
    if (Sm_eff < 64) Sm_eff = 64;
    if (Sm_eff > im.max_seq) Sm_eff = im.max_seq;
    if (use_mtp_graph) {
        if (Sm_eff < im.max_seq) {
            for (int lkh = 0; lkh < im.nkv_local; ++lkh) {
                for (int g = 0; g < G; ++g) {
                    const int32_t base = (lkh * im.slots + slots[static_cast<size_t>(g)]) *
                                         im.max_seq;
                    int32_t* dst = im.kv_gather_idx_win_host.data() +
                                   (static_cast<size_t>(lkh) * static_cast<size_t>(G) +
                                    static_cast<size_t>(g)) *
                                       static_cast<size_t>(Sm_eff);
                    for (int sp = 0; sp < Sm_eff; ++sp) dst[sp] = base + sp;
                }
            }
        } else {
            for (int lkh = 0; lkh < im.nkv_local; ++lkh) {
                for (int g = 0; g < G; ++g) {
                    im.kv_gather_idx_host[static_cast<size_t>(lkh) * static_cast<size_t>(G) +
                                          static_cast<size_t>(g)] =
                        lkh * im.slots + slots[static_cast<size_t>(g)];
                }
            }
        }
    }
    const float neg = -1.0e9f;
    const TensorView* emb = im.tensor_of("token_embd.weight");
    if (im.tmp_row_f32.size() < static_cast<size_t>(im.H))
        im.tmp_row_f32.resize(static_cast<size_t>(im.H));
    for (int g = 0; g < G; ++g) {
        const float* mrow = multi_hidden + static_cast<size_t>(g) * static_cast<size_t>(im.W);
        for (int i = 0; i < im.W; ++i)
            im.mtp_multi_host[static_cast<size_t>(g) * static_cast<size_t>(im.W) +
                              static_cast<size_t>(i)] = f2h(mrow[i]);
        const int token = next_tokens[static_cast<size_t>(g)];
        const int id = (token >= 0 && token < im.vocab_total) ? token : 0;
        emb->row_f32_into(static_cast<int64_t>(id), im.tmp_row_f32.data());
        for (int i = 0; i < im.H; ++i)
            im.mtp_emb_host[static_cast<size_t>(g) * static_cast<size_t>(im.H) +
                            static_cast<size_t>(i)] = f2h(im.tmp_row_f32[static_cast<size_t>(i)]);
        const int pos = cell_positions[static_cast<size_t>(g)];
        im.fill_rope_host(pos, im.rope_host.data() +
                                   static_cast<size_t>(g) * static_cast<size_t>(im.hd_q) *
                                       static_cast<size_t>(im.hd_q));
        if (!kv_only) {
            const int upto = (pos < Sm_eff) ? pos : Sm_eff - 1;
            float* mask_dst = im.attn_mask_host.data() +
                              static_cast<size_t>(g) * static_cast<size_t>(im.G_q) *
                                  static_cast<size_t>(Sm_eff);
            for (int gq = 0; gq < im.G_q; ++gq) {
                float* row = mask_dst + static_cast<size_t>(gq) * static_cast<size_t>(Sm_eff);
                for (int sp = 0; sp <= upto; ++sp) row[sp] = 0.0f;
                for (int sp = upto + 1; sp < Sm_eff; ++sp) row[sp] = neg;
            }
        }
        for (int h = 0; h < im.nkv_local; ++h) {
            int32_t* idx = im.kv_idx_host.data() +
                           static_cast<size_t>(g) * static_cast<size_t>(im.nkv_local) * 3u +
                           static_cast<size_t>(h) * 3u;
            idx[0] = h;
            idx[1] = slots[static_cast<size_t>(g)];
            idx[2] = pos;
        }
    }
    const double stage_pre = im.profile ? now_ms() - t_begin : 0.0;
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) return;
        aclrtStream st = im.tp.stream(r);
        const double st_l0 = rs.profile ? now_ms() : 0.0;
        const bool mask_ok =
            kv_only || rs.attn_mask_dev.copy_h2d_async(
                           im.attn_mask_host.data(),
                           static_cast<size_t>(G) * static_cast<size_t>(im.G_q) *
                               static_cast<size_t>(Sm_eff) * 4u,
                           st);
        const bool gather_ok =
            !use_mtp_graph ||
            (Sm_eff < im.max_seq
                 ? rs.kv_gather_idx_win_i32.copy_h2d_async(
                       im.kv_gather_idx_win_host.data(),
                       static_cast<size_t>(im.nkv_local) * static_cast<size_t>(G) *
                           static_cast<size_t>(Sm_eff) * 4u,
                       st)
                 : rs.kv_gather_idx_i32.copy_h2d_async(
                       im.kv_gather_idx_host.data(),
                       static_cast<size_t>(im.nkv_local) * static_cast<size_t>(G) * 4u, st));
        if (!rs.mtp_multi_stage.copy_h2d_async(
                im.mtp_multi_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.W) * 2u, st) ||
            !rs.mtp_emb_stage.copy_h2d_async(
                im.mtp_emb_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.H) * 2u, st) ||
            !rs.rope_mat.copy_h2d_async(
                im.rope_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.hd_q) *
                    static_cast<size_t>(im.hd_q) * 2u,
                st) ||
            !mask_ok || !gather_ok ||
            !rs.kv_idx_i32.copy_h2d_async(
                im.kv_idx_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.nkv_local) * 3u * 4u, st)) {
            im.fail(rs, "mtp batch staging h2d");
            return;
        }
        if (rs.profile) {
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "mtp batch staging sync");
                return;
            }
            rs.prof[32] += stage_pre + (now_ms() - st_l0);
        }
        if (use_mtp_graph) return;
        int fstack = 0;
        if (!im.mtp_cell_body_batch(rs, r, G, slots.data(), kv_only, Sm_eff, st,
                                    im.tp.workspace(r), fstack)) {
            rs.err = true;
            return;
        }
        if (kv_only) {
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
                im.fail(rs, "mtp batch kv sync");
            if (rs.profile)
                rs.prof_ops[39] = static_cast<double>(g_op_launches - rs.prof_op_start);
            return;
        }
        const bool dev_argmax = want_argmax && !want_logits;
        rs.argmax_call_ok = false;
        rs.argmax_full_copied = false;
        double post0 = rs.profile ? now_ms() : 0.0;
        if (need_head) {
            if (!im.matmul_run(rs, st, im.tp.workspace(r), rs.head, rs.mtp_sample.ptr(),
                               rs.logits_local.ptr(), G))
                return;
        }
        bool topk_enqueued = false;
        if (dev_argmax && !im.argmax_dev_disabled.load()) {
            if (op_topk_last(st, im.tp.workspace(r), rs.logits_local.ptr(),
                             rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), G,
                             rs.vocab_l, 2, ACL_FLOAT16)) {
                topk_enqueued = true;
            } else {
                im.argmax_dev_disabled.store(true);
            }
        }
        if (rs.profile) {
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "mtp batch head sync");
                return;
            }
            rs.prof[30] += now_ms() - post0;
            post0 = now_ms();
        }
        if (want_outputs) {
            if (!rs.mtp_sample.copy_d2h_async(
                    rs.host_mtp_sample_h.data(),
                    static_cast<size_t>(G) * static_cast<size_t>(im.H) * 2u, st) ||
                !rs.mtp_stack[fstack].copy_d2h_async(
                    rs.host_mtp_multi_h.data(),
                    static_cast<size_t>(G) * static_cast<size_t>(im.W) * 2u, st)) {
                im.fail(rs, "mtp batch d2h");
                return;
            }
        }
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            im.fail(rs, "mtp batch sync");
            return;
        }
        if (dev_argmax) {
            if (topk_enqueued) {
                if (!rs.logits_topk_val.copy_d2h(
                        rs.host_logits_topk_val.data(),
                        static_cast<size_t>(G) * 2u * 2u) ||
                    !rs.logits_topk_idx.copy_d2h(
                        rs.host_logits_topk_idx.data(),
                        static_cast<size_t>(G) * 2u * 8u)) {
                    im.fail(rs, "mtp batch topk d2h");
                    return;
                }
                rs.argmax_call_ok = true;
            } else {
                if (!rs.logits_local.copy_d2h(
                        rs.host_logits_h.data(),
                        static_cast<size_t>(G) * static_cast<size_t>(rs.vocab_l) * 2u))
                    im.fail(rs, "mtp batch logits d2h");
                else
                    rs.argmax_full_copied = true;
            }
        } else if (need_head) {
            if (!rs.logits_local.copy_d2h(
                    rs.host_logits_h.data(),
                    static_cast<size_t>(G) * static_cast<size_t>(rs.vocab_l) * 2u))
                im.fail(rs, "mtp batch logits d2h");
            else
                rs.argmax_full_copied = true;
        }
        if (rs.profile) {
            rs.prof[31] += now_ms() - post0;
            rs.prof_ops[39] = static_cast<double>(g_op_launches - rs.prof_op_start);
        }
    });
    im.check_errors("mtp_cells_batch");
    if (use_mtp_graph) {
        // Phase 12A: lazy capture & replay of dynamic-slot MTP draft ACLGraph
        // (body + lm_head + topk(k=2) in one graph; KV writes at cell_positions
        // are idempotent so no state snapshot/restore is needed).
        bool need_capture = false;
        for (int r = 0; r < im.world; ++r) {
            if (im.ranks[r] && (!im.ranks[r]->graphM_valid ||
                                im.ranks[r]->graphM_G != G ||
                                im.ranks[r]->graphM_Sm != Sm_eff))
                need_capture = true;
        }
        if (need_capture) {
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                aclrtStream st = im.tp.stream(r);
                if (rs.graphM_valid) {
                    rs.graphM.destroy();
                    rs.graphM_valid = false;
                    rs.graphM_G = 0;
                    rs.graphM_Sm = 0;
                }
                int fstack = 0;
                if (!im.mtp_cell_body_batch(rs, r, G, slots.data(), false, Sm_eff, st,
                                            im.tp.workspace(r), fstack, true) ||
                    !im.matmul_run(rs, st, im.tp.workspace(r), rs.head, rs.mtp_sample.ptr(),
                                   rs.logits_local.ptr(), G) ||
                    !op_topk_last(st, im.tp.workspace(r), rs.logits_local.ptr(),
                                  rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), G,
                                  rs.vocab_l, 2, ACL_FLOAT16)) {
                    rs.err = true;
                    return;
                }
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
                    im.fail(rs, "mtp graph warmup sync");
            });
            im.check_errors("mtp graph warmup");
            const double t_cap0 = now_ms();
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                g_op_launches = 0;
                if (!rs.graphM.begin_capture(im.tp.stream(r)))
                    im.fail(rs, "mtp graph begin_capture");
            });
            im.check_errors("mtp graph begin_capture");
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                aclrtStream st = im.tp.stream(r);
                int fstack = 0;
                if (!im.mtp_cell_body_batch(rs, r, G, slots.data(), false, Sm_eff, st,
                                            im.tp.workspace(r), fstack, true) ||
                    !im.matmul_run(rs, st, im.tp.workspace(r), rs.head, rs.mtp_sample.ptr(),
                                   rs.logits_local.ptr(), G) ||
                    !op_topk_last(st, im.tp.workspace(r), rs.logits_local.ptr(),
                                  rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), G,
                                  rs.vocab_l, 2, ACL_FLOAT16)) {
                    rs.err = true;
                }
            });
            im.check_errors("mtp graph capture body");
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                if (!rs.graphM.end_capture(im.tp.stream(r))) {
                    im.fail(rs, "mtp graph end_capture");
                    return;
                }
                rs.captured_opsM = g_op_launches;
                rs.graphM_G = G;
                rs.graphM_Sm = Sm_eff;
                rs.graphM_valid = true;
            });
            im.check_errors("mtp graph end_capture");
            LOG_INFO(std::string("qwen4_device: mtp-") + std::to_string(G) +
                     " (G=" + std::to_string(G) + ", Sm=" + std::to_string(Sm_eff) +
                     ") ACLGraph captured per rank in " +
                     std::to_string(static_cast<long long>(now_ms() - t_cap0)) + " ms, " +
                     std::to_string(im.ranks[0] ? im.ranks[0]->captured_opsM : 0ull) +
                     " device op launches");
        }
        im.tp.run_all([&](int r) {
            RankState& rs = *im.ranks[r];
            if (rs.err) return;
            aclrtStream st = im.tp.stream(r);
            rs.argmax_call_ok = false;
            rs.argmax_full_copied = false;
            if (!rs.graphM.replay(st)) {
                im.fail(rs, "mtp graph replay");
                return;
            }
            if (want_outputs) {
                if (!rs.mtp_sample.copy_d2h_async(
                        rs.host_mtp_sample_h.data(),
                        static_cast<size_t>(G) * static_cast<size_t>(im.H) * 2u, st) ||
                    !rs.mtp_stack[0].copy_d2h_async(
                        rs.host_mtp_multi_h.data(),
                        static_cast<size_t>(G) * static_cast<size_t>(im.W) * 2u, st)) {
                    im.fail(rs, "mtp graph d2h");
                    return;
                }
            }
            if (!rs.logits_topk_val.copy_d2h_async(
                    rs.host_logits_topk_val.data(),
                    static_cast<size_t>(G) * 2u * 2u, st) ||
                !rs.logits_topk_idx.copy_d2h_async(
                    rs.host_logits_topk_idx.data(),
                    static_cast<size_t>(G) * 2u * 8u, st)) {
                im.fail(rs, "mtp graph topk d2h");
                return;
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "mtp graph replay sync");
                return;
            }
            rs.argmax_call_ok = true;
        });
        im.check_errors("mtp graph replay");
    }
    if (im.profile && im.ranks[0]) {
        const RankState& rs0 = *im.ranks[0];
        im.last_prof.mtp_eh_ms += rs0.prof[22];
        im.last_prof.mtp_hc_ms += rs0.prof[23];
        im.last_prof.mtp_qsa_ms += rs0.prof[24];
        im.last_prof.mtp_qsa_dense_ms += rs0.prof[27];
        im.last_prof.mtp_qsa_kv_ms += rs0.prof[28];
        im.last_prof.mtp_qsa_attn_ms += rs0.prof[29];
        im.last_prof.mtp_moe_ms += rs0.prof[25];
        im.last_prof.mtp_head_ms += rs0.prof[26] + rs0.prof[30];
        im.last_prof.d2h_ms += rs0.prof[31];
        im.last_prof.staging_ms += rs0.prof[32];
        im.last_prof.op_launches += rs0.prof_ops[39];
        for (int i = 0; i < 32; ++i) im.last_prof.cat_ops[i] += rs0.prof_ops[i];
    }
    bool mtp_argmax_merged = false;
    if (want_argmax) {
        const double ta0 = im.profile ? now_ms() : 0.0;
        const bool dev_argmax = want_argmax && !want_logits;
        if (dev_argmax) {
            bool all_ok = true;
            for (int r = 0; r < im.world; ++r)
                if (!im.ranks[r] || !im.ranks[r]->argmax_call_ok) all_ok = false;
            if (all_ok) {
                std::vector<const uint16_t*> tv(static_cast<size_t>(im.world));
                std::vector<const int64_t*> ti(static_cast<size_t>(im.world));
                std::vector<int> vl(static_cast<size_t>(im.world)),
                    vo(static_cast<size_t>(im.world));
                for (int r = 0; r < im.world; ++r) {
                    const RankState& rs = *im.ranks[r];
                    vl[static_cast<size_t>(r)] = rs.vocab_l;
                    vo[static_cast<size_t>(r)] = rs.vocab_off;
                    tv[static_cast<size_t>(r)] = rs.host_logits_topk_val.data();
                    ti[static_cast<size_t>(r)] = rs.host_logits_topk_idx.data();
                }
                mtp_argmax_merged = detail::merge_topk_argmax(
                    G, im.world, vl.data(), vo.data(), tv.data(), ti.data(), *argmax_out);
            }
            if (!mtp_argmax_merged) {
                bool need_copy = false;
                for (int r = 0; r < im.world; ++r)
                    if (!im.ranks[r] || !im.ranks[r]->argmax_full_copied) need_copy = true;
                if (need_copy) {
                    im.tp.run_all([&](int r) {
                        RankState& rs = *im.ranks[r];
                        if (rs.err || rs.argmax_full_copied) return;
                        if (!rs.logits_local.copy_d2h(
                                rs.host_logits_h.data(),
                                static_cast<size_t>(G) *
                                    static_cast<size_t>(rs.vocab_l) * 2u)) {
                            im.fail(rs, "mtp argmax fallback logits d2h");
                            return;
                        }
                        rs.argmax_full_copied = true;
                    });
                    im.check_errors("mtp argmax fallback logits d2h");
                }
            }
        }
        if (!mtp_argmax_merged) im.host_logits_argmax(G, *argmax_out);
        if (mtp_argmax_merged) im.last_prof.argmax_dev_calls += 1.0;
        else im.last_prof.argmax_fallback_calls += 1.0;
        if (im.profile) im.last_prof.argmax_ms += now_ms() - ta0;
    }
    const double th0 = im.profile ? now_ms() : 0.0;
    if (want_outputs) {
        const RankState& rs0 = *im.ranks[0];
        for (int g = 0; g < G; ++g) {
            if (sample_hidden) {
                for (int i = 0; i < im.H; ++i)
                    (*sample_hidden)[static_cast<size_t>(g) * static_cast<size_t>(im.H) +
                                     static_cast<size_t>(i)] =
                        h2f(rs0.host_mtp_sample_h[static_cast<size_t>(g) *
                                                      static_cast<size_t>(im.H) +
                                                  static_cast<size_t>(i)]);
            }
            if (multi_out) {
                for (int i = 0; i < im.W; ++i)
                    (*multi_out)[static_cast<size_t>(g) * static_cast<size_t>(im.W) +
                                 static_cast<size_t>(i)] =
                        h2f(rs0.host_mtp_multi_h[static_cast<size_t>(g) *
                                                     static_cast<size_t>(im.W) +
                                                 static_cast<size_t>(i)]);
            }
        }
    }
    if (want_logits) {
        for (int g = 0; g < G; ++g) {
            float* dst = logits_out->data() + static_cast<size_t>(g) * im.vocab_total;
            for (int r = 0; r < im.world; ++r) {
                const RankState& rs = *im.ranks[r];
                const uint16_t* src =
                    rs.host_logits_h.data() + static_cast<size_t>(g) * rs.vocab_l;
                for (int i = 0; i < rs.vocab_l; ++i)
                    dst[rs.vocab_off + i] = h2f(src[i]);
            }
        }
    }
    if (im.profile) im.last_prof.host_ms += now_ms() - th0;
    if (im.profile) im.last_prof.total_ms = now_ms() - t_begin;
}

void DeviceQwen4Executor::mtp_cells_batch(const std::vector<int>& slots,
                                          const float* multi_hidden, const int* next_tokens,
                                          const int* cell_positions,
                                          std::vector<float>& sample_hidden,
                                          std::vector<float>& multi_out,
                                          std::vector<float>* logits_out,
                                          bool need_outputs) {
    impl_->mtp_cells_batch_impl(slots, multi_hidden, next_tokens, cell_positions,
                                &sample_hidden, &multi_out, logits_out, nullptr, need_outputs);
}

void DeviceQwen4Executor::mtp_cells_batch_argmax(
    const std::vector<int>& slots, const float* multi_hidden, const int* next_tokens,
    const int* cell_positions, std::vector<float>& sample_hidden, std::vector<float>& multi_out,
    std::vector<int>& argmax_out) {
    impl_->mtp_cells_batch_impl(slots, multi_hidden, next_tokens, cell_positions, &sample_hidden,
                                &multi_out, nullptr, &argmax_out, /*need_outputs=*/true);
}

void DeviceQwen4Executor::mtp_draft_chain_argmax(
    const std::vector<int>& slots, const float* anchor_multi, const int* first_tokens,
    const int* first_cell_positions, int K, std::vector<int>& drafts_out,
    std::vector<float>* last_multi_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (!im.mtp_enabled || !im.moe_w4a8)
        throw std::runtime_error("mtp_draft_chain_argmax: MTP unavailable (requires moe_w4a8)");
    const int G = static_cast<int>(slots.size());
    if (G <= 0 || G > kMaxSlots || G > im.slots)
        throw std::runtime_error("mtp_draft_chain_argmax: bad group count");
    if (K <= 0 || K > 8)
        throw std::runtime_error("mtp_draft_chain_argmax: bad K");
    if (!anchor_multi || !first_tokens || !first_cell_positions)
        throw std::runtime_error("mtp_draft_chain_argmax: null input pointer");
    int max_pos_last = 0;
    for (int g = 0; g < G; ++g) {
        const int s = slots[static_cast<size_t>(g)];
        if (s < 0 || s >= im.slots)
            throw std::runtime_error("mtp_draft_chain_argmax: slot out of range");
        for (int c = 0; c < g; ++c) {
            if (slots[static_cast<size_t>(c)] == s)
                throw std::runtime_error("mtp_draft_chain_argmax: duplicate slot");
        }
        const int p0 = first_cell_positions[static_cast<size_t>(g)];
        if (p0 < 0 || p0 + K - 1 >= im.max_seq)
            throw std::runtime_error("mtp_draft_chain_argmax: position out of range");
        if (p0 + K - 1 > max_pos_last) max_pos_last = p0 + K - 1;
    }
    const int Sm_graph =
        (im.pair_kv_window > 0 && im.pair_kv_window < im.max_seq) ? im.pair_kv_window : im.max_seq;
    const bool use_chain_graph = im.mtp_graph && im.graph_active &&
                                 !im.argmax_dev_disabled.load() && (max_pos_last < Sm_graph);
    drafts_out.resize(static_cast<size_t>(K) * static_cast<size_t>(G));
    if (last_multi_out) {
        last_multi_out->resize(static_cast<size_t>(G) * static_cast<size_t>(im.W));
    }
    if (!use_chain_graph) {
        std::vector<float> tmp_sh, m_a, m_b;
        std::vector<int> cur_toks(first_tokens, first_tokens + G);
        std::vector<int> cur_pos(first_cell_positions, first_cell_positions + G);
        std::vector<int> step_arg;
        for (int k = 0; k < K; ++k) {
            const float* in_m = (k == 0) ? anchor_multi : ((k % 2 == 1) ? m_a.data() : m_b.data());
            std::vector<float>& out_m = (k % 2 == 0) ? m_a : m_b;
            im.mtp_cells_batch_impl(slots, in_m, cur_toks.data(), cur_pos.data(), &tmp_sh, &out_m,
                                    nullptr, &step_arg, /*need_outputs=*/true);
            for (int g = 0; g < G; ++g) {
                drafts_out[static_cast<size_t>(k) * static_cast<size_t>(G) +
                           static_cast<size_t>(g)] = step_arg[static_cast<size_t>(g)];
                cur_toks[static_cast<size_t>(g)] = step_arg[static_cast<size_t>(g)];
                cur_pos[static_cast<size_t>(g)] += 1;
            }
        }
        if (last_multi_out) {
            const std::vector<float>& fin = ((K - 1) % 2 == 0) ? m_a : m_b;
            std::memcpy(last_multi_out->data(), fin.data(),
                        static_cast<size_t>(G) * static_cast<size_t>(im.W) * sizeof(float));
        }
        return;
    }

    // Fast path: graphM(G, Sm_graph) chained K times with pure D2D mtp_stack[0] -> mtp_multi_stage
    // handoff, once-per-chain kv_gather_idx staging, incremental 1-col mask updates, and zero
    // mtp_sample / intermediate mtp_stack D2H.
    const int Sm_eff = Sm_graph;
    const float neg = -1.0e9f;
    const TensorView* emb = im.tensor_of("token_embd.weight");
    if (im.tmp_row_f32.size() < static_cast<size_t>(im.H))
        im.tmp_row_f32.resize(static_cast<size_t>(im.H));

    // Step-invariant staging (kv_gather_idx, initial anchor_multi, initial mask, initial kv_idx).
    if (Sm_eff < im.max_seq) {
        for (int lkh = 0; lkh < im.nkv_local; ++lkh) {
            for (int g = 0; g < G; ++g) {
                const int32_t base = (lkh * im.slots + slots[static_cast<size_t>(g)]) * im.max_seq;
                int32_t* dst = im.kv_gather_idx_win_host.data() +
                               (static_cast<size_t>(lkh) * static_cast<size_t>(G) +
                                static_cast<size_t>(g)) *
                                   static_cast<size_t>(Sm_eff);
                for (int sp = 0; sp < Sm_eff; ++sp) dst[sp] = base + sp;
            }
        }
    } else {
        for (int lkh = 0; lkh < im.nkv_local; ++lkh) {
            for (int g = 0; g < G; ++g) {
                im.kv_gather_idx_host[static_cast<size_t>(lkh) * static_cast<size_t>(G) +
                                      static_cast<size_t>(g)] =
                    lkh * im.slots + slots[static_cast<size_t>(g)];
            }
        }
    }
    for (int g = 0; g < G; ++g) {
        const float* mrow = anchor_multi + static_cast<size_t>(g) * static_cast<size_t>(im.W);
        uint16_t* mdst = im.mtp_multi_host.data() +
                         static_cast<size_t>(g) * static_cast<size_t>(im.W);
        for (int i = 0; i < im.W; ++i) mdst[i] = f2h(mrow[i]);
        const int pos0 = first_cell_positions[static_cast<size_t>(g)];
        const int upto = (pos0 < Sm_eff) ? pos0 : Sm_eff - 1;
        float* mask_dst = im.attn_mask_host.data() +
                          static_cast<size_t>(g) * static_cast<size_t>(im.G_q) *
                              static_cast<size_t>(Sm_eff);
        for (int gq = 0; gq < im.G_q; ++gq) {
            float* row = mask_dst + static_cast<size_t>(gq) * static_cast<size_t>(Sm_eff);
            for (int sp = 0; sp <= upto; ++sp) row[sp] = 0.0f;
            for (int sp = upto + 1; sp < Sm_eff; ++sp) row[sp] = neg;
        }
        for (int h = 0; h < im.nkv_local; ++h) {
            int32_t* idx = im.kv_idx_host.data() +
                           static_cast<size_t>(g) * static_cast<size_t>(im.nkv_local) * 3u +
                           static_cast<size_t>(h) * 3u;
            idx[0] = h;
            idx[1] = slots[static_cast<size_t>(g)];
            idx[2] = pos0;
        }
    }
    std::vector<int> step_argmax;
    std::vector<const uint16_t*> tv(static_cast<size_t>(im.world));
    std::vector<const int64_t*> ti(static_cast<size_t>(im.world));
    std::vector<int> vl(static_cast<size_t>(im.world)), vo(static_cast<size_t>(im.world));
    for (int r = 0; r < im.world; ++r) {
        const RankState& rs = *im.ranks[r];
        vl[static_cast<size_t>(r)] = rs.vocab_l;
        vo[static_cast<size_t>(r)] = rs.vocab_off;
        tv[static_cast<size_t>(r)] = rs.host_logits_topk_val.data();
        ti[static_cast<size_t>(r)] = rs.host_logits_topk_idx.data();
    }

    auto stage_step_on_rank = [&](RankState& rs, int k, aclrtStream st) -> bool {
        if (k == 0) {
            const bool gather_ok =
                (Sm_eff < im.max_seq)
                    ? rs.kv_gather_idx_win_i32.copy_h2d_async(
                          im.kv_gather_idx_win_host.data(),
                          static_cast<size_t>(im.nkv_local) * static_cast<size_t>(G) *
                              static_cast<size_t>(Sm_eff) * 4u,
                          st)
                    : rs.kv_gather_idx_i32.copy_h2d_async(
                          im.kv_gather_idx_host.data(),
                          static_cast<size_t>(im.nkv_local) * static_cast<size_t>(G) * 4u, st);
            if (!gather_ok ||
                !rs.mtp_multi_stage.copy_h2d_async(
                    im.mtp_multi_host.data(),
                    static_cast<size_t>(G) * static_cast<size_t>(im.W) * 2u, st)) {
                im.fail(rs, "mtp chain init h2d");
                return false;
            }
        } else {
            const size_t mbytes = static_cast<size_t>(G) * static_cast<size_t>(im.W) * 2u;
            if (aclrtMemcpyAsync(rs.mtp_multi_stage.ptr(), mbytes, rs.mtp_stack[0].ptr(), mbytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, st) != ACL_SUCCESS) {
                im.fail(rs, "mtp chain d2d multi");
                return false;
            }
        }
        if (!rs.mtp_emb_stage.copy_h2d_async(
                im.mtp_emb_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.H) * 2u, st) ||
            !rs.rope_mat.copy_h2d_async(
                im.rope_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.hd_q) *
                    static_cast<size_t>(im.hd_q) * 2u,
                st) ||
            !rs.attn_mask_dev.copy_h2d_async(
                im.attn_mask_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.G_q) *
                    static_cast<size_t>(Sm_eff) * 4u,
                st) ||
            !rs.kv_idx_i32.copy_h2d_async(
                im.kv_idx_host.data(),
                static_cast<size_t>(G) * static_cast<size_t>(im.nkv_local) * 3u * 4u, st)) {
            im.fail(rs, "mtp chain step h2d");
            return false;
        }
        return true;
    };

    for (int k = 0; k < K; ++k) {
        const bool is_last = (k == K - 1);
        for (int g = 0; g < G; ++g) {
            const int token =
                (k == 0) ? first_tokens[static_cast<size_t>(g)]
                         : drafts_out[static_cast<size_t>(k - 1) * static_cast<size_t>(G) +
                                      static_cast<size_t>(g)];
            const int id = (token >= 0 && token < im.vocab_total) ? token : 0;
            emb->row_f32_into(static_cast<int64_t>(id), im.tmp_row_f32.data());
            uint16_t* edst = im.mtp_emb_host.data() +
                             static_cast<size_t>(g) * static_cast<size_t>(im.H);
            for (int i = 0; i < im.H; ++i) edst[i] = f2h(im.tmp_row_f32[static_cast<size_t>(i)]);
            const int pos = first_cell_positions[static_cast<size_t>(g)] + k;
            im.fill_rope_host(pos, im.rope_host.data() +
                                       static_cast<size_t>(g) * static_cast<size_t>(im.hd_q) *
                                           static_cast<size_t>(im.hd_q));
            if (k > 0) {
                float* mask_dst = im.attn_mask_host.data() +
                                  static_cast<size_t>(g) * static_cast<size_t>(im.G_q) *
                                      static_cast<size_t>(Sm_eff);
                for (int gq = 0; gq < im.G_q; ++gq) {
                    mask_dst[static_cast<size_t>(gq) * static_cast<size_t>(Sm_eff) +
                             static_cast<size_t>(pos)] = 0.0f;
                }
                for (int h = 0; h < im.nkv_local; ++h) {
                    im.kv_idx_host[static_cast<size_t>(g) * static_cast<size_t>(im.nkv_local) * 3u +
                                   static_cast<size_t>(h) * 3u + 2u] = pos;
                }
            }
        }
        bool need_capture = false;
        if (k == 0) {
            for (int r = 0; r < im.world; ++r) {
                if (im.ranks[r] && (!im.ranks[r]->graphM_valid ||
                                    im.ranks[r]->graphM_G != G ||
                                    im.ranks[r]->graphM_Sm != Sm_eff))
                    need_capture = true;
            }
        }
        if (need_capture) {
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                aclrtStream st = im.tp.stream(r);
                if (!stage_step_on_rank(rs, k, st)) return;
                if (rs.graphM_valid) {
                    rs.graphM.destroy();
                    rs.graphM_valid = false;
                    rs.graphM_G = 0;
                    rs.graphM_Sm = 0;
                }
                int fstack = 0;
                if (!im.mtp_cell_body_batch(rs, r, G, slots.data(), false, Sm_eff, st,
                                            im.tp.workspace(r), fstack, true) ||
                    !im.matmul_run(rs, st, im.tp.workspace(r), rs.head, rs.mtp_sample.ptr(),
                                   rs.logits_local.ptr(), G) ||
                    !op_topk_last(st, im.tp.workspace(r), rs.logits_local.ptr(),
                                  rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), G,
                                  rs.vocab_l, 2, ACL_FLOAT16)) {
                    rs.err = true;
                    return;
                }
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS)
                    im.fail(rs, "mtp chain warmup sync");
            });
            im.check_errors("mtp chain warmup");
            const double t_cap0 = now_ms();
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                g_op_launches = 0;
                if (!rs.graphM.begin_capture(im.tp.stream(r)))
                    im.fail(rs, "mtp chain begin_capture");
            });
            im.check_errors("mtp chain begin_capture");
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                aclrtStream st = im.tp.stream(r);
                int fstack = 0;
                if (!im.mtp_cell_body_batch(rs, r, G, slots.data(), false, Sm_eff, st,
                                            im.tp.workspace(r), fstack, true) ||
                    !im.matmul_run(rs, st, im.tp.workspace(r), rs.head, rs.mtp_sample.ptr(),
                                   rs.logits_local.ptr(), G) ||
                    !op_topk_last(st, im.tp.workspace(r), rs.logits_local.ptr(),
                                  rs.logits_topk_val.ptr(), rs.logits_topk_idx.ptr(), G,
                                  rs.vocab_l, 2, ACL_FLOAT16)) {
                    rs.err = true;
                }
            });
            im.check_errors("mtp chain capture body");
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                if (!rs.graphM.end_capture(im.tp.stream(r))) {
                    im.fail(rs, "mtp chain end_capture");
                    return;
                }
                rs.captured_opsM = g_op_launches;
                rs.graphM_G = G;
                rs.graphM_Sm = Sm_eff;
                rs.graphM_valid = true;
            });
            im.check_errors("mtp chain end_capture");
            LOG_INFO(std::string("qwen4_device: mtp-") + std::to_string(G) +
                     " (G=" + std::to_string(G) + ", Sm=" + std::to_string(Sm_eff) +
                     ") ACLGraph captured per rank in " +
                     std::to_string(static_cast<long long>(now_ms() - t_cap0)) + " ms, " +
                     std::to_string(im.ranks[0] ? im.ranks[0]->captured_opsM : 0ull) +
                     " device op launches");
        }

        // Single tp.run_all per step in steady state: H2D/D2D + graphM.replay + D2H + sync.
        im.tp.run_all([&](int r) {
            RankState& rs = *im.ranks[r];
            if (rs.err) return;
            aclrtStream st = im.tp.stream(r);
            if (!need_capture && !stage_step_on_rank(rs, k, st)) return;
            if (!rs.graphM.replay(st)) {
                im.fail(rs, "mtp chain replay");
                return;
            }
            if (is_last && last_multi_out && r == 0) {
                if (!rs.mtp_stack[0].copy_d2h_async(
                        rs.host_mtp_multi_h.data(),
                        static_cast<size_t>(G) * static_cast<size_t>(im.W) * 2u, st)) {
                    im.fail(rs, "mtp chain last multi d2h");
                    return;
                }
            }
            if (!rs.logits_topk_val.copy_d2h_async(
                    rs.host_logits_topk_val.data(),
                    static_cast<size_t>(G) * 2u * 2u, st) ||
                !rs.logits_topk_idx.copy_d2h_async(
                    rs.host_logits_topk_idx.data(),
                    static_cast<size_t>(G) * 2u * 8u, st)) {
                im.fail(rs, "mtp chain topk d2h");
                return;
            }
            if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                im.fail(rs, "mtp chain replay sync");
            }
        });
        im.check_errors("mtp chain replay");

        if (!detail::merge_topk_argmax(G, im.world, vl.data(), vo.data(), tv.data(), ti.data(),
                                       step_argmax)) {
            im.tp.run_all([&](int r) {
                RankState& rs = *im.ranks[r];
                if (rs.err) return;
                if (!rs.logits_local.copy_d2h(
                        rs.host_logits_h.data(),
                        static_cast<size_t>(G) * static_cast<size_t>(rs.vocab_l) * 2u)) {
                    im.fail(rs, "mtp chain fallback logits d2h");
                }
            });
            im.check_errors("mtp chain fallback logits d2h");
            im.host_logits_argmax(G, step_argmax);
        }
        for (int g = 0; g < G; ++g) {
            drafts_out[static_cast<size_t>(k) * static_cast<size_t>(G) +
                       static_cast<size_t>(g)] = step_argmax[static_cast<size_t>(g)];
        }
    }

    if (last_multi_out) {
        const RankState& rs0 = *im.ranks[0];
        const size_t n = static_cast<size_t>(G) * static_cast<size_t>(im.W);
        for (size_t i = 0; i < n; ++i) (*last_multi_out)[i] = h2f(rs0.host_mtp_multi_h[i]);
    }
}

void DeviceQwen4Executor::verify_t2_slot0_argmax(const std::vector<int>& token_ids, int pos_offset,
                                                 std::vector<float>* multi_hidden_out,
                                                 std::vector<int>& argmax_out) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    const int T = static_cast<int>(token_ids.size());
    if (T < 2 || T > 8) {
        throw std::runtime_error("verify_t2_slot0_argmax: requires T in [2, 8]");
    }
    const bool use_batch = im.t2_batch && im.moe_w4a8 && !im.debug_stats;
    if (!use_batch) {
        std::vector<float> logits = forward_ex(token_ids, pos_offset, true, multi_hidden_out, true);
        argmax_out.assign(static_cast<size_t>(T), 0);
        for (int t = 0; t < T; ++t) {
            const float* row =
                logits.data() + static_cast<size_t>(t) * static_cast<size_t>(im.vocab_total);
            int best = 0;
            float best_v = row[0];
            for (int v = 1; v < im.vocab_total; ++v) {
                if (row[v] > best_v) {
                    best_v = row[v];
                    best = v;
                }
            }
            argmax_out[static_cast<size_t>(t)] = best;
        }
        return;
    }
    int& im_seq_len = im.slot_seq_len[0];
    const bool incremental = (im_seq_len > 0) && (pos_offset == im_seq_len);
    if (pos_offset != 0 && !incremental) {
        LOG_WARN("qwen4_device: verify_t2_slot0_argmax pos_offset != seq_len, full recompute");
    }
    if (!incremental) im.reset_slot_state(0, true);
    const int pos0 = incremental ? im_seq_len : 0;
    if (static_cast<int64_t>(pos0) + T > static_cast<int64_t>(im.max_seq)) {
        throw std::runtime_error("verify_t2_slot0_argmax: sequence exceeds max_seq_len");
    }
    im.reset_prof();
    im.dbg_reset_stats();
    im.ckpt_T = 0;
    im.ckpt_from_batch = false;
    const double t_start = now_ms();
    std::vector<float> bmulti;
    im.run_batch_forward(token_ids, pos0, T, /*all_logits=*/true, /*out_logits=*/nullptr,
                         multi_hidden_out ? &bmulti : nullptr, /*record_checkpoints=*/true,
                         &argmax_out);
    if (multi_hidden_out) *multi_hidden_out = std::move(bmulti);
    im.ckpt_T = T;
    im.ckpt_from_batch = true;
    im.last_prof.total_ms = now_ms() - t_start;
    im.dbg_print_stats();
}

void DeviceQwen4Executor::mtp_reset_slot(int slot) {
    Impl& im = *impl_;
    if (!im.ok_flag) throw std::runtime_error("DeviceQwen4Executor: not initialized");
    if (slot < 0 || slot >= im.slots)
        throw std::runtime_error("mtp_reset_slot: slot out of range");
    if (!im.mtp_enabled) return;
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) return;
        aclrtStream st = im.tp.stream(r);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            im.fail(rs, "mtp_reset_slot sync");
            return;
        }
        const size_t slice_elems =
            static_cast<size_t>(rs.max_seq) * static_cast<size_t>(rs.hd_q);
        const size_t slice_bytes = slice_elems * (rs.kv_i8 ? 1u : 2u);
        for (int lkh = 0; lkh < rs.nkv_l; ++lkh) {
            const int64_t off_elems =
                (static_cast<int64_t>(lkh) * rs.slots + slot) *
                static_cast<int64_t>(slice_elems);
            if (aclrtMemsetAsync(static_cast<uint8_t*>(rs.mtp_kv_k.ptr()) + off_elems * (rs.kv_i8 ? 1 : 2),
                                 slice_bytes, 0, slice_bytes, st) != ACL_SUCCESS ||
                aclrtMemsetAsync(static_cast<uint8_t*>(rs.mtp_kv_v.ptr()) + off_elems * (rs.kv_i8 ? 1 : 2),
                                 slice_bytes, 0, slice_bytes, st) != ACL_SUCCESS) {
                im.fail(rs, "mtp_reset_slot memset");
                return;
            }
            if (rs.kv_i8) {
                const int64_t off_s = (static_cast<int64_t>(lkh) * rs.slots + slot) * rs.max_seq;
                const size_t sb = static_cast<size_t>(rs.max_seq) * 2u;
                if (aclrtMemsetAsync(off16(rs.mtp_kv_ks.ptr(), off_s), sb, 0, sb, st) != ACL_SUCCESS ||
                    aclrtMemsetAsync(off16(rs.mtp_kv_vs.ptr(), off_s), sb, 0, sb, st) != ACL_SUCCESS) {
                    im.fail(rs, "mtp_reset_slot scale memset");
                    return;
                }
            }
        }
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) im.fail(rs, "mtp_reset_slot zero");
    });
    im.check_errors("mtp_reset_slot");
}

void DeviceQwen4Executor::mtp_reset() {
    Impl& im = *impl_;
    if (!im.ok_flag || !im.mtp_enabled) return;
    im.tp.run_all([&](int r) {
        RankState& rs = *im.ranks[r];
        if (rs.err) return;
        aclrtStream st = im.tp.stream(r);
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
            im.fail(rs, "mtp_reset sync");
            return;
        }
        rs.mtp_kv_k.zero_async(st);
        rs.mtp_kv_v.zero_async(st);
        if (rs.kv_i8) {
            rs.mtp_kv_ks.zero_async(st);
            rs.mtp_kv_vs.zero_async(st);
        }
        if (aclrtSynchronizeStream(st) != ACL_SUCCESS) im.fail(rs, "mtp_reset zero");
    });
    im.check_errors("mtp_reset");
}

#else  // !PROTO_HAS_ASCEND

bool DeviceQwen4Executor::ok() const { return false; }
bool DeviceQwen4Executor::mtp_available() const { return false; }
int DeviceQwen4Executor::world_size() const { return 0; }
const Qwen4Config& DeviceQwen4Executor::config() const {
    static Qwen4Config dummy;
    return dummy;
}
int DeviceQwen4Executor::seq_len() const { return 0; }
const DeviceQwen4Executor::StageProfile& DeviceQwen4Executor::last_profile() const {
    static StageProfile dummy;
    return dummy;
}
void DeviceQwen4Executor::reset() {}
std::vector<float> DeviceQwen4Executor::forward(const std::vector<int>&, int) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
std::vector<float> DeviceQwen4Executor::forward_ex(const std::vector<int>&, int, bool,
                                                   std::vector<float>*, bool) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::rollback_after_verify(int, int) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
int DeviceQwen4Executor::slot_capacity() const { return 0; }
int DeviceQwen4Executor::max_seq_len() const { return 0; }
int DeviceQwen4Executor::slot_seq_len(int) const {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::slot_reset(int) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::set_slot_embed_overrides(int, const std::vector<int>&,
                                                   const std::vector<float>&) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::clear_slot_embed_overrides(int) {}
std::vector<float> DeviceQwen4Executor::slot_forward_ex(int, const std::vector<int>&, int, bool,
                                                        std::vector<float>*) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
std::vector<std::vector<float>> DeviceQwen4Executor::step_batch(const std::vector<int>&,
                                                                const std::vector<int>&,
                                                                const std::vector<int>&, bool) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
std::vector<std::vector<float>> DeviceQwen4Executor::forward_rows(
    const std::vector<int>&, int, const std::vector<int>&, const std::vector<int>&, bool,
    std::vector<float>*) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::verify_pairs_step(const std::vector<int>&, const std::vector<int>&,
                                            const std::vector<int>&, std::vector<float>&,
                                            std::vector<float>*) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::verify_pairs_step_argmax(const std::vector<int>&,
                                                   const std::vector<int>&,
                                                   const std::vector<int>&, std::vector<int>&,
                                                   std::vector<float>*) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::rollback_verify_keep(const std::vector<int>&) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::mtp_layer(const float*, const int*, int, int, std::vector<float>&,
                                    std::vector<float>&) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::head_logits(const float*, int, std::vector<float>&) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::mtp_reset() {}
void DeviceQwen4Executor::mtp_reset_slot(int) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::mtp_cells_batch(const std::vector<int>&, const float*, const int*,
                                          const int*, std::vector<float>&, std::vector<float>&,
                                          std::vector<float>*, bool) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::mtp_cells_batch_argmax(const std::vector<int>&, const float*,
                                                 const int*, const int*, std::vector<float>&,
                                                 std::vector<float>&, std::vector<int>&) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
void DeviceQwen4Executor::verify_t2_slot0_argmax(const std::vector<int>&, int,
                                                 std::vector<float>*, std::vector<int>&) {
    throw std::runtime_error("DeviceQwen4Executor: built without PROTO_HAS_ASCEND");
}
std::string DeviceQwen4Executor::state_fingerprint() const { return ""; }
bool DeviceQwen4Executor::save_slot_snapshot(int, SlotStateSnapshot&, bool) { return false; }
bool DeviceQwen4Executor::restore_slot_snapshot(int, const SlotStateSnapshot&) { return false; }

#endif  // PROTO_HAS_ASCEND

}  // namespace proto::models
