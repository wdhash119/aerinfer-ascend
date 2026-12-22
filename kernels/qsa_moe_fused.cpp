// kernels/qsa_moe_fused.cpp — Fused QSA & MoE Ascend C kernels for Ascend 310P3 (dav-m200).
//
// 1. qsa_qknorm_rope_f16:
//      Fuses Q/K/V split from qkv_out[R, 4608] + Q RMSNorm (8x256) + K RMSNorm (1x256)
//      + partial RoPE (rope_dim=64, half=32) using compact cos_sin[R, 64] (256 KB vs 256 MB!).
//      Replaces 7 ACLNN ops per QSA layer AND eliminates 512 MB H2D rope_mat + 20 dense 256x256 BMMs!
// 2. qsa_gate_mul_f16:
//      Fuses attn[R, 2048] * sigmoid(qkv_out[R, 2048..4096]) -> out[R, 2048].
//      Replaces 2 ACLNN ops per QSA layer (no strided sigmoid intermediate).
// 3. moe_shared_swiglu_f16:
//      Fuses silu(sgu[Tb, 0..SWl]) * sgu[Tb, SWl..2*SWl] -> act[Tb, SWl] (SWl=256).
//      Replaces 2 strided ACLNN ops per MoE layer (-40 ops).
// 4. moe_weighted_combine_f16:
//      Fuses sum_{k=0..7}(w_f32[t,k] * down_out[t,k,:]) + sd_out[t,:] * sgin_sig[t,0] -> y_send[t,:].
//      Replaces 4 ACLNN ops (cast + BMM + shared_scale + add) per MoE layer (-120 ops)
//      and keeps FP32 accumulation precision with minimal HBM traffic!
//
// Fixed Qwen4-35B-A3B TP=2 shapes: nq_l=8, nkv_l=1, hd=256, rope_dim=64, qdim_l=2048,
// kvdim_l=256, Nqkv=4608, H=2048, topk=8, SWl=256.
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t QSA_NQ = 8;
constexpr int32_t QSA_HD = 256;
constexpr int32_t QSA_QDIM = QSA_NQ * QSA_HD;   // 2048
constexpr int32_t QSA_KVDIM = QSA_HD;           // 256
constexpr int32_t QSA_NQKV = 2 * QSA_QDIM + 2 * QSA_KVDIM;  // 4608
constexpr int32_t QSA_ROPE_HALF = 32;           // rope_dim = 64 -> half = 32

constexpr int32_t MOE_H = 2048;
constexpr int32_t MOE_TK = 8;
constexpr int32_t MOE_SWL = 256;

// ---------------------------------------------------------------------------
// 1. qsa_qknorm_rope_f16:
//    qkv_gm:     [R, 4608] fp16  ([q:2048 | gate:2048 | k:256 | v:256])
//    q_norm_gm:  [256]     fp16
//    k_norm_gm:  [256]     fp16
//    cos_sin_gm: [R, 64]   fp16  ([cos:32 | sin:32])
//    q_rope_gm:  [R, 2048] fp16
//    k_rope_gm:  [R, 256]  fp16
//    v_out_gm:   [R, 256]  fp16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_qknorm_rope_f16(
    GM_ADDR qkv_gm, GM_ADDR q_norm_gm, GM_ADDR k_norm_gm, GM_ADDR cos_sin_gm,
    GM_ADDR q_rope_gm, GM_ADDR k_rope_gm, GM_ADDR v_out_gm,
    int64_t R, float eps) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (R + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > R) r1 = R;
  if (r0 >= r1) return;

  constexpr int32_t BR = 4;  // 4 rows per batch
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_qnh, b_knh, b_qnf, b_knf;
  TBuf<TPosition::VECCALC> b_qh, b_kvh, b_csh, b_qf, b_kf, b_csf, b_sq, b_r1;
  TBuf<TPosition::VECCALC> b_x0, b_x1, b_t0, b_t1, b_qo, b_ko;
  pipe.InitBuffer(b_qnh, QSA_HD * 2);             //  512 B
  pipe.InitBuffer(b_knh, QSA_HD * 2);             //  512 B
  pipe.InitBuffer(b_qnf, QSA_HD * 4);             //  1 KB
  pipe.InitBuffer(b_knf, QSA_HD * 4);             //  1 KB
  pipe.InitBuffer(b_qh, BR * QSA_QDIM * 2);       // 16 KB
  pipe.InitBuffer(b_kvh, BR * 512 * 2);           //  4 KB (k:256 + v:256 contiguous!)
  pipe.InitBuffer(b_csh, BR * 64 * 2);            // 512 B
  pipe.InitBuffer(b_qf, BR * QSA_QDIM * 4);       // 32 KB
  pipe.InitBuffer(b_kf, BR * QSA_HD * 4);         //  4 KB
  pipe.InitBuffer(b_csf, BR * 64 * 4);            //  1 KB
  pipe.InitBuffer(b_sq, BR * QSA_QDIM * 4);       // 32 KB
  pipe.InitBuffer(b_r1, BR * QSA_NQ * 4 * 4);     // 512 B (4 blocks of 64 per 256-dim head)
  pipe.InitBuffer(b_x0, QSA_ROPE_HALF * 4);       // 128 B
  pipe.InitBuffer(b_x1, QSA_ROPE_HALF * 4);       // 128 B
  pipe.InitBuffer(b_t0, QSA_ROPE_HALF * 4);       // 128 B
  pipe.InitBuffer(b_t1, QSA_ROPE_HALF * 4);       // 128 B
  pipe.InitBuffer(b_qo, BR * QSA_QDIM * 2);       // 16 KB
  pipe.InitBuffer(b_ko, BR * QSA_HD * 2);         //  2 KB
  // Total UB ~ 112 KB << 256 KB

  auto qnh = b_qnh.Get<half>();
  auto knh = b_knh.Get<half>();
  auto qnf = b_qnf.Get<float>();
  auto knf = b_knf.Get<float>();
  auto qh = b_qh.Get<half>();
  auto kvh = b_kvh.Get<half>();
  auto csh = b_csh.Get<half>();
  auto qf = b_qf.Get<float>();
  auto kf = b_kf.Get<float>();
  auto csf = b_csf.Get<float>();
  auto sq = b_sq.Get<float>();
  auto r1b = b_r1.Get<float>();
  auto x0 = b_x0.Get<float>();
  auto x1 = b_x1.Get<float>();
  auto t0 = b_t0.Get<float>();
  auto t1 = b_t1.Get<float>();
  auto qo = b_qo.Get<half>();
  auto ko = b_ko.Get<half>();

  GlobalTensor<half> g_qkv, g_qn, g_kn, g_cs, g_qr, g_kr, g_vo;
  g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_gm), R * QSA_NQKV);
  g_qn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_norm_gm), QSA_HD);
  g_kn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_norm_gm), QSA_HD);
  g_cs.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cos_sin_gm), R * 64);
  g_qr.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_rope_gm), R * QSA_QDIM);
  g_kr.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_rope_gm), R * QSA_KVDIM);
  g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_out_gm), R * QSA_KVDIM);

  DataCopy(qnh, g_qn, QSA_HD);
  DataCopy(knh, g_kn, QSA_HD);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Cast(qnf, qnh, RoundMode::CAST_NONE, QSA_HD);
  Cast(knf, knh, RoundMode::CAST_NONE, QSA_HD);
  PipeBarrier<PIPE_V>();

  const float inv_hd = 1.0f / static_cast<float>(QSA_HD);
  const uint16_t q_blk = QSA_QDIM / 16;                // 128
  const uint16_t q_gap = (QSA_NQKV - QSA_QDIM) / 16;   // 160
  const uint16_t kv_blk = 512 / 16;                    // 32 (k+v contiguous)
  const uint16_t kv_gap = (QSA_NQKV - 512) / 16;       // 256

  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    const int32_t q_elems = n * QSA_QDIM;
    const int32_t q_heads = n * QSA_NQ;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams cp_q{static_cast<uint16_t>(n), q_blk, q_gap, 0};
    DataCopyParams cp_kv{static_cast<uint16_t>(n), kv_blk, kv_gap, 0};
    DataCopy(qh, g_qkv[r * QSA_NQKV], cp_q);
    DataCopy(kvh, g_qkv[r * QSA_NQKV + 2 * QSA_QDIM], cp_kv);
    DataCopy(csh, g_cs[r * 64], n * 64);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Cast Q [n, 2048] and cos_sin [n, 64] to FP32.
    Cast(qf, qh, RoundMode::CAST_NONE, q_elems);
    Cast(csf, csh, RoundMode::CAST_NONE, n * 64);
    // Cast K rows (first 256 halfs of each 512-half kvh row).
    for (int32_t i = 0; i < n; ++i) {
      Cast(kf[i * QSA_HD], kvh[i * 512], RoundMode::CAST_NONE, QSA_HD);
    }
    PipeBarrier<PIPE_V>();

    // RMSNorm Q: 4 blocks of 64 floats per 256-dim head.
    Mul(sq, qf, qf, q_elems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r1b, sq, 64, q_heads * 4, 1, 1, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float q_inv[BR * QSA_NQ];
    for (int32_t h = 0; h < q_heads; ++h) {
      float s = r1b.GetValue(h * 4 + 0) + r1b.GetValue(h * 4 + 1) +
                r1b.GetValue(h * 4 + 2) + r1b.GetValue(h * 4 + 3);
      q_inv[h] = 1.0f / sqrt(s * inv_hd + eps);
    }
    for (int32_t h = 0; h < q_heads; ++h) {
      Muls(qf[h * QSA_HD], qf[h * QSA_HD], q_inv[h], QSA_HD);
    }
    PipeBarrier<PIPE_V>();
    // Multiply by q_norm[256] (4 blocks of 64 per head).
    for (int32_t b = 0; b < 4; ++b) {
      Mul(qf[b * 64], qf[b * 64], qnf[b * 64], 64, q_heads, {1, 1, 1, 32, 32, 0});
    }

    // RMSNorm K: n heads of 256 floats.
    Mul(sq, kf, kf, n * QSA_HD);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r1b, sq, 64, n * 4, 1, 1, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float k_inv[BR];
    for (int32_t i = 0; i < n; ++i) {
      float s = r1b.GetValue(i * 4 + 0) + r1b.GetValue(i * 4 + 1) +
                r1b.GetValue(i * 4 + 2) + r1b.GetValue(i * 4 + 3);
      k_inv[i] = 1.0f / sqrt(s * inv_hd + eps);
    }
    for (int32_t i = 0; i < n; ++i) {
      Muls(kf[i * QSA_HD], kf[i * QSA_HD], k_inv[i], QSA_HD);
    }
    PipeBarrier<PIPE_V>();
    for (int32_t b = 0; b < 4; ++b) {
      Mul(kf[b * 64], kf[b * 64], knf[b * 64], 64, n, {1, 1, 1, 32, 32, 0});
    }
    PipeBarrier<PIPE_V>();

    // Partial RoPE on first 64 dims (half=32) for each row i and all Q heads + K head.
    // out[0..31]  = y[0..31]  * cos - y[32..63] * sin
    // out[32..63] = y[0..31]  * sin + y[32..63] * cos
    for (int32_t i = 0; i < n; ++i) {
      auto cos_v = csf[i * 64];
      auto sin_v = csf[i * 64 + QSA_ROPE_HALF];
      for (int32_t h = 0; h < QSA_NQ; ++h) {
        const int32_t off = (i * QSA_NQ + h) * QSA_HD;
        auto y0 = qf[off];
        auto y1 = qf[off + QSA_ROPE_HALF];
        Mul(x0, y0, cos_v, QSA_ROPE_HALF);
        Mul(t0, y1, sin_v, QSA_ROPE_HALF);
        Mul(x1, y0, sin_v, QSA_ROPE_HALF);
        Mul(t1, y1, cos_v, QSA_ROPE_HALF);
        PipeBarrier<PIPE_V>();
        Sub(y0, x0, t0, QSA_ROPE_HALF);
        Add(y1, x1, t1, QSA_ROPE_HALF);
        PipeBarrier<PIPE_V>();
      }
      {
        const int32_t off = i * QSA_HD;
        auto y0 = kf[off];
        auto y1 = kf[off + QSA_ROPE_HALF];
        Mul(x0, y0, cos_v, QSA_ROPE_HALF);
        Mul(t0, y1, sin_v, QSA_ROPE_HALF);
        Mul(x1, y0, sin_v, QSA_ROPE_HALF);
        Mul(t1, y1, cos_v, QSA_ROPE_HALF);
        PipeBarrier<PIPE_V>();
        Sub(y0, x0, t0, QSA_ROPE_HALF);
        Add(y1, x1, t1, QSA_ROPE_HALF);
        PipeBarrier<PIPE_V>();
      }
    }

    Cast(qo, qf, RoundMode::CAST_NONE, q_elems);
    Cast(ko, kf, RoundMode::CAST_NONE, n * QSA_HD);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(g_qr[r * QSA_QDIM], qo, q_elems);
    DataCopy(g_kr[r * QSA_KVDIM], ko, n * QSA_KVDIM);
    // Write V rows (second 256 halfs of each 512-half kvh row).
    DataCopyParams wr_v{static_cast<uint16_t>(n), 16, 16, 0};
    DataCopy(g_vo[r * QSA_KVDIM], kvh[QSA_KVDIM], wr_v);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 2. qsa_gate_mul_f16:
//    attn_gm: [R, 2048] fp16
//    qkv_gm:  [R, 4608] fp16  (gate slice at col offset 2048, width 2048)
//    out_gm:  [R, 2048] fp16  = attn * sigmoid(gate)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_gate_mul_f16(
    GM_ADDR attn_gm, GM_ADDR qkv_gm, GM_ADDR out_gm, int64_t R) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (R + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > R) r1 = R;
  if (r0 >= r1) return;

  constexpr int32_t BR = 4;  // 4 * 2048 = 8192 elems
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_ah, b_gh, b_af, b_gf, b_oh;
  pipe.InitBuffer(b_ah, BR * QSA_QDIM * 2);   // 16 KB
  pipe.InitBuffer(b_gh, BR * QSA_QDIM * 2);   // 16 KB
  pipe.InitBuffer(b_af, BR * QSA_QDIM * 4);   // 32 KB
  pipe.InitBuffer(b_gf, BR * QSA_QDIM * 4);   // 32 KB
  pipe.InitBuffer(b_oh, BR * QSA_QDIM * 2);   // 16 KB
  // Total = 112 KB

  auto ah = b_ah.Get<half>();
  auto gh = b_gh.Get<half>();
  auto af = b_af.Get<float>();
  auto gf = b_gf.Get<float>();
  auto oh = b_oh.Get<half>();

  GlobalTensor<half> g_a, g_qkv, g_out;
  g_a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attn_gm), R * QSA_QDIM);
  g_qkv.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv_gm), R * QSA_NQKV);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), R * QSA_QDIM);

  const uint16_t g_blk = QSA_QDIM / 16;
  const uint16_t g_gap = (QSA_NQKV - QSA_QDIM) / 16;

  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    const int32_t elems = n * QSA_QDIM;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(ah, g_a[r * QSA_QDIM], elems);
    DataCopyParams cp_g{static_cast<uint16_t>(n), g_blk, g_gap, 0};
    DataCopy(gh, g_qkv[r * QSA_NQKV + QSA_QDIM], cp_g);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(af, ah, RoundMode::CAST_NONE, elems);
    Cast(gf, gh, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Muls(gf, gf, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(gf, gf, elems);
    PipeBarrier<PIPE_V>();
    Adds(gf, gf, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(af, af, gf, elems);
    PipeBarrier<PIPE_V>();
    Cast(oh, af, RoundMode::CAST_NONE, elems);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(g_out[r * QSA_QDIM], oh, elems);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 3. moe_shared_swiglu_f16:
//    sgu_gm: [Tb, 512] fp16  ([gate:256 | up:256])
//    out_gm: [Tb, 256] fp16  = silu(gate) * up
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void moe_shared_swiglu_f16(
    GM_ADDR sgu_gm, GM_ADDR out_gm, int64_t Tb) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (Tb + bnum - 1) / bnum;
  const int64_t t0 = bid * per;
  int64_t t1 = t0 + per;
  if (t1 > Tb) t1 = Tb;
  if (t0 >= t1) return;

  constexpr int32_t BT = 16;  // 16 * 256 = 4096 elems
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_gh, b_uh, b_gf, b_uf, b_tmp, b_oh;
  pipe.InitBuffer(b_gh, BT * MOE_SWL * 2);   //  8 KB
  pipe.InitBuffer(b_uh, BT * MOE_SWL * 2);   //  8 KB
  pipe.InitBuffer(b_gf, BT * MOE_SWL * 4);   // 16 KB
  pipe.InitBuffer(b_uf, BT * MOE_SWL * 4);   // 16 KB
  pipe.InitBuffer(b_tmp, BT * MOE_SWL * 4);  // 16 KB
  pipe.InitBuffer(b_oh, BT * MOE_SWL * 2);   //  8 KB

  auto gh = b_gh.Get<half>();
  auto uh = b_uh.Get<half>();
  auto gf = b_gf.Get<float>();
  auto uf = b_uf.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto oh = b_oh.Get<half>();

  GlobalTensor<half> g_sgu, g_out;
  g_sgu.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sgu_gm), Tb * 2 * MOE_SWL);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), Tb * MOE_SWL);

  for (int64_t t = t0; t < t1; t += BT) {
    const int32_t n = static_cast<int32_t>((t1 - t < BT) ? (t1 - t) : BT);
    const int32_t elems = n * MOE_SWL;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams cp{static_cast<uint16_t>(n), MOE_SWL / 16, MOE_SWL / 16, 0};
    DataCopy(gh, g_sgu[t * 2 * MOE_SWL], cp);
    DataCopy(uh, g_sgu[t * 2 * MOE_SWL + MOE_SWL], cp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(gf, gh, RoundMode::CAST_NONE, elems);
    Cast(uf, uh, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Muls(tmp, gf, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, elems);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Mul(gf, gf, uf, elems);
    PipeBarrier<PIPE_V>();
    Div(gf, gf, tmp, elems);
    PipeBarrier<PIPE_V>();
    Cast(oh, gf, RoundMode::CAST_NONE, elems);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(g_out[t * MOE_SWL], oh, elems);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 4. moe_weighted_combine_f16:
//    down_gm:     [Tb, 8, 2048] fp16  (routed expert down outputs)
//    w_gm:        [Tb, 8]       fp32  (normalized router weights)
//    sd_gm:       [Tb, 2048]    fp16  (shared expert down output)
//    sgin_sig_gm: [Tb, 16]      fp16  (col 0 is sigmoid(sgin.x))
//    out_gm:      [Tb, 2048]    fp16  = sum_k(w[t,k]*down[t,k,:]) + sd[t,:]*sgin_sig[t,0]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void moe_weighted_combine_f16(
    GM_ADDR down_gm, GM_ADDR w_gm, GM_ADDR sd_gm, GM_ADDR sgin_sig_gm,
    GM_ADDR out_gm, int64_t Tb) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (Tb + bnum - 1) / bnum;
  const int64_t t0 = bid * per;
  int64_t t1 = t0 + per;
  if (t1 > Tb) t1 = Tb;
  if (t0 >= t1) return;

  // Double-buffered input loads (ping-pong p = 0, 1) to overlap 36 KB DMA with 8x Axpy!
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_dn0, b_dn1, b_sd0, b_sd1, b_w0, b_w1, b_sg0, b_sg1;
  TBuf<TPosition::VECCALC> b_acc, b_tmp, b_sgf, b_out0, b_out1;
  pipe.InitBuffer(b_dn0, MOE_TK * MOE_H * 2);   // 32 KB
  pipe.InitBuffer(b_dn1, MOE_TK * MOE_H * 2);   // 32 KB
  pipe.InitBuffer(b_sd0, MOE_H * 2);            //  4 KB
  pipe.InitBuffer(b_sd1, MOE_H * 2);            //  4 KB
  pipe.InitBuffer(b_w0, 16 * 4);                // 64 B
  pipe.InitBuffer(b_w1, 16 * 4);                // 64 B
  pipe.InitBuffer(b_sg0, 16 * 2);               // 32 B
  pipe.InitBuffer(b_sg1, 16 * 2);               // 32 B
  pipe.InitBuffer(b_acc, MOE_H * 4);            //  8 KB
  pipe.InitBuffer(b_tmp, MOE_H * 4);            //  8 KB
  pipe.InitBuffer(b_sgf, 16 * 4);               // 64 B
  pipe.InitBuffer(b_out0, MOE_H * 2);           //  4 KB
  pipe.InitBuffer(b_out1, MOE_H * 2);           //  4 KB
  // Total UB = 96.3 KB << 256 KB

  LocalTensor<half> dn_h[2] = {b_dn0.Get<half>(), b_dn1.Get<half>()};
  LocalTensor<half> sd_h[2] = {b_sd0.Get<half>(), b_sd1.Get<half>()};
  LocalTensor<float> w_f[2] = {b_w0.Get<float>(), b_w1.Get<float>()};
  LocalTensor<half> sg_h[2] = {b_sg0.Get<half>(), b_sg1.Get<half>()};
  LocalTensor<half> out_h[2] = {b_out0.Get<half>(), b_out1.Get<half>()};
  auto acc = b_acc.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto sgf = b_sgf.Get<float>();

  GlobalTensor<half> g_dn, g_sd, g_sg, g_out;
  GlobalTensor<float> g_w;
  g_dn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(down_gm), Tb * MOE_TK * MOE_H);
  g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_gm), Tb * MOE_TK);
  g_sd.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sd_gm), Tb * MOE_H);
  g_sg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sgin_sig_gm), Tb * 16);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), Tb * MOE_H);

  // Prime ping-pong events: slots 0 & 1 initially free for MTE2 and MTE3.
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  // Prefetch first token into slot 0.
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  DataCopy(dn_h[0], g_dn[t0 * MOE_TK * MOE_H], MOE_TK * MOE_H);
  DataCopy(sd_h[0], g_sd[t0 * MOE_H], MOE_H);
  DataCopy(w_f[0], g_w[t0 * MOE_TK], 8);
  DataCopy(sg_h[0], g_sg[t0 * 16], 16);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

  for (int64_t t = t0; t < t1; ++t) {
    const int32_t p = static_cast<int32_t>((t - t0) & 1);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;
    // Overlap next token's MTE2 load into slot 1-p while computing slot p!
    if (t + 1 < t1) {
      const int32_t np = p ^ 1;
      const event_t nev = (np == 0) ? EVENT_ID0 : EVENT_ID1;
      WaitFlag<HardEvent::V_MTE2>(nev);
      DataCopy(dn_h[np], g_dn[(t + 1) * MOE_TK * MOE_H], MOE_TK * MOE_H);
      DataCopy(sd_h[np], g_sd[(t + 1) * MOE_H], MOE_H);
      DataCopy(w_f[np], g_w[(t + 1) * MOE_TK], 8);
      DataCopy(sg_h[np], g_sg[(t + 1) * 16], 16);
      SetFlag<HardEvent::MTE2_V>(nev);
    }

    WaitFlag<HardEvent::MTE2_V>(ev);
    Cast(sgf, sg_h[p], RoundMode::CAST_NONE, 16);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float wv[MOE_TK];
    for (int32_t k = 0; k < MOE_TK; ++k) wv[k] = w_f[p].GetValue(k);
    const float sc_sh = sgf.GetValue(0);

    // Start acc with shared expert: acc = sd * sc_sh
    Cast(acc, sd_h[p], RoundMode::CAST_NONE, MOE_H);
    PipeBarrier<PIPE_V>();
    Muls(acc, acc, sc_sh, MOE_H);
    PipeBarrier<PIPE_V>();

    // Accumulate 8 routed experts: acc += down[k] * wv[k]
    for (int32_t k = 0; k < MOE_TK; ++k) {
      Cast(tmp, dn_h[p][k * MOE_H], RoundMode::CAST_NONE, MOE_H);
      PipeBarrier<PIPE_V>();
      Axpy(acc, tmp, wv[k], MOE_H);
      PipeBarrier<PIPE_V>();
    }

    // Release input buffer p for future MTE2!
    SetFlag<HardEvent::V_MTE2>(ev);

    // Wait for out_h[p] MTE3 completion before writing new output.
    WaitFlag<HardEvent::MTE3_V>(ev);
    Cast(out_h[p], acc, RoundMode::CAST_NONE, MOE_H);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopy(g_out[t * MOE_H], out_h[p], MOE_H);
    SetFlag<HardEvent::MTE3_V>(ev);
  }

  // Drain remaining events cleanly.
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
}

// ---------------------------------------------------------------------------
// 5. moe_gather_packed_x_f16:
//    Replaces 4x op_index_select_rows in grouped MoE prefill with 1 ping-pong DMA kernel.
//    x_low_gm:      [Tb, 1024]    int8
//    x_high_gm:     [Tb, 1024]    int8
//    x_scale_gm:    [Tb, 128]     fp32
//    x_sum_gm:      [Tb, 128]     fp32
//    sorted_tok_gm: [R_tot]       int32
//    gx_low_gm:     [R_tot, 1024] int8
//    gx_high_gm:    [R_tot, 1024] int8
//    gx_scale_gm:   [R_tot, 128]  fp32
//    gx_sum_gm:     [R_tot, 128]  fp32
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void moe_gather_packed_x_f16(
    GM_ADDR x_low_gm, GM_ADDR x_high_gm, GM_ADDR x_scale_gm, GM_ADDR x_sum_gm,
    GM_ADDR sorted_tok_gm,
    GM_ADDR gx_low_gm, GM_ADDR gx_high_gm, GM_ADDR gx_scale_gm, GM_ADDR gx_sum_gm,
    int64_t R_tot, int64_t Tb) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (R_tot + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > R_tot) r1 = R_tot;
  if (r0 >= r1) return;

  constexpr int32_t BR = 16;
  constexpr int32_t LOW_B = MOE_H / 2;       // 1024 int8
  constexpr int32_t SC_F = (MOE_H / 128) * 8;  // 128 fp32

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_lo0, b_lo1, b_hi0, b_hi1, b_sc0, b_sc1, b_sm0, b_sm1, b_idx;
  pipe.InitBuffer(b_lo0, BR * LOW_B);       // 16 KB
  pipe.InitBuffer(b_lo1, BR * LOW_B);       // 16 KB
  pipe.InitBuffer(b_hi0, BR * LOW_B);       // 16 KB
  pipe.InitBuffer(b_hi1, BR * LOW_B);       // 16 KB
  pipe.InitBuffer(b_sc0, BR * SC_F * 4);    //  8 KB
  pipe.InitBuffer(b_sc1, BR * SC_F * 4);    //  8 KB
  pipe.InitBuffer(b_sm0, BR * SC_F * 4);    //  8 KB
  pipe.InitBuffer(b_sm1, BR * SC_F * 4);    //  8 KB
  pipe.InitBuffer(b_idx, 64 * 4);           // 256 B (64 int32 indices per batch)
  // Total UB = 96.25 KB << 256 KB

  LocalTensor<int8_t> lo[2] = {b_lo0.Get<int8_t>(), b_lo1.Get<int8_t>()};
  LocalTensor<int8_t> hi[2] = {b_hi0.Get<int8_t>(), b_hi1.Get<int8_t>()};
  LocalTensor<float> sc[2] = {b_sc0.Get<float>(), b_sc1.Get<float>()};
  LocalTensor<float> sm[2] = {b_sm0.Get<float>(), b_sm1.Get<float>()};
  auto idx_b = b_idx.Get<int32_t>();

  GlobalTensor<int8_t> g_xlo, g_xhi, g_glo, g_ghi;
  GlobalTensor<float> g_xsc, g_xsm, g_gsc, g_gsm;
  GlobalTensor<int32_t> g_tok;
  g_xlo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_low_gm), Tb * LOW_B);
  g_xhi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_high_gm), Tb * LOW_B);
  g_xsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_scale_gm), Tb * SC_F);
  g_xsm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sum_gm), Tb * SC_F);
  g_tok.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sorted_tok_gm), R_tot + 64);
  g_glo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gx_low_gm), R_tot * LOW_B);
  g_ghi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gx_high_gm), R_tot * LOW_B);
  g_gsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gx_scale_gm), R_tot * SC_F);
  g_gsm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gx_sum_gm), R_tot * SC_F);

  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

  int32_t p = 0;
  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    const int32_t idx_aligned = ((n + 7) & ~7);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;

    SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    DataCopy(idx_b, g_tok[r], idx_aligned);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    for (int32_t i = 0; i < n; ++i) {
      int64_t tok = static_cast<int64_t>(idx_b.GetValue(i));
      if (tok < 0 || tok >= Tb) tok = 0;
      DataCopy(lo[p][i * LOW_B], g_xlo[tok * LOW_B], LOW_B);
      DataCopy(hi[p][i * LOW_B], g_xhi[tok * LOW_B], LOW_B);
      DataCopy(sc[p][i * SC_F], g_xsc[tok * SC_F], SC_F);
      DataCopy(sm[p][i * SC_F], g_xsm[tok * SC_F], SC_F);
    }
    SetFlag<HardEvent::MTE2_MTE3>(ev);

    WaitFlag<HardEvent::MTE2_MTE3>(ev);
    DataCopy(g_glo[r * LOW_B], lo[p], n * LOW_B);
    DataCopy(g_ghi[r * LOW_B], hi[p], n * LOW_B);
    DataCopy(g_gsc[r * SC_F], sc[p], n * SC_F);
    DataCopy(g_gsm[r * SC_F], sm[p], n * SC_F);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
    p ^= 1;
  }

  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// ---------------------------------------------------------------------------
// 6. moe_weighted_combine_indexed_f16:
//    Fuses unpermute(dn_grouped[inv_perm[t, k]]) + weighted combine + shared expert add!
//    Eliminates 128 MB DDR RW op_index_select_rows per layer in grouped MoE prefill.
//    dn_grouped_gm: [R_tot, 2048] fp16
//    inv_perm_gm:   [Tb, 8]       int32
//    w_gm:          [Tb, 8]       fp32
//    sd_gm:         [Tb, 2048]    fp16
//    sgin_sig_gm:   [Tb, 16]      fp16
//    out_gm:        [Tb, 2048]    fp16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void moe_weighted_combine_indexed_f16(
    GM_ADDR dn_grouped_gm, GM_ADDR inv_perm_gm, GM_ADDR w_gm, GM_ADDR sd_gm,
    GM_ADDR sgin_sig_gm, GM_ADDR out_gm, int64_t Tb, int64_t R_tot) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (Tb + bnum - 1) / bnum;
  const int64_t t0 = bid * per;
  int64_t t1 = t0 + per;
  if (t1 > Tb) t1 = Tb;
  if (t0 >= t1) return;

  constexpr int32_t IP_BLK = 32;  // prefetch 32 tokens' inv_perm (256 int32 = 1 KB) at a time
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_dn0, b_dn1, b_sd0, b_sd1, b_w0, b_w1, b_sg0, b_sg1;
  TBuf<TPosition::VECCALC> b_acc, b_tmp, b_sgf, b_out0, b_out1, b_ip;
  pipe.InitBuffer(b_dn0, MOE_TK * MOE_H * 2);   // 32 KB
  pipe.InitBuffer(b_dn1, MOE_TK * MOE_H * 2);   // 32 KB
  pipe.InitBuffer(b_sd0, MOE_H * 2);            //  4 KB
  pipe.InitBuffer(b_sd1, MOE_H * 2);            //  4 KB
  pipe.InitBuffer(b_w0, 16 * 4);                // 64 B
  pipe.InitBuffer(b_w1, 16 * 4);                // 64 B
  pipe.InitBuffer(b_sg0, 16 * 2);               // 32 B
  pipe.InitBuffer(b_sg1, 16 * 2);               // 32 B
  pipe.InitBuffer(b_acc, MOE_H * 4);            //  8 KB
  pipe.InitBuffer(b_tmp, MOE_H * 4);            //  8 KB
  pipe.InitBuffer(b_sgf, 16 * 4);               // 64 B
  pipe.InitBuffer(b_out0, MOE_H * 2);           //  4 KB
  pipe.InitBuffer(b_out1, MOE_H * 2);           //  4 KB
  pipe.InitBuffer(b_ip, IP_BLK * MOE_TK * 4);   //  1 KB
  // Total UB = 97.3 KB << 256 KB

  LocalTensor<half> dn_h[2] = {b_dn0.Get<half>(), b_dn1.Get<half>()};
  LocalTensor<half> sd_h[2] = {b_sd0.Get<half>(), b_sd1.Get<half>()};
  LocalTensor<float> w_f[2] = {b_w0.Get<float>(), b_w1.Get<float>()};
  LocalTensor<half> sg_h[2] = {b_sg0.Get<half>(), b_sg1.Get<half>()};
  LocalTensor<half> out_h[2] = {b_out0.Get<half>(), b_out1.Get<half>()};
  auto acc = b_acc.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto sgf = b_sgf.Get<float>();
  auto ip_b = b_ip.Get<int32_t>();

  GlobalTensor<half> g_dn, g_sd, g_sg, g_out;
  GlobalTensor<float> g_w;
  GlobalTensor<int32_t> g_ip;
  g_dn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dn_grouped_gm), R_tot * MOE_H);
  g_ip.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inv_perm_gm), Tb * MOE_TK + 64);
  g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_gm), Tb * MOE_TK);
  g_sd.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sd_gm), Tb * MOE_H);
  g_sg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sgin_sig_gm), Tb * 16);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), Tb * MOE_H);

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  int32_t ip_cache[IP_BLK * MOE_TK];
  int64_t ip_base = -IP_BLK;

  // Load initial inv_perm block for t0
  {
    ip_base = t0;
    const int32_t cnt = static_cast<int32_t>((t1 - t0 < IP_BLK) ? (t1 - t0) : IP_BLK);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    DataCopy(ip_b, g_ip[t0 * MOE_TK], cnt * MOE_TK);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
    for (int32_t i = 0; i < cnt * MOE_TK; ++i) ip_cache[i] = ip_b.GetValue(i);
  }

  // Prefetch first token into slot 0
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  for (int32_t k = 0; k < MOE_TK; ++k) {
    int64_t row_k = static_cast<int64_t>(ip_cache[k]);
    if (row_k < 0 || row_k >= R_tot) row_k = 0;
    DataCopy(dn_h[0][k * MOE_H], g_dn[row_k * MOE_H], MOE_H);
  }
  DataCopy(sd_h[0], g_sd[t0 * MOE_H], MOE_H);
  DataCopy(w_f[0], g_w[t0 * MOE_TK], 8);
  DataCopy(sg_h[0], g_sg[t0 * 16], 16);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

  for (int64_t t = t0; t < t1; ++t) {
    const int32_t p = static_cast<int32_t>((t - t0) & 1);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;

    if (t + 1 < t1) {
      const int64_t tn = t + 1;
      if (tn - ip_base >= IP_BLK) {
        ip_base = tn;
        const int32_t cnt = static_cast<int32_t>((t1 - tn < IP_BLK) ? (t1 - tn) : IP_BLK);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
        DataCopy(ip_b, g_ip[tn * MOE_TK], cnt * MOE_TK);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        for (int32_t i = 0; i < cnt * MOE_TK; ++i) ip_cache[i] = ip_b.GetValue(i);
      }
      const int32_t np = p ^ 1;
      const event_t nev = (np == 0) ? EVENT_ID0 : EVENT_ID1;
      const int32_t loff = static_cast<int32_t>(tn - ip_base) * MOE_TK;
      WaitFlag<HardEvent::V_MTE2>(nev);
      for (int32_t k = 0; k < MOE_TK; ++k) {
        int64_t row_k = static_cast<int64_t>(ip_cache[loff + k]);
        if (row_k < 0 || row_k >= R_tot) row_k = 0;
        DataCopy(dn_h[np][k * MOE_H], g_dn[row_k * MOE_H], MOE_H);
      }
      DataCopy(sd_h[np], g_sd[tn * MOE_H], MOE_H);
      DataCopy(w_f[np], g_w[tn * MOE_TK], 8);
      DataCopy(sg_h[np], g_sg[tn * 16], 16);
      SetFlag<HardEvent::MTE2_V>(nev);
    }

    WaitFlag<HardEvent::MTE2_V>(ev);
    Cast(sgf, sg_h[p], RoundMode::CAST_NONE, 16);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float wv[MOE_TK];
    for (int32_t k = 0; k < MOE_TK; ++k) wv[k] = w_f[p].GetValue(k);
    const float sc_sh = sgf.GetValue(0);

    Cast(acc, sd_h[p], RoundMode::CAST_NONE, MOE_H);
    PipeBarrier<PIPE_V>();
    Muls(acc, acc, sc_sh, MOE_H);
    PipeBarrier<PIPE_V>();
    for (int32_t k = 0; k < MOE_TK; ++k) {
      Cast(tmp, dn_h[p][k * MOE_H], RoundMode::CAST_NONE, MOE_H);
      PipeBarrier<PIPE_V>();
      Axpy(acc, tmp, wv[k], MOE_H);
      PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE2>(ev);

    WaitFlag<HardEvent::MTE3_V>(ev);
    Cast(out_h[p], acc, RoundMode::CAST_NONE, MOE_H);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopy(g_out[t * MOE_H], out_h[p], MOE_H);
    SetFlag<HardEvent::MTE3_V>(ev);
  }

  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
}

// ---------------------------------------------------------------------------
// 7. qsa_kv_gather_i8_f16:
//    Single-pass 8-core ping-pong INT8 KV gather + Cast (or fused dequant).
//    Replaces 6 ACLNN ops per QSA layer (4x index_select + 2x cast/dequant),
//    eliminating intermediate row_kv_i8_tmp DDR writes/reads and 50 graph nodes!
//    Requires nkv_l == 1, hd == 256, Sm % 16 == 0, G <= 16.
//    kv_k_gm:  [nslots, max_seq, 256] int8
//    kv_ks_gm: [nslots, max_seq]      fp16
//    kv_v_gm:  [nslots, max_seq, 256] int8
//    kv_vs_gm: [nslots, max_seq]      fp16
//    slots_gm: [G]                    int32  (group_slots_i32)
//    out_k_gm: [G, Sm, 256]           fp16
//    out_v_gm: [G, Sm, 256]           fp16
//    out_ks_gm:[G, Sm]                fp16   (written when dequant == 0)
//    out_vs_gm:[G, Sm]                fp16   (written when dequant == 0)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void qsa_kv_gather_i8_f16(
    GM_ADDR kv_k_gm, GM_ADDR kv_ks_gm, GM_ADDR kv_v_gm, GM_ADDR kv_vs_gm,
    GM_ADDR slots_gm,
    GM_ADDR out_k_gm, GM_ADDR out_v_gm, GM_ADDR out_ks_gm, GM_ADDR out_vs_gm,
    int64_t G, int64_t Sm, int64_t max_seq, int64_t nslots, int64_t dequant) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  constexpr int32_t BT = 16;  // 16 tokens per tile (32B aligned for fp16 scales!)
  const int64_t tiles_per_g = Sm / BT;
  const int64_t total_tiles = G * tiles_per_g;
  if (total_tiles <= 0 || G <= 0 || G > 16) return;
  const int64_t per = (total_tiles + bnum - 1) / bnum;
  const int64_t ti0 = bid * per;
  int64_t ti1 = ti0 + per;
  if (ti1 > total_tiles) ti1 = total_tiles;
  if (ti0 >= ti1) return;

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_ki0, b_ki1, b_vi0, b_vi1, b_ks0, b_ks1, b_vs0, b_vs1;
  TBuf<TPosition::VECCALC> b_ko0, b_ko1, b_vo0, b_vo1, b_kso0, b_kso1, b_vso0, b_vso1, b_sl;
  pipe.InitBuffer(b_ki0, BT * QSA_HD);       // 4 KB
  pipe.InitBuffer(b_ki1, BT * QSA_HD);       // 4 KB
  pipe.InitBuffer(b_vi0, BT * QSA_HD);       // 4 KB
  pipe.InitBuffer(b_vi1, BT * QSA_HD);       // 4 KB
  pipe.InitBuffer(b_ks0, BT * 2);            // 32 B
  pipe.InitBuffer(b_ks1, BT * 2);            // 32 B
  pipe.InitBuffer(b_vs0, BT * 2);            // 32 B
  pipe.InitBuffer(b_vs1, BT * 2);            // 32 B
  pipe.InitBuffer(b_ko0, BT * QSA_HD * 2);   // 8 KB
  pipe.InitBuffer(b_ko1, BT * QSA_HD * 2);   // 8 KB
  pipe.InitBuffer(b_vo0, BT * QSA_HD * 2);   // 8 KB
  pipe.InitBuffer(b_vo1, BT * QSA_HD * 2);   // 8 KB
  pipe.InitBuffer(b_kso0, BT * 2);           // 32 B
  pipe.InitBuffer(b_kso1, BT * 2);           // 32 B
  pipe.InitBuffer(b_vso0, BT * 2);           // 32 B
  pipe.InitBuffer(b_vso1, BT * 2);           // 32 B
  pipe.InitBuffer(b_sl, 16 * 4);             // 64 B
  // Total UB = 48.3 KB << 256 KB

  LocalTensor<int8_t> ki[2] = {b_ki0.Get<int8_t>(), b_ki1.Get<int8_t>()};
  LocalTensor<int8_t> vi[2] = {b_vi0.Get<int8_t>(), b_vi1.Get<int8_t>()};
  LocalTensor<half> ks[2] = {b_ks0.Get<half>(), b_ks1.Get<half>()};
  LocalTensor<half> vs[2] = {b_vs0.Get<half>(), b_vs1.Get<half>()};
  LocalTensor<half> ko[2] = {b_ko0.Get<half>(), b_ko1.Get<half>()};
  LocalTensor<half> vo[2] = {b_vo0.Get<half>(), b_vo1.Get<half>()};
  LocalTensor<half> kso[2] = {b_kso0.Get<half>(), b_kso1.Get<half>()};
  LocalTensor<half> vso[2] = {b_vso0.Get<half>(), b_vso1.Get<half>()};
  auto sl_b = b_sl.Get<int32_t>();

  GlobalTensor<int8_t> g_kk, g_kv;
  GlobalTensor<half> g_ks, g_vs, g_ok, g_ov, g_oks, g_ovs;
  GlobalTensor<int32_t> g_sl;
  g_kk.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(kv_k_gm), nslots * max_seq * QSA_HD);
  g_kv.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(kv_v_gm), nslots * max_seq * QSA_HD);
  g_ks.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kv_ks_gm), nslots * max_seq);
  g_vs.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kv_vs_gm), nslots * max_seq);
  g_sl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm), 16);
  g_ok.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_k_gm), G * Sm * QSA_HD);
  g_ov.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_v_gm), G * Sm * QSA_HD);
  g_oks.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_ks_gm), G * Sm);
  g_ovs.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_vs_gm), G * Sm);

  DataCopy(sl_b, g_sl, 16);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
  int32_t slot_ids[16];
  for (int32_t g = 0; g < static_cast<int32_t>(G); ++g) {
    int32_t s = sl_b.GetValue(g);
    if (s < 0 || s >= nslots) s = 0;
    slot_ids[g] = s;
  }

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  // Prefetch first tile into slot 0
  {
    const int64_t g0 = ti0 / tiles_per_g;
    const int64_t s0 = (ti0 % tiles_per_g) * BT;
    const int64_t src_tok = static_cast<int64_t>(slot_ids[g0]) * max_seq + s0;
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(ki[0], g_kk[src_tok * QSA_HD], BT * QSA_HD);
    DataCopy(vi[0], g_kv[src_tok * QSA_HD], BT * QSA_HD);
    DataCopy(ks[0], g_ks[src_tok], BT);
    DataCopy(vs[0], g_vs[src_tok], BT);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  }

  for (int64_t ti = ti0; ti < ti1; ++ti) {
    const int32_t p = static_cast<int32_t>((ti - ti0) & 1);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;
    if (ti + 1 < ti1) {
      const int32_t np = p ^ 1;
      const event_t nev = (np == 0) ? EVENT_ID0 : EVENT_ID1;
      const int64_t gn = (ti + 1) / tiles_per_g;
      const int64_t sn = ((ti + 1) % tiles_per_g) * BT;
      const int64_t src_tok = static_cast<int64_t>(slot_ids[gn]) * max_seq + sn;
      WaitFlag<HardEvent::V_MTE2>(nev);
      DataCopy(ki[np], g_kk[src_tok * QSA_HD], BT * QSA_HD);
      DataCopy(vi[np], g_kv[src_tok * QSA_HD], BT * QSA_HD);
      DataCopy(ks[np], g_ks[src_tok], BT);
      DataCopy(vs[np], g_vs[src_tok], BT);
      SetFlag<HardEvent::MTE2_V>(nev);
    }

    const int64_t g = ti / tiles_per_g;
    const int64_t s = (ti % tiles_per_g) * BT;
    const int64_t dst_tok = g * Sm + s;

    WaitFlag<HardEvent::MTE2_V>(ev);
    WaitFlag<HardEvent::MTE3_V>(ev);
    Cast(ko[p], ki[p], RoundMode::CAST_NONE, BT * QSA_HD);
    Cast(vo[p], vi[p], RoundMode::CAST_NONE, BT * QSA_HD);
    if (dequant != 0) {
      SetFlag<HardEvent::V_S>(EVENT_ID2);
      WaitFlag<HardEvent::V_S>(EVENT_ID2);
      half ksv[BT], vsv[BT];
      for (int32_t i = 0; i < BT; ++i) {
        ksv[i] = ks[p].GetValue(i);
        vsv[i] = vs[p].GetValue(i);
      }
      PipeBarrier<PIPE_V>();
      for (int32_t i = 0; i < BT; ++i) {
        Muls(ko[p][i * QSA_HD], ko[p][i * QSA_HD], ksv[i], QSA_HD);
        Muls(vo[p][i * QSA_HD], vo[p][i * QSA_HD], vsv[i], QSA_HD);
      }
      SetFlag<HardEvent::V_MTE2>(ev);
      SetFlag<HardEvent::V_MTE3>(ev);
      WaitFlag<HardEvent::V_MTE3>(ev);
      DataCopy(g_ok[dst_tok * QSA_HD], ko[p], BT * QSA_HD);
      DataCopy(g_ov[dst_tok * QSA_HD], vo[p], BT * QSA_HD);
      SetFlag<HardEvent::MTE3_V>(ev);
    } else {
      Adds(kso[p], ks[p], static_cast<half>(0.0f), BT);
      Adds(vso[p], vs[p], static_cast<half>(0.0f), BT);
      SetFlag<HardEvent::V_MTE2>(ev);
      SetFlag<HardEvent::V_MTE3>(ev);
      WaitFlag<HardEvent::V_MTE3>(ev);
      DataCopy(g_ok[dst_tok * QSA_HD], ko[p], BT * QSA_HD);
      DataCopy(g_ov[dst_tok * QSA_HD], vo[p], BT * QSA_HD);
      DataCopy(g_oks[dst_tok], kso[p], BT);
      DataCopy(g_ovs[dst_tok], vso[p], BT);
      SetFlag<HardEvent::MTE3_V>(ev);
    }
  }

  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
}
