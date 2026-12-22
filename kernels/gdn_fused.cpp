// kernels/gdn_fused.cpp — Fused Gated DeltaNet (GDN) Ascend C kernels for Ascend 310P3 (dav-m200).
//
// v2:
//   1. gdn_conv1d_prefill_f16: causal depthwise conv1d (W=4) + SiLU + state update reading
//      DIRECTLY from strided qkvz_out[steps, x_stride] (eliminating op_muls_v compact copy!).
//   2. gdn_conv1d_alt_f16:     multi-group, multi-step verify conv1d reading directly from
//      qkvz_out[G, steps, x_stride], updating state_gm[slots, 4, 4096], writing out_gm[G, steps, 4096],
//      AND writing post-step-t snapshots to alt_gm[(t*G + g), 4, 4096] for t < steps-1 in ONE launch!
//      Eliminates ~480 ACLGraph nodes in quad-4/quad-8 and ~150 nodes in T=5!
//   3. gdn_split_l2norm_f16:   split conv_out[R, 4096] -> L2-norm q[R,1024], L2-norm k[R,1024], v[R,2048]
//   4. gdn_gate_ba_f16:        fused softplus(a + dt_bias) * ssm_a -> gate_d_f32[R,16] + sigmoid(b) -> gate_beta_f16[R,16]
//   5. gdn_out_norm_z_f16:     fused RMSNorm(o[R,16,128], ssm_norm[128]) * sigmoid(z[R,2048]) -> gs[R,2048]
//
// Fixed Qwen4-35B-A3B TP=2 local shapes: nk_l=8, nv_l=16, dh=128, kd_l=1024, vd_l=2048, C=4096.
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t GDN_KD = 1024;
constexpr int32_t GDN_VD = 2048;
constexpr int32_t GDN_CC = 4096;  // 2*kd_l + vd_l
constexpr int32_t GDN_NK = 8;
constexpr int32_t GDN_NV = 16;
constexpr int32_t GDN_DH = 128;

// ---------------------------------------------------------------------------
// 1. gdn_conv1d_prefill_f16:
//    x_gm:     [steps, x_stride] fp16 (first 4096 cols are conv input; x_stride=4096 or 6144)
//    w_gm:     [4096, 4]         fp16 (tap 0=oldest t-3, tap 3=current t)
//    state_gm: [slots, 4, 4096]  fp16 (rows 0, 1, 2 for `slot` are t-3, t-2, t-1)
//    out_gm:   [steps, 4096]     fp16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_conv1d_prefill_f16(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR state_gm, GM_ADDR out_gm,
    int64_t steps, int64_t slot, int64_t x_stride) {
  const int64_t bid = GetBlockIdx();
  if (bid >= 8 || steps <= 0) return;

  constexpr int32_t CH = 512;   // 4096 / 8 cores = 512 channels per core
  constexpr int32_t BT = 16;    // 16 time steps per tile
  const int64_t c0 = bid * CH;

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_wh, b_wf, b_xh, b_xw, b_acc, b_tmp, b_oh, b_sth;
  pipe.InitBuffer(b_wh, CH * 4 * 2);           //  4 KB
  pipe.InitBuffer(b_wf, CH * 4 * 4);           //  8 KB
  pipe.InitBuffer(b_xh, BT * CH * 2);          // 16 KB
  pipe.InitBuffer(b_xw, (BT + 3) * CH * 4);    // 38 KB
  pipe.InitBuffer(b_acc, BT * CH * 4);         // 32 KB
  pipe.InitBuffer(b_tmp, BT * CH * 4);         // 32 KB
  pipe.InitBuffer(b_oh, BT * CH * 2);          // 16 KB
  pipe.InitBuffer(b_sth, 3 * CH * 2);          //  3 KB

  auto wh = b_wh.Get<half>();
  auto w0 = b_wf.Get<float>();
  auto w1 = w0[CH];
  auto w2 = w1[CH];
  auto w3 = w2[CH];
  auto xh = b_xh.Get<half>();
  auto xw = b_xw.Get<float>();
  auto acc = b_acc.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto oh = b_oh.Get<half>();
  auto sth = b_sth.Get<half>();

  GlobalTensor<half> g_x, g_w, g_st, g_out;
  g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_gm), steps * x_stride);
  g_w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w_gm), GDN_CC * 4);
  g_st.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state_gm) + slot * 4 * GDN_CC, 4 * GDN_CC);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), steps * GDN_CC);

  DataCopy(wh, g_w[c0 * 4], CH * 4);
  DataCopyParams st_cp{3, CH / 16, (GDN_CC - CH) / 16, 0};
  DataCopy(sth, g_st[c0], st_cp);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

  Cast(acc, wh, RoundMode::CAST_NONE, CH * 4);
  Cast(xw, sth, RoundMode::CAST_NONE, 3 * CH);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  for (int32_t c = 0; c < CH; ++c) {
    w0.SetValue(c, acc.GetValue(c * 4 + 0));
    w1.SetValue(c, acc.GetValue(c * 4 + 1));
    w2.SetValue(c, acc.GetValue(c * 4 + 2));
    w3.SetValue(c, acc.GetValue(c * 4 + 3));
  }
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);

  const uint16_t ch_blk = CH / 16;
  const uint16_t x_stride_blk = static_cast<uint16_t>((x_stride - CH) / 16);
  const uint16_t o_stride_blk = (GDN_CC - CH) / 16;

  for (int64_t t = 0; t < steps; t += BT) {
    const int32_t n = static_cast<int32_t>((steps - t < BT) ? (steps - t) : BT);
    const int32_t elems = n * CH;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams x_cp{static_cast<uint16_t>(n), ch_blk, x_stride_blk, 0};
    DataCopy(xh, g_x[t * x_stride + c0], x_cp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(xw[3 * CH], xh, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();

    for (int32_t i = 0; i < n; ++i) {
      Mul(acc[i * CH], xw[i * CH], w0, CH);
      Mul(tmp[i * CH], xw[(i + 1) * CH], w1, CH);
    }
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();
    for (int32_t i = 0; i < n; ++i) {
      Mul(tmp[i * CH], xw[(i + 2) * CH], w2, CH);
    }
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();
    for (int32_t i = 0; i < n; ++i) {
      Mul(tmp[i * CH], xw[(i + 3) * CH], w3, CH);
    }
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();

    Adds(xw[0], xw[n * CH], 0.0f, CH);
    PipeBarrier<PIPE_V>();
    Adds(xw[CH], xw[(n + 1) * CH], 0.0f, CH);
    PipeBarrier<PIPE_V>();
    Adds(xw[2 * CH], xw[(n + 2) * CH], 0.0f, CH);
    PipeBarrier<PIPE_V>();

    Muls(tmp, acc, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, elems);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();
    Cast(oh, acc, RoundMode::CAST_NONE, elems);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyParams o_cp{static_cast<uint16_t>(n), ch_blk, 0, o_stride_blk};
    DataCopy(g_out[t * GDN_CC + c0], oh, o_cp);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }

  Cast(sth, xw, RoundMode::CAST_NONE, 3 * CH);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  DataCopyParams st_wr{3, ch_blk, 0, o_stride_blk};
  DataCopy(g_st[c0], sth, st_wr);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

// ---------------------------------------------------------------------------
// 2. gdn_conv1d_alt_f16:
//    Multi-group, multi-step verify conv1d (steps <= 8, G <= 8) reading DIRECTLY
//    from qkvz_gm[G, steps, x_stride] (first 4096 cols), updating state_gm[slots, 4, 4096],
//    writing out_gm[G, steps, 4096], AND writing post-step-t snapshots to
//    alt_gm[(t * G + g), 4, 4096] (rows 0..2) for t < steps - 1!
//    slots_gm: [G] int32 (slot id for each group g).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_conv1d_alt_f16(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR state_gm, GM_ADDR slots_gm,
    GM_ADDR out_gm, GM_ADDR alt_gm,
    int64_t G, int64_t steps, int64_t x_stride, int64_t max_slots) {
  const int64_t bid = GetBlockIdx();
  if (bid >= 8 || G <= 0 || steps <= 0 || steps > 8) return;

  constexpr int32_t CH = 512;
  constexpr int32_t MAX_S = 8;
  const int64_t c0 = bid * CH;

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_wh, b_wf, b_xh, b_xw, b_acc, b_tmp, b_oh, b_sth, b_sl;
  pipe.InitBuffer(b_wh, CH * 4 * 2);                //  4 KB
  pipe.InitBuffer(b_wf, CH * 4 * 4);                //  8 KB
  pipe.InitBuffer(b_xh, MAX_S * CH * 2);            //  8 KB
  pipe.InitBuffer(b_xw, (MAX_S + 3) * CH * 4);      // 22 KB (3 state + up to 8 steps)
  pipe.InitBuffer(b_acc, MAX_S * CH * 4);           // 16 KB
  pipe.InitBuffer(b_tmp, MAX_S * CH * 4);           // 16 KB
  pipe.InitBuffer(b_oh, MAX_S * CH * 2);            //  8 KB
  pipe.InitBuffer(b_sth, (MAX_S + 3) * CH * 2);     // 11 KB (half copy of all 3+steps rows for state/alt writes!)
  pipe.InitBuffer(b_sl, 16 * 4);                    // 64 B  (up to 16 int32 slot ids for pair-16!)
  // Total UB = 93 KB << 256 KB

  auto wh = b_wh.Get<half>();
  auto w0 = b_wf.Get<float>();
  auto w1 = w0[CH];
  auto w2 = w1[CH];
  auto w3 = w2[CH];
  auto xh = b_xh.Get<half>();
  auto xw = b_xw.Get<float>();
  auto acc = b_acc.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto oh = b_oh.Get<half>();
  auto sth = b_sth.Get<half>();
  auto sl = b_sl.Get<int32_t>();

  GlobalTensor<half> g_x, g_w, g_st, g_out, g_alt;
  GlobalTensor<int32_t> g_sl;
  g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_gm), G * steps * x_stride);
  g_w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w_gm), GDN_CC * 4);
  g_st.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state_gm), max_slots * 4 * GDN_CC);
  g_sl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm), 16);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), G * steps * GDN_CC);
  g_alt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(alt_gm), steps * G * 4 * GDN_CC);

  DataCopy(wh, g_w[c0 * 4], CH * 4);
  DataCopy(sl, g_sl, 16);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

  Cast(acc, wh, RoundMode::CAST_NONE, CH * 4);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  int32_t slot_ids[16];
  for (int32_t g = 0; g < static_cast<int32_t>(G); ++g) {
    slot_ids[g] = sl.GetValue(g);
  }
  for (int32_t c = 0; c < CH; ++c) {
    w0.SetValue(c, acc.GetValue(c * 4 + 0));
    w1.SetValue(c, acc.GetValue(c * 4 + 1));
    w2.SetValue(c, acc.GetValue(c * 4 + 2));
    w3.SetValue(c, acc.GetValue(c * 4 + 3));
  }
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);

  const uint16_t ch_blk = CH / 16;
  const uint16_t x_stride_blk = static_cast<uint16_t>((x_stride - CH) / 16);
  const uint16_t o_stride_blk = (GDN_CC - CH) / 16;
  const int32_t S32 = static_cast<int32_t>(steps);
  const int32_t elems = S32 * CH;

  for (int64_t g = 0; g < G; ++g) {
    const int64_t slot = static_cast<int64_t>(slot_ids[g]);
    const int64_t st_base = slot * 4 * GDN_CC + c0;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams st_cp{3, ch_blk, o_stride_blk, 0};
    DataCopy(sth, g_st[st_base], st_cp);
    DataCopyParams x_cp{static_cast<uint16_t>(S32), ch_blk, x_stride_blk, 0};
    DataCopy(xh, g_x[g * steps * x_stride + c0], x_cp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Note: sth[0..3*CH) has initial 3 state rows; copy xh into sth[3*CH..(3+S32)*CH)
    // so sth[(t+1)*CH .. (t+4)*CH) is ALREADY the exact post-step-t 3-row state in FP16!
    Cast(xw, sth, RoundMode::CAST_NONE, 3 * CH);
    Cast(xw[3 * CH], xh, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();

    for (int32_t i = 0; i < S32; ++i) {
      Mul(acc[i * CH], xw[i * CH], w0, CH);
      Mul(tmp[i * CH], xw[(i + 1) * CH], w1, CH);
    }
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();
    for (int32_t i = 0; i < S32; ++i) {
      Mul(tmp[i * CH], xw[(i + 2) * CH], w2, CH);
    }
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();
    for (int32_t i = 0; i < S32; ++i) {
      Mul(tmp[i * CH], xw[(i + 3) * CH], w3, CH);
    }
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();

    Muls(tmp, acc, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, elems);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(acc, acc, tmp, elems);
    PipeBarrier<PIPE_V>();
    Cast(oh, acc, RoundMode::CAST_NONE, elems);
    // Cast xw[3*CH..(3+S32)*CH) -> sth[3*CH..] so all post-step states sit contiguously in sth!
    Cast(sth[3 * CH], xw[3 * CH], RoundMode::CAST_NONE, elems);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyParams o_cp{static_cast<uint16_t>(S32), ch_blk, 0, o_stride_blk};
    DataCopy(g_out[g * steps * GDN_CC + c0], oh, o_cp);
    // Write final state (post-step S32-1) = sth[S32*CH .. (S32+3)*CH)
    DataCopyParams st_wr{3, ch_blk, 0, o_stride_blk};
    DataCopy(g_st[st_base], sth[S32 * CH], st_wr);
    // Write post-step-t alt_gconv snapshots for t = 0..S32-2
    for (int32_t t = 0; t < S32 - 1; ++t) {
      const int64_t alt_off = (static_cast<int64_t>(t) * G + g) * 4 * GDN_CC + c0;
      DataCopy(g_alt[alt_off], sth[(t + 1) * CH], st_wr);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 3. gdn_split_l2norm_f16:
//    conv_out_gm: [R, 4096] fp16  ([q:1024, k:1024, v:2048])
//    q_gm:        [R, 1024] fp16  (8 heads x 128, L2-normalized with eps=1e-6)
//    k_gm:        [R, 1024] fp16  (8 heads x 128, L2-normalized with eps=1e-6)
//    v_gm:        [R, 2048] fp16  (copied verbatim)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_split_l2norm_f16(
    GM_ADDR conv_out_gm, GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR v_gm, int64_t R) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (R + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > R) r1 = R;
  if (r0 >= r1) return;

  constexpr int32_t BR = 4;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_in, b_qk_f, b_sq, b_r1, b_r2, b_qko, b_vo;
  pipe.InitBuffer(b_in, BR * GDN_CC * 2);
  pipe.InitBuffer(b_qk_f, BR * 2048 * 4);
  pipe.InitBuffer(b_sq, BR * 2048 * 4);
  pipe.InitBuffer(b_r1, BR * 32 * 4);
  pipe.InitBuffer(b_r2, BR * 16 * 4);
  pipe.InitBuffer(b_qko, BR * 2048 * 2);
  pipe.InitBuffer(b_vo, BR * GDN_VD * 2);

  auto in_h = b_in.Get<half>();
  auto qkf = b_qk_f.Get<float>();
  auto sq = b_sq.Get<float>();
  auto r1b = b_r1.Get<float>();
  auto qko = b_qko.Get<half>();
  auto vo = b_vo.Get<half>();

  GlobalTensor<half> g_in, g_q, g_k, g_v;
  g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(conv_out_gm), R * GDN_CC);
  g_q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_gm), R * GDN_KD);
  g_k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_gm), R * GDN_KD);
  g_v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_gm), R * GDN_VD);

  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams cp_qk{static_cast<uint16_t>(n), 128, 128, 0};
    DataCopy(in_h, g_in[r * GDN_CC], cp_qk);
    DataCopy(vo, g_in[r * GDN_CC + 2048], cp_qk);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const int32_t qk_elems = n * 2048;
    const int32_t heads = n * 16;
    Cast(qkf, in_h, RoundMode::CAST_NONE, qk_elems);
    PipeBarrier<PIPE_V>();
    Mul(sq, qkf, qkf, qk_elems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r1b, sq, 64, heads * 2, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float inv_l2[BR * 16];
    for (int32_t h = 0; h < heads; ++h) {
      float s = r1b.GetValue(h * 2) + r1b.GetValue(h * 2 + 1) + 1e-6f;
      inv_l2[h] = 1.0f / sqrt(s);
    }
    for (int32_t h = 0; h < heads; ++h) {
      Muls(qkf[h * GDN_DH], qkf[h * GDN_DH], inv_l2[h], GDN_DH);
    }
    PipeBarrier<PIPE_V>();
    Cast(qko, qkf, RoundMode::CAST_NONE, qk_elems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyParams wr_h{static_cast<uint16_t>(n), 64, 64, 0};
    DataCopy(g_q[r * GDN_KD], qko, wr_h);
    DataCopy(g_k[r * GDN_KD], qko[GDN_KD], wr_h);
    DataCopy(g_v[r * GDN_VD], vo, n * GDN_VD);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 4. gdn_gate_ba_f16:
//    ba_gm:        [R, 32] fp16
//    dt_bias_gm:   [16]    fp32
//    ssm_a_gm:     [16]    fp32
//    gate_d_gm:    [R, 16] fp32
//    gate_beta_gm: [R, 16] fp16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_gate_ba_f16(
    GM_ADDR ba_gm, GM_ADDR dt_bias_gm, GM_ADDR ssm_a_gm,
    GM_ADDR gate_d_gm, GM_ADDR gate_beta_gm, int64_t R) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (R + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > R) r1 = R;
  if (r0 >= r1) return;

  constexpr int32_t BR = 64;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_dt, b_sa, b_bh, b_ah, b_bf, b_af, b_tmp, b_bo;
  pipe.InitBuffer(b_dt, 16 * 4);
  pipe.InitBuffer(b_sa, 16 * 4);
  pipe.InitBuffer(b_bh, BR * 16 * 2);
  pipe.InitBuffer(b_ah, BR * 16 * 2);
  pipe.InitBuffer(b_bf, BR * 16 * 4);
  pipe.InitBuffer(b_af, BR * 16 * 4);
  pipe.InitBuffer(b_tmp, BR * 16 * 4);
  pipe.InitBuffer(b_bo, BR * 16 * 2);

  auto dt = b_dt.Get<float>();
  auto sa = b_sa.Get<float>();
  auto bh = b_bh.Get<half>();
  auto ah = b_ah.Get<half>();
  auto bf = b_bf.Get<float>();
  auto af = b_af.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto bo = b_bo.Get<half>();

  GlobalTensor<half> g_ba, g_beta;
  GlobalTensor<float> g_dt, g_sa, g_gd;
  g_ba.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ba_gm), R * 32);
  g_dt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm), 16);
  g_sa.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_a_gm), 16);
  g_gd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_d_gm), R * 16);
  g_beta.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_beta_gm), R * 16);

  DataCopy(dt, g_dt, 16);
  DataCopy(sa, g_sa, 16);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    const int32_t elems = n * 16;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams cp_ba{static_cast<uint16_t>(n), 1, 1, 0};
    DataCopy(bh, g_ba[r * 32], cp_ba);
    DataCopy(ah, g_ba[r * 32 + 16], cp_ba);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(bf, bh, RoundMode::CAST_NONE, elems);
    Cast(af, ah, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Muls(bf, bf, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(bf, bf, elems);
    PipeBarrier<PIPE_V>();
    Adds(bf, bf, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Duplicate(tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Div(bf, tmp, bf, elems);
    PipeBarrier<PIPE_V>();
    Cast(bo, bf, RoundMode::CAST_NONE, elems);

    Add(af, af, dt, 16, n, {1, 1, 1, 2, 2, 0});
    PipeBarrier<PIPE_V>();
    Abs(tmp, af, elems);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, elems);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, elems);
    PipeBarrier<PIPE_V>();
    Ln(tmp, tmp, elems);
    PipeBarrier<PIPE_V>();
    Maxs(af, af, 0.0f, elems);
    PipeBarrier<PIPE_V>();
    Add(af, af, tmp, elems);
    PipeBarrier<PIPE_V>();
    Mul(af, af, sa, 16, n, {1, 1, 1, 2, 2, 0});

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(g_gd[r * 16], af, elems);
    DataCopy(g_beta[r * 16], bo, elems);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 5. gdn_out_norm_z_f16:
//    o_gm:        [R, 2048] fp16
//    ssm_norm_gm: [128]     fp16
//    qkvz_gm:     [R, Nqkv] fp16 (z slice at col offset z_off = 4096)
//    out_gm:      [R, 2048] fp16 = RMSNorm(o, ssm_norm, eps) * sigmoid(z)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_out_norm_z_f16(
    GM_ADDR o_gm, GM_ADDR ssm_norm_gm, GM_ADDR qkvz_gm, GM_ADDR out_gm,
    int64_t R, int64_t Nqkv, int64_t z_off, float eps) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (R + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > R) r1 = R;
  if (r0 >= r1) return;

  constexpr int32_t BR = 4;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_nh, b_nf, b_oh, b_zh, b_of, b_zf, b_sq, b_r1;
  pipe.InitBuffer(b_nh, GDN_DH * 2);
  pipe.InitBuffer(b_nf, GDN_DH * 4);
  pipe.InitBuffer(b_oh, BR * GDN_VD * 2);
  pipe.InitBuffer(b_zh, BR * GDN_VD * 2);
  pipe.InitBuffer(b_of, BR * GDN_VD * 4);
  pipe.InitBuffer(b_zf, BR * GDN_VD * 4);
  pipe.InitBuffer(b_sq, BR * GDN_VD * 4);
  pipe.InitBuffer(b_r1, BR * GDN_NV * 2 * 4);

  auto nh = b_nh.Get<half>();
  auto nf = b_nf.Get<float>();
  auto oh = b_oh.Get<half>();
  auto zh = b_zh.Get<half>();
  auto of = b_of.Get<float>();
  auto zf = b_zf.Get<float>();
  auto sq = b_sq.Get<float>();
  auto r1b = b_r1.Get<float>();

  GlobalTensor<half> g_o, g_n, g_qkvz, g_out;
  g_o.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_gm), R * GDN_VD);
  g_n.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ssm_norm_gm), GDN_DH);
  g_qkvz.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkvz_gm), R * Nqkv);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), R * GDN_VD);

  DataCopy(nh, g_n, GDN_DH);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Cast(nf, nh, RoundMode::CAST_NONE, GDN_DH);
  PipeBarrier<PIPE_V>();

  const uint16_t z_stride_blk = static_cast<uint16_t>((Nqkv - GDN_VD) / 16);
  const float inv_dh = 1.0f / static_cast<float>(GDN_DH);

  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    const int32_t elems = n * GDN_VD;
    const int32_t heads = n * GDN_NV;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(oh, g_o[r * GDN_VD], elems);
    DataCopyParams z_cp{static_cast<uint16_t>(n), GDN_VD / 16, z_stride_blk, 0};
    DataCopy(zh, g_qkvz[r * Nqkv + z_off], z_cp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(of, oh, RoundMode::CAST_NONE, elems);
    Cast(zf, zh, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Mul(sq, of, of, elems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r1b, sq, 64, heads * 2, 1, 1, 8);
    Muls(zf, zf, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(zf, zf, elems);
    PipeBarrier<PIPE_V>();
    Adds(zf, zf, 1.0f, elems);

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float inv_rms[BR * GDN_NV];
    for (int32_t h = 0; h < heads; ++h) {
      float ms = (r1b.GetValue(h * 2) + r1b.GetValue(h * 2 + 1)) * inv_dh + eps;
      inv_rms[h] = 1.0f / sqrt(ms);
    }
    for (int32_t h = 0; h < heads; ++h) {
      Muls(of[h * GDN_DH], of[h * GDN_DH], inv_rms[h], GDN_DH);
    }
    PipeBarrier<PIPE_V>();
    Mul(of, of, nf, 64, heads, {1, 1, 1, 16, 16, 0});
    Mul(of[64], of[64], nf[64], 64, heads, {1, 1, 1, 16, 16, 0});
    PipeBarrier<PIPE_V>();
    Div(of, of, zf, elems);
    PipeBarrier<PIPE_V>();
    Cast(oh, of, RoundMode::CAST_NONE, elems);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(g_out[r * GDN_VD], oh, elems);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 6. gdn_out_norm_z_transposed_f16:
//    Reads WY output DIRECTLY in [16, T_wy, 128] layout (eliminating 30x 64 MB
//    op_muls_v transpose per prefill chunk!), applies RMSNorm(o, ssm_norm, eps) *
//    sigmoid(z) and writes [T_wy, 2048] fp16!
//    o_wy_gm:     [16, T_wy, 128] fp16
//    ssm_norm_gm: [128]           fp16
//    qkvz_gm:     [T_wy, Nqkv]    fp16 (z at col offset z_off = 4096)
//    out_gm:      [T_wy, 2048]    fp16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_out_norm_z_transposed_f16(
    GM_ADDR o_wy_gm, GM_ADDR ssm_norm_gm, GM_ADDR qkvz_gm, GM_ADDR out_gm,
    int64_t T_wy, int64_t Nqkv, int64_t z_off, float eps) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (T_wy + bnum - 1) / bnum;
  const int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > T_wy) r1 = T_wy;
  if (r0 >= r1) return;

  constexpr int32_t BR = 4;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_nh, b_nf, b_oh, b_zh, b_of, b_zf, b_outf, b_sq, b_r1;
  pipe.InitBuffer(b_nh, GDN_DH * 2);           // 256 B
  pipe.InitBuffer(b_nf, GDN_DH * 4);           // 512 B
  pipe.InitBuffer(b_oh, BR * GDN_VD * 2);      // 16 KB ([16, BR, 128] on read, [BR, 16, 128] on write)
  pipe.InitBuffer(b_zh, BR * GDN_VD * 2);      // 16 KB
  pipe.InitBuffer(b_of, BR * GDN_VD * 4);      // 32 KB ([16, n, 128])
  pipe.InitBuffer(b_zf, BR * GDN_VD * 4);      // 32 KB ([n, 16, 128])
  pipe.InitBuffer(b_outf, BR * GDN_VD * 4);    // 32 KB ([n, 16, 128])
  pipe.InitBuffer(b_sq, BR * GDN_VD * 4);      // 32 KB
  pipe.InitBuffer(b_r1, BR * GDN_NV * 2 * 4);  // 512 B
  // Total UB = 161.3 KB << 256 KB

  auto nh = b_nh.Get<half>();
  auto nf = b_nf.Get<float>();
  auto oh = b_oh.Get<half>();
  auto zh = b_zh.Get<half>();
  auto of = b_of.Get<float>();
  auto zf = b_zf.Get<float>();
  auto outf = b_outf.Get<float>();
  auto sq = b_sq.Get<float>();
  auto r1b = b_r1.Get<float>();

  GlobalTensor<half> g_o, g_n, g_qkvz, g_out;
  g_o.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_wy_gm), GDN_NV * T_wy * GDN_DH);
  g_n.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ssm_norm_gm), GDN_DH);
  g_qkvz.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkvz_gm), T_wy * Nqkv);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_gm), T_wy * GDN_VD);

  DataCopy(nh, g_n, GDN_DH);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Cast(nf, nh, RoundMode::CAST_NONE, GDN_DH);
  PipeBarrier<PIPE_V>();

  const uint16_t z_stride_blk = static_cast<uint16_t>((Nqkv - GDN_VD) / 16);
  const float inv_dh = 1.0f / static_cast<float>(GDN_DH);

  for (int64_t r = r0; r < r1; r += BR) {
    const int32_t n = static_cast<int32_t>((r1 - r < BR) ? (r1 - r) : BR);
    const int32_t elems = n * GDN_VD;
    const int32_t heads = n * GDN_NV;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    // 16 contiguous head bursts of n*128 halfs -> [16, n, 128] in oh
    for (int32_t h = 0; h < GDN_NV; ++h) {
      DataCopy(oh[h * n * GDN_DH], g_o[(static_cast<int64_t>(h) * T_wy + r) * GDN_DH], n * GDN_DH);
    }
    DataCopyParams z_cp{static_cast<uint16_t>(n), GDN_VD / 16, z_stride_blk, 0};
    DataCopy(zh, g_qkvz[r * Nqkv + z_off], z_cp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(of, oh, RoundMode::CAST_NONE, elems);
    Cast(zf, zh, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Mul(sq, of, of, elems);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r1b, sq, 64, heads * 2, 1, 1, 8);
    Muls(zf, zf, -1.0f, elems);
    PipeBarrier<PIPE_V>();
    Exp(zf, zf, elems);
    PipeBarrier<PIPE_V>();
    Adds(zf, zf, 1.0f, elems);

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float inv_rms[BR * GDN_NV];
    for (int32_t k = 0; k < heads; ++k) {
      float ms = (r1b.GetValue(k * 2) + r1b.GetValue(k * 2 + 1)) * inv_dh + eps;
      inv_rms[k] = 1.0f / sqrt(ms);
    }
    for (int32_t k = 0; k < heads; ++k) {
      Muls(of[k * GDN_DH], of[k * GDN_DH], inv_rms[k], GDN_DH);
    }
    PipeBarrier<PIPE_V>();
    Mul(of, of, nf, 64, heads, {1, 1, 1, 16, 16, 0});
    Mul(of[64], of[64], nf[64], 64, heads, {1, 1, 1, 16, 16, 0});
    PipeBarrier<PIPE_V>();
    // Free on-chip transpose during Div: of[h, i, 128] / zf[i, h, 128] -> outf[i, h, 128]
    for (int32_t i = 0; i < n; ++i) {
      for (int32_t h = 0; h < GDN_NV; ++h) {
        const int32_t src_off = (h * n + i) * GDN_DH;
        const int32_t dst_off = (i * GDN_NV + h) * GDN_DH;
        Div(outf[dst_off], of[src_off], zf[dst_off], GDN_DH);
      }
    }
    PipeBarrier<PIPE_V>();
    Cast(oh, outf, RoundMode::CAST_NONE, elems);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(g_out[r * GDN_VD], oh, elems);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 7. gdn_alt_snap_f16:
//    Fast 8-core ping-pong DDR snapshot copy of gdn_state[slots[g]] -> alt_gdn[g]
//    Each state slice is 16 * 128 * 128 = 262,144 halfs (512 KB).
//    Each of 8 cores copies 2 heads (32,768 halfs = 64 KB) per group in 2 ping-pong 32 KB chunks.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void gdn_alt_snap_f16(
    GM_ADDR state_gm, GM_ADDR slots_gm, GM_ADDR alt_gm,
    int64_t G, int64_t max_slots) {
  const int64_t bid = GetBlockIdx();
  if (bid >= 8 || G <= 0 || G > 16) return;

  constexpr int64_t STATE_ELEMS = GDN_NV * GDN_DH * GDN_DH;  // 262144 halfs = 512 KB
  constexpr int32_t HEAD_ELEMS = GDN_DH * GDN_DH;            // 16384 halfs = 32 KB
  const int64_t h0 = bid * 2;  // 2 heads per core

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_buf0, b_buf1, b_sl;
  pipe.InitBuffer(b_buf0, HEAD_ELEMS * 2);  // 32 KB
  pipe.InitBuffer(b_buf1, HEAD_ELEMS * 2);  // 32 KB
  pipe.InitBuffer(b_sl, 16 * 4);            // 64 B

  LocalTensor<half> buf[2] = {b_buf0.Get<half>(), b_buf1.Get<half>()};
  auto sl = b_sl.Get<int32_t>();

  GlobalTensor<half> g_st, g_alt;
  GlobalTensor<int32_t> g_sl;
  g_st.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state_gm), max_slots * STATE_ELEMS);
  g_alt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(alt_gm), G * STATE_ELEMS);
  g_sl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm), 16);

  DataCopy(sl, g_sl, 16);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
  int32_t slot_ids[16];
  for (int32_t g = 0; g < static_cast<int32_t>(G); ++g) {
    int32_t s = sl.GetValue(g);
    if (s < 0 || s >= max_slots) s = 0;
    slot_ids[g] = s;
  }

  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

  int32_t p = 0;
  for (int64_t g = 0; g < G; ++g) {
    const int64_t src_base = static_cast<int64_t>(slot_ids[g]) * STATE_ELEMS + h0 * HEAD_ELEMS;
    const int64_t dst_base = g * STATE_ELEMS + h0 * HEAD_ELEMS;
    for (int32_t hh = 0; hh < 2; ++hh) {
      const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;
      WaitFlag<HardEvent::MTE3_MTE2>(ev);
      DataCopy(buf[p], g_st[src_base + hh * HEAD_ELEMS], HEAD_ELEMS);
      SetFlag<HardEvent::MTE2_MTE3>(ev);
      WaitFlag<HardEvent::MTE2_MTE3>(ev);
      DataCopy(g_alt[dst_base + hh * HEAD_ELEMS], buf[p], HEAD_ELEMS);
      SetFlag<HardEvent::MTE3_MTE2>(ev);
      p ^= 1;
    }
  }

  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}
