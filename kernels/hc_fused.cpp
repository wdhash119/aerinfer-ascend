// kernels/hc_fused.cpp — Fused Hyper-Connection (HC) Ascend C kernels for Ascend 310P3 (dav-m200).
//
// v2: Ping-pong double-buffered MTE2/V/MTE3 pipeline for hc_norm_mul_f16,
//     hc_gate_mix_reduce_f16, and hc_write_fused_f16 to overlap DDR DMA with Vector compute.
//
// Replaces 15 separate ACLNN elementwise/reduction launches per HC block (1,200+ ops
// per forward pass) with 4 single-pass fused kernels (all ACLGraph-capturable):
//   1. hc_norm_mul_f16:       RMSNorm([Tb, 4, 2048]) * norm[4, 2048] -> xn[Tb, 4, 2048]
//   2. hc_lo_inj_silu_f16:    silu(down[:, :Rr] / 4) -> lo_b; 2*sigmoid(down[:, Rr:Rr+4] / 4) -> inj
//   3. hc_gate_mix_reduce_f16: 0.25 * sum_{s=0..3} (sigmoid(gate_raw[:, s, :]) * xn[:, s, :]) -> mixed[Tb, 2048]
//   4. hc_write_fused_f16:    stack_out[t, s, h] = stack_in[t, s, h] + y[t, h] * inj[t, s]
//
// Shapes fixed to Qwen4-35B-A3B text model: S=4, H=2048, W=8192.
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t HC_S = 4;
constexpr int32_t HC_H = 2048;
constexpr int32_t HC_W = HC_S * HC_H;  // 8192

// ---------------------------------------------------------------------------
// 1. hc_norm_mul_f16 (double-buffered ping-pong):
//    stack_gm: [Tb, 4, 2048] fp16
//    norm_gm:  [4, 2048]     fp16
//    xn_gm:    [Tb, 4, 2048] fp16
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_norm_mul_f16(
    GM_ADDR stack_gm, GM_ADDR norm_gm, GM_ADDR xn_gm, int64_t Tb, float eps) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (Tb + bnum - 1) / bnum;
  const int64_t t0 = bid * per;
  int64_t t1 = t0 + per;
  if (t1 > Tb) t1 = Tb;
  if (t0 >= t1) return;

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_nf, b_xh0, b_xh1, b_oh0, b_oh1, b_xf, b_sq, b_r1, b_r2;
  pipe.InitBuffer(b_nf, HC_W * 4);   // 32 KB
  pipe.InitBuffer(b_xh0, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_xh1, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_oh0, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_oh1, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_xf, HC_W * 4);   // 32 KB
  pipe.InitBuffer(b_sq, HC_W * 4);   // 32 KB
  pipe.InitBuffer(b_r1, 128 * 4);    // 512 B
  pipe.InitBuffer(b_r2, 32 * 4);     // 128 B
  // Total UB = 160.6 KB << 256 KB

  auto nf = b_nf.Get<float>();
  LocalTensor<half> xh[2] = {b_xh0.Get<half>(), b_xh1.Get<half>()};
  LocalTensor<half> oh[2] = {b_oh0.Get<half>(), b_oh1.Get<half>()};
  auto xf = b_xf.Get<float>();
  auto sq = b_sq.Get<float>();
  auto r1 = b_r1.Get<float>();
  auto r2 = b_r2.Get<float>();

  GlobalTensor<half> g_stack, g_norm, g_xn;
  g_stack.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stack_gm), Tb * HC_W);
  g_norm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(norm_gm), HC_W);
  g_xn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xn_gm), Tb * HC_W);

  // Load norm[4, 2048] once into FP32 UB via xh[0].
  DataCopy(xh[0], g_norm, HC_W);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Cast(nf, xh[0], RoundMode::CAST_NONE, HC_W);
  PipeBarrier<PIPE_V>();

  const float inv_h = 1.0f / static_cast<float>(HC_H);

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  // Prefetch first row into slot 0.
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  DataCopy(xh[0], g_stack[t0 * HC_W], HC_W);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

  for (int64_t t = t0; t < t1; ++t) {
    const int32_t p = static_cast<int32_t>((t - t0) & 1);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;
    if (t + 1 < t1) {
      const int32_t np = p ^ 1;
      const event_t nev = (np == 0) ? EVENT_ID0 : EVENT_ID1;
      WaitFlag<HardEvent::V_MTE2>(nev);
      DataCopy(xh[np], g_stack[(t + 1) * HC_W], HC_W);
      SetFlag<HardEvent::MTE2_V>(nev);
    }

    WaitFlag<HardEvent::MTE2_V>(ev);
    Cast(xf, xh[p], RoundMode::CAST_NONE, HC_W);
    SetFlag<HardEvent::V_MTE2>(ev);
    PipeBarrier<PIPE_V>();
    Mul(sq, xf, xf, HC_W);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r1, sq, 64, 128, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(r2, r1, 32, 4, 1, 1, 4);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    float inv_rms[HC_S];
    for (int32_t s = 0; s < HC_S; ++s) {
      float ms = r2.GetValue(s) * inv_h + eps;
      inv_rms[s] = 1.0f / sqrt(ms);
    }
    for (int32_t s = 0; s < HC_S; ++s) {
      Muls(xf[s * HC_H], xf[s * HC_H], inv_rms[s], HC_H);
    }
    PipeBarrier<PIPE_V>();
    Mul(xf, xf, nf, HC_W);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE3_V>(ev);
    Cast(oh[p], xf, RoundMode::CAST_NONE, HC_W);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopy(g_xn[t * HC_W], oh[p], HC_W);
    SetFlag<HardEvent::MTE3_V>(ev);
  }

  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
}

// ---------------------------------------------------------------------------
// 2. hc_lo_inj_silu_f16:
//    down_gm: [Tb, Npad] fp16  (Npad multiple of 16, Rr multiple of 16, Rr<=512)
//    lo_b_gm: [Tb, Rr]   fp16
//    inj_gm:  [Tb, 4]    fp16  (written when has_inject != 0; buffer size >= 32B)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_lo_inj_silu_f16(
    GM_ADDR down_gm, GM_ADDR lo_b_gm, GM_ADDR inj_gm,
    int64_t Tb, int64_t Npad, int64_t Rr, int64_t has_inject) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  int64_t t0 = 0, t1 = 0;
  if (Tb < 16) {
    if (bid != 0) return;
    t0 = 0;
    t1 = Tb;
  } else {
    int64_t per = ((Tb + bnum - 1) / bnum + 15) & ~15LL;
    t0 = bid * per;
    t1 = t0 + per;
    if (t1 > Tb) t1 = Tb;
    if (t0 >= t1) return;
  }

  constexpr int32_t BATCH = 16;
  constexpr int32_t MAX_RR = 512;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b_in, b_f, b_t, b_out, b_ijh, b_ijf, b_ijt, b_ijout;
  pipe.InitBuffer(b_in, BATCH * MAX_RR * 2);    // 16 KB
  pipe.InitBuffer(b_f, BATCH * MAX_RR * 4);     // 32 KB
  pipe.InitBuffer(b_t, BATCH * MAX_RR * 4);     // 32 KB
  pipe.InitBuffer(b_out, BATCH * MAX_RR * 2);   // 16 KB
  pipe.InitBuffer(b_ijh, BATCH * 16 * 2);       // 512 B
  pipe.InitBuffer(b_ijf, BATCH * 16 * 4);       // 1 KB
  pipe.InitBuffer(b_ijt, BATCH * 16 * 4);       // 1 KB
  pipe.InitBuffer(b_ijout, BATCH * 16 * 2);     // 512 B

  auto lo_h = b_in.Get<half>();
  auto lo_f = b_f.Get<float>();
  auto lo_t = b_t.Get<float>();
  auto lo_o = b_out.Get<half>();
  auto ij_h = b_ijh.Get<half>();
  auto ij_f = b_ijf.Get<float>();
  auto ij_t = b_ijt.Get<float>();
  auto ij_o = b_ijout.Get<half>();

  GlobalTensor<half> g_down, g_lo, g_inj;
  g_down.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(down_gm), Tb * Npad);
  g_lo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(lo_b_gm), Tb * Rr);
  g_inj.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(inj_gm), Tb * HC_S + 16);

  const uint16_t rr_blk = static_cast<uint16_t>(Rr / 16);
  const uint16_t gap_blk = static_cast<uint16_t>((Npad - Rr) / 16);
  const uint16_t npad_blk = static_cast<uint16_t>(Npad / 16);

  for (int64_t t = t0; t < t1; t += BATCH) {
    const int32_t n = static_cast<int32_t>((t1 - t < BATCH) ? (t1 - t) : BATCH);
    const int32_t lo_elems = n * static_cast<int32_t>(Rr);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyParams lo_cp{static_cast<uint16_t>(n), rr_blk, gap_blk, 0};
    DataCopy(lo_h, g_down[t * Npad], lo_cp);
    if (has_inject) {
      DataCopyParams ij_cp{static_cast<uint16_t>(n), 1, static_cast<uint16_t>(npad_blk - 1), 0};
      DataCopy(ij_h, g_down[t * Npad + Rr], ij_cp);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Cast(lo_f, lo_h, RoundMode::CAST_NONE, lo_elems);
    PipeBarrier<PIPE_V>();
    Muls(lo_f, lo_f, 0.25f, lo_elems);
    PipeBarrier<PIPE_V>();
    Muls(lo_t, lo_f, -1.0f, lo_elems);
    PipeBarrier<PIPE_V>();
    Exp(lo_t, lo_t, lo_elems);
    PipeBarrier<PIPE_V>();
    Adds(lo_t, lo_t, 1.0f, lo_elems);
    PipeBarrier<PIPE_V>();
    Div(lo_f, lo_f, lo_t, lo_elems);
    PipeBarrier<PIPE_V>();
    Cast(lo_o, lo_f, RoundMode::CAST_NONE, lo_elems);

    if (has_inject) {
      const int32_t ij_elems = n * 16;
      Cast(ij_f, ij_h, RoundMode::CAST_NONE, ij_elems);
      PipeBarrier<PIPE_V>();
      Muls(ij_t, ij_f, -0.25f, ij_elems);
      PipeBarrier<PIPE_V>();
      Exp(ij_t, ij_t, ij_elems);
      PipeBarrier<PIPE_V>();
      Adds(ij_t, ij_t, 1.0f, ij_elems);
      PipeBarrier<PIPE_V>();
      Duplicate(ij_f, 2.0f, ij_elems);
      PipeBarrier<PIPE_V>();
      Div(ij_f, ij_f, ij_t, ij_elems);
      PipeBarrier<PIPE_V>();
      Cast(ij_h, ij_f, RoundMode::CAST_NONE, ij_elems);
      SetFlag<HardEvent::V_S>(EVENT_ID0);
      WaitFlag<HardEvent::V_S>(EVENT_ID0);
      const int32_t out_n4 = (n * HC_S + 15) & ~15;
      for (int32_t i = 0; i < n; ++i) {
        for (int32_t s = 0; s < HC_S; ++s) {
          ij_o.SetValue(i * HC_S + s, ij_h.GetValue(i * 16 + s));
        }
      }
      for (int32_t k = n * HC_S; k < out_n4; ++k) {
        ij_o.SetValue(k, static_cast<half>(0.0f));
      }
      SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
      DataCopy(g_lo[t * Rr], lo_o, lo_elems);
      DataCopy(g_inj[t * HC_S], ij_o, out_n4);
    } else {
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
      DataCopy(g_lo[t * Rr], lo_o, lo_elems);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
}

// ---------------------------------------------------------------------------
// 3. hc_gate_mix_reduce_f16 (double-buffered ping-pong):
//    gate_raw_gm:  [Tb, 8192] fp16
//    xn_gm:        [Tb, 8192] fp16
//    mixed_out_gm: [Tb, 2048] fp16
//    Fuses sigmoid(gate_raw) * xn + 0.25 * (s0 + s1 + s2 + s3).
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_gate_mix_reduce_f16(
    GM_ADDR gate_raw_gm, GM_ADDR xn_gm, GM_ADDR mixed_out_gm, int64_t Tb) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (Tb + bnum - 1) / bnum;
  const int64_t t0 = bid * per;
  int64_t t1 = t0 + per;
  if (t1 > Tb) t1 = Tb;
  if (t0 >= t1) return;

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_grh0, b_grh1, b_xnh0, b_xnh1, b_grf, b_xnf, b_tmp, b_out0, b_out1;
  pipe.InitBuffer(b_grh0, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_grh1, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_xnh0, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_xnh1, HC_W * 2);  // 16 KB
  pipe.InitBuffer(b_grf, HC_W * 4);   // 32 KB
  pipe.InitBuffer(b_xnf, HC_W * 4);   // 32 KB
  pipe.InitBuffer(b_tmp, HC_W * 4);   // 32 KB
  pipe.InitBuffer(b_out0, HC_H * 2);  //  4 KB
  pipe.InitBuffer(b_out1, HC_H * 2);  //  4 KB
  // Total UB = 168 KB << 256 KB

  LocalTensor<half> grh[2] = {b_grh0.Get<half>(), b_grh1.Get<half>()};
  LocalTensor<half> xnh[2] = {b_xnh0.Get<half>(), b_xnh1.Get<half>()};
  LocalTensor<half> outh[2] = {b_out0.Get<half>(), b_out1.Get<half>()};
  auto grf = b_grf.Get<float>();
  auto xnf = b_xnf.Get<float>();
  auto tmp = b_tmp.Get<float>();

  GlobalTensor<half> g_gr, g_xn, g_out;
  g_gr.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_raw_gm), Tb * HC_W);
  g_xn.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xn_gm), Tb * HC_W);
  g_out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mixed_out_gm), Tb * HC_H);

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  DataCopy(grh[0], g_gr[t0 * HC_W], HC_W);
  DataCopy(xnh[0], g_xn[t0 * HC_W], HC_W);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

  for (int64_t t = t0; t < t1; ++t) {
    const int32_t p = static_cast<int32_t>((t - t0) & 1);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;
    if (t + 1 < t1) {
      const int32_t np = p ^ 1;
      const event_t nev = (np == 0) ? EVENT_ID0 : EVENT_ID1;
      WaitFlag<HardEvent::V_MTE2>(nev);
      DataCopy(grh[np], g_gr[(t + 1) * HC_W], HC_W);
      DataCopy(xnh[np], g_xn[(t + 1) * HC_W], HC_W);
      SetFlag<HardEvent::MTE2_V>(nev);
    }

    WaitFlag<HardEvent::MTE2_V>(ev);
    Cast(grf, grh[p], RoundMode::CAST_NONE, HC_W);
    Cast(xnf, xnh[p], RoundMode::CAST_NONE, HC_W);
    SetFlag<HardEvent::V_MTE2>(ev);
    PipeBarrier<PIPE_V>();

    Muls(tmp, grf, -1.0f, HC_W);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, HC_W);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, HC_W);
    PipeBarrier<PIPE_V>();
    Div(xnf, xnf, tmp, HC_W);
    PipeBarrier<PIPE_V>();
    Add(tmp, xnf, xnf[HC_H], HC_H);
    Add(tmp[HC_H], xnf[2 * HC_H], xnf[3 * HC_H], HC_H);
    PipeBarrier<PIPE_V>();
    Add(tmp, tmp, tmp[HC_H], HC_H);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, 0.25f, HC_H);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE3_V>(ev);
    Cast(outh[p], tmp, RoundMode::CAST_NONE, HC_H);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopy(g_out[t * HC_H], outh[p], HC_H);
    SetFlag<HardEvent::MTE3_V>(ev);
  }

  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
}

// ---------------------------------------------------------------------------
// 4. hc_write_fused_f16 (double-buffered ping-pong):
//    stack_in_gm:  [Tb, 8192] fp16
//    y_gm:         [Tb, 2048] fp16
//    inj_gm:       [Tb, 4]    fp16
//    stack_out_gm: [Tb, 8192] fp16
//    Fuses stack_out[t, s, h] = stack_in[t, s, h] + y[t, h] * inj[t, s].
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void hc_write_fused_f16(
    GM_ADDR stack_in_gm, GM_ADDR y_gm, GM_ADDR inj_gm, GM_ADDR stack_out_gm, int64_t Tb) {
  const int64_t bid = GetBlockIdx();
  const int64_t bnum = GetBlockNum();
  const int64_t per = (Tb + bnum - 1) / bnum;
  const int64_t t0 = bid * per;
  int64_t t1 = t0 + per;
  if (t1 > Tb) t1 = Tb;
  if (t0 >= t1) return;

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_sh0, b_sh1, b_yh0, b_yh1, b_oh0, b_oh1, b_ijh0, b_ijh1, b_tmph;
  pipe.InitBuffer(b_sh0, HC_W * 2);    // 16 KB
  pipe.InitBuffer(b_sh1, HC_W * 2);    // 16 KB
  pipe.InitBuffer(b_yh0, HC_H * 2);    //  4 KB
  pipe.InitBuffer(b_yh1, HC_H * 2);    //  4 KB
  pipe.InitBuffer(b_oh0, HC_W * 2);    // 16 KB
  pipe.InitBuffer(b_oh1, HC_W * 2);    // 16 KB
  pipe.InitBuffer(b_ijh0, 32 * 2);     // 64 B
  pipe.InitBuffer(b_ijh1, 32 * 2);     // 64 B
  pipe.InitBuffer(b_tmph, HC_H * 2);   //  4 KB (pure-FP16 Muls+Add, skips 2x8192 FP32 casts!)
  // Total UB = 76.1 KB << 256 KB

  LocalTensor<half> sh[2] = {b_sh0.Get<half>(), b_sh1.Get<half>()};
  LocalTensor<half> yh[2] = {b_yh0.Get<half>(), b_yh1.Get<half>()};
  LocalTensor<half> oh[2] = {b_oh0.Get<half>(), b_oh1.Get<half>()};
  LocalTensor<half> ijh[2] = {b_ijh0.Get<half>(), b_ijh1.Get<half>()};
  auto tmph = b_tmph.Get<half>();

  GlobalTensor<half> g_sin, g_y, g_inj, g_sout;
  g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stack_in_gm), Tb * HC_W);
  g_y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_gm), Tb * HC_H);
  g_inj.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(inj_gm), Tb * HC_S + 16);
  g_sout.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stack_out_gm), Tb * HC_W);

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

  {
    const int64_t ij_base0 = (t0 * HC_S) & ~15LL;
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(sh[0], g_sin[t0 * HC_W], HC_W);
    DataCopy(yh[0], g_y[t0 * HC_H], HC_H);
    DataCopy(ijh[0], g_inj[ij_base0], 16);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  }

  for (int64_t t = t0; t < t1; ++t) {
    const int32_t p = static_cast<int32_t>((t - t0) & 1);
    const event_t ev = (p == 0) ? EVENT_ID0 : EVENT_ID1;
    if (t + 1 < t1) {
      const int32_t np = p ^ 1;
      const event_t nev = (np == 0) ? EVENT_ID0 : EVENT_ID1;
      const int64_t ij_base_n = ((t + 1) * HC_S) & ~15LL;
      WaitFlag<HardEvent::V_MTE2>(nev);
      DataCopy(sh[np], g_sin[(t + 1) * HC_W], HC_W);
      DataCopy(yh[np], g_y[(t + 1) * HC_H], HC_H);
      DataCopy(ijh[np], g_inj[ij_base_n], 16);
      SetFlag<HardEvent::MTE2_V>(nev);
    }

    const int64_t ij_base = (t * HC_S) & ~15LL;
    const int32_t ij_off = static_cast<int32_t>((t * HC_S) - ij_base);
    WaitFlag<HardEvent::MTE2_V>(ev);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    half sc_h[HC_S];
    for (int32_t s = 0; s < HC_S; ++s) {
      sc_h[s] = ijh[p].GetValue(ij_off + s);
    }
    WaitFlag<HardEvent::MTE3_V>(ev);
    for (int32_t s = 0; s < HC_S; ++s) {
      Muls(tmph, yh[p], sc_h[s], HC_H);
      PipeBarrier<PIPE_V>();
      Add(oh[p][s * HC_H], sh[p][s * HC_H], tmph, HC_H);
      PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE2>(ev);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopy(g_sout[t * HC_W], oh[p], HC_W);
    SetFlag<HardEvent::MTE3_V>(ev);
  }

  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
}
