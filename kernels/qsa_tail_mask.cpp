#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qsa_tail_mask_f16(
    GM_ADDR s_gm, int64_t M, int64_t Sm, int64_t Gq, int64_t pos0) {
  int64_t bid = GetBlockIdx();
  int64_t bnum = GetBlockNum();
  int64_t per = (M + bnum - 1) / bnum;
  int64_t r0 = bid * per;
  int64_t r1 = r0 + per;
  if (r1 > M) r1 = M;
  if (r0 >= r1) return;

  constexpr int32_t CHUNK = 4096;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf, btmp;
  pipe.InitBuffer(buf, CHUNK * 2);
  pipe.InitBuffer(btmp, 64 * 2);
  auto neg = buf.Get<half>();
  auto tmp = btmp.Get<half>();
  Duplicate(neg, (half)(-10000.0f), CHUNK);
  PipeBarrier<PIPE_ALL>();

  GlobalTensor<half> gs;
  gs.SetGlobalBuffer((__gm__ half*)s_gm, M * Sm);

  for (int64_t r = r0; r < r1; ++r) {
    int64_t start = pos0 + (r / Gq) + 1;
    if (start < 0) start = 0;
    if (start >= Sm) continue;
    int64_t row_off = r * Sm;
    // Lead unaligned [start, align_start): DataCopy 16-elem aligned chunk through UB
    int64_t base16 = (row_off + start) & ~15LL;
    int64_t lead_end = base16 + 16;
    int64_t row_end = row_off + Sm;
    if (lead_end > row_end) lead_end = row_end;
    if (row_off + start > base16 && base16 + 16 <= M * Sm) {
      DataCopy(tmp, gs[base16], 16);
      PipeBarrier<PIPE_ALL>();
      for (int64_t p = row_off + start; p < lead_end; ++p) {
        tmp.SetValue((int32_t)(p - base16), (half)(-10000.0f));
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(gs[base16], tmp, 16);
      PipeBarrier<PIPE_ALL>();
    } else {
      lead_end = row_off + start;
    }
    int64_t c = (lead_end + 15) & ~15LL;
    // Handle if rounding up skipped anything
    if (c > lead_end && c <= row_end && c - 16 >= row_off) {
      DataCopy(tmp, gs[lead_end], 16);
      // Already handled by base16 if row_off+start > base16
    }
    c = lead_end;
    if (c & 15LL) c = (c + 15) & ~15LL;
    int64_t tail_aligned = row_end & ~15LL;
    for (; c < tail_aligned; c += CHUNK) {
      int32_t n = (int32_t)((tail_aligned - c < CHUNK) ? (tail_aligned - c) : CHUNK);
      DataCopy(gs[c], neg, n);
    }
    if (row_end > tail_aligned && tail_aligned + 16 <= M * Sm) {
      PipeBarrier<PIPE_ALL>();
      DataCopy(tmp, gs[tail_aligned], 16);
      PipeBarrier<PIPE_ALL>();
      for (int64_t p = tail_aligned; p < row_end; ++p) {
        tmp.SetValue((int32_t)(p - tail_aligned), (half)(-10000.0f));
      }
      PipeBarrier<PIPE_ALL>();
      DataCopy(gs[tail_aligned], tmp, 16);
    }
  }
  PipeBarrier<PIPE_ALL>();
}
