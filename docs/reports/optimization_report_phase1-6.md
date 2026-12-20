# Ascend 310P Qwen4 优化报告（Phase 1–6 首版已落地并独立验收）

- 日期：2026-12-19；设备：devixtreme-ssh49（2×Ascend 310P3，CANN 9.3.0-beta.2）；模型：Qwen4-35B-A3B Q4_K_XL shard1
- 协同看板：**32/32 done，0 blocked**；本地↔远端 58 个非 build 文件 MD5 一致；`npu-smi info` 无残留进程。
- Phase 1–5 已在前一份报告验收（graph c=1 ~30–35.5 tok/s；K=0..3 100% match）。

## 1. Phase 6 实现（新增）

- **6A 多槽执行器**（仅改 `qwen4_device.h/.cpp`）：
  - `Options::slots` 1..8（默认 8）；`slot_capacity/slot_seq_len/slot_reset/slot_forward_ex(slot, ids, pos, all_logits)/step_batch(slots, tokens, positions, all_logits)`；旧 `forward/forward_ex/mtp_*` 绑定 slot 0、旧 T=1/T=2 图与 MTP 行为保持。
  - 每槽持久状态：QSA KV `[nkv_l, slots, max_seq, hd]`（4D scatter indices `{head,slot,pos}`，K 批量/V 逐行）、GDN state `[slots,nv_l,dh,dh]`、conv `[slots,4,C]`、PLE hist `[slots,9,W]`；host `slot_seq_len/seq_ids`。
  - 批 body（Eager/图共用）：dense/HC/MoE/head M=B；GDN qkvz/ba/sout M=B，batched conv + recurrent 单次 launch（探针与逐槽 T=1 bit-identical）；QSA M=B + 每槽 KV 块 masked BMM；MoE routed `in_rows=B,out_rows=B*8`、weighted reduce `[B,8,H]→[B,H]`；AllReduce `H*B`。
  - 图桶：`PROTO_GRAPH_SIZES`，310P 每进程最多 2 图；Engine 连续批处理默认 `1,8`（T=1 图 + 宽度 8 批图）；`step_batch` 仅当 `slots=={0..N-1}` 命中宽度 N 图，其余 Eager。宽度 8 图 capture 281–292 ms / 14266 op；旧 T=1/T=2 图 capture ~82–134 ms。
- **6B 连续批处理调度器**（新增 `scheduler.h/.cpp`，改 `engine.h/.cpp`、`apps/serve.cpp`、`tools/bench.cpp`）：
  - 专属调度线程：请求队列、空闲槽接纳、新请求优先 prefill（`slot_forward_ex`，默认 8-token 片 chunked prefill）、活跃请求一次 `step_batch` 共享权重前向、每请求独立采样/stop/EOS/max_tokens/abort/on_token SSE；完成释放槽；析构安全停止。
  - 单请求快路径：active=1 且无 pending 时走 slot0 旧图表/路径；多请求 plain batched decode（当前未在调度器集成 MTP）。
  - dummy 槽 padding：`2<=B<W` 时用 dummy 槽补齐到 `{0..W-1}` 命中宽度 8 图；T-32 修复 `dummy_pos` 长期溢出（`kDummyPosCap=1024`，超限 `slot_reset(dummy)`+pos 归零，不影响真实槽）。
  - 开关/回退：`PROTO_SCHED=0` 回退旧串行路径；`PROTO_GRAPH_SIZES` 可调；`--spec-k 0` 显式关闭（不再需 PROTO_SPEC_K）；legacy/CPU 路径不变；slots 默认 8（PROTO_SLOTS/--slots）。
  - **明确限制**：scheduler 暂未集成 MTP 投机解码（`spec_tokens>0` 打印 WARN 后以 plain batched decode 运行）；`step_batch` 每槽每步 1 token。

## 2. 独立验收数据

- **多槽正确性（verifier-1 T-31 自写 probe，非复用 worker）**：从零构建 0 error；独立 ALL PASS：
  - interleaved prefill/decode B=3 vs slot0 参考 maxabs=0；`slot_reset(5)` 仅清 slot5、其它槽 bit 不变；chunked prefill vs one-shot maxabs=0；packed-8 step_batch vs 参考 16/16 tokens maxabs=0（步时 120.1ms）；重复 slot/越界/长度/位置/空批全部抛异常 PASS。
- **HTTP 并发 SSE（proto-serve --device ascend --slots 8，OpenAI /v1/chat/completions，max_tokens=128）**：
  | 并发 | 吞吐（wall） | TPOT/稳态 | 结果 |
  |---|---|---|---|
  | c=1 | 17.34–23.98 tok/s | TPOT 33.5ms（decode ~29.8 tok/s） | 200，127 chunks 含 `x = 5` |
  | c=2 | 18.01 tok/s | ~86.5ms | 200，两请求输出正确无串扰 |
  | c=4 | **35.66 tok/s** | TPOT 91.19ms（decode ~43.9）**未达 70+** | 4 路 127/62/90/127 chunks 正确 |
  | c=8 同长 | **80.33 tok/s** | TPOT 79.41ms（decode 100.7 tok/s） | 8×127 chunks，全部含 `x = 5`，8 路输出一致 |
- 独立 verifier-1（T-31）：c=8 同长 mt=48 TPOT 86.2ms → 稳态 decode ~92.8 tok/s，wall 45.3 tok/s（TTFT 4.41s + prefill 主导）；c=4 mt=32 TPOT 93.2ms/wall22.4；混合 c=8（math1/math2/capital）200 全完成无串扰；Anthropic /v1/messages SSE 200/32 chunks/含 `x = 5`，可与 OpenAI c=4 同时并发；c=4/c=8 输出逐请求正确。
- **T-32 长时边界（fake executor，无 NPU）**：2 real + 6 dummy，>5×cap padded batch（每 dummy 6489 步、6 次重置），所有传给 `step_batch` 的 positions <4096，dummy 上限 1023，真实槽不被 reset、token 记账正确；`ALL OK`。随后实际 c=4/c=8 mt=24 SSE 200/24 chunks/含 `x=5`，trace 显示 pad8 命中 54 次，`step_batch B=4 pad=8` 85–92ms，无越界；npu-smi 0。
- **回归**：proto-fwd-test device top1=11751 `' Paris'`、inc-vs-freshfull=0、T=2=0、MTP K1/2/3 match=OK；legacy/CPU fwd-test PASS；PROTO_SCHED=0（`slots=1 serialized`）、MOE_W4A8=0、PROTO_ACLGRAPH=0 回退 PASS；旧 bench K=1 ~31.8 tok/s 保持（T-27 预热修复）；无残留进程。

## 3. 当前关键文件 MD5（本地=远端）

- `include/proto/models/qwen4_device.h` = `cc02b5861e0e0c88d8f43aa6b6608936`（268 行）
- `src/models/qwen4_device.cpp` = `b8bf9b2f13cb18f95ea72de16aa43a31`（5526 行）
- `include/proto/runtime/scheduler.h` = `74578da52f5ef3e10ffbfe967ee0638d`（新）
- `src/runtime/scheduler.cpp` = `d7f315740df62576280ec62191438e4c`（新，含 kDummyPosCap 修复）
- `include/proto/runtime/engine.h` = `fba018aaa79876e81c6eb1ae1ab76617`
- `src/runtime/engine.cpp` = `16edc1378ab91c8b852fee867f603947`
- `apps/serve.cpp` = `c583ca923dbdedcde6bfb069bc8268c0`
- `tools/bench.cpp` = `bb64f24151deaba59c79acc7faf111b3`
- `tools/fwd_test.cpp` = `21c9cf4cfdfb9cd0a7b0ad43ac7859f7`
- `include/proto/device/ascend_ops.h` = `26e07ea66304a1a70b5e04c9a195f9ae`；`src/device/ascend_ops.cpp` = `b208028fa881d1a2593a679132aee433`；`tools/ascend_ops_test.cpp` = `4c986897a0b1a9de99375c08b5cb7af0`
- `include/proto/models/qwen4.h` = `ff3af1936925e9508234d6278094c0ef`；`src/serve/http_server.cpp` = `556b14a0d0daf0971c0e43ac823e98ad`

## 4. 已知限制 / 后续（不虚报）

1. **c=4 未达 70+ tok/s**：实测 35.66 wall（decode 43.9）。根因：调度器为 plain 每槽 1 token，宽度 8 批图对 4 个真实行仍有 4 行 padding，上限约 4/~80ms≈50 tok/s；计划 70+ 需**多槽 MTP K=1 verify（4 槽×2 token=8 行命中 T=8 图）**或宽度 4 专用图（实测宽度 4 图 decode ~61.5 tok/s 但仍未到 70，且 c=8 退化 Eager ~36，故默认保留 1,8）。
2. **c=1 未到 30–35+**：调度器 plain 路径 ~29.8 tok/s；Phase5 单请求 MTP K=1 的 ~31.8 tok/s 仍可用 `PROTO_SCHED=0` 或后续单请求快速路径保留；scheduler 尚未集成 MTP，`spec_tokens>0` 明确 WARN 忽略。
3. **c=2 18 tok/s**：宽度 8 padding 摊薄；可后续对低并发自适应宽度 2/4 图或 Eager 选择（TP2 仅 2 图限制：默认 1,8）。
4. **图桶限制**：TP2 每进程最多 2 张 ACLGraph；活跃槽非连续（短请求早停）时自动退回 Eager（正确但慢）；`PROTO_GRAPH_SIZES` 可配置（如 1,4 牺牲 c8）。
5. **MTP 多槽 spec 未实现**、文档 `docs/BASELINE.md`/`docs/ARCHITECTURE.md` 尚未同步 Phase5/6（待最后收尾），`tools/fwd_test.cpp` 仍为旧单流测试。
6. 证据/脚本：`scratch/t29_verification.md`、`t30_verification.md`、`t32_verification.md`、`v_t31_*.{cpp,sh,log}`、远端 `/root/v_t31`、`/root/t29`、`/root/t30`、`/root/t32`；优化前报告 `optimization_report_phase1-5.md`。
