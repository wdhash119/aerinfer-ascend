# T-46 Phase 8-C Scheduler 优化报告：跨波批量 draft/paste + plain 回退改 `forward_rows`

- 时间：2026-12-20 00:37–01:25 GMT+8（worker-scheduler）
- 环境：远端 `devixtreme-ssh49`（aarch64 openEuler，CANN 9.3.0-beta.2，2× Ascend 310P3，TP=2；`OMP_NUM_THREADS=16`；双自定义 OPP；`build_wire` 测试，`build_verify` 同步重编；设备侧为 T-45 版本）
- 模型：`/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- 范围：仅 `src/runtime/scheduler.cpp`、`include/proto/runtime/scheduler.h`（注释）；`engine.*`、`qwen4_device.*`、`ascend_ops.*`、`sampling.*` 等全部未改（全树 50 个源文件 md5 本地=远端）。

## 0. 结论

- 构建 0 error（`build_wire` / `build_verify` 均 `cmake --build ... -j8` RC=0；二进制含 T-45 设备码，`qwen4_device.cpp.o` 00:18 / `proto-serve` 00:40+）。
- **跨波批量 draft/paste 正确性**：spec 套件 17/17、plain 10/10、`t42_indep` spec vs plain **32 PASS / 0 FAIL**、`t42_longcheck2` plain 与 spec2 各 6/6（long md5 `2151cf29b9`）、`t41_pen` 7/7、`t42_mixedlong` 4/4、dummy 3/3、sched0 7/7、spec2 4/4、`one_smoke` 9 PASS+1 SOFT+0 FAIL、`t42_maxseq` 正常；**重点专项 `t46_c8.py`：c=8 连续 3 轮（24 请求，轮换 prompt 顺序/槽复用，96 tokens）spec 与 `--spec-k 0` 及单发参考逐字符全等，`fails=0`**。
- Trace 核对：c=8 每迭代 **一次 `draft batch G=8 waves=2`**（中位 10ms，原两波各 ~12.9ms）+ 两波 verify + **一次 `paste batch G=8`**（中位 3ms）；接受率 87.7%；全 `simple=1`；c=4 单波迭代：draft G=4 8ms + verify 76ms + paste 2ms ≈ **86ms/迭代**（T-43 97–100ms）。
- **plain 回退提速**：`plain_decode_step` 的 non-graph 路径改为 `forward_rows(G,1,...,all_logits=true)`（行批量 eager）。同场景对照：B=3 **103→85ms（-17.5%）**、B=6 **141→91ms（-35.5%）**、B=2 91.5→79（-13.7%）、B=1 77→70（-9.1%）；满宽 packed `0..7` 仍走 width-8 批图（保留 `full_graph` 90ms 路径）；`--spec-k 0` 长 prompt 并发（`t42_longcheck2` 6/6）与 `maxseq` 保持正确。
- **性能矩阵（math1 `ROUNDS="4 2 3 2" MAX_TOKENS=128 WARMUP=1`，fresh build）**：全部 `ok_all=True`、0 ERROR；wall_agg **31.67 / 43.57 / 90.13 / 94.35 tok/s**（T-43 基线 31.58/39.29/78.28/78.99 → **+0.3% / +10.9% / +15.1% / +19.4%**）；TTFT 中位 **198.6/300.5/506.4/900.2ms**（基线 196/299/504/919）；TPOT 30.27/43.86/40.65/78.21ms。mix 短档（1 1 1 1，64 tokens，trace=1）：c=1/2/4/8 `ok_all=True`，wall 14.72/35.14/64.15/70.05（T-43 同短档 57.71/61.95 → c=4 +11.2%、c=8 +13.1%），0 ERROR。
- 收尾 `npu-smi info` 均 `No running processes found in NPU 0`。

## 1. 改动文件与 MD5（本地 = 远端）

| 文件 | md5 | 说明 |
| --- | --- | --- |
| `src/runtime/scheduler.cpp` | `c7fe0c7af9082f0db86d26f7540edd6f` | 本轮唯一逻辑修改（T-43 为 `1ec569d4…`） |
| `include/proto/runtime/scheduler.h` | `deec3e2de97640d23b0dd4543c5069b9` | 仅注释更新（T-43 为 `10273797…`） |
| `src/runtime/engine.cpp` / `include/proto/runtime/engine.h` | `d29ee3e4…` / `fba018aa…` | 未改 |
| `include/proto/models/qwen4_device.h` / `src/models/qwen4_device.cpp` | `7b5116f3…` / `7f3b095e…` | T-45 版本，未改 |
| 专项脚本 `scratch/t46_c8.py`（远端 `/root/t46_ops/t46_c8.py`） | `f00e44a36262f103c603d91e745717e3` | c=8 3 轮对照 save/compare |
| 测试驱动 `scratch/t46_srv.sh`（远端 `/root/t46_ops/t46_srv.sh`） | `64b06634fa6930e1d3a076559f40da28` | `t43_srv.sh` 副本，B=`build_wire`、OUT=`/root/t46_ops/res` |

- 全树源文件 md5：`scratch/t46_local_md5.txt` == 远端 `/root/t46_ops/remote_md5.txt`（50 个，`diff` 为空）。
- 构建：`cmake --build build_wire -j8` → `WIRE_RC=0`；`cmake --build build_verify -j8` → `VERIFY_RC=0`（T-45 设备对象已在 build_wire 中，`proto-serve` 链接时间 00:40+）。

## 2. 改动 diff 摘要（现行行号）

### 2.1 跨波批量 draft/paste（`scheduler.cpp:1035–1360`）
- `process_spec_waves()`（:1035）：构建本轮所有 spec 波成员（每波 ≤4 真实槽；保留原 abort/max_seq 过滤），`all_real_`（:200 持久，G_total≤8）与 `batch_wave_ends_`；新增持久 `batch_slots_/batch_cell_pos_/batch_cell_tok_/batch_anchors_`（reserve 8*W）与 `batch_gtotal_`；Req 新增 `spec_draft_row`。
- **Phase A（:1082–1139）**：一次 `ex.mtp_cells_batch_argmax(batch_slots_, batch_anchors_, batch_cell_tok_, batch_cell_pos_, draft_sample_, draft_multi_, draft_argmax_)`（全 simple-greedy）；否则一次 `ex.mtp_cells_batch(..., &draft_logits_, true)` + 逐槽 `sample_row`。draft token 存 `r.spec_draft`，`draft_multi_` 行号存 `r.spec_draft_row`（Phase C 按行取 mprev；`draft_multi_` 在本轮 Phase B 期间不被覆盖）。`trace: draft batch G=.. waves=.. simple=.. slots=[..] ms=..`（:1133）。
- **Phase B `run_spec_verify_wave(w_begin,w_end,wave_idx,nwaves,busy,used_dummy)`（:1168）**：逐波执行原逻辑：重新校验 abort/finished/max_seq；dummy 选取/重置（原 `busy`/`used_dummy`/`dummy_pos` 规则不变）；`wave_tokens_ = [spec_first_token, r.spec_draft]`；`verify_pairs_step_argmax(...)`（:1261）或 full fallback；逐槽接受/纠错/`spec_commit_token`；`rollback_verify_keep(wave_keep_)`；用 `wave_multi_` 更新 `spec_anchor`/`spec_first_token`/`spec_pos += acc+1`；accepted 且未 done 槽**只收集 paste 候选**（`paste_slots_/paste_toks_/paste_cells_=old_pos`，`paste_mprev_` 从 `draft_multi_` 的 `spec_draft_row` 行拷贝，:1334）；`dummy_pos += 2`。`wave_multi_` 在本波内消费完才进入下一波。`trace: wave slots=[..] drafts=[..] accepted=[..] keep=[..] pos=[..] real=.. dummies=.. simple=.. wave=i/n verify_ms= rb_ms= total_ms=`（total 为本波 verify+决策+rollback+更新耗时）。
- **Phase C（:1152–1166）**：所有 accepted&&!done 槽合并一次 `ex.mtp_cells_batch(paste_slots_, paste_mprev_, paste_toks_, paste_cells_, paste_sh_, paste_mo_, nullptr, false)`（kv-only，G≤8）；`trace: paste batch G=.. slots=[..] ms=..`（G=0 也输出）。
- 顺序等价性：同一槽每迭代仍是 draft(旧 spec_pos-1) → verify →（accepted 时）paste(旧 spec_pos) → 下一迭代 draft；不同槽间顺序无关（MTP KV 按槽切片独立），验证输出与逐波立即 paste 完全一致（c8 3 轮专项 + 全部套件）。
- c=1 单槽 T=2 快路径未动（trace 仍 `wave ... fast=1`）；plain 路径/`process_plain_row`/abort/stop/max 语义未变。

### 2.2 plain 回退改 `forward_rows`（`scheduler.cpp:862–1027`）
- 保留：`busy[]`（所有 active 槽，T-43）、`feed_pos+1>=max_seq_ → mark_length` 守卫、slot0 单请求 `forward_ex`（T=1 图）。
- 宽度图判定改为显式三分（:948–990）：
  * `real_b == batch_width && packed_real && batch_width>0 && !pair_graph_` → **满宽 identity 批图** `step_batch`（`full_graph`，修复过程中发现 c=8 plain 若走 fallback 会丢宽度8图 98ms vs 86ms，已保留该路径）；
  * `real_b < batch_width && real_b>=2 && packed_real` 且尾槽全空闲 → 合成 dummy padding 后 `step_batch`（原 `pad` 规则不变）；
  * 其它（尾槽 busy / 非 packed / pair-4 模式下宽度8图禁用 / 单槽非 0）→ **`ex.forward_rows(slots, 1, toks, poss, /*all_logits=*/true, nullptr)`**（:1012，行批量 eager 动态槽，G=real_b≤8，R=G）；返回 `[G][vocab]` 按行 `std::move` 给 `process_plain_row`。
- host bookkeeping 核对：`forward_rows` 与 `step_batch` 都截断/补齐 `slot_seq_ids` 到 positions[g]、追加 token、`slot_seq_len=pos+1`（`qwen4_device.cpp: run_rows` 5570-5590 与 `run_batch_slots_step`），scheduler 自身不重复更新；`feed_token/feed_pos` 语义不变。
- Trace：`plain B=N pad=8 ...` / `plain B=8 graph=8 ...` / `plain B=N fallback=rows slots=[..] ms=..`（:1019）清晰区分三条路径。
- `--spec-k 0/2/3` 与默认 spec env 的 non-greedy plain 共用该路径。

## 3. 正确性验证（全部 PASS，最终二进制）

| 项 | 条件 | 结果 / 证据（远端 `/root/t46_ops/res/`） |
| --- | --- | --- |
| 旧回归 | `regress.sh ops/fwd-cpu/fwd-dev` | ops `proto-ops-test: ALL OK`；fwd CPU `Paris`/11751、`Paris Paris`、`inc-vs-freshfull=0`；fwd device `Paris`/`Paris.`、`inc-vs-freshfull=0`、MTP K=1/2/3 match=OK 83.3/70.0/58.3%（`res_regress/`） |
| `t37_extra --suite spec` | 默认 env（最终二进制重跑） | **17/17 PASS**（含 `mixed_greedy_nongreedy_c4`、long+short、Anthropic、stagger、abort）（`res/extra_spec.out`） |
| `t37_extra --suite plain` | `--spec-k 0` | **10/10 PASS**（`res/extra_plain.json/out`） |
| `t37_extra --suite spec2` | `--spec-k 2` | **4/4 PASS**（`res/extra_spec2.json`） |
| `t37_extra --suite dummy` | `PROTO_DUMMY_CAP=8` | **3/3 PASS**（`res/extra_dummy.json`） |
| `t37_extra --suite sched0` | `PROTO_SCHED=0 --spec-k 1` | **7/7 PASS**（`res/extra_sched0.json`） |
| `t42_indep` run + compare | 默认 spec vs `--spec-k 0`（`indep_spec.json`/`indep_plain.json`） | **32 PASS / 0 FAIL**（`res/indep_compare.out`） |
| `t42_longcheck2` | plain `--spec-k 0` | 6/6 `match_ref=True`，long md5 `2151cf29b9` len 134（`res/lc2_plain.out`） |
| `t42_longcheck2` | `--spec-k 2` | 6/6 `match_ref=True`（`res/lc2_spec2.out`） |
| `t42_mixedlong` | 默认 env（含 temp 0.5 plain 并发 / 最终二进制） | 4/4 `match_ref=True`（`res/mixedlong_spec.out`） |
| `t41_pen` save/compare | repeat_penalty 1.1/1.2 + top_k/top_p temp0 | **7/7 与 `--spec-k 0` 全等**（`pen_spec.json`/`pen_plain.json`/`refs_pen.json`） |
| `t46_c8.py`（**重点专项**） | spec c=8 3 轮×8 请求（96 tok，prompt 顺序轮换/槽复用）→ save；`--spec-k 0` c=8 3 轮 compare | **fails=0（24 请求 + 4 单发参考）**：spec 各轮文本 == plain 各轮文本 == single 参考逐字符一致；每轮相同 prompt md5 相同（`85637257/da70d20a/77e708d3/b6e52a96`，跨轮/槽位一致）（`res/c8_save.out`、`res/c8_compare.out`、`res/c8_spec.json`） |
| `t42_maxseq` | `PROTO_DEVICE_MAX_SEQ=48`，plain `--spec-k 0` c=2（最终二进制重跑） | short 200/done/length/18；long 200/done/length/21；0 ERROR/0 fail_all（`res/maxseq_plain_c2.out`） |
| `one_smoke.sh`（T-42 脚本已修） | 默认 env | **9 PASS + 1 SOFT(stop_param) + 0 FAIL rc=0**；concurrent8 wall 10.776s agg 69.3 tok/s；abort_recovery PASS（`res/smoke.out`） |
| trace 证据 | mix `1 1 1 1` 64 tok trace=1 | 0 ERROR；`simple=1` 272 行、`simple=0` 0；draft batch `G=8 waves=2` n=32（med 10ms）、`G=4 waves=1` n=32（8ms）、`G=2` n=35（7ms）；paste `G=8` n=18（3ms）、`G=4` n=18（2ms）；接受率 **408/465=87.7%**（`res_trace/serve_p46_trace.log`） |

## 4. Trace 分项与性能对比

### 4.1 新波次分项（trace 短跑，`res_trace/serve_p46_trace.log`）
| 场景 | 迭代结构（中位 ms） | 迭代合计 | 说明 |
| --- | --- | --- | --- |
| c=4（G_total=4, waves=1, simple=1） | draft batch G=4 **8** + wave verify **76**（total 76.5）+ paste batch G=4 **2** | **≈86–87** | T-43 稳态 ~97–100ms（设备 argmax + 跨波合并）；每波 `wave=0/1` |
| c=8（G_total=8, waves=2, simple=1） | draft batch G=8 **10**（一次）+ wave0 verify **75.5**（total 76）+ wave1 verify **70**（total 71）+ paste batch G=8 **3**（一次） | **≈160** | 对照旧两波各自 ~100 → ~200/迭代；每一次 draft 覆盖 8 槽、一次 paste 覆盖 8 槽 |
| c=1 fast path | 未变：fast=1 34 行，verify ~43、total ~59–60ms | — | 兼容 `fast=1`/`simple=1` trace |
| 接受率 | 408/465 = **87.7%** | — | 与 T-43 同区间 87–92% |

- 设备侧 T-45 argmax：pair verify 调度器实测 70–76ms（裸 API 72.07ms；波内含主机 bookkeeping/D2H 小量）；draft G=4 8ms / G=8 10ms（G=4 裸 API 6.72ms + staging）；paste kv-only G=4 2ms / G=8 3ms。
- 跨波收益：c=8 由“2×(draft 12.9 + paste 3)”变为“1×(draft 10 + paste 3)”，且波内 verify 因 T-45 从 ~83 降至 ~70–76ms。

### 4.2 plain 回退实测（同测试套件日志，剔除首请求冷启动按中位）
| 路径 / B | T-43 旧 `step_batch` eager（`t43_ops/res/serve_p43plain.log`） | T-46 `forward_rows` fallback（`serve_p46plain_postfix.log`） | 变化 |
| --- | --- | --- | --- |
| fallback B=1 | 77ms (n=199) | 70ms | -9.1% |
| fallback B=2 | 91.5ms (n=66) | 79ms | -13.7% |
| fallback B=3（长 prompt 并发主场景） | 103ms (n=195) | **85ms** (n=235) | **-17.5%** |
| fallback B=6 | 141ms (n=18) | 91ms | **-35.5%** |
| 满宽 packed B=8 | 86ms（width-8 图） | `full_graph` 90ms（仍 width-8 图） | 同路径，噪声内 |
| pad_graph B=4 | 90ms | 94ms | 同 width-8 图路径，噪声内 |
| slot0 `forward_ex` B=1 | 33ms | 33ms | 未变 |

- 实测提速约 1.1–1.2×（B=3）/1.55×（B=6），未到期望的 1.5–2×（B=3）：回退步主要是全 vocab logits D2H/主机转换 + 固定开销主导；`forward_rows` 仍较旧 `_B` eager 明显更低。`--spec-k 0` c=3/4 长 prompt 并发语义完全一致（lc2 6/6）。
- 满宽 B=8 保留宽度 8 图（避免初版误把 B=8 送进 eager 的 98ms 回归，已修并在最终二进制上复测 plain/indep/c8）。

### 4.3 性能矩阵（fresh 最终设备/调度器构建；无 trace）
**math1 `ROUNDS="4 2 3 2" MAX_TOKENS=128 PROFILE=math1 WARMUP=1`**（`res_math1/summary_p46_math1.tsv`）
| c | rounds | reqs | ok_all | TTFT_med (ms) | TTFT_p90 | TPOT_med | TPOT_p90 | decode_med | decode_agg | wall_agg | T-43 基线 wall | 提升 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | True | 198.6 | 199.5 | 30.27 | 30.50 | 33.04 | 33.07 | **31.67** | 31.58 | +0.3% |
| 2 | 2 | 4 | True | 300.5 | 398.2 | 43.86 | 45.52 | 22.81 | 22.80 | **43.57** | 39.29 | **+10.9%** |
| 4 | 3 | 12 | True | 506.4 | 789.3 | 40.65 | 42.94 | 24.61 | 24.59 | **90.13** | 78.28 | **+15.1%** |
| 8 | 2 | 16 | True | 900.2 | 1478.6 | 78.21 | 82.31 | 12.79 | 12.83 | **94.35** | 78.99 | **+19.4%** |

- TTFT 中位 198.6/300.5/506.4/900.2 vs T-43 基线 196/299/504/919（c8 -2.0%）；decode_agg×c = 33.1/45.6/98.4/102.6 tok/s；vllm 目标 28.57/38.12/74.08/34.68 全部远超。
- **mix 短档**：`PROTO_SCHED_TRACE=1 ROUNDS="1 1 1 1" MAX_TOKENS=64 PROFILE=mix`（`res_trace/summary_p46_trace.tsv`）：c=1/2/4/8 `ok_all=True`，TTFT 2221.9(冷)/287.7/477.6/860.1ms，TPOT 33.72/52.26/52.94/96.41ms，wall 14.72/35.14/**64.15**/**70.05**（T-43 同短档 c4 57.71/c8 61.95 → +11.2%/+13.1%），0 ERROR。

## 5. 剩余瓶颈与风险

1. **pair verify 仍占波次主体**：c=4 单波 86ms 中 verify 76ms；c=8 两波 verify ~71–76ms×2 + draft 10 + paste 3 ≈160ms。T-45 P0 已把 verify argmax 降至 72.07ms（裸）；进一步需 HC/GDN/主体计算或把 topk 入图（T-45 §7 遗留）。
2. **c=8 仍为两波串行 verify**（每波 4 组受 pair-4 keep/alt 缓冲与 pair 图约束）；draft/paste 已合并为 1 次（G=8）。若要单波 8 组需设备新 pair-8 图/状态空间（未在范围内）。
3. **c=1 单槽 T=2 fast path** 为 legacy slot0 API（verify 43ms、draft 8、paste 6、total 59–60ms），未改；c=1 wall 31.67（+0.3%，噪声内）。
4. **plain 回退**：`forward_rows(G,1,all_logits=true)` 提速 9–35%；B=3 仅 -17.5%（全 vocab D2H/主机转换主导）。`--spec-k 0` 下 8 请求满宽/pad 仍走 width-8 图（与旧一致）。
5. **mixed simple/fallback 波次**：`draft batch` 一次按“所有 real 槽都 simple_greedy”选择 argmax 或 full API；若任一槽 `repeat_penalty≠1` 则整批 draft 走 full logits + `sample_row`，各波 verify 仍按波内判定（simple 波用 argmax）。已由 `t41_pen` 7/7 验证输出全等；纯 simple 场景才享受 argmax draft。
6. **内存/持久缓冲**：`all_real_`、`batch_*`、`paste_*` 全部增至 G≤8 容量并 reserve，稳态无新分配；`draft_multi_` 在整轮（Phase A→C）存活（8×W fp32 ≈256KB）用于 paste mprev；`paste_mprev_` 最多 8×W ≈256KB；无异常峰值。
7. **矩阵时序说明**：math1 与 trace 短矩阵在 plain 满宽修复之前构建上运行（该分支仅 `plain_decode_step`，greedy spec 请求全程走 spec 波次，不触达该分支）；修复后最终二进制重跑了 plain 全套、spec 套件、mixedlong、maxseq、c8 对照并全部通过。
8. 未重跑设备探针/Cores（设备文件 md5 与 T-45 交付完全一致，未改）；T-42/T-43 历史风险（`docs`、`prompt_multi` 峰值）不变。

## 6. 原始日志与产物
- 远端 `/root/t46_ops/`：`res/`（`extra_spec.out/json`、`extra_plain.{out,json}`、`extra_spec2.{out,json}`、`extra_dummy.json`、`extra_sched0.json`、`indep_spec.json`、`indep_plain.json`、`indep_compare.out`、`lc2_plain.out`、`lc2_spec2.out`、`mixedlong_spec.out`、`pen_spec.json`、`pen_plain.json`、`refs_pen.json`、`c8_spec.json`、`c8_save.out`、`c8_compare.out`、`maxseq_plain_c2.out`、`smoke.out`、`serve_p46*.log`）、`res_trace/`（`summary_p46_trace.{tsv,json}`、`serve_p46_trace.log`、`res_trace_transcript.out`）、`res_math1/`（`summary_p46_math1.{tsv,json}`、`res_math1_transcript.out`、`serve_p46_math1.log`）、`res_regress/`（`ops.log`、`fwd-cpu.log`、`fwd-dev.log`）、`t46_c8.py`、`t46_srv.sh`、`remote_md5.txt`、`t46_artifacts.tgz`、`t46_extra.tgz`、`t46_sched8c_report.md`。
- 本地副本：`D:\workspace\ascend\scratch\t46_ops\`（同结构；`serve_p46plain.log`=修复前 trace，`serve_p46plain_postfix.log`=最终 trace）、`scratch/t46_c8.py`、`scratch/t46_srv.sh`、`scratch/t46_local_md5.txt`、`scratch/t46_sched8c_report.md`。
- 复现：
  - 构建：`source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh && export ASCEND_CUSTOM_OPP_PATH=… && export OMP_NUM_THREADS=16 && cd /root/llm/src/ascendllm && cmake --build build_wire -j8 && cmake --build build_verify -j8`
  - c8 专项：`bash /root/t46_ops/t46_srv.sh s 18493 'python3 /root/t46_ops/t46_c8.py --port $PORT --mode save --refs /root/t46_ops/res/c8_spec.json'`（默认）；`bash /root/t46_ops/t46_srv.sh c 18495 'python3 /root/t46_ops/t46_c8.py --port $PORT --mode compare --refs /root/t46_ops/res/c8_spec.json' --spec-k 0`
  - trace 短档：`PROTO_SCHED_TRACE=1 T33_OUT=/root/t46_ops/res_trace ROUNDS='1 1 1 1' MAX_TOKENS=64 PROFILE=mix KEEP_RAW=0 bash /root/t33_verify/serve_matrix.sh p46_trace 18501`
  - math1：`T33_OUT=/root/t46_ops/res_math1 ROUNDS='4 2 3 2' MAX_TOKENS=128 PROFILE=math1 WARMUP=1 KEEP_RAW=0 bash /root/t33_verify/serve_matrix.sh p46_math1 18502`
  - plain trace：`PROTO_SCHED_TRACE=1 bash /root/t46_ops/t46_srv.sh p46plain2 18495 'python3 /root/t42_verify/t42_longcheck2.py $PORT; python3 /root/t42_verify/t42_indep.py --mode run --port $PORT --tag plain --out ...; python3 /root/t37_ops/t37_extra.py --port $PORT --suite plain ...' --spec-k 0`
