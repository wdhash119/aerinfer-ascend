# T-42 Phase 7 最终独立验收报告（worker-final-verifier）

- 时间：2026-12-19 19:20–20:15 GMT+8（independent verifier，不复用 worker 结论，全部自行编译/运行/编写独立脚本）
- 环境：远端 `devixtreme-ssh49`（10.120.6.4:30022 经 `labwrt`；aarch64 openEuler，CANN 9.3.0-beta.2，2× Ascend 310P3，默认 TP=2；`OMP_NUM_THREADS=16`；双自定义 OPP）
- 模型：`/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- 构建/产物：`/root/llm/src/ascendllm/build_verify`（全新目录，未复用 `build_wire`）；所有 NPU 运行经 `flock -w 1200 /tmp/ascendllm_bench.lock`
- 生产代码未做任何修改（`include/src/apps/tools/CMakeLists.txt` md5 验收前后一致）

## 0. 结论

**FAIL**（存在 1 个可稳定复现的阻塞级正确性缺陷：`--spec-k 0/2/3` 的调度器 plain decode padding 会重置仍处于分块预填中的槽，导致长 prompt 贪心输出静默错误；见 §5）。
其余验收项全部通过：源码同步、全新构建 0 error、基础回归、4 组设备探针逐位门、worker 正确性套件（spec/plain/pen/dummy/sched0/spec2/smoke）、性能矩阵两套全部 `ok_all=True` 且 math1 四档 TTFT 达标（c=1 wall_agg 含冷启动首轮 27.51 略低于 28.57，稳态 30.7–32.7 达标）。

阻塞缺陷摘要：
- 位置：`src/runtime/scheduler.cpp:893-908`（`plain_decode_step()` 的 width-8 batch padding，`reset_slot_device(s)` 在 :899）。
- 触发：plain 解码请求 ≥2 个占满打包槽 `0..real_b-1`，同时另一活跃请求（prompt_len>32）仍在槽 `>=real_b` 分块预填；padding 为凑满 batch_width=8 对 `s=real_b..7` 调 `reset_slot_device(s)`，把该预填槽的 GDN/conv/PLE 状态清零并喂入 dummy token 0（QSA KV 未清零，故输出仍“看似合理”但确定性错误）。
- 实测：`--spec-k 0` 下 `[math,chinese,short,long]` c=3/4 并发，长 prompt 输出 md5 `91736b9b4d`（"We need to find initial number of boxes…"），而单发参考 md5 `2151cf29b9`（"Let x be initial…"）；c=2 正常；`--spec-k 2` 同样复现；设 `PROTO_GRAPH_SIZES=1,2` 关闭 width-8 bucket 后全部恢复参考输出（因果确认）；`--spec-k 1` 默认因 `PROTO_PAIR_GRAPH=1` 使 padding 分支关闭而未触发。

## 1. 同步与状态

- 本地 `D:\workspace\ascend\ascendllm` 与远端 `/root/llm/src/ascendllm` 源树 md5 清单（include/src/apps/tools + CMakeLists.txt，共 51 文件）**完全一致**：`scratch/t42_local_md5.txt` vs `scratch/t42_remote_md5.txt`（排序后 diff 为空）。
- 关键 md5（本地=远端=预期）：
  - `include/proto/models/qwen4_device.h` `d910647b3fb9d3e406926c18ff472b3e`
  - `src/models/qwen4_device.cpp` `02696880fe12c8324af64fa1ffa15b80`
  - `include/proto/device/ascend_ops.h` `d74aee06a57e83e0b43471e8700cdf7e`
  - `src/device/ascend_ops.cpp` `065d6032eef60aa35aeca80216ee2207`
  - `src/runtime/scheduler.cpp` `8899d1f164e4fc68ca3321d242c37777`
  - `include/proto/runtime/scheduler.h` `102737975c214524b92d1cb4dc470ca8`
  - `src/runtime/engine.cpp` `d29ee3e46f9983a2cd51f0256bcf0e20`
  - `include/proto/runtime/engine.h` `fba018aaa79876e81c6eb1ae1ab76617`
- 补上传：`t41_sched7c_report.md` → `/root/t41_ops/`（md5 `9de8bc9e5399c807fdafbbc373e3f239`）；`smoke_client.py` → `/root/t33_verify/`（md5 `56a11641c73252febc84eaf91374299e`，已修 `len(chunks)` bug）。远端均已校验 md5。

## 2. 全新构建 `build_verify`

命令（远端）：
`rm -rf build_verify && cmake -S .../ascendllm -B .../build_verify -DCMAKE_BUILD_TYPE=Release && cmake --build build_verify -j8`
- 结果：`cmake` RC=0、`build` RC=0，**0 error**。
- 警告 64 条，均既有代码：`src/device/ascend.cpp` 47（ACL_ERROR_NONE deprecated）、`tools/acl_bench.cpp` 13（deprecated）、`src/runtime/kv_cache.cpp` 2（unused param）、`tools/fwd_test.cpp` 1（format %d size_t）、`src/models/qwen4_device.cpp:5036` 1（unused variable `R`）。
- 产物齐全：`libproto_core.a`、`proto-serve`、`proto-fwd-test`、`proto-ops-test`、`proto-acl-test`、`proto-bench`、`proto-acl-bench`、`proto-check-tensor`、`proto-gguf`、`proto-tok-test`。
- 日志：远端 `/root/t42_build.log`、`/root/t42_build_cmake.log`；本地 `scratch/t42_local_md5.txt`、`scratch/t42_remote_md5.txt`。

## 3. 基础回归（`build_verify`）

| 项 | 结果 | 证据（远端 `/root/t42_verify/`，本地 `scratch/t42_verify/`） |
| --- | --- | --- |
| `proto-ops-test` | `proto-ops-test: ALL OK`（含 scatter_nd_update 2D/3D graph replay、tp2_hccl_aclgraph bitmatch=OK） | 终端输出（未单独落盘，可复跑） |
| `proto-acl-test` | `acl-test: ALL OK` | 终端输出 |
| `proto-fwd-test` device（`PROTO_DEVICE=ascend`） | top1=11751 ` Paris`，step0/step1 `inc-vs-freshfull=0 OK`，generated `' Paris.'`，MTP K=1/2/3 `match=OK` acc **83.3/70.0/58.3%**（与旧参考一致） | `fwd_dev.log` |
| `proto-fwd-test` CPU（`env -u PROTO_DEVICE -u PROTO_ENGINE`） | top1=11751 ` Paris`，step0/step1 `inc-vs-freshfull=0 OK`，generated `' Paris Paris'`（既有 CPU 参考行为），MTP K=1/2/3 `match=OK` acc 71.4/58.3/44.4% | `fwd_cpu.log`（与 t41 参考一致） |

## 4. 设备探针重编译（链接 `build_verify/libproto_core.a`）与逐位门

4 个探针源码未改，链接库从 `build_wire` 改为 `build_verify`，重新编译（`-O3 -std=c++20`，日志 `compile_t3x_ops.log`，CC_RC=0）：
`t34_core1_probe` md5 `a2344bb3edd6abfe9ccc45e725e4585c`、`t35_core2_probe` `d0801057172c6912f6d7a28fe2649910`、`t36_core3_probe` `5a00921d0f7b01430a7228987fde1286`、`t40_dev_probe` `935a3fae76cf08858f66452ea0b50286`。

| 探针/模式 | 结果 | 关键输出 |
| --- | --- | --- |
| t34 `correct` | **fail=0**，28 PASS，11 处 `bitwise=1` | G=1 S=2/4/8/16/32 logits/multi maxabs=0 bitwise=1；G=8 S=1 batch bitwise=1；max batch/边界拒绝 PASS（`duplicate slot rejected`、`non-consecutive positions rejected`、`rows > 32 rejected`） |
| t35 `all`（`PROTO_GRAPH_SIZES=2,8 PROTO_PAIR_GRAPH=1`） | **fail=0**，35 PASS，无 FAIL | pair-4 graph captured `5000 device op launches`；VERIFY G=1/2/3/4 logits & multi maxabs=0 bitwise=1；动态槽组合 bitwise=1；ROLLBACK keep=[1,2,1,2]/all-keep1 G=1/3/4 bitwise=1；`[OLD] step_batch B=8` bitwise=1；`verify_pairs_step G=4 median=82.87ms` |
| t36 `correct` | **fail=0**，21 PASS | A2 动态槽 batch bitwise=1；A4 head_logits G=4 vs batch maxabs=0 bitwise=1 both_halves=1；A3 kv-only warm KV bitwise 等；A5 mtp_reset_slot 仅清目标槽 |
| t40 `correct`（eager 默认 env） | **fail=0**，34 PASS | verify_argmax G=1/2/3/4 + 动态槽、连续调用状态、多槽一致；verify_argmax+rollback_verify_keep vs fresh bitwise；mtp_argmax G=1/2/4 与 full bitwise、KV state identical、pre-sized overwrite exact、非法入参拒绝 |
| t40 `correct`（`PROTO_GRAPH_SIZES=2,8 PROTO_PAIR_GRAPH=1`） | **fail=0**，34 PASS | pair-4 捕获 5000 op launches，全部同上 |

日志：`t34_correct.log`、`t35_all_pair28.log`、`t36_correct.log`、`t40_correct_eager.log`、`t40_correct_pair28.log`。
未跑项（如实说明）：t35 的 `PROTO_GRAPH_SIZES=1,8` plain 模式全套（非必需；pair env 与 eager 覆盖已足够，属未测边界）。

## 5. Scheduler 正确性（`build_verify/proto-serve`，脚本复制为 `/root/t42_verify/t42_srv.sh`，B 指向 build_verify）

### 5.1 Worker 套件复跑（复用脚本、全新参考生成）

| 项 | 结果 | 证据 |
| --- | --- | --- |
| 默认 env `t37_extra --suite spec` | **17/17 PASS**；独立计算的 refs（math1/math2/capital/long）与冻结 `/root/t41_ops/refs_spec.json` **4/4 文本全等**；`sched trace` 0 条（trace off） | `res/extra_spec.json`、`refs_spec_t42.json`、`spec_suite.out` |
| `--spec-k 0 --suite plain` | **10/10 PASS** | `res/extra_plain.json`、`plain_suite.out` |
| `t41_pen.py`（spec save / `--spec-k 0` compare） | **7/7 PASS**（repeat_penalty 1.1/1.2、top_k/top_p+temp0 全等） | `res/pen_spec.json`、`res/pen_plain.json`、`pen_save.out`、`pen_cmp.out` |
| `--spec-k 2 --suite spec2` | **4/4 PASS** | `res/extra_spec2.json`、`spec2_suite.out` |
| `PROTO_DUMMY_CAP=8 --suite dummy` | **3/3 PASS** | `res/extra_dummy.json`、`dummy_suite.out` |
| `PROTO_SCHED=0 --spec-k 1 --suite sched0` | **7/7 PASS** | `res/extra_sched0.json`、`sched0k1.out` |
| `PROTO_SCHED=0 --spec-k 3 --suite sched0` | **7/7 PASS** | `res/extra_sched0k3.json`、`sched0k3.out` |
| `one_smoke.sh`（修复后 smoke_client） | **9 PASS + 1 SOFT + 0 FAIL**（stop 参数 SOFT 为既有不支持项）；concurrent8 wall 12.57s agg 59.4 tok/s；abort_recovery PASS | `smoke.out` |

### 5.2 独立补充脚本 `t42_indep.py`（自写 HTTP/SSE 客户端，不与 worker 共用参考）

测试矩阵：4 prompt（math `3x+7=22, x=` / 中文 `请用一句话解释什么是量子计算：` / 短 `Hello` / 长中文 100-token prompt）× c=1/2/4/8 贪心 64 token；max_tokens=1/2（c=1、c=4）；长输出 192；同 server 连续 3 轮 c=4 轮换 prompt 顺序（槽复用无泄漏，48 token）；非贪心 t=0.7 c=4（200 token）；贪心+非贪心混合 c=4；Anthropic SSE；abort（读 2 chunk 后 RST）+ health + 后续请求。
- 分别在默认 spec server 与 `--spec-k 0` plain server 运行，逐字符比较，共 32 项检查。
- 结果：**25 PASS / 7 FAIL**。FAIL 全部且仅来自 plain server 在 c=4/c=8 并发时长 prompt 输出不同：`cmp_wave64_c4`、`cmp_wave64_c8`、`cmp_tiny_mt2_c4`、`cmp_long192_c4`、`cmp_round1/2/3_c4`。
- 其它：spec 与 plain 单发 4 prompt（64/48 token）全部逐字符全等；spec 自身 c=2/4/8 波次与单发参考全等（`wave64_c*_eq_ref` PASS）；plain 单发 long 与 spec 单发 long 全等；plain c=4/c=8 仅长 prompt 项偏离自身单发参考；tiny max_tokens=1/2（c=1 与 c=4 短 prompt）除长项外全等；非贪心/混合/Anthropic SSE（`message_stop=True`，答案含 x=5，120 字）/abort（health 200→followup 与参考全等）全部 PASS。
- 数据：`indep_spec.json`、`indep_plain.json`、`indep_compare.out`、`indep_spec.out`、`indep_plain.out`。

### 5.3 阻塞缺陷独立定位与确认（`--spec-k 0/2/3` plain padding 重置在途预填槽）

1. 现象（`t42_longcheck2.py`，plain `--spec-k 0`，48 token 贪心）：
   - 单发 long 参考 md5 `2151cf29b9`，len 134（`Let x be initial. x - 3 + 5 = 12 → x = 10...`）。
   - c=3 `[math,chinese,long]`、c=4 `[math,chinese,short,long]` 等：long 输出 md5 `91736b9b4d`，len 130（`We need to find initial number of boxes...`），**match_ref=False**（三轮重复完全一致 → 确定性错误，非随机）。
   - c=2 `[math,long]`、`[long,math]`：match_ref=True（未触发）。
   - `--spec-k 2`：同样 c=3/c=4 全部 md5 `91736b9b4d`（scheduler 提示 "spec_k=2 is not used … running plain batched decode"）。
   - 默认 `--spec-k 1`：spec 套件与 `t42_indep` 中 c=4/c=8 长 prompt 全部与单发及 plain 单发一致（不触发）。
2. trace 证据（`PROTO_SCHED_TRACE=1`，`res/serve_t42_lc_plain.log` 行 294–307）：
   - admit req11 slot0(len31) / req12 slot1(len23) / req13 slot2(len29) / req14 slot3(len100)；
   - prefill 轮依次完成 slot0..2 并推进 req14 chunk1（pos 0/32/64/96）；
   - 穿插 `sched trace: plain B=3 pad=8 slots=[0,1,2,3,4,5,6,7]`（行 302/304/306），随后 `plain B=4 pad=8 …`。
3. 因果确认：同一 plain server 加 `PROTO_GRAPH_SIZES=1,2`（关闭 width-8 batch bucket → `batch_width=0`，padding 条件 `batch_width > 0` 不成立）后，`t42_longcheck2.py` 所有 c=2/3/4 用例 long 全部恢复参考 md5 `2151cf29b9`，**match_ref=True**（`longcheck2_plain_nograph.out`，日志 `res/serve_t42_lc2_plain_nograph.log` 显示 `PROTO_GRAPH_SIZES='1,2' -> buckets 1 2` 且无 `batch_graph=8`）。
4. 根因代码：`src/runtime/scheduler.cpp` `plain_decode_step()`，行 893–908：
   - 894–896：当 `batch_width>0 && !pair_graph_ && real_b<batch_width && real_b>=2 && active_slots_packed_arrays(slots)` 时，为凑满宽 8 图把 dummy 槽 `s=real_b..batch_width-1` 追加进 batch；
   - 899：`reset_slot_device(s)`（`ex.slot_reset(s)` + `mtp_reset_slot(s)` + 清 dummy 标记）**无差别作用于所有尾部槽**；
   - 该分支未检查槽 `s` 是否被仍未完成 prefill 的活跃请求占用（`process_spec_waves` 的 dummy 选取用 `busy[]` 排除了所有活跃槽，而 plain padding 没有）。用例中 slot3 的 long 请求正处 prefill 中途（已 prefill 32/100）→ 被清零 GDN/conv/PLE 并被喂 dummy token 0@pos0，之后以 pos 32/64/96 继续预填 → logits 被污染且输出确定性错误。
   - 触发面：`--spec-k 0`、`--spec-k 2`、`--spec-k 3`（默认 `PROTO_SCHED=1` 的 scheduler plain 路径，engine 默认会给 plain 模式设 `PROTO_GRAPH_SIZES=1,8`，`batch_width=8`）；默认 `--spec-k 1` 因引擎自动设 `PROTO_PAIR_GRAPH=1` 使 `!pair_graph_` 为假而不触发；显式 `PROTO_PAIR_GRAPH=0` + 默认 bucket 8 的 spec 模式、以及含非贪心（plain）解码的混合并发也可能受影响（`t42_mixedlong.py` 在默认 spec_k=1 下 4 组场景全部 match_ref=True，未复现，因为 pair_graph_=1 关闭 padding）。
   - 建议修复方向（本轮不改生产代码）：padding 选槽时排除所有活跃请求占用槽（与 `process_spec_waves` 的 `busy[]` 一致），或仅在目标槽不属于任何 active request 时才作为 dummy；并把不可 padding 的情形直接走非 padding/eager 路径。

### 5.4 其它独立验证中的边界发现（非阻塞，供记录）

- max_seq 边界：`PROTO_DEVICE_MAX_SEQ=48`（scheduler 与 device 均读取），plain `--spec-k 0` c=2 [math(max_tokens=64), "Hi"(4)]：短请求正常 200/length；长请求在第 23 字符后 SSE 中断（HTTP 200、无 `[DONE]`、日志 `[ERROR] scheduler: step error: DeviceQwen4Executor: sequence exceeds max_seq_len` + `openai sse worker error`），`fail_all` 会同时失败当时所有活跃/排队请求。同条件下 spec `--spec-k 1` c=1 走 `spec_pos + 1 >= max_seq_` 守卫，干净返回 `finish_reason=length` 21 字符（正常）。`process_plain_row`/`plain_decode_step` 缺少与 spec 相同的 `max_seq_` 长度守卫（且 prompt_len > max_seq 也只在设备层抛错并 fail_all）。
- 模型输出中的 U+FFFD：若干 prompt（长中文、数学 prompt 非贪心）输出含 `\ufffd`（如 `x = 15 \ufffd\ufffd 3`），在 spec/plain、贪心/非贪心、单发/并发下完全一致，属 tokenizer 解码既有行为，非调度问题（独立脚本已不将其作为失败条件）。
- 本地 `smoke_client.py` 修复后 abort 项由 `[FAIL]` 转为 `[PASS]`（`aborted_after=2_chunks … health_after=1ms … answer_ok=True`）。

## 6. 性能复测（`build_verify`，无 trace，`ROUNDS="4 2 3 2" MAX_TOKENS=128`）

### 6.1 math1-only（公平同 token 口径）
命令：`T33_OUT=/root/t42_verify/res_math1 ROUNDS='4 2 3 2' MAX_TOKENS=128 PROFILE=math1 PROTO_BIN_DIR=.../build_verify KEEP_RAW=0 bash /root/t33_verify/serve_matrix.sh t42_math1 18601`
全部 `ok_all=True`，serve log 0 ERROR。

| c | rounds | reqs | ok_all | TTFT_med(ms) | TTFT_p90 | TPOT_med | decode_agg | wall_agg | 目标 wall ≥ | 目标 TTFT ≤ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | True | **211.98** | 1691.67 | 30.52 | 32.47 | **27.51**（含冷启动轮 19.62；稳态轮 2–4 = 32.69/30.67/31.99） | 28.57 | 545 |
| 2 | 2 | 4 | True | **294.14** | 390.09 | 48.33 | 20.69 | **39.78** | 38.12 | 873 |
| 4 | 3 | 12 | True | **494.52** | 780.21 | 45.73 | 21.90 | **81.27** | 74.08 | 1062 |
| 8 | 2 | 16 | True | **869.11** | 1431.65 | 91.35 | 10.99 | **82.01** | 34.68 | 1215 |

- TTFT 中位四档全部优于目标（211.98/294.14/494.52/869.11 ≤ 545/873/1062/1215）。
- wall_agg c=2/4/8 达标（+4.4%/+9.7%/+136%）。c=1 汇总 27.51 略低于 28.57（-3.7%），原因是 4 轮中首轮 `cold=True`（TTFT 2322ms；稳态第 2–4 轮 aggregate 30.67–32.69 tok/s 均 >28.57）；与 T-41 声称 28.65 的差异来自首轮冷启动计时波动（T-41 TTFT p90 1549.9，本次 1691.7）。avg decode_agg×c: 32.5/41.4/87.6/87.9。
- 对比 T-41：TTFT 中位 212/294/495/869 vs 193/291/483/878；wall 27.51（冷启动含）/39.78/81.27/82.01 vs 28.65/41.46/81.20/83.98 —— 同量级机器波动。

### 6.2 mix
命令同上，`PROFILE=mix`，`T33_OUT=/root/t42_verify/res_mix`。全部 `ok_all=True`，0 ERROR。

| c | rounds | reqs | ok_all | TTFT_med | TTFT_p90 | TPOT_med | decode_agg | wall_agg | total_chunks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | True | 203.68 | 1690.90 | 30.64 | 32.32 | 27.41（首轮 cold 19.70，稳态 31.2–32.1） | 508 |
| 2 | 2 | 4 | True | 290.53 | 386.40 | 50.42 | 20.84 | 33.44 | 378（math2 提前 EOS） |
| 4 | 3 | 12 | True | 484.09 | 755.14 | 55.38 | 18.17 | 57.36 | 1218 |
| 8 | 2 | 16 | True | 860.46 | 1415.72 | 107.92 | 9.86 | 61.40 | 1494 |

- 对比 T-41 mix（TTFT 196.7/301.9/467.1/856.4；wall 28.81/28.81/56.52/60.85）：本次 203.7/290.5/484.1/860.5、27.41/33.44/57.36/61.40，波动正常，均 `ok_all=True`。
- 日志/汇总（远端 `/root/t42_verify/res_math1|res_mix/`，本地 `scratch/t42_verify/res_math1|res_mix/`）：`summary_t42_*.{tsv,json}`、`rounds_t42_*.jsonl`、`serve_t42_*.log`、`matrix_t42_*.out`。

### 6.3 Trace 运行（`PROTO_SCHED_TRACE=1`，c=4，MAX_TOKENS=48，mix；`res_trace/`）

- prefill：4 请求同一迭代完成 prefill（T=27/29/31；首块冷启动 835ms，中位 187.5ms）；随后 `warm batch slots=[0,1,2,3] maxP=31 cells=114 batches=30 Gmax=4 ms=105`；`dummy_resets=3`。
- 波次 27 个：**simple=1 27/27**；接受 **90/101 = 89.1%**；分项中位：
  - real=4（n=24）：draft 12ms、verify 85ms、rb 0ms、paste 3ms、total **101ms**（T-41 报告 99–100ms，同量级）；
  - real=2（n=2）：draft 10、verify 85.5、rb 0、paste 2、total 101.5；
  - real=1（n=1，fast 路径）：draft 11、verify 82、rb 0、paste 0、total 97。
- 汇总：`trace_summary.txt`、`serve_t42_trace.log`、`matrix_trace.out`。

### 6.4 npu-smi / 残留

- trace 运行期间每 4s 采样（`npu_samples.txt`）：proto-serve 进程设备内存峰值约 **13.4 GB / chip（15.2 GB used / 44.3 GB 总容量含系统占用）**，无异常增长。
- 全部测试结束后 `npu-smi info`：`No running processes found in NPU 0`；`ps -ef | grep proto-` 无残留；所有 serve/探针均正常 TERM 退出或随 matrix 清理退出。

### 6.5 TP=1 单卡冒烟（可选，已跑）

`PROTO_TP=1` 默认 spec env，`t42_tp1_smoke.py`：健康 200；c=2 贪心（math/capital 32 token）两路均 200/done/非空；非贪心 t=0.7 200/done。serve 日志 `Tp2Context: single-chip TP=1 ready (device 0)`、`ready tp=1 … batch_graph=8 pair_graph=1`、`engine ready … tp=1`。证据：`tp1_smoke.out`、`res/serve_t42_tp1.log`。仅正确性冒烟，未做 TP=1 性能。

## 7. 代码审计（只读；按严重度）

### 7.1 阻塞

1. **plain 解码 padding 重置在途预填槽** — `src/runtime/scheduler.cpp:893-908`（`plain_decode_step()`，`reset_slot_device(s)` 在 :899）。严重度：高（静默错误输出，确定性）。证据见 §5.3（trace、nograph 恢复、spec-k2 复现）。影响默认 plain 调度配置 `--spec-k 0/2/3`。
2. **（同源但较轻）plain 路径缺 `max_seq_` 守卫** — `src/runtime/scheduler.cpp` `plain_decode_step()`/`process_plain_row()`（约 835–930）未像 spec 路径（:472、:961）在 `pos+1>=max_seq_` 时 `mark_length`，导致 plain 请求达 max_seq 时设备抛错 → `thread_main` catch → `fail_all` 同时失败所有 active/pending 请求，客户端 SSE 中断且无 `finish_reason=length`。已用 `PROTO_DEVICE_MAX_SEQ=48` 复现（§5.4）。严重度：中（需 prompt+max_tokens>4096；应为边界保护而非崩溃）。建议列为同一轮修复一并处理。

### 7.2 非阻塞/建议

3. `src/models/qwen4_device.cpp:5036` 未使用变量 `R` 警告（编译器唯一来自新代码的 warning，仅 1 条）。
4. `src/device/ascend_ops.cpp:347-375` `NdView`/`make_view_tensor` 只校验指针/维度/步长数量，不校验 `offset` 越界、广播兼容或 dtype；内部调用方自洽且 `proto-ops-test`/探针通过，但作为公共头接口一致 `include/proto/device/ascend_ops.h:143-165` 可加断言。
5. `src/models/qwen4_device.cpp:5183-5294` `run_rows()` out_flat 不零填依赖 TP 双 rank 的 `[vocab_off, vocab_off+vocab_l)` 恰好无缝覆盖 `vocab_total`（TP=2 124160+124160=248320，TP=1 248320）；当前成立且单/双卡探针 bitwise 通过，但后续若改 vocab 切分需加覆盖断言。
6. `src/runtime/scheduler.cpp` `warm_ready_specs()` 以 `maxP=max(prompt_len)` 循环并对 `prompt_len` 最长的请求分配 `prompt_multi[P*W]`（W=8192，P=4096 时每请求 128 MiB）；c=8 全 4096 prompt 瞬时约 1 GiB 主机内存，当前主机/显存无压力，属残余规模风险。
7. 接受/回滚状态机（`run_spec_wave`、`spec_single_fast_path`、`rollback_verify_keep`）与 `Sampler` simple-greedy 判据（`sampling.cpp:20-28`：temp<=0 时 repeat_penalty 后直接 `max_element`，top_k/top_p 不生效）经核对语义一致；`host_logits_argmax` 严格 `>` 升序遍历（rank0→rank1、词表内升序）与 `std::max_element` 首个最大值 tie-break 一致。
8. `verify_pairs_step(_argmax)`/`rollback_verify_keep` 输入校验、重复槽拒绝、positions 连续、`last_verify_*` 状态与 host `slot_seq_ids` 回滚均正确；pair 图捕获在快照/恢复包围下用当次合法 staging 完成，dynamic slot 通过 staged idx 生效（t35 动态槽 bitwise）。t40 argmax 路径的 tie/半词表排序经探针与独立比较一致。
9. `process_spec_waves` dummy 选槽显式 `busy[]` 排除活跃槽且 `used_dummy[]` 去重、`dummy_cap=1024` 复位，正确；仅 `plain_decode_step` 的 padding 分支漏了 `busy[]` 检查（缺陷 1）。
10. `engine.cpp:119-160` 默认 graph bucket 逻辑（spec_k=1 → `2,8`+`PROTO_PAIR_GRAPH=1`；plain → `1,8`+`PROTO_PAIR_GRAPH=0`）与 scheduler `parse_batch_bucket` 一致；显式 env 覆盖保留告警。
11. 未测/文档边界：`docs/BASELINE.md` 未见本次 T-42 残差（plain padding/max_seq）与 Phase 7c trace 说明更新记录；spec_k≠1 时 `PROTO_PAIR_GRAPH=1` 会关闭 plain batch graph（engine.cpp:155-159）且有告警；NaN/Inf logits 病态输入未测；T=2 legacy Engine 路径在本次仅经 `PROTO_SCHED=0` 套件（全部 PASS）覆盖，未额外跑 CPU/device legacy fwd（fwd_test 默认即 device-executor）。

## 8. 最终修改文件 md5 清单（验收未改生产代码）

生产源码（验收前=验收后，与 §1 预期一致）：见 §1 列表；51 文件清单 `scratch/t42_local_md5.txt` == `scratch/t42_remote_md5.txt`。

本轮仅新增/上传验收脚本与产物：
- 本地 `scratch/t42_verify/`：`t42_srv.sh` `5f1e546897a8ba26747b72f674f9c946`；`t37_extra.py` `826a2237210d42905f31a5983a687f6d`；`t41_pen.py` `a130a17ea762a15bffcb6f8ceb08a133`；`t42_indep.py` `e8bd4084c58659f3ebfa6a25f36403a9`；`t42_longcheck.py` `e6396c2ba161981d4edb55431de16bb1`；`t42_longcheck2.py` `abf9ca6ee8ee5e3f772ba13991d7a711`；`t42_mixedlong.py` `cac4ba54805b215992f22726a2c49b38`；`t42_tp1_smoke.py` `e979d932da6e2bb39062fbf98799c495`；`t42_maxseq.py` `9c2c1a98ab1c7afa1b435cf2942d1659`；`smoke_client.py` `56a11641c73252febc84eaf91374299e`（=远端 `/root/t33_verify/`）；`t41_sched7c_report.md` `9de8bc9e5399c807fdafbbc373e3f239`（=远端 `/root/t41_ops/`）。
- 远端新增：`/root/llm/src/ascendllm/build_verify/`（构建目录，允许）、`/root/t42_verify/`（脚本、日志、`res/`、`res_math1/`、`res_mix/`、`res_trace/`）、`/root/t42_build*.log`。未删除/覆盖既有目录；探针二进制在各自 `/root/t3x_ops/` 原地重编译为链接 `build_verify` 的版本（原名未改）。
- 本地报告：`D:\workspace\ascend\scratch\t42_final_verify_report.md`。

## 9. 远端清理与 SSH 状况（如实记录）

- 19:20–20:10 期间 SSH 稳定；全部构建/回归/探针/套件/矩阵/trace/TP1/maxseq 测试完成。收尾确认：`npu-smi info` = `No running processes found in NPU 0`；`ps` 无 `proto-serve`/探针残留；`/tmp/ascendllm_bench.lock` 无占用进程。
- 20:11 起经 `labwrt` 连接 `10.120.6.4:30022` 再次 `Connection refused`（与 T-41 §9 的跳板/宿主间歇现象一致，非测试进程残留导致）。因此：
  - 已成功下载到本地 `scratch/t42_verify/` 的关键产物：`fwd_cpu/dev.log`、`t34_correct.log`、`t35_all_pair28.log`、`t36_correct.log`、`t40_correct_eager/pair28.log`、`spec_suite.out`、`plain_suite.out`、`pen_save/pen_cmp.out`、`dummy_suite.out`、`spec2_suite.out`、`sched0k1.out`、`sched0k3.out`、`indep_spec/plain.json`、`res_math1/{summary,rounds,serve,matrix}`、`res_mix/{summary,rounds}`、`res_trace/{summary,serve}`、`trace_summary.txt`、`npu_samples.txt`。
  - 未及下载的少量 transcript `.out`（`smoke.out`、`indep_compare/indep_spec/plain.out`、`longcheck*`、`mixedlong`、`tp1_smoke`、`maxseq_*`、`matrix_mix.out` 等）已完整保存在远端 `/root/t42_verify/`，其关键结果已在 §5/§6 逐条摘录；SSH 恢复后可直接 `remote_ssh.py download` 补齐。
  - 报告上传：生成本报告后尝试上传远端 `/root/t42_verify/t42_final_verify_report.md`；如仍拒绝连接，恢复后执行一次 upload 并复核 md5（本报告即为权威版本）。
