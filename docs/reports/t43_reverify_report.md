# T-43 Phase 7c-fix 第二轮独立复验报告（worker-final-verifier）

- 时间：2026-12-19 20:47–21:20 GMT+8（独立复验，使用自写/既有验证脚本，fresh 重编 `build_verify`，不复用 worker 结论）
- 环境：远端 `devixtreme-ssh49`（10.120.6.4:30022 经 `labwrt`，2× Ascend 310P3，TP=2，CANN 9.3.0-beta.2，`OMP_NUM_THREADS=16`，双自定义 OPP）；NPU 运行均经 `flock -w 1200 /tmp/ascendllm_bench.lock`
- 模型：`/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- 生产代码未改动；只读审计 `src/runtime/scheduler.cpp`（`1ec569d4bb73daf5f03268340dc29c75`）修复
- 构建：`/root/llm/src/ascendllm/build_verify`（删除 `scheduler.cpp.o` 后强制重编并全量重链）
- 说明：本轮自建远端目录 `/root/t43_verify/`（脚本、日志、`res*/`）；未修改 T-42 报告内容。

## 0. 结论

**PASS**。T-42 报告 §5.3 / §5.4 的两个阻塞/边界缺陷均已由 T-43 的 `scheduler.cpp` 修复并经独立复验确认：
1. `--spec-k 0/2` plain decoding padding 误重置在途预填槽：T-42 的 `t42_longcheck2` 6/6 用例恢复参考 md5 `2151cf29b9`（`match_ref=True`）；`t42_indep` spec vs plain **32/32 PASS**（原 25 PASS/7 FAIL）；`plain_decode_step` trace 在尾槽 busy 时输出 `plain B=3 slots=[0,1,2]`（无 `pad=8`），仅有空闲尾槽时才 `pad=8`。
2. plain `max_seq_` 守卫与超长 prompt admission：`PROTO_DEVICE_MAX_SEQ=48` 下 plain c=2 长/短请求均 200/done/length、0 ERROR/0 `fail_all`；100-token 超长 prompt ×2 与正常请求 c=4 并发时超长请求空 `length`（text=""）、正常请求与参考一致、仅 2 条 WARN、健康检查与后续请求正常。
3. 回归与性能：旧基础回归、spec/plain/spec2/dummy/sched0、bare longcheck、mixedlong、smoke（9 PASS + 1 SOFT + 0 FAIL）全部通过；math1 `WARMUP=1 ROUNDS="4 2 3 2" MAX_TOKENS=128` 全部 `ok_all=True`，TTFT 中位与 wall_agg 四档全部达标；mix 短档 `1 1 1 1`×64 无回归；`npu-smi` 收尾空载无残留。
4. 修复代码只读审计未发现阻塞级新问题（详见 §4）。

## 1. 同步核对与构建

### 1.1 源树 md5
- 本地 `D:\workspace\ascend\ascendllm` ↔ 远端 `/root/llm/src/ascendllm`：`find include src apps tools -type f` + `CMakeLists.txt` 共 **51 文件**，md5 清单逐行一致（`scratch/t43_local_md5.txt` == `scratch/t43_remote_md5.txt`，`diff` 为空）。
- 唯一变化：`src/runtime/scheduler.cpp` = `1ec569d4bb73daf5f03268340dc29c75`（T-42 为 `8899d1f1…`）。
- 其余关键文件与 T-42 完全相同：
  - `include/proto/runtime/scheduler.h` `102737975c214524b92d1cb4dc470ca8`
  - `src/models/qwen4_device.cpp` `02696880fe12c8324af64fa1ffa15b80` / `include/proto/models/qwen4_device.h` `d910647b3fb9d3e406926c18ff472b3e`
  - `src/device/ascend_ops.cpp` `065d6032eef60aa35aeca80216ee2207` / `include/proto/device/ascend_ops.h` `d74aee06a57e83e0b43471e8700cdf7e`
  - `src/runtime/engine.cpp` `d29ee3e46f9983a2cd51f0256bcf0e20` / `include/proto/runtime/engine.h` `fba018aaa79876e81c6eb1ae1ab76617`

### 1.2 构建（fresh 重编）
命令：`rm -f $(find build_verify -name scheduler.cpp.o); cmake --build build_verify -j8`
- 结果：`REBUILD_RC=0`，**0 error / 0 warning**（日志 `/root/t43_verify/build_verify_rebuild.log`：`Building CXX object CMakeFiles/proto_core.dir/src/runtime/scheduler.cpp.o` → `libproto_core.a` → 全目标重新链接）。
- 产物：`build_verify/proto-serve` `bafd4988de4de22917814fa776182440`（1,859,992 B，20:48:38）；`libproto_core.a` `b10e3532ac2b557963f69170cfb16b71`；`proto-ops-test`/`proto-fwd-test`/`proto-acl-test`/`proto-bench` 均重新链接。新二进制随后跑完全部测试（proto-serve 启动/推理正常）。
- 另：`/root/t42_verify/` 下 T-42 脚本完整保留且远端 md5 与本地一致（`t42_indep.py e8bd4084…`、`t42_longcheck2.py abf9ca6e…`、`t42_maxseq.py 9c2c1a98…`、`t42_mixedlong.py cac4ba54…`、`t42_longcheck.py e6396c2b…`、`t37_extra.py 826a2237…`、`t42_srv.sh 5f1e5468…`；`/root/t33_verify/smoke_client.py 56a11641…`）。

## 2. 回归与 T-42 失败用例复验（全部 fresh `build_verify`）

### 2.1 旧基础回归（设备/ops 未改，文件 md5 已核对未变）
| 项 | 结果 | 证据（远端 `/root/t43_verify/`，本地 `scratch/t43_verify/`） |
| --- | --- | --- |
| `proto-ops-test` | `proto-ops-test: ALL OK` | `old_ops.log` |
| `proto-fwd-test` device | top-1=11751 ` Paris`，`generated ' Paris.'`，step0/step1 `inc-vs-freshfull=0 OK`，MTP K=1/2/3 `match=OK` acc **83.3/70.0/58.3%** | `old_fwd_dev.log` |
| `proto-fwd-test` CPU | top-1 ` Paris`，`generated ' Paris Paris'`，`inc-vs-freshfull=0 OK`，MTP K=1/2/3 match=OK 71.4/58.3/44.4% | `old_fwd_cpu.log` |

设备探针（t34/t35/t36/t40）未重跑：`qwen4_device.*`、`ascend_ops.*` 等 md5 与 T-42 验收版逐字节一致（§1.1）。

### 2.2 §5.3 阻塞缺陷复验（`t42_longcheck2.py`，fresh proto-serve）
| 服务 | 结果 | 证据 |
| --- | --- | --- |
| `--spec-k 0`（`PROTO_SCHED_TRACE=1`） | REF 单发 long md5 `2151cf29b9` len 134；c4_A/B/C、c3、c2×2 **6/6 match_ref=True**（均 `2151cf29b9`/len134） | `lc2_plain.out`、`res/serve_r43_lc2_plain.log` |
| `--spec-k 2` | 同上 **6/6 match_ref=True** `2151cf29b9` | `lc2_k2.out`、`res/serve_r43_lc2_k2.log` |
| Trace 因果证据 | slot3（long，prompt_len=100）预填中途穿插 `plain B=3 slots=[0,1,2]`（**无 `pad=8`**），31 条非 pad；`pad=8` 仅出现在尾槽空闲阶段（263 条）；0 ERROR | `res/serve_r43_lc2_plain.log`（行 69/74/76/78/125–127/136/138/140/186–188 等） |

### 2.3 §5.2 独立补充矩阵（`t42_indep.py`，自写 HTTP/SSE 客户端）
默认 spec 服务（`run --tag spec`）+ `--spec-k 0` 服务（`run --tag plain`）+ `--mode compare`：
- **32 项检查 32 PASS / 0 FAIL**（T-42 为 25 PASS / 7 FAIL），`CMP_RC=0`。
- 原 7 个 FAIL 全部转为 PASS：`cmp_wave64_c4`、`cmp_wave64_c8`、`cmp_tiny_mt2_c4`、`cmp_long192_c4`（lens 352/352）、`cmp_round1/2/3_c4`；另 `wave64_c4_eq_ref`/`wave64_c8_eq_ref`/`round*_eq_ref48` 全 PASS。
- 覆盖：4 prompt（math/中文/短/100-token 长）× c=1/2/4/8 贪心 64、max_tokens=1/2（c=1/c=4）、192 长输出、3 轮 c=4 轮换顺序槽复用、非贪心 0.7 c=4（status 200/done/非空/无乱码除既有 FFFD 工件）、贪心+非贪心混合 c=4、Anthropic SSE（`message_stop=True`，x=5）、abort 2 chunk 后 health 200 且后续请求与参考全等。
- 证据：`indep_spec.out`、`indep_plain.out`、`indep_compare.out`、`res/indep_spec.json`、`res/indep_plain.json`（已下载至本地 `scratch/t43_verify/`）。

### 2.4 §5.4 max_seq 与新增超长 prompt 边界
| 用例 | 结果 | 证据 |
| --- | --- | --- |
| `PROTO_DEVICE_MAX_SEQ=48`，`--spec-k 0`，`t42_maxseq.py plain_c2`（math max_tokens=64 + "Hi" 4 并发） | long：`status=200 done=True finish=length len=21 text='3x + 7 = 22 → 3x = 15' err=None`；short：`200/done/length len=18 'The user just said'`；serve 日志 `ERROR/exceeds max_seq` 计数 **0**（不再 `fail_all`） | `maxseq_plain.out`、`res/serve_r43_maxseq.log` |
| 自写 `t43_overmax_indep.py`（`PROTO_DEVICE_MAX_SEQ=48`，`--spec-k 0`）：2× 100-token 超长 prompt（max_tokens=8）+ math（8）+ "Hi"（4）c=4 并发 | 单发 ref math8 text=`'3x + 7 = 2'`；**over1/over2：200/done/length/len=0/text=''/err=None**；math 文本与 ref 全等；hi 200/done len=18；health=200；followup 200/done；日志仅 `[WARN] scheduler: req=4|5 prompt_len=100 exceeds max_seq=48; finishing with length (empty)` 两条，**0 ERROR / 0 fail_all / 0 设备异常** | `overmax_plain.out`、`res/serve_r43_overmax.log` |
| `t42_longcheck.py`（裸，默认 env，无 trace） | single long ×2、c2 long×2、c4×3、c8 全部 `status=200 done=True len=134 md5=2151cf29b9` | `lc_bare.out` |
| `t42_mixedlong.py`（默认 env） | 4/4（r1/r2 × long_first/long_last）`md5=2151cf29b9 len=134 match_ref=True` | `mixedlong.out` |
| `one_smoke.sh`（fresh serve，已修 smoke_client） | **9 PASS + 1 SOFT + 0 FAIL, rc=0**；concurrent8 wall=13.006s agg=57.4 tok/s ok=8/8；abort `aborted_after=2_chunks health_after=1ms followup answer_ok=True`；SOFT=`stop_param`（既有不支持） | `smoke.out` |

### 2.5 `t37_extra` worker 套件复跑（refs 重新生成并核对）
`--refs-save /root/t43_verify/refs_spec_t43.json` 与 T-41 冻结 `/root/t41_ops/refs_spec.json` **4/4 文本全等**（math1/math2/capital/long）；其余套件用该 refs `--refs-load`：
| 套件 | 结果 | 证据 |
| --- | --- | --- |
| spec（默认 env） | **17/17 PASS** | `spec_suite.out`、`refs_spec_t43.json`、`res/extra_spec.json` |
| plain（`--spec-k 0`） | **10/10 PASS** | `plain_suite.out`、`res/extra_plain.json` |
| spec2（`--spec-k 2`） | **4/4 PASS** | `spec2_suite.out`、`res/extra_spec2.json` |
| dummy（`PROTO_DUMMY_CAP=8`） | **3/3 PASS** | `dummy_suite.out`、`res/extra_dummy.json` |
| sched0（`PROTO_SCHED=0 --spec-k 1`） | **7/7 PASS** | `sched0_suite.out`、`res/extra_sched0.json` |

## 3. 性能复测（fresh `build_verify`，math1 `WARMUP=1` + mix 短档）

### 3.1 math1（`ROUNDS="4 2 3 2" MAX_TOKENS=128 PROFILE=math1 WARMUP=1`）
`warmup=1`：额外 1 个 c=1 预热请求（`status=200 chunks=127 ttft=2211.25ms total=6333.79ms ok=True`），**不计入统计**（rounds/reqs 与 T-42 相同）。
全部 `ok_all=True`，serve 日志 0 ERROR。

| c | rounds | reqs | ok_all | TTFT_med(ms) | TTFT_p90 | TPOT_med | decode_agg | wall_agg | 目标 wall ≥ | 目标 TTFT ≤ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | True | **196.16** | 209.05 | 30.46 | 32.99 | **31.584** | 28.57 | 545 |
| 2 | 2 | 4 | True | **299.23** | 395.70 | 48.91 | 20.44 | **39.290** | 38.12 | 873 |
| 4 | 3 | 12 | True | **503.88** | 794.64 | 47.48 | 21.06 | **78.278** | 74.08 | 1062 |
| 8 | 2 | 16 | True | **919.39** | 1502.20 | 94.42 | 10.59 | **78.988** | 34.68 | 1215 |

- 四档 TTFT 中位与 wall_agg **全部达标**（c=1 31.58 > 28.57；c=2 39.29 > 38.12；c=4 78.28 > 74.08；c=8 78.99 > 34.68）。
- 逐轮 aggregate（`rounds_r43_math1.jsonl`）：c1 32.18/31.48/31.32/31.38；c2 38.35/40.28；c4 77.44/78.26/79.15；c8 77.63/80.39 tok/s，无冷启动拖累。
- 对照：T-42 无 warmup 汇总 27.51/39.78/81.27/82.01（首轮冷启动 TTFT 2322ms）；本次 WARMUP=1 口径与 vllm 公平口径一致，c1/c2/c4 均超目标，c8 略低于 T-42（78.99 vs 82.01，机器波动）；worker T-43 quick（2 2 2 2，无 warmup）c1 24.46/c2 39.26/c4 79.30/c8 79.31 同量级。
- 证据：`res_math1/summary_r43_math1.{tsv,json}`、`rounds_r43_math1.jsonl`、`res_math1/serve_r43_math1.log`、`matrix_math1.out`。

### 3.2 mix 短档（`ROUNDS="1 1 1 1" MAX_TOKENS=64 PROFILE=mix WARMUP=0`）
全部 `ok_all=True`，0 ERROR：

| c | rounds | ok_all | TTFT_med(ms) | TTFT_p90 | TPOT_med | wall_agg | total_chunks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | True | 2194.03（单轮冷启动） | 2194.03 | 34.38 | 14.671 | 64 |
| 2 | 1 | True | 300.36 | 376.47 | 57.19 | 32.039 | 126 |
| 4 | 1 | True | 474.50 | 696.42 | 59.29 | 59.668 | 254 |
| 8 | 1 | True | 874.61 | 1376.18 | 118.46 | 58.850 | 506 |

与 T-43 worker quick mix（首轮 TTFT 2286ms，c2/c4/c8 wall 30.81/57.71/61.95）及 T-42 mix 同量级，无回归。
证据：`matrix_mix_short.out`、`res_mix_short/summary_r43_mix.{tsv,json}`、`rounds_r43_mix.jsonl`、`serve_r43_mix.log`（远端；SSH 二次断开前未及下载，见 §7）。

### 3.3 NPU / 进程
- 所有测试结束时 `npu-smi info` = `No running processes found in NPU 0`；`ps` 无 `proto-serve`/探针残留。
- 本轮未做 npu-smi 峰值采样（任务未要求；T-42 已测 ~15.2GB）；各 serve 均正常 TERM 退出。

## 4. 修复代码只读审计（`src/runtime/scheduler.cpp`，md5 `1ec569d4…`）

1. **缺陷1 修复（`plain_decode_step()`，:863–953）**：
   - `:863–874` 对 `active` 全部请求（prefilling/plain/spec/finished 未 reap）按 `r->slot` 建立 `busy[nslots]`；`slot<0` 的 pending/超长拒绝请求不影响。
   - `:931–941` padding 改为全有或全无：`pad_ok` 先检查 `batch_width>0 && !pair_graph_ && real_b<batch_width && real_b>=2 && active_slots_packed_arrays(slots)`，再逐个检查尾槽 `s∈[real_b,batch_width)` 均非 busy；任一 busy 则 `pad_ok=false`，直接以真实 `slots` 走 `ex.step_batch`（非 identity → eager 路径），`:943–953` 仅在 `pad_ok` 时执行 dummy reset/追加，`:957` 之后 dummy_pos 仅在 padded 时更新 `s=real_b..batch_width-1`。逻辑正确；实测 trace 证实（§2.2）。
   - `reset_slot_device()` 全部调用点核对：`admit_pending`（:557，槽来自 `free_slots`，不在 active）；`plain_decode_step` padding（:947，现仅空闲尾槽）；`run_spec_wave` dummy（:1117，`process_spec_waves` 已用 `busy[]` 排除全部 active 槽 + `used_dummy` 去重）。无遗漏。
2. **缺陷2 修复（max_seq 守卫 + 超长 prompt admission）**：
   - `plain_decode_step()` `:886–889`：pairs 收集阶段对 `r.feed_pos + 1 >= max_seq_` 调 `mark_length(r)` 并 `continue`，**不进入 pairs/不调用设备**；过滤后 `pairs.empty()` 直接 return；单槽 slot0 快路径与多路 `step_batch` 只处理合法请求；与 spec 路径 `r.spec_pos + 1 >= max_seq_` 口径一致。`mark_length`（:436）仅置 `finish_reason=length` + `finished=true`，由 `reap_finished` 交付 `make_result`（保留已生成 tokens/text，completed=已产生 token 数），不会多算 token、不会把未生成的 feed_token 写入结果。其它活跃/排队请求不受影响（实测 0 ERROR/0 fail_all）。
   - `admit_pending()` `:523–536`：请求在取出 `free_slots.front()` 后、设置 `r->slot` 与 reset 之前检查 `prompt_len > max_seq_`：不设槽、立即 `free_slots.insert(begin, slot)` 归还原位，`r->finished=true`、`finish_reason=length`，`promise.set_value(make_result(*r))`（prompt_tokens=prompt_len，completion_tokens=0，text=""），加入 `active` 之前直接 `continue`；abort 检查在该分支之前（:505–512），`make_result`/`set_value` 已包 try/catch，异常安全；不会残留 active/slot 占用。实测仅 2 条 WARN、正常请求不受影响。
3. **既有语义保持**：`pair_graph_` 条件仍在 `pad_ok` 中（spec_k=1 默认 `PROTO_PAIR_GRAPH=1` 行为不变）；`active_slots_packed_arrays` 仍要求真实槽前缀为 `0..real_b-1`；slots 非 packed 时直接 eager `step_batch`；dummy 状态（`dummy_active/dummy_pos/dummy_cap_`）与 `reset_slot_device` 清理一致。
4. **非阻塞观察/残余风险**：
   - `busy` 包含 finished 未 reap 的槽（同迭代第 4 步才 reap）：最多影响当次迭代的 padding，之后恢复；无正确性影响，性能影响可忽略。
   - padding 为全有或全无：当尾槽被在途 prefill 占用时，plain 解码从 width-8 batch graph 退化为 eager `step_batch`（仅并发长 prefill 窗口），属正确性优先的保守策略；性能矩阵（短 prompt 无长预填）未受影响。
   - 超长 prompt 在 `admit_pending` 取到空闲槽后才被拒绝并归还：若 8 槽全忙，超长请求会先排队等到有空槽才返回空 length（返回语义仍正确）；可考虑入队即拒绝，属细节优化。
   - `prompt_len == max_seq_` 的精确边界未单独实测（需恰等 token 数）；按代码路径：prefill 位置 0..max_seq-1 合法，采样首 token 后 `feed_pos = max_seq_` 触发 `feed_pos+1 >= max_seq_` → `length`（输出 1 token）；`prompt_len > max_seq_` 已实测（§2.4）。
   - T-42 §7 中非阻塞项（`qwen4_device.cpp:5036` 未用变量 `R` 警告、`NdView` 校验、`run_rows` 覆盖依赖 vocab 切分、长 prompt `prompt_multi` 内存）本轮未改动，仍为既有残余记录。

## 5. 最终源树 md5 清单（验收前后一致，本地=远端）

完整清单：`scratch/t43_local_md5.txt` == `scratch/t43_remote_md5.txt`（51 行：include/src/apps/tools 全部文件 + CMakeLists.txt）。关键项：
- `src/runtime/scheduler.cpp` `1ec569d4bb73daf5f03268340dc29c75`（本轮唯一生产改动）
- `include/proto/runtime/scheduler.h` `102737975c214524b92d1cb4dc470ca8`
- `src/runtime/engine.cpp` `d29ee3e46f9983a2cd51f0256bcf0e20`；`include/proto/runtime/engine.h` `fba018aaa79876e81c6eb1ae1ab76617`
- `src/models/qwen4_device.cpp` `02696880fe12c8324af64fa1ffa15b80`；`include/proto/models/qwen4_device.h` `d910647b3fb9d3e406926c18ff472b3e`
- `src/device/ascend_ops.cpp` `065d6032eef60aa35aeca80216ee2207`；`include/proto/device/ascend_ops.h` `d74aee06a57e83e0b43471e8700cdf7e`
- 其余 43 文件同 T-42 清单。

本轮新增/使用脚本 md5：
- `scratch/t43_verify/t43_srv.sh`（=远端 `/root/t43_verify/t43_srv.sh`）`9d2fb4493e7072a96c385e12691bef29`（由 `t42_srv.sh` 仅改 OUT 目录，B=`build_verify`）
- `scratch/t43_verify/t43_overmax_indep.py`（=远端）`04a17e1c09f2cce65c5e2d82e2fe9926`
- 复用脚本与 T-42 相同（见 §1.2 列出的 md5）；报告本地 md5 见 §6。

## 6. 本地产物

`D:\workspace\ascend\scratch\`：`t43_reverify_report.md`（本文件）、`t43_local_md5.txt`、`t43_remote_md5.txt`、`t43_verify/`（`t43_srv.sh`、`t43_overmax_indep.py`、`lc2_plain.out`、`lc2_k2.out`、`indep_*.out`、`res/indep_*.json`、`maxseq_plain.out`、`overmax_plain.out`、`old_ops.log`、`old_fwd_dev.log`、`old_fwd_cpu.log`、`lc_bare.out`、`mixedlong.out`、`smoke.out`、`spec/plain/spec2/dummy/sched0_suite.out`、`refs_spec_t43.json`、`matrix_math1.out`、`res_math1/{summary_r43_math1.tsv,summary_r43_math1.json,rounds_r43_math1.jsonl}`、`matrix_mix_short.out`、`res/{serve_r43_lc2_plain.log,serve_r43_maxseq.log,serve_r43_overmax.log}`）。未改动既有 `t42_final_verify_report.md` 等 T-42 文件。

## 7. 远端同步与 SSH 状况
- 远端目录：`/root/t43_verify/`（全部脚本、`*.out`、`res/`、`res_math1/`、`res_mix_short/`）、`/root/t43_verify_build_rebuild.log`；worker 目录 `/root/t43_ops/` 保持原样，本报告需上传到 `/root/t43_ops/t43_reverify_report.md`。
- SSH：20:48–21:14 正常并完成全部测试；21:15 下载收尾文件时再次 `Connection refused`（与 T-42 报告 §9 / T-43 worker 记录的 `labwrt` 跳板间歇一致），多次重试仍不可达。因此：
  - 少量文件未及下载到本地：`res_math1/serve_r43_math1.log`、`res_mix_short/*`（summary/rounds/serve 日志；其数值已在 §3.2 摘录，源文件在远端 `/root/t43_verify/res_mix_short/`），以及本报告上传 `/root/t43_ops/`。
  - 所有测试进程在断开前已正常退出；断开前最近一次检查 `npu-smi info` 为 `No running processes found in NPU 0`、无残留进程。SSH 恢复后建议补做：下载上述文件、上传本报告并复核 md5、`npu-smi info` 确认空载。
