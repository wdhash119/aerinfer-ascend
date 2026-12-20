# T-47 Phase 8 最终独立验收报告（worker-final-verifier）

- 时间：2026-12-20 01:16–02:20 GMT+8（独立验收；不复用 worker 结论，全部自行重建/复跑/编写独立脚本，不改生产代码）
- 环境：远端 `devixtreme-ssh49`（10.120.6.4:30022 经 `labwrt`，aarch64，2× Ascend 310P3，TP=2，CANN 9.3.0-beta.2，`OMP_NUM_THREADS=16`，双自定义 OPP）；NPU 均经 `flock -w 1200 /tmp/ascendllm_bench.lock`
- 模型：`/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- 构建：删除后全新 `rm -rf /root/llm/src/ascendllm/build_verify` + `cmake` + `cmake --build -j8`
- 产物目录：远端 `/root/t47_verify/`（日志/`res/`/`res_math1/`/`res_mix/`/`res_trace/`）、`/root/t47_ops/{logs,res}`；本地 `D:\workspace\ascend\scratch\t47_verify\`、本报告

## 0. 结论：**PASS**

- Phase 8（T-45 设备 + T-46 调度）在最终源码上通过全部独立验收门：全新构建 0 error；基础回归与 6 个探针（含重链接新库的 t34/t35/t36/t40/t45_probe/t45_ops_probe）全部 `fail=0`；新 pair-4 图捕获 **4250** 节点、verify argmax 裸 wall **72.23 ms**；全部 T-42/T-43 正确性套件（indep 32/32、longcheck2、maxseq/超长、pen 7/7、spec/plain/spec2/dummy/sched0、smoke 9 PASS+1 SOFT+0 FAIL）与 T-47 自写批处理专项（c5/6/7 波次、c=6 早停、c=8 3 轮 96 token 槽复用轮换、G4<4 排水）**0 fail**；trace 显示 `simple=1` 100%、跨波 draft G=8 一次/paste G=8 一次、两波 verify、接受率 88.4%；性能 math1（WARMUP=1）与 mix 完整矩阵全部 `ok_all=True`、0 ERROR，math1 wall_agg 32.60/44.48/92.00/97.38（TTFT 194.37/290.68/487.28/871.12 ms）全面超标；退出后 `npu-smi` 空载无残留。
- 未发现阻塞级新问题；非阻塞观察/残余风险见 §5。

## 1. 同步核对与全新构建

### 1.1 源树 md5（本地 = 远端，51 文件 = 50 源文件 + CMakeLists.txt）
`find include src apps tools -type f` + `CMakeLists.txt`：`scratch/t47_local_md5.txt == scratch/t47_remote_md5.txt`（逐行 diff 为空）。
关键文件（与 T-43 预期一致）：
- `include/proto/models/qwen4_device.h` **`7b5116f3f82d242279ef3bcf0a39120d`**
- `src/models/qwen4_device.cpp` **`7f3b095ef51efde29b9c376ca506658f`**
- `src/runtime/scheduler.cpp` **`c7fe0c7af9082f0db86d26f7540edd6f`**
- `include/proto/runtime/scheduler.h` **`deec3e2de97640d23b0dd4543c5069b9`**
- `include/proto/device/ascend_ops.h` `d74aee06a57e83e0b43471e8700cdf7e`（未改）
- `src/device/ascend_ops.cpp` `065d6032eef60aa35aeca80216ee2207`（未改）
- `src/runtime/engine.cpp` `d29ee3e46f9983a2cd51f0256bcf0e20`；`include/proto/runtime/engine.h` `fba018aaa79876e81c6eb1ae1ab76617`
- 其余 43 文件与 T-43 一致。

### 1.2 全新构建 `build_verify`
- `rm -rf build_verify && cmake -S . -B build_verify -DCMAKE_BUILD_TYPE=Release && cmake --build build_verify -j8` → **BUILD_RC=0，0 error**。
- warning **64** 条（全部既有：`src/device/ascend.cpp` 47、`tools/acl_bench.cpp` 13、`src/runtime/kv_cache.cpp` 2、`tools/fwd_test.cpp` 1、`src/models/qwen4_device.cpp:5164 unused variable R` 1；新 T-45/T-46 代码无新增 warning）。
- 产物：`build_verify/proto-serve` md5 **`4073e039b023b43d7872eb914ab765e1`**（1,863,936 B，01:17）；`libproto_core.a` `40ef745122c0453d4ddaeee4ad552b83`；`proto-ops-test`/`proto-fwd-test`/`proto-acl-test`/`proto-bench` 齐全。日志：远端 `/root/t47_verify/build.log`，本地 `scratch/t47_verify/build.log`。

## 2. 设备/基础回归与探针（探针全部重链接新 `libproto_core.a`）

探针重编译输出 `/root/t47_verify/bin/`（CC_RC 全 0）：`t34_core1_probe 80410642…`、`t35_core2_probe b3d22280…`、`t36_core3_probe 80f56bbe…`、`t40_dev_probe 25ac4a87…`、`t45_probe f85b370c…`、`t45_ops_probe 9512aa17…`。

| 项 | 结果 | 证据（本地 `scratch/t47_verify/`） |
| --- | --- | --- |
| `proto-ops-test` | `proto-ops-test: ALL OK` | `ops_test.log` |
| `proto-acl-test` | `acl-test: ALL OK` | `acl_test.log` |
| `proto-fwd-test` device | top-1=11751 ` Paris`，generated `' Paris.'`，step0/1 `inc-vs-freshfull=0 OK`，MTP K=1/2/3 `match=OK` acc **83.3/70.0/58.3%** | `fwd_dev.log` |
| `proto-fwd-test` CPU | top-1 ` Paris`，generated `' Paris Paris'`，`inc-vs-freshfull=0 OK`，MTP K=1/2/3 match=OK 71.4/58.3/44.4% | `fwd_cpu.log` |
| t34 `correct` | **fail=0**，28 PASS | `t34_correct.log` |
| t35 `all`（`PROTO_GRAPH_SIZES=2,8 PROTO_PAIR_GRAPH=1`） | **fail=0**，35 PASS；pair-4 图捕获 **4250 op launches**（133 ms）；VERIFY bitwise=1；`verify_pairs_step G=4` median 80.36 ms（full API） | `t35_all_pair28.log` |
| t36 `correct` | **fail=0**，21 PASS | `t36_correct.log` |
| t40 `correct` eager / pair28 | **fail=0**（34 PASS）/ **fail=0**（34 PASS，pair 图 4250 op） | `t40_correct_eager.log`、`t40_correct_pair28.log` |
| `t45_probe unit` | **fail=0**：merge cross-rank 正常/跨 rank 等值选小 id/反序排序/同 rank tie 拒绝/NaN/非有限拒绝/乱序拒绝/越界拒绝 7 项 PASS | `t45_probe_unit.log` |
| `t45_ops_probe` | **fail=0**：strided-out muls/cast/mul bit-exact+哨兵未动、ACLGraph 捕获/重放/更新输入重放 bit=1、topk tie/NaN 数组判定 | `t45_ops_probe.log` |
| `t45_probe correct`（默认 TP=2，eager env） | **fail=0**，27 PASS：verify_argmax G=1/2/3/4 动态槽 `dev=1 fb=0`、argmax 与 full host argmax 一致、multi bitwise、rollback 后续逐位、pre-sized overwrite、重复槽拒绝；mtp_argmax G=1/2/4 vs full bitwise + KV state identical；`forward_rows G=4 S=8` vs per-slot bitwise=1 | `t45_probe_correct.log` |
| `t45_probe perf`（pair 环境 `2,8`+`PAIR_GRAPH=1`） | **fail=0**；`pair-4 ... 4250 device op launches`；verify full **81.16 ms**、argmax **72.23 ms**（min 71.41/max 81.13，`dev=1 fb=0`）、delta **8.93 ms**；MTP full 11.07 / argmax **6.53** / kv-only **1.80 ms**（`dev=1 fb=0`） | `t45_probe_perf_pair.log`（另 eager 默认 env：`t45_probe_perf.log`） |
| `t45_probe correct` `PROTO_TP=1` | **fail=0**，27 PASS（单卡 TP1 分支、nkv_l=2 QSA 逐行路径） | `t45_probe_tp1.log` |

- 新 pair 图节点数 **4250**（T-42/T-43 为 5000，-15%）与 T-45 一致；verify argmax wall 72.23 ms 落在 T-45 声称 ~72 ms 区间；设备 `dev=1 fb=0` 证明设备 topk 路径生效且未回退。

## 3. Scheduler 独立正确性（fresh `build_verify/proto-serve`）

### 3.1 T-47 自写批处理/跨波专项 `t47_batch.py`（独立 HTTP/SSE 客户端；spec 与 `--spec-k 0` 双服务）
运行：spec（默认 env，port 18801）→ `batch_spec.json`；plain（`--spec-k 0`，18802）→ `batch_plain.json`；`--mode compare`。
- **26 项检查全部 PASS / fails=0**（`batch_compare.out`）：
  - 单发参考 4 prompt（math/chinese/short/long）×64/96 token，spec vs plain 全等：ref96 md5 `85637257e8`(len180)/`da70d20a02`(451)/`77e708d364`(208)/`b6e52a960c`(280)；
  - 非整波 c=5/6/7 一波并发（prompt 轮换，64 token）：spec vs plain 全等且各自等于单发参考；
  - c=6 早停混合波 max_tokens=[8,64,4,96,16,48]：各请求文本与单发参考全等、跨服务全等（早停后剩余请求续写正确）；
  - c=8 连续 3 轮（每轮 8 并发、96 token、prompt 顺序轮换、槽复用）：3 轮全部响应 spec==plain==单发参考逐字符一致（lens 180/451/208/280 轮换）；同一 prompt 跨轮跨槽变体数 **1**（无状态串扰）。
- 证据：`batch_spec.out`、`batch_plain.out`、`batch_compare.out`（本地；json 在远端 `/root/t47_verify/res/`）。

### 3.2 既有独立/worker 套件复跑（全部针对 fresh `build_verify`）
| 项 | 结果 | 证据 |
| --- | --- | --- |
| `t42_indep.py`（spec vs plain 32 项：4 prompt×c1/2/4/8、tiny 1/2、192 长输出、3 轮 c4 轮换、非贪心 0.7、混合、Anthropic SSE、abort+health+followup） | **32 PASS / 0 FAIL**，CMP_RC=0 | `indep_spec.out`、`indep_plain.out`、`indep_compare.out` |
| `t42_longcheck2.py` `--spec-k 0` | **6/6 match_ref=True**（long md5 `2151cf29b9` len134） | `lc2_plain.out` |
| `t42_longcheck2.py` `--spec-k 2` | **6/6 match_ref=True** | `lc2_k2.out` |
| `t42_maxseq.py`（`PROTO_DEVICE_MAX_SEQ=48`，plain c=2） | short 200/done/length/18；long 200/done/length/21；serve 日志 0 ERROR/0 `exceeds max_seq` | `maxseq_plain.out` |
| `t43_overmax_indep.py`（同上限，2×100-token 超长 + math + Hi c=4 并发） | over1/over2 均 `200/done/length/len=0/text=''/err=None`；math 与参考全等、hi len18；health 200 + followup OK；仅 2 条 `[WARN] req=4|5 prompt_len=100 exceeds max_seq=48`，0 ERROR/fail_all | `overmax_plain.out` |
| `t42_mixedlong.py`（默认 env，含温度 0.7 plain 并发 long 贪心） | 4/4 `match_ref=True` md5 `2151cf29b9` | `mixedlong.out` |
| `t42_longcheck.py` 裸（默认 env，无 trace） | single×2/c2×2/c4×3/c8 全部 200/done；long 均 md5 `2151cf29b9` len134，其它 math/chinese/short md5 与 T-43 一致 | `lc_bare.out` |
| `t37_extra --suite spec`（默认 env，重新生成 refs 并核对 T-43 冻结 refs） | **17/17 PASS**；refs 与 `/root/t43_verify/refs_spec_t43.json` 4/4 全等 | `spec_suite.out`、`refs_spec_t47.json` |
| `t37_extra --suite plain`（`--spec-k 0`） | **10/10 PASS** | `plain_suite.out` |
| `t37_extra --suite spec2`（`--spec-k 2`） | **4/4 PASS** | `spec2_suite.out` |
| `t37_extra --suite dummy`（`PROTO_DUMMY_CAP=8`） | **3/3 PASS** | `dummy_suite.out` |
| `t37_extra --suite sched0`（`PROTO_SCHED=0 --spec-k 1` / `--spec-k 3`） | **7/7 PASS** / **7/7 PASS** | `sched0k1.out`、`sched0k3.out` |
| `t41_pen.py`（spec save / `--spec-k 0` compare：repeat_penalty 1.1/1.2、top_k/top_p+temp0） | **7/7 PASS**（fallback full 路径输出与参考全等） | `pen_save.out`、`pen_cmp.out`、`refs_pen_t47.json` |
| `one_smoke.sh`（修复后 smoke_client） | **9 PASS + 1 SOFT(stop_param) + 0 FAIL, rc=0**；concurrent8 wall=11.375s agg=65.7 tok/s ok=8/8；abort `2_chunks → health_after=1ms → followup answer_ok=True` | `smoke.out` |
| `t47_plain8.py`（`--spec-k 0` c=8 短 prompt，`PROTO_SCHED_TRACE=1`） | ok=True md5 `68ef009bca` len106 finish=length；trace **23 条 `plain B=8 graph=8 slots=[0..7]`**（首步 460ms 冷，稳态 ~74ms）→ 满宽 plain 仍走 width-8 图 | `plain8.out`、`res/serve_r47_plain8.log` |
| `t42_longcheck2` + trace（`--spec-k 0`，`PROTO_SCHED_TRACE=1`） | 6/6 match_ref=True；路径分布：`fallback=rows` B=1(n=18)/B=2(n=3)/B=3(n=9)、`pad=8` B=2/3/4、slot0 `forward_ex`；中位 ms：fallback B1 87 / B2 98 / B3 104；pad B2 90 / B3 93 / B4 95（样本次数少；B3 fallback 与 T-43 旧 step_batch ~103ms 相当，未见退化；T-46 报告的 85ms 小样本收益未在本轮复现，但 correctness 与满宽图路径均正确） | `lc_plain_tr.out`、`res/serve_r47_lc_plain_tr.log` |
| `PROTO_ACLGRAPH=0` 短 smoke（plain 与 spec 各 c=8×24 token） | 均 `ok=True md5=68ef009bca len=106`（与开图输出一致） | `acl0_plain.out`、`acl0_spec.out` |

### 3.3 Trace 短跑（`ROUNDS="1 1 1 1" MAX_TOKENS=64 PROFILE=mix PROTO_SCHED_TRACE=1`）
- 矩阵：c=1/2/4/8 `ok_all=True`、0 ERROR；TTFT_med 2265.75(冷)/297.59/499.11/847.13 ms；TPOT_med 35.11/54.81/53.34/99.44 ms；wall_agg 14.292/33.313/64.115/69.878（T-46 报告 14.72/35.14/64.15/70.05，一致）。证据：`matrix_trace.out`、远端 `res_trace/summary_r47_trace.*`。
- trace 解析（`trace_stats.txt`；170 wave 行、103 draft、103 paste、0 unmatched）：
  - **draft batch**：103 次全部 `simple=1`；`G=8 waves=2` n=32 med **9 ms**；`G=4 waves=1` n=32 med 9 ms；`G=2` n=35 med 8；`G=5 waves=2` n=2 med 11；`G=1` n=2 med 6.5；
  - **paste batch**：103 次；`G=8` n=18 med **2 ms**；`G=4` n=18 med 2；`G=0` n=2；G=1/2/3/5/6 各 2–29 次（早停/排水覆盖）；
  - **wave**：170 个全部 `simple=1`；`fast=1`（c=1 路径）n=33 verify 44 / total 59 / paste 5 ms；非 fast：real=4 n=98 verify **75** / total **75.5 ms**，real=2 n=35 verify 76，real=1 n=4 verify 74；接受率 **441/499 = 88.4%**；双波迭代 idx1=34（对应 G=8×32 + G=5×2）；`real+dummies` 组合含 `(real=1,dummies=0)`（G4<4 eager 波次）与 `(real=1,dummies=3)`、`(real=2,dummies=2)`、`(real=4,dummies=0)`，均 `accepted` 长度==real 无错位。
  - 稳态 c=4 迭代 ≈ draft 9 + verify 75 + paste 2 ≈ **86 ms**；c=8 ≈ draft 9 + 2×verify 70–75 + paste 2 ≈ **152–161 ms**，与 T-46 报告吻合。
  - 矩阵行中的 c=8 8 请求 64 token 全部 ok_all=True，验证跨波双 verify/paste 与部分早停排水正确（与 §3.1/3.2 c8 逐字符门相互印证）。

## 4. 性能矩阵复测（fresh final `build_verify`）

### 4.1 math1 `ROUNDS="4 2 3 2" MAX_TOKENS=128 PROFILE=math1 WARMUP=1`
warmup：1 个 c=1 预热请求（200 chunks=127 ttft=2283.4ms total=6260.6ms ok=True，**不计入统计**）；全部 `ok_all=True`，serve 0 ERROR。

| c | rounds | reqs | ok_all | TTFT_med(ms) | TTFT_p90 | TPOT_med | TPOT_p90 | decode_med | decode_agg | wall_agg | T-43 基线 wall | 提升 | vllm 目标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | True | **194.37** | 199.76 | 29.37 | 29.59 | 34.05 | 34.07 | **32.597** | 31.584 | +3.2% | 28.57 |
| 2 | 2 | 4 | True | **290.68** | 385.29 | 43.00 | 44.58 | 23.26 | 23.26 | **44.480** | 39.290 | **+13.2%** | 38.12 |
| 4 | 3 | 12 | True | **487.28** | 762.77 | 39.91 | 42.10 | 25.06 | 25.05 | **92.002** | 78.278 | **+17.5%** | 74.08 |
| 8 | 2 | 16 | True | **871.12** | 1431.01 | 75.82 | 79.75 | 13.19 | 13.23 | **97.384** | 78.988 | **+23.3%** | 34.68 |

- TTFT 四档全部 ≤ 目标（545/873/1062/1215 ms）；wall_agg 四档全部 ≥ 目标（28.57/38.12/74.08/34.68）。
- 与 T-46 报告（31.67/43.57/90.13/94.35、TTFT 198.6/300.5/506.4/900.2）同量级，波动内（本轮 c2/c4/c8 略好）。
- 证据：`matrix_math1.out`、本地 `res_math1/summary_t47_math1.tsv`、远端 `/root/t47_verify/res_math1/`（json/rounds/serve log）。

### 4.2 mix 完整 `ROUNDS="4 2 3 2" MAX_TOKENS=128 PROFILE=mix`（WARMUP=0）
全部 `ok_all=True`，0 ERROR：

| c | rounds | reqs | ok_all | TTFT_med(ms) | TTFT_p90 | TPOT_med | TPOT_p90 | decode_agg | wall_agg | T-43 mix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 4 | True | 202.83 | 1656.29（首轮冷） | 30.69 | 32.09 | 32.14 | 27.353 | 27.41 |
| 2 | 2 | 4 | True | 301.36 | 400.10 | 47.02 | 56.71 | 22.22 | 34.864 | 33.44 |
| 4 | 3 | 12 | True | 481.88 | 773.38 | 51.17 | 53.60 | 20.11 | **62.968** | 57.36（+9.8%） |
| 8 | 2 | 16 | True | 860.63 | 1427.63 | 93.14 | 107.89 | 11.33 | **69.651** | 61.40（+13.4%） |

证据：`matrix_mix.out`、本地 `res_mix/summary_t47_mix.tsv`、远端 `res_mix/`。

### 4.3 NPU / 清理
- `npu-smi info` 采样（`npu_samples.txt`，毫秒级运行期间）：proto-serve 进程设备内存峰值 **13,222 MB**（约 13.2 GB），无异常增长。
- 全部测试结束后：`npu-smi info` = **`No running processes found in NPU 0`**；`ps` 无 `proto-serve`/探针/matrix 残留；`/tmp/ascendllm_bench.lock` 无占用。

## 5. 代码只读审计（重点：新引入问题）

### 5.1 结论
未发现阻塞级缺陷。审计覆盖 `qwen4_device.cpp/h`（设备 argmax、strided-out GDN、QSA batched attention、MTP 批处理/批量化、profiling）与 `scheduler.cpp/h`（跨波 draft/paste、plain 回退与满宽分支）。关键语义与证据如下：

1. **设备 argmax topk 路径（`qwen4_device.cpp:452-455, 5395-5548, 6905-6995, 7436-7580`）**：
   - `merge_topk_argmax` 按 `vocab_off` 升序 stable_sort 遍历各 rank 的 top1；要求 v0/v1 有限且 `v0 > v1`（同 rank tie/NaN/±inf/乱序均拒绝），校验 idx0 ∈ [0,vocab_l)，跨 rank 相等值保留较小 `vocab_off`（对应更小全局 token id），与旧 `host_logits_argmax`/`std::max_element` 首最大值一致；TP2 覆盖 `[0,124160)+[124160,248320)` 无缝。
   - 任一 rank op 失败或校验拒绝 → 禁用/合并失败 → 自动回退旧 full logits D2H + host argmax；`argmax_dev_disabled` 为 atomic，失败一次后后续走旧路径；`run_rows` 与 `mtp_cells_batch` 两处均实现同一回退（pair graph 与 eager 分支分别处理）。
   - pair graph 重放后先 `op_topk_last`（写独立 `logits_topk_val/idx`，不触碰 logits）再 stream sync 后 D2H topk（每行仅 fp16×2 + int64×2/rank），与回放/同步顺序正确；`argmax_out` 仅在 `argmax_mode==1` 且 out_flat=nullptr 时使用，`out_rows` 仍为 logits 行数满足上层校验；MTP argmax 仍填 `sample_hidden`/`multi_out`，kv-only 短路不变。
   - 新计数 `StageProfile.argmax_dev_calls/fallback_calls` 默认 0，不改变旧字段与 API 语义；`t45_probe` 与 `t42_indep` 等实测 dev 路径输出与 full/plain 逐字符/逐位一致。
2. **P1a GDN strided-out（`qwen4_device.cpp:4645-4890, 2036-2044`）**：
   - alt conv step 输入/写回改为一对 strided `op_muls_v`，G>1 步级 `gdn_step_out→gdn_o_out` 写回为 strided-out；源/目标均为独立 step 缓冲（无 in-place alias），`gdn_step_*` 按 `slots` 分配（G≤slots≤8），rows 分支 R≤BT=32；G=1/steps=1/alt 的旧路径保留。t35/t34/t45_probe 与 `forward_rows G4S8` 逐位通过。
3. **P1b QSA batched attention（`qwen4_device.cpp:4885-5050`）**：
   - 仅 `nkv_l==1 && G>1` 走 3D `[G, steps*Gq, Sm]` 链；`scores_*`/`attn_mask_dev` 按 `sc_elems*BT`（G_q·max_seq·32）分配，覆盖 `R*Gq*Sm`（R≤32）；`q_rope_b/attn_b` 按 `qdim_l*BT` 覆盖 R 行；mask 逐行 `[R,Gq,Sm]` 与 group-major 逐元素等价。`G==1` 与 `nkv_l!=1`（TP1 nkv_l=2）保持原逐行链；t35/t45_probe(TP2+TP1)/t40 逐位通过。
4. **MTP 批量化（`qwen4_device.cpp:2810-3038, 7292-7300+`）**：
   - QSA q/k compact + 批 RMSNorm/rope BMM、V compact+一次 scatter（`[G*nkv_l,3]` kv_idx，逐 (g,lkh) 索引 `(lkh,slot,pos)`，slot 唯一性由 `mtp_cells_batch` 重复槽校验保证）、gate sigmoid/mul 批量化；`mtp_cell_body_batch` stack 3D broadcast add；`kv_only` 在 KV scatter 后即返回（warm/paste 语义保持）；attention 仍按 (g,lkh) 循环并 mask_g 偏移。t36/t45_probe（含 MTP KV state identical、G1/2/4）逐位通过。
5. **Profiling（`qwen4_device.cpp:84-86, 367-382, 529-532, 4190-4205, 7390+`）**：
   - `PROTO_PROFILE` 默认关闭；profile 开启时 `graph_active=false` 且 `prof_mark` 同步 stream，属既有显式诊断模式；`prof/prof_ops[40]` 索引均 <40；`g_op_launches` 为 thread_local；默认路径不增加同步/分配，无行为变化。**本轮未单独运行 `PROTO_PROFILE=1`**（非阻塞未测边界；T-45 报告有该模式日志）。
6. **Scheduler 跨波 draft/paste（`scheduler.cpp:1035-1370`）**：
   - Phase A 对全部 `all_real_`（每轮 ≤8，来自 ready 排序后的按槽 4 组切波）一次 draft：全 simple 时 `mtp_cells_batch_argmax`，否则一次 full `mtp_cells_batch(need_outputs=true)` + 逐槽 `sample_row`；`spec_draft_row=i` 对应 `draft_multi_` 行，整轮 B/C 期间不被覆写；draft 后 `spec_draft` 写入各 Req。
   - Phase B 逐波重校验 finished/spec_active/abort/max_seq，组内任一非 simple 则该波用 full logits + history-aware `sample_row`；G4 最多 4（dummy 选槽排除 `busy[]`+`used_dummy[]`，`dummy_pos+=2`、cap 复位逻辑不变）；接受后 `spec_commit_token`（含 stop/done）与 `rollback_verify_keep` 顺序与旧逐波一致；仅 `accepted && !finished` 槽收集 paste 候选（槽号/草稿 token/cell=old_pos/mprev 行），`spec_pos`/`spec_anchor`/`spec_first_token` 更新及时；accepted 的 `mrow=2*g+1` 与 rejected 的 `2*g` 行选取与 T-42 一致。
   - Phase C 一次 `mtp_cells_batch` kv-only 合并 paste（G≤8，slots/mprev/toks/cells 同序）；paste 在下一轮 draft 前完成，因每槽 MTP KV 切片独立，跨波/跨轮顺序等价；`spec_draft_row` 越界检查抛错，异常经 `step_iteration` 走既有 fail_all。
   - 审计无越界/空指针/悬垂引用；`G4<4` 时 eager 兼容路径与 G=1/2/3 校验一致（trace 实测存在 real=1,dummies=0 波次且输出正常）。
7. **Scheduler plain 回退/满宽（`scheduler.cpp:862-1027`）**：
   - 保留 T-43 `busy[]`、`feed_pos+1>=max_seq_ → mark_length`、slot0 `forward_ex`、`active_slots_packed_arrays`、pair_graph 禁用宽度图逻辑；新增 `real_b==batch_width && packed_real` 满宽 identity 仍走 `step_batch` 宽度 8 图（实测 `plain B=8 graph=8` 与 md5 一致、稳态 ~74ms）；尾槽忙/非 packed/pair_graph 模式走 `ex.forward_rows(slots,1,...)`，行数/行序校验同前，host `slot_seq_ids/len` 由 device `run_rows` 统一维护（与 `step_batch` 原子等价，由 lc2/lc_plain_tr 6/6 与 long/batch 全等佐证）。
   - `forward_rows` 异常会由既有 catch 触发 fail_all；`max_seq_` 守卫保证正常服务不会触发。
8. **非阻塞观察/残余风险**：
   - `merge_topk_argmax` 未校验 idx1 范围/与 idx0 互异（只消费 idx0；topk_op 可信时无影响；可加断言防御）。
   - `simple_all` 为整批门控：任一槽非 simple 时整批 draft 走 full logits（正确但放弃 argmax 性能）；t41_pen 7/7 与混合 c4 已验证输出等值。
   - plain fallback 短 trace 样本量小（B3 fallback n=9），实测中位 104ms 与 T-43 旧 step_batch 103ms 相当；T-46 的 85ms 未复现（噪声/样本小），但正确性/满宽性能通过；非阻塞。
   - `prompt_len == max_seq_` 精确边界未单测（与 T-43 相同；代码路径推演为 1 token length）；`long > max_seq` 已实测空 length 无连坐。
   - `docs/` 未见本阶段差异整理；`qwen4_device.cpp` 既有 1 条 unused-variable warning 未清；未跑 `PROTO_PROFILE=1` 与 TP1 性能（仅 TP1 correctness 27 PASS）。
   - 设备探针内 `t45_probe` 自述 fail=0 已由其源码/日志逐项核对（unit 7、correct 27、perf dev=1 等），非盲信。

## 6. 最终源树 md5 清单与产物

### 6.1 源树（本地=远端，验收前后一致）
完整 51 行：`scratch/t47_local_md5.txt` / `scratch/t47_remote_md5.txt`（diff 为空）。关键：
- `include/proto/models/qwen4_device.h` `7b5116f3f82d242279ef3bcf0a39120d`
- `src/models/qwen4_device.cpp` `7f3b095ef51efde29b9c376ca506658f`
- `include/proto/runtime/scheduler.h` `deec3e2de97640d23b0dd4543c5069b9`
- `src/runtime/scheduler.cpp` `c7fe0c7af9082f0db86d26f7540edd6f`
- `include/proto/device/ascend_ops.h` `d74aee06a57e83e0b43471e8700cdf7e`
- `src/device/ascend_ops.cpp` `065d6032eef60aa35aeca80216ee2207`
- `src/runtime/engine.cpp` `d29ee3e46f9983a2cd51f0256bcf0e20`
- `include/proto/runtime/engine.h` `fba018aaa79876e81c6eb1ae1ab76617`

### 6.2 本轮脚本与报告 md5
- `scratch/t47_verify/t47_srv.sh` = 远端 `/root/t47_verify/t47_srv.sh` = `/root/t47_ops/t47_srv.sh` `a1bf13f2e47ecb02c9a0adf7712cdf62`
- `scratch/t47_verify/t47_batch.py` = 远端 `/root/t47_verify/`、`/root/t47_ops/` `169d38920290f43252053cf562a3a4d8`
- `scratch/t47_verify/t47_plain8.py` `b3213c2472578b7089f09663a8bd1a9e`
- `scratch/t47_local_md5.txt`、`scratch/t47_remote_md5.txt`
- 本报告 `scratch/t47_final_verify_phase8.md`（md5 见回复/远端校验）

### 6.3 远端产物与本地副本
- 远端：`/root/t47_verify/`（`build.log`、全部 `*.log`/`*.out`、`bin/`、`res/*.json`、`res_trace/`、`res_math1/`、`res_mix/`、`trace_stats.txt`、`npu_samples.txt`、脚本）；并已复制到 `/root/t47_ops/{logs,res}` 与 `/root/t47_ops/{t47_srv.sh,t47_batch.py,t47_plain8.py}`。
- 本地 `scratch/t47_verify/`：已下载 build、基础回归/探针日志、batch/indep/maxseq/overmax/mixedlong/lc 输出与矩阵 math1/mix 摘要及 trace 统计；部分 `res*/`/trace 原日志因 SSH 二次中断未及全部下载（远端完整保留，关键数据已在报告逐项记录）。

## 7. 清理、SSH 与状态
- 全部测试结束（02:09）：`npu-smi info` = `No running processes found in NPU 0`；无 `proto-serve`/探针/matrix 残留；无 `/tmp/ascendllm_bench.lock` 占用。峰值显存约 13.2 GB（proto-serve）。
- SSH：01:16–02:05 正常并完成所有 NPU/性能测试；02:07 下载收尾文件时再次经 `labwrt` 出现 `Connection refused`（与前两轮同一间歇性跳板现象），多次重试未恢复；因此少量 `res*/` 原文件仅留远端 `/root/t47_verify`（及 `/root/t47_ops`）未下载，**本报告上传 `/root/t47_ops/t47_final_verify_phase8.md` 待 SSH 恢复后补做**（日志/摘要已先行复制到 `/root/t47_ops/{logs,res}`）。
