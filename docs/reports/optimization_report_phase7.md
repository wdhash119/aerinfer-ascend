# ascendllm Phase 7 深度优化报告（2026-12-19，对标 vllm-ascend310p）

## 0. 结论

在 Ascend 310P3 ×2（aarch64 openEuler，CANN 9.3.0-beta.2，`OMP_NUM_THREADS=16`，TP=2 行切分）上，对 `Qwen4-35B-A3B`（`Qwen4-35B-A3B-UD-Q4_K_XL` 双分片，GGUF 直读 qwen4exp）完成 Phase 7 深度优化。约束保持不变：① GGUF 直读无转换；② OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`（含 SSE）；③ 分层简单、可扩展至 Qwen4 dense。

**最终独立复验（fresh `build_verify`，T-43 PASS；`max_tokens=128`，全请求同 prompt `3x+7=22, x=`，`ROUNDS="4 2 3 2"`，`WARMUP=1` 使各轮已热）**：

| c | TTFT 中位/p90 (ms) | TPOT 中位 (ms) | 聚合输出吞吐 wall (tok/s) | MTP 接受率 / 其它 |
|---|---|---|---|---|
| 1 | **196.2 / 209.1**（vllm 545.6/557.2） | **30.46**（30.9） | **31.58**（28.57，**+10.5%**） | 单路 decode 32.99（32.39）；fast trace 92.6% |
| 2 | **299.2 / 395.7**（873.3/1249.9） | **48.91**（45.4） | **39.29**（38.12，**+3.1%**） | 单路 decode 20.44（22.11）；总体 87–92% |
| 4 | **503.9 / 794.6**（1062.2/1399.0） | **47.48**（44.2） | **78.28**（74.08，**+5.7%**） | 单路 decode 21.06（22.65）；trace 89–92% |
| 8 | **919.4 / 1502.2**（1214.5/1747.7） | **94.42**（218.6） | **78.99**（34.68，**2.28×**） | 单路 decode 10.59（4.57）；两波 pair-4 |

- 括号为题目给出的 vllm-ascend310p 基线（ACLGraph=2 / Eager / ACLGraph=8 / Eager）。
- **四档 TTFT（中位与 p90）与 wall 聚合吞吐全部达标**；c=8 TPOT 优于基线 2.3×；c=2/c=4 单路 decode 与 TPOT 与基线 3–7% 内，但批量 prefill/TTFT 优势使 wall 聚合超过基线。
- 无 warmup 口径（T-42，含首轮冷启动）math1 wall 为 27.51（首轮冷启动 19.6，稳态 30.7–32.7）/39.78/81.27/82.01；mix 无 warmup wall 27.41/33.44/57.36/61.40（math2/capital 早停尾部稀疏，等 token 公平口径以 math1 为准）。TTFT/TPOT 整体同量级。
- **正确性（独立 T-42 → 修复 → T-43 复验）**：设备/CPU 逐位回归全 0；旧 MTP K=1/2/3 match=OK（83.3/70.0/58.3%）；Scheduler spec vs `--spec-k 0` 独立逐字符比较 32/32 PASS；plain padding 缺陷修复后长 prompt 6/6 match_ref；`PROTO_DEVICE_MAX_SEQ=48` 边界 0 ERROR/0 fail_all；`one_smoke.sh` 9 PASS+1 SOFT+0 FAIL；0 残留 NPU 进程。最终独立结论 **PASS**（`scratch/t43_reverify_report.md`），首轮发现的 1 个阻塞缺陷（`--spec-k 0/2/3` plain padding 重置在途预填槽）与 1 个 `max_seq_` 边界已在同轮修复并复验。

**对比 Phase 6（2026-12-18，T-32 同环境）**：c=1 TPOT 33.5→30.5ms；c=2 wall 18.0→39.3；c=4 wall 35.7→78.3（TPOT 91.2→47.5ms）；c=8 wall 80.3（mix）→79/61（等 token/mix）；TTFT 2.5–3.1s → 0.20–0.92s。相对 T-37（7b 前，TTFT 1.77/1.12/1.73/3.23s、wall 22.2/23.4/38.1/38.5）TTFT 降 65–86%，c=2/4 吞吐 1.7–2.1×。

---

## 1. 冻结基线与根因（Phase 6 / T-32）

Phase 6 已具备连续批处理调度器（每槽 1 token/步）、`step_batch`（width-8 plain ACLGraph）、双卡行切分、MoE W4A16 XQ16、GDN/QSA 投影合并、QSA/GDN/PLE 增量状态与 `inc-vs-freshfull=0`。遗留瓶颈：

| 项 | Phase 6 值 | 根因 |
|---|---|---|
| c=1 TTFT | 3065 ms | prefill 逐 token 走 T=1 图（32×33ms）+ 首次冷启动；单行权重读 |
| TTFT c=2/4/8 | 2556–3119 ms | prefill 在 width-8 图中 padding 跑 1 token/槽/步（32×~90ms），权重复用与槽利用率低 |
| 稳态 decode c=2/4 | TPOT 86.5/91.2ms；wall 18.0/35.7 tok/s | 未集成 MTP：每槽每图 1 token，B<8 padding 浪费；MTP KV 仅 slot0；无多槽 verify/回滚 |
| 图桶限制 | TP=2 每进程最多 2 张 ACLGraph | 需在 2 图内覆盖 c=1、多槽 MTP verify 与 plain 回退 |
| 行循环 launch 开销 | 7b 前 eager rows S=32 601ms（~50k op，10.8µs/launch） | HC read/write、GDN gate/norm、QSA norm/rope/gate、PLE 等逐行小 op 循环 |

## 2. 架构与优化主线（Phase 7）

### 2.1 多槽、多 token 行批量执行器（Core-1 / 7b）
- 文件：`include/proto/models/qwen4_device.h`、`src/models/qwen4_device.cpp`、`include/proto/device/ascend_ops.h`、`src/device/ascend_ops.cpp`。`kMaxBatch` 8→32、`kMaxSlots=8` 不变；MoE `moe_w4a8_forward_T` 对 `Tb>16` 按 16 行分块（routed 输出行 ≤128×top_k=8 限制），其余旧路径 op 形状不变。
- `forward_rows(slots[G], steps=S, tokens[G*S], positions[G*S], all_logits=false, multi_out*)`：slot-major 行布局（`r=g*S+t`），行级 HC/dense/MoE/head `M=R=G*S≤32`；GDN dense `M=R`，conv 单次 `seq_len=S`（逐位等于逐 token），recurrent 逐步 `T=1,B=G` 复用槽索引；QSA 用新增 `op_index_select_rows` 从 `[nkv_l,slots,max_seq,hd]` KV 池 gather 当前槽块到固定 scratch（vllm-ascend310p 动态 block gather 的等价做法），支持任意槽集合；PLE 历史 gather→逐槽 token_math→`op_scatter_nd_update_fp32` 回写；`all_logits=false` 只算每组末行 head。
- 新增算子封装：`op_index_select_rows`（aclnnIndexSelect dim0 FP16/FP32，1D index stride 正确）、`op_scatter_nd_update_fp32`（310P 原生支持 FP32）；`NdView` 系列 `op_muls_v/op_mul_v/op_add_v/op_cast_v/op_sigmoid_v/op_silu_v`（strided 视图、3D 广播、offset、dense 输出；ACLGraph 可捕获；实测 T-38 逐位一致；中轴 ReduceSum 非逐位，故 HC 4 流保持原成对加顺序）。
- **7b 行循环批量化**：HC read/write（3D 广播 + strided 4 流成对归约）、GDN conv/qkvz 切片/ba gate/l2norm/输出 norm、QSA compact/norm/rope/gate、MoE shared 缩放全部批量。性能：`forward_rows` S=32 601→**188.9ms**（-68.6%），G=4 S=8 691→**199.9ms**（-71%）；pair-4 图 op 数 15992→**5000**（78.6–83.4ms），plain-8 14266→**7784**（91.7ms），T=2 4925→**3999**（41.8ms）。
- 逐位门：G=1 S=2..32、G=4/8、动态槽 {4..7}、reset 复用、分块连续性、prefill+legacy decode 贪心与逐 token 参考 `maxabs=0 bitwise=1`；旧 T=1/T=2/plain-8 图结果不变。

### 2.2 多槽 MTP K=1（pair-4 动态槽全宽验证 + 回滚 + 批量 MTP）
- 两图桶 `PROTO_GRAPH_SIZES=2,8` + `PROTO_PAIR_GRAPH=1`（调度器 + spec_k==1 时 Engine 自动默认；显式 env 不覆盖并告警）：bucket 2 = 原 T=2 单槽图（c=1 快路径）；bucket 8 = **pair-4 verify 图**（4 槽×2 token=8 行，slot-major；槽号/位置/索引全部来自设备端 staging 缓冲：attention KV gather、PLE hist gather/scatter、conv/GDN 状态索引、alt gather，**图内动态槽**，可换任意槽集合/复用；每槽 2 step 顺序 GDN 逐位等价逐 token；alt 状态 `[4 组]` 在 step0 后用 index_select/copy 固定偏移保存）。
- `verify_pairs_step(slots[G], tokens[2G], positions[2G], logits*, multi*)` + `rollback_verify_keep(keep[G])`：keep=1 用 D2D `aclrtMemcpyAsync` 从 alt 恢复 token0 后状态并截断 host `slot_seq_ids`；keep=2 保留双 token；eager/图共用同一 staged body 逐位一致；`verify_pairs_step_argmax` 直接从 fp16 host_logits 扫描 argmax（tie 与 `std::max_element` 一致），免 fp32 大缓冲。
- **MTP 批量**：`mtp_cells_batch`（G≤8 槽批量 cell：hnorm/enorm、fc_hid M=G*S、MTP QSA 逐行动态槽 KV、HC、MoE、批量 head）、`mtp_cells_batch_argmax`、`mtp_reset_slot`、**kv-only 快路径**（仅到 QSA KV scatter）。G=4 draft+logits 11.95ms、kv-only 2.08ms；批量 warm G=1/2/4/8 = 41/48/70/108ms（31 位置；逐请求 8×41≈328ms）。
- **调度器（`scheduler.cpp/h`、`engine.cpp`）**：
  - 多槽 MTP K=1 波次：解码槽按 4 槽分波（不足 4 补空闲 dummy 槽，位置 `dummy_pos` 每波 +2，`PROTO_DUMMY_CAP=1024` 自动 reset；8 并发为两波轮转）；每波 draft → `verify_pairs_step` → 逐槽接受/纠错 → `rollback_verify_keep`（dummy keep=2）→ accepted 槽合并批量 paste cell（kv-only，旧 `spec_pos`）→ anchor 取 verify multi 对应行、`spec_pos += accepted+1`。c=1 单活跃 slot0 用原 T=2 图 + legacy `mtp_layer`/`head_logits`/`rollback_after_verify`。
  - **simple-greedy 快路径**：Sampler `temperature<=0` 直接 `max_element`（top_k/top_p 不生效）；`temperature<=0 && repeat_penalty==1` 时 draft/verify 走 argmax API，全部输出缓冲持久复用（稳态波次零分配）；`repeat_penalty!=1`/非贪心整波回退完整 logits+Sampler（与 `--spec-k 0` 逐字符一致）。
  - **批量 prefill + 批量 warm**：每轮对每个未完成 prefill 的请求各推进一个 chunk（`PROTO_PREFILL_CHUNK=32`，R≤32；长 prompt 不饿死 decode），短 prompt 一轮全部完成；完成后按位置 t 跨槽批量 warm（kv-only，G≤8）并释放 `prompt_multi`。
  - **去零填/直接 argmax（7c）**：`run_rows`/`verify_pairs_step`/`mtp_cells_batch` 去 `assign(...,0)` 零填与局部 8MB/4MB 向量 move，resize-only 直写。
  - **T-43 正确性修复**：`plain_decode_step` 建立 `busy[nslots]`（全部 active 槽），width-8 padding 改全有或全无（尾槽任一 busy 则不做 padding，直接真实槽 eager）；plain pairs 加 `feed_pos+1>=max_seq_` → `mark_length` 守卫（与 spec 同口径）；`admit_pending` 对 `prompt_len>max_seq_` 直接返回空 `length`，不连坐其他请求。
  - 回退：`--spec-k 0`/`PROTO_SPEC_K=0` → plain 连续批处理；`--spec-k 2/3` → plain（旧语义，Engine 告警）；`PROTO_SCHED=0` 保留串行 SpecRunner；`PROTO_ACLGRAPH=0` eager；`PROTO_SCHED_TRACE=1` 可观测波次/接受/预填/预热。

## 3. 数值与质量门（T-42 + T-43 独立复验）

- **设备逐位（fresh `build_verify/libproto_core.a` 重编探针）**：t34 `correct` fail=0 28 PASS（G=1 S=2..32、G=8、动态槽、边界拒绝、bitwise=1）；t35 `all` pair env fail=0 35 PASS（pair 图 5000 ops，VERIFY G=1..4 maxabs=0、动态槽、rollback keep=[1,2,1,2]/全1 bitwise、plain-8 step_batch bitwise）；t36 `correct` fail=0 21 PASS（MTP batch/warm/head/reset bitwise）；t40 `correct` eager/pair env 各 34 PASS（argmax 与完整 logits 完全一致、rollback 逐位、预分配覆盖精确）。TP1 部分在 t34–t40 已覆盖正确性；T-42 另跑 `PROTO_TP=1` serve 快速冒烟通过。
- **基础回归**：`proto-ops-test ALL OK`、`proto-acl-test ALL OK`；`proto-fwd-test` device top1=11751 ` Paris`、`inc-vs-freshfull=0`、MTP K=1/2/3 `match=OK`（83.3/70.0/58.3%）；CPU 等价门通过。
- **Scheduler 独立正确性**：`t42_indep` spec vs plain 32/32 PASS（4 prompt × c=1/2/4/8、max_tokens=1/2/192、3 轮槽复用、非贪心 0.7、贪心+非贪心混合、Anthropic SSE、abort→health→followup）；`t42_longcheck2` plain/spec2 各 6/6 长 prompt 匹配参考 md5 `2151cf29b9`；`PROTO_DEVICE_MAX_SEQ=48` 下 plain c=2 200/done/length（21/18 字符）0 ERROR/0 fail_all；超长 prompt（100>48）并发则超长空 length、正常请求全等、仅 2 条 WARN；`t37_extra` spec 17/17、plain 10/10、spec2 4/4、dummy（cap=8）3/3、sched0 K1 7/7、K3 7/7；`t41_pen` 7/7；`one_smoke.sh` 9 PASS+1 SOFT+0 FAIL（SOFT 为既有 stop 参数不支持项；修复了工装 `len(chunks)` bug 后 abort 转 PASS）。
- **独立验收结论**：T-42（首轮）FAIL 仅因 1 阻塞缺陷（已修）与 1 边界；T-43（修复后 fresh 重编+复验）**PASS**（`scratch/t43_reverify_report.md`）。

## 4. 性能数据

### 4.1 设备微基准（TP2 中位，wall 含 staging/D2H）
| 项 | 7b 前 | 7b/7c 后 |
|---|---|---|
| `forward_rows` G=1 S=8/16/32 | 194/334/601 ms | **84.7 / 113.1 / 188.9 ms** |
| `forward_rows` G=4 S=8 | 691 ms | **199.9 ms** |
| pair-4 verify 图（G=4, S=2） | 15992 ops / 92–98 ms | **5000 ops / 78.6–83.4 ms**（argmax 版 81.7ms） |
| T=2 单槽图 | 4925 ops / 42–45 ms | **3999 ops / 41.8 ms** |
| plain-8 图 `step_batch B=8` | 14266 ops / 99.9 ms | **7784 ops / 91.7 ms** |
| verify eager G=4 | 224–257 ms | **136.8 ms** |
| MTP G=4 draft+logits / kv-only | 12.0 / 2.08 ms | **11.95 / 2.08 ms** |
| MTP warm 31 位置 G=1/2/4/8 | — | **41 / 48 / 70 / 108 ms** |
| 稳态 c=4 波次（trace） | 7b 104ms | **101ms** = draft 12 + verify 85 + paste 3 + rb 0 + overhead ~1（接受 89–92%） |
| 进程显存/rank | Core-1 12.8GB | **~13.4GB**（T-42 npu-smi 峰值 15.2GB/44.3GB） |

### 4.2 最终服务矩阵（fresh `build_verify`，T-43 独立复验）
**math1 等 token 口径（`WARMUP=1`，`ROUNDS="4 2 3 2"`，max_tokens=128，全部 ok_all=True，0 ERROR）**：

| c | rounds | reqs | TTFT 中位/p90 (ms) | TPOT 中位 (ms) | decode_agg | wall_agg (tok/s) | vllm 目标 wall / TTFT中位 / p90 |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 4 | **196.16 / 209.05** | 30.46 | 32.99 | **31.584** | 28.57 / 545.6 / 557.2 |
| 2 | 2 | 4 | **299.23 / 395.70** | 48.91 | 20.44 | **39.290** | 38.12 / 873.3 / 1249.9 |
| 4 | 3 | 12 | **503.88 / 794.64** | 47.48 | 21.06 | **78.278** | 74.08 / 1062.2 / 1399.0 |
| 8 | 2 | 16 | **919.39 / 1502.20** | 94.42 | 10.59 | **78.988** | 34.68 / 1214.5 / 1747.7 |

逐轮 wall aggregate：c1 32.18/31.48/31.32/31.38；c2 38.35/40.28；c4 77.44/78.26/79.15；c8 77.63/80.39 tok/s。`WARMUP` 请求不计入统计（首轮冷启动 TTFT 约 2.2s 为一次性图捕获/首次 op 初始化）。
**mix 短档（`WARMUP=0`，1×1×64 tokens，全部 ok_all=True/0 ERROR）**：TTFT 2194(冷)/300/475/875ms；wall 14.67/32.04/59.67/58.85；完整 mix 矩阵（T-42：TTFT 203.7/290.5/484.1/860.5；wall 27.41/33.44/57.36/61.40）。mix 的 c2/c4 数字低于 math1 因为 `math2`（What is 13*2? ~62 token 早停）与 `capital`（90 token）使 128-window 尾部稀疏，按内容 chunk/墙钟低估；等 token 公平比较用 math1。

## 5. 复现与验证资产

- 最终源码 md5（本地=远端，51 文件清单 `scratch/t43_local_md5.txt` == `t43_remote_md5.txt`）：
  `scheduler.cpp 1ec569d4bb73daf5f03268340dc29c75`、`scheduler.h 102737975c214524b92d1cb4dc470ca8`、`engine.cpp d29ee3e46f9983a2cd51f0256bcf0e20`、`engine.h fba018aaa79876e81c6eb1ae1ab76617`、`qwen4_device.cpp 02696880fe12c8324af64fa1ffa15b80`、`qwen4_device.h d910647b3fb9d3e406926c18ff472b3e`、`ascend_ops.cpp 065d6032eef60aa35aeca80216ee2207`、`ascend_ops.h d74aee06a57e83e0b43471e8700cdf7e`。
- 远端构建：CANN 9.3 set_env + 双自定义 OPP + `OMP_NUM_THREADS=16`；`cmake -S /root/llm/src/ascendllm -B build_verify -DCMAKE_BUILD_TYPE=Release && cmake --build build_verify -j8`（fresh 0 error）。
- 服务默认（调度器 + MTP K=1 + pair 图）：`proto-serve --model ...Q4_K_XL-00001-of-00002.gguf --device ascend --slots 8 --port <p>`；Engine 自动 `PROTO_GRAPH_SIZES=2,8`+`PROTO_PAIR_GRAPH=1`；回退 `--spec-k 0`（plain）。可选 env：`PROTO_PREFILL_CHUNK`(32)、`PROTO_DUMMY_CAP`(1024)、`PROTO_SCHED_TRACE`(0)。
- 验证脚本：本地 `scratch/t33_verify/`、`t37_ops/`、`t41_ops/`、`t42_verify/`、`t43_verify/`；远端 `/root/t33_verify/`、`/root/t42_verify/`、`/root/t43_verify/`。报告：`t33_*`、`t34_core1`、`t35_core2`、`t36_core3`、`t37_scheduler`、`t38_ops_probe`、`t39_core7b`、`t40_dev`、`t41_sched7c`、`t42_final_verify_report`（FAIL 首轮）、`t43_reverify_report`（**PASS**）、`t43_plain_fix_report`。

## 6. 残余瓶颈与后续建议

1. **pair-4 verify 图 replay ~83ms 占 c=4 波次 83%**：8 行 = 4 槽×2 token；MoE 路由（64 路 W4A8）+ GDN/QSA/head 权重读与小 M 计算为主，5000 节点已较初版减 68.7%。继续提速需 MoE W4A8/head 小 M 内核或 K=2 三 token 全宽 verify（需权衡 draft 链与接受率）。
2. **c=8 两波串行**：每迭代两波 pair-4，每波 ~100ms；math1 wall 79 tok/s 已 2.3× 基线，但 TPOT 94ms 较 c4 翻倍；可评估 width-8 plain 与 pair 动态切换（受 2 图限制）或多图重捕获策略。
3. **plain padding 处理**：T-43 修复后，尾槽被在途 prefill 占用时该迭代 plain 解码放弃 padding 回退 eager（正确性优先，长 prompt 并发 transient 性能略降）；若需恢复该场景 graph，可让 `step_batch` 接受任意槽映射或独立 dummy 池。
4. **超长 prompt（>max_seq）**：当前在 admission 等待空闲槽后返回空 length（正确但不连坐，仅 2 条 WARN）；可在入队即拒绝以减少等待。`prompt_len==max_seq_` 精确边界未单独实测。
5. **simple-greedy 条件**：`repeat_penalty!=1` 或温度>0 走完整 logits/fallback（正确，稳态波次慢 5–8ms）；后续可将惩罚/采样融合进设备 argmax 或投机拒绝采样。
6. **非阻塞审计项**：`qwen4_device.cpp:5036` 未用变量 `R` 警告 1 条；`NdView` 公共接口可加 offset/广播断言；`run_rows` 免零填依赖 TP 词表切分覆盖 `vocab_total`（当前成立）；长 prompt `prompt_multi` 峰值 P×32KB×并发（4096 时约 1GB 主机内存，warm 后释放）；NaN logits 未测。
7. **文档/知识**：`docs/BASELINE.md`、`docs/ARCHITECTURE.md`、`README.md` 已补 Phase 7 章节（本报告同步）；`docs/PROFILING.md`/`SMALL_OPS.md` 仍为早期硬件剖面资料。`D:\workspace\ascend\AGENTS.md` 仍为 Phase 6 旧状态（按工作区规则未获授权自动改写，候选更新为本报告 §0/§2 摘要与默认开关）。
