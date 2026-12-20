# ascendllm Phase 8 优化报告（2026-12-20，针对三项残余瓶颈）

## 0. 结论

Phase 7 遗留的三项瓶颈（pair-4 verify ~83ms/波、c=8 两波串行、plain 长 prompt 预填并发退化为旧 eager）均已完成优化，并在最终源码上通过独立验收 **T-47 PASS**（fresh `build_verify`，0 error，全部探针/正确性/矩阵通过，NPU 空载无残留）。约束不变：GGUF 直读、OpenAI + Anthropic API、分层可扩展；所有原有逐位门（t34/t35/t36/t40/t45/t47）保持 `maxabs=0`。

**最终等 token 性能（math1，`WARMUP=1`，`ROUNDS="4 2 3 2"`，`MAX_TOKENS=128`，全部 `ok_all=True`、0 ERROR）**：

| c | TTFT 中位/p90 (ms) | TPOT 中位/p90 (ms) | decode_agg (tok/s) | wall_agg (tok/s) | T-43 基线 wall | 提升 | vllm 基线（wall / TTFT mid / p90） |
|---|---|---|---|---|---|---|---|
| 1 | **194.37 / 199.76** | **29.37 / 29.59** | 34.07 | **32.60** | 31.58 | +3.2% | 28.57 / 545.6 / 557.2 |
| 2 | **290.68 / 385.29** | **43.00 / 44.58** | 23.26 | **44.48** | 39.29 | **+13.2%** | 38.12 / 873.3 / 1249.9 |
| 4 | **487.28 / 762.77** | **39.91 / 42.10** | 25.05 | **92.00** | 78.28 | **+17.5%** | 74.08 / 1062.2 / 1399.0 |
| 8 | **871.12 / 1431.01** | **75.82 / 79.75** | 13.23 | **97.38** | 78.99 | **+23.3%** | 34.68 / 1214.5 / 1747.7 |

- 四档 TTFT 中位/p90、TPOT、单路 decode、聚合 wall 全部超过 vllm-ascend310p 基线；c=4/8 wall 已分别达基线 1.24×/2.81×，c=8 TPOT 2.88× 快于基线。
- 完整 mix（`WARMUP=0`，math2/capital 早停尾部稀疏）：全部 `ok_all=True`，TTFT 202.8/301.4/481.9/860.6 ms，wall 27.35/34.86/**62.97**/**69.65**（较 T-43 +9.8%/+13.4% at c4/c8）。
- 与 Phase 6（c4 wall 35.7、TTFT 2.66s）相比：c4 wall 2.58×、TTFT 5.5× 改善；pack 图节点从 Phase 7 初版 15992 → 5000 → **4250**。

## 1. 三项残余优化明细

### 1.1 pair-4 verify 图：~83ms/波 → **72.2ms**（argmax 路径）
- **P0 设备侧 argmax（主要收益 -9~10ms）**：T-44 剖面显示 verify 波中 8MB fp32 写入/全 logits D2H（0.87ms）+ host 扫描（1.60ms）等实际约 9ms。改为在 head 输出（各 rank 本地 fp16 `logits_local`）后直接调用 `op_topk_last(k=2)`，仅 D2H 小 top-k 值/索引并在 host 按 `vocab_off` 合并；对同 rank tie（top1==top2）、NaN/Inf、越界/乱序做回退，`op_topk_last` 失败时自动回退旧的完整 logits 路径。`verify_pairs_step_argmax` / `mtp_cells_batch_argmax` 使用该路径；完整 API 保留不变。T-45/T-47 实测 `dev=1 fb=0`，10 组真实模型用例全部逐位/逐 token 一致。
- **P1 行 op 削减（bitwise 保持）**：
  - GDN 步级 compact/写回改用 strided-out `op_muls_v`/`op_cast_v`/`op_mul_v`（`ascend_ops` 现有 `NdView` 已支持，独立探针验证 ACLGraph 捕获与逐位）；pair GDN op 2104→**1564**，G4S8 3000→**2280**。
  - QSA pair attention 4 条 group 链合并为 `op_bmm(batch=G)` 3D batched 链（`nkv_l==1 && G>1`；G=1 与 TP1 `nkv_l=2` 走原路径逐位）；attention op 280→**70**，QSA 总 430→**220**，verify 图节点 5000→**4250**。
- **结果**：`verify_pairs_step_argmax`（pair 图）**72.23ms**（T-44 前 81.7ms；full 81.16ms）；c=4 稳态波次 trace verify ~75.5ms。
- **未变**：pair 图仍以 MoE W4A8 小 M、GDN/QSA/head 权重读为主要计算/带宽开销；P1 降 op 数未直接降低端到端 wall（计算/带宽为主），P0 是 wall 主收益。

### 1.2 c=8 两波串行：跨波批量 draft/paste
- **MTP 批量优化（T-45）**：MTP QSA 的 q/k compact、批量 RMSNorm、批量 rope BMM、单次 V compact+scatter、批量 gate 与 eh stack-add 3D 广播；MTP G4 draft+argmax **12.9→6.53ms**（full 11.07ms），kv-only 2.08→**1.80ms**；MTP op 161→**128**（kv-only 66→**39**）。
- **调度器跨波重构（T-46）**：`process_spec_waves` 三阶段：
  1. Phase A：本轮所有波的真实槽（≤8）**一次** `mtp_cells_batch_argmax`（G≤8），draft_multi 行按槽保存；
  2. Phase B：逐波 pair-4 padded verify / 接受纠错 / rollback / anchor/pos 更新（顺序语义不变，trace 显示 2 波 verify）；
  3. Phase C：所有 accepted 且未 done 槽**一次** kv-only paste（G≤8）。
- **结果**：c=8 每迭代由 ~200ms → **~160ms**（trace：draft G=8 med 9ms + wave0 ~76 + wave1 ~71 + paste G=8 med 2ms）；math1 c8 wall 78.99→**97.38**（+23.3%），TPOT 94.4→**75.8ms**，TTFT 919→**871ms**；mix c8 wall 61.4→**69.65**。c=4 单波沿用同一流程（draft G4 8ms + verify 75.5 + paste 2 ≈ 86ms/迭代）。

### 1.3 plain 长 prompt 预填并发回退：不再用旧 `_B` eager
- `plain_decode_step` 在 width-8 identity padding 不可用（尾槽 busy/非 packed）时，改调设备行批量 eager `forward_rows(slots_real, 1, tokens, positions, all_logits=true)`（7b 全批量化行 body，动态槽，逐位等于旧路径）；保留满宽 packed `0..7` 走 width-8 图（`full_graph`，避免 B=8 误入 eager）、尾槽空闲时 dummy padding 图、busy[] 与 `max_seq_` 守卫。
- **实测 fallback 单步**（旧 `step_batch` eager → 新 `forward_rows`）：B=1 77→**70ms**（-9%）、B=2 91.5→**79ms**（-14%）、B=3 103→**85ms**（-17.5%）、B=6 141→**91ms**（-35.5%）；满宽 B=8 保持 width-8 图 ~90ms（`plain B=8 graph=8`）。
- **正确性**：T-42/T-43 独立套件复跑全通过：`t42_indep` 32/32、`t42_longcheck2` plain/spec2 6/6（`match_ref` 恢复参考 md5 `2151cf29b9`）、`t42_maxseq`/超长 100-token 并发（超长空 length 不连坐，0 ERROR）、`t42_mixedlong` 4/4、`t42_indep` plain c4/c8 长 prompt 全等。

## 2. 独立验收与回归（T-47 PASS）

- **最终源码 md5（本地=远端 51 文件）**：`qwen4_device.h 7b5116f3f82d242279ef3bcf0a39120d`、`qwen4_device.cpp 7f3b095ef51efde29b9c376ca506658f`、`ascend_ops.h d74aee06a57e83e0b43471e8700cdf7e`、`ascend_ops.cpp 065d6032eef60aa35aeca80216ee2207`、`scheduler.cpp c7fe0c7af9082f0db86d26f7540edd6f`、`scheduler.h deec3e2de97640d23b0dd4543c5069b9`、`engine.cpp d29ee3e46f9983a2cd51f0256bcf0e20`、`engine.h fba018aaa79876e81c6eb1ae1ab76617`。
- **构建**：fresh `build_verify` 0 error（64 条既有 warning；1 条新非阻塞为 `qwen4_device.cpp:5036` 未用变量 `R`），`proto-serve md5 4073e039…`。
- **基础回归**：`proto-ops-test ALL OK`、`proto-acl-test ALL OK`、`proto-fwd-test` CPU+device（top1=11751 ` Paris`、`inc-vs-freshfull=0`、MTP K=1/2/3 match=OK 83.3/70.0/58.3%）。
- **设备探针（重链接新 lib）**：t34 `correct` 28 PASS（逐位）；t35 `all` pair28 35 PASS（图 4250 ops、eager/full verify 80.36ms、rollback bitwise）；t36 `correct` 21 PASS；t40 eager/pair 各 34 PASS；t45 `unit` 7 PASS/`ops` PASS/`correct` 27 PASS（设备 argmax tie/NaN/乱序/越界回退、`dev=1 fb=0`、MTP/rollback/KV 状态逐位；`perf` pair verify argmax **72.23ms**，full 81.16；MTP argmax 6.53 / full 11.07 / kv-only 1.80ms）；TP=1 `correct` 27 PASS。
- **Scheduler 正确性**：`t42_indep` 32/32（spec vs plain 逐字符）；`t42_longcheck2` plain/spec2 各 6/6；`t42_maxseq`/超长 100-token 并发 200/done/length、0 ERROR/仅 2 WARN；`t42_mixedlong` 4/4；`t37_extra` spec 17/17、plain 10/10、spec2 4/4、dummy(8) 3/3、sched0 K1/K3 各 7/7；`t41_pen` 7/7；`one_smoke` 9 PASS+1 SOFT+0 FAIL；`PROTO_ACLGRAPH=0` spec/plain 短 smoke 一致；**T-47 自写批处理专项** c5/6/7 非整波、c=6 早停混合波、c=8 3 轮 96 token 槽复用轮换 **26 PASS/0 fail**；trace `simple=1` 170/170，draft G=8 med 9ms、paste G=8 med 2ms，接受率 441/499=88.4%。
- **资源**：峰值进程显存约 13.2GB/卡（设备总 15.2GB/44.3GB）；结束后 `npu-smi` 空载、无残留 serve/探针。

## 3. 残余瓶颈与风险

1. pair verify argmax ~72ms/波仍是主瓶颈（MoE W4A8 routed ~64 路/layer、GDN/QSA/head 小 M 权重读占主体）；更深的改善需要自定义 MoE/head 小 M 内核（如 N 分块/更多并行核）或 K=2 全宽验证权衡。
2. c=8 两波 verify 串行仍在（~160ms/迭代）；若要再提升需 width-16 单图（当前 TP=2 2 图上限/事件约束）或动态释放/重捕获图（driver 风险未验证）。
3. plain 回退在尾槽 busy 时仍为 `forward_rows` eager（比图慢，B=3 约 85ms）；彻底并图需动态槽 plain 图（需额外物理 dummy 状态槽，约 +0.5–1GB/卡），未做。
4. 审计非阻塞项（T-47）：`merge_topk_argmax` 未校验 idx1 越界（[0,vocab) 由 topk 保证，但可加防御断言）；`simple_all` 整批门控使混合 simple/penalty 波放弃部分 argmax 收益；`PROTO_PROFILE` 与 `prompt_len==max_seq_` 精确边界未跑；TP1 仅正确性无性能；`qwen4_device.cpp:5036` 未用变量警告；`capital` prompt 输出与旧基线一致（run-together，非缺陷）。
5. 文档/知识：本报告与 `t47_final_verify_phase8.md` 为最终依据；`docs/BASELINE.md`/`ARCHITECTURE.md`/`README.md` 已更新 Phase 8 数据；`D:\workspace\ascend\AGENTS.md` 仍为 Phase 6 旧描述（按工作区约定未获授权自动改写，候选更新为 Phase 8 最新指标与默认开关）。

## 4. 验证资产

- 报告：`scratch/t44_diag_report.md`、`t45_phase8b_report.md`、`t46_sched8c_report.md`、`t47_final_verify_phase8.md`（**PASS**）、本报告 `optimization_report_phase8.md`；历史：`optimization_report_phase7.md`、`t42_final_verify_report.md`、`t43_reverify_report.md`。
- 脚本/日志：本地 `scratch/t42_verify/`、`t43_verify/`、`t45_*`、`t46_*`、`t47_verify/`；远端 `/root/t45_ops/`、`/root/t46_ops/`、`/root/t47_verify/`、`/root/t47_ops/`；复现矩阵 `/root/t33_verify/serve_matrix.sh`（`PROFILE=math1 WARMUP=1 ROUNDS="4 2 3 2" MAX_TOKENS=128`）。
