# Baseline record — aerinfer-ascend

## 2026-12-22 Round 2 深化调优记录（Prefill & 并发 Decode 专项 — W4A8 v5c 流水线 + 融合算子包 + 16 槽位解锁）

> 以下内核级微基准与 35B 全量无损门禁均为同机实测通过；端到端 `aerinfer-serve` 16 槽位全矩阵压测因容器内 NPU PCIe 驱动出现内核 D 态阻塞（`devdrv_sync_non_trans_msg_send`，需宿主机侧复位 NPU）暂挂，待宿主机复位 NPU 后可直接执行 `/tmp/bench_round2.py` 与 `/tmp/start_prod_8008.sh`。

### 实测内核级收益（独立探针，同机 A/B）

1. **W4A8 v5c 自定义 OPP 算子升级**（`native_int4_schedule.h` + `qwen_w4_a8_int4_matmul_v310.cpp`）：
   - **彻底修复 `MAX_ROUTES=256` AI Core 标量栈溢出（原 `361001` 异常）**：将 `ProcessRoutes` 与 `ProcessGrouped` 拆分为 `noinline` 并压缩路由索引数组为 `uint16_t` / `int32_t`（栈帧 `12.3 KB → ~3 KB`），跳过有效行冗余清零。
   - **单次 184 / 256 路由实测（`w4a8_probe_v5` vs 2-chunk 拆分，全 `mismatches=0, maxabs=0`）**：
     - G128 无损：`dec_gu_184` `91.6 → 84.7 ms`（**1.08×**），`dec_gu_256` `127.4 → 111.7 ms`（**1.14×，-15.7 ms**），`dec_dn_256` `46.6 → 44.5 ms`（**1.05×**）。
     - PerChan：`dec_gu_184` `50.7 → 45.2 ms`（**1.12×**），`dec_gu_256` `63.6 → 59.4 ms`（**1.07×**），`dec_dn_256` `37.1 → 36.0 ms`。
   - **Prefill K-group 双缓冲流水 + `ProductPair` + 64-lane 向量化 + `b1_` 跨专家双缓冲**：
     - **严格无损 G128**：`pf_gu_16k` **`519.2 → 392.9 ms`（-126.3 ms/chunk，1.32× vs v4 / 1.91× vs 原始）**，`pf_dn_16k` `276.0 → 272.2 ms`；合计 **`795.2 → 665.1 ms`（-130.1 ms/chunk）**。
     - **Opt-In PerChan**：`pf_gu_16k` **`214.2 → 173.4 ms`（-40.8 ms，4.34× vs 原始）**，`pf_dn_16k` 升级 `Schedule<32, 256, CHANNEL_ACCUM=true>` **`256.9 → 178.3 ms`（-78.6 ms，2.85× vs 原始）**；合计 **`471.1 → 351.7 ms`（-119.4 ms/chunk）**。
2. **Prefill & 并发 Decode 融合算子包**（`kernels/{hc_fused,gdn_fused,qsa_moe_fused}.cpp` → `/root/llm/build-ascend310p-native/artifacts/*.o`，独立探针全部 `mism=0, maxabs=0` 逐位一致）：
   - `moe_weighted_combine_indexed_f16`（消除 40 层 `op_index_select_rows` unpermute 5.12 GB DDR 流量）：`57.9 → 25.3 ms`（**2.29×，-32.6 ms/chunk**）。
   - `qsa_kv_gather_i8_f16`（单遍 ping-pong 替代 6 个 ACLNN op，减少 50 个图节点）：`pf_4k_deq` `3.8 → 1.2 ms`（**3.17×**），`dec_G8_512` `3.3 → 1.0 ms`（**3.45×**），`dec_G16_512` `5.7 → 1.7 ms`（**3.35×**）。
   - `gdn_out_norm_z_transposed_f16`（直读 WY `[16, T_wy, 128]` 消除 30×64 MB 转置）：`29.8 → 26.3 ms`（**1.13×**）。
   - `gdn_alt_snap_f16`（8 核 ping-pong 状态快照）：`G=8` `10.4 → 9.3 ms`（**1.12×**），`G=16` `15.9 → 15.3 ms`（**1.04×**）。
   - `hc_fused.o` v3（`hc_write_fused_f16` 纯 FP16 跳过 2×8192 Cast）：`stack=0`（逐位一致），`TB=16` `2.53×`。
   - 证伪未合入：`moe_gather_packed_x_f16`（`19.7 vs 18.4 ms`, `0.93×`），按 A/B 门禁保持原 ACLNN 路径。
3. **16 槽位与单轮并发 Decode 架构解锁**（`qwen4_device.h`、`qwen4_device.cpp`、`scheduler.cpp`）：
   - `kMaxSlots = 16`、`kAltGroups = 16`、`kAltMaxSnaps = 32`、`kMaxRowsPerChunk = 32`（单轮 `quad-8` 256 路由 & 单轮 `pair-16` 256 路由，每层少 3 次算子发射，图节点再降 120+）、`valid_pair_g` 增 `G == 16`、`gdn_conv1d_alt_f16` 扩至 `G <= 16`、`advance_prefill_batch` 上限升至 16。
4. **严格无损门禁验收（`build_wire` 全部 PASS）**：
   - `aerinfer-ops-test` / `aerinfer-acl-test` / `aerinfer-feat-test`：全部 PASS。
   - 35B `aerinfer-fwd-test`（TP=2 INT8 KV）：`top-1 = 11751 ' Paris'`、`T=2 inc-vs-freshfull=0 OK`、`MTP K=1/2/3 match=OK`（83.3% / 70.0% / 58.3%）。

---

## 2026-12-22 深度调优记录（Ascend 310P3×2，L4 融合算子 + W4A8/SwiGLU 重写 + L3 无损前缀水合）

> 本节为最新权威实测基线（基于 `d7a4804` / `build_wire`，2× Ascend 310P3 + Kunpeng-920 96C + CANN 9.3.0-beta.2，`Qwen4-35B-A3B-UD-Q4_K_XL`，`--tp 2 --kv-dtype int8 --aclgraph 1 --spec-k 1 --slots 8 --max-seq 65536`，`PROTO_PREFILL_CHUNK=2048`）。所有数据均为同机同配置实测，0 ERROR；默认路径严格无损。

### 端到端实测对比（基线 vs 无损默认 vs opt-in `W4A8-PerChan`）

| 负载 | 冻结基线（Stage 0） | **无损默认（调优后）** | **Opt-In 有损（`PROTO_MOE_W4_PERCHAN=1`）** | 加速比（无损 / 有损） |
|---|---:|---:|---:|---|
| **冷 Prefill 2K** | `3088.2 ms` (`661.6 tok/s`) | **`1950.3 ms` (`1047.5 tok/s`)** | — | **1.58×** |
| **冷 Prefill 4K** | `5928.5 ms` (`690.4 tok/s`) | **`3704.1 ms` (`1104.2 tok/s`)** | **`3030.1 ms` (`1349.8 tok/s`)** | **1.60× / 1.96×** |
| **冷 Prefill 8K** | `11731.1 ms` (`698.4 tok/s`) | **`7254.4 ms` (`1128.1 tok/s`)** | **`5869.8 ms` (`1394.3 tok/s`)** | **1.62× / 2.00×** |
| **冷 Prefill 32K** | `49963.6 ms` (`655.7 tok/s`) | **`32227.3 ms` (`1016.2 tok/s`)** | — | **1.55×** |
| **冷 Prefill `c=4×4K`** | `~699 tok/s` | **`1012.1 tok/s`** | — | **1.45×** |
| **峰值 `chunk=2048`** | `2858 ms` (`716 tok/s`) | **`1751 ms` (`1169.9 tok/s`)** | **`1422 ms` (`1440.0 tok/s`)** | **1.63× / 2.01×** |
| **热前缀缓存 4K（Host RAM，逐位一致）** | `5928.5 ms` | **`28.1 ms`（H2D `10.1 ms`）** | — | **211.0×**（较新冷算 132.3×） |
| **多轮部分前缀 4K System+新提问（逐位一致）** | `6365.6 ms` | **`299.5 ms`（4096/4178 命中，H2D `16.4 ms`）** | — | **21.3×** |
| **热前缀缓存 32K（Host RAM，逐位一致）** | `49963.6 ms` | **`81.8 ms`（H2D `37.4 ms`）** | — | **610.8×**（较新冷算 393.2×） |
| **跨重启磁盘水合 32K（逐位一致）** | `49963.6 ms` | **`400.1 ms`（H2D `37.8 ms`）** | — | **124.9×**（较新冷算 80.4×） |
| **Decode `c=1`（math 128 tok）** | `18.90 ms` (`52.90 tok/s`) | **`16.46 ms` (`60.76 tok/s`)** | **`13.19 ms` (`75.83 tok/s`)** | **1.15× / 1.43×** |
| **Decode `c=2`（聚合）** | `24.09 ms` (`83.03 agg`) | **`21.82 ms` (`91.65 agg`)** | — | **1.10×** |
| **Decode `c=4`（聚合）** | `29.31 ms` (`136.48 agg`) | **`26.48 ms` (`151.08 agg`)** | **`21.58 ms` (`185.34 agg`)** | **1.11× / 1.36×** |
| **Decode `c=8`（聚合，`quad-8`）** | `44.05 ms` (`181.59 agg`) | **`40.81 ms` (`196.02 agg`)** | **`32.27 ms` (`247.87 agg`)** | **1.08× / 1.37×** |
| **ACLGraph 算子数（`T=5` / `quad-4` / `mtp-1`）** | `3796 / 3882 / 111` | **`2019 / 2135 / 78`** | **`2019 / 2135 / 78`** | **-46.8% / -45.0% / -29.7%** |

### 核心优化项与回退开关

1. **W4A8 MoE & SwiGLU 自定义 OPP 算子重写**（`/root/llm/build-ascend310p-native/community/csrc/gmm/`）：
   - `SwiGLU-Pack-v1`：B=16 连续批路径，`pf_swp_16k` `3.305 → 0.959 ms`（**3.44×**，`mismatches=0`）。
   - `W4A8-v3-G128`（默认严格无损）：补齐 Qwen4 TP=2 显式模板（`<16,64>`/`<16,256>`/`<64,64>`/`<32,256>`）、`Axpy` + 偏置外提，`pf_gu_16k` **1.46×**、`pf_dn_16k` **1.82×**。
   - `W4A8-v4-PerChan`（**opt-in 有损高速档**，`PROTO_MOE_W4_PERCHAN=1`，默认 `0`）：`CHANNEL_ACCUM=true` Cube INT32 全 K 累加，`pf_gu_16k` **3.55×**、`pf_dn_16k` **1.98×**、Decode **1.76×–2.02×**；数学/代码/事实 3/3 正确。
2. **四个自研 `dav-m200` 融合 Ascend C 内核模块**（`kernels/{hc_fused,gdn_fused,qsa_moe_fused}.cpp` → `/root/llm/build-ascend310p-native/artifacts/*.o`）：
   - `hc_fused.o` v2（ping-pong 双缓冲，回退 `PROTO_HC_FUSED=0`）：HC `TB=2048` **2.24×**、`TB=16` **2.50×**。
   - `gdn_fused.o` v2（直读 `qkvz_out` + `gdn_conv1d_alt_f16`，回退 `PROTO_GDN_FUSED=0`）：消除 `op_muls_v` 拷贝与 ~480 个 `quad-4/8` 图节点。
   - `qsa_moe_fused.o`（回退 `PROTO_QM_FUSED=0`）：融合 QSA Q/K/V split + RMSNorm + **256 KB 紧凑 RoPE**（取代 512 MB H2D + 20 个 `256×256` BMM，`staging` **11.5×**，`qsa_dense` **5.05×**）、QSA gate×sigmoid、MoE 共享专家 SwiGLU、双缓冲 `moe_weighted_combine_f16`（`moe_cb` **3.08×**），并 96 核 OpenMP 并行化 `fill_ple_host`。
3. **L3 严格无损 Host-RAM 前缀缓存与磁盘会话水合**（`include/proto/models/qwen4_device.h`、`src/models/qwen4_device.cpp`、`src/runtime/scheduler.cpp`）：
   - 完整双卡槽位状态镜像（QSA KV + GDN conv/delta + PLE hist + MTP KV + `last_logits`/`spec_anchor`），支持精准命中、chunk=2048 边界多轮部分前缀命中与 `PROTO_HYDRATION_DIR` 原子落盘跨重启水合；回退开关 `PROTO_PREFIX_CACHE=0`，容量 `PROTO_PREFIX_CACHE_MB`（默认 32 GiB）。
4. **已证伪 / 保持关闭项**：
   - `PROTO_HCCL_OVERLAP=1`：ABBA 实测更慢（`2891–2902 ms` vs `2871–2876 ms`）且 `maxabs=2.316`，保持 `0`。
   - `PROTO_SPEC_LOSSY_G=1.0`（CPU 全词表 D2H 宽松验证）：全词表 `[T, 248320]` D2H + CPU 扫描开销大于接受率收益（`16.51 ms` vs `13.19 ms`），默认关闭（`0`）。
   - 路由 W4A8 `kMaxRowsPerChunk=32`（`>128` routes）：触发 AI Core 标量栈异常 `361001`，锁定 `kMaxRowsPerChunk=16`。

### 正确性验收（默认无损配置）

- `aerinfer-ops-test` / `aerinfer-acl-test` / `aerinfer-feat-test`：全部 PASS。
- `aerinfer-fwd-test`（`PROTO_DEVICE=ascend PROTO_TP_SIZE=2 PROTO_KV_DTYPE=int8`）：`top-1 = 11751 ' Paris'`、`multi-token T=2 = 0 OK`、`MTP K=1/2/3 match=OK`（83.3% / 70.0% / 58.3%）。
- 4K/32K Host-RAM 缓存与跨重启磁盘水合：`bit_exact=True`，0 ERROR。

---

## Phase 8 当前生产状态（2026-12-20，历史基线）

> 本节为当前权威基线（Phase 8，T-47 独立验收 PASS）；下方保留 Phase 7/历史记录。完整报告：`docs/reports/optimization_report_phase8.md`、`t47_final_verify_phase8.md`（`docs/reports/`）。

- 相对 Phase 7 的三项优化：① pair-4 verify argmax 波次 **72.2ms**（原 ~83ms；设备 topk(k=2)+小 D2H 替代全 logits D2H+host 扫描，图形节点 5000→**4250**；GDN op 2104→1564，QSA attention 280→70，MTP G4 argmax 6.53ms/kv-only 1.80ms）；② c=8 跨波批量 draft（G≤8 一次）+ 合并 paste（G≤8 一次），迭代 ~200→**160ms**；③ plain 尾槽 busy 回退由旧 `_B` eager 改为行批量 `forward_rows`（B=3 103→85ms，B=6 141→91ms，满宽仍走 width-8 图）。
- 最终性能（fresh `build_verify`，T-47，math1 等 token，`WARMUP=1`，`ROUNDS="4 2 3 2"`，`MAX_TOKENS=128`，全部 `ok_all=True`、0 ERROR）：

| c | TTFT 中位/p90 (ms) | TPOT 中位/p90 (ms) | decode_agg (tok/s) | wall_agg (tok/s) | vllm 基线 wall / TTFT中位 / p90 |
|---|---|---|---|---|---|
| 1 | **194.37 / 199.76** | **29.37 / 29.59** | 34.07 | **32.60** | 28.57 / 545.6 / 557.2 |
| 2 | **290.68 / 385.29** | **43.00 / 44.58** | 23.26 | **44.48** | 38.12 / 873.3 / 1249.9 |
| 4 | **487.28 / 762.77** | **39.91 / 42.10** | 25.05 | **92.00** | 74.08 / 1062.2 / 1399.0 |
| 8 | **871.12 / 1431.01** | **75.82 / 79.75** | 13.23 | **97.38** | 34.68 / 1214.5 / 1747.7 |

  - 四档 TTFT/TPOT/decode/wall 全部超过 vllm 基线；完整 mix（WARMUP=0，早停尾部稀疏）全部 ok_all=True，TTFT 202.8/301.4/481.9/860.6ms，wall 27.35/34.86/62.97/69.65（c4 +9.8%、c8 +13.4% vs T-43）。稳态 c4 波次 ~86ms（draft 8 + verify ~75 + paste 2）；c8 迭代 ~160ms；接受率 88.4%（dry 441/499）。显存峰值 ~13.2GB/卡（设备总 15.2/44.3GB）。
- 验收（T-47 PASS，fresh build 0 error/64 既有 warning）：`proto-ops-test`/`proto-acl-test ALL OK`；`proto-fwd-test` CPU+device Paris 11751/`inc-vs-freshfull=0`/MTP K=1/2/3 83.3/70.0/58.3%；t34/t35/t36/t40/t45 重链接探针全 fail=0 逐位（t35 pair28 4250 ops，verify argmax 72.23ms，设备 topk `dev=1 fb=0`，tie/NaN/乱序/越界回退）；`t42_indep` spec vs plain 32/32；`t42_longcheck2` plain/spec2 6/6；`t42_maxseq`/超长 100-token 并发 200/done/length 0 ERROR/仅 2 WARN；`t37_extra` spec 17/plain 10/spec2 4/dummy 3/sched0 7+7；`t41_pen` 7/7；`one_smoke` 9 PASS+1 SOFT+0 FAIL；`PROTO_ACLGRAPH=0` spec/plain smoke 一致；T-47 自写 c5/6/7、c6 早停、c8 3轮96token 槽复用 26 PASS/0 fail；trace simple=1 170/170、draft G=8 9ms/paste G=8 2ms、接受率 88.4%；结束 NPU 空载。
- 源码 md5（本地=远端）：qwen4_device.h `7b5116f3f82d242279ef3bcf0a39120d`、qwen4_device.cpp `7f3b095ef51efde29b9c376ca506658f`、ascend_ops.h `d74aee06a57e83e0b43471e8700cdf7e`、ascend_ops.cpp `065d6032eef60aa35aeca80216ee2207`、scheduler.cpp `c7fe0c7af9082f0db86d26f7540edd6f`、scheduler.h `deec3e2de97640d23b0dd4543c5069b9`、engine.cpp `d29ee3e46f9983a2cd51f0256bcf0e20`、engine.h `fba018aaa79876e81c6eb1ae1ab76617`。
- 建议后续：pair verify 72ms 仍以 MoE W4A8 小 M/GDN/QSA/head 权重读为主（需内核层）；c8 两波仍串行；plain 回退可进一步做动态槽 plain 图（需额外 dummy 状态槽）。

---

## Phase 7 生产状态（2026-12-19，历史基线）

> 保留 Phase 7（T-43 PASS）记录；当前以 Phase 8 为准。完整报告：`docs/reports/optimization_report_phase7.md`（`docs/reports/optimization_report_phase7.md`）与 `docs/reports/t42_final_verify_report.md` / `t43_reverify_report.md`（独立验收 PASS）。

- 环境：Ascend 310P3 ×2（aarch64 openEuler，HBM 44GB/卡，CANN 9.3.0-beta.2，双自定义 OPP，`OMP_NUM_THREADS=16`，TP=2 行切分）。模型 `Qwen4-35B-A3B-UD-Q4_K_XL` 双分片，GGUF 直读 qwen4exp（`qwen4_moe_text`，hidden 2048，vocab 248320，40 层 + MTP blk.40）。
- API：OpenAI `/v1/chat/completions`（流式/非流式）+ Anthropic `/v1/messages`（SSE）；`--spec-k` 默认 1（调度器多槽 MTP K=1），`--spec-k 0` plain 连续批处理，`--spec-k 2/3` 调度器 plain / `PROTO_SCHED=0` 串行 SpecRunner。
- 架构：`DeviceQwen4Executor` 多槽设备执行器（`--slots` 默认 8） + 连续批处理 `Scheduler`。默认图桶 `PROTO_GRAPH_SIZES=2,8` + `PROTO_PAIR_GRAPH=1`：2 = 单槽 T=2 verify 图（c=1），8 = pair-4 动态槽 verify 图（4 槽×2 token=8 行，4 组 alt 回滚）。`--spec-k 0` 回退 `1,8` plain。新增 `forward_rows` 行批量 prefill、`verify_pairs_step(_argmax)`、`rollback_verify_keep`、`mtp_cells_batch(_argmax)`、`mtp_reset_slot`；Ascend ops 增 `op_index_select_rows`、`op_scatter_nd_update_fp32` 与 `NdView` strided/3D 广播批量封装。
- 性能（独立 fresh `build_verify`，math1 `WARMUP=1`、`ROUNDS="4 2 3 2"`、`MAX_TOKENS=128`；全部 `ok_all=True`、0 ERROR）：

| c | TTFT 中位/p90 (ms) | TPOT 中位 (ms) | 单路/聚合 decode (tok/s) | wall 聚合吞吐 (tok/s) | vllm-ascend310p 目标 wall / TTFT |
|---|---|---|---|---|---|
| 1 | 196.2 / 209.1 | 30.46 | 32.99 / 32.99 | **31.58** | 28.57 / 545.6 |
| 2 | 299.2 / 395.7 | 48.91 | 20.44 / 20.44 | **39.29** | 38.12 / 873.3 |
| 4 | 503.9 / 794.6 | 47.48 | 21.06 / 21.06 | **78.28** | 74.08 / 1062.2 |
| 8 | 919.4 / 1502.2 | 94.42 | 10.59 / 10.59 | **78.99** | 34.68 / 1214.5 |

  - 四档 TTFT 中位/p90 与聚合吞吐全部达标；c=8 TPOT 优基线 2.3×。mix（math1/math2/capital；math2/capital 早停尾部稀疏）无 warmup 矩阵 wall 27.41/33.44/57.36/61.40，全部 `ok_all=True`。无 warmup math1（含首轮冷启动）wall 27.51/39.78/81.27/82.01；逐轮稳态 c=1 31.3–32.2 tok/s。
  - 设备微基准：`forward_rows` G=1 S=32 188.9ms（前 601ms）、G=4 S=8 199.9ms（前 691ms）；pair-4 verify 图 5000 ops / 78.6–83.4ms；T=2 图 3999 ops / 41.8ms；plain-8 图 7784 ops / 91.7ms；MTP G=4 draft 11.95ms / kv-only 2.08ms；MTP warm G=8 31 位置 108ms；稳态 c=4 波次 ~101ms（draft 12 + verify 85 + paste 3 + rb 0）。显存/rank ≈13.4GB（npu-smi 峰值 15.2GB/44.3GB）。
- 正确性门：`proto-ops-test ALL OK`、`proto-acl-test ALL OK`；`proto-fwd-test` device/CPU top1=11751 ` Paris`、`inc-vs-freshfull=0`、MTP K=1/2/3 match=OK（83.3/70.0/58.3%）；4 组设备探针（t34/t35/t36/t40）重链接 `build_verify` 后 fail=0、全 bitwise；Scheduler spec vs `--spec-k 0` 独立逐字符 32/32 PASS（含长 prompt/槽复用/非贪心/混合/Anthropic/abort）；`PROTO_DUMMY_CAP=8`、`PROTO_SCHED=0`、`--spec-k 2/3` 回退、`PROTO_DEVICE_MAX_SEQ=48` 边界（0 ERROR/0 fail_all）通过；`one_smoke.sh` 9 PASS+1 SOFT+0 FAIL。独立验收 T-43 PASS（T-42 发现的 plain padding 重置在途预填槽与 max_seq 守卫缺失已修复并复验）。
- 复现：
```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export OMP_NUM_THREADS=16
cmake -S /root/llm/src/ascendllm -B /root/llm/src/ascendllm/build_verify -DCMAKE_BUILD_TYPE=Release
cmake --build /root/llm/src/ascendllm/build_verify -j8
# 服务（默认 2,8 + pair graph，调度器 8 槽，MTP K=1）
/root/llm/src/ascendllm/build_verify/proto-serve --model /root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device ascend --slots 8 --port 8008
# 矩阵：ROUNDS="4 2 3 2" MAX_TOKENS=128 PROFILE=math1 WARMUP=1 /root/t33_verify/serve_matrix.sh <tag> <port>
```
- 可选环境：`PROTO_PREFILL_CHUNK`(32)、`PROTO_DUMMY_CAP`(1024)、`PROTO_SCHED_TRACE`(0)、`PROTO_SPEC_K`(1)、`PROTO_GRAPH_SIZES`(调度器+spec1 默认 2,8 其余 1,8)、`PROTO_PAIR_GRAPH`(自动 1/0)、`PROTO_SCHED`(1)、`PROTO_ACLGRAPH`(1)。

---

## 基本信息（2026-12-18 历史）

- 日期：2026-12-18
- 引擎：aerinfer-ascend（2026-12-21 由 ascendllm 重命名，2026-12-18 由 prototype-ascend310p 重命名；本地 `D:\workspace\ascend\aerinfer-ascend`，远端 `/root/llm/src/aerinfer-ascend`）
- 模型与量化：Qwen4-35B-A3B，`Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`（双分片，912 tensors，混合量化）
- 平台：aarch64 openEuler，96 核 CPU，2× Ascend 310P3（npu-smi 显示每卡 HBM 约 44 GB），CANN 9.0.1，OpenMP 16 线程
- 运行参数：chunk 不分块（一次 forward 整条 prompt）；无投机（MTP 未用）；增量解码（QSA KV + GDN state + PLE conv 历史）；greedy 采样
- 负载：prompt `"The capital of France is"`（5 tokens，含 BOS）；`proto-bench --decode 4 --runs 2 --warmup 1`
- 是否允许有损：CPU 为参考实现；device 用 fp16 cube 有约 1e-2（logits）容差，top-1 必须一致

## 调优结果（2026-12-18）

集成后的最终验收在 `/root/llm/src/ascendllm`（当时目录名 `prototype-ascend310p`，2026-12-18 重命名）上进行（本地与远端源码/文档/CMakeLists 含 third_party 共 50 个文件 md5 一致；删旧 build 后 `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8` 成功，16 条 warning 全部来自未改动的 `kv_cache.cpp`/`http_server.cpp`/`fwd_test.cpp` 既有代码，改动文件零新增 warning）。对照方式：A = 同步前旧基线二进制（临时副本 `/tmp/old_proto_bench`，已清理），B = 集成后 `build/proto-bench`；同机同场、在进程间互斥锁内交错运行（测量时用 `flock /tmp/pa_bench.lock`，锁文件为临时文件，已清理；A1/B1/B2/A2/A3/B3），`OMP_NUM_THREADS=16`，prompt `"The capital of France is"`。

### 集成前后对照（本次实测）

| 指标 | 旧基线 A | 调优后 B | 变化 | 口径与样本 |
|---|---:|---:|---:|---|
| device warm prefill | 2.777 s | **1.889 s** | -32.0%（1.47x） | `--device ascend --decode 4 --runs 2 --warmup 1`，各 3 轮取中位；A 2.926/2.767/2.777，B 1.885/1.889/1.910 |
| device warm decode | 757.4 ms/tok | **526.2 ms/tok** | -30.5%（1.44x） | 同上；A 807.7/757.4/742.6，B 529.2/515.7/526.2 |
| device 冷启动首次 forward | 11.094 s | **3.796 s** | -65.8%（2.92x） | `--device ascend --decode 0 --runs 1 --warmup 0` 新鲜进程 A B B A A B；A 11.275/10.997/11.094，B 3.747/3.796/3.822 |
| CPU warm prefill | 4.937 s | **1.982 s** | -59.9%（2.49x） | `--device cpu --decode 4 --runs 2 --warmup 1`，各 1 轮（各 2 runs 中位）；A 4.973/4.901，B 2.009/1.954 |
| CPU warm decode | 1414.3 ms/tok | **537.0 ms/tok** | -62.0%（2.63x） | 同上；A 1393.0/1435.6，B 544.3/529.6 |

- 冷启动旧基线本次同场为 11.1 s（此前 04:53 记录 ~10.6 s），新值 3.8 s（此前各独立 worker 环境为 5.0–5.3 s）；绝对值随机器状态漂移，方向（新明显更快、3/3 配对）一致。
- 正确性门（集成后同一构建）：`proto-acl-test` → `acl-test: ALL OK`（含 `upload_f16 bit-exact (64x2048) mismatches=0`、`matmul_f16_a` 三 shape、multi-chunk）；CPU `proto-fwd-test ... 2` → top-8 `[11751]=17.096 [3750]=15.950 [1259]=15.861 [7201]=15.584 [31586]=15.583 [264]=15.029 [7172]=15.019 [279]=14.468`，`step 0/1 token=11751 inc-vs-freshfull=0 OK`；device `PROTO_DEVICE=ascend` → top-8 `[11751]=17.109 [3750]=15.945 [1259]=15.820 [7201]=15.562 [31586]=15.539 [264]=15.023 [7172]=14.977 [279]=14.453`，`step 0/1 token=11751 inc-vs-freshfull=0 OK`。均与下方「正确性锚点」逐项一致。
- serve 回归（`--device ascend --port 8017`）：冷启动就绪 3 s；`/v1/models` 返回 `qwen4`；OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages`（`max_tokens=2, temperature=0`，非流式）均返回 `content="The user"`、`finish_reason="length"` / `stop_reason="max_tokens"`，token 计数一致（34/2）。

### 已验收杠杆（逐项，来源：各任务独立验收报告 + 本次集成复测）

| 任务 | 改动范围 | 验收收益与证据 | 说明 |
|---|---|---|---|
| T-1 剖面埋点 | `include/proto/profile.h`、`qwen4_forward.cpp`、`docs/PROFILING.md` | `PROTO_PROFILE=1` 才读时钟并打印；关闭时零开销、无输出、无计算顺序变化 | 诊断工具；基线剖面 decode moe ~60%、hc_read(attn+ffn) ~21%、gdn ~12%、qsa ~3%、head ~2.8% |
| T-2 MoE 路由专家直接路径 | `src/models/qwen4_moe.cpp` | ABBA prefill 3.006→1.410 s（2.13x）、decode 839.2→425.2 ms/tok（1.97x）；独立复核 1.93–2.13x / 1.60–1.88x；CPU 全词表 FNV64 `e67c3567eec1008d`、device `73d1f72faa1126c5` 与基线一致，`inc==full=0` | bit-exact；OpenMP 按 4 行一组直接反量化+点积，仍在 CPU |
| T-3 hc_read 上设备 | `src/models/qwen4_hc.cpp` | ABBA decode 785.1→720.0 ms/tok（-8.3%，4/4 配对更快）；prefill -2.0% 噪声内；device top-8 逐位一致 | 按 token `T=1` 调 `matmul_f16_a` 规避 fp16 N 依赖；HBM 权重缓存 +653.0 MiB |
| T-4 冷启动上传优化 | `src/device/ascend.cpp`、`tools/acl_test.cpp`、`tools/acl_bench.cpp`、`CMakeLists.txt`、`docs/SMALL_OPS.md` | 冷启动交错中位 10.982→9.149 s（-16.7%）；`upload_f16` 分阶段 conv 0.537 + alloc 0.049 + copy 0.214 s（223 次 / 3690 MiB）；`acl-test ALL OK` | pinned 复用暂存 + NEON `vcvt_f16_f32` + 大张量分块流水 + `matmul_f16_a` B/C pinned 与同步合并；新增 `proto-acl-bench` |
| T-7 反量化 NEON 向量化 | `src/artifact/quants.cpp` | 合成 366 组 + 真实模型全量 912 tensors / 48.70 G 元素逐位 0 mismatch；ABBA decode -3.6%、prefill -2.7%（方向有利、噪声内）；Q6_K 2.6–2.9x | `row_f32_into` 各类型向量化；冷启动单独不显著，与 T-2/T-10 叠加受益 |
| T-10 首次反量化 WeightStage | `src/models/qwen4_forward.cpp` | 冷启动交错 10.010→5.267 s（-47.4%，3/3 配对；worker 9.243→5.588 s，-39.5%）；CPU/device top-8 逐位一致；`smaps` AnonHugePages 峰值 1.895 GiB 线程退出归零 | `matmul_w` miss 分支改用 thread_local mmap 匿名 + `MADV_HUGEPAGE` 暂存；仅影响 device 路径首次反量化 |
| T-13 清理项 | `src/device/ascend.cpp`、`tools/acl_test.cpp`、`tools/acl_bench.cpp`、`docs/SMALL_OPS.md` | 无性能变化（收尾清理） | `aclDestroyTensor` 移回 D2H+sync 之后、错误路径先 sync、bit-exact 用例改 64×2048 走 NEON、源码 LF、`acl_bench --shape MxKxN` |

注：各单杠杆收益在不同机器状态下测得，不可简单相加；集成前后以上表「本次实测」同场 A/B 为准。`docs/PROFILING.md` 中 787 ms/token 的剖面是调优前基线（moe ~473 + gdn ~96.7 + hc_read ~165 ms），本次集成没有重跑调优后的完整剖面分解；集成后 decode 端到端中位为 526.2 ms/tok。

### 被证伪 / 未落地项

- **T-8 GDN 文件内优化**（`qwen4_gdn.cpp` 未改）：decode T=1 的 30 个 GDN 层合计 94.2 ms/token（12.0%）；其中设备 `matmul_w` 两项占 69%（qkvz 46.5 + sout 18.2 ms/token，约 2.0 GB/token 权重），CPU 侧合计 29.5 ms/token；文件内可做的无损项约 13 ms/token ≈ 1.7% e2e，低于 ±5% 噪声底与 5% 收益门。杠杆在 n=1 设备 matmul 小 shape 调用路径，不在该文件。
- **T-11 hc_read host fp32 缓存**（`qwen4_hc.cpp` 保持 T-3 版本）：20 CPU 配额容器内 host 16 线程 GEMV 慢于设备路径（候选 `hc_read` 214.7/270.7 ms/token vs T-3 设备 ~162 ms/token，decode 端到端 812–956 vs 720–806 ms/tok）；方向证伪，未落地。
- **T-13B repeatable executor 缓存**（已全部回退）：微基准稳态省 ~12–22 µs/call（`make_t` 2.8→0.2、`getws` 9.4→0.1 µs），但真实路径 ABBA decode 慢 8–10%、prefill 无差异，收益 <5% 且不稳定；生产路径保持逐次构造 tensor/executor。

### 内存账（调优后）

- **HBM 常驻权重**：基线 fp16 缓存约 3.8 GB；T-3 `hc_read` 上设备新增 653.0 MiB（684,720,128 B）→ 约 4.4 GB（310P 单卡 HBM 总 44.2 GB，日志显示权重上传前空闲 42.7 GB）。
- **ACL scratch / pinned**：`matmul_f16_a` 的 B/C pinned 暂存（grow-only，最大约 k×n 个 uint16，KB 级）；`upload_f16` 分块 pinned 暂存（≤4 MiB fp16/块）与 ACL workspace scratch（`kScratchSlots` 个按需增长），相对 HBM 常驻权重可忽略。
- **Host**：`WeightStage` 为 thread_local mmap 匿名 THP 暂存，峰值 **1.895 GiB/线程**（不占 HBM，线程退出时 munmap/free）；旧基线冷启动的 `std::vector` 逐张量暂存同量级但为 pageable、每次分配；权重 GGUF mmap 约 35 GB。
- 完整分阶段测量见 `docs/SMALL_OPS.md`（固定开销约 80% 是 `d2h_sync`）与 `docs/PROFILING.md`（调优前剖面）。

### 复现命令（调优后）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/llm/src/ascendllm/build
OMP_NUM_THREADS=16 ./proto-bench $MODEL --device ascend --decode 4 --runs 2 --warmup 1
OMP_NUM_THREADS=16 ./proto-bench $MODEL --device ascend --decode 0 --runs 1 --warmup 0   # 冷启动
OMP_NUM_THREADS=16 ./proto-bench $MODEL --device cpu --decode 4 --runs 2 --warmup 1
```
（测量时各命令用 `flock` 串行，锁文件为临时文件，已清理；`$MODEL=/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`；`PROTO_PROFILE=1` 可加在前两条命令前打印分段剖面。）

## 深度优化（第二轮，2026-12-18 下午）

在早间第一轮调优（上节，device warm decode ~526 ms/tok）之后，同日第二轮集中处理设备层固定开销与 CPU 残项（MoE、HC read）。最终组合树（frozen baseline + T-1 + T-6 + T-2 + T-3 + T-10，49 文件：相对基线修改 20 个 + 新增 `src/models/qwen4_mtp.cpp`）由 `verifier-final` 在隔离树上独立验收（报告 `verify/FINAL_VERIFY.md`，本地工作台与远端 `/root/llm/src/workers/verify/`），PASS 后同步到主仓库 `/root/llm/src/ascendllm`（旧树备份 `/root/llm/src/ascendllm.bak-20261218`；49/49 文件 md5 一致，Release 重建二进制 md5 与验收 `final-bin` 逐一相同）。

### 冻结基线（同日早间，verifier-baseline）

- warm decode **534.0 ms/tok**（3 次独立进程 527.4 / 538.5 / 534.0，中位）、warm prefill **1.896 s**（1.892 / 1.896 / 1.923，中位）、冷启动首次 forward **~3.8 s**（3.720 / 3.817，中位 3.769）。与上节第一轮实测（526.2 ms/tok / 1.889 s）的差异来自同日机器状态漂移；第二轮一律以冻结基线值为 A 臂。
- 冻结基线剖面（`PROTO_PROFILE=1` decode）：moe 215.8、gdn 104.9、hc 家族 164.6（hc_read_attn + hc_read_ffn）、qsa 30.1、head 22.2 ms/token。
- 设备小矩阵固定开销：`matmul_f16_a` **631.6 µs/call**（`PROTO_OP_PROF=1`，约 4291 calls/次 bench；另一次 `decode 1` 采样为 4756 calls / 643.0 µs，量级一致）。

### 最终组合独立 ABBA（baseline-bin vs final-bin）

安静环境、`flock` 串行、`OMP_NUM_THREADS=16`，ABBA 3 轮（每臂 n=6），prompt `"The capital of France is"`，`proto-bench --device ascend --decode 4 --runs 2 --warmup 1`；日志 `logs_abba_20261218_154835/`。

| 指标 | 冻结基线 A | 最终组合 B | 变化 | p10 / p90 |
|---|---:|---:|---:|---|
| device warm prefill（5 tok） | 1.797 s（2.78 tok/s） | **0.641 s（7.80 tok/s）** | **-64.3%** | A 1.686 / 1.863；B 0.595 / 0.703 |
| device warm decode | 497.50 ms/tok（2.01 tok/s） | **237.05 ms/tok（4.22 tok/s）** | **-52.4%** | A 481.90 / 525.65；B 229.60 / 249.90 |

两臂分布完全不重叠；B 臂相对 T-6 验收的 t16（322–329 ms/tok）再降约 27%。

### 最终组合分段剖面（`PROTO_PROFILE=1`，`final_perf/prof_default.log`）

- decode TOTAL **234.03 ms/token**：moe 80.67、mixer_gdn 72.65、hc 家族 35.61（hc_read_attn 17.18 + hc_read_ffn 18.43）、mixer_qsa 20.52、head 21.55、其余（ple_inject 1.87、hc_write 0.58、final_hc 0.44、embed 0.14）合计约 3。
- prefill T=5 非 cold TOTAL **112.52 ms/token**（562.6 ms / 5 tok）：moe 61.79、hc 家族 17.33、mixer_gdn 22.26、mixer_qsa 5.31、head 4.32。
- `PROTO_OP_PROF`（bench decode 1）：设备 matmul 调用数 4291 → 309（-93%，来自 T-2/T-10 转 CPU 融合），总 matmul 等待 1.54 s → 0.87 s；per-call 均值因剩余大矩阵 host `getws` 放大而升至 ~2813 µs（`OMP_WAIT_POLICY=passive` 复测一致，非轮询退化），不可与 T-6 的 ~293 µs 直接横比。

### 有效杠杆（按贡献，均为独立验收数据；各轮逐层叠加测得，不可直接相加）

| 任务 | 改动范围 | 验收收益与证据 | 说明 |
|---|---|---|---|
| T-1 + T-6 设备层固定开销 | `src/device/ascend.cpp`、`tools/acl_test.cpp`、`acl_bench.cpp`、`docs/SMALL_OPS.md` | T-1：阻塞 `aclrtMemcpy` 替代 `aclrtMemcpyAsync`+sync → per-call 631.6→398.0 µs，端到端 decode -17.8%、prefill -20.2%；T-6：`aclrtStreamQuery` 轮询替代 `aclrtSynchronizeStream`（上限 65536 次 ≈90 ms 回退 sync）→ per-call 398→293 µs，相对 T-1 decode -14.7%、prefill -13.6%；T-1+T-6 相对冻结基线 prefill -41.9%、decode -40.7% | 默认 `blocking + poll`；`PROTO_DEV_IO=async` / `PROTO_DEV_IO=sync` 可回退；device 小 shape（512×2048×1 等）微基准 195.7→119.1 µs 等，determinism 100/100 |
| T-2 CPU MoE 融合量化点积 | `src/models/qwen4_moe.cpp`、`src/artifact/quants.cpp`、`include/proto/artifact/quants.h` | moe 213.9→117.6 ms/token（-45%），端到端 decode -14.9%、prefill -16.6%；CPU 锚点逐位不变；独立内核探针：F32 router 10537/10537 bit-equal、融合 Q4_K/Q5_K/Q6_K/Q8_0 抽样 93029 行 maxabs 7.15e-6、块解码零误差 | NEON 融合量化点积（Q4_K/Q5_K/Q6_K）+ F32 router 缓存 + 共享专家批量/CPU 内核（`PROTO_MOE_SHCPU` 默认开）；`PROTO_MOE_FUSED=0`、`PROTO_MOE_SHCPU=0`、`PROTO_MOE_SHBATCH=0` 可回退 |
| T-10 HC read 改 CPU 融合量化点积 | `src/models/qwen4_hc.cpp`（连同 quants） | hc 67.9→35.7 ms/token（-47.5%），相对前一轮 decode -14.8%、prefill -37%；确定性修复：`m=4`/`m=260` 未对齐设备 shape 引发的低频 ±1 ULP 抖动被消除，inc-vs-freshfull 恒 0；`PROTO_HC_DEVICE=1` 回退旧设备路径（[264]=15.031） | 按 token 用打包权重做 fp32 累加融合点积；无 640 MB fp16 HBM hc 缓存；CPU 参考路径逐位不变 |
| T-3 前向批处理 / MTP / 修复 | `include/proto/models/qwen4_forward.h`、`qwen4_forward.cpp`、`qwen4_mtp.cpp`（新）、`engine.*`、`sampling.*`、`apps/serve.cpp`、`src/serve/http_server.cpp`、`tools/fwd_test.cpp`、`bench.cpp`、`docs/ARCHITECTURE.md` 等 14 文件 | 小权重复用与 blk.40 MTP 投机解码实现，默认 `--spec-k 0`；实测 K=1/2/3 接受率约 60/50/33%，但验证成本随 T 线性增长（K=0 232–243、K=1 244–280、K=2 278–296、K=3 369–371 ms/tok），当前不盈利；Anthropic SSE 500（`stop_reason=nullptr` 命中 `Json(const char*)`）已修；`fwd_test` 增加多 token 增量与 MTP 自检；`PROTO_HC_BATCH=1` 为 opt-in（ivf 1e-2~0.4，不满足 1e-2 门，默认关闭） | 默认严格路径相对冻结基线无显著性能变化（收益来自 T-1/T-6/T-2/T-10） |

注：`PROTO_MOE_SHCPU=0`（device 融合共享专家）专项对比在最终树实测更慢：decode 244.9/243.5 vs 默认 227.4/241.2 ms/tok，PROFILE moe 93.47 vs 80.67 ms/tok（+15.9%）、TOTAL 248.53 vs 234.03（+6.2%），故默认保持 CPU 共享专家。

### 第二轮追加优化（T-14/T-15/T-16/T-17/T-18，2026-12-18 傍晚）

在上一节最终树（237.05 ms/tok）基础上继续处理 GDN/QSA 与设备 GEMV 带宽瓶颈；最终树 51 文件（相对冻结基线：修改 22 + 新增 `qwen4_mtp.cpp`），由 `verifier-final2` 独立验收（报告 `verify/FINAL2_VERIFY.md`）PASS 并同步主仓库（旧主树备份 `/root/llm/src/ascendllm.bak2-20261218`，51/51 md5 一致，产物 md5 与 `final2-bin` 逐一相同）。

- 独立 ABBA（`baseline-bin` vs `final2-bin`，3 轮 n=6/臂，flock 串行）：prefill 1.893 s → **0.573 s（-69.8%**，7.80→13.9 tok/s 量级，p10/p90 1.825/1.929→0.552/0.694）；decode 532.65 → **224.05 ms/tok（-57.9%**，4.46 tok/s，p10/p90 505.20/548.00→213.95/230.05），两臂分布不重叠。相对上一轮 `final-bin` 方向复核 -4.6%（T-15 独立验收合并 n=14/臂：decode 237.00→224.95 ms/tok，-5.08%；prefill 0.649→0.585 s，-9.9%）。
- `PROTO_PROFILE=1` decode TOTAL **213.99 ms/token**：moe 76.36、mixer_gdn 62.61、hc 家族 32.83（hc_read_attn 15.72 + hc_read_ffn 17.11）、mixer_qsa 17.79、head 21.53、ple 1.78、embed 0.13；prefill T=5 非 cold TOTAL **109.06 ms/token**。
- 有效改动（T-15，`src/models/qwen4_gdn.cpp`、`qwen4_qsa.cpp`）：QSA 将 `attn_q`/`attn_k`/`attn_v` 合并为一份 `[9216,2048]` fp16 设备权重一次 `matmul_w` 后切分（去掉 10 层×2 次/ token 调用）；GDN 将 `ssm_beta_alpha` 64 行并入 `qkvz` 设备投影；GDN 热路径去掉 per-head 堆分配并优化 CPU 循环（thread_local grow-only scratch）。回退开关：`PROTO_QSA_FUSE_QKV=0`、`PROTO_GDN_FUSE_QKVZ=0`（均实测 top-8 逐位、inc=0、T=2=0、MTP OK）。残余内存：thread_local wstage 主线程约 176 MiB（GDN 101 + QSA 75），GDN 融合权重约 +15 MB fp16。
- 证伪记录：T-14 转置权重布局在 aclnnMatmul fp16 GEMV 上单算子仅 -9~-16%、端到端约 -5%（未达 ≥20 ms 门，未改生产；`proto-acl-bench --layout` 与 `SMALL_OPS.md` 第 8 节保留微基准）；T-16 MoE 专项：decode 82.7 ms/tok（router 6.7 + gate/up 38.4 + down 28.3 + shared 9.3），文件 mmap THP 无效、NR2/NR4 多行内核更慢、down j-outer 仅 -0.66%（已回退）、NUMA 绑核无益；匿名 HUGEPAGE 预拷贝选中专家 802 MB 可省 ~24%（4 KB TLB/fault），但全量 21 GB 拷贝不适合默认，留作后续选择性预热/整数内核方向。
- 正确性与验收（`final2-bin`，日志 `logs_correctness_final2`、`logs_abba_final2`、`logs_serve_final2*`）：CPU top-8 锚点 maxdiff=0、inc=0；device top-8 锚点 maxdiff=0、inc=0、top-1=11751 `' Paris'`；连续 5 次独立 device fwd-test：5/5 top-8 逐位、10/10 inc=0、5/5 T=2=0、MTP K=1/2/3 match=OK（71.4/58.3/44.4%）；`proto-acl-test` ALL OK；serve smoke 默认与 `--spec-k 3` 各 17 PASS/0 FAIL。

### 第三轮优化（T-19/T-20/T-21/T-22/T-23，2026-12-18 晚）

最终树仍 51 文件（相对上一轮 final2：新增改动 `include/proto/artifact/quants.h`、`src/artifact/quants.cpp`、`src/models/qwen4_moe.cpp`、`src/models/qwen4_hc.cpp`（T-19，已做 CRLF→LF 归一）、`src/device/ascend.cpp`、`tools/acl_test.cpp`（T-20））；由 `verifier-final3` 独立验收（报告 `verify/FINAL3_VERIFY.md`）PASS 并同步主仓库（旧主树备份 `ascendllm.bak3-20261218`，51/51 md5 一致，产物 md5 与 `final3-bin` 逐一相同）。

- 独立 ABBA（`baseline-bin` vs `final3-bin`，3 轮 n=6/臂，安静 flock）：prefill 1.836 s → **0.491 s（-73.3%**，p10/p90 1.788/1.865→0.425/0.530）；decode 502.15 → **158.35 ms/tok（-68.5%**，6.32 tok/s；p10/p90 490.65/511.55→154.75/165.70），两臂不重叠。相对上一轮 `final2-bin` 方向复核：prefill 0.612→0.481 s（-21.4%）、decode 224.20→156.25 ms/tok（-30.3%）。
- `PROTO_PROFILE=1` final3：warm decode T=1 TOTAL **164.13 ms/token**（moe 60.56、gdn 41.87、qsa 11.38、hc 36.02 = 17.38+18.64、head 11.22、ple 1.55）；warm prefill T=5 **87.51 ms/token**（moe 45.16、gdn 14.49、qsa 3.50、hc 20.08、head 2.27）；cold T=5 702.68 ms/token（含双卡延迟上传）。双卡显存峰（decode16）：chip0 4229 MB / chip1 3614 MB，退出回落 1776/1161 MB。
- T-20 双 310P 行切分（`src/device/ascend.cpp`）：`upload_f16` 延迟到首次 `matmul_f16_a` 时才按 out 行切半上传（>4M 元素阈值，小矩阵不切），主线程 device0 + `Tp2Pool` 专用线程 device1 并发 `aclnnMatmul`（阻塞 H2D + 流询 + 阻塞 D2H），输出两半在主机按行拼接；探针实测大 shape 1.63–2.25x（GDN qkvz 1.63x、QSA qkv 1.88x、sout 2.25x、head 1.95x）且逐位一致。回退：`PROTO_TP=0|1`，仅 1 张卡可见时自动回退单卡（`ASCEND_RT_VISIBLE_DEVICES=0` 自检 PASS）。残余风险：`Tp2Pool`/`Dev1Scratch` 存活至进程退出，device1 运行期 op 失败无热回退，首次 forward 前宿主保留权重副本。
- T-19 MoE XQ16 内核（`quants.*`、`qwen4_moe.cpp`）：激活量化到 int16（双 int8 limb 拆分）用 ARMv8.2 dotprod `sdot` 累加到 int32，运行时 `getauxval(HWCAP_ASIMDDP)` 检测无 dotprod 自动回退 fp32 融合路径；`PROTO_MOE_INT16=0` 回退逐位 fp32。独立验收 moe 80.44→62.73 ms/tok（-22.0%），prefill moe 63.52→45.64（-28.1%）。HC 的 int16/24-bit 变体数值或收益不达标，默认仍走 fp32 融合点积，`PROTO_HC_INT16=1` 仅作 opt-in。
- 正确性与验收（`final3-bin`，日志 `logs_correctness_20261218_195547`、`logs_final3_repeat`、`logs_abba_final3`、`logs_serve_20261218_*`）：`proto-acl-test` ALL OK（新增 split 8192x2048x1 rel=1.726e-4、4616x2048x5 rel=2.412e-4 nondet=0）；CPU/device top-8 锚点 maxdiff=0、inc=0、top-1=11751 `' Paris'`；连续 5 次 device fwd-test：5/5 逐位、10/10 inc=0、5/5 T=2=0、5/5 MTP K=1/2/3 match=OK；回退 `PROTO_TP=0`、`PROTO_TP=1`、`PROTO_MOE_INT16=0`、`PROTO_HC_INT16=1`、`PROTO_DEV_IO=async`、单卡可见均 rc=0 且数值通过；serve smoke 默认与 `--spec-k 3` 各 17 PASS/0 FAIL（Anthropic SSE 200）。

### 第四轮：并发安全与多槽并发引擎（T-24/T-27/T-28，2026-12-18 晚）

最终树仍 51 文件（相对 final3：`include/proto/runtime/engine.h` aa8f3096、`src/runtime/engine.cpp` fb186161、`include/proto/models/qwen4_forward.h` 78bb6ad5、`src/models/qwen4_forward.cpp` ea1eeaf9、`src/device/ascend.cpp` 237df38b、`apps/serve.cpp` 7f8b696b；其余与 final3 一致；T-25 的 HC 优化未达默认门已回退不入树）；由 `verifier-t27` 独立验收（报告 `verify/T27_VERIFY.md`，md5 90990bcb…）PASS。

- 问题与修复：HttpServer 多线程而 Engine/Qwen4Forward 单例共享全部序列状态，并发请求存在数据竞争。T-27 将 Engine 改为多槽 Forward pool（默认 4 槽，`--slots` / `PROTO_SLOTS`，上限 16；0/junk 回退默认 4；slots=1 等价串行），每槽独立 per-sequence state/small_cache；新增共享 `WeightCache`（recursive_mutex，设备权重仅首次上传一遍，双卡显存峰 slots=4 为 4230/3615 MB，与 slots=1 相同）；每请求独立 RNG/Sampler（`params.seed>=0` 生效；temp=0 不变）；`AscendBackend` 互斥保护设备算子，恒槽池 mutex+condvar+RAII 公平排队；无锁并发修复由 pool 兼容保证（slots=1 时仍串行安全）。
- 并发独立验收（verifier 自写 47 项并发检查 PASS/0 FAIL）：串行 4 prompt 基线（OpenAI/Anthropic × 非流/SSE，temp=0，16 tok）；2 轮×4 并发全部 200、16/16 文本与串行逐字一致、finish/usage 一致、SSE/health 正常；8 并发超槽分两波（4×9.4–10.0s + 4×19.2–20.1s）全部一致无死锁；serve smoke 默认/`--spec-k 3`/`PROTO_SLOTS=1`/`--slots 2` 均 17 PASS/0 FAIL。
- 并发吞吐（HTTP 16-token，flock OMP16）：slots=4 下 c=1 3.52–3.54 tok/s、c=2 4.265–4.266（1.21×）、c=4 6.232–6.163 tok/s（**1.76×** 暖 c=1）；单路 16-token 中位 4.539s（final3 4.500s，无回归；slots=1 4.323s），冷首请求 8.15s vs 7.58s。单流 decode 158.35 ms/tok 保持不变（多槽仅提升并发聚合；4 槽时请求延迟约 9.2–10.3s/16 tok，公平排队）。
- 正确性：poolv-bin（T-28 隔离树）correctness PASS（acl-test ALL OK、CPU/device 锚点 maxdiff=0、inc=0、top-1=11751；连续 5 次 5/5 逐位、10/10 inc=0、5/5 T=2=0、MTP K=1/2/3 match=OK）；结束两卡无残留。残余：WeightCache miss 首次上传持锁、temp>0 无显式 seed 时按请求序号派生 RNG、设备算子全局互斥/OMP 全局、槽等待无超时/取消、SSE 收集后整发、MTP fc 每槽一份；T-25 HC Q8 sdot/HUGEPAGE 仅 opt-in 未合并，默认与 final3 等价。

### 正确性与验收口径（final-bin，日志 `logs_correctness_final`、`final_repeat`、`final_rollback`、`final_prompts`、`logs_serve_final(_k3)`）

- CPU 参考路径：top-8 与 CPU 锚点 maxdiff=0.0000，`inc-vs-freshfull=0`；重复 6 次逐位一致、`T=2` 为 0。
- device 路径：top-8 与 device 锚点逐位一致（maxdiff=0.0000，top-1=11751 `' Paris'`），`inc-vs-freshfull=0`；连续 6 次独立进程（`flock` 串行）top-8 逐位相同、12/12 步 `inc=0`、`T=2=0`、每次 MTP K=1/2/3 `match=OK`。
- `proto-acl-test`（含 alternate-shape ×3 轮 10 shapes、upload_f16 multi-chunk）ALL OK。
- serve 冒烟（`serve_smoke.sh`）：默认与 `--spec-k 3` 各 **17 PASS / 0 FAIL**（OpenAI 非流式+SSE、Anthropic 非流式+SSE；Anthropic SSE 200）。
- 抽检提示词（device）：`"The capital of France is"` → `' Paris Paris'`（MTP 12 tok 贪心逐位一致）、`"中国的首都是"` → `'北京北京'`、`"2+2="` → `'55'`、`"2+2=4\n3+3="` → `'66'`（与 baseline 相同，模型原始续写行为）、`"The quick brown fox jumps over the"` → `' lazy dog.'`。

### 回退与开关

- `PROTO_DEV_IO=async`：回到 `aclrtMemcpyAsync`+sync 旧路径；`PROTO_DEV_IO=sync`：保留阻塞拷贝但用 `aclrtSynchronizeStream` 等待（默认 = 阻塞拷贝 + `aclrtStreamQuery` 轮询）。
- `PROTO_HC_DEVICE=1`（别名 `PROTO_HC_LEGACY=1`）：HC read 回到旧设备逐 token `T=1` `matmul_f16_a` 路径（top-8 的 `[264]=15.031`，属旧路径 1 ulp）。
- `PROTO_MOE_SHCPU=0`：共享专家回到 device 融合路径（实测慢 ~6%，不建议开启）；`PROTO_MOE_FUSED=0`：路由专家回到未融合路径（`[264]=15.031`）；`PROTO_MOE_SHBATCH=0`：共享专家不批量。
- `PROTO_HC_BATCH=1`：T-3 批量 hc read 设备路径（opt-in；ivf 1e-2~0.4 不达标，默认关闭）。`--spec-k 1..3` / `PROTO_SPEC_K`：MTP 投机解码（默认 0；`temp>0` 回退普通循环）。

### 遗留与下一步

- 最终剖面中 MoE CPU（76.4 ms/token）与 GDN（62.6 ms/token）仍是主瓶颈；下一步方向为设备端 MoE/量化权重分组矩阵（`aclnnGroupedMatmul` / 专家 LRU 缓存）或图执行降低 host 侧调度。
- MTP 当前不盈利：需真批量验证（一次前向验证 T 个 draft）而非逐 token 验证来降低成本。
- 并发请求的连续批处理尚未实现；服务当前单序列请求安全，未做请求间批处理。
- 项目级 `AGENTS.md` 已于 2026-12-18 获用户授权更新到最终状态（含本轮 — 即第二轮追加优化后的 0.573 s / 224 ms/tok）。

## 基线指标（调优前，2026-12-18 04:53 实测；已被上节「调优后」超越，保留作历史对照）

| 指标 | CPU 参考 | Ascend 310P (ACL) | 口径/备注 |
|---|---:|---:|---|
| prefill（T=5，med） | 5.00 s（1.00 tok/s） | 2.74 s（1.83 tok/s） | 预热后；含 KV/state 前向计算 |
| decode（ms/token，med） | 1445 ms（0.69 tok/s） | 750 ms（1.33 tok/s） | 4 步 greedy 平均 |
| 冷启动 prefill（首次 forward） | ~5 s | ~10.6 s | 含一次性 ~3.5 GB fp16 权重上传 |
| 模型加载 | 0.10 s（mmap） | 0.10 s | 双分片 mmap，无全量反量化 |
| 权重常驻显存 | — | ~3.5 GB fp16 | 投影 + head + ssm_out + MoE 共享专家 |
| 进程内存/主机缓冲 | 权重 mmap ~35 GB | 同上 + 3.5 GB 上传暂存（一次性） | |

## 正确性锚点

- prompt `"The capital of France is"` → top-1 = 11751（` Paris`）
- top-8 logits：CPU `[11751]=17.096 [3750]=15.950 [1259]=15.861 [7201]=15.584 [31586]=15.583 ...`；
  device `[11751]=17.109 [3750]=15.945 [1259]=15.820 [7201]=15.562 [31586]=15.539 ...`（fp16 cube 差 ~1e-2）
- 增量与全量重算一致性：CPU `inc-vs-freshfull = 0`；device `= 0`（router 留 CPU；hc_read 现为设备逐 token `T=1` 路径，复核仍为 0）
- `proto-acl-test`：acl matmul/rmsnorm 全部 ALL OK

## 噪声与复现

- 同配置重复：prefill 4.97–5.02 s（CPU）/ 2.68–2.80 s（device）；decode 1427–1463 ms（CPU）/ 705–795 ms（device）→ 约 ±5%
- 环境干扰：远端主机有其他服务/共享 NPU；每次测量独占外壳但未固定 CPU governor
- 本次优化目标与红线：decode 单流提速；质量红线 = top-1 一致、增量/全量结果一致、CPU 参考路径不变

## 已知成本构成（观察）

- CPU decode：主要是权重反量化（GGML K-quant）+ 点积；MoE 路由专家占大头（约 1G 元素/token）
- device decode：投影/head/ssm_out/共享专家走 NPU fp16 缓存；剩余为 CPU MoE 路由专家、
  hc_read、MoE router、rmsnorm、GDN 状态运算等
- device prefill：预热后快于 CPU（2.74 s vs 5.0 s）；冷启动因 3.5 GB 上传慢于 CPU

## 复现命令（远端）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/llm/src/ascendllm/build
OMP_NUM_THREADS=16 ./proto-bench /root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --device ascend --decode 4 --runs 2 --warmup 1
```
