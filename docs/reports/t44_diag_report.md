# Phase 8-A 诊断报告（t44）

日期：2026-12-19
范围：仅 `qwen4_device.h/.cpp` 的 gated profiling + 临时探针；未修改 scheduler/engine/serve/bench/ascend_ops 功能路径。
默认行为：`PROTO_DEVICE_PROFILE` 未设置时新增 prof 字段/计数均不生效；bitwise 回归门全部通过。

## 1. 代码改动与 md5

本地 = 远端 md5：

| 文件 | md5 |
|---|---|
| `include/proto/models/qwen4_device.h` | `703be375045c4d52e6578cdf444d021b` |
| `src/models/qwen4_device.cpp` | `37ebcd6eb5326a18593c3b7d9fe46a3e` |
| `include/proto/device/ascend_ops.h` | `d74aee06a57e83e0b43471e8700cdf7e`（未改） |
| `src/device/ascend_ops.cpp` | `065d6032eef60aa35aeca80216ee2207`（未改） |
| `scratch/t44_prof_probe.cpp` | `cd90d1e7784417e4d73b08df5badcc78` |
| `scratch/t44_micro.cpp` | `92423f81883526b36ba9f807f38c85bc` |

改动内容：

- `StageProfile` 追加细分字段（默认 0）：`qsa_dense/kv/attn_ms`、`gdn_conv/recurrent/rest_ms`、`alt_snapshot_ms`、`moe_router/shared/routed/weighted_ms`、`mtp_eh/hc/qsa/qsa_dense/qsa_kv/qsa_attn/moe/head_ms`、`staging_ms`、`d2h_ms`、`host_ms`、`argmax_ms`、`op_launches`、`cat_ops[32]`；已有字段语义不变。
- `RankState::prof` 扩为 `[40]`；新增 `prof_ops[40]`、`prof_op_snap/prof_op_start`；`prof_mark` 仅在 `rs.profile` 下同步并记录分类 op 计数。
- 在 `qsa_forward_core_rows`、`gdn_forward_rows`、`ple_device_inject_rows`、`moe_w4a8_forward_T`、`mtp_qsa_rows`、`mtp_cell_body_batch` 布置 gated mark；`run_rows`、`mtp_cells_batch_impl`、`verify_pairs_step_argmax` 汇总 host staging/D2H/转换/argmax 及 profiling 累加。
- 未改任何数值公式、默认分支或图捕获条件。

## 2. 环境与原始日志

- 远端 host `devixtreme-ssh49`，模型 `/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`，`source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh`，custom OPP 路径同前，`OMP_NUM_THREADS=16`，全部 NPU 运行经 `flock /tmp/ascendllm_bench.lock` 串行。
- 原始日志（远端 `/root/t44_ops/`）：`prof_profile.log`、`wall_pair.log`、`wall_eager.log`、`micro.log`、`t40_now.log`、`reg_t34_old.log`、`reg_t34_b8.log`、`reg_t35.log`、`reg_t36.log`、`reg_t40_eager.log`、`reg_t40_pair.log`、`reg_ops.log`、`reg_fwd_cpu.log`、`reg_fwd_dev.log`。
- 复现探针：`t44_prof_probe <gguf> profile|wall`；`t44_micro`（纯 ops/ACL，不加载模型）。

### 方法学说明（重要）

`prof_mark` 在每个分项边界调用 `aclrtSynchronizeStream`，因此 **profile 模式的分项 ms 包含逐段流同步/去流水化开销**：pair verify eager 非 profile wall `125.3 ms`，profile total `259.4 ms`（约 +134 ms 同步开销，平均分摊到 marks）。分项 ms 适合看相对占比和定位热点，不能当成各算子真实独占时间；真实端到端时间以非 profile wall 为准。`cat_ops` 为每次调用的 device op 发射数；嵌套 mark 会使子类包含外层部分 op，故 GDN 只保证 `cat14+15+16+17` 总和准确，细分以源码静态计数为准。

## 3. 行批量 body 分项 profiling（5 次中位，PROTO_DEVICE_PROFILE=1，图禁用）

场景：
- verify eager G=4,S=2，slots {0,1,2,3}，组 positions 32/96/160/224+1（alt_mode）；
- forward_rows G=1,S=32（positions 0..31）与 G=4,S=8（slot g 的 positions g*8..g*8+7），all_logits=true；
- 每场景 reset 一次后 warm 1 次，再取 5 次中位；profile 下 pair graph/plain graph 禁用。

| 字段 (ms) | verify_full | verify_argmax | rows G1S32 | rows G4S8 |
|---|---:|---:|---:|---:|
| wall (API) | 259.42 | 264.10 | 436.89 | 464.75 |
| total | 259.42 | 264.10 | 417.44 | 446.89 |
| hc | 51.21 | 54.37 | 59.71 | 56.61 |
| gdn | 67.82 | 75.27 | 71.98 | 86.49 |
| qsa | 17.95 | 18.62 | 17.99 | 27.93 |
| ple | 6.74 | 6.43 | 25.10 | 20.90 |
| moe | 93.77 | 95.65 | 188.31 | 181.02 |
| head | 1.74 | 1.75 | 1.82 | 1.81 |
| allreduce/sync | 0 | 0 | 0 | 0 |
| qsa_dense | 8.23 | 8.75 | 9.86 | 10.22 |
| qsa_kv | 3.68 | 3.71 | 2.60 | 3.95 |
| qsa_attn | 5.86 | 6.21 | 5.32 | 13.75 |
| gdn_conv | 23.54 | 26.31 | 12.66 | 11.96 |
| gdn_recurrent | 21.37 | 22.25 | 29.23 | 46.63 |
| gdn_rest | 23.03 | 26.46 | 30.15 | 28.38 |
| alt_snapshot (子集) | 10.45 | 10.20 | 0 | 0 |
| moe_router | 11.01 | 11.35 | 26.80 | 29.86 |
| moe_shared | 10.85 | 10.96 | 10.76 | 10.40 |
| moe_routed | 43.90 | 45.04 | 117.31 | 110.00 |
| moe_weighted | 25.97 | 28.08 | 32.70 | 29.94 |
| staging | 2.14 | 2.02 | 4.90 | 4.98 |
| d2h | 1.84 | 1.63 | 5.60 | 5.96 |
| host (fp32转换等) | 11.04 | 0.33 | 39.37 | 52.29 |
| argmax | 0 | 7.85 | 0 | 0 |
| op_launches | 4999 | 4999 | 5949 | 7599 |

注：`alt_snapshot` 是 GDN/PLE alt 快照 mark 子集，含在 gdn/ple 内，不应与总和重复相加；`qsa_*` 同样包含在 qsa 总内。`rows_*` 的 `wall - total ≈ 20 ms` 为 `run_rows` 外层 host `prepare_rows_host`（embed/mask/rope/PLE staging 的 host 计算）未计入 total。

### 分项 op 数（cat_ops 归并）

| 段 | verify G4S2 op | G1S32 op | G4S8 op | 说明 |
|---|---:|---:|---:|---|
| HC (`[0]+[10]`) | 1372 | 1372 | 1372 | 约 34 op/层 ×40 层 |
| GDN (`[14+15+16+17]`) | 2104 | 1560 | 3000 | G4S8 中 recurrent 块 2400（8 kernel + 72 compact/writeback per layer） |
| QSA (`[11+12+13]`) | 430 | 220 | 430 | 10 层：dense 100、KV 50、attn 280（G=4） |
| PLE (`[3]`) | 52 | 1636 | 1636 | G1S32/G4S8 行数多，PLE 行循环占 op |
| MoE (`[18+19+20+21]`) | 1040 | 1160 | 1160 | 40 层：router 280、shared 240、routed 320/440、weighted 200 |
| head (`[5]`) | 1 | 1 | 1 | 1 次 batched head matmul |
| 合计 | 4999 | 5949 | 7599 | 与 op_launches 一致 |

细分：
- pair verify QSA：每层 QSA 43 op（dense 段 2 次 mark 合计 ~10：qkv matmul、2 compact rmsnorm、2 rope bmm、gate sigmoid/mul、o_proj；KV 5：K scatter、V compact、V scatter、K gather、V gather；attention 28 = 4 group × 7 链）。
- pair verify GDN（源码静态）：每层约 61 个逻辑 op（qkvz/ba 2、conv 输入 compact 1、alt step conv 每 step 4 G compact+1 conv+4 G writeback ×2=18 + alt 快照 1、qkvz compact 4、rmsnorm 2、gate 7、recurrent 每 step 5 compact+1 recurrent+4 G writeback ×2=20 + alt 快照 1、o_norm/sigmoid/mul/wo/AR 5）；其中 conv/recurrent kernel 各 2 次/层（共 120 次 kernel/波），其余主要是分层 compact/writeback/alt gather。
- G1S32 GDN：conv 1 次 multi-token/层（30 次），recurrent 每层 32 次（cat15=960 即 960 次 kernel）；prep/rest 510 op。
- G4S8 GDN：conv 1 次/层，recurrent 8 次/层；recurrent 块共 2400 op（240 kernel + 2160 步级 compact/writeback）。
- QSA attention：`nkv_l==1` 时按 group 合并链，每 group 处理 `steps*Gq` 行（pair G4 为 2*Gq=16 行），不是 8 条逐 token 链；共 4 链/层×7 op=28 op/层，总 280 op。
- PLE：`ple_device_inject_rows` 仍按行循环 `ple_token_math` + stack add；G1S32/G4S8 每行约 51 op，总 1636 op，是 prefill/多组行 batch 的主要 op 来源之一。

### 非 profile wall（10 次中位附近；pair graph vs eager）

| 场景 | pair graph (ms) | eager (ms) | 备注 |
|---|---:|---:|---|
| verify_pairs_step G4S2 full | 84.56 | 125.29 | pair graph 捕获 5000 op |
| verify_pairs_step_argmax G4S2 | 81.84 | 123.04 | argmax 相对 full 省 ~2.7 / 2.2 ms |
| forward_rows G1S32 all_logits | 262.84 | 264.55 | 当前 host 高负载；profile 分行见上 |
| forward_rows G4S8 all_logits | 263.74 | 268.81 | |
| mtp_cells_batch G4 full | 13.49 | 13.56 | |
| mtp_cells_batch_argmax G4 | 12.87 | 13.44 | 相对 full 约 -0.6~-1.4 ms（噪声内） |
| mtp_cells_batch G4 kv-only | 2.29 | 2.38 | `need_outputs=false` |
| mtp_cells_batch_argmax G1 | 6.53 | 7.37 | |

同主机同时刻 t40 旧探针对照（证明非本改造成果导致 wall 变慢）：pair full `81.87 ms`、argmax `80.41 ms`；t40 探针不 reset 计时。本探针 n=7 且每场景 reset 一次后预热 2 次计时，量级一致（diff 约 2–3 ms 来自负载/配置差异）。
注意：`ex.reset()`/`mtp_reset()` 的异步 memset 若在计时区间前未同步，会泄漏到首个计时调用（MTP KV memset 实测约 7–8 ms；GDN/PLE reset 清零也显著）；报告所有 wall 均已保证 prep 不在计时区间。

## 4. MTP 批量分项（profile，5 次中位）

| 字段 (ms) | G4 argmax | G4 full logits | G4 kv-only | G1 argmax |
|---|---:|---:|---:|---:|
| wall / total | 15.43 / 15.41 | 13.98 / 13.75 | 3.17 / 3.17 | 8.80 / 8.79 |
| mtp_eh | 0.66 | 0.72 | 0.87 | 0.57 |
| mtp_hc | 1.39 | 1.31 | 0.50 | 1.10 |
| mtp_qsa | 2.16 | 2.82 | 0.88 | 1.23 |
| - qsa_dense | 1.14 | 1.62 | 0.71 | 0.74 |
| - qsa_kv | 0.23 | 0.25 | 0.18 | 0.15 |
| - qsa_attn | 0.79 | 0.95 | 0 | 0.33 |
| mtp_moe | 2.20 | 2.18 | 0 | 1.87 |
| mtp_head | 2.14 | 2.07 | 0 | 2.12 |
| staging | 0.87 | 0.74 | 0.84 | 0.36 |
| d2h | 0.99 | 0.96 | 0 | 0.54 |
| host (fp32转换) | 0.22 | 3.38 | 0.00 | 0.06 |
| argmax | 4.35* | 0 | 0 | 1.08 |
| op_launches | 161 | 161 | 66 | 107 |

\* argmax 扫描为纯 host 扫描，受主机高负载影响，5 次中位可能偏高；微基准隔离测得 8×124160 fp16 扫描约 1.6 ms。非 profile wall 的 full vs argmax 差值约 0.6–1.4 ms。

主要构成与可省项：
- G4 full 13.5 ms：MTP QSA dense 1.6、attn 0.95、kv 0.25、MoE 2.18、head matmul+D2H 2.1、host fp32 转换 3.38、staging 0.74；kv-only 只花 3.2 ms（eh/hc/qsa dense+K/V scatter）。
- `mtp_cells_batch` 的 eh_proj 仍有 `G*S=8` 次 stack add 小 op；QSA 仍按 G 循环做 q/k norm（2×G）、rope q/k bmm（2×G）、V scatter（G 次）、gate sigmoid/mul（2×G）。可批量化点约 20 op（161→约 140），预计省 0.2–0.5 ms；需 bitwise 门（norm/rope bmm 批量后合并一般可逐位一致，但需验证）。
- `mtp_cells_batch_argmax` 仍会 D2H `sample_hidden`/`multi_out`（16 KB+64 KB，微小）并做 host 转换（约 0.1–0.2 ms）；scheduler 不使用时可省，但收益 <0.2 ms。真正大项是 logits D2H ~1 ms + host argmax 扫描；`op_argmax_last` 路线见下。

## 5. 微基准（`t44_micro`，5 次中位，已 flock）

### a) KV gather `op_index_select_rows`（[16*max_seq, hd=256] fp16，n=4*max_seq）

| max_seq | n | single+sync (ms) | bulk8 avg (ms) | correct |
|---:|---:|---:|---:|---|
| 4096 | 16384 | 0.161 | 0.080 | 1 |
| 1024 | 4096 | 0.112 | 0.029 | 1 |
| 512 | 2048 | 0.149 | 0.039 | 1 |
| 256 | 1024 | 0.144 | 0.028 | 1 |

10 层 QSA K+V 共 20 次 gather：4096 下 eager 单发约 20×0.16=3.2 ms（bulk/图内估 1.6 ms）；512 下 bulk 约 0.8 ms；KV 窗口 512 相对 4096 的 gather 可省约 0.8–1.6 ms/波。

### H2D staging（pageable vs pinned vs sync）

| 名称 | bytes | pageable_async | pinned_async | pageable_sync |
|---|---:|---:|---:|---:|
| mask_ms4096 (8×8×4096 fp32) | 1048576 | 0.168 ms | 0.429 | 0.162 |
| mask_ms1024 | 262144 | 0.063 | 0.352 | 0.060 |
| mask_ms512 | 131072 | 0.039 | 0.373 | 0.047 |
| mask_ms256 | 65536 | 0.050 | 0.392 | 0.045 |
| rope_g8_hd256 | 1048576 | 0.220 | 0.491 | 0.209 |
| embed_g8_H2048 | 32768 | 0.036 | 0.370 | 0.032 |
| logits_8x124160 | 1986560 | 0.328 | 0.555 | 0.332 |
| size_2MB | 2097152 | 0.328 | 0.560 | 0.323 |

- `aclrtMallocHost` pinned H2D 在当前 CANN/驱动上反而更慢（每次约 0.35–0.4 ms 固定开销），不建议改 pinned。mask 从 4096→512 仅省 ~0.13 ms/波；rope/embed 可忽略。
- D2H `[8,124160]` fp16（1.99 MB）：sync 0.862 ms，async+sync 0.870 ms。

### b) device topk/argmax 与 host 扫描

| 项目 | 结果 |
|---|---:|
| `op_topk_last` [8,124160] fp16 k=1（正确性=1） | single+sync 0.816 ms，bulk8 0.708 ms |
| `op_topk_last` [4,124160] fp16 k=1 | 0.545 ms |
| `op_argmax_last` [8,124160] fp16（正确性=1） | 0.219 ms |
| host fp16 argmax 扫描 [8,124160] | 1.599 ms |
| host fp16→fp32 convert [8,124160] | 2.084 ms |
| host full convert [8,248320] | 5.283 ms |
| host f2h staging [8,124160] | 1.626 ms |

结论：`op_argmax_last`（每 rank 一个 [rows,124160] fp16 输入，输出 [rows] int64，仅需 G×8 字节 D2H）可替代当前 `verify_pairs_step_argmax` 的“全 logits D2H（0.87 ms）+ host 双 rank 扫描（~1.6 ms）/行转换”，理论每波省约 2.0–2.5 ms（实测非 profile full-argmax 差 1.5–2.7 ms 吻合）；MTP G4 可省约 0.5–1.5 ms。需要验证 tie-breaking（host 为升序 id、strict `>` 首个；设备 argmax 需逐位对比，含 tie/NaN 用例）以及 ACLGraph 捕获兼容性；若不进图，可在 replay 后对 `logits_local` 追加一个 op，再小 D2H。

### c) verify/mtp argmax 跳过项检查

- `verify_pairs_step_argmax` 确实以 `out_flat=nullptr` 调 `run_rows`：`host_ms` 从 11.04 → 0.33 ms（跳过 8×248320 fp32 转换与 8 MB 输出 vector 分配），profile 总 op 数不变（4999，D2H 仍全 logits）；`argmax_ms` 记录 host 扫描（本机重负载下 7.8 ms，隔离微基准 ~1.6 ms）。非 profile wall 实测 argmax 比 full 快约 1.5–2.7 ms。
- `mtp_cells_batch_argmax` 仍走 `want_outputs=true` 的 sample/multi D2H 与转换（profile host 0.22 ms、D2H 0.99 ms 含 logits），但 sample/multi 仅 80 KB，非主要开销；可后续加 `skip_outputs` 开关，收益 <0.2 ms。

### d/e) alt 快照、KV gather、GDN/QSA 次数

- pair verify profile：`qsa_kv=3.68 ms`（50 op：K/V scatter、V compact、K/V gather），`alt_snapshot=10.45 ms`（子集；GDN conv/recurrent alt gather + PLE alt hist copy；`cat17=934` 包含嵌套前移的 op，不能只看 934 全算 gather）。微基准单次 gather 0.08–0.16 ms，按 pair 每层 2 次 gather + alt GDN 30 层×每步 1 次 gather 估算，真实 gather/alt 拷贝合计约 2–4 ms/波（profile 因同步放大）。
- GDN 每 step kernel：G1S32 每层 1 次 conv（multi-token）+ 32 次 recurrent；pair alt 每层 2 次 conv + 2 次 recurrent（每步 1 次）+ 组级 compact/writeback 约 40 op/层；G4S8 每层 1 次 conv + 8 次 recurrent + 72 次 compact/writeback。
- QSA 每 group attention 链：pair G4 为 4 条合并链/层（每链 7 op，M=steps*Gq=16 行）；若将 4 组 batch 成 1 条（需 batched BMM + 扩大 scores scratch + 对应 mask 布局）可将 28→7 op/层，省 210 op/波（约占 pair 5000 op 的 4%）。

## 6. 静态核查 #4

### 6.1 `mtp_cells_batch` 未批量化点

- `mtp_qsa_rows`：`for g in 0..G-1` 内 4 个 op（q rmsnorm、k rmsnorm、rope q bmm、rope k bmm）→ 4×4=16 op；可改为 strided compact 后 1 次 `rmsnorm_run(rows=G*nq_l)` / `rmsnorm_run(rows=G*nkv_l)` + batch rope bmm；V scatter G 次 `op_scatter_nd_update_fp16` 可用 1 次 strided compact + 1 次 scatter；gate sigmoid/mul 2×G 次可改 `op_sigmoid_v/op_mul_v`。预计 161→~140 op（-20），G4 省约 0.2–0.5 ms。
- `mtp_cell_body_batch`：stack add `G*S=8` 次 `op_add` 可合并为 1 次 3D broadcast add（`hproj [G,S,H] + eproj [G,1,H]`）；eh 段 29 op → 约 22 op。hnorm 链 10 个小 op 为 fp32 数学保持逐位，不建议改。
- HC read/write 已批量化（cat23 34 op：attn read + attn write + ffn read + ffn write + hc_head read 各一组）。

### 6.2 `w4a8_layer_body_rows` 剩余结构

- QSA：dense 段已批量（strided compact q/k、批量 rmsnorm、1 次 rope q bmm、1 次 rope k bmm、gate sigmoid/mul、o_proj；共约 10 op/层）；KV 5 op/层；attention 为 G 条合并链（pair 4×7=28 op/层）。剩余可改点：GDN 步级 compact/writeback（见下）、QSA attention 4 链合并（需 batched BMM）、HC 1372 op（34 op/层）仍是大项。
- GDN：pair G4S2 每层约 61 逻辑 op，其中 conv/recurrent 实际 kernel 仅 4 个/层，其余 ~57 个是 compact/writeback/alt gather/门控小 op；G4S8 recurrent 块 2400 op（每层 8 kernel + 72 步级 compact/writeback）。这是 device 层最大可压缩 op 面。
- PLE：`ple_device_inject_rows` 逐行循环 `ple_token_math`（每行约 51 op）与 stack add；G1S32 PLE 25 ms/1636 op、G4S8 20.9 ms/1636 op（profile 放大，但 op 占比 27%）；G>1 时可按 step 批量 G 组的 PLE token math（保持每行数学顺序），G1 长 prefill 需内核融合或跨槽并行。
- 小项：`qsa_forward_core_rows` 的 V compact（op_muls_v）可考虑直接让 scatter 读 strided V？op_scatter 需连续 updates，保留。

### 6.3 额外 dummy 状态槽（slots 8→16 物理）改造面与风险

现状 dims：`max_seq=4096, hd=256, nkv_l=1, n_qsa=10, n_gdn=30, nv_l=16, dh=128, C_conv_l=4096, ple_hist_len=9, W=8192`。

- 改动面（按 grep）：
  - `kMaxSlots=8`（`qwen4_device.h:156`）；Options/`PROTO_SLOTS` 校验（cpp 669-672、705）；API 边界校验 `B/G <= im.slots/kMaxSlots`（6581、6620、7101）；`slot_capacity()`/`slot_seq_len()` 等 host 槽接口。
  - 设备状态分配：QSA `kv_k/v` `[nkv_l,slots,max_seq,hd]`（1743-1749）；GDN `gconv_state [slots,4,Cc]`、`gdn_state [slots,nv_l,dh,dh]`（1751-1758）；`ple_hist` host 与 `ple_d_hist` device `[slots*ple_hist_len,W]`（1775、1932）；MTP `mtp_kv_k/v [nkv_l,slots,max_seq,hd]`（1800）；`full_gconv_snap/full_gdn_snap/full_ple_snap` 按全部槽分配（2080-2100）；各类 zero/reset/checkpoint/snapshot 循环（4095-4100、4180-4269、reset_slot_state、mtp_reset_slot 按 `(lkh*slots+slot)*slice`）。
  - 寻址/索引：QSA scatter var_dims `{nkv_l,nslots,Sm,hd}` 与 idx `{h,slot,pos}`；KV gather `kv_gather_idx = lkh*slots+slot`；PLE hist idx `slot*ple_hist_len+h`；GDN cache index；MTP scatter/attn block `(lkh*nslots+slot)`；host `slot_seq_len/slot_seq_ids` 大小 `slots`（627-628、764-765）。
  - alt/verify 结构基于 `kAltGroups=4` 固定 per-layer，与 slots 无关；若用 dummy 槽替代 alt 快照，需要新增逻辑槽→物理槽映射、verify 前后拷贝/提交状态、reset/snapshot 覆盖，且 scheduler（不在本次范围）必须只看到逻辑 8 槽。
- 内存增量估算（每 rank，slots 8→16）：
  - QSA KV：335.5 MB → 671 MB（+335.5）
  - MTP KV：33.6 MB → 67.1 MB（+33.6）
  - GDN state：125.8 MB → 251.7 MB（+125.8）
  - gconv：7.9 MB → 15.7 MB（+7.9）
  - PLE hist：2.36 MB → 4.72 MB（+2.36）
  - full snapshots（batch graph 开启时）：GDN+gconv+PLE 约 +136 MB
  - 合计约 **+640 MB/rank（TP2 约 +1.28 GB）**；若仅 8 个隐藏 dummy 槽同样约 +505 MB/rank（+snapshot 则 ~640 MB/rank），与直接 slots=16 等价。
- 风险/建议：`slots` 是公开 Options 容量并参与 scheduler 槽编号与设备寻址；全量扩容 ~1.28 GB NPU 且没有直接速度收益（除非将 verify 写入 dummy 槽以避免 alt compact/rollback，需同时改 scheduler 与状态提交协议）；Phase 8 不建议先做。若未来做，最小方案是新增 `Options::dummy_slots`/内部物理槽并保持逻辑 `slots`，只为 dummy 分配 verify 所需的 KV/GDN/PLE/MTP 子集，避免倍增 full snapshot。

### 6.4 KV 窗口（pair 图专用小 max_seq=256/512）可行性与风险

- 收益：微基准 gather 512 vs 4096 省约 0.8–1.6 ms/波；mask H2D 省 ~0.13 ms；attention 的 BMM K 维与 softmax/score 长度按窗口缩小，profile `qsa_attn` 5.86 ms/280 op（profile 放大；真实估算上限 ~3–5 ms/波），若大部分随 Sm 缩放可再省 1–3 ms，合计估计 **2–4 ms/波（约 2–5%）**。但 gather 单项实测很小，主要依赖 attention 计算占比，需微基准/图 replay 实测确认。
- 风险/约束：
  - 地址/形状捕获固定：pair graph 的 KV 地址、`Sm`、mask 长度、scores/probs scratch 尺寸必须按窗口重新分配并单独捕获；全局 `max_seq` 同时控制 mask host 大小、KV 分配、kv_idx 校验和 MTP 路径。
  - 正确性：若用环形槽 `pos % window`，历史 K/V 顺序会绕回导致 softmax 行顺序/数值不逐位一致；必须仅当所有请求最大 pos < window（历史完整落在窗口内且顺序自然）时使用窗口缓冲，并保持正常 mask 只 attend ≤pos；pos 接近/超过窗口边界回退到 full-KV eager/plain 路径（scheduler 需知道切换点，且 pair graph 只覆盖 pos<window 阶段）。
  - 回退策略：在 `DeviceQwen4Executor` 按位置阈值选择 pair-window 图或普通 eager G=1..3/G=4 全 KV 路径；scheduler 在分配 burst 时检测 `max positions >= window` 禁用 pair 图窗口；预热切换时需恢复状态/重建图。
- 结论：收益中等偏低、状态/回退复杂度高；在 Phase 8 优先级低于 device argmax 与 GDN compact 优化。

## 7. 回归结果（当前库，默认 env / profile 未开启）

| 门 | 结果 |
|---|---|
| `t34_core1_probe old`（GRAPH_SIZES=1,8 pair=0） | `DONE fail=0` |
| `t34_core1_probe batch8` | `DONE fail=0` |
| `t35_core2_probe all`（2,8 pair=0） | `DONE fail=0` |
| `t36_core3_probe correct` | `DONE fail=0` |
| `t40_dev_probe correct` eager（2,8 pair=0） | `DONE fail=0` |
| `t40_dev_probe correct` pair graph（2,8 pair=1） | `DONE fail=0` |
| `proto-ops-test` | `ALL OK`（需带 custom OPP 环境；缺失时 161001 为环境问题） |
| `proto-fwd-test` CPU | top-1 ` Paris`，inc-vs-freshfull=0 OK |
| `proto-fwd-test` device 默认 | top-1=11751 ` Paris`，inc-vs-freshfull=0 OK，T=2 OK |
| npu-smi | 无残留进程 |

## 8. 优化项排序与 Phase 8 建议

| 优先级 | 项目 | 预计收益 | 成本/风险 | 建议 |
|---|---|---:|---|---|
| P0 | 设备 `op_argmax_last` + 小 D2H 替代 verify/MTP argmax 全 logits D2H + host 扫描 | verify 约 2–3 ms/波，MTP 约 0.5–1.5 ms/次 | 低-中；需 tie/NaN 逐位验证、ACLGraph 捕获验证；接口不变（argmax API 内部换实现） | 先做；用双 rank 输出 + host 合并 `vocab_off`，保留 host argmax 回退开关 |
| P1 | GDN 步级 compact/writeback 削减（strided-output Muls、合并输出写回，或 custom op 支持 strided/批量） | G4S8 省 5–10 ms 级（2400 op 中大头）；pair verify 约 2–5 ms | 中高；需验证 strided output 在 op_muls_v/ACLGraph 的 bitwise 与支持 | 先写独立 ops 探针验证 strided-out/合并写回，再考虑 |
| P1 | QSA attention 4 组链合并为 batched 链（nkv_l=1, pair G=4） | 210 op/波减少，估 1–2 ms | 中；batched BMM + scores/mask scratch 重排，位一致需验 | 可与 Phase 8 设备小步迭代 |
| P2 | MTP QSA/eh_proj 循环批量化 | 161→~140 op，0.2–0.5 ms | 低-中 | 易验证，适合顺手做 |
| P2 | PLE 行循环优化（G>1 按 step 批量 / token-math 融合） | prefill 场景显著（profile PLE 20–25 ms、1636 op）；verify 小 | 中高（逐位敏感） | 先做 G>1 批量，G1 长 prefill 需专门内核设计 |
| P3 | HC 剩余 1372 op/波审查（34 op/层） | 未知，可能是下一个大 op 源 | 中 | 先按 profiler 细分 hc_read_T/hc_write_T 内循环再评估 |
| P3 | KV 小窗口（pair 专用） | 估 2–4 ms/波 | 高（捕获/双缓冲/回退/scheduler） | 暂不做，除非 P0/P1 后仍需要 attention 加速 |
| 不推荐 | dummy 8 物理槽（slots 8→16） | 无直接收益；需改 scheduler/状态提交 | 高内存 +640 MB/rank（~1.28 GB）且改造面大 | 暂不实现 |

关键结论：
1) pair verify 非 profile 84.6 ms（full）/81.8 ms（argmax）；关键 path 是 pair graph + 5000 op。profile 显示（含同步放大）大头依次为 MoE 93.8、GDN 67.8、HC 51.2、QSA 18.0、PLE 6.7 ms；所有 4999 op 中 HC 1372、GDN 2104、MoE 1040、QSA 430、PLE 52。
2) row batch：G1S32 profile total 417 ms（wall 437），G4S8 447（wall 465）；GDN 步级 compact 是 G4S8 op 大头（2400/7599），PLE 行循环是另一 op 大头（1636/5949 与 1636/7599）。
3) MTP G4 full 13.5 ms 的主要可省项是 host fp32 转换（3.4 ms）与 argmax host 扫描/全 logits D2H；kv-only 仅 2.3–3.2 ms。
4) 微基准确认 pinned H2D 无益；device `op_argmax_last` 0.22 ms 远比 D2H+host 扫描省；KV gather/mask staging 本身开销很小，KV 小窗口收益有限。
