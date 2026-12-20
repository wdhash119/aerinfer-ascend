# Phase 8-B 设备优化报告（T-45）

日期：2026-12-19
范围：`qwen4_device.h/.cpp`；未修改 `ascend_ops.h/.cpp`（strided-out 直接复用既有 `NdView` 输出视图，探针证实可用）、未改 scheduler/engine。
默认行为：无环境变量时保持原有数值与 API 语义；所有逐位门通过。

## 1. 交付文件与 md5（本地 = 远端）

| 文件 | md5 |
|---|---|
| `include/proto/models/qwen4_device.h` | `7b5116f3f82d242279ef3bcf0a39120d` |
| `src/models/qwen4_device.cpp` | `7f3b095ef51efde29b9c376ca506658f` |
| `include/proto/device/ascend_ops.h` | `d74aee06a57e83e0b43471e8700cdf7e`（未改） |
| `src/device/ascend_ops.cpp` | `065d6032eef60aa35aeca80216ee2207`（未改） |
| `scratch/t45_probe.cpp` | `63b34a91c70a41bfbaf65b6235afc79d` |
| `scratch/t45_ops_probe.cpp` | `f312df1919495f3937e03452b22cc4fd` |

临时报告与日志在远端 `/root/t45_ops/`，本地探针/报告在 `D:\workspace\ascend\scratch\`。

## 2. P0：设备侧 argmax（verify_pairs_step_argmax / mtp_cells_batch_argmax）

实现：
- 新增每 rank 的 `logits_topk_val`（fp16 `[kMaxBatch*2]`）/`logits_topk_idx`（int64 `[kMaxBatch*2]`）与 host 小缓冲；新增 `std::atomic<bool> argmax_dev_disabled`（运行期 op 失败一次后禁用设备路径）。
- `run_rows` 增加 `argmax_mode/argmax_out`：pair graph replay 后（或 eager body 后）每 rank 对本地 `logits_local [rows,vocab_l]` 调 `op_topk_last(..., k=2)`；只 D2H `rows*2` 个 fp16 值 + int64 索引（每 rank 约 160 B/行，不再 D2H 全 logits）。
- host 合并由新函数 `proto::models::detail::merge_topk_argmax` 完成：按 `vocab_off` 升序跨 rank 取 top1 最大（相等保留较小全局 id），与旧 host `max_element` 首个最大值语义一致。
- 回退规则：任一行任 rank `top1 == top2`（同 rank tie）、top1/top2 非有限（NaN/±inf）、topk 返回乱序、索引越界、或 `op_topk_last` 返回失败 → 该次调用自动做旧全 logits D2H + `host_logits_argmax`；op 失败会置位 `argmax_dev_disabled` 后续直接走旧路径。
- `verify_pairs_step_argmax` 与 `mtp_cells_batch_argmax` 保持原函数签名/校验/rollback/状态语义；MTP argmax 仍填 `sample_hidden`/`multi_out`，只替换 logits 获取方式。
- `StageProfile` 追加诊断计数 `argmax_dev_calls`/`argmax_fallback_calls`（默认 0；不改变旧字段）。

验证：
- `t45_probe unit`：`detail::merge_topk_argmax` 7 项全通过（跨 rank 正常选择、跨 rank 等值选小 id、反序输入按 `vocab_off` 排序、同 rank tie 拒绝、NaN/非有限拒绝、乱序拒绝、越界拒绝）。
- `t45_ops_probe` 合成 topk 数组：`[row1]` top1=top2=5.0 时返回值为 tie（i0=1,i1=4），merge 逻辑据此触发回退；NaN 行 top1=NaN 被拒绝；全等行被拒绝。
- 真实模型 `t45_probe correct`：G=4 三个 slot 组合、G=1/2/3，全部 `argmax_dev_calls=1, argmax_fallback_calls=0`，argmax 与 full logits host `max_element` 逐项一致，multi bitwise；MTP G=1/2/4 同样 `dev=1`、argmax/sample/multi 逐位一致；rollback 后继续生成与 full 版逐位一致；重复参数错误仍抛异常。
- eager 与 pair graph 两种 `PROTO_PAIR_GRAPH=0/1` 均通过；TP1 通过。pair graph 捕获节点数由 5000 降至 4250（见下），topk 在 graph replay 之后、同步之前入队，因此重放后 topk 读到当次 logits；未改动图内 4250 个节点。
- 旧路径 `verify_pairs_step`/`forward_rows` 保持不变；`t40_probe correct` eager/pair fail=0。

性能（同机同会话；详细日志 `pfinal_perf_pair.log`、`pfinal_wall_pair.log`、`pfinal_perf_eager.log`、`pfinal_wall_eager.log`）：

| 场景 | T-44 基线 (ms) | T-45 (ms) | 变化 |
|---|---:|---:|---:|
| pair graph verify full（G4S2） | 81.9–83.4（t40） | 82.05（t45 perf）/83.71（t44 wall） | 基本不变 |
| pair graph verify argmax（G4S2） | ~81.7 | **72.07**（t45 perf）/72.83（t44 wall） | **约 -9.6 ms（-11.7%）** |
| eager verify full | 125.3（T-44 wall） | 103.9（T-45 wall） | 约 -21 ms（含主机负载波动，供参考） |
| eager verify argmax | 123.0（T-44 wall） | 94.8（T-45 wall） | 约 -28 ms（含负载波动） |
| MTP G4 full | 12.9–13.5 | 11.41 | 约 -1.5~-2 ms |
| MTP G4 argmax | 12.9–13.0 | **6.72**（t45 perf）/7.69（t44 wall） | **约 -5.5~-6.3 ms** |
| MTP G4 kv-only | 2.17–2.29 | 1.72 | 约 -0.5 ms |
| MTP G1 argmax | 6.53（T-44 wall 7.37） | 5.37（T-44 wall 对比） | 约 -1.1 ms |

同一 t45 perf 进程中 full vs argmax 差值：pair graph full 82.05 vs argmax 72.07 = **9.98 ms**；eager 进程因主机负载抖动出现异常排序（单次 median 98 vs 115 ms，最小/最大重叠），以 `t44_prof_probe wall` 的 103.9/94.8 与 pair graph 为准。MTP full-argmax 差 4.69 ms。

## 3. P2：MTP 批量循环削减

改动：
- `mtp_cell_body_batch`：`G*S` 次 stack `op_add` → 1 次 3D broadcast `op_add_v`（`[G,S,H] + [G,1,H]`，用 `nd_dense(eproj,{G,1,H})` 等价视图，无 stride-0）。
- `mtp_qsa_rows`：
  - q/k 投影切片各 1 次 strided `op_muls_v` compact 到 `q_norm_in/k_norm_in [G,qdim_l/kvdim_l]`；
  - 2 次 `rmsnorm_run(rows=G*nq_l / G*nkv_l)`（原 2G 次）；
  - 2 次 batched `op_bmm(batch=G, M=nq_l/nkv_l, K=hd, N=hd)` rope（原 2G 次）；
  - V：1 次 strided compact + 1 次 `op_scatter_nd_update_fp16`（原 G 次 scatter）；
  - gate：1 次 strided-input `op_sigmoid_v` + 1 次 `op_mul_v`（原 2G 次）。

验证：
- `t36_core3_probe correct`：`DONE fail=0`；A1 G1 vs legacy `maxabs=0 bit=1`、A2 G4 vs per-slot rows `maxabs=0 bit=1`、A3 kv-only、A4 head、A5 reset 全部通过；`t45_probe correct` MTP G1/2/4 argmax/full/sample/multi 逐位一致，MTP KV 状态一致。
- op 数（profile `cat_ops` / `op_launches`）：MTP G4 full 161→**128**（-33，-20.5%），kv-only 66→**39**（-27，-40.9%），G4 argmax 129（full 128 + 1 次设备 topk）。
- 时间：G4 argmax 约 7.20→6.72 ms；kv-only 2.25→1.72 ms；full 11.4–12.7 ms（受主机波动，整体方向一致）。

## 4. P1a：strided-out 支持与 GDN 步级 writeback/compact 削减

先验探针 `t45_ops_probe`（独立进程，不改库）：
- 构造 `NdView out = nd_strided(buf, {G,C}, {S*C,1}, {R,C}, t*C)`（目标为 `[R,C]` 缓冲中 `g*S+t` 行），验证现有 wrapper 的 strided 输出：
  - `op_muls_v`：t=0/1 均 bit-exact，未选中行保持 sentinel 不变；
  - `op_cast_v` fp32→fp16：bit-exact；
  - `op_mul_v`：bit-exact；
  - `AclGraphHandle` 捕获/回放：首次及更新输入后回放均 bit-exact。
- 结论：既有 `op_*_v` 的 `NdView` 输出已经支持 strided，无需改 `ascend_ops` API（保持旧 API 不变）。

GDN 改动（`gdn_forward_rows`）：
- alt conv 每步：输入 `for g` G 次 Muls → 1 次 strided-input `op_muls_v`；输出写回 G 次 Muls → 1 次 strided-output `op_muls_v`（每次省 2(G-1) 个 op）。
- G>1 recurrent 每步：`for g` 写回 `gdn_o_out` → 1 次 strided-output `op_muls_v`（每步省 G-1 个 op）。
- 其余 5 个步级 compact（l2q/l2k/bv/beta/g）本身已是每张量 1 次 strided-input op，未再合并；保持数学/顺序不变。

op 数与验证：
- pair verify G4S2 GDN 相关 launch：2104→**1564**（-540，-25.7%；对应 `cat14+15+16+17 = 60+240+510+754`）；全 verify op 4999→4249。
- rows G4S8 GDN：3000→**2280**（-720，-24.0%；`cat15` 2400→1680）。
- 逐位：`t35_core2_probe all` fail=0（verify G=4 maxabs=0 bitwise=1、rollback 全 0）；`t45_probe correct` 新增 `[G4S8] forward_rows vs per-slot S8 bitwise=1`；`t34_core1_probe old/batch8` fail=0。

## 5. P1b：QSA attention 链批量化

实现：`qsa_forward_core_rows` 在 `nkv_l == 1 && G > 1` 时，将 G 条 group 链合并成 1 条 3D 批处理链：
- `op_bmm(batch=G, M=steps*Gq, K=hd, N=Sm, trans_b=true)`（QK）；
- `op_muls`/`op_cast`（`{G, M, Sm}`）；
- `op_add_v` dense scores + `attn_mask_dev`（布局 `[R,Gq,Sm]` 等价 `[G,steps*Gq,Sm]`）；
- `op_softmax_last`/`op_cast`；
- `op_bmm(batch=G, M=steps*Gq, K=Sm, N=hd, trans_b=false)`（PV），输出到 `attn_b [G,Mrows,hd]`。
- `G == 1`（原 G=1 单链）及 `nkv_l != 1`（TP1 的 `nkv_l=2` 原逐行 else 分支）保持原路径不动，确保旧 G1/TP1 行为不变。

验证：
- `t35_core2_probe all`（G4 verify vs 单 token reference）fail=0，logits/multi maxabs=0 bitwise；
- `t45_probe correct` G4S2 pair/eager、G4S8 rows、TP1（`PROTO_TP=1`）均 fail=0；G4S8 rows 对比 per-slot S8 逐位一致；
- pair graph 捕获/重放 bitwise 通过（`t40_probe correct` pair/eager、`t45_probe correct` pair）。
- op 数：pair verify QSA 总计 430→**220**（attention 280→70；G4S8 同样 -210）；全 verify op 4249（pair graph 捕获 **4250**，原 5000，-15.0%）；rows G4S8 6669（原 7599，-12.2%）；rows G1S32 5949 不变。
- 时间：pair graph wall 82.05/72.07 ms（与 P1 前 81.98/72.62 基本一致，说明 5000 op 的 pair wave 主要是 compute/memory-bound，减少 750 个小 op 未明显缩短 wall；profile 序列化模式下 G4S8 total 446.9→427.8 ms，QSA 27.9→19.4 ms，属预期但非端到端 wall 收益）。rows wall：G1S32 262.4 ms（T-44 262.8），G4S8 258.3–267.8 ms（T-44 263.7，噪声内）。

## 6. 最终 op 数与性能汇总

| 指标 | T-44 | T-45 | 备注 |
|---|---:|---:|---|
| pair graph 捕获节点数 | 5000 | **4250** | eager pair full 4249（argmax +1 topk） |
| verify eager op_launches (G4S2) | 4999 | 4249（argmax 4250） | HC 1372、GDN 1564、QSA 220、MoE 1040、PLE 52、head 1 |
| forward_rows G4S8 op | 7599 | **6669** | GDN 2280、QSA 220 |
| forward_rows G1S32 op | 5949 | 5949 | G=1 路径未改 |
| MTP G4 full op | 161 | **128** | argmax 129（+topk） |
| MTP G4 kv-only op | 66 | **39** | |
| pair graph verify argmax | ~81.7 ms | **72.07 ms**（t45 perf）/72.83（t44 wall） | 约 -9.6 ms |
| pair graph verify full | ~81.9–83.4 ms | 82.05 ms | 不变 |
| eager verify argmax / full | 123.0 / 125.3 ms | 94.8 / 103.9 ms | 含主机负载波动 |
| forward_rows G1S32 wall | 262.8 ms | 262.4 ms | |
| forward_rows G4S8 wall | 263.7 ms | 258.3–267.8 ms | 噪声内 |
| MTP G4 argmax / full / kv-only | ~12.9 / ~13.0–13.5 / ~2.2 | **6.72 / 11.41 / 1.72 ms** | t45 perf |
| MTP G1 argmax | 6.53 ms | 5.37 ms | t44 wall |

profile 分项（T-44 → T-45，含同步放大，仅相对参考）：pair eager full total 259.4→254.2 ms，GDN 67.8→67.1（GDN 细分 conv/recurrent/rest 在同步放大下变化不显著），QSA 17.9→16.9，MoE 93.8→93.2；rows G4S8 profile total 446.9→427.8（GDN 86.5→86.4、QSA 27.9→19.4、MoE 181→180.6）；MTP G4 argmax wall 15.4→9.39 ms（profile）。

## 7. 失败/放弃项与残余

- 无功能项放弃；strided-out 探针一次因探针输入构造无符号下溢造成假失败（`size_t` 减法），修正后全部 bit-exact。
- P1a/P1b 显著降低了 op 数（pair -15%、G4S8 -12.2%），但端到端 wall（pair graph / rows）基本不变：说明当前 pair wave 受计算/带宽/同步主导而非 launch-bound；P0 是 wall 收益主来源。未进一步改 custom op（如 recurrent 接受 strided 输入以省 5 次 step compact），属于后续可选。
- P0 回退路径的“实际模型 tie 触发”无法用自然 logits 强制；已用合成 topk tie/NaN 数组 + `merge_topk_argmax` 单元测试覆盖判定逻辑，且回退逻辑复用原 host 扫描路径（t40/t35 旧路径验证）。
- `op_topk_last` 目前在 pair graph 外对 `logits_local` 执行（未加入 4250 节点图），后续可评估将其捕获进图以再省一次小 launch（需图内输出 topk 缓冲并处理双 rank 合并）。
- 残余可优化：HC 1372 op/波仍是大头；PLE row-loop 1636 op（G1S32）；GDN 5 个 step compact 可考虑 custom op strided 输入；pair verify 70% 时间仍在主体计算。

## 8. 回归门（最终代码）

| 门 | 结果 |
|---|---|
| `t45_probe unit` | fail=0（merge tie/NaN/排序/越界 7 项） |
| `t45_ops_probe` | fail=0（strided-out Muls/Cast/Mul/Graph replay bit-exact；topk tie/NaN 数组） |
| `t34_core1_probe old` / `batch8`（GRAPH_SIZES=1,8 pair=0） | DONE fail=0 |
| `t35_core2_probe all`（2,8 pair=0） | DONE fail=0（verify bitwise maxabs=0；rollback 全 0） |
| `t36_core3_probe correct` | DONE fail=0（legacy/per-slot bitwise） |
| `t40_dev_probe correct` eager / pair | DONE fail=0 / fail=0 |
| `t45_probe correct` pair / eager / TP1（PROTO_PAIR_GRAPH=1、0、PROTO_TP=1） | fail=0 / fail=0 / fail=0；10 项 argmax dev=1 fb=0 |
| `t45_probe correct` G4S8 vs per-slot S8 | bitwise=1 |
| `proto-ops-test` | ALL OK |
| `proto-fwd-test` device / CPU | 11751 ` Paris`，inc-vs-freshfull=0 / OK，T=2 OK |
| `npu-smi` | 无残留进程 |

原始日志集中在 `/root/t45_ops/`：`p0_unit.log`、`p0_correct_pair.log`、`p0_correct_eager.log`、`p0_perf_pair.log`、`p0_perf_eager.log`、`p2_t36.log`、`p2_correct.log`、`p2_perf_pair.log`、`p1a_ops_probe.log`、`p1a_t34_old.log`、`p1a_t34_b8.log`、`p1a_t35.log`、`p1a_t45c.log`、`p1b_t34b8.log`、`p1b_t35.log`、`p1b_t45c.log`、`p1b_t45c2.log`、`pfinal_profile.log`、`pfinal_perf_pair.log`、`pfinal_perf_eager.log`、`pfinal_wall_pair.log`、`pfinal_wall_eager.log`、`fin_t34o.log`、`fin_t36.log`、`fin_t40e.log`、`fin_t40p.log`、`fin_t45e.log`、`fin_t45_tp1.log`、`fin_ops.log`、`fin_fwd_dev.log`、`fin_fwd_cpu.log`。
