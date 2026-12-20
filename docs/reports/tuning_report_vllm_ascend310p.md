# `vllm-ascend310p` 推理引擎全流程调优报告（Engine Tuning Kit）

> **目标主机**：`devixtreme@root@ssh-49.default@10.120.6.4`（容器内 openEuler 24.03 aarch64，96 核 Kunpeng-920，502 GiB RAM，**1× Atlas 300I Duo / 2× Ascend 310P3**，单芯 ~43 GiB HBM，实测 `FRACTAL_NZ` GEMV 带宽 `142.52 GB/s`）  
> **目标仓库**：`/root/llm/src/vllm-ascend310p`（基线 `7983786` → 阶段一提交 `c3f47d9` → 最终提交 **`7289438`**，远端/本地/GitHub 三端完全同步）  
> **目标模型**：`/root/llm/models/qwen4-35b-a3b-w4a8` 及软链接 MTP 版本 `/root/llm/models/qwen4-35b-a3b-w4a8-mtp`（40 层：30× GDN + 10× QSA + 1× PLE@L2 + HC4 + 256E/Top8 W4A8 MoE + 1× MTP）  
> **证据分级**：下文所有带数据的结论严格标注 `实测`、`推算` 或 `设计`。

---

## 1. 全程调优成果总览（40 层完整模型，`实测`）

| 阶段 / 实验 | 硬件 | 关键配置 | `p2` 中文稳态 (`tok/s`) | `code_py` 编程稳态 (`tok/s`) | `Batch=4` 聚合 (`tok/s`) | KV 容量 (`tokens`) | 单芯显存 (`GiB`) | 相对基线倍率 (单流 / B=4) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **B0** (`7983786`) | 1× 310P3 | Eager, FP16 dense | `2.950` (`339.0ms`) | — | `10.71` | `38,684` | `26.63` | `1.00× / 1.00×` |
| **E1** | 1× 310P3 | `npu_scatter_nd_update_` + NZ | `2.948` (`ABBA 2.988`) | — | `10.91` | `38,684` | `25.83` | `1.01× / 1.02×` (Prefill `-12.2%`) |
| **E2** | 1× 310P3 | 无异常 RoPE + `bk2` Gather + HC | `3.364` (`297.4ms`) | — | `12.54` | `38,684` | `26.35` | `1.14× / 1.17×` (Prefill `-19.7%`) |
| **E3.5** (`c3f47d9`) | 1× 310P3 | `ACLGraph [1,2,4]` + FP32 HC | `13.255` (`75.4ms`) | — | `34.07` | `38,684` | `26.36` | `4.49× / 3.18×` |
| **E4** (`c3f47d9`) | 2× 310P3 | `TP=2` + `ACLGraph [1,4]` | `16.546` (`60.4ms`) | — | `42.44` | `144,725` | `17.47` | `5.61× / 3.96×` |
| **E5 (`TP=1`)** | 1× 310P3 | + 选择性 `W8A8_DYNAMIC` (`K=0`) | `14.878` (`67.2ms`) | — | `36.35` | `45,966` | `24.60` | `5.04× / 3.39×` |
| **E5 (`TP=2`)** | 2× 310P3 | + 选择性 `W8A8_DYNAMIC` (`K=0`) | `17.671` (`56.6ms`) | — | `44.39` | **`147,456`** | **`17.08`** | `5.99× / 4.15×` |
| **E6 (`TP=1 K=3`)** | 1× 310P3 | + 原生 `MTP K=3` `[1,2,3,4,8,16]` | `23.675` | `25.788` | `46.23` (`K=1: 46.61`) | `17,944` | `25.17` | `8.03×–8.74× / 4.32×` |
| **E6 (`TP=2 K=3`)** | 2× 310P3 | + 原生 `MTP K=3` `[1,4]` | `31.192` | `34.071` | `23.67` (eager) | `59,489` | `19.16` | `10.57×–11.55×` |
| **E7 (`TP=1 K=0`)** | 1× 310P3 | + 零同步 `ms_attn/post` + QSA 去转置 | **`19.034`** (`52.5ms`) | **`19.034`** | **`42.27`** | `45,966` | `24.60` | **`6.45× / 3.95×`** |
| **E7 (`TP=1 K=3`)** | 1× 310P3 | + `MTP K=3` `[1,2,3,4,8,16]` | **`29.946`** | **`32.102`** | **`52.28`** | `17,944` | `25.17` | **`10.15×–10.88× / 4.88×`** |
| **E7 (`TP=2 K=1`)** *(均衡推荐)* | **2× 310P3** | + `MTP K=1` `[2,8]` | **`32.938`** | **`31.637`** | **`57.67`** *(峰值 `61.46`)* | **`96,413`** | `19.20` | **`11.17× / 5.38×`** |
| **E7 (`TP=2 K=3`)** *(单流极限)* | **2× 310P3** | + `MTP K=3` `[1,4]` | **`42.580`** | **`45.158`** *(E2E `38.39`)* | `23.35` (eager) | `59,489` | `19.15` | **`14.43×–15.31×`** |

> [!NOTE]
> 所有实验严格隔离 `PYTHONPATH`（排除远端 `/root/llm/tools/vllm_qwen4_310p` 旧原型目录），每轮运行前后均通过 `npu-smi info` 确认两颗 310P3 芯片完全独占且无残留进程。全部优化严格收敛在 `tools/qwen4_310p/qwen4_310p_patch.py` 单文件内，**零 C++ OPP 重编风险、零 `vllm` 核心侵入**。

---

## 2. 分阶段关键技术拆解与避坑记录

### 阶段 0–3（`7983786 → c3f47d9`：E1–E4）
1. **Repeat-3 确定性漂移根因（`实测`）**：排除脏 KV/SSM 缓存，微基准定位为 310P CANN 对大 K 窄矩阵 FP16 GEMM（如 HC `8192→272`）的 ±1 ULP split-K 非确定性。
2. **E1（`npu_scatter_nd_update_` + NZ）**：单测拦截远端 `02:09` 原型中 `torch_npu.scatter_update_` 在 `as_strided` 视图静默破坏邻槽（高达 878 万元素）的致命 bug，改用位精确 `torch_npu.npu_scatter_nd_update_`（20/20 单测 + 25M 混合池 `torch.equal=True`）；开启 `W4SparseMoE`/HC/`lm_head` 的 `FRACTAL_NZ (29)` 转换（Prefill `-12.2%`，显存 `-800 MB`）。
3. **E2（无异常 RoPE + `bk2` Gather + HC）**：消除 QSA RoPE 每步 10 次 C++ `RuntimeError("cos != nullptr")` 异常栈开销（改直调 `torch_npu._npu_rotary_embedding`），新增 `_strided_gather_rows_310p` 并去除冗余 `old_state` gather，单流稳态 `+14.1%`、Prefill `-19.7%`。
4. **E3 & E3.5（单卡 `ACLGraph FULL_DECODE_ONLY`）**：逐一打通 4 处图捕获阻塞（将 L2 PLE `ngram_ids` + CPU 查找提升至 `prepare_inputs` 固定地址 staging buffer；向量化纯设备 `_ple_short_conv_310p`；纯设备固定形状 masked paged GQA `_dispatch_qsa_310p`；补齐 `seq_lens` 与 MRoPE 原地刷新），并将 HC 全部恢复为 FP32（图内仅 `<0.7 ms` 代价），实现单卡 **`2.95 → 13.26 tok/s`（4.49×）**，图与 Eager `cos = 0.999992 / max_diff = 0.000`。
5. **E4（双芯 `TP=2 + ACLGraph`）**：修复 `_ple_emb_fwd_310p` 漏调 `_reduce_etp_embeddings` 导致的 Rank 1 词表丢失 bug（4L 对拍 `3/10 → 10/10`）；探明 310P3 硬件捕获事件上限——`TP=2` 每图约 81 个 HCCL 集合，捕获 3–4 张图会触发 `driver error:no event resource`，锁定 2 图档（`[1, 4]` 或 `[2, 8]`）完全稳定。

### 阶段 4（`c3f47d9 → 7289438`：E5–E7 高 ROI 演进路线）
1. **E5（选择性加载期 `W8A8_DYNAMIC`）**：
   - 先用 30 秒 `NPUGraph` 微基准筛除全部退化形状（`out_proj`/`o_proj`/`shared`/`hc` 在 W8A8 下仅 `0.81×–0.98×`），**仅对胜出的 41 个大矩阵**（30× `GDN in_proj_qkvz`、10× `QSA qkv_proj`、1× `lm_head`，微基准 `1.42×–2.08×`，`cos ≥ 0.99992`，`NPUGraph_eq=True`）启用加载期对称逐通道 INT8 量化。
   - 40 层实测：`TP=1` **`13.26 → 14.88 tok/s`（+12.2%，显存再省 `1.14 GiB`）**；`TP=2` **`17.67 tok/s`（+6.8%，`batch=4` `44.39 tok/s`，`147,456` KV tokens）**。默认关闭（`QWEN4_310P_DENSE_W8A8="0"`）确保默认严格无损，按需开 `=1`。
2. **E6（原生 `MTP-1..3` 投机解码 + `ACLGraph`）**：
   - 构建零拷贝软链接权重 `/root/llm/models/qwen4-35b-a3b-w4a8-mtp`（仅新增 `408 MiB` `mtp.w4a8.safetensors`，`95,515` 键零缺失）。
   - 打通 `AscendMTPSpeculator310`（`engram_config=None`）、`AscendQwen4ExpMTP` `W4SparseMoE`/FP16 HC/W8A8 加载、`UniformTypeKVCacheSpecs(MambaSpec)` 块表宽度、多 token `q_len = K+1` 纯设备 QSA/PLE 验真、及 `AutoRegressiveAclGraphManager310.run_fullgraph` 同步，顺带修复了原有 `K=0` 下 PLE `all_token_ids.cpu` 同步缺陷；4 层 `K=1/K=2` 与 `K=0` 逐 token **100% 位精确（`32/32`, `48/48`）**。
   - 按 `speculative-decoding` 曲线扫测 `K=1/2/3`：`K=3` 触达单流拐点（平均接受长度 `A = 2.63–3.04 tokens/轮`，`TP=2` 单流达 `34.07 tok/s`）；`TP=2 K=1 ([2, 8])` 在双芯事件额度内兼顾高单流（`25.9 tok/s`）、高并发（`50.8 tok/s`）与 `96K` KV。
3. **E7（Amdahl 否决低 ROI C++ 核 → 纯运行时零同步 + QSA 去转置再提速 +24%–36%）**：
   - **严格遵循 `kernel-iteration` 5% Amdahl 门禁**：40 层同图批量 `NPUGraph` 实测证明原候选三项 L4 AscendC 核理论上限均 `< 5%`（`down_reduce 512/2048` 仅 **`0.39%`**，`GDN stride(0)` **`3.26%`**，`HC` 元素级 **`3.49%`**），果断否决避免低收益 OPP 重编。
   - **反而暴露出 `~23–28 ms` 图外空洞与 `18.3 ms` QSA 转置税（`实测`）**：
     - **E7-A**：绕过 `AscendQwen4ExpModelState` 每步构造的 310P 无用 A2/A3 `lightning_indexer` / `gbsa` 元数据（省 **`~10.6–11.6 ms/步`**）。
     - **E7-B**：消除 `_postprocess_state_310p` 中的 `bool(valid.any())` 整流 D2H 同步与 `nonzero`（`K=0` 零开销空操作；`K≥1` 改用 pinned CPU 镜像 + 异步拷贝，省 **`~6–13 ms/步`**）。
     - **E7-C**：`_dispatch_qsa_310p` 新增 `Hkv==1`（`TP=2`）零转置直通及 `MKV≥512` 逐 KV 头 BMM（10 层 `NPUGraph` `cos=1.000000, mad=0.0`，`B=4 @ 4K` 由 `27.87 ms → 12.16 ms`，`TP=2` 降至 `4.08 ms`）。
   - 40 层全线再飙升 **+23%–36.5%**：单芯 `K=0` 突破 **`19.03 tok/s`（`52.5 ms/步`，达当前权重 310P3 真实带宽极限 70%+）**，单芯 `K=3` 达 **`32.10 tok/s` / `B=4 52.28 tok/s`**，双芯 `K=1` 均衡档达 **`32.94 tok/s` / `B=4 57.67 tok/s`（峰值 `61.46`）**，双芯 `K=3` 单流峰值冲上 **`45.16 tok/s`（15.31× 基线）**！

---

## 3. 正确性、边界回归与发布检查清单

- [x] **4 层全边界回归（E7）**：`p2`（32 tok）、`batch=3 → pad4` 填充批（24 tok）、`1728 tok` 超长跨 14 个 QSA KV block 全部在 `k0_eager`、`k0_cg`、`k1_cg`、`k2_cg` 下 `exact=True`、零 NaN/Inf（`实测`）。
- [x] **默认无损兼容门**：`QWEN4_310P_DENSE_W8A8=0`（默认）、`K=0`、`ACLGraph [1, 2, 4]` 在原始无 MTP 权重 `/root/llm/models/qwen4-35b-a3b-w4a8` 上通过回归（`实测`）。
- [x] **多提示语义与数学检验**：中文自注意力问答、英文 PagedAttention 问答、Python LRU Cache 编码、数学推理（`3x+7=22 → x²+1=26`）全部流畅准确（`实测`）。
- [x] **版本与卫生**：仅修改 `tools/qwen4_310p/qwen4_310p_patch.py` 与 `tools/qwen4_310p/README.md`，`py_compile` 通过、无未跟踪文件、无调试打印、NPU 0 & 1 退出后完全空闲。

---

## 4. 生产推荐配置与回滚路径

### 通用环境变量
```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export LD_LIBRARY_PATH="/root/llm/src/vllm-ascend/vllm_ascend:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="/root/llm/src/vllm-ascend310p:/root/llm/src/vllm-ascend310p/tools/qwen4_310p:${PYTHONPATH:-}"
export QWEN4_310P_W4A8_PATCH=1
export QWEN4_310P_DENSE_W8A8=1      # 可选：=0 为严格无损 FP16 稠密层；=1 启用选择性 W8A8_DYNAMIC
export TASK_QUEUE_ENABLE=1          # ACLGraph 必须为 1（仅 enforce_eager=True 时可用 2）
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

### 四档推荐场景
1. **双芯线上服务均衡档（推荐默认 Serving，`32.9 tok/s` 单流 + `57.7 tok/s` B=4 + `96K` KV）**：
   - `ASCEND_RT_VISIBLE_DEVICES=0,1`, `VLLM_ENABLE_V1_MULTIPROCESSING=1`, `tensor_parallel_size=2`, `model=/root/llm/models/qwen4-35b-a3b-w4a8-mtp`, `speculative_config={"method": "mtp", "num_speculative_tokens": 1}`, `compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [2, 8]}`
2. **双芯单流极限低延迟档（`42.6–45.2 tok/s` 单流 + `59.5K` KV）**：
   - 同上，改为 `num_speculative_tokens=3`, `cudagraph_capture_sizes=[1, 4]`
3. **单芯低成本极限档（1× 310P3，`30–32.1 tok/s` 单流 + `52.3 tok/s` B=4）**：
   - `ASCEND_RT_VISIBLE_DEVICES=0`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `tensor_parallel_size=1`, `num_speculative_tokens=3`, `cudagraph_capture_sizes=[1, 2, 3, 4, 8, 16]`
4. **单/双芯无投机大 KV 档（`19.0 tok/s` 单芯 / `147K` KV 双芯）**：
   - 不传 `speculative_config`（原权重 `/root/llm/models/qwen4-35b-a3b-w4a8` 即可），`TP=1` 用 `[1, 2, 4]`，`TP=2` 用 `[1, 4]`

### 回滚方式
- **运行时回退**：`QWEN4_310P_DENSE_W8A8=0`（回退 FP16 稠密层）、移除 `speculative_config`（关闭 MTP）、`enforce_eager=True`（关闭 ACLGraph）。
- **代码一键回退**：
  - 回退至 E3.5/E4：`git checkout c3f47d9 -- tools/qwen4_310p/qwen4_310p_patch.py tools/qwen4_310p/README.md`
  - 回退至初始基线：`git checkout 7983786 -- tools/qwen4_310p/qwen4_310p_patch.py tools/qwen4_310p/README.md`
