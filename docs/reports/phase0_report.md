# Phase 0 Report — Baseline Freeze & CANN 9.3 / Ascend 310P3 C++ Hardware Probe

- **Host**: `devixtreme-ssh49` (`10.120.6.4:30022`, aarch64 openEuler 24.03, 2× Ascend 310P3 / 44 GB HBM each, driver `npu-smi 25.3.rc1`)
- **Remote tree**: `/root/llm/src/ascendllm`；探针源码与产物：`/tmp/probe_310p/{probe.cpp,probe,probe_all.log}`
- **Local report**: `D:\workspace\ascend\scratch\phase0_report.md`；本地探针源码副本：`D:\workspace\ascend\scratch\probe\probe.cpp`
- **CANN 9.3 环境**：`source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh` + `ASCEND_CUSTOM_OPP_PATH=/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:$ASCEND_CUSTOM_OPP_PATH`
- **Link line**: `g++ -O2 -std=c++20 -I/usr/local/Ascend/cann-9.3.0-beta.2/include -L/usr/local/Ascend/cann-9.3.0-beta.2/lib64 probe.cpp -o probe -lascendcl -lopapi -lnnopbase -lhccl -ldl -lpthread`

## 1. Sync Check & Frozen Baseline

### 1.1 Local vs Remote source sync

- Local `D:\workspace\ascend\ascendllm`（排除 `build/`）共 **51** 个文件，远端 `/root/llm/src/ascendllm` 同样 **51** 个文件。
- 逐文件 MD5 全部一致（51/51 match；包含 `CMakeLists.txt`、`README.md`、`apps/`、`docs/`、`include/`、`src/`、`third_party/cpp-httplib`、`tools/`）。

### 1.2 `proto-bench` baseline（`ascend310p`, `--decode 8 --runs 2 --warmup 1`, `OMP_NUM_THREADS=16`）

| Metric | Run 0 | Run 1 | Median |
|---|---:|---:|---:|
| prefill | 0.422 s (11.84 tok/s) | 0.402 s (12.44 tok/s) | **0.412 s** (12.14 tok/s) |
| decode | 153.4 ms/tok (6.52 tok/s) | 146.8 ms/tok (6.81 tok/s) | **150.1 ms/tok** (6.66 tok/s) |

- `load=0.10 s`，`device=ascend310p`，`prompt_tokens=5`，`decode_tokens=8`，`spec_k=0`。
- 测量命令：`flock /tmp/ascendllm_bench.lock bash -c "OMP_NUM_THREADS=16 ./build/proto-bench $MODEL --device ascend --decode 8 --runs 2 --warmup 1"`。
- `npu-smi info` before/after：无残留进程（0 processes）。

### 1.3 HTTP `proto-serve` SSE baseline（port 18008, `--device ascend --slots 4`, `max_tokens=32, temperature=0`）

- 服务启动：`OMP_NUM_THREADS=16 ./build/proto-serve --model $MODEL --device ascend --port 18008 --slots 4`（前台脚本内启动/轮询 `/health`/压测/`kill`）。
- `/health` 在启动后 **1.01 s** 可访问（冷启动上传主要发生在首个请求/Warmup）。
- Warm-up（1 次 SSE，32 tokens）：**11,047.5 ms**（包含冷启动 3.8 GB 权重上传/转换）。

| Case | tokens | total latency | client TTFT | derived TPOT | throughput |
|---|---:|---:|---:|---:|---:|
| c=1 (1 req) | 32 | **7,714.5 ms** | 7,713.9 ms | ~0.02 ms（见下） | **4.15 tok/s** |
| c=4 (4 concurrent reqs) | 4 × 32 = 128 | per-req 21,282–21,590 ms (avg **21,441.6 ms**)，makespan **21,594.8 ms** | 同 total | ~0.02 ms | **5.93 tok/s aggregate**（avg per-req 1.49 tok/s） |

- **重要基线现象/坑**：当前 `proto-serve` 在 `handle_chat_completions` 中先把所有 SSE `data:` 块拼到 `std::ostringstream`，生成结束后一次性 `res.set_content(response, "text/event-stream")` 返回。因此客户端观测到的 **TTFT == 整个请求耗时**，`derived TPOT ≈ 0.02 ms` 只是同包到达的测量假象；真实每 token 延迟只能由 `total/32 ≈ 241 ms/tok`（c=1）估算。若 Phase 1–4 需要真实 TTFT 指标，必须改成 chunked/流式 flush。
- c=4 相对 c=1 的聚合吞吐比为 **5.93/4.15 = 1.43×**。
- 服务器已 `kill` 并 `wait`；`npu-smi info` 显示 0 processes。

## 2. Hardware Probes A–F（CANN 9.3.0-beta.2, 310P3×2）

所有探针均为单二进制 `probe.cpp` 的独立子项，`./probe ALL` 同进程连续执行 6 项全部 PASS（原始日志 `/tmp/probe_310p/probe_all.log`）。各计时为 warm-up 后 50 次迭代中位数（含每次 `GetWorkspaceSize` + `aclExec` + stream sync；A/B/F 因标准 ACLNN executor 不能安全复用而每轮重建 executor，C/D 见各自说明）。

### 2.1 Summary table

| Probe | Result | Shape / op mix | Median latency (µs) | Effective GB/s | Accuracy vs CPU reference | Key ACLNN signature / quirk |
|---|---|---:|---:|---:|---|---|
| **A** FP16 ND vs NZ | **PASS** | `[1,2048]×[12288,2048]^T` | ND **1321.6** / NZ **428.8** | ND 38.1 / NZ 117.4 | maxdiff 7.82e-3, cos 1.0000000（ND/NZ 相同） | `aclnnMatmul(x,w,out,0)` vs `aclnnMatmulWeightNz(...)`；NZ mat2 view=`[K,N]` strides=`{1,K}` format=29 storage=`{K/16,N/16,16,16}`；`aclnnNpuFormatCast` 不可用（161002） |
| **A** FP16 LM head | **PASS** | `[1,2048]×[248320,2048]^T` | ND **20634.1** / NZ **6009.0** | ND 49.3 / NZ 169.3 | maxdiff 1.32e-2, cos 1.0000000 | NZ/ND = 0.291×；NZ 有效带宽 169 GB/s |
| **B** W8A8_DYNAMIC | **PASS** | `[1,2048]×[12288,2048]^T`, T=1 | ND **727.3** / NZ **331.3** | ND 34.6 / NZ 76.0 | cos 0.9999923, max_abs 9.23e-3 | `aclnnDynamicQuant(x,null,y,scale)` + `aclnnQuantMatmulV4(x1,x2,scale,null,pertoken,null,false,transB,out)` |
| **B** W8A8_DYNAMIC | **PASS** | T=4 | ND **700.4** / NZ **335.2** | ND 35.9 / NZ 75.1 | cos 0.9999923, max_abs 1.08e-2 | int8 NZ: x2 view=`[N,K]` strides=`{K,1}` **transposeX2=true** storage=`{K/32,N/16,16,32}` |
| **C** Custom W4A8 MoE | **PASS** | E=256, `gu[512×2048]` + `down[2048×256]`, top_k=8 | T=1 **299.5** / T=2 **454.6** / T=4 **782.9** / T=8 **973.3** | 23.0 / 30.3 / 35.2 / 28.3（按 unique-expert weight bytes） | T=1 gate_up quantref cos 0.9999974 maxabs 1.20e-2；raw-dequant cos 0.9999993 maxabs 6.46e-3；down quantref cos 0.9999984；e2e raw-dequant cos 0.9999633 maxabs 0.158 | `dlopen(build...libcust_opapi.so)` + dlsym `aclnnQwenW4A8{Pack,SwigluPack,Int4Matmul}V310`；routed decode `groupEnds` 为 int32 per-route expert id `[T*8]`；codes `[N/16,G,2,16,32]`，metadata `[N/16,G,16]` fp16 |
| **D** Custom Conv1D / GDN | **PASS** | conv: B=1,C=8192,K=4,decode；GDN: T=1,nk=8,nv=16,dh=128 | conv **111.9** / GDN **135.6** | conv 1.9 / GDN 7.8 | conv maxdiff 3.05e-5 cos 1.0；GDN maxdiff 2.56e-5 cos 1.0；state 误差 1.4e-6 / 1.22e-4 | `dlopen(vllm-ascend...libcust_opapi.so)`；conv runMode=1 x=`[1,C]`, weight=`[4,C]`, state=`[cache,3,C]`；GDN q/k `[T,nk,dk]` v `[T,nv,dv]` beta `[T,nv]` stateRef `[S,nv,dv,dk]` g float32 `[T,nv]` scale=1/sqrt(dh) |
| **E** Dual-310P HCCL AllReduce | **PASS** | FP16 `[1,2048]` / `[8,2048]` | `[1,2048]` rank0/1 **237.2/241.2**；`[8,2048]` **264.4/268.7** | 0.017–0.034 / 0.123（逻辑单边字节，延迟受限） | `[1,2048]` exact 2048/2048 两卡；`[8,2048]` 16383/16384（1 ULP 差），maxdiff 4.88e-4 | `HcclCommInitAll(2, dev_ids, comms)` 前必须对每个 device 调 `aclrtSetDevice`，否则返回 15(HCCL_E_RUNTIME)；双线程各自 setDevice + stream + `HcclAllReduce(...,HCCL_DATA_TYPE_FP16,HCCL_REDUCE_SUM,comm,stream)` |
| **F** ACLGraph capture/replay | **PASS** | 5×FP16 NZ + 5×(DynamicQuant+QuantMatmulV4) → `[1,2048]` + W4A8 MoE(T=1) + HCCL AllReduce `[8,2048]` | eager **1254.6** / graph replay **1054.1**（speedup **1.190×**） | eager 55.6 / graph 66.2（weight bytes 69.8 MB/iter） | 50 个不同 H2D 输入：graph vs eager **bit-for-bit mismatched_elems=0**；output_changed 50/50；nonzero 16384 | `aclmdlRICaptureBegin(stream, THREAD_LOCAL)` / `aclmdlRICaptureEnd(&ri)` / `aclmdlRIExecuteAsync(ri,stream)` 在非默认 stream 可用；两 rank 需 lockstep capture/replay（rank1 图仅含匹配 AllReduce） |

### 2.2 Probe A details

- **ND path**: `aclnnMatmul` 直接以 `view=[K,N], viewStrides={1,K}, storageDims={N,K}, format=ND` 指向 W`[N,K]` 行主序内存（零拷贝转置视图），调用签名：
  - `aclnnMatmulGetWorkspaceSize(self, mat2, out, cubeMathType=0, &ws, &ex)` → `aclnnMatmul(ws, wsSize, ex, stream)`
  - 该 stride-view 路径正确性 OK（cos 1.0000000），但 `aclnnMatmul` 的有效带宽仅 38–49 GB/s（每轮 workspace 约 48 MB 量级，示例 `[1,2048]×[12288,2048]` ws=50,398,208 B）。
- **NZ path**: 因 `aclnnNpuFormatCast`（及 `aclnnNpuFormatCastCalculateSizeAndFormat`）对 2D FP16 ND→NZ 均返回 `161002 ACLNN_ERR_PARAM_INVALID`（错误仅笼统 `Failed to check aclnnNpuFormatCastGetWorkSpaceSizeInputs`，在 310P/CANN 9.3 上不可用），探针按 `torch_npu.npu_format_cast(w, 29)` 的物理布局在 host 构造 NZ 并上传：
  - FP16 NZ 物理布局（已用 torch_npu raw storage dump 验证）：`[K/16, N/16, 16, 16]`，元素 `(n,k)` 位于 `(((k/16)*(N/16) + n/16)*16 + n%16)*16 + k%16`。
  - `aclnnMatmulWeightNzGetWorkspaceSize(self, mat2, out, cubeMathType=0, &ws, &ex)`，其中 mat2：`viewDims={K,N}, viewStrides={1,K}, format=ACL_FORMAT_FRACTAL_NZ(29), storageDims={K/16,N/16,16,16}`。
  - 普通 `aclnnMatmul` 对 NZ mat2 直接拒绝：`The 'self', 'mat2' or 'out' tensor currently does not support NZ format`；必须用 `aclnnMatmulWeightNz`。
  - NZ 12288 / LM head 分别达 **117.4 / 169.3 GB/s**（与历史 vllm-ascend310p 142.52 GB/s 量级一致）。

### 2.3 Probe B details

- `aclnnDynamicQuantGetWorkspaceSize(x, smoothScalesOptional=nullptr, yOut, scaleOut, &ws, &ex)`：
  - x fp16 `[T,K]`；yOut int8 `[T,K]`；**scaleOut 为 float32 `[T]`（1D，stride={1}）**（CANN 9.3 / torch_npu `npu_dynamic_quant` 返回 `[T]`，不是 `[T,1]`）。
- `aclnnQuantMatmulV4GetWorkspaceSize(x1, x2, scale, offset=nullptr, pertokenScaleOptional, bias=nullptr, transposeX1=false, transposeX2, out, &ws, &ex)`（弃用警告指向 V5，但 V4 正常工作）：
  - ND 权重：x2 `view={K,N}, strides={1,K}, storage={N,K}, format=ND`，int8 W`[N,K]` 行主序视图；scale fp32 `[N]`（stride={1}）；`transposeX2=false`；有效带宽 34.6–35.9 GB/s。
  - NZ 权重：x2 `view={N,K}, strides={K,1}, format=FRACTAL_NZ(29), storage={K/32,N/16,16,32}`，**`transposeX2=true`**；有效带宽 75.1–76.0 GB/s（ND 的 2.2×）。若用 `view={K,N}, transposeX2=false` 会报 `161002 AlignedK1 value 256 is not matched with k1 value times roundValue...`。
  - int8 NZ 布局已验证：`[K/32, N/16, 16, 32]`（C0=32；等价展平 `[K/32, N, 32]`，元素 `(n,k)` 位于 `(((k/32)*(N/16)+n/16)*16+n%16)*32+k%32`）。
- 精度：vs 反量化 W8 的 CPU FP32 参考，T=1/4 均 **cos=0.9999923**，max_abs **9.23e-3 / 1.08e-2**；`max_rel`（分母 `max(|ref|,1e-3)`）被近零点放大到 3.30/5.65，不代表整体误差；L2 相对误差极小（cos 差值 <1e-5）。

### 2.4 Probe C details

- `dlopen("/root/llm/build-ascend310p-native/artifacts/opp/vendors/custom_transformer/op_api/lib/libcust_opapi.so", RTLD_LAZY|RTLD_LOCAL)` 后 dlsym 全部 6 个符号成功：
  - `aclnnQwenW4A8PackV310GetWorkspaceSize(x, lowOut, highOut, scaleOut, sumOut, &ws, &ex)`
  - `aclnnQwenW4A8SwigluPackV310GetWorkspaceSize(gateUp, lowOut, highOut, scaleOut, sumOut, &ws, &ex)`
  - `aclnnQwenW4A8Int4MatmulV310GetWorkspaceSize(low, high, activationScale, activationSum, codes, scale, offset, weightSum, groupEnds, out, &ws, &ex)`
  - 每个自定义 op `GetWorkspaceSize` 返回 `ws=2,097,152`（2 MB）。
- 合成权重严格按 `w4a8_int4.py` 的 `pack_native_weight` / `pack_native_metadata`：
  - `codes` 每专家 `[N/16, G, 2, 16, 32]` int8（nibble low=偶 k，high=奇 k，signed q∈[-8,7]）；`scale/offset/weightSum` 每专家 `[N/16, G, 16]` fp16（`offset=0`，`weightSum=sum(q)` per 128-group）。
  - GateUp: `N_gu=512, K=2048, G=16`；Down: `N_down=2048, K_down=256, G=2`；E=256，合计 **220.2 MB** device weight bank（gu 146.8 MB + down 73.4 MB）。
- 路由 decode 模式（T=1..8，top_k=8）：
  - Pack 输出 low/high int8 `[T,K/2]`，scale/sum fp32 `[T,K/128,8]`；
  - Int4Matmul 的 `groupEnds` 传 int32 per-route expert id `[T*8]`（routed decode: ≤128 rows，`broadcastFactor=output_rows/input_rows=8`，activation metadata 必须 3D 且 lane=8）；
  - GateUp 输出 fp16 `[T*8,512]` → SwigluPack → low/high int8 `[T*8,128]`、scale/sum `[T*8,2,8]` → Down 输出 fp16 `[T*8,2048]`。
- 精度：T=1 时 gate_up vs 量化激活参考 cos 0.9999974 / maxabs 1.20e-2；gate_up vs 原始 x @ 反量化 W4（FP32）cos 0.9999993 / maxabs 6.46e-3；down（基于 device gate_up 的 SwiGLU 量化参考）cos 0.9999984 / maxabs 3.52e-2；端到端 raw-dequant 参考 cos 0.9999633 / maxabs 0.158（差额来自中间激活 per-group INT8 量化，属预期）。T=4 gate_up/down cos 0.9999838 / 0.9999993。
- 时序（50 iter 中位；单次 sync 计整链，另列逐 op 分解）：
  - T=1: **299.5 µs**（pack 107.9 / gate_up 181.1 / swiglu 108.2 / down 147.8）
  - T=2: **454.6 µs**（121.3 / 281.1 / 119.6 / 211.3）
  - T=4: **782.9 µs**（100.9 / 506.2 / 99.1 / 307.9）
  - T=8: **973.3 µs**（103.8 / 608.8 / 100.7 / 385.5）
  - 有效 GB/s 按每 token 实际访问 unique-expert 权重计（单专家 860,160 B：gu codes 524,288 + gu meta 49,152 + down codes 262,144 + down meta 24,576）：T=1 22.98、T=2 30.27、T=4 35.16、T=8 28.28 GB/s（T=8 路由周期 mod 4 导致仅 32 个 unique experts）。
- 自定义 op 的 executor 在 50+ 次连续执行中可复用于 Pack/SwigluPack/Int4Matmul（本探针即缓存复用，耗时不含 GetWS）。

### 2.5 Probe D details

- `dlopen("/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so", RTLD_LAZY|RTLD_LOCAL)`，dlsym 成功：
  - `aclnnCausalConv1dV310GetWorkspaceSize(x, weight, biasOptional, convStates, queryStartLocOptional, cacheIndicesOptional, initialStateModeOptional, numAcceptedTokensOptional, int64_t activationMode, int64_t padSlotId, int64_t runMode, out, &ws, &ex)`（ws=0）
  - `aclnnRecurrentGatedDeltaRuleV310GetWorkspaceSize(query, key, value, beta, stateRef, actualSeqLengths, ssmStateIndices, g, gk, numAcceptedTokens, float scaleValue, out, &ws, &ex)`（ws=16,777,728）
- **CausalConv1d decode**（run_mode=1, B=1, C=8192, width=4, activationMode=1=SiLU, padSlotId=-1）：
  - 输入 x fp16 `[1,8192]`（2D decode 模式）、weight fp16 `[4,8192]`、bias fp16 `[8192]`、convStates fp16 `[1,3,8192]`、cacheIndices int32 `[1]={0}`；queryStartLoc / initialStateMode / numAcceptedTokens 传 nullptr（decode 模式缺省 `hasInit=true`，从 convStates 读初态）。
  - 精度：输出 maxdiff **3.05e-5**，cos **1.0000000**；convStates 更新后 `state_maxdiff=1.43e-6`，仅 1/24576 元素 bit 不同（fp16 舍入）。
  - 延迟中位 **111.9 µs**。
- **RecurrentGatedDeltaRule decode**（T=1, nk=8, nv=16, dk=dv=128, TP=2 GDN 形状）：
  - 输入 q/k fp16 `[1,8,128]`（按 vllm wrapper 语义先做 L2 norm eps=1e-6 并舍入 fp16）、v fp16 `[1,16,128]`、beta fp16 `[1,16]`、stateRef fp16 `[1,16,128,128]`、actualSeqLengths int32 `[1]={1}`、ssmStateIndices int32 `[1]={0}`、g float32 `[1,16]`（**log decay，kernel 内做 exp**）、gk=nullptr、numAcceptedTokens=nullptr、scaleValue=`1/sqrt(128)`。
  - 注意：op 本身**不**对 q/k 做 L2 norm（由 vllm wrapper 的 `l2norm_310p` 在外部完成）；stateRef 原地更新。
  - 精度：out maxdiff **2.56e-5**，cos **1.0000000**；state maxdiff 1.22e-4（85/262144 元素 >1e-5，均 fp16 舍入级别）。
  - 延迟中位 **135.6 µs**。
- 该 lib 的 GDN executor **不能跨 launch 复用**（复用第二次会在 `free()` 内崩溃；本探针每轮 `GetWorkspaceSize` 新建 executor 解决）；Conv executor 复用曾在旧测试中可用，但最终探针统一每轮新建。

### 2.6 Probe E details

- `HcclCommInitAll(2, dev_ids, comms)` 必须在调用前对每个 `dev_ids[i]` 调 `aclrtSetDevice(dev_ids[i])`（参照 CANN mspti 样例）；否则返回 **15 (HCCL_E_RUNTIME)**。正确顺序：`aclInit` → loop `aclrtSetDevice(0/1)` → `HcclCommInitAll(2,{0,1},comms)`。
- 双线程分别在 device0/device1 `aclrtSetDevice(r)`、`aclrtCreateStream`、`aclrtMalloc` send/recv，然后用共享 barrier 同步每轮 `HcclAllReduce(send, recv, count, HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM, comms[r], stream)` + `aclrtSynchronizeStream`。
- 结果：
  - `count=2048`（fp16 `[1,2048]`，4 KB/rank）：rank0/1 中位 **237.2 / 241.2 µs**；两卡 recv **2048/2048** 与 `fp16(x0)+fp16(x1)` 逐位一致；maxdiff 4.88e-4 是相对未舍入 float 和的 1 ULP。
  - `count=16384`（fp16 `[8,2048]`，32 KB/rank）：rank0/1 中位 **264.4 / 268.7 µs**；**16383/16384** 逐位一致（1 个元素 1 ULP 舍入差），maxdiff 4.88e-4。
- 观察到的小包 AllReduce 固定延迟约 240–270 µs（AXI/HCCL 同步开销主导，带宽远未饱和）。

### 2.7 Probe F details

- 图内容（19 个计算/通信节点 + 依赖）：
  1. 5× FP16 NZ `aclnnMatmulWeightNz`：`[1,2048]×[2048,2048]^T`（权重 NZ 布局，gain≈0.95/layer）
  2. 5× W8A8：`aclnnDynamicQuant` + `aclnnQuantMatmulV4`（ND int8 权重 `[2048,2048]`，per-channel scale `[2048]`）
  3. W4A8 MoE T=1 top_k=8：`PackV310 → Int4MatmulV310(GateUp) → SwigluPackV310 → Int4MatmulV310(Down)`（E=256，gu 512×2048，down 2048×256）
  4. HCCL AllReduce：FP16 `[8,2048]`（count=16384，rank0 send=`d_out`，rank1 send 固定 fp16 向量；rank1 图只含匹配 AllReduce，两 rank lockstep capture/replay）
- 捕获设置：`ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL`，非默认 `aclrtCreateStream` 的 stream（CANN 9.3 支持）。
  - 关键：capture 时标准 ACLNN 算子（MatmulWeightNz / DynamicQuant / QuantMatmulV4）**必须在 capture 内现场 `GetWorkspaceSize` 新建 executor**；cached pre-capture executor 在 capture 后会崩溃/堆损坏。custom W4A8 算子使用 capture 前新建的一组独立 executor（与 eager 组分离）。
  - 正确性策略：capture 之前先用 eager 链 + 双 rank HCCL AllReduce 预计算 50 个不同输入的期望输出与 eager 耗时；capture 之后再对 50 个输入做 H2D 更新 + graph replay，逐元素对比。
- 结果：
  - 50 次不同输入：**graph replay 与 eager 输出 bit-for-bit 完全一致（mismatched_elems=0）**；`output_changed_iters=50/50`（确认更新输入生效）；`nonzero=16384`（输出全非零）。
  - Eager 中位 **1254.6 µs**；Graph replay 中位 **1054.1 µs**；**speedup 1.190×**（省约 200 µs 的 19 个算子 launch + host 侧开销）。
  - Effective GB/s（FP16 weights 41.94 MB + W8 weights 20.97 MB + W4A8 T=1 权重 6.88 MB ≈ 69.8 MB/iter）：eager **55.6 GB/s** / graph **66.2 GB/s**。
  - 独立 HCCL-only graph 测试（test_e2）：graph replay AllReduce 中位 **175–181 µs**（eager 240–250 µs），结果 exact。

## 3. CANN 9.3 / 310P Pitfalls for Phase 1–4 Designs

1. **`aclnnNpuFormatCast` 在 310P/CANN 9.3 上不可用**：2D FP16/INT8 ND→FRACTAL_NZ（以及 `aclnnNpuFormatCastCalculateSizeAndFormat`）均返回 `161002` 参数错误（错误信息仅 `Failed to check aclnnNpuFormatCastGetWorkSpaceSizeInputs`）。torch_npu 的 `npu_format_cast(w, 29)` 走内部 TransData 可成功。C++ 引擎侧需自行在 host/设备端按物理布局打包，或使用可用的专用格式转换算子：FP16 NZ 为 `[K/16,N/16,16,16]`，INT8 NZ 为 `[K/32,N/16,16,32]`（均已对 torch_npu raw storage 验证）。
2. **NZ matmul 必须用 `aclnnMatmulWeightNz`，不能用普通 `aclnnMatmul`**：普通 `aclnnMatmul` 明确拒绝 NZ mat2（`does not support NZ format`）。mat2 的 `aclCreateTensor` 视图必须写逻辑 `[K,N]` + `viewStrides={1,K}`（weight `[N,K]` 的转置视图），format=29，storageDims 4D；写成 `[N,K]` 会报 `k-axis different`。
3. **标准 ACLNN executor 不可复用**：在 CANN 9.3/310P 上，`aclnnMatmulWeightNz`（及 `aclnnMatmul` 同类 `CommonOpExecutorRun` 路径）复用同一 `aclOpExecutor` 会在第二次 launch 的 `op::internal::DeAllocate` 触发堆损坏/segfault；`aclnnRecurrentGatedDeltaRuleV310` 复用 executor 同样在 `free()` 双释放崩溃。设计：**每次 launch 调 `GetWorkspaceSize` 新建 executor（不要 `aclDestroyAclOpExecutor`，沿袭 9.0.1 规则），设备 workspace 缓冲可按最大尺寸复用**。自定义 W4A8 Pack/SwigluPack/Int4Matmul 的 executor 可复用（Probe C 已验证 50+ 次）。
4. **capture 前后 executor 隔离**：用捕获前创建的 executor 之后再做 eager launch 会崩（`CommonOpExecutorRun`/`DeAllocate`）。ACLGraph 捕获时应在 capture 内重新 `GetWorkspaceSize` 生成标准算子 executor；capture 后不要再用 eager executor（或反过来先预计算 eager 期望，再捕获）。`aclmdlRICaptureMode=THREAD_LOCAL` 配合非默认 `aclrtCreateStream` 流在 9.3 上工作正常。
5. **W8A8 参数方向/形状陷阱**：
   - `aclnnDynamicQuant` 的 `scaleOut` 是 **1D float32 `[T]`**，不是 `[T,1]`；`yOut` 是 int8 `[T,K]`。
   - `aclnnQuantMatmulV4` 对 NZ int8 权重要求：x2 `view={N,K}, strides={K,1}`, format=29, storage=`{K/32,N/16,16,32}`, **`transposeX2=true`**；用常见 `[K,N]` + `transposeX2=false` 会触发 `AlignedK1 ... not matched` 161002。ND 权重则用 `[K,N]` stride 视图 + `transposeX2=false` 正常。
   - `aclCreateTensor` 的 1D tensor stride 必须为 `{1}`；若传 `{N}` 会得到 `561103 ViewShape overlap`。
6. **W4A8 自定义算子输入契约**：
   - `codes` 物理布局 `[N/16, G, 2, 16, 32]` int8（G=K/128，每 32 字节块含 64 个 signed nibble：低 4 位偶 k、高 4 位奇 k），metadata `[N/16, G, 16]` fp16（scale/offset/weightSum，`weightSum=sum(q)`，对称量化 offset=0）。
   - routed decode：`groupEnds` 是 int32 **per-route expert id**（长度=output_rows），output_rows≤128 且 activation metadata 必须 3D 带 8 lanes，`broadcastFactor=output_rows/input_rows`（T=1 top_k=8 时=8，input_rows=1）；grouped prefill 才是 int64 cumulative group ends `[E]`。
   - 输出 fp16；每 op `WorkspaceSize=2 MB`；权重 220 MB (E=256) 常驻 HBM 可行。
7. **CausalConv1d/GDN 契约**：
   - CausalConv1d decode：`runMode=1`，x 2D `[B,C]`，weight `[width,C]`（width 2–4，C%16=0），convStates `[cacheLines, state_len≥width-1, C]`，state 存 oldest→newest，decode 更新为滑动窗口；`initialStateMode=nullptr` 时 decode 默认 `hasInit=true`；`activationMode=1` 是 SiLU；`padSlotId=-1`。
   - RecurrentGDN：q/k `[T,nk,dk]` 与 v `[T,nv,dv]` 均为 fp16，beta `[T,nv]` fp16，stateRef `[S,nv,dv,dk]` fp16 原地更新，g float32 `[T,nv]`（log decay，kernel 内 exp），scaleValue=1/sqrt(dk)；**算子里没有 q/k L2 norm**（vllm 在外层 `l2norm_310p` 做，eps=1e-6），不要误以为 kernel 会归一化。
8. **HCCL 单进程双卡**：`HcclCommInitAll` 前必须逐个 `aclrtSetDevice(device[i])`，否则返回 15；每个 rank 线程需自己 `aclrtSetDevice` + 创建 stream + 分配缓冲；AllReduce 小包（4–32 KB）中位 237–269 µs，属固定通信延迟主导。HCCL 可被 ACLGraph 捕获，但两个 rank 必须**同步 lockstep capture 与 replay**，且各自 stream 独立捕获；单 rank 捕获会挂起/不匹配。
9. **dlopen 两个 custom vendor 库**：`libcust_opapi.so` 同名但路径不同（build-ascend310p-native 含 W4A8 ops；vllm-ascend 含 Conv1D/GDN ops）；用 `RTLD_LAZY|RTLD_LOCAL` 各自 `dlopen` + `dlsym` 可用且不冲突，但进程退出时（尤其加载 vllm-ascend 库时）曾出现 glibc `double free detected in tcache 2`（atexit 析构），检测脚本可 `fflush(stdout); _Exit(code)` 规避，不影响功能与 npu-smi 清理。
10. **SSE 基线测量**：现有 `proto-serve` 是整包缓冲 SSE，不是增量 flush；Phase 0 记录的客户端 TTFT 不可作为真实 TTFT，Phase 1–4 若做 serve 延迟对比需先改为 chunked streaming 或改测非流式总延迟+从内部计 token 时间。
11. **数值噪声与验收**：ND/NZ FP16 matmul 相对 CPU FP32 参考的 cos=1.0，maxdiff 7.8e-3/1.3e-2；W8A8 cos≈0.999992；W4A8 端到端 raw-dequant cos≈0.99996（中间激活 INT8 量化误差为主），逐 op quantref cos≥0.99998；GDN/Conv 精度 1e-5 量级，state 误差 fp16 舍入级。对应 Phase 1–4 验收阈值应区分「纯 fp16 cube 误差」「激活量化误差」两类，不要混用同一阈值。
12. **性能先验（可直接给设计用）**：
    - 310P FP16 NZ GEMV `[1,2048]×[12288,2048]^T` ≈ 429 µs（117 GB/s），LM head 全词表 ≈ 6.01 ms（169 GB/s）；ND stride-view 只有 38–49 GB/s → 权重必须常驻 NZ。
    - W8A8 NZ 小批量（T=1/4）约 331–335 µs（76 GB/s），是 ND 的約 2.2×；DynamicQuant 开销已包含在内。
    - W4A8 MoE 单步（Pack+GateUp+SwiGLU+Down，E=256，T=1/top8）≈ 300 µs；T=2/4/8 约 455/783/973 µs（组路由+小矩阵 GEMV，远未吃满带宽，后续可看 grouped/batch 合并与 Graph 化）。
    - Conv1d decode ≈ 112 µs，GDN TP=2 decode ≈ 136 µs（两者都属逐层小算子延迟项）。
    - HCCL AllReduce 4 KB/32 KB ≈ 240–269 µs（固定延迟主导，跨卡 TP 每层同步成本需计入预算）；Graph 化后可降至 ~175–181 µs。
    - ACLGraph 在 19 算子链（含 5 fp16 + 5 w8a8 + W4A8 MoE + HCCL）上 1254.6→1054.1 µs（1.19×），且 50 个输入 bit-for-bit 一致。

## 4. Cleanliness & Artifacts

- 最终 `probe ALL` 运行后立即执行 `npu-smi info`：**NPU 0 / NPU 1 均 `No running processes found in NPU 0`**，健康状态 OK（见原始日志 `/tmp/probe_310p/probe_all.log` 末尾）。
- 远端保留：`/tmp/probe_310p/probe.cpp`（完整单文件 C++20 探针）、`/tmp/probe_310p/probe`（可执行文件）、`/tmp/probe_310p/probe_all.log`（最终 ALL 原始输出）。
- 本地保留：`D:\workspace\ascend\scratch\phase0_report.md`（本报告）、`D:\workspace\ascend\scratch\probe\probe.cpp`（探针源码副本）、`D:\workspace\ascend\scratch\run_baseline_bench.sh`、`D:\workspace\ascend\scratch\run_http_baseline.sh`、`D:\workspace\ascend\scratch\http_bench.py`。
- 生产 `ascendllm` 源码未做任何修改（Phase 0 约束）；本地与远端 51 文件 MD5 仍一致。
