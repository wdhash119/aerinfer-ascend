# 小 shape 设备算子测量与冷启动上传优化（T-4，2026-12-18）

测量机：`devixtreme-ssh49`（aarch64 96 核，Ascend 310P，CANN 9.0.1），临时工作副本 `/root/llm/src/pa-device`（临时副本，已清理），二进制 `build/proto-acl-bench`（新增，`tools/acl_bench.cpp`）。所有计时在进程间互斥锁内执行（测量时用 `flock /tmp/pa_bench.lock`，锁文件为临时文件，已清理），`OMP_NUM_THREADS=16`。

## 1. `matmul_f16_a` 单次延迟（含固定调用开销）

C[m,n] = A[m,k]（设备 fp16，已由 `upload_f16` 常驻）× B[k,n]（host fp32，逐次 H2D），n=1 对应 decode 单 token。
每 shape 预热 20 次后测 `iters` 次（`proto-acl-bench` 默认 `--iters 200`，可用 `--iters N` 调整；上表为 T-4 原始测量，取 300 次，与默认 200 次复现量级一致）；可用 `--shape MxKxN` 只测单个 shape（配合 `PROTO_OP_PROF=1` 读分阶段数据）。第 1 列正确性 `c0rel` 为 `C[0,0]` 与 fp16 舍入后 fp32 点积的相对误差。

| shape (m,k,n) | median µs | mean µs | min µs | p90 µs | c0rel |
|---|---:|---:|---:|---:|---:|
| (512, 2048, 1) | 239.5 | 245.5 | 221.2 | 283.0 | 1.65e-04 |
| (2048, 512, 1) | 239.0 | 244.6 | 214.6 | 273.1 | 2.85e-04 |
| (256, 8192, 1) | 547.3 | 551.5 | 523.6 | 566.2 | 2.61e-04 |
| (8192, 256, 1) | 536.3 | 538.1 | 456.3 | 561.6 | 2.43e-05 |
| (4096, 2048, 1) | 855.0 | 844.2 | 774.2 | 889.3 | 1.20e-04 |
| (16, 16, 1) | 207.8 | 208.7 | 187.4 | 224.2 | 2.22e-04 |

关键事实（`PROTO_OP_PROF=1` 分阶段统计 + acl-bench 对照）：

- **固定调用开销约 200 µs/次**：`(16,16,1)` 也需 ~208 µs。稳态分阶段分解见第 5 节（~220 µs 中约 80% 是 D2H+同步，内含 kernel 执行；`aclCreateTensor` 仅 ~2-3 µs，warm `GetWorkspaceSize` ~9-17 µs）。
- **每个新 shape 首次 `aclnnMatmulGetWorkspaceSize` + 内核初始化约 0.5 s**（T-13 实测：进程内某个 shape 第 1 次调用比稳态多 ~0.53 s；只在首次见到该 shape 时发生；decode 的 T=1 shape 与 prefill 的 T=5 shape 不同，因此首次 decode 还会计一次）。
- 有效吞吐：`(512,2048,1)` 1.05 M MAC / (240−200 µs) 边际 ≈ 26 GMAC/s；`(256,8192,1)` 2.1 M MAC / ~350 µs ≈ 6 GMAC/s（受设备内存读取 2 MB 权重限制）。**小 shape GEMV 在 310P 上主要是固定开销 + 权重带宽受限，cube 算力用不满。**
- 对 hc/moe 上设备的含义：
  - hc_read 这类 `(256,8192)` per-token 调用单次 ~0.55 ms；即使只跑几十次/层，固定开销会累积（每 100 次调用 ≈ 20 ms 固定开销）。
  - 必须按 token 单独 T=1 调用以规避已知的 N 依赖（n=T vs n=1 差 ~1e-3）；若一次 forward 内把多次 `matmul_f16_a` 串起来，当前实现每次调用都 sync+D2H，没有异步流水空间。
  - `(512,2048)`/`(2048,512)` 与 (16,16) 只差 ~30 µs → 调用开销是主项，kernel 本身远快于 200 µs。
  - 路由专家（MoE）若走设备：256 选 8 专家 × 3 矩阵 = 24 次小调用/token，至少 24×200 µs ≈ 4.8 ms 固定开销，另需算 8 个专家权重常驻显存的容量。

## 2. `upload_f16` 带宽（2 MB / 4 MB host tensor）

`upload_f16` 端到端（fp32→fp16 转换 + HBM 分配 + H2D + 同步）30 次中位数；对照为裸 pinned `aclrtMemcpyAsync + aclrtSynchronizeStream`。

| 设备字节 | upload_f16 median ms | min ms | 有效带宽 GB/s | 裸 pinned H2D median ms | 裸 H2D 带宽 GB/s |
|---:|---:|---:|---:|---:|---:|
| 2.0 MB | 0.603 | 0.586 | 3.48 | 0.507 | 4.13 |
| 4.0 MB | 0.870 | 0.832 | 4.82 | 0.698 | 6.01 |

- 小张量 H2D 受单次同步/发射固定延迟（~0.2-0.35 ms）主导，2 MB 仅约 3.5 GB/s、4 MB 约 4.8 GB/s；裸 pinned 拷贝也只能到 4.1/6.0 GB/s。
- 实机上大张量（16 MB 量级）avg 拷贝带宽约 8 GB/s（223 次 3690 MiB 合计 0.46 s）。
- 含义：权重常驻设备收益明显；但**逐 token 把小激活搬来搬去**（B 矩阵 k×1 约几 KB~16 KB）在 200 µs 固定开销面前基本可忽略其数据量成本。

## 3. 冷启动 `upload_f16` 分解与优化

度量：`proto-bench --device ascend --decode 0 --runs 1 --warmup 0` 的新进程首次 forward（含权重上传）。用 `PROTO_UPLOAD_PROF=1` 打印累计统计（223 次调用，3690 MiB fp16 权重）。

| 版本 | conv (s) | alloc (s) | copy/H2D+sync (s) | upload 合计 (s) |
|---|---:|---:|---:|---:|
| 基线（逐 tensor `std::vector` 暂存 + 标量 `__fp16` 转换） | 2.158 | 0.050 | 0.374 | 2.582 |
| 复用 pinned 暂存 + NEON `vcvt_f16_f32` | 0.496 | 0.051 | 0.464 | 1.011 |
| 上面 + 大张量分块异步流水（4/8 MiB chunk） | 0.680 | 0.049 | 0.236 | 0.965 |

优化内容（`src/device/ascend.cpp`）：

1. `upload_f16` 的 host 暂存改为 **grow-only pinned 缓冲**（`aclrtMallocHost`，经 `staging()` 复用），消除每次调用的 mmap/缺页/zero-fill 与 pageable H2D。
2. fp32→fp16 转换改为 **NEON `vcvt_f16_f32`**（`__attribute__((target("+fp16")))`），与标量 `static_cast<__fp16>` 逐位一致（`acl-test` 的 `upload_f16 bit-exact (64x2048)`，131072 元素 ≥ 65536 确实走 NEON 向量路径，为 0 mismatch）；n ≥ 65536 才启用 OpenMP 避免小张量并行开销。
3. `upload_f16` 对 ≥ 4M 元素的大张量切成 ~4 MiB fp16 的 disjoint chunk：转换 chunk k+1 与 chunk k 的 H2D 在途重叠，最后统一 `aclrtSynchronizeStream` 一次。
4. `matmul_f16_a` 的 B/C 暂存也改为复用 pinned（`pin_b_`/`pin_c_`），并把 kernel 后与 D2H 后的两次同步合并为一次（同 stream 顺序保证 D2H 等待 kernel 与前序 B H2D）。正确性由 `acl-test` 的 `matmul_f16_a` 用例验证（rel ~2.5e-4，与基线同量级）。
5. `acl-test` 新增用例：`matmul_f16_a` 512×2048×1 / 64×256×4 / 3×1024×1 对比 CPU fp16 参考、`upload_f16` 逐位一致检查、多 chunk 路径 4×1048577×1 求和检查。
6. 新增 `tools/acl_bench.cpp` + CMake 目标 `proto-acl-bench`。
7. 保留环境变量开关 `PROTO_UPLOAD_PROF=1`（upload 分解）与 `PROTO_OP_PROF=1`（`matmul_f16_a` 分阶段），默认关闭。

### 冷启动端到端（3 个新鲜进程交错 A B B A A B，同一 flock）

命令 `proto-bench $MODEL --device ascend --decode 0 --runs 1 --warmup 0`（`median: prefill`）：

- 基线 A（`/root/llm/src/ascendllm/build/proto-bench`）：11.022 / 10.531 / 10.225 s → 中位数 **10.531 s**
- 候选 B（临时工作副本 `pa-device/build/proto-bench`，临时副本，已清理）：8.831 / 8.989 / 8.903 s → 中位数 **8.903 s**
- 改善 **≈1.63 s（-15.5%）**。

剩余冷启动大头仍不在 `upload_f16`：按 warm prefill ~2.8-3.0 s 扣减，首次 forward 中约 4.5-5.5 s 是 `Qwen4Forward::matmul_w` 首次对 ~1.85G 权重元素做 `row_f32_into` 的标量 GGUF 反量化（`qwen4_forward.cpp`，不在 T-4 归属；已报 coordinator 另开任务）。

### warm ABBA（`--device ascend --decode 4 --runs 2 --warmup 1`，A B B A A B）

两轮交错合并（6 个样本/臂）：

| 指标 | 基线 A 中位数 | 候选 B 中位数 |
|---|---:|---:|
| warm prefill | 2.925 s | 2.942 s |
| warm decode | 819 ms/tok | 817 ms/tok |

差异在 ±5% 噪声内（未证明 warm 改变）；无退化。

## 4. 正确性门

- `./build/proto-acl-test`：`acl-test: ALL OK`（含新增 `matmul_f16_a`/`upload_f16` 位精确/多 chunk 用例）。
- `PROTO_DEVICE=ascend ./build/proto-fwd-test $MODEL "The capital of France is" 2`：
  `step 0/1: token=11751 inc-vs-freshfull=0 OK`；
  `top-8: [11751]=17.109 [3750]=15.945 [1259]=15.820 [7201]=15.562 [31586]=15.539 [264]=15.023 [7172]=14.977 [279]=14.453`（与基线 device top-8 逐位一致）。

## 5. T-13：`matmul_f16_a` 固定开销分解与 repeatable executor 实验（2026-12-18）

临时工作副本 `/root/llm/src/pa-device2`（基于 T-4 树，临时副本，已清理）。分阶段数据来自实验分支的 `PROTO_OP_PROF=1`（统计时跳过每个 shape 的首次调用，避免一次性 `GetWorkspaceSize`/内核初始化长尾污染均值；生产代码保持 T-4 的原始 profiler 语义）。

### 稳态分阶段分解（生产路径 = 每次新建 tensor + executor）

`PROTO_OP_PROF=1 ./build/proto-acl-bench [--shape MxKxN] --iters 100`，单位 µs（均值，不含每 shape 首次调用）：

| shape (m,k,n) | prep | convB | h2d | make_t | getws | launch | d2h_sync | convC | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (16,16,1) | 0.1 | 0.2 | 17.9 | 2.8 | 9.4 | 24.7 | 177.7 | 0.2 | 233.0 |
| (512,2048,1) | 0.1 | 2.8 | 17.8 | 2.9 | 9.1 | 24.7 | 189.1 | 1.3 | 248.0 |
| (2048,512,1) | 0.2 | 1.0 | 17.0 | 2.9 | 8.9 | 24.8 | 191.7 | 1.4 | 247.9 |
| (256,8192,1) | 0.2 | 14.1 | 32.3 | 4.2 | 14.3 | 34.4 | 437.8 | 0.5 | 537.9 |
| (8192,256,1) | 0.3 | 0.7 | 26.2 | 4.4 | 14.2 | 35.7 | 443.5 | 5.2 | 530.3 |
| (4096,2048,1) | 0.3 | 4.4 | 33.1 | 5.3 | 17.3 | 43.8 | 764.4 | 3.0 | 871.7 |

- 固定开销主项是 `d2h_sync`（D2H issue + 流同步，内含 kernel 执行；小 shape 约 180-200 µs，占 75-80%），其后是 `launch`（`aclnnMatmul` 发射 ~25-44 µs）和 B H2D issue（~17-33 µs）；`aclCreateTensor`×3 仅 2.8-5.3 µs，warm `GetWorkspaceSize` 9-17 µs。  
- 每个 shape 在进程内的第 1 次调用额外付出约 0.5 s（`GetWorkspaceSize` + 内核初始化；T-4 文档原估 90 ms 偏低）。
- 真实 forward（`proto-fwd-test` prompt T=5 + 2 个 decode step，共 3 次 forward）共 2893 次 `matmul_f16_a` 调用 ≈ 964 次/forward，涉及 22 个不同 shape。

### repeatable executor 缓存实验（已回退）

做法：按 `(m,k,n)` 长期保留 `aclTensor* tA/tB/tC` + `aclOpExecutor*` + workspace，首次 `aclnnMatmulGetWorkspaceSize` 后调 `aclSetAclOpExecutorRepeatable(ex)`，后续用 `aclSetInputTensorAddr(ex, 0/1, tensor, addr)` / `aclSetOutputTensorAddr(ex, 0, tensor, addr)` 仅更新地址后直接 `aclnnMatmul`（不销毁 executor；缓存上限 64 项）。

- 功能与稳定性：`proto-acl-test` 连续 3 个进程均 `ALL OK`（含新增跨 shape/换地址/scratch 增长重复调用用例，0 mismatch）；`proto-fwd-test` 输出与基线逐位一致（top-8 同上，`inc-vs-freshfull=0`）。
- 微基准收益不稳定：稳态 `make_t` 2.8→0.2 µs、`getws` 9.4→0.1 µs（小 shape 省 ~12 µs/次，大 shape 省 ~18-22 µs/次）；但 `acl-bench` 交错 ABBA 各 shape 混合（有的 -5~-7%，有的 0~+1%）。真实 forward 的 `PROTO_OP_PROF` 单进程对比显示 ON 467.2 vs OFF 491.9 µs/call（省 ~25 µs/次）。
- 真实路径 ABBA（`--device ascend --decode 4 --runs 2 --warmup 1`，A=ctl 即 T-4+清理，B=repeatable）：

| 臂 | prefill | decode |
|---|---:|---:|
| A1 | 3.010 s | 782.2 ms/tok |
| B1 | 3.015 s | 827.8 ms/tok |
| B2 | 3.016 s | 853.9 ms/tok |
| A2 | 2.790 s | 756.3 ms/tok |

  decode 候选臂反而慢约 8-10%（prefill 无差异）。结合微基准收益 <5% 且不稳定，按协调器指示**回退全部 executor 缓存代码**，只保留清理项；生产路径仍为 T-4 的逐次 tensor/executor 构造。

### T-4 验收清理项（已落地）

1. `tools/acl_test.cpp`：bit-exact 上传用例从 13×2048（26624 元素，只走标量）改为 64×2048（131072 ≥ 65536，走 NEON 向量路径），mismatches=0。
2. `src/device/ascend.cpp`：`matmul_f16_a` 的 `aclDestroyTensor(tA/tB/tC)` 移回 D2H + 流同步之后。
3. 错误路径（`aclCreateTensor`/`GetWorkspaceSize`/`aclnnMatmul` 失败）先 `aclrtSynchronizeStream` 再释放/返回。
4. 改动源码（`src/device/ascend.cpp`、`tools/acl_test.cpp`、`tools/acl_bench.cpp`、`CMakeLists.txt`）统一为 LF。
5. `docs/SMALL_OPS.md` iters 描述与 `acl_bench` 默认 200 次对齐；`acl_bench` 新增可选 `--shape MxKxN` 过滤便于单 shape 分阶段剖析。

## 6. T-1：`matmul_f16_a` 每调用开销（2026-12-18）

测量机与纪律同前（`devixtreme-ssh49`，`/root/llm/src/workers/dev`，A=改动前二进制 `baseline-bin/`，B=本树 `build/`，`OMP_NUM_THREADS=16`，所有 NPU 运行在 `flock /tmp/ascendllm_bench.lock` 内）。冻结基线：decode 544 ms/tok、prefill(T=5) 1.925 s、`PROTO_OP_PROF` matmul_f16_a 平均 631.6 µs/call（getws 135.0 / d2h_sync 413.2 / launch 40.8 / h2d 27.7）。

### 6.1 根因：async 拷贝任务在 310P 上异常昂贵

`proto-acl-bench`（新版，见 6.4）裸拷贝延迟，单位 µs（median）：

| bytes | async D2H + `aclrtSynchronizeStream` | 阻塞 `aclrtMemcpy` |
|---:|---:|---:|
| 32 | 103.7 | 15.7 |
| 2048 | 103.3 | 15.8 |
| 16384 | 334.0 | 16.8 |
| 65536 | 339.4 | 23.1 |
| 262144 | 351.2 | 48.9 |

H2D 方向 2 MB / 4 MB：async+sync 0.512 / 0.701 ms，阻塞 0.199 / 0.375 ms（10.5 / 11.2 GB/s，async 管道 4.1 / 6.0 GB/s）。空 stream 的 `aclrtSynchronizeStream` 只要 1.4 µs，说明成本在 async 拷贝任务本身（及其在 stream 内的排队/完成路径），而非同步 API。

`matmul_f16_a` 原来每调用把一个 B H2D、一个 C D2H 都放进 stream，再 `aclrtSynchronizeStream` 一次收尾；实测（`exp7`，混合 B/C/D2H 方案矩阵，m,k,n=1）：

| mode | 512x2048 | 16x16 | 8192x256 |
|---|---:|---:|---:|
| 0 原路径：async H2D B → launch → async D2H C → SyncStream | 226.6 | 203.6 | 536.3 |
| **1 阻塞 H2D B → launch → SyncStream → 阻塞 D2H C** | **186.5** | **158.1** | **198.8** |
| 2 async H2D + SyncStream + 阻塞 D2H | 211.6 | 190.2 | 222.9 |
| 4 阻塞 H2D + async D2H + SyncStream | 242.7 | 223.2 | 513.7 |
| 5 仅 launch + SyncStream（无拷贝，下界） | 159.5 | 134.7 | 154.2 |

所以：把 D2H 从 stream 里移出（改为 `aclrtSynchronizeStream` 之后的阻塞 `aclrtMemcpy`），并把 B H2D 改为阻塞拷贝，是主要收益来源（尤其 C 为十几~几十 KB 的 shape，8192x256 直接从 536 降到 199 µs）。所有 mode 的输出与 fp16 舍入参考逐元素一致（rel 2.4e-4~4.9e-4）。

### 6.2 改动

`src/device/ascend.cpp`：

1. 新增 `blocking_io()`：默认 true；环境变量 `PROTO_DEV_IO=async` 可完整回退到旧 async 拷贝路径（用于对比与排障，进程内首次读取）。
2. `matmul_f16_a`：B H2D 用阻塞 `aclrtMemcpy`；kernel 发射后先 `aclrtSynchronizeStream`，再用阻塞 `aclrtMemcpy` 取回 C（返回即数据可见，无需末尾再次同步）。`PROTO_OP_PROF` 阶段名保持不变（h2d / d2h_sync 语义分别为阻塞 H2D、SyncStream + 阻塞 D2H）。
3. `acl_matmul`（fp32，acl-test/参考路径）与 `acl_rmsnorm` 同步改为阻塞 H2D + launch + SyncStream + 阻塞 D2H，少一次 stream 同步往返。
4. `upload_f16` 不变：大张量分块异步流水（转换与 H2D 重叠）在 4 MiB chunk 下仍是冷启动最优（见第 3 节）。

### 6.3 已证伪 / 未采用的方向（保留证据）

| 方向 | 结果 |
|---|---|
| repeatable executor：`aclSetAclOpExecutorRepeatable` + 每调用 `aclSetInputTensorAddr`/`aclSetOutputTensorAddr`，缓存 aclTensor 描述符与 workspace（`exp8`，阻塞 IO 下进程内 ABBA 交错，输出逐位一致） | 只省 6.5 / 13.2 / 9.8 / 18.9 µs（16x16 / 512x2048 / 256x8192 / 4096x2048，约 3-5%）；单独在 async IO 下的既有实验（上一会话 T-13B）端到端 decode 反而慢 8-10%。收益小且生命周期/共享 scratch 失效复杂，**不启用**。 |
| 转置方向 `aclnnMatmul(X^T[1,k], W^T[k,m]) -> [1,m]`（`exp3` tbase） | 无收益（512x2048: 172.6 vs 181.0；4096x2048: 559 vs 533，噪声内） |
| `aclnnMv(W[m,k], x[k]) -> y[m]` | 更慢或持平（512x2048: 182 vs 181；4096x2048: 601 vs 533） |
| `aclnnMatmulWeightNz`（预先把权重转成 NZ，`aclnnTransMatmulWeight` 可用） | 310P 直接拒绝：`AclNN_Parameter_Error(EZ1001): Weight NZ is unsupported by the current SOC version [Ascend310P]`。`aclnnTransMatmulWeight` 本身成功（ws≈2×weight），但 WeightNz 计算接口不可用。 |
| 自建 stream 替代默认 stream（`exp6` mode 1） | 无收益（512x2048: 180.7 vs 169.7 µs），且历史记录显示 310P/CANN 9.0.1 下自建 stream 有间歇性错误结果风险，不采用。 |
| 事件同步 `aclrtRecordEvent` + `aclrtSynchronizeEvent` / `aclrtSynchronizeEventWithTimeout(0)` 轮询 | 空 stream 上 record+syncEvent 已需 152.7 µs；`WithTimeout(0)` 返回错误码 107000 无法用于完成判定；`aclrtQueryEventStatus` 轮询 163 次（~1.7 µs/次）总耗时 278 µs，无收益。 |

### 6.4 新 `proto-acl-bench`（B）与 A 对比（`--iters 100`，median µs）

| shape (m,k,n) | A（旧） | B（阻塞 IO） | 变化 |
|---|---:|---:|---:|
| (512,2048,1) | 227.3 | 200.3 | -12% |
| (2048,512,1) | 221.7 | 196.3 | -11% |
| (256,8192,1) | 485.1 | 218.7 | -55% |
| (8192,256,1) | 473.2 | 206.7 | -56% |
| (4096,2048,1) | 826.5 | 548.2 | -34% |
| (16,16,1) | 203.1 | 172.6 | -15% |
| (2048,2048,5) | — | 250.6 | 新增 T=5 用例 |

`PROTO_OP_PROF=1`（`proto-fwd-test` prompt T=5 + 2 decode，7755 次调用，均值）：
`prep=0.5 convB=7.2 h2d=25.9 make_t=4.1 getws=84.6 launch=41.1 d2h_sync=232.2 convC=2.4 total=398.0 µs/call`（基线 631.6 µs/call，-37%；getws 均值含每个 shape 首次 ~25 ms 初始化，稳态 getws 见 exp8）。

### 6.5 端到端 ABBA（`proto-bench $MODEL --device ascend --decode 4 --runs 2 --warmup 1`，3 轮 A B B A = 6 样本/臂）

| 样本 | A prefill s | A decode ms/tok | B prefill s | B decode ms/tok |
|---|---:|---:|---:|---:|
| r1a | 1.882 | 522.2 | 1.379 | 401.5 |
| r1b | 1.866 | 533.4 | 1.441 | 404.3 |
| r2a | 1.915 | 541.9 | 1.475 | 420.5 |
| r2b | 1.892 | 526.7 | 1.462 | 414.0 |
| r3a | 1.800 | 526.3 | 1.376 | 403.5 |
| r3b | 1.855 | 515.8 | 1.456 | 415.0 |
| **中位数** | **1.874** | **526.5** | **1.449** | **409.2** |

prefill **-22.7%**，decode **-22.3%**（409.2 ms/tok ≈ 2.44 tok/s）。

### 6.6 正确性门（本树 B）

- `OMP_NUM_THREADS=16 ./build/proto-acl-test` → `acl-test: ALL OK`（含新增用例 `matmul_f16_a alt-shape x3 rounds (10 shapes) maxdiff=3.106e-02 rel=2.748e-04 bad=0 OK`：10 个不同 shape/不同 A 设备缓冲交替 3 轮、每轮换 B，覆盖 scratch 扩容/收缩，逐元素对 CPU fp16 参考；`PROTO_DEV_IO=async` 下同样 ALL OK）。
- `PROTO_DEVICE=ascend ./build/proto-fwd-test $MODEL "The capital of France is" 2`：`step 0/1: token=11751 inc-vs-freshfull=0 OK`，top-8 `[11751]=17.109 [3750]=15.945 [1259]=15.820 [7201]=15.562 [31586]=15.539 [264]=15.023 [7172]=14.977 [279]=14.453`（与冻结基线逐位一致）；`PROTO_DEV_IO=async` 回退同样一致。

### 6.7 工具改动

- `tools/acl_test.cpp`：新增 (d) 多 shape 交替/重复调用用例（10 个 case × 3 轮，含 scratch 扩容与收缩、同 shape 不同 A 地址）。
- `tools/acl_bench.cpp`：新增 `(2048,2048,5)` shape；raw H2D 段增加阻塞 `aclrtMemcpy` 对照列；新增 small D2H 延迟扫描段（async+sync vs 阻塞）。

## 7. T-6：同步等待精简（aclrtStreamQuery 轮询）与确定性专项（2026-12-18）

### 7.1 根因：`aclrtSynchronizeStream` 固定开销约 65 µs

T-1 后 `matmul_f16_a` 的 `d2h_sync` 阶段（SyncStream + 阻塞 D2H）是最大单项。用临时探针（`exp_t6d`，交替 A/B 进程内比较，median µs）把「实际 kernel 完成」与 `aclrtSynchronizeStream` 的额外固定开销分开：

| shape (m,k,n) | SyncStream 总耗时 | 轮询 SyncStream→D2H 总耗时 | kernel 等待 qwait（轮询） | kernel 等待 syncW | 平均轮询次数 |
|---|---:|---:|---:|---:|---:|
| (16,16,1) | 296.3 | 218.0 | 33.6 | 106.9 | 23.5 |
| (512,2048,1) | 305.2 | 233.0 | 42.4 | 108.2 | 29.8 |
| (2048,512,1) | 304.7 | 232.9 | 42.6 | 109.8 | 29.8 |
| (256,8192,1) | 317.5 | 249.1 | 49.4 | 112.7 | 35.1 |
| (8192,256,1) | 318.8 | 246.6 | 47.6 | 108.3 | 33.6 |
| (4096,2048,1) | 666.2 | 580.9 | 392.3 | 466.4 | 154.5 |
| (2048,2048,5) | 377.9 | 289.8 | 74.9 | 149.8 | 52.7 |
| (64,2048,1) | 311.0 | 225.8 | 40.2 | 116.0 | 28.7 |

结论：`aclrtSynchronizeStream` 比实际完成时刻多 ~65 µs 固定延迟（如 (512,2048,1)：syncW 108 µs vs qwait 42 µs；(4096,2048,1)：466 µs vs 392 µs）。`aclrtStreamQuery + sched_yield`（每 32 次）的等待与纯自旋持平；`aclrtSynchronizeStreamWithTimeout` 与 `aclrtSynchronizeStream` 无差异。

**证伪：不能省略等待直接阻塞 D2H**。`exp_t6c` 紧循环（launch → 阻塞 `aclrtMemcpy` D2H → 立即校验，中间不等待，B 每次迭代换符号/缩放）540 次中 524 次读到旧值（maxrel 33.8）；`exp_t6b` 里看似正确是因为校验前存在 trailing SyncStream。即 310P 上阻塞 D2H 只保证自身拷贝完成，不保证等待流上先前的 kernel 任务；必须先等流完成。

### 7.2 改动

`src/device/ascend.cpp`：

1. `io_mode()`：默认 `blocking+poll`；`PROTO_DEV_IO=sync` 保持阻塞拷贝 + `aclrtSynchronizeStream`（T-1 行为）；`PROTO_DEV_IO=async` 保持 T-1 的 async 拷贝回退。
2. 新增 `wait_stream()`：默认模式轮询 `aclrtStreamQuery(stream_, &st)` 直到 `ACL_STREAM_STATUS_COMPLETE`（每 32 次 `sched_yield`，上限 65536 次 ≈ 90 ms，超时或查询报错回退 `aclrtSynchronizeStream`）；`acl_matmul` / `acl_rmsnorm` / `matmul_f16_a`（blocking 分支）统一调用它。
3. 错误处理路径与 `upload_f16` 的同步不变；async 分支逻辑不变。

`tools/acl_bench.cpp`：新增 `--det N`（默认 100）：每个 shape 重复同一调用 N 次，逐位比较 fp16 输出，打印 `determinism N/N bit-identical`。

### 7.3 `proto-acl-bench --iters 100`（同进程，A=PROTO_DEV_IO=sync，B=默认 poll，median µs）

| shape (m,k,n) | A sync | B poll | 变化 | determinism (both) |
|---|---:|---:|---:|---|
| (512,2048,1) | 197.4 | 121.8 | -38% | 100/100 |
| (2048,512,1) | 200.5 | 117.9 | -41% | 100/100 |
| (256,8192,1) | 223.1 | 135.1 | -39% | 100/100 |
| (8192,256,1) | 199.3 | 128.3 | -36% | 100/100 |
| (4096,2048,1) | 551.3 | 485.8 | -12% | 100/100 |
| (16,16,1) | 175.2 | 105.2 | -40% | 100/100 |
| (2048,2048,5) | 247.6 | 162.0 | -35% | 100/100 |

`PROTO_OP_PROF=1 proto-fwd-test`（7755 calls，均值 µs/call）：T-1 398.0 → T-6 292.9（`d2h_sync=148.5`，T-1 232.2；`getws=80.9`、`launch=32.4`、`h2d=20.8`、`convB=5.5`、`make_t=2.9`、`convC=1.6`）。

### 7.4 端到端 ABBA（A=/root/llm/src/workers/dev/build（T-1），B=dev2（T-6）；`proto-bench $MODEL --device ascend --decode 4 --runs 2 --warmup 1`，3 轮 A B B A = 6 样本/臂，flock 串行）

| 臂 | prefill 样本 (s) | prefill 中位 (s) | decode 样本 (ms/tok) | decode 中位 (ms/tok) |
|---|---|---:|---|---:|
| A T-1 | 1.403, 1.486, 1.478, 1.072, 1.275, 1.423 | 1.413 | 418.4, 420.3, 374.3, 356.7, 358.3, 401.6 | 388.0 |
| B T-6 | 1.010, 1.197, 1.002, 1.025, 1.011, 1.189 | 1.018 | 311.3, 333.1, 291.9, 295.9, 304.3, 333.3 | 307.8 |

prefill **-27.9%**，decode **-20.7%**（相对 T-1；B 最大 decode 333.3 < A 最小 356.7，两臂不重叠；测量期间机器有其他 worker 的编译/验证负载，绝对值偏高）。相对 T-1 报告值 409.2 则为 -24.8%。

### 7.5 正确性门（T-6 树 = baseline-src + T-1 4 文件 + 上述改动）

- `proto-acl-test`（默认 poll）：`acl-test: ALL OK`（含 `alt-shape x3 rounds (10 shapes) maxdiff=3.106e-02 rel=2.748e-04 bad=0 OK`）。
- `PROTO_DEVICE=ascend proto-fwd-test "$MODEL" "The capital of France is" 2`（默认 poll）连续 8 次：8/8 top-1=11751、top-8 与基线逐位一致 `[11751]=17.109 [3750]=15.945 [1259]=15.820 [7201]=15.562 [31586]=15.539 [264]=15.023 [7172]=14.977 [279]=14.453`；inc-vs-freshfull 7/8 为 0，1 次为 0.00781（见 7.6）。
- `PROTO_DEV_IO=sync`：top-8 逐位一致、inc-vs-freshfull=0；`PROTO_DEV_IO=async`：top-8 逐位一致、inc-vs-freshfull=0.00781（<1e-2 OK）。

### 7.6 确定性专项（310P / CANN 9.0.1 aclnnMatmul）

背景：T-2 在集成树中观察到偶发 ±1 fp16 ulp（另 vllm-ascend310p 报告 310P 大 K 窄矩阵 split-K 非确定性）。探针 `exp_det/exp_det2`（直接 ACL 复刻 `matmul_f16_a`：阻塞 H2D、tensor 新建、GetWorkspaceSize、aclnnMatmul、poll 等待、阻塞 D2H、共享 grow-only scratch），在真实 forward 关键 shape 上：

- 交错 shape × 400/520 次（`{(4,8192,1),(260,8192,1),(256,8192,1),(272,8192,1),(8192,256,1),(12288,2048,1),(2048,4096,1),(512,2048,1),(2048,512,1)}` 及 n=2/3/5 扩展共 20 shape × 400 次，cubeMathType=0 与 1）：**全部逐位一致**（distinct hash = 1，mismatch = 0）。
- 每次换 B、同一 B 连续调用两次配对比较（150 对/shape × 20 shape）：**0 对不一致**。
- 生产 `matmul_f16_a` 内嵌 double-call 探针（`PROTO_DEV_DET_CHECK=1`，每次调用后立刻用同一 A/B 重算并逐位比较），完整 device fwd-test 连续 12 次（约 1.8e5 次调用对）：**0 次不一致**，且 12/12 inc-vs-freshfull=0。
- 但未加探针的完整 device fwd-test 连续 8 次中 1 次出现 inc-vs-freshfull=0.00781（1 fp16 ulp @ |logit|≈8–16），另 1 次 `PROTO_DEV_IO=async` 运行也为 0.00781。**无法由 matmul 同输入重算复现，且 async（T-1 前旧拷贝路径语义）同样出现**，说明与 T-6/T-1 的同步方式无关，疑为极低频的设备侧/执行时序相关 1-ulp 现象（T-2 在含 CPU WIP 的树上频率高得多，约 4/14）。
- 结论与建议：(a) 设备单调用本身在探针下稳定，默认路径保留；(b) 若需确定性硬门，推荐 T-3 把 hc inject（m=4 行 × k=8192，仅 32k MAC，CPU fp32 成本 ~10–20 µs）移出设备、用 CPU fp32 计算并缓存 fp32 权重行（这样 `hc_read` 仍只需 1 次设备调用 m=R=256 + 1 次 CPU inject，调用数不增加；注意需回退 down+inject 融合，数值会从 fp16 改为 fp32，需重测 top-8 与 inc-vs-freshfull）；(c) 不建议用 `cubeMathType` 其它值做确定性开关——实测 cube=0/1 均未出现非确定性，无可对照差异，且 310P 只有 fp16 cube 路径。

## 8. T-14：GEMV 权重转置布局微基线与结论（2026-12-18，证伪，未改生产路径）

被测假设：decode 中 GDN/QSA/head 的权重（约 3.75 GB fp16/token）当前按 `W[out,in]` 存储，`matmul_f16_a` 计算 `W[out,in] × X^T[in,T] → C[out,T]` 后主机转置为 `Y[T,out]`；若改为转置存储 `Wt[in,out]` 并用 `X[T,in] × Wt[in,out] → Y[T,out]`（免主机转置），是否显著更快。

测量：`tools/acl_bench.cpp` 新增可选 `--layout` 模式（默认关闭，不改变原有输出/流程；`--layout --iters 100 --det 100`，flock + `OMP_NUM_THREADS=16`），每 hit 计入完整真实开销：主机输入转置/转 fp16、阻塞 H2D、建 3 个 aclTensor、`aclnnMatmulGetWorkspaceSize`、`aclnnMatmul`、`aclrtStreamQuery` 轮询等待、阻塞 D2H、主机 fp16→fp32/转置输出；每个 shape×T 迭代 100 次，逐位比较输出 fp16 位。独立探针 `exp_layout.cpp` 另测了非连续 stride 视图、`aclnnMv` 与更多中间 shape（日志见 `/root/llm/src/workers/layout/layout_bench_full.log`、`exp_layout_full.log`、`layout_bench_default.log`）。

| shape (out,in) | T=1 A 当前 µs | T=1 B 转置 µs | 变化 | T=5 A µs | T=5 B µs | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| head (248320,2048) | 21374.6 | 19397.7 | -9.2% | 24153.4 | 20342.9 | -15.8% |
| gdn_qkvz (12288,2048) | 1301.3 | 1087.2 | -16.4% | 1428.5 | 1143.8 | -19.9% |
| gdn_sout (2048,4096) | 437.3 | 446.7 | +2.1% | 479.7 | 466.7 | -2.7% |
| qsa_q (8192,2048) | 855.0 | 768.7 | -10.1% | 961.2 | 825.8 | -14.1% |
| moe_shexp (512,2048) | 125.0 | 113.7 | -9.0% | 141.9 | 121.1 | -14.7% |

关键事实：

- **两布局输出逐位一致**：5 shape × T=1/5 全部 `A vs B maxabs=0.000e+00`，每个 100/100 位稳定；两者数学等价（pc 端均经 fp16 舍入），转置不会改变数值。
- **瓶颈是 aclnnMatmul fp16 GEMV 内核带宽本身，而非固定开销/转置**：970 MiB 的 head 单次 wait 约 20.9→19.1 ms，对应有效带宽约 **47→52 GB/s**（310P HBM 峰值 ~142 GB/s）；prep+h2d+getws+launch 合计仅 ~100 µs（T=1 head：4.4+37.4+11.0+40.5）。B 布局只把内核有效带宽提高约 10–16%，gdn_sout（out 较小、in=4096）甚至略慢（T=1 +2.1%）。
- **免拷贝 stride/转置视图不可用**：给 `aclnnMatmul` 传 `W[out,in]` 存储上的逻辑 `[in,out]` B 视图（dims `{in,out}`、strides `{1,in}`）时，T=1 输出与 A 逐位一致但无收益（head 20964 vs 21509 µs）；**T=5 结果错误**（对参考 maxabs≈60，310P/ACL 对非连续 B 的 stride 处理不可靠），不能作为生产方案。
- **`aclnnMv` 无收益**：连续 W 的 Mv 与 A 持平（head 21267 µs）；转置存储的 stride 视图 Mv 慢约 1.8–2.9x（head 37612、gdn_qkvz 2288 µs）。
- **端到端收益估算未达目标**：按模型 40 层 = 30 GDN + 10 QSA 估算，decode 可省 head 2.0 + qkvz 30×0.21=6.4 + qsa（q ~0.9 及其它 ~0.5–1）+ 其它 ≈ **10–12 ms/token（约 5%）**，prefill 更低（约 2–3%）；低于本任务“head/gdn/qsa 合计 ≥20 ms/token”的落地门槛。转置上传还会增加一次性冷启动主机转置成本（3.7 GB 权重），且需改 `upload_f16`/前向/HC 回退路径，与 T-15 设备融合改动交叉。
- **结论**：证伪“转置存储可大幅提升 310P GEMV 带宽”的假设；不修改 `device.h` / `ascend.cpp` / `qwen4_forward.cpp` 等生产源码，默认路径与回退开关不变，无新增环境变量。`proto-acl-bench --layout` 保留为可复现微基准；原有默认 `proto-acl-bench` 行为不受影响（`--layout` 未传时不出现该段，`--iters 20 --det 20` 自检正常）。
