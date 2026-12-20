# Qwen4Forward 分段剖面（PROTO_PROFILE）

## 用法

`include/proto/profile.h` 是 header-only 的 opt-in 粗粒度计时器；只有环境变量
`PROTO_PROFILE=1`（非空且非 `0`）时才读取时钟并在进程退出时向 stdout 打印汇总表。
未设置时每次进入计时器只做一次缓存的布尔/空指针判断，不读时钟、不打印、不改变数值。

```bash
OMP_NUM_THREADS=16 PROTO_PROFILE=1 ./build/proto-bench <model.gguf> \
    --device ascend --decode 4 --runs 2 --warmup 1
PROTO_DEVICE=ascend OMP_NUM_THREADS=16 PROTO_PROFILE=1 \
    ./build/proto-fwd-test <model.gguf> "The capital of France is" 2
```

`src/models/qwen4_forward.cpp` 的 `forward()` 在每次调用开始时建立一个
`prof::ForwardScope(T)`，按调用时的 token 数 `T` 分桶（`T=1` 为 decode，`T>1` 为
prefill），并对以下 11 个 family 累计 `steady_clock` 毫秒：

`embed`、`ple_inject`、`hc_read_attn`、`mixer_gdn`、`mixer_qsa`、`hc_write_attn`、
`hc_read_ffn`、`moe`、`hc_write_ffn`、`final_hc`、`head`。

进程内的第一次 forward 单独记为 `cold` 桶（包含首次反量化与约 3.8 GB fp16 权重上传），
避免冷启动污染稳态数字。汇总表列：`total_ms`、`ms/token`（除以该桶处理的 token 总数）、
`pct`（占该桶 11 段合计的比例）。

## 实测样本口径

- 机器：devixtreme-ssh49（aarch64，96 核，Ascend 310P，CANN 9.0.1）。
- 模型：`/root/llm/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`。
- 命令：`PROTO_PROFILE=1 OMP_NUM_THREADS=16 ./build/proto-bench $MODEL --device ascend --decode 4 --runs 2 --warmup 1`，
  重复两轮；所有计时运行用进程间互斥锁串行包裹（测量时用 `flock /tmp/pa_bench.lock`，锁文件为临时文件，已清理）。
- 桶样本量：cold prefill `T=5` 1 次 forward（warmup）；稳态 prefill `T=5` 2 次
  forward（2 runs）；decode `T=1` 8 次 forward（2 runs × 4 tokens）。
- 端到端对照（proto-bench 中位数）：第 1 轮 prefill 2.891 s、decode 779.3 ms/tok；
  第 2 轮 prefill 3.003 s、decode 796.1 ms/tok。
- 剖面各段之和与 forward 墙钟的差异在 ~1–2%（未单独计时的 n-gram hash 准备、
  reset/state 分配与首尾拷贝等）。

## device 稳态 decode（T=1，8 次 forward 平均）

每轮总耗时 778.5 / 795.6 ms/token，两轮平均 **787.0 ms/token**（下表为两轮平均）：

| family | ms/token | 占比 |
|---|---:|---:|
| moe | 473.23 | 60.13% |
| mixer_gdn | 96.66 | 12.28% |
| hc_read_attn | 83.00 | 10.55% |
| hc_read_ffn | 81.95 | 10.41% |
| mixer_qsa | 24.46 | 3.11% |
| head | 22.39 | 2.84% |
| ple_inject | 2.22 | 0.28% |
| final_hc | 1.88 | 0.24% |
| hc_write_ffn | 0.58 | 0.07% |
| hc_write_attn | 0.53 | 0.07% |
| embed | 0.14 | 0.02% |
| **TOTAL** | **787.04** | **100%** |

要点：decode 的 CPU 瓶颈是 MoE 路由专家约 **60%**；hc_read（attn+ffn）合计约
**21%**；GDN 约 12%；QSA 约 3%；head 仅约 2.8%。这三个残项合计约 93%。

## device 稳态 prefill（T=5，2 次 forward 平均）

每轮总耗时 2848.2 / 2933.2 ms（中位数与 proto-bench 的 2.89–3.00 s 一致，约
**578.2 ms/token**；下表为两轮平均）：

| family | ms/token | 占比 |
|---|---:|---:|
| moe | 429.77 | 74.34% |
| hc_read_attn | 61.51 | 10.65% |
| hc_read_ffn | 42.66 | 7.38% |
| mixer_gdn | 29.12 | 5.04% |
| mixer_qsa | 7.07 | 1.23% |
| head | 4.70 | 0.82% |
| final_hc | 1.61 | 0.28% |
| ple_inject | 0.73 | 0.13% |
| hc_write_ffn | 0.50 | 0.09% |
| hc_write_attn | 0.44 | 0.08% |
| embed | 0.06 | 0.01% |
| **TOTAL** | **578.16** | **100%** |

要点：prefill（T=5）上 MoE 占比升到约 **74%**（T=5 时专家路由的 CPU 逐行反量化
/点积工作量随 token 近似线性放大，而设备投影收益摊薄）；hc_read 合计约 18%；
GDN 约 5%；QSA 约 1.2%；head 摊薄到不足 1%。

## device 冷启动首次 forward（T=5，含权重上传）

两轮 cold 总耗时 10965.4 / 10628.9 ms，平均 **10797 ms**（首次 forward 墙钟约
10.6–11.3 s，其中一过性权重反量化+上传约占 7.9 s）：

| family | 占比 | 说明 |
|---|---:|---|
| mixer_gdn | 42.23% | GDN 层投影权重的首次反量化 + 上传 |
| moe | 24.94% | 共享专家/路由相关权重的首次上传与计算 |
| head | 17.37% | 248320×2048 词表投影权重的首次反量化 + 上传 |
| mixer_qsa | 9.43% | QSA 层投影权重首次上传 |
| hc_read_attn | 2.70% | hc_read 权重首次上传 |
| hc_read_ffn | 2.43% | hc_read 权重首次上传 |
| ple_inject | 0.77% | PLE 注入权重首次上传 |
| 其余（embed/final_hc/writes） | ~0.1% | — |

要点：冷启动额外开销主要来自 `matmul_w` 首次把 fp32 反量化权重转 fp16 后上传到设备
（GDN、head、QSA 等投影），稳态后这些成本消失。

## 正确性门（同一构建，未启用 PROTO_PROFILE）

```text
$ PROTO_DEVICE=ascend OMP_NUM_THREADS=16 ./build/proto-fwd-test $MODEL "The capital of France is" 2
load: 0.10 s (912 tensors)
prompt: The capital of France is  (5 tokens: 760 6511 314 9338 369)
device: ascend310p
forward: 11.31 s (T=5, vocab=248320)
step 0: token=11751 inc=875 ms  inc-vs-freshfull=0 OK
step 1: token=11751 inc=884 ms  inc-vs-freshfull=0 OK
generated: ' Paris Paris'
top-8: [11751]=17.109 [3750]=15.945 [1259]=15.820 [7201]=15.562 [31586]=15.539 [264]=15.023 [7172]=14.977 [279]=14.453
top-1 text: ' Paris'
```

top-8 与基线 device top-8 逐项一致，`inc-vs-freshfull = 0`，且未设置
`PROTO_PROFILE` 时输出中没有剖面表。

## 对下一步优先级的建议

优先做 MoE 路由专家提速（decode 约 60%、prefill 约 74%），其次把 hc_read 上设备
（decode 约 21%）并压缩设备小 shape 调用开销；冷启动上传优化收益主要在一过性 TTFT。
