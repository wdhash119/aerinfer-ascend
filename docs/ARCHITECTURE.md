# aerinfer-ascend architecture

## Phase 8 当前实现（2026-12-20）

> 本节为当前架构总览（Phase 8，T-47 独立验收 PASS）；Phase 7 与早期章节保留为历史。

### Phase 8 相对 Phase 7 的关键变化
- **pair-4 verify 快速 argmax**：`verify_pairs_step_argmax` / `mtp_cells_batch_argmax` 在 head 本地 logits 后直接 `op_topk_last(k=2)` 仅 D2H 小值/索引并由 host 按 `vocab_off` 合并，取代全 logits D2H + host 扫描；同 rank tie（top1==top2）/NaN/越界/乱序回退完整路径，`op_topk_last` 失败时运行时禁用并回退；tie/NaN/跨 rank 测试见 T-45/T-47。
- **行 op 与 MTP 批量化**：GDN 步级 compact/写回使用 `NdView` strided-out（`op_muls_v/op_cast_v/op_mul_v`，ACLGraph 可捕获，逐位）；QSA pair attention `nkv_l==1 && G>1` 合并为 `op_bmm(batch=G)` 3D 链（TP1/G=1 保留原路径）；MTP QSA eh stack-add/RMSNorm/rope BMM/V compact+scatter/gate 批量化（G4 argmax 6.53ms、kv-only 1.80ms）；pair 图节点 5000→4250。
- **Scheduler 跨波批量**：`process_spec_waves` 三阶段：全部波真实槽一次 draft（G≤8 argmax/full）→ 逐波 pair-4 padded verify/接受/rollback/状态更新 → 所有 accepted && !done 槽一次 kv-only paste（G≤8）；c=8 迭代 ~200→~160ms；trace 增 `draft batch G=.. waves=..`/`paste batch G=..`/`wave=i/n`。
- **plain 回退提速**：`plain_decode_step` 在尾槽 busy/非 packed 时改用 `forward_rows(real_slots,1,...,all_logits=true)` 行批量 eager；满宽 packed `0..7` 仍走 width-8 图（`full_graph`），尾槽空闲时保留 dummy padding 图；`busy[]`、`max_seq_` 守卫与超长 prompt 空 length admission 保持（T-43 修复）。
- **诊断/回归资产**：`t44_diag_report.md`、`t45_phase8b_report.md`、`t46_sched8c_report.md`、`t47_final_verify_phase8.md`、`optimization_report_phase8.md`；`docs/BASELINE.md` Phase 8 表为最终性能基线。

---

## Phase 7 实现（2026-12-19，历史总览）

> 以下为 Phase 7 总览；当前以 Phase 8 与 `docs/BASELINE.md` Phase 8 节为准。详细性能与验收见 `docs/BASELINE.md` Phase 7 节与 `docs/reports/optimization_report_phase7.md`、`docs/reports/t43_reverify_report.md`。

### 代码层次（现行）

```
include/proto/
  models/qwen4_device.h      DeviceQwen4Executor：多槽设备执行器公开 API
  runtime/scheduler.h        Scheduler：连续批处理 + MTP K=1
  runtime/engine.h           Engine / SpecRunnerT（串行回退）
  device/ascend_ops.h        CANN 9.3 算子封装（含 NdView/strided/index_select/scatter）
  models/qwen4.h, artifact/, tensor.h, profile.h, runtime/*, serve/*
src/models/qwen4_device.cpp  设备执行器：权重/槽状态、T=1/T=2 图、forward_rows 行批量、
                            verify_pairs_step(_argmax)、rollback_verify_keep、
                            mtp_cells_batch(_argmax)/mtp_reset_slot、pair-4 动态槽图
src/models/qwen4_*.cpp       模型权重读取/打包辅助（HC/GDN/QSA/MoE/PLE/MTP/config）
src/device/ascend_ops.cpp    ACLNN 算子 + HCCL 行切分 AllReduce + ACLGraph 捕获原语
src/runtime/scheduler.cpp    调度线程：admit/reap/abort；批量 prefill + 批量 MTP warm；
                            plain 解码（step_batch/T=1）+ 多槽 pair-4 波次（dummy padding）
                            + c=1 T=2 快路径 + simple-greedy argmax 快路径
src/runtime/engine.cpp       会话/请求入口；
                            spec_k==1 + 调度器时默认 PROTO_GRAPH_SIZES=2,8+PAIR_GRAPH=1
src/serve/http_server.cpp    OpenAI + Anthropic SSE
```

依赖方向保持 `artifact → tensor → device → models → runtime → serve`。

### Phase 7 关键机制
- **图桶（TP=2 最多 2 张 ACLGraph）**：默认 `2,8` + `PROTO_PAIR_GRAPH=1`：bucket 2 为单槽 T=2 verify（c=1 热路径）；bucket 8 为 pair-4（4 槽×2 token，slot-major 8 行）动态槽 verify 图。`--spec-k 0` 回退 `1,8`（T=1 + plain-8）。“plain-8”与“pair-4”共用 bucket 值 8，由 `PROTO_PAIR_GRAPH` 区分语义，互斥使用。
- **行批量执行器**：`forward_rows(slots[G], steps=S, tokens, positions, all_logits, multi)`：`R=G*S≤32` 行一次完成 HC/dense/MoE/head；GDN conv 用 `seq_len=S` 单 launch（bitwise 等于逐 token），recurrent 逐步 `T=1,B=G`；QSA 用 `op_index_select_rows` 从 `[nkv_l,slots,max_seq,hd]` KV 池 gather 每个槽块；PLE 历史 gather→逐槽 token_math→fp32 scatter；MoE `Tb>16` 按 16 行分块。
- **动态槽 pair verify + 回滚**：`verify_pairs_step(_argmax)` 4 槽×[u,d]，8 行验收；step0 后 conv/recurrent state 与 PLE hist 经 index_select/copy 存入 4 组 alt；`rollback_verify_keep(keep[G])` keep=1 用 D2D memcpy 恢复 token0 后状态并截断 host seq，keep=2 保留双 token。
- **MTP 批量**：`mtp_cells_batch(_argmax)` G≤8 槽批量 cell（kv-only 快路径仅到 KV scatter，用于 31 步 warm 与 accepted paste）；`mtp_reset_slot` 单槽隔离。MTP KV `[nkv_l, slots, max_seq, hd]`。
- **Scheduler**：预填每轮对每个未完成请求推进一个 chunk（≤32，`PROTO_PREFILL_CHUNK`）；`warm_ready_specs` 按位置跨槽批量预热 MTP；解码中 greedy-simple（temp≤0 且 repeat_penalty==1）走 argmax 快路径，否则完整 logits+Sampler；plain 解码 `step_batch` 的 width-8 padding 仅在尾部槽全部空闲时启用（否则 eager，T-43 修复）；plain 路径带 `feed_pos+1>=max_seq_` 守卫，超长 prompt（>max_seq_）admission 返回空 length 不连坐。
- **探针与验收**：`docs/reports/`（Phase 0–8 报告与验证）；最终独立 PASS `docs/reports/t43_reverify_report.md`。

---

## 早期架构映射（2026-12-18 历史）

以下为早期 C++20 原型的参考映射与分层记录（当时设备后端尚为 CPU fallback + ACL 实验算子）；当前设备执行器/连续批处理以本节上方 Phase 7 与 `docs/BASELINE.md` 为准。

From-scratch C++20 inference engine prototype for **Ascend 310P** (openEuler, aarch64),
specialised for the **Qwen4 (qwen4exp)** family. The layering mirrors the reference
projects we study (`ninfer-t10`, `seppia`, `vllm-ascend310p`) so that operators can be
tuned one at a time without touching the rest of the engine.

## Reference mapping

| Reference | What we borrow | Where it shows up here |
| --- | --- | --- |
| `ninfer-t10` (`src/ops/*`, `src/models/qwen4_exp/*`, `src/runtime/*`) | Model executor per family; immutable model vs mutable executor state; one directory/file per op family (hyper_connection, gdn, qsa, moe_route/moe_experts, ple_inject, …) | `src/models/qwen4_forward.cpp` (state + orchestration) + `qwen4_hc/gdn/qsa/moe/ple.cpp` |
| `seppia` (`core → kernels → nn → models/<family> → engine → serve`) | Strict layer DAG; one primitive per file; measurement/perf tooling separate from the engine | `device` (kernels) ← `models` (executor) ← `runtime` (engine/sampling) ← `serve` |
| `vllm-ascend310p` (`vllm_ascend/{platform,ops,model_executor,_310p}`) | 310P-specific pieces segregated (`_310p/ops/{fla,layernorm,rotary_embedding}`); ACLNN ops behind a backend abstraction; quant adapters | `Backend` (virtual kernel API) with `src/device/ascend.cpp` (ACLNN) and `src/device/cpu.cpp` (NEON reference) |

## Layers (current tree)

```
include/proto/
  common.h, tensor.h, json          shared types + logging
  device.h                          Backend / DeviceBuffer kernel interface
  profile.h                         opt-in PROTO_PROFILE segment timer (header-only)
  models/qwen4.h                    Qwen4Config + Qwen4Weights (GGUF tensor views)
  models/qwen4_forward.h            Qwen4Forward: mutable executor (state + forward)
  runtime/{engine,sampling,tokenizer,chat_template,kv_cache}.h
  serve/http_server.h

src/artifact/    gguf.cpp (reader, sharded mmap) + quants.cpp (GGML dequant, NEON+
                 scalar bit-exact paths)
src/device/      cpu.cpp   — NEON reference backend
                 ascend.cpp — ACL: aclnnMatmul/aclnnRmsNorm, upload_f16/matmul_f16_a
                 (pinned staging, NEON fp32→fp16, chunked H2D, per-call tensors)
src/models/      qwen4.cpp        — config + tensor lookup
                 qwen4_common.h   — shared scalar helpers (silu/sigmoid/dot/rmsnorm_row)
                 qwen4_forward.cpp — construction, layer state, matmul_w, top-level forward
                 qwen4_hc.cpp     — hyper-connection read/write
                 qwen4_gdn.cpp    — Gated DeltaNet mixer
                 qwen4_qsa.cpp    — QSA attention mixer
                 qwen4_moe.cpp    — router top-k + routed/shared experts
                 qwen4_ple.cpp    — n-gram PLE injection
src/runtime/     engine.cpp (prompt → decode loop), sampling.cpp, tokenizer.cpp,
                 chat_template.cpp, kv_cache.cpp
src/serve/       http_server.cpp  — OpenAI /v1/chat/completions + Anthropic /v1/messages
apps/serve.cpp   aerinfer-serve
tools/           fwd_test.cpp (proto-fwd-test), bench.cpp (proto-bench),
                 acl_test.cpp (proto-acl-test), acl_bench.cpp (proto-acl-bench),
                 gguf_dump.cpp (proto-gguf), tok_test.cpp, check_tensor.cpp
docs/            ARCHITECTURE.md, BASELINE.md (baseline + tuning results),
                 PROFILING.md (PROTO_PROFILE segment breakdown),
                 SMALL_OPS.md (n=1 device-op latency + cold-start upload)
```

Dependency direction (must stay acyclic):

```
artifact ─► tensor ─► device ◄─ models ◄─ runtime ◄─ serve
```

## Key boundaries

- **`device::Backend`** (`include/proto/device.h`) is the kernel interface:
  host-pointer reference kernels (`matmul`, `rmsnorm`, …) plus optional
  device-resident ops (`upload_f16`, `matmul_f16_a`). `cpu.cpp` implements the
  NEON reference; `ascend.cpp` implements ACLNN and falls back to CPU on error.
  `upload_f16` keeps a grow-only pinned staging buffer, converts fp32→fp16 with
  NEON `vcvt_f16_f32` (bit-exact with scalar), and pipelines ≥4M-element tensors
  in ~4 MiB chunks; `matmul_f16_a` reuses pinned B/C staging and merges the
  kernel and D2H synchronisations into one; per-call tensors/executor are still
  created each time (a repeatable-executor cache was measured and reverted).
- **`Qwen4Weights`** is immutable after load (GGUF tensor views); `Qwen4Forward`
  owns all mutable state: HC stack, `seq_ids_`, QSA K/V cache, GDN conv/state,
  PLE conv history, and the fp16 `weight_cache_` (device-resident projection /
  head / ssm_out / shared-expert / hc_read weights, key `name#row0`).
- **`Qwen4Forward::matmul_w`** is the single device dispatch point for linear
  projections: on cache miss it dequantises once into a thread-local mmap
  (`MADV_HUGEPAGE`) `WeightStage` buffer (~1.9 GiB/thread host, released at
  thread exit), uploads fp16 into the cache and calls `Backend::matmul_f16_a`;
  on cache hit it only calls `matmul_f16_a`; on CPU it calls `matmul_tokens`.
  `hc_read` (`qwen4_hc.cpp`) also routes `down/up/inject` through `matmul_w`
  with per-token `T=1` calls to avoid the fp16 N-dependency.
- **Op families** live in their own translation units under `src/models/`, using
  the shared helpers in `qwen4_common.h`. Tuning one op touches one file.
  `qwen4_moe.cpp` evaluates routed experts on CPU with an OpenMP direct path
  (4 rows at a time, dequantise+dot without materialising full expert matrices;
  bit-exact to the scalar reference). `src/artifact/quants.cpp` provides
  NEON-vectorised, bit-exact dequant for F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL.
- **Profiling** (`include/proto/profile.h`): header-only opt-in timers compiled
  into `forward()`; enabled only by `PROTO_PROFILE=1` (otherwise a cached
  bool/null check, no clocks, no output). `docs/PROFILING.md` records the
  pre-tuning segment breakdown (`moe`, `mixer_gdn`, `hc_read_*`, `mixer_qsa`,
  `head`, …); `docs/SMALL_OPS.md` records n=1 device-op latency and upload
  cost (`PROTO_UPLOAD_PROF=1`, `PROTO_OP_PROF=1`, `proto-acl-bench`).

## Tuning workflow

Per `engine-tuning-kit` (`skills/inference-tuning-playbook`):

1. **Freeze baseline** with `proto-bench` (fixed prompt, greedy decode, warm-up,
   repeated runs, median). Records live in `docs/BASELINE.md`.
2. **Classify the bottleneck** before touching a kernel (prefill vs single-stream
   decode; host dequant vs NPU compute vs ACLNN launch overhead).
3. **Lever order**: config/runtime → memory/data → ops/kernels. Op rewrites use
   the `kernel-iteration` skill (multi-arm screening, ABBA interleaving, bitwise
   or tolerance gates, Amdahl conversion to end-to-end).
4. **Quality gates**: fixed prompt logits/top-1 must stay identical (CPU) or
   within the documented fp16 tolerance (device).

## Known limitations / next levers

- Dequant runs on CPU (GGML K-quant formats have no ACLNN op); `dequant` is kept
  out of the ACL backend on purpose. `quants.cpp` is NEON-vectorised and bit-exact
  with the scalar formulas; the first `matmul_w` miss per weight also pays the
  dequant cost but now stages into a THP-backed reusable buffer.
- MoE routed experts still run on CPU (bit-exact direct path, OpenMP 4-row
  chunks, still a major decode cost); the MoE router stays CPU fp32
  because fp16 rounding can flip the top-k expert choice. `hc_read` defaults to
  the baseline-equivalent per-token `n=1` device projections (inject rows are
  the 4-row `down_inject` suffix of the same tensor), which keeps
  `inc-vs-freshfull == 0` and top-8 bit-identical. `PROTO_HC_BATCH=1` opts into
  the batched path: down (aligned 256 rows) and up as one `n=T` projection each
  (2 device calls per hc_read instead of 3 per token: 80 fewer calls per decode
  token, ~1040 fewer per T=5 prefill) with the 4-row inject on CPU fp32; on the
  isolated baseline that measured prefill −37% (1.77–1.90 → 1.12–1.17 s) and
  decode −29% (483–556 → 367–375 ms/tok), but the 310P `n=T` fp16 rounding
  differs from `n=1` (logit drift ~0.01–0.4, and unaligned `m` shapes like the
  old fused `m=260` / `m=4` inject show occasional split-K non-determinism), so
  it is opt-in / A-B only until the determinism work lands. Small weights are
  cached fp32 (`small_weight`) in both paths.
- Small repeated weights (hc norm, qsa q/k norm, gdn conv taps / ssm_a /
  dt_bias / ssm_norm, ple norms / conv taps, MTP norms) are dequantized once
  into `small_cache_` (fp32) and reused for every token/layer.- `n=1` `aclnnMatmul` fixed overhead is ~200 µs/call, ~80% of it `d2h_sync`
  (D2H + stream sync, kernel included), plus launch (~25–44 µs) and B H2D issue
  (~17–33 µs); `aclCreateTensor` ~3–5 µs, warm `GetWorkspaceSize` ~9–17 µs;
  each new shape's first call costs ~0.5 s. A real forward makes ~964
  `matmul_f16_a` calls over 22 shapes. This fixed cost dominates small-shape
  ops (e.g. GDN `qkvz`/`sout` matmuls, ~65 ms/token) and bounds what per-file
  CPU rewrites can still gain (see `docs/SMALL_OPS.md`).
- QSA indexer (sparse attention) not implemented; vision unused; no batching. GDN state heads still run on CPU (~30 ms/token) and `qwen4_gdn.cpp`
  file-local losses are <2% end-to-end.
- MoE expert weights (must not be fully cached: 256×3×512×2048 fp16 ≈ 64 GB > 44 GB
  HBM) are the main remaining decode cost — candidate for an LRU device cache or
  `aclnnGroupedMatmul` (see `host-memory-tiering`).
- Memory: HBM-resident fp16 weights ≈ 4.4 GB (baseline 3.8 GB + 653 MiB hc_read);
  host `WeightStage` up to 1.895 GiB per forward thread; pinned staging/ACL
  scratch are KB-to-MB scale on top of that.

## MTP speculative decoding (T-3, opt-in)

The GGUF ships the trained MTP draft block at `blk.40` (`nextn.eh_proj`,
`nextn.enorm/hnorm`, `nextn.hc_head_*`, plus a full Qwen4 decoder layer:
QSA + HC + MoE, no PLE). `src/models/qwen4_mtp.cpp` implements it on the
`Qwen4Forward` state: the input cell for position p combines the main model's
pre-final-mixer 4-stream HC stack at p with the token at p+1
(`fc_hidden(hnorm(h_p)) + fc_embedding(enorm(Emb(t_{p+1})))`, the `eh_proj`
columns split 0..2047 / 2048..4095, embedding residual added to every stream),
runs one decoder layer in a separate QSA K/V slot (position = p) and collapses
it with `nextn.hc_head_*` into the LM head. Verified against the reference
semantics (`vllm/models/qwen4_exp/amd/mtp.py`, `ninfer-t10` GGUF plan); RMSNorm
weights are direct gains in the GGUF (the reference's `1 + w` folds in during
conversion, same as every main-model norm).

Engine integration (`runtime::SpecRunner`, `EngineOptions::spec_tokens`,
`--spec-k` CLI / `PROTO_SPEC_K` env, 0..3, default 0 = off):

- Prefill feeds the draft cache over the prompt, then each round runs K chained
  draft cells, one T=K+1 main forward (`forward_ex` with all-position logits +
  multi stream), greedy accept, and `rollback_after_verify` discards the
  rejected suffix. The main model's GDN conv/delta state and PLE conv history
  are checkpointed per verify token (`VerifyCheckpoint`, ~63 MB/token, reused
  across rounds); QSA K/V and the HC stack need only overwrite. The MTP cache
  truncates to the accepted prefix, with a one-cell repair when all K drafts
  are accepted.
- Greedy only (`temperature <= 0`); `temperature > 0` falls back to the plain
  loop so the sampling distribution is unchanged. `--spec-k 0` is the
  rollback switch.
- Correctness: greedy K=1/2/3 output equals the plain greedy decode token for
  token on CPU and ascend (12-token self-test in `proto-fwd-test`); measured
  draft acceptance on "The capital of France is" 71% / 58% / 44% (K=1/2/3).
- Speed: with the current CPU-bound MoE/GDN (linear in T) the verify forward
  only amortizes ~70 ms/token of fixed device overhead, so K=1 is roughly at
  parity and K=2/3 are slower than K=0 until the T-2 CPU MoE work lands and
  acceptance improves; default off.

## Tuning results (2026-12-18)

Accepted levers: MoE routed direct path (T-2, ~2x, bit-exact), `hc_read` on
hybrid device/T=1 (T-3, decode −8.3%), pinned/NEON/chunked upload (T-4, cold
−16.7%), NEON dequant (T-7, bit-exact, Q6_K 2.6–2.9x), `WeightStage` first-miss
staging (T-10, cold −47.4%), plus T-13 cleanup and the T-1 profile hook.
Falsified/reverted: GDN file-local optimisation (T-8, <2% e2e), host fp32
`hc_read` cache (T-11, slower under the 20-CPU cgroup quota), repeatable
executor cache (T-13B, real-path decode slower 8–10%). Integration A/B on
`proto-bench`: warm device prefill 2.777→1.889 s, decode 757.4→526.2 ms/tok,
cold start 11.094→3.796 s, CPU prefill 4.937→1.982 s, decode 1414.3→537.0
ms/tok; details and per-lever evidence in `docs/BASELINE.md`.
