# aerinfer-ascend

A from-scratch C++20 LLM inference engine for **Ascend 310P** (openEuler, aarch64),
specialized for the **Qwen4** architecture family (Qwen4-35B-A3B MoE and future Qwen4 dense).

> **Status (2026-12-20, Phase 8)** — pure-device `DeviceQwen4Executor` (2×310P TP=2, 8 slots)
> + continuous-batching `Scheduler` with multi-slot **MTP K=1** speculative decoding
> (pair-4 dynamic-slot ACLGraph, 4250 nodes, cross-wave draft/paste batching, batch
> prefill/warm, device top-k argmax fast path).
> Final Qwen4-35B-A3B UD-Q4_K_XL result (128 tokens, math1 prompt, `WARMUP=1`):
> TTFT **194 / 291 / 487 / 871 ms**, TPOT **29.4 / 43.0 / 39.9 / 75.8 ms**, aggregate
> **32.6 / 44.5 / 92.0 / 97.4 tok/s** at concurrency 1 / 2 / 4 / 8 — all TTFT, TPOT,
> and aggregate-throughput metrics exceed the `vllm-ascend310p` reference
> (TTFT 545.6 / 873.3 / 1062.2 / 1214.5 ms; aggregate 28.57 / 38.12 / 74.08 / 34.68 tok/s).
> Final independent verification: **T-47 PASS** (`docs/reports/t47_final_verify_phase8.md`).

## Goals

- **GGUF direct read**: load GGUF weights without conversion (Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16/IQ4_NL), sharded `-0000N-of-0000M` supported.
- **API**: OpenAI-compatible `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models` and Anthropic-compatible `/v1/messages` + `/v1/messages/count_tokens`, with streaming (SSE), thinking/reasoning extraction, tool calling, auth & CORS.
- **Simple, extensible architecture**: clean layer separation so Qwen4 variants (dense, other sizes) plug in without restructuring.

## Current architecture

- **Device executor** (`src/models/qwen4_device.cpp`): 8 logical slots, `kMaxBatch=32`, pre-packed device weights resident in HBM (≈13.2 GB per rank), TP=2 row-split with HCCL AllReduce.
- **Three ACLGraph types** (TP=2 allows at most 2 live graphs per process; selected by `PROTO_GRAPH_SIZES` / `PROTO_PAIR_GRAPH`):
  - `2` — single-slot T=2 verify graph (c=1 fast path);
  - `8` + `PROTO_PAIR_GRAPH=1` — **pair-4 dynamic-slot verify graph** (4 slots × 2 tokens = 8 rows; per-row dynamic slot/position staging, KV gather via `aclnnIndexSelect`, per-group alt state snapshots, rollback by D2D copy);
  - default plain fallback `1,8` (T=1 + width-8 batch graph) when `--spec-k 0` or spec is disabled.
- **MTP K=1 speculative decoding** (on by default, `--spec-k 1`): batched draft cells (`mtp_cells_batch_argmax`, kv-only warm/paste), `verify_pairs_step_argmax`, `rollback_verify_keep`; greedy requests use device top-k argmax; other sampling params / `temperature>0` fall back to full logits + sampler.
- **Scheduler** (`src/runtime/scheduler.cpp`): continuous batching; chunked batched prefill (`forward_rows`, slot-major rows, `R≤32`) + batched MTP warm; multi-wave decoding for c>4 with cross-wave batched draft/paste; T-43 plain-padding/max-seq guards; plain fallback uses row-batched `forward_rows`.
- **Batch row body** (`forward_rows` / `w4a8_full_body_rows`): row-level HC / dense / MoE / head; GDN conv single `seq_len=S` launch (bitwise equal to per-token), strided-out step writebacks; QSA batched attention chain; MoE W4A8 routed split into 16-row chunks above 16 rows.
- **APIs**: OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models`, Anthropic `/v1/messages` (`/count_tokens`), `/health`.
- **Tools**: `aerinfer-serve`, `aerinfer-bench`, `aerinfer-fwd-test`, `aerinfer-ops-test`, `aerinfer-acl-test`, `aerinfer-acl-bench`, `aerinfer-gguf`, `aerinfer-tok-test`, `aerinfer-check-tensor`, `aerinfer-feat-test`.

## Layout

```
include/proto/     public headers (artifact, device, models, runtime, serve)
src/
  artifact/        GGUF reader, K-quant dequantization
  device/          Ascend 310P ACLNN ops, ACLGraph helpers, HCCL TP=2
  models/          Qwen4 model weights + device executor (qwen4_device.cpp)
  runtime/         engine, scheduler, sampling, tokenizer, KV cache
  serve/           HTTP server (OpenAI + Anthropic)
apps/              aerinfer-serve entry
tools/             benchmarks and unit/smoke tests
docs/              BASELINE.md, ARCHITECTURE.md, PROFILING.md, SMALL_OPS.md
docs/reports/      curated engineering / verification reports (Phase 0–8)
third_party/       cpp-httplib (vendored, MIT)
```

## Build

Requirements:
- GCC ≥ 12 (C++20), CMake ≥ 3.16, OpenMP
- Ascend CANN 9.3.0-beta.2 toolkit (`source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh`)
- Ascend 310P custom operator package providing `aclnnQwenW4A8Int4MatmulV310`,
  `aclnnCausalConv1dV310`, `aclnnRecurrentGatedDeltaRuleV310`
  (`custom_transformer` / native-overlay OPP; not included in this repository)

```bash
source /usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="<custom_transformer>:/root/llm/src/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export OMP_NUM_THREADS=16
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
./build/aerinfer-serve --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --device ascend --slots 8 --port 8008
```

OpenAI-compatible streaming:

```bash
curl http://127.0.0.1:8008/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"3x+7=22, x="}],"stream":true}'
```

Anthropic-compatible streaming:

```bash
curl http://127.0.0.1:8008/v1/messages \
  -H 'Content-Type: application/json' -H 'x-api-key: none' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4","max_tokens":128,"messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Useful options / environment variables:
- `--kv-dtype fp16|int8|rk8v4|sk4v4|sk4v2|sk2v2` — KV cache format (`fp16` and device-side `int8` verified live on Ascend 310P3 with ACLGraph; host codecs covered by `aerinfer-feat-test`)
- `--enable-thinking <0|1>`, `--reasoning-effort off|low|high|xhigh`, `--api-key`, `--no-cors`, `--min-p`, `--repeat-penalty`
- `--spec-k 0` — disable MTP (plain continuous batching; graph default becomes `1,8`, no pair graph)
- `--spec-k 2|3` (or `PROTO_SCHED=0`) — legacy serial spec path; scheduler treats K≠1 as plain
- `PROTO_GRAPH_SIZES`, `PROTO_PAIR_GRAPH`, `PROTO_PREFILL_CHUNK` (32), `PROTO_DUMMY_CAP` (1024), `PROTO_SCHED_TRACE=1` (wave/prefill/acceptance trace), `PROTO_SCHED_STATUS_MS` (status line interval, default 5000; prefill progress lines ~1/s), `PROTO_SCHED_LOG=0` (disable scheduler status logs), `PROTO_DEVICE_PROFILE=1` (stage profile, disables ACLGraph), `PROTO_ACLGRAPH=0` (eager)

## Performance (final, T-47)

`/v1/chat/completions` SSE, `max_tokens=128`, same math1 prompt, `ROUNDS="4 2 3 2"`, `WARMUP=1`,
fresh build, all requests `ok_all=True`, 0 ERROR:

| Concurrency | TTFT med / p90 (ms) | TPOT med / p90 (ms) | Aggregate (tok/s) | vllm-ascend310p wall (tok/s) / TTFT med (ms) |
|---|---|---|---|---|
| 1 | **194.4 / 199.8** | **29.4 / 29.6** | **32.60** | 28.57 / 545.6 |
| 2 | **290.7 / 385.3** | **43.0 / 44.6** | **44.48** | 38.12 / 873.3 |
| 4 | **487.3 / 762.8** | **39.9 / 42.1** | **92.00** | 74.08 / 1062.2 |
| 8 | **871.1 / 1431.0** | **75.8 / 79.8** | **97.38** | 34.68 / 1214.5 |

See `docs/BASELINE.md` for the full mixture matrix and hardware/memory details.

## Verification

- Device/CPU regression: `aerinfer-feat-test`, `aerinfer-ops-test ALL OK`, `aerinfer-acl-test ALL OK`, `aerinfer-fwd-test`
  (CPU + device): top-1 11751 ` Paris`, `inc-vs-freshfull=0`, MTP K=1/2/3 match=OK
  (acceptance 83.3% / 70.0% / 58.3%).
- Probe suites (t34–t45): bitwise (`maxabs=0`) for `forward_rows`, `verify_pairs_step`,
  rollback, dynamic slots, pair graph 4250 nodes, device top-k argmax with tie/NaN/bounds fallback.
- Scheduler independent equivalence: 32/32 spec vs `--spec-k 0` character-identical checks
  (c=1/2/4/8, long prompt, tiny max_tokens, slot reuse, non-greedy, mixed, Anthropic SSE,
  abort), long-prompt `max_seq` boundary 0 ERROR, smoke 9 PASS + 1 SOFT + 0 FAIL.
- Full details: `docs/reports/t47_final_verify_phase8.md` (PASS), `docs/reports/`.

## Known limits / notes

- Pair-4 verify ~72 ms/wave is dominated by MoE W4A8 small-M and GDN/QSA/head weight reads
  (kernel-level headroom remains); c=8 runs two waves serially on TP=2.
- `--spec-k 1` speculation is enabled for greedy requests; non-greedy uses full logits path.
- Vision tower and QSA sparse indexer are not implemented (text-only).
- Requires the Ascend 310P custom OPP kernels listed under Build; model weights are not included.
- CANN 9.3 / TP=2 ACLGraph supports at most two live graphs per process (driver event limit);
  `--slots` logical slots default 8.

## Reports and documentation

- `docs/reports/README.md` — index of Phase 0–8 optimization and verification reports

> Renamed from `ascendllm` (originally `prototype-ascend310p`) to `aerinfer-ascend` on 2026-12-21; internal C++ namespace `proto` and `PROTO_*` environment variables are retained for compatibility.
- `docs/BASELINE.md` — current performance baseline + tuning history
- `docs/ARCHITECTURE.md` — current architecture and historical mapping
- `docs/PROFILING.md`, `docs/SMALL_OPS.md` — profiling and operator notes
