# Reports

Curated engineering and verification reports for the ascentllm Phase 0–8 work
(2026-12-18 – 2026-12-20, Ascend 310P3 ×2).

| File | Scope |
|---|---|
| `optimization_report_phase8.md` | **Current optimization summary (Phase 8)** — device argmax, GDN/QSA/MTP batching, cross-wave draft/paste, plain fallback, final matrix |
| `t47_final_verify_phase8.md` | **Final independent verification, Phase 8 (PASS)** — fresh build, bitwise probes, scheduler equivalence, matrices, audit |
| `t44_diag_report.md` | Phase 8 diagnosis (stage profile, op counts, microbenchmarks) |
| `t45_phase8b_report.md` | Phase 8 device optimization (device top-k argmax, GDN strided-out, QSA batched attention, MTP batching) |
| `t46_sched8c_report.md` | Phase 8 scheduler optimization (cross-wave draft/paste, plain fallback via `forward_rows`) |
| `optimization_report_phase7.md` | Phase 7 optimization summary (multi-slot MTP K=1, pair-4 dynamic-slot graph, batched prefill, 7b/7c passes) |
| `t43_reverify_report.md` | Phase 7 re-verification after fixing the plain-padding reset defect (PASS) |
| `t42_final_verify_report.md` | Phase 7 first independent verification (found plain-padding + `max_seq` defect; fixed in T-43) |
| `phase0_report.md` | Phase 0 baseline freeze and CANN 9.3 / 310P hardware probe |
| `optimization_report_phase1-6.md` | Phase 1–6 optimization history |
| `tuning_report_vllm_ascend310p.md` | Reference `vllm-ascend310p` analysis used to set the comparison baseline |

Final current baseline: `docs/BASELINE.md` (Phase 8 section) and
`docs/ARCHITECTURE.md` (Phase 8 section). Headline math1 matrix
(`WARMUP=1`, `ROUNDS="4 2 3 2"`, `max_tokens=128`): TTFT median
194/291/487/871 ms, TPOT median 29.4/43.0/39.9/75.8 ms, aggregate
32.6/44.5/92.0/97.4 tok/s at concurrency 1/2/4/8 — all exceeding the
`vllm-ascend310p` reference (`28.57/38.12/74.08/34.68 tok/s`,
TTFT `545.6/873.3/1062.2/1214.5 ms`).

Note: historical reports reference probe scripts/logs that lived in the
development workspace `scratch/` and are not part of this repository.
