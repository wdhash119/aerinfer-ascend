# W4A8 Host Tiling Patch for `PROTO_PREFILL_CHUNK_MAX=2048`

`aerinfer-ascend` supports `chunk=2048` (`kMaxBatch=2048`, `R_tot <= 16384`, workspace `512 MiB`) as of commit `d7a4804`.
Because the three custom W4A8 MoE operators live in the external `build-ascend310p-native` tree, their host tiling rejects `R_tot > 8192` with `W4A8Int4MMGetWs(grouped) failed with status 561002` unless patched.

Only the host tiling library (`libcust_opmaster_rt2.0.so`, symlinked by `liboptiling.so`) needs to be rebuilt — **no Ascend C kernel recompile is required**.

## Automated Patch & Rebuild

```bash
bash tools/patch_w4a8_max_routes_16384.sh /root/llm/build-ascend310p-native
```

## Exact Diffs (`op_host/*_tiling.cpp`)

1. `community/csrc/gmm/qwen_w4_a8_int4_matmul_v310/op_host/qwen_w4_a8_int4_matmul_v310_tiling.cpp`
   - `MAX_ROUTES = 8192` → `MAX_ROUTES = 16384`
2. `community/csrc/gmm/qwen_w4_a8_swiglu_pack_v310/op_host/qwen_w4_a8_swiglu_pack_v310_tiling.cpp`
   - `MAX_ROUTES = 8192, MIN_K = 256, MAX_K = 2560` → `MAX_ROUTES = 16384, ...`
3. `community/csrc/gmm/qwen_w4_a8_pack_v310/op_host/qwen_w4_a8_pack_v310_tiling.cpp`
   - `MAX_ROUTES = 8192, MIN_K = 256, MAX_K = 2560, GROUP_SIZE = 128, GROUPS_PER_BATCH = 8` → `MAX_ROUTES = 16384, ...`

## Verified Impact (TP=2 Ascend 310P3, `MAX_SEQ=131072`)

- **HBM delta**: `+1,106 MB/chip` (`26,638 / 44,278 MB` on NPU 0, `25,106 / 43,693 MB` on NPU 1).
- **Peak chunk (`4096`)**: `706.1 tok/s`.
- **`32K` (`p=36,028`)**: `56,730.3 ms` (`635.1 tok/s`).
- **`88K` (`p=88,028`) prefill**: `162,983.0 ms` (`540.1 tok/s`, `chunk=1024`) → `155,684.1 ms` (`565.4 tok/s`, `chunk=2048`, **+4.7%**).