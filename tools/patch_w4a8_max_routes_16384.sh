#!/usr/bin/env bash
set -euo pipefail

# Raise host tiling MAX_ROUTES from 8192 to 16384 for the three custom W4A8
# MoE operators so PROTO_PREFILL_CHUNK_MAX=2048 (top-k=8 -> R_tot=16384)
# works without recompiling Ascend C kernels.
BUILD_ROOT="${1:-/root/llm/build-ascend310p-native}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann-9.3.0-beta.2/set_env.sh}"

FILES=(
  "${BUILD_ROOT}/community/csrc/gmm/qwen_w4_a8_int4_matmul_v310/op_host/qwen_w4_a8_int4_matmul_v310_tiling.cpp"
  "${BUILD_ROOT}/community/csrc/gmm/qwen_w4_a8_swiglu_pack_v310/op_host/qwen_w4_a8_swiglu_pack_v310_tiling.cpp"
  "${BUILD_ROOT}/community/csrc/gmm/qwen_w4_a8_pack_v310/op_host/qwen_w4_a8_pack_v310_tiling.cpp"
)

for f in "${FILES[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: missing $f" >&2
    exit 1
  fi
  if grep -q "MAX_ROUTES = 16384" "$f"; then
    echo "SKIP (already patched): $f"
    continue
  fi
  grep -q "MAX_ROUTES = 8192" "$f" || { echo "ERROR: MAX_ROUTES = 8192 not found in $f" >&2; exit 1; }
  [[ -f "${f}.bak_8192" ]] || cp "$f" "${f}.bak_8192"
  sed -i 's/MAX_ROUTES = 8192/MAX_ROUTES = 16384/' "$f"
  echo "PATCHED: $f"
done

# shellcheck disable=SC1090
source "$CANN_ENV"
cd "${BUILD_ROOT}/community/csrc/build/prepare_build"
make -j8 cust_opmaster

SRC_SO="${BUILD_ROOT}/community/csrc/build/prepare_build/libcust_opmaster_rt2.0.so"
DST_SO="${BUILD_ROOT}/artifacts/opp/vendors/custom_transformer/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
[[ -f "${DST_SO}.bak_8192" ]] || cp "$DST_SO" "${DST_SO}.bak_8192"
cp "$SRC_SO" "$DST_SO"
echo "INSTALLED: $DST_SO"