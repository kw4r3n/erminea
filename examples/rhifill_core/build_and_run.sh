#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SPEC_PATH="$REPO_ROOT/examples/rhifill_core/rhifill_core.spec.sexp"
DEMO_C="$REPO_ROOT/examples/rhifill_core/rhifill_core_demo.c"
OUT_DIR="${ERMINEA_RHIFILL_OUT_DIR:-/tmp/erminea_rhifill_core_demo}"

cd "$REPO_ROOT"
cargo build --release --quiet

echo "=== 1. Bitwuzla QF_ABVFP Unbounded Action Proofs + Protocol BFS ==="
"$REPO_ROOT/target/release/erminea" prove-actions "$SPEC_PATH"

echo ""
echo "=== 2. Emit 4-Target Verified Bundle (Hot/Cold Split: 4 Hot GPU/SIMD + 14 Cold 2D Split-Tree/Host Columns) ==="
"$REPO_ROOT/target/release/erminea" emit-bundle "$SPEC_PATH" \
  --out-dir "$OUT_DIR" \
  --sweep-capacities 64,256,1024,4096,16384

echo ""
echo "=== 3. Compile & Link Pure C11 Host Demo (clang + mold) ==="
LD_FLAG=""
if [ -x /usr/bin/mold ]; then
  LD_FLAG="-fuse-ld=mold"
fi

T0_NS="$(date +%s%N)"
clang -std=c11 -O2 -march=native -Wall -Wextra -Werror $LD_FLAG \
  -I"$OUT_DIR" \
  "$DEMO_C" \
  "$OUT_DIR/rhifill_core_cpu.o" \
  -ldl -lm \
  -o "$OUT_DIR/rhifill_core_demo"
T1_NS="$(date +%s%N)"
BUILD_MS="$(python3 -c "print(f'{($T1_NS - $T0_NS) / 1e6:.1f}')")"
BIN_BYTES="$(stat -c%s "$OUT_DIR/rhifill_core_demo")"
echo "[Build] clang -O2 + mold compiled & linked rhifill_core_demo in ${BUILD_MS} ms (${BIN_BYTES} bytes)"

echo ""
echo "=== 4. Execute Native C11 Verification & CPU/GPU Parity Suite ==="
"$OUT_DIR/rhifill_core_demo"
