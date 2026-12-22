#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/target/release/erminea"

if [ ! -x "$BIN" ]; then
  (cd "$ROOT" && cargo build --release)
fi

TMP_OUT="$(mktemp -d)"
trap 'rm -rf "$TMP_OUT"' EXIT

mkdir -p "$TMP_OUT/aos" "$TMP_OUT/soa"
"$BIN" emit-host-c "$DIR/async_dma_ring.spec.ermn" "$DIR/layout_aos.sched.ermn" "$TMP_OUT/aos/generated_ring.h"
"$BIN" emit-host-c "$DIR/async_dma_ring.spec.ermn" "$DIR/layout_soa.sched.ermn" "$TMP_OUT/soa/generated_ring.h"

LD_FLAG=()
if command -v mold >/dev/null 2>&1; then
  LD_FLAG=(-fuse-ld=mold)
fi

clang -std=c11 -O3 -march=native -Wall -Wextra -Werror "${LD_FLAG[@]}" -pthread \
  -I"$TMP_OUT/aos" "$DIR/verify_and_bench.c" -o "$TMP_OUT/bench_aos"
clang -std=c11 -O3 -march=native -Wall -Wextra -Werror "${LD_FLAG[@]}" -pthread \
  -I"$TMP_OUT/soa" "$DIR/verify_and_bench.c" -o "$TMP_OUT/bench_soa"

"$TMP_OUT/bench_aos"
"$TMP_OUT/bench_soa"

clang -std=c11 -O3 -march=native -Wall -Wextra -Werror "${LD_FLAG[@]}" \
  "$DIR/verify_rhifill_limits.c" -o "$TMP_OUT/verify_limits"
"$TMP_OUT/verify_limits"
