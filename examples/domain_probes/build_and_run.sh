#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
ERMINEA="$ROOT/target/release/erminea"

echo "=== [1/4] Canonical S-exp Lowering Check (RFC Surface Syntax) ==="
"$ERMINEA" canon-sexp "$DIR/wire_codec_writer.spec.ermn" | head -c 260
echo "..."

echo ""
echo "=== [2/4] Bitwuzla Formal Verification of Domain Probes ==="
"$ERMINEA" prove-host "$DIR/byte_slice_parser.spec.ermn" "$DIR/byte_slice_parser.sched.ermn"
"$ERMINEA" prove-host "$DIR/wire_codec_writer.spec.ermn" "$DIR/wire_codec_writer.sched.ermn"
"$ERMINEA" prove-host "$DIR/dsp_mod_graph.spec.ermn"

echo ""
echo "=== [3/4] Negative Compile-Time Bug Rejection Checks ==="
TMP_BAD="$(mktemp -d)"
trap 'rm -rf "$TMP_BAD"' EXIT

# 1. Plant 32-bit `pos + 4 + pay_len` wraparound bug in TLV parser
sed 's/pay_len > rem_after/pos + 4 + pay_len > pkt_len/' \
  "$DIR/byte_slice_parser.spec.ermn" > "$TMP_BAD/bad_wrap.spec.ermn"
if "$ERMINEA" prove-host "$TMP_BAD/bad_wrap.spec.ermn" >"$TMP_BAD/wrap.out" 2>&1; then
  echo "ERROR: expected wraparound bug to be rejected!"
  exit 1
fi
echo "  [CAUGHT 32-BIT WRAPAROUND]     $(grep 'FAILED' "$TMP_BAD/wrap.out" | head -n 1)"

# 2. Plant overlapping wire serializer field offset bug (`body_len` written at offset 6 clobbering `seq` bytes 6..8!)
sed 's/(write_u32_le out 8 body_len)/(write_u32_le out 6 body_len)/' \
  "$DIR/wire_codec_writer.spec.ermn" > "$TMP_BAD/bad_overlap.spec.ermn"
if "$ERMINEA" prove-host "$TMP_BAD/bad_overlap.spec.ermn" >"$TMP_BAD/overlap.out" 2>&1; then
  echo "ERROR: expected overlapping serializer field clobber bug to be rejected!"
  exit 1
fi
echo "  [CAUGHT SERIALIZER CLOBBER]    $(grep 'FAILED' "$TMP_BAD/overlap.out" | head -n 1)"

# 3. Plant off-by-one dangling foreign-key `voice_id <= 128` (cap is 128) in DSP ModGraph
sed 's/voice_id < 128/voice_id <= 128/' \
  "$DIR/dsp_mod_graph.spec.ermn" > "$TMP_BAD/bad_fk.spec.ermn"
if "$ERMINEA" prove-host "$TMP_BAD/bad_fk.spec.ermn" >"$TMP_BAD/fk.out" 2>&1; then
  echo "ERROR: expected dangling FK bug to be rejected!"
  exit 1
fi
echo "  [CAUGHT DANGLING FK WRITE]     $(grep 'FAILED' "$TMP_BAD/fk.out" | head -n 1)"

echo ""
echo "=== [4/4] Silicon Layout Autotuning & Benchmark Execution ==="
"$ERMINEA" emit-host-c \
  "$DIR/byte_slice_parser.spec.ermn" \
  "$DIR/byte_slice_parser.sched.ermn" \
  "$TMP_BAD/gen_byte_slice_parser.h"

"$ERMINEA" emit-host-c \
  "$DIR/wire_codec_writer.spec.ermn" \
  "$DIR/wire_codec_writer.sched.ermn" \
  "$TMP_BAD/gen_wire_codec_writer.h"

"$ERMINEA" autotune-host \
  "$DIR/dsp_mod_graph.spec.ermn" \
  --trials 7 \
  --out "$DIR/dsp_mod_graph.sched.ermn" \
  --header-out "$TMP_BAD/gen_dsp_mod_graph.h" \
  --build-cmd "clang -std=c11 -O2 -march=native -DNDEBUG -Wall -Wextra -Werror -I$TMP_BAD $DIR/verify_and_bench_domains.c -lm -o $TMP_BAD/bench_domains" \
  --bench-cmd "$TMP_BAD/bench_domains" \
  --metric dsp_block_ns

echo ""
echo "=== Winning Layout Full Output ==="
clang -std=c11 -O2 -march=native -DNDEBUG -Wall -Wextra -Werror \
  -I"$TMP_BAD" "$DIR/verify_and_bench_domains.c" -lm -o "$TMP_BAD/bench_domains"
"$TMP_BAD/bench_domains"
