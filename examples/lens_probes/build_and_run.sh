#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
ERMINEA="$ROOT/target/release/erminea"

echo "=== System ==="
uptime
echo "nproc=$(nproc)"

echo ""
echo "=== [1/4] Format, Check, and Sync ==="
"$ERMINEA" check "$DIR" --fmt-check
"$ERMINEA" sync "$DIR" --check

echo ""
echo "=== [2/4] ASan + UBSan Verification (C11 -Wpedantic -Werror) ==="
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
clang -std=c11 -O1 -g -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined \
  -I"$DIR/generated" "$DIR/verify_and_bench_lenses.c" -lm -o "$TMP/verify_san"
"$TMP/verify_san"

echo ""
echo "=== [3/4] Tuned Head-to-Head Benchmark (-O3 -march=native -DNDEBUG, 7 interleaved trials) ==="
clang -std=c11 -O3 -march=native -DNDEBUG -Wall -Wextra -Werror -Wpedantic -DLENS_BENCH_ENABLE \
  -I"$DIR/generated" "$DIR/verify_and_bench_lenses.c" -lm -o "$TMP/bench_opt"
"$TMP/bench_opt"

echo ""
echo "=== [4/4] Compiled Function Size & Branch Count (Limiter Inspection) ==="
python3 - "$TMP/bench_opt" <<'PY'
import subprocess, sys, re
out = subprocess.check_output(["objdump", "-d", sys.argv[1]], text=True)
for fn in ["bench_lens_emit", "bench_hand_emit", "bench_lens_parse", "bench_hand_parse"]:
    m = re.search(rf"^[0-9a-f]+ <{fn}>:\n(.*?)(?=\n[0-9a-f]+ <|\Z)", out, re.S | re.M)
    if not m:
        print(f"  {fn}: not found")
        continue
    lines = [l for l in m.group(1).splitlines() if l.strip()]
    branches = sum(1 for l in lines if re.search(r"\t(j[a-z]+|call)\b", l))
    print(f"  {fn:<20} insns={len(lines):<4} branches_or_calls={branches}")
PY
