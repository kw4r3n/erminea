#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$ROOT/examples/erminea_kv"
BIN="$ROOT/target/release/erminea"

echo "=== System ==="
uptime
echo "nproc=$(nproc)"

echo ""
echo "=== [1/4] Format, Check (--forbid-assumed), and Sync Check ==="
"$BIN" fmt --check "$DIR/spec/"*.ermn "$DIR/erminea.ermn"
"$BIN" check "$DIR" --forbid-assumed --fmt-check
"$BIN" sync --check "$DIR"

echo ""
echo "=== [2/4] C11 ASan + UBSan (-Wall -Wextra -Werror -Wpedantic) ==="
clang -std=c11 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined -I"$DIR" \
  "$DIR/verify_and_bench_kv.c" -o /tmp/verify_erminea_kv_c11
/tmp/verify_erminea_kv_c11

echo ""
echo "=== [3/4] C++17 ASan + UBSan + enum (full verify_and_bench_kv.c, -Wall -Wextra -Werror) ==="
clang++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined,enum -I"$DIR" -x c++ \
  "$DIR/verify_and_bench_kv.c" -o /tmp/verify_erminea_kv_cpp17
/tmp/verify_erminea_kv_cpp17
rm -f /tmp/verify_erminea_kv_cpp17

echo ""
echo "=== [4/4] Benchmark (-O3 -march=native -DNDEBUG, 7 trials) ==="
clang -std=c11 -O3 -march=native -DNDEBUG -DKV_BENCH_ENABLE -Wall -Wextra -Werror -I"$DIR" \
  "$DIR/verify_and_bench_kv.c" -o /tmp/bench_erminea_kv
/tmp/bench_erminea_kv

rm -f /tmp/verify_erminea_kv_c11 /tmp/verify_erminea_kv_cpp17 /tmp/bench_erminea_kv
