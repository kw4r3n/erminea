#!/usr/bin/env bash
set -euo pipefail

# Build & run the sub-200ms C11 + SDL3 (PipeWire 48kHz + Wayland) real-time PolySynth demo.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${ERMINEA_DEMO_DIR:-/tmp/erminea_realtime_demo}"
ERMINEA_BIN="${REPO_ROOT}/target/release/erminea"

if [[ ! -x "${ERMINEA_BIN}" ]]; then
  echo "==> Building erminea (--release)..."
  (cd "${REPO_ROOT}" && cargo build --release)
fi

mkdir -p "${OUT_DIR}"

if [[ ! -f "${OUT_DIR}/poly_synth_bundle.h" ]]; then
  echo "==> Emitting verified poly_synth C11 bundle into ${OUT_DIR}..."
  "${ERMINEA_BIN}" emit-bundle \
    "${REPO_ROOT}/examples/poly_synth/synth.spec.sexp" \
    --out-dir "${OUT_DIR}" >/dev/null
fi

cp "${SCRIPT_DIR}/sdl3_poly_synth.c" "${OUT_DIR}/sdl3_poly_synth.c"

LD_FLAG=()
if command -v mold >/dev/null 2>&1; then
  LD_FLAG=(-fuse-ld=mold)
fi

T0="$(date +%s%N)"
clang -std=c11 -O1 -march=native -Wall -Wextra "${LD_FLAG[@]}" \
  -I"${OUT_DIR}" \
  "${OUT_DIR}/sdl3_poly_synth.c" \
  "${OUT_DIR}/poly_synth_cpu.o" \
  -lSDL3 -ldl -lm \
  -o "${OUT_DIR}/sdl3_poly_synth"
T1="$(date +%s%N)"
ELAPSED_MS="$(awk "BEGIN { printf \"%.1f\", (${T1} - ${T0}) / 1000000.0 }")"

echo "==> Built ${OUT_DIR}/sdl3_poly_synth in ${ELAPSED_MS} ms (clang -O1 -march=native + mold + libSDL3)"
exec "${OUT_DIR}/sdl3_poly_synth" "$@"
