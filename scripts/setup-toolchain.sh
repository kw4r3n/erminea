#!/usr/bin/env bash
set -euo pipefail

# Erminea Phase 1-2 Toolchain Bootstrap for Arch Linux / CachyOS (x86_64)
# - Avoids 40+ min AUR LLVM/Sphinx source builds:
#   1) Bitwuzla 0.11.1: installs upstream static Linux x86_64 binary to ~/.local/bin/bitwuzla (SHA-256 verified)
#   2) MLIR (mlir-opt / mlir-translate): uses existing PATH binary, or installs official Arch [extra] `rocm-llvm-tools`
#      (/opt/rocm/lib/llvm/bin/mlir-{opt,translate}) and symlinks into ~/.local/bin.

LOCAL_BIN="${HOME}/.local/bin"
mkdir -p "${LOCAL_BIN}"

BITWUZLA_VER="0.11.1"
BITWUZLA_URL="https://github.com/bitwuzla/bitwuzla/releases/download/${BITWUZLA_VER}/Bitwuzla-Linux-x86_64-static.zip"
BITWUZLA_SHA256="d826fd0ea337f30f988657b44ce3e4867fc81f093f54c8b92178093fad3b4cbb"

echo "==> [1/2] Checking Bitwuzla..."
if command -v bitwuzla >/dev/null 2>&1; then
  echo "    Found bitwuzla: $(command -v bitwuzla) ($(bitwuzla --version))"
elif [[ -x "${LOCAL_BIN}/bitwuzla" ]]; then
  echo "    Found bitwuzla: ${LOCAL_BIN}/bitwuzla ($("${LOCAL_BIN}/bitwuzla" --version))"
else
  echo "    Downloading Bitwuzla ${BITWUZLA_VER} static x86_64 release..."
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
  curl -fL --retry 3 -o "${TMP_DIR}/bitwuzla.zip" "${BITWUZLA_URL}"
  echo "${BITWUZLA_SHA256}  ${TMP_DIR}/bitwuzla.zip" | sha256sum -c -
  unzip -q "${TMP_DIR}/bitwuzla.zip" -d "${TMP_DIR}"
  install -m 0755 "${TMP_DIR}/Bitwuzla-Linux-x86_64-static/bin/bitwuzla" "${LOCAL_BIN}/bitwuzla"
  echo "    Installed ${LOCAL_BIN}/bitwuzla ($("${LOCAL_BIN}/bitwuzla" --version))"
fi

echo "==> [2/2] Checking MLIR (mlir-opt & mlir-translate)..."
find_mlir_tool() {
  local tool="$1"
  if command -v "${tool}" >/dev/null 2>&1; then
    command -v "${tool}"
    return 0
  fi
  if [[ -x "${LOCAL_BIN}/${tool}" ]]; then
    echo "${LOCAL_BIN}/${tool}"
    return 0
  fi
  if [[ -x "/opt/rocm/lib/llvm/bin/${tool}" ]]; then
    echo "/opt/rocm/lib/llvm/bin/${tool}"
    return 0
  fi
  return 1
}

if MLIR_OPT_BIN="$(find_mlir_tool mlir-opt)" && MLIR_TR_BIN="$(find_mlir_tool mlir-translate)"; then
  echo "    Found mlir-opt:       ${MLIR_OPT_BIN}"
  echo "    Found mlir-translate: ${MLIR_TR_BIN}"
else
  if command -v pacman >/dev/null 2>&1; then
    echo "    Installing official prebuilt MLIR tools via pacman (extra/rocm-llvm-tools + clang + vulkan-tools)..."
    sudo pacman -S --needed rocm-llvm-tools clang vulkan-icd-loader vulkan-tools
    ln -sf /opt/rocm/lib/llvm/bin/mlir-opt "${LOCAL_BIN}/mlir-opt"
    ln -sf /opt/rocm/lib/llvm/bin/mlir-translate "${LOCAL_BIN}/mlir-translate"
    echo "    Linked mlir-opt and mlir-translate into ${LOCAL_BIN}/"
  else
    echo "    ERROR: mlir-opt / mlir-translate not found and pacman unavailable." >&2
    exit 1
  fi
fi

echo "==> Done! Ensure ${LOCAL_BIN} is on your PATH."
