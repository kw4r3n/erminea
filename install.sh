#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${PREFIX:-$HOME/.local}/bin"

echo "[1/3] Building Erminea release binary (100% Rust std, zero external crates)..."
cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml"

BIN_SRC="$REPO_ROOT/target/release/erminea"
if [[ ! -x "$BIN_SRC" ]]; then
    echo "error: release binary not found at $BIN_SRC" >&2
    exit 1
fi

echo "[2/3] Linking $INSTALL_DIR/erminea -> $BIN_SRC"
mkdir -p "$INSTALL_DIR"
ln -sfn "$BIN_SRC" "$INSTALL_DIR/erminea"

echo "[3/3] Verifying installation..."
"$INSTALL_DIR/erminea" doctor || echo "warning: erminea doctor reported missing optional tools" >&2
echo "[INSTALLED] $INSTALL_DIR/erminea -> $BIN_SRC"
