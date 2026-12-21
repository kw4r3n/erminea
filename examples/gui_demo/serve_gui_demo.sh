#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${ERMINEA_GUI_DEMO_DIR:-/tmp/erminea_zero_readback_gui_demo}"
PORT="${1:-8081}"

if [[ ! -x "${REPO_ROOT}/target/release/erminea" ]]; then
  (cd "${REPO_ROOT}" && cargo build --release)
fi

mkdir -p "${OUT_DIR}"
"${REPO_ROOT}/target/release/erminea" emit-bundle \
  "${REPO_ROOT}/examples/box_layout/flex_layout.spec.sexp" \
  --out-dir "${OUT_DIR}" >/dev/null
cp "${SCRIPT_DIR}/browser_flexbox_gui.html" "${OUT_DIR}/index.html"

echo "==> Serving Erminea Zero-Readback WebGPU FlexBox GUI (up to 65,536 cards) at http://127.0.0.1:${PORT}/"
exec python3 - "${PORT}" "${OUT_DIR}" <<'PY'
import http.server
import socketserver
import sys

port = int(sys.argv[1])
root = sys.argv[2]

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=root, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

class Server(socketserver.TCPServer):
    allow_reuse_address = True

with Server(("127.0.0.1", port), Handler) as httpd:
    httpd.serve_forever()
PY
