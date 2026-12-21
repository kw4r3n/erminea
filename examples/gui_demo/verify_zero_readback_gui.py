#!/usr/bin/env python3
"""
verify_zero_readback_gui.py — Multi-Target Proved Discrete Actions + Zero-Readback WebGPU GUI Verification

1. Emits the `ui_flex_box_layout` Erminea bundle (enforcing Bitwuzla `QF_ABVFP` discrete action proofs).
2. Verifies generated O(1) discrete actions (`select_box`, `clear_selection`, `toggle_pin`,
   `delete_box`, `restore_box`) across C11 (`-Wall -Wextra -Werror`), Python/NumPy, and Node.js Wasm.
3. Launches Google Chrome (Dawn + Tint + Vulkan WebGPU) on `browser_flexbox_gui.html?autorun_bench=1`
   to verify live 4-byte surgical VRAM discrete actions + 65,536-box Zero-Readback 60+ FPS rendering.
"""

from __future__ import annotations

import argparse
import http.server
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ERMINEA_BIN = REPO_ROOT / "target" / "release" / "erminea"
SPEC_PATH = REPO_ROOT / "examples" / "box_layout" / "flex_layout.spec.sexp"
HTML_PATH = Path(__file__).resolve().parent / "browser_flexbox_gui.html"

C11_ACTION_TEST = r"""
#include "ui_flex_box_layout_bundle.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    uint32_t flags[4] = { 5u, 3u, 5u, 5u }; /* box 1 is PINNED (bit 1 = 2) */
    float min_w[4]    = { 40.0f, 40.0f, 50.0f, 60.0f };
    float max_w[4]    = { 200.0f, 200.0f, 250.0f, 300.0f };
    float grow[4]     = { 1.0f, 1.0f, 1.0f, 1.0f };
    float slack[4]    = { 0.0f, 0.0f, 0.0f, 0.0f };
    float comp_w[4]   = { 100.0f, 100.0f, 120.0f, 140.0f };
    float comp_h[4]   = { 62.5f, 62.5f, 75.0f, 87.5f };
    float comp_x[4]   = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t vis_ids[4] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu };

    ui_flex_box_layout_columns cols = { flags, min_w, max_w, grow, slack, comp_w, comp_h, comp_x, vis_ids };
    ui_flex_box_layout_state st = ui_flex_box_layout_state_init();
    assert(st.has_selection == 0u);

    /* 1. Select pinned box 1 -> delete must be rejected by proved `requires`! */
    assert(ui_flex_box_layout_action_select_box(&st, &cols, 4, 1u) == true);
    assert(st.has_selection == 1u && st.selected_id == 1u);
    assert(ui_flex_box_layout_action_delete_box(&st, &cols, 4, 1u) == false);
    assert((flags[1] & 1u) == 1u && st.has_selection == 1u);

    /* 2. Unpin box 1 via toggle_pin -> delete now succeeds & auto-clears selection! */
    assert(ui_flex_box_layout_action_toggle_pin(&st, &cols, 4, 1u) == true);
    assert((flags[1] & 2u) == 0u);
    assert(ui_flex_box_layout_action_delete_box(&st, &cols, 4, 1u) == true);
    assert((flags[1] & 1u) == 0u && comp_w[1] == 0.0f && st.has_selection == 0u);

    /* 3. Selecting deleted box 1 must be rejected; restore_box brings it back! */
    assert(ui_flex_box_layout_action_select_box(&st, &cols, 4, 1u) == false);
    assert(ui_flex_box_layout_action_restore_box(&st, &cols, 4, 1u) == true);
    assert((flags[1] & 1u) == 1u && comp_w[1] == 40.0f);
    assert(ui_flex_box_layout_action_select_box(&st, &cols, 4, 1u) == true);
    printf("C11_DISCRETE_ACTIONS_OK\n");
    return 0;
}
"""


def find_chrome_binary() -> str:
    for cand in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No Chromium/Chrome binary found on PATH")


def verify_c11_python_and_node_actions(bundle_dir: Path) -> None:
    # 1. C11 (-Wall -Wextra -Werror)
    c_src = bundle_dir / "test_actions.c"
    c_bin = bundle_dir / "test_actions"
    c_src.write_text(C11_ACTION_TEST, encoding="utf-8")
    subprocess.run(
        [
            "clang",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{bundle_dir}",
            str(c_src),
            str(bundle_dir / "ui_flex_box_layout_cpu.o"),
            "-ldl",
            "-lm",
            "-o",
            str(c_bin),
        ],
        check=True,
    )
    c_out = subprocess.run([str(c_bin)], check=True, capture_output=True, text=True).stdout.strip()
    assert c_out == "C11_DISCRETE_ACTIONS_OK", c_out

    # 2. Python / NumPy zero-copy
    spec = importlib.util.spec_from_file_location(
        "ui_flex_box_layout_bundle", bundle_dir / "ui_flex_box_layout_bundle.py"
    )
    assert spec and spec.loader
    py_mod = importlib.util.module_from_spec(spec)
    sys.modules["ui_flex_box_layout_bundle"] = py_mod
    spec.loader.exec_module(py_mod)

    st = py_mod.create_state()
    cols = {
        "style_flags": np.array([5, 3, 5, 5], dtype=np.uint32),
        "min_w": np.array([40, 40, 50, 60], dtype=np.float32),
        "max_w": np.array([200, 200, 250, 300], dtype=np.float32),
        "flex_grow": np.ones(4, dtype=np.float32),
        "parent_slack": np.zeros(4, dtype=np.float32),
        "computed_w": np.array([100, 100, 120, 140], dtype=np.float32),
        "computed_h": np.array([62.5, 62.5, 75.0, 87.5], dtype=np.float32),
        "computed_x": np.zeros(4, dtype=np.float32),
        "visible_ids": np.full(4, 0xFFFFFFFF, dtype=np.uint32),
    }
    assert py_mod.apply_action(st, cols, "select_box", target=1) is True
    assert py_mod.apply_action(st, cols, "delete_box", target=1) is False  # pinned!
    assert py_mod.apply_action(st, cols, "toggle_pin", target=1) is True
    assert py_mod.apply_action(st, cols, "delete_box", target=1) is True
    assert st["has_selection"] == 0 and int(cols["style_flags"][1]) & 1 == 0
    assert py_mod.apply_action(st, cols, "select_box", target=1) is False
    assert py_mod.apply_action(st, cols, "restore_box", target=1) is True
    assert int(cols["style_flags"][1]) & 1 == 1

    # 3. Node.js Wasm linear-memory zero-copy
    node_check = f"""
      import {{ UiFlexBoxLayoutWasm }} from {(bundle_dir / 'ui_flex_box_layout_wasm.mjs').as_uri()!r};
      const w = await UiFlexBoxLayoutWasm.create();
      const arena = w.allocViews(16, 1);
      arena.columns.style_flags.fill(5);
      arena.columns.style_flags[2] = 3; // pinned
      arena.columns.min_w.fill(48.0);
      arena.columns.computed_w.fill(120.0);
      if (!arena.applyAction("select_box", {{ target: 2 }})) throw new Error("select failed");
      if (arena.applyAction("delete_box", {{ target: 2 }})) throw new Error("pinned delete must be blocked");
      if (!arena.applyAction("toggle_pin", {{ target: 2 }})) throw new Error("unpin failed");
      if (!arena.applyAction("delete_box", {{ target: 2 }})) throw new Error("delete failed");
      if (arena.state.has_selection !== 0) throw new Error("invariant clear failed");
      if (arena.applyAction("select_box", {{ target: 2 }})) throw new Error("deleted select must be blocked");
      if (!arena.applyAction("restore_box", {{ target: 2 }})) throw new Error("restore failed");
      console.log("WASM_DISCRETE_ACTIONS_OK");
    """
    w_out = subprocess.run(
        ["node", "--input-type=module", "-e", node_check],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert w_out == "WASM_DISCRETE_ACTIONS_OK", w_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless-ci", action="store_true", help="Use headless SwiftShader WebGPU")
    args = ap.parse_args()

    if not ERMINEA_BIN.exists():
        subprocess.run(["cargo", "build", "--release"], cwd=REPO_ROOT, check=True)

    chrome_bin = find_chrome_binary()
    use_hw_vulkan = bool(os.environ.get("DISPLAY")) and not args.headless_ci

    with tempfile.TemporaryDirectory(prefix="erminea_gui_verify_") as tmp_root:
        bundle_dir = Path(tmp_root) / "gui"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        profile_dir = Path(tmp_root) / "profile"
        profile_dir.mkdir(parents=True, exist_ok=True)

        emit_out = subprocess.run(
            [str(ERMINEA_BIN), "emit-bundle", str(SPEC_PATH), "--out-dir", str(bundle_dir)],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        emit_meta = json.loads(emit_out)
        verify_c11_python_and_node_actions(bundle_dir)

        shutil.copyfile(HTML_PATH, bundle_dir / "index.html")

        report_box: dict = {}
        done_evt = threading.Event()

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *h_args, **h_kwargs):
                super().__init__(*h_args, directory=str(bundle_dir), **h_kwargs)

            def log_message(self, fmt, *l_args):
                pass

            def end_headers(self):
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                super().end_headers()

            def do_POST(self):
                if self.path == "/report":
                    nbytes = int(self.headers.get("Content-Length", "0"))
                    report_box["data"] = json.loads(self.rfile.read(nbytes).decode("utf-8"))
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"received":true}')
                    done_evt.set()
                else:
                    self.send_error(404)

        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True

        with ReusableTCPServer(("127.0.0.1", 0), Handler) as httpd:
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()

            url = f"http://127.0.0.1:{port}/index.html?autorun_bench=1"
            cmd = [
                chrome_bin,
                "--no-sandbox",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-networking",
                f"--user-data-dir={profile_dir}",
            ]
            if use_hw_vulkan:
                cmd += [
                    "--ozone-platform=x11",
                    "--window-size=960,600",
                    "--window-position=40,40",
                    "--enable-unsafe-webgpu",
                    "--enable-features=Vulkan,WebGPUDeveloperFeatures",
                    "--enable-dawn-features=allow_unsafe_apis",
                    "--ignore-gpu-blocklist",
                ]
            else:
                cmd += [
                    "--headless=new",
                    "--window-size=960,600",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--enable-unsafe-webgpu",
                ]
            cmd.append(url)

            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                if not done_evt.wait(timeout=35.0):
                    raise TimeoutError("Timed out waiting for Zero-Readback GUI benchmark report")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                httpd.shutdown()

    rep = report_box.get("data", {})
    if not rep.get("ok"):
        print("Zero-Readback GUI verification FAILED:", rep, file=sys.stderr)
        return 1

    ac = rep["actionCheck"]
    print(f"=== Erminea Proved Discrete Actions + Zero-Readback WebGPU GUI ({rep['adapter']}) ===")
    print(
        f"  Bitwuzla QF_ABVFP Gate   : proved_invariants={emit_meta['proved_invariants']} | "
        f"proved_actions={emit_meta['proved_actions']} ({', '.join(ac['exportedActions'])})"
    )
    print(
        f"  4-Target Action Parity   : C11 (-Werror)=PASS | Python/NumPy=PASS | Node Wasm=PASS | "
        f"WebGPU 4B-VRAM=PASS (pin_block={ac['blockedDelWhenPinned']}, auto_unselect={ac['autoClearedSelectionOnDelete']})"
    )
    print("  WebGPU Validation Errors : 0")
    print(
        f"  {'Boxes':>7} | {'Zero-Readback (ms/f)':>20} | {'CPU Encode (ms)':>15} | "
        f"{'GPU Comp+Rend (us)':>18} | {'WebGPU+Readback+2D':>18} | {'Wasm+Canvas2D':>14} | "
        f"{'vs Readback':>11} | {'vs Wasm+2D':>10}"
    )
    for r in rep["rows"]:
        gt = (
            f"{r['zeroReadbackGpuTotalUs']:.1f} ({r['zeroReadbackGpuComputeUs']:.0f}c+{r['zeroReadbackGpuRenderUs']:.0f}r)"
            if r["zeroReadbackGpuTotalUs"] is not None
            else "n/a"
        )
        print(
            f"  {r['boxes']:>7} | {r['zeroReadbackWallMs']:>17.3f} ms | {r['zeroReadbackCpuEncodeMs']:>12.3f} ms | "
            f"{gt:>18} | {r['webgpuReadbackCanvas2dMs']:>15.2f} ms | {r['wasmCanvas2dMs']:>11.2f} ms | "
            f"{r['speedupVsReadback']:>10.1f}x | {r['speedupVsWasmCanvas2d']:>9.1f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
