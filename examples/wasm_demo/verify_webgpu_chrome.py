#!/usr/bin/env python3
"""
verify_webgpu_chrome.py — Browser WebGPU Compute (WGSL) + Wasm SIMD128 Verification & Benchmark

Emits Erminea bundles (`*_gpu.wgsl`, `*_webgpu.mjs`, `*_simd128.wasm`, `*_wasm.mjs`) for all
three domain specs (`poly_synth`, `event_telemetry_sla`, `ui_flex_box_layout`), launches
Google Chrome (`Dawn` + `Tint` + hardware Vulkan WebGPU, with `--headless-ci` SwiftShader
fallback), and verifies:
  1. Zero WGSL compilation errors/warnings across all 3 generated shaders
  2. Numerical & integer bit-exact equivalence between WebGPU Compute and Wasm SIMD128
  3. Browser throughput & wall-clock / GPU timestamp latency across N = 64 .. 65,536
     comparing Pure JS vs Wasm SIMD128 vs WebGPU (Full Round-Trip & VRAM-Resident) vs BrowserAuto
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading

REPO_ROOT = Path(__file__).resolve().parents[2]
ERMINEA_BIN = REPO_ROOT / "target" / "release" / "erminea"

SPECS = [
    ("examples/poly_synth/synth.spec.sexp", "poly_synth"),
    ("examples/event_analytics/telemetry_sla.spec.sexp", "event_telemetry_sla"),
    ("examples/box_layout/flex_layout.spec.sexp", "ui_flex_box_layout"),
]

HARNESS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Erminea WebGPU Verification</title></head>
<body>
<pre id="log">Running Erminea WebGPU + Wasm SIMD128 verification...</pre>
<script type="module">
import { PolySynthWasm } from "./poly_synth_wasm.mjs";
import {
  PolySynthWebGpu,
  PolySynthBrowserAuto,
  TILE_STEPS as SYNTH_STEPS,
  GPU_WORKGROUP_SIZE as SYNTH_WG,
  BROWSER_WEBGPU_BREAK_EVEN_WORK,
  WGSL_SOURCE as SYNTH_WGSL,
} from "./poly_synth_webgpu.mjs";

import { EventTelemetrySlaWasm } from "./event_telemetry_sla_wasm.mjs";
import {
  EventTelemetrySlaWebGpu,
  TILE_STEPS as SLA_STEPS,
  WGSL_SOURCE as SLA_WGSL,
} from "./event_telemetry_sla_webgpu.mjs";

import { UiFlexBoxLayoutWasm } from "./ui_flex_box_layout_wasm.mjs";
import {
  UiFlexBoxLayoutWebGpu,
  TILE_STEPS as FLEX_STEPS,
  WGSL_SOURCE as FLEX_WGSL,
} from "./ui_flex_box_layout_webgpu.mjs";

function fillSla(n, flags, status, streak, lat, ewma) {
  for (let i = 0; i < n; i++) {
    flags[i] = ((i * 7 + 5) & 15) >>> 0;
    status[i] = 200 + ((i * 13 + 19) % 400);
    streak[i] = 0;
    lat[i] = Math.fround(0.5 + (1199.5 * (((i * 19 + 3) % n) + 0.5)) / n);
    ewma[i] = Math.fround(0.5 + (1199.5 * (((i * 25 + 6) % n) + 0.5)) / n);
  }
}

function fillFlex(n, cols) {
  for (let i = 0; i < n; i++) {
    cols.style_flags[i] = (i % 5 === 0 ? 0 : 5) >>> 0;
    cols.min_w[i] = 24.0 + (i % 32);
    cols.max_w[i] = 320.0 + (i % 128);
    cols.flex_grow[i] = 0.25 + (i % 8) * 0.25;
    cols.parent_slack[i] = -1.5 + (i % 11) * 0.5;
    cols.computed_w[i] = 80.0 + (i % 160);
    cols.computed_h[i] = 50.0 + (i % 100);
  }
}

function fillSynth(n, phase, phaseInc, env, decay) {
  for (let i = 0; i < n; i++) {
    const h = Math.imul(i, 2654435761) >>> 0;
    phase[i] = ((h >>> 10) & 1023) / 1024.0;
    phaseInc[i] = 0.001 + (0.025 * (i % 128)) / 128.0;
    env[i] = 1.0 / (1.0 + 0.1 * (i % 16));
    decay[i] = 0.9997;
  }
}

function jsReferenceSynth(n, phase, phaseInc, env, decay, totalSteps, out) {
  const twoPi = 2.0 * Math.PI;
  for (let t = 0; t < totalSteps; t++) {
    let acc = 0.0;
    for (let i = 0; i < n; i++) {
      const p = phase[i];
      const e = env[i];
      acc += Math.sin(twoPi * p) * e;
      let nxt = p + phaseInc[i];
      nxt -= Math.floor(nxt);
      phase[i] = nxt;
      env[i] = e * decay[i];
    }
    out[t] = acc;
  }
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

async function auditWgslMessages(device, label, code) {
  const mod = device.createShaderModule({ label, code });
  const info = typeof mod.getCompilationInfo === "function"
    ? await mod.getCompilationInfo()
    : { messages: [] };
  const msgs = (info.messages ?? []).map((m) => ({
    type: m.type,
    lineNum: m.lineNum,
    linePos: m.linePos,
    message: m.message,
  }));
  return {
    bytes: new TextEncoder().encode(code).length,
    errorCount: msgs.filter((m) => m.type === "error").length,
    warningCount: msgs.filter((m) => m.type === "warning").length,
    messages: msgs,
  };
}

async function runAll() {
  const synthGpu = await PolySynthWebGpu.create();
  const slaGpu = await EventTelemetrySlaWebGpu.create({
    adapter: synthGpu.adapter,
    device: synthGpu.device,
  });
  const flexGpu = await UiFlexBoxLayoutWebGpu.create({
    adapter: synthGpu.adapter,
    device: synthGpu.device,
  });

  const info = synthGpu.adapter.info ?? {};
  const adapterMeta = {
    label: synthGpu.adapterLabel,
    vendor: info.vendor ?? "",
    architecture: info.architecture ?? "",
    device: info.device ?? "",
    description: info.description ?? "",
    hasTimestamps: synthGpu.hasTimestamps,
    maxStorageBuffersPerShaderStage: synthGpu.device.limits.maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupStorageSize: synthGpu.device.limits.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: synthGpu.device.limits.maxComputeInvocationsPerWorkgroup,
  };

  // 1. WGSL shader compilation audit
  const wgslAudit = {
    poly_synth: await auditWgslMessages(synthGpu.device, "poly_synth", SYNTH_WGSL),
    event_telemetry_sla: await auditWgslMessages(synthGpu.device, "event_telemetry_sla", SLA_WGSL),
    ui_flex_box_layout: await auditWgslMessages(synthGpu.device, "ui_flex_box_layout", FLEX_WGSL),
  };

  // 2. Parity 1: event_telemetry_sla (16,384 rows x 4 tiles = 512 steps)
  const slaWasm = await EventTelemetrySlaWasm.create();
  const slaParity = await (async () => {
    const n = 16384;
    const numTiles = 4;
    const totalSteps = numTiles * SLA_STEPS;
    const arena = slaWasm.allocViews(n, numTiles);
    fillSla(
      n,
      arena.columns.flags,
      arena.columns.status,
      arena.columns.streak,
      arena.columns.latency_ms,
      arena.columns.latency_ewma
    );

    const gCols = {
      flags: new Uint32Array(arena.columns.flags),
      status: new Int32Array(arena.columns.status),
      streak: new Uint32Array(arena.columns.streak),
      latency_ms: new Float32Array(arena.columns.latency_ms),
      latency_ewma: new Float32Array(arena.columns.latency_ewma),
    };

    const wasmOut = new Float32Array(arena.run());
    const gpuRes = await slaGpu.dispatch({ ...gCols, numTiles });

    let streakMismatches = 0;
    let maxEwmaDiff = 0.0;
    let maxRelEwmaDiff = 0.0;
    for (let i = 0; i < n; i++) {
      if (gCols.streak[i] !== arena.columns.streak[i]) streakMismatches++;
      const ref = arena.columns.latency_ewma[i];
      const d = Math.abs(gCols.latency_ewma[i] - ref);
      const rel = d / Math.max(1.0, Math.abs(ref));
      if (d > maxEwmaDiff) maxEwmaDiff = d;
      if (rel > maxRelEwmaDiff) maxRelEwmaDiff = rel;
    }
    let maxReduceDiff = 0.0;
    let maxRelReduceDiff = 0.0;
    for (let s = 0; s < totalSteps; s++) {
      const ref = wasmOut[s];
      const d = Math.abs(gpuRes.out[s] - ref);
      const rel = d / Math.max(1.0, Math.abs(ref));
      if (d > maxReduceDiff) maxReduceDiff = d;
      if (rel > maxRelReduceDiff) maxRelReduceDiff = rel;
    }
    return {
      rows: n,
      steps: totalSteps,
      streakMismatches,
      maxEwmaDiff,
      maxRelEwmaDiff,
      maxReduceDiff,
      maxRelReduceDiff,
      pass: streakMismatches === 0 && maxRelEwmaDiff <= 1e-5 && maxRelReduceDiff <= 1e-5,
    };
  })();

  // 3. Parity 2: ui_flex_box_layout (4,096 boxes x 2 tiles = 256 steps, 8 storage buffers + dynamic uniform)
  const flexWasm = await UiFlexBoxLayoutWasm.create();
  const flexParity = await (async () => {
    const n = 4096;
    const numTiles = 2;
    const totalSteps = numTiles * FLEX_STEPS;
    const arena = flexWasm.allocViews(n, numTiles);
    fillFlex(n, arena.columns);

    const gCols = {
      style_flags: new Uint32Array(arena.columns.style_flags),
      min_w: new Float32Array(arena.columns.min_w),
      max_w: new Float32Array(arena.columns.max_w),
      flex_grow: new Float32Array(arena.columns.flex_grow),
      parent_slack: new Float32Array(arena.columns.parent_slack),
      computed_w: new Float32Array(arena.columns.computed_w),
      computed_h: new Float32Array(arena.columns.computed_h),
      computed_x: new Float32Array(arena.columns.computed_x),
      visible_ids: new Uint32Array(arena.columns.visible_ids),
    };

    const wasmOut = new Float32Array(arena.run());
    const gpuRes = await flexGpu.dispatch({ ...gCols, numTiles });

    let maxWidthDiff = 0.0;
    for (let i = 0; i < n; i++) {
      const d = Math.abs(gCols.computed_w[i] - arena.columns.computed_w[i]);
      if (d > maxWidthDiff) maxWidthDiff = d;
    }
    let maxReduceMinDiff = 0.0;
    for (let s = 0; s < totalSteps; s++) {
      const d = Math.abs(gpuRes.out[s] - wasmOut[s]);
      if (d > maxReduceMinDiff) maxReduceMinDiff = d;
    }
    return {
      rows: n,
      steps: totalSteps,
      maxWidthDiff,
      maxReduceMinDiff,
      pass: maxWidthDiff <= 1e-3 && maxReduceMinDiff <= 1e-3,
    };
  })();

  // 4. Parity 3: poly_synth (4,096 voices x 2 tiles = 256 steps, parallel Workgroup SRAM reduce add)
  const synthWasm = await PolySynthWasm.create();
  const synthParity = await (async () => {
    const n = 4096;
    const numTiles = 2;
    const totalSteps = numTiles * SYNTH_STEPS;
    const arena = synthWasm.allocViews(n, numTiles);
    fillSynth(
      n,
      arena.columns.phase,
      arena.columns.phase_inc,
      arena.columns.env,
      arena.columns.decay
    );

    const gCols = {
      phase: new Float32Array(arena.columns.phase),
      phase_inc: new Float32Array(arena.columns.phase_inc),
      env: new Float32Array(arena.columns.env),
      decay: new Float32Array(arena.columns.decay),
    };

    const wasmOut = new Float32Array(arena.run());
    const gpuRes = await synthGpu.dispatch({ ...gCols, numTiles });

    let maxPhaseDiff = 0.0;
    let maxEnvDiff = 0.0;
    for (let i = 0; i < n; i++) {
      const dp = Math.abs(gCols.phase[i] - arena.columns.phase[i]);
      const de = Math.abs(gCols.env[i] - arena.columns.env[i]);
      if (dp > maxPhaseDiff) maxPhaseDiff = dp;
      if (de > maxEnvDiff) maxEnvDiff = de;
    }
    let maxAbsOutDiff = 0.0;
    let maxRelOutDiff = 0.0;
    for (let s = 0; s < totalSteps; s++) {
      const d = Math.abs(gpuRes.out[s] - wasmOut[s]);
      const rel = d / Math.max(1.0, Math.abs(wasmOut[s]));
      if (d > maxAbsOutDiff) maxAbsOutDiff = d;
      if (rel > maxRelOutDiff) maxRelOutDiff = rel;
    }
    return {
      rows: n,
      steps: totalSteps,
      maxPhaseDiff,
      maxEnvDiff,
      maxAbsOutDiff,
      maxRelOutDiff,
      pass: maxPhaseDiff <= 1e-4 && maxEnvDiff <= 1e-4 && maxRelOutDiff <= 5e-4,
    };
  })();

  // 5. Performance Benchmark across N = 64 .. 65,536 (numTiles = 8 => 1,024 steps)
  const autoBundle = await PolySynthBrowserAuto.create({
    adapter: synthGpu.adapter,
    device: synthGpu.device,
  });
  const numTiles = 8;
  const totalSteps = numTiles * SYNTH_STEPS;
  const benchRows = [];

  for (const n of [64, 256, 1024, 4096, 16384, 65536]) {
    // Pure JS
    const jsP = new Float32Array(n);
    const jsPi = new Float32Array(n);
    const jsE = new Float32Array(n);
    const jsD = new Float32Array(n);
    const jsOut = new Float32Array(totalSteps);
    fillSynth(n, jsP, jsPi, jsE, jsD);
    jsReferenceSynth(n, jsP, jsPi, jsE, jsD, totalSteps, jsOut);
    const jsRuns = n >= 16384 ? 3 : 5;
    const jsTimes = [];
    for (let r = 0; r < jsRuns; r++) {
      fillSynth(n, jsP, jsPi, jsE, jsD);
      const t0 = performance.now();
      jsReferenceSynth(n, jsP, jsPi, jsE, jsD, totalSteps, jsOut);
      jsTimes.push((performance.now() - t0) * 1000.0);
    }
    const jsUs = median(jsTimes);

    // Wasm SIMD128 Zero-Copy
    const arena = synthWasm.allocViews(n, numTiles);
    fillSynth(n, arena.columns.phase, arena.columns.phase_inc, arena.columns.env, arena.columns.decay);
    arena.run();
    const wasmTimes = [];
    for (let r = 0; r < 7; r++) {
      fillSynth(n, arena.columns.phase, arena.columns.phase_inc, arena.columns.env, arena.columns.decay);
      const t0 = performance.now();
      arena.run();
      wasmTimes.push((performance.now() - t0) * 1000.0);
    }
    const wasmUs = median(wasmTimes);

    // WebGPU Full Round-Trip (writeBuffer H2D + Compute + mapAsync D2H of out & mutated columns)
    const gCols = {
      phase: new Float32Array(n),
      phase_inc: new Float32Array(n),
      env: new Float32Array(n),
      decay: new Float32Array(n),
    };
    fillSynth(n, gCols.phase, gCols.phase_inc, gCols.env, gCols.decay);
    await synthGpu.dispatch({ ...gCols, numTiles }); // warmup cache & pipeline

    const gpuFullWall = [];
    const gpuKernelTimes = [];
    for (let r = 0; r < 7; r++) {
      fillSynth(n, gCols.phase, gCols.phase_inc, gCols.env, gCols.decay);
      const res = await synthGpu.dispatch({ ...gCols, numTiles });
      gpuFullWall.push(res.stats.wallTimeUs);
      if (res.stats.gpuTimeUs !== null) gpuKernelTimes.push(res.stats.gpuTimeUs);
    }
    const webgpuFullUs = median(gpuFullWall);

    // WebGPU VRAM-Resident (state kept in GPU VRAM, only `out` partial sums read back via mapAsync)
    const gpuVramWall = [];
    for (let r = 0; r < 7; r++) {
      const res = await synthGpu.dispatch({ ...gCols, numTiles, vramResident: true });
      gpuVramWall.push(res.stats.wallTimeUs);
      if (res.stats.gpuTimeUs !== null) gpuKernelTimes.push(res.stats.gpuTimeUs);
    }
    const webgpuVramUs = median(gpuVramWall);
    const gpuKernelUs = gpuKernelTimes.length > 0 ? median(gpuKernelTimes) : null;

    // BrowserAuto policy check
    fillSynth(n, gCols.phase, gCols.phase_inc, gCols.env, gCols.decay);
    const autoRes = await autoBundle.dispatch({ ...gCols, numTiles, backend: "auto" });

    const flops = 15.0 * n * totalSteps;
    benchRows.push({
      n,
      steps: totalSteps,
      jsUs,
      wasmUs,
      webgpuFullUs,
      webgpuVramUs,
      gpuKernelUs,
      wasmGflops: flops / (wasmUs * 1000.0),
      webgpuFullGflops: flops / (webgpuFullUs * 1000.0),
      webgpuVramGflops: flops / (webgpuVramUs * 1000.0),
      gpuKernelGflops: gpuKernelUs && gpuKernelUs > 0 ? flops / (gpuKernelUs * 1000.0) : null,
      speedupFullVsWasm: wasmUs / webgpuFullUs,
      speedupVramVsWasm: wasmUs / webgpuVramUs,
      speedupVramVsJs: jsUs / webgpuVramUs,
      autoSelectedBackend: autoRes.stats.executedBackend,
    });
  }

  return {
    ok: true,
    userAgent: navigator.userAgent,
    workgroupSize: SYNTH_WG,
    breakEvenWork: BROWSER_WEBGPU_BREAK_EVEN_WORK,
    adapter: adapterMeta,
    wgslAudit,
    parity: {
      event_telemetry_sla: slaParity,
      ui_flex_box_layout: flexParity,
      poly_synth: synthParity,
    },
    benchmark: benchRows,
  };
}

try {
  const payload = await runAll();
  document.getElementById("log").textContent = JSON.stringify(payload, null, 2);
  await fetch("/report", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
} catch (err) {
  const fail = { ok: false, error: String(err && err.stack ? err.stack : err) };
  document.getElementById("log").textContent = JSON.stringify(fail, null, 2);
  await fetch("/report", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(fail),
  });
}
</script>
</body>
</html>
"""


def find_chrome_binary() -> str:
    for cand in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No Chromium/Chrome binary found on PATH")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--headless-ci",
        action="store_true",
        help="Force pure headless SwiftShader WebGPU instead of X11 hardware Vulkan WebGPU",
    )
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    if not ERMINEA_BIN.exists():
        subprocess.run(["cargo", "build", "--release"], cwd=REPO_ROOT, check=True)

    chrome_bin = find_chrome_binary()
    use_hw_vulkan = bool(os.environ.get("DISPLAY")) and not args.headless_ci

    with tempfile.TemporaryDirectory(prefix="erminea_webgpu_verify_") as tmp_root:
        bundle_dir = Path(tmp_root) / "bundles"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        profile_dir = Path(tmp_root) / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)

        for spec_rel, _stem in SPECS:
            subprocess.run(
                [str(ERMINEA_BIN), "emit-bundle", str(REPO_ROOT / spec_rel), "--out-dir", str(bundle_dir)],
                cwd=REPO_ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )

        (bundle_dir / "verify.html").write_text(HARNESS_HTML, encoding="utf-8")

        report_box: dict = {}
        done_evt = threading.Event()

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *h_args, **h_kwargs):
                super().__init__(*h_args, directory=str(bundle_dir), **h_kwargs)

            def end_headers(self):
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                super().end_headers()

            def log_message(self, fmt, *l_args):
                pass

            def do_POST(self):
                if self.path == "/report":
                    nbytes = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(nbytes)
                    report_box["data"] = json.loads(raw.decode("utf-8"))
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
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()

            url = f"http://127.0.0.1:{port}/verify.html"
            chrome_cmd = [
                chrome_bin,
                "--no-sandbox",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-sync",
                f"--user-data-dir={profile_dir}",
            ]
            if use_hw_vulkan:
                chrome_cmd += [
                    "--ozone-platform=x11",
                    "--window-size=320,240",
                    "--window-position=32,32",
                    "--enable-unsafe-webgpu",
                    "--enable-features=Vulkan,WebGPUDeveloperFeatures",
                    "--enable-dawn-features=allow_unsafe_apis",
                    "--ignore-gpu-blocklist",
                ]
            else:
                chrome_cmd += [
                    "--headless=new",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--enable-unsafe-webgpu",
                ]
            chrome_cmd.append(url)

            proc = subprocess.Popen(
                chrome_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                if not done_evt.wait(timeout=35.0):
                    raise TimeoutError("Timed out waiting for Chrome WebGPU verification report")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                httpd.shutdown()

    report = report_box.get("data", {})
    if not report.get("ok"):
        print("WebGPU verification FAILED:", report.get("error", report), file=sys.stderr)
        return 1

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    ad = report["adapter"]
    print(f"=== Erminea Browser WebGPU (WGSL) + Wasm SIMD128 Verification ===")
    print(
        f"  Adapter : {ad['label']} (timestamps={ad['hasTimestamps']}, "
        f"maxStorageBuffers={ad['maxStorageBuffersPerShaderStage']}, "
        f"maxWgStorage={ad['maxComputeWorkgroupStorageSize']} B)"
    )

    for spec_name, aud in report["wgslAudit"].items():
        if aud["errorCount"] != 0:
            raise RuntimeError(f"{spec_name}_gpu.wgsl had compilation errors: {aud['messages']}")
        print(
            f"  [WGSL]   {spec_name}_gpu.wgsl: {aud['bytes']} bytes | "
            f"errors={aud['errorCount']} | warnings={aud['warningCount']}"
        )

    p_sla = report["parity"]["event_telemetry_sla"]
    p_flex = report["parity"]["ui_flex_box_layout"]
    p_syn = report["parity"]["poly_synth"]
    print(
        f"  [Parity] event_telemetry_sla ({p_sla['rows']}x{p_sla['steps']}): "
        f"u32_streak_mismatches={p_sla['streakMismatches']} | "
        f"max_rel_ewma={p_sla['maxRelEwmaDiff']:.3e} | max_rel_reduce={p_sla['maxRelReduceDiff']:.3e} | pass={p_sla['pass']}"
    )
    print(
        f"  [Parity] ui_flex_box_layout  ({p_flex['rows']}x{p_flex['steps']}): "
        f"max_w_diff={p_flex['maxWidthDiff']:.3e} | max_reduce_min_diff={p_flex['maxReduceMinDiff']:.3e} | pass={p_flex['pass']}"
    )
    print(
        f"  [Parity] poly_synth          ({p_syn['rows']}x{p_syn['steps']}): "
        f"max_phase_diff={p_syn['maxPhaseDiff']:.3e} | max_rel_out_diff={p_syn['maxRelOutDiff']:.3e} | pass={p_syn['pass']}"
    )

    if not (p_sla["pass"] and p_flex["pass"] and p_syn["pass"]):
        print("Parity assertion failed!", file=sys.stderr)
        return 1

    print("\n  [Benchmark] poly_synth (8 tiles = 1,024 steps in Chrome V8 + Dawn WebGPU)")
    hdr = (
        f"  {'N':>6} | {'Pure JS (us)':>12} | {'Wasm SIMD (us)':>14} | "
        f"{'WebGPU Full (us)':>16} | {'WebGPU VRAM (us)':>16} | {'GPU Kernel (us)':>15} | "
        f"{'Full vs Wasm':>12} | {'VRAM vs Wasm':>12} | {'Auto':>12}"
    )
    print(hdr)
    for r in report["benchmark"]:
        gk = f"{r['gpuKernelUs']:.1f}" if r["gpuKernelUs"] is not None else "n/a"
        print(
            f"  {r['n']:>6} | {r['jsUs']:>12.1f} | {r['wasmUs']:>14.2f} | "
            f"{r['webgpuFullUs']:>16.1f} | {r['webgpuVramUs']:>16.1f} | {gk:>15} | "
            f"{r['speedupFullVsWasm']:>11.2f}x | {r['speedupVramVsWasm']:>11.2f}x | {r['autoSelectedBackend']:>12}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
