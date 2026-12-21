#!/usr/bin/env python3
"""
numpy_zero_copy_bench.py — Zero-`pip` Python / NumPy Zero-Copy Verification & Benchmark

Tests `erminea emit-bundle` Python output (`lib<spec>_bundle.so` + `<spec>_bundle.py`) on:
  1. Mixed `uint32`/`int32`/`float32` + `(where ...)` + `reduce max` (`event_telemetry_sla`)
  2. Transcendental `sin_2pi` + `reduce add` (`poly_synth`, N = 64..65,536 x 8 tiles = 1,024 steps)

Compares wall-clock latency & numerical equivalence across:
  - Vectorized NumPy (idiomatic C-loop-free NumPy vector ops per step)
  - Erminea Zero-Copy CPU (`AVX2+FMA` in-place on `ndarray.ctypes.data`)
  - Erminea Zero-Copy GPU (`RTX 3080 Ti` Vulkan 1.3 multi-tile `DEVICE_LOCAL` GDDR6X VRAM)
"""

from __future__ import annotations

import array
import importlib.util
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ERMINEA_BIN = REPO_ROOT / "target" / "release" / "erminea"
OUT_ROOT = Path("/tmp/erminea_python_bundles")


def load_emitted_bundle(spec_rel: str, subdir: str):
    out_dir = OUT_ROOT / subdir
    py_files = list(out_dir.glob("*_bundle.py")) if out_dir.exists() else []
    if not py_files:
        subprocess.run(
            [str(ERMINEA_BIN), "emit-bundle", str(REPO_ROOT / spec_rel), "--out-dir", str(out_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        py_files = list(out_dir.glob("*_bundle.py"))
    py_path = py_files[0]
    mod_name = py_path.stem
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod, out_dir


def make_sla_arrays(n: int):
    idx = np.arange(n, dtype=np.uint32)
    flags = ((idx * np.uint32(7) + np.uint32(5)) & np.uint32(15)).astype(np.uint32)
    status = (np.int32(200) + ((idx * np.uint32(13) + np.uint32(19)) % np.uint32(400)).astype(np.int32))
    streak = np.zeros(n, dtype=np.uint32)
    lat = (0.5 + 1199.5 * (((idx * np.uint32(19) + np.uint32(3)) % np.uint32(n)).astype(np.float32) + 0.5) / np.float32(n)).astype(np.float32)
    ewma = (0.5 + 1199.5 * (((idx * np.uint32(25) + np.uint32(6)) % np.uint32(n)).astype(np.float32) + 0.5) / np.float32(n)).astype(np.float32)
    return flags, status, streak, lat, ewma


def numpy_reference_sla(flags, status, streak, lat, ewma, total_steps: int) -> np.ndarray:
    out = np.empty(total_steps, dtype=np.float32)
    breach_mask = ((flags & np.uint32(0x05)) == np.uint32(5)) & (status >= np.int32(500))
    active_mask = (flags & np.uint32(0x01)) == np.uint32(1)
    neg_inf = np.float32(-3.4028235e38)
    for t in range(total_steps):
        score = np.where(breach_mask, ewma * np.float32(0.75) + lat * np.float32(0.25), neg_inf)
        out[t] = np.max(score)
        ewma[:] = np.where(active_mask, ewma * np.float32(0.875) + lat * np.float32(0.125), ewma)
        streak[:] = np.where(breach_mask, streak + np.uint32(1), np.uint32(0))
    return out


def make_synth_arrays(n: int):
    idx = np.arange(n, dtype=np.uint32)
    phase = (((idx * np.uint32(2654435761)) >> np.uint32(10)) & np.uint32(1023)).astype(np.float32) / np.float32(1024.0)
    phase_inc = (0.001 + 0.025 * ((idx % np.uint32(128)).astype(np.float32) / np.float32(128.0))).astype(np.float32)
    env = (1.0 / (1.0 + 0.1 * (idx % np.uint32(16)).astype(np.float32))).astype(np.float32)
    decay = np.full(n, 0.9997, dtype=np.float32)
    return phase, phase_inc, env, decay


def numpy_reference_synth(phase, phase_inc, env, decay, total_steps: int) -> np.ndarray:
    out = np.empty(total_steps, dtype=np.float32)
    two_pi = np.float32(2.0 * np.pi)
    for t in range(total_steps):
        out[t] = np.sum(np.sin(two_pi * phase) * env, dtype=np.float32)
        nxt = phase + phase_inc
        phase[:] = nxt - np.floor(nxt)
        env[:] *= decay
    return out


def main() -> None:
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__}")

    # 1. Verify mixed-type SLA analytics (`u32`/`i32`/`f32` + `where` + `reduce max`)
    sla_mod, sla_dir = load_emitted_bundle("examples/event_analytics/telemetry_sla.spec.sexp", "sla")
    so_kb = (sla_dir / "libevent_telemetry_sla_bundle.so").stat().st_size / 1024.0
    with sla_mod.Bundle() as sla:
        print(
            f"\n[1] Mixed u32/i32/f32 Zero-Copy Audit (`event_telemetry_sla`, bundle .so={so_kb:.1f} KB, GPU={sla.gpu_device_name!r})"
        )

        # Safety guard checks (must reject strided, read-only, and wrong-dtype buffers without copying)
        f0, s0, k0, l0, e0 = make_sla_arrays(64)
        for bad_desc, bad_lat, exc_ty in [
            ("non-contiguous slice", np.zeros(128, dtype=np.float32)[::2], ValueError),
            ("float64 wrong dtype", l0.astype(np.float64), TypeError),
        ]:
            try:
                sla.dispatch(flags=f0, status=s0, streak=k0, latency_ms=bad_lat, latency_ewma=e0)
                raise AssertionError(f"Expected {exc_ty} for {bad_desc}")
            except exc_ty:
                pass
        ro = l0.copy()
        ro.setflags(write=False)
        try:
            sla.dispatch(flags=f0, status=s0, streak=k0, latency_ms=ro, latency_ewma=e0)
            raise AssertionError("Expected ValueError for read-only ndarray")
        except ValueError:
            pass

        # Pure-stdlib `array.array` fallback check (zero NumPy arrays passed)
        af = array.array("I", f0.tolist())
        as_ = array.array("i", s0.tolist())
        ak = array.array("I", k0.tolist())
        al = array.array("f", l0.tolist())
        ae = array.array("f", e0.tolist())
        out_stdlib, st_stdlib = sla.dispatch(
            flags=af, status=as_, streak=ak, latency_ms=al, latency_ewma=ae, backend="cpu"
        )
        assert isinstance(out_stdlib, array.array) and len(out_stdlib) == sla_mod.TILE_STEPS

        # 3-way equivalence + zero-copy pointer identity at N=16,384 x 4 tiles (512 steps)
        n_test = 16384
        tiles_test = 4
        steps_test = tiles_test * sla_mod.TILE_STEPS

        fn, sn, kn, ln, en = make_sla_arrays(n_test)
        out_np = numpy_reference_sla(fn, sn, kn, ln, en, steps_test)

        fc, sc, kc, lc, ec = make_sla_arrays(n_test)
        ptr_before = ec.ctypes.data
        out_cpu, _ = sla.dispatch(
            flags=fc, status=sc, streak=kc, latency_ms=lc, latency_ewma=ec,
            num_tiles=tiles_test, backend="cpu",
        )
        assert ec.ctypes.data == ptr_before, "Zero-copy pointer changed!"

        fg, sg, kg, lg, eg = make_sla_arrays(n_test)
        out_gpu, _ = sla.dispatch(
            flags=fg, status=sg, streak=kg, latency_ms=lg, latency_ewma=eg,
            num_tiles=tiles_test, backend="gpu",
        )

        assert np.array_equal(kn, kc) and np.array_equal(kc, kg), "u32 streak mismatch!"
        max_out_err_cpu = float(np.max(np.abs(out_cpu.ravel() - out_np)))
        max_out_err_gpu = float(np.max(np.abs(out_gpu.ravel() - out_np)))
        max_cpu_gpu_diff = float(np.max(np.abs(out_cpu.ravel() - out_gpu.ravel())))
        print(
            f"    Zero-copy pointer preserved: 0x{ptr_before:x} | stdlib array.array fallback: OK\n"
            f"    512-step x 16,384-row parity: u32 streak exact=True | "
            f"CPU vs NumPy err={max_out_err_cpu:.3e} | GPU vs NumPy err={max_out_err_gpu:.3e} | CPU vs GPU diff={max_cpu_gpu_diff:.3e}"
        )

    # 2. Head-to-head Wall-Clock Benchmark (`poly_synth`: 8 tiles = 1,024 steps across N = 64..65,536)
    syn_mod, syn_dir = load_emitted_bundle("examples/poly_synth/synth.spec.sexp", "synth")
    syn_so_kb = (syn_dir / "libpoly_synth_bundle.so").stat().st_size / 1024.0
    num_tiles = 8
    total_steps = num_tiles * syn_mod.TILE_STEPS  # 1,024 steps

    with syn_mod.Bundle() as syn:
        print(
            f"\n[2] Head-to-Head Wall-Clock Benchmark (`poly_synth`, {num_tiles} tiles = {total_steps} steps, bundle .so={syn_so_kb:.1f} KB)"
        )
        print(
            "      N | Vectorized NumPy (us) | Erminea CPU AVX2 (us) | Erminea AUTO/GPU (us) | Chosen | Speedup vs NumPy (CPU / AUTO)"
        )
        for n in [64, 256, 1024, 4096, 16384, 65536]:
            # Vectorized NumPy timing (median of 5)
            np_times = []
            for _ in range(5):
                p, pi, e, d = make_synth_arrays(n)
                t0 = time.perf_counter_ns()
                _ = numpy_reference_synth(p, pi, e, d, total_steps)
                np_times.append((time.perf_counter_ns() - t0) / 1000.0)
            np_us = statistics.median(np_times)

            out_pre = np.empty((num_tiles, syn_mod.TILE_STEPS), dtype=np.float32)

            # Warmup CPU & AUTO (allocates Vulkan buffer cache once per N)
            p, pi, e, d = make_synth_arrays(n)
            syn.dispatch(phase=p, phase_inc=pi, env=e, decay=d, num_tiles=num_tiles, backend="cpu", out=out_pre)
            p, pi, e, d = make_synth_arrays(n)
            syn.dispatch(phase=p, phase_inc=pi, env=e, decay=d, num_tiles=num_tiles, backend="auto", out=out_pre)

            cpu_times = []
            for _ in range(7):
                p, pi, e, d = make_synth_arrays(n)
                t0 = time.perf_counter_ns()
                _, _ = syn.dispatch(phase=p, phase_inc=pi, env=e, decay=d, num_tiles=num_tiles, backend="cpu", out=out_pre)
                cpu_times.append((time.perf_counter_ns() - t0) / 1000.0)
            cpu_us = statistics.median(cpu_times)

            auto_times = []
            chosen = "cpu"
            for _ in range(7):
                p, pi, e, d = make_synth_arrays(n)
                t0 = time.perf_counter_ns()
                _, st = syn.dispatch(phase=p, phase_inc=pi, env=e, decay=d, num_tiles=num_tiles, backend="auto", out=out_pre)
                auto_times.append((time.perf_counter_ns() - t0) / 1000.0)
                chosen = st.executed_backend
            auto_us = statistics.median(auto_times)

            print(
                f"  {n:5d} | {np_us:21.1f} | {cpu_us:20.2f} | {auto_us:20.2f} | {chosen.upper():6s} | "
                f"{np_us / cpu_us:8.1f}x / {np_us / auto_us:8.1f}x"
            )


if __name__ == "__main__":
    main()
