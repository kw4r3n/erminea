# Erminea

English | [日本語](README.ja.md)

**Erminea** (CLI: `erminea`, extensions: `.ermn` and legacy `.sexp`, named after *Mustela erminea*) is a zero-dependency compiler and verifier that separates human-audited specifications (state invariants, C FFI host leases, and `AoS` to `SoA` layouts) from hardware-tuned schedules (single-header C11, MLIR, Vulkan SPIR-V, Wasm SIMD128, and WebGPU WGSL). Bitwuzla SMT proofs (`QF_BV`, `QF_ABV`, and `QF_ABVFP`), explicit-state BFS model checking, and hardware measurements connect the two layers.

The Rust workspace has zero external `crates.io` dependencies (100% pure `std`, zero proc-macros). Combined with a 128-bit persistent SMT proof cache (`.erminea-cache/`), clean builds and repeated verification stay fast.

> [!NOTE]
> AI was used to create this repository and its documentation. Keep in mind that descriptions and code may contain errors, and review `.ermn` specifications, `erminea check` results, and generated code before relying on them.

## Core capabilities

1. **Host `AoS`, `SoA`, and `groups` layout separation and C FFI lease proofs (`prove-host`, `emit-host-c`, `emit-host-wasm`).**
   - `(protocol ...)` models `(context ... (forbid alloc lock syscall))` thread rules, `(lease ... (pin buf len) (c_abi "..."))` raw-pointer exclusivity, stale-epoch reclamation (`ERMN_STEP_STALE_RECLAIMED`), inductive safety, and deadlock freedom in Bitwuzla `QF_BV`. It emits a single `<stdatomic.h>` + `alignas(64)` C11 header.
   - `(single_owner ...)` coexists with `(protocol ...)` in one `host_spec`, supporting fixed `(cap N)` and `(cap dynamic)` tables, `include`, `enum`, `bitflags`, closed `range`, two-state contracts (`old`, `slice_unchanged`), bounded `QF_ABV` `(law ...)` blocks, and 33-bit bounds-proved slice and wire operations. Canonical output is a freestanding C11 single header (`emit-host-c`), paired with Wasm SIMD128 (`emit-host-wasm`).
2. **Tiered verification, spec probing, formatting, and MCP (`probe`, `fmt`, `check`, `sync`, `mcp`).**
   - Each discrete `(action ...)` chooses exhaustive `proved`, bounded `(bounded N)`, or external `assumed` (debug `ensures` assertions plus `--lock-assumed` and `--forbid-assumed`).
   - `erminea probe` detects vacuous `requires`, under-constrained `ensures`, missing write determinism, and pure-helper congruence issues via SMT.
   - `erminea fmt` preserves comments, blank lines, and `{ ... }` blocks while gating edits on canonical AST equivalence.
   - `erminea mcp` runs a zero-dependency JSON-RPC 2.0 MCP server auto-detecting `Content-Length:` and newline framing. External shell execution stays disabled unless `--allow-exec` is passed.
3. **128-bit persistent SMT proof cache (`.erminea-cache/smt_proof_cache.tsv`).**
   - Caches `unsat` obligations keyed by solver kind, solver version, and a 128-bit hash of each SMT-LIB2 query. Set `ERMINEA_NO_CACHE=1` to bypass the cache.
4. **Multi-target zero-copy bundles (`emit-bundle`, `autotune`, `autotune-host`).**
   - Emits C11 ABI (`erminea_rt.h`, `<stem>_bundle.h`, `<stem>_cpu.o`, `lib<stem>_cpu.so`), Vulkan 1.3 SPIR-V (`<stem>_gpu.spv`), zero-import Wasm `simd128` (`<stem>_simd128.wasm` and `<stem>_wasm.mjs`), and two-stage reduction or three-pass scan WebGPU WGSL (`<stem>_gpu.wgsl` and `<stem>_webgpu.mjs`) from one specification.
   - `autotune-host` ranks physical layouts and loop schedules by multi-trial median and interquartile range (IQR).
5. **Companion single-header C11 layers (`.ctrl.ermn`, `.lens.ermn`, `.model.ermn`).**
   - Host control plane (`emit-ctrl-c`) emits orthogonal regions, inherited policy tables, LCA `hold` unwind, `preempt` locks, `watch_key` hooks, and a 64-entry ring trace (`"smt_verified": false`, `structural_static`).
   - Experimental bounded quotient lenses (`emit-lens-c`) emit `parse`, `emit`, `emit_marked`, `canon`, and `eq` from one spec while proving `QF_ABV` branch disjointness and `quotient` default acceptance.
   - Experimental crash-recovery state models (`emit-model-c`) separate `durable` and `volatile` state, run explicit-state BFS checking, and emit freestanding C11 all-transition conformance runners.

## Prerequisites

- **Required.** Rust stable (`cargo`), `bitwuzla` (CI pins `0.11.1`), and `clang` for C11 builds and sanitizer tests.
- **Optional (for data-parallel CPU/GPU bundles).** `mlir-opt`, `mlir-translate`, and a Vulkan 1.3 ICD (`libvulkan.so.1`).

On Arch Linux or CachyOS, run [scripts/setup-toolchain.sh](scripts/setup-toolchain.sh) to install Bitwuzla and the MLIR tools, then run `erminea doctor` to verify detection.

## Quickstart

```bash
# Run all workspace tests and build release binary with warnings denied
RUSTFLAGS="-D warnings" cargo test --workspace && cargo build --release

# Embed erminea.ermn in an existing repository, verify, and emit headers
erminea init --embed --sync
erminea sync --check

# Verify proofs, probes, lenses, models, control specs, and formatting for all examples
./target/release/erminea check examples --fmt-check

# Four-layer verified Sans-I/O slotted-page KV engine
./examples/erminea_kv/build_and_run.sh

# Host lease protocol and AoS vs SoA C11 benchmark
./examples/host_lease/build_and_run.sh
```

## Examples (`examples/`)

| Directory | Description |
| :--- | :--- |
| [examples/erminea_kv](examples/erminea_kv) | Four-layer KV engine combining `.spec.ermn` (slotted-page ops and laws), `.lens.ermn` (wire framing), `.ctrl.ermn` (tx lifecycle), and `.model.ermn` (crash-recovery conformance) |
| [examples/host_lease](examples/host_lease) | `(protocol ...)` and C FFI lease exclusivity proofs plus `AoS` vs `SoA` physical layout benchmarks |
| [examples/domain_probes](examples/domain_probes) | Three host-domain probes covering a byte-slice parser, a wire-codec encoder, and a DSP modulation graph |
| [examples/lens_probes](examples/lens_probes) | Four bounded quotient-lens codecs for CLAP state, WAL frames, VR IPC, and WAV RIFF |
| [examples/rhifill_core](examples/rhifill_core) | `--forbid-assumed` proofs for terminal emulator pane-split, focus, and session state transitions |
| [examples/poly_synth](examples/poly_synth) | Polyphonic synth kernels with `QF_BVFP` error bounds across CPU AVX2/AVX-512, Vulkan GPU, and intentional bad-approximation checks |
| [examples/realtime_demo](examples/realtime_demo) | Real-time SDL3 and PipeWire audio demo embedding `emit-bundle` output |
| [examples/wasm_demo](examples/wasm_demo) | Zero-import Wasm SIMD128 and browser WebGPU compute (WGSL) verification demo |
| [examples/gui_demo](examples/gui_demo) | Browser Flexbox GUI demo combining discrete actions and zero-readback WebGPU |
| [examples/box_layout](examples/box_layout) | Flexbox layout compute kernel spec comparing CPU and GPU schedules |
| [examples/event_analytics](examples/event_analytics) | Parallel reduction kernel specs for telemetry counting and SLA evaluation |
| [examples/host_demo](examples/host_demo) | Minimal C host embedding a generated single-header bundle |

## Documentation

- [Language, CLI, and MCP reference (docs/LANGUAGE_GUIDE.md)](docs/LANGUAGE_GUIDE.md)
- [Design document v0 (docs/DESIGN-v0.md)](docs/DESIGN-v0.md)
- [Mathematical foundations and formal semantics (docs/MATHEMATICAL_FOUNDATIONS.md)](docs/MATHEMATICAL_FOUNDATIONS.md)
- [Surface syntax RFC (docs/RFC-surface-syntax.md)](docs/RFC-surface-syntax.md)
- [Host control plane RFC (docs/RFC-host-control-hsm.md)](docs/RFC-host-control-hsm.md)
- [Bounded quotient-lens RFC (docs/RFC-quotient-lens.md)](docs/RFC-quotient-lens.md)
- [Improvement backlog and ideas (docs/IDEAS.md)](docs/IDEAS.md)
- [Engineering guardrails (AGENTS.md)](AGENTS.md)
- [Contributing guide (CONTRIBUTING.md)](CONTRIBUTING.md)
- [Security policy and trust boundaries (SECURITY.md)](SECURITY.md)

## License

Erminea is dual-licensed under the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`). You may choose either license.

- **Generated code.** Code emitted by `erminea` (`emit-host-c`, `emit-actions-c`, `emit-ctrl-c`, `emit-lens-c`, `emit-model-c`, `emit-bundle`, and `emit-host-wasm`) from your specifications carries no copyright restriction from Erminea and can be distributed under any license.
- **Bundled runtime header.** [host/c/erminea_rt.h](host/c/erminea_rt.h) is licensed under `MIT OR Apache-2.0`.
