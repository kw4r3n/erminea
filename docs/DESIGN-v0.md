# Erminea design document v0

English | [日本語](ja/DESIGN-v0.md)

Date: 2026-12-18

## 1. Background and lessons from the predecessor TypeScript compiler

An earlier formally verified systems language compiler targeted full `tsc --noEmit` compatibility across a three-layer architecture (`managed`, `strict`, `rt`), capability injection, Z3 SMT proofs, single-build mutation testing, and C11 and Wasm backends. Production use in a real-time audio app and a terminal emulator exposed three core limits.

1. **High cost of `tsc` surface compatibility.**
   - Encoding integer widths and borrows (`Ref<T>`, `Mut<T>`) as transparent TypeScript aliases grew the compiler to roughly 70,000 lines and constrained fixed value arrays `[N]T`, in-place element writes, and explicit SIMD. With fast MCP diagnostic loops, AI agents no longer need TypeScript syntax.
2. **Gap between trap-free proofs and specification correctness.**
   - Real P0 bugs in the terminal emulator and audio app (active tab index drift when closing the left tab, wrong parent rectangle in nested pane splits, state initialization before sample-rate selection, session overwrites during async shutdown) all passed type checking and `prove --strict` (zero array-bounds or arithmetic traps).
   - Optimizing only for local trap avoidance encourages AI agents to insert defensive clamps (such as upper-bound rounding) that silence crashes while masking specification bugs.
3. **Roofline limits of generating plain C11.**
   - Fixing AoS or SoA struct layout alongside logic before lowering to C11 blocks global layout transforms, closed-form rewrites, and roofline tuning across wide CPU SIMD (AVX2, AVX-512, Wasm SIMD128) and GPU compute (Vulkan SPIR-V and WebGPU WGSL shared-memory tiles).

## 2. Core architecture

Erminea separates the human-audited specification from the AI-tuned physical schedule, connects them with the Judge, and emits four zero-copy execution bundles from one specification via `erminea emit-bundle`.

```text
  [1. Spec & Protocol Layer]  --(human-audited source of truth: 50 to 200 lines)--+
     - Relational tables (table) and two-state contracts (old -> new)             |
     - Pure math definitions and floating-point error policies (exact/ulp/abs)    |
     - Asynchronous CPU/GPU temporal protocols (always / never)                   |
                                                                                  v
  [2. Schedule & Kernel IR]  <--(MCP bottlenecks & counterexample JSON)-- [3. Erminea Judge]
     - Hot/cold splitting, SoA, AoSoA<Lane>, bitpacking                  - BFS protocol checker
     - GPU workgroup shared-SRAM tiles and closed-form rewrites          - Bitwuzla (QF_BVFP) tile proofs
     - Linear typestate tokens (Host <-> GpuInFlight)                    - CPU (.so) / GPU (.spv) diff tests
            |                                                            - perf / Vulkan timestamp roofline
            +--> mlir-opt / mlir-translate --> clang (-march=native)  --> C11 single-header ABI (.o/.h + erminea_rt.h)
            +--> mlir-opt (--convert-gpu-to-spirv) --> serialize-spirv -> Headless Vulkan 1.3 Compute (.spv)
            +--> mlir-opt / mlir-translate --> clang (wasm32+simd128) --> Standalone Wasm SIMD128 (.wasm + _wasm.mjs)
            +--> Two-stage SRAM reduction WGSL emitter -----------------> Browser WebGPU Compute (_gpu.wgsl + _webgpu.mjs)
```

## 3. Layer design

### 3.1 `Spec & Protocol` layer (`erminea-spec`)

- **Logical tables (`table`).** Elements are referenced by stable IDs or logical keys instead of array indices, with zero physical layout commitments (no AoS, SoA, or alignment).
- **Two-state relational contracts (`ensures` with `old`).** Contracts express domain conservation laws instead of plain range checks, such as preserving `Voices[k] == old(Voices)[k]` for non-deleted keys, preserving total area across pane splits, or guaranteeing `hitTest(renderX(col)) == col`.
- **Floating-point equivalence policy (`EquivalencePolicy`).**
  - `ExactBits` requires bit-exact equality for integers, masks, and state transitions.
  - `MaxUlp(u32)` and `MaxAbsErr { max_abs_err: f64, forbid_nan_inf: bool }` allow SIMD tree reductions, Chebyshev approximations, and closed-form GPU rewrites within a strict error bound.
- **Asynchronous protocols (`protocol`).** Define finite-state machines over CPU real-time threads, workers, GPU queues, and `epoch` counters. An in-process BFS model checker verifies `always`, `never`, and deadlock freedom across all reachable states in milliseconds.

### 3.2 `Schedule & Kernel IR` layer and multi-target emission (`erminea-ir`, `erminea-cli`)

- **Physical layout bindings (`layout binds spec::Table`).** A single logical table can map onto multiple physical arrays, such as 64-byte aligned `AoSoA<16>` hot chunks for a 48 kHz loop paired with cold metadata arrays and bitvectors for event handling.
- **Linear typestate tokens.** Instead of general lifetime inference, shared CPU/GPU resources carry linear tokens that transition once per step (`Slot<Free> -> Slot<GpuInFlight(ep)> -> Slot<Free>`). The IR type checker rejects blocking waits inside `non_blocking` functions.
- **Four output targets from `erminea emit-bundle`.**
  - **Native CPU and zero-copy C11 ABI.** Lower `func`, `scf`, `vector`, and `noalias` `memref` IR through `mlir-opt`, `mlir-translate --mlir-to-llvmir`, and `clang -O3` (defaulting to portable `-march=x86-64-v3` on `x86_64`, overridable to `native` or `none`) into `.o` and `.so`, paired with `host/c/erminea_rt.h` (`gpu_kernels[num_kernels]`). Python and Rust wrappers were removed to shrink the TCB and standardize on C11 ABI and Wasm FFI.
  - **Native GPU (Vulkan 1.3 SPIR-V).** Lower `gpu.module` with odd-stride `W + 1` shared-SRAM padding through `mlir-opt --convert-gpu-to-spirv` and `mlir-translate --serialize-spirv` into `.spv`, executed with `DEVICE_LOCAL` VRAM and `HOST_CACHED` staging.
  - **WebAssembly SIMD128 (standalone `.wasm` and ES module).** Compile with `clang --target=wasm32-unknown-unknown -O3 -msimd128 -nostdlib` to emit a roughly 2 KB `.wasm` with zero imports and `TypedArray` views (`_wasm.mjs`). Because `.wasm` currently exports compute kernels only and not discrete `state`/`action` structs, `emit_js_state_and_actions` remains in `_wasm.mjs`.
  - **Browser WebGPU compute (two-stage reduction and three-pass scan WGSL).** Emit Stage 1 (`main`) plus Stage 2 (`reduce_finalize`) parallel monoid reductions, or three-pass `scan_wg_local`, `scan_wg_spine`, and `scan_wg_scatter` shaders (`_gpu.wgsl`), with explicit `WebGpuBundle` loaders (`_webgpu.mjs`). Automatic `BrowserAuto` switching was removed.

### 3.3 `Equivalence & Roofline Judge` (`erminea-judge`)

1. **Compositional SMT equivalence proofs (Bitwuzla `QF_BVFP`).** Translate both `Spec` and `Schedule IR` for mixed `BitVec 32`, `Float32`, and `Bool` kernels into SMT-LIB2 (`QF_BVFP`). Prove bit-exact integer state updates and prove that no input exceeds the floating-point error policy (`unsat`).
2. **Three-way hardware differential checks (`Spec` vs CPU vs GPU).** Verify state updates and reduced outputs match on real CPU SIMD, Vulkan `DEVICE_LOCAL` VRAM, WebAssembly SIMD128, and WebGPU Dawn/Tint runtimes.
3. **Roofline diagnostics and autotuning.** Measure achieved FLOPS, effective bandwidth (GB/s), and CPU-to-GPU breakeven capacity. Write optimal schedules and thresholds to JSON and generated bundles.

### 3.4 Companion single-header C11 layers (`.ctrl.ermn`, `.lens.ermn`, `.model.ermn`)

Alongside the v0 core, three companion layers cover application boundaries without enlarging `erminea-ir` or `erminea-judge`.

- **Host control plane (`erminea-ctrl`, `.ctrl.ermn`).** Emits freestanding C11 single headers for orthogonal regions, inherited policy tables, and LCA `hold` resource lifetimes (`"smt_verified": false`, `structural_static`). See [RFC-host-control-hsm.md](RFC-host-control-hsm.md).
- **Experimental bounded quotient lenses (`erminea-lens`, `.lens.ermn`).** Generates bidirectional `parse`, `emit`, `canon`, and `eq` C11 single headers from one spec, proving branch disjointness and `quotient` default acceptance in `QF_ABV`. See [RFC-quotient-lens.md](RFC-quotient-lens.md).
- **Experimental crash-recovery and conformance models (`state_model`, `.model.ermn`).** Separates `durable` and `volatile` state for explicit-state BFS checking and emits freestanding C11 all-transition conformance runners (`emit-model-c`). See [LANGUAGE_GUIDE.md](LANGUAGE_GUIDE.md) section 11.

## 4. Roadmap status

- **Phase 1 (execution and measurement core).** Implemented pure-`std` text `.mlir` compilation to CPU `.so` and headless Vulkan 1.3 `.spv`, plus Linux `perf_event_open` and `VK_QUERY_TYPE_TIMESTAMP` roofline JSON output.
- **Phase 2 (`Spec` reference executor and judge).** Connected typed `f32`/`i32`/`u32` spec interpretation, Bitwuzla `QF_BVFP` equivalence proofs, and differential runners.
- **Phase 3 (protocol checking and autotuner).** Integrated explicit-state BFS protocol checking and SMT-pruned CPU/GPU autotuning (`erminea autotune`).
- **Phase 4 (multi-target zero-copy bundles).** Verified `erminea emit-bundle` across C11 single-header ABI (SDL3 and PipeWire real-time synthesis), standalone Wasm SIMD128 (Node, Bun, and browsers), and WebGPU WGSL (measured up to 36.8x faster than Wasm on Chrome Dawn with RTX 3080 Ti).

## 5. Open items for review

- **Synthetic C benchmark generator in `host_autotune.rs`.** When `--bench-cmd` is omitted, `host_autotune.rs` generates a synthetic C benchmark. Re-evaluate requiring `--bench-cmd` and deleting the synthetic generator to reduce drift from real workloads.
- **`AsyncGpuConvolverSpec`.** Currently remains a specialized model-checking path separate from general `(protocol ...)`. Re-evaluate merging or deleting it in favor of generic `host_proto`.
- **Discrete `state`/`action` codegen in `_wasm.mjs`.** Re-evaluate removing duplicate JS generation (`emit_js_state_and_actions`) once `.wasm` exports discrete actions directly.
