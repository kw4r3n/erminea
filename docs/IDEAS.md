# Erminea improvement backlog and future application ideas

English | [日本語](ja/IDEAS.md)

Date: 2026-12-24 (updated 2026-12-25 for public release and shipped items)
Baseline: `erminea-spec`, `erminea-ir`, `erminea-judge`, `erminea-ctrl`, `erminea-lens`, and `erminea-cli` (100% pure-`std` Rust, zero external crates, canonical C11 single-header ABI, experimental `.model.ermn` crash-recovery models)
Constraints: All items preserve the invariants in [AGENTS.md](../AGENTS.md) (decidable `QF_ABV` and `QF_ABVFP`, zero dynamic allocation, frozen host-language backends, and a minimal compiler TCB).

---

## 1. Compiler and tooling backlog (ordered by return on effort)

Focus on catching missing specifications and tightening the trusted computing base rather than adding surface syntax or built-in types.

Previously listed items for write-determinism checking in `probe` and the `erminea mcp --allow-exec` shell execution gate are already implemented and removed from this backlog.

### 1.1 Minimal C11 reproducer snippets from SMT counterexamples

- **Problem.** When `prove-host` or `probe` returns `SAT`, translating SMT bitvector and array models back into concrete input bytes takes extra manual work.
- **Direction.** Attach a short `repro_c11` initializer snippet (ready to pass to `<spec>_req_<proc>` or `<spec>_proc_<proc>`) to `--json` and CLI diagnostics so humans and agents can reproduce failures in one turn.

### 1.2 Specification density and boundary audit metrics in `erminea check --json`

- **Problem.** Because `.ctrl.ermn` intentionally reports `"smt_verified": false` (`structural_static`), repositories lack one compact summary showing verification coverage across layers.
- **Direction.** Extend `erminea check --json` with lightweight metrics:
  1. Fraction of side-effecting `proc` definitions whose written columns or `mut_slice` buffers are constrained in `ensures`.
  2. Ratio of explicit `(transitions ...)` declarations and unreachable BFS states in `.ctrl.ermn` files.
  3. Optional lint counting direct host C11 calls to `<spec>_proc_*` versus fail-closed `<spec>_try_*` and `<spec>_req_*` wrappers.

### 1.3 C11 signature consistency guards for `.ctrl.ermn` hooks

- **Problem.** `erminea-ctrl` calls external C hook names without modeling C types, so signature mismatches surface only at C compile time.
- **Direction.** Keep expressions and type inference out of `.ctrl.ermn`, and emit expected prototypes (or `_Static_assert`-compatible function-pointer checks) at the top of generated headers so `-Wall -Wextra -Werror` catches mismatches immediately.

### 1.4 Clean up open items from [DESIGN-v0.md](DESIGN-v0.md) section 5

- Merge or remove `AsyncGpuConvolverSpec` in favor of generic `(protocol ...)`.
- Remove or shrink the synthetic C benchmark generator in `host_autotune.rs` so `--bench-cmd` real-workload benchmarking becomes the canonical path.
- Remove duplicate JS discrete action generation (`emit_js_state_and_actions`) once `.wasm` exports discrete `state` and `action` functions directly.

---

## 2. Candidate applications built on Erminea

Erminea currently supports terminal emulator layout and UI control, real-time microtonal synthesis, image processing kernels, and a slotted-page KV storage core. The candidates below match its strengths (zero-allocation C11 single headers, 33-bit wire proofs, lock-free `protocol` leases, `.ctrl.ermn` lifetimes, `.lens.ermn` codecs, `.model.ermn` conformance tests, and `QF_BVFP` error bounds).

### 2.1 Just-intonation microtonal CLAP synth and FX plugins

- **Motivation.** Most commercial audio plugins assume 12-TET tuning and depend on heavy C++ frameworks that invite UI-to-audio thread races and hidden allocations.
- **Architecture.**
  - Real-time thread boundary (`(protocol ...)` with `(context rt_audio (forbid alloc lock syscall))`) proving lock-free snapshot leases between UI and audio threads in `QF_BV`.
  - DSP core (`single_owner` `SoA` with SIMD or `emit-bundle`) generating 256-voice rational-ratio phase accumulators, harmonic modulation matrices, and limiters under `QF_BVFP` error contracts.
  - Plugin UI control plane (`.ctrl.ermn` with SDL3) managing knob-drag capture, numeric input focus, and popup menus with `-Wswitch` completeness.

### 2.2 Multi-page and B+Tree extensions for the verified KV core

- **Current baseline.** A four-layer Sans-I/O single-page KV reference combining `.spec.ermn`, `.lens.ermn`, `.ctrl.ermn`, and `.model.ermn` already lives in [examples/erminea_kv](../examples/erminea_kv).
- **Next candidates.**
  - Page split and merge kernels using `old`, `slice_unchanged`, and bounded `(law ...)` proofs while keeping single-page verification boundaries intact.
  - Concurrent-reader and MVCC snapshot models checked with `.model.ermn` and replayed against C11 implementations via generated conformance runners.

### 2.3 Zero-allocation OSC and VR tracker UDP telemetry aggregator

- **Motivation.** Desktop VR full-body tracking setups aggregate high-rate OSC and UDP packets from multiple trackers. Garbage-collected runtimes introduce jitter, and hand-written C risks bounds bugs on untrusted packets.
- **Architecture.**
  - Stateless `host_spec` or `.lens.ermn` wire decoder/encoder proving 33-bit non-overflowing OSC pattern matching, 4-byte padding, and deterministic packet emission in `QF_ABV`.
  - Pose filter kernel under `QF_BVFP` with `forbid_nan_inf: true` proving short-window extrapolation, quaternion normalization, and outlier clamping cannot propagate `NaN`.

### 2.4 Offset-preserving binary asset and cache patcher

- **Motivation.** Partial rewrites of game-engine assets or binary containers corrupt the entire file if header sizes or alignment shift by one byte.
- **Architecture.**
  - Write chunk scanning, offset recalculation, and patch application as a stateless `.ermn` module (with `<spec>_try_<proc>`) or `.lens.ermn` codec (with `wire_offset` markers), proving round-trip header consistency in `ensures`.
  - Compile the single C11 header into a thin `.so` library so existing Python tools (`ctypes`) or C# editor extensions (P/Invoke) share the verified patcher core.
