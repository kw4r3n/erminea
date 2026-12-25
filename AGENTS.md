# Erminea engineering guardrails (AGENTS.md)

English | [日本語](docs/ja/AGENTS.md)

Erminea was designed from scratch using lessons from an earlier formally verified systems language and compiler toolchain. It targets two goals at the same time: hardware roofline speed (CPU SIMD and GPU compute) and elimination of specification, protocol, and untrusted input boundary bugs. See [docs/DESIGN-v0.md](docs/DESIGN-v0.md) for architecture details.

## 1. Core decision criteria

1. **Separate specification (what) from physical schedule (how and where).**
   - Humans and AI agents read, write, and audit only the `Spec` layer (`.spec.ermn`), which holds pure reference models, state-transition constraints, and bounded host procedures.
   - The lower `Schedule` layer (`.sched.ermn`) does not optimize for human readability. It explores hot and cold splitting, `AoSoA`, column grouping, loop unrolling (`proc_schedule`), GPU shared-memory tiling, and algebraically equivalent closed forms driven by hardware measurements.
   - Stateless pure procedure modules with no `(table ...)` omit dummy tables. They may also omit `(layout ...)` or omit `.sched.ermn` altogether.
2. **Center the system on a sound judge, not heuristic optimizer passes.**
   - Rather than maintaining tens of thousands of lines of heuristic optimization passes, keep the semantic equivalence and safety checker between `Spec` and `Schedule` (Bitwuzla `QF_BV`, `QF_ABV`, and `QF_ABVFP`) and the hardware roofline and layout benchmarker sound and fast.
3. **Focus verification budget on four decidable, high-impact areas.**
   - Asynchronous CPU and GPU protocol races, C FFI lease exclusivity, and epoch drift, checked by inductive `QF_BV` proofs and BFS model checking.
   - Semantic drift and rounding failures between `Spec` and aggressive compute kernels, checked by `QF_BVFP` equivalence proofs and CPU/GPU differential execution.
   - Bounds and definite-assignment safety for untrusted byte-slice parsers and wire codecs, checked by 33-bit slice bounds proofs, all-path `(out <ty>)` initialization proofs, and non-recursive DAG contract composition.
   - Incomplete human specifications, detected by `erminea probe` for vacuous `requires`, under-constrained `ensures`, missing write determinism, and unreachable branches.

## 2. Architectural invariants

- **Preserve decidable SMT (`QF_ABV` and `QF_ABVFP`) and zero dynamic allocation in the core.**
  - Byte and buffer operations in `host_proc` stay limited to caller-borrowed bounded slices (`slice` and `mut_slice`), non-recursive DAG procedure calls, and `for` loops with constant unroll bounds or inductive invariants.
  - Do not add heap-allocated strings, growable collection types, general or mutual recursion, function pointers, closures, or callbacks. Traverse nested data using explicit depth-bounded loops.
- **Keep the zero-dependency C11 single header as the canonical host target.**
  - The canonical output for `host_spec` is a freestanding-compatible C11 single header (`emit-host-c`). Only `emit-host-wasm` sits alongside it for browsers and Wasm runtimes.
  - Because C++ / Rust / Zig / Python / WebAssembly (`clang --target=wasm32`) can bind C11 directly with zero-copy FFI, do not add new host-language backends. This keeps the trusted computing base small.
- **Keep zero external `crates.io` dependencies and zero proc-macros.**
  - The Rust workspace must remain 100% pure `std`. Do not introduce `serde_derive`, `syn`, `quote`, or large bindings such as `ash`.
- **Do not link `libMLIR` or `libLLVM` C++ APIs directly.**
  - To avoid heavy links and LLVM ABI churn, isolate the MLIR boundary behind reversible text `.mlir` output and content-hashed subprocess calls to `mlir-opt`, `mlir-translate`, and `clang`.
- **Do not pull high-level GPU wrappers (`wgpu`) or CUDA lock-in into the runtime.**
  - Native GPU execution uses pure-`std` headless Vulkan 1.3 compute resolving `libvulkan.so.1` via `vkGetInstanceProcAddr` (paired with the single-header C11 runtime `host/c/erminea_rt.h`) for direct control over subgroups, shared memory, and `VK_QUERY_TYPE_TIMESTAMP`. Browser GPU execution emits zero-dependency W3C WebGPU compute WGSL and an ES module.
- **Do not bundle OS I/O, dynamic arenas, or GUI standard libraries.**
  - Erminea generates verified state cores, parsers, and compute kernels for embedding with zero copies. Delegate file, socket, and PTY I/O, heap allocation, audio, and windowing to the C11 host, system libraries (`SDL3`, `PipeWire`), or browser Web APIs.
- **Do not hide invariant violations with defensive clamping.**
  - Do not add implicit `min` or `max` clamps to suppress crashes on out-of-range inputs or invalid states. Enforce correctness strictly through `Spec` contracts (`requires`, `ensures`, and `old` to `new` relations).
- **Do not let synthesis agents modify `Spec` files.**
  - In CLI and MCP workflows, treat `*.spec.*` files as read-only oracles whenever an agent generates or tunes `Schedule` files.
- **Author documentation in Japanese first, then translate 1:1 into primary English docs.**
  - Update `README.ja.md` and `docs/ja/*.md` first, then synchronize `README.md`, root `.md` files, and `docs/*.md`. Run `cargo test -p erminea-cli --test docs_integrity` to verify pair completeness, relative links, CLI and MCP coverage, and public sanitization.

## 3. Crate responsibilities and dependency boundaries

- `erminea-spec` has zero external crate, toolchain, or subprocess dependencies. It owns the `Spec` and `HostSpec` ASTs, S-expression and `{ ... }` Pratt parsers, lossless formatter (`fmt`), pure-`std` RFC 8259 JSON codec, reference executor, BFS protocol model checker, explicit-state crash-recovery model checker (`state_model`, `*.model.ermn`), and AST definitions for two-state `host_proc` contracts (`old`, `slice_unchanged`) and algebraic `(law ...)` blocks.
- `erminea-ir` depends only on `erminea-spec`. It owns physical layout binding, canonical C11 single-header codegen (`action_codegen`, `host_proto_c`, `host_proc_c`, `host_c_common`), freestanding C11/C++17 BFS conformance runner codegen (`state_model_c`, `emit-model-c`), linear typestate checking, text `.mlir` generation for CPU vector, Wasm `simd128`, and Vulkan SPIR-V, and two-stage workgroup shared-SRAM WebGPU WGSL generation.
- `erminea-judge` depends on `erminea-spec` and `erminea-ir`. It integrates Bitwuzla (`QF_BV`, `QF_ABV`, `QF_ABVFP`), bounded `QF_ABV` `(law ...)` checking with DAG call inlining, `probe` (including write-determinism and pure-helper congruence checks), pure-`std` CPU (`dlopen` and `perf_event_open`) and GPU (`libvulkan.so.1` `DEVICE_LOCAL` VRAM) differential runners, roofline measurement, and two-stage autotuners (`autotune` and `autotune-host`).
- `erminea-ctrl` depends only on `erminea-spec` and stays outside the SMT proof boundary (`"smt_verified": false`, `"verification": "structural_static"`). It compiles pure S-expression `.ctrl.ermn` files to freestanding C11 single headers with orthogonal regions, inherited policy tables, LCA `hold` unwind with `on_fail` rollback, state-guarded `_held_*` getters, `preempt` `ERR_PREEMPTED` locks, `watch_key` hooks, and a 64-entry ring trace.
- `erminea-lens` depends only on `erminea-spec` and carries experimental grade (`"experimental": true`, `"verification": "qf_abv_disjoint_and_quotient"`, `"smt_verified": true`). It compiles pure S-expression `.lens.ermn` files to bidirectional freestanding C11 single headers (`parse_prefix`, `parse_exact`, `measure`, `emit`, `emit_marked`, `canon`, `eq`) and generates `QF_ABV` branch-disjointness and `quotient` default-acceptance queries. `erminea-cli` injects the Bitwuzla runner.
- `erminea-cli` and `host/c` own the `.rmeta`-split CLI entrypoint (`lib.rs` and 3-line `main.rs`), zero-dependency JSON-RPC 2.0 MCP server (`mcp.rs`, gated by `--allow-exec`), project initialization (`init_proj.rs`), declarative sync (`sync_proj.rs`), parallel batch checking (`check.rs`), and multi-target bundle emission (`emit-bundle` and `host/c/erminea_rt.h`). `host_proc_c` embeds `size_t` to `uint32_t` helpers (`erminea_u32_slice_len`, `erminea_u32_mut_cap`), `<spec>_req_<proc>` predicates, and fail-closed `<spec>_try_<proc>` wrappers directly inside each emitted single header.

## 4. Design patterns for requirements outside core boundaries

When a task appears to need dynamic allocation, general recursion, or higher-order callbacks, keep the compiler core unchanged. Wrap `.ermn` kernels from the outside with a thin companion C11 header (the Sans-I/O pattern).

1. **Growable containers and string builders (companion C11 header with `NEED_GROW` return).**
   - Keep `Vec` and `String` out of the language. Put indexing, probing, and escaping inside `.ermn` `proc` definitions over `(mut_slice ...)` or `(cap dynamic)` tables.
   - Return `NEED_GROW` and the required capacity via `(out u32)` when space runs out. Call `realloc` in the thin C11 wrapper and retry so allocation stays in C11 while bounds arithmetic stays under Bitwuzla proof.
2. **Callbacks and plugin dispatch (command `(enum ...)` tags with host dispatch).**
   - Replace function pointers and closures with static `(enum ...)` and `(match ...)` dispatch inside a module. For external side effects, return an action tag and scalar arguments via `(out ...)` so the C11 host loop executes the callback.
3. **Tree and nested-syntax traversal (explicit depth-bounded loop with fixed array stack).**
   - Avoid general and mutual recursion because unbounded stacks require quantifiers or ranking functions. Walk nested inputs such as JSON or split trees using a bounded `for` loop, an explicit cursor, and a fixed `MAX_DEPTH` array stack. This proves `O(1)` stack usage and fail-closed depth rejection together.
4. **Raw buffer handoffs and pure external C helpers (contract boundaries).**
   - Use `(protocol ... (lease ... (c_abi "...")))` when lending pinned raw buffers to asynchronous I/O or external C libraries.
   - If a `proc` must ever call pure external C math such as a cryptographic hash, isolate it behind explicit `requires` and `ensures` contracts that emit debug `assert` checks and remain auditable with `--forbid-assumed`.
