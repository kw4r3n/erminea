# Erminea (`.ermn`) language, CLI, and MCP reference

English | [日本語](ja/LANGUAGE_GUIDE.md)

**Erminea** (*Mustela erminea*) is a zero-dependency formal specification compiler, physical layout transformer, and hardware autotuner. It emits freestanding-compatible C11 single headers (`-std=c11 -Wall -Wextra -Werror`) and MLIR, Vulkan, Wasm, and WebGPU compute kernels.

Every `.ermn` program separates what the code computes and guarantees (`*.spec.ermn`, proved by Bitwuzla `QF_BV`, `QF_ABV`, and `QF_ABVFP`) from how data and loops map onto hardware (`*.sched.ermn`, explored by `erminea autotune-host`).

## 1. Installation and quickstart

```bash
# Build release compiler and symlink ~/.local/bin/erminea
./install.sh

# Scaffold a new Bitwuzla-proved C11 + .ermn project
erminea init my_codec
cd my_codec
make prove      # Bitwuzla formal proof (cached in .erminea-cache/)
make run        # Emit C11 header, compile with clang -Werror, run self-tests
make autotune   # Two-stage physical layout and loop schedule autotuning
```

### Integrating into existing projects (`erminea init --embed` and `erminea sync`)

Run these commands inside any existing C/C++, Zig, Python, Rust, or Web repository.

```bash
# Scaffold `erminea.ermn` and a starter spec without touching `Makefile` or `src/main.c`
erminea init --embed --template host --sync

# Other templates: `stateless`, `ctrl`, `bundle`
erminea init --embed --template bundle --name my_kernel --sync

# Regenerate all targets idempotently (atomic write, skips unchanged outputs)
erminea sync

# CI drift and proof gate (verifies proofs and byte-exact generated outputs)
erminea sync --check

# Re-run host layout and loop autotuning declared in `erminea.ermn`
erminea sync --autotune
```

Example pure S-expression `erminea.ermn` manifest.

```lisp
(erminea_project my_app
  (forbid_assumed true)
  (actions_c "spec/state.spec.ermn"
    (out "generated/state.h"))
  (host_c "spec/dsp.spec.ermn"
    (sched "sched/dsp.sched.ermn")
    (out "generated/dsp.h")
    (autotune (trials 5)))
  (host_c "spec/math.spec.ermn"
    (out "generated/math.h"))
  (host_wasm "spec/fast.spec.ermn"
    (out "web/fast.wasm"))
  (ctrl_c "spec/ui.ctrl.ermn"
    (out "generated/ui_ctrl.h"))
  (lens_c "spec/wire.lens.ermn"
    (out "generated/wire.h"))
  (model "spec/recovery.model.ermn"
    (out "generated/recovery_model.h"))
  (umbrella_c
    (out "generated/my_app_erminea.h")
    (include "dsp.h" "math.h"))
  (bundle "spec/kernel.spec.sexp"
    (c_dir "generated/erminea_bundle")
    (web_dir "web/erminea")
    (host_so
      (sources "generated/erminea_bundle/host_wrapper.c")
      (out "generated/erminea_bundle/libmy_kernel.so"))))
```

`(out "...")` is optional on `model` targets; omitting it runs BFS model checking without emitting C11. `bundle` targets default to portable `-march=x86-64-v3` on `x86_64` for `<stem>_cpu.o`, `lib<stem>_cpu.so`, and `host_so`. Override with `(cpu_arch "native")` or `(cpu_arch "none")`.

Host wiring examples.

- **C/C++.** `#include "generated/my_app_erminea.h"`
- **Zig.** `b.addTranslateC(.{ .root_source_file = b.path("generated/my_app_erminea.h"), ... })`
- **Python.** Load the compiled `host_so` via `ctypes.CDLL`.
- **Web.** `import { loadMyKernelWasm } from "./web/erminea/my_kernel_wasm.mjs"` or `createMyKernelWebGPU`.

## 2. CLI subcommands

The CLI exposes 22 subcommands. Most checking and codegen subcommands accept `--json` for structured output.

| Command | Purpose |
| :--- | :--- |
| `erminea init [dir] [--embed] [--template standalone\|host\|stateless\|ctrl\|bundle] [--name <mod>] [--umbrella <hdr>] [--sync] [--force] [--json]` | Scaffold a standalone project or embed `erminea.ermn` and a starter spec without overwriting `Makefile` or `src/main.c` |
| `erminea sync [dir_or_manifest] [--check] [--autotune] [--forbid-assumed] [--no-probe] [--json]` | Verify and idempotently regenerate all `erminea.ermn` targets (`actions_c`, `host_c`, `host_wasm`, `ctrl_c`, `lens_c`, `model`, `umbrella_c`, `bundle`), failing on drift with `--check` |
| `erminea check [paths...] [--no-probe] [--fmt-check] [--forbid-assumed] [--json]` | Discover and verify `*.spec.ermn`/`*.spec.sexp`, `*.ctrl.ermn`, `*.lens.ermn`, `*.model.ermn`, and `erminea.ermn` manifests in parallel (proofs, schedule checks, `probe`, structural ctrl checks, experimental lens `QF_ABV` checks, BFS model checks, and optional `fmt --check`) |
| `erminea probe <spec.ermn\|spec.sexp> [--json]` | Auto-detect `host_spec` or `spec` and probe vacuous `requires`, under-constrained `ensures` (including `(out ...)` procs), write determinism, and pure-helper congruence |
| `erminea fmt [--check] [--stdout] [--json] <files...>` | Lossless formatter preserving comments, blank lines, and `{ ... }` blocks with canonical AST equivalence gating |
| `erminea canon-sexp <file.ermn> [--json]` | Lower `{ ... }` safe infix blocks 1:1 to canonical S-expressions |
| `erminea prove-actions <spec.ermn> [--lock-assumed a,b \| --forbid-assumed]` | Verify discrete state-machine action transitions and invariants |
| `erminea prove-host <host.spec.ermn> [host.sched.ermn] [--json]` | Prove host table invariants, bounded loops, slice ops, wire codecs, `(out ...)` definite assignment, and `(law ...)` blocks with Bitwuzla |
| `erminea emit-actions-c <spec.ermn\|spec.sexp> <out.h> [--forbid-assumed \| --lock-assumed a,b] [--json]` | Prove protocols and discrete actions with Bitwuzla and emit a freestanding pure-C11 single header (SoA columns, state struct, and `O(1)` action functions) |
| `erminea emit-host-c <host.spec.ermn> [host.sched.ermn] <out.h> [--json]` | Prove and emit a zero-dependency freestanding C11 single header (`sched.ermn` optional, canonical host target) |
| `erminea emit-ctrl-c <ctrl.ermn> <out.h> [--json]` | Structurally check a `.ctrl.ermn` lifecycle and policy spec and emit a freestanding C11 single header (`smt_verified: false`) |
| `erminea emit-lens-c <lens.ermn> <out.h> [--json]` | [Experimental] Prove a `.lens.ermn` bounded quotient lens in `QF_ABV` and emit a bidirectional freestanding C11 single header |
| `erminea emit-model-c <model.ermn> <out.h> [--json]` | [Experimental] Explore a `.model.ermn` state model with BFS and emit a freestanding C11/C++17 all-transition conformance header |
| `erminea emit-host-wasm <host.spec.ermn> [host.sched.ermn] <out.wasm> [--json]` | Prove and compile a `single_owner` host spec to standalone Wasm SIMD128 plus `<out_stem>_wasm.mjs` |
| `erminea autotune-host <host.spec.ermn> [--out best.sched.ermn] [--trials N] [--no-loop-tune] [--header-out out.h [--build-cmd "<cmd>"] --bench-cmd "<cmd>" --metric k1[,k2,...]] [--json]` | Run two-stage layout (`aos`, `soa`, `groups`) and loop (`proc_schedule`) empirical autotuning with multi-trial median and IQR |
| `erminea emit-bundle <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...] [--cpu-arch <arch\|none>]` | Emit `erminea_rt.h`, `<stem>_bundle.h`, `<stem>_cpu.o`, `lib<stem>_cpu.so`, `<stem>_gpu.spv` (`<stem>_k<gi>_gpu.spv` for multi-kernel specs), `<stem>_simd128.wasm`, `<stem>_wasm.mjs`, `<stem>_gpu.wgsl`, and `<stem>_webgpu.mjs` |
| `erminea autotune <spec.sexp> [--target all\|cpu\|gpu] [--capacity N] [--sweep-capacities N1,N2,...] [--out best.sched.sexp] [--out-cpu c.sexp] [--out-gpu g.sexp]` | Autotune CPU SIMD and Vulkan GPU schedule candidates with SMT pre-pruning |
| `erminea emit-mlir <spec.sexp> <sched.sexp>` | Parse Spec and Schedule ASTs and emit text `.mlir` |
| `erminea prove <spec.sexp> <sched.sexp>` | Run BFS protocol model checking and Bitwuzla `QF_BVFP` equivalence proofs |
| `erminea judge <spec.sexp> <sched.sexp> [N]` | Run proof, MLIR emission, CPU (`.so`) and GPU (`.spv`) differential checks, and roofline measurement |
| `erminea mcp [--allow-exec]` | Run the zero-dependency JSON-RPC 2.0 MCP server on stdio (auto-detects `Content-Length:` and newline framing; `--allow-exec` enables external `build_cmd`/`bench_cmd` shell execution) |
| `erminea doctor` | Probe the local toolchain (`bitwuzla`, `z3`, `clang`, `mlir-opt`, `mlir-translate`, and Vulkan ICD) |

### MCP server tools (`erminea mcp`)

`erminea mcp` implements `initialize`, `ping`, `tools/list`, and `tools/call`, and ignores JSON-RPC notifications without an `id`. It exposes 14 tools.

- `erminea_doctor` (`{}`)
- `erminea_prove_host` (`{ "spec_path": string, "sched_path"?: string }`)
- `erminea_prove_actions` (`{ "spec_path": string, "forbid_assumed"?: boolean, "lock_assumed"?: string[] }`)
- `erminea_probe` (`{ "spec_path": string }`)
- `erminea_emit_actions_c` (`{ "spec_path": string, "out_path": string, "forbid_assumed"?: boolean, "lock_assumed"?: string[] }`)
- `erminea_emit_host_c` (`{ "spec_path": string, "sched_path"?: string, "out_path": string }`)
- `erminea_emit_ctrl_c` (`{ "ctrl_path": string, "out_path": string }`)
- `erminea_emit_lens_c` (`{ "lens_path": string, "out_path": string }`)
- `erminea_autotune_host` (`{ "spec_path": string, "trials"?: integer, "no_loop_tune"?: boolean, "out_path"?: string, "header_out"?: string, "build_cmd"?: string, "bench_cmd"?: string, "metric"?: string | string[] }`)
- `erminea_canon_sexp` (`{ "path": string }`)
- `erminea_fmt` (`{ "paths": string[], "check"?: boolean }`)
- `erminea_init` (`{ "target_dir"?: string, "embed"?: boolean, "template"?: string, "name"?: string, "umbrella"?: string, "sync"?: boolean, "force"?: boolean }`)
- `erminea_sync` (`{ "path"?: string, "check"?: boolean, "autotune"?: boolean, "forbid_assumed"?: boolean, "no_probe"?: boolean }`)
- `erminea_check` (`{ "paths"?: string[], "no_probe"?: boolean, "fmt_check"?: boolean, "forbid_assumed"?: boolean }`)

> [!NOTE]
> External shell execution (`build_cmd` and `bench_cmd` in `erminea_autotune_host` and `erminea_sync` with `autotune: true`) is disabled by default in `erminea mcp`. Pass `erminea mcp --allow-exec` only for trusted local clients that need live-application shell benchmarking.

## 3. Surface syntax and `{ ... }` safe infix blocks

Erminea's canonical AST is S-expressions, with deterministic `{ ... }` Pratt infix blocks accepted in expression positions (`requires`, `ensures`, `let`, `var`, `set_var`, `set_out`, `set_col`, `set_fk`, `when`, `if_stmt`, `return`, `set_slice`, `write_u*_le/be`, `copy_slice`, `fill_slice`, `call`, `assert`, and `guard`).

### Operator precedence (highest to lowest)

1. Atoms, literals (`42`, `0xFF`, `1.5`, `'A'`, `'\x1B'`, `"pattern"`), indexing (`col[idx]`, `slice[idx]`, `ForeignTbl.field[idx]`), calls (`fn(a, b, c)`), unary `-x`, `!x`, and `~x`.
2. Multiplicative (`*`, `/`, `%`), left-associative.
3. Additive (`+`, `-`), left-associative.
4. Bitwise and shifts (`<<`, `>>`, `&`, `^`, `\|`). Mixing distinct operators without parentheses is a compile error, preventing C operator-precedence bugs.
5. Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), non-chaining.
6. Logical AND (`&&`), left-associative.
7. Logical OR (`\|\|`), left-associative.
8. Logical implication (`==>` or `=>`), right-associative (lowers to `(=> a b)`).

Inspect the canonical lowering at any time.

```bash
erminea canon-sexp spec/my_module.spec.ermn
```

See [RFC-surface-syntax.md](RFC-surface-syntax.md) for the full grammar rationale.

## 4. Host tables, foreign keys, and contexts

```lisp
(host_spec audio_router
  ;; Read-only or co-indexed foreign tables
  (foreign_table LfoBank
    (cap 64)
    (field lfo_val f32))

  (foreign_table VoiceBank
    (cap 128)
    (field cutoff_mod f32))

  ;; Primary table (`(cap <N>)` fixed or `(cap dynamic)` heap-resizable)
  (table ModRoutes
    (cap 256)
    (field active   u8)
    (field src_lfo  u16 (fk LfoBank))
    (field dst_v    u16 (fk VoiceBank))
    (field depth    f32))

  ;; Static capability contract enforced across passes and procedures
  (context rt_audio
    (forbid alloc lock syscall))

  (single_owner
    (target ModRoutes)
    ...))
```

- **Modular includes `(include "path/to/file.ermn")`.** Supported in `spec`, `host_spec` (top level and inside `(single_owner ...)` or `(protocol ...)`), `schedule`, and `host_schedule` files, resolved relative to the including file with cycle detection.
- **Scalar types.** `host_spec` supports `u8`, `u16`, `i16`, `u32`, `u64`, `i32`, `i64`, `f32`, and `f64`. Data-parallel `spec` kernel columns support 32-bit-stored `f32`, `i32`, `u32`, `i16`, `u16`, `u8`, and `bool` (not `u64`, `i64`, or `f64`), plus `unpack_u8(word, lane)` and `pack_u8x4(r, g, b, a)`.
- **Domain types `(enum ...)`, `(bitflags ...)`, and closed `(range lo hi)`.** Constraints on columns (such as `(field cell_x i32 (range 0 1073741823))`, requiring `lo <= 0 <= hi` for zero-initialized soundness) are proved on every `(set_col ...)`, checked via C11 `assert` on host setters, and assumed on reads. Top-level `(const ...)` bounds resolve regardless of declaration order, integer bounds on `f32` ranges must be exactly representable in `f32`, and `(protocol ...)` steps cannot write `(range ...)` fields.
- **Named constants `(const <NAME> <scalar_ty> <val_expr>)`.** Declared at `host_spec` or `single_owner` scope, resolved symbolically in Bitwuzla, and exported as `#define <SPEC>_<NAME>` in C11.
- **Coexisting `(protocol ...)` and `(single_owner ...)`.** One `host_spec` can declare both lock-free atomic `(protocol ...)` state machines and zero-atomic `(single_owner ...)` tables (including `(kernel_bridge ...)` bindings).
- **Stateless pure-procedure modules.** Byte-slice and wire-codec modules without tables may omit `(table ...)` and `(target ...)` (or write `(target none)`). Generated C11 functions omit any dummy table pointer (`#define <SPEC>_STATELESS 1`), and `sched.ermn` may omit `(layout ...)` or be omitted entirely.
- **Disjoint `(read ...)` and `(write ...)` frames.** Listing a column in `(write col_a)` grants both read and write access under one `* restrict` pointer. Listing the same column in both `(read ...)` and `(write ...)` fails with `RestrictAliasingViolation`.
- **Foreign-key columns `(fk <ForeignTable>)`.** Reads of `src_lfo[idx]` are guaranteed `< ForeignTable.cap`, enabling Bitwuzla to prove branchless `LfoBank.lfo_val[lid]` indexing and `(set_fk VoiceBank cutoff_mod vid val)`.

## 5. Bounded imperative procedures `(proc ...)` and algebraic laws `(law ...)`

Procedures inside `(single_owner ...)` emit three `static inline` C11 functions only after Bitwuzla proves every obligation `UNSAT`.

- `<spec>_req_<name>(...) -> bool` is a pure, non-aborting precondition predicate over `uint32_t` lengths and `const` pointers (omits `(out ...)` parameters, rejects `NULL` non-empty slices, and evaluates `(requires ...)`).
- `<spec>_proc_<name>(...) -> <ret_c>` is the proved zero-overhead kernel (asserts `<spec>_req_<name>(...)` in debug builds).
- `<spec>_try_<name>(..., [<ret_ty> * restrict _ret_out]) -> bool` is a fail-closed wrapper that checks every `(out ...)` pointer is non-`NULL` and evaluates `<spec>_req_<name>(...)` first, returning `false` without mutating outputs or triggering `assert` on failure.

### 5.1 Parameters, return types, and two-state contracts

- **Value parameters.** `(x u32)`, `(gain f32)`, `(flag bool)`.
- **Read-only borrowed slices.** `(pkt (slice u8 pkt_len))` paired with `(pkt_len u32)` -> `const uint8_t * restrict _v_pkt`.
- **Mutable borrowed slices.** `(out_buf (mut_slice u8 out_cap))` paired with `(out_cap u32)` -> `uint8_t * restrict _v_out_buf`.
- **Multi-output scalar pointers.** `(next_pos (out u32))` -> `uint32_t * restrict _out_next_pos`, `(ok (out bool))` -> `bool * restrict _out_ok`.
- **Return types.** `(returns <scalar_ty>)`, `(returns bool)`, or `(returns void)`. (`bool` is allowed for value parameters, `(out bool)`, `(returns bool)`, and `let`/`var` bindings; table columns and slice elements stay fixed-width numeric scalars.)
- **Contracts.** `(requires { ... })` and `(ensures { ... })`, where `result` denotes the return value in non-void procedures.
- **Two-state postconditions (`(ensures ...)` only).**
  - `old(<expr>)` evaluates `<expr>` in the procedure entry state. Nested `old(...)` is forbidden.
  - `slice_unchanged(<mut_slice>)` asserts that every byte of `<mut_slice>` matches its entry-state value. Disallowed inside `old(...)`.

### 5.2 Statements and expressions

- **Bindings and mutation.** `(let name <ty> <expr>)`, `(var name <ty> <expr>)`, `(set_var name <expr>)`, `(set_col <field> <idx_expr> <val_expr>)`, `(set_fk <ForeignTable> <field> <idx_expr> <val_expr>)`, and `(set_out <out_param> <val_expr>)`.
- **Slice and wire operations.** All byte and element offsets are proved in 33-bit arithmetic so `off + width <= len` cannot wrap in 32-bit C: `(set_slice <mut_slice> <idx_expr> <val_expr>)`, `(write_u8 <ms> <off> <v>)`, `(write_u16_le|be ...)`, `(write_u32_le|be ...)`, `(write_u64_le|be ...)`, `(copy_slice <dst_ms> <dst_off> <src_slice_or_ms> <src_off> <len>)` (`memcpy` with `len == 0` guard), and `(fill_slice <dst_ms> <dst_off> <len> <val>)`.
- **Pure expressions inside `{ ... }`.** Indexing (`col[idx]`, `slice[idx]`, `ForeignTable.field[idx]`), wire readers (`read_u8`, `read_u16_le`/`be`, `read_u32_le`/`be`, `read_u64_le`/`be` on both `slice` and `mut_slice`), byte-slice string predicates (`eq_bytes`, `eq_ascii_ci`, `starts_with`, `starts_with_ci`), casts and math/select intrinsics (`to_u8`, `to_u16`, `to_i16`, `to_u32`, `to_i32`, `to_u64`, `to_i64`, `to_f32`, `to_f64`, `abs`, `min`, `max`, `clamp`, `select(cond, a, b)`), and expression-level bindings `{ let x = expr in body }`.
- **Control flow and DAG calls.** `(when { cond } <stmts...>)`, `(if_stmt { cond } (then <stmts...>) (else <stmts...>))`, `(cond ({ c1 } <stmts...>) ... [(else <stmts...>)])`, `(match <expr> (<pat> <stmts...>)+ [(else <stmts...>)])` (rejects duplicate patterns with `line:col` diagnostics), `(for <iv> <start_expr> <end_expr> [(max_iters K)] [(invariant { ... })] <stmts...>)`, `(break)`, `(continue)`, `(return [<expr>])`, and non-recursive compositional DAG calls (`(call <callee> ...)`, `{ <callee>(...) }`).

### 5.3 Multi-output `(out <ty>)` definite assignment and aliasing rules

1. **No uninitialized return paths.** Every return path (including early returns) must assign every `(out ...)` parameter via `(set_out ...)` or forwarding to a callee's `(out ...)` slot (`out_uninitialized_on_return:<name>`).
2. **No read before write.** Reading `<out_param>` before initialization fails `out_read_uninitialized:<name>`. `(out ...)` parameters are forbidden inside `(requires ...)` and allowed inside `(ensures ...)`.
3. **Disjoint `restrict` targets.** Passing two `(mut_slice ...)` or `(out ...)` arguments backed by the same variable fails statically with `RestrictAliasingViolation`.

### 5.4 Bounded `QF_ABV` algebraic and Skolem frame laws `(law ...)`

Properties spanning multiple procedures (such as put-then-get round trips or witness-element non-interference during deletion) can be declared inside `(single_owner ...)` using `(law ...)`. Laws emit no C11 code and run in `erminea prove-host` and `erminea probe` with DAG call inlining in `QF_ABV`.

```lisp
(law law_delete_skolem_witness_shift
  (unroll 3)
  (params (k1 (slice u8 k1_len)) (k1_len u32) (w_idx u32) (w_pos u32))
  (slice_buf page u8 PAGE_BYTES)
  (requires { ... })
  (let free0 u32 { to_u32(read_u16_le(page, 6)) })
  (let st u8 { page_delete(page, PAGE_BYTES, k1, 1, 55) })
  (assert { st == ST_OK && to_u32(read_u16_le(page, 6)) == free0 }))
```

- `(unroll <K>)` sets the bounded loop unroll limit for the law check.
- `(slice_buf <name> <ty> <len>)` declares a mutable verification buffer.
- `(assert { ... })` states proof obligations (valid only inside `(law ...)`). `erminea probe` checks `(requires ...)` satisfiability and reachability of every `(assert ...)`.
- See `spec/kv_page.spec.ermn` in [examples/erminea_kv](../examples/erminea_kv) for complete examples.

## 6. Physical schedules (`.sched.ermn`) and two-stage autotuning

A `.sched.ermn` file controls physical layout and per-procedure loop hints without modifying `.spec.ermn`.

```lisp
(host_schedule my_module_tuned
  (layout MyModuleTable
    (mode (groups
      (g_hot  key_hash tag flags value hits)
      (g_cold audit_seq audit_ts))))
  (proc_schedule probe_4way     (unroll 4) (vectorize off))
  (proc_schedule decay_all_hits (unroll 4) (vectorize force)))
```

- **Layout modes.** `aos`, `soa`, or `(groups (<group_name> <field>+) ...)`.
- **Loop directives.** `(proc_schedule <proc_name> (unroll 0|1|2|4|8|16) (vectorize auto|force|off))` emits `#pragma clang loop` hints on generated C11 loops.
- **Two-stage `autotune-host`.** Runs multi-trial measurements (`--trials N`, range `1..=31`, default `5`) and ranks candidates by median score with interquartile range (IQR) reporting. Stage 1 benchmarks layouts; Stage 2 freezes the winner and benchmarks loop schedules while asserting `erminea_bench_sink` / `checksum_u64` equality across candidates.

## 7. Data-parallel kernel extensions (`spec`)

- **Narrow integer columns and byte packing.** `spec` tables accept `u8`, `u16`, `i16`, and `bool` alongside `f32`, `i32`, and `u32`, plus `(unpack_u8 word lane)` (lane `0..=3`) and `(pack_u8x4 r g b a)`.
- **Multi-output reductions.** Kernels may declare multiple `(reduce <op> <expr>)` clauses. Generated C11, Wasm, and WebGPU bundles size `out_steps` as `tile_steps * num_reduces`.
- **Reusable kernel templates.** `(kernel_template <tpl> (<p1> ...) <clauses...>)` and `(instantiate_kernel <kname> <tpl> (<a1> ...))` stamp out kernels by positional substitution.
- **Zero-copy multi-stage pipelines.** `(pipeline <name> (table <T>) (steps <k1> <k2> ...))` emits `erminea_<spec>_pipeline_<name>(...)` in C11 `<spec>_bundle.h`, Wasm `_wasm.mjs`, and WebGPU `_webgpu.mjs` (recording all stages inside one `GPUCommandEncoder` with zero CPU readback).
- **Multi-workgroup WebGPU scan and compact.** Scan/compact kernels always dispatch three passes: `scan_wg_local`, `scan_wg_spine`, and `scan_wg_scatter`.

## 8. Host boundary design patterns (Sans-I/O)

Erminea intentionally excludes heap strings, growable collections, general or mutual recursion, and function pointers or closures to keep core proofs decidable and allocation-free. Wrap `.ermn` kernels from the outside with thin C11 companion headers when an application needs those capabilities.

| Capability needed | Why excluded from core `.ermn` | Idiomatic `.ermn` + C11 pattern |
| :--- | :--- | :--- |
| Growable strings and dynamic containers | Heap separation logic and OOM paths break `QF_ABV` decidability and zero allocation | Write indexing, probing, and escaping over `(mut_slice u8 out_cap)` or `(cap dynamic)` tables; return `NEED_GROW` and `required_cap` via `(out u32)` and call `realloc` in C11 |
| Callbacks, hooks, and plugin dispatch | Unknown callee frames and contracts break modular SMT proofs | Dispatch internal variants via `(enum ...)` and `(match ...)`; return action tags and scalar payloads via `(out ...)` for C11 host dispatch |
| Recursive grammars and tree walks | Unbounded stacks require quantifiers or ranking functions and risk stack overflow | Use bounded `for` loops with explicit cursors and fixed `MAX_DEPTH` counters or arrays to prove `O(1)` stack usage and fail-closed depth limits |
| Raw buffer handoffs and external C math | Arbitrary C side effects invalidate frame conditions | Use `(protocol ... (lease ... (c_abi "...")))` for pinned raw pointers; isolate pure external C helpers behind explicit `requires`/`ensures` and debug `assert` boundaries |

### Example: growable C11 buffer wrapper

```c
/* Uses single-header `erminea_u8_slice`, `erminea_u32_slice_len`, `erminea_u32_mut_cap`, and `<spec>_req_<proc>` */
static bool my_codec_format_growable(const void *raw, size_t raw_len, char **buf, size_t *cap) {
    uint32_t n32 = 0u, cap32 = 0u;
    const uint8_t *raw_u8 = erminea_u8_slice(raw, raw_len);
    if (!erminea_u32_slice_len(raw, raw_len, &n32) ||
        !erminea_u32_mut_cap(*buf, *cap, &cap32) ||
        !my_codec_req_encode_bounded(raw_u8, n32, (const uint8_t *)(*buf), cap32)) return false;
    uint32_t out_len = 0u, needed = 0u;
    uint8_t status = my_codec_proc_encode_bounded(raw_u8, n32, (uint8_t *)(*buf), cap32, &out_len, &needed);
    if (status == MY_CODEC_STATUS_NEED_GROW) {
        char *grown = (char *)realloc(*buf, (size_t)needed);
        if (!grown) return false;
        *buf = grown;
        *cap = (size_t)needed;
        if (!erminea_u32_mut_cap(*buf, *cap, &cap32) ||
            !my_codec_req_encode_bounded(raw_u8, n32, (const uint8_t *)(*buf), cap32)) return false;
        status = my_codec_proc_encode_bounded(raw_u8, n32, (uint8_t *)(*buf), cap32, &out_len, &needed);
    }
    return status == MY_CODEC_STATUS_OK;
}
```

## 9. Host lifecycle and policy control plane (`.ctrl.ermn`, `emit-ctrl-c`)

`erminea-ctrl` depends only on `erminea-spec` and remains outside the Bitwuzla SMT trust boundary (`"smt_verified": false`, `"verification": "structural_static"`). Pure S-expression `.ctrl.ermn` files emit freestanding C11 single headers using only `<stdbool.h>`, `<stddef.h>`, and `<stdint.h>` (clean under `-Wall -Wextra -Werror -Wswitch -Wpedantic`).

- `(env <CEnvType>)`, `(enum ...)` / `(extern_enum ...)`, and inherited exhaustive `(policy (<field> <ty>) ...)` tables.
- Orthogonal `(region <Name> (initial <State>) ...)` trees with acyclic `(on_enter (reset <region>...))`.
- Leaf-only `(params ...)` (max 64 B) overlaid in per-region `union`s with state-guarded `<prefix>_as_<state>[_mut]` accessors.
- `(scope (enter ...) (exit ...))` and `(hold <tok> <ty> (acquire ...) (release ...) (on_fail <Fallback>))` generating LCA unwind and acquire ordering, transitive `on_fail` DAG validation, and state-guarded `<prefix>_held_<tok>` accessors (`NULL` outside the owning state).
- `(preempt <Name> (when <c_pred_fn>) ...)` with `<PREFIX>_ERR_PREEMPTED` transition locking.
- Optional `(transitions (trans <name> (from <S>) (to <D> | (reenter))) ...)` checked with `erminea_spec::check_protocol` BFS (or implicit LCA-exact `<prefix>_goto_<state>` helpers when omitted).
- `(watch_key <name> <ty> (read <fn>) (on_change <fn>))` hooks and an optional `#ifdef <PREFIX>_TRACE` 64-entry ring trace.

See [RFC-host-control-hsm.md](RFC-host-control-hsm.md) for design rationale and A/B results.

## 10. Experimental bounded quotient-lens codecs (`.lens.ermn`, `emit-lens-c`)

`erminea-lens` depends only on `erminea-spec` and appears in `erminea check` under `lenses` with `"experimental": true`, `"verification": "qf_abv_disjoint_and_quotient"`, and `"smt_verified": true`. Bitwuzla proves `QF_ABV` branch disjointness for every `(alt ...)` pair and full-consumption acceptance for every `(quotient ...)` default.

- **Core combinators (pure S-expression `.lens.ermn`).** Endian scalars (`u8`, `i8`, `u16_le`/`be`, `i16_le`/`be`, `u32_le`/`be`, `i32_le`/`be`, `u64_le`/`be`, `f32_le_finite`, `f64_le_finite`), closed ranges (`u8_in`, `u16_le_in`, `u32_le_in`, ...), exclusion sets (`(u8_except (<v1> ...))`, `(int_except <int_scalar> (<v1> ...))`), `(as_enum ...)` / `(as_bitflags ...)`, `(const_bytes ...)` / `(bytes_hex ...)` / `(const_u*)`, `(bytes N)`, `(array K elem)`, `(pad_bytes ...)`, `(quotient sub (default ... | default_hex ...))`, `(align_pad 2|4|8 (fill u8))`, `(cstr_padded <N>)`, `(seq ...)`, `(dep_slice ...)`, `(dep_array ...)`, `(repeat_until_end (max_count <K>) <elem_lens>)`, `(length_prefixed ...)`, `(alt (branch ...) ...)`, and 0-byte `wire_offset` markers.
- **Generated freestanding C11 header (`<stdbool.h>`, `<stddef.h>`, `<stdint.h>`, `<string.h>` only).**
  - PascalCase word deduplication trims redundant prefixes from C11 type names while keeping prefixes on `#define` macros.
  - Constant-tag `alt` lowers to `switch`, 1, 2, 4, and 8 byte `ConstBytes` use word loads and stores, and fixed-size prefixes and arrays hoist bounds checks.
  - Generated functions include `*_parse_prefix`, `*_parse_exact`, `*_measure`, `*_emit`, `*_canon_in_place`, `*_canon_exact_in_place`, `*_canon`, `*_eq`, and `*_try_*`. Lenses with `wire_offset` also emit `*_emit_marked` and `*_try_emit_marked`.

See [RFC-quotient-lens.md](RFC-quotient-lens.md) for the theoretical model and ABI contract.

## 11. Experimental crash-recovery and conformance state models (`.model.ermn`, `emit-model-c`)

`*.model.ermn` files execute on the pure-`std` explicit-state BFS model checker in `erminea-spec::state_model`, separating durable storage state from volatile RAM state.

- **Core syntax (`(state_model <name> ...)`).**
  - `(max_states <N>)` sets the BFS cap (default `50_000`, hard limit `500_000`).
  - `(const <NAME> <val>)` and `(enum <Name> (<V1> <V2> ...))`.
  - Durable state (`(durable <name> <domain> (init <v>))` and `(durable_array <name> (len <L>) <domain> (init <v>))`) survives power loss.
  - Volatile state (`(volatile <name> <domain> (init <v>))` and `(volatile_array <name> (len <L>) <domain> (init <v>))`) resets to its initial value automatically during `crash_step`.
  - Transitions and invariants use `(step <name> [(choose (<v> <domain>))] (guard { ... }) <stmts...>)`, `(crash_step <name> <stmts...>)`, and `(invariant <name> { ... })`. Statements include `set`, `set_at`, `let`, `var`, `set_var`, `when`, `if_stmt`, and `for`.
- **Freestanding C11/C++17 all-transition conformance runner (`erminea emit-model-c`).**
  - Emits one header with zero `malloc`, zero `<stdio.h>`, and zero recursion containing `<prefix>_model_init`, `<prefix>_model_reset_volatiles`, `<prefix>_model_try_step`, `<prefix>_model_check_invariants`, fixed-size `<Prefix>ModelArena`, and `<prefix>_model_run_conformance`.
  - Replays every reachable transition against a caller-supplied SUT adapter and formats the shortest BFS counterexample trace on divergence.
- **`erminea.ermn` manifest entry.**

```lisp
(model "spec/kv_recovery.model.ermn"
  (out "generated/kv_recovery_model.h"))
```

See `spec/kv_recovery.model.ermn` and `verify_and_bench_kv.c` in [examples/erminea_kv](../examples/erminea_kv) for a complete working example.
