# Erminea (`.ermn`) Language & CLI Reference

**Erminea** (*Mustela erminea*) is a zero-dependency formal specification, physical layout compiler, and hardware autotuner targeting header-only C11 (`-std=c11 -Wall -Wextra -Werror`) and MLIR/Vulkan compute kernels.

Every `.ermn` program cleanly separates **what the code computes and guarantees** (`*.spec.ermn`, proved exhaustively by Bitwuzla `QF_BV` / `QF_ABV` / `QF_ABVFP`) from **how data and loops map onto silicon** (`*.sched.ermn`, explored automatically by `erminea autotune-host`).

## 1. Installation & Quickstart

```bash
# Build release compiler and symlink ~/.local/bin/erminea
./install.sh

# Scaffold a new Bitwuzla-proved C11 + .ermn project
erminea init my_codec
cd my_codec
make prove      # Exhaustive Bitwuzla formal proof (cached in .erminea-cache/)
make run        # Emit C11 header, compile with clang -Werror, run self-tests
make autotune   # 2-stage physical layout + loop schedule autotuning
```

### Quick Integration into Existing Projects (`erminea init --embed` & `erminea sync`)

Inside any existing C/C++, Zig, Python, Rust, or Web repository:

```bash
# Scaffold `erminea.ermn` + starter spec without touching `Makefile` or `src/main.c`
erminea init --embed --template host --sync

# Other templates: `stateless`, `ctrl`, `bundle`
erminea init --embed --template bundle --name my_kernel --sync

# Regenerate all targets idempotently (atomic write, skips unchanged outputs)
erminea sync

# CI drift & proof gate (verifies proofs and byte-exact generated outputs)
erminea sync --check

# Re-run host layout + loop autotuning declared in `erminea.ermn`
erminea sync --autotune
```

Example `erminea.ermn` manifest (pure S-expression, zero external parser dependencies):

```lisp
(erminea_project my_app
  (forbid_assumed true)
  (host_c "spec/dsp.spec.ermn"
    (sched "sched/dsp.sched.ermn")
    (out "generated/dsp.h")
    (autotune (trials 5)))
  (host_c "spec/math.spec.ermn"
    (out "generated/math.h"))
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

`bundle` targets default to portable `-march=x86-64-v3` on `x86_64` (for both `<stem>_cpu.o` and `host_so`); override with `(cpu_arch "native")` or `(cpu_arch "none")` if needed.

Host wiring snippets:
- **C/C++**: `#include "generated/my_app_erminea.h"`
- **Zig**: `b.addTranslateC(.{ .root_source_file = b.path("generated/my_app_erminea.h"), ... })`
- **Python**: load the compiled `host_so` via `ctypes.CDLL`
- **Web**: `import { loadMyKernelWasm } from "./web/erminea/my_kernel_wasm.mjs"` or `createMyKernelWebGPU`

## 2. CLI Subcommands

| Command | Purpose |
| :--- | :--- |
| `erminea init [dir] [--embed] [--template standalone\|host\|stateless\|ctrl\|bundle] [--name <mod>] [--umbrella <hdr>] [--sync] [--force] [--json]` | Scaffold a standalone project or embed `erminea.ermn` + starter spec into an existing repository without clobbering `Makefile`/`src/main.c` |
| `erminea sync [dir_or_manifest] [--check] [--autotune] [--forbid-assumed] [--no-probe] [--json]` | Verify and idempotently regenerate all targets declared in `erminea.ermn` (`actions_c`, `host_c`, `host_wasm`, `ctrl_c`, `lens_c`, `umbrella_c`, `bundle`) or fail on drift (`--check`) |
| `erminea check [paths...] [--no-probe] [--fmt-check] [--forbid-assumed] [--json]` | Batch-discover and verify `*.spec.ermn`/`*.spec.sexp`, `*.ctrl.ermn`, `*.lens.ermn`, and `erminea.ermn` manifests in parallel (proofs + schedule check + `probe` + structural ctrl check + experimental lens `qf_abv` check + optional `fmt --check`) |
| `erminea probe <spec.ermn\|spec.sexp> [--json]` | Auto-detect `host_spec` vs `spec` and probe for vacuous `requires`, under-constrained `ensures` (including `(out ...)` multi-output procs), and determinism |
| `erminea fmt [--check] [--stdout] [--json] <files...>` | Lossless comment-, blank-line-, and `{ ... }`-preserving formatter gated by canonical AST equivalence |
| `erminea prove-host <spec.ermn> [sched.ermn] [--json]` | Prove all host table invariants, bounded loops, slice accesses, wire codecs, and `(out ...)` definite assignments via Bitwuzla |
| `erminea emit-actions-c <spec.ermn\|spec.sexp> <out.h> [--forbid-assumed \| --lock-assumed a,b] [--json]` | Prove protocols and discrete actions via Bitwuzla and emit a freestanding pure-C11 single header (SoA columns, state struct, and O(1) action functions) |
| `erminea emit-host-c <spec.ermn> [sched.ermn] <out.h> [--json]` | Prove and emit a zero-dependency, freestanding-compatible C11 single header (`sched.ermn` optional; canonical host target) |
| `erminea emit-ctrl-c <file.ctrl.ermn> <out.h> [--json]` | Structurally check a `.ctrl.ermn` lifecycle/policy control-plane spec and emit a freestanding C11 single header (`smt_verified: false`) |
| `erminea emit-lens-c <file.lens.ermn> <out.h> [--json]` | [Experimental] Prove a `.lens.ermn` bounded quotient lens via `QF_ABV` and emit a freestanding C11 bidirectional codec header |
| `erminea emit-host-wasm <spec.ermn> [sched.ermn] <out.wasm> [--json]` | Prove and compile a `single_owner` host spec to standalone Wasm SIMD128 plus `<out_stem>_wasm.mjs` ES Module loader |
| `erminea autotune-host <spec.ermn> [--out <sched>] [--trials N] [--no-loop-tune] [--header-out <out.h> [--build-cmd <cmd>] --bench-cmd <cmd> --metric <k1,...>] [--json]` | Run 2-stage layout (`aos` / `soa` / `groups`) + loop (`proc_schedule`) empirical autotuning (multi-trial median + IQR, synthetic C11 or live app) |
| `erminea canon-sexp <file.ermn> [--json]` | Lower `{ ... }` safe infix blocks to canonical S-expressions (1:1 syntax check) |
| `erminea prove-actions <spec.ermn> [--lock-assumed ... \| --forbid-assumed]` | Verify state-machine action transitions & invariants |
| `erminea emit-bundle <spec.sexp>` / `autotune` | Compile and autotune data-parallel SIMD CPU / Vulkan SPIR-V / Wasm / WebGPU kernels (emits `.h`, `.py`, `.rs`, `.wasm`, `.wgsl`, `.mjs`) |
| `erminea mcp [--allow-exec]` | Run zero-dependency JSON-RPC 2.0 MCP server on stdio (auto-detects `Content-Length:` and newline framing; `--allow-exec` enables external shell `build_cmd`/`bench_cmd`) |
| `erminea doctor` | Probe local toolchain (`bitwuzla`, `z3`, `clang`, `mlir-opt`, Vulkan ICD) |

Most spec-checking and codegen commands accept `--json` for structured machine-readable output.

### MCP Server Tools (`erminea mcp`)

`erminea mcp` implements `initialize`, `ping`, `tools/list`, `tools/call`, and ignores JSON-RPC notifications (requests without `id`). It exposes fourteen tools:

- `erminea_doctor` (`{}`)
- `erminea_prove_host` (`{ "spec_path": string, "sched_path"?: string }`)
- `erminea_prove_actions` (`{ "spec_path": string, "forbid_assumed"?: boolean, "lock_assumed"?: string[] }`)
- `erminea_probe` (`{ "spec_path": string }`)
- `erminea_emit_actions_c` (`{ "spec_path": string, "out_path": string, "forbid_assumed"?: boolean, "lock_assumed"?: string[] }`)
- `erminea_emit_host_c` (`{ "spec_path": string, "sched_path"?: string, "out_path": string }`)
- `erminea_autotune_host` (`{ "spec_path": string, "trials"?: integer, "no_loop_tune"?: boolean, "out_path"?: string, "header_out"?: string, "build_cmd"?: string, "bench_cmd"?: string, "metric"?: string | string[] }`)
- `erminea_canon_sexp` (`{ "path": string }`)
- `erminea_fmt` (`{ "paths": string[], "check"?: boolean }`)
- `erminea_init` (`{ "target_dir"?: string, "embed"?: boolean, "template"?: string, "name"?: string, "umbrella"?: string, "sync"?: boolean, "force"?: boolean }`)
- `erminea_sync` (`{ "path"?: string, "check"?: boolean, "autotune"?: boolean, "forbid_assumed"?: boolean, "no_probe"?: boolean }`)
- `erminea_check` (`{ "paths"?: string[], "no_probe"?: boolean, "fmt_check"?: boolean, "forbid_assumed"?: boolean }`)
- `erminea_emit_ctrl_c` (`{ "ctrl_path": string, "out_path": string }`)
- `erminea_emit_lens_c` (`{ "lens_path": string, "out_path": string }`)

> **MCP trust boundary note:** External shell execution (`build_cmd` and `bench_cmd` in `erminea_autotune_host` and `erminea_sync` with `autotune: true`) is disabled by default in `erminea mcp`. Start the server with `erminea mcp --allow-exec` only for trusted local clients that need live-application shell benchmarking.

## 3. Surface Syntax & `{ ... }` Safe Infix Blocks

Erminea's canonical AST is S-expressions, augmented with deterministic `{ ... }` Pratt infix blocks inside expression positions (`requires`, `ensures`, `let`, `var`, `set_var`, `set_out`, `set_col`, `set_fk`, `when`, `if_stmt`, `return`, `set_slice`, `write_u*_le/be`, `copy_slice`, `fill_slice`, `call`).

### Operator Precedence (Highest to Lowest)

1. Atoms, literals (`42`, `0xFF`, `1.5`, `'A'`, `'\x1B'`, `"pattern"`), indexing `col[idx]` / `slice[idx]` / `ForeignTbl.field[idx]`, calls `fn(a, b, c)`, unary `-x`, `!x`, `~x`
2. Multiplicative: `*`, `/`, `%` (left-associative)
3. Additive: `+`, `-` (left-associative)
4. Bitwise & Shifts: `<<`, `>>`, `&`, `^`, `|` (**non-chaining across distinct operators** — mixing `&` and `+` or `&` and `|` without parentheses is a compile error, eliminating C operator-precedence bugs)
5. Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=` (non-chaining)
6. Logical AND: `&&` (left-associative)
7. Logical OR: `||` (left-associative)
8. Logical Implication: `==>` (right-associative, lowers to `(=> a b)`)

Inspect the exact canonical lowering at any time with:

```bash
erminea canon-sexp spec/my_module.spec.ermn
```

## 4. Host Tables, Foreign Keys, and Contexts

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

- **Modular includes `(include "path/to/file.ermn")`**: Supported across `spec`, `host_spec` (top level and inside `(single_owner ...)` / `(protocol ...)` blocks), `schedule`, and `host_schedule` files (resolved relative to the including file with cycle detection).
- **Scalar types**: `u8`, `u16`, `i16`, `u32`, `u64`, `i32`, `i64`, `f32`, `f64` in `host_spec`; data-parallel `spec` kernel columns support 32-bit-stored `f32`, `i32`, `u32`, `i16`, `u16`, `u8`, and `bool` (not 64-bit `u64`/`i64`/`f64`), with `unpack_u8(word, lane)` and `pack_u8x4(r, g, b, a)` byte-lane intrinsics.
- **Domain types `(enum ...)`, `(bitflags ...)`, and closed `(range lo hi)`**: Declared domains (`(field kind u8 (enum State))`, `(field flags u8 (bitflags Flags))`) and closed scalar intervals (`(field cell_x i32 (range 0 1073741823))`, requiring `lo <= 0 <= hi` so zero-initialized tables remain sound) are proved on every `(set_col ...)`, checked via C11 `assert` on host setters, and assumed on column reads to eliminate defensive clamping. Top-level `(const ...)` bounds are resolved in a prior pass regardless of declaration order, integer constants used as `f32` range bounds must be exactly representable in `f32`, and `(range ...)` must fit any co-declared `(enum)`, `(bitflags)`, or `(fk)` bounds (`(protocol ...)` steps cannot write `(range ...)` fields because raw pointer views cannot enforce them).
- **Named constants `(const <NAME> <scalar_ty> <val_expr>)`**: Declared at `host_spec` or `single_owner` scope (e.g., `(const ACT_SPLIT_RIGHT u8 2)`, `(const ASCII_ESC u8 '\x1B')`), resolved symbolically in Bitwuzla and exported as `#define <SPEC>_<NAME>` in C11.
- **`(protocol ...)` + `(single_owner ...)` coexistence**: A single `host_spec` may declare both lock-free atomic `(protocol ...)` state machines and zero-atomic `(single_owner ...)` fast-path tables (including `(kernel_bridge ...)` bindings).
- **Stateless pure-procedure `host_spec` modules**: Pure byte-slice / wire-codec libraries that do not own table columns may omit `(table ...)` and `(target ...)` (or write `(target none)`). Generated C11 `static inline` functions take no dummy table pointer (`#define <SPEC>_STATELESS 1`), and `sched.ermn` may either omit `(layout ...)` (keeping only `(proc_schedule ...)` loop directives) or be omitted entirely on `erminea emit-host-c <spec.ermn> <out.h>`.
- **Disjoint `(read ...)` and `(write ...)` frames**: Listing a column in `(write col_a)` grants both read (`col_a[idx]`) and write (`(set_col col_a idx val)`) access under a single `* restrict` pointer. Listing the same column in both `(read ...)` and `(write ...)` is rejected (`RestrictAliasingViolation`).
- **Foreign-key columns `(fk <ForeignTable>)`**: Reading `src_lfo[idx]` yields a value constrained to `< ForeignTable.cap`, enabling Bitwuzla to prove zero-branch indexing `LfoBank.lfo_val[lid]` and `(set_fk VoiceBank cutoff_mod vid val)`.

## 5. Bounded Imperative Procedures `(proc ...)`

Procedures inside `(single_owner ...)` compile to two `static inline` C11 functions only after Bitwuzla proves every safety and postcondition obligation (`UNSAT`):

- `<spec>_req_<name>(...)` -> `bool`: Pure, non-aborting precondition predicate over `uint32_t` lengths and `const` pointers (omits `(out ...)` parameters; rejects `NULL` non-empty slices and evaluates `(requires ...)` cleanly so C11 host boundaries never duplicate magic-number bounds).
- `<spec>_proc_<name>(...)` -> `<ret_c>`: Formally proved zero-overhead kernel (asserts `<spec>_req_<name>(...)` in debug builds).

### 5.1 Parameters, Return Types & Contracts

- Value parameters: `(x u32)`, `(gain f32)`, `(flag bool)`
- Read-only borrowed slices: `(pkt (slice u8 pkt_len))` paired with `(pkt_len u32)` -> `const uint8_t * restrict _v_pkt`
- Mutable borrowed slices: `(out_buf (mut_slice u8 out_cap))` paired with `(out_cap u32)` -> `uint8_t * restrict _v_out_buf`
- Multi-output scalar pointers: `(next_pos (out u32))` -> `uint32_t * restrict _out_next_pos`, `(ok (out bool))` -> `bool * restrict _out_ok`
- Return types: `(returns <scalar_ty>)`, `(returns bool)`, or `(returns void)` (`bool` is supported for `proc` value params, `(out bool)`, `(returns bool)`, and `let`/`var` bindings, while table columns and `slice`/`mut_slice` elements remain fixed-width numeric scalars)
- Contracts: `(requires { ... })` and `(ensures { ... })` (in non-void procedures, `result` refers to the return value).

### 5.2 Statements & Expressions

- Bindings & mutation:
  - `(let name <ty> <expr>)` — immutable scalar binding
  - `(var name <ty> <expr>)` — mutable local register, updated via `(set_var name <expr>)`
  - `(set_col <field> <idx_expr> <val_expr>)` — primary table column write (bounds & FK-range proved)
  - `(set_fk <ForeignTable> <field> <idx_expr> <val_expr>)` — foreign table write (bounds-proved)
  - `(set_out <out_param> <val_expr>)` — write to `(out <scalar_ty>)` parameter
- Slice & wire operations (all byte/element offsets proved in `33-bit` arithmetic so `off + width <= len` cannot wrap in 32-bit C):
  - `(set_slice <mut_slice> <idx_expr> <val_expr>)`
  - `(write_u8 <ms> <off> <v>)`, `(write_u16_le|be ...)`, `(write_u32_le|be ...)`, `(write_u64_le|be ...)`
  - `(copy_slice <dst_ms> <dst_off> <src_slice_or_ms> <src_off> <len>)` (`memcpy` with `len == 0` guard)
  - `(fill_slice <dst_ms> <dst_off> <len> <val>)`
- Pure expressions inside `{ ... }`:
  - Indexing: `col[idx]`, `slice[idx]`, `ForeignTable.field[idx]`
  - Wire readers: `read_u8(s, off)`, `read_u16_le(s, off)`, `read_u32_le(s, off)`, `read_u64_le(s, off)` (and `_be` big-endian variants; works on both `slice` and `mut_slice` for round-trip `ensures` specifications!)
  - Byte-slice string predicates (bounds-proved & expanded byte-exact in Bitwuzla `QF_ABV`): `eq_bytes(s, off, len, "...")`, `eq_ascii_ci(s, off, len, "...")`, `starts_with(s, off, "...")`, `starts_with_ci(s, off, "...")`
  - Casts & math intrinsics: `to_u8(x)`, `to_u16(x)`, `to_i16(x)`, `to_u32(x)`, `to_i32(x)`, `to_u64(x)`, `to_i64(x)`, `to_f32(x)`, `to_f64(x)`, `abs(x)`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)` (supports all host scalar types)
  - Expression-level local bindings: `{ let x = expr in body }` (lowers to `(let ((x expr)) body)`)
- Control flow & modular calls:
  - `(when { cond } <stmts...>)`
  - `(if_stmt { cond } (then <stmts...>) (else <stmts...>))`
  - `(cond ({ c1 } <stmts...>) ({ c2 } <stmts...>) [(else <stmts...>)])` (desugars to flat `if / else if / else` chains in C11)
  - `(match <expr> (<pat> <stmts...>)+ [(else <stmts...>)])` (integer/enum dispatch with duplicate-pattern rejection and `line:col` diagnostics)
  - `(for <iv> <start_expr> <end_expr> [(max_iters K)] [(invariant { ... })] <stmts...>)`
  - `(break)` and `(continue)` inside `(for ...)` loops (verified across both unrolled `(max_iters K)` and inductive `(invariant { ... })` loops)
  - `(return <expr>)` or `(return)` in `void` procedures
  - Compositional DAG calls (callees verified once, instantiated via `requires`/`ensures` contracts at call sites):
    - `(call <callee> arg1 arg2 ...)` (for `void` procedures)
    - `(let res <ty> { <callee>(arg1, arg2, ...) })` / `(var res <ty> { <callee>(...) })`
    - `(set_var res { <callee>(...) })` / `(set_out <out_param> { <callee>(...) })`

### 5.3 Multi-Output `(out <scalar_ty>)` Definite Assignment & Aliasing Rules

Erminea enforces C#-style definite assignment in Bitwuzla plus C11 `restrict` safety:

1. **No uninitialized caller observation**: Every return path (including early error returns) must assign every `(out ...)` parameter via `(set_out ...)` or forwarding to a callee's `(out ...)` slot (`out_uninitialized_on_return:<name>`).
2. **No read before write**: Reading `<out_param>` in an expression before initialization fails `out_read_uninitialized:<name>`. `(out ...)` parameters are forbidden inside `(requires ...)` and unrestricted inside `(ensures ...)`.
3. **Disjoint `restrict` targets**: Passing two `(mut_slice ...)` or `(out ...)` arguments backed by the same variable to a call is rejected statically (`RestrictAliasingViolation`).

## 6. Physical Schedules (`.sched.ermn`) & 2-Stage Autotuning

A `.sched.ermn` file binds physical column layout and per-procedure loop directives without touching `.spec.ermn`:

```lisp
(host_schedule my_module_tuned
  (layout MyModuleTable
    (mode (groups
      (g_hot  key_hash tag flags value hits)
      (g_cold audit_seq audit_ts))))
  (proc_schedule probe_4way     (unroll 4) (vectorize off))
  (proc_schedule decay_all_hits (unroll 4) (vectorize force)))
```

- **Layout modes**: `aos` (row-major struct array), `soa` (one contiguous array per field), or `(groups (<group_name> <field>+) ...)` (hybrid hot/cold AoS-of-subsets + 1-field SoA columns).
- **Loop directives**: `(proc_schedule <proc_name> (unroll 0|1|2|4|8|16) (vectorize auto|force|off))` emits `#pragma clang loop` unroll and vectorization hints on generated C11 loops.
- **2-Stage `autotune-host`**:
  - Runs multi-trial measurements (`--trials N`, in `1..=31`, default `5`) and ranks candidates by **median** score with **interquartile range (IQR)** spread reporting to filter OS scheduling jitter.
  - **Stage 1** benchmarks the synthesized physical memory layouts (`aos`, `soa`, `hot_cold_2way`, `hot_soa_cold_packed`, `pass_clusters`, `primary_read_fused`).
  - **Stage 2** freezes the winning Stage-1 layout and benchmarks loop schedules (`u2_auto`, `u4_split_simd` disabling vectorization on early-return search loops while vectorizing bulk loops, and `u8_ilp`), asserting `erminea_bench_sink` / `checksum_u64` invariance across every candidate.

## 7. Data-Parallel Kernel Extensions (`spec`)

- **Narrow integer columns & byte packing**: `spec` tables accept `u8`, `u16`, `i16`, and `bool` columns alongside `f32`/`i32`/`u32`, plus `(unpack_u8 word lane)` (lane `0..=3`) and `(pack_u8x4 r g b a)` byte-packing primitives.
- **Multi-output reductions**: A kernel may declare multiple `(reduce <op> <expr>)` clauses. Generated C11, Wasm, and WebGPU bundles size `out_steps` by `tile_steps * num_reduces`.
- **Reusable kernel templates**: `(kernel_template <tpl> (<p1> ...) <clauses...>)` and `(instantiate_kernel <kname> <tpl> (<a1> ...))` stamp out typed kernels with positional parameter substitution.
- **Zero-copy multi-stage pipelines**: `(pipeline <name> (table <T>) (steps <k1> <k2> ...))` emits `erminea_<spec>_pipeline_<name>(...)` helpers in C11 `<spec>_bundle.h`, Wasm `_wasm.mjs`, and WebGPU `_webgpu.mjs` (recording all stages inside one `GPUCommandEncoder` with no intermediate CPU readback).
- **Multi-workgroup WebGPU scan/compact**: Scan/compact kernels always dispatch the 3-pass `scan_wg_local` -> `scan_wg_spine` -> `scan_wg_scatter` pipelines (works for both single and multiple workgroups).

## 8. Host Boundary Design Patterns (Keeping `.ermn` Decidable & Zero-Alloc)

Erminea intentionally excludes **heap-allocated strings/collections**, **general/mutual recursion**, and **function pointers/closures** so every obligation remains inside Bitwuzla's fast, quantifier-free `QF_BV` / `QF_ABV` / `QF_ABVFP` decision procedures with zero runtime allocation. When an application needs dynamic growth, callbacks, or tree traversal, structure the boundary using **Sans-I/O companion C11 headers wrapping `.ermn` kernels from the outside**:

| Capability Needed | Why Excluded from Core `.ermn` | Idiomatic `.ermn` + C11 Host Pattern |
| :--- | :--- | :--- |
| Growable strings & dynamic containers | Heap separation logic & OOM paths break `QF_ABV` decidability and zero-alloc invariants | Write indexing, probing, and escaping over `(mut_slice u8 out_cap)` or `(cap dynamic)` tables; return `NEED_GROW` + `required_cap` via `(out u32)` and `realloc` in a thin C11 wrapper |
| Callbacks, hooks & plugin dispatch | Unknown callee write frames & contracts break modular SMT proofs | Dispatch intra-module variants statically via `(enum ...)` + `(match ...)`; return action command tags + payload scalars via `(out ...)` for the C11 host loop to invoke external callbacks |
| Recursive grammars & tree walks | Unbounded call stacks require quantifiers/ranking functions and risk stack overflow | Use bounded `for` loops with explicit cursor progression and fixed `MAX_DEPTH` counters/arrays, proving `O(1)` stack usage and fail-closed depth rejection simultaneously |
| Raw buffer handoff or external C math | Arbitrary C side effects invalidate frame conditions | Use `(protocol ... (lease ... (c_abi "...")))` for pinned raw-pointer FFI slices; if pure external C helpers are ever bridged, isolate them behind explicit `requires`/`ensures` contracts with debug `assert` traps |

### Example: Sans-I/O Growable Buffer Wrapper in C11

Keep memory allocation in a 15-line C11 helper while proving all cursor arithmetic, escaping, and NUL-termination inside a stateless `.ermn` procedure:

```c
/* Companion C11 wrapper using single-header `erminea_u8_slice` / `erminea_u32_slice_len` / `erminea_u32_mut_cap` + `<spec>_req_<proc>` (`#define MY_CODEC_STATELESS 1`) */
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
            !my_codec_req_encode_bounded((const uint8_t *)raw, n32, (const uint8_t *)(*buf), cap32)) return false;
        status = my_codec_proc_encode_bounded((const uint8_t *)raw, n32, (uint8_t *)(*buf), cap32, &out_len, &needed);
    }
    return status == MY_CODEC_STATUS_OK;
}
```

## 9. Host Lifecycle & Policy Control Plane (`.ctrl.ermn` & `<spec>_try_<proc>`)

### Fail-Closed `<spec>_try_<proc>` Wrappers

Every `host_spec` procedure emitted by `erminea emit-host-c` now includes a companion `static inline bool <spec>_try_<proc>(..., [<ret_ty> * restrict _ret_out])` wrapper alongside `<spec>_req_<proc>` and `<spec>_proc_<proc>`:

- Checks every `(out ...)` pointer is non-`NULL` and evaluates `<spec>_req_<proc>(...)` first.
- On failure, returns `false` without mutating outputs or triggering `assert`.
- On success, executes `<spec>_proc_<proc>(...)`, writes `*_ret_out` when non-`NULL` (for scalar returns), and returns `true`.

### Structural Control-Plane Generator (`crates/erminea-ctrl`, `emit-ctrl-c`)

`erminea-ctrl` depends only on `erminea-spec` and stays outside the Bitwuzla SMT trust boundary (`"smt_verified": false`, `"verification": "structural_static"`). Pure S-expression `.ctrl.ermn` files (no `{ ... }` infix expressions) compile to freestanding C11 single headers (`<stdbool.h>`, `<stddef.h>`, `<stdint.h>` only) with `-Wall -Wextra -Werror -Wswitch -Wpedantic` cleanliness:

- `(env <CEnvType>)`, `(enum ...)` / `(extern_enum ...)`, and inherited exhaustive `(policy (<field> <ty>) ...)` tables.
- Orthogonal `(region <Name> (initial <State>) ...)` trees with acyclic cross-region `(on_enter (reset <region>...))`.
- Leaf-only `(params ...)` (max 64 B) overlaid in per-region `union`s with state-guarded `<prefix>_as_<state>[_mut]` accessors.
- `(scope (enter ...) (exit ...))` and `(hold <tok> <ty> (acquire ...) (release ...) (on_fail <Fallback>))` generating exact LCA unwind/acquire order, transitive `on_fail` DAG validation, and state-guarded `<prefix>_held_<tok>` accessors (`NULL` outside the owning state).
- `(preempt <Name> (when <c_pred_fn>) ...)` with `<PREFIX>_ERR_PREEMPTED` transition locking to prevent ghost state updates beneath an active preemption.
- Optional `(transitions (trans <name> (from <S>) (to <D> | (reenter))) ...)` checked by `erminea_spec::check_protocol` BFS for reachability and deadlocks (or LCA-exact implicit `<prefix>_goto_<state>` helpers when omitted).
- `(watch_key <name> <ty> (read <fn>) (on_change <fn>))` hooks synchronized on transitions and `<prefix>_reconcile`.
- Optional `#ifdef <PREFIX>_TRACE` fixed 64-entry ring buffer for transition flight recording.

## 10. Experimental Bounded Quotient-Lens Codecs (`.lens.ermn`, `emit-lens-c`)

`erminea-lens` depends only on `erminea-spec` and is reported separately in `erminea check` under `lenses` with `"experimental": true` and `"verification": "qf_abv_disjoint_and_quotient"` (`"smt_verified": true`). Bitwuzla verifies `QF_ABV` branch disjointness for every `(alt ...)` pair and exact default acceptance for every `(quotient ...)`.

- **Core combinators** (pure S-expression `.lens.ermn`): endian scalars (`u8`, `i8`, `u16_le`/`be`, `i16_le`/`be`, `u32_le`/`be`, `i32_le`/`be`, `u64_le`/`be`, `f32_le_finite`, `f64_le_finite`), bounded ranges (`u8_in`, `u16_le_in`, `u32_le_in`, ...), `(as_enum ...)` / `(as_bitflags ...)`, `(const_bytes ...)` / `(bytes_hex ...)` / `(const_u*)`, `(bytes N)`, `(array K elem)`, `(pad_bytes ...)`, `(quotient sub (default ... | default_hex ...))`, `(align_pad 2|4|8 (fill u8))`, `(seq ...)`, `(dep_slice ...)`, `(dep_array ...)`, `(length_prefixed ...)`, `(alt (branch ...) ...)`, and 0-byte `wire_offset` markers.
- **Generated freestanding C11 header** (`<stdbool.h>`, `<stddef.h>`, `<stdint.h>`, `<string.h>` only):
  - PascalCase word deduplication removes redundant module prefixes from C11 type names (e.g. `ClapState`, `WalFrameRecord`, `VrIpcPacket`, `WavRiffFile`) while preserving `#define` macro names.
  - Constant-tag `alt` branches lower to inline `switch` statements, word-sized `ConstBytes` (`1 | 2 | 4 | 8` bytes) use integer reads/writes, and fixed-size prefixes/arrays hoist bounds checks (`_parse_uchk_impl` / `_validate_uchk_impl`).
  - API functions: `*_parse_prefix`, `*_parse_exact`, `*_measure`, `*_emit`, `*_canon_in_place`, `*_canon_exact_in_place`, `*_canon`, `*_eq`, and `*_try_*` wrappers. Lenses containing `wire_offset` also emit `*_emit_marked` and `*_try_emit_marked` to record byte offsets without hardcoding positions in C11.
- **`erminea.ermn` manifest entry**:

```lisp
(lens_c "spec/wal_frame.lens.ermn"
  (out "generated/wal_frame.h"))
```

See [RFC-quotient-lens.md](RFC-quotient-lens.md) for the full theoretical model and ABI contract.
