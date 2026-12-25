# Security policy and trust boundaries

English | [日本語](docs/ja/SECURITY.md)

Erminea is a compiler that produces formal proofs and static checks. This document defines each verification grade, lists every component in the trusted computing base (TCB), and explains how to report soundness or security bugs.

## 1. Verification grades and guarantees

| Input kind and feature | Verification method | Grade and guarantees |
| :--- | :--- | :--- |
| `*.spec.ermn` (`host_spec`, `prove-host`, `emit-host-c`, `emit-host-wasm`) | Bitwuzla `QF_BV`, `QF_ABV`, `QF_ABVFP`, and BFS | `smt_verified: true`. Checks 33-bit slice bounds, foreign-key ranges, all-path `(out ...)` initialization, `restrict` non-aliasing, procedure contracts, and `(law ...)` blocks. |
| `*.spec.sexp` (`spec`, `prove-actions`, `emit-actions-c`, `prove`) | Bitwuzla `QF_BV`, `QF_BVFP`, and BFS (per-action `proved`, `(bounded N)`, or `assumed`) | `proved` checks exhaustively, `(bounded N)` checks up to depth `N`, and `assumed` marks an unproved external boundary (checked with debug `ensures` asserts and rejectable via `--forbid-assumed`). |
| `*.lens.ermn` (`emit-lens-c`) | Bitwuzla `QF_ABV` | Experimental (`"experimental": true`, `"smt_verified": true`). Checks `alt` branch disjointness and full-consumption acceptance of `quotient` defaults. |
| `*.model.ermn` (`emit-model-c`) | Explicit-state BFS up to `max_states` | Experimental. Checks invariants and deadlock freedom over reachable states and generates a C11 SUT conformance runner. Fails if BFS exceeds `max_states`. |
| `*.ctrl.ermn` (`emit-ctrl-c`) | Structural static checks and optional `transitions` BFS | `"smt_verified": false` (`"verification": "structural_static"`). Checks LCA `hold` ordering, acyclic `on_fail` DAGs, and state-guarded accessors. Does not verify external C hook behavior. |

See [docs/LANGUAGE_GUIDE.md](docs/LANGUAGE_GUIDE.md), [docs/RFC-quotient-lens.md](docs/RFC-quotient-lens.md), and [docs/RFC-host-control-hsm.md](docs/RFC-host-control-hsm.md) for detailed semantics.

## 2. Trusted computing base and known limits

Proof results depend on the soundness of these components.

1. **Specification completeness.** SMT proofs show conformance to the written `requires`, `ensures`, and `invariant` formulas. They cannot detect omitted intent. `erminea probe` catches vacuous `requires`, some under-constrained `ensures`, and missing write determinism, though it is not complete.
2. **Compiler lowering and SMT solver.** AST translation, SMT-LIB2 emission, and C11/MLIR/WGSL codegen in `erminea-spec`, `erminea-ir`, `erminea-judge`, and `erminea-lens` belong to the TCB, along with the external `bitwuzla` binary (pinned to `0.11.1` with SHA-256 verification in CI).
3. **Persistent proof cache (`.erminea-cache/`).** The cache reuses `unsat` results keyed by a 128-bit hash. For security-critical checks and release gates, set `ERMINEA_NO_CACHE=1` to rerun Bitwuzla without cached entries.
4. **`assumed` actions and external C boundaries.** Without `--forbid-assumed`, `assumed` actions and external C calls remain unproved. Enable `--forbid-assumed` in production CI pipelines.
5. **Downstream toolchains and runtimes.** Execution of generated code depends on `clang`, LLVM/MLIR (`mlir-opt` and `mlir-translate`), the operating system, and GPU drivers (Vulkan and WebGPU).

## 3. Execution boundary for `erminea mcp`

`erminea mcp` rejects external shell execution (`build_cmd` and `bench_cmd` in `erminea_autotune_host` and `erminea_sync` with `autotune: true`) by default. Pass `--allow-exec` only when running trusted local clients that require live-application shell benchmarking.

Every `emit-*` command and `write_lockfile` refuses to overwrite files whose path contains `.spec.` or ends in `.ermn` or `.sexp`.

## 4. Reporting vulnerabilities and soundness bugs

Report the following issues privately through GitHub Private Vulnerability Reporting rather than public issues.

- **Soundness bugs.** Cases where Erminea returns `UNSAT` (proved) for an invalid specification or a procedure that has a counterexample.
- **Codegen bugs.** Generated C11, MLIR, Wasm, or WGSL that diverges from proved specification semantics, including memory safety bugs, undefined behavior, or dropped bounds checks.
- **Tooling boundary vulnerabilities.** Path validation bugs or command-execution bypasses in `erminea mcp`, manifest syncing, or the proof cache.

Submit reports at https://github.com/kw4r3n/erminea/security/advisories/new. Include a minimal `.ermn` reproducer, the `erminea` command, `bitwuzla --version`, the expected outcome, and the observed outcome. See [AGENTS.md](AGENTS.md) for architecture boundaries.
