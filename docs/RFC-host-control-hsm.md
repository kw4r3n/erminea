# RFC: Host control plane (`ctrl_hsm`, named HSM with `hold` lifetimes to C11 single header)

English | [日本語](ja/RFC-host-control-hsm.md)

- **Status:** Adopted (v0.1 minimal core, `crates/erminea-ctrl` and `<spec>_try_<proc>`)
- **Date:** 2026-12-22
- **Crates and commands:** `crates/erminea-ctrl` (`erminea emit-ctrl-c`, `erminea check`, `erminea fmt`, MCP `erminea_emit_ctrl_c`) and `<spec>_try_<proc>` wrappers in `host_proc_c.rs`
- **External dependency budget:** `0` crates (100% pure-`std` Rust, freestanding C11 single-header output)

## 1. Background and core problem

Erminea (`.ermn`) proves single-call data transforms (tables, bounded byte slices, SIMD/GPU compute kernels) and single-table cross-thread buffer leases (`(protocol ... (lease ...))`) using Bitwuzla (`QF_BV`, `QF_ABV`, and `QF_ABVFP`), compiling them to zero-allocation C11 single headers.

Real applications (terminal emulators, multimedia and GUI tools, daemons) also need a host control plane that Erminea intentionally excludes to keep SMT decidable. That control plane handles event-driven mode transitions, OS handle/IME/cursor lifetimes across ticks, and many-to-many command dispatch.

Even when AI agents write the code, hand-written C11 control planes hit two bottlenecks.

1. **Collapsing information density.** With $N$ modes, $M$ events, and error unwind paths, procedural C11 scatters independent state flags and cleanup logic across thousands of lines of $O(N \times M)$ branches. Each change fills agent context and invites missed flag resets.
2. **Cross-tick resource bugs.** Compiler scope cleanup attributes (`__attribute__((cleanup))`) only cover one stack frame. They cannot stop leaked or double-freed handles stored in a `struct` across event loops, soft locks from illegal flag combinations, or runtime `assert` crashes from forgetting to check `<spec>_req_<proc>`.

### Strict non-duplication rule

To avoid reinventing a general-purpose language, the control layer excludes everything Erminea already handles.

- The control layer has zero arithmetic, zero bitwise operations, zero array or slice indexing, zero string manipulation, and zero heap allocation.
- Data reads, writes, and guards are delegated to external pure C guard functions (including Erminea's `<spec>_req_<proc>`) and leaf action functions.

## 2. Why named HSM with `hold` lifetimes

Among candidate models, a named hierarchical state machine (HSM) with state-scoped resource bindings (`hold`) best fits C11 single-header generation.

| Candidate | Decision and rationale |
| :--- | :--- |
| **Classical Prolog** | Rejected. Implicit DFS order dependence, dynamic heap terms, and silent `false` failures conflict with compile-time safety and zero-allocation C11. |
| **Datalog and decision tables** | Partial adoption. Termination and compact multi-way dispatch are useful, so only exhaustive, conflict-checked dispatch ideas are carried over rather than a runtime VM. |
| **Sequential synchronous languages** (`Blech`, `Esterel` style `loop`/`await`/`abort`) | Rejected as core. Interlocking UI modes turn into nested `abort` puzzles, and anonymous `pc` wait points hurt hot reload and tracing. Linear sequences can later desugar to numbered substates if ever needed. |
| **Named HSM with `hold`** | Adopted. One event causes at most one transition per region, guaranteeing $O(1)$ termination without loop analysis. Compile-time lowest common ancestor (LCA) computation prevents `hold` leaks and double frees. Named states align with `-Wswitch` auditing and flight-recorder traces. |

## 3. Initial design set (pre-A/B baseline)

Before empirical A/B pruning, the initial draft proposed six constructs. Section 6 lists the minimal subset actually adopted.

1. **`state <Name> [(params (<p> <ty>) ...)]`.** Nested named states. Transitions to states with `params` must pass initial values. Exclusive sibling `params` overlay inside a C11 `union` to save memory and prevent stale values.
2. **`hold (<tok> (<acquire_fn> ...)) [(valid (<pred_fn> <tok>))] (release (<release_fn> ... <tok>)) [(on_fail (goto <FallbackState> ...))]`.** Resources or cleanup hooks tied to a state and its descendants. Transitions unwind to the LCA inside-out; failed `valid` checks unwind already-acquired outer holds and jump to `on_fail`.
3. **`region <Name>`.** Orthogonal logical state machines evaluated sequentially on a single thread. Disjoint write-target declarations catch conflicting concurrent mutations at compile time.
4. **`on <event_expr> [(when <guard_expr>)] [(do <calls...>)] [(goto <State> ...) | (reenter)] [(emit_cmd <Cmd> ...)]`.** Event transitions, including `(reenter)` self-transitions to recycle holds and static checks requiring `<spec>_req_<proc>` guards before calling verified procs.
5. **`(emit_cmd <Cmd> ...)` and `(on_cmd (<cmd> ...) ...)`.** One-hop bounded command handoff to close a menu, release its holds, and dispatch a follow-up action without re-entrant loops.
6. **Future candidates (v0.2+).** `ctrl_pool (cap N)` generational slot pools and SMT-checked `dispatch` decision tables.

## 4. C11 single-header model and boundary disciplines

### Generated C11 artifacts

- **Public state `enum` and fixed-size `Ctrl` struct.** Zero heap allocation and zero function pointers. Host rendering code can `switch` on the public `enum` so `-Wswitch` catches missing UI modes.
- **`<name>_shutdown(&ctrl, contexts...)`.** Unwinds all live `hold` tokens inside-out from any active nested state on shutdown.
- **`#ifdef <NAME>_TRACE` flight recorder.** Optional 64-entry fixed ring buffer recording `(tick_seq, region_id, from_state, event_id, to_state)` with string state names.

### Four boundary disciplines

1. **Cross-thread boundaries.** `region` safety covers one OS thread only. Never share `Ctrl` structs with real-time audio threads or blocking I/O workers. Connect them through verified fixed SPSC ring buffers or snapshots.
2. **Coalesced signals vs fixed FIFO queues.** Separate overwritable flags (resize, timers) from lossless fixed FIFO queues with backpressure (paste text, IPC, `SIGCHLD`) at the input boundary.
3. **Hot reload and cold restore.** Persist only Erminea data tables, never binary dumps of `Ctrl`. Rebuild the control plane from `initial` or a named checkpoint state.
4. **Unstructured text configs (JSON, TOML).** Parse outside both Erminea and the control plane into flat offset token tables (like `jsmn`) before running verified logic.

## 5. Evaluation against a C11 and SDL3 terminal emulator host

Applying the model to a real C11 and SDL3 terminal emulator host revealed concrete failure modes in hand-written state flags.

### 5.1 UI modal hierarchy, IME lifetime, and pointer control

The hand-written host tracked confirmation dialogs, context menus, quick selection, tab renaming, command palettes, search bars, prefix key mode, and divider dragging with independent booleans.

- **Inconsistent modal resets.** Window-close reset other overlays to `false`, while quit, context-menu close, and middle-click tab close missed several resets, allowing hidden overlays to reappear after cancelling confirmation.
- **Leaked IME preedit composition.** Without exit hooks, the renderer compared four shadow booleans before drawing, missing tab renaming and command palette. Closing them with an outside click skipped IME cancellation and leaked preedit text into the pane underneath.
- **Duplicated command dispatch.** Forwarding menu selections required two pending action variables and roughly 60 lines of duplicated switch arms.

Replacing those flags with two orthogonal regions (modal hierarchy and pointer control) plus state-scoped IME and cursor `hold` entries collapses the logic into roughly 80 lines without shadow variables.

### 5.2 Small headless testbeds

Two focused modules served as unit-testable v0.1 targets before refactoring the full UI loop.

1. **Config file watcher.** Holding an `inotify` FD and parent directory watch descriptor in a parent state while using `(reenter)` in a child state to safely rebind symlink target watches (roughly 50 lines).
2. **Non-blocking pane PTY teardown.** Replacing a 30 ms synchronous UI-thread sleep loop with a fixed 64-slot `Live -> GracefulTerm (30 ms deadline) -> ForceKill -> Empty` progression.

## 6. Adopted subset and pruned ideas (after 2026-12-23 blind A/B tests)

Two blind single-pass A/B evaluations on the C11 and SDL3 terminal emulator host (adding a help sheet UI mode, and a three-level `inotify` parent-directory watcher with deletion recovery and zero-FD pause/resume) drove the final minimal design.

### Adopted

- **`crates/erminea-ctrl` (depends only on `erminea-spec`, `"smt_verified": false` / `structural_static`).** Supports `env`, `enum`/`extern_enum`, inherited `policy` tables, orthogonal `region` trees, leaf `params` (`union`), `scope`/`hold` (automatic LCA unwind, transitive `on_fail` DAG checks, state-guarded `_held_*` accessors), `preempt` (`ERR_PREEMPTED` locks), `transitions` BFS and LCA-exact implicit `goto_*`, `watch_key`, and `#ifdef <PREFIX>_TRACE`.
- **Fail-closed `<spec>_try_<proc>` wrappers.** Added to `host_proc_c.rs` to combine `(out ...)` `NULL` checks and `<spec>_req_<proc>` evaluation in one helper.
- **Measured host impact.** The UI control spec used 4 regions, reduced hand-written `.open` flags from `46` to `0`, passed `7/7` `-Werror -Wswitch` checks, and bounded 3 reconcile loops. The config watcher spec modeled `Active`, `WaitParent`, `Watching`, and `SplitSymlink` `hold` lifetimes cleanly.

### Pruned from the draft

- **`on <event>` and `<name>_tick` DSL.** Cut to avoid duplicating C11 `SDL_Event` switching and to let `-Wswitch` check the public state `enum` directly.
- **`{ ... }` expressions and `<spec>_req_<proc>` dataflow tracking.** Cut to preserve non-duplication; delegated to `<spec>_try_<proc>`.
- **`emit_cmd` and `on_cmd` handoff.** Cut because a shared host action dispatcher removed 86 lines directly.
- **`ctrl_pool (cap N)`.** Deferred because fixed 64-slot PID reapers and Erminea `session_lease` tables already cover it.
