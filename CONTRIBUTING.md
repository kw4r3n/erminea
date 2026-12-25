# Contributing to Erminea

English | [日本語](docs/ja/CONTRIBUTING.md)

Contributions to Erminea are welcome. Read the architectural invariants in [AGENTS.md](AGENTS.md) and the trust boundaries in [SECURITY.md](SECURITY.md) before opening a pull request.

## 1. Local toolchain setup

Match the CI environment defined in [.github/workflows/ci.yml](.github/workflows/ci.yml).

- Rust stable (`cargo` and `rustc`)
- `bitwuzla` `0.11.1` (official static release binaries for Linux, macOS, or Windows, or a system install)
- `clang` (for C11 and C++17 single-header builds and sanitizer tests)
- Optional tools `mlir-opt`, `mlir-translate`, and a Vulkan 1.3 ICD when running data-parallel CPU/GPU bundles or `erminea judge`

On Arch Linux or CachyOS, run the bootstrap script to install Bitwuzla and the MLIR tools.

```bash
./scripts/setup-toolchain.sh
./install.sh
erminea doctor
```

## 2. Engineering rules

- **Zero external `crates.io` dependencies.** Keep the Rust workspace 100% pure `std`. Do not add external crates or proc-macros to `Cargo.toml`.
- **Decidable SMT and zero allocation.** Do not add heap strings, growable collections, general recursion, mutual recursion, function pointers, or closures to core `host_proc`. Use the Sans-I/O patterns in [AGENTS.md](AGENTS.md) section 4 for requirements outside those bounds.
- **Canonical C11 single-header target.** Do not add new host-language backends for `host_spec`.
- **No defensive clamping.** Do not hide out-of-range failures with implicit `min` or `max` clamps. Express correctness with `requires` and `ensures` contracts.
- **Separate verification boundaries.** Keep `erminea-ctrl` (`"smt_verified": false`), `erminea-lens` (experimental `QF_ABV`), and `state_model` (explicit-state BFS) depending only on `erminea-spec` without mixing dependencies across `erminea-ir` or `erminea-judge`.
- **Japanese-first documentation workflow.** Update `README.ja.md` and `docs/ja/*.md` first, then synchronize the primary English docs (`README.md`, root `.md` files, and `docs/*.md`).

## 3. Verification checks before opening a PR

Run these checks on every pull request.

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
cargo build --release
./target/release/erminea check examples --fmt-check
```

If you edit documentation, the `docs_integrity` test runs as part of the workspace suite. You can also run it directly.

```bash
cargo test -p erminea-cli --test docs_integrity
```

## 4. Commit conventions and licensing

- Format commit messages with Conventional Commits (`<type>[optional scope][!]: <description>`).
- Contributions are accepted under the same `MIT OR Apache-2.0` dual license as the repository.
- When a PR changes specifications or performance behavior, record the exact commands and measurement or proof results in the PR body. See [docs/LANGUAGE_GUIDE.md](docs/LANGUAGE_GUIDE.md) for CLI details.
