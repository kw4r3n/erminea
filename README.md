# Erminea

**Erminea**（CLI: `erminea`、仕様拡張子: `.ermn` / 後方互換 `.sexp`；学名 *Mustela erminea*［オコジョ］由来）は、人間と AI が監査・合成する**純粋仕様・離散状態不変条件・C FFI ホスト Lease & `AoS ⇄ SoA` 物理レイアウト分離層**と、シリコンの物理限界（Roofline）まで変形し尽くす**異種計算スケジュール層（MLIR / WGSL / C11 単一ヘッダ）**を分離し、その間を **Bitwuzla SMT 形式証明（`QF_BV` / `QF_BVFP` / `QF_ABVFP`）と実機計測**で繋ぐゼロ依存コンパイラ・検証基盤です。

外部 crates.io 依存を **完全にゼロ（100% Rust `std` のみ・proc-macro ゼロ）** に保っており、128-bit 永続 SMT 証明キャッシュ（`.erminea-cache/`）と `mold` リンカにより、全 72 テストのワークスペース検証が約 **1.4 秒**で完了します。

## 主要機能

1. **ホスト層 `AoS ⇄ SoA ⇄ Groups` 物理メモリ分離 & C FFI Lease 検証（`erminea prove-host` / `emit-host-c` / `emit-host-rust` / `emit-host-wasm`）**:
   - **マルチスレッド非同期リング & C FFI Lease（`(protocol ...)`）**: `(context ... (forbid alloc lock syscall))` によるスレッド実行制約、`(lease ... (pin buf len) (c_abi "..."))` による生ポインタ固定期間の排他性、古い世代の自動回収（`ERMN_STEP_STALE_RECLAIMED`）、および無制限帰納安全性・デッドロックフリー性を Bitwuzla `QF_BV` で証明し、`<stdatomic.h>` + `alignas(64)` 単一ヘッダ C11 を生成します。
   - **単一スレッド超ホットパス向けゼロ Atomic レイアウト分離（`(single_owner ...)`）**: `(protocol ...)` と同一 `host_spec` 内に共存可能で、`u8`/`u16`/`i16`/`u32`/`i32`/`u64`/`f32` カラム群（固定 `(cap N)` および `(cap dynamic)`）、`(include ...)`、`(enum ...)`、`(bitflags ...)`、`{ let x = ... in ... }`、`abs`/`clamp`/`(match ...)` に対応します。C11 単一ヘッダ、ゼロ依存 Rust モジュール（`emit-host-rust`）、および Wasm SIMD128 + ES Module（`emit-host-wasm`）へ出力できます。
2. **3 階層段階的検証（`proved` / `(bounded N)` / `assumed`）+ 仕様プローブ & 開発ツール（`probe` / `fmt` / `mcp`）**:
   - `(action ...)` ごとに完全証明 `proved`・有界検査 `(bounded N)`・外部 C 境界 `assumed`（`#ifndef NDEBUG` 実行時 `ensures` アサーション自動生成 + `--lock-assumed` / `--forbid-assumed`）を指定可能です。
   - `erminea probe <spec>` で空虚な `requires`・制約不足 `ensures`・決定性を SMT 検出し、`erminea fmt` でコメント・`{ ... }` を保持したまま正規 AST 等価性付きで整形します。
   - `erminea mcp` は `Content-Length:` / 改行区切りの両フレームを自動判定するゼロ依存 JSON-RPC 2.0 MCP サーバーです。主要コマンドは `--json` 出力に対応します。
3. **128-bit コンテンツハッシュ SMT 証明キャッシュ（`.erminea-cache/smt_proof_cache.tsv`）**:
   - ソルバ種別・バージョン・SMT2 クエリの 128-bit ハッシュをキーに `unsat` 証明義務を永続キャッシュし、26 アクション規模の `QF_ABVFP` 検証を `11.3 s` → **`~39 ms`** へ短縮します（`ERMINEA_NO_CACHE=1` で無効化）。
4. **マルチ環境ゼロコピー配布バンドル & パイプライン（`erminea emit-bundle`）**:
   - C11 単一ヘッダ ABI（`erminea_rt.h` + `<spec>_bundle.h`）、Python/NumPy ゼロコピー共有ライブラリ（`<spec>_bundle.py`）、ゼロ依存 Rust FFI ラッパ（`<spec>_bundle.rs`）、外部インポートゼロの WebAssembly `simd128`（`.wasm` + `_wasm.mjs`）、および Zero-Readback WebGPU Compute WGSL（`.wgsl` + `_webgpu.mjs`；3 パス `scan_wg_local`/`spine`/`scatter` 対応）を一括出力します。
   - `u8`/`u16`/`i16` カーネルカラム、`unpack_u8`/`pack_u8x4`、複数出力 `(reduce ...)`、`(kernel_template ...)` / `(instantiate_kernel ...)`、および `(pipeline ...)` ランナー生成に対応し、`autotune-host` は複数試行の **中央値 + IQR（四分位範囲）** でジッタ耐性のある最適化を行います。

## クイックスタート

```bash
# 全 72 ワークスペーステスト + release ビルド (警告ゼロ)
cargo test --workspace && cargo build --release

# ホスト Lease プロトコル & AoS ⇄ SoA C11 生成・実機ベンチマーク
./examples/host_lease/build_and_run.sh

# 離散アクションの --forbid-assumed 厳格証明
./target/release/erminea prove-actions examples/rhifill_core/rhifill_core.spec.sexp --forbid-assumed
```

設計思想は [docs/DESIGN-v0.md](docs/DESIGN-v0.md)、言語・CLI・MCP リファレンスは [docs/LANGUAGE_GUIDE.md](docs/LANGUAGE_GUIDE.md)、サーフェス構文 RFC は [docs/RFC-surface-syntax.md](docs/RFC-surface-syntax.md)、開発ガードレールは [AGENTS.md](AGENTS.md) を参照してください。

## ライセンス (License)

Erminea は [MIT License](LICENSE-MIT) と [Apache License, Version 2.0](LICENSE-APACHE) のデュアルライセンス (`MIT OR Apache-2.0`) で提供されます。利用者はいずれかのライセンスを選択できます。

- **生成コードの扱い**: `erminea` (`emit-host-c`、`emit-bundle`、`emit-host-rust`、`emit-host-wasm`) が利用者の `.ermn` / `.sexp` 仕様から生成した出力コードには、Erminea 側からの著作権制限はありません。利用者は任意のライセンスで組み込み・配布できます。
- **同梱ランタイムヘッダ**: [host/c/erminea_rt.h](host/c/erminea_rt.h) は `MIT OR Apache-2.0` の下で提供されます。
