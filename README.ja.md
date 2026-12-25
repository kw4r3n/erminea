# Erminea

[English](README.md) | 日本語

**Erminea**（CLI: `erminea`、仕様拡張子: `.ermn` / 後方互換 `.sexp`、学名 *Mustela erminea*［オコジョ］由来）は、人間と AI が監査する純粋仕様・状態不変条件・C FFI ホスト Lease & `AoS ⇄ SoA` 物理レイアウト分離層と、ハードウェア限界（Roofline）へ合わせた計算スケジュール層（C11 単一ヘッダ / MLIR / Vulkan SPIR-V / Wasm SIMD128 / WebGPU WGSL）を分離し、Bitwuzla SMT 形式証明（`QF_BV` / `QF_ABV` / `QF_ABVFP`）、BFS モデル検査、および実機計測で繋ぐゼロ依存コンパイラ・検証基盤である。

Rust ワークスペースの外部 crates.io 依存はゼロ（100% Rust `std` のみ、proc-macro ゼロ）で、128-bit 永続 SMT 証明キャッシュ（`.erminea-cache/`）と組み合わせることで、高速なクリーンビルドと繰り返し検証を維持している。

> [!NOTE]
> 本リポジトリおよび各ドキュメントは AI を用いて作成されている。記述内容や実装には誤りが含まれ得る点に留意し、利用前に `.ermn` 仕様、`erminea check` による検証結果、および生成コードを必ず確認すること。

## 主な機能

1. **ホスト層 `AoS ⇄ SoA ⇄ Groups` 分離と C FFI Lease 検証（`prove-host` / `emit-host-c` / `emit-host-wasm`）**:
   - **`(protocol ...)`**: `(context ... (forbid alloc lock syscall))` によるスレッド実行制約、`(lease ... (pin buf len) (c_abi "..."))` による生ポインタ固定期間の排他性、古い世代の回収（`ERMN_STEP_STALE_RECLAIMED`）、帰納安全性とデッドロック不在を Bitwuzla `QF_BV` で証明し、`<stdatomic.h>` + `alignas(64)` 単一ヘッダ C11 を生成する。
   - **`(single_owner ...)`**: 同一 `host_spec` 内で `(protocol ...)` と共存でき、固定 `(cap N)` / `(cap dynamic)` テーブル、`include`、`enum`、`bitflags`、closed `range`、2 状態契約（`old` / `slice_unchanged`）、有界 `QF_ABV` `(law ...)`、および 33-bit 境界証明付きスライス／ワイヤ操作に対応する。正準出力はフリースタンディング C11 単一ヘッダ（`emit-host-c`）で、Wasm SIMD128 + ES Module（`emit-host-wasm`）も併設する。
2. **段階的検証・仕様プローブ・フォーマッタ・MCP（`probe` / `fmt` / `check` / `sync` / `mcp`）**:
   - 離散 `(action ...)` ごとに完全証明 `proved`、有界検査 `(bounded N)`、外部 C 境界 `assumed`（Debug `ensures` アサーション＋`--lock-assumed` / `--forbid-assumed`）を選べる。
   - `erminea probe` は空虚な `requires`、制約不足 `ensures`、書き込み決定性、および純粋ヘルパ合同性を SMT 検出する。
   - `erminea fmt` はコメント・空行・`{ ... }` を保持し、正規 AST 等価性ゲート付きで整形する。
   - `erminea mcp` は `Content-Length:` / 改行区切りを自動判定するゼロ依存 JSON-RPC 2.0 MCP サーバーである（外部シェル実行は `--allow-exec` で明示許可しない限り無効）。
3. **128-bit 永続 SMT 証明キャッシュ（`.erminea-cache/smt_proof_cache.tsv`）**:
   - ソルバ種別・バージョン・SMT2 クエリの 128-bit ハッシュをキーに `unsat` 証明義務をキャッシュする（`ERMINEA_NO_CACHE=1` で無効化）。
4. **マルチ環境ゼロコピー配布バンドル（`emit-bundle` / `autotune` / `autotune-host`）**:
   - 単一仕様から C11 ABI（`erminea_rt.h`、`<stem>_bundle.h`、`<stem>_cpu.o`、`lib<stem>_cpu.so`）、Vulkan 1.3 SPIR-V（`<stem>_gpu.spv`）、外部インポートゼロの Wasm `simd128`（`<stem>_simd128.wasm` + `<stem>_wasm.mjs`）、および 2 段並列縮約 / 3 パス Scan WebGPU WGSL（`<stem>_gpu.wgsl` + `<stem>_webgpu.mjs`）を一括出力する。
   - `autotune-host` は複数試行の中央値と IQR（四分位範囲）で物理レイアウトとループスケジュールを探索する。
5. **同伴する単一ヘッダ C11 層（`.ctrl.ermn` / `.lens.ermn` / `.model.ermn`）**:
   - **ホスト制御プレーン（`emit-ctrl-c`）**: 直交リージョン、継承ポリシー表、LCA `hold` 自動解放、`preempt` ロック、`watch_key`、64 要素リングトレースを生成する（`"smt_verified": false` / `structural_static`）。
   - **実験的有界・商レンズ（`emit-lens-c`）**: 単一仕様から `parse` / `emit` / `emit_marked` / `canon` / `eq` を生成し、`QF_ABV` で分岐非交差と `quotient` デフォルト受理を証明する。
   - **実験的クラッシュ復旧状態モデル（`emit-model-c`）**: `durable` / `volatile` 状態を分離して BFS 探索し、全到達遷移を C11 実装に突き合わせるフリースタンディング適合ランナーを生成する。

## 前提ツールチェーン

- **必須**: Rust stable（`cargo`）、`bitwuzla`（CI 検証版 `0.11.1`）、`clang`（C11 ビルド・サニタイザテスト用）。
- **任意（データ並列 CPU/GPU バンドル向け）**: `mlir-opt`、`mlir-translate`、Vulkan 1.3 ICD（`libvulkan.so.1`）。

Arch Linux / CachyOS では [scripts/setup-toolchain.sh](scripts/setup-toolchain.sh) で Bitwuzla と MLIR ツールを導入できる。導入後は `erminea doctor` で検出状況を確認する。

## クイックスタート

```bash
# ワークスペース全テスト + release ビルド（警告ゼロ）
RUSTFLAGS="-D warnings" cargo test --workspace && cargo build --release

# 既存リポジトリへの導入（erminea.ermn 生成 + 検証 + ヘッダ出力）
erminea init --embed --sync
erminea sync --check

# 全 example の証明・プローブ・レンズ・モデル・制御層・書式を一括検証
./target/release/erminea check examples --fmt-check

# 4 層検証済み Sans-I/O スロットページ KV エンジン
./examples/erminea_kv/build_and_run.sh

# ホスト Lease プロトコル & AoS ⇄ SoA C11 生成・ベンチマーク
./examples/host_lease/build_and_run.sh
```

## サンプル一覧（`examples/`）

| ディレクトリ | 内容 |
| :--- | :--- |
| [examples/erminea_kv](examples/erminea_kv) | `.spec.ermn`（ページ操作と代数法則）、`.lens.ermn`（ワイヤ形式）、`.ctrl.ermn`（トランザクション制御）、`.model.ermn`（クラッシュ復旧適合検査）を組み合わせた 4 層 KV エンジン |
| [examples/host_lease](examples/host_lease) | `(protocol ...)` と C FFI Lease の排他証明、および `AoS` / `SoA` 物理レイアウト切り替えベンチマーク |
| [examples/domain_probes](examples/domain_probes) | バイトスライスパーサ、ワイヤコーデックエンコーダ、DSP モジュレーション表の 3 つのホスト領域プローブ |
| [examples/lens_probes](examples/lens_probes) | CLAP 状態、WAL フレーム、VR IPC、WAV RIFF の 4 つの有界・商レンズ双方向コーデック検証 |
| [examples/rhifill_core](examples/rhifill_core) | 端末エミュレータの画面分割・フォーカス・セッション状態核に対する `--forbid-assumed` 厳格証明 |
| [examples/poly_synth](examples/poly_synth) | `QF_BVFP` 浮動小数誤差契約付きポリフォニックシンセカーネル（CPU AVX2/AVX-512・Vulkan GPU・誤近似検出） |
| [examples/realtime_demo](examples/realtime_demo) | `emit-bundle` 出力を SDL3 / PipeWire へ組み込むリアルタイム音声デモ |
| [examples/wasm_demo](examples/wasm_demo) | 外部インポートゼロの Wasm SIMD128 およびブラウザ WebGPU Compute（WGSL）検証デモ |
| [examples/gui_demo](examples/gui_demo) | 離散アクションと Zero-Readback WebGPU を組み合わせたブラウザ Flexbox GUI デモ |
| [examples/box_layout](examples/box_layout) | CPU/GPU スケジュール比較用の Flexbox レイアウト計算カーネル仕様 |
| [examples/event_analytics](examples/event_analytics) | テレメトリ集計および SLA 判定の並列縮約カーネル仕様 |
| [examples/host_demo](examples/host_demo) | 生成された C11 単一ヘッダバンドルを最小コードで呼び出すホスト組み込み例 |

## ドキュメント

- [言語・CLI・MCP リファレンス（docs/ja/LANGUAGE_GUIDE.md）](docs/ja/LANGUAGE_GUIDE.md)
- [設計書 v0（docs/ja/DESIGN-v0.md）](docs/ja/DESIGN-v0.md)
- [数理的基礎と形式意味論（docs/ja/MATHEMATICAL_FOUNDATIONS.md）](docs/ja/MATHEMATICAL_FOUNDATIONS.md)
- [サーフェス構文 RFC（docs/ja/RFC-surface-syntax.md）](docs/ja/RFC-surface-syntax.md)
- [ホスト制御プレーン RFC（docs/ja/RFC-host-control-hsm.md）](docs/ja/RFC-host-control-hsm.md)
- [有界・商レンズ RFC（docs/ja/RFC-quotient-lens.md）](docs/ja/RFC-quotient-lens.md)
- [改善バックログ・応用構想（docs/ja/IDEAS.md）](docs/ja/IDEAS.md)
- [開発ガードレール（docs/ja/AGENTS.md）](docs/ja/AGENTS.md)
- [コントリビューションガイド（docs/ja/CONTRIBUTING.md）](docs/ja/CONTRIBUTING.md)
- [セキュリティと信頼境界（docs/ja/SECURITY.md）](docs/ja/SECURITY.md)

## ライセンス

Erminea は [MIT License](LICENSE-MIT) と [Apache License, Version 2.0](LICENSE-APACHE) のデュアルライセンス（`MIT OR Apache-2.0`）で提供する。利用者はいずれかのライセンスを選択できる。

- **生成コードの扱い**: `erminea`（`emit-host-c`、`emit-actions-c`、`emit-ctrl-c`、`emit-lens-c`、`emit-model-c`、`emit-bundle`、`emit-host-wasm`）が利用者の仕様ファイルから生成したコードに Erminea 側からの著作権制限はなく、任意のライセンスで組み込み・配布できる。
- **同梱ランタイムヘッダ**: [host/c/erminea_rt.h](host/c/erminea_rt.h) は `MIT OR Apache-2.0` で提供する。
