# コントリビューションガイド

[English](../../CONTRIBUTING.md) | 日本語

Erminea へのコントリビューションを歓迎する。変更前に [AGENTS.md](AGENTS.md) のアーキテクチャ不変条件と [SECURITY.md](SECURITY.md) の信頼境界を確認すること。

## 1. 開発環境のセットアップ

CI（[.github/workflows/ci.yml](../../.github/workflows/ci.yml)）と同一の構成で開発する。

- Rust stable（`cargo`、`rustc`）
- `bitwuzla` `0.11.1`（公式の Linux / macOS / Windows 向け静的バイナリ、またはシステム導入）
- `clang`（C11/C++17 単一ヘッダおよびサニタイザテスト用）
- 任意: `mlir-opt`、`mlir-translate`、Vulkan 1.3 ICD（データ並列 CPU/GPU バンドルや `judge` を実行する場合）

Arch Linux / CachyOS では同梱スクリプトを使える。

```bash
./scripts/setup-toolchain.sh
./install.sh
erminea doctor
```

## 2. 守るべき設計ルール

- **外部 crates.io 依存ゼロ**: Rust ワークスペースは 100% 純 `std` のみとし、`Cargo.toml` へ外部クレートや proc-macro を追加しない。
- **決定可能 SMT とゼロ動的確保の維持**: `host_proc` コアにヒープ文字列、可変長コレクション、一般再帰、相互再帰、関数ポインタ／クロージャを導入しない。境界外要求は [AGENTS.md](AGENTS.md) §4 の Sans-I/O パターンで解く。
- **正準ホストターゲットは C11 単一ヘッダ**: `host_spec` 向け新規ホスト言語バックエンドは追加しない。
- **防御的クランプ禁止**: 範囲外エラーを暗黙の `min`/`max` で隠蔽せず、`requires` / `ensures` 契約で扱う。
- **検証境界の分離**: `erminea-ctrl`（`"smt_verified": false`）、`erminea-lens`（実験的 `QF_ABV`）、および `state_model`（明示状態 BFS）は `erminea-spec` のみに依存させ、`erminea-ir` や `erminea-judge` の依存境界を混線させない。
- **ドキュメントは日本語先行で更新**: 日本語の正準ファイル（`README.ja.md`、`docs/ja/*.md`）を先に編集し、英語ファイル（`README.md`、ルート `.md`、`docs/*.md`）へ 1 対 1 で反映する。

## 3. 提出前の検証コマンド

すべての Pull Request で以下のチェックを通すこと。

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
cargo build --release
./target/release/erminea check examples --fmt-check
```

ドキュメントを変更した場合は `docs_integrity` テストも必須である（上のワークスペーステストに含まれるが、単体でも実行できる）。

```bash
cargo test -p erminea-cli --test docs_integrity
```

## 4. コミット規約とライセンス

- コミットメッセージは Conventional Commits（`<type>[optional scope][!]: <description>`）に従う。
- コントリビューションはプロジェクト本体と同じ `MIT OR Apache-2.0` デュアルライセンスで提供されるものとして扱う。
- 仕様変更や最適化比較を含む PR では、実行したコマンドと計測条件（または証明結果）を本文へ明記する。詳細は [LANGUAGE_GUIDE.md](LANGUAGE_GUIDE.md) を参照。
