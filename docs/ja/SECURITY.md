# セキュリティポリシーと信頼境界

[English](../../SECURITY.md) | 日本語

Erminea は形式証明と静的検査を扱うコンパイラである。利用者が「何が証明され、何が信頼された前提（TCB）に含まれるか」を誤解しないよう、検証グレードと報告窓口を明示する。

## 1. 検証グレードと保証範囲

| 入力種別 / 機能 | 検証手法 | ステータス / 主な保証 |
| :--- | :--- | :--- |
| `*.spec.ermn`（`host_spec`、`prove-host` / `emit-host-c` / `emit-host-wasm`） | Bitwuzla `QF_BV` / `QF_ABV` / `QF_ABVFP` + BFS | `smt_verified: true`。境界安全性（33-bit 非オーバーフロー）、FK 範囲、`(out ...)` 全経路初期化、`restrict` 非重複、契約整合、`(law ...)` |
| `*.spec.sexp`（`spec`、`prove-actions` / `emit-actions-c` / `prove`） | Bitwuzla `QF_BV` / `QF_BVFP` + BFS（アクション単位で `proved` / `(bounded N)` / `assumed`） | `proved` は完全証明、`(bounded N)` は有界検査、`assumed` は未証明の外部信頼境界（Debug `ensures` アサーション＋`--forbid-assumed` で拒否可） |
| `*.lens.ermn`（`emit-lens-c`） | Bitwuzla `QF_ABV` | 実験的（`"experimental": true`、`"smt_verified": true`）。`alt` 分岐の非交差と `quotient` デフォルトの完全消費受理を検証 |
| `*.model.ermn`（`emit-model-c`） | 明示状態空間 BFS（上限 `max_states`） | 実験的。到達可能状態空間上での不変条件とデッドロック不在を検査し、C11 SUT 向け全遷移適合テストを生成（`max_states` 超過時は失敗） |
| `*.ctrl.ermn`（`emit-ctrl-c`） | 構造的静的検査（任意で `transitions` BFS） | `"smt_verified": false`（`"verification": "structural_static"`）。LCA `hold` 順序、`on_fail` DAG 非循環性、状態ガード付きアクセサのみ検査し、外部 C フックの振る舞いは検証しない |

詳細は [LANGUAGE_GUIDE.md](LANGUAGE_GUIDE.md)、[RFC-quotient-lens.md](RFC-quotient-lens.md)、および [RFC-host-control-hsm.md](RFC-host-control-hsm.md) を参照。

## 2. 信頼計算基盤（TCB）と既知の限界

以下の要素が健全である前提の下で検証結果が成り立つ。

1. **仕様の完全性**: SMT 証明は記述された `requires` / `ensures` / `invariant` に忠実であることを示すのみで、人間の意図の漏れまでは防がない。`erminea probe` は空虚な `requires`、制約不足 `ensures`、書き込み決定性欠如の一部を検出するが完全ではない。
2. **コンパイラ変換器と SMT 実行系**: `erminea-spec`、`erminea-ir`、`erminea-judge`、`erminea-lens` の AST 変換・SMT-LIB2 生成・C11/MLIR/WGSL 出力、および外部 `bitwuzla` バイナリ（CI 固定版 `0.11.1`、SHA-256 検証済み）が TCB に含まれる。
3. **永続証明キャッシュ（`.erminea-cache/`）**: 証明キャッシュは 128-bit ハッシュをキーに `unsat` 結果を再利用する。セキュリティクリティカルな検証やリリースゲートでは `ERMINEA_NO_CACHE=1` を指定してキャッシュなしの再証明を実行できる。
4. **`assumed` アクションと外部 C 境界**: `--forbid-assumed` を使わない場合、`assumed` アクションや外部 C ライブラリ呼び出しは証明されない。本番 CI では `--forbid-assumed` を有効にすることを推奨する。
5. **下流ツールチェーンとランタイム**: 生成コードの実行時は `clang`、LLVM/MLIR（`mlir-opt` / `mlir-translate`）、OS、および GPU ドライバ（Vulkan / WebGPU）の正しさに依存する。

## 3. `erminea mcp` の実行境界

`erminea mcp` は `erminea_autotune_host` および `autotune: true` 時の `erminea_sync` で渡される `build_cmd` / `bench_cmd` の外部シェル実行を**既定で拒否**する。信頼されたローカル環境で実アプリベンチマークを行う場合のみ `--allow-exec` を指定すること。

`erminea` の各 `emit-*` コマンドと `write_lockfile` は、`.spec.` を含むファイルや `.ermn` / `.sexp` ソースへの上書きを拒否する。

## 4. 脆弱性・健全性バグの報告

以下の問題を発見した場合は、公開 Issue ではなく GitHub の Private Vulnerability Reporting から報告すること。

- **健全性バグ**: 不正な仕様や反例が存在する手続きに対して誤って `UNSAT`（証明成功）を返す事象。
- **コード生成バグ**: 証明済み仕様の意味と乖離した C11 / MLIR / Wasm / WGSL を生成する事象（メモリ安全性違反、未定義動作、境界チェック脱落を含む）。
- **ツール境界の脆弱性**: `erminea mcp`、マニフェスト同期、または証明キャッシュに関するパス検証やコマンド実行のバイパス。

報告窓口: https://github.com/kw4r3n/erminea/security/advisories/new
最小再現ケース（`.ermn` ファイル、`erminea` コマンド、`bitwuzla --version`、期待結果と実結果）を添付すると解析が早い。詳細は [AGENTS.md](AGENTS.md) も参照。
