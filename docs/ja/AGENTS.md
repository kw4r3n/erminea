# Erminea 開発ガードレール（AGENTS.md）

[English](../../AGENTS.md) | 日本語

Erminea は、前身の形式検証付きシステム言語・コンパイラ群における実戦検証から得られた知見をもとに、**「ハードウェアの理論限界速度（CPU SIMD + GPU Compute）」と「複雑な仕様・プロトコル・未信頼入力境界バグの根絶」**を同時に達成するためにゼロベースで設計された基盤である。詳細は [DESIGN-v0.md](DESIGN-v0.md) を参照。

## 1. 最上位の判断基準

1. **仕様（What）と物理スケジュール（How / Where）の完全分離**:
   - 人間と AI が読み書き・監査するのは、最小限の純粋参照モデル・状態遷移制約・有界ホスト手続きを記述した `Spec`（`.spec.ermn`）層のみとする。
   - 下位の `Schedule`（`.sched.ermn`）層では人間向けの可読性を求めず、Hot/Cold 分離、`AoSoA`、カラムグループ分割、ループ展開（`proc_schedule`）、GPU 共有メモリタイル化、閉形式への数学的等価変形まで実機計測に基づいて探索する。
   - 物理レイアウト対象（`(table ...)`）を持たないステートレスな純粋手続きモジュールでは、ダミーテーブルを置かずテーブル省略（および `.sched.ermn` 省略またはループ `proc_schedule` のみの指定）を許容する。
2. **最適化パスではなく「絶対的な審判（Judge）」を核にする**:
   - 従来のコンパイラのように何万行ものヒューリスティック最適化パスを書くのではなく、「`Spec` と `Schedule` の意味的等価性・安全性チェッカ（Bitwuzla `QF_BV` / `QF_ABV` / `QF_ABVFP`）」と「実機 Roofline / レイアウト計測器」を 100% 健全かつ高速に保つことを最優先とする。
3. **検証予算を「決定可能かつ実害の大きい 4 領域」に集中する**:
   - **① 非同期・CPU/GPU プロトコルおよび C FFI Lease の競合と世代ズレ**（帰納的 `QF_BV` 証明＋BFS モデル検査）
   - **② `Spec` と極限最適化カーネルの意味ズレ・丸め破綻**（`QF_BVFP` 同値証明＋CPU/GPU 差動実行）
   - **③ 未信頼バイト列パーサ／ワイヤコーデックの境界・決定的代入安全性**（外部借用 `slice`/`mut_slice` の 33-bit 幅境界証明＋`(out <ty>)` 全経路初期化証明＋非再帰 DAG 契約合成）
   - **④ 人間の仕様記述漏れ**（`erminea probe` による空虚 `requires`・制約不足 `ensures`・決定性欠如・到達不能分岐の SMT 検出）

## 2. 守るべきアーキテクチャ不変条件（絶対に越えない境界）

- **決定可能 SMT（`QF_ABV` / `QF_ABVFP`）とゼロ動的確保の上限を死守する**:
  - `host_proc` で扱うバイト列・バッファ処理は、**外部ホストから借用した有界スライス（`slice` / `mut_slice`）＋ 非再帰 DAG 手続き呼び出し ＋ 定数展開または帰納的不変条件付き `for` ループ**までに厳格に限定する。
  - **動的ヒープ文字列・可変長コレクション型、一般再帰・相互再帰（ネスト構造は明示深さ上限ループで走査する）、関数ポインタ／クロージャ／コールバック**は決定可能性とゼロ確保境界を破壊するため一切導入しない。
- **ホスト層コード生成は「ゼロ依存 C11 単一ヘッダ ABI」を正準ターゲットとし、バックエンド追加を凍結する**:
  - ホスト仕様（`host_spec`）の正準出力はフリースタンディング互換の **C11 単一ヘッダ（`emit-host-c`）** に固定し、ブラウザ／Wasm 向けのみ **`emit-host-wasm`** を併設する。C11 ABI があれば C++ / Rust / Zig / Python / WebAssembly（`clang --target=wasm32`）等あらゆる環境へゼロコピー FFI 展開できるため、**新規ホスト言語バックエンドの追加は凍結**して TCB の肥大化を防ぐ。
- **外部 crates.io 依存・proc-macro を持ち込まない（高速クリーンビルド維持）**:
  - Rust ワークスペースは **100% 純 `std`（外部クレート依存ゼロ）** を維持し、`serde_derive`（`syn`/`quote`）や巨大バインディング（`ash` 等）の導入によるコンパイル時間の肥大化を防ぐ。
- **`libMLIR` / `libLLVM` の C++ API を直接リンクしない**:
  - 巨大リンクと LLVM バージョン更新時の ABI 破壊を避けるため、MLIR との境界は完全可逆な**テキスト `.mlir` 出力 ＋ コンテンツハッシュ付きサブプロセス実行（`mlir-opt` / `mlir-translate` / `clang`）**に隔離する。
- **GPU ランタイムに高水準ラッパ（`wgpu` 等）や CUDA ロックインを持ち込まない**:
  - サブグループ（Warp/Wavefront）演算、共有メモリ、およびナノ秒単位の `VK_QUERY_TYPE_TIMESTAMP` を直接制御するため、ネイティブ GPU 実行は `libvulkan.so.1`（`vkGetInstanceProcAddr`）を動的解決する純 `std` **Headless Vulkan 1.3 Compute**（および単一ヘッダ C11 ABI ホストランタイム `host/c/erminea_rt.h`）で統一し、ブラウザ GPU 実行は外部依存ゼロの **W3C WebGPU Compute WGSL + ES Module** を直接出力する。
- **OS I/O・動的アリーナ管理・GUI 標準ライブラリを抱え込まない**:
  - Erminea は外部ホスト環境へゼロコピーで組み込む「検証済み状態核・パーサ・計算カーネル生成器」に徹し、ファイル／ソケット／PTY I/O・ヒープ／アリーナ確保・音声・ウィンドウ描画はホスト C11 層およびシステム共有ライブラリ（`SDL3` / `PipeWire` 等）やブラウザ Web API 側へ委譲する。
- **防御的クランプで不変条件違反を隠蔽しない**:
  - 範囲外や不正状態に対して暗黙の `min`/`max` クランプを入れてクラッシュだけを消す実装を禁止する。`Spec` の契約（`requires` / `ensures` / `old` -> `new` 関係）によってのみ正当性を判定する。
- **実装合成エージェントに `Spec` ファイルを書き換えさせない**:
  - CLI / MCP ワークフローにおいて、`Schedule` を生成・最適化するエージェントから `*.spec.*` は常に読み取り専用（不変オラクル）として扱う。
- **ドキュメントは日本語を先に執筆し、英語の正準ドキュメントへ 1 対 1 で反映する**:
  - ドキュメントを更新するときは、まず `README.ja.md` と `docs/ja/*.md` を編集し、次に英語の正準ファイル（`README.md`、`AGENTS.md`、`CONTRIBUTING.md`、`SECURITY.md`、`docs/*.md`）へ同期する。変更後は `cargo test -p erminea-cli --test docs_integrity` でペア欠落・リンク切れ・CLI/MCP 網羅・公開サニタイズを確認する。

## 3. クレート責務と依存境界

- `erminea-spec`: 外部クレート・外部ツールチェーン・サブプロセス完全非依存。`Spec` / `HostSpec` AST・S 式および `{ ... }` Pratt パーサ・無損失フォーマッタ（`fmt`）・純 `std` RFC 8259 JSON パーサ／シリアライザ・高速参照実行・BFS 状態空間モデル検査・クラッシュ復旧明示状態モデル（`state_model`、`*.model.ermn`）・`host_proc` の 2 状態契約（`old`、`slice_unchanged`）および代数法則（`(law ...)`）AST を担う。
- `erminea-ir`: `erminea-spec` のみ参照可。物理レイアウト束縛・正準 C11 単一ヘッダ生成（`action_codegen` / `host_proto_c` / `host_proc_c` / `host_c_common`）・BFS 適合ランナー C11/C++17 単一ヘッダ生成（`state_model_c`、`emit-model-c`）・線形 Typestate 検査・CPU Vector / WebAssembly `simd128` / GPU Vulkan SPIR-V テキスト `.mlir` 生成・2 段 Workgroup 共有 SRAM 並列縮約 WebGPU WGSL 生成を担う。
- `erminea-judge`: `erminea-spec` と `erminea-ir` を受け取り、`Bitwuzla`（SMT-LIB2 `QF_BV` / `QF_ABV` / `QF_ABVFP`）・有界 `QF_ABV` `(law ...)` 検証（DAG 呼び出しインライン展開付き）・仕様欠陥プローブ（`probe`、書き込み決定性と純粋ヘルパ合同検査を含む）・純 `std` 実機 CPU（`dlopen` + `perf_event_open`）/ GPU（`libvulkan.so.1` `DEVICE_LOCAL` VRAM）差動ランナー・Roofline 計測・2 段階実機オートチューナ（`autotune` / `autotune-host`）を統合する。
- `erminea-ctrl`: `erminea-spec` のみ参照可（SMT 証明境界からは独立、`"smt_verified": false` / `"verification": "structural_static"`）。純 S 式 `.ctrl.ermn` からフリースタンディング互換 C11 単一ヘッダ（直交リージョン・継承ポリシー表・LCA `hold` 自動解放と `on_fail` ロールバック・状態ガード付き `_held_*` ゲッター・`preempt` `ERR_PREEMPTED` ロック・`watch_key`・64 要素リングトレース）を生成する。
- `erminea-lens`: `erminea-spec` のみ参照可（実験的グレード、`"experimental": true` / `"verification": "qf_abv_disjoint_and_quotient"` / `"smt_verified": true`）。純 S 式 `.lens.ermn` から有界・商レンズの双方向フリースタンディング互換 C11 単一ヘッダ（`parse_prefix` / `parse_exact` / `measure` / `emit` / `emit_marked` / `canon` / `eq`、および `QF_ABV` 分岐非交差・`quotient` デフォルト検証クエリ）を生成する。Bitwuzla 実行は `erminea-cli` 側で注入する。
- `erminea-cli` & `host/c`: `.rmeta` パイプライン分割された CLI エントリポイント（`lib.rs` + 3 行 `main.rs`）、ゼロ依存 JSON-RPC 2.0 MCP サーバー（`mcp.rs`、`--allow-exec` ゲート付き）、プロジェクト雛形生成（`init_proj.rs`）、宣言的同期（`sync_proj.rs`）、並列バッチ検証（`check.rs`）、およびマルチ環境ゼロコピー配布バンドル（`erminea emit-bundle` / `host/c/erminea_rt.h`）を担う。C11 境界の `size_t -> uint32_t` 補助（`erminea_u32_slice_len` / `erminea_u32_mut_cap`）、`<spec>_req_<proc>` 事前条件述語、およびフェイルクローズ `<spec>_try_<proc>` ラッパは単一ヘッダ完結のため `host_proc_c` が生成ヘッダ内へ直接埋め込む。

## 4. 境界外要求に対する設計パターン（コンパイラ TCB を太らせない定石）

動的確保・一般再帰・高階コールバックが必要に見えるユースケースでも、コンパイラコア（`QF_ABV` / `QF_ABVFP` の決定可能性とゼロ確保不変条件）は拡張せず、**「`.ermn` の内側から外部を呼ぶのではなく、`.ermn`＋薄い C11 同伴ヘッダの 2 層（Sans-I/O パターン）として外側から包む」**ことで解決する。

1. **可変長コンテナ・文字列ビルダ（同伴 C11 ヘッダ ＋ 容量不足リターンパターン）**:
   - `Vec` や `String` を言語組み込み型にせず、索引計算・ハッシュ探査・エスケープ書き込みの本体だけを `.ermn` の `proc`（`(mut_slice ...)` または `(cap dynamic)` 表）で記述する。
   - 容量不足時は `proc` が `NEED_GROW` ステータスと必要容量を `(out u32)` で返し、外側の薄い C11 ヘルパ側で `realloc` して再呼び出しする（メモリ確保ポリシーをホスト C11 に隔離しつつ、バグの温床である添字・境界演算を 100% Bitwuzla 証明下に置く）。
2. **コールバック・プラグイン機構（コマンド `(enum ...)` タグ返却 ＋ ホストディスパッチ）**:
   - `proc` に関数ポインタやクロージャを渡す代わりに、同一モジュール内の分岐は `(enum ...)` ＋ `(match ...)` で静的ディスパッチし、外部副作用やプラグイン呼び出しは `proc` が「次に実行すべきアクションタグと引数」を `(out ...)` で返して C11 ホスト側でディスパッチする。
3. **木構造・ネスト構文の走査（明示深さ上限ループ ＋ 固定配列スタック）**:
   - 一般再帰・相互再帰はスタック消費が非有界となり `QF_*` 決定手続きも破壊するため導入しない。JSON や分割木などのネスト構造は、固定上限深さ（例：`MAX_DEPTH`）と明示カーソル／配列スタックを持つ有界 `for` ループで記述し、スタック消費 `O(1)` と深さ上限超過時のフェイルクローズを同時に証明する。
4. **外部 C 関数への生バッファ貸し出し・純粋外部計算の契約境界**:
   - 非同期 I/O や外部 C ライブラリへの生バッファ固定貸し出しには `(protocol ... (lease ... (c_abi "...")))` を用いる。
   - 万が一、`proc` の途中から外部 C の純粋計算（暗号ハッシュ等）を呼ぶ必要が生じた場合も、汎用 FFI やクロージャは導入せず、`(requires ...)` / `(ensures ...)` の契約のみを宣言して Debug ビルド時に事後条件 `assert` を自動生成・`--forbid-assumed` で監査可能にする明示的な信頼境界（`extern_proc` 相当）に限定する。
