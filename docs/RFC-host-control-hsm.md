# RFC: ホスト制御プレーン (`ctrl_hsm`: 名前付き階層状態機械 ＋ `hold` リソース寿命 → C11 単一ヘッダ生成) 設計メモ

- **ステータス**: Adopted (v0.1 Minimal Core — `crates/erminea-ctrl` + `<spec>_try_<proc>`)
- **作成日**: 2026-12-22
- **実装クレート / サブコマンド**: `crates/erminea-ctrl`（2,778 行、`erminea emit-ctrl-c`、`erminea check`、`erminea fmt`、MCP `erminea_emit_ctrl_c`）＋ `host_proc_c.rs` `<spec>_try_<proc>` ラッパ
- **外部依存バジェット**: `0` crates（`100% std` Rust、出力はフリースタンディング互換 C11 単一ヘッダ `.h`）

## 1. 背景と解決したい本質的課題

Erminea（`.ermn`）は「1 回の呼び出し内における空間・データの変換（テーブル・有界バイトスライス・SIMD/GPU 計算カーネル）」および「単一テーブルに対するスレッド間バッファ貸し出し（`(protocol ... (lease ...))`）」を Bitwuzla（`QF_BV` / `QF_ABV` / `QF_ABVFP`）で厳密に証明し、ゼロ動的確保の C11 単一ヘッダへ落とす基盤である。

一方で、実用アプリケーション全体（端末エミュレータ、マルチメディア／GUI ツール、デーモン等）を構築すると、Erminea が決定可能性とゼロ確保を守るために意図的に切り捨てた**ホスト側の制御プレーン（イベント駆動のモード遷移、複数ティックを跨ぐ OS ハンドル／IME／カーソルの寿命管理、多対多のコマンド振り分け）**が手書き C11 に押し出される。

AI がコードを生成・編集する前提において、「タイピングの手間」自体は問題にならないが、手書き C11 ホストの肥大化は以下の 2 点で明確なボトルネックとなる。

1. **情報密度の低下（保守コード量の膨張と監査限界）**:
   $N$ 個のモードと $M$ 個のイベント、さらに異常系の中断処理が絡むと、手続き型 C11 では独立した状態フラグのチェックと後始末が $O(N \times M)$ の分岐として数千行に散らばる。機能追加のたびに AI のコンテキストを圧迫して「複数箇所あるフラグ更新のうち 1 箇所だけ戻し忘れる」退行バグを誘発し、人間が全体像を目視監査することも困難になる。
2. **複数ティックを跨ぐ致命的エラーの構造的抑止**:
   C 言語のスコープクリーンアップ拡張（`__attribute__((cleanup))` 等）は 1 回の関数呼び出しのスタックフレーム内でしか機能せず、イベントループを跨いで `struct` に保持されるリソースの解放漏れ・二重解放、状態フラグの不正な組み合わせによるソフトロック、および Erminea 側の事前条件（`<spec>_req_<proc>`）確認漏れによる実行時 `assert` クラッシュをコンパイル時に防げない。

### 絶対の非重複原則（Erminea 本体との責務境界）

実装規模の爆発（汎用言語の再発明）を防ぐため、**「Erminea でできることは制御層では一切やらない」**を鉄則とする。

- 制御層は**算術演算・ビット演算・配列／スライス添字参照・文字列加工・動的メモリ確保を 1 ビットも持たない**。
- データの読み書きや条件判定は、すべて外部の純粋ガード関数（Erminea が生成する `<spec>_req_<proc>` を含む）および葉っぱのアクション関数呼び出しへ完全に委譲する。

## 2. 計算モデルの選定根拠（なぜ `state` / `hold` なのか）

検討した複数パラダイムのうち、**名前付き階層ステートマシン（HSM）＋状態滞在スコープのリソース束縛（`hold`）**を唯一のコアモデルとする。

| 検討対象 | 見送った理由／取り込むエッセンス |
| :--- | :--- |
| **古典的 Prolog** | コード圧縮率は高いが、暗黙の深さ優先探索（DFS）順序依存・動的ヒープ項・型なしによるサイレント失敗（`false`）が「致命傷のコンパイル時抑止」およびゼロ確保 C11 と真っ向から衝突するため不採用。 |
| **Datalog / 決定表** | 停止性が保証され、複雑な多対多の条件分岐を圧縮できる点は優秀。ランタイム VM ではなく、制御層内の**網羅性・衝突検査付きコマンド／イベント振り分け表**としてエッセンスのみ吸収する。 |
| **直列同期言語** (`Blech` / `Esterel` 流の `loop` / `await` / `abort`) | 単一スレッド C 構造体への展開と強制中断の思想は有用だが、① 網の目状の UI モード遷移が多重 `abort` パズルになる、② 待機位置が無名の `pc` 番号になりホットリロードやトレース時に脆い、という弱点がある。（将来、直線的な多段手順が必要になった場合のみ、連番サブ状態へ脱糖する糖衣構文 `steps` として表層で吸収する。） |
| **名前付き HSM ＋ `hold`（採用）** | ①「1 イベント＝各リージョン最大 1 遷移（＋最大 1 回のコマンド合流）」によりループ解析器なしで **$O(1)$ 停止性（フリーズ不能）**が構文的に保証される、② 状態遷移 `A -> B` の最小共通祖先（LCA）がコンパイル時に確定するため、`hold` の解放漏れ・二重解放が**位相的に不可能**になる、③ 全状態が名前を持ち、AI の編集局所性・フライトレコーダ・C 側の `-Wswitch` 監査と完全に噛み合う。 |

## 3. コア言語仕様（v0.1 最小セット）

既存の `erminea-spec` S式パーサ（および `{ ... }` 論理式ブロック）をそのまま流用可能な 6 つの構成要素に限定する。

1. **`state <Name> [(params (<p> <ty>) ...)]`**
   階層ネスト可能な名前付き状態。引数 `params` を持つ状態へは、すべての `(goto <Name> <arg>...)` で初期値の受け渡しを強制する。C11 出力では排他兄弟状態の `params` を `union` に重ねることでメモリを節約しつつ、前回の古い値が残るバグを根絶する。
2. **`hold (<tok> (<acquire_fn> ...)) [(valid (<pred_fn> <tok>))] (release (<release_fn> ... <tok>)) [(on_fail (goto <FallbackState> ...))]`**
   その状態（子孫状態を含む）に滞在している間だけ生存するリソースまたは後始末フック（引数なしの後始末専用 `hold` も許容）。
   - 任意の遷移（親状態の遷移による強制プリエンプションや `shutdown` を含む）において、コンパイル時に計算された LCA（最小共通祖先）までの `exit` 順（内側から外側）で必ず `release` が展開される。
   - OS リソース取得は失敗し得るため、`valid` 失敗時は生存フラグを立てず（`release` を呼ばず）、同遷移内で確保済みの外側 `hold` を巻き戻したうえで `on_fail` 遷移先へ決定論的にフォールバックする。
3. **`region <Name>`**
   同一親状態の中で直交して動く論理並列サブ状態機械。単一スレッド内で宣言順に 1 ステップずつ評価する。各外部関数に書き込み対象コンテキスト／テーブルタグを宣言させ、並列 `region` 間で同一書き込み先を触る遷移があればコンパイルエラーとして弾く。
4. **`on <event_expr> [(when <guard_expr>)] [(do <calls...>)] [(goto <State> ...) | (reenter)] [(emit_cmd <Cmd> ...)]`**
   イベント発火時の遷移規則。
   - **`(reenter)`**: 同一状態のまま `exit` → `enter`（`hold` の解放と再初期化）を強制発火する自己遷移（フォーカス先ペイン変更時の IME リセット等に使用）。
   - **`<spec>_req_<proc>` 強制ガード**: Erminea が出力した事前条件述語を持つプロシージャを `do` 内で呼ぶ場合、支配する `when` ガード（または分岐）での事前条件確認を必須とし、未ガード呼び出しによる実行時 `assert` クラッシュを静的に拒否する。
5. **`(emit_cmd <Cmd> ...)` ＆ `(on_cmd (<cmd> ...) ...)`（1 ホップ限定の有界コマンド合流）**
   メニューやコマンドパレットで項目を選択した際、「① メニュー状態を閉じて `hold` を解放し、② 選択されたアクションを共通ディスパッチャに流し、③ 必要なら別モーダルへ即遷移する」という 2 段動作を、一時変数やコピペなしで記述するための仕組み。`on_cmd` 内からの再 `emit_cmd` を禁止することで、深さ 2 の有界 DAG（$O(1)$ 停止）を維持する。
6. **将来拡張（v0.2 以降）**
   - **`ctrl_pool (cap N)`**: Erminea テーブルの `RowId (0 .. N-1)` と 1 対 1 対応する固定長スロット配列＋`uint32_t gen` 世代カウンタ。外部非同期イベントの `(gen << 32) | slot` 照合を自動挿入し ABA 誤爆を根絶する。
   - **`dispatch` 決定表**: 多対多のモード×入力マトリクスの網羅性・優先度衝突を SMT／静的検査して C11 分岐に落とす。

## 4. C11 単一ヘッダ生成モデルとシステム境界の 4 規律

### 生成される C11 アーティファクト
- **公開状態 `enum` と固定サイズ `Ctrl` 構造体**: ヒープ確保・関数ポインタゼロ。ホストの描画層からは公開 `enum` に対して `switch` を書けるため、将来モーダルを追加した際の描画漏れを C コンパイラの `-Wswitch` で検出できる。
- **`<name>_tick(&ctrl, &events, contexts...)` と `<name>_shutdown(&ctrl, contexts...)`**: プロセス終了時に `_shutdown` を 1 回呼ぶだけで、現在どの階層状態にいても生存中の全 `hold` が内側から確実に解放される。
- **`#ifdef <NAME>_TRACE` フライトレコーダ**: 生成コードのブラックボックス化を防ぐため、直近 64 遷移の `(tick_seq, region_id, from_state, event_id, to_state)` を固定配列リングバッファに記録し、仕様上の状態名文字列でダンプする補助関数を自動生成する。

### レイヤ境界で守るべき 4 つの実務規律
1. **別 OS スレッドとの境界**: `region` の安全性は単一 OS スレッド内の論理並行に対するものである。PipeWire 等のリアルタイム音声スレッドやブロッキング I/O ワーカスレッドとは、`Ctrl` 構造体を絶対に共有せず、検証済みの固定 SPSC リングバッファまたはスナップショット交換のみで接続する。
2. **瞬時シグナルと固定長 FIFO イベントの区別**: リサイズやタイマーのような「上書き・合算してよい瞬時フラグ」と、ペースト文字列・IPC・`SIGCHLD` のような「取りこぼし厳禁の固定長 FIFO キュー（満杯時のバックプレッシャ込み）」を入力境界で区別する。
3. **ホットリロード／Cold Restore 境界**: 内部状態構造体をバイナリダンプして新バイナリへ引き継ぐことはせず、永続化は Erminea 側のデータテーブルのみとし、制御層は常に `initial`（または明示された名前付きチェックポイント状態）から再構築する。
4. **不定形テキスト設定（JSON / TOML 等）**: 再帰 DOM 木は制御層にも Erminea にも持ち込まず、`jsmn` 流のフラットなオフセット・トークン表へ一度分解して Erminea の境界検査下に置く。

## 5. `rhifill-erminea` 実コードによる机上検証ログ

`work/Projects/Tools/rhifill-erminea` の現行 C11 ホストに対して本モデルを机上適用し、以下の有効性を確認した。

### 5.1 本丸ターゲット：`src/rhifill_main.c` の UI モーダル階層・IME 寿命・ポインタ制御
現行 `rhifill_main.c` では `host_confirm`、`ctx_menu.open`、`quick_sel.open`、`tab_rename.open`、`cmd_palette.open`、`search_bar_open`、`prefix_ctrl_w`、`dragging_div` が独立変数として管理されているため、以下の綻びが生じている。
- **モーダル突入時のリセット不一致**: `SDL_EVENT_WINDOW_CLOSE_REQUESTED`（364 行付近）では他オーバーレイを `false` に落としているが、`SDL_EVENT_QUIT`（379 行付近）・右クリック `RHI_ACT_CLOSE`（1493 行付近）・タブ中クリック閉鎖（1554 行付近）では `tab_rename` / `cmd_palette` / `quick_sel` 等のリセットが抜けており、確認モーダルをキャンセルすると裏のオーバーレイが復活し得る。
- **IME プリエディットの後始末漏れ**: 状態脱出フックがないため描画直前（2501 行付近）で 4 個のシャドウ変数 `ime_tracked_*` を比較しているが、日本語入力を使う `tab_rename` と `cmd_palette` が追跡対象から漏れており、外クリック（1383 / 1429 行付近）で閉じた際に `rhi_ime_cancel_composition` が呼ばれず未確定プリエディットが下のペインへ漏れる。
- **コマンド再ディスパッチの重複**: メニュー選択後のアクション転送のために `pending_menu_act` と `queued_mouse_act` の 2 変数と、右クリック処理内の約 60 行のアクション分岐コピペが存在する。

→ これらは `ModalLayer`（`ConfirmModal` / `ContextMenu` / `QuickSelect` / `TabRename` / `CmdPalette` / `Workspace::{PaneInput, SearchBar, PrefixCtrlW}`）＋ `PointerLayer`（`IdleHover` / `DraggingDivider`）＋ 各状態の IME / カーソル `hold` ＋ `(emit_cmd ...)` の約 80 行の仕様に置き換えることで、シャドウ変数ごと構造的に一掃できる。

### 5.2 v0.1 の初期テストベッド候補（小規模・ヘッドレス検証向き）
いきなり `rhifill_main.c` 全体を置換する前に、コンパイラ v0.1 の出力 C11 と `hold` 展開を単体テスト（`rhifill_selftest.c`）で固める題材としては以下の 2 つが適している。
1. **`RhiConfigWatcher`（`src/rhifill_host.h:10778〜10902`）**: 親状態で `inotify fd` と `wd_nominal_dir` を `hold` し、子状態の `(reenter)` でシンボリックリンク先 `wd_real_dir` を安全に張り替える約 50 行の 2 段 `hold` 検証ケース。
2. **ペイン PTY の非ブロッキング段階終了（`src/rhifill_host.h:13373〜13412` `rhi_terminate_slot_pty`）**: 現状 UI スレッド内で最大 30ms 同期スリープ（`15 * usleep(2000)`）している子プロセス回収を、`ctrl_pool`（64 スロット）上の `Live -> GracefulTerm (30ms 期限) -> ForceKill -> Empty` へ非ブロッキング化するケース。

## 6. 採用結果と削除項目（2026-12-23 `rhifill-erminea` A/B 実測後）

`rhifill-erminea` での 2 回の盲検 1 パス A/B 試験（UI `HelpSheet` 追加、および `RhiConfigWatcher` 3 段 `hold` 親ディレクトリ監視・削除復旧・ゼロ FD pause/resume）を経て、以下を `main` へ採用した。

### 採用したもの
- **`crates/erminea-ctrl`（`erminea-spec` のみ依存、`smt_verified: false` / `structural_static`）**: `env`、`enum`/`extern_enum`、継承 `policy` 表、直交 `region`、葉 `params`（`union`）、`scope`/`hold`（LCA 自動解放・推移的 `on_fail` DAG 検証・状態ガード付き `_held_*` ゲッター）、`preempt`（`ERR_PREEMPTED` ロック）、`transitions` BFS / LCA 正確な暗黙 `goto_*`、`watch_key`、`#ifdef <PREFIX>_TRACE`。
- **`<spec>_try_<proc>` フェイルクローズ C11 ラッパ**: `host_proc_c.rs` に組み込み、`<spec>_req_<proc>` と `(out ...)` の `NULL` チェックを 1 関数で完結させた。
- **`rhifill-erminea` 適用範囲**: `spec/ui/ui_ctrl.ctrl.ermn`（4 リージョン、`.open` `46 -> 0`、`7/7 -Werror,-Wswitch`、`rhi_ui_reconcile` ループ境界 `3` 箇所）および `spec/config/cfg_watch.ctrl.ermn`（`Active`/`WaitParent`/`Watching`/`SplitSymlink` の `hold` 階層）。

### 原案から削ぎ落としたもの
- **`on <event>` / `<name>_tick` DSL**: C11 側の `SDL_Event` 分岐との二重記述を避け、`switch (rhi_ui_overlay(...))` の `-Wswitch` 網羅を直接活かすため不採用。
- **`{ ... }` 条件式および `<spec>_req_<proc>` 静的データフロー追跡**: 制御層の非重複原則を守り、`<spec>_try_<proc>` ラッパへ委譲。
- **`emit_cmd` / `on_cmd`（1 ホップ合流）**: `rhifill-erminea` 側の共通 `rhi_main_exec_action` 統合（`-86` 行）で解決済みのため不採用。
- **`ctrl_pool (cap N)`**: 固定長 `RhiPidReaper`（64 スロット）および Erminea 本体の `session_lease` で十分に解けるため見送り。
