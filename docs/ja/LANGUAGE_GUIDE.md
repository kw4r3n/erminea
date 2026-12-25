# Erminea (`.ermn`) 言語・CLI・MCP リファレンス

[English](../LANGUAGE_GUIDE.md) | 日本語

**Erminea**（学名 *Mustela erminea*）は、外部クレート依存ゼロの形式仕様コンパイラ、物理レイアウト変換器、および実機オートチューナである。フリースタンディング互換の C11 単一ヘッダ（`-std=c11 -Wall -Wextra -Werror`）と MLIR / Vulkan / Wasm / WebGPU コンピュートカーネルを出力する。

`.ermn` プログラムは、**何を行い何を保証するか**（`*.spec.ermn`、Bitwuzla `QF_BV` / `QF_ABV` / `QF_ABVFP` で網羅証明）と、**データとループをハードウェアへどう配置するか**（`*.sched.ermn`、`erminea autotune-host` で自動探索）を分離する。

## 1. インストールとクイックスタート

```bash
# release バイナリをビルドし ~/.local/bin/erminea へシンボリックリンクを作成
./install.sh

# Bitwuzla 証明付き C11 + .ermn 新規プロジェクトを生成
erminea init my_codec
cd my_codec
make prove      # Bitwuzla 形式証明（.erminea-cache/ にキャッシュ）
make run        # C11 ヘッダ生成、clang -Werror コンパイル、セルフテスト実行
make autotune   # 物理レイアウト + ループスケジュールの 2 段階オートチューニング
```

### 既存プロジェクトへの組み込み（`erminea init --embed` と `erminea sync`）

既存の C/C++、Zig、Python、Rust、または Web リポジトリ内で以下を実行する。

```bash
# Makefile や src/main.c を上書きせずに `erminea.ermn` と初期仕様を生成
erminea init --embed --template host --sync

# その他のテンプレート: `stateless`, `ctrl`, `bundle`
erminea init --embed --template bundle --name my_kernel --sync

# 全ターゲットをべき等に再生成（アトミック書き込み、未変更ファイルはスキップ）
erminea sync

# CI 向けドリフト・証明ゲート（証明と生成物のバイト一致を検証）
erminea sync --check

# `erminea.ermn` に宣言されたレイアウト + ループオートチューニングを再実行
erminea sync --autotune
```

純 S 式 `erminea.ermn` マニフェストの例を示す。

```lisp
(erminea_project my_app
  (forbid_assumed true)
  (actions_c "spec/state.spec.ermn"
    (out "generated/state.h"))
  (host_c "spec/dsp.spec.ermn"
    (sched "sched/dsp.sched.ermn")
    (out "generated/dsp.h")
    (autotune (trials 5)))
  (host_c "spec/math.spec.ermn"
    (out "generated/math.h"))
  (host_wasm "spec/fast.spec.ermn"
    (out "web/fast.wasm"))
  (ctrl_c "spec/ui.ctrl.ermn"
    (out "generated/ui_ctrl.h"))
  (lens_c "spec/wire.lens.ermn"
    (out "generated/wire.h"))
  (model "spec/recovery.model.ermn"
    (out "generated/recovery_model.h"))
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

`model` ターゲットの `(out "...")` は省略可能であり、省略時は BFS モデル検査のみを実行する。`bundle` ターゲットは `x86_64` で既定の `-march=x86-64-v3`（`<stem>_cpu.o`、`lib<stem>_cpu.so`、`host_so` 共通）を用いる。必要なら `(cpu_arch "native")` または `(cpu_arch "none")` で上書きできる。

ホスト側の接続例を示す。
- **C/C++**: `#include "generated/my_app_erminea.h"`
- **Zig**: `b.addTranslateC(.{ .root_source_file = b.path("generated/my_app_erminea.h"), ... })`
- **Python**: コンパイル済み `host_so` を `ctypes.CDLL` でロード
- **Web**: `import { loadMyKernelWasm } from "./web/erminea/my_kernel_wasm.mjs"` または `createMyKernelWebGPU`

## 2. CLI サブコマンド

全 22 サブコマンドと用途を以下に示す。仕様検証系とコード生成系の大半は `--json` による構造化出力に対応する。

| コマンド | 用途 |
| :--- | :--- |
| `erminea init [dir] [--embed] [--template standalone\|host\|stateless\|ctrl\|bundle] [--name <mod>] [--umbrella <hdr>] [--sync] [--force] [--json]` | スタンドアロンプロジェクトを生成、または `Makefile`/`src/main.c` を壊さずに `erminea.ermn` と初期仕様を既存リポジトリへ組み込む |
| `erminea sync [dir_or_manifest] [--check] [--autotune] [--forbid-assumed] [--no-probe] [--json]` | `erminea.ermn` に宣言された全ターゲット（`actions_c`、`host_c`、`host_wasm`、`ctrl_c`、`lens_c`、`model`、`umbrella_c`、`bundle`）を検証してべき等に再生成する（`--check` は差分失敗） |
| `erminea check [paths...] [--no-probe] [--fmt-check] [--forbid-assumed] [--json]` | `*.spec.ermn`/`*.spec.sexp`、`*.ctrl.ermn`、`*.lens.ermn`、`*.model.ermn`、および `erminea.ermn` を並列検出して検証する（証明、スケジュール検証、`probe`、制御層静的検査、実験レンズ `QF_ABV` 検査、モデル BFS 検査、任意の `fmt --check`） |
| `erminea probe <spec.ermn\|spec.sexp> [--json]` | `host_spec` / `spec` を自動判別し、空虚な `requires`、制約不足 `ensures`（`(out ...)` 複数出力 `proc` を含む）、書き込み決定性、純粋ヘルパ合同性を SMT 検出する |
| `erminea fmt [--check] [--stdout] [--json] <files...>` | コメント・空行・`{ ... }` ブロックを保持したまま正規 AST 等価性ゲート付きで整形する |
| `erminea canon-sexp <file.ermn> [--json]` | `{ ... }` 安全中置式ブロックを正規 S 式へ 1 対 1 変換して出力する |
| `erminea prove-actions <spec.ermn> [--lock-assumed a,b \| --forbid-assumed]` | 離散状態機械アクション遷移と不変条件を検証する |
| `erminea prove-host <host.spec.ermn> [host.sched.ermn] [--json]` | ホストテーブル不変条件、有界ループ、スライス操作、ワイヤコーデック、`(out ...)` 決定的代入、および `(law ...)` を Bitwuzla で証明する |
| `erminea emit-actions-c <spec.ermn\|spec.sexp> <out.h> [--forbid-assumed \| --lock-assumed a,b] [--json]` | プロトコルと離散アクションを Bitwuzla で証明し、フリースタンディング純 C11 単一ヘッダ（SoA カラム、状態構造体、`O(1)` アクション関数）を生成する |
| `erminea emit-host-c <host.spec.ermn> [host.sched.ermn] <out.h> [--json]` | ゼロ依存・フリースタンディング互換の C11 単一ヘッダを証明・生成する（`sched.ermn` は省略可、正準ホストターゲット） |
| `erminea emit-ctrl-c <ctrl.ermn> <out.h> [--json]` | `.ctrl.ermn` ライフサイクル／ポリシー制御プレーン仕様を静的検査し、フリースタンディング C11 単一ヘッダを生成する（`smt_verified: false`） |
| `erminea emit-lens-c <lens.ermn> <out.h> [--json]` | [実験的] `.lens.ermn` 有界・商レンズを `QF_ABV` で証明し、双方向フリースタンディング C11 単一ヘッダを生成する |
| `erminea emit-model-c <model.ermn> <out.h> [--json]` | [実験的] `.model.ermn` 明示状態モデルを BFS 探索し、フリースタンディング C11/C++17 全遷移適合テストヘッダを生成する |
| `erminea emit-host-wasm <host.spec.ermn> [host.sched.ermn] <out.wasm> [--json]` | `single_owner` ホスト仕様を証明し、単体 Wasm SIMD128 と `<out_stem>_wasm.mjs` ES Module ローダーを生成する |
| `erminea autotune-host <host.spec.ermn> [--out best.sched.ermn] [--trials N] [--no-loop-tune] [--header-out out.h [--build-cmd "<cmd>"] --bench-cmd "<cmd>" --metric k1[,k2,...]] [--json]` | レイアウト（`aos` / `soa` / `groups`）とループ（`proc_schedule`）の 2 段階実機オートチューニングを実行する（複数試行の中央値 + IQR） |
| `erminea emit-bundle <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...] [--cpu-arch <arch\|none>]` | データ並列カーネルから `erminea_rt.h`、`<stem>_bundle.h`、`<stem>_cpu.o`、`lib<stem>_cpu.so`、`<stem>_gpu.spv`（複数カーネル時は `<stem>_k<gi>_gpu.spv`）、`<stem>_simd128.wasm`、`<stem>_wasm.mjs`、`<stem>_gpu.wgsl`、`<stem>_webgpu.mjs` を一括出力する |
| `erminea autotune <spec.sexp> [--target all\|cpu\|gpu] [--capacity N] [--sweep-capacities N1,N2,...] [--out best.sched.sexp] [--out-cpu c.sexp] [--out-gpu g.sexp]` | CPU SIMD と Vulkan GPU のスケジュール候補を SMT 事前枝刈り付きで実機オートチューニングする |
| `erminea emit-mlir <spec.sexp> <sched.sexp>` | Spec と Schedule の AST を解析し、テキスト `.mlir` を出力する |
| `erminea prove <spec.sexp> <sched.sexp>` | BFS プロトコルモデル検査と Bitwuzla `QF_BVFP` 同値証明を実行する |
| `erminea judge <spec.sexp> <sched.sexp> [N]` | 証明、MLIR 生成、CPU（`.so`）/ GPU（`.spv`）差動実行、および Roofline 計測を一貫実行する |
| `erminea mcp [--allow-exec]` | stdio 上でゼロ依存 JSON-RPC 2.0 MCP サーバーを起動する（`Content-Length:` と改行区切りを自動判定、`--allow-exec` が外部シェル `build_cmd`/`bench_cmd` を許可） |
| `erminea doctor` | ローカルツールチェーン（`bitwuzla`、`z3`、`clang`、`mlir-opt`、`mlir-translate`、Vulkan ICD）を診断する |

### MCP サーバーツール（`erminea mcp`）

`erminea mcp` は `initialize`、`ping`、`tools/list`、`tools/call` を実装し、`id` を持たない JSON-RPC 通知を無視する。公開する 14 ツールを以下に示す。

- `erminea_doctor`（`{}`）
- `erminea_prove_host`（`{ "spec_path": string, "sched_path"?: string }`）
- `erminea_prove_actions`（`{ "spec_path": string, "forbid_assumed"?: boolean, "lock_assumed"?: string[] }`）
- `erminea_probe`（`{ "spec_path": string }`）
- `erminea_emit_actions_c`（`{ "spec_path": string, "out_path": string, "forbid_assumed"?: boolean, "lock_assumed"?: string[] }`）
- `erminea_emit_host_c`（`{ "spec_path": string, "sched_path"?: string, "out_path": string }`）
- `erminea_emit_ctrl_c`（`{ "ctrl_path": string, "out_path": string }`）
- `erminea_emit_lens_c`（`{ "lens_path": string, "out_path": string }`）
- `erminea_autotune_host`（`{ "spec_path": string, "trials"?: integer, "no_loop_tune"?: boolean, "out_path"?: string, "header_out"?: string, "build_cmd"?: string, "bench_cmd"?: string, "metric"?: string | string[] }`）
- `erminea_canon_sexp`（`{ "path": string }`）
- `erminea_fmt`（`{ "paths": string[], "check"?: boolean }`）
- `erminea_init`（`{ "target_dir"?: string, "embed"?: boolean, "template"?: string, "name"?: string, "umbrella"?: string, "sync"?: boolean, "force"?: boolean }`）
- `erminea_sync`（`{ "path"?: string, "check"?: boolean, "autotune"?: boolean, "forbid_assumed"?: boolean, "no_probe"?: boolean }`）
- `erminea_check`（`{ "paths"?: string[], "no_probe"?: boolean, "fmt_check"?: boolean, "forbid_assumed"?: boolean }`）

> **MCP 信頼境界の注意:** `erminea_autotune_host` および `autotune: true` 時の `erminea_sync` に伴う外部シェル実行（`build_cmd` と `bench_cmd`）は既定で無効である。信頼できるローカルクライアントで実アプリ計測が必要な場合のみ `erminea mcp --allow-exec` で起動する。

## 3. サーフェス構文と `{ ... }` 安全中置式ブロック

Erminea の正規 AST は S 式であり、式位置（`requires`、`ensures`、`let`、`var`、`set_var`、`set_out`、`set_col`、`set_fk`、`when`、`if_stmt`、`return`、`set_slice`、`write_u*_le/be`、`copy_slice`、`fill_slice`、`call`、`assert`、`guard`）では決定論的な `{ ... }` Pratt 中置式ブロックを記述できる。

### 演算子優先順位（高から低）

1. アトム、リテラル（`42`、`0xFF`、`1.5`、`'A'`、`'\x1B'`、`"pattern"`）、添字 `col[idx]` / `slice[idx]` / `ForeignTbl.field[idx]`、呼び出し `fn(a, b, c)`、単項 `-x`、`!x`、`~x`
2. 乗除剰余: `*`、`/`、`%`（左結合）
3. 加減: `+`、`-`（左結合）
4. ビット演算・シフト: `<<`、`>>`、`&`、`^`、`\|`（**異種演算子との無括弧混在はコンパイルエラー**。C 言語優先順位バグを排除する）
5. 比較: `==`、`!=`、`<`、`<=`、`>`、`>=`（非連鎖）
6. 論理積: `&&`（左結合）
7. 論理和: `\|\|`（左結合）
8. 含意: `==>` または `=>`（右結合、`(=> a b)` へ変換）

任意の `.ermn` ファイルの正規展開結果は以下で確認できる。

```bash
erminea canon-sexp spec/my_module.spec.ermn
```

詳細は [RFC-surface-syntax.md](RFC-surface-syntax.md) を参照。

## 4. ホストテーブル、外部キー、コンテキスト

```lisp
(host_spec audio_router
  ;; 読み取り専用または共添字の外部テーブル
  (foreign_table LfoBank
    (cap 64)
    (field lfo_val f32))

  (foreign_table VoiceBank
    (cap 128)
    (field cutoff_mod f32))

  ;; 主テーブル（固定 `(cap <N>)` または動的拡張 `(cap dynamic)`）
  (table ModRoutes
    (cap 256)
    (field active   u8)
    (field src_lfo  u16 (fk LfoBank))
    (field dst_v    u16 (fk VoiceBank))
    (field depth    f32))

  ;; パス・手続き全体へ適用する静的ケイパビリティ制約
  (context rt_audio
    (forbid alloc lock syscall))

  (single_owner
    (target ModRoutes)
    ...))
```

- **分割読み込み `(include "path/to/file.ermn")`**: `spec`、`host_spec`（トップレベルおよび `(single_owner ...)` / `(protocol ...)` 内）、`schedule`、`host_schedule` で利用可能。読み込み元ファイルからの相対パスで解決し、循環 include を検出する。
- **スカラ型**: `host_spec` は `u8`、`u16`、`i16`、`u32`、`u64`、`i32`、`i64`、`f32`、`f64` を扱う。データ並列 `spec` のカーネルカラムは 32-bit 格納の `f32`、`i32`、`u32`、`i16`、`u16`、`u8`、`bool`（64-bit の `u64`/`i64`/`f64` は非対応）と、`unpack_u8(word, lane)` / `pack_u8x4(r, g, b, a)` を扱う。
- **ドメイン型 `(enum ...)`、`(bitflags ...)`、閉区間 `(range lo hi)`**: カラム定義に付与した制約（例: `(field cell_x i32 (range 0 1073741823))`。ゼロ初期化健全性のため `lo <= 0 <= hi` を要求）は、すべての `(set_col ...)` で証明され、ホスト setter の C11 `assert` で検査され、読み出し時に仮定される。トップレベルの `(const ...)` 上下限は宣言順に依存せず事前解決され、`f32` 範囲に使う整数定数は `f32` で厳密表現可能でなければならない。`(protocol ...)` ステップは生ポインタビューから制約を強制できないため `(range ...)` フィールドへ書き込めない。
- **名前付き定数 `(const <NAME> <scalar_ty> <val_expr>)`**: `host_spec` または `single_owner` スコープで宣言し、Bitwuzla で記号解決するとともに C11 へ `#define <SPEC>_<NAME>` として出力する。
- **`(protocol ...)` と `(single_owner ...)` の共存**: 単一の `host_spec` 内に Lock-Free アトミック `(protocol ...)` 状態機械とゼロ Atomic `(single_owner ...)` 高速パス表（`(kernel_bridge ...)` 含む）を併置できる。
- **ステートレス純粋手続きモジュール**: テーブルを持たないバイトスライス／ワイヤコーデックライブラリは `(table ...)` と `(target ...)` を省略（または `(target none)`）できる。生成 C11 関数はダミー表ポインタを取らず（`#define <SPEC>_STATELESS 1`）、`sched.ermn` は `(layout ...)` 省略またはファイル自体を省略できる。
- **非重複 `(read ...)` / `(write ...)` フレーム**: `(write col_a)` に列挙したカラムは単一の `* restrict` ポインタの下で読み書き両方が可能である。同一カラムを `(read ...)` と `(write ...)` の両方に並べると `RestrictAliasingViolation` で拒否される。
- **外部キーカラム `(fk <ForeignTable>)`**: `src_lfo[idx]` の読み出し値は `< ForeignTable.cap` が保証されるため、分岐なしの `LfoBank.lfo_val[lid]` 参照や `(set_fk VoiceBank cutoff_mod vid val)` を Bitwuzla で証明できる。

## 5. 有界命令型手続き `(proc ...)` と代数法則 `(law ...)`

`(single_owner ...)` 内の手続きは、Bitwuzla が安全性・事後条件の全証明義務で `UNSAT` を返した場合のみ、3 つの `static inline` C11 関数へコンパイルされる。

- `<spec>_req_<name>(...) -> bool`: `uint32_t` 長と `const` ポインタ上の非アボート事前条件述語（`(out ...)` 引数を省き、非空スライスの `NULL` を拒否して `(requires ...)` を評価する）。
- `<spec>_proc_<name>(...) -> <ret_c>`: 証明済みゼロオーバーヘッド本体（Debug ビルドでは `<spec>_req_<name>(...)` を `assert` する）。
- `<spec>_try_<name>(..., [<ret_ty> * restrict _ret_out]) -> bool`: すべての `(out ...)` ポインタの非 `NULL` と `<spec>_req_<name>(...)` を先に検査するフェイルクローズラッパ。失敗時は出力を変更せず `assert` も起こさず `false` を返す。

### 5.1 引数、戻り値、契約（2 状態 `old` と `slice_unchanged`）

- 値引数: `(x u32)`、`(gain f32)`、`(flag bool)`
- 読み取り専用借用スライス: `(pkt (slice u8 pkt_len))` と `(pkt_len u32)` の組（`const uint8_t * restrict _v_pkt`）
- 変更可能借用スライス: `(out_buf (mut_slice u8 out_cap))` と `(out_cap u32)` の組（`uint8_t * restrict _v_out_buf`）
- 複数出力スカラポインタ: `(next_pos (out u32))`（`uint32_t * restrict _out_next_pos`）、`(ok (out bool))`（`bool * restrict _out_ok`）
- 戻り値: `(returns <scalar_ty>)`、`(returns bool)`、または `(returns void)`（`bool` は `proc` 値引数、`(out bool)`、`(returns bool)`、`let`/`var` 束縛で使用可。テーブルカラムとスライス要素は固定幅数値スカラのみ）
- 契約: `(requires { ... })` および `(ensures { ... })`。非 `void` 手続きでは `result` が戻り値を指す。
- 2 状態事後条件（`(ensures ...)` 専用）:
  - `old(<expr>)`: 手続き入口状態での式評価値を参照する（入れ子 `old(...)` は禁止）。
  - `slice_unchanged(<mut_slice>)`: 変更可能スライス全体が入口時点とバイト単位で完全に一致していることを表す（`old(...)` 内での使用は禁止）。

### 5.2 文と式

- 束縛と代入:
  - `(let name <ty> <expr>)`（不変スカラ）
  - `(var name <ty> <expr>)` と `(set_var name <expr>)`（可変ローカル変数）
  - `(set_col <field> <idx_expr> <val_expr>)`（主テーブル書き込み）
  - `(set_fk <ForeignTable> <field> <idx_expr> <val_expr>)`（外部テーブル書き込み）
  - `(set_out <out_param> <val_expr>)`（`(out <ty>)` パラメータ書き込み）
- スライス・ワイヤ操作（全バイト・要素オフセットを 33-bit 演算で証明し、`off + width <= len` の 32-bit 桁あふれを排除する）:
  - `(set_slice <mut_slice> <idx_expr> <val_expr>)`
  - `(write_u8 <ms> <off> <v>)`、`(write_u16_le|be ...)`、`(write_u32_le|be ...)`、`(write_u64_le|be ...)`
  - `(copy_slice <dst_ms> <dst_off> <src_slice_or_ms> <src_off> <len>)`（`len == 0` ガード付き `memcpy`）
  - `(fill_slice <dst_ms> <dst_off> <len> <val>)`
- `{ ... }` 内の純粋式:
  - 添字: `col[idx]`、`slice[idx]`、`ForeignTable.field[idx]`
  - ワイヤ読み出し: `read_u8(s, off)`、`read_u16_le(s, off)`、`read_u32_le(s, off)`、`read_u64_le(s, off)`（および `_be` 版。`slice` と `mut_slice` の両方で利用可）
  - バイトスライス文字列述語（`QF_ABV` でバイト単位展開・境界証明）: `eq_bytes(s, off, len, "...")`、`eq_ascii_ci(s, off, len, "...")`、`starts_with(s, off, "...")`、`starts_with_ci(s, off, "...")`
  - キャスト・数値・選択組込み関数: `to_u8(x)`、`to_u16(x)`、`to_i16(x)`、`to_u32(x)`、`to_i32(x)`、`to_u64(x)`、`to_i64(x)`、`to_f32(x)`、`to_f64(x)`、`abs(x)`、`min(a, b)`、`max(a, b)`、`clamp(x, lo, hi)`、`select(cond, a, b)`
  - 式内ローカル束縛: `{ let x = expr in body }`
- 制御フローと合成呼び出し:
  - `(when { cond } <stmts...>)`
  - `(if_stmt { cond } (then <stmts...>) (else <stmts...>))`
  - `(cond ({ c1 } <stmts...>) ({ c2 } <stmts...>) [(else <stmts...>)])`
  - `(match <expr> (<pat> <stmts...>)+ [(else <stmts...>)])`（重複パターン拒否、`line:col` 診断）
  - `(for <iv> <start_expr> <end_expr> [(max_iters K)] [(invariant { ... })] <stmts...>)`
  - `(break)` および `(continue)`（`(max_iters K)` 展開ループ・帰納的不変条件ループの両方で検証）
  - `(return <expr>)` または `void` 手続きでの `(return)`
  - 非再帰 DAG 手続き呼び出し（呼び出し先は 1 度だけ証明され、呼び出し元では `requires`/`ensures` 契約で合成）:
    - `(call <callee> arg1 arg2 ...)`
    - `(let res <ty> { <callee>(arg1, arg2, ...) })` / `(var res <ty> { <callee>(...) })`
    - `(set_var res { <callee>(...) })` / `(set_out <out_param> { <callee>(...) })`

### 5.3 複数出力 `(out <ty>)` の決定的代入とエイリアシング規則

1. **未初期化戻り値の禁止**: 早期リターンを含む全経路で、すべての `(out ...)` パラメータを `(set_out ...)` または呼び出し先の `(out ...)` 転送で初期化しなければならない（違反時は `out_uninitialized_on_return:<name>`）。
2. **書き込み前読み出しの禁止**: 初期化前に `<out_param>` を式中で読むと `out_read_uninitialized:<name>` で失敗する。`(requires ...)` での `(out ...)` 参照は禁止され、`(ensures ...)` では許可される。
3. **非重複 `restrict` 引数**: 同一変数を参照する 2 つの `(mut_slice ...)` または `(out ...)` 引数を呼び出しに渡すと `RestrictAliasingViolation` で拒否される。

### 5.4 有界 `QF_ABV` 代数法則・Skolem フレーム法則 `(law ...)`

単一手続きの `ensures` だけでは書きにくい複数手続き連携（例: 挿入後に再検索すると同じ値が返る、削除時に別スロットや別バイトが変化しない）は、`(single_owner ...)` 内の `(law ...)` ブロックとして記述できる。`(law ...)` は C11 コードを生成せず、`erminea prove-host` と `erminea probe` でのみ DAG 呼び出しインライン展開付きで `QF_ABV` 検証される。

```lisp
(law law_delete_skolem_witness_shift
  (unroll 3)
  (params (k1 (slice u8 k1_len)) (k1_len u32) (w_idx u32) (w_pos u32))
  (slice_buf page u8 PAGE_BYTES)
  (requires { ... })
  (let free0 u32 { to_u32(read_u16_le(page, 6)) })
  (let st u8 { page_delete(page, PAGE_BYTES, k1, 1, 55) })
  (assert { st == ST_OK && to_u32(read_u16_le(page, 6)) == free0 }))
```

- `(unroll <K>)`: 法則検証時にループを展開する有界上限。
- `(slice_buf <name> <ty> <len>)`: 検証専用の変更可能バッファを導入する。
- `(assert { ... })`: `(law ...)` 内でのみ許可される証明義務。`erminea probe` は `(requires ...)` の空虚性と各 `(assert ...)` への到達可能性を検査する。
- 実装例は [examples/erminea_kv](../../examples/erminea_kv) の `spec/kv_page.spec.ermn` を参照。

## 6. 物理スケジュール（`.sched.ermn`）と 2 段階オートチューニング

`.sched.ermn` ファイルは `.spec.ermn` を変更せずに物理カラム配置と手続きごとのループ指示を指定する。

```lisp
(host_schedule my_module_tuned
  (layout MyModuleTable
    (mode (groups
      (g_hot  key_hash tag flags value hits)
      (g_cold audit_seq audit_ts))))
  (proc_schedule probe_4way     (unroll 4) (vectorize off))
  (proc_schedule decay_all_hits (unroll 4) (vectorize force)))
```

- **レイアウトモード**: `aos`、`soa`、または `(groups (<group_name> <field>+) ...)`（ホット／コールド混在）。
- **ループ指示**: `(proc_schedule <proc_name> (unroll 0|1|2|4|8|16) (vectorize auto|force|off))` が C11 ループに `#pragma clang loop` を付与する。
- **2 段階 `autotune-host`**: 複数試行（`--trials N`、`1..=31`、既定値 `5`）で計測し、OS ジッタを抑えるため **中央値** と **四分位範囲（IQR）** で順位付けする。Stage 1 で物理レイアウトを探索し、Stage 2 で最良レイアウトを固定してループスケジュールを探索する。全候補で `erminea_bench_sink` / `checksum_u64` 一致を検査する。

## 7. データ並列カーネル拡張（`spec`）

- **狭幅整数カラムとバイトパック**: `spec` テーブルは `f32`/`i32`/`u32` に加えて `u8`、`u16`、`i16`、`bool` と `(unpack_u8 word lane)`（`lane` は `0..=3`）、`(pack_u8x4 r g b a)` を扱う。
- **複数出力縮約**: 1 つのカーネルに複数の `(reduce <op> <expr>)` を宣言できる。生成される C11 / Wasm / WebGPU バンドルは `tile_steps * num_reduces` で `out_steps` を確保する。
- **カーネルテンプレート**: `(kernel_template <tpl> (<p1> ...) <clauses...>)` と `(instantiate_kernel <kname> <tpl> (<a1> ...))` で位置引数置換を行う。
- **ゼロコピー多段パイプライン**: `(pipeline <name> (table <T>) (steps <k1> <k2> ...))` は C11 `<spec>_bundle.h`、Wasm `_wasm.mjs`、WebGPU `_webgpu.mjs`（単一 `GPUCommandEncoder` 内で CPU リードバックなしに全段を記録）へ `erminea_<spec>_pipeline_<name>(...)` を出力する。
- **マルチワークグループ WebGPU Scan/Compact**: Scan/Compact カーネルは単一・複数ワークグループ共通で 3 パス `scan_wg_local` -> `scan_wg_spine` -> `scan_wg_scatter` をディスパッチする。

## 8. ホスト境界の設計パターン（決定可能性とゼロ確保の維持）

Erminea は **ヒープ文字列／動的コレクション**、**一般再帰／相互再帰**、**関数ポインタ／クロージャ** を意図的に除外する。動的拡張やコールバックが必要な場合は、**Sans-I/O 同伴 C11 ヘッダで `.ermn` カーネルを外側から包む**。

| 必要な機能 | コア `.ermn` から除外する理由 | `.ermn` + C11 ホストの定石 |
| :--- | :--- | :--- |
| 可変長文字列・動的コンテナ | ヒープ分離論理と OOM 経路が `QF_ABV` 決定可能性とゼロ確保を壊す | `(mut_slice u8 out_cap)` または `(cap dynamic)` 表上で索引・エスケープを書き、容量不足時に `NEED_GROW` と `required_cap` を `(out u32)` で返して C11 側で `realloc` する |
| コールバック・プラグイン呼び出し | 未知の呼び出し先の書き込み範囲と契約が分割 SMT 証明を壊す | 同一モジュール内分岐は `(enum ...)` + `(match ...)` で静的に処理し、外部副作用はアクションタグと引数を `(out ...)` で返して C11 側でディスパッチする |
| 再帰文法・木構造走査 | 非有界スタックが量化子／ランキング関数を要求しスタックオーバーフローを招く | 固定 `MAX_DEPTH` カウンタ／配列と明示カーソルを持つ有界 `for` ループで書き、`O(1)` スタックと深さ超過のフェイルクローズを同時証明する |
| 生バッファ貸し出し・外部 C 計算 | 任意の C 副作用がフレーム条件を無効化する | `(protocol ... (lease ... (c_abi "...")))` で生ポインタ固定貸し出しをモデル化する。外部 C 純粋計算が必要な場合は明示的 `requires`/`ensures` と Debug `assert` の信頼境界に隔離する |

### 例: C11 の可変長バッファラッパ

```c
/* 単一ヘッダの `erminea_u8_slice` / `erminea_u32_slice_len` / `erminea_u32_mut_cap` と `<spec>_req_<proc>` を利用 */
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
            !my_codec_req_encode_bounded(raw_u8, n32, (const uint8_t *)(*buf), cap32)) return false;
        status = my_codec_proc_encode_bounded(raw_u8, n32, (uint8_t *)(*buf), cap32, &out_len, &needed);
    }
    return status == MY_CODEC_STATUS_OK;
}
```

## 9. ホスト制御プレーン（`.ctrl.ermn`、`emit-ctrl-c`）

`erminea-ctrl` は `erminea-spec` のみに依存し、Bitwuzla SMT 信頼境界の外側に位置する（`"smt_verified": false`、`"verification": "structural_static"`）。純 S 式 `.ctrl.ermn` から `<stdbool.h>`、`<stddef.h>`、`<stdint.h>` のみを使うフリースタンディング C11 単一ヘッダ（`-Wall -Wextra -Werror -Wswitch -Wpedantic`）を生成する。

- `(env <CEnvType>)`、`(enum ...)` / `(extern_enum ...)`、継承・網羅 `(policy (<field> <ty>) ...)` 表。
- 直交 `(region <Name> (initial <State>) ...)` ツリーと非循環 `(on_enter (reset <region>...))`。
- リージョン別 `union` に重ねる葉状態限定 `(params ...)`（最大 64 B）と状態ガード付き `<prefix>_as_<state>[_mut]` ゲッター。
- `(scope (enter ...) (exit ...))` と `(hold <tok> <ty> (acquire ...) (release ...) (on_fail <Fallback>))` による正確な LCA 解放／取得順序、推移的 `on_fail` DAG 検証、および状態ガード付き `<prefix>_held_<tok>` ゲッター（所有状態外は `NULL`）。
- `(preempt <Name> (when <c_pred_fn>) ...)` と `<PREFIX>_ERR_PREEMPTED` 遷移ロック。
- 任意の `(transitions (trans <name> (from <S>) (to <D> | (reenter))) ...)` に対する `erminea_spec::check_protocol` BFS 到達可能性・デッドロック検査（省略時は LCA 正確な暗黙 `<prefix>_goto_<state>` ヘルパを生成）。
- `(watch_key <name> <ty> (read <fn>) (on_change <fn>))` フックと任意の `#ifdef <PREFIX>_TRACE` 64 要素リングトレース。

設計背景と採用範囲は [RFC-host-control-hsm.md](RFC-host-control-hsm.md) を参照。

## 10. 実験的有界・商レンズ双方向コーデック（`.lens.ermn`、`emit-lens-c`）

`erminea-lens` は `erminea-spec` のみに依存し、`erminea check` の `lenses` 欄に `"experimental": true`、`"verification": "qf_abv_disjoint_and_quotient"`、`"smt_verified": true` で報告される。Bitwuzla が全 `(alt ...)` 分岐ペアの `QF_ABV` 非交差と全 `(quotient ...)` デフォルトの完全消費受理を検証する。

- **コアコンビネータ**（純 S 式 `.lens.ermn`）: エンディアン数値（`u8`、`i8`、`u16_le`/`be`、`i16_le`/`be`、`u32_le`/`be`、`i32_le`/`be`、`u64_le`/`be`、`f32_le_finite`、`f64_le_finite`）、閉区間（`u8_in`、`u16_le_in`、`u32_le_in` 等）、除外集合（`(u8_except (<v1> ...))`、`(int_except <int_scalar> (<v1> ...))`）、`(as_enum ...)` / `(as_bitflags ...)`、`(const_bytes ...)` / `(bytes_hex ...)` / `(const_u*)`、`(bytes N)`、`(array K elem)`、`(pad_bytes ...)`、`(quotient sub (default ... | default_hex ...))`、`(align_pad 2|4|8 (fill u8))`、`(cstr_padded <N>)`、`(seq ...)`、`(dep_slice ...)`、`(dep_array ...)`、`(repeat_until_end (max_count <K>) <elem_lens>)`、`(length_prefixed ...)`、`(alt (branch ...) ...)`、および 0 バイトの `wire_offset` マーカ。
- **生成されるフリースタンディング C11 ヘッダ**（`<stdbool.h>`、`<stddef.h>`、`<stdint.h>`、`<string.h>` のみ）:
  - PascalCase 語境界の重複除去により C11 型名を短縮しつつ、`#define` マクロ名にはモジュール接頭辞を残す。
  - 定数タグ `alt` は `switch` 文へ展開し、`1 | 2 | 4 | 8` バイトの `ConstBytes` は整数ワード比較／書き込みを使い、固定長プレフィックス・配列は境界チェックを巻き上げる。
  - 生成 API: `*_parse_prefix`、`*_parse_exact`、`*_measure`、`*_emit`、`*_canon_in_place`、`*_canon_exact_in_place`、`*_canon`、`*_eq`、および `*_try_*` ラッパ。`wire_offset` を含むレンズは `*_emit_marked` と `*_try_emit_marked` も生成する。

理論モデルと ABI 契約は [RFC-quotient-lens.md](RFC-quotient-lens.md) を参照。

## 11. 実験的クラッシュ復旧・適合性状態モデル（`.model.ermn`、`emit-model-c`）

`*.model.ermn` は `erminea-spec::state_model` の純 `std` 明示状態 BFS モデル検査器で実行され、永続状態と揮発状態を分離したクラッシュ復旧・ライフサイクル仕様を検査する。

- **主な構文（`(state_model <name> ...)`）**:
  - `(max_states <N>)`: BFS 状態上限（既定 `50_000`、ハード上限 `500_000`）。
  - `(const <NAME> <val>)`、`(enum <Name> (<V1> <V2> ...))`。
  - 永続状態: `(durable <name> <domain> (init <v>))`、`(durable_array <name> (len <L>) <domain> (init <v>))`。電源断後も保持される。
  - 揮発状態: `(volatile <name> <domain> (init <v>))`、`(volatile_array <name> (len <L>) <domain> (init <v>))`。`crash_step` 実行時に宣言済みの初期値へ自動リセットされる。
  - 遷移と不変条件: `(step <name> [(choose (<v> <domain>))] (guard { ... }) <stmts...>)`、`(crash_step <name> <stmts...>)`、`(invariant <name> { ... })`。`stmts` では `set`、`set_at`、`let`、`var`、`set_var`、`when`、`if_stmt`、`for` を使える。
- **フリースタンディング C11/C++17 全遷移適合ランナー（`erminea emit-model-c`）**:
  - `malloc`・`<stdio.h>`・再帰を使わない単一ヘッダに、`<prefix>_model_init`、`<prefix>_model_reset_volatiles`、`<prefix>_model_try_step`、`<prefix>_model_check_invariants`、固定サイズ `<Prefix>ModelArena`、および `<prefix>_model_run_conformance` を出力する。
  - 呼び出し元の SUT アダプタに対して全到達遷移を実行し、乖離が見つかった場合は最短 BFS 反例トレースを整形する。
- **`erminea.ermn` マニフェスト指定**:

```lisp
(model "spec/kv_recovery.model.ermn"
  (out "generated/kv_recovery_model.h"))
```

実装例は [examples/erminea_kv](../../examples/erminea_kv) の `spec/kv_recovery.model.ermn` と `verify_and_bench_kv.c` を参照。
