# RFC: 1:1 同型サーフェス構文 (`{ ... }` 中置式ブロック) の設計と実装仕様

[English](../RFC-surface-syntax.md) | 日本語

- **ステータス**: Implemented（`.ermn` S 式構造＋`{ ... }` Pratt 中置式ハイブリッドとして実装完了、`erminea canon-sexp` 対応）
- **作成日**: 2026-12-18（2026-12-20 実装・更新）
- **対象クレート**: `crates/erminea-spec`, `crates/erminea-cli`
- **外部依存バジェット**: `0` crates（100% Rust `std` のみ、Clean Release ビルド増分 50 ms 未満）

## 1. 背景と採用アーキテクチャ（S 式トップ構造 × `{ ... }` 1:1 中置数式ブロック）

Erminea（`.ermn`）では、テーブル定義・物理スケジュール（`aos` / `soa` / `(groups ...)`）・コンテキスト制約（`(forbid alloc lock syscall)`）といった**宣言的ツリー構造**には S 式が最適である一方、`requires` / `ensures` / `invariant` / `kernel` / `proc` 内の**数式・ビット条件・添字式**では多重括弧が人間の目視監査コストを押し上げる。

そこで Erminea は、トップレベルの宣言木を S 式のまま維持（`erminea autotune` / `erminea autotune-host` との完全同型性・ゼロ依存 TCB を保持）しつつ、**任意の式・述語・添字位置に波括弧 `{ ... }` で Pratt 中置式ブロックを直接記述できるハイブリッド 1:1 同型構文**を採用した。

- `{ ... }` ブロックは `crates/erminea-spec/src/sexp.rs` のトークナイザ段階で正規 S 式ノード `Sexp::List` へ **1:1 無損失変換**されるため、`spec`（`kernel` / `action` / `invariant`）および `host_spec`（`proc` の `requires` / `ensures` / `let` / `when` / `for` / `return`）の**全構文で統一的に動作**する。
- `erminea canon-sexp <file.ermn>` により、任意の `.ermn` ファイルを展開済みの正規 S 式へ決定論的にダンプ・監査できる。

## 2. 形式検証器としての構文安全規約（4 つの罠の排除、実装済）

一般的な C 系言語の中置優先順位をそのまま持ち込むと、「人間が読んだ意味」と「Bitwuzla が証明した SMT 式」の間に乖離が生じる。`sexp.rs` の `{ ... }` Pratt パーサは以下の 4 規約を構文レベルで強制する。

### 2.1 ビット演算子の非混在・括弧強制（C 言語優先順位バグの排除）

C 言語由来の `flags & 1 == 0` が `flags & (1 == 0)` と解釈される事故、および `a << 1 | 1` の優先順位誤読を根絶するため、ビット演算子（`&`, `|`, `^`, `<<`, `>>`, `~`）を算術・比較・論理演算子や異種ビット演算子と**括弧なしで混在させた場合は即座にパースエラー**とする（`(flags & 1) == 0` のように明示括弧を要求する）。

| 優先度（高→低） | 演算子 | 正規 S 式への 1:1 変換 | 結合性・安全制約 |
| :--- | :--- | :--- | :--- |
| 1（最高） | `f(a, b)` / `col[i]` / `FT.fld[i]` / `-x` / `!x` / `~x` | `(f a b)` / `(at col i)` / `(fk_at FT fld i)` / `(neg x)` / `(not x)` / `(~ x)` | 前置・後置 |
| 2 | `*`, `/`, `%` | `(* a b)`, `(/ a b)`, `(% a b)` | 左結合（ビット演算との無括弧混在禁止） |
| 3 | `+`, `-` | `(+ a b)`, `(- a b)` | 左結合（ビット演算との無括弧混在禁止） |
| 4 | `<<`, `>>`, `&`, `^`, `\|` | `(<< a b)`, `(>> a b)`, `(& a b)`, `(^ a b)`, `(\| a b)` | **異種演算子との無括弧混在は構文エラー** |
| 5 | `==`, `!=`, `<`, `<=`, `>`, `>=` | `(== a b)`, `(!= a b)`, `(< a b)`, `(<= a b)`, `(> a b)`, `(>= a b)` | **非連鎖**（`a < b < c` は構文エラー） |
| 6 | `&&` | `(and a b)` | 左結合（短絡パス感度付き SMT 検証） |
| 7 | `\|\|` | `(or a b)` | 左結合（短絡パス感度付き SMT 検証） |
| 8（最低） | `==>`（または `=>`） | `(=> p q)` | **右結合**（`p && q ==> r` は `(=> (and p q) r)`） |

### 2.2 IEEE-754 浮動小数点の結合順序保存

`QF_BVFP` / `QF_ABVFP` において `(a + b) + c` と `a + (b + c)` は丸め結果が異なる。Pratt パーサは左結合の 2 項木 `(+ (+ a b) c)` を機械的に構築するのみとし、パーサ段階での代数変形・定数畳み込み・再結合を一切行わない。

### 2.3 `else` 必須の純粋条件式 `if cond { a } else { b }`

式位置の条件分岐は必ず両分岐を持つ `if cond { then_expr } else { else_expr }`（正規 S 式 `(if cond then_expr else_expr)`）のみを許可し、`else` を欠く片側 `if` 式は構文エラーとする（手続き `proc` 内の片側ガード文には明示キーワード `(when { cond } ...)` を用いる）。

### 2.4 暗黙キャストの完全禁止と 16 進リテラル対応

- `0`（整数リテラル）と `0.0`（`f32` リテラル）を厳密に区別し、型変換は `to_i32(...)` / `to_u32(...)` / `to_f32(...)` で明示する。
- `{ 0xFFFFFFFF }` などの 16 進整数リテラルをサポートし、正規 10 進アトム文字列へ無損失変換する。

## 3. 実コード記述例（`single_owner` + `proc` + `{ ... }`）

```lisp
(proc hit_test_row_proved
  (ctx ui_main)
  (read cell_tags cell_x cell_w)
  (params (base u32) (cols u32) (px i32))
  (returns u32)
  (requires { cols <= table_cap && base <= table_cap - cols })
  (ensures  { result <= cols })
  (for col 0 cols
    (let idx u32 { base + col })
    (when { (cell_tags[idx] & 2) == 0 }
      (let cx i32 { to_i32(cell_x[idx]) })
      (let cw i32 { to_i32(cell_w[idx]) })
      (when { px >= cx && px < cx + cw }
        (return col))))
  (return cols))
```
