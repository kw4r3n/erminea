# RFC: 1:1 isomorphic surface syntax (`{ ... }` infix blocks)

English | [日本語](ja/RFC-surface-syntax.md)

- **Status:** Implemented (`.ermn` S-expression structure with `{ ... }` Pratt infix blocks and `erminea canon-sexp`)
- **Date:** 2026-12-18 (implemented and updated 2026-12-20)
- **Crates:** `crates/erminea-spec`, `crates/erminea-cli`
- **External dependency budget:** `0` crates (100% Rust `std`, under 50 ms clean release build overhead)

## 1. Background and chosen architecture

In Erminea (`.ermn`), S-expressions fit declarative trees such as table definitions, physical schedules (`aos`, `soa`, `(groups ...)`), and context rules (`(forbid alloc lock syscall)`). Inside `requires`, `ensures`, `invariant`, `kernel`, and `proc`, however, nested parentheses raise human audit cost for arithmetic, bitwise conditions, and indexing.

Erminea keeps top-level declarations as S-expressions to preserve isomorphism with `erminea autotune` and `erminea autotune-host` and keep the parser zero-dependency. Inside any expression, predicate, or index slot, authors can write `{ ... }` Pratt infix blocks.

- The tokenizer in `crates/erminea-spec/src/sexp.rs` lowers `{ ... }` blocks 1:1 into canonical `Sexp::List` nodes without loss. The same lowering works uniformly across `spec` (`kernel`, `action`, `invariant`) and `host_spec` (`proc` `requires`, `ensures`, `let`, `when`, `for`, `return`).
- Run `erminea canon-sexp <file.ermn>` to dump and audit the exact expanded S-expression form.

## 2. Syntax safety rules enforced by the parser

Copying C operator precedence verbatim creates a gap between what a human reads and what Bitwuzla proves. The `{ ... }` Pratt parser in `sexp.rs` enforces four safety rules at parse time.

### 2.1 No unparenthesized mixing of bitwise operators

To eliminate C precedence bugs such as `flags & 1 == 0` parsing as `flags & (1 == 0)` and misreads of `a << 1 | 1`, mixing bitwise operators (`&`, `|`, `^`, `<<`, `>>`, `~`) with arithmetic, comparison, logical, or different bitwise operators without parentheses is a parse error. Write `(flags & 1) == 0` explicitly.

| Precedence (high to low) | Operators | Canonical S-expression | Associativity and safety rule |
| :--- | :--- | :--- | :--- |
| 1 (highest) | `f(a, b)`, `col[i]`, `FT.fld[i]`, `-x`, `!x`, `~x` | `(f a b)`, `(at col i)`, `(fk_at FT fld i)`, `(neg x)`, `(not x)`, `(~ x)` | Prefix and postfix |
| 2 | `*`, `/`, `%` | `(* a b)`, `(/ a b)`, `(% a b)` | Left-associative (no unparenthesized mixing with bitwise ops) |
| 3 | `+`, `-` | `(+ a b)`, `(- a b)` | Left-associative (no unparenthesized mixing with bitwise ops) |
| 4 | `<<`, `>>`, `&`, `^`, `\|` | `(<< a b)`, `(>> a b)`, `(& a b)`, `(^ a b)`, `(\| a b)` | Parse error if mixed with distinct operators without parentheses |
| 5 | `==`, `!=`, `<`, `<=`, `>`, `>=` | `(== a b)`, `(!= a b)`, `(< a b)`, `(<= a b)`, `(> a b)`, `(>= a b)` | Non-chaining (`a < b < c` is a parse error) |
| 6 | `&&` | `(and a b)` | Left-associative (short-circuit path-sensitive SMT) |
| 7 | `\|\|` | `(or a b)` | Left-associative (short-circuit path-sensitive SMT) |
| 8 (lowest) | `==>` (or `=>`) | `(=> p q)` | Right-associative (`p && q ==> r` lowers to `(=> (and p q) r)`) |

### 2.2 Preserve IEEE-754 floating-point associativity

In `QF_BVFP` and `QF_ABVFP`, `(a + b) + c` and `a + (b + c)` round differently. The Pratt parser builds a left-associated binary tree `(+ (+ a b) c)` verbatim and performs zero constant folding, algebraic rewriting, or reassociation during parsing.

### 2.3 Require `else` on pure conditional expressions

Expression-position conditionals require both branches (`if cond { then_expr } else { else_expr }`, lowered to `(if cond then_expr else_expr)`). Omitting `else` is a parse error. Use `(when { cond } ...)` for single-branch guard statements inside `proc`.

### 2.4 Forbid implicit casts and support hexadecimal literals

- Integer `0` and float `0.0` remain distinct. Use `to_i32(...)`, `to_u32(...)`, or `to_f32(...)` for explicit casts.
- Hexadecimal integer literals such as `{ 0xFFFFFFFF }` lower losslessly to canonical decimal atoms.

## 3. Example (`single_owner` procedure with `{ ... }`)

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
