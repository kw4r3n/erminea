# Erminea の数理的基礎と形式意味論

[English](../MATHEMATICAL_FOUNDATIONS.md) | 日本語

本書は、Erminea が扱う形式仕様、決定可能な量化子なし SMT 断片、有界ホスト手続きの記号実行、状態遷移系、有界・商レンズ、階層状態機械（HSM）、浮動小数誤差束、並列モノイド縮約、Roofline モデル、および信頼計算基盤（TCB）の境界を数理的に定式化する解説文書である。各定義と証明義務は、現在のワークスペース実装に直接対応している。

> [!NOTE]
> 本資料は AI を用いてワークスペース実装から作成されている。記述や数式には誤りが含まれ得る点に留意し、厳密な挙動は各クレートの Rust 実装および `erminea check` / Bitwuzla の検証出力を正として確認すること。

---

## 1. 仕様層と物理スケジュール層の分離と前方模倣

Erminea の中核設計は、「何を満たすべきか（仕様）」と「どのメモリ配置と命令列で実行するか（物理スケジュール）」を分離し、両者を審判（`erminea-judge`）による変換検証（Translation Validation）で結び付ける点にある。

抽象仕様 $\mathcal{S}$ を 4 つ組

$$\mathcal{S} = (\Sigma, I, \Delta_{\mathcal{S}}, \approx_{\mathsf{Policy}})$$

として定義する。ここで $\Sigma$ は論理テーブルおよび有界バイトスライス上の抽象状態空間、$I \subseteq \Sigma$ は状態不変条件、$\Delta_{\mathcal{S}} : \Sigma \rightharpoonup \Sigma \times \mathcal{O}$ は純粋な参照遷移（および出力領域 $\mathcal{O}$ への写像）、$\approx_{\mathsf{Policy}}$ は観測値に対する同値または誤差許容関係を表す。

一方、物理スケジュール $\mathcal{H}$ を 3 つ組

$$\mathcal{H} = (\Sigma_{\mathrm{phys}}, \alpha, \Delta_{\mathcal{H}})$$

として定義する。ここで $\Sigma_{\mathrm{phys}}$ は `AoS` / `SoA` / `AoSoA<L>` / Workgroup 共有 SRAM などの物理状態空間、$\alpha : \Sigma_{\mathrm{phys}} \to \Sigma$ は物理状態から論理状態への抽象化写像、$\Delta_{\mathcal{H}}$ は実装遷移である。

審判が証明する改良条件（前方模倣、Forward Simulation）は次式で表される。

$$\forall \sigma_{\mathrm{phys}} \in \Sigma_{\mathrm{phys}}.\; I(\alpha(\sigma_{\mathrm{phys}})) \land \mathsf{Pre}(\alpha(\sigma_{\mathrm{phys}})) \implies \alpha(\Delta_{\mathcal{H}}(\sigma_{\mathrm{phys}})) \approx_{\mathsf{Policy}} \Delta_{\mathcal{S}}(\alpha(\sigma_{\mathrm{phys}}))$$

多段ヒューリスティック最適化コンパイラでは各最適化パスそのものが信頼計算基盤（TCB）に入る。Erminea の変換検証構造では、物理配置変更や閉形式近似を探索する側（人間または AI）を TCB から除外し、TCB を審判の SMT 変換器と下流コード生成器（および外部ソルバ `bitwuzla` とツールチェーン）へ縮退させる。

### 入力種別ごとの数理構造と検証手続き

| 入力ファイル / 層 | 主クレート | 数理構造 | 決定手続き / 検査手法 | 検証グレード |
| :--- | :--- | :--- | :--- | :--- |
| `*.spec.ermn`（`host_spec`） | `erminea-spec`, `erminea-judge` | 有界手続き + 2 状態契約 + `(law ...)` + `(protocol ...)` | Bitwuzla `QF_BV` / `QF_ABV` / `QF_ABVFP` + BFS | `smt_verified: true` |
| `*.spec.sexp`（`spec`） | `erminea-spec`, `erminea-judge` | 論理表 + 離散 `(action ...)` + 数値 `(kernel ...)` | Bitwuzla `QF_BV` / `QF_BVFP` / `QF_ABVFP` + BFS + 差動実行 | `proved` / `(bounded N)` / `assumed` |
| `*.lens.ermn` | `erminea-lens` | 有界・商部分同型 $L : S_L / {\sim_S} \leftrightarrow V_L / {\sim_V}$ | Bitwuzla `QF_ABV` + 静的区間解析 | 実験的（`smt_verified: true`） |
| `*.model.ermn` | `erminea-spec`, `erminea-ir` | 永続・揮発分離遷移系 $\Sigma_{\mathrm{model}} = D \times V$ | 明示状態 BFS（上限 `max_states`）+ C11 全遷移適合検査 | 実験的（有界空間で網羅） |
| `*.ctrl.ermn` | `erminea-ctrl` | 根付き森 $T_r$ + 直交積 + `on_fail` DAG | 静的木/DAG 検査（任意の `transitions` BFS） | `structural_static`（`smt_verified: false`） |

検証グレードと運用境界の詳細は [SECURITY.md](../../SECURITY.md) を参照する。

---

## 2. 自由項代数と `{ ... }` 中置式脱糖の同型性

Erminea の正規表現は、ソース位置 `Span` を除けば S 式が生成する自由項代数 $\mathcal{T}_{\mathrm{sexp}}$ である。`crates/erminea-spec/src/sexp.rs` は、宣言木を S 式のまま保ち、任意の式位置の `{ ... }` ブロックを Pratt パーサによる部分写像

$$\delta : \mathcal{T}_{\mathrm{infix}} \rightharpoonup \mathcal{T}_{\mathrm{sexp}}$$

で 1 対 1 に `Sexp::List` へ脱糖する（`erminea canon-sexp` で展開結果を監査できる）。

人間が読んだ構文木と SMT に渡る意味木が食い違わないよう、$\operatorname{dom}(\delta)$ には以下の 4 つの排除規約を課す（[RFC-surface-syntax.md](RFC-surface-syntax.md)）。

1. **ビット演算子の無括弧混在禁止**: `&`, `|`, `^`, `<<`, `>>`, `~` を算術演算子、比較演算子、論理演算子、または異種ビット演算子と括弧なしで混在させた式は $\operatorname{dom}(\delta)$ から除外し、構文エラーとする。
2. **比較演算の非連鎖**: `==`, `!=`, `<`, `<=`, `>`, `>=` は非結合であり、$a < b < c$ のような連鎖比較を拒否する。
3. **全分岐必須の純粋条件式**: 式位置の条件分岐は `if c { a } else { b }`（脱糖後 `(if c a b)`）のみを許可し、`else` を欠く片側 `if` 式を除外する。
4. **浮動小数結合順序の保存**: IEEE-754 の丸め付き加算 $\oplus_{32}$ は非結合（一般に $(a \oplus_{32} b) \oplus_{32} c \neq a \oplus_{32} (b \oplus_{32} c)$）であるため、パーサは左結合 2 項木 `(+ (+ a b) c)` を構築するだけであり、再結合や定数畳み込みを行わない。

### `erminea fmt` の正規 AST 保存則とべき等性

`crates/erminea-spec/src/fmt.rs` の `fmt_ermn_source` は、コメント、空行、表面アトム表記（`0xFF` 等）、および `{ ... }` ブロックを保持する具象構文木（CST）$\mathcal{T}_{\mathrm{cst}}$ を整形したのち、再パース結果を位置情報消去付き正規直列化 $\vec{\pi}_{\mathrm{canon}}$（`Sexp::to_canonical_string`）で比較する。

$$\vec{\pi}_{\mathrm{canon}}\bigl(\mathrm{parse\_sexp\_many}(s)\bigr) = \vec{\pi}_{\mathrm{canon}}\bigl(\mathrm{parse\_sexp\_many}(\mathrm{fmt}(s))\bigr)$$

この等式が成立しない場合、フォーマッタはフェイルクローズでエラーを返す。結果として整形処理は意味保存かつべき等（$\mathrm{fmt}(\mathrm{fmt}(s)) = \mathrm{fmt}(s)$）である。

---

## 3. 決定可能な量化子なし SMT 断片と Skolem 化

Erminea のコアは、動的ヒープ確保、可変長コレクション、一般再帰および相互再帰、関数ポインタ、クロージャを言語から除外する。これにより、生成されるすべての検証条件（VC）が Bitwuzla で決定可能な量化子なし一階述語論理（Quantifier-Free SMT）断片に収まる。

### 使用する SMT-LIB2 理論

1. **`QF_BV`（固定幅ビットベクタ論理）**: 各幅 $w \in \{8, 16, 32, 64\}$ のビット列 $\mathbb{B}^w \cong \mathbb{Z}/2^w\mathbb{Z}$ 上の剰余算術、ビット論理、符号付き／符号なし比較を扱う。bit-blasting により SAT へ帰着でき、決定可能（NP 完全）である。`(protocol ...)` の帰納証明とデッドロック検査、および一部カーネルの整数等価証明で用いる。
2. **`QF_ABV`（外延的配列付きビットベクタ論理）**: `QF_BV` に McCarthy の関数配列 $\mathsf{Array}(\mathbb{B}^{32}, \mathbb{B}^w)$ を加える。次の読み書き公理と外延性公理に従う。
   $$\mathsf{select}(\mathsf{store}(A, i, v), j) = \mathsf{ite}(i = j, v, \mathsf{select}(A, j))$$
   $$\bigl(\forall i.\; \mathsf{select}(A, i) = \mathsf{select}(B, i)\bigr) \implies A = B$$
   バイトスライス、テーブル列、およびレンズの記号バッファ検証で用いる。
3. **`QF_BVFP` / `QF_ABVFP`（IEEE-754 浮動小数論理）**: `Float32`（`(_ FloatingPoint 8 24)`）および `Float64`（`(_ FloatingPoint 11 53)`）の丸めモード（`RNE`, `RTZ`）、符号付きゼロ、非正規化数、$\pm\infty$、`NaN` をビット単位で厳密に表現する。浮動小数から整数への飽和変換（`sat_f32_to_i32_smt` / `sat_f32_to_u32_smt`、`crates/erminea-judge/src/smt_util.rs`）も `ite` と `fp.to_sbv` / `fp.to_ubv` で定義する。

### 全称フレーム条件の Skolem 化

テーブルの容量 $N$ やバイトスライス上の「対象外スロットは変化しない」という全称命題

$$\forall k \in \mathbb{B}^{32}.\; (k <_u N) \implies \Phi(\sigma, \sigma', k)$$

を量化子あり論理へ上げずに反駁するため、`crates/erminea-judge/src/action_smt.rs`（`capacity` と自由変数 `k`）および `examples/erminea_kv/spec/kv_page.spec.ermn` の `(law ...)`（`w_idx`, `w_pos`）は、新鮮な Skolem 定数 $k : \mathbb{B}^{32}$ を導入し、否定式の充足可能性

$$\mathsf{SAT}\bigl((k <_u N) \land \neg \Phi(\sigma, \sigma', k)\bigr)$$

を検査する。自由変数 $k$ の充足解が存在しない（`UNSAT`）ことは、任意の対象インデックス $k \in [0, N)$ について $\Phi$ が成り立つことと論理的に同値である。`action_smt.rs` の `proved` 階層では `capacity` を記号値 $1 \le_u \mathrm{capacity} \le_u 2^{30}$ として全容量で検証し、`(bounded N)` では $\mathrm{capacity} \le_u N$ に限定する。`assumed` は証明を省略し Debug ビルド時の `ensures` アサーションへ委ねる（`--forbid-assumed` で拒否可能）。

---

## 4. 有界ホスト手続き (`host_proc`) の記号実行と境界補題

`crates/erminea-judge/src/host_proc_smt/mod.rs` は、各 `(proc ...)` をパス感度付き SSA 形式で記号実行し、`QF_ABV`（浮動小数を含む場合は `QF_ABVFP`）の検証条件へ落とす。

### 4.1 記号状態、合流、全経路初期化、外部キー整合

記号状態は 6 つ組

$$\Gamma = (\mathsf{pc}, \mathsf{Vars}, \mathsf{Outs}, \mathsf{Cols}, \mathsf{Fks}, \mathsf{Slices})$$

である。ここで $\mathsf{pc}$ は到達パス条件、`Outs` は各 `(out <ty>)` パラメータに対する値と初期化フラグの対 $(v_x, b_x) \in \tau_x \times \mathbb{B}$ を保持する。

条件分岐 $c$ の合流点では、到達条件を $\mathsf{pc}' = \mathsf{pc}_T \lor \mathsf{pc}_E$ とし、スカラ、初期化フラグ、および配列のすべてに $\phi(c, X_T, X_E) = \mathsf{ite}(c, X_T, X_E)$ を適用する（片側が `pc == false` の早期リターン経路なら他方をそのまま採用する）。

主な安全性義務は次の通りである。

- **テーブルおよび外部キー境界**: 列アクセス `col[idx]` で $\mathrm{idx} <_u \mathrm{table\_cap}$、外部キー `(fk FT)` 列への書き込みで $v <_u \mathrm{cap}(FT)$、および `FT.fld[idx]` で $\mathrm{idx} <_u \mathrm{cap}(FT)$ を課す。
- **`(out <ty>)` 全経路初期化**: `out` 変数の読み出し位置で $\mathsf{pc} \implies b_x$、およびすべての `return` パス（`void` の fallthrough を含む）で $\mathsf{pc}_{\mathrm{ret}} \implies \bigwedge_{x \in \mathrm{Out}} b_x$ を課す。
- **算術トラップ不在**: 符号なし減算で $\mathrm{lhs} \ge_u \mathrm{rhs}$、除算／剰余で除数 $\neq 0$、シフト量で $\mathrm{sh} <_u \mathrm{width}$ を課す。

### 4.2 33-bit オーバーフロー回避スライス境界補題

バイト配列インデックスは $\mathbb{B}^{32}$ だが、2 つの 32-bit 非負整数の和は最大 $2^{33} - 2$ に達し、33 bit を要する。$\iota : \mathbb{B}^{32} \to \{0, \dots, 2^{32} - 1\}$ を符号なし整数への埋め込み、$+_{32}, -_{32}$ を $\bmod 2^{32}$ 演算とするとき、32-bit 加算を直接比較すると折り返しによる健全性破綻が生じる。

`host_proc_smt/mod.rs` および `erminea-lens/src/smt.rs` は、以下の 2 つの同値補題によって 33-bit の数学的境界を 32-bit 演算のみで正確に強制する。

**補題 1（可変長スパン、`copy_slice`, `fill_slice`, `SliceEqLit`, `has_bytes`）**

任意の $\mathrm{off}, n, \mathrm{len} \in \mathbb{B}^{32}$ に対して次が成り立つ。

$$\iota(\mathrm{off}) + \iota(n) \le \iota(\mathrm{len}) \iff (\mathrm{off} \le_u \mathrm{len}) \land \bigl(n \le_u (\mathrm{len} -_{32} \mathrm{off})\bigr)$$

*証明*: 左辺を仮定すると $\iota(n) \ge 0$ より $\iota(\mathrm{off}) \le \iota(\mathrm{len})$ が従い、減算 $\mathrm{len} -_{32} \mathrm{off}$ は借り（アンダーフロー）を起こさない。したがって $\iota(\mathrm{len} -_{32} \mathrm{off}) = \iota(\mathrm{len}) - \iota(\mathrm{off}) \ge \iota(n)$ である。逆に右辺を仮定すると $\iota(\mathrm{off}) \le \iota(\mathrm{len})$ より $\iota(\mathrm{len} -_{32} \mathrm{off}) = \iota(\mathrm{len}) - \iota(\mathrm{off})$ であり、$\iota(n) \le \iota(\mathrm{len}) - \iota(\mathrm{off})$ から $\iota(\mathrm{off}) + \iota(n) \le \iota(\mathrm{len})$ を得る。$\square$

**補題 2（固定幅 $w$ バイト読み書き、`ByteRead`, `write_u*_le/be`）**

任意の $\mathrm{pos}, \mathrm{len} \in \mathbb{B}^{32}$ および $w \in \{1, 2, 4, 8\}$ に対して次が成り立つ。

$$\iota(\mathrm{pos}) + w \le \iota(\mathrm{len}) \iff \bigl(\mathrm{pos} \le_u (2^{32} - 1 - w)\bigr) \land \bigl((\mathrm{pos} +_{32} w) \le_u \mathrm{len}\bigr)$$

*証明*: 左辺と $\iota(\mathrm{len}) \le 2^{32} - 1$ から $\iota(\mathrm{pos}) \le 2^{32} - 1 - w$ が従う。ゆえに $\mathrm{pos} +_{32} w$ は桁上がり（オーバーフロー）せず $\iota(\mathrm{pos} +_{32} w) = \iota(\mathrm{pos}) + w \le \iota(\mathrm{len})$ となる。逆も同様に、最初の条件が桁上がり不在を保証するため第 2 条件が直接 $\iota(\mathrm{pos}) + w \le \iota(\mathrm{len})$ を与える。$\square$

複数バイトのエンディアン読み書きは、`Array(BV32, BV8)` 上のバイト単位 `store` および `select` の `concat` で構成する。これにより、非整列アクセスや部分的に重なり合う読み書きの往復関係がビット単位で正確にモデル化される。

### 4.3 `for` ループの展開と Hoare 帰納検証

`(for i s e ...)` では実効終端を $\mathrm{eff\_end} := \mathsf{ite}(s <_u e, e, s)$ と定義する。

- **定数上限展開**: `(law ...)` 内（`unroll K`）、または `max_iters <= 32` かつ `(invariant ...)` が省略された `proc` 内では、ループを $K$ 回展開する。`(law ...)` では残余区間が残らないこと、すなわち $(s <_u e) \implies (e -_{32} s \le_u K)$ を `law_for_unroll_bound` 義務として証明する。
- **Hoare 帰納検証**: `(invariant I)` を持つループでは、本体内で更新され得る変数・出力・列・外部キー・スライス集合 $\mathcal{M}$ を構文抽出し、次の 3 段階を検証する。
  1. **基底条件（Initiation）**: $\mathsf{pc}_0 \implies I[i \mapsto s]$ の否定が `UNSAT`。
  2. **帰納段階（Consecution）**: $\mathcal{M}$ を新鮮な記号値 $\vec{x}_{\mathrm{havoc}}$ へ置換し、$\mathsf{pc}_0 \land (s \le_u i <_u \mathrm{eff\_end}) \land I(\vec{x}_{\mathrm{havoc}}, i)$ の下で本体を記号実行したとき、継続経路では $I(\vec{x}', i +_{32} 1)$、`break` 経路では $I(\vec{x}_{\mathrm{brk}}, i)$ の否定が `UNSAT`。
  3. **脱出状態（Exit）**: ループ後に $\mathcal{M}$ を $\vec{x}_{\mathrm{post}}$ へ havoc し、`break` がなければ $i = \mathrm{eff\_end}$、`break` があれば $s \le_u i_{\mathrm{exit}} \le_u \mathrm{eff\_end}$ と $I(\vec{x}_{\mathrm{post}}, i_{\mathrm{exit}})$ をパス条件に合流させる。

### 4.4 2 状態契約、`restrict` 非重複、DAG 呼び出し検証 vs `(law ...)` 展開

- **`old` と `slice_unchanged`**: `ensures` 内の `old(e)` は手続き入口の記号状態 $\Gamma_{\mathrm{entry}}$ で $e$ を評価する。`slice_unchanged(buf)` は `QF_ABV` の外延的配列等式 $A_{\mathrm{cur}} = A_{\mathrm{entry}}$ を生成し、エラー復帰時の部分書き込みバグ（1 バイトでも書き換えてから非 0 ステータスを返す誤り）を検出する。
- **C11 境界ラッパ**: `crates/erminea-ir/src/host_proc_c.rs` は、事前条件述語 `<spec>_req_<proc>` と、`(out ...)` ポインタの `NULL` 検査および事前条件確認に失敗した際アボートせず `false` を返す `<spec>_try_<proc>` を各単一ヘッダに埋め込む。`mut_slice` 引数同士の非重複は C11 `restrict` の前提と対応する。
- **モジュラー DAG 呼び出しと純粋ヘルパ合同性**: 手続き呼び出しグラフは非循環 DAG に制限される。`proc` 同士の検証では、呼び出し側で被呼出側の `requires` を証明し、被呼出側の `ensures` を新鮮な Skolem 戻り値／出力上で仮定する。さらに純粋ヘルパ呼び出し履歴 `pure_call_log`（`host_proc_smt/mod.rs`）は、同一関数・同一引数（読み込み列および FK 配列を含む）に対して戻り値の一致を強制する合同公理
  $$\bigwedge_r (a_r = a_r') \implies (\mathrm{ret} = \mathrm{ret}')$$
  を追加する。
- **`(law ...)` による代数法則証明**: 複数の手続き呼び出しを跨ぐ往復則・保存則（例 `kv_page.spec.ermn` の `law_delete_skolem_witness_shift`）は、`unroll K` の下で DAG 呼び出しを記号 `slice_buf` 配列上へインライン展開し、`assert` 違反の不在を証明する。

---

## 5. 仕様プローブ (`erminea probe`) のメタ論理

演繹検証 $\mathsf{Requires}(\sigma) \land \mathsf{Body}(\sigma, \sigma') \implies \mathsf{Ensures}(\sigma, \sigma')$ だけでは、前提が矛盾している空虚な成功（$\mathsf{Requires} \equiv \bot$）や、事後条件が弱すぎる（$\mathsf{Ensures} \equiv \top$）仕様を見逃す。`crates/erminea-judge/src/probe.rs` および `crates/erminea-judge/src/host_proc_smt/probe.rs` は、次の双対 SMT クエリで仕様自体の欠陥を検出する。

1. **事前条件の非空虚性（Vacuity）**: 領域制約 $\mathsf{Domain}(\sigma)$ の下で
   $$\mathsf{SAT}\bigl(\mathsf{Domain}(\sigma) \land \mathsf{Requires}(\sigma)\bigr)$$
   を検査する。`UNSAT` の場合はハードエラー（`vacuous`）として拒否する。
2. **帰還パスおよび法則 `assert` の到達可能性**: 各 `return` 経路（および `void` fallthrough）のパス条件 $\mathsf{pc}_\pi$、ならびに各 `(law ...)` 内の `assert` 到達条件について $\mathsf{SAT}(\mathsf{pc}_\pi)$ を検査する。`UNSAT` は到達不能分岐（`unreachable_return` / `unreachable_law_assert`）として報告する。
3. **事後条件の関係的決定性（Determinism）**: 同一の事前状態 $\sigma$ を共有し、独立に導入した 2 つの事後状態証人 $\sigma_1', \sigma_2'$（戻り値、`(out ...)` 変数、書き込み対象テーブル列／スライスの点または範囲書き込みサイト $\mathcal{W}$）に対して
   $$\mathsf{SAT}\bigl(\mathsf{Domain}(\sigma, \sigma_1', \sigma_2') \land \mathsf{Requires}(\sigma) \land \mathsf{Ensures}(\sigma, \sigma_1') \land \mathsf{Ensures}(\sigma, \sigma_2') \land (\sigma_1' \neq_{\mathcal{W}} \sigma_2')\bigr)$$
   を検査する。ここで浮動小数比較には `(not (fp.eq x1 x2))`、整数・ビットベクタには `(not (= x1 x2))` を用いる。`SAT` なら 2 通りの異なる出力が同じ仕様を満たすため、`under_constrained` として反例証人付きで報告する。`UNSAT` なら `ensures` が書き込み対象と出力を一意に定めている（`deterministic`）。
4. **純粋ヘルパ合同性**: プローブ時の `det_vc` も `pure_call_log` の合同公理を保持して評価する。

---

## 6. 非同期プロトコル・C FFI Lease・クラッシュ復旧遷移系

### 6.1 ホスト `(protocol ...)` と C FFI Lease の帰納証明

`crates/erminea-judge/src/host_proto_smt.rs` は、グローバル世代番号 `active_ep` と $K = \mathsf{proof\_slots}$ 個のスロット $(q_l, \mathrm{ep}_l, \mathrm{cep}_l)$ からなる有限状態空間

$$\Sigma_{\mathrm{proto}} = \{0, \dots, E_{\max}\} \times \bigl(Q \times \{0, \dots, E_{\max}\}^2\bigr)^K$$

を `QF_BV` でモデル化する。各スロットは $\mathrm{ep}_l \le_u \mathrm{active\_ep}$、$\mathrm{cep}_l \le_u \mathrm{active\_ep}$ を満たし、不変条件 `forbid_state_epoch_mismatch(s)` は $(q_l = s) \implies (\mathrm{ep}_l = \mathrm{cep}_l)$ を課す。`cep_l` は遷移発火時の世代スナップショットを表す。

実行する 4 つの `QF_BV` 義務は次の通りである。

1. **1 ステップ帰納安全性（`inductive_safety_unbounded`）**: 任意の有効事前状態 $\sigma$ と任意アクション $a$（スロット遷移または `epoch_bump`）に対し
   $$\mathsf{UNSAT}\bigl(\mathsf{Inv}(\sigma) \land \mathsf{StepValid}(\sigma, a, \sigma') \land \mathsf{Viol}(\sigma, a, \sigma')\bigr)$$
   を証明する。ここで $\mathsf{Viol}$ は、状態一致時の世代不一致（`forbid_state_epoch_mismatch`）と、`(lease ... (pin buf len))` による固定中状態での対象フィールド読み書き違反（`forbid_access_in_state`）の論理和である。
2. **帰納デッドロック不在（`deadlock_freedom_unbounded`）**: 任意の有効状態から少なくとも 1 つの遷移が発火可能であること
   $$\mathsf{UNSAT}\Bigl(\mathsf{Inv}(\sigma) \land \neg \bigvee_a \mathsf{Enabled}(\sigma, a)\Bigr)$$
   を証明する。
3. **遷移非空虚性（`protocol_non_vacuity`）**: 各ステップ $s$ および `epoch_bump` について $\mathsf{SAT}(\mathsf{Inv}(\sigma) \land \mathsf{Enabled}(\sigma, s))$ を確認する。
4. **初期状態からの 8 ステップ有界モデル検査（`bmc_init_k8`）**: 初期状態（`active_ep = 0`、全スロット `init_state`）から深さ $k = 8$ までの全インターリーブを検査し、違反があれば最短反例トレースを抽出する。

さらにコンテキスト宣言 `(context audio_rt (forbid alloc lock syscall))` がスレッドごとの能力制約を静的に分離する。計算 IR 側では、CPU と GPU の共有スロットを線形 Typestate トークン（`Slot<Free> -> Slot<GpuInFlight(ep)> -> Slot<Free>`）として表現する設計を採る（[DESIGN-v0.md](DESIGN-v0.md) §3.2）。

### 6.2 クラッシュ復旧状態モデル (`*.model.ermn`) と全遷移適合検査

`crates/erminea-spec/src/state_model.rs` は、電源喪失後も残る永続状態空間 $D$ と揮発 RAM 状態空間 $V$ の直積遷移系

$$\Sigma_{\mathrm{model}} = D \times V, \qquad D = \prod_i [l_i^d, u_i^d], \qquad V = \prod_j [l_j^v, u_j^v]$$

を定義する。初期状態を $\sigma_0 = (d_0, v_0)$ とすると、遷移関係は通常ステップ $\to_{\mathrm{step}}$ とクラッシュステップ $\to_{\mathrm{crash}}$ の和 $\to \;=\; \to_{\mathrm{step}} \cup \to_{\mathrm{crash}}$ である。`crash_step` は揮発射影

$$\pi_{\mathrm{crash}}(d, v) = (d, v_0)$$

を適用して全揮発変数を初期値へ戻したのち、任意の障害タグ付け（例 `phase := Crashed`）を実行する。これにより、[examples/erminea_kv](../../examples/erminea_kv) の ARIES `NO-STEAL` およびコミット途中電源喪失（`Committing` からの `power_loss`）が厳密に再現される。

明示状態 BFS は、到達可能状態集合 $\mathcal{R} = \{\sigma \mid \sigma_0 \to^* \sigma\}$ に対し $|\mathcal{R}| \le \mathsf{max\_states}$ が成立する限り完全（Sound and Complete）であり、$\forall \sigma \in \mathcal{R}.\; I(\sigma)$ およびデッドロック不在を検査する。`max_states` 超過時は未検証領域を見逃さないよう失敗を返す。

`emit-model-c`（`crates/erminea-ir/src/state_model_c.rs`）は、動的確保ゼロ・再帰ゼロの C11/C++17 単一ヘッダ適合ランナーを生成する。生成ランナーはオープンアドレス法のハッシュ表、BFS 親ポインタ木、および明示 DFS スタックを持ち、到達可能な全遷移 $(u, a, w) \in \mathcal{R} \times \mathcal{A} \times \mathcal{R}$ を実際の C11 実装（SUT）に対して実行して前方模倣を検査する。乖離を検出した場合は BFS 親ポインタから最短反例トレースを復元する。

---

## 7. 有界・商レンズ (`erminea-lens`) の双方向部分同型

`crates/erminea-lens` は、`erminea-spec` のみに依存し、ワイヤバイト列 $S_L \subseteq \Sigma^*$ と C11 値表現 $V_{\mathrm{mem}}$ の間の双方向コーデックを単一仕様から合成する（[RFC-quotient-lens.md](RFC-quotient-lens.md)）。

### 7.1 商部分同型と `wire_offset` 観測座標

C11 値空間を $V_{\mathrm{mem}} \cong V_{\mathrm{sem}} \times O$ と直積分解する。ここで $O = (\mathbb{Z}/2^{32}\mathbb{Z})^m$ は 0 バイトの `wire_offset` 観測フィールド群である。`<mod>_<lens>_eq(a, b)` が定める値同値関係 $a \sim_V b \iff \pi_{\mathrm{sem}}(a) = \pi_{\mathrm{sem}}(b)$ は、`wire_offset` と単位型コンビネータ（`const_bytes`, `pad_bytes`, `align_pad`, `quotient`）を無視し、IEEE-754 浮動小数をビット単位の `memcmp` で比較する。これにより、`NaN` や $\pm 0.0$ を含めて $\sim_V$ は真の反射的同値関係になる。

各レンズ項 $L$ は、部分同型

$$L : S_L / {\sim_S} \;\xleftrightarrow{\;\sim\;}\; V_L / {\sim_V}$$

を実装し、次の性質を満たすよう構成する。

- **`PutGet`（意味保存）**: $\mathrm{measure}(v) = \mathrm{Ok}(n)$ を満たす全 $v \in V_{\mathrm{mem}}$ について、$\mathrm{parse\_exact}(\mathrm{emit}(v)) = \mathrm{Ok}(v')$ かつ $v' \sim_V v$。また `emit_marked` が $v \mapsto v_{\mathrm{marked}}$ と観測座標を更新して成功した場合、全活性フィールド（`wire_offset` を含む）で $v' = v_{\mathrm{marked}}$ が一致する。
- **`GetPut`（商正規化）**: $\mathrm{parse\_exact}(s) = \mathrm{Ok}(v)$ なら $\mathrm{emit}(v) = \mathrm{Ok}(\mathrm{canon}(s))$ かつ $\mathrm{canon}(s) \sim_S s$。ここでワイヤ同値関係は $s_1 \sim_S s_2 \iff \mathrm{parse\_exact}(s_1) = \mathrm{Ok}(v_1) \land \mathrm{parse\_exact}(s_2) = \mathrm{Ok}(v_2) \land v_1 \sim_V v_2$ で定める。
- **長さ保存とべき等性**: すべての商コンビネータは受理バイト長を保存する（$|\mathrm{canon}(s)| = |s|$）。
  - `pad_bytes(N, fill)`: $N$ バイトを読み、`fill` で上書きする。
  - `align_pad(a, fill)`（$a \in \{2, 4, 8\}$）: 先頭カーソル $\mathrm{cur}$ から $p_a(\mathrm{cur}) = (a - (\mathrm{cur} \mathbin{\&} (a - 1))) \mathbin{\&} (a - 1)$ バイトを読み、`fill` で上書きする。
  - `quotient(sub, default)`: 固定幅 $W > 0$（`align_pad` 非含有）の `sub` を読み、`default`（$|d| = W$）で上書きする。
  - `cstr_padded(N)`: $N$ バイトを読み、最初の `0x00` 以降のパディングを `0x00` で上書きする。
  このため $\mathrm{canon}(\mathrm{canon}(s)) = \mathrm{canon}(s)$ が成り立つだけでなく、値構造体をスタック確保しない $O(1)$ スタック 2 パス正規化（Pass 1 `validate_impl`、Pass 2 インプレース `canon2_impl`）が成立する。可変長空白 `ascii_ws` は長さ保存と自己区切り性を壊すため構文解析時に拒否される。

### 7.2 静的ワイヤ長区間計算と自己区切り制約

`crates/erminea-lens/src/check.rs` は、非循環 DAG 順序（3 色 DFS で循環を拒否）に沿って各式のバイト長区間 $[l(E), u(E)]$ と `c_size` をボトムアップに計算し、$u(E) \le 2^{24}$（`MAX_FRAME_BYTES = 16 MiB`）$\ll 2^{32}$ および `c_size <= 65,536` を強制する。長さヘッダ $C$ の幅を $h(C) \in \{1, 2, 4\}$ とすると、主要コンビネータの区間演算は次の通りである。

| コンビネータ | $[l(E), u(E)]$ | 主な構造条件 |
| :--- | :--- | :--- |
| `Scalar(s)` / `IntIn` / `IntExcept` / `AsEnum` / `AsBitflags` | $[w(s), w(s)]$ | $w(s) \in \{1, 2, 4, 8\}$ |
| `AlignPad(a)` | $[0, a - 1]$ | $a \in \{2, 4, 8\}$、`has_align_pad = true` |
| `WireOffset` | $[0, 0]$ | `c_size = 4`、`quotient` 内は観測無効 |
| `Array(K, elem)` | $[K \cdot l(\mathrm{elem}), K \cdot u(\mathrm{elem})]$ | `!consumes_to_end(elem)` |
| `Seq(f_1, ..., f_m)` | $[\sum l(f_i), \sum u(f_i)]$ | $i < m$ で `!consumes_to_end(f_i)` |
| `DepSlice(C, max_len = M)` | $[h(C) + C.\mathrm{lo}, h(C) + M]$ | $C.\mathrm{lo} \le M \le C.\mathrm{repr\_max}$ |
| `DepArray(C, max_count = K, elem)` | $[h(C) + C.\mathrm{lo} \cdot l(\mathrm{elem}), h(C) + K \cdot u(\mathrm{elem})]$ | `!is_unit(elem)` かつ `!consumes_to_end(elem)` |
| `RepeatUntilEnd(K, elem)` | $[0, K \cdot u(\mathrm{elem})]$ | $l(\mathrm{elem}) \ge 1$（停止性保証）、`consumes_to_end = true` |
| `LengthPrefixed(C, sub)` | $[h(C) + \max(l(\mathrm{sub}), C.\mathrm{lo}), h(C) + \min(u(\mathrm{sub}), C.\mathrm{hi})]$ | 下界 $\le$ 上界、`consumes_to_end = false` |
| `Alt(b_1, ..., b_m)` | $[\min l(b_i), \max u(b_i)]$ | $m \ge 2$、全組で `QF_ABV` 非交差 |

### 7.3 `QF_ABV` による分岐非交差と `quotient` デフォルト受理証明

`crates/erminea-lens/src/smt.rs` は、固定長打ち切りを設けず、記号バイト配列 `buf : Array(BV32, BV8)` と `buf_len : BV32`（`buf_len <= 2^{24}`）上で次の 2 種の `QF_ABV` 義務を生成する。なお要素数 16 以下の `Array` / `DepArray` / `RepeatUntilEnd`（入れ子の依存配列を含まない場合）は厳密展開し、それを超える場合は区間上界による健全な過大近似（`next ∈ [cur + cnt * l, cur + cnt * u]`）を用いる。有限 IEEE-754 浮動小数は指数部ビットが全 1 でない条件（`f32` で `[30:23] != #xff`、`f64` で `[62:52] != #x7ff`）として `QF_ABV` 内に留める。

1. **強プレフィックス非交差（`alt_disjoint`）**: 各 `(alt ...)` 内の全異分岐対 $i < j$ について、`has_align_pad` が真の分岐が存在すれば $\operatorname{lcm}(2, 4, 8) = 8$ に基づき初期カーソル剰余 $0 \le_u \mathrm{cur}_0 < 8$ を記号導入し（偽なら $\mathrm{cur}_0 = 0$）、次式の `UNSAT` を証明する。
   $$\Phi_{\mathrm{disjoint}}(i, j) := (\mathrm{buf\_len} \le_u 2^{24}) \land \mathrm{dom}(\mathrm{cur}_0) \land \mathrm{ok}_i(\mathrm{buf}, \mathrm{cur}_0, \mathrm{buf\_len}) \land \mathrm{ok}_j(\mathrm{buf}, \mathrm{cur}_0, \mathrm{buf\_len})$$
   消費長 `next_i` と `next_j` の一致を要求しないため、長さの異なるプレフィックス重複も排除される。
2. **`quotient` デフォルト完全消費受理（`quotient_default`）**: 幅 $W = |d| > 0$ のデフォルトバイト列 $d$ を `buf` に固定し、`buf_len = W` として次式の `UNSAT` を証明する。
   $$\Phi_{\mathrm{quotient}} := \neg\bigl(\mathrm{ok}_{\mathrm{sub}}(d, 0, W) \land (\mathrm{next} = W)\bigr)$$

---

## 8. 階層状態機械 (`erminea-ctrl`) の木位相と停止性

`crates/erminea-ctrl` は SMT 境界の外側に位置する（`"smt_verified": false`, `"verification": "structural_static"`）。外部 C フックの意味は検査せず、階層状態機械（HSM）の位相と停止性を静的に保証する（[RFC-host-control-hsm.md](RFC-host-control-hsm.md)）。

### 8.1 根付き森位相・DFS 区間定理・直交積

各リージョン $\mathcal{R}_r$（$0 \le r < R$）は有限の根付き森 $T_r = (S_r, \mathrm{parent})$ を形成し、葉状態集合 $L_r$ と複合状態集合 $S_r \setminus L_r$ に分割される。複合状態は `(params ...)` を持てず、一意な初期葉 $\mathrm{init\_leaf} : S_r \to L_r$ を定める。観測状態空間は直交積 $\prod_{r=0}^{R-1} (L_r \sqcup P_r)$（$P_r$ は `preempt` 状態群）である。

`flatten_state`（`crates/erminea-ctrl/src/check.rs`）が葉状態を DFS 先行順 $0, \dots, |L_r| - 1$ で番号付けするため、任意の状態 $s \in S_r$ の部分木に含まれる葉集合は連続閉区間 $\mathrm{leaf\_range}(s) = [\mathrm{lo}_s, \mathrm{hi}_s]$ に一致する。したがって部分木所属判定および状態ガード付きアクセサ `_held_*` の有効性判定は、C11 上で $O(1)$ の符号なし比較

$$(\mathrm{unsigned})(x - \mathrm{lo}_s) \le (\mathrm{hi}_s - \mathrm{lo}_s)$$

へコンパイルされる。また排他葉の `params` 構造体（最大 64 B）は `union` 上に重ね合わされ、不正な残存値を防ぐ。

### 8.2 LCA（最小共通祖先）によるリソース寿命不変条件

状態 $\ell$ に対する根から葉への祖先列を $\mathcal{A}(\ell) := \mathrm{path\_down}(\bot, \ell)$ とする。静止状態（`_priv_init == true` かつ `_priv_busy == false`）では、生存している `hold` リソース集合は常に $\bigsqcup_{s \in \mathcal{A}(\ell_{\mathrm{cur}})} \mathrm{holds}(s)$ に等しく、外側から内側の順に取得されている。

現在の葉 $\ell_{\mathrm{cur}}$ から遷移先葉 $d_{\mathrm{leaf}}$ への遷移に対し、停止祖先 $\ell_{\mathrm{stop}}$ を次のように定める。

- 通常の遷移 `(from Src) (to Dst)` では、$d_{\mathrm{leaf}}$ が `Src` の真の子孫なら $\ell_{\mathrm{stop}} = \mathrm{Src}$、そうでなければ $\ell_{\mathrm{stop}} = \mathrm{LCA}(\ell_{\mathrm{cur}}, d_{\mathrm{leaf}})$。
- 自己再入 `(reenter)` または同葉への暗黙 `goto` では $\ell_{\mathrm{stop}} = \mathrm{parent}(s_{\mathrm{src}})$。

木構造の性質から $\mathcal{A}(\ell_{\mathrm{cur}}) \cap \mathcal{A}(d_{\mathrm{leaf}}) = \mathcal{A}(\ell_{\mathrm{stop}})$ が成り立つ。生成コードは $\mathcal{A}(\ell_{\mathrm{stop}})$ を触れずに保ったまま、$\mathcal{A}(\ell_{\mathrm{cur}}) \setminus \mathcal{A}(\ell_{\mathrm{stop}})$ を内側→外側（LIFO）の逆宣言順で 1 回だけ解放し、続けて $\mathcal{A}(d_{\mathrm{leaf}}) \setminus \mathcal{A}(\ell_{\mathrm{stop}})$ を外側→内側（FIFO）の宣言順で取得する。初期状態経路には失敗可能 `hold` と `params` を禁じ、`_shutdown` は `_priv_init` フラグでべき等に全リージョンを $\bot$ まで巻き戻す。ゆえに（外部 C フックが契約通り振る舞い、`_priv_busy` が再入を遮断する前提で）リージョン内の解放漏れと二重解放は位相的に起こり得ない。

### 8.3 `on_fail` 巻き戻しと DAG 停止性

状態 $S$ への進入中に $j$ 番目の `hold` $h_j$ の `acquire` 関数（実装上は成否 `bool` を返す単一 C 関数）が `false` を返した場合、生成コードは次を順に実行する。

1. 同一状態内で取得済みの $h_{j-1}, \dots, h_0$ を逆順で解放し、生存集合を $\mathcal{A}(\mathrm{parent}(S))$ へ戻す。
2. フォールバック先 $F = \mathrm{on\_fail}(h_j)$、$F_{\mathrm{leaf}} = \mathrm{init\_leaf}(F)$ に対し、$\ell_{\mathrm{fb}} = \mathrm{LCA}(\mathrm{parent}(S), F_{\mathrm{leaf}})$ まで内側→外側で解放する。
3. $\mathrm{path\_down}(\ell_{\mathrm{fb}}, F_{\mathrm{leaf}})$ を進入し（この経路上は `params` 禁止）、`ERR_ACQUIRE_FAILED` を返す。

`check.rs` は 3 色 DFS により、`on_fail` 依存有向グラフ $G_{\mathrm{fail}} = (S_r, \{S \to T \mid T \in \mathrm{path\_down}(\ell_{\mathrm{fb}}, F_{\mathrm{leaf}}),\; \mathrm{holds}(T) \neq \emptyset\})$ と、リージョン間リセットグラフ $G_{\mathrm{reset}}$ の双方から閉路を排除する。$S_r$ は有限であるため、連鎖フォールバックの長さは $|S_r|$ 未満に上界付けられ、再帰なしの静的展開コードとして $O(1)$ ステップで必ず停止する。

継承 `policy` 表は根から葉への単一パス上で全フィールドの型付き解決を強制して密な定数配列 `tbl[COUNT]` を生成し、`preempt` ロックは立ち上がり／立ち下がりエッジで対象と兄弟リージョンを巻き戻す。任意の `(transitions ...)` 宣言があれば、正常遷移と推移的 `on_fail` 失敗辺を合わせた葉遷移系に対し、上限 10,000 状態で BFS デッドロック不在検査と DFS 到達可能性検査を実行する。

---

## 9. 物理レイアウト同型・浮動小数誤差・並列縮約・Roofline

### 9.1 物理レイアウト表現写像

論理テーブル（行数 $N$、列 $f \in \{1, \dots, F\}$、要素バイト幅 $|\tau_f|$）から物理バイトアドレスへの全単射配置写像は次のように表せる。

- **`AoS`（配列構造体）**: 行ストライド $S_{\mathrm{row}}$、行内オフセット $\mathrm{off}_f$ に対して $\mathrm{addr}_{\mathrm{AoS}}(r, f) = B + r \cdot S_{\mathrm{row}} + \mathrm{off}_f$。
- **`SoA`（構造体配列）**: 各列ベース $B_f$ に対して $\mathrm{addr}_{\mathrm{SoA}}(r, f) = B_f + r \cdot |\tau_f|$。
- **`AoSoA<L>`（SIMD レーン幅 $L$ チャンク）**: チャンクストライド $S_{\mathrm{tile}}$、チャンク内列オフセット $\mathrm{off}_f \cdot L$ に対して
  $$\mathrm{addr}_{\mathrm{AoSoA}}(r, f) = B + \lfloor r / L \rfloor \cdot S_{\mathrm{tile}} + \mathrm{off}_f \cdot L + (r \bmod L) \cdot |\tau_f|$$

いずれの写像も異なる $(r, f)$ を重ならないバイト領域へ写す表現同型であるため、論理契約は保存される一方、空間局所性と SIMD 連続ロード効率が変化する。

### 9.2 IEEE-754 ULP 距離と 2 段階ミニマックス近似認証

`crates/erminea-judge/src/smt_gen/mod.rs` および `crates/erminea-judge/src/lib.rs` の `f32_ulp_diff` は、符号振幅表現の IEEE-754 `binary32` ビット列 $b \in \mathbb{B}^{32}$ を次の全単射写像で単調符号付き順序へ写す。

$$\mathrm{ord}(b) = \begin{cases} 2^{31} -_{32} b & \text{if } b_{31} = 1 \\ b & \text{if } b_{31} = 0 \end{cases}$$

有限数かつ両者がゼロでない場合の ULP 距離は次式である（`+0.0` と `-0.0` の距離は 0 として扱う）。

$$d_{\mathrm{ULP}}(a, b) = \begin{cases} 0 & \text{if } \mathsf{isZero}(a) \land \mathsf{isZero}(b) \\ |\mathrm{ord}(a) - \mathrm{ord}(b)| & \text{otherwise} \end{cases}$$

これにより、`EquivalencePolicy` は `QF_BVFP` 上で次の 3 種へ符号化される。

- `ExactBits`: $|s - i| \le 0$ かつゼロ符号の一致。
- `MaxUlp(u)`: ゼロ同士を除く $d_{\mathrm{ULP}}(s, i) \le_u u$。
- `MaxAbsErr(ε, forbid_nan_inf)`: $|s - i| \le \varepsilon$（必要なら `NaN` / $\pm\infty$ 発生を違反 disjunct に追加）。

`(sin_2pi x)` の多項式近似（`SinApproxMode`、`crates/erminea-ir/src/sched_ast.rs`、[examples/poly_synth](../../examples/poly_synth)）は、4 分円折り畳みで $x \in [0, 1]$ を $z \in [-0.5, 0.5]$ へ写し、奇多項式 Horner 形 $\sin(\pi z) \approx z \cdot P(z^2)$ を評価する。審判はまず 1,048,577 点の密格子評価に安全余裕 $2.5 \times 10^{-7}$ を加えた上限誤差 $\varepsilon_{\mathrm{approx}}$ を区間伝播で求め、残余許容誤差

$$\varepsilon_{\mathrm{rem}} = \max(0, \varepsilon_{\mathrm{eff}} - \varepsilon_{\mathrm{approx}})$$

に対して Bitwuzla `QF_BVFP` で丸め・FMA 縮約差が $\varepsilon_{\mathrm{rem}}$ を超えない（`UNSAT`）ことを証明する 2 段階認証を行う。

### 9.3 並列モノイド縮約・3 パス Scan・共有 SRAM バンク競合回避

WebGPU WGSL 出力（`crates/erminea-ir/src/codegen/wgsl.rs`）は、結合的モノイド $(M, \otimes, e)$ に対して 2 段並列縮約（`main` + `reduce_finalize`）および 3 パス Prefix Scan（`scan_wg_local`, `scan_wg_spine`, `scan_wg_scatter`）を生成し、総仕事量 $O(N)$・並列深さ $O(\log N)$ を達成する。

Vulkan SPIR-V 共有メモリタイル（`crates/erminea-ir/src/codegen/gpu_spirv.rs`）では、ワークグループ幅 $W$ に対して奇数ストライド $S = W + 1$ のパディングを確保する。典型的な $W = 2^k$（$k \ge 5$）および $B = 32$ バンク構成では $\gcd(2^k + 1, 32) = 1$ が成り立つため、列方向のバンク写像

$$y \mapsto \bigl(y \cdot (W + 1) + x\bigr) \bmod 32$$

は $\mathbb{Z}/32\mathbb{Z}$ 上の全単射（置換）となり、同一列への同時アクセスによるバンク競合が消滅する。

### 9.4 Roofline モデルとノンパラメトリック統計順位付け

計算量 $W_{\mathrm{FLOP}}$、転送量 $Q_{\mathrm{bytes}}$、実行時間 $t$、ピーク演算性能 $P_{\max}$、ピーク実効帯域 $B_{\max}$ に対し、演算強度 $I$、リッジポイント $I^*$、および理論上限性能 $P(I)$ は次式で与えられる。

$$I = \frac{W_{\mathrm{FLOP}}}{Q_{\mathrm{bytes}}}, \qquad I^* = \frac{P_{\max}}{B_{\max}}, \qquad P(I) = \min(P_{\max},\; B_{\max} \cdot I)$$

`diagnose_roofline`（`crates/erminea-judge/src/lib.rs`）は達成率 $\eta_{\mathrm{BW}} = (Q_{\mathrm{bytes}}/t)/B_{\max}$ と $\eta_{\mathrm{comp}} = (W_{\mathrm{FLOP}}/t)/P_{\max}$ を用い、$\eta_{\mathrm{BW}} \ge 65\% \land \eta_{\mathrm{comp}} < 50\%$ をメモリ帯域律速、$\eta_{\mathrm{comp}} \ge 65\%$ を演算律速、それ以外をレイテンシ／稼働不足と分類する。

`autotune-host` および CPU/GPU ランナーの順位付けは外れ値に頑健な順序統計量を用い、線形補間分位点から中央値 $Q_{0.50}$（破綻点 50%）と四分位範囲 $\mathrm{IQR} = Q_{0.75} - Q_{0.25}$（破綻点 25%）を算出する（`median_and_iqr_f64`、`crates/erminea-judge/src/lib.rs`）。

---

## 10. 128-bit 証明キャッシュの衝突評価と TCB の境界

### 10.1 証明キャッシュキーの衝突確率

`crates/erminea-judge/src/lib.rs` の `smt_content_hash_128` は、文字列 `"{solver_name}:{solver_ver}|{smt2_query}"` に対して 64-bit FNV-1a ハッシュ $h_1$ と SplitMix/Murmur3 系 64-bit 雪崩混合ハッシュ $h_2$ を計算し、クエリ長 $|q|$ を加えた 3 つ組 $(h_1, h_2, |q|)$ を `.erminea-cache/smt_proof_cache.tsv` のキーとする。

同一バイト長の異なるクエリ $M$ 件について、128-bit ハッシュを一様独立と仮定した近似誕生日衝突確率は

$$p_{\mathrm{coll}} \le \frac{M(M - 1)}{2 \cdot 2^{128}}$$

である。たとえば $M = 10^9$ 件でも $p_{\mathrm{coll}} \approx 1.5 \times 10^{-21}$ であり実務上は無視できる。ただし $h_1, h_2$ は暗号学的ハッシュ（SHA-256 等）ではないため、敵対的入力が想定されるリリースゲートやセキュリティ検証では `ERMINEA_NO_CACHE=1` によりキャッシュなしの再証明を実行する。

### 10.2 条件付き健全性と信頼計算基盤（TCB）

本書が述べたすべての証明義務の成立は、次の前提の下での条件付き健全性（Conditional Soundness）に基づく。

- **仕様自体の妥当性**: `erminea probe` は空虚性・決定性欠如・到達不能分岐の一部を検出するが、人間の意図漏れを完全には検出しない。
- **変換器とソルバ**: `erminea-spec` / `erminea-ir` / `erminea-judge` / `erminea-lens` の AST から SMT-LIB2 および C11 / MLIR / WGSL への変換、ならびに外部 `bitwuzla`（CI 固定版 `0.11.1`）は TCB に含まれる。
- **明示された未証明境界**: `assumed` アクション（`--forbid-assumed` 未指定時）、外部 C ライブラリ呼び出し、および `erminea-ctrl` の外部 C フックの内部実装は証明対象外である。
- **下流ツールチェーン**: `clang`、LLVM/MLIR（`mlir-opt` / `mlir-translate`）、OS、および GPU ドライバ（Vulkan / WebGPU）の正しさに依存する。

各設計決定の背景は [DESIGN-v0.md](DESIGN-v0.md)、CLI と MCP の操作体系は [LANGUAGE_GUIDE.md](LANGUAGE_GUIDE.md)、運用上のセキュリティ方針は [SECURITY.md](../../SECURITY.md) を参照する。
