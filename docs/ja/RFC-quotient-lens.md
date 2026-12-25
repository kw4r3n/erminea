# RFC: 有界・商レンズ双方向コーデック層 (`erminea-lens` / `.lens.ermn` → C11 単一ヘッダ生成) 設計メモ

[English](../RFC-quotient-lens.md) | 日本語

- **ステータス**: Experimental (v0.1 Implemented, `crates/erminea-lens`)
- **作成日**: 2026-12-24
- **実装クレート / サブコマンド**: `crates/erminea-lens`（`erminea-spec` のみ依存、`erminea emit-lens-c`、`erminea check`、`erminea fmt`、`erminea sync` `(lens_c ...)`、MCP `erminea_emit_lens_c`）
- **外部依存バジェット**: `0` crates（`100% std` Rust、出力はフリースタンディング互換 C11 単一ヘッダ `.h`）

## 1. 背景と解決したい本質的課題

Erminea（`.spec.ermn`）は 33-bit 幅境界証明付きのスライス読み書き（`read_u*_le/be` / `write_u*_le/be` / `eq_bytes`）を備えており、デコーダとエンコーダをそれぞれ安全性証明付きで C11 単一ヘッダへ落とすことができる。

しかし、実用的なワイヤプロトコル・永続レコード・設定行フォーマットを実装する際、**「デコーダ（`parse`）」と「エンコーダ（`emit`）」を別々の手続きとして二重記述する構造**には以下の本質的な摩擦が残る。

1. **仕様ドリフトと往復則（Round-Trip）記述の冗長性**:
   フィールド追加やエンディアン・タグ値の変更時に `parse` 側と `emit` 側の両方を同期修正する必要があり、`parse(emit(v)) == v` を毎回手書きの `ensures` 契約として書き起こすコストがかかる。
2. **ヘッダ長・要素数フィールドと実スライス長の不整合**:
   C11 構造体側に `uint16_t payload_len` とスライス本体を独立に持たせると、シリアライズ時の長さ更新漏れや上限超過がバグの温床になる。
3. **パディング・予約ビット・空白文字の非対称性（情報漏洩と正規化漏れ）**:
   パース時に読み飛ばすパディングや空白に対し、シリアライズ時に何を書き出すかが型で強制されないと、未初期化スタック領域の漏洩や出力バイト列の非決定性が生じる。
4. **分岐タグ・プレフィックス重複によるパース曖昧性**:
   複数バリアントの条件範囲が 1 値でも重なっていると、「`emit` した値を `parse` したら別バリアントとして解釈される」致命的な往復破綻が起きる。

### Erminea 本体・`erminea-ctrl` との責務境界（非重複原則）

- **`erminea-lens` は「構造フレーミングと全単射／商同型変換」のみを扱う**:
  情報を不可逆に潰す集計演算、テーブル状態更新、ループによる任意数値計算（チェックサム本体の算術や DSP 等）、および複数ティックを跨ぐ状態遷移は一切持たない。
- **既存の `erminea-spec` / `erminea-ir` / `erminea-judge` 境界を汚さない**:
  `crates/erminea-ctrl` と同様、`crates/erminea-lens` は **`erminea-spec` のみ**に依存し、`erminea-ir` や `erminea-judge` へは依存しない。`QF_ABV` SMT-LIB2 クエリ生成のみを `erminea-lens` 内に置き、Bitwuzla 実行＋128-bit 証明キャッシュ（`.erminea-cache/`）は `erminea-cli` 側で `erminea_judge::run_smtlib2_query` をクロージャ注入する。

## 2. 理論モデル：有界・商レンズ（Bounded Quotient Lens）

通常の片方向関数 $A \to B$ を廃し、すべてのプリミティブおよびコンビネータを **ワイヤ表現集合 $S$（同値関係 $\sim_S$ による商）とメモリ上の型付き値集合 $V$ の間の部分同型** として構成する。

$$L : S / \!\sim_S \;\Longleftrightarrow\; V$$

各レンズ項 $L$ はコンパイル時に以下の 4 要素を同時に合成する。

1. **順方向デコーダ (`get`)**: `(buf: slice u8, cur: u32) -> Result<(V, next_cur: u32), Err>`
2. **逆方向エンコーダ (`put`)**: `(val: V, out: mut_slice u8, cur: u32) -> Result<next_cur: u32, Err>`
3. **ワイヤ受理領域述語 (`WirePred`) と値域述語 (`ValPred`)**: Bitwuzla `QF_BV`（固定幅プレフィックス／スカラ領域）上で表現される決定可能述語。
4. **合成時に自動保証される 2 つの往復定理**:
   - **`PutGet`（意味保存定理）**:
     $$\forall v \in \text{ValPred}(L).\; \text{get}(\text{put}(v)) = \text{Ok}(v)$$
   - **`GetPut`（商正規化定理）**:
     $$\forall s \in \text{WirePred}(L).\; \text{get}(s) = \text{Ok}(v) \implies \text{put}(v) = \text{canon}(s) \;\land\; \text{canon}(s) \sim_S s$$
     これにより、`canon(s) := put(get(s))` がべき等なバイト列正規化器（フォーマッタ／サニタイザ）として自動的に得られる。

### 決定可能性とゼロ動的確保を守るための境界制約

- **一般再帰の禁止（非再帰有界 DAG）**: レンズ間の参照は非循環 DAG に限定し、最大ワイヤ長 `max_wire_bytes(L)`（またはスライス上限）がコンパイル時に `33-bit` 整数演算で静的に求まることを保証する。これによりスタック消費 $O(1)$ とヒープ確保ゼロを維持する。
- **ゼロコピー・スライス参照**: 可変長ペイロードはヒープへコピーせず、入力バッファ上の `{ const uint8_t *ptr; uint32_t len; }` スライスビューとして C11 値構造体に束縛する。

## 3. コア言語仕様（v0.1 最小コンビネータセット）

拡張子は `.lens.ermn` とし、`erminea fmt` 互換の純 S 式で記述する。

```lisp
(lens_module ermn_frame
  (enum OpKind u8
    (OP_PING 1)
    (OP_ACK  2))

  (lens FrameHeader
    (seq
      (_magic  (const_bytes "ERMN"))
      (version (u8_in 1 1))
      (op      (as_enum OpKind u8))
      ;; 商（Quotient）: parse 時は任意の 2 バイト予約領域を受理して捨て、emit 時は必ず 0x0000 で正規化
      (_rsv    (quotient (bytes 2) (default "\x00\x00")))))

  (lens Packet
    (seq
      (hdr     FrameHeader)
      (payload (alt
        (branch Heartbeat
          (seq (_tag (const_u8 0x00))
               (seq_no u32_le)))
        (branch DataChunk
          (seq (_tag (const_u8 0x01))
               ;; 依存長スライス: C11 構造体から独立した len 変数を消去し data.len に単一化
               (data (dep_slice u16_le (max_len 4096)))))
        (branch ParamBatch
          (seq (_tag (const_u8 0x02))
               ;; 依存要素数配列: 固定上限インライン配列 + count (<= 16) に射影
               (items (dep_array u8 (max_count 16) u32_le)))))))))
```

### 3.1 スカラ・定数・ドメインレンズ
- **整数・エンディアン**: `u8`, `i8`, `u16_le`, `u16_be`, `i16_le`, `i16_be`, `u32_le`, `u32_be`, `i32_le`, `i32_be`, `u64_le`, `u64_be`, `f32_le_finite`, `f64_le_finite`
- **閉区間・集合制約**: `(u8_in <lo> <hi>)`, `(u16_le_in <lo> <hi>)`, `(u32_le_in <lo> <hi>)`, `(as_enum <Enum> <repr_ty>)`, `(as_bitflags <Flags> <repr_ty>)`
  - `get` と `put` の**双方**で `ValPred`（区間・有効ビットマスク）を検証し、C11 側から不正な `enum` 値を渡して `emit` しようとした場合もフェイルクローズ（`false`）で拒否する。
- **固定定数（単位型への射影）**: `(const_bytes "...")`, `(bytes_hex "...")`, `(const_u8 0x01)` 等。アンダースコア始まりのフィールド名（`_magic`, `_tag`）は C11 構造体メンバを生成せず、`get` では一致照合、`put` では定数自動出力を行う。
- **ワイヤオフセットマーカ（`wire_offset`）**: 0 バイトの観測フィールド（C11 上は `uint32_t`）であり、パース時および `*_emit_marked` / `*_try_emit_marked` 実行時に先頭からのバイト位置を記録する。チェックサム／署名等の外部 `.spec.ermn` 手続きと連携する際に C11 側へハードコードオフセット（`16u`, `20u` 等）を書かずに済む。`*_eq` 比較では無視され、`ERR_NEED_GROW` 等の失敗時には構造体を書き換えない。

### 3.2 長さ保存バイナリ商コンビネータ（`pad_bytes` / `quotient` / `align_pad` / `cstr_padded`）
- **`(pad_bytes <N> (fill <u8_lit>) [(strict_fill <bool>)])`**:
  - 固定 `N` バイトのパディング商レンズ。`put`/`canon` 時は必ず `<u8_lit>` で埋める。
- **`(quotient <sub_lens> (default <str>) | (default_hex <hex>))`**:
  - 定数長（`min == max == W > 0`、`align_pad` 非含有）の `sub_lens` が受理する任意のバイト列を読み捨て（C11 構造体にフィールドを持たない）、`put`/`canon` 時は常に `<default>` を出力する。
  - **コンパイル時証明義務**: `default.len() == W` かつ `<default>` が `<sub_lens>` によって**完全消費**で受理されることを、基準認識器および Bitwuzla `QF_ABV` の双方で検証する。
- **`(align_pad <2|4|8> (fill <u8_lit>) [(strict_fill <bool>)])`**:
  - フレーム先頭からのカーソル `cur` を `2 | 4 | 8` バイト境界へ揃える商レンズ。
- **`(cstr_padded <N>)`**（実験拡張）:
  - 固定 `N` バイト（`1 <= N <= 65535`）のゼロパディング C 文字列商レンズ。メモリ側は常に NUL 終端済みの `{ uint32_t len; char bytes[N+1]; }` を持ち、ワイヤ上の最初の `0x00` 以降のゴミバイトは `canon_in_place` で `0x00` に正規化する。`measure`/`emit` 時は `len <= N` と `bytes[0..len]` 内の埋め込み NUL 不在を検証する。
- **設計上の意図的除外**: 可変長空白 `ascii_ws` は `seq` の自己区切り性（`PutGet`）とインプレース正準化（`|canon(s)| == |s|`）を破壊するため除外した。

### 3.3 直積（`seq`）・固定配列（`bytes` / `array`）・依存フレーミング（`dep_slice` / `dep_array` / `repeat_until_end` / `length_prefixed`）
- **`(bytes <N>)` / `(array <K> <elem_lens>)`**: 固定長バイト列および固定個配列。
- **`(u8_except (<v1> ...))` / `(int_except <int_scalar> (<v1> ...))`**（実験拡張）: 指定した値集合を除外したスカラー。未知 TLV タグの前方互換 catch-all 分岐を `QF_ABV` 非交差証明付きで記述できる。
- **`(seq (<field> <lens>) ...)`**: 固定順序連結。C11 の `struct` に対応する。
- **`(dep_slice <len_scalar_lens> (max_len <N>))`**:
  - ワイヤ上の長さフィールドと後続バイト列を 1 つの C11 スライス `{ const uint8_t *ptr; uint32_t len; }` に単一化する。
- **`(dep_array <cnt_scalar_lens> (max_count <K>) <elem_lens>)`**:
  - C11 上の固定上限構造体 `{ uint32_t count; <ElemC> items[K]; }` とワイヤ上の可変個要素列を双方向結合する（ヒープ確保ゼロ）。
- **`(repeat_until_end (max_count <K>) <elem_lens>)`**（実験拡張）:
  - 個数フィールドを持たない TLV 列・チャンク列をフレーム終端まで最大 `K` 個繰り返す。停止性のため `elem.min_wire_bytes >= 1` を要求し、自己区切り性を保つため `(length_prefixed ...)` 内または `(seq ...)` 末尾でのみ許可する。
- **`(length_prefixed <len_scalar_lens> <sub_lens>)`**:
  - 異種 TLV ストリームやネスト構造全体のバイト長を先行スカラー長に縛り、メモリ側には重複する長さフィールドを持たせない。

### 3.4 非交差分岐（`alt` / `branch`）と `QF_ABV` 無曖昧性証明
- **`(alt (branch <VariantName> <lens>)+)`**:
  - C11 の公開密タグ `enum`（`-Wswitch` 完全対応）＋ `union` に対応する直和レンズ。疎な `(enum ...)` / `(bitflags ...)` は C11 `-Wpedantic` および C++17 `-fsanitize=enum` UB を避けるため固定幅整数 `typedef` ＋ `#define` 定数で保持する。
  - **コンパイル時非交差証明（Bitwuzla `QF_ABV`）**:
    固定 16 バイト打ち切りを廃し、記号バイト配列 `(Array (_ BitVec 32) (_ BitVec 8))` と記号長 `buf_len` 上で全異分岐ペア $i < j$ のプレフィックス重複が **`UNSAT`** であることを証明する（`align_pad` 含有分岐では `0 <= cur0 < 8` の全剰余を検証）。

## 4. 生成される C11 単一ヘッダ ABI（実装済み 2 フェーズ・明示ステータス版）

`<stdbool.h>`, `<stddef.h>`, `<stdint.h>`, `<string.h>` のみに依存するフリースタンディング互換ヘッダを生成する（`<math.h>` 不要、`extern "C"` ガード付き）。`ERR_NEED_GROW` と `ERR_INVALID_VAL` を明確に区別する `<Prefix>LensStatus` を返す。

- `*_parse_prefix` / `*_parse_exact`: 冒頭で `memset(out_val, 0, sizeof(*out_val))` を実行して末尾配列・パディングの未初期化ゴミ漏洩を防ぐ。
- `*_measure` / `*_emit` / `*_emit_marked`: 純粋な計測・値域検証パスを先行させる 2 フェーズ構成。`emit(&val, NULL, 0, &written, &needed)` が `ERR_NEED_GROW` と正確な `needed` を返し、容量不足・検証失敗時に `out_buf` を一切汚さない。`out_buf` から `restrict` を外し、`dep_slice` 書き込みには `memmove` を用いてゼロコピー再出力のエイリアシング UB を防ぐ。`emit_marked` と `try_emit_marked` は `wire_offset` を含むレンズに対してのみ生成され、成功時に `wire_offset` フィールドへ正確な書き込みバイト位置を書き戻す。
- **型名重複除去と高速化パス**: PascalCase 語境界の重なり除去（例：`ClapState`、`WalFrameRecord`、`VrIpcPacket`、`WavRiffFile`）と衝突回避サフィックス（`_2`, `_3`, ...）を適用し、enum `#define` 定数名はモジュール接頭辞付きのまま維持する。固定長サブレンズの境界チェック巻き上げ（`_parse_uchk_impl` / `_validate_uchk_impl`、`seq` 先頭固定長プレフィックス統合、`array` / `dep_array` 事前境界チェック、スカラ配列 `<= 8` の展開）、定数タグ `alt` の直接 `switch` 分岐（バックトラック補助関数を抑制）、および `1 | 2 | 4 | 8` バイト `ConstBytes` の整数ワード比較／書き込みを生成する。
- `*_canon_in_place` / `*_canon_exact_in_place` / `*_canon`: 値構造体をスタックに確保しない $O(1)$ スタック・2 パス方式（Pass 1 検証 -> Pass 2 インプレース正準化）。`in_buf == out_buf` でも安全に動作する。
- `*_eq` / `*_try_parse` / `*_try_parse_exact` / `*_try_emit` / `*_try_emit_marked` / `*_try_canon`: 意味等価比較および `bool` 便利ラッパ。

## 5. 段階的実装・検証状況

1. **Phase 1（`crates/erminea-lens` 最小コア）**:
   - AST・型検査・最大ワイヤ長計算・`default ∈ WirePred` 検査・Bitwuzla `QF_ABV` 分岐非交差証明（`.erminea-cache/` 共有）・C11 単一ヘッダ出力（`erminea emit-lens-c`）。
   - C11 サニタイザ統合テスト（ASan / UBSan）およびランダム生成値に対する `PutGet` / `GetPut` プロパティ検証を実施済み。
2. **Phase 2（CLI / MCP 統合 & 実戦ドッグフーディング）**:
   - `erminea check`・`erminea fmt`・`erminea sync` `(lens_c ...)`・`erminea mcp`（`erminea_emit_lens_c`）への統合を完了。
   - [examples/lens_probes](../../examples/lens_probes) での CLAP 状態、WAL フレーム、VR IPC、WAV RIFF の 4 コーデック検証、および [examples/erminea_kv](../../examples/erminea_kv) のワイヤフレーミング層での適用を完了。
