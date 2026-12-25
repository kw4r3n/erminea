# RFC: Bounded quotient-lens bidirectional codecs (`erminea-lens`, `.lens.ermn` to C11)

English | [日本語](ja/RFC-quotient-lens.md)

- **Status:** Experimental (v0.1 implemented, `crates/erminea-lens`)
- **Date:** 2026-12-24
- **Crates and commands:** `crates/erminea-lens` (depends only on `erminea-spec`, `erminea emit-lens-c`, `erminea check`, `erminea fmt`, `erminea sync` `(lens_c ...)`, MCP `erminea_emit_lens_c`)
- **External dependency budget:** `0` crates (100% pure-`std` Rust, freestanding C11 single-header output)

## 1. Background and core problem

Erminea (`.spec.ermn`) already provides 33-bit bounds-proved slice reads and writes (`read_u*_le/be`, `write_u*_le/be`, `eq_bytes`), allowing separate decoders and encoders to compile to verified C11 single headers.

Writing `parse` and `emit` as two separate procedures still creates four sources of friction for wire protocols, persistent records, and framing formats.

1. **Specification drift and redundant round-trip contracts.** Adding a field or changing endianness requires updating both `parse` and `emit` and rewriting `parse(emit(v)) == v` manually in `ensures`.
2. **Header length mismatch.** Storing `uint16_t payload_len` separately from a C11 slice causes stale lengths and overflow bugs during serialization.
3. **Asymmetric padding and reserved bits.** Skipping padding on parse without constraining what emit writes leaks uninitialized stack memory and produces non-deterministic bytes.
4. **Overlapping branch tags or prefixes.** If two variants overlap by even one byte value, `parse(emit(v))` decodes into the wrong variant.

### Boundary with core Erminea and `erminea-ctrl`

- **`erminea-lens` handles structural framing and bijective or quotient conversion only.** It excludes lossy aggregation, table state updates, arbitrary loop computation (checksum math, DSP), and cross-tick state machines.
- **Clean dependency isolation.** Like `crates/erminea-ctrl`, `crates/erminea-lens` depends only on `erminea-spec`, never `erminea-ir` or `erminea-judge`. It constructs `QF_ABV` SMT-LIB2 queries; `erminea-cli` injects `erminea_judge::run_smtlib2_query` to run Bitwuzla with the shared 128-bit `.erminea-cache/`.

## 2. Theoretical model

Rather than one-way functions $A \to B$, every primitive and combinator defines a partial isomorphism between wire bytes $S$ (quotiented by an equivalence relation $\sim_S$) and typed in-memory values $V$.

$$L : S / \!\sim_S \;\Longleftrightarrow\; V$$

Each lens term $L$ synthesizes four artifacts at compile time.

1. **Forward decoder (`get`).** `(buf: slice u8, cur: u32) -> Result<(V, next_cur: u32), Err>`
2. **Reverse encoder (`put`).** `(val: V, out: mut_slice u8, cur: u32) -> Result<next_cur: u32, Err>`
3. **Wire predicate (`WirePred`) and value predicate (`ValPred`).** Decidable Bitwuzla `QF_BV` predicates over fixed prefixes and scalar domains.
4. **Two round-trip laws guaranteed by construction.**
   - **`PutGet` (semantics preservation).**
     $$\forall v \in \text{ValPred}(L).\; \text{get}(\text{put}(v)) = \text{Ok}(v)$$
   - **`GetPut` (quotient canonicalization).**
     $$\forall s \in \text{WirePred}(L).\; \text{get}(s) = \text{Ok}(v) \implies \text{put}(v) = \text{canon}(s) \;\land\; \text{canon}(s) \sim_S s$$
     Thus `canon(s) := put(get(s))` yields an idempotent byte-level canonicalizer and sanitizer.

### Constraints preserving decidability and zero allocation

- **No general recursion (acyclic DAG only).** Lens references form a DAG so `max_wire_bytes(L)` (or bounded slice limits) compute statically in 33-bit arithmetic. Stack usage stays $O(1)$ with zero heap allocation.
- **Zero-copy slice views.** Variable payloads bind directly to `{ const uint8_t *ptr; uint32_t len; }` views over the caller's input buffer.

## 3. Core language (v0.1 combinators)

Files use the `.lens.ermn` extension and pure S-expressions compatible with `erminea fmt`.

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
      ;; Quotient: accepts any 2 reserved bytes on parse, writes 0x0000 on emit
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
               ;; Dependent slice: eliminates duplicate len field by unifying into data.len
               (data (dep_slice u16_le (max_len 4096)))))
        (branch ParamBatch
          (seq (_tag (const_u8 0x02))
               ;; Dependent array: fixed inline storage + count (<= 16)
               (items (dep_array u8 (max_count 16) u32_le)))))))))
```

### 3.1 Scalars, constants, and domain lenses

- **Integers and endianness.** `u8`, `i8`, `u16_le`, `u16_be`, `i16_le`, `i16_be`, `u32_le`, `u32_be`, `i32_le`, `i32_be`, `u64_le`, `u64_be`, `f32_le_finite`, and `f64_le_finite`.
- **Closed ranges and value sets.** `(u8_in <lo> <hi>)`, `(u16_le_in <lo> <hi>)`, `(u32_le_in <lo> <hi>)`, `(as_enum <Enum> <repr_ty>)`, and `(as_bitflags <Flags> <repr_ty>)`. Both `get` and `put` validate `ValPred`, so invalid enum values passed to `emit` fail closed.
- **Constants (projected to unit).** `(const_bytes "...")`, `(bytes_hex "...")`, `(const_u8 0x01)`, and similar forms. Fields starting with `_` (`_magic`, `_tag`) omit C11 struct members; `get` matches them and `put` emits them.
- **Wire offset markers (`wire_offset`).** Zero-byte observation fields (`uint32_t` in C11) that record the byte offset from frame start during parsing and `*_emit_marked` / `*_try_emit_marked`. This avoids hardcoded offsets when chaining external `.spec.ermn` checksum or signature procs. `*_eq` ignores `wire_offset`, and failing calls such as `ERR_NEED_GROW` leave the struct unchanged.

### 3.2 Length-preserving quotient combinators

- **`(pad_bytes <N> (fill <u8_lit>) [(strict_fill <bool>)])`.** Fixed `N`-byte padding lens that always emits `<u8_lit>` on `put` and `canon`.
- **`(quotient <sub_lens> (default <str>) | (default_hex <hex>))`.** Drops any bytes accepted by a constant-width `sub_lens` (`min == max == W > 0`, no `align_pad`) and emits `<default>` on `put` and `canon`. Compile-time checks prove `default.len() == W` and full-consumption acceptance under both the reference recognizer and Bitwuzla `QF_ABV`.
- **`(align_pad <2|4|8> (fill <u8_lit>) [(strict_fill <bool>)])`.** Aligns cursor `cur` relative to frame start to a 2, 4, or 8 byte boundary.
- **`(cstr_padded <N>)` (experimental).** Fixed `N`-byte (`1 <= N <= 65535`) NUL-padded C string quotient. The C11 representation stores `{ uint32_t len; char bytes[N+1]; }` always NUL-terminated. Trailing garbage after the first `0x00` canonicalizes to `0x00` in place, and `measure`/`emit` reject `len > N` or embedded NUL bytes in `bytes[0..len]`.
- **Intentionally excluded.** Variable-length whitespace (`ascii_ws`) breaks self-delimiting `seq` (`PutGet`) and in-place canonicalization (`|canon(s)| == |s|`).

### 3.3 Products, arrays, exclusions, and dependent framing

- **`(bytes <N>)` and `(array <K> <elem_lens>)`.** Fixed-length byte arrays and fixed-count element arrays.
- **`(u8_except (<v1> ...))` and `(int_except <int_scalar> (<v1> ...))` (experimental).** Scalars excluding a listed set of values, allowing forward-compatible unknown TLV catch-all branches with `QF_ABV` disjointness proofs.
- **`(seq (<field> <lens>) ...)`.** Ordered concatenation mapped to a C11 `struct`.
- **`(dep_slice <len_scalar_lens> (max_len <N>))`.** Unifies wire length and payload bytes into `{ const uint8_t *ptr; uint32_t len; }`.
- **`(dep_array <cnt_scalar_lens> (max_count <K>) <elem_lens>)`.** Bidirectional fixed-capacity inline array `{ uint32_t count; <ElemC> items[K]; }`.
- **`(repeat_until_end (max_count <K>) <elem_lens>)` (experimental).** Repeats up to `K` elements until frame end without a count field. Requires `elem.min_wire_bytes >= 1` for termination and is allowed only inside `(length_prefixed ...)` or at the tail of `(seq ...)`.
- **`(length_prefixed <len_scalar_lens> <sub_lens>)`.** Bounds nested TLV streams or structures by a leading scalar length without duplicating the length field in memory.

### 3.4 Disjoint branches (`alt` / `branch`) and `QF_ABV` proofs

- **`(alt (branch <VariantName> <lens>)+)`.** Emits a dense public tag `enum` (friendly to `-Wswitch`) and `union`. Sparse `(enum ...)` and `(bitflags ...)` lower to fixed-width integer `typedef` plus `#define` constants to avoid C11 `-Wpedantic` warnings and C++17 `-fsanitize=enum` UB.
- **Compile-time disjointness (`QF_ABV`).** Instead of a fixed 16-byte cap, Bitwuzla proves over symbolic byte arrays `(Array (_ BitVec 32) (_ BitVec 8))` and symbolic `buf_len` that prefix overlap between every distinct branch pair $i < j$ is `UNSAT`. Branches containing `align_pad` check all starting residues `0 <= cur0 < 8`.

## 4. Generated C11 single-header ABI

Generated headers depend only on `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`, and `<string.h>` (no `<math.h>`, wrapped in `extern "C"`). Functions return `<Prefix>LensStatus` distinguishing `ERR_NEED_GROW` from `ERR_INVALID_VAL`.

- **`*_parse_prefix` and `*_parse_exact`.** Zero `out_val` with `memset` at entry so unused union padding or trailing array slots never leak uninitialized bytes.
- **`*_measure`, `*_emit`, and `*_emit_marked`.** Two-phase validation and emission. Calling `emit(&val, NULL, 0, &written, &needed)` returns `ERR_NEED_GROW` with exact `needed` bytes and never mutates `out_buf` on failure. `out_buf` omits `restrict` and uses `memmove` for `dep_slice` copies so zero-copy re-emission stays free of aliasing UB. `emit_marked` and `try_emit_marked` exist only for lenses containing `wire_offset` and write exact byte offsets on success.
- **Type deduplication and fast paths.** Deduplicates redundant PascalCase prefixes (`ClapState`, `WalFrameRecord`, `VrIpcPacket`, `WavRiffFile`) with numeric collision suffixes (`_2`, `_3`, ...), keeps module prefixes on `#define` enum constants, hoists bounds checks for fixed-size prefixes and arrays (`_parse_uchk_impl` and `_validate_uchk_impl`), unrolls scalar arrays up to length 8, lowers constant-tag `alt` to `switch`, and uses integer word compares/writes for 1, 2, 4, and 8 byte `ConstBytes`.
- **`*_canon_in_place`, `*_canon_exact_in_place`, and `*_canon`.** Two-pass $O(1)$-stack canonicalizers that allocate no value struct on the stack and handle `in_buf == out_buf` safely.
- **`*_eq` and `*_try_*`.** Semantic equality checks and `bool` convenience wrappers (`*_try_parse`, `*_try_parse_exact`, `*_try_emit`, `*_try_emit_marked`, `*_try_canon`).

## 5. Implementation and verification status

1. **Phase 1 (`crates/erminea-lens` core).** Implemented AST, type checking, static wire-length bounds, `default` acceptance checks, Bitwuzla `QF_ABV` disjointness proofs sharing `.erminea-cache/`, and C11 emission (`erminea emit-lens-c`). Verified with C11 ASan/UBSan tests and randomized `PutGet` / `GetPut` property tests.
2. **Phase 2 (CLI, MCP, and reference codecs).** Integrated with `erminea check`, `erminea fmt`, `erminea sync` `(lens_c ...)`, and `erminea mcp` (`erminea_emit_lens_c`). Validated across CLAP state, WAL frame, VR IPC, and WAV RIFF codecs in [examples/lens_probes](../examples/lens_probes) and the wire layer of [examples/erminea_kv](../examples/erminea_kv).
