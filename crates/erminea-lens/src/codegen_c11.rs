//! Freestanding C11 single-header code generator for experimental `.lens.ermn` bounded quotient lenses.
//!
//! ABI guarantees:
//! - Depends only on `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`, `<string.h>` (no `<math.h>` or heap).
//! - Explicit `<Prefix>LensStatus` enum distinguishing `ERR_NEED_GROW` from `ERR_INVALID_VAL`.
//! - Sparse enums/bitflags use fixed-width integer typedefs + `#define` constants (no C11
//!   `-Wc23-extensions` errors on `>= 0x80000000u`, no C++17 `-fsanitize=enum` UB).
//! - `alt` tags use dense `0..M-1` C `enum` types for `-Wswitch` exhaustiveness checks.
//! - `parse_prefix` zeroes `*out_val` up front (no uninitialized padding or tail array leaks).
//! - `emit` runs pure `measure` before touching `out_buf` (supports `out_buf == NULL, out_cap == 0`,
//!   zero partial writes, no `restrict` aliasing UB, `memmove` for zero-copy slice re-emit).
//! - `canon_in_place` and `canon` use O(1) stack (no stack-allocated value struct temporary) and
//!   support `in_buf == out_buf` safely.

use crate::ast::{AltBranch, Endian, LengthCodec, LensExpr, ScalarKind, UIntRepr};
use crate::check::CheckedLensModule;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

fn split_pascal_words(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut words = Vec::new();
    let mut start = 0;
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next_lower = chars.get(i + 1).is_some_and(|c| c.is_ascii_lowercase());
        if curr.is_ascii_uppercase()
            && (prev.is_ascii_lowercase() || prev.is_ascii_digit() || next_lower)
        {
            words.push(chars[start..i].iter().collect());
            start = i;
        }
    }
    if start < chars.len() {
        words.push(chars[start..].iter().collect());
    }
    words
}

fn is_unrollable_elem(expr: &LensExpr) -> bool {
    matches!(
        expr,
        LensExpr::Scalar(_)
            | LensExpr::IntIn { .. }
            | LensExpr::IntExcept { .. }
            | LensExpr::AsEnum { .. }
            | LensExpr::AsBitflags { .. }
    )
}

fn to_pascal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut upper_next = true;
    for ch in s.chars() {
        if ch == '_' || ch == '-' {
            upper_next = true;
        } else if upper_next {
            out.push(ch.to_ascii_uppercase());
            upper_next = false;
        } else {
            out.push(ch);
        }
    }
    if out.is_empty() {
        "Lens".to_string()
    } else {
        out
    }
}

pub(crate) fn to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let chars: Vec<char> = s.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                let prev = chars[i - 1];
                let next_lower = chars.get(i + 1).is_some_and(|c| c.is_ascii_lowercase());
                if prev != '_' && (prev.is_ascii_lowercase() || prev.is_ascii_digit() || next_lower)
                {
                    out.push('_');
                }
            }
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    out
}

fn to_upper_snake(s: &str) -> String {
    to_snake(s).to_ascii_uppercase()
}

fn is_c_or_cxx_keyword(s: &str) -> bool {
    matches!(
        s,
        // C11 keywords
        "auto"
            | "break"
            | "case"
            | "char"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extern"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "register"
            | "restrict"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "struct"
            | "switch"
            | "typedef"
            | "union"
            | "unsigned"
            | "void"
            | "volatile"
            | "while"
            | "_Alignas"
            | "_Alignof"
            | "_Atomic"
            | "_Bool"
            | "_Complex"
            | "_Generic"
            | "_Imaginary"
            | "_Noreturn"
            | "_Static_assert"
            | "_Thread_local"
            // C23 keywords
            | "alignas"
            | "alignof"
            | "bool"
            | "constexpr"
            | "false"
            | "nullptr"
            | "static_assert"
            | "thread_local"
            | "true"
            | "typeof"
            | "typeof_unqual"
            // C++17/20 keywords & alternative tokens
            | "and"
            | "and_eq"
            | "asm"
            | "bitand"
            | "bitor"
            | "catch"
            | "class"
            | "co_await"
            | "co_return"
            | "co_yield"
            | "compl"
            | "concept"
            | "const_cast"
            | "consteval"
            | "constinit"
            | "decltype"
            | "delete"
            | "dynamic_cast"
            | "explicit"
            | "export"
            | "friend"
            | "mutable"
            | "namespace"
            | "new"
            | "noexcept"
            | "not"
            | "not_eq"
            | "operator"
            | "or"
            | "or_eq"
            | "private"
            | "protected"
            | "public"
            | "reinterpret_cast"
            | "requires"
            | "static_cast"
            | "template"
            | "this"
            | "throw"
            | "try"
            | "typeid"
            | "typename"
            | "using"
            | "virtual"
            | "wchar_t"
            | "xor"
            | "xor_eq"
            | "char8_t"
            | "char16_t"
            | "char32_t"
    )
}

pub(crate) fn c_member_ident(raw: &str) -> String {
    if is_c_or_cxx_keyword(raw) {
        format!("{raw}_")
    } else {
        raw.to_string()
    }
}

fn uint_lit_c(val: u64, repr: UIntRepr) -> String {
    match repr {
        UIntRepr::U8 => format!("((uint8_t){val}u)"),
        UIntRepr::U16 => format!("((uint16_t){val}u)"),
        UIntRepr::U32 => format!("((uint32_t){val}u)"),
        UIntRepr::U64 => format!("((uint64_t){val}ull)"),
    }
}

fn int_lit_c(val: i128, sk: ScalarKind) -> String {
    match sk {
        ScalarKind::U8 => format!("((uint8_t){}u)", val as u8),
        ScalarKind::I8 => format!("((int8_t){})", val as i8),
        ScalarKind::U16(_) => format!("((uint16_t){}u)", val as u16),
        ScalarKind::I16(_) => format!("((int16_t){})", val as i16),
        ScalarKind::U32(_) => format!("((uint32_t){}u)", val as u32),
        ScalarKind::I32(_) => {
            let v = val as i32;
            if v == i32::MIN {
                "((int32_t)(-2147483647 - 1))".to_string()
            } else {
                format!("((int32_t){v})")
            }
        }
        ScalarKind::U64(_) => format!("((uint64_t){}ull)", val as u64),
        ScalarKind::I64(_) => {
            let v = val as i64;
            if v == i64::MIN {
                "((int64_t)(-9223372036854775807LL - 1LL))".to_string()
            } else {
                format!("((int64_t){v}LL)")
            }
        }
        ScalarKind::F32 { .. } | ScalarKind::F64 { .. } => unreachable!(),
    }
}

fn bytes_hex_initializer(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("0x{b:02x}u"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn read_fn_name(mod_snake: &str, sk: ScalarKind) -> String {
    let tag = match sk {
        ScalarKind::U8 => "u8",
        ScalarKind::I8 => "i8",
        ScalarKind::U16(Endian::Little) => "u16_le",
        ScalarKind::U16(Endian::Big) => "u16_be",
        ScalarKind::I16(Endian::Little) => "i16_le",
        ScalarKind::I16(Endian::Big) => "i16_be",
        ScalarKind::U32(Endian::Little) => "u32_le",
        ScalarKind::U32(Endian::Big) => "u32_be",
        ScalarKind::I32(Endian::Little) => "i32_le",
        ScalarKind::I32(Endian::Big) => "i32_be",
        ScalarKind::U64(Endian::Little) => "u64_le",
        ScalarKind::U64(Endian::Big) => "u64_be",
        ScalarKind::I64(Endian::Little) => "i64_le",
        ScalarKind::I64(Endian::Big) => "i64_be",
        ScalarKind::F32 {
            endian: Endian::Little,
            ..
        } => "f32_le",
        ScalarKind::F32 {
            endian: Endian::Big,
            ..
        } => "f32_be",
        ScalarKind::F64 {
            endian: Endian::Little,
            ..
        } => "f64_le",
        ScalarKind::F64 {
            endian: Endian::Big,
            ..
        } => "f64_be",
    };
    format!("{mod_snake}_lens_read_{tag}")
}

fn write_fn_name(mod_snake: &str, sk: ScalarKind) -> String {
    let tag = match sk {
        ScalarKind::U8 => "u8",
        ScalarKind::I8 => "i8",
        ScalarKind::U16(Endian::Little) => "u16_le",
        ScalarKind::U16(Endian::Big) => "u16_be",
        ScalarKind::I16(Endian::Little) => "i16_le",
        ScalarKind::I16(Endian::Big) => "i16_be",
        ScalarKind::U32(Endian::Little) => "u32_le",
        ScalarKind::U32(Endian::Big) => "u32_be",
        ScalarKind::I32(Endian::Little) => "i32_le",
        ScalarKind::I32(Endian::Big) => "i32_be",
        ScalarKind::U64(Endian::Little) => "u64_le",
        ScalarKind::U64(Endian::Big) => "u64_be",
        ScalarKind::I64(Endian::Little) => "i64_le",
        ScalarKind::I64(Endian::Big) => "i64_be",
        ScalarKind::F32 {
            endian: Endian::Little,
            ..
        } => "f32_le",
        ScalarKind::F32 {
            endian: Endian::Big,
            ..
        } => "f32_be",
        ScalarKind::F64 {
            endian: Endian::Little,
            ..
        } => "f64_le",
        ScalarKind::F64 {
            endian: Endian::Big,
            ..
        } => "f64_be",
    };
    format!("{mod_snake}_lens_write_{tag}")
}

struct Codegen<'a> {
    ctx: &'a CheckedLensModule,
    mod_snake: String,
    mod_pascal: String,
    mod_upper: String,
    status_ty: String,
    slice_ty: String,
    types_out: String,
    fns_out: String,
    named_c_type: BTreeMap<String, String>,
    named_is_unit: BTreeMap<String, bool>,
    named_has_wire_offset: BTreeMap<String, bool>,
    enum_c_type: BTreeMap<String, String>,
    bitflags_c_type: BTreeMap<String, String>,
    used_c_types: BTreeSet<String>,
    alt_meta: BTreeMap<String, (String, Vec<(String, String, Option<u32>, bool)>)>,
    seq: usize,
}

impl<'a> Codegen<'a> {
    fn new(ctx: &'a CheckedLensModule) -> Self {
        let mod_snake = to_snake(&ctx.module.name);
        let mod_pascal = to_pascal(&ctx.module.name);
        let mod_upper = to_upper_snake(&ctx.module.name);
        let status_ty = format!("{mod_pascal}LensStatus");
        let slice_ty = format!("{mod_pascal}Slice");
        Self {
            ctx,
            mod_snake,
            mod_pascal,
            mod_upper,
            status_ty,
            slice_ty,
            types_out: String::new(),
            fns_out: String::new(),
            named_c_type: BTreeMap::new(),
            named_is_unit: BTreeMap::new(),
            named_has_wire_offset: BTreeMap::new(),
            enum_c_type: BTreeMap::new(),
            bitflags_c_type: BTreeMap::new(),
            used_c_types: BTreeSet::new(),
            alt_meta: BTreeMap::new(),
            seq: 0,
        }
    }

    fn scoped_type_name(&mut self, hint: &str) -> String {
        let mod_words = split_pascal_words(&self.mod_pascal);
        let hint_pascal = to_pascal(hint);
        let hint_words = split_pascal_words(&hint_pascal);
        let base = if hint_words == mod_words {
            self.mod_pascal.clone()
        } else {
            let max_k = mod_words.len().min(hint_words.len());
            let mut overlap = 0usize;
            for k in (1..=max_k).rev() {
                if mod_words[mod_words.len() - k..] == hint_words[..k] {
                    overlap = k;
                    break;
                }
            }
            if overlap > 0 {
                let mut out = self.mod_pascal.clone();
                for w in &hint_words[overlap..] {
                    out.push_str(w);
                }
                out
            } else if !mod_words.is_empty() && hint_words.len() >= 2 && mod_words[0] == hint_words[0]
            {
                let mut out = self.mod_pascal.clone();
                for w in &hint_words[1..] {
                    out.push_str(w);
                }
                out
            } else {
                format!("{}{hint_pascal}", self.mod_pascal)
            }
        };
        if self.used_c_types.insert(base.clone()) {
            return base;
        }
        let mut n = 2usize;
        loop {
            let cand = format!("{base}_{n}");
            if self.used_c_types.insert(cand.clone()) {
                return cand;
            }
            n += 1;
        }
    }

    fn expr_has_wire_offset(&self, expr: &LensExpr) -> bool {
        match expr {
            LensExpr::WireOffset => true,
            LensExpr::Quotient { .. } => false,
            LensExpr::Ref(name) => self.named_has_wire_offset[name],
            LensExpr::Array { elem, .. }
            | LensExpr::DepArray { elem, .. }
            | LensExpr::RepeatUntilEnd { elem, .. }
            | LensExpr::LengthPrefixed { sub: elem, .. } => self.expr_has_wire_offset(elem),
            LensExpr::Seq(fields) => fields.iter().any(|f| self.expr_has_wire_offset(&f.lens)),
            LensExpr::Alt(branches) => branches.iter().any(|b| self.expr_has_wire_offset(&b.lens)),
            _ => false,
        }
    }

    fn fixed_wire_len(&self, expr: &LensExpr) -> Option<u64> {
        let m = self.ctx.expr_metrics(expr).ok()?;
        (m.min_wire_bytes == m.max_wire_bytes && !m.has_align_pad).then_some(m.min_wire_bytes)
    }

    fn first_const_prefix(&self, expr: &LensExpr) -> Option<Vec<u8>> {
        fn collect(cg: &Codegen<'_>, e: &LensExpr, out: &mut Vec<u8>) -> bool {
            match e {
                LensExpr::ConstBytes(pat) => {
                    out.extend_from_slice(pat);
                    true
                }
                LensExpr::WireOffset => true,
                LensExpr::Quotient { sub, .. } => collect(cg, sub, out),
                LensExpr::Ref(name) => collect(cg, &cg.ctx.find_lens(name).expr, out),
                LensExpr::Seq(fields) => {
                    for f in fields {
                        if !collect(cg, &f.lens, out) || out.len() >= 4 {
                            return false;
                        }
                    }
                    true
                }
                _ => false,
            }
        }
        let mut out = Vec::new();
        let _ = collect(self, expr, &mut out);
        (!out.is_empty()).then_some(out)
    }

    fn alt_switch_keys(&self, branches: &[AltBranch]) -> Option<(usize, Vec<u64>)> {
        if branches.is_empty() {
            return None;
        }
        let prefixes: Vec<Vec<u8>> = branches
            .iter()
            .map(|b| self.first_const_prefix(&b.lens))
            .collect::<Option<Vec<_>>>()?;
        for w in [1usize, 2, 4] {
            if prefixes.iter().any(|p| p.len() < w) {
                continue;
            }
            let mut keys = Vec::with_capacity(branches.len());
            let mut seen = BTreeSet::new();
            let mut unique = true;
            for p in &prefixes {
                let k = match w {
                    1 => p[0] as u64,
                    2 => u16::from_le_bytes([p[0], p[1]]) as u64,
                    4 => u32::from_le_bytes([p[0], p[1], p[2], p[3]]) as u64,
                    _ => unreachable!(),
                };
                if !seen.insert(k) {
                    unique = false;
                    break;
                }
                keys.push(k);
            }
            if unique {
                return Some((w, keys));
            }
        }
        None
    }

    fn emit_const_bytes_check(&mut self, out: &mut String, indent: &str, pat: &[u8], cur: &str, wire: &str) {
        let p = &self.mod_snake;
        match pat.len() {
            1 => {
                let _ = writeln!(out, "{indent}if (_buf[{cur}] != 0x{:02x}u) return {wire};", pat[0]);
            }
            2 => {
                let v = u16::from_le_bytes([pat[0], pat[1]]);
                let _ = writeln!(
                    out,
                    "{indent}if ({p}_lens_read_u16_le(_buf + {cur}) != 0x{v:04x}u) return {wire};"
                );
            }
            4 => {
                let v = u32::from_le_bytes([pat[0], pat[1], pat[2], pat[3]]);
                let _ = writeln!(
                    out,
                    "{indent}if ({p}_lens_read_u32_le(_buf + {cur}) != 0x{v:08x}u) return {wire};"
                );
            }
            8 => {
                let v = u64::from_le_bytes(pat[0..8].try_into().unwrap());
                let _ = writeln!(
                    out,
                    "{indent}if ({p}_lens_read_u64_le(_buf + {cur}) != 0x{v:016x}ull) return {wire};"
                );
            }
            w => {
                let cname = self.fresh("pat");
                let _ = writeln!(
                    out,
                    "{indent}static const uint8_t {cname}[{w}] = {{ {} }};",
                    bytes_hex_initializer(pat)
                );
                let _ = writeln!(
                    out,
                    "{indent}if (memcmp(_buf + {cur}, {cname}, {w}u) != 0) return {wire};"
                );
            }
        }
    }

    fn emit_const_bytes_write(&mut self, out: &mut String, indent: &str, pat: &[u8], cur: &str) {
        let p = &self.mod_snake;
        match pat.len() {
            1 => {
                let _ = writeln!(out, "{indent}_out[{cur}] = 0x{:02x}u;", pat[0]);
            }
            2 => {
                let v = u16::from_le_bytes([pat[0], pat[1]]);
                let _ = writeln!(out, "{indent}{p}_lens_write_u16_le(_out + {cur}, 0x{v:04x}u);");
            }
            4 => {
                let v = u32::from_le_bytes([pat[0], pat[1], pat[2], pat[3]]);
                let _ = writeln!(out, "{indent}{p}_lens_write_u32_le(_out + {cur}, 0x{v:08x}u);");
            }
            8 => {
                let v = u64::from_le_bytes(pat[0..8].try_into().unwrap());
                let _ = writeln!(out, "{indent}{p}_lens_write_u64_le(_out + {cur}, 0x{v:016x}ull);");
            }
            w => {
                let cname = self.fresh("pat");
                let _ = writeln!(
                    out,
                    "{indent}static const uint8_t {cname}[{w}] = {{ {} }};",
                    bytes_hex_initializer(pat)
                );
                let _ = writeln!(out, "{indent}memcpy(_out + {cur}, {cname}, {w}u);");
            }
        }
    }

    fn emit_switch_key_read(&self, out: &mut String, indent: &str, sw_key: &str, w: usize, cur: &str) {
        let p = &self.mod_snake;
        match w {
            1 => {
                let _ = writeln!(out, "{indent}uint32_t {sw_key} = (uint32_t)_buf[{cur}];");
            }
            2 => {
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {sw_key} = (uint32_t){p}_lens_read_u16_le(_buf + {cur});"
                );
            }
            4 => {
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {sw_key} = {p}_lens_read_u32_le(_buf + {cur});"
                );
            }
            _ => unreachable!(),
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("_{prefix}_{}", self.seq)
    }

    fn st(&self, tag: &str) -> String {
        format!("{}_LENS_{tag}", self.mod_upper)
    }

    fn emit_prelude(&mut self) {
        let g = format!("ERMINEA_LENS_{}_H", self.mod_upper);
        let _ = writeln!(self.types_out, "#ifndef {g}");
        let _ = writeln!(self.types_out, "#define {g}");
        let _ = writeln!(
            self.types_out,
            "/* Generated by Erminea (experimental `erminea-lens`, QF_ABV disjoint/quotient verified). */"
        );
        let _ = writeln!(self.types_out, "#include <stdbool.h>");
        let _ = writeln!(self.types_out, "#include <stddef.h>");
        let _ = writeln!(self.types_out, "#include <stdint.h>");
        let _ = writeln!(self.types_out, "#include <string.h>\n");
        let _ = writeln!(self.types_out, "#ifdef __cplusplus\nextern \"C\" {{\n#endif\n");

        let _ = writeln!(self.types_out, "typedef enum {} {{", self.status_ty);
        for (i, nm) in [
            "OK",
            "ERR_NULL",
            "ERR_EOF",
            "ERR_WIRE",
            "ERR_TRAILING",
            "ERR_INVALID_VAL",
            "ERR_NEED_GROW",
        ]
        .iter()
        .enumerate()
        {
            let _ = writeln!(self.types_out, "    {} = {i},", self.st(nm));
        }
        let _ = writeln!(self.types_out, "}} {};\n", self.status_ty);

        let _ = writeln!(
            self.types_out,
            "typedef struct {} {{\n    const uint8_t *ptr;\n    uint32_t len;\n}} {};\n",
            self.slice_ty, self.slice_ty
        );

        self.used_c_types.insert(self.status_ty.clone());
        self.used_c_types.insert(self.slice_ty.clone());

        for i in 0..self.ctx.module.enums.len() {
            let name = self.ctx.module.enums[i].name.clone();
            let repr = self.ctx.module.enums[i].repr;
            let ty_nm = self.scoped_type_name(&name);
            self.enum_c_type.insert(name.clone(), ty_nm.clone());
            let _ = writeln!(self.types_out, "typedef {} {ty_nm};", repr.c_type());
            let eu = to_upper_snake(&name);
            for (vn, vv) in &self.ctx.module.enums[i].variants {
                let vu = to_upper_snake(vn);
                let _ = writeln!(
                    self.types_out,
                    "#define {}_{eu}_{vu} {}",
                    self.mod_upper,
                    uint_lit_c(*vv, repr)
                );
            }
            self.types_out.push('\n');
        }
        for i in 0..self.ctx.module.bitflags.len() {
            let name = self.ctx.module.bitflags[i].name.clone();
            let repr = self.ctx.module.bitflags[i].repr;
            let all_mask = self.ctx.module.bitflags[i].all_mask;
            let ty_nm = self.scoped_type_name(&name);
            self.bitflags_c_type.insert(name.clone(), ty_nm.clone());
            let _ = writeln!(self.types_out, "typedef {} {ty_nm};", repr.c_type());
            let bu = to_upper_snake(&name);
            for (fnm, fv) in &self.ctx.module.bitflags[i].flags {
                let fu = to_upper_snake(fnm);
                let _ = writeln!(
                    self.types_out,
                    "#define {}_{bu}_{fu} {}",
                    self.mod_upper,
                    uint_lit_c(*fv, repr)
                );
            }
            let _ = writeln!(
                self.types_out,
                "#define {}_{bu}_ALL_MASK {}",
                self.mod_upper,
                uint_lit_c(all_mask, repr)
            );
            self.types_out.push('\n');
        }

        self.emit_scalar_helpers();
    }

    fn emit_scalar_helpers(&mut self) {
        let p = &self.mod_snake;
        let _ = write!(
            self.types_out,
            "static inline bool {p}_lens_is_finite_f32(float v) {{
    uint32_t b = 0u;
    memcpy(&b, &v, 4u);
    return (b & 0x7f800000u) != 0x7f800000u;
}}
static inline bool {p}_lens_is_finite_f64(double v) {{
    uint64_t b = 0ull;
    memcpy(&b, &v, 8u);
    return (b & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}}
static inline uint8_t {p}_lens_read_u8(const uint8_t *b) {{ return b[0]; }}
static inline void {p}_lens_write_u8(uint8_t *b, uint8_t v) {{ b[0] = v; }}
static inline int8_t {p}_lens_read_i8(const uint8_t *b) {{ return (int8_t)b[0]; }}
static inline void {p}_lens_write_i8(uint8_t *b, int8_t v) {{ b[0] = (uint8_t)v; }}
static inline uint16_t {p}_lens_read_u16_le(const uint8_t *b) {{ return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8)); }}
static inline uint16_t {p}_lens_read_u16_be(const uint8_t *b) {{ return (uint16_t)(((uint16_t)b[0] << 8) | (uint16_t)b[1]); }}
static inline void {p}_lens_write_u16_le(uint8_t *b, uint16_t v) {{ b[0] = (uint8_t)(v & 0xffu); b[1] = (uint8_t)(v >> 8); }}
static inline void {p}_lens_write_u16_be(uint8_t *b, uint16_t v) {{ b[0] = (uint8_t)(v >> 8); b[1] = (uint8_t)(v & 0xffu); }}
static inline int16_t {p}_lens_read_i16_le(const uint8_t *b) {{ return (int16_t){p}_lens_read_u16_le(b); }}
static inline int16_t {p}_lens_read_i16_be(const uint8_t *b) {{ return (int16_t){p}_lens_read_u16_be(b); }}
static inline void {p}_lens_write_i16_le(uint8_t *b, int16_t v) {{ {p}_lens_write_u16_le(b, (uint16_t)v); }}
static inline void {p}_lens_write_i16_be(uint8_t *b, int16_t v) {{ {p}_lens_write_u16_be(b, (uint16_t)v); }}
static inline uint32_t {p}_lens_read_u32_le(const uint8_t *b) {{
    return ((uint32_t)b[0]) | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}}
static inline uint32_t {p}_lens_read_u32_be(const uint8_t *b) {{
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | ((uint32_t)b[3]);
}}
static inline void {p}_lens_write_u32_le(uint8_t *b, uint32_t v) {{
    b[0] = (uint8_t)(v & 0xffu); b[1] = (uint8_t)((v >> 8) & 0xffu);
    b[2] = (uint8_t)((v >> 16) & 0xffu); b[3] = (uint8_t)((v >> 24) & 0xffu);
}}
static inline void {p}_lens_write_u32_be(uint8_t *b, uint32_t v) {{
    b[0] = (uint8_t)((v >> 24) & 0xffu); b[1] = (uint8_t)((v >> 16) & 0xffu);
    b[2] = (uint8_t)((v >> 8) & 0xffu); b[3] = (uint8_t)(v & 0xffu);
}}
static inline int32_t {p}_lens_read_i32_le(const uint8_t *b) {{ return (int32_t){p}_lens_read_u32_le(b); }}
static inline int32_t {p}_lens_read_i32_be(const uint8_t *b) {{ return (int32_t){p}_lens_read_u32_be(b); }}
static inline void {p}_lens_write_i32_le(uint8_t *b, int32_t v) {{ {p}_lens_write_u32_le(b, (uint32_t)v); }}
static inline void {p}_lens_write_i32_be(uint8_t *b, int32_t v) {{ {p}_lens_write_u32_be(b, (uint32_t)v); }}
static inline uint64_t {p}_lens_read_u64_le(const uint8_t *b) {{
    return ((uint64_t){p}_lens_read_u32_le(b)) | ((uint64_t){p}_lens_read_u32_le(b + 4) << 32);
}}
static inline uint64_t {p}_lens_read_u64_be(const uint8_t *b) {{
    return ((uint64_t){p}_lens_read_u32_be(b) << 32) | ((uint64_t){p}_lens_read_u32_be(b + 4));
}}
static inline void {p}_lens_write_u64_le(uint8_t *b, uint64_t v) {{
    {p}_lens_write_u32_le(b, (uint32_t)(v & 0xffffffffull));
    {p}_lens_write_u32_le(b + 4, (uint32_t)(v >> 32));
}}
static inline void {p}_lens_write_u64_be(uint8_t *b, uint64_t v) {{
    {p}_lens_write_u32_be(b, (uint32_t)(v >> 32));
    {p}_lens_write_u32_be(b + 4, (uint32_t)(v & 0xffffffffull));
}}
static inline int64_t {p}_lens_read_i64_le(const uint8_t *b) {{ return (int64_t){p}_lens_read_u64_le(b); }}
static inline int64_t {p}_lens_read_i64_be(const uint8_t *b) {{ return (int64_t){p}_lens_read_u64_be(b); }}
static inline void {p}_lens_write_i64_le(uint8_t *b, int64_t v) {{ {p}_lens_write_u64_le(b, (uint64_t)v); }}
static inline void {p}_lens_write_i64_be(uint8_t *b, int64_t v) {{ {p}_lens_write_u64_be(b, (uint64_t)v); }}
static inline float {p}_lens_read_f32_le(const uint8_t *b) {{ uint32_t u = {p}_lens_read_u32_le(b); float f = 0.0f; memcpy(&f, &u, 4u); return f; }}
static inline float {p}_lens_read_f32_be(const uint8_t *b) {{ uint32_t u = {p}_lens_read_u32_be(b); float f = 0.0f; memcpy(&f, &u, 4u); return f; }}
static inline void {p}_lens_write_f32_le(uint8_t *b, float f) {{ uint32_t u = 0u; memcpy(&u, &f, 4u); {p}_lens_write_u32_le(b, u); }}
static inline void {p}_lens_write_f32_be(uint8_t *b, float f) {{ uint32_t u = 0u; memcpy(&u, &f, 4u); {p}_lens_write_u32_be(b, u); }}
static inline double {p}_lens_read_f64_le(const uint8_t *b) {{ uint64_t u = {p}_lens_read_u64_le(b); double d = 0.0; memcpy(&d, &u, 8u); return d; }}
static inline double {p}_lens_read_f64_be(const uint8_t *b) {{ uint64_t u = {p}_lens_read_u64_be(b); double d = 0.0; memcpy(&d, &u, 8u); return d; }}
static inline void {p}_lens_write_f64_le(uint8_t *b, double d) {{ uint64_t u = 0ull; memcpy(&u, &d, 8u); {p}_lens_write_u64_le(b, u); }}
static inline void {p}_lens_write_f64_be(uint8_t *b, double d) {{ uint64_t u = 0ull; memcpy(&u, &d, 8u); {p}_lens_write_u64_be(b, u); }}
static inline bool {p}_lens_slice_eq({slice_ty} a, {slice_ty} b) {{
    if (a.len != b.len) return false;
    if (a.len == 0u) return true;
    if (a.ptr == NULL || b.ptr == NULL) return false;
    return memcmp(a.ptr, b.ptr, (size_t)a.len) == 0;
}}
",
            slice_ty = self.slice_ty
        );
        self.types_out.push('\n');
    }

    fn declare_type(
        &mut self,
        expr: &LensExpr,
        hint: &str,
        is_top: bool,
    ) -> (String, Option<u32>, bool) {
        match expr {
            LensExpr::Scalar(sk)
            | LensExpr::IntIn { scalar: sk, .. }
            | LensExpr::IntExcept { scalar: sk, .. } => (sk.c_type().to_string(), None, false),
            LensExpr::AsEnum { enum_name, .. } => {
                (self.enum_c_type[enum_name].clone(), None, false)
            }
            LensExpr::AsBitflags { flags_name, .. } => {
                (self.bitflags_c_type[flags_name].clone(), None, false)
            }
            LensExpr::WireOffset => ("uint32_t".to_string(), None, false),
            LensExpr::ConstBytes(_) | LensExpr::PadBytes { .. } | LensExpr::AlignPad { .. } | LensExpr::Quotient { .. } => {
                if is_top {
                    let ty = self.scoped_type_name(hint);
                    let _ = writeln!(
                        self.types_out,
                        "typedef struct {ty} {{\n    uint8_t _unit;\n}} {ty};\n"
                    );
                    (ty, None, true)
                } else {
                    ("uint8_t".to_string(), None, true)
                }
            }
            LensExpr::FixedBytes(n) => {
                if is_top {
                    let ty = self.scoped_type_name(hint);
                    let _ = writeln!(
                        self.types_out,
                        "typedef struct {ty} {{\n    uint8_t bytes[{n}];\n}} {ty};\n"
                    );
                    (ty, None, false)
                } else {
                    ("uint8_t".to_string(), Some(*n), false)
                }
            }
            LensExpr::CStrPadded(n) => {
                let n1 = n + 1;
                let ty = self.scoped_type_name(hint);
                let _ = writeln!(
                    self.types_out,
                    "typedef struct {ty} {{\n    uint32_t len;\n    char bytes[{n1}];\n}} {ty};\n"
                );
                (ty, None, false)
            }
            LensExpr::Ref(name) => {
                let cty = self.named_c_type[name].clone();
                let is_u = self.named_is_unit[name];
                (cty, None, is_u)
            }
            LensExpr::DepSlice { .. } => (self.slice_ty.clone(), None, false),
            LensExpr::LengthPrefixed { sub, .. } => self.declare_type(sub, hint, is_top),
            LensExpr::Array { count, elem } => {
                let (et, e_arr, e_unit) = self.declare_type(elem, &format!("{hint}Elem"), false);
                if e_unit {
                    if is_top {
                        let ty = self.scoped_type_name(hint);
                        let _ = writeln!(
                            self.types_out,
                            "typedef struct {ty} {{\n    uint8_t _unit;\n}} {ty};\n"
                        );
                        (ty, None, true)
                    } else {
                        ("uint8_t".to_string(), None, true)
                    }
                } else if e_arr.is_some() || is_top {
                    let inner_ty = if let Some(inner_n) = e_arr {
                        let wrap = self.scoped_type_name(&format!("{hint}Elem"));
                        let _ = writeln!(
                            self.types_out,
                            "typedef struct {wrap} {{\n    {et} bytes[{inner_n}];\n}} {wrap};\n"
                        );
                        wrap
                    } else {
                        et
                    };
                    if is_top {
                        let ty = self.scoped_type_name(hint);
                        let _ = writeln!(
                            self.types_out,
                            "typedef struct {ty} {{\n    {inner_ty} items[{count}];\n}} {ty};\n"
                        );
                        (ty, None, false)
                    } else {
                        (inner_ty, Some(*count), false)
                    }
                } else {
                    (et, Some(*count), false)
                }
            }
            LensExpr::DepArray {
                max_count, elem, ..
            }
            | LensExpr::RepeatUntilEnd { max_count, elem } => {
                let (et, e_arr, _) = self.declare_type(elem, &format!("{hint}Item"), false);
                let elem_ty = if let Some(inner_n) = e_arr {
                    let wrap = self.scoped_type_name(&format!("{hint}Item"));
                    let _ = writeln!(
                        self.types_out,
                        "typedef struct {wrap} {{\n    {et} bytes[{inner_n}];\n}} {wrap};\n"
                    );
                    wrap
                } else {
                    et
                };
                let ty = self.scoped_type_name(hint);
                let _ = writeln!(
                    self.types_out,
                    "typedef struct {ty} {{\n    uint32_t count;\n    {elem_ty} items[{max_count}];\n}} {ty};\n"
                );
                (ty, None, false)
            }
            LensExpr::Seq(fields) => {
                let mut members = Vec::new();
                for f in fields {
                    let (ft, f_arr, f_unit) =
                        self.declare_type(&f.lens, &format!("{hint}{}", to_pascal(&f.name)), false);
                    if !f_unit {
                        let fm = c_member_ident(&f.name);
                        if let Some(n) = f_arr {
                            members.push(format!("    {ft} {fm}[{n}];"));
                        } else {
                            members.push(format!("    {ft} {fm};"));
                        }
                    }
                }
                if members.is_empty() {
                    if is_top {
                        let ty = self.scoped_type_name(hint);
                        let _ = writeln!(
                            self.types_out,
                            "typedef struct {ty} {{\n    uint8_t _unit;\n}} {ty};\n"
                        );
                        (ty, None, true)
                    } else {
                        ("uint8_t".to_string(), None, true)
                    }
                } else {
                    let ty = self.scoped_type_name(hint);
                    let _ = writeln!(self.types_out, "typedef struct {ty} {{");
                    for m in members {
                        let _ = writeln!(self.types_out, "{m}");
                    }
                    let _ = writeln!(self.types_out, "}} {ty};\n");
                    (ty, None, false)
                }
            }
            LensExpr::Alt(branches) => {
                let mut u_members = Vec::new();
                let mut branch_types = Vec::with_capacity(branches.len());
                for b in branches {
                    let b_hint = format!("{hint}{}", to_pascal(&b.name));
                    let (bt, b_arr, b_unit) = self.declare_type(&b.lens, &b_hint, false);
                    branch_types.push((bt, b_arr, b_unit));
                }
                let ty = self.scoped_type_name(hint);
                let tag_ty = format!("{ty}Tag");
                self.used_c_types.insert(tag_ty.clone());
                let upper_ty = to_upper_snake(&ty);
                let mut meta_branches = Vec::with_capacity(branches.len());
                for (b, (bt, b_arr, b_unit)) in branches.iter().zip(branch_types) {
                    let bu = to_upper_snake(&b.name);
                    meta_branches.push((format!("{upper_ty}_{bu}"), bt.clone(), b_arr, b_unit));
                    if !b_unit {
                        let mname = c_member_ident(&to_snake(&b.name));
                        if let Some(n) = b_arr {
                            u_members.push(format!("        {bt} {mname}[{n}];"));
                        } else {
                            u_members.push(format!("        {bt} {mname};"));
                        }
                    }
                }
                self.alt_meta
                    .insert(hint.to_string(), (tag_ty.clone(), meta_branches));
                let _ = writeln!(self.types_out, "typedef enum {tag_ty} {{");
                for (i, b) in branches.iter().enumerate() {
                    let bu = to_upper_snake(&b.name);
                    let _ = writeln!(self.types_out, "    {upper_ty}_{bu} = {i},");
                }
                let _ = writeln!(self.types_out, "}} {tag_ty};\n");
                let _ = writeln!(self.types_out, "typedef struct {ty} {{");
                let _ = writeln!(self.types_out, "    {tag_ty} tag;");
                if !u_members.is_empty() {
                    let _ = writeln!(self.types_out, "    union {{");
                    for m in u_members {
                        let _ = writeln!(self.types_out, "{m}");
                    }
                    let _ = writeln!(self.types_out, "    }} as;");
                }
                let _ = writeln!(self.types_out, "}} {ty};\n");
                (ty, None, false)
            }
        }
    }

    fn emit_val_pred_check(
        &self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        val_expr: &str,
        err_ret: &str,
    ) {
        match expr {
            LensExpr::Scalar(sk) if sk.is_finite_float() => {
                let p = &self.mod_snake;
                let fnm = if sk.bit_width() == 32 {
                    format!("{p}_lens_is_finite_f32")
                } else {
                    format!("{p}_lens_is_finite_f64")
                };
                let _ = writeln!(out, "{indent}if (!{fnm}({val_expr})) return {err_ret};");
            }
            LensExpr::IntIn { scalar, lo, hi } => {
                let (tmin, tmax) = scalar.int_bounds().unwrap();
                let mut conds = Vec::new();
                if *lo > tmin {
                    conds.push(format!("({val_expr}) < {}", int_lit_c(*lo, *scalar)));
                }
                if *hi < tmax {
                    conds.push(format!("({val_expr}) > {}", int_lit_c(*hi, *scalar)));
                }
                if !conds.is_empty() {
                    let _ = writeln!(out, "{indent}if ({}) return {err_ret};", conds.join(" || "));
                }
            }
            LensExpr::IntExcept { scalar, excluded } => {
                let conds: Vec<String> = excluded
                    .iter()
                    .map(|v| format!("({val_expr}) == {}", int_lit_c(*v, *scalar)))
                    .collect();
                if !conds.is_empty() {
                    let _ = writeln!(out, "{indent}if ({}) return {err_ret};", conds.join(" || "));
                }
            }
            LensExpr::AsEnum { enum_name, scalar } => {
                let ed = self.ctx.find_enum(enum_name);
                let repr = scalar.uint_repr().unwrap();
                let checks: Vec<String> = ed
                    .variants
                    .iter()
                    .map(|(_, dv)| format!("({val_expr}) != {}", uint_lit_c(*dv, repr)))
                    .collect();
                let _ = writeln!(out, "{indent}if ({}) return {err_ret};", checks.join(" && "));
            }
            LensExpr::AsBitflags { flags_name, scalar } => {
                let bf = self.ctx.find_bitflags(flags_name);
                let repr = scalar.uint_repr().unwrap();
                let width_mask = repr.max_val();
                let invalid = (!bf.all_mask) & width_mask;
                if invalid != 0 {
                    let _ = writeln!(
                        out,
                        "{indent}if ((({val_expr}) & {}) != 0) return {err_ret};",
                        uint_lit_c(invalid, repr)
                    );
                }
            }
            _ => {}
        }
    }

    fn emit_len_codec_check(
        &self,
        out: &mut String,
        indent: &str,
        lc: LengthCodec,
        val_expr: &str,
        err_ret: &str,
    ) {
        let repr_max = lc.scalar.uint_repr().unwrap().max_val() as u32;
        let mut conds = Vec::new();
        if lc.lo > 0 {
            conds.push(format!("({val_expr}) < {}u", lc.lo));
        }
        if lc.hi < repr_max {
            conds.push(format!("({val_expr}) > {}u", lc.hi));
        }
        if !conds.is_empty() {
            let _ = writeln!(out, "{indent}if ({}) return {err_ret};", conds.join(" || "));
        }
    }

    fn emit_parse_body(
        &mut self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        hint: &str,
        dst: &str,
        cur: &str,
        end: &str,
        prechecked: bool,
    ) {
        let eof = self.st("ERR_EOF");
        let wire = self.st("ERR_WIRE");
        match expr {
            LensExpr::Scalar(sk) => {
                let w = sk.byte_len();
                let rf = read_fn_name(&self.mod_snake, *sk);
                if !prechecked {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {eof};");
                }
                let _ = writeln!(out, "{indent}({dst}) = {rf}(_buf + {cur});");
                self.emit_val_pred_check(out, indent, expr, dst, &wire);
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::IntIn { scalar, .. }
            | LensExpr::IntExcept { scalar, .. }
            | LensExpr::AsEnum { scalar, .. }
            | LensExpr::AsBitflags { scalar, .. } => {
                let w = scalar.byte_len();
                let rf = read_fn_name(&self.mod_snake, *scalar);
                if !prechecked {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {eof};");
                }
                let _ = writeln!(out, "{indent}({dst}) = {rf}(_buf + {cur});");
                self.emit_val_pred_check(out, indent, expr, dst, &wire);
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::ConstBytes(pat) => {
                let w = pat.len();
                if !prechecked && w > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {eof};");
                }
                self.emit_const_bytes_check(out, indent, pat, cur, &wire);
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::FixedBytes(n) => {
                if !prechecked && *n > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {n}u) return {eof};");
                }
                let _ = writeln!(out, "{indent}memcpy({dst}, _buf + {cur}, {n}u);");
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::CStrPadded(n) => {
                if !prechecked && *n > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {n}u) return {eof};");
                }
                let nul_p = self.fresh("nul");
                let sl_len = self.fresh("cslen");
                let _ = writeln!(
                    out,
                    "{indent}const void *{nul_p} = memchr(_buf + {cur}, 0, {n}u);"
                );
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {sl_len} = ({nul_p} != NULL) ? (uint32_t)((const uint8_t *){nul_p} - (_buf + {cur})) : {n}u;"
                );
                let _ = writeln!(out, "{indent}({dst}).len = {sl_len};");
                let _ = writeln!(
                    out,
                    "{indent}if ({sl_len} > 0u) memcpy(({dst}).bytes, _buf + {cur}, (size_t){sl_len});"
                );
                let _ = writeln!(
                    out,
                    "{indent}memset(({dst}).bytes + {sl_len}, 0, (size_t)({n}u + 1u - {sl_len}));"
                );
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::PadBytes {
                count,
                fill,
                strict_fill,
            } => {
                if !prechecked && *count > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {count}u) return {eof};");
                }
                if *strict_fill {
                    let iv = self.fresh("pi");
                    let _ = writeln!(
                        out,
                        "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) if (_buf[{cur} + {iv}] != 0x{fill:02x}u) return {wire};"
                    );
                }
                let _ = writeln!(out, "{indent}{cur} += {count}u;");
            }
            LensExpr::AlignPad {
                align,
                fill,
                strict_fill,
            } => {
                let pv = self.fresh("pad");
                let m = align - 1;
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {pv} = ({align}u - ({cur} & {m}u)) & {m}u;"
                );
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {pv}) return {eof};");
                if *strict_fill {
                    let iv = self.fresh("pi");
                    let _ = writeln!(
                        out,
                        "{indent}for (uint32_t {iv} = 0u; {iv} < {pv}; ++{iv}) if (_buf[{cur} + {iv}] != 0x{fill:02x}u) return {wire};"
                    );
                }
                let _ = writeln!(out, "{indent}{cur} += {pv};");
            }
            LensExpr::WireOffset => {
                let _ = writeln!(out, "{indent}({dst}) = {cur};");
            }
            LensExpr::Quotient { sub, .. } => {
                let _ = writeln!(out, "{indent}{{");
                let inner_ind = format!("{indent}    ");
                self.emit_inline_validate_expr(out, &inner_ind, sub, cur, end, None);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::Ref(name) => {
                let suffix = if prechecked && self.fixed_wire_len(&LensExpr::Ref(name.clone())).is_some() {
                    "parse_uchk_impl"
                } else {
                    "parse_impl"
                };
                let fn_nm = format!("{}_{}_{suffix}", self.mod_snake, to_snake(name));
                let ok_st = self.st("OK");
                let sv = self.fresh("st");
                if self.named_is_unit[name] {
                    let _ = writeln!(
                        out,
                        "{indent}{st} {sv} = {fn_nm}(_buf, {end}, NULL, &{cur});",
                        st = self.status_ty
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{indent}{st} {sv} = {fn_nm}(_buf, {end}, &({dst}), &{cur});",
                        st = self.status_ty
                    );
                }
                let _ = writeln!(out, "{indent}if ({sv} != {ok_st}) return {sv};");
            }
            LensExpr::Seq(fields) => {
                let mut hoisted_k = 0usize;
                if !prechecked {
                    let mut prefix_bytes = 0u64;
                    let mut k = 0usize;
                    for f in fields {
                        if let Some(fw) = self.fixed_wire_len(&f.lens) {
                            prefix_bytes += fw;
                            k += 1;
                        } else {
                            break;
                        }
                    }
                    if k >= 2 && prefix_bytes > 0 {
                        let _ = writeln!(
                            out,
                            "{indent}if ({end} - {cur} < {prefix_bytes}u) return {eof};"
                        );
                        hoisted_k = k;
                    }
                }
                for (fi, f) in fields.iter().enumerate() {
                    let fm = self.ctx.expr_metrics(&f.lens).unwrap();
                    let fh = format!("{hint}{}", to_pascal(&f.name));
                    let f_pre = prechecked || fi < hoisted_k;
                    if fm.is_unit {
                        self.emit_parse_body(out, indent, &f.lens, &fh, "_unused", cur, end, f_pre);
                    } else {
                        let fd = format!("({dst}).{}", c_member_ident(&f.name));
                        self.emit_parse_body(out, indent, &f.lens, &fh, &fd, cur, end, f_pre);
                    }
                }
            }
            LensExpr::Array { count, elem } => {
                let em = self.ctx.expr_metrics(elem).unwrap();
                let elem_fixed = self.fixed_wire_len(elem);
                let mut elem_pre = prechecked && elem_fixed.is_some();
                if !prechecked && *count > 0 {
                    if let Some(ew) = elem_fixed {
                        if ew > 0 {
                            let tot = (*count as u64) * ew;
                            let _ = writeln!(out, "{indent}if ({end} - {cur} < {tot}u) return {eof};");
                        }
                        elem_pre = true;
                    }
                }
                let eh = format!("{hint}Elem");
                if *count <= 8 && is_unrollable_elem(elem) {
                    for idx in 0..*count {
                        let ed = if em.is_unit {
                            "_unused".to_string()
                        } else {
                            format!("({dst})[{idx}]")
                        };
                        self.emit_parse_body(out, indent, elem, &eh, &ed, cur, end, elem_pre);
                    }
                } else {
                    let iv = self.fresh("ai");
                    let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) {{");
                    let inner_ind = format!("{indent}    ");
                    let ed = if em.is_unit {
                        "_unused".to_string()
                    } else if matches!(**elem, LensExpr::FixedBytes(_)) {
                        format!("({dst})[{iv}].bytes")
                    } else {
                        format!("({dst})[{iv}]")
                    };
                    self.emit_parse_body(out, &inner_ind, elem, &eh, &ed, cur, end, elem_pre);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            LensExpr::DepSlice { len_codec, max_len } => {
                let hw = len_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("sl_len");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {hw}u) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {lv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                self.emit_len_codec_check(out, indent, *len_codec, &lv, &wire);
                let _ = writeln!(out, "{indent}if ({lv} > {max_len}u) return {wire};");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {lv}) return {eof};");
                let _ = writeln!(out, "{indent}({dst}).ptr = ({lv} == 0u) ? NULL : (_buf + {cur});");
                let _ = writeln!(out, "{indent}({dst}).len = {lv};");
                let _ = writeln!(out, "{indent}{cur} += {lv};");
            }
            LensExpr::DepArray {
                cnt_codec,
                max_count,
                elem,
            } => {
                let hw = cnt_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, cnt_codec.scalar);
                let cv = self.fresh("cnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {hw}u) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {cv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                self.emit_len_codec_check(out, indent, *cnt_codec, &cv, &wire);
                let _ = writeln!(out, "{indent}if ({cv} > {max_count}u) return {wire};");
                let elem_pre = if let Some(ew) = self.fixed_wire_len(elem) {
                    if ew > 0 {
                        let _ = writeln!(
                            out,
                            "{indent}if ((uint64_t)({end} - {cur}) < (uint64_t){cv} * {ew}ull) return {eof};"
                        );
                    }
                    true
                } else {
                    false
                };
                let _ = writeln!(out, "{indent}({dst}).count = {cv};");
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                let ih = format!("{hint}Item");
                let ed = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    format!("({dst}).items[{iv}].bytes")
                } else {
                    format!("({dst}).items[{iv}]")
                };
                self.emit_parse_body(out, &inner_ind, elem, &ih, &ed, cur, end, elem_pre);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::RepeatUntilEnd { max_count, elem } => {
                let cv = self.fresh("rcnt");
                let _ = writeln!(out, "{indent}uint32_t {cv} = 0u;");
                let _ = writeln!(out, "{indent}while ({cur} < {end}) {{");
                let inner_ind = format!("{indent}    ");
                let _ = writeln!(out, "{inner_ind}if ({cv} >= {max_count}u) return {wire};");
                let ih = format!("{hint}Item");
                let ed = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    format!("({dst}).items[{cv}].bytes")
                } else {
                    format!("({dst}).items[{cv}]")
                };
                self.emit_parse_body(out, &inner_ind, elem, &ih, &ed, cur, end, false);
                let _ = writeln!(out, "{inner_ind}{cv}++;");
                let _ = writeln!(out, "{indent}}}");
                let _ = writeln!(out, "{indent}({dst}).count = {cv};");
            }
            LensExpr::LengthPrefixed { len_codec, sub } => {
                let hw = len_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("lp_len");
                let sub_end = self.fresh("lp_end");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {hw}u) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {lv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                self.emit_len_codec_check(out, indent, *len_codec, &lv, &wire);
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {lv}) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {sub_end} = {cur} + {lv};");
                self.emit_parse_body(out, indent, sub, hint, dst, cur, &sub_end, false);
                let _ = writeln!(out, "{indent}if ({cur} != {sub_end}) return {wire};");
            }
            LensExpr::Alt(branches) => {
                let (_tag_ty, meta_branches) = self.alt_meta[hint].clone();
                if let Some((w, keys)) = self.alt_switch_keys(branches) {
                    if !prechecked {
                        let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {wire};");
                    }
                    let sw_key = self.fresh("sw");
                    self.emit_switch_key_read(out, indent, &sw_key, w, cur);
                    let _ = writeln!(out, "{indent}switch ({sw_key}) {{");
                    for ((i, b), key) in branches.iter().enumerate().zip(keys) {
                        let (ref tag_const, _, _, b_unit) = meta_branches[i];
                        let b_hint = format!("{hint}{}", to_pascal(&b.name));
                        let b_dst = if b_unit {
                            "_unused".to_string()
                        } else {
                            format!("({dst}).as.{}", c_member_ident(&to_snake(&b.name)))
                        };
                        let _ = writeln!(out, "{indent}case 0x{key:x}u: {{");
                        let inner_ind = format!("{indent}    ");
                        self.emit_parse_body(out, &inner_ind, &b.lens, &b_hint, &b_dst, cur, end, false);
                        let _ = writeln!(out, "{inner_ind}({dst}).tag = {tag_const};");
                        let _ = writeln!(out, "{inner_ind}break;\n{indent}}}");
                    }
                    let _ = writeln!(out, "{indent}default: return {wire};\n{indent}}}");
                } else {
                    let ok_st = self.st("OK");
                    let matched = self.fresh("alt_ok");
                    let _ = writeln!(out, "{indent}bool {matched} = false;");
                    for (i, b) in branches.iter().enumerate() {
                        let (ref tag_const, ref bty, b_arr, b_unit) = meta_branches[i];
                        let b_hint = format!("{hint}{}", to_pascal(&b.name));
                        let helper =
                            self.emit_alt_branch_parse_fn(&b.lens, &b_hint, bty, b_arr, b_unit);
                        let try_cur = self.fresh("tcur");
                        let bst = self.fresh("bst");
                        let _ = writeln!(out, "{indent}if (!{matched}) {{");
                        let _ = writeln!(out, "{indent}    uint32_t {try_cur} = {cur};");
                        let _ = writeln!(
                            out,
                            "{indent}    {st} {bst} = {helper}(_buf, {end}, {try_arg}, &{try_cur});",
                            st = self.status_ty,
                            try_arg = if b_unit {
                                "NULL".to_string()
                            } else {
                                format!("&({dst}).as.{}", c_member_ident(&to_snake(&b.name)))
                            }
                        );
                        let _ = writeln!(out, "{indent}    if ({bst} == {ok_st}) {{");
                        let _ = writeln!(out, "{indent}        ({dst}).tag = {tag_const};");
                        let _ = writeln!(out, "{indent}        {cur} = {try_cur};");
                        let _ = writeln!(out, "{indent}        {matched} = true;");
                        let _ = writeln!(out, "{indent}    }}");
                        let _ = writeln!(out, "{indent}}}");
                    }
                    let _ = writeln!(out, "{indent}if (!{matched}) return {wire};");
                }
            }
        }
    }

    fn emit_alt_branch_parse_fn(
        &mut self,
        lens: &LensExpr,
        b_hint: &str,
        bty: &str,
        b_arr: Option<u32>,
        is_unit: bool,
    ) -> String {
        let fn_nm = self.fresh(&format!("{}_br_parse", self.mod_snake));
        let param = if is_unit {
            "void *_out".to_string()
        } else if let Some(n) = b_arr {
            format!("{bty} (*_out)[{n}]")
        } else {
            format!("{bty} *_out")
        };
        let mut body = String::new();
        let ok_st = self.st("OK");
        if is_unit {
            let _ = writeln!(body, "    (void)_out;");
            self.emit_parse_body(&mut body, "    ", lens, b_hint, "_unused", "_cur", "_end", false);
        } else {
            self.emit_parse_body(&mut body, "    ", lens, b_hint, "*_out", "_cur", "_end", false);
        }
        let _ = writeln!(
            self.fns_out,
            "static inline {st} {fn_nm}(const uint8_t *_buf, uint32_t _end, {param}, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{body}    *_cur_io = _cur;
    return {ok_st};
}}\n",
            st = self.status_ty
        );
        fn_nm
    }

    fn emit_inline_validate_expr(
        &mut self,
        out: &mut String,
        indent: &str,
        sub: &LensExpr,
        cur: &str,
        end: &str,
        err_override: Option<&str>,
    ) {
        let fn_nm = self.fresh(&format!("{}_val_sub", self.mod_snake));
        let ok_st = self.st("OK");
        let mut body = String::new();
        self.emit_validate_body(&mut body, "    ", sub, "_cur", "_end", false);
        let _ = writeln!(
            self.fns_out,
            "static inline {st} {fn_nm}(const uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{body}    *_cur_io = _cur;
    return {ok_st};
}}\n",
            st = self.status_ty
        );
        let sv = self.fresh("vst");
        let _ = writeln!(
            out,
            "{indent}{st} {sv} = {fn_nm}(_buf, {end}, &{cur});",
            st = self.status_ty
        );
        let ret_e = err_override.unwrap_or(&sv);
        let _ = writeln!(out, "{indent}if ({sv} != {ok_st}) return {ret_e};");
    }

    fn emit_validate_body(
        &mut self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        cur: &str,
        end: &str,
        prechecked: bool,
    ) {
        let eof = self.st("ERR_EOF");
        let wire = self.st("ERR_WIRE");
        match expr {
            LensExpr::Scalar(sk) => {
                let w = sk.byte_len();
                if !prechecked {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {eof};");
                }
                if sk.is_finite_float() {
                    let rf = read_fn_name(&self.mod_snake, *sk);
                    let tv = self.fresh("fv");
                    let _ = writeln!(out, "{indent}{} {tv} = {rf}(_buf + {cur});", sk.c_type());
                    self.emit_val_pred_check(out, indent, expr, &tv, &wire);
                }
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::IntIn { scalar, .. }
            | LensExpr::IntExcept { scalar, .. }
            | LensExpr::AsEnum { scalar, .. }
            | LensExpr::AsBitflags { scalar, .. } => {
                let w = scalar.byte_len();
                let rf = read_fn_name(&self.mod_snake, *scalar);
                let tv = self.fresh("sv");
                if !prechecked {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {eof};");
                }
                let _ = writeln!(
                    out,
                    "{indent}{} {tv} = {rf}(_buf + {cur});",
                    scalar.c_type()
                );
                self.emit_val_pred_check(out, indent, expr, &tv, &wire);
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::ConstBytes(pat) => {
                let w = pat.len();
                if !prechecked && w > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {eof};");
                }
                self.emit_const_bytes_check(out, indent, pat, cur, &wire);
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::FixedBytes(n) | LensExpr::CStrPadded(n) => {
                if !prechecked && *n > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {n}u) return {eof};");
                }
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::PadBytes {
                count,
                fill,
                strict_fill,
            } => {
                if !prechecked && *count > 0 {
                    let _ = writeln!(out, "{indent}if ({end} - {cur} < {count}u) return {eof};");
                }
                if *strict_fill {
                    let iv = self.fresh("pi");
                    let _ = writeln!(
                        out,
                        "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) if (_buf[{cur} + {iv}] != 0x{fill:02x}u) return {wire};"
                    );
                }
                let _ = writeln!(out, "{indent}{cur} += {count}u;");
            }
            LensExpr::AlignPad {
                align,
                fill,
                strict_fill,
            } => {
                let pv = self.fresh("pad");
                let m = align - 1;
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {pv} = ({align}u - ({cur} & {m}u)) & {m}u;"
                );
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {pv}) return {eof};");
                if *strict_fill {
                    let iv = self.fresh("pi");
                    let _ = writeln!(
                        out,
                        "{indent}for (uint32_t {iv} = 0u; {iv} < {pv}; ++{iv}) if (_buf[{cur} + {iv}] != 0x{fill:02x}u) return {wire};"
                    );
                }
                let _ = writeln!(out, "{indent}{cur} += {pv};");
            }
            LensExpr::WireOffset => {}
            LensExpr::Quotient { sub, .. } => {
                self.emit_validate_body(out, indent, sub, cur, end, prechecked);
            }
            LensExpr::Ref(name) => {
                let suffix = if prechecked && self.fixed_wire_len(&LensExpr::Ref(name.clone())).is_some() {
                    "validate_uchk_impl"
                } else {
                    "validate_impl"
                };
                let fn_nm = format!("{}_{}_{suffix}", self.mod_snake, to_snake(name));
                let ok_st = self.st("OK");
                let sv = self.fresh("st");
                let _ = writeln!(
                    out,
                    "{indent}{st} {sv} = {fn_nm}(_buf, {end}, &{cur});",
                    st = self.status_ty
                );
                let _ = writeln!(out, "{indent}if ({sv} != {ok_st}) return {sv};");
            }
            LensExpr::Seq(fields) => {
                let mut hoisted_k = 0usize;
                if !prechecked {
                    let mut prefix_bytes = 0u64;
                    let mut k = 0usize;
                    for f in fields {
                        if let Some(fw) = self.fixed_wire_len(&f.lens) {
                            prefix_bytes += fw;
                            k += 1;
                        } else {
                            break;
                        }
                    }
                    if k >= 2 && prefix_bytes > 0 {
                        let _ = writeln!(
                            out,
                            "{indent}if ({end} - {cur} < {prefix_bytes}u) return {eof};"
                        );
                        hoisted_k = k;
                    }
                }
                for (fi, f) in fields.iter().enumerate() {
                    let f_pre = prechecked || fi < hoisted_k;
                    self.emit_validate_body(out, indent, &f.lens, cur, end, f_pre);
                }
            }
            LensExpr::Array { count, elem } => {
                let elem_fixed = self.fixed_wire_len(elem);
                let mut elem_pre = prechecked && elem_fixed.is_some();
                if !prechecked && *count > 0 {
                    if let Some(ew) = elem_fixed {
                        if ew > 0 {
                            let tot = (*count as u64) * ew;
                            let _ = writeln!(out, "{indent}if ({end} - {cur} < {tot}u) return {eof};");
                        }
                        elem_pre = true;
                    }
                }
                if *count <= 8 && is_unrollable_elem(elem) {
                    for _ in 0..*count {
                        self.emit_validate_body(out, indent, elem, cur, end, elem_pre);
                    }
                } else {
                    let iv = self.fresh("ai");
                    let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) {{");
                    let inner_ind = format!("{indent}    ");
                    self.emit_validate_body(out, &inner_ind, elem, cur, end, elem_pre);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            LensExpr::DepSlice { len_codec, max_len } => {
                let hw = len_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("sl_len");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {hw}u) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {lv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                self.emit_len_codec_check(out, indent, *len_codec, &lv, &wire);
                let _ = writeln!(out, "{indent}if ({lv} > {max_len}u) return {wire};");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {lv}) return {eof};");
                let _ = writeln!(out, "{indent}{cur} += {lv};");
            }
            LensExpr::DepArray {
                cnt_codec,
                max_count,
                elem,
            } => {
                let hw = cnt_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, cnt_codec.scalar);
                let cv = self.fresh("cnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {hw}u) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {cv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                self.emit_len_codec_check(out, indent, *cnt_codec, &cv, &wire);
                let _ = writeln!(out, "{indent}if ({cv} > {max_count}u) return {wire};");
                let elem_pre = if let Some(ew) = self.fixed_wire_len(elem) {
                    if ew > 0 {
                        let _ = writeln!(
                            out,
                            "{indent}if ((uint64_t)({end} - {cur}) < (uint64_t){cv} * {ew}ull) return {eof};"
                        );
                    }
                    true
                } else {
                    false
                };
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                self.emit_validate_body(out, &inner_ind, elem, cur, end, elem_pre);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::RepeatUntilEnd { max_count, elem } => {
                let cv = self.fresh("rcnt");
                let _ = writeln!(out, "{indent}uint32_t {cv} = 0u;");
                let _ = writeln!(out, "{indent}while ({cur} < {end}) {{");
                let inner_ind = format!("{indent}    ");
                let _ = writeln!(out, "{inner_ind}if ({cv} >= {max_count}u) return {wire};");
                self.emit_validate_body(out, &inner_ind, elem, cur, end, false);
                let _ = writeln!(out, "{inner_ind}{cv}++;");
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::LengthPrefixed { len_codec, sub } => {
                let hw = len_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("lp_len");
                let sub_end = self.fresh("lp_end");
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {hw}u) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {lv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                self.emit_len_codec_check(out, indent, *len_codec, &lv, &wire);
                let _ = writeln!(out, "{indent}if ({end} - {cur} < {lv}) return {eof};");
                let _ = writeln!(out, "{indent}uint32_t {sub_end} = {cur} + {lv};");
                self.emit_validate_body(out, indent, sub, cur, &sub_end, false);
                let _ = writeln!(out, "{indent}if ({cur} != {sub_end}) return {wire};");
            }
            LensExpr::Alt(branches) => {
                if let Some((w, keys)) = self.alt_switch_keys(branches) {
                    if !prechecked {
                        let _ = writeln!(out, "{indent}if ({end} - {cur} < {w}u) return {wire};");
                    }
                    let sw_key = self.fresh("sw");
                    self.emit_switch_key_read(out, indent, &sw_key, w, cur);
                    let _ = writeln!(out, "{indent}switch ({sw_key}) {{");
                    for (b, key) in branches.iter().zip(keys) {
                        let _ = writeln!(out, "{indent}case 0x{key:x}u: {{");
                        let inner_ind = format!("{indent}    ");
                        self.emit_validate_body(out, &inner_ind, &b.lens, cur, end, false);
                        let _ = writeln!(out, "{inner_ind}break;\n{indent}}}");
                    }
                    let _ = writeln!(out, "{indent}default: return {wire};\n{indent}}}");
                } else {
                    let ok_st = self.st("OK");
                    let matched = self.fresh("alt_vok");
                    let _ = writeln!(out, "{indent}bool {matched} = false;");
                    for b in branches {
                        let fn_nm = self.fresh(&format!("{}_val_br", self.mod_snake));
                        let mut body = String::new();
                        self.emit_validate_body(&mut body, "    ", &b.lens, "_cur", "_end", false);
                        let _ = writeln!(
                            self.fns_out,
                            "static inline {st} {fn_nm}(const uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{body}    *_cur_io = _cur;
    return {ok_st};
}}\n",
                            st = self.status_ty
                        );
                        let try_cur = self.fresh("tcur");
                        let bst = self.fresh("bst");
                        let _ = writeln!(out, "{indent}if (!{matched}) {{");
                        let _ = writeln!(out, "{indent}    uint32_t {try_cur} = {cur};");
                        let _ = writeln!(
                            out,
                            "{indent}    {st} {bst} = {fn_nm}(_buf, {end}, &{try_cur});",
                            st = self.status_ty
                        );
                        let _ = writeln!(out, "{indent}    if ({bst} == {ok_st}) {{");
                        let _ = writeln!(out, "{indent}        {cur} = {try_cur};");
                        let _ = writeln!(out, "{indent}        {matched} = true;");
                        let _ = writeln!(out, "{indent}    }}");
                        let _ = writeln!(out, "{indent}}}");
                    }
                    let _ = writeln!(out, "{indent}if (!{matched}) return {wire};");
                }
            }
        }
    }

    fn emit_canon_pass2_body(
        &mut self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        cur: &str,
        end: &str,
    ) {
        match expr {
            LensExpr::Scalar(sk)
            | LensExpr::IntIn { scalar: sk, .. }
            | LensExpr::IntExcept { scalar: sk, .. }
            | LensExpr::AsEnum { scalar: sk, .. }
            | LensExpr::AsBitflags { scalar: sk, .. } => {
                let _ = writeln!(out, "{indent}{cur} += {}u;", sk.byte_len());
            }
            LensExpr::ConstBytes(pat) => {
                let _ = writeln!(out, "{indent}{cur} += {}u;", pat.len());
            }
            LensExpr::FixedBytes(n) => {
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::CStrPadded(n) => {
                let nul_p = self.fresh("nul");
                let keep = self.fresh("keep");
                let _ = writeln!(
                    out,
                    "{indent}const void *{nul_p} = memchr(_buf + {cur}, 0, {n}u);"
                );
                let _ = writeln!(out, "{indent}if ({nul_p} != NULL) {{");
                let _ = writeln!(
                    out,
                    "{indent}    uint32_t {keep} = (uint32_t)((const uint8_t *){nul_p} - (_buf + {cur}));"
                );
                let _ = writeln!(
                    out,
                    "{indent}    memset(_buf + {cur} + {keep}, 0, (size_t)({n}u - {keep}));"
                );
                let _ = writeln!(out, "{indent}}}");
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::PadBytes { count, fill, .. } => {
                let _ = writeln!(out, "{indent}memset(_buf + {cur}, 0x{fill:02x}, {count}u);");
                let _ = writeln!(out, "{indent}{cur} += {count}u;");
            }
            LensExpr::AlignPad { align, fill, .. } => {
                let pv = self.fresh("pad");
                let m = align - 1;
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {pv} = ({align}u - ({cur} & {m}u)) & {m}u;"
                );
                let _ = writeln!(
                    out,
                    "{indent}if ({pv} > 0u) memset(_buf + {cur}, 0x{fill:02x}, {pv});"
                );
                let _ = writeln!(out, "{indent}{cur} += {pv};");
            }
            LensExpr::WireOffset => {}
            LensExpr::Quotient { default_bytes, .. } => {
                let w = default_bytes.len();
                let cname = self.fresh("qdef");
                let _ = writeln!(
                    out,
                    "{indent}static const uint8_t {cname}[{w}] = {{ {} }};",
                    bytes_hex_initializer(default_bytes)
                );
                let _ = writeln!(out, "{indent}memcpy(_buf + {cur}, {cname}, {w}u);");
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::Ref(name) => {
                let fn_nm = format!("{}_{}_canon2_impl", self.mod_snake, to_snake(name));
                let _ = writeln!(out, "{indent}{fn_nm}(_buf, {end}, &{cur});");
            }
            LensExpr::Seq(fields) => {
                for f in fields {
                    self.emit_canon_pass2_body(out, indent, &f.lens, cur, end);
                }
            }
            LensExpr::Array { count, elem } => {
                let iv = self.fresh("ai");
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                self.emit_canon_pass2_body(out, &inner_ind, elem, cur, end);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::RepeatUntilEnd { elem, .. } => {
                let _ = writeln!(out, "{indent}while ({cur} < {end}) {{");
                let inner_ind = format!("{indent}    ");
                self.emit_canon_pass2_body(out, &inner_ind, elem, cur, end);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::DepSlice { len_codec, .. } => {
                let hw = len_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("sl_len");
                let _ = writeln!(out, "{indent}uint32_t {lv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u + {lv};");
            }
            LensExpr::DepArray {
                cnt_codec, elem, ..
            } => {
                let hw = cnt_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, cnt_codec.scalar);
                let cv = self.fresh("cnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}uint32_t {cv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                self.emit_canon_pass2_body(out, &inner_ind, elem, cur, end);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::RepeatUntilEnd { elem, .. } => {
                let _ = writeln!(out, "{indent}while ({cur} < {end}) {{");
                let inner_ind = format!("{indent}    ");
                self.emit_canon_pass2_body(out, &inner_ind, elem, cur, end);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::LengthPrefixed { len_codec, sub } => {
                let hw = len_codec.header_bytes();
                let rf = read_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("lp_len");
                let sub_end = self.fresh("lp_end");
                let _ = writeln!(out, "{indent}uint32_t {lv} = (uint32_t){rf}(_buf + {cur});");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                let _ = writeln!(out, "{indent}uint32_t {sub_end} = {cur} + {lv};");
                let _ = writeln!(out, "{indent}(void){sub_end};");
                self.emit_canon_pass2_body(out, indent, sub, cur, &sub_end);
            }
            LensExpr::Alt(branches) => {
                if let Some((w, keys)) = self.alt_switch_keys(branches) {
                    let sw_key = self.fresh("sw");
                    self.emit_switch_key_read(out, indent, &sw_key, w, cur);
                    let _ = writeln!(out, "{indent}switch ({sw_key}) {{");
                    for (b, key) in branches.iter().zip(keys) {
                        let _ = writeln!(out, "{indent}case 0x{key:x}u: {{");
                        let inner_ind = format!("{indent}    ");
                        self.emit_canon_pass2_body(out, &inner_ind, &b.lens, cur, end);
                        let _ = writeln!(out, "{inner_ind}break;\n{indent}}}");
                    }
                    let _ = writeln!(out, "{indent}default: break;\n{indent}}}");
                } else {
                    let ok_st = self.st("OK");
                    let matched = self.fresh("alt_cok");
                    let _ = writeln!(out, "{indent}bool {matched} = false;");
                    for b in branches {
                        let vfn = self.fresh(&format!("{}_val_c2br", self.mod_snake));
                        let mut vbody = String::new();
                        self.emit_validate_body(&mut vbody, "    ", &b.lens, "_cur", "_end", false);
                        let _ = writeln!(
                            self.fns_out,
                            "static inline {st} {vfn}(const uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{vbody}    *_cur_io = _cur;
    return {ok_st};
}}\n",
                            st = self.status_ty
                        );
                        let try_cur = self.fresh("tcur");
                        let _ = writeln!(out, "{indent}if (!{matched}) {{");
                        let _ = writeln!(out, "{indent}    uint32_t {try_cur} = {cur};");
                        let _ = writeln!(
                            out,
                            "{indent}    if ({vfn}(_buf, {end}, &{try_cur}) == {ok_st}) {{"
                        );
                        let inner_ind = format!("{indent}        ");
                        self.emit_canon_pass2_body(&mut *out, &inner_ind, &b.lens, cur, end);
                        let _ = writeln!(out, "{indent}        {matched} = true;");
                        let _ = writeln!(out, "{indent}    }}");
                        let _ = writeln!(out, "{indent}}}");
                    }
                }
            }
        }
    }

    fn emit_measure_body(
        &mut self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        src: &str,
        cur: &str,
    ) {
        let inv = self.st("ERR_INVALID_VAL");
        let err_null = self.st("ERR_NULL");
        match expr {
            LensExpr::Scalar(sk) => {
                self.emit_val_pred_check(out, indent, expr, src, &inv);
                let _ = writeln!(out, "{indent}{cur} += {}u;", sk.byte_len());
            }
            LensExpr::IntIn { scalar, .. }
            | LensExpr::IntExcept { scalar, .. }
            | LensExpr::AsEnum { scalar, .. }
            | LensExpr::AsBitflags { scalar, .. } => {
                self.emit_val_pred_check(out, indent, expr, src, &inv);
                let _ = writeln!(out, "{indent}{cur} += {}u;", scalar.byte_len());
            }
            LensExpr::ConstBytes(pat) => {
                let _ = writeln!(out, "{indent}{cur} += {}u;", pat.len());
            }
            LensExpr::FixedBytes(n) => {
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::CStrPadded(n) => {
                let _ = writeln!(out, "{indent}if (({src}).len > {n}u) return {inv};");
                let _ = writeln!(
                    out,
                    "{indent}if (({src}).len > 0u && memchr(({src}).bytes, 0, (size_t)({src}).len) != NULL) return {inv};"
                );
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::PadBytes { count, .. } => {
                let _ = writeln!(out, "{indent}{cur} += {count}u;");
            }
            LensExpr::AlignPad { align, .. } => {
                let m = align - 1;
                let _ = writeln!(
                    out,
                    "{indent}{cur} += ({align}u - ({cur} & {m}u)) & {m}u;"
                );
            }
            LensExpr::WireOffset => {}
            LensExpr::Quotient { default_bytes, .. } => {
                let _ = writeln!(out, "{indent}{cur} += {}u;", default_bytes.len());
            }
            LensExpr::Ref(name) => {
                let fn_nm = format!("{}_{}_measure_impl", self.mod_snake, to_snake(name));
                let ok_st = self.st("OK");
                let sv = self.fresh("mst");
                if self.named_is_unit[name] {
                    let _ = writeln!(
                        out,
                        "{indent}{st} {sv} = {fn_nm}(NULL, &{cur});",
                        st = self.status_ty
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{indent}{st} {sv} = {fn_nm}(&({src}), &{cur});",
                        st = self.status_ty
                    );
                }
                let _ = writeln!(out, "{indent}if ({sv} != {ok_st}) return {sv};");
            }
            LensExpr::Seq(fields) => {
                for f in fields {
                    let fm = self.ctx.expr_metrics(&f.lens).unwrap();
                    if fm.is_unit {
                        self.emit_measure_body(out, indent, &f.lens, "_unused", cur);
                    } else {
                        let fs = format!("({src}).{}", c_member_ident(&f.name));
                        self.emit_measure_body(out, indent, &f.lens, &fs, cur);
                    }
                }
            }
            LensExpr::Array { count, elem } => {
                let em = self.ctx.expr_metrics(elem).unwrap();
                if *count <= 8 && is_unrollable_elem(elem) {
                    for idx in 0..*count {
                        let es = if em.is_unit {
                            "_unused".to_string()
                        } else {
                            format!("({src})[{idx}]")
                        };
                        self.emit_measure_body(out, indent, elem, &es, cur);
                    }
                } else {
                    let iv = self.fresh("ai");
                    let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) {{");
                    let inner_ind = format!("{indent}    ");
                    let es = if em.is_unit {
                        "_unused".to_string()
                    } else if matches!(**elem, LensExpr::FixedBytes(_)) {
                        format!("({src})[{iv}].bytes")
                    } else {
                        format!("({src})[{iv}]")
                    };
                    self.emit_measure_body(out, &inner_ind, elem, &es, cur);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            LensExpr::DepSlice { len_codec, max_len } => {
                let lv = self.fresh("slen");
                let _ = writeln!(out, "{indent}uint32_t {lv} = ({src}).len;");
                self.emit_len_codec_check(out, indent, *len_codec, &lv, &inv);
                let _ = writeln!(out, "{indent}if ({lv} > {max_len}u) return {inv};");
                let _ = writeln!(
                    out,
                    "{indent}if ({lv} > 0u && ({src}).ptr == NULL) return {err_null};"
                );
                let _ = writeln!(out, "{indent}{cur} += {}u + {lv};", len_codec.header_bytes());
            }
            LensExpr::DepArray {
                cnt_codec,
                max_count,
                elem,
            } => {
                let cv = self.fresh("dcnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}uint32_t {cv} = ({src}).count;");
                self.emit_len_codec_check(out, indent, *cnt_codec, &cv, &inv);
                let _ = writeln!(out, "{indent}if ({cv} > {max_count}u) return {inv};");
                let _ = writeln!(out, "{indent}{cur} += {}u;", cnt_codec.header_bytes());
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                let es = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    format!("({src}).items[{iv}].bytes")
                } else {
                    format!("({src}).items[{iv}]")
                };
                self.emit_measure_body(out, &inner_ind, elem, &es, cur);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::RepeatUntilEnd { max_count, elem } => {
                let cv = self.fresh("rcnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}uint32_t {cv} = ({src}).count;");
                let _ = writeln!(out, "{indent}if ({cv} > {max_count}u) return {inv};");
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                let es = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    format!("({src}).items[{iv}].bytes")
                } else {
                    format!("({src}).items[{iv}]")
                };
                self.emit_measure_body(out, &inner_ind, elem, &es, cur);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::LengthPrefixed { len_codec, sub } => {
                let hw = len_codec.header_bytes();
                let start_v = self.fresh("lp_start");
                let sub_len = self.fresh("lp_len");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                let _ = writeln!(out, "{indent}uint32_t {start_v} = {cur};");
                self.emit_measure_body(out, indent, sub, src, cur);
                let _ = writeln!(out, "{indent}uint32_t {sub_len} = {cur} - {start_v};");
                let mut conds = Vec::new();
                if len_codec.lo > 0 {
                    conds.push(format!("({sub_len}) < {}u", len_codec.lo));
                }
                if len_codec.hi < u32::MAX {
                    conds.push(format!("({sub_len}) > {}u", len_codec.hi));
                }
                if conds.is_empty() {
                    let _ = writeln!(out, "{indent}(void){sub_len};");
                } else {
                    let _ = writeln!(out, "{indent}if ({}) return {inv};", conds.join(" || "));
                }
            }
            LensExpr::Alt(branches) => {
                let _ = writeln!(out, "{indent}switch ((int)({src}).tag) {{");
                for (i, b) in branches.iter().enumerate() {
                    let bm = self.ctx.expr_metrics(&b.lens).unwrap();
                    let _ = writeln!(out, "{indent}case {i}: {{");
                    let inner_ind = format!("{indent}    ");
                    let bs = if bm.is_unit {
                        "_unused".to_string()
                    } else {
                        format!("({src}).as.{}", c_member_ident(&to_snake(&b.name)))
                    };
                    self.emit_measure_body(out, &inner_ind, &b.lens, &bs, cur);
                    let _ = writeln!(out, "{indent}    break;\n{indent}}}");
                }
                let _ = writeln!(out, "{indent}default: return {inv};\n{indent}}}");
            }
        }
    }

    fn emit_write_body(
        &mut self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        src: &str,
        cur: &str,
        mark_offsets: bool,
    ) {
        match expr {
            LensExpr::Scalar(sk)
            | LensExpr::IntIn { scalar: sk, .. }
            | LensExpr::IntExcept { scalar: sk, .. }
            | LensExpr::AsEnum { scalar: sk, .. }
            | LensExpr::AsBitflags { scalar: sk, .. } => {
                let wf = write_fn_name(&self.mod_snake, *sk);
                let _ = writeln!(out, "{indent}{wf}(_out + {cur}, {src});");
                let _ = writeln!(out, "{indent}{cur} += {}u;", sk.byte_len());
            }
            LensExpr::ConstBytes(pat) => {
                let w = pat.len();
                self.emit_const_bytes_write(out, indent, pat, cur);
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::FixedBytes(n) => {
                let _ = writeln!(out, "{indent}memcpy(_out + {cur}, {src}, {n}u);");
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::CStrPadded(n) => {
                let lv = self.fresh("cslen");
                let _ = writeln!(out, "{indent}uint32_t {lv} = ({src}).len;");
                let _ = writeln!(
                    out,
                    "{indent}if ({lv} > 0u) memcpy(_out + {cur}, ({src}).bytes, (size_t){lv});"
                );
                let _ = writeln!(
                    out,
                    "{indent}if ({lv} < {n}u) memset(_out + {cur} + {lv}, 0, (size_t)({n}u - {lv}));"
                );
                let _ = writeln!(out, "{indent}{cur} += {n}u;");
            }
            LensExpr::PadBytes { count, fill, .. } => {
                let _ = writeln!(out, "{indent}memset(_out + {cur}, 0x{fill:02x}, {count}u);");
                let _ = writeln!(out, "{indent}{cur} += {count}u;");
            }
            LensExpr::AlignPad { align, fill, .. } => {
                let pv = self.fresh("pad");
                let m = align - 1;
                let _ = writeln!(
                    out,
                    "{indent}uint32_t {pv} = ({align}u - ({cur} & {m}u)) & {m}u;"
                );
                let _ = writeln!(
                    out,
                    "{indent}if ({pv} > 0u) memset(_out + {cur}, 0x{fill:02x}, {pv});"
                );
                let _ = writeln!(out, "{indent}{cur} += {pv};");
            }
            LensExpr::WireOffset => {
                if mark_offsets {
                    let _ = writeln!(out, "{indent}({src}) = {cur};");
                }
            }
            LensExpr::Quotient { default_bytes, .. } => {
                let w = default_bytes.len();
                let cname = self.fresh("qdef");
                let _ = writeln!(
                    out,
                    "{indent}static const uint8_t {cname}[{w}] = {{ {} }};",
                    bytes_hex_initializer(default_bytes)
                );
                let _ = writeln!(out, "{indent}memcpy(_out + {cur}, {cname}, {w}u);");
                let _ = writeln!(out, "{indent}{cur} += {w}u;");
            }
            LensExpr::Ref(name) => {
                if self.named_is_unit[name] {
                    let fn_nm = format!("{}_{}_write_impl", self.mod_snake, to_snake(name));
                    let _ = writeln!(out, "{indent}{fn_nm}(NULL, _out, &{cur});");
                } else {
                    let suffix = if mark_offsets && self.named_has_wire_offset[name] {
                        "write_marked_impl"
                    } else {
                        "write_impl"
                    };
                    let fn_nm = format!("{}_{}_{suffix}", self.mod_snake, to_snake(name));
                    let _ = writeln!(out, "{indent}{fn_nm}(&({src}), _out, &{cur});");
                }
            }
            LensExpr::Seq(fields) => {
                for f in fields {
                    let fm = self.ctx.expr_metrics(&f.lens).unwrap();
                    if fm.is_unit {
                        self.emit_write_body(out, indent, &f.lens, "_unused", cur, mark_offsets);
                    } else {
                        let fs = format!("({src}).{}", c_member_ident(&f.name));
                        self.emit_write_body(out, indent, &f.lens, &fs, cur, mark_offsets);
                    }
                }
            }
            LensExpr::Array { count, elem } => {
                let em = self.ctx.expr_metrics(elem).unwrap();
                if *count <= 8 && is_unrollable_elem(elem) {
                    for idx in 0..*count {
                        let es = if em.is_unit {
                            "_unused".to_string()
                        } else {
                            format!("({src})[{idx}]")
                        };
                        self.emit_write_body(out, indent, elem, &es, cur, mark_offsets);
                    }
                } else {
                    let iv = self.fresh("ai");
                    let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) {{");
                    let inner_ind = format!("{indent}    ");
                    let es = if em.is_unit {
                        "_unused".to_string()
                    } else if matches!(**elem, LensExpr::FixedBytes(_)) {
                        format!("({src})[{iv}].bytes")
                    } else {
                        format!("({src})[{iv}]")
                    };
                    self.emit_write_body(out, &inner_ind, elem, &es, cur, mark_offsets);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            LensExpr::DepSlice { len_codec, .. } => {
                let wf = write_fn_name(&self.mod_snake, len_codec.scalar);
                let lv = self.fresh("slen");
                let _ = writeln!(out, "{indent}uint32_t {lv} = ({src}).len;");
                let _ = writeln!(
                    out,
                    "{indent}{wf}(_out + {cur}, ({}){lv});",
                    len_codec.scalar.c_type()
                );
                let _ = writeln!(out, "{indent}{cur} += {}u;", len_codec.header_bytes());
                let _ = writeln!(
                    out,
                    "{indent}if ({lv} > 0u) memmove(_out + {cur}, ({src}).ptr, (size_t){lv});"
                );
                let _ = writeln!(out, "{indent}{cur} += {lv};");
            }
            LensExpr::DepArray {
                cnt_codec, elem, ..
            } => {
                let wf = write_fn_name(&self.mod_snake, cnt_codec.scalar);
                let cv = self.fresh("dcnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}uint32_t {cv} = ({src}).count;");
                let _ = writeln!(
                    out,
                    "{indent}{wf}(_out + {cur}, ({}){cv});",
                    cnt_codec.scalar.c_type()
                );
                let _ = writeln!(out, "{indent}{cur} += {}u;", cnt_codec.header_bytes());
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                let es = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    format!("({src}).items[{iv}].bytes")
                } else {
                    format!("({src}).items[{iv}]")
                };
                self.emit_write_body(out, &inner_ind, elem, &es, cur, mark_offsets);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::RepeatUntilEnd { elem, .. } => {
                let cv = self.fresh("rcnt");
                let iv = self.fresh("i");
                let _ = writeln!(out, "{indent}uint32_t {cv} = ({src}).count;");
                let _ = writeln!(out, "{indent}for (uint32_t {iv} = 0u; {iv} < {cv}; ++{iv}) {{");
                let inner_ind = format!("{indent}    ");
                let es = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    format!("({src}).items[{iv}].bytes")
                } else {
                    format!("({src}).items[{iv}]")
                };
                self.emit_write_body(out, &inner_ind, elem, &es, cur, mark_offsets);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::LengthPrefixed { len_codec, sub } => {
                let hw = len_codec.header_bytes();
                let wf = write_fn_name(&self.mod_snake, len_codec.scalar);
                let hdr_pos = self.fresh("lp_hdr");
                let body_pos = self.fresh("lp_body");
                let _ = writeln!(out, "{indent}uint32_t {hdr_pos} = {cur};");
                let _ = writeln!(out, "{indent}{cur} += {hw}u;");
                let _ = writeln!(out, "{indent}uint32_t {body_pos} = {cur};");
                self.emit_write_body(out, indent, sub, src, cur, mark_offsets);
                let _ = writeln!(
                    out,
                    "{indent}{wf}(_out + {hdr_pos}, ({})({cur} - {body_pos}));",
                    len_codec.scalar.c_type()
                );
            }
            LensExpr::Alt(branches) => {
                let _ = writeln!(out, "{indent}switch ((int)({src}).tag) {{");
                for (i, b) in branches.iter().enumerate() {
                    let bm = self.ctx.expr_metrics(&b.lens).unwrap();
                    let _ = writeln!(out, "{indent}case {i}: {{");
                    let inner_ind = format!("{indent}    ");
                    let bs = if bm.is_unit {
                        "_unused".to_string()
                    } else {
                        format!("({src}).as.{}", c_member_ident(&to_snake(&b.name)))
                    };
                    self.emit_write_body(out, &inner_ind, &b.lens, &bs, cur, mark_offsets);
                    let _ = writeln!(out, "{indent}    break;\n{indent}}}");
                }
                let _ = writeln!(out, "{indent}default: break;\n{indent}}}");
            }
        }
    }

    fn emit_eq_body(
        &mut self,
        out: &mut String,
        indent: &str,
        expr: &LensExpr,
        a: &str,
        b: &str,
    ) {
        match expr {
            LensExpr::Scalar(sk) if sk.is_float() => {
                let w = sk.byte_len();
                let _ = writeln!(
                    out,
                    "{indent}if (memcmp(&({a}), &({b}), {w}u) != 0) return false;"
                );
            }
            LensExpr::Scalar(_)
            | LensExpr::IntIn { .. }
            | LensExpr::IntExcept { .. }
            | LensExpr::AsEnum { .. }
            | LensExpr::AsBitflags { .. } => {
                let _ = writeln!(out, "{indent}if (({a}) != ({b})) return false;");
            }
            LensExpr::ConstBytes(_)
            | LensExpr::PadBytes { .. }
            | LensExpr::AlignPad { .. }
            | LensExpr::WireOffset
            | LensExpr::Quotient { .. } => {}
            LensExpr::FixedBytes(n) => {
                let _ = writeln!(out, "{indent}if (memcmp({a}, {b}, {n}u) != 0) return false;");
            }
            LensExpr::CStrPadded(_) => {
                let _ = writeln!(out, "{indent}if (({a}).len != ({b}).len) return false;");
                let _ = writeln!(
                    out,
                    "{indent}if (({a}).len > 0u && memcmp(({a}).bytes, ({b}).bytes, (size_t)({a}).len) != 0) return false;"
                );
            }
            LensExpr::DepSlice { .. } => {
                let _ = writeln!(
                    out,
                    "{indent}if (!{}_lens_slice_eq({a}, {b})) return false;",
                    self.mod_snake
                );
            }
            LensExpr::Ref(name) => {
                if !self.named_is_unit[name] {
                    let fn_nm = format!("{}_{}_eq", self.mod_snake, to_snake(name));
                    let _ = writeln!(out, "{indent}if (!{fn_nm}(&({a}), &({b}))) return false;");
                }
            }
            LensExpr::Seq(fields) => {
                for f in fields {
                    let fm = self.ctx.expr_metrics(&f.lens).unwrap();
                    if !fm.is_unit {
                        let fnm = c_member_ident(&f.name);
                        let fa = format!("({a}).{fnm}");
                        let fb = format!("({b}).{fnm}");
                        self.emit_eq_body(out, indent, &f.lens, &fa, &fb);
                    }
                }
            }
            LensExpr::Array { count, elem } => {
                let em = self.ctx.expr_metrics(elem).unwrap();
                if !em.is_unit {
                    let iv = self.fresh("ei");
                    let _ = writeln!(
                        out,
                        "{indent}for (uint32_t {iv} = 0u; {iv} < {count}u; ++{iv}) {{"
                    );
                    let inner_ind = format!("{indent}    ");
                    let (ea, eb) = if matches!(**elem, LensExpr::FixedBytes(_)) {
                        (format!("({a})[{iv}].bytes"), format!("({b})[{iv}].bytes"))
                    } else {
                        (format!("({a})[{iv}]"), format!("({b})[{iv}]"))
                    };
                    self.emit_eq_body(out, &inner_ind, elem, &ea, &eb);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            LensExpr::DepArray { elem, .. } | LensExpr::RepeatUntilEnd { elem, .. } => {
                let iv = self.fresh("ei");
                let _ = writeln!(
                    out,
                    "{indent}if (({a}).count != ({b}).count) return false;"
                );
                let _ = writeln!(
                    out,
                    "{indent}for (uint32_t {iv} = 0u; {iv} < ({a}).count; ++{iv}) {{"
                );
                let inner_ind = format!("{indent}    ");
                let (ea, eb) = if matches!(**elem, LensExpr::FixedBytes(_)) {
                    (
                        format!("({a}).items[{iv}].bytes"),
                        format!("({b}).items[{iv}].bytes"),
                    )
                } else {
                    (format!("({a}).items[{iv}]"), format!("({b}).items[{iv}]"))
                };
                self.emit_eq_body(out, &inner_ind, elem, &ea, &eb);
                let _ = writeln!(out, "{indent}}}");
            }
            LensExpr::LengthPrefixed { sub, .. } => {
                self.emit_eq_body(out, indent, sub, a, b);
            }
            LensExpr::Alt(branches) => {
                let _ = writeln!(out, "{indent}if (({a}).tag != ({b}).tag) return false;");
                let _ = writeln!(out, "{indent}switch ((int)({a}).tag) {{");
                for (i, br) in branches.iter().enumerate() {
                    let bm = self.ctx.expr_metrics(&br.lens).unwrap();
                    let _ = writeln!(out, "{indent}case {i}: {{");
                    if !bm.is_unit {
                        let inner_ind = format!("{indent}    ");
                        let m = c_member_ident(&to_snake(&br.name));
                        let ba = format!("({a}).as.{m}");
                        let bb = format!("({b}).as.{m}");
                        self.emit_eq_body(out, &inner_ind, &br.lens, &ba, &bb);
                    }
                    let _ = writeln!(out, "{indent}    break;\n{indent}}}");
                }
                let _ = writeln!(out, "{indent}default: return false;\n{indent}}}");
            }
        }
    }

    fn emit_lens(&mut self, lens_name: &str) {
        let expr = self.ctx.find_lens(lens_name).expr.clone();
        let sn = to_snake(lens_name);
        let (c_ty, arr_opt, is_unit) = self.declare_type(&expr, lens_name, true);
        let eff_ty = if let Some(n) = arr_opt {
            let wrap = self.scoped_type_name(lens_name);
            let _ = writeln!(
                self.types_out,
                "typedef struct {wrap} {{\n    {c_ty} value[{n}];\n}} {wrap};\n"
            );
            wrap
        } else if !is_unit && !self.named_or_struct_is_top(&expr) {
            let wrap = self.scoped_type_name(lens_name);
            let _ = writeln!(
                self.types_out,
                "typedef struct {wrap} {{\n    {c_ty} value;\n}} {wrap};\n"
            );
            wrap
        } else {
            c_ty.clone()
        };
        let is_wrapped = eff_ty != c_ty;
        let has_markers = !is_unit && self.expr_has_wire_offset(&expr);
        self.named_c_type.insert(lens_name.to_string(), eff_ty.clone());
        self.named_is_unit.insert(lens_name.to_string(), is_unit);
        self.named_has_wire_offset.insert(lens_name.to_string(), has_markers);

        let st = self.status_ty.clone();
        let ok_st = self.st("OK");
        let err_eof = self.st("ERR_EOF");
        let err_null = self.st("ERR_NULL");
        let err_tr = self.st("ERR_TRAILING");
        let err_ng = self.st("ERR_NEED_GROW");
        let p = self.mod_snake.clone();
        let fixed_opt = self.fixed_wire_len(&expr);

        if let Some(fw) = fixed_opt {
            let mut vbody = String::new();
            self.emit_validate_body(&mut vbody, "    ", &expr, "_cur", "_end", true);
            let chk = if fw > 0 {
                format!("    if (_end - *_cur_io < {fw}u) return {err_eof};\n")
            } else {
                String::new()
            };
            let _ = writeln!(
                self.fns_out,
                "static inline {st} {p}_{sn}_validate_uchk_impl(const uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{vbody}    *_cur_io = _cur;
    return {ok_st};
}}

static inline {st} {p}_{sn}_validate_impl(const uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
{chk}    return {p}_{sn}_validate_uchk_impl(_buf, _end, _cur_io);
}}\n"
            );
        } else {
            let mut vbody = String::new();
            self.emit_validate_body(&mut vbody, "    ", &expr, "_cur", "_end", false);
            let _ = writeln!(
                self.fns_out,
                "static inline {st} {p}_{sn}_validate_impl(const uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{vbody}    *_cur_io = _cur;
    return {ok_st};
}}\n"
            );
        }

        let mut c2body = String::new();
        self.emit_canon_pass2_body(&mut c2body, "    ", &expr, "_cur", "_end");
        let _ = writeln!(
            self.fns_out,
            "static inline void {p}_{sn}_canon2_impl(uint8_t *_buf, uint32_t _end, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{c2body}    *_cur_io = _cur;
}}\n"
        );

        let p_dst = if is_unit {
            "_unused"
        } else if is_wrapped {
            "_out->value"
        } else {
            "*_out"
        };
        if let Some(fw) = fixed_opt {
            let mut pbody = String::new();
            if is_unit {
                let _ = writeln!(pbody, "    (void)_out;");
            }
            self.emit_parse_body(&mut pbody, "    ", &expr, lens_name, p_dst, "_cur", "_end", true);
            let chk = if fw > 0 {
                format!("    if (_end - *_cur_io < {fw}u) return {err_eof};\n")
            } else {
                String::new()
            };
            let _ = writeln!(
                self.fns_out,
                "static inline {st} {p}_{sn}_parse_uchk_impl(const uint8_t *_buf, uint32_t _end, {eff_ty} *_out, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{pbody}    *_cur_io = _cur;
    return {ok_st};
}}

static inline {st} {p}_{sn}_parse_impl(const uint8_t *_buf, uint32_t _end, {eff_ty} *_out, uint32_t *_cur_io) {{
{chk}    return {p}_{sn}_parse_uchk_impl(_buf, _end, _out, _cur_io);
}}\n"
            );
        } else {
            let mut pbody = String::new();
            if is_unit {
                let _ = writeln!(pbody, "    (void)_out;");
            }
            self.emit_parse_body(&mut pbody, "    ", &expr, lens_name, p_dst, "_cur", "_end", false);
            let _ = writeln!(
                self.fns_out,
                "static inline {st} {p}_{sn}_parse_impl(const uint8_t *_buf, uint32_t _end, {eff_ty} *_out, uint32_t *_cur_io) {{
    (void)_buf; (void)_end;
    uint32_t _cur = *_cur_io;
{pbody}    *_cur_io = _cur;
    return {ok_st};
}}\n"
            );
        }

        let mut mbody = String::new();
        let m_src = if is_unit {
            "_unused"
        } else if is_wrapped {
            "_val->value"
        } else {
            "*_val"
        };
        let _ = writeln!(mbody, "    (void)_val;");
        self.emit_measure_body(&mut mbody, "    ", &expr, m_src, "_cur");
        let _ = writeln!(
            self.fns_out,
            "static inline {st} {p}_{sn}_measure_impl(const {eff_ty} *_val, uint32_t *_cur_io) {{
    uint32_t _cur = *_cur_io;
{mbody}    *_cur_io = _cur;
    return {ok_st};
}}\n"
        );

        let mut wbody = String::new();
        let _ = writeln!(wbody, "    (void)_val;");
        self.emit_write_body(&mut wbody, "    ", &expr, m_src, "_cur", false);
        let _ = writeln!(
            self.fns_out,
            "static inline void {p}_{sn}_write_impl(const {eff_ty} *_val, uint8_t *_out, uint32_t *_cur_io) {{
    (void)_out;
    uint32_t _cur = *_cur_io;
{wbody}    *_cur_io = _cur;
}}\n"
        );

        if has_markers {
            let mut wmbody = String::new();
            let _ = writeln!(wmbody, "    (void)_val;");
            self.emit_write_body(&mut wmbody, "    ", &expr, m_src, "_cur", true);
            let _ = writeln!(
                self.fns_out,
                "static inline void {p}_{sn}_write_marked_impl({eff_ty} *_val, uint8_t *_out, uint32_t *_cur_io) {{
    (void)_out;
    uint32_t _cur = *_cur_io;
{wmbody}    *_cur_io = _cur;
}}\n"
            );
        }

        let _ = writeln!(
            self.fns_out,
            "static inline {st} {p}_{sn}_parse_prefix(const uint8_t *buf, uint32_t buf_len, {eff_ty} *out_val, uint32_t *out_consumed) {{
    if (out_val == NULL || out_consumed == NULL) return {err_null};
    memset(out_val, 0, sizeof(*out_val));
    *out_consumed = 0u;
    if (buf_len > 0u && buf == NULL) return {err_null};
    uint32_t _cur = 0u;
    {st} _st = {p}_{sn}_parse_impl(buf, buf_len, out_val, &_cur);
    if (_st != {ok_st}) {{
        memset(out_val, 0, sizeof(*out_val));
        return _st;
    }}
    *out_consumed = _cur;
    return {ok_st};
}}

static inline {st} {p}_{sn}_parse_exact(const uint8_t *buf, uint32_t buf_len, {eff_ty} *out_val) {{
    uint32_t _consumed = 0u;
    {st} _st = {p}_{sn}_parse_prefix(buf, buf_len, out_val, &_consumed);
    if (_st != {ok_st}) return _st;
    if (_consumed != buf_len) {{
        memset(out_val, 0, sizeof(*out_val));
        return {err_tr};
    }}
    return {ok_st};
}}

static inline {st} {p}_{sn}_measure(const {eff_ty} *val, uint32_t *out_bytes) {{
    if (val == NULL || out_bytes == NULL) return {err_null};
    *out_bytes = 0u;
    uint32_t _cur = 0u;
    {st} _st = {p}_{sn}_measure_impl(val, &_cur);
    if (_st != {ok_st}) return _st;
    *out_bytes = _cur;
    return {ok_st};
}}

static inline {st} {p}_{sn}_emit(const {eff_ty} *val, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_written, uint32_t *out_needed) {{
    if (out_written != NULL) *out_written = 0u;
    if (out_needed != NULL) *out_needed = 0u;
    if (val == NULL) return {err_null};
    uint32_t _needed = 0u;
    {st} _mst = {p}_{sn}_measure(val, &_needed);
    if (_mst != {ok_st}) return _mst;
    if (out_needed != NULL) *out_needed = _needed;
    if (out_cap < _needed || (_needed > 0u && out_buf == NULL)) return {err_ng};
    if (_needed > 0u) {{
        uint32_t _cur = 0u;
        {p}_{sn}_write_impl(val, out_buf, &_cur);
        if (out_written != NULL) *out_written = _cur;
    }}
    return {ok_st};
}}

static inline {st} {p}_{sn}_canon_in_place(uint8_t *buf, uint32_t buf_len, uint32_t *out_consumed) {{
    if (out_consumed != NULL) *out_consumed = 0u;
    if (buf_len > 0u && buf == NULL) return {err_null};
    uint32_t _cur = 0u;
    {st} _vst = {p}_{sn}_validate_impl(buf, buf_len, &_cur);
    if (_vst != {ok_st}) return _vst;
    uint32_t _c2 = 0u;
    if (_cur > 0u) {p}_{sn}_canon2_impl(buf, _cur, &_c2);
    if (out_consumed != NULL) *out_consumed = _cur;
    return {ok_st};
}}

static inline {st} {p}_{sn}_canon_exact_in_place(uint8_t *buf, uint32_t buf_len) {{
    if (buf_len > 0u && buf == NULL) return {err_null};
    uint32_t _cur = 0u;
    {st} _vst = {p}_{sn}_validate_impl(buf, buf_len, &_cur);
    if (_vst != {ok_st}) return _vst;
    if (_cur != buf_len) return {err_tr};
    uint32_t _c2 = 0u;
    if (_cur > 0u) {p}_{sn}_canon2_impl(buf, _cur, &_c2);
    return {ok_st};
}}

static inline {st} {p}_{sn}_canon(const uint8_t *in_buf, uint32_t in_len, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_consumed, uint32_t *out_written, uint32_t *out_needed) {{
    if (out_consumed != NULL) *out_consumed = 0u;
    if (out_written != NULL) *out_written = 0u;
    if (out_needed != NULL) *out_needed = 0u;
    if (in_len > 0u && in_buf == NULL) return {err_null};
    uint32_t _cur = 0u;
    {st} _vst = {p}_{sn}_validate_impl(in_buf, in_len, &_cur);
    if (_vst != {ok_st}) return _vst;
    if (out_consumed != NULL) *out_consumed = _cur;
    if (out_needed != NULL) *out_needed = _cur;
    if (out_cap < _cur || (_cur > 0u && out_buf == NULL)) return {err_ng};
    if (_cur > 0u) {{
        if (out_buf != in_buf) memmove(out_buf, in_buf, (size_t)_cur);
        uint32_t _c2 = 0u;
        {p}_{sn}_canon2_impl(out_buf, _cur, &_c2);
    }}
    if (out_written != NULL) *out_written = _cur;
    return {ok_st};
}}\n"
        );

        let mut ebody = String::new();
        let _ = writeln!(ebody, "    (void)a; (void)b;");
        if !is_unit {
            let (ea, eb) = if is_wrapped {
                ("a->value", "b->value")
            } else {
                ("*a", "*b")
            };
            self.emit_eq_body(&mut ebody, "    ", &expr, ea, eb);
        }
        let _ = writeln!(
            self.fns_out,
            "static inline bool {p}_{sn}_eq(const {eff_ty} *a, const {eff_ty} *b) {{
    if (a == NULL || b == NULL) return false;
{ebody}    return true;
}}

static inline bool {p}_{sn}_try_parse(const uint8_t *buf, uint32_t buf_len, {eff_ty} *out_val, uint32_t *out_consumed) {{
    return {p}_{sn}_parse_prefix(buf, buf_len, out_val, out_consumed) == {ok_st};
}}
static inline bool {p}_{sn}_try_parse_exact(const uint8_t *buf, uint32_t buf_len, {eff_ty} *out_val) {{
    return {p}_{sn}_parse_exact(buf, buf_len, out_val) == {ok_st};
}}
static inline bool {p}_{sn}_try_emit(const {eff_ty} *val, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_written, uint32_t *out_needed) {{
    return {p}_{sn}_emit(val, out_buf, out_cap, out_written, out_needed) == {ok_st};
}}
static inline bool {p}_{sn}_try_canon(const uint8_t *in_buf, uint32_t in_len, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_consumed, uint32_t *out_written, uint32_t *out_needed) {{
    return {p}_{sn}_canon(in_buf, in_len, out_buf, out_cap, out_consumed, out_written, out_needed) == {ok_st};
}}\n"
        );
        if has_markers {
            let _ = writeln!(
                self.fns_out,
                "static inline {st} {p}_{sn}_emit_marked({eff_ty} *val, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_written, uint32_t *out_needed) {{
    if (out_written != NULL) *out_written = 0u;
    if (out_needed != NULL) *out_needed = 0u;
    if (val == NULL) return {err_null};
    uint32_t _needed = 0u;
    {st} _mst = {p}_{sn}_measure(val, &_needed);
    if (_mst != {ok_st}) return _mst;
    if (out_needed != NULL) *out_needed = _needed;
    if (out_cap < _needed || (_needed > 0u && out_buf == NULL)) return {err_ng};
    uint32_t _cur = 0u;
    {p}_{sn}_write_marked_impl(val, out_buf, &_cur);
    if (out_written != NULL) *out_written = _cur;
    return {ok_st};
}}
static inline bool {p}_{sn}_try_emit_marked({eff_ty} *val, uint8_t *out_buf, uint32_t out_cap, uint32_t *out_written, uint32_t *out_needed) {{
    return {p}_{sn}_emit_marked(val, out_buf, out_cap, out_written, out_needed) == {ok_st};
}}\n"
            );
        }
    }

    fn named_or_struct_is_top(&self, expr: &LensExpr) -> bool {
        matches!(
            expr,
            LensExpr::Seq(_)
                | LensExpr::Alt(_)
                | LensExpr::DepArray { .. }
                | LensExpr::RepeatUntilEnd { .. }
                | LensExpr::Array { .. }
                | LensExpr::FixedBytes(_)
                | LensExpr::CStrPadded(_)
                | LensExpr::Ref(_)
                | LensExpr::LengthPrefixed { .. }
        )
    }

    fn finish(self) -> String {
        let g = format!("ERMINEA_LENS_{}_H", self.mod_upper);
        let mut out = String::with_capacity(self.types_out.len() + self.fns_out.len() + 128);
        out.push_str(&self.types_out);
        out.push_str(&self.fns_out);
        let _ = writeln!(out, "#ifdef __cplusplus\n}}\n#endif\n\n#endif /* {g} */");
        out
    }
}

pub fn emit_lens_c11_header(checked: &CheckedLensModule) -> String {
    let mut cg = Codegen::new(checked);
    cg.emit_prelude();
    let order = checked.topo_order.clone();
    for name in order {
        cg.emit_lens(&name);
    }
    cg.finish()
}
