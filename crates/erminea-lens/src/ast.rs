//! AST and pure S-expression parser for experimental `.lens.ermn` bounded quotient lenses.

use erminea_spec::{parse_sexp_single, Sexp};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensModule {
    pub name: String,
    pub enums: Vec<LensEnumDef>,
    pub bitflags: Vec<LensBitflagsDef>,
    pub lenses: Vec<LensDef>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UIntRepr {
    U8,
    U16,
    U32,
    U64,
}

impl UIntRepr {
    pub fn bit_width(self) -> u32 {
        match self {
            Self::U8 => 8,
            Self::U16 => 16,
            Self::U32 => 32,
            Self::U64 => 64,
        }
    }

    pub fn byte_len(self) -> u64 {
        (self.bit_width() / 8) as u64
    }

    pub fn max_val(self) -> u64 {
        match self {
            Self::U8 => u8::MAX as u64,
            Self::U16 => u16::MAX as u64,
            Self::U32 => u32::MAX as u64,
            Self::U64 => u64::MAX,
        }
    }

    pub fn c_type(self) -> &'static str {
        match self {
            Self::U8 => "uint8_t",
            Self::U16 => "uint16_t",
            Self::U32 => "uint32_t",
            Self::U64 => "uint64_t",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensEnumDef {
    pub name: String,
    pub repr: UIntRepr,
    pub variants: Vec<(String, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensBitflagsDef {
    pub name: String,
    pub repr: UIntRepr,
    pub flags: Vec<(String, u64)>,
    pub all_mask: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarKind {
    U8,
    I8,
    U16(Endian),
    I16(Endian),
    U32(Endian),
    I32(Endian),
    U64(Endian),
    I64(Endian),
    F32 { endian: Endian, finite_only: bool },
    F64 { endian: Endian, finite_only: bool },
}

impl ScalarKind {
    pub fn byte_len(self) -> u64 {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16(_) | Self::I16(_) => 2,
            Self::U32(_) | Self::I32(_) | Self::F32 { .. } => 4,
            Self::U64(_) | Self::I64(_) | Self::F64 { .. } => 8,
        }
    }

    pub fn bit_width(self) -> u32 {
        (self.byte_len() * 8) as u32
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 { .. } | Self::F64 { .. })
    }

    pub fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16(_) | Self::I32(_) | Self::I64(_))
    }

    pub fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16(_) | Self::U32(_) | Self::U64(_))
    }

    pub fn uint_repr(self) -> Option<UIntRepr> {
        match self {
            Self::U8 => Some(UIntRepr::U8),
            Self::U16(_) => Some(UIntRepr::U16),
            Self::U32(_) => Some(UIntRepr::U32),
            Self::U64(_) => Some(UIntRepr::U64),
            _ => None,
        }
    }

    pub fn endian(self) -> Endian {
        match self {
            Self::U8 | Self::I8 => Endian::Little,
            Self::U16(e)
            | Self::I16(e)
            | Self::U32(e)
            | Self::I32(e)
            | Self::U64(e)
            | Self::I64(e)
            | Self::F32 { endian: e, .. }
            | Self::F64 { endian: e, .. } => e,
        }
    }

    pub fn int_bounds(self) -> Option<(i128, i128)> {
        match self {
            Self::U8 => Some((0, u8::MAX as i128)),
            Self::I8 => Some((i8::MIN as i128, i8::MAX as i128)),
            Self::U16(_) => Some((0, u16::MAX as i128)),
            Self::I16(_) => Some((i16::MIN as i128, i16::MAX as i128)),
            Self::U32(_) => Some((0, u32::MAX as i128)),
            Self::I32(_) => Some((i32::MIN as i128, i32::MAX as i128)),
            Self::U64(_) => Some((0, u64::MAX as i128)),
            Self::I64(_) => Some((i64::MIN as i128, i64::MAX as i128)),
            Self::F32 { .. } | Self::F64 { .. } => None,
        }
    }

    pub fn c_type(self) -> &'static str {
        match self {
            Self::U8 => "uint8_t",
            Self::I8 => "int8_t",
            Self::U16(_) => "uint16_t",
            Self::I16(_) => "int16_t",
            Self::U32(_) => "uint32_t",
            Self::I32(_) => "int32_t",
            Self::U64(_) => "uint64_t",
            Self::I64(_) => "int64_t",
            Self::F32 { .. } => "float",
            Self::F64 { .. } => "double",
        }
    }

    pub fn c_size_align(self) -> (u64, u64) {
        let w = self.byte_len();
        (w, w)
    }

    pub fn is_finite_float(self) -> bool {
        matches!(
            self,
            Self::F32 {
                finite_only: true,
                ..
            } | Self::F64 {
                finite_only: true,
                ..
            }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LengthCodec {
    pub scalar: ScalarKind,
    pub lo: u32,
    pub hi: u32,
}

impl LengthCodec {
    pub fn header_bytes(self) -> u64 {
        self.scalar.byte_len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqField {
    pub name: String,
    pub lens: LensExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AltBranch {
    pub name: String,
    pub lens: LensExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LensExpr {
    Scalar(ScalarKind),
    IntIn {
        scalar: ScalarKind,
        lo: i128,
        hi: i128,
    },
    IntExcept {
        scalar: ScalarKind,
        excluded: Vec<i128>,
    },
    AsEnum {
        enum_name: String,
        scalar: ScalarKind,
    },
    AsBitflags {
        flags_name: String,
        scalar: ScalarKind,
    },
    ConstBytes(Vec<u8>),
    FixedBytes(u32),
    CStrPadded(u32),
    Array {
        count: u32,
        elem: Box<LensExpr>,
    },
    PadBytes {
        count: u32,
        fill: u8,
        strict_fill: bool,
    },
    Quotient {
        sub: Box<LensExpr>,
        default_bytes: Vec<u8>,
    },
    AlignPad {
        align: u8,
        fill: u8,
        strict_fill: bool,
    },
    WireOffset,
    Ref(String),
    Seq(Vec<SeqField>),
    DepSlice {
        len_codec: LengthCodec,
        max_len: u32,
    },
    DepArray {
        cnt_codec: LengthCodec,
        max_count: u32,
        elem: Box<LensExpr>,
    },
    RepeatUntilEnd {
        max_count: u32,
        elem: Box<LensExpr>,
    },
    LengthPrefixed {
        len_codec: LengthCodec,
        sub: Box<LensExpr>,
    },
    Alt(Vec<AltBranch>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensDef {
    pub name: String,
    pub expr: LensExpr,
}

pub fn load_lens_module_from_path(path: &Path) -> Result<LensModule, String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed reading lens file `{}`: {e}", path.display()))?;
    parse_lens_module(&src).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_lens_module(src: &str) -> Result<LensModule, String> {
    reject_curly_blocks(src)?;
    let root = parse_sexp_single(src)?;
    let items = root.as_list()?;
    if items.len() < 3 {
        return Err(root.err("expected `(lens_module <name> <decl>...)`"));
    }
    if items[0].as_atom()? != "lens_module" {
        return Err(items[0].err("expected top-level `(lens_module <name> ...)`"));
    }
    let name = parse_ident(&items[1], "lens_module name")?;
    let mut enums = Vec::new();
    let mut bitflags = Vec::new();
    let mut lenses = Vec::new();
    let mut seen_types = std::collections::BTreeSet::new();

    for decl in &items[2..] {
        let ds = decl.as_list()?;
        let Some(head) = ds.first() else {
            return Err(decl.err("empty top-level declaration in `(lens_module ...)`"));
        };
        match head.as_atom()? {
            "enum" => {
                let ed = parse_enum_decl(decl, ds)?;
                if !seen_types.insert(ed.name.clone()) {
                    return Err(decl.err(format!("duplicate declaration `{}`", ed.name)));
                }
                enums.push(ed);
            }
            "bitflags" => {
                let bf = parse_bitflags_decl(decl, ds)?;
                if !seen_types.insert(bf.name.clone()) {
                    return Err(decl.err(format!("duplicate declaration `{}`", bf.name)));
                }
                bitflags.push(bf);
            }
            "lens" => {
                let ld = parse_lens_decl(decl, ds)?;
                if !seen_types.insert(ld.name.clone()) {
                    return Err(decl.err(format!("duplicate declaration `{}`", ld.name)));
                }
                lenses.push(ld);
            }
            other => {
                return Err(head.err(format!(
                    "unknown top-level declaration `{other}` (expected `enum`, `bitflags`, or `lens`)"
                )));
            }
        }
    }

    if lenses.is_empty() {
        return Err(root.err("`(lens_module ...)` must declare at least one `(lens ...)`"));
    }

    Ok(LensModule {
        name,
        enums,
        bitflags,
        lenses,
    })
}

fn reject_curly_blocks(src: &str) -> Result<(), String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut in_comment = false;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_comment {
            if b == b'\n' {
                in_comment = false;
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 2;
                }
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }
        match b {
            b';' => in_comment = true,
            b'"' => in_str = true,
            b'{' | b'}' => {
                return Err(format!(
                    "{line}:{col}: `.lens.ermn` uses pure S-expressions; `{}` blocks are forbidden",
                    b as char
                ));
            }
            b'\n' => {
                line += 1;
                col = 1;
                i += 1;
                continue;
            }
            _ => {}
        }
        col += 1;
        i += 1;
    }
    Ok(())
}

pub(crate) fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_ident(node: &Sexp, what: &str) -> Result<String, String> {
    let s = node.as_atom()?;
    if !is_ident(s) {
        return Err(node.err(format!("invalid {what} `{s}` (expected ASCII identifier)")));
    }
    Ok(s.to_string())
}

fn parse_u64_lit(node: &Sexp, what: &str) -> Result<u64, String> {
    let s = node.as_atom()?;
    let v = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2)
    } else {
        s.parse::<u64>()
    };
    v.map_err(|_| node.err(format!("invalid unsigned integer literal `{s}` for {what}")))
}

fn parse_i128_lit(node: &Sexp, what: &str) -> Result<i128, String> {
    let s = node.as_atom()?;
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else {
        (false, s)
    };
    let mag = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16)
    } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        u128::from_str_radix(bin, 2)
    } else {
        body.parse::<u128>()
    }
    .map_err(|_| node.err(format!("invalid integer literal `{s}` for {what}")))?;
    if neg {
        if mag == (i128::MAX as u128) + 1 {
            Ok(i128::MIN)
        } else if mag <= i128::MAX as u128 {
            Ok(-(mag as i128))
        } else {
            Err(node.err(format!("integer literal `{s}` out of range for {what}")))
        }
    } else if mag <= i128::MAX as u128 {
        Ok(mag as i128)
    } else {
        Err(node.err(format!("integer literal `{s}` out of range for {what}")))
    }
}

fn parse_uint_repr(node: &Sexp) -> Result<UIntRepr, String> {
    match node.as_atom()? {
        "u8" => Ok(UIntRepr::U8),
        "u16" => Ok(UIntRepr::U16),
        "u32" => Ok(UIntRepr::U32),
        "u64" => Ok(UIntRepr::U64),
        other => Err(node.err(format!(
            "expected unsigned repr type `u8|u16|u32|u64`, got `{other}`"
        ))),
    }
}

fn parse_scalar_atom(s: &str) -> Option<ScalarKind> {
    match s {
        "u8" => Some(ScalarKind::U8),
        "i8" => Some(ScalarKind::I8),
        "u16_le" => Some(ScalarKind::U16(Endian::Little)),
        "u16_be" => Some(ScalarKind::U16(Endian::Big)),
        "i16_le" => Some(ScalarKind::I16(Endian::Little)),
        "i16_be" => Some(ScalarKind::I16(Endian::Big)),
        "u32_le" => Some(ScalarKind::U32(Endian::Little)),
        "u32_be" => Some(ScalarKind::U32(Endian::Big)),
        "i32_le" => Some(ScalarKind::I32(Endian::Little)),
        "i32_be" => Some(ScalarKind::I32(Endian::Big)),
        "u64_le" => Some(ScalarKind::U64(Endian::Little)),
        "u64_be" => Some(ScalarKind::U64(Endian::Big)),
        "i64_le" => Some(ScalarKind::I64(Endian::Little)),
        "i64_be" => Some(ScalarKind::I64(Endian::Big)),
        "f32_le" => Some(ScalarKind::F32 {
            endian: Endian::Little,
            finite_only: false,
        }),
        "f32_be" => Some(ScalarKind::F32 {
            endian: Endian::Big,
            finite_only: false,
        }),
        "f32_le_finite" => Some(ScalarKind::F32 {
            endian: Endian::Little,
            finite_only: true,
        }),
        "f32_be_finite" => Some(ScalarKind::F32 {
            endian: Endian::Big,
            finite_only: true,
        }),
        "f64_le" => Some(ScalarKind::F64 {
            endian: Endian::Little,
            finite_only: false,
        }),
        "f64_be" => Some(ScalarKind::F64 {
            endian: Endian::Big,
            finite_only: false,
        }),
        "f64_le_finite" => Some(ScalarKind::F64 {
            endian: Endian::Little,
            finite_only: true,
        }),
        "f64_be_finite" => Some(ScalarKind::F64 {
            endian: Endian::Big,
            finite_only: true,
        }),
        _ => None,
    }
}

fn parse_hex_bytes(node: &Sexp, what: &str) -> Result<Vec<u8>, String> {
    let raw = node.as_atom()?;
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch == ' ' || ch == '_' || ch == ':' {
            continue;
        }
        cleaned.push(ch);
    }
    if cleaned.is_empty() {
        return Err(node.err(format!("{what} must not be empty")));
    }
    if cleaned.len() % 2 != 0 {
        return Err(node.err(format!("{what} hex string must have even length")));
    }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    let bs = cleaned.as_bytes();
    for i in (0..bs.len()).step_by(2) {
        let pair = std::str::from_utf8(&bs[i..i + 2]).unwrap();
        let val = u8::from_str_radix(pair, 16)
            .map_err(|_| node.err(format!("invalid hex byte `{pair}` in {what}")))?;
        out.push(val);
    }
    Ok(out)
}

fn parse_bool_lit(node: &Sexp) -> Result<bool, String> {
    match node.as_atom()? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(node.err(format!("expected `true` or `false`, got `{other}`"))),
    }
}

fn parse_enum_decl(node: &Sexp, items: &[Sexp]) -> Result<LensEnumDef, String> {
    if items.len() < 4 {
        return Err(node.err("expected `(enum <Name> <u8|u16|u32|u64> (<VAR> <val>)+)`"));
    }
    let name = parse_ident(&items[1], "enum name")?;
    let repr = parse_uint_repr(&items[2])?;
    let max_v = repr.max_val();
    let mut variants = Vec::new();
    let mut seen_names = std::collections::BTreeSet::new();
    let mut seen_vals = std::collections::BTreeSet::new();
    for vnode in &items[3..] {
        let vl = vnode.as_list()?;
        if vl.len() != 2 {
            return Err(vnode.err("expected `(<VARIANT> <unsigned_int>)`"));
        }
        let vname = parse_ident(&vl[0], "enum variant")?;
        let val = parse_u64_lit(&vl[1], "enum discriminant")?;
        if val > max_v {
            return Err(vl[1].err(format!(
                "enum discriminant `{val}` exceeds `{}` max `{max_v}`",
                repr.c_type()
            )));
        }
        if !seen_names.insert(vname.clone()) {
            return Err(vl[0].err(format!("duplicate enum variant `{vname}`")));
        }
        if !seen_vals.insert(val) {
            return Err(vl[1].err(format!("duplicate enum discriminant `{val}`")));
        }
        variants.push((vname, val));
    }
    Ok(LensEnumDef {
        name,
        repr,
        variants,
    })
}

fn parse_bitflags_decl(node: &Sexp, items: &[Sexp]) -> Result<LensBitflagsDef, String> {
    if items.len() < 4 {
        return Err(node.err("expected `(bitflags <Name> <u8|u16|u32|u64> (<FLAG> <mask>)+)`"));
    }
    let name = parse_ident(&items[1], "bitflags name")?;
    let repr = parse_uint_repr(&items[2])?;
    let max_v = repr.max_val();
    let mut flags = Vec::new();
    let mut seen_names = std::collections::BTreeSet::new();
    let mut all_mask = 0u64;
    for fnode in &items[3..] {
        let fl = fnode.as_list()?;
        if fl.len() != 2 {
            return Err(fnode.err("expected `(<FLAG> <mask>)`"));
        }
        let fname = parse_ident(&fl[0], "bitflag name")?;
        let mask = parse_u64_lit(&fl[1], "bitflag mask")?;
        if mask == 0 || mask > max_v {
            return Err(fl[1].err(format!(
                "bitflag mask `{mask}` must be in 1..={max_v} for `{}`",
                repr.c_type()
            )));
        }
        if !seen_names.insert(fname.clone()) {
            return Err(fl[0].err(format!("duplicate bitflag `{fname}`")));
        }
        all_mask |= mask;
        flags.push((fname, mask));
    }
    Ok(LensBitflagsDef {
        name,
        repr,
        flags,
        all_mask,
    })
}

fn parse_lens_decl(node: &Sexp, items: &[Sexp]) -> Result<LensDef, String> {
    if items.len() != 3 {
        return Err(node.err("expected `(lens <Name> <lens_expr>)`"));
    }
    let name = parse_ident(&items[1], "lens name")?;
    let expr = parse_lens_expr(&items[2])?;
    Ok(LensDef { name, expr })
}

fn parse_length_codec(node: &Sexp) -> Result<LengthCodec, String> {
    match parse_lens_expr(node)? {
        LensExpr::Scalar(s) if s.is_unsigned_int() && s.bit_width() <= 32 => Ok(LengthCodec {
            scalar: s,
            lo: 0,
            hi: s.uint_repr().unwrap().max_val() as u32,
        }),
        LensExpr::IntIn { scalar, lo, hi } if scalar.is_unsigned_int() && scalar.bit_width() <= 32 => {
            Ok(LengthCodec {
                scalar,
                lo: lo as u32,
                hi: hi as u32,
            })
        }
        _ => Err(node.err(
            "length/count codec must be an unsigned integer scalar or interval of width <= 32 (`u8`, `u16_le/be`, `u32_le/be`)",
        )),
    }
}

fn parse_int_in_bounds(node: &Sexp, scalar: ScalarKind, lo_n: &Sexp, hi_n: &Sexp) -> Result<LensExpr, String> {
    let Some((ty_min, ty_max)) = scalar.int_bounds() else {
        return Err(node.err("`(int_in ...)` requires an integer scalar type"));
    };
    let lo = parse_i128_lit(lo_n, "interval lo")?;
    let hi = parse_i128_lit(hi_n, "interval hi")?;
    if lo < ty_min || hi > ty_max {
        return Err(node.err(format!(
            "interval [{lo}, {hi}] exceeds scalar bounds [{ty_min}, {ty_max}]"
        )));
    }
    if lo > hi {
        return Err(node.err(format!("interval lo ({lo}) must be <= hi ({hi})")));
    }
    Ok(LensExpr::IntIn { scalar, lo, hi })
}

fn parse_int_except(node: &Sexp, scalar: ScalarKind, vals_n: &Sexp) -> Result<LensExpr, String> {
    let Some((ty_min, ty_max)) = scalar.int_bounds() else {
        return Err(node.err("`(int_except ...)` requires an integer scalar type"));
    };
    let items = vals_n.as_list()?;
    if items.is_empty() {
        return Err(vals_n.err("`(int_except ...)` excluded value list must not be empty"));
    }
    let mut excluded = Vec::with_capacity(items.len());
    for item in items {
        let v = parse_i128_lit(item, "excluded value")?;
        if v < ty_min || v > ty_max {
            return Err(item.err(format!(
                "excluded value {v} exceeds scalar bounds [{ty_min}, {ty_max}]"
            )));
        }
        excluded.push(v);
    }
    excluded.sort_unstable();
    excluded.dedup();
    Ok(LensExpr::IntExcept { scalar, excluded })
}

fn parse_const_int(head: &str, scalar: ScalarKind, val_n: &Sexp) -> Result<LensExpr, String> {
    let max_v = scalar.uint_repr().unwrap().max_val();
    let v = parse_u64_lit(val_n, head)?;
    if v > max_v {
        return Err(val_n.err(format!("`{head}` literal `{v}` exceeds max `{max_v}`")));
    }
    let bytes = match (scalar.byte_len(), scalar.endian()) {
        (1, _) => vec![v as u8],
        (2, Endian::Little) => (v as u16).to_le_bytes().to_vec(),
        (2, Endian::Big) => (v as u16).to_be_bytes().to_vec(),
        (4, Endian::Little) => (v as u32).to_le_bytes().to_vec(),
        (4, Endian::Big) => (v as u32).to_be_bytes().to_vec(),
        (8, Endian::Little) => v.to_le_bytes().to_vec(),
        (8, Endian::Big) => v.to_be_bytes().to_vec(),
        _ => unreachable!(),
    };
    Ok(LensExpr::ConstBytes(bytes))
}

fn parse_lens_expr(node: &Sexp) -> Result<LensExpr, String> {
    if let Ok(atom) = node.as_atom() {
        if let Some(sk) = parse_scalar_atom(atom) {
            return Ok(LensExpr::Scalar(sk));
        }
        if atom == "wire_offset" {
            return Ok(LensExpr::WireOffset);
        }
        if !is_ident(atom) {
            return Err(node.err(format!("unexpected lens atom `{atom}`")));
        }
        return Ok(LensExpr::Ref(atom.to_string()));
    }
    let items = node.as_list()?;
    let Some(head_n) = items.first() else {
        return Err(node.err("empty lens expression `()`"));
    };
    let head = head_n.as_atom()?;
    let rest = &items[1..];

    if let Some(sk) = match head {
        "u8_in" => Some(ScalarKind::U8),
        "i8_in" => Some(ScalarKind::I8),
        "u16_le_in" => Some(ScalarKind::U16(Endian::Little)),
        "u16_be_in" => Some(ScalarKind::U16(Endian::Big)),
        "i16_le_in" => Some(ScalarKind::I16(Endian::Little)),
        "i16_be_in" => Some(ScalarKind::I16(Endian::Big)),
        "u32_le_in" => Some(ScalarKind::U32(Endian::Little)),
        "u32_be_in" => Some(ScalarKind::U32(Endian::Big)),
        "i32_le_in" => Some(ScalarKind::I32(Endian::Little)),
        "i32_be_in" => Some(ScalarKind::I32(Endian::Big)),
        "u64_le_in" => Some(ScalarKind::U64(Endian::Little)),
        "u64_be_in" => Some(ScalarKind::U64(Endian::Big)),
        "i64_le_in" => Some(ScalarKind::I64(Endian::Little)),
        "i64_be_in" => Some(ScalarKind::I64(Endian::Big)),
        _ => None,
    } {
        if rest.len() != 2 {
            return Err(node.err(format!("expected `({head} <lo> <hi>)`")));
        }
        return parse_int_in_bounds(node, sk, &rest[0], &rest[1]);
    }

    if let Some(sk) = match head {
        "const_u8" => Some(ScalarKind::U8),
        "const_u16_le" => Some(ScalarKind::U16(Endian::Little)),
        "const_u16_be" => Some(ScalarKind::U16(Endian::Big)),
        "const_u32_le" => Some(ScalarKind::U32(Endian::Little)),
        "const_u32_be" => Some(ScalarKind::U32(Endian::Big)),
        "const_u64_le" => Some(ScalarKind::U64(Endian::Little)),
        "const_u64_be" => Some(ScalarKind::U64(Endian::Big)),
        _ => None,
    } {
        if rest.len() != 1 {
            return Err(node.err(format!("expected `({head} <lit>)`")));
        }
        return parse_const_int(head, sk, &rest[0]);
    }

    match head {
        "int_in" => {
            if rest.len() != 3 {
                return Err(node.err("expected `(int_in <int_scalar> <lo> <hi>)`"));
            }
            let sk = parse_scalar_atom(rest[0].as_atom()?)
                .ok_or_else(|| rest[0].err("expected integer scalar type in `(int_in ...)`"))?;
            parse_int_in_bounds(node, sk, &rest[1], &rest[2])
        }
        "u8_except" => {
            if rest.len() != 1 {
                return Err(node.err("expected `(u8_except (<v1> <v2> ...))`"));
            }
            parse_int_except(node, ScalarKind::U8, &rest[0])
        }
        "int_except" => {
            if rest.len() != 2 {
                return Err(node.err("expected `(int_except <int_scalar> (<v1> <v2> ...))`"));
            }
            let sk = parse_scalar_atom(rest[0].as_atom()?)
                .ok_or_else(|| rest[0].err("expected integer scalar type in `(int_except ...)`"))?;
            parse_int_except(node, sk, &rest[1])
        }
        "as_enum" => {
            if rest.len() != 2 {
                return Err(node.err("expected `(as_enum <EnumName> <unsigned_scalar>)`"));
            }
            let enum_name = parse_ident(&rest[0], "enum name")?;
            let scalar = parse_scalar_atom(rest[1].as_atom()?)
                .filter(|s| s.is_unsigned_int())
                .ok_or_else(|| {
                    rest[1].err("`(as_enum ...)` requires an unsigned integer wire scalar")
                })?;
            Ok(LensExpr::AsEnum { enum_name, scalar })
        }
        "as_bitflags" => {
            if rest.len() != 2 {
                return Err(node.err("expected `(as_bitflags <FlagsName> <unsigned_scalar>)`"));
            }
            let flags_name = parse_ident(&rest[0], "bitflags name")?;
            let scalar = parse_scalar_atom(rest[1].as_atom()?)
                .filter(|s| s.is_unsigned_int())
                .ok_or_else(|| {
                    rest[1].err("`(as_bitflags ...)` requires an unsigned integer wire scalar")
                })?;
            Ok(LensExpr::AsBitflags { flags_name, scalar })
        }
        "const_bytes" => {
            if rest.len() != 1 {
                return Err(node.err("expected `(const_bytes \"...\")`"));
            }
            let s = rest[0].as_atom()?;
            if s.is_empty() {
                return Err(rest[0].err("`(const_bytes ...)` must not be empty"));
            }
            Ok(LensExpr::ConstBytes(s.as_bytes().to_vec()))
        }
        "const_hex" | "bytes_hex" => {
            if rest.len() != 1 {
                return Err(node.err(format!("expected `({head} \"<hex>\")`")));
            }
            Ok(LensExpr::ConstBytes(parse_hex_bytes(&rest[0], head)?))
        }
        "bytes" => {
            if rest.len() != 1 {
                return Err(node.err("expected `(bytes <N>)`"));
            }
            let n = parse_u64_lit(&rest[0], "bytes length")?;
            if n == 0 || n > u32::MAX as u64 {
                return Err(rest[0].err("`(bytes N)` requires 1 <= N <= u32::MAX"));
            }
            Ok(LensExpr::FixedBytes(n as u32))
        }
        "cstr_padded" => {
            if rest.len() != 1 {
                return Err(node.err("expected `(cstr_padded <N>)`"));
            }
            let n = parse_u64_lit(&rest[0], "cstr_padded length")?;
            if n == 0 || n > 65_535 {
                return Err(rest[0].err("`(cstr_padded N)` requires 1 <= N <= 65535"));
            }
            Ok(LensExpr::CStrPadded(n as u32))
        }
        "array" => {
            if rest.len() != 2 {
                return Err(node.err("expected `(array <K> <elem_lens>)`"));
            }
            let k = parse_u64_lit(&rest[0], "array count")?;
            if k == 0 || k > 65_535 {
                return Err(rest[0].err("`(array K Elem)` requires 1 <= K <= 65535"));
            }
            Ok(LensExpr::Array {
                count: k as u32,
                elem: Box::new(parse_lens_expr(&rest[1])?),
            })
        }
        "pad_bytes" => {
            if rest.len() < 2 || rest.len() > 3 {
                return Err(
                    node.err("expected `(pad_bytes <N> (fill <u8>) [(strict_fill <bool>)])`"),
                );
            }
            let count = parse_u64_lit(&rest[0], "pad_bytes count")?;
            if count == 0 || count > 65_535 {
                return Err(rest[0].err("`(pad_bytes N ...)` requires 1 <= N <= 65535"));
            }
            let (fill, strict_fill) = parse_fill_and_strict(&rest[1..])?;
            Ok(LensExpr::PadBytes {
                count: count as u32,
                fill,
                strict_fill,
            })
        }
        "align_pad" => {
            if rest.len() < 2 || rest.len() > 3 {
                return Err(
                    node.err("expected `(align_pad <2|4|8> (fill <u8>) [(strict_fill <bool>)])`"),
                );
            }
            let align = parse_u64_lit(&rest[0], "align_pad alignment")?;
            if !matches!(align, 2 | 4 | 8) {
                return Err(rest[0].err("`(align_pad ...)` alignment must be 2, 4, or 8"));
            }
            let (fill, strict_fill) = parse_fill_and_strict(&rest[1..])?;
            Ok(LensExpr::AlignPad {
                align: align as u8,
                fill,
                strict_fill,
            })
        }
        "quotient" => {
            if rest.len() != 2 {
                return Err(
                    node.err("expected `(quotient <sub_lens> (default \"...\") | (default_hex \"...\"))`"),
                );
            }
            let sub = Box::new(parse_lens_expr(&rest[0])?);
            let dl = rest[1].as_list()?;
            if dl.len() != 2 {
                return Err(rest[1].err("expected `(default \"...\")` or `(default_hex \"...\")`"));
            }
            let default_bytes = match dl[0].as_atom()? {
                "default" => {
                    let s = dl[1].as_atom()?;
                    if s.is_empty() {
                        return Err(dl[1].err("`(default ...)` must not be empty"));
                    }
                    s.as_bytes().to_vec()
                }
                "default_hex" => parse_hex_bytes(&dl[1], "default_hex")?,
                other => {
                    return Err(dl[0].err(format!(
                        "expected `default` or `default_hex`, got `{other}`"
                    )));
                }
            };
            Ok(LensExpr::Quotient { sub, default_bytes })
        }
        "seq" => {
            if rest.is_empty() {
                return Err(node.err("`(seq ...)` requires at least one `(<field> <lens>)`"));
            }
            let mut fields = Vec::with_capacity(rest.len());
            let mut seen = std::collections::BTreeSet::new();
            for fnode in rest {
                let fl = fnode.as_list()?;
                if fl.len() != 2 {
                    return Err(fnode.err("expected `(<field_name> <lens>)` inside `(seq ...)`"));
                }
                let fname = parse_ident(&fl[0], "seq field name")?;
                if !seen.insert(fname.clone()) {
                    return Err(fl[0].err(format!("duplicate field `{fname}` in `(seq ...)`")));
                }
                let lens = parse_lens_expr(&fl[1])?;
                fields.push(SeqField { name: fname, lens });
            }
            Ok(LensExpr::Seq(fields))
        }
        "dep_slice" => {
            if rest.len() != 2 {
                return Err(node.err("expected `(dep_slice <len_lens> (max_len <N>))`"));
            }
            let len_codec = parse_length_codec(&rest[0])?;
            let ml = rest[1].as_list()?;
            if ml.len() != 2 || ml[0].as_atom()? != "max_len" {
                return Err(rest[1].err("expected `(max_len <N>)`"));
            }
            let max_len = parse_u64_lit(&ml[1], "max_len")?;
            if max_len > u32::MAX as u64 {
                return Err(ml[1].err("`max_len` must fit in u32"));
            }
            Ok(LensExpr::DepSlice {
                len_codec,
                max_len: max_len as u32,
            })
        }
        "dep_array" => {
            if rest.len() != 3 {
                return Err(
                    node.err("expected `(dep_array <cnt_lens> (max_count <K>) <elem_lens>)`"),
                );
            }
            let cnt_codec = parse_length_codec(&rest[0])?;
            let mc = rest[1].as_list()?;
            if mc.len() != 2 || mc[0].as_atom()? != "max_count" {
                return Err(rest[1].err("expected `(max_count <K>)`"));
            }
            let max_count = parse_u64_lit(&mc[1], "max_count")?;
            if max_count == 0 || max_count > 65_535 {
                return Err(mc[1].err("`(max_count K)` requires 1 <= K <= 65535"));
            }
            let elem = Box::new(parse_lens_expr(&rest[2])?);
            Ok(LensExpr::DepArray {
                cnt_codec,
                max_count: max_count as u32,
                elem,
            })
        }
        "repeat_until_end" => {
            if rest.len() != 2 {
                return Err(
                    node.err("expected `(repeat_until_end (max_count <K>) <elem_lens>)`"),
                );
            }
            let mc = rest[0].as_list()?;
            if mc.len() != 2 || mc[0].as_atom()? != "max_count" {
                return Err(rest[0].err("expected `(max_count <K>)`"));
            }
            let max_count = parse_u64_lit(&mc[1], "max_count")?;
            if max_count == 0 || max_count > 65_535 {
                return Err(mc[1].err("`(max_count K)` requires 1 <= K <= 65535"));
            }
            let elem = Box::new(parse_lens_expr(&rest[1])?);
            Ok(LensExpr::RepeatUntilEnd {
                max_count: max_count as u32,
                elem,
            })
        }
        "length_prefixed" => {
            if rest.len() != 2 {
                return Err(node.err("expected `(length_prefixed <len_lens> <sub_lens>)`"));
            }
            let len_codec = parse_length_codec(&rest[0])?;
            let sub = Box::new(parse_lens_expr(&rest[1])?);
            Ok(LensExpr::LengthPrefixed { len_codec, sub })
        }
        "alt" => {
            if rest.len() < 2 {
                return Err(node.err("`(alt ...)` requires at least two `(branch ...)` arms"));
            }
            let mut branches = Vec::with_capacity(rest.len());
            let mut seen = std::collections::BTreeSet::new();
            for bnode in rest {
                let bl = bnode.as_list()?;
                if bl.len() != 3 || bl[0].as_atom()? != "branch" {
                    return Err(bnode.err("expected `(branch <VariantName> <lens>)`"));
                }
                let bname = parse_ident(&bl[1], "alt branch name")?;
                if !seen.insert(bname.clone()) {
                    return Err(bl[1].err(format!("duplicate branch `{bname}` in `(alt ...)`")));
                }
                let lens = parse_lens_expr(&bl[2])?;
                branches.push(AltBranch { name: bname, lens });
            }
            Ok(LensExpr::Alt(branches))
        }
        "ascii_ws" => Err(head_n.err(
            "`ascii_ws` is intentionally excluded from bounded quotient lenses (variable-length whitespace breaks seq prefix-freeness and in-place canon); use fixed-length `pad_bytes`, `align_pad`, or `quotient`",
        )),
        other => Err(head_n.err(format!("unknown lens combinator `{other}`"))),
    }
}

fn parse_fill_and_strict(clauses: &[Sexp]) -> Result<(u8, bool), String> {
    let mut fill = None;
    let mut strict_fill = false;
    for c in clauses {
        let cl = c.as_list()?;
        if cl.len() != 2 {
            return Err(c.err("expected `(fill <u8>)` or `(strict_fill <bool>)`"));
        }
        match cl[0].as_atom()? {
            "fill" => {
                let v = parse_u64_lit(&cl[1], "fill byte")?;
                if v > 255 {
                    return Err(cl[1].err(format!("fill byte `{v}` must be 0..=255")));
                }
                fill = Some(v as u8);
            }
            "strict_fill" => {
                strict_fill = parse_bool_lit(&cl[1])?;
            }
            other => {
                return Err(cl[0].err(format!(
                    "expected `fill` or `strict_fill`, got `{other}`"
                )));
            }
        }
    }
    let fill = fill.ok_or_else(|| clauses[0].err("missing required `(fill <u8>)` clause"))?;
    Ok((fill, strict_fill))
}
