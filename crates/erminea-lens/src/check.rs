//! Static validation, DAG check, wire/struct size bounds, and reference wire recognizer.

use crate::ast::{
    Endian, LensBitflagsDef, LensDef, LensEnumDef, LensExpr, LensModule, ScalarKind,
};
use std::collections::BTreeMap;

pub const MAX_FRAME_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_VALUE_STRUCT_BYTES: u64 = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LensMetrics {
    pub min_wire_bytes: u64,
    pub max_wire_bytes: u64,
    pub has_align_pad: bool,
    pub is_unit: bool,
    pub consumes_to_end: bool,
    pub c_size: u64,
    pub c_align: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensSummary {
    pub enums: usize,
    pub bitflags: usize,
    pub lenses: usize,
    pub quotients: usize,
    pub alts: usize,
    pub max_wire_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct CheckedLensModule {
    pub module: LensModule,
    pub topo_order: Vec<String>,
    pub lens_index: BTreeMap<String, usize>,
    pub enum_index: BTreeMap<String, usize>,
    pub bitflags_index: BTreeMap<String, usize>,
    pub metrics: BTreeMap<String, LensMetrics>,
    pub summary: LensSummary,
}

impl CheckedLensModule {
    pub fn find_lens(&self, name: &str) -> &LensDef {
        &self.module.lenses[self.lens_index[name]]
    }

    pub fn find_enum(&self, name: &str) -> &LensEnumDef {
        &self.module.enums[self.enum_index[name]]
    }

    pub fn find_bitflags(&self, name: &str) -> &LensBitflagsDef {
        &self.module.bitflags[self.bitflags_index[name]]
    }

    pub fn expr_metrics(&self, expr: &LensExpr) -> Result<LensMetrics, String> {
        compute_metrics(self, expr)
    }
}

fn align_up(offset: u64, align: u64) -> Result<u64, String> {
    if align <= 1 {
        return Ok(offset);
    }
    let rem = offset % align;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(align - rem)
            .ok_or_else(|| "C11 struct size overflow".to_string())
    }
}

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(|| format!("{what} overflow"))
}

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_mul(b).ok_or_else(|| format!("{what} overflow"))
}

fn collect_refs(expr: &LensExpr, out: &mut Vec<String>) {
    match expr {
        LensExpr::Ref(n) => out.push(n.clone()),
        LensExpr::Array { elem, .. }
        | LensExpr::Quotient { sub: elem, .. }
        | LensExpr::DepArray { elem, .. }
        | LensExpr::RepeatUntilEnd { elem, .. }
        | LensExpr::LengthPrefixed { sub: elem, .. } => collect_refs(elem, out),
        LensExpr::Seq(fields) => {
            for f in fields {
                collect_refs(&f.lens, out);
            }
        }
        LensExpr::Alt(branches) => {
            for b in branches {
                collect_refs(&b.lens, out);
            }
        }
        LensExpr::Scalar(_)
        | LensExpr::IntIn { .. }
        | LensExpr::IntExcept { .. }
        | LensExpr::AsEnum { .. }
        | LensExpr::AsBitflags { .. }
        | LensExpr::ConstBytes(_)
        | LensExpr::FixedBytes(_)
        | LensExpr::CStrPadded(_)
        | LensExpr::PadBytes { .. }
        | LensExpr::AlignPad { .. }
        | LensExpr::WireOffset
        | LensExpr::DepSlice { .. } => {}
    }
}

fn count_constructs(expr: &LensExpr, quotients: &mut usize, alts: &mut usize) {
    match expr {
        LensExpr::PadBytes { .. } | LensExpr::AlignPad { .. } | LensExpr::CStrPadded(_) => {
            *quotients += 1
        }
        LensExpr::Quotient { sub, .. } => {
            *quotients += 1;
            count_constructs(sub, quotients, alts);
        }
        LensExpr::Alt(branches) => {
            *alts += 1;
            for b in branches {
                count_constructs(&b.lens, quotients, alts);
            }
        }
        LensExpr::Array { elem, .. }
        | LensExpr::DepArray { elem, .. }
        | LensExpr::RepeatUntilEnd { elem, .. }
        | LensExpr::LengthPrefixed { sub: elem, .. } => {
            count_constructs(elem, quotients, alts);
        }
        LensExpr::Seq(fields) => {
            for f in fields {
                count_constructs(&f.lens, quotients, alts);
            }
        }
        _ => {}
    }
}

fn compute_metrics(ctx: &CheckedLensModule, expr: &LensExpr) -> Result<LensMetrics, String> {
    let m = match expr {
        LensExpr::Scalar(s)
        | LensExpr::IntIn { scalar: s, .. }
        | LensExpr::IntExcept { scalar: s, .. }
        | LensExpr::AsEnum { scalar: s, .. }
        | LensExpr::AsBitflags { scalar: s, .. } => {
            let (cs, ca) = s.c_size_align();
            LensMetrics {
                min_wire_bytes: s.byte_len(),
                max_wire_bytes: s.byte_len(),
                has_align_pad: false,
                is_unit: false,
                consumes_to_end: false,
                c_size: cs,
                c_align: ca,
            }
        }
        LensExpr::ConstBytes(bytes) => LensMetrics {
            min_wire_bytes: bytes.len() as u64,
            max_wire_bytes: bytes.len() as u64,
            has_align_pad: false,
            is_unit: true,
            consumes_to_end: false,
            c_size: 0,
            c_align: 1,
        },
        LensExpr::FixedBytes(n) => LensMetrics {
            min_wire_bytes: *n as u64,
            max_wire_bytes: *n as u64,
            has_align_pad: false,
            is_unit: false,
            consumes_to_end: false,
            c_size: *n as u64,
            c_align: 1,
        },
        LensExpr::CStrPadded(n) => LensMetrics {
            min_wire_bytes: *n as u64,
            max_wire_bytes: *n as u64,
            has_align_pad: false,
            is_unit: false,
            consumes_to_end: false,
            c_size: align_up(4 + (*n as u64) + 1, 4)?,
            c_align: 4,
        },
        LensExpr::PadBytes { count, .. } => LensMetrics {
            min_wire_bytes: *count as u64,
            max_wire_bytes: *count as u64,
            has_align_pad: false,
            is_unit: true,
            consumes_to_end: false,
            c_size: 0,
            c_align: 1,
        },
        LensExpr::AlignPad { align, .. } => LensMetrics {
            min_wire_bytes: 0,
            max_wire_bytes: (*align - 1) as u64,
            has_align_pad: true,
            is_unit: true,
            consumes_to_end: false,
            c_size: 0,
            c_align: 1,
        },
        LensExpr::WireOffset => LensMetrics {
            min_wire_bytes: 0,
            max_wire_bytes: 0,
            has_align_pad: false,
            is_unit: false,
            consumes_to_end: false,
            c_size: 4,
            c_align: 4,
        },
        LensExpr::Quotient { sub, .. } => {
            let sm = compute_metrics(ctx, sub)?;
            LensMetrics {
                min_wire_bytes: sm.min_wire_bytes,
                max_wire_bytes: sm.max_wire_bytes,
                has_align_pad: sm.has_align_pad,
                is_unit: true,
                consumes_to_end: sm.consumes_to_end,
                c_size: 0,
                c_align: 1,
            }
        }
        LensExpr::Ref(name) => ctx.metrics[name],
        LensExpr::Array { count, elem } => {
            let em = compute_metrics(ctx, elem)?;
            let c_sz = if em.is_unit {
                0
            } else {
                checked_mul(*count as u64, em.c_size, "array C11 size")?
            };
            LensMetrics {
                min_wire_bytes: checked_mul(*count as u64, em.min_wire_bytes, "array min wire")?,
                max_wire_bytes: checked_mul(*count as u64, em.max_wire_bytes, "array max wire")?,
                has_align_pad: em.has_align_pad,
                is_unit: em.is_unit,
                consumes_to_end: em.consumes_to_end,
                c_size: c_sz,
                c_align: if em.is_unit { 1 } else { em.c_align },
            }
        }
        LensExpr::Seq(fields) => {
            let mut min_w = 0u64;
            let mut max_w = 0u64;
            let mut has_ap = false;
            let mut c_off = 0u64;
            let mut c_align = 1u64;
            let mut any_val = false;
            let mut last_to_end = false;
            for f in fields {
                let fm = compute_metrics(ctx, &f.lens)?;
                min_w = checked_add(min_w, fm.min_wire_bytes, "seq min wire")?;
                max_w = checked_add(max_w, fm.max_wire_bytes, "seq max wire")?;
                has_ap |= fm.has_align_pad;
                last_to_end = fm.consumes_to_end;
                if !fm.is_unit {
                    any_val = true;
                    c_off = align_up(c_off, fm.c_align)?;
                    c_off = checked_add(c_off, fm.c_size, "seq C11 size")?;
                    c_align = c_align.max(fm.c_align);
                }
            }
            let c_size = if any_val {
                align_up(c_off, c_align)?
            } else {
                0
            };
            LensMetrics {
                min_wire_bytes: min_w,
                max_wire_bytes: max_w,
                has_align_pad: has_ap,
                is_unit: !any_val,
                consumes_to_end: last_to_end,
                c_size,
                c_align,
            }
        }
        LensExpr::DepSlice { len_codec, max_len } => LensMetrics {
            min_wire_bytes: checked_add(
                len_codec.header_bytes(),
                len_codec.lo as u64,
                "dep_slice min wire",
            )?,
            max_wire_bytes: checked_add(
                len_codec.header_bytes(),
                *max_len as u64,
                "dep_slice max wire",
            )?,
            has_align_pad: false,
            is_unit: false,
            consumes_to_end: false,
            c_size: 16,
            c_align: 8,
        },
        LensExpr::DepArray {
            cnt_codec,
            max_count,
            elem,
        } => {
            let em = compute_metrics(ctx, elem)?;
            let min_w = checked_add(
                cnt_codec.header_bytes(),
                checked_mul(cnt_codec.lo as u64, em.min_wire_bytes, "dep_array min wire")?,
                "dep_array min wire",
            )?;
            let max_w = checked_add(
                cnt_codec.header_bytes(),
                checked_mul(*max_count as u64, em.max_wire_bytes, "dep_array max wire")?,
                "dep_array max wire",
            )?;
            let items_off = align_up(4, em.c_align)?;
            let items_sz = checked_mul(*max_count as u64, em.c_size, "dep_array C11 size")?;
            let c_align = 4u64.max(em.c_align);
            let c_size = align_up(
                checked_add(items_off, items_sz, "dep_array C11 size")?,
                c_align,
            )?;
            LensMetrics {
                min_wire_bytes: min_w,
                max_wire_bytes: max_w,
                has_align_pad: em.has_align_pad,
                is_unit: false,
                consumes_to_end: em.consumes_to_end,
                c_size,
                c_align,
            }
        }
        LensExpr::RepeatUntilEnd { max_count, elem } => {
            let em = compute_metrics(ctx, elem)?;
            let max_w = checked_mul(
                *max_count as u64,
                em.max_wire_bytes,
                "repeat_until_end max wire",
            )?;
            let items_off = align_up(4, em.c_align)?;
            let items_sz = checked_mul(*max_count as u64, em.c_size, "repeat_until_end C11 size")?;
            let c_align = 4u64.max(em.c_align);
            let c_size = align_up(
                checked_add(items_off, items_sz, "repeat_until_end C11 size")?,
                c_align,
            )?;
            LensMetrics {
                min_wire_bytes: 0,
                max_wire_bytes: max_w,
                has_align_pad: em.has_align_pad,
                is_unit: false,
                consumes_to_end: true,
                c_size,
                c_align,
            }
        }
        LensExpr::LengthPrefixed { len_codec, sub } => {
            let sm = compute_metrics(ctx, sub)?;
            let lo_body = sm.min_wire_bytes.max(len_codec.lo as u64);
            let hi_body = sm.max_wire_bytes.min(len_codec.hi as u64);
            if lo_body > hi_body {
                return Err(format!(
                    "length_prefixed sub-lens wire length [{}, {}] does not intersect length codec bounds [{}, {}]",
                    sm.min_wire_bytes, sm.max_wire_bytes, len_codec.lo, len_codec.hi
                ));
            }
            LensMetrics {
                min_wire_bytes: checked_add(len_codec.header_bytes(), lo_body, "length_prefixed min")?,
                max_wire_bytes: checked_add(len_codec.header_bytes(), hi_body, "length_prefixed max")?,
                has_align_pad: sm.has_align_pad,
                is_unit: sm.is_unit,
                consumes_to_end: false,
                c_size: sm.c_size,
                c_align: sm.c_align,
            }
        }
        LensExpr::Alt(branches) => {
            let mut min_w = u64::MAX;
            let mut max_w = 0u64;
            let mut has_ap = false;
            let mut any_to_end = false;
            let mut u_size = 0u64;
            let mut u_align = 1u64;
            let mut any_val = false;
            for b in branches {
                let bm = compute_metrics(ctx, &b.lens)?;
                min_w = min_w.min(bm.min_wire_bytes);
                max_w = max_w.max(bm.max_wire_bytes);
                has_ap |= bm.has_align_pad;
                any_to_end |= bm.consumes_to_end;
                if !bm.is_unit {
                    any_val = true;
                    u_size = u_size.max(bm.c_size);
                    u_align = u_align.max(bm.c_align);
                }
            }
            let (c_size, c_align) = if any_val {
                let union_sz = align_up(u_size, u_align)?;
                let c_align = 4u64.max(u_align);
                let after_tag = align_up(4, u_align)?;
                let c_size = align_up(
                    checked_add(after_tag, union_sz, "alt C11 size")?,
                    c_align,
                )?;
                (c_size, c_align)
            } else {
                (4, 4)
            };
            LensMetrics {
                min_wire_bytes: min_w,
                max_wire_bytes: max_w,
                has_align_pad: has_ap,
                is_unit: false,
                consumes_to_end: any_to_end,
                c_size,
                c_align,
            }
        }
    };
    if m.max_wire_bytes > MAX_FRAME_BYTES {
        return Err(format!(
            "lens max_wire_bytes ({}) exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})",
            m.max_wire_bytes
        ));
    }
    if m.c_size > MAX_VALUE_STRUCT_BYTES {
        return Err(format!(
            "lens estimated C11 value struct size ({} bytes) exceeds MAX_VALUE_STRUCT_BYTES ({MAX_VALUE_STRUCT_BYTES})",
            m.c_size
        ));
    }
    Ok(m)
}

fn validate_expr(ctx: &CheckedLensModule, lens_name: &str, expr: &LensExpr) -> Result<(), String> {
    match expr {
        LensExpr::Scalar(_) => Ok(()),
        LensExpr::IntIn { .. } => Ok(()),
        LensExpr::IntExcept { scalar, excluded } => {
            let bits = scalar.bit_width();
            if bits < 128 && (excluded.len() as u128) >= (1u128 << bits) {
                return Err(format!(
                    "in lens `{lens_name}`: `(int_except ...)` excludes all values of {bits}-bit scalar"
                ));
            }
            Ok(())
        }
        LensExpr::CStrPadded(_) => Ok(()),
        LensExpr::AsEnum { enum_name, scalar } => {
            let Some(&idx) = ctx.enum_index.get(enum_name) else {
                return Err(format!("in lens `{lens_name}`: unknown enum `{enum_name}`"));
            };
            let ed = &ctx.module.enums[idx];
            if scalar.bit_width() != ed.repr.bit_width() {
                return Err(format!(
                    "in lens `{lens_name}`: `(as_enum {enum_name} ...)` wire width ({}-bit) does not match enum repr width ({}-bit)",
                    scalar.bit_width(),
                    ed.repr.bit_width()
                ));
            }
            Ok(())
        }
        LensExpr::AsBitflags { flags_name, scalar } => {
            let Some(&idx) = ctx.bitflags_index.get(flags_name) else {
                return Err(format!(
                    "in lens `{lens_name}`: unknown bitflags `{flags_name}`"
                ));
            };
            let bf = &ctx.module.bitflags[idx];
            if scalar.bit_width() != bf.repr.bit_width() {
                return Err(format!(
                    "in lens `{lens_name}`: `(as_bitflags {flags_name} ...)` wire width ({}-bit) does not match bitflags repr width ({}-bit)",
                    scalar.bit_width(),
                    bf.repr.bit_width()
                ));
            }
            Ok(())
        }
        LensExpr::ConstBytes(_)
        | LensExpr::PadBytes { .. }
        | LensExpr::AlignPad { .. }
        | LensExpr::WireOffset => Ok(()),
        LensExpr::FixedBytes(n) => {
            if (*n as u64) > MAX_FRAME_BYTES {
                return Err(format!(
                    "in lens `{lens_name}`: `(bytes {n})` exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})"
                ));
            }
            Ok(())
        }
        LensExpr::Array { elem, .. } => {
            validate_expr(ctx, lens_name, elem)?;
            if compute_metrics(ctx, elem)?.consumes_to_end {
                return Err(format!(
                    "in lens `{lens_name}`: `array` element must not be an unframed `repeat_until_end` (wrap element in `(length_prefixed ...)`)"
                ));
            }
            Ok(())
        }
        LensExpr::Quotient { sub, default_bytes } => {
            validate_expr(ctx, lens_name, sub)?;
            let sm = compute_metrics(ctx, sub)?;
            if sm.has_align_pad {
                return Err(format!(
                    "in lens `{lens_name}`: `(quotient ...)` sub-lens must not contain `align_pad` (use `align_pad` directly)"
                ));
            }
            if sm.min_wire_bytes != sm.max_wire_bytes || sm.min_wire_bytes == 0 {
                return Err(format!(
                    "in lens `{lens_name}`: `(quotient ...)` sub-lens must have constant positive wire length, got [{}..={}]",
                    sm.min_wire_bytes, sm.max_wire_bytes
                ));
            }
            if default_bytes.len() as u64 != sm.min_wire_bytes {
                return Err(format!(
                    "in lens `{lens_name}`: `(quotient ...)` default length ({}) must equal sub-lens wire length ({})",
                    default_bytes.len(),
                    sm.min_wire_bytes
                ));
            }
            if !accepts_wire_exact(ctx, sub, default_bytes, 0) {
                return Err(format!(
                    "in lens `{lens_name}`: `(quotient ...)` default bytes are not accepted by sub-lens with exact full consumption"
                ));
            }
            Ok(())
        }
        LensExpr::Ref(_) => Ok(()),
        LensExpr::Seq(fields) => {
            let mut seen_c_members: BTreeMap<String, String> = BTreeMap::new();
            for (fi, f) in fields.iter().enumerate() {
                validate_expr(ctx, lens_name, &f.lens)?;
                let fm = compute_metrics(ctx, &f.lens)?;
                if fm.consumes_to_end && fi + 1 < fields.len() {
                    return Err(format!(
                        "in lens `{lens_name}`: field `{}` uses `repeat_until_end` and must be last in `(seq ...)` or wrapped in `(length_prefixed ...)`",
                        f.name
                    ));
                }
                let is_ignored_name = f.name.starts_with('_');
                if fm.is_unit && !is_ignored_name {
                    return Err(format!(
                        "in lens `{lens_name}`: unit/quotient field `{}` must start with `_` (e.g. `_{}`)",
                        f.name, f.name
                    ));
                }
                if !fm.is_unit && is_ignored_name {
                    return Err(format!(
                        "in lens `{lens_name}`: value-carrying field `{}` must not start with `_`",
                        f.name
                    ));
                }
                if !fm.is_unit {
                    let cm = crate::codegen_c11::c_member_ident(&f.name);
                    if let Some(prev) = seen_c_members.insert(cm.clone(), f.name.clone()) {
                        return Err(format!(
                            "in lens `{lens_name}`: fields `{prev}` and `{}` collide on C11 member name `{cm}`",
                            f.name
                        ));
                    }
                }
            }
            Ok(())
        }
        LensExpr::DepSlice { len_codec, max_len } => {
            let repr_max = len_codec.scalar.uint_repr().unwrap().max_val();
            if (*max_len as u64) > MAX_FRAME_BYTES {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_slice` max_len ({max_len}) exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})"
                ));
            }
            if (*max_len as u64) > repr_max {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_slice` max_len ({max_len}) exceeds length scalar max ({repr_max})"
                ));
            }
            if len_codec.lo > *max_len {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_slice` length lower bound ({}) exceeds max_len ({max_len})",
                    len_codec.lo
                ));
            }
            Ok(())
        }
        LensExpr::DepArray {
            cnt_codec,
            max_count,
            elem,
        } => {
            validate_expr(ctx, lens_name, elem)?;
            let em = compute_metrics(ctx, elem)?;
            if em.is_unit {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_array` element lens must carry a value (non-unit)"
                ));
            }
            if em.consumes_to_end {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_array` element must not be an unframed `repeat_until_end` (wrap element in `(length_prefixed ...)`)"
                ));
            }
            let repr_max = cnt_codec.scalar.uint_repr().unwrap().max_val();
            if (*max_count as u64) > repr_max {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_array` max_count ({max_count}) exceeds count scalar max ({repr_max})"
                ));
            }
            if cnt_codec.lo > *max_count {
                return Err(format!(
                    "in lens `{lens_name}`: `dep_array` count lower bound ({}) exceeds max_count ({max_count})",
                    cnt_codec.lo
                ));
            }
            Ok(())
        }
        LensExpr::RepeatUntilEnd { elem, .. } => {
            validate_expr(ctx, lens_name, elem)?;
            let em = compute_metrics(ctx, elem)?;
            if em.is_unit {
                return Err(format!(
                    "in lens `{lens_name}`: `repeat_until_end` element lens must carry a value (non-unit)"
                ));
            }
            if em.min_wire_bytes == 0 {
                return Err(format!(
                    "in lens `{lens_name}`: `repeat_until_end` element lens must consume at least 1 byte on wire"
                ));
            }
            if em.consumes_to_end {
                return Err(format!(
                    "in lens `{lens_name}`: nested unframed `repeat_until_end` is forbidden (wrap inner element in `(length_prefixed ...)`)"
                ));
            }
            Ok(())
        }
        LensExpr::LengthPrefixed { len_codec, sub } => {
            validate_expr(ctx, lens_name, sub)?;
            let sm = compute_metrics(ctx, sub)?;
            let lo_body = sm.min_wire_bytes.max(len_codec.lo as u64);
            let hi_body = sm.max_wire_bytes.min(len_codec.hi as u64);
            if lo_body > hi_body {
                return Err(format!(
                    "in lens `{lens_name}`: `length_prefixed` sub-lens length [{}..={}] does not intersect codec bounds [{}..={}]",
                    sm.min_wire_bytes, sm.max_wire_bytes, len_codec.lo, len_codec.hi
                ));
            }
            Ok(())
        }
        LensExpr::Alt(branches) => {
            let mut seen_c_branches: BTreeMap<String, String> = BTreeMap::new();
            for b in branches {
                validate_expr(ctx, lens_name, &b.lens)?;
                let cm = crate::codegen_c11::c_member_ident(&crate::codegen_c11::to_snake(&b.name));
                if let Some(prev) = seen_c_branches.insert(cm.clone(), b.name.clone()) {
                    return Err(format!(
                        "in lens `{lens_name}`: `alt` branches `{prev}` and `{}` collide on C11 identifier `{cm}`",
                        b.name
                    ));
                }
            }
            Ok(())
        }
    }
}

pub fn check_lens_module(module: LensModule) -> Result<CheckedLensModule, String> {
    let mut enum_index = BTreeMap::new();
    for (i, e) in module.enums.iter().enumerate() {
        enum_index.insert(e.name.clone(), i);
    }
    let mut bitflags_index = BTreeMap::new();
    for (i, b) in module.bitflags.iter().enumerate() {
        bitflags_index.insert(b.name.clone(), i);
    }
    let mut lens_index = BTreeMap::new();
    for (i, l) in module.lenses.iter().enumerate() {
        lens_index.insert(l.name.clone(), i);
    }

    let mut state: BTreeMap<String, u8> = BTreeMap::new();
    let mut topo_order = Vec::with_capacity(module.lenses.len());
    fn dfs(
        name: &str,
        module: &LensModule,
        lens_index: &BTreeMap<String, usize>,
        state: &mut BTreeMap<String, u8>,
        topo_order: &mut Vec<String>,
        stack: &mut Vec<String>,
    ) -> Result<(), String> {
        match state.get(name).copied().unwrap_or(0) {
            2 => return Ok(()),
            1 => {
                return Err(format!(
                    "recursive lens cycle detected: {} -> {name}",
                    stack.join(" -> ")
                ));
            }
            _ => {}
        }
        let Some(&idx) = lens_index.get(name) else {
            return Err(format!("unknown lens reference `{name}`"));
        };
        state.insert(name.to_string(), 1);
        stack.push(name.to_string());
        let mut refs = Vec::new();
        collect_refs(&module.lenses[idx].expr, &mut refs);
        for r in refs {
            dfs(&r, module, lens_index, state, topo_order, stack)?;
        }
        stack.pop();
        state.insert(name.to_string(), 2);
        topo_order.push(name.to_string());
        Ok(())
    }

    let mut stack = Vec::new();
    for l in &module.lenses {
        dfs(
            &l.name,
            &module,
            &lens_index,
            &mut state,
            &mut topo_order,
            &mut stack,
        )?;
    }

    let mut checked = CheckedLensModule {
        summary: LensSummary {
            enums: module.enums.len(),
            bitflags: module.bitflags.len(),
            lenses: module.lenses.len(),
            quotients: 0,
            alts: 0,
            max_wire_bytes: 0,
        },
        module,
        topo_order,
        lens_index,
        enum_index,
        bitflags_index,
        metrics: BTreeMap::new(),
    };

    for idx in 0..checked.topo_order.len() {
        let name = checked.topo_order[idx].clone();
        let expr = checked.find_lens(&name).expr.clone();
        validate_expr(&checked, &name, &expr)?;
        let m = compute_metrics(&checked, &expr)?;
        checked.summary.max_wire_bytes = checked.summary.max_wire_bytes.max(m.max_wire_bytes);
        count_constructs(
            &expr,
            &mut checked.summary.quotients,
            &mut checked.summary.alts,
        );
        checked.metrics.insert(name, m);
    }

    Ok(checked)
}

fn read_uint(buf: &[u8], cur: usize, scalar: ScalarKind) -> Option<(u64, usize)> {
    let w = scalar.byte_len() as usize;
    let slice = buf.get(cur..cur.checked_add(w)?)?;
    let v = match (w, scalar.endian()) {
        (1, _) => slice[0] as u64,
        (2, Endian::Little) => u16::from_le_bytes([slice[0], slice[1]]) as u64,
        (2, Endian::Big) => u16::from_be_bytes([slice[0], slice[1]]) as u64,
        (4, Endian::Little) => {
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as u64
        }
        (4, Endian::Big) => u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]) as u64,
        (8, Endian::Little) => u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]),
        (8, Endian::Big) => u64::from_be_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]),
        _ => return None,
    };
    Some((v, cur + w))
}

fn read_int_i128(buf: &[u8], cur: usize, scalar: ScalarKind) -> Option<(i128, usize)> {
    let (raw, next) = read_uint(buf, cur, scalar)?;
    let val = if scalar.is_signed_int() {
        match scalar.bit_width() {
            8 => (raw as u8 as i8) as i128,
            16 => (raw as u16 as i16) as i128,
            32 => (raw as u32 as i32) as i128,
            64 => (raw as i64) as i128,
            _ => unreachable!(),
        }
    } else {
        raw as i128
    };
    Some((val, next))
}

pub fn accepts_wire_exact(
    ctx: &CheckedLensModule,
    expr: &LensExpr,
    buf: &[u8],
    start_cur: usize,
) -> bool {
    accepts_wire_prefix(ctx, expr, buf, start_cur) == Some(buf.len())
}

pub fn accepts_wire_prefix(
    ctx: &CheckedLensModule,
    expr: &LensExpr,
    buf: &[u8],
    cur: usize,
) -> Option<usize> {
    match expr {
        LensExpr::Scalar(sk) => {
            let (raw, next) = read_uint(buf, cur, *sk)?;
            if sk.is_finite_float() {
                let finite = match sk.bit_width() {
                    32 => (raw as u32 & 0x7f80_0000) != 0x7f80_0000,
                    64 => (raw & 0x7ff0_0000_0000_0000) != 0x7ff0_0000_0000_0000,
                    _ => true,
                };
                if !finite {
                    return None;
                }
            }
            Some(next)
        }
        LensExpr::IntIn { scalar, lo, hi } => {
            let (v, next) = read_int_i128(buf, cur, *scalar)?;
            (v >= *lo && v <= *hi).then_some(next)
        }
        LensExpr::IntExcept { scalar, excluded } => {
            let (v, next) = read_int_i128(buf, cur, *scalar)?;
            excluded.binary_search(&v).is_err().then_some(next)
        }
        LensExpr::AsEnum { enum_name, scalar } => {
            let (v, next) = read_uint(buf, cur, *scalar)?;
            let ed = ctx.find_enum(enum_name);
            ed.variants.iter().any(|(_, dv)| *dv == v).then_some(next)
        }
        LensExpr::AsBitflags { flags_name, scalar } => {
            let (v, next) = read_uint(buf, cur, *scalar)?;
            let bf = ctx.find_bitflags(flags_name);
            ((v & !bf.all_mask) == 0).then_some(next)
        }
        LensExpr::ConstBytes(pat) => {
            let end = cur.checked_add(pat.len())?;
            (buf.get(cur..end)? == pat.as_slice()).then_some(end)
        }
        LensExpr::FixedBytes(n) | LensExpr::CStrPadded(n) => {
            let end = cur.checked_add(*n as usize)?;
            (end <= buf.len()).then_some(end)
        }
        LensExpr::PadBytes {
            count,
            fill,
            strict_fill,
        } => {
            let end = cur.checked_add(*count as usize)?;
            let sl = buf.get(cur..end)?;
            if *strict_fill && sl.iter().any(|&b| b != *fill) {
                return None;
            }
            Some(end)
        }
        LensExpr::AlignPad {
            align,
            fill,
            strict_fill,
        } => {
            let a = *align as usize;
            let pad = (a - (cur & (a - 1))) & (a - 1);
            let end = cur.checked_add(pad)?;
            let sl = buf.get(cur..end)?;
            if *strict_fill && sl.iter().any(|&b| b != *fill) {
                return None;
            }
            Some(end)
        }
        LensExpr::WireOffset => Some(cur),
        LensExpr::Quotient { sub, .. } => accepts_wire_prefix(ctx, sub, buf, cur),
        LensExpr::Ref(name) => accepts_wire_prefix(ctx, &ctx.find_lens(name).expr, buf, cur),
        LensExpr::Array { count, elem } => {
            let mut c = cur;
            for _ in 0..*count {
                c = accepts_wire_prefix(ctx, elem, buf, c)?;
            }
            Some(c)
        }
        LensExpr::Seq(fields) => {
            let mut c = cur;
            for f in fields {
                c = accepts_wire_prefix(ctx, &f.lens, buf, c)?;
            }
            Some(c)
        }
        LensExpr::DepSlice { len_codec, max_len } => {
            let (len_v, after_hdr) = read_uint(buf, cur, len_codec.scalar)?;
            if len_v < len_codec.lo as u64 || len_v > len_codec.hi as u64 || len_v > *max_len as u64
            {
                return None;
            }
            let end = after_hdr.checked_add(len_v as usize)?;
            (end <= buf.len()).then_some(end)
        }
        LensExpr::DepArray {
            cnt_codec,
            max_count,
            elem,
        } => {
            let (cnt, mut c) = read_uint(buf, cur, cnt_codec.scalar)?;
            if cnt < cnt_codec.lo as u64 || cnt > cnt_codec.hi as u64 || cnt > *max_count as u64 {
                return None;
            }
            for _ in 0..cnt {
                c = accepts_wire_prefix(ctx, elem, buf, c)?;
            }
            Some(c)
        }
        LensExpr::RepeatUntilEnd { max_count, elem } => {
            let mut c = cur;
            let mut cnt = 0u32;
            while c < buf.len() {
                if cnt >= *max_count {
                    return None;
                }
                c = accepts_wire_prefix(ctx, elem, buf, c)?;
                cnt += 1;
            }
            Some(c)
        }
        LensExpr::LengthPrefixed { len_codec, sub } => {
            let (wire_len, after_hdr) = read_uint(buf, cur, len_codec.scalar)?;
            if wire_len < len_codec.lo as u64 || wire_len > len_codec.hi as u64 {
                return None;
            }
            let end = after_hdr.checked_add(wire_len as usize)?;
            if end > buf.len() {
                return None;
            }
            let sub_next = accepts_wire_prefix(ctx, sub, &buf[..end], after_hdr)?;
            (sub_next == end).then_some(end)
        }
        LensExpr::Alt(branches) => {
            for b in branches {
                if let Some(next) = accepts_wire_prefix(ctx, &b.lens, buf, cur) {
                    return Some(next);
                }
            }
            None
        }
    }
}
