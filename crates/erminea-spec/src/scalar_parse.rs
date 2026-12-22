//! Shared scalar literal parsing, finite float range validation, and domain bound checks
//! used across `ast`, `action`, `host_proc`, and `host_proto`.

use crate::ast::ColDomain;
use crate::sexp::{parse_int_literal_i128, Sexp};

pub(crate) fn parse_i64_literal_str(s: &str) -> Option<i64> {
    parse_int_literal_i128(s).and_then(|v| i64::try_from(v).ok())
}

pub(crate) fn parse_f32_finite_str(s: &str, ctx: &str) -> Result<f32, String> {
    let v = s
        .parse::<f32>()
        .map_err(|e| format!("invalid f32 `{s}` in {ctx}: {e}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float `{s}` is forbidden in {ctx}"));
    }
    Ok(v)
}

pub(crate) fn parse_f64_finite_nonneg_str(s: &str, ctx: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|e| format!("invalid float `{s}` in {ctx}: {e}"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!(
            "`{s}` in {ctx} must be finite and non-negative"
        ));
    }
    Ok(v)
}

pub(crate) fn parse_f32_finite_atom(s: &Sexp, ctx: &str) -> Result<f32, String> {
    let a = s.as_atom()?;
    parse_f32_finite_str(a, ctx).map_err(|e| {
        let sp = s.span();
        format!("{e} at {}:{}", sp.line, sp.col)
    })
}

pub(crate) fn parse_i64_atom(s: &Sexp, ctx: &str) -> Result<i64, String> {
    let a = s.as_atom()?;
    parse_i64_literal_str(a).ok_or_else(|| {
        let sp = s.span();
        format!("invalid integer `{a}` in {ctx} at {}:{}", sp.line, sp.col)
    })
}

pub(crate) fn validate_f32_range(lo: f32, hi: f32, ctx: &str) -> Result<(f32, f32), String> {
    if !lo.is_finite() || !hi.is_finite() {
        return Err(format!("non-finite float range [{lo}, {hi}] in {ctx}"));
    }
    if lo > hi {
        return Err(format!("invalid float range [{lo}, {hi}] in {ctx}"));
    }
    Ok((lo, hi))
}

pub(crate) fn validate_int_range_bounds(
    lo: i64,
    hi: i64,
    min_allowed: i64,
    max_allowed: i64,
    ty_label: &str,
    ctx: &str,
) -> Result<(i64, i64), String> {
    if lo > hi {
        return Err(format!("invalid integer range [{lo}, {hi}] in {ctx}"));
    }
    if lo < min_allowed || hi > max_allowed {
        return Err(format!(
            "{ty_label} range [{lo}, {hi}] out of bounds ({min_allowed}..={max_allowed}) in {ctx}"
        ));
    }
    Ok((lo, hi))
}

pub(crate) fn find_matching_domain<'a>(
    domains: &'a [ColDomain],
    dom_name: &str,
    attr_tag: &str,
    target_name: &str,
) -> Result<&'a ColDomain, String> {
    let found = domains
        .iter()
        .find(|d| d.name() == dom_name)
        .ok_or_else(|| {
            format!("unknown domain `{dom_name}` referenced on `{target_name}`")
        })?;
    let kind_ok = (attr_tag == "enum" && matches!(found, ColDomain::Enum { .. }))
        || (attr_tag == "bitflags" && matches!(found, ColDomain::Bitflags { .. }));
    if !kind_ok {
        return Err(format!(
            "domain `{dom_name}` does not match attribute `({attr_tag} ...)` on `{target_name}`"
        ));
    }
    Ok(found)
}

pub(crate) fn is_reserved_spec_ident(name: &str) -> bool {
    matches!(name, "capacity" | "k")
}

/// Scans a byte slice starting at an opening `"` or `'` quote, handling backslash escapes.
pub(crate) fn scan_quoted_bytes(bytes: &[u8], i: &mut usize, q: u8) -> Result<(), String> {
    *i += 1;
    while *i < bytes.len() {
        let c = bytes[*i];
        if c == b'\\' {
            *i += 2;
            continue;
        }
        *i += 1;
        if c == q {
            return Ok(());
        }
    }
    Err(format!("unclosed quoted literal `{}`", q as char))
}
