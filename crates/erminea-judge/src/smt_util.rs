use erminea_spec::ColDomain;

pub(crate) fn fp_hex(v: f32) -> String {
    format!("(fp_from_u32 #x{:08x})", v.to_bits())
}

pub(crate) fn bv_hex(v: u32) -> String {
    format!("#x{v:08x}")
}

pub(crate) fn smt_f32_lit(fv: f32) -> String {
    format!("((_ to_fp 8 24) #x{:08x})", fv.to_bits())
}

pub(crate) fn smt_f64_lit(fv: f64) -> String {
    format!("((_ to_fp 11 53) #x{:016x})", fv.to_bits())
}

pub(crate) fn smt_and(a: &str, b: &str) -> String {
    if a == "false" || b == "false" {
        "false".to_string()
    } else if a == "true" {
        b.to_string()
    } else if b == "true" || a == b {
        a.to_string()
    } else {
        format!("(and {a} {b})")
    }
}

pub(crate) fn smt_or2(a: &str, b: &str) -> String {
    if a == "true" || b == "true" {
        "true".to_string()
    } else if a == "false" {
        b.to_string()
    } else if b == "false" || a == b {
        a.to_string()
    } else {
        format!("(or {a} {b})")
    }
}

pub(crate) fn smt_or_all(terms: &[String]) -> String {
    match terms.len() {
        0 => "false".to_string(),
        1 => terms[0].clone(),
        _ => format!("(or {})", terms.join(" ")),
    }
}

pub(crate) fn smt_not(a: &str) -> String {
    match a {
        "true" => "false".to_string(),
        "false" => "true".to_string(),
        _ => format!("(not {a})"),
    }
}

pub(crate) fn sat_f32_to_i32_smt(expr: &str, use_fp_from_u32: bool) -> String {
    let (neg, pos) = if use_fp_from_u32 {
        ("(fp_from_u32 #xcf000000)", "(fp_from_u32 #x4f000000)")
    } else {
        ("((_ to_fp 8 24) #xcf000000)", "((_ to_fp 8 24) #x4f000000)")
    };
    format!(
        "(ite (fp.isNaN {expr}) #x00000000 (ite (fp.leq {expr} {neg}) #x80000000 (ite (fp.geq {expr} {pos}) #x7fffffff ((_ fp.to_sbv 32) RTZ {expr}))))"
    )
}

pub(crate) fn sat_f32_to_u32_smt(expr: &str, use_fp_from_u32: bool) -> String {
    let (zero, hi) = if use_fp_from_u32 {
        ("(fp_from_u32 #x00000000)", "(fp_from_u32 #x4f800000)")
    } else {
        ("((_ to_fp 8 24) #x00000000)", "((_ to_fp 8 24) #x4f800000)")
    };
    format!(
        "(ite (or (fp.isNaN {expr}) (fp.leq {expr} {zero})) #x00000000 (ite (fp.geq {expr} {hi}) #xffffffff ((_ fp.to_ubv 32) RTZ {expr})))"
    )
}

pub(crate) fn domain_pred_smt(term: &str, domain: &ColDomain) -> String {
    match domain {
        ColDomain::Enum { variants, .. } => {
            format!("(bvult {term} {})", bv_hex(variants.len() as u32))
        }
        ColDomain::Bitflags { all_mask, .. } => {
            let invalid_mask = !(*all_mask as u32);
            format!("(= (bvand {term} {}) #x00000000)", bv_hex(invalid_mask))
        }
    }
}

pub(crate) fn flatten_model(model: &str) -> String {
    model.split_whitespace().collect::<Vec<_>>().join(" ")
}
