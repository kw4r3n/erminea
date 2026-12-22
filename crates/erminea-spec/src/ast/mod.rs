//! `ast`: Declarative `Spec` AST and `.spec.sexp` parser for typed tables (`f32`, `i32`, `u32`),
//! integer/bitwise/comparison predicates, conditional `(where ...)` filters, `add`/`min`/`max`/`count`
//! reductions, simultaneous state updates, equivalence policies, and async protocols.

use crate::action::{
    parse_discrete_action_with_consts, parse_invariant_with_consts, parse_state_var,
    validate_spec_actions, ActionSpec, StateVarSpec,
};
use crate::scalar_parse::{
    find_matching_domain, is_reserved_spec_ident, parse_f32_finite_atom,
    parse_f64_finite_nonneg_str, parse_i64_atom, parse_i64_literal_str, validate_f32_range,
    validate_int_range_bounds,
};
use crate::sexp::{
    collect_spliced_decls, format_cycle_chain, parse_sexp_single, scan_include_forms, Sexp,
};
use crate::EquivalencePolicy;
use std::fs;
use std::path::{Path, PathBuf};

pub mod types;
pub use types::*;

fn parse_usize_atom(s: &Sexp, ctx: &str) -> Result<usize, String> {
    let a = s.as_atom()?;
    a.parse::<usize>().map_err(|e| {
        let sp = s.span();
        format!("invalid integer `{a}` in {ctx} at {}:{}: {e}", sp.line, sp.col)
    })
}

fn parse_bool_atom(s: &Sexp, ctx: &str) -> Result<bool, String> {
    match s.as_atom()? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => {
            let sp = s.span();
            Err(format!(
                "expected `true` or `false` in {ctx} at {}:{}, found `{other}`",
                sp.line, sp.col
            ))
        }
    }
}

fn is_reserved_expr_op(op: &str) -> bool {
    matches!(
        op,
        "+" | "-"
            | "*"
            | "/"
            | "neg"
            | "abs"
            | "min"
            | "max"
            | "clamp"
            | "fma"
            | "sin_2pi"
            | "exp_neg"
            | "sqrt"
            | "log2"
            | "exp2"
            | "fract_unit"
            | "nb"
            | "lookup"
            | "lookup_2d"
            | "let"
            | "select_ge"
            | "bit_and"
            | "&"
            | "bit_or"
            | "|"
            | "bit_xor"
            | "^"
            | "shl"
            | "<<"
            | "shr"
            | ">>"
            | "="
            | "=="
            | "!="
            | "<"
            | "<="
            | ">"
            | ">="
            | "and"
            | "or"
            | "not"
            | "!"
            | "if"
            | "where"
            | "to_f32"
            | "to_i32"
            | "to_u32"
            | "unpack_u8"
            | "pack_u8x4"
            | "def"
    )
}

fn alpha_rename_params(expr: &Expr, mapping: &[(String, String)], shadowed: &[String]) -> Expr {
    match expr {
        Expr::Col(c) => {
            if !shadowed.iter().any(|s| s == c) {
                if let Some((_, fresh)) = mapping.iter().find(|(p, _)| p == c) {
                    return Expr::Col(fresh.clone());
                }
            }
            Expr::Col(c.clone())
        }
        Expr::Nb(c) => Expr::Nb(c.clone()),
        Expr::Lookup { col, idx, mode } => Expr::Lookup {
            col: col.clone(),
            idx: Box::new(alpha_rename_params(idx, mapping, shadowed)),
            mode: *mode,
        },
        Expr::Lookup2d { col, x, y, mode } => Expr::Lookup2d {
            col: col.clone(),
            x: Box::new(alpha_rename_params(x, mapping, shadowed)),
            y: Box::new(alpha_rename_params(y, mapping, shadowed)),
            mode: *mode,
        },
        Expr::Let(bs, body) => {
            let mut local_shadow = shadowed.to_vec();
            let mut new_bs = Vec::with_capacity(bs.len());
            for (var, ve) in bs {
                let rve = alpha_rename_params(ve, mapping, &local_shadow);
                local_shadow.push(var.clone());
                new_bs.push((var.clone(), rve));
            }
            Expr::Let(
                new_bs,
                Box::new(alpha_rename_params(body, mapping, &local_shadow)),
            )
        }
        Expr::LitF32(v) => Expr::LitF32(*v),
        Expr::LitInt(v) => Expr::LitInt(*v),
        Expr::LitBool(b) => Expr::LitBool(*b),
        Expr::Add(a, b) => Expr::Add(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Sub(a, b) => Expr::Sub(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Mul(a, b) => Expr::Mul(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Div(a, b) => Expr::Div(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Neg(a) => Expr::Neg(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Abs(a) => Expr::Abs(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Min(a, b) => Expr::Min(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Max(a, b) => Expr::Max(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Clamp(a, b, c) => Expr::Clamp(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(c, mapping, shadowed)),
        ),
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(c, mapping, shadowed)),
        ),
        Expr::Sin2Pi(a) => Expr::Sin2Pi(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::ExpNeg(a) => Expr::ExpNeg(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Sqrt(a) => Expr::Sqrt(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Log2(a) => Expr::Log2(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Exp2(a) => Expr::Exp2(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::FractUnit(a) => Expr::FractUnit(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::SelectGe(a, b, t, f) => Expr::SelectGe(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(t, mapping, shadowed)),
            Box::new(alpha_rename_params(f, mapping, shadowed)),
        ),
        Expr::BitOp(op, a, b) => Expr::BitOp(
            *op,
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Cmp(op, a, b) => Expr::Cmp(
            *op,
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Logic(op, a, b) => Expr::Logic(
            *op,
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Not(a) => Expr::Not(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::If(c, t, f) => Expr::If(
            Box::new(alpha_rename_params(c, mapping, shadowed)),
            Box::new(alpha_rename_params(t, mapping, shadowed)),
            Box::new(alpha_rename_params(f, mapping, shadowed)),
        ),
        Expr::Where(c, v) => Expr::Where(
            Box::new(alpha_rename_params(c, mapping, shadowed)),
            Box::new(alpha_rename_params(v, mapping, shadowed)),
        ),
        Expr::ToF32(a) => Expr::ToF32(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::ToI32(a) => Expr::ToI32(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::ToU32(a) => Expr::ToU32(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::UnpackU8(a, lane) => {
            Expr::UnpackU8(Box::new(alpha_rename_params(a, mapping, shadowed)), *lane)
        }
        Expr::PackU8x4([r, g, b, a]) => Expr::PackU8x4([
            Box::new(alpha_rename_params(r, mapping, shadowed)),
            Box::new(alpha_rename_params(g, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(a, mapping, shadowed)),
        ]),
    }
}

fn parse_def(
    items: &[Sexp],
    sp_line: usize,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<(String, PureDef), String> {
    if items.len() != 2 {
        return Err(format!(
            "`(def (<name> <p1> ...) <body>)` expects signature list and body expression at line {sp_line}"
        ));
    }
    let sig = items[0].as_list()?;
    if sig.is_empty() {
        return Err(format!(
            "`(def (<name> ...) <body>)` requires a macro name at line {sp_line}"
        ));
    }
    let fn_name = sig[0].as_atom()?.to_string();
    if is_reserved_expr_op(&fn_name) {
        return Err(format!(
            "`(def ({fn_name} ...))` at line {sp_line} cannot redefine builtin operator `{fn_name}`"
        ));
    }
    if defs.iter().any(|(n, _)| n == &fn_name) {
        return Err(format!(
            "duplicate `(def ({fn_name} ...))` declaration at line {sp_line}"
        ));
    }
    let mut params = Vec::with_capacity(sig.len() - 1);
    for p_node in &sig[1..] {
        let p = p_node.as_atom()?.to_string();
        if p == "true"
            || p == "false"
            || parse_i64_literal_str(&p).is_some()
            || (looks_like_numeric_float(&p) && p.parse::<f32>().is_ok())
        {
            return Err(format!(
                "invalid parameter name `{p}` in `(def ({fn_name} ...))` at line {sp_line}"
            ));
        }
        if params.contains(&p) {
            return Err(format!(
                "duplicate parameter `{p}` in `(def ({fn_name} ...))` at line {sp_line}"
            ));
        }
        params.push(p);
    }
    // Parse body using ONLY previously declared `defs` (DAG-only; recursion is structurally rejected).
    let body = parse_expr_with_defs_scoped(&items[1], defs, domain_consts, &params, seq)?;
    Ok((fn_name, PureDef { params, body }))
}

pub fn parse_expr(node: &Sexp) -> Result<Expr, String> {
    let mut seq = 0usize;
    parse_expr_with_defs_scoped(node, &[], &[], &[], &mut seq)
}

pub(crate) fn looks_like_numeric_float(s: &str) -> bool {
    let b = s.as_bytes();
    let start = if matches!(b.first(), Some(b'+' | b'-')) { 1 } else { 0 };
    matches!(b.get(start), Some(b'0'..=b'9' | b'.'))
        && (s.contains('.') || s.contains('e') || s.contains('E'))
}

fn parse_expr_with_defs(
    node: &Sexp,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<Expr, String> {
    parse_expr_with_defs_scoped(node, defs, domain_consts, &[], seq)
}

fn parse_expr_with_defs_scoped(
    node: &Sexp,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    bound: &[String],
    seq: &mut usize,
) -> Result<Expr, String> {
    match node {
        Sexp::Atom(s, _) => {
            if s == "true" {
                Ok(Expr::LitBool(true))
            } else if s == "false" {
                Ok(Expr::LitBool(false))
            } else if !bound.iter().any(|b| b == s) {
                if let Some((_, cv)) = domain_consts.iter().find(|(n, _)| n == s) {
                    return Ok(Expr::LitInt(*cv as i64));
                }
                if let Some(iv) = parse_i64_literal_str(s) {
                    Ok(Expr::LitInt(iv))
                } else if looks_like_numeric_float(s) {
                    let fv = s
                        .parse::<f32>()
                        .map_err(|e| format!("invalid float literal `{s}`: {e}"))?;
                    if !fv.is_finite() {
                        return Err(format!("float literal `{s}` overflows finite f32"));
                    }
                    Ok(Expr::LitF32(fv))
                } else {
                    Ok(Expr::Col(s.clone()))
                }
            } else {
                Ok(Expr::Col(s.clone()))
            }
        }
        Sexp::List(items, sp) => {
            let Some(head_node) = items.first() else {
                return Err(format!("empty expression `()` at {}:{}", sp.line, sp.col));
            };
            let op = head_node.as_atom()?;
            let args = &items[1..];
            let parse_sub = |n: &Sexp, s: &mut usize| {
                parse_expr_with_defs_scoped(n, defs, domain_consts, bound, s)
            };
            let check_arity = |expected: usize| -> Result<(), String> {
                if args.len() != expected {
                    Err(format!(
                        "`{op}` expects {expected} arguments at {}:{}, got {}",
                        sp.line,
                        sp.col,
                        args.len()
                    ))
                } else {
                    Ok(())
                }
            };

            match op {
                "+" => {
                    check_arity(2)?;
                    Ok(Expr::Add(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "-" => {
                    if args.len() == 1 {
                        Ok(Expr::Neg(Box::new(parse_sub(&args[0], seq)?)))
                    } else {
                        check_arity(2)?;
                        Ok(Expr::Sub(
                            Box::new(parse_sub(&args[0], seq)?),
                            Box::new(parse_sub(&args[1], seq)?),
                        ))
                    }
                }
                "*" => {
                    check_arity(2)?;
                    Ok(Expr::Mul(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "/" => {
                    check_arity(2)?;
                    Ok(Expr::Div(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "neg" => {
                    check_arity(1)?;
                    Ok(Expr::Neg(Box::new(parse_sub(&args[0], seq)?)))
                }
                "abs" => {
                    check_arity(1)?;
                    Ok(Expr::Abs(Box::new(parse_sub(&args[0], seq)?)))
                }
                "min" => {
                    check_arity(2)?;
                    Ok(Expr::Min(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "max" => {
                    check_arity(2)?;
                    Ok(Expr::Max(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "clamp" => {
                    check_arity(3)?;
                    Ok(Expr::Clamp(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                    ))
                }
                "fma" => {
                    check_arity(3)?;
                    Ok(Expr::Fma(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                    ))
                }
                "sin_2pi" => {
                    check_arity(1)?;
                    Ok(Expr::Sin2Pi(Box::new(parse_sub(&args[0], seq)?)))
                }
                "exp_neg" => {
                    check_arity(1)?;
                    Ok(Expr::ExpNeg(Box::new(parse_sub(&args[0], seq)?)))
                }
                "sqrt" => {
                    check_arity(1)?;
                    Ok(Expr::Sqrt(Box::new(parse_sub(&args[0], seq)?)))
                }
                "log2" => {
                    check_arity(1)?;
                    Ok(Expr::Log2(Box::new(parse_sub(&args[0], seq)?)))
                }
                "exp2" => {
                    check_arity(1)?;
                    Ok(Expr::Exp2(Box::new(parse_sub(&args[0], seq)?)))
                }
                "fract_unit" => {
                    check_arity(1)?;
                    Ok(Expr::FractUnit(Box::new(parse_sub(&args[0], seq)?)))
                }
                "nb" => {
                    check_arity(1)?;
                    Ok(Expr::Nb(args[0].as_atom()?.to_string()))
                }
                "lookup" => {
                    check_arity(3)?;
                    let col = args[0].as_atom()?.to_string();
                    let idx = parse_sub(&args[1], seq)?;
                    let mode = match args[2].as_atom()? {
                        "clamp" => LookupMode::Clamp,
                        "wrap" => LookupMode::Wrap,
                        "reflect101" => LookupMode::Reflect101,
                        other => {
                            return Err(format!(
                                "unknown `(lookup ...)` mode `{other}` at {}:{} (expected `clamp`, `wrap`, or `reflect101`)",
                                sp.line, sp.col
                            ))
                        }
                    };
                    Ok(Expr::Lookup {
                        col,
                        idx: Box::new(idx),
                        mode,
                    })
                }
                "lookup_2d" => {
                    check_arity(4)?;
                    let col = args[0].as_atom()?.to_string();
                    let x = parse_sub(&args[1], seq)?;
                    let y = parse_sub(&args[2], seq)?;
                    let mode = match args[3].as_atom()? {
                        "clamp" => LookupMode::Clamp,
                        "wrap" => LookupMode::Wrap,
                        "reflect101" => LookupMode::Reflect101,
                        other => {
                            return Err(format!(
                                "unknown `(lookup_2d ...)` mode `{other}` at {}:{} (expected `clamp`, `reflect101`, or `wrap`)",
                                sp.line, sp.col
                            ))
                        }
                    };
                    Ok(Expr::Lookup2d {
                        col,
                        x: Box::new(x),
                        y: Box::new(y),
                        mode,
                    })
                }
                "let" => {
                    check_arity(2)?;
                    let bind_list = args[0].as_list()?;
                    let mut bindings = Vec::with_capacity(bind_list.len());
                    let mut local_bound = bound.to_vec();
                    for b in bind_list {
                        let pair = b.as_list()?;
                        if pair.len() != 2 {
                            return Err(format!(
                                "`(let ((var expr) ...) body)` binding expects 2 items at {}:{}",
                                sp.line, sp.col
                            ));
                        }
                        let vname = pair[0].as_atom()?.to_string();
                        let val_e = parse_expr_with_defs_scoped(
                            &pair[1],
                            defs,
                            domain_consts,
                            &local_bound,
                            seq,
                        )?;
                        local_bound.push(vname.clone());
                        bindings.push((vname, val_e));
                    }
                    let body_e = parse_expr_with_defs_scoped(
                        &args[1],
                        defs,
                        domain_consts,
                        &local_bound,
                        seq,
                    )?;
                    Ok(Expr::Let(bindings, Box::new(body_e)))
                }
                "select_ge" => {
                    check_arity(4)?;
                    Ok(Expr::SelectGe(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                        Box::new(parse_sub(&args[3], seq)?),
                    ))
                }
                "bit_and" | "&" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::BitAnd,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "bit_or" | "|" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::BitOr,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "bit_xor" | "^" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::BitXor,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "shl" | "<<" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::Shl,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "shr" | ">>" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::Shr,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "=" | "==" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Eq,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "!=" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Ne,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "<" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Lt,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "<=" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Le,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                ">" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Gt,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                ">=" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Ge,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "and" => {
                    if args.len() < 2 {
                        return Err(format!("`and` expects >= 2 arguments at {}:{}", sp.line, sp.col));
                    }
                    let mut acc = parse_sub(&args[0], seq)?;
                    for next in &args[1..] {
                        acc = Expr::Logic(
                            LogicOp::And,
                            Box::new(acc),
                            Box::new(parse_sub(next, seq)?),
                        );
                    }
                    Ok(acc)
                }
                "or" => {
                    if args.len() < 2 {
                        return Err(format!("`or` expects >= 2 arguments at {}:{}", sp.line, sp.col));
                    }
                    let mut acc = parse_sub(&args[0], seq)?;
                    for next in &args[1..] {
                        acc = Expr::Logic(
                            LogicOp::Or,
                            Box::new(acc),
                            Box::new(parse_sub(next, seq)?),
                        );
                    }
                    Ok(acc)
                }
                "not" | "!" => {
                    check_arity(1)?;
                    Ok(Expr::Not(Box::new(parse_sub(&args[0], seq)?)))
                }
                "if" => {
                    check_arity(3)?;
                    Ok(Expr::If(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                    ))
                }
                "where" => {
                    if args.len() == 1 {
                        Ok(Expr::Where(
                            Box::new(parse_sub(&args[0], seq)?),
                            Box::new(Expr::LitF32(1.0)),
                        ))
                    } else {
                        check_arity(2)?;
                        Ok(Expr::Where(
                            Box::new(parse_sub(&args[0], seq)?),
                            Box::new(parse_sub(&args[1], seq)?),
                        ))
                    }
                }
                "to_f32" => {
                    check_arity(1)?;
                    Ok(Expr::ToF32(Box::new(parse_sub(&args[0], seq)?)))
                }
                "to_i32" => {
                    check_arity(1)?;
                    Ok(Expr::ToI32(Box::new(parse_sub(&args[0], seq)?)))
                }
                "to_u32" => {
                    check_arity(1)?;
                    Ok(Expr::ToU32(Box::new(parse_sub(&args[0], seq)?)))
                }
                "unpack_u8" => {
                    check_arity(2)?;
                    let word = parse_sub(&args[0], seq)?;
                    let lane = parse_i64_atom(&args[1], "unpack_u8 lane")?;
                    if !(0..=3).contains(&lane) {
                        return Err(args[1].err(format!(
                            "`unpack_u8` lane must be in 0..=3, got {lane}"
                        )));
                    }
                    Ok(Expr::UnpackU8(Box::new(word), lane as u8))
                }
                "pack_u8x4" => {
                    check_arity(4)?;
                    Ok(Expr::PackU8x4([
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                        Box::new(parse_sub(&args[3], seq)?),
                    ]))
                }
                other => {
                    if let Some((_, def)) = defs.iter().find(|(n, _)| n == other) {
                        if args.len() != def.params.len() {
                            return Err(format!(
                                "macro `{other}` expects {} arguments at {}:{}, got {}",
                                def.params.len(),
                                sp.line,
                                sp.col,
                                args.len()
                            ));
                        }
                        let mut parsed_args = Vec::with_capacity(args.len());
                        for a in args {
                            parsed_args.push(parse_sub(a, seq)?);
                        }
                        if def.params.is_empty() {
                            return Ok(def.body.clone());
                        }
                        let call_id = *seq;
                        *seq += 1;
                        let mut mapping = Vec::with_capacity(def.params.len());
                        let mut bindings = Vec::with_capacity(def.params.len());
                        for (p, arg_e) in def.params.iter().zip(parsed_args) {
                            let fresh = format!("__def{call_id}_{p}");
                            mapping.push((p.clone(), fresh.clone()));
                            bindings.push((fresh, arg_e));
                        }
                        let renamed = alpha_rename_params(&def.body, &mapping, &[]);
                        Ok(Expr::Let(bindings, Box::new(renamed)))
                    } else {
                        Err(format!(
                            "unknown Spec expression operator `{other}` at {}:{}",
                            sp.line, sp.col
                        ))
                    }
                }
            }
        }
    }
}

fn parse_table(body: &[Sexp], sp_line: usize, domains: &[ColDomain]) -> Result<TableSpec, String> {
    if body.len() < 3 {
        return Err(format!(
            "`(table ...)` at line {sp_line} requires name, `(key ...)`, and `(capacity ...)`"
        ));
    }
    let name = body[0].as_atom()?.to_string();
    let mut key_name = "id".to_string();
    let mut key_type = "u32".to_string();
    let mut explicit_key = false;
    let mut capacity: Option<usize> = None;
    let mut grid_2d: Option<(String, String)> = None;
    let mut params: Vec<ParamSpec> = Vec::new();
    let mut columns = Vec::new();

    for item in &body[1..] {
        let list = item.as_list()?;
        let Some(tag) = list.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "key" => {
                if list.len() != 3 {
                    return Err(format!("`(key <name> <type>)` invalid in table `{name}`"));
                }
                if explicit_key {
                    return Err(list[0].err(format!("duplicate `(key ...)` in table `{name}`")));
                }
                let kn = list[1].as_atom()?.to_string();
                if is_reserved_spec_ident(&kn) {
                    return Err(list[1].err(format!(
                        "key name `{kn}` is reserved in table `{name}`"
                    )));
                }
                explicit_key = true;
                key_name = kn;
                key_type = list[2].as_atom()?.to_string();
            }
            "capacity" => {
                if list.len() != 2 {
                    return Err(format!("`(capacity <N>)` invalid in table `{name}`"));
                }
                let cap = parse_usize_atom(&list[1], "capacity")?;
                if cap == 0 || cap > u32::MAX as usize {
                    return Err(list[1].err(format!(
                        "table `{name}` capacity ({cap}) must be in 1..={}",
                        u32::MAX
                    )));
                }
                capacity = Some(cap);
            }
            "grid" => {
                if list.len() != 3 {
                    return Err(format!(
                        "`(grid <width_param> <height_param>)` expects 2 parameter names in table `{name}`"
                    ));
                }
                grid_2d = Some((
                    list[1].as_atom()?.to_string(),
                    list[2].as_atom()?.to_string(),
                ));
            }
            "param" => {
                if list.len() < 4 {
                    return Err(format!(
                        "`(param <name> <type> <default> [(range lo hi)])` invalid in table `{name}`"
                    ));
                }
                let p_name = list[1].as_atom()?.to_string();
                if is_reserved_spec_ident(&p_name) {
                    return Err(list[1].err(format!(
                        "param name `{p_name}` is reserved in table `{name}`"
                    )));
                }
                if params.iter().any(|p| p.name == p_name) {
                    return Err(list[1].err(format!(
                        "duplicate param `{p_name}` in table `{name}`"
                    )));
                }
                let ty = ScalarType::parse(list[2].as_atom()?);
                if !ty.is_hot_32bit() {
                    return Err(format!(
                        "param `{p_name}` in table `{name}` must be `f32`, `i32`, or `u32`"
                    ));
                }
                let default_bits = match ty {
                    ScalarType::F32 => parse_f32_finite_atom(&list[3], "param default")?.to_bits(),
                    ScalarType::I32 => {
                        let v = parse_i64_atom(&list[3], "param default")?;
                        if v < i32::MIN as i64 || v > i32::MAX as i64 {
                            return Err(list[3].err(format!(
                                "i32 param `{p_name}` default {v} out of range ({}..={})",
                                i32::MIN,
                                i32::MAX
                            )));
                        }
                        (v as i32) as u32
                    }
                    ScalarType::U32 => {
                        let v = parse_i64_atom(&list[3], "param default")?;
                        if v < 0 || v > u32::MAX as i64 {
                            return Err(list[3].err(format!(
                                "u32 param `{p_name}` default {v} out of range (0..={})",
                                u32::MAX
                            )));
                        }
                        v as u32
                    }
                    _ => 0,
                };
                if p_name == key_name {
                    return Err(list[1].err(format!(
                        "param name `{p_name}` collides with key `{key_name}` in table `{name}`"
                    )));
                }
                if columns.iter().any(|c: &ColumnSpec| c.name == p_name) {
                    return Err(list[1].err(format!(
                        "param name `{p_name}` collides with column `{p_name}` in table `{name}`"
                    )));
                }
                let mut range = None;
                let mut int_range = None;
                for attr in &list[4..] {
                    let attr_items = attr.expect_tagged_list("range")?;
                    if attr_items.len() != 2 {
                        return Err(format!(
                            "`(range <lo> <hi>)` expects 2 bounds on param `{p_name}`"
                        ));
                    }
                    if range.is_some() {
                        return Err(format!("duplicate `(range ...)` on param `{p_name}`"));
                    }
                    if ty.is_integer() {
                        let lo = parse_i64_atom(&attr_items[0], "range lo")?;
                        let hi = parse_i64_atom(&attr_items[1], "range hi")?;
                        let (min_a, max_a) = if ty == ScalarType::I32 {
                            (i32::MIN as i64, i32::MAX as i64)
                        } else {
                            (0, u32::MAX as i64)
                        };
                        let (lo, hi) = validate_int_range_bounds(
                            lo,
                            hi,
                            min_a,
                            max_a,
                            if ty == ScalarType::I32 { "i32" } else { "u32" },
                            &format!("param `{p_name}`"),
                        )?;
                        int_range = Some((lo, hi));
                        range = Some((lo as f32, hi as f32));
                    } else {
                        let lo = parse_f32_finite_atom(&attr_items[0], "range lo")?;
                        let hi = parse_f32_finite_atom(&attr_items[1], "range hi")?;
                        let (lo, hi) = validate_f32_range(lo, hi, &format!("param `{p_name}`"))?;
                        range = Some((lo, hi));
                    }
                }
                match ty {
                    ScalarType::I32 => {
                        if let Some((lo, hi)) = int_range {
                            let dv = (default_bits as i32) as i64;
                            if dv < lo || dv > hi {
                                return Err(list[3].err(format!(
                                    "i32 param `{p_name}` default {dv} outside declared range [{lo}, {hi}]"
                                )));
                            }
                        }
                    }
                    ScalarType::U32 => {
                        if let Some((lo, hi)) = int_range {
                            let dv = default_bits as i64;
                            if dv < lo || dv > hi {
                                return Err(list[3].err(format!(
                                    "u32 param `{p_name}` default {dv} outside declared range [{lo}, {hi}]"
                                )));
                            }
                        }
                    }
                    ScalarType::F32 => {
                        if let Some((lo, hi)) = range {
                            let dv = f32::from_bits(default_bits);
                            if dv < lo || dv > hi {
                                return Err(list[3].err(format!(
                                    "f32 param `{p_name}` default {dv} outside declared range [{lo}, {hi}]"
                                )));
                            }
                        }
                    }
                    _ => {}
                }
                params.push(ParamSpec {
                    name: p_name,
                    ty,
                    default_bits,
                    range,
                    int_range,
                });
            }
            "col" | "column" => {
                if list.len() < 3 {
                    return Err(format!("`(col <name> <type> ...)` invalid in table `{name}`"));
                }
                let col_name = list[1].as_atom()?.to_string();
                if is_reserved_spec_ident(&col_name) {
                    return Err(list[1].err(format!(
                        "column name `{col_name}` is reserved in table `{name}`"
                    )));
                }
                if columns.iter().any(|c: &ColumnSpec| c.name == col_name) {
                    return Err(list[1].err(format!(
                        "duplicate column `{col_name}` in table `{name}`"
                    )));
                }
                if col_name == key_name {
                    return Err(list[1].err(format!(
                        "column name `{col_name}` collides with key `{key_name}` in table `{name}`"
                    )));
                }
                if params.iter().any(|p: &ParamSpec| p.name == col_name) {
                    return Err(list[1].err(format!(
                        "column name `{col_name}` collides with param `{col_name}` in table `{name}`"
                    )));
                }
                let ty = ScalarType::parse(list[2].as_atom()?);
                let mut range = None;
                let mut int_range = None;
                let mut saw_range = false;
                let mut domain: Option<ColDomain> = None;
                for attr in &list[3..] {
                    let attr_list = attr.as_list()?;
                    let attr_tag = attr_list
                        .first()
                        .ok_or_else(|| attr.err(format!("empty column attribute on `{col_name}`")))?
                        .as_atom()?;
                    match attr_tag {
                        "range" => {
                            if saw_range {
                                return Err(attr.err(format!(
                                    "duplicate `(range ...)` attribute on column `{col_name}`"
                                )));
                            }
                            let attr_items = &attr_list[1..];
                            if attr_items.len() != 2 {
                                return Err(attr.err(format!(
                                    "`(range <lo> <hi>)` expects 2 bounds on `{col_name}`"
                                )));
                            }
                            if !ty.is_integer() && ty != ScalarType::F32 {
                                return Err(attr.err(format!(
                                    "`(range ...)` is not valid on `{ty:?}` column `{col_name}`"
                                )));
                            }
                            saw_range = true;
                            if ty.is_integer() {
                                let lo = parse_i64_atom(&attr_items[0], "range lo")?;
                                let hi = parse_i64_atom(&attr_items[1], "range hi")?;
                                let (min_a, max_a) = ty.default_int_range().unwrap_or((i64::MIN, i64::MAX));
                                let (lo, hi) = validate_int_range_bounds(
                                    lo,
                                    hi,
                                    min_a,
                                    max_a,
                                    "integer",
                                    &format!("column `{col_name}`"),
                                )
                                .map_err(|e| attr.err(e))?;
                                int_range = Some((lo, hi));
                                range = Some((lo as f32, hi as f32));
                            } else {
                                let lo = parse_f32_finite_atom(&attr_items[0], "range lo")?;
                                let hi = parse_f32_finite_atom(&attr_items[1], "range hi")?;
                                let (lo, hi) = validate_f32_range(lo, hi, &format!("column `{col_name}`"))
                                    .map_err(|e| attr.err(e))?;
                                range = Some((lo, hi));
                            }
                        }
                        "enum" | "bitflags" => {
                            if domain.is_some() {
                                return Err(attr.err(format!(
                                    "duplicate domain attribute `({attr_tag} ...)` on column `{col_name}`"
                                )));
                            }
                            if attr_list.len() != 2 {
                                return Err(attr.err(format!(
                                    "`({attr_tag} <Name>)` expects 1 domain name on `{col_name}`"
                                )));
                            }
                            if !ty.is_integer() {
                                return Err(attr.err(format!(
                                    "`({attr_tag} ...)` on `{col_name}` requires an integer column"
                                )));
                            }
                            let dom_name = attr_list[1].as_atom()?;
                            let found = find_matching_domain(domains, dom_name, attr_tag, &col_name)
                                .map_err(|e| attr.err(e))?;
                            if let Some((min_a, max_a)) = ty.default_int_range() {
                                let (dlo, dhi) = found.int_bounds();
                                if dlo < min_a || dhi > max_a {
                                    return Err(attr.err(format!(
                                        "domain `{dom_name}` range [{dlo}, {dhi}] does not fit `{ty:?}` column `{col_name}` ({min_a}..={max_a})"
                                    )));
                                }
                            }
                            domain = Some(found.clone());
                        }
                        other => {
                            return Err(attr.err(format!(
                                "unknown attribute `({other} ...)` on column `{col_name}`"
                            )))
                        }
                    }
                }
                if saw_range {
                    if let (Some((lo, hi)), Some(ref dom)) = (int_range, &domain) {
                        let (dlo, dhi) = dom.int_bounds();
                        if lo < dlo || hi > dhi {
                            return Err(list[0].err(format!(
                                "column `{col_name}` `(range {lo} {hi})` conflicts with domain bounds [{dlo}, {dhi}]"
                            )));
                        }
                    }
                }
                if int_range.is_none() {
                    if let Some(ref dom) = domain {
                        let (lo, hi) = dom.int_bounds();
                        int_range = Some((lo, hi));
                        range = Some((lo as f32, hi as f32));
                    } else if let Some((lo, hi)) = ty.default_int_range() {
                        int_range = Some((lo, hi));
                        range = Some((lo as f32, hi as f32));
                    }
                }
                columns.push(ColumnSpec {
                    name: col_name,
                    ty,
                    range,
                    int_range,
                    domain,
                });
            }
            other => {
                return Err(format!(
                    "unknown clause `({other} ...)` inside `(table {name})`"
                ))
            }
        }
    }

    let capacity =
        capacity.ok_or_else(|| format!("missing `(capacity <N>)` in `(table {name})`"))?;
    if capacity == 0 {
        return Err(format!("`(capacity <N>)` in `(table {name})` must be >= 1"));
    }
    if params.iter().any(|p| p.name == key_name) {
        return Err(format!(
            "key name `{key_name}` collides with param `{key_name}` in table `{name}`"
        ));
    }
    if columns.iter().any(|c: &ColumnSpec| c.name == key_name) {
        return Err(format!(
            "key name `{key_name}` collides with column `{key_name}` in table `{name}`"
        ));
    }
    if let Some((ref w_name, ref h_name)) = grid_2d {
        let wp = params.iter().find(|p| &p.name == w_name).ok_or_else(|| {
            format!("`(grid {w_name} {h_name})` in table `{name}`: missing `(param {w_name} i32 ...)`")
        })?;
        let hp = params.iter().find(|p| &p.name == h_name).ok_or_else(|| {
            format!("`(grid {w_name} {h_name})` in table `{name}`: missing `(param {h_name} i32 ...)`")
        })?;
        if wp.ty != ScalarType::I32 || hp.ty != ScalarType::I32 {
            return Err(format!(
                "`(grid {w_name} {h_name})` dimensions in table `{name}` must have type `i32`"
            ));
        }
        let wd = wp.default_i32();
        let hd = hp.default_i32();
        if wd <= 0 || hd <= 0 || (wd as usize).saturating_mul(hd as usize) != capacity {
            return Err(format!(
                "`(grid {w_name} {h_name})` default dimensions ({wd} * {hd}) must be positive and equal table capacity ({capacity})"
            ));
        }
    }
    Ok(TableSpec {
        name,
        key_name,
        key_type,
        capacity,
        grid_2d,
        params,
        columns,
    })
}

fn parse_stencil_2d(
    items: &[Sexp],
    kernel_name: &str,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<Stencil2dSpec, String> {
    let mut axis = StencilAxis::XY;
    let mut radius: Option<(i32, Expr)> = None;
    let mut border = StencilBorder::Reflect101;
    let mut passes = 1usize;
    let mut pass_var: Option<String> = None;
    let mut states: Vec<StencilVarInit> = Vec::new();
    let mut accs: Vec<StencilVarInit> = Vec::new();
    let mut step_lets: Vec<(String, Expr)> = Vec::new();
    let mut step_next: Vec<(String, Expr)> = Vec::new();
    let mut after_pass: Vec<(String, Expr)> = Vec::new();
    let mut commits: Vec<(String, Expr)> = Vec::new();

    let mut pre_passes = 1usize;
    let mut pre_pass_var: Option<String> = None;
    let mut pre_state_names: Vec<String> = Vec::new();
    let mut pre_acc_names: Vec<String> = Vec::new();
    for sub in items {
        let Ok(cl) = sub.as_list() else { continue };
        let Some(tag) = cl.first().and_then(|x| x.as_atom().ok()) else { continue };
        match tag {
            "passes" if cl.len() == 3 => {
                if let Ok(p) = parse_usize_atom(&cl[1], "stencil passes") {
                    pre_passes = p;
                }
                if let Ok(pv) = cl[2].as_atom() {
                    pre_pass_var = Some(pv.to_string());
                }
            }
            "state" => {
                for sv in &cl[1..] {
                    if let Ok(triple) = sv.as_list() {
                        if triple.len() == 3 {
                            if let Ok(nm) = triple[0].as_atom() {
                                pre_state_names.push(nm.to_string());
                            }
                        }
                    }
                }
            }
            "acc" => {
                for av in &cl[1..] {
                    if let Ok(triple) = av.as_list() {
                        if triple.len() == 3 {
                            if let Ok(nm) = triple[0].as_atom() {
                                pre_acc_names.push(nm.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut pass_bound: Vec<String> = pre_state_names.clone();
    if let Some(ref pv) = pre_pass_var {
        pass_bound.push(pv.clone());
    }
    let mut acc_bound: Vec<String> = pass_bound.clone();
    acc_bound.extend(pre_acc_names.iter().cloned());
    let mut commit_bound: Vec<String> = pre_state_names.clone();
    if pre_passes == 1 {
        commit_bound.extend(pre_acc_names.iter().cloned());
    }

    for sub in items {
        let cl = sub.as_list()?;
        let Some(tag) = cl.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "axis" => {
                if cl.len() != 2 {
                    return Err(format!("`(axis xy|x|y)` invalid in kernel `{kernel_name}`"));
                }
                axis = match cl[1].as_atom()? {
                    "xy" => StencilAxis::XY,
                    "x" | "h" => StencilAxis::X,
                    "y" | "v" => StencilAxis::Y,
                    other => {
                        return Err(format!(
                            "unknown stencil axis `{other}` in kernel `{kernel_name}` (expected `xy`, `x`, or `y`)"
                        ))
                    }
                };
            }
            "radius" => {
                if cl.len() != 3 {
                    return Err(format!(
                        "`(radius <max_r> <radius_expr>)` expects 2 arguments in kernel `{kernel_name}`"
                    ));
                }
                let max_r_i64 = parse_i64_atom(&cl[1], "stencil max_radius")?;
                if !(0..=1024).contains(&max_r_i64) {
                    return Err(format!(
                        "stencil `max_radius` ({max_r_i64}) in kernel `{kernel_name}` must be in `0..=1024`"
                    ));
                }
                let max_r = max_r_i64 as i32;
                radius = Some((
                    max_r,
                    parse_expr_with_defs_scoped(&cl[2], defs, domain_consts, &[], seq)?,
                ));
            }
            "border" => {
                if cl.len() != 2 {
                    return Err(format!(
                        "`(border reflect101|clamp|zero)` invalid in kernel `{kernel_name}`"
                    ));
                }
                border = match cl[1].as_atom()? {
                    "reflect101" => StencilBorder::Reflect101,
                    "clamp" => StencilBorder::Clamp,
                    "zero" => StencilBorder::Zero,
                    other => {
                        return Err(format!(
                            "unknown stencil border `{other}` in kernel `{kernel_name}`"
                        ))
                    }
                };
            }
            "passes" => {
                if cl.len() != 3 {
                    return Err(format!(
                        "`(passes <count> <pass_var>)` expects 2 arguments in kernel `{kernel_name}`"
                    ));
                }
                passes = parse_usize_atom(&cl[1], "stencil passes")?;
                if passes == 0 || passes > 64 {
                    return Err(format!(
                        "stencil `passes` ({passes}) in kernel `{kernel_name}` must be in `1..=64`"
                    ));
                }
                pass_var = Some(cl[2].as_atom()?.to_string());
            }
            "state" => {
                for sv in &cl[1..] {
                    let triple = sv.as_list()?;
                    if triple.len() != 3 {
                        return Err(format!(
                            "`(state (<name> <type> <init>) ...)` invalid in kernel `{kernel_name}`"
                        ));
                    }
                    let ty = ScalarType::parse(triple[1].as_atom()?);
                    if !ty.is_hot_32bit() {
                        return Err(format!(
                            "stencil state `{}` must be `f32`, `i32`, or `u32`",
                            triple[0].as_atom()?
                        ));
                    }
                    states.push(StencilVarInit {
                        name: triple[0].as_atom()?.to_string(),
                        ty,
                        init: parse_expr_with_defs_scoped(
                            &triple[2],
                            defs,
                            domain_consts,
                            &[],
                            seq,
                        )?,
                    });
                }
            }
            "acc" => {
                for av in &cl[1..] {
                    let triple = av.as_list()?;
                    if triple.len() != 3 {
                        return Err(format!(
                            "`(acc (<name> <type> <init>) ...)` invalid in kernel `{kernel_name}`"
                        ));
                    }
                    let ty = ScalarType::parse(triple[1].as_atom()?);
                    if !ty.is_hot_32bit() {
                        return Err(format!(
                            "stencil acc `{}` must be `f32`, `i32`, or `u32`",
                            triple[0].as_atom()?
                        ));
                    }
                    accs.push(StencilVarInit {
                        name: triple[0].as_atom()?.to_string(),
                        ty,
                        init: parse_expr_with_defs_scoped(
                            &triple[2],
                            defs,
                            domain_consts,
                            &pass_bound,
                            seq,
                        )?,
                    });
                }
            }
            "step" => {
                let mut step_bound = acc_bound.clone();
                step_bound.push("dx".to_string());
                step_bound.push("dy".to_string());
                for st_item in &cl[1..] {
                    let sl = st_item.as_list()?;
                    let st_tag = sl
                        .first()
                        .ok_or_else(|| format!("empty form inside `(step ...)` in `{kernel_name}`"))?
                        .as_atom()?;
                    match st_tag {
                        "let" => {
                            if sl.len() != 3 {
                                return Err(format!(
                                    "`(let <var> <expr>)` inside stencil `step` expects 2 arguments in `{kernel_name}`"
                                ));
                            }
                            let lname = sl[1].as_atom()?.to_string();
                            let lexpr = parse_expr_with_defs_scoped(
                                &sl[2],
                                defs,
                                domain_consts,
                                &step_bound,
                                seq,
                            )?;
                            if !step_bound.iter().any(|b| b == &lname) {
                                step_bound.push(lname.clone());
                            }
                            step_lets.push((lname, lexpr));
                        }
                        "next" => {
                            for nx in &sl[1..] {
                                let pair = nx.as_list()?;
                                if pair.len() != 2 {
                                    return Err(format!(
                                        "`(next (<acc> <expr>) ...)` invalid in `{kernel_name}`"
                                    ));
                                }
                                step_next.push((
                                    pair[0].as_atom()?.to_string(),
                                    parse_expr_with_defs_scoped(
                                        &pair[1],
                                        defs,
                                        domain_consts,
                                        &step_bound,
                                        seq,
                                    )?,
                                ));
                            }
                        }
                        other => {
                            return Err(format!(
                                "unknown stencil step clause `({other} ...)` in `{kernel_name}`"
                            ))
                        }
                    }
                }
            }
            "after_pass" => {
                for ap in &cl[1..] {
                    let pair = ap.as_list()?;
                    if pair.len() != 2 {
                        return Err(format!(
                            "`(after_pass (<state> <expr>) ...)` invalid in `{kernel_name}`"
                        ));
                    }
                    after_pass.push((
                        pair[0].as_atom()?.to_string(),
                        parse_expr_with_defs_scoped(
                            &pair[1],
                            defs,
                            domain_consts,
                            &acc_bound,
                            seq,
                        )?,
                    ));
                }
            }
            "commit" => {
                for cm in &cl[1..] {
                    let ul = cm.as_list()?;
                    if ul.len() != 3 || ul[0].as_atom()? != "update" {
                        return Err(format!(
                            "`(commit (update <col> <expr>) ...)` invalid in `{kernel_name}`"
                        ));
                    }
                    commits.push((
                        ul[1].as_atom()?.to_string(),
                        parse_expr_with_defs_scoped(
                            &ul[2],
                            defs,
                            domain_consts,
                            &commit_bound,
                            seq,
                        )?,
                    ));
                }
            }
            other => {
                return Err(format!(
                    "unknown `(stencil_2d ...)` clause `({other} ...)` in `{kernel_name}`"
                ))
            }
        }
    }

    let (max_radius, radius_expr) = radius.ok_or_else(|| {
        format!("`(stencil_2d ...)` in kernel `{kernel_name}` requires `(radius <max_r> <expr>)`")
    })?;
    if accs.is_empty() {
        return Err(format!(
            "`(stencil_2d ...)` in kernel `{kernel_name}` requires at least one `(acc ...)`"
        ));
    }
    if step_next.len() != accs.len()
        || !accs
            .iter()
            .zip(step_next.iter())
            .all(|(a, (n, _))| a.name == *n)
    {
        return Err(format!(
            "`(next ...)` in `(stencil_2d ...)` of kernel `{kernel_name}` must update every `acc` in declaration order"
        ));
    }
    if states.is_empty() && !after_pass.is_empty() {
        return Err(format!(
            "`(after_pass ...)` in `(stencil_2d ...)` of kernel `{kernel_name}` requires matching `(state ...)` declarations"
        ));
    }
    if (!after_pass.is_empty() || (passes > 1 && !states.is_empty()))
        && (after_pass.len() != states.len()
            || !states
                .iter()
                .zip(after_pass.iter())
                .all(|(s, (n, _))| s.name == *n))
    {
        return Err(format!(
            "`(after_pass ...)` in `(stencil_2d ...)` of kernel `{kernel_name}` must update every `state` in declaration order"
        ));
    }
    if commits.is_empty() {
        return Err(format!(
            "`(stencil_2d ...)` in kernel `{kernel_name}` requires at least one `(commit (update ...))`"
        ));
    }
    let is_multi_pass = passes > 1 || !after_pass.is_empty();
    if is_multi_pass {
        let mut forbidden: Vec<&str> = accs.iter().map(|a| a.name.as_str()).collect();
        if let Some(ref pv) = pass_var {
            forbidden.push(pv.as_str());
        }
        let mut state_names: Vec<String> = states.iter().map(|s| s.name.clone()).collect();
        state_names.sort();
        for (dst, ce) in &commits {
            let mut refs = Vec::new();
            ce.collect_columns_scoped(&state_names, &mut refs);
            for r in refs {
                if forbidden.contains(&r.as_str()) {
                    return Err(format!(
                        "`(commit (update {dst} ...))` in multi-pass `(stencil_2d ...)` of kernel `{kernel_name}` cannot reference per-pass `{r}` (fold it into `(state ...)` via `(after_pass ...)`)"
                    ));
                }
            }
        }
    }
    let built = Stencil2dSpec {
        axis,
        max_radius,
        radius_expr,
        border,
        passes,
        pass_var,
        states,
        accs,
        step_lets,
        step_next,
        after_pass,
        commits,
    };
    let nb_cols = built.neighbor_columns();
    for (dst, _) in &built.commits {
        if nb_cols.iter().any(|nb| nb == dst) {
            return Err(format!(
                "`(stencil_2d ...)` in kernel `{kernel_name}` cannot write in-place to neighbor-read column `{dst}` (use separate source/destination columns)"
            ));
        }
    }
    Ok(built)
}

fn parse_equivalence(clauses: &[Sexp]) -> Result<EquivalencePolicy, String> {
    let mut exact: Option<bool> = None;
    let mut max_abs: Option<f64> = None;
    let mut max_ulp: Option<u32> = None;
    let mut forbid_nan_inf: Option<bool> = None;

    for c in clauses {
        let items = c.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "exact_bits" => {
                if exact.is_some() {
                    return Err("duplicate `exact_bits` in `(equivalence ...)`".to_string());
                }
                let val = match items.len() {
                    1 => true,
                    2 => parse_bool_atom(&items[1], "exact_bits")?,
                    _ => return Err("`(exact_bits [<bool>])` expects 0 or 1 bool".to_string()),
                };
                exact = Some(val);
            }
            "max_abs_err" => {
                if items.len() != 2 {
                    return Err("`(max_abs_err <float>)` expects 1 value".to_string());
                }
                if max_abs.is_some() {
                    return Err("duplicate `max_abs_err` in `(equivalence ...)`".to_string());
                }
                let v = parse_f64_finite_nonneg_str(items[1].as_atom()?, "`max_abs_err`")?;
                max_abs = Some(v);
            }
            "max_ulp" => {
                if items.len() != 2 {
                    return Err("`(max_ulp <u32>)` expects 1 integer".to_string());
                }
                if max_ulp.is_some() {
                    return Err("duplicate `max_ulp` in `(equivalence ...)`".to_string());
                }
                let v = items[1]
                    .as_atom()?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid `max_ulp`: {e}"))?;
                max_ulp = Some(v);
            }
            "forbid_nan_inf" => {
                if items.len() != 2 {
                    return Err("`(forbid_nan_inf <bool>)` expects 1 bool".to_string());
                }
                if forbid_nan_inf.is_some() {
                    return Err("duplicate `forbid_nan_inf` in `(equivalence ...)`".to_string());
                }
                forbid_nan_inf = Some(parse_bool_atom(&items[1], "forbid_nan_inf")?);
            }
            other => return Err(format!("unknown equivalence policy attribute `{other}`")),
        }
    }

    if exact == Some(true)
        && (max_abs.is_some() || max_ulp.is_some() || forbid_nan_inf == Some(false))
    {
        return Err(
            "`(equivalence (exact_bits ...))` cannot be combined with `max_abs_err`, `max_ulp`, or `(forbid_nan_inf false)`"
                .to_string(),
        );
    }
    if max_abs.is_some() && max_ulp.is_some() {
        return Err(
            "`(equivalence ...)` cannot combine `max_abs_err` and `max_ulp`".to_string(),
        );
    }
    if exact == Some(false) && max_abs.is_none() && max_ulp.is_none() {
        return Err(
            "`(equivalence (exact_bits false))` requires `max_abs_err` or `max_ulp`".to_string(),
        );
    }
    let forbid_nan = forbid_nan_inf.unwrap_or(true);
    if exact == Some(true) {
        Ok(EquivalencePolicy::ExactBits)
    } else if let Some(ulp) = max_ulp {
        Ok(EquivalencePolicy::MaxUlp {
            max_ulp: ulp,
            forbid_nan_inf: forbid_nan,
        })
    } else if let Some(abs) = max_abs {
        Ok(EquivalencePolicy::MaxAbsErr {
            max_abs_err: abs,
            forbid_nan_inf: forbid_nan,
        })
    } else {
        Ok(EquivalencePolicy::ExactBits)
    }
}

fn parse_kernel(
    body: &[Sexp],
    default_table: Option<&str>,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<KernelSpec, String> {
    if body.len() < 2 {
        return Err("`(kernel <name> ...)` requires a name and body".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut table: Option<String> = default_table.map(str::to_string);
    let mut equivalence = EquivalencePolicy::ExactBits;
    let mut reduce: Option<(ReduceOp, Expr)> = None;
    let mut extra_reduces: Vec<(ReduceOp, Expr)> = Vec::new();
    let mut updates: Vec<(String, Expr)> = Vec::new();
    let mut scans: Vec<ScanSpec> = Vec::new();
    let mut compacts: Vec<CompactSpec> = Vec::new();
    let mut stencils: Vec<Stencil2dSpec> = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "table" => {
                if items.len() != 2 {
                    return Err(format!("`(table <TableName>)` invalid in kernel `{name}`"));
                }
                table = Some(items[1].as_atom()?.to_string());
            }
            "returns" => {}
            "equivalence" => {
                equivalence = parse_equivalence(&items[1..])?;
            }
            "reduce" => {
                if items.len() != 3 {
                    return Err(format!(
                        "`(reduce add|min|max|count <expr>)` expects 2 arguments in kernel `{name}`"
                    ));
                }
                let red_op = match items[1].as_atom()? {
                    "add" | "sum" => ReduceOp::Add,
                    "min" => ReduceOp::Min,
                    "max" => ReduceOp::Max,
                    "count" => ReduceOp::Count,
                    other => {
                        return Err(format!(
                            "unsupported reduction op `{other}` in kernel `{name}` (expected add, min, max, or count)"
                        ))
                    }
                };
                let parsed = parse_expr_with_defs(&items[2], defs, domain_consts, seq)?;
                let normalized = if red_op == ReduceOp::Count {
                    match parsed {
                        Expr::Where(cond, _) => Expr::Where(cond, Box::new(Expr::LitF32(1.0))),
                        cond => Expr::Where(Box::new(cond), Box::new(Expr::LitF32(1.0))),
                    }
                } else {
                    parsed
                };
                if reduce.is_none() {
                    reduce = Some((red_op, normalized));
                } else {
                    extra_reduces.push((red_op, normalized));
                }
            }
            "update" => {
                if items.len() != 3 {
                    return Err(clause.err(format!(
                        "`(update <col> <expr>)` expects column and expression in kernel `{name}`"
                    )));
                }
                let col = items[1].as_atom()?.to_string();
                let expr = parse_expr_with_defs(&items[2], defs, domain_consts, seq)?;
                updates.push((col, expr));
            }
            "scan" => {
                if items.len() != 5 {
                    return Err(format!(
                        "`(scan exclusive|inclusive add|min|max|count <dst_col> <expr>)` expects 4 arguments in kernel `{name}`"
                    ));
                }
                let mode = match items[1].as_atom()? {
                    "exclusive" => ScanMode::Exclusive,
                    "inclusive" => ScanMode::Inclusive,
                    other => {
                        return Err(format!(
                            "unsupported scan mode `{other}` in kernel `{name}` (expected `exclusive` or `inclusive`)"
                        ))
                    }
                };
                let op = match items[2].as_atom()? {
                    "add" | "sum" => ReduceOp::Add,
                    "min" => ReduceOp::Min,
                    "max" => ReduceOp::Max,
                    "count" => ReduceOp::Count,
                    other => {
                        return Err(format!(
                            "unsupported scan op `{other}` in kernel `{name}` (expected add, min, max, or count)"
                        ))
                    }
                };
                let dst_col = items[3].as_atom()?.to_string();
                let parsed = parse_expr_with_defs(&items[4], defs, domain_consts, seq)?;
                let expr = if op == ReduceOp::Count {
                    let cond = match parsed {
                        Expr::Where(c, _) => *c,
                        c => c,
                    };
                    Expr::If(
                        Box::new(cond),
                        Box::new(Expr::LitInt(1)),
                        Box::new(Expr::LitInt(0)),
                    )
                } else {
                    parsed
                };
                scans.push(ScanSpec {
                    mode,
                    op,
                    dst_col,
                    expr,
                });
            }
            "compact" => {
                if items.len() != 3 {
                    return Err(format!(
                        "`(compact <dst_col> <pred_expr>)` expects destination column and predicate in kernel `{name}`"
                    ));
                }
                let dst_col = items[1].as_atom()?.to_string();
                let pred = parse_expr_with_defs(&items[2], defs, domain_consts, seq)?;
                compacts.push(CompactSpec { dst_col, pred });
            }
            "stencil_2d" => {
                stencils.push(parse_stencil_2d(&items[1..], &name, defs, domain_consts, seq)?);
            }
            _ => {
                return Err(format!(
                    "unknown clause `({tag} ...)` in `(kernel {name})`"
                ));
            }
        }
    }

    let table = table.ok_or_else(|| format!("kernel `{name}` must bind a `(table <Name>)`"))?;

    let mut written_cols: Vec<&str> = Vec::new();
    for (u_col, _) in &updates {
        if written_cols.contains(&u_col.as_str()) {
            return Err(format!(
                "duplicate write to column `{u_col}` in kernel `{name}`"
            ));
        }
        written_cols.push(u_col.as_str());
    }
    for s in &scans {
        if written_cols.contains(&s.dst_col.as_str()) {
            return Err(format!(
                "duplicate write to column `{}` across update/scan/compact in kernel `{name}`",
                s.dst_col
            ));
        }
        written_cols.push(s.dst_col.as_str());
    }
    for c in &compacts {
        if written_cols.contains(&c.dst_col.as_str()) {
            return Err(format!(
                "duplicate write to column `{}` across update/scan/compact in kernel `{name}`",
                c.dst_col
            ));
        }
        written_cols.push(c.dst_col.as_str());
    }
    if !stencils.is_empty()
        && (stencils.len() > 1
            || reduce.is_some()
            || !updates.is_empty()
            || !scans.is_empty()
            || !compacts.is_empty())
    {
        return Err(format!(
            "kernel `{name}` with `(stencil_2d ...)` must be a standalone 2D stencil pass"
        ));
    }
    for st in &stencils {
        for (dst, _) in &st.commits {
            if written_cols.contains(&dst.as_str()) {
                return Err(format!(
                    "duplicate write to column `{dst}` in `(stencil_2d ...)` of kernel `{name}`"
                ));
            }
            written_cols.push(dst.as_str());
        }
    }

    // Ensure Phase-B `scan` / `compact` expressions do not depend on `compact` destination
    // columns or another `scan`'s destination column within the same synchronous step.
    for s in &scans {
        let mut s_refs = Vec::new();
        s.expr.collect_columns(&mut s_refs);
        for r in &s_refs {
            if compacts.iter().any(|c| &c.dst_col == r) {
                return Err(format!(
                    "scan `{}` in kernel `{name}` cannot read compact output column `{r}` in the same step",
                    s.dst_col
                ));
            }
            if scans.iter().any(|other| &other.dst_col == r && other.dst_col != s.dst_col) {
                return Err(format!(
                    "scan `{}` in kernel `{name}` cannot read sibling scan output column `{r}` in the same step",
                    s.dst_col
                ));
            }
        }
    }
    for c in &compacts {
        let mut c_refs = Vec::new();
        c.pred.collect_columns(&mut c_refs);
        for r in &c_refs {
            if compacts.iter().any(|other| &other.dst_col == r) {
                return Err(format!(
                    "compact `{}` in kernel `{name}` cannot read compact output column `{r}` in the same step",
                    c.dst_col
                ));
            }
            if scans.iter().any(|s| &s.dst_col == r) {
                return Err(format!(
                    "compact `{}` in kernel `{name}` cannot read scan output column `{r}` in the same step",
                    c.dst_col
                ));
            }
        }
    }

    if usize::from(reduce.is_some()) + extra_reduces.len() > 8 {
        return Err(format!(
            "kernel `{name}` exceeds maximum of 8 reductions (`ERMINEA_MAX_REDUCES`)"
        ));
    }
    let built_kernel = KernelSpec {
        name: name.clone(),
        table,
        equivalence,
        reduce,
        extra_reduces,
        updates,
        scans,
        compacts,
        stencils,
    };
    let (lkp_cols, _) = built_kernel.lookup_info();
    for lc in &lkp_cols {
        if built_kernel.is_column_mutated(lc) {
            return Err(format!(
                "kernel `{name}` cannot `(lookup ...)` column `{lc}` while mutating `{lc}` in the same kernel (use separate source/destination columns)"
            ));
        }
    }
    Ok(built_kernel)
}

fn parse_protocol_val(sexp: &Sexp, proto_name: &str) -> Result<ProtocolValExpr, String> {
    let a = sexp.as_atom()?;
    match a {
        "mixed_slot_epoch" => Ok(ProtocolValExpr::MixedSlotEpoch),
        "active_epoch" => Ok(ProtocolValExpr::ActiveEpoch),
        "stale" => Ok(ProtocolValExpr::StaleSentinel),
        "free_slots" => Ok(ProtocolValExpr::FreeSlots),
        "inflight_slots" => Ok(ProtocolValExpr::InFlightSlots),
        "ready_slots" => Ok(ProtocolValExpr::ReadySlots),
        other => parse_i64_literal_str(other)
            .map(ProtocolValExpr::IntLit)
            .ok_or_else(|| {
                format!("unknown protocol value `{other}` in `{proto_name}`")
            }),
    }
}

fn parse_protocol_pred(sexp: &Sexp, proto_name: &str) -> Result<ProtocolPred, String> {
    match sexp {
        Sexp::Atom(a, _) => match a.as_str() {
            "true" => Ok(ProtocolPred::True),
            "false" => Ok(ProtocolPred::False),
            other => Err(format!(
                "unknown protocol predicate atom `{other}` in `{proto_name}`"
            )),
        },
        Sexp::List(items, sp) => {
            let Some(head) = items.first().and_then(|x| x.as_atom().ok()) else {
                return Err(format!(
                    "expected protocol predicate operator at {}:{} in `{proto_name}`",
                    sp.line, sp.col
                ));
            };
            match head {
                "not" if items.len() == 2 => {
                    Ok(ProtocolPred::Not(Box::new(parse_protocol_pred(&items[1], proto_name)?)))
                }
                "and" if items.len() >= 2 => {
                    let mut ps = Vec::with_capacity(items.len() - 1);
                    for it in &items[1..] {
                        ps.push(parse_protocol_pred(it, proto_name)?);
                    }
                    Ok(ProtocolPred::And(ps))
                }
                "or" if items.len() >= 2 => {
                    let mut ps = Vec::with_capacity(items.len() - 1);
                    for it in &items[1..] {
                        ps.push(parse_protocol_pred(it, proto_name)?);
                    }
                    Ok(ProtocolPred::Or(ps))
                }
                "=>" | "implies" if items.len() == 3 => Ok(ProtocolPred::Implies(
                    Box::new(parse_protocol_pred(&items[1], proto_name)?),
                    Box::new(parse_protocol_pred(&items[2], proto_name)?),
                )),
                "=" | "==" | "!=" | "<" | "<=" | ">" | ">=" if items.len() == 3 => {
                    let op = match head {
                        "=" | "==" => RelOp::Eq,
                        "!=" => RelOp::Ne,
                        "<" => RelOp::Lt,
                        "<=" => RelOp::Le,
                        ">" => RelOp::Gt,
                        ">=" => RelOp::Ge,
                        _ => unreachable!(),
                    };
                    Ok(ProtocolPred::Cmp(
                        op,
                        parse_protocol_val(&items[1], proto_name)?,
                        parse_protocol_val(&items[2], proto_name)?,
                    ))
                }
                other => Err(format!(
                    "unknown or malformed protocol predicate `({other} ...)` in `{proto_name}` at {}:{}",
                    sp.line, sp.col
                )),
            }
        }
    }
}

fn parse_protocol(body: &[Sexp]) -> Result<DeclarativeProtocolSpec, String> {
    if body.is_empty() {
        return Err("`(protocol <Name> ...)` requires a name".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut slots = 2usize;
    let mut max_epoch = 2u8;
    let mut enforce_epoch_guard = true;
    let mut always = Vec::new();
    let mut never = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "slots" => {
                if items.len() != 2 {
                    return Err(format!("`(slots N)` expects 1 argument in `{name}`"));
                }
                slots = parse_usize_atom(&items[1], "protocol slots")?;
                if !(1..=16).contains(&slots) {
                    return Err(format!(
                        "protocol `{name}` slots={slots} out of valid range 1..=16"
                    ));
                }
            }
            "max_epoch" => {
                if items.len() != 2 {
                    return Err(format!("`(max_epoch N)` expects 1 argument in `{name}`"));
                }
                let ep = parse_usize_atom(&items[1], "protocol max_epoch")?;
                if !(1..=255).contains(&ep) {
                    return Err(format!("protocol `{name}` max_epoch={ep} must be in 1..=255"));
                }
                max_epoch = ep as u8;
            }
            "epoch_guard" => {
                if items.len() != 2 {
                    return Err(format!("`(epoch_guard true|false)` expects 1 argument in `{name}`"));
                }
                enforce_epoch_guard = parse_bool_atom(&items[1], "epoch_guard")?;
            }
            "always" => {
                if items.len() != 2 {
                    return Err(format!("`(always <pred>)` expects 1 predicate in `{name}`"));
                }
                always.push(parse_protocol_pred(&items[1], &name)?);
            }
            "never" => {
                if items.len() != 2 {
                    return Err(format!("`(never <pred>)` expects 1 predicate in `{name}`"));
                }
                never.push(parse_protocol_pred(&items[1], &name)?);
            }
            other => {
                return Err(format!(
                    "unknown protocol clause `({other} ...)` in `{name}`"
                ))
            }
        }
    }

    Ok(DeclarativeProtocolSpec {
        name,
        slots,
        max_epoch,
        enforce_epoch_guard,
        always,
        never,
    })
}

fn subst_sexp_template(node: &Sexp, bindings: &[(String, Sexp)], shadowed: &[String]) -> Sexp {
    match node {
        Sexp::Atom(a, sp) => {
            if !shadowed.iter().any(|s| s == a) {
                if let Some((_, rep)) = bindings.iter().find(|(p, _)| p == a) {
                    return rep.clone();
                }
            }
            Sexp::Atom(a.clone(), *sp)
        }
        Sexp::List(items, sp) => {
            if let Some(Sexp::Atom(head, _)) = items.first() {
                if head == "let" && items.len() == 3 {
                    if let Sexp::List(blist, bsp) = &items[1] {
                        let mut local_shadow = shadowed.to_vec();
                        let mut new_blist = Vec::with_capacity(blist.len());
                        for b in blist {
                            if let Sexp::List(pair, psp) = b {
                                if pair.len() == 2 {
                                    let new_rhs =
                                        subst_sexp_template(&pair[1], bindings, &local_shadow);
                                    if let Ok(vn) = pair[0].as_atom() {
                                        local_shadow.push(vn.to_string());
                                    }
                                    new_blist.push(Sexp::List(
                                        vec![pair[0].clone(), new_rhs],
                                        *psp,
                                    ));
                                    continue;
                                }
                            }
                            new_blist.push(subst_sexp_template(b, bindings, &local_shadow));
                        }
                        let new_body = subst_sexp_template(&items[2], bindings, &local_shadow);
                        return Sexp::List(
                            vec![
                                items[0].clone(),
                                Sexp::List(new_blist, *bsp),
                                new_body,
                            ],
                            *sp,
                        );
                    }
                }
            }
            Sexp::List(
                items
                    .iter()
                    .map(|it| subst_sexp_template(it, bindings, shadowed))
                    .collect(),
                *sp,
            )
        }
    }
}

fn parse_pipeline(body: &[Sexp], default_table: Option<&str>) -> Result<PipelineSpec, String> {
    if body.len() < 2 {
        return Err("`(pipeline <name> (table <T>) (steps <k1> ...))` requires a name and steps".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut table = default_table.map(str::to_string);
    let mut steps = Vec::new();
    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "table" => {
                if items.len() != 2 {
                    return Err(clause.err(format!("`(table <T>)` invalid in pipeline `{name}`")));
                }
                table = Some(items[1].as_atom()?.to_string());
            }
            "steps" => {
                if items.len() < 2 {
                    return Err(clause.err(format!("`(steps <k1> ...)` in pipeline `{name}` must list at least 1 kernel")));
                }
                for s in &items[1..] {
                    steps.push(s.as_atom()?.to_string());
                }
            }
            other => {
                return Err(clause.err(format!("unknown clause `({other} ...)` in `(pipeline {name})`")))
            }
        }
    }
    let table = table
        .ok_or_else(|| body[0].err(format!("pipeline `{name}` must bind a `(table <Name>)`")))?;
    if steps.is_empty() {
        return Err(body[0].err(format!("pipeline `{name}` requires a `(steps ...)` clause")));
    }
    Ok(PipelineSpec { name, table, steps })
}

fn parse_spec_from_root_and_context(
    root: &Sexp,
    root_label: &str,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
) -> Result<SpecModule, String> {
    let body = root.expect_tagged_list("spec")?;
    if body.is_empty() {
        return Err(root.err("`(spec <name> ...)` requires a module name"));
    }
    let name = body[0].as_atom()?.to_string();

    let mut spliced = Vec::new();
    collect_spliced_decls(&body[1..], root_label, base_dir, active_stack, &mut spliced)?;

    let mut domains: Vec<ColDomain> = Vec::new();
    let mut domain_consts: Vec<(String, u64)> = Vec::new();
    for (origin, decl) in &spliced {
        let wrap = |err: String| -> String {
            if origin != root_label {
                format!("in included `{origin}`: {err}")
            } else {
                err
            }
        };
        let items = decl.as_list().map_err(wrap)?;
        let Some(head) = items.first() else {
            continue;
        };
        let tag = head.as_atom().map_err(wrap)?;
        if tag == "enum" || tag == "bitflags" {
            let dom = parse_domain_decl(tag, &items[1..], head.span()).map_err(wrap)?;
            if domains.iter().any(|d| d.name() == dom.name()) {
                return Err(wrap(head.err(format!("duplicate domain `{}`", dom.name()))));
            }
            for (cname, cval) in dom.const_entries() {
                if domain_consts.iter().any(|(n, _)| n == &cname) {
                    return Err(wrap(head.err(format!("duplicate domain constant `{cname}`"))));
                }
                domain_consts.push((cname, cval));
            }
            domains.push(dom);
        }
    }

    let mut tables = Vec::new();
    let mut states = Vec::new();
    let mut invariants = Vec::new();
    let mut discrete_actions = Vec::new();
    let mut kernels = Vec::new();
    let mut pipelines = Vec::new();
    let mut protocols = Vec::new();
    let mut defs: Vec<(String, PureDef)> = Vec::new();
    let mut templates: Vec<(String, Vec<String>, Vec<Sexp>)> = Vec::new();
    let mut def_seq = 0usize;

    for (origin, decl) in &spliced {
        let wrap = |err: String| -> String {
            if origin != root_label {
                format!("in included `{origin}`: {err}")
            } else {
                err
            }
        };
        let items = decl.as_list().map_err(wrap)?;
        let Some(head) = items.first() else {
            continue;
        };
        let tag = head.as_atom().map_err(wrap)?;
        match tag {
            "enum" | "bitflags" => {}
            "table" => {
                let tbl = parse_table(&items[1..], head.span().line, &domains).map_err(wrap)?;
                if tables.iter().any(|t: &TableSpec| t.name == tbl.name) {
                    return Err(wrap(items[1].err(format!("duplicate table `{}`", tbl.name))));
                }
                tables.push(tbl);
            }
            "state" => {
                let st = parse_state_var(&items[1..]).map_err(wrap)?;
                if is_reserved_spec_ident(&st.name) {
                    return Err(wrap(items[1].err(format!(
                        "state name `{}` is reserved",
                        st.name
                    ))));
                }
                if states.iter().any(|s: &StateVarSpec| s.name == st.name) {
                    return Err(wrap(items[1].err(format!(
                        "duplicate state `{}`",
                        st.name
                    ))));
                }
                states.push(st);
            }
            "invariant" => {
                let default_tbl = tables.first().map(|t| t.name.as_str());
                let state_names: Vec<String> = states.iter().map(|s| s.name.clone()).collect();
                let inv = parse_invariant_with_consts(
                    &items[1..],
                    default_tbl,
                    &domain_consts,
                    &state_names,
                )
                .map_err(wrap)?;
                if invariants.iter().any(|i: &crate::action::InvariantSpec| i.name == inv.name) {
                    return Err(wrap(items[1].err(format!("duplicate invariant `{}`", inv.name))));
                }
                invariants.push(inv);
            }
            "action" => {
                if items.len() < 2 {
                    return Err(wrap(head.err("`(action <name> ...)` requires a name")));
                }
                let has_legacy_clause = items[2..].iter().any(|c| {
                    c.as_list()
                        .ok()
                        .and_then(|l| l.first())
                        .and_then(|f| f.as_list().ok())
                        .and_then(|fl| fl.first())
                        .and_then(|h| h.as_atom().ok())
                        .is_some_and(|kw| matches!(kw, "reads" | "writes" | "guard" | "effect"))
                });
                let has_legacy_param_sig = items.get(2).is_some_and(|c| {
                    c.as_list().ok().is_some_and(|l| {
                        !l.is_empty()
                            && l.iter().all(|el| {
                                el.as_list().ok().is_some_and(|p| {
                                    p.len() == 2 && p[0].as_atom().is_ok() && p[1].as_atom().is_ok()
                                })
                            })
                    })
                }) && items[3..].iter().all(|c| {
                    c.as_list()
                        .ok()
                        .and_then(|l| l.first())
                        .and_then(|h| h.as_atom().ok())
                        .is_some_and(|kw| {
                            matches!(
                                kw,
                                "reads" | "writes" | "guard" | "effect" | "requires" | "ensures"
                            )
                        })
                });
                let is_legacy_abstract = has_legacy_clause || has_legacy_param_sig;
                if !is_legacy_abstract {
                    let default_tbl = tables.first().map(|t| t.name.as_str());
                    let state_names: Vec<String> = states.iter().map(|s| s.name.clone()).collect();
                    let parsed_act = parse_discrete_action_with_consts(
                        &items[1..],
                        default_tbl,
                        &domain_consts,
                        &state_names,
                    )
                    .map_err(wrap)?;
                    if discrete_actions.iter().any(|a: &ActionSpec| a.name == parsed_act.name) {
                        return Err(wrap(items[1].err(format!(
                            "duplicate action `{}`",
                            parsed_act.name
                        ))));
                    }
                    discrete_actions.push(parsed_act);
                }
            }
            "def" => {
                defs.push(
                    parse_def(&items[1..], head.span().line, &defs, &domain_consts, &mut def_seq)
                        .map_err(wrap)?,
                );
            }
            "kernel_template" => {
                if items.len() < 4 {
                    return Err(wrap(head.err(
                        "`(kernel_template <tpl> (<p1> ...) <clauses...>)` requires name, params, and clauses",
                    )));
                }
                let tpl_name = items[1].as_atom().map_err(wrap)?.to_string();
                if templates.iter().any(|(n, _, _)| n == &tpl_name) {
                    return Err(wrap(items[1].err(format!("duplicate kernel_template `{tpl_name}`"))));
                }
                let plist = items[2].as_list().map_err(wrap)?;
                let mut params = Vec::with_capacity(plist.len());
                for pn in plist {
                    let p = pn.as_atom().map_err(wrap)?.to_string();
                    if params.contains(&p) {
                        return Err(wrap(pn.err(format!(
                            "duplicate parameter `{p}` in kernel_template `{tpl_name}`"
                        ))));
                    }
                    params.push(p);
                }
                templates.push((tpl_name, params, items[3..].to_vec()));
            }
            "instantiate_kernel" => {
                if items.len() != 4 {
                    return Err(wrap(head.err(
                        "`(instantiate_kernel <kname> <tpl> (<a1> ...))` expects 3 arguments",
                    )));
                }
                let kname = items[1].as_atom().map_err(wrap)?;
                let tpl_name = items[2].as_atom().map_err(wrap)?;
                let (_, tpl_params, tpl_clauses) = templates
                    .iter()
                    .find(|(n, _, _)| n == tpl_name)
                    .ok_or_else(|| wrap(items[2].err(format!("unknown kernel_template `{tpl_name}`"))))?;
                let args = items[3].as_list().map_err(wrap)?;
                if args.len() != tpl_params.len() {
                    return Err(wrap(items[3].err(format!(
                        "kernel_template `{tpl_name}` expects {} arguments, got {}",
                        tpl_params.len(),
                        args.len()
                    ))));
                }
                let bindings: Vec<(String, Sexp)> = tpl_params
                    .iter()
                    .cloned()
                    .zip(args.iter().cloned())
                    .collect();
                let mut synth_body = Vec::with_capacity(1 + tpl_clauses.len());
                synth_body.push(Sexp::Atom(kname.to_string(), items[1].span()));
                for cl in tpl_clauses {
                    synth_body.push(subst_sexp_template(cl, &bindings, &[]));
                }
                let default_tbl = tables.first().map(|t| t.name.as_str());
                let k = parse_kernel(&synth_body, default_tbl, &defs, &domain_consts, &mut def_seq)
                    .map_err(wrap)?;
                if kernels.iter().any(|existing: &KernelSpec| existing.name == k.name) {
                    return Err(wrap(items[1].err(format!("duplicate kernel `{}`", k.name))));
                }
                kernels.push(k);
            }
            "kernel" => {
                let default_tbl = tables.first().map(|t| t.name.as_str());
                let k = parse_kernel(&items[1..], default_tbl, &defs, &domain_consts, &mut def_seq)
                    .map_err(wrap)?;
                if kernels.iter().any(|existing: &KernelSpec| existing.name == k.name) {
                    return Err(wrap(items[1].err(format!("duplicate kernel `{}`", k.name))));
                }
                kernels.push(k);
            }
            "pipeline" => {
                let default_tbl = tables.first().map(|t| t.name.as_str());
                let p = parse_pipeline(&items[1..], default_tbl).map_err(wrap)?;
                if pipelines.iter().any(|existing: &PipelineSpec| existing.name == p.name) {
                    return Err(wrap(items[1].err(format!("duplicate pipeline `{}`", p.name))));
                }
                pipelines.push(p);
            }
            "protocol" => {
                let pr = parse_protocol(&items[1..]).map_err(wrap)?;
                if protocols.iter().any(|existing: &DeclarativeProtocolSpec| existing.name == pr.name) {
                    return Err(wrap(items[1].err(format!("duplicate protocol `{}`", pr.name))));
                }
                protocols.push(pr);
            }
            other => {
                return Err(wrap(head.err(format!(
                    "unknown top-level declaration `({other} ...)` in `(spec {name})`"
                ))))
            }
        }
    }

    fn validate_kernel_expr(
        expr: &Expr,
        tbl: &TableSpec,
        locals: &[(String, Option<ScalarType>)],
        allow_nb: bool,
        kernel_name: &str,
    ) -> Result<Option<ScalarType>, String> {
        let join_num = |a: Option<ScalarType>, b: Option<ScalarType>| {
            if a == Some(ScalarType::F32) || b == Some(ScalarType::F32) {
                Some(ScalarType::F32)
            } else {
                a.or(b)
            }
        };
        match expr {
            Expr::LitBool(_) => Ok(Some(ScalarType::Bool)),
            Expr::LitF32(_) => Ok(Some(ScalarType::F32)),
            Expr::LitInt(_) => Ok(None),
            Expr::Col(nm) => {
                if let Some((_, ty)) = locals.iter().rev().find(|(n, _)| n == nm) {
                    Ok(*ty)
                } else if let Some((_, p)) = tbl.find_param(nm) {
                    Ok(Some(p.ty))
                } else if let Some(c) = tbl.find_column(nm) {
                    Ok(Some(c.ty))
                } else if nm == &tbl.key_name {
                    Ok(Some(ScalarType::U32))
                } else {
                    Err(format!(
                        "kernel `{kernel_name}` references unknown column or param `{nm}` on table `{}`",
                        tbl.name
                    ))
                }
            }
            Expr::Nb(col) => {
                if !allow_nb {
                    return Err(format!(
                        "`(nb {col})` in kernel `{kernel_name}` is only valid inside `(stencil_2d ... (step ...))`"
                    ));
                }
                let cs = tbl.find_column(col).ok_or_else(|| {
                    format!(
                        "stencil_2d `(nb {col})` in kernel `{kernel_name}` must reference a data column on table `{}`",
                        tbl.name
                    )
                })?;
                if !cs.ty.is_hot_kernel_scalar() {
                    return Err(format!(
                        "stencil_2d `(nb {col})` in kernel `{kernel_name}` must be a hot kernel scalar column"
                    ));
                }
                Ok(Some(cs.ty))
            }
            Expr::Let(bs, body) => {
                let mut sub = locals.to_vec();
                for (v, ve) in bs {
                    if is_reserved_spec_ident(v) {
                        return Err(format!(
                            "`let {v}` in kernel `{kernel_name}` uses reserved identifier `{v}`"
                        ));
                    }
                    let vt = validate_kernel_expr(ve, tbl, &sub, allow_nb, kernel_name)?;
                    sub.push((v.clone(), Some(vt.unwrap_or(ScalarType::I32))));
                }
                validate_kernel_expr(body, tbl, &sub, allow_nb, kernel_name)
            }
            Expr::Not(a) => {
                if validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?
                    != Some(ScalarType::Bool)
                {
                    return Err(format!("`not` operand must be `bool` in kernel `{kernel_name}`"));
                }
                Ok(Some(ScalarType::Bool))
            }
            Expr::Logic(_, a, b) => {
                if validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?
                    != Some(ScalarType::Bool)
                    || validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?
                        != Some(ScalarType::Bool)
                {
                    return Err(format!(
                        "boolean logical operator requires `bool` operands in kernel `{kernel_name}`"
                    ));
                }
                Ok(Some(ScalarType::Bool))
            }
            Expr::Cmp(op, a, b) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                let tb = validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?;
                if !matches!(op, RelOp::Eq | RelOp::Ne) {
                    if ta == Some(ScalarType::Bool) || tb == Some(ScalarType::Bool) {
                        return Err(format!(
                            "ordering comparison `{op:?}` cannot be applied to `bool` in kernel `{kernel_name}`"
                        ));
                    }
                } else if (ta == Some(ScalarType::Bool)) != (tb == Some(ScalarType::Bool)) {
                    return Err(format!(
                        "equality comparison `{op:?}` cannot mix `bool` with non-`bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(Some(ScalarType::Bool))
            }
            Expr::If(c, t, f) => {
                if validate_kernel_expr(c, tbl, locals, allow_nb, kernel_name)?
                    != Some(ScalarType::Bool)
                {
                    return Err(format!(
                        "`if` condition must be `bool` in kernel `{kernel_name}`"
                    ));
                }
                let tt = validate_kernel_expr(t, tbl, locals, allow_nb, kernel_name)?;
                let tf = validate_kernel_expr(f, tbl, locals, allow_nb, kernel_name)?;
                if (tt == Some(ScalarType::Bool)) != (tf == Some(ScalarType::Bool)) {
                    return Err(format!(
                        "`if` branches cannot mix `bool` and non-`bool` in kernel `{kernel_name}`"
                    ));
                }
                if tt == Some(ScalarType::Bool) {
                    Ok(Some(ScalarType::Bool))
                } else {
                    Ok(join_num(tt, tf))
                }
            }
            Expr::SelectGe(a, b, t, f) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                let tb = validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?;
                if ta == Some(ScalarType::Bool) || tb == Some(ScalarType::Bool) {
                    return Err(format!(
                        "`select_ge` comparison cannot be applied to `bool` in kernel `{kernel_name}`"
                    ));
                }
                let tt = validate_kernel_expr(t, tbl, locals, allow_nb, kernel_name)?;
                let tf = validate_kernel_expr(f, tbl, locals, allow_nb, kernel_name)?;
                if (tt == Some(ScalarType::Bool)) != (tf == Some(ScalarType::Bool)) {
                    return Err(format!(
                        "`select_ge` branches cannot mix `bool` and non-`bool` in kernel `{kernel_name}`"
                    ));
                }
                if tt == Some(ScalarType::Bool) {
                    Ok(Some(ScalarType::Bool))
                } else {
                    Ok(join_num(tt, tf))
                }
            }
            Expr::Where(c, v) => {
                if validate_kernel_expr(c, tbl, locals, allow_nb, kernel_name)?
                    != Some(ScalarType::Bool)
                {
                    return Err(format!(
                        "`where` condition must be `bool` in kernel `{kernel_name}`"
                    ));
                }
                let tv = validate_kernel_expr(v, tbl, locals, allow_nb, kernel_name)?;
                if tv == Some(ScalarType::Bool) {
                    return Err(format!(
                        "`where` value cannot be `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(tv.or(Some(ScalarType::F32)))
            }
            Expr::ToF32(a) => {
                let _ = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                Ok(Some(ScalarType::F32))
            }
            Expr::ToI32(a) => {
                let _ = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                Ok(Some(ScalarType::I32))
            }
            Expr::ToU32(a) => {
                let _ = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                Ok(Some(ScalarType::U32))
            }
            Expr::Neg(a) | Expr::Abs(a) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                if ta == Some(ScalarType::Bool) {
                    return Err(format!(
                        "numeric unary operator cannot be applied to `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(ta)
            }
            Expr::Sin2Pi(a)
            | Expr::ExpNeg(a)
            | Expr::Sqrt(a)
            | Expr::Log2(a)
            | Expr::Exp2(a)
            | Expr::FractUnit(a) => {
                if validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?
                    == Some(ScalarType::Bool)
                {
                    return Err(format!(
                        "float math operator cannot be applied to `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(Some(ScalarType::F32))
            }
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Min(a, b)
            | Expr::Max(a, b) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                let tb = validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?;
                if ta == Some(ScalarType::Bool) || tb == Some(ScalarType::Bool) {
                    return Err(format!(
                        "numeric binary operator cannot be applied to `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(join_num(ta, tb))
            }
            Expr::Clamp(a, b, c) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                let tb = validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?;
                let tc = validate_kernel_expr(c, tbl, locals, allow_nb, kernel_name)?;
                if ta == Some(ScalarType::Bool)
                    || tb == Some(ScalarType::Bool)
                    || tc == Some(ScalarType::Bool)
                {
                    return Err(format!(
                        "`clamp` cannot be applied to `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(join_num(join_num(ta, tb), tc))
            }
            Expr::Fma(a, b, c) => {
                if validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?
                    == Some(ScalarType::Bool)
                    || validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?
                        == Some(ScalarType::Bool)
                    || validate_kernel_expr(c, tbl, locals, allow_nb, kernel_name)?
                        == Some(ScalarType::Bool)
                {
                    return Err(format!(
                        "`fma` cannot be applied to `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(Some(ScalarType::F32))
            }
            Expr::BitOp(_, a, b) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                let tb = validate_kernel_expr(b, tbl, locals, allow_nb, kernel_name)?;
                if matches!(ta, Some(ScalarType::Bool | ScalarType::F32))
                    || matches!(tb, Some(ScalarType::Bool | ScalarType::F32))
                {
                    return Err(format!(
                        "bitwise operator requires integer operands in kernel `{kernel_name}`"
                    ));
                }
                Ok(ta.or(tb).or(Some(ScalarType::U32)))
            }
            Expr::UnpackU8(a, _) => {
                let ta = validate_kernel_expr(a, tbl, locals, allow_nb, kernel_name)?;
                if matches!(ta, Some(ScalarType::Bool | ScalarType::F32)) {
                    return Err(format!(
                        "`unpack_u8` requires integer operand in kernel `{kernel_name}`"
                    ));
                }
                Ok(Some(ScalarType::U32))
            }
            Expr::PackU8x4(lanes) => {
                for l in lanes {
                    let tl = validate_kernel_expr(l, tbl, locals, allow_nb, kernel_name)?;
                    if matches!(tl, Some(ScalarType::Bool | ScalarType::F32)) {
                        return Err(format!(
                            "`pack_u8x4` requires integer operands in kernel `{kernel_name}`"
                        ));
                    }
                }
                Ok(Some(ScalarType::U32))
            }
            Expr::Lookup { col, idx, .. } => {
                let ti = validate_kernel_expr(idx, tbl, locals, allow_nb, kernel_name)?;
                if ti == Some(ScalarType::Bool) {
                    return Err(format!(
                        "`lookup` index cannot be `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(tbl.find_column(col).map(|c| c.ty))
            }
            Expr::Lookup2d { col, x, y, .. } => {
                let tx = validate_kernel_expr(x, tbl, locals, allow_nb, kernel_name)?;
                let ty = validate_kernel_expr(y, tbl, locals, allow_nb, kernel_name)?;
                if tx == Some(ScalarType::Bool) || ty == Some(ScalarType::Bool) {
                    return Err(format!(
                        "`lookup_2d` coordinates cannot be `bool` in kernel `{kernel_name}`"
                    ));
                }
                Ok(tbl.find_column(col).map(|c| c.ty))
            }
        }
    }

    for k in &kernels {
        let tbl = tables
            .iter()
            .find(|t| t.name == k.table)
            .ok_or_else(|| format!("kernel `{}` references unknown table `{}`", k.name, k.table))?;
        for col in k.referenced_columns() {
            if tbl.find_column(&col).is_none()
                && tbl.find_param(&col).is_none()
                && col != tbl.key_name
            {
                return Err(format!(
                    "kernel `{}` references unknown column or param `{col}` on table `{}`",
                    k.name, tbl.name
                ));
            }
        }
        for (u_col, ue) in &k.updates {
            let Some(cs) = tbl.find_column(u_col) else {
                return Err(format!(
                    "update target `{u_col}` in kernel `{}` must be a data column on table `{}`",
                    k.name, tbl.name
                ));
            };
            if !cs.ty.is_hot_kernel_scalar() {
                return Err(format!(
                    "update target `{u_col}` of type `{:?}` in kernel `{}` must be a hot kernel scalar column",
                    cs.ty, k.name
                ));
            }
            let et = validate_kernel_expr(ue, tbl, &[], false, &k.name)?;
            if (cs.ty == ScalarType::Bool) != (et == Some(ScalarType::Bool)) {
                return Err(format!(
                    "update target `{u_col}` ({:?}) cannot receive expression of incompatible bool/non-bool type ({et:?}) in kernel `{}`",
                    cs.ty, k.name
                ));
            }
        }
        for (_, re) in k.all_reduces() {
            let et = validate_kernel_expr(re, tbl, &[], false, &k.name)?;
            if et == Some(ScalarType::Bool) {
                return Err(format!(
                    "`reduce` expression cannot be `bool` in kernel `{}`",
                    k.name
                ));
            }
        }
        let (lkp_cols, has_lkp_2d) = k.lookup_info();
        if has_lkp_2d && tbl.grid_2d.is_none() {
            return Err(format!(
                "kernel `{}` uses `(lookup_2d ...)` on table `{}`, which lacks `(grid <w> <h>)`",
                k.name, tbl.name
            ));
        }
        for lc in &lkp_cols {
            let Some(cs) = tbl.find_column(lc) else {
                return Err(format!(
                    "`(lookup {lc} ...)` in kernel `{}` must reference a data column on table `{}`",
                    k.name, tbl.name
                ));
            };
            if !cs.ty.is_hot_kernel_scalar() || cs.ty == ScalarType::Bool {
                return Err(format!(
                    "`(lookup {lc} ...)` in kernel `{}` must reference a numeric hot column",
                    k.name
                ));
            }
        }
        if !k.stencils.is_empty() && tbl.grid_2d.is_none() {
            return Err(format!(
                "kernel `{}` uses `(stencil_2d ...)` on table `{}`, which lacks `(grid <w> <h>)`",
                k.name, tbl.name
            ));
        }
        for st in &k.stencils {
            let rt = validate_kernel_expr(&st.radius_expr, tbl, &[], false, &k.name)?;
            if rt == Some(ScalarType::Bool) {
                return Err(format!(
                    "stencil_2d radius expression cannot be `bool` in kernel `{}`",
                    k.name
                ));
            }
            for sv in &st.states {
                let stt = validate_kernel_expr(&sv.init, tbl, &[], false, &k.name)?;
                if stt == Some(ScalarType::Bool) {
                    return Err(format!(
                        "stencil_2d state `{}` init cannot be `bool` in kernel `{}`",
                        sv.name, k.name
                    ));
                }
            }
            let mut pass_locs: Vec<(String, Option<ScalarType>)> = Vec::new();
            if let Some(ref pv) = st.pass_var {
                pass_locs.push((pv.clone(), Some(ScalarType::I32)));
            }
            for sv in &st.states {
                pass_locs.push((sv.name.clone(), Some(sv.ty)));
            }
            for av in &st.accs {
                let at = validate_kernel_expr(&av.init, tbl, &pass_locs, false, &k.name)?;
                if at == Some(ScalarType::Bool) {
                    return Err(format!(
                        "stencil_2d acc `{}` init cannot be `bool` in kernel `{}`",
                        av.name, k.name
                    ));
                }
            }
            let mut acc_locs = pass_locs.clone();
            for av in &st.accs {
                acc_locs.push((av.name.clone(), Some(av.ty)));
            }
            let mut step_locs = acc_locs.clone();
            step_locs.push(("dx".to_string(), Some(ScalarType::I32)));
            step_locs.push(("dy".to_string(), Some(ScalarType::I32)));
            for (ln, le) in &st.step_lets {
                let lt = validate_kernel_expr(le, tbl, &step_locs, true, &k.name)?;
                step_locs.push((ln.clone(), Some(lt.unwrap_or(ScalarType::I32))));
            }
            for (an, ne) in &st.step_next {
                let nt = validate_kernel_expr(ne, tbl, &step_locs, true, &k.name)?;
                if nt == Some(ScalarType::Bool) {
                    return Err(format!(
                        "stencil_2d next `{an}` cannot be `bool` in kernel `{}`",
                        k.name
                    ));
                }
            }
            for (sn, ae) in &st.after_pass {
                let at = validate_kernel_expr(ae, tbl, &acc_locs, false, &k.name)?;
                if at == Some(ScalarType::Bool) {
                    return Err(format!(
                        "stencil_2d after_pass `{sn}` cannot be `bool` in kernel `{}`",
                        k.name
                    ));
                }
            }
            let commit_locs: Vec<(String, Option<ScalarType>)> = if st.passes == 1 {
                acc_locs
            } else {
                st.states.iter().map(|sv| (sv.name.clone(), Some(sv.ty))).collect()
            };
            for (dst, ce) in &st.commits {
                let Some(cs) = tbl.find_column(dst) else {
                    return Err(format!(
                        "stencil_2d commit target `{dst}` in kernel `{}` must be a data column on table `{}`",
                        k.name, tbl.name
                    ));
                };
                if !cs.ty.is_hot_kernel_scalar() || cs.ty == ScalarType::Bool {
                    return Err(format!(
                        "stencil_2d commit target `{dst}` in kernel `{}` must be a numeric hot column",
                        k.name
                    ));
                }
                let ct = validate_kernel_expr(ce, tbl, &commit_locs, false, &k.name)?;
                if ct == Some(ScalarType::Bool) {
                    return Err(format!(
                        "stencil_2d commit target `{dst}` cannot receive `bool` in kernel `{}`",
                        k.name
                    ));
                }
            }
            for nb_col in st.neighbor_columns() {
                if tbl.find_column(&nb_col).is_none() {
                    return Err(format!(
                        "stencil_2d `(nb {nb_col})` in kernel `{}` must reference a data column on table `{}`",
                        k.name, tbl.name
                    ));
                }
            }
        }
        for s in &k.scans {
            let cs = tbl.find_column(&s.dst_col).ok_or_else(|| {
                format!(
                    "scan destination `{}` in kernel `{}` must reference a column on table `{}`",
                    s.dst_col, k.name, tbl.name
                )
            })?;
            if !cs.ty.is_hot_kernel_scalar() || cs.ty == ScalarType::Bool {
                return Err(format!(
                    "scan destination `{}` in kernel `{}` must be numeric (`f32`, `i32`, `u32`, `u8`, `u16`, or `i16`; found {:?})",
                    s.dst_col, k.name, cs.ty
                ));
            }
            let et = validate_kernel_expr(&s.expr, tbl, &[], false, &k.name)?;
            if et == Some(ScalarType::Bool) {
                return Err(format!(
                    "scan expression for `{}` cannot be `bool` in kernel `{}`",
                    s.dst_col, k.name
                ));
            }
        }
        for c in &k.compacts {
            let cs = tbl.find_column(&c.dst_col).ok_or_else(|| {
                format!(
                    "compact destination `{}` in kernel `{}` must reference a column on table `{}`",
                    c.dst_col, k.name, tbl.name
                )
            })?;
            if !matches!(cs.ty, ScalarType::U32 | ScalarType::I32) {
                return Err(format!(
                    "compact destination `{}` in kernel `{}` must be `u32` or `i32` (found {:?})",
                    c.dst_col, k.name, cs.ty
                ));
            }
            let pt = validate_kernel_expr(&c.pred, tbl, &[], false, &k.name)?;
            if pt != Some(ScalarType::Bool) {
                return Err(format!(
                    "compact predicate for `{}` must be `bool` in kernel `{}`",
                    c.dst_col, k.name
                ));
            }
        }
    }

    for p in &pipelines {
        if !tables.iter().any(|t| t.name == p.table) {
            return Err(format!(
                "pipeline `{}` references unknown table `{}`",
                p.name, p.table
            ));
        }
        for step_k in &p.steps {
            let Some(k) = kernels.iter().find(|k| &k.name == step_k) else {
                return Err(format!(
                    "pipeline `{}` references unknown kernel `{step_k}`",
                    p.name
                ));
            };
            if k.table != p.table {
                return Err(format!(
                    "pipeline `{}` targets table `{}`, but step kernel `{step_k}` targets table `{}`",
                    p.name, p.table, k.table
                ));
            }
        }
    }

    let module = SpecModule {
        name,
        domains,
        tables,
        states,
        invariants,
        discrete_actions,
        kernels,
        pipelines,
        protocols,
    };
    validate_spec_actions(&module)?;
    Ok(module)
}

/// Parses an in-memory `.spec.sexp` source string (without filesystem `(include ...)` resolution).
pub fn parse_spec_sexp(src: &str) -> Result<SpecModule, String> {
    let root = parse_sexp_single(src)?;
    let mut stack = Vec::new();
    parse_spec_from_root_and_context(&root, "<memory>", None, &mut stack)
}

/// Parses a `.spec.sexp` file from disk, resolving relative `(include "<path>")` fragments
/// recursively with canonical-path cycle detection.
pub fn parse_spec_sexp_from_path(path: &Path) -> Result<SpecModule, String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve spec path `{}`: {e}", path.display()))?;
    let src = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let root = parse_sexp_single(&src)?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    parse_spec_from_root_and_context(&root, &label, canon.parent(), &mut stack)
}

fn expand_text_recursive(
    canon_file: &Path,
    cur_label: &str,
    active_stack: &mut Vec<PathBuf>,
) -> Result<String, String> {
    let src = fs::read_to_string(canon_file)
        .map_err(|e| format!("failed to read `{cur_label}`: {e}"))?;
    let forms = scan_include_forms(&src).map_err(|e| format!("in `{cur_label}`: {e}"))?;
    if forms.is_empty() {
        return Ok(src);
    }
    let parent_dir = canon_file.parent().unwrap_or_else(|| Path::new("."));
    let mut out = String::with_capacity(src.len() + 1024);
    let mut cursor = 0usize;
    for (start, end, rel_path, sp) in forms {
        out.push_str(&src[cursor..start]);
        let target = parent_dir.join(&rel_path);
        let target_canon = fs::canonicalize(&target).map_err(|e| {
            format!(
                "in `{cur_label}` at {}:{}: failed to resolve `(include \"{rel_path}\")` (`{}`): {e}",
                sp.line,
                sp.col,
                target.display()
            )
        })?;
        if active_stack.iter().any(|p| p == &target_canon) {
            return Err(format!(
                "in `{cur_label}` at {}:{}: cyclic `(include \"{rel_path}\")` detected ({})",
                sp.line,
                sp.col,
                format_cycle_chain(active_stack, &target_canon)
            ));
        }
        active_stack.push(target_canon.clone());
        let expanded_child = expand_text_recursive(&target_canon, &rel_path, active_stack)?;
        active_stack.pop();
        out.push_str(expanded_child.trim_end());
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    Ok(out)
}

/// Validates `path` (including all `(include ...)` fragments) and returns a single flattened
/// `(spec ...)` S-expression source string preserving original fragment comments and indentation.
pub fn expand_spec_sexp_from_path(path: &Path) -> Result<String, String> {
    let _ = parse_spec_sexp_from_path(path)?;
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve spec path `{}`: {e}", path.display()))?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    expand_text_recursive(&canon, &label, &mut stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_executable_poly_synth_and_filtered_event_specs() {
        let src = r#"
        (spec telemetry
          (table Events (key id u32) (capacity 256)
            (col flags u32 (range 0 255))
            (col status i32 (range 100 599))
            (col latency f32 (range 0.5 250.0)))
          (kernel max_breach (table Events)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (reduce max (where (and (= (& flags 0x03) 3) (>= status 500)) latency))
            (update flags (| flags 0x10))))
        "#;
        let m = parse_spec_sexp(src).expect("parse telemetry spec");
        assert_eq!(m.tables[0].columns[0].int_range, Some((0, 255)));
        assert_eq!(m.kernels[0].reduce.as_ref().unwrap().0, ReduceOp::Max);
    }

    #[test]
    fn resolves_relative_nested_includes_and_detects_include_cycles() {
        let dir = std::env::temp_dir().join(format!("erminea_spec_inc_test_{}", std::process::id()));
        let sub = dir.join("parts");
        let nested = sub.join("nested");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&nested).expect("mkdir nested");

        fs::write(
            sub.join("schema.sexp"),
            r#"
            (table Counters (key id u32) (capacity 16)
              (col val u32 (range 0 100)))
            (state total u32 (init 0) (range 0 100))
            (include "nested/inv_and_act.sexp")
            "#,
        )
        .unwrap();

        fs::write(
            nested.join("inv_and_act.sexp"),
            r#"
            (invariant inv_total_bounded (<= total 100))
            (action bump (params (slot u32))
              (requires (and (< slot capacity) (< total 100)))
              (set_state total (+ total 1))
              (ensures (<= total 100)))
            "#,
        )
        .unwrap();

        let root_p = dir.join("root.spec.sexp");
        fs::write(
            &root_p,
            r#"
            (spec inc_demo
              (include "parts/schema.sexp"))
            "#,
        )
        .unwrap();

        let parsed = parse_spec_sexp_from_path(&root_p).expect("nested relative include must parse");
        assert_eq!(parsed.name, "inc_demo");
        assert_eq!(parsed.tables.len(), 1);
        assert_eq!(parsed.states.len(), 1);
        assert_eq!(parsed.invariants.len(), 1);
        assert_eq!(parsed.discrete_actions.len(), 1);

        let flattened = expand_spec_sexp_from_path(&root_p).expect("expand_spec_sexp_from_path");
        let reparsed = parse_spec_sexp(&flattened).expect("flattened spec parses standalone");
        assert_eq!(reparsed.discrete_actions[0].name, "bump");

        // 1) Self-cycle detection (`self.spec.sexp -> self.spec.sexp`)
        let self_cyc = dir.join("self_cycle.spec.sexp");
        fs::write(&self_cyc, "(spec cyc (include \"self_cycle.spec.sexp\"))").unwrap();
        let err_self = parse_spec_sexp_from_path(&self_cyc).expect_err("self cycle must error");
        assert!(err_self.contains("cyclic `(include"), "unexpected error: {err_self}");

        // 2) Two-hop relative mutual cycle (`a.spec.sexp -> parts/b.sexp -> ../c.sexp -> parts/b.sexp`)
        let cyc_a = dir.join("a.spec.sexp");
        fs::write(&cyc_a, "(spec mutual (include \"parts/b.sexp\"))").unwrap();
        fs::write(sub.join("b.sexp"), "(include \"../c.sexp\")").unwrap();
        fs::write(dir.join("c.sexp"), "(include \"parts/b.sexp\")").unwrap();
        let err_mut = parse_spec_sexp_from_path(&cyc_a).expect_err("mutual cycle must error");
        assert!(
            err_mut.contains("cyclic `(include") && err_mut.contains("b.sexp -> c.sexp -> b.sexp"),
            "unexpected cycle chain: {err_mut}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_scan_and_compact_and_rejects_aliasing_or_invalid_compact_type() {
        let ok_src = r#"
        (spec scan_compact_ok
          (table Nodes (key id u32) (capacity 16)
            (col flags u32 (range 0 3))
            (col w f32 (range 1.0 100.0))
            (col x f32 (range 0.0 1600.0))
            (col vis_rank u32 (range 0 16))
            (col vis_ids u32 (range 0 16)))
          (kernel flow (table Nodes)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (update w (if (= (& flags 1) 1) w 0.0))
            (scan exclusive add x (where (= (& flags 1) 1) w))
            (scan inclusive count vis_rank (= (& flags 1) 1))
            (compact vis_ids (= (& flags 1) 1))))
        "#;
        let m = parse_spec_sexp(ok_src).expect("valid scan + compact spec must parse");
        assert_eq!(m.kernels[0].scans.len(), 2);
        assert_eq!(m.kernels[0].scans[0].mode, ScanMode::Exclusive);
        assert_eq!(m.kernels[0].scans[1].mode, ScanMode::Inclusive);
        assert_eq!(m.kernels[0].compacts.len(), 1);

        // Duplicate destination across update & scan must be rejected
        let dup_src = r#"
        (spec bad_dup
          (table T (key id u32) (capacity 16)
            (col w f32 (range 0.0 10.0)))
          (kernel k (table T)
            (update w (+ w 1.0))
            (scan inclusive add w w)))
        "#;
        assert!(parse_spec_sexp(dup_src).is_err());

        // Non-integer compact destination (`f32`) must be rejected
        let float_compact_src = r#"
        (spec bad_compact_ty
          (table T (key id u32) (capacity 16)
            (col flags u32 (range 0 3))
            (col out_ids f32 (range 0.0 16.0)))
          (kernel k (table T)
            (compact out_ids (= (& flags 1) 1))))
        "#;
        assert!(parse_spec_sexp(float_compact_src).is_err());

        // Phase-B compact reading sibling scan output in the same step must be rejected
        let cyclic_b_src = r#"
        (spec bad_phase_b
          (table T (key id u32) (capacity 16)
            (col w u32 (range 0 10))
            (col pref u32 (range 0 160))
            (col ids u32 (range 0 16)))
          (kernel k (table T)
            (scan inclusive add pref w)
            (compact ids (> pref 5))))
        "#;
        assert!(parse_spec_sexp(cyclic_b_src).is_err());
    }


    #[test]
    fn parses_pure_defs_lookups_and_math_and_rejects_cycles_redefs_or_rw_aliasing() {
        let ok_src = r#"
        (spec dsp_and_lut
          (def (sq u) (* u u))
          (def (rms2 a b) (sqrt (* 0.5 (+ (sq a) (sq b)))))
          (def (db_to_lin db) (exp2 (* db 0.1660964)))
          (def (lin_to_db x) (* (log2 x) 6.0205999))

          (table Frame (key id u32) (capacity 16)
            (grid gw gh)
            (param gw i32 4 (range 1 64))
            (param gh i32 4 (range 1 64))
            (col ring f32 (range -1.0 1.0))
            (col lut2d f32 (range -12.0 12.0))
            (col out_v f32 (range -100.0 100.0)))

          (kernel proc (table Frame)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (update out_v
              (let ((u 100.0)
                    (tap (lookup ring (- (to_i32 id) 3) wrap))
                    (gain_db (lookup_2d lut2d (& (to_i32 id) 3) (- (>> (to_i32 id) 2) 1) reflect101))
                    (env (rms2 tap (* tap 0.5))))
                (+ u (* (db_to_lin gain_db) (+ env (* 0.01 (lin_to_db (+ env 1.0))))))))))
        "#;
        let m = parse_spec_sexp(ok_src).expect("valid def + lookup + math spec must parse");
        assert!(format!("{:?}", m.kernels[0].updates[0].1).contains("__def"));
        let refs = m.kernels[0].referenced_columns();
        assert!(refs.contains(&"ring".to_string()));
        assert!(refs.contains(&"lut2d".to_string()));
        assert!(refs.contains(&"out_v".to_string()));

        // 1) Self-recursion or forward/mutual recursion in `(def ...)` must be rejected
        let rec_src = r#"
        (spec bad_rec
          (def (f x) (f x))
          (table T (key id u32) (capacity 8) (col a f32))
          (kernel k (table T) (update a (f a))))
        "#;
        assert!(parse_spec_sexp(rec_src).is_err());

        let mut_rec_src = r#"
        (spec bad_mut_rec
          (def (a x) (b x))
          (def (b x) (a x))
          (table T (key id u32) (capacity 8) (col v f32))
          (kernel k (table T) (update v (a v))))
        "#;
        assert!(parse_spec_sexp(mut_rec_src).is_err());

        // 2) Redefining builtin operators or duplicate params must be rejected
        let redef_builtin = r#"
        (spec bad_builtin
          (def (sqrt x) x)
          (table T (key id u32) (capacity 8) (col v f32))
          (kernel k (table T) (update v (sqrt v))))
        "#;
        assert!(parse_spec_sexp(redef_builtin).is_err());

        let dup_param = r#"
        (spec bad_dup_param
          (def (m x x) x)
          (table T (key id u32) (capacity 8) (col v f32))
          (kernel k (table T) (update v (m v v))))
        "#;
        assert!(parse_spec_sexp(dup_param).is_err());

        // 3) Read-Write Disjointness: mutating a column while reading it via `lookup` / `lookup_2d`
        let rw_alias_1d = r#"
        (spec bad_rw_1d
          (table T (key id u32) (capacity 8) (col ring f32))
          (kernel k (table T)
            (update ring (+ (lookup ring (- (to_i32 id) 1) wrap) 1.0))))
        "#;
        let err_rw = parse_spec_sexp(rw_alias_1d).expect_err("RW alias must fail");
        assert!(err_rw.contains("while mutating"), "unexpected error: {err_rw}");

        let rw_alias_2d = r#"
        (spec bad_rw_2d
          (table T (key id u32) (capacity 16)
            (grid w h)
            (param w i32 4 (range 1 16))
            (param h i32 4 (range 1 16))
            (col img f32))
          (kernel k (table T)
            (stencil_2d
              (axis x) (radius 1 1) (border clamp)
              (acc (s f32 0.0))
              (step (next (s (+ s (nb img)))))
              (commit (update img (+ s (lookup_2d img 0 0 clamp)))))))
        "#;
        assert!(parse_spec_sexp(rw_alias_2d).is_err());

        // 4) `lookup_2d` on a table without `(grid w h)` must be rejected
        let missing_grid = r#"
        (spec bad_no_grid
          (table T (key id u32) (capacity 16) (col tex f32) (col out f32))
          (kernel k (table T)
            (update out (lookup_2d tex 0 0 clamp))))
        "#;
        assert!(parse_spec_sexp(missing_grid).is_err());
    }

    #[test]
    fn parses_domains_narrow_cols_templates_pipelines_and_multi_reduce() {
        let src = r#"
        (spec step_b_features
          (enum Stage Idle Running Done)
          (bitflags Flags Vis Active Selected)
          (table Items (key id u32) (capacity 8)
            (col st u8 (enum Stage))
            (col fl u16 (bitflags Flags))
            (col sample i16)
            (col rgba u32)
            (col val f32 (range 0.0 100.0)))
          (kernel_template scale_tpl (col factor)
            (table Items)
            (update col (* col factor))
            (reduce add col)
            (reduce max col))
          (instantiate_kernel scale_2x scale_tpl (val 2.0))
          (kernel pack_step (table Items)
            (update rgba (pack_u8x4 (unpack_u8 rgba 0) Flags_Vis Stage_Running 255))
            (update st (if (= st Stage_Idle) Stage_Running st))
            (update sample (+ sample 1)))
          (pipeline frame_pipe
            (table Items)
            (steps pack_step scale_2x)))
        "#;
        let m = parse_spec_sexp(src).expect("valid step b spec");
        assert_eq!(m.domains.len(), 2);
        assert_eq!(m.tables[0].columns[0].int_range, Some((0, 2)));
        assert_eq!(m.tables[0].columns[1].int_range, Some((0, 7)));
        assert_eq!(m.tables[0].columns[2].int_range, Some((-32768, 32767)));
        assert_eq!(m.kernels.len(), 2);
        assert_eq!(m.kernels[0].num_reduces(), 2);
        assert_eq!(m.pipelines.len(), 1);
        assert_eq!(m.find_pipeline("frame_pipe").unwrap().steps.len(), 2);
        assert!(m.domains[0].is_valid_value(2));
        assert!(!m.domains[0].is_valid_value(3));
        assert!(m.domains[1].is_valid_value(0b101));
        assert!(!m.domains[1].is_valid_value(0b1000));
        assert_eq!(ScalarType::from(crate::host_proto::HostScalarTy::I16), ScalarType::I16);
        assert_eq!(
            crate::host_proto::HostScalarTy::try_from(ScalarType::U16),
            Ok(crate::host_proto::HostScalarTy::U16)
        );
        assert!(ScalarType::U8.is_hot_kernel_scalar());
        assert!(!ScalarType::U8.is_hot_32bit());

        // Bad lane in `unpack_u8` rejected with span
        let bad_lane = r#"
        (spec bad_lane
          (table T (key id u32) (capacity 4) (col p u32))
          (kernel k (table T) (update p (unpack_u8 p 4))))
        "#;
        let err = parse_spec_sexp(bad_lane).expect_err("lane 4 must fail");
        assert!(err.contains(':'), "expected line:col in error: {err}");
    }

    #[test]
    fn rejects_non_finite_ranges_bad_max_abs_err_oob_u8_reserved_let_and_unknown_forbid_field() {
        let nan_range = r#"
        (spec bad_nan_range
          (table T (key id u32) (capacity 4) (col x f32 (range NaN 1.0)))
          (kernel k (table T) (update x x)))
        "#;
        assert!(parse_spec_sexp(nan_range).is_err(), "NaN range must fail");

        let inf_range = r#"
        (spec bad_inf_range
          (table T (key id u32) (capacity 4) (col x f32 (range 0.0 inf)))
          (kernel k (table T) (update x x)))
        "#;
        assert!(parse_spec_sexp(inf_range).is_err(), "inf range must fail");

        let neg_err = r#"
        (spec bad_neg_err
          (table T (key id u32) (capacity 4) (col x f32 (range 0.0 1.0)))
          (kernel k (table T)
            (equivalence (max_abs_err -0.1))
            (update x x)))
        "#;
        assert!(parse_spec_sexp(neg_err).is_err(), "negative max_abs_err must fail");

        let nan_err = r#"
        (spec bad_nan_err
          (table T (key id u32) (capacity 4) (col x f32 (range 0.0 1.0)))
          (kernel k (table T)
            (equivalence (max_abs_err NaN))
            (update x x)))
        "#;
        assert!(parse_spec_sexp(nan_err).is_err(), "NaN max_abs_err must fail");

        let oob_u8 = r#"
        (host_spec bad_u8_lit
          (context rt (forbid alloc))
          (single_owner
            (proc f (ctx rt) (returns u8)
              (return 256))))
        "#;
        assert!(
            crate::host_proto::load_host_spec_sexp(oob_u8).is_err(),
            "u8 literal 256 must fail"
        );

        let reserved_let = r#"
        (host_spec bad_reserved_let
          (context rt (forbid alloc))
          (single_owner
            (proc f (ctx rt) (returns u32)
              (return { let result = 42 in result }))))
        "#;
        assert!(
            crate::host_proto::load_host_spec_sexp(reserved_let).is_err(),
            "{{ let result = 42 }} must fail"
        );

        let unknown_forbid = r#"
        (host_spec bad_forbid_field
          (table T (cap 4) (field a u32))
          (context rt (forbid alloc))
          (protocol P (target T)
            (states Idle Active)
            (init Idle)
            (forbid_access_in_state Idle nonexistent)
            (step go (ctx rt) (from Idle) (to Active) (read a))))
        "#;
        assert!(
            crate::host_proto::load_host_spec_sexp(unknown_forbid).is_err(),
            "unknown forbid_access_in_state column must fail"
        );
    }

    #[test]
    fn rejects_i32_range_overflow_and_nonfinite_float_literal() {
        let oob_i32_range = r#"
        (spec bad_i32_range
          (table T (key id u32) (capacity 4) (col x i32 (range 0 3000000000)))
          (kernel k (table T) (update x x)))
        "#;
        assert!(
            parse_spec_sexp(oob_i32_range).is_err(),
            "i32 range upper bound 3000000000 must fail"
        );

        let ovf_float_range = r#"
        (spec bad_float_range
          (table T (key id u32) (capacity 4) (col x f32 (range 0.0 1.0e100)))
          (kernel k (table T) (update x x)))
        "#;
        assert!(
            parse_spec_sexp(ovf_float_range).is_err(),
            "non-finite f32 range 1.0e100 must fail"
        );

        let ovf_float_expr = r#"
        (spec bad_float_expr
          (table T (key id u32) (capacity 4) (col x f32 (range 0.0 1.0)))
          (kernel k (table T) (update x 1.0e100)))
        "#;
        assert!(
            parse_spec_sexp(ovf_float_expr).is_err(),
            "non-finite f32 literal 1.0e100 in expression must fail"
        );
    }

    #[test]
    fn rejects_i32_bitflags_overflow_and_bad_hex_and_fixes_shadowing_and_implies_assoc() {
        let flags: Vec<String> = (0..32).map(|i| format!("b{i}")).collect();
        let bad_bf = format!(
            "(spec bad_bf (bitflags F {}) (table T (key id u32) (capacity 4) (col fl i32 (bitflags F))) (kernel k (table T) (update fl fl)))",
            flags.join(" ")
        );
        assert!(
            parse_spec_sexp(&bad_bf).is_err(),
            "32-flag bitflags on i32 column must be rejected"
        );

        assert!(crate::sexp::parse_int_literal_i128("0xffffffffffffffffffffffffffffffff").is_none());
        assert!(crate::sexp::parse_int_literal_i128("-0x-1").is_none());

        let shadow_src = r#"
        (spec shadow_domain_const
          (enum Mode Off On)
          (def (bump Mode_On) (+ Mode_On 1))
          (table T (key id u32) (capacity 2)
            (col d1 u32)
            (col d2 u32))
          (kernel k (table T)
            (update d1 (bump 10))
            (update d2 (let ((Mode_On 20)) (+ Mode_On 1)))))
        "#;
        let sspec = parse_spec_sexp(shadow_src).expect("parse shadow_domain_const");
        let mut cols = std::collections::HashMap::new();
        cols.insert("d1".to_string(), crate::ColBuffer::U32(vec![0, 0]));
        cols.insert("d2".to_string(), crate::ColBuffer::U32(vec![0, 0]));
        let _ = crate::run_spec_kernel_typed_with_params(
            &sspec.tables[0],
            &sspec.kernels[0],
            &mut cols,
            None,
            1,
        )
        .expect("run shadow_domain_const");
        assert_eq!(cols["d1"], crate::ColBuffer::U32(vec![11, 11]));
        assert_eq!(cols["d2"], crate::ColBuffer::U32(vec![21, 21]));

        let imp_src = r#"
        (host_spec implies_assoc
          (context rt (forbid alloc lock syscall))
          (single_owner
            (proc check_imp (ctx rt)
              (returns u32)
              (ensures (=> false false false))
              (return 1))))
        "#;
        let hspec = crate::host_proto::load_host_spec_sexp(imp_src).expect("parse implies_assoc");
        let ens = hspec.single_owner.as_ref().unwrap().procs[0]
            .ensures
            .as_ref()
            .expect("ensures");
        assert!(
            matches!(
                ens,
                crate::host_proc::ProcExpr::Logic(
                    crate::host_proc::ProcLogicOp::Implies,
                    a,
                    bc
                ) if matches!(a.as_ref(), crate::host_proc::ProcExpr::BoolLit(false))
                    && matches!(
                        bc.as_ref(),
                        crate::host_proc::ProcExpr::Logic(
                            crate::host_proc::ProcLogicOp::Implies,
                            b,
                            c
                        ) if matches!(b.as_ref(), crate::host_proc::ProcExpr::BoolLit(false))
                            && matches!(c.as_ref(), crate::host_proc::ProcExpr::BoolLit(false))
                    )
            ),
            "expected right-associative (=> false (=> false false)), got {ens:?}"
        );
    }

    #[test]
    fn round3_rejects_conflicting_equivalence_and_late_key_collision() {
        let eq_conflict_1 = r#"
        (spec eq_c1
          (table T (key id u32) (capacity 8) (col x f32 (range -1.0 1.0)))
          (kernel k (table T)
            (equivalence (exact_bits true) (max_abs_err 0.01))
            (update x x)))
        "#;
        assert!(parse_spec_sexp(eq_conflict_1).is_err());

        let eq_conflict_2 = r#"
        (spec eq_c2
          (table T (key id u32) (capacity 8) (col x f32 (range -1.0 1.0)))
          (kernel k (table T)
            (equivalence (max_abs_err 0.01) (max_ulp 2))
            (update x x)))
        "#;
        assert!(parse_spec_sexp(eq_conflict_2).is_err());

        let eq_false_only = r#"
        (spec eq_c3
          (table T (key id u32) (capacity 8) (col x f32 (range -1.0 1.0)))
          (kernel k (table T)
            (equivalence (exact_bits false))
            (update x x)))
        "#;
        assert!(parse_spec_sexp(eq_false_only).is_err());

        let late_key_col = r#"
        (spec late_key
          (table T (key id u32) (capacity 8) (col id u32))
          (kernel k (table T) (update id id)))
        "#;
        assert!(parse_spec_sexp(late_key_col).is_err());
    }

    #[test]
    fn round4_rejects_contradictory_range_domain_and_accepts_inf_nan_idents() {
        let bad_enum_range = r#"
        (spec bad_er
          (enum Mode (A B))
          (table T (key id u32) (capacity 4) (col m u32 (enum Mode) (range 5 10)))
          (kernel k (table T) (update m m)))
        "#;
        assert!(parse_spec_sexp(bad_enum_range).is_err());

        let bad_bool_range = r#"
        (spec bad_br
          (table T (key id u32) (capacity 4) (col b bool (range 0 1)))
          (kernel k (table T) (update b b)))
        "#;
        assert!(parse_spec_sexp(bad_bool_range).is_err());

        let ok_inf_ident = r#"
        (spec ok_inf
          (def (f inf) (+ inf 1.0))
          (table T (key id u32) (capacity 4) (col x f32 (range 0.0 10.0)))
          (action bump (table T) (params (inf u32)) (requires (== inf inf)) (set_col x 0 1.0))
          (kernel k (table T) (update x (f x))))
        "#;
        assert!(parse_spec_sexp(ok_inf_ident).is_ok());

        let bad_non_bool_req = r#"
        (spec bad_req
          (table T (key id u32) (capacity 4) (col x u32))
          (action a (table T) (requires 1) (set_col x 0 1)))
        "#;
        assert!(parse_spec_sexp(bad_non_bool_req).is_err());

        let bad_bool_eq_int = r#"
        (spec bad_beq
          (table T (key id u32) (capacity 4) (col b bool))
          (action a (table T) (requires (== (at b 0) 1)) (set_col b 0 true)))
        "#;
        assert!(parse_spec_sexp(bad_bool_eq_int).is_err());
    }

    #[test]
    fn round5_param_range_max_epoch_align_sci_lit_and_bool_typechecking() {
        let bad_param_def = r#"
        (spec bad_pd
          (table T (key id u32) (capacity 4)
            (param denom f32 0.0 (range 1.0 2.0))
            (col x f32 (range 1.0 2.0)))
          (kernel k (table T) (update x (/ x denom))))
        "#;
        assert!(parse_spec_sexp(bad_param_def).is_err());

        let dup_param_rng = r#"
        (spec dup_pr
          (table T (key id u32) (capacity 4)
            (param p f32 1.5 (range 1.0 2.0) (range 0.0 3.0))
            (col x f32))
          (kernel k (table T) (update x p)))
        "#;
        assert!(parse_spec_sexp(dup_param_rng).is_err());

        let zero_ep = r#"
        (spec zero_ep
          (table T (key id u32) (capacity 4) (col x f32))
          (protocol P (slots 2) (max_epoch 0) (epoch_guard false)))
        "#;
        assert!(parse_spec_sexp(zero_ep).is_err());

        let host_zero_ep = r#"
        (host_spec hz
          (table Slots (cap 2) (field x u32))
          (context rt (forbid alloc))
          (protocol P (target Slots) (max_epoch 0) (states Free Busy) (init Free)
            (step go (ctx rt) (from Free) (to Busy) (write x))))
        "#;
        assert!(crate::host_proto::load_host_spec_sexp(host_zero_ep).is_err());

        let host_bad_align = r#"
        (host_spec ha
          (table Ring (cap 4) (field len u32 (align 1)))
          (context rt (forbid alloc))
          (single_owner (target Ring) (proc p (ctx rt) (returns u32) (return 0))))
        "#;
        assert!(crate::host_proto::load_host_spec_sexp(host_bad_align).is_err());

        let host_sci = r#"
        (host_spec hs
          (context rt (forbid alloc))
          (single_owner (proc eps (ctx rt) (returns f32) (return { 1e-4 }))))
        "#;
        assert!(crate::host_proto::load_host_spec_sexp(host_sci).is_ok());

        let bad_act_if = r#"
        (spec act_if_bad
          (table T (key id u32) (capacity 4) (col x u32))
          (action a (table T) (params (p u32)) (requires (if false true p)) (set_col x 0 1)))
        "#;
        assert!(parse_spec_sexp(bad_act_if).is_err());

        let bad_act_shadow = r#"
        (spec act_sh_bad
          (table T (key id u32) (capacity 4) (col x u32))
          (state b bool (init false))
          (action a (table T) (requires (let ((b 1)) (not b))) (set_col x 0 1)))
        "#;
        assert!(parse_spec_sexp(bad_act_shadow).is_err());

        let ok_act_const_shadow = r#"
        (spec act_cs_ok
          (enum Mode Off On)
          (table T (key id u32) (capacity 4) (col x u32))
          (action a (table T) (set_col x 0 (let ((Mode_On 20)) Mode_On))))
        "#;
        let cs_spec = parse_spec_sexp(ok_act_const_shadow).expect("parse act_cs_ok");
        let mut st = crate::action::init_spec_state(&cs_spec);
        let mut cols = std::collections::HashMap::new();
        cols.insert("x".to_string(), crate::interp::ColBuffer::U32(vec![0; 4]));
        assert!(crate::action::run_spec_action_typed(
            &cs_spec,
            "a",
            &mut st,
            &mut cols,
            &std::collections::BTreeMap::new(),
            true
        )
        .unwrap());
        assert_eq!(cols["x"], crate::interp::ColBuffer::U32(vec![20, 0, 0, 0]));

        for bad_k in [
            "(spec k1 (table T (key id u32) (capacity 4) (col x u32)) (kernel k (table T) (update x (if 1 x 0))))",
            "(spec k2 (table T (key id u32) (capacity 4) (col b bool) (col xi i32)) (kernel k (table T) (update b xi)))",
            "(spec k3 (table T (key id u32) (capacity 4) (col xi i32) (col dst u32)) (kernel k (table T) (compact dst xi)))",
            "(spec k4 (table T (key id u32) (capacity 4) (col x f32) (col y f32)) (kernel k (table T) (update x (nb y))))",
        ] {
            assert!(parse_spec_sexp(bad_k).is_err(), "expected error for: {bad_k}");
        }
    }
}
