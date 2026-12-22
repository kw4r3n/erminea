//! `action_codegen`: Multi-target `O(1)` zero-copy discrete `state` & `action` code generator
//! for C11 (`<spec>_bundle.h`), Python/NumPy (`<spec>_bundle.py`), WebAssembly SIMD128
//! (`<spec>_wasm.mjs`), and Zero-Readback WebGPU (`<spec>_webgpu.mjs`).

use crate::host_c_common::emit_c11_domains;
use erminea_spec::{
    infer_action_expr_type, ActionExpr, ActionParam, ActionVal, ActionVerifyTier, BinIntOp,
    LogicOp, RelOp, ScalarType, SpecModule, StateVarSpec, TableSpec,
};
use std::fmt::Write as _;

fn c_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::U32 => "uint32_t",
        ScalarType::I32 => "int32_t",
        ScalarType::F32 => "float",
        _ => "uint32_t",
    }
}

fn c_col_storage_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "float",
        ScalarType::I32 | ScalarType::I16 => "int32_t",
        _ => "uint32_t",
    }
}

fn c_action_val(v: ActionVal) -> String {
    match v {
        ActionVal::Bool(b) => if b { "true" } else { "false" }.to_string(),
        ActionVal::U32(x) => format!("0x{x:08x}u"),
        ActionVal::I32(x) => format!("(int32_t)0x{:08x}u", x as u32),
        ActionVal::F32(x) => format!("{x:.8e}f"),
    }
}

fn coerce_c(expr: String, from: ScalarType, to: ScalarType) -> String {
    if from == to {
        return expr;
    }
    match (from, to) {
        (ScalarType::F32, ScalarType::U32) => format!("erminea_act_f32_to_u32({expr})"),
        (ScalarType::F32, ScalarType::I32) => format!("erminea_act_f32_to_i32({expr})"),
        (_, ScalarType::Bool) => format!("(({expr}) != 0)"),
        (_, ScalarType::U32) => format!("((uint32_t)({expr}))"),
        (_, ScalarType::I32) => format!("((int32_t)({expr}))"),
        (_, ScalarType::F32) => format!("((float)({expr}))"),
        _ => expr,
    }
}

fn infer_ty_with_env(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    env: &[(String, String, ScalarType)],
) -> Option<ScalarType> {
    match expr {
        ActionExpr::Var(v) => env
            .iter()
            .rev()
            .find(|(n, _, _)| n == v)
            .map(|(_, _, t)| *t)
            .or_else(|| infer_action_expr_type(expr, table, states, params)),
        ActionExpr::Old(a) => infer_ty_with_env(a, table, states, params, env),
        ActionExpr::Let(bs, body) => {
            let mut next = env.to_vec();
            for (n, ve) in bs {
                let t = infer_ty_with_env(ve, table, states, params, &next).unwrap_or(ScalarType::U32);
                next.push((n.clone(), String::new(), t));
            }
            infer_ty_with_env(body, table, states, params, &next)
        }
        ActionExpr::Neg(a) | ActionExpr::Abs(a) | ActionExpr::BitNot(a) => {
            infer_ty_with_env(a, table, states, params, env)
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b)
        | ActionExpr::BitOp(_, a, b) => infer_ty_with_env(a, table, states, params, env)
            .or_else(|| infer_ty_with_env(b, table, states, params, env)),
        ActionExpr::Clamp(a, b, c) => infer_ty_with_env(a, table, states, params, env)
            .or_else(|| infer_ty_with_env(b, table, states, params, env))
            .or_else(|| infer_ty_with_env(c, table, states, params, env)),
        ActionExpr::If(_, t, f) => infer_ty_with_env(t, table, states, params, env)
            .or_else(|| infer_ty_with_env(f, table, states, params, env)),
        _ => infer_action_expr_type(expr, table, states, params),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_c_expr(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> (String, ScalarType) {
    emit_c_expr_env(expr, table, states, params, hint, &[], prelude, seq, indent)
}

#[allow(clippy::too_many_arguments)]
fn emit_c_expr_env(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
    env: &[(String, String, ScalarType)],
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> (String, ScalarType) {
    match expr {
        ActionExpr::Var(v) => {
            if let Some((_, c_str, ty)) = env.iter().rev().find(|(n, _, _)| n == v) {
                (c_str.clone(), *ty)
            } else if v == "capacity" {
                ("((uint32_t)capacity)".to_string(), ScalarType::U32)
            } else if let Some(p) = params.iter().find(|p| p.name == *v) {
                (format!("param_{}", p.name), p.ty)
            } else {
                let st = states.iter().find(|s| s.name == *v).unwrap();
                (format!("state->{}", st.name), st.ty)
            }
        }
        ActionExpr::Let(bindings, body) => {
            let mut next_env = env.to_vec();
            for (var, ve) in bindings {
                let vh = infer_ty_with_env(ve, table, states, params, &next_env);
                let (vc, vty) =
                    emit_c_expr_env(ve, table, states, params, vh, &next_env, prelude, seq, indent);
                *seq += 1;
                let sym = format!("_ermn_let_{}", *seq);
                let _ = writeln!(prelude, "{indent}const {} {sym} = {vc};\n{indent}(void){sym};", c_scalar_type(vty));
                next_env.push((var.clone(), sym, vty));
            }
            emit_c_expr_env(body, table, states, params, hint, &next_env, prelude, seq, indent)
        }
        ActionExpr::LitBool(b) => (
            if *b { "true" } else { "false" }.to_string(),
            ScalarType::Bool,
        ),
        ActionExpr::LitF32(v) => (format!("{v:.8e}f"), ScalarType::F32),
        ActionExpr::LitInt(iv) => match hint.unwrap_or(ScalarType::U32) {
            ScalarType::F32 => (format!("{:.8e}f", *iv as f32), ScalarType::F32),
            ScalarType::I32 => (
                format!("((int32_t)0x{:08x}u)", (*iv as i32) as u32),
                ScalarType::I32,
            ),
            _ => (format!("0x{:08x}u", *iv as u32), ScalarType::U32),
        },
        ActionExpr::At { col, idx } => {
            let cs = table.find_column(col).unwrap();
            let (is, ity) = emit_c_expr_env(
                idx,
                table,
                states,
                params,
                Some(ScalarType::U32),
                env,
                prelude,
                seq,
                indent,
            );
            let iu = coerce_c(is, ity, ScalarType::U32);
            if cs.ty == ScalarType::Bool {
                (format!("(cols->{col}[(size_t)({iu})] != 0u)"), ScalarType::Bool)
            } else {
                (format!("cols->{col}[(size_t)({iu})]"), cs.ty)
            }
        }
        ActionExpr::Old(inner) => {
            emit_c_expr_env(inner, table, states, params, hint, env, prelude, seq, indent)
        }
        ActionExpr::Not(a) => {
            let (sa, _) = emit_c_expr_env(
                a,
                table,
                states,
                params,
                Some(ScalarType::Bool),
                env,
                prelude,
                seq,
                indent,
            );
            (format!("(!({sa}))"), ScalarType::Bool)
        }
        ActionExpr::Logic(op, a, b) => {
            let (sa, _) = emit_c_expr_env(
                a,
                table,
                states,
                params,
                Some(ScalarType::Bool),
                env,
                prelude,
                seq,
                indent,
            );
            let sub_ind = format!("{indent}    ");
            let mut sub_p = String::new();
            let (sb, _) = emit_c_expr_env(
                b,
                table,
                states,
                params,
                Some(ScalarType::Bool),
                env,
                &mut sub_p,
                seq,
                &sub_ind,
            );
            if !sub_p.is_empty() {
                *seq += 1;
                let sc_id = *seq;
                let sym = format!("_ermn_sc_{sc_id}");
                let (init, guard) = match op {
                    LogicOp::And => ("false", strip_outer_parens(&sa).to_string()),
                    LogicOp::Or => ("true", format!("!({sa})")),
                };
                let _ = writeln!(prelude, "{indent}bool {sym} = {init};");
                let _ = writeln!(prelude, "{indent}if ({guard}) {{");
                prelude.push_str(&sub_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = ({sb});");
                let _ = writeln!(prelude, "{indent}}}");
                (sym, ScalarType::Bool)
            } else {
                let sym = match op {
                    LogicOp::And => "&&",
                    LogicOp::Or => "||",
                };
                (format!("(({sa}) {sym} ({sb}))"), ScalarType::Bool)
            }
        }
        ActionExpr::Implies(a, b) => {
            let (sa, _) = emit_c_expr_env(
                a,
                table,
                states,
                params,
                Some(ScalarType::Bool),
                env,
                prelude,
                seq,
                indent,
            );
            let sub_ind = format!("{indent}    ");
            let mut sub_p = String::new();
            let (sb, _) = emit_c_expr_env(
                b,
                table,
                states,
                params,
                Some(ScalarType::Bool),
                env,
                &mut sub_p,
                seq,
                &sub_ind,
            );
            if !sub_p.is_empty() {
                *seq += 1;
                let sc_id = *seq;
                let sym = format!("_ermn_sc_{sc_id}");
                let _ = writeln!(prelude, "{indent}bool {sym} = true;");
                let _ = writeln!(prelude, "{indent}if ({}) {{", strip_outer_parens(&sa));
                prelude.push_str(&sub_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = ({sb});");
                let _ = writeln!(prelude, "{indent}}}");
                (sym, ScalarType::Bool)
            } else {
                (format!("((!({sa})) || ({sb}))"), ScalarType::Bool)
            }
        }
        ActionExpr::If(c, t, f) => {
            let ty = infer_ty_with_env(t, table, states, params, env)
                .or_else(|| infer_ty_with_env(f, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sc, _) = emit_c_expr_env(
                c,
                table,
                states,
                params,
                Some(ScalarType::Bool),
                env,
                prelude,
                seq,
                indent,
            );
            let sub_ind = format!("{indent}    ");
            let mut t_p = String::new();
            let (st, tt) = emit_c_expr_env(
                t,
                table,
                states,
                params,
                Some(ty),
                env,
                &mut t_p,
                seq,
                &sub_ind,
            );
            let mut f_p = String::new();
            let (sf, tf) = emit_c_expr_env(
                f,
                table,
                states,
                params,
                Some(ty),
                env,
                &mut f_p,
                seq,
                &sub_ind,
            );
            if !t_p.is_empty() || !f_p.is_empty() {
                *seq += 1;
                let sym = format!("_ermn_sel_{}", *seq);
                let zero = if ty == ScalarType::Bool {
                    "false".to_string()
                } else {
                    format!("({})0", c_scalar_type(ty))
                };
                let _ = writeln!(prelude, "{indent}{} {sym} = {zero};", c_scalar_type(ty));
                let _ = writeln!(prelude, "{indent}if ({}) {{", strip_outer_parens(&sc));
                prelude.push_str(&t_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = {};", coerce_c(st, tt, ty));
                let _ = writeln!(prelude, "{indent}}} else {{");
                prelude.push_str(&f_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = {};", coerce_c(sf, tf, ty));
                let _ = writeln!(prelude, "{indent}}}");
                (sym, ty)
            } else {
                (
                    format!(
                        "(({sc}) ? ({}) : ({}))",
                        coerce_c(st, tt, ty),
                        coerce_c(sf, tf, ty)
                    ),
                    ty,
                )
            }
        }
        ActionExpr::ToF32(a) => {
            let lit_hint = match a.as_ref() {
                ActionExpr::LitInt(v) if *v < 0 => Some(ScalarType::I32),
                _ => None,
            };
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, lit_hint, env, prelude, seq, indent);
            (coerce_c(sa, ta, ScalarType::F32), ScalarType::F32)
        }
        ActionExpr::ToI32(a) => {
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, None, env, prelude, seq, indent);
            (coerce_c(sa, ta, ScalarType::I32), ScalarType::I32)
        }
        ActionExpr::ToU32(a) => {
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, None, env, prelude, seq, indent);
            (coerce_c(sa, ta, ScalarType::U32), ScalarType::U32)
        }
        ActionExpr::BitNot(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, Some(ty), env, prelude, seq, indent);
            let cu = coerce_c(sa, ta, ScalarType::U32);
            (coerce_c(format!("(~({cu}))"), ScalarType::U32, ty), ty)
        }
        ActionExpr::BitOp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, Some(ty), env, prelude, seq, indent);
            let (sb, tb) =
                emit_c_expr_env(b, table, states, params, Some(ty), env, prelude, seq, indent);
            let cu_a = coerce_c(sa, ta, ScalarType::U32);
            let cu_b = coerce_c(sb, tb, ScalarType::U32);
            let s = match op {
                BinIntOp::BitAnd => coerce_c(format!("(({cu_a}) & ({cu_b}))"), ScalarType::U32, ty),
                BinIntOp::BitOr => coerce_c(format!("(({cu_a}) | ({cu_b}))"), ScalarType::U32, ty),
                BinIntOp::BitXor => coerce_c(format!("(({cu_a}) ^ ({cu_b}))"), ScalarType::U32, ty),
                BinIntOp::Shl => coerce_c(
                    format!("(({cu_a}) << (({cu_b}) & 31u))"),
                    ScalarType::U32,
                    ty,
                ),
                BinIntOp::Shr => {
                    if ty == ScalarType::I32 {
                        *seq += 1;
                        let id = *seq;
                        let _ = writeln!(prelude, "{indent}const uint32_t _ermn_act_sa_{id} = ({cu_a});");
                        let _ = writeln!(prelude, "{indent}const uint32_t _ermn_act_sb_{id} = (({cu_b}) & 31u);");
                        format!(
                            "((int32_t)(_ermn_act_sb_{id} == 0u ? _ermn_act_sa_{id} : ((_ermn_act_sa_{id} >> _ermn_act_sb_{id}) | ((_ermn_act_sa_{id} & 0x80000000u) ? (~0u << (32u - _ermn_act_sb_{id})) : 0u))))"
                        )
                    } else {
                        format!("(({cu_a}) >> (({cu_b}) & 31u))")
                    }
                }
            };
            (s, ty)
        }
        ActionExpr::Cmp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .unwrap_or(ScalarType::U32);
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, Some(ty), env, prelude, seq, indent);
            let (sb, tb) =
                emit_c_expr_env(b, table, states, params, Some(ty), env, prelude, seq, indent);
            let ca = coerce_c(sa, ta, ty);
            let cb = coerce_c(sb, tb, ty);
            let sym = match op {
                RelOp::Eq => "==",
                RelOp::Ne => "!=",
                RelOp::Lt => "<",
                RelOp::Le => "<=",
                RelOp::Gt => ">",
                RelOp::Ge => ">=",
            };
            (format!("(({ca}) {sym} ({cb}))"), ScalarType::Bool)
        }
        ActionExpr::Neg(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, Some(ty), env, prelude, seq, indent);
            let ca = coerce_c(sa, ta, ty);
            if ty == ScalarType::F32 {
                (format!("(-({ca}))"), ScalarType::F32)
            } else {
                let cu = coerce_c(ca, ty, ScalarType::U32);
                (coerce_c(format!("(0u - ({cu}))"), ScalarType::U32, ty), ty)
            }
        }
        ActionExpr::Abs(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, Some(ty), env, prelude, seq, indent);
            let ca = coerce_c(sa, ta, ty);
            if ty == ScalarType::F32 {
                (format!("erminea_act_abs_f32({ca})"), ScalarType::F32)
            } else if ty == ScalarType::I32 {
                *seq += 1;
                let id = *seq;
                let _ = writeln!(prelude, "{indent}const int32_t _ermn_act_abs_{id} = ({ca});");
                (
                    format!("(_ermn_act_abs_{id} < 0 ? ((int32_t)(0u - (uint32_t)_ermn_act_abs_{id})) : _ermn_act_abs_{id})"),
                    ty,
                )
            } else {
                (ca, ty)
            }
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) =
                emit_c_expr_env(a, table, states, params, Some(ty), env, prelude, seq, indent);
            let (sb, tb) =
                emit_c_expr_env(b, table, states, params, Some(ty), env, prelude, seq, indent);
            let ca = coerce_c(sa, ta, ty);
            let cb = coerce_c(sb, tb, ty);
            let s = match expr {
                ActionExpr::Min(..) => {
                    *seq += 1;
                    let id = *seq;
                    let cty = c_scalar_type(ty);
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_ml_{id} = ({ca});");
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_mr_{id} = ({cb});");
                    format!("(_ermn_act_ml_{id} < _ermn_act_mr_{id} ? _ermn_act_ml_{id} : _ermn_act_mr_{id})")
                }
                ActionExpr::Max(..) => {
                    *seq += 1;
                    let id = *seq;
                    let cty = c_scalar_type(ty);
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_xl_{id} = ({ca});");
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_xr_{id} = ({cb});");
                    format!("(_ermn_act_xl_{id} > _ermn_act_xr_{id} ? _ermn_act_xl_{id} : _ermn_act_xr_{id})")
                }
                ActionExpr::Div(..) if ty == ScalarType::I32 => {
                    *seq += 1;
                    let id = *seq;
                    let _ = writeln!(prelude, "{indent}const int32_t _ermn_act_da_{id} = ({ca});");
                    let _ = writeln!(prelude, "{indent}const int32_t _ermn_act_db_{id} = ({cb});");
                    format!(
                        "(_ermn_act_db_{id} != 0 ? ((_ermn_act_da_{id} == INT32_MIN && _ermn_act_db_{id} == -1) ? INT32_MIN : (_ermn_act_da_{id} / _ermn_act_db_{id})) : 0)"
                    )
                }
                ActionExpr::Div(..) if ty != ScalarType::F32 => {
                    *seq += 1;
                    let id = *seq;
                    let cty = c_scalar_type(ty);
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_da_{id} = ({ca});");
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_db_{id} = ({cb});");
                    format!("(_ermn_act_db_{id} != 0 ? (_ermn_act_da_{id} / _ermn_act_db_{id}) : 0)")
                }
                _ => {
                    let sym = match expr {
                        ActionExpr::Add(..) => "+",
                        ActionExpr::Sub(..) => "-",
                        ActionExpr::Mul(..) => "*",
                        ActionExpr::Div(..) => "/",
                        _ => unreachable!(),
                    };
                    if ty == ScalarType::I32 {
                        let cua = coerce_c(ca, ScalarType::I32, ScalarType::U32);
                        let cub = coerce_c(cb, ScalarType::I32, ScalarType::U32);
                        coerce_c(
                            format!("(({cua}) {sym} ({cub}))"),
                            ScalarType::U32,
                            ScalarType::I32,
                        )
                    } else {
                        format!("(({ca}) {sym} ({cb}))")
                    }
                }
            };
            (s, ty)
        }
        ActionExpr::Clamp(x, lo, hi) => {
            let ty = infer_ty_with_env(x, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sx, tx) =
                emit_c_expr_env(x, table, states, params, Some(ty), env, prelude, seq, indent);
            let (slo, tlo) =
                emit_c_expr_env(lo, table, states, params, Some(ty), env, prelude, seq, indent);
            let (shi, thi) =
                emit_c_expr_env(hi, table, states, params, Some(ty), env, prelude, seq, indent);
            let cx = coerce_c(sx, tx, ty);
            let clo = coerce_c(slo, tlo, ty);
            let chi = coerce_c(shi, thi, ty);
            *seq += 1;
            let id = *seq;
            let cty = c_scalar_type(ty);
            let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_cx_{id} = ({cx});");
            let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_clo_{id} = ({clo});");
            let _ = writeln!(prelude, "{indent}const {cty} _ermn_act_chi_{id} = ({chi});");
            (
                format!("((_ermn_act_cx_{id} < _ermn_act_clo_{id}) ? _ermn_act_clo_{id} : ((_ermn_act_cx_{id} > _ermn_act_chi_{id}) ? _ermn_act_chi_{id} : _ermn_act_cx_{id}))"),
                ty,
            )
        }
    }
}


fn expr_uses_old_or_witness_k(e: &ActionExpr) -> bool {
    match e {
        ActionExpr::Var(v) => v == "k",
        ActionExpr::Old(_) => true,
        ActionExpr::LitBool(_) | ActionExpr::LitInt(_) | ActionExpr::LitF32(_) => false,
        ActionExpr::At { idx, .. }
        | ActionExpr::Not(idx)
        | ActionExpr::Neg(idx)
        | ActionExpr::Abs(idx)
        | ActionExpr::BitNot(idx)
        | ActionExpr::ToF32(idx)
        | ActionExpr::ToI32(idx)
        | ActionExpr::ToU32(idx) => expr_uses_old_or_witness_k(idx),
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b)
        | ActionExpr::BitOp(_, a, b)
        | ActionExpr::Cmp(_, a, b)
        | ActionExpr::Logic(_, a, b)
        | ActionExpr::Implies(a, b) => {
            expr_uses_old_or_witness_k(a) || expr_uses_old_or_witness_k(b)
        }
        ActionExpr::Clamp(a, b, c) | ActionExpr::If(a, b, c) => {
            expr_uses_old_or_witness_k(a)
                || expr_uses_old_or_witness_k(b)
                || expr_uses_old_or_witness_k(c)
        }
        ActionExpr::Let(bindings, body) => {
            bindings
                .iter()
                .any(|(_, ve)| expr_uses_old_or_witness_k(ve))
                || expr_uses_old_or_witness_k(body)
        }
    }
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            return s;
        }
        let mut depth = 0i32;
        let mut wraps_all = true;
        let mut in_str: Option<u8> = None;
        let mut escaped = false;
        for (i, &b) in bytes.iter().enumerate() {
            if let Some(q) = in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == q {
                    in_str = None;
                }
                continue;
            }
            if b == b'"' || b == b'\'' {
                in_str = Some(b);
            } else if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 && i + 1 < bytes.len() {
                    wraps_all = false;
                    break;
                }
            }
        }
        if wraps_all && depth == 0 && in_str.is_none() {
            s = &s[1..s.len() - 1];
        } else {
            return s;
        }
    }
}

pub fn emit_c11_state_and_actions(stem: &str, spec: &SpecModule, table: &TableSpec) -> String {
    if spec.domains.is_empty() && spec.states.is_empty() && spec.discrete_actions.is_empty() {
        return String::new();
    }
    let mut h = String::new();
    emit_c11_domains(&mut h, "DOMAINS", stem, &spec.domains);
    if spec.states.is_empty() && spec.discrete_actions.is_empty() {
        return h;
    }
    let _ = writeln!(h, "/* Bitwuzla QF_ABVFP Proved Discrete UI/Domain State & O(1) Actions */");
    h.push_str("#ifndef NDEBUG\n#include <assert.h>\n#define ERMINEA_ACTION_ENSURES_ASSERT(cond) assert(cond)\n#else\n#define ERMINEA_ACTION_ENSURES_ASSERT(cond) ((void)0)\n#endif\n");
    h.push_str("#ifndef ERMINEA_ACT_HELPERS_DEFINED\n#define ERMINEA_ACT_HELPERS_DEFINED\n");
    h.push_str("static inline uint32_t erminea_act_f32_to_u32(float x) { if (!(x == x) || x <= 0.0f) return 0u; if (x >= 4294967296.0f) return 0xFFFFFFFFu; return (uint32_t)x; }\n");
    h.push_str("static inline int32_t erminea_act_f32_to_i32(float x) { if (!(x == x)) return 0; if (x <= -2147483648.0f) return (-2147483647 - 1); if (x >= 2147483648.0f) return 2147483647; return (int32_t)x; }\n");
    h.push_str("static inline float erminea_act_abs_f32(float v) { union { float f; uint32_t u; } _u = { v }; _u.u &= 0x7FFFFFFFu; return _u.f; }\n");
    h.push_str("#endif /* ERMINEA_ACT_HELPERS_DEFINED */\n\n");
    let _ = writeln!(h, "typedef struct {stem}_state {{");
    if spec.states.is_empty() {
        let _ = writeln!(h, "    uint8_t _reserved;");
    } else {
        for st in &spec.states {
            let _ = writeln!(h, "    {} {};", c_scalar_type(st.ty), st.name);
        }
    }
    let _ = writeln!(h, "}} {stem}_state;\n");

    let _ = writeln!(h, "static inline {stem}_state {stem}_state_init(void) {{");
    let _ = writeln!(h, "    {stem}_state s;");
    if spec.states.is_empty() {
        let _ = writeln!(h, "    s._reserved = 0u;");
    } else {
        for st in &spec.states {
            let _ = writeln!(h, "    s.{} = {};", st.name, c_action_val(st.init));
        }
    }
    let _ = writeln!(h, "    return s;");
    let _ = writeln!(h, "}}\n");

    for act in &spec.discrete_actions {
        if act.table != table.name {
            continue;
        }
        if let Some(c_fn) = &act.c_unsafe_fn {
            let mut cb_td = format!("typedef void (*{c_fn}_fn)({stem}_state *state, size_t capacity");
            for col in table.columns.iter().filter(|c| c.ty.is_hot_kernel_scalar()) {
                let writable = act.modifies_cols.iter().any(|m| m == &col.name);
                let qual = if writable { "" } else { "const " };
                let _ = write!(cb_td, ", {qual}{} * restrict col_{}", c_col_storage_type(col.ty), col.name);
            }
            for p in &act.params {
                let _ = write!(cb_td, ", {} param_{}", c_scalar_type(p.ty), p.name);
            }
            cb_td.push_str(", void *unsafe_ctx);");
            let _ = writeln!(h, "{cb_td}\n");
        }
        let mut sig = format!(
            "static inline bool {stem}_action_{}({stem}_state *state, const {stem}_columns *cols, size_t capacity",
            act.name
        );
        for p in &act.params {
            let _ = write!(sig, ", {} param_{}", c_scalar_type(p.ty), p.name);
        }
        if let Some(c_fn) = &act.c_unsafe_fn {
            let _ = write!(sig, ", {c_fn}_fn unsafe_hook, void *unsafe_ctx");
        }
        sig.push_str(") {");
        let _ = writeln!(h, "{sig}");
        let _ = writeln!(h, "    (void)state; (void)cols; (void)capacity;");
        for p in &act.params {
            let _ = writeln!(h, "    (void)param_{};", p.name);
        }
        let mut expr_seq = 0usize;
        for p in &act.params {
            if let Some(pg) = p.range_guard_expr() {
                let mut pre = String::new();
                let (pc, _) = emit_c_expr(
                    &pg,
                    table,
                    &spec.states,
                    &act.params,
                    Some(ScalarType::Bool),
                    &mut pre,
                    &mut expr_seq,
                    "    ",
                );
                h.push_str(&pre);
                let _ = writeln!(h, "    if (!({pc})) {{ return false; }}");
            }
        }
        for req in &act.requires {
            let mut pre = String::new();
            let (rc, _) = emit_c_expr(
                req,
                table,
                &spec.states,
                &act.params,
                Some(ScalarType::Bool),
                &mut pre,
                &mut expr_seq,
                "    ",
            );
            h.push_str(&pre);
            let _ = writeln!(h, "    if (!({rc})) {{ return false; }}");
        }
        for (i, cm) in act.col_mutations.iter().enumerate() {
            let cs = table.find_column(&cm.col).unwrap();
            let mut ipre = String::new();
            let (idx_c, idx_ty) = emit_c_expr(
                &cm.idx,
                table,
                &spec.states,
                &act.params,
                Some(ScalarType::U32),
                &mut ipre,
                &mut expr_seq,
                "    ",
            );
            let idx_u = coerce_c(idx_c, idx_ty, ScalarType::U32);
            let mut vpre = String::new();
            let (val_c, val_ty) = emit_c_expr(
                &cm.value,
                table,
                &spec.states,
                &act.params,
                Some(cs.ty),
                &mut vpre,
                &mut expr_seq,
                "    ",
            );
            let val_co = coerce_c(val_c, val_ty, cs.ty);
            h.push_str(&ipre);
            h.push_str(&vpre);
            let _ = writeln!(h, "    const size_t mut_idx_{i} = (size_t)({idx_u});");
            let _ = writeln!(
                h,
                "    const {} mut_val_{i} = {val_co};",
                c_scalar_type(cs.ty)
            );
        }
        for (j, sm) in act.state_mutations.iter().enumerate() {
            let st = spec.states.iter().find(|s| s.name == sm.state_var).unwrap();
            let mut pre = String::new();
            let (val_c, val_ty) = emit_c_expr(
                &sm.value,
                table,
                &spec.states,
                &act.params,
                Some(st.ty),
                &mut pre,
                &mut expr_seq,
                "    ",
            );
            let val_co = coerce_c(val_c, val_ty, st.ty);
            h.push_str(&pre);
            let _ = writeln!(
                h,
                "    const {} st_val_{j} = {val_co};",
                c_scalar_type(st.ty)
            );
        }
        for (i, cm) in act.col_mutations.iter().enumerate() {
            let cs = table.find_column(&cm.col).unwrap();
            if cs.ty == ScalarType::Bool {
                let _ = writeln!(h, "    cols->{}[mut_idx_{i}] = mut_val_{i} ? 1u : 0u;", cm.col);
            } else {
                let _ = writeln!(h, "    cols->{}[mut_idx_{i}] = mut_val_{i};", cm.col);
            }
        }
        for (j, sm) in act.state_mutations.iter().enumerate() {
            let _ = writeln!(h, "    state->{} = st_val_{j};", sm.state_var);
        }
        if act.c_unsafe_fn.is_some() {
            let mut call = String::from("    if (unsafe_hook) { unsafe_hook(state, capacity");
            for col in table.columns.iter().filter(|c| c.ty.is_hot_kernel_scalar()) {
                let _ = write!(call, ", cols->{}", col.name);
            }
            for p in &act.params {
                let _ = write!(call, ", param_{}", p.name);
            }
            call.push_str(", unsafe_ctx); }");
            let _ = writeln!(h, "{call}");
        }
        if act.verify_tier != ActionVerifyTier::Proved {
            for ens in &act.ensures {
                if !expr_uses_old_or_witness_k(ens) {
                    let mut pre = String::new();
                    let (ec, _) = emit_c_expr(
                        ens,
                        table,
                        &spec.states,
                        &act.params,
                        Some(ScalarType::Bool),
                        &mut pre,
                        &mut expr_seq,
                        "        ",
                    );
                    if pre.is_empty() {
                        let _ = writeln!(h, "    ERMINEA_ACTION_ENSURES_ASSERT({ec});");
                    } else {
                        h.push_str("#ifndef NDEBUG\n    {\n");
                        h.push_str(&pre);
                        let _ = writeln!(h, "        ERMINEA_ACTION_ENSURES_ASSERT({ec});");
                        h.push_str("    }\n#endif\n");
                    }
                }
            }
        }
        let _ = writeln!(h, "    return true;");
        let _ = writeln!(h, "}}\n");
    }
    h
}

fn coerce_js(expr: String, from: ScalarType, to: ScalarType) -> String {
    if from == to {
        return expr;
    }
    match (from, to) {
        (ScalarType::F32, ScalarType::U32) => format!("((({expr}) !== ({expr}) || ({expr}) <= 0) ? 0 : (({expr}) >= 4294967296 ? 4294967295 : (({expr}) | 0) >>> 0))"),
        (ScalarType::F32, ScalarType::I32) => format!("((({expr}) !== ({expr})) ? 0 : (({expr}) <= -2147483648 ? -2147483648 : (({expr}) >= 2147483648 ? 2147483647 : (({expr}) | 0))))"),
        (_, ScalarType::Bool) => format!("Boolean({expr})"),
        (_, ScalarType::U32) => format!("(({expr}) >>> 0)"),
        (_, ScalarType::I32) => format!("(({expr}) | 0)"),
        (_, ScalarType::F32) => format!("Math.fround({expr})"),
        _ => expr,
    }
}

fn emit_js_expr(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
) -> (String, ScalarType) {
    emit_js_expr_env(expr, table, states, params, hint, &[])
}

fn emit_js_expr_env(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
    env: &[(String, String, ScalarType)],
) -> (String, ScalarType) {
    match expr {
        ActionExpr::Var(v) => {
            if let Some((_, j_str, ty)) = env.iter().rev().find(|(n, _, _)| n == v) {
                (j_str.clone(), *ty)
            } else if v == "capacity" {
                ("(capacity >>> 0)".to_string(), ScalarType::U32)
            } else if let Some(p) = params.iter().find(|p| p.name == *v) {
                let raw = format!("params[{:?}]", p.name);
                let wrapped = match p.ty {
                    ScalarType::Bool => format!("Boolean({raw})"),
                    ScalarType::U32 => format!("(({raw}) >>> 0)"),
                    ScalarType::I32 => format!("(({raw}) | 0)"),
                    ScalarType::F32 => format!("Math.fround({raw})"),
                    _ => raw,
                };
                (wrapped, p.ty)
            } else {
                let st = states.iter().find(|s| s.name == *v).unwrap();
                (format!("state[{:?}]", st.name), st.ty)
            }
        }
        ActionExpr::Let(bindings, body) => {
            let mut next_env = env.to_vec();
            let mut bound_vals = Vec::with_capacity(bindings.len());
            let base = env.len();
            for (i, (var, ve)) in bindings.iter().enumerate() {
                let vh = infer_ty_with_env(ve, table, states, params, &next_env);
                let (vj, vty) = emit_js_expr_env(ve, table, states, params, vh, &next_env);
                let sym = format!("_let_{}_{}", base, i);
                next_env.push((var.clone(), sym.clone(), vty));
                bound_vals.push((sym, vj));
            }
            let (mut body_j, bty) = emit_js_expr_env(body, table, states, params, hint, &next_env);
            for (sym, vj) in bound_vals.into_iter().rev() {
                body_j = format!("(({sym}) => ({body_j}))({vj})");
            }
            (body_j, bty)
        }
        ActionExpr::LitBool(b) => (
            if *b { "true" } else { "false" }.to_string(),
            ScalarType::Bool,
        ),
        ActionExpr::LitF32(v) => (format!("Math.fround({v:.8e})"), ScalarType::F32),
        ActionExpr::LitInt(iv) => match hint.unwrap_or(ScalarType::U32) {
            ScalarType::F32 => (format!("Math.fround({:.8e})", *iv as f32), ScalarType::F32),
            ScalarType::I32 => (format!("({})", *iv as i32), ScalarType::I32),
            _ => (format!("{}", *iv as u32), ScalarType::U32),
        },
        ActionExpr::At { col, idx } => {
            let cs = table.find_column(col).unwrap();
            let (is, ity) = emit_js_expr_env(idx, table, states, params, Some(ScalarType::U32), env);
            let iu = coerce_js(is, ity, ScalarType::U32);
            if cs.ty == ScalarType::Bool {
                (format!("(columns[{col:?}][{iu}] !== 0)"), ScalarType::Bool)
            } else {
                (format!("columns[{col:?}][{iu}]"), cs.ty)
            }
        }
        ActionExpr::Old(inner) => emit_js_expr_env(inner, table, states, params, hint, env),
        ActionExpr::Not(a) => {
            let (sa, _) = emit_js_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            (format!("(!({sa}))"), ScalarType::Bool)
        }
        ActionExpr::Logic(op, a, b) => {
            let (sa, _) = emit_js_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            let (sb, _) = emit_js_expr_env(b, table, states, params, Some(ScalarType::Bool), env);
            let sym = match op {
                LogicOp::And => "&&",
                LogicOp::Or => "||",
            };
            (format!("(({sa}) {sym} ({sb}))"), ScalarType::Bool)
        }
        ActionExpr::Implies(a, b) => {
            let (sa, _) = emit_js_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            let (sb, _) = emit_js_expr_env(b, table, states, params, Some(ScalarType::Bool), env);
            (format!("((!({sa})) || ({sb}))"), ScalarType::Bool)
        }
        ActionExpr::If(c, t, f) => {
            let ty = infer_ty_with_env(t, table, states, params, env)
                .or_else(|| infer_ty_with_env(f, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sc, _) = emit_js_expr_env(c, table, states, params, Some(ScalarType::Bool), env);
            let (st, tt) = emit_js_expr_env(t, table, states, params, Some(ty), env);
            let (sf, tf) = emit_js_expr_env(f, table, states, params, Some(ty), env);
            (
                format!(
                    "(({sc}) ? ({}) : ({}))",
                    coerce_js(st, tt, ty),
                    coerce_js(sf, tf, ty)
                ),
                ty,
            )
        }
        ActionExpr::ToF32(a) => {
            let lit_hint = match a.as_ref() {
                ActionExpr::LitInt(v) if *v < 0 => Some(ScalarType::I32),
                _ => None,
            };
            let (sa, ta) = emit_js_expr_env(a, table, states, params, lit_hint, env);
            (coerce_js(sa, ta, ScalarType::F32), ScalarType::F32)
        }
        ActionExpr::ToI32(a) => {
            let (sa, ta) = emit_js_expr_env(a, table, states, params, None, env);
            (coerce_js(sa, ta, ScalarType::I32), ScalarType::I32)
        }
        ActionExpr::ToU32(a) => {
            let (sa, ta) = emit_js_expr_env(a, table, states, params, None, env);
            (coerce_js(sa, ta, ScalarType::U32), ScalarType::U32)
        }
        ActionExpr::BitNot(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_js_expr_env(a, table, states, params, Some(ty), env);
            let ca = coerce_js(sa, ta, ty);
            if ty == ScalarType::I32 {
                (format!("(~({ca}))"), ScalarType::I32)
            } else {
                (format!("((~({ca})) >>> 0)"), ScalarType::U32)
            }
        }
        ActionExpr::BitOp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_js_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_js_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_js(sa, ta, ty);
            let cb = coerce_js(sb, tb, ty);
            let raw = match op {
                BinIntOp::BitAnd => format!("(({ca}) & ({cb}))"),
                BinIntOp::BitOr => format!("(({ca}) | ({cb}))"),
                BinIntOp::BitXor => format!("(({ca}) ^ ({cb}))"),
                BinIntOp::Shl => format!("(({ca}) << (({cb}) & 31))"),
                BinIntOp::Shr => {
                    if ty == ScalarType::I32 {
                        format!("(({ca}) >> (({cb}) & 31))")
                    } else {
                        format!("(({ca}) >>> (({cb}) & 31))")
                    }
                }
            };
            if ty == ScalarType::I32 {
                (format!("({raw} | 0)"), ScalarType::I32)
            } else {
                (format!("({raw} >>> 0)"), ScalarType::U32)
            }
        }
        ActionExpr::Cmp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_js_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_js_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_js(sa, ta, ty);
            let cb = coerce_js(sb, tb, ty);
            let sym = match op {
                RelOp::Eq => "===",
                RelOp::Ne => "!==",
                RelOp::Lt => "<",
                RelOp::Le => "<=",
                RelOp::Gt => ">",
                RelOp::Ge => ">=",
            };
            (format!("(({ca}) {sym} ({cb}))"), ScalarType::Bool)
        }
        ActionExpr::Neg(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sa, ta) = emit_js_expr_env(a, table, states, params, Some(ty), env);
            let ca = coerce_js(sa, ta, ty);
            match ty {
                ScalarType::F32 => (format!("Math.fround(-({ca}))"), ScalarType::F32),
                ScalarType::I32 => (format!("((-({ca})) | 0)"), ScalarType::I32),
                _ => (format!("((-({ca})) >>> 0)"), ScalarType::U32),
            }
        }
        ActionExpr::Abs(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sa, ta) = emit_js_expr_env(a, table, states, params, Some(ty), env);
            let ca = coerce_js(sa, ta, ty);
            match ty {
                ScalarType::F32 => (format!("Math.fround(Math.abs({ca}))"), ScalarType::F32),
                ScalarType::U32 => (format!("(({ca}) >>> 0)"), ScalarType::U32),
                _ => (format!("(Math.abs({ca}) | 0)"), ty),
            }
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_js_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_js_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_js(sa, ta, ty);
            let cb = coerce_js(sb, tb, ty);
            let s = match expr {
                ActionExpr::Min(..) => format!("(({ca}) < ({cb}) ? ({ca}) : ({cb}))"),
                ActionExpr::Max(..) => format!("(({ca}) > ({cb}) ? ({ca}) : ({cb}))"),
                ActionExpr::Mul(..) if ty != ScalarType::F32 => {
                    let prod = format!("Math.imul({ca}, {cb})");
                    if ty == ScalarType::U32 {
                        format!("({prod} >>> 0)")
                    } else {
                        prod
                    }
                }
                ActionExpr::Div(..) if ty != ScalarType::F32 => {
                    if ty == ScalarType::U32 {
                        format!("(({cb}) !== 0 ? (((({ca}) >>> 0) / (({cb}) >>> 0)) >>> 0) : 0)")
                    } else {
                        format!("(({cb}) !== 0 ? (((({ca}) | 0) / (({cb}) | 0)) | 0) : 0)")
                    }
                }
                _ => {
                    let sym = match expr {
                        ActionExpr::Add(..) => "+",
                        ActionExpr::Sub(..) => "-",
                        ActionExpr::Mul(..) => "*",
                        ActionExpr::Div(..) => "/",
                        _ => unreachable!(),
                    };
                    match ty {
                        ScalarType::F32 => format!("Math.fround(({ca}) {sym} ({cb}))"),
                        ScalarType::I32 => format!("((({ca}) {sym} ({cb})) | 0)"),
                        _ => format!("((({ca}) {sym} ({cb})) >>> 0)"),
                    }
                }
            };
            (s, ty)
        }
        ActionExpr::Clamp(x, lo, hi) => {
            let ty = infer_ty_with_env(x, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sx, tx) = emit_js_expr_env(x, table, states, params, Some(ty), env);
            let (slo, tlo) = emit_js_expr_env(lo, table, states, params, Some(ty), env);
            let (shi, thi) = emit_js_expr_env(hi, table, states, params, Some(ty), env);
            let cx = coerce_js(sx, tx, ty);
            let clo = coerce_js(slo, tlo, ty);
            let chi = coerce_js(shi, thi, ty);
            (
                format!("((({cx}) < ({clo})) ? ({clo}) : ((({cx}) > ({chi})) ? ({chi}) : ({cx})))"),
                ty,
            )
        }
    }
}

pub fn emit_js_state_and_actions(spec: &SpecModule, table: &TableSpec) -> String {
    let mut j = String::new();
    let act_names: Vec<String> = spec
        .discrete_actions
        .iter()
        .filter(|a| a.table == table.name)
        .map(|a| format!("{:?}", a.name))
        .collect();
    let _ = writeln!(j, "export const ACTION_NAMES = [{}];\n", act_names.join(", "));

    let _ = writeln!(j, "export function createInitialState() {{");
    let _ = writeln!(j, "  return {{");
    for st in &spec.states {
        let init_js = match st.init {
            ActionVal::Bool(b) => if b { "true" } else { "false" }.to_string(),
            ActionVal::U32(x) => format!("{x}"),
            ActionVal::I32(x) => format!("{x}"),
            ActionVal::F32(x) => format!("Math.fround({x:.8e})"),
        };
        let _ = writeln!(j, "    {:?}: {init_js},", st.name);
    }
    let _ = writeln!(j, "  }};");
    let _ = writeln!(j, "}}\n");

    let _ = writeln!(
        j,
        "export function applyDiscreteAction(state, columns, capacity, actionName, params = {{}}, onColWrite = null, unsafeHooks = null) {{"
    );
    if act_names.is_empty() {
        let _ = writeln!(
            j,
            "  throw new Error(`No discrete actions defined in spec {} (requested '${{actionName}}')`);",
            spec.name
        );
    } else {
        let _ = writeln!(j, "  switch (actionName) {{");
        for act in spec.discrete_actions.iter().filter(|a| a.table == table.name) {
            let _ = writeln!(j, "    case {:?}: {{", act.name);
            for p in &act.params {
                if let Some(pg) = p.range_guard_expr() {
                    let (pj, _) =
                        emit_js_expr(&pg, table, &spec.states, &act.params, Some(ScalarType::Bool));
                    let _ = writeln!(j, "      if (!({pj})) return false;");
                }
            }
            for req in &act.requires {
                let (rj, _) =
                    emit_js_expr(req, table, &spec.states, &act.params, Some(ScalarType::Bool));
                let _ = writeln!(j, "      if (!({rj})) return false;");
            }
            for (i, cm) in act.col_mutations.iter().enumerate() {
                let cs = table.find_column(&cm.col).unwrap();
                let (idx_j, idx_ty) = emit_js_expr(
                    &cm.idx,
                    table,
                    &spec.states,
                    &act.params,
                    Some(ScalarType::U32),
                );
                let idx_u = coerce_js(idx_j, idx_ty, ScalarType::U32);
                let (val_j, val_ty) =
                    emit_js_expr(&cm.value, table, &spec.states, &act.params, Some(cs.ty));
                let val_co = coerce_js(val_j, val_ty, cs.ty);
                let _ = writeln!(j, "      const mutIdx{i} = {idx_u};");
                let _ = writeln!(j, "      const mutVal{i} = {val_co};");
            }
            for (k, sm) in act.state_mutations.iter().enumerate() {
                let st = spec.states.iter().find(|s| s.name == sm.state_var).unwrap();
                let (val_j, val_ty) =
                    emit_js_expr(&sm.value, table, &spec.states, &act.params, Some(st.ty));
                let val_co = coerce_js(val_j, val_ty, st.ty);
                let _ = writeln!(j, "      const stVal{k} = {val_co};");
            }
            for (i, cm) in act.col_mutations.iter().enumerate() {
                let cs = table.find_column(&cm.col).unwrap();
                if cs.ty == ScalarType::Bool {
                    let _ = writeln!(j, "      columns[{:?}][mutIdx{i}] = mutVal{i} ? 1 : 0;", cm.col);
                } else {
                    let _ = writeln!(j, "      columns[{:?}][mutIdx{i}] = mutVal{i};", cm.col);
                }
                let _ = writeln!(
                    j,
                    "      if (onColWrite) onColWrite({:?}, mutIdx{i});",
                    cm.col
                );
            }
            for (k, sm) in act.state_mutations.iter().enumerate() {
                let _ = writeln!(j, "      state[{:?}] = stVal{k};", sm.state_var);
            }
            if let Some(c_fn) = &act.c_unsafe_fn {
                let _ = writeln!(
                    j,
                    "      if (!unsafeHooks || typeof unsafeHooks[{c_fn:?}] !== \"function\") {{ throw new Error(\"Assumed action '{}' requires unsafeHooks['{c_fn}'] callback\"); }}",
                    act.name
                );
                let _ = writeln!(
                    j,
                    "      unsafeHooks[{c_fn:?}](state, columns, capacity, params);"
                );
                for mc in &act.modifies_cols {
                    let _ = writeln!(
                        j,
                        "      if (onColWrite && columns[{mc:?}]) {{ for (let _ri = 0; _ri < capacity; _ri++) onColWrite({mc:?}, _ri); }}"
                    );
                }
            }
            let _ = writeln!(j, "      return true;");
            let _ = writeln!(j, "    }}");
        }
        let _ = writeln!(
            j,
            "    default: throw new Error(`Unknown discrete action '${{actionName}}' in spec {}`);",
            spec.name
        );
        let _ = writeln!(j, "  }}");
    }
    let _ = writeln!(j, "}}");
    j
}

fn coerce_py(expr: String, from: ScalarType, to: ScalarType) -> String {
    if from == to {
        return expr;
    }
    match to {
        ScalarType::Bool => format!("bool({expr})"),
        ScalarType::U32 => format!("_u32({expr})"),
        ScalarType::I32 => format!("_i32({expr})"),
        ScalarType::F32 => format!("_f32({expr})"),
        _ => expr,
    }
}

fn emit_py_expr(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
) -> (String, ScalarType) {
    emit_py_expr_env(expr, table, states, params, hint, &[])
}

fn emit_py_expr_env(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
    env: &[(String, String, ScalarType)],
) -> (String, ScalarType) {
    match expr {
        ActionExpr::Var(v) => {
            if let Some((_, p_str, ty)) = env.iter().rev().find(|(n, _, _)| n == v) {
                (p_str.clone(), *ty)
            } else if v == "capacity" {
                ("_u32(_cap)".to_string(), ScalarType::U32)
            } else if let Some(p) = params.iter().find(|p| p.name == *v) {
                let raw = format!("params[{:?}]", p.name);
                (coerce_py(raw, ScalarType::OpaqueSymbol, p.ty), p.ty)
            } else {
                let st = states.iter().find(|s| s.name == *v).unwrap();
                (format!("state[{:?}]", st.name), st.ty)
            }
        }
        ActionExpr::Let(bindings, body) => {
            let mut next_env = env.to_vec();
            let mut bound_vals = Vec::with_capacity(bindings.len());
            let base = env.len();
            for (i, (var, ve)) in bindings.iter().enumerate() {
                let vh = infer_ty_with_env(ve, table, states, params, &next_env);
                let (vp, vty) = emit_py_expr_env(ve, table, states, params, vh, &next_env);
                let sym = format!("_let_{}_{}", base, i);
                next_env.push((var.clone(), sym.clone(), vty));
                bound_vals.push((sym, vp));
            }
            let (mut body_p, bty) = emit_py_expr_env(body, table, states, params, hint, &next_env);
            for (sym, vp) in bound_vals.into_iter().rev() {
                body_p = format!("(lambda {sym}: ({body_p}))({vp})");
            }
            (body_p, bty)
        }
        ActionExpr::LitBool(b) => (
            if *b { "True" } else { "False" }.to_string(),
            ScalarType::Bool,
        ),
        ActionExpr::LitF32(v) => (format!("_f32({v:.8e})"), ScalarType::F32),
        ActionExpr::LitInt(iv) => match hint.unwrap_or(ScalarType::U32) {
            ScalarType::F32 => (format!("_f32({:.8e})", *iv as f32), ScalarType::F32),
            ScalarType::I32 => (format!("{}", *iv as i32), ScalarType::I32),
            _ => (format!("{}", *iv as u32), ScalarType::U32),
        },
        ActionExpr::At { col, idx } => {
            let cs = table.find_column(col).unwrap();
            let (is, ity) = emit_py_expr_env(idx, table, states, params, Some(ScalarType::U32), env);
            let iu = coerce_py(is, ity, ScalarType::U32);
            let cast = match cs.ty {
                ScalarType::F32 => "_f32",
                ScalarType::Bool => "bool",
                _ => "int",
            };
            (format!("{cast}(columns[{col:?}][{iu}])"), cs.ty)
        }
        ActionExpr::Old(inner) => emit_py_expr_env(inner, table, states, params, hint, env),
        ActionExpr::Not(a) => {
            let (sa, _) = emit_py_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            (format!("(not ({sa}))"), ScalarType::Bool)
        }
        ActionExpr::Logic(op, a, b) => {
            let (sa, _) = emit_py_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            let (sb, _) = emit_py_expr_env(b, table, states, params, Some(ScalarType::Bool), env);
            let sym = match op {
                LogicOp::And => "and",
                LogicOp::Or => "or",
            };
            (format!("(({sa}) {sym} ({sb}))"), ScalarType::Bool)
        }
        ActionExpr::Implies(a, b) => {
            let (sa, _) = emit_py_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            let (sb, _) = emit_py_expr_env(b, table, states, params, Some(ScalarType::Bool), env);
            (format!("((not ({sa})) or ({sb}))"), ScalarType::Bool)
        }
        ActionExpr::If(c, t, f) => {
            let ty = infer_ty_with_env(t, table, states, params, env)
                .or_else(|| infer_ty_with_env(f, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sc, _) = emit_py_expr_env(c, table, states, params, Some(ScalarType::Bool), env);
            let (st, tt) = emit_py_expr_env(t, table, states, params, Some(ty), env);
            let (sf, tf) = emit_py_expr_env(f, table, states, params, Some(ty), env);
            (
                format!(
                    "(({}) if ({sc}) else ({}))",
                    coerce_py(st, tt, ty),
                    coerce_py(sf, tf, ty)
                ),
                ty,
            )
        }
        ActionExpr::ToF32(a) => {
            let lit_hint = match a.as_ref() {
                ActionExpr::LitInt(v) if *v < 0 => Some(ScalarType::I32),
                _ => None,
            };
            let (sa, ta) = emit_py_expr_env(a, table, states, params, lit_hint, env);
            (coerce_py(sa, ta, ScalarType::F32), ScalarType::F32)
        }
        ActionExpr::ToI32(a) => {
            let (sa, ta) = emit_py_expr_env(a, table, states, params, None, env);
            (coerce_py(sa, ta, ScalarType::I32), ScalarType::I32)
        }
        ActionExpr::ToU32(a) => {
            let (sa, ta) = emit_py_expr_env(a, table, states, params, None, env);
            (coerce_py(sa, ta, ScalarType::U32), ScalarType::U32)
        }
        ActionExpr::BitNot(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_py_expr_env(a, table, states, params, Some(ty), env);
            let cu = coerce_py(sa, ta, ScalarType::U32);
            (coerce_py(format!("(~({cu}))"), ScalarType::OpaqueSymbol, ty), ty)
        }
        ActionExpr::BitOp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_py_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_py_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_py(sa, ta, ty);
            let cb = coerce_py(sb, tb, ScalarType::U32);
            let raw = match op {
                BinIntOp::BitAnd => format!("(({ca}) & ({cb}))"),
                BinIntOp::BitOr => format!("(({ca}) | ({cb}))"),
                BinIntOp::BitXor => format!("(({ca}) ^ ({cb}))"),
                BinIntOp::Shl => format!("(({ca}) << (({cb}) & 31))"),
                BinIntOp::Shr => {
                    if ty == ScalarType::I32 {
                        format!("(_i32({ca}) >> (({cb}) & 31))")
                    } else {
                        format!("(_u32({ca}) >> (({cb}) & 31))")
                    }
                }
            };
            (coerce_py(raw, ScalarType::OpaqueSymbol, ty), ty)
        }
        ActionExpr::Cmp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_py_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_py_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_py(sa, ta, ty);
            let cb = coerce_py(sb, tb, ty);
            let sym = match op {
                RelOp::Eq => "==",
                RelOp::Ne => "!=",
                RelOp::Lt => "<",
                RelOp::Le => "<=",
                RelOp::Gt => ">",
                RelOp::Ge => ">=",
            };
            (format!("(({ca}) {sym} ({cb}))"), ScalarType::Bool)
        }
        ActionExpr::Neg(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sa, ta) = emit_py_expr_env(a, table, states, params, Some(ty), env);
            let ca = coerce_py(sa, ta, ty);
            (coerce_py(format!("(-({ca}))"), ScalarType::OpaqueSymbol, ty), ty)
        }
        ActionExpr::Abs(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sa, ta) = emit_py_expr_env(a, table, states, params, Some(ty), env);
            let ca = coerce_py(sa, ta, ty);
            (coerce_py(format!("abs({ca})"), ScalarType::OpaqueSymbol, ty), ty)
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_py_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_py_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_py(sa, ta, ty);
            let cb = coerce_py(sb, tb, ty);
            let s = match expr {
                ActionExpr::Min(..) => format!("min({ca}, {cb})"),
                ActionExpr::Max(..) => format!("max({ca}, {cb})"),
                ActionExpr::Div(..) if ty != ScalarType::F32 => {
                    format!("(int(({ca}) / ({cb})) if ({cb}) != 0 else 0)")
                }
                ActionExpr::Div(..) => format!("_fdiv32({ca}, {cb})"),
                _ => {
                    let sym = match expr {
                        ActionExpr::Add(..) => "+",
                        ActionExpr::Sub(..) => "-",
                        ActionExpr::Mul(..) => "*",
                        _ => unreachable!(),
                    };
                    format!("(({ca}) {sym} ({cb}))")
                }
            };
            (coerce_py(s, ScalarType::OpaqueSymbol, ty), ty)
        }
        ActionExpr::Clamp(x, lo, hi) => {
            let ty = infer_ty_with_env(x, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::F32);
            let (sx, tx) = emit_py_expr_env(x, table, states, params, Some(ty), env);
            let (slo, tlo) = emit_py_expr_env(lo, table, states, params, Some(ty), env);
            let (shi, thi) = emit_py_expr_env(hi, table, states, params, Some(ty), env);
            let cx = coerce_py(sx, tx, ty);
            let clo = coerce_py(slo, tlo, ty);
            let chi = coerce_py(shi, thi, ty);
            (format!("min(max({cx}, {clo}), {chi})"), ty)
        }
    }
}

pub fn emit_python_state_and_actions(spec: &SpecModule, table: &TableSpec) -> String {
    let mut py = String::new();
    let act_names: Vec<String> = spec
        .discrete_actions
        .iter()
        .filter(|a| a.table == table.name)
        .map(|a| format!("{:?}", a.name))
        .collect();
    let _ = writeln!(py, "\nACTION_NAMES: tuple[str, ...] = ({}{})\n", act_names.join(", "), if act_names.len() == 1 { "," } else { "" });
    let _ = writeln!(py, "import math, struct");
    let _ = writeln!(py, "def _f32(v) -> float:\n    x = float(v)\n    if math.isnan(x) or math.isinf(x): return x\n    try:\n        return struct.unpack('<f', struct.pack('<f', x))[0]\n    except OverflowError:\n        return math.copysign(math.inf, x)\n");
    let _ = writeln!(py, "def _fdiv32(a, b) -> float:\n    fa = _f32(a)\n    fb = _f32(b)\n    if fb == 0.0:\n        if fa == 0.0 or math.isnan(fa) or math.isnan(fb): return math.nan\n        return math.copysign(math.inf, fa) * (-1.0 if math.copysign(1.0, fb) < 0.0 else 1.0)\n    return _f32(fa / fb)\n");
    let _ = writeln!(py, "def _u32(v) -> int:\n    if isinstance(v, float):\n        if math.isnan(v) or v <= 0.0: return 0\n        if v >= 4294967296.0: return 0xFFFFFFFF\n    return int(v) & 0xFFFFFFFF\n");
    let _ = writeln!(py, "def _i32(v) -> int:\n    if isinstance(v, float):\n        if math.isnan(v): return 0\n        if v <= -2147483648.0: return -2147483648\n        if v >= 2147483648.0: return 2147483647\n    x = int(v) & 0xFFFFFFFF\n    return x - 0x100000000 if x >= 0x80000000 else x\n");
    let _ = writeln!(py, "def create_state() -> dict[str, int | float | bool]:");
    let _ = writeln!(py, "    return {{");
    for st in &spec.states {
        let init_py = match st.init {
            ActionVal::Bool(b) => if b { "True" } else { "False" }.to_string(),
            ActionVal::U32(x) => format!("{x}"),
            ActionVal::I32(x) => format!("{x}"),
            ActionVal::F32(x) => format!("_f32({x:.8e})"),
        };
        let _ = writeln!(py, "        {:?}: {init_py},", st.name);
    }
    let _ = writeln!(py, "    }}\n");

    let _ = writeln!(
        py,
        "def apply_action(state: dict, columns: dict, action_name: str, /, *, unsafe_hooks: dict | None = None, **params) -> bool:"
    );
    if act_names.is_empty() {
        let _ = writeln!(
            py,
            "    raise ValueError(f\"No discrete actions defined in spec {} (requested '{{action_name}}')\")",
            spec.name
        );
    } else {
        let _ = writeln!(
            py,
            "    _cap = len(next(iter(columns.values()))) if columns else {}",
            table.capacity
        );
        for (ai, act) in spec
            .discrete_actions
            .iter()
            .filter(|a| a.table == table.name)
            .enumerate()
        {
            let kw = if ai == 0 { "if" } else { "elif" };
            let _ = writeln!(py, "    {kw} action_name == {:?}:", act.name);
            for p in &act.params {
                if let Some(pg) = p.range_guard_expr() {
                    let (pp, _) =
                        emit_py_expr(&pg, table, &spec.states, &act.params, Some(ScalarType::Bool));
                    let _ = writeln!(py, "        if not ({pp}):\n            return False");
                }
            }
            for req in &act.requires {
                let (rp, _) =
                    emit_py_expr(req, table, &spec.states, &act.params, Some(ScalarType::Bool));
                let _ = writeln!(py, "        if not ({rp}):\n            return False");
            }
            for (i, cm) in act.col_mutations.iter().enumerate() {
                let cs = table.find_column(&cm.col).unwrap();
                let (idx_p, idx_ty) = emit_py_expr(
                    &cm.idx,
                    table,
                    &spec.states,
                    &act.params,
                    Some(ScalarType::U32),
                );
                let idx_u = coerce_py(idx_p, idx_ty, ScalarType::U32);
                let (val_p, val_ty) =
                    emit_py_expr(&cm.value, table, &spec.states, &act.params, Some(cs.ty));
                let val_co = coerce_py(val_p, val_ty, cs.ty);
                let _ = writeln!(py, "        _midx_{i} = {idx_u}");
                let _ = writeln!(py, "        _mval_{i} = {val_co}");
            }
            for (k, sm) in act.state_mutations.iter().enumerate() {
                let st = spec.states.iter().find(|s| s.name == sm.state_var).unwrap();
                let (val_p, val_ty) =
                    emit_py_expr(&sm.value, table, &spec.states, &act.params, Some(st.ty));
                let val_co = coerce_py(val_p, val_ty, st.ty);
                let _ = writeln!(py, "        _sval_{k} = {val_co}");
            }
            for (i, cm) in act.col_mutations.iter().enumerate() {
                let _ = writeln!(py, "        columns[{:?}][_midx_{i}] = _mval_{i}", cm.col);
            }
            for (k, sm) in act.state_mutations.iter().enumerate() {
                let _ = writeln!(py, "        state[{:?}] = _sval_{k}", sm.state_var);
            }
            if let Some(c_fn) = &act.c_unsafe_fn {
                let _ = writeln!(
                    py,
                    "        if unsafe_hooks is None or {c_fn:?} not in unsafe_hooks:\n            raise RuntimeError(\"Assumed action '{}' requires unsafe_hooks['{c_fn}'] callback\")",
                    act.name
                );
                let _ = writeln!(
                    py,
                    "        unsafe_hooks[{c_fn:?}](state, columns, _cap, params)"
                );
            }
            let _ = writeln!(py, "        return True");
        }
        let _ = writeln!(py, "    else:");
        let _ = writeln!(
            py,
            "        raise ValueError(f\"Unknown discrete action '{{action_name}}' in spec {}\")",
            spec.name
        );
    }
    py
}

#[cfg(test)]
mod round4_tests {
    use super::*;
    use erminea_spec::parse_spec_sexp;

    #[test]
    fn round4_standalone_js_py_no_spec_name_placeholder_and_py_positional_only() {
        let src = r#"
        (spec my_widget
          (table T (key id u32) (capacity 4) (col x u32))
          (action set_x (table T) (params (action u32)) (set_col x 0 action)))
        "#;
        let spec = parse_spec_sexp(src).expect("parse my_widget");
        let tbl = &spec.tables[0];
        let js = emit_js_state_and_actions(&spec, tbl);
        let py = emit_python_state_and_actions(&spec, tbl);
        assert!(!js.contains("SPEC_NAME"), "JS leaked SPEC_NAME placeholder:\n{js}");
        assert!(!py.contains("SPEC_NAME"), "PY leaked SPEC_NAME placeholder:\n{py}");
        assert!(js.contains("my_widget"), "JS should embed spec name");
        assert!(py.contains("my_widget"), "PY should embed spec name");
        assert!(
            py.contains("def apply_action(state: dict, columns: dict, action_name: str, /,"),
            "Python apply_action must mark action_name positional-only:\n{py}"
        );
    }
}
