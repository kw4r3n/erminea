//! `action_codegen`: Multi-target `O(1)` zero-copy discrete `state` & `action` code generator
//! for C11 (`<spec>_bundle.h`), Python/NumPy (`<spec>_bundle.py`), WebAssembly SIMD128
//! (`<spec>_wasm.mjs`), and Zero-Readback WebGPU (`<spec>_webgpu.mjs`).

use erminea_spec::{
    infer_action_expr_type, ActionExpr, ActionParam, ActionVal, ActionVerifyTier, BinIntOp,
    ColDomain, LogicOp, RelOp, ScalarType, SpecModule, StateVarSpec, TableSpec,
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
    match to {
        ScalarType::Bool => format!("(({expr}) != 0)"),
        ScalarType::U32 => format!("((uint32_t)({expr}))"),
        ScalarType::I32 => format!("((int32_t)({expr}))"),
        ScalarType::F32 => format!("((float)({expr}))"),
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

fn emit_c_expr(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
) -> (String, ScalarType) {
    emit_c_expr_env(expr, table, states, params, hint, &[])
}

fn emit_c_expr_env(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    hint: Option<ScalarType>,
    env: &[(String, String, ScalarType)],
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
                let (vc, vty) = emit_c_expr_env(ve, table, states, params, vh, &next_env);
                next_env.push((var.clone(), format!("({vc})"), vty));
            }
            emit_c_expr_env(body, table, states, params, hint, &next_env)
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
            let (is, ity) = emit_c_expr_env(idx, table, states, params, Some(ScalarType::U32), env);
            let iu = coerce_c(is, ity, ScalarType::U32);
            (format!("cols->{col}[(size_t)({iu})]"), cs.ty)
        }
        ActionExpr::Old(inner) => emit_c_expr_env(inner, table, states, params, hint, env),
        ActionExpr::Not(a) => {
            let (sa, _) = emit_c_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            (format!("(!({sa}))"), ScalarType::Bool)
        }
        ActionExpr::Logic(op, a, b) => {
            let (sa, _) = emit_c_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            let (sb, _) = emit_c_expr_env(b, table, states, params, Some(ScalarType::Bool), env);
            let sym = match op {
                LogicOp::And => "&&",
                LogicOp::Or => "||",
            };
            (format!("(({sa}) {sym} ({sb}))"), ScalarType::Bool)
        }
        ActionExpr::Implies(a, b) => {
            let (sa, _) = emit_c_expr_env(a, table, states, params, Some(ScalarType::Bool), env);
            let (sb, _) = emit_c_expr_env(b, table, states, params, Some(ScalarType::Bool), env);
            (format!("((!({sa})) || ({sb}))"), ScalarType::Bool)
        }
        ActionExpr::If(c, t, f) => {
            let ty = infer_ty_with_env(t, table, states, params, env)
                .or_else(|| infer_ty_with_env(f, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sc, _) = emit_c_expr_env(c, table, states, params, Some(ScalarType::Bool), env);
            let (st, tt) = emit_c_expr_env(t, table, states, params, Some(ty), env);
            let (sf, tf) = emit_c_expr_env(f, table, states, params, Some(ty), env);
            (
                format!(
                    "(({sc}) ? ({}) : ({}))",
                    coerce_c(st, tt, ty),
                    coerce_c(sf, tf, ty)
                ),
                ty,
            )
        }
        ActionExpr::ToF32(a) => {
            let (sa, ta) = emit_c_expr_env(a, table, states, params, None, env);
            (coerce_c(sa, ta, ScalarType::F32), ScalarType::F32)
        }
        ActionExpr::ToI32(a) => {
            let (sa, ta) = emit_c_expr_env(a, table, states, params, None, env);
            (coerce_c(sa, ta, ScalarType::I32), ScalarType::I32)
        }
        ActionExpr::ToU32(a) => {
            let (sa, ta) = emit_c_expr_env(a, table, states, params, None, env);
            (coerce_c(sa, ta, ScalarType::U32), ScalarType::U32)
        }
        ActionExpr::BitNot(a) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_c_expr_env(a, table, states, params, Some(ty), env);
            let cu = coerce_c(sa, ta, ScalarType::U32);
            (coerce_c(format!("(~({cu}))"), ScalarType::U32, ty), ty)
        }
        ActionExpr::BitOp(op, a, b) => {
            let ty = infer_ty_with_env(a, table, states, params, env)
                .or_else(|| infer_ty_with_env(b, table, states, params, env))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let (sa, ta) = emit_c_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_c_expr_env(b, table, states, params, Some(ty), env);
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
                        format!(
                            "((int32_t)((({cu_b}) & 31u) == 0u ? ({cu_a}) : ((({cu_a}) >> (({cu_b}) & 31u)) | ((({cu_a}) & 0x80000000u) ? (~0u << (32u - (({cu_b}) & 31u))) : 0u))))"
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
            let (sa, ta) = emit_c_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_c_expr_env(b, table, states, params, Some(ty), env);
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
            let (sa, ta) = emit_c_expr_env(a, table, states, params, Some(ty), env);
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
            let (sa, ta) = emit_c_expr_env(a, table, states, params, Some(ty), env);
            let ca = coerce_c(sa, ta, ty);
            if ty == ScalarType::F32 {
                (format!("(({ca}) < 0.0f ? -({ca}) : ({ca}))"), ScalarType::F32)
            } else if ty == ScalarType::I32 {
                (
                    format!("(({ca}) < 0 ? ((int32_t)(0u - (uint32_t)({ca}))) : ({ca}))"),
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
            let (sa, ta) = emit_c_expr_env(a, table, states, params, Some(ty), env);
            let (sb, tb) = emit_c_expr_env(b, table, states, params, Some(ty), env);
            let ca = coerce_c(sa, ta, ty);
            let cb = coerce_c(sb, tb, ty);
            let s = match expr {
                ActionExpr::Min(..) => format!("(({ca}) < ({cb}) ? ({ca}) : ({cb}))"),
                ActionExpr::Max(..) => format!("(({ca}) > ({cb}) ? ({ca}) : ({cb}))"),
                ActionExpr::Div(..) if ty == ScalarType::I32 => {
                    format!(
                        "(({cb}) != 0 ? ((({ca}) == INT32_MIN && ({cb}) == -1) ? INT32_MIN : (({ca}) / ({cb}))) : 0)"
                    )
                }
                ActionExpr::Div(..) if ty != ScalarType::F32 => {
                    format!("(({cb}) != 0 ? (({ca}) / ({cb})) : 0)")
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
            let (sx, tx) = emit_c_expr_env(x, table, states, params, Some(ty), env);
            let (slo, tlo) = emit_c_expr_env(lo, table, states, params, Some(ty), env);
            let (shi, thi) = emit_c_expr_env(hi, table, states, params, Some(ty), env);
            let cx = coerce_c(sx, tx, ty);
            let clo = coerce_c(slo, tlo, ty);
            let chi = coerce_c(shi, thi, ty);
            (
                format!("((({cx}) < ({clo})) ? ({clo}) : ((({cx}) > ({chi})) ? ({chi}) : ({cx})))"),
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

fn emit_c11_domains(stem: &str, domains: &[ColDomain], out: &mut String) {
    if domains.is_empty() {
        return;
    }
    let stem_up = stem.to_uppercase();
    let _ = writeln!(out, "#ifndef ERMINEA_DOMAINS_{stem_up}_DEFINED");
    let _ = writeln!(out, "#define ERMINEA_DOMAINS_{stem_up}_DEFINED");
    for dom in domains {
        match dom {
            ColDomain::Enum { name, variants } => {
                let _ = writeln!(out, "typedef enum {{");
                for (i, v) in variants.iter().enumerate() {
                    let _ = writeln!(out, "    {stem_up}_{name}_{v} = {i}u,");
                }
                let _ = writeln!(out, "}} {stem}_{name}_t;\n");
            }
            ColDomain::Bitflags {
                name,
                flags,
                all_mask,
            } => {
                let is_u64 = *all_mask > u32::MAX as u64;
                let (cty, suf) = if is_u64 {
                    ("uint64_t", "ull")
                } else {
                    ("uint32_t", "u")
                };
                let _ = writeln!(out, "typedef {cty} {stem}_{name}_t;");
                let _ = writeln!(out, "#define {stem_up}_{name}_NONE (({cty})0{suf})");
                for (f, bit) in flags {
                    let _ = writeln!(out, "#define {stem_up}_{name}_{f} (({cty}){bit}{suf})");
                }
                let _ = writeln!(out, "#define {stem_up}_{name}_ALL (({cty}){all_mask}{suf})\n");
            }
        }
    }
    let _ = writeln!(out, "#endif /* ERMINEA_DOMAINS_{stem_up}_DEFINED */\n");
}

pub fn emit_c11_state_and_actions(stem: &str, spec: &SpecModule, table: &TableSpec) -> String {
    if spec.domains.is_empty() && spec.states.is_empty() && spec.discrete_actions.is_empty() {
        return String::new();
    }
    let mut h = String::new();
    emit_c11_domains(stem, &spec.domains, &mut h);
    if spec.states.is_empty() && spec.discrete_actions.is_empty() {
        return h;
    }
    let _ = writeln!(h, "/* Bitwuzla QF_ABVFP Proved Discrete UI/Domain State & O(1) Actions */");
    h.push_str("#ifndef NDEBUG\n#include <assert.h>\n#define ERMINEA_ACTION_ENSURES_ASSERT(cond) assert(cond)\n#else\n#define ERMINEA_ACTION_ENSURES_ASSERT(cond) ((void)0)\n#endif\n\n");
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
            for col in table.columns.iter().filter(|c| c.ty.is_hot_32bit()) {
                let writable = act.modifies_cols.iter().any(|m| m == &col.name);
                let qual = if writable { "" } else { "const " };
                let _ = write!(cb_td, ", {qual}{} * restrict col_{}", c_scalar_type(col.ty), col.name);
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
        for p in &act.params {
            if let Some(pg) = p.range_guard_expr() {
                let (pc, _) = emit_c_expr(&pg, table, &spec.states, &act.params, Some(ScalarType::Bool));
                let _ = writeln!(h, "    if (!({pc})) {{ return false; }}");
            }
        }
        for req in &act.requires {
            let (rc, _) = emit_c_expr(req, table, &spec.states, &act.params, Some(ScalarType::Bool));
            let _ = writeln!(h, "    if (!({rc})) {{ return false; }}");
        }
        for (i, cm) in act.col_mutations.iter().enumerate() {
            let cs = table.find_column(&cm.col).unwrap();
            let (idx_c, idx_ty) = emit_c_expr(
                &cm.idx,
                table,
                &spec.states,
                &act.params,
                Some(ScalarType::U32),
            );
            let idx_u = coerce_c(idx_c, idx_ty, ScalarType::U32);
            let (val_c, val_ty) = emit_c_expr(&cm.value, table, &spec.states, &act.params, Some(cs.ty));
            let val_co = coerce_c(val_c, val_ty, cs.ty);
            let _ = writeln!(h, "    const size_t mut_idx_{i} = (size_t)({idx_u});");
            let _ = writeln!(
                h,
                "    const {} mut_val_{i} = {val_co};",
                c_scalar_type(cs.ty)
            );
        }
        for (j, sm) in act.state_mutations.iter().enumerate() {
            let st = spec.states.iter().find(|s| s.name == sm.state_var).unwrap();
            let (val_c, val_ty) = emit_c_expr(&sm.value, table, &spec.states, &act.params, Some(st.ty));
            let val_co = coerce_c(val_c, val_ty, st.ty);
            let _ = writeln!(
                h,
                "    const {} st_val_{j} = {val_co};",
                c_scalar_type(st.ty)
            );
        }
        for (i, cm) in act.col_mutations.iter().enumerate() {
            let _ = writeln!(h, "    cols->{}[mut_idx_{i}] = mut_val_{i};", cm.col);
        }
        for (j, sm) in act.state_mutations.iter().enumerate() {
            let _ = writeln!(h, "    state->{} = st_val_{j};", sm.state_var);
        }
        if act.c_unsafe_fn.is_some() {
            let mut call = String::from("    if (unsafe_hook) { unsafe_hook(state, capacity");
            for col in table.columns.iter().filter(|c| c.ty.is_hot_32bit()) {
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
                    let (ec, _) = emit_c_expr(ens, table, &spec.states, &act.params, Some(ScalarType::Bool));
                    let _ = writeln!(h, "    ERMINEA_ACTION_ENSURES_ASSERT({ec});");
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
    match to {
        ScalarType::Bool => format!("Boolean({expr})"),
        ScalarType::U32 => format!("(({expr}) >>> 0)"),
        ScalarType::I32 => format!("(({expr}) | 0)"),
        ScalarType::F32 => format!("Math.fround({expr})"),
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
            (format!("columns[{col:?}][{iu}]"), cs.ty)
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
            let (sa, ta) = emit_js_expr_env(a, table, states, params, None, env);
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
        "export function applyDiscreteAction(state, columns, capacity, actionName, params = {{}}, onColWrite = null) {{"
    );
    if act_names.is_empty() {
        let _ = writeln!(j, "  throw new Error(`No discrete actions defined in spec ${{SPEC_NAME}} (requested '${{actionName}}')`);");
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
                let _ = writeln!(j, "      columns[{:?}][mutIdx{i}] = mutVal{i};", cm.col);
                let _ = writeln!(
                    j,
                    "      if (onColWrite) onColWrite({:?}, mutIdx{i});",
                    cm.col
                );
            }
            for (k, sm) in act.state_mutations.iter().enumerate() {
                let _ = writeln!(j, "      state[{:?}] = stVal{k};", sm.state_var);
            }
            let _ = writeln!(j, "      return true;");
            let _ = writeln!(j, "    }}");
        }
        let _ = writeln!(
            j,
            "    default: throw new Error(`Unknown discrete action '${{actionName}}' in spec ${{SPEC_NAME}}`);"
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
        ScalarType::F32 => format!("float({expr})"),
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
        ActionExpr::LitF32(v) => (format!("float({v:.8e})"), ScalarType::F32),
        ActionExpr::LitInt(iv) => match hint.unwrap_or(ScalarType::U32) {
            ScalarType::F32 => (format!("float({:.8e})", *iv as f32), ScalarType::F32),
            ScalarType::I32 => (format!("{}", *iv as i32), ScalarType::I32),
            _ => (format!("{}", *iv as u32), ScalarType::U32),
        },
        ActionExpr::At { col, idx } => {
            let cs = table.find_column(col).unwrap();
            let (is, ity) = emit_py_expr_env(idx, table, states, params, Some(ScalarType::U32), env);
            let iu = coerce_py(is, ity, ScalarType::U32);
            let cast = if cs.ty == ScalarType::F32 {
                "float"
            } else {
                "int"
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
            let (sa, ta) = emit_py_expr_env(a, table, states, params, None, env);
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
                _ => {
                    let sym = match expr {
                        ActionExpr::Add(..) => "+",
                        ActionExpr::Sub(..) => "-",
                        ActionExpr::Mul(..) => "*",
                        ActionExpr::Div(..) => "/",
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
    let _ = writeln!(py, "def _u32(v) -> int:\n    return int(v) & 0xFFFFFFFF\n");
    let _ = writeln!(py, "def _i32(v) -> int:\n    x = int(v) & 0xFFFFFFFF\n    return x - 0x100000000 if x >= 0x80000000 else x\n");
    let _ = writeln!(py, "def create_state() -> dict[str, int | float | bool]:");
    let _ = writeln!(py, "    return {{");
    for st in &spec.states {
        let init_py = match st.init {
            ActionVal::Bool(b) => if b { "True" } else { "False" }.to_string(),
            ActionVal::U32(x) => format!("{x}"),
            ActionVal::I32(x) => format!("{x}"),
            ActionVal::F32(x) => format!("float({x:.8e})"),
        };
        let _ = writeln!(py, "        {:?}: {init_py},", st.name);
    }
    let _ = writeln!(py, "    }}\n");

    let _ = writeln!(
        py,
        "def apply_action(state: dict, columns: dict, action_name: str, **params) -> bool:"
    );
    if act_names.is_empty() {
        let _ = writeln!(
            py,
            "    raise ValueError(f\"No discrete actions defined in spec {{SPEC_NAME}} (requested '{{action_name}}')\")"
        );
    } else {
        let _ = writeln!(py, "    _cap = len(next(iter(columns.values())))");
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
            let _ = writeln!(py, "        return True");
        }
        let _ = writeln!(py, "    else:");
        let _ = writeln!(
            py,
            "        raise ValueError(f\"Unknown discrete action '{{action_name}}' in spec {{SPEC_NAME}}\")"
        );
    }
    py
}
