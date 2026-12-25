//! Freestanding C11/C++17 exhaustive BFS conformance-runner generator for `*.model.ermn`.
//!
//! Emits a single zero-`malloc`, zero-`<stdio.h>`, zero-recursion header containing:
//! - Model constants, enum tags, typed `<Prefix>ModelState`, and ground `<Prefix>Action` table.
//! - `<prefix>_model_init`, `<prefix>_model_reset_volatiles`, `<prefix>_model_try_step`,
//!   and `<prefix>_model_check_invariants`.
//! - `<Prefix>ModelArena` (open-addressing hash table + BFS spanning tree + explicit DFS stack)
//!   and `<prefix>_model_run_conformance` which executes every reachable transition against a
//!   caller-supplied SUT adapter and formats the shortest BFS counterexample trace on divergence.

use erminea_spec::state_model::{
    CompiledStateModel, MBinOp, MExpr, MStmt, ModelDomain, ModelVarMeta, StepDef, VarRef,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const MAX_FOR_ITERS: i32 = 64;

fn to_pascal_case(snake: &str) -> String {
    let mut out = String::with_capacity(snake.len());
    for part in snake.split('_') {
        if part.is_empty() {
            continue;
        }
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    if out.is_empty() {
        "Model".to_string()
    } else {
        out
    }
}

fn to_upper_snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    let mut prev_lower_or_digit = false;
    for ch in name.chars() {
        if ch.is_ascii_uppercase() {
            if prev_lower_or_digit {
                out.push('_');
            }
            out.push(ch);
            prev_lower_or_digit = false;
        } else if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_uppercase());
            prev_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        } else {
            if !out.ends_with('_') && !out.is_empty() {
                out.push('_');
            }
            prev_lower_or_digit = false;
        }
    }
    out.trim_matches('_').to_string()
}

fn storage_c_type(dom: ModelDomain) -> &'static str {
    if dom.lo >= i8::MIN as i32 && dom.hi <= i8::MAX as i32 {
        "int8_t"
    } else if dom.lo >= i16::MIN as i32 && dom.hi <= i16::MAX as i32 {
        "int16_t"
    } else {
        "int32_t"
    }
}

fn c_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn next_pow2_min16(n: usize) -> usize {
    let mut p = 16usize;
    while p < n {
        p <<= 1;
    }
    p
}

struct GroundAction {
    step_idx: usize,
    args: Vec<i32>,
    label: String,
}

fn collect_ground_actions(
    step_idx: usize,
    step: &StepDef,
    ci: usize,
    vals: &mut Vec<i32>,
    descs: &mut Vec<String>,
    out: &mut Vec<GroundAction>,
) {
    if ci == step.choices.len() {
        let label = if descs.is_empty() {
            step.name.clone()
        } else {
            format!("{}({})", step.name, descs.join(","))
        };
        out.push(GroundAction {
            step_idx,
            args: vals.clone(),
            label,
        });
        return;
    }
    let (ref pname, dom) = step.choices[ci];
    for v in dom.lo..=dom.hi {
        vals.push(v);
        descs.push(format!("{pname}={v}"));
        collect_ground_actions(step_idx, step, ci + 1, vals, descs, out);
        descs.pop();
        vals.pop();
    }
}

struct ExprCtx<'a> {
    vars: &'a [ModelVarMeta],
    seq: usize,
}

impl<'a> ExprCtx<'a> {
    fn new(vars: &'a [ModelVarMeta]) -> Self {
        Self { vars, seq: 0 }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("_ermn_{prefix}_{}", self.seq)
    }

    fn find_var_by_offset(&self, offset: usize) -> &ModelVarMeta {
        self.vars
            .iter()
            .find(|v| v.offset == offset)
            .expect("valid scalar state offset")
    }

    fn emit_expr_into(
        &mut self,
        expr: &MExpr,
        st_ptr: &str,
        locals: &BTreeMap<String, String>,
        out: &mut String,
        pad: &str,
        fault_ret: &str,
        ctx_label: &str,
    ) -> String {
        match expr {
            MExpr::Int(v) => format!("((int32_t){v})"),
            MExpr::Bool(b) => {
                if *b {
                    "((int32_t)1)".to_string()
                } else {
                    "((int32_t)0)".to_string()
                }
            }
            MExpr::Var(VarRef::StateScalar(off)) => {
                let meta = self.find_var_by_offset(*off);
                format!("((int32_t){st_ptr}->{})", meta.name)
            }
            MExpr::Var(VarRef::Local(nm)) => locals
                .get(nm)
                .cloned()
                .unwrap_or_else(|| format!("/* unbound:{nm} */((int32_t)0)")),
            MExpr::ArrAt {
                name,
                len,
                idx,
                ..
            } => {
                let idx_v = self.emit_expr_into(idx, st_ptr, locals, out, pad, fault_ret, ctx_label);
                let tmp_i = self.fresh("idx");
                let tmp_r = self.fresh("arr");
                let _ = writeln!(out, "{pad}const int32_t {tmp_i} = {idx_v};");
                let _ = writeln!(
                    out,
                    "{pad}if ({tmp_i} < 0 || {tmp_i} >= {len}) {{ if (out_fault) *out_fault = \"array index out of bounds in {}\"; return {fault_ret}; }}",
                    c_escape_str(&format!("{name} ({ctx_label})"))
                );
                let _ = writeln!(
                    out,
                    "{pad}const int32_t {tmp_r} = (int32_t){st_ptr}->{name}[{tmp_i}];"
                );
                tmp_r
            }
            MExpr::Neg(inner) => {
                let v = self.emit_expr_into(inner, st_ptr, locals, out, pad, fault_ret, ctx_label);
                format!("((int32_t)(0u - (uint32_t)({v})))")
            }
            MExpr::Not(inner) => {
                let v = self.emit_expr_into(inner, st_ptr, locals, out, pad, fault_ret, ctx_label);
                format!("((int32_t)(({v}) == 0))")
            }
            MExpr::BinOp(op, lhs, rhs) => match op {
                MBinOp::And | MBinOp::Or | MBinOp::Implies => {
                    let res = self.fresh("log");
                    let lv =
                        self.emit_expr_into(lhs, st_ptr, locals, out, pad, fault_ret, ctx_label);
                    let cond = match op {
                        MBinOp::And => format!("({lv}) != 0"),
                        MBinOp::Or => format!("({lv}) == 0"),
                        MBinOp::Implies => format!("({lv}) != 0"),
                        _ => unreachable!(),
                    };
                    let init_v = match op {
                        MBinOp::And => 0,
                        MBinOp::Or | MBinOp::Implies => 1,
                        _ => unreachable!(),
                    };
                    let _ = writeln!(out, "{pad}int32_t {res} = {init_v};");
                    let _ = writeln!(out, "{pad}if ({cond}) {{");
                    let rv = self.emit_expr_into(
                        rhs,
                        st_ptr,
                        locals,
                        out,
                        &format!("{pad}    "),
                        fault_ret,
                        ctx_label,
                    );
                    let _ = writeln!(out, "{pad}    {res} = (int32_t)(({rv}) != 0);");
                    let _ = writeln!(out, "{pad}}}");
                    res
                }
                MBinOp::Div | MBinOp::Rem => {
                    let lv =
                        self.emit_expr_into(lhs, st_ptr, locals, out, pad, fault_ret, ctx_label);
                    let rv =
                        self.emit_expr_into(rhs, st_ptr, locals, out, pad, fault_ret, ctx_label);
                    let tl = self.fresh("dl");
                    let tr = self.fresh("dr");
                    let res = self.fresh("dv");
                    let _ = writeln!(out, "{pad}const int32_t {tl} = {lv};");
                    let _ = writeln!(out, "{pad}const int32_t {tr} = {rv};");
                    let _ = writeln!(
                        out,
                        "{pad}if ({tr} == 0) {{ if (out_fault) *out_fault = \"div/rem by zero in {}\"; return {fault_ret}; }}",
                        c_escape_str(ctx_label)
                    );
                    let op_ch = if *op == MBinOp::Div { '/' } else { '%' };
                    let wrap_v = if *op == MBinOp::Div { "INT32_MIN" } else { "0" };
                    let _ = writeln!(
                        out,
                        "{pad}const int32_t {res} = ({tl} == INT32_MIN && {tr} == -1) ? {wrap_v} : ({tl} {op_ch} {tr});"
                    );
                    res
                }
                _ => {
                    let lv =
                        self.emit_expr_into(lhs, st_ptr, locals, out, pad, fault_ret, ctx_label);
                    let rv =
                        self.emit_expr_into(rhs, st_ptr, locals, out, pad, fault_ret, ctx_label);
                    match op {
                        MBinOp::Add => format!("((int32_t)((uint32_t)({lv}) + (uint32_t)({rv})))"),
                        MBinOp::Sub => format!("((int32_t)((uint32_t)({lv}) - (uint32_t)({rv})))"),
                        MBinOp::Mul => format!("((int32_t)((uint32_t)({lv}) * (uint32_t)({rv})))"),
                        MBinOp::BitAnd => format!("((int32_t)((uint32_t)({lv}) & (uint32_t)({rv})))"),
                        MBinOp::BitOr => format!("((int32_t)((uint32_t)({lv}) | (uint32_t)({rv})))"),
                        MBinOp::BitXor => format!("((int32_t)((uint32_t)({lv}) ^ (uint32_t)({rv})))"),
                        MBinOp::Eq => format!("((int32_t)(({lv}) == ({rv})))"),
                        MBinOp::Ne => format!("((int32_t)(({lv}) != ({rv})))"),
                        MBinOp::Lt => format!("((int32_t)(({lv}) < ({rv})))"),
                        MBinOp::Le => format!("((int32_t)(({lv}) <= ({rv})))"),
                        MBinOp::Gt => format!("((int32_t)(({lv}) > ({rv})))"),
                        MBinOp::Ge => format!("((int32_t)(({lv}) >= ({rv})))"),
                        MBinOp::And | MBinOp::Or | MBinOp::Implies | MBinOp::Div | MBinOp::Rem => {
                            unreachable!()
                        }
                    }
                }
            },
            MExpr::Select(c, t, e) => {
                let cv = self.emit_expr_into(c, st_ptr, locals, out, pad, fault_ret, ctx_label);
                let res = self.fresh("sel");
                let _ = writeln!(out, "{pad}int32_t {res} = 0;");
                let _ = writeln!(out, "{pad}if (({cv}) != 0) {{");
                let tv = self.emit_expr_into(
                    t,
                    st_ptr,
                    locals,
                    out,
                    &format!("{pad}    "),
                    fault_ret,
                    ctx_label,
                );
                let _ = writeln!(out, "{pad}    {res} = {tv};");
                let _ = writeln!(out, "{pad}}} else {{");
                let ev = self.emit_expr_into(
                    e,
                    st_ptr,
                    locals,
                    out,
                    &format!("{pad}    "),
                    fault_ret,
                    ctx_label,
                );
                let _ = writeln!(out, "{pad}    {res} = {ev};");
                let _ = writeln!(out, "{pad}}}");
                res
            }
        }
    }

    fn emit_stmts(
        &mut self,
        stmts: &[MStmt],
        st_ptr: &str,
        reset_fn: &str,
        locals: &mut BTreeMap<String, String>,
        out: &mut String,
        pad: &str,
        ctx_label: &str,
    ) {
        for s in stmts {
            match s {
                MStmt::Let { name, val } | MStmt::Var { name, val } => {
                    let v = self.emit_expr_into(val, st_ptr, locals, out, pad, "1", ctx_label);
                    let cname = self.fresh(&format!("l_{name}"));
                    let mut_kw = if matches!(s, MStmt::Let { .. }) {
                        "const "
                    } else {
                        ""
                    };
                    let _ = writeln!(out, "{pad}{mut_kw}int32_t {cname} = {v};");
                    let _ = writeln!(out, "{pad}(void){cname};");
                    locals.insert(name.clone(), cname);
                }
                MStmt::SetVar { name, val } => {
                    let v = self.emit_expr_into(val, st_ptr, locals, out, pad, "1", ctx_label);
                    let cname = locals
                        .get(name)
                        .cloned()
                        .expect("set_var target bound in scope");
                    let _ = writeln!(out, "{pad}{cname} = {v};");
                }
                MStmt::SetState { var_idx, val } => {
                    let v = self.emit_expr_into(val, st_ptr, locals, out, pad, "1", ctx_label);
                    let meta = &self.vars[*var_idx];
                    let tv = self.fresh("sv");
                    let cty = storage_c_type(meta.domain);
                    let _ = writeln!(out, "{pad}const int32_t {tv} = {v};");
                    let _ = writeln!(
                        out,
                        "{pad}if ({tv} < {} || {tv} > {}) {{ if (out_fault) *out_fault = \"state `{}` out of domain in {}\"; return 1; }}",
                        meta.domain.lo,
                        meta.domain.hi,
                        meta.name,
                        c_escape_str(ctx_label)
                    );
                    let _ = writeln!(out, "{pad}{st_ptr}->{} = ({cty}){tv};", meta.name);
                }
                MStmt::SetAt { var_idx, idx, val } => {
                    let iv = self.emit_expr_into(idx, st_ptr, locals, out, pad, "1", ctx_label);
                    let vv = self.emit_expr_into(val, st_ptr, locals, out, pad, "1", ctx_label);
                    let meta = &self.vars[*var_idx];
                    let ti = self.fresh("si");
                    let tv = self.fresh("sav");
                    let cty = storage_c_type(meta.domain);
                    let _ = writeln!(out, "{pad}const int32_t {ti} = {iv};");
                    let _ = writeln!(out, "{pad}const int32_t {tv} = {vv};");
                    let _ = writeln!(
                        out,
                        "{pad}if ({ti} < 0 || {ti} >= {}) {{ if (out_fault) *out_fault = \"array write `{}` out of bounds in {}\"; return 1; }}",
                        meta.len,
                        meta.name,
                        c_escape_str(ctx_label)
                    );
                    let _ = writeln!(
                        out,
                        "{pad}if ({tv} < {} || {tv} > {}) {{ if (out_fault) *out_fault = \"array `{}` out of domain in {}\"; return 1; }}",
                        meta.domain.lo,
                        meta.domain.hi,
                        meta.name,
                        c_escape_str(ctx_label)
                    );
                    let _ = writeln!(out, "{pad}{st_ptr}->{}[{ti}] = ({cty}){tv};", meta.name);
                }
                MStmt::ResetVolatiles => {
                    let _ = writeln!(out, "{pad}{reset_fn}({st_ptr});");
                }
                MStmt::When { cond, body } => {
                    let cv = self.emit_expr_into(cond, st_ptr, locals, out, pad, "1", ctx_label);
                    let _ = writeln!(out, "{pad}if (({cv}) != 0) {{");
                    let mut inner_locals = locals.clone();
                    self.emit_stmts(
                        body,
                        st_ptr,
                        reset_fn,
                        &mut inner_locals,
                        out,
                        &format!("{pad}    "),
                        ctx_label,
                    );
                    let _ = writeln!(out, "{pad}}}");
                }
                MStmt::IfStmt {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let cv = self.emit_expr_into(cond, st_ptr, locals, out, pad, "1", ctx_label);
                    let _ = writeln!(out, "{pad}if (({cv}) != 0) {{");
                    let mut t_locals = locals.clone();
                    self.emit_stmts(
                        then_body,
                        st_ptr,
                        reset_fn,
                        &mut t_locals,
                        out,
                        &format!("{pad}    "),
                        ctx_label,
                    );
                    let _ = writeln!(out, "{pad}}} else {{");
                    let mut e_locals = locals.clone();
                    self.emit_stmts(
                        else_body,
                        st_ptr,
                        reset_fn,
                        &mut e_locals,
                        out,
                        &format!("{pad}    "),
                        ctx_label,
                    );
                    let _ = writeln!(out, "{pad}}}");
                }
                MStmt::For {
                    ivar,
                    start,
                    end,
                    body,
                } => {
                    let sv = self.emit_expr_into(start, st_ptr, locals, out, pad, "1", ctx_label);
                    let ev = self.emit_expr_into(end, st_ptr, locals, out, pad, "1", ctx_label);
                    let tl = self.fresh("flo");
                    let th = self.fresh("fhi");
                    let iv = self.fresh(&format!("i_{ivar}"));
                    let _ = writeln!(out, "{pad}const int32_t {tl} = {sv};");
                    let _ = writeln!(out, "{pad}const int32_t {th} = {ev};");
                    let _ = writeln!(
                        out,
                        "{pad}if ({th} > {tl} && ((int64_t){th} - (int64_t){tl}) > {MAX_FOR_ITERS}) {{ if (out_fault) *out_fault = \"for loop `{ivar}` exceeds MAX_FOR_ITERS in {}\"; return 1; }}",
                        c_escape_str(ctx_label)
                    );
                    let _ = writeln!(out, "{pad}for (int32_t {iv} = {tl}; {iv} < {th}; ++{iv}) {{");
                    let _ = writeln!(out, "{pad}    (void){iv};");
                    let mut inner_locals = locals.clone();
                    inner_locals.insert(ivar.clone(), iv);
                    self.emit_stmts(
                        body,
                        st_ptr,
                        reset_fn,
                        &mut inner_locals,
                        out,
                        &format!("{pad}    "),
                        ctx_label,
                    );
                    let _ = writeln!(out, "{pad}}}");
                }
            }
        }
    }
}

pub fn emit_state_model_c11_header(model: &CompiledStateModel) -> String {
    let m = model.name.as_str();
    let pascal = to_pascal_case(m);
    let upper = to_upper_snake(m);

    let mut actions = Vec::new();
    let mut max_choices = 0usize;
    for (si, step) in model.steps.iter().enumerate() {
        max_choices = max_choices.max(step.choices.len());
        let mut vals = Vec::new();
        let mut descs = Vec::new();
        collect_ground_actions(si, step, 0, &mut vals, &mut descs, &mut actions);
    }
    let arg_slots = max_choices.max(1);
    let hash_cap = next_pow2_min16(model.max_states.saturating_mul(2));

    let mut out = String::with_capacity(16 * 1024);
    let _ = writeln!(out, "#ifndef ERMINEA_MODEL_{upper}_H");
    let _ = writeln!(out, "#define ERMINEA_MODEL_{upper}_H");
    out.push_str(
        "/*\n\
         * Auto-generated by `erminea emit-model-c` (experimental explicit-state BFS conformance header).\n\
         * Verification grade: bfs_explicit_state_model (smt_verified: false).\n\
         * Freestanding C11 / C++17: zero malloc, zero stdio, zero recursion.\n\
         */\n\
         #include <stdbool.h>\n\
         #include <stddef.h>\n\
         #include <stdint.h>\n\
         #include <string.h>\n\
         \n\
         #ifdef __cplusplus\n\
         extern \"C\" {\n\
         #endif\n\n",
    );

    for (cname, cval) in &model.consts {
        let _ = writeln!(
            out,
            "#define {upper}_{} ((int32_t){cval})",
            to_upper_snake(cname)
        );
    }
    for (ename, variants) in &model.enums {
        let e_up = to_upper_snake(ename);
        for (vi, vname) in variants.iter().enumerate() {
            let _ = writeln!(
                out,
                "#define {upper}_{e_up}_{} ((int32_t){vi})",
                to_upper_snake(vname)
            );
        }
    }
    let _ = writeln!(out, "\n#define {upper}_MODEL_MAX_STATES ({}u)", model.max_states);
    let _ = writeln!(out, "#define {upper}_MODEL_HASH_CAP ({hash_cap}u)");
    let _ = writeln!(out, "#define {upper}_MODEL_ACTION_COUNT ({}u)", actions.len());
    let _ = writeln!(out, "#define {upper}_MODEL_TRACE_CAP (256u)\n");

    let _ = writeln!(out, "typedef struct {pascal}ModelState {{");
    if model.vars.is_empty() {
        out.push_str("    uint8_t _unused;\n");
    }
    for v in &model.vars {
        let cty = storage_c_type(v.domain);
        if v.len == 1 {
            let _ = writeln!(out, "    {cty} {};", v.name);
        } else {
            let _ = writeln!(out, "    {cty} {}[{}];", v.name, v.len);
        }
    }
    let _ = writeln!(out, "}} {pascal}ModelState;\n");

    let _ = writeln!(out, "typedef enum {pascal}StepKind {{");
    for (si, step) in model.steps.iter().enumerate() {
        let _ = writeln!(
            out,
            "    {upper}_STEP_{} = {si},",
            to_upper_snake(&step.name)
        );
    }
    let _ = writeln!(out, "}} {pascal}StepKind;\n");

    let _ = writeln!(out, "typedef struct {pascal}Action {{");
    let _ = writeln!(out, "    {pascal}StepKind kind;");
    out.push_str("    uint16_t action_id;\n");
    let _ = writeln!(out, "    int32_t args[{arg_slots}];");
    out.push_str("    const char *label;\n");
    let _ = writeln!(out, "}} {pascal}Action;\n");

    let _ = writeln!(
        out,
        "static const {pascal}Action {m}_model_actions[{upper}_MODEL_ACTION_COUNT] = {{"
    );
    for (aid, act) in actions.iter().enumerate() {
        let step_up = to_upper_snake(&model.steps[act.step_idx].name);
        let mut arg_list = Vec::with_capacity(arg_slots);
        for slot in 0..arg_slots {
            arg_list.push(act.args.get(slot).copied().unwrap_or(0).to_string());
        }
        let _ = writeln!(
            out,
            "    {{ {upper}_STEP_{step_up}, {aid}u, {{ {} }}, \"{}\" }},",
            arg_list.join(", "),
            c_escape_str(&act.label)
        );
    }
    out.push_str("};\n\n");

    // Helper: append C string into fixed buffer without stdio.
    let _ = writeln!(
        out,
        "static inline size_t {m}_model_append_str(char *dst, size_t cap, size_t pos, const char *s) {{"
    );
    out.push_str(
        "    if (dst == NULL || cap == 0u || pos + 1u >= cap || s == NULL) return pos;\n\
             while (*s != '\\0' && pos + 1u < cap) { dst[pos++] = *s++; }\n\
             dst[pos] = '\\0';\n\
             return pos;\n\
         }\n\n",
    );

    // init
    let _ = writeln!(
        out,
        "static inline void {m}_model_init({pascal}ModelState *st) {{"
    );
    out.push_str("    memset(st, 0, sizeof(*st));\n");
    for v in &model.vars {
        let cty = storage_c_type(v.domain);
        if v.len == 1 {
            let _ = writeln!(out, "    st->{} = ({cty}){};", v.name, v.init);
        } else {
            for i in 0..v.len {
                let _ = writeln!(out, "    st->{}[{i}] = ({cty}){};", v.name, v.init);
            }
        }
    }
    out.push_str("}\n\n");

    // reset_volatiles
    let _ = writeln!(
        out,
        "static inline void {m}_model_reset_volatiles({pascal}ModelState *st) {{"
    );
    for v in &model.vars {
        if !v.is_durable {
            let cty = storage_c_type(v.domain);
            if v.len == 1 {
                let _ = writeln!(out, "    st->{} = ({cty}){};", v.name, v.init);
            } else {
                for i in 0..v.len {
                    let _ = writeln!(out, "    st->{}[{i}] = ({cty}){};", v.name, v.init);
                }
            }
        }
    }
    out.push_str("}\n\n");

    // check_invariants
    let _ = writeln!(
        out,
        "static inline bool {m}_model_check_invariants(const {pascal}ModelState *st, const char **out_failed_inv) {{"
    );
    out.push_str("    const char **out_fault = out_failed_inv;\n    (void)out_fault;\n    (void)st;\n");
    let mut inv_ctx = ExprCtx::new(&model.vars);
    for inv in &model.invariants {
        let empty = BTreeMap::new();
        let mut body = String::new();
        let v = inv_ctx.emit_expr_into(
            &inv.expr,
            "st",
            &empty,
            &mut body,
            "    ",
            "false",
            &format!("invariant `{}`", inv.name),
        );
        out.push_str(&body);
        let _ = writeln!(
            out,
            "    if (({v}) == 0) {{ if (out_failed_inv) *out_failed_inv = \"{}\"; return false; }}",
            c_escape_str(&inv.name)
        );
    }
    out.push_str("    return true;\n}\n\n");

    // try_step
    let reset_fn = format!("{m}_model_reset_volatiles");
    let _ = writeln!(
        out,
        "static inline int {m}_model_try_step(const {pascal}ModelState *src, uint32_t action_id, {pascal}ModelState *dst, const char **out_fault) {{"
    );
    out.push_str("    if (out_fault) *out_fault = NULL;\n");
    let _ = writeln!(
        out,
        "    if (action_id >= {upper}_MODEL_ACTION_COUNT) {{ if (out_fault) *out_fault = \"invalid action_id\"; return 1; }}"
    );
    let _ = writeln!(
        out,
        "    const {pascal}Action *act = &{m}_model_actions[action_id];"
    );
    out.push_str("    switch (act->kind) {\n");
    let mut step_ctx = ExprCtx::new(&model.vars);
    for step in &model.steps {
        let step_up = to_upper_snake(&step.name);
        let ctx_label = format!("step `{}`", step.name);
        let _ = writeln!(out, "        case {upper}_STEP_{step_up}: {{");
        let mut locals = BTreeMap::new();
        for (ci, (pname, _)) in step.choices.iter().enumerate() {
            let cname = step_ctx.fresh(&format!("c_{pname}"));
            let _ = writeln!(out, "            const int32_t {cname} = act->args[{ci}];");
            let _ = writeln!(out, "            (void){cname};");
            locals.insert(pname.clone(), cname);
        }
        if let Some(ref g) = step.guard {
            let mut gbody = String::new();
            let gv = step_ctx.emit_expr_into(
                g,
                "src",
                &locals,
                &mut gbody,
                "            ",
                "1",
                &ctx_label,
            );
            out.push_str(&gbody);
            let _ = writeln!(out, "            if (({gv}) == 0) return 0;");
        }
        out.push_str("            memset(dst, 0, sizeof(*dst));\n");
        out.push_str("            *dst = *src;\n");
        if step.is_crash {
            let _ = writeln!(out, "            {reset_fn}(dst);");
        }
        let mut sbody = String::new();
        step_ctx.emit_stmts(
            &step.body,
            "dst",
            &reset_fn,
            &mut locals,
            &mut sbody,
            "            ",
            &ctx_label,
        );
        out.push_str(&sbody);
        out.push_str("            return 1;\n");
        out.push_str("        }\n");
    }
    out.push_str("    }\n    return 0;\n}\n\n");

    // Hash helper
    let _ = writeln!(
        out,
        "static inline uint32_t {m}_model_hash_state(const {pascal}ModelState *st) {{"
    );
    out.push_str(
        "    const uint8_t *p = (const uint8_t *)st;\n\
             uint32_t h = 0x811c9dc5u;\n\
             for (size_t i = 0u; i < sizeof(*st); ++i) {\n\
                 h ^= (uint32_t)p[i];\n\
                 h *= 0x01000193u;\n\
             }\n\
             return h;\n\
         }\n\n",
    );

    // Arena, Adapter, Report
    let _ = writeln!(out, "typedef struct {pascal}ModelArena {{");
    let _ = writeln!(out, "    {pascal}ModelState states[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    {pascal}ModelState scratch_cand;");
    let _ = writeln!(out, "    {pascal}ModelState replay_cand;");
    let _ = writeln!(out, "    uint32_t hash_slot[{upper}_MODEL_HASH_CAP];");
    let _ = writeln!(out, "    int32_t parent_state[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    uint16_t parent_action[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    int32_t first_child[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    int32_t next_sibling[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    uint32_t dfs_node[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    uint32_t dfs_depth[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    int32_t dfs_child_cursor[{upper}_MODEL_MAX_STATES];");
    let _ = writeln!(out, "    uint16_t trace_actions[{upper}_MODEL_TRACE_CAP];");
    let _ = writeln!(out, "}} {pascal}ModelArena;\n");

    let _ = writeln!(out, "typedef struct {pascal}ConformanceAdapter {{");
    out.push_str("    void *user_ctx;\n");
    out.push_str("    void *scratch_sut;\n");
    out.push_str("    void *const *sut_stack;\n");
    out.push_str("    uint32_t sut_stack_cap;\n");
    out.push_str("    bool (*init_sut)(void *user_ctx, void *sut, char *err_buf, size_t err_cap);\n");
    out.push_str("    void (*clone_sut)(void *user_ctx, void *dst_sut, const void *src_sut);\n");
    let _ = writeln!(
        out,
        "    bool (*apply_action)(void *user_ctx, void *sut, const {pascal}Action *act, const {pascal}ModelState *pre_state, const {pascal}ModelState *post_state, char *err_buf, size_t err_cap);"
    );
    let _ = writeln!(
        out,
        "    bool (*check_state)(void *user_ctx, void *sut, const {pascal}ModelState *expected, char *err_buf, size_t err_cap);"
    );
    let _ = writeln!(out, "}} {pascal}ConformanceAdapter;\n");

    let _ = writeln!(out, "typedef struct {pascal}ConformanceReport {{");
    out.push_str("    bool ok;\n");
    out.push_str("    uint32_t reachable_states;\n");
    out.push_str("    uint64_t transitions_checked;\n");
    out.push_str("    uint32_t failed_state_idx;\n");
    out.push_str("    const char *failed_action;\n");
    out.push_str("    char detail[160];\n");
    out.push_str("    char shortest_trace[512];\n");
    let _ = writeln!(out, "}} {pascal}ConformanceReport;\n");

    // Trace formatter
    let _ = writeln!(
        out,
        "static inline uint32_t {m}_model_build_trace_ids({pascal}ModelArena *arena, uint32_t state_idx) {{"
    );
    out.push_str("    uint32_t len = 0u;\n");
    out.push_str("    int32_t cur = (int32_t)state_idx;\n");
    let _ = writeln!(
        out,
        "    while (cur > 0 && arena->parent_state[cur] >= 0 && len < {upper}_MODEL_TRACE_CAP) {{"
    );
    out.push_str("        arena->trace_actions[len++] = arena->parent_action[cur];\n");
    out.push_str("        cur = arena->parent_state[cur];\n");
    out.push_str("    }\n");
    out.push_str("    for (uint32_t i = 0u; i < len / 2u; ++i) {\n");
    out.push_str("        uint16_t tmp = arena->trace_actions[i];\n");
    out.push_str("        arena->trace_actions[i] = arena->trace_actions[len - 1u - i];\n");
    out.push_str("        arena->trace_actions[len - 1u - i] = tmp;\n");
    out.push_str("    }\n");
    out.push_str("    return len;\n}\n\n");

    let _ = writeln!(
        out,
        "static inline void {m}_model_format_trace({pascal}ModelArena *arena, uint32_t state_idx, const char *tail_label, char *buf, size_t cap) {{"
    );
    out.push_str("    if (buf == NULL || cap == 0u) return;\n    buf[0] = '\\0';\n");
    let _ = writeln!(
        out,
        "    uint32_t len = {m}_model_build_trace_ids(arena, state_idx);"
    );
    out.push_str("    size_t pos = 0u;\n");
    out.push_str("    for (uint32_t i = 0u; i < len; ++i) {\n");
    let _ = writeln!(
        out,
        "        if (i > 0u) pos = {m}_model_append_str(buf, cap, pos, \" -> \");"
    );
    let _ = writeln!(
        out,
        "        pos = {m}_model_append_str(buf, cap, pos, {m}_model_actions[arena->trace_actions[i]].label);"
    );
    out.push_str("    }\n");
    out.push_str("    if (tail_label != NULL) {\n");
    let _ = writeln!(
        out,
        "        if (pos > 0u) pos = {m}_model_append_str(buf, cap, pos, \" -> \");"
    );
    let _ = writeln!(
        out,
        "        (void){m}_model_append_str(buf, cap, pos, tail_label);"
    );
    out.push_str("    }\n}\n\n");

    // Hash lookup/insert
    let _ = writeln!(
        out,
        "static inline int32_t {m}_model_hash_find(const {pascal}ModelArena *arena, const {pascal}ModelState *cand) {{"
    );
    let _ = writeln!(
        out,
        "    uint32_t mask = {upper}_MODEL_HASH_CAP - 1u;\n    uint32_t slot = {m}_model_hash_state(cand) & mask;"
    );
    out.push_str("    for (;;) {\n");
    out.push_str("        uint32_t enc = arena->hash_slot[slot];\n");
    out.push_str("        if (enc == 0u) return -1;\n");
    out.push_str("        uint32_t idx = enc - 1u;\n");
    out.push_str("        if (memcmp(&arena->states[idx], cand, sizeof(*cand)) == 0) return (int32_t)idx;\n");
    out.push_str("        slot = (slot + 1u) & mask;\n");
    out.push_str("    }\n}\n\n");

    let _ = writeln!(
        out,
        "static inline void {m}_model_hash_insert({pascal}ModelArena *arena, uint32_t idx) {{"
    );
    let _ = writeln!(
        out,
        "    uint32_t mask = {upper}_MODEL_HASH_CAP - 1u;\n    uint32_t slot = {m}_model_hash_state(&arena->states[idx]) & mask;"
    );
    out.push_str("    while (arena->hash_slot[slot] != 0u) { slot = (slot + 1u) & mask; }\n");
    out.push_str("    arena->hash_slot[slot] = idx + 1u;\n}\n\n");

    // Conformance runner
    let _ = writeln!(
        out,
        "static inline bool {m}_model_replay_to({pascal}ModelArena *arena, const {pascal}ConformanceAdapter *adapter, uint32_t state_idx, void *dst_sut, char *err_buf, size_t err_cap) {{"
    );
    out.push_str("    if (!adapter->init_sut(adapter->user_ctx, dst_sut, err_buf, err_cap)) return false;\n");
    let _ = writeln!(
        out,
        "    uint32_t len = {m}_model_build_trace_ids(arena, state_idx);"
    );
    out.push_str("    uint32_t cur = 0u;\n");
    out.push_str("    for (uint32_t i = 0u; i < len; ++i) {\n");
    out.push_str("        uint16_t aid = arena->trace_actions[i];\n");
    out.push_str("        const char *fault = NULL;\n");
    let _ = writeln!(
        out,
        "        if ({m}_model_try_step(&arena->states[cur], aid, &arena->replay_cand, &fault) != 1 || fault != NULL) return false;"
    );
    let _ = writeln!(
        out,
        "        if (!adapter->apply_action(adapter->user_ctx, dst_sut, &{m}_model_actions[aid], &arena->states[cur], &arena->replay_cand, err_buf, err_cap)) return false;"
    );
    let _ = writeln!(
        out,
        "        int32_t nxt = {m}_model_hash_find(arena, &arena->replay_cand);"
    );
    out.push_str("        if (nxt < 0) return false;\n");
    out.push_str("        cur = (uint32_t)nxt;\n");
    out.push_str("    }\n    return true;\n}\n\n");

    let _ = writeln!(
        out,
        "static inline bool {m}_model_run_conformance({pascal}ModelArena *arena, const {pascal}ConformanceAdapter *adapter, {pascal}ConformanceReport *rep) {{"
    );
    out.push_str("    memset(rep, 0, sizeof(*rep));\n");
    out.push_str("    if (arena == NULL || adapter == NULL || adapter->scratch_sut == NULL || adapter->sut_stack == NULL || adapter->sut_stack_cap < 2u || adapter->init_sut == NULL || adapter->clone_sut == NULL || adapter->apply_action == NULL || adapter->check_state == NULL) {\n");
    let _ = writeln!(
        out,
        "        (void){m}_model_append_str(rep->detail, sizeof(rep->detail), 0u, \"invalid conformance adapter or arena\");"
    );
    out.push_str("        return false;\n    }\n\n");

    // Phase 1: BFS
    out.push_str("    memset(arena->hash_slot, 0, sizeof(arena->hash_slot));\n");
    let _ = writeln!(out, "    {m}_model_init(&arena->states[0]);");
    out.push_str("    const char *inv_fail = NULL;\n");
    let _ = writeln!(
        out,
        "    if (!{m}_model_check_invariants(&arena->states[0], &inv_fail)) {{"
    );
    out.push_str("        rep->failed_state_idx = 0u;\n");
    let _ = writeln!(
        out,
        "        (void){m}_model_append_str(rep->detail, sizeof(rep->detail), 0u, inv_fail ? inv_fail : \"init invariant failed\");"
    );
    out.push_str("        return false;\n    }\n");
    out.push_str("    arena->parent_state[0] = -1;\n");
    out.push_str("    arena->parent_action[0] = 0u;\n");
    out.push_str("    arena->first_child[0] = -1;\n");
    out.push_str("    arena->next_sibling[0] = -1;\n");
    let _ = writeln!(out, "    {m}_model_hash_insert(arena, 0u);");
    out.push_str("    uint32_t head = 0u;\n    uint32_t count = 1u;\n\n");
    out.push_str("    while (head < count) {\n");
    out.push_str("        uint32_t u = head++;\n");
    let _ = writeln!(
        out,
        "        for (uint32_t a = 0u; a < {upper}_MODEL_ACTION_COUNT; ++a) {{"
    );
    out.push_str("            const char *fault = NULL;\n");
    let _ = writeln!(
        out,
        "            int rc = {m}_model_try_step(&arena->states[u], a, &arena->scratch_cand, &fault);"
    );
    out.push_str("            if (rc == 0) continue;\n");
    out.push_str("            if (fault != NULL) {\n");
    out.push_str("                rep->reachable_states = count;\n");
    out.push_str("                rep->failed_state_idx = u;\n");
    let _ = writeln!(out, "                rep->failed_action = {m}_model_actions[a].label;");
    let _ = writeln!(
        out,
        "                (void){m}_model_append_str(rep->detail, sizeof(rep->detail), 0u, fault);"
    );
    let _ = writeln!(
        out,
        "                {m}_model_format_trace(arena, u, rep->failed_action, rep->shortest_trace, sizeof(rep->shortest_trace));"
    );
    out.push_str("                return false;\n            }\n");
    let _ = writeln!(
        out,
        "            if ({m}_model_hash_find(arena, &arena->scratch_cand) < 0) {{"
    );
    let _ = writeln!(out, "                if (count >= {upper}_MODEL_MAX_STATES) {{");
    out.push_str("                    rep->reachable_states = count;\n");
    out.push_str("                    rep->failed_state_idx = u;\n");
    let _ = writeln!(
        out,
        "                    rep->failed_action = {m}_model_actions[a].label;"
    );
    let _ = writeln!(
        out,
        "                    (void){m}_model_append_str(rep->detail, sizeof(rep->detail), 0u, \"state_cap_exceeded\");"
    );
    let _ = writeln!(
        out,
        "                    {m}_model_format_trace(arena, u, rep->failed_action, rep->shortest_trace, sizeof(rep->shortest_trace));"
    );
    out.push_str("                    return false;\n                }\n");
    out.push_str("                uint32_t v = count++;\n");
    out.push_str("                arena->states[v] = arena->scratch_cand;\n");
    let _ = writeln!(out, "                {m}_model_hash_insert(arena, v);");
    out.push_str("                arena->parent_state[v] = (int32_t)u;\n");
    out.push_str("                arena->parent_action[v] = (uint16_t)a;\n");
    out.push_str("                arena->first_child[v] = -1;\n");
    out.push_str("                arena->next_sibling[v] = arena->first_child[u];\n");
    out.push_str("                arena->first_child[u] = (int32_t)v;\n");
    out.push_str("                inv_fail = NULL;\n");
    let _ = writeln!(
        out,
        "                if (!{m}_model_check_invariants(&arena->states[v], &inv_fail)) {{"
    );
    out.push_str("                    rep->reachable_states = count;\n");
    out.push_str("                    rep->failed_state_idx = v;\n");
    let _ = writeln!(
        out,
        "                    rep->failed_action = {m}_model_actions[a].label;"
    );
    let _ = writeln!(
        out,
        "                    (void){m}_model_append_str(rep->detail, sizeof(rep->detail), 0u, inv_fail ? inv_fail : \"invariant violated\");"
    );
    let _ = writeln!(
        out,
        "                    {m}_model_format_trace(arena, v, NULL, rep->shortest_trace, sizeof(rep->shortest_trace));"
    );
    out.push_str("                    return false;\n                }\n");
    out.push_str("            }\n        }\n    }\n");
    out.push_str("    rep->reachable_states = count;\n\n");

    // Phase 2: Iterative spanning-tree DFS over ALL transitions
    out.push_str("    if (!adapter->init_sut(adapter->user_ctx, adapter->sut_stack[0], rep->detail, sizeof(rep->detail))) return false;\n");
    out.push_str("    if (!adapter->check_state(adapter->user_ctx, adapter->sut_stack[0], &arena->states[0], rep->detail, sizeof(rep->detail))) {\n");
    out.push_str("        rep->failed_state_idx = 0u;\n");
    out.push_str("        return false;\n    }\n");
    out.push_str("    const uint32_t live_cap = adapter->sut_stack_cap - 1u;\n");
    out.push_str("    void *const deep_slot = adapter->sut_stack[live_cap];\n");
    out.push_str("    uint32_t sp = 1u;\n");
    out.push_str("    arena->dfs_node[0] = 0u;\n");
    out.push_str("    arena->dfs_depth[0] = 0u;\n");
    out.push_str("    arena->dfs_child_cursor[0] = -2;\n\n");
    out.push_str("    while (sp > 0u) {\n");
    out.push_str("        uint32_t top = sp - 1u;\n");
    out.push_str("        uint32_t u = arena->dfs_node[top];\n");
    out.push_str("        uint32_t d = arena->dfs_depth[top];\n");
    out.push_str("        void *u_sut = NULL;\n");
    out.push_str("        if (d < live_cap) {\n");
    out.push_str("            u_sut = adapter->sut_stack[d];\n");
    out.push_str("        } else {\n");
    let _ = writeln!(
        out,
        "            if (!{m}_model_replay_to(arena, adapter, u, deep_slot, rep->detail, sizeof(rep->detail))) {{"
    );
    out.push_str("                rep->failed_state_idx = u;\n");
    let _ = writeln!(
        out,
        "                {m}_model_format_trace(arena, u, NULL, rep->shortest_trace, sizeof(rep->shortest_trace));"
    );
    out.push_str("                return false;\n            }\n");
    out.push_str("            u_sut = deep_slot;\n");
    out.push_str("        }\n");
    out.push_str("        if (arena->dfs_child_cursor[top] == -2) {\n");
    let _ = writeln!(
        out,
        "            for (uint32_t a = 0u; a < {upper}_MODEL_ACTION_COUNT; ++a) {{"
    );
    out.push_str("                const char *fault = NULL;\n");
    let _ = writeln!(
        out,
        "                if ({m}_model_try_step(&arena->states[u], a, &arena->scratch_cand, &fault) == 0) continue;"
    );
    out.push_str("                adapter->clone_sut(adapter->user_ctx, adapter->scratch_sut, u_sut);\n");
    let _ = writeln!(
        out,
        "                if (!adapter->apply_action(adapter->user_ctx, adapter->scratch_sut, &{m}_model_actions[a], &arena->states[u], &arena->scratch_cand, rep->detail, sizeof(rep->detail)) || !adapter->check_state(adapter->user_ctx, adapter->scratch_sut, &arena->scratch_cand, rep->detail, sizeof(rep->detail))) {{"
    );
    out.push_str("                    rep->failed_state_idx = u;\n");
    let _ = writeln!(
        out,
        "                    rep->failed_action = {m}_model_actions[a].label;"
    );
    let _ = writeln!(
        out,
        "                    {m}_model_format_trace(arena, u, rep->failed_action, rep->shortest_trace, sizeof(rep->shortest_trace));"
    );
    out.push_str("                    return false;\n                }\n");
    out.push_str("                rep->transitions_checked++;\n");
    out.push_str("            }\n");
    out.push_str("            arena->dfs_child_cursor[top] = arena->first_child[u];\n");
    out.push_str("        }\n");
    out.push_str("        int32_t v = arena->dfs_child_cursor[top];\n");
    out.push_str("        if (v >= 0) {\n");
    out.push_str("            arena->dfs_child_cursor[top] = arena->next_sibling[v];\n");
    out.push_str("            if (d + 1u < live_cap) {\n");
    out.push_str("                uint16_t paid = arena->parent_action[v];\n");
    out.push_str("                adapter->clone_sut(adapter->user_ctx, adapter->sut_stack[d + 1u], u_sut);\n");
    let _ = writeln!(
        out,
        "                if (!adapter->apply_action(adapter->user_ctx, adapter->sut_stack[d + 1u], &{m}_model_actions[paid], &arena->states[u], &arena->states[v], rep->detail, sizeof(rep->detail))) {{"
    );
    out.push_str("                    rep->failed_state_idx = (uint32_t)v;\n");
    let _ = writeln!(
        out,
        "                    rep->failed_action = {m}_model_actions[paid].label;"
    );
    let _ = writeln!(
        out,
        "                    {m}_model_format_trace(arena, (uint32_t)v, NULL, rep->shortest_trace, sizeof(rep->shortest_trace));"
    );
    out.push_str("                    return false;\n                }\n");
    out.push_str("            }\n");
    out.push_str("            arena->dfs_node[sp] = (uint32_t)v;\n");
    out.push_str("            arena->dfs_depth[sp] = d + 1u;\n");
    out.push_str("            arena->dfs_child_cursor[sp] = -2;\n");
    out.push_str("            sp++;\n");
    out.push_str("        } else {\n");
    out.push_str("            sp--;\n");
    out.push_str("        }\n    }\n");
    out.push_str("    rep->ok = true;\n    return true;\n}\n\n");

    out.push_str("#ifdef __cplusplus\n}\n#endif\n");
    let _ = writeln!(out, "#endif /* ERMINEA_MODEL_{upper}_H */");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_spec::state_model::{check_state_model, parse_state_model};
    use std::fs;
    use std::process::Command;

    #[test]
    fn emitted_state_model_c11_compiles_with_small_frames_and_catches_drift() {
        let src = r#"
(state_model mini_crash
  (max_states 64)
  (const MAX_V 2)
  (enum Phase (Idle Crashed))
  (durable disk (range 0 2) (init 0))
  (durable oracle (range 0 2) (init 0))
  (volatile phase Phase (init Idle))
  (volatile ram (range 0 2) (init 0))
  (step write_val
    (choose (v (range 1 MAX_V)))
    (guard { phase == Idle })
    (set disk v)
    (set ram v)
    (set oracle v))
  (crash_step crash (set phase Crashed))
  (step recover
    (guard { phase == Crashed })
    (set ram disk)
    (set phase Idle))
  (invariant matches_oracle { phase == Idle ==> ram == oracle }))
"#;
        let model = parse_state_model(src).expect("parse mini_crash");
        let bfs = check_state_model(&model).expect("bfs mini_crash");
        let hdr = emit_state_model_c11_header(&model);
        let dir = std::env::temp_dir().join(format!("erminea_model_c_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("mini_crash.h"), &hdr).expect("write header");
        let driver = format!(
            r#"
#include <stdio.h>
#include <stdlib.h>
#include "mini_crash.h"

typedef struct Sut {{
    int32_t disk;
    int32_t ram;
    int32_t phase;
}} Sut;

typedef struct Ctx {{
    bool drop_recover_bug;
}} Ctx;

static bool init_sut(void *u, void *p, char *e, size_t ec) {{
    (void)u; (void)e; (void)ec;
    Sut *s = (Sut *)p;
    s->disk = 0; s->ram = 0; s->phase = MINI_CRASH_PHASE_IDLE;
    return true;
}}
static void clone_sut(void *u, void *dst, const void *src) {{
    (void)u;
    *(Sut *)dst = *(const Sut *)src;
}}
static bool apply_sut(void *u, void *p, const MiniCrashAction *act, const MiniCrashModelState *pre, const MiniCrashModelState *post, char *e, size_t ec) {{
    (void)pre; (void)post; (void)e; (void)ec;
    Ctx *c = (Ctx *)u;
    Sut *s = (Sut *)p;
    switch (act->kind) {{
        case MINI_CRASH_STEP_WRITE_VAL: s->disk = act->args[0]; s->ram = act->args[0]; break;
        case MINI_CRASH_STEP_CRASH: s->ram = 0; s->phase = MINI_CRASH_PHASE_CRASHED; break;
        case MINI_CRASH_STEP_RECOVER:
            s->ram = c->drop_recover_bug ? 0 : s->disk;
            s->phase = MINI_CRASH_PHASE_IDLE;
            break;
    }}
    return true;
}}
static bool check_sut(void *u, void *p, const MiniCrashModelState *exp, char *e, size_t ec) {{
    (void)u;
    const Sut *s = (const Sut *)p;
    if (s->disk != exp->disk || s->ram != exp->ram || s->phase != exp->phase) {{
        (void)mini_crash_model_append_str(e, ec, 0u, "state mismatch");
        return false;
    }}
    return true;
}}

static MiniCrashModelArena arena;
static MiniCrashConformanceReport rep;
static Sut scratch;
static Sut stack_suts[16];

int main(void) {{
    void *stack_ptrs[16];
    for (int i = 0; i < 16; ++i) stack_ptrs[i] = &stack_suts[i];
    Ctx ok_ctx = {{ false }};
    MiniCrashConformanceAdapter ad = {{ &ok_ctx, &scratch, stack_ptrs, 16u, init_sut, clone_sut, apply_sut, check_sut }};
    if (!mini_crash_model_run_conformance(&arena, &ad, &rep)) {{
        fprintf(stderr, "expected ok, got: %s | trace=%s\n", rep.detail, rep.shortest_trace);
        return 1;
    }}
    if (rep.reachable_states != {}u || rep.transitions_checked != {}ull) {{
        fprintf(stderr, "count mismatch: states=%u trans=%llu\n", rep.reachable_states, (unsigned long long)rep.transitions_checked);
        return 2;
    }}
    Ctx bad_ctx = {{ true }};
    ad.user_ctx = &bad_ctx;
    if (mini_crash_model_run_conformance(&arena, &ad, &rep) || rep.shortest_trace[0] == '\0') {{
        fprintf(stderr, "expected drift failure with trace\n");
        return 3;
    }}
    return 0;
}}
"#,
            bfs.reachable_states, bfs.transitions_checked
        );
        let c_path = dir.join("driver.c");
        let bin_path = dir.join(format!("driver{}", std::env::consts::EXE_SUFFIX));
        fs::write(&c_path, driver).expect("write driver");
        let status = Command::new("clang")
            .args([
                "-std=c11",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wframe-larger-than=512",
                "-I",
            ])
            .arg(&dir)
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .status()
            .expect("run clang");
        assert!(status.success(), "clang failed for generated state_model_c header");
        let run_status = Command::new(&bin_path).status().expect("run driver");
        let _ = fs::remove_dir_all(&dir);
        assert!(run_status.success(), "mini_crash conformance driver failed");
    }
}
