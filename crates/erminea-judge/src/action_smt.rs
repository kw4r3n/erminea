//! `action_smt`: Unbounded `Bitwuzla` `QF_ABVFP` 2-state inductive invariant and postcondition
//! prover for discrete `SpecModule` `(state ...)`, `(invariant ...)`, and `(action ...)` blocks.
//!
//! Models each 32-bit table column as an SMT-LIB2 functional array `(Array (_ BitVec 32) <Sort>)`,
//! updates mutated slots via `(store ...)`, and skolemizes universal row frame conditions via a
//! symbolic witness row `0 <= k < capacity`, proving correctness across ALL capacities `N > 0`
//! without loop unrolling or quantifiers.

use crate::{check_smtlib2_satisfiable, run_smtlib2_query, SmtProofOutcome};
use erminea_spec::{
    ActionExpr, ActionParam, ActionSpec, ActionVal, ActionVerifyTier, BinIntOp, ColDomain,
    ColumnSpec, LogicOp, RelOp, ScalarType, SpecModule, StateVarSpec, TableSpec,
};
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionObligationResult {
    pub name: String,
    pub passed: bool,
    pub violated_clause: Option<String>,
    pub outcome: SmtProofOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionSmtReport {
    pub all_proved: bool,
    pub state_count: usize,
    pub invariant_count: usize,
    pub action_count: usize,
    pub obligations: Vec<ActionObligationResult>,
}

erminea_spec::impl_struct_to_json!(ActionObligationResult {
    name,
    passed,
    violated_clause,
    outcome,
});

erminea_spec::impl_struct_to_json!(ActionSmtReport {
    all_proved,
    state_count,
    invariant_count,
    action_count,
    obligations,
});

pub(crate) fn smt_sort(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "Bool",
        ScalarType::F32 => "Float32",
        _ => "(_ BitVec 32)",
    }
}

pub(crate) fn fp_hex(v: f32) -> String {
    format!("(fp_from_u32 #x{:08x})", v.to_bits())
}

pub(crate) fn bv_hex(v: u32) -> String {
    format!("#x{v:08x}")
}

fn action_val_to_smt(v: ActionVal) -> String {
    match v {
        ActionVal::Bool(b) => if b { "true" } else { "false" }.to_string(),
        ActionVal::U32(x) => bv_hex(x),
        ActionVal::I32(x) => bv_hex(x as u32),
        ActionVal::F32(x) => fp_hex(x),
    }
}

fn coerce_smt_scalar(expr_smt: String, from: ScalarType, to: ScalarType) -> String {
    if from == to {
        return expr_smt;
    }
    match (from, to) {
        (ScalarType::U32, ScalarType::I32) | (ScalarType::I32, ScalarType::U32) => expr_smt,
        (ScalarType::U32, ScalarType::F32) => format!("((_ to_fp_unsigned 8 24) RNE {expr_smt})"),
        (ScalarType::I32, ScalarType::F32) => format!("((_ to_fp 8 24) RNE {expr_smt})"),
        (ScalarType::F32, ScalarType::U32) => format!(
            "(ite (or (fp.isNaN {expr_smt}) (fp.leq {expr_smt} ((_ to_fp 8 24) #x00000000))) #x00000000 (ite (fp.geq {expr_smt} ((_ to_fp 8 24) #x4f800000)) #xffffffff ((_ fp.to_ubv 32) RTZ {expr_smt})))"
        ),
        (ScalarType::F32, ScalarType::I32) => format!(
            "(ite (fp.isNaN {expr_smt}) #x00000000 (ite (fp.leq {expr_smt} ((_ to_fp 8 24) #xcf000000)) #x80000000 (ite (fp.geq {expr_smt} ((_ to_fp 8 24) #x4f000000)) #x7fffffff ((_ fp.to_sbv 32) RTZ {expr_smt}))))"
        ),
        (ScalarType::Bool, ScalarType::U32 | ScalarType::I32) => {
            format!("(ite {expr_smt} #x00000001 #x00000000)")
        }
        (ScalarType::U32 | ScalarType::I32, ScalarType::Bool) => {
            format!("(not (= {expr_smt} #x00000000))")
        }
        (ScalarType::Bool, ScalarType::F32) => format!(
            "(ite {expr_smt} ((_ to_fp 8 24) #x3f800000) ((_ to_fp 8 24) #x00000000))"
        ),
        (ScalarType::F32, ScalarType::Bool) => {
            format!("(not (or (fp.isZero {expr_smt}) (fp.isNaN {expr_smt})))")
        }
        _ => expr_smt,
    }
}

pub(crate) struct SmtTranslateCtx<'a> {
    pub(crate) table: &'a TableSpec,
    pub(crate) states: &'a [StateVarSpec],
    pub(crate) params: &'a [ActionParam],
    pub(crate) use_old: bool,
    pub(crate) select_sites: &'a mut Vec<(String, String)>,
    pub(crate) read_bounds: Vec<(String, String)>,
    pub(crate) guard: String,
    pub(crate) locals: Vec<(String, String, ScalarType, String)>,
    pub(crate) let_seq: usize,
}

impl<'a> SmtTranslateCtx<'a> {
    pub(crate) fn new(
        table: &'a TableSpec,
        states: &'a [StateVarSpec],
        params: &'a [ActionParam],
        use_old: bool,
        select_sites: &'a mut Vec<(String, String)>,
    ) -> Self {
        Self {
            table,
            states,
            params,
            use_old,
            select_sites,
            read_bounds: Vec::new(),
            guard: "true".to_string(),
            locals: Vec::new(),
            let_seq: 0,
        }
    }

    fn infer_ty(&self, expr: &ActionExpr) -> Option<ScalarType> {
        self.infer_ty_scoped(expr, &[])
    }

    fn infer_ty_scoped(
        &self,
        expr: &ActionExpr,
        extra: &[(String, ScalarType)],
    ) -> Option<ScalarType> {
        let mut combined: Vec<(String, ScalarType)> = self
            .locals
            .iter()
            .map(|(n, _, ty, _)| (n.clone(), *ty))
            .collect();
        combined.extend_from_slice(extra);
        erminea_spec::action::infer_action_expr_type_scoped(
            expr,
            self.table,
            self.states,
            self.params,
            &combined,
        )
    }

    fn close_with_locals(&self, expr: &str) -> String {
        if expr.contains("_act_let_") {
            let mut s = expr.to_string();
            for (_, sym, _, vs) in self.locals.iter().rev() {
                s = format!("(let (({sym} {vs})) {s})");
            }
            s
        } else {
            expr.to_string()
        }
    }

    fn record_select(&mut self, col: &str, idx_smt: &str) {
        let closed_idx = self.close_with_locals(idx_smt);
        let pair = (col.to_string(), closed_idx);
        if !self.select_sites.contains(&pair) {
            self.select_sites.push(pair);
        }
    }

    fn record_read_bound(&mut self, col: &str, idx_smt: &str) {
        let obl = if self.guard == "true" {
            format!("(bvult {idx_smt} capacity)")
        } else {
            format!("(=> {} (bvult {idx_smt} capacity))", self.guard)
        };
        let closed = self.close_with_locals(&obl);
        self.read_bounds.push((format!("bounds:read_{col}"), closed));
    }

    pub(crate) fn translate(&mut self, expr: &ActionExpr, hint: Option<ScalarType>) -> (String, ScalarType) {
        match expr {
            ActionExpr::Var(v) => {
                if let Some((_, sym, ty, _)) = self.locals.iter().rev().find(|(n, _, _, _)| n == v) {
                    (sym.clone(), *ty)
                } else if v == "capacity" {
                    ("capacity".to_string(), ScalarType::U32)
                } else if v == "k" {
                    ("k".to_string(), ScalarType::U32)
                } else if let Some(p) = self.params.iter().find(|p| p.name == *v) {
                    (format!("param_{}", p.name), p.ty)
                } else {
                    let st = self
                        .states
                        .iter()
                        .find(|s| s.name == *v)
                        .expect("validated state var");
                    let suffix = if self.use_old { "old" } else { "new" };
                    (format!("state_{}_{suffix}", st.name), st.ty)
                }
            }
            ActionExpr::Let(bindings, body) => {
                let saved = self.locals.len();
                let mut smt_binds = Vec::with_capacity(bindings.len());
                for (var, ve) in bindings {
                    let hint_v = self.infer_ty(ve);
                    let (vs, vty) = self.translate(ve, hint_v);
                    self.let_seq += 1;
                    let sym = format!("_act_let_{}", self.let_seq);
                    smt_binds.push((sym.clone(), vs.clone()));
                    self.locals.push((var.clone(), sym, vty, vs));
                }
                let (mut body_s, body_ty) = self.translate(body, hint);
                self.locals.truncate(saved);
                for (sym, vs) in smt_binds.into_iter().rev() {
                    body_s = format!("(let (({sym} {vs})) {body_s})");
                }
                (body_s, body_ty)
            }
            ActionExpr::LitBool(b) => (
                if *b { "true" } else { "false" }.to_string(),
                ScalarType::Bool,
            ),
            ActionExpr::LitF32(v) => (fp_hex(*v), ScalarType::F32),
            ActionExpr::LitInt(iv) => match hint.unwrap_or(ScalarType::U32) {
                ScalarType::F32 => (fp_hex(*iv as f32), ScalarType::F32),
                ScalarType::I32 => (bv_hex((*iv as i32) as u32), ScalarType::I32),
                _ => (bv_hex(*iv as u32), ScalarType::U32),
            },
            ActionExpr::At { col, idx } => {
                let cs = self.table.find_column(col).expect("validated column");
                let (idx_s, idx_ty) = self.translate(idx, Some(ScalarType::U32));
                let idx_u32 = coerce_smt_scalar(idx_s, idx_ty, ScalarType::U32);
                self.record_select(col, &idx_u32);
                self.record_read_bound(col, &idx_u32);
                let arr_name = if self.use_old {
                    format!("col_{col}_old")
                } else {
                    format!("col_{col}_new")
                };
                (format!("(select {arr_name} {idx_u32})"), cs.ty)
            }
            ActionExpr::Old(inner) => {
                let prev = self.use_old;
                self.use_old = true;
                let res = self.translate(inner, hint);
                self.use_old = prev;
                res
            }
            ActionExpr::Not(a) => {
                let (sa, _) = self.translate(a, Some(ScalarType::Bool));
                (format!("(not {sa})"), ScalarType::Bool)
            }
            ActionExpr::Logic(LogicOp::And, a, b) => {
                let (sa, _) = self.translate(a, Some(ScalarType::Bool));
                let prev = self.guard.clone();
                self.guard = if prev == "true" {
                    sa.clone()
                } else {
                    format!("(and {prev} {sa})")
                };
                let (sb, _) = self.translate(b, Some(ScalarType::Bool));
                self.guard = prev;
                (format!("(and {sa} {sb})"), ScalarType::Bool)
            }
            ActionExpr::Logic(LogicOp::Or, a, b) => {
                let (sa, _) = self.translate(a, Some(ScalarType::Bool));
                let prev = self.guard.clone();
                self.guard = if prev == "true" {
                    format!("(not {sa})")
                } else {
                    format!("(and {prev} (not {sa}))")
                };
                let (sb, _) = self.translate(b, Some(ScalarType::Bool));
                self.guard = prev;
                (format!("(or {sa} {sb})"), ScalarType::Bool)
            }
            ActionExpr::Implies(a, b) => {
                let (sa, _) = self.translate(a, Some(ScalarType::Bool));
                let prev = self.guard.clone();
                self.guard = if prev == "true" {
                    sa.clone()
                } else {
                    format!("(and {prev} {sa})")
                };
                let (sb, _) = self.translate(b, Some(ScalarType::Bool));
                self.guard = prev;
                (format!("(=> {sa} {sb})"), ScalarType::Bool)
            }
            ActionExpr::If(c, t, f) => {
                let ty = self
                    .infer_ty(t)
                    .or_else(|| self.infer_ty(f))
                    .or(hint)
                    .unwrap_or(ScalarType::U32);
                let (sc, _) = self.translate(c, Some(ScalarType::Bool));
                let prev = self.guard.clone();
                self.guard = if prev == "true" {
                    sc.clone()
                } else {
                    format!("(and {prev} {sc})")
                };
                let (st, tt) = self.translate(t, Some(ty));
                self.guard = if prev == "true" {
                    format!("(not {sc})")
                } else {
                    format!("(and {prev} (not {sc}))")
                };
                let (sf, tf) = self.translate(f, Some(ty));
                self.guard = prev;
                let ct = coerce_smt_scalar(st, tt, ty);
                let cf = coerce_smt_scalar(sf, tf, ty);
                (format!("(ite {sc} {ct} {cf})"), ty)
            }
            ActionExpr::ToF32(a) => {
                let lit_hint = match a.as_ref() {
                    ActionExpr::LitInt(v) if *v < 0 => Some(ScalarType::I32),
                    _ => None,
                };
                let h = self.infer_ty(a).or(lit_hint).unwrap_or(ScalarType::U32);
                let (sa, ta) = self.translate(a, Some(h));
                (coerce_smt_scalar(sa, ta, ScalarType::F32), ScalarType::F32)
            }
            ActionExpr::ToI32(a) => {
                let h = self.infer_ty(a).unwrap_or(ScalarType::U32);
                let (sa, ta) = self.translate(a, Some(h));
                (coerce_smt_scalar(sa, ta, ScalarType::I32), ScalarType::I32)
            }
            ActionExpr::ToU32(a) => {
                let h = self.infer_ty(a).unwrap_or(ScalarType::I32);
                let (sa, ta) = self.translate(a, Some(h));
                (coerce_smt_scalar(sa, ta, ScalarType::U32), ScalarType::U32)
            }
            ActionExpr::BitNot(a) => {
                let ty = self.infer_ty(a).or(hint).unwrap_or(ScalarType::U32);
                let (sa, ta) = self.translate(a, Some(ty));
                let ca = coerce_smt_scalar(sa, ta, ty);
                (format!("(bvnot {ca})"), ty)
            }
            ActionExpr::BitOp(op, a, b) => {
                let ty = self
                    .infer_ty(a)
                    .or_else(|| self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(ScalarType::U32);
                let (sa, ta) = self.translate(a, Some(ty));
                let (sb, tb) = self.translate(b, Some(ty));
                let ca = coerce_smt_scalar(sa, ta, ty);
                let mut cb = coerce_smt_scalar(sb, tb, ty);
                if matches!(op, BinIntOp::Shl | BinIntOp::Shr) {
                    cb = format!("(bvand {cb} #x0000001f)");
                }
                let smt_op = match op {
                    BinIntOp::BitAnd => "bvand",
                    BinIntOp::BitOr => "bvor",
                    BinIntOp::BitXor => "bvxor",
                    BinIntOp::Shl => "bvshl",
                    BinIntOp::Shr => {
                        if ty == ScalarType::I32 {
                            "bvashr"
                        } else {
                            "bvlshr"
                        }
                    }
                };
                (format!("({smt_op} {ca} {cb})"), ty)
            }
            ActionExpr::Cmp(op, a, b) => {
                let ty = self
                    .infer_ty(a)
                    .or_else(|| self.infer_ty(b))
                    .unwrap_or(ScalarType::U32);
                let (sa, ta) = self.translate(a, Some(ty));
                let (sb, tb) = self.translate(b, Some(ty));
                let ca = coerce_smt_scalar(sa, ta, ty);
                let cb = coerce_smt_scalar(sb, tb, ty);
                let s = match ty {
                    ScalarType::F32 => match op {
                        RelOp::Eq => format!("(fp.eq {ca} {cb})"),
                        RelOp::Ne => format!("(not (fp.eq {ca} {cb}))"),
                        RelOp::Lt => format!("(fp.lt {ca} {cb})"),
                        RelOp::Le => format!("(fp.leq {ca} {cb})"),
                        RelOp::Gt => format!("(fp.gt {ca} {cb})"),
                        RelOp::Ge => format!("(fp.geq {ca} {cb})"),
                    },
                    ScalarType::I32 => match op {
                        RelOp::Eq => format!("(= {ca} {cb})"),
                        RelOp::Ne => format!("(not (= {ca} {cb}))"),
                        RelOp::Lt => format!("(bvslt {ca} {cb})"),
                        RelOp::Le => format!("(bvsle {ca} {cb})"),
                        RelOp::Gt => format!("(bvsgt {ca} {cb})"),
                        RelOp::Ge => format!("(bvsge {ca} {cb})"),
                    },
                    _ => match op {
                        RelOp::Eq => format!("(= {ca} {cb})"),
                        RelOp::Ne => format!("(not (= {ca} {cb}))"),
                        RelOp::Lt => format!("(bvult {ca} {cb})"),
                        RelOp::Le => format!("(bvule {ca} {cb})"),
                        RelOp::Gt => format!("(bvugt {ca} {cb})"),
                        RelOp::Ge => format!("(bvuge {ca} {cb})"),
                    },
                };
                (s, ScalarType::Bool)
            }
            ActionExpr::Neg(a) => {
                let ty = self.infer_ty(a).or(hint).unwrap_or(ScalarType::F32);
                let (sa, ta) = self.translate(a, Some(ty));
                let ca = coerce_smt_scalar(sa, ta, ty);
                if ty == ScalarType::F32 {
                    (format!("(fp.neg {ca})"), ScalarType::F32)
                } else {
                    (format!("(bvneg {ca})"), ty)
                }
            }
            ActionExpr::Abs(a) => {
                let ty = self.infer_ty(a).or(hint).unwrap_or(ScalarType::F32);
                let (sa, ta) = self.translate(a, Some(ty));
                let ca = coerce_smt_scalar(sa, ta, ty);
                if ty == ScalarType::F32 {
                    (format!("(fp.abs {ca})"), ScalarType::F32)
                } else if ty == ScalarType::U32 {
                    (ca, ScalarType::U32)
                } else {
                    (
                        format!("(ite (bvslt {ca} #x00000000) (bvneg {ca}) {ca})"),
                        ty,
                    )
                }
            }
            ActionExpr::Add(a, b)
            | ActionExpr::Sub(a, b)
            | ActionExpr::Mul(a, b)
            | ActionExpr::Div(a, b)
            | ActionExpr::Min(a, b)
            | ActionExpr::Max(a, b) => {
                let ty = self
                    .infer_ty(a)
                    .or_else(|| self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(ScalarType::U32);
                let (sa, ta) = self.translate(a, Some(ty));
                let (sb, tb) = self.translate(b, Some(ty));
                let ca = coerce_smt_scalar(sa, ta, ty);
                let cb = coerce_smt_scalar(sb, tb, ty);
                let s = if ty == ScalarType::F32 {
                    match expr {
                        ActionExpr::Add(..) => format!("(fp.add RNE {ca} {cb})"),
                        ActionExpr::Sub(..) => format!("(fp.sub RNE {ca} {cb})"),
                        ActionExpr::Mul(..) => format!("(fp.mul RNE {ca} {cb})"),
                        ActionExpr::Div(..) => format!("(fp.div RNE {ca} {cb})"),
                        ActionExpr::Min(..) => format!("(ite (fp.lt {ca} {cb}) {ca} {cb})"),
                        ActionExpr::Max(..) => format!("(ite (fp.gt {ca} {cb}) {ca} {cb})"),
                        _ => unreachable!(),
                    }
                } else if ty == ScalarType::I32 {
                    match expr {
                        ActionExpr::Add(..) => format!("(bvadd {ca} {cb})"),
                        ActionExpr::Sub(..) => format!("(bvsub {ca} {cb})"),
                        ActionExpr::Mul(..) => format!("(bvmul {ca} {cb})"),
                        ActionExpr::Div(..) => {
                            format!(
                                "(ite (= {cb} #x00000000) #x00000000 (ite (and (= {ca} #x80000000) (= {cb} #xffffffff)) #x80000000 (bvsdiv {ca} {cb})))"
                            )
                        }
                        ActionExpr::Min(..) => format!("(ite (bvslt {ca} {cb}) {ca} {cb})"),
                        ActionExpr::Max(..) => format!("(ite (bvsgt {ca} {cb}) {ca} {cb})"),
                        _ => unreachable!(),
                    }
                } else {
                    match expr {
                        ActionExpr::Add(..) => format!("(bvadd {ca} {cb})"),
                        ActionExpr::Sub(..) => format!("(bvsub {ca} {cb})"),
                        ActionExpr::Mul(..) => format!("(bvmul {ca} {cb})"),
                        ActionExpr::Div(..) => {
                            format!("(ite (= {cb} #x00000000) #x00000000 (bvudiv {ca} {cb}))")
                        }
                        ActionExpr::Min(..) => format!("(ite (bvult {ca} {cb}) {ca} {cb})"),
                        ActionExpr::Max(..) => format!("(ite (bvugt {ca} {cb}) {ca} {cb})"),
                        _ => unreachable!(),
                    }
                };
                (s, ty)
            }
            ActionExpr::Clamp(x, lo, hi) => {
                let ty = self.infer_ty(x).or(hint).unwrap_or(ScalarType::F32);
                let (sx, tx) = self.translate(x, Some(ty));
                let (slo, tlo) = self.translate(lo, Some(ty));
                let (shi, thi) = self.translate(hi, Some(ty));
                let cx = coerce_smt_scalar(sx, tx, ty);
                let clo = coerce_smt_scalar(slo, tlo, ty);
                let chi = coerce_smt_scalar(shi, thi, ty);
                let s = if ty == ScalarType::F32 {
                    let m = format!("(ite (fp.gt {cx} {clo}) {cx} {clo})");
                    format!("(ite (fp.lt {m} {chi}) {m} {chi})")
                } else if ty == ScalarType::I32 {
                    let m = format!("(ite (bvsgt {cx} {clo}) {cx} {clo})");
                    format!("(ite (bvslt {m} {chi}) {m} {chi})")
                } else {
                    let m = format!("(ite (bvugt {cx} {clo}) {cx} {clo})");
                    format!("(ite (bvult {m} {chi}) {m} {chi})")
                };
                (s, ty)
            }
        }
    }
}

pub(crate) fn range_pred_smt(
    term: &str,
    ty: ScalarType,
    range: Option<(f32, f32)>,
    int_range: Option<(i64, i64)>,
) -> Option<String> {
    match ty {
        ScalarType::F32 => {
            if let Some((lo, hi)) = range {
                Some(format!(
                    "(and (not (fp.isNaN {term})) (not (fp.isInfinite {term})) (fp.geq {term} {}) (fp.leq {term} {}))",
                    fp_hex(lo),
                    fp_hex(hi)
                ))
            } else {
                Some(format!(
                    "(and (not (fp.isNaN {term})) (not (fp.isInfinite {term})))"
                ))
            }
        }
        ScalarType::I32 => int_range.map(|(lo, hi)| {
            format!(
                "(and (bvsge {term} {}) (bvsle {term} {}))",
                bv_hex((lo.clamp(i32::MIN as i64, i32::MAX as i64) as i32) as u32),
                bv_hex((hi.clamp(i32::MIN as i64, i32::MAX as i64) as i32) as u32)
            )
        }),
        ScalarType::U32 => int_range.map(|(lo, hi)| {
            format!(
                "(and (bvuge {term} {}) (bvule {term} {}))",
                bv_hex(lo.clamp(0, u32::MAX as i64) as u32),
                bv_hex(hi.clamp(0, u32::MAX as i64) as u32)
            )
        }),
        _ => None,
    }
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

pub(crate) fn col_range_pred(col: &ColumnSpec, term: &str) -> Option<String> {
    let rp = range_pred_smt(term, col.ty, col.range, col.int_range);
    let dp = col.domain.as_ref().map(|d| domain_pred_smt(term, d));
    match (rp, dp) {
        (Some(r), Some(d)) => Some(format!("(and {r} {d})")),
        (Some(r), None) => Some(r),
        (None, Some(d)) => Some(d),
        (None, None) => None,
    }
}

fn prove_init_invariants_for_table(spec: &SpecModule, tbl: &TableSpec) -> Option<ActionObligationResult> {
    let invs: Vec<_> = spec
        .invariants
        .iter()
        .filter(|i| i.table == tbl.name)
        .collect();
    let state_range_clauses: Vec<(String, String)> = spec
        .states
        .iter()
        .filter_map(|st| {
            range_pred_smt(&format!("state_{}_new", st.name), st.ty, st.range, st.int_range)
                .map(|pred| (format!("init_range:state_{}", st.name), pred))
        })
        .collect();
    if invs.is_empty() && state_range_clauses.is_empty() {
        return None;
    }

    let mut select_sites = Vec::new();
    let mut inv_clauses: Vec<(String, String)> =
        Vec::with_capacity(state_range_clauses.len() + invs.len());
    inv_clauses.extend(state_range_clauses);
    for inv in &invs {
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &[], false, &mut select_sites);
        let (s, _) = ctx.translate(&inv.expr, Some(ScalarType::Bool));
        for (blbl, bexpr) in ctx.read_bounds {
            inv_clauses.push((format!("{blbl}@init_{}", inv.name), bexpr));
        }
        inv_clauses.push((format!("invariant:{}", inv.name), s));
    }

    let build_query = |negated_expr: &str| -> String {
        let mut q = String::new();
        let _ = writeln!(q, "(set-option :produce-models true)");
        let _ = writeln!(q, "(set-logic QF_ABVFP)");
        let _ = writeln!(
            q,
            "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
        );
        let _ = writeln!(q, "(declare-const capacity (_ BitVec 32))");
        let _ = writeln!(q, "(declare-const k (_ BitVec 32))");
        let _ = writeln!(q, "(assert (bvugt capacity #x00000000))");
        let _ = writeln!(q, "(assert (bvule capacity #x40000000))");
        let _ = writeln!(q, "(assert (bvult k capacity))");

        for col in tbl.columns.iter().filter(|c| c.ty.is_hot_32bit() || c.ty == ScalarType::Bool) {
            let _ = writeln!(
                q,
                "(declare-const col_{}_new (Array (_ BitVec 32) {}))",
                col.name,
                smt_sort(col.ty)
            );
        }
        for st in &spec.states {
            let _ = writeln!(
                q,
                "(define-fun state_{}_new () {} {})",
                st.name,
                smt_sort(st.ty),
                action_val_to_smt(st.init)
            );
        }
        for (cname, idx_s) in &select_sites {
            if let Some(col) = tbl.find_column(cname) {
                let sel = format!("(select col_{cname}_new {idx_s})");
                if let Some(rp) = col_range_pred(col, &sel) {
                    let _ = writeln!(q, "(assert {rp})");
                }
            }
        }
        let _ = writeln!(q, "(assert (not {negated_expr}))");
        let _ = writeln!(q, "(check-sat)");
        let _ = writeln!(q, "(get-value (capacity k))");
        q
    };

    let all_conj = if inv_clauses.len() == 1 {
        inv_clauses[0].1.clone()
    } else {
        format!(
            "(and {})",
            inv_clauses
                .iter()
                .map(|(_, e)| e.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        )
    };

    let outcome = run_smtlib2_query(&build_query(&all_conj));
    match outcome {
        SmtProofOutcome::UnsatProved { .. } => Some(ActionObligationResult {
            name: format!("init_invariants::{}", tbl.name),
            passed: true,
            violated_clause: None,
            outcome,
        }),
        SmtProofOutcome::SatCounterexample { .. } => {
            let mut blamed = None;
            let mut blamed_outcome = outcome;
            for (label, expr_s) in &inv_clauses {
                let sub = run_smtlib2_query(&build_query(expr_s));
                if matches!(sub, SmtProofOutcome::SatCounterexample { .. }) {
                    blamed = Some(label.clone());
                    blamed_outcome = sub;
                    break;
                }
            }
            Some(ActionObligationResult {
                name: format!("init_invariants::{}", tbl.name),
                passed: false,
                violated_clause: blamed,
                outcome: blamed_outcome,
            })
        }
        other => Some(ActionObligationResult {
            name: format!("init_invariants::{}", tbl.name),
            passed: false,
            violated_clause: None,
            outcome: other,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_action_pre_decls(
    q: &mut String,
    tbl: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    verify_tier: ActionVerifyTier,
    pre_select_sites: &[(String, String)],
    pre_invs: &[String],
    include_produce_models: bool,
) -> Vec<String> {
    if include_produce_models {
        let _ = writeln!(q, "(set-option :produce-models true)");
    }
    let _ = writeln!(q, "(set-logic QF_ABVFP)");
    let _ = writeln!(
        q,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );
    let _ = writeln!(q, "(declare-const capacity (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const k (_ BitVec 32))");
    let _ = writeln!(q, "(assert (bvugt capacity #x00000000))");
    let cap_upper = match verify_tier {
        ActionVerifyTier::Bounded(max_n) => bv_hex(max_n),
        _ => "#x40000000".to_string(),
    };
    let _ = writeln!(q, "(assert (bvule capacity {cap_upper}))");
    let _ = writeln!(q, "(assert (bvult k capacity))");

    let mut get_vals = vec!["capacity".to_string(), "k".to_string()];
    for p in params {
        let pname = format!("param_{}", p.name);
        let _ = writeln!(q, "(declare-const {pname} {})", smt_sort(p.ty));
        if let Some(rp) = range_pred_smt(&pname, p.ty, p.range, p.int_range) {
            let _ = writeln!(q, "(assert {rp})");
        }
        get_vals.push(pname);
    }
    for st in states {
        let oname = format!("state_{}_old", st.name);
        let _ = writeln!(q, "(declare-const {oname} {})", smt_sort(st.ty));
        if let Some(rp) = range_pred_smt(&oname, st.ty, st.range, st.int_range) {
            let _ = writeln!(q, "(assert {rp})");
        }
        get_vals.push(oname);
    }
    for col in tbl.columns.iter().filter(|c| c.ty.is_hot_32bit() || c.ty == ScalarType::Bool) {
        let _ = writeln!(
            q,
            "(declare-const col_{}_old (Array (_ BitVec 32) {}))",
            col.name,
            smt_sort(col.ty)
        );
        let sel_k = format!("(select col_{}_old k)", col.name);
        if let Some(rp) = col_range_pred(col, &sel_k) {
            let _ = writeln!(q, "(assert {rp})");
        }
    }
    for (cname, idx_s) in pre_select_sites {
        if let Some(col) = tbl.find_column(cname) {
            let sel = format!("(select col_{cname}_old {idx_s})");
            if let Some(rp) = col_range_pred(col, &sel) {
                let _ = writeln!(q, "(assert {rp})");
            }
        }
    }
    for pinv in pre_invs {
        let _ = writeln!(q, "(assert {pinv})");
    }
    get_vals
}

fn prove_single_action(
    spec: &SpecModule,
    act: &ActionSpec,
    locked_assumed: Option<&[String]>,
) -> ActionObligationResult {
    if let Some(allowed) = locked_assumed {
        if act.verify_tier != ActionVerifyTier::Proved && !allowed.iter().any(|a| a == &act.name) {
            return ActionObligationResult {
                name: format!("action::{}", act.name),
                passed: false,
                violated_clause: Some("lock_assumed".to_string()),
                outcome: SmtProofOutcome::SolverError {
                    solver: "erminea-lock".to_string(),
                    detail: format!(
                        "AssumedLockViolation: action `{}` uses `{:?}` which is not permitted by `--lock-assumed`",
                        act.name, act.verify_tier
                    ),
                },
            };
        }
    }
    if act.verify_tier == ActionVerifyTier::Assumed {
        return ActionObligationResult {
            name: format!("action::{}", act.name),
            passed: true,
            violated_clause: None,
            outcome: SmtProofOutcome::UnsatProved {
                solver: "assumed (frame-sealed + debug-assert)".to_string(),
            },
        };
    }
    let tbl = spec
        .find_table(&act.table)
        .expect("validated action table");
    let invs: Vec<_> = spec
        .invariants
        .iter()
        .filter(|i| i.table == tbl.name)
        .collect();

    let mut select_sites: Vec<(String, String)> = Vec::new();
    let mut pre_invs = Vec::with_capacity(invs.len());
    let mut pre_read_bounds: Vec<(String, String)> = Vec::new();
    for inv in &invs {
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &[], true, &mut select_sites);
        pre_invs.push(ctx.translate(&inv.expr, Some(ScalarType::Bool)).0);
        for (blbl, bexpr) in ctx.read_bounds {
            pre_read_bounds.push((format!("{blbl}@pre_inv_{}", inv.name), bexpr));
        }
    }

    let mut req_smts: Vec<String> = Vec::with_capacity(act.requires.len());
    let mut req_read_bounds: Vec<(String, String)> = Vec::new();
    for (ri, req) in act.requires.iter().enumerate() {
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &act.params, true, &mut select_sites);
        let rs = ctx.translate(req, Some(ScalarType::Bool)).0;
        let prior_req = match req_smts.len() {
            0 => None,
            1 => Some(req_smts[0].clone()),
            _ => Some(format!("(and {})", req_smts.join(" "))),
        };
        for (blbl, bexpr) in ctx.read_bounds {
            let gated = match &prior_req {
                Some(pr) => format!("(=> {pr} {bexpr})"),
                None => bexpr,
            };
            req_read_bounds.push((format!("{blbl}@requires#{ri}"), gated));
        }
        req_smts.push(rs);
    }
    let pre_select_sites = select_sites.clone();

    let mut col_mut_smts: Vec<(String, String, String)> = Vec::with_capacity(act.col_mutations.len());
    let mut post_checks: Vec<(String, String)> = Vec::new();

    for (mi, cm) in act.col_mutations.iter().enumerate() {
        let cs = tbl.find_column(&cm.col).expect("validated col");
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &act.params, true, &mut select_sites);
        let (idx_raw, idx_ty) = ctx.translate(&cm.idx, Some(ScalarType::U32));
        let idx_s = coerce_smt_scalar(idx_raw, idx_ty, ScalarType::U32);
        ctx.record_select(&cm.col, &idx_s);
        let (val_raw, val_ty) = ctx.translate(&cm.value, Some(cs.ty));
        let val_s = coerce_smt_scalar(val_raw, val_ty, cs.ty);
        for (blbl, bexpr) in ctx.read_bounds {
            post_checks.push((format!("{blbl}@set_col_{}_{mi}", cm.col), bexpr));
        }

        post_checks.push((
            format!("bounds:set_col_{}_{mi}", cm.col),
            format!("(bvult {idx_s} capacity)"),
        ));
        if let Some(rp) = range_pred_smt(&val_s, cs.ty, cs.range, cs.int_range) {
            post_checks.push((format!("range:col_{}", cm.col), rp));
        }
        if let Some(ref dom) = cs.domain {
            post_checks.push((format!("domain:col_{}", cm.col), domain_pred_smt(&val_s, dom)));
        }
        col_mut_smts.push((cm.col.clone(), idx_s, val_s));
    }

    let mut state_mut_smts: Vec<(String, String)> = Vec::with_capacity(act.state_mutations.len());
    for sm in &act.state_mutations {
        let st = spec
            .states
            .iter()
            .find(|s| s.name == sm.state_var)
            .expect("validated state");
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &act.params, true, &mut select_sites);
        let (val_raw, val_ty) = ctx.translate(&sm.value, Some(st.ty));
        let val_s = coerce_smt_scalar(val_raw, val_ty, st.ty);
        for (blbl, bexpr) in ctx.read_bounds {
            post_checks.push((format!("{blbl}@set_state_{}", st.name), bexpr));
        }
        if let Some(rp) = range_pred_smt(&val_s, st.ty, st.range, st.int_range) {
            post_checks.push((format!("range:state_{}", st.name), rp));
        }
        state_mut_smts.push((st.name.clone(), val_s));
    }

    for inv in &invs {
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &[], false, &mut select_sites);
        let (s, _) = ctx.translate(&inv.expr, Some(ScalarType::Bool));
        for (blbl, bexpr) in ctx.read_bounds {
            post_checks.push((format!("{blbl}@post_inv_{}", inv.name), bexpr));
        }
        post_checks.push((format!("invariant:{}", inv.name), s));
    }

    for (ei, ens) in act.ensures.iter().enumerate() {
        let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &act.params, false, &mut select_sites);
        let (s, _) = ctx.translate(ens, Some(ScalarType::Bool));
        for (blbl, bexpr) in ctx.read_bounds {
            post_checks.push((format!("{blbl}@ensures#{ei}"), bexpr));
        }
        post_checks.push((format!("ensures:#{ei}"), s));
    }

    if post_checks.is_empty() {
        post_checks.push(("trivial".to_string(), "true".to_string()));
    }

    let mut vac_q = String::new();
    let _ = emit_action_pre_decls(
        &mut vac_q,
        tbl,
        &spec.states,
        &act.params,
        act.verify_tier,
        &pre_select_sites,
        &pre_invs,
        false,
    );
    let pre_bound_checks: Vec<(String, String)> = pre_read_bounds
        .into_iter()
        .chain(req_read_bounds)
        .collect();
    if !pre_bound_checks.is_empty() {
        let build_pre_bound_q = |expr_s: &str| -> String {
            let mut q = String::new();
            let _ = writeln!(q, "(set-option :produce-models true)");
            q.push_str(&vac_q);
            let _ = writeln!(q, "(assert (not {expr_s}))");
            let _ = writeln!(q, "(check-sat)");
            let _ = writeln!(q, "(get-value (capacity k))");
            q
        };
        let all_pre = if pre_bound_checks.len() == 1 {
            pre_bound_checks[0].1.clone()
        } else {
            format!(
                "(and {})",
                pre_bound_checks
                    .iter()
                    .map(|(_, e)| e.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        };
        let pre_outcome = run_smtlib2_query(&build_pre_bound_q(&all_pre));
        if !matches!(pre_outcome, SmtProofOutcome::UnsatProved { .. }) {
            let mut blamed = None;
            let mut blamed_outcome = pre_outcome;
            for (lbl, expr_s) in &pre_bound_checks {
                let sub = run_smtlib2_query(&build_pre_bound_q(expr_s));
                if !matches!(sub, SmtProofOutcome::UnsatProved { .. }) {
                    blamed = Some(lbl.clone());
                    blamed_outcome = sub;
                    break;
                }
            }
            return ActionObligationResult {
                name: format!("action::{}", act.name),
                passed: false,
                violated_clause: blamed,
                outcome: blamed_outcome,
            };
        }
    }
    for r in &req_smts {
        let _ = writeln!(vac_q, "(assert {r})");
    }
    let _ = writeln!(vac_q, "(check-sat)");
    match check_smtlib2_satisfiable(&vac_q) {
        SmtProofOutcome::SatCounterexample { .. } => {}
        SmtProofOutcome::UnsatProved { .. } => {
            return ActionObligationResult {
                name: format!("action::{}", act.name),
                passed: false,
                violated_clause: Some("vacuous_precondition".to_string()),
                outcome: SmtProofOutcome::SolverError {
                    solver: "erminea-vacuity".to_string(),
                    detail: "VACUOUS_PRECONDITION: invariants + requires are unsatisfiable"
                        .to_string(),
                },
            };
        }
        other @ (SmtProofOutcome::SolverUnavailable
        | SmtProofOutcome::SolverError { .. }) => {
            return ActionObligationResult {
                name: format!("action::{}", act.name),
                passed: false,
                violated_clause: Some("vacuity_check_failed".to_string()),
                outcome: other,
            };
        }
    }

    let build_query = |target_post_expr: &str| -> String {
        let mut q = String::new();
        let mut get_vals = emit_action_pre_decls(
            &mut q,
            tbl,
            &spec.states,
            &act.params,
            act.verify_tier,
            &[],
            &[],
            true,
        );

        // Define post-state columns and state registers BEFORE asserting post-index select ranges
        for col in tbl.columns.iter().filter(|c| c.ty.is_hot_32bit() || c.ty == ScalarType::Bool) {
            let mut expr_arr = format!("col_{}_old", col.name);
            for (mcol, idx_s, val_s) in &col_mut_smts {
                if mcol == &col.name {
                    expr_arr = format!("(store {expr_arr} {idx_s} {val_s})");
                }
            }
            let _ = writeln!(
                q,
                "(define-fun col_{}_new () (Array (_ BitVec 32) {}) {expr_arr})",
                col.name,
                smt_sort(col.ty)
            );
        }

        for st in &spec.states {
            let mut expr_st = format!("state_{}_old", st.name);
            for (mname, val_s) in &state_mut_smts {
                if mname == &st.name {
                    expr_st = val_s.clone();
                }
            }
            let nname = format!("state_{}_new", st.name);
            let _ = writeln!(
                q,
                "(define-fun {nname} () {} {expr_st})",
                smt_sort(st.ty)
            );
            get_vals.push(nname);
        }

        for (cname, idx_s) in &select_sites {
            if let Some(col) = tbl.find_column(cname) {
                let sel = format!("(select col_{cname}_old {idx_s})");
                if let Some(rp) = col_range_pred(col, &sel) {
                    let _ = writeln!(q, "(assert {rp})");
                }
                get_vals.push(sel);
            }
        }

        for pinv in &pre_invs {
            let _ = writeln!(q, "(assert {pinv})");
        }
        for r in &req_smts {
            let _ = writeln!(q, "(assert {r})");
        }

        let _ = writeln!(q, "(assert (not {target_post_expr}))");
        let _ = writeln!(q, "(check-sat)");
        let _ = writeln!(q, "(get-value ({}))", get_vals.join(" "));
        q
    };

    let all_conj = if post_checks.len() == 1 {
        post_checks[0].1.clone()
    } else {
        format!(
            "(and {})",
            post_checks
                .iter()
                .map(|(_, e)| e.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        )
    };

    let outcome = run_smtlib2_query(&build_query(&all_conj));
    match outcome {
        SmtProofOutcome::UnsatProved { .. } => ActionObligationResult {
            name: format!("action::{}", act.name),
            passed: true,
            violated_clause: None,
            outcome,
        },
        SmtProofOutcome::SatCounterexample { .. } => {
            let mut blamed = None;
            let mut blamed_outcome = outcome;
            for (label, expr_s) in &post_checks {
                let sub = run_smtlib2_query(&build_query(expr_s));
                if matches!(sub, SmtProofOutcome::SatCounterexample { .. }) {
                    blamed = Some(label.clone());
                    blamed_outcome = sub;
                    break;
                }
            }
            ActionObligationResult {
                name: format!("action::{}", act.name),
                passed: false,
                violated_clause: blamed,
                outcome: blamed_outcome,
            }
        }
        other => ActionObligationResult {
            name: format!("action::{}", act.name),
            passed: false,
            violated_clause: None,
            outcome: other,
        },
    }
}

/// Proves all `(state ...)`, `(invariant ...)`, and `(action ...)` obligations in `spec`
/// across unbounded 32-bit capacities via `Bitwuzla` `QF_ABVFP`.
pub fn prove_spec_actions_smt(spec: &SpecModule) -> ActionSmtReport {
    prove_spec_actions_smt_with_lock(spec, None)
}

pub fn prove_spec_actions_smt_with_lock(
    spec: &SpecModule,
    locked_assumed: Option<&[String]>,
) -> ActionSmtReport {
    let mut obligations = Vec::new();
    let mut all_proved = true;

    if spec.tables.is_empty() {
        let state_range_checks: Vec<(String, String)> = spec
            .states
            .iter()
            .filter_map(|st| {
                range_pred_smt(&action_val_to_smt(st.init), st.ty, st.range, st.int_range)
                    .map(|pred| (format!("init_range:state_{}", st.name), pred))
            })
            .collect();
        if !state_range_checks.is_empty() {
            let fp_def =
                "(set-logic QF_BVFP)\n(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))\n";
            let all_sr = if state_range_checks.len() == 1 {
                state_range_checks[0].1.clone()
            } else {
                format!(
                    "(and {})",
                    state_range_checks
                        .iter()
                        .map(|(_, e)| e.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                )
            };
            let rq = format!("{fp_def}(assert (not {all_sr}))\n(check-sat)\n");
            let sr_outcome = check_smtlib2_satisfiable(&rq);
            if !matches!(sr_outcome, SmtProofOutcome::UnsatProved { .. }) {
                let mut blamed = None;
                let mut blamed_outcome = sr_outcome;
                for (lbl, expr_s) in &state_range_checks {
                    let sub = check_smtlib2_satisfiable(&format!(
                        "{fp_def}(assert (not {expr_s}))\n(check-sat)\n"
                    ));
                    if !matches!(sub, SmtProofOutcome::UnsatProved { .. }) {
                        blamed = Some(lbl.clone());
                        blamed_outcome = sub;
                        break;
                    }
                }
                all_proved = false;
                obligations.push(ActionObligationResult {
                    name: "init_state_ranges".to_string(),
                    passed: false,
                    violated_clause: blamed,
                    outcome: blamed_outcome,
                });
            } else {
                obligations.push(ActionObligationResult {
                    name: "init_state_ranges".to_string(),
                    passed: true,
                    violated_clause: None,
                    outcome: sr_outcome,
                });
            }
        }
    }

    for tbl in &spec.tables {
        if let Some(res) = prove_init_invariants_for_table(spec, tbl) {
            if !res.passed {
                all_proved = false;
            }
            obligations.push(res);
        }
    }

    for act in &spec.discrete_actions {
        let res = prove_single_action(spec, act, locked_assumed);
        if !res.passed {
            all_proved = false;
        }
        obligations.push(res);
    }

    ActionSmtReport {
        all_proved,
        state_count: spec.states.len(),
        invariant_count: spec.invariants.len(),
        action_count: spec.discrete_actions.len(),
        obligations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_spec::parse_spec_sexp;

    #[test]
    fn proves_valid_gui_select_pin_and_delete_actions_for_all_capacities() {
        let src = r#"
        (spec gui_cards
          (table Boxes (key id u32) (capacity 4096)
            (col style_flags u32 (range 0 15))
            (col min_w f32 (range 24.0 120.0))
            (col computed_w f32 (range 0.0 640.0)))

          (state has_selection u32 (init 0) (range 0 1))
          (state selected_id u32 (init 0))

          (invariant active_selection_always_visible (table Boxes)
            (=> (= has_selection 1)
                (and (< selected_id capacity)
                     (= (& (at style_flags selected_id) 0x01) 1))))

          (action select_box (table Boxes)
            (params (target u32))
            (requires (and (< target capacity)
                           (= (& (at style_flags target) 0x01) 1)))
            (set_state has_selection 1)
            (set_state selected_id target)
            (ensures (and (= has_selection 1)
                          (= selected_id target)
                          (= (at style_flags k) (old (at style_flags k))))))

          (action toggle_pin (table Boxes)
            (params (target u32))
            (requires (and (< target capacity)
                           (= (& (at style_flags target) 0x01) 1)))
            (set_col style_flags target (^ (at style_flags target) 0x02))
            (ensures (and (= (& (at style_flags target) 0x05) (& (old (at style_flags target)) 0x05))
                          (!= (& (at style_flags target) 0x02) (& (old (at style_flags target)) 0x02))
                          (=> (!= k target) (= (at style_flags k) (old (at style_flags k)))))))

          (action delete_box (table Boxes)
            (params (target u32))
            (requires (and (< target capacity)
                           (= (& (at style_flags target) 0x01) 1)
                           (= (& (at style_flags target) 0x02) 0)))
            (set_col style_flags target (& (at style_flags target) 0x0E))
            (set_col computed_w target 0.0)
            (set_state has_selection (if (and (= has_selection 1) (= selected_id target)) 0 has_selection))
            (ensures (and (= (& (at style_flags target) 0x01) 0)
                          (=> (!= k target)
                              (and (= (at style_flags k) (old (at style_flags k)))
                                   (= (at computed_w k) (old (at computed_w k)))))))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse gui_cards");
        let rep = prove_spec_actions_smt(&spec);
        assert!(rep.all_proved, "expected all UNSAT proved, got: {rep:?}");
        assert_eq!(rep.obligations.len(), 4); // init + 3 actions
    }

    #[test]
    fn bitwuzla_catches_stale_selection_bug_when_deleting_selected_card() {
        let buggy_src = r#"
        (spec buggy_gui_cards
          (table Boxes (key id u32) (capacity 4096)
            (col style_flags u32 (range 0 15)))

          (state has_selection u32 (init 0) (range 0 1))
          (state selected_id u32 (init 0))

          (invariant active_selection_always_visible (table Boxes)
            (=> (= has_selection 1)
                (and (< selected_id capacity)
                     (= (& (at style_flags selected_id) 0x01) 1))))

          ;; BUG: deletes `target` without clearing `has_selection` when `selected_id == target`!
          (action buggy_delete (table Boxes)
            (params (target u32))
            (requires (and (< target capacity)
                           (= (& (at style_flags target) 0x01) 1)))
            (set_col style_flags target (& (at style_flags target) 0x0E))
            (ensures (= (& (at style_flags target) 0x01) 0))))
        "#;
        let spec = parse_spec_sexp(buggy_src).expect("parse buggy_gui_cards");
        let rep = prove_spec_actions_smt(&spec);
        assert!(!rep.all_proved, "expected SAT counterexample for stale selection bug");
        let del_ob = rep
            .obligations
            .iter()
            .find(|o| o.name == "action::buggy_delete")
            .unwrap();
        assert!(!del_ob.passed);
        assert_eq!(
            del_ob.violated_clause.as_deref(),
            Some("invariant:active_selection_always_visible")
        );
    }

    #[test]
    fn enforces_guarded_action_read_bounds_and_rejects_out_of_range_state_init() {
        let unguarded_src = r#"
        (spec unguarded_read_demo
          (table T (key id u32) (capacity 16) (col vals u32))
          (action bad_read (table T)
            (params (idx u32))
            (requires (> (at vals (+ idx 1)) 0))
            (set_col vals 0 1)))
        "#;
        let bad = parse_spec_sexp(unguarded_src).expect("parse unguarded read");
        assert!(!prove_spec_actions_smt(&bad).all_proved, "unguarded OOB read must fail");

        let guarded_src = r#"
        (spec guarded_read_demo
          (table T (key id u32) (capacity 16) (col vals u32))
          (action ok_read (table T)
            (params (idx u32))
            (requires (and (< idx 15) (< 15 capacity) (> (at vals (+ idx 1)) 0)))
            (set_col vals 0 1)))
        "#;
        let ok = parse_spec_sexp(guarded_src).expect("parse guarded read");
        let rep = prove_spec_actions_smt(&ok);
        assert!(rep.all_proved, "guarded read must prove: {rep:?}");

        let bad_init = r#"
        (spec bad_state_init
          (table T (key id u32) (capacity 16) (col vals u32))
          (state mode u32 (init 99) (range 0 3)))
        "#;
        assert!(
            parse_spec_sexp(bad_init).is_err(),
            "out-of-range state init must be rejected"
        );
    }

    #[test]
    fn bool_column_action_and_invariant_prove_in_smt() {
        let src = r#"
        (spec bool_col_demo
          (table T (key id u32) (capacity 8)
            (col flag bool))
          (state armed u32 (init 0) (range 0 1))
          (state target_id u32 (init 0))
          (invariant armed_implies_flag (table T)
            (=> (= armed 1)
                (and (< target_id capacity)
                     (at flag target_id))))
          (action arm_row (table T)
            (params (idx u32))
            (requires (< idx capacity))
            (set_col flag idx true)
            (set_state armed 1)
            (set_state target_id idx)
            (ensures (and (at flag idx) (= armed 1))))
          (action disarm_row (table T)
            (params (idx u32))
            (requires (< idx capacity))
            (set_col flag idx false)
            (set_state armed (if (= target_id idx) 0 armed))
            (ensures (not (at flag idx)))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse bool col spec");
        let rep = prove_spec_actions_smt(&spec);
        assert!(rep.all_proved, "bool column action/invariant should prove: {rep:?}");
    }
}
