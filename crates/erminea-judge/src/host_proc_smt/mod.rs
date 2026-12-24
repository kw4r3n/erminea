//! Bitwuzla `QF_ABV` / `QF_ABVFP` symbolic verifier for bounded imperative host procedures `(proc ...)`.
//!
//! Proves on all reachable control-flow paths (with early-return path narrowing, compositional
//! intra-module `proc` calls, and inductive or bounded-unrolled `for` loops):
//! 1. Table column bounds (`idx < table_cap`) on every `col[idx]` and `(set_col col idx val)`
//! 2. Foreign-key relational integrity (`val < FT.cap` on writes to `(fk FT)` columns, and
//!    `idx < FT.cap` on every `FT.field[idx]` / `(set_fk FT field idx val)`)
//! 3. Typed slice & mutable slice bounds (`idx < len_param`) on `buf[idx]`, `set_slice`,
//!    `copy_slice` (`off <= len && n <= len - off` on src & dst), and `fill_slice`
//! 4. Scalar `(out <ty>)` definite assignment on every return path & read-after-init verification
//! 5. Zero-branch byte-slice unaligned LE/BE reader & writer bounds (`pos <= UINT32_MAX - W && pos + W <= len`)
//!    with exact byte-level `(store ...)` / `(concat ...)` modeling for round-trip codec verification
//! 6. Unsigned subtraction non-underflow (`lhs >= rhs`), division/modulo non-zero, and shift `< width`
//! 7. Compositional callee `requires`, loop `max_iters` & `(invariant ...)`, exhaustive return, and `(ensures ...)`.

mod probe;
pub(crate) use probe::{build_law_probe_vc, build_proc_probe_vc};

use crate::host_proto_smt::HostObligationResult;
use crate::smt_util::{flatten_model, smt_and, smt_f32_lit, smt_f64_lit, smt_not, smt_or2};
use crate::{check_smtlib2_satisfiable, run_smtlib2_query, SmtProofOutcome};
use erminea_spec::ast::ColDomain;
use erminea_spec::host_proc::{
    CallAssignKind, HostLawDef, HostProcDef, ProcBinOp, ProcCallArg, ProcExpr, ProcLogicOp,
    ProcParamTy, ProcRetTy, ProcStmt, ProcValTy,
};
use erminea_spec::host_proto::{
    HostFieldDef, HostFieldTy, HostScalarTy, HostSpecModule, HostTableDef,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Instant;

pub(super) fn smt_sort(ty: HostScalarTy) -> &'static str {
    match ty {
        HostScalarTy::U8 => "(_ BitVec 8)",
        HostScalarTy::U16 | HostScalarTy::I16 => "(_ BitVec 16)",
        HostScalarTy::U32 | HostScalarTy::I32 => "(_ BitVec 32)",
        HostScalarTy::U64 | HostScalarTy::I64 => "(_ BitVec 64)",
        HostScalarTy::F32 => "Float32",
        HostScalarTy::F64 => "Float64",
    }
}

fn smt_val_sort(ty: ProcValTy) -> &'static str {
    match ty {
        ProcValTy::Bool => "Bool",
        ProcValTy::Scalar(s) => smt_sort(s),
    }
}

fn smt_int_lit(iv: i128, ty: HostScalarTy) -> String {
    match ty {
        HostScalarTy::U8 => format!("#x{:02x}", (iv as i64 as u8)),
        HostScalarTy::U16 | HostScalarTy::I16 => format!("#x{:04x}", (iv as i64 as u16)),
        HostScalarTy::U32 | HostScalarTy::I32 => format!("#x{:08x}", (iv as i64 as u32)),
        HostScalarTy::U64 | HostScalarTy::I64 => format!("#x{:016x}", (iv as i64 as u64)),
        HostScalarTy::F32 => smt_f32_lit(iv as f32),
        HostScalarTy::F64 => smt_f64_lit(iv as f64),
    }
}

pub(super) fn smt_field_range_pred(val_s: &str, ty: HostScalarTy, fd: &HostFieldDef) -> Option<String> {
    if ty == HostScalarTy::F32 {
        let (lo, hi) = fd.f32_range()?;
        let lo_s = smt_f32_lit(lo);
        let hi_s = smt_f32_lit(hi);
        return Some(format!(
            "(and (not (fp.isNaN {val_s})) (fp.geq {val_s} {lo_s}) (fp.leq {val_s} {hi_s}))"
        ));
    }
    if ty == HostScalarTy::F64 {
        let (lo, hi) = fd.f64_range()?;
        let lo_s = smt_f64_lit(lo);
        let hi_s = smt_f64_lit(hi);
        return Some(format!(
            "(and (not (fp.isNaN {val_s})) (fp.geq {val_s} {lo_s}) (fp.leq {val_s} {hi_s}))"
        ));
    }
    let (lo, hi) = fd.int_range?;
    let (ty_min, ty_max): (i128, i128) = match ty {
        HostScalarTy::U8 => (0, u8::MAX as i128),
        HostScalarTy::U16 => (0, u16::MAX as i128),
        HostScalarTy::I16 => (i16::MIN as i128, i16::MAX as i128),
        HostScalarTy::U32 => (0, u32::MAX as i128),
        HostScalarTy::I32 => (i32::MIN as i128, i32::MAX as i128),
        HostScalarTy::U64 => (0, u64::MAX as i128),
        HostScalarTy::I64 => (i64::MIN as i128, i64::MAX as i128),
        HostScalarTy::F32 | HostScalarTy::F64 => unreachable!(),
    };
    let ge_op = if ty.is_signed_int() { "bvsge" } else { "bvuge" };
    let le_op = if ty.is_signed_int() { "bvsle" } else { "bvule" };
    let lo_c = (lo > ty_min).then(|| format!("({ge_op} {val_s} {})", smt_int_lit(lo, ty)));
    let hi_c = (hi < ty_max).then(|| format!("({le_op} {val_s} {})", smt_int_lit(hi, ty)));
    match (lo_c, hi_c) {
        (Some(a), Some(b)) => Some(format!("(and {a} {b})")),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

pub(super) fn smt_domain_pred(val_s: &str, ty: HostScalarTy, domain: &ColDomain) -> Option<String> {
    if ty.is_float() {
        return None;
    }
    let bits = ty.bit_width();
    match domain {
        ColDomain::Enum { variants, .. } => {
            if (variants.len() as u128) >= (1u128 << bits) {
                None
            } else {
                let count_lit = smt_int_lit(variants.len() as i128, ty);
                Some(format!("(bvult {val_s} {count_lit})"))
            }
        }
        ColDomain::Bitflags { all_mask, .. } => {
            let width_mask: u64 = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let invalid_mask = (!*all_mask) & width_mask;
            if invalid_mask == 0 {
                None
            } else {
                let inv_lit = smt_int_lit(invalid_mask as i128, ty);
                let zero = smt_int_lit(0, ty);
                Some(format!("(= (bvand {val_s} {inv_lit}) {zero})"))
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct SymState {
    pub(super) pc: String,
    pub(super) vars: BTreeMap<String, (String, ProcValTy)>,
    outs: BTreeMap<String, (String, ProcValTy, String)>, // name -> (val_sym, ty, init_bool_sym)
    cols: BTreeMap<String, (String, HostScalarTy)>,
    fks: BTreeMap<(String, String), (String, HostScalarTy)>,
    slices: BTreeMap<String, (String, HostScalarTy)>,
}

pub(super) struct LoopFrame {
    keep_vars: BTreeSet<String>,
    breaks: Vec<SymState>,
    continues: Vec<SymState>,
}

pub(super) struct InlineCallFrame {
    returns: Vec<(SymState, Option<String>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ProbeTargetKey {
    Col(String, HostScalarTy),
    Fk(String, String, HostScalarTy),
    Slice(String, HostScalarTy),
}

impl ProbeTargetKey {
    pub(super) fn elem_ty(&self) -> HostScalarTy {
        match self {
            Self::Col(_, t) | Self::Fk(_, _, t) | Self::Slice(_, t) => *t,
        }
    }

    fn sort_key(&self) -> (u8, &str, &str) {
        match self {
            Self::Col(c, _) => (0, c.as_str(), ""),
            Self::Fk(t, f, _) => (1, t.as_str(), f.as_str()),
            Self::Slice(s, _) => (2, s.as_str(), ""),
        }
    }
}

impl Ord for ProbeTargetKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for ProbeTargetKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub(super) enum ProbeWriteSite {
    Point {
        pc: String,
        target: ProbeTargetKey,
        idx: String,
    },
    Range {
        pc: String,
        target: ProbeTargetKey,
        off: String,
        len: String,
    },
}

#[derive(Debug, Clone)]
pub(super) enum SliceRangeKind {
    Fill { val_sym: String },
    Copy { src_arr: String, src_off: String },
}

#[derive(Debug, Clone)]
pub(super) struct SliceRangeDef {
    prev_arr: String,
    dst_off: String,
    len_sym: String,
    kind: SliceRangeKind,
}

pub(super) struct VcBuilder<'a> {
    pub(super) spec: &'a HostSpecModule,
    pub(super) proc_def: Option<&'a HostProcDef>,
    pub(super) decls: String,
    pub(super) seq: usize,
    pub(super) uses_fp: bool,
    obligations: Vec<(String, String)>,
    pub(super) probe_return_paths: Option<Vec<(String, String)>>,
    pub(super) probe_writes: Option<Vec<ProbeWriteSite>>,
    pub(super) law_assert_pcs: Option<Vec<String>>,
    pub(super) inductive_loop_depth: usize,
    pub(super) assume_finite_pure_float_ret: bool,
    pub(super) pure_call_log: Vec<(String, Vec<String>, String)>,
    pub(super) arr_bases: BTreeMap<String, BTreeSet<String>>,
    pub(super) slice_range_defs: BTreeMap<String, SliceRangeDef>,
    pub(super) slice_range_deps: BTreeMap<String, Vec<String>>,
    pub(super) instantiated_slice_reads: BTreeSet<(String, String)>,
    pub(super) trusted_fk_bases: BTreeSet<String>,
    pub(super) trusted_domain_bases: BTreeSet<String>,
    pub(super) trusted_range_bases: BTreeSet<String>,
    pub(super) loop_stack: Vec<LoopFrame>,
    pub(super) law_unroll_k: Option<u32>,
    pub(super) inline_stack: Vec<InlineCallFrame>,
    pub(super) proc_entry_st: Option<SymState>,
    pub(super) eval_old_state: Option<SymState>,
}

impl<'a> VcBuilder<'a> {
    pub(super) fn target_table(&self) -> &'a HostTableDef {
        self.spec
            .single_owner
            .as_ref()
            .and_then(|so| self.spec.find_table(&so.target_table))
            .unwrap_or(&self.spec.table)
    }

    fn fresh_id(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("_{prefix}_{}", self.seq)
    }

    pub(super) fn bind_def(&mut self, prefix: &str, sort: &str, expr: &str) -> String {
        let nm = self.fresh_id(prefix);
        let _ = writeln!(self.decls, "(define-fun {nm} () {sort} {expr})");
        nm
    }

    pub(super) fn declare_sym_scalar(&mut self, prefix: &str, ty: HostScalarTy) -> String {
        if ty.is_float() {
            self.uses_fp = true;
        }
        let nm = self.fresh_id(prefix);
        let sort = smt_sort(ty);
        let _ = writeln!(self.decls, "(declare-const {nm} {sort})");
        nm
    }

    pub(super) fn declare_sym_val(&mut self, prefix: &str, ty: ProcValTy) -> String {
        if ty.is_float() {
            self.uses_fp = true;
        }
        let nm = self.fresh_id(prefix);
        let sort = smt_val_sort(ty);
        let _ = writeln!(self.decls, "(declare-const {nm} {sort})");
        nm
    }

    pub(super) fn declare_sym_array(&mut self, prefix: &str, elem_ty: HostScalarTy) -> String {
        if elem_ty.is_float() {
            self.uses_fp = true;
        }
        let nm = self.fresh_id(prefix);
        let sort = smt_sort(elem_ty);
        let _ = writeln!(
            self.decls,
            "(declare-const {nm} (Array (_ BitVec 32) {sort}))"
        );
        nm
    }

    fn record_probe_write(&mut self, site: ProbeWriteSite) {
        if self.inductive_loop_depth != 0 {
            return;
        }
        if let Some(ref mut ws) = self.probe_writes {
            ws.push(site);
        }
    }

    fn record_violation(&mut self, pc: &str, label: impl Into<String>, bad_cond: &str) {
        if pc == "false" || bad_cond == "false" {
            return;
        }
        let term = smt_and(pc, bad_cond);
        let sym = self.bind_def("viol", "Bool", &term);
        self.obligations.push((label.into(), sym));
    }

    fn check_all_outs_initialized_on_return(&mut self, pc: &str, st: &SymState) {
        for (onm, (_, _, init_sym)) in &st.outs {
            self.record_violation(
                pc,
                format!("out_uninitialized_on_return:{onm}"),
                &smt_not(init_sym),
            );
        }
    }

    fn find_callee(&self, name: &str) -> &'a HostProcDef {
        self.spec
            .single_owner
            .as_ref()
            .unwrap()
            .procs
            .iter()
            .find(|p| p.name == name)
            .expect("validated callee must exist in single_owner.procs")
    }

    fn register_pure_call_congruence(
        &mut self,
        callee: &str,
        callee_def: &HostProcDef,
        entry_st: &SymState,
        ret_sym: &str,
    ) {
        if !callee_def.is_pure_readonly() {
            return;
        }
        let mut arg_syms = Vec::with_capacity(
            callee_def.params.len() + callee_def.reads.len() + callee_def.fk_reads.len(),
        );
        for cp in &callee_def.params {
            match cp.ty {
                ProcParamTy::Scalar(_) => {
                    if let Some((s, _)) = entry_st.vars.get(&cp.name) {
                        arg_syms.push(s.clone());
                    }
                }
                ProcParamTy::Slice { .. } => {
                    if let Some((s, _)) = entry_st.slices.get(&cp.name) {
                        arg_syms.push(s.clone());
                    }
                }
                _ => {}
            }
        }
        for col in &callee_def.reads {
            if let Some((s, _)) = entry_st.cols.get(col) {
                arg_syms.push(s.clone());
            }
        }
        for fk in &callee_def.fk_reads {
            if let Some((s, _)) = entry_st.fks.get(fk) {
                arg_syms.push(s.clone());
            }
        }
        for (prev_callee, prev_args, prev_ret) in &self.pure_call_log {
            if prev_callee == callee && prev_args.len() == arg_syms.len() {
                let eq_args = if arg_syms.is_empty() {
                    "true".to_string()
                } else {
                    let parts: Vec<String> = arg_syms
                        .iter()
                        .zip(prev_args.iter())
                        .map(|(a, b)| format!("(= {a} {b})"))
                        .collect();
                    if parts.len() == 1 {
                        parts[0].clone()
                    } else {
                        format!("(and {})", parts.join(" "))
                    }
                };
                if eq_args == "true" {
                    let _ = writeln!(self.decls, "(assert (= {ret_sym} {prev_ret}))");
                } else {
                    let _ = writeln!(
                        self.decls,
                        "(assert (=> {eq_args} (= {ret_sym} {prev_ret})))"
                    );
                }
            }
        }
        self.pure_call_log
            .push((callee.to_string(), arg_syms, ret_sym.to_string()));
    }

    fn build_call_entry_state(
        &mut self,
        callee: &str,
        callee_def: &HostProcDef,
        args: &[ProcCallArg],
        st: &SymState,
        active_pc: &str,
    ) -> SymState {
        let mut entry_st = SymState {
            pc: "true".to_string(),
            vars: BTreeMap::new(),
            outs: BTreeMap::new(),
            cols: st.cols.clone(),
            fks: st.fks.clone(),
            slices: BTreeMap::new(),
        };
        entry_st.vars.insert(
            "table_cap".to_string(),
            ("sym_table_cap".to_string(), ProcValTy::Scalar(HostScalarTy::U32)),
        );
        for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
            match (&cp.ty, arg) {
                (ProcParamTy::Scalar(pty), ProcCallArg::Expr(e)) => {
                    let v = self.eval_expr(e, st, active_pc);
                    if pty.is_float() {
                        self.record_violation(
                            active_pc,
                            format!("{}_arg_finite:{callee}:{}", pty.as_str(), cp.name),
                            &format!("(or (fp.isNaN {v}) (fp.isInfinite {v}))"),
                        );
                    }
                    entry_st.vars.insert(cp.name.clone(), (v, *pty));
                }
                (ProcParamTy::OutScalar(_), ProcCallArg::OutTarget { .. }) => {}
                (_, ProcCallArg::SliceVar { param_name, .. }) => {
                    entry_st
                        .slices
                        .insert(cp.name.clone(), st.slices[param_name].clone());
                }
                _ => unreachable!(),
            }
        }
        for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
            if let (
                ProcParamTy::Slice {
                    len_param: callee_len_p,
                    ..
                }
                | ProcParamTy::MutSlice {
                    len_param: callee_len_p,
                    ..
                },
                ProcCallArg::SliceVar {
                    len_param: caller_len_p,
                    ..
                },
            ) = (&cp.ty, arg)
            {
                let caller_len_s = &st.vars[caller_len_p].0;
                let callee_len_s = &entry_st.vars[callee_len_p].0;
                self.record_violation(
                    active_pc,
                    format!("slice_len_bound:{callee}:{}", cp.name),
                    &format!("(not (bvule {callee_len_s} {caller_len_s}))"),
                );
            }
        }
        entry_st
    }

    fn propagate_slice_deps(&mut self, old_arr: &str, new_arr: &str) {
        if let Some(deps) = self.slice_range_deps.get(old_arr).cloned() {
            self.slice_range_deps.insert(new_arr.to_string(), deps);
        }
    }

    fn instantiate_slice_read(&mut self, arr_sym: &str, idx_expr: &str) {
        let Some(roots) = self.slice_range_deps.get(arr_sym).cloned() else {
            return;
        };
        for ha in roots {
            if !self
                .instantiated_slice_reads
                .insert((ha.clone(), idx_expr.to_string()))
            {
                continue;
            }
            let def = self.slice_range_defs[&ha].clone();
            let rel = format!("(bvsub {idx_expr} {})", def.dst_off);
            let in_rng = format!(
                "(and (bvuge {idx_expr} {}) (bvult {rel} {}))",
                def.dst_off, def.len_sym
            );
            match def.kind {
                SliceRangeKind::Fill { val_sym } => {
                    let _ = writeln!(
                        self.decls,
                        "(assert (= (select {ha} {idx_expr}) (ite {in_rng} {val_sym} (select {} {idx_expr}))))",
                        def.prev_arr
                    );
                    self.instantiate_slice_read(&def.prev_arr, idx_expr);
                }
                SliceRangeKind::Copy { src_arr, src_off } => {
                    let src_idx = format!("(bvadd {src_off} {rel})");
                    let _ = writeln!(
                        self.decls,
                        "(assert (= (select {ha} {idx_expr}) (ite {in_rng} (select {src_arr} {src_idx}) (select {} {idx_expr}))))",
                        def.prev_arr
                    );
                    self.instantiate_slice_read(&def.prev_arr, idx_expr);
                    self.instantiate_slice_read(&src_arr, &src_idx);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_bounded_slice(
        &mut self,
        st: &mut SymState,
        dst_param: &str,
        elem_ty: HostScalarTy,
        d_off: &str,
        len_expr: &ProcExpr,
        len_sym: &str,
        range_kind: SliceRangeKind,
        def_tag: &str,
        havoc_tag: &str,
        mut rhs_at: impl FnMut(u32) -> String,
    ) {
        if let ProcExpr::IntLit(n, _) = len_expr {
            if *n >= 0 && *n <= 16 {
                let (prev_d_arr, _) = st.slices[dst_param].clone();
                let mut d_arr = prev_d_arr.clone();
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(elem_ty));
                for k in 0..(*n as u32) {
                    let d_idx = if k == 0 {
                        d_off.to_string()
                    } else {
                        format!("(bvadd {d_off} #x{k:08x})")
                    };
                    if let SliceRangeKind::Copy {
                        ref src_arr,
                        ref src_off,
                    } = range_kind
                    {
                        let s_idx = if k == 0 {
                            src_off.clone()
                        } else {
                            format!("(bvadd {src_off} #x{k:08x})")
                        };
                        self.instantiate_slice_read(src_arr, &s_idx);
                    }
                    let rhs = rhs_at(k);
                    d_arr =
                        self.bind_def(def_tag, &sort, &format!("(store {d_arr} {d_idx} {rhs})"));
                }
                self.propagate_slice_deps(&prev_d_arr, &d_arr);
                st.slices.insert(dst_param.to_string(), (d_arr, elem_ty));
                return;
            }
        }
        let prev_arr = st.slices[dst_param].0.clone();
        let ha = self.declare_sym_array(&format!("{havoc_tag}_{dst_param}"), elem_ty);
        self.slice_range_defs.insert(
            ha.clone(),
            SliceRangeDef {
                prev_arr,
                dst_off: d_off.to_string(),
                len_sym: len_sym.to_string(),
                kind: range_kind,
            },
        );
        self.slice_range_deps
            .insert(ha.clone(), vec![ha.clone()]);
        st.slices.insert(dst_param.to_string(), (ha, elem_ty));
    }

    #[allow(clippy::too_many_arguments)]
    fn havoc_loop_targets(
        &mut self,
        st: &mut SymState,
        tag: &str,
        mut_vars: &BTreeSet<String>,
        mut_outs: &BTreeSet<String>,
        mut_cols: &BTreeSet<String>,
        mut_fks: &BTreeSet<(String, String)>,
        mut_slices: &BTreeSet<String>,
    ) {
        for mv in mut_vars {
            if let Some(ty) = st.vars.get(mv).map(|(_, t)| *t) {
                let hv = self.declare_sym_val(&format!("{tag}_v_{mv}"), ty);
                st.vars.insert(mv.clone(), (hv, ty));
            }
        }
        for mo in mut_outs {
            if let Some((_, ty, pre_init)) = st.outs.get(mo).cloned() {
                let hv = self.declare_sym_val(&format!("{tag}_out_{mo}"), ty);
                st.outs.insert(mo.clone(), (hv, ty, pre_init));
            }
        }
        for mc in mut_cols {
            self.havoc_col_array(st, tag, mc);
        }
        for mf in mut_fks {
            self.havoc_fk_array(st, tag, mf);
        }
        for ms in mut_slices {
            if let Some(ty) = st.slices.get(ms).map(|(_, t)| *t) {
                let ha = self.declare_sym_array(&format!("{tag}_sl_{ms}"), ty);
                st.slices.insert(ms.clone(), (ha, ty));
            }
        }
    }

    fn havoc_col_array(&mut self, st: &mut SymState, prefix: &str, col: &str) {
        if let Some(ty) = st.cols.get(col).map(|(_, t)| *t) {
            let ha = self.declare_sym_array(&format!("{prefix}_c_{col}"), ty);
            self.arr_bases.insert(ha.clone(), BTreeSet::from([ha.clone()]));
            if let Some(fd) = self.target_table().find_field(col) {
                if fd.fk_target.is_some() {
                    self.trusted_fk_bases.insert(ha.clone());
                }
                if fd.domain.is_some() {
                    self.trusted_domain_bases.insert(ha.clone());
                }
                if fd.has_range() {
                    self.trusted_range_bases.insert(ha.clone());
                }
            }
            st.cols.insert(col.to_string(), (ha, ty));
        }
    }

    fn havoc_fk_array(&mut self, st: &mut SymState, prefix: &str, fk: &(String, String)) {
        if let Some(ty) = st.fks.get(fk).map(|(_, t)| *t) {
            let ha = self.declare_sym_array(&format!("{prefix}_fk_{}_{}", fk.0, fk.1), ty);
            st.fks.insert(fk.clone(), (ha, ty));
        }
    }

    pub(super) fn eval_expr(&mut self, expr: &ProcExpr, st: &SymState, active_pc: &str) -> String {
        match expr {
            ProcExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
            ProcExpr::IntLit(iv, ty) => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                smt_int_lit(*iv, *ty)
            }
            ProcExpr::FloatLit(fv, ty) => {
                self.uses_fp = true;
                if *ty == HostScalarTy::F64 {
                    smt_f64_lit(*fv)
                } else {
                    smt_f32_lit(*fv as f32)
                }
            }
            ProcExpr::Var(name, _ty) => st
                .vars
                .get(name)
                .map(|(sym, _)| sym.clone())
                .expect("typechecked variable must exist in SymState"),
            ProcExpr::OutRead(name, _ty) => {
                let (val_sym, _, init_sym) = &st.outs[name];
                self.record_violation(
                    active_pc,
                    format!("out_read_uninitialized:{name}"),
                    &smt_not(init_sym),
                );
                val_sym.clone()
            }
            ProcExpr::ColAt { col, idx, ty } => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                let idx_s = self.eval_expr(idx, st, active_pc);
                self.record_violation(
                    active_pc,
                    format!("col_bounds_read:{col}"),
                    &format!("(not (bvult {idx_s} sym_table_cap))"),
                );
                let (arr_s, _) = &st.cols[col];
                let sel =
                    self.bind_def("col_rd", smt_sort(*ty), &format!("(select {arr_s} {idx_s})"));
                if active_pc != "false" {
                    let bases = self.arr_bases.get(arr_s).cloned().unwrap_or_default();
                    for base in bases {
                        let base_sel = if base == *arr_s {
                            sel.clone()
                        } else {
                            format!("(select {base} {idx_s})")
                        };
                        if self.trusted_fk_bases.contains(&base) {
                            if let Some(fd) = self.target_table().find_field(col) {
                                if let Some(ft_nm) = &fd.fk_target {
                                    if let Some(ft) = self.spec.find_foreign_table(ft_nm) {
                                        if active_pc == "true" {
                                            let _ = writeln!(
                                                self.decls,
                                                "(assert (bvult {base_sel} #x{:08x}))",
                                                ft.cap as u32
                                            );
                                        } else {
                                            let _ = writeln!(
                                                self.decls,
                                                "(assert (=> {active_pc} (bvult {base_sel} #x{:08x})))",
                                                ft.cap as u32
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if self.trusted_domain_bases.contains(&base) {
                            if let Some(fd) = self.target_table().find_field(col) {
                                if let Some(ref dom) = fd.domain {
                                    if let Some(dp) = smt_domain_pred(&base_sel, *ty, dom) {
                                        if active_pc == "true" {
                                            let _ = writeln!(self.decls, "(assert {dp})");
                                        } else {
                                            let _ = writeln!(
                                                self.decls,
                                                "(assert (=> {active_pc} {dp}))"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if self.trusted_range_bases.contains(&base) {
                            if let Some(fd) = self.target_table().find_field(col) {
                                if let Some(rp) = smt_field_range_pred(&base_sel, *ty, fd) {
                                    if active_pc == "true" {
                                        let _ = writeln!(self.decls, "(assert {rp})");
                                    } else {
                                        let _ = writeln!(
                                            self.decls,
                                            "(assert (=> {active_pc} {rp}))"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                sel
            }
            ProcExpr::SliceAt {
                slice_param,
                len_param,
                elem_ty,
                idx,
            } => {
                if elem_ty.is_float() {
                    self.uses_fp = true;
                }
                let idx_s = self.eval_expr(idx, st, active_pc);
                let len_s = st.vars[len_param].0.clone();
                self.record_violation(
                    active_pc,
                    format!("slice_index_bounds:{slice_param}"),
                    &format!("(not (bvult {idx_s} {len_s}))"),
                );
                let arr_s = st.slices[slice_param].0.clone();
                self.instantiate_slice_read(&arr_s, &idx_s);
                let sel = self.bind_def(
                    "sl_at",
                    smt_sort(*elem_ty),
                    &format!("(select {arr_s} {idx_s})"),
                );
                sel
            }
            ProcExpr::FkAt {
                fk_table,
                fk_cap,
                field,
                idx,
                ty,
            } => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                let idx_s = self.eval_expr(idx, st, active_pc);
                self.record_violation(
                    active_pc,
                    format!("fk_bounds_read:{fk_table}.{field}"),
                    &format!("(not (bvult {idx_s} #x{:08x}))", *fk_cap as u32),
                );
                let (arr_s, _) = &st.fks[&(fk_table.clone(), field.clone())];
                let sel =
                    self.bind_def("fk_rd", smt_sort(*ty), &format!("(select {arr_s} {idx_s})"));
                sel
            }
            ProcExpr::ByteRead {
                slice_param,
                len_param,
                pos,
                op,
                ty,
            } => {
                let pos_s = self.eval_expr(pos, st, active_pc);
                let len_s = st.vars[len_param].0.clone();
                let w = op.byte_len();
                let max_pos = u32::MAX - w;
                let safe_cond = format!(
                    "(and (bvule {pos_s} #x{max_pos:08x}) (bvule (bvadd {pos_s} #x{w:08x}) {len_s}))"
                );
                self.record_violation(
                    active_pc,
                    format!("slice_bounds:{slice_param}({w}B)"),
                    &format!("(not {safe_cond})"),
                );
                let (arr, _) = st.slices[slice_param].clone();
                for k in 0..w {
                    let idx_k = if k == 0 {
                        pos_s.clone()
                    } else {
                        format!("(bvadd {pos_s} #x{k:08x})")
                    };
                    self.instantiate_slice_read(&arr, &idx_k);
                }
                let byte_at = |k: u32| -> String {
                    if k == 0 {
                        format!("(select {arr} {pos_s})")
                    } else {
                        format!("(select {arr} (bvadd {pos_s} #x{k:08x}))")
                    }
                };
                let val_expr = if w == 1 {
                    byte_at(0)
                } else if op.is_big_endian() {
                    let mut acc = byte_at(w - 1);
                    for k in (0..(w - 1)).rev() {
                        acc = format!("(concat {} {acc})", byte_at(k));
                    }
                    acc
                } else {
                    let mut acc = byte_at(0);
                    for k in 1..w {
                        acc = format!("(concat {} {acc})", byte_at(k));
                    }
                    acc
                };
                self.bind_def("sl_rd", smt_sort(*ty), &val_expr)
            }
            ProcExpr::SliceEqLit {
                slice_param,
                len_param,
                off,
                sub_len,
                pat,
                ascii_ci,
            } => {
                let off_s = self.eval_expr(off, st, active_pc);
                let s_len_s = st.vars[len_param].0.clone();
                let (arr_s, _) = st.slices[slice_param].clone();
                let pat_len = pat.len() as u32;

                let len_cond = if let Some(sub_e) = sub_len {
                    let sub_s = self.eval_expr(sub_e, st, active_pc);
                    let span_ok = format!(
                        "(and (bvule {off_s} {s_len_s}) (bvule {sub_s} (bvsub {s_len_s} {off_s})))"
                    );
                    self.record_violation(
                        active_pc,
                        format!("slice_span_bounds:{slice_param}"),
                        &format!("(not {span_ok})"),
                    );
                    format!("(= {sub_s} #x{pat_len:08x})")
                } else {
                    self.record_violation(
                        active_pc,
                        format!("slice_offset_bounds:{slice_param}"),
                        &format!("(not (bvule {off_s} {s_len_s}))"),
                    );
                    format!("(bvuge (bvsub {s_len_s} {off_s}) #x{pat_len:08x})")
                };

                let mut conj = len_cond;
                for (k, &pb) in pat.iter().enumerate() {
                    let idx_e = if k == 0 {
                        off_s.clone()
                    } else {
                        format!("(bvadd {off_s} #x{:08x})", k as u32)
                    };
                    self.instantiate_slice_read(&arr_s, &idx_e);
                    let sel_e = format!("(select {arr_s} {idx_e})");
                    let byte_eq = if *ascii_ci && pb.is_ascii_alphabetic() {
                        format!("(= (bvor {sel_e} #x20) #x{:02x})", pb.to_ascii_lowercase())
                    } else {
                        format!("(= {sel_e} #x{pb:02x})")
                    };
                    conj = smt_and(&conj, &byte_eq);
                }
                self.bind_def("sleq", "Bool", &conj)
            }
            ProcExpr::PureProcCall {
                callee,
                args,
                ret_ty,
            } => {
                let callee_def = self.find_callee(callee);
                let mut entry_st = self.build_call_entry_state(callee, callee_def, args, st, active_pc);
                let mut req_guard = "true".to_string();
                if let Some(req) = &callee_def.requires {
                    let req_ok = self.eval_expr(req, &entry_st, active_pc);
                    self.record_violation(
                        active_pc,
                        format!("call_requires:{callee}"),
                        &smt_not(&req_ok),
                    );
                    req_guard = req_ok;
                }
                if self.law_unroll_k.is_some() {
                    let call_pc = if active_pc != "false" {
                        self.bind_def("inl_pc", "Bool", &smt_and(active_pc, &req_guard))
                    } else {
                        "false".to_string()
                    };
                    if let Some((_, Some(ret_sym))) =
                        self.inline_callee(callee_def, entry_st, &call_pc)
                    {
                        return ret_sym;
                    }
                    return self.declare_sym_val(&format!("dead_ret_{callee}"), *ret_ty);
                }
                let ret_sym = self.declare_sym_val(&format!("pure_ret_{callee}"), *ret_ty);
                let assume_guard = if active_pc != "false" {
                    smt_and(active_pc, &req_guard)
                } else {
                    "false".to_string()
                };
                if ret_ty.is_float() && self.assume_finite_pure_float_ret {
                    let fin = format!("(and (not (fp.isNaN {ret_sym})) (not (fp.isInfinite {ret_sym})))");
                    let _ = writeln!(self.decls, "(assert {fin})");
                }
                if let Some(ens) = &callee_def.ensures {
                    let pre_callee_st = entry_st.clone();
                    entry_st
                        .vars
                        .insert("result".to_string(), (ret_sym.clone(), *ret_ty));
                    let prev_old = self.eval_old_state.replace(pre_callee_st);
                    let ens_s = self.eval_expr(ens, &entry_st, active_pc);
                    self.eval_old_state = prev_old;
                    if assume_guard != "false" {
                        let _ = writeln!(self.decls, "(assert (=> {assume_guard} {ens_s}))");
                    }
                }
                self.register_pure_call_congruence(callee, callee_def, &entry_st, &ret_sym);
                ret_sym
            }
            ProcExpr::Cast {
                src,
                src_ty,
                dst_ty,
            } => {
                if src_ty.is_float() || dst_ty.is_float() {
                    self.uses_fp = true;
                }
                let s = self.eval_expr(src, st, active_pc);
                let expr_s = match (*src_ty, *dst_ty) {
                    (a, b) if a == b => s,
                    (HostScalarTy::F32, HostScalarTy::F64) => format!("((_ to_fp 11 53) RNE {s})"),
                    (HostScalarTy::F64, HostScalarTy::F32) => {
                        self.record_violation(
                            active_pc,
                            "f64_to_f32_oob_or_non_finite",
                            &format!(
                                "(or (fp.isNaN {s}) (fp.isInfinite {s}) (fp.lt {s} {}) (fp.gt {s} {}))",
                                smt_f64_lit(f32::MIN as f64),
                                smt_f64_lit(f32::MAX as f64)
                            ),
                        );
                        format!("((_ to_fp 8 24) RNE {s})")
                    }
                    (HostScalarTy::F32, d) => {
                        let (lo_f, hi_f): (f32, f32) = match d {
                            HostScalarTy::U8 => (0.0, 255.0),
                            HostScalarTy::U16 => (0.0, 65535.0),
                            HostScalarTy::I16 => (-32768.0, 32767.0),
                            HostScalarTy::U32 => (0.0, 4294967040.0),
                            HostScalarTy::I32 => (-2147483648.0, 2147483520.0),
                            HostScalarTy::U64 => (0.0, 18446742974197923840.0),
                            HostScalarTy::I64 => (-9223372036854775808.0_f32, 9223371487098961920.0_f32),
                            HostScalarTy::F32 | HostScalarTy::F64 => unreachable!(),
                        };
                        self.record_violation(
                            active_pc,
                            format!("float_to_int_oob_or_non_finite:{}", d.as_str()),
                            &format!(
                                "(or (fp.isNaN {s}) (fp.isInfinite {s}) (fp.lt {s} {}) (fp.gt {s} {}))",
                                smt_f32_lit(lo_f),
                                smt_f32_lit(hi_f)
                            ),
                        );
                        let bits = d.bit_width();
                        if d.is_signed_int() {
                            format!("((_ fp.to_sbv {bits}) RTZ {s})")
                        } else {
                            format!("((_ fp.to_ubv {bits}) RTZ {s})")
                        }
                    }
                    (HostScalarTy::F64, d) => {
                        let (lo_f, hi_f): (f64, f64) = match d {
                            HostScalarTy::U8 => (0.0, 255.0),
                            HostScalarTy::U16 => (0.0, 65535.0),
                            HostScalarTy::I16 => (-32768.0, 32767.0),
                            HostScalarTy::U32 => (0.0, 4294967295.0),
                            HostScalarTy::I32 => (-2147483648.0, 2147483647.0),
                            HostScalarTy::U64 => (0.0, 18446744073709549568.0),
                            HostScalarTy::I64 => (-9223372036854775808.0, 9223372036854774784.0),
                            HostScalarTy::F32 | HostScalarTy::F64 => unreachable!(),
                        };
                        self.record_violation(
                            active_pc,
                            format!("float_to_int_oob_or_non_finite:{}", d.as_str()),
                            &format!(
                                "(or (fp.isNaN {s}) (fp.isInfinite {s}) (fp.lt {s} {}) (fp.gt {s} {}))",
                                smt_f64_lit(lo_f),
                                smt_f64_lit(hi_f)
                            ),
                        );
                        let bits = d.bit_width();
                        if d.is_signed_int() {
                            format!("((_ fp.to_sbv {bits}) RTZ {s})")
                        } else {
                            format!("((_ fp.to_ubv {bits}) RTZ {s})")
                        }
                    }
                    (s_ty, HostScalarTy::F32) => {
                        if s_ty.is_signed_int() {
                            format!("((_ to_fp 8 24) RNE {s})")
                        } else {
                            format!("((_ to_fp_unsigned 8 24) RNE {s})")
                        }
                    }
                    (s_ty, HostScalarTy::F64) => {
                        if s_ty.is_signed_int() {
                            format!("((_ to_fp 11 53) RNE {s})")
                        } else {
                            format!("((_ to_fp_unsigned 11 53) RNE {s})")
                        }
                    }
                    (s_ty, d_ty) => {
                        let sb = s_ty.bit_width();
                        let db = d_ty.bit_width();
                        if sb == db {
                            s
                        } else if db < sb {
                            format!("((_ extract {} 0) {s})", db - 1)
                        } else if s_ty.is_signed_int() {
                            format!("((_ sign_extend {}) {s})", db - sb)
                        } else {
                            format!("((_ zero_extend {}) {s})", db - sb)
                        }
                    }
                };
                self.bind_def("cast", smt_sort(*dst_ty), &expr_s)
            }
            ProcExpr::Neg(inner, ty) => {
                let v = self.eval_expr(inner, st, active_pc);
                let e = if ty.is_float() {
                    self.uses_fp = true;
                    format!("(fp.neg {v})")
                } else {
                    format!("(bvneg {v})")
                };
                self.bind_def("neg", smt_sort(*ty), &e)
            }
            ProcExpr::Abs(inner, ty) => {
                let v = self.eval_expr(inner, st, active_pc);
                let e = if ty.is_float() {
                    self.uses_fp = true;
                    format!("(fp.abs {v})")
                } else {
                    let zero = smt_int_lit(0, *ty);
                    format!("(ite (bvslt {v} {zero}) (bvneg {v}) {v})")
                };
                self.bind_def("abs", smt_sort(*ty), &e)
            }
            ProcExpr::BitNot(inner, ty) => {
                let v = self.eval_expr(inner, st, active_pc);
                self.bind_def("bnot", smt_sort(*ty), &format!("(bvnot {v})"))
            }
            ProcExpr::Not(inner) => {
                let v = self.eval_expr(inner, st, active_pc);
                smt_not(&v)
            }
            ProcExpr::BinOp(op, lhs, rhs, ty) => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                let l = self.eval_expr(lhs, st, active_pc);
                let r = self.eval_expr(rhs, st, active_pc);
                if ty.is_float() {
                    let fp_e = match op {
                        ProcBinOp::Add => format!("(fp.add RNE {l} {r})"),
                        ProcBinOp::Sub => format!("(fp.sub RNE {l} {r})"),
                        ProcBinOp::Mul => format!("(fp.mul RNE {l} {r})"),
                        ProcBinOp::Div => format!("(fp.div RNE {l} {r})"),
                        _ => unreachable!("non-float op rejected by typechecker"),
                    };
                    return self.bind_def("fop", smt_sort(*ty), &fp_e);
                }
                let bits = ty.bit_width();
                let zero = smt_int_lit(0, *ty);
                match op {
                    ProcBinOp::Sub if ty.is_unsigned_int() => {
                        self.record_violation(
                            active_pc,
                            "unsigned_sub_underflow",
                            &format!("(not (bvuge {l} {r}))"),
                        );
                    }
                    ProcBinOp::Div | ProcBinOp::Rem => {
                        self.record_violation(active_pc, "div_by_zero", &format!("(= {r} {zero})"));
                        if ty.is_signed_int() {
                            let min_lit = smt_int_lit(-(1i128 << (bits - 1)), *ty);
                            let neg1_lit = smt_int_lit(-1, *ty);
                            self.record_violation(
                                active_pc,
                                "signed_div_overflow",
                                &format!("(and (= {l} {min_lit}) (= {r} {neg1_lit}))"),
                            );
                        }
                    }
                    ProcBinOp::Shl | ProcBinOp::Shr => {
                        let w_lit = smt_int_lit(bits as i128, *ty);
                        self.record_violation(
                            active_pc,
                            "shift_width_oob",
                            &format!("(not (bvult {r} {w_lit}))"),
                        );
                    }
                    _ => {}
                }
                let bv_e = match op {
                    ProcBinOp::Add => format!("(bvadd {l} {r})"),
                    ProcBinOp::Sub => format!("(bvsub {l} {r})"),
                    ProcBinOp::Mul => format!("(bvmul {l} {r})"),
                    ProcBinOp::Div => {
                        if ty.is_signed_int() {
                            format!("(bvsdiv {l} {r})")
                        } else {
                            format!("(bvudiv {l} {r})")
                        }
                    }
                    ProcBinOp::Rem => {
                        if ty.is_signed_int() {
                            format!("(bvsrem {l} {r})")
                        } else {
                            format!("(bvurem {l} {r})")
                        }
                    }
                    ProcBinOp::BitAnd => format!("(bvand {l} {r})"),
                    ProcBinOp::BitOr => format!("(bvor {l} {r})"),
                    ProcBinOp::BitXor => format!("(bvxor {l} {r})"),
                    ProcBinOp::Shl => format!("(bvshl {l} {r})"),
                    ProcBinOp::Shr => {
                        if ty.is_signed_int() {
                            format!("(bvashr {l} {r})")
                        } else {
                            format!("(bvlshr {l} {r})")
                        }
                    }
                };
                self.bind_def("bop", smt_sort(*ty), &bv_e)
            }
            ProcExpr::Clamp { x, lo, hi, ty } => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                let xv = self.eval_expr(x, st, active_pc);
                let lov = self.eval_expr(lo, st, active_pc);
                let hiv = self.eval_expr(hi, st, active_pc);
                let expr_s = if ty.is_float() {
                    format!("(ite (fp.lt {xv} {lov}) {lov} (ite (fp.gt {xv} {hiv}) {hiv} {xv}))")
                } else if ty.is_signed_int() {
                    format!("(ite (bvslt {xv} {lov}) {lov} (ite (bvsgt {xv} {hiv}) {hiv} {xv}))")
                } else {
                    format!("(ite (bvult {xv} {lov}) {lov} (ite (bvugt {xv} {hiv}) {hiv} {xv}))")
                };
                self.bind_def("clamp", smt_sort(*ty), &expr_s)
            }
            ProcExpr::MinMax {
                is_max,
                lhs,
                rhs,
                ty,
            } => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                let l = self.eval_expr(lhs, st, active_pc);
                let r = self.eval_expr(rhs, st, active_pc);
                let cmp = if ty.is_float() {
                    if *is_max {
                        format!("(fp.gt {l} {r})")
                    } else {
                        format!("(fp.lt {l} {r})")
                    }
                } else if ty.is_signed_int() {
                    if *is_max {
                        format!("(bvsgt {l} {r})")
                    } else {
                        format!("(bvslt {l} {r})")
                    }
                } else if *is_max {
                    format!("(bvugt {l} {r})")
                } else {
                    format!("(bvult {l} {r})")
                };
                self.bind_def("mm", smt_sort(*ty), &format!("(ite {cmp} {l} {r})"))
            }
            ProcExpr::Cmp(rop, lhs, rhs, ty) => {
                if ty.is_float() {
                    self.uses_fp = true;
                }
                let l = self.eval_expr(lhs, st, active_pc);
                let r = self.eval_expr(rhs, st, active_pc);
                let c_e = match ty {
                    ProcValTy::Bool => match rop {
                        erminea_spec::RelOp::Eq => format!("(= {l} {r})"),
                        erminea_spec::RelOp::Ne => format!("(not (= {l} {r}))"),
                        _ => unreachable!("relational ordering on Bool rejected by parser"),
                    },
                    ProcValTy::Scalar(sty) if sty.is_float() => match rop {
                        erminea_spec::RelOp::Eq => format!("(fp.eq {l} {r})"),
                        erminea_spec::RelOp::Ne => format!("(not (fp.eq {l} {r}))"),
                        erminea_spec::RelOp::Lt => format!("(fp.lt {l} {r})"),
                        erminea_spec::RelOp::Le => format!("(fp.leq {l} {r})"),
                        erminea_spec::RelOp::Gt => format!("(fp.gt {l} {r})"),
                        erminea_spec::RelOp::Ge => format!("(fp.geq {l} {r})"),
                    },
                    ProcValTy::Scalar(sty) if sty.is_signed_int() => match rop {
                        erminea_spec::RelOp::Eq => format!("(= {l} {r})"),
                        erminea_spec::RelOp::Ne => format!("(not (= {l} {r}))"),
                        erminea_spec::RelOp::Lt => format!("(bvslt {l} {r})"),
                        erminea_spec::RelOp::Le => format!("(bvsle {l} {r})"),
                        erminea_spec::RelOp::Gt => format!("(bvsgt {l} {r})"),
                        erminea_spec::RelOp::Ge => format!("(bvsge {l} {r})"),
                    },
                    ProcValTy::Scalar(_) => match rop {
                        erminea_spec::RelOp::Eq => format!("(= {l} {r})"),
                        erminea_spec::RelOp::Ne => format!("(not (= {l} {r}))"),
                        erminea_spec::RelOp::Lt => format!("(bvult {l} {r})"),
                        erminea_spec::RelOp::Le => format!("(bvule {l} {r})"),
                        erminea_spec::RelOp::Gt => format!("(bvugt {l} {r})"),
                        erminea_spec::RelOp::Ge => format!("(bvuge {l} {r})"),
                    },
                };
                self.bind_def("cmp", "Bool", &c_e)
            }
            ProcExpr::Logic(lop, lhs, rhs) => {
                let l = self.eval_expr(lhs, st, active_pc);
                let rhs_pc = match lop {
                    ProcLogicOp::And | ProcLogicOp::Implies => smt_and(active_pc, &l),
                    ProcLogicOp::Or => smt_and(active_pc, &smt_not(&l)),
                };
                let r = self.eval_expr(rhs, st, &rhs_pc);
                let le = match lop {
                    ProcLogicOp::And => smt_and(&l, &r),
                    ProcLogicOp::Or => smt_or2(&l, &r),
                    ProcLogicOp::Implies => format!("(=> {l} {r})"),
                };
                self.bind_def("lgc", "Bool", &le)
            }
            ProcExpr::Select {
                cond,
                then_e,
                else_e,
                ty,
            } => {
                let c = self.eval_expr(cond, st, active_pc);
                let t_pc = smt_and(active_pc, &c);
                let e_pc = smt_and(active_pc, &smt_not(&c));
                let tv = self.eval_expr(then_e, st, &t_pc);
                let ev = self.eval_expr(else_e, st, &e_pc);
                self.bind_def("sel", smt_val_sort(*ty), &format!("(ite {c} {tv} {ev})"))
            }
            ProcExpr::Let(bindings, body, _ty) => {
                let mut sub_st = st.clone();
                for (vname, ve, vty) in bindings {
                    let v = self.eval_expr(ve, &sub_st, active_pc);
                    sub_st.vars.insert(vname.clone(), (v, *vty));
                }
                self.eval_expr(body, &sub_st, active_pc)
            }
            ProcExpr::Old(inner, _) => {
                let old_st = self
                    .eval_old_state
                    .take()
                    .expect("ProcExpr::Old evaluated outside ensures");
                let res = self.eval_expr(inner, &old_st, active_pc);
                self.eval_old_state = Some(old_st);
                res
            }
            ProcExpr::SliceUnchanged { slice_param, .. } => {
                let old_st = self
                    .eval_old_state
                    .as_ref()
                    .expect("ProcExpr::SliceUnchanged evaluated outside ensures");
                let cur_arr = &st.slices[slice_param].0;
                let old_arr = &old_st.slices[slice_param].0;
                self.bind_def("sl_unchg", "Bool", &format!("(= {cur_arr} {old_arr})"))
            }
        }
    }

    fn merge_states(&mut self, cond_s: &str, t_st: &SymState, e_st: &SymState) -> SymState {
        if t_st.pc == "false" {
            return e_st.clone();
        }
        if e_st.pc == "false" {
            return t_st.clone();
        }
        let merged_pc = self.bind_def("pc", "Bool", &smt_or2(&t_st.pc, &e_st.pc));
        let mut vars = BTreeMap::new();
        for (k, (tv, ty)) in &t_st.vars {
            if let Some((ev, _)) = e_st.vars.get(k) {
                if tv == ev {
                    vars.insert(k.clone(), (tv.clone(), *ty));
                } else {
                    let mv =
                        self.bind_def("phi_v", smt_val_sort(*ty), &format!("(ite {cond_s} {tv} {ev})"));
                    vars.insert(k.clone(), (mv, *ty));
                }
            }
        }
        let mut outs = BTreeMap::new();
        for (k, (tv, ty, ti)) in &t_st.outs {
            let (ev, _, ei) = &e_st.outs[k];
            let mv = if tv == ev {
                tv.clone()
            } else {
                self.bind_def("phi_out", smt_val_sort(*ty), &format!("(ite {cond_s} {tv} {ev})"))
            };
            let mi = if ti == ei {
                ti.clone()
            } else {
                self.bind_def("phi_oin", "Bool", &format!("(ite {cond_s} {ti} {ei})"))
            };
            outs.insert(k.clone(), (mv, *ty, mi));
        }
        let mut cols = BTreeMap::new();
        for (k, (tc, ty)) in &t_st.cols {
            let (ec, _) = &e_st.cols[k];
            if tc == ec {
                cols.insert(k.clone(), (tc.clone(), *ty));
            } else {
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let mc = self.bind_def("phi_c", &sort, &format!("(ite {cond_s} {tc} {ec})"));
                let mut merged_bases = self.arr_bases.get(tc).cloned().unwrap_or_default();
                if let Some(eb) = self.arr_bases.get(ec) {
                    merged_bases.extend(eb.iter().cloned());
                }
                self.arr_bases.insert(mc.clone(), merged_bases);
                cols.insert(k.clone(), (mc, *ty));
            }
        }
        let mut fks = BTreeMap::new();
        for (k, (tf, ty)) in &t_st.fks {
            let (ef, _) = &e_st.fks[k];
            if tf == ef {
                fks.insert(k.clone(), (tf.clone(), *ty));
            } else {
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let mf = self.bind_def("phi_fk", &sort, &format!("(ite {cond_s} {tf} {ef})"));
                fks.insert(k.clone(), (mf, *ty));
            }
        }
        let mut slices = BTreeMap::new();
        for (k, (ts, ty)) in &t_st.slices {
            let (es, _) = &e_st.slices[k];
            if ts == es {
                slices.insert(k.clone(), (ts.clone(), *ty));
            } else {
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let ms = self.bind_def("phi_sl", &sort, &format!("(ite {cond_s} {ts} {es})"));
                let mut merged_deps = self.slice_range_deps.get(ts).cloned().unwrap_or_default();
                if let Some(ed) = self.slice_range_deps.get(es) {
                    for d in ed {
                        if !merged_deps.contains(d) {
                            merged_deps.push(d.clone());
                        }
                    }
                }
                if !merged_deps.is_empty() {
                    self.slice_range_deps.insert(ms.clone(), merged_deps);
                }
                slices.insert(k.clone(), (ms, *ty));
            }
        }
        SymState {
            pc: merged_pc,
            vars,
            outs,
            cols,
            fks,
            slices,
        }
    }

    pub(super) fn exec_block(&mut self, stmts: &[ProcStmt], st: &mut SymState) {
        for stmt in stmts {
            if st.pc == "false" {
                break;
            }
            self.exec_stmt(stmt, st);
        }
    }

    fn exec_stmt(&mut self, stmt: &ProcStmt, st: &mut SymState) {
        let cur_pc = st.pc.clone();
        match stmt {
            ProcStmt::Let { name, ty, init } | ProcStmt::VarDecl { name, ty, init } => {
                let v = self.eval_expr(init, st, &cur_pc);
                st.vars.insert(name.clone(), (v, *ty));
            }
            ProcStmt::SetVar { name, ty, val } => {
                let v = self.eval_expr(val, st, &cur_pc);
                st.vars.insert(name.clone(), (v, *ty));
            }
            ProcStmt::SetOut { name, ty, val } => {
                let v = self.eval_expr(val, st, &cur_pc);
                st.outs
                    .insert(name.clone(), (v, *ty, "true".to_string()));
            }
            ProcStmt::SetCol {
                col,
                ty,
                fk_target,
                idx,
                val,
            } => {
                let idx_s = self.eval_expr(idx, st, &cur_pc);
                let val_s = self.eval_expr(val, st, &cur_pc);
                self.record_violation(
                    &cur_pc,
                    format!("col_bounds_write:{col}"),
                    &format!("(not (bvult {idx_s} sym_table_cap))"),
                );
                if let Some((ft_nm, ft_cap)) = fk_target {
                    self.record_violation(
                        &cur_pc,
                        format!("fk_integrity_write:{col}->{ft_nm}"),
                        &format!("(not (bvult {val_s} #x{:08x}))", *ft_cap as u32),
                    );
                }
                if let Some(fd) = self.target_table().find_field(col) {
                    if let Some(ref dom) = fd.domain {
                        if let Some(dp) = smt_domain_pred(&val_s, *ty, dom) {
                            self.record_violation(
                                &cur_pc,
                                format!("domain_integrity_write:{col}"),
                                &smt_not(&dp),
                            );
                        }
                    }
                    if let Some(rp) = smt_field_range_pred(&val_s, *ty, fd) {
                        self.record_violation(
                            &cur_pc,
                            format!("range_integrity_write:{col}"),
                            &smt_not(&rp),
                        );
                    }
                }
                let (old_arr, _) = &st.cols[col];
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let new_arr =
                    self.bind_def("col_wr", &sort, &format!("(store {old_arr} {idx_s} {val_s})"));
                let bases = self.arr_bases.get(old_arr).cloned().unwrap_or_default();
                self.arr_bases.insert(new_arr.clone(), bases);
                st.cols.insert(col.clone(), (new_arr, *ty));
                if cur_pc != "false" {
                    self.record_probe_write(ProbeWriteSite::Point {
                        pc: cur_pc,
                        target: ProbeTargetKey::Col(col.clone(), *ty),
                        idx: idx_s,
                    });
                }
            }
            ProcStmt::SetFk {
                fk_table,
                fk_cap,
                field,
                ty,
                idx,
                val,
            } => {
                let idx_s = self.eval_expr(idx, st, &cur_pc);
                let val_s = self.eval_expr(val, st, &cur_pc);
                self.record_violation(
                    &cur_pc,
                    format!("fk_bounds_write:{fk_table}.{field}"),
                    &format!("(not (bvult {idx_s} #x{:08x}))", *fk_cap as u32),
                );
                let key = (fk_table.clone(), field.clone());
                let (old_arr, _) = &st.fks[&key];
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let new_arr =
                    self.bind_def("fk_wr", &sort, &format!("(store {old_arr} {idx_s} {val_s})"));
                st.fks.insert(key, (new_arr, *ty));
                if cur_pc != "false" {
                    self.record_probe_write(ProbeWriteSite::Point {
                        pc: cur_pc,
                        target: ProbeTargetKey::Fk(fk_table.clone(), field.clone(), *ty),
                        idx: idx_s,
                    });
                }
            }
            ProcStmt::SetSlice {
                slice_param,
                len_param,
                elem_ty,
                idx,
                val,
            } => {
                let idx_s = self.eval_expr(idx, st, &cur_pc);
                let val_s = self.eval_expr(val, st, &cur_pc);
                let len_s = st.vars[len_param].0.clone();
                self.record_violation(
                    &cur_pc,
                    format!("slice_write_bounds:{slice_param}"),
                    &format!("(not (bvult {idx_s} {len_s}))"),
                );
                let old_arr = st.slices[slice_param].0.clone();
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*elem_ty));
                let new_arr =
                    self.bind_def("sl_wr", &sort, &format!("(store {old_arr} {idx_s} {val_s})"));
                self.propagate_slice_deps(&old_arr, &new_arr);
                st.slices.insert(slice_param.clone(), (new_arr, *elem_ty));
                if cur_pc != "false" {
                    self.record_probe_write(ProbeWriteSite::Point {
                        pc: cur_pc,
                        target: ProbeTargetKey::Slice(slice_param.clone(), *elem_ty),
                        idx: idx_s,
                    });
                }
            }
            ProcStmt::WriteBytes {
                slice_param,
                len_param,
                pos,
                op,
                val,
            } => {
                let pos_s = self.eval_expr(pos, st, &cur_pc);
                let val_s = self.eval_expr(val, st, &cur_pc);
                let len_s = st.vars[len_param].0.clone();
                let w = op.byte_len();
                let max_pos = u32::MAX - w;
                let safe_cond = format!(
                    "(and (bvule {pos_s} #x{max_pos:08x}) (bvule (bvadd {pos_s} #x{w:08x}) {len_s}))"
                );
                self.record_violation(
                    &cur_pc,
                    format!("slice_write_bounds:{slice_param}({w}B)"),
                    &format!("(not {safe_cond})"),
                );
                let (prev_arr, _) = st.slices[slice_param].clone();
                let mut cur_arr = prev_arr.clone();
                let sort = "(Array (_ BitVec 32) (_ BitVec 8))";
                if w == 1 {
                    cur_arr =
                        self.bind_def("bw", sort, &format!("(store {cur_arr} {pos_s} {val_s})"));
                } else {
                    for k in 0..w {
                        let bit_idx = if op.is_big_endian() { w - 1 - k } else { k };
                        let hi = bit_idx * 8 + 7;
                        let lo = bit_idx * 8;
                        let byte_e = format!("((_ extract {hi} {lo}) {val_s})");
                        let off_e = if k == 0 {
                            pos_s.clone()
                        } else {
                            format!("(bvadd {pos_s} #x{k:08x})")
                        };
                        cur_arr =
                            self.bind_def("bw", sort, &format!("(store {cur_arr} {off_e} {byte_e})"));
                    }
                }
                self.propagate_slice_deps(&prev_arr, &cur_arr);
                st.slices
                    .insert(slice_param.clone(), (cur_arr, HostScalarTy::U8));
                if cur_pc != "false" {
                    for k in 0..w {
                        let off_e = if k == 0 {
                            pos_s.clone()
                        } else {
                            format!("(bvadd {pos_s} #x{k:08x})")
                        };
                        self.record_probe_write(ProbeWriteSite::Point {
                            pc: cur_pc.clone(),
                            target: ProbeTargetKey::Slice(slice_param.clone(), HostScalarTy::U8),
                            idx: off_e,
                        });
                    }
                }
            }
            ProcStmt::CopySlice {
                dst_param,
                dst_len_param,
                src_param,
                src_len_param,
                elem_ty,
                dst_off,
                src_off,
                copy_len,
            } => {
                let d_off = self.eval_expr(dst_off, st, &cur_pc);
                let s_off = self.eval_expr(src_off, st, &cur_pc);
                let c_len = self.eval_expr(copy_len, st, &cur_pc);
                let d_cap = st.vars[dst_len_param].0.clone();
                let s_len = st.vars[src_len_param].0.clone();

                let src_ok = format!(
                    "(and (bvule {s_off} {s_len}) (bvule {c_len} (bvsub {s_len} {s_off})))"
                );
                self.record_violation(
                    &cur_pc,
                    format!("copy_slice_src_bounds:{src_param}"),
                    &format!("(not {src_ok})"),
                );

                let dst_ok = format!(
                    "(and (bvule {d_off} {d_cap}) (bvule {c_len} (bvsub {d_cap} {d_off})))"
                );
                self.record_violation(
                    &cur_pc,
                    format!("copy_slice_dst_bounds:{dst_param}"),
                    &format!("(not {dst_ok})"),
                );

                let s_arr = st.slices[src_param].0.clone();
                let range_kind = SliceRangeKind::Copy {
                    src_arr: s_arr.clone(),
                    src_off: s_off.clone(),
                };
                self.write_bounded_slice(
                    st,
                    dst_param,
                    *elem_ty,
                    &d_off,
                    copy_len,
                    &c_len,
                    range_kind,
                    "cp_el",
                    "copy_sl",
                    |k| {
                        let s_idx = if k == 0 {
                            s_off.clone()
                        } else {
                            format!("(bvadd {s_off} #x{k:08x})")
                        };
                        format!("(select {s_arr} {s_idx})")
                    },
                );
                if cur_pc != "false" {
                    if let ProcExpr::IntLit(n, _) = copy_len {
                        if *n >= 0 && *n <= 16 {
                            for k in 0..(*n as u32) {
                                let d_idx = if k == 0 {
                                    d_off.clone()
                                } else {
                                    format!("(bvadd {d_off} #x{k:08x})")
                                };
                                self.record_probe_write(ProbeWriteSite::Point {
                                    pc: cur_pc.clone(),
                                    target: ProbeTargetKey::Slice(dst_param.clone(), *elem_ty),
                                    idx: d_idx,
                                });
                            }
                        } else {
                            self.record_probe_write(ProbeWriteSite::Range {
                                pc: cur_pc,
                                target: ProbeTargetKey::Slice(dst_param.clone(), *elem_ty),
                                off: d_off,
                                len: c_len,
                            });
                        }
                    } else {
                        self.record_probe_write(ProbeWriteSite::Range {
                            pc: cur_pc,
                            target: ProbeTargetKey::Slice(dst_param.clone(), *elem_ty),
                            off: d_off,
                            len: c_len,
                        });
                    }
                }
            }
            ProcStmt::FillSlice {
                dst_param,
                dst_len_param,
                elem_ty,
                dst_off,
                fill_len,
                val,
            } => {
                let d_off = self.eval_expr(dst_off, st, &cur_pc);
                let f_len = self.eval_expr(fill_len, st, &cur_pc);
                let v_s = self.eval_expr(val, st, &cur_pc);
                let d_cap = st.vars[dst_len_param].0.clone();

                let dst_ok = format!(
                    "(and (bvule {d_off} {d_cap}) (bvule {f_len} (bvsub {d_cap} {d_off})))"
                );
                self.record_violation(
                    &cur_pc,
                    format!("fill_slice_bounds:{dst_param}"),
                    &format!("(not {dst_ok})"),
                );

                let range_kind = SliceRangeKind::Fill {
                    val_sym: v_s.clone(),
                };
                self.write_bounded_slice(
                    st,
                    dst_param,
                    *elem_ty,
                    &d_off,
                    fill_len,
                    &f_len,
                    range_kind,
                    "fl_el",
                    "fill_sl",
                    |_| v_s.clone(),
                );
                if cur_pc != "false" {
                    if let ProcExpr::IntLit(n, _) = fill_len {
                        if *n >= 0 && *n <= 16 {
                            for k in 0..(*n as u32) {
                                let d_idx = if k == 0 {
                                    d_off.clone()
                                } else {
                                    format!("(bvadd {d_off} #x{k:08x})")
                                };
                                self.record_probe_write(ProbeWriteSite::Point {
                                    pc: cur_pc.clone(),
                                    target: ProbeTargetKey::Slice(dst_param.clone(), *elem_ty),
                                    idx: d_idx,
                                });
                            }
                        } else {
                            self.record_probe_write(ProbeWriteSite::Range {
                                pc: cur_pc,
                                target: ProbeTargetKey::Slice(dst_param.clone(), *elem_ty),
                                off: d_off,
                                len: f_len,
                            });
                        }
                    } else {
                        self.record_probe_write(ProbeWriteSite::Range {
                            pc: cur_pc,
                            target: ProbeTargetKey::Slice(dst_param.clone(), *elem_ty),
                            off: d_off,
                            len: f_len,
                        });
                    }
                }
            }
            ProcStmt::Call {
                assign,
                callee,
                args,
            } => {
                let callee_def = self.find_callee(callee);
                let entry_st = self.build_call_entry_state(callee, callee_def, args, st, &cur_pc);

                // 1. Prove callee precondition at call site
                let mut req_guard = "true".to_string();
                if let Some(req) = &callee_def.requires {
                    let req_ok = self.eval_expr(req, &entry_st, &cur_pc);
                    self.record_violation(
                        &cur_pc,
                        format!("call_requires:{callee}"),
                        &smt_not(&req_ok),
                    );
                    req_guard = req_ok;
                }
                let assume_guard = if cur_pc != "false" {
                    smt_and(&cur_pc, &req_guard)
                } else {
                    "false".to_string()
                };

                if self.law_unroll_k.is_some() {
                    let mut inl_entry = entry_st;
                    for cp in &callee_def.params {
                        if let ProcParamTy::OutScalar(pty) = &cp.ty {
                            let uninit = self
                                .declare_sym_val(&format!("inl_uninit_{}_{}", callee, cp.name), *pty);
                            inl_entry
                                .outs
                                .insert(cp.name.clone(), (uninit, *pty, "false".to_string()));
                        }
                    }
                    let call_pc = if assume_guard != "false" {
                        self.bind_def("inl_pc", "Bool", &assume_guard)
                    } else {
                        "false".to_string()
                    };
                    if let Some((post_st, ret_opt)) =
                        self.inline_callee(callee_def, inl_entry, &call_pc)
                    {
                        st.cols = post_st.cols;
                        st.fks = post_st.fks;
                        for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
                            match (&cp.ty, arg) {
                                (
                                    ProcParamTy::MutSlice { .. },
                                    ProcCallArg::SliceVar { param_name, .. },
                                ) => {
                                    if let Some(sl_pair) = post_st.slices.get(&cp.name) {
                                        st.slices.insert(param_name.clone(), sl_pair.clone());
                                    }
                                }
                                (
                                    ProcParamTy::OutScalar(pty),
                                    ProcCallArg::OutTarget {
                                        name,
                                        is_caller_out,
                                        ..
                                    },
                                ) => {
                                    if let Some((ov, _, _)) = post_st.outs.get(&cp.name) {
                                        if *is_caller_out {
                                            st.outs.insert(
                                                name.clone(),
                                                (ov.clone(), *pty, "true".to_string()),
                                            );
                                        } else {
                                            st.vars.insert(name.clone(), (ov.clone(), *pty));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let (ProcRetTy::Scalar(rty), Some(ret_sym)) =
                            (callee_def.ret_ty, ret_opt)
                        {
                            match assign {
                                Some(
                                    CallAssignKind::Let { name, ty }
                                    | CallAssignKind::VarDecl { name, ty }
                                    | CallAssignKind::SetVar { name, ty },
                                ) => {
                                    st.vars.insert(name.clone(), (ret_sym, *ty));
                                }
                                Some(CallAssignKind::SetOut { name, ty }) => {
                                    st.outs
                                        .insert(name.clone(), (ret_sym, *ty, "true".to_string()));
                                }
                                Some(CallAssignKind::ReturnScalar(ty)) => {
                                    self.handle_return_value(
                                        st,
                                        &cur_pc,
                                        Some((ret_sym, *ty)),
                                        Some(callee),
                                    );
                                }
                                None => {
                                    let _ = rty;
                                }
                            }
                        }
                    } else if matches!(assign, Some(CallAssignKind::ReturnScalar(_))) {
                        st.pc = "false".to_string();
                    }
                    return;
                }

                // 2. Havoc callee write frame (columns, foreign tables, mut_slice args, and out args)
                let pre_callee_st = entry_st.clone();
                for wc in &callee_def.writes {
                    let cty = st.cols[wc].1;
                    self.havoc_col_array(st, "call", wc);
                    if cur_pc != "false" {
                        self.record_probe_write(ProbeWriteSite::Range {
                            pc: cur_pc.clone(),
                            target: ProbeTargetKey::Col(wc.clone(), cty),
                            off: "#x00000000".to_string(),
                            len: "sym_table_cap".to_string(),
                        });
                    }
                }
                for wf in &callee_def.fk_writes {
                    let fty = st.fks[wf].1;
                    self.havoc_fk_array(st, "call", wf);
                    if cur_pc != "false" {
                        if let Some(ft) = self.spec.find_foreign_table(&wf.0) {
                            self.record_probe_write(ProbeWriteSite::Range {
                                pc: cur_pc.clone(),
                                target: ProbeTargetKey::Fk(wf.0.clone(), wf.1.clone(), fty),
                                off: "#x00000000".to_string(),
                                len: format!("#x{:08x}", ft.cap as u32),
                            });
                        }
                    }
                }
                let mut post_st = entry_st;
                post_st.cols = st.cols.clone();
                post_st.fks = st.fks.clone();
                for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
                    match (&cp.ty, arg) {
                        (
                            ProcParamTy::MutSlice { elem, .. },
                            ProcCallArg::SliceVar {
                                param_name,
                                len_param,
                                ..
                            },
                        ) => {
                            let ha =
                                self.declare_sym_array(&format!("call_sl_{param_name}"), *elem);
                            st.slices.insert(param_name.clone(), (ha.clone(), *elem));
                            post_st.slices.insert(cp.name.clone(), (ha, *elem));
                            if cur_pc != "false" {
                                let len_s = st.vars[len_param].0.clone();
                                self.record_probe_write(ProbeWriteSite::Range {
                                    pc: cur_pc.clone(),
                                    target: ProbeTargetKey::Slice(param_name.clone(), *elem),
                                    off: "#x00000000".to_string(),
                                    len: len_s,
                                });
                            }
                        }
                        (
                            ProcParamTy::OutScalar(pty),
                            ProcCallArg::OutTarget {
                                name,
                                is_caller_out,
                                ..
                            },
                        ) => {
                            let out_sym = self
                                .declare_sym_val(&format!("call_out_{}_{}", callee, cp.name), *pty);
                            post_st.outs.insert(
                                cp.name.clone(),
                                (out_sym.clone(), *pty, "true".to_string()),
                            );
                            if *is_caller_out {
                                // Callee is guaranteed to assign all `(out ...)` parameters on every return!
                                st.outs
                                    .insert(name.clone(), (out_sym, *pty, "true".to_string()));
                            } else {
                                st.vars.insert(name.clone(), (out_sym, *pty));
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Assume callee postcondition & bind return result
                match callee_def.ret_ty {
                    ProcRetTy::Scalar(rty) => {
                        let ret_sym =
                            self.declare_sym_val(&format!("call_ret_{callee}"), rty);
                        self.register_pure_call_congruence(callee, callee_def, &post_st, &ret_sym);
                        if let Some(ens) = &callee_def.ensures {
                            post_st
                                .vars
                                .insert("result".to_string(), (ret_sym.clone(), rty));
                            let prev_old = self.eval_old_state.replace(pre_callee_st.clone());
                            let ens_s = self.eval_expr(ens, &post_st, &assume_guard);
                            self.eval_old_state = prev_old;
                            if assume_guard != "false" {
                                let _ = writeln!(self.decls, "(assert (=> {assume_guard} {ens_s}))");
                            }
                        }
                        match assign {
                            Some(
                                CallAssignKind::Let { name, ty }
                                | CallAssignKind::VarDecl { name, ty }
                                | CallAssignKind::SetVar { name, ty },
                            ) => {
                                st.vars.insert(name.clone(), (ret_sym, *ty));
                            }
                            Some(CallAssignKind::SetOut { name, ty }) => {
                                st.outs
                                    .insert(name.clone(), (ret_sym, *ty, "true".to_string()));
                            }
                            Some(CallAssignKind::ReturnScalar(ty)) => {
                                self.handle_return_value(
                                    st,
                                    &cur_pc,
                                    Some((ret_sym, *ty)),
                                    Some(callee),
                                );
                            }
                            None => {}
                        }
                    }
                    ProcRetTy::Void => {
                        if let Some(ens) = &callee_def.ensures {
                            let prev_old = self.eval_old_state.replace(pre_callee_st.clone());
                            let ens_s = self.eval_expr(ens, &post_st, &assume_guard);
                            self.eval_old_state = prev_old;
                            if assume_guard != "false" {
                                let _ = writeln!(self.decls, "(assert (=> {assume_guard} {ens_s}))");
                            }
                        }
                    }
                }
            }
            ProcStmt::When { cond, body } => {
                let outer_vars: Vec<String> = st.vars.keys().cloned().collect();
                let c_s = self.eval_expr(cond, st, &cur_pc);
                let mut t_st = st.clone();
                t_st.pc = self.bind_def("pc_t", "Bool", &smt_and(&cur_pc, &c_s));
                self.exec_block(body, &mut t_st);
                t_st.vars.retain(|k, _| outer_vars.contains(k));

                let mut e_st = st.clone();
                e_st.pc = self.bind_def("pc_e", "Bool", &smt_and(&cur_pc, &smt_not(&c_s)));
                *st = self.merge_states(&c_s, &t_st, &e_st);
            }
            ProcStmt::IfStmt {
                cond,
                then_body,
                else_body,
            } => {
                let outer_vars: Vec<String> = st.vars.keys().cloned().collect();
                let c_s = self.eval_expr(cond, st, &cur_pc);
                let mut t_st = st.clone();
                t_st.pc = self.bind_def("pc_t", "Bool", &smt_and(&cur_pc, &c_s));
                self.exec_block(then_body, &mut t_st);
                t_st.vars.retain(|k, _| outer_vars.contains(k));

                let mut e_st = st.clone();
                e_st.pc = self.bind_def("pc_e", "Bool", &smt_and(&cur_pc, &smt_not(&c_s)));
                self.exec_block(else_body, &mut e_st);
                e_st.vars.retain(|k, _| outer_vars.contains(k));

                *st = self.merge_states(&c_s, &t_st, &e_st);
            }
            ProcStmt::For {
                ivar,
                start,
                end,
                max_iters,
                invariants,
                body,
            } => {
                let s_s = self.eval_expr(start, st, &cur_pc);
                let e_s = self.eval_expr(end, st, &cur_pc);
                if let Some(k) = max_iters {
                    let active_rng = smt_and(&cur_pc, &format!("(bvult {s_s} {e_s})"));
                    self.record_violation(
                        &active_rng,
                        "for_max_iters_bound",
                        &format!("(not (bvule (bvsub {e_s} {s_s}) #x{k:08x}))"),
                    );
                }

                let unroll_k_opt = if let Some(lk) = self.law_unroll_k {
                    Some(lk)
                } else {
                    max_iters.filter(|&k| k <= 32 && invariants.is_empty())
                };

                if let Some(k) = unroll_k_opt {
                    let outer_keep: BTreeSet<String> = st.vars.keys().cloned().collect();
                    let mut all_breaks: Vec<SymState> = Vec::new();
                    for step in 0..k {
                        if st.pc == "false" {
                            break;
                        }
                        let step_pc = st.pc.clone();
                        let cur_i = self.bind_def(
                            "for_i",
                            "(_ BitVec 32)",
                            &format!("(bvadd {s_s} #x{step:08x})"),
                        );
                        let in_loop = self.bind_def(
                            "for_act",
                            "Bool",
                            &format!("(and (bvuge {cur_i} {s_s}) (bvult {cur_i} {e_s}))"),
                        );
                        let mut t_st = st.clone();
                        t_st.pc = self.bind_def("pc_lp", "Bool", &smt_and(&step_pc, &in_loop));
                        t_st.vars
                            .insert(ivar.clone(), (cur_i, ProcValTy::Scalar(HostScalarTy::U32)));
                        self.loop_stack.push(LoopFrame {
                            keep_vars: outer_keep.clone(),
                            breaks: Vec::new(),
                            continues: Vec::new(),
                        });
                        self.exec_block(body, &mut t_st);
                        let frame = self.loop_stack.pop().expect("balanced loop_stack");
                        t_st.vars.retain(|vn, _| outer_keep.contains(vn));
                        for c_st in frame.continues {
                            let cond_c = t_st.pc.clone();
                            t_st = self.merge_states(&cond_c, &t_st, &c_st);
                        }
                        all_breaks.extend(frame.breaks);

                        let mut e_st = st.clone();
                        e_st.pc =
                            self.bind_def("pc_sk", "Bool", &smt_and(&step_pc, &smt_not(&in_loop)));
                        *st = self.merge_states(&in_loop, &t_st, &e_st);
                    }
                    if self.law_unroll_k.is_some() && st.pc != "false" {
                        let rem_rng = smt_and(&st.pc, &format!("(bvult {s_s} {e_s})"));
                        self.record_violation(
                            &rem_rng,
                            "law_for_unroll_bound",
                            &format!("(not (bvule (bvsub {e_s} {s_s}) #x{k:08x}))"),
                        );
                    }
                    for b_st in all_breaks {
                        let cond_s = st.pc.clone();
                        *st = self.merge_states(&cond_s, st, &b_st);
                    }
                    return;
                }

                let eff_end = self.bind_def(
                    "eff_end",
                    "(_ BitVec 32)",
                    &format!("(ite (bvult {s_s} {e_s}) {e_s} {s_s})"),
                );

                // 1. Base case
                {
                    let mut init_st = st.clone();
                    init_st.vars.insert(
                        ivar.clone(),
                        (s_s.clone(), ProcValTy::Scalar(HostScalarTy::U32)),
                    );
                    for (ii, inv) in invariants.iter().enumerate() {
                        let ok = self.eval_expr(inv, &init_st, &cur_pc);
                        self.record_violation(
                            &cur_pc,
                            format!("for_invariant_init#{ii}"),
                            &smt_not(&ok),
                        );
                    }
                }

                // 2. Collect modified targets inside loop body
                let mut mut_vars = BTreeSet::new();
                let mut mut_outs = BTreeSet::new();
                let mut mut_cols = BTreeSet::new();
                let mut mut_fks = BTreeSet::new();
                let mut mut_slices = BTreeSet::new();
                collect_modified_targets(
                    self.spec,
                    body,
                    &mut mut_vars,
                    &mut mut_outs,
                    &mut mut_cols,
                    &mut mut_fks,
                    &mut mut_slices,
                );

                let mut had_breaks = false;
                {
                    let mut step_st = st.clone();
                    self.havoc_loop_targets(&mut step_st, "havoc", &mut_vars, &mut_outs, &mut_cols, &mut_fks, &mut_slices);

                    let ivar_sym =
                        self.declare_sym_scalar(&format!("ind_{ivar}"), HostScalarTy::U32);
                    step_st.vars.insert(
                        ivar.clone(),
                        (ivar_sym.clone(), ProcValTy::Scalar(HostScalarTy::U32)),
                    );
                    let ind_keep: BTreeSet<String> = step_st.vars.keys().cloned().collect();
                    let in_rng = self.bind_def(
                        "ind_rng",
                        "Bool",
                        &format!("(and (bvuge {ivar_sym} {s_s}) (bvult {ivar_sym} {eff_end}))"),
                    );
                    let mut inv_conj = "true".to_string();
                    let inv_eval_pc = smt_and(&cur_pc, &in_rng);
                    for inv in invariants {
                        let ok = self.eval_expr(inv, &step_st, &inv_eval_pc);
                        inv_conj = smt_and(&inv_conj, &ok);
                    }
                    step_st.pc =
                        self.bind_def("pc_ind", "Bool", &smt_and(&inv_eval_pc, &inv_conj));
                    self.loop_stack.push(LoopFrame {
                        keep_vars: ind_keep.clone(),
                        breaks: Vec::new(),
                        continues: Vec::new(),
                    });
                    self.inductive_loop_depth += 1;
                    self.exec_block(body, &mut step_st);
                    self.inductive_loop_depth -= 1;
                    let frame = self.loop_stack.pop().expect("balanced loop_stack");
                    step_st.vars.retain(|vn, _| ind_keep.contains(vn));
                    for c_st in frame.continues {
                        let cond_c = step_st.pc.clone();
                        step_st = self.merge_states(&cond_c, &step_st, &c_st);
                    }

                    if step_st.pc != "false" {
                        let next_i = self.bind_def(
                            "next_i",
                            "(_ BitVec 32)",
                            &format!("(bvadd {ivar_sym} #x00000001)"),
                        );
                        step_st.vars.insert(
                            ivar.clone(),
                            (next_i, ProcValTy::Scalar(HostScalarTy::U32)),
                        );
                        let cont_pc = step_st.pc.clone();
                        for (ii, inv) in invariants.iter().enumerate() {
                            let ok = self.eval_expr(inv, &step_st, &cont_pc);
                            self.record_violation(
                                &cont_pc,
                                format!("for_invariant_step#{ii}"),
                                &smt_not(&ok),
                            );
                        }
                    }

                    if !frame.breaks.is_empty() {
                        had_breaks = true;
                        let mut brk_iter = frame.breaks.into_iter();
                        let mut brk_st = brk_iter.next().unwrap();
                        for b_st in brk_iter {
                            let cond_b = brk_st.pc.clone();
                            brk_st = self.merge_states(&cond_b, &brk_st, &b_st);
                        }
                        if brk_st.pc != "false" {
                            let brk_pc = brk_st.pc.clone();
                            for (ii, inv) in invariants.iter().enumerate() {
                                let ok = self.eval_expr(inv, &brk_st, &brk_pc);
                                self.record_violation(
                                    &brk_pc,
                                    format!("for_invariant_break#{ii}"),
                                    &smt_not(&ok),
                                );
                            }
                        }
                    }
                }

                let outer_vars: Vec<String> = st.vars.keys().cloned().collect();
                self.havoc_loop_targets(st, "post", &mut_vars, &mut_outs, &mut_cols, &mut_fks, &mut_slices);
                if cur_pc != "false" {
                    for wc in &mut_cols {
                        let cty = st.cols[wc].1;
                        self.record_probe_write(ProbeWriteSite::Range {
                            pc: cur_pc.clone(),
                            target: ProbeTargetKey::Col(wc.clone(), cty),
                            off: "#x00000000".to_string(),
                            len: "sym_table_cap".to_string(),
                        });
                    }
                    for wf in &mut_fks {
                        let fty = st.fks[wf].1;
                        if let Some(ft) = self.spec.find_foreign_table(&wf.0) {
                            self.record_probe_write(ProbeWriteSite::Range {
                                pc: cur_pc.clone(),
                                target: ProbeTargetKey::Fk(wf.0.clone(), wf.1.clone(), fty),
                                off: "#x00000000".to_string(),
                                len: format!("#x{:08x}", ft.cap as u32),
                            });
                        }
                    }
                    for sp in &mut_slices {
                        let elem = st.slices[sp].1;
                        if let Some(len_param) = self.proc_def.and_then(|pd| {
                            pd.params.iter().find_map(|p| match &p.ty {
                                ProcParamTy::MutSlice { len_param, .. } if p.name == *sp => {
                                    Some(len_param.as_str())
                                }
                                _ => None,
                            })
                        }) {
                            let len_s = st.vars[len_param].0.clone();
                            self.record_probe_write(ProbeWriteSite::Range {
                                pc: cur_pc.clone(),
                                target: ProbeTargetKey::Slice(sp.clone(), elem),
                                off: "#x00000000".to_string(),
                                len: len_s,
                            });
                        }
                    }
                }
                let mut post_inv = if had_breaks {
                    let exit_ivar =
                        self.declare_sym_scalar(&format!("exit_{ivar}"), HostScalarTy::U32);
                    let exit_rng = self.bind_def(
                        "exit_rng",
                        "Bool",
                        &format!("(and (bvuge {exit_ivar} {s_s}) (bvule {exit_ivar} {eff_end}))"),
                    );
                    st.vars.insert(
                        ivar.clone(),
                        (exit_ivar, ProcValTy::Scalar(HostScalarTy::U32)),
                    );
                    exit_rng
                } else {
                    st.vars.insert(
                        ivar.clone(),
                        (eff_end, ProcValTy::Scalar(HostScalarTy::U32)),
                    );
                    "true".to_string()
                };
                for inv in invariants {
                    let eval_pc = smt_and(&cur_pc, &post_inv);
                    let ok = self.eval_expr(inv, st, &eval_pc);
                    post_inv = smt_and(&post_inv, &ok);
                }
                st.vars.retain(|vn, _| outer_vars.contains(vn));
                st.pc = self.bind_def("pc_post_for", "Bool", &smt_and(&cur_pc, &post_inv));
            }
            ProcStmt::Break => {
                if cur_pc != "false" {
                    if let Some(frame) = self.loop_stack.last_mut() {
                        let mut b_st = st.clone();
                        b_st.vars.retain(|vn, _| frame.keep_vars.contains(vn));
                        frame.breaks.push(b_st);
                    }
                }
                st.pc = "false".to_string();
            }
            ProcStmt::Continue => {
                if cur_pc != "false" {
                    if let Some(frame) = self.loop_stack.last_mut() {
                        let mut c_st = st.clone();
                        c_st.vars.retain(|vn, _| frame.keep_vars.contains(vn));
                        frame.continues.push(c_st);
                    }
                }
                st.pc = "false".to_string();
            }
            ProcStmt::Assert(cond) => {
                if let Some(ref mut pcs) = self.law_assert_pcs {
                    pcs.push(cur_pc.clone());
                }
                let ok = self.eval_expr(cond, st, &cur_pc);
                self.record_violation(&cur_pc, "law_assertion", &smt_not(&ok));
            }
            ProcStmt::Return(ret_opt) => {
                let ret_val = match ret_opt {
                    Some(ret_e) => {
                        let v = self.eval_expr(ret_e, st, &cur_pc);
                        Some((v, ret_e.val_ty()))
                    }
                    None => None,
                };
                self.handle_return_value(st, &cur_pc, ret_val, None);
            }
        }
    }

    fn handle_return_value(
        &mut self,
        st: &mut SymState,
        cur_pc: &str,
        ret_val: Option<(String, ProcValTy)>,
        call_ret_callee: Option<&str>,
    ) {
        if !self.inline_stack.is_empty() {
            self.check_all_outs_initialized_on_return(cur_pc, st);
            if cur_pc != "false" {
                let mut ret_st = st.clone();
                ret_st.pc = cur_pc.to_string();
                let r_sym = ret_val.map(|(s, _)| s);
                self.inline_stack
                    .last_mut()
                    .expect("non-empty inline_stack")
                    .returns
                    .push((ret_st, r_sym));
            }
            st.pc = "false".to_string();
            return;
        }
        if let Some(ref mut rps) = self.probe_return_paths {
            let idx = rps.len();
            if let Some(callee) = call_ret_callee {
                rps.push((format!("return_call#{idx}:{callee}"), cur_pc.to_string()));
            } else {
                rps.push((format!("return#{idx}"), cur_pc.to_string()));
            }
        }
        self.check_all_outs_initialized_on_return(cur_pc, st);
        if let Some(proc_def) = self.proc_def {
            match (ret_val, proc_def.ret_ty) {
                (Some((r_val, r_ty)), ProcRetTy::Scalar(_)) => {
                    if let Some(ens) = &proc_def.ensures {
                        let mut ens_st = st.clone();
                        ens_st.vars.insert("result".to_string(), (r_val, r_ty));
                        let prev_old = self
                            .eval_old_state
                            .replace(self.proc_entry_st.clone().expect("proc_entry_st"));
                        let ens_ok = self.eval_expr(ens, &ens_st, cur_pc);
                        self.eval_old_state = prev_old;
                        self.record_violation(cur_pc, "ensures_postcondition", &smt_not(&ens_ok));
                    }
                }
                (None, ProcRetTy::Void) => {
                    if let Some(ens) = &proc_def.ensures {
                        let prev_old = self
                            .eval_old_state
                            .replace(self.proc_entry_st.clone().expect("proc_entry_st"));
                        let ens_ok = self.eval_expr(ens, st, cur_pc);
                        self.eval_old_state = prev_old;
                        self.record_violation(cur_pc, "ensures_postcondition", &smt_not(&ens_ok));
                    }
                }
                _ => unreachable!(),
            }
        }
        st.pc = "false".to_string();
    }

    fn inline_callee(
        &mut self,
        callee_def: &HostProcDef,
        mut entry_st: SymState,
        active_pc: &str,
    ) -> Option<(SymState, Option<String>)> {
        if active_pc == "false" {
            return None;
        }
        entry_st.pc = active_pc.to_string();
        let saved_loop_stack = std::mem::take(&mut self.loop_stack);
        self.inline_stack.push(InlineCallFrame {
            returns: Vec::new(),
        });
        self.exec_block(&callee_def.body, &mut entry_st);
        let mut frame = self.inline_stack.pop().expect("balanced inline_stack");
        self.loop_stack = saved_loop_stack;

        if entry_st.pc != "false" {
            match callee_def.ret_ty {
                ProcRetTy::Void => {
                    self.check_all_outs_initialized_on_return(&entry_st.pc, &entry_st);
                    frame.returns.push((entry_st, None));
                }
                ProcRetTy::Scalar(_) => {
                    self.record_violation(
                        &entry_st.pc,
                        format!("missing_return_path:{}", callee_def.name),
                        "true",
                    );
                }
            }
        }

        let mut iter = frame.returns.into_iter();
        let (mut acc_st, mut acc_ret) = iter.next()?;
        let ret_sort = match callee_def.ret_ty {
            ProcRetTy::Scalar(rty) => Some(smt_val_sort(rty)),
            ProcRetTy::Void => None,
        };
        for (next_st, next_ret) in iter {
            let cond = next_st.pc.clone();
            acc_st = self.merge_states(&cond, &next_st, &acc_st);
            if let (Some(sort), Some(nr), Some(ar)) = (ret_sort, next_ret, acc_ret.take()) {
                if nr == ar {
                    acc_ret = Some(nr);
                } else {
                    acc_ret = Some(self.bind_def("inl_ret", sort, &format!("(ite {cond} {nr} {ar})")));
                }
            }
        }
        Some((acc_st, acc_ret))
    }
}

fn collect_modified_targets(
    spec: &HostSpecModule,
    stmts: &[ProcStmt],
    vars: &mut BTreeSet<String>,
    outs: &mut BTreeSet<String>,
    cols: &mut BTreeSet<String>,
    fks: &mut BTreeSet<(String, String)>,
    slices: &mut BTreeSet<String>,
) {
    for s in stmts {
        match s {
            ProcStmt::SetVar { name, .. } => {
                vars.insert(name.clone());
            }
            ProcStmt::SetOut { name, .. } => {
                outs.insert(name.clone());
            }
            ProcStmt::SetCol { col, .. } => {
                cols.insert(col.clone());
            }
            ProcStmt::SetFk {
                fk_table, field, ..
            } => {
                fks.insert((fk_table.clone(), field.clone()));
            }
            ProcStmt::SetSlice { slice_param, .. }
            | ProcStmt::WriteBytes { slice_param, .. } => {
                slices.insert(slice_param.clone());
            }
            ProcStmt::CopySlice { dst_param, .. } | ProcStmt::FillSlice { dst_param, .. } => {
                slices.insert(dst_param.clone());
            }
            ProcStmt::Call {
                assign,
                callee,
                args,
            } => {
                match assign {
                    Some(CallAssignKind::SetVar { name, .. }) => {
                        vars.insert(name.clone());
                    }
                    Some(CallAssignKind::SetOut { name, .. }) => {
                        outs.insert(name.clone());
                    }
                    _ => {}
                }
                for a in args {
                    if let ProcCallArg::OutTarget {
                        name,
                        is_caller_out,
                        ..
                    } = a
                    {
                        if *is_caller_out {
                            outs.insert(name.clone());
                        } else {
                            vars.insert(name.clone());
                        }
                    }
                }
                if let Some(cdef) = spec
                    .single_owner
                    .as_ref()
                    .and_then(|so| so.procs.iter().find(|p| &p.name == callee))
                {
                    for wc in &cdef.writes {
                        cols.insert(wc.clone());
                    }
                    for wf in &cdef.fk_writes {
                        fks.insert(wf.clone());
                    }
                    for (cp, arg) in cdef.params.iter().zip(args.iter()) {
                        if let (
                            ProcParamTy::MutSlice { .. },
                            ProcCallArg::SliceVar { param_name, .. },
                        ) = (&cp.ty, arg)
                        {
                            slices.insert(param_name.clone());
                        }
                    }
                }
            }
            ProcStmt::When { body, .. } | ProcStmt::For { body, .. } => {
                collect_modified_targets(spec, body, vars, outs, cols, fks, slices);
            }
            ProcStmt::IfStmt {
                then_body,
                else_body,
                ..
            } => {
                collect_modified_targets(spec, then_body, vars, outs, cols, fks, slices);
                collect_modified_targets(spec, else_body, vars, outs, cols, fks, slices);
            }
            ProcStmt::Let { .. }
            | ProcStmt::VarDecl { .. }
            | ProcStmt::Break
            | ProcStmt::Continue
            | ProcStmt::Return(_)
            | ProcStmt::Assert(_) => {}
        }
    }
}

pub(super) fn init_proc_vc<'a>(
    spec: &'a HostSpecModule,
    proc_def: &'a HostProcDef,
) -> (VcBuilder<'a>, SymState, Vec<String>) {
    let mut vc = VcBuilder {
        spec,
        proc_def: Some(proc_def),
        decls: String::with_capacity(4096),
        seq: 0,
        uses_fp: matches!(proc_def.ret_ty, ProcRetTy::Scalar(t) if t.is_float()),
        obligations: Vec::new(),
        probe_return_paths: None,
        probe_writes: None,
        law_assert_pcs: None,
        inductive_loop_depth: 0,
        assume_finite_pure_float_ret: false,
        pure_call_log: Vec::new(),
        arr_bases: BTreeMap::new(),
        slice_range_defs: BTreeMap::new(),
        slice_range_deps: BTreeMap::new(),
        instantiated_slice_reads: BTreeSet::new(),
        trusted_fk_bases: BTreeSet::new(),
        trusted_domain_bases: BTreeSet::new(),
        trusted_range_bases: BTreeSet::new(),
        loop_stack: Vec::new(),
        law_unroll_k: None,
        inline_stack: Vec::new(),
        proc_entry_st: None,
        eval_old_state: None,
    };

    let target_tbl = spec
        .single_owner
        .as_ref()
        .and_then(|so| spec.find_table(&so.target_table))
        .unwrap_or(&spec.table);
    if target_tbl.dynamic_cap {
        vc.decls
            .push_str("(declare-const sym_table_cap (_ BitVec 32))\n");
    } else {
        let _ = writeln!(
            vc.decls,
            "(define-fun sym_table_cap () (_ BitVec 32) #x{:08x})",
            target_tbl.cap as u32
        );
    }

    let mut st = SymState {
        pc: "true".to_string(),
        vars: BTreeMap::new(),
        outs: BTreeMap::new(),
        cols: BTreeMap::new(),
        fks: BTreeMap::new(),
        slices: BTreeMap::new(),
    };
    st.vars.insert(
        "table_cap".to_string(),
        ("sym_table_cap".to_string(), ProcValTy::Scalar(HostScalarTy::U32)),
    );

    let mut model_vars = vec!["sym_table_cap".to_string()];

    for p in &proc_def.params {
        match &p.ty {
            ProcParamTy::Scalar(ty) => {
                if ty.is_float() {
                    vc.uses_fp = true;
                }
                let sym = format!("param_{}", p.name);
                let _ = writeln!(vc.decls, "(declare-const {sym} {})", smt_val_sort(*ty));
                if ty.is_float() {
                    let _ = writeln!(
                        vc.decls,
                        "(assert (and (not (fp.isNaN {sym})) (not (fp.isInfinite {sym}))))"
                    );
                }
                model_vars.push(sym.clone());
                st.vars.insert(p.name.clone(), (sym, *ty));
            }
            ProcParamTy::OutScalar(ty) => {
                let uninit = vc.declare_sym_val(&format!("uninit_out_{}", p.name), *ty);
                st.outs
                    .insert(p.name.clone(), (uninit, *ty, "false".to_string()));
            }
            ProcParamTy::Slice { elem, .. } | ProcParamTy::MutSlice { elem, .. } => {
                let sym = format!("slice0_{}", p.name);
                let _ = writeln!(
                    vc.decls,
                    "(declare-const {sym} (Array (_ BitVec 32) {}))",
                    smt_sort(*elem)
                );
                if elem.is_float() {
                    vc.uses_fp = true;
                }
                st.slices.insert(p.name.clone(), (sym, *elem));
            }
        }
    }

    for cname in proc_def.reads.iter().chain(proc_def.writes.iter()) {
        let fd = target_tbl.find_field(cname).unwrap();
        let HostFieldTy::Scalar(cty) = fd.ty else {
            unreachable!()
        };
        if cty.is_float() {
            vc.uses_fp = true;
        }
        let arr = format!("col0_{cname}");
        let _ = writeln!(
            vc.decls,
            "(declare-const {arr} (Array (_ BitVec 32) {}))",
            smt_sort(cty)
        );
        vc.arr_bases.insert(arr.clone(), BTreeSet::from([arr.clone()]));
        if fd.fk_target.is_some() {
            vc.trusted_fk_bases.insert(arr.clone());
        }
        if fd.domain.is_some() {
            vc.trusted_domain_bases.insert(arr.clone());
        }
        if fd.has_range() {
            vc.trusted_range_bases.insert(arr.clone());
        }
        st.cols.insert(cname.clone(), (arr, cty));
    }

    for (ft_nm, fld_nm) in proc_def.fk_reads.iter().chain(proc_def.fk_writes.iter()) {
        let ft = spec.find_foreign_table(ft_nm).unwrap();
        let ff = ft.find_field(fld_nm).unwrap();
        if ff.ty.is_float() {
            vc.uses_fp = true;
        }
        let arr = format!("fk0_{}_{ft_nm}_{fld_nm}", ft_nm.len());
        let _ = writeln!(
            vc.decls,
            "(declare-const {arr} (Array (_ BitVec 32) {}))",
            smt_sort(ff.ty)
        );
        st.fks
            .insert((ft_nm.clone(), fld_nm.clone()), (arr, ff.ty));
    }

    (vc, st, model_vars)
}

pub fn prove_host_proc_smt(
    spec: &HostSpecModule,
    proc_def: &HostProcDef,
) -> Result<HostObligationResult, String> {
    let t0 = Instant::now();
    let (mut vc, mut st, model_vars) = init_proc_vc(spec, proc_def);

    if let Some(req) = &proc_def.requires {
        let req_s = vc.eval_expr(req, &st, "true");
        st.pc = vc.bind_def("pc_req", "Bool", &req_s);
        let vac_logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
        let vac_query = format!(
            "(set-logic {vac_logic})\n{}(assert {})\n(check-sat)\n",
            vc.decls, st.pc
        );
        match check_smtlib2_satisfiable(&vac_query) {
            SmtProofOutcome::SatCounterexample { .. } => {}
            SmtProofOutcome::UnsatProved { .. } => {
                return Ok(HostObligationResult {
                    name: format!("proc:{}", proc_def.name),
                    proved: false,
                    solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    detail: "VACUOUS_PRECONDITION: requires is unsatisfiable (contradictory)"
                        .to_string(),
                });
            }
            SmtProofOutcome::SolverUnavailable => {
                return Err("vacuity check unavailable: no SMT solver found".to_string());
            }
            SmtProofOutcome::SolverError { solver, detail } => {
                return Err(format!("vacuity check failed ({solver}): {detail}"));
            }
        }
    }

    vc.proc_entry_st = Some(st.clone());
    vc.exec_block(&proc_def.body, &mut st);
    if st.pc != "false" {
        let fallthrough_pc = st.pc.clone();
        match proc_def.ret_ty {
            ProcRetTy::Void => {
                vc.check_all_outs_initialized_on_return(&fallthrough_pc, &st);
                if let Some(ens) = &proc_def.ensures {
                    let prev_old = vc
                        .eval_old_state
                        .replace(vc.proc_entry_st.clone().expect("proc_entry_st"));
                    let ens_ok = vc.eval_expr(ens, &st, &fallthrough_pc);
                    vc.eval_old_state = prev_old;
                    vc.record_violation(&fallthrough_pc, "ensures_postcondition", &smt_not(&ens_ok));
                }
            }
            ProcRetTy::Scalar(_) => {
                vc.record_violation(&fallthrough_pc, "missing_return_path", "true");
            }
        }
    }

    let logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
    let n_obs = vc.obligations.len();
    if n_obs == 0 {
        return Ok(HostObligationResult {
            name: format!("proc:{}", proc_def.name),
            proved: true,
            solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!("unsat ({logic}, 0 obligations)"),
        });
    }

    let all_viols: Vec<String> = vc.obligations.iter().map(|(_, s)| s.clone()).collect();
    let disj = if all_viols.len() == 1 {
        all_viols[0].clone()
    } else {
        format!("(or {})", all_viols.join(" "))
    };
    let full_query = format!("(set-logic {logic})\n{}(assert {disj})\n(check-sat)\n", vc.decls);

    match run_smtlib2_query(&full_query) {
        SmtProofOutcome::UnsatProved { solver } => Ok(HostObligationResult {
            name: format!("proc:{}", proc_def.name),
            proved: true,
            solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!(
                "unsat ({solver} {logic}, {n_obs} safety/postcondition obligations proved)"
            ),
        }),
        SmtProofOutcome::SatCounterexample { .. } => {
            for (label, sym) in vc.obligations.iter().rev() {
                let get_vals = if model_vars.is_empty() {
                    String::new()
                } else {
                    format!("(get-value ({}))\n", model_vars.join(" "))
                };
                let pin_q = format!(
                    "(set-option :produce-models true)\n(set-logic {logic})\n{}(assert {sym})\n(check-sat)\n{get_vals}",
                    vc.decls
                );
                if let SmtProofOutcome::SatCounterexample { model, .. } = run_smtlib2_query(&pin_q)
                {
                    let flat_model = flatten_model(&model);
                    return Ok(HostObligationResult {
                        name: format!("proc:{}", proc_def.name),
                        proved: false,
                        solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        detail: format!("COUNTEREXAMPLE [{label}]: {flat_model}"),
                    });
                }
            }
            Ok(HostObligationResult {
                name: format!("proc:{}", proc_def.name),
                proved: false,
                solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "sat (safety or postcondition violated)".to_string(),
            })
        }
        SmtProofOutcome::SolverUnavailable => {
            Err("SMT solver (bitwuzla/z3) unavailable".to_string())
        }
        SmtProofOutcome::SolverError { solver, detail } => Err(format!(
            "SMT solver `{solver}` error on `{}`: {detail}",
            proc_def.name
        )),
    }
}

pub(super) fn init_law_vc<'a>(
    spec: &'a HostSpecModule,
    law_def: &'a HostLawDef,
) -> (VcBuilder<'a>, SymState, Vec<String>) {
    let mut vc = VcBuilder {
        spec,
        proc_def: None,
        decls: String::with_capacity(8192),
        seq: 0,
        uses_fp: false,
        obligations: Vec::new(),
        probe_return_paths: None,
        probe_writes: None,
        law_assert_pcs: None,
        inductive_loop_depth: 0,
        assume_finite_pure_float_ret: false,
        pure_call_log: Vec::new(),
        arr_bases: BTreeMap::new(),
        slice_range_defs: BTreeMap::new(),
        slice_range_deps: BTreeMap::new(),
        instantiated_slice_reads: BTreeSet::new(),
        trusted_fk_bases: BTreeSet::new(),
        trusted_domain_bases: BTreeSet::new(),
        trusted_range_bases: BTreeSet::new(),
        loop_stack: Vec::new(),
        law_unroll_k: Some(law_def.unroll),
        inline_stack: Vec::new(),
        proc_entry_st: None,
        eval_old_state: None,
    };

    let target_tbl = spec
        .single_owner
        .as_ref()
        .and_then(|so| spec.find_table(&so.target_table))
        .unwrap_or(&spec.table);
    if target_tbl.dynamic_cap {
        vc.decls
            .push_str("(declare-const sym_table_cap (_ BitVec 32))\n");
    } else {
        let _ = writeln!(
            vc.decls,
            "(define-fun sym_table_cap () (_ BitVec 32) #x{:08x})",
            target_tbl.cap as u32
        );
    }

    let mut st = SymState {
        pc: "true".to_string(),
        vars: BTreeMap::new(),
        outs: BTreeMap::new(),
        cols: BTreeMap::new(),
        fks: BTreeMap::new(),
        slices: BTreeMap::new(),
    };
    st.vars.insert(
        "table_cap".to_string(),
        (
            "sym_table_cap".to_string(),
            ProcValTy::Scalar(HostScalarTy::U32),
        ),
    );
    let mut model_vars = vec!["sym_table_cap".to_string()];

    for p in &law_def.params {
        match &p.ty {
            ProcParamTy::Scalar(ty) => {
                if ty.is_float() {
                    vc.uses_fp = true;
                }
                let sym = format!("param_{}", p.name);
                let _ = writeln!(vc.decls, "(declare-const {sym} {})", smt_val_sort(*ty));
                if ty.is_float() {
                    let _ = writeln!(
                        vc.decls,
                        "(assert (and (not (fp.isNaN {sym})) (not (fp.isInfinite {sym}))))"
                    );
                }
                model_vars.push(sym.clone());
                st.vars.insert(p.name.clone(), (sym, *ty));
            }
            ProcParamTy::OutScalar(_) => unreachable!("laws cannot have out params"),
            ProcParamTy::Slice { elem, .. } | ProcParamTy::MutSlice { elem, .. } => {
                let sym = format!("slice0_{}", p.name);
                let _ = writeln!(
                    vc.decls,
                    "(declare-const {sym} (Array (_ BitVec 32) {}))",
                    smt_sort(*elem)
                );
                if elem.is_float() {
                    vc.uses_fp = true;
                }
                st.slices.insert(p.name.clone(), (sym, *elem));
            }
        }
    }

    for sb in &law_def.slice_bufs {
        let cap_lit = format!("#x{:08x}", sb.cap);
        st.vars.insert(
            sb.cap_var.clone(),
            (cap_lit, ProcValTy::Scalar(HostScalarTy::U32)),
        );
        let sym = format!("buf0_{}", sb.name);
        let _ = writeln!(
            vc.decls,
            "(declare-const {sym} (Array (_ BitVec 32) {}))",
            smt_sort(sb.elem_ty)
        );
        if sb.elem_ty.is_float() {
            vc.uses_fp = true;
        }
        st.slices.insert(sb.name.clone(), (sym, sb.elem_ty));
    }

    if !target_tbl.is_empty() {
        for fd in &target_tbl.fields {
            let HostFieldTy::Scalar(cty) = fd.ty else {
                continue;
            };
            if cty.is_float() {
                vc.uses_fp = true;
            }
            let arr = format!("col0_{}", fd.name);
            let _ = writeln!(
                vc.decls,
                "(declare-const {arr} (Array (_ BitVec 32) {}))",
                smt_sort(cty)
            );
            vc.arr_bases
                .insert(arr.clone(), BTreeSet::from([arr.clone()]));
            if fd.fk_target.is_some() {
                vc.trusted_fk_bases.insert(arr.clone());
            }
            if fd.domain.is_some() {
                vc.trusted_domain_bases.insert(arr.clone());
            }
            if fd.has_range() {
                vc.trusted_range_bases.insert(arr.clone());
            }
            st.cols.insert(fd.name.clone(), (arr, cty));
        }
    }

    for ft in &spec.foreign_tables {
        for ff in &ft.fields {
            if ff.ty.is_float() {
                vc.uses_fp = true;
            }
            let arr = format!("fk0_{}_{}_{}", ft.name.len(), ft.name, ff.name);
            let _ = writeln!(
                vc.decls,
                "(declare-const {arr} (Array (_ BitVec 32) {}))",
                smt_sort(ff.ty)
            );
            st.fks.insert((ft.name.clone(), ff.name.clone()), (arr, ff.ty));
        }
    }

    (vc, st, model_vars)
}

pub fn prove_host_law_smt(
    spec: &HostSpecModule,
    law_def: &HostLawDef,
) -> Result<HostObligationResult, String> {
    let t0 = Instant::now();
    let (mut vc, mut st, model_vars) = init_law_vc(spec, law_def);

    if let Some(req) = &law_def.requires {
        let req_s = vc.eval_expr(req, &st, "true");
        st.pc = vc.bind_def("pc_req", "Bool", &req_s);
        let vac_logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
        let vac_query = format!(
            "(set-logic {vac_logic})\n{}(assert {})\n(check-sat)\n",
            vc.decls, st.pc
        );
        match check_smtlib2_satisfiable(&vac_query) {
            SmtProofOutcome::SatCounterexample { .. } => {}
            SmtProofOutcome::UnsatProved { .. } => {
                return Ok(HostObligationResult {
                    name: format!("law:{}", law_def.name),
                    proved: false,
                    solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    detail: "VACUOUS_PRECONDITION: law requires is unsatisfiable (contradictory)"
                        .to_string(),
                });
            }
            SmtProofOutcome::SolverUnavailable => {
                return Err("vacuity check unavailable: no SMT solver found".to_string());
            }
            SmtProofOutcome::SolverError { solver, detail } => {
                return Err(format!("vacuity check failed ({solver}): {detail}"));
            }
        }
    }

    vc.exec_block(&law_def.body, &mut st);

    let logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
    let n_obs = vc.obligations.len();
    if n_obs == 0 {
        return Ok(HostObligationResult {
            name: format!("law:{}", law_def.name),
            proved: true,
            solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!("unsat ({logic}, 0 obligations)"),
        });
    }

    let all_viols: Vec<String> = vc.obligations.iter().map(|(_, s)| s.clone()).collect();
    let disj = if all_viols.len() == 1 {
        all_viols[0].clone()
    } else {
        format!("(or {})", all_viols.join(" "))
    };
    let full_query = format!("(set-logic {logic})\n{}(assert {disj})\n(check-sat)\n", vc.decls);

    match run_smtlib2_query(&full_query) {
        SmtProofOutcome::UnsatProved { solver } => Ok(HostObligationResult {
            name: format!("law:{}", law_def.name),
            proved: true,
            solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!(
                "unsat ({solver} {logic}, unroll={}, {n_obs} law/safety obligations proved)",
                law_def.unroll
            ),
        }),
        SmtProofOutcome::SatCounterexample { .. } => {
            for (label, sym) in vc.obligations.iter().rev() {
                let get_vals = if model_vars.is_empty() {
                    String::new()
                } else {
                    format!("(get-value ({}))\n", model_vars.join(" "))
                };
                let pin_q = format!(
                    "(set-option :produce-models true)\n(set-logic {logic})\n{}(assert {sym})\n(check-sat)\n{get_vals}",
                    vc.decls
                );
                if let SmtProofOutcome::SatCounterexample { model, .. } = run_smtlib2_query(&pin_q)
                {
                    let flat_model = flatten_model(&model);
                    return Ok(HostObligationResult {
                        name: format!("law:{}", law_def.name),
                        proved: false,
                        solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        detail: format!("COUNTEREXAMPLE [{label}]: {flat_model}"),
                    });
                }
            }
            Ok(HostObligationResult {
                name: format!("law:{}", law_def.name),
                proved: false,
                solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "sat (law assertion or unroll bound violated)".to_string(),
            })
        }
        SmtProofOutcome::SolverUnavailable => {
            Err("SMT solver (bitwuzla/z3) unavailable".to_string())
        }
        SmtProofOutcome::SolverError { solver, detail } => Err(format!(
            "SMT solver `{solver}` error on law `{}`: {detail}",
            law_def.name
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_spec::host_proto::load_host_spec_sexp;

    #[test]
    fn host_law_inlines_calls_and_catches_functional_bug() {
        let make_spec = |buggy: bool| {
            let op = if buggy { "!=" } else { "==" };
            format!(
                r#"
(host_spec law_kv_mini
  (context pure (forbid alloc lock syscall))
  (single_owner
    (proc put_kv
      (ctx pure)
      (params (buf (mut_slice u8 len)) (len u32) (k u8) (v u8))
      (returns void)
      (requires {{ len == 4 }})
      (set_slice buf 0 k)
      (set_slice buf 1 v))
    (proc get_kv
      (ctx pure)
      (params (buf (slice u8 len)) (len u32) (k u8) (out_v (out u8)))
      (returns bool)
      (requires {{ len == 4 }})
      (set_out out_v 0)
      (when {{ buf[0] {op} k }}
        (set_out out_v {{ buf[1] }})
        (return true))
      (return false))
    (law put_get_roundtrip
      (unroll 2)
      (params (k u8) (v u8))
      (slice_buf buf u8 4)
      (call put_kv buf 4 k v)
      (var got u8 0)
      (let ok bool {{ get_kv(buf, 4, k, got) }})
      (assert {{ ok && got == v }}))))
"#
            )
        };
        let good = load_host_spec_sexp(&make_spec(false)).expect("parse good");
        let rep_good = crate::host_proto_smt::prove_host_protocol_smt(&good).expect("prove good");
        assert!(rep_good.all_proved, "expected good law proved: {rep_good:?}");

        let bad = load_host_spec_sexp(&make_spec(true)).expect("parse bad");
        let rep_bad = crate::host_proto_smt::prove_host_protocol_smt(&bad).expect("prove bad");
        assert!(!rep_bad.all_proved, "expected buggy law rejected");
        let law_ob = rep_bad
            .obligations
            .iter()
            .find(|o| o.name == "law:put_get_roundtrip")
            .expect("law obligation");
        assert!(!law_ob.proved);
        assert!(law_ob.detail.contains("COUNTEREXAMPLE [law_assertion]"));
    }

    #[test]
    fn kv_page_laws_kill_functional_mutations() {
        let src = include_str!("../../../../examples/erminea_kv/spec/kv_page.spec.ermn");
        let base = load_host_spec_sexp(src).expect("parse kv_page");
        let rep = crate::host_proto_smt::prove_host_protocol_smt(&base).expect("prove kv_page");
        assert!(rep.all_proved, "expected kv_page base spec proved: {rep:?}");

        let mutations = [
            (
                "M1a_delete_skip_shift",
                "      (let tail_cnt u32 { (slot_count - found_idx) - 1 })",
                "      (let tail_cnt u32 0)",
            ),
            (
                "M2_put_forget_free_end",
                "        (write_u16_le page 6 { to_u16(new_off) })\n        (write_u32_le page 12 lsn)\n        (return ST_OK))",
                "        (write_u32_le page 12 lsn)\n        (return ST_OK))",
            ),
            (
                "M3_put_swap_key_val",
                "        (copy_slice page new_off key 0 key_len)\n        (copy_slice page { new_off + key_len } val 0 val_len)",
                "        (copy_slice page new_off val 0 val_len)\n        (copy_slice page { new_off + val_len } key 0 key_len)",
            ),
            (
                "M4a_key_eq_drop_i",
                "(when { read_u8(page, rec_off + i) != read_u8(key, i) } (return false))",
                "(when { read_u8(page, rec_off) != read_u8(key, i) } (return false))",
            ),
        ];
        for (name, old, new) in mutations {
            assert_eq!(src.matches(old).count(), 1, "mutation target `{name}`");
            let msrc = src.replace(old, new);
            let mspec = load_host_spec_sexp(&msrc).expect("parse mutated kv_page");
            let mrep =
                crate::host_proto_smt::prove_host_protocol_smt(&mspec).expect("prove mutated");
            assert!(
                !mrep.all_proved,
                "expected mutation `{name}` to be rejected by kv_page laws"
            );
        }
    }

    #[test]
    fn cond_definite_assignment_and_pure_helper_in_ensures() {
        let src = r#"
(host_spec cond_ens_test
  (table T (cap 1) (field x u8 (class cold)))
  (context pure (forbid alloc lock syscall))
  (single_owner
    (target T)
    (proc bucket_base
      (ctx pure)
      (params (n u32))
      (returns u32)
      (requires { n >= 1 && n <= 100 })
      (ensures  { (n <= 10 ==> result == 10) && (n > 10 ==> result == 20) })
      (cond
        ({ n <= 10 } (return 10))
        (else        (return 20))))

    (proc classify_cond
      (ctx pure)
      (params (n u32) (out_tag (out u32)))
      (returns u32)
      (requires { n >= 1 && n <= 100 })
      (ensures  { result == bucket_base(n) && out_tag <= 2 })
      (cond
        ({ n <= 10 } (set_out out_tag 1) (return 10))
        ({ n <= 50 } (set_out out_tag 2) (return 20))
        (else        (set_out out_tag 0) (return 20))))

    (proc caller_theorem
      (ctx pure)
      (params (n u32))
      (returns u8)
      (requires { n >= 1 && n <= 100 })
      (ensures  { result == 1 })
      (var tg u32 0)
      (let b u32 { classify_cond(n, tg) })
      (when { n <= 10 && b == 10 && tg <= 2 } (return 1))
      (when { n > 10 && b == 20 && tg <= 2 } (return 1))
      (return 0))))
"#;
        let spec = load_host_spec_sexp(src).expect("parse spec");
        let procs = &spec.single_owner.as_ref().unwrap().procs;
        for p in procs {
            let res = prove_host_proc_smt(&spec, p).expect("prove proc");
            assert!(res.proved, "proc `{}` failed: {}", p.name, res.detail);
        }
    }

    #[test]
    fn vacuous_precondition_is_rejected() {
        let src = r#"
(host_spec vac_test
  (table T (cap 4) (field x u32 (class hot)))
  (context pure (forbid alloc lock syscall))
  (single_owner
    (target T)
    (proc impossible
      (ctx pure)
      (params (n u32))
      (returns u32)
      (requires { n > 10 && n < 5 })
      (ensures  { result == 999 })
      (return 0))))
"#;
        let spec = load_host_spec_sexp(src).expect("parse spec");
        let p = &spec.single_owner.as_ref().unwrap().procs[0];
        let res = prove_host_proc_smt(&spec, p).expect("run prover");
        assert!(!res.proved, "vacuous proc must fail proof");
        assert!(res.detail.contains("VACUOUS_PRECONDITION"), "got: {}", res.detail);
    }

    #[test]
    fn f32_nan_non_vacuity_and_untouched_fk_preservation() {
        let src_nan = r#"
(host_spec nan_nonvacuity
  (table T (cap 4) (field vals f32 (class hot)))
  (context pure (forbid alloc lock syscall))
  (single_owner
    (target T)
    (proc noop_callee (ctx pure) (params (n u32)) (returns u32) (return n))
    (proc callee_f32 (ctx pure) (params (v f32)) (returns u32) (return 0))
    (proc write_nan_read (ctx pure) (write vals) (params (i u32)) (returns f32)
      (requires { i < 4 })
      (ensures  { result == 42.0 })
      (set_col vals i { 0.0 / 0.0 })
      (let y f32 { vals[i] })
      (return y))
    (proc caller_nan (ctx pure) (params (dummy u32)) (returns u32)
      (return { callee_f32(0.0 / 0.0) }))
    (proc write_nan_then_loop (ctx pure) (write vals) (params (n u32)) (returns u32)
      (ensures { 1 == 2 })
      (set_col vals 0 { 0.0 / 0.0 })
      (for i 0 1 (invariant { i <= 1 }) (set_col vals 1 { 1.0 }))
      (return 0))
    (proc write_nan_then_call (ctx pure) (write vals) (params (n u32)) (returns u32)
      (ensures { 1 == 2 })
      (set_col vals 0 { 0.0 / 0.0 })
      (let t u32 { noop_callee(n) })
      (return t))
    (proc refl (ctx pure) (read vals) (returns u32)
      (ensures { result == 1 })
      (return { if vals[0] == vals[0] { 1 } else { 0 } }))))
"#;
        let spec = load_host_spec_sexp(src_nan).expect("parse nan_nonvacuity");
        let procs = &spec.single_owner.as_ref().unwrap().procs;
        assert!(!prove_host_proc_smt(&spec, &procs[2]).expect("write_nan_read").proved);
        let arg_res = prove_host_proc_smt(&spec, &procs[3]).expect("caller_nan");
        assert!(!arg_res.proved && arg_res.detail.contains("f32_arg_finite"));
        assert!(!prove_host_proc_smt(&spec, &procs[4]).expect("write_nan_then_loop").proved);
        assert!(!prove_host_proc_smt(&spec, &procs[5]).expect("write_nan_then_call").proved);
        assert!(!prove_host_proc_smt(&spec, &procs[6]).expect("refl").proved);

        let fk_src = r#"
        (host_spec fk_survive
          (foreign_table Nodes (cap 8) (field val u32))
          (table T (cap 4) (field parent u32 (fk Nodes)))
          (context rt (forbid alloc lock syscall))
          (single_owner (target T)
            (proc touch_and_read_other (ctx rt)
              (write parent)
              (fk_read (Nodes val))
              (returns u32)
              (set_col parent 0 1)
              (let p u32 { parent[2] })
              (return { Nodes.val[p] }))))
        "#;
        let fspec = load_host_spec_sexp(fk_src).expect("parse fk_survive");
        assert!(
            prove_host_proc_smt(&fspec, &fspec.single_owner.as_ref().unwrap().procs[0])
                .expect("touch_and_read_other")
                .proved
        );
    }

    #[test]
    fn rejects_slice_len_forgery_and_nonvacuous_f32_overflow_and_slice_nan() {
        let forgery_src = r#"
        (host_spec slice_forgery_demo
          (context rt (forbid alloc))
          (single_owner
            (proc callee (ctx rt)
              (params (buf (slice u8 len)) (len u32))
              (returns u8)
              (requires { len > 0 })
              (return { buf[len - 1] }))
            (proc caller (ctx rt)
              (params (buf (slice u8 len)) (len u32))
              (returns u8)
              (requires { len > 0 })
              (return { callee(buf, len + 1) }))))
        "#;
        let fspec = load_host_spec_sexp(forgery_src).expect("parse slice forgery spec");
        let caller = &fspec.single_owner.as_ref().unwrap().procs[1];
        let fres = prove_host_proc_smt(&fspec, caller).expect("run prover");
        assert!(!fres.proved, "forged callee slice len > caller len must fail SMT");

        let overflow_src = r#"
        (host_spec f32_nonvacuous_demo
          (table T (cap 4) (field x u32))
          (context rt (forbid alloc))
          (single_owner (target T)
            (proc make_inf (ctx rt) (returns f32)
              (return { 1.0e25 * 1.0e25 }))
            (proc use_inf (ctx rt) (write x) (returns u32)
              (let v f32 { make_inf() })
              (set_col x 99 1)
              (return 0))
            (proc use_slice_nan (ctx rt) (write x)
              (params (buf (slice f32 n)) (n u32))
              (returns u32)
              (requires { n > 0 })
              (let v f32 { buf[0] })
              (set_col x 99 1)
              (return 0))))
        "#;
        let ospec = load_host_spec_sexp(overflow_src).expect("parse f32 nonvacuous spec");
        let procs = &ospec.single_owner.as_ref().unwrap().procs;
        assert!(
            !prove_host_proc_smt(&ospec, &procs[1]).expect("prove use_inf").proved,
            "callee f32 overflow must not make OOB write vacuously prove"
        );
        assert!(
            !prove_host_proc_smt(&ospec, &procs[2]).expect("prove use_slice_nan").proved,
            "untrusted f32 slice NaN must not make OOB write vacuously prove"
        );
    }

    #[test]
    fn proves_coexisting_protocol_and_single_owner_against_target_table() {
        let src = r#"
        (host_spec coexist_target_demo
          (table Ring (cap 4) (field slot_data u32))
          (table State (cap 64) (field score u32))
          (context rt (forbid alloc lock syscall))
          (protocol RingProto (target Ring)
            (proof_slots 2)
            (states Free Busy)
            (init Free)
            (step push (ctx rt) (from Free) (to Busy) (write slot_data))
            (step pop (ctx rt) (from Busy) (to Free) (read slot_data)))
          (single_owner (target State)
            (proc write_row_32 (ctx rt) (write score) (params (i u32)) (returns u32)
              (requires { i < 64 })
              (set_col score i 7)
              (return 7))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse coexist spec");
        let rep = crate::host_proto_smt::prove_host_protocol_smt(&spec).expect("prove coexist");
        assert!(rep.all_proved, "expected target_table State(64) to prove: {rep:?}");
        let sched = erminea_spec::host_proto::load_host_schedule_sexp(
            "(host_schedule s (layout State (mode soa)))",
        )
        .expect("parse coexist sched");
        let hdr = erminea_ir::host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
        assert!(hdr.contains("coexist_target_demo_proc_write_row_32"));
    }

    #[test]
    fn call_violated_requires_with_contradictory_ensures_is_not_vacuous() {
        let src = r#"
        (host_spec call_vacuity_regression
          (table T (cap 4) (field x u32))
          (context rt (forbid alloc lock syscall))
          (single_owner (target T)
            (proc guarded_callee (ctx rt)
              (params (n u32))
              (returns u32)
              (requires { n < 10 })
              (ensures  { result == 7 })
              (return 7))
            (proc bad_caller (ctx rt)
              (write x)
              (params (n u32))
              (returns u32)
              (ensures  { result == 999 })
              (let v u32 { guarded_callee(n) })
              (set_col x 99 v)
              (return 0))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse call vacuity spec");
        let caller = &spec.single_owner.as_ref().unwrap().procs[1];
        let res = prove_host_proc_smt(&spec, caller).expect("prove caller");
        assert!(!res.proved, "violated callee requires must fail proof: {res:?}");
        assert!(
            res.detail.contains("oob") || res.detail.contains("ensures") || res.detail.contains("requires"),
            "unexpected failure detail: {}",
            res.detail
        );

        let src_contra = r#"
        (host_spec call_contra_ens_regression
          (table T (cap 4) (field x u32))
          (context rt (forbid alloc lock syscall))
          (single_owner (target T)
            (proc callee_req (ctx rt)
              (params (n u32))
              (returns u32)
              (requires { n < 4 })
              (ensures  { result == 1 && n < 4 })
              (return 1))
            (proc caller_violates (ctx rt)
              (write x)
              (params (n u32))
              (returns u32)
              (ensures  { result == 42 })
              (let v u32 { callee_req(n) })
              (set_col x 0 v)
              (return 0))))
        "#;
        let cspec = load_host_spec_sexp(src_contra).expect("parse contra spec");
        let c_caller = &cspec.single_owner.as_ref().unwrap().procs[1];
        let c_res = prove_host_proc_smt(&cspec, c_caller).expect("prove contra caller");
        assert!(
            !c_res.proved,
            "violated callee requires with conflicting ensures must NOT vacuously pass caller ensures: {c_res:?}"
        );
    }

    #[test]
    fn proves_nested_slice_call_chain() {
        let chain_src = r#"
        (host_spec nested_slice_chain
          (context rt (forbid alloc lock syscall))
          (single_owner
            (proc leaf (ctx rt)
              (params (b (slice u8 n)) (n u32))
              (requires { n >= 1 })
              (returns u8)
              (ensures { result == b[0] })
              (return { b[0] }))
            (proc mid (ctx rt)
              (params (m (slice u8 mn)) (mn u32))
              (requires { mn >= 1 })
              (returns u8)
              (ensures { result == leaf(m, mn) })
              (return { leaf(m, mn) }))
            (proc outer (ctx rt)
              (params (o (slice u8 on)) (on u32))
              (requires { on >= 1 })
              (returns u8)
              (ensures { result == o[0] })
              (return { mid(o, on) }))
            (proc mid_forged (ctx rt)
              (params (m (slice u8 mn)) (mn u32))
              (requires { mn >= 1 && mn < 100 && leaf(m, mn + 1) == m[0] })
              (returns u8)
              (return { m[0] }))
            (proc outer_forged (ctx rt)
              (params (o (slice u8 on)) (on u32))
              (requires { on >= 1 && on < 100 })
              (returns u8)
              (return { mid_forged(o, on) }))))
        "#;
        let cspec = load_host_spec_sexp(chain_src).expect("parse nested_slice_chain");
        let procs = &cspec.single_owner.as_ref().unwrap().procs;
        let cres = prove_host_proc_smt(&cspec, &procs[2]).expect("prove nested slice call chain");
        assert!(
            cres.proved,
            "3-level nested slice PureProcCall chain must prove without panic: {cres:?}"
        );
        let cfres = prove_host_proc_smt(&cspec, &procs[4]).expect("prove forged nested slice call");
        assert!(
            !cfres.proved,
            "nested PureProcCall forging slice len (mn + 1) must be rejected: {cfres:?}"
        );
    }

    #[test]
    fn proves_i64_ops_wire_roundtrip_and_range() {
        let src = r#"
        (host_spec i64_ops_spec
          (const I64_MIN_C i64 -9223372036854775808)
          (const LIM_POS i64 1000000000000)
          (const LIM_NEG i64 -1000000000000)
          (table Offsets
            (cap 4)
            (field offset i64 (range LIM_NEG LIM_POS)))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Offsets)
            (proc div_unguarded (ctx rt)
              (params (a i64) (b i64))
              (requires { b != 0 })
              (returns i64)
              (return { a / b }))
            (proc div_guarded (ctx rt)
              (params (a i64) (b i64))
              (requires { b != 0 && !(a == I64_MIN_C && b == -1) })
              (returns i64)
              (ensures { (a == 10 && b == -2) ==> result == -5 })
              (return { a / b }))
            (proc math_and_range (ctx rt)
              (write offset)
              (params (idx u32) (raw i64) (shift_n i64))
              (requires { idx < 4 && shift_n >= 0 && shift_n < 64 })
              (returns i64)
              (ensures { result >= LIM_NEG && result <= LIM_POS })
              (let shifted i64 { raw >> shift_n })
              (let mag i64 { if shifted == I64_MIN_C { 0 } else { abs(shifted) } })
              (let clamped i64 { clamp(mag, LIM_NEG, LIM_POS) })
              (set_col offset idx clamped)
              (return { offset[idx] }))
            (proc wire_roundtrip_i64 (ctx rt)
              (params (pkt (mut_slice u8 plen)) (plen u32) (v i64))
              (requires { plen >= 8 })
              (returns i64)
              (ensures { result == v })
              (write_u64_le pkt 0 { to_u64(v) })
              (return { to_i64(read_u64_le(pkt, 0)) }))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse i64_ops_spec");
        let procs = &spec.single_owner.as_ref().unwrap().procs;

        let r_bad = prove_host_proc_smt(&spec, &procs[0]).expect("prove div_unguarded");
        assert!(
            !r_bad.proved && r_bad.detail.contains("signed_div_overflow"),
            "expected signed_div_overflow on INT64_MIN / -1, got: {r_bad:?}"
        );

        for idx in 1..procs.len() {
            let r = prove_host_proc_smt(&spec, &procs[idx]).expect("prove i64 proc");
            assert!(r.proved, "i64 proc `{}` failed: {r:?}", procs[idx].name);
        }
    }

    #[test]
    fn proves_f64_precision_range_and_casts() {
        let src = r#"
        (host_spec f64_ops_spec
          (const EPS_F64 f64 1e-12)
          (const DAY_POS f64 86400.0)
          (const DAY_NEG f64 -86400.0)
          (table Timestamps
            (cap 4)
            (field ts_sec f64 (range DAY_NEG DAY_POS)))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Timestamps)
            (proc f64_precision_and_lhs_lit (ctx rt)
              (params (x f64))
              (requires { x >= 0.0 && x <= 10.0 })
              (returns f64)
              (ensures { result > 1.0 && (x == 0.0 ==> result == 2.5) })
              (let a f64 { 1.0 + EPS_F64 })
              (let b f64 { 1.5 + x })
              (return { if x == 0.0 { b + 1.0 } else { a + b } }))
            (proc f64_range_update (ctx rt)
              (write ts_sec)
              (params (idx u32) (dt f64))
              (requires { idx < 4 })
              (returns f64)
              (ensures { result >= DAY_NEG && result <= DAY_POS })
              (let next f64 { clamp(ts_sec[idx] + dt, DAY_NEG, DAY_POS) })
              (set_col ts_sec idx next)
              (return { ts_sec[idx] }))
            (proc narrow_f32_unguarded (ctx rt)
              (params (x f64))
              (returns f32)
              (return { to_f32(x) }))
            (proc narrow_f32_guarded (ctx rt)
              (params (x f64))
              (requires { x >= -1000.0 && x <= 1000.0 })
              (returns f32)
              (return { to_f32(x) }))
            (proc f64_to_i64_unguarded (ctx rt)
              (params (x f64))
              (returns i64)
              (return { to_i64(x) }))
            (proc f64_to_i64_guarded (ctx rt)
              (params (x f64))
              (requires { x >= -1000.0 && x <= 1000.0 })
              (returns i64)
              (ensures { result >= -1000 && result <= 1000 })
              (return { to_i64(x) }))
            (proc f64_to_u64_unguarded (ctx rt)
              (params (x f64))
              (returns u64)
              (return { to_u64(x) }))
            (proc f64_to_u64_guarded (ctx rt)
              (params (x f64))
              (requires { x >= 0.0 && x <= 1000.0 })
              (returns u64)
              (ensures { result <= 1000 })
              (return { to_u64(x) }))
            (proc f32_to_f64_widen (ctx rt)
              (params (x f32))
              (returns f64)
              (return { to_f64(x) }))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse f64_ops_spec");
        let procs = &spec.single_owner.as_ref().unwrap().procs;

        let r_prec = prove_host_proc_smt(&spec, &procs[0]).expect("prove f64_precision_and_lhs_lit");
        assert!(r_prec.proved, "f64 precision proof failed: {r_prec:?}");

        let r_rng = prove_host_proc_smt(&spec, &procs[1]).expect("prove f64_range_update");
        assert!(r_rng.proved, "f64 range update failed: {r_rng:?}");

        let r_f32_bad = prove_host_proc_smt(&spec, &procs[2]).expect("prove narrow_f32_unguarded");
        assert!(
            !r_f32_bad.proved && r_f32_bad.detail.contains("f64_to_f32_oob_or_non_finite"),
            "expected f64_to_f32_oob_or_non_finite, got: {r_f32_bad:?}"
        );

        let r_f32_ok = prove_host_proc_smt(&spec, &procs[3]).expect("prove narrow_f32_guarded");
        assert!(r_f32_ok.proved, "narrow_f32_guarded failed: {r_f32_ok:?}");

        let r_i64_bad = prove_host_proc_smt(&spec, &procs[4]).expect("prove f64_to_i64_unguarded");
        assert!(
            !r_i64_bad.proved && r_i64_bad.detail.contains("float_to_int_oob_or_non_finite:i64"),
            "expected float_to_int_oob_or_non_finite:i64, got: {r_i64_bad:?}"
        );

        let r_i64_ok = prove_host_proc_smt(&spec, &procs[5]).expect("prove f64_to_i64_guarded");
        assert!(r_i64_ok.proved, "f64_to_i64_guarded failed: {r_i64_ok:?}");

        let r_u64_bad = prove_host_proc_smt(&spec, &procs[6]).expect("prove f64_to_u64_unguarded");
        assert!(
            !r_u64_bad.proved && r_u64_bad.detail.contains("float_to_int_oob_or_non_finite:u64"),
            "expected float_to_int_oob_or_non_finite:u64, got: {r_u64_bad:?}"
        );

        let r_u64_ok = prove_host_proc_smt(&spec, &procs[7]).expect("prove f64_to_u64_guarded");
        assert!(r_u64_ok.proved, "f64_to_u64_guarded failed: {r_u64_ok:?}");

        let r_widen = prove_host_proc_smt(&spec, &procs[8]).expect("prove f32_to_f64_widen");
        assert!(r_widen.proved, "f32_to_f64_widen failed: {r_widen:?}");
    }

    #[test]
    fn proves_old_and_slice_unchanged_and_rejects_partial_write_on_error() {
        let src = r#"
        (host_spec fail_atomic_spec
          (context rt (forbid alloc lock syscall))
          (single_owner
            (proc bump_ok (ctx rt)
              (params (buf (mut_slice u8 len)) (len u32) (fail bool))
              (requires { len >= 4 })
              (returns u8)
              (ensures {
                (result != 0 ==> slice_unchanged(buf))
                  && (result == 0 ==> read_u8(buf, 0) == old(read_u8(buf, 0)) + 1)
              })
              (when { fail } (return 1))
              (let cur u8 { read_u8(buf, 0) })
              (write_u8 buf 0 { cur + 1 })
              (return 0))
            (proc bump_buggy (ctx rt)
              (params (buf (mut_slice u8 len)) (len u32) (fail bool))
              (requires { len >= 4 })
              (returns u8)
              (ensures {
                (result != 0 ==> slice_unchanged(buf))
                  && (result == 0 ==> read_u8(buf, 0) == old(read_u8(buf, 0)) + 1)
              })
              (let cur u8 { read_u8(buf, 0) })
              (write_u8 buf 0 { cur + 1 })
              (when { fail } (return 1))
              (return 0))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse fail_atomic_spec");
        let procs = &spec.single_owner.as_ref().unwrap().procs;

        let ok_res = prove_host_proc_smt(&spec, &procs[0]).expect("prove bump_ok");
        assert!(ok_res.proved, "bump_ok should verify: {ok_res:?}");

        let bad_res = prove_host_proc_smt(&spec, &procs[1]).expect("prove bump_buggy");
        assert!(
            !bad_res.proved && bad_res.detail.contains("ensures_postcondition"),
            "bump_buggy must fail ensures_postcondition, got: {bad_res:?}"
        );
    }

    #[test]
    fn dynamic_law_for_unroll_bound_allows_early_break_and_catches_overflow() {
        let src = r#"
        (host_spec dyn_unroll_spec
          (context rt (forbid alloc lock syscall))
          (single_owner
            (proc scan_hit_zero (ctx rt)
              (params (buf (slice u8 len)) (len u32) (n u32))
              (requires { len == 128 && n == 128 })
              (returns u32)
              (var out u32 999)
              (for i 0 n
                (invariant { i <= n })
                (when { i == 0 } (set_var out 7) (break)))
              (return out))
            (proc scan_miss (ctx rt)
              (params (buf (slice u8 len)) (len u32) (n u32))
              (requires { len == 128 && n == 128 })
              (returns u32)
              (var out u32 999)
              (for i 0 n
                (invariant { i <= n })
                (when { read_u8(buf, i) == 42 } (set_var out i) (break)))
              (return out))
            (law law_break_step0
              (unroll 1)
              (slice_buf buf u8 128)
              (let r u32 { scan_hit_zero(buf, 128, 128) })
              (assert { r == 7 }))
            (law law_miss_overflow
              (unroll 1)
              (slice_buf buf u8 128)
              (requires { read_u8(buf, 0) != 42 })
              (let r u32 { scan_miss(buf, 128, 128) })
              (assert { r == 999 }))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse dyn_unroll_spec");
        let laws = &spec.single_owner.as_ref().unwrap().laws;

        let ok_res = prove_host_law_smt(&spec, &laws[0]).expect("prove law_break_step0");
        assert!(ok_res.proved, "law_break_step0 should verify: {ok_res:?}");

        let bad_res = prove_host_law_smt(&spec, &laws[1]).expect("prove law_miss_overflow");
        assert!(
            !bad_res.proved && bad_res.detail.contains("law_for_unroll_bound"),
            "law_miss_overflow must fail law_for_unroll_bound, got: {bad_res:?}"
        );
    }
}
