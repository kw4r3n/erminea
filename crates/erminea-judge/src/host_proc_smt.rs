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

use crate::host_proto_smt::HostObligationResult;
use crate::{check_smtlib2_satisfiable, run_smtlib2_query, SmtProofOutcome};
use erminea_spec::ast::ColDomain;
use erminea_spec::host_proc::{
    CallAssignKind, HostProcDef, ProcBinOp, ProcCallArg, ProcExpr, ProcLogicOp, ProcParamTy,
    ProcRelOp, ProcRetTy, ProcStmt, ProcValTy,
};
use erminea_spec::host_proto::{HostFieldTy, HostScalarTy, HostSpecModule};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Instant;

fn smt_sort(ty: HostScalarTy) -> &'static str {
    match ty {
        HostScalarTy::U8 => "(_ BitVec 8)",
        HostScalarTy::U16 | HostScalarTy::I16 => "(_ BitVec 16)",
        HostScalarTy::U32 | HostScalarTy::I32 => "(_ BitVec 32)",
        HostScalarTy::U64 => "(_ BitVec 64)",
        HostScalarTy::F32 => "Float32",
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
        HostScalarTy::U64 => format!("#x{:016x}", (iv as u64)),
        HostScalarTy::F32 => {
            let bits = (iv as f32).to_bits();
            format!("((_ to_fp 8 24) #x{bits:08x})")
        }
    }
}

fn smt_f32_lit(fv: f32) -> String {
    let bits = fv.to_bits();
    format!("((_ to_fp 8 24) #x{bits:08x})")
}

fn smt_and(a: &str, b: &str) -> String {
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

fn smt_or2(a: &str, b: &str) -> String {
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

fn smt_not(a: &str) -> String {
    if a == "true" {
        "false".to_string()
    } else if a == "false" {
        "true".to_string()
    } else {
        format!("(not {a})")
    }
}

fn smt_domain_pred(val_s: &str, ty: HostScalarTy, domain: &ColDomain) -> Option<String> {
    if ty == HostScalarTy::F32 {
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
struct SymState {
    pc: String,
    vars: BTreeMap<String, (String, HostScalarTy)>,
    outs: BTreeMap<String, (String, HostScalarTy, String)>, // name -> (val_sym, ty, init_bool_sym)
    cols: BTreeMap<String, (String, HostScalarTy)>,
    trusted_fk_arrs: BTreeSet<String>,
    trusted_domain_arrs: BTreeSet<String>,
    trusted_finite_f32_arrs: BTreeSet<String>,
    fks: BTreeMap<(String, String), (String, HostScalarTy)>,
    slices: BTreeMap<String, (String, HostScalarTy)>,
}

struct VcBuilder<'a> {
    spec: &'a HostSpecModule,
    proc_def: &'a HostProcDef,
    decls: String,
    seq: usize,
    uses_fp: bool,
    obligations: Vec<(String, String)>,
    probe_return_paths: Option<Vec<(String, String)>>,
}

impl<'a> VcBuilder<'a> {
    fn fresh_id(&mut self, prefix: &str) -> String {
        self.seq += 1;
        format!("_{prefix}_{}", self.seq)
    }

    fn bind_def(&mut self, prefix: &str, sort: &str, expr: &str) -> String {
        let nm = self.fresh_id(prefix);
        let _ = writeln!(self.decls, "(define-fun {nm} () {sort} {expr})");
        nm
    }

    fn declare_sym_scalar(&mut self, prefix: &str, ty: HostScalarTy) -> String {
        if ty == HostScalarTy::F32 {
            self.uses_fp = true;
        }
        let nm = self.fresh_id(prefix);
        let sort = smt_sort(ty);
        let _ = writeln!(self.decls, "(declare-const {nm} {sort})");
        if ty == HostScalarTy::F32 {
            let _ = writeln!(
                self.decls,
                "(assert (and (not (fp.isNaN {nm})) (not (fp.isInfinite {nm}))))"
            );
        }
        nm
    }

    fn declare_sym_array(&mut self, prefix: &str, elem_ty: HostScalarTy) -> String {
        if elem_ty == HostScalarTy::F32 {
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

    fn eval_expr(&mut self, expr: &ProcExpr, st: &SymState, active_pc: &str) -> String {
        match expr {
            ProcExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
            ProcExpr::IntLit(iv, ty) => {
                if *ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                smt_int_lit(*iv, *ty)
            }
            ProcExpr::FloatLit(fv) => {
                self.uses_fp = true;
                smt_f32_lit(*fv)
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
                if *ty == HostScalarTy::F32 {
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
                if *ty == HostScalarTy::F32
                    && st.trusted_finite_f32_arrs.contains(arr_s)
                    && active_pc != "false"
                {
                    let guard = if active_pc == "true" {
                        String::new()
                    } else {
                        format!("=> {active_pc} ")
                    };
                    if guard.is_empty() {
                        let _ = writeln!(
                            self.decls,
                            "(assert (and (not (fp.isNaN {sel})) (not (fp.isInfinite {sel}))))"
                        );
                    } else {
                        let _ = writeln!(
                            self.decls,
                            "(assert ({guard}(and (not (fp.isNaN {sel})) (not (fp.isInfinite {sel})))))"
                        );
                    }
                }
                if st.trusted_fk_arrs.contains(arr_s) && active_pc != "false" {
                    if let Some(fd) = self.spec.table.find_field(col) {
                        if let Some(ft_nm) = &fd.fk_target {
                            if let Some(ft) = self.spec.find_foreign_table(ft_nm) {
                                if active_pc == "true" {
                                    let _ = writeln!(
                                        self.decls,
                                        "(assert (bvult {sel} #x{:08x}))",
                                        ft.cap as u32
                                    );
                                } else {
                                    let _ = writeln!(
                                        self.decls,
                                        "(assert (=> {active_pc} (bvult {sel} #x{:08x})))",
                                        ft.cap as u32
                                    );
                                }
                            }
                        }
                    }
                }
                if st.trusted_domain_arrs.contains(arr_s) && active_pc != "false" {
                    if let Some(fd) = self.spec.table.find_field(col) {
                        if let Some(ref dom) = fd.domain {
                            if let Some(dp) = smt_domain_pred(&sel, *ty, dom) {
                                if active_pc == "true" {
                                    let _ = writeln!(self.decls, "(assert {dp})");
                                } else {
                                    let _ = writeln!(self.decls, "(assert (=> {active_pc} {dp}))");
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
                if *elem_ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                let idx_s = self.eval_expr(idx, st, active_pc);
                let len_s = st.vars[len_param].0.clone();
                self.record_violation(
                    active_pc,
                    format!("slice_index_bounds:{slice_param}"),
                    &format!("(not (bvult {idx_s} {len_s}))"),
                );
                let (arr_s, _) = &st.slices[slice_param];
                let sel = self.bind_def(
                    "sl_at",
                    smt_sort(*elem_ty),
                    &format!("(select {arr_s} {idx_s})"),
                );
                if *elem_ty == HostScalarTy::F32
                    && st.trusted_finite_f32_arrs.contains(arr_s)
                    && active_pc != "false"
                {
                    if active_pc == "true" {
                        let _ = writeln!(
                            self.decls,
                            "(assert (and (not (fp.isNaN {sel})) (not (fp.isInfinite {sel}))))"
                        );
                    } else {
                        let _ = writeln!(
                            self.decls,
                            "(assert (=> {active_pc} (and (not (fp.isNaN {sel})) (not (fp.isInfinite {sel})))))"
                        );
                    }
                }
                sel
            }
            ProcExpr::FkAt {
                fk_table,
                fk_cap,
                field,
                idx,
                ty,
            } => {
                if *ty == HostScalarTy::F32 {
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
                if *ty == HostScalarTy::F32
                    && st.trusted_finite_f32_arrs.contains(arr_s)
                    && active_pc != "false"
                {
                    if active_pc == "true" {
                        let _ = writeln!(
                            self.decls,
                            "(assert (and (not (fp.isNaN {sel})) (not (fp.isInfinite {sel}))))"
                        );
                    } else {
                        let _ = writeln!(
                            self.decls,
                            "(assert (=> {active_pc} (and (not (fp.isNaN {sel})) (not (fp.isInfinite {sel})))))"
                        );
                    }
                }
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
                let mut entry_st = SymState {
                    pc: "true".to_string(),
                    vars: BTreeMap::new(),
                    outs: BTreeMap::new(),
                    cols: st.cols.clone(),
                    trusted_fk_arrs: st.trusted_fk_arrs.clone(),
                    trusted_domain_arrs: st.trusted_domain_arrs.clone(),
                    trusted_finite_f32_arrs: st.trusted_finite_f32_arrs.clone(),
                    fks: st.fks.clone(),
                    slices: BTreeMap::new(),
                };
                entry_st.vars.insert(
                    "table_cap".to_string(),
                    ("sym_table_cap".to_string(), HostScalarTy::U32),
                );
                for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
                    match (&cp.ty, arg) {
                        (ProcParamTy::Scalar(pty), ProcCallArg::Expr(e)) => {
                            let v = self.eval_expr(e, st, active_pc);
                            entry_st.vars.insert(cp.name.clone(), (v, *pty));
                        }
                        (_, ProcCallArg::SliceVar { param_name, .. }) => {
                            entry_st
                                .slices
                                .insert(cp.name.clone(), st.slices[param_name].clone());
                        }
                        _ => unreachable!(),
                    }
                }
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
                let ret_sym = self.declare_sym_scalar(&format!("pure_ret_{callee}"), *ret_ty);
                if let Some(ens) = &callee_def.ensures {
                    entry_st
                        .vars
                        .insert("result".to_string(), (ret_sym.clone(), *ret_ty));
                    let ens_s = self.eval_expr(ens, &entry_st, active_pc);
                    let assume_guard = if active_pc != "false" {
                        smt_and(active_pc, &req_guard)
                    } else {
                        req_guard
                    };
                    if assume_guard != "false" {
                        let _ = writeln!(self.decls, "(assert (=> {assume_guard} {ens_s}))");
                    }
                }
                ret_sym
            }
            ProcExpr::Cast {
                src,
                src_ty,
                dst_ty,
            } => {
                if *src_ty == HostScalarTy::F32 || *dst_ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                let s = self.eval_expr(src, st, active_pc);
                let expr_s = match (*src_ty, *dst_ty) {
                    (a, b) if a == b => s,
                    (HostScalarTy::F32, d) => {
                        let (lo_f, hi_f): (f32, f32) = match d {
                            HostScalarTy::U8 => (0.0, 255.0),
                            HostScalarTy::U16 => (0.0, 65535.0),
                            HostScalarTy::I16 => (-32768.0, 32767.0),
                            HostScalarTy::U32 => (0.0, 4294967040.0),
                            HostScalarTy::I32 => (-2147483648.0, 2147483520.0),
                            HostScalarTy::U64 => (0.0, 18446742974197923840.0),
                            HostScalarTy::F32 => unreachable!(),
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
                    (s_ty, HostScalarTy::F32) => {
                        if s_ty.is_signed_int() {
                            format!("((_ to_fp 8 24) RNE {s})")
                        } else {
                            format!("((_ to_fp_unsigned 8 24) RNE {s})")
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
                let e = if *ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                    format!("(fp.neg {v})")
                } else {
                    format!("(bvneg {v})")
                };
                self.bind_def("neg", smt_sort(*ty), &e)
            }
            ProcExpr::Abs(inner, ty) => {
                let v = self.eval_expr(inner, st, active_pc);
                let e = if *ty == HostScalarTy::F32 {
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
                if *ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                let l = self.eval_expr(lhs, st, active_pc);
                let r = self.eval_expr(rhs, st, active_pc);
                if *ty == HostScalarTy::F32 {
                    let fp_e = match op {
                        ProcBinOp::Add => format!("(fp.add RNE {l} {r})"),
                        ProcBinOp::Sub => format!("(fp.sub RNE {l} {r})"),
                        ProcBinOp::Mul => format!("(fp.mul RNE {l} {r})"),
                        ProcBinOp::Div => format!("(fp.div RNE {l} {r})"),
                        _ => unreachable!("non-float op rejected by typechecker"),
                    };
                    return self.bind_def("fop", "Float32", &fp_e);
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
                if *ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                let xv = self.eval_expr(x, st, active_pc);
                let lov = self.eval_expr(lo, st, active_pc);
                let hiv = self.eval_expr(hi, st, active_pc);
                let expr_s = if *ty == HostScalarTy::F32 {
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
                if *ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                let l = self.eval_expr(lhs, st, active_pc);
                let r = self.eval_expr(rhs, st, active_pc);
                let cmp = if *ty == HostScalarTy::F32 {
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
                if *ty == HostScalarTy::F32 {
                    self.uses_fp = true;
                }
                let l = self.eval_expr(lhs, st, active_pc);
                let r = self.eval_expr(rhs, st, active_pc);
                let c_e = if *ty == HostScalarTy::F32 {
                    match rop {
                        ProcRelOp::Eq => format!("(fp.eq {l} {r})"),
                        ProcRelOp::Ne => format!("(not (fp.eq {l} {r}))"),
                        ProcRelOp::Lt => format!("(fp.lt {l} {r})"),
                        ProcRelOp::Le => format!("(fp.leq {l} {r})"),
                        ProcRelOp::Gt => format!("(fp.gt {l} {r})"),
                        ProcRelOp::Ge => format!("(fp.geq {l} {r})"),
                    }
                } else if ty.is_signed_int() {
                    match rop {
                        ProcRelOp::Eq => format!("(= {l} {r})"),
                        ProcRelOp::Ne => format!("(not (= {l} {r}))"),
                        ProcRelOp::Lt => format!("(bvslt {l} {r})"),
                        ProcRelOp::Le => format!("(bvsle {l} {r})"),
                        ProcRelOp::Gt => format!("(bvsgt {l} {r})"),
                        ProcRelOp::Ge => format!("(bvsge {l} {r})"),
                    }
                } else {
                    match rop {
                        ProcRelOp::Eq => format!("(= {l} {r})"),
                        ProcRelOp::Ne => format!("(not (= {l} {r}))"),
                        ProcRelOp::Lt => format!("(bvult {l} {r})"),
                        ProcRelOp::Le => format!("(bvule {l} {r})"),
                        ProcRelOp::Gt => format!("(bvugt {l} {r})"),
                        ProcRelOp::Ge => format!("(bvuge {l} {r})"),
                    }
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
                        self.bind_def("phi_v", smt_sort(*ty), &format!("(ite {cond_s} {tv} {ev})"));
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
                self.bind_def("phi_out", smt_sort(*ty), &format!("(ite {cond_s} {tv} {ev})"))
            };
            let mi = if ti == ei {
                ti.clone()
            } else {
                self.bind_def("phi_oin", "Bool", &format!("(ite {cond_s} {ti} {ei})"))
            };
            outs.insert(k.clone(), (mv, *ty, mi));
        }
        let mut cols = BTreeMap::new();
        let mut trusted_fk_arrs = t_st
            .trusted_fk_arrs
            .union(&e_st.trusted_fk_arrs)
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut trusted_domain_arrs = t_st
            .trusted_domain_arrs
            .union(&e_st.trusted_domain_arrs)
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut trusted_finite_f32_arrs = t_st
            .trusted_finite_f32_arrs
            .union(&e_st.trusted_finite_f32_arrs)
            .cloned()
            .collect::<BTreeSet<_>>();
        for (k, (tc, ty)) in &t_st.cols {
            let (ec, _) = &e_st.cols[k];
            if tc == ec {
                cols.insert(k.clone(), (tc.clone(), *ty));
            } else {
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let mc = self.bind_def("phi_c", &sort, &format!("(ite {cond_s} {tc} {ec})"));
                if t_st.trusted_fk_arrs.contains(tc) && e_st.trusted_fk_arrs.contains(ec) {
                    trusted_fk_arrs.insert(mc.clone());
                }
                if t_st.trusted_domain_arrs.contains(tc) && e_st.trusted_domain_arrs.contains(ec) {
                    trusted_domain_arrs.insert(mc.clone());
                }
                if t_st.trusted_finite_f32_arrs.contains(tc)
                    && e_st.trusted_finite_f32_arrs.contains(ec)
                {
                    trusted_finite_f32_arrs.insert(mc.clone());
                }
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
                if t_st.trusted_finite_f32_arrs.contains(tf)
                    && e_st.trusted_finite_f32_arrs.contains(ef)
                {
                    trusted_finite_f32_arrs.insert(mf.clone());
                }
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
                if t_st.trusted_finite_f32_arrs.contains(ts)
                    && e_st.trusted_finite_f32_arrs.contains(es)
                {
                    trusted_finite_f32_arrs.insert(ms.clone());
                }
                slices.insert(k.clone(), (ms, *ty));
            }
        }
        SymState {
            pc: merged_pc,
            vars,
            outs,
            cols,
            trusted_fk_arrs,
            trusted_domain_arrs,
            trusted_finite_f32_arrs,
            fks,
            slices,
        }
    }

    fn exec_block(&mut self, stmts: &[ProcStmt], st: &mut SymState) {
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
                if let Some(fd) = self.spec.table.find_field(col) {
                    if let Some(ref dom) = fd.domain {
                        if let Some(dp) = smt_domain_pred(&val_s, *ty, dom) {
                            self.record_violation(
                                &cur_pc,
                                format!("domain_integrity_write:{col}"),
                                &smt_not(&dp),
                            );
                        }
                    }
                }
                let (old_arr, _) = &st.cols[col];
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*ty));
                let new_arr =
                    self.bind_def("col_wr", &sort, &format!("(store {old_arr} {idx_s} {val_s})"));
                st.cols.insert(col.clone(), (new_arr, *ty));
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
                let (old_arr, _) = &st.slices[slice_param];
                let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*elem_ty));
                let new_arr =
                    self.bind_def("sl_wr", &sort, &format!("(store {old_arr} {idx_s} {val_s})"));
                st.slices.insert(slice_param.clone(), (new_arr, *elem_ty));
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
                let (mut cur_arr, _) = st.slices[slice_param].clone();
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
                st.slices
                    .insert(slice_param.clone(), (cur_arr, HostScalarTy::U8));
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

                if let ProcExpr::IntLit(n, _) = copy_len {
                    if *n >= 0 && *n <= 16 {
                        let (mut d_arr, _) = st.slices[dst_param].clone();
                        let (s_arr, _) = st.slices[src_param].clone();
                        let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*elem_ty));
                        for k in 0..(*n as u32) {
                            let s_idx = if k == 0 {
                                s_off.clone()
                            } else {
                                format!("(bvadd {s_off} #x{k:08x})")
                            };
                            let d_idx = if k == 0 {
                                d_off.clone()
                            } else {
                                format!("(bvadd {d_off} #x{k:08x})")
                            };
                            d_arr = self.bind_def(
                                "cp_el",
                                &sort,
                                &format!("(store {d_arr} {d_idx} (select {s_arr} {s_idx}))"),
                            );
                        }
                        st.slices.insert(dst_param.clone(), (d_arr, *elem_ty));
                        return;
                    }
                }
                let ha = self.declare_sym_array(&format!("copy_sl_{dst_param}"), *elem_ty);
                st.slices.insert(dst_param.clone(), (ha, *elem_ty));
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

                if let ProcExpr::IntLit(n, _) = fill_len {
                    if *n >= 0 && *n <= 16 {
                        let (mut d_arr, _) = st.slices[dst_param].clone();
                        let sort = format!("(Array (_ BitVec 32) {})", smt_sort(*elem_ty));
                        for k in 0..(*n as u32) {
                            let d_idx = if k == 0 {
                                d_off.clone()
                            } else {
                                format!("(bvadd {d_off} #x{k:08x})")
                            };
                            d_arr = self.bind_def(
                                "fl_el",
                                &sort,
                                &format!("(store {d_arr} {d_idx} {v_s})"),
                            );
                        }
                        st.slices.insert(dst_param.clone(), (d_arr, *elem_ty));
                        return;
                    }
                }
                let ha = self.declare_sym_array(&format!("fill_sl_{dst_param}"), *elem_ty);
                st.slices.insert(dst_param.clone(), (ha, *elem_ty));
            }
            ProcStmt::Call {
                assign,
                callee,
                args,
            } => {
                let callee_def = self.find_callee(callee);
                let mut entry_st = SymState {
                    pc: "true".to_string(),
                    vars: BTreeMap::new(),
                    outs: BTreeMap::new(),
                    cols: st.cols.clone(),
                    trusted_fk_arrs: st.trusted_fk_arrs.clone(),
                    trusted_domain_arrs: st.trusted_domain_arrs.clone(),
                    trusted_finite_f32_arrs: st.trusted_finite_f32_arrs.clone(),
                    fks: st.fks.clone(),
                    slices: BTreeMap::new(),
                };
                entry_st.vars.insert(
                    "table_cap".to_string(),
                    ("sym_table_cap".to_string(), HostScalarTy::U32),
                );
                for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
                    match (&cp.ty, arg) {
                        (ProcParamTy::Scalar(pty), ProcCallArg::Expr(e)) => {
                            let v = self.eval_expr(e, st, &cur_pc);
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

                // 1. Prove callee precondition at call site
                if let Some(req) = &callee_def.requires {
                    let req_ok = self.eval_expr(req, &entry_st, &cur_pc);
                    self.record_violation(
                        &cur_pc,
                        format!("call_requires:{callee}"),
                        &smt_not(&req_ok),
                    );
                }

                // 2. Havoc callee write frame (columns, foreign tables, mut_slice args, and out args)
                for wc in &callee_def.writes {
                    if let Some(ty) = st.cols.get(wc).map(|(_, t)| *t) {
                        let ha = self.declare_sym_array(&format!("call_c_{wc}"), ty);
                        if let Some(fd) = self.spec.table.find_field(wc) {
                            if fd.fk_target.is_some() {
                                st.trusted_fk_arrs.insert(ha.clone());
                            }
                            if fd.domain.is_some() {
                                st.trusted_domain_arrs.insert(ha.clone());
                            }
                        }
                        if ty == HostScalarTy::F32 {
                            st.trusted_finite_f32_arrs.insert(ha.clone());
                        }
                        st.cols.insert(wc.clone(), (ha, ty));
                    }
                }
                for wf in &callee_def.fk_writes {
                    if let Some(ty) = st.fks.get(wf).map(|(_, t)| *t) {
                        let ha =
                            self.declare_sym_array(&format!("call_fk_{}_{}", wf.0, wf.1), ty);
                        if ty == HostScalarTy::F32 {
                            st.trusted_finite_f32_arrs.insert(ha.clone());
                        }
                        st.fks.insert(wf.clone(), (ha, ty));
                    }
                }
                let mut post_st = entry_st;
                post_st.cols = st.cols.clone();
                post_st.trusted_fk_arrs = st.trusted_fk_arrs.clone();
                post_st.trusted_domain_arrs = st.trusted_domain_arrs.clone();
                post_st.trusted_finite_f32_arrs = st.trusted_finite_f32_arrs.clone();
                post_st.fks = st.fks.clone();
                for (cp, arg) in callee_def.params.iter().zip(args.iter()) {
                    match (&cp.ty, arg) {
                        (
                            ProcParamTy::MutSlice { elem, .. },
                            ProcCallArg::SliceVar { param_name, .. },
                        ) => {
                            let ha =
                                self.declare_sym_array(&format!("call_sl_{param_name}"), *elem);
                            st.slices.insert(param_name.clone(), (ha.clone(), *elem));
                            post_st.slices.insert(cp.name.clone(), (ha, *elem));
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
                                .declare_sym_scalar(&format!("call_out_{}_{}", callee, cp.name), *pty);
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
                            self.declare_sym_scalar(&format!("call_ret_{callee}"), rty);
                        if let Some(ens) = &callee_def.ensures {
                            post_st
                                .vars
                                .insert("result".to_string(), (ret_sym.clone(), rty));
                            let ens_s = self.eval_expr(ens, &post_st, "false");
                            if cur_pc != "false" {
                                let _ = writeln!(self.decls, "(assert (=> {cur_pc} {ens_s}))");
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
                                if let Some(ref mut rps) = self.probe_return_paths {
                                    let idx = rps.len();
                                    rps.push((format!("return_call#{idx}:{callee}"), cur_pc.clone()));
                                }
                                self.check_all_outs_initialized_on_return(&cur_pc, st);
                                if let Some(ens) = &self.proc_def.ensures {
                                    let mut ens_st = st.clone();
                                    ens_st
                                        .vars
                                        .insert("result".to_string(), (ret_sym, *ty));
                                    let ens_ok = self.eval_expr(ens, &ens_st, &cur_pc);
                                    self.record_violation(
                                        &cur_pc,
                                        "ensures_postcondition",
                                        &smt_not(&ens_ok),
                                    );
                                }
                                st.pc = "false".to_string();
                            }
                            None => {}
                        }
                    }
                    ProcRetTy::Void => {
                        if let Some(ens) = &callee_def.ensures {
                            let ens_s = self.eval_expr(ens, &post_st, "false");
                            if cur_pc != "false" {
                                let _ = writeln!(self.decls, "(assert (=> {cur_pc} {ens_s}))");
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

                if let Some(k) = max_iters.filter(|&k| k <= 32 && invariants.is_empty()) {
                    let outer_vars: Vec<String> = st.vars.keys().cloned().collect();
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
                        t_st.vars.insert(ivar.clone(), (cur_i, HostScalarTy::U32));
                        self.exec_block(body, &mut t_st);
                        t_st.vars.retain(|vn, _| outer_vars.contains(vn));

                        let mut e_st = st.clone();
                        e_st.pc =
                            self.bind_def("pc_sk", "Bool", &smt_and(&step_pc, &smt_not(&in_loop)));
                        *st = self.merge_states(&in_loop, &t_st, &e_st);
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
                    init_st
                        .vars
                        .insert(ivar.clone(), (s_s.clone(), HostScalarTy::U32));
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

                // 3. Inductive step
                {
                    let mut step_st = st.clone();
                    for mv in &mut_vars {
                        if let Some(ty) = step_st.vars.get(mv).map(|(_, t)| *t) {
                            let hv = self.declare_sym_scalar(&format!("havoc_v_{mv}"), ty);
                            step_st.vars.insert(mv.clone(), (hv, ty));
                        }
                    }
                    for mo in &mut_outs {
                        if let Some((_, ty, pre_init)) = step_st.outs.get(mo).cloned() {
                            let hv = self.declare_sym_scalar(&format!("havoc_out_{mo}"), ty);
                            // Monotonic initialization: if pre_init was already true, it stays true
                            step_st.outs.insert(mo.clone(), (hv, ty, pre_init));
                        }
                    }
                    for mc in &mut_cols {
                        if let Some(ty) = step_st.cols.get(mc).map(|(_, t)| *t) {
                            let ha = self.declare_sym_array(&format!("havoc_c_{mc}"), ty);
                            if let Some(fd) = self.spec.table.find_field(mc) {
                                if fd.fk_target.is_some() {
                                    step_st.trusted_fk_arrs.insert(ha.clone());
                                }
                                if fd.domain.is_some() {
                                    step_st.trusted_domain_arrs.insert(ha.clone());
                                }
                            }
                            if ty == HostScalarTy::F32 {
                                step_st.trusted_finite_f32_arrs.insert(ha.clone());
                            }
                            step_st.cols.insert(mc.clone(), (ha, ty));
                        }
                    }
                    for mf in &mut_fks {
                        if let Some(ty) = step_st.fks.get(mf).map(|(_, t)| *t) {
                            let ha =
                                self.declare_sym_array(&format!("havoc_fk_{}_{}", mf.0, mf.1), ty);
                            if ty == HostScalarTy::F32 {
                                step_st.trusted_finite_f32_arrs.insert(ha.clone());
                            }
                            step_st.fks.insert(mf.clone(), (ha, ty));
                        }
                    }
                    for ms in &mut_slices {
                        if let Some(ty) = step_st.slices.get(ms).map(|(_, t)| *t) {
                            let ha = self.declare_sym_array(&format!("havoc_sl_{ms}"), ty);
                            if ty == HostScalarTy::F32 {
                                step_st.trusted_finite_f32_arrs.insert(ha.clone());
                            }
                            step_st.slices.insert(ms.clone(), (ha, ty));
                        }
                    }

                    let ivar_sym =
                        self.declare_sym_scalar(&format!("ind_{ivar}"), HostScalarTy::U32);
                    step_st
                        .vars
                        .insert(ivar.clone(), (ivar_sym.clone(), HostScalarTy::U32));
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
                    self.exec_block(body, &mut step_st);

                    if step_st.pc != "false" {
                        let next_i = self.bind_def(
                            "next_i",
                            "(_ BitVec 32)",
                            &format!("(bvadd {ivar_sym} #x00000001)"),
                        );
                        step_st
                            .vars
                            .insert(ivar.clone(), (next_i, HostScalarTy::U32));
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
                }

                // 4. Post-loop continuation state
                let outer_vars: Vec<String> = st.vars.keys().cloned().collect();
                for mv in &mut_vars {
                    if let Some(ty) = st.vars.get(mv).map(|(_, t)| *t) {
                        let pv = self.declare_sym_scalar(&format!("post_v_{mv}"), ty);
                        st.vars.insert(mv.clone(), (pv, ty));
                    }
                }
                for mo in &mut_outs {
                    if let Some((_, ty, pre_init)) = st.outs.get(mo).cloned() {
                        let pv = self.declare_sym_scalar(&format!("post_out_{mo}"), ty);
                        st.outs.insert(mo.clone(), (pv, ty, pre_init));
                    }
                }
                for mc in &mut_cols {
                    if let Some(ty) = st.cols.get(mc).map(|(_, t)| *t) {
                        let pa = self.declare_sym_array(&format!("post_c_{mc}"), ty);
                        if let Some(fd) = self.spec.table.find_field(mc) {
                            if fd.fk_target.is_some() {
                                st.trusted_fk_arrs.insert(pa.clone());
                            }
                            if fd.domain.is_some() {
                                st.trusted_domain_arrs.insert(pa.clone());
                            }
                        }
                        if ty == HostScalarTy::F32 {
                            st.trusted_finite_f32_arrs.insert(pa.clone());
                        }
                        st.cols.insert(mc.clone(), (pa, ty));
                    }
                }
                for mf in &mut_fks {
                    if let Some(ty) = st.fks.get(mf).map(|(_, t)| *t) {
                        let pa = self.declare_sym_array(&format!("post_fk_{}_{}", mf.0, mf.1), ty);
                        if ty == HostScalarTy::F32 {
                            st.trusted_finite_f32_arrs.insert(pa.clone());
                        }
                        st.fks.insert(mf.clone(), (pa, ty));
                    }
                }
                for ms in &mut_slices {
                    if let Some(ty) = st.slices.get(ms).map(|(_, t)| *t) {
                        let pa = self.declare_sym_array(&format!("post_sl_{ms}"), ty);
                        if ty == HostScalarTy::F32 {
                            st.trusted_finite_f32_arrs.insert(pa.clone());
                        }
                        st.slices.insert(ms.clone(), (pa, ty));
                    }
                }
                st.vars
                    .insert(ivar.clone(), (eff_end, HostScalarTy::U32));
                let mut post_inv = "true".to_string();
                for inv in invariants {
                    let ok = self.eval_expr(inv, st, &cur_pc);
                    post_inv = smt_and(&post_inv, &ok);
                }
                st.vars.retain(|vn, _| outer_vars.contains(vn));
                st.pc = self.bind_def("pc_post_for", "Bool", &smt_and(&cur_pc, &post_inv));
            }
            ProcStmt::Return(ret_opt) => {
                if let Some(ref mut rps) = self.probe_return_paths {
                    let idx = rps.len();
                    rps.push((format!("return#{idx}"), cur_pc.clone()));
                }
                self.check_all_outs_initialized_on_return(&cur_pc, st);
                match (ret_opt, self.proc_def.ret_ty) {
                    (Some(ret_e), ProcRetTy::Scalar(rty)) => {
                        let r_val = self.eval_expr(ret_e, st, &cur_pc);
                        if let Some(ens) = &self.proc_def.ensures {
                            let mut ens_st = st.clone();
                            ens_st.vars.insert("result".to_string(), (r_val, rty));
                            let ens_ok = self.eval_expr(ens, &ens_st, &cur_pc);
                            self.record_violation(
                                &cur_pc,
                                "ensures_postcondition",
                                &smt_not(&ens_ok),
                            );
                        }
                    }
                    (None, ProcRetTy::Void) => {
                        if let Some(ens) = &self.proc_def.ensures {
                            let ens_ok = self.eval_expr(ens, st, &cur_pc);
                            self.record_violation(
                                &cur_pc,
                                "ensures_postcondition",
                                &smt_not(&ens_ok),
                            );
                        }
                    }
                    _ => unreachable!(),
                }
                st.pc = "false".to_string();
            }
        }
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
            ProcStmt::Let { .. } | ProcStmt::VarDecl { .. } | ProcStmt::Return(_) => {}
        }
    }
}

fn proc_expr_any(expr: &ProcExpr, pred: &dyn Fn(&ProcExpr) -> bool) -> bool {
    if pred(expr) {
        return true;
    }
    match expr {
        ProcExpr::BoolLit(_)
        | ProcExpr::IntLit(_, _)
        | ProcExpr::FloatLit(_)
        | ProcExpr::Var(_, _)
        | ProcExpr::OutRead(_, _) => false,
        ProcExpr::ColAt { idx, .. }
        | ProcExpr::SliceAt { idx, .. }
        | ProcExpr::FkAt { idx, .. } => proc_expr_any(idx, pred),
        ProcExpr::ByteRead { pos, .. } => proc_expr_any(pos, pred),
        ProcExpr::SliceEqLit { off, sub_len, .. } => {
            proc_expr_any(off, pred) || sub_len.as_ref().is_some_and(|e| proc_expr_any(e, pred))
        }
        ProcExpr::PureProcCall { args, .. } => args.iter().any(|a| match a {
            ProcCallArg::Expr(e) => proc_expr_any(e, pred),
            _ => false,
        }),
        ProcExpr::Cast { src, .. } => proc_expr_any(src, pred),
        ProcExpr::Neg(inner, _)
        | ProcExpr::Abs(inner, _)
        | ProcExpr::BitNot(inner, _)
        | ProcExpr::Not(inner) => proc_expr_any(inner, pred),
        ProcExpr::BinOp(_, l, r, _)
        | ProcExpr::MinMax { lhs: l, rhs: r, .. }
        | ProcExpr::Cmp(_, l, r, _)
        | ProcExpr::Logic(_, l, r) => proc_expr_any(l, pred) || proc_expr_any(r, pred),
        ProcExpr::Clamp { x, lo, hi, .. } => {
            proc_expr_any(x, pred) || proc_expr_any(lo, pred) || proc_expr_any(hi, pred)
        }
        ProcExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            proc_expr_any(cond, pred) || proc_expr_any(then_e, pred) || proc_expr_any(else_e, pred)
        }
        ProcExpr::Let(bindings, body, _) => {
            bindings.iter().any(|(_, ve, _)| proc_expr_any(ve, pred)) || proc_expr_any(body, pred)
        }
    }
}

pub(crate) struct ProcProbeVc {
    pub(crate) logic: &'static str,
    pub(crate) vac_query: String,
    pub(crate) ens_det_query: Option<String>,
    pub(crate) ens_status_hint: &'static str,
    pub(crate) return_path_queries: Vec<(String, String)>,
}

fn init_proc_vc<'a>(
    spec: &'a HostSpecModule,
    proc_def: &'a HostProcDef,
) -> (VcBuilder<'a>, SymState, Vec<String>) {
    let mut vc = VcBuilder {
        spec,
        proc_def,
        decls: String::with_capacity(4096),
        seq: 0,
        uses_fp: proc_def.ret_ty == ProcRetTy::Scalar(HostScalarTy::F32),
        obligations: Vec::new(),
        probe_return_paths: None,
    };

    if spec.table.dynamic_cap {
        vc.decls
            .push_str("(declare-const sym_table_cap (_ BitVec 32))\n");
    } else {
        let _ = writeln!(
            vc.decls,
            "(define-fun sym_table_cap () (_ BitVec 32) #x{:08x})",
            spec.table.cap as u32
        );
    }

    let mut st = SymState {
        pc: "true".to_string(),
        vars: BTreeMap::new(),
        outs: BTreeMap::new(),
        cols: BTreeMap::new(),
        trusted_fk_arrs: BTreeSet::new(),
        trusted_domain_arrs: BTreeSet::new(),
        trusted_finite_f32_arrs: BTreeSet::new(),
        fks: BTreeMap::new(),
        slices: BTreeMap::new(),
    };
    st.vars.insert(
        "table_cap".to_string(),
        ("sym_table_cap".to_string(), HostScalarTy::U32),
    );

    let mut model_vars = vec!["sym_table_cap".to_string()];

    for p in &proc_def.params {
        match &p.ty {
            ProcParamTy::Scalar(ty) => {
                if *ty == HostScalarTy::F32 {
                    vc.uses_fp = true;
                }
                let sym = format!("param_{}", p.name);
                let _ = writeln!(vc.decls, "(declare-const {sym} {})", smt_sort(*ty));
                if *ty == HostScalarTy::F32 {
                    let _ = writeln!(
                        vc.decls,
                        "(assert (and (not (fp.isNaN {sym})) (not (fp.isInfinite {sym}))))"
                    );
                }
                model_vars.push(sym.clone());
                st.vars.insert(p.name.clone(), (sym, *ty));
            }
            ProcParamTy::OutScalar(ty) => {
                let uninit = vc.declare_sym_scalar(&format!("uninit_out_{}", p.name), *ty);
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
                if *elem == HostScalarTy::F32 {
                    vc.uses_fp = true;
                    st.trusted_finite_f32_arrs.insert(sym.clone());
                }
                st.slices.insert(p.name.clone(), (sym, *elem));
            }
        }
    }

    for cname in proc_def.reads.iter().chain(proc_def.writes.iter()) {
        let fd = spec.table.find_field(cname).unwrap();
        let HostFieldTy::Scalar(cty) = fd.ty else {
            unreachable!()
        };
        if cty == HostScalarTy::F32 {
            vc.uses_fp = true;
        }
        let arr = format!("col0_{cname}");
        let _ = writeln!(
            vc.decls,
            "(declare-const {arr} (Array (_ BitVec 32) {}))",
            smt_sort(cty)
        );
        if fd.fk_target.is_some() {
            st.trusted_fk_arrs.insert(arr.clone());
        }
        if fd.domain.is_some() {
            st.trusted_domain_arrs.insert(arr.clone());
        }
        if cty == HostScalarTy::F32 {
            st.trusted_finite_f32_arrs.insert(arr.clone());
        }
        st.cols.insert(cname.clone(), (arr, cty));
    }

    for (ft_nm, fld_nm) in proc_def.fk_reads.iter().chain(proc_def.fk_writes.iter()) {
        let ft = spec.find_foreign_table(ft_nm).unwrap();
        let ff = ft.find_field(fld_nm).unwrap();
        if ff.ty == HostScalarTy::F32 {
            vc.uses_fp = true;
        }
        let arr = format!("fk0_{ft_nm}_{fld_nm}");
        let _ = writeln!(
            vc.decls,
            "(declare-const {arr} (Array (_ BitVec 32) {}))",
            smt_sort(ff.ty)
        );
        if ff.ty == HostScalarTy::F32 {
            st.trusted_finite_f32_arrs.insert(arr.clone());
        }
        st.fks
            .insert((ft_nm.clone(), fld_nm.clone()), (arr, ff.ty));
    }

    (vc, st, model_vars)
}

pub(crate) fn build_proc_probe_vc(spec: &HostSpecModule, proc_def: &HostProcDef) -> ProcProbeVc {
    let (mut vc, mut st, model_vars) = init_proc_vc(spec, proc_def);
    if let Some(req) = &proc_def.requires {
        let req_s = vc.eval_expr(req, &st, "true");
        st.pc = vc.bind_def("pc_req", "Bool", &req_s);
    }
    let req_logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
    let get_vals = if model_vars.is_empty() {
        String::new()
    } else {
        format!("(get-value ({}))\n", model_vars.join(" "))
    };
    let vac_query = format!(
        "(set-option :produce-models true)\n(set-logic {req_logic})\n{}(assert {})\n(check-sat)\n{get_vals}",
        vc.decls, st.pc
    );

    let (ens_det_query, ens_status_hint) = match (&proc_def.ensures, proc_def.ret_ty) {
        (None, _) => (None, "missing_ensures"),
        (Some(ens), ProcRetTy::Scalar(rty)) => {
            if !proc_def.is_pure_readonly() {
                (None, "skipped_side_effecting")
            } else if !proc_expr_any(ens, &|e| matches!(e, ProcExpr::Var(n, _) if n == "result")) {
                (None, "skipped_no_result_ref")
            } else if proc_expr_any(ens, &|e| matches!(e, ProcExpr::PureProcCall { .. })) {
                (None, "skipped_calls_helper")
            } else {
                let mut det_vc = VcBuilder {
                    spec: vc.spec,
                    proc_def: vc.proc_def,
                    decls: vc.decls.clone(),
                    seq: vc.seq,
                    uses_fp: vc.uses_fp,
                    obligations: Vec::new(),
                    probe_return_paths: None,
                };
                let r1 = det_vc.declare_sym_scalar("probe_ret1", rty);
                let r2 = det_vc.declare_sym_scalar("probe_ret2", rty);
                let mut s1 = st.clone();
                s1.vars.insert("result".to_string(), (r1.clone(), rty));
                let mut s2 = st.clone();
                s2.vars.insert("result".to_string(), (r2.clone(), rty));
                let e1 = det_vc.eval_expr(ens, &s1, &st.pc);
                let e2 = det_vc.eval_expr(ens, &s2, &st.pc);
                let neq = if rty == HostScalarTy::F32 {
                    format!("(not (fp.eq {r1} {r2}))")
                } else {
                    format!("(not (= {r1} {r2}))")
                };
                let det_logic = if det_vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
                let mut det_vals = model_vars.clone();
                det_vals.push(r1);
                det_vals.push(r2);
                let q = format!(
                    "(set-option :produce-models true)\n(set-logic {det_logic})\n{}(assert {})\n(assert {e1})\n(assert {e2})\n(assert {neq})\n(check-sat)\n(get-value ({}))\n",
                    det_vc.decls,
                    st.pc,
                    det_vals.join(" ")
                );
                (Some(q), "check_determinism")
            }
        }
        (Some(_), ProcRetTy::Void) => (None, "skipped_void_proc"),
    };

    vc.probe_return_paths = Some(Vec::new());
    vc.exec_block(&proc_def.body, &mut st);
    if st.pc != "false" && proc_def.ret_ty == ProcRetTy::Void {
        if let Some(ref mut rps) = vc.probe_return_paths {
            rps.push(("fallthrough".to_string(), st.pc.clone()));
        }
    }
    let logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
    let return_path_queries = vc
        .probe_return_paths
        .unwrap_or_default()
        .into_iter()
        .map(|(label, path_pc)| {
            let q = format!(
                "(set-logic {logic})\n{}(assert {path_pc})\n(check-sat)\n",
                vc.decls
            );
            (label, q)
        })
        .collect();

    ProcProbeVc {
        logic,
        vac_query,
        ens_det_query,
        ens_status_hint,
        return_path_queries,
    }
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
        if matches!(
            check_smtlib2_satisfiable(&vac_query),
            SmtProofOutcome::UnsatProved { .. }
        ) {
            return Ok(HostObligationResult {
                name: format!("proc:{}", proc_def.name),
                proved: false,
                solver_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "VACUOUS_PRECONDITION: requires is unsatisfiable (contradictory)".to_string(),
            });
        }
    }

    vc.exec_block(&proc_def.body, &mut st);
    if st.pc != "false" {
        let fallthrough_pc = st.pc.clone();
        match proc_def.ret_ty {
            ProcRetTy::Void => {
                vc.check_all_outs_initialized_on_return(&fallthrough_pc, &st);
                if let Some(ens) = &proc_def.ensures {
                    let ens_ok = vc.eval_expr(ens, &st, &fallthrough_pc);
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
    let full_query = format!(
        "(set-logic {logic})\n{}{}\n(check-sat)\n",
        vc.decls,
        format!("(assert {disj})")
    );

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
            for (label, sym) in &vc.obligations {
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
                    let flat_model = model.split_whitespace().collect::<Vec<_>>().join(" ");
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

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_spec::host_proto::load_host_spec_sexp;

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
    fn nan_write_then_read_does_not_collapse_to_vacuous_unsat() {
        let src = r#"
(host_spec nan_rw_test
  (table T (cap 4) (field vals f32 (class hot)))
  (context pure (forbid alloc lock syscall))
  (single_owner
    (target T)
    (proc write_nan_read_and_fail_post
      (ctx pure)
      (write vals)
      (params (i u32))
      (returns f32)
      (requires { i < 4 })
      (ensures  { result == 42.0 })
      (set_col vals i { 0.0 / 0.0 })
      (let y f32 { vals[i] })
      (return y))))
"#;
        let spec = load_host_spec_sexp(src).expect("parse spec");
        let p = &spec.single_owner.as_ref().unwrap().procs[0];
        let res = prove_host_proc_smt(&spec, p).expect("run prover");
        assert!(
            !res.proved,
            "writing NaN and reading it back must not vacuously satisfy ensures result == 42.0"
        );
    }
}
