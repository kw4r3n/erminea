use super::{
    init_law_vc, init_proc_vc, smt_domain_pred, smt_field_range_pred, smt_sort, ProbeTargetKey,
    ProbeWriteSite, VcBuilder,
};
use erminea_spec::host_proc::{
    HostLawDef, HostProcDef, ProcCallArg, ProcExpr, ProcParamTy, ProcRetTy, ProcValTy,
};
use erminea_spec::host_proto::{HostFieldTy, HostScalarTy, HostSpecModule};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

fn proc_expr_any(expr: &ProcExpr, pred: &dyn Fn(&ProcExpr) -> bool) -> bool {
    if pred(expr) {
        return true;
    }
    match expr {
        ProcExpr::BoolLit(_)
        | ProcExpr::IntLit(_, _)
        | ProcExpr::FloatLit(_, _)
        | ProcExpr::Var(_, _)
        | ProcExpr::OutRead(_, _)
        | ProcExpr::SliceUnchanged { .. } => false,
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
        | ProcExpr::Not(inner)
        | ProcExpr::Old(inner, _) => proc_expr_any(inner, pred),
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

pub(crate) struct LawProbeVc {
    pub(crate) logic: &'static str,
    pub(crate) vac_query: String,
    pub(crate) assert_reach_queries: Vec<String>,
}

pub(crate) fn build_law_probe_vc(spec: &HostSpecModule, law_def: &HostLawDef) -> LawProbeVc {
    let (mut vc, mut st, model_vars) = init_law_vc(spec, law_def);
    if let Some(req) = &law_def.requires {
        let req_s = vc.eval_expr(req, &st, "true");
        st.pc = vc.bind_def("pc_req", "Bool", &req_s);
    }
    let pc_req = st.pc.clone();
    vc.law_assert_pcs = Some(Vec::new());
    vc.exec_block(&law_def.body, &mut st);
    let assert_pcs = vc.law_assert_pcs.take().unwrap_or_default();
    let logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
    let get_vals = if model_vars.is_empty() {
        String::new()
    } else {
        format!("(get-value ({}))\n", model_vars.join(" "))
    };
    let vac_query = format!(
        "(set-option :produce-models true)\n(set-logic {logic})\n{}(assert {pc_req})\n(check-sat)\n{get_vals}",
        vc.decls
    );
    let assert_reach_queries = assert_pcs
        .into_iter()
        .map(|pc| format!("(set-logic {logic})\n{}(assert {pc})\n(check-sat)\n", vc.decls))
        .collect();
    LawProbeVc {
        logic,
        vac_query,
        assert_reach_queries,
    }
}

fn decl_constrained_cand(
    det_vc: &mut VcBuilder<'_>,
    prefix: &str,
    target: &ProbeTargetKey,
) -> String {
    let elem_ty = target.elem_ty();
    let sym = det_vc.declare_sym_scalar(prefix, elem_ty);
    let mut asserted_range = false;
    if let ProbeTargetKey::Col(col_nm, cty) = target {
        if let Some(fd) = det_vc.target_table().find_field(col_nm) {
            if let Some(ft_nm) = &fd.fk_target {
                if let Some(ft) = det_vc.spec.find_foreign_table(ft_nm) {
                    let _ = writeln!(
                        det_vc.decls,
                        "(assert (bvult {sym} #x{:08x}))",
                        ft.cap as u32
                    );
                }
            }
            if let Some(ref dom) = fd.domain {
                if let Some(dp) = smt_domain_pred(&sym, *cty, dom) {
                    let _ = writeln!(det_vc.decls, "(assert {dp})");
                }
            }
            if let Some(rp) = smt_field_range_pred(&sym, *cty, fd) {
                let _ = writeln!(det_vc.decls, "(assert {rp})");
                asserted_range = true;
            }
        }
    }
    if elem_ty.is_float() && !asserted_range {
        let _ = writeln!(
            det_vc.decls,
            "(assert (and (not (fp.isNaN {sym})) (not (fp.isInfinite {sym}))))"
        );
    }
    sym
}

fn push_neq(terms: &mut Vec<String>, a: &str, b: &str, ty: ProcValTy) {
    if ty.is_float() {
        terms.push(format!("(not (fp.eq {a} {b}))"));
    } else {
        terms.push(format!("(not (= {a} {b}))"));
    }
}

pub(crate) fn build_proc_probe_vc(spec: &HostSpecModule, proc_def: &HostProcDef) -> ProcProbeVc {
    let (mut vc, mut st, model_vars) = init_proc_vc(spec, proc_def);
    if let Some(req) = &proc_def.requires {
        let req_s = vc.eval_expr(req, &st, "true");
        st.pc = vc.bind_def("pc_req", "Bool", &req_s);
    }
    let pc_req = st.pc.clone();
    let entry_st = st.clone();
    vc.proc_entry_st = Some(entry_st.clone());
    let req_logic = if vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
    let get_vals = if model_vars.is_empty() {
        String::new()
    } else {
        format!("(get-value ({}))\n", model_vars.join(" "))
    };
    let vac_query = format!(
        "(set-option :produce-models true)\n(set-logic {req_logic})\n{}(assert {})\n(check-sat)\n{get_vals}",
        vc.decls, pc_req
    );

    vc.probe_return_paths = Some(Vec::new());
    vc.probe_writes = Some(Vec::new());
    vc.exec_block(&proc_def.body, &mut st);
    if st.pc != "false" && proc_def.ret_ty == ProcRetTy::Void {
        if let Some(ref mut rps) = vc.probe_return_paths {
            rps.push(("fallthrough".to_string(), st.pc.clone()));
        }
    }
    let write_sites = vc.probe_writes.take().unwrap_or_default();

    let out_params: Vec<(&str, ProcValTy)> = proc_def
        .params
        .iter()
        .filter_map(|p| match p.ty {
            ProcParamTy::OutScalar(t) => Some((p.name.as_str(), t)),
            _ => None,
        })
        .collect();
    let has_any_output =
        proc_def.ret_ty != ProcRetTy::Void || !out_params.is_empty() || !write_sites.is_empty();
    let (ens_det_query, ens_status_hint) = match &proc_def.ensures {
        None => (None, "missing_ensures"),
        Some(_) if !has_any_output => (None, "skipped_void_proc"),
        Some(ens) => {
            let refs_output = proc_expr_any(ens, &|e| {
                matches!(e, ProcExpr::Var(n, _) if n == "result")
                    || matches!(e, ProcExpr::OutRead(_, _))
            });
            if write_sites.is_empty() && !refs_output {
                (
                    None,
                    if out_params.is_empty() {
                        "skipped_no_result_ref"
                    } else {
                        "skipped_no_output_ref"
                    },
                )
            } else {
                let mut det_vc = VcBuilder {
                    spec: vc.spec,
                    proc_def: vc.proc_def,
                    decls: vc.decls.clone(),
                    seq: vc.seq,
                    uses_fp: vc.uses_fp,
                    obligations: Vec::new(),
                    probe_return_paths: None,
                    probe_writes: None,
                    law_assert_pcs: None,
                    inductive_loop_depth: 0,
                    assume_finite_pure_float_ret: true,
                    pure_call_log: Vec::new(),
                    arr_bases: vc.arr_bases.clone(),
                    slice_range_defs: vc.slice_range_defs.clone(),
                    slice_range_deps: vc.slice_range_deps.clone(),
                    instantiated_slice_reads: vc.instantiated_slice_reads.clone(),
                    trusted_fk_bases: vc.trusted_fk_bases.clone(),
                    trusted_domain_bases: vc.trusted_domain_bases.clone(),
                    trusted_range_bases: vc.trusted_range_bases.clone(),
                    loop_stack: Vec::new(),
                    law_unroll_k: None,
                    inline_stack: Vec::new(),
                    proc_entry_st: Some(entry_st.clone()),
                    eval_old_state: Some(entry_st.clone()),
                };
                let mut s1 = entry_st.clone();
                let mut s2 = entry_st.clone();
                let mut det_vals = model_vars.clone();
                let mut diff_terms = Vec::new();
                if let ProcRetTy::Scalar(rty) = proc_def.ret_ty {
                    let r1 = det_vc.declare_sym_val("probe_ret1", rty);
                    let r2 = det_vc.declare_sym_val("probe_ret2", rty);
                    if rty.is_float() {
                        let _ = writeln!(
                            det_vc.decls,
                            "(assert (and (not (fp.isNaN {r1})) (not (fp.isInfinite {r1}))))"
                        );
                        let _ = writeln!(
                            det_vc.decls,
                            "(assert (and (not (fp.isNaN {r2})) (not (fp.isInfinite {r2}))))"
                        );
                    }
                    push_neq(&mut diff_terms, &r1, &r2, rty);
                    s1.vars.insert("result".to_string(), (r1.clone(), rty));
                    s2.vars.insert("result".to_string(), (r2.clone(), rty));
                    det_vals.push(r1);
                    det_vals.push(r2);
                }
                for &(oname, oty) in &out_params {
                    let o1 = det_vc.declare_sym_val(&format!("probe_out1_{oname}"), oty);
                    let o2 = det_vc.declare_sym_val(&format!("probe_out2_{oname}"), oty);
                    if oty.is_float() {
                        let _ = writeln!(
                            det_vc.decls,
                            "(assert (and (not (fp.isNaN {o1})) (not (fp.isInfinite {o1}))))"
                        );
                        let _ = writeln!(
                            det_vc.decls,
                            "(assert (and (not (fp.isNaN {o2})) (not (fp.isInfinite {o2}))))"
                        );
                    }
                    push_neq(&mut diff_terms, &o1, &o2, oty);
                    s1.outs
                        .insert(oname.to_string(), (o1.clone(), oty, "true".to_string()));
                    s2.outs
                        .insert(oname.to_string(), (o2.clone(), oty, "true".to_string()));
                    det_vals.push(o1);
                    det_vals.push(o2);
                }

                let mut target_arrs: BTreeMap<ProbeTargetKey, (String, String, String)> =
                    BTreeMap::new();
                let mut point_hist: BTreeMap<ProbeTargetKey, Vec<(String, String, String, String)>> =
                    BTreeMap::new();
                let mut final_checks: Vec<(String, ProbeTargetKey, String)> = Vec::new();
                for site in &write_sites {
                    let target = match site {
                        ProbeWriteSite::Point { target, .. }
                        | ProbeWriteSite::Range { target, .. } => target,
                    };
                    if !target_arrs.contains_key(target) {
                        let init_arr = match target {
                            ProbeTargetKey::Col(cn, _) => entry_st.cols[cn].0.clone(),
                            ProbeTargetKey::Fk(ft, fl, _) => {
                                entry_st.fks[&(ft.clone(), fl.clone())].0.clone()
                            }
                            ProbeTargetKey::Slice(sp, _) => entry_st.slices[sp].0.clone(),
                        };
                        target_arrs.insert(
                            target.clone(),
                            (init_arr.clone(), init_arr.clone(), init_arr),
                        );
                    }
                    let elem_ty = target.elem_ty();
                    let sort = format!("(Array (_ BitVec 32) {})", smt_sort(elem_ty));
                    match site {
                        ProbeWriteSite::Point { pc, target, idx } => {
                            let c1 = decl_constrained_cand(&mut det_vc, "prb_c1", target);
                            let c2 = decl_constrained_cand(&mut det_vc, "prb_c2", target);
                            let (mut a1, mut a2, init_a) = target_arrs[target].clone();
                            a1 = det_vc.bind_def(
                                "prb_w1",
                                &sort,
                                &format!("(ite {pc} (store {a1} {idx} {c1}) {a1})"),
                            );
                            a2 = det_vc.bind_def(
                                "prb_w2",
                                &sort,
                                &format!("(ite {pc} (store {a2} {idx} {c2}) {a2})"),
                            );
                            target_arrs.insert(target.clone(), (a1, a2, init_a));
                            point_hist.entry(target.clone()).or_default().push((
                                pc.clone(),
                                idx.clone(),
                                c1,
                                c2,
                            ));
                            final_checks.push((pc.clone(), target.clone(), idx.clone()));
                        }
                        ProbeWriteSite::Range {
                            pc,
                            target,
                            off,
                            len,
                        } => {
                            let w_off =
                                det_vc.declare_sym_scalar("probe_woff", HostScalarTy::U32);
                            let c1 = decl_constrained_cand(&mut det_vc, "prb_rc1", target);
                            let c2 = decl_constrained_cand(&mut det_vc, "prb_rc2", target);
                            let rng_base = det_vc.declare_sym_array("probe_rng_base", elem_ty);
                            if let ProbeTargetKey::Col(cn, _) = target {
                                if let Some(fd) = det_vc.target_table().find_field(cn) {
                                    det_vc
                                        .arr_bases
                                        .insert(rng_base.clone(), BTreeSet::from([rng_base.clone()]));
                                    if fd.fk_target.is_some() {
                                        det_vc.trusted_fk_bases.insert(rng_base.clone());
                                    }
                                    if fd.domain.is_some() {
                                        det_vc.trusted_domain_bases.insert(rng_base.clone());
                                    }
                                    if fd.has_range() {
                                        det_vc.trusted_range_bases.insert(rng_base.clone());
                                    }
                                }
                            }
                            let has_rng = det_vc.bind_def(
                                "prb_has_rng",
                                "Bool",
                                &format!("(and {pc} (bvugt {len} #x00000000))"),
                            );
                            let in_rng = det_vc.bind_def(
                                "prb_in_rng",
                                "Bool",
                                &format!("(and {pc} (bvult {w_off} {len}))"),
                            );
                            let w_idx = det_vc.bind_def(
                                "prb_widx",
                                "(_ BitVec 32)",
                                &format!("(bvadd {off} {w_off})"),
                            );
                            let mut rb1 = rng_base.clone();
                            let mut rb2 = rng_base;
                            if let Some(hist) = point_hist.get(target) {
                                for (p_pc, p_idx, pc1, pc2) in hist {
                                    let keep_cond = format!(
                                        "(and {p_pc} (or (bvult {p_idx} {off}) (bvuge (bvsub {p_idx} {off}) {len})))"
                                    );
                                    rb1 = det_vc.bind_def(
                                        "prb_rreplay1",
                                        &sort,
                                        &format!("(ite {keep_cond} (store {rb1} {p_idx} {pc1}) {rb1})"),
                                    );
                                    rb2 = det_vc.bind_def(
                                        "prb_rreplay2",
                                        &sort,
                                        &format!("(ite {keep_cond} (store {rb2} {p_idx} {pc2}) {rb2})"),
                                    );
                                }
                            }
                            let (a1, a2, init_a) = target_arrs[target].clone();
                            let new_a1 = det_vc.bind_def(
                                "prb_rw1",
                                &sort,
                                &format!(
                                    "(ite {has_rng} (ite {in_rng} (store {rb1} {w_idx} {c1}) {rb1}) {a1})"
                                ),
                            );
                            let new_a2 = det_vc.bind_def(
                                "prb_rw2",
                                &sort,
                                &format!(
                                    "(ite {has_rng} (ite {in_rng} (store {rb2} {w_idx} {c2}) {rb2}) {a2})"
                                ),
                            );
                            target_arrs.insert(target.clone(), (new_a1, new_a2, init_a));
                            det_vals.push(w_off);
                            det_vals.push(c1);
                            det_vals.push(c2);
                            final_checks.push((in_rng, target.clone(), w_idx));
                        }
                    }
                }

                for (target, (a1, a2, init_a)) in &target_arrs {
                    match target {
                        ProbeTargetKey::Col(cn, cty) => {
                            let bases = det_vc.arr_bases.get(init_a).cloned().unwrap_or_default();
                            det_vc.arr_bases.insert(a1.clone(), bases.clone());
                            det_vc.arr_bases.insert(a2.clone(), bases);
                            let _ = det_vc
                                .target_table()
                                .find_field(cn)
                                .is_some_and(|fd| matches!(fd.ty, HostFieldTy::Scalar(_)));
                            s1.cols.insert(cn.clone(), (a1.clone(), *cty));
                            s2.cols.insert(cn.clone(), (a2.clone(), *cty));
                        }
                        ProbeTargetKey::Fk(ft, fl, fty) => {
                            s1.fks
                                .insert((ft.clone(), fl.clone()), (a1.clone(), *fty));
                            s2.fks
                                .insert((ft.clone(), fl.clone()), (a2.clone(), *fty));
                        }
                        ProbeTargetKey::Slice(sp, sty) => {
                            s1.slices.insert(sp.clone(), (a1.clone(), *sty));
                            s2.slices.insert(sp.clone(), (a2.clone(), *sty));
                        }
                    }
                }

                for (g_pc, target, idx_s) in &final_checks {
                    let (a1, a2, _) = &target_arrs[target];
                    let elem_ty = target.elem_ty();
                    let v1 = format!("(select {a1} {idx_s})");
                    let v2 = format!("(select {a2} {idx_s})");
                    let neq_el = if elem_ty == HostScalarTy::F32 || elem_ty == HostScalarTy::F64 {
                        format!("(not (fp.eq {v1} {v2}))")
                    } else {
                        format!("(not (= {v1} {v2}))")
                    };
                    let term = if g_pc == "true" {
                        neq_el
                    } else {
                        format!("(and {g_pc} {neq_el})")
                    };
                    diff_terms.push(term);
                }

                let e1 = det_vc.eval_expr(ens, &s1, &pc_req);
                let e2 = det_vc.eval_expr(ens, &s2, &pc_req);
                let neq = if diff_terms.len() == 1 {
                    diff_terms.remove(0)
                } else {
                    format!("(or {})", diff_terms.join(" "))
                };
                let det_logic = if det_vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
                let q = format!(
                    "(set-option :produce-models true)\n(set-logic {det_logic})\n{}(assert {})\n(assert {e1})\n(assert {e2})\n(assert {neq})\n(check-sat)\n(get-value ({}))\n",
                    det_vc.decls,
                    pc_req,
                    det_vals.join(" ")
                );
                (Some(q), "check_determinism")
            }
        }
    };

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

