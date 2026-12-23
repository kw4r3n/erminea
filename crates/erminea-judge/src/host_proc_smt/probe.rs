use super::{init_proc_vc, VcBuilder};
use erminea_spec::host_proc::{HostProcDef, ProcCallArg, ProcExpr, ProcParamTy, ProcRetTy};
use erminea_spec::host_proto::{HostScalarTy, HostSpecModule};

fn proc_expr_any(expr: &ProcExpr, pred: &dyn Fn(&ProcExpr) -> bool) -> bool {
    if pred(expr) {
        return true;
    }
    match expr {
        ProcExpr::BoolLit(_)
        | ProcExpr::IntLit(_, _)
        | ProcExpr::FloatLit(_, _)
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

    let out_params: Vec<(&str, HostScalarTy)> = proc_def
        .params
        .iter()
        .filter_map(|p| match p.ty {
            ProcParamTy::OutScalar(t) => Some((p.name.as_str(), t)),
            _ => None,
        })
        .collect();
    let has_any_output = proc_def.ret_ty != ProcRetTy::Void || !out_params.is_empty();
    let (ens_det_query, ens_status_hint) = match &proc_def.ensures {
        None => (None, "missing_ensures"),
        Some(_) if !has_any_output => (None, "skipped_void_proc"),
        Some(_) if !proc_def.is_pure_multi_output() => (None, "skipped_side_effecting"),
        Some(ens) => {
            let refs_output = proc_expr_any(ens, &|e| {
                matches!(e, ProcExpr::Var(n, _) if n == "result")
                    || matches!(e, ProcExpr::OutRead(_, _))
            });
            if !refs_output {
                (
                    None,
                    if out_params.is_empty() {
                        "skipped_no_result_ref"
                    } else {
                        "skipped_no_output_ref"
                    },
                )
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
                    arr_bases: vc.arr_bases.clone(),
                    trusted_fk_bases: vc.trusted_fk_bases.clone(),
                    trusted_domain_bases: vc.trusted_domain_bases.clone(),
                    trusted_range_bases: vc.trusted_range_bases.clone(),
                    loop_stack: Vec::new(),
                };
                let mut s1 = st.clone();
                let mut s2 = st.clone();
                let mut det_vals = model_vars.clone();
                let mut diff_terms = Vec::new();
                let push_neq = |terms: &mut Vec<String>, a: &str, b: &str, ty: HostScalarTy| {
                    if ty == HostScalarTy::F32 {
                        terms.push(format!("(not (fp.eq {a} {b}))"));
                    } else {
                        terms.push(format!("(not (= {a} {b}))"));
                    }
                };
                if let ProcRetTy::Scalar(rty) = proc_def.ret_ty {
                    let r1 = det_vc.declare_sym_scalar("probe_ret1", rty);
                    let r2 = det_vc.declare_sym_scalar("probe_ret2", rty);
                    push_neq(&mut diff_terms, &r1, &r2, rty);
                    s1.vars.insert("result".to_string(), (r1.clone(), rty));
                    s2.vars.insert("result".to_string(), (r2.clone(), rty));
                    det_vals.push(r1);
                    det_vals.push(r2);
                }
                for &(oname, oty) in &out_params {
                    let o1 = det_vc.declare_sym_scalar(&format!("probe_out1_{oname}"), oty);
                    let o2 = det_vc.declare_sym_scalar(&format!("probe_out2_{oname}"), oty);
                    push_neq(&mut diff_terms, &o1, &o2, oty);
                    s1.outs
                        .insert(oname.to_string(), (o1.clone(), oty, "true".to_string()));
                    s2.outs
                        .insert(oname.to_string(), (o2.clone(), oty, "true".to_string()));
                    det_vals.push(o1);
                    det_vals.push(o2);
                }
                let e1 = det_vc.eval_expr(ens, &s1, &st.pc);
                let e2 = det_vc.eval_expr(ens, &s2, &st.pc);
                let neq = if diff_terms.len() == 1 {
                    diff_terms.remove(0)
                } else {
                    format!("(or {})", diff_terms.join(" "))
                };
                let det_logic = if det_vc.uses_fp { "QF_ABVFP" } else { "QF_ABV" };
                let q = format!(
                    "(set-option :produce-models true)\n(set-logic {det_logic})\n{}(assert {})\n(assert {e1})\n(assert {e2})\n(assert {neq})\n(check-sat)\n(get-value ({}))\n",
                    det_vc.decls,
                    st.pc,
                    det_vals.join(" ")
                );
                (Some(q), "check_determinism")
            }
        }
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

