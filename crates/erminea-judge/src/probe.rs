//! `probe`: Counterexample & completeness probing for `HostSpecModule` and `SpecModule`.
//!
//! Surfaces three high-signal specification defects before code generation or tuning:
//! 1. **Vacuous preconditions / dead protocol steps** (contradictory `requires` or guards; hard error)
//! 2. **Under-constrained postconditions** (two distinct return values satisfying `ensures`; advisory)
//! 3. **Missing `ensures`, dead return paths, and tautological action guards** (advisory)

use crate::action_smt::{emit_action_pre_decls, SmtTranslateCtx};
use crate::host_proc_smt::{build_law_probe_vc, build_proc_probe_vc};
use crate::host_proto_smt::probe_protocol_steps_smt;
use crate::smt_util::flatten_model;
use crate::{check_smtlib2_satisfiable, run_smtlib2_query, SmtProofOutcome};
use erminea_spec::host_proto::HostSpecModule;
use erminea_spec::{ActionVerifyTier, ScalarType, SpecModule};
use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeItemReport {
    pub name: String,
    pub kind: String,
    pub status: String,
    pub witness: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    pub ok: bool,
    pub kind: String,
    pub spec_name: String,
    pub items: Vec<ProbeItemReport>,
    pub summary: String,
}

erminea_spec::impl_struct_to_json!(ProbeItemReport {
    name,
    kind,
    status,
    witness,
    detail,
});

erminea_spec::impl_struct_to_json!(ProbeReport {
    ok,
    kind,
    spec_name,
    items,
    summary,
});

fn witness_opt(model: &str) -> Option<String> {
    if model.is_empty() {
        None
    } else {
        Some(flatten_model(model))
    }
}

fn eval_probe_outcome(
    outcome: SmtProofOutcome,
    err_ctx: &str,
    on_sat: impl FnOnce(Option<String>) -> ProbeItemReport,
    on_unsat: impl FnOnce() -> ProbeItemReport,
) -> Result<Result<ProbeItemReport, ProbeItemReport>, String> {
    match outcome {
        SmtProofOutcome::SatCounterexample { model, .. } => Ok(Ok(on_sat(witness_opt(&model)))),
        SmtProofOutcome::UnsatProved { .. } => Ok(Err(on_unsat())),
        SmtProofOutcome::SolverUnavailable => {
            Err("SMT solver (bitwuzla/z3) unavailable".to_string())
        }
        SmtProofOutcome::SolverError { solver, detail } => {
            Err(format!("SMT solver `{solver}` error {err_ctx}: {detail}"))
        }
    }
}

/// Probes a `HostSpecModule` for vacuous `(proc ...)` preconditions, under-constrained scalar
/// `(ensures ...)`, unreachable `(return ...)` branches, and dead `(protocol ...)` steps.
///
/// `ok` is `true` iff no `vacuous` proc or protocol step was found (`missing_ensures`,
/// `under_constrained`, and `unreachable_return` are reported as advisory findings).
pub fn probe_host_spec_smt(spec: &HostSpecModule) -> Result<ProbeReport, String> {
    let mut items = Vec::new();
    let mut vacuous_count = 0usize;
    let mut advisory_count = 0usize;

    if let Some(so) = &spec.single_owner {
        let per_proc = crate::par_map_ordered(&so.procs, |proc_def| -> Result<(Vec<ProbeItemReport>, usize, usize), String> {
            let mut local_items = Vec::new();
            let mut local_vac = 0usize;
            let mut local_adv = 0usize;
            let pvc = build_proc_probe_vc(spec, proc_def);
            let proc_name = format!("proc::{}", proc_def.name);

            match eval_probe_outcome(
                run_smtlib2_query(&pvc.vac_query),
                &format!("probing proc `{}`", proc_def.name),
                |wit| ProbeItemReport {
                    name: proc_name.clone(),
                    kind: "proc_precondition".to_string(),
                    status: "satisfiable".to_string(),
                    witness: wit,
                    detail: format!("precondition satisfiable ({})", pvc.logic),
                },
                || ProbeItemReport {
                    name: proc_name.clone(),
                    kind: "proc_precondition".to_string(),
                    status: "vacuous".to_string(),
                    witness: None,
                    detail: "requires precondition is unsatisfiable (contradictory)".to_string(),
                },
            )? {
                Ok(item) => local_items.push(item),
                Err(item) => {
                    local_vac += 1;
                    local_items.push(item);
                    return Ok((local_items, local_vac, local_adv));
                }
            }

            if let Some(det_q) = &pvc.ens_det_query {
                match run_smtlib2_query(det_q) {
                    SmtProofOutcome::UnsatProved { .. } => {
                        local_items.push(ProbeItemReport {
                            name: proc_name.clone(),
                            kind: "proc_postcondition".to_string(),
                            status: "deterministic".to_string(),
                            witness: None,
                            detail: "ensures uniquely determines procedure output(s) under requires".to_string(),
                        });
                    }
                    SmtProofOutcome::SatCounterexample { model, .. } => {
                        local_adv += 1;
                        local_items.push(ProbeItemReport {
                            name: proc_name.clone(),
                            kind: "proc_postcondition".to_string(),
                            status: "under_constrained".to_string(),
                            witness: witness_opt(&model),
                            detail: "two distinct output/post-state outcomes both satisfy requires && ensures".to_string(),
                        });
                    }
                    SmtProofOutcome::SolverUnavailable => {
                        return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
                    }
                    SmtProofOutcome::SolverError { solver, detail } => {
                        local_adv += 1;
                        local_items.push(ProbeItemReport {
                            name: proc_name.clone(),
                            kind: "proc_postcondition".to_string(),
                            status: "probe_error".to_string(),
                            witness: None,
                            detail: format!("solver `{solver}` error: {detail}"),
                        });
                    }
                }
            } else {
                let detail = match pvc.ens_status_hint {
                    "missing_ensures" => {
                        local_adv += 1;
                        "proc has no (ensures ...) postcondition".to_string()
                    }
                    "skipped_side_effecting" => {
                        "determinism check skipped for table/slice-mutating proc".to_string()
                    }
                    "skipped_no_result_ref" => {
                        "determinism check skipped because ensures does not reference result".to_string()
                    }
                    "skipped_no_output_ref" => {
                        "determinism check skipped because ensures does not reference result or (out ...) parameters".to_string()
                    }
                    "skipped_calls_helper" => {
                        "determinism check skipped because ensures invokes a helper proc".to_string()
                    }
                    "skipped_void_proc" => {
                        "determinism check skipped for void-returning proc with no (out ...) parameters".to_string()
                    }
                    other => other.to_string(),
                };
                local_items.push(ProbeItemReport {
                    name: proc_name.clone(),
                    kind: "proc_postcondition".to_string(),
                    status: pvc.ens_status_hint.to_string(),
                    witness: None,
                    detail,
                });
            }

            // 3. Return-path reachability check.
            let mut dead_returns = 0usize;
            let mut error_returns = 0usize;
            let total_returns = pvc.return_path_queries.len();
            for (rlabel, rq) in &pvc.return_path_queries {
                match check_smtlib2_satisfiable(rq) {
                    SmtProofOutcome::UnsatProved { .. } => {
                        dead_returns += 1;
                        local_adv += 1;
                        local_items.push(ProbeItemReport {
                            name: format!("{proc_name}::{rlabel}"),
                            kind: "proc_return_path".to_string(),
                            status: "unreachable_return".to_string(),
                            witness: None,
                            detail: format!("return branch `{rlabel}` is unreachable under requires"),
                        });
                    }
                    SmtProofOutcome::SolverUnavailable => {
                        return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
                    }
                    SmtProofOutcome::SolverError { solver, detail } => {
                        error_returns += 1;
                        local_adv += 1;
                        local_items.push(ProbeItemReport {
                            name: format!("{proc_name}::{rlabel}"),
                            kind: "proc_return_path".to_string(),
                            status: "probe_error".to_string(),
                            witness: None,
                            detail: format!("solver `{solver}` error checking `{rlabel}`: {detail}"),
                        });
                    }
                    SmtProofOutcome::SatCounterexample { .. } => {}
                }
            }
            if total_returns > 0 && dead_returns == 0 && error_returns == 0 {
                local_items.push(ProbeItemReport {
                    name: proc_name,
                    kind: "proc_return_path".to_string(),
                    status: "all_reachable".to_string(),
                    witness: None,
                    detail: format!("all {total_returns} return path(s) are reachable under requires"),
                });
            }
            Ok((local_items, local_vac, local_adv))
        });
        for res in per_proc {
            let (p_items, p_vac, p_adv) = res?;
            items.extend(p_items);
            vacuous_count += p_vac;
            advisory_count += p_adv;
        }
        let per_law = crate::par_map_ordered(&so.laws, |law_def| -> Result<(Vec<ProbeItemReport>, usize, usize), String> {
            let mut local_items = Vec::new();
            let mut local_vac = 0usize;
            let mut local_adv = 0usize;
            let lvc = build_law_probe_vc(spec, law_def);
            let law_name = format!("law::{}", law_def.name);
            match eval_probe_outcome(
                run_smtlib2_query(&lvc.vac_query),
                &format!("probing law `{}`", law_def.name),
                |wit| ProbeItemReport {
                    name: law_name.clone(),
                    kind: "law_precondition".to_string(),
                    status: "satisfiable".to_string(),
                    witness: wit,
                    detail: format!("law precondition satisfiable ({})", lvc.logic),
                },
                || ProbeItemReport {
                    name: law_name.clone(),
                    kind: "law_precondition".to_string(),
                    status: "vacuous".to_string(),
                    witness: None,
                    detail: "law requires precondition is unsatisfiable (contradictory)".to_string(),
                },
            )? {
                Ok(item) => local_items.push(item),
                Err(item) => {
                    local_vac += 1;
                    local_items.push(item);
                    return Ok((local_items, local_vac, local_adv));
                }
            }
            let mut any_reachable = false;
            for (ai, aq) in lvc.assert_reach_queries.iter().enumerate() {
                match check_smtlib2_satisfiable(aq) {
                    SmtProofOutcome::SatCounterexample { .. } => {
                        any_reachable = true;
                    }
                    SmtProofOutcome::UnsatProved { .. } => {
                        local_adv += 1;
                        local_items.push(ProbeItemReport {
                            name: format!("{law_name}::assert#{ai}"),
                            kind: "law_assert".to_string(),
                            status: "unreachable_law_assert".to_string(),
                            witness: None,
                            detail: format!("law assertion #{ai} is unreachable under requires"),
                        });
                    }
                    SmtProofOutcome::SolverUnavailable => {
                        return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
                    }
                    SmtProofOutcome::SolverError { solver, detail } => {
                        local_adv += 1;
                        local_items.push(ProbeItemReport {
                            name: format!("{law_name}::assert#{ai}"),
                            kind: "law_assert".to_string(),
                            status: "probe_error".to_string(),
                            witness: None,
                            detail: format!("solver `{solver}` error checking law assert #{ai}: {detail}"),
                        });
                    }
                }
            }
            if !lvc.assert_reach_queries.is_empty() && !any_reachable {
                local_vac += 1;
                local_items.push(ProbeItemReport {
                    name: law_name,
                    kind: "law_assert".to_string(),
                    status: "vacuous".to_string(),
                    witness: None,
                    detail: "no assertion site in law is reachable under requires".to_string(),
                });
            }
            Ok((local_items, local_vac, local_adv))
        });
        for res in per_law {
            let (l_items, l_vac, l_adv) = res?;
            items.extend(l_items);
            vacuous_count += l_vac;
            advisory_count += l_adv;
        }
    }

    if let Some(proto) = &spec.protocol {
        for (step_name, witness_opt) in probe_protocol_steps_smt(proto)? {
            match witness_opt {
                Some(wit) => {
                    items.push(ProbeItemReport {
                        name: format!("protocol::{}::{step_name}", proto.name),
                        kind: "protocol_step".to_string(),
                        status: "reachable".to_string(),
                        witness: Some(wit),
                        detail: "step guard is satisfiable under protocol invariants".to_string(),
                    });
                }
                None => {
                    vacuous_count += 1;
                    items.push(ProbeItemReport {
                        name: format!("protocol::{}::{step_name}", proto.name),
                        kind: "protocol_step".to_string(),
                        status: "vacuous".to_string(),
                        witness: None,
                        detail: "step guard is unsatisfiable under protocol invariants".to_string(),
                    });
                }
            }
        }
    }

    let ok = vacuous_count == 0;
    let summary = format!(
        "host_spec `{}`: {} item(s), {} vacuous, {} advisory",
        spec.name,
        items.len(),
        vacuous_count,
        advisory_count
    );
    Ok(ProbeReport {
        ok,
        kind: "host_spec".to_string(),
        spec_name: spec.name.clone(),
        items,
        summary,
    })
}

/// Probes a `SpecModule`'s discrete `(action ...)` blocks for vacuous preconditions and
/// guard boundary rejection witnesses.
///
/// Snapshots `pre_select_sites` strictly before any post-state translation so `vac_q` and
/// guard-boundary queries never reference `state_*_new` or `col_*_new`.
pub fn probe_spec_module_smt(spec: &SpecModule) -> Result<ProbeReport, String> {
    let mut items = Vec::new();
    let mut vacuous_count = 0usize;
    let mut advisory_count = 0usize;

    for act in &spec.discrete_actions {
        let act_label = format!("action::{}", act.name);
        if act.verify_tier == ActionVerifyTier::Assumed {
            items.push(ProbeItemReport {
                name: act_label,
                kind: "action_precondition".to_string(),
                status: "skipped_assumed".to_string(),
                witness: None,
                detail: "action uses (verify assumed)".to_string(),
            });
            continue;
        }

        let tbl = spec
            .find_table(&act.table)
            .ok_or_else(|| format!("table `{}` not found for action `{}`", act.table, act.name))?;
        let invs: Vec<_> = spec
            .invariants
            .iter()
            .filter(|i| i.table == tbl.name)
            .collect();

        let mut select_sites: Vec<(String, String)> = Vec::new();
        let mut pre_invs = Vec::with_capacity(invs.len());
        for inv in &invs {
            let mut ctx = SmtTranslateCtx::new(tbl, &spec.states, &[], true, &mut select_sites);
            let inv_s = ctx.translate(&inv.expr, Some(ScalarType::Bool)).0;
            pre_invs.push(inv_s);
            for (_, bexpr) in ctx.read_bounds {
                pre_invs.push(bexpr);
            }
        }

        let mut req_smts = Vec::with_capacity(act.requires.len());
        for req in &act.requires {
            let mut ctx =
                SmtTranslateCtx::new(tbl, &spec.states, &act.params, true, &mut select_sites);
            let rs = ctx.translate(req, Some(ScalarType::Bool)).0;
            for (_, bexpr) in ctx.read_bounds {
                req_smts.push(bexpr);
            }
            req_smts.push(rs);
        }
        // Snapshot pre-state select sites strictly before any post-state expressions could be translated.
        let pre_select_sites = select_sites;

        let build_pre_query = |extra_assert: &str| -> String {
            let mut q = String::new();
            let get_vals = emit_action_pre_decls(
                &mut q,
                tbl,
                &spec.states,
                &act.params,
                act.verify_tier,
                &pre_select_sites,
                &pre_invs,
                true,
            );
            let _ = writeln!(q, "{extra_assert}");
            let _ = writeln!(q, "(check-sat)");
            let _ = writeln!(q, "(get-value ({}))", get_vals.join(" "));
            q
        };

        let req_conj = if req_smts.is_empty() {
            "true".to_string()
        } else if req_smts.len() == 1 {
            req_smts[0].clone()
        } else {
            format!("(and {})", req_smts.join(" "))
        };

        let vac_q = build_pre_query(&format!("(assert {req_conj})"));
        match eval_probe_outcome(
            run_smtlib2_query(&vac_q),
            &format!("probing action `{}`", act.name),
            |wit| ProbeItemReport {
                name: act_label.clone(),
                kind: "action_precondition".to_string(),
                status: "satisfiable".to_string(),
                witness: wit,
                detail: "invariants && requires satisfiable on pre-state".to_string(),
            },
            || ProbeItemReport {
                name: act_label.clone(),
                kind: "action_precondition".to_string(),
                status: "vacuous".to_string(),
                witness: None,
                detail: "invariants && requires are unsatisfiable (vacuous action)".to_string(),
            },
        )? {
            Ok(item) => items.push(item),
            Err(item) => {
                vacuous_count += 1;
                items.push(item);
                continue;
            }
        }

        if req_smts.is_empty() {
            advisory_count += 1;
            items.push(ProbeItemReport {
                name: act_label,
                kind: "action_guard_boundary".to_string(),
                status: "unconstrained_guard".to_string(),
                witness: None,
                detail: "action has no (requires ...) guard".to_string(),
            });
        } else {
            let rej_q = build_pre_query(&format!("(assert (not {req_conj}))"));
            match run_smtlib2_query(&rej_q) {
                SmtProofOutcome::SatCounterexample { model, .. } => {
                    items.push(ProbeItemReport {
                        name: act_label,
                        kind: "action_guard_boundary".to_string(),
                        status: "rejects_invalid_input".to_string(),
                        witness: witness_opt(&model),
                        detail: "found pre-state/param witness rejected by requires".to_string(),
                    });
                }
                SmtProofOutcome::UnsatProved { .. } => {
                    advisory_count += 1;
                    items.push(ProbeItemReport {
                        name: act_label,
                        kind: "action_guard_boundary".to_string(),
                        status: "tautological_guard".to_string(),
                        witness: None,
                        detail: "requires is implied by invariants for all inputs (never rejects)".to_string(),
                    });
                }
                SmtProofOutcome::SolverUnavailable => {
                    return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
                }
                SmtProofOutcome::SolverError { solver, detail } => {
                    advisory_count += 1;
                    items.push(ProbeItemReport {
                        name: act_label,
                        kind: "action_guard_boundary".to_string(),
                        status: "probe_error".to_string(),
                        witness: None,
                        detail: format!("solver `{solver}` error: {detail}"),
                    });
                }
            }
        }
    }

    let ok = vacuous_count == 0;
    let summary = format!(
        "spec `{}`: {} item(s), {} vacuous, {} advisory",
        spec.name,
        items.len(),
        vacuous_count,
        advisory_count
    );
    Ok(ProbeReport {
        ok,
        kind: "spec_module".to_string(),
        spec_name: spec.name.clone(),
        items,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_spec::host_proto::load_host_spec_sexp;

    fn post_status(rep: &ProbeReport, proc_name: &str) -> String {
        rep.items
            .iter()
            .find(|it| {
                it.name == format!("proc::{proc_name}") && it.kind == "proc_postcondition"
            })
            .map(|it| it.status.clone())
            .unwrap_or_default()
    }

    #[test]
    fn probe_wire_codec_writer_detects_missing_byte_constraints() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/domain_probes/wire_codec_writer.spec.ermn"
        );
        let spec = erminea_spec::host_proto::load_host_spec_from_path(std::path::Path::new(path))
            .expect("load wire_codec_writer.spec.ermn");
        let rep = probe_host_spec_smt(&spec).expect("probe wire_codec_writer");
        assert!(rep.ok, "unexpected vacuous proc: {rep:?}");
        assert_eq!(post_status(&rep, "write_frame_header_12b"), "deterministic");
        assert_eq!(
            post_status(&rep, "append_tlv_bytes_proved"),
            "under_constrained"
        );
    }

    #[test]
    fn probe_set_col_and_pure_helper_congruence() {
        let src = r#"
(host_spec probe_write_det
  (table Scores (cap 64) (field score u32))
  (context pure (forbid alloc lock syscall))
  (single_owner (target Scores)
    (proc helper_fn
      (ctx pure)
      (params (x u32))
      (returns u32)
      (return { x }))
    (proc set_row_exact
      (ctx pure)
      (write score)
      (params (idx u32))
      (requires { idx < 64 })
      (returns u32)
      (ensures { result == 7 && score[idx] == 7 })
      (set_col score idx 7)
      (return 7))
    (proc set_row_weak
      (ctx pure)
      (write score)
      (params (idx u32))
      (requires { idx < 64 })
      (returns u32)
      (ensures { result == 7 })
      (set_col score idx 7)
      (return 7))
    (proc set_row_cond
      (ctx pure)
      (write score)
      (params (idx u32) (do_write u32))
      (requires { idx < 64 })
      (returns u32)
      (ensures { (do_write == 0 ==> result == 0) && (do_write != 0 ==> (result == 1 && score[idx] == 9)) })
      (when { do_write == 0 }
        (return 0))
      (set_col score idx 9)
      (return 1))
    (proc call_helper_exact
      (ctx pure)
      (params (x u32))
      (returns u32)
      (ensures { result == helper_fn(x) })
      (return { helper_fn(x) }))))
"#;
        let spec = load_host_spec_sexp(src).expect("parse probe_write_det");
        let rep = probe_host_spec_smt(&spec).expect("probe probe_write_det");
        assert!(rep.ok, "unexpected vacuous proc: {rep:?}");
        assert_eq!(post_status(&rep, "set_row_exact"), "deterministic");
        assert_eq!(post_status(&rep, "set_row_weak"), "under_constrained");
        assert_eq!(post_status(&rep, "set_row_cond"), "deterministic");
        assert_eq!(post_status(&rep, "call_helper_exact"), "deterministic");
    }
}
