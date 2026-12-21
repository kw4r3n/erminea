//! `probe`: Counterexample & completeness probing for `HostSpecModule` and `SpecModule`.
//!
//! Surfaces three high-signal specification defects before code generation or tuning:
//! 1. **Vacuous preconditions / dead protocol steps** (contradictory `requires` or guards; hard error)
//! 2. **Under-constrained postconditions** (two distinct return values satisfying `ensures`; advisory)
//! 3. **Missing `ensures`, dead return paths, and tautological action guards** (advisory)

use crate::action_smt::{
    bv_hex, col_range_pred, range_pred_smt, smt_sort, SmtTranslateCtx,
};
use crate::host_proc_smt::build_proc_probe_vc;
use crate::host_proto_smt::probe_protocol_steps_smt;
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

fn flatten_model(model: &str) -> String {
    model.split_whitespace().collect::<Vec<_>>().join(" ")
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
        for proc_def in &so.procs {
            let pvc = build_proc_probe_vc(spec, proc_def);
            let proc_name = format!("proc::{}", proc_def.name);

            // 1. Precondition satisfiability (vacuity check with concrete witness).
            match run_smtlib2_query(&pvc.vac_query) {
                SmtProofOutcome::UnsatProved { .. } => {
                    vacuous_count += 1;
                    items.push(ProbeItemReport {
                        name: proc_name,
                        kind: "proc_precondition".to_string(),
                        status: "vacuous".to_string(),
                        witness: None,
                        detail: "requires precondition is unsatisfiable (contradictory)".to_string(),
                    });
                    continue;
                }
                SmtProofOutcome::SatCounterexample { model, .. } => {
                    let wit = if model.is_empty() {
                        None
                    } else {
                        Some(flatten_model(&model))
                    };
                    items.push(ProbeItemReport {
                        name: proc_name.clone(),
                        kind: "proc_precondition".to_string(),
                        status: "satisfiable".to_string(),
                        witness: wit,
                        detail: format!("precondition satisfiable ({})", pvc.logic),
                    });
                }
                SmtProofOutcome::SolverUnavailable => {
                    return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
                }
                SmtProofOutcome::SolverError { solver, detail } => {
                    return Err(format!(
                        "SMT solver `{solver}` error probing proc `{}`: {detail}",
                        proc_def.name
                    ));
                }
            }

            // 2. Postcondition completeness / determinism check.
            if let Some(det_q) = &pvc.ens_det_query {
                match run_smtlib2_query(det_q) {
                    SmtProofOutcome::UnsatProved { .. } => {
                        items.push(ProbeItemReport {
                            name: proc_name.clone(),
                            kind: "proc_postcondition".to_string(),
                            status: "deterministic".to_string(),
                            witness: None,
                            detail: "ensures uniquely determines scalar result under requires".to_string(),
                        });
                    }
                    SmtProofOutcome::SatCounterexample { model, .. } => {
                        advisory_count += 1;
                        let wit = if model.is_empty() {
                            None
                        } else {
                            Some(flatten_model(&model))
                        };
                        items.push(ProbeItemReport {
                            name: proc_name.clone(),
                            kind: "proc_postcondition".to_string(),
                            status: "under_constrained".to_string(),
                            witness: wit,
                            detail: "two distinct return values both satisfy requires && ensures".to_string(),
                        });
                    }
                    SmtProofOutcome::SolverUnavailable => {
                        return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
                    }
                    SmtProofOutcome::SolverError { solver, detail } => {
                        advisory_count += 1;
                        items.push(ProbeItemReport {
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
                        advisory_count += 1;
                        "proc has no (ensures ...) postcondition".to_string()
                    }
                    "skipped_side_effecting" => {
                        "determinism check skipped for mutating / out-param proc".to_string()
                    }
                    "skipped_no_result_ref" => {
                        "determinism check skipped because ensures does not reference result".to_string()
                    }
                    "skipped_calls_helper" => {
                        "determinism check skipped because ensures invokes a helper proc".to_string()
                    }
                    "skipped_void_proc" => {
                        "determinism check skipped for void-returning proc".to_string()
                    }
                    other => other.to_string(),
                };
                items.push(ProbeItemReport {
                    name: proc_name.clone(),
                    kind: "proc_postcondition".to_string(),
                    status: pvc.ens_status_hint.to_string(),
                    witness: None,
                    detail,
                });
            }

            // 3. Return-path reachability check.
            let mut dead_returns = 0usize;
            let total_returns = pvc.return_path_queries.len();
            for (rlabel, rq) in &pvc.return_path_queries {
                match check_smtlib2_satisfiable(rq) {
                    SmtProofOutcome::UnsatProved { .. } => {
                        dead_returns += 1;
                        advisory_count += 1;
                        items.push(ProbeItemReport {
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
                    SmtProofOutcome::SatCounterexample { .. }
                    | SmtProofOutcome::SolverError { .. } => {}
                }
            }
            if total_returns > 0 && dead_returns == 0 {
                items.push(ProbeItemReport {
                    name: proc_name,
                    kind: "proc_return_path".to_string(),
                    status: "all_reachable".to_string(),
                    witness: None,
                    detail: format!("all {total_returns} return path(s) are reachable under requires"),
                });
            }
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
            pre_invs.push(ctx.translate(&inv.expr, Some(ScalarType::Bool)).0);
        }

        let mut req_smts = Vec::with_capacity(act.requires.len());
        for req in &act.requires {
            let mut ctx =
                SmtTranslateCtx::new(tbl, &spec.states, &act.params, true, &mut select_sites);
            req_smts.push(ctx.translate(req, Some(ScalarType::Bool)).0);
        }
        // Snapshot pre-state select sites strictly before any post-state expressions could be translated.
        let pre_select_sites = select_sites;

        let cap_upper = match act.verify_tier {
            ActionVerifyTier::Bounded(max_n) => bv_hex(max_n),
            _ => "#x40000000".to_string(),
        };

        let build_pre_query = |extra_assert: &str| -> String {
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
            let _ = writeln!(q, "(assert (bvule capacity {cap_upper}))");
            let _ = writeln!(q, "(assert (bvult k capacity))");

            let mut get_vals = vec!["capacity".to_string(), "k".to_string()];
            for p in &act.params {
                let pname = format!("param_{}", p.name);
                let _ = writeln!(q, "(declare-const {pname} {})", smt_sort(p.ty));
                if let Some(rp) = range_pred_smt(&pname, p.ty, p.range, p.int_range) {
                    let _ = writeln!(q, "(assert {rp})");
                }
                get_vals.push(pname);
            }
            for st in &spec.states {
                let oname = format!("state_{}_old", st.name);
                let _ = writeln!(q, "(declare-const {oname} {})", smt_sort(st.ty));
                if let Some(rp) = range_pred_smt(&oname, st.ty, st.range, st.int_range) {
                    let _ = writeln!(q, "(assert {rp})");
                }
                get_vals.push(oname);
            }
            for col in tbl.columns.iter().filter(|c| c.ty.is_hot_32bit()) {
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
            for (cname, idx_s) in &pre_select_sites {
                if let Some(col) = tbl.find_column(cname) {
                    let sel = format!("(select col_{cname}_old {idx_s})");
                    if let Some(rp) = col_range_pred(col, &sel) {
                        let _ = writeln!(q, "(assert {rp})");
                    }
                }
            }
            for pinv in &pre_invs {
                let _ = writeln!(q, "(assert {pinv})");
            }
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

        // 1. Precondition satisfiability (invariants(pre) && requires(pre, params)).
        let vac_q = build_pre_query(&format!("(assert {req_conj})"));
        match run_smtlib2_query(&vac_q) {
            SmtProofOutcome::SatCounterexample { model, .. } => {
                items.push(ProbeItemReport {
                    name: act_label.clone(),
                    kind: "action_precondition".to_string(),
                    status: "satisfiable".to_string(),
                    witness: if model.is_empty() {
                        None
                    } else {
                        Some(flatten_model(&model))
                    },
                    detail: "invariants && requires satisfiable on pre-state".to_string(),
                });
            }
            SmtProofOutcome::UnsatProved { .. } => {
                vacuous_count += 1;
                items.push(ProbeItemReport {
                    name: act_label.clone(),
                    kind: "action_precondition".to_string(),
                    status: "vacuous".to_string(),
                    witness: None,
                    detail: "invariants && requires are unsatisfiable (vacuous action)".to_string(),
                });
                continue;
            }
            SmtProofOutcome::SolverUnavailable => {
                return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
            }
            SmtProofOutcome::SolverError { solver, detail } => {
                return Err(format!(
                    "SMT solver `{solver}` error probing action `{}`: {detail}",
                    act.name
                ));
            }
        }

        // 2. Guard boundary rejection check (invariants(pre) && !requires(pre, params)).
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
                        witness: if model.is_empty() {
                            None
                        } else {
                            Some(flatten_model(&model))
                        },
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
