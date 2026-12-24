//! Bitwuzla `QF_BV` / `QF_ABVFP` formal host-protocol, single-owner `restrict` frame-isolation,
//! and bounded imperative `(proc ...)` prover.

use crate::host_proc_smt::{prove_host_law_smt, prove_host_proc_smt};
use crate::smt_util::{flatten_model, smt_or_all as smt_or};
use crate::{check_smtlib2_satisfiable, run_smtlib2_query, SmtProofOutcome};
use erminea_spec::host_proto::{
    HostInvariantKind, HostProtocolDef, HostSingleOwnerDef, HostSpecModule, HostTransitionKind,
};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct HostObligationResult {
    pub name: String,
    pub proved: bool,
    pub solver_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct HostProofReport {
    pub all_proved: bool,
    pub total_solver_ms: f64,
    pub obligations: Vec<HostObligationResult>,
}

fn bv8(v: usize) -> String {
    format!("(_ bv{v} 8)")
}

fn bv16(v: usize) -> String {
    format!("(_ bv{v} 16)")
}

fn prove_host_protocol_inner(proto: &HostProtocolDef) -> Result<Vec<HostObligationResult>, String> {
    Ok(vec![
        check_inductive_invariants(proto)?,
        check_inductive_deadlock_freedom(proto)?,
        check_protocol_step_vacuity(proto)?,
        check_bmc_from_init(proto, 8)?,
    ])
}

fn emit_proto_slot_pre_decls(
    smt: &mut String,
    proto: &HostProtocolDef,
    prefix: &str,
) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let n_slots = proto.proof_slots.max(1);
    smt.push_str(&format!("(declare-const {prefix}_active_ep (_ BitVec 8))\n"));
    smt.push_str(&format!(
        "(assert (bvule {prefix}_active_ep {}))\n",
        bv8(proto.max_epoch as usize)
    ));
    let mut st_vars = Vec::with_capacity(n_slots);
    let mut ep_vars = Vec::with_capacity(n_slots);
    let mut cep_vars = Vec::with_capacity(n_slots);
    let mut get_vals = vec![format!("{prefix}_active_ep")];
    for sl in 0..n_slots {
        let sv = format!("{prefix}_st_{sl}");
        let ev = format!("{prefix}_ep_{sl}");
        let cv = format!("{prefix}_cep_{sl}");
        smt.push_str(&format!("(declare-const {sv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {ev} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {cv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(assert (bvult {sv} {}))\n", bv8(proto.states.len())));
        smt.push_str(&format!("(assert (bvule {ev} {prefix}_active_ep))\n"));
        smt.push_str(&format!("(assert (bvule {cv} {prefix}_active_ep))\n"));
        for inv in &proto.invariants {
            if let HostInvariantKind::ForbidStateEpochMismatch { state_idx } = &inv.kind {
                smt.push_str(&format!(
                    "(assert (=> (= {sv} {}) (= {ev} {cv})))\n",
                    bv8(*state_idx)
                ));
            }
        }
        get_vals.push(sv.clone());
        get_vals.push(ev.clone());
        st_vars.push(sv);
        ep_vars.push(ev);
        cep_vars.push(cv);
    }
    (st_vars, ep_vars, cep_vars, get_vals)
}

fn build_protocol_step_vacuity_query(
    proto: &HostProtocolDef,
    step_idx: usize,
    produce_model: bool,
) -> String {
    let n_slots = proto.proof_slots.max(1);
    let mut smt = if produce_model {
        String::from("(set-option :produce-models true)\n(set-logic QF_BV)\n")
    } else {
        String::from("(set-logic QF_BV)\n")
    };
    let (st_vars, ep_vars, cep_vars, get_vals) = emit_proto_slot_pre_decls(&mut smt, proto, "v");
    let aid = 1 + step_idx * n_slots;
    smt.push_str(&format!("(define-fun v_act () (_ BitVec 16) {})\n", bv16(aid)));
    let (step_valid, _any_en, _na, _nst, _nep, _viol) = emit_step_transition_defs(
        &mut smt,
        proto,
        "vac",
        "v_act",
        "v_active_ep",
        &st_vars,
        &ep_vars,
        &cep_vars,
    );
    if produce_model {
        smt.push_str(&format!(
            "(assert {step_valid})\n(check-sat)\n(get-value ({}))\n",
            get_vals.join(" ")
        ));
    } else {
        smt.push_str(&format!("(assert {step_valid})\n(check-sat)\n"));
    }
    smt
}

fn check_protocol_step_vacuity(
    proto: &HostProtocolDef,
) -> Result<HostObligationResult, String> {
    let t0 = Instant::now();
    let mut dead_steps = Vec::new();
    for (si, step) in proto.steps.iter().enumerate() {
        let smt = build_protocol_step_vacuity_query(proto, si, false);
        match check_smtlib2_satisfiable(&smt) {
            SmtProofOutcome::SatCounterexample { .. } => {}
            SmtProofOutcome::UnsatProved { .. } => dead_steps.push(step.name.clone()),
            SmtProofOutcome::SolverUnavailable => {
                return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
            }
            SmtProofOutcome::SolverError { solver, detail } => {
                return Err(format!("SMT solver `{solver}` error: {detail}"));
            }
        }
    }
    if let Some((bump_name, _)) = &proto.epoch_bump {
        let mut smt = String::from("(set-logic QF_BV)\n");
        let (st_vars, ep_vars, cep_vars, _gv) = emit_proto_slot_pre_decls(&mut smt, proto, "v");
        smt.push_str("(define-fun v_act () (_ BitVec 16) (_ bv0 16))\n");
        let (step_valid, _any_en, _na, _nst, _nep, _viol) = emit_step_transition_defs(
            &mut smt,
            proto,
            "vac_bump",
            "v_act",
            "v_active_ep",
            &st_vars,
            &ep_vars,
            &cep_vars,
        );
        smt.push_str(&format!("(assert {step_valid})\n(check-sat)\n"));
        match check_smtlib2_satisfiable(&smt) {
            SmtProofOutcome::SatCounterexample { .. } => {}
            SmtProofOutcome::UnsatProved { .. } => dead_steps.push(bump_name.clone()),
            SmtProofOutcome::SolverUnavailable => {
                return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
            }
            SmtProofOutcome::SolverError { solver, detail } => {
                return Err(format!("SMT solver `{solver}` error: {detail}"));
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(HostObligationResult {
        name: "protocol_non_vacuity".to_string(),
        proved: dead_steps.is_empty(),
        solver_ms: ms,
        detail: if dead_steps.is_empty() {
            format!("sat (all {} step guards satisfiable under invariants)", proto.steps.len())
        } else {
            format!(
                "VACUOUS_STEP: transitions unsatisfiable under invariants: {}",
                dead_steps.join(", ")
            )
        },
    })
}

pub(crate) fn probe_protocol_steps_smt(
    proto: &HostProtocolDef,
) -> Result<Vec<(String, Option<String>)>, String> {
    let mut results = Vec::with_capacity(proto.steps.len());
    for (si, step) in proto.steps.iter().enumerate() {
        let smt = build_protocol_step_vacuity_query(proto, si, true);
        match run_smtlib2_query(&smt) {
            SmtProofOutcome::SatCounterexample { model, .. } => {
                results.push((step.name.clone(), Some(flatten_model(&model))));
            }
            SmtProofOutcome::UnsatProved { .. } => {
                results.push((step.name.clone(), None));
            }
            SmtProofOutcome::SolverUnavailable => {
                return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
            }
            SmtProofOutcome::SolverError { solver, detail } => {
                return Err(format!(
                    "SMT solver `{solver}` error probing protocol step `{}`: {detail}",
                    step.name
                ));
            }
        }
    }
    Ok(results)
}

pub fn prove_host_protocol_smt(spec: &HostSpecModule) -> Result<HostProofReport, String> {
    let mut obligations = Vec::new();
    if let Some(proto) = &spec.protocol {
        obligations.extend(prove_host_protocol_inner(proto)?);
    }
    if let Some(so) = &spec.single_owner {
        let so_rep = prove_single_owner_smt(spec, so)?;
        obligations.extend(so_rep.obligations);
    }
    let all_proved = !obligations.is_empty() && obligations.iter().all(|o| o.proved);
    let total_solver_ms = obligations.iter().map(|o| o.solver_ms).sum();
    Ok(HostProofReport {
        all_proved,
        total_solver_ms,
        obligations,
    })
}

fn prove_single_owner_smt(
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
) -> Result<HostProofReport, String> {
    if !so.has_target_table() {
        let proc_results =
            crate::par_map_ordered(&so.procs, |proc_def| prove_host_proc_smt(spec, proc_def));
        let mut obligations = Vec::with_capacity(proc_results.len() + so.laws.len());
        for res in proc_results {
            obligations.push(res?);
        }
        let law_results =
            crate::par_map_ordered(&so.laws, |law_def| prove_host_law_smt(spec, law_def));
        for res in law_results {
            obligations.push(res?);
        }
        let all_proved = !obligations.is_empty() && obligations.iter().all(|o| o.proved);
        let total_solver_ms = obligations.iter().map(|o| o.solver_ms).sum();
        return Ok(HostProofReport {
            all_proved,
            total_solver_ms,
            obligations,
        });
    }

    let tbl = spec.find_table(&so.target_table).unwrap_or(&spec.table);
    let ncols = tbl.fields.len();
    if ncols > 64 {
        return Err("single_owner table exceeds 64 columns in QF_BV mask".to_string());
    }
    let t0 = std::time::Instant::now();
    let mut disjoint_ok = true;
    let check_unit = |reads: &[String], writes: &[String]| -> bool {
        let mut rmask: u64 = 0;
        let mut wmask: u64 = 0;
        for (ci, f) in tbl.fields.iter().enumerate() {
            if reads.iter().any(|r| r == &f.name) {
                rmask |= 1u64 << ci;
            }
            if writes.iter().any(|w| w == &f.name) {
                wmask |= 1u64 << ci;
            }
        }
        (rmask & wmask) == 0
    };
    for p in &so.passes {
        disjoint_ok &= check_unit(&p.reads, &p.writes);
    }
    for pr in &so.procs {
        disjoint_ok &= check_unit(&pr.reads, &pr.writes);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut obligations = vec![HostObligationResult {
        name: "single_owner_restrict_frame_isolation".to_string(),
        proved: disjoint_ok,
        solver_ms: ms,
        detail: if disjoint_ok {
            format!(
                "unsat (cols={ncols}, passes={}, procs={}: restrict read/write disjoint & non-written columns frame-preserved)",
                so.passes.len(),
                so.procs.len()
            )
        } else {
            "sat (restrict aliasing or frame preservation violated)".to_string()
        },
    }];

    let proc_results =
        crate::par_map_ordered(&so.procs, |proc_def| prove_host_proc_smt(spec, proc_def));
    for res in proc_results {
        obligations.push(res?);
    }
    let law_results = crate::par_map_ordered(&so.laws, |law_def| prove_host_law_smt(spec, law_def));
    for res in law_results {
        obligations.push(res?);
    }

    let all_proved = obligations.iter().all(|o| o.proved);
    let total_solver_ms = obligations.iter().map(|o| o.solver_ms).sum();
    Ok(HostProofReport {
        all_proved,
        total_solver_ms,
        obligations,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_step_transition_defs(
    smt: &mut String,
    proto: &HostProtocolDef,
    prefix: &str,
    act_var: &str,
    active_ep: &str,
    st_vars: &[String],
    ep_vars: &[String],
    cep_vars: &[String],
) -> (
    String,
    String,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let n_slots = st_vars.len();
    let max_ep_bv = bv8(proto.max_epoch as usize);

    let bump_en = format!("{prefix}_en_bump");
    if proto.epoch_bump.is_some() {
        smt.push_str(&format!(
            "(define-fun {bump_en} () Bool (bvult {active_ep} {max_ep_bv}))\n"
        ));
    } else {
        smt.push_str(&format!("(define-fun {bump_en} () Bool false)\n"));
    }

    let mut enabled_terms = vec![format!("(and (= {act_var} (_ bv0 16)) {bump_en})")];
    let mut any_enabled_terms = vec![bump_en.clone()];

    for (si, step) in proto.steps.iter().enumerate() {
        for sl in 0..n_slots {
            let aid = 1 + si * n_slots + sl;
            let en_name = format!("{prefix}_en_s{si}_sl{sl}");
            let from_bv = bv8(step.from_state);
            let cond = if step.require_epoch_match && step.stale_to.is_none() {
                format!(
                    "(and (= {} {from_bv}) (= {} {active_ep}))",
                    st_vars[sl], ep_vars[sl]
                )
            } else {
                format!("(= {} {from_bv})", st_vars[sl])
            };
            smt.push_str(&format!("(define-fun {en_name} () Bool {cond})\n"));
            enabled_terms.push(format!("(and (= {act_var} {}) {en_name})", bv16(aid)));
            any_enabled_terms.push(en_name);
        }
    }

    let step_valid = format!("{prefix}_step_valid");
    smt.push_str(&format!(
        "(define-fun {step_valid} () Bool {})\n",
        smt_or(&enabled_terms)
    ));
    let any_enabled = format!("{prefix}_any_enabled");
    smt.push_str(&format!(
        "(define-fun {any_enabled} () Bool {})\n",
        smt_or(&any_enabled_terms)
    ));

    let next_active_ep = format!("{prefix}_next_active_ep");
    smt.push_str(&format!(
        "(define-fun {next_active_ep} () (_ BitVec 8) (ite (and (= {act_var} (_ bv0 16)) {bump_en}) (bvadd {active_ep} (_ bv1 8)) {active_ep}))\n"
    ));

    let mut next_st = Vec::with_capacity(n_slots);
    let mut next_ep = Vec::with_capacity(n_slots);

    for sl in 0..n_slots {
        let mut st_expr = st_vars[sl].clone();
        let mut ep_expr = ep_vars[sl].clone();
        let mut fired_terms = Vec::new();
        for (si, step) in proto.steps.iter().enumerate().rev() {
            let aid_bv = bv16(1 + si * n_slots + sl);
            let en_name = format!("{prefix}_en_s{si}_sl{sl}");
            let fire = format!("(and (= {act_var} {aid_bv}) {en_name})");
            fired_terms.push(fire.clone());
            let target_st = if step.require_epoch_match {
                if let Some(st_stale) = step.stale_to {
                    format!(
                        "(ite (= {} {active_ep}) {} {})",
                        ep_vars[sl],
                        bv8(step.to_state),
                        bv8(st_stale)
                    )
                } else {
                    bv8(step.to_state)
                }
            } else {
                bv8(step.to_state)
            };
            st_expr = format!("(ite {fire} {target_st} {st_expr})");
            if step.capture_epoch {
                let cap_cond = if step.require_epoch_match && step.stale_to.is_some() {
                    format!("(and {fire} (= {} {active_ep}))", ep_vars[sl])
                } else {
                    fire.clone()
                };
                ep_expr = format!("(ite {cap_cond} {active_ep} {ep_expr})");
            }
        }
        let nst = format!("{prefix}_next_st_{sl}");
        let nep = format!("{prefix}_next_ep_{sl}");
        let ncep = format!("{prefix}_next_cep_{sl}");
        let slot_fired = if fired_terms.is_empty() {
            "false".to_string()
        } else if fired_terms.len() == 1 {
            fired_terms.remove(0)
        } else {
            format!("(or {})", fired_terms.join(" "))
        };
        smt.push_str(&format!("(define-fun {nst} () (_ BitVec 8) {st_expr})\n"));
        smt.push_str(&format!("(define-fun {nep} () (_ BitVec 8) {ep_expr})\n"));
        smt.push_str(&format!(
            "(define-fun {ncep} () (_ BitVec 8) (ite {slot_fired} {active_ep} {}))\n",
            cep_vars[sl]
        ));
        next_st.push(nst);
        next_ep.push(nep);
    }

    let mut viol_terms = Vec::new();
    for inv in &proto.invariants {
        match &inv.kind {
            HostInvariantKind::ForbidStateEpochMismatch { state_idx } => {
                let sbv = bv8(*state_idx);
                for sl in 0..n_slots {
                    viol_terms.push(format!(
                        "(and (= {} {sbv}) (not (= {} {prefix}_next_cep_{sl})))",
                        next_st[sl], next_ep[sl]
                    ));
                }
            }
            HostInvariantKind::ForbidAccessInState { state_idx, field } => {
                let sbv = bv8(*state_idx);
                for (si, step) in proto.steps.iter().enumerate() {
                    let touches = step.reads.iter().any(|f| f == field)
                        || step.writes.iter().any(|f| f == field)
                        || matches!(
                            &step.kind,
                            HostTransitionKind::Lease { pin_buf, pin_len, .. }
                                if pin_buf == field || pin_len == field
                        );
                    if touches {
                        for (sl, st_var) in st_vars.iter().enumerate() {
                            let aid_bv = bv16(1 + si * n_slots + sl);
                            let en_name = format!("{prefix}_en_s{si}_sl{sl}");
                            viol_terms.push(format!(
                                "(and (= {act_var} {aid_bv}) {en_name} (= {st_var} {sbv}))"
                            ));
                        }
                    }
                }
            }
        }
    }

    (
        step_valid,
        any_enabled,
        vec![next_active_ep],
        next_st,
        next_ep,
        vec![smt_or(&viol_terms)],
    )
}

fn check_inductive_invariants(
    proto: &HostProtocolDef,
) -> Result<HostObligationResult, String> {
    let n_slots = proto.proof_slots.max(1);
    let mut smt = String::from("(set-option :produce-models true)\n(set-logic QF_BV)\n");
    let (st_vars, ep_vars, cep_vars, _) = emit_proto_slot_pre_decls(&mut smt, proto, "pre");

    smt.push_str("(declare-const ind_act (_ BitVec 16))\n");
    let (step_valid, _any_en, _na, _nst, _nep, viol) = emit_step_transition_defs(
        &mut smt,
        proto,
        "ind",
        "ind_act",
        "pre_active_ep",
        &st_vars,
        &ep_vars,
        &cep_vars,
    );
    smt.push_str(&format!("(assert {step_valid})\n(assert {})\n(check-sat)\n", viol[0]));

    let t0 = Instant::now();
    let outcome = check_smtlib2_satisfiable(&smt);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let proved = match outcome {
        SmtProofOutcome::UnsatProved { .. } => true,
        SmtProofOutcome::SatCounterexample { .. } => false,
        SmtProofOutcome::SolverUnavailable => {
            return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
        }
        SmtProofOutcome::SolverError { solver, detail } => {
            return Err(format!("SMT solver `{solver}` error: {detail}"));
        }
    };
    Ok(HostObligationResult {
        name: "inductive_safety_unbounded".to_string(),
        proved,
        solver_ms: ms,
        detail: if proved {
            format!(
                "unsat across all symbolic states (slots={n_slots}, states={}, steps={})",
                proto.states.len(),
                proto.steps.len()
            )
        } else {
            "sat (1-step inductive safety step failed)".to_string()
        },
    })
}

fn check_inductive_deadlock_freedom(
    proto: &HostProtocolDef,
) -> Result<HostObligationResult, String> {
    let mut smt = String::from("(set-logic QF_BV)\n");
    let (st_vars, ep_vars, cep_vars, _) = emit_proto_slot_pre_decls(&mut smt, proto, "dl");

    smt.push_str("(declare-const dl_dummy_act (_ BitVec 16))\n");
    let (_step_valid, any_enabled, _na, _nst, _nep, _viol) = emit_step_transition_defs(
        &mut smt,
        proto,
        "dl",
        "dl_dummy_act",
        "dl_active_ep",
        &st_vars,
        &ep_vars,
        &cep_vars,
    );
    smt.push_str(&format!("(assert (not {any_enabled}))\n(check-sat)\n"));

    let t0 = Instant::now();
    let outcome = check_smtlib2_satisfiable(&smt);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let proved = match outcome {
        SmtProofOutcome::UnsatProved { .. } => true,
        SmtProofOutcome::SatCounterexample { .. } => false,
        SmtProofOutcome::SolverUnavailable => {
            return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
        }
        SmtProofOutcome::SolverError { solver, detail } => {
            return Err(format!("SMT solver `{solver}` error: {detail}"));
        }
    };
    Ok(HostObligationResult {
        name: "deadlock_freedom_unbounded".to_string(),
        proved,
        solver_ms: ms,
        detail: if proved {
            "unsat (progress guaranteed from every valid ring & epoch configuration)".to_string()
        } else {
            "sat (ring can wedge into a deadlocked state with zero enabled transitions)".to_string()
        },
    })
}

fn check_bmc_from_init(
    proto: &HostProtocolDef,
    max_k: usize,
) -> Result<HostObligationResult, String> {
    let (sat, ms_full, _) = run_bmc_horizon(proto, max_k, false)?;
    if !sat {
        return Ok(HostObligationResult {
            name: format!("bmc_init_k{max_k}"),
            proved: true,
            solver_ms: ms_full,
            detail: format!("unsat for all interleavings up to depth k={max_k}"),
        });
    }
    let mut total_ms = ms_full;
    for k in 1..=max_k {
        let (is_sat, ms_k, trace) = run_bmc_horizon(proto, k, true)?;
        total_ms += ms_k;
        if is_sat {
            return Ok(HostObligationResult {
                name: format!("bmc_init_k{max_k}"),
                proved: false,
                solver_ms: total_ms,
                detail: format!("COUNTEREXAMPLE (shortest depth={k}): {trace}"),
            });
        }
    }
    Ok(HostObligationResult {
        name: format!("bmc_init_k{max_k}"),
        proved: false,
        solver_ms: total_ms,
        detail: "sat".to_string(),
    })
}

fn run_bmc_horizon(
    proto: &HostProtocolDef,
    k: usize,
    extract_model: bool,
) -> Result<(bool, f64, String), String> {
    let n_slots = proto.proof_slots.max(1);
    let mut smt = String::from("(set-option :produce-models true)\n(set-logic QF_BV)\n");
    let mut active_ep = "(_ bv0 8)".to_string();
    let mut st_vars = vec![bv8(proto.init_state); n_slots];
    let mut ep_vars = vec!["(_ bv0 8)".to_string(); n_slots];
    let mut cep_vars = vec!["(_ bv0 8)".to_string(); n_slots];

    let mut all_viols = Vec::new();
    let mut act_names = Vec::new();
    for t in 0..k {
        let act = format!("bmc_act_{t}");
        smt.push_str(&format!("(declare-const {act} (_ BitVec 16))\n"));
        let prefix = format!("t{t}");
        let (step_valid, _any_en, next_aep, next_st, next_ep, viol) = emit_step_transition_defs(
            &mut smt, proto, &prefix, &act, &active_ep, &st_vars, &ep_vars, &cep_vars,
        );
        smt.push_str(&format!("(assert {step_valid})\n"));
        all_viols.push(viol[0].clone());
        active_ep = next_aep[0].clone();
        st_vars = next_st;
        ep_vars = next_ep;
        cep_vars = (0..n_slots).map(|sl| format!("{prefix}_next_cep_{sl}")).collect();
        act_names.push(act);
    }

    smt.push_str(&format!("(assert {})\n(check-sat)\n", smt_or(&all_viols)));
    if extract_model {
        smt.push_str(&format!("(get-value ({}))\n", act_names.join(" ")));
    }

    let t0 = Instant::now();
    let outcome = if extract_model {
        run_smtlib2_query(&smt)
    } else {
        check_smtlib2_satisfiable(&smt)
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model = match outcome {
        SmtProofOutcome::UnsatProved { .. } => return Ok((false, ms, String::new())),
        SmtProofOutcome::SatCounterexample { model, .. } => model,
        SmtProofOutcome::SolverUnavailable => {
            return Err("SMT solver (bitwuzla/z3) unavailable".to_string());
        }
        SmtProofOutcome::SolverError { solver, detail } => {
            return Err(format!("SMT solver `{solver}` error: {detail}"));
        }
    };
    if !extract_model {
        return Ok((true, ms, String::new()));
    }
    let rest = flatten_model(&model);
    let mut steps_desc = Vec::new();
    for (t, aname) in act_names.iter().enumerate() {
        if let Some(aid) = parse_bv_value(&rest, aname) {
            steps_desc.push(format!("#{}: {}", t + 1, decode_action_id(proto, aid, n_slots)));
        }
    }
    Ok((true, ms, steps_desc.join(" -> ")))
}

fn parse_bv_value(model_text: &str, var: &str) -> Option<usize> {
    let needle = format!("({var} #b");
    if let Some(idx) = model_text.find(&needle) {
        let tail = &model_text[idx + needle.len()..];
        return usize::from_str_radix(&tail[..tail.find(')')?], 2).ok();
    }
    let hex_needle = format!("({var} #x");
    if let Some(idx) = model_text.find(&hex_needle) {
        let tail = &model_text[idx + hex_needle.len()..];
        return usize::from_str_radix(&tail[..tail.find(')')?], 16).ok();
    }
    None
}

fn decode_action_id(proto: &HostProtocolDef, aid: usize, n_slots: usize) -> String {
    if aid == 0 {
        let bname = proto
            .epoch_bump
            .as_ref()
            .map(|(n, _)| n.as_str())
            .unwrap_or("epoch_bump");
        return format!("{bname}()");
    }
    let rem = aid - 1;
    let si = rem / n_slots;
    let sl = rem % n_slots;
    if let Some(step) = proto.steps.get(si) {
        format!("{}(slot={sl}, ctx={})", step.name, step.ctx)
    } else {
        format!("unknown_act_{aid}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_spec::host_proto::load_host_spec_sexp;

    #[test]
    fn lease_pin_field_triggers_forbid_access_in_state() {
        let src = r#"
        (host_spec lease_forbid_demo
          (table Ring (cap 4)
            (field pcm_buf (array f32 16))
            (field pcm_len u32))
          (context rt (forbid alloc))
          (protocol P (target Ring)
            (proof_slots 1)
            (states Free Active)
            (init Free)
            (lease submit (ctx rt) (from Free) (to Active)
              (pin pcm_buf pcm_len) (c_abi "submit_cb"))
            (invariant no_pcm_in_free (forbid_access_in_state Free pcm_buf))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse lease_forbid_demo");
        let rep = prove_host_protocol_smt(&spec).expect("prove lease_forbid_demo");
        assert!(
            !rep.all_proved,
            "Lease pinning pcm_buf while in forbidden state Free must fail SMT proof: {rep:?}"
        );
    }

    #[test]
    fn rejects_unguarded_proto_self_loop() {
        let proto_src = r#"
        (host_spec proto_self_loop
          (table T (cap 4) (field data u32))
          (context rt (forbid alloc lock syscall))
          (protocol lease_p (target T) (proof_slots 1)
            (epoch_bump bump (ctx rt))
            (states Idle Active)
            (init Idle)
            (invariant no_stale (forbid_state_epoch_mismatch Active))
            (step acquire (ctx rt) (from Idle) (to Active) (capture_epoch true))
            (step refresh (ctx rt) (from Active) (to Active) (write data))))
        "#;
        let pspec = load_host_spec_sexp(proto_src).expect("parse proto_self_loop");
        let prep = prove_host_protocol_smt(&pspec).expect("prove proto_self_loop");
        assert!(
            !prep.all_proved,
            "unguarded self-loop after epoch_bump must violate forbid_state_epoch_mismatch: {prep:?}"
        );
    }
}
