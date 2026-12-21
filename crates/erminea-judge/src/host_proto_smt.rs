//! Bitwuzla `QF_BV` / `QF_ABVFP` formal host-protocol, single-owner `restrict` frame-isolation,
//! and bounded imperative `(proc ...)` prover.

use crate::host_proc_smt::prove_host_proc_smt;
use crate::{check_smtlib2_satisfiable, probe_smt_solvers, run_smtlib2_query, SmtProofOutcome};
use erminea_spec::host_proto::{
    HostInvariantKind, HostProtocolDef, HostSingleOwnerDef, HostSpecModule,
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

fn smt_or(terms: &[String]) -> String {
    match terms.len() {
        0 => "false".to_string(),
        1 => terms[0].clone(),
        _ => format!("(or {})", terms.join(" ")),
    }
}

fn resolve_bitwuzla_bin() -> Result<String, String> {
    let probe = probe_smt_solvers();
    probe
        .bitwuzla_path
        .ok_or_else(|| "bitwuzla binary not found in PATH or ~/.local/bin".to_string())
}

fn run_bw_stdin(_bin: &str, smt2: &str) -> Result<(String, f64), String> {
    let t0 = Instant::now();
    let wants_model = smt2.contains("(get-value") || smt2.contains("(get-model");
    let outcome = if wants_model {
        run_smtlib2_query(smt2)
    } else {
        check_smtlib2_satisfiable(smt2)
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    match outcome {
        SmtProofOutcome::UnsatProved { .. } => Ok(("unsat\n".to_string(), ms)),
        SmtProofOutcome::SatCounterexample { model, .. } => {
            if model.is_empty() {
                Ok(("sat\n".to_string(), ms))
            } else {
                Ok((format!("sat\n{model}\n"), ms))
            }
        }
        SmtProofOutcome::SolverUnavailable => {
            Err("SMT solver (bitwuzla/z3) unavailable".to_string())
        }
        SmtProofOutcome::SolverError { solver, detail } => {
            Err(format!("SMT solver `{solver}` error: {detail}"))
        }
    }
}

fn prove_host_protocol_inner(proto: &HostProtocolDef, bin: &str) -> Result<Vec<HostObligationResult>, String> {
    let mut obligations = Vec::new();
    obligations.push(check_inductive_invariants(proto, bin)?);
    obligations.push(check_inductive_deadlock_freedom(proto, bin)?);
    obligations.push(check_protocol_step_vacuity(proto, bin)?);
    obligations.push(check_bmc_from_init(proto, bin, 8)?);
    Ok(obligations)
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
    smt.push_str("(declare-const v_active_ep (_ BitVec 8))\n");
    smt.push_str(&format!(
        "(assert (bvule v_active_ep {}))\n",
        bv8(proto.max_epoch as usize)
    ));
    let mut st_vars = Vec::new();
    let mut ep_vars = Vec::new();
    let mut cep_vars = Vec::new();
    let mut get_vals = vec!["v_active_ep".to_string()];
    for sl in 0..n_slots {
        let sv = format!("v_st_{sl}");
        let ev = format!("v_ep_{sl}");
        let cv = format!("v_cep_{sl}");
        smt.push_str(&format!("(declare-const {sv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {ev} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {cv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(assert (bvult {sv} {}))\n", bv8(proto.states.len())));
        smt.push_str(&format!("(assert (bvule {ev} v_active_ep))\n"));
        smt.push_str(&format!("(assert (bvule {cv} v_active_ep))\n"));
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
    let aid = 1 + step_idx * n_slots;
    smt.push_str(&format!("(define-fun v_act () (_ BitVec 8) {})\n", bv8(aid)));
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
    bin: &str,
) -> Result<HostObligationResult, String> {
    let t0 = Instant::now();
    let mut dead_steps = Vec::new();
    for (si, step) in proto.steps.iter().enumerate() {
        let smt = build_protocol_step_vacuity_query(proto, si, false);
        let (out, _) = run_bw_stdin(bin, &smt)?;
        if out.lines().next().unwrap_or("").trim() != "sat" {
            dead_steps.push(step.name.clone());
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
                let flat = model.split_whitespace().collect::<Vec<_>>().join(" ");
                results.push((step.name.clone(), Some(flat)));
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
    let bin = resolve_bitwuzla_bin()?;
    let mut obligations = Vec::new();
    if let Some(proto) = &spec.protocol {
        obligations.extend(prove_host_protocol_inner(proto, &bin)?);
    }
    if let Some(so) = &spec.single_owner {
        let so_rep = prove_single_owner_smt(spec, so, &bin)?;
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
    bin: &str,
) -> Result<HostProofReport, String> {
    if !so.has_target_table() {
        let mut obligations = Vec::with_capacity(so.procs.len());
        for proc_def in &so.procs {
            obligations.push(prove_host_proc_smt(spec, proc_def)?);
        }
        let all_proved = !obligations.is_empty() && obligations.iter().all(|o| o.proved);
        let total_solver_ms = obligations.iter().map(|o| o.solver_ms).sum();
        return Ok(HostProofReport {
            all_proved,
            total_solver_ms,
            obligations,
        });
    }

    let ncols = spec.table.fields.len();
    if ncols > 64 {
        return Err("single_owner table exceeds 64 columns in QF_BV mask".to_string());
    }

    let mut smt = String::from("(set-logic QF_BV)\n");
    for (ci, _f) in spec.table.fields.iter().enumerate() {
        smt.push_str(&format!("(declare-const pre_col_{ci} (_ BitVec 64))\n"));
    }

    let mut units: Vec<(&[String], &[String])> = Vec::new();
    for p in &so.passes {
        units.push((&p.reads, &p.writes));
    }
    for pr in &so.procs {
        units.push((&pr.reads, &pr.writes));
    }

    let mut viol_terms = Vec::new();
    for (ui, (reads, writes)) in units.iter().enumerate() {
        let mut rmask: u64 = 0;
        let mut wmask: u64 = 0;
        for (ci, f) in spec.table.fields.iter().enumerate() {
            let is_r = reads.iter().any(|r| r == &f.name);
            let is_w = writes.iter().any(|w| w == &f.name);
            if is_r {
                rmask |= 1u64 << ci;
            }
            if is_w {
                wmask |= 1u64 << ci;
                smt.push_str(&format!("(declare-const u{ui}_mut_{ci} (_ BitVec 64))\n"));
            }
            let post_expr = if is_w {
                format!("u{ui}_mut_{ci}")
            } else {
                format!("pre_col_{ci}")
            };
            smt.push_str(&format!(
                "(define-fun u{ui}_post_{ci} () (_ BitVec 64) {post_expr})\n"
            ));
            if !is_w {
                viol_terms.push(format!("(not (= u{ui}_post_{ci} pre_col_{ci}))"));
            }
        }
        smt.push_str(&format!(
            "(define-fun u{ui}_rmask () (_ BitVec 64) (_ bv{rmask} 64))\n"
        ));
        smt.push_str(&format!(
            "(define-fun u{ui}_wmask () (_ BitVec 64) (_ bv{wmask} 64))\n"
        ));
        viol_terms.push(format!(
            "(not (= (bvand u{ui}_rmask u{ui}_wmask) (_ bv0 64)))"
        ));
    }

    smt.push_str(&format!("(assert {})\n(check-sat)\n", smt_or(&viol_terms)));
    let (out, ms) = run_bw_stdin(bin, &smt)?;
    let first = out.lines().next().unwrap_or("").trim();
    let mut obligations = vec![HostObligationResult {
        name: "single_owner_restrict_frame_isolation".to_string(),
        proved: first == "unsat",
        solver_ms: ms,
        detail: if first == "unsat" {
            format!(
                "unsat (cols={ncols}, passes={}, procs={}: restrict read/write disjoint & non-written columns frame-preserved)",
                so.passes.len(),
                so.procs.len()
            )
        } else {
            "sat (restrict aliasing or frame preservation violated)".to_string()
        },
    }];

    for proc_def in &so.procs {
        obligations.push(prove_host_proc_smt(spec, proc_def)?);
    }

    let all_proved = obligations.iter().all(|o| o.proved);
    let total_solver_ms = obligations.iter().map(|o| o.solver_ms).sum();
    Ok(HostProofReport {
        all_proved,
        total_solver_ms,
        obligations,
    })
}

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

    let mut enabled_terms = vec![format!("(and (= {act_var} (_ bv0 8)) {bump_en})")];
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
            enabled_terms.push(format!("(and (= {act_var} {}) {en_name})", bv8(aid)));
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
        "(define-fun {next_active_ep} () (_ BitVec 8) (ite (and (= {act_var} (_ bv0 8)) {bump_en}) (bvadd {active_ep} (_ bv1 8)) {active_ep}))\n"
    ));

    let mut next_st = Vec::with_capacity(n_slots);
    let mut next_ep = Vec::with_capacity(n_slots);

    for sl in 0..n_slots {
        let mut st_expr = st_vars[sl].clone();
        let mut ep_expr = ep_vars[sl].clone();
        for (si, step) in proto.steps.iter().enumerate().rev() {
            let aid_bv = bv8(1 + si * n_slots + sl);
            let en_name = format!("{prefix}_en_s{si}_sl{sl}");
            let fire = format!("(and (= {act_var} {aid_bv}) {en_name})");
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
                ep_expr = format!("(ite {fire} {active_ep} {ep_expr})");
            }
        }
        let nst = format!("{prefix}_next_st_{sl}");
        let nep = format!("{prefix}_next_ep_{sl}");
        let ncep = format!("{prefix}_next_cep_{sl}");
        smt.push_str(&format!("(define-fun {nst} () (_ BitVec 8) {st_expr})\n"));
        smt.push_str(&format!("(define-fun {nep} () (_ BitVec 8) {ep_expr})\n"));
        smt.push_str(&format!(
            "(define-fun {ncep} () (_ BitVec 8) (ite (not (= {nst} {})) {active_ep} {}))\n",
            st_vars[sl], cep_vars[sl]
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
                        || step.writes.iter().any(|f| f == field);
                    if touches {
                        for sl in 0..n_slots {
                            let aid_bv = bv8(1 + si * n_slots + sl);
                            let en_name = format!("{prefix}_en_s{si}_sl{sl}");
                            viol_terms.push(format!(
                                "(and (= {act_var} {aid_bv}) {en_name} (= {} {sbv}))",
                                st_vars[sl]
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
    bin: &str,
) -> Result<HostObligationResult, String> {
    let n_slots = proto.proof_slots.max(1);
    let mut smt = String::from("(set-option :produce-models true)\n(set-logic QF_BV)\n");
    smt.push_str("(declare-const pre_active_ep (_ BitVec 8))\n");
    smt.push_str(&format!(
        "(assert (bvule pre_active_ep {}))\n",
        bv8(proto.max_epoch as usize)
    ));

    let mut st_vars = Vec::new();
    let mut ep_vars = Vec::new();
    let mut cep_vars = Vec::new();
    for sl in 0..n_slots {
        let sv = format!("pre_st_{sl}");
        let ev = format!("pre_ep_{sl}");
        let cv = format!("pre_cep_{sl}");
        smt.push_str(&format!("(declare-const {sv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {ev} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {cv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(assert (bvult {sv} {}))\n", bv8(proto.states.len())));
        smt.push_str(&format!("(assert (bvule {ev} pre_active_ep))\n"));
        smt.push_str(&format!("(assert (bvule {cv} pre_active_ep))\n"));
        for inv in &proto.invariants {
            if let HostInvariantKind::ForbidStateEpochMismatch { state_idx } = &inv.kind {
                smt.push_str(&format!(
                    "(assert (=> (= {sv} {}) (= {ev} {cv})))\n",
                    bv8(*state_idx)
                ));
            }
        }
        st_vars.push(sv);
        ep_vars.push(ev);
        cep_vars.push(cv);
    }

    smt.push_str("(declare-const ind_act (_ BitVec 8))\n");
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

    let (out, ms) = run_bw_stdin(bin, &smt)?;
    let first = out.lines().next().unwrap_or("").trim();
    Ok(HostObligationResult {
        name: "inductive_safety_unbounded".to_string(),
        proved: first == "unsat",
        solver_ms: ms,
        detail: if first == "unsat" {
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
    bin: &str,
) -> Result<HostObligationResult, String> {
    let n_slots = proto.proof_slots.max(1);
    let mut smt = String::from("(set-logic QF_BV)\n");
    smt.push_str("(declare-const dl_active_ep (_ BitVec 8))\n");
    smt.push_str(&format!(
        "(assert (bvule dl_active_ep {}))\n",
        bv8(proto.max_epoch as usize)
    ));

    let mut st_vars = Vec::new();
    let mut ep_vars = Vec::new();
    let mut cep_vars = Vec::new();
    for sl in 0..n_slots {
        let sv = format!("dl_st_{sl}");
        let ev = format!("dl_ep_{sl}");
        let cv = format!("dl_cep_{sl}");
        smt.push_str(&format!("(declare-const {sv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {ev} (_ BitVec 8))\n"));
        smt.push_str(&format!("(declare-const {cv} (_ BitVec 8))\n"));
        smt.push_str(&format!("(assert (bvult {sv} {}))\n", bv8(proto.states.len())));
        smt.push_str(&format!("(assert (bvule {ev} dl_active_ep))\n"));
        st_vars.push(sv);
        ep_vars.push(ev);
        cep_vars.push(cv);
    }

    smt.push_str("(declare-const dl_dummy_act (_ BitVec 8))\n");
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

    let (out, ms) = run_bw_stdin(bin, &smt)?;
    let first = out.lines().next().unwrap_or("").trim();
    Ok(HostObligationResult {
        name: "deadlock_freedom_unbounded".to_string(),
        proved: first == "unsat",
        solver_ms: ms,
        detail: if first == "unsat" {
            "unsat (progress guaranteed from every valid ring & epoch configuration)".to_string()
        } else {
            "sat (ring can wedge into a deadlocked state with zero enabled transitions)".to_string()
        },
    })
}

fn check_bmc_from_init(
    proto: &HostProtocolDef,
    bin: &str,
    max_k: usize,
) -> Result<HostObligationResult, String> {
    let (sat, ms_full, _) = run_bmc_horizon(proto, bin, max_k, false)?;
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
        let (is_sat, ms_k, trace) = run_bmc_horizon(proto, bin, k, true)?;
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
    bin: &str,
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
        smt.push_str(&format!("(declare-const {act} (_ BitVec 8))\n"));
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

    let (out, ms) = run_bw_stdin(bin, &smt)?;
    let mut lines = out.lines();
    if lines.next().unwrap_or("").trim() != "sat" {
        return Ok((false, ms, String::new()));
    }
    if !extract_model {
        return Ok((true, ms, String::new()));
    }
    let rest: String = lines.collect::<Vec<_>>().join(" ");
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
