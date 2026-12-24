//! Parallel batch verification command (`erminea check`) and MCP tool backend.

use crate::{emit_cli_error, verify_spec_protocols};
use erminea_judge::probe::{probe_host_spec_smt, probe_spec_module_smt};
use erminea_judge::{par_map_ordered, prove_host_protocol_smt, prove_spec_actions_smt_with_lock};
use erminea_spec::fmt::fmt_ermn_source;
use erminea_spec::host_proto::{
    load_host_schedule_from_path, load_host_spec_from_path, validate_host_spec_and_schedule,
};
use erminea_spec::json::JsonValue;
use erminea_spec::{json_val, parse_sexp_single, parse_spec_sexp_from_path};
use std::fs;
use std::path::{Path, PathBuf};

fn is_skipped_walk_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target" | "vendor" | "dist" | "generated" | "node_modules"
        )
}

fn collect_check_files_rec(
    p: &Path,
    spec_out: &mut Vec<PathBuf>,
    ctrl_out: &mut Vec<PathBuf>,
    lens_out: &mut Vec<PathBuf>,
    model_out: &mut Vec<PathBuf>,
    fmt_out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if p.is_file() {
        let pb = p.to_path_buf();
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let is_ermn_or_sexp = name.ends_with(".ermn") || name.ends_with(".sexp");
            if is_ermn_or_sexp {
                fmt_out.push(pb.clone());
            }
            if crate::sync_proj::is_manifest_file(p) {
                let manifest = crate::sync_proj::load_project_manifest(p)?;
                for ref_path in crate::sync_proj::referenced_check_paths(&manifest) {
                    collect_check_files_rec(
                        &ref_path, spec_out, ctrl_out, lens_out, model_out, fmt_out,
                    )?;
                }
                return Ok(());
            }
            if name.ends_with(".ctrl.ermn") || name.ends_with(".ctrl.sexp") {
                ctrl_out.push(pb);
            } else if name.ends_with(".lens.ermn") || name.ends_with(".lens.sexp") {
                lens_out.push(pb);
            } else if name.ends_with(".model.ermn") || name.ends_with(".model.sexp") {
                model_out.push(pb);
            } else if !name.ends_with(".sched.ermn") && !name.ends_with(".sched.sexp") {
                spec_out.push(pb);
            }
        } else {
            spec_out.push(pb);
        }
        return Ok(());
    }
    if !p.is_dir() {
        return Err(format!("path `{}` does not exist", p.display()));
    }
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(p)
        .map_err(|e| format!("failed reading directory `{}`: {e}", p.display()))?
        .filter_map(Result::ok)
        .collect();
    entries.sort_by_key(fs::DirEntry::path);
    for entry in entries {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if ft.is_dir() {
            if !is_skipped_walk_dir(name) {
                collect_check_files_rec(&path, spec_out, ctrl_out, lens_out, model_out, fmt_out)?;
            }
        } else if ft.is_file() && (name.ends_with(".ermn") || name.ends_with(".sexp")) {
            fmt_out.push(path.clone());
            if name.contains(".ctrl.") {
                ctrl_out.push(path);
            } else if name.contains(".lens.") {
                lens_out.push(path);
            } else if name.contains(".model.") {
                model_out.push(path);
            } else if name.contains(".spec.") {
                spec_out.push(path);
            }
        }
    }
    Ok(())
}

fn is_companion_host_schedule_candidate(cand: &Path) -> bool {
    if !cand.is_file() {
        return false;
    }
    let Ok(src) = fs::read_to_string(cand) else {
        // Surface unreadable schedule files through the loader instead of skipping them.
        return true;
    };
    match parse_sexp_single(&src) {
        // Surface syntax errors in companion schedule files instead of skipping them.
        Err(_) => true,
        Ok(root) => {
            root.as_list()
                .ok()
                .and_then(|l| l.first())
                .and_then(|a| a.as_atom().ok())
                != Some("schedule")
        }
    }
}

pub(crate) fn discover_companion_host_schedule(spec_path: &Path) -> Option<PathBuf> {
    let fname = spec_path.file_name()?.to_str()?;
    let stem = fname
        .strip_suffix(".spec.ermn")
        .or_else(|| fname.strip_suffix(".spec.sexp"))?;
    let parent = spec_path.parent()?;
    let mut candidates = Vec::new();
    for ext in ["sched.ermn", "sched.sexp"] {
        candidates.push(parent.join(format!("{stem}.{ext}")));
    }

    let comps: Vec<_> = spec_path.components().collect();
    if let Some(spec_idx) = comps.iter().rposition(|c| c.as_os_str() == "spec") {
        let mut sched_root = PathBuf::new();
        for c in &comps[..spec_idx] {
            sched_root.push(c.as_os_str());
        }
        sched_root.push("sched");
        let mut rel_dir = PathBuf::new();
        for c in &comps[spec_idx + 1..comps.len().saturating_sub(1)] {
            rel_dir.push(c.as_os_str());
        }
        for ext in ["sched.ermn", "sched.sexp"] {
            candidates.push(sched_root.join(&rel_dir).join(format!("{stem}.{ext}")));
            if rel_dir.file_name().and_then(|s| s.to_str()) == Some(stem) {
                if let Some(rel_parent) = rel_dir.parent() {
                    candidates.push(sched_root.join(rel_parent).join(format!("{stem}.{ext}")));
                }
            }
        }
    }

    candidates
        .into_iter()
        .find(|c| is_companion_host_schedule_candidate(c))
}

pub(crate) fn check_paths_report(
    raw_paths: &[String],
    run_probe: bool,
    fmt_check: bool,
    forbid_assumed: bool,
) -> Result<(bool, JsonValue), String> {
    let t0 = std::time::Instant::now();
    let default_paths = [String::from(".")];
    let roots = if raw_paths.is_empty() {
        &default_paths[..]
    } else {
        raw_paths
    };
    let mut spec_files = Vec::new();
    let mut ctrl_files = Vec::new();
    let mut lens_files = Vec::new();
    let mut model_files = Vec::new();
    let mut fmt_files = Vec::new();
    for r in roots {
        collect_check_files_rec(
            Path::new(r),
            &mut spec_files,
            &mut ctrl_files,
            &mut lens_files,
            &mut model_files,
            &mut fmt_files,
        )?;
    }
    spec_files.sort();
    spec_files.dedup();
    ctrl_files.sort();
    ctrl_files.dedup();
    lens_files.sort();
    lens_files.dedup();
    model_files.sort();
    model_files.dedup();
    fmt_files.sort();
    fmt_files.dedup();
    if spec_files.is_empty()
        && ctrl_files.is_empty()
        && lens_files.is_empty()
        && model_files.is_empty()
    {
        return Err("no `*.spec.ermn`, `*.spec.sexp`, `*.ctrl.ermn`, `*.ctrl.sexp`, `*.lens.ermn`, `*.lens.sexp`, `*.model.ermn`, or `*.model.sexp` files found in target path(s)".to_string());
    }

    let results = par_map_ordered(&spec_files, |sp| {
        let sp_str = sp.to_string_lossy().into_owned();
        check_single_spec_file(sp, &sp_str, run_probe, forbid_assumed)
    });

    let mut all_ok = true;
    let mut spec_reports = Vec::with_capacity(results.len());
    for (ok, rep) in results {
        if !ok {
            all_ok = false;
        }
        spec_reports.push(rep);
    }

    let mut ctrl_reports = Vec::with_capacity(ctrl_files.len());
    for cp in &ctrl_files {
        let cp_str = cp.to_string_lossy().into_owned();
        match erminea_ctrl::compile_ctrl_path_to_c11(cp) {
            Ok((checked, _)) => {
                ctrl_reports.push(json_val!({
                    "path": cp_str,
                    "ok": true,
                    "kind": "ctrl",
                    "verification": "structural_static",
                    "smt_verified": false,
                    "states": checked.summary.states,
                    "leaves": checked.summary.leaves,
                    "preempts": checked.summary.preempts,
                    "regions": checked.summary.regions,
                    "holds": checked.summary.holds,
                    "transitions": checked.summary.transitions,
                }));
            }
            Err(e) => {
                all_ok = false;
                ctrl_reports.push(json_val!({
                    "path": cp_str,
                    "ok": false,
                    "kind": "ctrl",
                    "verification": "structural_static",
                    "smt_verified": false,
                    "error": e,
                }));
            }
        }
    }

    let lens_results = par_map_ordered(&lens_files, |lp| {
        let lp_str = lp.to_string_lossy().into_owned();
        match crate::compile_and_prove_lens_path(lp) {
            Ok((checked, _, proof)) => (
                true,
                json_val!({
                    "path": lp_str,
                    "ok": true,
                    "kind": "lens",
                    "experimental": true,
                    "verification": "qf_abv_disjoint_and_quotient",
                    "smt_verified": true,
                    "lenses": checked.summary.lenses,
                    "quotients": checked.summary.quotients,
                    "alts": checked.summary.alts,
                    "max_wire_bytes": checked.summary.max_wire_bytes,
                    "quotient_checks": proof.quotient_checks,
                    "alt_pair_checks": proof.alt_pair_checks,
                }),
            ),
            Err(e) => (
                false,
                json_val!({
                    "path": lp_str,
                    "ok": false,
                    "kind": "lens",
                    "experimental": true,
                    "verification": "qf_abv_disjoint_and_quotient",
                    "smt_verified": true,
                    "error": e,
                }),
            ),
        }
    });
    let mut lens_reports = Vec::with_capacity(lens_results.len());
    for (ok, rep) in lens_results {
        if !ok {
            all_ok = false;
        }
        lens_reports.push(rep);
    }

    let model_results = par_map_ordered(&model_files, |mp| {
        let mp_str = mp.to_string_lossy().into_owned();
        let mt0 = std::time::Instant::now();
        match erminea_spec::state_model::load_state_model_from_path(mp) {
            Err(e) => (
                false,
                json_val!({
                    "path": mp_str,
                    "ok": false,
                    "kind": "model",
                    "experimental": true,
                    "verification": "explicit_state_bfs",
                    "smt_verified": false,
                    "error": e,
                }),
            ),
            Ok(model) => {
                let (durable, volatile, invs) = model.summary_counts();
                match erminea_spec::state_model::check_state_model(&model) {
                    Ok(rep) => (
                        true,
                        json_val!({
                            "path": mp_str,
                            "ok": true,
                            "kind": "model",
                            "experimental": true,
                            "verification": "explicit_state_bfs",
                            "smt_verified": false,
                            "durable_vars": durable,
                            "volatile_vars": volatile,
                            "invariants": invs,
                            "reachable_states": rep.reachable_states,
                            "transitions_checked": rep.transitions_checked,
                            "elapsed_ms": mt0.elapsed().as_secs_f64() * 1000.0,
                        }),
                    ),
                    Err(v) => (
                        false,
                        json_val!({
                            "path": mp_str,
                            "ok": false,
                            "kind": "model",
                            "experimental": true,
                            "verification": "explicit_state_bfs",
                            "smt_verified": false,
                            "violation": erminea_spec::state_model::format_model_violation(&v),
                            "elapsed_ms": mt0.elapsed().as_secs_f64() * 1000.0,
                        }),
                    ),
                }
            }
        }
    });
    let mut model_reports = Vec::with_capacity(model_results.len());
    for (ok, rep) in model_results {
        if !ok {
            all_ok = false;
        }
        model_reports.push(rep);
    }

    let mut unformatted_files = Vec::new();
    let mut fmt_errors = Vec::new();
    if fmt_check {
        for fp in &fmt_files {
            let fp_s = fp.to_string_lossy().into_owned();
            match fs::read_to_string(fp) {
                Ok(src) => match fmt_ermn_source(&src) {
                    Ok(formatted) => {
                        if formatted != src {
                            all_ok = false;
                            unformatted_files.push(fp_s);
                        }
                    }
                    Err(e) => {
                        all_ok = false;
                        fmt_errors.push(format!("{fp_s}: {e}"));
                    }
                },
                Err(e) => {
                    all_ok = false;
                    fmt_errors.push(format!("{fp_s}: {e}"));
                }
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let report = json_val!({
        "ok": all_ok,
        "checked_specs": spec_reports.len(),
        "checked_controls": ctrl_reports.len(),
        "checked_lenses": lens_reports.len(),
        "checked_models": model_reports.len(),
        "probe_enabled": run_probe,
        "fmt_check_enabled": fmt_check,
        "forbid_assumed": forbid_assumed,
        "elapsed_ms": elapsed_ms,
        "unformatted_files": unformatted_files,
        "fmt_errors": fmt_errors,
        "specs": spec_reports,
        "controls": ctrl_reports,
        "lenses": lens_reports,
        "models": model_reports,
    });
    Ok((all_ok, report))
}

fn check_single_spec_file(
    sp: &Path,
    sp_str: &str,
    run_probe: bool,
    forbid_assumed: bool,
) -> (bool, JsonValue) {
    let src = match fs::read_to_string(sp) {
        Ok(s) => s,
        Err(e) => {
            return (
                false,
                json_val!({
                    "path": sp_str,
                    "ok": false,
                    "error": format!("failed to read: {e}"),
                }),
            );
        }
    };
    let root = match parse_sexp_single(&src) {
        Ok(r) => r,
        Err(e) => {
            return (
                false,
                json_val!({
                    "path": sp_str,
                    "ok": false,
                    "error": e,
                }),
            );
        }
    };
    let tag = match root
        .as_list()
        .ok()
        .and_then(|l| l.first())
        .and_then(|a| a.as_atom().ok())
    {
        Some(t) => t,
        None => {
            return (
                false,
                json_val!({
                    "path": sp_str,
                    "ok": false,
                    "error": "invalid top-level S-expression",
                }),
            );
        }
    };

    match tag {
        "host_spec" => {
            let hspec = match load_host_spec_from_path(sp) {
                Ok(h) => h,
                Err(e) => {
                    return (
                        false,
                        json_val!({
                            "path": sp_str,
                            "kind": "host_spec",
                            "ok": false,
                            "error": e,
                        }),
                    );
                }
            };
            let sched_path_opt = discover_companion_host_schedule(sp);
            let sched_opt = match &sched_path_opt {
                Some(scp) => match load_host_schedule_from_path(scp) {
                    Ok(sc) => Some(sc),
                    Err(e) => {
                        return (
                            false,
                            json_val!({
                                "path": sp_str,
                                "kind": "host_spec",
                                "spec": hspec.name.as_str(),
                                "schedule_path": scp.to_string_lossy().into_owned(),
                                "ok": false,
                                "error": e,
                            }),
                        );
                    }
                },
                None => None,
            };
            if let Err(e) = validate_host_spec_and_schedule(&hspec, sched_opt.as_ref()) {
                return (
                    false,
                    json_val!({
                        "path": sp_str,
                        "kind": "host_spec",
                        "spec": hspec.name.as_str(),
                        "ok": false,
                        "error": format!("static check rejected: {e}"),
                    }),
                );
            }
            let proof = match prove_host_protocol_smt(&hspec) {
                Ok(r) => r,
                Err(e) => {
                    return (
                        false,
                        json_val!({
                            "path": sp_str,
                            "kind": "host_spec",
                            "spec": hspec.name.as_str(),
                            "ok": false,
                            "error": format!("solver error: {e}"),
                        }),
                    );
                }
            };
            let mut failed_obligations: Vec<String> = proof
                .obligations
                .iter()
                .filter(|o| !o.proved)
                .map(|o| o.name.clone())
                .collect();
            let mut ok = proof.all_proved;
            let probe_json = if run_probe {
                match probe_host_spec_smt(&hspec) {
                    Ok(pr) => {
                        if !pr.ok {
                            ok = false;
                            for it in &pr.items {
                                if it.status.starts_with("vacuous") {
                                    failed_obligations
                                        .push(format!("probe::{} ({})", it.name, it.status));
                                }
                            }
                        }
                        json_val!({
                            "ok": pr.ok,
                            "summary": pr.summary,
                        })
                    }
                    Err(e) => {
                        ok = false;
                        json_val!({ "ok": false, "error": e })
                    }
                }
            } else {
                JsonValue::Null
            };
            let sched_str = sched_path_opt.map(|p| p.to_string_lossy().into_owned());
            (
                ok,
                json_val!({
                    "path": sp_str,
                    "kind": "host_spec",
                    "spec": hspec.name.as_str(),
                    "schedule_path": sched_str,
                    "ok": ok,
                    "all_proved": proof.all_proved,
                    "obligations": proof.obligations.len(),
                    "failed_obligations": failed_obligations,
                    "solver_ms": proof.total_solver_ms,
                    "probe": probe_json,
                }),
            )
        }
        "spec" => {
            let spec = match parse_spec_sexp_from_path(sp) {
                Ok(s) => s,
                Err(e) => {
                    return (
                        false,
                        json_val!({
                            "path": sp_str,
                            "kind": "spec",
                            "ok": false,
                            "error": e,
                        }),
                    );
                }
            };
            let (proto_ok, proto_rep) = verify_spec_protocols(&spec);
            let mut failed_obligations: Vec<String> = proto_rep
                .iter()
                .filter(|r| r.get("passed").and_then(JsonValue::as_bool) == Some(false))
                .map(|r| {
                    let pname = r.get("name").and_then(JsonValue::as_str).unwrap_or("?");
                    format!("protocol::{pname}")
                })
                .collect();
            let empty_lock: [String; 0] = [];
            let lock = if forbid_assumed {
                Some(&empty_lock[..])
            } else {
                None
            };
            let act_rep = prove_spec_actions_smt_with_lock(&spec, lock);
            for o in &act_rep.obligations {
                if !o.passed {
                    failed_obligations.push(o.name.clone());
                }
            }
            let proved = proto_ok && act_rep.all_proved;
            let mut ok = proved;
            let probe_json = if run_probe {
                match probe_spec_module_smt(&spec) {
                    Ok(pr) => {
                        if !pr.ok {
                            ok = false;
                            for it in &pr.items {
                                if it.status.starts_with("vacuous") {
                                    failed_obligations
                                        .push(format!("probe::{} ({})", it.name, it.status));
                                }
                            }
                        }
                        json_val!({
                            "ok": pr.ok,
                            "summary": pr.summary,
                        })
                    }
                    Err(e) => {
                        ok = false;
                        json_val!({ "ok": false, "error": e })
                    }
                }
            } else {
                JsonValue::Null
            };
            (
                ok,
                json_val!({
                    "path": sp_str,
                    "kind": "spec",
                    "spec": spec.name.as_str(),
                    "ok": ok,
                    "all_proved": proved,
                    "obligations": act_rep.obligations.len(),
                    "failed_obligations": failed_obligations,
                    "probe": probe_json,
                }),
            )
        }
        other => (
            false,
            json_val!({
                "path": sp_str,
                "ok": false,
                "error": format!("expected `(host_spec ...)` or `(spec ...)`, found `({other} ...)`"),
            }),
        ),
    }
}

pub fn run_check_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: erminea check [paths...] [--no-probe] [--fmt-check] [--forbid-assumed] [--json]"
        );
        return 0;
    }
    let json_out = args.iter().any(|a| a == "--json");
    let mut run_probe = true;
    let mut fmt_check = false;
    let mut forbid_assumed = false;
    let mut paths = Vec::new();
    for a in args {
        match a.as_str() {
            "--no-probe" => run_probe = false,
            "--fmt-check" => fmt_check = true,
            "--forbid-assumed" => forbid_assumed = true,
            "--json" => {}
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown `check` option `{other}`"));
                return 1;
            }
            p => paths.push(p.to_string()),
        }
    }
    match check_paths_report(&paths, run_probe, fmt_check, forbid_assumed) {
        Ok((ok, report)) => {
            if json_out {
                println!("{}", erminea_spec::json::to_json_pretty(&report));
            } else {
                let elapsed = report
                    .get("elapsed_ms")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0);
                if let Some(specs) = report.get("specs").and_then(JsonValue::as_array) {
                    for item in specs {
                        let item_ok = item
                            .get("ok")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false);
                        let path_s = item.get("path").and_then(JsonValue::as_str).unwrap_or("?");
                        let obs = item
                            .get("obligations")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0);
                        let probe_sum = item
                            .get("probe")
                            .and_then(|p| {
                                p.get("summary")
                                    .and_then(JsonValue::as_str)
                                    .or_else(|| p.get("error").and_then(JsonValue::as_str))
                            })
                            .unwrap_or("probe skipped");
                        if let Some(err) = item.get("error").and_then(JsonValue::as_str) {
                            println!("  [FAIL] {path_s} — {err}");
                        } else {
                            println!(
                                "  [{}] {:<48} (obligations={:<2}) | {}",
                                if item_ok { "PASS" } else { "FAIL" },
                                path_s,
                                obs,
                                probe_sum
                            );
                            if !item_ok {
                                if let Some(fails) = item
                                    .get("failed_obligations")
                                    .and_then(JsonValue::as_array)
                                {
                                    let names: Vec<&str> =
                                        fails.iter().filter_map(JsonValue::as_str).collect();
                                    if !names.is_empty() {
                                        println!("           failed: {}", names.join(", "));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(ctrls) = report.get("controls").and_then(JsonValue::as_array) {
                    for item in ctrls {
                        let item_ok = item
                            .get("ok")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false);
                        let path_s = item.get("path").and_then(JsonValue::as_str).unwrap_or("?");
                        if let Some(err) = item.get("error").and_then(JsonValue::as_str) {
                            println!("  [CTRL FAIL] {path_s} — {err}");
                        } else {
                            let leaves = item.get("leaves").and_then(JsonValue::as_i64).unwrap_or(0);
                            let holds = item.get("holds").and_then(JsonValue::as_i64).unwrap_or(0);
                            println!(
                                "  [{}] {:<45} (leaves={:<2}, holds={:<2}) | structural_static",
                                if item_ok { "CTRL OK" } else { "CTRL FAIL" },
                                path_s,
                                leaves,
                                holds
                            );
                        }
                    }
                }
                if let Some(lenses) = report.get("lenses").and_then(JsonValue::as_array) {
                    for item in lenses {
                        let item_ok = item
                            .get("ok")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false);
                        let path_s = item.get("path").and_then(JsonValue::as_str).unwrap_or("?");
                        if let Some(err) = item.get("error").and_then(JsonValue::as_str) {
                            println!("  [LENS FAIL] {path_s} — {err}");
                        } else {
                            let alts = item.get("alts").and_then(JsonValue::as_i64).unwrap_or(0);
                            let q = item.get("quotients").and_then(JsonValue::as_i64).unwrap_or(0);
                            println!(
                                "  [{}] {:<45} (alts={:<2}, quotients={:<2}) | experimental qf_abv",
                                if item_ok { "LENS OK" } else { "LENS FAIL" },
                                path_s,
                                alts,
                                q
                            );
                        }
                    }
                }
                if let Some(models) = report.get("models").and_then(JsonValue::as_array) {
                    for item in models {
                        let item_ok = item
                            .get("ok")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false);
                        let path_s = item.get("path").and_then(JsonValue::as_str).unwrap_or("?");
                        if let Some(err) = item.get("error").and_then(JsonValue::as_str) {
                            println!("  [MODEL FAIL] {path_s} — {err}");
                        } else if let Some(viol) = item.get("violation").and_then(JsonValue::as_str) {
                            println!("  [MODEL FAIL] {path_s} — {viol}");
                        } else {
                            let states = item
                                .get("reachable_states")
                                .and_then(JsonValue::as_i64)
                                .unwrap_or(0);
                            let trans = item
                                .get("transitions_checked")
                                .and_then(JsonValue::as_i64)
                                .unwrap_or(0);
                            let ms = item
                                .get("elapsed_ms")
                                .and_then(JsonValue::as_f64)
                                .unwrap_or(0.0);
                            println!(
                                "  [{}] {:<45} (states={:<5}, trans={:<6}, {:.1} ms) | experimental bfs",
                                if item_ok { "MODEL OK" } else { "MODEL FAIL" },
                                path_s,
                                states,
                                trans,
                                ms
                            );
                        }
                    }
                }
                if let Some(unf) = report
                    .get("unformatted_files")
                    .and_then(JsonValue::as_array)
                {
                    for f in unf {
                        if let Some(s) = f.as_str() {
                            eprintln!("  [FMT CHECK] needs formatting: {s}");
                        }
                    }
                }
                if let Some(errs) = report.get("fmt_errors").and_then(JsonValue::as_array) {
                    for e in errs {
                        if let Some(s) = e.as_str() {
                            eprintln!("  [FMT ERROR] {s}");
                        }
                    }
                }
                let model_n = report
                    .get("checked_models")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0);
                if model_n > 0 {
                    println!(
                        "[CHECK {}] {} spec(s) proved, {} ctrl(s) structurally checked, {} lens(es) verified, {} model(s) explored in {:.2} ms",
                        if ok { "OK" } else { "FAILED" },
                        report
                            .get("checked_specs")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0),
                        report
                            .get("checked_controls")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0),
                        report
                            .get("checked_lenses")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0),
                        model_n,
                        elapsed
                    );
                } else {
                    println!(
                        "[CHECK {}] {} spec(s) proved, {} ctrl(s) structurally checked, {} lens(es) verified in {:.2} ms",
                        if ok { "OK" } else { "FAILED" },
                        report
                            .get("checked_specs")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0),
                        report
                            .get("checked_controls")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0),
                        report
                            .get("checked_lenses")
                            .and_then(JsonValue::as_i64)
                            .unwrap_or(0),
                        elapsed
                    );
                }
            }
            if ok { 0 } else { 1 }
        }
        Err(e) => {
            emit_cli_error(json_out, &e);
            1
        }
    }
}
