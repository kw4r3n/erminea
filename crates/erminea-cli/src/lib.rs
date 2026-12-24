pub use erminea_ir::{action_codegen, host_proc_c, host_proto_c};
mod bundle;
pub mod check;
pub mod init_proj;
pub mod mcp;
pub mod sync_proj;
pub(crate) use check::check_paths_report;
pub use check::run_check_cmd;
pub use mcp::handle_mcp_stream;

use erminea_ir::{
    compile_kernel_plan, parse_schedule_sexp_from_path, probe_mlir_toolchain, ExecutionTarget,
    ScheduleModule,
};
use erminea_judge::host_autotune;
use erminea_judge::probe::{probe_host_spec_smt, probe_spec_module_smt, ProbeReport};
use erminea_judge::{
    autotune_spec, check_kernel_columns_and_reduce_equivalence, cpu_cache_aware_ceiling,
    diagnose_roofline, fold_gpu_output_words, gpu_device_ceiling, init_gpu_output_words,
    probe_smt_solvers, probe_vulkan_device, prove_host_protocol_smt, prove_kernel_schedule_smt,
    prove_spec_actions_smt_with_lock, run_dynamic_cpu_words_kernel_so, sweep_capacities_spec,
    AutotuneTargetFilter, HostProofReport, VulkanComputeRunner,
};
use erminea_spec::fmt::fmt_ermn_source;
use erminea_spec::host_proto::{
    load_host_schedule_from_path, load_host_spec_from_path, validate_host_spec_and_schedule,
    HostScheduleDef, HostSpecModule,
};
use erminea_spec::{
    check_protocol, parse_sexp_single, parse_spec_sexp_from_path,
    run_spec_kernel_multi_reduce_typed, synthesize_typed_columns, AsyncGpuConvolverSpec,
    SpecModule,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static CLI_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn next_tmp_seq() -> u64 {
    CLI_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
}

fn print_usage() {
    eprintln!(
        "erminea 0.1.0 - Spec-to-Roofline Equivalence, MLIR Compiler & Hardware Autotuner\n\
         \n\
         Usage (Spec-Driven Compiler, Verifier & Autotuner):\n\
         \x20 erminea init           [dir] [--embed] [--template standalone|host|stateless|ctrl|bundle] [--name <mod>] [--umbrella <hdr>] [--sync] [--force] [--json]\n\
         \x20 erminea sync           [dir_or_manifest] [--check] [--autotune] [--forbid-assumed] [--no-probe] [--json]\n\
         \x20 erminea check          [paths...] [--no-probe] [--fmt-check] [--forbid-assumed] [--json]\n\
         \x20 erminea probe          <spec.ermn|spec.sexp> [--json]            Detect vacuity, under-constraints & determinism\n\
         \x20 erminea fmt            [--check] [--stdout] [--json] <files...>  Lossless formatter with canonical AST check\n\
         \x20 erminea canon-sexp     <file.ermn> [--json]                      Lower `{{ ... }}` blocks to canonical S-expressions\n\
         \x20 erminea prove-actions  <spec.ermn> [--lock-assumed a,b | --forbid-assumed]\n\
         \x20 erminea prove-host     <host.spec.ermn> [host.sched.ermn] [--json]\n\
         \x20 erminea emit-actions-c <spec.ermn|spec.sexp> <out.h> [--forbid-assumed | --lock-assumed a,b] [--json]\n\
         \x20 erminea emit-host-c    <host.spec.ermn> [host.sched.ermn] <out.h> [--json]\n\
         \x20 erminea emit-ctrl-c    <ctrl.ermn> <out.h> [--json]              Check structural control-plane spec & emit C11 header\n\
         \x20 erminea emit-lens-c    <lens.ermn> <out.h> [--json]              [Experimental] Prove QF_ABV lens & emit C11 header\n\
         \x20 erminea emit-model-c   <model.ermn> <out.h> [--json]             [Experimental] Explore BFS model & emit C11 conformance header\n\
         \x20 erminea emit-host-wasm <host.spec.ermn> [host.sched.ermn] <out.wasm> [--json]\n\
         \x20 erminea autotune-host  <host.spec.ermn> [--out best.sched.ermn] [--trials N] [--no-loop-tune] [--header-out out.h [--build-cmd \"<cmd>\"] --bench-cmd \"<cmd>\" --metric k1[,k2,...]] [--json]\n\
         \x20 erminea emit-bundle    <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...] [--cpu-arch <arch|none>]\n\
         \x20 erminea autotune       <spec.sexp> [--target all|cpu|gpu] [--capacity N] [--sweep-capacities N1,N2,...]\n\
         \x20                                    [--out best.sched.sexp] [--out-cpu c.sexp] [--out-gpu g.sexp]\n\
         \x20 erminea emit-mlir      <spec.sexp> <sched.sexp>                  Parse Spec + Schedule ASTs and emit MLIR\n\
         \x20 erminea prove          <spec.sexp> <sched.sexp>                  BFS protocol check + Bitwuzla QF_BVFP proofs\n\
         \x20 erminea judge          <spec.sexp> <sched.sexp> [N]              Prove -> MLIR -> CPU(.so)/GPU(.spv) + Roofline\n\
         \x20 erminea mcp            [--allow-exec]                           Start JSON-RPC 2.0 MCP server on stdio\n\
         \n\
         Usage (Toolchain & Hardware Self-Tests):\n\
         \x20 erminea doctor                                                   Probe Bitwuzla/Z3, MLIR/clang, and Vulkan GPU"
    );
}

pub(crate) fn write_lockfile(path_str: &str, content: &str) -> Result<String, String> {
    let p = Path::new(path_str);
    if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
        if fname.to_ascii_lowercase().contains(".spec.") {
            return Err(format!("refusing to overwrite spec file `{path_str}`"));
        }
    }
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory `{parent:?}`: {e}"))?;
        }
    }
    fs::write(p, content).map_err(|e| format!("failed to write `{path_str}`: {e}"))?;
    Ok(path_str.to_string())
}

pub(crate) fn reject_source_output_path(path_str: &str) -> Result<(), String> {
    let lower = path_str.to_ascii_lowercase();
    if lower.contains(".spec.") || lower.ends_with(".ermn") || lower.ends_with(".sexp") {
        return Err(format!(
            "refusing to emit generated code over source/spec path `{path_str}`"
        ));
    }
    Ok(())
}

pub(crate) fn host_layout_label<'a>(spec: &HostSpecModule, sched: &'a HostScheduleDef) -> &'a str {
    if spec
        .single_owner
        .as_ref()
        .is_some_and(|so| !so.has_target_table())
        && spec.protocol.is_none()
    {
        "stateless"
    } else {
        sched.mode.label()
    }
}

fn run_autotune_cmd(args: &[String]) -> i32 {
    let json_out = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: erminea autotune <spec.sexp> [--target all|cpu|gpu] [--capacity N] [--sweep-capacities N1,N2,...] [--out best.sched.sexp] [--out-cpu c.sexp] [--out-gpu g.sexp] [--forbid-assumed | --lock-assumed a,b] [--json]"
        );
        return 0;
    }

    let mut spec_path_opt: Option<&str> = None;
    let mut filter = AutotuneTargetFilter::All;
    let mut cap_override: Option<usize> = None;
    let mut sweep_caps: Option<Vec<usize>> = None;
    let mut out_best: Option<&str> = None;
    let mut out_cpu: Option<&str> = None;
    let mut out_gpu: Option<&str> = None;
    let mut locked_assumed: Option<Vec<String>> = None;
    let mut saw_forbid = false;
    let mut saw_lock = false;

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--target" => {
                let Some(val) = args.get(idx + 1) else {
                    emit_cli_error(json_out, "`--target` requires `all`, `cpu`, or `gpu`");
                    return 1;
                };
                match AutotuneTargetFilter::parse(val) {
                    Ok(f) => filter = f,
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                }
                idx += 2;
            }
            "--capacity" => {
                let Some(val) = args.get(idx + 1) else {
                    emit_cli_error(json_out, "`--capacity` requires an integer");
                    return 1;
                };
                match val.parse::<usize>() {
                    Ok(n) if n > 0 => cap_override = Some(n),
                    _ => {
                        emit_cli_error(json_out, &format!("invalid `--capacity {val}`"));
                        return 1;
                    }
                }
                idx += 2;
            }
            "--sweep-capacities" => {
                match parse_sweep_capacities_flag(args, idx) {
                    Ok((list, next_idx)) => {
                        sweep_caps = Some(list);
                        idx = next_idx;
                    }
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                }
            }
            "--out" => {
                let Some(val) = args.get(idx + 1) else {
                    emit_cli_error(json_out, "`--out` requires a file path");
                    return 1;
                };
                out_best = Some(val.as_str());
                idx += 2;
            }
            "--out-cpu" => {
                let Some(val) = args.get(idx + 1) else {
                    emit_cli_error(json_out, "`--out-cpu` requires a file path");
                    return 1;
                };
                out_cpu = Some(val.as_str());
                idx += 2;
            }
            "--out-gpu" => {
                let Some(val) = args.get(idx + 1) else {
                    emit_cli_error(json_out, "`--out-gpu` requires a file path");
                    return 1;
                };
                out_gpu = Some(val.as_str());
                idx += 2;
            }
            "--json" => {
                idx += 1;
            }
            "--forbid-assumed" | "--lock-assumed" => {
                match parse_assumed_lock_flag(args, idx, &mut saw_forbid, &mut saw_lock) {
                    Ok((lock, next_idx)) => {
                        locked_assumed = Some(lock);
                        idx = next_idx;
                    }
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                }
            }
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown autotune argument `{other}`"));
                return 1;
            }
            pos => {
                if spec_path_opt.is_some() {
                    emit_cli_error(
                        json_out,
                        &format!("unexpected extra autotune positional argument `{pos}`"),
                    );
                    return 1;
                }
                spec_path_opt = Some(pos);
                idx += 1;
            }
        }
    }
    let Some(spec_path) = spec_path_opt else {
        emit_cli_error(
            json_out,
            "Usage: erminea autotune <spec.sexp> [--target all|cpu|gpu] [--capacity N] [--sweep-capacities N1,N2,...] [--out best.sched.sexp] [--out-cpu c.sexp] [--out-gpu g.sexp] [--forbid-assumed | --lock-assumed a,b] [--json]",
        );
        return 1;
    };

    let mut spec = match parse_spec_sexp_from_path(std::path::Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            emit_cli_error(json_out, &format!("in `{spec_path}`: {e}"));
            return 1;
        }
    };

    if !spec.discrete_actions.is_empty() || !spec.invariants.is_empty() {
        let action_report = prove_spec_actions_smt_with_lock(&spec, locked_assumed.as_deref());
        if !action_report.all_proved {
            let payload = erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": false,
                "all_passed": false,
                "status": "rejected_by_action_smt_prover",
                "spec": spec.name,
                "discrete_actions": action_report,
            }));
            if json_out {
                println!("{payload}");
            } else {
                eprintln!("{payload}");
            }
            return 1;
        }
    }

    if let Some(caps) = sweep_caps {
        match sweep_capacities_spec(&spec, &caps) {
            Ok(rep) => {
                println!(
                    "{}",
                    erminea_spec::json::to_json_pretty(&rep)
                );
                return 0;
            }
            Err(e) => {
                emit_cli_error(json_out, &format!("capacity sweep failed: {e}"));
                return 1;
            }
        }
    }

    if let Some(new_cap) = cap_override {
        let target_tbl_name = spec.kernels.first().map(|k| k.table.clone());
        let tbl_opt = match target_tbl_name.as_deref() {
            Some(tname) => spec.tables.iter_mut().find(|t| t.name == tname),
            None => spec.tables.first_mut(),
        };
        if let Some(tbl) = tbl_opt {
            tbl.capacity = new_cap;
            if let Some((w_param, h_param)) = tbl.grid_2d.clone() {
                let (gw, gh) = erminea_judge::factor_2d_grid_capacity(new_cap);
                for p in &mut tbl.params {
                    if p.name == w_param {
                        p.default_bits = gw as u32;
                    } else if p.name == h_param {
                        p.default_bits = gh as u32;
                    }
                }
            }
        }
    }

    let (report, _, _) = match autotune_spec(&spec, filter) {
        Ok(res) => res,
        Err(e) => {
            emit_cli_error(json_out, &format!("autotune failed: {e}"));
            return 1;
        }
    };

    let mut written_files = Vec::new();
    if let Some(p) = out_best {
        let winner = match filter {
            AutotuneTargetFilter::Cpu => report.best_cpu.as_ref(),
            AutotuneTargetFilter::Gpu => report.best_gpu.as_ref(),
            AutotuneTargetFilter::All => report.best_overall.as_ref(),
        };
        if let Some(w) = winner {
            match write_lockfile(p, &w.sched_sexp) {
                Ok(saved) => written_files.push(saved),
                Err(e) => {
                    emit_cli_error(json_out, &e);
                    return 1;
                }
            }
        }
    }
    if let (Some(p), Some(w)) = (out_cpu, report.best_cpu.as_ref()) {
        match write_lockfile(p, &w.sched_sexp) {
            Ok(saved) => written_files.push(saved),
            Err(e) => {
                emit_cli_error(json_out, &e);
                return 1;
            }
        }
    }
    if let (Some(p), Some(w)) = (out_gpu, report.best_gpu.as_ref()) {
        match write_lockfile(p, &w.sched_sexp) {
            Ok(saved) => written_files.push(saved),
            Err(e) => {
                emit_cli_error(json_out, &e);
                return 1;
            }
        }
    }

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "written_lockfiles": written_files,
            "autotune": report,
        }))
    );
    if report.best_overall.is_some() { 0 } else { 1 }
}

pub fn load_spec_and_sched(
    spec_path: &str,
    sched_path: &str,
) -> Result<(SpecModule, ScheduleModule), String> {
    let spec = parse_spec_sexp_from_path(Path::new(spec_path))
        .map_err(|e| format!("in `{spec_path}`: {e}"))?;
    let sched = parse_schedule_sexp_from_path(Path::new(sched_path))
        .map_err(|e| format!("in `{sched_path}`: {e}"))?;

    if sched.binds_spec != spec.name {
        return Err(format!(
            "schedule `{}` binds_spec `{}`, expected `{}`",
            sched.name, sched.binds_spec, spec.name
        ));
    }
    Ok((spec, sched))
}

pub fn verify_spec_protocols(spec: &SpecModule) -> (bool, Vec<erminea_spec::json::JsonValue>) {
    let mut all_ok = true;
    let mut reports = Vec::with_capacity(spec.protocols.len());

    for proto in &spec.protocols {
        let machine = AsyncGpuConvolverSpec::from_declarative(proto);
        match check_protocol(&machine, 50_000) {
            Ok(rep) => {
                reports.push(erminea_spec::json_val!({
                    "name": proto.name,
                    "passed": true,
                    "slots": proto.slots,
                    "epoch_guard": proto.enforce_epoch_guard,
                    "reachable_states": rep.reachable_states,
                    "transitions_checked": rep.transitions_checked,
                }));
            }
            Err(violation) => {
                all_ok = false;
                reports.push(erminea_spec::json_val!({
                    "name": proto.name,
                    "passed": false,
                    "slots": proto.slots,
                    "epoch_guard": proto.enforce_epoch_guard,
                    "violation": format!("{violation:?}"),
                }));
            }
        }
    }

    (all_ok, reports)
}

fn run_emit_mlir_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea emit-mlir <spec.sexp> <sched.sexp> [--kernel <name>]");
        return 0;
    }
    let mut pos: Vec<&str> = Vec::new();
    let mut kernel_opt: Option<&str> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--kernel" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("`--kernel` requires a kernel name");
                    return 1;
                };
                kernel_opt = Some(val.as_str());
                i += 2;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown `emit-mlir` option `{other}`");
                return 1;
            }
            p => {
                pos.push(p);
                i += 1;
            }
        }
    }
    if pos.len() != 2 {
        eprintln!("Usage: erminea emit-mlir <spec.sexp> <sched.sexp> [--kernel <name>]");
        return 1;
    }
    let (spec, sched) = match load_spec_and_sched(pos[0], pos[1]) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    if kernel_opt.is_some() || sched.kernel_schedules.len() <= 1 {
        return match compile_kernel_plan(&spec, &sched, kernel_opt) {
            Ok(plan) => {
                print!("{}", plan.mlir_source);
                0
            }
            Err(e) => {
                eprintln!("MLIR compilation plan failed: {e}");
                1
            }
        };
    }
    let mut plans = Vec::with_capacity(sched.kernel_schedules.len());
    for ks in &sched.kernel_schedules {
        match compile_kernel_plan(&spec, &sched, Some(&ks.kernel_name)) {
            Ok(plan) => plans.push(plan),
            Err(e) => {
                eprintln!("MLIR compilation plan failed for `{}`: {e}", ks.kernel_name);
                return 1;
            }
        }
    }
    let all_cpu = plans
        .iter()
        .all(|p| !matches!(p.target, ExecutionTarget::Gpu { .. }));
    if all_cpu {
        let srcs: Vec<String> = plans.into_iter().map(|p| p.mlir_source).collect();
        match erminea_ir::MlirToolchain::merge_cpu_mlir_modules(&srcs) {
            Ok(merged) => {
                print!("{merged}");
                0
            }
            Err(e) => {
                eprintln!("CPU MLIR module merge failed: {e}");
                1
            }
        }
    } else {
        let joined: Vec<String> = plans.into_iter().map(|p| p.mlir_source).collect();
        print!("{}", joined.join("\n"));
        0
    }
}


fn run_prove_actions_cmd(args: &[String]) -> i32 {
    let json_out = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: erminea prove-actions <spec.ermn> [--lock-assumed a,b | --forbid-assumed] [--json]"
        );
        return 0;
    }
    let mut spec_path_opt: Option<&str> = None;
    let mut locked_assumed: Option<Vec<String>> = None;
    let mut saw_forbid = false;
    let mut saw_lock = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                i += 1;
            }
            "--forbid-assumed" | "--lock-assumed" => {
                match parse_assumed_lock_flag(args, i, &mut saw_forbid, &mut saw_lock) {
                    Ok((lock, next_i)) => {
                        locked_assumed = Some(lock);
                        i = next_i;
                    }
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                }
            }
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown `prove-actions` option `{other}`"));
                return 1;
            }
            pos => {
                if spec_path_opt.is_some() {
                    emit_cli_error(
                        json_out,
                        &format!("unexpected extra `prove-actions` positional argument `{pos}`"),
                    );
                    return 1;
                }
                spec_path_opt = Some(pos);
                i += 1;
            }
        }
    }
    let Some(spec_path) = spec_path_opt else {
        emit_cli_error(
            json_out,
            "Usage: erminea prove-actions <spec.ermn> [--lock-assumed a,b | --forbid-assumed] [--json]",
        );
        return 1;
    };

    let spec = match parse_spec_sexp_from_path(std::path::Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            emit_cli_error(json_out, &format!("in `{spec_path}`: {e}"));
            return 1;
        }
    };
    let (proto_ok, proto_reports) = verify_spec_protocols(&spec);
    let action_report = prove_spec_actions_smt_with_lock(&spec, locked_assumed.as_deref());
    let ok = proto_ok && action_report.all_proved;
    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "all_passed": ok,
            "spec": spec.name,
            "protocols": proto_reports,
            "discrete_actions": action_report,
        }))
    );
    if ok { 0 } else { 1 }
}

pub(crate) fn host_proof_report_to_json(
    spec_name: &str,
    sched_name: Option<&str>,
    rep: &HostProofReport,
) -> erminea_spec::json::JsonValue {
    let obs: Vec<erminea_spec::json::JsonValue> = rep
        .obligations
        .iter()
        .map(|ob| {
            erminea_spec::json_val!({
                "name": ob.name,
                "proved": ob.proved,
                "solver_ms": ob.solver_ms,
                "detail": ob.detail,
            })
        })
        .collect();
    erminea_spec::json_val!({
        "all_proved": rep.all_proved,
        "spec": spec_name,
        "schedule": sched_name,
        "total_solver_ms": rep.total_solver_ms,
        "obligations": obs,
    })
}

fn split_json_flag(args: &[String]) -> (bool, Vec<&str>) {
    let mut json_out = false;
    let mut rest = Vec::with_capacity(args.len());
    for a in args {
        if a == "--json" {
            json_out = true;
        } else {
            rest.push(a.as_str());
        }
    }
    (json_out, rest)
}

fn emit_cli_error(json_out: bool, msg: &str) {
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": false,
                "error": msg,
            }))
        );
    } else {
        eprintln!("{msg}");
    }
}

pub(crate) fn parse_sweep_capacities_flag(
    args: &[String],
    idx: usize,
) -> Result<(Vec<usize>, usize), String> {
    let val = args.get(idx + 1).ok_or_else(|| {
        "`--sweep-capacities` requires comma-separated integers (e.g. 64,256,1024,4096)"
            .to_string()
    })?;
    let parsed: Result<Vec<usize>, _> = val
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>())
        .collect();
    match parsed {
        Ok(list) if !list.is_empty() && list.iter().all(|&n| n > 0) => Ok((list, idx + 2)),
        _ => Err(format!("invalid `--sweep-capacities {val}`")),
    }
}

pub(crate) fn parse_assumed_lock_flag(
    args: &[String],
    idx: usize,
    saw_forbid: &mut bool,
    saw_lock: &mut bool,
) -> Result<(Vec<String>, usize), String> {
    if args[idx] == "--forbid-assumed" {
        if *saw_lock {
            return Err("cannot combine `--forbid-assumed` and `--lock-assumed`".to_string());
        }
        *saw_forbid = true;
        Ok((Vec::new(), idx + 1))
    } else {
        if *saw_forbid {
            return Err("cannot combine `--forbid-assumed` and `--lock-assumed`".to_string());
        }
        let val = args
            .get(idx + 1)
            .ok_or_else(|| "`--lock-assumed` requires comma-separated action names".to_string())?;
        *saw_lock = true;
        let list = val
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        Ok((list, idx + 2))
    }
}

pub(crate) fn to_pascal_ident(snake: &str) -> String {
    let mut out = String::with_capacity(snake.len());
    for part in snake.split(|c: char| !c.is_ascii_alphanumeric()).filter(|s| !s.is_empty()) {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            for ch in chars {
                out.push(ch);
            }
        }
    }
    if out.is_empty() {
        "HostModule".to_string()
    } else {
        out
    }
}

struct TempFileGuard(std::path::PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run_prove_host_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    if pos.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!("Usage: erminea prove-host <host_spec.ermn> [host_sched.ermn] [--json]");
        return 0;
    }
    if let Some(bad) = pos.iter().find(|a| a.starts_with('-')) {
        emit_cli_error(json_out, &format!("unknown `prove-host` option `{bad}`"));
        return 1;
    }
    let Some(&spec_path) = pos.first() else {
        emit_cli_error(
            json_out,
            "Usage: erminea prove-host <host_spec.ermn> [host_sched.ermn] [--json]",
        );
        return 1;
    };
    if pos.len() > 2 {
        emit_cli_error(json_out, &format!("unexpected argument `{}` in `prove-host`", pos[2]));
        return 1;
    }
    let spec = match load_host_spec_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            emit_cli_error(json_out, &format!("in `{spec_path}`: {e}"));
            return 1;
        }
    };
    let sched = if let Some(&sp) = pos.get(1) {
        match load_host_schedule_from_path(Path::new(sp)) {
            Ok(sc) => Some(sc),
            Err(e) => {
                emit_cli_error(json_out, &format!("in `{sp}`: {e}"));
                return 1;
            }
        }
    } else {
        None
    };

    if let Err(e) = validate_host_spec_and_schedule(&spec, sched.as_ref()) {
        emit_cli_error(json_out, &format!("[REJECTED: STATIC CHECK] {e}"));
        return 1;
    }
    match prove_host_protocol_smt(&spec) {
        Ok(rep) => {
            if json_out {
                println!(
                    "{}",
                    erminea_spec::json::to_json_pretty(&host_proof_report_to_json(
                        &spec.name,
                        sched.as_ref().map(|s| s.name.as_str()),
                        &rep,
                    ))
                );
            } else {
                for ob in &rep.obligations {
                    println!(
                        "  [{}] {:<30} ({:>6.2} ms) — {}",
                        if ob.proved { "PROVED" } else { "FAILED" },
                        ob.name,
                        ob.solver_ms,
                        ob.detail
                    );
                }
            }
            if rep.all_proved { 0 } else { 1 }
        }
        Err(e) => {
            emit_cli_error(json_out, &format!("solver error: {e}"));
            1
        }
    }
}

pub(crate) fn load_and_prove_host_for_emit(
    spec_path: &str,
    sched_path: Option<&str>,
) -> Result<(HostSpecModule, HostScheduleDef, HostProofReport), (String, Option<erminea_spec::json::JsonValue>)> {
    let spec = load_host_spec_from_path(Path::new(spec_path))
        .map_err(|e| (format!("spec error: {e}"), None))?;
    let sched = match sched_path {
        Some(sp) => load_host_schedule_from_path(Path::new(sp))
            .map_err(|e| (format!("schedule error: {e}"), None))?,
        None => HostScheduleDef::default_for_spec(&spec),
    };
    validate_host_spec_and_schedule(&spec, Some(&sched))
        .map_err(|e| (format!("[REJECTED: STATIC CHECK] {e}"), None))?;
    let rep = prove_host_protocol_smt(&spec)
        .map_err(|e| (format!("solver error: {e}"), None))?;
    if !rep.all_proved {
        let j = host_proof_report_to_json(&spec.name, Some(&sched.name), &rep);
        return Err((
            "[ABORT] refusing to emit host output for unproved host_spec".to_string(),
            Some(j),
        ));
    }
    Ok((spec, sched, rep))
}

fn parse_emit_host_pos_args<'a>(
    pos: &[&'a str],
) -> Option<(&'a str, Option<&'a str>, &'a str)> {
    match pos.len() {
        2 => Some((pos[0], None, pos[1])),
        3 => Some((pos[0], Some(pos[1]), pos[2])),
        _ => None,
    }
}

fn report_host_text_emitted(
    json_out: bool,
    out_path: &str,
    src: &str,
    spec: &HostSpecModule,
    sched: &HostScheduleDef,
    solver_ms: f64,
) -> i32 {
    if let Err(e) = write_lockfile(out_path, src) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    let layout_lbl = host_layout_label(spec, sched);
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "out_path": out_path,
                "bytes": src.len(),
                "layout": layout_lbl,
                "bitwuzla_ms": solver_ms,
            }))
        );
    } else {
        println!(
            "[EMITTED] {} ({} bytes, layout={}, bitwuzla={:.2} ms)",
            out_path,
            src.len(),
            layout_lbl,
            solver_ms
        );
    }
    0
}

fn prepare_emit_host<'a>(
    cmd: &str,
    usage: &str,
    args: &'a [String],
) -> Result<
    (
        bool,
        &'a str,
        erminea_spec::host_proto::HostSpecModule,
        erminea_spec::host_proto::HostScheduleDef,
        erminea_judge::host_proto_smt::HostProofReport,
    ),
    i32,
> {
    let (json_out, pos) = split_json_flag(args);
    if pos.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!("{usage}");
        return Err(0);
    }
    if let Some(bad) = pos.iter().find(|a| a.starts_with('-')) {
        emit_cli_error(json_out, &format!("unknown `{cmd}` option `{bad}`"));
        return Err(1);
    }
    let Some((spec_p, sched_p, out_path)) = parse_emit_host_pos_args(&pos) else {
        emit_cli_error(json_out, usage);
        return Err(1);
    };
    if let Err(e) = reject_source_output_path(out_path) {
        emit_cli_error(json_out, &e);
        return Err(1);
    }
    match load_and_prove_host_for_emit(spec_p, sched_p) {
        Ok((spec, sched, rep)) => Ok((json_out, out_path, spec, sched, rep)),
        Err((_, Some(j))) if json_out => {
            println!("{}", erminea_spec::json::to_json_pretty(&j));
            Err(1)
        }
        Err((msg, _)) => {
            emit_cli_error(json_out, &msg);
            Err(1)
        }
    }
}

pub(crate) fn compile_and_prove_lens_path(
    path: &Path,
) -> Result<(erminea_lens::CheckedLensModule, String, erminea_lens::LensProofSummary), String> {
    erminea_lens::compile_lens_path_to_c11_with_solver(path, |smt2| {
        match erminea_judge::run_smtlib2_query(smt2) {
            erminea_judge::SmtProofOutcome::UnsatProved { .. } => erminea_lens::LensSmtReply::Unsat,
            erminea_judge::SmtProofOutcome::SatCounterexample { model, .. } => {
                erminea_lens::LensSmtReply::Sat { model }
            }
            erminea_judge::SmtProofOutcome::SolverUnavailable => {
                erminea_lens::LensSmtReply::Error("SMT solver (bitwuzla/z3) unavailable".to_string())
            }
            erminea_judge::SmtProofOutcome::SolverError { solver, detail } => {
                erminea_lens::LensSmtReply::Error(format!("{solver}: {detail}"))
            }
        }
    })
}

fn run_emit_lens_c_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea emit-lens-c <lens.ermn> <out.h> [--json]");
        return 0;
    }
    let json_out = args.iter().any(|a| a == "--json");
    let pos: Vec<&str> = args
        .iter()
        .filter(|a| *a != "--json")
        .map(String::as_str)
        .collect();
    if pos.len() != 2 {
        emit_cli_error(json_out, "Usage: erminea emit-lens-c <lens.ermn> <out.h> [--json]");
        return 1;
    }
    let (lens_path, out_path) = (pos[0], pos[1]);
    if let Err(e) = reject_source_output_path(out_path) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    let (checked, hdr, proof) = match compile_and_prove_lens_path(Path::new(lens_path)) {
        Ok(triple) => triple,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };
    if let Err(e) = write_lockfile(out_path, &hdr) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "kind": "lens",
                "experimental": true,
                "verification": "qf_abv_disjoint_and_quotient",
                "smt_verified": true,
                "out_path": out_path,
                "bytes": hdr.len(),
                "lenses": checked.summary.lenses,
                "quotients": checked.summary.quotients,
                "alts": checked.summary.alts,
                "max_wire_bytes": checked.summary.max_wire_bytes,
                "quotient_checks": proof.quotient_checks,
                "alt_pair_checks": proof.alt_pair_checks,
            }))
        );
    } else {
        println!(
            "[LENS OK] emitted {out_path} ({} bytes | lenses={} quotients={} alts={} proofs={} | experimental qf_abv)",
            hdr.len(),
            checked.summary.lenses,
            checked.summary.quotients,
            checked.summary.alts,
            proof.total_obligations
        );
    }
    0
}

fn run_emit_model_c_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea emit-model-c <model.ermn> <out.h> [--json]");
        return 0;
    }
    let (json_out, rest) = split_json_flag(args);
    if rest.len() != 2 {
        emit_cli_error(
            json_out,
            "Usage: erminea emit-model-c <model.ermn> <out.h> [--json]",
        );
        return 1;
    }
    let (model_path, out_path) = (rest[0], rest[1]);
    if let Err(e) = reject_source_output_path(out_path) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    let model = match erminea_spec::state_model::load_state_model_from_path(Path::new(model_path)) {
        Ok(m) => m,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };
    let bfs = match erminea_spec::state_model::check_state_model(&model) {
        Ok(rep) => rep,
        Err(v) => {
            emit_cli_error(
                json_out,
                &format!(
                    "model `{model_path}` violated: {}",
                    erminea_spec::state_model::format_model_violation(&v)
                ),
            );
            return 1;
        }
    };
    let hdr = erminea_ir::state_model_c::emit_state_model_c11_header(&model);
    if let Err(e) = write_lockfile(out_path, &hdr) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "kind": "model",
                "experimental": true,
                "verification": "bfs_explicit_state_model",
                "smt_verified": false,
                "out_path": out_path,
                "bytes": hdr.len(),
                "reachable_states": bfs.reachable_states,
                "transitions_checked": bfs.transitions_checked,
            }))
        );
    } else {
        println!(
            "[MODEL OK] emitted {out_path} ({} bytes | states={} trans={} | experimental bfs)",
            hdr.len(),
            bfs.reachable_states,
            bfs.transitions_checked
        );
    }
    0
}

fn run_emit_ctrl_c_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea emit-ctrl-c <ctrl.ermn> <out.h> [--json]");
        return 0;
    }
    let json_out = args.iter().any(|a| a == "--json");
    let pos: Vec<&str> = args
        .iter()
        .filter(|a| *a != "--json")
        .map(String::as_str)
        .collect();
    if pos.len() != 2 {
        emit_cli_error(json_out, "Usage: erminea emit-ctrl-c <ctrl.ermn> <out.h> [--json]");
        return 1;
    }
    let (ctrl_path, out_path) = (pos[0], pos[1]);
    if let Err(e) = reject_source_output_path(out_path) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    let (checked, hdr) = match erminea_ctrl::compile_ctrl_path_to_c11(Path::new(ctrl_path)) {
        Ok(pair) => pair,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };
    if let Err(e) = write_lockfile(out_path, &hdr) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "kind": "ctrl",
                "verification": "structural_static",
                "smt_verified": false,
                "out_path": out_path,
                "bytes": hdr.len(),
                "states": checked.summary.states,
                "leaves": checked.summary.leaves,
                "preempts": checked.summary.preempts,
                "regions": checked.summary.regions,
                "holds": checked.summary.holds,
                "transitions": checked.summary.transitions,
            }))
        );
    } else {
        println!(
            "[CTRL OK] emitted {out_path} ({} bytes | regions={} leaves={} preempts={} holds={} | structural_static)",
            hdr.len(),
            checked.summary.regions,
            checked.summary.leaves,
            checked.summary.preempts,
            checked.summary.holds
        );
    }
    0
}

pub(crate) fn prove_and_emit_actions_c11(
    spec_path: &str,
    locked_assumed: Option<&[String]>,
) -> Result<(SpecModule, String, usize, f64), (String, Option<erminea_spec::json::JsonValue>)> {
    let t0 = std::time::Instant::now();
    let spec = parse_spec_sexp_from_path(Path::new(spec_path))
        .map_err(|e| (format!("in `{spec_path}`: {e}"), None))?;
    let (proto_ok, proto_reports) = verify_spec_protocols(&spec);
    let action_report = prove_spec_actions_smt_with_lock(&spec, locked_assumed);
    if !proto_ok || !action_report.all_proved {
        let payload = erminea_spec::json_val!({
            "ok": false,
            "spec": spec.name,
            "protocols": proto_reports,
            "discrete_actions": action_report,
        });
        return Err((
            "[ABORT] refusing to emit actions header for unproved spec".to_string(),
            Some(payload),
        ));
    }
    let hdr = action_codegen::emit_c11_actions_header(&spec).map_err(|e| (e, None))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let obligation_count = action_report.obligations.len();
    Ok((spec, hdr, obligation_count, elapsed_ms))
}

fn run_emit_actions_c_cmd(args: &[String]) -> i32 {
    let usage = "Usage: erminea emit-actions-c <spec.ermn|spec.sexp> <out.h> [--forbid-assumed | --lock-assumed a,b] [--json]";
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("{usage}");
        return 0;
    }
    let json_out = args.iter().any(|a| a == "--json");
    let mut pos: Vec<&str> = Vec::new();
    let mut locked_assumed: Option<Vec<String>> = None;
    let mut saw_forbid = false;
    let mut saw_lock = false;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--json" => idx += 1,
            "--forbid-assumed" | "--lock-assumed" => {
                match parse_assumed_lock_flag(args, idx, &mut saw_forbid, &mut saw_lock) {
                    Ok((lock, next_idx)) => {
                        locked_assumed = Some(lock);
                        idx = next_idx;
                    }
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                }
            }
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown `emit-actions-c` option `{other}`"));
                return 1;
            }
            p => {
                pos.push(p);
                idx += 1;
            }
        }
    }
    if pos.len() != 2 {
        emit_cli_error(json_out, usage);
        return 1;
    }
    let (spec_path, out_path) = (pos[0], pos[1]);
    if let Err(e) = reject_source_output_path(out_path) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    let (spec, hdr, obligation_count, solver_ms) =
        match prove_and_emit_actions_c11(spec_path, locked_assumed.as_deref()) {
            Ok(t) => t,
            Err((_, Some(j))) if json_out => {
                println!("{}", erminea_spec::json::to_json_pretty(&j));
                return 1;
            }
            Err((msg, _)) => {
                emit_cli_error(json_out, &msg);
                return 1;
            }
        };
    if let Err(e) = write_lockfile(out_path, &hdr) {
        emit_cli_error(json_out, &e);
        return 1;
    }
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "spec": spec.name,
                "out_path": out_path,
                "bytes": hdr.len(),
                "obligations": obligation_count,
                "bitwuzla_ms": solver_ms,
            }))
        );
    } else {
        println!(
            "[EMITTED] {} ({} bytes, obligations={}, bitwuzla={:.2} ms)",
            out_path,
            hdr.len(),
            obligation_count,
            solver_ms
        );
    }
    0
}

fn run_emit_host_c_cmd(args: &[String]) -> i32 {
    let (json_out, out_path, spec, sched, rep) = match prepare_emit_host(
        "emit-host-c",
        "Usage: erminea emit-host-c <host_spec.ermn> [host_sched.ermn] <out.h> [--json]",
        args,
    ) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    report_host_text_emitted(json_out, out_path, &hdr, &spec, &sched, rep.total_solver_ms)
}

pub(crate) fn generate_host_wasm_loader_mjs(stem: &str, wasm_file: &str, exports: &[String]) -> String {
    let fn_name = format!("load{}Wasm", to_pascal_ident(stem));
    let mut bindings = String::new();
    for ex in exports {
        bindings.push_str(&format!("    {ex}: exports.{ex},\n"));
    }
    format!(
        r#"// Auto-generated by `erminea emit-host-wasm` for `{stem}`.
// Zero-dependency ES Module loader for browser, Node.js, Bun, and Deno.

export const MODULE_NAME = {stem:?};
export const WASM_EXPORTS = {exports:?};

async function loadDefaultBytes() {{
  const wasmUrl = new URL("./{wasm_file}", import.meta.url);
  if (wasmUrl.protocol === "file:") {{
    const {{ readFile }} = await import("node:fs/promises");
    return readFile(wasmUrl);
  }}
  const resp = await fetch(wasmUrl);
  if (!resp.ok) {{
    throw new Error(`Failed to fetch ${{wasmUrl}}: HTTP ${{resp.status}}`);
  }}
  return resp.arrayBuffer();
}}

export async function {fn_name}(wasmBytesOrBuffer = null) {{
  const bytes = wasmBytesOrBuffer ?? (await loadDefaultBytes());
  const result = await WebAssembly.instantiate(bytes, {{}});
  const instance = result.instance ?? result;
  const exports = instance.exports;
  return {{
    instance,
    exports,
    memory: exports.memory,
{bindings}  }};
}}

export default {fn_name};
"#
    )
}

pub(crate) fn emit_host_wasm_artifacts(
    spec: &HostSpecModule,
    sched: &HostScheduleDef,
    out_wasm_path: &str,
) -> Result<(usize, String, Vec<String>), String> {
    let (c_src, exports) = host_proto_c::emit_host_wasm_c_source(spec, sched)
        .map_err(|e| format!("Wasm C codegen failed: {e}"))?;

    let out_path = Path::new(out_wasm_path);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory `{parent:?}`: {e}"))?;
        }
    }

    let tmp_c = TempFileGuard(env::temp_dir().join(format!(
        "erminea_host_wasm_{}_{}_{}.c",
        spec.name,
        std::process::id(),
        next_tmp_seq()
    )));
    fs::write(&tmp_c.0, &c_src)
        .map_err(|e| format!("failed to write temp C source: {e}"))?;

    let clang_bin = probe_mlir_toolchain()
        .0
        .map(|tc| tc.clang)
        .unwrap_or_else(|| std::path::PathBuf::from("clang"));

    let tmp_wasm = TempFileGuard(out_path.with_file_name(format!(
        ".{}.tmp.{}.{}",
        out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("module.wasm"),
        std::process::id(),
        next_tmp_seq()
    )));
    let out = Command::new(&clang_bin)
        .args([
            "--target=wasm32-unknown-unknown",
            "-O3",
            "-msimd128",
            "-nostdlib",
            "-Wl,--no-entry",
            "-o",
        ])
        .arg(&tmp_wasm.0)
        .arg(&tmp_c.0)
        .output()
        .map_err(|e| format!("failed to invoke `{}`: {e}", clang_bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "clang wasm32 compilation failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    fs::rename(&tmp_wasm.0, out_path)
        .map_err(|e| format!("failed to move wasm output to `{out_wasm_path}`: {e}"))?;

    let wasm_bytes = fs::read(out_path).map(|b| b.len()).unwrap_or(0);
    let out_stem = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&spec.name);
    let wasm_file = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("module.wasm");
    let mjs_path = out_path.with_file_name(format!("{out_stem}_wasm.mjs"));
    let mjs_src = generate_host_wasm_loader_mjs(out_stem, wasm_file, &exports);
    let mjs_path_str = mjs_path.to_string_lossy().into_owned();
    write_lockfile(&mjs_path_str, &mjs_src)?;
    Ok((wasm_bytes, mjs_path_str, exports))
}

fn run_emit_host_wasm_cmd(args: &[String]) -> i32 {
    let (json_out, out_path_str, spec, sched, rep) = match prepare_emit_host(
        "emit-host-wasm",
        "Usage: erminea emit-host-wasm <host_spec.ermn> [host_sched.ermn] <out.wasm> [--json]",
        args,
    ) {
        Ok(t) => t,
        Err(rc) => return rc,
    };

    let (wasm_bytes, mjs_path_str, exports) =
        match emit_host_wasm_artifacts(&spec, &sched, out_path_str) {
            Ok(t) => t,
            Err(e) => {
                emit_cli_error(json_out, &e);
                return 1;
            }
        };

    let layout_lbl = host_layout_label(&spec, &sched);
    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "out_path": out_path_str,
                "loader_path": mjs_path_str,
                "wasm_bytes": wasm_bytes,
                "exports": exports,
                "layout": layout_lbl,
                "bitwuzla_ms": rep.total_solver_ms,
            }))
        );
    } else {
        println!(
            "[EMITTED] {} ({} bytes) + {} (exports={}, layout={}, bitwuzla={:.2} ms)",
            out_path_str,
            wasm_bytes,
            mjs_path_str,
            exports.len(),
            layout_lbl,
            rep.total_solver_ms
        );
    }
    0
}

pub(crate) fn probe_spec_path(spec_path: &str) -> Result<ProbeReport, String> {
    let src = fs::read_to_string(spec_path)
        .map_err(|e| format!("failed to read `{spec_path}`: {e}"))?;
    let root = parse_sexp_single(&src).map_err(|e| format!("in `{spec_path}`: {e}"))?;
    let items = root.as_list().map_err(|e| format!("in `{spec_path}`: {e}"))?;
    let tag = items
        .first()
        .ok_or_else(|| format!("in `{spec_path}`: empty top-level form"))?
        .as_atom()
        .map_err(|e| format!("in `{spec_path}`: {e}"))?;
    match tag {
        "host_spec" => {
            let hspec = load_host_spec_from_path(Path::new(spec_path))
                .map_err(|e| format!("in `{spec_path}`: {e}"))?;
            validate_host_spec_and_schedule(&hspec, None)
                .map_err(|e| format!("in `{spec_path}`: {e}"))?;
            probe_host_spec_smt(&hspec)
        }
        "spec" => {
            let spec = parse_spec_sexp_from_path(Path::new(spec_path))
                .map_err(|e| format!("in `{spec_path}`: {e}"))?;
            probe_spec_module_smt(&spec)
        }
        other => Err(format!(
            "in `{spec_path}`: expected `(host_spec ...)` or `(spec ...)`, found `({other} ...)`"
        )),
    }
}

pub fn run_probe_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    if pos.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!("Usage: erminea probe <spec.ermn|spec.sexp> [--json]");
        return 0;
    }
    if let Some(bad) = pos.iter().find(|a| a.starts_with('-')) {
        emit_cli_error(json_out, &format!("unknown `probe` option `{bad}`"));
        return 1;
    }
    let Some(&spec_path) = pos.first() else {
        emit_cli_error(json_out, "Usage: erminea probe <spec.ermn|spec.sexp> [--json]");
        return 1;
    };
    if pos.len() > 1 {
        emit_cli_error(json_out, &format!("unexpected argument `{}` in `probe`", pos[1]));
        return 1;
    }
    match probe_spec_path(spec_path) {
        Ok(rep) => {
            if json_out {
                println!("{}", erminea_spec::json::to_json_pretty(&rep));
            } else {
                println!(
                    "[PROBE] {} ({})",
                    spec_path,
                    if rep.ok { "OK" } else { "ISSUES FOUND" }
                );
                println!("{}", erminea_spec::json::to_json_pretty(&rep));
            }
            if rep.ok { 0 } else { 1 }
        }
        Err(e) => {
            emit_cli_error(json_out, &e);
            1
        }
    }
}

pub(crate) fn fmt_files_report(
    paths: &[&str],
    check: bool,
) -> Result<(bool, erminea_spec::json::JsonValue), String> {
    let mut all_ok = true;
    let mut changed_files = Vec::new();
    let mut file_reports = Vec::new();
    for &path in paths {
        let src = fs::read_to_string(path)
            .map_err(|e| format!("failed to read `{path}`: {e}"))?;
        let formatted = fmt_ermn_source(&src).map_err(|e| format!("in `{path}`: {e}"))?;
        let changed = formatted != src;
        if check {
            if changed {
                all_ok = false;
                changed_files.push(path.to_string());
            }
        } else if changed {
            fs::write(path, &formatted).map_err(|e| format!("failed to write `{path}`: {e}"))?;
            changed_files.push(path.to_string());
        }
        file_reports.push(erminea_spec::json_val!({
            "path": path,
            "changed": changed,
        }));
    }
    Ok((
        all_ok,
        erminea_spec::json_val!({
            "ok": all_ok,
            "check": check,
            "changed_files": changed_files,
            "files": file_reports,
        }),
    ))
}

pub fn run_fmt_cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea fmt [--check] [--stdout] [--json] <file1> [file2 ...]");
        return 0;
    }
    let json_out = args.iter().any(|a| a == "--json");
    let mut check = false;
    let mut to_stdout = false;
    let mut files = Vec::new();
    for a in args {
        match a.as_str() {
            "--check" => check = true,
            "--stdout" => to_stdout = true,
            "--json" => {}
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown `fmt` option `{other}`"));
                return 1;
            }
            path => files.push(path),
        }
    }
    if check && to_stdout {
        emit_cli_error(json_out, "`--check` and `--stdout` cannot be combined");
        return 1;
    }
    if files.is_empty() {
        emit_cli_error(
            json_out,
            "Usage: erminea fmt [--check] [--stdout] [--json] <file1> [file2 ...]",
        );
        return 1;
    }
    if to_stdout && files.len() > 1 {
        emit_cli_error(json_out, "`--stdout` accepts a single input file");
        return 1;
    }

    if to_stdout {
        let path = files[0];
        let src = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                emit_cli_error(json_out, &format!("failed to read `{path}`: {e}"));
                return 1;
            }
        };
        let formatted = match fmt_ermn_source(&src) {
            Ok(s) => s,
            Err(e) => {
                emit_cli_error(json_out, &format!("in `{path}`: {e}"));
                return 1;
            }
        };
        let changed = formatted != src;
        if json_out {
            println!(
                "{}",
                erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                    "ok": true,
                    "check": false,
                    "changed_files": Vec::<String>::new(),
                    "files": [erminea_spec::json_val!({
                        "path": path,
                        "changed": changed,
                        "formatted": formatted,
                    })],
                }))
            );
        } else {
            print!("{formatted}");
        }
        return 0;
    }

    match fmt_files_report(&files, check) {
        Ok((all_ok, report)) => {
            if json_out {
                println!("{}", erminea_spec::json::to_json_pretty(&report));
            } else if check {
                if let Some(ch) = report
                    .get("changed_files")
                    .and_then(erminea_spec::json::JsonValue::as_array)
                {
                    for f in ch {
                        if let Some(s) = f.as_str() {
                            eprintln!("[FMT CHECK] needs formatting: {s}");
                        }
                    }
                }
            } else {
                let changed_n = report
                    .get("changed_files")
                    .and_then(erminea_spec::json::JsonValue::as_array)
                    .map_or(0, <[erminea_spec::json::JsonValue]>::len);
                println!("[FMT] formatted {} file(s) ({changed_n} changed)", files.len());
            }
            if all_ok { 0 } else { 1 }
        }
        Err(e) => {
            emit_cli_error(json_out, &e);
            1
        }
    }
}

type ParsedSpecSchedFlags = (String, String, Option<u32>, Option<Vec<String>>);

fn parse_spec_sched_flags(
    cmd: &str,
    args: &[String],
    allow_iters: bool,
) -> Result<ParsedSpecSchedFlags, String> {
    let mut pos: Vec<&str> = Vec::new();
    let mut locked_assumed: Option<Vec<String>> = None;
    let mut saw_forbid = false;
    let mut saw_lock = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                i += 1;
            }
            "--forbid-assumed" | "--lock-assumed" => {
                let (lock, next_i) =
                    parse_assumed_lock_flag(args, i, &mut saw_forbid, &mut saw_lock)?;
                locked_assumed = Some(lock);
                i = next_i;
            }
            tok if tok.starts_with('-') => {
                return Err(format!("unknown `{cmd}` option `{tok}`"));
            }
            tok => {
                pos.push(tok);
                i += 1;
            }
        }
    }
    let max_pos = if allow_iters { 3 } else { 2 };
    if pos.len() < 2 || pos.len() > max_pos {
        return Err(if allow_iters {
            "Usage: erminea judge <spec.sexp> <sched.sexp> [iterations] [--json] [--forbid-assumed | --lock-assumed a,b]".to_string()
        } else {
            "Usage: erminea prove <spec.sexp> <sched.sexp> [--json] [--forbid-assumed | --lock-assumed a,b]".to_string()
        });
    }
    let iters = if allow_iters && pos.len() == 3 {
        let n = pos[2]
            .parse::<u32>()
            .map_err(|_| format!("invalid iteration count `{}` in `{cmd}`", pos[2]))?;
        if n == 0 {
            return Err("iteration count must be >= 1".to_string());
        }
        Some(n)
    } else {
        None
    };
    Ok((pos[0].to_string(), pos[1].to_string(), iters, locked_assumed))
}

fn run_prove_cmd(args: &[String]) -> i32 {
    let json_out = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea prove <spec.sexp> <sched.sexp> [--json] [--forbid-assumed | --lock-assumed a,b]");
        return 0;
    }
    let (sp, sc, _, locked) = match parse_spec_sched_flags("prove", args, false) {
        Ok(v) => v,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };
    run_prove_files(&sp, &sc, json_out, locked.as_deref())
}

fn run_judge_cmd(args: &[String]) -> i32 {
    let json_out = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea judge <spec.sexp> <sched.sexp> [iterations] [--json] [--forbid-assumed | --lock-assumed a,b]");
        return 0;
    }
    let (sp, sc, iters, locked) = match parse_spec_sched_flags("judge", args, true) {
        Ok(v) => v,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };
    run_judge_files(&sp, &sc, json_out, iters, locked.as_deref())
}

fn run_prove_files(
    spec_path: &str,
    sched_path: &str,
    json_out: bool,
    locked_assumed: Option<&[String]>,
) -> i32 {
    let (spec, sched) = match load_spec_and_sched(spec_path, sched_path) {
        Ok(v) => v,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };

    let (proto_ok, proto_reports) = verify_spec_protocols(&spec);
    let action_report = prove_spec_actions_smt_with_lock(&spec, locked_assumed);
    let mut all_ok = proto_ok && action_report.all_proved;
    let mut kernel_reports = Vec::new();

    for k_sched in &sched.kernel_schedules {
        let Some(k_spec) = spec.find_kernel(&k_sched.kernel_name) else {
            emit_cli_error(
                json_out,
                &format!(
                    "kernel `{}` referenced by schedule `{}` not found in spec `{}`",
                    k_sched.kernel_name, sched.name, spec.name
                ),
            );
            return 1;
        };
        let Some(tbl) = spec.find_table(&k_spec.table) else {
            emit_cli_error(
                json_out,
                &format!("table `{}` not found in spec `{}`", k_spec.table, spec.name),
            );
            return 1;
        };

        let smt = prove_kernel_schedule_smt(tbl, k_spec, k_sched);
        if !smt.all_proved {
            all_ok = false;
        }
        kernel_reports.push(erminea_spec::json_val!({
            "kernel": k_spec.name,
            "table": tbl.name,
            "target": k_sched.target,
            "tile_steps": k_sched.tile_steps,
            "contract_fma": k_sched.contract_fma,
            "smt_proof": smt,
        }));
    }

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "all_passed": all_ok,
            "spec": spec.name,
            "schedule": sched.name,
            "protocols": proto_reports,
            "discrete_actions": action_report,
            "kernels": kernel_reports,
        }))
    );
    if all_ok { 0 } else { 1 }
}

fn eval_equiv_json(
    kernel: &erminea_spec::KernelSpec,
    plan: &erminea_ir::CompiledKernelPlan,
    init_cols: &std::collections::HashMap<String, erminea_spec::ColBuffer>,
    spec_cols: &std::collections::HashMap<String, erminea_spec::ColBuffer>,
    spec_outs: &[f32],
    hw_outs: &[f32],
    hw_col_words: &[Vec<u32>],
    out_finite: bool,
    has_reduce: bool,
) -> (bool, erminea_spec::json::JsonValue) {
    let max_reduce_err = if has_reduce {
        max_slice_abs_diff(spec_outs, hw_outs)
    } else {
        0.0
    };
    let mut col_err_map = BTreeMap::new();
    for (idx, hc) in plan.hot_columns.iter().enumerate() {
        let mut after_col = init_cols[&hc.name].clone();
        after_col.update_from_raw_u32_words(&hw_col_words[idx]);
        col_err_map.insert(hc.name.clone(), spec_cols[&hc.name].max_abs_diff(&after_col));
    }
    let (equiv_ok, red_budget, col_budget, _) = check_kernel_columns_and_reduce_equivalence(
        kernel,
        &plan.hot_columns,
        plan.capacity,
        plan.tile_steps,
        spec_outs,
        hw_outs,
        max_reduce_err,
        spec_cols,
        hw_col_words,
        out_finite,
    );
    let json = erminea_spec::json_val!({
        "passed": equiv_ok,
        "steps_compared": plan.tile_steps,
        "spec_step0_out": spec_outs.first().copied(),
        "hw_step0_out": hw_outs.first().copied(),
        "spec_last_step_out": spec_outs.last().copied(),
        "hw_last_step_out": hw_outs.last().copied(),
        "max_reduce_step_abs_err": max_reduce_err,
        "reduce_err_budget": red_budget,
        "column_max_abs_err": col_err_map,
        "column_err_budget": col_budget,
    });
    (equiv_ok, json)
}

fn run_judge_files(
    spec_path: &str,
    sched_path: &str,
    json_out: bool,
    iters_override: Option<u32>,
    locked_assumed: Option<&[String]>,
) -> i32 {
    let (spec, sched) = match load_spec_and_sched(spec_path, sched_path) {
        Ok(v) => v,
        Err(e) => {
            emit_cli_error(json_out, &e);
            return 1;
        }
    };

    let (proto_ok, proto_reports) = verify_spec_protocols(&spec);
    if !proto_ok {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "all_passed": false,
                "status": "rejected_by_protocol_model_checker",
                "spec": spec.name,
                "schedule": sched.name,
                "protocols": proto_reports,
            }))
        );
        return 1;
    }

    let action_report = prove_spec_actions_smt_with_lock(&spec, locked_assumed);
    if !action_report.all_proved {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "all_passed": false,
                "status": "rejected_by_action_smt_prover",
                "spec": spec.name,
                "schedule": sched.name,
                "protocols": proto_reports,
                "discrete_actions": action_report,
            }))
        );
        return 1;
    }

    if sched.kernel_schedules.is_empty() {
        emit_cli_error(
            json_out,
            &format!("schedule `{}` defines no `(kernel_schedule ...)`", sched.name),
        );
        return 1;
    }

    let (Some(tc), _) = probe_mlir_toolchain() else {
        emit_cli_error(
            json_out,
            "MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.",
        );
        return 1;
    };

    let pid = std::process::id();
    let mut all_ok = true;
    let mut kernel_reports = Vec::with_capacity(sched.kernel_schedules.len());
    let mut first_kernel_obj: Option<erminea_spec::json::JsonValue> = None;
    let mut first_fail_status: Option<&str> = None;

    for k_sched in &sched.kernel_schedules {
        let Some(kernel) = spec.find_kernel(&k_sched.kernel_name) else {
            emit_cli_error(
                json_out,
                &format!("kernel `{}` not found in spec `{}`", k_sched.kernel_name, spec.name),
            );
            return 1;
        };
        let Some(table) = spec.find_table(&kernel.table) else {
            emit_cli_error(
                json_out,
                &format!("table `{}` not found in spec `{}`", kernel.table, spec.name),
            );
            return 1;
        };

        let smt_report = prove_kernel_schedule_smt(table, kernel, k_sched);
        if !smt_report.all_proved {
            all_ok = false;
            let k_json = erminea_spec::json_val!({
                "all_passed": false,
                "status": "rejected_by_bitwuzla_smt",
                "spec": spec.name,
                "schedule": sched.name,
                "kernel": kernel.name,
                "protocols": proto_reports,
                "discrete_actions": action_report,
                "smt_proof": smt_report,
            });
            if first_kernel_obj.is_none() {
                first_fail_status.get_or_insert("rejected_by_bitwuzla_smt");
                first_kernel_obj = Some(k_json.clone());
            } else {
                first_fail_status.get_or_insert("rejected_by_bitwuzla_smt");
            }
            kernel_reports.push(k_json);
            continue;
        }

        let plan = match compile_kernel_plan(&spec, &sched, Some(&k_sched.kernel_name)) {
            Ok(p) => p,
            Err(e) => {
                emit_cli_error(json_out, &format!("MLIR codegen failed: {e}"));
                return 1;
            }
        };

        let init_cols = synthesize_typed_columns(table);
        let mut spec_cols = init_cols.clone();
        let spec_outs = match run_spec_kernel_multi_reduce_typed(
            table,
            kernel,
            &mut spec_cols,
            None,
            plan.tile_steps,
        ) {
            Ok(o) => o,
            Err(e) => {
                emit_cli_error(json_out, &format!("Spec interpreter error: {e}"));
                return 1;
            }
        };

        let mut hw_col_words: Vec<Vec<u32>> = Vec::with_capacity(plan.hot_columns.len());
        for hc in &plan.hot_columns {
            let Some(v) = init_cols.get(&hc.name) else {
                emit_cli_error(json_out, &format!("missing initial column `{}`", hc.name));
                return 1;
            };
            hw_col_words.push(v.to_raw_u32_words());
        }

        let k_json = match plan.target {
            ExecutionTarget::Cpu { ref features } => {
                let iters: u32 = iters_override.unwrap_or(50_000);
                let so_path = env::temp_dir().join(format!(
                    "erminea_judge_{}_{pid}_{}.so",
                    plan.entry_symbol,
                    next_tmp_seq()
                ));
                if let Err(e) = tc.compile_cpu_shared_lib(&plan.mlir_source, &so_path) {
                    emit_cli_error(json_out, &e);
                    return 1;
                }

                let mut hw_outs = vec![0.0f32; plan.output_buffer_len];
                let res = {
                    let mut col_slices: Vec<&mut [u32]> =
                        hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                    run_dynamic_cpu_words_kernel_so(
                        &so_path,
                        &plan.entry_symbol,
                        &mut col_slices,
                        &mut hw_outs,
                        iters,
                    )
                };
                let _ = fs::remove_file(&so_path);

                let cpu_perf = match res {
                    Ok(m) => m,
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                };

                let out_finite = hw_outs.iter().all(|v| v.is_finite());
                let (equiv_ok, equiv_json) = eval_equiv_json(
                    kernel,
                    &plan,
                    &init_cols,
                    &spec_cols,
                    &spec_outs,
                    &hw_outs,
                    &hw_col_words,
                    out_finite,
                    !plan.all_reduce_ops().is_empty(),
                );
                if !equiv_ok {
                    all_ok = false;
                    first_fail_status.get_or_insert("silicon_divergence");
                }
                let ceiling = cpu_cache_aware_ceiling(plan.working_set_bytes);
                let roofline = diagnose_roofline(
                    &ceiling,
                    plan.flops_per_call * (iters as u64),
                    plan.bytes_per_call * (iters as u64),
                    cpu_perf.total_wall_ns,
                );
                let per_step_ns = cpu_perf.per_iter_ns / (plan.tile_steps as f64);
                erminea_spec::json_val!({
                    "all_passed": equiv_ok,
                    "status": if equiv_ok { "verified_on_silicon" } else { "silicon_divergence" },
                    "spec": plan.spec_name,
                    "schedule": plan.schedule_name,
                    "kernel": plan.kernel_name,
                    "reduce_op": plan.reduce_op.map(|r| r.as_str()),
                    "target": {
                        "backend": "cpu_llvm_dlopen",
                        "features": features,
                        "simd_lanes": plan.simd_lanes,
                        "tile_steps": plan.tile_steps,
                        "capacity": plan.capacity,
                        "working_set_bytes": plan.working_set_bytes,
                        "flops_per_tiled_call": plan.flops_per_call,
                    },
                    "smt_proof": smt_report,
                    "equivalence_vs_spec": equiv_json,
                    "perf": {
                        "per_tiled_call_ns": cpu_perf.per_iter_ns,
                        "per_single_step_ns": per_step_ns,
                        "pmu": cpu_perf,
                    },
                    "roofline": roofline,
                })
            }
            ExecutionTarget::Gpu { ref triple } => {
                let iters: u32 = iters_override.unwrap_or(2_000);
                let spv_path = env::temp_dir().join(format!(
                    "erminea_judge_{}_{pid}_{}.spv",
                    plan.entry_symbol,
                    next_tmp_seq()
                ));
                let spv_words = match tc.compile_gpu_spirv(&plan.mlir_source, &spv_path) {
                    Ok(w) => w,
                    Err(e) => {
                        emit_cli_error(json_out, &e);
                        return 1;
                    }
                };
                let _ = fs::remove_file(&spv_path);

                let runner = match VulkanComputeRunner::new() {
                    Ok(r) => r,
                    Err(e) => {
                        emit_cli_error(json_out, &format!("Vulkan initialization failed: {e}"));
                        return 1;
                    }
                };

                let all_red_ops = plan.all_reduce_ops();
                let mut gpu_raw_out_words = init_gpu_output_words(
                    plan.output_buffer_len,
                    plan.output_elems_per_step,
                    plan.tile_steps,
                    &all_red_ops,
                    plan.reduce_op,
                );
                let workgroups_x = plan.gpu_num_workgroups as u32;

                let gpu_perf = {
                    let mut bindings: Vec<&mut [u32]> = Vec::with_capacity(hw_col_words.len() + 1);
                    for col_v in &mut hw_col_words {
                        bindings.push(col_v.as_mut_slice());
                    }
                    bindings.push(gpu_raw_out_words.as_mut_slice());
                    match runner.run_word_storage_kernel_ext(
                        &spv_words,
                        &plan.entry_symbol,
                        workgroups_x,
                        &mut bindings,
                        iters,
                        plan.device_local_vram,
                    ) {
                        Ok(m) => m,
                        Err(e) => {
                            emit_cli_error(
                                json_out,
                                &format!("Vulkan compute execution failed: {e}"),
                            );
                            return 1;
                        }
                    }
                };

                let gpu_raw_out: Vec<f32> = gpu_raw_out_words
                    .iter()
                    .map(|&w| f32::from_bits(w))
                    .collect();

                let hw_outs = fold_gpu_output_words(
                    &gpu_raw_out,
                    plan.output_elems_per_step,
                    plan.tile_steps,
                    &all_red_ops,
                    plan.reduce_op,
                );
                let out_finite = gpu_raw_out.iter().all(|v| v.is_finite());
                let (equiv_ok, equiv_json) = eval_equiv_json(
                    kernel,
                    &plan,
                    &init_cols,
                    &spec_cols,
                    &spec_outs,
                    &hw_outs,
                    &hw_col_words,
                    out_finite,
                    !all_red_ops.is_empty(),
                );
                if !equiv_ok {
                    all_ok = false;
                    first_fail_status.get_or_insert("silicon_divergence");
                }

                let measured_ns = gpu_perf
                    .total_gpu_ns
                    .unwrap_or(gpu_perf.total_host_wall_ns);
                let ceiling = gpu_device_ceiling(runner.device_name(), !gpu_perf.vram_device_local);
                let roofline = diagnose_roofline(
                    &ceiling,
                    plan.flops_per_call * (iters as u64),
                    plan.bytes_per_call * (iters as u64),
                    measured_ns,
                );
                let per_step_gpu_ns = gpu_perf
                    .per_iter_gpu_ns
                    .map(|ns| ns / (plan.tile_steps as f64));
                let per_step_e2e_dma_ns = gpu_perf
                    .single_e2e_with_dma_gpu_ns
                    .map(|ns| ns / (plan.tile_steps as f64));

                erminea_spec::json_val!({
                    "all_passed": equiv_ok,
                    "status": if equiv_ok { "verified_on_silicon" } else { "silicon_divergence" },
                    "spec": plan.spec_name,
                    "schedule": plan.schedule_name,
                    "kernel": plan.kernel_name,
                    "reduce_op": plan.reduce_op.map(|r| r.as_str()),
                    "target": {
                        "backend": "gpu_vulkan_spirv",
                        "triple": triple,
                        "device_name": runner.device_name(),
                        "workgroup_size": plan.gpu_workgroup_size,
                        "workgroups_x": workgroups_x,
                        "stage_workgroup_shared": plan.stage_workgroup_shared,
                        "gpu_tree_reduce": plan.gpu_tree_reduce,
                        "vram_device_local": gpu_perf.vram_device_local,
                        "output_buffer_floats": plan.output_buffer_len,
                        "tile_steps": plan.tile_steps,
                        "capacity": plan.capacity,
                        "spirv_bytes": spv_words.len() * 4,
                        "flops_per_tiled_call": plan.flops_per_call,
                    },
                    "smt_proof": smt_report,
                    "equivalence_vs_spec": equiv_json,
                    "vulkan_perf": {
                        "per_tiled_dispatch_gpu_ns": gpu_perf.per_iter_gpu_ns,
                        "per_single_step_gpu_ns": per_step_gpu_ns,
                        "per_single_step_e2e_dma_ns": per_step_e2e_dma_ns,
                        "metrics": gpu_perf,
                    },
                    "roofline": roofline,
                })
            }
        };
        if first_kernel_obj.is_none() {
            first_kernel_obj = Some(k_json.clone());
        }
        kernel_reports.push(k_json);
    }

    let first = first_kernel_obj.unwrap();
    let mut top = match first {
        erminea_spec::json::JsonValue::Object(entries) => entries,
        _ => Vec::new(),
    };
    for (k, v) in [
        ("all_passed", erminea_spec::json::JsonValue::Bool(all_ok)),
        (
            "status",
            erminea_spec::json::JsonValue::Str(if all_ok {
                "verified_on_silicon".to_string()
            } else {
                first_fail_status
                    .unwrap_or("verified_on_silicon")
                    .to_string()
            }),
        ),
        (
            "protocols",
            erminea_spec::json::ToJson::to_json(&proto_reports),
        ),
        (
            "discrete_actions",
            erminea_spec::json::ToJson::to_json(&action_report),
        ),
        (
            "kernels",
            erminea_spec::json::ToJson::to_json(&kernel_reports),
        ),
    ] {
        if let Some((_, slot)) = top.iter_mut().find(|(ek, _)| ek == k) {
            *slot = v;
        } else {
            top.push((k.to_string(), v));
        }
    }
    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json::JsonValue::Object(top))
    );
    if all_ok { 0 } else { 1 }
}

pub use erminea_judge::max_slice_abs_diff;

pub(crate) fn doctor_report_json() -> (bool, erminea_spec::json::JsonValue) {
    let (mlir_tc, mlir_status) = probe_mlir_toolchain();
    let smt_status = probe_smt_solvers();
    let vulkan_status = probe_vulkan_device();
    let ready = mlir_tc.is_some() && smt_status.bitwuzla_path.is_some() && vulkan_status.available;
    let report = erminea_spec::json_val!({
        "ready": ready,
        "smt": smt_status,
        "mlir": mlir_status,
        "vulkan": vulkan_status,
        "bootstrap_hint": if ready {
            erminea_spec::json::JsonValue::Null
        } else {
            erminea_spec::json::JsonValue::Str("Run `bash scripts/setup-toolchain.sh` to install missing Bitwuzla, MLIR, or Vulkan packages.".to_string())
        }
    });
    (ready, report)
}

fn run_doctor_cmd(args: &[String]) -> i32 {
    let json_out = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("Usage: erminea doctor [--json]");
        return 0;
    }
    for a in args {
        if a != "--json" {
            emit_cli_error(json_out, &format!("unknown `doctor` argument `{a}`"));
            return 1;
        }
    }
    let (ready, report) = doctor_report_json();
    println!("{}", erminea_spec::json::to_json_pretty(&report));
    if ready { 0 } else { 1 }
}

fn run_canon_sexp_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    if pos.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!("Usage: erminea canon-sexp <file.ermn> [--json]");
        return 0;
    }
    if let Some(bad) = pos.iter().find(|a| a.starts_with('-')) {
        emit_cli_error(json_out, &format!("unknown `canon-sexp` option `{bad}`"));
        return 1;
    }
    let Some(&path) = pos.first() else {
        emit_cli_error(json_out, "Usage: erminea canon-sexp <file.ermn> [--json]");
        return 1;
    };
    if pos.len() > 1 {
        emit_cli_error(
            json_out,
            &format!("unexpected argument `{}` in `canon-sexp`", pos[1]),
        );
        return 1;
    }
    let src = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            emit_cli_error(json_out, &format!("failed to read `{path}`: {e}"));
            return 1;
        }
    };
    match erminea_spec::parse_sexp_many(&src) {
        Ok(forms) => {
            if json_out {
                let canonical: Vec<String> =
                    forms.iter().map(|f| f.to_canonical_string()).collect();
                println!(
                    "{}",
                    erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                        "ok": true,
                        "path": path,
                        "canonical": canonical.join("\n"),
                        "forms": canonical,
                    }))
                );
            } else {
                for f in &forms {
                    println!("{}", f.to_canonical_string());
                }
            }
            0
        }
        Err(e) => {
            emit_cli_error(json_out, &format!("in `{path}`: {e}"));
            1
        }
    }
}

pub fn main_entry() {
    let args: Vec<String> = env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("init") => init_proj::run_init_cmd(&args[1..]),
        Some("sync") => sync_proj::run_sync_cmd(&args[1..]),
        Some("check") => run_check_cmd(&args[1..]),
        Some("probe") => run_probe_cmd(&args[1..]),
        Some("fmt") => run_fmt_cmd(&args[1..]),
        Some("mcp") => mcp::run_mcp_cmd(&args[1..]),
        Some("emit-bundle") => bundle::run_emit_bundle_cmd(&args[1..]),
        Some("autotune") => run_autotune_cmd(&args[1..]),
        Some("emit-mlir") => run_emit_mlir_cmd(&args[1..]),
        Some("prove-actions") => run_prove_actions_cmd(&args[1..]),
        Some("prove-host") => run_prove_host_cmd(&args[1..]),
        Some("emit-actions-c") => run_emit_actions_c_cmd(&args[1..]),
        Some("emit-host-c") => run_emit_host_c_cmd(&args[1..]),
        Some("emit-ctrl-c") => run_emit_ctrl_c_cmd(&args[1..]),
        Some("emit-lens-c") => run_emit_lens_c_cmd(&args[1..]),
        Some("emit-model-c") => run_emit_model_c_cmd(&args[1..]),
        Some("emit-host-wasm") => run_emit_host_wasm_cmd(&args[1..]),
        Some("autotune-host") => host_autotune::run_autotune_host_cmd(&args[1..]),
        Some("canon-sexp") => run_canon_sexp_cmd(&args[1..]),
        Some("prove") => run_prove_cmd(&args[1..]),
        Some("judge") => run_judge_cmd(&args[1..]),
        Some("doctor") => run_doctor_cmd(&args[1..]),
        None | Some("-h" | "--help" | "help") => {
            print_usage();
            0
        }
        Some("-V" | "--version") => {
            println!("erminea {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some(other) => {
            eprintln!("error: unknown subcommand `{other}`\n");
            print_usage();
            1
        }
    };
    std::process::exit(code);
}
