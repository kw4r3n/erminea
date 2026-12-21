pub use erminea_ir::{action_codegen, host_proc_c, host_proto_c, host_rust};
mod bundle;
pub mod init_proj;
pub mod mcp;
pub use mcp::handle_mcp_stream;

use erminea_ir::{
    compile_kernel_plan, emit_cpu_simd_step_mlir, emit_gpu_spirv_step_mlir,
    parse_schedule_sexp_from_path, probe_mlir_toolchain, ExecutionTarget, ScheduleModule,
};
use erminea_judge::host_autotune;
use erminea_judge::probe::{probe_host_spec_smt, probe_spec_module_smt, ProbeReport};
use erminea_judge::{
    autotune_spec, build_smtlib2_f32_equiv_query, check_kernel_columns_and_reduce_equivalence,
    cpu_cache_aware_ceiling, diagnose_roofline, gpu_device_ceiling, probe_smt_solvers,
    probe_vulkan_device, prove_host_protocol_smt, prove_kernel_schedule_smt, prove_spec_actions_smt,
    prove_spec_actions_smt_with_lock, run_cpu_step_so, run_dynamic_cpu_words_kernel_so,
    run_smtlib2_query, sweep_capacities_spec, verify_slice_kernel_differential,
    AutotuneTargetFilter, EquivalencePolicy, HardwareCeiling, HostProofReport, JudgeReport,
    SmtProofOutcome, VulkanComputeRunner,
};
use erminea_spec::fmt::fmt_ermn_source;
use erminea_spec::host_proto::{
    load_host_schedule_from_path, load_host_spec_from_path, validate_host_spec_and_schedule,
    HostScheduleDef, HostSpecModule,
};
use erminea_spec::{
    check_protocol, parse_sexp_single, parse_spec_sexp_from_path, run_spec_kernel_typed,
    synthesize_typed_columns, AsyncGpuConvolverSpec, SpecModule,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

const VOICES: usize = 256;
const SIMD_CHUNKS: usize = 16;
const SIMD_LANES: usize = 16;
const GPU_WORKGROUP: usize = 64;

const STEP_FLOPS: u64 = (VOICES as u64) * 4;
const STEP_BYTES: u64 = (VOICES as u64) * 24;

fn print_usage() {
    eprintln!(
        "erminea 0.1.0 - Spec-to-Roofline Equivalence, MLIR Compiler & Hardware Autotuner\n\
         \n\
         Usage (Spec-Driven Compiler, Verifier & Autotuner):\n\
         \x20 erminea init           <dir> [--name <mod>] [--force] [--json]   Scaffold a new .ermn + C11 project\n\
         \x20 erminea probe          <spec.ermn|spec.sexp> [--json]            Detect vacuity, under-constraints & determinism\n\
         \x20 erminea fmt            [--check] [--stdout] [--json] <files...>  Lossless formatter with canonical AST check\n\
         \x20 erminea canon-sexp     <file.ermn> [--json]                      Lower `{{ ... }}` blocks to canonical S-expressions\n\
         \x20 erminea prove-actions  <spec.ermn> [--lock-assumed a,b | --forbid-assumed]\n\
         \x20 erminea prove-host     <host.spec.ermn> [host.sched.ermn] [--json]\n\
         \x20 erminea emit-host-c    <host.spec.ermn> [host.sched.ermn] <out.h> [--json]\n\
         \x20 erminea emit-host-rust <host.spec.ermn> [host.sched.ermn] <out.rs> [--json]\n\
         \x20 erminea emit-host-wasm <host.spec.ermn> [host.sched.ermn] <out.wasm> [--json]\n\
         \x20 erminea autotune-host  <host.spec.ermn> [--out best.sched.ermn] [--trials N]\n\
         \x20 erminea emit-bundle    <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...]\n\
         \x20 erminea autotune       <spec.sexp> [--target all|cpu|gpu] [--capacity N] [--sweep-capacities N1,N2,...]\n\
         \x20                                    [--out best.sched.sexp] [--out-cpu c.sexp] [--out-gpu g.sexp]\n\
         \x20 erminea emit-mlir      <spec.sexp> <sched.sexp>                  Parse Spec + Schedule ASTs and emit MLIR\n\
         \x20 erminea prove          <spec.sexp> <sched.sexp>                  BFS protocol check + Bitwuzla QF_BVFP proofs\n\
         \x20 erminea judge          <spec.sexp> <sched.sexp> [N]              Prove -> MLIR -> CPU(.so)/GPU(.spv) + Roofline\n\
         \x20 erminea mcp                                                      Start JSON-RPC 2.0 MCP server on stdio\n\
         \n\
         Usage (Toolchain & Hardware Self-Tests):\n\
         \x20 erminea doctor                                                   Probe Bitwuzla/Z3, MLIR/clang, and Vulkan GPU\n\
         \x20 erminea prove-smt                                                Run standalone Bitwuzla QF_BVFP smoke test\n\
         \x20 erminea compile-cpu    [out.so]                                  Compile baseline CPU SIMD MLIR -> native .so\n\
         \x20 erminea compile-gpu    [out.spv]                                 Compile baseline GPU MLIR -> Vulkan SPIR-V\n\
         \x20 erminea run-cpu        [iters]                                   Run baseline CPU .so + Linux perf PMU\n\
         \x20 erminea run-gpu        [iters]                                   Run baseline GPU .spv + VkTimestamp\n\
         \x20 erminea judge-all      [iters]                                   Run baseline 3-way silicon equivalence check\n\
         \x20 erminea demo                                                     Run baseline protocol + differential demo"
    );
}

pub(crate) fn write_lockfile(path_str: &str, content: &str) -> Result<String, String> {
    let p = Path::new(path_str);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory `{parent:?}`: {e}"))?;
        }
    }
    fs::write(p, content).map_err(|e| format!("failed to write `{path_str}`: {e}"))?;
    Ok(path_str.to_string())
}

fn run_autotune_cmd(args: &[String]) -> i32 {
    let Some(spec_path) = args.first().map(String::as_str) else {
        eprintln!(
            "Usage: erminea autotune <spec.sexp> [--target all|cpu|gpu] [--capacity N] [--sweep-capacities N1,N2,...] [--out best.sched.sexp]"
        );
        return 1;
    };

    let mut filter = AutotuneTargetFilter::All;
    let mut cap_override: Option<usize> = None;
    let mut sweep_caps: Option<Vec<usize>> = None;
    let mut out_best: Option<&str> = None;
    let mut out_cpu: Option<&str> = None;
    let mut out_gpu: Option<&str> = None;

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--target" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("`--target` requires `all`, `cpu`, or `gpu`");
                    return 1;
                };
                match AutotuneTargetFilter::parse(val) {
                    Ok(f) => filter = f,
                    Err(e) => {
                        eprintln!("{e}");
                        return 1;
                    }
                }
                idx += 2;
            }
            "--capacity" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("`--capacity` requires an integer");
                    return 1;
                };
                match val.parse::<usize>() {
                    Ok(n) if n > 0 => cap_override = Some(n),
                    _ => {
                        eprintln!("invalid `--capacity {val}`");
                        return 1;
                    }
                }
                idx += 2;
            }
            "--sweep-capacities" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("`--sweep-capacities` requires comma-separated integers (e.g. 64,256,1024,4096,16384,65536)");
                    return 1;
                };
                let parsed: Result<Vec<usize>, _> = val
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect();
                match parsed {
                    Ok(list) if !list.is_empty() && list.iter().all(|&n| n > 0) => {
                        sweep_caps = Some(list);
                    }
                    _ => {
                        eprintln!("invalid `--sweep-capacities {val}`");
                        return 1;
                    }
                }
                idx += 2;
            }
            "--out" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("`--out` requires a file path");
                    return 1;
                };
                out_best = Some(val.as_str());
                idx += 2;
            }
            "--out-cpu" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("`--out-cpu` requires a file path");
                    return 1;
                };
                out_cpu = Some(val.as_str());
                idx += 2;
            }
            "--out-gpu" => {
                let Some(val) = args.get(idx + 1) else {
                    eprintln!("`--out-gpu` requires a file path");
                    return 1;
                };
                out_gpu = Some(val.as_str());
                idx += 2;
            }
            other => {
                eprintln!("unknown autotune argument `{other}`");
                return 1;
            }
        }
    }

    let mut spec = match parse_spec_sexp_from_path(std::path::Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("in `{spec_path}`: {e}");
            return 1;
        }
    };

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
                eprintln!("capacity sweep failed: {e}");
                return 1;
            }
        }
    }

    if let Some(new_cap) = cap_override {
        if let Some(tbl) = spec.tables.first_mut() {
            tbl.capacity = new_cap;
        }
    }

    let (report, _, _) = match autotune_spec(&spec, filter) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("autotune failed: {e}");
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
                    eprintln!("{e}");
                    return 1;
                }
            }
        }
    }
    if let (Some(p), Some(w)) = (out_cpu, report.best_cpu.as_ref()) {
        match write_lockfile(p, &w.sched_sexp) {
            Ok(saved) => written_files.push(saved),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }
    if let (Some(p), Some(w)) = (out_gpu, report.best_gpu.as_ref()) {
        match write_lockfile(p, &w.sched_sexp) {
            Ok(saved) => written_files.push(saved),
            Err(e) => {
                eprintln!("{e}");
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

fn load_spec_and_sched(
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

pub(crate) fn verify_spec_protocols(spec: &SpecModule) -> (bool, Vec<erminea_spec::json::JsonValue>) {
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

fn run_emit_mlir_cmd(arg1: Option<&str>, arg2: Option<&str>) -> i32 {
    if let (Some(spec_path), Some(sched_path)) = (arg1, arg2) {
        let (spec, sched) = match load_spec_and_sched(spec_path, sched_path) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };
        match compile_kernel_plan(&spec, &sched, None) {
            Ok(plan) => {
                print!("{}", plan.mlir_source);
                0
            }
            Err(e) => {
                eprintln!("MLIR compilation plan failed: {e}");
                1
            }
        }
    } else if arg1 == Some("gpu") {
        print!(
            "{}",
            emit_gpu_spirv_step_mlir("poly_synth_step_spirv", VOICES, GPU_WORKGROUP)
        );
        0
    } else {
        print!(
            "{}",
            emit_cpu_simd_step_mlir("poly_synth_step_avx512", SIMD_CHUNKS, SIMD_LANES)
        );
        0
    }
}


fn run_prove_actions_cmd(args: &[String]) -> i32 {
    let Some(spec_path) = args.first().map(String::as_str) else {
        eprintln!("Usage: erminea prove-actions <spec.ermn> [--lock-assumed a,b | --forbid-assumed]");
        return 1;
    };
    let mut locked_assumed: Option<Vec<String>> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--forbid-assumed" => {
                locked_assumed = Some(Vec::new());
                i += 1;
            }
            "--lock-assumed" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("`--lock-assumed` requires comma-separated action names");
                    return 1;
                };
                locked_assumed = Some(
                    val.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect(),
                );
                i += 2;
            }
            other => {
                eprintln!("unknown `prove-actions` option `{other}`");
                return 1;
            }
        }
    }

    let spec = match parse_spec_sexp_from_path(std::path::Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("in `{spec_path}`: {e}");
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

fn to_pascal_ident(snake: &str) -> String {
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
    let Some(&spec_path) = pos.first() else {
        eprintln!("Usage: erminea prove-host <host_spec.ermn> [host_sched.ermn] [--json]");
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
    let layout_lbl = if spec
        .single_owner
        .as_ref()
        .is_some_and(|so| !so.has_target_table())
        && spec.protocol.is_none()
    {
        "stateless"
    } else {
        sched.mode.label()
    };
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

fn run_emit_host_c_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    let Some((spec_p, sched_p, out_path)) = parse_emit_host_pos_args(&pos) else {
        eprintln!("Usage: erminea emit-host-c <host_spec.ermn> [host_sched.ermn] <out.h> [--json]");
        return 1;
    };
    let (spec, sched, rep) = match load_and_prove_host_for_emit(spec_p, sched_p) {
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
    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    report_host_text_emitted(json_out, out_path, &hdr, &spec, &sched, rep.total_solver_ms)
}

fn run_emit_host_rust_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    let Some((spec_p, sched_p, out_path)) = parse_emit_host_pos_args(&pos) else {
        eprintln!(
            "Usage: erminea emit-host-rust <host_spec.ermn> [host_sched.ermn] <out.rs> [--json]"
        );
        return 1;
    };
    let (spec, sched, rep) = match load_and_prove_host_for_emit(spec_p, sched_p) {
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
    let rs_src = match host_rust::emit_host_rust_module(&spec, &sched) {
        Ok(s) => s,
        Err(e) => {
            emit_cli_error(json_out, &format!("Rust codegen failed: {e}"));
            return 1;
        }
    };
    report_host_text_emitted(json_out, out_path, &rs_src, &spec, &sched, rep.total_solver_ms)
}

fn generate_host_wasm_loader_mjs(stem: &str, wasm_file: &str, exports: &[String]) -> String {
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

fn run_emit_host_wasm_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    let Some((spec_p, sched_p, out_path_str)) = parse_emit_host_pos_args(&pos) else {
        eprintln!(
            "Usage: erminea emit-host-wasm <host_spec.ermn> [host_sched.ermn] <out.wasm> [--json]"
        );
        return 1;
    };
    let (spec, sched, rep) = match load_and_prove_host_for_emit(spec_p, sched_p) {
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

    let (c_src, exports) = match host_proto_c::emit_host_wasm_c_source(&spec, &sched) {
        Ok(pair) => pair,
        Err(e) => {
            emit_cli_error(json_out, &format!("Wasm C codegen failed: {e}"));
            return 1;
        }
    };

    let out_path = Path::new(out_path_str);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                emit_cli_error(json_out, &format!("failed to create directory `{parent:?}`: {e}"));
                return 1;
            }
        }
    }

    let tmp_c = TempFileGuard(
        env::temp_dir().join(format!("erminea_host_wasm_{}_{}.c", spec.name, std::process::id())),
    );
    if let Err(e) = fs::write(&tmp_c.0, &c_src) {
        emit_cli_error(json_out, &format!("failed to write temp C source: {e}"));
        return 1;
    }

    let clang_bin = probe_mlir_toolchain()
        .0
        .map(|tc| tc.clang)
        .unwrap_or_else(|| std::path::PathBuf::from("clang"));

    let out = match Command::new(&clang_bin)
        .args([
            "--target=wasm32-unknown-unknown",
            "-O3",
            "-msimd128",
            "-nostdlib",
            "-Wl,--no-entry",
            "-o",
        ])
        .arg(out_path)
        .arg(&tmp_c.0)
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            emit_cli_error(json_out, &format!("failed to invoke `{}`: {e}", clang_bin.display()));
            return 1;
        }
    };
    if !out.status.success() {
        emit_cli_error(
            json_out,
            &format!(
                "clang wasm32 compilation failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ),
        );
        return 1;
    }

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
    if let Err(e) = write_lockfile(&mjs_path.to_string_lossy(), &mjs_src) {
        emit_cli_error(json_out, &e);
        return 1;
    }

    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": true,
                "out_path": out_path_str,
                "loader_path": mjs_path.to_string_lossy().into_owned(),
                "wasm_bytes": wasm_bytes,
                "exports": exports,
                "layout": sched.mode.label(),
                "bitwuzla_ms": rep.total_solver_ms,
            }))
        );
    } else {
        println!(
            "[EMITTED] {} ({} bytes) + {} (exports={}, layout={}, bitwuzla={:.2} ms)",
            out_path_str,
            wasm_bytes,
            mjs_path.display(),
            exports.len(),
            sched.mode.label(),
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
    let Some(&spec_path) = pos.first() else {
        eprintln!("Usage: erminea probe <spec.ermn|spec.sexp> [--json]");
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

pub fn run_fmt_cmd(args: &[String]) -> i32 {
    let mut check = false;
    let mut to_stdout = false;
    let mut json_out = false;
    let mut files = Vec::new();
    for a in args {
        match a.as_str() {
            "--check" => check = true,
            "--stdout" => to_stdout = true,
            "--json" => json_out = true,
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown `fmt` option `{other}`"));
                return 1;
            }
            path => files.push(path),
        }
    }
    if files.is_empty() {
        eprintln!("Usage: erminea fmt [--check] [--stdout] [--json] <file1> [file2 ...]");
        return 1;
    }
    if to_stdout && files.len() > 1 {
        emit_cli_error(json_out, "`--stdout` accepts a single input file");
        return 1;
    }

    let mut all_ok = true;
    let mut changed_files = Vec::new();
    let mut file_reports = Vec::new();
    for path in &files {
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
        if check {
            if changed {
                all_ok = false;
                changed_files.push((*path).to_string());
                if !json_out {
                    eprintln!("[FMT CHECK] needs formatting: {path}");
                }
            }
        } else if to_stdout {
            if json_out {
                file_reports.push(erminea_spec::json_val!({
                    "path": *path,
                    "changed": changed,
                    "formatted": formatted,
                }));
            } else {
                print!("{formatted}");
            }
            continue;
        } else if changed {
            if let Err(e) = fs::write(path, &formatted) {
                emit_cli_error(json_out, &format!("failed to write `{path}`: {e}"));
                return 1;
            }
            changed_files.push((*path).to_string());
        }
        file_reports.push(erminea_spec::json_val!({
            "path": *path,
            "changed": changed,
        }));
    }

    if json_out {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": all_ok,
                "check": check,
                "changed_files": changed_files,
                "files": file_reports,
            }))
        );
    } else if !to_stdout && !check {
        println!(
            "[FMT] formatted {} file(s) ({} changed)",
            files.len(),
            changed_files.len()
        );
    }
    if all_ok { 0 } else { 1 }
}

fn run_prove_files(spec_path: &str, sched_path: &str) -> i32 {
    let (spec, sched) = match load_spec_and_sched(spec_path, sched_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    let (proto_ok, proto_reports) = verify_spec_protocols(&spec);
    let action_report = prove_spec_actions_smt(&spec);
    let mut all_ok = proto_ok && action_report.all_proved;
    let mut kernel_reports = Vec::new();

    for k_sched in &sched.kernel_schedules {
        let Some(k_spec) = spec.find_kernel(&k_sched.kernel_name) else {
            eprintln!(
                "kernel `{}` referenced by schedule `{}` not found in spec `{}`",
                k_sched.kernel_name, sched.name, spec.name
            );
            return 1;
        };
        let Some(tbl) = spec.find_table(&k_spec.table) else {
            eprintln!("table `{}` not found in spec `{}`", k_spec.table, spec.name);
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

fn run_judge_files(spec_path: &str, sched_path: &str, iters_arg: Option<&str>) -> i32 {
    let (spec, sched) = match load_spec_and_sched(spec_path, sched_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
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

    let Some(k_sched) = sched.kernel_schedules.first() else {
        eprintln!("schedule `{}` defines no `(kernel_schedule ...)`", sched.name);
        return 1;
    };
    let Some(kernel) = spec.find_kernel(&k_sched.kernel_name) else {
        eprintln!("kernel `{}` not found in spec `{}`", k_sched.kernel_name, spec.name);
        return 1;
    };
    let Some(table) = spec.find_table(&kernel.table) else {
        eprintln!("table `{}` not found in spec `{}`", kernel.table, spec.name);
        return 1;
    };

    let smt_report = prove_kernel_schedule_smt(table, kernel, k_sched);
    if !smt_report.all_proved {
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "all_passed": false,
                "status": "rejected_by_bitwuzla_smt",
                "spec": spec.name,
                "schedule": sched.name,
                "kernel": kernel.name,
                "protocols": proto_reports,
                "smt_proof": smt_report,
            }))
        );
        return 1;
    }

    let plan = match compile_kernel_plan(&spec, &sched, Some(&k_sched.kernel_name)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("MLIR codegen failed: {e}");
            return 1;
        }
    };

    let init_cols = synthesize_typed_columns(table);
    let mut spec_cols = init_cols.clone();
    let spec_outs = match run_spec_kernel_typed(table, kernel, &mut spec_cols, plan.tile_steps) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("Spec interpreter error: {e}");
            return 1;
        }
    };

    let mut hw_col_words: Vec<Vec<u32>> = Vec::with_capacity(plan.hot_columns.len());
    for hc in &plan.hot_columns {
        let Some(v) = init_cols.get(&hc.name) else {
            eprintln!("missing initial column `{}`", hc.name);
            return 1;
        };
        hw_col_words.push(v.to_raw_u32_words());
    }

    let (Some(tc), _) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.");
        return 1;
    };

    let pid = std::process::id();

    match plan.target {
        ExecutionTarget::Cpu { ref features } => {
            let iters: u32 = iters_arg.and_then(|s| s.parse().ok()).unwrap_or(50_000);
            let so_path =
                env::temp_dir().join(format!("erminea_judge_{}_{pid}.so", plan.entry_symbol));
            if let Err(e) = tc.compile_cpu_shared_lib(&plan.mlir_source, &so_path) {
                eprintln!("{e}");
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
                    eprintln!("{e}");
                    return 1;
                }
            };

            let max_reduce_err = if plan.reduce_op.is_some() {
                max_slice_abs_diff(&spec_outs, &hw_outs)
            } else {
                0.0
            };

            let mut col_err_map = BTreeMap::new();
            for (idx, hc) in plan.hot_columns.iter().enumerate() {
                let mut after_col = init_cols[&hc.name].clone();
                after_col.update_from_raw_u32_words(&hw_col_words[idx]);
                let err = spec_cols[&hc.name].max_abs_diff(&after_col);
                col_err_map.insert(hc.name.clone(), err);
            }
            let out_finite = hw_outs.iter().all(|v| v.is_finite());
            let (equiv_ok, red_budget, col_budget, _) =
                check_kernel_columns_and_reduce_equivalence(
                    kernel,
                    &plan.hot_columns,
                    plan.capacity,
                    plan.tile_steps,
                    &spec_outs,
                    &hw_outs,
                    max_reduce_err,
                    &spec_cols,
                    &hw_col_words,
                    out_finite,
                );

            let ceiling = cpu_cache_aware_ceiling(plan.working_set_bytes);
            let roofline = diagnose_roofline(
                &ceiling,
                plan.flops_per_call * (iters as u64),
                plan.bytes_per_call * (iters as u64),
                cpu_perf.total_wall_ns,
            );
            let per_step_ns = cpu_perf.per_iter_ns / (plan.tile_steps as f64);

            println!(
                "{}",
                erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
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
                    "protocols": proto_reports,
                    "smt_proof": smt_report,
                    "equivalence_vs_spec": {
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
                    },
                    "perf": {
                        "per_tiled_call_ns": cpu_perf.per_iter_ns,
                        "per_single_step_ns": per_step_ns,
                        "pmu": cpu_perf,
                    },
                    "roofline": roofline,
                }))
            );
            if equiv_ok { 0 } else { 1 }
        }
        ExecutionTarget::Gpu { ref triple } => {
            let iters: u32 = iters_arg.and_then(|s| s.parse().ok()).unwrap_or(2_000);
            let spv_path =
                env::temp_dir().join(format!("erminea_judge_{}_{pid}.spv", plan.entry_symbol));
            let spv_words = match tc.compile_gpu_spirv(&plan.mlir_source, &spv_path) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let _ = fs::remove_file(&spv_path);

            let runner = match VulkanComputeRunner::new() {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Vulkan initialization failed: {e}");
                    return 1;
                }
            };

            let ident_bits = plan
                .reduce_op
                .map(|op| op.identity_f32().to_bits())
                .unwrap_or(0);
            let mut gpu_raw_out_words = vec![ident_bits; plan.output_buffer_len];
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
                        eprintln!("Vulkan compute execution failed: {e}");
                        return 1;
                    }
                }
            };

            let gpu_raw_out: Vec<f32> = gpu_raw_out_words
                .iter()
                .map(|&w| f32::from_bits(w))
                .collect();

            let mut hw_outs = vec![0.0f32; plan.tile_steps];
            if let Some(red_op) = plan.reduce_op {
                let stride = plan.output_elems_per_step;
                let ident = red_op.identity_f32();
                for (step, slot) in hw_outs.iter_mut().enumerate() {
                    let start = step * stride;
                    let end = start + stride;
                    *slot = gpu_raw_out[start..end]
                        .iter()
                        .copied()
                        .fold(ident, |acc, v| red_op.combine_f32(acc, v));
                }
            }

            let max_reduce_err = if plan.reduce_op.is_some() {
                max_slice_abs_diff(&spec_outs, &hw_outs)
            } else {
                0.0
            };

            let mut col_err_map = BTreeMap::new();
            for (idx, hc) in plan.hot_columns.iter().enumerate() {
                let mut after_col = init_cols[&hc.name].clone();
                after_col.update_from_raw_u32_words(&hw_col_words[idx]);
                let err = spec_cols[&hc.name].max_abs_diff(&after_col);
                col_err_map.insert(hc.name.clone(), err);
            }
            let out_finite = gpu_raw_out.iter().all(|v| v.is_finite());
            let (equiv_ok, red_budget, col_budget, _) =
                check_kernel_columns_and_reduce_equivalence(
                    kernel,
                    &plan.hot_columns,
                    plan.capacity,
                    plan.tile_steps,
                    &spec_outs,
                    &hw_outs,
                    max_reduce_err,
                    &spec_cols,
                    &hw_col_words,
                    out_finite,
                );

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

            println!(
                "{}",
                erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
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
                    "protocols": proto_reports,
                    "smt_proof": smt_report,
                    "equivalence_vs_spec": {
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
                    },
                    "vulkan_perf": {
                        "per_tiled_dispatch_gpu_ns": gpu_perf.per_iter_gpu_ns,
                        "per_single_step_gpu_ns": per_step_gpu_ns,
                        "per_single_step_e2e_dma_ns": per_step_e2e_dma_ns,
                        "metrics": gpu_perf,
                    },
                    "roofline": roofline,
                }))
            );
            if equiv_ok { 0 } else { 1 }
        }
    }
}

fn make_test_voice_buffers() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut phase = Vec::with_capacity(VOICES);
    let mut inc = Vec::with_capacity(VOICES);
    let mut env_buf = Vec::with_capacity(VOICES);
    let mut decay = Vec::with_capacity(VOICES);
    for i in 0..VOICES {
        phase.push(((i as f32) * 0.003_906_25) + 0.01);
        inc.push(0.000_5 + ((i % 17) as f32) * 0.000_05);
        env_buf.push(1.0 - ((i as f32) * 0.002));
        decay.push(0.999_2);
    }
    (phase, inc, env_buf, decay)
}

fn run_spec_voice_step(phase: &mut [f32], inc: &[f32], env_buf: &mut [f32], decay: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..phase.len() {
        acc += phase[i] * env_buf[i];
        phase[i] += inc[i];
        env_buf[i] *= decay[i];
    }
    acc
}

fn max_slice_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .fold(0.0f64, f64::max)
}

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

fn run_doctor() -> i32 {
    let (ready, report) = doctor_report_json();
    println!("{}", erminea_spec::json::to_json_pretty(&report));
    if ready { 0 } else { 1 }
}

fn run_prove_smt() -> i32 {
    let valid_query = build_smtlib2_f32_equiv_query(
        "x",
        0.0,
        1.0,
        "(fp.add RNE x x)",
        "(fp.mul RNE x (fp_from_u32 #x40000000))",
        1e-6,
    );
    let outcome = run_smtlib2_query(&valid_query);
    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&outcome)
    );
    match outcome {
        SmtProofOutcome::UnsatProved { .. } => 0,
        _ => 1,
    }
}

fn run_compile_cpu(out_arg: Option<&str>) -> i32 {
    let (Some(tc), status) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.");
        return 1;
    };
    let out_path = Path::new(out_arg.unwrap_or("/tmp/erminea_poly_synth_step.so"));
    let mlir_src = emit_cpu_simd_step_mlir("poly_synth_step_avx512", SIMD_CHUNKS, SIMD_LANES);
    match tc.compile_cpu_shared_lib(&mlir_src, out_path) {
        Ok(()) => {
            println!(
                "{}",
                erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                    "status": "compiled",
                    "output_so": out_path.to_string_lossy(),
                    "toolchain": status,
                }))
            );
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn run_compile_gpu(out_arg: Option<&str>) -> i32 {
    let (Some(tc), status) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.");
        return 1;
    };
    let out_path = Path::new(out_arg.unwrap_or("/tmp/erminea_poly_synth_step.spv"));
    let mlir_src = emit_gpu_spirv_step_mlir("poly_synth_step_spirv", VOICES, GPU_WORKGROUP);
    match tc.compile_gpu_spirv(&mlir_src, out_path) {
        Ok(words) => {
            println!(
                "{}",
                erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                    "status": "compiled",
                    "output_spv": out_path.to_string_lossy(),
                    "spirv_words": words.len(),
                    "spirv_bytes": words.len() * 4,
                    "toolchain": status,
                }))
            );
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn run_cpu_cmd(iters_arg: Option<&str>) -> i32 {
    let iters: u32 = iters_arg.and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let (Some(tc), _) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.");
        return 1;
    };

    let so_path = env::temp_dir().join(format!("erminea_run_cpu_{}.so", std::process::id()));
    let mlir_src = emit_cpu_simd_step_mlir("poly_synth_step_avx512", SIMD_CHUNKS, SIMD_LANES);
    if let Err(e) = tc.compile_cpu_shared_lib(&mlir_src, &so_path) {
        eprintln!("{e}");
        return 1;
    }

    let (mut spec_phase, inc, mut spec_env, decay) = make_test_voice_buffers();
    let mut cpu_phase = spec_phase.clone();
    let mut cpu_env = spec_env.clone();

    let spec_out = run_spec_voice_step(&mut spec_phase, &inc, &mut spec_env, &decay);
    let res = run_cpu_step_so(
        &so_path,
        "poly_synth_step_avx512",
        &mut cpu_phase,
        &inc,
        &mut cpu_env,
        &decay,
        iters,
    );
    let _ = fs::remove_file(&so_path);

    let (cpu_out, perf_metrics) = match res {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    let sum_err = ((spec_out as f64) - (cpu_out as f64)).abs();
    let phase_err = max_slice_abs_diff(&spec_phase, &cpu_phase);
    let env_err = max_slice_abs_diff(&spec_env, &cpu_env);
    let equiv_ok = sum_err <= 1e-4 && phase_err == 0.0 && env_err == 0.0;

    let cpu_hw = cpu_cache_aware_ceiling((VOICES * 4 * 4) as u64);
    let roofline = diagnose_roofline(
        &cpu_hw,
        STEP_FLOPS * (iters as u64),
        STEP_BYTES * (iters as u64),
        perf_metrics.total_wall_ns,
    );

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "target": "cpu_dlopen_so",
            "equivalence_vs_spec": {
                "passed": equiv_ok,
                "spec_out": spec_out,
                "cpu_out": cpu_out,
                "out_abs_err": sum_err,
                "phase_max_abs_err": phase_err,
                "env_max_abs_err": env_err,
            },
            "perf": perf_metrics,
            "roofline": roofline,
        }))
    );
    if equiv_ok { 0 } else { 1 }
}

fn run_gpu_cmd(iters_arg: Option<&str>) -> i32 {
    let iters: u32 = iters_arg.and_then(|s| s.parse().ok()).unwrap_or(2_000);
    let (Some(tc), _) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.");
        return 1;
    };

    let spv_path = env::temp_dir().join(format!("erminea_run_gpu_{}.spv", std::process::id()));
    let mlir_src = emit_gpu_spirv_step_mlir("poly_synth_step_spirv", VOICES, GPU_WORKGROUP);
    let spv_words = match tc.compile_gpu_spirv(&mlir_src, &spv_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let _ = fs::remove_file(&spv_path);

    let runner = match VulkanComputeRunner::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Vulkan initialization failed: {e}");
            return 1;
        }
    };

    let (mut spec_phase, mut inc, mut spec_env, mut decay) = make_test_voice_buffers();
    let mut gpu_phase = spec_phase.clone();
    let mut gpu_env = spec_env.clone();
    let mut gpu_prod = vec![0.0f32; VOICES];

    let spec_out = run_spec_voice_step(&mut spec_phase, &inc, &mut spec_env, &decay);
    let workgroups_x = (VOICES.div_ceil(GPU_WORKGROUP)) as u32;

    let mut binding_slices: [&mut [f32]; 5] = [
        gpu_phase.as_mut_slice(),
        inc.as_mut_slice(),
        gpu_env.as_mut_slice(),
        decay.as_mut_slice(),
        gpu_prod.as_mut_slice(),
    ];

    let gpu_metrics = match runner.run_f32_storage_kernel(
        &spv_words,
        "poly_synth_step_spirv",
        workgroups_x,
        &mut binding_slices,
        iters,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Vulkan compute execution failed: {e}");
            return 1;
        }
    };

    let gpu_out: f32 = gpu_prod.iter().copied().sum();
    let sum_err = ((spec_out as f64) - (gpu_out as f64)).abs();
    let phase_err = max_slice_abs_diff(&spec_phase, &gpu_phase);
    let env_err = max_slice_abs_diff(&spec_env, &gpu_env);
    let equiv_ok = sum_err <= 1e-4 && phase_err <= 1e-7 && env_err <= 1e-7;

    let measured_ns = gpu_metrics
        .total_gpu_ns
        .unwrap_or(gpu_metrics.total_host_wall_ns);
    let gpu_hw = gpu_device_ceiling(runner.device_name(), !gpu_metrics.vram_device_local);
    let roofline = diagnose_roofline(
        &gpu_hw,
        STEP_FLOPS * (iters as u64),
        (VOICES as u64) * 28 * (iters as u64),
        measured_ns,
    );

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "target": "gpu_vulkan_spirv",
            "equivalence_vs_spec": {
                "passed": equiv_ok,
                "spec_out": spec_out,
                "gpu_out": gpu_out,
                "out_abs_err": sum_err,
                "phase_max_abs_err": phase_err,
                "env_max_abs_err": env_err,
            },
            "vulkan_perf": gpu_metrics,
            "roofline": roofline,
        }))
    );
    if equiv_ok { 0 } else { 1 }
}

fn run_judge_all(iters_arg: Option<&str>) -> i32 {
    let cpu_iters: u32 = iters_arg.and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let gpu_iters: u32 = (cpu_iters / 20).max(500);

    let proto = AsyncGpuConvolverSpec {
        num_slots: 2,
        enforce_epoch_guard: true,
        max_epoch: 2,
        always: Vec::new(),
        never: Vec::new(),
    };
    let proto_report = match check_protocol(&proto, 10_000) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("protocol check failed: {e:?}");
            return 1;
        }
    };

    let smt_query = build_smtlib2_f32_equiv_query(
        "x",
        0.0,
        1.0,
        "(fp.add RNE x x)",
        "(fp.mul RNE x (fp_from_u32 #x40000000))",
        1e-6,
    );
    let smt_outcome = run_smtlib2_query(&smt_query);

    let (Some(tc), _) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain incomplete. Run `bash scripts/setup-toolchain.sh` first.");
        return 1;
    };

    let pid = std::process::id();
    let so_path = env::temp_dir().join(format!("erminea_all_cpu_{pid}.so"));
    let spv_path = env::temp_dir().join(format!("erminea_all_gpu_{pid}.spv"));

    let cpu_mlir = emit_cpu_simd_step_mlir("poly_synth_step_avx512", SIMD_CHUNKS, SIMD_LANES);
    if let Err(e) = tc.compile_cpu_shared_lib(&cpu_mlir, &so_path) {
        eprintln!("{e}");
        return 1;
    }

    let gpu_mlir = emit_gpu_spirv_step_mlir("poly_synth_step_spirv", VOICES, GPU_WORKGROUP);
    let spv_words = match tc.compile_gpu_spirv(&gpu_mlir, &spv_path) {
        Ok(w) => w,
        Err(e) => {
            let _ = fs::remove_file(&so_path);
            eprintln!("{e}");
            return 1;
        }
    };
    let _ = fs::remove_file(&spv_path);

    let (mut spec_phase, mut inc, mut spec_env, mut decay) = make_test_voice_buffers();
    let mut cpu_phase = spec_phase.clone();
    let mut cpu_env = spec_env.clone();
    let mut gpu_phase = spec_phase.clone();
    let mut gpu_env = spec_env.clone();
    let mut gpu_prod = vec![0.0f32; VOICES];

    let spec_out = run_spec_voice_step(&mut spec_phase, &inc, &mut spec_env, &decay);

    let cpu_res = run_cpu_step_so(
        &so_path,
        "poly_synth_step_avx512",
        &mut cpu_phase,
        &inc,
        &mut cpu_env,
        &decay,
        cpu_iters,
    );
    let _ = fs::remove_file(&so_path);
    let (cpu_out, cpu_perf) = match cpu_res {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    let runner = match VulkanComputeRunner::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Vulkan initialization failed: {e}");
            return 1;
        }
    };
    let workgroups_x = (VOICES.div_ceil(GPU_WORKGROUP)) as u32;
    let mut binding_slices: [&mut [f32]; 5] = [
        gpu_phase.as_mut_slice(),
        inc.as_mut_slice(),
        gpu_env.as_mut_slice(),
        decay.as_mut_slice(),
        gpu_prod.as_mut_slice(),
    ];
    let gpu_perf = match runner.run_f32_storage_kernel(
        &spv_words,
        "poly_synth_step_spirv",
        workgroups_x,
        &mut binding_slices,
        gpu_iters,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Vulkan compute execution failed: {e}");
            return 1;
        }
    };
    let gpu_out: f32 = gpu_prod.iter().copied().sum();

    let cpu_vs_spec_err = ((spec_out as f64) - (cpu_out as f64)).abs();
    let gpu_vs_spec_err = ((spec_out as f64) - (gpu_out as f64)).abs();
    let cpu_vs_gpu_phase_err = max_slice_abs_diff(&cpu_phase, &gpu_phase);
    let cpu_vs_gpu_env_err = max_slice_abs_diff(&cpu_env, &gpu_env);
    let all_equiv = cpu_vs_spec_err <= 1e-4
        && gpu_vs_spec_err <= 1e-4
        && cpu_vs_gpu_phase_err <= 1e-7
        && cpu_vs_gpu_env_err <= 1e-7
        && matches!(smt_outcome, SmtProofOutcome::UnsatProved { .. });

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "all_passed": all_equiv,
            "protocol": proto_report,
            "smt_tile_proof": smt_outcome,
            "three_way_silicon_equivalence": {
                "spec_out": spec_out,
                "cpu_simd_out": cpu_out,
                "gpu_spirv_out": gpu_out,
                "cpu_vs_spec_abs_err": cpu_vs_spec_err,
                "gpu_vs_spec_abs_err": gpu_vs_spec_err,
                "cpu_vs_gpu_phase_max_diff": cpu_vs_gpu_phase_err,
                "cpu_vs_gpu_env_max_diff": cpu_vs_gpu_env_err,
            },
            "cpu_perf": cpu_perf,
            "gpu_perf": gpu_perf,
        }))
    );
    if all_equiv { 0 } else { 1 }
}

fn run_demo() -> i32 {
    let proto = AsyncGpuConvolverSpec {
        num_slots: 2,
        enforce_epoch_guard: true,
        max_epoch: 2,
        always: Vec::new(),
        never: Vec::new(),
    };
    let proto_report = match check_protocol(&proto, 10_000) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("protocol check failed: {e:?}");
            return 1;
        }
    };

    let smt_query = build_smtlib2_f32_equiv_query(
        "x",
        0.0,
        1.0,
        "(fp.add RNE x x)",
        "(fp.mul RNE x (fp_from_u32 #x40000000))",
        1e-6,
    );
    let smt_status = match run_smtlib2_query(&smt_query) {
        SmtProofOutcome::UnsatProved { solver } => format!("unsat ({solver})"),
        SmtProofOutcome::SatCounterexample { solver, .. } => {
            format!("sat_counterexample ({solver})")
        }
        SmtProofOutcome::SolverUnavailable => {
            "solver_unavailable (run scripts/setup-toolchain.sh)".to_string()
        }
        SmtProofOutcome::SolverError { solver, detail } => format!("error ({solver}): {detail}"),
    };

    let mut equivalence = verify_slice_kernel_differential(
        EquivalencePolicy::MaxAbsErr {
            max_abs_err: 1e-4,
            forbid_nan_inf: true,
        },
        |xs| xs.iter().copied().sum(),
        |xs| {
            let mut lanes = [0.0f32; 16];
            for chunk in xs.chunks(16) {
                for (i, &v) in chunk.iter().enumerate() {
                    lanes[i] += v;
                }
            }
            lanes.iter().copied().sum()
        },
    );
    equivalence.smt_tile_status = smt_status;

    let hw = HardwareCeiling {
        target_name: "gpu_vulkan_spirv".to_string(),
        peak_gflops: 12_000.0,
        peak_bandwidth_gbps: 440.0,
    };
    let roofline = diagnose_roofline(&hw, 7_580_000, 1_615_000, 4_120);

    let report = JudgeReport {
        equivalence,
        roofline: Some(roofline),
    };

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "protocol": proto_report,
            "judge": report,
        }))
    );
    0
}


fn run_canon_sexp_cmd(args: &[String]) -> i32 {
    let (json_out, pos) = split_json_flag(args);
    let Some(&path) = pos.first() else {
        eprintln!("Usage: erminea canon-sexp <file.ermn> [--json]");
        return 1;
    };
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
        Some("probe") => run_probe_cmd(&args[1..]),
        Some("fmt") => run_fmt_cmd(&args[1..]),
        Some("mcp") => mcp::run_mcp_stdio(),
        Some("emit-bundle") => bundle::run_emit_bundle_cmd(&args[1..]),
        Some("autotune") => run_autotune_cmd(&args[1..]),
        Some("emit-mlir") => run_emit_mlir_cmd(
            args.get(1).map(String::as_str),
            args.get(2).map(String::as_str),
        ),
        Some("prove-actions") => run_prove_actions_cmd(&args[1..]),
        Some("prove-host") => run_prove_host_cmd(&args[1..]),
        Some("emit-host-c") => run_emit_host_c_cmd(&args[1..]),
        Some("emit-host-rust") => run_emit_host_rust_cmd(&args[1..]),
        Some("emit-host-wasm") => run_emit_host_wasm_cmd(&args[1..]),
        Some("autotune-host") => host_autotune::run_autotune_host_cmd(&args[1..]),
        Some("canon-sexp") => run_canon_sexp_cmd(&args[1..]),
        Some("prove") => {
            let (Some(sp), Some(sc)) = (
                args.get(1).map(String::as_str),
                args.get(2).map(String::as_str),
            ) else {
                eprintln!("Usage: erminea prove <spec.sexp> <sched.sexp>");
                std::process::exit(1);
            };
            run_prove_files(sp, sc)
        }
        Some("judge") => {
            let (Some(sp), Some(sc)) = (
                args.get(1).map(String::as_str),
                args.get(2).map(String::as_str),
            ) else {
                eprintln!("Usage: erminea judge <spec.sexp> <sched.sexp> [iterations]");
                std::process::exit(1);
            };
            run_judge_files(sp, sc, args.get(3).map(String::as_str))
        }
        Some("doctor") => run_doctor(),
        Some("prove-smt") => run_prove_smt(),
        Some("compile-cpu") => run_compile_cpu(args.get(1).map(String::as_str)),
        Some("compile-gpu") => run_compile_gpu(args.get(1).map(String::as_str)),
        Some("run-cpu") => run_cpu_cmd(args.get(1).map(String::as_str)),
        Some("run-gpu") => run_gpu_cmd(args.get(1).map(String::as_str)),
        Some("judge-all") => run_judge_all(args.get(1).map(String::as_str)),
        Some("demo") => run_demo(),
        _ => {
            print_usage();
            0
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_ir::parse_schedule_sexp;
    use erminea_spec::host_proto::{load_host_schedule_sexp, load_host_spec_sexp};
    use erminea_spec::{expand_spec_sexp_from_path, parse_spec_sexp};
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn parses_and_compiles_all_poly_synth_example_sexps() {
        let dir = repo_root().join("examples/poly_synth");
        let spec_p = dir.join("synth.spec.sexp");
        let spec_str = spec_p.to_string_lossy().into_owned();

        for sched_file in [
            "synth_cpu_avx2_tiled.sched.sexp",
            "synth_cpu_avx512.sched.sexp",
            "synth_gpu_vulkan.sched.sexp",
            "synth_bad_approx.sched.sexp",
        ] {
            let sched_p = dir.join(sched_file);
            let sched_str = sched_p.to_string_lossy().into_owned();
            let (spec, sched) =
                load_spec_and_sched(&spec_str, &sched_str).expect("parse example sexp");
            let (proto_ok, _) = verify_spec_protocols(&spec);
            assert!(proto_ok, "protocol must hold for {sched_file}");
            let plan = compile_kernel_plan(&spec, &sched, None).expect("compile mlir plan");
            assert!(!plan.mlir_source.is_empty());

            let tbl = &spec.tables[0];
            let kern = &spec.kernels[0];
            let mut cols = synthesize_typed_columns(tbl);
            let outs = run_spec_kernel_typed(tbl, kern, &mut cols, plan.tile_steps)
                .expect("run spec interpreter");
            assert_eq!(outs.len(), plan.tile_steps);
        }
    }

    #[test]
    fn parses_and_interprets_priority3_event_and_layout_specs() {
        for rel in [
            "examples/event_analytics/telemetry_sla.spec.sexp",
            "examples/event_analytics/telemetry_count.spec.sexp",
            "examples/box_layout/flex_layout.spec.sexp",
        ] {
            let p = repo_root().join(rel);
            let spec = parse_spec_sexp_from_path(&p).expect("parse priority-3 spec");
            let (proto_ok, _) = verify_spec_protocols(&spec);
            assert!(proto_ok, "protocol check failed for {rel}");

            let tbl = &spec.tables[0];
            let kern = &spec.kernels[0];
            let mut cols = synthesize_typed_columns(tbl);
            let outs = run_spec_kernel_typed(tbl, kern, &mut cols, 4).expect("run typed spec");
            assert_eq!(outs.len(), 4);
            assert!(outs.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn proves_rhifill_core_spec_and_catches_last_pane_session_clobber_bug() {
        let dir = repo_root().join("examples/rhifill_core");
        let spec_p = dir.join("rhifill_core.spec.sexp");
        let spec = parse_spec_sexp_from_path(&spec_p).expect("parse rhifill_core.spec.sexp via includes");
        let spec_src = expand_spec_sexp_from_path(&spec_p).expect("expand rhifill_core.spec.sexp");

        let (proto_ok, _) = verify_spec_protocols(&spec);
        assert!(proto_ok, "AsyncPtySessionSave protocol must pass BFS");

        let act_rep = prove_spec_actions_smt(&spec);
        assert!(act_rep.all_proved, "all 24 QF_ABVFP obligations must pass: {act_rep:?}");
        assert_eq!(act_rep.obligations.len(), 24);

        for sched_name in ["rhifill_core_cpu.sched.sexp", "rhifill_core_gpu.sched.sexp"] {
            let sched_src = fs::read_to_string(dir.join(sched_name)).expect("read rhifill sched");
            let sched = parse_schedule_sexp(&sched_src).expect("parse rhifill sched");
            let plan = compile_kernel_plan(&spec, &sched, None).expect("compile rhifill plan");
            assert_eq!(plan.hot_columns.len(), 4);
        }

        // Plant historical Rhifill commit f952019 bug: clobber saved session count with 0 on last exit
        let buggy_src = spec_src.replace(
            "(set_state session_freeze (if (> session_epoch 0) 1 session_freeze))",
            "(set_state session_saved_slots 0)",
        );
        let mut buggy_spec = parse_spec_sexp(&buggy_src).expect("parse buggy rhifill spec");
        buggy_spec.actions.retain(|a| a.name == "reap_last_slot");
        let buggy_rep = prove_spec_actions_smt(&buggy_spec);
        assert!(!buggy_rep.all_proved, "Bitwuzla must reject empty session clobber bug");
        let reap_ob = buggy_rep
            .obligations
            .iter()
            .find(|o| o.name == "action::reap_last_slot")
            .expect("reap_last_slot obligation");
        assert!(!reap_ob.passed);
        assert_eq!(
            reap_ob.violated_clause.as_deref(),
            Some("invariant:inv_session_protected_on_last_pane_exit")
        );
    }

    #[test]
    fn catches_rhifill_2d_drag_focus_and_busy_modal_mutations() {
        let spec_p = repo_root().join("examples/rhifill_core/rhifill_core.spec.sexp");
        let spec_src = expand_spec_sexp_from_path(&spec_p).expect("expand rhifill_core.spec.sexp");

        // 1) Plant a 2D divider-drag min-size clamp bug (allow first child width to collapse to 0px)
        let unclamped_src = spec_src.replace(
            "(at min_w_px (at child_first div_node))\n           (- (- (at pane_width_px div_node) 4) (at min_w_px (at child_second div_node))))",
            "0\n             (- (at pane_width_px div_node) 4))",
        );
        assert_ne!(unclamped_src, spec_src, "unclamped replacement must match");
        let mut unclamped_spec = parse_spec_sexp(&unclamped_src).expect("parse unclamped 2D drag spec");
        unclamped_spec.actions.retain(|a| a.name == "drag_divider_horizontal");
        let unclamped_rep = prove_spec_actions_smt(&unclamped_spec);
        assert!(
            !unclamped_rep.all_proved,
            "Bitwuzla must reject unclamped 2D divider drag violating subtree minimum size"
        );
        let drag_ob = unclamped_rep
            .obligations
            .iter()
            .find(|o| o.name == "action::drag_divider_horizontal")
            .expect("drag_divider_horizontal obligation");
        assert!(!drag_ob.passed);

        // 2) Plant a 2D directional focus bug: allow `focus_direction_2d` to land on internal split nodes (`node_kind != 0`)
        let dir_idx = spec_src.find("(action focus_direction_2d").expect("focus_direction_2d in spec");
        let nonleaf_focus_src = format!(
            "{}{}",
            &spec_src[..dir_idx],
            spec_src[dir_idx..].replacen(
                "(= (at node_kind target) 1)\n                 (= (& (at slot_flags target) 0x01) 1)",
                "(!= (at node_kind target) 0)",
                1
            )
        );
        assert_ne!(nonleaf_focus_src, spec_src, "non-leaf focus replacement must match");
        let mut nonleaf_spec = parse_spec_sexp(&nonleaf_focus_src).expect("parse non-leaf focus spec");
        nonleaf_spec.actions.retain(|a| a.name == "focus_direction_2d");
        let nonleaf_rep = prove_spec_actions_smt(&nonleaf_spec);
        assert!(
            !nonleaf_rep.all_proved,
            "Bitwuzla must reject 2D directional focus transition to non-leaf internal split nodes"
        );
        let nav_ob = nonleaf_rep
            .obligations
            .iter()
            .find(|o| o.name == "action::focus_direction_2d")
            .expect("focus_direction_2d obligation");
        assert!(!nav_ob.passed);
        assert_eq!(
            nav_ob.violated_clause.as_deref(),
            Some("invariant:inv_focus_always_live_and_tab_synced")
        );

        // 3) Plant a busy-modal dangling-slot bug in `confirm_close_split_leaf_2d`: forget to clear `confirm_mode = 0`
        let csplit_idx = spec_src
            .find("(action confirm_close_split_leaf_2d")
            .expect("confirm_close_split_leaf_2d in spec");
        let dangling_modal_src = format!(
            "{}{}",
            &spec_src[..csplit_idx],
            spec_src[csplit_idx..].replacen("(set_state confirm_mode 0)", "(set_state confirm_mode 1)", 1)
        );
        assert_ne!(dangling_modal_src, spec_src, "dangling modal replacement must match");
        let mut dangling_spec = parse_spec_sexp(&dangling_modal_src).expect("parse dangling modal spec");
        dangling_spec.actions.retain(|a| a.name == "confirm_close_split_leaf_2d");
        let dangling_rep = prove_spec_actions_smt(&dangling_spec);
        assert!(
            !dangling_rep.all_proved,
            "Bitwuzla must reject leaving confirm_mode=1 after freeing busy 2D split leaf"
        );
        let csplit_ob = dangling_rep
            .obligations
            .iter()
            .find(|o| o.name == "action::confirm_close_split_leaf_2d")
            .expect("confirm_close_split_leaf_2d obligation");
        assert!(!csplit_ob.passed);
        assert_eq!(
            csplit_ob.violated_clause.as_deref(),
            Some("invariant:inv_confirm_modal_guards_live_busy_agent")
        );
    }

    #[test]
    fn proves_and_executes_box_layout_scan_and_compact_on_cpu_and_gpu_silicon() {
        let dir = repo_root().join("examples/box_layout");
        let spec = parse_spec_sexp_from_path(&dir.join("flex_layout.spec.sexp"))
            .expect("parse flex_layout.spec.sexp");
        let act_rep = prove_spec_actions_smt(&spec);
        assert!(act_rep.all_proved, "flex_layout QF_ABVFP actions must pass");

        let tbl = &spec.tables[0];
        let kern = &spec.kernels[0];
        assert_eq!(kern.scans.len(), 1);
        assert_eq!(kern.compacts.len(), 1);

        let init_cols = synthesize_typed_columns(tbl);

        for (sched_file, is_gpu) in [
            ("flex_layout_cpu.sched.sexp", false),
            ("flex_layout_gpu.sched.sexp", true),
        ] {
            let sched_src = fs::read_to_string(dir.join(sched_file)).expect("read flex sched");
            let sched = parse_schedule_sexp(&sched_src).expect("parse flex sched");
            let smt_rep = prove_kernel_schedule_smt(tbl, kern, &sched.kernel_schedules[0]);
            assert!(
                smt_rep.all_proved,
                "Bitwuzla QF_BVFP kernel obligations failed for {sched_file}: {smt_rep:?}"
            );
            assert_eq!(smt_rep.obligations.len(), 7);

            let plan = compile_kernel_plan(&spec, &sched, None).expect("compile flex plan");
            let mut spec_cols = init_cols.clone();
            let spec_outs = run_spec_kernel_typed(tbl, kern, &mut spec_cols, plan.tile_steps)
                .expect("run spec oracle");

            // Check Oracle `visible_ids` partition structure and `computed_x` prefix invariant
            let erminea_spec::ColBuffer::U32(ref oracle_vis) = spec_cols["visible_ids"] else {
                panic!("visible_ids must be U32");
            };
            let erminea_spec::ColBuffer::U32(ref oracle_flags) = spec_cols["style_flags"] else {
                panic!("style_flags must be U32");
            };
            let erminea_spec::ColBuffer::F32(ref oracle_w) = spec_cols["computed_w"] else {
                panic!("computed_w must be F32");
            };
            let erminea_spec::ColBuffer::F32(ref oracle_x) = spec_cols["computed_x"] else {
                panic!("computed_x must be F32");
            };
            let expected_vis: Vec<u32> = (0..tbl.capacity)
                .filter(|&r| (oracle_flags[r] & 1) == 1)
                .map(|r| r as u32)
                .collect();
            assert!(!expected_vis.is_empty() && expected_vis.len() < tbl.capacity);
            assert_eq!(&oracle_vis[..expected_vis.len()], expected_vis.as_slice());
            assert!(oracle_vis[expected_vis.len()..]
                .iter()
                .all(|&v| v == u32::MAX));
            assert_eq!(oracle_x[0], 0.0);
            let total_w_f64: f64 = oracle_w.iter().map(|&w| w as f64).sum();
            let last_end = (oracle_x[tbl.capacity - 1] as f64) + (oracle_w[tbl.capacity - 1] as f64);
            assert!((last_end - total_w_f64).abs() < 0.25);

            let (Some(tc), _) = probe_mlir_toolchain() else {
                continue;
            };
            let mut hw_col_words: Vec<Vec<u32>> = plan
                .hot_columns
                .iter()
                .map(|hc| init_cols[&hc.name].to_raw_u32_words())
                .collect();

            if !is_gpu {
                let so_path = env::temp_dir().join(format!(
                    "erminea_test_flex_cpu_{}.so",
                    std::process::id()
                ));
                tc.compile_cpu_shared_lib(&plan.mlir_source, &so_path)
                    .expect("compile CPU flex .so");
                let mut hw_outs = vec![0.0f32; plan.output_buffer_len];
                {
                    let mut slices: Vec<&mut [u32]> =
                        hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                    run_dynamic_cpu_words_kernel_so(
                        &so_path,
                        &plan.entry_symbol,
                        &mut slices,
                        &mut hw_outs,
                        2,
                    )
                    .expect("run CPU flex .so");
                }
                let _ = fs::remove_file(&so_path);
                let max_red_err = max_slice_abs_diff(&spec_outs, &hw_outs);
                let (ok, _, _, _) = check_kernel_columns_and_reduce_equivalence(
                    kern,
                    &plan.hot_columns,
                    plan.capacity,
                    plan.tile_steps,
                    &spec_outs,
                    &hw_outs,
                    max_red_err,
                    &spec_cols,
                    &hw_col_words,
                    hw_outs.iter().all(|v| v.is_finite()),
                );
                assert!(ok, "CPU silicon equivalence failed for flex_layout");
                let vis_pos = plan
                    .hot_columns
                    .iter()
                    .position(|c| c.name == "visible_ids")
                    .unwrap();
                assert_eq!(
                    hw_col_words[vis_pos], *oracle_vis,
                    "CPU visible_ids compaction must match Oracle bit-for-bit"
                );
            } else if let Ok(runner) = VulkanComputeRunner::new() {
                let spv_path = env::temp_dir().join(format!(
                    "erminea_test_flex_gpu_{}.spv",
                    std::process::id()
                ));
                let spv_words = tc
                    .compile_gpu_spirv(&plan.mlir_source, &spv_path)
                    .expect("compile GPU flex .spv");
                let _ = fs::remove_file(&spv_path);
                let ident_bits = plan.reduce_op.unwrap().identity_f32().to_bits();
                let mut gpu_raw = vec![ident_bits; plan.output_buffer_len];
                {
                    let mut bindings: Vec<&mut [u32]> =
                        hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                    bindings.push(gpu_raw.as_mut_slice());
                    runner
                        .run_word_storage_kernel_ext(
                            &spv_words,
                            &plan.entry_symbol,
                            plan.gpu_num_workgroups as u32,
                            &mut bindings,
                            2,
                            plan.device_local_vram,
                        )
                        .expect("run GPU flex .spv");
                }
                let hw_outs: Vec<f32> = gpu_raw.iter().map(|&w| f32::from_bits(w)).collect();
                let max_red_err = max_slice_abs_diff(&spec_outs, &hw_outs);
                let (ok, _, _, _) = check_kernel_columns_and_reduce_equivalence(
                    kern,
                    &plan.hot_columns,
                    plan.capacity,
                    plan.tile_steps,
                    &spec_outs,
                    &hw_outs,
                    max_red_err,
                    &spec_cols,
                    &hw_col_words,
                    hw_outs.iter().all(|v| v.is_finite()),
                );
                assert!(ok, "GPU silicon equivalence failed for flex_layout");
                let vis_pos = plan
                    .hot_columns
                    .iter()
                    .position(|c| c.name == "visible_ids")
                    .unwrap();
                assert_eq!(
                    hw_col_words[vis_pos], *oracle_vis,
                    "GPU visible_ids compaction must match Oracle bit-for-bit"
                );
            }
        }
    }


    #[test]
    fn proves_and_executes_def_lookup_sqrt_log2_exp2_on_cpu_and_gpu_silicon() {
        use erminea_ir::parse_schedule_sexp;
        use erminea_judge::{check_kernel_columns_and_reduce_equivalence, VulkanComputeRunner};
        use erminea_spec::{run_spec_kernel_typed, ColBuffer};

        let spec_src = r#"
        (spec dsp_lut_silicon
          (def (sq u) (* u u))
          (def (rms2 a b) (sqrt (* 0.5 (+ (sq a) (sq b)))))
          (def (db_to_lin db) (exp2 (* db 0.1660964)))
          (def (lin_to_db lin) (* (log2 lin) 6.0205999))

          (table AudioGrid (key id u32) (capacity 64)
            (grid gw gh)
            (param gw i32 8 (range 1 1024))
            (param gh i32 8 (range 1 1024))
            (param delay i32 5 (range 0 63))
            (col ring f32 (range -1.0 1.0))
            (col curve_2d f32 (range -12.0 12.0))
            (col out_sig f32 (range -64.0 64.0)))

          (kernel synth_fx (table AudioGrid)
            (equivalence (max_abs_err 5.0e-4) (forbid_nan_inf true))
            (update out_sig
              (let ((tap_a (lookup ring (- (to_i32 id) delay) wrap))
                    (tap_b (lookup ring (+ (to_i32 id) 2) clamp))
                    (gx (& (to_i32 id) 7))
                    (gy (>> (to_i32 id) 3))
                    (db (lookup_2d curve_2d (- gx 2) (+ gy 1) reflect101))
                    (env (rms2 tap_a tap_b)))
                (* (db_to_lin db) (+ tap_a (* 0.05 (lin_to_db (+ env 0.125)))))))
            (reduce add out_sig)))
        "#;
        let cpu_sched_src = r#"
        (schedule cpu_s (binds_spec dsp_lut_silicon)
          (layout AudioGrid
            (hot (aosoa (lanes 8) (align 64)) (cols ring curve_2d out_sig)))
          (kernel_schedule synth_fx
            (target cpu "+avx2,+fma")
            (tile_steps 1)
            (contract_fma true)))
        "#;
        let gpu_sched_src = r#"
        (schedule gpu_s (binds_spec dsp_lut_silicon)
          (layout AudioGrid
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols ring curve_2d out_sig)))
          (kernel_schedule synth_fx
            (target gpu "vulkan1.3")
            (tile_steps 1)
            (contract_fma true)))
        "#;

        let spec = parse_spec_sexp(spec_src).unwrap();
        let tbl = &spec.tables[0];
        let kern = &spec.kernels[0];

        let mut init_cols = std::collections::HashMap::new();
        let ring_vals: Vec<f32> = (0..64)
            .map(|i| ((i as f32) * 0.37).sin() * 0.85)
            .collect();
        let lut_vals: Vec<f32> = (0..64)
            .map(|i| -9.0 + 18.0 * ((i as f32) / 63.0))
            .collect();
        init_cols.insert("ring".to_string(), ColBuffer::F32(ring_vals));
        init_cols.insert("curve_2d".to_string(), ColBuffer::F32(lut_vals));
        init_cols.insert("out_sig".to_string(), ColBuffer::F32(vec![0.0; 64]));

        let mut spec_cols = init_cols.clone();
        let spec_outs = run_spec_kernel_typed(tbl, kern, &mut spec_cols, 1).unwrap();
        assert!(spec_outs[0].is_finite());

        for (is_gpu, sched_src) in [(false, cpu_sched_src), (true, gpu_sched_src)] {
            let sched = parse_schedule_sexp(sched_src).unwrap();
            let ks = &sched.kernel_schedules[0];
            let smt = prove_kernel_schedule_smt(tbl, kern, ks);
            assert!(smt.all_proved, "Bitwuzla proof failed (gpu={is_gpu}): {smt:?}");

            let plan = compile_kernel_plan(&spec, &sched, Some("synth_fx")).unwrap();
            let (Some(tc), _) = probe_mlir_toolchain() else {
                continue;
            };
            let mut hw_col_words: Vec<Vec<u32>> = plan
                .hot_columns
                .iter()
                .map(|hc| init_cols[&hc.name].to_raw_u32_words())
                .collect();

            if !is_gpu {
                let so_path = env::temp_dir().join(format!(
                    "erminea_test_dsp_lut_cpu_{}.so",
                    std::process::id()
                ));
                tc.compile_cpu_shared_lib(&plan.mlir_source, &so_path)
                    .expect("compile CPU dsp_lut .so");
                let mut hw_outs = vec![0.0f32; plan.output_buffer_len];
                {
                    let mut slices: Vec<&mut [u32]> =
                        hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                    run_dynamic_cpu_words_kernel_so(
                        &so_path,
                        &plan.entry_symbol,
                        &mut slices,
                        &mut hw_outs,
                        2,
                    )
                    .expect("run CPU dsp_lut .so");
                }
                let _ = fs::remove_file(&so_path);
                let max_red_err = (spec_outs[0] - hw_outs[0]).abs() as f64;
                let (ok, _, _, max_col_err) = check_kernel_columns_and_reduce_equivalence(
                    kern,
                    &plan.hot_columns,
                    plan.capacity,
                    plan.tile_steps,
                    &spec_outs,
                    &hw_outs,
                    max_red_err,
                    &spec_cols,
                    &hw_col_words,
                    hw_outs.iter().all(|v| v.is_finite()),
                );
                assert!(
                    ok && max_col_err < 1e-5,
                    "CPU silicon parity failed: ok={ok} max_col_err={max_col_err} max_red_err={max_red_err}"
                );
            } else if let Ok(runner) = VulkanComputeRunner::new() {
                let spv_path = env::temp_dir().join(format!(
                    "erminea_test_dsp_lut_gpu_{}.spv",
                    std::process::id()
                ));
                let spv_words = tc
                    .compile_gpu_spirv(&plan.mlir_source, &spv_path)
                    .expect("compile GPU dsp_lut .spv");
                let _ = fs::remove_file(&spv_path);
                let ident_bits = plan.reduce_op.unwrap().identity_f32().to_bits();
                let mut gpu_raw = vec![ident_bits; plan.output_buffer_len];
                {
                    let mut bindings: Vec<&mut [u32]> =
                        hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
                    bindings.push(gpu_raw.as_mut_slice());
                    runner
                        .run_word_storage_kernel_ext(
                            &spv_words,
                            &plan.entry_symbol,
                            plan.gpu_num_workgroups as u32,
                            &mut bindings,
                            2,
                            plan.device_local_vram,
                        )
                        .expect("run GPU dsp_lut .spv");
                }
                let hw_outs: Vec<f32> = gpu_raw.iter().map(|&w| f32::from_bits(w)).collect();
                let max_red_err = (spec_outs[0] - hw_outs[0]).abs() as f64;
                let (ok, _, _, max_col_err) = check_kernel_columns_and_reduce_equivalence(
                    kern,
                    &plan.hot_columns,
                    plan.capacity,
                    plan.tile_steps,
                    &spec_outs,
                    &hw_outs,
                    max_red_err,
                    &spec_cols,
                    &hw_col_words,
                    hw_outs.iter().all(|v| v.is_finite()),
                );
                assert!(
                    ok && max_col_err < 1e-5,
                    "GPU silicon parity failed: ok={ok} max_col_err={max_col_err} max_red_err={max_red_err}"
                );
            }
        }
    }

    #[test]
    fn proves_gradual_bounded_and_assumed_actions_with_lock_and_c11_asserts() {
        let src = r#"
        (spec gradual_demo
          (table Nodes (key id u32) (capacity 64)
            (col width_px u32 (range 0 16384))
            (col term_cols u32 (range 0 2048)))
          (state active_node u32 (init 1) (range 0 63))

          (action resize_proved (table Nodes)
            (verify proved)
            (params (id u32) (w u32 (range 64 4096)))
            (requires (< id capacity))
            (set_col width_px id w)
            (ensures (>= (at width_px id) 64)))

          (action rebalance_small_scope (table Nodes)
            (verify (bounded 8))
            (params (id u32))
            (requires (< id capacity))
            (set_col width_px id 128)
            (ensures (= (at width_px id) 128)))

          (action sync_pty_ioctl (table Nodes)
            (verify assumed)
            (modifies term_cols)
            (c_unsafe "c_ioctl_sync_cols")
            (params (id u32))
            (requires (< id capacity))
            (ensures (>= (at term_cols id) 8))))
        "#;
        let spec = erminea_spec::parse_spec_sexp(src).expect("parse gradual_demo");
        let rep_forbid = prove_spec_actions_smt_with_lock(&spec, Some(&[]));
        assert!(!rep_forbid.all_proved);

        let allowed = vec![
            "rebalance_small_scope".to_string(),
            "sync_pty_ioctl".to_string(),
        ];
        let rep_ok = prove_spec_actions_smt_with_lock(&spec, Some(&allowed));
        assert!(rep_ok.all_proved, "expected gradual actions proved: {rep_ok:?}");

        let hdr = action_codegen::emit_c11_state_and_actions("gradual_demo", &spec, &spec.tables[0]);
        assert!(hdr.contains("typedef void (*c_ioctl_sync_cols_fn)"));
        assert!(hdr.contains("const uint32_t * restrict col_width_px"));
        assert!(hdr.contains("uint32_t * restrict col_term_cols"));
        assert!(hdr.contains("ERMINEA_ACTION_ENSURES_ASSERT"));
    }

    #[test]
    fn proves_and_emits_host_lease_protocol_aos_and_soa_headers() {
        let spec_src = include_str!("../../../examples/host_lease/async_dma_ring.spec.ermn");
        let soa_src = include_str!("../../../examples/host_lease/layout_soa.sched.ermn");
        let aos_src = include_str!("../../../examples/host_lease/layout_aos.sched.ermn");

        let hspec = load_host_spec_sexp(spec_src).unwrap();
        let soa = load_host_schedule_sexp(soa_src).unwrap();
        let aos = load_host_schedule_sexp(aos_src).unwrap();
        validate_host_spec_and_schedule(&hspec, Some(&soa)).unwrap();
        validate_host_spec_and_schedule(&hspec, Some(&aos)).unwrap();

        let rep = prove_host_protocol_smt(&hspec).unwrap();
        assert!(rep.all_proved);

        let hdr_soa = host_proto_c::emit_host_protocol_c11_header(&hspec, &soa);
        let hdr_aos = host_proto_c::emit_host_protocol_c11_header(&hspec, &aos);
        assert!(hdr_soa.contains("_priv_col_pcm_buf"));
        assert!(hdr_aos.contains("_priv_rows"));
    }

    #[test]
    fn host_single_owner_soa_and_aos_restrict_views_prove_and_emit() {
        let spec_src = r#"
            (host_spec cell_grid_test
              (table TestCellGrid (cap dynamic)
                (field tags  u8  (class hot))
                (field pos_x i32 (class hot))
                (field pos_w i32 (class hot))
                (field style u16 (class cold))
                (field bear  i16 (class cold)))
              (context hot_layout (forbid alloc lock syscall))
              (single_owner
                (target TestCellGrid)
                (pass layout_pass
                  (ctx hot_layout)
                  (read tags)
                  (write pos_x pos_w))))
        "#;
        let soa = load_host_schedule_sexp("(host_schedule s_soa (layout TestCellGrid (mode soa)))").unwrap();
        let aos = load_host_schedule_sexp("(host_schedule s_aos (layout TestCellGrid (mode aos)))").unwrap();
        let hspec = load_host_spec_sexp(spec_src).unwrap();
        validate_host_spec_and_schedule(&hspec, Some(&soa)).unwrap();
        validate_host_spec_and_schedule(&hspec, Some(&aos)).unwrap();

        let rep = prove_host_protocol_smt(&hspec).unwrap();
        assert!(rep.all_proved);

        let hdr_soa = host_proto_c::emit_host_protocol_c11_header(&hspec, &soa);
        let hdr_aos = host_proto_c::emit_host_protocol_c11_header(&hspec, &aos);
        assert!(hdr_soa.contains("cell_grid_test_layout_pass_get_tags"));
        assert!(hdr_soa.contains("cell_grid_test_layout_pass_set_pos_x"));
        assert!(!hdr_soa.contains("cell_grid_test_layout_pass_get_style"));
        assert!(hdr_aos.contains("TestCellGrid_AosRow"));
        assert!(hdr_aos.contains("cell_grid_test_layout_pass_set_pos_x"));

        // Verify restrict read+write aliasing violation is rejected statically
        let bad_alias = r#"
            (host_spec bad_alias
              (table T (cap 16) (field x i32))
              (context c (forbid alloc))
              (single_owner (target T) (pass p (ctx c) (read x) (write x))))
        "#;
        let bad_spec = load_host_spec_sexp(bad_alias).unwrap();
        assert!(validate_host_spec_and_schedule(&bad_spec, None).is_err());
    }

    #[test]
    fn host_autotuner_synthesizes_groups_proves_and_benchmarks_checksum_invariant() {
        let spec_src = r#"
            (host_spec glyph_tune_test
              (table TuneGlyphs (cap 1024)
                (field key       u64 (class hot))
                (field epoch_occ u32 (class hot))
                (field stamp     u64 (class hot))
                (field tex_x     u16 (class cold))
                (field tex_y     u16 (class cold))
                (field w         u16 (class cold))
                (field h         u16 (class cold))
                (field bear_x    i16 (class cold))
                (field bear_y    i16 (class cold))
                (field scale     f32 (class cold))
                (field flags     u8  (class cold)))
              (context hot_ui (forbid alloc lock syscall))
              (single_owner
                (target TuneGlyphs)
                (pass probe_pass  (ctx hot_ui) (read key epoch_occ) (write stamp))
                (pass clear_pass  (ctx hot_ui) (write epoch_occ))
                (pass render_pass (ctx hot_ui) (read tex_x tex_y w h bear_x bear_y scale flags))))
        "#;
        let hspec = load_host_spec_sexp(spec_src).unwrap();
        let cands = erminea_spec::host_proto::synthesize_candidate_host_schedules(&hspec);
        // Must synthesize AoS, SoA, and at least 2 distinct column-group hybrid schedules!
        assert!(cands.len() >= 4, "expected >=4 candidate layouts, got {}", cands.len());
        for c in &cands {
            let round = load_host_schedule_sexp(&c.to_sexp_string()).unwrap();
            assert_eq!(&round, c);
            validate_host_spec_and_schedule(&hspec, Some(&round)).unwrap();
        }
        let meas = host_autotune::benchmark_candidates_synthetic(&hspec, &cands, 2).unwrap();
        assert_eq!(meas.len(), cands.len());
        let ref_chk = meas[0].checksum.expect("expected checksum");
        for m in &meas {
            assert_eq!(m.checksum, Some(ref_chk));
            assert!(m.median_score > 0.0);
        }
    }

    #[test]
    fn host_proc_proves_and_executes_c11_across_aos_soa_and_groups() {
        let spec_src = r#"
            (host_spec proc_domain_test
              (foreign_table LfoBank (cap 8)
                (field gain f32))
              (table RouteTbl (cap 16)
                (field tag     u8  (class hot))
                (field src_lfo u32 (class hot) (fk LfoBank))
                (field accum   u32 (class cold))
                (field out_mod f32 (class cold)))
              (context rt_ctx (forbid alloc lock syscall))
              (single_owner
                (target RouteTbl)
                (proc parse_tlv_and_modulate
                  (ctx rt_ctx)
                  (read tag src_lfo)
                  (write accum out_mod)
                  (fk_read (LfoBank gain))
                  (params (pkt (slice u8 pkt_len)) (pkt_len u32) (slot u32))
                  (returns u32)
                  (requires { slot < table_cap })
                  (ensures  { result <= pkt_len })
                  (var pos u32 0)
                  (var sum u32 0)
                  (for step 0 4
                    (invariant { pos <= pkt_len })
                    (when { pkt_len - pos >= 4 }
                      (let kind u8  { read_u8(pkt, pos) })
                      (let plen u32 { to_u32(read_u16_le(pkt, pos + 2)) })
                      (let rem  u32 { (pkt_len - pos) - 4 })
                      (when { plen <= rem }
                        (set_var sum { sum + to_u32(kind) + plen })
                        (set_var pos { (pos + 4) + plen }))))
                  (when { (tag[slot] & 1) == 1 }
                    (let fk_idx u32 { src_lfo[slot] })
                    (let g f32 { LfoBank.gain[fk_idx] })
                    (set_col accum slot sum)
                    (set_col out_mod slot { to_f32(sum) * g }))
                  (return pos))))
        "#;
        let hspec = load_host_spec_sexp(spec_src).expect("parse proc_domain_test");
        validate_host_spec_and_schedule(&hspec, None).expect("validate proc_domain_test");
        let rep = prove_host_protocol_smt(&hspec).expect("run bitwuzla on proc");
        assert!(rep.all_proved, "expected all proc obligations proved: {rep:?}");

        let cands = erminea_spec::host_proto::synthesize_candidate_host_schedules(&hspec);
        assert!(cands.len() >= 3);

        let tmp_dir = std::env::temp_dir().join(format!("erminea_proc_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);
        let driver_c = r#"
            #include <assert.h>
            #include <math.h>
            #include <stdio.h>
            #include "test_proc_host.h"
            int main(void) {
                RouteTbl tbl;
                LfoBank lfo;
                proc_domain_test_init(&tbl);
                LfoBank_init(&lfo);
                LfoBank_set_gain(&lfo, 5u, 2.5f);
                RouteTbl_set_tag(&tbl, 3u, 1u);
                RouteTbl_set_src_lfo(&tbl, 3u, 5u);
                /* 2 TLV records: [kind=7, pad=0, plen=2, 0xAA, 0xBB] (6B) + [kind=3, pad=0, plen=0] (4B) = 10B */
                const uint8_t pkt[10] = { 7, 0, 2, 0, 0xAA, 0xBB, 3, 0, 0, 0 };
                uint32_t consumed = proc_domain_test_proc_parse_tlv_and_modulate(&tbl, &lfo, pkt, 10u, 3u);
                assert(consumed == 10u);
                assert(RouteTbl_get_accum(&tbl, 3u) == 12u);
                assert(fabsf(RouteTbl_get_out_mod(&tbl, 3u) - 30.0f) < 1e-5f);
                printf("ok=%u\n", consumed);
                return 0;
            }
        "#;
        let c_path = tmp_dir.join("driver.c");
        fs::write(&c_path, driver_c).unwrap();

        for cand in &cands {
            let hdr = host_proto_c::emit_host_protocol_c11_header(&hspec, cand);
            fs::write(tmp_dir.join("test_proc_host.h"), &hdr).unwrap();
            let bin = tmp_dir.join("driver_bin");
            let st = std::process::Command::new("clang")
                .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
                .arg(&tmp_dir)
                .arg(&c_path)
                .arg("-lm")
                .arg("-o")
                .arg(&bin)
                .status()
                .unwrap();
            assert!(st.success(), "clang failed for layout `{}`", cand.name);
            let out = std::process::Command::new(&bin).output().unwrap();
            assert!(out.status.success());
            assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok=10");
        }
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn host_proc_bitwuzla_catches_slice_wraparound_oob_underflow_and_bad_fk() {
        // 1. Off-by-one byte-slice over-read (`pkt_len >= 3` for 4-byte `read_u32_le`)
        let oob_slice = r#"
            (host_spec bug_oob_slice
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad (ctx c) (params (pkt (slice u8 len)) (len u32)) (returns u32)
                  (requires { len >= 3 })
                  (return { read_u32_le(pkt, 0) }))))
        "#;
        let rep1 = prove_host_protocol_smt(&load_host_spec_sexp(oob_slice).unwrap()).unwrap();
        assert!(!rep1.all_proved);
        assert!(rep1.obligations.iter().any(|o| o.detail.contains("slice_bounds:pkt(4B)")));

        // 2. Classic 32-bit `pos + 4 <= len` integer wraparound vulnerability (`pos = 0xFFFFFFFE`)
        let wrap_slice = r#"
            (host_spec bug_wrap_slice
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad_wrap (ctx c) (params (pkt (slice u8 len)) (len u32) (pos u32)) (returns u32)
                  (when { pos + 4 <= len }
                    (return { read_u32_le(pkt, pos) }))
                  (return 0))))
        "#;
        let rep2 = prove_host_protocol_smt(&load_host_spec_sexp(wrap_slice).unwrap()).unwrap();
        assert!(!rep2.all_proved);
        assert!(rep2.obligations.iter().any(|o| o.detail.contains("slice_bounds:pkt(4B)")));

        // 3. Unsigned subtraction underflow (`len - 4` without proving `len >= 4`)
        let sub_uf = r#"
            (host_spec bug_sub_uf
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad_sub (ctx c) (params (len u32)) (returns u32)
                  (return { len - 4 }))))
        "#;
        let rep3 = prove_host_protocol_smt(&load_host_spec_sexp(sub_uf).unwrap()).unwrap();
        assert!(!rep3.all_proved);
        assert!(rep3.obligations.iter().any(|o| o.detail.contains("unsigned_sub_underflow")));

        // 4. Dangling foreign-key write (`val` not bounded `< LfoBank.cap`)
        let bad_fk = r#"
            (host_spec bug_bad_fk
              (foreign_table LfoBank (cap 8) (field gain f32))
              (table T (cap 4) (field lfo_id u32 (fk LfoBank)))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc write_bad_fk (ctx c) (write lfo_id) (params (raw_id u32)) (returns u32)
                  (requires { raw_id <= 8 })
                  (set_col lfo_id 0 raw_id)
                  (return 1))))
        "#;
        let rep4 = prove_host_protocol_smt(&load_host_spec_sexp(bad_fk).unwrap()).unwrap();
        assert!(!rep4.all_proved);
        assert!(rep4.obligations.iter().any(|o| o.detail.contains("fk_integrity_write:lfo_id->LfoBank")));
    }

    #[test]
    fn host_proc_writes_roundtrip_copy_fill_and_modular_calls_prove_and_run() {
        let spec_src = r#"
            (host_spec codec_write_test
              (table EncoderStats (cap 8)
                (field frames_out u32 (class hot))
                (field bytes_out  u32 (class cold)))
              (context io_worker (forbid alloc lock syscall))
              (single_owner
                (target EncoderStats)

                ;; 1. Proves bit-exact BE+LE 14-byte wire header round-trip for ALL 2^112 (magic, seq, ts64)!
                (proc write_wire_hdr_14b
                  (ctx io_worker)
                  (params (out (mut_slice u8 out_cap)) (out_cap u32) (magic u16) (seq u32) (ts64 u64))
                  (returns u32)
                  (requires { out_cap >= 14 })
                  (ensures  { result == 14
                              && read_u16_be(out, 0) == magic
                              && read_u32_le(out, 2) == seq
                              && read_u64_le(out, 6) == ts64 })
                  (write_u16_be out 0 magic)
                  (write_u32_le out 2 seq)
                  (write_u64_le out 6 ts64)
                  (return 14))

                ;; 2. Void procedure zeroing/filling typed `mut_slice i32` + setting element
                (proc init_seg_widths
                  (ctx io_worker)
                  (params (segs (mut_slice i32 n_segs)) (n_segs u32) (head_w i32))
                  (returns void)
                  (requires { n_segs >= 1 })
                  (fill_slice segs 0 n_segs 0)
                  (set_slice segs 0 head_w))

                ;; 3. Modular caller chaining `write_wire_hdr_14b` + `copy_slice` + `fill_slice` + `init_seg_widths`
                (proc encode_full_packet
                  (ctx io_worker)
                  (write frames_out bytes_out)
                  (params
                    (out (mut_slice u8 out_cap)) (out_cap u32)
                    (pay (slice u8 pay_len)) (pay_len u32)
                    (segs (mut_slice i32 n_segs)) (n_segs u32)
                    (chan u32) (seq u32))
                  (returns u32)
                  (requires { chan < 8 && n_segs >= 2 && out_cap >= 18 && pay_len <= out_cap - 18 })
                  (ensures  { result == 18 + pay_len && result <= out_cap })
                  (call init_seg_widths segs n_segs 42)
                  (set_slice segs 1 { segs[0] + 8 })
                  (var pos u32 { write_wire_hdr_14b(out, out_cap, 0x4552, seq, 0x0102030405060708) })
                  (copy_slice out pos pay 0 pay_len)
                  (set_var pos { pos + pay_len })
                  (fill_slice out pos 4 0xAA)
                  (set_var pos { pos + 4 })
                  (set_col frames_out chan { frames_out[chan] + 1 })
                  (set_col bytes_out  chan pos)
                  (return pos))))
        "#;
        let hspec = load_host_spec_sexp(spec_src).expect("parse codec_write_test");
        validate_host_spec_and_schedule(&hspec, None).expect("validate codec_write_test");
        let rep = prove_host_protocol_smt(&hspec).expect("prove codec_write_test");
        assert!(rep.all_proved, "expected write/roundtrip/modular procs proved: {rep:?}");

        let sched = load_host_schedule_sexp("(host_schedule s (layout EncoderStats (mode soa)))").unwrap();
        let hdr = host_proto_c::emit_host_protocol_c11_header(&hspec, &sched);

        let tmp_dir = std::env::temp_dir().join(format!("erminea_write_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);
        fs::write(tmp_dir.join("codec_host.h"), &hdr).unwrap();
        let driver = r#"
            #include <assert.h>
            #include <stdio.h>
            #include <string.h>
            #include "codec_host.h"
            int main(void) {
                EncoderStats st;
                codec_write_test_init(&st);
                uint8_t out[64];
                memset(out, 0, sizeof(out));
                const uint8_t pay[5] = { 10, 20, 30, 40, 50 };
                int32_t segs[4] = { -1, -1, -1, -1 };
                uint32_t n = codec_write_test_proc_encode_full_packet(&st, out, 64u, pay, 5u, segs, 4u, 2u, 0xCAFEBABEu);
                assert(n == 23u);
                /* Big-endian magic 0x4552 -> 0x45, 0x52 */
                assert(out[0] == 0x45u && out[1] == 0x52u);
                assert(erminea_read_u32_le(out, 2u) == 0xCAFEBABEu);
                assert(erminea_read_u64_le(out, 6u) == 0x0102030405060708ull);
                assert(memcmp(out + 14, pay, 5) == 0);
                assert(out[19] == 0xAAu && out[22] == 0xAAu);
                assert(segs[0] == 42 && segs[1] == 50 && segs[2] == 0 && segs[3] == 0);
                assert(EncoderStats_get_frames_out(&st, 2u) == 1u);
                assert(EncoderStats_get_bytes_out(&st, 2u) == 23u);
                printf("write_ok=%u\n", n);
                return 0;
            }
        "#;
        let c_path = tmp_dir.join("driver.c");
        let bin_path = tmp_dir.join("driver_bin");
        fs::write(&c_path, driver).unwrap();
        let st = std::process::Command::new("clang")
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
            .arg(&tmp_dir)
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .status()
            .unwrap();
        assert!(st.success());
        let out = std::process::Command::new(&bin_path).output().unwrap();
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "write_ok=23");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn host_proc_bitwuzla_catches_overlapping_serializer_fields_copy_overflow_and_bad_call() {
        // 1. Overlapping field offset bug: `seq` (4B at offset 2..6) clobbered by `ts64` written at offset 4..12!
        let overlap_bug = r#"
            (host_spec bug_overlap
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad_hdr
                  (ctx c)
                  (params (out (mut_slice u8 cap)) (cap u32) (seq u32) (ts64 u64))
                  (returns void)
                  (requires { cap >= 12 })
                  (ensures  { read_u32_le(out, 2) == seq && read_u64_le(out, 4) == ts64 })
                  (write_u32_le out 2 seq)
                  (write_u64_le out 4 ts64))))
        "#;
        let r1 = prove_host_protocol_smt(&load_host_spec_sexp(overlap_bug).unwrap()).unwrap();
        assert!(!r1.all_proved);
        assert!(r1.obligations.iter().any(|o| o.detail.contains("ensures_postcondition")));

        // 2. `copy_slice` destination overflow (`dst_off + pay_len` exceeds `out_cap` by 1 byte)
        let copy_oob = r#"
            (host_spec bug_copy_oob
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad_copy
                  (ctx c)
                  (params (out (mut_slice u8 out_cap)) (out_cap u32) (src (slice u8 slen)) (slen u32))
                  (returns void)
                  (requires { out_cap >= 13 && slen <= out_cap - 13 })
                  (copy_slice out 14 src 0 slen))))
        "#;
        let r2 = prove_host_protocol_smt(&load_host_spec_sexp(copy_oob).unwrap()).unwrap();
        assert!(!r2.all_proved);
        assert!(r2.obligations.iter().any(|o| o.detail.contains("copy_slice_dst_bounds:out")));

        // 3. Modular call violating callee's `requires` precondition
        let bad_call = r#"
            (host_spec bug_call_req
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc write_hdr (ctx c) (params (out (mut_slice u8 cap)) (cap u32)) (returns void)
                  (requires { cap >= 16 })
                  (write_u64_le out 8 0))
                (proc caller (ctx c) (params (out (mut_slice u8 cap)) (cap u32)) (returns void)
                  (requires { cap >= 15 })
                  (call write_hdr out cap))))
        "#;
        let r3 = prove_host_protocol_smt(&load_host_spec_sexp(bad_call).unwrap()).unwrap();
        assert!(!r3.all_proved);
        assert!(r3.obligations.iter().any(|o| o.detail.contains("call_requires:write_hdr")));
    }

    #[test]
    fn host_proc_out_scalar_multi_output_and_forwarding_prove_and_run_c11() {
        let spec_src = r#"
            (host_spec out_demo
              (table Regs (cap 16) (field val u32))
              (context rt (forbid alloc lock syscall))
              (single_owner (target Regs)
                ;; Callee writes three `(out ...)` parameters and returns status flag (1 = ok, 0 = short)
                (proc parse_u16_u32
                  (ctx rt)
                  (params
                    (pkt (slice u8 len))
                    (len u32)
                    (pos u32)
                    (tag_out (out u16))
                    (pay_out (out u32))
                    (next_pos (out u32)))
                  (returns u32)
                  (requires { pos <= len })
                  (ensures {
                    (result == 0 && next_pos == pos)
                    || (result == 1 && next_pos == pos + 6 && next_pos <= len)
                  })
                  (set_out tag_out 0)
                  (set_out pay_out 0)
                  (set_out next_pos pos)
                  (when { len - pos < 6 }
                    (return 0))
                  (set_out tag_out { read_u16_le(pkt, pos) })
                  (set_out pay_out { read_u32_le(pkt, pos + 2) })
                  (set_out next_pos { pos + 6 })
                  (return 1))

                ;; Caller passes mutable `var`s and forwards its own `(out u32)` cursor `end_pos`!
                (proc parse_pair_sum
                  (ctx rt)
                  (params
                    (pkt (slice u8 len))
                    (len u32)
                    (sum_out (out u32))
                    (end_pos (out u32)))
                  (returns u32)
                  (ensures { end_pos <= len })
                  (var tag1 u16 0)
                  (var pay1 u32 0)
                  (var cur u32 0)
                  (let st1 u32 { parse_u16_u32(pkt, len, 0, tag1, pay1, cur) })
                  (when { st1 == 0 }
                    (set_out sum_out 0)
                    (set_out end_pos cur)
                    (return 0))
                  (var tag2 u16 0)
                  (var pay2 u32 0)
                  (let st2 u32 { parse_u16_u32(pkt, len, cur, tag2, pay2, end_pos) })
                  (when { st2 == 0 }
                    (set_out sum_out pay1)
                    (return 1))
                  (set_out sum_out { pay1 + pay2 })
                  (return 2))))
        "#;
        let sched_src = "(host_schedule out_demo_aos (layout Regs (mode aos)))";
        let spec = load_host_spec_sexp(spec_src).unwrap();
        let sched = load_host_schedule_sexp(sched_src).unwrap();
        validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

        let rep = prove_host_protocol_smt(&spec).unwrap();
        assert!(rep.all_proved, "Bitwuzla proof failed: {:?}", rep.obligations);

        let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
        assert!(hdr.contains("uint16_t * restrict _out_tag_out"));
        assert!(hdr.contains("uint32_t * restrict _out_end_pos"));

        let tmp_dir = std::env::temp_dir().join(format!("erminea_out_c11_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        fs::write(tmp_dir.join("out_demo.h"), &hdr).unwrap();

        let driver = r#"
            #include <assert.h>
            #include <stdio.h>
            #include "out_demo.h"
            int main(void) {
                Regs r;
                out_demo_init(&r);
                const uint8_t pkt[12] = {
                    0x11, 0x22,  100, 0, 0, 0,
                    0x33, 0x44,  250, 0, 0, 0
                };
                uint32_t sum = 0, endp = 0;
                uint32_t cnt = out_demo_proc_parse_pair_sum(&r, pkt, 12u, &sum, &endp);
                assert(cnt == 2u && sum == 350u && endp == 12u);

                uint32_t sum_partial = 999u, end_partial = 999u;
                uint32_t cnt2 = out_demo_proc_parse_pair_sum(&r, pkt, 8u, &sum_partial, &end_partial);
                assert(cnt2 == 1u && sum_partial == 100u && end_partial == 6u);
                printf("out_ok=%u:%u\n", sum, endp);
                return 0;
            }
        "#;
        let c_path = tmp_dir.join("driver.c");
        let bin_path = tmp_dir.join("driver_bin");
        fs::write(&c_path, driver).unwrap();
        let st = std::process::Command::new("clang")
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
            .arg(&tmp_dir)
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .status()
            .unwrap();
        assert!(st.success());
        let out = std::process::Command::new(&bin_path).output().unwrap();
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "out_ok=350:12");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn host_proc_catches_uninitialized_out_early_return_read_before_write_and_aliasing() {
        // 1. Forgot `set_out` on early error return -> Bitwuzla catches `out_uninitialized_on_return:val_out`
        let early_ret_bug = r#"
            (host_spec bug_out_ret
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad_early (ctx c) (params (flag u32) (val_out (out u32))) (returns u32)
                  (when { flag == 0 }
                    (return 0))
                  (set_out val_out 42)
                  (return 1))))
        "#;
        let r1 = prove_host_protocol_smt(&load_host_spec_sexp(early_ret_bug).unwrap()).unwrap();
        assert!(!r1.all_proved);
        assert!(r1
            .obligations
            .iter()
            .any(|o| !o.proved && o.detail.contains("out_uninitialized_on_return:val_out")));

        // 2. Reading `(out ...)` before initializing it -> Bitwuzla catches `out_read_uninitialized:acc_out`
        let read_uninit_bug = r#"
            (host_spec bug_out_read
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc bad_read (ctx c) (params (acc_out (out u32))) (returns void)
                  (set_out acc_out { acc_out + 1 }))))
        "#;
        let r2 = prove_host_protocol_smt(&load_host_spec_sexp(read_uninit_bug).unwrap()).unwrap();
        assert!(!r2.all_proved);
        assert!(r2
            .obligations
            .iter()
            .any(|o| !o.proved && o.detail.contains("out_read_uninitialized:acc_out")));

        // 3. Passing the same `var` to two `(out ...)` slots violates C11 `restrict` non-aliasing
        let alias_bug = r#"
            (host_spec bug_out_alias
              (table T (cap 4) (field x u32))
              (context c (forbid alloc))
              (single_owner (target T)
                (proc two_outs (ctx c) (params (a (out u32)) (b (out u32))) (returns void)
                  (set_out a 1)
                  (set_out b 2))
                (proc caller (ctx c) (params) (returns u32)
                  (var same u32 0)
                  (call two_outs same same)
                  (return same))))
        "#;
        let err = load_host_spec_sexp(alias_bug).unwrap_err();
        assert!(
            err.contains("RestrictAliasingViolation"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn proc_schedule_roundtrip_pragmas_and_stage2_autotune_work() {
        let spec_src = r#"
            (host_spec loop_sched_demo
              (table Slots (cap 64) (field tag u32) (field hits u32))
              (context rt (forbid alloc lock syscall))
              (single_owner (target Slots)
                (proc find_tag (ctx rt) (read tag) (params (needle u32)) (returns u32)
                  (for i 0 8
                    (when { tag[i] == needle }
                      (return i)))
                  (return 4294967295))
                (proc clear_hits (ctx rt) (write hits) (params) (returns void)
                  (for i 0 64
                    (set_col hits i 0)))))
        "#;
        let sched_src = r#"
            (host_schedule loop_sched_tuned
              (layout Slots (mode soa))
              (proc_schedule find_tag   (unroll 4) (vectorize off))
              (proc_schedule clear_hits (unroll 8) (vectorize force)))
        "#;
        let spec = load_host_spec_sexp(spec_src).unwrap();
        let sched = load_host_schedule_sexp(sched_src).unwrap();
        validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

        let roundtrip = load_host_schedule_sexp(&sched.to_sexp_string()).unwrap();
        assert_eq!(roundtrip, sched);

        let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
        assert!(hdr.contains("#pragma clang loop vectorize(disable)"));
        assert!(hdr.contains("#pragma clang loop unroll_count(4)"));
        assert!(hdr.contains("#pragma clang loop vectorize(enable)"));
        assert!(hdr.contains("#pragma clang loop interleave_count(8)"));

        let s1 = erminea_spec::host_proto::synthesize_candidate_host_schedules(&spec);
        let variants = erminea_spec::host_proto::synthesize_proc_loop_schedule_variants(&spec, &s1[0]);
        assert_eq!(variants.len(), 3);
        let meas = host_autotune::benchmark_candidates_synthetic(&spec, &variants, 1).unwrap();
        assert_eq!(meas.len(), 3);
        assert_eq!(meas[0].checksum, meas[1].checksum);
        assert_eq!(meas[1].checksum, meas[2].checksum);
    }

    #[test]
    fn erminea_init_scaffolds_proves_compiles_and_runs_cleanly() {
        let tmp_dir = std::env::temp_dir().join(format!("erminea_init_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let created = init_proj::scaffold_erminea_project(&tmp_dir, "packet_cache", false).unwrap();
        assert_eq!(created.len(), 5);

        let spec_src = fs::read_to_string(tmp_dir.join("spec/packet_cache.spec.ermn")).unwrap();
        let sched_src = fs::read_to_string(tmp_dir.join("spec/packet_cache.sched.ermn")).unwrap();
        let spec = load_host_spec_sexp(&spec_src).unwrap();
        let sched = load_host_schedule_sexp(&sched_src).unwrap();
        validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

        let rep = prove_host_protocol_smt(&spec).unwrap();
        assert!(rep.all_proved, "init template proof failed: {:?}", rep.obligations);

        let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
        fs::write(tmp_dir.join("generated/packet_cache_host.h"), &hdr).unwrap();

        let bin_path = tmp_dir.join("build_app");
        let st = std::process::Command::new("clang")
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(tmp_dir.join("src/main.c"))
            .arg("-o")
            .arg(&bin_path)
            .status()
            .unwrap();
        assert!(st.success());

        let out_test = std::process::Command::new(&bin_path).output().unwrap();
        assert!(out_test.status.success());
        assert!(String::from_utf8_lossy(&out_test.stdout).contains("[OK] packet_cache"));

        let out_bench = std::process::Command::new(&bin_path).arg("--bench").output().unwrap();
        assert!(out_bench.status.success());
        let bench_str = String::from_utf8_lossy(&out_bench.stdout);
        assert!(bench_str.contains("lookup_and_decay_us="));
        assert!(bench_str.contains("erminea_bench_sink="));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn char_literals_named_consts_and_slice_string_predicates_prove_and_run_c11() {
        let spec_src = r#"
            (host_spec readable_spec_demo
              (table ParserSt (cap 1) (field state u8))
              (const PROTO_NONE  u8 0)
              (const PROTO_FILE  u8 1)
              (const PROTO_KITTY u8 { PROTO_FILE + 1 })
              (const ASCII_ESC   u8 '')
              (context c (forbid alloc lock syscall))
              (single_owner (target ParserSt)
                (const ACT_SPLIT_RIGHT u8 2)
                (proc classify_uri_and_cmd
                  (ctx c)
                  (params
                    (raw (slice u8 len)) (len u32)
                    (cmd (slice u8 clen)) (clen u32)
                    (out_proto (out u8))
                    (out_act (out u8)))
                  (returns u8)
                  (requires { len <= 4096 && clen <= 4096 })
                  (ensures  { result <= 1 && out_proto <= PROTO_KITTY && out_act <= ACT_SPLIT_RIGHT })
                  (set_out out_proto PROTO_NONE)
                  (set_out out_act 0)
                  (when { len >= 2 && raw[0] == ASCII_ESC && raw[1] == '[' }
                    (return 0))
                  (if_stmt { starts_with(raw, 0, "file://") }
                    (then (set_out out_proto PROTO_FILE))
                    (else
                      (when { starts_with_ci(raw, 0, "Kitty-Shell-Cwd://") }
                        (set_out out_proto PROTO_KITTY))))
                  (when { eq_ascii_ci(cmd, 0, clen, "split_right") || eq_bytes(cmd, 0, clen, "vsplit") }
                    (set_out out_act ACT_SPLIT_RIGHT)
                    (return 1))
                  (return 0))))
        "#;
        // 1. Canonical S-expression round-trip
        let canon = erminea_spec::sexp::parse_sexp_single(spec_src)
            .unwrap()
            .to_canonical_string();
        let spec = load_host_spec_sexp(&canon).unwrap();
        let sched = load_host_schedule_sexp("(host_schedule s (layout ParserSt (mode aos)))").unwrap();
        validate_host_spec_and_schedule(&spec, Some(&sched)).unwrap();

        // 2. Bitwuzla SMT proof
        let rep = prove_host_protocol_smt(&spec).unwrap();
        assert!(rep.all_proved, "proof failed: {:?}", rep.obligations);

        // 3. Negative soundness check: claiming `"file://"` yields `out_proto == PROTO_KITTY` MUST fail!
        let bad_src = spec_src.replace(
            "out_proto <= PROTO_KITTY",
            r#"(starts_with(raw, 0, "file://") ==> out_proto == PROTO_KITTY)"#,
        );
        let bad_spec = load_host_spec_sexp(&bad_src).unwrap();
        let bad_rep = prove_host_protocol_smt(&bad_spec).unwrap();
        assert!(!bad_rep.all_proved, "false string predicate postcondition must be rejected");

        // 4. C11 emission + `#define` export + execution
        let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
        assert!(hdr.contains("#define READABLE_SPEC_DEMO_PROTO_KITTY ((uint8_t)2u)"));
        assert!(hdr.contains("#define READABLE_SPEC_DEMO_ACT_SPLIT_RIGHT ((uint8_t)2u)"));

        let tmp_dir = std::env::temp_dir().join(format!("erminea_readable_spec_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        fs::write(tmp_dir.join("gen.h"), &hdr).unwrap();
        let c_main = r#"
            #include "gen.h"
            #include <assert.h>
            int main(void) {
                uint8_t proto = 99, act = 99;
                const uint8_t u1[] = "file://localhost/tmp";
                const uint8_t c1[] = "Split_Right";
                assert(readable_spec_demo_proc_classify_uri_and_cmd(
                    NULL, u1, sizeof(u1) - 1u, c1, sizeof(c1) - 1u, &proto, &act) == 1u);
                assert(proto == READABLE_SPEC_DEMO_PROTO_FILE);
                assert(act == READABLE_SPEC_DEMO_ACT_SPLIT_RIGHT);

                const uint8_t u2[] = "KITTY-SHELL-CWD://host/work";
                const uint8_t c2[] = "vsplit";
                assert(readable_spec_demo_proc_classify_uri_and_cmd(
                    NULL, u2, sizeof(u2) - 1u, c2, sizeof(c2) - 1u, &proto, &act) == 1u);
                assert(proto == READABLE_SPEC_DEMO_PROTO_KITTY);
                assert(act == READABLE_SPEC_DEMO_ACT_SPLIT_RIGHT);

                const uint8_t csi[] = "[31m";
                assert(readable_spec_demo_proc_classify_uri_and_cmd(
                    NULL, csi, sizeof(csi) - 1u, c2, sizeof(c2) - 1u, &proto, &act) == 0u);
                assert(proto == READABLE_SPEC_DEMO_PROTO_NONE && act == 0u);
                return 0;
            }
        "#;
        fs::write(tmp_dir.join("main.c"), c_main).unwrap();
        let bin = tmp_dir.join("app");
        let st = std::process::Command::new("clang")
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(tmp_dir.join("main.c"))
            .arg("-o")
            .arg(&bin)
            .status()
            .unwrap();
        assert!(st.success());
        assert!(std::process::Command::new(&bin).status().unwrap().success());
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
