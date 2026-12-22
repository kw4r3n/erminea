//! Host-Layer Silicon Layout & Loop Autotuner (`erminea autotune-host`):
//! 1. Stage 1 (Physical Memory Layout): Synthesizes candidate physical column-group schedules
//!    (`aos`, `soa`, `hot/cold` splits, pass/proc-affinity equivalence clusters, and primary-read
//!    fusion) directly from `.spec.ermn`.
//! 2. Stage 2 (Procedure Loop Schedule): Synthesizes `(proc_schedule <proc> (unroll K) (vectorize ...))`
//!    variants (`u2_auto`, `u4_split_simd`, `u8_ilp`) on top of the Stage-1 layout winner when
//!    bounded `for` loops are present (`O(L + P)` search complexity).
//! 3. Verifies every candidate with static pin/capability checks + Bitwuzla `QF_BV`/`QF_ABVFP` proofs,
//!    benchmarks via an auto-generated `clang -O2 -march=native` C11 harness OR against a live app
//!    (`--header-out` + `--build-cmd` + `--bench-cmd` + `--metric`), checks checksum invariance,
//!    and emits the empirically fastest `.sched.ermn` (and C11 header).

use erminea_ir::host_proc_c::proc_touched_foreign_tables;
use erminea_ir::host_proto_c::emit_host_protocol_c11_header;
use crate::prove_host_protocol_smt;
use erminea_spec::ast::ColDomain;
use erminea_spec::host_proc::{ProcParamTy, ProcRetTy};
use erminea_spec::host_proto::{
    load_host_spec_from_path, synthesize_candidate_host_schedules,
    synthesize_proc_loop_schedule_variants, validate_host_spec_and_schedule, HostFieldTy,
    HostScalarTy, HostScheduleDef, HostSingleOwnerDef, HostSpecModule,
};
use erminea_spec::json::{to_json_pretty, JsonValue};
use erminea_spec::json_val;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use std::sync::atomic::{AtomicU64, Ordering};

static HOST_AUTOTUNE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct HostCandidateMeasurement {
    pub schedule: HostScheduleDef,
    pub median_score: f64,
    pub iqr_score: f64,
    pub unit: String,
    pub checksum: Option<u64>,
}

fn emit_autotune_host_error(json_mode: bool, msg: &str) {
    if json_mode {
        println!(
            "{}",
            to_json_pretty(&json_val!({
                "ok": false,
                "error": msg,
            }))
        );
    } else {
        eprintln!("{msg}");
    }
}

fn reject_spec_overwrite(path_str: &str) -> Result<(), String> {
    if let Some(fname) = Path::new(path_str).file_name().and_then(|s| s.to_str()) {
        if fname.to_ascii_lowercase().contains(".spec.") {
            return Err(format!("refusing to overwrite spec file `{path_str}`"));
        }
    }
    Ok(())
}

fn reject_source_overwrite(path_str: &str) -> Result<(), String> {
    let lower = path_str.to_ascii_lowercase();
    if lower.contains(".spec.") || lower.ends_with(".ermn") || lower.ends_with(".sexp") {
        return Err(format!(
            "refusing to emit generated header over source/spec path `{path_str}`"
        ));
    }
    Ok(())
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn run_autotune_host_cmd(args: &[String]) -> i32 {
    let json_mode = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: erminea autotune-host <host.spec.ermn> [--out best.sched.ermn] [--trials N] [--no-loop-tune] [--header-out out.h [--build-cmd \"<cmd>\"] --bench-cmd \"<cmd>\" --metric k1[,k2,...]] [--json]"
        );
        return 0;
    }

    let mut spec_path_opt: Option<&str> = None;
    let mut out_sched_path: Option<&str> = None;
    let mut header_out_path: Option<&str> = None;
    let mut build_cmd: Option<&str> = None;
    let mut bench_cmd: Option<&str> = None;
    let mut metric_keys: Vec<String> = Vec::new();
    let mut trials: usize = 5;
    let mut loop_tune: bool = true;

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    emit_autotune_host_error(json_mode, "missing path after `--out`");
                    return 1;
                };
                out_sched_path = Some(v.as_str());
            }
            "--header-out" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    emit_autotune_host_error(json_mode, "missing path after `--header-out`");
                    return 1;
                };
                header_out_path = Some(v.as_str());
            }
            "--build-cmd" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    emit_autotune_host_error(json_mode, "missing command after `--build-cmd`");
                    return 1;
                };
                build_cmd = Some(v.as_str());
            }
            "--bench-cmd" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    emit_autotune_host_error(json_mode, "missing command after `--bench-cmd`");
                    return 1;
                };
                bench_cmd = Some(v.as_str());
            }
            "--metric" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    emit_autotune_host_error(json_mode, "missing key(s) after `--metric`");
                    return 1;
                };
                metric_keys = v
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
            }
            "--trials" => {
                idx += 1;
                let Some(v) = args.get(idx).and_then(|s| s.parse::<usize>().ok()) else {
                    emit_autotune_host_error(
                        json_mode,
                        "expected integer in [1, 31] after `--trials`",
                    );
                    return 1;
                };
                if !(1..=31).contains(&v) {
                    emit_autotune_host_error(
                        json_mode,
                        &format!("`--trials` ({v}) must be in [1, 31]"),
                    );
                    return 1;
                }
                trials = v;
            }
            "--no-loop-tune" => {
                loop_tune = false;
            }
            "--json" => {}
            other if other.starts_with('-') => {
                emit_autotune_host_error(
                    json_mode,
                    &format!("unknown option `{other}` in `erminea autotune-host`"),
                );
                return 1;
            }
            pos => {
                if spec_path_opt.is_some() {
                    emit_autotune_host_error(
                        json_mode,
                        &format!("unexpected extra positional argument `{pos}` in `erminea autotune-host`"),
                    );
                    return 1;
                }
                spec_path_opt = Some(pos);
            }
        }
        idx += 1;
    }
    let Some(spec_path) = spec_path_opt else {
        emit_autotune_host_error(
            json_mode,
            "Usage: erminea autotune-host <host.spec.ermn> [--out best.sched.ermn] [--trials N] [--no-loop-tune] [--header-out out.h [--build-cmd \"<cmd>\"] --bench-cmd \"<cmd>\" --metric k1[,k2,...]] [--json]",
        );
        return 1;
    };

    if let Some(out_p) = out_sched_path {
        if let Err(e) = reject_spec_overwrite(out_p) {
            emit_autotune_host_error(json_mode, &e);
            return 1;
        }
    }
    if let Some(hdr_p) = header_out_path {
        if let Err(e) = reject_source_overwrite(hdr_p) {
            emit_autotune_host_error(json_mode, &e);
            return 1;
        }
    }
    if bench_cmd.is_some() && (header_out_path.is_none() || metric_keys.is_empty()) {
        emit_autotune_host_error(
            json_mode,
            "`--bench-cmd` requires both `--header-out <out.h>` and `--metric <key>`",
        );
        return 1;
    }

    let spec = match load_host_spec_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            emit_autotune_host_error(json_mode, &format!("spec error in `{spec_path}`: {e}"));
            return 1;
        }
    };
    if let Err(e) = validate_host_spec_and_schedule(&spec, None) {
        emit_autotune_host_error(
            json_mode,
            &format!("spec validation error in `{spec_path}`: {e}"),
        );
        return 1;
    }

    let rep = match prove_host_protocol_smt(&spec) {
        Ok(r) => r,
        Err(e) => {
            emit_autotune_host_error(json_mode, &format!("Bitwuzla verification error: {e}"));
            return 1;
        }
    };
    if !rep.all_proved {
        emit_autotune_host_error(
            json_mode,
            &format!(
                "[ABORT] host_spec `{}` failed formal Bitwuzla proof",
                spec.name
            ),
        );
        return 1;
    }

    let candidates = synthesize_candidate_host_schedules(&spec);
    if candidates.is_empty() {
        emit_autotune_host_error(
            json_mode,
            &format!(
                "no valid candidate schedules synthesized for `{}`",
                spec.name
            ),
        );
        return 1;
    }

    let tuned_table = candidates
        .first()
        .map(|c| c.table_name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(spec.table.name.as_str());
    if !json_mode {
        println!(
            "[AUTOTUNE-HOST STAGE 1] spec=`{}` table=`{}` | Bitwuzla proved ({:.2} ms) | {} candidate layouts x {} trials",
            spec.name,
            tuned_table,
            rep.total_solver_ms,
            candidates.len(),
            trials
        );
    }

    let run_stage = |cands: &[HostScheduleDef]| -> Result<Vec<HostCandidateMeasurement>, String> {
        if let (Some(hdr_out), Some(cmd)) = (header_out_path, bench_cmd) {
            benchmark_candidates_external(&spec, cands, hdr_out, build_cmd, cmd, &metric_keys, trials)
        } else {
            benchmark_candidates_synthetic(&spec, cands, trials)
        }
    };
    let check_checksum = |ref_chk: Option<u64>, ref_name: &str, cands: &[HostCandidateMeasurement], stage: &str| -> Result<(), String> {
        if let Some(expected_chk) = ref_chk {
            for r in cands {
                if let Some(c) = r.checksum {
                    if c != expected_chk {
                        return Err(format!(
                            "[ABORT] {stage}checksum mismatch between `{ref_name}` (0x{expected_chk:x}) and `{}` (0x{c:x})",
                            r.schedule.name
                        ));
                    }
                }
            }
        }
        Ok(())
    };
    let report_stage = |ranked: &[HostCandidateMeasurement], aos_base: f64, is_stage2: bool, winner_badge: &str| -> Vec<JsonValue> {
        let mut out = Vec::with_capacity(ranked.len());
        for (rank, r) in ranked.iter().enumerate() {
            let speedup = if r.median_score > 0.0 { aos_base / r.median_score } else { 1.0 };
            let badge = if rank == 0 { winner_badge } else { "      " };
            let desc = if is_stage2 { r.schedule.proc_summary_desc() } else { r.schedule.mode.summary_desc() };
            if !json_mode {
                println!(
                    "  [{badge}] #{:<2} {:<36} {:>9.2} ±{:<6.2} {:<4} ({:>5.2}x vs aos) | {desc}",
                    rank + 1, r.schedule.name, r.median_score, r.iqr_score, r.unit, speedup
                );
            }
            if is_stage2 {
                out.push(json_val!({
                    "rank": (rank + 1),
                    "name": r.schedule.name.as_str(),
                    "procs": desc,
                    "median_score": r.median_score,
                    "iqr_score": r.iqr_score,
                    "unit": r.unit.as_str(),
                    "speedup_vs_aos": speedup,
                }));
            } else {
                out.push(json_val!({
                    "rank": (rank + 1),
                    "name": r.schedule.name.as_str(),
                    "mode": desc,
                    "median_score": r.median_score,
                    "iqr_score": r.iqr_score,
                    "unit": r.unit.as_str(),
                    "speedup_vs_aos": speedup,
                }));
            }
        }
        out
    };

    let results = match run_stage(&candidates) {
        Ok(r) => r,
        Err(e) => {
            emit_autotune_host_error(json_mode, &format!("[AUTOTUNE-HOST ERROR] {e}"));
            return 1;
        }
    };
    let ref_chk = results.first().and_then(|r| r.checksum);
    if let Err(e) = check_checksum(ref_chk, &results[0].schedule.name, &results, "") {
        emit_autotune_host_error(json_mode, &e);
        return 1;
    }

    let aos_baseline = results
        .iter()
        .find(|r| r.schedule.mode.label() == "aos")
        .map(|r| r.median_score)
        .unwrap_or_else(|| results[0].median_score);

    let mut ranked = results.clone();
    ranked.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
    let stage1_json = report_stage(&ranked, aos_baseline, false, "LAYOUT");

    let stage1_winner = ranked[0].clone();
    let mut overall_winner = stage1_winner.clone();
    let mut stage2_json: Vec<JsonValue> = Vec::new();

    if loop_tune {
        let loop_variants =
            synthesize_proc_loop_schedule_variants(&spec, &stage1_winner.schedule);
        if !loop_variants.is_empty() {
            if !json_mode {
                println!(
                    "[AUTOTUNE-HOST STAGE 2] base_layout=`{}` | {} proc loop schedules x {} trials",
                    stage1_winner.schedule.name,
                    loop_variants.len(),
                    trials
                );
            }
            let s2_results = match run_stage(&loop_variants) {
                Ok(r) => r,
                Err(e) => {
                    emit_autotune_host_error(
                        json_mode,
                        &format!("[AUTOTUNE-HOST STAGE 2 ERROR] {e}"),
                    );
                    return 1;
                }
            };
            if let Err(e) = check_checksum(ref_chk, &stage1_winner.schedule.name, &s2_results, "Stage-2 ") {
                emit_autotune_host_error(json_mode, &e);
                return 1;
            }
            let mut s2_pool = Vec::with_capacity(1 + s2_results.len());
            s2_pool.push(stage1_winner);
            s2_pool.extend(s2_results);
            s2_pool.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
            stage2_json = report_stage(&s2_pool, aos_baseline, true, "WINNER");
            overall_winner = s2_pool[0].clone();
        }
    }

    if let Some(out_p) = out_sched_path {
        if let Some(parent) = Path::new(out_p).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(out_p, overall_winner.schedule.to_sexp_string()) {
            emit_autotune_host_error(
                json_mode,
                &format!("failed to write winning schedule `{out_p}`: {e}"),
            );
            return 1;
        }
        if !json_mode {
            println!(
                "[SAVED SCHEDULE] {} -> {}",
                overall_winner.schedule.name, out_p
            );
        }
    }
    if let Some(hdr_p) = header_out_path {
        let win_hdr = emit_host_protocol_c11_header(&spec, &overall_winner.schedule);
        if let Err(e) = fs::write(hdr_p, win_hdr) {
            emit_autotune_host_error(
                json_mode,
                &format!("failed to emit winning C11 header `{hdr_p}`: {e}"),
            );
            return 1;
        }
        if let Some(bcmd) = build_cmd {
            let bout = match Command::new("/bin/sh").arg("-c").arg(bcmd).output() {
                Ok(o) => o,
                Err(e) => {
                    emit_autotune_host_error(
                        json_mode,
                        &format!("failed spawning final `--build-cmd`: {e}"),
                    );
                    return 1;
                }
            };
            if !bout.status.success() {
                emit_autotune_host_error(
                    json_mode,
                    &format!(
                        "final `--build-cmd` failed for winning schedule `{}`:\n{}",
                        overall_winner.schedule.name,
                        String::from_utf8_lossy(&bout.stderr)
                    ),
                );
                return 1;
            }
        }
        if !json_mode {
            println!(
                "[EMITTED HEADER] {} -> {}",
                overall_winner.schedule.name, hdr_p
            );
        }
    }

    if json_mode {
        let win_speedup = if overall_winner.median_score > 0.0 {
            aos_baseline / overall_winner.median_score
        } else {
            1.0
        };
        let payload = json_val!({
            "ok": true,
            "spec": spec.name.as_str(),
            "table": tuned_table,
            "trials": trials,
            "aos_baseline_score": aos_baseline,
            "stage1_candidates": stage1_json,
            "stage2_candidates": stage2_json,
            "winner_schedule": overall_winner.schedule.name.as_str(),
            "winner_mode": overall_winner.schedule.mode.summary_desc(),
            "winner_score": overall_winner.median_score,
            "winner_iqr_score": overall_winner.iqr_score,
            "unit": overall_winner.unit.as_str(),
            "speedup_vs_aos": win_speedup,
            "saved_schedule_path": out_sched_path,
            "emitted_header_path": header_out_path,
        });
        println!("{}", to_json_pretty(&payload));
    }

    0
}

fn benchmark_candidates_external(
    spec: &HostSpecModule,
    candidates: &[HostScheduleDef],
    header_out: &str,
    build_cmd: Option<&str>,
    bench_cmd: &str,
    metric_keys: &[String],
    trials: usize,
) -> Result<Vec<HostCandidateMeasurement>, String> {
    reject_source_overwrite(header_out)?;
    let trials = trials.max(1);
    let mut out = Vec::with_capacity(candidates.len());
    let unit_str = metric_keys.join("+");

    for cand in candidates {
        validate_host_spec_and_schedule(spec, Some(cand))?;
        let hdr = emit_host_protocol_c11_header(spec, cand);
        if let Some(parent) = Path::new(header_out).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating dir `{parent:?}`: {e}"))?;
            }
        }
        fs::write(header_out, &hdr)
            .map_err(|e| format!("failed writing `{header_out}`: {e}"))?;

        if let Some(bcmd) = build_cmd {
            let bout = Command::new("/bin/sh")
                .arg("-c")
                .arg(bcmd)
                .output()
                .map_err(|e| format!("failed spawning `--build-cmd`: {e}"))?;
            if !bout.status.success() {
                return Err(format!(
                    "`--build-cmd` failed for schedule `{}`:\n{}",
                    cand.name,
                    String::from_utf8_lossy(&bout.stderr)
                ));
            }
        }

        let mut samples = Vec::with_capacity(trials);
        let mut last_chk = None;
        for _ in 0..trials {
            let output = Command::new("/bin/sh")
                .arg("-c")
                .arg(bench_cmd)
                .output()
                .map_err(|e| format!("failed spawning `--bench-cmd`: {e}"))?;
            if !output.status.success() {
                return Err(format!(
                    "`--bench-cmd` failed for schedule `{}`:\n{}",
                    cand.name,
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut sum = 0.0f64;
            for mk in metric_keys {
                let val = parse_metric_line(&stdout, mk).ok_or_else(|| {
                    format!(
                        "metric `{mk}=<num>` not found in `--bench-cmd` output for `{}`",
                        cand.name
                    )
                })?;
                sum += val;
            }
            if let Some(chk_v) = parse_metric_line(&stdout, "erminea_bench_sink") {
                last_chk = Some(chk_v as u64);
            }
            samples.push(sum);
        }
        let (med, iqr) = crate::median_and_iqr_f64(&mut samples);
        out.push(HostCandidateMeasurement {
            schedule: cand.clone(),
            median_score: med,
            iqr_score: iqr,
            unit: unit_str.clone(),
            checksum: last_chk,
        });
    }
    Ok(out)
}

fn parse_metric_line(stdout: &str, key: &str) -> Option<f64> {
    let prefix = format!("{key}=");
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(&prefix) {
            let tok = rest.split_whitespace().next().unwrap_or(rest);
            if let Ok(v) = tok.parse::<f64>() {
                return Some(v);
            }
        }
    }
    None
}

pub fn benchmark_candidates_synthetic(
    spec: &HostSpecModule,
    candidates: &[HostScheduleDef],
    trials: usize,
) -> Result<Vec<HostCandidateMeasurement>, String> {
    let trials = trials.max(1);
    let seq = HOST_AUTOTUNE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_autotune_host_{}_{}_{}",
        std::process::id(),
        seq,
        spec.name
    ));
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("failed to create temp dir `{tmp_dir:?}`: {e}"))?;
    let _tmp_guard = TempDirGuard(tmp_dir.clone());

    let bench_c_src = generate_synthetic_bench_c(spec)?;
    let c_path = tmp_dir.join("bench_driver.c");
    fs::write(&c_path, &bench_c_src)
        .map_err(|e| format!("failed writing `{c_path:?}`: {e}"))?;

    let mut out = Vec::with_capacity(candidates.len());
    for (ci, cand) in candidates.iter().enumerate() {
        validate_host_spec_and_schedule(spec, Some(cand))?;
        let hdr = emit_host_protocol_c11_header(spec, cand);
        let hdr_path = tmp_dir.join("candidate_host.h");
        fs::write(&hdr_path, &hdr)
            .map_err(|e| format!("failed writing `{hdr_path:?}`: {e}"))?;

        let bin_path: PathBuf = tmp_dir.join(format!("bench_bin_{ci}"));
        let status = Command::new("clang")
            .args([
                "-std=c11",
                "-O2",
                "-march=native",
                "-DNDEBUG",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
            ])
            .arg(&tmp_dir)
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .status()
            .map_err(|e| format!("failed invoking clang for `{}`: {e}", cand.name))?;
        if !status.success() {
            return Err(format!("clang compilation failed for candidate `{}`", cand.name));
        }

        let mut samples = Vec::with_capacity(trials);
        let mut chk_opt = None;
        for _ in 0..trials {
            let run_out = Command::new(&bin_path)
                .output()
                .map_err(|e| format!("failed running `{bin_path:?}`: {e}"))?;
            if !run_out.status.success() {
                return Err(format!("synthetic bench binary failed for `{}`", cand.name));
            }
            let stdout = String::from_utf8_lossy(&run_out.stdout);
            let us = parse_metric_line(&stdout, "synthetic_total_us")
                .ok_or_else(|| "missing `synthetic_total_us`".to_string())?;
            if let Some(chk_str) = stdout
                .lines()
                .find_map(|l| l.trim().strip_prefix("checksum_u64="))
            {
                if let Ok(v) = chk_str.trim().parse::<u64>() {
                    chk_opt = Some(v);
                }
            }
            samples.push(us);
        }
        let (med, iqr) = crate::median_and_iqr_f64(&mut samples);
        out.push(HostCandidateMeasurement {
            schedule: cand.clone(),
            median_score: med,
            iqr_score: iqr,
            unit: "us".to_string(),
            checksum: chk_opt,
        });
    }

    Ok(out)
}

fn c_cast_from_u32(s: HostScalarTy, expr: &str) -> String {
    match s {
        HostScalarTy::U8 => format!("(uint8_t)({expr})"),
        HostScalarTy::U16 => format!("(uint16_t)({expr})"),
        HostScalarTy::I16 => format!("(int16_t)({expr})"),
        HostScalarTy::U32 => format!("(uint32_t)({expr})"),
        HostScalarTy::U64 => format!("(uint64_t)({expr})"),
        HostScalarTy::I32 => format!("(int32_t)({expr})"),
        HostScalarTy::F32 => format!("((float)(({expr}) & 0xFFFu) * 0.00025f)"),
    }
}

fn c_cast_to_u64(s: HostScalarTy, expr: &str) -> String {
    match s {
        HostScalarTy::F32 => format!("erminea_f32_bits_u64({expr})"),
        _ => format!("(uint64_t)({expr})"),
    }
}

fn generate_synthetic_bench_c(spec: &HostSpecModule) -> Result<String, String> {
    if let Some(so) = &spec.single_owner {
        return generate_single_owner_synthetic_c(spec, so);
    }
    generate_protocol_synthetic_c(spec)
}

fn c_domain_wrap(raw_expr: &str, domain: Option<&ColDomain>) -> String {
    match domain {
        Some(ColDomain::Enum { variants, .. }) if !variants.is_empty() => {
            format!("(({raw_expr}) % {}u)", variants.len())
        }
        Some(ColDomain::Bitflags { all_mask, .. }) => {
            format!("(({raw_expr}) & 0x{all_mask:x}u)")
        }
        _ => raw_expr.to_string(),
    }
}

fn generate_single_owner_synthetic_c(
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
) -> Result<String, String> {
    let has_tbl = so.has_target_table();
    let prefix = &spec.name;
    let so_tbl = spec.find_table(&so.target_table).unwrap_or(&spec.table);
    let init_prefix = if spec
        .protocol
        .as_ref()
        .is_some_and(|p| p.target_table != so.target_table)
    {
        so_tbl.name.as_str()
    } else {
        prefix.as_str()
    };
    let tname = &so_tbl.name;
    let n_elems = if so_tbl.dynamic_cap {
        38400usize
    } else {
        so_tbl.cap.max(1)
    };
    let iters = (4_000_000usize / n_elems.max(1)).clamp(50, 4000);

    let mut c = String::with_capacity(8192);
    c.push_str("#define _POSIX_C_SOURCE 200809L\n");
    c.push_str("#include <stdio.h>\n#include <string.h>\n#include <time.h>\n#include \"candidate_host.h\"\n\n");
    c.push_str("static inline uint64_t now_ns(void) {\n");
    c.push_str("    struct timespec ts;\n    clock_gettime(CLOCK_MONOTONIC, &ts);\n");
    c.push_str("    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;\n}\n\n");

    let proto_extra_tbl = spec
        .protocol
        .as_ref()
        .and_then(|p| spec.find_table(&p.target_table))
        .filter(|pt| !has_tbl || pt.name != so_tbl.name);
    if has_tbl {
        let _ = writeln!(c, "static {tname} g_tbl;");
    }
    if let Some(pt) = proto_extra_tbl {
        let _ = writeln!(c, "static {} g_ring;", pt.name);
    }
    for ft in &spec.foreign_tables {
        let _ = writeln!(c, "static {} g_fk_{};", ft.name, ft.name);
    }

    c.push_str("int main(void) {\n");
    if has_tbl {
        let _ = writeln!(c, "    {init_prefix}_init(&g_tbl);");
        if so_tbl.dynamic_cap {
            let _ = writeln!(
                c,
                "    if (!{init_prefix}_reserve(&g_tbl, {n_elems}u)) return 2;"
            );
        }
    }
    if proto_extra_tbl.is_some() {
        let _ = writeln!(c, "    {prefix}_init(&g_ring);");
    }
    for ft in &spec.foreign_tables {
        let _ = writeln!(c, "    {}_init(&g_fk_{});", ft.name, ft.name);
        let _ = writeln!(c, "    for (uint32_t j = 0u; j < {}u; ++j) {{", ft.cap);
        for (fi, ff) in ft.fields.iter().enumerate() {
            let val = c_cast_from_u32(ff.ty, &format!("j * {}u + {}u", fi * 11 + 5, fi + 1));
            let _ = writeln!(
                c,
                "        {}_set_{}(&g_fk_{}, j, {val});",
                ft.name, ff.name, ft.name
            );
        }
        c.push_str("    }\n");
    }

    if has_tbl {
        let _ = writeln!(c, "    for (uint32_t i = 0u; i < {n_elems}u; ++i) {{");
        for (fi, f) in so_tbl.fields.iter().enumerate() {
            if let HostFieldTy::Scalar(s) = f.ty {
                let raw_e = format!("i * {}u + {}u", fi * 13 + 7, fi + 3);
                let val = if let Some(ft_nm) = &f.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("(({raw_e}) % {ft_cap}u)")
                } else {
                    c_cast_from_u32(s, &c_domain_wrap(&raw_e, f.domain.as_ref()))
                };
                let _ = writeln!(c, "        {tname}_set_{}(&g_tbl, i, {val});", f.name);
            }
        }
        c.push_str("    }\n\n");
    }

    c.push_str("    volatile uint64_t sink = 0ull;\n");
    c.push_str("    const uint64_t t0 = now_ns();\n");
    let _ = writeln!(c, "    for (uint32_t it = 0u; it < {iters}u; ++it) {{");
    c.push_str("        uint64_t acc = (uint64_t)it;\n");

    for (pi, pass) in so.passes.iter().enumerate() {
        let vty = format!("{prefix}_{}_view_t", pass.name);
        let is_probe_like = !pass.reads.is_empty() && pass.writes.len() <= 1 && pi == 0;
        let _ = writeln!(c, "        {{");
        let _ = writeln!(
            c,
            "            const {vty} pv = {prefix}_begin_{}(&g_tbl);",
            pass.name
        );
        if is_probe_like {
            let probe_cnt = n_elems.min(4096);
            let _ = writeln!(
                c,
                "            for (uint32_t q = 0u; q < {probe_cnt}u; ++q) {{"
            );
            let _ = writeln!(
                c,
                "                const uint32_t idx = ((q * 2654435761u) + it * 17u) % {n_elems}u;"
            );
            for r in &pass.reads {
                let s = match so_tbl.find_field(r).unwrap().ty {
                    HostFieldTy::Scalar(sc) => sc,
                    _ => unreachable!(),
                };
                let expr = format!("{prefix}_{}_get_{r}(&pv, idx)", pass.name);
                let _ = writeln!(c, "                acc += {};", c_cast_to_u64(s, &expr));
            }
            for w in &pass.writes {
                let fd = so_tbl.find_field(w).unwrap();
                let HostFieldTy::Scalar(s) = fd.ty else {
                    unreachable!()
                };
                let val = if let Some(ft_nm) = &fd.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("((uint32_t)acc % {ft_cap}u)")
                } else {
                    c_cast_from_u32(s, &c_domain_wrap("(uint32_t)acc", fd.domain.as_ref()))
                };
                let _ = writeln!(
                    c,
                    "                if ((q & 3u) == 0u) {prefix}_{}_set_{w}(&pv, idx, {val});",
                    pass.name
                );
            }
            c.push_str("            }\n");
        } else {
            let is_sparse = pass.reads.is_empty() && pass.writes.len() == so_tbl.fields.len();
            if is_sparse {
                c.push_str("            if ((it & 7u) == 0u) {\n");
            }
            let _ = writeln!(
                c,
                "            for (uint32_t idx = 0u; idx < {n_elems}u; ++idx) {{"
            );
            for r in &pass.reads {
                let s = match so_tbl.find_field(r).unwrap().ty {
                    HostFieldTy::Scalar(sc) => sc,
                    _ => unreachable!(),
                };
                let expr = format!("{prefix}_{}_get_{r}(&pv, idx)", pass.name);
                let _ = writeln!(c, "                acc += {};", c_cast_to_u64(s, &expr));
            }
            for (wi, w) in pass.writes.iter().enumerate() {
                let fd = so_tbl.find_field(w).unwrap();
                let HostFieldTy::Scalar(s) = fd.ty else {
                    unreachable!()
                };
                let val = if let Some(ft_nm) = &fd.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("((uint32_t)(acc + idx + {}u) % {ft_cap}u)", wi + 1)
                } else {
                    c_cast_from_u32(
                        s,
                        &c_domain_wrap(
                            &format!("(uint32_t)(acc + idx + {}u)", wi + 1),
                            fd.domain.as_ref(),
                        ),
                    )
                };
                let _ = writeln!(
                    c,
                    "                {prefix}_{}_set_{w}(&pv, idx, {val});",
                    pass.name
                );
            }
            c.push_str("            }\n");
            if is_sparse {
                c.push_str("            }\n");
            }
        }
        c.push_str("        }\n");
    }

    for (pri, pr) in so.procs.iter().enumerate() {
        c.push_str("        {\n");
        let len_param_names: std::collections::HashSet<&str> = pr
            .params
            .iter()
            .filter_map(|p| match &p.ty {
                ProcParamTy::Slice { len_param, .. }
                | ProcParamTy::MutSlice { len_param, .. } => Some(len_param.as_str()),
                _ => None,
            })
            .collect();
        let mut call_args = Vec::new();
        let mut req_args = Vec::new();
        if has_tbl {
            call_args.push("&g_tbl".to_string());
            req_args.push("&g_tbl".to_string());
        }
        for (ft, _) in proc_touched_foreign_tables(spec, pr) {
            call_args.push(format!("&g_fk_{}", ft.name));
            req_args.push(format!("&g_fk_{}", ft.name));
        }
        let mut out_vars: Vec<(String, HostScalarTy)> = Vec::new();
        let mut slice_vars: Vec<(String, HostScalarTy)> = Vec::new();
        for (ai, p) in pr.params.iter().enumerate() {
            match &p.ty {
                ProcParamTy::Scalar(s) => {
                    let arg_expr = if len_param_names.contains(p.name.as_str()) {
                        "64u".to_string()
                    } else {
                        c_cast_from_u32(*s, &format!("it + {}u", ai + 1))
                    };
                    call_args.push(arg_expr.clone());
                    req_args.push(arg_expr);
                }
                ProcParamTy::OutScalar(s) => {
                    let ov = format!("_syn_out_{pri}_{ai}");
                    let _ = writeln!(
                        c,
                        "            {} {ov} = {};",
                        s.c_type(),
                        c_cast_from_u32(*s, "0u")
                    );
                    call_args.push(format!("&{ov}"));
                    out_vars.push((ov, *s));
                }
                ProcParamTy::Slice { elem, .. } | ProcParamTy::MutSlice { elem, .. } => {
                    let sv = format!("_syn_sl_{pri}_{ai}");
                    let _ = writeln!(
                        c,
                        "            {} {sv}[64];",
                        elem.c_type()
                    );
                    let _ = writeln!(
                        c,
                        "            for (uint32_t _si = 0u; _si < 64u; ++_si) {sv}[_si] = {};",
                        c_cast_from_u32(*elem, &format!("_si + it + {}u", ai + 1))
                    );
                    call_args.push(sv.clone());
                    req_args.push(sv.clone());
                    if matches!(p.ty, ProcParamTy::MutSlice { .. }) {
                        slice_vars.push((sv, *elem));
                    }
                }
            }
        }
        let call = format!("{prefix}_proc_{}({})", pr.name, call_args.join(", "));
        let req_call = format!("{prefix}_req_{}({})", pr.name, req_args.join(", "));
        let _ = writeln!(c, "            if ({req_call}) {{");
        match pr.ret_ty {
            ProcRetTy::Scalar(rty) => {
                let _ = writeln!(c, "                acc += {};", c_cast_to_u64(rty, &call));
            }
            ProcRetTy::Void => {
                let _ = writeln!(c, "                {call};");
            }
        }
        for (ov, s) in out_vars {
            let _ = writeln!(c, "                acc += {};", c_cast_to_u64(s, &ov));
        }
        for (sv, elem) in slice_vars {
            let _ = writeln!(c, "                acc += {};", c_cast_to_u64(elem, &format!("{sv}[0]")));
        }
        c.push_str("            }\n");
        c.push_str("        }\n");
    }

    if let Some(pt) = proto_extra_tbl {
        let pcap = pt.cap.max(1);
        let _ = writeln!(c, "        for (uint32_t _rs = 0u; _rs < {pcap}u; ++_rs) {{");
        for f in &pt.fields {
            if let HostFieldTy::Scalar(sc) = f.ty {
                let expr = format!("{}_inspect_{}(&g_ring, _rs)", pt.name, f.name);
                let _ = writeln!(c, "            acc += {};", c_cast_to_u64(sc, &expr));
            }
        }
        c.push_str("        }\n");
    }
    c.push_str("        sink ^= acc;\n    }\n");
    let _ = writeln!(
        c,
        "    const double total_us = (double)(now_ns() - t0) / ({iters}.0 * 1000.0);"
    );
    c.push_str("    printf(\"synthetic_total_us=%.3f\\n\", total_us);\n");
    c.push_str("    printf(\"checksum_u64=%llu\\n\", (unsigned long long)sink);\n");
    if has_tbl && so_tbl.dynamic_cap {
        let _ = writeln!(c, "    {init_prefix}_free(&g_tbl);");
    }
    c.push_str("    return 0;\n}\n");
    if c.contains("erminea_f32_bits_u64(") {
        c = c.replacen(
            "static inline uint64_t now_ns(void) {",
            "static inline uint64_t erminea_f32_bits_u64(float v) { uint32_t b = 0; memcpy(&b, &v, 4); return (uint64_t)b; }\nstatic inline uint64_t now_ns(void) {",
            1,
        );
    }
    Ok(c)
}

pub fn autotune_host_synthetic(
    spec: &HostSpecModule,
    trials: usize,
) -> Result<(HostCandidateMeasurement, Vec<HostCandidateMeasurement>), String> {
    let cands = synthesize_candidate_host_schedules(spec);
    let mut results = benchmark_candidates_synthetic(spec, &cands, trials)?;
    let ref_chk = results.first().and_then(|r| r.checksum);
    let check_chk = |ref_name: &str, items: &[HostCandidateMeasurement], prefix: &str| -> Result<(), String> {
        if let Some(expected) = ref_chk {
            for r in items {
                if let Some(c) = r.checksum {
                    if c != expected {
                        return Err(format!(
                            "{prefix}checksum mismatch between `{ref_name}` (0x{expected:x}) and `{}` (0x{c:x})",
                            r.schedule.name
                        ));
                    }
                }
            }
        }
        Ok(())
    };
    if let Some(first) = results.first() {
        check_chk(&first.schedule.name, &results, "")?;
    }
    results.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
    let mut winner = results
        .first()
        .cloned()
        .ok_or_else(|| "autotune synthesized no candidate schedules".to_string())?;
    let stage2_variants = synthesize_proc_loop_schedule_variants(spec, &winner.schedule);
    if !stage2_variants.is_empty() {
        let mut s2 = benchmark_candidates_synthetic(spec, &stage2_variants, trials)?;
        check_chk(&winner.schedule.name, &s2, "stage-2 ")?;
        s2.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
        if let Some(best_s2) = s2.first() {
            if best_s2.median_score < winner.median_score {
                winner = best_s2.clone();
            }
        }
        results.extend(s2);
        results.sort_by(|a, b| a.median_score.total_cmp(&b.median_score));
    }
    Ok((winner, results))
}

fn generate_protocol_synthetic_c(spec: &HostSpecModule) -> Result<String, String> {
    let prefix = &spec.name;
    let tbl = spec
        .protocol
        .as_ref()
        .and_then(|p| spec.find_table(&p.target_table))
        .unwrap_or(&spec.table);
    let tname = &tbl.name;
    let cap = tbl.cap.max(1);
    let mut c = String::with_capacity(4096);
    c.push_str("#define _POSIX_C_SOURCE 200809L\n");
    c.push_str("#include <stdio.h>\n#include <string.h>\n#include <time.h>\n#include \"candidate_host.h\"\n\n");
    c.push_str("static inline uint64_t now_ns(void) {\n");
    c.push_str("    struct timespec ts;\n    clock_gettime(CLOCK_MONOTONIC, &ts);\n");
    c.push_str("    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;\n}\n\n");
    let _ = writeln!(c, "static {tname} g_ring;");
    c.push_str("int main(void) {\n");
    let _ = writeln!(c, "    {prefix}_init(&g_ring);");
    c.push_str("    volatile uint64_t sink = 0ull;\n    const uint64_t t0 = now_ns();\n");
    c.push_str("    for (uint32_t it = 0u; it < 5000u; ++it) {\n        uint64_t acc = it;\n");
    let _ = writeln!(c, "        for (uint32_t s = 0u; s < {cap}u; ++s) {{");
    for f in &tbl.fields {
        if let HostFieldTy::Scalar(sc) = f.ty {
            let expr = format!("{tname}_inspect_{}(&g_ring, s)", f.name);
            let _ = writeln!(c, "            acc += {};", c_cast_to_u64(sc, &expr));
        }
    }
    c.push_str("        }\n        sink ^= acc;\n    }\n");
    c.push_str("    const double total_us = (double)(now_ns() - t0) / (5000.0 * 1000.0);\n");
    c.push_str("    printf(\"synthetic_total_us=%.3f\\n\", total_us);\n");
    c.push_str("    printf(\"checksum_u64=%llu\\n\", (unsigned long long)sink);\n");
    c.push_str("    return 0;\n}\n");
    if c.contains("erminea_f32_bits_u64(") {
        c = c.replacen(
            "static inline uint64_t now_ns(void) {",
            "static inline uint64_t erminea_f32_bits_u64(float v) { uint32_t b = 0; memcpy(&b, &v, 4); return (uint64_t)b; }\nstatic inline uint64_t now_ns(void) {",
            1,
        );
    }
    Ok(c)
}
