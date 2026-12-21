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

#[derive(Debug, Clone)]
pub struct HostCandidateMeasurement {
    pub schedule: HostScheduleDef,
    pub median_score: f64,
    pub unit: String,
    pub checksum: Option<u64>,
}

pub fn run_autotune_host_cmd(args: &[String]) -> i32 {
    let Some(spec_path) = args.first().map(String::as_str) else {
        eprintln!(
            "Usage: erminea autotune-host <host.spec.ermn> [--out best.sched.ermn] [--trials N] [--no-loop-tune]\n\
             \x20                              [--header-out out.h [--build-cmd \"<cmd>\"] --bench-cmd \"<cmd>\" --metric k1[,k2,...]]"
        );
        return 1;
    };

    let mut out_sched_path: Option<&str> = None;
    let mut header_out_path: Option<&str> = None;
    let mut build_cmd: Option<&str> = None;
    let mut bench_cmd: Option<&str> = None;
    let mut metric_keys: Vec<String> = Vec::new();
    let mut trials: usize = 5;
    let mut loop_tune: bool = true;
    let mut json_mode: bool = false;

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    eprintln!("missing path after `--out`");
                    return 1;
                };
                out_sched_path = Some(v.as_str());
            }
            "--header-out" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    eprintln!("missing path after `--header-out`");
                    return 1;
                };
                header_out_path = Some(v.as_str());
            }
            "--build-cmd" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    eprintln!("missing command after `--build-cmd`");
                    return 1;
                };
                build_cmd = Some(v.as_str());
            }
            "--bench-cmd" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    eprintln!("missing command after `--bench-cmd`");
                    return 1;
                };
                bench_cmd = Some(v.as_str());
            }
            "--metric" => {
                idx += 1;
                let Some(v) = args.get(idx) else {
                    eprintln!("missing key(s) after `--metric`");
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
                    eprintln!("expected positive integer after `--trials`");
                    return 1;
                };
                trials = v.clamp(1, 31);
            }
            "--no-loop-tune" => {
                loop_tune = false;
            }
            "--json" => {
                json_mode = true;
            }
            other => {
                eprintln!("unknown option `{other}` in `erminea autotune-host`");
                return 1;
            }
        }
        idx += 1;
    }

    if bench_cmd.is_some() && (header_out_path.is_none() || metric_keys.is_empty()) {
        eprintln!("`--bench-cmd` requires both `--header-out <out.h>` and `--metric <key>`");
        return 1;
    }

    let spec = match load_host_spec_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("spec error in `{spec_path}`: {e}");
            return 1;
        }
    };

    let rep = match prove_host_protocol_smt(&spec) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Bitwuzla verification error: {e}");
            return 1;
        }
    };
    if !rep.all_proved {
        eprintln!("[ABORT] host_spec `{}` failed formal Bitwuzla proof", spec.name);
        return 1;
    }

    let candidates = synthesize_candidate_host_schedules(&spec);
    if candidates.is_empty() {
        eprintln!("no valid candidate schedules synthesized for `{}`", spec.name);
        return 1;
    }

    if !json_mode {
        println!(
            "[AUTOTUNE-HOST STAGE 1] spec=`{}` table=`{}` | Bitwuzla proved ({:.2} ms) | {} candidate layouts x {} trials",
            spec.name,
            spec.table.name,
            rep.total_solver_ms,
            candidates.len(),
            trials
        );
    }

    let results = if let (Some(hdr_out), Some(cmd)) = (header_out_path, bench_cmd) {
        match benchmark_candidates_external(
            &spec,
            &candidates,
            hdr_out,
            build_cmd,
            cmd,
            &metric_keys,
            trials,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[AUTOTUNE-HOST ERROR] {e}");
                return 1;
            }
        }
    } else {
        match benchmark_candidates_synthetic(&spec, &candidates, trials) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[AUTOTUNE-HOST ERROR] {e}");
                return 1;
            }
        }
    };

    let ref_chk = results.first().and_then(|r| r.checksum);
    if let Some(expected_chk) = ref_chk {
        for r in &results {
            if let Some(c) = r.checksum {
                if c != expected_chk {
                    eprintln!(
                        "[ABORT] checksum mismatch between `{}` (0x{:x}) and `{}` (0x{:x})",
                        results[0].schedule.name, expected_chk, r.schedule.name, c
                    );
                    return 1;
                }
            }
        }
    }

    let aos_baseline = results
        .iter()
        .find(|r| r.schedule.mode.label() == "aos")
        .map(|r| r.median_score)
        .unwrap_or_else(|| results[0].median_score);

    let mut ranked = results.clone();
    ranked.sort_by(|a, b| a.median_score.partial_cmp(&b.median_score).unwrap());

    let mut stage1_json: Vec<JsonValue> = Vec::with_capacity(ranked.len());
    for (rank, r) in ranked.iter().enumerate() {
        let speedup = if r.median_score > 0.0 {
            aos_baseline / r.median_score
        } else {
            1.0
        };
        let badge = if rank == 0 { "LAYOUT" } else { "      " };
        if !json_mode {
            println!(
                "  [{badge}] #{:<2} {:<36} {:>9.2} {:<4} ({:>5.2}x vs aos) | {}",
                rank + 1,
                r.schedule.name,
                r.median_score,
                r.unit,
                speedup,
                r.schedule.mode.summary_desc()
            );
        }
        stage1_json.push(json_val!({
            "rank": (rank + 1),
            "name": r.schedule.name.as_str(),
            "mode": r.schedule.mode.summary_desc(),
            "median_score": r.median_score,
            "unit": r.unit.as_str(),
            "speedup_vs_aos": speedup,
        }));
    }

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
            let s2_results = if let (Some(hdr_out), Some(cmd)) = (header_out_path, bench_cmd) {
                match benchmark_candidates_external(
                    &spec,
                    &loop_variants,
                    hdr_out,
                    build_cmd,
                    cmd,
                    &metric_keys,
                    trials,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[AUTOTUNE-HOST STAGE 2 ERROR] {e}");
                        return 1;
                    }
                }
            } else {
                match benchmark_candidates_synthetic(&spec, &loop_variants, trials) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[AUTOTUNE-HOST STAGE 2 ERROR] {e}");
                        return 1;
                    }
                }
            };

            if let Some(expected_chk) = ref_chk {
                for r in &s2_results {
                    if let Some(c) = r.checksum {
                        if c != expected_chk {
                            eprintln!(
                                "[ABORT] Stage-2 checksum mismatch between `{}` (0x{:x}) and `{}` (0x{:x})",
                                stage1_winner.schedule.name, expected_chk, r.schedule.name, c
                            );
                            return 1;
                        }
                    }
                }
            }

            let mut s2_pool = Vec::with_capacity(1 + s2_results.len());
            s2_pool.push(stage1_winner);
            s2_pool.extend(s2_results);
            s2_pool.sort_by(|a, b| a.median_score.partial_cmp(&b.median_score).unwrap());

            for (rank, r) in s2_pool.iter().enumerate() {
                let speedup = if r.median_score > 0.0 {
                    aos_baseline / r.median_score
                } else {
                    1.0
                };
                let badge = if rank == 0 { "WINNER" } else { "      " };
                if !json_mode {
                    println!(
                        "  [{badge}] #{:<2} {:<36} {:>9.2} {:<4} ({:>5.2}x vs aos) | {}",
                        rank + 1,
                        r.schedule.name,
                        r.median_score,
                        r.unit,
                        speedup,
                        r.schedule.proc_summary_desc()
                    );
                }
                stage2_json.push(json_val!({
                    "rank": (rank + 1),
                    "name": r.schedule.name.as_str(),
                    "procs": r.schedule.proc_summary_desc(),
                    "median_score": r.median_score,
                    "unit": r.unit.as_str(),
                    "speedup_vs_aos": speedup,
                }));
            }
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
            eprintln!("failed to write winning schedule `{out_p}`: {e}");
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
            eprintln!("failed to emit winning C11 header `{hdr_p}`: {e}");
            return 1;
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
            "table": spec.table.name.as_str(),
            "trials": trials,
            "aos_baseline_score": aos_baseline,
            "stage1_candidates": stage1_json,
            "stage2_candidates": stage2_json,
            "winner_schedule": overall_winner.schedule.name.as_str(),
            "winner_mode": overall_winner.schedule.mode.summary_desc(),
            "winner_score": overall_winner.median_score,
            "unit": overall_winner.unit.as_str(),
            "speedup_vs_aos": win_speedup,
            "saved_schedule_path": out_sched_path,
            "emitted_header_path": header_out_path,
        });
        println!("{}", to_json_pretty(&payload));
    }

    0
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[vals.len() / 2]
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
        let med = median_f64(&mut samples);
        out.push(HostCandidateMeasurement {
            schedule: cand.clone(),
            median_score: med,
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
    let tmp_dir = std::env::temp_dir().join(format!(
        "erminea_autotune_host_{}_{}",
        std::process::id(),
        spec.name
    ));
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("failed to create temp dir `{tmp_dir:?}`: {e}"))?;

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
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("clang compilation failed for candidate `{}`", cand.name));
        }

        let mut samples = Vec::with_capacity(trials);
        let mut chk_opt = None;
        for _ in 0..trials {
            let run_out = Command::new(&bin_path)
                .output()
                .map_err(|e| format!("failed running `{bin_path:?}`: {e}"))?;
            if !run_out.status.success() {
                let _ = fs::remove_dir_all(&tmp_dir);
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
        out.push(HostCandidateMeasurement {
            schedule: cand.clone(),
            median_score: median_f64(&mut samples),
            unit: "us".to_string(),
            checksum: chk_opt,
        });
    }

    let _ = fs::remove_dir_all(&tmp_dir);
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
        HostScalarTy::F32 => format!("(uint64_t)((int64_t)(({expr}) * 1024.0f))"),
        _ => format!("(uint64_t)({expr})"),
    }
}

fn generate_synthetic_bench_c(spec: &HostSpecModule) -> Result<String, String> {
    if let Some(so) = &spec.single_owner {
        return generate_single_owner_synthetic_c(spec, so);
    }
    generate_protocol_synthetic_c(spec)
}

fn generate_single_owner_synthetic_c(
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
) -> Result<String, String> {
    let has_tbl = so.has_target_table();
    let prefix = &spec.name;
    let tname = &spec.table.name;
    let n_elems = if spec.table.dynamic_cap {
        38400usize
    } else {
        spec.table.cap.max(1)
    };
    let iters = (4_000_000usize / n_elems.max(1)).clamp(50, 4000);

    let mut c = String::with_capacity(8192);
    c.push_str("#define _POSIX_C_SOURCE 200809L\n");
    c.push_str("#include <stdio.h>\n#include <time.h>\n#include \"candidate_host.h\"\n\n");
    c.push_str("static inline uint64_t now_ns(void) {\n");
    c.push_str("    struct timespec ts;\n    clock_gettime(CLOCK_MONOTONIC, &ts);\n");
    c.push_str("    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;\n}\n\n");

    if has_tbl {
        let _ = writeln!(c, "static {tname} g_tbl;");
    }
    for ft in &spec.foreign_tables {
        let _ = writeln!(c, "static {} g_fk_{};", ft.name, ft.name);
    }

    c.push_str("int main(void) {\n");
    if has_tbl {
        let _ = writeln!(c, "    {prefix}_init(&g_tbl);");
        if spec.table.dynamic_cap {
            let _ = writeln!(
                c,
                "    if (!{prefix}_reserve(&g_tbl, {n_elems}u)) return 2;"
            );
        }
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
        for (fi, f) in spec.table.fields.iter().enumerate() {
            if let HostFieldTy::Scalar(s) = f.ty {
                let raw_e = format!("i * {}u + {}u", fi * 13 + 7, fi + 3);
                let val = if let Some(ft_nm) = &f.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("(({raw_e}) % {ft_cap}u)")
                } else {
                    c_cast_from_u32(s, &raw_e)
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
                let s = match spec.table.find_field(r).unwrap().ty {
                    HostFieldTy::Scalar(sc) => sc,
                    _ => unreachable!(),
                };
                let expr = format!("{prefix}_{}_get_{r}(&pv, idx)", pass.name);
                let _ = writeln!(c, "                acc += {};", c_cast_to_u64(s, &expr));
            }
            for w in &pass.writes {
                let fd = spec.table.find_field(w).unwrap();
                let HostFieldTy::Scalar(s) = fd.ty else {
                    unreachable!()
                };
                let val = if let Some(ft_nm) = &fd.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("((uint32_t)acc % {ft_cap}u)")
                } else {
                    c_cast_from_u32(s, "(uint32_t)acc")
                };
                let _ = writeln!(
                    c,
                    "                if ((q & 3u) == 0u) {prefix}_{}_set_{w}(&pv, idx, {val});",
                    pass.name
                );
            }
            c.push_str("            }\n");
        } else {
            let is_sparse = pass.reads.is_empty() && pass.writes.len() == spec.table.fields.len();
            if is_sparse {
                c.push_str("            if ((it & 7u) == 0u) {\n");
            }
            let _ = writeln!(
                c,
                "            for (uint32_t idx = 0u; idx < {n_elems}u; ++idx) {{"
            );
            for r in &pass.reads {
                let s = match spec.table.find_field(r).unwrap().ty {
                    HostFieldTy::Scalar(sc) => sc,
                    _ => unreachable!(),
                };
                let expr = format!("{prefix}_{}_get_{r}(&pv, idx)", pass.name);
                let _ = writeln!(c, "                acc += {};", c_cast_to_u64(s, &expr));
            }
            for (wi, w) in pass.writes.iter().enumerate() {
                let fd = spec.table.find_field(w).unwrap();
                let HostFieldTy::Scalar(s) = fd.ty else {
                    unreachable!()
                };
                let val = if let Some(ft_nm) = &fd.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("((uint32_t)(acc + idx + {}u) % {ft_cap}u)", wi + 1)
                } else {
                    c_cast_from_u32(
                        s,
                        &format!("(uint32_t)(acc + idx + {}u)", wi + 1),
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

    // Exercise directly callable proved procedures (`requires == None` and scalar/out-scalar arguments),
    // or synthesize an equivalent column-access loop when preconditions/slices are required.
    for (pri, pr) in so.procs.iter().enumerate() {
        let scalar_or_out_only = pr.params.iter().all(|p| {
            matches!(
                p.ty,
                ProcParamTy::Scalar(_) | ProcParamTy::OutScalar(_)
            )
        });
        if pr.requires.is_none() && scalar_or_out_only {
            c.push_str("        {\n");
            let mut args = Vec::new();
            if has_tbl {
                args.push("&g_tbl".to_string());
            }
            for (ft, _) in proc_touched_foreign_tables(spec, pr) {
                args.push(format!("&g_fk_{}", ft.name));
            }
            let mut out_vars: Vec<(String, HostScalarTy)> = Vec::new();
            for (ai, p) in pr.params.iter().enumerate() {
                match p.ty {
                    ProcParamTy::Scalar(s) => {
                        args.push(c_cast_from_u32(s, &format!("it + {}u", ai + 1)));
                    }
                    ProcParamTy::OutScalar(s) => {
                        let ov = format!("_syn_out_{pri}_{ai}");
                        let _ = writeln!(
                            c,
                            "            {} {ov} = {};",
                            s.c_type(),
                            c_cast_from_u32(s, "0u")
                        );
                        args.push(format!("&{ov}"));
                        out_vars.push((ov, s));
                    }
                    _ => unreachable!(),
                }
            }
            let call = format!("{prefix}_proc_{}({})", pr.name, args.join(", "));
            match pr.ret_ty {
                ProcRetTy::Scalar(rty) => {
                    let _ = writeln!(c, "            acc += {};", c_cast_to_u64(rty, &call));
                }
                ProcRetTy::Void => {
                    let _ = writeln!(c, "            {call};");
                }
            }
            for (ov, s) in out_vars {
                let _ = writeln!(c, "            acc += {};", c_cast_to_u64(s, &ov));
            }
            c.push_str("        }\n");
        } else if has_tbl && so.passes.is_empty() {
            let _ = writeln!(
                c,
                "        for (uint32_t idx = 0u; idx < {n_elems}u; ++idx) {{"
            );
            for r in &pr.reads {
                let s = match spec.table.find_field(r).unwrap().ty {
                    HostFieldTy::Scalar(sc) => sc,
                    _ => unreachable!(),
                };
                let expr = format!("{tname}_get_{r}(&g_tbl, idx)");
                let _ = writeln!(c, "            acc += {};", c_cast_to_u64(s, &expr));
            }
            for (wi, w) in pr.writes.iter().enumerate() {
                let fd = spec.table.find_field(w).unwrap();
                let HostFieldTy::Scalar(s) = fd.ty else {
                    unreachable!()
                };
                let val = if let Some(ft_nm) = &fd.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("((uint32_t)(acc + idx + {}u) % {ft_cap}u)", wi + 1)
                } else {
                    c_cast_from_u32(s, &format!("(uint32_t)(acc + idx + {}u)", wi + 1))
                };
                let _ = writeln!(c, "            {tname}_set_{w}(&g_tbl, idx, {val});");
            }
            c.push_str("        }\n");
        }
    }

    c.push_str("        sink ^= acc;\n    }\n");
    let _ = writeln!(
        c,
        "    const double total_us = (double)(now_ns() - t0) / ({iters}.0 * 1000.0);"
    );
    c.push_str("    printf(\"synthetic_total_us=%.3f\\n\", total_us);\n");
    c.push_str("    printf(\"checksum_u64=%llu\\n\", (unsigned long long)sink);\n");
    if has_tbl && spec.table.dynamic_cap {
        let _ = writeln!(c, "    {prefix}_free(&g_tbl);");
    }
    c.push_str("    return 0;\n}\n");
    Ok(c)
}

fn generate_protocol_synthetic_c(spec: &HostSpecModule) -> Result<String, String> {
    let prefix = &spec.name;
    let tname = &spec.table.name;
    let cap = spec.table.cap.max(1);
    let mut c = String::with_capacity(4096);
    c.push_str("#define _POSIX_C_SOURCE 200809L\n");
    c.push_str("#include <stdio.h>\n#include <time.h>\n#include \"candidate_host.h\"\n\n");
    c.push_str("static inline uint64_t now_ns(void) {\n");
    c.push_str("    struct timespec ts;\n    clock_gettime(CLOCK_MONOTONIC, &ts);\n");
    c.push_str("    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;\n}\n\n");
    let _ = writeln!(c, "static {tname} g_ring;");
    c.push_str("int main(void) {\n");
    let _ = writeln!(c, "    {prefix}_init(&g_ring);");
    c.push_str("    volatile uint64_t sink = 0ull;\n    const uint64_t t0 = now_ns();\n");
    c.push_str("    for (uint32_t it = 0u; it < 5000u; ++it) {\n        uint64_t acc = it;\n");
    let _ = writeln!(c, "        for (uint32_t s = 0u; s < {cap}u; ++s) {{");
    for f in &spec.table.fields {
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
    Ok(c)
}
