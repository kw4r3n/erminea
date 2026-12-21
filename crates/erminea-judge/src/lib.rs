//! `erminea-judge`: Equivalence Judge (compositional `Bitwuzla` `QF_BVFP` prover +
//! boundary-aware differential runner), native CPU `dlopen` + Linux `perf` runner,
//! headless Vulkan 1.3 SPIR-V (`DEVICE_LOCAL` VRAM + Timestamp) runner, cache-tier-aware
//! Roofline diagnostics, and closed-loop `Spec` -> `Schedule IR` hardware autotuner.

pub mod action_smt;
pub mod autotune;
pub mod cpu_runner;
pub mod dynlib;
pub mod gpu_runner;
pub mod host_autotune;
pub mod host_proc_smt;
pub mod host_proto_smt;
pub mod probe;
pub mod smt_gen;

pub use action_smt::{prove_spec_actions_smt, prove_spec_actions_smt_with_lock, ActionObligationResult, ActionSmtReport};
pub use host_proto_smt::{prove_host_protocol_smt, HostObligationResult, HostProofReport};
pub use probe::{probe_host_spec_smt, probe_spec_module_smt, ProbeItemReport, ProbeReport};
pub use autotune::{
    autotune_spec, check_multi_row_equivalence, check_kernel_columns_and_reduce_equivalence, check_multi_row_equivalence_for_op,
    sweep_capacities_spec, AutotuneReport, AutotuneTargetFilter, AutotuneWinnerSummary,
    CapacityScalingPoint, CapacityScalingReport, EvaluatedCandidate, SmtPrunedMode,
};
pub use cpu_runner::{
    run_cpu_step_so, run_dynamic_cpu_kernel_so, run_dynamic_cpu_words_kernel_so, CpuPerfMetrics,
    StridedMemRef1D,
};
pub use gpu_runner::{
    probe_vulkan_device, GpuPerfMetrics, VulkanComputeRunner, VulkanDeviceProbe,
};
pub use erminea_spec::EquivalencePolicy;
pub use smt_gen::{
    expr_contains_sin, prove_kernel_schedule_smt, KernelSmtReport, SmtObligationResult,
};

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SMT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq)]
pub struct HardwareCeiling {
    pub target_name: String,
    pub peak_gflops: f64,
    pub peak_bandwidth_gbps: f64,
}

/// Selects a single-core CPU Roofline ceiling calibrated to the active cache tier of `working_set_bytes`.
pub fn cpu_cache_aware_ceiling(working_set_bytes: u64) -> HardwareCeiling {
    let (tier, bw_gbps) = if working_set_bytes <= 32 * 1024 {
        ("L1D_SRAM_resident", 380.0)
    } else if working_set_bytes <= 512 * 1024 {
        ("L2_SRAM_resident", 220.0)
    } else if working_set_bytes <= 32 * 1024 * 1024 {
        ("L3_SRAM_resident", 140.0)
    } else {
        ("System_DRAM", 48.0)
    };
    HardwareCeiling {
        target_name: format!("cpu_1core_avx2_fma ({tier})"),
        peak_gflops: 145.0,
        peak_bandwidth_gbps: bw_gbps,
    }
}

/// Selects a GPU Roofline ceiling calibrated to the detected Vulkan device and memory residency.
pub fn gpu_device_ceiling(device_name: &str, host_coherent_staging: bool) -> HardwareCeiling {
    let (peak_gflops, vram_bw) = if device_name.contains("3080 Ti") {
        (34_100.0, 912.0)
    } else if device_name.contains("4090") {
        (82_580.0, 1_008.0)
    } else {
        (12_000.0, 440.0)
    };
    let effective_bw = if host_coherent_staging {
        26.0_f64.min(vram_bw)
    } else {
        vram_bw
    };
    let mem_mode = if host_coherent_staging {
        "HOST_COHERENT_BAR"
    } else {
        "DEVICE_LOCAL_VRAM"
    };
    HardwareCeiling {
        target_name: format!("gpu_vulkan ({device_name}, {mem_mode})"),
        peak_gflops,
        peak_bandwidth_gbps: effective_bw,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BottleneckKind {
    MemoryBandwidthBound,
    ComputeBound,
    LatencyOrUnderutilized,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RooflineDiagnosis {
    pub target: String,
    pub kernel_ns: u64,
    pub achieved_gflops: f64,
    pub achieved_bw_gbps: f64,
    pub compute_roof_pct: f64,
    pub bandwidth_roof_pct: f64,
    pub bottleneck: BottleneckKind,
    pub hint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EquivalenceVerdict {
    pub passed: bool,
    pub smt_tile_status: String,
    pub diff_cases_tested: usize,
    pub max_observed_abs_err: f64,
    pub counterexample: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JudgeReport {
    pub equivalence: EquivalenceVerdict,
    pub roofline: Option<RooflineDiagnosis>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtSolverProbe {
    pub bitwuzla_path: Option<String>,
    pub bitwuzla_version: Option<String>,
    pub z3_path: Option<String>,
    pub z3_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmtProofOutcome {
    UnsatProved {
        solver: String,
    },
    SatCounterexample {
        solver: String,
        model: String,
    },
    SolverUnavailable,
    SolverError {
        solver: String,
        detail: String,
    },
}

erminea_spec::impl_struct_to_json!(HardwareCeiling {
    target_name,
    peak_gflops,
    peak_bandwidth_gbps,
});

impl erminea_spec::json::ToJson for BottleneckKind {
    fn to_json(&self) -> erminea_spec::json::JsonValue {
        let s = match self {
            Self::MemoryBandwidthBound => "MemoryBandwidthBound",
            Self::ComputeBound => "ComputeBound",
            Self::LatencyOrUnderutilized => "LatencyOrUnderutilized",
        };
        erminea_spec::json::JsonValue::Str(s.to_string())
    }
}

erminea_spec::impl_struct_to_json!(RooflineDiagnosis {
    target,
    kernel_ns,
    achieved_gflops,
    achieved_bw_gbps,
    compute_roof_pct,
    bandwidth_roof_pct,
    bottleneck,
    hint,
});

erminea_spec::impl_struct_to_json!(EquivalenceVerdict {
    passed,
    smt_tile_status,
    diff_cases_tested,
    max_observed_abs_err,
    counterexample,
});

erminea_spec::impl_struct_to_json!(JudgeReport {
    equivalence,
    roofline,
});

erminea_spec::impl_struct_to_json!(SmtSolverProbe {
    bitwuzla_path,
    bitwuzla_version,
    z3_path,
    z3_version,
});

impl erminea_spec::json::ToJson for SmtProofOutcome {
    fn to_json(&self) -> erminea_spec::json::JsonValue {
        match self {
            Self::UnsatProved { solver } => {
                erminea_spec::json_val!({ "UnsatProved": { "solver": solver } })
            }
            Self::SatCounterexample { solver, model } => {
                erminea_spec::json_val!({ "SatCounterexample": { "solver": solver, "model": model } })
            }
            Self::SolverUnavailable => {
                erminea_spec::json::JsonValue::Str("SolverUnavailable".to_string())
            }
            Self::SolverError { solver, detail } => {
                erminea_spec::json_val!({ "SolverError": { "solver": solver, "detail": detail } })
            }
        }
    }
}

pub fn resolve_erminea_cache_dir() -> PathBuf {
    if let Ok(explicit) = env::var("ERMINEA_CACHE_DIR") {
        if !explicit.is_empty() {
            return PathBuf::from(explicit);
        }
    }
    if let Ok(mut cur) = env::current_dir() {
        loop {
            let cargo_toml = cur.join("Cargo.toml");
            if cargo_toml.is_file() {
                if let Ok(txt) = fs::read_to_string(&cargo_toml) {
                    if txt.contains("[workspace]") {
                        return cur.join(".erminea-cache");
                    }
                }
            }
            if cur.join(".git").exists() {
                return cur.join(".erminea-cache");
            }
            if !cur.pop() {
                break;
            }
        }
    }
    PathBuf::from(".erminea-cache")
}

fn solver_candidates(env_key: &str, bin_name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(explicit) = env::var(env_key) {
        if !explicit.is_empty() {
            out.push(PathBuf::from(explicit));
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            out.push(dir.join(bin_name));
        }
    }
    if let Ok(home) = env::var("HOME") {
        out.push(PathBuf::from(home).join(".local/bin").join(bin_name));
    }
    out.push(resolve_erminea_cache_dir().join("tools/bin").join(bin_name));
    out.push(PathBuf::from("/usr/bin").join(bin_name));
    out
}

fn find_solver(env_key: &str, bin_name: &str) -> Option<(PathBuf, String)> {
    for cand in solver_candidates(env_key, bin_name) {
        if !cand.is_file() {
            continue;
        }
        if let Ok(output) = Command::new(&cand).arg("--version").output() {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                let line = text
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                return Some((cand, line));
            }
        }
    }
    None
}

/// Probes `bitwuzla` (primary `QF_BVFP` solver) and `z3` (fallback).
pub fn probe_smt_solvers() -> SmtSolverProbe {
    let bw = find_solver("ERMINEA_BITWUZLA", "bitwuzla");
    let z3 = find_solver("ERMINEA_Z3", "z3");
    SmtSolverProbe {
        bitwuzla_path: bw.as_ref().map(|(p, _)| p.to_string_lossy().into_owned()),
        bitwuzla_version: bw.map(|(_, v)| v),
        z3_path: z3.as_ref().map(|(p, _)| p.to_string_lossy().into_owned()),
        z3_version: z3.map(|(_, v)| v),
    }
}


fn smt_content_hash_128(solver_tag: &str, smt2: &str) -> (u64, u64, usize) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    for &b in solver_tag.as_bytes().iter().chain(b"|".iter()).chain(smt2.as_bytes()) {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_add((b as u64).wrapping_mul(0xbf58476d1ce4e5b9));
        h2 = (h2 ^ (h2 >> 30)).wrapping_mul(0x94d049bb133111eb);
    }
    (h1, h2 ^ (h2 >> 31), smt2.len())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachedSmtTag {
    Unsat,
    Sat,
}

type SmtCacheMap = std::collections::HashMap<(u64, u64, usize), CachedSmtTag>;

fn global_smt_cache() -> &'static std::sync::Mutex<SmtCacheMap> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<SmtCacheMap>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let mut map = SmtCacheMap::new();
        let cache_file = resolve_erminea_cache_dir().join("smt_proof_cache.tsv");
        if let Ok(txt) = fs::read_to_string(&cache_file) {
            for line in txt.lines() {
                let mut it = line.split_whitespace();
                if let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) {
                    if let (Ok(h1), Ok(h2), Ok(ln)) = (
                        u64::from_str_radix(a, 16),
                        u64::from_str_radix(b, 16),
                        c.parse::<usize>(),
                    ) {
                        let tag = match it.next() {
                            Some("S") => CachedSmtTag::Sat,
                            _ => CachedSmtTag::Unsat,
                        };
                        map.insert((h1, h2, ln), tag);
                    }
                }
            }
        }
        std::sync::Mutex::new(map)
    })
}

fn record_smt_cache_entry(key: (u64, u64, usize), tag: CachedSmtTag) {
    let mut guard = global_smt_cache().lock().unwrap_or_else(|e| e.into_inner());
    if guard.insert(key, tag) != Some(tag) {
        let dir = resolve_erminea_cache_dir();
        if fs::create_dir_all(&dir).is_ok() {
            use std::io::Write as _;
            let tag_ch = match tag {
                CachedSmtTag::Unsat => 'U',
                CachedSmtTag::Sat => 'S',
            };
            if let Ok(mut f) = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("smt_proof_cache.tsv"))
            {
                let _ = writeln!(f, "{:016x} {:016x} {} {}", key.0, key.1, key.2, tag_ch);
            }
        }
    }
}

fn query_requests_model(smt2_query: &str) -> bool {
    smt2_query.contains("(get-value") || smt2_query.contains("(get-model")
}

/// Checks satisfiability without needing a model, using the persistent 128-bit cache for both
/// `unsat` (`U`) and `sat` (`S`) outcomes.
pub fn check_smtlib2_satisfiable(smt2_query: &str) -> SmtProofOutcome {
    let (solver_name, solver_bin, solver_ver, is_bw) =
        if let Some((p, ver)) = find_solver("ERMINEA_BITWUZLA", "bitwuzla") {
            ("bitwuzla".to_string(), p, ver, true)
        } else if let Some((p, ver)) = find_solver("ERMINEA_Z3", "z3") {
            ("z3".to_string(), p, ver, false)
        } else {
            return SmtProofOutcome::SolverUnavailable;
        };

    let cache_enabled = env::var("ERMINEA_NO_CACHE").ok().as_deref() != Some("1");
    let solver_tag = format!("{solver_name}:{solver_ver}");
    let cache_key = smt_content_hash_128(&solver_tag, smt2_query);
    if cache_enabled && !query_requests_model(smt2_query) {
        let hit = global_smt_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
            .copied();
        match hit {
            Some(CachedSmtTag::Unsat) => {
                return SmtProofOutcome::UnsatProved {
                    solver: solver_name,
                };
            }
            Some(CachedSmtTag::Sat) => {
                return SmtProofOutcome::SatCounterexample {
                    solver: solver_name,
                    model: String::new(),
                };
            }
            None => {}
        }
    }

    run_smtlib2_uncached(
        solver_name,
        solver_bin,
        is_bw,
        cache_enabled,
        cache_key,
        true,
        smt2_query,
    )
}

/// Executes an SMT-LIB2 query with persistent 128-bit content-hash `unsat` caching and configurable budget.
pub fn run_smtlib2_query(smt2_query: &str) -> SmtProofOutcome {
    let (solver_name, solver_bin, solver_ver, is_bw) =
        if let Some((p, ver)) = find_solver("ERMINEA_BITWUZLA", "bitwuzla") {
            ("bitwuzla".to_string(), p, ver, true)
        } else if let Some((p, ver)) = find_solver("ERMINEA_Z3", "z3") {
            ("z3".to_string(), p, ver, false)
        } else {
            return SmtProofOutcome::SolverUnavailable;
        };

    let cache_enabled = env::var("ERMINEA_NO_CACHE").ok().as_deref() != Some("1");
    let solver_tag = format!("{solver_name}:{solver_ver}");
    let cache_key = smt_content_hash_128(&solver_tag, smt2_query);
    if cache_enabled
        && global_smt_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
            == Some(&CachedSmtTag::Unsat)
    {
        return SmtProofOutcome::UnsatProved {
            solver: solver_name,
        };
    }

    run_smtlib2_uncached(
        solver_name,
        solver_bin,
        is_bw,
        cache_enabled,
        cache_key,
        !query_requests_model(smt2_query),
        smt2_query,
    )
}

pub(crate) struct TempFileGuard(pub PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(crate) fn resolve_bench_trials() -> usize {
    env::var("ERMINEA_BENCH_TRIALS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5)
        .clamp(1, 51)
}

pub(crate) fn median_and_iqr_f64(samples: &mut [f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    let pct = |p: f64| -> f64 {
        if n == 1 {
            return samples[0];
        }
        let pos = p * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        samples[lo] + (samples[hi] - samples[lo]) * frac
    };
    let median = pct(0.5);
    let iqr = (pct(0.75) - pct(0.25)).max(0.0);
    (median, iqr)
}

fn run_smtlib2_uncached(
    solver_name: String,
    solver_bin: PathBuf,
    is_bw: bool,
    cache_enabled: bool,
    cache_key: (u64, u64, usize),
    cache_sat: bool,
    smt2_query: &str,
) -> SmtProofOutcome {
    let seq = SMT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_guard = TempFileGuard(env::temp_dir().join(format!("erminea_smt_{pid}_{seq}.smt2")));
    let tmp_path = &tmp_guard.0;

    if let Err(e) = fs::write(tmp_path, smt2_query) {
        return SmtProofOutcome::SolverError {
            solver: solver_name,
            detail: format!("failed to write temporary query: {e}"),
        };
    }

    let mut cmd = Command::new(&solver_bin);
    if is_bw {
        let tmo = env::var("ERMINEA_SMT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(5000);
        cmd.arg(format!("--time-limit={tmo}"));
    }
    let output = cmd.arg(tmp_path).output();

    let output = match output {
        Ok(o) => o,
        Err(e) => {
            return SmtProofOutcome::SolverError {
                solver: solver_name,
                detail: format!("failed to invoke solver: {e}"),
            }
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut lines = stdout.lines().map(str::trim).filter(|l| !l.is_empty());

    match lines.next() {
        Some("unsat") => {
            if cache_enabled {
                record_smt_cache_entry(cache_key, CachedSmtTag::Unsat);
            }
            SmtProofOutcome::UnsatProved {
                solver: solver_name,
            }
        }
        Some("sat") => {
            if cache_enabled && cache_sat {
                record_smt_cache_entry(cache_key, CachedSmtTag::Sat);
            }
            let model: Vec<&str> = lines.collect();
            SmtProofOutcome::SatCounterexample {
                solver: solver_name,
                model: model.join("\n"),
            }
        }
        other => SmtProofOutcome::SolverError {
            solver: solver_name,
            detail: format!(
                "unexpected solver output (first={other:?}): stdout={stdout} stderr={stderr}"
            ),
        },
    }
}

/// Classifies execution performance against hardware Roofline limits and generates actionable tuning guidance.
pub fn diagnose_roofline(
    hw: &HardwareCeiling,
    flops: u64,
    bytes_transferred: u64,
    kernel_ns: u64,
) -> RooflineDiagnosis {
    let secs = (kernel_ns.max(1) as f64) * 1e-9;
    let achieved_gflops = (flops as f64) / secs / 1e9;
    let achieved_bw_gbps = (bytes_transferred as f64) / secs / 1e9;

    let compute_roof_pct = (achieved_gflops / hw.peak_gflops.max(1e-9)) * 100.0;
    let bandwidth_roof_pct = (achieved_bw_gbps / hw.peak_bandwidth_gbps.max(1e-9)) * 100.0;

    let (bottleneck, hint) = if bandwidth_roof_pct >= 65.0 && compute_roof_pct < 50.0 {
        (
            BottleneckKind::MemoryBandwidthBound,
            "Memory bandwidth is saturated; increase `tile_steps`, enable `(stage_workgroup_shared true)` + `(gpu_tree_reduce true)`, or move to `(device_local_vram true)`.".to_string(),
        )
    } else if compute_roof_pct >= 65.0 {
        (
            BottleneckKind::ComputeBound,
            "Near peak compute throughput; consider lower-degree polynomial approximation within Spec `max_abs_err` budget.".to_string(),
        )
    } else {
        (
            BottleneckKind::LatencyOrUnderutilized,
            "Neither bandwidth nor SIMD/warp compute is saturated; increase `tile_steps`, adjust workgroup size to warp multiples, or scale table capacity to saturate GPU SMs.".to_string(),
        )
    };

    RooflineDiagnosis {
        target: hw.target_name.clone(),
        kernel_ns,
        achieved_gflops,
        achieved_bw_gbps,
        compute_roof_pct,
        bandwidth_roof_pct,
        bottleneck,
        hint,
    }
}

/// Builds an SMT-LIB2 `QF_BVFP` query for `Bitwuzla` checking that two IEEE-754 `Float32`
/// expressions agree within `max_abs_err` over `[lo, hi]`.
pub fn build_smtlib2_f32_equiv_query(
    var_name: &str,
    lo: f32,
    hi: f32,
    spec_fp_expr: &str,
    impl_fp_expr: &str,
    max_abs_err: f32,
) -> String {
    let lo_bits = lo.to_bits();
    let hi_bits = hi.to_bits();
    let tol_bits = max_abs_err.to_bits();
    format!(
        r#"(set-option :produce-models true)
(set-logic QF_BVFP)
(declare-const {var_name} Float32)
(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))
(assert (not (fp.isNaN {var_name})))
(assert (fp.geq {var_name} (fp_from_u32 #x{lo_bits:08x})))
(assert (fp.leq {var_name} (fp_from_u32 #x{hi_bits:08x})))
(define-fun spec_val () Float32 {spec_fp_expr})
(define-fun impl_val () Float32 {impl_fp_expr})
(define-fun diff_val () Float32 (fp.abs (fp.sub RNE spec_val impl_val)))
(assert (or (fp.isNaN impl_val) (fp.isInfinite impl_val) (fp.gt diff_val (fp_from_u32 #x{tol_bits:08x}))))
(check-sat)
(get-model)
"#
    )
}

/// Runs boundary-heavy differential verification between a pure `Spec` slice function and
/// a candidate SIMD/tiled implementation.
pub fn verify_slice_kernel_differential<FSpec, FImpl>(
    policy: EquivalencePolicy,
    spec_fn: FSpec,
    impl_fn: FImpl,
) -> EquivalenceVerdict
where
    FSpec: Fn(&[f32]) -> f32,
    FImpl: Fn(&[f32]) -> f32,
{
    let probe_lengths = [
        0usize, 1, 2, 3, 7, 8, 15, 16, 17, 19, 31, 32, 33, 63, 64, 65, 255, 256,
    ];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut max_err = 0.0f64;
    let mut tested = 0usize;

    for &len in &probe_lengths {
        for trial in 0..8 {
            let mut input = Vec::with_capacity(len);
            for idx in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let unit = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                let val = if trial == 0 {
                    (idx as f32 + 1.0) * 0.125
                } else {
                    unit * 2.0 - 1.0
                };
                input.push(val);
            }

            let expected = spec_fn(&input);
            let actual = impl_fn(&input);
            tested += 1;

            let err = ((expected as f64) - (actual as f64)).abs();
            if err > max_err {
                max_err = err;
            }

            let ok = match policy {
                EquivalencePolicy::ExactBits => expected.to_bits() == actual.to_bits(),
                EquivalencePolicy::MaxUlp {
                    max_ulp,
                    forbid_nan_inf,
                } => {
                    if forbid_nan_inf && (!actual.is_finite()) {
                        false
                    } else {
                        let ulp_diff = expected.to_bits().abs_diff(actual.to_bits());
                        (expected == 0.0 && actual == 0.0) || ulp_diff <= max_ulp
                    }
                }
                EquivalencePolicy::MaxAbsErr {
                    max_abs_err,
                    forbid_nan_inf,
                } => (!forbid_nan_inf || actual.is_finite()) && err <= max_abs_err,
            };

            if !ok {
                return EquivalenceVerdict {
                    passed: false,
                    smt_tile_status: "skipped_after_diff_failure".to_string(),
                    diff_cases_tested: tested,
                    max_observed_abs_err: max_err,
                    counterexample: Some(format!(
                        "mismatch at len={len} (trial={trial}): spec={expected:?}, impl={actual:?}, abs_err={err:.3e}"
                    )),
                };
            }
        }
    }

    EquivalenceVerdict {
        passed: true,
        smt_tile_status: "ready".to_string(),
        diff_cases_tested: tested,
        max_observed_abs_err: max_err,
        counterexample: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smtlib2_query_enables_produce_models_before_set_logic() {
        let q = build_smtlib2_f32_equiv_query("x", 0.0, 1.0, "x", "x", 1e-5);
        assert!(q.starts_with("(set-option :produce-models true)\n(set-logic QF_BVFP)"));
    }
}
