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
pub(crate) mod smt_util;

pub use action_smt::{prove_spec_actions_smt, prove_spec_actions_smt_with_lock, ActionObligationResult, ActionSmtReport};
pub use host_proto_smt::{prove_host_protocol_smt, HostObligationResult, HostProofReport};
pub use probe::{probe_host_spec_smt, probe_spec_module_smt, ProbeItemReport, ProbeReport};
pub use autotune::{
    autotune_spec, check_kernel_columns_and_reduce_equivalence, check_multi_row_equivalence_for_op,
    factor_2d_grid_capacity, fold_gpu_output_words, init_gpu_output_words,
    sweep_capacities_spec, AutotuneReport, AutotuneTargetFilter, AutotuneWinnerSummary,
    CapacityScalingPoint, CapacityScalingReport, EvaluatedCandidate, SmtPrunedMode,
};
pub use cpu_runner::{
    run_dynamic_cpu_words_kernel_so, CpuPerfMetrics, StridedMemRef1D,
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
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static SMT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static PAR_MAP_ACTIVE: AtomicBool = AtomicBool::new(false);

struct ParMapResetGuard;
impl Drop for ParMapResetGuard {
    fn drop(&mut self) {
        PAR_MAP_ACTIVE.store(false, Ordering::Release);
    }
}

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
    let peak_gflops = env::var("ERMINEA_CPU_PEAK_GFLOPS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(145.0);
    HardwareCeiling {
        target_name: format!("cpu_1core_avx2_fma ({tier})"),
        peak_gflops,
        peak_bandwidth_gbps: bw_gbps,
    }
}

/// Selects a GPU Roofline ceiling calibrated to the detected Vulkan device and memory residency.
pub fn gpu_device_ceiling(device_name: &str, host_coherent_staging: bool) -> HardwareCeiling {
    let (default_gflops, default_bw) = if device_name.contains("3080 Ti") {
        (34_100.0, 912.0)
    } else if device_name.contains("4090") {
        (82_580.0, 1_008.0)
    } else {
        (12_000.0, 440.0)
    };
    let peak_gflops = env::var("ERMINEA_GPU_PEAK_GFLOPS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_gflops);
    let vram_bw = env::var("ERMINEA_GPU_PEAK_BW_GBPS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_bw);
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

fn push_exe_variants(out: &mut Vec<PathBuf>, dir: &Path, bin_name: &str) {
    let suffix = env::consts::EXE_SUFFIX;
    if !suffix.is_empty() && !bin_name.ends_with(suffix) {
        out.push(dir.join(format!("{bin_name}{suffix}")));
    }
    out.push(dir.join(bin_name));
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
            push_exe_variants(&mut out, &dir, bin_name);
        }
    }
    if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
        push_exe_variants(&mut out, &PathBuf::from(home).join(".local/bin"), bin_name);
    }
    push_exe_variants(
        &mut out,
        &resolve_erminea_cache_dir().join("tools/bin"),
        bin_name,
    );
    push_exe_variants(&mut out, Path::new("/usr/bin"), bin_name);
    out
}

fn find_solver(env_key: &str, bin_name: &str) -> Option<(PathBuf, String)> {
    type SolverCacheKey = (
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    );
    type SolverCache = std::sync::Mutex<std::collections::HashMap<SolverCacheKey, Option<(PathBuf, String)>>>;
    static SOLVER_CACHE: std::sync::OnceLock<SolverCache> = std::sync::OnceLock::new();
    let key: SolverCacheKey = (
        env_key.to_string(),
        bin_name.to_string(),
        env::var(env_key).ok(),
        env::var("PATH").ok(),
        env::var("HOME").ok(),
        env::var("USERPROFILE").ok(),
        env::var("ERMINEA_CACHE_DIR").ok(),
    );
    let cache = SOLVER_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Some(cached) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return cached.clone();
    }
    let mut found = None;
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
                found = Some((cand, line));
                break;
            }
        }
    }
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, found.clone());
    found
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

fn load_smt_cache_from_dir(dir: &std::path::Path) -> SmtCacheMap {
    let mut map = SmtCacheMap::new();
    let cache_file = dir.join("smt_proof_cache.tsv");
    if let Ok(txt) = fs::read_to_string(&cache_file) {
        for line in txt.lines() {
            let mut it = line.split_whitespace();
            let (Some(a), Some(b), Some(c), Some(tag_s), None) =
                (it.next(), it.next(), it.next(), it.next(), it.next())
            else {
                continue;
            };
            if let (Ok(h1), Ok(h2), Ok(ln)) = (
                u64::from_str_radix(a, 16),
                u64::from_str_radix(b, 16),
                c.parse::<usize>(),
            ) {
                let tag = match tag_s {
                    "U" => CachedSmtTag::Unsat,
                    "S" => CachedSmtTag::Sat,
                    _ => continue,
                };
                map.insert((h1, h2, ln), tag);
            }
        }
    }
    map
}

fn global_smt_caches(
) -> &'static std::sync::Mutex<std::collections::HashMap<PathBuf, SmtCacheMap>> {
    static CACHES: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<PathBuf, SmtCacheMap>>,
    > = std::sync::OnceLock::new();
    CACHES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn record_smt_cache_entry(key: (u64, u64, usize), tag: CachedSmtTag) {
    let dir = resolve_erminea_cache_dir();
    let mut caches = global_smt_caches()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let map = caches
        .entry(dir.clone())
        .or_insert_with_key(|d| load_smt_cache_from_dir(d));
    if map.insert(key, tag) != Some(tag) && fs::create_dir_all(&dir).is_ok() {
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
            let line = format!("{:016x} {:016x} {} {}\n", key.0, key.1, key.2, tag_ch);
            let _ = f.write_all(line.as_bytes());
        }
    }
}

fn query_requests_model(smt2_query: &str) -> bool {
    smt2_query.contains("(get-value") || smt2_query.contains("(get-model")
}

/// Checks satisfiability without needing a model, using the persistent 128-bit cache for both
/// `unsat` (`U`) and `sat` (`S`) outcomes.
pub fn check_smtlib2_satisfiable(smt2_query: &str) -> SmtProofOutcome {
    run_smtlib2_impl(smt2_query, true)
}

/// Executes an SMT-LIB2 query with persistent 128-bit content-hash `unsat` caching and configurable budget.
pub fn run_smtlib2_query(smt2_query: &str) -> SmtProofOutcome {
    run_smtlib2_impl(smt2_query, !query_requests_model(smt2_query))
}

fn run_smtlib2_impl(smt2_query: &str, cache_sat: bool) -> SmtProofOutcome {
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
    if cache_enabled {
        let cache_dir = resolve_erminea_cache_dir();
        let hit = {
            let mut caches = global_smt_caches()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            caches
                .entry(cache_dir)
                .or_insert_with_key(|d| load_smt_cache_from_dir(d))
                .get(&cache_key)
                .copied()
        };
        match hit {
            Some(CachedSmtTag::Unsat) => {
                return SmtProofOutcome::UnsatProved {
                    solver: solver_name,
                };
            }
            Some(CachedSmtTag::Sat) if cache_sat && !query_requests_model(smt2_query) => {
                return SmtProofOutcome::SatCounterexample {
                    solver: solver_name,
                    model: String::new(),
                };
            }
            _ => {}
        }
    }

    run_smtlib2_uncached(
        solver_name,
        solver_bin,
        is_bw,
        cache_enabled,
        cache_key,
        cache_sat,
        smt2_query,
    )
}

pub fn par_map_ordered<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    if items.len() <= 1 {
        return items.iter().map(f).collect();
    }
    let max_jobs = env::var("ERMINEA_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(16)
        });
    let workers = max_jobs.min(items.len());
    if workers <= 1 {
        return items.iter().map(f).collect();
    }
    if PAR_MAP_ACTIVE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return items.iter().map(f).collect();
    }
    let _active_guard = ParMapResetGuard;
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let slots: std::sync::Mutex<Vec<Option<R>>> =
        std::sync::Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let val = f(&items[idx]);
                    let mut guard = slots.lock().unwrap_or_else(|e| e.into_inner());
                    guard[idx] = Some(val);
                }
            });
        }
    });
    slots
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .into_iter()
        .map(|opt| opt.expect("every parallel work slot must complete"))
        .collect()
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
    let tmo = env::var("ERMINEA_SMT_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(30_000);
    if is_bw {
        cmd.arg(format!("--time-limit={tmo}"));
    } else {
        cmd.arg(format!("-t:{tmo}"));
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

pub fn f32_ulp_diff(a: f32, b: f32) -> Option<u32> {
    if a.is_nan() && b.is_nan() {
        return Some(0);
    }
    if a.is_nan() || b.is_nan() {
        return None;
    }
    if a.is_infinite() || b.is_infinite() {
        return if a == b { Some(0) } else { None };
    }
    if a == 0.0 && b == 0.0 {
        return Some(0);
    }
    fn ordered(bits: u32) -> i32 {
        if (bits & 0x8000_0000) != 0 {
            (0x8000_0000u32.wrapping_sub(bits)) as i32
        } else {
            bits as i32
        }
    }
    Some(ordered(a.to_bits()).abs_diff(ordered(b.to_bits())))
}

pub use autotune::max_slice_abs_diff;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_ulp_diff_handles_signed_zero_infinities_and_crosses_zero_continuously() {
        assert_eq!(f32_ulp_diff(-0.0, 0.0), Some(0));
        let neg_min = -f32::from_bits(1);
        let pos_min = f32::from_bits(1);
        assert_eq!(f32_ulp_diff(neg_min, pos_min), Some(2));
        assert_eq!(f32_ulp_diff(f32::NAN, 1.0), None);
        assert_eq!(f32_ulp_diff(f32::MAX, f32::INFINITY), None);
        assert_eq!(f32_ulp_diff(f32::NEG_INFINITY, f32::MIN), None);
        assert_eq!(f32_ulp_diff(f32::INFINITY, f32::INFINITY), Some(0));
        assert_eq!(f32_ulp_diff(f32::INFINITY, f32::NEG_INFINITY), None);
    }
}
