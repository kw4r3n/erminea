#![allow(clippy::type_complexity)]
//! `autotune`: Closed-loop SMT-pruned & Roofline-guided Schedule IR autotuner
//! plus multi-capacity CPU vs `DEVICE_LOCAL` GPU scaling & break-even analyzer across
//! mixed `f32`/`i32`/`u32` columns, `(where ...)` filters, and `add`/`min`/`max`/`count` monoids.

use crate::{
    cpu_cache_aware_ceiling, diagnose_roofline, expr_contains_sin, gpu_device_ceiling,
    prove_kernel_schedule_smt, run_dynamic_cpu_words_kernel_so, BottleneckKind, SmtProofOutcome,
    VulkanComputeRunner,
};
use erminea_ir::{
    compile_kernel_plan, probe_mlir_toolchain, ExecutionTarget, KernelSchedule, LayoutBinding,
    MlirToolchain, PhysicalLayout, ScheduleModule, SinApproxMode,
};
use erminea_spec::{
    check_protocol, run_spec_kernel_typed, synthesize_typed_columns, AsyncGpuConvolverSpec,
    ColBuffer, EquivalencePolicy, KernelSpec, ReduceOp, ScalarType, SpecModule, TableSpec,
};
use std::collections::HashMap;
use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TUNE_SEQ: AtomicU64 = AtomicU64::new(1);

fn detect_cpu_simd_features(lanes: u32) -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if lanes >= 16
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("fma")
        {
            "+avx512f,+fma"
        } else if std::is_x86_feature_detected!("avx2") {
            if std::is_x86_feature_detected!("fma") {
                "+avx2,+fma"
            } else {
                "+avx2"
            }
        } else {
            ""
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = lanes;
        "+neon"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = lanes;
        ""
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutotuneTargetFilter {
    All,
    Cpu,
    Gpu,
}

impl AutotuneTargetFilter {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "all" | "both" => Ok(Self::All),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            other => Err(format!(
                "unknown `--target {other}` (expected `all`, `cpu`, or `gpu`)"
            )),
        }
    }

    pub fn includes_cpu(self) -> bool {
        matches!(self, Self::All | Self::Cpu)
    }

    pub fn includes_gpu(self) -> bool {
        matches!(self, Self::All | Self::Gpu)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SmtPrunedMode {
    pub sin_approx: String,
    pub contract_fma: bool,
    pub certified_univariate_sin_err: Option<f32>,
    pub failed_obligation: String,
    pub solver: String,
    pub counterexample_excerpt: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedCandidate {
    pub rank: usize,
    pub schedule_name: String,
    pub backend: String,
    pub width_or_workgroup: u32,
    pub tile_steps: usize,
    pub stage_workgroup_shared: bool,
    pub gpu_tree_reduce: bool,
    pub device_local_vram: bool,
    pub contract_fma: bool,
    pub sin_approx: String,
    pub output_buffer_floats: usize,
    pub silicon_equiv_passed: bool,
    pub max_reduce_step_abs_err: f64,
    pub max_column_abs_err: f64,
    pub per_single_step_ns: f64,
    pub per_single_step_e2e_dma_ns: Option<f64>,
    pub achieved_gflops: f64,
    pub achieved_bw_gbps: f64,
    pub ipc: Option<f64>,
    pub bottleneck: BottleneckKind,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AutotuneWinnerSummary {
    pub schedule_name: String,
    pub backend: String,
    pub per_single_step_ns: f64,
    pub per_single_step_e2e_dma_ns: Option<f64>,
    pub achieved_gflops: f64,
    pub speedup_vs_untiled_baseline: f64,
    pub max_reduce_step_abs_err: f64,
    pub sched_sexp: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AutotuneReport {
    pub spec_name: String,
    pub kernel_name: String,
    pub table_name: String,
    pub capacity: usize,
    pub hot_columns: Vec<String>,
    pub cold_columns: Vec<String>,
    pub protocols_passed: bool,
    pub total_search_ms: u64,
    pub candidates_evaluated_on_silicon: usize,
    pub smt_pruned_modes: Vec<SmtPrunedMode>,
    pub failed_candidates: Vec<String>,
    pub best_overall: Option<AutotuneWinnerSummary>,
    pub best_cpu: Option<AutotuneWinnerSummary>,
    pub best_gpu: Option<AutotuneWinnerSummary>,
    pub leaderboard: Vec<EvaluatedCandidate>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapacityScalingPoint {
    pub capacity: usize,
    pub best_cpu_schedule: String,
    pub cpu_ns_per_step: f64,
    pub cpu_gflops: f64,
    pub best_gpu_schedule: String,
    pub gpu_workgroup: u32,
    pub gpu_tile_steps: usize,
    pub gpu_vram_ns_per_step: f64,
    pub gpu_vram_gflops: f64,
    pub gpu_vram_tflops: f64,
    pub gpu_e2e_dma_ns_per_step: Option<f64>,
    pub legacy_bar_notree_gpu_ns_per_step: Option<f64>,
    pub legacy_bar_notree_e2e_ns_per_step: Option<f64>,
    pub tree_vram_speedup_over_legacy_bar: Option<f64>,
    pub gpu_vram_speedup_over_cpu: f64,
    pub gpu_e2e_dma_speedup_over_cpu: Option<f64>,
    pub silicon_equiv_passed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapacityScalingReport {
    pub spec_name: String,
    pub kernel_name: String,
    pub reduce_op: Option<String>,
    pub gpu_device_name: String,
    pub verified_sin_approx: String,
    pub verified_contract_fma: bool,
    pub smt_pruned_modes: Vec<SmtPrunedMode>,
    pub vram_resident_gpu_break_even_capacity: Option<usize>,
    pub pcie_roundtrip_gpu_break_even_capacity: Option<usize>,
    pub peak_cpu_gflops: f64,
    pub peak_gpu_gflops: f64,
    pub peak_gpu_tflops: f64,
    pub total_sweep_ms: u64,
    pub points: Vec<CapacityScalingPoint>,
}

erminea_spec::impl_struct_to_json!(SmtPrunedMode {
    sin_approx,
    contract_fma,
    certified_univariate_sin_err,
    failed_obligation,
    solver,
    counterexample_excerpt,
});

erminea_spec::impl_struct_to_json!(EvaluatedCandidate {
    rank,
    schedule_name,
    backend,
    width_or_workgroup,
    tile_steps,
    stage_workgroup_shared,
    gpu_tree_reduce,
    device_local_vram,
    contract_fma,
    sin_approx,
    output_buffer_floats,
    silicon_equiv_passed,
    max_reduce_step_abs_err,
    max_column_abs_err,
    per_single_step_ns,
    per_single_step_e2e_dma_ns,
    achieved_gflops,
    achieved_bw_gbps,
    ipc,
    bottleneck,
});

erminea_spec::impl_struct_to_json!(AutotuneWinnerSummary {
    schedule_name,
    backend,
    per_single_step_ns,
    per_single_step_e2e_dma_ns,
    achieved_gflops,
    speedup_vs_untiled_baseline,
    max_reduce_step_abs_err,
    sched_sexp,
});

erminea_spec::impl_struct_to_json!(AutotuneReport {
    spec_name,
    kernel_name,
    table_name,
    capacity,
    hot_columns,
    cold_columns,
    protocols_passed,
    total_search_ms,
    candidates_evaluated_on_silicon,
    smt_pruned_modes,
    failed_candidates,
    best_overall,
    best_cpu,
    best_gpu,
    leaderboard,
});

erminea_spec::impl_struct_to_json!(CapacityScalingPoint {
    capacity,
    best_cpu_schedule,
    cpu_ns_per_step,
    cpu_gflops,
    best_gpu_schedule,
    gpu_workgroup,
    gpu_tile_steps,
    gpu_vram_ns_per_step,
    gpu_vram_gflops,
    gpu_vram_tflops,
    gpu_e2e_dma_ns_per_step,
    legacy_bar_notree_gpu_ns_per_step,
    legacy_bar_notree_e2e_ns_per_step,
    tree_vram_speedup_over_legacy_bar,
    gpu_vram_speedup_over_cpu,
    gpu_e2e_dma_speedup_over_cpu,
    silicon_equiv_passed,
});

erminea_spec::impl_struct_to_json!(CapacityScalingReport {
    spec_name,
    kernel_name,
    reduce_op,
    gpu_device_name,
    verified_sin_approx,
    verified_contract_fma,
    smt_pruned_modes,
    vram_resident_gpu_break_even_capacity,
    pcie_roundtrip_gpu_break_even_capacity,
    peak_cpu_gflops,
    peak_gpu_gflops,
    peak_gpu_tflops,
    total_sweep_ms,
    points,
});

fn kernel_uses_sin(kernel: &KernelSpec) -> bool {
    kernel.all_reduces().into_iter().any(|(_, e)| expr_contains_sin(e))
        || kernel.updates.iter().any(|(_, e)| expr_contains_sin(e))
        || kernel.scans.iter().any(|s| expr_contains_sin(&s.expr))
        || kernel.compacts.iter().any(|c| expr_contains_sin(&c.pred))
        || kernel.stencils.iter().any(|st| {
            expr_contains_sin(&st.radius_expr)
                || st.states.iter().any(|v| expr_contains_sin(&v.init))
                || st.accs.iter().any(|v| expr_contains_sin(&v.init))
                || st.step_lets.iter().any(|(_, e)| expr_contains_sin(e))
                || st.step_next.iter().any(|(_, e)| expr_contains_sin(e))
                || st.after_pass.iter().any(|(_, e)| expr_contains_sin(e))
                || st.commits.iter().any(|(_, e)| expr_contains_sin(e))
        })
}

/// Evaluates column-wise equivalence across row-local `update` columns, prefix-sum `scan` columns,
/// and 32-bit exact integer / `compact` index columns.
#[allow(clippy::too_many_arguments)]
pub fn check_kernel_columns_and_reduce_equivalence(
    kernel: &KernelSpec,
    hot_cols: &[erminea_ir::HotColPlan],
    capacity: usize,
    tile_steps: usize,
    spec_outs: &[f32],
    hw_outs: &[f32],
    max_red_err: f64,
    spec_cols: &HashMap<String, ColBuffer>,
    hw_col_words: &[Vec<u32>],
    out_finite: bool,
) -> (bool, f64, f64, f64) {
    let mut max_local_f32_err = 0.0f64;
    let mut max_prefix_f32_err = 0.0f64;
    let mut max_reported_col_err = 0.0f64;
    let mut int_exact_ok = true;
    let mut exact_bits_cols_ok = true;
    let mut ulp_cols_ok = true;
    let mut all_finite = out_finite;

    for (i, hc) in hot_cols.iter().enumerate() {
        let mut after_col = spec_cols[&hc.name].clone();
        after_col.update_from_raw_u32_words(&hw_col_words[i]);
        all_finite &= after_col.all_finite();
        if hc.mutated {
            if matches!(kernel.equivalence, EquivalencePolicy::ExactBits)
                && spec_cols[&hc.name].to_raw_u32_words() != hw_col_words[i]
            {
                exact_bits_cols_ok = false;
            }
            let err = spec_cols[&hc.name].max_abs_diff(&after_col);
            max_reported_col_err = max_reported_col_err.max(err);
            if hc.ty != ScalarType::F32 {
                if err != 0.0 {
                    int_exact_ok = false;
                }
            } else {
                let is_prefix_add_scan = kernel.scans.iter().any(|s| {
                    s.dst_col == hc.name && matches!(s.op, ReduceOp::Add | ReduceOp::Count)
                });
                if is_prefix_add_scan {
                    max_prefix_f32_err = max_prefix_f32_err.max(err);
                } else {
                    if let (
                        EquivalencePolicy::MaxUlp { max_ulp, .. },
                        ColBuffer::F32(sv),
                        ColBuffer::F32(hv),
                    ) = (kernel.equivalence, &spec_cols[&hc.name], &after_col)
                    {
                        let col_ulp_budget = max_ulp.saturating_mul(tile_steps.max(1) as u32);
                        if !sv
                            .iter()
                            .zip(hv.iter())
                            .all(|(&a, &b)| matches!(crate::f32_ulp_diff(a, b), Some(d) if d <= col_ulp_budget))
                        {
                            ulp_cols_ok = false;
                        }
                    }
                    max_local_f32_err = max_local_f32_err.max(err);
                }
            }
        }
    }

    let all_reds = kernel.all_reduces();
    let num_reds = all_reds.len();
    let mut base_ok = true;
    let mut rb = 0.0f64;
    let mut cb = 0.0f64;
    let passed_local_col_err = if matches!(kernel.equivalence, EquivalencePolicy::MaxUlp { .. }) {
        0.0
    } else {
        max_local_f32_err
    };
    if num_reds > 1 && spec_outs.len() == tile_steps * num_reds && hw_outs.len() == tile_steps * num_reds {
        for (ri, (red_op, _)) in all_reds.iter().enumerate() {
            let s_slot: Vec<f32> = (0..tile_steps).map(|st| spec_outs[st * num_reds + ri]).collect();
            let h_slot: Vec<f32> = (0..tile_steps).map(|st| hw_outs[st * num_reds + ri]).collect();
            let slot_err = s_slot
                .iter()
                .zip(h_slot.iter())
                .map(|(&a, &b)| {
                    if a.is_nan() && b.is_nan() {
                        0.0
                    } else if a.is_nan() || b.is_nan() {
                        f64::INFINITY
                    } else {
                        ((a as f64) - (b as f64)).abs()
                    }
                })
                .fold(0.0f64, f64::max);
            let (ok_r, rb_r, cb_r) = check_multi_row_equivalence_for_op(
                kernel.equivalence,
                Some(*red_op),
                capacity,
                tile_steps,
                &s_slot,
                &h_slot,
                slot_err,
                if ri == 0 { passed_local_col_err } else { 0.0 },
                all_finite,
            );
            base_ok &= ok_r;
            rb = rb.max(rb_r);
            cb = cb.max(cb_r);
        }
    } else {
        let kernel_red_op = kernel.reduce.as_ref().map(|(op, _)| *op);
        let (ok0, rb0, cb0) = check_multi_row_equivalence_for_op(
            kernel.equivalence,
            kernel_red_op,
            capacity,
            tile_steps,
            spec_outs,
            hw_outs,
            max_red_err,
            passed_local_col_err,
            all_finite,
        );
        base_ok = ok0;
        rb = rb0;
        cb = cb0;
    }
    let has_f32_add_scan = kernel.scans.iter().any(|s| {
        hot_cols
            .iter()
            .any(|hc| hc.name == s.dst_col && hc.ty == ScalarType::F32)
            && matches!(s.op, ReduceOp::Add | ReduceOp::Count)
    });
    let (prefix_ok, prefix_budget, _) = if has_f32_add_scan {
        // An `f32` `scan add/count` column accumulates up to `capacity` terms per step;
        // under `ExactBits`, sequential vs parallel `f32` prefix sum must still be 0-bit exact,
        // while under `MaxAbsErr`/`MaxUlp` its rounding budget scales with `ReduceOp::Add`.
        check_multi_row_equivalence_for_op(
            kernel.equivalence,
            Some(ReduceOp::Add),
            capacity,
            tile_steps,
            &[],
            &[],
            max_prefix_f32_err,
            0.0,
            all_finite,
        )
    } else {
        (true, cb, cb)
    };
    let reported_col_budget = if has_f32_add_scan {
        cb.max(prefix_budget)
    } else {
        cb
    };
    (
        base_ok && prefix_ok && int_exact_ok && exact_bits_cols_ok && ulp_cols_ok,
        rb,
        reported_col_budget,
        max_reported_col_err,
    )
}

pub fn factor_2d_grid_capacity(cap: usize) -> (i32, i32) {
    let root = (cap as f64).sqrt().floor() as usize;
    for w in (1..=root.max(1)).rev() {
        if cap.is_multiple_of(w) {
            return ((cap / w) as i32, w as i32);
        }
    }
    (cap as i32, 1)
}

fn partition_hot_cold_columns_for_spec(
    table: &TableSpec,
    spec: &SpecModule,
) -> Result<(Vec<String>, Vec<String>), String> {
    let mut ref_cols: Vec<String> = Vec::new();
    for k in spec.kernels.iter().filter(|k| k.table == table.name) {
        for c in k.referenced_columns() {
            if !ref_cols.contains(&c) {
                ref_cols.push(c);
            }
        }
    }
    let mut hot = Vec::new();
    let mut cold = Vec::new();

    for col in &table.columns {
        if ref_cols.iter().any(|r| r == &col.name) {
            if !col.ty.is_hot_kernel_scalar() {
                return Err(format!(
                    "spec `{}` references non-32-bit column `{}` ({:?})",
                    spec.name, col.name, col.ty
                ));
            }
            hot.push(col.name.clone());
        } else {
            cold.push(col.name.clone());
        }
    }

    if hot.is_empty() {
        for col in &table.columns {
            if col.ty.is_hot_kernel_scalar() {
                hot.push(col.name.clone());
            }
        }
    }
    if hot.is_empty() {
        return Err(format!(
            "table `{}` has no 32-bit (`f32`/`i32`/`u32`) hot columns for spec `{}`",
            table.name, spec.name
        ));
    }
    Ok((hot, cold))
}

pub fn max_slice_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            if x.is_nan() && y.is_nan() {
                0.0
            } else if x.is_nan() || y.is_nan() {
                f64::INFINITY
            } else {
                ((x as f64) - (y as f64)).abs()
            }
        })
        .fold(0.0f64, f64::max)
}

#[allow(clippy::too_many_arguments)]
pub fn check_multi_row_equivalence_for_op(
    policy: EquivalencePolicy,
    reduce_op: Option<ReduceOp>,
    capacity: usize,
    tile_steps: usize,
    spec_outs: &[f32],
    hw_outs: &[f32],
    max_red_err: f64,
    max_col_err: f64,
    all_finite: bool,
) -> (bool, f64, f64) {
    let col_scale = (tile_steps as f64).max(1.0);
    let red_scale = match reduce_op {
        Some(ReduceOp::Min | ReduceOp::Max) => col_scale,
        _ => (capacity as f64).sqrt().max(1.0) + 0.15 * (capacity as f64) + col_scale,
    };
    match policy {
        EquivalencePolicy::ExactBits => {
            let ok = all_finite
                && spec_outs
                    .iter()
                    .zip(hw_outs)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && max_col_err == 0.0;
            (ok, 0.0, 0.0)
        }
        EquivalencePolicy::MaxUlp {
            max_ulp,
            forbid_nan_inf,
        } => {
            let tol = (max_ulp as f64) * (f32::EPSILON as f64);
            let rb = tol * red_scale;
            let cb = tol * col_scale;
            let red_ulp_ok = !spec_outs.is_empty()
                && spec_outs
                    .iter()
                    .zip(hw_outs)
                    .all(|(&a, &b)| matches!(crate::f32_ulp_diff(a, b), Some(d) if d <= max_ulp) || ((a as f64) - (b as f64)).abs() <= rb);
            let ok = (!forbid_nan_inf || all_finite)
                && (max_red_err <= rb || red_ulp_ok)
                && max_col_err <= cb;
            (ok, rb, cb)
        }
        EquivalencePolicy::MaxAbsErr {
            max_abs_err,
            forbid_nan_inf,
        } => {
            let rb = max_abs_err * red_scale;
            let cb = max_abs_err * col_scale;
            let ok = (!forbid_nan_inf || all_finite) && max_red_err <= rb && max_col_err <= cb;
            (ok, rb, cb)
        }
    }
}

struct OracleCache {
    init_cols: HashMap<String, ColBuffer>,
    by_steps: HashMap<usize, (Vec<f32>, HashMap<String, ColBuffer>)>,
}

impl OracleCache {
    fn new(table: &TableSpec) -> Self {
        Self {
            init_cols: synthesize_typed_columns(table),
            by_steps: HashMap::new(),
        }
    }

    fn get_or_run(
        &mut self,
        table: &TableSpec,
        kernel: &KernelSpec,
        steps: usize,
    ) -> Result<&(Vec<f32>, HashMap<String, ColBuffer>), String> {
        if !self.by_steps.contains_key(&steps) {
            let mut cols = self.init_cols.clone();
            let outs = if kernel.num_reduces() > 1 {
                erminea_spec::run_spec_kernel_multi_reduce_typed(
                    table, kernel, &mut cols, None, steps,
                )?
            } else {
                run_spec_kernel_typed(table, kernel, &mut cols, steps)?
            };
            self.by_steps.insert(steps, (outs, cols));
        }
        Ok(&self.by_steps[&steps])
    }
}

fn prescreen_algebraic_modes_for_spec(
    table: &TableSpec,
    kernels: &[KernelSpec],
) -> Result<(Vec<(SinApproxMode, bool)>, Vec<SmtPrunedMode>), String> {
    let table_kernels: Vec<&KernelSpec> =
        kernels.iter().filter(|k| k.table == table.name).collect();
    let uses_sin = table_kernels.iter().any(|k| kernel_uses_sin(k));
    let candidate_modes: &[SinApproxMode] = if uses_sin {
        &SinApproxMode::ALL_BY_COST_ASC
    } else {
        &[SinApproxMode::ChebyshevDeg7Fma]
    };

    let mut valid_modes: Vec<(SinApproxMode, bool)> = Vec::new();
    let mut smt_pruned_modes: Vec<SmtPrunedMode> = Vec::new();

    for &mode in candidate_modes {
        let mut all_fma_ok = true;
        let mut first_fail_rep = None;
        for &k in &table_kernels {
            let probe = KernelSchedule {
                kernel_name: k.name.clone(),
                target: ExecutionTarget::Cpu {
                    features: detect_cpu_simd_features(8).to_string(),
                },
                tile_steps: 1,
                contract_fma: true,
                stage_workgroup_shared: false,
                gpu_tree_reduce: false,
                device_local_vram: false,
                sin_approx: mode,
            };
            let rep = prove_kernel_schedule_smt(table, k, &probe);
            if !rep.all_proved {
                all_fma_ok = false;
                if first_fail_rep.is_none() {
                    first_fail_rep = Some(rep);
                }
                break;
            }
        }
        if all_fma_ok {
            valid_modes.push((mode, true));
        } else {
            let mut all_nofma_ok = true;
            for &k in &table_kernels {
                let probe_nofma = KernelSchedule {
                    kernel_name: k.name.clone(),
                    target: ExecutionTarget::Cpu {
                        features: detect_cpu_simd_features(8).to_string(),
                    },
                    tile_steps: 1,
                    contract_fma: false,
                    stage_workgroup_shared: false,
                    gpu_tree_reduce: false,
                    device_local_vram: false,
                    sin_approx: mode,
                };
                let rep_nofma = prove_kernel_schedule_smt(table, k, &probe_nofma);
                if !rep_nofma.all_proved {
                    all_nofma_ok = false;
                    break;
                }
            }
            if all_nofma_ok {
                valid_modes.push((mode, false));
            } else if let Some(rep) = first_fail_rep {
                if let Some(failed) = rep
                    .obligations
                    .iter()
                    .find(|o| !matches!(o.outcome, SmtProofOutcome::UnsatProved { .. }))
                {
                    let (solver, excerpt) = match &failed.outcome {
                        SmtProofOutcome::SatCounterexample { solver, model } => {
                            let one_line = model
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty() && *l != "(" && *l != ")")
                                .collect::<Vec<_>>()
                                .join(" ; ");
                            (solver.clone(), one_line)
                        }
                        other => ("smt".to_string(), format!("{other:?}")),
                    };
                    smt_pruned_modes.push(SmtPrunedMode {
                        sin_approx: mode.as_sexp_str().to_string(),
                        contract_fma: true,
                        certified_univariate_sin_err: rep.certified_univariate_sin_err,
                        failed_obligation: failed.name.clone(),
                        solver,
                        counterexample_excerpt: excerpt,
                    });
                }
            }
        }
    }

    if valid_modes.is_empty() {
        return Err(format!(
            "all candidate schedules for table `{}` were rejected by Bitwuzla QF_BVFP",
            table.name
        ));
    }

    Ok((valid_modes, smt_pruned_modes))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_cpu_candidate(
    tc: &MlirToolchain,
    spec: &SpecModule,
    table: &TableSpec,
    kernel: &KernelSpec,
    sched: &ScheduleModule,
    lanes: u32,
    oracle: &mut OracleCache,
) -> Result<EvaluatedCandidate, String> {
    let ks = &sched.kernel_schedules[0];
    let plan = compile_kernel_plan(spec, sched, Some(&kernel.name))?;
    let seq = TUNE_SEQ.fetch_add(1, Ordering::Relaxed);
    let so_guard = crate::TempFileGuard(env::temp_dir().join(format!(
        "erminea_tune_cpu_{}_{}.so",
        std::process::id(),
        seq
    )));
    let so_path = &so_guard.0;
    tc.compile_cpu_shared_lib(&plan.mlir_source, so_path)?;

    let voice_steps = plan.capacity.max(1).saturating_mul(plan.tile_steps.max(1));
    let iters = (24_576_000usize / voice_steps).clamp(8, 80_000) as u32;

    let mut hw_col_words: Vec<Vec<u32>> = plan
        .hot_columns
        .iter()
        .map(|hc| oracle.init_cols[&hc.name].to_raw_u32_words())
        .collect();
    let hw_out_len = plan
        .output_buffer_len
        .max(plan.tile_steps * kernel.num_reduces());
    let mut hw_outs = vec![0.0f32; hw_out_len];

    let cpu_perf = {
        let mut slices: Vec<&mut [u32]> =
            hw_col_words.iter_mut().map(|v| v.as_mut_slice()).collect();
        run_dynamic_cpu_words_kernel_so(
            so_path,
            &plan.entry_symbol,
            &mut slices,
            &mut hw_outs,
            iters,
        )?
    };

    let (spec_outs, spec_cols) = oracle.get_or_run(table, kernel, plan.tile_steps)?;
    let max_red_err = if plan.reduce_op.is_some() {
        max_slice_abs_diff(spec_outs, &hw_outs)
    } else {
        0.0
    };
    let out_finite = hw_outs.iter().all(|v| v.is_finite());
    let (equiv_ok, _, _, max_col_err) = check_kernel_columns_and_reduce_equivalence(
        kernel,
        &plan.hot_columns,
        plan.capacity,
        plan.tile_steps,
        spec_outs,
        &hw_outs,
        max_red_err,
        spec_cols,
        &hw_col_words,
        out_finite,
    );

    let ceiling = cpu_cache_aware_ceiling(plan.working_set_bytes);
    let roof = diagnose_roofline(
        &ceiling,
        plan.flops_per_call * (iters as u64),
        plan.bytes_per_call * (iters as u64),
        cpu_perf.total_wall_ns,
    );

    Ok(EvaluatedCandidate {
        rank: 0,
        schedule_name: sched.name.clone(),
        backend: "cpu_llvm".to_string(),
        width_or_workgroup: lanes,
        tile_steps: plan.tile_steps,
        stage_workgroup_shared: false,
        gpu_tree_reduce: false,
        device_local_vram: false,
        contract_fma: ks.contract_fma,
        sin_approx: ks.sin_approx.as_sexp_str().to_string(),
        output_buffer_floats: plan.output_buffer_len,
        silicon_equiv_passed: equiv_ok,
        max_reduce_step_abs_err: max_red_err,
        max_column_abs_err: max_col_err,
        per_single_step_ns: cpu_perf.per_iter_ns / (plan.tile_steps as f64),
        per_single_step_e2e_dma_ns: None,
        achieved_gflops: roof.achieved_gflops,
        achieved_bw_gbps: roof.achieved_bw_gbps,
        ipc: cpu_perf.ipc,
        bottleneck: roof.bottleneck,
    })
}

pub fn init_gpu_output_words(
    output_buffer_len: usize,
    output_elems_per_step: usize,
    tile_steps: usize,
    all_red_ops: &[ReduceOp],
    single_reduce_op: Option<ReduceOp>,
) -> Vec<u32> {
    let mut gpu_raw_out_words = vec![0u32; output_buffer_len];
    if all_red_ops.len() > 1 {
        let per_red_elems = (output_elems_per_step / all_red_ops.len()).max(1);
        for step in 0..tile_steps {
            for (ri, rop) in all_red_ops.iter().enumerate() {
                let s = (step * all_red_ops.len() + ri) * per_red_elems;
                let end = (s + per_red_elems).min(gpu_raw_out_words.len());
                if s < end {
                    gpu_raw_out_words[s..end].fill(rop.identity_f32().to_bits());
                }
            }
        }
    } else if let Some(op) = single_reduce_op {
        gpu_raw_out_words.fill(op.identity_f32().to_bits());
    }
    gpu_raw_out_words
}

pub fn fold_gpu_output_words(
    gpu_raw_out: &[f32],
    output_elems_per_step: usize,
    tile_steps: usize,
    all_red_ops: &[ReduceOp],
    single_reduce_op: Option<ReduceOp>,
) -> Vec<f32> {
    let num_reds = all_red_ops.len();
    let mut hw_outs = vec![0.0f32; tile_steps * num_reds.max(1)];
    if num_reds > 1 {
        let per_red_elems = (output_elems_per_step / num_reds).max(1);
        for step in 0..tile_steps {
            for (ri, red_op) in all_red_ops.iter().enumerate() {
                let s = (step * num_reds + ri) * per_red_elems;
                let ident = red_op.identity_f32();
                let val = gpu_raw_out
                    .get(s..s + per_red_elems)
                    .map(|sl| {
                        sl.iter()
                            .copied()
                            .fold(ident, |acc, v| red_op.combine_f32(acc, v))
                    })
                    .unwrap_or(ident);
                hw_outs[step * num_reds + ri] = val;
            }
        }
    } else if let Some(red_op) = single_reduce_op {
        let stride = output_elems_per_step;
        let ident = red_op.identity_f32();
        for (step, slot) in hw_outs.iter_mut().enumerate() {
            let s = step * stride;
            *slot = gpu_raw_out[s..s + stride]
                .iter()
                .copied()
                .fold(ident, |acc, v| red_op.combine_f32(acc, v));
        }
    }
    hw_outs
}

#[allow(clippy::too_many_arguments)]
fn evaluate_gpu_candidate(
    tc: &MlirToolchain,
    runner: &VulkanComputeRunner,
    spec: &SpecModule,
    table: &TableSpec,
    kernel: &KernelSpec,
    sched: &ScheduleModule,
    wg_size: u32,
    oracle: &mut OracleCache,
) -> Result<EvaluatedCandidate, String> {
    let ks = &sched.kernel_schedules[0];
    let plan = compile_kernel_plan(spec, sched, Some(&kernel.name))?;
    let seq = TUNE_SEQ.fetch_add(1, Ordering::Relaxed);
    let spv_guard = crate::TempFileGuard(env::temp_dir().join(format!(
        "erminea_tune_gpu_{}_{}.spv",
        std::process::id(),
        seq
    )));
    let spv_words = tc.compile_gpu_spirv(&plan.mlir_source, &spv_guard.0)?;
    drop(spv_guard);

    let voice_steps = plan.capacity.max(1).saturating_mul(plan.tile_steps.max(1));
    let iters = (65_536_000usize / voice_steps).clamp(32, 2_000) as u32;

    let mut hw_col_words: Vec<Vec<u32>> = plan
        .hot_columns
        .iter()
        .map(|hc| oracle.init_cols[&hc.name].to_raw_u32_words())
        .collect();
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
        for c in &mut hw_col_words {
            bindings.push(c.as_mut_slice());
        }
        bindings.push(gpu_raw_out_words.as_mut_slice());
        runner.run_word_storage_kernel_ext(
            &spv_words,
            &plan.entry_symbol,
            workgroups_x,
            &mut bindings,
            iters,
            plan.device_local_vram,
        )?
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

    let (spec_outs, spec_cols) = oracle.get_or_run(table, kernel, plan.tile_steps)?;
    let max_red_err = if plan.reduce_op.is_some() {
        max_slice_abs_diff(spec_outs, &hw_outs)
    } else {
        0.0
    };
    let out_finite = gpu_raw_out.iter().all(|v| v.is_finite());
    let (equiv_ok, _, _, max_col_err) = check_kernel_columns_and_reduce_equivalence(
        kernel,
        &plan.hot_columns,
        plan.capacity,
        plan.tile_steps,
        spec_outs,
        &hw_outs,
        max_red_err,
        spec_cols,
        &hw_col_words,
        out_finite,
    );

    let measured_ns = gpu_perf
        .total_gpu_ns
        .unwrap_or(gpu_perf.total_host_wall_ns);
    let ceiling = gpu_device_ceiling(runner.device_name(), !gpu_perf.vram_device_local);
    let roof = diagnose_roofline(
        &ceiling,
        plan.flops_per_call * (iters as u64),
        plan.bytes_per_call * (iters as u64),
        measured_ns,
    );
    let per_dispatch_ns = gpu_perf
        .per_iter_gpu_ns
        .unwrap_or((gpu_perf.total_host_wall_ns as f64) / (iters as f64));
    let per_step_e2e = gpu_perf
        .single_e2e_with_dma_gpu_ns
        .map(|ns| ns / (plan.tile_steps as f64));

    let mem_label = if gpu_perf.vram_device_local {
        "DEVICE_LOCAL_VRAM"
    } else {
        "HOST_COHERENT_BAR"
    };

    Ok(EvaluatedCandidate {
        rank: 0,
        schedule_name: sched.name.clone(),
        backend: format!("gpu_vulkan ({}, {mem_label})", runner.device_name()),
        width_or_workgroup: wg_size,
        tile_steps: plan.tile_steps,
        stage_workgroup_shared: ks.stage_workgroup_shared,
        gpu_tree_reduce: plan.gpu_tree_reduce,
        device_local_vram: gpu_perf.vram_device_local,
        contract_fma: ks.contract_fma,
        sin_approx: ks.sin_approx.as_sexp_str().to_string(),
        output_buffer_floats: plan.output_buffer_len,
        silicon_equiv_passed: equiv_ok,
        max_reduce_step_abs_err: max_red_err,
        max_column_abs_err: max_col_err,
        per_single_step_ns: per_dispatch_ns / (plan.tile_steps as f64),
        per_single_step_e2e_dma_ns: per_step_e2e,
        achieved_gflops: roof.achieved_gflops,
        achieved_bw_gbps: roof.achieved_bw_gbps,
        ipc: None,
        bottleneck: roof.bottleneck,
    })
}

/// Runs closed-loop SMT-pruned & Roofline-guided Schedule IR autotuning for `spec`.
pub fn autotune_spec(
    spec: &SpecModule,
    filter: AutotuneTargetFilter,
) -> Result<(AutotuneReport, Option<ScheduleModule>, Option<ScheduleModule>), String> {
    let t0 = Instant::now();

    for proto in &spec.protocols {
        let machine = AsyncGpuConvolverSpec::from_declarative(proto);
        if let Err(v) = check_protocol(&machine, 50_000) {
            return Err(format!(
                "Spec protocol `{}` failed exhaustive BFS check before autotuning: {v:?}",
                proto.name
            ));
        }
    }

    let kernel = spec
        .kernels
        .first()
        .ok_or_else(|| format!("spec `{}` contains no `(kernel ...)` to autotune", spec.name))?;
    let table = spec
        .find_table(&kernel.table)
        .ok_or_else(|| format!("table `{}` not found in spec `{}`", kernel.table, spec.name))?;

    let (hot_cols, cold_cols) = partition_hot_cold_columns_for_spec(table, spec)?;
    let (Some(tc), _) = probe_mlir_toolchain() else {
        return Err(
            "MLIR toolchain (`mlir-opt`, `mlir-translate`, `clang`) not found".to_string(),
        );
    };

    let (valid_modes, smt_pruned_modes) = prescreen_algebraic_modes_for_spec(table, &spec.kernels)?;
    let primary_alg = valid_modes[0];
    let secondary_alg = valid_modes.get(1).copied();

    let mut oracle = OracleCache::new(table);
    let mut evaluated: Vec<(EvaluatedCandidate, ScheduleModule, bool)> = Vec::new();
    let mut failed_candidates: Vec<String> = Vec::new();

    if filter.includes_cpu() {
        let valid_lanes: Vec<u32> = [4u32, 8, 16]
            .into_iter()
            .filter(|&l| table.capacity >= (l as usize) && table.capacity % (l as usize) == 0)
            .collect();
        let is_multi_stage = spec.kernels.len() > 1 || !kernel.stencils.is_empty();
        let tile_grid: &[usize] = if is_multi_stage {
            &[1usize]
        } else {
            &[1usize, 16, 64, 128]
        };

        let mut cpu_jobs: Vec<(u32, usize, (SinApproxMode, bool))> = Vec::new();
        for &lanes in &valid_lanes {
            for &ts in tile_grid {
                cpu_jobs.push((lanes, ts, primary_alg));
            }
        }
        if let Some(sec_alg) = secondary_alg {
            for &lanes in valid_lanes.iter().filter(|&&l| l == 8 || l == 16) {
                cpu_jobs.push((lanes, 64, sec_alg));
            }
        }

        for (lanes, ts, (approx_mode, fma)) in cpu_jobs {
            let features = detect_cpu_simd_features(lanes);
            let sched_name = format!(
                "{}_cpu_l{}_t{}_{}",
                spec.name,
                lanes,
                ts,
                approx_mode.as_sexp_str()
            );
            let sched = ScheduleModule {
                name: sched_name,
                binds_spec: spec.name.clone(),
                layouts: vec![LayoutBinding {
                    spec_table: table.name.clone(),
                    hot_columns: hot_cols.clone(),
                    cold_columns: cold_cols.clone(),
                    hot_layout: PhysicalLayout::AoSoA {
                        lane_width: lanes,
                        align_bytes: 64,
                    },
                }],
                kernel_schedules: spec
                    .kernels
                    .iter()
                    .enumerate()
                    .map(|(k_idx, k)| KernelSchedule {
                        kernel_name: k.name.clone(),
                        target: ExecutionTarget::Cpu {
                            features: features.to_string(),
                        },
                        tile_steps: if k_idx == 0 { ts } else { 1 },
                        contract_fma: fma,
                        stage_workgroup_shared: false,
                        gpu_tree_reduce: false,
                        device_local_vram: false,
                        sin_approx: approx_mode,
                    })
                    .collect(),
            };

            match evaluate_cpu_candidate(&tc, spec, table, kernel, &sched, lanes, &mut oracle) {
                Ok(cand) if cand.silicon_equiv_passed => {
                    evaluated.push((cand, sched, true));
                }
                Ok(cand) => {
                    failed_candidates.push(format!(
                        "{}: silicon equivalence failed (max_red_err={:.3e}, max_col_err={:.3e})",
                        cand.schedule_name, cand.max_reduce_step_abs_err, cand.max_column_abs_err
                    ));
                }
                Err(e) => {
                    failed_candidates.push(format!("{}: {e}", sched.name));
                }
            }
        }
    }

    if filter.includes_gpu() {
        let runner = match VulkanComputeRunner::new() {
            Ok(r) => Some(r),
            Err(e) => {
                failed_candidates.push(format!("gpu_init: {e}"));
                None
            }
        };
        if let Some(runner) = runner {
            let valid_wgs: Vec<u32> = [32u32, 64, 128, 256]
                .into_iter()
                .filter(|&wg| (wg as usize) <= table.capacity.max(32))
                .collect();

            let mut gpu_jobs: Vec<(u32, usize, bool, bool, bool, (SinApproxMode, bool))> =
                Vec::new();
            let has_scan_or_compact = !kernel.scans.is_empty() || !kernel.compacts.is_empty();
            let is_multi_stage = spec.kernels.len() > 1 || !kernel.stencils.is_empty();
            for &wg in &valid_wgs {
                gpu_jobs.push((wg, 1, false, false, false, primary_alg));
                if is_multi_stage {
                    gpu_jobs.push((wg, 1, false, true, true, primary_alg));
                } else {
                    if !has_scan_or_compact {
                        gpu_jobs.push((wg, 64, true, false, false, primary_alg));
                    }
                    gpu_jobs.push((wg, 64, true, true, true, primary_alg));
                    gpu_jobs.push((wg, 128, true, true, true, primary_alg));
                }
            }
            if let Some(sec_alg) = secondary_alg {
                let ref_wg = if valid_wgs.contains(&64) { 64 } else { 32 };
                let sec_ts = if is_multi_stage { 1 } else { 64 };
                gpu_jobs.push((ref_wg, sec_ts, !is_multi_stage, true, true, sec_alg));
            }

            for (wg, ts, shared, tree_red, dev_local, (approx_mode, fma)) in gpu_jobs {
                let mem_tag = if dev_local { "vram" } else { "bar" };
                let sram_tag = if shared { "sram" } else { "direct" };
                let red_tag = if tree_red { "tree" } else { "flat" };
                let sched_name = format!(
                    "{}_gpu_wg{}_t{}_{}_{}_{}_{}",
                    spec.name,
                    wg,
                    ts,
                    mem_tag,
                    sram_tag,
                    red_tag,
                    approx_mode.as_sexp_str()
                );
                let sched = ScheduleModule {
                    name: sched_name,
                    binds_spec: spec.name.clone(),
                    layouts: vec![LayoutBinding {
                        spec_table: table.name.clone(),
                        hot_columns: hot_cols.clone(),
                        cold_columns: cold_cols.clone(),
                        hot_layout: PhysicalLayout::GpuWorkgroupTiled {
                            workgroup_size: wg,
                            tile_items: wg,
                        },
                    }],
                    kernel_schedules: spec
                        .kernels
                        .iter()
                        .enumerate()
                        .map(|(k_idx, k)| KernelSchedule {
                            kernel_name: k.name.clone(),
                            target: ExecutionTarget::Gpu {
                                triple: "spirv1.6-vulkan1.3".to_string(),
                            },
                            tile_steps: if k_idx == 0 { ts } else { 1 },
                            contract_fma: fma,
                            stage_workgroup_shared: if k_idx == 0 { shared } else { false },
                            gpu_tree_reduce: tree_red,
                            device_local_vram: dev_local,
                            sin_approx: approx_mode,
                        })
                        .collect(),
                };

                match evaluate_gpu_candidate(
                    &tc,
                    &runner,
                    spec,
                    table,
                    kernel,
                    &sched,
                    wg,
                    &mut oracle,
                ) {
                    Ok(cand) if cand.silicon_equiv_passed => {
                        evaluated.push((cand, sched, false));
                    }
                    Ok(cand) => {
                        failed_candidates.push(format!(
                            "{}: silicon equivalence failed (max_red_err={:.3e}, max_col_err={:.3e})",
                            cand.schedule_name, cand.max_reduce_step_abs_err, cand.max_column_abs_err
                        ));
                    }
                    Err(e) => {
                        failed_candidates.push(format!("{}: {e}", sched.name));
                    }
                }
            }
        }
    }

    evaluated.sort_by(|a, b| {
        a.0.per_single_step_ns
            .partial_cmp(&b.0.per_single_step_ns)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for (idx, (cand, _, _)) in evaluated.iter_mut().enumerate() {
        cand.rank = idx + 1;
    }

    let cpu_untiled_baseline_ns = {
        let min_v = evaluated
            .iter()
            .filter(|(c, _, is_cpu)| *is_cpu && c.tile_steps == 1)
            .map(|(c, _, _)| c.per_single_step_ns)
            .fold(f64::INFINITY, f64::min);
        if min_v.is_infinite() {
            0.0
        } else {
            min_v
        }
    };

    let gpu_untiled_baseline_ns = {
        let min_v = evaluated
            .iter()
            .filter(|(c, _, is_cpu)| !*is_cpu && c.tile_steps == 1)
            .map(|(c, _, _)| c.per_single_step_ns)
            .fold(f64::INFINITY, f64::min);
        if min_v.is_infinite() {
            0.0
        } else {
            min_v
        }
    };

    let make_winner = |cand: &EvaluatedCandidate,
                       sched: &ScheduleModule,
                       baseline_ns: f64|
     -> AutotuneWinnerSummary {
        let speedup = if baseline_ns > 0.0 && cand.per_single_step_ns > 0.0 {
            baseline_ns / cand.per_single_step_ns
        } else {
            1.0
        };
        let header = format!(
            "Autotuned by Erminea (Bitwuzla QF_BVFP verified + silicon benchmarked)\n\
             Target: {} | {:.2} ns/step ({:.2}x vs untiled) | {:.2} GFLOPS | max_err={:.3e}",
            cand.backend,
            cand.per_single_step_ns,
            speedup,
            cand.achieved_gflops,
            cand.max_reduce_step_abs_err
        );
        AutotuneWinnerSummary {
            schedule_name: cand.schedule_name.clone(),
            backend: cand.backend.clone(),
            per_single_step_ns: cand.per_single_step_ns,
            per_single_step_e2e_dma_ns: cand.per_single_step_e2e_dma_ns,
            achieved_gflops: cand.achieved_gflops,
            speedup_vs_untiled_baseline: speedup,
            max_reduce_step_abs_err: cand.max_reduce_step_abs_err,
            sched_sexp: sched.to_sexp_string(Some(&header)),
        }
    };

    let best_cpu_entry = evaluated.iter().find(|(_, _, is_cpu)| *is_cpu);
    let best_gpu_entry = evaluated.iter().find(|(_, _, is_cpu)| !*is_cpu);

    let best_cpu_summary =
        best_cpu_entry.map(|(c, s, _)| make_winner(c, s, cpu_untiled_baseline_ns));
    let best_gpu_summary =
        best_gpu_entry.map(|(c, s, _)| make_winner(c, s, gpu_untiled_baseline_ns));

    let best_overall_summary = evaluated.first().map(|(c, s, is_cpu)| {
        let base = if *is_cpu {
            cpu_untiled_baseline_ns
        } else {
            gpu_untiled_baseline_ns
        };
        make_winner(c, s, base)
    });

    let best_cpu_sched = best_cpu_entry.map(|(_, s, _)| s.clone());
    let best_gpu_sched = best_gpu_entry.map(|(_, s, _)| s.clone());
    let leaderboard: Vec<EvaluatedCandidate> = evaluated.into_iter().map(|(c, _, _)| c).collect();

    let report = AutotuneReport {
        spec_name: spec.name.clone(),
        kernel_name: kernel.name.clone(),
        table_name: table.name.clone(),
        capacity: table.capacity,
        hot_columns: hot_cols,
        cold_columns: cold_cols,
        protocols_passed: true,
        total_search_ms: t0.elapsed().as_millis() as u64,
        candidates_evaluated_on_silicon: leaderboard.len(),
        smt_pruned_modes,
        failed_candidates,
        best_overall: best_overall_summary,
        best_cpu: best_cpu_summary,
        best_gpu: best_gpu_summary,
        leaderboard,
    };

    Ok((report, best_cpu_sched, best_gpu_sched))
}

/// Sweeps table `capacities` (e.g. `64..=65536`) to measure CPU vs `DEVICE_LOCAL` GPU break-even
/// thresholds, `gpu_tree_reduce` + `DEVICE_LOCAL` speedup over host-coherent BAR, and multi-TFLOPS scaling.
pub fn sweep_capacities_spec(
    base_spec: &SpecModule,
    capacities: &[usize],
) -> Result<CapacityScalingReport, String> {
    let t0 = Instant::now();
    if capacities.is_empty() {
        return Err("at least one capacity is required for `--sweep-capacities`".to_string());
    }

    for proto in &base_spec.protocols {
        let machine = AsyncGpuConvolverSpec::from_declarative(proto);
        if let Err(v) = check_protocol(&machine, 50_000) {
            return Err(format!(
                "Spec protocol `{}` failed exhaustive BFS check: {v:?}",
                proto.name
            ));
        }
    }

    let base_kernel = base_spec
        .kernels
        .first()
        .ok_or_else(|| format!("spec `{}` contains no `(kernel ...)`", base_spec.name))?;
    let tbl_idx = base_spec
        .tables
        .iter()
        .position(|t| t.name == base_kernel.table)
        .ok_or_else(|| format!("table `{}` not found", base_kernel.table))?;

    let (hot_cols, cold_cols) =
        partition_hot_cold_columns_for_spec(&base_spec.tables[tbl_idx], base_spec)?;

    let (Some(tc), _) = probe_mlir_toolchain() else {
        return Err("MLIR toolchain not found".to_string());
    };
    let runner = VulkanComputeRunner::new()?;

    let (valid_modes, smt_pruned_modes) =
        prescreen_algebraic_modes_for_spec(&base_spec.tables[tbl_idx], std::slice::from_ref(base_kernel))?;
    let (approx_mode, fma) = valid_modes[0];

    let mut points = Vec::with_capacity(capacities.len());
    let mut peak_cpu_gflops = 0.0f64;
    let mut peak_gpu_gflops = 0.0f64;

    for &cap in capacities {
        let mut spec = base_spec.clone();
        spec.tables[tbl_idx].capacity = cap;
        if let Some((w_param, h_param)) = spec.tables[tbl_idx].grid_2d.clone() {
            let (gw, gh) = factor_2d_grid_capacity(cap);
            for p in &mut spec.tables[tbl_idx].params {
                if p.name == w_param {
                    p.default_bits = gw as u32;
                } else if p.name == h_param {
                    p.default_bits = gh as u32;
                }
            }
        }
        let table = &spec.tables[tbl_idx];
        let kernel = &spec.kernels[0];
        let mut oracle = OracleCache::new(table);

        // 1) Autotune Pareto CPU schedules at `cap`
        let is_multi_stage = spec.kernels.len() > 1 || !kernel.stencils.is_empty();
        let cpu_ts_list: &[usize] = if is_multi_stage { &[1] } else { &[16, 64] };
        let gpu_ts_list: &[usize] = if is_multi_stage { &[1] } else { &[64, 128] };
        let mut best_cpu: Option<EvaluatedCandidate> = None;
        for &lanes in &[4u32, 8, 16] {
            if cap < (lanes as usize) || cap % (lanes as usize) != 0 {
                continue;
            }
            for &ts in cpu_ts_list {
                let sched = ScheduleModule {
                    name: format!("cpu_n{cap}_l{lanes}_t{ts}"),
                    binds_spec: spec.name.clone(),
                    layouts: vec![LayoutBinding {
                        spec_table: table.name.clone(),
                        hot_columns: hot_cols.clone(),
                        cold_columns: cold_cols.clone(),
                        hot_layout: PhysicalLayout::AoSoA {
                            lane_width: lanes,
                            align_bytes: 64,
                        },
                    }],
                    kernel_schedules: vec![KernelSchedule {
                        kernel_name: kernel.name.clone(),
                        target: ExecutionTarget::Cpu {
                            features: detect_cpu_simd_features(lanes).to_string(),
                        },
                        tile_steps: ts,
                        contract_fma: fma,
                        stage_workgroup_shared: false,
                        gpu_tree_reduce: false,
                        device_local_vram: false,
                        sin_approx: approx_mode,
                    }],
                };
                if let Ok(c) =
                    evaluate_cpu_candidate(&tc, &spec, table, kernel, &sched, lanes, &mut oracle)
                {
                    if c.silicon_equiv_passed {
                        peak_cpu_gflops = peak_cpu_gflops.max(c.achieved_gflops);
                        let replace = match &best_cpu {
                            None => true,
                            Some(prev) => c.per_single_step_ns < prev.per_single_step_ns,
                        };
                        if replace {
                            best_cpu = Some(c);
                        }
                    }
                }
            }
        }

        // 2) Autotune VGPR-tiled + Shared-SRAM parallel reduction + DEVICE_LOCAL VRAM GPU schedules
        let mut best_gpu: Option<EvaluatedCandidate> = None;
        for &wg in &[32u32, 64, 128, 256] {
            if (wg as usize) > cap.max(32) {
                continue;
            }
            for &ts in gpu_ts_list {
                let sched = ScheduleModule {
                    name: format!("gpu_n{cap}_wg{wg}_t{ts}_vram_sram_tree"),
                    binds_spec: spec.name.clone(),
                    layouts: vec![LayoutBinding {
                        spec_table: table.name.clone(),
                        hot_columns: hot_cols.clone(),
                        cold_columns: cold_cols.clone(),
                        hot_layout: PhysicalLayout::GpuWorkgroupTiled {
                            workgroup_size: wg,
                            tile_items: wg,
                        },
                    }],
                    kernel_schedules: vec![KernelSchedule {
                        kernel_name: kernel.name.clone(),
                        target: ExecutionTarget::Gpu {
                            triple: "spirv1.6-vulkan1.3".to_string(),
                        },
                        tile_steps: ts,
                        contract_fma: fma,
                        stage_workgroup_shared: !is_multi_stage,
                        gpu_tree_reduce: true,
                        device_local_vram: true,
                        sin_approx: approx_mode,
                    }],
                };
                if let Ok(g) = evaluate_gpu_candidate(
                    &tc, &runner, &spec, table, kernel, &sched, wg, &mut oracle,
                ) {
                    if g.silicon_equiv_passed {
                        peak_gpu_gflops = peak_gpu_gflops.max(g.achieved_gflops);
                        let replace = match &best_gpu {
                            None => true,
                            Some(prev) => g.per_single_step_ns < prev.per_single_step_ns,
                        };
                        if replace {
                            best_gpu = Some(g);
                        }
                    }
                }
            }
        }

        // 3) Legacy Phase-2 reference (HOST_COHERENT BAR + Flat per-element output without tree reduction)
        let legacy_wg = if cap >= 64 { 64u32 } else { 32u32 };
        let legacy_sched = ScheduleModule {
            name: format!("gpu_n{cap}_wg{legacy_wg}_t64_bar_flat"),
            binds_spec: spec.name.clone(),
            layouts: vec![LayoutBinding {
                spec_table: table.name.clone(),
                hot_columns: hot_cols.clone(),
                cold_columns: cold_cols.clone(),
                hot_layout: PhysicalLayout::GpuWorkgroupTiled {
                    workgroup_size: legacy_wg,
                    tile_items: legacy_wg,
                },
            }],
            kernel_schedules: vec![KernelSchedule {
                kernel_name: kernel.name.clone(),
                target: ExecutionTarget::Gpu {
                    triple: "spirv1.6-vulkan1.3".to_string(),
                },
                tile_steps: 64,
                contract_fma: fma,
                stage_workgroup_shared: true,
                gpu_tree_reduce: false,
                device_local_vram: false,
                sin_approx: approx_mode,
            }],
        };
        let legacy_gpu = evaluate_gpu_candidate(
            &tc,
            &runner,
            &spec,
            table,
            kernel,
            &legacy_sched,
            legacy_wg,
            &mut oracle,
        )
        .ok();

        let Some(cpu_win) = best_cpu else {
            return Err(format!("no valid CPU schedule succeeded at capacity {cap}"));
        };
        let Some(gpu_win) = best_gpu else {
            return Err(format!("no valid GPU schedule succeeded at capacity {cap}"));
        };

        let legacy_ns = legacy_gpu.as_ref().map(|l| l.per_single_step_ns);
        let legacy_e2e = legacy_gpu
            .as_ref()
            .and_then(|l| l.per_single_step_e2e_dma_ns);
        let tree_vs_bar = legacy_ns.map(|lns| lns / gpu_win.per_single_step_ns.max(1e-9));
        let vram_vs_cpu = cpu_win.per_single_step_ns / gpu_win.per_single_step_ns.max(1e-9);
        let e2e_vs_cpu = gpu_win
            .per_single_step_e2e_dma_ns
            .map(|e2e| cpu_win.per_single_step_ns / e2e.max(1e-9));

        points.push(CapacityScalingPoint {
            capacity: cap,
            best_cpu_schedule: cpu_win.schedule_name,
            cpu_ns_per_step: cpu_win.per_single_step_ns,
            cpu_gflops: cpu_win.achieved_gflops,
            best_gpu_schedule: gpu_win.schedule_name,
            gpu_workgroup: gpu_win.width_or_workgroup,
            gpu_tile_steps: gpu_win.tile_steps,
            gpu_vram_ns_per_step: gpu_win.per_single_step_ns,
            gpu_vram_gflops: gpu_win.achieved_gflops,
            gpu_vram_tflops: gpu_win.achieved_gflops / 1_000.0,
            gpu_e2e_dma_ns_per_step: gpu_win.per_single_step_e2e_dma_ns,
            legacy_bar_notree_gpu_ns_per_step: legacy_ns,
            legacy_bar_notree_e2e_ns_per_step: legacy_e2e,
            tree_vram_speedup_over_legacy_bar: tree_vs_bar,
            gpu_vram_speedup_over_cpu: vram_vs_cpu,
            gpu_e2e_dma_speedup_over_cpu: e2e_vs_cpu,
            silicon_equiv_passed: cpu_win.silicon_equiv_passed && gpu_win.silicon_equiv_passed,
        });
    }

    let vram_be = points
        .iter()
        .find(|p| p.gpu_vram_speedup_over_cpu >= 1.0)
        .map(|p| p.capacity);
    let pcie_be = points
        .iter()
        .find(|p| p.gpu_e2e_dma_speedup_over_cpu.unwrap_or(0.0) >= 1.0)
        .map(|p| p.capacity);

    Ok(CapacityScalingReport {
        spec_name: base_spec.name.clone(),
        kernel_name: base_kernel.name.clone(),
        reduce_op: base_kernel.reduce.as_ref().map(|(op, _)| op.as_str().to_string()),
        gpu_device_name: runner.device_name().to_string(),
        verified_sin_approx: approx_mode.as_sexp_str().to_string(),
        verified_contract_fma: fma,
        smt_pruned_modes,
        vram_resident_gpu_break_even_capacity: vram_be,
        pcie_roundtrip_gpu_break_even_capacity: pcie_be,
        peak_cpu_gflops,
        peak_gpu_gflops,
        peak_gpu_tflops: peak_gpu_gflops / 1_000.0,
        total_sweep_ms: t0.elapsed().as_millis() as u64,
        points,
    })
}
