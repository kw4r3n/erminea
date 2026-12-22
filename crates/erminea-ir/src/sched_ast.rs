//! `sched_ast`: `.sched.sexp` parser, canonical S-expression serializer, physical layout
//! bindings, execution targets, GPU shared-SRAM tree reduction & `DEVICE_LOCAL` VRAM controls,
//! and certified IEEE-754 `Float32` minimax polynomial modes.

use crate::{LayoutBinding, PhysicalLayout};
use erminea_spec::sexp::collect_spliced_decls;
use erminea_spec::{parse_sexp_single, Sexp};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

/// Polynomial approximation mode for `(sin_2pi x)` over `x in [0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinApproxMode {
    /// Degree-9 reference polynomial (`max_abs_err ~ 1.84e-7`, 4 FMAs).
    ExactRefDeg9,
    /// Degree-7 Chebyshev/minimax FMA Horner (`max_abs_err ~ 1.28e-6`, 3 FMAs).
    ChebyshevDeg7Fma,
    /// Degree-5 Chebyshev/minimax FMA Horner (`max_abs_err ~ 1.34e-4`, 2 FMAs).
    ChebyshevDeg5Fma,
    /// Degree-3 coarse FMA Horner (`max_abs_err ~ 8.85e-3`, 1 FMA).
    ChebyshevDeg3Fma,
}

impl SinApproxMode {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "exact_ref_deg9" | "deg9" => Ok(Self::ExactRefDeg9),
            "chebyshev_deg7_fma" | "minimax_deg7_fma" | "deg7_fma" => Ok(Self::ChebyshevDeg7Fma),
            "chebyshev_deg5_fma" | "minimax_deg5_fma" | "deg5_fma" => Ok(Self::ChebyshevDeg5Fma),
            "chebyshev_deg3_fma" | "deg3_fma" | "deg3_fast" => Ok(Self::ChebyshevDeg3Fma),
            other => Err(format!(
                "unknown sin_2pi approximation mode `{other}` (expected chebyshev_deg7_fma, chebyshev_deg5_fma, chebyshev_deg3_fma, or exact_ref_deg9)"
            )),
        }
    }

    pub fn as_sexp_str(self) -> &'static str {
        match self {
            Self::ExactRefDeg9 => "exact_ref_deg9",
            Self::ChebyshevDeg7Fma => "chebyshev_deg7_fma",
            Self::ChebyshevDeg5Fma => "chebyshev_deg5_fma",
            Self::ChebyshevDeg3Fma => "chebyshev_deg3_fma",
        }
    }

    /// Ordered from lowest compute cost (fewest FMAs) to highest precision.
    pub const ALL_BY_COST_ASC: [Self; 4] = [
        Self::ChebyshevDeg3Fma,
        Self::ChebyshevDeg5Fma,
        Self::ChebyshevDeg7Fma,
        Self::ExactRefDeg9,
    ];

    /// Odd-polynomial Horner coefficients `[c_top, ..., c_1]` for `sin(pi * z) ~= z * P(z^2)` on `z in [-0.5, 0.5]`.
    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    pub fn coeffs(self) -> &'static [f32] {
        match self {
            Self::ExactRefDeg9 => &[
                0.077_655_91,
                -0.598_290_4,
                2.550_077_4,
                -5.167_710_3,
                3.141_592_7,
            ],
            Self::ChebyshevDeg7Fma => &[
                -0.559_435_01,
                2.544_000_15,
                -5.167_405_61,
                3.141_590_36,
            ],
            Self::ChebyshevDeg5Fma => &[2.333_908_80, -5.147_662_16, 3.141_314_74],
            Self::ChebyshevDeg3Fma => &[-4.561_999_80, 3.122_805_60],
        }
    }

    /// Evaluates the exact IEEE-754 `f32` branchless quadrant-folded Horner approximation at `x`.
    pub fn eval_f32(self, x: f32, contract_fma: bool) -> f32 {
        let x1 = if x >= 0.5 { x - 1.0 } else { x };
        let u = 2.0 * x1;
        let z = if u > 0.5 {
            1.0 - u
        } else if u < -0.5 {
            -1.0 - u
        } else {
            u
        };
        let z2 = z * z;
        let coeffs = self.coeffs();
        let mut acc = coeffs[0];
        for &c in &coeffs[1..] {
            acc = if contract_fma {
                acc.mul_add(z2, c)
            } else {
                (acc * z2) + c
            };
        }
        z * acc
    }

    /// Sweeps `1,048,577` dense grid points over `[lo, hi]` against `f64::sin(2 * pi * x)`
    /// and adds a conservative Lipschitz/rounding safety margin (`2.5e-7`) to return
    /// `(certified_max_abs_err, worst_x)`.
    pub fn certify_supremum_error(self, lo: f32, hi: f32, contract_fma: bool) -> (f32, f32) {
        let samples = 1_048_576usize;
        let span = (hi - lo).max(0.0);
        let mut max_err = 0.0f64;
        let mut worst_x = lo;

        for i in 0..=samples {
            let x = lo + span * ((i as f32) / (samples as f32));
            let approx = self.eval_f32(x, contract_fma) as f64;
            let exact = (std::f64::consts::TAU * (x as f64)).sin();
            let err = (approx - exact).abs();
            if err > max_err {
                max_err = err;
                worst_x = x;
            }
        }
        let certified = (max_err + 2.5e-7) as f32;
        (certified, worst_x)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionTarget {
    Cpu { features: String },
    Gpu { triple: String },
}

impl erminea_spec::json::ToJson for ExecutionTarget {
    fn to_json(&self) -> erminea_spec::json::JsonValue {
        match self {
            Self::Cpu { features } => erminea_spec::json_val!({ "Cpu": { "features": features } }),
            Self::Gpu { triple } => erminea_spec::json_val!({ "Gpu": { "triple": triple } }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelSchedule {
    pub kernel_name: String,
    pub target: ExecutionTarget,
    pub tile_steps: usize,
    pub contract_fma: bool,
    pub stage_workgroup_shared: bool,
    /// When `true` on GPU, emits an unrolled power-of-two parallel tree reduction inside
    /// `#spirv.storage_class<Workgroup>` SRAM so each workgroup writes only 1 partial sum per step.
    pub gpu_tree_reduce: bool,
    /// When `true` on GPU, stages storage buffers into pure `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`
    /// GDDR6X/HBM VRAM via `vkCmdCopyBuffer` DMA rather than host-coherent PCIe BAR memory.
    pub device_local_vram: bool,
    pub sin_approx: SinApproxMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleModule {
    pub name: String,
    pub binds_spec: String,
    pub layouts: Vec<LayoutBinding>,
    pub kernel_schedules: Vec<KernelSchedule>,
}

fn format_layout_sexp(layout: &PhysicalLayout) -> String {
    match *layout {
        PhysicalLayout::SoA { align_bytes } => format!("(soa (align {align_bytes}))"),
        PhysicalLayout::AoSoA {
            lane_width,
            align_bytes,
        } => format!("(aosoa (lanes {lane_width}) (align {align_bytes}))"),
        PhysicalLayout::GpuWorkgroupTiled {
            workgroup_size,
            tile_items,
        } => format!("(gpu_tiled (workgroup {workgroup_size}) (tile_items {tile_items}))"),
    }
}

impl ScheduleModule {
    pub fn find_layout(&self, table_name: &str) -> Option<&LayoutBinding> {
        self.layouts.iter().find(|l| l.spec_table == table_name)
    }

    pub fn find_kernel_schedule(&self, kernel_name: &str) -> Option<&KernelSchedule> {
        self.kernel_schedules
            .iter()
            .find(|k| k.kernel_name == kernel_name)
    }

    /// Serializes this `ScheduleModule` into canonical `.sched.sexp` text suitable for lockfiles
    /// and direct `erminea judge` / `erminea emit-mlir` consumption.
    pub fn to_sexp_string(&self, header_comment: Option<&str>) -> String {
        let mut out = String::new();
        if let Some(comment) = header_comment {
            for line in comment.lines() {
                let _ = writeln!(out, ";; {line}");
            }
            out.push('\n');
        }

        let _ = writeln!(out, "(schedule {}", self.name);
        let _ = writeln!(out, "  (binds_spec {})", self.binds_spec);

        for l in &self.layouts {
            out.push('\n');
            let _ = writeln!(out, "  (layout {}", l.spec_table);
            let _ = writeln!(
                out,
                "    (hot  {} (cols {}))",
                format_layout_sexp(&l.hot_layout),
                l.hot_columns.join(" ")
            );
            if !l.cold_columns.is_empty() {
                let _ = writeln!(
                    out,
                    "    (cold (soa (align 64)) (cols {})))",
                    l.cold_columns.join(" ")
                );
            } else {
                if out.ends_with('\n') {
                    out.pop();
                }
                out.push_str(")\n");
            }
        }

        for ks in &self.kernel_schedules {
            out.push('\n');
            let _ = writeln!(out, "  (kernel_schedule {}", ks.kernel_name);
            let is_gpu = matches!(ks.target, ExecutionTarget::Gpu { .. });
            match ks.target {
                ExecutionTarget::Cpu { ref features } => {
                    let _ = writeln!(out, "    (target cpu \"{features}\")");
                }
                ExecutionTarget::Gpu { ref triple } => {
                    let _ = writeln!(out, "    (target gpu \"{triple}\")");
                }
            }
            let _ = writeln!(out, "    (tile_steps {})", ks.tile_steps);
            if ks.stage_workgroup_shared {
                let _ = writeln!(out, "    (stage_workgroup_shared true)");
            }
            if is_gpu && ks.gpu_tree_reduce {
                let _ = writeln!(out, "    (gpu_tree_reduce true)");
            }
            if is_gpu {
                let _ = writeln!(
                    out,
                    "    (device_local_vram {})",
                    if ks.device_local_vram { "true" } else { "false" }
                );
            }
            let _ = writeln!(
                out,
                "    (contract_fma {})",
                if ks.contract_fma { "true" } else { "false" }
            );
            let _ = writeln!(
                out,
                "    (approx sin_2pi {}))",
                ks.sin_approx.as_sexp_str()
            );
        }

        if out.ends_with('\n') {
            out.pop();
        }
        out.push_str(")\n");
        out
    }
}

fn parse_u32_kv(node: &Sexp, key: &str) -> Result<u32, String> {
    let items = node.expect_tagged_list(key)?;
    if items.len() != 1 {
        return Err(node.err(format!("`({key} <u32>)` expects 1 integer")));
    }
    items[0]
        .as_atom()?
        .parse::<u32>()
        .map_err(|e| items[0].err(format!("invalid `{key}` integer: {e}")))
}

fn parse_physical_layout(node: &Sexp) -> Result<PhysicalLayout, String> {
    let items = node.as_list()?;
    let Some(head) = items.first() else {
        return Err(node.err("empty physical layout list"));
    };
    match head.as_atom()? {
        "soa" | "flat_soa" => {
            let mut align_bytes = 64u32;
            for attr in &items[1..] {
                align_bytes = parse_u32_kv(attr, "align")?;
            }
            Ok(PhysicalLayout::SoA { align_bytes })
        }
        "aosoa" => {
            let mut lane_width = 8u32;
            let mut align_bytes = 64u32;
            for attr in &items[1..] {
                let l = attr.as_list()?;
                let Some(k) = l.first().and_then(|x| x.as_atom().ok()) else {
                    continue;
                };
                match k {
                    "lanes" => lane_width = parse_u32_kv(attr, "lanes")?,
                    "align" => align_bytes = parse_u32_kv(attr, "align")?,
                    other => return Err(attr.err(format!("unknown `aosoa` attribute `{other}`"))),
                }
            }
            Ok(PhysicalLayout::AoSoA {
                lane_width,
                align_bytes,
            })
        }
        "gpu_tiled" => {
            let mut workgroup_size = 64u32;
            let mut tile_items = 64u32;
            for attr in &items[1..] {
                let l = attr.as_list()?;
                let Some(k) = l.first().and_then(|x| x.as_atom().ok()) else {
                    continue;
                };
                match k {
                    "workgroup" => workgroup_size = parse_u32_kv(attr, "workgroup")?,
                    "tile_items" => tile_items = parse_u32_kv(attr, "tile_items")?,
                    other => {
                        return Err(attr.err(format!("unknown `gpu_tiled` attribute `{other}`")))
                    }
                }
            }
            Ok(PhysicalLayout::GpuWorkgroupTiled {
                workgroup_size,
                tile_items,
            })
        }
        other => Err(head.err(format!("unknown physical layout `{other}`"))),
    }
}

fn parse_cols_list(node: &Sexp) -> Result<Vec<String>, String> {
    let items = node.expect_tagged_list("cols")?;
    let mut cols = Vec::with_capacity(items.len());
    for c in items {
        cols.push(c.as_atom()?.to_string());
    }
    Ok(cols)
}

fn parse_layout_binding(body: &[Sexp]) -> Result<LayoutBinding, String> {
    if body.is_empty() {
        return Err("`(layout <TableName> ...)` requires table name".to_string());
    }
    let spec_table = body[0].as_atom()?.to_string();
    let mut hot_layout: Option<PhysicalLayout> = None;
    let mut hot_columns = Vec::new();
    let mut cold_columns = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "hot" => {
                if items.len() != 3 {
                    return Err(format!(
                        "`(hot <layout> (cols ...))` invalid on table `{spec_table}`"
                    ));
                }
                hot_layout = Some(parse_physical_layout(&items[1])?);
                hot_columns = parse_cols_list(&items[2])?;
            }
            "cold" => {
                if items.len() != 3 {
                    return Err(format!(
                        "`(cold <layout> (cols ...))` invalid on table `{spec_table}`"
                    ));
                }
                let _ = parse_physical_layout(&items[1])?;
                cold_columns = parse_cols_list(&items[2])?;
            }
            other => {
                return Err(format!(
                    "unknown clause `({other} ...)` in `(layout {spec_table})`"
                ))
            }
        }
    }

    let hot_layout = hot_layout
        .ok_or_else(|| format!("`(layout {spec_table})` requires a `(hot ...)` binding"))?;
    Ok(LayoutBinding {
        spec_table,
        hot_columns,
        cold_columns,
        hot_layout,
    })
}

fn parse_kernel_schedule(body: &[Sexp]) -> Result<KernelSchedule, String> {
    if body.is_empty() {
        return Err("`(kernel_schedule <name> ...)` requires a kernel name".to_string());
    }
    let kernel_name = body[0].as_atom()?.to_string();
    let mut target = ExecutionTarget::Cpu {
        features: "+avx2,+fma".to_string(),
    };
    let mut tile_steps = 1usize;
    let mut contract_fma = true;
    let mut stage_workgroup_shared = false;
    let mut gpu_tree_reduce: Option<bool> = None;
    let mut device_local_vram: Option<bool> = None;
    let mut sin_approx = SinApproxMode::ChebyshevDeg7Fma;

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "target" => {
                if items.len() < 2 {
                    return Err("`(target cpu|gpu [arch])` requires target kind".to_string());
                }
                let arch = items
                    .get(2)
                    .and_then(|x| x.as_atom().ok())
                    .unwrap_or("")
                    .to_string();
                target = match items[1].as_atom()? {
                    "cpu" => ExecutionTarget::Cpu { features: arch },
                    "gpu" => ExecutionTarget::Gpu { triple: arch },
                    other => return Err(format!("unknown target `{other}` (expected cpu or gpu)")),
                };
            }
            "tile_steps" | "tile_frames" => {
                if items.len() != 2 {
                    return Err(format!("`({tag} <N>)` expects 1 integer"));
                }
                let ts: usize = items[1]
                    .as_atom()?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid `{tag}`: {e}"))?;
                if ts == 0 || ts > 65_536 {
                    return Err(format!("`({tag} {ts})` must be in 1..=65536"));
                }
                tile_steps = ts;
            }
            "contract_fma" => {
                if items.len() != 2 {
                    return Err("`(contract_fma <bool>)` expects 1 boolean".to_string());
                }
                contract_fma = items[1].as_atom()? == "true";
            }
            "stage_workgroup_shared" => {
                if items.len() != 2 {
                    return Err("`(stage_workgroup_shared <bool>)` expects 1 boolean".to_string());
                }
                stage_workgroup_shared = items[1].as_atom()? == "true";
            }
            "gpu_tree_reduce" => {
                if items.len() != 2 {
                    return Err("`(gpu_tree_reduce <bool>)` expects 1 boolean".to_string());
                }
                gpu_tree_reduce = Some(items[1].as_atom()? == "true");
            }
            "device_local_vram" => {
                if items.len() != 2 {
                    return Err("`(device_local_vram <bool>)` expects 1 boolean".to_string());
                }
                device_local_vram = Some(items[1].as_atom()? == "true");
            }
            "approx_sin" => {
                if items.len() != 2 {
                    return Err("`(approx_sin <mode>)` expects 1 mode".to_string());
                }
                sin_approx = SinApproxMode::parse(items[1].as_atom()?)?;
            }
            "approx" => {
                if items.len() != 3 || items[1].as_atom()? != "sin_2pi" {
                    return Err(
                        "`(approx sin_2pi <mode>)` expects target `sin_2pi` and mode".to_string(),
                    );
                }
                sin_approx = SinApproxMode::parse(items[2].as_atom()?)?;
            }
            other => {
                return Err(format!(
                    "unknown clause `({other} ...)` in `(kernel_schedule {kernel_name})`"
                ))
            }
        }
    }

    let is_gpu = matches!(target, ExecutionTarget::Gpu { .. });
    Ok(KernelSchedule {
        kernel_name,
        target,
        tile_steps,
        contract_fma,
        stage_workgroup_shared,
        gpu_tree_reduce: gpu_tree_reduce.unwrap_or(is_gpu),
        device_local_vram: device_local_vram.unwrap_or(is_gpu),
        sin_approx,
    })
}

fn parse_schedule_from_root(
    root: &Sexp,
    root_label: &str,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
) -> Result<ScheduleModule, String> {
    let body = root.expect_tagged_list("schedule")?;
    if body.is_empty() {
        return Err(root.err("`(schedule <name> ...)` requires a schedule name"));
    }
    let name = body[0].as_atom()?.to_string();
    let mut spliced = Vec::new();
    collect_spliced_decls(&body[1..], root_label, base_dir, active_stack, &mut spliced)?;

    let mut binds_spec: Option<String> = None;
    let mut layouts = Vec::new();
    let mut kernel_schedules = Vec::new();

    for (origin, clause) in &spliced {
        let wrap = |err: String| -> String {
            if origin != root_label {
                format!("in included `{origin}`: {err}")
            } else {
                err
            }
        };
        let items = clause.as_list().map_err(wrap)?;
        let Some(head) = items.first() else {
            continue;
        };
        let tag = head.as_atom().map_err(wrap)?;
        match tag {
            "binds_spec" => {
                if items.len() != 2 {
                    return Err(wrap(
                        clause.err("`(binds_spec <spec_name>)` expects 1 identifier"),
                    ));
                }
                binds_spec = Some(items[1].as_atom().map_err(wrap)?.to_string());
            }
            "layout" => layouts.push(parse_layout_binding(&items[1..]).map_err(|e| wrap(clause.err(e)))?),
            "kernel_schedule" => kernel_schedules
                .push(parse_kernel_schedule(&items[1..]).map_err(|e| wrap(clause.err(e)))?),
            other => {
                return Err(wrap(head.err(format!(
                    "unknown top-level clause `({other} ...)` in `(schedule {name})`"
                ))))
            }
        }
    }

    let binds_spec = binds_spec.ok_or_else(|| {
        root.err(format!("`(schedule {name})` missing `(binds_spec <spec>)`"))
    })?;

    Ok(ScheduleModule {
        name,
        binds_spec,
        layouts,
        kernel_schedules,
    })
}

/// Parses a `.sched.sexp` document into a `ScheduleModule`.
pub fn parse_schedule_sexp(src: &str) -> Result<ScheduleModule, String> {
    let root = parse_sexp_single(src)?;
    let mut stack = Vec::new();
    parse_schedule_from_root(&root, "<memory>", None, &mut stack)
}

/// Parses a `.sched.sexp` file from disk, resolving relative `(include "<path>")` fragments
/// recursively with canonical-path cycle detection.
pub fn parse_schedule_sexp_from_path(path: &Path) -> Result<ScheduleModule, String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve schedule path `{}`: {e}", path.display()))?;
    let src = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let root = parse_sexp_single(&src)?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    parse_schedule_from_root(&root, &label, canon.parent(), &mut stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certified_deg7_error_is_below_two_micro() {
        let (err, _) = SinApproxMode::ChebyshevDeg7Fma.certify_supremum_error(0.0, 1.0, true);
        assert!(err < 2.0e-6, "deg7 certified err was {err}");
    }

    #[test]
    fn parses_and_roundtrips_cpu_and_gpu_schedules() {
        let src = r#"
        (schedule poly_synth_gpu
          (binds_spec poly_synth)
          (layout Voices
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols phase phase_inc env decay))
            (cold (soa (align 64)) (cols note stage started_at)))
          (kernel_schedule render_step
            (target gpu "spirv1.6-vulkan1.3")
            (tile_steps 32)
            (stage_workgroup_shared true)
            (gpu_tree_reduce true)
            (device_local_vram true)
            (contract_fma true)
            (approx sin_2pi chebyshev_deg5_fma)))
        "#;
        let sched = parse_schedule_sexp(src).expect("parse gpu schedule");
        let emitted = sched.to_sexp_string(Some("Autotuned lockfile"));
        let reparsed = parse_schedule_sexp(&emitted).expect("reparse emitted schedule");
        assert_eq!(sched, reparsed);
    }

    #[test]
    fn parses_schedule_with_relative_includes() {
        let dir = std::env::temp_dir().join(format!("erminea_sched_inc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("k.sexp"),
            "(kernel_schedule k0 (target cpu \"+avx2,+fma\") (tile_steps 8))\n",
        )
        .unwrap();
        let root_p = dir.join("s.sched.sexp");
        fs::write(
            &root_p,
            "(schedule inc_sched (binds_spec demo) (include \"k.sexp\"))\n",
        )
        .unwrap();
        let m = parse_schedule_sexp_from_path(&root_p).expect("parse included schedule");
        assert_eq!(m.kernel_schedules.len(), 1);
        assert_eq!(m.kernel_schedules[0].tile_steps, 8);
        let _ = fs::remove_dir_all(&dir);
    }
}
