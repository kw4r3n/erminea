mod browser;
mod wrappers;
use browser::*;
use wrappers::*;

use crate::action_codegen::{
    emit_c11_state_and_actions, emit_js_state_and_actions, emit_python_state_and_actions,
};
use erminea_ir::{
    compile_dynamic_kernel_plan, compile_webgpu_wgsl_kernel, probe_mlir_toolchain,
    CompiledKernelPlan, MlirToolchain,
};
use erminea_judge::{
    autotune_spec, prove_kernel_schedule_smt, sweep_capacities_spec, AutotuneTargetFilter,
};
use erminea_spec::{
    parse_spec_sexp_from_path, ParamSpec, ReduceOp, ScalarType, SpecModule, TableSpec,
};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

fn c_reduce_enum(op: Option<ReduceOp>) -> &'static str {
    match op {
        None => "ERMINEA_REDUCE_NONE",
        Some(ReduceOp::Add) => "ERMINEA_REDUCE_ADD",
        Some(ReduceOp::Min) => "ERMINEA_REDUCE_MIN",
        Some(ReduceOp::Max) => "ERMINEA_REDUCE_MAX",
        Some(ReduceOp::Count) => "ERMINEA_REDUCE_COUNT",
    }
}

struct ScalarBundleMeta {
    c_col_ty: &'static str,
    c_scalar_ty: &'static str,
    rust_ty: &'static str,
    py_meta: (&'static str, &'static str, &'static str),
    param_kind: &'static str,
    js_typed_array: &'static str,
}

fn scalar_bundle_meta(ty: ScalarType) -> ScalarBundleMeta {
    match ty {
        ScalarType::F32 => ScalarBundleMeta {
            c_col_ty: "float *",
            c_scalar_ty: "float",
            rust_ty: "f32",
            py_meta: ("float32", "f", "ctypes.c_float"),
            param_kind: "f32",
            js_typed_array: "Float32Array",
        },
        ScalarType::I32 | ScalarType::I16 => ScalarBundleMeta {
            c_col_ty: "int32_t *",
            c_scalar_ty: "int32_t",
            rust_ty: "i32",
            py_meta: ("int32", "i", "ctypes.c_int32"),
            param_kind: "i32",
            js_typed_array: "Int32Array",
        },
        ScalarType::U32 | ScalarType::U16 | ScalarType::U8 | ScalarType::Bool => ScalarBundleMeta {
            c_col_ty: "uint32_t *",
            c_scalar_ty: "uint32_t",
            rust_ty: "u32",
            py_meta: ("uint32", "I", "ctypes.c_uint32"),
            param_kind: "u32",
            js_typed_array: "Uint32Array",
        },
        _ => ScalarBundleMeta {
            c_col_ty: "void *",
            c_scalar_ty: "uint32_t",
            rust_ty: "u32",
            py_meta: ("uint32", "I", "ctypes.c_uint32"),
            param_kind: "u32",
            js_typed_array: "Uint32Array",
        },
    }
}

fn c_col_type(ty: ScalarType) -> &'static str {
    scalar_bundle_meta(ty).c_col_ty
}

fn rust_scalar_type(ty: ScalarType) -> &'static str {
    scalar_bundle_meta(ty).rust_ty
}

fn c_scalar_type(ty: ScalarType) -> &'static str {
    scalar_bundle_meta(ty).c_scalar_ty
}

fn py_col_meta(ty: ScalarType) -> (&'static str, &'static str, &'static str) {
    scalar_bundle_meta(ty).py_meta
}

fn param_kind_str(ty: ScalarType) -> &'static str {
    scalar_bundle_meta(ty).param_kind
}

fn format_param_default_js_py(p: &ParamSpec) -> String {
    match p.ty {
        ScalarType::F32 => {
            let v = f32::from_bits(p.default_bits) as f64;
            if v.fract() == 0.0 {
                format!("{v:.1}")
            } else {
                format!("{v}")
            }
        }
        ScalarType::I32 | ScalarType::I16 => format!("{}", p.default_bits as i32),
        _ => format!("{}", p.default_bits),
    }
}

fn js_typed_array_name(ty: ScalarType) -> &'static str {
    scalar_bundle_meta(ty).js_typed_array
}

fn arena_32bit_columns(
    table: &TableSpec,
    hot_columns: &[erminea_ir::HotColPlan],
) -> Vec<(String, ScalarType)> {
    let mut cols: Vec<(String, ScalarType)> = hot_columns
        .iter()
        .map(|c| (c.name.clone(), c.ty))
        .collect();
    for col in &table.columns {
        if col.ty.is_hot_kernel_scalar() && !hot_columns.iter().any(|h| h.name == col.name) {
            cols.push((col.name.clone(), col.ty));
        }
    }
    cols
}

fn to_pascal_case(snake: &str) -> String {
    let mut out = String::with_capacity(snake.len());
    for part in snake.split('_').filter(|p| !p.is_empty()) {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(c);
            }
        }
    }
    if out.is_empty() {
        "ErmineaKernel".to_string()
    } else {
        out
    }
}

pub fn run_emit_bundle_cmd(args: &[String]) -> i32 {
    let t0 = Instant::now();
    let json_out = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: erminea emit-bundle <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...] [--forbid-assumed | --lock-assumed a,b] [--json]"
        );
        return 0;
    }

    let mut spec_path_opt: Option<&str> = None;
    let mut out_dir_str = "/tmp/erminea_bundle".to_string();
    let mut sweep_caps = vec![64usize, 256, 1024, 4096];
    let mut locked_assumed: Option<Vec<String>> = None;
    let mut saw_forbid = false;
    let mut saw_lock = false;

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--json" => {
                idx += 1;
            }
            "--out-dir" => {
                let Some(v) = args.get(idx + 1) else {
                    crate::emit_cli_error(json_out, "`--out-dir` requires a directory path");
                    return 1;
                };
                out_dir_str = v.clone();
                idx += 2;
            }
            "--sweep-capacities" => {
                let Some(v) = args.get(idx + 1) else {
                    crate::emit_cli_error(
                        json_out,
                        "`--sweep-capacities` requires comma-separated integers",
                    );
                    return 1;
                };
                match v
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(list) if !list.is_empty() && list.iter().all(|&n| n > 0) => {
                        sweep_caps = list;
                    }
                    _ => {
                        crate::emit_cli_error(json_out, &format!("invalid `--sweep-capacities {v}`"));
                        return 1;
                    }
                }
                idx += 2;
            }
            "--forbid-assumed" => {
                if saw_lock {
                    crate::emit_cli_error(
                        json_out,
                        "cannot combine `--forbid-assumed` and `--lock-assumed`",
                    );
                    return 1;
                }
                saw_forbid = true;
                locked_assumed = Some(Vec::new());
                idx += 1;
            }
            "--lock-assumed" => {
                if saw_forbid {
                    crate::emit_cli_error(
                        json_out,
                        "cannot combine `--forbid-assumed` and `--lock-assumed`",
                    );
                    return 1;
                }
                let Some(v) = args.get(idx + 1) else {
                    crate::emit_cli_error(
                        json_out,
                        "`--lock-assumed` requires comma-separated action names",
                    );
                    return 1;
                };
                saw_lock = true;
                locked_assumed = Some(
                    v.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect(),
                );
                idx += 2;
            }
            other if other.starts_with('-') => {
                crate::emit_cli_error(
                    json_out,
                    &format!("unknown emit-bundle argument `{other}`"),
                );
                return 1;
            }
            pos => {
                if spec_path_opt.is_some() {
                    crate::emit_cli_error(
                        json_out,
                        &format!("unexpected extra emit-bundle positional argument `{pos}`"),
                    );
                    return 1;
                }
                spec_path_opt = Some(pos);
                idx += 1;
            }
        }
    }
    let Some(spec_path) = spec_path_opt else {
        crate::emit_cli_error(
            json_out,
            "Usage: erminea emit-bundle <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...] [--forbid-assumed | --lock-assumed a,b] [--json]",
        );
        return 1;
    };

    let spec = match parse_spec_sexp_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            crate::emit_cli_error(json_out, &format!("in `{spec_path}`: {e}"));
            return 1;
        }
    };
    if spec.kernels.len() > 16 {
        crate::emit_cli_error(
            json_out,
            &format!(
                "bundle limit exceeded: spec `{}` has {} kernels (max 16)",
                spec.name,
                spec.kernels.len()
            ),
        );
        return 1;
    }
    if spec.kernels.is_empty() {
        crate::emit_cli_error(
            json_out,
            &format!("spec `{}` defines no kernels for bundle emission", spec.name),
        );
        return 1;
    }
    if spec.tables.is_empty() {
        crate::emit_cli_error(
            json_out,
            &format!("spec `{}` defines no tables for bundle emission", spec.name),
        );
        return 1;
    }
    let target_table_name = spec.kernels[0].table.as_str();
    for k in &spec.kernels[1..] {
        if k.table != target_table_name {
            crate::emit_cli_error(
                json_out,
                &format!(
                    "bundle emission requires all kernels to share one table, found `{}` ({}) and `{}` ({})",
                    spec.kernels[0].name, target_table_name, k.name, k.table
                ),
            );
            return 1;
        }
    }
    let Some(table) = spec.find_table(target_table_name) else {
        crate::emit_cli_error(
            json_out,
            &format!(
                "kernel `{}` references unknown table `{target_table_name}`",
                spec.kernels[0].name
            ),
        );
        return 1;
    };
    if table.params.len() > 64 {
        crate::emit_cli_error(
            json_out,
            &format!(
                "bundle limit exceeded: table `{}` has {} params (max 64)",
                table.name,
                table.params.len()
            ),
        );
        return 1;
    }

    let action_proof = erminea_judge::prove_spec_actions_smt_with_lock(&spec, locked_assumed.as_deref());
    if !action_proof.all_proved {
        let payload = erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "ok": false,
            "status": "rejected_by_action_smt_prover",
            "spec": spec.name,
            "discrete_actions": action_proof,
        }));
        if json_out {
            println!("{payload}");
        } else {
            eprintln!("{payload}");
        }
        return 1;
    }

    let (Some(tc), _) = probe_mlir_toolchain() else {
        crate::emit_cli_error(
            json_out,
            "MLIR toolchain (`mlir-opt`, `mlir-translate`, `clang`) not found",
        );
        return 1;
    };

    let (_tune_rep, cpu_sched_opt, gpu_sched_opt) =
        match autotune_spec(&spec, AutotuneTargetFilter::All) {
            Ok(r) => r,
            Err(e) => {
                crate::emit_cli_error(json_out, &format!("autotune failed: {e}"));
                return 1;
            }
        };
    let Some(mut cpu_sched) = cpu_sched_opt else {
        crate::emit_cli_error(json_out, "autotune did not produce a CPU schedule");
        return 1;
    };
    let gpu_was_offline_fallback = gpu_sched_opt.is_none();
    let mut gpu_sched = gpu_sched_opt.unwrap_or_else(|| {
        let mut offline = cpu_sched.clone();
        for (ki, ks) in offline.kernel_schedules.iter_mut().enumerate() {
            ks.target = erminea_ir::ExecutionTarget::Gpu {
                triple: "spirv1.6-vulkan1.3".to_string(),
            };
            ks.stage_workgroup_shared = false;
            ks.gpu_tree_reduce = spec.kernels[ki].num_reduces() > 0
                && spec.kernels[ki].scans.is_empty()
                && spec.kernels[ki].compacts.is_empty()
                && spec.kernels[ki].stencils.is_empty();
        }
        offline
    });

    let allow_sweep_fallback =
        gpu_was_offline_fallback || !erminea_judge::probe_vulkan_device().available;
    let (vram_be, pcie_be) = match sweep_capacities_spec(&spec, &sweep_caps) {
        Ok(sweep_rep) => (
            sweep_rep
                .vram_resident_gpu_break_even_capacity
                .unwrap_or(256),
            sweep_rep
                .pcie_roundtrip_gpu_break_even_capacity
                .unwrap_or(1024),
        ),
        Err(_) if allow_sweep_fallback => (256, 1024),
        Err(e) => {
            crate::emit_cli_error(json_out, &format!("capacity sweep failed: {e}"));
            return 1;
        }
    };

    let is_multi_kernel = spec.kernels.len() > 1;
    let unified_tile_steps = if is_multi_kernel {
        1usize
    } else {
        gpu_sched.kernel_schedules[0].tile_steps.max(1)
    };
    if let Some(layout) = cpu_sched.layouts.first_mut() {
        layout.hot_layout = erminea_ir::PhysicalLayout::AoSoA {
            lane_width: 8,
            align_bytes: 64,
        };
    }
    for ks in &mut cpu_sched.kernel_schedules {
        ks.tile_steps = unified_tile_steps;
        if !matches!(ks.target, erminea_ir::ExecutionTarget::Cpu { .. }) {
            ks.target = erminea_ir::ExecutionTarget::Cpu {
                features: "+avx2,+fma".to_string(),
            };
        }
    }
    for ks in &mut gpu_sched.kernel_schedules {
        ks.tile_steps = unified_tile_steps;
    }

    let mut total_smt_obligations = 0usize;
    for (k_idx, kernel) in spec.kernels.iter().enumerate() {
        let smt_cpu = prove_kernel_schedule_smt(table, kernel, &cpu_sched.kernel_schedules[k_idx]);
        let smt_gpu = prove_kernel_schedule_smt(table, kernel, &gpu_sched.kernel_schedules[k_idx]);
        if !smt_cpu.all_proved || !smt_gpu.all_proved {
            crate::emit_cli_error(
                json_out,
                &format!(
                    "Bitwuzla QF_BVFP rejected unified bundle schedule for kernel `{}`",
                    kernel.name
                ),
            );
            return 1;
        }
        total_smt_obligations += smt_cpu.obligations.len() + smt_gpu.obligations.len();
    }

    // Wasm SIMD128 lacks hardware FMA in standard SIMD128; prefer uncontracted IEEE-754 mul+add
    // whenever Bitwuzla certifies `contract_fma: false` so LLVM emits pure 4-wide f32x4 ops.
    let mut wasm_sched = cpu_sched.clone();
    for ks in &mut wasm_sched.kernel_schedules {
        ks.contract_fma = false;
    }
    let wasm_nofma_proved = spec
        .kernels
        .iter()
        .enumerate()
        .all(|(k_idx, k)| prove_kernel_schedule_smt(table, k, &wasm_sched.kernel_schedules[k_idx]).all_proved);
    if !wasm_nofma_proved {
        wasm_sched = cpu_sched.clone();
    }

    let mut cpu_plans = Vec::with_capacity(spec.kernels.len());
    let mut wasm_plans = Vec::with_capacity(spec.kernels.len());
    let mut gpu_plans = Vec::with_capacity(spec.kernels.len());
    let mut wgsl_sources = Vec::with_capacity(spec.kernels.len());

    for kernel in &spec.kernels {
        match compile_dynamic_kernel_plan(&spec, &cpu_sched, Some(&kernel.name)) {
            Ok(p) => cpu_plans.push(p),
            Err(e) => {
                crate::emit_cli_error(
                    json_out,
                    &format!("dynamic CPU MLIR compilation failed for `{}`: {e}", kernel.name),
                );
                return 1;
            }
        }
        match compile_dynamic_kernel_plan(&spec, &wasm_sched, Some(&kernel.name)) {
            Ok(p) => wasm_plans.push(p),
            Err(e) => {
                crate::emit_cli_error(
                    json_out,
                    &format!("dynamic Wasm MLIR compilation failed for `{}`: {e}", kernel.name),
                );
                return 1;
            }
        }
        match compile_dynamic_kernel_plan(&spec, &gpu_sched, Some(&kernel.name)) {
            Ok(p) => gpu_plans.push(p),
            Err(e) => {
                crate::emit_cli_error(
                    json_out,
                    &format!("dynamic GPU MLIR compilation failed for `{}`: {e}", kernel.name),
                );
                return 1;
            }
        }
        match compile_webgpu_wgsl_kernel(&spec, &gpu_sched, Some(&kernel.name)) {
            Ok(w) => wgsl_sources.push(w),
            Err(e) => {
                crate::emit_cli_error(
                    json_out,
                    &format!("WebGPU WGSL generation failed for `{}`: {e}", kernel.name),
                );
                return 1;
            }
        }
    }

    let merged_cpu_mlir = match MlirToolchain::merge_cpu_mlir_modules(
        &cpu_plans.iter().map(|p| p.mlir_source.clone()).collect::<Vec<_>>(),
    ) {
        Ok(m) => m,
        Err(e) => {
            crate::emit_cli_error(json_out, &format!("CPU MLIR module merge failed: {e}"));
            return 1;
        }
    };
    let merged_wasm_mlir = match MlirToolchain::merge_cpu_mlir_modules(
        &wasm_plans.iter().map(|p| p.mlir_source.clone()).collect::<Vec<_>>(),
    ) {
        Ok(m) => m,
        Err(e) => {
            crate::emit_cli_error(json_out, &format!("Wasm MLIR module merge failed: {e}"));
            return 1;
        }
    };

    let mut union_hot_cols = cpu_plans[0].hot_columns.clone();
    for (ci, hc) in union_hot_cols.iter_mut().enumerate() {
        hc.mutated = cpu_plans.iter().any(|p| p.hot_columns[ci].mutated);
    }

    let out_dir = Path::new(&out_dir_str);
    if let Err(e) = fs::create_dir_all(out_dir) {
        crate::emit_cli_error(json_out, &format!("failed to create `{out_dir_str}`: {e}"));
        return 1;
    }

    let stem = &spec.name;
    let obj_path = out_dir.join(format!("{stem}_cpu.o"));
    let so_path = out_dir.join(format!("lib{stem}_cpu.so"));
    let spv_path = out_dir.join(format!("{stem}_gpu.spv"));
    let hdr_path = out_dir.join(format!("{stem}_bundle.h"));
    let rt_dst_path = out_dir.join("erminea_rt.h");
    let bundle_so_path = out_dir.join(format!("lib{stem}_bundle.so"));
    let py_bundle_path = out_dir.join(format!("{stem}_bundle.py"));
    let rs_bundle_path = out_dir.join(format!("{stem}_bundle.rs"));
    let wasm_path = out_dir.join(format!("{stem}_simd128.wasm"));
    let wasm_mjs_path = out_dir.join(format!("{stem}_wasm.mjs"));
    let wgsl_path = out_dir.join(format!("{stem}_gpu.wgsl"));
    let webgpu_mjs_path = out_dir.join(format!("{stem}_webgpu.mjs"));

    if let Err(e) = tc.compile_cpu_object(&merged_cpu_mlir, &obj_path) {
        crate::emit_cli_error(json_out, &e);
        return 1;
    }
    if let Err(e) = tc.compile_cpu_shared_lib(&merged_cpu_mlir, &so_path) {
        crate::emit_cli_error(json_out, &e);
        return 1;
    }
    let mut all_spv_words: Vec<Vec<u32>> = Vec::with_capacity(gpu_plans.len());
    let mut spv_paths: Vec<std::path::PathBuf> = Vec::with_capacity(gpu_plans.len());
    for (gi, gp) in gpu_plans.iter().enumerate() {
        let g_path = if gi == 0 {
            spv_path.clone()
        } else {
            out_dir.join(format!("{stem}_k{gi}_gpu.spv"))
        };
        let words = match tc.compile_gpu_spirv(&gp.mlir_source, &g_path) {
            Ok(w) => w,
            Err(e) => {
                crate::emit_cli_error(json_out, &e);
                return 1;
            }
        };
        all_spv_words.push(words);
        spv_paths.push(g_path);
    }
    let spv_words = &all_spv_words[0];

    let default_param_words: Vec<u32> = table.params.iter().map(|p| p.default_bits).collect();
    let wasm_entry_syms: Vec<String> = wasm_plans.iter().map(|p| p.entry_symbol.clone()).collect();
    let wasm_out_strides: Vec<usize> = wasm_plans
        .iter()
        .map(|p| p.output_elems_per_step.max(1))
        .collect();
    let wasm_bytes = match tc.compile_wasm_simd128_multi(
        &merged_wasm_mlir,
        &wasm_entry_syms,
        union_hot_cols.len(),
        &default_param_words,
        unified_tile_steps,
        cpu_plans[0].simd_lanes,
        &wasm_out_strides,
        &wasm_path,
    ) {
        Ok(sz) => sz,
        Err(e) => {
            crate::emit_cli_error(json_out, &e);
            return 1;
        }
    };

    const EMBEDDED_ERMINEA_RT_H: &str = include_str!("../../../../host/c/erminea_rt.h");
    if let Err(e) = fs::write(&rt_dst_path, EMBEDDED_ERMINEA_RT_H) {
        crate::emit_cli_error(
            json_out,
            &format!("failed to write `{}`: {e}", rt_dst_path.display()),
        );
        return 1;
    }

    // Generate `<stem>_bundle.h`
    let cpu_plan0 = &cpu_plans[0];
    let gpu_plan0 = &gpu_plans[0];
    let upper = stem.to_ascii_uppercase();
    let ciface_sym0 = format!("_mlir_ciface_{}", cpu_plan0.entry_symbol);
    let k = union_hot_cols.len();
    let num_params = default_param_words.len();
    let has_params = num_params > 0;
    let total_ciface_args = k + 1 + usize::from(has_params);
    let ciface_params = vec!["ErmineaMemRef1D *"; total_ciface_args].join(", ");

    let mut h = String::new();
    let _ = writeln!(h, "#ifndef ERMINEA_BUNDLE_{upper}_H");
    let _ = writeln!(h, "#define ERMINEA_BUNDLE_{upper}_H\n");
    let _ = writeln!(h, "#include \"erminea_rt.h\"");
    let _ = writeln!(h, "#include <stdbool.h>\n");
    for cp in &cpu_plans {
        let csym = format!("_mlir_ciface_{}", cp.entry_symbol);
        let _ = writeln!(h, "extern void {csym}({ciface_params});");
    }
    let _ = writeln!(h);

    if has_params {
        let pvals = default_param_words
            .iter()
            .map(|w| format!("0x{w:08x}u"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            h,
            "static const uint32_t {upper}_DEFAULT_PARAMS[{num_params}] = {{ {pvals} }};\n"
        );
        let _ = writeln!(h, "typedef struct {stem}_params {{");
        for p in &table.params {
            let _ = writeln!(h, "    {} {};", c_scalar_type(p.ty), p.name);
        }
        let _ = writeln!(h, "}} {stem}_params;\n");
        let _ = writeln!(
            h,
            "static inline void {stem}_pack_params(const {stem}_params *src, uint32_t *dst_words) {{"
        );
        for (pi, p) in table.params.iter().enumerate() {
            let _ = writeln!(
                h,
                "    memcpy(&dst_words[{pi}], &src->{}, sizeof(uint32_t));",
                p.name
            );
        }
        let _ = writeln!(h, "}}\n");
    }

    for (gi, words) in all_spv_words.iter().enumerate() {
        let sym = if gi == 0 {
            format!("{upper}_SPIRV_WORDS")
        } else {
            format!("{upper}_K{gi}_SPIRV_WORDS")
        };
        let _ = writeln!(h, "static const uint32_t {sym}[{}] = {{", words.len());
        for (i, w) in words.iter().enumerate() {
            if i % 8 == 0 {
                let _ = write!(h, "    ");
            }
            let _ = write!(h, "0x{w:08x}u, ");
            if i % 8 == 7 || i + 1 == words.len() {
                let _ = writeln!(h);
            }
        }
        let _ = writeln!(h, "}};\n");
    }
    let _ = writeln!(
        h,
        "static const ErmineaKernelGpuDesc {upper}_GPU_KERNELS[{}] = {{",
        gpu_plans.len()
    );
    for (gi, (gp, words)) in gpu_plans.iter().zip(all_spv_words.iter()).enumerate() {
        let sym = if gi == 0 {
            format!("{upper}_SPIRV_WORDS")
        } else {
            format!("{upper}_K{gi}_SPIRV_WORDS")
        };
        let mut mask: u32 = 0;
        for (ci, hc) in gp.hot_columns.iter().enumerate() {
            if hc.mutated && ci < 32 {
                mask |= 1u32 << ci;
            }
        }
        let rops = gp.all_reduce_ops();
        let nr = rops.len().min(8);
        let rops_csv = (0..8)
            .map(|ri| {
                if ri < rops.len() {
                    c_reduce_enum(Some(rops[ri]))
                } else {
                    "ERMINEA_REDUCE_NONE"
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            h,
            "    {{ {sym}, {}u, \"{}\", {unified_tile_steps}u, {}u, {}, {}, {}, {nr}u, {{ {rops_csv} }}, true, 0x{mask:08x}u }},",
            words.len(),
            gp.entry_symbol,
            gp.gpu_workgroup_size,
            if gp.gpu_tree_reduce { "true" } else { "false" },
            if gp.gpu_single_workgroup { "true" } else { "false" },
            c_reduce_enum(gp.reduce_op),
        );
    }
    let _ = writeln!(h, "}};\n");

    let arena_cols = arena_32bit_columns(table, &union_hot_cols);
    let _ = writeln!(h, "typedef struct {stem}_columns {{");
    for (cname, cty) in &arena_cols {
        let _ = writeln!(h, "    {} {};", c_col_type(*cty), cname);
    }
    let _ = writeln!(h, "}} {stem}_columns;\n");

    let ciface_call_args = (0..total_ciface_args)
        .map(|i| format!("&mrs[{i}]"))
        .collect::<Vec<_>>()
        .join(", ");

    let max_num_reduces = spec
        .kernels
        .iter()
        .map(|ks| ks.num_reduces())
        .max()
        .unwrap_or(0)
        .max(1);
    let kernel_nr_csv = spec
        .kernels
        .iter()
        .map(|ks| format!("{}u", ks.num_reduces()))
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(
        h,
        "static const uint32_t {upper}_MAX_NUM_REDUCES = {max_num_reduces}u;"
    );
    let _ = writeln!(
        h,
        "static const uint32_t {upper}_KERNEL_NUM_REDUCES[{}] = {{ {kernel_nr_csv} }};\n",
        cpu_plans.len()
    );
    let _ = writeln!(
        h,
        "static inline int {stem}_cpu_dispatch_kernel(uint32_t kernel_idx, void **hot_column_ptrs, size_t capacity, uint32_t num_tiles, const uint32_t *param_words, float *out_steps) {{"
    );
    let _ = writeln!(
        h,
        "    if (!hot_column_ptrs || capacity == 0 || kernel_idx >= {}u) return -1;",
        cpu_plans.len()
    );
    let _ = writeln!(h, "    if (num_tiles == 0) return 0;");
    let _ = writeln!(h, "    const size_t tile_out_elems = (size_t){unified_tile_steps}u * (size_t){upper}_KERNEL_NUM_REDUCES[kernel_idx];");
    let _ = writeln!(h, "    ErmineaMemRef1D mrs[{total_ciface_args}];");
    let _ = writeln!(h, "    float dummy_out[{}];", unified_tile_steps * max_num_reduces);
    let _ = writeln!(h, "    for (uint32_t i = 0; i < {k}u; ++i) {{");
    let _ = writeln!(h, "        if (!hot_column_ptrs[i]) return -1;");
    let _ = writeln!(
        h,
        "        mrs[i] = erminea_memref_1d(hot_column_ptrs[i], capacity);"
    );
    let _ = writeln!(h, "    }}");
    if has_params {
        let _ = writeln!(
            h,
            "    const uint32_t *pw = param_words ? param_words : {upper}_DEFAULT_PARAMS;"
        );
        let _ = writeln!(
            h,
            "    mrs[{k} + 1] = erminea_memref_1d((void *)pw, {num_params}u);"
        );
    } else {
        let _ = writeln!(h, "    (void)param_words;");
    }
    let _ = writeln!(h, "    for (uint32_t t = 0; t < num_tiles; ++t) {{");
    let _ = writeln!(
        h,
        "        float *tile_out = (tile_out_elems > 0 && out_steps) ? (out_steps + (size_t)t * tile_out_elems) : dummy_out;"
    );
    let _ = writeln!(
        h,
        "        mrs[{k}] = erminea_memref_1d(tile_out, tile_out_elems > 0 ? tile_out_elems : (size_t){unified_tile_steps}u);"
    );
    let _ = writeln!(h, "        switch (kernel_idx) {{");
    for (ki, cp) in cpu_plans.iter().enumerate() {
        let csym = format!("_mlir_ciface_{}", cp.entry_symbol);
        let _ = writeln!(
            h,
            "            case {ki}u: {csym}({ciface_call_args}); break;"
        );
    }
    let _ = writeln!(h, "            default: return -1;");
    let _ = writeln!(h, "        }}");
    let _ = writeln!(h, "    }}");
    let _ = writeln!(h, "    return 0;");
    let _ = writeln!(h, "}}\n");

    let _ = writeln!(
        h,
        "static inline int {stem}_cpu_run_pipeline(const uint32_t *kernel_indices, uint32_t num_stages, void **hot_column_ptrs, size_t capacity, const uint32_t *param_words, float *out_steps) {{"
    );
    let _ = writeln!(h, "    if (!kernel_indices && num_stages > 0) return -1;");
    let _ = writeln!(h, "    size_t out_off = 0;");
    let _ = writeln!(h, "    for (uint32_t s = 0; s < num_stages; ++s) {{");
    let _ = writeln!(h, "        const uint32_t ki = kernel_indices[s];");
    let _ = writeln!(
        h,
        "        if (ki >= {}u) return -1;",
        cpu_plans.len()
    );
    let _ = writeln!(
        h,
        "        float *stage_out = out_steps ? (out_steps + out_off) : NULL;"
    );
    let _ = writeln!(
        h,
        "        const int rc = {stem}_cpu_dispatch_kernel(ki, hot_column_ptrs, capacity, 1u, param_words, stage_out);"
    );
    let _ = writeln!(h, "        if (rc != 0) return rc;");
    let _ = writeln!(
        h,
        "        out_off += (size_t){unified_tile_steps}u * (size_t){upper}_KERNEL_NUM_REDUCES[ki];"
    );
    let _ = writeln!(h, "    }}");
    let _ = writeln!(h, "    return 0;");
    let _ = writeln!(h, "}}\n");

    let _ = writeln!(
        h,
        "static inline ErmineaBundleSpec {stem}_bundle_spec(const char *optional_so_path) {{"
    );
    let _ = writeln!(h, "    ErmineaBundleSpec s;");
    let _ = writeln!(h, "    memset(&s, 0, sizeof(s));");
    let _ = writeln!(h, "    s.spec_name                = \"{stem}\";");
    let _ = writeln!(h, "    s.kernel_name              = \"{}\";", cpu_plan0.kernel_name);
    let _ = writeln!(h, "    s.cpu_so_path              = optional_so_path;");
    let _ = writeln!(h, "    s.cpu_ciface_symbol        = \"{ciface_sym0}\";");
    let _ = writeln!(h, "    s.spirv_words              = {upper}_SPIRV_WORDS;");
    let _ = writeln!(h, "    s.spirv_word_count         = {}u;", spv_words.len());
    let _ = writeln!(h, "    s.gpu_entry_name           = \"{}\";", gpu_plan0.entry_symbol);
    let _ = writeln!(h, "    s.num_hot_columns          = {k}u;");
    let _ = writeln!(h, "    s.tile_steps               = {unified_tile_steps}u;");
    let _ = writeln!(h, "    s.cpu_simd_lanes           = {}u;", cpu_plan0.simd_lanes);
    let _ = writeln!(h, "    s.gpu_workgroup_size       = {}u;", gpu_plan0.gpu_workgroup_size);
    let _ = writeln!(
        h,
        "    s.gpu_tree_reduce          = {};",
        if gpu_plan0.gpu_tree_reduce { "true" } else { "false" }
    );
    let _ = writeln!(
        h,
        "    s.gpu_single_workgroup     = {};",
        if gpu_plan0.gpu_single_workgroup { "true" } else { "false" }
    );
    let _ = writeln!(h, "    s.device_local_vram        = true;");
    let _ = writeln!(h, "    s.gpu_dynamic_capacity     = true;");
    let _ = writeln!(h, "    s.cpu_dynamic_capacity     = true;");
    let _ = writeln!(h, "    s.reduce_op                = {};", c_reduce_enum(cpu_plan0.reduce_op));
    let red_ops0 = cpu_plan0.all_reduce_ops();
    if !red_ops0.is_empty() {
        let _ = writeln!(h, "    s.num_reduces              = {}u;", red_ops0.len().min(8));
        for (ri, rop) in red_ops0.iter().take(8).enumerate() {
            let _ = writeln!(h, "    s.reduce_ops[{ri}]            = {};", c_reduce_enum(Some(*rop)));
        }
    }
    let _ = writeln!(h, "    s.vram_break_even_capacity = {vram_be}u;");
    let _ = writeln!(h, "    s.pcie_break_even_capacity = {pcie_be}u;");
    if has_params {
        let _ = writeln!(h, "    s.num_params               = {num_params}u;");
        let _ = writeln!(h, "    s.default_param_words      = {upper}_DEFAULT_PARAMS;");
    }
    let mut k0_mut_mask: u32 = 0;
    for (ci, hc) in gpu_plan0.hot_columns.iter().enumerate() {
        if hc.mutated && ci < 32 {
            k0_mut_mask |= 1u32 << ci;
        }
    }
    let _ = writeln!(h, "    s.has_col_mutated_mask     = true;");
    let _ = writeln!(h, "    s.col_mutated_mask         = 0x{k0_mut_mask:08x}u;");
    let _ = writeln!(h, "    s.num_kernels              = {}u;", gpu_plans.len());
    let _ = writeln!(h, "    s.gpu_kernels              = {upper}_GPU_KERNELS;");
    let _ = writeln!(h, "    return s;");
    let _ = writeln!(h, "}}\n");

    let _ = writeln!(
        h,
        "static inline int {stem}_init_static(ErmineaRuntime *rt) {{"
    );
    let _ = writeln!(h, "    ErmineaBundleSpec s = {stem}_bundle_spec(NULL);");
    let _ = writeln!(h, "    void *fn_ptr = NULL;");
    let _ = writeln!(h, "    void (*typed_fn)({ciface_params}) = &{ciface_sym0};");
    let _ = writeln!(h, "    memcpy(&fn_ptr, &typed_fn, sizeof(fn_ptr));");
    let _ = writeln!(h, "    return erminea_rt_init(rt, &s, fn_ptr);");
    let _ = writeln!(h, "}}\n");

    let ptr_list: Vec<String> = union_hot_cols
        .iter()
        .map(|c| format!("(void *)cols->{}", c.name))
        .collect();

    let _ = writeln!(
        h,
        "static inline int {stem}_dispatch_tiles(ErmineaRuntime *rt, const {stem}_columns *cols, size_t capacity, uint32_t num_tiles, bool vram_resident, ErmineaBackendPolicy policy, float *out_steps, ErmineaDispatchStats *stats) {{"
    );
    let _ = writeln!(h, "    void *ptrs[{k}] = {{ {} }};", ptr_list.join(", "));
    let _ = writeln!(
        h,
        "    return erminea_rt_dispatch_tiles(rt, ptrs, capacity, num_tiles, vram_resident, policy, out_steps, stats);"
    );
    let _ = writeln!(h, "}}\n");

    let _ = writeln!(
        h,
        "static inline int {stem}_dispatch(ErmineaRuntime *rt, const {stem}_columns *cols, size_t capacity, bool vram_resident, ErmineaBackendPolicy policy, float *out_steps, ErmineaDispatchStats *stats) {{"
    );
    let _ = writeln!(
        h,
        "    return {stem}_dispatch_tiles(rt, cols, capacity, 1u, vram_resident, policy, out_steps, stats);"
    );
    let _ = writeln!(h, "}}\n");
    for pipe in &spec.pipelines {
        let mut step_ids = Vec::with_capacity(pipe.steps.len());
        for sname in &pipe.steps {
            if let Some(ki) = cpu_plans.iter().position(|p| &p.kernel_name == sname) {
                step_ids.push(format!("{ki}u"));
            }
        }
        if step_ids.len() == pipe.steps.len() && !step_ids.is_empty() {
            let _ = writeln!(
                h,
                "static inline int erminea_{stem}_pipeline_{}(const {stem}_columns *cols, size_t capacity, const uint32_t *param_words, float *out_steps) {{",
                pipe.name
            );
            let _ = writeln!(
                h,
                "    static const uint32_t k_steps[{}] = {{ {} }};",
                step_ids.len(),
                step_ids.join(", ")
            );
            let _ = writeln!(
                h,
                "    void *ptrs[{k}] = {{ {} }};",
                ptr_list.join(", ")
            );
            let _ = writeln!(
                h,
                "    return {stem}_cpu_run_pipeline(k_steps, {}u, ptrs, capacity, param_words, out_steps);",
                step_ids.len()
            );
            let _ = writeln!(h, "}}\n");
        }
    }
    h.push_str(&emit_c11_state_and_actions(stem, &spec, table));
    let _ = writeln!(h, "#endif /* ERMINEA_BUNDLE_{upper}_H */");

    if let Err(e) = fs::write(&hdr_path, h) {
        crate::emit_cli_error(json_out, &format!("failed to write `{hdr_path:?}`: {e}"));
        return 1;
    }

    if let Err(e) =
        compile_bundle_shared_lib(&tc.clang, out_dir, stem, &obj_path, &bundle_so_path)
    {
        crate::emit_cli_error(json_out, &e);
        return 1;
    }

    let py_src = generate_python_zero_copy_module(
        stem,
        &cpu_plans,
        &union_hot_cols,
        unified_tile_steps,
        cpu_plan0.simd_lanes,
        gpu_plan0.gpu_workgroup_size,
        vram_be,
        pcie_be,
        &spec,
        table,
    );
    if let Err(e) = fs::write(&py_bundle_path, py_src) {
        crate::emit_cli_error(json_out, &format!("failed to write `{py_bundle_path:?}`: {e}"));
        return 1;
    }

    let rs_src = generate_rust_zero_copy_module(
        stem,
        &cpu_plans,
        &union_hot_cols,
        unified_tile_steps,
        &spec,
        table,
    );
    if let Err(e) = fs::write(&rs_bundle_path, rs_src) {
        crate::emit_cli_error(json_out, &format!("failed to write `{rs_bundle_path:?}`: {e}"));
        return 1;
    }

    let wasm_mjs_src = generate_wasm_esm_loader(
        stem,
        &cpu_plans,
        &union_hot_cols,
        unified_tile_steps,
        cpu_plan0.simd_lanes,
        &spec,
        table,
    );
    if let Err(e) = fs::write(&wasm_mjs_path, wasm_mjs_src) {
        crate::emit_cli_error(json_out, &format!("failed to write `{wasm_mjs_path:?}`: {e}"));
        return 1;
    }

    let wgsl_file_src = if wgsl_sources.len() == 1 {
        wgsl_sources[0].clone()
    } else {
        let mut combined = String::new();
        for (gp, src) in gpu_plans.iter().zip(wgsl_sources.iter()) {
            let _ = writeln!(combined, "// === kernel: {} ===", gp.kernel_name);
            combined.push_str(src);
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
        combined
    };
    let wgsl_bytes = wgsl_file_src.len();
    if let Err(e) = fs::write(&wgsl_path, &wgsl_file_src) {
        crate::emit_cli_error(json_out, &format!("failed to write `{wgsl_path:?}`: {e}"));
        return 1;
    }

    let webgpu_mjs_src = generate_webgpu_esm_dispatcher(
        stem,
        &spec,
        &union_hot_cols,
        table,
        &gpu_plans,
        &wgsl_sources,
    );
    if let Err(e) = fs::write(&webgpu_mjs_path, webgpu_mjs_src) {
        crate::emit_cli_error(
            json_out,
            &format!("failed to write `{webgpu_mjs_path:?}`: {e}"),
        );
        return 1;
    }

    let kernel_names_json: Vec<erminea_spec::json::JsonValue> = cpu_plans
        .iter()
        .map(|p| erminea_spec::json::JsonValue::Str(p.kernel_name.clone()))
        .collect();

    let total_spirv_bytes: usize = all_spv_words.iter().map(|w| w.len() * 4).sum();
    let mut files_json = vec![
        erminea_spec::json::JsonValue::Str(obj_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(so_path.to_string_lossy().into_owned()),
    ];
    for p in &spv_paths {
        files_json.push(erminea_spec::json::JsonValue::Str(
            p.to_string_lossy().into_owned(),
        ));
    }
    files_json.extend([
        erminea_spec::json::JsonValue::Str(wgsl_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(webgpu_mjs_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(wasm_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(wasm_mjs_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(hdr_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(rt_dst_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(bundle_so_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(py_bundle_path.to_string_lossy().into_owned()),
        erminea_spec::json::JsonValue::Str(rs_bundle_path.to_string_lossy().into_owned()),
    ]);

    println!(
        "{}",
        erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
            "status": "bundle_emitted",
            "spec": stem,
            "kernel": cpu_plan0.kernel_name,
            "kernels": kernel_names_json,
            "num_kernels": cpu_plans.len() as u64,
            "num_params": num_params as u64,
            "proved_smt_obligations": total_smt_obligations as u64,
            "out_dir": out_dir_str,
            "tile_steps": unified_tile_steps,
            "cpu_simd_lanes": cpu_plan0.simd_lanes,
            "gpu_workgroup_size": gpu_plan0.gpu_workgroup_size,
            "vram_break_even_capacity": vram_be,
            "pcie_break_even_capacity": pcie_be,
            "spirv_bytes": total_spirv_bytes as u64,
            "wasm_simd128_bytes": wasm_bytes as u64,
            "wgsl_bytes": wgsl_bytes as u64,
            "proved_invariants": spec.invariants.len() as u64,
            "proved_actions": spec.discrete_actions.len() as u64,
            "total_bundle_ms": t0.elapsed().as_millis() as u64,
            "files": files_json
        }))
    );
    0
}

