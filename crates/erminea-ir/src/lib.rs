//! `erminea-ir`: Heterogeneous Schedule IR (S-expression parser, layout bindings,
//! linear typestate tokens, generic typed AST -> CPU/GPU MLIR compiler, and subprocess
//! `mlir-opt` / `mlir-translate` / `clang` toolchain driver).

pub mod action_codegen;
pub mod codegen;
pub mod host_proc_c;
pub mod host_proto_c;
pub mod host_rust;
pub mod sched_ast;
pub mod stencil2d;

pub use codegen::{
    compile_dynamic_kernel_plan, compile_kernel_plan, compile_kernel_plan_ext,
    compile_webgpu_wgsl_kernel, lower_quadrant_fold, lower_typed_expr_for_mlir,
    lower_typed_expr_for_smt, lower_typed_expr_with_monoid_and_locals_for_smt,
    lower_typed_expr_with_monoid_for_mlir, lower_typed_expr_with_monoid_for_smt,
    lower_typed_expr_with_witnesses_for_smt, CompiledKernelPlan, FloatCmpPred, HotColPlan,
    IntCmpPred, IrType, LoweredExpr, SmtLookupRecord, SmtWitnessCollector,
};
pub use sched_ast::{
    parse_schedule_sexp, parse_schedule_sexp_from_path, ExecutionTarget, KernelSchedule,
    ScheduleModule, SinApproxMode,
};

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// SPIR-V binary magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// WebAssembly binary magic number (`\0asm` = `0x6d736100` little-endian).
pub const WASM_MAGIC: u32 = 0x6d73_6100;

/// Physical storage mapping bound to a logical `erminea-spec` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysicalLayout {
    /// Structure-of-Arrays (separate contiguous aligned column buffers).
    SoA { align_bytes: u32 },
    /// Array-of-Structures-of-Arrays matched to CPU SIMD register width.
    AoSoA { lane_width: u32, align_bytes: u32 },
    /// GPU VRAM storage buffer tiled into on-chip workgroup shared SRAM.
    GpuWorkgroupTiled {
        workgroup_size: u32,
        tile_items: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutBinding {
    pub spec_table: String,
    pub hot_columns: Vec<String>,
    pub cold_columns: Vec<String>,
    pub hot_layout: PhysicalLayout,
}

/// Linear resource states for zero-overhead static CPU <-> GPU transfer verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotTokenState {
    Free,
    CpuWrite,
    GpuInFlight,
    ReadyToRead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearOp {
    AcquireCpuWrite { in_tok: TokenId, out_tok: TokenId },
    SubmitGpuDma { in_tok: TokenId, out_tok: TokenId },
    BlockingWaitFence { in_tok: TokenId, out_tok: TokenId },
    TryPollFenceComplete { in_tok: TokenId, out_tok: TokenId },
    ReleaseToFree { in_tok: TokenId, out_tok: TokenId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearCheckError {
    UseOfMissingOrConsumedToken(TokenId),
    InvalidStateTransition {
        token: TokenId,
        expected: SlotTokenState,
        actual: SlotTokenState,
    },
    BlockingOpInNonBlockingFn,
    UnconsumedLiveTokens(Vec<(TokenId, SlotTokenState)>),
}

/// Verifies linear single-use ownership and non-blocking RT constraints on host-GPU operations.
pub fn verify_linear_tokens(
    initial: Vec<(TokenId, SlotTokenState)>,
    ops: &[LinearOp],
    non_blocking_fn: bool,
    expected_return: TokenId,
) -> Result<SlotTokenState, LinearCheckError> {
    let mut live: HashMap<TokenId, SlotTokenState> = initial.into_iter().collect();

    let consume = |live: &mut HashMap<TokenId, SlotTokenState>,
                   tok: TokenId,
                   expected: SlotTokenState|
     -> Result<(), LinearCheckError> {
        let actual = live
            .remove(&tok)
            .ok_or(LinearCheckError::UseOfMissingOrConsumedToken(tok))?;
        if actual != expected {
            return Err(LinearCheckError::InvalidStateTransition {
                token: tok,
                expected,
                actual,
            });
        }
        Ok(())
    };

    for op in ops {
        match *op {
            LinearOp::AcquireCpuWrite { in_tok, out_tok } => {
                consume(&mut live, in_tok, SlotTokenState::Free)?;
                live.insert(out_tok, SlotTokenState::CpuWrite);
            }
            LinearOp::SubmitGpuDma { in_tok, out_tok } => {
                consume(&mut live, in_tok, SlotTokenState::CpuWrite)?;
                live.insert(out_tok, SlotTokenState::GpuInFlight);
            }
            LinearOp::BlockingWaitFence { in_tok, out_tok } => {
                if non_blocking_fn {
                    return Err(LinearCheckError::BlockingOpInNonBlockingFn);
                }
                consume(&mut live, in_tok, SlotTokenState::GpuInFlight)?;
                live.insert(out_tok, SlotTokenState::ReadyToRead);
            }
            LinearOp::TryPollFenceComplete { in_tok, out_tok } => {
                consume(&mut live, in_tok, SlotTokenState::GpuInFlight)?;
                live.insert(out_tok, SlotTokenState::ReadyToRead);
            }
            LinearOp::ReleaseToFree { in_tok, out_tok } => {
                consume(&mut live, in_tok, SlotTokenState::ReadyToRead)?;
                live.insert(out_tok, SlotTokenState::Free);
            }
        }
    }

    let ret_state =
        live.remove(&expected_return)
            .ok_or(LinearCheckError::UseOfMissingOrConsumedToken(
                expected_return,
            ))?;

    if !live.is_empty() {
        let mut leaked: Vec<_> = live.into_iter().collect();
        leaked.sort_by_key(|(id, _)| id.0);
        return Err(LinearCheckError::UnconsumedLiveTokens(leaked));
    }

    Ok(ret_state)
}

/// Core `mlir-opt` pass pipeline for lowering Erminea CPU vector/scf/affine MLIR to LLVM dialect.
pub const CPU_MLIR_OPT_FLAGS: &[&str] = &[
    "--lower-affine",
    "--convert-scf-to-cf",
    "--convert-vector-to-llvm",
    "--expand-strided-metadata",
    "--lower-affine",
    "--convert-arith-to-llvm",
    "--convert-math-to-llvm",
    "--finalize-memref-to-llvm",
    "--convert-func-to-llvm",
    "--convert-cf-to-llvm",
];

/// Core `mlir-opt` pass pipeline for lowering Erminea GPU MLIR to Vulkan SPIR-V dialect.
pub const GPU_MLIR_OPT_FLAGS: &[&str] = &[
    "--convert-math-to-spirv",
    "--convert-gpu-to-spirv",
    "--spirv-lower-abi-attrs",
    "--spirv-update-vce",
];

/// Emits a baseline C-interface textual MLIR SIMD FMA step module (used by standalone Phase 1 CLI subcommands).
pub fn emit_cpu_simd_step_mlir(kernel_name: &str, chunks: usize, lanes: usize) -> String {
    let total_elems = chunks * lanes;
    format!(
        r#"module {{
  func.func @{kernel_name}(
    %phase: memref<{total_elems}xf32> {{llvm.noalias}},
    %inc:   memref<{total_elems}xf32> {{llvm.noalias}},
    %env:   memref<{total_elems}xf32> {{llvm.noalias}},
    %decay: memref<{total_elems}xf32> {{llvm.noalias}},
    %out:   memref<1xf32> {{llvm.noalias}}
  ) attributes {{ llvm.emit_c_interface }} {{
    %c0 = arith.constant 0 : index
    %c_end = arith.constant {total_elems} : index
    %c_step = arith.constant {lanes} : index
    %zero_v = arith.constant dense<0.0> : vector<{lanes}xf32>
    %sum_v = scf.for %i = %c0 to %c_end step %c_step iter_args(%acc = %zero_v) -> (vector<{lanes}xf32>) {{
      %p = vector.load %phase[%i] : memref<{total_elems}xf32>, vector<{lanes}xf32>
      %inc_v = vector.load %inc[%i] : memref<{total_elems}xf32>, vector<{lanes}xf32>
      %e = vector.load %env[%i] : memref<{total_elems}xf32>, vector<{lanes}xf32>
      %d = vector.load %decay[%i] : memref<{total_elems}xf32>, vector<{lanes}xf32>
      %p_next = arith.addf %p, %inc_v : vector<{lanes}xf32>
      %e_next = arith.mulf %e, %d : vector<{lanes}xf32>
      %acc_next = vector.fma %p, %e, %acc : vector<{lanes}xf32>
      vector.store %p_next, %phase[%i] : memref<{total_elems}xf32>, vector<{lanes}xf32>
      vector.store %e_next, %env[%i] : memref<{total_elems}xf32>, vector<{lanes}xf32>
      scf.yield %acc_next : vector<{lanes}xf32>
    }}
    %total = vector.reduction <add>, %sum_v : vector<{lanes}xf32> into f32
    memref.store %total, %out[%c0] : memref<1xf32>
    return
  }}
}}
"#
    )
}

/// Emits a baseline Vulkan 1.3 `gpu.module` compute kernel (used by standalone Phase 1 CLI subcommands).
pub fn emit_gpu_spirv_step_mlir(
    kernel_name: &str,
    total_elems: usize,
    workgroup_size: usize,
) -> String {
    format!(
        r#"module attributes {{
  gpu.container_module,
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader], [SPV_KHR_storage_buffer_storage_class]>,
    #spirv.resource_limits<>>
}} {{
  gpu.module @kernels {{
    gpu.func @{kernel_name}(
      %phase: memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, 0)>}},
      %inc: memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, 1)>}},
      %env: memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, 2)>}},
      %decay: memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, 3)>}},
      %prod: memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, 4)>}}
    ) kernel attributes {{
      spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{workgroup_size}, 1, 1]>
    }} {{
      %bx = gpu.block_id x
      %bd = gpu.block_dim x
      %tx = gpu.thread_id x
      %wb = arith.muli %bx, %bd : index
      %idx = arith.addi %wb, %tx : index
      %c_end = arith.constant {total_elems} : index
      %in_bounds = arith.cmpi ult, %idx, %c_end : index
      scf.if %in_bounds {{
        %p = memref.load %phase[%idx] : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        %i = memref.load %inc[%idx]   : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        %e = memref.load %env[%idx]   : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        %d = memref.load %decay[%idx] : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        %p_next = arith.addf %p, %i : f32
        %e_next = arith.mulf %e, %d : f32
        %sample = arith.mulf %p, %e : f32
        memref.store %p_next, %phase[%idx] : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        memref.store %e_next, %env[%idx]   : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
        memref.store %sample, %prod[%idx]  : memref<{total_elems}xf32, #spirv.storage_class<StorageBuffer>>
      }}
      gpu.return
    }}
  }}
}}
"#
    )
}

/// Extracts the standalone `spirv.module ... { ... }` block emitted inside a container `module`.
pub fn extract_spirv_module_block(mlir_text: &str) -> Result<String, String> {
    let start = mlir_text
        .find("spirv.module")
        .ok_or_else(|| "no `spirv.module` found in lowered MLIR output".to_string())?;

    let bytes = mlir_text.as_bytes();
    let mut i = start;
    let mut depth = 0usize;
    let mut seen_open = false;
    let mut in_string = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        if b == b'"' {
            in_string = true;
        } else if b == b'{' {
            depth += 1;
            seen_open = true;
        } else if b == b'}' && seen_open {
            depth -= 1;
            if depth == 0 {
                let mut extracted = mlir_text[start..=i].to_string();
                extracted.push('\n');
                return Ok(extracted);
            }
        }
        i += 1;
    }

    Err("unterminated `spirv.module` block in lowered MLIR output".to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolProbe {
    pub found: bool,
    pub path: Option<String>,
    pub version_line: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlirToolchainStatus {
    pub mlir_opt: ToolProbe,
    pub mlir_translate: ToolProbe,
    pub clang: ToolProbe,
}

erminea_spec::impl_struct_to_json!(ToolProbe { found, path, version_line });
erminea_spec::impl_struct_to_json!(MlirToolchainStatus { mlir_opt, mlir_translate, clang });

#[derive(Debug, Clone)]
pub struct MlirToolchain {
    pub mlir_opt: PathBuf,
    pub mlir_translate: PathBuf,
    pub clang: PathBuf,
}

fn candidate_paths(env_key: &str, bin_name: &str) -> Vec<PathBuf> {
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
    out.push(PathBuf::from("/opt/rocm/lib/llvm/bin").join(bin_name));
    out.push(PathBuf::from("/usr/bin").join(bin_name));
    out
}

fn probe_binary(env_key: &str, bin_name: &str) -> (Option<PathBuf>, ToolProbe) {
    for cand in candidate_paths(env_key, bin_name) {
        if !cand.is_file() {
            continue;
        }
        if let Ok(output) = Command::new(&cand).arg("--version").output() {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                let first_line = text
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .map(|l| l.trim().to_string());
                let path_str = cand.to_string_lossy().into_owned();
                return (
                    Some(cand),
                    ToolProbe {
                        found: true,
                        path: Some(path_str),
                        version_line: first_line,
                    },
                );
            }
        }
    }
    (
        None,
        ToolProbe {
            found: false,
            path: None,
            version_line: None,
        },
    )
}

/// Probes `mlir-opt`, `mlir-translate`, and `clang` across environment overrides,
/// `$PATH`, `~/.local/bin`, and `/opt/rocm/lib/llvm/bin`.
pub fn probe_mlir_toolchain() -> (Option<MlirToolchain>, MlirToolchainStatus) {
    let (opt_path, mlir_opt) = probe_binary("ERMINEA_MLIR_OPT", "mlir-opt");
    let (tr_path, mlir_translate) = probe_binary("ERMINEA_MLIR_TRANSLATE", "mlir-translate");
    let (clang_path, clang) = probe_binary("ERMINEA_CLANG", "clang");

    let tc = match (opt_path, tr_path, clang_path) {
        (Some(mlir_opt), Some(mlir_translate), Some(clang)) => Some(MlirToolchain {
            mlir_opt,
            mlir_translate,
            clang,
        }),
        _ => None,
    };

    (
        tc,
        MlirToolchainStatus {
            mlir_opt,
            mlir_translate,
            clang,
        },
    )
}

fn make_temp_path(stem: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    env::temp_dir().join(format!("erminea_{stem}_{pid}_{seq}.{ext}"))
}

impl MlirToolchain {
    fn supports_ub_to_llvm(&self) -> bool {
        Command::new(&self.mlir_opt)
            .arg("--help")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains("convert-ub-to-llvm"))
            .unwrap_or(false)
    }

    /// Lowers textual CPU MLIR -> LLVM dialect -> LLVM IR -> relocatable native object (`.o`) for zero-dlopen C11 ABI static linking.
    pub fn compile_cpu_object(&self, mlir_src: &str, out_obj: &Path) -> Result<(), String> {
        let in_mlir = make_temp_path("cpu_obj_in", "mlir");
        let lowered_mlir = make_temp_path("cpu_obj_llvm", "mlir");
        let llvm_ll = make_temp_path("cpu_obj_ir", "ll");

        fs::write(&in_mlir, mlir_src).map_err(|e| format!("write temp mlir failed: {e}"))?;

        let result = (|| -> Result<(), String> {
            let mut opt_cmd = Command::new(&self.mlir_opt);
            for flag in CPU_MLIR_OPT_FLAGS {
                opt_cmd.arg(flag);
            }
            if self.supports_ub_to_llvm() {
                opt_cmd.arg("--convert-ub-to-llvm");
            }
            opt_cmd.arg("--reconcile-unrealized-casts");
            opt_cmd.arg(&in_mlir).arg("-o").arg(&lowered_mlir);

            let opt_out = opt_cmd
                .output()
                .map_err(|e| format!("failed to spawn mlir-opt: {e}"))?;
            if !opt_out.status.success() {
                return Err(format!(
                    "mlir-opt failed:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                ));
            }

            let tr_out = Command::new(&self.mlir_translate)
                .arg("--mlir-to-llvmir")
                .arg(&lowered_mlir)
                .arg("-o")
                .arg(&llvm_ll)
                .output()
                .map_err(|e| format!("failed to spawn mlir-translate: {e}"))?;
            if !tr_out.status.success() {
                return Err(format!(
                    "mlir-translate --mlir-to-llvmir failed:\n{}",
                    String::from_utf8_lossy(&tr_out.stderr)
                ));
            }

            let clang_out = Command::new(&self.clang)
                .args(["-O3", "-march=native", "-c", "-fPIC", "-Wno-override-module"])
                .arg(&llvm_ll)
                .arg("-o")
                .arg(out_obj)
                .output()
                .map_err(|e| format!("failed to spawn clang -c: {e}"))?;
            if !clang_out.status.success() {
                return Err(format!(
                    "clang object build failed:\n{}",
                    String::from_utf8_lossy(&clang_out.stderr)
                ));
            }
            Ok(())
        })();

        let _ = fs::remove_file(&in_mlir);
        let _ = fs::remove_file(&lowered_mlir);
        let _ = fs::remove_file(&llvm_ll);
        result
    }

    /// Merges multiple single-kernel `module { func.func @... }` textual CPU MLIR modules into one module.
    pub fn merge_cpu_mlir_modules(modules: &[String]) -> Result<String, String> {
        if modules.is_empty() {
            return Err("cannot merge empty MLIR module list".to_string());
        }
        if modules.len() == 1 {
            return Ok(modules[0].clone());
        }
        let mut out = String::from("module {\n");
        for m in modules {
            let trimmed = m.trim();
            let inner = trimmed
                .strip_prefix("module {")
                .and_then(|s| s.strip_suffix('}'))
                .ok_or_else(|| "expected `module { ... }` wrapper on CPU MLIR module".to_string())?;
            out.push_str(inner);
            if !out.ends_with('\n') {
                out.push('\n');
            }
        }
        out.push_str("}\n");
        Ok(out)
    }

    /// Multi-kernel + uniform-params WebAssembly SIMD128 compiler (`erminea_wasm_dispatch_kernel` + backward-compatible exports).
    #[allow(clippy::too_many_arguments)]
    pub fn compile_wasm_simd128_multi(
        &self,
        mlir_src: &str,
        entry_symbols: &[String],
        num_hot_columns: usize,
        default_param_words: &[u32],
        tile_steps: usize,
        simd_lanes: usize,
        out_wasm: &Path,
    ) -> Result<usize, String> {
        if entry_symbols.is_empty() {
            return Err("empty entry_symbols for Wasm export".to_string());
        }
        if num_hot_columns == 0 || num_hot_columns > 24 {
            return Err(format!("unsupported hot column count for Wasm export: {num_hot_columns}"));
        }
        let num_params = default_param_words.len();
        let has_params = num_params > 0;
        let total_mrs = num_hot_columns + 1 + usize::from(has_params);

        let in_mlir = make_temp_path("wasm_m_in", "mlir");
        let lowered_mlir = make_temp_path("wasm_m_llvm", "mlir");
        let llvm_ll = make_temp_path("wasm_m_ir", "ll");
        let shim_c = make_temp_path("wasm_m_shim", "c");

        fs::write(&in_mlir, mlir_src).map_err(|e| format!("write temp wasm mlir failed: {e}"))?;

        let ciface_params = vec!["WasmMemRef1D *"; total_mrs].join(", ");
        let col_params_str = (0..num_hot_columns)
            .map(|i| format!("u32 col{i}_off"))
            .collect::<Vec<_>>()
            .join(", ");
        let col_args_str = (0..num_hot_columns)
            .map(|i| format!("col{i}_off"))
            .collect::<Vec<_>>()
            .join(", ");
        let ciface_call_args_str = (0..total_mrs)
            .map(|i| format!("&mrs[{i}]"))
            .collect::<Vec<_>>()
            .join(", ");

        let mut init_mrs = String::new();
        for i in 0..num_hot_columns {
            init_mrs.push_str(&format!(
                "    mrs[{i}] = make_mr((void *)(uptr)col{i}_off, (i64)capacity);\n"
            ));
        }

        let mut externs = String::new();
        let mut switch_cases = String::new();
        for (ki, sym) in entry_symbols.iter().enumerate() {
            let csym = format!("_mlir_ciface_{sym}");
            externs.push_str(&format!("extern void {csym}({ciface_params});\n"));
            switch_cases.push_str(&format!(
                "            case {ki}u: {csym}({ciface_call_args_str}); break;\n"
            ));
        }

        let default_params_c = if has_params {
            let vals = default_param_words
                .iter()
                .map(|w| format!("0x{w:08x}u"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "static u32 ERMINEA_DEFAULT_PARAMS[{num_params}] = {{ {vals} }};\n"
            )
        } else {
            String::new()
        };
        let bind_params_c = if has_params {
            format!(
                "    void *p_ptr = params_off ? (void *)(uptr)params_off : (void *)ERMINEA_DEFAULT_PARAMS;\n    mrs[{}] = make_mr(p_ptr, (i64){num_params}u);\n",
                num_hot_columns + 1
            )
        } else {
            "    (void)params_off;\n".to_string()
        };

        let shim_code = format!(
            r#"typedef __UINT32_TYPE__  u32;
typedef __INT32_TYPE__   i32;
typedef __INT64_TYPE__   i64;
typedef __UINTPTR_TYPE__ uptr;

extern unsigned char __heap_base;

float fmaxf(float a, float b) {{
    if (a != a) return b;
    if (b != b) return a;
    return __builtin_wasm_max_f32(a, b);
}}

float fminf(float a, float b) {{
    if (a != a) return b;
    if (b != b) return a;
    return __builtin_wasm_min_f32(a, b);
}}

float floorf(float x) {{ return __builtin_floorf(x); }}
float ceilf(float x) {{ return __builtin_ceilf(x); }}
float sqrtf(float x) {{ return __builtin_sqrtf(x); }}
float fabsf(float x) {{ return __builtin_fabsf(x); }}

typedef struct __attribute__((aligned(8))) {{
    void *base_ptr;
    void *data;
    i64   offset;
    i64   sizes[1];
    i64   strides[1];
}} WasmMemRef1D;

static inline WasmMemRef1D make_mr(void *ptr, i64 len) {{
    WasmMemRef1D m;
    m.base_ptr   = ptr;
    m.data       = ptr;
    m.offset     = 0;
    m.sizes[0]   = len;
    m.strides[0] = 1;
    return m;
}}

{externs}
{default_params_c}

u32 erminea_wasm_heap_base(void) {{
    u32 hb = (u32)(uptr)&__heap_base;
    return (hb + 63u) & ~63u;
}}

u32 erminea_wasm_tile_steps(void) {{ return {tile_steps}u; }}
u32 erminea_wasm_simd_lanes(void) {{ return {simd_lanes}u; }}
u32 erminea_wasm_num_kernels(void) {{ return {num_kernels}u; }}
u32 erminea_wasm_num_params(void) {{ return {num_params}u; }}

i32 erminea_wasm_dispatch_kernel(u32 kernel_idx, {col_params_str}, u32 capacity, u32 num_tiles, u32 out_off, u32 params_off) {{
    if (capacity == 0u || num_tiles == 0u || kernel_idx >= {num_kernels}u) return -1;
    WasmMemRef1D mrs[{total_mrs}];
{init_mrs}{bind_params_c}    for (u32 t = 0u; t < num_tiles; ++t) {{
        void *tile_out = (void *)(uptr)(out_off + t * {tile_steps}u * 4u);
        mrs[{num_hot_columns}] = make_mr(tile_out, (i64){tile_steps}u);
        switch (kernel_idx) {{
{switch_cases}            default: return -1;
        }}
    }}
    return 0;
}}

i32 erminea_wasm_dispatch_tiles({col_params_str}, u32 capacity, u32 num_tiles, u32 out_off) {{
    return erminea_wasm_dispatch_kernel(0u, {col_args_str}, capacity, num_tiles, out_off, 0u);
}}

i32 erminea_wasm_dispatch({col_params_str}, u32 capacity, u32 out_off) {{
    return erminea_wasm_dispatch_kernel(0u, {col_args_str}, capacity, 1u, out_off, 0u);
}}
"#,
            num_kernels = entry_symbols.len(),
        );
        fs::write(&shim_c, shim_code).map_err(|e| format!("write temp wasm shim failed: {e}"))?;

        let result = (|| -> Result<usize, String> {
            let mut opt_cmd = Command::new(&self.mlir_opt);
            for flag in CPU_MLIR_OPT_FLAGS {
                opt_cmd.arg(flag);
            }
            if self.supports_ub_to_llvm() {
                opt_cmd.arg("--convert-ub-to-llvm");
            }
            opt_cmd.arg("--reconcile-unrealized-casts");
            opt_cmd.arg(&in_mlir).arg("-o").arg(&lowered_mlir);
            let opt_out = opt_cmd
                .output()
                .map_err(|e| format!("failed to spawn mlir-opt for Wasm: {e}"))?;
            if !opt_out.status.success() {
                return Err(format!(
                    "mlir-opt (Wasm) failed:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                ));
            }

            let tr_out = Command::new(&self.mlir_translate)
                .arg("--mlir-to-llvmir")
                .arg(&lowered_mlir)
                .arg("-o")
                .arg(&llvm_ll)
                .output()
                .map_err(|e| format!("failed to spawn mlir-translate for Wasm: {e}"))?;
            if !tr_out.status.success() {
                return Err(format!(
                    "mlir-translate (Wasm) failed:\n{}",
                    String::from_utf8_lossy(&tr_out.stderr)
                ));
            }

            let ll_raw = fs::read_to_string(&llvm_ll)
                .map_err(|e| format!("read wasm llvm.ll failed: {e}"))?;
            let mut ll_fixed = String::with_capacity(ll_raw.len());
            for line in ll_raw.lines() {
                if line.starts_with("target datalayout =") || line.starts_with("target triple =") {
                    continue;
                }
                ll_fixed.push_str(line);
                ll_fixed.push('\n');
            }
            fs::write(&llvm_ll, ll_fixed)
                .map_err(|e| format!("rewrite wasm llvm.ll failed: {e}"))?;

            let clang_out = Command::new(&self.clang)
                .args([
                    "--target=wasm32-unknown-unknown",
                    "-O3",
                    "-msimd128",
                    "-nostdlib",
                    "-Wno-override-module",
                    "-Wl,--no-entry",
                    "-Wl,--export=erminea_wasm_heap_base",
                    "-Wl,--export=erminea_wasm_tile_steps",
                    "-Wl,--export=erminea_wasm_simd_lanes",
                    "-Wl,--export=erminea_wasm_num_kernels",
                    "-Wl,--export=erminea_wasm_num_params",
                    "-Wl,--export=erminea_wasm_dispatch_kernel",
                    "-Wl,--export=erminea_wasm_dispatch_tiles",
                    "-Wl,--export=erminea_wasm_dispatch",
                    "-Wl,--initial-memory=2097152",
                ])
                .arg(&llvm_ll)
                .arg(&shim_c)
                .arg("-o")
                .arg(out_wasm)
                .output()
                .map_err(|e| format!("failed to spawn clang --target=wasm32: {e}"))?;
            if !clang_out.status.success() {
                return Err(format!(
                    "clang Wasm SIMD128 build failed:\n{}",
                    String::from_utf8_lossy(&clang_out.stderr)
                ));
            }

            let bytes = fs::read(out_wasm).map_err(|e| format!("read .wasm failed: {e}"))?;
            if bytes.len() < 8
                || u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) != WASM_MAGIC
            {
                return Err("compiled .wasm header failed magic check (`\\0asm`)".to_string());
            }
            Ok(bytes.len())
        })();

        let _ = fs::remove_file(&in_mlir);
        let _ = fs::remove_file(&lowered_mlir);
        let _ = fs::remove_file(&llvm_ll);
        let _ = fs::remove_file(&shim_c);
        result
    }

    /// Lowers dynamic-capacity textual CPU Vector MLIR -> LLVM IR -> standalone zero-import
    /// WebAssembly SIMD128 module (`.wasm`, `--target=wasm32-unknown-unknown -O3 -msimd128 -nostdlib`)
    /// with flat 32-bit byte-offset exports (`erminea_wasm_dispatch`, `erminea_wasm_dispatch_tiles`).
    pub fn compile_wasm_simd128(
        &self,
        mlir_src: &str,
        entry_symbol: &str,
        num_hot_columns: usize,
        tile_steps: usize,
        simd_lanes: usize,
        out_wasm: &Path,
    ) -> Result<usize, String> {
        if num_hot_columns == 0 || num_hot_columns > 24 {
            return Err(format!("unsupported hot column count for Wasm export: {num_hot_columns}"));
        }
        let in_mlir = make_temp_path("wasm_in", "mlir");
        let lowered_mlir = make_temp_path("wasm_llvm", "mlir");
        let llvm_ll = make_temp_path("wasm_ir", "ll");
        let shim_c = make_temp_path("wasm_shim", "c");

        fs::write(&in_mlir, mlir_src).map_err(|e| format!("write temp wasm mlir failed: {e}"))?;

        let ciface_sym = format!("_mlir_ciface_{entry_symbol}");
        let ciface_params = vec!["WasmMemRef1D *"; num_hot_columns + 1].join(", ");
        let col_params: Vec<String> = (0..num_hot_columns).map(|i| format!("u32 col{i}_off")).collect();
        let col_args: Vec<String> = (0..num_hot_columns).map(|i| format!("col{i}_off")).collect();
        let ciface_call_args: Vec<String> = (0..=num_hot_columns).map(|i| format!("&mrs[{i}]")).collect();
        let mut init_mrs = String::new();
        for i in 0..num_hot_columns {
            init_mrs.push_str(&format!(
                "    mrs[{i}] = make_mr((void *)(uptr)col{i}_off, (i64)capacity);\n"
            ));
        }

        let shim_code = format!(
            r#"typedef __UINT32_TYPE__  u32;
typedef __INT32_TYPE__   i32;
typedef __INT64_TYPE__   i64;
typedef __UINTPTR_TYPE__ uptr;

extern unsigned char __heap_base;

/* Freestanding IEEE-754 helpers for LLVM wasm32 vector.reduction <max>/<min> lowering */
float fmaxf(float a, float b) {{
    if (a != a) return b;
    if (b != b) return a;
    return __builtin_wasm_max_f32(a, b);
}}

float fminf(float a, float b) {{
    if (a != a) return b;
    if (b != b) return a;
    return __builtin_wasm_min_f32(a, b);
}}

float floorf(float x) {{
    return __builtin_floorf(x);
}}

float ceilf(float x) {{
    return __builtin_ceilf(x);
}}

float sqrtf(float x) {{
    return __builtin_sqrtf(x);
}}

float fabsf(float x) {{
    return __builtin_fabsf(x);
}}

typedef struct __attribute__((aligned(8))) {{
    void *base_ptr;
    void *data;
    i64   offset;
    i64   sizes[1];
    i64   strides[1];
}} WasmMemRef1D;

static inline WasmMemRef1D make_mr(void *ptr, i64 len) {{
    WasmMemRef1D m;
    m.base_ptr   = ptr;
    m.data       = ptr;
    m.offset     = 0;
    m.sizes[0]   = len;
    m.strides[0] = 1;
    return m;
}}

extern void {ciface_sym}({ciface_params});

u32 erminea_wasm_heap_base(void) {{
    u32 hb = (u32)(uptr)&__heap_base;
    return (hb + 63u) & ~63u;
}}

u32 erminea_wasm_tile_steps(void) {{
    return {tile_steps}u;
}}

u32 erminea_wasm_simd_lanes(void) {{
    return {simd_lanes}u;
}}

i32 erminea_wasm_dispatch_tiles({col_params_str}, u32 capacity, u32 num_tiles, u32 out_off) {{
    if (capacity == 0u || num_tiles == 0u) return 0;
    WasmMemRef1D mrs[{total_mrs}];
{init_mrs}    for (u32 t = 0u; t < num_tiles; ++t) {{
        void *tile_out = (void *)(uptr)(out_off + t * {tile_steps}u * 4u);
        mrs[{num_hot_columns}] = make_mr(tile_out, (i64){tile_steps}u);
        {ciface_sym}({ciface_call_args_str});
    }}
    return 0;
}}

i32 erminea_wasm_dispatch({col_params_str}, u32 capacity, u32 out_off) {{
    return erminea_wasm_dispatch_tiles({col_args_str}, capacity, 1u, out_off);
}}
"#,
            col_params_str = col_params.join(", "),
            col_args_str = col_args.join(", "),
            total_mrs = num_hot_columns + 1,
            ciface_call_args_str = ciface_call_args.join(", "),
        );

        fs::write(&shim_c, shim_code).map_err(|e| format!("write temp wasm shim failed: {e}"))?;

        let result = (|| -> Result<usize, String> {
            let mut opt_cmd = Command::new(&self.mlir_opt);
            for flag in CPU_MLIR_OPT_FLAGS {
                opt_cmd.arg(flag);
            }
            if self.supports_ub_to_llvm() {
                opt_cmd.arg("--convert-ub-to-llvm");
            }
            opt_cmd.arg("--reconcile-unrealized-casts");
            opt_cmd.arg(&in_mlir).arg("-o").arg(&lowered_mlir);

            let opt_out = opt_cmd
                .output()
                .map_err(|e| format!("failed to spawn mlir-opt for Wasm: {e}"))?;
            if !opt_out.status.success() {
                return Err(format!(
                    "mlir-opt Wasm lowering failed:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                ));
            }

            let tr_out = Command::new(&self.mlir_translate)
                .arg("--mlir-to-llvmir")
                .arg(&lowered_mlir)
                .arg("-o")
                .arg(&llvm_ll)
                .output()
                .map_err(|e| format!("failed to spawn mlir-translate for Wasm: {e}"))?;
            if !tr_out.status.success() {
                return Err(format!(
                    "mlir-translate --mlir-to-llvmir (Wasm) failed:\n{}",
                    String::from_utf8_lossy(&tr_out.stderr)
                ));
            }

            let clang_out = Command::new(&self.clang)
                .args([
                    "--target=wasm32-unknown-unknown",
                    "-O3",
                    "-msimd128",
                    "-nostdlib",
                    "-Wno-override-module",
                    "-Wl,--no-entry",
                    "-Wl,-z,stack-size=65536",
                    "-Wl,--initial-memory=1048576",
                    "-Wl,--export=erminea_wasm_heap_base",
                    "-Wl,--export=erminea_wasm_tile_steps",
                    "-Wl,--export=erminea_wasm_simd_lanes",
                    "-Wl,--export=erminea_wasm_dispatch",
                    "-Wl,--export=erminea_wasm_dispatch_tiles",
                ])
                .arg(&llvm_ll)
                .arg(&shim_c)
                .arg("-o")
                .arg(out_wasm)
                .output()
                .map_err(|e| format!("failed to spawn clang --target=wasm32: {e}"))?;
            if !clang_out.status.success() {
                return Err(format!(
                    "clang wasm32+simd128 link failed:\n{}",
                    String::from_utf8_lossy(&clang_out.stderr)
                ));
            }

            let bytes = fs::read(out_wasm)
                .map_err(|e| format!("read output .wasm binary failed: {e}"))?;
            if bytes.len() < 8 {
                return Err(format!("invalid .wasm binary size ({} bytes)", bytes.len()));
            }
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if magic != WASM_MAGIC {
                return Err(format!(
                    "invalid Wasm magic header: expected 0x{WASM_MAGIC:08x}, got 0x{magic:08x}"
                ));
            }
            Ok(bytes.len())
        })();

        let _ = fs::remove_file(&in_mlir);
        let _ = fs::remove_file(&lowered_mlir);
        let _ = fs::remove_file(&llvm_ll);
        let _ = fs::remove_file(&shim_c);
        result
    }

    /// Lowers textual CPU MLIR -> LLVM dialect -> LLVM IR -> native `-O3 -march=native` shared library (`.so`).
    pub fn compile_cpu_shared_lib(&self, mlir_src: &str, out_so: &Path) -> Result<(), String> {
        let in_mlir = make_temp_path("cpu_in", "mlir");
        let lowered_mlir = make_temp_path("cpu_llvm", "mlir");
        let llvm_ll = make_temp_path("cpu_ir", "ll");

        fs::write(&in_mlir, mlir_src).map_err(|e| format!("write temp mlir failed: {e}"))?;

        let result = (|| -> Result<(), String> {
            let mut opt_cmd = Command::new(&self.mlir_opt);
            for flag in CPU_MLIR_OPT_FLAGS {
                opt_cmd.arg(flag);
            }
            if self.supports_ub_to_llvm() {
                opt_cmd.arg("--convert-ub-to-llvm");
            }
            opt_cmd.arg("--reconcile-unrealized-casts");
            opt_cmd.arg(&in_mlir).arg("-o").arg(&lowered_mlir);

            let opt_out = opt_cmd
                .output()
                .map_err(|e| format!("failed to spawn mlir-opt: {e}"))?;
            if !opt_out.status.success() {
                return Err(format!(
                    "mlir-opt failed:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                ));
            }

            let tr_out = Command::new(&self.mlir_translate)
                .arg("--mlir-to-llvmir")
                .arg(&lowered_mlir)
                .arg("-o")
                .arg(&llvm_ll)
                .output()
                .map_err(|e| format!("failed to spawn mlir-translate: {e}"))?;
            if !tr_out.status.success() {
                return Err(format!(
                    "mlir-translate --mlir-to-llvmir failed:\n{}",
                    String::from_utf8_lossy(&tr_out.stderr)
                ));
            }

            let clang_out = Command::new(&self.clang)
                .args([
                    "-O3",
                    "-march=native",
                    "-shared",
                    "-fPIC",
                    "-Wno-override-module",
                ])
                .arg(&llvm_ll)
                .arg("-o")
                .arg(out_so)
                .output()
                .map_err(|e| format!("failed to spawn clang: {e}"))?;
            if !clang_out.status.success() {
                return Err(format!(
                    "clang shared library build failed:\n{}",
                    String::from_utf8_lossy(&clang_out.stderr)
                ));
            }
            Ok(())
        })();

        let _ = fs::remove_file(&in_mlir);
        let _ = fs::remove_file(&lowered_mlir);
        let _ = fs::remove_file(&llvm_ll);
        result
    }

    /// Lowers textual GPU MLIR -> `spirv.module` -> serialized Vulkan 1.3 SPIR-V binary (`.spv`)
    /// and returns validated little-endian 32-bit SPIR-V words.
    pub fn compile_gpu_spirv(&self, mlir_src: &str, out_spv: &Path) -> Result<Vec<u32>, String> {
        let in_mlir = make_temp_path("gpu_in", "mlir");
        let lowered_mlir = make_temp_path("gpu_spv_all", "mlir");
        let extracted_mlir = make_temp_path("gpu_spv_mod", "mlir");

        fs::write(&in_mlir, mlir_src).map_err(|e| format!("write temp gpu mlir failed: {e}"))?;

        let result = (|| -> Result<Vec<u32>, String> {
            let mut opt_cmd = Command::new(&self.mlir_opt);
            for flag in GPU_MLIR_OPT_FLAGS {
                opt_cmd.arg(flag);
            }
            opt_cmd.arg(&in_mlir).arg("-o").arg(&lowered_mlir);

            let opt_out = opt_cmd
                .output()
                .map_err(|e| format!("failed to spawn mlir-opt for SPIR-V: {e}"))?;
            if !opt_out.status.success() {
                return Err(format!(
                    "mlir-opt SPIR-V lowering failed:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                ));
            }

            let lowered_text = fs::read_to_string(&lowered_mlir)
                .map_err(|e| format!("read lowered SPIR-V mlir failed: {e}"))?;
            let spv_mod_text = extract_spirv_module_block(&lowered_text)?;
            fs::write(&extracted_mlir, spv_mod_text)
                .map_err(|e| format!("write extracted spirv.module failed: {e}"))?;

            let tr_out = Command::new(&self.mlir_translate)
                .args(["--no-implicit-module", "--serialize-spirv"])
                .arg(&extracted_mlir)
                .arg("-o")
                .arg(out_spv)
                .output()
                .map_err(|e| format!("failed to spawn mlir-translate --serialize-spirv: {e}"))?;
            if !tr_out.status.success() {
                return Err(format!(
                    "mlir-translate --serialize-spirv failed:\n{}",
                    String::from_utf8_lossy(&tr_out.stderr)
                ));
            }

            let bytes =
                fs::read(out_spv).map_err(|e| format!("read output .spv binary failed: {e}"))?;
            if bytes.len() < 20 || bytes.len() % 4 != 0 {
                return Err(format!(
                    "invalid SPIR-V binary size ({} bytes)",
                    bytes.len()
                ));
            }

            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            if words[0] != SPIRV_MAGIC {
                return Err(format!(
                    "invalid SPIR-V magic header: expected 0x{SPIRV_MAGIC:08x}, got 0x{:08x}",
                    words[0]
                ));
            }
            Ok(words)
        })();

        let _ = fs::remove_file(&in_mlir);
        let _ = fs::remove_file(&lowered_mlir);
        let _ = fs::remove_file(&extracted_mlir);
        result
    }
}
