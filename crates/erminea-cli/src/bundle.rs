use crate::action_codegen::{
    emit_c11_state_and_actions, emit_js_state_and_actions, emit_python_state_and_actions,
};
use erminea_ir::{
    compile_dynamic_kernel_plan, compile_webgpu_wgsl_kernel, probe_mlir_toolchain,
    CompiledKernelPlan, MlirToolchain,
};
use erminea_judge::{
    autotune_spec, prove_kernel_schedule_smt, prove_spec_actions_smt, sweep_capacities_spec,
    AutotuneTargetFilter,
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

fn c_col_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "float *",
        ScalarType::I32 => "int32_t *",
        ScalarType::U32 => "uint32_t *",
        _ => "void *",
    }
}

fn rust_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "f32",
        ScalarType::I32 => "i32",
        ScalarType::U32 => "u32",
        _ => "u32",
    }
}

fn c_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "float",
        ScalarType::I32 => "int32_t",
        ScalarType::U32 => "uint32_t",
        _ => "uint32_t",
    }
}

fn py_col_meta(ty: ScalarType) -> (&'static str, &'static str, &'static str) {
    match ty {
        ScalarType::F32 => ("float32", "f", "ctypes.c_float"),
        ScalarType::I32 => ("int32", "i", "ctypes.c_int32"),
        ScalarType::U32 => ("uint32", "I", "ctypes.c_uint32"),
        _ => ("uint32", "I", "ctypes.c_uint32"),
    }
}

fn param_kind_str(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "f32",
        ScalarType::I32 => "i32",
        ScalarType::U32 => "u32",
        _ => "u32",
    }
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
        ScalarType::I32 => format!("{}", p.default_bits as i32),
        ScalarType::U32 | _ => format!("{}", p.default_bits),
    }
}

fn js_typed_array_name(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 => "Float32Array",
        ScalarType::I32 => "Int32Array",
        ScalarType::U32 => "Uint32Array",
        _ => "Uint32Array",
    }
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

fn emit_js_param_metadata(table: &TableSpec) -> (String, String, String) {
    let mut specs_js = String::new();
    let mut defaults_js = String::new();
    let mut words_js = Vec::with_capacity(table.params.len());
    for (idx, p) in table.params.iter().enumerate() {
        let kind = param_kind_str(p.ty);
        let def_lit = format_param_default_js_py(p);
        let _ = writeln!(
            specs_js,
            "  {{ name: {:?}, index: {idx}, kind: {kind:?}, defaultVal: {def_lit}, defaultBits: 0x{:08x} }},",
            p.name, p.default_bits
        );
        let _ = writeln!(defaults_js, "  {:?}: {def_lit},", p.name);
        words_js.push(format!("0x{:08x}", p.default_bits));
    }
    (specs_js, defaults_js, words_js.join(", "))
}

#[allow(clippy::too_many_arguments)]
fn generate_webgpu_esm_dispatcher(
    stem: &str,
    spec: &SpecModule,
    hot_columns: &[erminea_ir::HotColPlan],
    table: &TableSpec,
    gpu_plans: &[CompiledKernelPlan],
    wgsl_sources: &[String],
) -> String {
    let pascal = to_pascal_case(stem);
    let webgpu_class = format!("{pascal}WebGpu");
    let auto_class = format!("{pascal}BrowserAuto");
    let wasm_class = format!("{pascal}Wasm");

    let p0 = &gpu_plans[0];
    let kernel_name = &p0.kernel_name;
    let tile_steps = p0.tile_steps;
    let gpu_wg_size = p0.gpu_workgroup_size;
    let gpu_single_workgroup = p0.gpu_single_workgroup;
    let wgsl_source0 = &wgsl_sources[0];

    let mut col_meta_js = String::new();
    for col in hot_columns {
        let ctor = js_typed_array_name(col.ty);
        col_meta_js.push_str(&format!(
            "  {{ name: {:?}, ctor: {ctor}, typeName: {:?}, mutated: {} }},\n",
            col.name,
            ctor,
            if col.mutated { "true" } else { "false" }
        ));
    }
    let mut cold_meta_js = String::new();
    for col in &table.columns {
        if col.ty.is_hot_kernel_scalar() && !hot_columns.iter().any(|h| h.name == col.name) {
            let ctor = js_typed_array_name(col.ty);
            cold_meta_js.push_str(&format!(
                "  {{ name: {:?}, ctor: {ctor}, typeName: {:?} }},\n",
                col.name, ctor
            ));
        }
    }

    let mut kernel_specs_js = String::new();
    let mut kernel_names_js = Vec::with_capacity(gpu_plans.len());
    let mut kernel_index_js = String::new();
    for (ki, (gp, wgsl)) in gpu_plans.iter().zip(wgsl_sources.iter()).enumerate() {
        let k_spec = &spec.kernels[ki];
        let ref_cols = k_spec.referenced_columns();
        let used_mask = gp
            .hot_columns
            .iter()
            .map(|c| if ref_cols.contains(&c.name) { "true" } else { "false" })
            .collect::<Vec<_>>()
            .join(", ");
        let mut_mask = gp
            .hot_columns
            .iter()
            .map(|c| if c.mutated { "true" } else { "false" })
            .collect::<Vec<_>>()
            .join(", ");
        let num_reduces = k_spec.num_reduces().max(1);
        let has_red = if gp.reduce_op.is_some() || k_spec.num_reduces() > 0 { "true" } else { "false" };
        let has_sc = if !k_spec.scans.is_empty() || !k_spec.compacts.is_empty() { "true" } else { "false" };
        let single_wg = if gp.gpu_single_workgroup { "true" } else { "false" };
        let _ = writeln!(
            kernel_specs_js,
            "  {{ name: {:?}, index: {ki}, tileSteps: {}, workgroupSize: {}, singleWorkgroup: {single_wg}, hasReduce: {has_red}, numReduces: {num_reduces}, hasScanOrCompact: {has_sc}, usedMask: [{used_mask}], mutatedMask: [{mut_mask}], wgsl: {wgsl:?} }},",
            gp.kernel_name, gp.tile_steps, gp.gpu_workgroup_size
        );
        kernel_names_js.push(format!("{:?}", gp.kernel_name));
        let _ = writeln!(kernel_index_js, "  {:?}: {ki},", gp.kernel_name);
    }
    let kernel_names_str = kernel_names_js.join(", ");
    let mut pipelines_js = String::new();
    let mut pipeline_methods_js = String::new();
    let mut auto_pipeline_methods_js = String::new();
    let mut pipeline_exports_js = String::new();
    for pipe in &spec.pipelines {
        let steps_arr = pipe
            .steps
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(pipelines_js, "  {:?}: [{steps_arr}],", pipe.name);
        let _ = writeln!(
            pipeline_methods_js,
            "\n  pipeline_{}(opts = {{}}) {{\n    return this.runPipeline(PIPELINES[{:?}], opts);\n  }}",
            pipe.name, pipe.name
        );
        let _ = writeln!(
            auto_pipeline_methods_js,
            "\n  pipeline_{}(opts = {{}}) {{\n    if (this.webgpu) return this.webgpu.pipeline_{}(opts);\n    const cap = opts.capacity ?? (opts[COLUMN_SPECS[0].name] ? opts[COLUMN_SPECS[0].name].length : 0);\n    const arena = this.wasm.allocViews(cap, 1);\n    for (let i = 0; i < COLUMN_SPECS.length; i++) {{\n      const cs = COLUMN_SPECS[i];\n      const arr = opts[cs.name] ?? (opts.inputs && opts.inputs[cs.name]);\n      if (arr && (arr.buffer !== arena.colViews[i].buffer || arr.byteOffset !== arena.colViews[i].byteOffset)) arena.colViews[i].set(arr);\n    }}\n    const out = arena.runPipeline(PIPELINES[{:?}], opts.params ?? null);\n    return Promise.resolve({{ out, columns: arena.columns, stats: {{ executedBackend: \"wasm_simd128\" }} }});\n  }}",
            pipe.name, pipe.name, pipe.name
        );
        let _ = writeln!(
            pipeline_exports_js,
            "export function erminea_{stem}_pipeline_{}(runner, opts = {{}}) {{\n  return runner.runPipeline(PIPELINES[{:?}], opts);\n}}",
            pipe.name, pipe.name
        );
    }
    let (param_specs_js, default_params_js, default_param_words_js) = emit_js_param_metadata(table);

    format!(
        r#"// Auto-generated by `erminea emit-bundle` for spec `{stem}` (primary kernel `{kernel_name}`).
// Provides W3C WebGPU Compute multi-kernel VRAM pipeline (`{webgpu_class}`)
// and unified Browser Wasm SIMD128 + WebGPU break-even routing (`{auto_class}`).

import {{ {wasm_class}, ACTION_NAMES, createInitialState, applyDiscreteAction }} from "./{stem}_wasm.mjs";
export {{ ACTION_NAMES, createInitialState, applyDiscreteAction }};

export const SPEC_NAME = {stem:?};
export const KERNEL_NAME = {kernel_name:?};
export const KERNEL_NAMES = [{kernel_names_str}];
export const KERNEL_INDEX = {{
{kernel_index_js}}};
export const TILE_STEPS = {tile_steps};
export const GPU_WORKGROUP_SIZE = {gpu_wg_size};
export const GPU_SINGLE_WORKGROUP = {gpu_single_workgroup};
export const BROWSER_WEBGPU_BREAK_EVEN_WORK = 16384;
export const WGSL_SOURCE = {wgsl_source0:?};

export const PARAM_SPECS = [
{param_specs_js}];
export const DEFAULT_PARAMS = {{
{default_params_js}}};
const DEFAULT_PARAM_WORDS = new Uint32Array([{default_param_words_js}]);

export const KERNEL_SPECS = [
{kernel_specs_js}];

export const PIPELINES = {{
{pipelines_js}}};

const COLUMN_SPECS = [
{col_meta_js}];

const COLD_COLUMN_SPECS = [
{cold_meta_js}];

const GPUBufferUsageFlags = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage : {{
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  VERTEX:   0x0020,
  UNIFORM:  0x0040,
  STORAGE:  0x0080,
  QUERY_RESOLVE: 0x0200,
}};

const _f32Conv = new Float32Array(1);
const _u32Conv = new Uint32Array(_f32Conv.buffer);

function packParamWords(paramObj, baseWords = DEFAULT_PARAM_WORDS) {{
  const out = new Uint32Array(PARAM_SPECS.length);
  out.set(baseWords);
  if (!paramObj) return out;
  for (let i = 0; i < PARAM_SPECS.length; i++) {{
    const ps = PARAM_SPECS[i];
    if (Object.prototype.hasOwnProperty.call(paramObj, ps.name) && paramObj[ps.name] !== undefined) {{
      const v = Number(paramObj[ps.name]);
      if (ps.kind === "f32") {{
        _f32Conv[0] = v;
        out[i] = _u32Conv[0];
      }} else {{
        out[i] = v >>> 0;
      }}
    }}
  }}
  return out;
}}

function resolveKernelIdx(nameOrIdx) {{
  if (typeof nameOrIdx === "number" && Number.isInteger(nameOrIdx)) {{
    if (nameOrIdx < 0 || nameOrIdx >= KERNEL_SPECS.length) {{
      throw new RangeError(`Kernel index ${{nameOrIdx}} out of range [0, ${{KERNEL_SPECS.length}})`);
    }}
    return nameOrIdx;
  }}
  const idx = KERNEL_INDEX[nameOrIdx];
  if (idx === undefined) {{
    throw new Error(`Unknown kernel '${{nameOrIdx}}' (available: ${{KERNEL_NAMES.join(", ")}})`);
  }}
  return idx;
}}

const UNIFORM_BIND_BYTES = Math.max(16, Math.ceil((4 + PARAM_SPECS.length) / 4) * 16);

export class {webgpu_class} {{
  constructor(adapter, device, compiledKernels, adapterLabel, hasTimestamps, isSoftwareAdapter) {{
    this.adapter = adapter;
    this.device = device;
    this.compiledKernels = compiledKernels;
    this.pipeline = compiledKernels[0].pipeline;
    this.bindGroupLayout = compiledKernels[0].bindGroupLayout;
    this.finalizePipeline = compiledKernels[0].finalizePipeline;
    this.finalizeLayout = compiledKernels[0].finalizeLayout;
    this.adapterLabel = adapterLabel;
    this.hasTimestamps = hasTimestamps;
    this.isSoftwareAdapter = Boolean(isSoftwareAdapter);
    this._cache = null;
    this._pending = Promise.resolve();
    this.state = createInitialState();
    this._shadowCols = null;
    this._shadowCapacity = 0;
    this.paramWords = new Uint32Array(DEFAULT_PARAM_WORDS);
  }}

  resetState() {{
    this.state = createInitialState();
    return this.state;
  }}

  setParams(paramObj) {{
    this.paramWords = packParamWords(paramObj, this.paramWords);
    if (this._cache) this._cache.lastParamSig = "";
    return this.paramWords;
  }}

  static async create(opts = {{}}) {{
    const gpu = opts.gpu ?? (typeof navigator !== "undefined" ? navigator.gpu : null);
    if (!gpu) {{
      throw new Error("WebGPU (`navigator.gpu`) is not available in this runtime");
    }}
    const adapter = opts.adapter ?? (await gpu.requestAdapter({{
      powerPreference: opts.powerPreference ?? "high-performance",
      forceFallbackAdapter: Boolean(opts.forceFallbackAdapter),
    }}));
    if (!adapter) {{
      throw new Error("WebGPU failed to acquire a GPUAdapter");
    }}

    const canTimestamp = adapter.features && adapter.features.has("timestamp-query");
    const reqLimits = {{}};
    if (adapter.limits && adapter.limits.maxStorageBuffersPerShaderStage > 8) {{
      reqLimits.maxStorageBuffersPerShaderStage = Math.min(32, adapter.limits.maxStorageBuffersPerShaderStage);
    }}
    if (adapter.limits && adapter.limits.maxBufferSize > 268435456) {{
      reqLimits.maxBufferSize = Math.min(1073741824, adapter.limits.maxBufferSize);
    }}
    if (adapter.limits && adapter.limits.maxStorageBufferBindingSize > 134217728) {{
      reqLimits.maxStorageBufferBindingSize = Math.min(536870912, adapter.limits.maxStorageBufferBindingSize);
    }}
    const device = opts.device ?? (await adapter.requestDevice({{
      requiredFeatures: canTimestamp ? ["timestamp-query"] : [],
      requiredLimits: reqLimits,
    }}));

    const info = adapter.info ?? {{}};
    const archLower = String(info.architecture ?? "").toLowerCase();
    const descLower = String(info.description ?? "").toLowerCase();
    const isSoftwareAdapter =
      Boolean(adapter.isFallbackAdapter) ||
      Boolean(info.isFallbackAdapter) ||
      archLower.includes("swiftshader") ||
      descLower.includes("swiftshader") ||
      descLower.includes("llvmpipe");
    const adapterLabel = [info.vendor, info.architecture, info.description, info.device]
      .filter((s) => s && String(s).trim().length > 0)
      .join(" / ") || "WebGPU Adapter";

    const compiledKernels = await Promise.all(KERNEL_SPECS.map(async (ks) => {{
      const shaderModule = device.createShaderModule({{ code: ks.wgsl }});
      if (typeof shaderModule.getCompilationInfo === "function") {{
        const ci = await shaderModule.getCompilationInfo();
        const errs = (ci.messages ?? []).filter((m) => m.type === "error");
        if (errs.length > 0) {{
          throw new Error(`WGSL compilation failed (${{ks.name}}): ` + errs.map((e) => `${{e.lineNum}}:${{e.linePos}} ${{e.message}}`).join("; "));
        }}
      }}
      const entries = [];
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        if (!ks.usedMask[i]) continue;
        entries.push({{
          binding: i,
          visibility: 4,
          buffer: {{ type: ks.mutatedMask[i] ? "storage" : "read-only-storage" }},
        }});
      }}
      if (ks.hasReduce) {{
        entries.push({{
          binding: COLUMN_SPECS.length,
          visibility: 4,
          buffer: {{ type: "storage" }},
        }});
      }}
      entries.push({{
        binding: COLUMN_SPECS.length + 1,
        visibility: 4,
        buffer: {{ type: "uniform", hasDynamicOffset: true, minBindingSize: UNIFORM_BIND_BYTES }},
      }});

      const bindGroupLayout = device.createBindGroupLayout({{ entries }});
      const pipelineLayout = device.createPipelineLayout({{ bindGroupLayouts: [bindGroupLayout] }});
      const pipeline = await device.createComputePipelineAsync({{
        layout: pipelineLayout,
        compute: {{ module: shaderModule, entryPoint: "main" }},
      }});

      let finalizeLayout = null;
      let finalizePipeline = null;
      if (ks.hasReduce) {{
        finalizeLayout = device.createBindGroupLayout({{
          entries: [
            {{ binding: COLUMN_SPECS.length, visibility: 4, buffer: {{ type: "storage" }} }},
            {{ binding: COLUMN_SPECS.length + 1, visibility: 4, buffer: {{ type: "uniform", hasDynamicOffset: true, minBindingSize: UNIFORM_BIND_BYTES }} }},
            {{ binding: COLUMN_SPECS.length + 2, visibility: 4, buffer: {{ type: "storage" }} }},
          ],
        }});
        const finalizePipeLayout = device.createPipelineLayout({{ bindGroupLayouts: [finalizeLayout] }});
        finalizePipeline = await device.createComputePipelineAsync({{
          layout: finalizePipeLayout,
          compute: {{ module: shaderModule, entryPoint: "reduce_finalize" }},
        }});
      }}
      const hasMultiPassScan =
        ks.hasScanOrCompact &&
        ks.wgsl.includes("fn scan_wg_local") &&
        ks.wgsl.includes("fn scan_wg_spine") &&
        ks.wgsl.includes("fn scan_wg_scatter");
      let scanLocalPipeline = null;
      let scanSpinePipeline = null;
      let scanScatterPipeline = null;
      let scanExtraBindings = [];
      if (hasMultiPassScan) {{
        const extraRe = /@group\(0\)\s+@binding\((\d+)\)\s+var<storage,\s*(read_write|read)>/g;
        let m;
        while ((m = extraRe.exec(ks.wgsl)) !== null) {{
          const bIdx = Number(m[1]);
          if (bIdx >= COLUMN_SPECS.length + 3) {{
            scanExtraBindings.push({{ binding: bIdx, type: m[2] === "read" ? "read-only-storage" : "storage" }});
          }}
        }}
        const scanEntries = [...entries];
        for (const eb of scanExtraBindings) {{
          if (!scanEntries.some((e) => e.binding === eb.binding)) {{
            scanEntries.push({{ binding: eb.binding, visibility: 4, buffer: {{ type: eb.type }} }});
          }}
        }}
        const scanBgl = device.createBindGroupLayout({{ entries: scanEntries }});
        const scanPl = device.createPipelineLayout({{ bindGroupLayouts: [scanBgl] }});
        [scanLocalPipeline, scanSpinePipeline, scanScatterPipeline] = await Promise.all([
          device.createComputePipelineAsync({{ layout: scanPl, compute: {{ module: shaderModule, entryPoint: "scan_wg_local" }} }}),
          device.createComputePipelineAsync({{ layout: scanPl, compute: {{ module: shaderModule, entryPoint: "scan_wg_spine" }} }}),
          device.createComputePipelineAsync({{ layout: scanPl, compute: {{ module: shaderModule, entryPoint: "scan_wg_scatter" }} }}),
        ]);
        scanLocalPipeline._ermnLayout = scanBgl;
      }}
      return {{
        spec: ks,
        pipeline,
        bindGroupLayout,
        finalizePipeline,
        finalizeLayout,
        hasMultiPassScan,
        scanLocalPipeline,
        scanSpinePipeline,
        scanScatterPipeline,
        scanExtraBindings,
      }};
    }}));

    return new {webgpu_class}(
      adapter,
      device,
      compiledKernels,
      adapterLabel,
      Boolean(canTimestamp),
      isSoftwareAdapter
    );
  }}

  destroy() {{
    if (this._cache) {{
      for (const b of this._cache.allBuffers) b.destroy();
      if (this._cache.querySet) this._cache.querySet.destroy();
      this._cache = null;
    }}
  }}

  _ensureCache(capacity, maxSlots = 1) {{
    const slotsNeeded = Math.max(maxSlots, KERNEL_SPECS.length, 1);
    if (
      this._cache &&
      this._cache.capacity === capacity &&
      this._cache.maxSlots >= slotsNeeded
    ) {{
      return this._cache;
    }}
    this.destroy();

    const dev = this.device;
    const colBytes = capacity * 4;
    let maxOutWordsPerSlot = 1;
    let maxFinalOutWordsPerSlot = 1;
    let maxTileSteps = 1;
    const kernelNumWgs = [];
    for (let k = 0; k < KERNEL_SPECS.length; k++) {{
      const ks = KERNEL_SPECS[k];
      const nw = ks.singleWorkgroup ? 1 : Math.ceil(capacity / ks.workgroupSize);
      kernelNumWgs.push(nw);
      maxOutWordsPerSlot = Math.max(maxOutWordsPerSlot, ks.tileSteps * ks.numReduces * nw);
      maxFinalOutWordsPerSlot = Math.max(maxFinalOutWordsPerSlot, ks.tileSteps * ks.numReduces);
      maxTileSteps = Math.max(maxTileSteps, ks.tileSteps);
    }}
    const outBytesTotal = slotsNeeded * maxOutWordsPerSlot * 4;
    const paramStride = Math.max(256, Math.ceil(UNIFORM_BIND_BYTES / 256) * 256);
    const paramBytesTotal = slotsNeeded * paramStride;

    const allBuffers = [];
    const devColBufs = [];
    const stgColBufs = [];

    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      const mutated = COLUMN_SPECS[i].mutated;
      const usage = GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.VERTEX | GPUBufferUsageFlags.COPY_DST |
        (mutated ? GPUBufferUsageFlags.COPY_SRC : 0);
      const db = dev.createBuffer({{ size: colBytes, usage }});
      devColBufs.push(db);
      allBuffers.push(db);

      stgColBufs.push(null);
    }}

    const finalOutBytesTotal = slotsNeeded * maxFinalOutWordsPerSlot * 4;
    const devOutBuf = dev.createBuffer({{
      size: Math.max(4, outBytesTotal),
      usage: GPUBufferUsageFlags.STORAGE,
    }});
    const devFinalOutBuf = dev.createBuffer({{
      size: Math.max(4, finalOutBytesTotal),
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.VERTEX | GPUBufferUsageFlags.COPY_SRC,
    }});
    const stgOutBuf = dev.createBuffer({{
      size: Math.max(4, finalOutBytesTotal),
      usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
    }});
    const paramBuf = dev.createBuffer({{
      size: Math.max(256, paramBytesTotal),
      usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST,
    }});
    allBuffers.push(devOutBuf, devFinalOutBuf, stgOutBuf, paramBuf);

    let querySet = null;
    let queryResolveBuf = null;
    let queryReadBuf = null;
    if (this.hasTimestamps) {{
      querySet = dev.createQuerySet({{ type: "timestamp", count: 2 }});
      queryResolveBuf = dev.createBuffer({{
        size: 16,
        usage: GPUBufferUsageFlags.QUERY_RESOLVE | GPUBufferUsageFlags.COPY_SRC,
      }});
      queryReadBuf = dev.createBuffer({{
        size: 16,
        usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
      }});
      allBuffers.push(queryResolveBuf, queryReadBuf);
    }}

    const kernelBindGroups = [];
    const kernelFinalizeBindGroups = [];
    const kernelScanBindGroups = [];
    const scanSpineBytes = Math.max(64, Math.ceil(capacity / 64) * 4 * 16);
    for (let k = 0; k < this.compiledKernels.length; k++) {{
      const ck = this.compiledKernels[k];
      const ks = ck.spec;
      const bgEntries = [];
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        if (!ks.usedMask[i]) continue;
        bgEntries.push({{ binding: i, resource: {{ buffer: devColBufs[i] }} }});
      }}
      if (ks.hasReduce) {{
        bgEntries.push({{ binding: COLUMN_SPECS.length, resource: {{ buffer: devOutBuf }} }});
      }}
      bgEntries.push({{
        binding: COLUMN_SPECS.length + 1,
        resource: {{ buffer: paramBuf, offset: 0, size: UNIFORM_BIND_BYTES }},
      }});
      kernelBindGroups.push(dev.createBindGroup({{ layout: ck.bindGroupLayout, entries: bgEntries }}));
      if (ck.hasMultiPassScan && ck.scanLocalPipeline) {{
        const scanEntries = [...bgEntries];
        for (const eb of ck.scanExtraBindings) {{
          const extraBuf = dev.createBuffer({{ size: scanSpineBytes, usage: GPUBufferUsageFlags.STORAGE }});
          allBuffers.push(extraBuf);
          scanEntries.push({{ binding: eb.binding, resource: {{ buffer: extraBuf }} }});
        }}
        kernelScanBindGroups.push(dev.createBindGroup({{ layout: ck.scanLocalPipeline._ermnLayout, entries: scanEntries }}));
      }} else {{
        kernelScanBindGroups.push(null);
      }}
      kernelFinalizeBindGroups.push(
        ck.finalizeLayout
          ? dev.createBindGroup({{
              layout: ck.finalizeLayout,
              entries: [
                {{ binding: COLUMN_SPECS.length, resource: {{ buffer: devOutBuf }} }},
                {{ binding: COLUMN_SPECS.length + 1, resource: {{ buffer: paramBuf, offset: 0, size: UNIFORM_BIND_BYTES }} }},
                {{ binding: COLUMN_SPECS.length + 2, resource: {{ buffer: devFinalOutBuf }} }},
              ],
            }})
          : null
      );
    }}

    const columnMap = {{}};
    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      columnMap[COLUMN_SPECS[i].name] = devColBufs[i];
    }}

    this._cache = {{
      capacity,
      numWgs: kernelNumWgs[0],
      kernelNumWgs,
      maxSlots: slotsNeeded,
      maxTiles: slotsNeeded,
      lastParamSig: "",
      outWordsPerTile: maxOutWordsPerSlot,
      paramStride,
      columnMap,
      devColBufs,
      stgColBufs,
      devOutBuf,
      devFinalOutBuf,
      stgOutBuf,
      paramBuf,
      bindGroup: kernelBindGroups[0],
      finalizeBindGroup: kernelFinalizeBindGroups[0],
      kernelBindGroups,
      kernelFinalizeBindGroups,
      kernelScanBindGroups,
      querySet,
      queryResolveBuf,
      queryReadBuf,
      paramScratch: new Uint32Array((slotsNeeded * paramStride) / 4),
      allBuffers,
    }};
    return this._cache;
  }}

  _ensureStagingCol(c, ci) {{
    if (!COLUMN_SPECS[ci].mutated) return null;
    if (!c.stgColBufs[ci]) {{
      const sb = this.device.createBuffer({{
        size: c.capacity * 4,
        usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
      }});
      c.stgColBufs[ci] = sb;
      c.allBuffers.push(sb);
    }}
    return c.stgColBufs[ci];
  }}

  getVramHandles(capacity, numTiles = 1) {{
    if (!Number.isInteger(capacity) || capacity <= 0) {{
      throw new RangeError(`capacity (${{capacity}}) must be a positive integer`);
    }}
    const c = this._ensureCache(capacity, numTiles);
    return {{
      capacity,
      numWgs: c.numWgs,
      tileSteps: TILE_STEPS,
      totalSteps: numTiles * TILE_STEPS,
      columns: c.columnMap,
      columnList: c.devColBufs,
      partialOutBuffer: c.devOutBuf,
      finalOutBuffer: c.devFinalOutBuf,
    }};
  }}

  uploadColumns(params) {{
    const numTiles = params.numTiles ?? 1;
    let capacity = params.capacity ?? 0;
    if (!capacity) {{
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        const arr = params[COLUMN_SPECS[i].name];
        if (arr && typeof arr.length === "number" && arr.length > 0) {{
          capacity = arr.length;
          break;
        }}
      }}
    }}
    if (!Number.isInteger(capacity) || capacity <= 0) {{
      throw new TypeError("uploadColumns requires positive capacity or at least one TypedArray column");
    }}
    const c = this._ensureCache(capacity, numTiles);
    if (!this._shadowCols || this._shadowCapacity !== capacity) {{
      this._shadowCols = {{}};
      this._shadowCapacity = capacity;
    }}
    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      const spec = COLUMN_SPECS[i];
      const arr = params[spec.name];
      if (arr === undefined || arr === null) continue;
      if (!(arr instanceof spec.ctor) || arr.length !== capacity) {{
        throw new TypeError(`Column '${{spec.name}}' must be ${{spec.typeName}} of length ${{capacity}}`);
      }}
      this._shadowCols[spec.name] = arr;
      this.device.queue.writeBuffer(c.devColBufs[i], 0, arr.buffer, arr.byteOffset, capacity * 4);
    }}
    for (let i = 0; i < COLD_COLUMN_SPECS.length; i++) {{
      const spec = COLD_COLUMN_SPECS[i];
      const arr = params[spec.name];
      if (arr === undefined || arr === null) continue;
      if (!(arr instanceof spec.ctor) || arr.length !== capacity) {{
        throw new TypeError(`Cold column '${{spec.name}}' must be ${{spec.typeName}} of length ${{capacity}}`);
      }}
      this._shadowCols[spec.name] = arr;
    }}
    return this.getVramHandles(capacity, numTiles);
  }}

  applyAction(actionName, params = {{}}, hostColumns = null) {{
    const cols = hostColumns ?? this._shadowCols;
    const cap = this._cache ? this._cache.capacity : (cols && cols[COLUMN_SPECS[0].name] ? cols[COLUMN_SPECS[0].name].length : 0);
    if (!cols || !cap) {{
      throw new Error("Call uploadColumns() or pass hostColumns before applyAction()");
    }}
    const c = this._cache;
    return applyDiscreteAction(this.state, cols, cap, actionName, params, (colName, rowIdx) => {{
      if (c && c.columnMap[colName]) {{
        const arr = cols[colName];
        this.device.queue.writeBuffer(c.columnMap[colName], rowIdx * 4, arr.buffer, arr.byteOffset + rowIdx * 4, 4);
      }}
    }});
  }}

  encodeComputePass(encoder, opts = {{}}) {{
    const kIdx = opts.kernel !== undefined ? resolveKernelIdx(opts.kernel) : 0;
    const ck = this.compiledKernels[kIdx];
    const ks = ck.spec;
    const numTiles = opts.numTiles ?? 1;
    const capacity = opts.capacity ?? (this._cache ? this._cache.capacity : 0);
    if (!Number.isInteger(capacity) || capacity <= 0) {{
      throw new TypeError("encodeComputePass requires positive capacity");
    }}
    const c = this._ensureCache(capacity, numTiles);
    const pWords = opts.params ? packParamWords(opts.params, this.paramWords) : this.paramWords;
    const numWgs = c.kernelNumWgs[kIdx];
    const sig = `${{kIdx}}:${{numTiles}}:${{pWords.join(",")}}`;
    if (c.lastParamSig !== sig) {{
      c.paramScratch.fill(0, 0, (numTiles * c.paramStride) >> 2);
      for (let t = 0; t < numTiles; t++) {{
        const base = (t * c.paramStride) >> 2;
        c.paramScratch[base + 0] = capacity >>> 0;
        c.paramScratch[base + 1] = numWgs >>> 0;
        c.paramScratch[base + 2] = (t * ks.tileSteps * numWgs) >>> 0;
        c.paramScratch[base + 3] = 0;
        for (let p = 0; p < pWords.length; p++) {{
          c.paramScratch[base + 4 + p] = pWords[p];
        }}
      }}
      this.device.queue.writeBuffer(c.paramBuf, 0, c.paramScratch.buffer, 0, numTiles * c.paramStride);
      c.lastParamSig = sig;
    }}
    const totalSteps = numTiles * ks.tileSteps;
    const scanNumWgs = Math.ceil(capacity / ks.workgroupSize);
    const useMultiPassScan = ck.hasMultiPassScan && capacity > ks.workgroupSize * 2 && scanNumWgs > 1 && c.kernelScanBindGroups[kIdx];
    const pass = encoder.beginComputePass(opts.timestampWrites ? {{ timestampWrites: opts.timestampWrites }} : undefined);
    if (useMultiPassScan) {{
      const sbg = c.kernelScanBindGroups[kIdx];
      for (let t = 0; t < numTiles; t++) {{
        const dyn = [t * c.paramStride];
        pass.setPipeline(ck.scanLocalPipeline);
        pass.setBindGroup(0, sbg, dyn);
        pass.dispatchWorkgroups(scanNumWgs <= 32768 ? scanNumWgs : 32768, scanNumWgs <= 32768 ? 1 : Math.ceil(scanNumWgs / 32768));
        pass.setPipeline(ck.scanSpinePipeline);
        pass.setBindGroup(0, sbg, dyn);
        pass.dispatchWorkgroups(1);
        pass.setPipeline(ck.scanScatterPipeline);
        pass.setBindGroup(0, sbg, dyn);
        pass.dispatchWorkgroups(scanNumWgs <= 32768 ? scanNumWgs : 32768, scanNumWgs <= 32768 ? 1 : Math.ceil(scanNumWgs / 32768));
      }}
    }} else {{
      pass.setPipeline(ck.pipeline);
      for (let t = 0; t < numTiles; t++) {{
        pass.setBindGroup(0, c.kernelBindGroups[kIdx], [t * c.paramStride]);
        pass.dispatchWorkgroups(numWgs <= 32768 ? numWgs : 32768, numWgs <= 32768 ? 1 : Math.ceil(numWgs / 32768));
      }}
    }}
    if (ck.finalizePipeline && c.kernelFinalizeBindGroups[kIdx]) {{
      pass.setPipeline(ck.finalizePipeline);
      pass.setBindGroup(0, c.kernelFinalizeBindGroups[kIdx], [0]);
      pass.dispatchWorkgroups(totalSteps * ks.numReduces);
    }}
    pass.end();
    return {{
      capacity,
      numWgs,
      totalSteps,
      columns: c.columnMap,
      finalOutBuffer: c.devFinalOutBuf,
    }};
  }}

  /**
   * Executes a multi-kernel pipeline (`kernelList`) entirely inside GPU VRAM in ONE command submission,
   * uploading only provided input columns and reading back only `opts.readbackColumns` (plus any reduction scalar).
   */
  runPipeline(kernelList, opts = {{}}) {{
    const run = () => this._runPipelineSerial(kernelList, opts);
    const p = this._pending.then(run, run);
    this._pending = p.catch(() => {{}});
    return p;
  }}

  async _runPipelineSerial(kernelList, opts = {{}}) {{
    const kIndices = kernelList.map(resolveKernelIdx);
    if (kIndices.length === 0) {{
      return {{ out: new Float32Array(0), columns: {{}}, stats: {{ executedBackend: "webgpu" }} }};
    }}
    let capacity = opts.capacity ?? 0;
    if (!capacity) {{
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        const arr = opts[COLUMN_SPECS[i].name] ?? (opts.inputs && opts.inputs[COLUMN_SPECS[i].name]);
        if (arr && typeof arr.length === "number" && arr.length > 0) {{
          capacity = arr.length;
          break;
        }}
      }}
    }}
    if (!Number.isInteger(capacity) || capacity <= 0) {{
      throw new TypeError("runPipeline requires positive capacity or at least one TypedArray column");
    }}

    const c = this._ensureCache(capacity, kIndices.length);
    const dev = this.device;

    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      const spec = COLUMN_SPECS[i];
      const arr = opts[spec.name] ?? (opts.inputs && opts.inputs[spec.name]);
      if (!arr) continue;
      if (!(arr instanceof spec.ctor) || arr.length !== capacity) {{
        throw new TypeError(`Column '${{spec.name}}' must be ${{spec.typeName}} of length ${{capacity}}`);
      }}
      dev.queue.writeBuffer(c.devColBufs[i], 0, arr.buffer, arr.byteOffset, capacity * 4);
    }}

    const pWords = opts.params ? packParamWords(opts.params, this.paramWords) : this.paramWords;
    c.paramScratch.fill(0, 0, (kIndices.length * c.paramStride) >> 2);
    let reduceSlots = 0;
    const stageReduceSlot = [];
    const stageReduceCount = [];
    for (let s = 0; s < kIndices.length; s++) {{
      const kIdx = kIndices[s];
      const ks = KERNEL_SPECS[kIdx];
      const numWgs = c.kernelNumWgs[kIdx];
      const base = (s * c.paramStride) >> 2;
      const rCnt = ks.hasReduce ? ks.tileSteps * ks.numReduces : 0;
      const rSlot = reduceSlots;
      reduceSlots += rCnt;
      stageReduceSlot.push(rSlot);
      stageReduceCount.push(rCnt);
      c.paramScratch[base + 0] = capacity >>> 0;
      c.paramScratch[base + 1] = numWgs >>> 0;
      c.paramScratch[base + 2] = (rSlot * c.outWordsPerTile) >>> 0;
      c.paramScratch[base + 3] = 0;
      for (let p = 0; p < pWords.length; p++) {{
        c.paramScratch[base + 4 + p] = pWords[p];
      }}
    }}
    dev.queue.writeBuffer(c.paramBuf, 0, c.paramScratch.buffer, 0, kIndices.length * c.paramStride);
    c.lastParamSig = "";

    const readbackNames = opts.readbackColumns ?? [];
    const readbackIndices = [];
    for (const rName of readbackNames) {{
      const ci = COLUMN_SPECS.findIndex((cs) => cs.name === rName);
      if (ci < 0 || !COLUMN_SPECS[ci].mutated || !this._ensureStagingCol(c, ci)) {{
        throw new Error(`Column '${{rName}}' is not a mutated readable column`);
      }}
      readbackIndices.push(ci);
    }}

    const colBytes = capacity * 4;
    const t0 = performance.now();
    const encoder = dev.createCommandEncoder();

    for (let s = 0; s < kIndices.length; s++) {{
      const kIdx = kIndices[s];
      const ck = this.compiledKernels[kIdx];
      const numWgs = c.kernelNumWgs[kIdx];
      const dynOff = s * c.paramStride;
      let tsWrites = undefined;
      if (c.querySet && kIndices.length === 1) {{
        tsWrites = {{ querySet: c.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }};
      }} else if (c.querySet && s === 0) {{
        tsWrites = {{ querySet: c.querySet, beginningOfPassWriteIndex: 0 }};
      }} else if (c.querySet && s + 1 === kIndices.length && !ck.finalizePipeline) {{
        tsWrites = {{ querySet: c.querySet, endOfPassWriteIndex: 1 }};
      }}
      const pass = encoder.beginComputePass(tsWrites ? {{ timestampWrites: tsWrites }} : undefined);
      const ks = ck.spec;
      const scanNumWgs = Math.ceil(capacity / ks.workgroupSize);
      const useMultiPassScan = ck.hasMultiPassScan && capacity > ks.workgroupSize * 2 && scanNumWgs > 1 && c.kernelScanBindGroups[kIdx];
      if (useMultiPassScan) {{
        const sbg = c.kernelScanBindGroups[kIdx];
        pass.setPipeline(ck.scanLocalPipeline);
        pass.setBindGroup(0, sbg, [dynOff]);
        pass.dispatchWorkgroups(scanNumWgs <= 32768 ? scanNumWgs : 32768, scanNumWgs <= 32768 ? 1 : Math.ceil(scanNumWgs / 32768));
        pass.setPipeline(ck.scanSpinePipeline);
        pass.setBindGroup(0, sbg, [dynOff]);
        pass.dispatchWorkgroups(1);
        pass.setPipeline(ck.scanScatterPipeline);
        pass.setBindGroup(0, sbg, [dynOff]);
        pass.dispatchWorkgroups(scanNumWgs <= 32768 ? scanNumWgs : 32768, scanNumWgs <= 32768 ? 1 : Math.ceil(scanNumWgs / 32768));
      }} else {{
        pass.setPipeline(ck.pipeline);
        pass.setBindGroup(0, c.kernelBindGroups[kIdx], [dynOff]);
        pass.dispatchWorkgroups(numWgs <= 32768 ? numWgs : 32768, numWgs <= 32768 ? 1 : Math.ceil(numWgs / 32768));
      }}
      if (ck.finalizePipeline && c.kernelFinalizeBindGroups[kIdx]) {{
        pass.setPipeline(ck.finalizePipeline);
        pass.setBindGroup(0, c.kernelFinalizeBindGroups[kIdx], [dynOff]);
        pass.dispatchWorkgroups(ks.tileSteps * ks.numReduces);
      }}
      pass.end();
      if (ks.hasReduce) {{
        const rSlot = stageReduceSlot[s];
        const rCnt = stageReduceCount[s];
        encoder.copyBufferToBuffer(c.devFinalOutBuf, 0, c.stgOutBuf, rSlot * 4, rCnt * 4);
      }}
    }}

    for (const ci of readbackIndices) {{
      encoder.copyBufferToBuffer(c.devColBufs[ci], 0, c.stgColBufs[ci], 0, colBytes);
    }}
    if (c.querySet && kIndices.length > 1) {{
      // If last stage had finalizePipeline inside the same pass, endOfPassWriteIndex wasn't set above:
      // only resolve when both timestamps were written.
    }}
    const wroteBothTs = c.querySet && (kIndices.length === 1 || !this.compiledKernels[kIndices[kIndices.length - 1]].finalizePipeline);
    if (wroteBothTs) {{
      encoder.resolveQuerySet(c.querySet, 0, 2, c.queryResolveBuf, 0);
      encoder.copyBufferToBuffer(c.queryResolveBuf, 0, c.queryReadBuf, 0, 16);
    }}

    dev.queue.submit([encoder.finish()]);

    const mapJobs = [];
    if (reduceSlots > 0) mapJobs.push(c.stgOutBuf.mapAsync(1));
    for (const ci of readbackIndices) mapJobs.push(c.stgColBufs[ci].mapAsync(1));
    if (wroteBothTs) mapJobs.push(c.queryReadBuf.mapAsync(1));
    if (mapJobs.length > 0) {{
      await Promise.all(mapJobs);
    }} else if (typeof dev.queue.onSubmittedWorkDone === "function") {{
      await dev.queue.onSubmittedWorkDone();
    }}

    const wallTimeUs = (performance.now() - t0) * 1000.0;
    const out = new Float32Array(reduceSlots);
    if (reduceSlots > 0) {{
      const raw = new Float32Array(c.stgOutBuf.getMappedRange(0, reduceSlots * 4));
      out.set(raw);
      c.stgOutBuf.unmap();
    }}

    const columns = {{}};
    for (const ci of readbackIndices) {{
      const sb = c.stgColBufs[ci];
      const spec = COLUMN_SPECS[ci];
      const mapped = new spec.ctor(sb.getMappedRange(0, colBytes));
      const dst = (opts.outputs && opts.outputs[spec.name]) ?? opts[spec.name] ?? new spec.ctor(capacity);
      dst.set(mapped);
      sb.unmap();
      columns[spec.name] = dst;
    }}

    let gpuTimeUs = null;
    if (wroteBothTs) {{
      const q64 = new BigUint64Array(c.queryReadBuf.getMappedRange(0, 16));
      if (q64[1] >= q64[0]) {{
        gpuTimeUs = Number(q64[1] - q64[0]) / 1000.0;
      }}
      c.queryReadBuf.unmap();
    }}

    return {{
      out,
      columns,
      stats: {{
        executedBackend: "webgpu",
        adapterLabel: this.adapterLabel,
        wallTimeUs,
        gpuTimeUs,
      }},
    }};
  }}

  dispatch(params) {{
    const run = () => this._dispatchSerial(params);
    const p = this._pending.then(run, run);
    this._pending = p.catch(() => {{}});
    return p;
  }}

  async _dispatchSerial(params) {{
    const kIdx = params.kernel !== undefined ? resolveKernelIdx(params.kernel) : 0;
    const ks = KERNEL_SPECS[kIdx];
    const numTiles = params.numTiles ?? 1;
    const vramResident = Boolean(params.vramResident);
    const uploadColumns = params.uploadColumns ?? !vramResident;
    const syncColumns = params.syncColumns ?? !vramResident;
    const first = params[COLUMN_SPECS[0].name];
    const capacity = params.capacity ?? (first ? first.length : 0);
    if (!Number.isInteger(capacity) || capacity <= 0) {{
      throw new TypeError(`Missing positive capacity or TypedArray for '${{COLUMN_SPECS[0].name}}'`);
    }}
    const wasCached = this._cache !== null && this._cache.capacity === capacity;
    const c = this._ensureCache(capacity, numTiles);
    const dev = this.device;

    if (uploadColumns || !wasCached) {{
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        const spec = COLUMN_SPECS[i];
        const arr = params[spec.name];
        if (!(arr instanceof spec.ctor) || arr.length !== capacity) {{
          throw new TypeError(`Column '${{spec.name}}' must be ${{spec.typeName}} of length ${{capacity}}`);
        }}
        dev.queue.writeBuffer(c.devColBufs[i], 0, arr.buffer, arr.byteOffset, capacity * 4);
      }}
    }}

    const totalSteps = numTiles * ks.tileSteps;
    const finalOutElems = totalSteps * ks.numReduces;
    const finalOutBytes = finalOutElems * 4;
    const colBytes = capacity * 4;
    const t0 = performance.now();

    const encoder = dev.createCommandEncoder();
    const tsWrites = c.querySet
      ? {{ querySet: c.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }}
      : undefined;
    this.encodeComputePass(encoder, {{ kernel: kIdx, params: params.params, capacity, numTiles, timestampWrites: tsWrites }});

    if (ks.hasReduce) {{
      encoder.copyBufferToBuffer(c.devFinalOutBuf, 0, c.stgOutBuf, 0, finalOutBytes);
    }}
    if (syncColumns) {{
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        if (ks.mutatedMask[i] && this._ensureStagingCol(c, i)) {{
          encoder.copyBufferToBuffer(c.devColBufs[i], 0, c.stgColBufs[i], 0, colBytes);
        }}
      }}
    }}
    if (c.querySet) {{
      encoder.resolveQuerySet(c.querySet, 0, 2, c.queryResolveBuf, 0);
      encoder.copyBufferToBuffer(c.queryResolveBuf, 0, c.queryReadBuf, 0, 16);
    }}

    dev.queue.submit([encoder.finish()]);

    const mapJobs = [];
    if (ks.hasReduce) mapJobs.push(c.stgOutBuf.mapAsync(1));
    if (syncColumns) {{
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        if (ks.mutatedMask[i] && c.stgColBufs[i]) {{
          mapJobs.push(c.stgColBufs[i].mapAsync(1));
        }}
      }}
    }}
    if (c.queryReadBuf) mapJobs.push(c.queryReadBuf.mapAsync(1));
    if (mapJobs.length > 0) await Promise.all(mapJobs);

    const wallTimeUs = (performance.now() - t0) * 1000.0;
    const out = new Float32Array(finalOutElems);

    if (ks.hasReduce) {{
      const raw = new Float32Array(c.stgOutBuf.getMappedRange(0, finalOutBytes));
      out.set(raw);
      c.stgOutBuf.unmap();
    }}

    if (syncColumns) {{
      for (let i = 0; i < COLUMN_SPECS.length; i++) {{
        if (ks.mutatedMask[i] && c.stgColBufs[i]) {{
          const sb = c.stgColBufs[i];
          const mapped = new COLUMN_SPECS[i].ctor(sb.getMappedRange(0, colBytes));
          params[COLUMN_SPECS[i].name].set(mapped);
          sb.unmap();
        }}
      }}
    }}

    let gpuTimeUs = null;
    if (c.queryReadBuf) {{
      const q64 = new BigUint64Array(c.queryReadBuf.getMappedRange(0, 16));
      if (q64[1] >= q64[0]) {{
        gpuTimeUs = Number(q64[1] - q64[0]) / 1000.0;
      }}
      c.queryReadBuf.unmap();
    }}

    const refUs = gpuTimeUs !== null && gpuTimeUs > 0 ? gpuTimeUs : wallTimeUs;
    return {{
      out,
      stats: {{
        executedBackend: "webgpu",
        adapterLabel: this.adapterLabel,
        wallTimeUs,
        gpuTimeUs,
        effectiveNsPerStep: (refUs * 1000.0) / totalSteps,
      }},
    }};
  }}
{pipeline_methods_js}}}

export class {auto_class} {{
  constructor(wasm, webgpu) {{
    this.wasm = wasm;
    this.webgpu = webgpu;
    this._fallbackState = createInitialState();
  }}

  get state() {{
    return this.webgpu ? this.webgpu.state : this._fallbackState;
  }}

  resetState() {{
    if (this.webgpu) return this.webgpu.resetState();
    this._fallbackState = createInitialState();
    return this._fallbackState;
  }}

  applyAction(actionName, params = {{}}, hostColumns = null) {{
    if (this.webgpu) {{
      return this.webgpu.applyAction(actionName, params, hostColumns);
    }}
    if (!hostColumns) {{
      throw new Error("hostColumns is required when WebGPU is unavailable");
    }}
    const cap = hostColumns[COLUMN_SPECS[0].name].length;
    return applyDiscreteAction(this._fallbackState, hostColumns, cap, actionName, params);
  }}

  static async create(opts = {{}}) {{
    const wasm = await {wasm_class}.create(opts.wasmBytes ?? null);
    let webgpu = null;
    try {{
      webgpu = await {webgpu_class}.create(opts);
    }} catch (_) {{
      webgpu = null;
    }}
    return new {auto_class}(wasm, webgpu);
  }}

  get gpuReady() {{
    return this.webgpu !== null;
  }}

  get adapterLabel() {{
    return this.webgpu ? this.webgpu.adapterLabel : "Wasm SIMD128 Only";
  }}

  destroy() {{
    if (this.webgpu) this.webgpu.destroy();
  }}

  async dispatch(params) {{
    const backend = params.backend ?? "auto";
    const numTiles = params.numTiles ?? 1;
    const first = params[COLUMN_SPECS[0].name];
    const capacity = params.capacity ?? (first ? first.length : 0);

    const useGpu =
      this.webgpu !== null &&
      (backend === "webgpu" ||
        (backend === "auto" &&
          !this.webgpu.isSoftwareAdapter &&
          capacity * numTiles >= BROWSER_WEBGPU_BREAK_EVEN_WORK));

    if (useGpu) {{
      return this.webgpu.dispatch(params);
    }}

    const t0 = performance.now();
    const outView = this.wasm.dispatch(params);
    const wallTimeUs = (performance.now() - t0) * 1000.0;
    const out = new Float32Array(outView);
    return {{
      out,
      stats: {{
        executedBackend: "wasm_simd128",
        adapterLabel: "WebAssembly SIMD128",
        wallTimeUs,
        gpuTimeUs: null,
        effectiveNsPerStep: (wallTimeUs * 1000.0) / (numTiles * TILE_STEPS),
      }},
    }};
  }}
{auto_pipeline_methods_js}}}
{pipeline_exports_js}
export const WebGpuBundle = {webgpu_class};
export const BrowserAutoBundle = {auto_class};
"#
    )
}

fn generate_wasm_esm_loader(
    stem: &str,
    cpu_plans: &[CompiledKernelPlan],
    hot_columns: &[erminea_ir::HotColPlan],
    tile_steps: usize,
    simd_lanes: usize,
    spec: &SpecModule,
    table: &TableSpec,
) -> String {
    let js_actions_src = emit_js_state_and_actions(spec, table);
    let class_name = format!("{}Wasm", to_pascal_case(stem));
    let kernel_name = &cpu_plans[0].kernel_name;

    let mut col_meta_js = String::new();
    for col in hot_columns {
        let ctor = js_typed_array_name(col.ty);
        col_meta_js.push_str(&format!(
            "  {{ name: {:?}, ctor: {ctor}, typeName: {:?}, mutated: {} }},\n",
            col.name,
            ctor,
            if col.mutated { "true" } else { "false" }
        ));
    }
    let mut cold_meta_js = String::new();
    for col in &table.columns {
        if col.ty.is_hot_kernel_scalar() && !hot_columns.iter().any(|h| h.name == col.name) {
            let ctor = js_typed_array_name(col.ty);
            cold_meta_js.push_str(&format!(
                "  {{ name: {:?}, ctor: {ctor}, typeName: {:?} }},\n",
                col.name, ctor
            ));
        }
    }

    let mut kernel_names_js = Vec::with_capacity(cpu_plans.len());
    let mut kernel_num_reduces_js = Vec::with_capacity(cpu_plans.len());
    let mut kernel_index_js = String::new();
    let mut max_num_reduces = 1usize;
    for (ki, cp) in cpu_plans.iter().enumerate() {
        let nr = spec.kernels[ki].num_reduces().max(1);
        max_num_reduces = max_num_reduces.max(nr);
        kernel_names_js.push(format!("{:?}", cp.kernel_name));
        kernel_num_reduces_js.push(nr.to_string());
        let _ = writeln!(kernel_index_js, "  {:?}: {ki},", cp.kernel_name);
    }
    let kernel_names_str = kernel_names_js.join(", ");
    let kernel_num_reduces_str = kernel_num_reduces_js.join(", ");
    let mut pipelines_js = String::new();
    let mut pipeline_exports_js = String::new();
    for pipe in &spec.pipelines {
        let steps_arr = pipe
            .steps
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(pipelines_js, "  {:?}: [{steps_arr}],", pipe.name);
        let _ = writeln!(
            pipeline_exports_js,
            "export function erminea_{stem}_pipeline_{}(arena, paramObj = null) {{\n  return arena.runPipeline(PIPELINES[{:?}], paramObj);\n}}",
            pipe.name, pipe.name
        );
    }
    let (param_specs_js, default_params_js, default_param_words_js) = emit_js_param_metadata(table);

    let call_off_args: Vec<String> = (0..hot_columns.len())
        .map(|i| format!("colOffsets[{i}]"))
        .collect();
    let call_off_str = call_off_args.join(", ");

    format!(
        r#"// Auto-generated by `erminea emit-bundle` for spec `{stem}` (primary kernel `{kernel_name}`).
// Zero-dependency ES Module running identically in Browsers (Main/Worker/AudioWorklet), Node.js, Bun, and Deno.

export const SPEC_NAME = {stem:?};
export const KERNEL_NAME = {kernel_name:?};
export const KERNEL_NAMES = [{kernel_names_str}];
export const KERNEL_NUM_REDUCES = [{kernel_num_reduces_str}];
export const MAX_NUM_REDUCES = {max_num_reduces};
export const KERNEL_INDEX = {{
{kernel_index_js}}};
export const PIPELINES = {{
{pipelines_js}}};
export const TILE_STEPS = {tile_steps};
export const SIMD_LANES = {simd_lanes};

export const PARAM_SPECS = [
{param_specs_js}];
export const DEFAULT_PARAMS = {{
{default_params_js}}};
const DEFAULT_PARAM_WORDS = new Uint32Array([{default_param_words_js}]);

const COLUMN_SPECS = [
{col_meta_js}];

const COLD_COLUMN_SPECS = [
{cold_meta_js}];

const _f32Conv = new Float32Array(1);
const _u32Conv = new Uint32Array(_f32Conv.buffer);

function resolveKernelIdx(nameOrIdx) {{
  if (typeof nameOrIdx === "number" && Number.isInteger(nameOrIdx)) {{
    if (nameOrIdx < 0 || nameOrIdx >= KERNEL_NAMES.length) {{
      throw new RangeError(`Kernel index ${{nameOrIdx}} out of range [0, ${{KERNEL_NAMES.length}})`);
    }}
    return nameOrIdx;
  }}
  const idx = KERNEL_INDEX[nameOrIdx];
  if (idx === undefined) {{
    throw new Error(`Unknown kernel '${{nameOrIdx}}' (available: ${{KERNEL_NAMES.join(", ")}})`);
  }}
  return idx;
}}

async function loadDefaultWasmBytes() {{
  const wasmUrl = new URL("./{stem}_simd128.wasm", import.meta.url);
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

function align64(x) {{
  return (x + 63) & ~63;
}}

export class {class_name} {{
  constructor(instance) {{
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this.heapBase = instance.exports.erminea_wasm_heap_base() >>> 0;
    this._cachedArena = null;
  }}

  static async create(wasmBytesOrBuffer = null) {{
    const bytes = wasmBytesOrBuffer ?? (await loadDefaultWasmBytes());
    const result = await WebAssembly.instantiate(bytes, {{}});
    const inst = result.instance ?? result;
    return new {class_name}(inst);
  }}

  /**
   * Allocates (or reuses) 64-byte-aligned zero-copy TypedArray views directly inside
   * WebAssembly linear memory so JS / Workers / WebAudio / Canvas share memory with 0 copies.
   */
  allocViews(capacity, numTiles = 1) {{
    if (!Number.isInteger(capacity) || capacity <= 0) {{
      throw new RangeError(`capacity (${{capacity}}) must be a positive integer`);
    }}
    if (!Number.isInteger(numTiles) || numTiles < 1) {{
      throw new RangeError(`numTiles (${{numTiles}}) must be >= 1`);
    }}

    if (
      this._cachedArena &&
      this._cachedArena.capacity === capacity &&
      this._cachedArena.numTiles === numTiles &&
      this._cachedArena.buffer === this.memory.buffer
    ) {{
      return this._cachedArena;
    }}

    let cursor = align64(this.heapBase);
    const colOffsets = [];
    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      colOffsets.push(cursor);
      cursor = align64(cursor + capacity * 4);
    }}
    const coldOffsets = [];
    for (let i = 0; i < COLD_COLUMN_SPECS.length; i++) {{
      coldOffsets.push(cursor);
      cursor = align64(cursor + capacity * 4);
    }}
    const outOffset = cursor;
    const totalSteps = numTiles * TILE_STEPS * MAX_NUM_REDUCES;
    cursor = align64(outOffset + totalSteps * 4);
    const paramsOffset = cursor;
    const numParamSlots = Math.max(1, PARAM_SPECS.length);
    const requiredBytes = align64(paramsOffset + numParamSlots * 4);

    if (requiredBytes > this.memory.buffer.byteLength) {{
      const missing = requiredBytes - this.memory.buffer.byteLength;
      const pages = Math.ceil(missing / 65536);
      this.memory.grow(pages);
    }}

    const buf = this.memory.buffer;
    const columns = {{}};
    const colViews = [];
    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      const spec = COLUMN_SPECS[i];
      const view = new spec.ctor(buf, colOffsets[i], capacity);
      columns[spec.name] = view;
      colViews.push(view);
    }}
    for (let i = 0; i < COLD_COLUMN_SPECS.length; i++) {{
      const spec = COLD_COLUMN_SPECS[i];
      columns[spec.name] = new spec.ctor(buf, coldOffsets[i], capacity);
    }}
    const out = new Float32Array(buf, outOffset, totalSteps);
    const paramWords = new Uint32Array(buf, paramsOffset, numParamSlots);
    if (DEFAULT_PARAM_WORDS.length > 0) {{
      paramWords.set(DEFAULT_PARAM_WORDS);
    }}
    const exportsRef = this.exports;
    const hasParamTable = PARAM_SPECS.length > 0;

    const arena = {{
      capacity,
      numTiles,
      buffer: buf,
      colOffsets,
      outOffset,
      paramsOffset,
      columns,
      colViews,
      out,
      paramWords,
      state: createInitialState(),
      resetState() {{
        this.state = createInitialState();
        return this.state;
      }},
      applyAction(actionName, params = {{}}) {{
        return applyDiscreteAction(this.state, columns, capacity, actionName, params);
      }},
      setParams(paramObj) {{
        if (!paramObj) return paramWords;
        for (let i = 0; i < PARAM_SPECS.length; i++) {{
          const ps = PARAM_SPECS[i];
          if (Object.prototype.hasOwnProperty.call(paramObj, ps.name) && paramObj[ps.name] !== undefined) {{
            const v = Number(paramObj[ps.name]);
            if (ps.kind === "f32") {{
              _f32Conv[0] = v;
              paramWords[i] = _u32Conv[0];
            }} else {{
              paramWords[i] = v >>> 0;
            }}
          }}
        }}
        return paramWords;
      }},
      runKernel(nameOrIdx, tilesOverride = numTiles) {{
        const kIdx = resolveKernelIdx(nameOrIdx);
        const rc = exportsRef.erminea_wasm_dispatch_kernel(
          kIdx,
          {call_off_str},
          capacity,
          tilesOverride,
          outOffset,
          hasParamTable ? paramsOffset : 0
        );
        if (rc !== 0) {{
          throw new Error(`erminea_wasm_dispatch_kernel(${{kIdx}}) failed with code ${{rc}}`);
        }}
        return out;
      }},
      runPipeline(kernelList, paramObj = null) {{
        if (paramObj) this.setParams(paramObj);
        for (let s = 0; s < kernelList.length; s++) {{
          this.runKernel(kernelList[s], 1);
        }}
        return out;
      }},
      run() {{
        return this.runKernel(0, numTiles);
      }},
    }};
    this._cachedArena = arena;
    return arena;
  }}

  dispatch(params) {{
    const numTiles = params.numTiles ?? 1;
    const kIdx = params.kernel !== undefined ? resolveKernelIdx(params.kernel) : 0;
    const firstCol = params[COLUMN_SPECS[0].name];
    if (!firstCol || typeof firstCol.length !== "number") {{
      throw new TypeError(`Missing column '${{COLUMN_SPECS[0].name}}' TypedArray`);
    }}
    const capacity = firstCol.length;
    const arena = this.allocViews(capacity, numTiles);
    if (params.params) arena.setParams(params.params);

    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      const spec = COLUMN_SPECS[i];
      const arr = params[spec.name];
      if (!(arr instanceof spec.ctor)) {{
        throw new TypeError(`Column '${{spec.name}}' must be ${{spec.typeName}}`);
      }}
      if (arr.length !== capacity) {{
        throw new RangeError(`Column '${{spec.name}}' length ${{arr.length}} !== ${{capacity}}`);
      }}
      const view = arena.colViews[i];
      if (arr.buffer !== view.buffer || arr.byteOffset !== view.byteOffset) {{
        view.set(arr);
      }}
    }}

    arena.runKernel(kIdx, numTiles);

    for (let i = 0; i < COLUMN_SPECS.length; i++) {{
      const spec = COLUMN_SPECS[i];
      const arr = params[spec.name];
      const view = arena.colViews[i];
      if (arr.buffer !== view.buffer || arr.byteOffset !== view.byteOffset) {{
        arr.set(view);
      }}
    }}

    return arena.out;
  }}
}}

{pipeline_exports_js}
{js_actions_src}
export const WasmBundle = {class_name};
"#
    )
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

fn compile_bundle_shared_lib(
    clang: &Path,
    out_dir: &Path,
    stem: &str,
    obj_path: &Path,
    out_bundle_so: &Path,
) -> Result<(), String> {
    let shim_c_path = out_dir.join(format!("._erminea_{stem}_py_shim.c"));
    let shim_src = format!(
        r#"#include "{stem}_bundle.h"
#include <stdint.h>
#include <stdlib.h>

typedef struct ErmineaPyStats {{
    uint32_t executed_backend;
    uint32_t used_device_local_vram;
    uint64_t host_wall_ns;
    double   gpu_kernel_ns;
    double   gpu_e2e_dma_ns;
    double   effective_ns_per_step;
}} ErmineaPyStats;

ErmineaRuntime *erminea_py_create(void) {{
    ErmineaRuntime *rt = (ErmineaRuntime *)calloc(1, sizeof(ErmineaRuntime));
    if (!rt) return NULL;
    if ({stem}_init_static(rt) != 0) {{
        free(rt);
        return NULL;
    }}
    return rt;
}}

void erminea_py_destroy(ErmineaRuntime *rt) {{
    if (!rt) return;
    erminea_rt_destroy(rt);
    free(rt);
}}

int erminea_py_gpu_ready(const ErmineaRuntime *rt) {{
    return (rt && rt->gpu_ready) ? 1 : 0;
}}

const char *erminea_py_gpu_name(const ErmineaRuntime *rt) {{
    return (rt && rt->gpu_ready) ? rt->gpu_device_name : "";
}}

void erminea_py_set_params(ErmineaRuntime *rt, const uint32_t *words, uint32_t count) {{
    erminea_rt_set_params(rt, words, count);
}}

int erminea_py_cpu_dispatch_kernel(
    uint32_t kernel_idx,
    void **col_ptrs,
    size_t capacity,
    uint32_t num_tiles,
    const uint32_t *param_words,
    float *out_steps
) {{
    return {stem}_cpu_dispatch_kernel(kernel_idx, col_ptrs, capacity, num_tiles, param_words, out_steps);
}}

int erminea_py_cpu_run_pipeline(
    const uint32_t *kernel_indices,
    uint32_t num_stages,
    void **col_ptrs,
    size_t capacity,
    const uint32_t *param_words,
    float *out_steps
) {{
    return {stem}_cpu_run_pipeline(kernel_indices, num_stages, col_ptrs, capacity, param_words, out_steps);
}}

int erminea_py_dispatch_tiles(
    ErmineaRuntime *rt,
    void **col_ptrs,
    size_t capacity,
    uint32_t num_tiles,
    int vram_resident,
    int policy,
    float *out_steps,
    ErmineaPyStats *out_py_stats
) {{
    if (!rt || !col_ptrs) return -1;
    ErmineaDispatchStats st;
    const int rc = erminea_rt_dispatch_tiles(
        rt,
        col_ptrs,
        capacity,
        num_tiles,
        vram_resident != 0,
        (ErmineaBackendPolicy)policy,
        out_steps,
        &st
    );
    if (out_py_stats) {{
        out_py_stats->executed_backend       = (uint32_t)st.executed_backend;
        out_py_stats->used_device_local_vram = st.used_device_local_vram ? 1u : 0u;
        out_py_stats->host_wall_ns           = st.host_wall_ns;
        out_py_stats->gpu_kernel_ns          = st.gpu_kernel_ns;
        out_py_stats->gpu_e2e_dma_ns         = st.gpu_e2e_dma_ns;
        out_py_stats->effective_ns_per_step  = st.effective_ns_per_step;
    }}
    return rc;
}}
"#
    );

    fs::write(&shim_c_path, shim_src).map_err(|e| format!("write C shim failed: {e}"))?;

    let try_build = |use_mold: bool| -> Result<(), String> {
        let mut cmd = Command::new(clang);
        cmd.args(["-std=c11", "-O2", "-shared", "-fPIC"]);
        if use_mold {
            cmd.arg("-fuse-ld=mold");
        }
        cmd.arg("-I")
            .arg(out_dir)
            .arg(&shim_c_path)
            .arg(obj_path)
            .arg("-ldl")
            .arg("-o")
            .arg(out_bundle_so);
        let out = cmd
            .output()
            .map_err(|e| format!("failed to spawn clang for bundle .so: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&out.stderr).into_owned())
        }
    };

    let res = if Path::new("/usr/bin/mold").is_file() {
        try_build(true).or_else(|_| try_build(false))
    } else {
        try_build(false)
    };
    let _ = fs::remove_file(&shim_c_path);
    res.map_err(|e| format!("clang bundle .so build failed:\n{e}"))
}

#[allow(clippy::too_many_arguments)]
fn generate_python_zero_copy_module(
    stem: &str,
    cpu_plans: &[CompiledKernelPlan],
    hot_columns: &[erminea_ir::HotColPlan],
    tile_steps: usize,
    simd_lanes: usize,
    gpu_wg_size: usize,
    vram_be: usize,
    pcie_be: usize,
    spec: &SpecModule,
    table: &TableSpec,
) -> String {
    let class_name = format!("{}Bundle", to_pascal_case(stem));
    let py_actions_src = emit_python_state_and_actions(spec, table);
    let kernel_name = &cpu_plans[0].kernel_name;
    let k = hot_columns.len();
    let num_params = table.params.len();

    let mut col_specs_py = String::new();
    let mut kw_sig = Vec::with_capacity(k);
    let mut doc_cols = Vec::with_capacity(k);
    for col in hot_columns {
        let (np_dt, arr_tc, c_ty) = py_col_meta(col.ty);
        let _ = writeln!(
            col_specs_py,
            "    ({:?}, {:?}, {:?}, {}),",
            col.name, np_dt, arr_tc, c_ty
        );
        kw_sig.push(col.name.clone());
        doc_cols.push(format!("{} ({})", col.name, np_dt));
    }
    let kw_params = kw_sig.join(", ");
    let kw_tuple = if k == 1 {
        format!("({},)", kw_sig[0])
    } else {
        format!("({})", kw_sig.join(", "))
    };
    let doc_cols_str = doc_cols.join(", ");

    let mut kernel_names_py = String::new();
    let mut kernel_num_reduces_py = String::new();
    let mut kernel_idx_py = String::new();
    let mut max_num_reduces = 1usize;
    for (ki, cp) in cpu_plans.iter().enumerate() {
        let nr = spec.kernels[ki].num_reduces().max(1);
        max_num_reduces = max_num_reduces.max(nr);
        let _ = writeln!(kernel_names_py, "    {:?},", cp.kernel_name);
        let _ = writeln!(kernel_num_reduces_py, "    {nr},");
        let _ = writeln!(kernel_idx_py, "    {:?}: {ki},", cp.kernel_name);
    }
    let mut pipelines_py = String::new();
    let mut pipeline_methods_py = String::new();
    let mut pipeline_fns_py = String::new();
    for pipe in &spec.pipelines {
        let steps_tup = pipe
            .steps
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let comma = if pipe.steps.len() == 1 { "," } else { "" };
        let _ = writeln!(pipelines_py, "    {:?}: ({steps_tup}{comma}),", pipe.name);
        let kw_arg_pass = kw_sig.iter().map(|c| format!("{c}={c}")).collect::<Vec<_>>().join(", ");
        let _ = writeln!(
            pipeline_methods_py,
            "\n    def pipeline_{}(self, *, {kw_params}, params: Mapping[str, int | float] | None = None, out=None):\n        return self.run_cpu_pipeline(PIPELINES[{:?}], {kw_arg_pass}, params=params, out=out)",
            pipe.name, pipe.name
        );
        let _ = writeln!(
            pipeline_fns_py,
            "\ndef erminea_{stem}_pipeline_{}(bundle: {class_name}, *, {kw_params}, params: Mapping[str, int | float] | None = None, out=None):\n    return bundle.pipeline_{}({kw_arg_pass}, params=params, out=out)\n",
            pipe.name, pipe.name
        );
    }

    let mut param_specs_py = String::new();
    let mut default_params_py = String::new();
    let mut default_words_py = Vec::with_capacity(num_params);
    for (pi, p) in table.params.iter().enumerate() {
        let kind = param_kind_str(p.ty);
        let def_lit = format_param_default_js_py(p);
        let _ = writeln!(
            param_specs_py,
            "    ({:?}, {pi}, {kind:?}, {def_lit}, 0x{:08x}),",
            p.name, p.default_bits
        );
        let _ = writeln!(default_params_py, "    {:?}: {def_lit},", p.name);
        default_words_py.push(format!("0x{:08x}", p.default_bits));
    }
    let default_words_str = default_words_py.join(", ");

    format!(
        r#"# Auto-generated by `erminea emit-bundle` for spec `{stem}` (primary kernel `{kernel_name}`).
# Zero `pip` dependencies: uses stdlib `ctypes` (`CDLL`, GIL-releasing) and operates zero-copy in-place on
# 1D C-contiguous `numpy.ndarray` buffers (via `.ctypes.data`) or stdlib `array.array` / `memoryview`.

from __future__ import annotations

import array
import ctypes
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

SPEC_NAME: str = {stem:?}
KERNEL_NAME: str = {kernel_name:?}
KERNEL_NAMES: tuple[str, ...] = (
{kernel_names_py})
KERNEL_NUM_REDUCES: tuple[int, ...] = (
{kernel_num_reduces_py})
MAX_NUM_REDUCES: int = {max_num_reduces}
KERNEL_INDEX: dict[str, int] = {{
{kernel_idx_py}}}
PIPELINES: dict[str, tuple[str, ...]] = {{
{pipelines_py}}}
NUM_HOT_COLUMNS: int = {k}
NUM_PARAMS: int = {num_params}
TILE_STEPS: int = {tile_steps}
CPU_SIMD_LANES: int = {simd_lanes}
GPU_WORKGROUP_SIZE: int = {gpu_wg_size}
VRAM_BREAK_EVEN: int = {vram_be}
PCIE_BREAK_EVEN: int = {pcie_be}

PARAM_SPECS: tuple[tuple[str, int, str, int | float, int], ...] = (
{param_specs_py})
DEFAULT_PARAMS: dict[str, int | float] = {{
{default_params_py}}}
_DEFAULT_PARAM_WORDS: tuple[int, ...] = ({default_words_str}{trailing_comma})

_BACKEND_MAP = {{"auto": 0, "cpu": 1, "gpu": 2}}
_BACKEND_NAMES = {{0: "auto", 1: "cpu", 2: "gpu"}}

_COLUMN_SPECS = (
{col_specs_py})


def pack_param_words(
    overrides: Mapping[str, int | float] | None = None,
    base_words: Sequence[int] = _DEFAULT_PARAM_WORDS,
) -> ctypes.Array[ctypes.c_uint32]:
    arr = (ctypes.c_uint32 * max(1, NUM_PARAMS))()
    for i in range(NUM_PARAMS):
        arr[i] = base_words[i]
    if overrides and NUM_PARAMS > 0:
        for pname, pidx, pkind, _, _ in PARAM_SPECS:
            if pname in overrides and overrides[pname] is not None:
                val = overrides[pname]
                if pkind == "f32":
                    arr[pidx] = struct.unpack("<I", struct.pack("<f", float(val)))[0]
                else:
                    arr[pidx] = int(val) & 0xFFFFFFFF
    return arr


def _resolve_kernel_idx(kernel: str | int) -> int:
    if isinstance(kernel, int):
        if kernel < 0 or kernel >= len(KERNEL_NAMES):
            raise ValueError(f"Kernel index {{kernel}} out of range [0, {{len(KERNEL_NAMES)}})")
        return kernel
    idx = KERNEL_INDEX.get(kernel)
    if idx is None:
        raise ValueError(f"Unknown kernel {{kernel!r}} (available: {{KERNEL_NAMES}})")
    return idx


class _ErmineaPyStats(ctypes.Structure):
    _fields_ = [
        ("executed_backend", ctypes.c_uint32),
        ("used_device_local_vram", ctypes.c_uint32),
        ("host_wall_ns", ctypes.c_uint64),
        ("gpu_kernel_ns", ctypes.c_double),
        ("gpu_e2e_dma_ns", ctypes.c_double),
        ("effective_ns_per_step", ctypes.c_double),
    ]


@dataclass(frozen=True)
class DispatchStats:
    executed_backend: str
    used_device_local_vram: bool
    host_wall_ns: int
    gpu_kernel_ns: float
    gpu_e2e_dma_ns: float
    effective_ns_per_step: float


def _extract_zero_copy_ptr(
    buf,
    name: str,
    expected_np_dtype: str,
    expected_typecode: str,
    c_elem_type,
    *,
    writeable: bool = True,
) -> tuple[int, int, bool]:
    if hasattr(buf, "__array_interface__") and hasattr(buf, "ctypes"):
        if getattr(buf, "ndim", 0) != 1:
            raise ValueError(f"Column '{{name}}' must be 1D (got ndim={{getattr(buf, 'ndim', None)}})")
        flags = buf.flags
        if not flags["C_CONTIGUOUS"]:
            raise ValueError(
                f"Column '{{name}}' must be 1D C-contiguous for zero-copy dispatch "
                "(call np.ascontiguousarray first)"
            )
        if writeable and not flags["WRITEABLE"]:
            raise ValueError(f"Column '{{name}}' must be writeable for in-place state update")
        dt_name = str(buf.dtype)
        if dt_name != expected_np_dtype:
            raise TypeError(f"Column '{{name}}' expected dtype {{expected_np_dtype}}, got {{dt_name}}")
        return int(buf.ctypes.data), int(buf.shape[0]), True

    mv = memoryview(buf)
    if mv.ndim != 1 or not mv.contiguous:
        raise ValueError(f"Buffer '{{name}}' must be 1D contiguous for zero-copy dispatch")
    if writeable and mv.readonly:
        raise ValueError(f"Buffer '{{name}}' must be writeable for in-place state update")
    if mv.itemsize != 4:
        raise TypeError(f"Buffer '{{name}}' expected 4-byte elements ({{expected_np_dtype}}), got {{mv.itemsize}}B")
    if mv.format not in (expected_typecode, "B", "b") and not (
        expected_typecode in ("i", "I") and mv.format in ("i", "I", "l", "L")
    ):
        raise TypeError(f"Buffer '{{name}}' incompatible format '{{mv.format}}' for {{expected_np_dtype}}")
    n_elems = mv.nbytes // 4
    ptr = ctypes.addressof(c_elem_type.from_buffer(mv)) if n_elems > 0 else 0
    return ptr, n_elems, False


class {class_name}:
    """Zero-copy Python / NumPy runner for `{stem}` ({doc_cols_str})."""

    def __init__(self, so_path: str | Path | None = None, *, init_runtime: bool = True) -> None:
        if so_path is None:
            so_path = Path(__file__).resolve().parent / "lib{stem}_bundle.so"
        self._lib = ctypes.CDLL(str(so_path))

        self._lib.erminea_py_create.argtypes = []
        self._lib.erminea_py_create.restype = ctypes.c_void_p

        self._lib.erminea_py_destroy.argtypes = [ctypes.c_void_p]
        self._lib.erminea_py_destroy.restype = None

        self._lib.erminea_py_gpu_ready.argtypes = [ctypes.c_void_p]
        self._lib.erminea_py_gpu_ready.restype = ctypes.c_int

        self._lib.erminea_py_gpu_name.argtypes = [ctypes.c_void_p]
        self._lib.erminea_py_gpu_name.restype = ctypes.c_char_p

        self._lib.erminea_py_set_params.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        self._lib.erminea_py_set_params.restype = None

        self._lib.erminea_py_cpu_dispatch_kernel.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        self._lib.erminea_py_cpu_dispatch_kernel.restype = ctypes.c_int

        self._lib.erminea_py_cpu_run_pipeline.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        self._lib.erminea_py_cpu_run_pipeline.restype = ctypes.c_int

        self._lib.erminea_py_dispatch_tiles.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(_ErmineaPyStats),
        ]
        self._lib.erminea_py_dispatch_tiles.restype = ctypes.c_int

        self._param_words = list(_DEFAULT_PARAM_WORDS)
        self._rt = None
        if init_runtime:
            self._rt = self._lib.erminea_py_create()
            if not self._rt:
                raise RuntimeError("Failed to initialize Erminea C11/Vulkan runtime for `{stem}`")

    def close(self) -> None:
        if getattr(self, "_rt", None):
            self._lib.erminea_py_destroy(self._rt)
            self._rt = None

    def __enter__(self) -> "{class_name}":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def gpu_ready(self) -> bool:
        return bool(self._rt and self._lib.erminea_py_gpu_ready(self._rt))

    @property
    def gpu_device_name(self) -> str:
        if not self._rt:
            return ""
        raw = self._lib.erminea_py_gpu_name(self._rt)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def set_params(self, **params: int | float) -> None:
        arr = pack_param_words(params, self._param_words)
        self._param_words = [int(arr[i]) for i in range(NUM_PARAMS)]
        if self._rt and NUM_PARAMS > 0:
            self._lib.erminea_py_set_params(self._rt, arr, NUM_PARAMS)

    def _prepare_ptrs(self, inputs) -> tuple[ctypes.Array, int, bool]:
        ptrs = (ctypes.c_void_p * NUM_HOT_COLUMNS)()
        capacity = None
        any_numpy = False
        for idx, (buf, (cname, np_dt, arr_tc, c_ty)) in enumerate(zip(inputs, _COLUMN_SPECS)):
            ptr, n, is_np = _extract_zero_copy_ptr(buf, cname, np_dt, arr_tc, c_ty, writeable=True)
            any_numpy = any_numpy or is_np
            if capacity is None:
                capacity = n
            elif n != capacity:
                raise ValueError(f"Column '{{cname}}' length {{n}} != expected capacity {{capacity}}")
            ptrs[idx] = ctypes.c_void_p(ptr)
        if not capacity or capacity <= 0:
            raise ValueError("Table capacity must be > 0")
        return ptrs, capacity, any_numpy

    def dispatch_kernel(
        self,
        kernel: str | int,
        *,
        {kw_params},
        params: Mapping[str, int | float] | None = None,
        num_tiles: int = 1,
        out=None,
    ):
        """Thread-safe, GIL-releasing direct CPU SIMD execution of a single kernel stage."""
        k_idx = _resolve_kernel_idx(kernel)
        if num_tiles < 1:
            raise ValueError(f"num_tiles must be >= 1 (got {{num_tiles}})")
        inputs = {kw_tuple}
        ptrs, capacity, any_numpy = self._prepare_ptrs(inputs)
        p_arr = pack_param_words(params, self._param_words)

        total_steps = num_tiles * TILE_STEPS * KERNEL_NUM_REDUCES[k_idx]
        if out is None:
            if any_numpy:
                import numpy as np_mod  # type: ignore
                out_1d = np_mod.empty(total_steps, dtype=np_mod.float32)
                out_ptr = int(out_1d.ctypes.data)
                out_ret = out_1d if num_tiles == 1 else out_1d.reshape((num_tiles, TILE_STEPS * KERNEL_NUM_REDUCES[k_idx]))
            else:
                out_arr = array.array("f", [0.0]) * total_steps
                out_ptr = ctypes.addressof(ctypes.c_float.from_buffer(out_arr))
                out_ret = out_arr
        else:
            flat_out = out.ravel() if (hasattr(out, "ravel") and getattr(out, "ndim", 1) > 1) else out
            out_ptr, out_n, _ = _extract_zero_copy_ptr(
                flat_out, "out", "float32", "f", ctypes.c_float, writeable=True
            )
            if out_n < total_steps:
                raise ValueError(f"out buffer length {{out_n}} < expected {{total_steps}}")
            out_ret = out

        rc = self._lib.erminea_py_cpu_dispatch_kernel(
            k_idx,
            ptrs,
            capacity,
            num_tiles,
            p_arr if NUM_PARAMS > 0 else None,
            ctypes.c_void_p(out_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"Erminea CPU kernel {{kernel!r}} failed with code {{rc}}")
        return out_ret

    def run_cpu_pipeline(
        self,
        kernels: Sequence[str | int],
        *,
        {kw_params},
        params: Mapping[str, int | float] | None = None,
        out=None,
    ):
        """Thread-safe, GIL-releasing multi-stage CPU SIMD pipeline execution in one C FFI call."""
        n_stages = len(kernels)
        if n_stages == 0:
            return out
        k_indices = [_resolve_kernel_idx(k) for k in kernels]
        k_arr = (ctypes.c_uint32 * n_stages)(*k_indices)
        inputs = {kw_tuple}
        ptrs, capacity, any_numpy = self._prepare_ptrs(inputs)
        p_arr = pack_param_words(params, self._param_words)

        total_steps = sum(TILE_STEPS * KERNEL_NUM_REDUCES[ki] for ki in k_indices)
        if out is None:
            if any_numpy:
                import numpy as np_mod  # type: ignore
                out_1d = np_mod.zeros(total_steps, dtype=np_mod.float32)
                out_ptr = int(out_1d.ctypes.data)
                out_ret = out_1d
            else:
                out_arr = array.array("f", [0.0]) * total_steps
                out_ptr = ctypes.addressof(ctypes.c_float.from_buffer(out_arr))
                out_ret = out_arr
        else:
            flat_out = out.ravel() if (hasattr(out, "ravel") and getattr(out, "ndim", 1) > 1) else out
            out_ptr, out_n, _ = _extract_zero_copy_ptr(
                flat_out, "out", "float32", "f", ctypes.c_float, writeable=True
            )
            if out_n < total_steps:
                raise ValueError(f"out buffer length {{out_n}} < expected {{total_steps}}")
            out_ret = out

        rc = self._lib.erminea_py_cpu_run_pipeline(
            k_arr,
            n_stages,
            ptrs,
            capacity,
            p_arr if NUM_PARAMS > 0 else None,
            ctypes.c_void_p(out_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"Erminea CPU pipeline failed with code {{rc}}")
        return out_ret

    def dispatch(
        self,
        *,
        {kw_params},
        num_tiles: int = 1,
        backend: str = "auto",
        vram_resident: bool = False,
        params: Mapping[str, int | float] | None = None,
        out=None,
    ):
        """Executes `num_tiles * {tile_steps}` steps zero-copy in-place on the column buffers."""
        if not self._rt:
            raise RuntimeError("{class_name} has already been closed")
        if num_tiles < 1:
            raise ValueError(f"num_tiles must be >= 1 (got {{num_tiles}})")
        policy = _BACKEND_MAP.get(backend)
        if policy is None:
            raise ValueError(f"backend must be one of 'auto', 'cpu', 'gpu' (got {{backend!r}})")

        if params and NUM_PARAMS > 0:
            p_arr = pack_param_words(params, self._param_words)
            self._lib.erminea_py_set_params(self._rt, p_arr, NUM_PARAMS)

        inputs = {kw_tuple}
        ptrs, capacity, any_numpy = self._prepare_ptrs(inputs)

        total_steps = num_tiles * TILE_STEPS * KERNEL_NUM_REDUCES[0]
        if out is None:
            if any_numpy:
                import numpy as np_mod  # type: ignore
                out_1d = np_mod.empty(total_steps, dtype=np_mod.float32)
                out_ptr = int(out_1d.ctypes.data)
                out_ret = out_1d if num_tiles == 1 else out_1d.reshape((num_tiles, TILE_STEPS * KERNEL_NUM_REDUCES[0]))
            else:
                out_arr = array.array("f", [0.0]) * total_steps
                out_ptr = ctypes.addressof(ctypes.c_float.from_buffer(out_arr))
                out_ret = out_arr
        else:
            flat_out = out.ravel() if (hasattr(out, "ravel") and getattr(out, "ndim", 1) > 1) else out
            out_ptr, out_n, _ = _extract_zero_copy_ptr(
                flat_out, "out", "float32", "f", ctypes.c_float, writeable=True
            )
            if out_n != total_steps:
                raise ValueError(f"out buffer length {{out_n}} != expected {{total_steps}}")
            out_ret = out

        raw_st = _ErmineaPyStats()
        rc = self._lib.erminea_py_dispatch_tiles(
            self._rt,
            ptrs,
            capacity,
            num_tiles,
            1 if vram_resident else 0,
            policy,
            ctypes.c_void_p(out_ptr),
            ctypes.byref(raw_st),
        )
        if rc != 0:
            raise RuntimeError(f"Erminea kernel dispatch failed with code {{rc}}")

        stats = DispatchStats(
            executed_backend=_BACKEND_NAMES.get(raw_st.executed_backend, "unknown"),
            used_device_local_vram=bool(raw_st.used_device_local_vram),
            host_wall_ns=int(raw_st.host_wall_ns),
            gpu_kernel_ns=float(raw_st.gpu_kernel_ns),
            gpu_e2e_dma_ns=float(raw_st.gpu_e2e_dma_ns),
            effective_ns_per_step=float(raw_st.effective_ns_per_step),
        )
        return out_ret, stats

    def create_state(self) -> dict[str, int | float | bool]:
        return create_state()

    def apply_action(self, state: dict, columns: dict, action_name: str, **params) -> bool:
        return apply_action(state, columns, action_name, **params)
{pipeline_methods_py}
{pipeline_fns_py}
{py_actions_src}
Bundle = {class_name}
"#,
        trailing_comma = if num_params == 1 { "," } else { "" },
    )
}

pub fn run_emit_bundle_cmd(args: &[String]) -> i32 {
    let t0 = Instant::now();
    let Some(spec_path) = args.first().map(String::as_str) else {
        eprintln!(
            "Usage: erminea emit-bundle <spec.sexp> [--out-dir <dir>] [--sweep-capacities N1,N2,...]"
        );
        return 1;
    };

    let mut out_dir_str = "/tmp/erminea_bundle".to_string();
    let mut sweep_caps = vec![64usize, 256, 1024, 4096];

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out-dir" => {
                let Some(v) = args.get(idx + 1) else {
                    eprintln!("`--out-dir` requires a directory path");
                    return 1;
                };
                out_dir_str = v.clone();
                idx += 2;
            }
            "--sweep-capacities" => {
                let Some(v) = args.get(idx + 1) else {
                    eprintln!("`--sweep-capacities` requires comma-separated integers");
                    return 1;
                };
                match v
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(list) if !list.is_empty() => sweep_caps = list,
                    _ => {
                        eprintln!("invalid `--sweep-capacities {v}`");
                        return 1;
                    }
                }
                idx += 2;
            }
            other => {
                eprintln!("unknown emit-bundle argument `{other}`");
                return 1;
            }
        }
    }

    let spec = match parse_spec_sexp_from_path(Path::new(spec_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("in `{spec_path}`: {e}");
            return 1;
        }
    };

    let action_proof = prove_spec_actions_smt(&spec);
    if !action_proof.all_proved {
        eprintln!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "status": "rejected_by_action_smt_prover",
                "spec": spec.name,
                "discrete_actions": action_proof,
            }))
        );
        return 1;
    }

    let (Some(tc), _) = probe_mlir_toolchain() else {
        eprintln!("MLIR toolchain (`mlir-opt`, `mlir-translate`, `clang`) not found");
        return 1;
    };

    let (_tune_rep, Some(mut cpu_sched), Some(mut gpu_sched)) =
        (match autotune_spec(&spec, AutotuneTargetFilter::All) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("autotune failed: {e}");
                return 1;
            }
        })
    else {
        eprintln!("autotune did not produce both CPU and GPU schedules");
        return 1;
    };

    let sweep_rep = match sweep_capacities_spec(&spec, &sweep_caps) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("capacity sweep failed: {e}");
            return 1;
        }
    };

    let vram_be = sweep_rep
        .vram_resident_gpu_break_even_capacity
        .unwrap_or(256);
    let pcie_be = sweep_rep
        .pcie_roundtrip_gpu_break_even_capacity
        .unwrap_or(1024);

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
        ks.target = erminea_ir::ExecutionTarget::Cpu {
            features: "+avx2,+fma".to_string(),
        };
    }
    for ks in &mut gpu_sched.kernel_schedules {
        ks.tile_steps = unified_tile_steps;
    }

    let table = &spec.tables[0];
    let mut total_smt_obligations = 0usize;
    for (k_idx, kernel) in spec.kernels.iter().enumerate() {
        let smt_cpu = prove_kernel_schedule_smt(table, kernel, &cpu_sched.kernel_schedules[k_idx]);
        let smt_gpu = prove_kernel_schedule_smt(table, kernel, &gpu_sched.kernel_schedules[k_idx]);
        if !smt_cpu.all_proved || !smt_gpu.all_proved {
            eprintln!(
                "Bitwuzla QF_BVFP rejected unified bundle schedule for kernel `{}`",
                kernel.name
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
                eprintln!("dynamic CPU MLIR compilation failed for `{}`: {e}", kernel.name);
                return 1;
            }
        }
        match compile_dynamic_kernel_plan(&spec, &wasm_sched, Some(&kernel.name)) {
            Ok(p) => wasm_plans.push(p),
            Err(e) => {
                eprintln!("dynamic Wasm MLIR compilation failed for `{}`: {e}", kernel.name);
                return 1;
            }
        }
        match compile_dynamic_kernel_plan(&spec, &gpu_sched, Some(&kernel.name)) {
            Ok(p) => gpu_plans.push(p),
            Err(e) => {
                eprintln!("dynamic GPU MLIR compilation failed for `{}`: {e}", kernel.name);
                return 1;
            }
        }
        match compile_webgpu_wgsl_kernel(&spec, &gpu_sched, Some(&kernel.name)) {
            Ok(w) => wgsl_sources.push(w),
            Err(e) => {
                eprintln!("WebGPU WGSL generation failed for `{}`: {e}", kernel.name);
                return 1;
            }
        }
    }

    let merged_cpu_mlir = match MlirToolchain::merge_cpu_mlir_modules(
        &cpu_plans.iter().map(|p| p.mlir_source.clone()).collect::<Vec<_>>(),
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("CPU MLIR module merge failed: {e}");
            return 1;
        }
    };
    let merged_wasm_mlir = match MlirToolchain::merge_cpu_mlir_modules(
        &wasm_plans.iter().map(|p| p.mlir_source.clone()).collect::<Vec<_>>(),
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Wasm MLIR module merge failed: {e}");
            return 1;
        }
    };

    let mut union_hot_cols = cpu_plans[0].hot_columns.clone();
    for (ci, hc) in union_hot_cols.iter_mut().enumerate() {
        hc.mutated = cpu_plans.iter().any(|p| p.hot_columns[ci].mutated);
    }

    let out_dir = Path::new(&out_dir_str);
    if let Err(e) = fs::create_dir_all(out_dir) {
        eprintln!("failed to create `{out_dir_str}`: {e}");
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
        eprintln!("{e}");
        return 1;
    }
    if let Err(e) = tc.compile_cpu_shared_lib(&merged_cpu_mlir, &so_path) {
        eprintln!("{e}");
        return 1;
    }
    let spv_words = match tc.compile_gpu_spirv(&gpu_plans[0].mlir_source, &spv_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    let default_param_words: Vec<u32> = table.params.iter().map(|p| p.default_bits).collect();
    let wasm_entry_syms: Vec<String> = wasm_plans.iter().map(|p| p.entry_symbol.clone()).collect();
    let wasm_bytes = match tc.compile_wasm_simd128_multi(
        &merged_wasm_mlir,
        &wasm_entry_syms,
        union_hot_cols.len(),
        &default_param_words,
        unified_tile_steps,
        cpu_plans[0].simd_lanes,
        &wasm_path,
    ) {
        Ok(sz) => sz,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let rt_src = repo_root.join("host/c/erminea_rt.h");
    if rt_src.is_file() {
        let _ = fs::copy(&rt_src, &rt_dst_path);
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

    let _ = writeln!(
        h,
        "static const uint32_t {upper}_SPIRV_WORDS[{}] = {{",
        spv_words.len()
    );
    for (i, w) in spv_words.iter().enumerate() {
        if i % 8 == 0 {
            let _ = write!(h, "    ");
        }
        let _ = write!(h, "0x{w:08x}u, ");
        if i % 8 == 7 || i + 1 == spv_words.len() {
            let _ = writeln!(h);
        }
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
        .map(|ks| ks.num_reduces().max(1))
        .max()
        .unwrap_or(1);
    let kernel_nr_csv = spec
        .kernels
        .iter()
        .map(|ks| format!("{}u", ks.num_reduces().max(1)))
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
        "        float *tile_out = out_steps ? (out_steps + (size_t)t * tile_out_elems) : dummy_out;"
    );
    let _ = writeln!(
        h,
        "        mrs[{k}] = erminea_memref_1d(tile_out, tile_out_elems);"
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
    let _ = writeln!(h, "    s.reduce_op                = {};", c_reduce_enum(cpu_plan0.reduce_op));
    let red_ops0 = cpu_plan0.all_reduce_ops();
    if red_ops0.len() > 1 {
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
        eprintln!("failed to write `{hdr_path:?}`: {e}");
        return 1;
    }

    if let Err(e) =
        compile_bundle_shared_lib(&tc.clang, out_dir, stem, &obj_path, &bundle_so_path)
    {
        eprintln!("{e}");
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
        eprintln!("failed to write `{py_bundle_path:?}`: {e}");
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
        eprintln!("failed to write `{rs_bundle_path:?}`: {e}");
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
        eprintln!("failed to write `{wasm_mjs_path:?}`: {e}");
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
        eprintln!("failed to write `{wgsl_path:?}`: {e}");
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
        eprintln!("failed to write `{webgpu_mjs_path:?}`: {e}");
        return 1;
    }

    let kernel_names_json: Vec<erminea_spec::json::JsonValue> = cpu_plans
        .iter()
        .map(|p| erminea_spec::json::JsonValue::Str(p.kernel_name.clone()))
        .collect();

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
            "spirv_bytes": spv_words.len() * 4,
            "wasm_simd128_bytes": wasm_bytes as u64,
            "wgsl_bytes": wgsl_bytes as u64,
            "proved_invariants": spec.invariants.len() as u64,
            "proved_actions": spec.discrete_actions.len() as u64,
            "total_bundle_ms": t0.elapsed().as_millis() as u64,
            "files": [
                obj_path.to_string_lossy(),
                so_path.to_string_lossy(),
                spv_path.to_string_lossy(),
                wgsl_path.to_string_lossy(),
                webgpu_mjs_path.to_string_lossy(),
                wasm_path.to_string_lossy(),
                wasm_mjs_path.to_string_lossy(),
                hdr_path.to_string_lossy(),
                rt_dst_path.to_string_lossy(),
                bundle_so_path.to_string_lossy(),
                py_bundle_path.to_string_lossy(),
                rs_bundle_path.to_string_lossy(),
            ]
        }))
    );
    0
}

fn generate_rust_zero_copy_module(
    stem: &str,
    cpu_plans: &[CompiledKernelPlan],
    hot_columns: &[erminea_ir::HotColPlan],
    tile_steps: usize,
    spec: &SpecModule,
    table: &TableSpec,
) -> String {
    let class_name = format!("{}Bundle", to_pascal_case(stem));
    let k = hot_columns.len();
    let max_nr = spec
        .kernels
        .iter()
        .map(|ks| ks.num_reduces().max(1))
        .max()
        .unwrap_or(1);

    let mut out = String::new();
    let _ = writeln!(out, "// Auto-generated by `erminea emit-bundle` for spec `{stem}`.");
    let _ = writeln!(out, "// Zero-dependency safe Rust FFI wrapper binding `lib{stem}_bundle.so`.");
    let _ = writeln!(out, "#![allow(dead_code, non_snake_case, clippy::too_many_arguments)]\n");
    let _ = writeln!(out, "use std::ffi::c_void;\n");
    let _ = writeln!(out, "pub const SPEC_NAME: &str = {stem:?};");
    let _ = writeln!(out, "pub const TILE_STEPS: usize = {tile_steps};");
    let _ = writeln!(out, "pub const MAX_NUM_REDUCES: usize = {max_nr};");
    let _ = writeln!(out, "pub const NUM_HOT_COLUMNS: usize = {k};");
    let _ = writeln!(out, "pub const NUM_PARAMS: usize = {};", table.params.len());

    let knames: Vec<String> = cpu_plans.iter().map(|p| format!("{:?}", p.kernel_name)).collect();
    let knrs: Vec<String> = spec
        .kernels
        .iter()
        .map(|ks| ks.num_reduces().max(1).to_string())
        .collect();
    let _ = writeln!(out, "pub const KERNEL_NAMES: &[&str] = &[{}];", knames.join(", "));
    let _ = writeln!(out, "pub const KERNEL_NUM_REDUCES: &[usize] = &[{}];\n", knrs.join(", "));

    let _ = writeln!(out, "#[repr(C)]");
    let _ = writeln!(out, "#[derive(Debug, Clone, Copy, Default)]");
    let _ = writeln!(out, "pub struct DispatchStats {{");
    let _ = writeln!(out, "    pub executed_backend: u32,");
    let _ = writeln!(out, "    pub used_device_local_vram: u32,");
    let _ = writeln!(out, "    pub host_wall_ns: u64,");
    let _ = writeln!(out, "    pub gpu_kernel_ns: f64,");
    let _ = writeln!(out, "    pub gpu_e2e_dma_ns: f64,");
    let _ = writeln!(out, "    pub effective_ns_per_step: f64,");
    let _ = writeln!(out, "}}\n");

    let _ = writeln!(out, "#[link(name = \"{stem}_bundle\")]");
    let _ = writeln!(out, "extern \"C\" {{");
    let _ = writeln!(out, "    fn erminea_py_create() -> *mut c_void;");
    let _ = writeln!(out, "    fn erminea_py_destroy(rt: *mut c_void);");
    let _ = writeln!(out, "    fn erminea_py_gpu_ready(rt: *const c_void) -> i32;");
    let _ = writeln!(out, "    fn erminea_py_set_params(rt: *mut c_void, words: *const u32, count: u32);");
    let _ = writeln!(
        out,
        "    fn erminea_py_cpu_dispatch_kernel(kernel_idx: u32, col_ptrs: *mut *mut c_void, capacity: usize, num_tiles: u32, param_words: *const u32, out_steps: *mut f32) -> i32;"
    );
    let _ = writeln!(
        out,
        "    fn erminea_py_cpu_run_pipeline(kernel_indices: *const u32, num_stages: u32, col_ptrs: *mut *mut c_void, capacity: usize, param_words: *const u32, out_steps: *mut f32) -> i32;"
    );
    let _ = writeln!(
        out,
        "    fn erminea_py_dispatch_tiles(rt: *mut c_void, col_ptrs: *mut *mut c_void, capacity: usize, num_tiles: u32, vram_resident: i32, policy: i32, out_steps: *mut f32, out_stats: *mut DispatchStats) -> i32;"
    );
    let _ = writeln!(out, "}}\n");

    let mut slice_params = Vec::with_capacity(k);
    let mut ptr_inits = Vec::with_capacity(k);
    let mut len_checks = Vec::with_capacity(k);
    for col in hot_columns {
        let rty = rust_scalar_type(col.ty);
        if col.mutated {
            slice_params.push(format!("{}: &mut [{rty}]", col.name));
            ptr_inits.push(format!("{}.as_mut_ptr() as *mut c_void", col.name));
        } else {
            slice_params.push(format!("{}: &[{rty}]", col.name));
            ptr_inits.push(format!("{}.as_ptr() as *mut c_void", col.name));
        }
        len_checks.push(format!(
            "    if {}.len() < capacity {{ return Err(\"column `{}` shorter than capacity\"); }}",
            col.name, col.name
        ));
    }
    let slice_params_str = slice_params.join(", ");
    let ptr_inits_str = ptr_inits.join(", ");
    let len_checks_str = len_checks.join("\n");

    let _ = writeln!(out, "pub struct {class_name} {{");
    let _ = writeln!(out, "    rt: *mut c_void,");
    let _ = writeln!(out, "}}\n");
    let _ = writeln!(out, "impl {class_name} {{");
    let _ = writeln!(out, "    pub fn new() -> Result<Self, &'static str> {{");
    let _ = writeln!(out, "        let rt = unsafe {{ erminea_py_create() }};");
    let _ = writeln!(out, "        if rt.is_null() {{ return Err(\"erminea_py_create failed\"); }}");
    let _ = writeln!(out, "        Ok(Self {{ rt }})");
    let _ = writeln!(out, "    }}\n");
    let _ = writeln!(out, "    pub fn gpu_ready(&self) -> bool {{");
    let _ = writeln!(out, "        unsafe {{ erminea_py_gpu_ready(self.rt) != 0 }}");
    let _ = writeln!(out, "    }}\n");
    let _ = writeln!(out, "    pub fn set_params(&mut self, words: &[u32]) {{");
    let _ = writeln!(out, "        unsafe {{ erminea_py_set_params(self.rt, words.as_ptr(), words.len() as u32) }};");
    let _ = writeln!(out, "    }}\n");
    let _ = writeln!(
        out,
        "    pub fn dispatch_tiles(&mut self, {slice_params_str}, capacity: usize, num_tiles: u32, vram_resident: bool, policy: i32, out_steps: &mut [f32]) -> Result<DispatchStats, &'static str> {{"
    );
    let _ = writeln!(out, "{len_checks_str}");
    let _ = writeln!(out, "        let needed = (num_tiles as usize).saturating_mul(TILE_STEPS).saturating_mul(KERNEL_NUM_REDUCES[0]);");
    let _ = writeln!(out, "        if out_steps.len() < needed {{ return Err(\"out_steps buffer too short\"); }}");
    let _ = writeln!(out, "        let mut ptrs: [*mut c_void; {k}] = [{ptr_inits_str}];");
    let _ = writeln!(out, "        let mut st = DispatchStats::default();");
    let _ = writeln!(
        out,
        "        let rc = unsafe {{ erminea_py_dispatch_tiles(self.rt, ptrs.as_mut_ptr(), capacity, num_tiles, i32::from(vram_resident), policy, out_steps.as_mut_ptr(), &mut st) }};"
    );
    let _ = writeln!(out, "        if rc != 0 {{ return Err(\"erminea_py_dispatch_tiles failed\"); }}");
    let _ = writeln!(out, "        Ok(st)");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}\n");
    let _ = writeln!(out, "impl Drop for {class_name} {{");
    let _ = writeln!(out, "    fn drop(&mut self) {{");
    let _ = writeln!(out, "        if !self.rt.is_null() {{ unsafe {{ erminea_py_destroy(self.rt) }}; self.rt = std::ptr::null_mut(); }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}\n");

    for (ki, cp) in cpu_plans.iter().enumerate() {
        let nr = spec.kernels[ki].num_reduces().max(1);
        let _ = writeln!(
            out,
            "pub fn dispatch_{}({slice_params_str}, capacity: usize, num_tiles: u32, param_words: Option<&[u32]>, out_steps: &mut [f32]) -> Result<(), &'static str> {{",
            cp.kernel_name
        );
        let _ = writeln!(out, "{len_checks_str}");
        let _ = writeln!(out, "    let needed = (num_tiles as usize).saturating_mul(TILE_STEPS).saturating_mul({nr});");
        let _ = writeln!(out, "    if out_steps.len() < needed {{ return Err(\"out_steps buffer too short\"); }}");
        let _ = writeln!(out, "    let mut ptrs: [*mut c_void; {k}] = [{ptr_inits_str}];");
        let _ = writeln!(out, "    let p_ptr = param_words.map_or(std::ptr::null(), |p| p.as_ptr());");
        let _ = writeln!(
            out,
            "    let rc = unsafe {{ erminea_py_cpu_dispatch_kernel({ki}u32, ptrs.as_mut_ptr(), capacity, num_tiles, p_ptr, out_steps.as_mut_ptr()) }};"
        );
        let _ = writeln!(out, "    if rc != 0 {{ return Err(\"erminea_py_cpu_dispatch_kernel failed\"); }}");
        let _ = writeln!(out, "    Ok(())");
        let _ = writeln!(out, "}}\n");
    }

    for pipe in &spec.pipelines {
        let mut step_ids = Vec::with_capacity(pipe.steps.len());
        let mut total_out = 0usize;
        for sname in &pipe.steps {
            if let Some(ki) = cpu_plans.iter().position(|p| &p.kernel_name == sname) {
                step_ids.push(format!("{ki}u32"));
                total_out += tile_steps * spec.kernels[ki].num_reduces().max(1);
            }
        }
        if step_ids.len() == pipe.steps.len() && !step_ids.is_empty() {
            let _ = writeln!(
                out,
                "pub fn erminea_{stem}_pipeline_{}({slice_params_str}, capacity: usize, param_words: Option<&[u32]>, out_steps: &mut [f32]) -> Result<(), &'static str> {{",
                pipe.name
            );
            let _ = writeln!(out, "{len_checks_str}");
            let _ = writeln!(out, "    if out_steps.len() < {total_out} {{ return Err(\"out_steps buffer too short\"); }}");
            let _ = writeln!(out, "    const STEPS: [u32; {}] = [{}];", step_ids.len(), step_ids.join(", "));
            let _ = writeln!(out, "    let mut ptrs: [*mut c_void; {k}] = [{ptr_inits_str}];");
            let _ = writeln!(out, "    let p_ptr = param_words.map_or(std::ptr::null(), |p| p.as_ptr());");
            let _ = writeln!(
                out,
                "    let rc = unsafe {{ erminea_py_cpu_run_pipeline(STEPS.as_ptr(), STEPS.len() as u32, ptrs.as_mut_ptr(), capacity, p_ptr, out_steps.as_mut_ptr()) }};"
            );
            let _ = writeln!(out, "    if rc != 0 {{ return Err(\"erminea_py_cpu_run_pipeline failed\"); }}");
            let _ = writeln!(out, "    Ok(())");
            let _ = writeln!(out, "}}\n");
        }
    }
    out
}
