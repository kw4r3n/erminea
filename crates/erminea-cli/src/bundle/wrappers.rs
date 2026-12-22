use super::*;

pub(super) fn compile_bundle_shared_lib(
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

fn py_safe_kw_param(name: &str, used: &mut std::collections::HashSet<String>) -> String {
    let is_py_kw = matches!(
        name,
        "False"
            | "None"
            | "True"
            | "and"
            | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "case"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "match"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
            | "self"
            | "bundle"
            | "kernel"
            | "kernels"
            | "num_tiles"
            | "backend"
            | "vram_resident"
            | "params"
            | "out"
            | "state"
            | "columns"
            | "action_name"
            | "unsafe_hooks"
    );
    let base = if is_py_kw {
        format!("col_{name}")
    } else {
        name.to_string()
    };
    let mut cand = base.clone();
    let mut n = 1usize;
    while !used.insert(cand.clone()) {
        n += 1;
        cand = format!("{base}_{n}");
    }
    cand
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate_python_zero_copy_module(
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
    let mut used_py_params = std::collections::HashSet::new();
    for col in hot_columns {
        let (np_dt, arr_tc, c_ty) = py_col_meta(col.ty);
        let _ = writeln!(
            col_specs_py,
            "    ({:?}, {:?}, {:?}, {}),",
            col.name, np_dt, arr_tc, c_ty
        );
        kw_sig.push(py_safe_kw_param(&col.name, &mut used_py_params));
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
        let nr = spec.kernels[ki].num_reduces();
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
import sys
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
    fmt = mv.format
    if len(fmt) == 2 and fmt[0] in ("@", "=", "<" if sys.byteorder == "little" else ">"):
        fmt = fmt[1:]
    elif len(fmt) == 2 and sys.byteorder == "big" and fmt[0] == "!":
        fmt = fmt[1:]
    _allowed_fmts = {{"f": ("f",), "i": ("i", "l"), "I": ("I", "L")}}
    if fmt not in _allowed_fmts.get(expected_typecode, (expected_typecode,)):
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
            if total_steps == 0:
                if any_numpy:
                    import numpy as np_mod  # type: ignore
                    out_1d = np_mod.empty(0, dtype=np_mod.float32)
                    out_ret = out_1d if num_tiles == 1 else out_1d.reshape((num_tiles, 0))
                else:
                    out_ret = array.array("f")
                out_ptr = 0
            elif any_numpy:
                import numpy as np_mod  # type: ignore
                out_1d = np_mod.empty(total_steps, dtype=np_mod.float32)
                out_ptr = int(out_1d.ctypes.data)
                out_ret = out_1d if num_tiles == 1 else out_1d.reshape((num_tiles, TILE_STEPS * KERNEL_NUM_REDUCES[k_idx]))
            else:
                out_arr = array.array("f", [0.0]) * total_steps
                out_ptr = ctypes.addressof(ctypes.c_float.from_buffer(out_arr))
                out_ret = out_arr
        else:
            if total_steps == 0:
                out_ptr = 0
                out_ret = out
            else:
                if hasattr(out, "flags") and not out.flags["C_CONTIGUOUS"]:
                    raise ValueError("out array must be C-contiguous")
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
            if total_steps == 0:
                if any_numpy:
                    import numpy as np_mod  # type: ignore
                    out_ret = np_mod.empty(0, dtype=np_mod.float32)
                else:
                    out_ret = array.array("f")
                out_ptr = 0
            elif any_numpy:
                import numpy as np_mod  # type: ignore
                out_1d = np_mod.zeros(total_steps, dtype=np_mod.float32)
                out_ptr = int(out_1d.ctypes.data)
                out_ret = out_1d
            else:
                out_arr = array.array("f", [0.0]) * total_steps
                out_ptr = ctypes.addressof(ctypes.c_float.from_buffer(out_arr))
                out_ret = out_arr
        else:
            if total_steps == 0:
                out_ptr = 0
                out_ret = out
            else:
                if hasattr(out, "flags") and not out.flags["C_CONTIGUOUS"]:
                    raise ValueError("out array must be C-contiguous")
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

        prev_params = None
        if params and NUM_PARAMS > 0:
            prev_params = (ctypes.c_uint32 * NUM_PARAMS)(*self._param_words)
            p_arr = pack_param_words(params, self._param_words)
            self._lib.erminea_py_set_params(self._rt, p_arr, NUM_PARAMS)

        inputs = {kw_tuple}
        ptrs, capacity, any_numpy = self._prepare_ptrs(inputs)

        total_steps = num_tiles * TILE_STEPS * KERNEL_NUM_REDUCES[0]
        if out is None:
            if total_steps == 0:
                if any_numpy:
                    import numpy as np_mod  # type: ignore
                    out_1d = np_mod.empty(0, dtype=np_mod.float32)
                    out_ret = out_1d if num_tiles == 1 else out_1d.reshape((num_tiles, 0))
                else:
                    out_ret = array.array("f")
                out_ptr = 0
            elif any_numpy:
                import numpy as np_mod  # type: ignore
                out_1d = np_mod.empty(total_steps, dtype=np_mod.float32)
                out_ptr = int(out_1d.ctypes.data)
                out_ret = out_1d if num_tiles == 1 else out_1d.reshape((num_tiles, TILE_STEPS * KERNEL_NUM_REDUCES[0]))
            else:
                out_arr = array.array("f", [0.0]) * total_steps
                out_ptr = ctypes.addressof(ctypes.c_float.from_buffer(out_arr))
                out_ret = out_arr
        else:
            if total_steps == 0:
                out_ptr = 0
                out_ret = out
            else:
                if hasattr(out, "flags") and not out.flags["C_CONTIGUOUS"]:
                    raise ValueError("out array must be C-contiguous")
                flat_out = out.ravel() if (hasattr(out, "ravel") and getattr(out, "ndim", 1) > 1) else out
                out_ptr, out_n, _ = _extract_zero_copy_ptr(
                    flat_out, "out", "float32", "f", ctypes.c_float, writeable=True
                )
                if out_n < total_steps:
                    raise ValueError(f"out buffer length {{out_n}} < expected {{total_steps}}")
                out_ret = out

        raw_st = _ErmineaPyStats()
        try:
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
        finally:
            if prev_params is not None:
                self._lib.erminea_py_set_params(self._rt, prev_params, NUM_PARAMS)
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

    def apply_action(self, state: dict, columns: dict, action_name: str, /, *, unsafe_hooks: dict | None = None, **params) -> bool:
        return apply_action(state, columns, action_name, unsafe_hooks=unsafe_hooks, **params)
{pipeline_methods_py}
{pipeline_fns_py}
{py_actions_src}
Bundle = {class_name}
"#,
        trailing_comma = if num_params == 1 { "," } else { "" },
    )
}

pub(super) fn generate_rust_zero_copy_module(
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
        .map(|ks| ks.num_reduces())
        .max()
        .unwrap_or(0)
        .max(1);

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
        .map(|ks| ks.num_reduces().to_string())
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
    let mut used_rs_params = std::collections::HashSet::new();
    for col in hot_columns {
        let base_p = format!("col_{}", col.name);
        let mut p_name = base_p.clone();
        let mut n = 1usize;
        while !used_rs_params.insert(p_name.clone()) {
            n += 1;
            p_name = format!("{base_p}_{n}");
        }
        let rty = rust_scalar_type(col.ty);
        if col.mutated {
            slice_params.push(format!("{p_name}: &mut [{rty}]"));
            ptr_inits.push(format!("{p_name}.as_mut_ptr() as *mut c_void"));
        } else {
            slice_params.push(format!("{p_name}: &[{rty}]"));
            ptr_inits.push(format!("{p_name}.as_ptr() as *mut c_void"));
        }
        len_checks.push(format!(
            "    if {p_name}.len() < capacity {{ return Err(\"column `{}` shorter than capacity\"); }}",
            col.name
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
    let _ = writeln!(out, "        let out_ptr = if out_steps.is_empty() {{ std::ptr::null_mut() }} else {{ out_steps.as_mut_ptr() }};");
    let _ = writeln!(
        out,
        "        let rc = unsafe {{ erminea_py_dispatch_tiles(self.rt, ptrs.as_mut_ptr(), capacity, num_tiles, i32::from(vram_resident), policy, out_ptr, &mut st) }};"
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
        let nr = spec.kernels[ki].num_reduces();
        let _ = writeln!(
            out,
            "pub fn dispatch_{}({slice_params_str}, capacity: usize, num_tiles: u32, param_words: Option<&[u32]>, out_steps: &mut [f32]) -> Result<(), &'static str> {{",
            cp.kernel_name
        );
        let _ = writeln!(out, "{len_checks_str}");
        let _ = writeln!(out, "    let needed = (num_tiles as usize).saturating_mul(TILE_STEPS).saturating_mul({nr});");
        let _ = writeln!(out, "    if out_steps.len() < needed {{ return Err(\"out_steps buffer too short\"); }}");
        let _ = writeln!(out, "    let mut ptrs: [*mut c_void; {k}] = [{ptr_inits_str}];");
        let _ = writeln!(
            out,
            "    let p_ptr = match param_words {{ Some(p) => {{ if p.len() < NUM_PARAMS {{ return Err(\"param_words buffer shorter than NUM_PARAMS\"); }} p.as_ptr() }}, None => std::ptr::null() }};"
        );
        let _ = writeln!(out, "    let out_ptr = if out_steps.is_empty() {{ std::ptr::null_mut() }} else {{ out_steps.as_mut_ptr() }};");
        let _ = writeln!(
            out,
            "    let rc = unsafe {{ erminea_py_cpu_dispatch_kernel({ki}u32, ptrs.as_mut_ptr(), capacity, num_tiles, p_ptr, out_ptr) }};"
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
                total_out += tile_steps * spec.kernels[ki].num_reduces();
            }
        }
        if step_ids.len() == pipe.steps.len() && !step_ids.is_empty() {
            let _ = writeln!(
                out,
                "pub fn erminea_{stem}_pipeline_{}({slice_params_str}, capacity: usize, param_words: Option<&[u32]>, out_steps: &mut [f32]) -> Result<(), &'static str> {{",
                pipe.name
            );
            let _ = writeln!(out, "{len_checks_str}");
            if total_out > 0 {
                let _ = writeln!(out, "    if out_steps.len() < {total_out} {{ return Err(\"out_steps buffer too short\"); }}");
            }
            let _ = writeln!(out, "    const STEPS: [u32; {}] = [{}];", step_ids.len(), step_ids.join(", "));
            let _ = writeln!(out, "    let mut ptrs: [*mut c_void; {k}] = [{ptr_inits_str}];");
            let _ = writeln!(
                out,
                "    let p_ptr = match param_words {{ Some(p) => {{ if p.len() < NUM_PARAMS {{ return Err(\"param_words buffer shorter than NUM_PARAMS\"); }} p.as_ptr() }}, None => std::ptr::null() }};"
            );
            let _ = writeln!(out, "    let out_ptr = if out_steps.is_empty() {{ std::ptr::null_mut() }} else {{ out_steps.as_mut_ptr() }};");
            let _ = writeln!(
                out,
                "    let rc = unsafe {{ erminea_py_cpu_run_pipeline(STEPS.as_ptr(), STEPS.len() as u32, ptrs.as_mut_ptr(), capacity, p_ptr, out_ptr) }};"
            );
            let _ = writeln!(out, "    if rc != 0 {{ return Err(\"erminea_py_cpu_run_pipeline failed\"); }}");
            let _ = writeln!(out, "    Ok(())");
            let _ = writeln!(out, "}}\n");
        }
    }
    out
}
