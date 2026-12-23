//! `stencil2d`: 2D spatial grid & multi-pass bounded stencil compiler for Erminea.
//! Lowers `(stencil_2d ...)` on `(grid <w_param> <h_param>)` tables to:
//!   1. Row-hoisted interior-strip contiguous SIMD Vector MLIR (x86 AVX2/AVX-512 & Wasm SIMD128)
//!      with exact scalar left/right border loops (`reflect101`, `clamp`, `zero`),
//!   2. Vulkan 1.3 Compute SPIR-V MLIR (`gpu.module` -> `spirv.module`),
//!   3. W3C WebGPU Compute WGSL (`@compute` shader).

use crate::codegen::{
    coerce_to_type, coerce_wgsl_val, emit_cpu_params_prolog, emit_gpu_params_prolog,
    emit_wgsl_params_struct, fmt_mlir_f32, lower_expr_with_locals_for_mlir, wgsl_from_storage,
    wgsl_scalar_ty, wgsl_storage_ty, wgsl_to_storage, wrap_narrow_store, HotColPlan, IrType,
    LoweredExpr, SsaEmitter, WgslEmitter,
};
use crate::sched_ast::SinApproxMode;
use erminea_spec::{
    BinIntOp, Expr, KernelSpec, ParamSpec, ScalarType, SpecModule, Stencil2dSpec, StencilAxis,
    StencilBorder, TableSpec,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

#[derive(Debug, Clone)]
pub struct LoweredStencil2d {
    pub axis: StencilAxis,
    pub max_radius: i32,
    pub radius_expr: LoweredExpr,
    pub radius_is_uniform: bool,
    pub border: StencilBorder,
    pub passes: usize,
    pub pass_var: Option<String>,
    pub width_param: String,
    pub height_param: String,
    pub center_cols: Vec<String>,
    pub nb_cols: Vec<(String, IrType)>,
    pub tap_uniform_lets: Vec<bool>,
    pub tap_active_cond: Option<LoweredExpr>,
    pub pre_cond_let_count: usize,
    pub states: Vec<(String, IrType, LoweredExpr)>,
    pub accs: Vec<(String, IrType, LoweredExpr)>,
    pub step_lets: Vec<(String, IrType, LoweredExpr)>,
    pub step_next: Vec<(String, IrType, LoweredExpr)>,
    pub after_pass: Vec<(String, IrType, LoweredExpr)>,
    pub commits: Vec<(String, IrType, LoweredExpr)>,
}

impl LoweredStencil2d {
    pub fn approx_flops_per_pixel(&self) -> u64 {
        let r = (self.max_radius.max(0) as u64).min(16);
        let taps = match self.axis {
            StencilAxis::XY => (2 * r + 1) * (2 * r + 1),
            StencilAxis::X | StencilAxis::Y => 2 * r + 1,
        };
        let step_f: u64 = self.step_lets.iter().map(|(_, _, e)| e.flop_count()).sum::<u64>()
            + self.step_next.iter().map(|(_, _, e)| e.flop_count()).sum::<u64>();
        let after_f: u64 = self.after_pass.iter().map(|(_, _, e)| e.flop_count()).sum();
        let commit_f: u64 = self.commits.iter().map(|(_, _, e)| e.flop_count()).sum();
        (self.passes as u64) * (taps * step_f.max(1) + after_f) + commit_f
    }
}

fn expr_has_nb(e: &Expr) -> bool {
    let mut found = matches!(e, Expr::Nb(_));
    if !found {
        e.visit_children(|child| {
            if !found && expr_has_nb(child) {
                found = true;
            }
        });
    }
    found
}

fn expr_uses_sym(e: &Expr, name: &str) -> bool {
    let mut syms = Vec::new();
    e.collect_columns_scoped(&[], &mut syms);
    syms.iter().any(|s| s == name)
}

fn is_tap_uniform_ast(e: &Expr, unif: &[String]) -> bool {
    if expr_has_nb(e) {
        return false;
    }
    let mut syms = Vec::new();
    e.collect_columns_scoped(&[], &mut syms);
    syms.iter().all(|sym| unif.iter().any(|u| u == sym))
}

fn is_nonneg_i32_mask_ast(e: &Expr) -> bool {
    match e {
        Expr::LitInt(v) => *v >= 0 && *v <= i32::MAX as i64,
        Expr::ToU32(inner) | Expr::ToI32(inner) => {
            matches!(inner.as_ref(), Expr::LitInt(v) if *v >= 0 && *v <= i32::MAX as i64)
        }
        _ => false,
    }
}

fn is_nonneg_int_ast(e: &Expr) -> bool {
    match e {
        Expr::LitInt(v) => *v >= 0,
        Expr::UnpackU8(_, _) | Expr::ToU32(_) => true,
        Expr::ToI32(inner) => is_nonneg_int_ast(inner),
        Expr::BitOp(BinIntOp::BitAnd, a, b) => {
            is_nonneg_i32_mask_ast(a) || is_nonneg_i32_mask_ast(b)
        }
        _ => false,
    }
}

fn is_nonneg_finite_f32_ast(e: &Expr, nonneg_lets: &HashSet<String>) -> bool {
    match e {
        Expr::LitF32(v) => v.is_finite() && *v >= 0.0 && !v.is_sign_negative(),
        Expr::ExpNeg(_) => true,
        Expr::Col(s) => nonneg_lets.contains(s),
        Expr::ToF32(inner) => is_nonneg_int_ast(inner),
        _ => false,
    }
}

fn match_acc_add_w_term<'a>(acc_name: &str, w_name: &str, ne: &'a Expr) -> Option<Option<&'a Expr>> {
    let Expr::Add(lhs, rhs) = ne else {
        return None;
    };
    let term = if matches!(lhs.as_ref(), Expr::Col(s) if s == acc_name) {
        rhs.as_ref()
    } else if matches!(rhs.as_ref(), Expr::Col(s) if s == acc_name) {
        lhs.as_ref()
    } else {
        return None;
    };
    if matches!(term, Expr::Col(s) if s == w_name) {
        return Some(None);
    }
    if let Expr::Mul(m1, m2) = term {
        if matches!(m1.as_ref(), Expr::Col(s) if s == w_name) {
            return Some(Some(m2.as_ref()));
        }
        if matches!(m2.as_ref(), Expr::Col(s) if s == w_name) {
            return Some(Some(m1.as_ref()));
        }
    }
    None
}

fn detect_tap_active_cond<'a>(
    st: &'a Stencil2dSpec,
    uniform_after: &[Vec<String>],
    final_uniform: &[String],
) -> Option<(&'a Expr, usize, Option<(usize, &'a Expr)>, Option<Vec<&'a Expr>>)> {
    // Pattern A: Every accumulator updates via `(if cond then_expr acc_name)` with tap-uniform `cond`.
    if !st.accs.is_empty() && st.step_next.len() == st.accs.len() {
        if let Some((_, Expr::If(first_cond, _, _))) = st.step_next.first() {
            if is_tap_uniform_ast(first_cond, final_uniform) {
                let mut then_branches = Vec::with_capacity(st.step_next.len());
                let mut all_match = true;
                for (av, (_, ne)) in st.accs.iter().zip(st.step_next.iter()) {
                    match ne {
                        Expr::If(c, tb, eb)
                            if c == first_cond
                                && matches!(eb.as_ref(), Expr::Col(s) if s == &av.name) =>
                        {
                            then_branches.push(tb.as_ref());
                        }
                        _ => {
                            all_match = false;
                            break;
                        }
                    }
                }
                if all_match {
                    return Some((first_cond.as_ref(), st.step_lets.len(), None, Some(then_branches)));
                }
            }
        }
    }

    // Pattern B: Zero-weight non-negative additive accumulation (`w = if cond then >=0 else 0.0`).
    let all_accs_nonneg_f32 = !st.accs.is_empty()
        && st.step_next.len() == st.accs.len()
        && st.accs.iter().all(|av| {
            av.ty == ScalarType::F32
                && matches!(av.init, Expr::LitF32(v) if v.is_finite() && v >= 0.0 && !v.is_sign_negative())
        });
    if all_accs_nonneg_f32 {
        let mut nonneg_lets: HashSet<String> = HashSet::new();
        for (w_idx, (w_name, we)) in st.step_lets.iter().enumerate() {
            if let Expr::If(c, then_w, else_w) = we {
                let unif_before = &uniform_after[w_idx];
                let else_is_pos_zero =
                    matches!(else_w.as_ref(), Expr::LitF32(v) if *v == 0.0 && !v.is_sign_negative());
                if else_is_pos_zero
                    && is_tap_uniform_ast(c, unif_before)
                    && is_nonneg_finite_f32_ast(then_w, &nonneg_lets)
                    && !st.step_lets[w_idx + 1..]
                        .iter()
                        .any(|(_, later_e)| expr_uses_sym(later_e, w_name))
                {
                    let mut all_nonneg_after = nonneg_lets.clone();
                    for (ln, le) in &st.step_lets[w_idx + 1..] {
                        if is_nonneg_finite_f32_ast(le, &all_nonneg_after) {
                            all_nonneg_after.insert(ln.clone());
                        } else {
                            all_nonneg_after.remove(ln);
                        }
                    }
                    let all_next_ok = st.accs.iter().zip(st.step_next.iter()).all(|(av, (_, ne))| {
                        match match_acc_add_w_term(&av.name, w_name, ne) {
                            Some(None) => true,
                            Some(Some(factor)) => is_nonneg_finite_f32_ast(factor, &all_nonneg_after),
                            None => false,
                        }
                    });
                    if all_next_ok {
                        return Some((c.as_ref(), w_idx, Some((w_idx, then_w.as_ref())), None));
                    }
                }
            }
            if is_nonneg_finite_f32_ast(we, &nonneg_lets) {
                nonneg_lets.insert(w_name.clone());
            } else {
                nonneg_lets.remove(w_name);
            }
        }
    }
    None
}

pub fn lower_stencil2d_for_mlir(
    tbl: &TableSpec,
    st: &Stencil2dSpec,
    contract_fma: bool,
    sin_approx: SinApproxMode,
) -> Result<LoweredStencil2d, String> {
    let (ref w_param, ref h_param) = tbl
        .grid_2d
        .as_ref()
        .ok_or_else(|| format!("table `{}` missing `(grid <w> <h>)` for `stencil_2d`", tbl.name))?;

    let mut locals: HashMap<String, IrType> = HashMap::new();
    let radius_expr = lower_expr_with_locals_for_mlir(
        tbl,
        &st.radius_expr,
        Some(IrType::I32),
        contract_fma,
        sin_approx,
        &locals,
        false,
    )?;
    let radius_expr = coerce_to_type(radius_expr, IrType::I32);
    let mut rad_syms = Vec::new();
    st.radius_expr.collect_columns_scoped(&[], &mut rad_syms);
    let radius_is_uniform = !rad_syms
        .iter()
        .any(|sym| sym == &tbl.key_name || tbl.find_column(sym).is_some());

    let mut states = Vec::with_capacity(st.states.len());
    for sv in &st.states {
        let ir_ty = IrType::from_scalar(sv.ty)?;
        let init_low = lower_expr_with_locals_for_mlir(
            tbl,
            &sv.init,
            Some(ir_ty),
            contract_fma,
            sin_approx,
            &locals,
            false,
        )?;
        let init_low = coerce_to_type(init_low, ir_ty);
        locals.insert(sv.name.clone(), ir_ty);
        states.push((sv.name.clone(), ir_ty, init_low));
    }

    let mut pass_locals = locals.clone();
    if let Some(ref pv) = st.pass_var {
        pass_locals.insert(pv.clone(), IrType::I32);
    }

    let mut accs = Vec::with_capacity(st.accs.len());
    for av in &st.accs {
        let ir_ty = IrType::from_scalar(av.ty)?;
        let init_low = lower_expr_with_locals_for_mlir(
            tbl,
            &av.init,
            Some(ir_ty),
            contract_fma,
            sin_approx,
            &pass_locals,
            false,
        )?;
        accs.push((av.name.clone(), ir_ty, coerce_to_type(init_low, ir_ty)));
    }
    let mut acc_locals = pass_locals.clone();
    for (an, aty, _) in &accs {
        acc_locals.insert(an.clone(), *aty);
    }

    let nb_names = st.neighbor_columns();
    let mut nb_cols = Vec::with_capacity(nb_names.len());
    for nn in nb_names {
        let cs = tbl
            .find_column(&nn)
            .ok_or_else(|| format!("unknown neighbor column `{nn}`"))?;
        nb_cols.push((nn, IrType::from_scalar(cs.ty)?));
    }

    let mut uniform_let_names: Vec<String> = tbl.params.iter().map(|p| p.name.clone()).collect();
    uniform_let_names.push("dx".to_string());
    uniform_let_names.push("dy".to_string());
    if let Some(ref pv) = st.pass_var {
        if !uniform_let_names.iter().any(|u| u == pv) {
            uniform_let_names.push(pv.clone());
        }
    }
    for sv in &st.states {
        uniform_let_names.retain(|u| u != &sv.name);
    }
    for av in &st.accs {
        uniform_let_names.retain(|u| u != &av.name);
    }
    let mut uniform_before: Vec<Vec<String>> = Vec::with_capacity(st.step_lets.len());
    let mut tap_uniform_lets = Vec::with_capacity(st.step_lets.len());
    for (ln, le) in &st.step_lets {
        uniform_before.push(uniform_let_names.clone());
        let is_unif = is_tap_uniform_ast(le, &uniform_let_names);
        if is_unif {
            if !uniform_let_names.iter().any(|u| u == ln) {
                uniform_let_names.push(ln.clone());
            }
        } else {
            uniform_let_names.retain(|u| u != ln);
        }
        tap_uniform_lets.push(is_unif);
    }

    let (tap_active_cond, pre_cond_let_count, let_override, next_overrides) =
        if let Some((cond_ast, pre_cnt, l_ov, n_ov)) =
            detect_tap_active_cond(st, &uniform_before, &uniform_let_names)
        {
            let mut cond_locals = acc_locals.clone();
            cond_locals.insert("dx".to_string(), IrType::I32);
            cond_locals.insert("dy".to_string(), IrType::I32);
            for (li, (ln, le)) in st.step_lets.iter().enumerate() {
                if li < pre_cnt && tap_uniform_lets[li] {
                    let tmp = lower_expr_with_locals_for_mlir(
                        tbl,
                        le,
                        None,
                        contract_fma,
                        sin_approx,
                        &cond_locals,
                        true,
                    )?;
                    cond_locals.insert(ln.clone(), tmp.ty());
                }
            }
            let cond_low = lower_expr_with_locals_for_mlir(
                tbl,
                cond_ast,
                Some(IrType::Bool),
                contract_fma,
                sin_approx,
                &cond_locals,
                false,
            )?;
            (Some(coerce_to_type(cond_low, IrType::Bool)), pre_cnt, l_ov, n_ov)
        } else {
            (None, 0, None, None)
        };

    let mut step_locals = acc_locals.clone();
    step_locals.insert("dx".to_string(), IrType::I32);
    step_locals.insert("dy".to_string(), IrType::I32);

    let mut step_lets = Vec::with_capacity(st.step_lets.len());
    for (li, (ln, le)) in st.step_lets.iter().enumerate() {
        let src_expr = match let_override {
            Some((ov_idx, ov_e)) if ov_idx == li => ov_e,
            _ => le,
        };
        let low = lower_expr_with_locals_for_mlir(
            tbl,
            src_expr,
            None,
            contract_fma,
            sin_approx,
            &step_locals,
            true,
        )?;
        let lty = low.ty();
        step_locals.insert(ln.clone(), lty);
        step_lets.push((ln.clone(), lty, low));
    }

    let mut step_next = Vec::with_capacity(st.step_next.len());
    for (ai, ((an, aty, _), (_, ne))) in accs.iter().zip(st.step_next.iter()).enumerate() {
        let src_expr = next_overrides
            .as_ref()
            .map(|v| v[ai])
            .unwrap_or(ne);
        let low = lower_expr_with_locals_for_mlir(
            tbl,
            src_expr,
            Some(*aty),
            contract_fma,
            sin_approx,
            &step_locals,
            true,
        )?;
        step_next.push((an.clone(), *aty, coerce_to_type(low, *aty)));
    }

    let mut after_pass = Vec::with_capacity(st.after_pass.len());
    for ((sn, sty, _), (_, ae)) in states.iter().zip(st.after_pass.iter()) {
        let low = lower_expr_with_locals_for_mlir(
            tbl,
            ae,
            Some(*sty),
            contract_fma,
            sin_approx,
            &acc_locals,
            false,
        )?;
        after_pass.push((sn.clone(), *sty, coerce_to_type(low, *sty)));
    }

    let commit_locals = if st.passes == 1 && st.after_pass.is_empty() {
        let mut m = locals;
        for (an, aty, _) in &accs {
            m.insert(an.clone(), *aty);
        }
        m
    } else {
        locals
    };

    let mut commits = Vec::with_capacity(st.commits.len());
    for (dst_col, ce) in &st.commits {
        let cs = tbl
            .find_column(dst_col)
            .ok_or_else(|| format!("unknown commit column `{dst_col}`"))?;
        let dty = IrType::from_scalar(cs.ty)?;
        let low = lower_expr_with_locals_for_mlir(
            tbl,
            ce,
            Some(dty),
            contract_fma,
            sin_approx,
            &commit_locals,
            false,
        )?;
        commits.push((dst_col.clone(), dty, wrap_narrow_store(coerce_to_type(low, dty), cs.ty)));
    }

    let mut raw_syms = Vec::new();
    st.collect_symbols(&mut raw_syms);
    let center_cols: Vec<String> = raw_syms.into_iter().filter(|s| tbl.find_column(s).is_some()).collect();

    Ok(LoweredStencil2d {
        axis: st.axis,
        max_radius: st.max_radius,
        radius_expr,
        radius_is_uniform,
        border: st.border,
        passes: st.passes,
        pass_var: st.pass_var.clone(),
        width_param: w_param.clone(),
        height_param: h_param.clone(),
        center_cols,
        nb_cols,
        tap_uniform_lets,
        tap_active_cond,
        pre_cond_let_count,
        states,
        accs,
        step_lets,
        step_next,
        after_pass,
        commits,
    })
}

fn emit_mlir_border_i32(
    out: &mut String,
    indent: &str,
    tag: &str,
    coord_i32: &str,
    dim_i32: &str,
    border: StencilBorder,
) -> String {
    let mode = match border {
        StencilBorder::Reflect101 => erminea_spec::LookupMode::Reflect101,
        StencilBorder::Clamp | StencilBorder::Zero => erminea_spec::LookupMode::Clamp,
    };
    crate::codegen::emit_bounded_coord_scalar(out, indent, tag, coord_i32, dim_i32, mode)
}

struct TapLutPlan {
    cond_memref: Option<String>,
    let_memrefs: Vec<Option<(String, IrType)>>,
    span_x: String,
    max_taps: usize,
}

#[allow(clippy::too_many_arguments)]
fn emit_mlir_stencil_point(
    out: &mut String,
    indent: &str,
    tag: &str,
    lanes: Option<usize>,
    cap_dim: &str,
    storage_attr: &str,
    hot_cols: &[HotColPlan],
    st: &LoweredStencil2d,
    base_env: &HashMap<String, String>,
    scalar_base_env: Option<&HashMap<String, String>>,
    tap_lut: Option<&TapLutPlan>,
    center_idx: &str,
    x_i32: &str,
    y_i32: &str,
    w_i32: &str,
    h_i32: &str,
    interior_x_in_bounds: bool,
) -> Result<(), String> {
    let memref_ty = |elem: &str| -> String {
        if storage_attr.is_empty() {
            format!("memref<{cap_dim}x{elem}>")
        } else {
            format!("memref<{cap_dim}x{elem}, {storage_attr}>")
        }
    };
    let is_spirv = !storage_attr.is_empty();
    let mk_em = |em_lanes: Option<usize>, em_indent: &str| -> SsaEmitter {
        let mut e = match em_lanes {
            Some(l) => SsaEmitter::new_vector(l, em_indent),
            None => SsaEmitter::new_scalar(em_indent),
        };
        e.set_memref_ctx(cap_dim, is_spirv);
        e.set_row_idx(center_idx);
        e
    };
    let val_ty = |ty: IrType| -> String {
        match lanes {
            Some(l) => ty.mlir_vec(l),
            None => ty.mlir_scalar().to_string(),
        }
    };

    let mut env = base_env.clone();
    for col in hot_cols.iter().filter(|c| st.center_cols.contains(&c.name)) {
        let st_elem = col.ir_ty.mlir_storage_scalar();
        let mty = memref_ty(st_elem);
        let reg = format!("%{tag}_cen_{}", col.name);
        if let Some(l) = lanes {
            let vty = format!("vector<{l}x{st_elem}>");
            if col.ir_ty == IrType::Bool {
                let raw = format!("%{tag}_cen_r_{}", col.name);
                let z = format!("%{tag}_cen_z_{}", col.name);
                let _ = writeln!(out, "{indent}{raw} = vector.load %col_{}[{center_idx}] : {mty}, {vty}", col.name);
                let _ = writeln!(out, "{indent}{z} = arith.constant dense<0> : {vty}");
                let _ = writeln!(out, "{indent}{reg} = arith.cmpi ne, {raw}, {z} : {vty}");
            } else {
                let _ = writeln!(
                    out,
                    "{indent}{reg} = vector.load %col_{}[{center_idx}] : {mty}, {vty}",
                    col.name
                );
            }
        } else if col.ir_ty == IrType::Bool {
            let raw = format!("%{tag}_cen_r_{}", col.name);
            let z = format!("%{tag}_cen_z_{}", col.name);
            let _ = writeln!(out, "{indent}{raw} = memref.load %col_{}[{center_idx}] : {mty}", col.name);
            let _ = writeln!(out, "{indent}{z} = arith.constant 0 : i32");
            let _ = writeln!(out, "{indent}{reg} = arith.cmpi ne, {raw}, {z} : i32");
        } else {
            let _ = writeln!(
                out,
                "{indent}{reg} = memref.load %col_{}[{center_idx}] : {mty}",
                col.name
            );
        }
        env.insert(col.name.clone(), reg);
    }

    let r_i32 = {
        let mut rad_em = mk_em(lanes, indent);
        rad_em.set_prefix(&format!("{tag}_r_"));
        let r_raw = rad_em.emit_expr(&st.radius_expr, &env)?;
        out.push_str(&rad_em.buf);
        let r_s = if let Some(l) = lanes {
            let ex = format!("%{tag}_rad_s");
            let _ = writeln!(
                out,
                "{indent}{ex} = vector.extract {r_raw}[0] : i32 from vector<{l}xi32>"
            );
            ex
        } else {
            r_raw
        };
        let z = format!("%{tag}_rz");
        let mx = format!("%{tag}_rmx");
        let lt0 = format!("%{tag}_rlt0");
        let c0 = format!("%{tag}_rcl0");
        let gt = format!("%{tag}_rgt");
        let rc = format!("%{tag}_rcl");
        let _ = writeln!(out, "{indent}{z} = arith.constant 0 : i32");
        let _ = writeln!(out, "{indent}{mx} = arith.constant {} : i32", st.max_radius);
        let _ = writeln!(out, "{indent}{lt0} = arith.cmpi slt, {r_s}, {z} : i32");
        let _ = writeln!(out, "{indent}{c0} = arith.select {lt0}, {z}, {r_s} : i32");
        let _ = writeln!(out, "{indent}{gt} = arith.cmpi sgt, {c0}, {mx} : i32");
        let _ = writeln!(out, "{indent}{rc} = arith.select {gt}, {mx}, {c0} : i32");
        rc
    };

    let ry_i32 = match st.axis {
        StencilAxis::XY | StencilAxis::Y => r_i32.clone(),
        StencilAxis::X => {
            let r0 = format!("%{tag}_ry0");
            let _ = writeln!(out, "{indent}{r0} = arith.constant 0 : i32");
            r0
        }
    };
    let rx_i32 = match st.axis {
        StencilAxis::XY | StencilAxis::X => r_i32,
        StencilAxis::Y => {
            let r0 = format!("%{tag}_rx0");
            let _ = writeln!(out, "{indent}{r0} = arith.constant 0 : i32");
            r0
        }
    };

    let c0_idx = format!("%{tag}_idx0");
    let c1_idx = format!("%{tag}_idx1");
    let c1_i32 = format!("%{tag}_one_i");
    let c2_i32 = format!("%{tag}_two_i");
    let span_y_i32 = format!("%{tag}_spy_i");
    let span_x_i32 = format!("%{tag}_spx_i");
    let span_y = format!("%{tag}_spy");
    let span_x = format!("%{tag}_spx");
    let _ = writeln!(out, "{indent}{c0_idx} = arith.constant 0 : index");
    let _ = writeln!(out, "{indent}{c1_idx} = arith.constant 1 : index");
    let _ = writeln!(out, "{indent}{c1_i32} = arith.constant 1 : i32");
    let _ = writeln!(out, "{indent}{c2_i32} = arith.constant 2 : i32");
    let _ = writeln!(out, "{indent}%{tag}_2ry = arith.muli {ry_i32}, {c2_i32} : i32");
    let _ = writeln!(out, "{indent}{span_y_i32} = arith.addi %{tag}_2ry, {c1_i32} : i32");
    let _ = writeln!(out, "{indent}%{tag}_2rx = arith.muli {rx_i32}, {c2_i32} : i32");
    let _ = writeln!(out, "{indent}{span_x_i32} = arith.addi %{tag}_2rx, {c1_i32} : i32");
    let _ = writeln!(out, "{indent}{span_y} = arith.index_cast {span_y_i32} : i32 to index");
    let _ = writeln!(out, "{indent}{span_x} = arith.index_cast {span_x_i32} : i32 to index");

    let mut state_init_regs = Vec::with_capacity(st.states.len());
    {
        let mut st_em = mk_em(lanes, indent);
        st_em.set_prefix(&format!("{tag}_si_"));
        for (sn, _, se) in &st.states {
            let r = st_em.emit_expr(se, &env)?;
            env.insert(sn.clone(), r.clone());
            state_init_regs.push(r);
        }
        out.push_str(&st_em.buf);
    }

    let multi_pass = st.passes > 1 || !st.after_pass.is_empty();
    if !multi_pass {
        if let Some(ref pv) = st.pass_var {
            let p0 = format!("%{tag}_p0_i32");
            let _ = writeln!(out, "{indent}{p0} = arith.constant 0 : i32");
            let pv_reg = if let Some(l) = lanes {
                let pb = format!("%{tag}_p0_vec");
                let _ = writeln!(
                    out,
                    "{indent}{pb} = vector.broadcast {p0} : i32 to vector<{l}xi32>"
                );
                pb
            } else {
                p0
            };
            env.insert(pv.clone(), pv_reg);
        }
    }
    let pass_indent = if multi_pass {
        format!("{indent}  ")
    } else {
        indent.to_string()
    };

    if multi_pass {
        let c_passes = format!("%{tag}_cpasses");
        let _ = writeln!(out, "{indent}{c_passes} = arith.constant {} : index", st.passes);
        if st.states.is_empty() {
            let _ = writeln!(
                out,
                "{indent}scf.for %{tag}_p = {c0_idx} to {c_passes} step {c1_idx} {{"
            );
        } else {
            let lhs = if st.states.len() == 1 {
                format!("%{tag}_st_fin")
            } else {
                format!("%{tag}_st_fin:{}", st.states.len())
            };
            let iter_b: Vec<String> = st
                .states
                .iter()
                .enumerate()
                .map(|(i, _)| format!("%{tag}_st_cur_{i} = {}", state_init_regs[i]))
                .collect();
            let ret_t: Vec<String> = st.states.iter().map(|(_, t, _)| val_ty(*t)).collect();
            let _ = writeln!(
                out,
                "{indent}{lhs} = scf.for %{tag}_p = {c0_idx} to {c_passes} step {c1_idx} iter_args({}) -> ({}) {{",
                iter_b.join(", "),
                ret_t.join(", ")
            );
            for (i, (sn, _, _)) in st.states.iter().enumerate() {
                env.insert(sn.clone(), format!("%{tag}_st_cur_{i}"));
            }
        }
        if let Some(ref pv) = st.pass_var {
            let pi = format!("%{tag}_pi32");
            let _ = writeln!(
                out,
                "{pass_indent}{pi} = arith.index_cast %{tag}_p : index to i32"
            );
            let pv_reg = if let Some(l) = lanes {
                let pb = format!("%{tag}_pvec");
                let _ = writeln!(
                    out,
                    "{pass_indent}{pb} = vector.broadcast {pi} : i32 to vector<{l}xi32>"
                );
                pb
            } else {
                pi
            };
            env.insert(pv.clone(), pv_reg);
        }
    }

    let mut acc_init_regs = Vec::with_capacity(st.accs.len());
    {
        let mut ac_em = mk_em(lanes, &pass_indent);
        ac_em.set_prefix(&format!("{tag}_ai_"));
        for (_, _, ae) in &st.accs {
            let r = ac_em.emit_expr(ae, &env)?;
            acc_init_regs.push(r);
        }
        out.push_str(&ac_em.buf);
    }

    let acc_tys: Vec<String> = st.accs.iter().map(|(_, t, _)| val_ty(*t)).collect();
    let acc_ty_list = acc_tys.join(", ");
    let dy_lhs = if st.accs.len() == 1 {
        format!("%{tag}_ay_res")
    } else {
        format!("%{tag}_ay_res:{}", st.accs.len())
    };
    let dy_iter: Vec<String> = st
        .accs
        .iter()
        .enumerate()
        .map(|(i, _)| format!("%{tag}_ay_{i} = {}", acc_init_regs[i]))
        .collect();
    let _ = writeln!(
        out,
        "{pass_indent}{dy_lhs} = scf.for %{tag}_dyu = {c0_idx} to {span_y} step {c1_idx} iter_args({}) -> ({acc_ty_list}) {{",
        dy_iter.join(", ")
    );
    let dy_indent = format!("{pass_indent}  ");
    let _ = writeln!(
        out,
        "{dy_indent}%{tag}_dyu_i = arith.index_cast %{tag}_dyu : index to i32"
    );
    let _ = writeln!(
        out,
        "{dy_indent}%{tag}_dy_i = arith.subi %{tag}_dyu_i, {ry_i32} : i32"
    );
    let _ = writeln!(
        out,
        "{dy_indent}%{tag}_yc = arith.addi {y_i32}, %{tag}_dy_i : i32"
    );
    let y_nb_i32 = emit_mlir_border_i32(
        out,
        &dy_indent,
        &format!("{tag}_by"),
        &format!("%{tag}_yc"),
        h_i32,
        st.border,
    );
    let _ = writeln!(
        out,
        "{dy_indent}%{tag}_row_off_i = arith.muli {y_nb_i32}, {w_i32} : i32"
    );
    if st.border == StencilBorder::Zero {
        let _ = writeln!(out, "{dy_indent}%{tag}_z0y = arith.constant 0 : i32");
        let _ = writeln!(
            out,
            "{dy_indent}%{tag}_yge0 = arith.cmpi sge, %{tag}_yc, %{tag}_z0y : i32"
        );
        let _ = writeln!(
            out,
            "{dy_indent}%{tag}_ylth = arith.cmpi slt, %{tag}_yc, {h_i32} : i32"
        );
        let _ = writeln!(
            out,
            "{dy_indent}%{tag}_yin = arith.andi %{tag}_yge0, %{tag}_ylth : i1"
        );
    }
    let dy_env_reg = if let Some(l) = lanes {
        let r = format!("%{tag}_dy_v");
        let _ = writeln!(
            out,
            "{dy_indent}{r} = vector.broadcast %{tag}_dy_i : i32 to vector<{l}xi32>"
        );
        r
    } else {
        format!("%{tag}_dy_i")
    };
    let tap_row_off = tap_lut.map(|lut| {
        let r = format!("%{tag}_tap_row");
        let _ = writeln!(
            out,
            "{dy_indent}{r} = arith.muli %{tag}_dyu, {} : index",
            lut.span_x
        );
        r
    });

    let dx_lhs = if st.accs.len() == 1 {
        format!("%{tag}_ax_res")
    } else {
        format!("%{tag}_ax_res:{}", st.accs.len())
    };
    let dx_iter: Vec<String> = (0..st.accs.len())
        .map(|i| format!("%{tag}_ax_{i} = %{tag}_ay_{i}"))
        .collect();
    let _ = writeln!(
        out,
        "{dy_indent}{dx_lhs} = scf.for %{tag}_dxu = {c0_idx} to {span_x} step {c1_idx} iter_args({}) -> ({acc_ty_list}) {{",
        dx_iter.join(", ")
    );
    let dx_indent = format!("{dy_indent}  ");
    let _ = writeln!(
        out,
        "{dx_indent}%{tag}_dxu_i = arith.index_cast %{tag}_dxu : index to i32"
    );
    let _ = writeln!(
        out,
        "{dx_indent}%{tag}_dx_i = arith.subi %{tag}_dxu_i, {rx_i32} : i32"
    );
    let _ = writeln!(
        out,
        "{dx_indent}%{tag}_xc = arith.addi {x_i32}, %{tag}_dx_i : i32"
    );

    let mut step_env = env.clone();
    step_env.insert("dy".to_string(), dy_env_reg);
    let dx_env_reg = if let Some(l) = lanes {
        let r = format!("%{tag}_dx_v");
        let _ = writeln!(
            out,
            "{dx_indent}{r} = vector.broadcast %{tag}_dx_i : i32 to vector<{l}xi32>"
        );
        r
    } else {
        format!("%{tag}_dx_i")
    };
    step_env.insert("dx".to_string(), dx_env_reg);
    for (i, (an, _, _)) in st.accs.iter().enumerate() {
        step_env.insert(an.clone(), format!("%{tag}_ax_{i}"));
    }

    let mut scalar_step_env: Option<HashMap<String, String>> = scalar_base_env.map(|sb| {
        let mut m = sb.clone();
        m.insert("dy".to_string(), format!("%{tag}_dy_i"));
        m.insert("dx".to_string(), format!("%{tag}_dx_i"));
        if let Some(ref pv) = st.pass_var {
            m.insert(
                pv.clone(),
                if multi_pass {
                    format!("%{tag}_pi32")
                } else {
                    format!("%{tag}_p0_i32")
                },
            );
        }
        m
    });

    let tap_flat_reg = tap_row_off.as_ref().map(|row_off| {
        let r = format!("%{tag}_tap_flat");
        let _ = writeln!(out, "{dx_indent}{r} = arith.addi {row_off}, %{tag}_dxu : index");
        r
    });

    let emit_tap_uniform_val = |out: &mut String,
                                em_ind: &str,
                                li: usize,
                                ln: &str,
                                lty: IrType,
                                le: &LoweredExpr,
                                s_env: &mut HashMap<String, String>,
                                v_env: &mut HashMap<String, String>|
     -> Result<(), String> {
        let sr = if let (Some(lut), Some(flat)) = (tap_lut, tap_flat_reg.as_ref()) {
            let (mem_name, mem_ty) = lut.let_memrefs[li]
                .as_ref()
                .ok_or_else(|| format!("missing tap LUT for uniform let `{ln}`"))?;
            let st_elem = mem_ty.mlir_storage_scalar();
            let raw = format!("%{tag}_tl_{li}");
            let _ = writeln!(
                out,
                "{em_ind}{raw} = memref.load {mem_name}[{flat}] : memref<{}x{st_elem}>",
                lut.max_taps
            );
            if *mem_ty == IrType::Bool {
                let z = format!("%{tag}_tlz_{li}");
                let b = format!("%{tag}_tlb_{li}");
                let _ = writeln!(out, "{em_ind}{z} = arith.constant 0 : i32");
                let _ = writeln!(out, "{em_ind}{b} = arith.cmpi ne, {raw}, {z} : i32");
                b
            } else {
                raw
            }
        } else {
            let mut sc_em = mk_em(None, em_ind);
            sc_em.set_prefix(&format!("{tag}_stu_{li}_"));
            let r = sc_em.emit_expr(le, s_env)?;
            out.push_str(&sc_em.buf);
            r
        };
        s_env.insert(ln.to_string(), sr.clone());
        if let Some(l) = lanes {
            let bc = format!("%{tag}_stubc_{li}");
            let _ = writeln!(
                out,
                "{em_ind}{bc} = vector.broadcast {sr} : {} to {}",
                lty.mlir_scalar(),
                lty.mlir_vec(l)
            );
            v_env.insert(ln.to_string(), bc);
        } else {
            v_env.insert(ln.to_string(), sr);
        }
        Ok(())
    };

    let pre_emit_limit = if st.tap_active_cond.is_some() {
        st.pre_cond_let_count
    } else {
        0
    };
    if pre_emit_limit > 0 {
        if let Some(ref mut s_env) = scalar_step_env {
            for li in 0..pre_emit_limit.min(st.step_lets.len()) {
                if st.tap_uniform_lets.get(li).copied().unwrap_or(false) {
                    let (ln, lty, le) = &st.step_lets[li];
                    emit_tap_uniform_val(out, &dx_indent, li, ln, *lty, le, s_env, &mut step_env)?;
                }
            }
        }
    }

    let has_tap_cond = st.tap_active_cond.is_some();
    let active_indent = if let Some(ref cond_expr) = st.tap_active_cond {
        let cond_reg = if let (Some(lut), Some(flat)) = (tap_lut, tap_flat_reg.as_ref()) {
            let mem_name = lut
                .cond_memref
                .as_ref()
                .ok_or_else(|| "missing tap condition LUT".to_string())?;
            let raw = format!("%{tag}_tcr");
            let z = format!("%{tag}_tcz");
            let b = format!("%{tag}_tap_ok");
            let _ = writeln!(
                out,
                "{dx_indent}{raw} = memref.load {mem_name}[{flat}] : memref<{}xi32>",
                lut.max_taps
            );
            let _ = writeln!(out, "{dx_indent}{z} = arith.constant 0 : i32");
            let _ = writeln!(out, "{dx_indent}{b} = arith.cmpi ne, {raw}, {z} : i32");
            b
        } else {
            let s_env = scalar_step_env
                .as_ref()
                .ok_or_else(|| "tap_active_cond requires scalar_base_env".to_string())?;
            let mut c_em = mk_em(None, &dx_indent);
            c_em.set_prefix(&format!("{tag}_tc_"));
            let r = c_em.emit_expr(cond_expr, s_env)?;
            out.push_str(&c_em.buf);
            r
        };
        let tap_lhs = if st.accs.len() == 1 {
            format!("%{tag}_tap_res")
        } else {
            format!("%{tag}_tap_res:{}", st.accs.len())
        };
        let _ = writeln!(
            out,
            "{dx_indent}{tap_lhs} = scf.if {cond_reg} -> ({acc_ty_list}) {{"
        );
        format!("{dx_indent}  ")
    } else {
        dx_indent.clone()
    };

    if interior_x_in_bounds {
        let _ = writeln!(
            out,
            "{active_indent}%{tag}_nb_i32 = arith.addi %{tag}_row_off_i, %{tag}_xc : i32"
        );
        let _ = writeln!(
            out,
            "{active_indent}%{tag}_nb_idx = arith.index_cast %{tag}_nb_i32 : i32 to index"
        );
        for (nb_i, (nb_col, nb_ty)) in st.nb_cols.iter().enumerate() {
            let elem = nb_ty.mlir_storage_scalar();
            let mty = memref_ty(elem);
            let v_ty = val_ty(*nb_ty);
            let st_vty = match lanes {
                Some(l) => format!("vector<{l}x{elem}>"),
                None => elem.to_string(),
            };
            let nb_reg = format!("%{tag}_nb_{nb_col}");
            if st.border == StencilBorder::Zero {
                let z_lit = if *nb_ty == IrType::F32 { "0.000000000e+00" } else { "0" };
                let _ = writeln!(out, "{active_indent}{nb_reg} = scf.if %{tag}_yin -> ({v_ty}) {{");
                if lanes.is_some() {
                    let _ = writeln!(
                        out,
                        "{active_indent}  %{tag}_ld_{nb_i} = vector.load %col_{nb_col}[%{tag}_nb_idx] : {mty}, {st_vty}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{active_indent}  %{tag}_ld_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                    );
                }
                if *nb_ty == IrType::Bool {
                    let z_c = if lanes.is_some() { format!("dense<0> : {st_vty}") } else { "0 : i32".to_string() };
                    let _ = writeln!(out, "{active_indent}  %{tag}_lz_{nb_i} = arith.constant {z_c}");
                    let _ = writeln!(out, "{active_indent}  %{tag}_lb_{nb_i} = arith.cmpi ne, %{tag}_ld_{nb_i}, %{tag}_lz_{nb_i} : {st_vty}");
                    let _ = writeln!(out, "{active_indent}  scf.yield %{tag}_lb_{nb_i} : {v_ty}");
                } else {
                    let _ = writeln!(out, "{active_indent}  scf.yield %{tag}_ld_{nb_i} : {v_ty}");
                }
                let _ = writeln!(out, "{active_indent}}} else {{");
                if lanes.is_some() {
                    let _ = writeln!(
                        out,
                        "{active_indent}  %{tag}_zv_{nb_i} = arith.constant dense<{z_lit}> : {v_ty}"
                    );
                } else {
                    let _ = writeln!(out, "{active_indent}  %{tag}_zv_{nb_i} = arith.constant {z_lit} : {v_ty}");
                }
                let _ = writeln!(out, "{active_indent}  scf.yield %{tag}_zv_{nb_i} : {v_ty}");
                let _ = writeln!(out, "{active_indent}}}");
            } else if lanes.is_some() {
                if *nb_ty == IrType::Bool {
                    let _ = writeln!(out, "{active_indent}%{tag}_nbr_{nb_i} = vector.load %col_{nb_col}[%{tag}_nb_idx] : {mty}, {st_vty}");
                    let _ = writeln!(out, "{active_indent}%{tag}_nbz_{nb_i} = arith.constant dense<0> : {st_vty}");
                    let _ = writeln!(out, "{active_indent}{nb_reg} = arith.cmpi ne, %{tag}_nbr_{nb_i}, %{tag}_nbz_{nb_i} : {st_vty}");
                } else {
                    let _ = writeln!(
                        out,
                        "{active_indent}{nb_reg} = vector.load %col_{nb_col}[%{tag}_nb_idx] : {mty}, {v_ty}"
                    );
                }
            } else if *nb_ty == IrType::Bool {
                let _ = writeln!(out, "{active_indent}%{tag}_nbr_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}");
                let _ = writeln!(out, "{active_indent}%{tag}_nbz_{nb_i} = arith.constant 0 : i32");
                let _ = writeln!(out, "{active_indent}{nb_reg} = arith.cmpi ne, %{tag}_nbr_{nb_i}, %{tag}_nbz_{nb_i} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "{active_indent}{nb_reg} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                );
            }
            step_env.insert(format!("__nb__{nb_col}"), nb_reg);
        }
    } else {
        let x_nb_i32 = emit_mlir_border_i32(
            out,
            &active_indent,
            &format!("{tag}_bx"),
            &format!("%{tag}_xc"),
            w_i32,
            st.border,
        );
        let _ = writeln!(
            out,
            "{active_indent}%{tag}_nb_i32 = arith.addi %{tag}_row_off_i, {x_nb_i32} : i32"
        );
        let _ = writeln!(
            out,
            "{active_indent}%{tag}_nb_idx = arith.index_cast %{tag}_nb_i32 : i32 to index"
        );
        if st.border == StencilBorder::Zero {
            let _ = writeln!(out, "{active_indent}%{tag}_z0x = arith.constant 0 : i32");
            let _ = writeln!(
                out,
                "{active_indent}%{tag}_xge0 = arith.cmpi sge, %{tag}_xc, %{tag}_z0x : i32"
            );
            let _ = writeln!(
                out,
                "{active_indent}%{tag}_xltw = arith.cmpi slt, %{tag}_xc, {w_i32} : i32"
            );
            let _ = writeln!(
                out,
                "{active_indent}%{tag}_xin = arith.andi %{tag}_xge0, %{tag}_xltw : i1"
            );
            let _ = writeln!(
                out,
                "{active_indent}%{tag}_xyin = arith.andi %{tag}_yin, %{tag}_xin : i1"
            );
        }
        for (nb_i, (nb_col, nb_ty)) in st.nb_cols.iter().enumerate() {
            let elem = nb_ty.mlir_storage_scalar();
            let val_e = nb_ty.mlir_scalar();
            let mty = memref_ty(elem);
            let nb_reg = format!("%{tag}_nb_{nb_col}");
            if st.border == StencilBorder::Zero {
                let z_lit = if *nb_ty == IrType::F32 { "0.000000000e+00" } else { "0" };
                let _ = writeln!(out, "{active_indent}{nb_reg} = scf.if %{tag}_xyin -> ({val_e}) {{");
                let _ = writeln!(
                    out,
                    "{active_indent}  %{tag}_ld_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                );
                if *nb_ty == IrType::Bool {
                    let _ = writeln!(out, "{active_indent}  %{tag}_lz_{nb_i} = arith.constant 0 : i32");
                    let _ = writeln!(out, "{active_indent}  %{tag}_lb_{nb_i} = arith.cmpi ne, %{tag}_ld_{nb_i}, %{tag}_lz_{nb_i} : i32");
                    let _ = writeln!(out, "{active_indent}  scf.yield %{tag}_lb_{nb_i} : {val_e}");
                } else {
                    let _ = writeln!(out, "{active_indent}  scf.yield %{tag}_ld_{nb_i} : {val_e}");
                }
                let _ = writeln!(out, "{active_indent}}} else {{");
                let _ = writeln!(out, "{active_indent}  %{tag}_zv_{nb_i} = arith.constant {z_lit} : {val_e}");
                let _ = writeln!(out, "{active_indent}  scf.yield %{tag}_zv_{nb_i} : {val_e}");
                let _ = writeln!(out, "{active_indent}}}");
            } else if *nb_ty == IrType::Bool {
                let _ = writeln!(out, "{active_indent}%{tag}_nbr_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}");
                let _ = writeln!(out, "{active_indent}%{tag}_nbz_{nb_i} = arith.constant 0 : i32");
                let _ = writeln!(out, "{active_indent}{nb_reg} = arith.cmpi ne, %{tag}_nbr_{nb_i}, %{tag}_nbz_{nb_i} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "{active_indent}{nb_reg} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                );
            }
            step_env.insert(format!("__nb__{nb_col}"), nb_reg);
        }
    }

    let mut step_em = mk_em(lanes, &active_indent);
    step_em.set_prefix(&format!("{tag}_st_"));
    for (li, (ln, lty, le)) in st.step_lets.iter().enumerate() {
        let is_unif = st.tap_uniform_lets.get(li).copied().unwrap_or(false);
        if is_unif && li < pre_emit_limit {
            continue;
        }
        if is_unif {
            if let Some(ref mut s_env) = scalar_step_env {
                if lanes.is_some() || tap_lut.is_some() {
                    emit_tap_uniform_val(out, &active_indent, li, ln, *lty, le, s_env, &mut step_env)?;
                    continue;
                }
            }
        }
        let r = step_em.emit_expr(le, &step_env)?;
        step_env.insert(ln.clone(), r);
        if let Some(ref mut s_env) = scalar_step_env {
            s_env.remove(ln);
        }
    }
    let mut next_acc_regs = Vec::with_capacity(st.step_next.len());
    for (_, _, ne) in &st.step_next {
        next_acc_regs.push(step_em.emit_expr(ne, &step_env)?);
    }
    out.push_str(&step_em.buf);
    if has_tap_cond {
        let _ = writeln!(
            out,
            "{active_indent}scf.yield {} : {acc_ty_list}",
            next_acc_regs.join(", ")
        );
        let passthrough: Vec<String> = (0..st.accs.len())
            .map(|i| format!("%{tag}_ax_{i}"))
            .collect();
        let _ = writeln!(out, "{dx_indent}}} else {{");
        let _ = writeln!(
            out,
            "{active_indent}scf.yield {} : {acc_ty_list}",
            passthrough.join(", ")
        );
        let _ = writeln!(out, "{dx_indent}}}");
        let dx_yields_if: Vec<String> = if st.accs.len() == 1 {
            vec![format!("%{tag}_tap_res")]
        } else {
            (0..st.accs.len())
                .map(|i| format!("%{tag}_tap_res#{i}"))
                .collect()
        };
        let _ = writeln!(
            out,
            "{dx_indent}scf.yield {} : {acc_ty_list}",
            dx_yields_if.join(", ")
        );
    } else {
        let _ = writeln!(
            out,
            "{dx_indent}scf.yield {} : {acc_ty_list}",
            next_acc_regs.join(", ")
        );
    }
    let _ = writeln!(out, "{dy_indent}}}");

    let dy_yields: Vec<String> = if st.accs.len() == 1 {
        vec![format!("%{tag}_ax_res")]
    } else {
        (0..st.accs.len())
            .map(|i| format!("%{tag}_ax_res#{i}"))
            .collect()
    };
    let _ = writeln!(
        out,
        "{dy_indent}scf.yield {} : {acc_ty_list}",
        dy_yields.join(", ")
    );
    let _ = writeln!(out, "{pass_indent}}}");

    for (i, (an, _, _)) in st.accs.iter().enumerate() {
        let ar = if st.accs.len() == 1 {
            format!("%{tag}_ay_res")
        } else {
            format!("%{tag}_ay_res#{i}")
        };
        env.insert(an.clone(), ar);
    }

    if multi_pass {
        if !st.states.is_empty() {
            let mut ap_em = mk_em(lanes, &pass_indent);
            ap_em.set_prefix(&format!("{tag}_ap_"));
            let mut next_st_regs = Vec::with_capacity(st.states.len());
            for (i, (sn, _, _)) in st.states.iter().enumerate() {
                if let Some((_, _, ae)) = st.after_pass.iter().find(|(an, _, _)| an == sn) {
                    next_st_regs.push(ap_em.emit_expr(ae, &env)?);
                } else {
                    next_st_regs.push(format!("%{tag}_st_cur_{i}"));
                }
            }
            out.push_str(&ap_em.buf);
            let st_tys: Vec<String> = st.states.iter().map(|(_, t, _)| val_ty(*t)).collect();
            let _ = writeln!(
                out,
                "{pass_indent}scf.yield {} : {}",
                next_st_regs.join(", "),
                st_tys.join(", ")
            );
        }
        let _ = writeln!(out, "{indent}}}");
        for (i, (sn, _, _)) in st.states.iter().enumerate() {
            let sr = if st.states.len() == 1 {
                format!("%{tag}_st_fin")
            } else {
                format!("%{tag}_st_fin#{i}")
            };
            env.insert(sn.clone(), sr);
        }
    }

    let mut cm_em = mk_em(lanes, indent);
    cm_em.set_prefix(&format!("{tag}_cm_"));
    let mut commit_stores = Vec::with_capacity(st.commits.len());
    for (dst_col, dty, ce) in &st.commits {
        let r = cm_em.emit_expr(ce, &env)?;
        commit_stores.push((dst_col.as_str(), *dty, r));
    }
    out.push_str(&cm_em.buf);
    for (dst_col, dty, reg) in commit_stores {
        let elem = dty.mlir_storage_scalar();
        let mty = memref_ty(elem);
        if let Some(l) = lanes {
            let st_vty = format!("vector<{l}x{elem}>");
            let sreg = if dty == IrType::Bool {
                let ext = format!("%{tag}_ext_{dst_col}");
                let _ = writeln!(out, "{indent}{ext} = arith.extui {reg} : vector<{l}xi1> to {st_vty}");
                ext
            } else {
                reg
            };
            let _ = writeln!(
                out,
                "{indent}vector.store {sreg}, %col_{dst_col}[{center_idx}] : {mty}, {st_vty}"
            );
        } else {
            let sreg = if dty == IrType::Bool {
                let ext = format!("%{tag}_ext_{dst_col}");
                let _ = writeln!(out, "{indent}{ext} = arith.extui {reg} : i1 to i32");
                ext
            } else {
                reg
            };
            let _ = writeln!(
                out,
                "{indent}memref.store {sreg}, %col_{dst_col}[{center_idx}] : {mty}"
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn emit_cpu_stencil2d_plan(
    entry_sym: &str,
    cap: usize,
    lanes: usize,
    tile_steps: usize,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    st: &LoweredStencil2d,
) -> Result<String, String> {
    if !(2..=64).contains(&lanes) {
        return Err(format!(
            "CPU SIMD stencil2d lane_width ({lanes}) must be in 2..=64"
        ));
    }
    let cap_dim = if dynamic_capacity {
        "?".to_string()
    } else {
        cap.to_string()
    };
    let mut out = String::new();
    crate::codegen::emit_cpu_mlir_func_header(&mut out, entry_sym, &cap_dim, tile_steps, hot_cols, params, dynamic_capacity);
    let _ = writeln!(out, "    %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "    %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "    %c_steps = arith.constant {tile_steps} : index");
    let _ = writeln!(out, "    %c_lanes = arith.constant {lanes} : index");
    let _ = writeln!(out, "    %zero_f = arith.constant {} : f32", fmt_mlir_f32(0.0));

    let mut vec_param_env = HashMap::new();
    let mut scalar_param_env = HashMap::new();
    emit_cpu_params_prolog(
        &mut out,
        "    ",
        params,
        lanes,
        dynamic_capacity,
        &mut vec_param_env,
        &mut scalar_param_env,
    );

    let w_i32 = scalar_param_env
        .get(&st.width_param)
        .cloned()
        .ok_or_else(|| format!("missing grid width param `{}`", st.width_param))?;
    let h_i32 = scalar_param_env
        .get(&st.height_param)
        .cloned()
        .ok_or_else(|| format!("missing grid height param `{}`", st.height_param))?;
    let _ = writeln!(out, "    %w_idx = arith.index_cast {w_i32} : i32 to index");
    let _ = writeln!(out, "    %h_idx = arith.index_cast {h_i32} : i32 to index");
    if dynamic_capacity {
        let c0_name = &hot_cols[0].name;
        let c0_elem = hot_cols[0].ir_ty.mlir_storage_scalar();
        let _ = writeln!(out, "    %c_cap_st = memref.dim %col_{c0_name}, %c0 : memref<?x{c0_elem}>");
        let _ = writeln!(out, "    %c_cap_i32 = arith.index_cast %c_cap_st : index to i32");
    } else {
        let _ = writeln!(out, "    %c_cap_i32 = arith.constant {cap} : i32");
    }
    let _ = writeln!(out, "    %c0_i32_chk = arith.constant 0 : i32");
    let _ = writeln!(out, "    %w_ge_0 = arith.cmpi sgt, {w_i32}, %c0_i32_chk : i32");
    let _ = writeln!(out, "    %h_ge_0 = arith.cmpi sgt, {h_i32}, %c0_i32_chk : i32");
    let _ = writeln!(out, "    %wh_pos = arith.andi %w_ge_0, %h_ge_0 : i1");
    let _ = writeln!(out, "    %w_i64 = arith.extsi {w_i32} : i32 to i64");
    let _ = writeln!(out, "    %h_i64 = arith.extsi {h_i32} : i32 to i64");
    let _ = writeln!(out, "    %wh_i64 = arith.muli %w_i64, %h_i64 : i64");
    let _ = writeln!(out, "    %cap_i64 = arith.extui %c_cap_i32 : i32 to i64");
    let _ = writeln!(out, "    %wh_fit = arith.cmpi sle, %wh_i64, %cap_i64 : i64");
    let _ = writeln!(out, "    %grid_ok = arith.andi %wh_pos, %wh_fit : i1");

    let rx_bound = match st.axis {
        StencilAxis::Y => 0,
        StencilAxis::X | StencilAxis::XY => st.max_radius.max(0),
    };
    if rx_bound == 0 {
        let _ = writeln!(out, "    %c_rx = arith.constant 0 : index");
    } else if st.radius_is_uniform {
        let mut rem = SsaEmitter::new_scalar("    ");
        rem.set_memref_ctx(&cap_dim, false);
        rem.set_prefix("hdr_rx_");
        let r_raw = rem.emit_expr(&st.radius_expr, &scalar_param_env)?;
        out.push_str(&rem.buf);
        let _ = writeln!(out, "    %hdr_rz = arith.constant 0 : i32");
        let _ = writeln!(out, "    %hdr_rmx = arith.constant {rx_bound} : i32");
        let _ = writeln!(out, "    %hdr_rlt = arith.cmpi slt, {r_raw}, %hdr_rz : i32");
        let _ = writeln!(out, "    %hdr_rc0 = arith.select %hdr_rlt, %hdr_rz, {r_raw} : i32");
        let _ = writeln!(out, "    %hdr_rgt = arith.cmpi sgt, %hdr_rc0, %hdr_rmx : i32");
        let _ = writeln!(out, "    %hdr_rcl = arith.select %hdr_rgt, %hdr_rmx, %hdr_rc0 : i32");
        let _ = writeln!(out, "    %c_rx = arith.index_cast %hdr_rcl : i32 to index");
    } else {
        let _ = writeln!(out, "    %c_rx = arith.constant {rx_bound} : index");
    }
    let _ = writeln!(out, "    %w_idx_ok = arith.select %grid_ok, %w_idx, %c0 : index");
    let _ = writeln!(out, "    %h_idx_ok = arith.select %grid_ok, %h_idx, %c0 : index");
    let _ = writeln!(out, "    %w_lt_rx = arith.cmpi ult, %w_idx_ok, %c_rx : index");
    let _ = writeln!(
        out,
        "    %left_end = arith.select %w_lt_rx, %w_idx_ok, %c_rx : index"
    );
    let _ = writeln!(out, "    %w_ge_rx = arith.cmpi uge, %w_idx_ok, %c_rx : index");
    let _ = writeln!(out, "    %w_sub_rx_raw = arith.subi %w_idx_ok, %c_rx : index");
    let _ = writeln!(
        out,
        "    %w_sub_rx = arith.select %w_ge_rx, %w_sub_rx_raw, %c0 : index"
    );
    let _ = writeln!(
        out,
        "    %rl_gt_le = arith.cmpi ugt, %w_sub_rx, %left_end : index"
    );
    let _ = writeln!(
        out,
        "    %right_lim = arith.select %rl_gt_le, %w_sub_rx, %left_end : index"
    );
    let _ = writeln!(out, "    %avail = arith.subi %right_lim, %left_end : index");
    let _ = writeln!(out, "    %rem_l = arith.remui %avail, %c_lanes : index");
    let _ = writeln!(out, "    %vec_span = arith.subi %avail, %rem_l : index");
    if st.radius_is_uniform {
        let _ = writeln!(
            out,
            "    %vec_end = arith.addi %left_end, %vec_span : index"
        );
    } else {
        let _ = writeln!(out, "    %vec_end = arith.addi %left_end, %c0 : index");
    }
    if dynamic_capacity && !params.is_empty() {
        let n_prm = params.len();
        let _ = writeln!(out, "    %p_len_yr = memref.dim %params, %c0 : memref<?xi32>");
        let _ = writeln!(out, "    %c_yr_req = arith.constant {} : index", n_prm + 2);
        let _ = writeln!(out, "    %has_yr = arith.cmpi uge, %p_len_yr, %c_yr_req : index");
        let _ = writeln!(out, "    %y_beg, %y_end = scf.if %has_yr -> (index, index) {{");
        let _ = writeln!(out, "      %c_yb_i = arith.constant {n_prm} : index");
        let _ = writeln!(out, "      %c_ye_i = arith.constant {} : index", n_prm + 1);
        let _ = writeln!(out, "      %yb_r = memref.load %params[%c_yb_i] : memref<?xi32>");
        let _ = writeln!(out, "      %ye_r = memref.load %params[%c_ye_i] : memref<?xi32>");
        let _ = writeln!(out, "      %c0_yi = arith.constant 0 : i32");
        let _ = writeln!(out, "      %h_yi = arith.index_cast %h_idx_ok : index to i32");
        let _ = writeln!(out, "      %yb_lt0 = arith.cmpi slt, %yb_r, %c0_yi : i32");
        let _ = writeln!(out, "      %yb_c0 = arith.select %yb_lt0, %c0_yi, %yb_r : i32");
        let _ = writeln!(out, "      %yb_gth = arith.cmpi sgt, %yb_c0, %h_yi : i32");
        let _ = writeln!(out, "      %yb_cl = arith.select %yb_gth, %h_yi, %yb_c0 : i32");
        let _ = writeln!(out, "      %ye_lt = arith.cmpi slt, %ye_r, %yb_cl : i32");
        let _ = writeln!(out, "      %ye_c0 = arith.select %ye_lt, %yb_cl, %ye_r : i32");
        let _ = writeln!(out, "      %ye_gth = arith.cmpi sgt, %ye_c0, %h_yi : i32");
        let _ = writeln!(out, "      %ye_cl = arith.select %ye_gth, %h_yi, %ye_c0 : i32");
        let _ = writeln!(out, "      %yb_x = arith.index_cast %yb_cl : i32 to index");
        let _ = writeln!(out, "      %ye_x = arith.index_cast %ye_cl : i32 to index");
        let _ = writeln!(out, "      scf.yield %yb_x, %ye_x : index, index");
        let _ = writeln!(out, "    }} else {{");
        let _ = writeln!(out, "      scf.yield %c0, %h_idx_ok : index, index");
        let _ = writeln!(out, "    }}");
    } else {
        let _ = writeln!(out, "    %y_beg = arith.addi %c0, %c0 : index");
        let _ = writeln!(out, "    %y_end = arith.addi %h_idx_ok, %c0 : index");
    }

    let max_r_usize = st.max_radius.max(0) as usize;
    let (max_sy, max_sx) = match st.axis {
        StencilAxis::X => (1usize, 2 * max_r_usize + 1),
        StencilAxis::Y => (2 * max_r_usize + 1, 1usize),
        StencilAxis::XY => (2 * max_r_usize + 1, 2 * max_r_usize + 1),
    };
    let max_taps = max_sy.saturating_mul(max_sx);
    let multi_pass = st.passes > 1 || !st.after_pass.is_empty();
    let use_tap_lut = !multi_pass
        && st.radius_is_uniform
        && max_taps > 0
        && max_taps <= 4096
        && (st.tap_uniform_lets.iter().any(|&u| u) || st.tap_active_cond.is_some());

    let tap_lut_plan = if use_tap_lut {
        let mut cond_memref = None;
        let mut let_memrefs = vec![None; st.step_lets.len()];
        for (li, (_, lty, _)) in st.step_lets.iter().enumerate() {
            if st.tap_uniform_lets.get(li).copied().unwrap_or(false) {
                let mn = format!("%tap_lut_let_{li}");
                let st_elem = lty.mlir_storage_scalar();
                let _ = writeln!(out, "    {mn} = memref.alloca() : memref<{max_taps}x{st_elem}>");
                let_memrefs[li] = Some((mn, *lty));
            }
        }
        if st.tap_active_cond.is_some() {
            let cn = "%tap_lut_cond".to_string();
            let _ = writeln!(out, "    {cn} = memref.alloca() : memref<{max_taps}xi32>");
            cond_memref = Some(cn);
        }
        let mut lrad_em = SsaEmitter::new_scalar("    ");
        lrad_em.set_memref_ctx(&cap_dim, false);
        lrad_em.set_prefix("lut_r_");
        let lr_raw = lrad_em.emit_expr(&st.radius_expr, &scalar_param_env)?;
        out.push_str(&lrad_em.buf);
        let _ = writeln!(out, "    %lut_rz = arith.constant 0 : i32");
        let _ = writeln!(out, "    %lut_rmx = arith.constant {} : i32", st.max_radius);
        let _ = writeln!(out, "    %lut_rlt = arith.cmpi slt, {lr_raw}, %lut_rz : i32");
        let _ = writeln!(out, "    %lut_rc0 = arith.select %lut_rlt, %lut_rz, {lr_raw} : i32");
        let _ = writeln!(out, "    %lut_rgt = arith.cmpi sgt, %lut_rc0, %lut_rmx : i32");
        let _ = writeln!(out, "    %lut_rcl = arith.select %lut_rgt, %lut_rmx, %lut_rc0 : i32");
        let lut_ry = match st.axis {
            StencilAxis::XY | StencilAxis::Y => "%lut_rcl".to_string(),
            StencilAxis::X => {
                let _ = writeln!(out, "    %lut_ry0 = arith.constant 0 : i32");
                "%lut_ry0".to_string()
            }
        };
        let lut_rx = match st.axis {
            StencilAxis::XY | StencilAxis::X => "%lut_rcl".to_string(),
            StencilAxis::Y => {
                let _ = writeln!(out, "    %lut_rx0 = arith.constant 0 : i32");
                "%lut_rx0".to_string()
            }
        };
        let _ = writeln!(out, "    %lut_two = arith.constant 2 : i32");
        let _ = writeln!(out, "    %lut_one = arith.constant 1 : i32");
        let _ = writeln!(out, "    %lut_2ry = arith.muli {lut_ry}, %lut_two : i32");
        let _ = writeln!(out, "    %lut_spy_i = arith.addi %lut_2ry, %lut_one : i32");
        let _ = writeln!(out, "    %lut_2rx = arith.muli {lut_rx}, %lut_two : i32");
        let _ = writeln!(out, "    %lut_spx_i = arith.addi %lut_2rx, %lut_one : i32");
        let _ = writeln!(out, "    %lut_spy = arith.index_cast %lut_spy_i : i32 to index");
        let _ = writeln!(out, "    %lut_spx = arith.index_cast %lut_spx_i : i32 to index");
        let _ = writeln!(out, "    scf.if %grid_ok {{");
        let _ = writeln!(out, "      scf.for %lut_dyu = %c0 to %lut_spy step %c1 {{");
        let _ = writeln!(out, "        %lut_dyu_i = arith.index_cast %lut_dyu : index to i32");
        let _ = writeln!(out, "        %lut_dy_i = arith.subi %lut_dyu_i, {lut_ry} : i32");
        let _ = writeln!(out, "        %lut_row = arith.muli %lut_dyu, %lut_spx : index");
        let _ = writeln!(out, "        scf.for %lut_dxu = %c0 to %lut_spx step %c1 {{");
        let _ = writeln!(out, "          %lut_dxu_i = arith.index_cast %lut_dxu : index to i32");
        let _ = writeln!(out, "          %lut_dx_i = arith.subi %lut_dxu_i, {lut_rx} : i32");
        let _ = writeln!(out, "          %lut_flat = arith.addi %lut_row, %lut_dxu : index");
        let mut lut_env = scalar_param_env.clone();
        lut_env.insert("dy".to_string(), "%lut_dy_i".to_string());
        lut_env.insert("dx".to_string(), "%lut_dx_i".to_string());
        if let Some(ref pv) = st.pass_var {
            let _ = writeln!(out, "          %lut_p0 = arith.constant 0 : i32");
            lut_env.insert(pv.clone(), "%lut_p0".to_string());
        }
        for (li, (ln, lty, le)) in st.step_lets.iter().enumerate() {
            if let Some((ref mem_name, _)) = let_memrefs[li] {
                let mut lem = SsaEmitter::new_scalar("          ");
                lem.set_memref_ctx(&cap_dim, false);
                lem.set_prefix(&format!("lut_l_{li}_"));
                let lr = lem.emit_expr(le, &lut_env)?;
                out.push_str(&lem.buf);
                lut_env.insert(ln.clone(), lr.clone());
                let st_elem = lty.mlir_storage_scalar();
                let sreg = if *lty == IrType::Bool {
                    let ext = format!("%lut_ext_{li}");
                    let _ = writeln!(out, "          {ext} = arith.extui {lr} : i1 to i32");
                    ext
                } else {
                    lr
                };
                let _ = writeln!(
                    out,
                    "          memref.store {sreg}, {mem_name}[%lut_flat] : memref<{max_taps}x{st_elem}>"
                );
            }
        }
        if let (Some(ref cond_mem), Some(ref cond_expr)) = (&cond_memref, &st.tap_active_cond) {
            let mut cem = SsaEmitter::new_scalar("          ");
            cem.set_memref_ctx(&cap_dim, false);
            cem.set_prefix("lut_c_");
            let cr = cem.emit_expr(cond_expr, &lut_env)?;
            out.push_str(&cem.buf);
            let _ = writeln!(out, "          %lut_cext = arith.extui {cr} : i1 to i32");
            let _ = writeln!(
                out,
                "          memref.store %lut_cext, {cond_mem}[%lut_flat] : memref<{max_taps}xi32>"
            );
        }
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "      }}");
        let _ = writeln!(out, "    }}");
        Some(TapLutPlan {
            cond_memref,
            let_memrefs,
            span_x: "%lut_spx".to_string(),
            max_taps,
        })
    } else {
        None
    };

    let _ = writeln!(out, "    scf.for %step = %c0 to %c_steps step %c1 {{");
    let _ = writeln!(
        out,
        "      memref.store %zero_f, %out[%step] : memref<{tile_steps}xf32>"
    );
    let _ = writeln!(out, "      scf.for %y = %y_beg to %y_end step %c1 {{");
    let _ = writeln!(out, "        %y_i32 = arith.index_cast %y : index to i32");
    let _ = writeln!(out, "        %y_row_base = arith.muli %y, %w_idx : index");

    if rx_bound > 0 {
        let _ = writeln!(out, "        scf.for %xl = %c0 to %left_end step %c1 {{");
        let _ = writeln!(out, "          %xl_i32 = arith.index_cast %xl : index to i32");
        let _ = writeln!(out, "          %cl_idx = arith.addi %y_row_base, %xl : index");
        emit_mlir_stencil_point(
            &mut out,
            "          ",
            "lb",
            None,
            &cap_dim,
            "",
            hot_cols,
            st,
            &scalar_param_env,
            Some(&scalar_param_env),
            tap_lut_plan.as_ref(),
            "%cl_idx",
            "%xl_i32",
            "%y_i32",
            &w_i32,
            &h_i32,
            false,
        )?;
        let _ = writeln!(out, "        }}");
    }

    let _ = writeln!(out, "        scf.for %xv = %left_end to %vec_end step %c_lanes {{");
    let _ = writeln!(out, "          %xv_i32 = arith.index_cast %xv : index to i32");
    let _ = writeln!(out, "          %cv_idx = arith.addi %y_row_base, %xv : index");
    emit_mlir_stencil_point(
        &mut out,
        "          ",
        "mid",
        Some(lanes),
        &cap_dim,
        "",
        hot_cols,
        st,
        &vec_param_env,
        Some(&scalar_param_env),
        tap_lut_plan.as_ref(),
        "%cv_idx",
        "%xv_i32",
        "%y_i32",
        &w_i32,
        &h_i32,
        true,
    )?;
    let _ = writeln!(out, "        }}");

    let _ = writeln!(out, "        scf.for %xr = %vec_end to %w_idx step %c1 {{");
    let _ = writeln!(out, "          %xr_i32 = arith.index_cast %xr : index to i32");
    let _ = writeln!(out, "          %cr_idx = arith.addi %y_row_base, %xr : index");
    emit_mlir_stencil_point(
        &mut out,
        "          ",
        "rb",
        None,
        &cap_dim,
        "",
        hot_cols,
        st,
        &scalar_param_env,
        Some(&scalar_param_env),
        tap_lut_plan.as_ref(),
        "%cr_idx",
        "%xr_i32",
        "%y_i32",
        &w_i32,
        &h_i32,
        false,
    )?;
    let _ = writeln!(out, "        }}");

    let _ = writeln!(out, "      }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn emit_gpu_spirv_stencil2d_plan(
    entry_sym: &str,
    cap: usize,
    wg_size: usize,
    num_wgs: usize,
    tile_steps: usize,
    dynamic_capacity: bool,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    st: &LoweredStencil2d,
) -> Result<String, String> {
    let out_elems = tile_steps * num_wgs;
    let col_dim = if dynamic_capacity {
        "?".to_string()
    } else {
        cap.to_string()
    };
    let out_dim = if dynamic_capacity {
        "?".to_string()
    } else {
        out_elems.to_string()
    };
    let meta_len = 1 + params.len();

    let mut out = String::new();
    crate::codegen::emit_gpu_spirv_func_header(&mut out, entry_sym, &col_dim, &out_dim, meta_len, wg_size, hot_cols, dynamic_capacity);
    let _ = writeln!(out, "      %bx_x = gpu.block_id x");
    let _ = writeln!(out, "      %bx_y = gpu.block_id y");
    let _ = writeln!(out, "      %gx_x = gpu.grid_dim x");
    let _ = writeln!(out, "      %bx_y_off = arith.muli %bx_y, %gx_x : index");
    let _ = writeln!(out, "      %bx = arith.addi %bx_y_off, %bx_x : index");
    let _ = writeln!(out, "      %bd = gpu.block_dim x");
    let _ = writeln!(out, "      %tx = gpu.thread_id x");
    let _ = writeln!(out, "      %wb = arith.muli %bx, %bd : index");
    let _ = writeln!(out, "      %idx = arith.addi %wb, %tx : index");
    let _ = writeln!(out, "      %c0 = arith.constant 0 : index");
    let _ = writeln!(out, "      %c1 = arith.constant 1 : index");
    let _ = writeln!(out, "      %c_steps = arith.constant {tile_steps} : index");

    let mut scalar_param_env = HashMap::new();
    emit_gpu_params_prolog(
        &mut out,
        "      ",
        params,
        dynamic_capacity,
        meta_len,
        &mut scalar_param_env,
    );

    let w_i32 = scalar_param_env
        .get(&st.width_param)
        .cloned()
        .ok_or_else(|| format!("missing grid width param `{}`", st.width_param))?;
    let h_i32 = scalar_param_env
        .get(&st.height_param)
        .cloned()
        .ok_or_else(|| format!("missing grid height param `{}`", st.height_param))?;
    let _ = writeln!(out, "      %c0_dim = arith.constant 0 : i32");
    let _ = writeln!(out, "      %c1_dim = arith.constant 1 : i32");
    let _ = writeln!(out, "      %w_pos = arith.cmpi sgt, {w_i32}, %c0_dim : i32");
    let _ = writeln!(out, "      %h_pos = arith.cmpi sgt, {h_i32}, %c0_dim : i32");
    let _ = writeln!(out, "      %wh_pos = arith.andi %w_pos, %h_pos : i1");
    let _ = writeln!(out, "      %total_i32 = arith.muli {w_i32}, {h_i32} : i32");
    if dynamic_capacity {
        let _ = writeln!(
            out,
            "      %cap_i32 = memref.load %meta[%c0] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>"
        );
    } else {
        let _ = writeln!(out, "      %cap_i32 = arith.constant {cap} : i32");
    }
    let _ = writeln!(out, "      %safe_h = arith.select %h_pos, {h_i32}, %c1_dim : i32");
    let _ = writeln!(out, "      %max_w = arith.divui %cap_i32, %safe_h : i32");
    let _ = writeln!(out, "      %wh_fit = arith.cmpi ule, {w_i32}, %max_w : i32");
    let _ = writeln!(out, "      %grid_ok = arith.andi %wh_pos, %wh_fit : i1");
    let _ = writeln!(out, "      %lim_i32 = arith.select %grid_ok, %total_i32, %c0_dim : i32");
    let _ = writeln!(out, "      %c_cap_i32 = arith.addi %cap_i32, %c0_dim : i32");
    let _ = writeln!(out, "      %c_lim = arith.index_cast %lim_i32 : i32 to index");
    let _ = writeln!(out, "      %in_bounds = arith.cmpi ult, %idx, %c_lim : index");

    let _ = writeln!(out, "      scf.for %step = %c0 to %c_steps step %c1 {{");
    let _ = writeln!(out, "        %is_t0 = arith.cmpi eq, %idx, %c0 : index");
    let _ = writeln!(out, "        scf.if %is_t0 {{");
    let _ = writeln!(out, "          %z_out = arith.constant 0.0 : f32");
    let _ = writeln!(
        out,
        "          memref.store %z_out, %out[%step] : memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>>"
    );
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "        scf.if %in_bounds {{");
    let _ = writeln!(out, "          %gid_i32 = arith.index_cast %idx : index to i32");
    let _ = writeln!(out, "          %y_i32 = arith.divsi %gid_i32, {w_i32} : i32");
    let _ = writeln!(out, "          %yw_i32 = arith.muli %y_i32, {w_i32} : i32");
    let _ = writeln!(out, "          %x_i32 = arith.subi %gid_i32, %yw_i32 : i32");

    emit_mlir_stencil_point(
        &mut out,
        "          ",
        "gp",
        None,
        &col_dim,
        "#spirv.storage_class<StorageBuffer>",
        hot_cols,
        st,
        &scalar_param_env,
        Some(&scalar_param_env),
        None,
        "%idx",
        "%x_i32",
        "%y_i32",
        &w_i32,
        &h_i32,
        false,
    )?;

    let _ = writeln!(out, "        }}");
    if tile_steps > 1 {
        let _ = writeln!(out, "        gpu.barrier");
    }
    let _ = writeln!(out, "      }}");
    let _ = writeln!(out, "      gpu.return");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "}}");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn emit_webgpu_wgsl_stencil2d_kernel(
    spec: &SpecModule,
    k_spec: &KernelSpec,
    tbl: &TableSpec,
    hot_cols: &[HotColPlan],
    wg_size: usize,
    tile_steps: usize,
    st: &LoweredStencil2d,
) -> Result<String, String> {
    let mut w = String::new();
    let _ = writeln!(
        w,
        "// Auto-generated by Erminea (`{}::{}` -> W3C WebGPU WGSL 2D Stencil Compute)",
        spec.name, k_spec.name
    );

    let mut base_env = HashMap::new();
    emit_wgsl_params_struct(&mut w, &tbl.params, &mut base_env);

    let ref_cols = k_spec.referenced_columns();
    for (idx, col) in hot_cols.iter().enumerate() {
        if !ref_cols.contains(&col.name) {
            continue;
        }
        let access = if col.mutated { "read_write" } else { "read" };
        let _ = writeln!(
            w,
            "@group(0) @binding({idx}) var<storage, {access}> col_{}: array<{}>;",
            col.name,
            wgsl_storage_ty(col.ir_ty)
        );
    }
    let param_binding = hot_cols.len() + 1;
    let _ = writeln!(
        w,
        "@group(0) @binding({param_binding}) var<uniform> params: ErmineaParams;\n"
    );

    let _ = writeln!(w, "fn erminea_border(c_in: i32, dim: i32, mode: u32) -> i32 {{");
    let _ = writeln!(w, "  var c: i32 = c_in;");
    let _ = writeln!(w, "  if (mode == 0u) {{");
    let _ = writeln!(w, "    if (c < 0i) {{ c = -c; }}");
    let _ = writeln!(w, "    if (c >= dim) {{ c = 2i * dim - 2i - c; }}");
    let _ = writeln!(w, "  }}");
    let _ = writeln!(w, "  return clamp(c, 0i, max(dim - 1i, 0i));");
    let _ = writeln!(w, "}}\n");

    let border_code = match st.border {
        StencilBorder::Reflect101 => 0u32,
        StencilBorder::Clamp | StencilBorder::Zero => 1u32,
    };

    let _ = writeln!(w, "const WG_SIZE: u32 = {wg_size}u;");
    let _ = writeln!(w, "const TILE_STEPS: u32 = {tile_steps}u;\n");
    let _ = writeln!(w, "@compute @workgroup_size({wg_size}, 1, 1)");
    let _ = writeln!(
        w,
        "fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let _ = writeln!(w, "  let bx: u32 = wid.y * 32768u + wid.x;");
    let _ = writeln!(w, "  if (bx >= params.num_wgs) {{ return; }}");
    let _ = writeln!(w, "  let gid: u32 = bx * WG_SIZE + lid.x;");
    let _ = writeln!(w, "  let w_dim: i32 = params.p_{};", st.width_param);
    let _ = writeln!(w, "  let h_dim: i32 = params.p_{};", st.height_param);
    let _ = writeln!(w, "  if (w_dim <= 0i || h_dim <= 0i || u32(w_dim) > params.capacity / u32(h_dim)) {{ return; }}");
    let _ = writeln!(w, "  let grid_total: u32 = u32(w_dim) * u32(h_dim);");
    let _ = writeln!(w, "  if (gid >= grid_total) {{ return; }}");
    let _ = writeln!(w, "  let gid_i: i32 = i32(gid);");
    let _ = writeln!(w, "  let y_c: i32 = gid_i / w_dim;");
    let _ = writeln!(w, "  let x_c: i32 = gid_i - y_c * w_dim;");

    let _ = writeln!(w, "  for (var step: u32 = 0u; step < TILE_STEPS; step = step + 1u) {{");
    let mut env = base_env;
    for col in hot_cols.iter().filter(|c| st.center_cols.contains(&c.name)) {
        let _ = writeln!(
            w,
            "    let cen_{0}: {1} = {2};",
            col.name,
            wgsl_scalar_ty(col.ir_ty),
            wgsl_from_storage(&format!("col_{}[gid]", col.name), col.ir_ty)
        );
        env.insert(col.name.clone(), format!("cen_{}", col.name));
    }

    let mut rad_em = WgslEmitter::new("    ");
    let (r_raw, r_ty) = rad_em.emit_expr(&st.radius_expr, &env)?;
    w.push_str(&rad_em.buf);
    let r_coerced = coerce_wgsl_val(&r_raw, r_ty, IrType::I32);
    let _ = writeln!(
        w,
        "    let rad_act: i32 = clamp({r_coerced}, 0i, {}i);",
        st.max_radius
    );
    let ry_str = match st.axis {
        StencilAxis::XY | StencilAxis::Y => "rad_act",
        StencilAxis::X => "0i",
    };
    let rx_str = match st.axis {
        StencilAxis::XY | StencilAxis::X => "rad_act",
        StencilAxis::Y => "0i",
    };
    let _ = writeln!(w, "    let ry: i32 = {ry_str};");
    let _ = writeln!(w, "    let rx: i32 = {rx_str};");

    let mut st_em = WgslEmitter::new("    ");
    st_em.seq = 200;
    for (sn, sty, se) in &st.states {
        let (sv, sv_ty) = st_em.emit_expr(se, &env)?;
        w.push_str(&st_em.buf);
        st_em.buf.clear();
        let sc = coerce_wgsl_val(&sv, sv_ty, *sty);
        let _ = writeln!(w, "    var st_{sn}: {} = {sc};", wgsl_scalar_ty(*sty));
        env.insert(sn.clone(), format!("st_{sn}"));
    }

    let multi_pass = st.passes > 1 || !st.after_pass.is_empty();
    if !multi_pass {
        if let Some(ref pv) = st.pass_var {
            env.insert(pv.clone(), "0i".to_string());
        }
    }
    if multi_pass {
        let _ = writeln!(
            w,
            "    for (var pass_i: i32 = 0i; pass_i < {}i; pass_i = pass_i + 1i) {{",
            st.passes
        );
        if let Some(ref pv) = st.pass_var {
            env.insert(pv.clone(), "pass_i".to_string());
        }
    }
    let p_ind: &'static str = if multi_pass { "      " } else { "    " };
    let xy_ind: &'static str = if multi_pass { "        " } else { "      " };

    let mut ac_em = WgslEmitter::new(p_ind);
    ac_em.seq = 500;
    for (an, aty, ae) in &st.accs {
        let (av, av_ty) = ac_em.emit_expr(ae, &env)?;
        w.push_str(&ac_em.buf);
        ac_em.buf.clear();
        let ac = coerce_wgsl_val(&av, av_ty, *aty);
        let _ = writeln!(w, "{p_ind}var acc_{an}: {} = {ac};", wgsl_scalar_ty(*aty));
        env.insert(an.clone(), format!("acc_{an}"));
    }

    let _ = writeln!(w, "{p_ind}for (var dy: i32 = -ry; dy <= ry; dy = dy + 1i) {{");
    let _ = writeln!(w, "{p_ind}  let yc: i32 = y_c + dy;");
    let _ = writeln!(
        w,
        "{p_ind}  let ny: i32 = erminea_border(yc, h_dim, {border_code}u);"
    );
    let _ = writeln!(w, "{p_ind}  for (var dx: i32 = -rx; dx <= rx; dx = dx + 1i) {{");
    let mut step_env = env.clone();
    step_env.insert("dx".to_string(), "dx".to_string());
    step_env.insert("dy".to_string(), "dy".to_string());
    let pre_emit_limit = if st.tap_active_cond.is_some() {
        st.pre_cond_let_count
    } else {
        0
    };
    let mut pre_em = WgslEmitter::new(xy_ind);
    pre_em.seq = 900;
    if pre_emit_limit > 0 {
        for li in 0..pre_emit_limit.min(st.step_lets.len()) {
            if st.tap_uniform_lets.get(li).copied().unwrap_or(false) {
                let (ln, _, le) = &st.step_lets[li];
                let (lv, _) = pre_em.emit_expr(le, &step_env)?;
                step_env.insert(ln.clone(), lv);
            }
        }
    }
    if let Some(ref cond_expr) = st.tap_active_cond {
        let (cond_v, cond_ty) = pre_em.emit_expr(cond_expr, &step_env)?;
        let cond_b = coerce_wgsl_val(&cond_v, cond_ty, IrType::Bool);
        w.push_str(&pre_em.buf);
        let _ = writeln!(w, "{xy_ind}if (!({cond_b})) {{ continue; }}");
    }
    let _ = writeln!(w, "{xy_ind}let xc: i32 = x_c + dx;");
    let _ = writeln!(
        w,
        "{xy_ind}let nx: i32 = erminea_border(xc, w_dim, {border_code}u);"
    );
    let _ = writeln!(w, "{xy_ind}let nb_idx: u32 = u32(ny * w_dim + nx);");
    if st.border == StencilBorder::Zero {
        let _ = writeln!(
            w,
            "{xy_ind}let nb_valid: bool = (yc >= 0i) && (yc < h_dim) && (xc >= 0i) && (xc < w_dim);"
        );
    }

    for (nb_col, nb_ty) in &st.nb_cols {
        let zero_s = match nb_ty {
            IrType::F32 => "0.0f",
            IrType::I32 => "0i",
            IrType::U32 => "0u",
            IrType::Bool => "false",
        };
        if st.border == StencilBorder::Zero {
            let _ = writeln!(
                w,
                "{xy_ind}let nb_{nb_col}: {} = select({zero_s}, {}, nb_valid);",
                wgsl_scalar_ty(*nb_ty),
                wgsl_from_storage(&format!("col_{nb_col}[nb_idx]"), *nb_ty)
            );
        } else {
            let _ = writeln!(
                w,
                "{xy_ind}let nb_{nb_col}: {} = {};",
                wgsl_scalar_ty(*nb_ty),
                wgsl_from_storage(&format!("col_{nb_col}[nb_idx]"), *nb_ty)
            );
        }
        step_env.insert(format!("__nb__{nb_col}"), format!("nb_{nb_col}"));
    }

    let mut step_em = WgslEmitter::new(xy_ind);
    step_em.seq = 1_000;
    for (li, (ln, _, le)) in st.step_lets.iter().enumerate() {
        if li < pre_emit_limit && st.tap_uniform_lets.get(li).copied().unwrap_or(false) {
            continue;
        }
        let (lv, _) = step_em.emit_expr(le, &step_env)?;
        step_env.insert(ln.clone(), lv);
    }
    let mut next_acc_exprs = Vec::with_capacity(st.step_next.len());
    for (an, aty, ne) in &st.step_next {
        let (nv, nty) = step_em.emit_expr(ne, &step_env)?;
        next_acc_exprs.push((an.clone(), *aty, coerce_wgsl_val(&nv, nty, *aty)));
    }
    w.push_str(&step_em.buf);
    for (ai, (_an, aty, n_str)) in next_acc_exprs.iter().enumerate() {
        let _ = writeln!(w, "{xy_ind}let _ermn_nacc_{ai}: {} = {n_str};", wgsl_scalar_ty(*aty));
    }
    for (ai, (an, _aty, _)) in next_acc_exprs.iter().enumerate() {
        let _ = writeln!(w, "{xy_ind}acc_{an} = _ermn_nacc_{ai};");
    }
    let _ = writeln!(w, "{p_ind}  }}");
    let _ = writeln!(w, "{p_ind}}}");

    if multi_pass {
        if !st.states.is_empty() {
            let mut ap_em = WgslEmitter::new(p_ind);
            ap_em.seq = 5_000;
            let mut next_st_exprs = Vec::with_capacity(st.after_pass.len());
            for (sn, sty, ae) in &st.after_pass {
                let (sv, sty_got) = ap_em.emit_expr(ae, &env)?;
                next_st_exprs.push((sn.clone(), *sty, coerce_wgsl_val(&sv, sty_got, *sty)));
            }
            w.push_str(&ap_em.buf);
            for (si, (_sn, sty, s_str)) in next_st_exprs.iter().enumerate() {
                let _ = writeln!(w, "{p_ind}let _ermn_nst_{si}: {} = {s_str};", wgsl_scalar_ty(*sty));
            }
            for (si, (sn, _sty, _)) in next_st_exprs.iter().enumerate() {
                let _ = writeln!(w, "{p_ind}st_{sn} = _ermn_nst_{si};");
            }
        }
        let _ = writeln!(w, "    }}");
    }

    let mut cm_em = WgslEmitter::new("    ");
    cm_em.seq = 8_000;
    let mut cm_writes = Vec::with_capacity(st.commits.len());
    for (dst_col, dty, ce) in &st.commits {
        let (cv, cty) = cm_em.emit_expr(ce, &env)?;
        cm_writes.push((dst_col.clone(), *dty, coerce_wgsl_val(&cv, cty, *dty)));
    }
    w.push_str(&cm_em.buf);
    for (dst_col, dty, c_str) in cm_writes {
        let _ = writeln!(
            w,
            "    col_{dst_col}[gid] = {};",
            wgsl_to_storage(&c_str, dty)
        );
    }
    let _ = writeln!(w, "  }}");
    let _ = writeln!(w, "}}");
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::HotColPlan;
    use erminea_spec::parse_spec_sexp;

    #[test]
    fn stencil2d_hoists_lut_skips_inactive_taps_and_emits_2d_spirv() {
        let src = r#"
        (spec s2d_opt
          (table Img (key id u32) (capacity 64)
            (grid w h)
            (param w i32 8 (range 1 1024))
            (param h i32 8 (range 1 1024))
            (param rad_g i32 4 (range 1 16))
            (param inv_g f32 0.05 (range 0.0001 1.0))
            (param rad_b i32 3 (range 1 7))
            (col px u32)
            (col a f32 (range 0.0 255.0))
            (col out_c f32 (range 0.0 255.0)))
          (kernel blur_h (table Img)
            (equivalence (max_abs_err 5.0e-2) (forbid_nan_inf true))
            (stencil_2d
              (axis x) (radius 16 rad_g) (border reflect101)
              (acc (ws f32 0.0) (s0 f32 0.0))
              (step
                (let w (exp_neg (* (to_f32 (* dx dx)) inv_g)))
                (next (ws (+ ws w)) (s0 (+ s0 (* (nb a) w)))))
              (commit (update out_c (/ s0 (max ws 1.0e-6))))))
          (kernel bilat (table Img)
            (equivalence (max_abs_err 5.0e-2) (forbid_nan_inf true))
            (stencil_2d
              (axis xy) (radius 7 rad_b) (border reflect101)
              (state (cr0 f32 (to_f32 (to_i32 (& px (to_u32 255))))))
              (acc (ws f32 0.0) (s0 f32 0.0))
              (step
                (let p (nb px))
                (let nr (to_f32 (to_i32 (& p (to_u32 255)))))
                (let d2 (+ (* dx dx) (* dy dy)))
                (let cd (abs (- nr cr0)))
                (let w (if (<= d2 (* rad_b rad_b))
                           (exp_neg (+ (* (to_f32 d2) 0.01) (* (* cd cd) 0.001)))
                           0.0))
                (next (ws (+ ws w)) (s0 (+ s0 (* nr w)))))
              (commit (update out_c (/ s0 (max ws 1.0e-6))))))
          (kernel morph_d (table Img)
            (equivalence (exact_bits))
            (stencil_2d
              (axis xy) (radius 3 3) (border clamp)
              (acc (mx f32 0.0))
              (step
                (next (mx (if (<= (+ (* dx dx) (* dy dy)) 10) (max mx (nb a)) mx))))
              (commit (update out_c mx)))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse s2d_opt");
        let tbl = &spec.tables[0];
        let cols: Vec<HotColPlan> = tbl
            .columns
            .iter()
            .map(|c| HotColPlan {
                name: c.name.clone(),
                ir_ty: IrType::from_scalar(c.ty).unwrap(),
                ty: c.ty,
                mutated: c.name == "out_c",
            })
            .collect();

        let blur_l = lower_stencil2d_for_mlir(&tbl, &spec.kernels[0].stencils[0], false, SinApproxMode::ExactRefDeg9).unwrap();
        assert_eq!(blur_l.tap_uniform_lets, vec![true]);
        assert!(blur_l.tap_active_cond.is_none());
        let blur_cpu = emit_cpu_stencil2d_plan("blur_h", 64, 8, 1, true, &cols, &tbl.params, &blur_l).unwrap();
        assert!(blur_cpu.contains("memref.alloca() : memref<33xf32>"), "expected 1D tap LUT in blur_h CPU MLIR");
        assert!(blur_cpu.contains("%p_len_yr = memref.dim %params, %c0 : memref<?xi32>"), "expected optional row range");

        let bilat_l = lower_stencil2d_for_mlir(&tbl, &spec.kernels[1].stencils[0], false, SinApproxMode::ExactRefDeg9).unwrap();
        assert!(bilat_l.tap_active_cond.is_some(), "bilateral_rgb disc condition must be detected");
        assert_eq!(bilat_l.pre_cond_let_count, 4);
        let bilat_cpu = emit_cpu_stencil2d_plan("bilat", 64, 8, 1, true, &cols, &tbl.params, &bilat_l).unwrap();
        assert!(bilat_cpu.contains("%tap_lut_cond = memref.alloca() : memref<225xi32>"));
        assert!(bilat_cpu.contains("%mid_tap_ok = memref.cmpi ne") || bilat_cpu.contains("%mid_tap_ok = arith.cmpi ne"));
        let bilat_gpu = emit_gpu_spirv_stencil2d_plan("bilat", 64, 128, 1, 1, true, &cols, &tbl.params, &bilat_l).unwrap();
        assert!(bilat_gpu.contains("%bx_y = gpu.block_id y"));
        assert!(bilat_gpu.contains("scf.if %gp_tc_"), "expected scalar tap_active_cond scf.if in GPU SPIR-V MLIR:\n{bilat_gpu}");
        let bilat_wgsl = emit_webgpu_wgsl_stencil2d_kernel(&spec, &spec.kernels[1], tbl, &cols, 128, 1, &bilat_l).unwrap();
        assert!(bilat_wgsl.contains(") { continue; }"));

        let morph_l = lower_stencil2d_for_mlir(&tbl, &spec.kernels[2].stencils[0], false, SinApproxMode::ExactRefDeg9).unwrap();
        assert!(morph_l.tap_active_cond.is_some(), "morph ellipse condition must be detected");
        let morph_wgsl = emit_webgpu_wgsl_stencil2d_kernel(&spec, &spec.kernels[2], tbl, &cols, 128, 1, &morph_l).unwrap();
        assert!(morph_wgsl.contains(") { continue; }"));
    }
}
