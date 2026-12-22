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
    KernelSpec, ParamSpec, SpecModule, Stencil2dSpec, StencilAxis, StencilBorder, TableSpec,
};
use std::collections::HashMap;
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

fn expr_has_nb(e: &erminea_spec::Expr) -> bool {
    use erminea_spec::Expr;
    fn walk_nb(e: &Expr, out: &mut Vec<String>) {
            match e {
                Expr::Nb(c) => {
                    if !out.iter().any(|x| x == c) {
                        out.push(c.clone());
                    }
                }
                Expr::Let(bs, body) => {
                    for (_, ve) in bs {
                        walk_nb(ve, out);
                    }
                    walk_nb(body, out);
                }
                Expr::Col(_) | Expr::LitF32(_) | Expr::LitInt(_) | Expr::LitBool(_) => {}
                Expr::Lookup { idx, .. } => walk_nb(idx, out),
                Expr::Lookup2d { x, y, .. } => {
                    walk_nb(x, out);
                    walk_nb(y, out);
                }
                Expr::Neg(a)
                | Expr::Abs(a)
                | Expr::Sin2Pi(a)
                | Expr::ExpNeg(a)
                | Expr::Sqrt(a)
                | Expr::Log2(a)
                | Expr::Exp2(a)
                | Expr::FractUnit(a)
                | Expr::Not(a)
                | Expr::ToF32(a)
                | Expr::ToI32(a)
                | Expr::ToU32(a)
                | Expr::UnpackU8(a, _) => walk_nb(a, out),
                Expr::PackU8x4(lanes) => {
                    for l in lanes {
                        walk_nb(l, out);
                    }
                }
                Expr::Add(a, b)
                | Expr::Sub(a, b)
                | Expr::Mul(a, b)
                | Expr::Div(a, b)
                | Expr::Min(a, b)
                | Expr::Max(a, b)
                | Expr::BitOp(_, a, b)
                | Expr::Cmp(_, a, b)
                | Expr::Logic(_, a, b)
                | Expr::Where(a, b) => {
                    walk_nb(a, out);
                    walk_nb(b, out);
                }
                Expr::Fma(a, b, c) | Expr::Clamp(a, b, c) | Expr::If(a, b, c) => {
                    walk_nb(a, out);
                    walk_nb(b, out);
                    walk_nb(c, out);
                }
                Expr::SelectGe(a, b, t, f) => {
                    walk_nb(a, out);
                    walk_nb(b, out);
                    walk_nb(t, out);
                    walk_nb(f, out);
                }
            }
        }
    let mut nbs = Vec::new();
    walk_nb(e, &mut nbs);
    !nbs.is_empty()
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

    let mut step_locals = acc_locals.clone();
    step_locals.insert("dx".to_string(), IrType::I32);
    step_locals.insert("dy".to_string(), IrType::I32);

    let mut step_lets = Vec::with_capacity(st.step_lets.len());
    for (ln, le) in &st.step_lets {
        let low = lower_expr_with_locals_for_mlir(
            tbl,
            le,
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
    for ((an, aty, _), (_, ne)) in accs.iter().zip(st.step_next.iter()) {
        let low = lower_expr_with_locals_for_mlir(
            tbl,
            ne,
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
    let mut tap_uniform_lets = Vec::with_capacity(st.step_lets.len());
    for (ln, le) in &st.step_lets {
        let mut lsyms = Vec::new();
        le.collect_columns_scoped(&[], &mut lsyms);
        let is_unif = !expr_has_nb(le) && lsyms.iter().all(|sym| uniform_let_names.iter().any(|u| u == sym));
        if is_unif {
            if !uniform_let_names.iter().any(|u| u == ln) {
                uniform_let_names.push(ln.clone());
            }
        } else {
            uniform_let_names.retain(|u| u != ln);
        }
        tap_uniform_lets.push(is_unif);
    }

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
    let z = format!("%{tag}_z0");
    let one = format!("%{tag}_c1");
    let two = format!("%{tag}_c2");
    let dm1 = format!("%{tag}_dm1");
    let _ = writeln!(out, "{indent}{z} = arith.constant 0 : i32");
    let _ = writeln!(out, "{indent}{one} = arith.constant 1 : i32");
    let _ = writeln!(out, "{indent}{two} = arith.constant 2 : i32");
    let _ = writeln!(out, "{indent}{dm1} = arith.subi {dim_i32}, {one} : i32");

    let pre = match border {
        StencilBorder::Clamp | StencilBorder::Zero => coord_i32.to_string(),
        StencilBorder::Reflect101 => {
            let is_neg = format!("%{tag}_neg");
            let neg_c = format!("%{tag}_negc");
            let c1 = format!("%{tag}_r1");
            let is_hi = format!("%{tag}_hi");
            let two_d = format!("%{tag}_2d");
            let two_dm2 = format!("%{tag}_2dm2");
            let mir = format!("%{tag}_mir");
            let c2 = format!("%{tag}_r2");
            let _ = writeln!(out, "{indent}{is_neg} = arith.cmpi slt, {coord_i32}, {z} : i32");
            let _ = writeln!(out, "{indent}{neg_c} = arith.subi {z}, {coord_i32} : i32");
            let _ = writeln!(out, "{indent}{c1} = arith.select {is_neg}, {neg_c}, {coord_i32} : i32");
            let _ = writeln!(out, "{indent}{is_hi} = arith.cmpi sge, {c1}, {dim_i32} : i32");
            let _ = writeln!(out, "{indent}{two_d} = arith.muli {dim_i32}, {two} : i32");
            let _ = writeln!(out, "{indent}{two_dm2} = arith.subi {two_d}, {two} : i32");
            let _ = writeln!(out, "{indent}{mir} = arith.subi {two_dm2}, {c1} : i32");
            let _ = writeln!(out, "{indent}{c2} = arith.select {is_hi}, {mir}, {c1} : i32");
            c2
        }
    };

    let lt0 = format!("%{tag}_lt0");
    let cl0 = format!("%{tag}_cl0");
    let gtd = format!("%{tag}_gtd");
    let res = format!("%{tag}_res");
    let _ = writeln!(out, "{indent}{lt0} = arith.cmpi slt, {pre}, {z} : i32");
    let _ = writeln!(out, "{indent}{cl0} = arith.select {lt0}, {z}, {pre} : i32");
    let _ = writeln!(out, "{indent}{gtd} = arith.cmpi sgt, {cl0}, {dm1} : i32");
    let _ = writeln!(out, "{indent}{res} = arith.select {gtd}, {dm1}, {cl0} : i32");
    res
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

    if interior_x_in_bounds {
        let _ = writeln!(
            out,
            "{dx_indent}%{tag}_nb_i32 = arith.addi %{tag}_row_off_i, %{tag}_xc : i32"
        );
        let _ = writeln!(
            out,
            "{dx_indent}%{tag}_nb_idx = arith.index_cast %{tag}_nb_i32 : i32 to index"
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
                let _ = writeln!(out, "{dx_indent}{nb_reg} = scf.if %{tag}_yin -> ({v_ty}) {{");
                if lanes.is_some() {
                    let _ = writeln!(
                        out,
                        "{dx_indent}  %{tag}_ld_{nb_i} = vector.load %col_{nb_col}[%{tag}_nb_idx] : {mty}, {st_vty}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{dx_indent}  %{tag}_ld_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                    );
                }
                if *nb_ty == IrType::Bool {
                    let z_c = if lanes.is_some() { format!("dense<0> : {st_vty}") } else { "0 : i32".to_string() };
                    let _ = writeln!(out, "{dx_indent}  %{tag}_lz_{nb_i} = arith.constant {z_c}");
                    let _ = writeln!(out, "{dx_indent}  %{tag}_lb_{nb_i} = arith.cmpi ne, %{tag}_ld_{nb_i}, %{tag}_lz_{nb_i} : {st_vty}");
                    let _ = writeln!(out, "{dx_indent}  scf.yield %{tag}_lb_{nb_i} : {v_ty}");
                } else {
                    let _ = writeln!(out, "{dx_indent}  scf.yield %{tag}_ld_{nb_i} : {v_ty}");
                }
                let _ = writeln!(out, "{dx_indent}}} else {{");
                if lanes.is_some() {
                    let _ = writeln!(
                        out,
                        "{dx_indent}  %{tag}_zv_{nb_i} = arith.constant dense<{z_lit}> : {v_ty}"
                    );
                } else {
                    let _ = writeln!(out, "{dx_indent}  %{tag}_zv_{nb_i} = arith.constant {z_lit} : {v_ty}");
                }
                let _ = writeln!(out, "{dx_indent}  scf.yield %{tag}_zv_{nb_i} : {v_ty}");
                let _ = writeln!(out, "{dx_indent}}}");
            } else if lanes.is_some() {
                if *nb_ty == IrType::Bool {
                    let _ = writeln!(out, "{dx_indent}%{tag}_nbr_{nb_i} = vector.load %col_{nb_col}[%{tag}_nb_idx] : {mty}, {st_vty}");
                    let _ = writeln!(out, "{dx_indent}%{tag}_nbz_{nb_i} = arith.constant dense<0> : {st_vty}");
                    let _ = writeln!(out, "{dx_indent}{nb_reg} = arith.cmpi ne, %{tag}_nbr_{nb_i}, %{tag}_nbz_{nb_i} : {st_vty}");
                } else {
                    let _ = writeln!(
                        out,
                        "{dx_indent}{nb_reg} = vector.load %col_{nb_col}[%{tag}_nb_idx] : {mty}, {v_ty}"
                    );
                }
            } else if *nb_ty == IrType::Bool {
                let _ = writeln!(out, "{dx_indent}%{tag}_nbr_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}");
                let _ = writeln!(out, "{dx_indent}%{tag}_nbz_{nb_i} = arith.constant 0 : i32");
                let _ = writeln!(out, "{dx_indent}{nb_reg} = arith.cmpi ne, %{tag}_nbr_{nb_i}, %{tag}_nbz_{nb_i} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "{dx_indent}{nb_reg} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                );
            }
            step_env.insert(format!("__nb__{nb_col}"), nb_reg);
        }
    } else {
        let x_nb_i32 = emit_mlir_border_i32(
            out,
            &dx_indent,
            &format!("{tag}_bx"),
            &format!("%{tag}_xc"),
            w_i32,
            st.border,
        );
        let _ = writeln!(
            out,
            "{dx_indent}%{tag}_nb_i32 = arith.addi %{tag}_row_off_i, {x_nb_i32} : i32"
        );
        let _ = writeln!(
            out,
            "{dx_indent}%{tag}_nb_idx = arith.index_cast %{tag}_nb_i32 : i32 to index"
        );
        if st.border == StencilBorder::Zero {
            let _ = writeln!(out, "{dx_indent}%{tag}_z0x = arith.constant 0 : i32");
            let _ = writeln!(
                out,
                "{dx_indent}%{tag}_xge0 = arith.cmpi sge, %{tag}_xc, %{tag}_z0x : i32"
            );
            let _ = writeln!(
                out,
                "{dx_indent}%{tag}_xltw = arith.cmpi slt, %{tag}_xc, {w_i32} : i32"
            );
            let _ = writeln!(
                out,
                "{dx_indent}%{tag}_xin = arith.andi %{tag}_xge0, %{tag}_xltw : i1"
            );
            let _ = writeln!(
                out,
                "{dx_indent}%{tag}_xyin = arith.andi %{tag}_yin, %{tag}_xin : i1"
            );
        }
        for (nb_i, (nb_col, nb_ty)) in st.nb_cols.iter().enumerate() {
            let elem = nb_ty.mlir_storage_scalar();
            let val_e = nb_ty.mlir_scalar();
            let mty = memref_ty(elem);
            let nb_reg = format!("%{tag}_nb_{nb_col}");
            if st.border == StencilBorder::Zero {
                let z_lit = if *nb_ty == IrType::F32 { "0.000000000e+00" } else { "0" };
                let _ = writeln!(out, "{dx_indent}{nb_reg} = scf.if %{tag}_xyin -> ({val_e}) {{");
                let _ = writeln!(
                    out,
                    "{dx_indent}  %{tag}_ld_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                );
                if *nb_ty == IrType::Bool {
                    let _ = writeln!(out, "{dx_indent}  %{tag}_lz_{nb_i} = arith.constant 0 : i32");
                    let _ = writeln!(out, "{dx_indent}  %{tag}_lb_{nb_i} = arith.cmpi ne, %{tag}_ld_{nb_i}, %{tag}_lz_{nb_i} : i32");
                    let _ = writeln!(out, "{dx_indent}  scf.yield %{tag}_lb_{nb_i} : {val_e}");
                } else {
                    let _ = writeln!(out, "{dx_indent}  scf.yield %{tag}_ld_{nb_i} : {val_e}");
                }
                let _ = writeln!(out, "{dx_indent}}} else {{");
                let _ = writeln!(out, "{dx_indent}  %{tag}_zv_{nb_i} = arith.constant {z_lit} : {val_e}");
                let _ = writeln!(out, "{dx_indent}  scf.yield %{tag}_zv_{nb_i} : {val_e}");
                let _ = writeln!(out, "{dx_indent}}}");
            } else if *nb_ty == IrType::Bool {
                let _ = writeln!(out, "{dx_indent}%{tag}_nbr_{nb_i} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}");
                let _ = writeln!(out, "{dx_indent}%{tag}_nbz_{nb_i} = arith.constant 0 : i32");
                let _ = writeln!(out, "{dx_indent}{nb_reg} = arith.cmpi ne, %{tag}_nbr_{nb_i}, %{tag}_nbz_{nb_i} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "{dx_indent}{nb_reg} = memref.load %col_{nb_col}[%{tag}_nb_idx] : {mty}"
                );
            }
            step_env.insert(format!("__nb__{nb_col}"), nb_reg);
        }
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
    let mut step_em = mk_em(lanes, &dx_indent);
    step_em.set_prefix(&format!("{tag}_st_"));
    for (li, (ln, lty, le)) in st.step_lets.iter().enumerate() {
        if let (Some(l), Some(ref mut s_env), true) = (
            lanes,
            scalar_step_env.as_mut(),
            st.tap_uniform_lets.get(li).copied().unwrap_or(false),
        ) {
            let mut sc_em = mk_em(None, &dx_indent);
            sc_em.set_prefix(&format!("{tag}_stu_{li}_"));
            let sr = sc_em.emit_expr(le, s_env)?;
            out.push_str(&sc_em.buf);
            s_env.insert(ln.clone(), sr.clone());
            let bc = format!("%{tag}_stubc_{li}");
            let _ = writeln!(
                out,
                "{dx_indent}{bc} = vector.broadcast {sr} : {} to {}",
                lty.mlir_scalar(),
                lty.mlir_vec(l)
            );
            step_env.insert(ln.clone(), bc);
        } else {
            let r = step_em.emit_expr(le, &step_env)?;
            step_env.insert(ln.clone(), r);
            if let Some(ref mut s_env) = scalar_step_env {
                s_env.remove(ln);
            }
        }
    }
    let mut next_acc_regs = Vec::with_capacity(st.step_next.len());
    for (_, _, ne) in &st.step_next {
        next_acc_regs.push(step_em.emit_expr(ne, &step_env)?);
    }
    out.push_str(&step_em.buf);
    let _ = writeln!(
        out,
        "{dx_indent}scf.yield {} : {acc_ty_list}",
        next_acc_regs.join(", ")
    );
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
fn emit_mlir_stencil_quad_point(
    out: &mut String,
    indent: &str,
    tag: &str,
    lanes: usize,
    cap_dim: &str,
    hot_cols: &[HotColPlan],
    st: &LoweredStencil2d,
    vec_param_env: &HashMap<String, String>,
    scalar_param_env: &HashMap<String, String>,
    center_idx: &str,
    x_i32: &str,
    y_i32: &str,
    w_i32: &str,
    h_i32: &str,
) -> Result<(), String> {
    const BLOCKS: usize = 4;
    let memref_ty = |elem: &str| -> String { format!("memref<{cap_dim}x{elem}>") };
    let val_ty = |ty: IrType| -> String { ty.mlir_vec(lanes) };

    for b in 0..BLOCKS {
        let off_c = format!("%{tag}_boff_{b}");
        let b_idx = format!("%{tag}_cidx_{b}");
        let _ = writeln!(out, "{indent}{off_c} = arith.constant {} : index", b * lanes);
        let _ = writeln!(out, "{indent}{b_idx} = arith.addi {center_idx}, {off_c} : index");
    }

    let mut block_envs: Vec<HashMap<String, String>> = (0..BLOCKS).map(|_| vec_param_env.clone()).collect();
    for col in hot_cols.iter().filter(|c| st.center_cols.contains(&c.name)) {
        let st_elem = col.ir_ty.mlir_storage_scalar();
        let mty = memref_ty(st_elem);
        let st_vty = format!("vector<{lanes}x{st_elem}>");
        for (b, b_env) in block_envs.iter_mut().enumerate() {
            let reg = format!("%{tag}_cen_{}_b{b}", col.name);
            if col.ir_ty == IrType::Bool {
                let raw = format!("%{tag}_cenr_{}_b{b}", col.name);
                let z = format!("%{tag}_cenz_{}_b{b}", col.name);
                let _ = writeln!(out, "{indent}{raw} = vector.load %col_{}[%{tag}_cidx_{b}] : {mty}, {st_vty}", col.name);
                let _ = writeln!(out, "{indent}{z} = arith.constant dense<0> : {st_vty}");
                let _ = writeln!(out, "{indent}{reg} = arith.cmpi ne, {raw}, {z} : {st_vty}");
            } else {
                let _ = writeln!(out, "{indent}{reg} = vector.load %col_{}[%{tag}_cidx_{b}] : {mty}, {st_vty}", col.name);
            }
            b_env.insert(col.name.clone(), reg);
        }
    }

    let r_i32 = {
        let mut rad_em = SsaEmitter::new_scalar(indent);
        rad_em.set_memref_ctx(cap_dim, false);
        rad_em.set_prefix(&format!("{tag}_r_"));
        let r_s = rad_em.emit_expr(&st.radius_expr, scalar_param_env)?;
        out.push_str(&rad_em.buf);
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

    let _ = writeln!(out, "{indent}%{tag}_idx0 = arith.constant 0 : index");
    let _ = writeln!(out, "{indent}%{tag}_idx1 = arith.constant 1 : index");
    let _ = writeln!(out, "{indent}%{tag}_one_i = arith.constant 1 : i32");
    let _ = writeln!(out, "{indent}%{tag}_two_i = arith.constant 2 : i32");
    let _ = writeln!(out, "{indent}%{tag}_2ry = arith.muli {ry_i32}, %{tag}_two_i : i32");
    let _ = writeln!(out, "{indent}%{tag}_2rx = arith.muli {rx_i32}, %{tag}_two_i : i32");
    let _ = writeln!(out, "{indent}%{tag}_spy_i = arith.addi %{tag}_2ry, %{tag}_one_i : i32");
    let _ = writeln!(out, "{indent}%{tag}_spx_i = arith.addi %{tag}_2rx, %{tag}_one_i : i32");
    let _ = writeln!(out, "{indent}%{tag}_spy = arith.index_cast %{tag}_spy_i : i32 to index");
    let _ = writeln!(out, "{indent}%{tag}_spx = arith.index_cast %{tag}_spx_i : i32 to index");

    let n_accs = st.accs.len();
    let tot_accs = BLOCKS * n_accs;
    let mut acc_init_regs = Vec::with_capacity(tot_accs);
    for (b, b_env) in block_envs.iter().enumerate() {
        let mut ac_em = SsaEmitter::new_vector(lanes, indent);
        ac_em.set_memref_ctx(cap_dim, false);
        ac_em.set_row_idx(&format!("%{tag}_cidx_{b}"));
        ac_em.set_prefix(&format!("{tag}_ai_b{b}_"));
        for (_, _, ae) in &st.accs {
            acc_init_regs.push(ac_em.emit_expr(ae, b_env)?);
        }
        out.push_str(&ac_em.buf);
    }

    let mut all_acc_tys = Vec::with_capacity(tot_accs);
    for _ in 0..BLOCKS {
        for (_, t, _) in &st.accs {
            all_acc_tys.push(val_ty(*t));
        }
    }
    let acc_ty_list = all_acc_tys.join(", ");
    let dy_lhs = if tot_accs == 1 { format!("%{tag}_ay_res") } else { format!("%{tag}_ay_res:{tot_accs}") };
    let dy_iter: Vec<String> = (0..tot_accs).map(|k| format!("%{tag}_ay_{k} = {}", acc_init_regs[k])).collect();
    let _ = writeln!(out, "{indent}{dy_lhs} = scf.for %{tag}_dyu = %{tag}_idx0 to %{tag}_spy step %{tag}_idx1 iter_args({}) -> ({acc_ty_list}) {{", dy_iter.join(", "));
    let dy_indent = format!("{indent}  ");
    let _ = writeln!(out, "{dy_indent}%{tag}_dyu_i = arith.index_cast %{tag}_dyu : index to i32");
    let _ = writeln!(out, "{dy_indent}%{tag}_dy_i = arith.subi %{tag}_dyu_i, {ry_i32} : i32");
    let _ = writeln!(out, "{dy_indent}%{tag}_yc = arith.addi {y_i32}, %{tag}_dy_i : i32");
    let y_nb_i32 = emit_mlir_border_i32(out, &dy_indent, &format!("{tag}_by"), &format!("%{tag}_yc"), h_i32, st.border);
    let _ = writeln!(out, "{dy_indent}%{tag}_row_off_i = arith.muli {y_nb_i32}, {w_i32} : i32");
    let _ = writeln!(out, "{dy_indent}%{tag}_dy_v = vector.broadcast %{tag}_dy_i : i32 to vector<{lanes}xi32>");

    let dx_lhs = if tot_accs == 1 { format!("%{tag}_ax_res") } else { format!("%{tag}_ax_res:{tot_accs}") };
    let dx_iter: Vec<String> = (0..tot_accs).map(|k| format!("%{tag}_ax_{k} = %{tag}_ay_{k}")).collect();
    let _ = writeln!(out, "{dy_indent}{dx_lhs} = scf.for %{tag}_dxu = %{tag}_idx0 to %{tag}_spx step %{tag}_idx1 iter_args({}) -> ({acc_ty_list}) {{", dx_iter.join(", "));
    let dx_indent = format!("{dy_indent}  ");
    let _ = writeln!(out, "{dx_indent}%{tag}_dxu_i = arith.index_cast %{tag}_dxu : index to i32");
    let _ = writeln!(out, "{dx_indent}%{tag}_dx_i = arith.subi %{tag}_dxu_i, {rx_i32} : i32");
    let _ = writeln!(out, "{dx_indent}%{tag}_xc = arith.addi {x_i32}, %{tag}_dx_i : i32");
    let _ = writeln!(out, "{dx_indent}%{tag}_dx_v = vector.broadcast %{tag}_dx_i : i32 to vector<{lanes}xi32>");
    let _ = writeln!(out, "{dx_indent}%{tag}_nb_i32 = arith.addi %{tag}_row_off_i, %{tag}_xc : i32");
    let _ = writeln!(out, "{dx_indent}%{tag}_nb_base = arith.index_cast %{tag}_nb_i32 : i32 to index");

    let mut s_env = scalar_param_env.clone();
    s_env.insert("dy".to_string(), format!("%{tag}_dy_i"));
    s_env.insert("dx".to_string(), format!("%{tag}_dx_i"));
    let mut shared_vec_lets: HashMap<String, String> = HashMap::new();
    for (li, (ln, lty, le)) in st.step_lets.iter().enumerate() {
        if st.tap_uniform_lets.get(li).copied().unwrap_or(false) {
            let mut sc_em = SsaEmitter::new_scalar(&dx_indent);
            sc_em.set_memref_ctx(cap_dim, false);
            sc_em.set_prefix(&format!("{tag}_qtu_{li}_"));
            let sr = sc_em.emit_expr(le, &s_env)?;
            out.push_str(&sc_em.buf);
            s_env.insert(ln.clone(), sr.clone());
            let bc = format!("%{tag}_qtubc_{li}");
            let _ = writeln!(out, "{dx_indent}{bc} = vector.broadcast {sr} : {} to {}", lty.mlir_scalar(), lty.mlir_vec(lanes));
            shared_vec_lets.insert(ln.clone(), bc);
        }
    }

    let mut next_acc_regs = Vec::with_capacity(tot_accs);
    for (b, b_env) in block_envs.iter().enumerate() {
        let nb_idx_b = format!("%{tag}_nb_idx_{b}");
        let _ = writeln!(out, "{dx_indent}{nb_idx_b} = arith.addi %{tag}_nb_base, %{tag}_boff_{b} : index");
        let mut step_env = b_env.clone();
        step_env.insert("dy".to_string(), format!("%{tag}_dy_v"));
        step_env.insert("dx".to_string(), format!("%{tag}_dx_v"));
        for (i, (an, _, _)) in st.accs.iter().enumerate() {
            step_env.insert(an.clone(), format!("%{tag}_ax_{}", b * n_accs + i));
        }
        for (nb_col, nb_ty) in &st.nb_cols {
            let st_elem = nb_ty.mlir_storage_scalar();
            let mty = memref_ty(st_elem);
            let st_vty = format!("vector<{lanes}x{st_elem}>");
            let nb_reg = format!("%{tag}_nb_{nb_col}_b{b}");
            if *nb_ty == IrType::Bool {
                let raw = format!("%{tag}_nbr_{nb_col}_b{b}");
                let z = format!("%{tag}_nbz_{nb_col}_b{b}");
                let _ = writeln!(out, "{dx_indent}{raw} = vector.load %col_{nb_col}[{nb_idx_b}] : {mty}, {st_vty}");
                let _ = writeln!(out, "{dx_indent}{z} = arith.constant dense<0> : {st_vty}");
                let _ = writeln!(out, "{dx_indent}{nb_reg} = arith.cmpi ne, {raw}, {z} : {st_vty}");
            } else {
                let _ = writeln!(out, "{dx_indent}{nb_reg} = vector.load %col_{nb_col}[{nb_idx_b}] : {mty}, {st_vty}");
            }
            step_env.insert(format!("__nb__{nb_col}"), nb_reg);
        }
        for (k, v) in &shared_vec_lets {
            step_env.insert(k.clone(), v.clone());
        }
        let mut step_em = SsaEmitter::new_vector(lanes, &dx_indent);
        step_em.set_memref_ctx(cap_dim, false);
        step_em.set_row_idx(&format!("%{tag}_cidx_{b}"));
        step_em.set_prefix(&format!("{tag}_st_b{b}_"));
        for (li, (ln, _, le)) in st.step_lets.iter().enumerate() {
            if !st.tap_uniform_lets.get(li).copied().unwrap_or(false) {
                let r = step_em.emit_expr(le, &step_env)?;
                step_env.insert(ln.clone(), r);
            }
        }
        for (_, _, ne) in &st.step_next {
            next_acc_regs.push(step_em.emit_expr(ne, &step_env)?);
        }
        out.push_str(&step_em.buf);
    }

    let _ = writeln!(out, "{dx_indent}scf.yield {} : {acc_ty_list}", next_acc_regs.join(", "));
    let _ = writeln!(out, "{dy_indent}}}");

    let dy_yields: Vec<String> = if tot_accs == 1 { vec![format!("%{tag}_ax_res")] } else { (0..tot_accs).map(|k| format!("%{tag}_ax_res#{k}")).collect() };
    let _ = writeln!(out, "{dy_indent}scf.yield {} : {acc_ty_list}", dy_yields.join(", "));
    let _ = writeln!(out, "{indent}}}");

    for (b, b_env) in block_envs.iter_mut().enumerate() {
        for (i, (an, _, _)) in st.accs.iter().enumerate() {
            let k = b * n_accs + i;
            let ar = if tot_accs == 1 { format!("%{tag}_ay_res") } else { format!("%{tag}_ay_res#{k}") };
            b_env.insert(an.clone(), ar);
        }
        let mut cm_em = SsaEmitter::new_vector(lanes, indent);
        cm_em.set_memref_ctx(cap_dim, false);
        cm_em.set_row_idx(&format!("%{tag}_cidx_{b}"));
        cm_em.set_prefix(&format!("{tag}_cm_b{b}_"));
        let mut stores = Vec::with_capacity(st.commits.len());
        for (dst_col, dst_ty, ce) in &st.commits {
            stores.push((dst_col.clone(), *dst_ty, cm_em.emit_expr(ce, b_env)?));
        }
        out.push_str(&cm_em.buf);
        for (dst_col, dst_ty, val_reg) in stores {
            let st_elem = dst_ty.mlir_storage_scalar();
            let mty = memref_ty(st_elem);
            let st_vty = format!("vector<{lanes}x{st_elem}>");
            let sreg = if dst_ty == IrType::Bool {
                let ext = format!("%{tag}_ext_{dst_col}_b{b}");
                let _ = writeln!(out, "{indent}{ext} = arith.extui {val_reg} : vector<{lanes}xi1> to {st_vty}");
                ext
            } else {
                val_reg
            };
            let _ = writeln!(out, "{indent}vector.store {sreg}, %col_{dst_col}[%{tag}_cidx_{b}] : {mty}, {st_vty}");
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
    let _ = writeln!(out, "module {{");
    let _ = writeln!(out, "  func.func @{entry_sym}(");
    for col in hot_cols {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "    %col_{}: memref<{cap_dim}x{elem}> {{llvm.noalias}},",
            col.name
        );
    }
    if dynamic_capacity && !params.is_empty() {
        let _ = writeln!(
            out,
            "    %out: memref<{tile_steps}xf32> {{llvm.noalias}},"
        );
        let _ = writeln!(
            out,
            "    %params: memref<{}xi32> {{llvm.noalias}}",
            params.len()
        );
    } else {
        let _ = writeln!(
            out,
            "    %out: memref<{tile_steps}xf32> {{llvm.noalias}}"
        );
    }
    let _ = writeln!(out, "  ) attributes {{ llvm.emit_c_interface }} {{");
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
    let _ = writeln!(out, "    scf.for %step = %c0 to %c_steps step %c1 {{");
    let _ = writeln!(
        out,
        "      memref.store %zero_f, %out[%step] : memref<{tile_steps}xf32>"
    );
    let _ = writeln!(out, "      scf.for %y = %c0 to %h_idx_ok step %c1 {{");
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
            None,
            "%cl_idx",
            "%xl_i32",
            "%y_i32",
            &w_i32,
            &h_i32,
            false,
        )?;
        let _ = writeln!(out, "        }}");
    }

    let use_quad = st.passes == 1
        && st.pass_var.is_none()
        && st.states.is_empty()
        && st.after_pass.is_empty()
        && st.border != StencilBorder::Zero
        && st.radius_is_uniform;
    let mid_start = if use_quad {
        let q_lanes = lanes * 4;
        let _ = writeln!(out, "        %c_qlanes = arith.constant {q_lanes} : index");
        let _ = writeln!(out, "        %q_rem = arith.remui %vec_span, %c_qlanes : index");
        let _ = writeln!(out, "        %q_span = arith.subi %vec_span, %q_rem : index");
        let _ = writeln!(out, "        %quad_end = arith.addi %left_end, %q_span : index");
        let _ = writeln!(out, "        scf.for %xq = %left_end to %quad_end step %c_qlanes {{");
        let _ = writeln!(out, "          %xq_i32 = arith.index_cast %xq : index to i32");
        let _ = writeln!(out, "          %cq_idx = arith.addi %y_row_base, %xq : index");
        emit_mlir_stencil_quad_point(
            &mut out, "          ", "qmid", lanes, &cap_dim, hot_cols, st,
            &vec_param_env, &scalar_param_env, "%cq_idx", "%xq_i32", "%y_i32", &w_i32, &h_i32,
        )?;
        let _ = writeln!(out, "        }}");
        "%quad_end"
    } else {
        "%left_end"
    };

    let _ = writeln!(out, "        scf.for %xv = {mid_start} to %vec_end step %c_lanes {{");
    let _ = writeln!(out, "          %xv_i32 = arith.index_cast %xv : index to i32");
    let _ = writeln!(out, "          %cv_idx = arith.addi %y_row_base, %xv : index");
    emit_mlir_stencil_point(
        &mut out, "          ", "mid", Some(lanes), &cap_dim, "", hot_cols, st,
        &vec_param_env, Some(&scalar_param_env), "%cv_idx", "%xv_i32", "%y_i32", &w_i32, &h_i32, true,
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
        None,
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
    let _ = writeln!(out, "module attributes {{");
    let _ = writeln!(out, "  gpu.container_module,");
    let _ = writeln!(
        out,
        "  spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>"
    );
    let _ = writeln!(out, "}} {{");
    let _ = writeln!(out, "  gpu.module @kernels {{");
    let _ = writeln!(out, "    gpu.func @{entry_sym}(");
    for (b_idx, col) in hot_cols.iter().enumerate() {
        let elem = col.ir_ty.mlir_storage_scalar();
        let _ = writeln!(
            out,
            "      %col_{}: memref<{col_dim}x{elem}, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {b_idx})>}},",
            col.name
        );
    }
    let out_binding = hot_cols.len();
    if dynamic_capacity {
        let meta_binding = out_binding + 1;
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}},"
        );
        let _ = writeln!(
            out,
            "      %meta: memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {meta_binding})>}}"
        );
    } else {
        let _ = writeln!(
            out,
            "      %out: memref<{out_dim}xf32, #spirv.storage_class<StorageBuffer>> {{spirv.interface_var_abi = #spirv.interface_var_abi<(0, {out_binding})>}}"
        );
    }
    let _ = writeln!(
        out,
        "    ) kernel attributes {{ spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{wg_size}, 1, 1]> }} {{"
    );
    let _ = writeln!(out, "      %bx = gpu.block_id x");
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

    let mut step_env = env.clone();
    step_env.insert("dx".to_string(), "dx".to_string());
    step_env.insert("dy".to_string(), "dy".to_string());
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
    for (ln, _, le) in &st.step_lets {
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
