use super::*;

pub(crate) fn wgsl_scalar_ty(ty: IrType) -> &'static str {
    match ty {
        IrType::F32 => "f32",
        IrType::I32 => "i32",
        IrType::U32 => "u32",
        IrType::Bool => "bool",
    }
}

pub(crate) fn wgsl_storage_ty(ty: IrType) -> &'static str {
    match ty {
        IrType::F32 => "f32",
        IrType::I32 => "i32",
        IrType::U32 | IrType::Bool => "u32",
    }
}

pub(crate) fn wgsl_from_storage(expr: &str, ty: IrType) -> String {
    if ty == IrType::Bool {
        format!("({expr} != 0u)")
    } else {
        expr.to_string()
    }
}

pub(crate) fn wgsl_to_storage(expr: &str, ty: IrType) -> String {
    if ty == IrType::Bool {
        format!("select(0u, 1u, {expr})")
    } else {
        expr.to_string()
    }
}

fn wgsl_narrow_wrap(expr: &str, decl_ty: ScalarType) -> String {
    match decl_ty {
        ScalarType::U8 => format!("(({expr}) & 0xffu)"),
        ScalarType::U16 => format!("(({expr}) & 0xffffu)"),
        ScalarType::I16 => format!("((({expr}) << 16u) >> 16u)"),
        _ => expr.to_string(),
    }
}

pub(crate) fn fmt_wgsl_f32(v: f32) -> String {
    if !v.is_finite() || v.abs() > 1.0e30 {
        format!("bitcast<f32>(0x{:08x}u)", v.to_bits())
    } else {
        let s = format!("{v:?}");
        format!("{s}f")
    }
}

pub(crate) fn emit_wgsl_params_struct(
    w: &mut String,
    params: &[ParamSpec],
    env: &mut HashMap<String, String>,
) {
    let _ = writeln!(w, "struct ErmineaParams {{");
    let _ = writeln!(w, "  capacity: u32,");
    let _ = writeln!(w, "  num_wgs: u32,");
    let _ = writeln!(w, "  out_word_offset: u32,");
    let _ = writeln!(w, "  final_out_offset: u32,");
    for p in params {
        let ir_ty = IrType::from_scalar(p.ty).unwrap_or(IrType::I32);
        let _ = writeln!(w, "  p_{}: {},", p.name, wgsl_storage_ty(ir_ty));
        env.insert(
            p.name.clone(),
            wgsl_from_storage(&format!("params.p_{}", p.name), ir_ty),
        );
    }
    let rem = params.len() % 4;
    if rem != 0 {
        for pad_i in 0..(4 - rem) {
            let _ = writeln!(w, "  _ppad_{pad_i}: u32,");
        }
    }
    let _ = writeln!(w, "}};\n");
}

pub(crate) fn coerce_wgsl_val(expr_str: &str, from_ty: IrType, to_ty: IrType) -> String {
    if from_ty == to_ty {
        return expr_str.to_string();
    }
    match (from_ty, to_ty) {
        (IrType::I32, IrType::U32) => format!("bitcast<u32>({expr_str})"),
        (IrType::U32, IrType::I32) => format!("bitcast<i32>({expr_str})"),
        (IrType::I32 | IrType::U32, IrType::F32) => format!("f32({expr_str})"),
        (IrType::F32, IrType::I32) => format!(
            "select(select(select(i32(clamp(select(0.0f, {expr_str}, ({expr_str}) == ({expr_str})), -2147483648.0f, 2147483520.0f)), 2147483647i, ({expr_str}) >= 2147483648.0f), bitcast<i32>(0x80000000u), ({expr_str}) <= -2147483648.0f), 0i, ({expr_str}) != ({expr_str}))"
        ),
        (IrType::F32, IrType::U32) => format!(
            "select(select(u32(clamp(select(0.0f, {expr_str}, (({expr_str}) == ({expr_str})) && (({expr_str}) > 0.0f)), 0.0f, 4294967040.0f)), 0xffffffffu, ({expr_str}) >= 4294967296.0f), 0u, (({expr_str}) != ({expr_str})) || (({expr_str}) <= 0.0f))"
        ),
        (IrType::Bool, IrType::F32) => format!("select(0.0f, 1.0f, {expr_str})"),
        (IrType::Bool, IrType::I32) => format!("select(0i, 1i, {expr_str})"),
        (IrType::Bool, IrType::U32) => format!("select(0u, 1u, {expr_str})"),
        _ => expr_str.to_string(),
    }
}

pub(crate) struct WgslEmitter {
    pub(crate) indent: &'static str,
    pub(crate) seq: usize,
    pub(crate) row_idx_expr: String,
    pub(crate) buf: String,
}

impl WgslEmitter {
    pub(crate) fn new(indent: &'static str) -> Self {
        Self {
            indent,
            seq: 0,
            row_idx_expr: "gid".to_string(),
            buf: String::new(),
        }
    }

    pub(crate) fn set_row_idx(&mut self, expr: &str) {
        self.row_idx_expr = expr.to_string();
    }

    fn fresh(&mut self, prefix: &str, ty: IrType, rhs: &str) -> String {
        let id = self.seq;
        self.seq += 1;
        let name = format!("t_{prefix}{id}");
        let _ = writeln!(self.buf, "{}let {name}: {} = {rhs};", self.indent, wgsl_scalar_ty(ty));
        name
    }

    fn emit_wgsl_bounded_coord(&mut self, coord_i32: &str, dim_i32_expr: &str, mode: LookupMode) -> String {
        let d_safe = self.fresh("wds_", IrType::I32, &format!("max({dim_i32_expr}, 1i)"));
        match mode {
            LookupMode::Clamp => self.fresh(
                "wlcl_",
                IrType::I32,
                &format!("clamp({coord_i32}, 0i, {d_safe} - 1i)"),
            ),
            LookupMode::Wrap => {
                let rem = self.fresh("wlrm_", IrType::I32, &format!("{coord_i32} % {d_safe}"));
                self.fresh(
                    "wlwr_",
                    IrType::I32,
                    &format!("select({rem}, {rem} + {d_safe}, {rem} < 0i)"),
                )
            }
            LookupMode::Reflect101 => {
                let r1 = self.fresh(
                    "wlr1_",
                    IrType::I32,
                    &format!("select({coord_i32}, -{coord_i32}, {coord_i32} < 0i)"),
                );
                let r2 = self.fresh(
                    "wlr2_",
                    IrType::I32,
                    &format!("select({r1}, 2i * {d_safe} - 2i - {r1}, {r1} >= {d_safe})"),
                );
                self.fresh(
                    "wlrf_",
                    IrType::I32,
                    &format!("clamp({r2}, 0i, {d_safe} - 1i)"),
                )
            }
        }
    }

    pub(crate) fn emit_expr(
        &mut self,
        expr: &LoweredExpr,
        env: &HashMap<String, String>,
    ) -> Result<(String, IrType), String> {
        match expr {
            LoweredExpr::Col(name, ty) => {
                let v = env
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("unbound column `{name}` during WGSL emission"))?;
                Ok((v, *ty))
            }
            LoweredExpr::RowId(_) => Ok((self.row_idx_expr.clone(), IrType::U32)),
            LoweredExpr::LitF32(v) => Ok((fmt_wgsl_f32(*v), IrType::F32)),
            LoweredExpr::LitI32(v) => {
                let s = if *v == i32::MIN {
                    "bitcast<i32>(0x80000000u)".to_string()
                } else {
                    format!("{v}i")
                };
                Ok((s, IrType::I32))
            }
            LoweredExpr::LitU32(v) => Ok((format!("{v}u"), IrType::U32)),
            LoweredExpr::LitBool(b) => Ok((if *b { "true" } else { "false" }.to_string(), IrType::Bool)),
            LoweredExpr::Div(ty, a, b) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let (rb, tb) = self.emit_expr(b, env)?;
                let ca = coerce_wgsl_val(&ra, ta, *ty);
                let cb = coerce_wgsl_val(&rb, tb, *ty);
                let rhs = match ty {
                    IrType::F32 => format!("{ca} / {cb}"),
                    IrType::U32 => {
                        let z = self.fresh("divz_", IrType::Bool, &format!("{cb} == 0u"));
                        let sb = self.fresh("divs_", IrType::U32, &format!("select({cb}, 1u, {z})"));
                        format!("select({ca} / {sb}, 0u, {z})")
                    }
                    IrType::I32 => {
                        let z = self.fresh("divz_", IrType::Bool, &format!("{cb} == 0i"));
                        let ov = self.fresh("divov_", IrType::Bool, &format!("({ca} == bitcast<i32>(0x80000000u)) && ({cb} == -1i)"));
                        let sb = self.fresh("divs_", IrType::I32, &format!("select({cb}, 1i, {z} || {ov})"));
                        let q = self.fresh("divq_", IrType::I32, &format!("{ca} / {sb}"));
                        format!("select(select({q}, bitcast<i32>(0x80000000u), {ov}), 0i, {z})")
                    }
                    IrType::Bool => format!("{ca} / {cb}"),
                };
                Ok((self.fresh("alu_", *ty, &rhs), *ty))
            }
            LoweredExpr::Add(ty, a, b)
            | LoweredExpr::Sub(ty, a, b)
            | LoweredExpr::Mul(ty, a, b) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let (rb, tb) = self.emit_expr(b, env)?;
                let ca = coerce_wgsl_val(&ra, ta, *ty);
                let cb = coerce_wgsl_val(&rb, tb, *ty);
                let op = match expr {
                    LoweredExpr::Add(..) => "+",
                    LoweredExpr::Sub(..) => "-",
                    _ => "*",
                };
                Ok((self.fresh("alu_", *ty, &format!("{ca} {op} {cb}")), *ty))
            }
            LoweredExpr::Neg(ty, a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let ca = coerce_wgsl_val(&ra, ta, *ty);
                let rhs = if *ty == IrType::U32 {
                    format!("0u - {ca}")
                } else {
                    format!("-{ca}")
                };
                Ok((self.fresh("neg_", *ty, &rhs), *ty))
            }
            LoweredExpr::Fma(a, b, c) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let (rb, tb) = self.emit_expr(b, env)?;
                let (rc, tc) = self.emit_expr(c, env)?;
                let ca = coerce_wgsl_val(&ra, ta, IrType::F32);
                let cb = coerce_wgsl_val(&rb, tb, IrType::F32);
                let cc = coerce_wgsl_val(&rc, tc, IrType::F32);
                Ok((self.fresh("fma_", IrType::F32, &format!("fma({ca}, {cb}, {cc})")), IrType::F32))
            }
            LoweredExpr::BitOp(ty, op, a, b) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let (rb, tb) = self.emit_expr(b, env)?;
                let ca = coerce_wgsl_val(&ra, ta, *ty);
                let rhs = match op {
                    BinIntOp::BitAnd => format!("{ca} & {}", coerce_wgsl_val(&rb, tb, *ty)),
                    BinIntOp::BitOr => format!("{ca} | {}", coerce_wgsl_val(&rb, tb, *ty)),
                    BinIntOp::BitXor => format!("{ca} ^ {}", coerce_wgsl_val(&rb, tb, *ty)),
                    BinIntOp::Shl => format!("{ca} << ({} & 31u)", coerce_wgsl_val(&rb, tb, IrType::U32)),
                    BinIntOp::Shr => format!("{ca} >> ({} & 31u)", coerce_wgsl_val(&rb, tb, IrType::U32)),
                };
                Ok((self.fresh("bit_", *ty, &rhs), *ty))
            }
            LoweredExpr::CmpFloat(pred, a, b) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let (rb, tb) = self.emit_expr(b, env)?;
                let ca = coerce_wgsl_val(&ra, ta, IrType::F32);
                let cb = coerce_wgsl_val(&rb, tb, IrType::F32);
                let op = match pred {
                    FloatCmpPred::Oeq => "==",
                    FloatCmpPred::Une => "!=",
                    FloatCmpPred::Olt => "<",
                    FloatCmpPred::Ole => "<=",
                    FloatCmpPred::Ogt => ">",
                    FloatCmpPred::Oge => ">=",
                };
                Ok((self.fresh("fcmp_", IrType::Bool, &format!("{ca} {op} {cb}")), IrType::Bool))
            }
            LoweredExpr::CmpInt(pred, a, b) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let (rb, tb) = self.emit_expr(b, env)?;
                let cmp_ty = match pred {
                    IntCmpPred::Slt | IntCmpPred::Sle | IntCmpPred::Sgt | IntCmpPred::Sge => IrType::I32,
                    IntCmpPred::Ult | IntCmpPred::Ule | IntCmpPred::Ugt | IntCmpPred::Uge => IrType::U32,
                    IntCmpPred::Eq | IntCmpPred::Ne => {
                        if ta == IrType::I32 || tb == IrType::I32 {
                            IrType::I32
                        } else {
                            IrType::U32
                        }
                    }
                };
                let ca = coerce_wgsl_val(&ra, ta, cmp_ty);
                let cb = coerce_wgsl_val(&rb, tb, cmp_ty);
                let op = match pred {
                    IntCmpPred::Eq => "==",
                    IntCmpPred::Ne => "!=",
                    IntCmpPred::Slt | IntCmpPred::Ult => "<",
                    IntCmpPred::Sle | IntCmpPred::Ule => "<=",
                    IntCmpPred::Sgt | IntCmpPred::Ugt => ">",
                    IntCmpPred::Sge | IntCmpPred::Uge => ">=",
                };
                Ok((self.fresh("icmp_", IrType::Bool, &format!("{ca} {op} {cb}")), IrType::Bool))
            }
            LoweredExpr::Logic(op, a, b) => {
                let (ra, _) = self.emit_expr(a, env)?;
                let (rb, _) = self.emit_expr(b, env)?;
                let sym = match op {
                    LogicOp::And => "&&",
                    LogicOp::Or => "||",
                };
                Ok((self.fresh("log_", IrType::Bool, &format!("{ra} {sym} {rb}")), IrType::Bool))
            }
            LoweredExpr::Not(a) => {
                let (ra, _) = self.emit_expr(a, env)?;
                Ok((self.fresh("not_", IrType::Bool, &format!("!{ra}")), IrType::Bool))
            }
            LoweredExpr::Select {
                ty,
                cond,
                then_e,
                else_e,
                ..
            } => {
                let (rc, _) = self.emit_expr(cond, env)?;
                let (rt, tt) = self.emit_expr(then_e, env)?;
                let (re, te) = self.emit_expr(else_e, env)?;
                let ct = coerce_wgsl_val(&rt, tt, *ty);
                let ce = coerce_wgsl_val(&re, te, *ty);
                // Note WGSL select order: select(false_val, true_val, cond)
                Ok((self.fresh("sel_", *ty, &format!("select({ce}, {ct}, {rc})")), *ty))
            }
            LoweredExpr::ToF32(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                if ta == IrType::F32 {
                    Ok((ra, IrType::F32))
                } else {
                    let c = coerce_wgsl_val(&ra, ta, IrType::F32);
                    Ok((self.fresh("tof_", IrType::F32, &c), IrType::F32))
                }
            }
            LoweredExpr::ToI32(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                if ta == IrType::I32 {
                    Ok((ra, IrType::I32))
                } else {
                    let c = coerce_wgsl_val(&ra, ta, IrType::I32);
                    Ok((self.fresh("toi_", IrType::I32, &c), IrType::I32))
                }
            }
            LoweredExpr::ToU32(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                if ta == IrType::U32 {
                    Ok((ra, IrType::U32))
                } else {
                    let c = coerce_wgsl_val(&ra, ta, IrType::U32);
                    Ok((self.fresh("tou_", IrType::U32, &c), IrType::U32))
                }
            }
            LoweredExpr::UnpackU8(word_e, lane) => {
                let (rw, tw) = self.emit_expr(word_e, env)?;
                let cw = coerce_wgsl_val(&rw, tw, IrType::U32);
                let sh = ((*lane as u32) & 3u32) * 8u32;
                let rhs = if sh == 0 {
                    format!("({cw} & 0xffu)")
                } else {
                    format!("(({cw} >> {sh}u) & 0xffu)")
                };
                Ok((self.fresh("unp8_", IrType::U32, &rhs), IrType::U32))
            }
            LoweredExpr::PackU8x4(lanes) => {
                let mut parts = Vec::with_capacity(4);
                for (i, le) in lanes.iter().enumerate() {
                    let (rl, tl) = self.emit_expr(le, env)?;
                    let cl = coerce_wgsl_val(&rl, tl, IrType::U32);
                    let sh = (i as u32) * 8u32;
                    let term = if sh == 0 {
                        format!("({cl} & 0xffu)")
                    } else {
                        format!("(({cl} & 0xffu) << {sh}u)")
                    };
                    parts.push(term);
                }
                Ok((self.fresh("pk8_", IrType::U32, &parts.join(" | ")), IrType::U32))
            }
            LoweredExpr::Sqrt(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let cf = coerce_wgsl_val(&ra, ta, IrType::F32);
                Ok((self.fresh("sqrt_", IrType::F32, &format!("sqrt({cf})")), IrType::F32))
            }
            LoweredExpr::AbsF32(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let cf = coerce_wgsl_val(&ra, ta, IrType::F32);
                Ok((
                    self.fresh(
                        "absf_",
                        IrType::F32,
                        &format!("bitcast<f32>(bitcast<u32>({cf}) & 0x7fffffffu)"),
                    ),
                    IrType::F32,
                ))
            }
            LoweredExpr::BitcastF32FromI32(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let ci = coerce_wgsl_val(&ra, ta, IrType::I32);
                Ok((self.fresh("bc_", IrType::F32, &format!("bitcast<f32>({ci})")), IrType::F32))
            }
            LoweredExpr::BitcastI32FromF32(a) => {
                let (ra, ta) = self.emit_expr(a, env)?;
                let cf = coerce_wgsl_val(&ra, ta, IrType::F32);
                Ok((self.fresh("bci_", IrType::I32, &format!("bitcast<i32>({cf})")), IrType::I32))
            }
            LoweredExpr::Lookup1d {
                col,
                elem_ty,
                idx,
                mode,
            } => {
                let (ri, ti) = self.emit_expr(idx, env)?;
                let ci = coerce_wgsl_val(&ri, ti, IrType::I32);
                let safe_i = self.emit_wgsl_bounded_coord(&ci, "i32(params.capacity)", *mode);
                Ok((
                    self.fresh(
                        "lkp_",
                        *elem_ty,
                        &wgsl_from_storage(&format!("col_{col}[u32({safe_i})]"), *elem_ty),
                    ),
                    *elem_ty,
                ))
            }
            LoweredExpr::Lookup2d {
                col,
                elem_ty,
                x,
                y,
                mode,
                width_param,
                height_param,
            } => {
                let (rx, tx) = self.emit_expr(x, env)?;
                let (ry, ty) = self.emit_expr(y, env)?;
                let cx = coerce_wgsl_val(&rx, tx, IrType::I32);
                let cy = coerce_wgsl_val(&ry, ty, IrType::I32);
                let w_expr = format!("params.p_{width_param}");
                let h_expr = format!("params.p_{height_param}");
                let sx = self.emit_wgsl_bounded_coord(&cx, &w_expr, *mode);
                let sy = self.emit_wgsl_bounded_coord(&cy, &h_expr, *mode);
                let w_safe = self.fresh("l2w_", IrType::I32, &format!("max({w_expr}, 1i)"));
                let flat = self.fresh("l2f_", IrType::I32, &format!("{sy} * {w_safe} + {sx}"));
                let safe_flat = self.emit_wgsl_bounded_coord(&flat, "i32(params.capacity)", LookupMode::Clamp);
                Ok((
                    self.fresh(
                        "lkp2_",
                        *elem_ty,
                        &wgsl_from_storage(&format!("col_{col}[u32({safe_flat})]"), *elem_ty),
                    ),
                    *elem_ty,
                ))
            }
            LoweredExpr::Let(bindings, body) => {
                let mut local_env = env.clone();
                for (var, vty, ve) in bindings {
                    let (rv, rty) = self.emit_expr(ve, &local_env)?;
                    local_env.insert(var.clone(), coerce_wgsl_val(&rv, rty, *vty));
                }
                self.emit_expr(body, &local_env)
            }
            LoweredExpr::SinWitness { .. }
            | LoweredExpr::ExpWitness { .. }
            | LoweredExpr::Log2Witness { .. }
            | LoweredExpr::Exp2Witness { .. }
            | LoweredExpr::LookupWitness { .. }
            | LoweredExpr::FmaMulWitness { .. } => Err(
                "internal error: SMT witness node cannot appear in concrete WGSL emission"
                    .to_string(),
            ),
        }
    }
}

/// Compiles a `SpecModule` + GPU `ScheduleModule` into a standalone W3C WebGPU Compute WGSL shader
/// implementing VGPR register tiling + bank-conflict-free (`WG_SIZE + 1`) Workgroup-shared SRAM
/// step-parallel monoid reduction (`<= 16 KiB` baseline WebGPU workgroup storage limit).
pub fn compile_webgpu_wgsl_kernel(
    spec: &SpecModule,
    sched: &ScheduleModule,
    requested_kernel: Option<&str>,
) -> Result<String, String> {
    if sched.binds_spec != spec.name {
        return Err(format!(
            "schedule `{}` binds_spec `{}`, expected `{}`",
            sched.name, sched.binds_spec, spec.name
        ));
    }
    let k_sched: &KernelSchedule = if let Some(kname) = requested_kernel {
        sched
            .find_kernel_schedule(kname)
            .ok_or_else(|| format!("kernel_schedule `{kname}` not found in `{}`", sched.name))?
    } else {
        sched
            .kernel_schedules
            .first()
            .ok_or_else(|| format!("schedule `{}` contains no kernel_schedule", sched.name))?
    };
    let k_spec: &KernelSpec = spec
        .find_kernel(&k_sched.kernel_name)
        .ok_or_else(|| format!("kernel `{}` not found in `{}`", k_sched.kernel_name, spec.name))?;
    let tbl: &TableSpec = spec
        .find_table(&k_spec.table)
        .ok_or_else(|| format!("table `{}` not found in `{}`", k_spec.table, spec.name))?;
    let layout = sched
        .find_layout(&tbl.name)
        .ok_or_else(|| format!("missing `(layout {})` in `{}`", tbl.name, sched.name))?;

    if k_sched.tile_steps == 0 || k_sched.tile_steps > 65_536 {
        return Err(format!(
            "`tile_steps` ({}) in schedule `{}` must be in 1..=65536",
            k_sched.tile_steps, sched.name
        ));
    }
    if layout.hot_columns.is_empty() {
        return Err(format!(
            "WebGPU layout for table `{}` in schedule `{}` must declare at least one hot column",
            tbl.name, sched.name
        ));
    }
    let mut hot_cols: Vec<HotColPlan> = Vec::with_capacity(layout.hot_columns.len());
    for c in &layout.hot_columns {
        let cs = tbl
            .find_column(c)
            .ok_or_else(|| format!("hot column `{c}` not found in `{}`", tbl.name))?;
        hot_cols.push(HotColPlan {
            name: c.clone(),
            ty: cs.ty,
            ir_ty: IrType::from_scalar(cs.ty)?,
            mutated: k_spec.is_column_mutated(c),
        });
    }
    for req_col in k_spec.referenced_table_columns(tbl) {
        if !hot_cols.iter().any(|hc| hc.name == req_col) {
            return Err(format!(
                "WebGPU kernel `{}` references column `{req_col}` which is not listed in `(hot ... (cols ...))` of `{}`",
                k_spec.name, sched.name
            ));
        }
    }

    let all_reds = k_spec.all_reduces();
    let mut lowered_reduces: Vec<(ReduceOp, LoweredExpr)> = Vec::with_capacity(all_reds.len());
    for (red_op, expr) in all_reds {
        let ident = red_op.identity_f32();
        let low = lower_typed_expr_with_monoid_for_mlir(
            tbl,
            expr,
            IrType::F32,
            k_sched.contract_fma,
            k_sched.sin_approx,
            ident,
            Some(*red_op),
        )?;
        lowered_reduces.push((*red_op, low));
    }

    let mut lowered_updates = Vec::with_capacity(k_spec.updates.len());
    for (col_name, expr) in &k_spec.updates {
        let cs = tbl
            .find_column(col_name)
            .ok_or_else(|| format!("update target `{col_name}` missing",))?;
        let target_ty = IrType::from_scalar(cs.ty)?;
        let low = lower_typed_expr_for_mlir(
            tbl,
            expr,
            target_ty,
            k_sched.contract_fma,
            k_sched.sin_approx,
            0.0,
        )?;
        lowered_updates.push((col_name.clone(), wrap_narrow_store(low, cs.ty)));
    }

    let mut lowered_scans: Vec<LoweredScan> = Vec::with_capacity(k_spec.scans.len());
    for sc in &k_spec.scans {
        let cs = tbl
            .find_column(&sc.dst_col)
            .ok_or_else(|| format!("scan target `{}` missing", sc.dst_col))?;
        let dst_ty = IrType::from_scalar(cs.ty)?;
        let low = lower_typed_expr_with_monoid_for_mlir(
            tbl,
            &sc.expr,
            dst_ty,
            k_sched.contract_fma,
            k_sched.sin_approx,
            sc.op.identity_f32(),
            Some(sc.op),
        )?;
        lowered_scans.push(LoweredScan {
            mode: sc.mode,
            op: sc.op,
            dst_col: sc.dst_col.clone(),
            dst_ty,
            decl_ty: cs.ty,
            expr: low,
        });
    }

    let mut lowered_compacts: Vec<LoweredCompact> = Vec::with_capacity(k_spec.compacts.len());
    for cp in &k_spec.compacts {
        let low = lower_typed_expr_for_mlir(
            tbl,
            &cp.pred,
            IrType::Bool,
            k_sched.contract_fma,
            k_sched.sin_approx,
            0.0,
        )?;
        lowered_compacts.push(LoweredCompact {
            dst_col: cp.dst_col.clone(),
            pred: low,
        });
    }

    let wg_size: usize = match layout.hot_layout {
        PhysicalLayout::GpuWorkgroupTiled { workgroup_size, .. } => {
            (workgroup_size as usize).clamp(1, 256)
        }
        _ => 64usize,
    };
    let wg_stride = wg_size + 1;
    let tile_steps = k_sched.tile_steps.max(1);

    if let Some(st_spec) = k_spec.stencils.first() {
        if tile_steps > 1 {
            return Err(format!(
                "GPU/WebGPU `stencil_2d` kernel `{}` requires `tile_steps == 1` (got {tile_steps})",
                k_spec.name
            ));
        }
        let st_low = lower_stencil2d_for_mlir(tbl, st_spec, k_sched.contract_fma, k_sched.sin_approx)?;
        return emit_webgpu_wgsl_stencil2d_kernel(
            spec,
            k_spec,
            tbl,
            &hot_cols,
            wg_size,
            tile_steps,
            &st_low,
        );
    }

    if !lowered_scans.is_empty() || !lowered_compacts.is_empty() {
        return emit_webgpu_wgsl_scan_compact_kernel(
            spec,
            k_spec,
            tbl,
            &hot_cols,
            wg_size,
            wg_stride,
            tile_steps,
            &lowered_reduces,
            &lowered_updates,
            &lowered_scans,
            &lowered_compacts,
        );
    }

    let k_red = lowered_reduces.len();
    let out_stride = k_red.max(1);
    // Baseline W3C WebGPU `maxComputeWorkgroupStorageSize` is 16,384 bytes (4,096 f32s).
    let max_sram_floats = 4096usize;
    let mut batch_steps = tile_steps;
    while batch_steps > 1
        && (out_stride * batch_steps * wg_stride > max_sram_floats
            || !tile_steps.is_multiple_of(batch_steps))
    {
        batch_steps -= 1;
    }
    let sram_slab = (batch_steps * wg_stride).max(1);
    let sram_elems = out_stride * sram_slab;

    let mut w = String::new();
    let _ = writeln!(
        w,
        "// Auto-generated by Erminea (`{}::{}` -> W3C WebGPU WGSL Compute)",
        spec.name, k_spec.name
    );
    let _ = writeln!(
        w,
        "// Workgroup={wg_size}, Bank-conflict-free stride={wg_stride}, TileSteps={tile_steps}, SramBatch={batch_steps}\n"
    );
    let mut param_env: HashMap<String, String> = HashMap::new();
    emit_wgsl_params_struct(&mut w, &tbl.params, &mut param_env);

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
    let out_binding = hot_cols.len();
    let param_binding = hot_cols.len() + 1;
    let final_out_binding = hot_cols.len() + 2;
    if k_red > 0 {
        let _ = writeln!(
            w,
            "@group(0) @binding({out_binding}) var<storage, read_write> out_buf: array<f32>;"
        );
    }
    let _ = writeln!(
        w,
        "@group(0) @binding({param_binding}) var<uniform> params: ErmineaParams;"
    );
    if k_red > 0 {
        let _ = writeln!(
            w,
            "@group(0) @binding({final_out_binding}) var<storage, read_write> final_out_buf: array<f32>;"
        );
    }
    let _ = writeln!(w);

    let _ = writeln!(w, "const WG_SIZE: u32 = {wg_size}u;");
    let _ = writeln!(w, "const WG_STRIDE: u32 = {wg_stride}u;");
    let _ = writeln!(w, "const TILE_STEPS: u32 = {tile_steps}u;");
    let _ = writeln!(w, "const BATCH_STEPS: u32 = {batch_steps}u;");
    if k_red == 1 {
        let (red_op, _) = lowered_reduces[0];
        let _ = writeln!(w, "const REDUCE_IDENT: f32 = {};", fmt_wgsl_f32(red_op.identity_f32()));
        let _ = writeln!(w, "\nvar<workgroup> wg_sram: array<f32, {sram_elems}>;\n");
    } else if k_red > 1 {
        let _ = writeln!(w, "const NUM_REDUCES: u32 = {k_red}u;");
        let _ = writeln!(w, "const SRAM_SLAB: u32 = {sram_slab}u;");
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                w,
                "const REDUCE_IDENT_{rk}: f32 = {};",
                fmt_wgsl_f32(red_op.identity_f32())
            );
        }
        emit_wgsl_multi_red_helpers(&mut w, &lowered_reduces);
        let _ = writeln!(w, "\nvar<workgroup> wg_sram: array<f32, {sram_elems}>;\n");
    }

    let _ = writeln!(w, "@compute @workgroup_size({wg_size}, 1, 1)");
    let _ = writeln!(w, "fn main(");
    let _ = writeln!(w, "  @builtin(local_invocation_id) lid: vec3<u32>,");
    let _ = writeln!(w, "  @builtin(workgroup_id) wid: vec3<u32>,");
    let _ = writeln!(w, ") {{");
    let _ = writeln!(w, "  let tx: u32 = lid.x;");
    let _ = writeln!(w, "  let bx: u32 = wid.y * 32768u + wid.x;");
    let _ = writeln!(w, "  if (bx >= params.num_wgs) {{ return; }}");
    let _ = writeln!(w, "  let gid: u32 = bx * WG_SIZE + tx;");
    let _ = writeln!(w, "  let in_bounds: bool = gid < params.capacity;\n");

    for col in hot_cols.iter().filter(|c| ref_cols.contains(&c.name)) {
        let z = match col.ir_ty {
            IrType::F32 => "0.0f",
            IrType::I32 => "0i",
            IrType::U32 => "0u",
            IrType::Bool => "false",
        };
        let _ = writeln!(w, "  var r_{}: {} = {z};", col.name, wgsl_scalar_ty(col.ir_ty));
    }
    let _ = writeln!(w, "  if (in_bounds) {{");
    for col in hot_cols.iter().filter(|c| ref_cols.contains(&c.name)) {
        let _ = writeln!(
            w,
            "    r_{} = {};",
            col.name,
            wgsl_from_storage(&format!("col_{}[gid]", col.name), col.ir_ty)
        );
    }
    let _ = writeln!(w, "  }}\n");

    let mut env: HashMap<String, String> = param_env;
    for col in hot_cols.iter().filter(|c| ref_cols.contains(&c.name)) {
        env.insert(col.name.clone(), format!("r_{}", col.name));
    }

    let _ = writeln!(
        w,
        "  for (var chunk_base: u32 = 0u; chunk_base < TILE_STEPS; chunk_base = chunk_base + BATCH_STEPS) {{"
    );
    let _ = writeln!(
        w,
        "    for (var sub_s: u32 = 0u; sub_s < BATCH_STEPS; sub_s = sub_s + 1u) {{"
    );

    let mut emitter = WgslEmitter::new("      ");
    let mut sample_vars: Vec<String> = Vec::with_capacity(k_red);
    for (_, red_expr) in &lowered_reduces {
        let (sv, sty) = emitter.emit_expr(red_expr, &env)?;
        sample_vars.push(coerce_wgsl_val(&sv, sty, IrType::F32));
    }

    let mut next_vals: Vec<(String, String)> = Vec::with_capacity(lowered_updates.len());
    for (u_col, u_expr) in &lowered_updates {
        let target_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let (uv, uty) = emitter.emit_expr(u_expr, &env)?;
        next_vals.push((u_col.clone(), coerce_wgsl_val(&uv, uty, target_ty)));
    }
    w.push_str(&emitter.buf);

    if k_red == 1 {
        let _ = writeln!(
            w,
            "      wg_sram[sub_s * WG_STRIDE + tx] = select(REDUCE_IDENT, {}, in_bounds);",
            sample_vars[0]
        );
    } else {
        for (rk, sv) in sample_vars.iter().enumerate() {
            let _ = writeln!(
                w,
                "      wg_sram[{rk}u * SRAM_SLAB + sub_s * WG_STRIDE + tx] = select(REDUCE_IDENT_{rk}, {sv}, in_bounds);"
            );
        }
    }
    for (ui, (u_col, uv)) in next_vals.iter().enumerate() {
        let u_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let _ = writeln!(w, "      let _ermn_nxt_{ui}: {} = {uv};", wgsl_scalar_ty(u_ty));
    }
    for (ui, (u_col, _)) in next_vals.iter().enumerate() {
        let _ = writeln!(w, "      r_{u_col} = _ermn_nxt_{ui};");
    }
    let _ = writeln!(w, "    }}\n");

    if k_red == 1 {
        let (red_op, _) = lowered_reduces[0];
        let _ = writeln!(w, "    workgroupBarrier();");
        let _ = writeln!(
            w,
            "    for (var rs: u32 = tx; rs < BATCH_STEPS; rs = rs + WG_SIZE) {{"
        );
        let _ = writeln!(w, "      let r_base: u32 = rs * WG_STRIDE;");
        let _ = writeln!(w, "      var acc: f32 = REDUCE_IDENT;");
        let _ = writeln!(w, "      for (var k: u32 = 0u; k < WG_SIZE; k = k + 1u) {{");
        let _ = writeln!(w, "        let rv: f32 = wg_sram[r_base + k];");
        let comb = match red_op {
            ReduceOp::Add | ReduceOp::Count => "acc + rv",
            ReduceOp::Min => "min(acc, rv)",
            ReduceOp::Max => "max(acc, rv)",
        };
        let _ = writeln!(w, "        acc = {comb};");
        let _ = writeln!(w, "      }}");
        let _ = writeln!(w, "      let abs_s: u32 = chunk_base + rs;");
        let _ = writeln!(
            w,
            "      out_buf[params.out_word_offset + abs_s * params.num_wgs + bx] = acc;"
        );
        let _ = writeln!(w, "    }}");
        if batch_steps < tile_steps {
            let _ = writeln!(w, "    workgroupBarrier();");
        }
    } else if k_red > 1 {
        let _ = writeln!(w, "    workgroupBarrier();");
        let _ = writeln!(
            w,
            "    for (var rs: u32 = tx; rs < BATCH_STEPS; rs = rs + WG_SIZE) {{"
        );
        let _ = writeln!(w, "      let r_base: u32 = rs * WG_STRIDE;");
        let _ = writeln!(w, "      let abs_s: u32 = chunk_base + rs;");
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(w, "      var acc_{rk}: f32 = REDUCE_IDENT_{rk};");
            let _ = writeln!(w, "      for (var k: u32 = 0u; k < WG_SIZE; k = k + 1u) {{");
            let _ = writeln!(
                w,
                "        let rv_{rk}: f32 = wg_sram[{rk}u * SRAM_SLAB + r_base + k];"
            );
            let comb = match red_op {
                ReduceOp::Add | ReduceOp::Count => format!("acc_{rk} + rv_{rk}"),
                ReduceOp::Min => format!("min(acc_{rk}, rv_{rk})"),
                ReduceOp::Max => format!("max(acc_{rk}, rv_{rk})"),
            };
            let _ = writeln!(w, "        acc_{rk} = {comb};");
            let _ = writeln!(w, "      }}");
            let _ = writeln!(
                w,
                "      out_buf[params.out_word_offset + (abs_s * NUM_REDUCES + {rk}u) * params.num_wgs + bx] = acc_{rk};"
            );
        }
        let _ = writeln!(w, "    }}");
        if batch_steps < tile_steps {
            let _ = writeln!(w, "    workgroupBarrier();");
        }
    }
    let _ = writeln!(w, "  }}\n");

    if hot_cols.iter().any(|c| c.mutated) {
        let _ = writeln!(w, "  if (in_bounds) {{");
        for col in hot_cols.iter().filter(|c| c.mutated) {
            let _ = writeln!(
                w,
                "    col_{}[gid] = {};",
                col.name,
                wgsl_to_storage(&format!("r_{}", col.name), col.ir_ty)
            );
        }
        let _ = writeln!(w, "  }}");
    }
    let _ = writeln!(w, "}}");

    emit_wgsl_reduce_finalize(&mut w, &lowered_reduces);
    Ok(w)
}

fn emit_wgsl_reduce_finalize(w: &mut String, lowered_reduces: &[(ReduceOp, LoweredExpr)]) {
    let k_red = lowered_reduces.len();
    if k_red == 0 {
        return;
    }
    let _ = writeln!(w, "\nvar<workgroup> finalize_sram: array<f32, 64>;\n");
    let _ = writeln!(w, "@compute @workgroup_size(64, 1, 1)");
    let _ = writeln!(w, "fn reduce_finalize(");
    let _ = writeln!(w, "  @builtin(local_invocation_id) lid: vec3<u32>,");
    let _ = writeln!(w, "  @builtin(workgroup_id) wid: vec3<u32>,");
    let _ = writeln!(w, ") {{");
    let _ = writeln!(w, "  let tx: u32 = lid.x;");
    let _ = writeln!(w, "  let slot_idx: u32 = wid.x;");
    let _ = writeln!(w, "  let nw: u32 = params.num_wgs;");
    let _ = writeln!(w, "  let base: u32 = params.out_word_offset + slot_idx * nw;");
    if k_red == 1 {
        let (red_op, _) = lowered_reduces[0];
        let pair_comb = match red_op {
            ReduceOp::Add | ReduceOp::Count => "lhs + rhs",
            ReduceOp::Min => "min(lhs, rhs)",
            ReduceOp::Max => "max(lhs, rhs)",
        };
        let _ = writeln!(w, "  var acc: f32 = REDUCE_IDENT;");
        let _ = writeln!(w, "  for (var w: u32 = tx; w < nw; w = w + 64u) {{");
        let _ = writeln!(w, "    let lhs: f32 = acc;");
        let _ = writeln!(w, "    let rhs: f32 = out_buf[base + w];");
        let _ = writeln!(w, "    acc = {pair_comb};");
        let _ = writeln!(w, "  }}");
        let _ = writeln!(w, "  finalize_sram[tx] = acc;");
        let _ = writeln!(w, "  workgroupBarrier();");
        let _ = writeln!(w, "  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {{");
        let _ = writeln!(w, "    if (tx < stride) {{");
        let _ = writeln!(w, "      let lhs: f32 = finalize_sram[tx];");
        let _ = writeln!(w, "      let rhs: f32 = finalize_sram[tx + stride];");
        let _ = writeln!(w, "      finalize_sram[tx] = {pair_comb};");
        let _ = writeln!(w, "    }}");
        let _ = writeln!(w, "    workgroupBarrier();");
        let _ = writeln!(w, "  }}");
    } else {
        let _ = writeln!(w, "  let rk: u32 = slot_idx % NUM_REDUCES;");
        let _ = writeln!(w, "  var acc: f32 = erminea_multi_red_ident(rk);");
        let _ = writeln!(w, "  for (var w: u32 = tx; w < nw; w = w + 64u) {{");
        let _ = writeln!(w, "    acc = erminea_multi_red_combine(rk, acc, out_buf[base + w]);");
        let _ = writeln!(w, "  }}");
        let _ = writeln!(w, "  finalize_sram[tx] = acc;");
        let _ = writeln!(w, "  workgroupBarrier();");
        let _ = writeln!(w, "  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {{");
        let _ = writeln!(w, "    if (tx < stride) {{");
        let _ = writeln!(
            w,
            "      finalize_sram[tx] = erminea_multi_red_combine(rk, finalize_sram[tx], finalize_sram[tx + stride]);"
        );
        let _ = writeln!(w, "    }}");
        let _ = writeln!(w, "    workgroupBarrier();");
        let _ = writeln!(w, "  }}");
    }
    let _ = writeln!(w, "  if (tx == 0u) {{");
    let _ = writeln!(w, "    final_out_buf[params.final_out_offset + slot_idx] = finalize_sram[0u];");
    let _ = writeln!(w, "  }}");
    let _ = writeln!(w, "}}");
}

fn emit_wgsl_hillis_steele_inclusive(
    w: &mut String,
    indent: &str,
    wg_arr: &str,
    op: ReduceOp,
    wg_size: usize,
    wg_stride: usize,
) -> usize {
    let mut src_off = 0usize;
    let mut st = 1usize;
    while st < wg_size {
        let dst_off = if src_off == 0 { wg_stride } else { 0 };
        let comb = wgsl_monoid_combine(
            op,
            &format!("{wg_arr}[{src_off}u + tx - {st}u]"),
            &format!("{wg_arr}[{src_off}u + tx]"),
        );
        let _ = writeln!(
            w,
            "{indent}if (tx >= {st}u) {{ {wg_arr}[{dst_off}u + tx] = {comb}; }} else {{ {wg_arr}[{dst_off}u + tx] = {wg_arr}[{src_off}u + tx]; }}"
        );
        let _ = writeln!(w, "{indent}workgroupBarrier();");
        src_off = dst_off;
        st <<= 1;
    }
    src_off
}

pub(crate) fn wgsl_monoid_ident_for(op: ReduceOp, ir_ty: IrType, decl_ty: ScalarType) -> String {
    match ir_ty {
        IrType::F32 => fmt_wgsl_f32(op.identity_f32()),
        IrType::I32 => {
            let v = op.identity_i32_for(decl_ty);
            if v == i32::MIN {
                "bitcast<i32>(0x80000000u)".to_string()
            } else {
                format!("{v}i")
            }
        }
        IrType::U32 => format!("{}u", op.identity_u32_for(decl_ty)),
        IrType::Bool => "false".to_string(),
    }
}

fn emit_wgsl_multi_red_helpers(w: &mut String, lowered_reduces: &[(ReduceOp, LoweredExpr)]) {
    let _ = writeln!(w, "\nfn erminea_multi_red_ident(rk: u32) -> f32 {{");
    let _ = writeln!(w, "  switch (rk) {{");
    for (rk, (rop, _)) in lowered_reduces.iter().enumerate() {
        let _ = writeln!(
            w,
            "    case {rk}u: {{ return {}; }}",
            fmt_wgsl_f32(rop.identity_f32())
        );
    }
    let _ = writeln!(w, "    default: {{ return 0.0f; }}");
    let _ = writeln!(w, "  }}");
    let _ = writeln!(w, "}}");
    let _ = writeln!(w, "fn erminea_multi_red_combine(rk: u32, lhs: f32, rhs: f32) -> f32 {{");
    let _ = writeln!(w, "  switch (rk) {{");
    for (rk, (rop, _)) in lowered_reduces.iter().enumerate() {
        let comb = match rop {
            ReduceOp::Add | ReduceOp::Count => "lhs + rhs",
            ReduceOp::Min => "min(lhs, rhs)",
            ReduceOp::Max => "max(lhs, rhs)",
        };
        let _ = writeln!(w, "    case {rk}u: {{ return {comb}; }}");
    }
    let _ = writeln!(w, "    default: {{ return lhs + rhs; }}");
    let _ = writeln!(w, "  }}");
    let _ = writeln!(w, "}}");
}

pub(crate) fn wgsl_monoid_combine(op: ReduceOp, lhs: &str, rhs: &str) -> String {
    match op {
        ReduceOp::Add | ReduceOp::Count => format!("({lhs} + {rhs})"),
        ReduceOp::Min => format!("min({lhs}, {rhs})"),
        ReduceOp::Max => format!("max({lhs}, {rhs})"),
    }
}

fn wgsl_spine_load(slot_expr: &str, ty: IrType) -> String {
    match ty {
        IrType::F32 => format!("bitcast<f32>(scan_spine_buf[{slot_expr}])"),
        IrType::I32 => format!("bitcast<i32>(scan_spine_buf[{slot_expr}])"),
        _ => format!("scan_spine_buf[{slot_expr}]"),
    }
}

fn wgsl_spine_store(val_expr: &str, ty: IrType) -> String {
    match ty {
        IrType::F32 | IrType::I32 => format!("bitcast<u32>({val_expr})"),
        _ => val_expr.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_webgpu_wgsl_scan_compact_kernel(
    spec: &SpecModule,
    k_spec: &KernelSpec,
    tbl: &TableSpec,
    hot_cols: &[HotColPlan],
    wg_size: usize,
    wg_stride: usize,
    tile_steps: usize,
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
    lowered_scans: &[LoweredScan],
    lowered_compacts: &[LoweredCompact],
) -> Result<String, String> {
    let k_red = lowered_reduces.len();
    let ping_pong_elems = 2 * wg_stride;
    let mut w = String::new();
    let _ = writeln!(
        w,
        "// Auto-generated by Erminea (`{}::{}` -> W3C WebGPU WGSL Cooperative Parallel Scan/Compact)",
        spec.name, k_spec.name
    );
    let mut param_env: HashMap<String, String> = HashMap::new();
    emit_wgsl_params_struct(&mut w, &tbl.params, &mut param_env);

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
    let out_binding = hot_cols.len();
    let param_binding = hot_cols.len() + 1;
    let final_out_binding = hot_cols.len() + 2;
    let spine_binding = hot_cols.len() + 3;
    if k_red > 0 {
        let _ = writeln!(
            w,
            "@group(0) @binding({out_binding}) var<storage, read_write> out_buf: array<f32>;"
        );
    }
    let _ = writeln!(
        w,
        "@group(0) @binding({param_binding}) var<uniform> params: ErmineaParams;"
    );
    if k_red > 0 {
        let _ = writeln!(
            w,
            "@group(0) @binding({final_out_binding}) var<storage, read_write> final_out_buf: array<f32>;"
        );
    }
    // Multi-workgroup scan/compact spine buffer (per-slot stride = params.num_wgs + 1u;
    // final element of each slot stores the grand total). Not referenced by single-wg `fn main`.
    let _ = writeln!(
        w,
        "@group(0) @binding({spine_binding}) var<storage, read_write> scan_spine_buf: array<u32>;"
    );
    let _ = writeln!(w);
    let _ = writeln!(w, "const WG_SIZE: u32 = {wg_size}u;");
    let _ = writeln!(w, "const WG_STRIDE: u32 = {wg_stride}u;");
    let _ = writeln!(w, "const TILE_STEPS: u32 = {tile_steps}u;");
    if k_red == 1 {
        let (red_op, _) = lowered_reduces[0];
        let _ = writeln!(
            w,
            "const REDUCE_IDENT: f32 = {};",
            fmt_wgsl_f32(red_op.identity_f32())
        );
    } else if k_red > 1 {
        let _ = writeln!(w, "const NUM_REDUCES: u32 = {k_red}u;");
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                w,
                "const REDUCE_IDENT_{rk}: f32 = {};",
                fmt_wgsl_f32(red_op.identity_f32())
            );
        }
        emit_wgsl_multi_red_helpers(&mut w, lowered_reduces);
    }
    let _ = writeln!(w, "var<workgroup> wg_f32: array<f32, {ping_pong_elems}>;");
    let _ = writeln!(w, "var<workgroup> wg_u32: array<u32, {ping_pong_elems}>;");
    let _ = writeln!(w, "var<workgroup> wg_i32: array<i32, {ping_pong_elems}>;
");

    let _ = writeln!(w, "@compute @workgroup_size({wg_size}, 1, 1)");
    let _ = writeln!(
        w,
        "fn main(@builtin(local_invocation_id) lid: vec3<u32>) {{"
    );
    let _ = writeln!(w, "  let tx: u32 = lid.x;");
    let _ = writeln!(
        w,
        "  for (var step: u32 = 0u; step < TILE_STEPS; step = step + 1u) {{"
    );
    if k_red == 1 {
        let _ = writeln!(w, "    var red_carry: f32 = REDUCE_IDENT;");
    } else {
        for rk in 0..k_red {
            let _ = writeln!(w, "    var red_carry_{rk}: f32 = REDUCE_IDENT_{rk};");
        }
    }
    for (si, sc) in lowered_scans.iter().enumerate() {
        let _ = writeln!(
            w,
            "    var scarry_{si}: {} = {};",
            wgsl_scalar_ty(sc.dst_ty),
            wgsl_monoid_ident_for(sc.op, sc.dst_ty, sc.decl_ty)
        );
    }
    for ci in 0..lowered_compacts.len() {
        let _ = writeln!(w, "    var ccarry_{ci}: u32 = 0u;");
    }

    let _ = writeln!(
        w,
        "    for (var tile_base: u32 = 0u; tile_base < params.capacity; tile_base = tile_base + WG_SIZE) {{"
    );
    let _ = writeln!(w, "      let idx: u32 = tile_base + tx;");
    let _ = writeln!(w, "      let in_bounds: bool = idx < params.capacity;");

    let mut env: HashMap<String, String> = param_env.clone();
    let rhs_read_cols = collect_kernel_rhs_read_cols(
        lowered_reduces,
        lowered_updates,
        lowered_scans,
        lowered_compacts,
    );
    for col in hot_cols.iter().filter(|c| ref_cols.contains(&c.name)) {
        if lowered_compacts.iter().any(|c| c.dst_col == col.name)
            && !lowered_updates.iter().any(|(u, _)| u == &col.name)
            && !rhs_read_cols.contains(&col.name)
        {
            continue;
        }
        let z = match col.ir_ty {
            IrType::F32 => "0.0f",
            IrType::I32 => "0i",
            IrType::U32 => "0u",
            IrType::Bool => "false",
        };
        let _ = writeln!(
            w,
            "      var r_{}: {} = {z};",
            col.name,
            wgsl_scalar_ty(col.ir_ty)
        );
        let _ = writeln!(
            w,
            "      if (in_bounds) {{ r_{} = {}; }}",
            col.name,
            wgsl_from_storage(&format!("col_{}[idx]", col.name), col.ir_ty)
        );
        env.insert(col.name.clone(), format!("r_{}", col.name));
    }

    let mut emitter_a = WgslEmitter::new("      ");
    emitter_a.set_row_idx("idx");
    let mut sample_vars: Vec<String> = Vec::with_capacity(k_red);
    for (_, red_expr) in lowered_reduces {
        let (sv, sty) = emitter_a.emit_expr(red_expr, &env)?;
        sample_vars.push(coerce_wgsl_val(&sv, sty, IrType::F32));
    }
    let mut next_vals: Vec<(String, String)> = Vec::with_capacity(lowered_updates.len());
    for (u_col, u_expr) in lowered_updates {
        let target_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let (uv, uty) = emitter_a.emit_expr(u_expr, &env)?;
        next_vals.push((u_col.clone(), coerce_wgsl_val(&uv, uty, target_ty)));
    }
    w.push_str(&emitter_a.buf);
    for (rk, sv) in sample_vars.iter().enumerate() {
        let _ = writeln!(w, "      let _ermn_red_{rk}: f32 = {sv};");
    }
    for (ui, (u_col, uv)) in next_vals.iter().enumerate() {
        let u_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let _ = writeln!(w, "      let _ermn_nxt_{ui}: {} = {uv};", wgsl_scalar_ty(u_ty));
    }
    for (ui, (u_col, _)) in next_vals.iter().enumerate() {
        let u_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let _ = writeln!(w, "      r_{u_col} = _ermn_nxt_{ui};");
        let _ = writeln!(
            w,
            "      if (in_bounds) {{ col_{u_col}[idx] = {}; }}",
            wgsl_to_storage(&format!("r_{u_col}"), u_ty)
        );
    }

    if k_red == 1 {
        let (red_op, _) = &lowered_reduces[0];
        let _ = writeln!(
            w,
            "      wg_f32[tx] = select(REDUCE_IDENT, _ermn_red_0, in_bounds);"
        );
        let _ = writeln!(w, "      workgroupBarrier();");
        let src_off =
            emit_wgsl_hillis_steele_inclusive(&mut w, "      ", "wg_f32", *red_op, wg_size, wg_stride);
        let tile_last = src_off + wg_size - 1;
        let next_c = wgsl_monoid_combine(*red_op, "red_carry", &format!("wg_f32[{tile_last}u]"));
        let _ = writeln!(w, "      red_carry = {next_c};");
        let _ = writeln!(w, "      workgroupBarrier();");
    } else {
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                w,
                "      wg_f32[tx] = select(REDUCE_IDENT_{rk}, _ermn_red_{rk}, in_bounds);"
            );
            let _ = writeln!(w, "      workgroupBarrier();");
            let src_off = emit_wgsl_hillis_steele_inclusive(
                &mut w,
                "      ",
                "wg_f32",
                *red_op,
                wg_size,
                wg_stride,
            );
            let tile_last = src_off + wg_size - 1;
            let next_c = wgsl_monoid_combine(
                *red_op,
                &format!("red_carry_{rk}"),
                &format!("wg_f32[{tile_last}u]"),
            );
            let _ = writeln!(w, "      red_carry_{rk} = {next_c};");
            let _ = writeln!(w, "      workgroupBarrier();");
        }
    }

    let mut emitter_b = WgslEmitter::new("      ");
    emitter_b.set_row_idx("idx");
    emitter_b.seq = 10_000;
    let mut scan_vars = Vec::with_capacity(lowered_scans.len());
    for sc in lowered_scans {
        let (sv, sty) = emitter_b.emit_expr(&sc.expr, &env)?;
        scan_vars.push(coerce_wgsl_val(&sv, sty, sc.dst_ty));
    }
    let mut comp_vars = Vec::with_capacity(lowered_compacts.len());
    for cp in lowered_compacts {
        let (pv, _) = emitter_b.emit_expr(&cp.pred, &env)?;
        comp_vars.push(pv);
    }
    w.push_str(&emitter_b.buf);

    for (si, sc) in lowered_scans.iter().enumerate() {
        let wg_arr = match sc.dst_ty {
            IrType::F32 => "wg_f32",
            IrType::I32 => "wg_i32",
            _ => "wg_u32",
        };
        let ident_s = wgsl_monoid_ident_for(sc.op, sc.dst_ty, sc.decl_ty);
        let _ = writeln!(
            w,
            "      {wg_arr}[tx] = select({ident_s}, {}, in_bounds);",
            scan_vars[si]
        );
        let _ = writeln!(w, "      workgroupBarrier();");
        let src_off =
            emit_wgsl_hillis_steele_inclusive(&mut w, "      ", wg_arr, sc.op, wg_size, wg_stride);
        let loc_expr = match sc.mode {
            ScanMode::Inclusive => format!("{wg_arr}[{src_off}u + tx]"),
            ScanMode::Exclusive => {
                let _ = writeln!(
                    w,
                    "      var sloc_{si}: {} = {ident_s};",
                    wgsl_scalar_ty(sc.dst_ty)
                );
                let _ = writeln!(
                    w,
                    "      if (tx > 0u) {{ sloc_{si} = {wg_arr}[{src_off}u + tx - 1u]; }}"
                );
                format!("sloc_{si}")
            }
        };
        let gout = wgsl_monoid_combine(sc.op, &format!("scarry_{si}"), &loc_expr);
        let gout_w = wgsl_narrow_wrap(&gout, sc.decl_ty);
        let _ = writeln!(
            w,
            "      if (in_bounds) {{ col_{}[idx] = {gout_w}; }}",
            sc.dst_col
        );
        let tile_last = src_off + wg_size - 1;
        let ncarry = wgsl_monoid_combine(
            sc.op,
            &format!("scarry_{si}"),
            &format!("{wg_arr}[{tile_last}u]"),
        );
        let _ = writeln!(w, "      scarry_{si} = {ncarry};");
        let _ = writeln!(w, "      workgroupBarrier();");
    }

    for (ci, cp) in lowered_compacts.iter().enumerate() {
        let dst_ty = hot_cols
            .iter()
            .find(|c| c.name == cp.dst_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::U32);
        let _ = writeln!(
            w,
            "      let cact_{ci}: bool = in_bounds && ({});",
            comp_vars[ci]
        );
        let _ = writeln!(w, "      wg_u32[tx] = select(0u, 1u, cact_{ci});");
        let _ = writeln!(w, "      workgroupBarrier();");
        let src_off = emit_wgsl_hillis_steele_inclusive(&mut w, "      ", "wg_u32", ReduceOp::Add, wg_size, wg_stride);
        let _ = writeln!(w, "      var coff_{ci}: u32 = 0u;");
        let _ = writeln!(
            w,
            "      if (tx > 0u) {{ coff_{ci} = wg_u32[{src_off}u + tx - 1u]; }}"
        );
        let val_expr = if dst_ty == IrType::I32 {
            "bitcast<i32>(idx)"
        } else {
            "idx"
        };
        let _ = writeln!(
            w,
            "      if (cact_{ci}) {{ col_{}[ccarry_{ci} + coff_{ci}] = {val_expr}; }}",
            cp.dst_col
        );
        let tile_last = src_off + wg_size - 1;
        let _ = writeln!(
            w,
            "      ccarry_{ci} = ccarry_{ci} + wg_u32[{tile_last}u];"
        );
        let _ = writeln!(w, "      workgroupBarrier();");
    }

    let _ = writeln!(w, "    }}");
    if k_red == 1 {
        let _ = writeln!(
            w,
            "    if (tx == 0u) {{ out_buf[params.out_word_offset + step] = red_carry; }}"
        );
    } else {
        for rk in 0..k_red {
            let _ = writeln!(
                w,
                "    if (tx == 0u) {{ out_buf[params.out_word_offset + step * NUM_REDUCES + {rk}u] = red_carry_{rk}; }}"
            );
        }
    }
    for (ci, cp) in lowered_compacts.iter().enumerate() {
        let dst_ty = hot_cols
            .iter()
            .find(|c| c.name == cp.dst_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::U32);
        let sentinel = if dst_ty == IrType::I32 {
            "-1i"
        } else {
            "0xffffffffu"
        };
        let _ = writeln!(
            w,
            "    for (var tail_{ci}: u32 = ccarry_{ci} + tx; tail_{ci} < params.capacity; tail_{ci} = tail_{ci} + WG_SIZE) {{ col_{}[tail_{ci}] = {sentinel}; }}",
            cp.dst_col
        );
    }
    let _ = writeln!(w, "    workgroupBarrier();");
    let _ = writeln!(w, "  }}");
    let _ = writeln!(w, "}}");

    // Multi-workgroup 3-pass scan/compact entrypoints (1 step per dispatch triple):
    //   1) `scan_wg_local`: `dispatchWorkgroups(ceil(cap / WG_SIZE), 1, 1)`
    //   2) `scan_wg_spine`: `dispatchWorkgroups(1, 1, 1)`
    //   3) `scan_wg_scatter`: `dispatchWorkgroups(ceil(cap / WG_SIZE), 1, 1)`
    let _ = writeln!(w, "\n@compute @workgroup_size({wg_size}, 1, 1)");
    let _ = writeln!(
        w,
        "fn scan_wg_local(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let _ = writeln!(w, "  let tx: u32 = lid.x;");
    let _ = writeln!(w, "  let bx: u32 = wid.y * 32768u + wid.x;");
    let _ = writeln!(w, "  if (bx >= params.num_wgs) {{ return; }}");
    let _ = writeln!(w, "  let idx: u32 = bx * WG_SIZE + tx;");
    let _ = writeln!(w, "  let in_bounds: bool = idx < params.capacity;");
    let _ = writeln!(w, "  let nw_stride: u32 = params.num_wgs + 1u;");
    let mut mw_env: HashMap<String, String> = param_env.clone();
    for col in hot_cols.iter().filter(|c| ref_cols.contains(&c.name)) {
        if lowered_compacts.iter().any(|c| c.dst_col == col.name)
            && !lowered_updates.iter().any(|(u, _)| u == &col.name)
            && !rhs_read_cols.contains(&col.name)
        {
            continue;
        }
        let z = match col.ir_ty {
            IrType::F32 => "0.0f",
            IrType::I32 => "0i",
            IrType::U32 => "0u",
            IrType::Bool => "false",
        };
        let _ = writeln!(
            w,
            "  var r_{}: {} = {z};",
            col.name,
            wgsl_scalar_ty(col.ir_ty)
        );
        let _ = writeln!(
            w,
            "  if (in_bounds) {{ r_{} = {}; }}",
            col.name,
            wgsl_from_storage(&format!("col_{}[idx]", col.name), col.ir_ty)
        );
        mw_env.insert(col.name.clone(), format!("r_{}", col.name));
    }
    let mut mw_em_a = WgslEmitter::new("  ");
    mw_em_a.set_row_idx("idx");
    let mut mw_red_vars = Vec::with_capacity(k_red);
    for (_, red_expr) in lowered_reduces {
        let (rv, rty) = mw_em_a.emit_expr(red_expr, &mw_env)?;
        mw_red_vars.push(coerce_wgsl_val(&rv, rty, IrType::F32));
    }
    let mut mw_next_vals: Vec<(String, String)> = Vec::with_capacity(lowered_updates.len());
    for (u_col, u_expr) in lowered_updates {
        let target_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let (uv, uty) = mw_em_a.emit_expr(u_expr, &mw_env)?;
        mw_next_vals.push((u_col.clone(), coerce_wgsl_val(&uv, uty, target_ty)));
    }
    w.push_str(&mw_em_a.buf);
    for (rk, rv) in mw_red_vars.iter().enumerate() {
        let _ = writeln!(w, "  let _ermn_mwred_{rk}: f32 = {rv};");
    }
    for (ui, (u_col, uv)) in mw_next_vals.iter().enumerate() {
        let u_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let _ = writeln!(w, "  let _ermn_mwnxt_{ui}: {} = {uv};", wgsl_scalar_ty(u_ty));
    }
    for (ui, (u_col, _)) in mw_next_vals.iter().enumerate() {
        let u_ty = hot_cols
            .iter()
            .find(|c| &c.name == u_col)
            .map(|c| c.ir_ty)
            .unwrap_or(IrType::F32);
        let _ = writeln!(w, "  r_{u_col} = _ermn_mwnxt_{ui};");
        let _ = writeln!(
            w,
            "  if (in_bounds) {{ col_{u_col}[idx] = {}; }}",
            wgsl_to_storage(&format!("r_{u_col}"), u_ty)
        );
    }
    let mut mw_em_b = WgslEmitter::new("  ");
    mw_em_b.set_row_idx("idx");
    mw_em_b.seq = 20_000;
    let mut mw_scan_vars = Vec::with_capacity(lowered_scans.len());
    for sc in lowered_scans {
        let (sv, sty) = mw_em_b.emit_expr(&sc.expr, &mw_env)?;
        mw_scan_vars.push(coerce_wgsl_val(&sv, sty, sc.dst_ty));
    }
    let mut mw_comp_vars = Vec::with_capacity(lowered_compacts.len());
    for cp in lowered_compacts {
        let (pv, _) = mw_em_b.emit_expr(&cp.pred, &mw_env)?;
        mw_comp_vars.push(pv);
    }
    w.push_str(&mw_em_b.buf);
    if k_red == 1 {
        let (red_op, _) = lowered_reduces[0];
        let _ = writeln!(
            w,
            "  wg_f32[tx] = select(REDUCE_IDENT, _ermn_mwred_0, in_bounds);"
        );
        let _ = writeln!(w, "  workgroupBarrier();");
        let _ = writeln!(w, "  if (tx == 0u) {{");
        let _ = writeln!(w, "    var mracc: f32 = REDUCE_IDENT;");
        let _ = writeln!(w, "    for (var mk: u32 = 0u; mk < WG_SIZE; mk = mk + 1u) {{");
        let comb = wgsl_monoid_combine(red_op, "mracc", "wg_f32[mk]");
        let _ = writeln!(w, "      mracc = {comb};");
        let _ = writeln!(w, "    }}");
        let _ = writeln!(w, "    out_buf[params.out_word_offset + bx] = mracc;");
        let _ = writeln!(w, "  }}");
        let _ = writeln!(w, "  workgroupBarrier();");
    } else if k_red > 1 {
        for (rk, (red_op, _)) in lowered_reduces.iter().enumerate() {
            let _ = writeln!(
                w,
                "  wg_f32[tx] = select(REDUCE_IDENT_{rk}, _ermn_mwred_{rk}, in_bounds);"
            );
            let _ = writeln!(w, "  workgroupBarrier();");
            let _ = writeln!(w, "  if (tx == 0u) {{");
            let _ = writeln!(w, "    var mracc_{rk}: f32 = REDUCE_IDENT_{rk};");
            let _ = writeln!(w, "    for (var mk: u32 = 0u; mk < WG_SIZE; mk = mk + 1u) {{");
            let comb = wgsl_monoid_combine(*red_op, &format!("mracc_{rk}"), "wg_f32[mk]");
            let _ = writeln!(w, "      mracc_{rk} = {comb};");
            let _ = writeln!(w, "    }}");
            let _ = writeln!(
                w,
                "    out_buf[params.out_word_offset + {rk}u * params.num_wgs + bx] = mracc_{rk};"
            );
            let _ = writeln!(w, "  }}");
            let _ = writeln!(w, "  workgroupBarrier();");
        }
    }
    for (si, sc) in lowered_scans.iter().enumerate() {
        let wg_arr = match sc.dst_ty {
            IrType::F32 => "wg_f32",
            IrType::I32 => "wg_i32",
            _ => "wg_u32",
        };
        let ident_s = wgsl_monoid_ident_for(sc.op, sc.dst_ty, sc.decl_ty);
        let _ = writeln!(
            w,
            "  {wg_arr}[tx] = select({ident_s}, {}, in_bounds);",
            mw_scan_vars[si]
        );
        let _ = writeln!(w, "  workgroupBarrier();");
        let src_off =
            emit_wgsl_hillis_steele_inclusive(&mut w, "  ", wg_arr, sc.op, wg_size, wg_stride);
        match sc.mode {
            ScanMode::Inclusive => {
                let _ = writeln!(
                    w,
                    "  if (in_bounds) {{ col_{}[idx] = {wg_arr}[{src_off}u + tx]; }}",
                    sc.dst_col
                );
            }
            ScanMode::Exclusive => {
                let _ = writeln!(
                    w,
                    "  var msloc_{si}: {} = {ident_s};",
                    wgsl_scalar_ty(sc.dst_ty)
                );
                let _ = writeln!(
                    w,
                    "  if (tx > 0u) {{ msloc_{si} = {wg_arr}[{src_off}u + tx - 1u]; }}"
                );
                let _ = writeln!(
                    w,
                    "  if (in_bounds) {{ col_{}[idx] = msloc_{si}; }}",
                    sc.dst_col
                );
            }
        }
        let tile_last = src_off + wg_size - 1;
        let stored = wgsl_spine_store(&format!("{wg_arr}[{tile_last}u]"), sc.dst_ty);
        let _ = writeln!(
            w,
            "  if (tx == {}u) {{ scan_spine_buf[{si}u * nw_stride + bx] = {stored}; }}",
            wg_size - 1
        );
        let _ = writeln!(w, "  workgroupBarrier();");
    }
    let n_scans = lowered_scans.len();
    for (ci, _cp) in lowered_compacts.iter().enumerate() {
        let _ = writeln!(
            w,
            "  let mcact_{ci}: bool = in_bounds && ({});",
            mw_comp_vars[ci]
        );
        let _ = writeln!(w, "  wg_u32[tx] = select(0u, 1u, mcact_{ci});");
        let _ = writeln!(w, "  workgroupBarrier();");
        let src_off = emit_wgsl_hillis_steele_inclusive(&mut w, "  ", "wg_u32", ReduceOp::Add, wg_size, wg_stride);
        let tile_last = src_off + wg_size - 1;
        let _ = writeln!(
            w,
            "  if (tx == {}u) {{ scan_spine_buf[{}u * nw_stride + bx] = wg_u32[{tile_last}u]; }}",
            wg_size - 1,
            n_scans + ci
        );
        let _ = writeln!(w, "  workgroupBarrier();");
    }
    let _ = writeln!(w, "}}");

    let _ = writeln!(w, "\n@compute @workgroup_size({wg_size}, 1, 1)");
    let _ = writeln!(
        w,
        "fn scan_wg_spine(@builtin(local_invocation_id) lid: vec3<u32>) {{"
    );
    let _ = writeln!(w, "  let tx: u32 = lid.x;");
    let _ = writeln!(w, "  let nw: u32 = params.num_wgs;");
    let _ = writeln!(w, "  let nw_stride: u32 = nw + 1u;");
    for (si, sc) in lowered_scans.iter().enumerate() {
        let wg_arr = match sc.dst_ty {
            IrType::F32 => "wg_f32",
            IrType::I32 => "wg_i32",
            _ => "wg_u32",
        };
        let scalar_ty = wgsl_scalar_ty(sc.dst_ty);
        let ident_s = wgsl_monoid_ident_for(sc.op, sc.dst_ty, sc.decl_ty);
        let _ = writeln!(w, "  let sp_base_{si}: u32 = {si}u * nw_stride;");
        let _ = writeln!(w, "  var sp_carry_{si}: {scalar_ty} = {ident_s};");
        let _ = writeln!(
            w,
            "  for (var base: u32 = 0u; base < nw; base = base + WG_SIZE) {{"
        );
        let _ = writeln!(w, "    let gi: u32 = base + tx;");
        let _ = writeln!(w, "    var sv_{si}: {scalar_ty} = {ident_s};");
        let loaded = wgsl_spine_load(&format!("sp_base_{si} + gi"), sc.dst_ty);
        let _ = writeln!(w, "    if (gi < nw) {{ sv_{si} = {loaded}; }}");
        let _ = writeln!(w, "    {wg_arr}[tx] = sv_{si};");
        let _ = writeln!(w, "    workgroupBarrier();");
        let src_off =
            emit_wgsl_hillis_steele_inclusive(&mut w, "    ", wg_arr, sc.op, wg_size, wg_stride);
        let _ = writeln!(w, "    var sexcl_{si}: {scalar_ty} = {ident_s};");
        let _ = writeln!(
            w,
            "    if (tx > 0u) {{ sexcl_{si} = {wg_arr}[{src_off}u + tx - 1u]; }}"
        );
        let gout = wgsl_monoid_combine(sc.op, &format!("sp_carry_{si}"), &format!("sexcl_{si}"));
        let stored = wgsl_spine_store(&gout, sc.dst_ty);
        let _ = writeln!(
            w,
            "    if (gi < nw) {{ scan_spine_buf[sp_base_{si} + gi] = {stored}; }}"
        );
        let tile_last = src_off + wg_size - 1;
        let ncarry = wgsl_monoid_combine(
            sc.op,
            &format!("sp_carry_{si}"),
            &format!("{wg_arr}[{tile_last}u]"),
        );
        let _ = writeln!(w, "    sp_carry_{si} = {ncarry};");
        let _ = writeln!(w, "    workgroupBarrier();");
        let _ = writeln!(w, "  }}");
        let tot_stored = wgsl_spine_store(&format!("sp_carry_{si}"), sc.dst_ty);
        let _ = writeln!(
            w,
            "  if (tx == 0u) {{ scan_spine_buf[sp_base_{si} + nw] = {tot_stored}; }}"
        );
    }
    for (ci, _cp) in lowered_compacts.iter().enumerate() {
        let slot = n_scans + ci;
        let _ = writeln!(w, "  let cp_base_{ci}: u32 = {slot}u * nw_stride;");
        let _ = writeln!(w, "  var cp_carry_{ci}: u32 = 0u;");
        let _ = writeln!(
            w,
            "  for (var base: u32 = 0u; base < nw; base = base + WG_SIZE) {{"
        );
        let _ = writeln!(w, "    let gi: u32 = base + tx;");
        let _ = writeln!(w, "    var cv_{ci}: u32 = 0u;");
        let _ = writeln!(
            w,
            "    if (gi < nw) {{ cv_{ci} = scan_spine_buf[cp_base_{ci} + gi]; }}"
        );
        let _ = writeln!(w, "    wg_u32[tx] = cv_{ci};");
        let _ = writeln!(w, "    workgroupBarrier();");
        let src_off = emit_wgsl_hillis_steele_inclusive(&mut w, "    ", "wg_u32", ReduceOp::Add, wg_size, wg_stride);
        let _ = writeln!(w, "    var cexcl_{ci}: u32 = 0u;");
        let _ = writeln!(
            w,
            "    if (tx > 0u) {{ cexcl_{ci} = wg_u32[{src_off}u + tx - 1u]; }}"
        );
        let _ = writeln!(
            w,
            "    if (gi < nw) {{ scan_spine_buf[cp_base_{ci} + gi] = cp_carry_{ci} + cexcl_{ci}; }}"
        );
        let tile_last = src_off + wg_size - 1;
        let _ = writeln!(w, "    cp_carry_{ci} = cp_carry_{ci} + wg_u32[{tile_last}u];");
        let _ = writeln!(w, "    workgroupBarrier();");
        let _ = writeln!(w, "  }}");
        let _ = writeln!(
            w,
            "  if (tx == 0u) {{ scan_spine_buf[cp_base_{ci} + nw] = cp_carry_{ci}; }}"
        );
    }
    let _ = writeln!(w, "}}");

    let _ = writeln!(w, "\n@compute @workgroup_size({wg_size}, 1, 1)");
    let _ = writeln!(
        w,
        "fn scan_wg_scatter(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let _ = writeln!(w, "  let tx: u32 = lid.x;");
    let _ = writeln!(w, "  let bx: u32 = wid.y * 32768u + wid.x;");
    let _ = writeln!(w, "  if (bx >= params.num_wgs) {{ return; }}");
    let _ = writeln!(w, "  let idx: u32 = bx * WG_SIZE + tx;");
    let _ = writeln!(w, "  let in_bounds: bool = idx < params.capacity;");
    let _ = writeln!(w, "  let nw: u32 = params.num_wgs;");
    let _ = writeln!(w, "  let nw_stride: u32 = nw + 1u;");
    if !lowered_compacts.is_empty() {
        let mut sc_env: HashMap<String, String> = param_env;
        for col in hot_cols.iter().filter(|c| ref_cols.contains(&c.name)) {
            if lowered_compacts.iter().any(|c| c.dst_col == col.name)
                && !rhs_read_cols.contains(&col.name)
                && !lowered_updates.iter().any(|(u, _)| u == &col.name)
                && !lowered_scans.iter().any(|s| s.dst_col == col.name)
            {
                continue;
            }
            let z = match col.ir_ty {
                IrType::F32 => "0.0f",
                IrType::I32 => "0i",
                IrType::U32 => "0u",
                IrType::Bool => "false",
            };
            let _ = writeln!(
                w,
                "  var r_{}: {} = {z};",
                col.name,
                wgsl_scalar_ty(col.ir_ty)
            );
            let _ = writeln!(
                w,
                "  if (in_bounds) {{ r_{} = {}; }}",
                col.name,
                wgsl_from_storage(&format!("col_{}[idx]", col.name), col.ir_ty)
            );
            sc_env.insert(col.name.clone(), format!("r_{}", col.name));
        }
        let mut sc_em = WgslEmitter::new("  ");
        sc_em.set_row_idx("idx");
        sc_em.seq = 30_000;
        let mut sc_comp_vars = Vec::with_capacity(lowered_compacts.len());
        for cp in lowered_compacts {
            let (pv, _) = sc_em.emit_expr(&cp.pred, &sc_env)?;
            sc_comp_vars.push(pv);
        }
        w.push_str(&sc_em.buf);
        for (ci, cp) in lowered_compacts.iter().enumerate() {
            let dst_ty = hot_cols
                .iter()
                .find(|c| c.name == cp.dst_col)
                .map(|c| c.ir_ty)
                .unwrap_or(IrType::U32);
            let slot = n_scans + ci;
            let _ = writeln!(
                w,
                "  let scact_{ci}: bool = in_bounds && ({});",
                sc_comp_vars[ci]
            );
            let _ = writeln!(w, "  wg_u32[tx] = select(0u, 1u, scact_{ci});");
            let _ = writeln!(w, "  workgroupBarrier();");
            let src_off = emit_wgsl_hillis_steele_inclusive(&mut w, "  ", "wg_u32", ReduceOp::Add, wg_size, wg_stride);
            let _ = writeln!(w, "  var scoff_{ci}: u32 = 0u;");
            let _ = writeln!(
                w,
                "  if (tx > 0u) {{ scoff_{ci} = wg_u32[{src_off}u + tx - 1u]; }}"
            );
            let _ = writeln!(
                w,
                "  let cbase_{ci}: u32 = scan_spine_buf[{slot}u * nw_stride + bx];"
            );
            let val_expr = if dst_ty == IrType::I32 {
                "bitcast<i32>(idx)"
            } else {
                "idx"
            };
            let _ = writeln!(
                w,
                "  if (scact_{ci}) {{ col_{}[cbase_{ci} + scoff_{ci}] = {val_expr}; }}",
                cp.dst_col
            );
            let sentinel = if dst_ty == IrType::I32 {
                "-1i"
            } else {
                "0xffffffffu"
            };
            let _ = writeln!(
                w,
                "  let ctotal_{ci}: u32 = scan_spine_buf[{slot}u * nw_stride + nw];"
            );
            let _ = writeln!(
                w,
                "  if (idx >= ctotal_{ci} && in_bounds) {{ col_{}[idx] = {sentinel}; }}",
                cp.dst_col
            );
            let _ = writeln!(w, "  workgroupBarrier();");
        }
    }
    for (si, sc) in lowered_scans.iter().enumerate() {
        let off_val = wgsl_spine_load(&format!("{si}u * nw_stride + bx"), sc.dst_ty);
        let comb = wgsl_monoid_combine(
            sc.op,
            &format!("sc_off_{si}"),
            &format!("col_{}[idx]", sc.dst_col),
        );
        let comb_w = wgsl_narrow_wrap(&comb, sc.decl_ty);
        let _ = writeln!(
            w,
            "  let sc_off_{si}: {} = {off_val};",
            wgsl_scalar_ty(sc.dst_ty)
        );
        let _ = writeln!(
            w,
            "  if (in_bounds) {{ col_{}[idx] = {comb_w}; }}",
            sc.dst_col
        );
    }
    let _ = writeln!(w, "}}");

    emit_wgsl_reduce_finalize(&mut w, lowered_reduces);
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched_ast::parse_schedule_sexp;
    use erminea_spec::parse_spec_sexp;

    #[test]
    fn compiles_mixed_int_float_where_max_mlir_for_cpu_and_gpu() {
        let spec_src = r#"
        (spec telemetry
          (table Events (key id u32) (capacity 256)
            (col flags u32 (range 0 255))
            (col status i32 (range 100 599))
            (col latency f32 (range 0.5 250.0))
            (col streak u32 (range 0 100))
            (col trace u64))
          (kernel max_sla (table Events)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (reduce max (where (and (= (& flags 3) 3) (>= status 500)) latency))
            (update streak (if (>= status 500) (+ streak 1) 0))))
        "#;
        let cpu_s = r#"
        (schedule cpu_t (binds_spec telemetry)
          (layout Events
            (hot (aosoa (lanes 8) (align 64)) (cols flags status latency streak))
            (cold (soa (align 64)) (cols trace)))
          (kernel_schedule max_sla
            (target cpu "+avx2,+fma")
            (tile_steps 16)
            (contract_fma true)))
        "#;
        let gpu_s = r#"
        (schedule gpu_t (binds_spec telemetry)
          (layout Events
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols flags status latency streak))
            (cold (soa (align 64)) (cols trace)))
          (kernel_schedule max_sla
            (target gpu "spirv1.6-vulkan1.3")
            (tile_steps 16)
            (stage_workgroup_shared true)
            (gpu_tree_reduce true)
            (device_local_vram true)
            (contract_fma true)))
        "#;

        let spec = parse_spec_sexp(spec_src).unwrap();
        let cs = parse_schedule_sexp(cpu_s).unwrap();
        let gs = parse_schedule_sexp(gpu_s).unwrap();

        let cp = compile_kernel_plan(&spec, &cs, None).unwrap();
        assert!(cp.mlir_source.contains("vector.reduction <maxnumf>"));
        assert!(cp.mlir_source.contains("memref<256xi32>"));

        let gp = compile_kernel_plan(&spec, &gs, None).unwrap();
        assert!(gp.mlir_source.contains("memref<256xi32, #spirv.storage_class<StorageBuffer>>"));
        assert!(gp.mlir_source.contains("%wg_red"));

        let wgsl = compile_webgpu_wgsl_kernel(&spec, &gs, None).unwrap();
        assert!(wgsl.contains("@compute @workgroup_size(64, 1, 1)"));
        assert!(wgsl.contains("var<workgroup> wg_sram: array<f32,"));
        assert!(wgsl.contains("workgroupBarrier();"));
        assert!(wgsl.contains("acc = max(acc, rv);"));
        assert!(wgsl.contains("fn reduce_finalize("));
    }

    #[test]
    fn compiles_scan_and_compact_mlir_and_wgsl_for_cpu_and_gpu() {
        let spec_src = r#"
        (spec ui_scan_test
          (table Boxes (key id u32) (capacity 128)
            (col flags u32 (range 0 7))
            (col w f32 (range 10.0 200.0))
            (col x f32 (range 0.0 25600.0))
            (col vis_ids u32 (range 0 128)))
          (kernel layout_pass (table Boxes)
            (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
            (update w (if (= (& flags 1) 1) w 0.0))
            (scan exclusive add x (where (= (& flags 1) 1) w))
            (compact vis_ids (= (& flags 1) 1))))
        "#;
        let cpu_s = r#"
        (schedule cpu_sc (binds_spec ui_scan_test)
          (layout Boxes (hot (aosoa (lanes 8) (align 64)) (cols flags w x vis_ids)))
          (kernel_schedule layout_pass (target cpu "+avx2,+fma") (tile_steps 8)))
        "#;
        let gpu_s = r#"
        (schedule gpu_sc (binds_spec ui_scan_test)
          (layout Boxes (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols flags w x vis_ids)))
          (kernel_schedule layout_pass (target gpu "spirv1.6-vulkan1.3") (tile_steps 8) (device_local_vram true)))
        "#;
        let spec = parse_spec_sexp(spec_src).unwrap();
        let cs = parse_schedule_sexp(cpu_s).unwrap();
        let gs = parse_schedule_sexp(gpu_s).unwrap();

        let cp = compile_kernel_plan(&spec, &cs, None).unwrap();
        assert!(!cp.gpu_single_workgroup);
        assert!(cp.mlir_source.contains("vector.load"));
        assert!(cp.mlir_source.contains("%pb_res:2 = scf.for %r"));
        assert!(cp.mlir_source.contains("%c_neg1_i32 = arith.constant -1 : i32"));

        let gp = compile_kernel_plan(&spec, &gs, None).unwrap();
        assert!(gp.gpu_single_workgroup);
        assert_eq!(gp.gpu_num_workgroups, 1);
        assert!(gp.mlir_source.contains("%wg_f32 = memref.alloc()"));
        assert!(gp.mlir_source.contains("%wg_i32 = memref.alloc()"));
        assert!(gp.mlir_source.contains("gpu.barrier"));

        let wgsl = compile_webgpu_wgsl_kernel(&spec, &gs, None).unwrap();
        assert!(wgsl.contains("Cooperative Parallel Scan/Compact"));
        assert!(wgsl.contains("0xffffffffu"));
    }

    #[test]
    fn compiles_2d_stencil_exp_neg_and_multi_kernel_to_cpu_spirv_wasm_and_wgsl() {
        let spec_src = r#"
        (spec img2d_ir
          (table Grid (key id u32) (capacity 64)
            (grid img_w img_h)
            (param img_w i32 8 (range 1 1024))
            (param img_h i32 8 (range 1 1024))
            (param rad i32 2 (range 0 3))
            (param inv_2s2 f32 0.25 (range 0.01 2.0))
            (col src u32)
            (col blurred f32)
            (col med u32))

          (kernel gauss_h (table Grid)
            (equivalence (max_abs_err 1e-3))
            (stencil_2d
              (axis x)
              (radius 3 rad)
              (border reflect101)
              (acc (ws f32 0.0) (acc_v f32 0.0))
              (step
                (let w (exp_neg (* (to_f32 (* dx dx)) inv_2s2)))
                (next (ws (+ ws w)) (acc_v (fma w (to_f32 (nb src)) acc_v))))
              (commit (update blurred (/ acc_v ws)))))

          (kernel median_3x3 (table Grid)
            (equivalence (exact_bits))
            (stencil_2d
              (axis xy)
              (radius 1 1)
              (border clamp)
              (passes 8 bit_i)
              (state (base i32 0))
              (acc (cnt i32 0))
              (step
                (let bit (<< 1 (- 7 bit_i)))
                (let thr (+ base (- bit 1)))
                (next (cnt (+ cnt (if (<= (to_i32 (nb src)) thr) 1 0)))))
              (after_pass
                (base (+ base (if (< cnt 5) (<< 1 (- 7 bit_i)) 0))))
              (commit (update med (to_u32 base))))))
        "#;
        let cpu_s = r#"
        (schedule cpu_s (binds_spec img2d_ir)
          (layout Grid
            (hot (aosoa (lanes 8) (align 64)) (cols src blurred med)))
          (kernel_schedule gauss_h
            (target cpu "+avx2,+fma")
            (tile_steps 1)
            (contract_fma false))
          (kernel_schedule median_3x3
            (target cpu "+avx2,+fma")
            (tile_steps 1)
            (contract_fma false)))
        "#;
        let gpu_s = r#"
        (schedule gpu_s (binds_spec img2d_ir)
          (layout Grid
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols src blurred med)))
          (kernel_schedule gauss_h
            (target gpu "vulkan1.3")
            (tile_steps 1)
            (contract_fma false))
          (kernel_schedule median_3x3
            (target gpu "vulkan1.3")
            (tile_steps 1)
            (contract_fma false)))
        "#;
        let spec = parse_spec_sexp(spec_src).unwrap();
        let cs = parse_schedule_sexp(cpu_s).unwrap();
        let gs = parse_schedule_sexp(gpu_s).unwrap();

        let p0_cpu = compile_dynamic_kernel_plan(&spec, &cs, Some("gauss_h")).unwrap();
        let p1_cpu = compile_dynamic_kernel_plan(&spec, &cs, Some("median_3x3")).unwrap();
        let p0_gpu = compile_dynamic_kernel_plan(&spec, &gs, Some("gauss_h")).unwrap();
        let p1_gpu = compile_dynamic_kernel_plan(&spec, &gs, Some("median_3x3")).unwrap();
        let wgsl0 = compile_webgpu_wgsl_kernel(&spec, &gs, Some("gauss_h")).unwrap();
        let wgsl1 = compile_webgpu_wgsl_kernel(&spec, &gs, Some("median_3x3")).unwrap();
        assert!(wgsl0.contains("bitcast<f32>") && wgsl0.contains("erminea_border"));
        assert!(wgsl1.contains("for (var pass_i: i32 = 0i; pass_i < 8i;"));

        if let (Some(tc), _) = crate::probe_mlir_toolchain() {
            let merged = crate::MlirToolchain::merge_cpu_mlir_modules(&[
                p0_cpu.mlir_source.clone(),
                p1_cpu.mlir_source.clone(),
            ])
            .unwrap();
            let tmp_obj = std::env::temp_dir().join("erminea_test_2d.o");
            let tmp_spv0 = std::env::temp_dir().join("erminea_test_2d_0.spv");
            let tmp_spv1 = std::env::temp_dir().join("erminea_test_2d_1.spv");
            let tmp_wasm = std::env::temp_dir().join("erminea_test_2d.wasm");
            tc.compile_cpu_object(&merged, &tmp_obj).unwrap();
            tc.compile_gpu_spirv(&p0_gpu.mlir_source, &tmp_spv0).unwrap();
            tc.compile_gpu_spirv(&p1_gpu.mlir_source, &tmp_spv1).unwrap();
            let def_p: Vec<u32> = spec.tables[0].params.iter().map(|p| p.default_bits).collect();
            let wasm_sz = tc
                .compile_wasm_simd128_multi(
                    &merged,
                    &[p0_cpu.entry_symbol, p1_cpu.entry_symbol],
                    3,
                    &def_p,
                    1,
                    8,
                    &[1, 1],
                    &tmp_wasm,
                )
                .unwrap();
            assert!(wasm_sz > 100);
            let _ = std::fs::remove_file(&tmp_obj);
            let _ = std::fs::remove_file(&tmp_spv0);
            let _ = std::fs::remove_file(&tmp_spv1);
            let _ = std::fs::remove_file(&tmp_wasm);
        }
    }


    #[test]
    fn compiles_pure_def_lookup_1d_2d_and_sqrt_log2_exp2_to_cpu_spirv_wasm_and_wgsl() {
        let spec_src = r#"
        (spec dsp_lut_ir
          (def (sq x) (* x x))
          (def (rms2 a b) (sqrt (* 0.5 (+ (sq a) (sq b)))))
          (def (db_to_lin db) (exp2 (* db 0.1660964)))
          (def (lin_to_db lin) (* (log2 lin) 6.0205999))

          (table AudioGrid (key id u32) (capacity 64)
            (grid gw gh)
            (param gw i32 8 (range 1 1024))
            (param gh i32 8 (range 1 1024))
            (param delay i32 3 (range 0 63))
            (col ring f32 (range -1.0 1.0))
            (col curve_2d f32 (range -12.0 12.0))
            (col out_sig f32 (range -64.0 64.0)))

          (kernel synth_fx (table AudioGrid)
            (equivalence (max_abs_err 5.0e-4) (forbid_nan_inf true))
            (update out_sig
              (let ((tap_a (lookup ring (- (to_i32 id) delay) wrap))
                    (tap_b (lookup ring (+ (to_i32 id) 1) clamp))
                    (gx (& (to_i32 id) 7))
                    (gy (>> (to_i32 id) 3))
                    (db (lookup_2d curve_2d (- gx 1) (+ gy 1) reflect101))
                    (env (rms2 tap_a tap_b)))
                (* (db_to_lin db) (+ tap_a (* 0.05 (lin_to_db (+ env 0.125)))))))
            (reduce add out_sig)))
        "#;
        let cpu_s = r#"
        (schedule cpu_s (binds_spec dsp_lut_ir)
          (layout AudioGrid
            (hot (aosoa (lanes 8) (align 64)) (cols ring curve_2d out_sig)))
          (kernel_schedule synth_fx
            (target cpu "+avx2,+fma")
            (tile_steps 1)
            (contract_fma true)))
        "#;
        let gpu_s = r#"
        (schedule gpu_s (binds_spec dsp_lut_ir)
          (layout AudioGrid
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols ring curve_2d out_sig)))
          (kernel_schedule synth_fx
            (target gpu "vulkan1.3")
            (tile_steps 1)
            (contract_fma true)))
        "#;
        let spec = parse_spec_sexp(spec_src).unwrap();
        let cs = parse_schedule_sexp(cpu_s).unwrap();
        let gs = parse_schedule_sexp(gpu_s).unwrap();

        let p_cpu_static = compile_kernel_plan(&spec, &cs, Some("synth_fx")).unwrap();
        let p_cpu_dyn = compile_dynamic_kernel_plan(&spec, &cs, Some("synth_fx")).unwrap();
        let p_gpu_static = compile_kernel_plan(&spec, &gs, Some("synth_fx")).unwrap();
        let p_gpu_dyn = compile_dynamic_kernel_plan(&spec, &gs, Some("synth_fx")).unwrap();
        let wgsl = compile_webgpu_wgsl_kernel(&spec, &gs, Some("synth_fx")).unwrap();

        assert!(p_cpu_dyn.mlir_source.contains("math.sqrt"));
        assert!(p_cpu_dyn.mlir_source.contains("vector.gather"));
        assert!(p_gpu_dyn.mlir_source.contains("math.sqrt"));
        assert!(wgsl.contains("sqrt("));
        assert!(wgsl.contains("bitcast<u32>"));
        assert!(wgsl.contains("bitcast<f32>"));
        assert!(wgsl.contains("col_ring[u32("));
        assert!(wgsl.contains("col_curve_2d[u32("));

        if let (Some(tc), _) = crate::probe_mlir_toolchain() {
            let pid = std::process::id();
            let tmp_obj_s = std::env::temp_dir().join(format!("erminea_dsp_lut_s_{pid}.o"));
            let tmp_obj_d = std::env::temp_dir().join(format!("erminea_dsp_lut_d_{pid}.o"));
            let tmp_spv_s = std::env::temp_dir().join(format!("erminea_dsp_lut_s_{pid}.spv"));
            let tmp_spv_d = std::env::temp_dir().join(format!("erminea_dsp_lut_d_{pid}.spv"));
            let tmp_wasm = std::env::temp_dir().join(format!("erminea_dsp_lut_{pid}.wasm"));

            tc.compile_cpu_object(&p_cpu_static.mlir_source, &tmp_obj_s).unwrap();
            tc.compile_cpu_object(&p_cpu_dyn.mlir_source, &tmp_obj_d).unwrap();
            tc.compile_gpu_spirv(&p_gpu_static.mlir_source, &tmp_spv_s).unwrap();
            tc.compile_gpu_spirv(&p_gpu_dyn.mlir_source, &tmp_spv_d).unwrap();
            let def_p: Vec<u32> = spec.tables[0].params.iter().map(|p| p.default_bits).collect();
            let wasm_sz = tc
                .compile_wasm_simd128_multi(
                    &p_cpu_dyn.mlir_source,
                    &[p_cpu_dyn.entry_symbol],
                    3,
                    &def_p,
                    1,
                    8,
                    &[1],
                    &tmp_wasm,
                )
                .unwrap();
            assert!(wasm_sz > 100);

            for p in [&tmp_obj_s, &tmp_obj_d, &tmp_spv_s, &tmp_spv_d, &tmp_wasm] {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    #[test]
    fn wgsl_snapshots_swap_updates_and_pre_update_reduce() {
        let spec_src = r#"
        (spec wgsl_snap
          (table T (key id u32) (capacity 64)
            (col a f32 (range -10.0 10.0))
            (col b f32 (range -10.0 10.0)))
          (kernel k_swap (table T)
            (equivalence (max_abs_err 0.001))
            (reduce add a)
            (update a b)
            (update b a)))
        "#;
        let gpu_s = r#"
        (schedule g (binds_spec wgsl_snap)
          (layout T
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols a b)))
          (kernel_schedule k_swap
            (target gpu "spirv1.6-vulkan1.3")
            (tile_steps 1)
            (stage_workgroup_shared true)
            (device_local_vram true)))
        "#;
        let spec = parse_spec_sexp(spec_src).expect("parse wgsl_snap");
        let gs = parse_schedule_sexp(gpu_s).expect("parse wgsl_snap sched");
        let wgsl = compile_webgpu_wgsl_kernel(&spec, &gs, Some("k_swap")).expect("compile wgsl");
        let sram_pos = wgsl
            .find("wg_sram[sub_s * WG_STRIDE + tx] = select(REDUCE_IDENT, r_a, in_bounds);")
            .expect("expected pre-update reduce write to wg_sram");
        let nxt0_pos = wgsl
            .find("let _ermn_nxt_0: f32 = r_b;")
            .expect("expected swap snapshot _ermn_nxt_0");
        let nxt1_pos = wgsl
            .find("let _ermn_nxt_1: f32 = r_a;")
            .expect("expected swap snapshot _ermn_nxt_1");
        let assign_pos = wgsl
            .find("r_a = _ermn_nxt_0;")
            .expect("expected delayed assignment r_a = _ermn_nxt_0");
        assert!(sram_pos < assign_pos && nxt0_pos < assign_pos && nxt1_pos < assign_pos);

        let scan_spec_src = r#"
        (spec wgsl_scan_snap
          (table T (key id u32) (capacity 64)
            (col x f32 (range -10.0 10.0))
            (col p f32))
          (kernel k_scan (table T)
            (equivalence (max_abs_err 0.001))
            (reduce add x)
            (scan exclusive add p x)
            (update x (+ x 1.0))))
        "#;
        let scan_gpu_s = r#"
        (schedule g (binds_spec wgsl_scan_snap)
          (layout T
            (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols x p)))
          (kernel_schedule k_scan
            (target gpu "spirv1.6-vulkan1.3")
            (tile_steps 1)
            (stage_workgroup_shared true)
            (device_local_vram true)))
        "#;
        let sspec = parse_spec_sexp(scan_spec_src).expect("parse wgsl_scan_snap");
        let sgs = parse_schedule_sexp(scan_gpu_s).expect("parse wgsl_scan_snap sched");
        let swgsl =
            compile_webgpu_wgsl_kernel(&sspec, &sgs, Some("k_scan")).expect("compile scan wgsl");
        assert!(
            swgsl.contains("_ermn_red_0") && swgsl.contains("_ermn_mwred_0"),
            "expected pre-update reduce snapshots _ermn_red_0 and _ermn_mwred_0 in scan WGSL:\n{swgsl}"
        );
        assert!(
            swgsl.contains("_ermn_nxt_") && swgsl.contains("_ermn_mwnxt_"),
            "expected update snapshots _ermn_nxt_ and _ermn_mwnxt_ in scan WGSL:\n{swgsl}"
        );
    }

    #[test]
    fn round3_nested_where_under_min_and_lookup_free_col_and_py_f32_unsafe_hooks() {
        let src = r#"
        (spec nested_where_min
          (table T (key id u32) (capacity 16)
            (col x f32 (range -10.0 10.0))
            (col lut f32 (range 0.0 1.0))
            (col idx u32 (range 0 15))
            (col out f32 (range -10.0 10.0)))
          (kernel k_nw (table T)
            (equivalence (max_abs_err 0.001))
            (reduce min (+ (where (> x 0.0) x) (lookup lut idx clamp)))
            (update out (select_ge x 0.0 x 0.0))))
        "#;
        let sched_src = r#"
        (schedule nested_where_min_cpu (binds_spec nested_where_min)
          (layout T (hot (aosoa (lanes 8) (align 64)) (cols x lut idx out)))
          (kernel_schedule k_nw (target cpu "+avx2,+fma") (tile_steps 1) (contract_fma false)))
        "#;
        let spec = parse_spec_sexp(src).expect("parse nested_where_min");
        let sched = parse_schedule_sexp(sched_src).expect("parse nested_where_min sched");
        let plan = compile_kernel_plan(&spec, &sched, Some("k_nw")).expect("compile k_nw");
        assert!(
            plan.hot_columns.iter().any(|c| c.name == "lut"),
            "lookup table column `lut` must be collected as hot free column"
        );
        // Verify `filter_identity` is set ONLY on top-level `(where ...)` under `ReduceOp::Min`,
        // not on a nested `(where ...)` inside arithmetic, and `!=` lowers to `FloatCmpPred::Une`.
        let mut wc = crate::codegen::SmtWitnessCollector::default();
        let top_where_src = r#"
        (spec top_w
          (table T (key id u32) (capacity 4) (col x f32 (range -10.0 10.0)))
          (kernel k (table T) (reduce min (where (> x 0.0) x))))
        "#;
        let top_w_spec = parse_spec_sexp(top_where_src).expect("parse top_w");
        let top_w_expr = &top_w_spec.kernels[0].reduce.as_ref().unwrap().1;
        let top_low = crate::codegen::lower_typed_expr_with_witnesses_for_smt(
            &top_w_spec.tables[0],
            top_w_expr,
            IrType::F32,
            false,
            ReduceOp::Min.identity_f32(),
            Some(ReduceOp::Min),
            &HashMap::new(),
            false,
            &mut wc,
        )
        .expect("lower top where");
        assert!(matches!(
            top_low,
            crate::codegen::LoweredExpr::Select {
                filter_identity: true,
                ..
            }
        ));

        let nested_where_src = r#"
        (spec nested_w
          (table T (key id u32) (capacity 4) (col x f32 (range -10.0 10.0)))
          (kernel k (table T) (reduce min (+ (where (> x 0.0) x) 1.0))))
        "#;
        let nested_spec = parse_spec_sexp(nested_where_src).expect("parse nested_w");
        let nested_expr = &nested_spec.kernels[0].reduce.as_ref().unwrap().1;
        let nested_low = crate::codegen::lower_typed_expr_with_witnesses_for_smt(
            &nested_spec.tables[0],
            nested_expr,
            IrType::F32,
            false,
            ReduceOp::Min.identity_f32(),
            Some(ReduceOp::Min),
            &HashMap::new(),
            false,
            &mut wc,
        )
        .expect("lower nested where");
        assert!(matches!(
            nested_low,
            crate::codegen::LoweredExpr::Add(_, ref a, _)
                if matches!(a.as_ref(), crate::codegen::LoweredExpr::Select { filter_identity: false, .. })
        ));

        let ne_src = r#"
        (spec ne_cmp
          (table T (key id u32) (capacity 4) (col x f32 (range -10.0 10.0)) (col out u32))
          (kernel k (table T) (compact out (!= x 0.0))))
        "#;
        let ne_spec = parse_spec_sexp(ne_src).expect("parse ne_cmp");
        let ne_expr = &ne_spec.kernels[0].compacts[0].pred;
        let ne_low = crate::codegen::lower_typed_expr_with_witnesses_for_smt(
            &ne_spec.tables[0],
            ne_expr,
            IrType::Bool,
            false,
            0.0,
            None,
            &HashMap::new(),
            false,
            &mut wc,
        )
        .expect("lower ne_cmp");
        assert!(matches!(
            ne_low,
            crate::codegen::LoweredExpr::CmpFloat(crate::codegen::FloatCmpPred::Une, _, _)
        ));

        let py_src = crate::action_codegen::emit_python_state_and_actions(&spec, &spec.tables[0]);
        assert!(py_src.contains("def _f32("), "python action codegen missing _f32 helper");
        assert!(py_src.contains("unsafe_hooks"), "python action codegen missing unsafe_hooks");
    }
}
