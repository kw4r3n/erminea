use super::*;

fn expr_has_approx_witness_env(
    e: &LoweredExpr,
    let_env: &HashMap<String, LetBoundInfo>,
) -> bool {
    match e {
        LoweredExpr::SinWitness { .. }
        | LoweredExpr::ExpWitness { .. }
        | LoweredExpr::Log2Witness { .. }
        | LoweredExpr::Exp2Witness { .. }
        | LoweredExpr::FmaMulWitness { .. } => true,
        LoweredExpr::Col(name, _) => let_env.get(name).is_some_and(|info| info.has_witness),
        LoweredExpr::Let(bs, body) => {
            let mut local = let_env.clone();
            let mut any_w = false;
            for (var, _, ve) in bs {
                let hw = expr_has_approx_witness_env(ve, &local);
                any_w |= hw;
                local.insert(
                    var.clone(),
                    LetBoundInfo {
                        lo: 0.0,
                        hi: 0.0,
                        err: 0.0,
                        has_witness: hw,
                    },
                );
            }
            any_w || expr_has_approx_witness_env(body, &local)
        }
        LoweredExpr::RowId(_)
        | LoweredExpr::LookupWitness { .. }
        | LoweredExpr::LitF32(_)
        | LoweredExpr::LitI32(_)
        | LoweredExpr::LitU32(_)
        | LoweredExpr::LitBool(_) => false,
        LoweredExpr::Lookup1d { idx, .. } => expr_has_approx_witness_env(idx, let_env),
        LoweredExpr::Lookup2d { x, y, .. } => {
            expr_has_approx_witness_env(x, let_env) || expr_has_approx_witness_env(y, let_env)
        }
        LoweredExpr::Sqrt(a)
        | LoweredExpr::AbsF32(a)
        | LoweredExpr::Neg(_, a)
        | LoweredExpr::Not(a)
        | LoweredExpr::ToF32(a)
        | LoweredExpr::ToI32(a)
        | LoweredExpr::ToU32(a)
        | LoweredExpr::BitcastF32FromI32(a)
        | LoweredExpr::BitcastI32FromF32(a)
        | LoweredExpr::UnpackU8(a, _) => expr_has_approx_witness_env(a, let_env),
        LoweredExpr::PackU8x4(lanes) => lanes.iter().any(|l| expr_has_approx_witness_env(l, let_env)),
        LoweredExpr::Add(_, a, b)
        | LoweredExpr::Sub(_, a, b)
        | LoweredExpr::Mul(_, a, b)
        | LoweredExpr::Div(_, a, b)
        | LoweredExpr::BitOp(_, _, a, b)
        | LoweredExpr::CmpFloat(_, a, b)
        | LoweredExpr::CmpInt(_, a, b)
        | LoweredExpr::Logic(_, a, b) => {
            expr_has_approx_witness_env(a, let_env) || expr_has_approx_witness_env(b, let_env)
        }
        LoweredExpr::Fma(a, b, c) => {
            expr_has_approx_witness_env(a, let_env)
                || expr_has_approx_witness_env(b, let_env)
                || expr_has_approx_witness_env(c, let_env)
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            expr_has_approx_witness_env(cond, let_env)
                || expr_has_approx_witness_env(then_e, let_env)
                || expr_has_approx_witness_env(else_e, let_env)
        }
    }
}

#[derive(Clone, Copy)]
struct LetBoundInfo {
    lo: f64,
    hi: f64,
    err: f64,
    has_witness: bool,
}

pub(super) fn is_continuous_min_or_max_select(
    cond: &LoweredExpr,
    then_e: &LoweredExpr,
    else_e: &LoweredExpr,
) -> bool {
    match cond {
        LoweredExpr::CmpFloat(
            FloatCmpPred::Olt | FloatCmpPred::Ole | FloatCmpPred::Ogt | FloatCmpPred::Oge,
            lhs,
            rhs,
        ) => lhs.as_ref() == then_e && rhs.as_ref() == else_e,
        _ => false,
    }
}

/// Sound interval + perturbation bound `(lo, hi, max_abs_err)` propagating both `eps_sin`
/// (`SinWitness`) and IEEE-754 single-rounding FMA contraction deltas (`FmaMulWitness`).
pub(super) fn lookup_symbol_spec(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    c_name: &str,
) -> Option<ColumnSpec> {
    if let Some(cs) = extra.get(c_name) {
        return Some(cs.clone());
    }
    if let Some(nb_col) = c_name.strip_prefix("__nb__") {
        return table.find_column(nb_col).cloned();
    }
    if let Some((_, ps)) = table.find_param(c_name) {
        return Some(ps.as_column_spec());
    }
    if let Some(cs) = table.find_column(c_name) {
        return Some(cs.clone());
    }
    if c_name == table.key_name {
        return Some(ColumnSpec {
            name: table.key_name.clone(),
            ty: ScalarType::U32,
            range: None,
            int_range: Some((0, (table.capacity.saturating_sub(1)) as i64)),
            domain: None,
        });
    }
    None
}

#[derive(Clone, Default)]
pub(super) struct ApproxEnv {
    pub(super) eps_sin: f64,
    pub(super) eps_exp: f64,
    pub(super) eps_log2: f64,
    pub(super) eps_exp2_rel: f64,
    pub(super) sin_intervals: Vec<(f64, f64, f64)>,
    pub(super) exp_intervals: Vec<(f64, f64, f64)>,
    pub(super) log2_intervals: Vec<(f64, f64, f64)>,
    pub(super) exp2_intervals: Vec<(f64, f64, f64)>,
}

fn check_int_bounds(ty: IrType, lo: f64, hi: f64, raw_err: f64) -> (f64, f64, f64) {
    let (min_b, max_b) = if ty == IrType::I32 {
        (i32::MIN as f64, i32::MAX as f64)
    } else {
        (0.0, u32::MAX as f64)
    };
    if !lo.is_finite() || !hi.is_finite() || !raw_err.is_finite() {
        return (min_b, max_b, f64::INFINITY);
    }
    if lo - raw_err < min_b || hi + raw_err > max_b {
        return (min_b, max_b, if raw_err == 0.0 { 0.0 } else { f64::INFINITY });
    }
    (lo, hi, raw_err)
}

fn sat_f32_to_i32(x: f64) -> f64 {
    if x <= -2_147_483_648.0 {
        -2_147_483_648.0
    } else if x >= 2_147_483_648.0 {
        2_147_483_647.0
    } else {
        x.trunc()
    }
}

fn sat_f32_to_u32(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 4_294_967_296.0 {
        4_294_967_295.0
    } else {
        x.trunc()
    }
}

pub(super) fn propagate_approx_error_interval_env(
    expr: &LoweredExpr,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    aenv: &ApproxEnv,
) -> (f64, f64, f64) {
    propagate_approx_error_interval_inner(expr, table, extra, &HashMap::new(), aenv)
}

fn propagate_approx_error_interval_inner(
    expr: &LoweredExpr,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    let_env: &HashMap<String, LetBoundInfo>,
    aenv: &ApproxEnv,
) -> (f64, f64, f64) {
    let f32_eps = f32::EPSILON as f64;
    let f32_max = f32::MAX as f64;
    match expr {
        LoweredExpr::RowId(name) => {
            let cs = lookup_symbol_spec(table, extra, name);
            let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((0, u32::MAX as i64));
            (lo.max(0) as f64, hi.max(0) as f64, 0.0)
        }
        LoweredExpr::Col(name, ir_ty) => {
            if let Some(info) = let_env.get(name) {
                return (info.lo, info.hi, info.err);
            }
            let cs = lookup_symbol_spec(table, extra, name);
            match ir_ty {
                IrType::F32 => {
                    let (lo, hi) = cs.and_then(|c| c.range).unwrap_or((-f32::MAX, f32::MAX));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::I32 => {
                    let (lo, hi) = cs
                        .and_then(|c| c.int_range)
                        .unwrap_or((i32::MIN as i64, i32::MAX as i64));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::U32 => {
                    let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((0, u32::MAX as i64));
                    (lo.max(0) as f64, hi.max(0) as f64, 0.0)
                }
                IrType::Bool => (0.0, 1.0, 0.0),
            }
        }
        LoweredExpr::Let(bs, body) => {
            let mut local_lets = let_env.clone();
            let mut local_extra = extra.clone();
            for (var, vty, ve) in bs {
                let (l, h, e) =
                    propagate_approx_error_interval_inner(ve, table, &local_extra, &local_lets, aenv);
                let hw = expr_has_approx_witness_env(ve, &local_lets);
                local_lets.insert(
                    var.clone(),
                    LetBoundInfo {
                        lo: l.min(h),
                        hi: h.max(l),
                        err: e,
                        has_witness: hw,
                    },
                );
                let sty = match vty {
                    IrType::F32 => ScalarType::F32,
                    IrType::I32 => ScalarType::I32,
                    IrType::U32 => ScalarType::U32,
                    IrType::Bool => ScalarType::Bool,
                };
                let lf = l.clamp(-f32_max, f32_max) as f32;
                let hf = h.clamp(-f32_max, f32_max) as f32;
                let (li, hi) = if *vty == IrType::U32 {
                    (
                        l.clamp(0.0, u32::MAX as f64) as i64,
                        h.clamp(0.0, u32::MAX as f64) as i64,
                    )
                } else {
                    (
                        l.clamp(i32::MIN as f64, i32::MAX as f64) as i64,
                        h.clamp(i32::MIN as f64, i32::MAX as f64) as i64,
                    )
                };
                local_extra.insert(
                    var.clone(),
                    ColumnSpec {
                        name: var.clone(),
                        ty: sty,
                        range: Some((lf.min(hf), hf.max(lf))),
                        int_range: Some((li.min(hi), hi.max(li))),
                        domain: None,
                    },
                );
            }
            propagate_approx_error_interval_inner(body, table, &local_extra, &local_lets, aenv)
        }
        LoweredExpr::BitcastF32FromI32(inner) => {
            let (_, _, ea) =
                propagate_approx_error_interval_inner(inner, table, extra, let_env, aenv);
            let e = if ea > 0.0 { f64::INFINITY } else { 0.0 };
            (-f32_max, f32_max, e)
        }
        LoweredExpr::BitcastI32FromF32(_) => (i32::MIN as f64, i32::MAX as f64, 0.0),
        LoweredExpr::UnpackU8(a, _) => {
            let (_, _, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            (0.0, 255.0, if ea > 0.0 { 255.0 } else { 0.0 })
        }
        LoweredExpr::PackU8x4(lanes) => {
            let any_err = lanes.iter().any(|l| {
                propagate_approx_error_interval_inner(l, table, extra, let_env, aenv).2 > 0.0
            });
            (
                0.0,
                u32::MAX as f64,
                if any_err { u32::MAX as f64 } else { 0.0 },
            )
        }
        LoweredExpr::AbsF32(a) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let lo = if la <= 0.0 && ha >= 0.0 {
                0.0
            } else {
                la.abs().min(ha.abs())
            };
            let hi = la.abs().max(ha.abs());
            (lo, hi, ea)
        }
        LoweredExpr::Sqrt(a) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let lo = la.max(0.0).sqrt();
            let hi = ha.max(0.0).sqrt();
            let subnorm_floor = 2.0f64.powi(-149);
            let err = if ea == 0.0 {
                0.0
            } else {
                let raw_err = if la > ea {
                    ea / (2.0 * (la - ea).sqrt())
                } else {
                    ea.sqrt()
                };
                raw_err + f32_eps * (hi + raw_err) + subnorm_floor
            };
            (lo, hi, err)
        }
        LoweredExpr::Lookup1d { col, elem_ty, .. }
        | LoweredExpr::Lookup2d { col, elem_ty, .. }
        | LoweredExpr::LookupWitness { col, elem_ty, .. } => {
            let cs = lookup_symbol_spec(table, extra, col);
            match elem_ty {
                IrType::F32 => {
                    let (lo, hi) = cs.and_then(|c| c.range).unwrap_or((-f32::MAX, f32::MAX));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::I32 => {
                    let (lo, hi) = cs
                        .and_then(|c| c.int_range)
                        .unwrap_or((i32::MIN as i64, i32::MAX as i64));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::U32 => {
                    let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((0, u32::MAX as i64));
                    (lo.max(0) as f64, hi.max(0) as f64, 0.0)
                }
                IrType::Bool => (0.0, 1.0, 0.0),
            }
        }
        LoweredExpr::ExpWitness { id } => aenv
            .exp_intervals
            .get(*id)
            .copied()
            .unwrap_or((0.0, 1.0, aenv.eps_exp)),
        LoweredExpr::Log2Witness { id } => aenv
            .log2_intervals
            .get(*id)
            .copied()
            .unwrap_or((-126.0, 128.0, aenv.eps_log2)),
        LoweredExpr::Exp2Witness { id } => aenv
            .exp2_intervals
            .get(*id)
            .copied()
            .unwrap_or((0.0, 1.0e6, aenv.eps_exp2_rel)),
        LoweredExpr::LitF32(v) => (*v as f64, *v as f64, 0.0),
        LoweredExpr::LitI32(v) => (*v as f64, *v as f64, 0.0),
        LoweredExpr::LitU32(v) => (*v as f64, *v as f64, 0.0),
        LoweredExpr::LitBool(b) => {
            let x = if *b { 1.0 } else { 0.0 };
            (x, x, 0.0)
        }
        LoweredExpr::SinWitness { id } => aenv
            .sin_intervals
            .get(*id)
            .copied()
            .unwrap_or((-1.0, 1.0, aenv.eps_sin)),
        LoweredExpr::FmaMulWitness { a, b, .. } => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            let corners = [la * lb, la * hb, ha * lb, ha * hb];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mag_a = la.abs().max(ha.abs());
            let mag_b = lb.abs().max(hb.abs());
            let out_mag = lo.abs().max(hi.abs());
            if !out_mag.is_finite() || out_mag > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let input_err = if ea == 0.0 && eb == 0.0 {
                0.0
            } else {
                mag_a * eb + mag_b * ea + ea * eb
            };
            let fma_round_delta = f32_eps * (out_mag + input_err) + 2.0f64.powi(-149);
            if out_mag + input_err + fma_round_delta > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            (lo, hi, input_err + fma_round_delta)
        }
        LoweredExpr::Neg(ty, a) => {
            let (lo, hi, e) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            if *ty != IrType::F32 {
                check_int_bounds(*ty, -hi, -lo, e)
            } else {
                (-hi, -lo, e)
            }
        }
        LoweredExpr::Add(ty, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            if !la.is_finite()
                || !ha.is_finite()
                || !lb.is_finite()
                || !hb.is_finite()
                || !ea.is_finite()
                || !eb.is_finite()
            {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let lo = la + lb;
            let hi = ha + hb;
            if *ty != IrType::F32 {
                let raw_err = ea + eb;
                return check_int_bounds(*ty, lo, hi, raw_err);
            }
            let mag = lo.abs().max(hi.abs());
            let raw_err = ea + eb;
            let round = if raw_err > 0.0 {
                f32_eps * (mag + raw_err) + 2.0f64.powi(-149)
            } else {
                0.0
            };
            let err = raw_err + round;
            if !mag.is_finite() || !err.is_finite() || mag + err > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            (lo, hi, err)
        }
        LoweredExpr::Sub(ty, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            if !la.is_finite()
                || !ha.is_finite()
                || !lb.is_finite()
                || !hb.is_finite()
                || !ea.is_finite()
                || !eb.is_finite()
            {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let lo = la - hb;
            let hi = ha - lb;
            if *ty != IrType::F32 {
                let raw_err = ea + eb;
                return check_int_bounds(*ty, lo, hi, raw_err);
            }
            let mag = lo.abs().max(hi.abs());
            let raw_err = ea + eb;
            let round = if raw_err > 0.0 {
                f32_eps * (mag + raw_err) + 2.0f64.powi(-149)
            } else {
                0.0
            };
            let err = raw_err + round;
            if !mag.is_finite() || !err.is_finite() || mag + err > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            (lo, hi, err)
        }
        LoweredExpr::Mul(ty, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            if !la.is_finite()
                || !ha.is_finite()
                || !lb.is_finite()
                || !hb.is_finite()
                || !ea.is_finite()
                || !eb.is_finite()
            {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let corners = [la * lb, la * hb, ha * lb, ha * hb];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if *ty != IrType::F32 {
                let mag_a = la.abs().max(ha.abs());
                let mag_b = lb.abs().max(hb.abs());
                let raw_err = mag_a * eb + mag_b * ea + ea * eb;
                return check_int_bounds(*ty, lo, hi, raw_err);
            }
            let mag_a = la.abs().max(ha.abs());
            let mag_b = lb.abs().max(hb.abs());
            let out_mag = lo.abs().max(hi.abs());
            let err = if ea == 0.0 && eb == 0.0 {
                0.0
            } else {
                let raw_err = mag_a * eb + mag_b * ea + ea * eb;
                raw_err + f32_eps * (out_mag + raw_err) + 2.0f64.powi(-149)
            };
            if !out_mag.is_finite() || !err.is_finite() || out_mag + err > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            (lo, hi, err)
        }
        LoweredExpr::Fma(a, b, c) => {
            let (lp, hp, ep) = propagate_approx_error_interval_inner(
                &LoweredExpr::Mul(IrType::F32, a.clone(), b.clone()),
                table,
                extra,
                let_env,
                aenv,
            );
            let (lc, hc, ec) =
                propagate_approx_error_interval_inner(c, table, extra, let_env, aenv);
            let lo = lp + lc;
            let hi = hp + hc;
            let out_mag = lo.abs().max(hi.abs());
            let err = if ep == 0.0 && ec == 0.0 {
                0.0
            } else {
                let raw_err = ep + ec;
                raw_err + f32_eps * (out_mag + raw_err) + 2.0f64.powi(-149)
            };
            if !out_mag.is_finite() || !err.is_finite() || out_mag + err > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            (lo, hi, err)
        }
        LoweredExpr::Div(ty, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            if !la.is_finite()
                || !ha.is_finite()
                || !lb.is_finite()
                || !hb.is_finite()
                || !ea.is_finite()
                || !eb.is_finite()
            {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            if lb <= 0.0 && hb >= 0.0 {
                if *ty != IrType::F32 {
                    let (min_b, max_b) = if *ty == IrType::I32 {
                        (i32::MIN as f64, i32::MAX as f64)
                    } else {
                        (0.0, u32::MAX as f64)
                    };
                    return (min_b, max_b, if ea == 0.0 && eb == 0.0 { 0.0 } else { f64::INFINITY });
                }
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let corners = [la / lb, la / hb, ha / lb, ha / hb];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if *ty != IrType::F32 {
                let raw_err = if ea == 0.0 && eb == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                };
                return check_int_bounds(*ty, lo.trunc(), hi.trunc(), raw_err);
            }
            let mag_a = la.abs().max(ha.abs());
            let min_b = lb.abs().min(hb.abs());
            if min_b <= eb {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let out_mag = lo.abs().max(hi.abs());
            let denom = min_b * (min_b - eb);
            let err = if ea == 0.0 && eb == 0.0 {
                0.0
            } else {
                let raw_err = (mag_a * eb + min_b * ea) / denom;
                raw_err + f32_eps * (out_mag + raw_err) + 2.0f64.powi(-149)
            };
            if !out_mag.is_finite() || !err.is_finite() || out_mag + err > f32_max {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            (lo, hi, err)
        }
        LoweredExpr::BitOp(ty, op, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            let (min_b, max_b) = match ty {
                IrType::I32 => (i32::MIN as f64, i32::MAX as f64),
                _ => (0.0, u32::MAX as f64),
            };
            if ea > 0.0 || eb > 0.0 {
                return (min_b, max_b, f64::INFINITY);
            }
            if *op == BinIntOp::BitAnd && la >= 0.0 && lb >= 0.0 {
                return (0.0, ha.min(hb), 0.0);
            }
            (min_b, max_b, 0.0)
        }
        LoweredExpr::CmpFloat(pred, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            if !la.is_finite()
                || !ha.is_finite()
                || !lb.is_finite()
                || !hb.is_finite()
                || !ea.is_finite()
                || !eb.is_finite()
            {
                return (0.0, 1.0, 1.0);
            }
            if ea == 0.0 && eb == 0.0 {
                return (0.0, 1.0, 0.0);
            }
            let (alo, ahi) = (la - ea, ha + ea);
            let (blo, bhi) = (lb - eb, hb + eb);
            if ahi < blo {
                let v = match pred {
                    FloatCmpPred::Olt | FloatCmpPred::Ole | FloatCmpPred::Une => 1.0,
                    FloatCmpPred::Ogt | FloatCmpPred::Oge | FloatCmpPred::Oeq => 0.0,
                };
                return (v, v, 0.0);
            }
            if alo > bhi {
                let v = match pred {
                    FloatCmpPred::Ogt | FloatCmpPred::Oge | FloatCmpPred::Une => 1.0,
                    FloatCmpPred::Olt | FloatCmpPred::Ole | FloatCmpPred::Oeq => 0.0,
                };
                return (v, v, 0.0);
            }
            (0.0, 1.0, 1.0)
        }
        LoweredExpr::CmpInt(pred, a, b) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (lb, hb, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            if !la.is_finite()
                || !ha.is_finite()
                || !lb.is_finite()
                || !hb.is_finite()
                || !ea.is_finite()
                || !eb.is_finite()
            {
                return (0.0, 1.0, 1.0);
            }
            if ea == 0.0 && eb == 0.0 {
                return (0.0, 1.0, 0.0);
            }
            let (alo, ahi) = (la - ea, ha + ea);
            let (blo, bhi) = (lb - eb, hb + eb);
            let domain_ok = match pred {
                IntCmpPred::Ult | IntCmpPred::Ule | IntCmpPred::Ugt | IntCmpPred::Uge => {
                    alo >= 0.0 && blo >= 0.0 && ahi <= u32::MAX as f64 && bhi <= u32::MAX as f64
                }
                IntCmpPred::Slt | IntCmpPred::Sle | IntCmpPred::Sgt | IntCmpPred::Sge => {
                    alo >= i32::MIN as f64
                        && blo >= i32::MIN as f64
                        && ahi <= i32::MAX as f64
                        && bhi <= i32::MAX as f64
                }
                IntCmpPred::Eq | IntCmpPred::Ne => {
                    (alo >= 0.0 && blo >= 0.0 && ahi <= u32::MAX as f64 && bhi <= u32::MAX as f64)
                        || (alo >= i32::MIN as f64
                            && blo >= i32::MIN as f64
                            && ahi <= i32::MAX as f64
                            && bhi <= i32::MAX as f64)
                }
            };
            if !domain_ok {
                return (0.0, 1.0, 1.0);
            }
            if ahi < blo {
                let v = match pred {
                    IntCmpPred::Slt
                    | IntCmpPred::Sle
                    | IntCmpPred::Ult
                    | IntCmpPred::Ule
                    | IntCmpPred::Ne => 1.0,
                    IntCmpPred::Sgt
                    | IntCmpPred::Sge
                    | IntCmpPred::Ugt
                    | IntCmpPred::Uge
                    | IntCmpPred::Eq => 0.0,
                };
                return (v, v, 0.0);
            }
            if alo > bhi {
                let v = match pred {
                    IntCmpPred::Sgt
                    | IntCmpPred::Sge
                    | IntCmpPred::Ugt
                    | IntCmpPred::Uge
                    | IntCmpPred::Ne => 1.0,
                    IntCmpPred::Slt
                    | IntCmpPred::Sle
                    | IntCmpPred::Ult
                    | IntCmpPred::Ule
                    | IntCmpPred::Eq => 0.0,
                };
                return (v, v, 0.0);
            }
            (0.0, 1.0, 1.0)
        }
        LoweredExpr::Logic(_, a, b) => {
            let (_, _, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            let (_, _, eb) =
                propagate_approx_error_interval_inner(b, table, extra, let_env, aenv);
            (0.0, 1.0, if ea > 0.0 || eb > 0.0 { 1.0 } else { 0.0 })
        }
        LoweredExpr::Not(a) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            if ea > 0.0 {
                (0.0, 1.0, 1.0)
            } else {
                (1.0 - ha.clamp(0.0, 1.0), 1.0 - la.clamp(0.0, 1.0), 0.0)
            }
        }
        LoweredExpr::ToF32(a) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            if a.ty() == IrType::F32 {
                return (la, ha, ea);
            }
            if !la.is_finite() || !ha.is_finite() || !ea.is_finite() {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let mag = la.abs().max(ha.abs());
            let pad = f32_eps * mag;
            let lo_f = la.min((la as f32) as f64) - pad;
            let hi_f = ha.max((ha as f32) as f64) + pad;
            let err = if ea > 0.0 {
                ea + f32_eps * (mag + ea)
            } else {
                0.0
            };
            (lo_f, hi_f, err)
        }
        LoweredExpr::ToI32(a) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            match a.ty() {
                IrType::I32 => (la, ha, ea),
                IrType::Bool => (
                    la.clamp(0.0, 1.0),
                    ha.clamp(0.0, 1.0),
                    if ea > 0.0 { 1.0 } else { 0.0 },
                ),
                IrType::U32 => {
                    if !la.is_finite() || !ha.is_finite() || !ea.is_finite() {
                        return (i32::MIN as f64, i32::MAX as f64, f64::INFINITY);
                    }
                    let (lo_e, hi_e) = (la - ea, ha + ea);
                    if ea > 0.0 {
                        if lo_e < 0.0
                            || hi_e > u32::MAX as f64
                            || (lo_e <= i32::MAX as f64 && hi_e > i32::MAX as f64)
                        {
                            (i32::MIN as f64, i32::MAX as f64, f64::INFINITY)
                        } else if lo_e > i32::MAX as f64 {
                            (la - 4_294_967_296.0, ha - 4_294_967_296.0, ea)
                        } else {
                            (la, ha, ea)
                        }
                    } else if la >= 0.0 && ha <= i32::MAX as f64 {
                        (la, ha, 0.0)
                    } else if la > i32::MAX as f64 && ha <= u32::MAX as f64 {
                        (la - 4_294_967_296.0, ha - 4_294_967_296.0, 0.0)
                    } else {
                        (i32::MIN as f64, i32::MAX as f64, 0.0)
                    }
                }
                IrType::F32 => {
                    if !la.is_finite() || !ha.is_finite() || !ea.is_finite() {
                        return (i32::MIN as f64, i32::MAX as f64, f64::INFINITY);
                    }
                    let lo_s = sat_f32_to_i32(la - ea);
                    let hi_s = sat_f32_to_i32(ha + ea);
                    if ea == 0.0 || lo_s == hi_s {
                        (sat_f32_to_i32(la), sat_f32_to_i32(ha), 0.0)
                    } else {
                        (lo_s, hi_s, (hi_s - lo_s).max(1.0))
                    }
                }
            }
        }
        LoweredExpr::ToU32(a) => {
            let (la, ha, ea) =
                propagate_approx_error_interval_inner(a, table, extra, let_env, aenv);
            match a.ty() {
                IrType::U32 => (la, ha, ea),
                IrType::Bool => (
                    la.clamp(0.0, 1.0),
                    ha.clamp(0.0, 1.0),
                    if ea > 0.0 { 1.0 } else { 0.0 },
                ),
                IrType::I32 => {
                    if !la.is_finite() || !ha.is_finite() || !ea.is_finite() {
                        return (0.0, u32::MAX as f64, f64::INFINITY);
                    }
                    let (lo_e, hi_e) = (la - ea, ha + ea);
                    if ea > 0.0 {
                        if lo_e < i32::MIN as f64
                            || hi_e > i32::MAX as f64
                            || (lo_e < 0.0 && hi_e >= 0.0)
                        {
                            (0.0, u32::MAX as f64, f64::INFINITY)
                        } else if hi_e < 0.0 {
                            (la + 4_294_967_296.0, ha + 4_294_967_296.0, ea)
                        } else {
                            (la, ha, ea)
                        }
                    } else if la >= 0.0 && ha <= i32::MAX as f64 {
                        (la, ha, 0.0)
                    } else if ha < 0.0 && la >= i32::MIN as f64 {
                        (la + 4_294_967_296.0, ha + 4_294_967_296.0, 0.0)
                    } else {
                        (0.0, u32::MAX as f64, 0.0)
                    }
                }
                IrType::F32 => {
                    if !la.is_finite() || !ha.is_finite() || !ea.is_finite() {
                        return (0.0, u32::MAX as f64, f64::INFINITY);
                    }
                    let lo_s = sat_f32_to_u32(la - ea);
                    let hi_s = sat_f32_to_u32(ha + ea);
                    if ea == 0.0 || lo_s == hi_s {
                        (sat_f32_to_u32(la), sat_f32_to_u32(ha), 0.0)
                    } else {
                        (lo_s, hi_s, (hi_s - lo_s).max(1.0))
                    }
                }
            }
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            filter_identity,
            ..
        } => {
            let (lt, ht, et) =
                propagate_approx_error_interval_inner(then_e, table, extra, let_env, aenv);
            let (le, he, ee) =
                propagate_approx_error_interval_inner(else_e, table, extra, let_env, aenv);
            let base_err = et.max(ee);
            let err = if expr_has_approx_witness_env(cond, let_env)
                && !is_continuous_min_or_max_select(cond, then_e, else_e)
            {
                let jump = ((ht + et) - (le - ee))
                    .abs()
                    .max(((he + ee) - (lt - et)).abs());
                base_err.max(jump)
            } else {
                base_err
            };
            // Avoid polluting downstream range bounds when `else_e` is a `where` filter identity sentinel.
            if *filter_identity && ee == 0.0 {
                (lt, ht, err)
            } else {
                (lt.min(le), ht.max(he), err)
            }
        }
    }
}

pub(super) struct FmaWitnessMeta {
    pub(super) id: usize,
    pub(super) lo: f32,
    pub(super) hi: f32,
    pub(super) a_expr: LoweredExpr,
    pub(super) b_expr: LoweredExpr,
}

pub(super) fn collect_fma_witnesses(
    expr: &LoweredExpr,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    aenv: &ApproxEnv,
    out: &mut Vec<FmaWitnessMeta>,
) {
    let mut active_lets = Vec::new();
    collect_fma_witnesses_scoped(expr, table, extra, &mut active_lets, aenv, out);
}

pub(super) fn collect_fma_witnesses_scoped(
    expr: &LoweredExpr,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    active_lets: &mut Vec<(String, IrType, LoweredExpr)>,
    aenv: &ApproxEnv,
    out: &mut Vec<FmaWitnessMeta>,
) {
    match expr {
        LoweredExpr::FmaMulWitness { id, a, b } => {
            collect_fma_witnesses_scoped(a, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(b, table, extra, active_lets, aenv, out);
            if !out.iter().any(|w| w.id == *id) {
                let (lo, hi, _) = propagate_approx_error_interval_env(expr, table, extra, aenv);
                let lo_f = (lo.clamp(-(f32::MAX as f64), f32::MAX as f64)) as f32;
                let hi_f = (hi.clamp(-(f32::MAX as f64), f32::MAX as f64)) as f32;
                let wrap = |sub: LoweredExpr| -> LoweredExpr {
                    if active_lets.is_empty() {
                        sub
                    } else {
                        LoweredExpr::Let(active_lets.clone(), Box::new(sub))
                    }
                };
                out.push(FmaWitnessMeta {
                    id: *id,
                    lo: lo_f.min(hi_f),
                    hi: hi_f.max(lo_f),
                    a_expr: wrap((**a).clone()),
                    b_expr: wrap((**b).clone()),
                });
            }
        }
        LoweredExpr::Col(_, _)
        | LoweredExpr::RowId(_)
        | LoweredExpr::LitF32(_)
        | LoweredExpr::LitI32(_)
        | LoweredExpr::LitU32(_)
        | LoweredExpr::LitBool(_)
        | LoweredExpr::SinWitness { .. }
        | LoweredExpr::ExpWitness { .. }
        | LoweredExpr::Log2Witness { .. }
        | LoweredExpr::Exp2Witness { .. }
        | LoweredExpr::LookupWitness { .. } => {}
        LoweredExpr::Lookup1d { idx, .. } => {
            collect_fma_witnesses_scoped(idx, table, extra, active_lets, aenv, out)
        }
        LoweredExpr::Lookup2d { x, y, .. } => {
            collect_fma_witnesses_scoped(x, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(y, table, extra, active_lets, aenv, out);
        }
        LoweredExpr::Let(bs, body) => {
            let mut local_extra = extra.clone();
            let saved_len = active_lets.len();
            for (var, vty, ve) in bs {
                collect_fma_witnesses_scoped(ve, table, &local_extra, active_lets, aenv, out);
                let (l, h, _) = propagate_approx_error_interval_env(ve, table, &local_extra, aenv);
                let sty = match vty {
                    IrType::F32 => ScalarType::F32,
                    IrType::I32 => ScalarType::I32,
                    IrType::U32 => ScalarType::U32,
                    IrType::Bool => ScalarType::Bool,
                };
                let lf = l.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32;
                let hf = h.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32;
                let (li, hi) = if *vty == IrType::U32 {
                    (
                        l.clamp(0.0, u32::MAX as f64) as i64,
                        h.clamp(0.0, u32::MAX as f64) as i64,
                    )
                } else {
                    (
                        l.clamp(i32::MIN as f64, i32::MAX as f64) as i64,
                        h.clamp(i32::MIN as f64, i32::MAX as f64) as i64,
                    )
                };
                local_extra.insert(
                    var.clone(),
                    ColumnSpec {
                        name: var.clone(),
                        ty: sty,
                        range: Some((lf.min(hf), hf.max(lf))),
                        int_range: Some((li.min(hi), hi.max(li))),
                        domain: None,
                    },
                );
                active_lets.push((var.clone(), *vty, ve.clone()));
            }
            collect_fma_witnesses_scoped(body, table, &local_extra, active_lets, aenv, out);
            active_lets.truncate(saved_len);
        }
        LoweredExpr::Sqrt(a)
        | LoweredExpr::AbsF32(a)
        | LoweredExpr::Neg(_, a)
        | LoweredExpr::Not(a)
        | LoweredExpr::ToF32(a)
        | LoweredExpr::ToI32(a)
        | LoweredExpr::ToU32(a)
        | LoweredExpr::BitcastF32FromI32(a)
        | LoweredExpr::BitcastI32FromF32(a)
        | LoweredExpr::UnpackU8(a, _) => {
            collect_fma_witnesses_scoped(a, table, extra, active_lets, aenv, out)
        }
        LoweredExpr::PackU8x4(lanes) => {
            for l in lanes {
                collect_fma_witnesses_scoped(l, table, extra, active_lets, aenv, out);
            }
        }
        LoweredExpr::Add(_, a, b)
        | LoweredExpr::Sub(_, a, b)
        | LoweredExpr::Mul(_, a, b)
        | LoweredExpr::Div(_, a, b)
        | LoweredExpr::BitOp(_, _, a, b)
        | LoweredExpr::CmpFloat(_, a, b)
        | LoweredExpr::CmpInt(_, a, b)
        | LoweredExpr::Logic(_, a, b) => {
            collect_fma_witnesses_scoped(a, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(b, table, extra, active_lets, aenv, out);
        }
        LoweredExpr::Fma(a, b, c) => {
            collect_fma_witnesses_scoped(a, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(b, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(c, table, extra, active_lets, aenv, out);
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            collect_fma_witnesses_scoped(cond, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(then_e, table, extra, active_lets, aenv, out);
            collect_fma_witnesses_scoped(else_e, table, extra, active_lets, aenv, out);
        }
    }
}

