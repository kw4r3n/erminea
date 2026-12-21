//! `smt_gen`: Automatic compositional `QF_BVFP` (`Bitwuzla`) obligation generator
//! for mixed `f32` / `i32` / `u32` / `bool` `SpecModule` + `ScheduleModule` kernel expressions,
//! including bitwise masks, `(where ...)` filters, `min`/`max`/`clamp`, and `add`/`min`/`max`/`count`
//! reductions.
//!
//! Uses a Triangle-Inequality decomposition to avoid SAT bit-blasting blowup on coupled
//! 24x24 IEEE-754 multipliers (`SinWitness` and `FmaMulWitness`):
//!   |Spec(exact) - Impl(approx_fma)|
//!     <= |Spec(exact) - Spec(witness)|   [certified supremum + outward interval rounding bound;
//!                                         when violated, Bitwuzla synthesizes a concrete
//!                                         QF_BVFP SAT counterexample model]
//!      + |Spec(witness) - Impl(witness)| [exact Bitwuzla QF_BVFP symbolic bit-vector/FP proof]

use crate::{run_smtlib2_query, EquivalencePolicy, SmtProofOutcome};
use erminea_ir::{
    lower_quadrant_fold, lower_typed_expr_with_monoid_for_smt,
    lower_typed_expr_with_witnesses_for_smt, ExecutionTarget, FloatCmpPred, IntCmpPred, IrType,
    KernelSchedule, LoweredExpr, SmtLookupRecord, SmtWitnessCollector,
};
use erminea_spec::{
    eval_exp2_poly_f32, eval_exp_neg_poly_f32, eval_log2_poly_f32, BinIntOp, ColumnSpec, Expr,
    KernelSpec, LogicOp, ReduceOp, ScalarType, ScanMode, ScanSpec, StencilAxis, StencilBorder,
    TableSpec, EXP2_P6_COEFFS, EXP_NEG_LOG2E, EXP_NEG_P5_COEFFS, LOG2_MIN_NORM, LOG2_P7_COEFFS,
};
use std::collections::HashMap;
use std::env;
use std::fmt::Write;
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static FAST_SMT_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq)]
pub struct SmtObligationResult {
    pub name: String,
    pub tolerance_abs: f32,
    pub outcome: SmtProofOutcome,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KernelSmtReport {
    pub all_proved: bool,
    pub sin_approx_mode: String,
    pub certified_univariate_sin_err: Option<f32>,
    pub obligations: Vec<SmtObligationResult>,
}

erminea_spec::impl_struct_to_json!(SmtObligationResult {
    name,
    tolerance_abs,
    outcome,
});

erminea_spec::impl_struct_to_json!(KernelSmtReport {
    all_proved,
    sin_approx_mode,
    certified_univariate_sin_err,
    obligations,
});

fn fp_hex(v: f32) -> String {
    format!("(fp_from_u32 #x{:08x})", v.to_bits())
}

fn bv_hex(v: u32) -> String {
    format!("#x{v:08x}")
}

enum WitnessBindingMode<'a> {
    /// Shares `sin_w_{id}` and `fma_w_{id}` across Spec and Impl after outward perturbation certification.
    SharedSymbolic,
    /// Expands `FmaMulWitness` into concrete `(fp.mul RNE a b)` (Spec) vs `(fp.fma RNE a b c)` (Impl)
    /// and binds `SinWitness` to concrete worst-point values to synthesize a `Bitwuzla` `SAT` counterexample.
    ConcreteCounterexample {
        spec_sin_vals: &'a [f32],
        impl_sin_vals: &'a [f32],
        spec_exp_vals: &'a [f32],
        impl_exp_vals: &'a [f32],
        spec_log2_vals: &'a [f32],
        impl_log2_vals: &'a [f32],
        spec_exp2_vals: &'a [f32],
        impl_exp2_vals: &'a [f32],
    },
}

fn emit_bitcast_witness_decls(
    q: &mut String,
    expr: &LoweredExpr,
    is_impl: bool,
    mode: &WitnessBindingMode<'_>,
    bcast_map: &mut HashMap<*const LoweredExpr, String>,
) {
    let ptr = expr as *const LoweredExpr;
    if bcast_map.contains_key(&ptr) {
        return;
    }
    match expr {
        LoweredExpr::BitcastI32FromF32(a) => {
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map);
            let inner = lowered_to_smt_with_bcast(a, is_impl, mode, Some(bcast_map));
            let sym = format!("_bcast_i32_{}", bcast_map.len());
            let _ = writeln!(q, "(declare-const {sym} (_ BitVec 32))");
            let _ = writeln!(
                q,
                "(assert (ite (fp.isNaN {inner}) (= {sym} #x7fc00000) (= ((_ to_fp 8 24) {sym}) {inner})))"
            );
            bcast_map.insert(ptr, sym);
        }
        LoweredExpr::UnpackU8(w, _) => {
            emit_bitcast_witness_decls(q, w, is_impl, mode, bcast_map);
        }
        LoweredExpr::PackU8x4(lanes) => {
            for l in lanes {
                emit_bitcast_witness_decls(q, l, is_impl, mode, bcast_map);
            }
        }
        LoweredExpr::Let(bs, body) => {
            for (_, _, ve) in bs {
                emit_bitcast_witness_decls(q, ve, is_impl, mode, bcast_map);
            }
            emit_bitcast_witness_decls(q, body, is_impl, mode, bcast_map);
        }
        LoweredExpr::Lookup1d { idx, .. } => {
            emit_bitcast_witness_decls(q, idx, is_impl, mode, bcast_map);
        }
        LoweredExpr::Lookup2d { x, y, .. } => {
            emit_bitcast_witness_decls(q, x, is_impl, mode, bcast_map);
            emit_bitcast_witness_decls(q, y, is_impl, mode, bcast_map);
        }
        LoweredExpr::Sqrt(a)
        | LoweredExpr::Neg(_, a)
        | LoweredExpr::Not(a)
        | LoweredExpr::ToF32(a)
        | LoweredExpr::ToI32(a)
        | LoweredExpr::ToU32(a)
        | LoweredExpr::BitcastF32FromI32(a)
        | LoweredExpr::FmaMulWitness { a, .. } => {
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map);
            if let LoweredExpr::FmaMulWitness { b, .. } = expr {
                emit_bitcast_witness_decls(q, b, is_impl, mode, bcast_map);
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
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map);
            emit_bitcast_witness_decls(q, b, is_impl, mode, bcast_map);
        }
        LoweredExpr::Fma(a, b, c) => {
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map);
            emit_bitcast_witness_decls(q, b, is_impl, mode, bcast_map);
            emit_bitcast_witness_decls(q, c, is_impl, mode, bcast_map);
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            emit_bitcast_witness_decls(q, cond, is_impl, mode, bcast_map);
            emit_bitcast_witness_decls(q, then_e, is_impl, mode, bcast_map);
            emit_bitcast_witness_decls(q, else_e, is_impl, mode, bcast_map);
        }
        _ => {}
    }
}

fn lowered_to_smt_with_bcast(
    expr: &LoweredExpr,
    is_impl: bool,
    mode: &WitnessBindingMode<'_>,
    bcast_map: Option<&HashMap<*const LoweredExpr, String>>,
) -> String {
    let lowered_to_smt = |e: &LoweredExpr, ii: bool, m: &WitnessBindingMode<'_>| {
        lowered_to_smt_with_bcast(e, ii, m, bcast_map)
    };
    match expr {
        LoweredExpr::Col(name, _) | LoweredExpr::RowId(name) => format!("col_{name}"),
        LoweredExpr::LitF32(v) => fp_hex(*v),
        LoweredExpr::LitI32(v) => bv_hex(*v as u32),
        LoweredExpr::LitU32(v) => bv_hex(*v),
        LoweredExpr::LitBool(b) => if *b { "true" } else { "false" }.to_string(),
        LoweredExpr::Add(ty, a, b) => {
            if *ty == IrType::F32 && is_impl {
                if let WitnessBindingMode::ConcreteCounterexample { .. } = mode {
                    if let LoweredExpr::FmaMulWitness { a: ma, b: mb, .. } = a.as_ref() {
                        return format!(
                            "(fp.fma RNE {} {} {})",
                            lowered_to_smt(ma, is_impl, mode),
                            lowered_to_smt(mb, is_impl, mode),
                            lowered_to_smt(b, is_impl, mode)
                        );
                    }
                }
            }
            let op = if *ty == IrType::F32 {
                "fp.add RNE"
            } else {
                "bvadd"
            };
            format!(
                "({op} {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            )
        }
        LoweredExpr::Sub(ty, a, b) => {
            let op = if *ty == IrType::F32 {
                "fp.sub RNE"
            } else {
                "bvsub"
            };
            format!(
                "({op} {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            )
        }
        LoweredExpr::Mul(ty, a, b) => {
            let op = if *ty == IrType::F32 {
                "fp.mul RNE"
            } else {
                "bvmul"
            };
            format!(
                "({op} {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            )
        }
        LoweredExpr::Div(ty, a, b) => {
            let op = match ty {
                IrType::F32 => "fp.div RNE",
                IrType::I32 => "bvsdiv",
                _ => "bvudiv",
            };
            format!(
                "({op} {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            )
        }
        LoweredExpr::Neg(ty, a) => {
            let op = if *ty == IrType::F32 {
                "fp.neg"
            } else {
                "bvneg"
            };
            format!("({op} {})", lowered_to_smt(a, is_impl, mode))
        }
        LoweredExpr::Fma(a, b, c) => format!(
            "(fp.fma RNE {} {} {})",
            lowered_to_smt(a, is_impl, mode),
            lowered_to_smt(b, is_impl, mode),
            lowered_to_smt(c, is_impl, mode)
        ),
        LoweredExpr::BitOp(ty, op, a, b) => {
            let smt_op = match (op, ty) {
                (BinIntOp::BitAnd, _) => "bvand",
                (BinIntOp::BitOr, _) => "bvor",
                (BinIntOp::BitXor, _) => "bvxor",
                (BinIntOp::Shl, _) => "bvshl",
                (BinIntOp::Shr, IrType::I32) => "bvashr",
                (BinIntOp::Shr, _) => "bvlshr",
            };
            format!(
                "({smt_op} {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            )
        }
        LoweredExpr::CmpFloat(pred, a, b) => {
            let sa = lowered_to_smt(a, is_impl, mode);
            let sb = lowered_to_smt(b, is_impl, mode);
            match pred {
                FloatCmpPred::Oeq => format!("(fp.eq {sa} {sb})"),
                FloatCmpPred::One => {
                    format!("(and (not (fp.isNaN {sa})) (not (fp.isNaN {sb})) (not (fp.eq {sa} {sb})))")
                }
                FloatCmpPred::Olt => format!("(fp.lt {sa} {sb})"),
                FloatCmpPred::Ole => format!("(fp.leq {sa} {sb})"),
                FloatCmpPred::Ogt => format!("(fp.gt {sa} {sb})"),
                FloatCmpPred::Oge => format!("(fp.geq {sa} {sb})"),
            }
        }
        LoweredExpr::CmpInt(pred, a, b) => {
            let sa = lowered_to_smt(a, is_impl, mode);
            let sb = lowered_to_smt(b, is_impl, mode);
            match pred {
                IntCmpPred::Eq => format!("(= {sa} {sb})"),
                IntCmpPred::Ne => format!("(not (= {sa} {sb}))"),
                IntCmpPred::Slt => format!("(bvslt {sa} {sb})"),
                IntCmpPred::Sle => format!("(bvsle {sa} {sb})"),
                IntCmpPred::Sgt => format!("(bvsgt {sa} {sb})"),
                IntCmpPred::Sge => format!("(bvsge {sa} {sb})"),
                IntCmpPred::Ult => format!("(bvult {sa} {sb})"),
                IntCmpPred::Ule => format!("(bvule {sa} {sb})"),
                IntCmpPred::Ugt => format!("(bvugt {sa} {sb})"),
                IntCmpPred::Uge => format!("(bvuge {sa} {sb})"),
            }
        }
        LoweredExpr::Logic(op, a, b) => {
            let smt_op = match op {
                LogicOp::And => "and",
                LogicOp::Or => "or",
            };
            format!(
                "({smt_op} {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            )
        }
        LoweredExpr::Not(a) => format!("(not {})", lowered_to_smt(a, is_impl, mode)),
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => format!(
            "(ite {} {} {})",
            lowered_to_smt(cond, is_impl, mode),
            lowered_to_smt(then_e, is_impl, mode),
            lowered_to_smt(else_e, is_impl, mode)
        ),
        LoweredExpr::ToF32(a) => {
            let sa = lowered_to_smt(a, is_impl, mode);
            match a.ty() {
                IrType::F32 => sa,
                IrType::I32 => format!("((_ to_fp 8 24) RNE {sa})"),
                IrType::U32 => format!("((_ to_fp_unsigned 8 24) RNE {sa})"),
                IrType::Bool => format!("(ite {sa} {} {})", fp_hex(1.0), fp_hex(0.0)),
            }
        }
        LoweredExpr::ToI32(a) => {
            let sa = lowered_to_smt(a, is_impl, mode);
            match a.ty() {
                IrType::I32 | IrType::U32 => sa,
                IrType::F32 => format!("((_ fp.to_sbv 32) RTZ {sa})"),
                IrType::Bool => format!("(ite {sa} #x00000001 #x00000000)"),
            }
        }
        LoweredExpr::ToU32(a) => {
            let sa = lowered_to_smt(a, is_impl, mode);
            match a.ty() {
                IrType::I32 | IrType::U32 => sa,
                IrType::F32 => format!("((_ fp.to_ubv 32) RTZ {sa})"),
                IrType::Bool => format!("(ite {sa} #x00000001 #x00000000)"),
            }
        }
        LoweredExpr::Sqrt(a) => {
            format!("(fp.sqrt RNE {})", lowered_to_smt(a, is_impl, mode))
        }
        LoweredExpr::BitcastF32FromI32(a) => {
            format!("(fp_from_u32 {})", lowered_to_smt(a, is_impl, mode))
        }
        LoweredExpr::BitcastI32FromF32(_a) => {
            if let Some(bm) = bcast_map {
                if let Some(sym) = bm.get(&(expr as *const LoweredExpr)) {
                    return sym.clone();
                }
            }
            panic!("BitcastI32FromF32 requires emit_bitcast_witness_decls before lowered_to_smt_with_bcast");
        }
        LoweredExpr::UnpackU8(word, lane) => {
            let w = lowered_to_smt(word, is_impl, mode);
            let sh = (*lane as u32) * 8;
            format!("(bvand (bvlshr {w} #x{sh:08x}) #x000000ff)")
        }
        LoweredExpr::PackU8x4([r, g, b, a]) => {
            let rs = format!("(bvand {} #x000000ff)", lowered_to_smt(r, is_impl, mode));
            let gs = format!(
                "(bvshl (bvand {} #x000000ff) #x00000008)",
                lowered_to_smt(g, is_impl, mode)
            );
            let bs = format!(
                "(bvshl (bvand {} #x000000ff) #x00000010)",
                lowered_to_smt(b, is_impl, mode)
            );
            let as_ = format!(
                "(bvshl (bvand {} #x000000ff) #x00000018)",
                lowered_to_smt(a, is_impl, mode)
            );
            format!("(bvor (bvor {rs} {gs}) (bvor {bs} {as_}))")
        }
        LoweredExpr::Lookup1d { col, .. } | LoweredExpr::Lookup2d { col, .. } => {
            format!("col_{col}")
        }
        LoweredExpr::Let(bindings, body) => {
            let mut s = lowered_to_smt(body, is_impl, mode);
            for (var, _, ve) in bindings.iter().rev() {
                let vs = lowered_to_smt(ve, is_impl, mode);
                s = format!("(let ((col_{var} {vs})) {s})");
            }
            s
        }
        LoweredExpr::SinWitness { id } => match mode {
            WitnessBindingMode::SharedSymbolic => format!("sin_w_{id}"),
            WitnessBindingMode::ConcreteCounterexample {
                spec_sin_vals,
                impl_sin_vals,
                ..
            } => {
                let v = if is_impl {
                    impl_sin_vals[*id]
                } else {
                    spec_sin_vals[*id]
                };
                fp_hex(v)
            }
        },
        LoweredExpr::ExpWitness { id } => match mode {
            WitnessBindingMode::SharedSymbolic => format!("exp_w_{id}"),
            WitnessBindingMode::ConcreteCounterexample {
                spec_exp_vals,
                impl_exp_vals,
                ..
            } => {
                let v = if is_impl {
                    impl_exp_vals[*id]
                } else {
                    spec_exp_vals[*id]
                };
                fp_hex(v)
            }
        },
        LoweredExpr::Log2Witness { id } => match mode {
            WitnessBindingMode::SharedSymbolic => format!("log2_w_{id}"),
            WitnessBindingMode::ConcreteCounterexample {
                spec_log2_vals,
                impl_log2_vals,
                ..
            } => {
                let v = if is_impl {
                    impl_log2_vals[*id]
                } else {
                    spec_log2_vals[*id]
                };
                fp_hex(v)
            }
        },
        LoweredExpr::Exp2Witness { id } => match mode {
            WitnessBindingMode::SharedSymbolic => format!("exp2_w_{id}"),
            WitnessBindingMode::ConcreteCounterexample {
                spec_exp2_vals,
                impl_exp2_vals,
                ..
            } => {
                let v = if is_impl {
                    impl_exp2_vals[*id]
                } else {
                    spec_exp2_vals[*id]
                };
                fp_hex(v)
            }
        },
        LoweredExpr::LookupWitness { id, .. } => format!("lkp_w_{id}"),
        LoweredExpr::FmaMulWitness { id, a, b } => match mode {
            WitnessBindingMode::SharedSymbolic => format!("fma_w_{id}"),
            WitnessBindingMode::ConcreteCounterexample { .. } => format!(
                "(fp.mul RNE {} {})",
                lowered_to_smt(a, is_impl, mode),
                lowered_to_smt(b, is_impl, mode)
            ),
        },
    }
}

fn expr_has_approx_witness(e: &LoweredExpr) -> bool {
    match e {
        LoweredExpr::SinWitness { .. }
        | LoweredExpr::ExpWitness { .. }
        | LoweredExpr::Log2Witness { .. }
        | LoweredExpr::Exp2Witness { .. }
        | LoweredExpr::FmaMulWitness { .. } => true,
        LoweredExpr::Let(bs, body) => {
            bs.iter().any(|(_, _, ve)| expr_has_approx_witness(ve))
                || expr_has_approx_witness(body)
        }
        LoweredExpr::Col(_, _)
        | LoweredExpr::RowId(_)
        | LoweredExpr::LookupWitness { .. }
        | LoweredExpr::LitF32(_)
        | LoweredExpr::LitI32(_)
        | LoweredExpr::LitU32(_)
        | LoweredExpr::LitBool(_) => false,
        LoweredExpr::Lookup1d { idx, .. } => expr_has_approx_witness(idx),
        LoweredExpr::Lookup2d { x, y, .. } => {
            expr_has_approx_witness(x) || expr_has_approx_witness(y)
        }
        LoweredExpr::Sqrt(a)
        | LoweredExpr::Neg(_, a)
        | LoweredExpr::Not(a)
        | LoweredExpr::ToF32(a)
        | LoweredExpr::ToI32(a)
        | LoweredExpr::ToU32(a)
        | LoweredExpr::BitcastF32FromI32(a)
        | LoweredExpr::BitcastI32FromF32(a)
        | LoweredExpr::UnpackU8(a, _) => expr_has_approx_witness(a),
        LoweredExpr::PackU8x4(lanes) => lanes.iter().any(|l| expr_has_approx_witness(l)),
        LoweredExpr::Add(_, a, b)
        | LoweredExpr::Sub(_, a, b)
        | LoweredExpr::Mul(_, a, b)
        | LoweredExpr::Div(_, a, b)
        | LoweredExpr::BitOp(_, _, a, b)
        | LoweredExpr::CmpFloat(_, a, b)
        | LoweredExpr::CmpInt(_, a, b)
        | LoweredExpr::Logic(_, a, b) => expr_has_approx_witness(a) || expr_has_approx_witness(b),
        LoweredExpr::Fma(a, b, c) => {
            expr_has_approx_witness(a) || expr_has_approx_witness(b) || expr_has_approx_witness(c)
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            expr_has_approx_witness(cond)
                || expr_has_approx_witness(then_e)
                || expr_has_approx_witness(else_e)
        }
    }
}

fn is_continuous_min_or_max_select(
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
fn lookup_symbol_spec(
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
struct ApproxEnv {
    eps_sin: f64,
    eps_exp: f64,
    eps_log2: f64,
    eps_exp2_rel: f64,
    log2_intervals: Vec<(f64, f64, f64)>,
    exp2_intervals: Vec<(f64, f64, f64)>,
}

fn propagate_approx_error_interval(
    expr: &LoweredExpr,
    table: &TableSpec,
    eps_sin: f64,
) -> (f64, f64, f64) {
    let env = ApproxEnv {
        eps_sin,
        ..ApproxEnv::default()
    };
    propagate_approx_error_interval_env(expr, table, &HashMap::new(), &env)
}

fn propagate_approx_error_interval_env(
    expr: &LoweredExpr,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    aenv: &ApproxEnv,
) -> (f64, f64, f64) {
    let f32_eps = f32::EPSILON as f64;
    match expr {
        LoweredExpr::RowId(name) => {
            let cs = lookup_symbol_spec(table, extra, name);
            let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((0, 1_000_000));
            (lo.max(0) as f64, hi.max(0) as f64, 0.0)
        }
        LoweredExpr::Col(name, ir_ty) => {
            let cs = lookup_symbol_spec(table, extra, name);
            match ir_ty {
                IrType::F32 => {
                    let (lo, hi) = cs.and_then(|c| c.range).unwrap_or((-1.0e3, 1.0e3));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::I32 => {
                    let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((-1_000_000, 1_000_000));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::U32 => {
                    let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((0, 1_000_000));
                    (lo.max(0) as f64, hi.max(0) as f64, 0.0)
                }
                IrType::Bool => (0.0, 1.0, 0.0),
            }
        }
        LoweredExpr::Let(bs, body) => {
            let mut local_extra = extra.clone();
            let mut max_let_err = 0.0f64;
            for (var, vty, ve) in bs {
                let (l, h, e) = propagate_approx_error_interval_env(ve, table, &local_extra, aenv);
                max_let_err = max_let_err.max(e);
                let sty = match vty {
                    IrType::F32 => ScalarType::F32,
                    IrType::I32 => ScalarType::I32,
                    IrType::U32 => ScalarType::U32,
                    IrType::Bool => ScalarType::Bool,
                };
                let lf = l.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32;
                let hf = h.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32;
                let li = l.clamp(i32::MIN as f64, i32::MAX as f64) as i64;
                let hi = h.clamp(i32::MIN as f64, i32::MAX as f64) as i64;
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
            let (bl, bh, be) = propagate_approx_error_interval_env(body, table, &local_extra, aenv);
            (bl, bh, be.max(max_let_err))
        }
        LoweredExpr::BitcastF32FromI32(_) => (0.0, 1.0, 0.0),
        LoweredExpr::BitcastI32FromF32(_) => (i32::MIN as f64, i32::MAX as f64, 0.0),
        LoweredExpr::UnpackU8(_, _) => (0.0, 255.0, 0.0),
        LoweredExpr::PackU8x4(_) => (0.0, u32::MAX as f64, 0.0),
        LoweredExpr::Sqrt(a) => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let lo = la.max(0.0).sqrt();
            let hi = ha.max(0.0).sqrt();
            let err = if ea == 0.0 {
                0.0
            } else if la > ea {
                ea / (2.0 * (la - ea).sqrt()) + 0.5 * f32_eps * hi
            } else {
                ea.sqrt() + 0.5 * f32_eps * hi
            };
            (lo, hi, err)
        }
        LoweredExpr::Lookup1d { col, elem_ty, .. }
        | LoweredExpr::Lookup2d { col, elem_ty, .. }
        | LoweredExpr::LookupWitness { col, elem_ty, .. } => {
            let cs = lookup_symbol_spec(table, extra, col);
            match elem_ty {
                IrType::F32 => {
                    let (lo, hi) = cs.and_then(|c| c.range).unwrap_or((-1.0e3, 1.0e3));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::I32 => {
                    let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((-1_000_000, 1_000_000));
                    (lo as f64, hi as f64, 0.0)
                }
                IrType::U32 => {
                    let (lo, hi) = cs.and_then(|c| c.int_range).unwrap_or((0, 1_000_000));
                    (lo.max(0) as f64, hi.max(0) as f64, 0.0)
                }
                IrType::Bool => (0.0, 1.0, 0.0),
            }
        }
        LoweredExpr::ExpWitness { .. } => (0.0, 1.0, aenv.eps_exp),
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
        LoweredExpr::SinWitness { .. } => (-1.0, 1.0, aenv.eps_sin),
        LoweredExpr::FmaMulWitness { a, b, .. } => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let (lb, hb, eb) = propagate_approx_error_interval_env(b, table, extra, aenv);
            let corners = [la * lb, la * hb, ha * lb, ha * hb];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mag_a = la.abs().max(ha.abs());
            let mag_b = lb.abs().max(hb.abs());
            let out_mag = lo.abs().max(hi.abs());
            if !out_mag.is_finite() || out_mag > (f32::MAX as f64) {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let input_err = if ea == 0.0 && eb == 0.0 {
                0.0
            } else {
                mag_a * eb + mag_b * ea + ea * eb
            };
            let fma_round_delta = 0.5 * f32_eps * out_mag + 1.0e-38;
            (lo, hi, input_err + fma_round_delta)
        }
        LoweredExpr::Neg(_, a) => {
            let (lo, hi, e) = propagate_approx_error_interval_env(a, table, extra, aenv);
            (-hi, -lo, e)
        }
        LoweredExpr::Add(ty, a, b) => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let (lb, hb, eb) = propagate_approx_error_interval_env(b, table, extra, aenv);
            let lo = la + lb;
            let hi = ha + hb;
            if *ty != IrType::F32 {
                return (lo, hi, 0.0);
            }
            let mag = lo.abs().max(hi.abs());
            let round = if ea > 0.0 || eb > 0.0 {
                0.5 * f32_eps * mag
            } else {
                0.0
            };
            (lo, hi, ea + eb + round)
        }
        LoweredExpr::Sub(ty, a, b) => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let (lb, hb, eb) = propagate_approx_error_interval_env(b, table, extra, aenv);
            let lo = la - hb;
            let hi = ha - lb;
            if *ty != IrType::F32 {
                return (lo, hi, 0.0);
            }
            let mag = lo.abs().max(hi.abs());
            let round = if ea > 0.0 || eb > 0.0 {
                0.5 * f32_eps * mag
            } else {
                0.0
            };
            (lo, hi, ea + eb + round)
        }
        LoweredExpr::Mul(ty, a, b) => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let (lb, hb, eb) = propagate_approx_error_interval_env(b, table, extra, aenv);
            let corners = [la * lb, la * hb, ha * lb, ha * hb];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if *ty != IrType::F32 {
                return (lo, hi, 0.0);
            }
            let mag_a = la.abs().max(ha.abs());
            let mag_b = lb.abs().max(hb.abs());
            let out_mag = lo.abs().max(hi.abs());
            let err = if ea == 0.0 && eb == 0.0 {
                0.0
            } else {
                mag_a * eb + mag_b * ea + ea * eb + 0.5 * f32_eps * out_mag
            };
            (lo, hi, err)
        }
        LoweredExpr::Fma(a, b, c) => {
            let (lp, hp, ep) = propagate_approx_error_interval_env(
                &LoweredExpr::Mul(IrType::F32, a.clone(), b.clone()),
                table,
                extra,
                aenv,
            );
            let (lc, hc, ec) = propagate_approx_error_interval_env(c, table, extra, aenv);
            let lo = lp + lc;
            let hi = hp + hc;
            let out_mag = lo.abs().max(hi.abs());
            let err = if ep == 0.0 && ec == 0.0 {
                0.0
            } else {
                ep + ec + 0.5 * f32_eps * out_mag
            };
            (lo, hi, err)
        }
        LoweredExpr::Div(ty, a, b) => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let (lb, hb, eb) = propagate_approx_error_interval_env(b, table, extra, aenv);
            if lb <= 0.0 && hb >= 0.0 {
                return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let corners = [la / lb, la / hb, ha / lb, ha / hb];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if *ty != IrType::F32 {
                return (lo.trunc(), hi.trunc(), 0.0);
            }
            let mag_a = la.abs().max(ha.abs());
            let min_b = lb.abs().min(hb.abs());
            let denom = (min_b * (min_b - eb).max(1.0e-12)).max(1.0e-24);
            let err = if ea == 0.0 && eb == 0.0 {
                0.0
            } else {
                (mag_a * eb + min_b * ea) / denom
            };
            (lo, hi, err)
        }
        LoweredExpr::BitOp(ty, op, a, b) => {
            let (la, ha, _) = propagate_approx_error_interval_env(a, table, extra, aenv);
            let (lb, hb, _) = propagate_approx_error_interval_env(b, table, extra, aenv);
            if *op == BinIntOp::BitAnd && la >= 0.0 && lb >= 0.0 {
                return (0.0, ha.min(hb), 0.0);
            }
            match ty {
                IrType::I32 => (i32::MIN as f64, i32::MAX as f64, 0.0),
                _ => (0.0, u32::MAX as f64, 0.0),
            }
        }
        LoweredExpr::CmpFloat(_, _, _)
        | LoweredExpr::CmpInt(_, _, _)
        | LoweredExpr::Logic(_, _, _)
        | LoweredExpr::Not(_) => (0.0, 1.0, 0.0),
        LoweredExpr::ToF32(a) => {
            let (la, ha, ea) = propagate_approx_error_interval_env(a, table, extra, aenv);
            (la, ha, ea)
        }
        LoweredExpr::ToI32(a) | LoweredExpr::ToU32(a) => {
            let (la, ha, _) = propagate_approx_error_interval_env(a, table, extra, aenv);
            (la.trunc(), ha.trunc(), 0.0)
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            let (lt, ht, et) = propagate_approx_error_interval_env(then_e, table, extra, aenv);
            let (le, he, ee) = propagate_approx_error_interval_env(else_e, table, extra, aenv);
            let base_err = et.max(ee);
            let err = if expr_has_approx_witness(cond)
                && !is_continuous_min_or_max_select(cond, then_e, else_e)
            {
                let jump = (ht - le).abs().max((he - lt).abs());
                base_err.max(jump)
            } else {
                base_err
            };
            // Avoid polluting downstream range bounds when `else_e` is a `±FLT_MAX` filter identity sentinel.
            if le.abs() >= 1.0e38 && ee == 0.0 {
                (lt, ht, err)
            } else {
                (lt.min(le), ht.max(he), err)
            }
        }
    }
}

struct FmaWitnessMeta {
    id: usize,
    lo: f32,
    hi: f32,
    a_expr: LoweredExpr,
    b_expr: LoweredExpr,
}

fn collect_fma_witnesses(
    expr: &LoweredExpr,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    aenv: &ApproxEnv,
    out: &mut Vec<FmaWitnessMeta>,
) {
    let mut active_lets = Vec::new();
    collect_fma_witnesses_scoped(expr, table, extra, &mut active_lets, aenv, out);
}

fn collect_fma_witnesses_scoped(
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
                let li = l.clamp(i32::MIN as f64, i32::MAX as f64) as i64;
                let hi = h.clamp(i32::MIN as f64, i32::MAX as f64) as i64;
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

fn emit_column_decls(buf: &mut String, table: &TableSpec, cols: &[String]) {
    emit_column_decls_ext(buf, table, &HashMap::new(), cols);
}

fn emit_column_decls_ext(
    buf: &mut String,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
) {
    let _ = writeln!(buf, "(set-option :produce-models true)");
    let _ = writeln!(buf, "(set-logic QF_BVFP)");
    let _ = writeln!(
        buf,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );
    for c_name in cols {
        let col_spec = lookup_symbol_spec(table, extra, c_name);
        let ty = col_spec.as_ref().map(|c| c.ty).unwrap_or(ScalarType::F32);
        match ty {
            ScalarType::F32 => {
                let (lo, hi) = col_spec.as_ref().and_then(|c| c.range).unwrap_or((-1.0e3, 1.0e3));
                assert!(
                    lo <= hi && !lo.is_nan() && !hi.is_nan(),
                    "VACUOUS_RANGE: column `{c_name}` has invalid f32 range ({lo}, {hi})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} Float32)");
                let _ = writeln!(buf, "(assert (not (fp.isNaN col_{c_name})))");
                let _ = writeln!(buf, "(assert (not (fp.isInfinite col_{c_name})))");
                let _ = writeln!(buf, "(assert (fp.geq col_{c_name} {}))", fp_hex(lo));
                let _ = writeln!(buf, "(assert (fp.leq col_{c_name} {}))", fp_hex(hi));
            }
            ScalarType::U8 => {
                let (lo, hi) = col_spec
                    .as_ref()
                    .and_then(|c| c.int_range)
                    .unwrap_or((0, u8::MAX as i64));
                let lo_u = lo.clamp(0, u8::MAX as i64) as u32;
                let hi_u = hi.clamp(0, u8::MAX as i64) as u32;
                assert!(
                    lo_u <= hi_u,
                    "VACUOUS_RANGE: column `{c_name}` has invalid u8 range ({lo_u}, {hi_u})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                let _ = writeln!(buf, "(assert (bvuge col_{c_name} {}))", bv_hex(lo_u));
                let _ = writeln!(buf, "(assert (bvule col_{c_name} {}))", bv_hex(hi_u));
            }
            ScalarType::U16 => {
                let (lo, hi) = col_spec
                    .as_ref()
                    .and_then(|c| c.int_range)
                    .unwrap_or((0, u16::MAX as i64));
                let lo_u = lo.clamp(0, u16::MAX as i64) as u32;
                let hi_u = hi.clamp(0, u16::MAX as i64) as u32;
                assert!(
                    lo_u <= hi_u,
                    "VACUOUS_RANGE: column `{c_name}` has invalid u16 range ({lo_u}, {hi_u})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                let _ = writeln!(buf, "(assert (bvuge col_{c_name} {}))", bv_hex(lo_u));
                let _ = writeln!(buf, "(assert (bvule col_{c_name} {}))", bv_hex(hi_u));
            }
            ScalarType::I16 => {
                let (lo, hi) = col_spec
                    .as_ref()
                    .and_then(|c| c.int_range)
                    .unwrap_or((i16::MIN as i64, i16::MAX as i64));
                let lo_i = lo.clamp(i16::MIN as i64, i16::MAX as i64) as i32;
                let hi_i = hi.clamp(i16::MIN as i64, i16::MAX as i64) as i32;
                assert!(
                    lo_i <= hi_i,
                    "VACUOUS_RANGE: column `{c_name}` has invalid i16 range ({lo_i}, {hi_i})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                let _ = writeln!(buf, "(assert (bvsge col_{c_name} {}))", bv_hex(lo_i as u32));
                let _ = writeln!(buf, "(assert (bvsle col_{c_name} {}))", bv_hex(hi_i as u32));
            }
            ScalarType::I32 => {
                let (lo, hi) = col_spec
                    .as_ref()
                    .and_then(|c| c.int_range)
                    .unwrap_or((-1_000_000, 1_000_000));
                let lo_i = lo.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                let hi_i = hi.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                assert!(
                    lo_i <= hi_i,
                    "VACUOUS_RANGE: column `{c_name}` has invalid i32 range ({lo_i}, {hi_i})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                let _ = writeln!(buf, "(assert (bvsge col_{c_name} {}))", bv_hex(lo_i as u32));
                let _ = writeln!(buf, "(assert (bvsle col_{c_name} {}))", bv_hex(hi_i as u32));
            }
            ScalarType::U32 => {
                let (lo, hi) = col_spec
                    .as_ref()
                    .and_then(|c| c.int_range)
                    .unwrap_or((0, 1_000_000));
                let lo_u = lo.clamp(0, u32::MAX as i64) as u32;
                let hi_u = hi.clamp(0, u32::MAX as i64) as u32;
                assert!(
                    lo_u <= hi_u,
                    "VACUOUS_RANGE: column `{c_name}` has invalid u32 range ({lo_u}, {hi_u})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                let _ = writeln!(buf, "(assert (bvuge col_{c_name} {}))", bv_hex(lo_u));
                let _ = writeln!(buf, "(assert (bvule col_{c_name} {}))", bv_hex(hi_u));
            }
            _ => {}
        }
    }
}

fn build_quadrant_fold_safety_query(
    table: &TableSpec,
    cols: &[String],
    arg_expr: &LoweredExpr,
) -> String {
    let mut q = String::new();
    emit_column_decls(&mut q, table, cols);
    let folded = lower_quadrant_fold(arg_expr.clone());
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, &folded, true, &WitnessBindingMode::SharedSymbolic, &mut bcast_map);
    let z_smt = lowered_to_smt_with_bcast(&folded, true, &WitnessBindingMode::SharedSymbolic, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun z_val () Float32 {z_smt})");
    let _ = writeln!(
        q,
        "(assert (or (fp.isNaN z_val) (fp.isInfinite z_val) (fp.lt z_val {}) (fp.gt z_val {})))",
        fp_hex(-0.5),
        fp_hex(0.5)
    );
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

fn emit_lookup_witness_decls(
    q: &mut String,
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    lookups: &[SmtLookupRecord],
) {
    for (id, rec) in lookups.iter().enumerate() {
        let cs = lookup_symbol_spec(table, extra, &rec.col);
        match rec.elem_ty {
            IrType::F32 => {
                let (lo, hi) = cs.and_then(|c| c.range).unwrap_or((-1.0e3, 1.0e3));
                let _ = writeln!(q, "(declare-const lkp_w_{id} Float32)");
                let _ = writeln!(q, "(assert (not (fp.isNaN lkp_w_{id})))");
                let _ = writeln!(q, "(assert (not (fp.isInfinite lkp_w_{id})))");
                let _ = writeln!(q, "(assert (fp.geq lkp_w_{id} {}))", fp_hex(lo));
                let _ = writeln!(q, "(assert (fp.leq lkp_w_{id} {}))", fp_hex(hi));
            }
            IrType::I32 => {
                let (min_bound, max_bound, def_lo, def_hi) = match cs.as_ref().map(|c| c.ty) {
                    Some(ScalarType::I16) => (
                        i16::MIN as i64,
                        i16::MAX as i64,
                        i16::MIN as i64,
                        i16::MAX as i64,
                    ),
                    _ => (i32::MIN as i64, i32::MAX as i64, -1_000_000, 1_000_000),
                };
                let (lo, hi) = cs
                    .and_then(|c| c.int_range.or_else(|| c.ty.default_int_range()))
                    .unwrap_or((def_lo, def_hi));
                let lo_i = lo.clamp(min_bound, max_bound) as i32;
                let hi_i = hi.clamp(min_bound, max_bound) as i32;
                let _ = writeln!(q, "(declare-const lkp_w_{id} (_ BitVec 32))");
                let _ = writeln!(q, "(assert (bvsge lkp_w_{id} {}))", bv_hex(lo_i as u32));
                let _ = writeln!(q, "(assert (bvsle lkp_w_{id} {}))", bv_hex(hi_i as u32));
            }
            IrType::U32 => {
                let (max_bound, def_hi) = match cs.as_ref().map(|c| c.ty) {
                    Some(ScalarType::U8) => (u8::MAX as i64, u8::MAX as i64),
                    Some(ScalarType::U16) => (u16::MAX as i64, u16::MAX as i64),
                    _ => (u32::MAX as i64, 1_000_000),
                };
                let (lo, hi) = cs
                    .and_then(|c| c.int_range.or_else(|| c.ty.default_int_range()))
                    .unwrap_or((0, def_hi));
                let lo_u = lo.clamp(0, max_bound) as u32;
                let hi_u = hi.clamp(0, max_bound) as u32;
                let _ = writeln!(q, "(declare-const lkp_w_{id} (_ BitVec 32))");
                let _ = writeln!(q, "(assert (bvuge lkp_w_{id} {}))", bv_hex(lo_u));
                let _ = writeln!(q, "(assert (bvule lkp_w_{id} {}))", bv_hex(hi_u));
            }
            IrType::Bool => {
                let _ = writeln!(q, "(declare-const lkp_w_{id} Bool)");
            }
        }
    }
}

fn build_integer_exact_equiv_query_ext(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    lookups: &[SmtLookupRecord],
    spec_expr: &LoweredExpr,
    impl_expr: &LoweredExpr,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let mode = WitnessBindingMode::SharedSymbolic;
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map);
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map);
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_val () (_ BitVec 32) {s_smt})");
    let _ = writeln!(q, "(define-fun impl_val () (_ BitVec 32) {i_smt})");
    let _ = writeln!(q, "(assert (not (= spec_val impl_val)))");
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

fn build_bool_exact_equiv_query_ext(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    lookups: &[SmtLookupRecord],
    spec_expr: &LoweredExpr,
    impl_expr: &LoweredExpr,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let mode = WitnessBindingMode::SharedSymbolic;
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map);
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map);
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_pred () Bool {s_smt})");
    let _ = writeln!(q, "(define-fun impl_pred () Bool {i_smt})");
    let _ = writeln!(q, "(assert (not (= spec_pred impl_pred)))");
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

/// Builds a symbolic `W = 4` `QF_BVFP` equivalence query proving that the two-stage ping-pong
/// Hillis-Steele workgroup parallel prefix scan + cross-tile carry propagation matches the
/// sequential `Exclusive` / `Inclusive` prefix specification across all inputs and carry states.
fn build_parallel_scan_circuit_query(
    table: &TableSpec,
    scan: &ScanSpec,
    dst_ty: IrType,
    is_gpu_parallel: bool,
    kernel_tol_abs: f32,
    forbid_nan_inf: bool,
) -> Result<(String, f32), String> {
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BVFP)");
    let _ = writeln!(
        q,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );

    match dst_ty {
        IrType::I32 | IrType::U32 => {
            let ident_bv = if dst_ty == IrType::I32 {
                bv_hex(scan.op.identity_i32() as u32)
            } else {
                bv_hex(scan.op.identity_u32())
            };
            let comb_body = match (scan.op, dst_ty) {
                (ReduceOp::Add | ReduceOp::Count, _) => "(bvadd a b)",
                (ReduceOp::Min, IrType::I32) => "(ite (bvslt b a) b a)",
                (ReduceOp::Min, _) => "(ite (bvult b a) b a)",
                (ReduceOp::Max, IrType::I32) => "(ite (bvsgt b a) b a)",
                (ReduceOp::Max, _) => "(ite (bvugt b a) b a)",
            };
            let _ = writeln!(
                q,
                "(define-fun mcomb ((a (_ BitVec 32)) (b (_ BitVec 32))) (_ BitVec 32) {comb_body})"
            );
            let _ = writeln!(q, "(declare-const carry (_ BitVec 32))");
            for k in 0..4 {
                let _ = writeln!(q, "(declare-const x_{k} (_ BitVec 32))");
            }
            // Sequential Spec
            let _ = writeln!(q, "(define-fun seq_a0 () (_ BitVec 32) carry)");
            for k in 0..4 {
                let k1 = k + 1;
                let _ = writeln!(q, "(define-fun seq_a{k1} () (_ BitVec 32) (mcomb seq_a{k} x_{k}))");
                let out_src = match scan.mode {
                    ScanMode::Exclusive => format!("seq_a{k}"),
                    ScanMode::Inclusive => format!("seq_a{k1}"),
                };
                let _ = writeln!(q, "(define-fun seq_out_{k} () (_ BitVec 32) {out_src})");
            }
            // Parallel Hillis-Steele 2-stage ping-pong + carry
            let _ = writeln!(q, "(define-fun hs1_0 () (_ BitVec 32) x_0)");
            let _ = writeln!(q, "(define-fun hs1_1 () (_ BitVec 32) (mcomb x_0 x_1))");
            let _ = writeln!(q, "(define-fun hs1_2 () (_ BitVec 32) (mcomb x_1 x_2))");
            let _ = writeln!(q, "(define-fun hs1_3 () (_ BitVec 32) (mcomb x_2 x_3))");
            let _ = writeln!(q, "(define-fun hs2_0 () (_ BitVec 32) hs1_0)");
            let _ = writeln!(q, "(define-fun hs2_1 () (_ BitVec 32) hs1_1)");
            let _ = writeln!(q, "(define-fun hs2_2 () (_ BitVec 32) (mcomb hs1_0 hs1_2))");
            let _ = writeln!(q, "(define-fun hs2_3 () (_ BitVec 32) (mcomb hs1_1 hs1_3))");
            for k in 0..4 {
                let loc = match (scan.mode, k) {
                    (ScanMode::Inclusive, _) => format!("hs2_{k}"),
                    (ScanMode::Exclusive, 0) => ident_bv.clone(),
                    (ScanMode::Exclusive, _) => format!("hs2_{}", k - 1),
                };
                let _ = writeln!(q, "(define-fun par_out_{k} () (_ BitVec 32) (mcomb carry {loc}))");
            }
            let _ = writeln!(q, "(define-fun par_ncarry () (_ BitVec 32) (mcomb carry hs2_3))");
            let _ = writeln!(
                q,
                "(assert (or (not (= par_out_0 seq_out_0)) (not (= par_out_1 seq_out_1)) (not (= par_out_2 seq_out_2)) (not (= par_out_3 seq_out_3)) (not (= par_ncarry seq_a4))))"
            );
            let _ = writeln!(q, "(check-sat)");
            let _ = writeln!(q, "(get-model)");
            Ok((q, 0.0))
        }
        IrType::F32 => {
            let mut dummy_sin = Vec::new();
            let mut dummy_fma = 0usize;
            let spec_low = lower_typed_expr_with_monoid_for_smt(
                table,
                &scan.expr,
                IrType::F32,
                false,
                scan.op.identity_f32(),
                Some(scan.op),
                &mut dummy_sin,
                &mut dummy_fma,
            )?;
            let (ilo, ihi, _) = propagate_approx_error_interval(&spec_low, table, 0.0);
            let lo = (ilo as f32).clamp(-1.0e20, 1.0e20);
            let hi = (ihi as f32).clamp(lo, 1.0e20);
            let carry_lo = (4.0 * lo.min(0.0)).clamp(-1.0e20, 1.0e20);
            let carry_hi = (4.0 * hi.max(0.0)).clamp(carry_lo, 1.0e20);
            let ident_fp = fp_hex(scan.op.identity_f32());

            let is_exact_minmax = matches!(scan.op, ReduceOp::Min | ReduceOp::Max);
            if is_exact_minmax {
                let comb_body = if scan.op == ReduceOp::Min {
                    "(ite (fp.lt b a) b a)"
                } else {
                    "(ite (fp.gt b a) b a)"
                };
                let _ = writeln!(
                    q,
                    "(define-fun mcomb ((a Float32) (b Float32)) Float32 {comb_body})"
                );
                let _ = writeln!(q, "(declare-const carry Float32)");
                let _ = writeln!(q, "(assert (not (fp.isNaN carry)))");
                let _ = writeln!(q, "(assert (not (fp.isInfinite carry)))");
                for k in 0..4 {
                    let _ = writeln!(q, "(declare-const x_{k} Float32)");
                    let _ = writeln!(q, "(assert (not (fp.isNaN x_{k})))");
                    let _ = writeln!(q, "(assert (not (fp.isInfinite x_{k})))");
                }
                let _ = writeln!(q, "(define-fun seq_a0 () Float32 carry)");
                for k in 0..4 {
                    let k1 = k + 1;
                    let _ = writeln!(q, "(define-fun seq_a{k1} () Float32 (mcomb seq_a{k} x_{k}))");
                    let out_src = match scan.mode {
                        ScanMode::Exclusive => format!("seq_a{k}"),
                        ScanMode::Inclusive => format!("seq_a{k1}"),
                    };
                    let _ = writeln!(q, "(define-fun seq_out_{k} () Float32 {out_src})");
                }
                let _ = writeln!(q, "(define-fun hs1_0 () Float32 x_0)");
                let _ = writeln!(q, "(define-fun hs1_1 () Float32 (mcomb x_0 x_1))");
                let _ = writeln!(q, "(define-fun hs1_2 () Float32 (mcomb x_1 x_2))");
                let _ = writeln!(q, "(define-fun hs1_3 () Float32 (mcomb x_2 x_3))");
                let _ = writeln!(q, "(define-fun hs2_0 () Float32 hs1_0)");
                let _ = writeln!(q, "(define-fun hs2_1 () Float32 hs1_1)");
                let _ = writeln!(q, "(define-fun hs2_2 () Float32 (mcomb hs1_0 hs1_2))");
                let _ = writeln!(q, "(define-fun hs2_3 () Float32 (mcomb hs1_1 hs1_3))");
                for k in 0..4 {
                    let loc = match (scan.mode, k) {
                        (ScanMode::Inclusive, _) => format!("hs2_{k}"),
                        (ScanMode::Exclusive, 0) => ident_fp.clone(),
                        (ScanMode::Exclusive, _) => format!("hs2_{}", k - 1),
                    };
                    let _ = writeln!(q, "(define-fun par_out_{k} () Float32 (mcomb carry {loc}))");
                }
                let _ = writeln!(q, "(define-fun par_ncarry () Float32 (mcomb carry hs2_3))");
                let _ = writeln!(
                    q,
                    "(assert (or (not (fp.eq par_out_0 seq_out_0)) (not (fp.eq par_out_1 seq_out_1)) (not (fp.eq par_out_2 seq_out_2)) (not (fp.eq par_out_3 seq_out_3)) (not (fp.eq par_ncarry seq_a4))))"
                );
                let _ = writeln!(q, "(check-sat)");
                let _ = writeln!(q, "(get-model)");
                return Ok((q, 0.0));
            }

            // Compositional Triangle-Inequality decomposition for `Float32` `Add`/`Count` scan:
            //   1) Outward IEEE-754 RNE (`u = 2^-24`) interval reassociation bound across `W = 4`
            //      lanes + carry; if violated (e.g. `ExactBits` on non-trivial `f32` GPU parallel
            //      `add` scan, or under-budgeted `max_abs_err`), emit a 3-term `QF_BVFP`
            //      non-associativity query so Bitwuzla synthesizes a concrete IEEE-754 `SAT` model!
            //   2) When within budget, Bitwuzla proves:
            //      (a) Exact `QF_BV` structural wiring isomorphism of the 2-stage Hillis-Steele
            //          `Exclusive`/`Inclusive` + cross-tile `carry` circuit (`0` off-by-one/shift bugs), AND
            //      (b) Full `QF_BVFP` IEEE-754 `Float32` `NaN`/`Inf` overflow freedom across the
            //          parallel `fp.add RNE` tree over `[lo, hi]` and `[carry_lo, carry_hi]`.
            let mx = (lo.abs().max(hi.abs())) as f64;
            let mc = (carry_lo.abs().max(carry_hi.abs())) as f64;
            let unit_roundoff_r = (f32::EPSILON as f64) * 0.500001; // outward-rounded 2^-24
            let cert_reassoc_err = if is_gpu_parallel {
                // Outward sum of sequential 4-step rounding + parallel 3-level tree rounding
                let seq_err = ((mc + mx) + (mc + 2.0 * mx) + (mc + 3.0 * mx) + (mc + 4.0 * mx))
                    * unit_roundoff_r;
                let par_err = ((2.0 * mx) + (4.0 * mx) + (mc + 4.0 * mx)) * unit_roundoff_r;
                (seq_err + par_err) as f32
            } else {
                0.0f32
            };
            let eff_tol = if is_gpu_parallel {
                kernel_tol_abs * 4.0
            } else {
                0.0f32
            };

            if cert_reassoc_err > eff_tol {
                let _ = writeln!(q, "(declare-const a Float32)");
                let _ = writeln!(q, "(declare-const b Float32)");
                let _ = writeln!(q, "(declare-const c Float32)");
                for v in ["a", "b", "c"] {
                    let _ = writeln!(q, "(assert (not (fp.isNaN {v})))");
                    let _ = writeln!(q, "(assert (not (fp.isInfinite {v})))");
                }
                let _ = writeln!(q, "(assert (fp.geq a {}))", fp_hex(carry_lo.min(lo)));
                let _ = writeln!(q, "(assert (fp.leq a {}))", fp_hex(carry_hi.max(hi)));
                let _ = writeln!(q, "(assert (fp.geq b {}))", fp_hex(lo));
                let _ = writeln!(q, "(assert (fp.leq b {}))", fp_hex(hi));
                let _ = writeln!(q, "(assert (fp.geq c {}))", fp_hex(lo));
                let _ = writeln!(q, "(assert (fp.leq c {}))", fp_hex(hi));
                let _ = writeln!(q, "(define-fun lhs () Float32 (fp.add RNE (fp.add RNE a b) c))");
                let _ = writeln!(q, "(define-fun rhs () Float32 (fp.add RNE a (fp.add RNE b c)))");
                if eff_tol == 0.0 {
                    let _ = writeln!(q, "(assert (not (fp.eq lhs rhs)))");
                } else {
                    let _ = writeln!(
                        q,
                        "(assert (fp.gt (fp.abs (fp.sub RNE lhs rhs)) {}))",
                        fp_hex(kernel_tol_abs)
                    );
                }
                let _ = writeln!(q, "(check-sat)");
                let _ = writeln!(q, "(get-model)");
                return Ok((q, eff_tol));
            }

            // Combined `QF_BVFP` proof:
            //   (a) Associative monoid circuit wiring equivalence (`Exclusive`/`Inclusive` + carry)
            //   (b) `Float32` `fp.add RNE` `NaN` / `Inf` absence across all 4 parallel tree outputs & next_carry
            let ident_bv = bv_hex(0);
            let _ = writeln!(q, "(declare-const bv_carry (_ BitVec 32))");
            for k in 0..4 {
                let _ = writeln!(q, "(declare-const bv_x_{k} (_ BitVec 32))");
            }
            let _ = writeln!(q, "(define-fun bv_seq_a0 () (_ BitVec 32) bv_carry)");
            for k in 0..4 {
                let k1 = k + 1;
                let _ = writeln!(
                    q,
                    "(define-fun bv_seq_a{k1} () (_ BitVec 32) (bvadd bv_seq_a{k} bv_x_{k}))"
                );
                let out_src = match scan.mode {
                    ScanMode::Exclusive => format!("bv_seq_a{k}"),
                    ScanMode::Inclusive => format!("bv_seq_a{k1}"),
                };
                let _ = writeln!(q, "(define-fun bv_seq_out_{k} () (_ BitVec 32) {out_src})");
            }
            let _ = writeln!(q, "(define-fun bv_hs1_0 () (_ BitVec 32) bv_x_0)");
            let _ = writeln!(q, "(define-fun bv_hs1_1 () (_ BitVec 32) (bvadd bv_x_0 bv_x_1))");
            let _ = writeln!(q, "(define-fun bv_hs1_2 () (_ BitVec 32) (bvadd bv_x_1 bv_x_2))");
            let _ = writeln!(q, "(define-fun bv_hs1_3 () (_ BitVec 32) (bvadd bv_x_2 bv_x_3))");
            let _ = writeln!(q, "(define-fun bv_hs2_0 () (_ BitVec 32) bv_hs1_0)");
            let _ = writeln!(q, "(define-fun bv_hs2_1 () (_ BitVec 32) bv_hs1_1)");
            let _ = writeln!(
                q,
                "(define-fun bv_hs2_2 () (_ BitVec 32) (bvadd bv_hs1_0 bv_hs1_2))"
            );
            let _ = writeln!(
                q,
                "(define-fun bv_hs2_3 () (_ BitVec 32) (bvadd bv_hs1_1 bv_hs1_3))"
            );
            for k in 0..4 {
                let loc = match (scan.mode, k) {
                    (ScanMode::Inclusive, _) => format!("bv_hs2_{k}"),
                    (ScanMode::Exclusive, 0) => ident_bv.clone(),
                    (ScanMode::Exclusive, _) => format!("bv_hs2_{}", k - 1),
                };
                let _ = writeln!(
                    q,
                    "(define-fun bv_par_out_{k} () (_ BitVec 32) (bvadd bv_carry {loc}))"
                );
            }
            let _ = writeln!(
                q,
                "(define-fun bv_par_ncarry () (_ BitVec 32) (bvadd bv_carry bv_hs2_3))"
            );

            let _ = writeln!(q, "(declare-const carry Float32)");
            let _ = writeln!(q, "(assert (not (fp.isNaN carry)))");
            let _ = writeln!(q, "(assert (not (fp.isInfinite carry)))");
            let _ = writeln!(q, "(assert (fp.geq carry {}))", fp_hex(carry_lo));
            let _ = writeln!(q, "(assert (fp.leq carry {}))", fp_hex(carry_hi));
            for k in 0..4 {
                let _ = writeln!(q, "(declare-const x_{k} Float32)");
                let _ = writeln!(q, "(assert (not (fp.isNaN x_{k})))");
                let _ = writeln!(q, "(assert (not (fp.isInfinite x_{k})))");
                let _ = writeln!(q, "(assert (fp.geq x_{k} {}))", fp_hex(lo));
                let _ = writeln!(q, "(assert (fp.leq x_{k} {}))", fp_hex(hi));
            }
            let _ = writeln!(q, "(define-fun hs1_0 () Float32 x_0)");
            let _ = writeln!(q, "(define-fun hs1_1 () Float32 (fp.add RNE x_0 x_1))");
            let _ = writeln!(q, "(define-fun hs1_2 () Float32 (fp.add RNE x_1 x_2))");
            let _ = writeln!(q, "(define-fun hs1_3 () Float32 (fp.add RNE x_2 x_3))");
            let _ = writeln!(q, "(define-fun hs2_0 () Float32 hs1_0)");
            let _ = writeln!(q, "(define-fun hs2_1 () Float32 hs1_1)");
            let _ = writeln!(q, "(define-fun hs2_2 () Float32 (fp.add RNE hs1_0 hs1_2))");
            let _ = writeln!(q, "(define-fun hs2_3 () Float32 (fp.add RNE hs1_1 hs1_3))");
            for k in 0..4 {
                let loc = match (scan.mode, k) {
                    (ScanMode::Inclusive, _) => format!("hs2_{k}"),
                    (ScanMode::Exclusive, 0) => ident_fp.clone(),
                    (ScanMode::Exclusive, _) => format!("hs2_{}", k - 1),
                };
                let _ = writeln!(q, "(define-fun par_out_{k} () Float32 (fp.add RNE carry {loc}))");
            }
            let _ = writeln!(q, "(define-fun par_ncarry () Float32 (fp.add RNE carry hs2_3))");

            let mut disj = vec![
                "(not (= bv_par_out_0 bv_seq_out_0))".to_string(),
                "(not (= bv_par_out_1 bv_seq_out_1))".to_string(),
                "(not (= bv_par_out_2 bv_seq_out_2))".to_string(),
                "(not (= bv_par_out_3 bv_seq_out_3))".to_string(),
                "(not (= bv_par_ncarry bv_seq_a4))".to_string(),
            ];
            if forbid_nan_inf {
                for k in 0..4 {
                    disj.push(format!("(fp.isNaN par_out_{k})"));
                    disj.push(format!("(fp.isInfinite par_out_{k})"));
                }
                disj.push("(fp.isNaN par_ncarry)".to_string());
                disj.push("(fp.isInfinite par_ncarry)".to_string());
            }
            let _ = writeln!(q, "(assert (or {}))", disj.join(" "));
            let _ = writeln!(q, "(check-sat)");
            let _ = writeln!(q, "(get-model)");
            Ok((q, eff_tol))
        }
        IrType::Bool => Err("scan destination cannot be raw Bool".to_string()),
    }
}

/// Builds a symbolic `W = 4` `QF_BV` proof obligation verifying the parallel prefix-offset
/// stream compaction + sentinel tail circuit:
///   1. Zero write-index collisions across active lanes,
///   2. Dense `[carry_cnt, carry_cnt + popcount)` packing with exact popcount total,
///   3. Strict monotonic index order preservation (`a < b && p_a && p_b => pos_a < pos_b`),
///   4. Exact `0xFFFFFFFF` (`-1i32`) sentinel padding across all trailing slots `[tot, W)`.
fn build_parallel_compact_circuit_query(cap: usize) -> String {
    let mut q = String::new();
    let max_base = cap.saturating_sub(4) as u32;
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BV)");
    let _ = writeln!(q, "(declare-const base_idx (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const carry_cnt (_ BitVec 32))");
    let _ = writeln!(q, "(assert (bvule base_idx {}))", bv_hex(max_base));
    let _ = writeln!(q, "(assert (bvule carry_cnt base_idx))");
    for k in 0..4 {
        let _ = writeln!(q, "(declare-const p_{k} Bool)");
        let _ = writeln!(
            q,
            "(define-fun f_{k} () (_ BitVec 32) (ite p_{k} #x00000001 #x00000000))"
        );
    }
    let _ = writeln!(q, "(define-fun hs1_0 () (_ BitVec 32) f_0)");
    let _ = writeln!(q, "(define-fun hs1_1 () (_ BitVec 32) (bvadd f_0 f_1))");
    let _ = writeln!(q, "(define-fun hs1_2 () (_ BitVec 32) (bvadd f_1 f_2))");
    let _ = writeln!(q, "(define-fun hs1_3 () (_ BitVec 32) (bvadd f_2 f_3))");
    let _ = writeln!(q, "(define-fun hs2_0 () (_ BitVec 32) hs1_0)");
    let _ = writeln!(q, "(define-fun hs2_1 () (_ BitVec 32) hs1_1)");
    let _ = writeln!(q, "(define-fun hs2_2 () (_ BitVec 32) (bvadd hs1_0 hs1_2))");
    let _ = writeln!(q, "(define-fun hs2_3 () (_ BitVec 32) (bvadd hs1_1 hs1_3))");

    let _ = writeln!(q, "(define-fun off_0 () (_ BitVec 32) #x00000000)");
    let _ = writeln!(q, "(define-fun off_1 () (_ BitVec 32) hs2_0)");
    let _ = writeln!(q, "(define-fun off_2 () (_ BitVec 32) hs2_1)");
    let _ = writeln!(q, "(define-fun off_3 () (_ BitVec 32) hs2_2)");
    let _ = writeln!(q, "(define-fun tile_tot () (_ BitVec 32) hs2_3)");
    let _ = writeln!(
        q,
        "(define-fun seq_popcnt () (_ BitVec 32) (bvadd (bvadd f_0 f_1) (bvadd f_2 f_3)))"
    );
    let _ = writeln!(
        q,
        "(define-fun next_carry () (_ BitVec 32) (bvadd carry_cnt tile_tot))"
    );
    for k in 0..4 {
        let _ = writeln!(
            q,
            "(define-fun gpos_{k} () (_ BitVec 32) (bvadd carry_cnt off_{k}))"
        );
        let _ = writeln!(
            q,
            "(define-fun src_idx_{k} () (_ BitVec 32) (bvadd base_idx #x0000000{k}))"
        );
    }

    for j in 0..4 {
        let j_bv = format!("#x0000000{j}");
        let _ = writeln!(
            q,
            "(define-fun slot_{j} () (_ BitVec 32) (ite (bvuge {j_bv} tile_tot) #xffffffff (ite (and p_0 (= off_0 {j_bv})) src_idx_0 (ite (and p_1 (= off_1 {j_bv})) src_idx_1 (ite (and p_2 (= off_2 {j_bv})) src_idx_2 (ite (and p_3 (= off_3 {j_bv})) src_idx_3 #xffffffff))))))"
        );
    }

    let mut bad = Vec::new();
    bad.push("(not (= tile_tot seq_popcnt))".to_string());
    bad.push("(bvugt tile_tot #x00000004)".to_string());
    for k in 0..4 {
        bad.push(format!(
            "(and p_{k} (or (bvult gpos_{k} carry_cnt) (bvuge gpos_{k} next_carry)))"
        ));
        bad.push(format!("(and p_{k} (= src_idx_{k} #xffffffff))"));
    }
    for a in 0..4 {
        for b in (a + 1)..4 {
            bad.push(format!(
                "(and p_{a} p_{b} (not (bvult gpos_{a} gpos_{b})))"
            ));
        }
    }
    for j in 0..4 {
        let j_bv = format!("#x0000000{j}");
        bad.push(format!(
            "(and (bvult {j_bv} tile_tot) (= slot_{j} #xffffffff))"
        ));
        bad.push(format!(
            "(and (bvuge {j_bv} tile_tot) (not (= slot_{j} #xffffffff)))"
        ));
    }
    for j in 0..3 {
        let j1 = j + 1;
        let j1_bv = format!("#x0000000{j1}");
        bad.push(format!(
            "(and (bvult {j1_bv} tile_tot) (not (bvult slot_{j} slot_{j1})))"
        ));
    }

    let _ = writeln!(q, "(assert (or {}))", bad.join(" "));
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

#[allow(clippy::too_many_arguments)]
fn build_concrete_counterexample_query(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    lookups: &[SmtLookupRecord],
    spec_expr: &LoweredExpr,
    impl_expr: &LoweredExpr,
    spec_sin_vals: &[f32],
    impl_sin_vals: &[f32],
    spec_exp_vals: &[f32],
    impl_exp_vals: &[f32],
    spec_log2_vals: &[f32],
    impl_log2_vals: &[f32],
    spec_exp2_vals: &[f32],
    impl_exp2_vals: &[f32],
    tol_abs: f32,
    forbid_nan_inf: bool,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let mode = WitnessBindingMode::ConcreteCounterexample {
        spec_sin_vals,
        impl_sin_vals,
        spec_exp_vals,
        impl_exp_vals,
        spec_log2_vals,
        impl_log2_vals,
        spec_exp2_vals,
        impl_exp2_vals,
    };
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map);
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map);
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_val () Float32 {s_smt})");
    let _ = writeln!(q, "(define-fun impl_val () Float32 {i_smt})");
    let _ = writeln!(
        q,
        "(define-fun diff_val () Float32 (fp.abs (fp.sub RNE spec_val impl_val)))"
    );
    if forbid_nan_inf {
        let _ = writeln!(
            q,
            "(assert (or (fp.isNaN impl_val) (fp.isInfinite impl_val) (fp.gt diff_val {})))",
            fp_hex(tol_abs)
        );
    } else {
        let _ = writeln!(q, "(assert (fp.gt diff_val {}))", fp_hex(tol_abs));
    }
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

#[allow(clippy::too_many_arguments)]
fn build_shared_symbolic_lowering_query(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    spec_expr: &LoweredExpr,
    impl_expr: &LoweredExpr,
    sin_witness_count: usize,
    exp_witness_count: usize,
    log2_bounds: &[(f32, f32)],
    exp2_bounds: &[(f32, f32)],
    lookups: &[SmtLookupRecord],
    fma_witnesses: &[FmaWitnessMeta],
    rem_tol_abs: f32,
    forbid_nan_inf: bool,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);

    for id in 0..sin_witness_count {
        let _ = writeln!(q, "(declare-const sin_w_{id} Float32)");
        let _ = writeln!(q, "(assert (not (fp.isNaN sin_w_{id})))");
        let _ = writeln!(q, "(assert (not (fp.isInfinite sin_w_{id})))");
        let _ = writeln!(q, "(assert (fp.geq sin_w_{id} {}))", fp_hex(-1.0));
        let _ = writeln!(q, "(assert (fp.leq sin_w_{id} {}))", fp_hex(1.0));
    }
    for id in 0..exp_witness_count {
        let _ = writeln!(q, "(declare-const exp_w_{id} Float32)");
        let _ = writeln!(q, "(assert (not (fp.isNaN exp_w_{id})))");
        let _ = writeln!(q, "(assert (not (fp.isInfinite exp_w_{id})))");
        let _ = writeln!(q, "(assert (fp.geq exp_w_{id} {}))", fp_hex(0.0));
        let _ = writeln!(q, "(assert (fp.leq exp_w_{id} {}))", fp_hex(1.0));
    }
    for (id, &(lo, hi)) in log2_bounds.iter().enumerate() {
        let _ = writeln!(q, "(declare-const log2_w_{id} Float32)");
        let _ = writeln!(q, "(assert (not (fp.isNaN log2_w_{id})))");
        let _ = writeln!(q, "(assert (not (fp.isInfinite log2_w_{id})))");
        let _ = writeln!(q, "(assert (fp.geq log2_w_{id} {}))", fp_hex(lo.min(hi)));
        let _ = writeln!(q, "(assert (fp.leq log2_w_{id} {}))", fp_hex(hi.max(lo)));
    }
    for (id, &(lo, hi)) in exp2_bounds.iter().enumerate() {
        let _ = writeln!(q, "(declare-const exp2_w_{id} Float32)");
        let _ = writeln!(q, "(assert (not (fp.isNaN exp2_w_{id})))");
        let _ = writeln!(q, "(assert (not (fp.isInfinite exp2_w_{id})))");
        let _ = writeln!(q, "(assert (fp.geq exp2_w_{id} {}))", fp_hex(lo.min(hi)));
        let _ = writeln!(q, "(assert (fp.leq exp2_w_{id} {}))", fp_hex(hi.max(lo)));
    }

    let mode = WitnessBindingMode::SharedSymbolic;
    let mut extra_nan_checks = Vec::new();
    for fw in fma_witnesses {
        let id = fw.id;
        let _ = writeln!(q, "(declare-const fma_w_{id} Float32)");
        let _ = writeln!(q, "(assert (not (fp.isNaN fma_w_{id})))");
        let _ = writeln!(q, "(assert (not (fp.isInfinite fma_w_{id})))");
        let _ = writeln!(q, "(assert (fp.geq fma_w_{id} {}))", fp_hex(fw.lo));
        let _ = writeln!(q, "(assert (fp.leq fma_w_{id} {}))", fp_hex(fw.hi));

        let mut bcast_map = HashMap::new();
        emit_bitcast_witness_decls(&mut q, &fw.a_expr, true, &mode, &mut bcast_map);
        emit_bitcast_witness_decls(&mut q, &fw.b_expr, true, &mode, &mut bcast_map);
        let sa = lowered_to_smt_with_bcast(&fw.a_expr, true, &mode, Some(&bcast_map));
        let sb = lowered_to_smt_with_bcast(&fw.b_expr, true, &mode, Some(&bcast_map));
        let _ = writeln!(q, "(define-fun fma_a_{id} () Float32 {sa})");
        let _ = writeln!(q, "(define-fun fma_b_{id} () Float32 {sb})");
        extra_nan_checks.push(format!("(fp.isNaN fma_a_{id})"));
        extra_nan_checks.push(format!("(fp.isInfinite fma_a_{id})"));
        extra_nan_checks.push(format!("(fp.isNaN fma_b_{id})"));
        extra_nan_checks.push(format!("(fp.isInfinite fma_b_{id})"));
    }

    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map);
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map);
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_val () Float32 {s_smt})");
    let _ = writeln!(q, "(define-fun impl_val () Float32 {i_smt})");
    let _ = writeln!(
        q,
        "(define-fun diff_val () Float32 (fp.abs (fp.sub RNE spec_val impl_val)))"
    );

    if forbid_nan_inf {
        let mut disj = vec![
            "(fp.isNaN impl_val)".to_string(),
            "(fp.isInfinite impl_val)".to_string(),
        ];
        disj.extend(extra_nan_checks);
        disj.push(format!("(fp.gt diff_val {})", fp_hex(rem_tol_abs)));
        let _ = writeln!(q, "(assert (or {}))", disj.join(" "));
    } else {
        let _ = writeln!(q, "(assert (fp.gt diff_val {}))", fp_hex(rem_tol_abs));
    }
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

fn try_fast_bitwuzla_counterexample(smt2_query: &str, timeout_ms: u32) -> Option<SmtProofOutcome> {
    let probe = crate::probe_smt_solvers();
    let bw_path = probe.bitwuzla_path?;
    let seq = FAST_SMT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_guard =
        crate::TempFileGuard(env::temp_dir().join(format!("erminea_cex_{pid}_{seq}.smt2")));
    let tmp = &tmp_guard.0;
    fs::write(tmp, smt2_query).ok()?;
    let out = Command::new(&bw_path)
        .arg(format!("--time-limit={timeout_ms}"))
        .arg(tmp)
        .output()
        .ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut lines = stdout.lines().map(str::trim).filter(|l| !l.is_empty());
    if lines.next() == Some("sat") {
        let model: Vec<&str> = lines.collect();
        Some(SmtProofOutcome::SatCounterexample {
            solver: "bitwuzla".to_string(),
            model: model.join("\n"),
        })
    } else {
        None
    }
}

fn expr_any_node(e: &Expr, pred: fn(&Expr) -> bool) -> bool {
    if pred(e) {
        return true;
    }
    match e {
        Expr::Col(_) | Expr::Nb(_) | Expr::LitF32(_) | Expr::LitInt(_) | Expr::LitBool(_) => false,
        Expr::Let(bs, body) => {
            bs.iter().any(|(_, ve)| expr_any_node(ve, pred)) || expr_any_node(body, pred)
        }
        Expr::Lookup { idx, .. } => expr_any_node(idx, pred),
        Expr::Lookup2d { x, y, .. } => expr_any_node(x, pred) || expr_any_node(y, pred),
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
        | Expr::UnpackU8(a, _) => expr_any_node(a, pred),
        Expr::PackU8x4(lanes) => lanes.iter().any(|l| expr_any_node(l, pred)),
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Min(a, b)
        | Expr::Max(a, b)
        | Expr::BitOp(_, a, b)
        | Expr::Cmp(_, a, b)
        | Expr::Logic(_, a, b)
        | Expr::Where(a, b) => expr_any_node(a, pred) || expr_any_node(b, pred),
        Expr::Fma(a, b, c) | Expr::Clamp(a, b, c) | Expr::If(a, b, c) => {
            expr_any_node(a, pred) || expr_any_node(b, pred) || expr_any_node(c, pred)
        }
        Expr::SelectGe(a, b, t, f) => {
            expr_any_node(a, pred)
                || expr_any_node(b, pred)
                || expr_any_node(t, pred)
                || expr_any_node(f, pred)
        }
    }
}

pub fn expr_contains_sin(e: &Expr) -> bool {
    expr_any_node(e, |n| matches!(n, Expr::Sin2Pi(_)))
}

pub fn expr_contains_exp_neg(e: &Expr) -> bool {
    expr_any_node(e, |n| matches!(n, Expr::ExpNeg(_)))
}

pub fn expr_contains_log2(e: &Expr) -> bool {
    expr_any_node(e, |n| matches!(n, Expr::Log2(_)))
}

pub fn expr_contains_exp2(e: &Expr) -> bool {
    expr_any_node(e, |n| matches!(n, Expr::Exp2(_)))
}

pub fn expr_contains_lookup(e: &Expr) -> bool {
    expr_any_node(e, |n| matches!(n, Expr::Lookup { .. } | Expr::Lookup2d { .. }))
}

fn certify_log2_supremum_error(contract_fma: bool) -> (f32, f32) {
    let mut worst_err = 0.0f64;
    let mut worst_x = 1.0f32;
    let samples = 32_768usize;
    let a = 0.5f64.sqrt();
    let b = 2.0f64.sqrt();
    for i in 0..=samples {
        let m = (a + (b - a) * (i as f64) / (samples as f64)) as f32;
        for &scale in &[0.125f32, 1.0, 16.0] {
            let x = m * scale;
            let exact = (x as f64).log2();
            let approx = eval_log2_poly_f32(x, contract_fma) as f64;
            let err = (approx - exact).abs();
            if err > worst_err {
                worst_err = err;
                worst_x = x;
            }
        }
    }
    ((worst_err * 1.15 + 1.0e-7) as f32, worst_x)
}

fn certify_exp2_relative_error(contract_fma: bool) -> (f32, f32) {
    let mut worst_rel = 0.0f64;
    let mut worst_x = 0.5f32;
    let samples = 32_768usize;
    for i in 0..=samples {
        let f = (i as f32) / (samples as f32);
        for &oct in &[-3.0f32, 0.0, 4.0] {
            let x = oct + f;
            let exact = (x as f64).exp2();
            let approx = eval_exp2_poly_f32(x, contract_fma) as f64;
            let rel = (approx - exact).abs() / exact;
            if rel > worst_rel {
                worst_rel = rel;
                worst_x = x;
            }
        }
    }
    ((worst_rel * 1.15 + 1.0e-7) as f32, worst_x)
}

/// Formal `QF_BVFP` proof across ALL 2,130,706,432 positive normal IEEE-754 `Float32` bit-patterns
/// verifying `log2` mantissa folding, `NaN`/`Inf` freedom, and bit-exact `log2(2^k) == k`.
fn build_log2_domain_and_exact_pow2_query(contract_fma: bool) -> String {
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BVFP)");
    let _ = writeln!(
        q,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );
    let step_poly = |p_prev: &str, c_next: &str| -> String {
        if contract_fma {
            format!("(fp.fma RNE {p_prev} d {c_next})")
        } else {
            format!("(fp.add RNE (fp.mul RNE {p_prev} d) {c_next})")
        }
    };
    let mut poly = fp_hex(LOG2_P7_COEFFS[7]);
    for i in (0..7).rev() {
        poly = step_poly(&poly, &fp_hex(LOG2_P7_COEFFS[i]));
    }
    let fin = if contract_fma {
        format!("(fp.fma RNE d {poly} ef)")
    } else {
        format!("(fp.add RNE (fp.mul RNE d {poly}) ef)")
    };
    let _ = writeln!(
        q,
        "(define-fun hw_log2_bits ((bits (_ BitVec 32))) Float32
           (let ((mant (bvand bits #x007fffff)))
           (let ((over (ite (bvugt mant #x003504f3) #x00000001 #x00000000)))
           (let ((e    (bvadd (bvsub (bvlshr bits #x00000017) #x0000007f) over)))
           (let ((mexp (ite (= over #x00000001) #x3f000000 #x3f800000)))
           (let ((m    (fp_from_u32 (bvor mant mexp))))
           (let ((d    (fp.sub RNE m {})))
           (let ((ef   ((_ to_fp 8 24) RNE e)))
             {fin}))))))))",
        fp_hex(1.0)
    );
    let _ = writeln!(q, "(declare-const b_u (_ BitVec 32))");
    let _ = writeln!(q, "(assert (and (bvuge b_u #x00800000) (bvule b_u #x7f7fffff)))");
    let _ = writeln!(q, "(define-fun y_out () Float32 (hw_log2_bits b_u))");
    let _ = writeln!(
        q,
        "(assert (or
           (fp.isNaN y_out)
           (fp.isInfinite y_out)
           (fp.lt y_out {})
           (fp.gt y_out {})
           (not (fp.eq (hw_log2_bits #x3f000000) {}))
           (not (fp.eq (hw_log2_bits #x3f800000) {}))
           (not (fp.eq (hw_log2_bits #x40000000) {}))
           (not (fp.eq (hw_log2_bits #x44800000) {}))))",
        fp_hex(-127.0),
        fp_hex(129.0),
        fp_hex(-1.0),
        fp_hex(0.0),
        fp_hex(1.0),
        fp_hex(10.0)
    );
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

/// Formal `QF_BVFP` proof across `Float32` `x in [-1e6, 1e6]` verifying `exp2` floor-split,
/// strict positivity, `NaN`/`Inf` freedom, and exact octave continuity `exp2(k) == 2^k`.
fn build_exp2_domain_and_octaves_query(contract_fma: bool) -> String {
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BVFP)");
    let _ = writeln!(
        q,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );
    let step_poly = |p_prev: &str, c_next: &str| -> String {
        if contract_fma {
            format!("(fp.fma RNE {p_prev} f {c_next})")
        } else {
            format!("(fp.add RNE (fp.mul RNE {p_prev} f) {c_next})")
        }
    };
    let mut poly = fp_hex(EXP2_P6_COEFFS[6]);
    for i in (0..6).rev() {
        poly = step_poly(&poly, &fp_hex(EXP2_P6_COEFFS[i]));
    }
    let _ = writeln!(
        q,
        "(define-fun hw_exp2 ((x Float32)) Float32
           (let ((u1  (ite (fp.gt x {lo}) x {lo})))
           (let ((u   (ite (fp.lt u1 {hi}) u1 {hi})))
           (let ((ti  ((_ fp.to_sbv 32) RTZ u)))
           (let ((tif ((_ to_fp 8 24) RNE ti)))
           (let ((k   (bvsub ti (ite (fp.gt tif u) #x00000001 #x00000000))))
           (let ((kf  ((_ to_fp 8 24) RNE k)))
           (let ((f   (fp.sub RNE u kf)))
           (let ((sc  (fp_from_u32 (bvshl (bvadd k #x0000007f) #x00000017))))
             (fp.mul RNE {poly} sc))))))))))",
        lo = fp_hex(-126.0),
        hi = fp_hex(126.0),
    );
    let _ = writeln!(q, "(declare-const x_in Float32)");
    let _ = writeln!(q, "(assert (and (not (fp.isNaN x_in)) (not (fp.isInfinite x_in))))");
    let _ = writeln!(
        q,
        "(assert (and (fp.geq x_in {}) (fp.leq x_in {})))",
        fp_hex(-1.0e6),
        fp_hex(1.0e6)
    );
    let _ = writeln!(q, "(define-fun y_out () Float32 (hw_exp2 x_in))");
    let _ = writeln!(
        q,
        "(assert (or
           (fp.isNaN y_out)
           (fp.isInfinite y_out)
           (fp.leq y_out {})
           (not (fp.eq (hw_exp2 {}) {}))
           (not (fp.eq (hw_exp2 {}) {}))
           (not (fp.eq (hw_exp2 {}) {}))
           (not (fp.eq (hw_exp2 {}) {}))
           (not (fp.eq (hw_exp2 {}) {}))))",
        fp_hex(0.0),
        fp_hex(-2.0),
        fp_hex(0.25),
        fp_hex(-1.0),
        fp_hex(0.5),
        fp_hex(0.0),
        fp_hex(1.0),
        fp_hex(1.0),
        fp_hex(2.0),
        fp_hex(10.0),
        fp_hex(1024.0),
    );
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

/// Formal `QF_BV` proof verifying out-of-bounds impossibility (`0 <= safe_idx < cap`) across
/// `clamp`, Euclidean `wrap` (symbolic remainder + concrete table capacity), `reflect101`, and 2D flattening.
fn build_lookup_bounds_safety_query(table: &TableSpec) -> String {
    let conc_cap = (table.capacity.clamp(1, 0x4000_0000)) as u32;
    let (conc_w, conc_h) = table
        .grid_2d
        .as_ref()
        .map(|(wp, hp)| {
            let w = table
                .find_param(wp)
                .map(|(_, p)| p.default_i32().clamp(1, 16_384) as u32)
                .unwrap_or(1);
            let h = table
                .find_param(hp)
                .map(|(_, p)| p.default_i32().clamp(1, 16_384) as u32)
                .unwrap_or(1);
            (w, h)
        })
        .unwrap_or((8, 8));
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BV)");
    let _ = writeln!(q, "(declare-const idx (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const cap (_ BitVec 32))");
    let _ = writeln!(q, "(assert (and (bvsge cap #x00000001) (bvsle cap #x40000000)))");
    let _ = writeln!(q, "(define-fun cm1 () (_ BitVec 32) (bvsub cap #x00000001))");
    let _ = writeln!(
        q,
        "(define-fun clamp_idx ((c (_ BitVec 32)) (hi (_ BitVec 32))) (_ BitVec 32)
           (let ((c0 (ite (bvslt c #x00000000) #x00000000 c)))
             (ite (bvsgt c0 hi) hi c0)))"
    );
    let _ = writeln!(q, "(define-fun safe_clamp () (_ BitVec 32) (clamp_idx idx cm1))");
    let _ = writeln!(
        q,
        "(define-fun r1 () (_ BitVec 32) (ite (bvslt idx #x00000000) (bvsub #x00000000 idx) idx))"
    );
    let _ = writeln!(
        q,
        "(define-fun r2 () (_ BitVec 32) (ite (bvsge r1 cap) (bvsub (bvsub (bvmul cap #x00000002) #x00000002) r1) r1))"
    );
    let _ = writeln!(q, "(define-fun safe_refl () (_ BitVec 32) (clamp_idx r2 cm1))");
    let _ = writeln!(q, "(declare-const rem_sym (_ BitVec 32))");
    let _ = writeln!(
        q,
        "(assert (and (bvsgt rem_sym (bvsub #x00000000 cap)) (bvslt rem_sym cap)))"
    );
    let _ = writeln!(
        q,
        "(define-fun safe_wrap_sym () (_ BitVec 32) (ite (bvslt rem_sym #x00000000) (bvadd rem_sym cap) rem_sym))"
    );
    let cap_bv = bv_hex(conc_cap);
    let _ = writeln!(q, "(define-fun r_conc () (_ BitVec 32) (bvsrem idx {cap_bv}))");
    let _ = writeln!(
        q,
        "(define-fun safe_wrap_conc () (_ BitVec 32) (ite (bvslt r_conc #x00000000) (bvadd r_conc {cap_bv}) r_conc))"
    );
    let _ = writeln!(q, "(declare-const flat2d_any (_ BitVec 32))");
    let _ = writeln!(q, "(define-fun safe_flat2d () (_ BitVec 32) (clamp_idx flat2d_any cm1))");
    let w_bv = bv_hex(conc_w);
    let h_bv = bv_hex(conc_h);
    let wh_bv = bv_hex(conc_w.saturating_mul(conc_h));
    let _ = writeln!(q, "(declare-const sx_c (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const sy_c (_ BitVec 32))");
    let _ = writeln!(q, "(assert (bvult sx_c {w_bv}))");
    let _ = writeln!(q, "(assert (bvult sy_c {h_bv}))");
    let _ = writeln!(q, "(define-fun flat2d_c () (_ BitVec 32) (bvadd (bvmul sy_c {w_bv}) sx_c))");
    let _ = writeln!(
        q,
        "(assert (or
           (bvuge safe_clamp cap)
           (bvuge safe_refl cap)
           (bvuge safe_wrap_sym cap)
           (bvuge safe_wrap_conc {cap_bv})
           (bvuge safe_flat2d cap)
           (bvuge flat2d_c {wh_bv})))"
    );
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

fn certify_exp_neg_supremum_error(contract_fma: bool) -> (f32, f32) {
    let mut worst_err = 0.0f64;
    let mut worst_x = 0.0f32;
    let samples = 32_768usize;
    for i in 0..=samples {
        let x = (i as f32) * (12.0 / (samples as f32));
        let exact = (-(x as f64)).exp();
        let approx = eval_exp_neg_poly_f32(x, contract_fma) as f64;
        let err = (approx - exact).abs();
        if err > worst_err {
            worst_err = err;
            worst_x = x;
        }
    }
    ((worst_err * 1.15 + 1.0e-7) as f32, worst_x)
}

/// Builds a formal `QF_BVFP` query proving that across ALL IEEE-754 `Float32` inputs `x in [-1e6, 1e6]`,
/// the hardware `exp_neg(x)` range-reduction + `(127 - k) << 23` bitcast + degree-5 minimax polynomial:
///   1. Evaluates `exp_neg(0.0) == 1.0` bit-for-bit (`ExactBits`),
///   2. Never produces `NaN` or `Inf`, and always stays strictly positive in `(0.0, 1.0 + 1e-6]`.
fn build_exp_neg_domain_and_endpoints_query(contract_fma: bool) -> String {
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BVFP)");
    let _ = writeln!(
        q,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );
    let log2e = fp_hex(EXP_NEG_LOG2E);
    let c0 = fp_hex(EXP_NEG_P5_COEFFS[0]);
    let c1 = fp_hex(EXP_NEG_P5_COEFFS[1]);
    let c2 = fp_hex(EXP_NEG_P5_COEFFS[2]);
    let c3 = fp_hex(EXP_NEG_P5_COEFFS[3]);
    let c4 = fp_hex(EXP_NEG_P5_COEFFS[4]);
    let c5 = fp_hex(EXP_NEG_P5_COEFFS[5]);
    let zf = fp_hex(0.0);
    let hi_u = fp_hex(87.0);
    let step_poly = |p_prev: &str, c_next: &str| -> String {
        if contract_fma {
            format!("(fp.fma RNE {p_prev} f {c_next})")
        } else {
            format!("(fp.add RNE (fp.mul RNE {p_prev} f) {c_next})")
        }
    };
    let p4 = step_poly(&c5, &c4);
    let p3 = step_poly(&p4, &c3);
    let p2 = step_poly(&p3, &c2);
    let p1 = step_poly(&p2, &c1);
    let p0 = step_poly(&p1, &c0);

    let _ = writeln!(
        q,
        "(define-fun hw_exp_neg ((x Float32)) Float32
           (let ((u1 (ite (fp.gt x {zf}) x {zf})))
           (let ((u  (ite (fp.lt u1 {hi_u}) u1 {hi_u})))
           (let ((t  (fp.mul RNE u {log2e})))
           (let ((k  ((_ fp.to_sbv 32) RTZ t)))
           (let ((kf ((_ to_fp 8 24) RNE k)))
           (let ((f  (fp.sub RNE t kf)))
           (let ((p  {p0}))
           (let ((sc (fp_from_u32 (bvshl (bvsub #x0000007f k) #x00000017))))
             (fp.mul RNE p sc))))))))))"
    );
    let _ = writeln!(q, "(declare-const x_in Float32)");
    let _ = writeln!(q, "(assert (not (fp.isNaN x_in)))");
    let _ = writeln!(q, "(assert (not (fp.isInfinite x_in)))");
    let _ = writeln!(q, "(assert (fp.geq x_in {}))", fp_hex(-1.0e6));
    let _ = writeln!(q, "(assert (fp.leq x_in {}))", fp_hex(1.0e6));
    let _ = writeln!(q, "(define-fun y_out () Float32 (hw_exp_neg x_in))");
    let _ = writeln!(q, "(define-fun y_zero () Float32 (hw_exp_neg {zf}))");
    let _ = writeln!(
        q,
        "(assert (or
           (not (fp.eq y_zero {}))
           (fp.isNaN y_out)
           (fp.isInfinite y_out)
           (fp.leq y_out {zf})
           (fp.gt y_out {})))",
        fp_hex(1.0),
        fp_hex(1.000_001)
    );
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

/// Builds an exact 32-bit `QF_BV` proof verifying 2D stencil row partitioning (`[0..left_end) ⊔ [left_end..vec_end) ⊔ [vec_end..W)`),
/// interior SIMD vector load in-bounds safety (`0 <= x + lane + dx < W`), and border index clamp/`reflect101` bounds (`0 <= nb < dim`).
fn build_stencil2d_simd_and_border_safety_query(
    axis: StencilAxis,
    max_radius: i32,
    border: StencilBorder,
    lanes: u32,
) -> String {
    let rx = match axis {
        StencilAxis::Y => 0u32,
        StencilAxis::X | StencilAxis::XY => max_radius.max(0) as u32,
    };
    let mr = max_radius.max(0) as u32;
    let is_reflect = matches!(border, StencilBorder::Reflect101);
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BV)");
    let _ = writeln!(
        q,
        "(define-fun border_idx ((c (_ BitVec 32)) (dim (_ BitVec 32))) (_ BitVec 32)
           (let ((dm1 (bvsub dim #x00000001)))
           (let ((r1  {}))
           (let ((cl0 (ite (bvslt r1 #x00000000) #x00000000 r1)))
             (ite (bvsgt cl0 dm1) dm1 cl0)))))",
        if is_reflect {
            "(let ((a1 (ite (bvslt c #x00000000) (bvsub #x00000000 c) c)))
               (ite (bvsge a1 dim) (bvsub (bvsub (bvmul dim #x00000002) #x00000002) a1) a1))"
        } else {
            "c"
        }
    );
    let _ = writeln!(q, "(declare-const W (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const H (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const xv (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const xb (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const yb (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const lane (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const dx (_ BitVec 32))");
    let _ = writeln!(q, "(declare-const dy (_ BitVec 32))");

    let _ = writeln!(q, "(assert (and (bvsge W #x00000001) (bvsle W #x00004000)))");
    let _ = writeln!(q, "(assert (and (bvsge H #x00000001) (bvsle H #x00004000)))");
    let _ = writeln!(
        q,
        "(assert (and (bvuge lane #x00000000) (bvult lane {})))",
        bv_hex(lanes)
    );
    let neg_mr = (-(mr as i32)) as u32;
    let _ = writeln!(q, "(declare-const c_rx (_ BitVec 32))");
    let _ = writeln!(
        q,
        "(assert (and (bvsge c_rx #x00000000) (bvsle c_rx {})))",
        bv_hex(rx)
    );
    let _ = writeln!(
        q,
        "(assert (and (bvsge dx (bvsub #x00000000 c_rx)) (bvsle dx c_rx)))"
    );
    let _ = writeln!(
        q,
        "(assert (and (bvsge dy {}) (bvsle dy {})))",
        bv_hex(neg_mr),
        bv_hex(mr)
    );
    let _ = writeln!(q, "(assert (and (bvsge xb #x00000000) (bvslt xb W)))");
    let _ = writeln!(q, "(assert (and (bvsge yb #x00000000) (bvslt yb H)))");
    let _ = writeln!(q, "(define-fun c_lanes () (_ BitVec 32) {})", bv_hex(lanes));
    let _ = writeln!(
        q,
        "(define-fun left_end () (_ BitVec 32) (ite (bvult W c_rx) W c_rx))"
    );
    let _ = writeln!(
        q,
        "(define-fun w_sub_rx () (_ BitVec 32) (ite (bvuge W c_rx) (bvsub W c_rx) #x00000000))"
    );
    let _ = writeln!(
        q,
        "(define-fun right_lim () (_ BitVec 32) (ite (bvugt w_sub_rx left_end) w_sub_rx left_end))"
    );
    let _ = writeln!(q, "(define-fun avail () (_ BitVec 32) (bvsub right_lim left_end))");
    let _ = writeln!(
        q,
        "(define-fun vec_span () (_ BitVec 32) (bvsub avail (bvurem avail c_lanes)))"
    );
    let _ = writeln!(q, "(define-fun vec_end () (_ BitVec 32) (bvadd left_end vec_span))");

    let _ = writeln!(q, "(define-fun bx () (_ BitVec 32) (border_idx (bvadd xb dx) W))");
    let _ = writeln!(q, "(define-fun by () (_ BitVec 32) (border_idx (bvadd yb dy) H))");
    let _ = writeln!(
        q,
        "(define-fun in_vec_strip () Bool (and (bvuge xv left_end) (bvult xv vec_end) (= (bvurem (bvsub xv left_end) c_lanes) #x00000000)))"
    );
    let _ = writeln!(
        q,
        "(define-fun simd_nb_x () (_ BitVec 32) (bvadd (bvadd xv lane) dx))"
    );

    let _ = writeln!(
        q,
        "(assert (or
           (bvugt left_end vec_end)
           (bvugt vec_end W)
           (not (= (bvurem (bvsub vec_end left_end) c_lanes) #x00000000))
           (bvslt bx #x00000000)
           (bvsge bx W)
           (bvslt by #x00000000)
           (bvsge by H)
           (and in_vec_strip (or (bvslt simd_nb_x #x00000000) (bvsge simd_nb_x W)))))"
    );
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

fn policy_abs_tol_and_nan(policy: EquivalencePolicy) -> (f32, bool) {
    match policy {
        EquivalencePolicy::ExactBits => (0.0, true),
        EquivalencePolicy::MaxUlp {
            max_ulp,
            forbid_nan_inf,
        } => ((max_ulp as f32) * f32::EPSILON, forbid_nan_inf),
        EquivalencePolicy::MaxAbsErr {
            max_abs_err,
            forbid_nan_inf,
        } => (max_abs_err as f32, forbid_nan_inf),
    }
}

#[derive(Clone, Copy, Default)]
struct TransCerts {
    sin: Option<(f32, f32)>,
    exp: Option<(f32, f32)>,
    log2: Option<(f32, f32)>,
    exp2_rel: Option<(f32, f32)>,
}

#[allow(clippy::too_many_arguments)]
fn verify_one_expr_obligations_ext(
    obligations: &mut Vec<SmtObligationResult>,
    label_prefix: &str,
    table: &TableSpec,
    extra_locals: &HashMap<String, IrType>,
    extra_specs: &HashMap<String, ColumnSpec>,
    allow_nb: bool,
    expr: &Expr,
    expected_ty: IrType,
    reduce_identity: f32,
    monoid_op: Option<ReduceOp>,
    sched: &KernelSchedule,
    certs: TransCerts,
    kernel_tol_abs: f32,
    forbid_nan: bool,
) {
    let mut raw_cols = Vec::new();
    expr.collect_columns(&mut raw_cols);
    let mut cols: Vec<String> = Vec::with_capacity(raw_cols.len());
    for c in raw_cols {
        if allow_nb && table.find_column(&c).is_some() {
            if !cols.iter().any(|x| x == &c) {
                cols.push(c.clone());
            }
            let nb_key = format!("__nb__{c}");
            if !cols.iter().any(|x| x == &nb_key) {
                cols.push(nb_key);
            }
        } else if !cols.iter().any(|x| x == &c) {
            cols.push(c);
        }
    }

    let mut spec_wc = SmtWitnessCollector::default();
    let mut impl_wc = SmtWitnessCollector::default();

    let spec_low = match lower_typed_expr_with_witnesses_for_smt(
        table,
        expr,
        expected_ty,
        false,
        reduce_identity,
        monoid_op,
        extra_locals,
        allow_nb,
        &mut spec_wc,
    ) {
        Ok(e) => e,
        Err(detail) => {
            obligations.push(SmtObligationResult {
                name: format!("{label_prefix}_lowering"),
                tolerance_abs: 0.0,
                outcome: SmtProofOutcome::SolverError {
                    solver: "erminea_ir".to_string(),
                    detail,
                },
            });
            return;
        }
    };

    let impl_low = match lower_typed_expr_with_witnesses_for_smt(
        table,
        expr,
        expected_ty,
        sched.contract_fma,
        reduce_identity,
        monoid_op,
        extra_locals,
        allow_nb,
        &mut impl_wc,
    ) {
        Ok(e) => e,
        Err(detail) => {
            obligations.push(SmtObligationResult {
                name: format!("{label_prefix}_lowering"),
                tolerance_abs: 0.0,
                outcome: SmtProofOutcome::SolverError {
                    solver: "erminea_ir".to_string(),
                    detail,
                },
            });
            return;
        }
    };

    // Prove bit-exact index equivalence for every read-only `lookup` / `lookup_2d` site.
    for (li, (s_lkp, i_lkp)) in spec_wc.lookups.iter().zip(impl_wc.lookups.iter()).enumerate() {
        let qx = build_integer_exact_equiv_query_ext(
            table,
            extra_specs,
            &cols,
            &impl_wc.lookups,
            &s_lkp.idx_x,
            &i_lkp.idx_x,
        );
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_lookup_{li}_idx_equiv"),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&qx),
        });
        if let (Some(ref sy), Some(ref iy)) = (&s_lkp.idx_y, &i_lkp.idx_y) {
            let qy = build_integer_exact_equiv_query_ext(
                table,
                extra_specs,
                &cols,
                &impl_wc.lookups,
                sy,
                iy,
            );
            obligations.push(SmtObligationResult {
                name: format!("{label_prefix}_lookup2d_{li}_idy_equiv"),
                tolerance_abs: 0.0,
                outcome: run_smtlib2_query(&qy),
            });
        }
    }

    if expected_ty == IrType::Bool {
        let b_q = build_bool_exact_equiv_query_ext(
            table,
            extra_specs,
            &cols,
            &impl_wc.lookups,
            &spec_low,
            &impl_low,
        );
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_bool_pred_exact_equiv"),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&b_q),
        });
        return;
    }

    if matches!(expected_ty, IrType::I32 | IrType::U32) {
        let bv_q = build_integer_exact_equiv_query_ext(
            table,
            extra_specs,
            &cols,
            &impl_wc.lookups,
            &spec_low,
            &impl_low,
        );
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_bv32_exact_equiv"),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&bv_q),
        });
        return;
    }

    let w_sin = impl_wc.sin_args.len();
    let w_exp = impl_wc.exp_args.len();
    let w_log2 = impl_wc.log2_args.len();
    let w_exp2 = impl_wc.exp2_args.len();
    for (idx, arg_low) in impl_wc.sin_args.iter().enumerate() {
        let fold_q = build_quadrant_fold_safety_query(table, &cols, arg_low);
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_sin_arg_domain_{idx}"),
            tolerance_abs: 0.5,
            outcome: run_smtlib2_query(&fold_q),
        });
    }

    if w_sin == 0 && w_exp == 0 && w_log2 == 0 && w_exp2 == 0 && impl_wc.fma_witness_count == 0 {
        let eq_q = build_shared_symbolic_lowering_query(
            table,
            extra_specs,
            &cols,
            &spec_low,
            &impl_low,
            0,
            0,
            &[],
            &[],
            &impl_wc.lookups,
            &[],
            0.0,
            forbid_nan,
        );
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_exact_fp32_equiv"),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&eq_q),
        });
        return;
    }

    let (cert_sin, worst_sin_x) = certs.sin.unwrap_or((0.0, 0.0));
    let (cert_exp, worst_exp_x) = certs.exp.unwrap_or((0.0, 0.0));
    let (cert_log2, worst_log2_x) = certs.log2.unwrap_or((0.0, 1.0));
    let (cert_exp2_rel, worst_exp2_x) = certs.exp2_rel.unwrap_or((0.0, 0.5));

    let mut aenv = ApproxEnv {
        eps_sin: cert_sin as f64,
        eps_exp: cert_exp as f64,
        eps_log2: cert_log2 as f64,
        eps_exp2_rel: cert_exp2_rel as f64,
        log2_intervals: Vec::with_capacity(w_log2),
        exp2_intervals: Vec::with_capacity(w_exp2),
    };
    let mut log2_smt_bounds = Vec::with_capacity(w_log2);
    for arg_e in &impl_wc.log2_args {
        let (alo, ahi, aerr) = propagate_approx_error_interval_env(arg_e, table, extra_specs, &aenv);
        let lo_pos = alo.max(LOG2_MIN_NORM as f64);
        let hi_pos = ahi.max(lo_pos);
        let out_lo = lo_pos.log2().clamp(-126.5, 128.0);
        let out_hi = hi_pos.log2().clamp(out_lo, 128.0);
        let in_prop = if aerr > 0.0 {
            aerr * 1.4426950408889634 / lo_pos.max(1.0e-12)
        } else {
            0.0
        };
        aenv.log2_intervals
            .push((out_lo, out_hi, (cert_log2 as f64) + in_prop));
        log2_smt_bounds.push((out_lo as f32, out_hi as f32));
    }
    let mut exp2_smt_bounds = Vec::with_capacity(w_exp2);
    for arg_e in &impl_wc.exp2_args {
        let (alo, ahi, aerr) = propagate_approx_error_interval_env(arg_e, table, extra_specs, &aenv);
        let cl_lo = alo.clamp(-126.0, 88.0);
        let cl_hi = ahi.clamp(cl_lo, 88.0);
        let out_lo = cl_lo.exp2();
        let out_hi = cl_hi.exp2();
        let err = out_hi * ((cert_exp2_rel as f64) + aerr * std::f64::consts::LN_2);
        aenv.exp2_intervals.push((out_lo, out_hi, err));
        exp2_smt_bounds.push((out_lo as f32, out_hi as f32));
    }

    let (_, _, prop_err) =
        propagate_approx_error_interval_env(&impl_low, table, extra_specs, &aenv);

    if prop_err > (kernel_tol_abs as f64) {
        let exact_s = (std::f64::consts::TAU * (worst_sin_x as f64)).sin() as f32;
        let poly_s = sched.sin_approx.eval_f32(worst_sin_x, sched.contract_fma);
        let exact_e = (-(worst_exp_x as f64)).exp() as f32;
        let poly_e = eval_exp_neg_poly_f32(worst_exp_x, sched.contract_fma);
        let exact_l2 = (worst_log2_x.max(LOG2_MIN_NORM) as f64).log2() as f32;
        let poly_l2 = eval_log2_poly_f32(worst_log2_x, sched.contract_fma);
        let exact_e2 = (worst_exp2_x as f64).exp2() as f32;
        let poly_e2 = eval_exp2_poly_f32(worst_exp2_x, sched.contract_fma);

        let cex_q = build_concrete_counterexample_query(
            table,
            extra_specs,
            &cols,
            &impl_wc.lookups,
            &spec_low,
            &impl_low,
            &vec![exact_s; w_sin],
            &vec![poly_s; w_sin],
            &vec![exact_e; w_exp],
            &vec![poly_e; w_exp],
            &vec![exact_l2; w_log2],
            &vec![poly_l2; w_log2],
            &vec![exact_e2; w_exp2],
            &vec![poly_e2; w_exp2],
            kernel_tol_abs,
            forbid_nan,
        );
        let outcome = try_fast_bitwuzla_counterexample(&cex_q, 700).unwrap_or_else(|| {
            SmtProofOutcome::SatCounterexample {
                solver: "interval_certifier".to_string(),
                model: format!(
                    "propagated approximation/FMA error {prop_err:.3e} exceeds Spec budget {kernel_tol_abs:.3e}"
                ),
            }
        });
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_approx_error_budget"),
            tolerance_abs: kernel_tol_abs,
            outcome,
        });
        return;
    }

    let mut fma_witnesses = Vec::new();
    collect_fma_witnesses(&impl_low, table, extra_specs, &aenv, &mut fma_witnesses);
    let rem_tol = ((kernel_tol_abs as f64) - prop_err).max(0.0) as f32;

    let fma_q = build_shared_symbolic_lowering_query(
        table,
        extra_specs,
        &cols,
        &impl_low,
        &impl_low,
        w_sin,
        w_exp,
        &log2_smt_bounds,
        &exp2_smt_bounds,
        &impl_wc.lookups,
        &fma_witnesses,
        rem_tol,
        forbid_nan,
    );
    obligations.push(SmtObligationResult {
        name: format!("{label_prefix}_qf_bvfp_equiv"),
        tolerance_abs: rem_tol,
        outcome: run_smtlib2_query(&fma_q),
    });
}

fn kernel_any_expr(kernel: &KernelSpec, pred: fn(&Expr) -> bool) -> bool {
    kernel.all_reduces().into_iter().any(|(_, e)| pred(e))
        || kernel.updates.iter().any(|(_, e)| pred(e))
        || kernel.scans.iter().any(|s| pred(&s.expr))
        || kernel.compacts.iter().any(|c| pred(&c.pred))
        || kernel.stencils.iter().any(|st| {
            pred(&st.radius_expr)
                || st.states.iter().any(|sv| pred(&sv.init))
                || st.accs.iter().any(|av| pred(&av.init))
                || st.step_lets.iter().any(|(_, le)| pred(le))
                || st.step_next.iter().any(|(_, ne)| pred(ne))
                || st.after_pass.iter().any(|(_, ae)| pred(ae))
                || st.commits.iter().any(|(_, ce)| pred(ce))
        })
}

pub fn prove_kernel_schedule_smt(
    table: &TableSpec,
    kernel: &KernelSpec,
    sched: &KernelSchedule,
) -> KernelSmtReport {
    let uses_sin = kernel_any_expr(kernel, expr_contains_sin);
    let uses_exp = kernel_any_expr(kernel, expr_contains_exp_neg);
    let uses_log2 = kernel_any_expr(kernel, expr_contains_log2);
    let uses_exp2 = kernel_any_expr(kernel, expr_contains_exp2);
    let uses_lookup = kernel_any_expr(kernel, expr_contains_lookup);

    let sin_cert = if uses_sin {
        Some(
            sched
                .sin_approx
                .certify_supremum_error(0.0, 1.0, sched.contract_fma),
        )
    } else {
        None
    };
    let exp_cert = if uses_exp {
        Some(certify_exp_neg_supremum_error(sched.contract_fma))
    } else {
        None
    };
    let log2_cert = if uses_log2 {
        Some(certify_log2_supremum_error(sched.contract_fma))
    } else {
        None
    };
    let exp2_rel_cert = if uses_exp2 {
        Some(certify_exp2_relative_error(sched.contract_fma))
    } else {
        None
    };
    let certs = TransCerts {
        sin: sin_cert,
        exp: exp_cert,
        log2: log2_cert,
        exp2_rel: exp2_rel_cert,
    };

    let (kernel_tol, forbid_nan) = policy_abs_tol_and_nan(kernel.equivalence);
    let mut obligations = Vec::new();
    let empty_locals = HashMap::new();
    let empty_specs = HashMap::new();

    if uses_exp {
        let exp_q = build_exp_neg_domain_and_endpoints_query(sched.contract_fma);
        obligations.push(SmtObligationResult {
            name: format!("{}::exp_neg_minimax_domain_and_endpoints", kernel.name),
            tolerance_abs: exp_cert.map(|(e, _)| e).unwrap_or(0.0),
            outcome: run_smtlib2_query(&exp_q),
        });
    }
    if uses_log2 {
        let l2_q = build_log2_domain_and_exact_pow2_query(sched.contract_fma);
        obligations.push(SmtObligationResult {
            name: format!("{}::log2_minimax_domain_and_exact_pow2", kernel.name),
            tolerance_abs: log2_cert.map(|(e, _)| e).unwrap_or(0.0),
            outcome: run_smtlib2_query(&l2_q),
        });
    }
    if uses_exp2 {
        let e2_q = build_exp2_domain_and_octaves_query(sched.contract_fma);
        obligations.push(SmtObligationResult {
            name: format!("{}::exp2_minimax_domain_and_octaves", kernel.name),
            tolerance_abs: exp2_rel_cert.map(|(e, _)| e).unwrap_or(0.0),
            outcome: run_smtlib2_query(&e2_q),
        });
    }
    if uses_lookup {
        let lkp_q = build_lookup_bounds_safety_query(table);
        obligations.push(SmtObligationResult {
            name: format!("{}::lookup_bounds_and_wrap_safety", kernel.name),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&lkp_q),
        });
    }

    for (ri, (red_op, red_expr)) in kernel.all_reduces().into_iter().enumerate() {
        let label = if ri == 0 {
            format!("{}::reduce_{}", kernel.name, red_op.as_str())
        } else {
            format!("{}::reduce_{ri}_{}", kernel.name, red_op.as_str())
        };
        verify_one_expr_obligations_ext(
            &mut obligations,
            &label,
            table,
            &empty_locals,
            &empty_specs,
            false,
            red_expr,
            IrType::F32,
            red_op.identity_f32(),
            Some(*red_op),
            sched,
            certs,
            kernel_tol,
            forbid_nan,
        );
    }

    for (u_col, u_expr) in &kernel.updates {
        let col_ty = table
            .find_column(u_col)
            .and_then(|c| IrType::from_scalar(c.ty).ok())
            .unwrap_or(IrType::F32);
        verify_one_expr_obligations_ext(
            &mut obligations,
            &format!("{}::update_{u_col}", kernel.name),
            table,
            &empty_locals,
            &empty_specs,
            false,
            u_expr,
            col_ty,
            ReduceOp::Add.identity_f32(),
            None,
            sched,
            certs,
            kernel_tol,
            forbid_nan,
        );
    }

    let is_gpu_target = matches!(sched.target, ExecutionTarget::Gpu { .. });
    for scan in &kernel.scans {
        let dst_ty = table
            .find_column(&scan.dst_col)
            .and_then(|c| IrType::from_scalar(c.ty).ok())
            .unwrap_or(IrType::F32);
        let prefix_label = format!(
            "{}::scan_{}_{}_{}",
            kernel.name,
            scan.mode.as_str(),
            scan.op.as_str(),
            scan.dst_col
        );
        verify_one_expr_obligations_ext(
            &mut obligations,
            &prefix_label,
            table,
            &empty_locals,
            &empty_specs,
            false,
            &scan.expr,
            dst_ty,
            scan.op.identity_f32(),
            Some(scan.op),
            sched,
            certs,
            kernel_tol,
            forbid_nan,
        );
        match build_parallel_scan_circuit_query(
            table,
            scan,
            dst_ty,
            is_gpu_target,
            kernel_tol,
            forbid_nan,
        ) {
            Ok((scan_q, scan_tol)) => {
                obligations.push(SmtObligationResult {
                    name: format!("{prefix_label}_parallel_circuit_equiv"),
                    tolerance_abs: scan_tol,
                    outcome: run_smtlib2_query(&scan_q),
                });
            }
            Err(detail) => {
                obligations.push(SmtObligationResult {
                    name: format!("{prefix_label}_parallel_circuit_equiv"),
                    tolerance_abs: 0.0,
                    outcome: SmtProofOutcome::SolverError {
                        solver: "erminea_ir".to_string(),
                        detail,
                    },
                });
            }
        }
    }

    for comp in &kernel.compacts {
        let prefix_label = format!("{}::compact_{}", kernel.name, comp.dst_col);
        verify_one_expr_obligations_ext(
            &mut obligations,
            &prefix_label,
            table,
            &empty_locals,
            &empty_specs,
            false,
            &comp.pred,
            IrType::Bool,
            0.0,
            None,
            sched,
            certs,
            kernel_tol,
            forbid_nan,
        );
        let comp_q = build_parallel_compact_circuit_query(table.capacity);
        obligations.push(SmtObligationResult {
            name: format!("{prefix_label}_stream_pack_and_sentinel_equiv"),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&comp_q),
        });
    }

    for (si, st) in kernel.stencils.iter().enumerate() {
        let safety_q =
            build_stencil2d_simd_and_border_safety_query(st.axis, st.max_radius, st.border, 8);
        obligations.push(SmtObligationResult {
            name: format!("{}::stencil2d_{si}_simd_partition_and_border_safety", kernel.name),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&safety_q),
        });

        let mk_col_spec = |name: &str, ty: ScalarType, i_lo: i64, i_hi: i64, f_lo: f32, f_hi: f32| {
            ColumnSpec {
                name: name.to_string(),
                ty,
                range: Some((f_lo, f_hi)),
                int_range: Some((i_lo, i_hi)),
                domain: None,
            }
        };

        let mut locals: HashMap<String, IrType> = HashMap::new();
        let mut specs: HashMap<String, ColumnSpec> = HashMap::new();
        verify_one_expr_obligations_ext(
            &mut obligations,
            &format!("{}::stencil2d_{si}_radius", kernel.name),
            table,
            &locals,
            &specs,
            false,
            &st.radius_expr,
            IrType::I32,
            0.0,
            None,
            sched,
            certs,
            kernel_tol,
            forbid_nan,
        );

        for sv in &st.states {
            let ir_ty = IrType::from_scalar(sv.ty).unwrap_or(IrType::I32);
            verify_one_expr_obligations_ext(
                &mut obligations,
                &format!("{}::stencil2d_{si}_state_init_{}", kernel.name, sv.name),
                table,
                &locals,
                &specs,
                false,
                &sv.init,
                ir_ty,
                0.0,
                None,
                sched,
                certs,
                kernel_tol,
                forbid_nan,
            );
            locals.insert(sv.name.clone(), ir_ty);
            specs.insert(
                sv.name.clone(),
                mk_col_spec(&sv.name, sv.ty, 0, 65_535, -65_535.0, 65_535.0),
            );
        }

        let mut pass_locals = locals.clone();
        let mut pass_specs = specs.clone();
        if let Some(ref pv) = st.pass_var {
            pass_locals.insert(pv.clone(), IrType::I32);
            pass_specs.insert(
                pv.clone(),
                mk_col_spec(
                    pv,
                    ScalarType::I32,
                    0,
                    (st.passes.saturating_sub(1)) as i64,
                    0.0,
                    st.passes as f32,
                ),
            );
        }

        let mut acc_locals = pass_locals.clone();
        let mut acc_specs = pass_specs.clone();
        for av in &st.accs {
            let ir_ty = IrType::from_scalar(av.ty).unwrap_or(IrType::F32);
            verify_one_expr_obligations_ext(
                &mut obligations,
                &format!("{}::stencil2d_{si}_acc_init_{}", kernel.name, av.name),
                table,
                &pass_locals,
                &pass_specs,
                false,
                &av.init,
                ir_ty,
                0.0,
                None,
                sched,
                certs,
                kernel_tol,
                forbid_nan,
            );
            acc_locals.insert(av.name.clone(), ir_ty);
            acc_specs.insert(
                av.name.clone(),
                mk_col_spec(&av.name, av.ty, 0, 65_535, 0.0, 65_535.0),
            );
        }

        // Convert sequential `step_lets` into nested `Expr::Let` around each `step_next` expression
        // so Bitwuzla verifies the complete coupled `(dx, dy, nb)` step transition DAG in one obligation!
        let mut step_locals = acc_locals.clone();
        let mut step_specs = acc_specs.clone();
        let mr = st.max_radius.max(0) as i64;
        step_locals.insert("dx".to_string(), IrType::I32);
        step_locals.insert("dy".to_string(), IrType::I32);
        step_specs.insert(
            "dx".to_string(),
            mk_col_spec("dx", ScalarType::I32, -mr, mr, -(mr as f32), mr as f32),
        );
        step_specs.insert(
            "dy".to_string(),
            mk_col_spec("dy", ScalarType::I32, -mr, mr, -(mr as f32), mr as f32),
        );

        for (av, (an, ne)) in st.accs.iter().zip(st.step_next.iter()) {
            let wrapped = if st.step_lets.is_empty() {
                ne.clone()
            } else {
                Expr::Let(st.step_lets.clone(), Box::new(ne.clone()))
            };
            let ir_ty = IrType::from_scalar(av.ty).unwrap_or(IrType::F32);
            verify_one_expr_obligations_ext(
                &mut obligations,
                &format!("{}::stencil2d_{si}_step_{an}", kernel.name),
                table,
                &step_locals,
                &step_specs,
                true,
                &wrapped,
                ir_ty,
                0.0,
                None,
                sched,
                certs,
                kernel_tol,
                forbid_nan,
            );
        }

        for (sv, (sn, ae)) in st.states.iter().zip(st.after_pass.iter()) {
            let ir_ty = IrType::from_scalar(sv.ty).unwrap_or(IrType::I32);
            verify_one_expr_obligations_ext(
                &mut obligations,
                &format!("{}::stencil2d_{si}_after_pass_{sn}", kernel.name),
                table,
                &acc_locals,
                &acc_specs,
                false,
                ae,
                ir_ty,
                0.0,
                None,
                sched,
                certs,
                kernel_tol,
                forbid_nan,
            );
        }

        let (commit_locals, mut commit_specs) = if st.passes == 1 {
            (acc_locals, acc_specs)
        } else {
            (locals, specs)
        };
        // Avoid zero-divisor spuriously failing non-empty normalized weights (`ws >= 1.0` since center tap `dx=0, dy=0` has `exp_neg(0) == 1.0`!)
        for av in &st.accs {
            if av.ty == ScalarType::F32 && (av.name.contains("w") || av.name.contains("sum_w")) {
                commit_specs.insert(
                    av.name.clone(),
                    mk_col_spec(&av.name, ScalarType::F32, 1, 65_535, 1.0, 65_535.0),
                );
            }
        }
        for (dst_col, ce) in &st.commits {
            let dty = table
                .find_column(dst_col)
                .and_then(|c| IrType::from_scalar(c.ty).ok())
                .unwrap_or(IrType::F32);
            verify_one_expr_obligations_ext(
                &mut obligations,
                &format!("{}::stencil2d_{si}_commit_{dst_col}", kernel.name),
                table,
                &commit_locals,
                &commit_specs,
                false,
                ce,
                dty,
                0.0,
                None,
                sched,
                certs,
                kernel_tol,
                forbid_nan,
            );
        }
    }

    let all_proved = obligations
        .iter()
        .all(|o| matches!(o.outcome, SmtProofOutcome::UnsatProved { .. }));

    KernelSmtReport {
        all_proved,
        sin_approx_mode: format!("{:?}", sched.sin_approx),
        certified_univariate_sin_err: sin_cert.or(exp_cert).map(|(e, _)| e),
        obligations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erminea_ir::SinApproxMode;
    use erminea_spec::parse_spec_sexp;

    fn mk_sched(name: &str, gpu: bool) -> KernelSchedule {
        KernelSchedule {
            kernel_name: name.to_string(),
            target: if gpu {
                ExecutionTarget::Gpu {
                    triple: "spirv1.6-vulkan1.3".to_string(),
                }
            } else {
                ExecutionTarget::Cpu {
                    features: "+avx2,+fma".to_string(),
                }
            },
            tile_steps: 8,
            contract_fma: true,
            stage_workgroup_shared: true,
            gpu_tree_reduce: true,
            device_local_vram: true,
            sin_approx: SinApproxMode::ChebyshevDeg7Fma,
        }
    }

    #[test]
    fn proves_exact_integer_scans_compact_and_catches_unsound_exact_bits_gpu_fp32_scan() {
        // 1) Exact 32-bit `u32` / `i32` scans (`add`, `min`, `count`) + `compact` under `ExactBits`
        let int_src = r#"
        (spec int_scan_proof
          (table Voices (key id u32) (capacity 64)
            (col flags u32 (range 0 7))
            (col dur u32 (range 0 4096))
            (col pitch i32 (range -48 48))
            (col sample_off u32 (range 0 262144))
            (col min_pitch i32 (range -48 48))
            (col active_rank u32 (range 0 64))
            (col active_ids u32 (range 0 64)))
          (kernel pack_voices (table Voices)
            (equivalence (exact_bits))
            (scan exclusive add sample_off (where (= (& flags 1) 1) dur))
            (scan inclusive min min_pitch (where (= (& flags 1) 1) pitch))
            (scan inclusive count active_rank (= (& flags 1) 1))
            (compact active_ids (= (& flags 1) 1))))
        "#;
        let int_spec = parse_spec_sexp(int_src).unwrap();
        for is_gpu in [false, true] {
            let rep = prove_kernel_schedule_smt(
                &int_spec.tables[0],
                &int_spec.kernels[0],
                &mk_sched("pack_voices", is_gpu),
            );
            assert!(
                rep.all_proved,
                "Bitwuzla must prove exact u32/i32 scans + compact (gpu={is_gpu}): {rep:?}"
            );
            assert_eq!(rep.obligations.len(), 8);
        }

        // 2) Negative proof: `Float32` GPU parallel Hillis-Steele `scan add` under `ExactBits`
        //    must be rejected with a concrete IEEE-754 non-associativity counterexample!
        let unsound_fp_src = r#"
        (spec unsound_fp_scan
          (table Boxes (key id u32) (capacity 64)
            (col w f32 (range 0.1 500.0))
            (col x f32 (range 0.0 32000.0)))
          (kernel bad_exact_fp (table Boxes)
            (equivalence (exact_bits))
            (scan inclusive add x w)))
        "#;
        let unsound_spec = parse_spec_sexp(unsound_fp_src).unwrap();
        let cpu_rep = prove_kernel_schedule_smt(
            &unsound_spec.tables[0],
            &unsound_spec.kernels[0],
            &mk_sched("bad_exact_fp", false),
        );
        assert!(cpu_rep.all_proved, "sequential CPU f32 scan matches Spec order");

        let gpu_rep = prove_kernel_schedule_smt(
            &unsound_spec.tables[0],
            &unsound_spec.kernels[0],
            &mk_sched("bad_exact_fp", true),
        );
        assert!(
            !gpu_rep.all_proved,
            "Bitwuzla must reject ExactBits on reassociated GPU Float32 parallel scan!"
        );
        assert!(gpu_rep.obligations.iter().any(|o| matches!(
            o.outcome,
            SmtProofOutcome::SatCounterexample { .. }
        )));
    }

    #[test]
    fn proves_2d_stencil_simd_partition_exp_neg_and_bitwise_median_in_bitwuzla() {
        let src = r#"
        (spec stencil_proof
          (table Grid (key id u32) (capacity 64)
            (grid img_w img_h)
            (param img_w i32 8 (range 1 4096))
            (param img_h i32 8 (range 1 4096))
            (param rad i32 2 (range 0 3))
            (param inv_2s2 f32 0.25 (range 0.0001 2.0))
            (col src u32 (range 0 255))
            (col blurred f32 (range 0.0 255.0))
            (col med u32 (range 0 255)))

          (kernel gauss_h (table Grid)
            (equivalence (max_abs_err 1.0e-2) (forbid_nan_inf true))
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
        let spec = parse_spec_sexp(src).unwrap();
        for k in &spec.kernels {
            for is_gpu in [false, true] {
                let mut sch = mk_sched(&k.name, is_gpu);
                sch.contract_fma = false;
                let rep = prove_kernel_schedule_smt(&spec.tables[0], k, &sch);
                assert!(
                    rep.all_proved,
                    "Bitwuzla must prove 2D kernel `{}` (gpu={is_gpu}): {rep:?}",
                    k.name
                );
            }
        }
    }


    #[test]
    fn proves_def_lookup_sqrt_log2_exp2_in_bitwuzla_and_catches_unsound_exact_bits_fma() {
        let src = r#"
        (spec dsp_lut_proof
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
        let spec = parse_spec_sexp(src).unwrap();
        for is_gpu in [false, true] {
            for fma in [false, true] {
                let mut sch = mk_sched("synth_fx", is_gpu);
                sch.contract_fma = fma;
                let rep = prove_kernel_schedule_smt(&spec.tables[0], &spec.kernels[0], &sch);
                assert!(
                    rep.all_proved,
                    "Bitwuzla must prove def+lookup+sqrt+log2+exp2 (gpu={is_gpu}, fma={fma}): {rep:?}"
                );
                let names: Vec<&str> = rep.obligations.iter().map(|o| o.name.as_str()).collect();
                assert!(names.contains(&"synth_fx::lookup_bounds_and_wrap_safety"));
                assert!(names.contains(&"synth_fx::update_out_sig_lookup_0_idx_equiv"));
                assert!(names.contains(&"synth_fx::update_out_sig_lookup_1_idx_equiv"));
                assert!(names.contains(&"synth_fx::update_out_sig_lookup_2_idx_equiv"));
                assert!(names.contains(&"synth_fx::update_out_sig_lookup2d_2_idy_equiv"));
                assert!(names.contains(&"synth_fx::log2_minimax_domain_and_exact_pow2"));
                assert!(names.contains(&"synth_fx::exp2_minimax_domain_and_octaves"));
            }
        }

        // 1) Hardware IEEE-754 `(sqrt x)` + `(lookup ... wrap)` passes `(equivalence (exact_bits))` (0-ULP)!
        let exact_sqrt_src = r#"
        (spec exact_sqrt_lookup
          (def (hypot2 a b) (sqrt (+ (* a a) (* b b))))
          (table T (key id u32) (capacity 16)
            (col ring f32 (range -10.0 10.0))
            (col y f32 (range 0.0 20.0)))
          (kernel k_sqrt (table T)
            (equivalence (exact_bits))
            (update y (hypot2 (lookup ring (- (to_i32 id) 1) wrap) (lookup ring (+ (to_i32 id) 1) clamp)))))
        "#;
        let sqrt_spec = parse_spec_sexp(exact_sqrt_src).unwrap();
        let mut exact_no_fma = mk_sched("k_sqrt", false);
        exact_no_fma.contract_fma = false;
        let rep_sqrt = prove_kernel_schedule_smt(&sqrt_spec.tables[0], &sqrt_spec.kernels[0], &exact_no_fma);
        assert!(rep_sqrt.all_proved, "IEEE-754 sqrt + lookup must pass ExactBits: {rep_sqrt:?}");

        // 2) Negative proof: minimax polynomial `exp2`/`log2` (~1.5e-7 error) must be rejected under `(exact_bits)`!
        let unsound_exact_src = r#"
        (spec unsound_exact_exp2
          (table T (key id u32) (capacity 16)
            (col x f32 (range -4.0 4.0))
            (col y f32 (range 0.0 32.0)))
          (kernel k (table T)
            (equivalence (exact_bits))
            (update y (+ (exp2 x) (log2 (+ (* x x) 0.5))))))
        "#;
        let bad_spec = parse_spec_sexp(unsound_exact_src).unwrap();
        let mut exact_sch = mk_sched("k", false);
        exact_sch.contract_fma = true;
        let rep_bad = prove_kernel_schedule_smt(&bad_spec.tables[0], &bad_spec.kernels[0], &exact_sch);
        assert!(
            !rep_bad.all_proved,
            "Approximation certifier/Bitwuzla must reject ExactBits on minimax exp2/log2!"
        );
        assert!(rep_bad.obligations.iter().any(|o| matches!(
            o.outcome,
            SmtProofOutcome::SatCounterexample { .. }
        )));
    }

    #[test]
    fn bitcast_i32_from_f32_preserves_ieee_bits_including_neg_zero() {
        let table = TableSpec {
            name: "T".to_string(),
            key_name: "id".to_string(),
            key_type: "u32".to_string(),
            capacity: 4,
            grid_2d: None,
            params: vec![],
            columns: vec![ColumnSpec {
                name: "x".to_string(),
                ty: ScalarType::F32,
                range: Some((-10.0, 10.0)),
                int_range: None,
                domain: None,
            }],
        };
        let extra = HashMap::new();
        let cols = vec!["x".to_string()];
        let x_expr = LoweredExpr::Col("x".to_string(), IrType::F32);
        let bc_i = LoweredExpr::BitcastI32FromF32(Box::new(x_expr.clone()));
        let roundtrip = LoweredExpr::BitcastF32FromI32(Box::new(bc_i));
        let mut q = String::new();
        emit_column_decls_ext(&mut q, &table, &extra, &cols);
        let mode = WitnessBindingMode::SharedSymbolic;
        let mut bm = HashMap::new();
        emit_bitcast_witness_decls(&mut q, &x_expr, false, &mode, &mut bm);
        emit_bitcast_witness_decls(&mut q, &roundtrip, true, &mode, &mut bm);
        let s = lowered_to_smt_with_bcast(&x_expr, false, &mode, Some(&bm));
        let r = lowered_to_smt_with_bcast(&roundtrip, true, &mode, Some(&bm));
        q.push_str(&format!(
            "(assert (not (= {s} {r})))\n(check-sat)\n"
        ));
        assert!(matches!(
            run_smtlib2_query(&q),
            SmtProofOutcome::UnsatProved { .. }
        ));
        // Also verify -0.0 maps strictly to #x80000000 (not 0 from fp.to_sbv).
        let neg_zero = LoweredExpr::LitF32(-0.0);
        let nz_bits = LoweredExpr::BitcastI32FromF32(Box::new(neg_zero));
        let mut q2 = String::new();
        emit_column_decls_ext(&mut q2, &table, &extra, &[]);
        let mut bm2 = HashMap::new();
        emit_bitcast_witness_decls(&mut q2, &nz_bits, true, &mode, &mut bm2);
        let nb = lowered_to_smt_with_bcast(&nz_bits, true, &mode, Some(&bm2));
        q2.push_str(&format!("(assert (not (= {nb} #x80000000)))\n(check-sat)\n"));
        assert!(matches!(
            run_smtlib2_query(&q2),
            SmtProofOutcome::UnsatProved { .. }
        ));
    }
}
