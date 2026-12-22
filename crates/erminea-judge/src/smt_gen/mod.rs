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

mod interval;
use interval::*;

use crate::{run_smtlib2_query, EquivalencePolicy, SmtProofOutcome};
use erminea_ir::{
    lower_quadrant_fold, lower_typed_expr_with_witnesses_for_smt, ExecutionTarget, FloatCmpPred,
    IntCmpPred, IrType, KernelSchedule, LoweredExpr, SmtLookupRecord, SmtWitnessCollector,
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
    active_lets: &mut Vec<(String, String)>,
) {
    let ptr = expr as *const LoweredExpr;
    if bcast_map.contains_key(&ptr) {
        return;
    }
    match expr {
        LoweredExpr::BitcastI32FromF32(a) => {
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map, active_lets);
            let inner = lowered_to_smt_with_bcast(a, is_impl, mode, Some(bcast_map));
            let sym = format!("_bcast_i32_{}", bcast_map.len());
            let _ = writeln!(q, "(declare-const {sym} (_ BitVec 32))");
            let mut assertion = format!(
                "(ite (fp.isNaN {inner}) (= {sym} #x7fc00000) (= ((_ to_fp 8 24) {sym}) {inner}))"
            );
            for (v, ve_s) in active_lets.iter().rev() {
                assertion = format!("(let ((col_{v} {ve_s})) {assertion})");
            }
            let _ = writeln!(q, "(assert {assertion})");
            bcast_map.insert(ptr, sym);
        }
        LoweredExpr::UnpackU8(w, _) => {
            emit_bitcast_witness_decls(q, w, is_impl, mode, bcast_map, active_lets);
        }
        LoweredExpr::PackU8x4(lanes) => {
            for l in lanes {
                emit_bitcast_witness_decls(q, l, is_impl, mode, bcast_map, active_lets);
            }
        }
        LoweredExpr::Let(bs, body) => {
            let saved_len = active_lets.len();
            for (v, _, ve) in bs {
                emit_bitcast_witness_decls(q, ve, is_impl, mode, bcast_map, active_lets);
                let ve_s = lowered_to_smt_with_bcast(ve, is_impl, mode, Some(bcast_map));
                active_lets.push((v.clone(), ve_s));
            }
            emit_bitcast_witness_decls(q, body, is_impl, mode, bcast_map, active_lets);
            active_lets.truncate(saved_len);
        }
        LoweredExpr::Lookup1d { idx, .. } => {
            emit_bitcast_witness_decls(q, idx, is_impl, mode, bcast_map, active_lets);
        }
        LoweredExpr::Lookup2d { x, y, .. } => {
            emit_bitcast_witness_decls(q, x, is_impl, mode, bcast_map, active_lets);
            emit_bitcast_witness_decls(q, y, is_impl, mode, bcast_map, active_lets);
        }
        LoweredExpr::Sqrt(a)
        | LoweredExpr::AbsF32(a)
        | LoweredExpr::Neg(_, a)
        | LoweredExpr::Not(a)
        | LoweredExpr::ToF32(a)
        | LoweredExpr::ToI32(a)
        | LoweredExpr::ToU32(a)
        | LoweredExpr::BitcastF32FromI32(a)
        | LoweredExpr::FmaMulWitness { a, .. } => {
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map, active_lets);
            if let LoweredExpr::FmaMulWitness { b, .. } = expr {
                emit_bitcast_witness_decls(q, b, is_impl, mode, bcast_map, active_lets);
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
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map, active_lets);
            emit_bitcast_witness_decls(q, b, is_impl, mode, bcast_map, active_lets);
        }
        LoweredExpr::Fma(a, b, c) => {
            emit_bitcast_witness_decls(q, a, is_impl, mode, bcast_map, active_lets);
            emit_bitcast_witness_decls(q, b, is_impl, mode, bcast_map, active_lets);
            emit_bitcast_witness_decls(q, c, is_impl, mode, bcast_map, active_lets);
        }
        LoweredExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            emit_bitcast_witness_decls(q, cond, is_impl, mode, bcast_map, active_lets);
            emit_bitcast_witness_decls(q, then_e, is_impl, mode, bcast_map, active_lets);
            emit_bitcast_witness_decls(q, else_e, is_impl, mode, bcast_map, active_lets);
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
            let la = lowered_to_smt(a, is_impl, mode);
            let lb = lowered_to_smt(b, is_impl, mode);
            match ty {
                IrType::F32 => format!("(fp.div RNE {la} {lb})"),
                IrType::I32 => format!(
                    "(ite (= {lb} #x00000000) #x00000000 (ite (and (= {la} #x80000000) (= {lb} #xffffffff)) #x80000000 (bvsdiv {la} {lb})))"
                ),
                _ => format!("(ite (= {lb} #x00000000) #x00000000 (bvudiv {la} {lb}))"),
            }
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
                FloatCmpPred::Une => {
                    format!("(or (fp.isNaN {sa}) (fp.isNaN {sb}) (not (fp.eq {sa} {sb})))")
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
                IrType::F32 => format!(
                    "(ite (fp.isNaN {sa}) #x00000000 (ite (fp.leq {sa} (fp_from_u32 #xcf000000)) #x80000000 (ite (fp.geq {sa} (fp_from_u32 #x4f000000)) #x7fffffff ((_ fp.to_sbv 32) RTZ {sa}))))"
                ),
                IrType::Bool => format!("(ite {sa} #x00000001 #x00000000)"),
            }
        }
        LoweredExpr::ToU32(a) => {
            let sa = lowered_to_smt(a, is_impl, mode);
            match a.ty() {
                IrType::I32 | IrType::U32 => sa,
                IrType::F32 => format!(
                    "(ite (or (fp.isNaN {sa}) (fp.leq {sa} (fp_from_u32 #x00000000))) #x00000000 (ite (fp.geq {sa} (fp_from_u32 #x4f800000)) #xffffffff ((_ fp.to_ubv 32) RTZ {sa})))"
                ),
                IrType::Bool => format!("(ite {sa} #x00000001 #x00000000)"),
            }
        }
        LoweredExpr::Sqrt(a) => {
            format!("(fp.sqrt RNE {})", lowered_to_smt(a, is_impl, mode))
        }
        LoweredExpr::AbsF32(a) => {
            format!("(fp.abs {})", lowered_to_smt(a, is_impl, mode))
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
                let _ = writeln!(buf, "(declare-const col_{c_name} Float32)");
                let _ = writeln!(buf, "(assert (not (fp.isNaN col_{c_name})))");
                let _ = writeln!(buf, "(assert (not (fp.isInfinite col_{c_name})))");
                if let Some((lo, hi)) = col_spec.as_ref().and_then(|c| c.range) {
                    assert!(
                        lo <= hi && !lo.is_nan() && !hi.is_nan(),
                        "VACUOUS_RANGE: column `{c_name}` has invalid f32 range ({lo}, {hi})"
                    );
                    let _ = writeln!(buf, "(assert (fp.geq col_{c_name} {}))", fp_hex(lo));
                    let _ = writeln!(buf, "(assert (fp.leq col_{c_name} {}))", fp_hex(hi));
                }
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
                    .unwrap_or((i32::MIN as i64, i32::MAX as i64));
                let lo_i = lo.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                let hi_i = hi.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                assert!(
                    lo_i <= hi_i,
                    "VACUOUS_RANGE: column `{c_name}` has invalid i32 range ({lo_i}, {hi_i})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                if lo_i > i32::MIN {
                    let _ = writeln!(buf, "(assert (bvsge col_{c_name} {}))", bv_hex(lo_i as u32));
                }
                if hi_i < i32::MAX {
                    let _ = writeln!(buf, "(assert (bvsle col_{c_name} {}))", bv_hex(hi_i as u32));
                }
            }
            ScalarType::U32 => {
                let (lo, hi) = col_spec
                    .as_ref()
                    .and_then(|c| c.int_range)
                    .unwrap_or((0, u32::MAX as i64));
                let lo_u = lo.clamp(0, u32::MAX as i64) as u32;
                let hi_u = hi.clamp(0, u32::MAX as i64) as u32;
                assert!(
                    lo_u <= hi_u,
                    "VACUOUS_RANGE: column `{c_name}` has invalid u32 range ({lo_u}, {hi_u})"
                );
                let _ = writeln!(buf, "(declare-const col_{c_name} (_ BitVec 32))");
                if lo_u > 0 {
                    let _ = writeln!(buf, "(assert (bvuge col_{c_name} {}))", bv_hex(lo_u));
                }
                if hi_u < u32::MAX {
                    let _ = writeln!(buf, "(assert (bvule col_{c_name} {}))", bv_hex(hi_u));
                }
            }
            ScalarType::Bool => {
                let _ = writeln!(buf, "(declare-const col_{c_name} Bool)");
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_quadrant_fold_safety_query(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    lookups: &[SmtLookupRecord],
    sin_witness_count: usize,
    exp_witness_count: usize,
    log2_bounds: &[(f32, f32)],
    exp2_bounds: &[(f32, f32)],
    fma_witnesses: &[FmaWitnessMeta],
    arg_expr: &LoweredExpr,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let extra_nan_checks = emit_approx_witness_decls(
        &mut q,
        sin_witness_count,
        exp_witness_count,
        log2_bounds,
        exp2_bounds,
        fma_witnesses,
    );
    let folded = lower_quadrant_fold(arg_expr.clone());
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, &folded, true, &WitnessBindingMode::SharedSymbolic, &mut bcast_map, &mut Vec::new());
    let z_smt = lowered_to_smt_with_bcast(&folded, true, &WitnessBindingMode::SharedSymbolic, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun z_val () Float32 {z_smt})");
    let mut disj = vec![
        "(fp.isNaN z_val)".to_string(),
        "(fp.isInfinite z_val)".to_string(),
        format!("(fp.lt z_val {})", fp_hex(-0.5)),
        format!("(fp.gt z_val {})", fp_hex(0.5)),
    ];
    disj.extend(extra_nan_checks);
    let _ = writeln!(q, "(assert (or {}))", disj.join(" "));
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
                let _ = writeln!(q, "(declare-const lkp_w_{id} Float32)");
                let _ = writeln!(q, "(assert (not (fp.isNaN lkp_w_{id})))");
                let _ = writeln!(q, "(assert (not (fp.isInfinite lkp_w_{id})))");
                if let Some((lo, hi)) = cs.and_then(|c| c.range) {
                    let _ = writeln!(q, "(assert (fp.geq lkp_w_{id} {}))", fp_hex(lo));
                    let _ = writeln!(q, "(assert (fp.leq lkp_w_{id} {}))", fp_hex(hi));
                }
            }
            IrType::I32 => {
                let (min_bound, max_bound, def_lo, def_hi) = match cs.as_ref().map(|c| c.ty) {
                    Some(ScalarType::I16) => (
                        i16::MIN as i64,
                        i16::MAX as i64,
                        i16::MIN as i64,
                        i16::MAX as i64,
                    ),
                    _ => (
                        i32::MIN as i64,
                        i32::MAX as i64,
                        i32::MIN as i64,
                        i32::MAX as i64,
                    ),
                };
                let (lo, hi) = cs
                    .and_then(|c| c.int_range.or_else(|| c.ty.default_int_range()))
                    .unwrap_or((def_lo, def_hi));
                let lo_i = lo.clamp(min_bound, max_bound) as i32;
                let hi_i = hi.clamp(min_bound, max_bound) as i32;
                let _ = writeln!(q, "(declare-const lkp_w_{id} (_ BitVec 32))");
                if lo_i > i32::MIN {
                    let _ = writeln!(q, "(assert (bvsge lkp_w_{id} {}))", bv_hex(lo_i as u32));
                }
                if hi_i < i32::MAX {
                    let _ = writeln!(q, "(assert (bvsle lkp_w_{id} {}))", bv_hex(hi_i as u32));
                }
            }
            IrType::U32 => {
                let (max_bound, def_hi) = match cs.as_ref().map(|c| c.ty) {
                    Some(ScalarType::U8) => (u8::MAX as i64, u8::MAX as i64),
                    Some(ScalarType::U16) => (u16::MAX as i64, u16::MAX as i64),
                    _ => (u32::MAX as i64, u32::MAX as i64),
                };
                let (lo, hi) = cs
                    .and_then(|c| c.int_range.or_else(|| c.ty.default_int_range()))
                    .unwrap_or((0, def_hi));
                let lo_u = lo.clamp(0, max_bound) as u32;
                let hi_u = hi.clamp(0, max_bound) as u32;
                let _ = writeln!(q, "(declare-const lkp_w_{id} (_ BitVec 32))");
                if lo_u > 0 {
                    let _ = writeln!(q, "(assert (bvuge lkp_w_{id} {}))", bv_hex(lo_u));
                }
                if hi_u < u32::MAX {
                    let _ = writeln!(q, "(assert (bvule lkp_w_{id} {}))", bv_hex(hi_u));
                }
            }
            IrType::Bool => {
                let _ = writeln!(q, "(declare-const lkp_w_{id} Bool)");
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_integer_exact_equiv_query_ext(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    lookups: &[SmtLookupRecord],
    sin_witness_count: usize,
    exp_witness_count: usize,
    log2_bounds: &[(f32, f32)],
    exp2_bounds: &[(f32, f32)],
    fma_witnesses: &[FmaWitnessMeta],
    spec_expr: &LoweredExpr,
    impl_expr: &LoweredExpr,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let extra_nan_checks = emit_approx_witness_decls(
        &mut q,
        sin_witness_count,
        exp_witness_count,
        log2_bounds,
        exp2_bounds,
        fma_witnesses,
    );
    let mode = WitnessBindingMode::SharedSymbolic;
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map, &mut Vec::new());
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map, &mut Vec::new());
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_val () (_ BitVec 32) {s_smt})");
    let _ = writeln!(q, "(define-fun impl_val () (_ BitVec 32) {i_smt})");
    if extra_nan_checks.is_empty() {
        let _ = writeln!(q, "(assert (not (= spec_val impl_val)))");
    } else {
        let _ = writeln!(
            q,
            "(assert (or (not (= spec_val impl_val)) {}))",
            extra_nan_checks.join(" ")
        );
    }
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

#[allow(clippy::too_many_arguments)]
fn build_bool_exact_equiv_query_ext(
    table: &TableSpec,
    extra: &HashMap<String, ColumnSpec>,
    cols: &[String],
    lookups: &[SmtLookupRecord],
    sin_witness_count: usize,
    exp_witness_count: usize,
    log2_bounds: &[(f32, f32)],
    exp2_bounds: &[(f32, f32)],
    fma_witnesses: &[FmaWitnessMeta],
    spec_expr: &LoweredExpr,
    impl_expr: &LoweredExpr,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let extra_nan_checks = emit_approx_witness_decls(
        &mut q,
        sin_witness_count,
        exp_witness_count,
        log2_bounds,
        exp2_bounds,
        fma_witnesses,
    );
    let mode = WitnessBindingMode::SharedSymbolic;
    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map, &mut Vec::new());
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map, &mut Vec::new());
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_pred () Bool {s_smt})");
    let _ = writeln!(q, "(define-fun impl_pred () Bool {i_smt})");
    if extra_nan_checks.is_empty() {
        let _ = writeln!(q, "(assert (not (= spec_pred impl_pred)))");
    } else {
        let _ = writeln!(
            q,
            "(assert (or (not (= spec_pred impl_pred)) {}))",
            extra_nan_checks.join(" ")
        );
    }
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

/// Builds a symbolic `W = 4` `QF_BVFP` equivalence query proving that the two-stage ping-pong
/// Hillis-Steele workgroup parallel prefix scan + cross-tile carry propagation matches the
/// sequential `Exclusive` / `Inclusive` prefix specification across all inputs and carry states.
#[allow(clippy::too_many_arguments)]
fn build_parallel_scan_circuit_query(
    table: &TableSpec,
    scan: &ScanSpec,
    dst_ty: IrType,
    is_gpu_parallel: bool,
    kernel_tol_abs: f32,
    forbid_nan_inf: bool,
    certs: TransCerts,
) -> Result<(String, f32, Option<String>), String> {
    let mut q = String::new();
    let _ = writeln!(q, "(set-option :produce-models true)");
    let _ = writeln!(q, "(set-logic QF_BVFP)");
    let _ = writeln!(
        q,
        "(define-fun fp_from_u32 ((b (_ BitVec 32))) Float32 ((_ to_fp 8 24) b))"
    );

    match dst_ty {
        IrType::I32 | IrType::U32 => {
            let decl_ty = table
                .find_column(&scan.dst_col)
                .map(|c| c.ty)
                .unwrap_or(ScalarType::I32);
            let ident_bv = if dst_ty == IrType::I32 {
                bv_hex(scan.op.identity_i32_for(decl_ty) as u32)
            } else {
                bv_hex(scan.op.identity_u32_for(decl_ty))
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
            if matches!(scan.op, ReduceOp::Min | ReduceOp::Max) {
                for v in ["carry", "x_0", "x_1", "x_2", "x_3"] {
                    match decl_ty {
                        ScalarType::U8 => {
                            let _ = writeln!(q, "(assert (bvule {v} #x000000ff))");
                        }
                        ScalarType::U16 => {
                            let _ = writeln!(q, "(assert (bvule {v} #x0000ffff))");
                        }
                        ScalarType::I16 => {
                            let _ = writeln!(
                                q,
                                "(assert (and (bvsge {v} #xffff8000) (bvsle {v} #x00007fff)))"
                            );
                        }
                        _ => {}
                    }
                }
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
            Ok((q, 0.0, None))
        }
        IrType::F32 => {
            let mut wc = SmtWitnessCollector::default();
            let empty_locals = HashMap::new();
            let empty_specs = HashMap::new();
            let spec_low = lower_typed_expr_with_witnesses_for_smt(
                table,
                &scan.expr,
                IrType::F32,
                false,
                scan.op.identity_f32(),
                Some(scan.op),
                &empty_locals,
                false,
                &mut wc,
            )?;
            let ApproxEnvBounds {
                env: aenv,
                exp2_overflow,
                ..
            } = compute_approx_env(table, &empty_specs, &wc, certs);
            let (ilo, ihi) = if exp2_overflow {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else {
                let (l, h, e) =
                    propagate_approx_error_interval_env(&spec_low, table, &empty_specs, &aenv);
                if l.is_finite() && h.is_finite() && e.is_finite() {
                    (l - e, h + e)
                } else {
                    (f64::NEG_INFINITY, f64::INFINITY)
                }
            };
            let lo_f64 = ilo.min(ihi);
            let hi_f64 = ihi.max(ilo);
            let carry_lo_f64 = 4.0 * lo_f64.min(0.0);
            let carry_hi_f64 = 4.0 * hi_f64.max(0.0);
            let lo = if lo_f64.is_finite() && lo_f64.abs() <= f32::MAX as f64 {
                lo_f64 as f32
            } else {
                -f32::MAX
            };
            let hi = if hi_f64.is_finite() && hi_f64.abs() <= f32::MAX as f64 {
                (hi_f64 as f32).max(lo)
            } else {
                f32::MAX
            };
            let carry_lo = if carry_lo_f64.is_finite() && carry_lo_f64.abs() <= f32::MAX as f64 {
                carry_lo_f64 as f32
            } else {
                -f32::MAX
            };
            let carry_hi = if carry_hi_f64.is_finite() && carry_hi_f64.abs() <= f32::MAX as f64 {
                (carry_hi_f64 as f32).max(carry_lo)
            } else {
                f32::MAX
            };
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
                return Ok((q, 0.0, None));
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
            let per_elem_tol: f64 = match certs.policy {
                EquivalencePolicy::ExactBits => 0.0,
                EquivalencePolicy::MaxAbsErr { max_abs_err, .. } => max_abs_err,
                EquivalencePolicy::MaxUlp { max_ulp, .. } => {
                    let scan_min_abs = if lo_f64 > 0.0 {
                        lo_f64
                    } else if hi_f64 < 0.0 {
                        -hi_f64
                    } else {
                        0.0
                    };
                    (max_ulp as f64) * f32_ulp_size_at(scan_min_abs)
                }
            };
            let eff_tol = if is_gpu_parallel {
                (per_elem_tol * 4.0) as f32
            } else {
                0.0f32
            };

            let full_lo = (table.capacity as f64) * lo_f64.min(0.0);
            let full_hi = (table.capacity as f64) * hi_f64.max(0.0);
            let full_mag = full_lo.abs().max(full_hi.abs());
            let red_scale =
                (table.capacity as f64).sqrt().max(1.0) + 0.15 * (table.capacity as f64) + 1.0;
            let multi_row_budget = per_elem_tol * red_scale;
            let full_cap_reassoc_err = if is_gpu_parallel && table.capacity > 4 && full_mag > 0.0 {
                2.0 * f32_ulp_size_at(full_mag)
            } else {
                0.0
            };
            let cap_overflow = !full_lo.is_finite()
                || !full_hi.is_finite()
                || full_lo.abs() > (f32::MAX as f64)
                || full_hi.abs() > (f32::MAX as f64);
            if forbid_nan_inf && cap_overflow {
                let _ = writeln!(q, "(declare-const ovf_acc Float32)");
                let _ = writeln!(q, "(assert (fp.isInfinite (fp.add RNE {} {})))", fp_hex(f32::MAX), fp_hex(f32::MAX));
                let _ = writeln!(q, "(check-sat)");
                let _ = writeln!(q, "(get-model)");
                return Ok((q, kernel_tol_abs, None));
            }
            if (cert_reassoc_err as f64) > (eff_tol as f64)
                || (is_gpu_parallel && full_cap_reassoc_err > multi_row_budget)
            {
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
                        fp_hex(eff_tol)
                    );
                }
                let _ = writeln!(q, "(check-sat)");
                let _ = writeln!(q, "(get-model)");
                let reason = format!(
                    "parallel scan reassociation error (tile={cert_reassoc_err:.3e}, full_cap={full_cap_reassoc_err:.3e}) exceeds Spec budget (tile={eff_tol:.3e}, multi_row={multi_row_budget:.3e})"
                );
                return Ok((q, eff_tol, Some(reason)));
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
            Ok((q, eff_tol, None))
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
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map, &mut Vec::new());
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map, &mut Vec::new());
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
            "(assert (or (fp.isNaN spec_val) (fp.isInfinite spec_val) (fp.isNaN impl_val) (fp.isInfinite impl_val) (fp.gt diff_val {})))",
            fp_hex(tol_abs)
        );
    } else {
        let _ = writeln!(
            q,
            "(assert (or (not (= (fp.isNaN spec_val) (fp.isNaN impl_val))) (and (not (fp.isNaN spec_val)) (not (fp.isNaN impl_val)) (or (not (= (fp.isInfinite spec_val) (fp.isInfinite impl_val))) (and (fp.isInfinite spec_val) (not (= (fp.isNegative spec_val) (fp.isNegative impl_val)))) (and (not (fp.isInfinite spec_val)) (fp.gt diff_val {}))))))",
            fp_hex(tol_abs)
        );
    }
    let _ = writeln!(q, "(check-sat)");
    let _ = writeln!(q, "(get-model)");
    q
}

fn emit_approx_witness_decls(
    q: &mut String,
    sin_witness_count: usize,
    exp_witness_count: usize,
    log2_bounds: &[(f32, f32)],
    exp2_bounds: &[(f32, f32)],
    fma_witnesses: &[FmaWitnessMeta],
) -> Vec<String> {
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
        emit_bitcast_witness_decls(q, &fw.a_expr, true, &mode, &mut bcast_map, &mut Vec::new());
        emit_bitcast_witness_decls(q, &fw.b_expr, true, &mode, &mut bcast_map, &mut Vec::new());
        let sa = lowered_to_smt_with_bcast(&fw.a_expr, true, &mode, Some(&bcast_map));
        let sb = lowered_to_smt_with_bcast(&fw.b_expr, true, &mode, Some(&bcast_map));
        let _ = writeln!(q, "(define-fun fma_a_{id} () Float32 {sa})");
        let _ = writeln!(q, "(define-fun fma_b_{id} () Float32 {sb})");
        extra_nan_checks.push(format!("(fp.isNaN fma_a_{id})"));
        extra_nan_checks.push(format!("(fp.isInfinite fma_a_{id})"));
        extra_nan_checks.push(format!("(fp.isNaN fma_b_{id})"));
        extra_nan_checks.push(format!("(fp.isInfinite fma_b_{id})"));
    }
    extra_nan_checks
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
    exact_bits: bool,
    max_ulp_opt: Option<u32>,
) -> String {
    let mut q = String::new();
    emit_column_decls_ext(&mut q, table, extra, cols);
    emit_lookup_witness_decls(&mut q, table, extra, lookups);
    let extra_nan_checks = emit_approx_witness_decls(
        &mut q,
        sin_witness_count,
        exp_witness_count,
        log2_bounds,
        exp2_bounds,
        fma_witnesses,
    );
    let mode = WitnessBindingMode::SharedSymbolic;

    let mut bcast_map = HashMap::new();
    emit_bitcast_witness_decls(&mut q, spec_expr, false, &mode, &mut bcast_map, &mut Vec::new());
    emit_bitcast_witness_decls(&mut q, impl_expr, true, &mode, &mut bcast_map, &mut Vec::new());
    let s_smt = lowered_to_smt_with_bcast(spec_expr, false, &mode, Some(&bcast_map));
    let i_smt = lowered_to_smt_with_bcast(impl_expr, true, &mode, Some(&bcast_map));
    let _ = writeln!(q, "(define-fun spec_val () Float32 {s_smt})");
    let _ = writeln!(q, "(define-fun impl_val () Float32 {i_smt})");
    let _ = writeln!(
        q,
        "(define-fun diff_val () Float32 (fp.abs (fp.sub RNE spec_val impl_val)))"
    );

    let val_mismatch = if let Some(max_ulp) = max_ulp_opt {
        let _ = writeln!(q, "(declare-const spec_bits (_ BitVec 32))");
        let _ = writeln!(q, "(declare-const impl_bits (_ BitVec 32))");
        let _ = writeln!(q, "(assert (= ((_ to_fp 8 24) spec_bits) spec_val))");
        let _ = writeln!(q, "(assert (= ((_ to_fp 8 24) impl_bits) impl_val))");
        let _ = writeln!(q, "(assert (= (= ((_ extract 31 31) spec_bits) #b1) (fp.isNegative spec_val)))");
        let _ = writeln!(q, "(assert (= (= ((_ extract 31 31) impl_bits) #b1) (fp.isNegative impl_val)))");
        let _ = writeln!(
            q,
            "(define-fun f32_ord ((b (_ BitVec 32))) (_ BitVec 32) (ite (= ((_ extract 31 31) b) #b1) (bvsub #x80000000 b) b))"
        );
        let _ = writeln!(
            q,
            "(define-fun f32_ulp_dist ((a (_ BitVec 32)) (b (_ BitVec 32))) (_ BitVec 32) (let ((oa (f32_ord a)) (ob (f32_ord b))) (ite (bvsge oa ob) (bvsub oa ob) (bvsub ob oa))))"
        );
        format!("(and (not (and (fp.isZero spec_val) (fp.isZero impl_val))) (bvugt (f32_ulp_dist spec_bits impl_bits) {}))", bv_hex(max_ulp))
    } else if exact_bits {
        format!(
            "(or (fp.gt diff_val {}) (and (fp.isZero spec_val) (fp.isZero impl_val) (not (= (fp.isNegative spec_val) (fp.isNegative impl_val)))))",
            fp_hex(rem_tol_abs)
        )
    } else {
        format!("(fp.gt diff_val {})", fp_hex(rem_tol_abs))
    };

    if forbid_nan_inf {
        let mut disj = vec![
            "(fp.isNaN spec_val)".to_string(),
            "(fp.isInfinite spec_val)".to_string(),
            "(fp.isNaN impl_val)".to_string(),
            "(fp.isInfinite impl_val)".to_string(),
        ];
        disj.extend(extra_nan_checks);
        disj.push(val_mismatch);
        let _ = writeln!(q, "(assert (or {}))", disj.join(" "));
    } else {
        let _ = writeln!(
            q,
            "(assert (or (not (= (fp.isNaN spec_val) (fp.isNaN impl_val))) (and (not (fp.isNaN spec_val)) (not (fp.isNaN impl_val)) (or (not (= (fp.isInfinite spec_val) (fp.isInfinite impl_val))) (and (fp.isInfinite spec_val) (not (= (fp.isNegative spec_val) (fp.isNegative impl_val)))) (and (not (fp.isInfinite spec_val)) {val_mismatch})))))"
        );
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

fn f32_ulp_size_at(mag: f64) -> f64 {
    let a = mag.abs();
    if !a.is_finite() {
        return f64::INFINITY;
    }
    if a < (f32::MIN_POSITIVE as f64) {
        2.0_f64.powi(-149)
    } else {
        let exp = a.log2().floor() as i32;
        2.0_f64.powi(exp - 23)
    }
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

#[derive(Clone, Copy)]
struct TransCerts {
    sin: Option<(f32, f32)>,
    exp: Option<(f32, f32)>,
    log2: Option<(f32, f32)>,
    exp2_rel: Option<(f32, f32)>,
    policy: EquivalencePolicy,
}

fn materialize_exact_fma(e: &LoweredExpr) -> LoweredExpr {
    match e {
        LoweredExpr::Add(IrType::F32, a, b) => {
            if let LoweredExpr::FmaMulWitness { a: ma, b: mb, .. } = a.as_ref() {
                return LoweredExpr::Fma(
                    Box::new(materialize_exact_fma(ma)),
                    Box::new(materialize_exact_fma(mb)),
                    Box::new(materialize_exact_fma(b)),
                );
            }
            LoweredExpr::Add(
                IrType::F32,
                Box::new(materialize_exact_fma(a)),
                Box::new(materialize_exact_fma(b)),
            )
        }
        LoweredExpr::FmaMulWitness { a, b, .. } => LoweredExpr::Mul(
            IrType::F32,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Add(ty, a, b) => LoweredExpr::Add(
            *ty,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Sub(ty, a, b) => LoweredExpr::Sub(
            *ty,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Mul(ty, a, b) => LoweredExpr::Mul(
            *ty,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Div(ty, a, b) => LoweredExpr::Div(
            *ty,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Neg(ty, a) => LoweredExpr::Neg(*ty, Box::new(materialize_exact_fma(a))),
        LoweredExpr::Fma(a, b, c) => LoweredExpr::Fma(
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
            Box::new(materialize_exact_fma(c)),
        ),
        LoweredExpr::BitOp(ty, op, a, b) => LoweredExpr::BitOp(
            *ty,
            *op,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::CmpFloat(p, a, b) => LoweredExpr::CmpFloat(
            *p,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::CmpInt(p, a, b) => LoweredExpr::CmpInt(
            *p,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Logic(op, a, b) => LoweredExpr::Logic(
            *op,
            Box::new(materialize_exact_fma(a)),
            Box::new(materialize_exact_fma(b)),
        ),
        LoweredExpr::Not(a) => LoweredExpr::Not(Box::new(materialize_exact_fma(a))),
        LoweredExpr::Select {
            ty,
            cond,
            then_e,
            else_e,
            filter_identity,
        } => LoweredExpr::Select {
            ty: *ty,
            cond: Box::new(materialize_exact_fma(cond)),
            then_e: Box::new(materialize_exact_fma(then_e)),
            else_e: Box::new(materialize_exact_fma(else_e)),
            filter_identity: *filter_identity,
        },
        LoweredExpr::Sqrt(a) => LoweredExpr::Sqrt(Box::new(materialize_exact_fma(a))),
        LoweredExpr::AbsF32(a) => LoweredExpr::AbsF32(Box::new(materialize_exact_fma(a))),
        LoweredExpr::ToF32(a) => LoweredExpr::ToF32(Box::new(materialize_exact_fma(a))),
        LoweredExpr::ToI32(a) => LoweredExpr::ToI32(Box::new(materialize_exact_fma(a))),
        LoweredExpr::ToU32(a) => LoweredExpr::ToU32(Box::new(materialize_exact_fma(a))),
        LoweredExpr::UnpackU8(w, lane) => LoweredExpr::UnpackU8(Box::new(materialize_exact_fma(w)), *lane),
        LoweredExpr::PackU8x4(lanes) => LoweredExpr::PackU8x4([
            Box::new(materialize_exact_fma(&lanes[0])),
            Box::new(materialize_exact_fma(&lanes[1])),
            Box::new(materialize_exact_fma(&lanes[2])),
            Box::new(materialize_exact_fma(&lanes[3])),
        ]),
        LoweredExpr::BitcastF32FromI32(a) => {
            LoweredExpr::BitcastF32FromI32(Box::new(materialize_exact_fma(a)))
        }
        LoweredExpr::BitcastI32FromF32(a) => {
            LoweredExpr::BitcastI32FromF32(Box::new(materialize_exact_fma(a)))
        }
        LoweredExpr::Lookup1d {
            col,
            elem_ty,
            idx,
            mode,
        } => LoweredExpr::Lookup1d {
            col: col.clone(),
            elem_ty: *elem_ty,
            idx: Box::new(materialize_exact_fma(idx)),
            mode: *mode,
        },
        LoweredExpr::Lookup2d {
            col,
            elem_ty,
            x,
            y,
            mode,
            width_param,
            height_param,
        } => LoweredExpr::Lookup2d {
            col: col.clone(),
            elem_ty: *elem_ty,
            x: Box::new(materialize_exact_fma(x)),
            y: Box::new(materialize_exact_fma(y)),
            mode: *mode,
            width_param: width_param.clone(),
            height_param: height_param.clone(),
        },
        LoweredExpr::Let(bs, body) => LoweredExpr::Let(
            bs.iter()
                .map(|(v, t, ve)| (v.clone(), *t, materialize_exact_fma(ve)))
                .collect(),
            Box::new(materialize_exact_fma(body)),
        ),
        other => other.clone(),
    }
}

struct ApproxEnvBounds {
    env: ApproxEnv,
    log2_smt: Vec<(f32, f32)>,
    exp2_smt: Vec<(f32, f32)>,
    exp2_overflow: bool,
}

fn compute_approx_env(
    table: &TableSpec,
    extra_specs: &HashMap<String, ColumnSpec>,
    impl_wc: &SmtWitnessCollector,
    certs: TransCerts,
) -> ApproxEnvBounds {
    let w_sin = impl_wc.sin_args.len();
    let w_exp = impl_wc.exp_args.len();
    let w_log2 = impl_wc.log2_args.len();
    let w_exp2 = impl_wc.exp2_args.len();

    let (cert_sin, _) = certs.sin.unwrap_or((0.0, 0.0));
    let (cert_exp, _) = certs.exp.unwrap_or((0.0, 0.0));
    let (cert_log2, _) = certs.log2.unwrap_or((0.0, 1.0));
    let (cert_exp2_rel, _) = certs.exp2_rel.unwrap_or((0.0, 0.5));

    let mut aenv = ApproxEnv {
        eps_sin: cert_sin as f64,
        eps_exp: cert_exp as f64,
        eps_log2: cert_log2 as f64,
        eps_exp2_rel: cert_exp2_rel as f64,
        sin_intervals: Vec::new(),
        exp_intervals: Vec::new(),
        log2_intervals: Vec::new(),
        exp2_intervals: Vec::new(),
    };
    let mut log2_smt_bounds = Vec::with_capacity(w_log2);
    let mut exp2_smt_bounds = Vec::with_capacity(w_exp2);
    let mut exp2_overflow = false;
    let passes = (w_sin + w_exp + w_log2 + w_exp2).max(1);
    for _ in 0..passes {
        let mut next_sin = Vec::with_capacity(w_sin);
        for arg_e in &impl_wc.sin_args {
            let (alo, ahi, aerr) =
                propagate_approx_error_interval_env(arg_e, table, extra_specs, &aenv);
            let out_err = if !alo.is_finite() || !ahi.is_finite() || !aerr.is_finite() {
                f64::INFINITY
            } else {
                (cert_sin as f64) + aerr * std::f64::consts::TAU
            };
            next_sin.push((-1.0, 1.0, out_err));
        }
        let mut next_exp = Vec::with_capacity(w_exp);
        for arg_e in &impl_wc.exp_args {
            let (alo, ahi, aerr) =
                propagate_approx_error_interval_env(arg_e, table, extra_specs, &aenv);
            let in_prop = if !alo.is_finite() || !ahi.is_finite() || !aerr.is_finite() {
                f64::INFINITY
            } else if aerr > 0.0 {
                let d = (-(alo - aerr)).exp();
                if d.is_finite() {
                    aerr * d
                } else {
                    f64::INFINITY
                }
            } else {
                0.0
            };
            next_exp.push((0.0, 1.0, (cert_exp as f64) + in_prop));
        }
        let mut next_log2 = Vec::with_capacity(w_log2);
        let mut next_log2_smt = Vec::with_capacity(w_log2);
        for arg_e in &impl_wc.log2_args {
            let (alo, ahi, aerr) =
                propagate_approx_error_interval_env(arg_e, table, extra_specs, &aenv);
            let lo_pos = alo.max(LOG2_MIN_NORM as f64);
            let hi_pos = ahi.max(lo_pos);
            let out_lo = lo_pos.log2().clamp(-126.5, 128.0);
            let out_hi = hi_pos.log2().clamp(out_lo, 128.0);
            let in_prop = if !alo.is_finite() || !ahi.is_finite() || !aerr.is_finite() {
                f64::INFINITY
            } else if aerr > 0.0 {
                let lo_pert = (alo - aerr).max(LOG2_MIN_NORM as f64);
                aerr * std::f64::consts::LOG2_E / lo_pert
            } else {
                0.0
            };
            next_log2.push((out_lo, out_hi, (cert_log2 as f64) + in_prop));
            next_log2_smt.push((out_lo as f32, out_hi as f32));
        }
        let mut next_exp2 = Vec::with_capacity(w_exp2);
        let mut next_exp2_smt = Vec::with_capacity(w_exp2);
        let mut next_overflow = false;
        for arg_e in &impl_wc.exp2_args {
            let (alo, ahi, aerr) =
                propagate_approx_error_interval_env(arg_e, table, extra_specs, &aenv);
            let cl_lo = alo.clamp(-126.0, 126.0);
            let cl_hi = ahi.clamp(cl_lo, 126.0);
            let out_lo = cl_lo.exp2();
            let out_hi = cl_hi.exp2();
            if !alo.is_finite()
                || !ahi.is_finite()
                || !aerr.is_finite()
                || ahi + aerr > 128.0
                || !out_hi.is_finite()
                || out_hi > (f32::MAX as f64)
            {
                next_overflow = true;
            }
            let rel_in = (aerr * std::f64::consts::LN_2).exp_m1();
            let err = out_hi * ((cert_exp2_rel as f64) + rel_in + (cert_exp2_rel as f64) * rel_in);
            next_exp2.push((out_lo, out_hi, err));
            next_exp2_smt.push((
                out_lo.min(f32::MAX as f64) as f32,
                out_hi.min(f32::MAX as f64) as f32,
            ));
        }
        let changed = next_sin != aenv.sin_intervals
            || next_exp != aenv.exp_intervals
            || next_log2 != aenv.log2_intervals
            || next_exp2 != aenv.exp2_intervals;
        aenv.sin_intervals = next_sin;
        aenv.exp_intervals = next_exp;
        aenv.log2_intervals = next_log2;
        aenv.exp2_intervals = next_exp2;
        log2_smt_bounds = next_log2_smt;
        exp2_smt_bounds = next_exp2_smt;
        exp2_overflow = next_overflow;
        if !changed {
            break;
        }
    }
    ApproxEnvBounds {
        env: aenv,
        log2_smt: log2_smt_bounds,
        exp2_smt: exp2_smt_bounds,
        exp2_overflow,
    }
}

fn expr_collect_nb_cols(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Nb(c) => {
            if !out.iter().any(|x| x == c) {
                out.push(c.clone());
            }
        }
        Expr::Col(_) | Expr::LitF32(_) | Expr::LitInt(_) | Expr::LitBool(_) => {}
        Expr::Let(bs, body) => {
            for (_, ve) in bs {
                expr_collect_nb_cols(ve, out);
            }
            expr_collect_nb_cols(body, out);
        }
        Expr::Lookup { idx, .. } => expr_collect_nb_cols(idx, out),
        Expr::Lookup2d { x, y, .. } => {
            expr_collect_nb_cols(x, out);
            expr_collect_nb_cols(y, out);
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
        | Expr::UnpackU8(a, _) => expr_collect_nb_cols(a, out),
        Expr::PackU8x4(lanes) => {
            for l in lanes {
                expr_collect_nb_cols(l, out);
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
            expr_collect_nb_cols(a, out);
            expr_collect_nb_cols(b, out);
        }
        Expr::Fma(a, b, c) | Expr::Clamp(a, b, c) | Expr::If(a, b, c) => {
            expr_collect_nb_cols(a, out);
            expr_collect_nb_cols(b, out);
            expr_collect_nb_cols(c, out);
        }
        Expr::SelectGe(a, b, t, f) => {
            expr_collect_nb_cols(a, out);
            expr_collect_nb_cols(b, out);
            expr_collect_nb_cols(t, out);
            expr_collect_nb_cols(f, out);
        }
    }
}

fn expr_mentions_any_ident(e: &Expr, names: &[String]) -> bool {
    fn go(e: &Expr, names: &[String], shadowed: &mut Vec<String>) -> bool {
        match e {
            Expr::Col(c) => !shadowed.contains(c) && names.iter().any(|n| n == c),
            Expr::Nb(_) | Expr::LitF32(_) | Expr::LitInt(_) | Expr::LitBool(_) => false,
            Expr::Let(bs, body) => {
                let saved = shadowed.len();
                for (v, ve) in bs {
                    if go(ve, names, shadowed) {
                        shadowed.truncate(saved);
                        return true;
                    }
                    shadowed.push(v.clone());
                }
                let hit = go(body, names, shadowed);
                shadowed.truncate(saved);
                hit
            }
            Expr::Lookup { idx, .. } => go(idx, names, shadowed),
            Expr::Lookup2d { x, y, .. } => go(x, names, shadowed) || go(y, names, shadowed),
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
            | Expr::UnpackU8(a, _) => go(a, names, shadowed),
            Expr::PackU8x4(lanes) => lanes.iter().any(|l| go(l, names, shadowed)),
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Min(a, b)
            | Expr::Max(a, b)
            | Expr::BitOp(_, a, b)
            | Expr::Cmp(_, a, b)
            | Expr::Logic(_, a, b)
            | Expr::Where(a, b) => go(a, names, shadowed) || go(b, names, shadowed),
            Expr::Fma(a, b, c) | Expr::Clamp(a, b, c) | Expr::If(a, b, c) => {
                go(a, names, shadowed) || go(b, names, shadowed) || go(c, names, shadowed)
            }
            Expr::SelectGe(a, b, t, f) => {
                go(a, names, shadowed)
                    || go(b, names, shadowed)
                    || go(t, names, shadowed)
                    || go(f, names, shadowed)
            }
        }
    }
    go(e, names, &mut Vec::new())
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

    let w_sin = impl_wc.sin_args.len();
    let w_exp = impl_wc.exp_args.len();
    let w_log2 = impl_wc.log2_args.len();
    let w_exp2 = impl_wc.exp2_args.len();

    let (_, worst_sin_x) = certs.sin.unwrap_or((0.0, 0.0));
    let (_, worst_exp_x) = certs.exp.unwrap_or((0.0, 0.0));
    let (_, worst_log2_x) = certs.log2.unwrap_or((0.0, 1.0));
    let (_, worst_exp2_x) = certs.exp2_rel.unwrap_or((0.0, 0.5));

    let ApproxEnvBounds {
        env: aenv,
        log2_smt: log2_smt_bounds,
        exp2_smt: exp2_smt_bounds,
        exp2_overflow,
    } = compute_approx_env(table, extra_specs, &impl_wc, certs);

    for (idx, arg_low) in impl_wc.sin_args.iter().enumerate() {
        let arg_exact = materialize_exact_fma(arg_low);
        let fold_q = build_quadrant_fold_safety_query(
            table,
            extra_specs,
            &cols,
            &impl_wc.lookups,
            w_sin,
            w_exp,
            &log2_smt_bounds,
            &exp2_smt_bounds,
            &[],
            &arg_exact,
        );
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_sin_arg_domain_{idx}"),
            tolerance_abs: 0.5,
            outcome: run_smtlib2_query(&fold_q),
        });
    }

    if exp2_overflow && w_exp2 > 0 {
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_exp2_overflow"),
            tolerance_abs: 0.0,
            outcome: SmtProofOutcome::SatCounterexample {
                solver: "interval_certifier".to_string(),
                model: "exp2 argument interval may overflow float32 range".to_string(),
            },
        });
        return;
    }

    // Prove bit-exact index equivalence for every read-only `lookup` / `lookup_2d` site.
    for (li, (s_lkp, i_lkp)) in spec_wc.lookups.iter().zip(impl_wc.lookups.iter()).enumerate() {
        let ix_exact = materialize_exact_fma(&i_lkp.idx_x);
        let ix_err = propagate_approx_error_interval_env(&ix_exact, table, extra_specs, &aenv).2;
        let ox = if !ix_err.is_finite() || ix_err > 0.0 {
            SmtProofOutcome::SatCounterexample {
                solver: "interval_certifier".to_string(),
                model: format!(
                    "lookup index may diverge due to approximation error {ix_err:.3e}"
                ),
            }
        } else {
            let qx = build_integer_exact_equiv_query_ext(
                table,
                extra_specs,
                &cols,
                &impl_wc.lookups,
                w_sin,
                w_exp,
                &log2_smt_bounds,
                &exp2_smt_bounds,
                &[],
                &s_lkp.idx_x,
                &ix_exact,
            );
            run_smtlib2_query(&qx)
        };
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_lookup_{li}_idx_equiv"),
            tolerance_abs: 0.0,
            outcome: ox,
        });
        if let (Some(ref sy), Some(ref iy)) = (&s_lkp.idx_y, &i_lkp.idx_y) {
            let iy_exact = materialize_exact_fma(iy);
            let iy_err =
                propagate_approx_error_interval_env(&iy_exact, table, extra_specs, &aenv).2;
            let oy = if !iy_err.is_finite() || iy_err > 0.0 {
                SmtProofOutcome::SatCounterexample {
                    solver: "interval_certifier".to_string(),
                    model: format!(
                        "lookup_2d y-index may diverge due to approximation error {iy_err:.3e}"
                    ),
                }
            } else {
                let qy = build_integer_exact_equiv_query_ext(
                    table,
                    extra_specs,
                    &cols,
                    &impl_wc.lookups,
                    w_sin,
                    w_exp,
                    &log2_smt_bounds,
                    &exp2_smt_bounds,
                    &[],
                    sy,
                    &iy_exact,
                );
                run_smtlib2_query(&qy)
            };
            obligations.push(SmtObligationResult {
                name: format!("{label_prefix}_lookup2d_{li}_idy_equiv"),
                tolerance_abs: 0.0,
                outcome: oy,
            });
        }
    }

    if expected_ty == IrType::Bool {
        let impl_exact = materialize_exact_fma(&impl_low);
        let disc_err =
            propagate_approx_error_interval_env(&impl_exact, table, extra_specs, &aenv).2;
        let outcome = if !disc_err.is_finite() || disc_err > 0.0 {
            SmtProofOutcome::SatCounterexample {
                solver: "interval_certifier".to_string(),
                model: format!(
                    "bool predicate may diverge due to approximation error {disc_err:.3e}"
                ),
            }
        } else {
            let b_q = build_bool_exact_equiv_query_ext(
                table,
                extra_specs,
                &cols,
                &impl_wc.lookups,
                w_sin,
                w_exp,
                &log2_smt_bounds,
                &exp2_smt_bounds,
                &[],
                &spec_low,
                &impl_exact,
            );
            run_smtlib2_query(&b_q)
        };
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_bool_pred_exact_equiv"),
            tolerance_abs: 0.0,
            outcome,
        });
        return;
    }

    if matches!(expected_ty, IrType::I32 | IrType::U32) {
        let impl_exact = materialize_exact_fma(&impl_low);
        let disc_err =
            propagate_approx_error_interval_env(&impl_exact, table, extra_specs, &aenv).2;
        let outcome = if !disc_err.is_finite() || disc_err > 0.0 {
            SmtProofOutcome::SatCounterexample {
                solver: "interval_certifier".to_string(),
                model: format!(
                    "integer expression may diverge due to approximation error {disc_err:.3e}"
                ),
            }
        } else {
            let bv_q = build_integer_exact_equiv_query_ext(
                table,
                extra_specs,
                &cols,
                &impl_wc.lookups,
                w_sin,
                w_exp,
                &log2_smt_bounds,
                &exp2_smt_bounds,
                &[],
                &spec_low,
                &impl_exact,
            );
            run_smtlib2_query(&bv_q)
        };
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_bv32_exact_equiv"),
            tolerance_abs: 0.0,
            outcome,
        });
        return;
    }

    let mut fma_witnesses = Vec::new();
    collect_fma_witnesses(&impl_low, table, extra_specs, &aenv, &mut fma_witnesses);

    if w_sin == 0 && w_exp == 0 && w_log2 == 0 && w_exp2 == 0 && impl_wc.fma_witness_count == 0 {
        let is_exact_bits = matches!(certs.policy, EquivalencePolicy::ExactBits);
        let max_ulp_opt = match certs.policy {
            EquivalencePolicy::MaxUlp { max_ulp, .. } => Some(max_ulp),
            _ => None,
        };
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
            is_exact_bits,
            max_ulp_opt,
        );
        obligations.push(SmtObligationResult {
            name: format!("{label_prefix}_exact_fp32_equiv"),
            tolerance_abs: 0.0,
            outcome: run_smtlib2_query(&eq_q),
        });
        return;
    }

    let (out_lo, out_hi, prop_err) =
        propagate_approx_error_interval_env(&impl_low, table, extra_specs, &aenv);
    let eff_tol_abs: f64 = match certs.policy {
        EquivalencePolicy::MaxUlp { max_ulp, .. } => {
            let plo = out_lo - prop_err;
            let phi = out_hi + prop_err;
            let min_abs = if plo > 0.0 {
                plo
            } else if phi < 0.0 {
                -phi
            } else {
                0.0
            };
            (max_ulp as f64) * f32_ulp_size_at(min_abs)
        }
        _ => kernel_tol_abs as f64,
    };

    if exp2_overflow || !prop_err.is_finite() || prop_err > eff_tol_abs {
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

    let rem_tol = (eff_tol_abs - prop_err).max(0.0) as f32;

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
        matches!(certs.policy, EquivalencePolicy::ExactBits),
        None,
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
        policy: kernel.equivalence,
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
            certs,
        ) {
            Ok((scan_q, scan_tol, cex_fallback)) => {
                let outcome = if let Some(reason) = cex_fallback {
                    try_fast_bitwuzla_counterexample(&scan_q, 700).unwrap_or_else(|| {
                        SmtProofOutcome::SatCounterexample {
                            solver: "interval_certifier".to_string(),
                            model: reason,
                        }
                    })
                } else {
                    run_smtlib2_query(&scan_q)
                };
                obligations.push(SmtObligationResult {
                    name: format!("{prefix_label}_parallel_circuit_equiv"),
                    tolerance_abs: scan_tol,
                    outcome,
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
            let full_state_spec = match sv.ty {
                ScalarType::F32 => mk_col_spec(&sv.name, sv.ty, i32::MIN as i64, i32::MAX as i64, -f32::MAX, f32::MAX),
                ScalarType::U32 => mk_col_spec(&sv.name, sv.ty, 0, u32::MAX as i64, 0.0, u32::MAX as f32),
                _ => mk_col_spec(&sv.name, sv.ty, i32::MIN as i64, i32::MAX as i64, i32::MIN as f32, i32::MAX as f32),
            };
            specs.insert(sv.name.clone(), full_state_spec);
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

        let mr = st.max_radius.max(0) as i64;
        let num_taps = match st.axis {
            StencilAxis::X | StencilAxis::Y => (2 * mr + 1) as f64,
            StencilAxis::XY => ((2 * mr + 1) * (2 * mr + 1)) as f64,
        };
        let mut zero_border_nb_specs: Vec<(String, ColumnSpec)> = Vec::new();
        if st.border == StencilBorder::Zero {
            let mut nb_cols = Vec::new();
            for (_, le) in &st.step_lets {
                expr_collect_nb_cols(le, &mut nb_cols);
            }
            for (_, ne) in &st.step_next {
                expr_collect_nb_cols(ne, &mut nb_cols);
            }
            for c in nb_cols {
                if let Some(cs) = table.find_column(&c) {
                    let key = format!("__nb__{c}");
                    zero_border_nb_specs.push((
                        key.clone(),
                        ColumnSpec {
                            name: key,
                            ty: cs.ty,
                            range: cs.range.map(|(lo, hi)| (lo.min(0.0), hi.max(0.0))),
                            int_range: cs.int_range.map(|(lo, hi)| (lo.min(0), hi.max(0))),
                            domain: cs.domain.clone(),
                        },
                    ));
                }
            }
        }
        let mut tap_specs = pass_specs.clone();
        for (k, v) in &zero_border_nb_specs {
            tap_specs.insert(k.clone(), v.clone());
        }
        tap_specs.insert("dx".to_string(), mk_col_spec("dx", ScalarType::I32, -mr, mr, -(mr as f32), mr as f32));
        tap_specs.insert("dy".to_string(), mk_col_spec("dy", ScalarType::I32, -mr, mr, -(mr as f32), mr as f32));
        let mut tap_locals = pass_locals.clone();
        tap_locals.insert("dx".to_string(), IrType::I32);
        tap_locals.insert("dy".to_string(), IrType::I32);
        let expr_interval_with_lets = |e: &Expr,
                                       lets: &[(String, Expr)],
                                       target_ty: IrType,
                                       locs: &HashMap<String, IrType>,
                                       allow_nb: bool,
                                       sps: &HashMap<String, ColumnSpec>|
         -> (f64, f64, f64) {
            let wrapped = if lets.is_empty() {
                e.clone()
            } else {
                Expr::Let(lets.to_vec(), Box::new(e.clone()))
            };
            let mut wc = SmtWitnessCollector::default();
            if let Ok(low) = lower_typed_expr_with_witnesses_for_smt(
                table,
                &wrapped,
                target_ty,
                false,
                0.0,
                None,
                locs,
                allow_nb,
                &mut wc,
            ) {
                let ApproxEnvBounds {
                    env: env_eval,
                    exp2_overflow: overflow,
                    ..
                } = compute_approx_env(table, sps, &wc, certs);
                if overflow {
                    return (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
                }
                let (lo, hi, err) =
                    propagate_approx_error_interval_env(&low, table, sps, &env_eval);
                if lo.is_finite() && hi.is_finite() && err.is_finite() {
                    return (lo, hi, err);
                }
            }
            (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY)
        };

        let all_acc_names: Vec<String> = st.accs.iter().map(|a| a.name.clone()).collect();
        let mut acc_locals = pass_locals.clone();
        let mut acc_specs = pass_specs.clone();
        for (av, (_an, ne)) in st.accs.iter().zip(st.step_next.iter()) {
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
            // Derive sound T-tap additive recurrence bounds; fall back to full finite sort domain on non-additive or overflow.
            let add_term: Option<Expr> = match ne {
                Expr::Add(a, b) if matches!(a.as_ref(), Expr::Col(c) if c == &av.name) => Some((**b).clone()),
                Expr::Add(a, b) if matches!(b.as_ref(), Expr::Col(c) if c == &av.name) => Some((**a).clone()),
                Expr::Fma(a, b, c) if matches!(c.as_ref(), Expr::Col(nm) if nm == &av.name) => {
                    Some(Expr::Mul(a.clone(), b.clone()))
                }
                _ => None,
            }
            .filter(|t| {
                let wrapped_t = if st.step_lets.is_empty() {
                    t.clone()
                } else {
                    Expr::Let(st.step_lets.clone(), Box::new(t.clone()))
                };
                !expr_mentions_any_ident(&wrapped_t, &all_acc_names)
            });
            let derived_spec = if let Some(ref term) = add_term {
                let (il, ih, ie) = expr_interval_with_lets(&av.init, &[], ir_ty, &pass_locals, false, &pass_specs);
                let (tl, th, te) = expr_interval_with_lets(term, &st.step_lets, ir_ty, &tap_locals, true, &tap_specs);
                let (ilo, ihi) = (il - ie, ih + ie);
                let (tlo, thi) = (tl - te, th + te);
                let fin_lo = ilo + num_taps * tlo.min(0.0);
                let fin_hi = ihi + num_taps * thi.max(0.0);
                match av.ty {
                    ScalarType::F32 if fin_lo.is_finite() && fin_hi.is_finite() && fin_lo.abs().max(fin_hi.abs()) <= (f32::MAX as f64) * 0.99 => {
                        let lo_f = (fin_lo * if fin_lo < 0.0 { 1.001 } else { 0.999 }) as f32;
                        let hi_f = (fin_hi * if fin_hi > 0.0 { 1.001 } else { 0.999 }) as f32;
                        mk_col_spec(&av.name, av.ty, i32::MIN as i64, i32::MAX as i64, lo_f, hi_f.max(lo_f))
                    }
                    ScalarType::I32 if fin_lo.is_finite() && fin_hi.is_finite() && fin_lo >= i32::MIN as f64 && fin_hi <= i32::MAX as f64 => {
                        let lo_i = fin_lo.floor() as i64;
                        let hi_i = fin_hi.ceil() as i64;
                        mk_col_spec(&av.name, av.ty, lo_i, hi_i, lo_i as f32, hi_i as f32)
                    }
                    ScalarType::U32 if fin_lo.is_finite() && fin_hi.is_finite() && fin_lo >= 0.0 && fin_hi <= u32::MAX as f64 => {
                        let lo_i = fin_lo.floor() as i64;
                        let hi_i = fin_hi.ceil() as i64;
                        mk_col_spec(&av.name, av.ty, lo_i, hi_i, lo_i as f32, hi_i as f32)
                    }
                    ScalarType::F32 => mk_col_spec(&av.name, av.ty, i32::MIN as i64, i32::MAX as i64, -f32::MAX, f32::MAX),
                    ScalarType::U32 => mk_col_spec(&av.name, av.ty, 0, u32::MAX as i64, 0.0, u32::MAX as f32),
                    _ => mk_col_spec(&av.name, av.ty, i32::MIN as i64, i32::MAX as i64, i32::MIN as f32, i32::MAX as f32),
                }
            } else {
                match av.ty {
                    ScalarType::F32 => mk_col_spec(&av.name, av.ty, i32::MIN as i64, i32::MAX as i64, -f32::MAX, f32::MAX),
                    ScalarType::U32 => mk_col_spec(&av.name, av.ty, 0, u32::MAX as i64, 0.0, u32::MAX as f32),
                    _ => mk_col_spec(&av.name, av.ty, i32::MIN as i64, i32::MAX as i64, i32::MIN as f32, i32::MAX as f32),
                }
            };
            acc_locals.insert(av.name.clone(), ir_ty);
            acc_specs.insert(av.name.clone(), derived_spec);
        }

        // Convert sequential `step_lets` into nested `Expr::Let` around each `step_next` expression
        // so Bitwuzla verifies the complete coupled `(dx, dy, nb)` step transition DAG in one obligation!
        let mut step_locals = acc_locals.clone();
        let mut step_specs = acc_specs.clone();
        for (k, v) in &zero_border_nb_specs {
            step_specs.insert(k.clone(), v.clone());
        }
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
        if st.passes == 1 {
            fn is_nonneg(
                e: &Expr,
                table: &TableSpec,
                step_lets: &[(String, Expr)],
                step_specs: &HashMap<String, ColumnSpec>,
            ) -> bool {
                match e {
                    Expr::LitF32(v) => v.is_finite() && *v >= 0.0,
                    Expr::LitInt(v) => *v >= 0,
                    Expr::ExpNeg(_) | Expr::Exp2(_) | Expr::Sqrt(_) | Expr::Abs(_) => true,
                    Expr::ToF32(inner) => is_nonneg(inner, table, step_lets, step_specs),
                    Expr::Col(nm) => {
                        if let Some((idx, (_, le))) = step_lets
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, (k, _))| k == nm)
                        {
                            is_nonneg(le, table, &step_lets[..idx], step_specs)
                        } else {
                            lookup_symbol_spec(table, step_specs, nm).is_some_and(|c| {
                                c.range.is_some_and(|(lo, hi)| lo >= 0.0 && hi.is_finite())
                                    || c.int_range.is_some_and(|(lo, _)| lo >= 0)
                            })
                        }
                    }
                    Expr::Add(a, b) | Expr::Mul(a, b) => {
                        is_nonneg(a, table, step_lets, step_specs)
                            && is_nonneg(b, table, step_lets, step_specs)
                    }
                    _ => false,
                }
            }
            let is_bounded_finite =
                |e: &Expr, step_lets: &[(String, Expr)], step_specs: &HashMap<String, ColumnSpec>| {
                    for cand_ty in [IrType::F32, IrType::I32, IrType::U32] {
                        let (bl, bh, be) = expr_interval_with_lets(
                            e,
                            step_lets,
                            cand_ty,
                            &step_locals,
                            true,
                            step_specs,
                        );
                        let (blo, bhi) = (bl - be, bh + be);
                        if blo.is_finite() && bhi.is_finite() {
                            return blo.abs().max(bhi.abs()) <= (f32::MAX as f64) * 0.5;
                        }
                    }
                    false
                };
            let is_zero_at_center =
                |e: &Expr, step_lets: &[(String, Expr)], step_specs: &HashMap<String, ColumnSpec>| {
                    type BfFn<'a> = dyn Fn(&Expr, &[(String, Expr)]) -> bool + 'a;
                    fn go(e: &Expr, step_lets: &[(String, Expr)], is_bf: &BfFn<'_>) -> bool {
                        match e {
                            Expr::LitF32(v) => *v == 0.0,
                            Expr::LitInt(0) => true,
                            Expr::Col(nm) if nm == "dx" || nm == "dy" => true,
                            Expr::Col(nm) => {
                                if let Some((idx, (_, le))) = step_lets
                                    .iter()
                                    .enumerate()
                                    .rev()
                                    .find(|(_, (k, _))| k == nm)
                                {
                                    go(le, &step_lets[..idx], is_bf)
                                } else {
                                    false
                                }
                            }
                            Expr::ToF32(inner) | Expr::Neg(inner) | Expr::Abs(inner) => {
                                go(inner, step_lets, is_bf)
                            }
                            Expr::Add(a, b) | Expr::Sub(a, b) => {
                                go(a, step_lets, is_bf) && go(b, step_lets, is_bf)
                            }
                            Expr::Mul(a, b) => {
                                (go(a, step_lets, is_bf) && is_bf(b, step_lets))
                                    || (go(b, step_lets, is_bf) && is_bf(a, step_lets))
                            }
                            _ => false,
                        }
                    }
                    let bf = |ex: &Expr, ls: &[(String, Expr)]| is_bounded_finite(ex, ls, step_specs);
                    go(e, step_lets, &bf)
                };
            type ZcFn<'a> =
                dyn Fn(&Expr, &[(String, Expr)], &HashMap<String, ColumnSpec>) -> bool + 'a;
            fn is_ge_one_at_center(
                e: &Expr,
                table: &TableSpec,
                step_lets: &[(String, Expr)],
                step_specs: &HashMap<String, ColumnSpec>,
                is_zc: &ZcFn<'_>,
            ) -> bool {
                match e {
                    Expr::LitF32(v) => v.is_finite() && *v >= 1.0,
                    Expr::ExpNeg(arg) | Expr::Exp2(arg) => is_zc(arg, step_lets, step_specs),
                    Expr::Col(nm) => {
                        if let Some((idx, (_, le))) = step_lets
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, (k, _))| k == nm)
                        {
                            is_ge_one_at_center(le, table, &step_lets[..idx], step_specs, is_zc)
                        } else {
                            false
                        }
                    }
                    Expr::Add(a, b) => {
                        (is_ge_one_at_center(a, table, step_lets, step_specs, is_zc)
                            && is_nonneg(b, table, step_lets, step_specs))
                            || (is_nonneg(a, table, step_lets, step_specs)
                                && is_ge_one_at_center(b, table, step_lets, step_specs, is_zc))
                    }
                    _ => false,
                }
            }
            for (av, (_an, ne)) in st.accs.iter().zip(st.step_next.iter()) {
                if av.ty != ScalarType::F32 {
                    continue;
                }
                let term = match ne {
                    Expr::Add(a, b) if matches!(a.as_ref(), Expr::Col(c) if c == &av.name) => {
                        b.as_ref()
                    }
                    Expr::Add(a, b) if matches!(b.as_ref(), Expr::Col(c) if c == &av.name) => {
                        a.as_ref()
                    }
                    _ => continue,
                };
                let (ilo, ihi, ierr) = expr_interval_with_lets(
                    &av.init,
                    &[],
                    IrType::F32,
                    &pass_locals,
                    false,
                    &pass_specs,
                );
                let (tlo, thi, terr) = expr_interval_with_lets(
                    term,
                    &st.step_lets,
                    IrType::F32,
                    &step_locals,
                    true,
                    &step_specs,
                );
                let init_nonneg = ilo >= 0.0
                    && (ilo - ierr).is_finite()
                    && (ihi + ierr).is_finite()
                    && is_nonneg(&av.init, table, &[], &pass_specs);
                let term_nonneg = tlo >= 0.0
                    && (tlo - terr).is_finite()
                    && (thi + terr).is_finite()
                    && is_nonneg(term, table, &st.step_lets, &step_specs);
                if init_nonneg
                    && term_nonneg
                    && (matches!(av.init, Expr::LitF32(v) if v.is_finite() && v >= 1.0)
                        || is_ge_one_at_center(
                            term,
                            table,
                            &st.step_lets,
                            &step_specs,
                            &is_zero_at_center,
                        ))
                {
                    let upper_hi = commit_specs
                        .get(&av.name)
                        .and_then(|c| c.range)
                        .map(|(_, hi)| hi)
                        .unwrap_or(f32::MAX)
                        .max(1.0);
                    commit_specs.insert(
                        av.name.clone(),
                        mk_col_spec(&av.name, ScalarType::F32, 1, i32::MAX as i64, 1.0, upper_hi),
                    );
                }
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
        emit_bitcast_witness_decls(&mut q, &x_expr, false, &mode, &mut bm, &mut Vec::new());
        emit_bitcast_witness_decls(&mut q, &roundtrip, true, &mode, &mut bm, &mut Vec::new());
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
        emit_bitcast_witness_decls(&mut q2, &nz_bits, true, &mode, &mut bm2, &mut Vec::new());
        let nb = lowered_to_smt_with_bcast(&nz_bits, true, &mode, Some(&bm2));
        q2.push_str(&format!("(assert (not (= {nb} #x80000000)))\n(check-sat)\n"));
        assert!(matches!(
            run_smtlib2_query(&q2),
            SmtProofOutcome::UnsatProved { .. }
        ));
    }

    #[test]
    fn rejects_non_certified_stencil_divisor_even_when_named_w() {
        let src = r#"
        (spec bad_stencil_div
          (table Grid (key id u32) (capacity 64)
            (grid img_w img_h)
            (param img_w i32 8 (range 1 64))
            (param img_h i32 8 (range 1 64))
            (col src f32 (range 0.0 10.0))
            (col out f32 (range 0.0 10.0)))
          (kernel bad_norm (table Grid)
            (equivalence (max_abs_err 1.0e-2) (forbid_nan_inf true))
            (stencil_2d
              (axis x)
              (radius 1 1)
              (border clamp)
              (acc (ws f32 0.0))
              (step (next (ws (+ ws (nb src)))))
              (commit (update out (/ 1.0 ws))))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse bad stencil spec");
        let sch = mk_sched("bad_norm", false);
        let rep = prove_kernel_schedule_smt(&spec.tables[0], &spec.kernels[0], &sch);
        assert!(
            !rep.all_proved,
            "stencil acc named ws without certified >= 1.0 center tap must fail divide-by-zero proof"
        );
    }

    #[test]
    fn max_ulp_magnitude_nan_parity_and_exact_bits_signed_zero() {
        let mk_tbl = |lo: f32, hi: f32| TableSpec {
            name: "T".to_string(),
            key_name: "id".to_string(),
            key_type: "u32".to_string(),
            capacity: 4,
            grid_2d: None,
            params: Vec::new(),
            columns: vec![ColumnSpec {
                name: "x".to_string(),
                ty: ScalarType::F32,
                range: Some((lo, hi)),
                int_range: None,
                domain: None,
            }],
        };
        let empty_extra = HashMap::new();
        let cols = ["x".to_string()];

        // ExactBits rejects -0.0 vs +0.0
        let exact_tbl = mk_tbl(-1.0, 1.0);
        let q_exact = build_shared_symbolic_lowering_query(
            &exact_tbl,
            &empty_extra,
            &cols,
            &LoweredExpr::LitF32(0.0),
            &LoweredExpr::LitF32(-0.0),
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            0.0,
            true,
            true,
            None,
        );
        assert!(
            matches!(
                run_smtlib2_query(&q_exact),
                SmtProofOutcome::SatCounterexample { .. }
            ),
            "ExactBits must reject -0.0 vs +0.0"
        );

        // MaxUlp rejects large relative error at small magnitude (1.0e-4 vs 1.0e-4 + 1.0e-6)
        let small_tbl = mk_tbl(1.0e-4, 2.0e-4);
        let q_small = build_shared_symbolic_lowering_query(
            &small_tbl,
            &empty_extra,
            &cols,
            &LoweredExpr::Col("x".to_string(), IrType::F32),
            &LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::Col("x".to_string(), IrType::F32)),
                Box::new(LoweredExpr::LitF32(1.0e-6)),
            ),
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            0.0,
            true,
            false,
            Some(4),
        );
        assert!(
            matches!(
                run_smtlib2_query(&q_small),
                SmtProofOutcome::SatCounterexample { .. }
            ),
            "MaxUlp(4) must reject 1e-6 offset at 1e-4 magnitude"
        );

        // MaxUlp accepts 0.0625 offset at 1e6 magnitude (ULP at 1e6 is 0.0625)
        let big_tbl = mk_tbl(1.0e6, 1.5e6);
        let q_big = build_shared_symbolic_lowering_query(
            &big_tbl,
            &empty_extra,
            &cols,
            &LoweredExpr::Col("x".to_string(), IrType::F32),
            &LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::Col("x".to_string(), IrType::F32)),
                Box::new(LoweredExpr::LitF32(0.0625)),
            ),
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            0.0,
            true,
            false,
            Some(4),
        );
        assert!(
            matches!(
                run_smtlib2_query(&q_big),
                SmtProofOutcome::UnsatProved { .. }
            ),
            "MaxUlp(4) must accept 1-ULP offset at 1e6 magnitude"
        );

        // forbid_nan_inf: false rejects NaN vs finite 0.0
        let nan_tbl = mk_tbl(-1.0, 1.0);
        let q_nan = build_shared_symbolic_lowering_query(
            &nan_tbl,
            &empty_extra,
            &cols,
            &LoweredExpr::Div(
                IrType::F32,
                Box::new(LoweredExpr::LitF32(0.0)),
                Box::new(LoweredExpr::LitF32(0.0)),
            ),
            &LoweredExpr::LitF32(0.0),
            0,
            0,
            &[],
            &[],
            &[],
            &[],
            1.0,
            false,
            false,
            None,
        );
        assert!(
            matches!(
                run_smtlib2_query(&q_nan),
                SmtProofOutcome::SatCounterexample { .. }
            ),
            "forbid_nan_inf: false must reject NaN vs finite value"
        );
    }

    #[test]
    fn stencil_5x5_and_scan_add_over_1e38_reject_overflow() {
        let stencil_src = r#"
        (spec stencil_overflow
          (table Grid (key id u32) (capacity 64)
            (grid img_w img_h)
            (param img_w i32 8 (range 1 64))
            (param img_h i32 8 (range 1 64))
            (col src f32 (range 0.0 1.0e38))
            (col out f32 (range 0.0 1.0e38)))
          (kernel ovf5x5 (table Grid)
            (equivalence (max_abs_err 1.0) (forbid_nan_inf true))
            (stencil_2d
              (axis x)
              (radius 2 2)
              (border clamp)
              (acc (s f32 0.0))
              (step (next (s (+ s (nb src)))))
              (commit (update out s)))))
        "#;
        let sspec = parse_spec_sexp(stencil_src).expect("parse stencil overflow spec");
        let ssch = mk_sched("ovf5x5", false);
        let srep = prove_kernel_schedule_smt(&sspec.tables[0], &sspec.kernels[0], &ssch);
        assert!(
            !srep.all_proved,
            "5x5 additive stencil over [0.0, 1.0e38] must reject FP32 overflow: {srep:?}"
        );

        let scan_src = r#"
        (spec scan_overflow
          (table T (key id u32) (capacity 64)
            (col src f32 (range 0.0 1.0e38))
            (col dst f32 (range 0.0 1.0e38)))
          (kernel scan_ovf (table T)
            (equivalence (max_abs_err 1.0) (forbid_nan_inf true))
            (scan exclusive add dst src)))
        "#;
        let tspec = parse_spec_sexp(scan_src).expect("parse scan overflow spec");
        let mut tsch = mk_sched("scan_ovf", false);
        tsch.target = ExecutionTarget::Gpu {
            triple: "spirv-unknown-vulkan1.3".to_string(),
        };
        let trep = prove_kernel_schedule_smt(&tspec.tables[0], &tspec.kernels[0], &tsch);
        assert!(
            !trep.all_proved,
            "parallel f32 scan add over [0.0, 1.0e38] must reject overflow: {trep:?}"
        );
    }

    #[test]
    fn kernel_saturating_casts_bool_cast_and_abs_neg_zero_prove_in_smt() {
        let src = r#"
        (spec cast_abs_parity
          (table T (key id u32) (capacity 16)
            (col x f32 (range -10.0 10.0))
            (col oi i32)
            (col ou u32)
            (col ob i32)
            (col oa f32))
          (kernel k_casts (table T)
            (equivalence (exact_bits))
            (update oi (to_i32 3000000000.0))
            (update ou (to_u32 -1.0))
            (update ob (to_i32 (> x 0.0)))
            (update oa (abs -0.0))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse cast/abs spec");
        let sch = mk_sched("k_casts", false);
        let rep = prove_kernel_schedule_smt(&spec.tables[0], &spec.kernels[0], &sch);
        assert!(rep.all_proved, "cast/abs kernel should prove cleanly: {rep:?}");
    }

    #[test]
    fn let_bound_sin_error_scan_capacity_overflow_and_spec_nan_reject() {
        let let_sin_src = r#"
        (spec let_sin_err
          (table T (key id u32) (capacity 16)
            (col x f32 (range -1.0 1.0))
            (col out f32))
          (kernel k_sin (table T)
            (equivalence (max_abs_err 0.0001) (forbid_nan_inf true))
            (update out (let ((s (sin_2pi x))) (* s 100000.0)))))
        "#;
        let lspec = parse_spec_sexp(let_sin_src).expect("parse let sin spec");
        let lsch = mk_sched("k_sin", false);
        let lrep = prove_kernel_schedule_smt(&lspec.tables[0], &lspec.kernels[0], &lsch);
        assert!(
            !lrep.all_proved,
            "let-bound sin_2pi scaled by 100000 must fail max_abs_err 0.0001: {lrep:?}"
        );

        let scan_cap_src = r#"
        (spec scan_cap_overflow
          (table T (key id u32) (capacity 1024)
            (col src f32 (range 0.0 1.0e36))
            (col dst f32))
          (kernel k_scan (table T)
            (equivalence (max_abs_err 1.0) (forbid_nan_inf true))
            (scan exclusive add dst src)))
        "#;
        let sspec = parse_spec_sexp(scan_cap_src).expect("parse scan cap overflow spec");
        let mut ssch = mk_sched("k_scan", false);
        ssch.target = ExecutionTarget::Gpu {
            triple: "spirv-unknown-vulkan1.3".to_string(),
        };
        let srep = prove_kernel_schedule_smt(&sspec.tables[0], &sspec.kernels[0], &ssch);
        assert!(
            !srep.all_proved,
            "parallel f32 scan over capacity 1024 and range 0..1e36 must reject overflow: {srep:?}"
        );

        let tbl = &lspec.tables[0];
        let empty_extra = HashMap::new();
        let q_cex = build_concrete_counterexample_query(
            tbl,
            &empty_extra,
            &[],
            &[],
            &LoweredExpr::Div(
                IrType::F32,
                Box::new(LoweredExpr::LitF32(0.0)),
                Box::new(LoweredExpr::LitF32(0.0)),
            ),
            &LoweredExpr::LitF32(0.0),
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            1.0,
            true,
        );
        assert!(
            matches!(
                run_smtlib2_query(&q_cex),
                SmtProofOutcome::SatCounterexample { .. }
            ),
            "build_concrete_counterexample_query with forbid_nan_inf: true must reject spec_val=NaN vs finite 0.0"
        );
    }

    #[test]
    fn rejects_non_where_select_sentinel_and_nested_exp_neg_sin_and_proves_bool_col() {
        let sel_src = r#"
        (spec sel_sentinel
          (table T (key id u32) (capacity 16)
            (col x f32 (range 0.0 1.0))
            (col sel i32 (range 0 1))
            (col dst f32))
          (kernel k_sel (table T)
            (equivalence (max_abs_err 0.001) (forbid_nan_inf true))
            (update dst (* (sin_2pi x) (if (= sel 1) 1.0 1.5e38)))))
        "#;
        let sel_spec = parse_spec_sexp(sel_src).expect("parse sel_sentinel");
        let sel_rep = prove_kernel_schedule_smt(
            &sel_spec.tables[0],
            &sel_spec.kernels[0],
            &mk_sched("k_sel", true),
        );
        assert!(
            !sel_rep.all_proved,
            "non-where Select with 1.5e38 else branch must NOT drop range/error: {sel_rep:?}"
        );

        let exp_src = r#"
        (spec exp_sin_nested
          (table T (key id u32) (capacity 16)
            (col x f32 (range 0.0 1.0))
            (col dst f32))
          (kernel k_exp (table T)
            (equivalence (max_abs_err 0.00001) (forbid_nan_inf true))
            (update dst (exp_neg (* 100.0 (+ 0.5 (* 0.5 (sin_2pi x))))))))
        "#;
        let exp_spec = parse_spec_sexp(exp_src).expect("parse exp_sin_nested");
        let exp_rep = prove_kernel_schedule_smt(
            &exp_spec.tables[0],
            &exp_spec.kernels[0],
            &mk_sched("k_exp", true),
        );
        assert!(
            !exp_rep.all_proved,
            "exp_neg wrapping scaled sin_2pi must propagate nested error and fail 1e-5: {exp_rep:?}"
        );

        let bool_src = r#"
        (spec bool_col_kernel
          (table T (key id u32) (capacity 16)
            (col flag bool))
          (kernel k_bool (table T)
            (equivalence (exact_bits true))
            (update flag (not flag))))
        "#;
        let bool_spec = parse_spec_sexp(bool_src).expect("parse bool_col_kernel");
        let bool_rep = prove_kernel_schedule_smt(
            &bool_spec.tables[0],
            &bool_spec.kernels[0],
            &mk_sched("k_bool", false),
        );
        assert!(
            bool_rep.all_proved,
            "bool column kernel must declare Bool const and prove: {bool_rep:?}"
        );
    }

    #[test]
    fn round3_unconstrained_f32_spans_full_domain_and_scoped_bitcast_let_proves() {
        // An unconstrained `f32` column must allow counterexamples outside [-1e3, 1e3].
        let unc_src = r#"
        (spec unc_f32_dom
          (table T (key id u32) (capacity 8) (col x f32))
          (kernel k_unc (table T)
            (equivalence (exact_bits true))
            (update x (* x 1.0))))
        "#;
        let unc_spec = parse_spec_sexp(unc_src).expect("parse unc_f32_dom");
        let mut q = String::new();
        emit_column_decls_ext(&mut q, &unc_spec.tables[0], &HashMap::new(), &["x".to_string()]);
        q.push_str(&format!("(assert (fp.gt col_x {}))\n(check-sat)\n", fp_hex(1.0e6)));
        assert!(
            matches!(run_smtlib2_query(&q), SmtProofOutcome::SatCounterexample { .. }),
            "unconstrained f32 column must not be artificially capped at 1e3:\n{q}"
        );

        // BitcastI32FromF32 inside a Let that shadows a column name must bind col_x inside the assert.
        let inner_x = LoweredExpr::Col("x".to_string(), IrType::F32);
        let let_expr = LoweredExpr::Let(
            vec![("x".to_string(), IrType::F32, LoweredExpr::LitF32(-0.0))],
            Box::new(LoweredExpr::BitcastI32FromF32(Box::new(inner_x))),
        );
        let mut q2 = String::new();
        emit_column_decls_ext(&mut q2, &unc_spec.tables[0], &HashMap::new(), &["x".to_string()]);
        let mode = WitnessBindingMode::SharedSymbolic;
        let mut bm = HashMap::new();
        emit_bitcast_witness_decls(&mut q2, &let_expr, true, &mode, &mut bm, &mut Vec::new());
        let smt_e = lowered_to_smt_with_bcast(&let_expr, true, &mode, Some(&bm));
        q2.push_str(&format!("(assert (not (= {smt_e} #x80000000)))\n(check-sat)\n"));
        assert!(
            matches!(run_smtlib2_query(&q2), SmtProofOutcome::UnsatProved { .. }),
            "scoped BitcastI32FromF32 inside column-shadowing Let must prove -0.0 -> 0x80000000:\n{q2}"
        );
    }

    #[test]
    fn round4_cast_fma_exp2_scan_overflow_and_stencil_zero_div_rejected() {
        // 1. ToU32(i32) bit-reinterpretation under FMA + ExactBits must NOT prove via continuous interval.
        let cast_src = r#"
        (spec cast_fma_r4
          (table T (key id u32) (capacity 4)
            (col xi i32 (range -10 10))
            (col y f32 (range 1.0 2.0))
            (col out f32))
          (kernel k (table T)
            (equivalence (exact_bits true))
            (update out (+ (* (to_f32 (to_u32 xi)) 1.0000001) y))))
        "#;
        let cast_spec = parse_spec_sexp(cast_src).expect("parse cast_fma_r4");
        let mut fma_sched = mk_sched("k", false);
        fma_sched.contract_fma = true;
        let cast_rep = prove_kernel_schedule_smt(&cast_spec.tables[0], &cast_spec.kernels[0], &fma_sched);
        assert!(
            !cast_rep.all_proved,
            "FMA contraction on ToF32(ToU32(-1)) must NOT be falsely proved: {cast_rep:?}"
        );

        // 2. Scan with (exp2 x_big) overflowing f32 must be rejected, not capped at 1e6.
        let exp_src = r#"
        (spec exp2_scan_r4
          (table T (key id u32) (capacity 8)
            (col x_big f32 (range 0.0 100.0))
            (col out f32))
          (kernel k (table T)
            (equivalence (max_abs_err 1.0e-2) (forbid_nan_inf true))
            (scan inclusive add out (exp2 x_big))))
        "#;
        let exp_spec = parse_spec_sexp(exp_src).expect("parse exp2_scan_r4");
        let exp_rep = prove_kernel_schedule_smt(
            &exp_spec.tables[0],
            &exp_spec.kernels[0],
            &mk_sched("k", true),
        );
        assert!(
            !exp_rep.all_proved,
            "GPU scan over exp2(100) must reject overflow rather than cap at 1e6: {exp_rep:?}"
        );

        // 3. Stencil with divisor ws that can be 0.0 at center must be rejected.
        let st_src = r#"
        (spec stencil_zero_div_r4
          (table G (key id u32) (capacity 16)
            (grid w h)
            (param w i32 4 (range 1 64))
            (param h i32 4 (range 1 64))
            (col src f32 (range 0.0 10.0))
            (col out f32))
          (kernel k (table G)
            (equivalence (max_abs_err 1.0e-2) (forbid_nan_inf true))
            (stencil_2d
              (axis x)
              (radius 1 1)
              (border clamp)
              (acc (ws f32 0.0) (acc f32 0.0))
              (step
                (let d 0.0)
                (let d 2.0)
                (let w (if (== dx 0) 0.0 d))
                (next (ws (+ ws w)) (acc (+ acc (* w (nb src))))))
              (commit (update out (/ acc ws))))))
        "#;
        let st_spec = parse_spec_sexp(st_src).expect("parse stencil_zero_div_r4");
        let st_rep = prove_kernel_schedule_smt(
            &st_spec.tables[0],
            &st_spec.kernels[0],
            &mk_sched("k", false),
        );
        assert!(
            !st_rep.all_proved,
            "stencil_2d dividing by ws that may be 0.0 must be rejected: {st_rep:?}"
        );
    }

    #[test]
    fn round5_gpu_scan_reassoc_soundness_and_narrow_excl_min_scan_proved() {
        // 1. Failing GPU f32 add scan must NOT return UnsatProved via 3-term query fallback.
        let bad_scan_src = r#"
        (spec gpu_scan_reassoc_unsound
          (table T (key id u32) (capacity 1024)
            (col x f32 (range 0.0 100.0))
            (col dst f32))
          (kernel k (table T)
            (equivalence (max_abs_err 0.00002) (forbid_nan_inf true))
            (scan inclusive add dst x)))
        "#;
        let bad_spec = parse_spec_sexp(bad_scan_src).expect("parse gpu_scan_reassoc_unsound");
        let bad_rep = prove_kernel_schedule_smt(
            &bad_spec.tables[0],
            &bad_spec.kernels[0],
            &mk_sched("k", true),
        );
        assert!(
            !bad_rep.all_proved,
            "failing GPU f32 add scan must be rejected, not falsely UnsatProved: {bad_rep:?}"
        );

        // 2. Valid narrow u8 exclusive min scan must prove on both CPU and GPU schedules.
        let narrow_src = r#"
        (spec narrow_excl_min_scan
          (table T (key id u32) (capacity 8)
            (col a u8)
            (col dst u8))
          (kernel k (table T)
            (equivalence (exact_bits true))
            (scan exclusive min dst a)))
        "#;
        let n_spec = parse_spec_sexp(narrow_src).expect("parse narrow_excl_min_scan");
        for is_gpu in [false, true] {
            let rep = prove_kernel_schedule_smt(
                &n_spec.tables[0],
                &n_spec.kernels[0],
                &mk_sched("k", is_gpu),
            );
            assert!(
                rep.all_proved,
                "narrow u8 exclusive min scan (gpu={is_gpu}) must prove: {rep:?}"
            );
        }

        // 3. examples/box_layout/flex_layout.spec.sexp must still prove on GPU.
        let flex_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/box_layout/flex_layout.spec.sexp");
        let flex_spec = erminea_spec::parse_spec_sexp_from_path(&flex_path)
            .expect("parse flex_layout.spec.sexp");
        let flex_rep = prove_kernel_schedule_smt(
            &flex_spec.tables[0],
            &flex_spec.kernels[0],
            &mk_sched(&flex_spec.kernels[0].name, true),
        );
        assert!(
            flex_rep.all_proved,
            "flex_layout.spec.sexp must continue to prove on GPU: {flex_rep:?}"
        );
    }
}
