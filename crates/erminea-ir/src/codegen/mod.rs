//! `codegen`: Generic typed compiler lowering `SpecModule` + `ScheduleModule` ASTs
//! (`f32`, `i32`, `u32`, `bool`, bitwise masks, `(where ...)` filters, and `add`/`min`/`max`/`count`
//! reductions) into shared `LoweredExpr` trees, register-tiled CPU Vector MLIR, and
//! VGPR-tiled + bank-conflict-free workgroup-SRAM parallel reduction GPU Vulkan 1.3 SPIR-V MLIR.

use crate::sched_ast::{ExecutionTarget, KernelSchedule, ScheduleModule, SinApproxMode};
use crate::PhysicalLayout;
use crate::stencil2d::{
    emit_cpu_stencil2d_plan, emit_gpu_spirv_stencil2d_plan, emit_webgpu_wgsl_stencil2d_kernel,
    lower_stencil2d_for_mlir,
};
use erminea_spec::{
    BinIntOp, Expr, KernelSpec, LogicOp, LookupMode, ParamSpec, ReduceOp, RelOp, ScalarType,
    ScanMode, SpecModule, TableSpec, EXP2_P6_COEFFS, EXP_NEG_LOG2E, EXP_NEG_P5_COEFFS,
    LOG2_MIN_NORM, LOG2_P7_COEFFS, LOG2_SQRT2_MANT_BITS,
};
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrType {
    F32,
    I32,
    U32,
    Bool,
}

impl IrType {
    pub fn from_scalar(s: ScalarType) -> Result<Self, String> {
        match s {
            ScalarType::F32 => Ok(Self::F32),
            ScalarType::I32 | ScalarType::I16 => Ok(Self::I32),
            ScalarType::U32 | ScalarType::U16 | ScalarType::U8 => Ok(Self::U32),
            ScalarType::Bool => Ok(Self::Bool),
            other => Err(format!(
                "unsupported hot kernel scalar type `{other:?}` (supported: f32, i32, u32, i16, u16, u8, bool)"
            )),
        }
    }

    pub fn mlir_scalar(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I32 | Self::U32 => "i32",
            Self::Bool => "i1",
        }
    }

    pub fn mlir_storage_scalar(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I32 | Self::U32 | Self::Bool => "i32",
        }
    }

    pub fn mlir_vec(self, lanes: usize) -> String {
        format!("vector<{lanes}x{}>", self.mlir_scalar())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatCmpPred {
    Oeq,
    Une,
    Olt,
    Ole,
    Ogt,
    Oge,
}

impl FloatCmpPred {
    pub fn from_rel(r: RelOp) -> Self {
        match r {
            RelOp::Eq => Self::Oeq,
            RelOp::Ne => Self::Une,
            RelOp::Lt => Self::Olt,
            RelOp::Le => Self::Ole,
            RelOp::Gt => Self::Ogt,
            RelOp::Ge => Self::Oge,
        }
    }

    pub fn mlir_str(self) -> &'static str {
        match self {
            Self::Oeq => "oeq",
            Self::Une => "une",
            Self::Olt => "olt",
            Self::Ole => "ole",
            Self::Ogt => "ogt",
            Self::Oge => "oge",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntCmpPred {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl IntCmpPred {
    pub fn from_rel(r: RelOp, unsigned: bool) -> Self {
        match (r, unsigned) {
            (RelOp::Eq, _) => Self::Eq,
            (RelOp::Ne, _) => Self::Ne,
            (RelOp::Lt, false) => Self::Slt,
            (RelOp::Le, false) => Self::Sle,
            (RelOp::Gt, false) => Self::Sgt,
            (RelOp::Ge, false) => Self::Sge,
            (RelOp::Lt, true) => Self::Ult,
            (RelOp::Le, true) => Self::Ule,
            (RelOp::Gt, true) => Self::Ugt,
            (RelOp::Ge, true) => Self::Uge,
        }
    }

    pub fn mlir_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        }
    }
}

/// Low-level typed branchless expression IR shared between MLIR emission and SMT `QF_BVFP` lowering.
#[derive(Debug, Clone, PartialEq)]
pub enum LoweredExpr {
    Col(String, IrType),
    RowId(String),
    LitF32(f32),
    LitI32(i32),
    LitU32(u32),
    LitBool(bool),
    Add(IrType, Box<LoweredExpr>, Box<LoweredExpr>),
    Sub(IrType, Box<LoweredExpr>, Box<LoweredExpr>),
    Mul(IrType, Box<LoweredExpr>, Box<LoweredExpr>),
    Div(IrType, Box<LoweredExpr>, Box<LoweredExpr>),
    Neg(IrType, Box<LoweredExpr>),
    Fma(Box<LoweredExpr>, Box<LoweredExpr>, Box<LoweredExpr>),
    BitOp(IrType, BinIntOp, Box<LoweredExpr>, Box<LoweredExpr>),
    CmpFloat(FloatCmpPred, Box<LoweredExpr>, Box<LoweredExpr>),
    CmpInt(IntCmpPred, Box<LoweredExpr>, Box<LoweredExpr>),
    Logic(LogicOp, Box<LoweredExpr>, Box<LoweredExpr>),
    Not(Box<LoweredExpr>),
    Select {
        ty: IrType,
        cond: Box<LoweredExpr>,
        then_e: Box<LoweredExpr>,
        else_e: Box<LoweredExpr>,
        filter_identity: bool,
    },
    Sqrt(Box<LoweredExpr>),
    AbsF32(Box<LoweredExpr>),
    ToF32(Box<LoweredExpr>),
    ToI32(Box<LoweredExpr>),
    ToU32(Box<LoweredExpr>),
    UnpackU8(Box<LoweredExpr>, u8),
    PackU8x4([Box<LoweredExpr>; 4]),
    BitcastF32FromI32(Box<LoweredExpr>),
    BitcastI32FromF32(Box<LoweredExpr>),
    Lookup1d {
        col: String,
        elem_ty: IrType,
        idx: Box<LoweredExpr>,
        mode: LookupMode,
    },
    Lookup2d {
        col: String,
        elem_ty: IrType,
        x: Box<LoweredExpr>,
        y: Box<LoweredExpr>,
        mode: LookupMode,
        width_param: String,
        height_param: String,
    },
    Let(Vec<(String, IrType, LoweredExpr)>, Box<LoweredExpr>),
    /// Compositional SMT witness for `sin_2pi(arg)`.
    SinWitness {
        id: usize,
    },
    /// Compositional SMT witness for `exp_neg(arg)`.
    ExpWitness {
        id: usize,
    },
    /// Compositional SMT witness for `log2(arg)`.
    Log2Witness {
        id: usize,
    },
    /// Compositional SMT witness for `exp2(arg)`.
    Exp2Witness {
        id: usize,
    },
    /// Compositional SMT witness for bounded read-only `lookup` / `lookup_2d`.
    LookupWitness {
        id: usize,
        col: String,
        elem_ty: IrType,
    },
    /// Compositional SMT witness for FMA-contracted product `a * b` inside `a * b + c`.
    FmaMulWitness {
        id: usize,
        a: Box<LoweredExpr>,
        b: Box<LoweredExpr>,
    },
}

#[derive(Debug, Clone)]
pub struct SmtLookupRecord {
    pub col: String,
    pub elem_ty: IrType,
    pub idx_x: LoweredExpr,
    pub idx_y: Option<LoweredExpr>,
    pub mode: LookupMode,
}

#[derive(Debug, Default)]
pub struct SmtWitnessCollector {
    pub sin_args: Vec<LoweredExpr>,
    pub exp_args: Vec<LoweredExpr>,
    pub log2_args: Vec<LoweredExpr>,
    pub exp2_args: Vec<LoweredExpr>,
    pub lookups: Vec<SmtLookupRecord>,
    pub fma_witness_count: usize,
}

impl LoweredExpr {
    pub fn ty(&self) -> IrType {
        match self {
            Self::Col(_, t)
            | Self::Add(t, _, _)
            | Self::Sub(t, _, _)
            | Self::Mul(t, _, _)
            | Self::Div(t, _, _)
            | Self::Neg(t, _)
            | Self::BitOp(t, _, _, _) => *t,
            Self::Select { ty, .. } => *ty,
            Self::Lookup1d { elem_ty, .. }
            | Self::Lookup2d { elem_ty, .. }
            | Self::LookupWitness { elem_ty, .. } => *elem_ty,
            Self::Let(_, body) => body.ty(),
            Self::LitF32(_)
            | Self::Fma(_, _, _)
            | Self::Sqrt(_)
            | Self::AbsF32(_)
            | Self::ToF32(_)
            | Self::BitcastF32FromI32(_)
            | Self::SinWitness { .. }
            | Self::ExpWitness { .. }
            | Self::Log2Witness { .. }
            | Self::Exp2Witness { .. }
            | Self::FmaMulWitness { .. } => IrType::F32,
            Self::LitI32(_) | Self::ToI32(_) | Self::BitcastI32FromF32(_) => IrType::I32,
            Self::RowId(_)
            | Self::LitU32(_)
            | Self::ToU32(_)
            | Self::UnpackU8(_, _)
            | Self::PackU8x4(_) => IrType::U32,
            Self::LitBool(_)
            | Self::CmpFloat(_, _, _)
            | Self::CmpInt(_, _, _)
            | Self::Logic(_, _, _)
            | Self::Not(_) => IrType::Bool,
        }
    }

    /// Counts logical arithmetic/ALU/FMA operations per lane evaluation.
    pub fn flop_count(&self) -> u64 {
        match self {
            Self::Col(_, _)
            | Self::RowId(_)
            | Self::LitF32(_)
            | Self::LitI32(_)
            | Self::LitU32(_)
            | Self::LitBool(_)
            | Self::SinWitness { .. }
            | Self::ExpWitness { .. }
            | Self::Log2Witness { .. }
            | Self::Exp2Witness { .. }
            | Self::LookupWitness { .. }
            | Self::FmaMulWitness { .. } => 0,
            Self::Let(bs, body) => {
                bs.iter().map(|(_, _, e)| e.flop_count()).sum::<u64>() + body.flop_count()
            }
            Self::BitcastF32FromI32(a) | Self::BitcastI32FromF32(a) => a.flop_count(),
            Self::Lookup1d { idx, .. } => 3 + idx.flop_count(),
            Self::Lookup2d { x, y, .. } => 6 + x.flop_count() + y.flop_count(),
            Self::UnpackU8(a, _) => 2 + a.flop_count(),
            Self::PackU8x4(ls) => 10 + ls.iter().map(|l| l.flop_count()).sum::<u64>(),
            Self::Sqrt(a)
            | Self::AbsF32(a)
            | Self::Neg(_, a)
            | Self::Not(a)
            | Self::ToF32(a)
            | Self::ToI32(a)
            | Self::ToU32(a) => 1 + a.flop_count(),
            Self::Add(_, a, b)
            | Self::Sub(_, a, b)
            | Self::Mul(_, a, b)
            | Self::Div(_, a, b)
            | Self::BitOp(_, _, a, b)
            | Self::CmpFloat(_, a, b)
            | Self::CmpInt(_, a, b)
            | Self::Logic(_, a, b) => 1 + a.flop_count() + b.flop_count(),
            Self::Fma(a, b, c) => 2 + a.flop_count() + b.flop_count() + c.flop_count(),
            Self::Select {
                cond,
                then_e,
                else_e,
                ..
            } => 1 + cond.flop_count() + then_e.flop_count() + else_e.flop_count(),
        }
    }
}

/// Expands `fold_sin_arg(x)` mapping `x in [0.0, 1.0]` branchlessly into `z in [-0.5, 0.5]`.
pub fn lower_quadrant_fold(arg: LoweredExpr) -> LoweredExpr {
    let half = LoweredExpr::LitF32(0.5);
    let neg_half = LoweredExpr::LitF32(-0.5);
    let one = LoweredExpr::LitF32(1.0);
    let neg_one = LoweredExpr::LitF32(-1.0);
    let two = LoweredExpr::LitF32(2.0);

    let c1 = LoweredExpr::CmpFloat(
        FloatCmpPred::Oge,
        Box::new(arg.clone()),
        Box::new(half.clone()),
    );
    let x1 = LoweredExpr::Select {
        ty: IrType::F32,
        cond: Box::new(c1),
        then_e: Box::new(LoweredExpr::Sub(
            IrType::F32,
            Box::new(arg.clone()),
            Box::new(one.clone()),
        )),
        else_e: Box::new(arg),
        filter_identity: false,
    };
    let u = LoweredExpr::Mul(IrType::F32, Box::new(two), Box::new(x1));
    let c2 = LoweredExpr::CmpFloat(
        FloatCmpPred::Olt,
        Box::new(u.clone()),
        Box::new(neg_half),
    );
    let inner = LoweredExpr::Select {
        ty: IrType::F32,
        cond: Box::new(c2),
        then_e: Box::new(LoweredExpr::Sub(
            IrType::F32,
            Box::new(neg_one),
            Box::new(u.clone()),
        )),
        else_e: Box::new(u.clone()),
        filter_identity: false,
    };
    let c3 = LoweredExpr::CmpFloat(FloatCmpPred::Ogt, Box::new(u.clone()), Box::new(half));
    LoweredExpr::Select {
        ty: IrType::F32,
        cond: Box::new(c3),
        then_e: Box::new(LoweredExpr::Sub(IrType::F32, Box::new(one), Box::new(u))),
        else_e: Box::new(inner),
        filter_identity: false,
    }
}

pub(super) fn expand_sin2pi_poly(arg: LoweredExpr, mode: SinApproxMode, contract_fma: bool) -> LoweredExpr {
    let z = lower_quadrant_fold(arg);
    let z2 = LoweredExpr::Mul(IrType::F32, Box::new(z.clone()), Box::new(z.clone()));
    let coeffs = mode.coeffs();
    let mut acc = LoweredExpr::LitF32(coeffs[0]);
    for &c in &coeffs[1..] {
        let c_lit = LoweredExpr::LitF32(c);
        acc = if contract_fma {
            LoweredExpr::Fma(Box::new(acc), Box::new(z2.clone()), Box::new(c_lit))
        } else {
            LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::Mul(
                    IrType::F32,
                    Box::new(acc),
                    Box::new(z2.clone()),
                )),
                Box::new(c_lit),
            )
        };
    }
    LoweredExpr::Mul(IrType::F32, Box::new(z), Box::new(acc))
}

pub(super) fn expand_exp_neg_poly(arg: LoweredExpr, contract_fma: bool) -> LoweredExpr {
    let u = make_min_or_max(
        false,
        make_min_or_max(true, arg, LoweredExpr::LitF32(0.0)),
        LoweredExpr::LitF32(87.0),
    );
    let t = LoweredExpr::Mul(
        IrType::F32,
        Box::new(u),
        Box::new(LoweredExpr::LitF32(EXP_NEG_LOG2E)),
    );
    let k = LoweredExpr::ToI32(Box::new(t.clone()));
    let f = LoweredExpr::Sub(
        IrType::F32,
        Box::new(t),
        Box::new(LoweredExpr::ToF32(Box::new(k.clone()))),
    );
    let mut p = LoweredExpr::LitF32(EXP_NEG_P5_COEFFS[5]);
    for i in (0..5).rev() {
        let c = LoweredExpr::LitF32(EXP_NEG_P5_COEFFS[i]);
        p = if contract_fma {
            LoweredExpr::Fma(Box::new(p), Box::new(f.clone()), Box::new(c))
        } else {
            LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::Mul(IrType::F32, Box::new(p), Box::new(f.clone()))),
                Box::new(c),
            )
        };
    }
    let exp_bits = LoweredExpr::BitOp(
        IrType::I32,
        BinIntOp::Shl,
        Box::new(LoweredExpr::Sub(
            IrType::I32,
            Box::new(LoweredExpr::LitI32(127)),
            Box::new(k),
        )),
        Box::new(LoweredExpr::LitI32(23)),
    );
    let scale = LoweredExpr::BitcastF32FromI32(Box::new(exp_bits));
    LoweredExpr::Mul(IrType::F32, Box::new(p), Box::new(scale))
}

pub(super) fn expand_log2_poly(arg: LoweredExpr, contract_fma: bool) -> LoweredExpr {
    let u = make_min_or_max(true, arg, LoweredExpr::LitF32(LOG2_MIN_NORM));
    let bits_i32 = LoweredExpr::BitcastI32FromF32(Box::new(u));
    let bits_u32 = LoweredExpr::ToU32(Box::new(bits_i32));
    let mant = LoweredExpr::BitOp(
        IrType::U32,
        BinIntOp::BitAnd,
        Box::new(bits_u32.clone()),
        Box::new(LoweredExpr::LitU32(0x007f_ffff)),
    );
    let over_cond = LoweredExpr::CmpInt(
        IntCmpPred::Ugt,
        Box::new(mant.clone()),
        Box::new(LoweredExpr::LitU32(LOG2_SQRT2_MANT_BITS)),
    );
    let over_i32 = LoweredExpr::Select {
        ty: IrType::I32,
        cond: Box::new(over_cond.clone()),
        then_e: Box::new(LoweredExpr::LitI32(1)),
        else_e: Box::new(LoweredExpr::LitI32(0)),
        filter_identity: false,
    };
    let raw_exp_u32 = LoweredExpr::BitOp(
        IrType::U32,
        BinIntOp::Shr,
        Box::new(bits_u32),
        Box::new(LoweredExpr::LitU32(23)),
    );
    let e_i32 = LoweredExpr::Add(
        IrType::I32,
        Box::new(LoweredExpr::Sub(
            IrType::I32,
            Box::new(LoweredExpr::ToI32(Box::new(raw_exp_u32))),
            Box::new(LoweredExpr::LitI32(127)),
        )),
        Box::new(over_i32),
    );
    let m_exp_u32 = LoweredExpr::Select {
        ty: IrType::U32,
        cond: Box::new(over_cond),
        then_e: Box::new(LoweredExpr::LitU32(0x3f00_0000)),
        else_e: Box::new(LoweredExpr::LitU32(0x3f80_0000)),
        filter_identity: false,
    };
    let m_bits_i32 = LoweredExpr::ToI32(Box::new(LoweredExpr::BitOp(
        IrType::U32,
        BinIntOp::BitOr,
        Box::new(mant),
        Box::new(m_exp_u32),
    )));
    let m = LoweredExpr::BitcastF32FromI32(Box::new(m_bits_i32));
    let d = LoweredExpr::Sub(IrType::F32, Box::new(m), Box::new(LoweredExpr::LitF32(1.0)));
    let mut p = LoweredExpr::LitF32(LOG2_P7_COEFFS[7]);
    for i in (0..7).rev() {
        let c = LoweredExpr::LitF32(LOG2_P7_COEFFS[i]);
        p = if contract_fma {
            LoweredExpr::Fma(Box::new(p), Box::new(d.clone()), Box::new(c))
        } else {
            LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::Mul(IrType::F32, Box::new(p), Box::new(d.clone()))),
                Box::new(c),
            )
        };
    }
    let ef = LoweredExpr::ToF32(Box::new(e_i32));
    if contract_fma {
        LoweredExpr::Fma(Box::new(d), Box::new(p), Box::new(ef))
    } else {
        LoweredExpr::Add(
            IrType::F32,
            Box::new(LoweredExpr::Mul(IrType::F32, Box::new(d), Box::new(p))),
            Box::new(ef),
        )
    }
}

pub(super) fn expand_exp2_poly(arg: LoweredExpr, contract_fma: bool) -> LoweredExpr {
    let u = make_min_or_max(
        false,
        make_min_or_max(true, arg, LoweredExpr::LitF32(-126.0)),
        LoweredExpr::LitF32(126.0),
    );
    let ti = LoweredExpr::ToI32(Box::new(u.clone()));
    let tif = LoweredExpr::ToF32(Box::new(ti.clone()));
    let gt_u = LoweredExpr::CmpFloat(FloatCmpPred::Ogt, Box::new(tif), Box::new(u.clone()));
    let adj = LoweredExpr::Select {
        ty: IrType::I32,
        cond: Box::new(gt_u),
        then_e: Box::new(LoweredExpr::LitI32(1)),
        else_e: Box::new(LoweredExpr::LitI32(0)),
        filter_identity: false,
    };
    let k = LoweredExpr::Sub(IrType::I32, Box::new(ti), Box::new(adj));
    let f = LoweredExpr::Sub(
        IrType::F32,
        Box::new(u),
        Box::new(LoweredExpr::ToF32(Box::new(k.clone()))),
    );
    let mut p = LoweredExpr::LitF32(EXP2_P6_COEFFS[6]);
    for i in (0..6).rev() {
        let c = LoweredExpr::LitF32(EXP2_P6_COEFFS[i]);
        p = if contract_fma {
            LoweredExpr::Fma(Box::new(p), Box::new(f.clone()), Box::new(c))
        } else {
            LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::Mul(IrType::F32, Box::new(p), Box::new(f.clone()))),
                Box::new(c),
            )
        };
    }
    let exp_bits = LoweredExpr::BitOp(
        IrType::I32,
        BinIntOp::Shl,
        Box::new(LoweredExpr::Add(
            IrType::I32,
            Box::new(k),
            Box::new(LoweredExpr::LitI32(127)),
        )),
        Box::new(LoweredExpr::LitI32(23)),
    );
    let scale = LoweredExpr::BitcastF32FromI32(Box::new(exp_bits));
    LoweredExpr::Mul(IrType::F32, Box::new(p), Box::new(scale))
}

fn join_ir_types(a: Option<IrType>, b: Option<IrType>) -> Option<IrType> {
    match (a, b) {
        (Some(IrType::F32), _) | (_, Some(IrType::F32)) => Some(IrType::F32),
        (Some(ta), _) => Some(ta),
        (None, tb) => tb,
    }
}

pub(super) fn infer_expr_ir_type_ext(
    expr: &Expr,
    table: &TableSpec,
    locals: &HashMap<String, IrType>,
) -> Option<IrType> {
    match expr {
        Expr::Col(c) => locals
            .get(c)
            .copied()
            .or_else(|| {
                table
                    .find_param(c)
                    .and_then(|(_, ps)| IrType::from_scalar(ps.ty).ok())
            })
            .or_else(|| {
                table
                    .find_column(c)
                    .and_then(|cs| IrType::from_scalar(cs.ty).ok())
            })
            .or_else(|| if c == &table.key_name { Some(IrType::U32) } else { None }),
        Expr::Nb(c)
        | Expr::Lookup { col: c, .. }
        | Expr::Lookup2d { col: c, .. } => table
            .find_column(c)
            .and_then(|cs| IrType::from_scalar(cs.ty).ok()),
        Expr::Let(bs, body) => {
            let mut sub = locals.clone();
            for (v, ve) in bs {
                let ty = infer_expr_ir_type_ext(ve, table, &sub).unwrap_or(IrType::I32);
                sub.insert(v.clone(), ty);
            }
            infer_expr_ir_type_ext(body, table, &sub)
        }
        Expr::LitF32(_)
        | Expr::Sin2Pi(_)
        | Expr::ExpNeg(_)
        | Expr::Sqrt(_)
        | Expr::Log2(_)
        | Expr::Exp2(_)
        | Expr::FractUnit(_)
        | Expr::Fma(_, _, _)
        | Expr::ToF32(_) => Some(IrType::F32),
        Expr::Where(_, v) => infer_expr_ir_type_ext(v, table, locals).or(Some(IrType::F32)),
        Expr::ToI32(_) => Some(IrType::I32),
        Expr::ToU32(_) | Expr::UnpackU8(_, _) | Expr::PackU8x4(_) => Some(IrType::U32),
        Expr::LitBool(_) | Expr::Cmp(_, _, _) | Expr::Logic(_, _, _) | Expr::Not(_) => {
            Some(IrType::Bool)
        }
        Expr::LitInt(_) => None,
        Expr::Neg(a) | Expr::Abs(a) => infer_expr_ir_type_ext(a, table, locals),
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Min(a, b)
        | Expr::Max(a, b) => join_ir_types(
            infer_expr_ir_type_ext(a, table, locals),
            infer_expr_ir_type_ext(b, table, locals),
        ),
        Expr::BitOp(_, a, b) => infer_expr_ir_type_ext(a, table, locals)
            .or_else(|| infer_expr_ir_type_ext(b, table, locals)),
        Expr::Clamp(a, b, c) => join_ir_types(
            join_ir_types(
                infer_expr_ir_type_ext(a, table, locals),
                infer_expr_ir_type_ext(b, table, locals),
            ),
            infer_expr_ir_type_ext(c, table, locals),
        ),
        Expr::If(_, t, f) => join_ir_types(
            infer_expr_ir_type_ext(t, table, locals),
            infer_expr_ir_type_ext(f, table, locals),
        ),
    }
}

pub(crate) fn wrap_narrow_store(e: LoweredExpr, decl_ty: ScalarType) -> LoweredExpr {
    match decl_ty {
        ScalarType::U8 => LoweredExpr::BitOp(
            IrType::U32,
            BinIntOp::BitAnd,
            Box::new(coerce_to_type(e, IrType::U32)),
            Box::new(LoweredExpr::LitU32(0xFF)),
        ),
        ScalarType::U16 => LoweredExpr::BitOp(
            IrType::U32,
            BinIntOp::BitAnd,
            Box::new(coerce_to_type(e, IrType::U32)),
            Box::new(LoweredExpr::LitU32(0xFFFF)),
        ),
        ScalarType::I16 => {
            let shifted = LoweredExpr::BitOp(
                IrType::I32,
                BinIntOp::Shl,
                Box::new(coerce_to_type(e, IrType::I32)),
                Box::new(LoweredExpr::LitI32(16)),
            );
            LoweredExpr::BitOp(
                IrType::I32,
                BinIntOp::Shr,
                Box::new(shifted),
                Box::new(LoweredExpr::LitI32(16)),
            )
        }
        _ => e,
    }
}

pub(crate) fn coerce_to_type(e: LoweredExpr, target: IrType) -> LoweredExpr {
    let cur = e.ty();
    if cur == target {
        return e;
    }
    match (cur, target) {
        (IrType::I32, IrType::U32) => match e {
            LoweredExpr::LitI32(v) => LoweredExpr::LitU32(v as u32),
            other => LoweredExpr::ToU32(Box::new(other)),
        },
        (IrType::U32, IrType::I32) => match e {
            LoweredExpr::LitU32(v) => LoweredExpr::LitI32(v as i32),
            other => LoweredExpr::ToI32(Box::new(other)),
        },
        (IrType::I32 | IrType::U32, IrType::F32) => LoweredExpr::ToF32(Box::new(e)),
        (IrType::Bool, IrType::F32) => LoweredExpr::Select {
            ty: IrType::F32,
            cond: Box::new(e),
            then_e: Box::new(LoweredExpr::LitF32(1.0)),
            else_e: Box::new(LoweredExpr::LitF32(0.0)),
            filter_identity: false,
        },
        (IrType::Bool, IrType::I32) => LoweredExpr::ToI32(Box::new(e)),
        (IrType::Bool, IrType::U32) => LoweredExpr::ToU32(Box::new(e)),
        (IrType::F32, IrType::I32) => LoweredExpr::ToI32(Box::new(e)),
        (IrType::F32, IrType::U32) => LoweredExpr::ToU32(Box::new(e)),
        _ => e,
    }
}

pub(super) fn make_cmp(op: RelOp, lhs: LoweredExpr, rhs: LoweredExpr) -> LoweredExpr {
    let common_ty = match (lhs.ty(), rhs.ty()) {
        (IrType::F32, _) | (_, IrType::F32) => IrType::F32,
        (IrType::U32, _) => IrType::U32,
        _ => IrType::I32,
    };
    let l = coerce_to_type(lhs, common_ty);
    let r = coerce_to_type(rhs, common_ty);
    match common_ty {
        IrType::F32 => LoweredExpr::CmpFloat(FloatCmpPred::from_rel(op), Box::new(l), Box::new(r)),
        IrType::U32 => {
            LoweredExpr::CmpInt(IntCmpPred::from_rel(op, true), Box::new(l), Box::new(r))
        }
        _ => LoweredExpr::CmpInt(IntCmpPred::from_rel(op, false), Box::new(l), Box::new(r)),
    }
}

pub(super) fn make_min_or_max(is_max: bool, lhs: LoweredExpr, rhs: LoweredExpr) -> LoweredExpr {
    let ty = lhs.ty();
    let rhs = coerce_to_type(rhs, ty);
    let rel = if is_max { RelOp::Gt } else { RelOp::Lt };
    let cmp = make_cmp(rel, lhs.clone(), rhs.clone());
    LoweredExpr::Select {
        ty,
        cond: Box::new(cmp),
        then_e: Box::new(lhs),
        else_e: Box::new(rhs),
        filter_identity: false,
    }
}

pub(super) struct LowerCtx<'a> {
    table: &'a TableSpec,
    contract_fma: bool,
    sin_approx: SinApproxMode,
    reduce_identity: f32,
    monoid_op: Option<ReduceOp>,
    locals: HashMap<String, IrType>,
    active_lets: Vec<(String, IrType, LoweredExpr)>,
    allow_nb: bool,
    smt_mode: Option<&'a mut SmtWitnessCollector>,
    expr_depth: usize,
}

impl<'a> LowerCtx<'a> {
    pub(super) fn infer_ty(&self, expr: &Expr) -> Option<IrType> {
        infer_expr_ir_type_ext(expr, self.table, &self.locals)
    }

    pub(super) fn collect_free_cols(e: &LoweredExpr, used: &mut std::collections::HashSet<String>) {
        match e {
            LoweredExpr::Col(n, _) => {
                used.insert(n.clone());
            }
            LoweredExpr::Let(bs, body) => {
                let mut sub = std::collections::HashSet::new();
                Self::collect_free_cols(body, &mut sub);
                for (v, _, ve) in bs.iter().rev() {
                    sub.remove(v);
                    Self::collect_free_cols(ve, &mut sub);
                }
                used.extend(sub);
            }
            LoweredExpr::Lookup1d { col, idx, .. } => {
                used.insert(col.clone());
                Self::collect_free_cols(idx, used);
            }
            LoweredExpr::Lookup2d { col, x, y, .. } => {
                used.insert(col.clone());
                Self::collect_free_cols(x, used);
                Self::collect_free_cols(y, used);
            }
            LoweredExpr::LookupWitness { col, .. } => {
                used.insert(col.clone());
            }
            LoweredExpr::Sqrt(a)
            | LoweredExpr::AbsF32(a)
            | LoweredExpr::Neg(_, a)
            | LoweredExpr::Not(a)
            | LoweredExpr::ToF32(a)
            | LoweredExpr::ToI32(a)
            | LoweredExpr::ToU32(a)
            | LoweredExpr::UnpackU8(a, _)
            | LoweredExpr::BitcastF32FromI32(a)
            | LoweredExpr::BitcastI32FromF32(a) => Self::collect_free_cols(a, used),
            LoweredExpr::PackU8x4(ls) => {
                for l in ls {
                    Self::collect_free_cols(l, used);
                }
            }
            LoweredExpr::Add(_, a, b)
            | LoweredExpr::Sub(_, a, b)
            | LoweredExpr::Mul(_, a, b)
            | LoweredExpr::Div(_, a, b)
            | LoweredExpr::BitOp(_, _, a, b)
            | LoweredExpr::CmpFloat(_, a, b)
            | LoweredExpr::CmpInt(_, a, b)
            | LoweredExpr::Logic(_, a, b)
            | LoweredExpr::FmaMulWitness { a, b, .. } => {
                Self::collect_free_cols(a, used);
                Self::collect_free_cols(b, used);
            }
            LoweredExpr::Fma(a, b, c) => {
                Self::collect_free_cols(a, used);
                Self::collect_free_cols(b, used);
                Self::collect_free_cols(c, used);
            }
            LoweredExpr::Select {
                cond,
                then_e,
                else_e,
                ..
            } => {
                Self::collect_free_cols(cond, used);
                Self::collect_free_cols(then_e, used);
                Self::collect_free_cols(else_e, used);
            }
            _ => {}
        }
    }

    pub(super) fn wrap_active_lets_slice(
        active_lets: &[(String, IrType, LoweredExpr)],
        e: LoweredExpr,
    ) -> LoweredExpr {
        if active_lets.is_empty() {
            return e;
        }
        let mut needed = std::collections::HashSet::new();
        Self::collect_free_cols(&e, &mut needed);
        let mut kept = Vec::new();
        for (v, ty, ve) in active_lets.iter().rev() {
            if needed.remove(v) {
                Self::collect_free_cols(ve, &mut needed);
                kept.push((v.clone(), *ty, ve.clone()));
            }
        }
        if kept.is_empty() {
            e
        } else {
            kept.reverse();
            LoweredExpr::Let(kept, Box::new(e))
        }
    }

    pub(super) fn lower(&mut self, expr: &Expr, hint: Option<IrType>) -> Result<LoweredExpr, String> {
        let prev_depth = self.expr_depth;
        self.expr_depth = prev_depth + 1;
        let res = self.lower_inner(expr, hint, prev_depth);
        self.expr_depth = prev_depth;
        res
    }

    fn lower_inner(&mut self, expr: &Expr, hint: Option<IrType>, current_depth: usize) -> Result<LoweredExpr, String> {
        match expr {
            Expr::Col(name) => {
                if let Some(&lty) = self.locals.get(name) {
                    return Ok(LoweredExpr::Col(name.clone(), lty));
                }
                if let Some((_, ps)) = self.table.find_param(name) {
                    let ty = IrType::from_scalar(ps.ty)?;
                    return Ok(LoweredExpr::Col(name.clone(), ty));
                }
                if let Some(col) = self.table.find_column(name) {
                    let ty = IrType::from_scalar(col.ty)?;
                    return Ok(LoweredExpr::Col(name.clone(), ty));
                }
                if name == &self.table.key_name {
                    return Ok(LoweredExpr::RowId(name.clone()));
                }
                Err(format!("unknown column `{name}`"))
            }
            Expr::Nb(name) => {
                if !self.allow_nb {
                    return Err(format!(
                        "`(nb {name})` is only allowed inside `(stencil_2d ...)` step expressions"
                    ));
                }
                let col = self
                    .table
                    .find_column(name)
                    .ok_or_else(|| format!("unknown neighbor column `{name}`"))?;
                let ty = IrType::from_scalar(col.ty)?;
                Ok(LoweredExpr::Col(format!("__nb__{name}"), ty))
            }
            Expr::Let(bindings, body) => {
                let saved = self.locals.clone();
                let saved_active_len = self.active_lets.len();
                let mut lowered_bs = Vec::with_capacity(bindings.len());
                for (var, val_e) in bindings {
                    let vty = self.infer_ty(val_e).unwrap_or(IrType::I32);
                    let lv = coerce_to_type(self.lower(val_e, Some(vty))?, vty);
                    self.locals.insert(var.clone(), vty);
                    self.active_lets.push((var.clone(), vty, lv.clone()));
                    lowered_bs.push((var.clone(), vty, lv));
                }
                let lb = self.lower(body, hint)?;
                self.active_lets.truncate(saved_active_len);
                self.locals = saved;
                Ok(LoweredExpr::Let(lowered_bs, Box::new(lb)))
            }
            Expr::LitF32(v) => Ok(LoweredExpr::LitF32(*v)),
            Expr::LitBool(b) => Ok(LoweredExpr::LitBool(*b)),
            Expr::LitInt(iv) => match hint {
                Some(IrType::F32) => Ok(LoweredExpr::LitF32(*iv as f32)),
                Some(IrType::U32) => Ok(LoweredExpr::LitU32(*iv as u32)),
                _ => Ok(LoweredExpr::LitI32(*iv as i32)),
            },
            Expr::Add(a, b) => {
                let h = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                let lb = coerce_to_type(self.lower(b, Some(h))?, h);
                if h == IrType::F32 && self.contract_fma {
                    if let LoweredExpr::Mul(IrType::F32, ma, mb) = la {
                        return Ok(self.finish_contracted_fma(*ma, *mb, lb));
                    }
                    if let LoweredExpr::Mul(IrType::F32, ma, mb) = lb {
                        return Ok(self.finish_contracted_fma(*ma, *mb, la));
                    }
                }
                Ok(LoweredExpr::Add(h, Box::new(la), Box::new(lb)))
            }
            Expr::Sub(a, b) => {
                let h = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                let lb = coerce_to_type(self.lower(b, Some(h))?, h);
                Ok(LoweredExpr::Sub(h, Box::new(la), Box::new(lb)))
            }
            Expr::Mul(a, b) => {
                let h = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                let lb = coerce_to_type(self.lower(b, Some(h))?, h);
                Ok(LoweredExpr::Mul(h, Box::new(la), Box::new(lb)))
            }
            Expr::Div(a, b) => {
                let h = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                let lb = coerce_to_type(self.lower(b, Some(h))?, h);
                Ok(LoweredExpr::Div(h, Box::new(la), Box::new(lb)))
            }
            Expr::Neg(a) => {
                let h = self.infer_ty(a)
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                Ok(LoweredExpr::Neg(h, Box::new(la)))
            }
            Expr::Abs(a) => {
                let h = self.infer_ty(a)
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                if h == IrType::U32 {
                    return Ok(la);
                }
                if h == IrType::F32 {
                    return Ok(LoweredExpr::AbsF32(Box::new(la)));
                }
                let zero = LoweredExpr::LitI32(0);
                let is_neg = make_cmp(RelOp::Lt, la.clone(), zero);
                let neg_la = LoweredExpr::Neg(h, Box::new(la.clone()));
                Ok(LoweredExpr::Select {
                    ty: h,
                    cond: Box::new(is_neg),
                    then_e: Box::new(neg_la),
                    else_e: Box::new(la),
                    filter_identity: false,
                })
            }
            Expr::Min(a, b) => {
                let h = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                let lb = coerce_to_type(self.lower(b, Some(h))?, h);
                Ok(make_min_or_max(false, la, lb))
            }
            Expr::Max(a, b) => {
                let h = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let la = coerce_to_type(self.lower(a, Some(h))?, h);
                let lb = coerce_to_type(self.lower(b, Some(h))?, h);
                Ok(make_min_or_max(true, la, lb))
            }
            Expr::Clamp(x, lo, hi) => {
                let h = join_ir_types(
                    join_ir_types(self.infer_ty(x), self.infer_ty(lo)),
                    self.infer_ty(hi),
                )
                .or(hint)
                .unwrap_or(IrType::I32);
                let lx = coerce_to_type(self.lower(x, Some(h))?, h);
                let llo = coerce_to_type(self.lower(lo, Some(h))?, h);
                let lhi = coerce_to_type(self.lower(hi, Some(h))?, h);
                let raised = make_min_or_max(true, lx, llo);
                Ok(make_min_or_max(false, raised, lhi))
            }
            Expr::Fma(a, b, c) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                let lb = coerce_to_type(self.lower(b, Some(IrType::F32))?, IrType::F32);
                let lc = coerce_to_type(self.lower(c, Some(IrType::F32))?, IrType::F32);
                Ok(LoweredExpr::Fma(Box::new(la), Box::new(lb), Box::new(lc)))
            }
            Expr::Sin2Pi(a) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                if let Some(wc) = self.smt_mode.as_mut() {
                    let wrapped = Self::wrap_active_lets_slice(&self.active_lets, la);
                    let id = wc.sin_args.len();
                    wc.sin_args.push(wrapped);
                    Ok(LoweredExpr::SinWitness { id })
                } else {
                    Ok(expand_sin2pi_poly(la, self.sin_approx, self.contract_fma))
                }
            }
            Expr::ExpNeg(a) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                if let Some(wc) = self.smt_mode.as_mut() {
                    let wrapped = Self::wrap_active_lets_slice(&self.active_lets, la);
                    let id = wc.exp_args.len();
                    wc.exp_args.push(wrapped);
                    Ok(LoweredExpr::ExpWitness { id })
                } else {
                    Ok(expand_exp_neg_poly(la, self.contract_fma))
                }
            }
            Expr::Sqrt(a) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                let guarded = make_min_or_max(true, la, LoweredExpr::LitF32(0.0));
                Ok(LoweredExpr::Sqrt(Box::new(guarded)))
            }
            Expr::Log2(a) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                if let Some(wc) = self.smt_mode.as_mut() {
                    let wrapped = Self::wrap_active_lets_slice(&self.active_lets, la);
                    let id = wc.log2_args.len();
                    wc.log2_args.push(wrapped);
                    Ok(LoweredExpr::Log2Witness { id })
                } else {
                    Ok(expand_log2_poly(la, self.contract_fma))
                }
            }
            Expr::Exp2(a) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                if let Some(wc) = self.smt_mode.as_mut() {
                    let wrapped = Self::wrap_active_lets_slice(&self.active_lets, la);
                    let id = wc.exp2_args.len();
                    wc.exp2_args.push(wrapped);
                    Ok(LoweredExpr::Exp2Witness { id })
                } else {
                    Ok(expand_exp2_poly(la, self.contract_fma))
                }
            }
            Expr::Lookup { col, idx, mode } => {
                let cs = self
                    .table
                    .find_column(col)
                    .ok_or_else(|| format!("unknown lookup column `{col}`"))?;
                let elem_ty = IrType::from_scalar(cs.ty)?;
                let lidx = coerce_to_type(self.lower(idx, Some(IrType::I32))?, IrType::I32);
                if let Some(wc) = self.smt_mode.as_mut() {
                    let wrapped_idx = Self::wrap_active_lets_slice(&self.active_lets, lidx);
                    let id = wc.lookups.len();
                    wc.lookups.push(SmtLookupRecord {
                        col: col.clone(),
                        elem_ty,
                        idx_x: wrapped_idx,
                        idx_y: None,
                        mode: *mode,
                    });
                    Ok(LoweredExpr::LookupWitness {
                        id,
                        col: col.clone(),
                        elem_ty,
                    })
                } else {
                    Ok(LoweredExpr::Lookup1d {
                        col: col.clone(),
                        elem_ty,
                        idx: Box::new(lidx),
                        mode: *mode,
                    })
                }
            }
            Expr::Lookup2d { col, x, y, mode } => {
                let cs = self
                    .table
                    .find_column(col)
                    .ok_or_else(|| format!("unknown lookup_2d column `{col}`"))?;
                let elem_ty = IrType::from_scalar(cs.ty)?;
                let (ref wp, ref hp) = self.table.grid_2d.as_ref().ok_or_else(|| {
                    format!(
                        "`(lookup_2d {col} ...)` requires `(grid <w> <h>)` on table `{}`",
                        self.table.name
                    )
                })?;
                let width_param = wp.clone();
                let height_param = hp.clone();
                let lx = coerce_to_type(self.lower(x, Some(IrType::I32))?, IrType::I32);
                let ly = coerce_to_type(self.lower(y, Some(IrType::I32))?, IrType::I32);
                if let Some(wc) = self.smt_mode.as_mut() {
                    let wx = Self::wrap_active_lets_slice(&self.active_lets, lx);
                    let wy = Self::wrap_active_lets_slice(&self.active_lets, ly);
                    let id = wc.lookups.len();
                    wc.lookups.push(SmtLookupRecord {
                        col: col.clone(),
                        elem_ty,
                        idx_x: wx,
                        idx_y: Some(wy),
                        mode: *mode,
                    });
                    Ok(LoweredExpr::LookupWitness {
                        id,
                        col: col.clone(),
                        elem_ty,
                    })
                } else {
                    Ok(LoweredExpr::Lookup2d {
                        col: col.clone(),
                        elem_ty,
                        x: Box::new(lx),
                        y: Box::new(ly),
                        mode: *mode,
                        width_param,
                        height_param,
                    })
                }
            }
            Expr::FractUnit(a) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::F32))?, IrType::F32);
                let one = LoweredExpr::LitF32(1.0);
                let cmp = LoweredExpr::CmpFloat(
                    FloatCmpPred::Oge,
                    Box::new(la.clone()),
                    Box::new(one.clone()),
                );
                Ok(LoweredExpr::Select {
                    ty: IrType::F32,
                    cond: Box::new(cmp),
                    then_e: Box::new(LoweredExpr::Sub(
                        IrType::F32,
                        Box::new(la.clone()),
                        Box::new(one),
                    )),
                    else_e: Box::new(la),
                    filter_identity: false,
                })
            }
            Expr::BitOp(op, a, b) => {
                let h = self.infer_ty(a)
                    .or_else(|| self.infer_ty(b))
                    .or(hint)
                    .unwrap_or(IrType::U32);
                let int_ty = if h == IrType::I32 {
                    IrType::I32
                } else {
                    IrType::U32
                };
                let la = coerce_to_type(self.lower(a, Some(int_ty))?, int_ty);
                let mut lb = coerce_to_type(self.lower(b, Some(int_ty))?, int_ty);
                if matches!(op, BinIntOp::Shl | BinIntOp::Shr) {
                    let mask31 = if int_ty == IrType::I32 {
                        LoweredExpr::LitI32(31)
                    } else {
                        LoweredExpr::LitU32(31)
                    };
                    lb = LoweredExpr::BitOp(int_ty, BinIntOp::BitAnd, Box::new(lb), Box::new(mask31));
                }
                Ok(LoweredExpr::BitOp(int_ty, *op, Box::new(la), Box::new(lb)))
            }
            Expr::Cmp(op, a, b) => {
                let ch = join_ir_types(self.infer_ty(a), self.infer_ty(b))
                    .unwrap_or(IrType::I32);
                let la = self.lower(a, Some(ch))?;
                let lb = self.lower(b, Some(ch))?;
                Ok(make_cmp(*op, la, lb))
            }
            Expr::Logic(op, a, b) => {
                let la = self.lower(a, Some(IrType::Bool))?;
                let lb = self.lower(b, Some(IrType::Bool))?;
                Ok(LoweredExpr::Logic(*op, Box::new(la), Box::new(lb)))
            }
            Expr::Not(a) => {
                let la = self.lower(a, Some(IrType::Bool))?;
                Ok(LoweredExpr::Not(Box::new(la)))
            }
            Expr::If(c, t, f) => {
                let vh = join_ir_types(self.infer_ty(t), self.infer_ty(f))
                    .or(hint)
                    .unwrap_or(IrType::I32);
                let lc = self.lower(c, Some(IrType::Bool))?;
                let lt = coerce_to_type(self.lower(t, Some(vh))?, vh);
                let lf = coerce_to_type(self.lower(f, Some(vh))?, vh);
                Ok(LoweredExpr::Select {
                    ty: vh,
                    cond: Box::new(lc),
                    then_e: Box::new(lt),
                    else_e: Box::new(lf),
                    filter_identity: false,
                })
            }
            Expr::Where(c, v) => {
                let lc = self.lower(c, Some(IrType::Bool))?;
                let target_ty = hint
                    .filter(|t| *t != IrType::Bool)
                    .or_else(|| self.infer_ty(v))
                    .unwrap_or(IrType::F32);
                let lv = coerce_to_type(self.lower(v, Some(target_ty))?, target_ty);
                let else_lit = match target_ty {
                    IrType::F32 => LoweredExpr::LitF32(
                        self.monoid_op
                            .map(|op| op.identity_f32())
                            .unwrap_or(self.reduce_identity),
                    ),
                    IrType::I32 => LoweredExpr::LitI32(
                        self.monoid_op.unwrap_or(ReduceOp::Add).identity_i32(),
                    ),
                    IrType::U32 => LoweredExpr::LitU32(
                        self.monoid_op.unwrap_or(ReduceOp::Add).identity_u32(),
                    ),
                    IrType::Bool => LoweredExpr::LitBool(false),
                };
                let is_filter_ident = current_depth == 0
                    && matches!(self.monoid_op, Some(ReduceOp::Min | ReduceOp::Max));
                Ok(LoweredExpr::Select {
                    ty: target_ty,
                    cond: Box::new(lc),
                    then_e: Box::new(lv),
                    else_e: Box::new(else_lit),
                    filter_identity: is_filter_ident,
                })
            }
            Expr::ToF32(a) => {
                let la = self.lower(a, None)?;
                Ok(coerce_to_type(la, IrType::F32))
            }
            Expr::ToI32(a) => {
                let la = self.lower(a, None)?;
                Ok(coerce_to_type(la, IrType::I32))
            }
            Expr::ToU32(a) => {
                let la = self.lower(a, None)?;
                Ok(coerce_to_type(la, IrType::U32))
            }
            Expr::UnpackU8(a, lane) => {
                let la = coerce_to_type(self.lower(a, Some(IrType::U32))?, IrType::U32);
                Ok(LoweredExpr::UnpackU8(Box::new(la), lane & 3))
            }
            Expr::PackU8x4([r, g, b, a]) => {
                let lr = coerce_to_type(self.lower(r, Some(IrType::U32))?, IrType::U32);
                let lg = coerce_to_type(self.lower(g, Some(IrType::U32))?, IrType::U32);
                let lb = coerce_to_type(self.lower(b, Some(IrType::U32))?, IrType::U32);
                let la = coerce_to_type(self.lower(a, Some(IrType::U32))?, IrType::U32);
                Ok(LoweredExpr::PackU8x4([
                    Box::new(lr),
                    Box::new(lg),
                    Box::new(lb),
                    Box::new(la),
                ]))
            }
        }
    }

    pub(super) fn finish_contracted_fma(
        &mut self,
        a: LoweredExpr,
        b: LoweredExpr,
        c: LoweredExpr,
    ) -> LoweredExpr {
        if let Some(ref mut wc) = self.smt_mode {
            let id = wc.fma_witness_count;
            wc.fma_witness_count += 1;
            LoweredExpr::Add(
                IrType::F32,
                Box::new(LoweredExpr::FmaMulWitness {
                    id,
                    a: Box::new(a),
                    b: Box::new(b),
                }),
                Box::new(c),
            )
        } else {
            LoweredExpr::Fma(Box::new(a), Box::new(b), Box::new(c))
        }
    }
}

/// Concrete typed lowering with explicit monoid operator (`f32` / `i32` / `u32` `(where ...)` support).
pub(crate) fn lower_expr_with_locals_for_mlir(
    table: &TableSpec,
    expr: &Expr,
    expected_ty: Option<IrType>,
    contract_fma: bool,
    sin_approx: SinApproxMode,
    locals: &HashMap<String, IrType>,
    allow_nb: bool,
) -> Result<LoweredExpr, String> {
    let mut ctx = LowerCtx {
        table,
        contract_fma,
        sin_approx,
        reduce_identity: 0.0,
        monoid_op: None,
        locals: locals.clone(),
        active_lets: Vec::new(),
        allow_nb,
        smt_mode: None,
        expr_depth: 0,
    };
    let e = ctx.lower(expr, expected_ty)?;
    Ok(match expected_ty {
        Some(ty) => coerce_to_type(e, ty),
        None => e,
    })
}

pub fn lower_typed_expr_with_monoid_for_mlir(
    table: &TableSpec,
    expr: &Expr,
    expected_ty: IrType,
    contract_fma: bool,
    sin_approx: SinApproxMode,
    reduce_identity: f32,
    monoid_op: Option<ReduceOp>,
) -> Result<LoweredExpr, String> {
    let mut ctx = LowerCtx {
        table,
        contract_fma,
        sin_approx,
        reduce_identity,
        monoid_op,
        locals: HashMap::new(),
        active_lets: Vec::new(),
        allow_nb: false,
        smt_mode: None,
        expr_depth: 0,
    };
    let e = ctx.lower(expr, Some(expected_ty))?;
    Ok(coerce_to_type(e, expected_ty))
}

/// Concrete typed lowering used for CPU/GPU MLIR generation.
pub fn lower_typed_expr_for_mlir(
    table: &TableSpec,
    expr: &Expr,
    expected_ty: IrType,
    contract_fma: bool,
    sin_approx: SinApproxMode,
    reduce_identity: f32,
) -> Result<LoweredExpr, String> {
    lower_typed_expr_with_monoid_for_mlir(
        table,
        expr,
        expected_ty,
        contract_fma,
        sin_approx,
        reduce_identity,
        None,
    )
}

/// Compositional typed lowering collecting all transcendental, lookup, and FMA witnesses for `Bitwuzla`.
#[allow(clippy::too_many_arguments)]
pub fn lower_typed_expr_with_witnesses_for_smt(
    table: &TableSpec,
    expr: &Expr,
    expected_ty: IrType,
    contract_fma: bool,
    reduce_identity: f32,
    monoid_op: Option<ReduceOp>,
    locals: &HashMap<String, IrType>,
    allow_nb: bool,
    witnesses: &mut SmtWitnessCollector,
) -> Result<LoweredExpr, String> {
    let mut ctx = LowerCtx {
        table,
        contract_fma,
        sin_approx: SinApproxMode::ChebyshevDeg7Fma,
        reduce_identity,
        monoid_op,
        locals: locals.clone(),
        active_lets: Vec::new(),
        allow_nb,
        smt_mode: Some(witnesses),
        expr_depth: 0,
    };
    let e = ctx.lower(expr, Some(expected_ty))?;
    Ok(coerce_to_type(e, expected_ty))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HotColPlan {
    pub name: String,
    pub ty: ScalarType,
    pub ir_ty: IrType,
    pub mutated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledKernelPlan {
    pub spec_name: String,
    pub schedule_name: String,
    pub kernel_name: String,
    pub entry_symbol: String,
    pub target: ExecutionTarget,
    pub reduce_op: Option<ReduceOp>,
    pub extra_reduce_ops: Vec<ReduceOp>,
    pub capacity: usize,
    pub tile_steps: usize,
    pub simd_lanes: usize,
    pub gpu_workgroup_size: usize,
    pub gpu_num_workgroups: usize,
    pub stage_workgroup_shared: bool,
    pub gpu_tree_reduce: bool,
    pub gpu_single_workgroup: bool,
    pub device_local_vram: bool,
    pub hot_columns: Vec<HotColPlan>,
    pub num_params: usize,
    pub output_elems_per_step: usize,
    pub output_buffer_len: usize,
    pub flops_per_call: u64,
    pub bytes_per_call: u64,
    pub working_set_bytes: u64,
    pub mlir_source: String,
}

impl CompiledKernelPlan {
    pub fn all_reduce_ops(&self) -> Vec<ReduceOp> {
        let mut out =
            Vec::with_capacity(usize::from(self.reduce_op.is_some()) + self.extra_reduce_ops.len());
        if let Some(op) = self.reduce_op {
            out.push(op);
        }
        out.extend_from_slice(&self.extra_reduce_ops);
        out
    }

    pub fn num_reduces(&self) -> usize {
        usize::from(self.reduce_op.is_some()) + self.extra_reduce_ops.len()
    }
}

pub(crate) fn fmt_mlir_f32(v: f32) -> String {
    format!("{v:.9e}")
}

pub(crate) struct SsaEmitter {
    pub(crate) next_id: usize,
    pub(crate) prefix: String,
    pub(crate) lanes: Option<usize>,
    pub(crate) indent: String,
    pub(crate) cap_dim: String,
    pub(crate) is_spirv_storage: bool,
    pub(crate) row_idx_reg: String,
    pub(crate) buf: String,
}

impl SsaEmitter {
    pub(crate) fn new_vector(lanes: usize, indent: &str) -> Self {
        Self {
            next_id: 0,
            prefix: String::new(),
            lanes: Some(lanes),
            indent: indent.to_string(),
            cap_dim: "?".to_string(),
            is_spirv_storage: false,
            row_idx_reg: "%idx".to_string(),
            buf: String::new(),
        }
    }

    pub(crate) fn new_scalar(indent: &str) -> Self {
        Self {
            next_id: 0,
            prefix: String::new(),
            lanes: None,
            indent: indent.to_string(),
            cap_dim: "?".to_string(),
            is_spirv_storage: false,
            row_idx_reg: "%idx".to_string(),
            buf: String::new(),
        }
    }

    pub(crate) fn set_memref_ctx(&mut self, cap_dim: &str, is_spirv_storage: bool) {
        self.cap_dim = cap_dim.to_string();
        self.is_spirv_storage = is_spirv_storage;
    }

    pub(crate) fn set_row_idx(&mut self, reg: &str) {
        self.row_idx_reg = reg.to_string();
    }

    pub(crate) fn set_prefix(&mut self, p: &str) {
        self.prefix = p.to_string();
    }

    fn emit_i32_select(&mut self, cond: &str, then_v: &str, else_v: &str) -> String {
        let reg = self.fresh("lsel_");
        let val_ty = self.mlir_ty(IrType::I32);
        if self.lanes.is_some() {
            let cond_ty = self.mlir_ty(IrType::Bool);
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.select {cond}, {then_v}, {else_v} : {cond_ty}, {val_ty}",
                self.indent
            );
        } else {
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.select {cond}, {then_v}, {else_v} : {val_ty}",
                self.indent
            );
        }
        reg
    }

    pub(super) fn emit_positive_dim(&mut self, dim_scalar_i32: &str) -> String {
        let one_s = self.fresh("d1s_");
        let lt1_s = self.fresh("dlt1_");
        let safe_s = self.fresh("dsafe_");
        let _ = writeln!(self.buf, "{}{one_s} = arith.constant 1 : i32", self.indent);
        let _ = writeln!(
            self.buf,
            "{}{lt1_s} = arith.cmpi slt, {dim_scalar_i32}, {one_s} : i32",
            self.indent
        );
        let _ = writeln!(
            self.buf,
            "{}{safe_s} = arith.select {lt1_s}, {one_s}, {dim_scalar_i32} : i32",
            self.indent
        );
        if let Some(l) = self.lanes {
            let vreg = self.fresh("dv_");
            let _ = writeln!(
                self.buf,
                "{}{vreg} = vector.broadcast {safe_s} : i32 to vector<{l}xi32>",
                self.indent
            );
            vreg
        } else {
            safe_s
        }
    }

    pub(crate) fn emit_bounded_coord(&mut self, coord_reg: &str, dim_reg: &str, mode: LookupMode) -> String {
        let ity = self.mlir_ty(IrType::I32);
        let z0 = self.emit_int_const(0);
        let c1 = self.emit_int_const(1);
        let dm1 = self.fresh("ldm1_");
        let _ = writeln!(
            self.buf,
            "{}{dm1} = arith.subi {dim_reg}, {c1} : {ity}",
            self.indent
        );

        match mode {
            LookupMode::Wrap => {
                let rem = self.fresh("lrem_");
                let neg = self.fresh("lneg_");
                let wrp = self.fresh("lwrp_");
                let _ = writeln!(
                    self.buf,
                    "{}{rem} = arith.remsi {coord_reg}, {dim_reg} : {ity}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{neg} = arith.cmpi slt, {rem}, {z0} : {ity}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{wrp} = arith.addi {rem}, {dim_reg} : {ity}",
                    self.indent
                );
                self.emit_i32_select(&neg, &wrp, &rem)
            }
            LookupMode::Clamp | LookupMode::Reflect101 => {
                let pre = if mode == LookupMode::Reflect101 {
                    let c2 = self.emit_int_const(2);
                    let neg = self.fresh("lrneg_");
                    let nc = self.fresh("lrnc_");
                    let _ = writeln!(
                        self.buf,
                        "{}{neg} = arith.cmpi slt, {coord_reg}, {z0} : {ity}",
                        self.indent
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{nc} = arith.subi {z0}, {coord_reg} : {ity}",
                        self.indent
                    );
                    let r1 = self.emit_i32_select(&neg, &nc, coord_reg);
                    let hi = self.fresh("lrhi_");
                    let td = self.fresh("lr2d_");
                    let tdm2 = self.fresh("lr2dm2_");
                    let mir = self.fresh("lrmir_");
                    let _ = writeln!(
                        self.buf,
                        "{}{hi} = arith.cmpi sge, {r1}, {dim_reg} : {ity}",
                        self.indent
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{td} = arith.muli {dim_reg}, {c2} : {ity}",
                        self.indent
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{tdm2} = arith.subi {td}, {c2} : {ity}",
                        self.indent
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{mir} = arith.subi {tdm2}, {r1} : {ity}",
                        self.indent
                    );
                    self.emit_i32_select(&hi, &mir, &r1)
                } else {
                    coord_reg.to_string()
                };
                let lt0 = self.fresh("llt0_");
                let _ = writeln!(
                    self.buf,
                    "{}{lt0} = arith.cmpi slt, {pre}, {z0} : {ity}",
                    self.indent
                );
                let cl0 = self.emit_i32_select(&lt0, &z0, &pre);
                let gtd = self.fresh("lgtd_");
                let _ = writeln!(
                    self.buf,
                    "{}{gtd} = arith.cmpi sgt, {cl0}, {dm1} : {ity}",
                    self.indent
                );
                self.emit_i32_select(&gtd, &dm1, &cl0)
            }
        }
    }

    pub(super) fn emit_lookup_load(&mut self, col: &str, elem_ty: IrType, safe_i32: &str) -> String {
        let elem = elem_ty.mlir_storage_scalar();
        if let Some(l) = self.lanes {
            let vty = format!("vector<{l}x{elem}>");
            let c0_ix = self.fresh("lg0_");
            let ix_vec = self.fresh("lgix_");
            let mask_v = self.emit_bool_const(true);
            let pass_v = if elem_ty == IrType::F32 {
                let pr = self.fresh("lgp_");
                let _ = writeln!(
                    self.buf,
                    "{}{pr} = arith.constant dense<0.000000000e+00> : {vty}",
                    self.indent
                );
                pr
            } else {
                self.emit_int_const(0)
            };
            let res = self.fresh("lgv_");
            let _ = writeln!(self.buf, "{}{c0_ix} = arith.constant 0 : index", self.indent);
            let _ = writeln!(
                self.buf,
                "{}{ix_vec} = arith.index_cast {safe_i32} : vector<{l}xi32> to vector<{l}xindex>",
                self.indent
            );
            let _ = writeln!(
                self.buf,
                "{}{res} = vector.gather %col_{col}[{c0_ix}][{ix_vec}], {mask_v}, {pass_v} : memref<{}x{elem}>, vector<{l}xindex>, vector<{l}xi1>, {vty} into {vty}",
                self.indent, self.cap_dim
            );
            if elem_ty == IrType::Bool {
                let z = self.emit_int_const(0);
                let b = self.fresh("lgb_");
                let _ = writeln!(
                    self.buf,
                    "{}{b} = arith.cmpi ne, {res}, {z} : {vty}",
                    self.indent
                );
                b
            } else {
                res
            }
        } else {
            let ix_s = self.fresh("lgsix_");
            let res = self.fresh("lgs_");
            let storage = if self.is_spirv_storage {
                ", #spirv.storage_class<StorageBuffer>"
            } else {
                ""
            };
            let _ = writeln!(
                self.buf,
                "{}{ix_s} = arith.index_cast {safe_i32} : i32 to index",
                self.indent
            );
            let _ = writeln!(
                self.buf,
                "{}{res} = memref.load %col_{col}[{ix_s}] : memref<{}x{elem}{storage}>",
                self.indent, self.cap_dim
            );
            if elem_ty == IrType::Bool {
                let z = self.emit_int_const(0);
                let b = self.fresh("lgsb_");
                let _ = writeln!(
                    self.buf,
                    "{}{b} = arith.cmpi ne, {res}, {z} : i32",
                    self.indent
                );
                b
            } else {
                res
            }
        }
    }

    pub(super) fn mlir_ty(&self, t: IrType) -> String {
        match self.lanes {
            Some(l) => t.mlir_vec(l),
            None => t.mlir_scalar().to_string(),
        }
    }

    pub(super) fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("%{}{prefix}{id}", self.prefix)
    }

    pub(super) fn emit_int_const(&mut self, val_i32: i32) -> String {
        let reg = self.fresh("icst_");
        let ty_str = self.mlir_ty(IrType::I32);
        if self.lanes.is_some() {
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.constant dense<{val_i32}> : {ty_str}",
                self.indent
            );
        } else {
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.constant {val_i32} : i32",
                self.indent
            );
        }
        reg
    }

    pub(super) fn emit_f32_const(&mut self, val: f32) -> String {
        let reg = self.fresh("fcst_");
        let lit = fmt_mlir_f32(val);
        let ty_str = self.mlir_ty(IrType::F32);
        if self.lanes.is_some() {
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.constant dense<{lit}> : {ty_str}",
                self.indent
            );
        } else {
            let _ = writeln!(self.buf, "{}{reg} = arith.constant {lit} : f32", self.indent);
        }
        reg
    }

    pub(super) fn emit_select(
        &mut self,
        cond: &str,
        then_v: &str,
        else_v: &str,
        val_ty: IrType,
    ) -> String {
        let reg = self.fresh("sel_");
        let ty_str = self.mlir_ty(val_ty);
        if self.lanes.is_some() {
            let cond_ty = self.mlir_ty(IrType::Bool);
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.select {cond}, {then_v}, {else_v} : {cond_ty}, {ty_str}",
                self.indent
            );
        } else {
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.select {cond}, {then_v}, {else_v} : {ty_str}",
                self.indent
            );
        }
        reg
    }

    pub(super) fn emit_bool_const(&mut self, val: bool) -> String {
        let reg = self.fresh("bcst_");
        let lit = if val { "true" } else { "false" };
        if let Some(l) = self.lanes {
            let _ = writeln!(
                self.buf,
                "{}{reg} = arith.constant dense<{lit}> : vector<{l}xi1>",
                self.indent
            );
        } else {
            let _ = writeln!(self.buf, "{}{reg} = arith.constant {lit}", self.indent);
        }
        reg
    }

    pub(crate) fn emit_expr(
        &mut self,
        expr: &LoweredExpr,
        env: &HashMap<String, String>,
    ) -> Result<String, String> {
        match expr {
            LoweredExpr::Col(name, _) => env
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unbound column `{name}` during MLIR emission")),
            LoweredExpr::RowId(_) => {
                if let Some(l) = self.lanes {
                    let r_i32 = self.fresh("rid_s_");
                    let r_bc = self.fresh("rid_b_");
                    let r_iota = self.fresh("rid_o_");
                    let r = self.fresh("rid_v_");
                    let iota_str = (0..l)
                        .map(|k| k.to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(
                        self.buf,
                        "{}{r_i32} = arith.index_cast {} : index to i32",
                        self.indent, self.row_idx_reg
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{r_bc} = vector.broadcast {r_i32} : i32 to vector<{l}xi32>",
                        self.indent
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{r_iota} = arith.constant dense<[{iota_str}]> : vector<{l}xi32>",
                        self.indent
                    );
                    let _ = writeln!(
                        self.buf,
                        "{}{r} = arith.addi {r_bc}, {r_iota} : vector<{l}xi32>",
                        self.indent
                    );
                    Ok(r)
                } else {
                    let r = self.fresh("rid_");
                    let _ = writeln!(
                        self.buf,
                        "{}{r} = arith.index_cast {} : index to i32",
                        self.indent, self.row_idx_reg
                    );
                    Ok(r)
                }
            }
            LoweredExpr::LitF32(v) => {
                let reg = self.fresh("cst_");
                let lit = fmt_mlir_f32(*v);
                let ty_str = self.mlir_ty(IrType::F32);
                if self.lanes.is_some() {
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = arith.constant dense<{lit}> : {ty_str}",
                        self.indent
                    );
                } else {
                    let _ = writeln!(self.buf, "{}{reg} = arith.constant {lit} : f32", self.indent);
                }
                Ok(reg)
            }
            LoweredExpr::LitI32(v) => Ok(self.emit_int_const(*v)),
            LoweredExpr::LitU32(v) => Ok(self.emit_int_const(*v as i32)),
            LoweredExpr::LitBool(b) => Ok(self.emit_bool_const(*b)),
            LoweredExpr::Add(ty, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("add_");
                let op = if *ty == IrType::F32 {
                    "arith.addf"
                } else {
                    "arith.addi"
                };
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = {op} {ra}, {rb} : {}",
                    self.indent,
                    self.mlir_ty(*ty)
                );
                Ok(reg)
            }
            LoweredExpr::Sub(ty, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("sub_");
                let op = if *ty == IrType::F32 {
                    "arith.subf"
                } else {
                    "arith.subi"
                };
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = {op} {ra}, {rb} : {}",
                    self.indent,
                    self.mlir_ty(*ty)
                );
                Ok(reg)
            }
            LoweredExpr::Mul(ty, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("mul_");
                let op = if *ty == IrType::F32 {
                    "arith.mulf"
                } else {
                    "arith.muli"
                };
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = {op} {ra}, {rb} : {}",
                    self.indent,
                    self.mlir_ty(*ty)
                );
                Ok(reg)
            }
            LoweredExpr::Div(ty, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                if *ty == IrType::F32 {
                    let reg = self.fresh("div_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = arith.divf {ra}, {rb} : {}",
                        self.indent,
                        self.mlir_ty(*ty)
                    );
                    return Ok(reg);
                }
                let val_ty = self.mlir_ty(*ty);
                let cond_ty = self.mlir_ty(IrType::Bool);
                let c0 = self.emit_int_const(0);
                let c1 = self.emit_int_const(1);
                let is_zero = self.fresh("divz_");
                let _ = writeln!(
                    self.buf,
                    "{}{is_zero} = arith.cmpi eq, {rb}, {c0} : {val_ty}",
                    self.indent
                );
                let safe_b = self.fresh("divs_");
                if self.lanes.is_some() {
                    let _ = writeln!(
                        self.buf,
                        "{}{safe_b} = arith.select {is_zero}, {c1}, {rb} : {cond_ty}, {val_ty}",
                        self.indent
                    );
                } else {
                    let _ = writeln!(
                        self.buf,
                        "{}{safe_b} = arith.select {is_zero}, {c1}, {rb} : {val_ty}",
                        self.indent
                    );
                }
                let raw_q = self.fresh("divq_");
                if *ty == IrType::I32 {
                    let cmin = self.emit_int_const(i32::MIN);
                    let cm1 = self.emit_int_const(-1);
                    let a_min = self.fresh("divmin_");
                    let b_m1 = self.fresh("divm1_");
                    let is_ovf = self.fresh("divovf_");
                    let _ = writeln!(self.buf, "{}{a_min} = arith.cmpi eq, {ra}, {cmin} : {val_ty}", self.indent);
                    let _ = writeln!(self.buf, "{}{b_m1} = arith.cmpi eq, {rb}, {cm1} : {val_ty}", self.indent);
                    let _ = writeln!(self.buf, "{}{is_ovf} = arith.andi {a_min}, {b_m1} : {cond_ty}", self.indent);
                    let bad_div = self.fresh("divbad_");
                    let _ = writeln!(self.buf, "{}{bad_div} = arith.ori {is_zero}, {is_ovf} : {cond_ty}", self.indent);
                    let safe_b2 = self.fresh("divs2_");
                    let ovf_q = self.fresh("divoq_");
                    let reg = self.fresh("div_");
                    if self.lanes.is_some() {
                        let _ = writeln!(self.buf, "{}{safe_b2} = arith.select {bad_div}, {c1}, {safe_b} : {cond_ty}, {val_ty}", self.indent);
                        let _ = writeln!(self.buf, "{}{raw_q} = arith.divsi {ra}, {safe_b2} : {val_ty}", self.indent);
                        let _ = writeln!(self.buf, "{}{ovf_q} = arith.select {is_ovf}, {cmin}, {raw_q} : {cond_ty}, {val_ty}", self.indent);
                        let _ = writeln!(self.buf, "{}{reg} = arith.select {is_zero}, {c0}, {ovf_q} : {cond_ty}, {val_ty}", self.indent);
                    } else {
                        let _ = writeln!(self.buf, "{}{safe_b2} = arith.select {bad_div}, {c1}, {safe_b} : {val_ty}", self.indent);
                        let _ = writeln!(self.buf, "{}{raw_q} = arith.divsi {ra}, {safe_b2} : {val_ty}", self.indent);
                        let _ = writeln!(self.buf, "{}{ovf_q} = arith.select {is_ovf}, {cmin}, {raw_q} : {val_ty}", self.indent);
                        let _ = writeln!(self.buf, "{}{reg} = arith.select {is_zero}, {c0}, {ovf_q} : {val_ty}", self.indent);
                    }
                    Ok(reg)
                } else {
                    let _ = writeln!(self.buf, "{}{raw_q} = arith.divui {ra}, {safe_b} : {val_ty}", self.indent);
                    let reg = self.fresh("div_");
                    if self.lanes.is_some() {
                        let _ = writeln!(self.buf, "{}{reg} = arith.select {is_zero}, {c0}, {raw_q} : {cond_ty}, {val_ty}", self.indent);
                    } else {
                        let _ = writeln!(self.buf, "{}{reg} = arith.select {is_zero}, {c0}, {raw_q} : {val_ty}", self.indent);
                    }
                    Ok(reg)
                }
            }
            LoweredExpr::Neg(ty, a) => {
                let ra = self.emit_expr(a, env)?;
                if *ty == IrType::F32 {
                    let reg = self.fresh("neg_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = arith.negf {ra} : {}",
                        self.indent,
                        self.mlir_ty(IrType::F32)
                    );
                    Ok(reg)
                } else {
                    let z = self.emit_int_const(0);
                    let reg = self.fresh("ineg_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = arith.subi {z}, {ra} : {}",
                        self.indent,
                        self.mlir_ty(IrType::I32)
                    );
                    Ok(reg)
                }
            }
            LoweredExpr::Fma(a, b, c) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let rc = self.emit_expr(c, env)?;
                let f_ty = self.mlir_ty(IrType::F32);
                if self.lanes.is_some() {
                    let reg = self.fresh("fma_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = vector.fma {ra}, {rb}, {rc} : {f_ty}",
                        self.indent
                    );
                    Ok(reg)
                } else {
                    let reg = self.fresh("fma_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = math.fma {ra}, {rb}, {rc} : f32",
                        self.indent
                    );
                    Ok(reg)
                }
            }
            LoweredExpr::BitOp(ty, op, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("bit_");
                let mlir_op = match (op, ty) {
                    (BinIntOp::BitAnd, _) => "arith.andi",
                    (BinIntOp::BitOr, _) => "arith.ori",
                    (BinIntOp::BitXor, _) => "arith.xori",
                    (BinIntOp::Shl, _) => "arith.shli",
                    (BinIntOp::Shr, IrType::I32) => "arith.shrsi",
                    (BinIntOp::Shr, _) => "arith.shrui",
                };
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = {mlir_op} {ra}, {rb} : {}",
                    self.indent,
                    self.mlir_ty(*ty)
                );
                Ok(reg)
            }
            LoweredExpr::CmpFloat(pred, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("fcmp_");
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = arith.cmpf {}, {ra}, {rb} : {}",
                    self.indent,
                    pred.mlir_str(),
                    self.mlir_ty(IrType::F32)
                );
                Ok(reg)
            }
            LoweredExpr::CmpInt(pred, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("icmp_");
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = arith.cmpi {}, {ra}, {rb} : {}",
                    self.indent,
                    pred.mlir_str(),
                    self.mlir_ty(IrType::I32)
                );
                Ok(reg)
            }
            LoweredExpr::Logic(op, a, b) => {
                let ra = self.emit_expr(a, env)?;
                let rb = self.emit_expr(b, env)?;
                let reg = self.fresh("log_");
                let mlir_op = match op {
                    LogicOp::And => "arith.andi",
                    LogicOp::Or => "arith.ori",
                };
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = {mlir_op} {ra}, {rb} : {}",
                    self.indent,
                    self.mlir_ty(IrType::Bool)
                );
                Ok(reg)
            }
            LoweredExpr::Not(a) => {
                let ra = self.emit_expr(a, env)?;
                let t = self.emit_bool_const(true);
                let reg = self.fresh("not_");
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = arith.xori {ra}, {t} : {}",
                    self.indent,
                    self.mlir_ty(IrType::Bool)
                );
                Ok(reg)
            }
            LoweredExpr::Select {
                ty,
                cond,
                then_e,
                else_e,
                ..
            } => {
                let rc = self.emit_expr(cond, env)?;
                let rt = self.emit_expr(then_e, env)?;
                let re = self.emit_expr(else_e, env)?;
                let sel_reg = self.fresh("sel_");
                let val_ty = self.mlir_ty(*ty);
                if self.lanes.is_some() {
                    let cond_ty = self.mlir_ty(IrType::Bool);
                    let _ = writeln!(
                        self.buf,
                        "{}{sel_reg} = arith.select {rc}, {rt}, {re} : {cond_ty}, {val_ty}",
                        self.indent
                    );
                } else {
                    let _ = writeln!(
                        self.buf,
                        "{}{sel_reg} = arith.select {rc}, {rt}, {re} : {val_ty}",
                        self.indent
                    );
                }
                Ok(sel_reg)
            }
            LoweredExpr::ToF32(a) => {
                let src_ty = a.ty();
                let ra = self.emit_expr(a, env)?;
                if src_ty == IrType::F32 {
                    return Ok(ra);
                }
                let reg = self.fresh("itof_");
                let op = if src_ty == IrType::I32 {
                    "arith.sitofp"
                } else {
                    "arith.uitofp"
                };
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = {op} {ra} : {} to {}",
                    self.indent,
                    self.mlir_ty(src_ty),
                    self.mlir_ty(IrType::F32)
                );
                Ok(reg)
            }
            LoweredExpr::ToI32(a) => {
                let src_ty = a.ty();
                let ra = self.emit_expr(a, env)?;
                if matches!(src_ty, IrType::I32 | IrType::U32) {
                    return Ok(ra);
                }
                let ity = self.mlir_ty(IrType::I32);
                if src_ty == IrType::Bool {
                    let bty = self.mlir_ty(IrType::Bool);
                    let reg = self.fresh("btoi_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = arith.extui {ra} : {bty} to {ity}",
                        self.indent
                    );
                    return Ok(reg);
                }
                let fty = self.mlir_ty(IrType::F32);
                let zero_f = self.emit_f32_const(0.0);
                let lo_f = self.emit_f32_const(-2147483648.0);
                let hi_clamp_f = self.emit_f32_const(2147483520.0);
                let hi_sat_f = self.emit_f32_const(2147483648.0);
                let i_min = self.emit_int_const(i32::MIN);
                let i_max = self.emit_int_const(i32::MAX);
                let i_zero = self.emit_int_const(0);
                let is_nan = self.fresh("fnan_");
                let is_lo = self.fresh("flo_");
                let is_hi = self.fresh("fhi_");
                let _ = writeln!(
                    self.buf,
                    "{}{is_nan} = arith.cmpf uno, {ra}, {ra} : {fty}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{is_lo} = arith.cmpf ole, {ra}, {lo_f} : {fty}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{is_hi} = arith.cmpf oge, {ra}, {hi_sat_f} : {fty}",
                    self.indent
                );
                let safe0 = self.emit_select(&is_nan, &zero_f, &ra, IrType::F32);
                let safe1 = self.emit_select(&is_lo, &lo_f, &safe0, IrType::F32);
                let safe2 = self.emit_select(&is_hi, &hi_clamp_f, &safe1, IrType::F32);
                let raw = self.fresh("ftosi_");
                let _ = writeln!(
                    self.buf,
                    "{}{raw} = arith.fptosi {safe2} : {fty} to {ity}",
                    self.indent
                );
                let r1 = self.emit_select(&is_hi, &i_max, &raw, IrType::I32);
                let r2 = self.emit_select(&is_lo, &i_min, &r1, IrType::I32);
                Ok(self.emit_select(&is_nan, &i_zero, &r2, IrType::I32))
            }
            LoweredExpr::ToU32(a) => {
                let src_ty = a.ty();
                let ra = self.emit_expr(a, env)?;
                if matches!(src_ty, IrType::I32 | IrType::U32) {
                    return Ok(ra);
                }
                let ity = self.mlir_ty(IrType::U32);
                if src_ty == IrType::Bool {
                    let bty = self.mlir_ty(IrType::Bool);
                    let reg = self.fresh("btou_");
                    let _ = writeln!(
                        self.buf,
                        "{}{reg} = arith.extui {ra} : {bty} to {ity}",
                        self.indent
                    );
                    return Ok(reg);
                }
                let fty = self.mlir_ty(IrType::F32);
                let bty = self.mlir_ty(IrType::Bool);
                let zero_f = self.emit_f32_const(0.0);
                let hi_clamp_f = self.emit_f32_const(4294967040.0);
                let hi_sat_f = self.emit_f32_const(4294967296.0);
                let u_max = self.emit_int_const(-1);
                let i_zero = self.emit_int_const(0);
                let is_nan = self.fresh("unan_");
                let is_lo = self.fresh("ulo_");
                let is_bad = self.fresh("ubad_");
                let is_hi = self.fresh("uhi_");
                let _ = writeln!(
                    self.buf,
                    "{}{is_nan} = arith.cmpf uno, {ra}, {ra} : {fty}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{is_lo} = arith.cmpf ole, {ra}, {zero_f} : {fty}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{is_bad} = arith.ori {is_nan}, {is_lo} : {bty}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{is_hi} = arith.cmpf oge, {ra}, {hi_sat_f} : {fty}",
                    self.indent
                );
                let safe0 = self.emit_select(&is_bad, &zero_f, &ra, IrType::F32);
                let safe1 = self.emit_select(&is_hi, &hi_clamp_f, &safe0, IrType::F32);
                let raw = self.fresh("ftoui_");
                let _ = writeln!(
                    self.buf,
                    "{}{raw} = arith.fptoui {safe1} : {fty} to {ity}",
                    self.indent
                );
                let r1 = self.emit_select(&is_hi, &u_max, &raw, IrType::U32);
                Ok(self.emit_select(&is_bad, &i_zero, &r1, IrType::U32))
            }
            LoweredExpr::UnpackU8(a, lane) => {
                let ra = self.emit_expr(a, env)?;
                let ity = self.mlir_ty(IrType::U32);
                let shifted = if *lane == 0 {
                    ra
                } else {
                    let sh = self.emit_int_const((*lane as i32) * 8);
                    let sr = self.fresh("u8sh_");
                    let _ = writeln!(
                        self.buf,
                        "{}{sr} = arith.shrui {ra}, {sh} : {ity}",
                        self.indent
                    );
                    sr
                };
                let mask = self.emit_int_const(0xFF);
                let res = self.fresh("u8mk_");
                let _ = writeln!(
                    self.buf,
                    "{}{res} = arith.andi {shifted}, {mask} : {ity}",
                    self.indent
                );
                Ok(res)
            }
            LoweredExpr::PackU8x4([r, g, b, a]) => {
                let ity = self.mlir_ty(IrType::U32);
                let mask = self.emit_int_const(0xFF);
                let mut lanes_m = Vec::with_capacity(4);
                for (li, le) in [r, g, b, a].iter().enumerate() {
                    let rv = self.emit_expr(le, env)?;
                    let mv = self.fresh("p8m_");
                    let _ = writeln!(
                        self.buf,
                        "{}{mv} = arith.andi {rv}, {mask} : {ity}",
                        self.indent
                    );
                    if li == 0 {
                        lanes_m.push(mv);
                    } else {
                        let sh = self.emit_int_const((li as i32) * 8);
                        let sv = self.fresh("p8s_");
                        let _ = writeln!(
                            self.buf,
                            "{}{sv} = arith.shli {mv}, {sh} : {ity}",
                            self.indent
                        );
                        lanes_m.push(sv);
                    }
                }
                let o01 = self.fresh("p8o0_");
                let o012 = self.fresh("p8o1_");
                let o0123 = self.fresh("p8o2_");
                let _ = writeln!(
                    self.buf,
                    "{}{o01} = arith.ori {}, {} : {ity}",
                    self.indent, lanes_m[0], lanes_m[1]
                );
                let _ = writeln!(
                    self.buf,
                    "{}{o012} = arith.ori {o01}, {} : {ity}",
                    self.indent, lanes_m[2]
                );
                let _ = writeln!(
                    self.buf,
                    "{}{o0123} = arith.ori {o012}, {} : {ity}",
                    self.indent, lanes_m[3]
                );
                Ok(o0123)
            }
            LoweredExpr::Sqrt(a) => {
                let ra = self.emit_expr(a, env)?;
                let reg = self.fresh("sqrt_");
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = math.sqrt {ra} : {}",
                    self.indent,
                    self.mlir_ty(IrType::F32)
                );
                Ok(reg)
            }
            LoweredExpr::AbsF32(a) => {
                let ra = self.emit_expr(a, env)?;
                let fty = self.mlir_ty(IrType::F32);
                let ity = self.mlir_ty(IrType::I32);
                let bits = self.fresh("absb_");
                let masked = self.fresh("absm_");
                let res = self.fresh("absf_");
                let mask = self.emit_int_const(0x7fff_ffff);
                let _ = writeln!(
                    self.buf,
                    "{}{bits} = arith.bitcast {ra} : {fty} to {ity}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{masked} = arith.andi {bits}, {mask} : {ity}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{res} = arith.bitcast {masked} : {ity} to {fty}",
                    self.indent
                );
                Ok(res)
            }
            LoweredExpr::BitcastF32FromI32(a) => {
                let ra = self.emit_expr(a, env)?;
                let reg = self.fresh("bc_");
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = arith.bitcast {ra} : {} to {}",
                    self.indent,
                    self.mlir_ty(IrType::I32),
                    self.mlir_ty(IrType::F32)
                );
                Ok(reg)
            }
            LoweredExpr::BitcastI32FromF32(a) => {
                let ra = self.emit_expr(a, env)?;
                let reg = self.fresh("bci_");
                let _ = writeln!(
                    self.buf,
                    "{}{reg} = arith.bitcast {ra} : {} to {}",
                    self.indent,
                    self.mlir_ty(IrType::F32),
                    self.mlir_ty(IrType::I32)
                );
                Ok(reg)
            }
            LoweredExpr::Lookup1d {
                col,
                elem_ty,
                idx,
                mode,
            } => {
                let r_idx = self.emit_expr(idx, env)?;
                let cap_reg = self.emit_positive_dim("%c_cap_i32");
                let safe_i32 = self.emit_bounded_coord(&r_idx, &cap_reg, *mode);
                Ok(self.emit_lookup_load(col, *elem_ty, &safe_i32))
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
                let rx = self.emit_expr(x, env)?;
                let ry = self.emit_expr(y, env)?;
                let w_reg = self.emit_positive_dim(&format!("%prm_s_{width_param}"));
                let h_reg = self.emit_positive_dim(&format!("%prm_s_{height_param}"));
                let sx = self.emit_bounded_coord(&rx, &w_reg, *mode);
                let sy = self.emit_bounded_coord(&ry, &h_reg, *mode);
                let ity = self.mlir_ty(IrType::I32);
                let roff = self.fresh("l2r_");
                let flat = self.fresh("l2f_");
                let _ = writeln!(
                    self.buf,
                    "{}{roff} = arith.muli {sy}, {w_reg} : {ity}",
                    self.indent
                );
                let _ = writeln!(
                    self.buf,
                    "{}{flat} = arith.addi {roff}, {sx} : {ity}",
                    self.indent
                );
                let cap_reg = self.emit_positive_dim("%c_cap_i32");
                let safe_flat = self.emit_bounded_coord(&flat, &cap_reg, LookupMode::Clamp);
                Ok(self.emit_lookup_load(col, *elem_ty, &safe_flat))
            }
            LoweredExpr::Let(bindings, body) => {
                let mut local_env = env.clone();
                for (var, _, ve) in bindings {
                    let rv = self.emit_expr(ve, &local_env)?;
                    local_env.insert(var.clone(), rv);
                }
                self.emit_expr(body, &local_env)
            }
            LoweredExpr::SinWitness { .. }
            | LoweredExpr::ExpWitness { .. }
            | LoweredExpr::Log2Witness { .. }
            | LoweredExpr::Exp2Witness { .. }
            | LoweredExpr::LookupWitness { .. }
            | LoweredExpr::FmaMulWitness { .. } => Err(
                "internal error: SMT witness node cannot appear in concrete MLIR emission"
                    .to_string(),
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct LoweredScan {
    pub(super) mode: ScanMode,
    pub(super) op: ReduceOp,
    pub(super) dst_col: String,
    pub(super) dst_ty: IrType,
    pub(super) decl_ty: ScalarType,
    pub(super) expr: LoweredExpr,
}

pub(super) fn emit_mlir_narrow_wrap(
    out: &mut String,
    indent: &str,
    val_reg: &str,
    decl_ty: ScalarType,
    tag: &str,
) -> String {
    match decl_ty {
        ScalarType::U8 => {
            let mask = format!("%{tag}_m8");
            let wrapped = format!("%{tag}_w8");
            let _ = writeln!(out, "{indent}{mask} = arith.constant 255 : i32");
            let _ = writeln!(out, "{indent}{wrapped} = arith.andi {val_reg}, {mask} : i32");
            wrapped
        }
        ScalarType::U16 => {
            let mask = format!("%{tag}_m16");
            let wrapped = format!("%{tag}_w16");
            let _ = writeln!(out, "{indent}{mask} = arith.constant 65535 : i32");
            let _ = writeln!(out, "{indent}{wrapped} = arith.andi {val_reg}, {mask} : i32");
            wrapped
        }
        ScalarType::I16 => {
            let sh = format!("%{tag}_sh16");
            let shl = format!("%{tag}_shl16");
            let wrapped = format!("%{tag}_s16");
            let _ = writeln!(out, "{indent}{sh} = arith.constant 16 : i32");
            let _ = writeln!(out, "{indent}{shl} = arith.shli {val_reg}, {sh} : i32");
            let _ = writeln!(out, "{indent}{wrapped} = arith.shrsi {shl}, {sh} : i32");
            wrapped
        }
        _ => val_reg.to_string(),
    }
}

#[derive(Debug, Clone)]
pub(super) struct LoweredCompact {
    pub(super) dst_col: String,
    pub(super) pred: LoweredExpr,
}

pub(super) fn collect_kernel_rhs_read_cols(
    lowered_reduces: &[(ReduceOp, LoweredExpr)],
    lowered_updates: &[(String, LoweredExpr)],
    lowered_scans: &[LoweredScan],
    lowered_compacts: &[LoweredCompact],
) -> std::collections::HashSet<String> {
    let mut cols = std::collections::HashSet::new();
    for (_, e) in lowered_reduces {
        LowerCtx::collect_free_cols(e, &mut cols);
    }
    for (_, e) in lowered_updates {
        LowerCtx::collect_free_cols(e, &mut cols);
    }
    for sc in lowered_scans {
        LowerCtx::collect_free_cols(&sc.expr, &mut cols);
    }
    for cp in lowered_compacts {
        LowerCtx::collect_free_cols(&cp.pred, &mut cols);
    }
    cols
}

pub(super) fn emit_scalar_reduce_combine(
    buf: &mut String,
    indent: &str,
    red_op: ReduceOp,
    lhs: &str,
    rhs: &str,
    dst: &str,
    cmp_tmp: &str,
) {
    match red_op {
        ReduceOp::Add | ReduceOp::Count => {
            let _ = writeln!(buf, "{indent}{dst} = arith.addf {lhs}, {rhs} : f32");
        }
        ReduceOp::Min => {
            let _ = writeln!(buf, "{indent}{cmp_tmp} = arith.cmpf olt, {rhs}, {lhs} : f32");
            let _ = writeln!(
                buf,
                "{indent}{dst} = arith.select {cmp_tmp}, {rhs}, {lhs} : f32"
            );
        }
        ReduceOp::Max => {
            let _ = writeln!(buf, "{indent}{cmp_tmp} = arith.cmpf ogt, {rhs}, {lhs} : f32");
            let _ = writeln!(
                buf,
                "{indent}{dst} = arith.select {cmp_tmp}, {rhs}, {lhs} : f32"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_typed_monoid_combine(
    buf: &mut String,
    indent: &str,
    op: ReduceOp,
    ir_ty: IrType,
    lhs: &str,
    rhs: &str,
    dst: &str,
    cmp_tmp: &str,
) {
    match ir_ty {
        IrType::F32 => emit_scalar_reduce_combine(buf, indent, op, lhs, rhs, dst, cmp_tmp),
        IrType::I32 => match op {
            ReduceOp::Add | ReduceOp::Count => {
                let _ = writeln!(buf, "{indent}{dst} = arith.addi {lhs}, {rhs} : i32");
            }
            ReduceOp::Min => {
                let _ = writeln!(buf, "{indent}{cmp_tmp} = arith.cmpi slt, {rhs}, {lhs} : i32");
                let _ = writeln!(
                    buf,
                    "{indent}{dst} = arith.select {cmp_tmp}, {rhs}, {lhs} : i32"
                );
            }
            ReduceOp::Max => {
                let _ = writeln!(buf, "{indent}{cmp_tmp} = arith.cmpi sgt, {rhs}, {lhs} : i32");
                let _ = writeln!(
                    buf,
                    "{indent}{dst} = arith.select {cmp_tmp}, {rhs}, {lhs} : i32"
                );
            }
        },
        IrType::U32 => match op {
            ReduceOp::Add | ReduceOp::Count => {
                let _ = writeln!(buf, "{indent}{dst} = arith.addi {lhs}, {rhs} : i32");
            }
            ReduceOp::Min => {
                let _ = writeln!(buf, "{indent}{cmp_tmp} = arith.cmpi ult, {rhs}, {lhs} : i32");
                let _ = writeln!(
                    buf,
                    "{indent}{dst} = arith.select {cmp_tmp}, {rhs}, {lhs} : i32"
                );
            }
            ReduceOp::Max => {
                let _ = writeln!(buf, "{indent}{cmp_tmp} = arith.cmpi ugt, {rhs}, {lhs} : i32");
                let _ = writeln!(
                    buf,
                    "{indent}{dst} = arith.select {cmp_tmp}, {rhs}, {lhs} : i32"
                );
            }
        },
        IrType::Bool => unreachable!("monoid scan/reduce cannot operate on raw i1"),
    }
}

pub(super) fn emit_mlir_monoid_ident_const(
    buf: &mut String,
    indent: &str,
    reg: &str,
    op: ReduceOp,
    ir_ty: IrType,
    decl_ty: ScalarType,
) {
    match ir_ty {
        IrType::F32 => {
            let _ = writeln!(
                buf,
                "{indent}{reg} = arith.constant {} : f32",
                fmt_mlir_f32(op.identity_f32())
            );
        }
        IrType::I32 => {
            let _ = writeln!(
                buf,
                "{indent}{reg} = arith.constant {} : i32",
                op.identity_i32_for(decl_ty)
            );
        }
        IrType::U32 => {
            let _ = writeln!(
                buf,
                "{indent}{reg} = arith.constant {} : i32",
                op.identity_u32_for(decl_ty) as i32
            );
        }
        IrType::Bool => {
            let _ = writeln!(buf, "{indent}{reg} = arith.constant false");
        }
    }
}


pub(crate) fn emit_cpu_params_prolog(
    out: &mut String,
    indent: &str,
    params: &[ParamSpec],
    lanes: usize,
    dynamic_capacity: bool,
    vec_env: &mut HashMap<String, String>,
    scalar_env: &mut HashMap<String, String>,
) {
    for (idx, p) in params.iter().enumerate() {
        let ir_ty = IrType::from_scalar(p.ty).unwrap_or(IrType::I32);
        let elem = ir_ty.mlir_scalar();
        let vty = ir_ty.mlir_vec(lanes);
        let s_reg = format!("%prm_s_{}", p.name);
        let v_reg = format!("%prm_v_{}", p.name);
        if dynamic_capacity {
            let idx_reg = format!("%c_pidx_{idx}");
            let _ = writeln!(out, "{indent}{idx_reg} = arith.constant {idx} : index");
            if ir_ty == IrType::F32 {
                let raw_reg = format!("%prm_raw_{idx}");
                let _ = writeln!(
                    out,
                    "{indent}{raw_reg} = memref.load %params[{idx_reg}] : memref<{}xi32>",
                    params.len()
                );
                let _ = writeln!(out, "{indent}{s_reg} = arith.bitcast {raw_reg} : i32 to f32");
            } else if ir_ty == IrType::Bool {
                let raw_reg = format!("%prm_raw_{idx}");
                let z_reg = format!("%prm_bz_{idx}");
                let _ = writeln!(
                    out,
                    "{indent}{raw_reg} = memref.load %params[{idx_reg}] : memref<{}xi32>",
                    params.len()
                );
                let _ = writeln!(out, "{indent}{z_reg} = arith.constant 0 : i32");
                let _ = writeln!(out, "{indent}{s_reg} = arith.cmpi ne, {raw_reg}, {z_reg} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "{indent}{s_reg} = memref.load %params[{idx_reg}] : memref<{}xi32>",
                    params.len()
                );
            }
        } else if ir_ty == IrType::F32 {
            let lit = fmt_mlir_f32(p.default_f32());
            let _ = writeln!(out, "{indent}{s_reg} = arith.constant {lit} : f32");
        } else if ir_ty == IrType::Bool {
            let b = if p.default_i32() != 0 { "true" } else { "false" };
            let _ = writeln!(out, "{indent}{s_reg} = arith.constant {b} : i1");
        } else {
            let iv = p.default_i32();
            let _ = writeln!(out, "{indent}{s_reg} = arith.constant {iv} : i32");
        }
        let _ = writeln!(
            out,
            "{indent}{v_reg} = vector.broadcast {s_reg} : {elem} to {vty}"
        );
        scalar_env.insert(p.name.clone(), s_reg);
        vec_env.insert(p.name.clone(), v_reg);
    }
}

pub(crate) fn emit_gpu_params_prolog(
    out: &mut String,
    indent: &str,
    params: &[ParamSpec],
    dynamic_capacity: bool,
    meta_len: usize,
    scalar_env: &mut HashMap<String, String>,
) {
    for (idx, p) in params.iter().enumerate() {
        let ir_ty = IrType::from_scalar(p.ty).unwrap_or(IrType::I32);
        let s_reg = format!("%prm_s_{}", p.name);
        if dynamic_capacity {
            let m_slot = idx + 1;
            let idx_reg = format!("%c_midx_{m_slot}");
            let _ = writeln!(out, "{indent}{idx_reg} = arith.constant {m_slot} : index");
            if ir_ty == IrType::F32 {
                let raw_reg = format!("%prm_mraw_{idx}");
                let _ = writeln!(
                    out,
                    "{indent}{raw_reg} = memref.load %meta[{idx_reg}] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>"
                );
                let _ = writeln!(out, "{indent}{s_reg} = arith.bitcast {raw_reg} : i32 to f32");
            } else if ir_ty == IrType::Bool {
                let raw_reg = format!("%prm_mraw_{idx}");
                let z_reg = format!("%prm_mbz_{idx}");
                let _ = writeln!(
                    out,
                    "{indent}{raw_reg} = memref.load %meta[{idx_reg}] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>"
                );
                let _ = writeln!(out, "{indent}{z_reg} = arith.constant 0 : i32");
                let _ = writeln!(out, "{indent}{s_reg} = arith.cmpi ne, {raw_reg}, {z_reg} : i32");
            } else {
                let _ = writeln!(
                    out,
                    "{indent}{s_reg} = memref.load %meta[{idx_reg}] : memref<{meta_len}xi32, #spirv.storage_class<StorageBuffer>>"
                );
            }
        } else if ir_ty == IrType::F32 {
            let lit = fmt_mlir_f32(p.default_f32());
            let _ = writeln!(out, "{indent}{s_reg} = arith.constant {lit} : f32");
        } else if ir_ty == IrType::Bool {
            let b = if p.default_i32() != 0 { "true" } else { "false" };
            let _ = writeln!(out, "{indent}{s_reg} = arith.constant {b} : i1");
        } else {
            let iv = p.default_i32();
            let _ = writeln!(out, "{indent}{s_reg} = arith.constant {iv} : i32");
        }
        scalar_env.insert(p.name.clone(), s_reg);
    }
}

mod cpu_mlir;
mod gpu_spirv;
mod wgsl;
use cpu_mlir::{emit_cpu_scan_compact_plan, emit_cpu_vector_plan};
use gpu_spirv::{emit_gpu_cooperative_scan_compact_plan, emit_gpu_spirv_plan};
pub use wgsl::compile_webgpu_wgsl_kernel;
pub(crate) use wgsl::{
    coerce_wgsl_val, emit_wgsl_params_struct, wgsl_from_storage, wgsl_scalar_ty, wgsl_storage_ty,
    wgsl_to_storage, WgslEmitter,
};

/// Validates and compiles a `SpecModule` + `ScheduleModule` pair into a `CompiledKernelPlan`.
pub fn compile_kernel_plan(
    spec: &SpecModule,
    sched: &ScheduleModule,
    requested_kernel: Option<&str>,
) -> Result<CompiledKernelPlan, String> {
    compile_kernel_plan_ext(spec, sched, requested_kernel, false)
}

/// Compiles a dynamic-capacity (`memref<?x...>`) kernel plan suitable for AOT C11 ABI bundles.
pub fn compile_dynamic_kernel_plan(
    spec: &SpecModule,
    sched: &ScheduleModule,
    requested_kernel: Option<&str>,
) -> Result<CompiledKernelPlan, String> {
    compile_kernel_plan_ext(spec, sched, requested_kernel, true)
}

pub(crate) fn emit_cpu_mlir_func_header(
    out: &mut String,
    entry_sym: &str,
    cap_dim: &str,
    out_len: usize,
    hot_cols: &[HotColPlan],
    params: &[ParamSpec],
    dynamic_capacity: bool,
) {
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
        let _ = writeln!(out, "    %out: memref<{out_len}xf32> {{llvm.noalias}},");
        let _ = writeln!(out, "    %params: memref<{}xi32> {{llvm.noalias}}", params.len());
    } else {
        let _ = writeln!(out, "    %out: memref<{out_len}xf32> {{llvm.noalias}}");
    }
    let _ = writeln!(out, "  ) attributes {{ llvm.emit_c_interface }} {{");
}

pub(crate) fn emit_gpu_spirv_func_header(
    out: &mut String,
    entry_sym: &str,
    col_dim: &str,
    out_dim: &str,
    meta_len: usize,
    wg_size: usize,
    hot_cols: &[HotColPlan],
    dynamic_capacity: bool,
) {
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
}

pub(crate) fn emit_bounded_coord_scalar(
    out: &mut String,
    indent: &str,
    tag: &str,
    coord_i32: &str,
    dim_i32: &str,
    mode: LookupMode,
) -> String {
    let mut em = SsaEmitter::new_scalar("");
    em.set_prefix(&format!("{tag}_"));
    let reg = em.emit_bounded_coord(coord_i32, dim_i32, mode);
    for line in em.buf.lines() {
        out.push_str(indent);
        out.push_str(line);
        out.push('\n');
    }
    reg
}

pub(crate) struct LoweredKernelPlan<'a> {
    pub k_sched: &'a KernelSchedule,
    pub k_spec: &'a KernelSpec,
    pub tbl: &'a TableSpec,
    pub layout: &'a crate::LayoutBinding,
    pub hot_columns: Vec<HotColPlan>,
    pub lowered_reduces: Vec<(ReduceOp, LoweredExpr)>,
    pub lowered_updates: Vec<(String, LoweredExpr)>,
    pub lowered_scans: Vec<LoweredScan>,
    pub lowered_compacts: Vec<LoweredCompact>,
}

pub(crate) fn prepare_lowered_kernel_plan<'a>(
    spec: &'a SpecModule,
    sched: &'a ScheduleModule,
    requested_kernel: Option<&str>,
) -> Result<LoweredKernelPlan<'a>, String> {
    if sched.binds_spec != spec.name {
        return Err(format!(
            "schedule `{}` binds_spec `{}`, which does not match spec `{}`",
            sched.name, sched.binds_spec, spec.name
        ));
    }
    let k_sched = if let Some(kname) = requested_kernel {
        sched
            .find_kernel_schedule(kname)
            .ok_or_else(|| format!("kernel_schedule `{kname}` not found in `{}`", sched.name))?
    } else {
        sched.kernel_schedules.first().ok_or_else(|| {
            format!("schedule `{}` contains no `(kernel_schedule ...)`", sched.name)
        })?
    };
    let k_spec = spec.find_kernel(&k_sched.kernel_name).ok_or_else(|| {
        format!("kernel `{}` not found in spec `{}`", k_sched.kernel_name, spec.name)
    })?;
    let tbl = spec
        .find_table(&k_spec.table)
        .ok_or_else(|| format!("table `{}` not found in spec `{}`", k_spec.table, spec.name))?;
    let layout = sched
        .find_layout(&tbl.name)
        .ok_or_else(|| format!("missing `(layout {})` in schedule `{}`", tbl.name, sched.name))?;
    if k_sched.tile_steps == 0 || k_sched.tile_steps > 65_536 {
        return Err(format!(
            "`tile_steps` ({}) in schedule `{}` must be in 1..=65536",
            k_sched.tile_steps, sched.name
        ));
    }
    for ref_col in k_spec.referenced_table_columns(tbl) {
        if !layout.hot_columns.iter().any(|c| c == &ref_col) {
            return Err(format!(
                "kernel `{}` references column `{ref_col}`, which is missing from `(layout {} (hot ...))`",
                k_spec.name, tbl.name
            ));
        }
        let col_spec = tbl
            .find_column(&ref_col)
            .ok_or_else(|| format!("column `{ref_col}` missing from table `{}`", tbl.name))?;
        if !col_spec.ty.is_hot_kernel_scalar() {
            return Err(format!(
                "hot kernel column `{ref_col}` must be a hot kernel scalar (`f32`, `i32`, `u32`, `i16`, `u16`, `u8`, or `bool`), found {:?}",
                col_spec.ty
            ));
        }
    }
    let mut hot_columns = Vec::with_capacity(layout.hot_columns.len());
    for c in &layout.hot_columns {
        let cs = tbl
            .find_column(c)
            .ok_or_else(|| format!("hot layout column `{c}` not found in table `{}`", tbl.name))?;
        hot_columns.push(HotColPlan {
            name: c.clone(),
            ty: cs.ty,
            ir_ty: IrType::from_scalar(cs.ty)?,
            mutated: k_spec.is_column_mutated(c),
        });
    }
    if hot_columns.is_empty() {
        return Err(format!(
            "schedule layout for table `{}` must specify at least one hot column",
            tbl.name
        ));
    }
    let all_reds = k_spec.all_reduces();
    let mut lowered_reduces = Vec::with_capacity(all_reds.len());
    for &(red_op, ref expr) in &all_reds {
        let low = lower_typed_expr_with_monoid_for_mlir(
            tbl,
            expr,
            IrType::F32,
            k_sched.contract_fma,
            k_sched.sin_approx,
            red_op.identity_f32(),
            Some(*red_op),
        )?;
        lowered_reduces.push((*red_op, low));
    }
    let mut lowered_updates = Vec::with_capacity(k_spec.updates.len());
    for (col_name, expr) in &k_spec.updates {
        let cs = tbl
            .find_column(col_name)
            .ok_or_else(|| format!("update target `{col_name}` missing from table `{}`", tbl.name))?;
        let low = lower_typed_expr_for_mlir(
            tbl,
            expr,
            IrType::from_scalar(cs.ty)?,
            k_sched.contract_fma,
            k_sched.sin_approx,
            0.0,
        )?;
        lowered_updates.push((col_name.clone(), wrap_narrow_store(low, cs.ty)));
    }
    let mut lowered_scans = Vec::with_capacity(k_spec.scans.len());
    for sc in &k_spec.scans {
        let cs = tbl
            .find_column(&sc.dst_col)
            .ok_or_else(|| format!("scan target `{}` missing from table `{}`", sc.dst_col, tbl.name))?;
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
    let mut lowered_compacts = Vec::with_capacity(k_spec.compacts.len());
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
    Ok(LoweredKernelPlan {
        k_sched,
        k_spec,
        tbl,
        layout,
        hot_columns,
        lowered_reduces,
        lowered_updates,
        lowered_scans,
        lowered_compacts,
    })
}

pub fn compile_kernel_plan_ext(
    spec: &SpecModule,
    sched: &ScheduleModule,
    requested_kernel: Option<&str>,
    dynamic_capacity: bool,
) -> Result<CompiledKernelPlan, String> {
    let lowered = prepare_lowered_kernel_plan(spec, sched, requested_kernel)?;
    let (k_sched, k_spec, tbl, layout) = (lowered.k_sched, lowered.k_spec, lowered.tbl, lowered.layout);
    let (hot_columns, lowered_reduces, lowered_updates, lowered_scans, lowered_compacts) = (
        lowered.hot_columns,
        lowered.lowered_reduces,
        lowered.lowered_updates,
        lowered.lowered_scans,
        lowered.lowered_compacts,
    );

    let lowered_stencil = if let Some(st_spec) = k_spec.stencils.first() {
        Some(lower_stencil2d_for_mlir(
            tbl,
            st_spec,
            k_sched.contract_fma,
            k_sched.sin_approx,
        )?)
    } else {
        None
    };
    let has_scan_or_compact = !lowered_scans.is_empty() || !lowered_compacts.is_empty();
    let cap = tbl.capacity;
    let tile_steps = k_sched.tile_steps;
    if lowered_stencil.is_some()
        && matches!(k_sched.target, ExecutionTarget::Gpu { .. })
        && tile_steps > 1
    {
        return Err(format!(
            "GPU stencil_2d kernel `{}` requires `tile_steps == 1` (got {tile_steps}; inter-workgroup barriers are not supported inside one Vulkan dispatch)",
            k_spec.name
        ));
    }

    let (simd_lanes, gpu_workgroup_size) = match layout.hot_layout {
        PhysicalLayout::AoSoA { lane_width, .. } => (lane_width as usize, 64usize),
        PhysicalLayout::GpuWorkgroupTiled { workgroup_size, .. } => {
            (8usize, workgroup_size.max(1) as usize)
        }
        PhysicalLayout::SoA { .. } => (8usize, 64usize),
    };
    if matches!(k_sched.target, ExecutionTarget::Cpu { .. }) && !(2..=64).contains(&simd_lanes) {
        return Err(format!(
            "CPU SIMD lane_width ({simd_lanes}) in schedule `{}` must be in 2..=64",
            sched.name
        ));
    }

    let gpu_single_workgroup =
        matches!(k_sched.target, ExecutionTarget::Gpu { .. }) && has_scan_or_compact;
    let gpu_num_workgroups = if gpu_single_workgroup {
        1usize
    } else {
        cap.div_ceil(gpu_workgroup_size).max(1)
    };
    let k_red = lowered_reduces.len();
    let out_stride = k_red.max(1);
    let effective_gpu_tree_reduce = matches!(k_sched.target, ExecutionTarget::Gpu { .. })
        && (gpu_single_workgroup
            || (k_sched.gpu_tree_reduce
                && !lowered_reduces.is_empty()
                && gpu_workgroup_size >= 2
                && gpu_workgroup_size.is_power_of_two()));

    let f32_scan_cnt = lowered_scans
        .iter()
        .filter(|s| s.dst_ty == IrType::F32)
        .count() as u64;
    let per_row_body_flops: u64 = lowered_reduces
        .iter()
        .map(|(_, e)| e.flop_count())
        .sum::<u64>()
        + lowered_updates
            .iter()
            .map(|(_, e)| e.flop_count())
            .sum::<u64>()
        + lowered_scans.iter().map(|s| s.expr.flop_count()).sum::<u64>()
        + lowered_compacts
            .iter()
            .map(|c| c.pred.flop_count())
            .sum::<u64>()
        + lowered_stencil
            .as_ref()
            .map(|s| s.approx_flops_per_pixel())
            .unwrap_or(0)
        + f32_scan_cnt;

    let entry_symbol = format!("{}_{}", spec.name, k_spec.name);
    let mutated_count = hot_columns.iter().filter(|c| c.mutated).count();
    let reduce_op = lowered_reduces.first().map(|(op, _)| *op);
    let extra_reduce_ops: Vec<ReduceOp> = lowered_reduces
        .iter()
        .skip(1)
        .map(|(op, _)| *op)
        .collect();

    let (
        output_elems_per_step,
        output_buffer_len,
        flops_per_call,
        bytes_per_call,
        working_set_bytes,
        mlir_source,
    ) = match k_sched.target {
        ExecutionTarget::Cpu { .. } => {
            let out_len = tile_steps.saturating_mul(out_stride);
            let working_bytes = (hot_columns.len().saturating_mul(cap).saturating_add(out_len)).saturating_mul(4) as u64;
            let traffic_bytes = if has_scan_or_compact {
                ((hot_columns.len().saturating_add(mutated_count)).saturating_mul(cap).saturating_mul(tile_steps).saturating_add(out_len)).saturating_mul(4) as u64
            } else {
                ((hot_columns.len().saturating_add(mutated_count)).saturating_mul(cap).saturating_add(out_len)).saturating_mul(4) as u64
            };
            let red_flops = (k_red as u64).saturating_mul(cap as u64).saturating_mul(tile_steps as u64);
            let total_flops = per_row_body_flops.saturating_mul(cap as u64).saturating_mul(tile_steps as u64).saturating_add(red_flops);
            let mlir = if let Some(ref st_low) = lowered_stencil {
                emit_cpu_stencil2d_plan(
                    &entry_symbol,
                    cap,
                    simd_lanes,
                    tile_steps,
                    dynamic_capacity,
                    &hot_columns,
                    &tbl.params,
                    st_low,
                )?
            } else if has_scan_or_compact {
                emit_cpu_scan_compact_plan(
                    &entry_symbol,
                    cap,
                    simd_lanes,
                    tile_steps,
                    dynamic_capacity,
                    &hot_columns,
                    &tbl.params,
                    &lowered_reduces,
                    &lowered_updates,
                    &lowered_scans,
                    &lowered_compacts,
                )?
            } else {
                emit_cpu_vector_plan(
                    &entry_symbol,
                    cap,
                    simd_lanes,
                    tile_steps,
                    dynamic_capacity,
                    &hot_columns,
                    &tbl.params,
                    &lowered_reduces,
                    &lowered_updates,
                )?
            };
            (out_stride, out_len, total_flops, traffic_bytes, working_bytes, mlir)
        }
        ExecutionTarget::Gpu { .. } => {
            let elems_per_step = out_stride.saturating_mul(if effective_gpu_tree_reduce {
                gpu_num_workgroups
            } else {
                cap
            });
            let out_len = tile_steps.saturating_mul(elems_per_step);
            let working_bytes = (hot_columns.len().saturating_mul(cap).saturating_add(out_len)).saturating_mul(4) as u64;
            let traffic_bytes = if has_scan_or_compact {
                ((hot_columns.len().saturating_add(mutated_count)).saturating_mul(cap).saturating_mul(tile_steps).saturating_add(out_len)).saturating_mul(4) as u64
            } else if k_sched.stage_workgroup_shared || effective_gpu_tree_reduce {
                ((hot_columns.len().saturating_add(mutated_count)).saturating_mul(cap).saturating_add(out_len)).saturating_mul(4) as u64
            } else {
                ((hot_columns.len().saturating_add(mutated_count)).saturating_mul(cap).saturating_mul(tile_steps).saturating_add(out_len)).saturating_mul(4) as u64
            };
            let tree_flops = if !lowered_reduces.is_empty() && effective_gpu_tree_reduce {
                (k_red as u64)
                    .saturating_mul(cap.div_ceil(gpu_workgroup_size) as u64)
                    .saturating_mul(gpu_workgroup_size as u64)
                    .saturating_mul(tile_steps as u64)
            } else {
                0
            };
            let total_flops = per_row_body_flops.saturating_mul(cap as u64).saturating_mul(tile_steps as u64).saturating_add(tree_flops);
            let mlir = if let Some(ref st_low) = lowered_stencil {
                emit_gpu_spirv_stencil2d_plan(
                    &entry_symbol,
                    cap,
                    gpu_workgroup_size,
                    gpu_num_workgroups,
                    tile_steps,
                    dynamic_capacity,
                    &hot_columns,
                    &tbl.params,
                    st_low,
                )?
            } else if has_scan_or_compact {
                emit_gpu_cooperative_scan_compact_plan(
                    &entry_symbol,
                    cap,
                    gpu_workgroup_size,
                    tile_steps,
                    dynamic_capacity,
                    &hot_columns,
                    &tbl.params,
                    &lowered_reduces,
                    &lowered_updates,
                    &lowered_scans,
                    &lowered_compacts,
                )?
            } else {
                emit_gpu_spirv_plan(
                    &entry_symbol,
                    cap,
                    gpu_workgroup_size,
                    gpu_num_workgroups,
                    tile_steps,
                    k_sched.stage_workgroup_shared,
                    effective_gpu_tree_reduce,
                    dynamic_capacity,
                    &hot_columns,
                    &tbl.params,
                    &lowered_reduces,
                    &lowered_updates,
                )?
            };
            (
                elems_per_step,
                out_len,
                total_flops,
                traffic_bytes,
                working_bytes,
                mlir,
            )
        }
    };

    Ok(CompiledKernelPlan {
        spec_name: spec.name.clone(),
        schedule_name: sched.name.clone(),
        kernel_name: k_spec.name.clone(),
        entry_symbol,
        target: k_sched.target.clone(),
        reduce_op,
        extra_reduce_ops,
        capacity: cap,
        tile_steps,
        simd_lanes,
        gpu_workgroup_size,
        gpu_num_workgroups,
        stage_workgroup_shared: k_sched.stage_workgroup_shared,
        gpu_tree_reduce: effective_gpu_tree_reduce,
        gpu_single_workgroup,
        device_local_vram: k_sched.device_local_vram,
        hot_columns,
        num_params: tbl.params.len(),
        output_elems_per_step,
        output_buffer_len,
        flops_per_call,
        bytes_per_call,
        working_set_bytes,
        mlir_source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched_ast::parse_schedule_sexp;
    use erminea_spec::parse_spec_sexp;

    #[test]
    fn mixed_int_f32_mul_wgsl_guards_and_sched_bounds() {
        let src = r#"
        (spec ir_r5
          (table T (key id u32) (capacity 8) (col y f32))
          (kernel k (table T) (update y (* id 0.5))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse ir_r5");
        let mul_e = Expr::Mul(Box::new(Expr::Col("id".into())), Box::new(Expr::LitF32(0.5)));
        let low_m = lower_typed_expr_for_mlir(
            &spec.tables[0],
            &mul_e,
            IrType::F32,
            false,
            SinApproxMode::ChebyshevDeg7Fma,
            0.0,
        )
        .expect("lower (* id 0.5)");
        assert!(matches!(low_m, LoweredExpr::Mul(IrType::F32, _, _)));

        let st_src = r#"
        (spec st_r5
          (table G (key id u32) (capacity 64) (grid w h)
            (param w i32 8 (range 1 64))
            (param h i32 8 (range 1 64))
            (col u f32)
            (col v f32))
          (kernel blur (table G)
            (stencil_2d (border clamp) (axis x) (radius 1 1)
              (acc (s f32 0.0))
              (step (next (s (+ s (nb u)))))
              (commit (update v (* s 0.33333334))))))
        "#;
        let st_spec = parse_spec_sexp(st_src).expect("parse st_r5");
        let bad_steps = parse_schedule_sexp(
            r#"(schedule s_steps
              (binds_spec st_r5)
              (layout G (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols u v)))
              (kernel_schedule blur (target gpu "spirv1.6-vulkan1.3") (tile_steps 2)))"#,
        )
        .expect("parse s_steps");
        assert!(compile_webgpu_wgsl_kernel(&st_spec, &bad_steps, None).is_err());

        let bad_cold = parse_schedule_sexp(
            r#"(schedule s_cold
              (binds_spec st_r5)
              (layout G (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols v)) (cold (soa (align 64)) (cols u)))
              (kernel_schedule blur (target gpu "spirv1.6-vulkan1.3") (tile_steps 1)))"#,
        )
        .expect("parse s_cold");
        assert!(compile_webgpu_wgsl_kernel(&st_spec, &bad_cold, None).is_err());

        let bad_lanes = parse_schedule_sexp(
            r#"(schedule s_lanes
              (binds_spec st_r5)
              (layout G (hot (aosoa (lanes 0) (align 64)) (cols u v)))
              (kernel_schedule blur (target cpu "+avx2") (tile_steps 1)))"#,
        )
        .expect("parse s_lanes");
        assert!(compile_kernel_plan(&st_spec, &bad_lanes, None).is_err());

        assert!(parse_schedule_sexp(
            r#"(schedule s_huge
              (binds_spec ir_r5)
              (layout T (hot (aosoa (lanes 8) (align 64)) (cols y)))
              (kernel_schedule k (target cpu "+avx2") (tile_steps 10000000000000000000)))"#
        )
        .is_err());
    }
}


