//! `interp`: Fast slot-indexed pure reference interpreter for typed `SpecModule` tables
//! (`f32`, `i32`, `u32`), bitwise/comparison masks, `(where ...)` filters, and
//! `add` / `min` / `max` / `count` reductions.

use crate::ast::{
    BinIntOp, Expr, KernelSpec, LogicOp, LookupMode, ParamSpec, ReduceOp, RelOp, ScalarType,
    ScanMode, SpecModule, Stencil2dSpec, StencilAxis, StencilBorder, TableSpec,
};
use std::collections::HashMap;

/// Typed column storage buffer supporting lossless 32-bit raw word transport (`u32`) to/from
/// compiled CPU `.so` (`_mlir_ciface_`) and GPU Vulkan SPIR-V `StorageBuffer`s.
#[derive(Debug, Clone, PartialEq)]
pub enum ColBuffer {
    F32(Vec<f32>),
    I32(Vec<i32>),
    U32(Vec<u32>),
}

impl ColBuffer {
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn scalar_type(&self) -> ScalarType {
        match self {
            Self::F32(_) => ScalarType::F32,
            Self::I32(_) => ScalarType::I32,
            Self::U32(_) => ScalarType::U32,
        }
    }

    pub fn to_raw_u32_words(&self) -> Vec<u32> {
        match self {
            Self::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
            Self::I32(v) => v.iter().map(|&x| x as u32).collect(),
            Self::U32(v) => v.clone(),
        }
    }

    pub fn update_from_raw_u32_words(&mut self, words: &[u32]) {
        match self {
            Self::F32(v) => {
                assert_eq!(v.len(), words.len());
                for (dst, &w) in v.iter_mut().zip(words) {
                    *dst = f32::from_bits(w);
                }
            }
            Self::I32(v) => {
                assert_eq!(v.len(), words.len());
                for (dst, &w) in v.iter_mut().zip(words) {
                    *dst = w as i32;
                }
            }
            Self::U32(v) => {
                assert_eq!(v.len(), words.len());
                v.copy_from_slice(words);
            }
        }
    }

    pub fn all_finite(&self) -> bool {
        match self {
            Self::F32(v) => v.iter().all(|x| x.is_finite()),
            Self::I32(_) | Self::U32(_) => true,
        }
    }

    pub fn max_abs_diff(&self, other: &Self) -> f64 {
        match (self, other) {
            (Self::F32(a), Self::F32(b)) => a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let diff = ((x as f64) - (y as f64)).abs();
                    if x.to_bits() != y.to_bits() && (x.is_nan() || y.is_nan() || diff.is_nan()) {
                        f64::INFINITY
                    } else {
                        diff
                    }
                })
                .fold(0.0f64, f64::max),
            (Self::I32(a), Self::I32(b)) => a
                .iter()
                .zip(b)
                .map(|(&x, &y)| ((x as i64) - (y as i64)).unsigned_abs() as f64)
                .fold(0.0f64, f64::max),
            (Self::U32(a), Self::U32(b)) => a
                .iter()
                .zip(b)
                .map(|(&x, &y)| x.abs_diff(y) as f64)
                .fold(0.0f64, f64::max),
            _ => f64::INFINITY,
        }
    }
}

/// Deterministically synthesizes initial `f32`, `i32`, and `u32` column buffers within each
/// column's declared `(range lo hi)`.
pub fn synthesize_typed_columns(table: &TableSpec) -> HashMap<String, ColBuffer> {
    let cap = table.capacity;
    let mut map = HashMap::new();

    for (col_idx, col) in table.columns.iter().enumerate() {
        let prime_stride = 7usize + (col_idx * 6);
        match col.ty {
            ScalarType::F32 => {
                let (lo, hi) = col.range.unwrap_or((0.0, 1.0));
                let span = (hi - lo).max(0.0);
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    let perm = ((row * prime_stride) + col_idx * 3) % cap.max(1);
                    let frac = ((perm as f32) + 0.5) / (cap.max(1) as f32);
                    vals.push(lo + span * frac);
                }
                map.insert(col.name.clone(), ColBuffer::F32(vals));
            }
            ScalarType::I32 => {
                let (lo, hi) = col.int_range.unwrap_or((0, 100));
                let span = ((hi - lo).max(0) as u64).saturating_add(1).max(1);
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    let h = ((row as u64).wrapping_mul(prime_stride as u64))
                        .wrapping_add((col_idx as u64) * 19);
                    let v = lo + ((h % span) as i64);
                    vals.push(v as i32);
                }
                map.insert(col.name.clone(), ColBuffer::I32(vals));
            }
            ScalarType::U8 => {
                let (lo, hi) = col.int_range.unwrap_or((0, u8::MAX as i64));
                let lo_u = lo.clamp(0, u8::MAX as i64) as u64;
                let hi_u = hi.clamp(lo.clamp(0, u8::MAX as i64), u8::MAX as i64) as u64;
                let span = (hi_u - lo_u).saturating_add(1).max(1);
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    let h = ((row as u64).wrapping_mul(prime_stride as u64))
                        .wrapping_add((col_idx as u64) * 13);
                    vals.push(((lo_u + (h % span)) & 0xFF) as u32);
                }
                map.insert(col.name.clone(), ColBuffer::U32(vals));
            }
            ScalarType::U16 => {
                let (lo, hi) = col.int_range.unwrap_or((0, u16::MAX as i64));
                let lo_u = lo.clamp(0, u16::MAX as i64) as u64;
                let hi_u = hi.clamp(lo.clamp(0, u16::MAX as i64), u16::MAX as i64) as u64;
                let span = (hi_u - lo_u).saturating_add(1).max(1);
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    let h = ((row as u64).wrapping_mul(prime_stride as u64))
                        .wrapping_add((col_idx as u64) * 13);
                    vals.push(((lo_u + (h % span)) & 0xFFFF) as u32);
                }
                map.insert(col.name.clone(), ColBuffer::U32(vals));
            }
            ScalarType::I16 => {
                let (lo, hi) = col.int_range.unwrap_or((i16::MIN as i64, i16::MAX as i64));
                let lo_i = lo.clamp(i16::MIN as i64, i16::MAX as i64);
                let hi_i = hi.clamp(lo_i, i16::MAX as i64);
                let span = ((hi_i - lo_i).max(0) as u64).saturating_add(1).max(1);
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    let h = ((row as u64).wrapping_mul(prime_stride as u64))
                        .wrapping_add((col_idx as u64) * 19);
                    let v = lo_i + ((h % span) as i64);
                    vals.push((v as i16) as i32);
                }
                map.insert(col.name.clone(), ColBuffer::I32(vals));
            }
            ScalarType::U32 => {
                let (lo, hi) = col.int_range.unwrap_or((0, 255));
                let lo_u = lo.max(0) as u64;
                let hi_u = hi.max(lo) as u64;
                let span = (hi_u - lo_u).saturating_add(1).max(1);
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    let h = ((row as u64).wrapping_mul(prime_stride as u64))
                        .wrapping_add((col_idx as u64) * 13);
                    let v = lo_u + (h % span);
                    vals.push(v as u32);
                }
                map.insert(col.name.clone(), ColBuffer::U32(vals));
            }
            ScalarType::Bool => {
                let mut vals = Vec::with_capacity(cap);
                for row in 0..cap {
                    vals.push(((row.wrapping_mul(prime_stride) + col_idx) & 1) as u32);
                }
                map.insert(col.name.clone(), ColBuffer::U32(vals));
            }
            _ => {}
        }
    }
    map
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Val {
    F32(f32),
    I32(i32),
    U32(u32),
    Bool(bool),
}

impl Val {
    #[inline]
    fn as_f32(self) -> f32 {
        match self {
            Self::F32(v) => v,
            Self::I32(v) => v as f32,
            Self::U32(v) => v as f32,
            Self::Bool(b) => if b { 1.0 } else { 0.0 },
        }
    }

    #[inline]
    fn as_i32(self) -> i32 {
        match self {
            Self::I32(v) => v,
            Self::U32(v) => v as i32,
            Self::F32(v) => v as i32,
            Self::Bool(b) => i32::from(b),
        }
    }

    #[inline]
    fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            Self::I32(v) => v as u32,
            Self::F32(v) => v as u32,
            Self::Bool(b) => u32::from(b),
        }
    }

    #[inline]
    fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::I32(v) => v != 0,
            Self::U32(v) => v != 0,
            Self::F32(v) => v != 0.0,
        }
    }
}

/// Hardware degree-5 constrained minimax polynomial coefficients for `2^(-f)` on `f in [0, 1]`.
/// Certified supremum error `|P5(f) - 2^(-f)| <= 2.75e-7` with exact endpoints `P5(0)=1.0, P5(1)=0.5`.
pub const EXP_NEG_LOG2E: f32 = std::f32::consts::LOG2_E;
pub const EXP_NEG_P5_COEFFS: [f32; 6] = [
    f32::from_bits(0x3f80_0000), //  1.000000000e+00
    f32::from_bits(0xbf31_71b7), // -6.931414008e-01
    f32::from_bits(0x3e75_eece), //  2.401687801e-01
    f32::from_bits(0xbd62_6f14), // -5.528171360e-02
    f32::from_bits(0x3c16_c35c), //  9.201850742e-03
    f32::from_bits(0xba78_629a), // -9.475141997e-04
];

/// Evaluates the exact IEEE-754 hardware polynomial lowering of `(exp_neg x)`.
#[inline]
pub fn eval_exp_neg_poly_f32(x: f32, contract_fma: bool) -> f32 {
    let u = x.clamp(0.0, 87.0);
    let t = u * EXP_NEG_LOG2E;
    let k = t as i32;
    let f = t - (k as f32);
    let mut p = EXP_NEG_P5_COEFFS[5];
    for i in (0..5).rev() {
        let c = EXP_NEG_P5_COEFFS[i];
        p = if contract_fma {
            p.mul_add(f, c)
        } else {
            p * f + c
        };
    }
    let scale = f32::from_bits(((127i32 - k) << 23) as u32);
    p * scale
}

/// Smallest positive IEEE-754 normal `f32` (`2^-126`, `0x0080_0000`) used to guard `(log2 x)`.
pub const LOG2_MIN_NORM: f32 = f32::from_bits(0x0080_0000);
/// 23-bit mantissa fraction of `sqrt(2)` (`0x3fb5_04f3 & 0x007f_ffff`) used to fold `m in [sqrt(0.5), sqrt(2))`.
pub const LOG2_SQRT2_MANT_BITS: u32 = 0x0035_04f3;
/// Division-free degree-7 Chebyshev polynomial coefficients `c0..c7` for `log2(1 + d) / d` on `d in [sqrt(0.5)-1, sqrt(2)-1]`.
/// Certified `f32` supremum error `<= 1.6e-7` (~1.2 ULP) and bit-exact at `d = 0` (`log2(2^k) == k`).
pub const LOG2_P7_COEFFS: [f32; 8] = [
    f32::from_bits(0x3fb8_aa3b), //  1.442695022e+00
    f32::from_bits(0xbf38_aa96), // -7.213529348e-01
    f32::from_bits(0x3ef6_3ab7), //  4.809167087e-01
    f32::from_bits(0xbeb8_6f6f), // -3.602251709e-01
    f32::from_bits(0x3e93_1787), //  2.872888744e-01
    f32::from_bits(0xbe7f_411d), // -2.492718250e-01
    f32::from_bits(0x3e6e_3c7a), //  2.326525748e-01
    f32::from_bits(0xbe12_2f9c), // -1.427597404e-01
];

/// Evaluates the exact IEEE-754 hardware bitcast + 7-FMA lowering of `(log2 x)`.
#[inline]
pub fn eval_log2_poly_f32(x: f32, contract_fma: bool) -> f32 {
    let u = if x > LOG2_MIN_NORM { x } else { LOG2_MIN_NORM };
    let bits = u.to_bits();
    let mant = bits & 0x007f_ffff;
    let over = i32::from(mant > LOG2_SQRT2_MANT_BITS);
    let e = (((bits >> 23) as i32) - 127) + over;
    let m_exp = if over != 0 { 0x3f00_0000 } else { 0x3f80_0000 };
    let m = f32::from_bits(mant | m_exp);
    let d = m - 1.0;
    let mut p = LOG2_P7_COEFFS[7];
    for i in (0..7).rev() {
        let c = LOG2_P7_COEFFS[i];
        p = if contract_fma {
            p.mul_add(d, c)
        } else {
            p * d + c
        };
    }
    let ef = e as f32;
    if contract_fma {
        d.mul_add(p, ef)
    } else {
        d * p + ef
    }
}

/// Constrained degree-6 minimax polynomial coefficients `c0..c6` for `2^f` on `f in [0, 1]`.
/// Exact at both endpoints `Q6(0) = 1.0` and `Q6(1) = 2.0` (`C0`-continuous across octaves), max `f32` error `<= 2.0e-7`.
pub const EXP2_P6_COEFFS: [f32; 7] = [
    f32::from_bits(0x3f80_0000), // 1.000000000e+00
    f32::from_bits(0x3f31_7217), // 6.931471229e-01
    f32::from_bits(0x3e75_fe7a), // 2.402285635e-01
    f32::from_bits(0x3d63_4556), // 5.548604578e-02
    f32::from_bits(0x3c1e_9160), // 9.678214788e-03
    f32::from_bits(0x3aa2_adae), // 1.241137972e-03
    f32::from_bits(0x3965_8673), // 2.188922808e-04
];

/// Evaluates the exact IEEE-754 hardware floor-split + 6-FMA lowering of `(exp2 x)`.
#[inline]
pub fn eval_exp2_poly_f32(x: f32, contract_fma: bool) -> f32 {
    let u = x.clamp(-126.0, 126.0);
    let ti = u as i32;
    let k = ti - i32::from((ti as f32) > u);
    let f = u - (k as f32);
    let mut p = EXP2_P6_COEFFS[6];
    for i in (0..6).rev() {
        let c = EXP2_P6_COEFFS[i];
        p = if contract_fma {
            p.mul_add(f, c)
        } else {
            p * f + c
        };
    }
    let scale = f32::from_bits(((k + 127) << 23) as u32);
    p * scale
}

#[inline]
pub fn eval_lookup_index(coord: i32, dim: i32, mode: LookupMode) -> usize {
    if dim <= 1 {
        return 0;
    }
    match mode {
        LookupMode::Clamp => coord.clamp(0, dim - 1) as usize,
        LookupMode::Wrap => {
            let r = coord % dim;
            (if r < 0 { r + dim } else { r }) as usize
        }
        LookupMode::Reflect101 => {
            let dim64 = dim as i64;
            let mut c = coord as i64;
            if c < 0 {
                c = -c;
            }
            if c >= dim64 {
                c = 2 * dim64 - 2 - c;
            }
            c.clamp(0, dim64 - 1) as usize
        }
    }
}

enum SlotExpr {
    Col(usize),
    ColBool(usize),
    Param(Val),
    Local(usize),
    Nb(usize),
    Let(Vec<(usize, SlotExpr)>, Box<SlotExpr>),
    LitF32(f32),
    LitI32(i32),
    LitU32(u32),
    LitBool(bool),
    Add(Box<SlotExpr>, Box<SlotExpr>),
    Sub(Box<SlotExpr>, Box<SlotExpr>),
    Mul(Box<SlotExpr>, Box<SlotExpr>),
    Div(Box<SlotExpr>, Box<SlotExpr>),
    Neg(Box<SlotExpr>),
    Abs(Box<SlotExpr>),
    Min(Box<SlotExpr>, Box<SlotExpr>),
    Max(Box<SlotExpr>, Box<SlotExpr>),
    Clamp(Box<SlotExpr>, Box<SlotExpr>, Box<SlotExpr>),
    Fma(Box<SlotExpr>, Box<SlotExpr>, Box<SlotExpr>),
    Sin2Pi(Box<SlotExpr>),
    ExpNeg(Box<SlotExpr>),
    Sqrt(Box<SlotExpr>),
    Log2(Box<SlotExpr>),
    Exp2(Box<SlotExpr>),
    FractUnit(Box<SlotExpr>),
    Lookup {
        slot: usize,
        idx: Box<SlotExpr>,
        mode: LookupMode,
    },
    Lookup2d {
        slot: usize,
        x: Box<SlotExpr>,
        y: Box<SlotExpr>,
        mode: LookupMode,
        width: i32,
        height: i32,
    },
    BitOp(BinIntOp, Box<SlotExpr>, Box<SlotExpr>),
    Cmp(RelOp, Box<SlotExpr>, Box<SlotExpr>),
    Logic(LogicOp, Box<SlotExpr>, Box<SlotExpr>),
    Not(Box<SlotExpr>),
    If(Box<SlotExpr>, Box<SlotExpr>, Box<SlotExpr>),
    Where {
        cond: Box<SlotExpr>,
        val: Box<SlotExpr>,
        target_ty: ScalarType,
        identity: Val,
    },
    RowId,
    ToF32(Box<SlotExpr>),
    ToI32(Box<SlotExpr>),
    ToU32(Box<SlotExpr>),
    UnpackU8(Box<SlotExpr>, u8),
    PackU8x4([Box<SlotExpr>; 4]),
}

#[derive(Clone, Default)]
struct CompileCtx {
    key_name: String,
    param_vals: HashMap<String, (ScalarType, Val)>,
    locals: HashMap<String, (usize, ScalarType)>,
    nb_slots: HashMap<String, usize>,
    grid_wh: Option<(i32, i32)>,
    next_local: usize,
}

fn normalize_exec_scalar(ty: ScalarType) -> ScalarType {
    match ty {
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 => ScalarType::U32,
        ScalarType::I16 | ScalarType::I32 => ScalarType::I32,
        ScalarType::F32 => ScalarType::F32,
        ScalarType::Bool => ScalarType::Bool,
        other => other,
    }
}

fn join_scalar_hints(a: Option<ScalarType>, b: Option<ScalarType>) -> Option<ScalarType> {
    match (a.map(normalize_exec_scalar), b.map(normalize_exec_scalar)) {
        (Some(ScalarType::F32), _) | (_, Some(ScalarType::F32)) => Some(ScalarType::F32),
        (Some(ta), _) => Some(ta),
        (None, tb) => tb,
    }
}

fn infer_hint_ctx(
    expr: &Expr,
    col_tys: &HashMap<String, ScalarType>,
    ctx: &CompileCtx,
) -> Option<ScalarType> {
    match expr {
        Expr::Col(c) => ctx
            .locals
            .get(c)
            .map(|(_, ty)| *ty)
            .or_else(|| ctx.param_vals.get(c).map(|(ty, _)| *ty))
            .or_else(|| col_tys.get(c).copied())
            .or_else(|| if c == &ctx.key_name { Some(ScalarType::U32) } else { None })
            .map(normalize_exec_scalar),
        Expr::Nb(c) => col_tys.get(c).copied().map(normalize_exec_scalar),
        Expr::Lookup { col, .. } | Expr::Lookup2d { col, .. } => {
            col_tys.get(col).copied().map(normalize_exec_scalar)
        }
        Expr::Let(bs, body) => {
            let mut sub = ctx.clone();
            for (var, ve) in bs {
                let ty = infer_hint_ctx(ve, col_tys, &sub).unwrap_or(ScalarType::I32);
                let id = sub.next_local;
                sub.next_local += 1;
                sub.locals.insert(var.clone(), (id, ty));
            }
            infer_hint_ctx(body, col_tys, &sub)
        }
        Expr::LitF32(_)
        | Expr::Sin2Pi(_)
        | Expr::ExpNeg(_)
        | Expr::Sqrt(_)
        | Expr::Log2(_)
        | Expr::Exp2(_)
        | Expr::FractUnit(_)
        | Expr::Fma(_, _, _)
        | Expr::ToF32(_) => Some(ScalarType::F32),
        Expr::ToI32(_) => Some(ScalarType::I32),
        Expr::ToU32(_) | Expr::UnpackU8(_, _) | Expr::PackU8x4(_) => Some(ScalarType::U32),
        Expr::LitBool(_) | Expr::Cmp(_, _, _) | Expr::Logic(_, _, _) | Expr::Not(_) => {
            Some(ScalarType::Bool)
        }
        Expr::LitInt(_) => None,
        Expr::Neg(a) | Expr::Abs(a) => infer_hint_ctx(a, col_tys, ctx),
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Min(a, b)
        | Expr::Max(a, b) => join_scalar_hints(
            infer_hint_ctx(a, col_tys, ctx),
            infer_hint_ctx(b, col_tys, ctx),
        ),
        Expr::BitOp(_, a, b) => infer_hint_ctx(a, col_tys, ctx)
            .or_else(|| infer_hint_ctx(b, col_tys, ctx))
            .map(normalize_exec_scalar),
        Expr::Clamp(a, b, c) => join_scalar_hints(
            join_scalar_hints(
                infer_hint_ctx(a, col_tys, ctx),
                infer_hint_ctx(b, col_tys, ctx),
            ),
            infer_hint_ctx(c, col_tys, ctx),
        ),
        Expr::If(_, t, f) | Expr::SelectGe(_, _, t, f) => join_scalar_hints(
            infer_hint_ctx(t, col_tys, ctx),
            infer_hint_ctx(f, col_tys, ctx),
        ),
        Expr::Where(_, v) => infer_hint_ctx(v, col_tys, ctx).or(Some(ScalarType::F32)),
    }
}

impl SlotExpr {
    fn coerce_to(self, target: ScalarType) -> Self {
        match normalize_exec_scalar(target) {
            ScalarType::F32 => match self {
                Self::LitF32(_) | Self::ToF32(_) => self,
                other => Self::ToF32(Box::new(other)),
            },
            ScalarType::U32 => match self {
                Self::LitU32(_) | Self::ToU32(_) | Self::RowId => self,
                other => Self::ToU32(Box::new(other)),
            },
            ScalarType::I32 => match self {
                Self::LitI32(_) | Self::ToI32(_) => self,
                other => Self::ToI32(Box::new(other)),
            },
            _ => self,
        }
    }

    fn compile_ctx(
        expr: &Expr,
        col_index: &HashMap<String, usize>,
        col_tys: &HashMap<String, ScalarType>,
        ctx: &mut CompileCtx,
        hint: Option<ScalarType>,
        monoid_op: ReduceOp,
    ) -> Result<Self, String> {
        let reduce_identity = monoid_op;
        match expr {
            Expr::Col(name) => {
                if let Some(&(local_id, _)) = ctx.locals.get(name) {
                    Ok(Self::Local(local_id))
                } else if let Some(&(_, pval)) = ctx.param_vals.get(name) {
                    Ok(Self::Param(pval))
                } else if let Some(&slot) = col_index.get(name) {
                    if col_tys.get(name) == Some(&ScalarType::Bool) {
                        Ok(Self::ColBool(slot))
                    } else {
                        Ok(Self::Col(slot))
                    }
                } else if name == &ctx.key_name {
                    Ok(Self::RowId)
                } else {
                    Err(format!("unbound column `{name}` in Spec kernel"))
                }
            }
            Expr::Nb(name) => ctx
                .nb_slots
                .get(name)
                .copied()
                .map(Self::Nb)
                .ok_or_else(|| format!("`(nb {name})` is only valid inside `(stencil_2d ...)`")),
            Expr::Let(bindings, body) => {
                let saved_locals = ctx.locals.clone();
                let mut compiled_bs = Vec::with_capacity(bindings.len());
                for (var, ve) in bindings {
                    let vty = infer_hint_ctx(ve, col_tys, ctx).unwrap_or(ScalarType::I32);
                    let ce =
                        Self::compile_ctx(ve, col_index, col_tys, ctx, Some(vty), reduce_identity)?;
                    let id = ctx.next_local;
                    ctx.next_local += 1;
                    ctx.locals.insert(var.clone(), (id, vty));
                    compiled_bs.push((id, ce));
                }
                let cb = Self::compile_ctx(body, col_index, col_tys, ctx, hint, reduce_identity)?;
                ctx.locals = saved_locals;
                Ok(Self::Let(compiled_bs, Box::new(cb)))
            }
            Expr::LitF32(v) => Ok(Self::LitF32(*v)),
            Expr::LitBool(b) => Ok(Self::LitBool(*b)),
            Expr::LitInt(iv) => match hint {
                Some(ScalarType::F32) => Ok(Self::LitF32(*iv as f32)),
                Some(ScalarType::U32 | ScalarType::U16 | ScalarType::U8) => {
                    Ok(Self::LitU32(*iv as u32))
                }
                _ => Ok(Self::LitI32(*iv as i32)),
            },
            Expr::Add(a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Add(
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Sub(a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Sub(
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Mul(a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Mul(
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Div(a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Div(
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Neg(a) => {
                let h = normalize_exec_scalar(
                    infer_hint_ctx(a, col_tys, ctx)
                        .or(hint)
                        .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Neg(Box::new(
                    Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?
                        .coerce_to(h),
                )))
            }
            Expr::Abs(a) => {
                let h = normalize_exec_scalar(
                    infer_hint_ctx(a, col_tys, ctx)
                        .or(hint)
                        .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Abs(Box::new(
                    Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?
                        .coerce_to(h),
                )))
            }
            Expr::Min(a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Min(
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Max(a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Max(
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Clamp(x, lo, hi) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        join_scalar_hints(
                            infer_hint_ctx(x, col_tys, ctx),
                            infer_hint_ctx(lo, col_tys, ctx),
                        ),
                        infer_hint_ctx(hi, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Clamp(
                    Box::new(Self::compile_ctx(x, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(lo, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                    Box::new(Self::compile_ctx(hi, col_index, col_tys, ctx, Some(h), reduce_identity)?.coerce_to(h)),
                ))
            }
            Expr::Fma(a, b, c) => Ok(Self::Fma(
                Box::new(Self::compile_ctx(
                    a,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::F32),
                    reduce_identity,
                )?),
                Box::new(Self::compile_ctx(
                    b,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::F32),
                    reduce_identity,
                )?),
                Box::new(Self::compile_ctx(
                    c,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::F32),
                    reduce_identity,
                )?),
            )),
            Expr::Sin2Pi(a) => Ok(Self::Sin2Pi(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::F32),
                reduce_identity,
            )?))),
            Expr::ExpNeg(a) => Ok(Self::ExpNeg(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::F32),
                reduce_identity,
            )?))),
            Expr::Sqrt(a) => Ok(Self::Sqrt(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::F32),
                reduce_identity,
            )?))),
            Expr::Log2(a) => Ok(Self::Log2(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::F32),
                reduce_identity,
            )?))),
            Expr::Exp2(a) => Ok(Self::Exp2(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::F32),
                reduce_identity,
            )?))),
            Expr::Lookup { col, idx, mode } => {
                let slot = col_index
                    .get(col)
                    .copied()
                    .ok_or_else(|| format!("unbound column `{col}` in `(lookup ...)`"))?;
                let idx_ty = infer_hint_ctx(idx, col_tys, ctx).unwrap_or(ScalarType::I32);
                Ok(Self::Lookup {
                    slot,
                    idx: Box::new(Self::compile_ctx(
                        idx,
                        col_index,
                        col_tys,
                        ctx,
                        Some(idx_ty),
                        reduce_identity,
                    )?),
                    mode: *mode,
                })
            }
            Expr::Lookup2d { col, x, y, mode } => {
                let slot = col_index
                    .get(col)
                    .copied()
                    .ok_or_else(|| format!("unbound column `{col}` in `(lookup_2d ...)`"))?;
                let (width, height) = ctx
                    .grid_wh
                    .ok_or_else(|| "`(lookup_2d ...)` requires `(grid <w> <h>)` on table".to_string())?;
                let x_ty = infer_hint_ctx(x, col_tys, ctx).unwrap_or(ScalarType::I32);
                let y_ty = infer_hint_ctx(y, col_tys, ctx).unwrap_or(ScalarType::I32);
                Ok(Self::Lookup2d {
                    slot,
                    x: Box::new(Self::compile_ctx(
                        x,
                        col_index,
                        col_tys,
                        ctx,
                        Some(x_ty),
                        reduce_identity,
                    )?),
                    y: Box::new(Self::compile_ctx(
                        y,
                        col_index,
                        col_tys,
                        ctx,
                        Some(y_ty),
                        reduce_identity,
                    )?),
                    mode: *mode,
                    width,
                    height,
                })
            }
            Expr::FractUnit(a) => Ok(Self::FractUnit(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::F32),
                reduce_identity,
            )?))),
            Expr::SelectGe(a, b, t, f) => {
                let ch = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .unwrap_or(ScalarType::I32),
                );
                let vh = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(t, col_tys, ctx),
                        infer_hint_ctx(f, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                let cmp = Self::Cmp(
                    RelOp::Ge,
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(ch), reduce_identity)?),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(ch), reduce_identity)?),
                );
                Ok(Self::If(
                    Box::new(cmp),
                    Box::new(Self::compile_ctx(t, col_index, col_tys, ctx, Some(vh), reduce_identity)?.coerce_to(vh)),
                    Box::new(Self::compile_ctx(f, col_index, col_tys, ctx, Some(vh), reduce_identity)?.coerce_to(vh)),
                ))
            }
            Expr::BitOp(op, a, b) => {
                let raw_h = normalize_exec_scalar(
                    infer_hint_ctx(a, col_tys, ctx)
                        .or_else(|| infer_hint_ctx(b, col_tys, ctx))
                        .or(hint)
                        .unwrap_or(ScalarType::U32),
                );
                let int_ty = if raw_h == ScalarType::I32 {
                    ScalarType::I32
                } else {
                    ScalarType::U32
                };
                Ok(Self::BitOp(
                    *op,
                    Box::new(
                        Self::compile_ctx(
                            a,
                            col_index,
                            col_tys,
                            ctx,
                            Some(int_ty),
                            reduce_identity,
                        )?
                        .coerce_to(int_ty),
                    ),
                    Box::new(
                        Self::compile_ctx(
                            b,
                            col_index,
                            col_tys,
                            ctx,
                            Some(int_ty),
                            reduce_identity,
                        )?
                        .coerce_to(int_ty),
                    ),
                ))
            }
            Expr::Cmp(op, a, b) => {
                let h = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(a, col_tys, ctx),
                        infer_hint_ctx(b, col_tys, ctx),
                    )
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::Cmp(
                    *op,
                    Box::new(Self::compile_ctx(a, col_index, col_tys, ctx, Some(h), reduce_identity)?),
                    Box::new(Self::compile_ctx(b, col_index, col_tys, ctx, Some(h), reduce_identity)?),
                ))
            }
            Expr::Logic(op, a, b) => Ok(Self::Logic(
                *op,
                Box::new(Self::compile_ctx(
                    a,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::Bool),
                    reduce_identity,
                )?),
                Box::new(Self::compile_ctx(
                    b,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::Bool),
                    reduce_identity,
                )?),
            )),
            Expr::Not(a) => Ok(Self::Not(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                Some(ScalarType::Bool),
                reduce_identity,
            )?))),
            Expr::If(c, t, f) => {
                let vh = normalize_exec_scalar(
                    join_scalar_hints(
                        infer_hint_ctx(t, col_tys, ctx),
                        infer_hint_ctx(f, col_tys, ctx),
                    )
                    .or(hint)
                    .unwrap_or(ScalarType::I32),
                );
                Ok(Self::If(
                    Box::new(Self::compile_ctx(
                        c,
                        col_index,
                        col_tys,
                        ctx,
                        Some(ScalarType::Bool),
                        reduce_identity,
                    )?),
                    Box::new(Self::compile_ctx(t, col_index, col_tys, ctx, Some(vh), reduce_identity)?.coerce_to(vh)),
                    Box::new(Self::compile_ctx(f, col_index, col_tys, ctx, Some(vh), reduce_identity)?.coerce_to(vh)),
                ))
            }
            Expr::Where(c, v) => {
                let target_ty = hint
                    .filter(|t| t.is_hot_kernel_scalar() && *t != ScalarType::Bool)
                    .or_else(|| infer_hint_ctx(v, col_tys, ctx))
                    .unwrap_or(ScalarType::F32);
                let identity = match target_ty {
                    ScalarType::I32 | ScalarType::I16 => Val::I32(monoid_op.identity_i32()),
                    ScalarType::U32 | ScalarType::U16 | ScalarType::U8 => {
                        Val::U32(monoid_op.identity_u32())
                    }
                    _ => Val::F32(monoid_op.identity_f32()),
                };
                Ok(Self::Where {
                    cond: Box::new(Self::compile_ctx(
                        c,
                        col_index,
                        col_tys,
                        ctx,
                        Some(ScalarType::Bool),
                        reduce_identity,
                    )?),
                    val: Box::new(Self::compile_ctx(
                        v,
                        col_index,
                        col_tys,
                        ctx,
                        Some(target_ty),
                        reduce_identity,
                    )?),
                    target_ty,
                    identity,
                })
            }
            Expr::ToF32(a) => Ok(Self::ToF32(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                None,
                reduce_identity,
            )?))),
            Expr::ToI32(a) => Ok(Self::ToI32(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                None,
                reduce_identity,
            )?))),
            Expr::ToU32(a) => Ok(Self::ToU32(Box::new(Self::compile_ctx(
                a,
                col_index,
                col_tys,
                ctx,
                None,
                reduce_identity,
            )?))),
            Expr::UnpackU8(a, lane) => Ok(Self::UnpackU8(
                Box::new(Self::compile_ctx(
                    a,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::U32),
                    reduce_identity,
                )?),
                *lane,
            )),
            Expr::PackU8x4([r, g, b, a]) => Ok(Self::PackU8x4([
                Box::new(Self::compile_ctx(
                    r,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::U32),
                    reduce_identity,
                )?),
                Box::new(Self::compile_ctx(
                    g,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::U32),
                    reduce_identity,
                )?),
                Box::new(Self::compile_ctx(
                    b,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::U32),
                    reduce_identity,
                )?),
                Box::new(Self::compile_ctx(
                    a,
                    col_index,
                    col_tys,
                    ctx,
                    Some(ScalarType::U32),
                    reduce_identity,
                )?),
            ])),
        }
    }

    #[inline]
    fn eval(&self, cols: &[ColBuffer], row: usize) -> Val {
        let mut locals = Vec::new();
        self.eval_ext(cols, row, &mut locals, &[])
    }

    #[inline]
    fn eval_ext(&self, cols: &[ColBuffer], row: usize, locals: &mut Vec<Val>, nbs: &[Val]) -> Val {
        match self {
            Self::Col(slot) => match &cols[*slot] {
                ColBuffer::F32(v) => Val::F32(v[row]),
                ColBuffer::I32(v) => Val::I32(v[row]),
                ColBuffer::U32(v) => Val::U32(v[row]),
            },
            Self::ColBool(slot) => match &cols[*slot] {
                ColBuffer::U32(v) => Val::Bool(v[row] != 0),
                ColBuffer::I32(v) => Val::Bool(v[row] != 0),
                ColBuffer::F32(v) => Val::Bool(v[row] != 0.0),
            },
            Self::Param(v) => *v,
            Self::RowId => Val::U32(row as u32),
            Self::Local(id) => locals[*id],
            Self::Nb(nb_id) => nbs[*nb_id],
            Self::Let(bs, body) => {
                for (id, ve) in bs {
                    let v = ve.eval_ext(cols, row, locals, nbs);
                    if locals.len() <= *id {
                        locals.resize(*id + 1, Val::I32(0));
                    }
                    locals[*id] = v;
                }
                body.eval_ext(cols, row, locals, nbs)
            }
            Self::LitF32(v) => Val::F32(*v),
            Self::LitI32(v) => Val::I32(*v),
            Self::LitU32(v) => Val::U32(*v),
            Self::LitBool(b) => Val::Bool(*b),
            Self::Add(a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::F32(x), Val::F32(y)) => Val::F32(x + y),
                (Val::I32(x), Val::I32(y)) => Val::I32(x.wrapping_add(y)),
                (Val::U32(x), Val::U32(y)) => Val::U32(x.wrapping_add(y)),
                (x, y) => Val::F32(x.as_f32() + y.as_f32()),
            },
            Self::Sub(a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::F32(x), Val::F32(y)) => Val::F32(x - y),
                (Val::I32(x), Val::I32(y)) => Val::I32(x.wrapping_sub(y)),
                (Val::U32(x), Val::U32(y)) => Val::U32(x.wrapping_sub(y)),
                (x, y) => Val::F32(x.as_f32() - y.as_f32()),
            },
            Self::Mul(a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::F32(x), Val::F32(y)) => Val::F32(x * y),
                (Val::I32(x), Val::I32(y)) => Val::I32(x.wrapping_mul(y)),
                (Val::U32(x), Val::U32(y)) => Val::U32(x.wrapping_mul(y)),
                (x, y) => Val::F32(x.as_f32() * y.as_f32()),
            },
            Self::Div(a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::F32(x), Val::F32(y)) => Val::F32(x / y),
                (Val::I32(x), Val::I32(y)) => Val::I32(if y != 0 { x.wrapping_div(y) } else { 0 }),
                (Val::U32(x), Val::U32(y)) => Val::U32(x.checked_div(y).unwrap_or(0)),
                (x, y) => Val::F32(x.as_f32() / y.as_f32()),
            },
            Self::Neg(a) => match a.eval_ext(cols, row, locals, nbs) {
                Val::F32(x) => Val::F32(-x),
                Val::I32(x) => Val::I32(x.wrapping_neg()),
                Val::U32(x) => Val::U32(x.wrapping_neg()),
                other => Val::F32(-other.as_f32()),
            },
            Self::Abs(a) => match a.eval_ext(cols, row, locals, nbs) {
                Val::F32(x) => Val::F32(x.abs()),
                Val::I32(x) => Val::I32(if x < 0 { x.wrapping_neg() } else { x }),
                other => other,
            },
            Self::Min(a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::F32(x), Val::F32(y)) => Val::F32(if x < y { x } else { y }),
                (Val::I32(x), Val::I32(y)) => Val::I32(x.min(y)),
                (Val::U32(x), Val::U32(y)) => Val::U32(x.min(y)),
                (x, y) => {
                    let xf = x.as_f32();
                    let yf = y.as_f32();
                    Val::F32(if xf < yf { xf } else { yf })
                }
            },
            Self::Max(a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::F32(x), Val::F32(y)) => Val::F32(if x > y { x } else { y }),
                (Val::I32(x), Val::I32(y)) => Val::I32(x.max(y)),
                (Val::U32(x), Val::U32(y)) => Val::U32(x.max(y)),
                (x, y) => {
                    let xf = x.as_f32();
                    let yf = y.as_f32();
                    Val::F32(if xf > yf { xf } else { yf })
                }
            },
            Self::Clamp(x, lo, hi) => {
                let hi_min = match (x.eval_ext(cols, row, locals, nbs), lo.eval_ext(cols, row, locals, nbs)) {
                    (Val::F32(a), Val::F32(b)) => Val::F32(if a > b { a } else { b }),
                    (Val::I32(a), Val::I32(b)) => Val::I32(a.max(b)),
                    (Val::U32(a), Val::U32(b)) => Val::U32(a.max(b)),
                    (a, b) => {
                        let af = a.as_f32();
                        let bf = b.as_f32();
                        Val::F32(if af > bf { af } else { bf })
                    }
                };
                match (hi_min, hi.eval_ext(cols, row, locals, nbs)) {
                    (Val::F32(a), Val::F32(b)) => Val::F32(if a < b { a } else { b }),
                    (Val::I32(a), Val::I32(b)) => Val::I32(a.min(b)),
                    (Val::U32(a), Val::U32(b)) => Val::U32(a.min(b)),
                    (a, b) => {
                        let af = a.as_f32();
                        let bf = b.as_f32();
                        Val::F32(if af < bf { af } else { bf })
                    }
                }
            }
            Self::Fma(a, b, c) => Val::F32(
                a.eval_ext(cols, row, locals, nbs)
                    .as_f32()
                    .mul_add(b.eval_ext(cols, row, locals, nbs).as_f32(), c.eval_ext(cols, row, locals, nbs).as_f32()),
            ),
            Self::Sin2Pi(a) => {
                let x = a.eval_ext(cols, row, locals, nbs).as_f32() as f64;
                Val::F32((std::f64::consts::TAU * x).sin() as f32)
            }
            Self::ExpNeg(a) => {
                let x = a.eval_ext(cols, row, locals, nbs).as_f32().clamp(0.0, 87.0) as f64;
                Val::F32((-x).exp() as f32)
            }
            Self::Sqrt(a) => {
                let x = a.eval_ext(cols, row, locals, nbs).as_f32().max(0.0);
                Val::F32(x.sqrt())
            }
            Self::Log2(a) => {
                let x = a.eval_ext(cols, row, locals, nbs).as_f32().max(LOG2_MIN_NORM) as f64;
                Val::F32(x.log2() as f32)
            }
            Self::Exp2(a) => {
                let x = a.eval_ext(cols, row, locals, nbs).as_f32().clamp(-126.0, 126.0) as f64;
                Val::F32(x.exp2() as f32)
            }
            Self::Lookup { slot, idx, mode } => {
                let i_val = idx.eval_ext(cols, row, locals, nbs).as_i32();
                let len = cols[*slot].len() as i32;
                let safe = eval_lookup_index(i_val, len, *mode);
                match &cols[*slot] {
                    ColBuffer::F32(v) => Val::F32(v[safe]),
                    ColBuffer::I32(v) => Val::I32(v[safe]),
                    ColBuffer::U32(v) => Val::U32(v[safe]),
                }
            }
            Self::Lookup2d {
                slot,
                x,
                y,
                mode,
                width,
                height,
            } => {
                let xv = x.eval_ext(cols, row, locals, nbs).as_i32();
                let yv = y.eval_ext(cols, row, locals, nbs).as_i32();
                let sx = eval_lookup_index(xv, *width, *mode);
                let sy = eval_lookup_index(yv, *height, *mode);
                let flat = (sy * (*width as usize) + sx).min(cols[*slot].len().saturating_sub(1));
                match &cols[*slot] {
                    ColBuffer::F32(v) => Val::F32(v[flat]),
                    ColBuffer::I32(v) => Val::I32(v[flat]),
                    ColBuffer::U32(v) => Val::U32(v[flat]),
                }
            }
            Self::FractUnit(a) => {
                let x = a.eval_ext(cols, row, locals, nbs).as_f32();
                Val::F32(if x >= 1.0 { x - 1.0 } else { x })
            }
            Self::BitOp(op, a, b) => match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                (Val::I32(x), Val::I32(y)) => {
                    let sh = (y as u32) & 31;
                    let r = match op {
                        BinIntOp::BitAnd => x & y,
                        BinIntOp::BitOr => x | y,
                        BinIntOp::BitXor => x ^ y,
                        BinIntOp::Shl => x.wrapping_shl(sh),
                        BinIntOp::Shr => x.wrapping_shr(sh),
                    };
                    Val::I32(r)
                }
                (Val::U32(x), Val::U32(y)) => {
                    let sh = y & 31;
                    let r = match op {
                        BinIntOp::BitAnd => x & y,
                        BinIntOp::BitOr => x | y,
                        BinIntOp::BitXor => x ^ y,
                        BinIntOp::Shl => x.wrapping_shl(sh),
                        BinIntOp::Shr => x.wrapping_shr(sh),
                    };
                    Val::U32(r)
                }
                (Val::I32(x), Val::U32(y)) => {
                    let sh = y & 31;
                    let yi = y as i32;
                    let r = match op {
                        BinIntOp::BitAnd => x & yi,
                        BinIntOp::BitOr => x | yi,
                        BinIntOp::BitXor => x ^ yi,
                        BinIntOp::Shl => x.wrapping_shl(sh),
                        BinIntOp::Shr => x.wrapping_shr(sh),
                    };
                    Val::I32(r)
                }
                (Val::U32(x), Val::I32(y)) => {
                    let yu = y as u32;
                    let sh = yu & 31;
                    let r = match op {
                        BinIntOp::BitAnd => x & yu,
                        BinIntOp::BitOr => x | yu,
                        BinIntOp::BitXor => x ^ yu,
                        BinIntOp::Shl => x.wrapping_shl(sh),
                        BinIntOp::Shr => x.wrapping_shr(sh),
                    };
                    Val::U32(r)
                }
                (la, rb) => {
                    let x = la.as_u32();
                    let y = rb.as_u32();
                    let sh = y & 31;
                    let r = match op {
                        BinIntOp::BitAnd => x & y,
                        BinIntOp::BitOr => x | y,
                        BinIntOp::BitXor => x ^ y,
                        BinIntOp::Shl => x.wrapping_shl(sh),
                        BinIntOp::Shr => x.wrapping_shr(sh),
                    };
                    Val::U32(r)
                }
            },
            Self::Cmp(op, a, b) => {
                let res = match (a.eval_ext(cols, row, locals, nbs), b.eval_ext(cols, row, locals, nbs)) {
                    (Val::F32(x), Val::F32(y)) => match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        RelOp::Lt => x < y,
                        RelOp::Le => x <= y,
                        RelOp::Gt => x > y,
                        RelOp::Ge => x >= y,
                    },
                    (Val::U32(x), Val::U32(y)) => match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        RelOp::Lt => x < y,
                        RelOp::Le => x <= y,
                        RelOp::Gt => x > y,
                        RelOp::Ge => x >= y,
                    },
                    (Val::I32(x), Val::I32(y)) => match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        RelOp::Lt => x < y,
                        RelOp::Le => x <= y,
                        RelOp::Gt => x > y,
                        RelOp::Ge => x >= y,
                    },
                    (Val::U32(x), Val::I32(y)) => {
                        let yu = y as u32;
                        match op {
                            RelOp::Eq => x == yu,
                            RelOp::Ne => x != yu,
                            RelOp::Lt => x < yu,
                            RelOp::Le => x <= yu,
                            RelOp::Gt => x > yu,
                            RelOp::Ge => x >= yu,
                        }
                    }
                    (Val::I32(x), Val::U32(y)) => {
                        let yi = y as i32;
                        match op {
                            RelOp::Eq => x == yi,
                            RelOp::Ne => x != yi,
                            RelOp::Lt => x < yi,
                            RelOp::Le => x <= yi,
                            RelOp::Gt => x > yi,
                            RelOp::Ge => x >= yi,
                        }
                    }
                    (x, y) => {
                        let xf = x.as_f32();
                        let yf = y.as_f32();
                        match op {
                            RelOp::Eq => xf == yf,
                            RelOp::Ne => xf != yf,
                            RelOp::Lt => xf < yf,
                            RelOp::Le => xf <= yf,
                            RelOp::Gt => xf > yf,
                            RelOp::Ge => xf >= yf,
                        }
                    }
                };
                Val::Bool(res)
            }
            Self::Logic(op, a, b) => {
                let pa = a.eval_ext(cols, row, locals, nbs).as_bool();
                let pb = b.eval_ext(cols, row, locals, nbs).as_bool();
                Val::Bool(match op {
                    LogicOp::And => pa && pb,
                    LogicOp::Or => pa || pb,
                })
            }
            Self::Not(a) => Val::Bool(!a.eval_ext(cols, row, locals, nbs).as_bool()),
            Self::If(c, t, f) => {
                if c.eval_ext(cols, row, locals, nbs).as_bool() {
                    t.eval_ext(cols, row, locals, nbs)
                } else {
                    f.eval_ext(cols, row, locals, nbs)
                }
            }
            Self::Where {
                cond,
                val,
                target_ty,
                identity,
            } => {
                if cond.eval_ext(cols, row, locals, nbs).as_bool() {
                    let ev = val.eval_ext(cols, row, locals, nbs);
                    match target_ty {
                        ScalarType::I32 | ScalarType::I16 => Val::I32(ev.as_i32()),
                        ScalarType::U32 | ScalarType::U16 | ScalarType::U8 => Val::U32(ev.as_u32()),
                        _ => Val::F32(ev.as_f32()),
                    }
                } else {
                    *identity
                }
            }
            Self::ToF32(a) => Val::F32(a.eval_ext(cols, row, locals, nbs).as_f32()),
            Self::ToI32(a) => match a.eval_ext(cols, row, locals, nbs) {
                Val::I32(v) => Val::I32(v),
                Val::U32(v) => Val::I32(v as i32),
                Val::F32(v) => Val::I32(v as i32),
                Val::Bool(b) => Val::I32(i32::from(b)),
            },
            Self::ToU32(a) => match a.eval_ext(cols, row, locals, nbs) {
                Val::U32(v) => Val::U32(v),
                Val::I32(v) => Val::U32(v as u32),
                Val::F32(v) => Val::U32(v as u32),
                Val::Bool(b) => Val::U32(u32::from(b)),
            },
            Self::UnpackU8(a, lane) => {
                let w = a.eval_ext(cols, row, locals, nbs).as_u32();
                Val::U32((w >> ((*lane as u32) * 8)) & 0xFF)
            }
            Self::PackU8x4([r, g, b, a]) => {
                let rv = r.eval_ext(cols, row, locals, nbs).as_u32() & 0xFF;
                let gv = g.eval_ext(cols, row, locals, nbs).as_u32() & 0xFF;
                let bv = b.eval_ext(cols, row, locals, nbs).as_u32() & 0xFF;
                let av = a.eval_ext(cols, row, locals, nbs).as_u32() & 0xFF;
                Val::U32(rv | (gv << 8) | (bv << 16) | (av << 24))
            }
        }
    }
}

fn param_val_from_bits(p: &ParamSpec, raw_bits: u32) -> Val {
    match p.ty {
        ScalarType::F32 => Val::F32(f32::from_bits(raw_bits)),
        ScalarType::I32 | ScalarType::I16 => Val::I32(raw_bits as i32),
        ScalarType::Bool => Val::Bool(raw_bits != 0),
        _ => Val::U32(raw_bits),
    }
}

fn mask_narrow_u32(val: u32, declared_ty: ScalarType) -> u32 {
    match declared_ty {
        ScalarType::U8 => val & 0xFF,
        ScalarType::U16 => val & 0xFFFF,
        ScalarType::Bool => u32::from(val != 0),
        _ => val,
    }
}

fn mask_narrow_i32(val: i32, declared_ty: ScalarType) -> i32 {
    match declared_ty {
        ScalarType::I16 => (val as i16) as i32,
        _ => val,
    }
}

fn coerce_val_to_ty(v: Val, ty: ScalarType) -> Val {
    match ty {
        ScalarType::F32 => Val::F32(v.as_f32()),
        ScalarType::I32 => Val::I32(v.as_i32()),
        ScalarType::I16 => Val::I32((v.as_i32() as i16) as i32),
        ScalarType::U32 => Val::U32(v.as_u32()),
        ScalarType::U16 => Val::U32(v.as_u32() & 0xFFFF),
        ScalarType::U8 => Val::U32(v.as_u32() & 0xFF),
        ScalarType::Bool => Val::Bool(v.as_bool()),
        _ => v,
    }
}

#[inline]
fn eval_border_coord(coord: i32, dim: i32, border: StencilBorder) -> Option<usize> {
    if dim <= 0 {
        return None;
    }
    match border {
        StencilBorder::Clamp => Some(coord.clamp(0, dim - 1) as usize),
        StencilBorder::Reflect101 => {
            let dim64 = dim as i64;
            let mut c = coord as i64;
            if c < 0 {
                c = -c;
            }
            if c >= dim64 {
                c = 2 * dim64 - 2 - c;
            }
            Some(c.clamp(0, dim64 - 1) as usize)
        }
        StencilBorder::Zero => {
            if coord >= 0 && coord < dim {
                Some(coord as usize)
            } else {
                None
            }
        }
    }
}

struct CompiledStencil2d {
    axis: StencilAxis,
    max_radius: i32,
    radius_expr: SlotExpr,
    border: StencilBorder,
    passes: usize,
    pass_local: Option<usize>,
    dx_local: usize,
    dy_local: usize,
    nb_col_slots: Vec<(usize, ScalarType)>,
    states: Vec<(usize, ScalarType, SlotExpr)>,
    accs: Vec<(usize, ScalarType, SlotExpr)>,
    step_lets: Vec<(usize, ScalarType, SlotExpr)>,
    step_next: Vec<(usize, ScalarType, SlotExpr)>,
    after_pass: Vec<(usize, ScalarType, SlotExpr)>,
    commits: Vec<(usize, ScalarType, SlotExpr)>,
    num_locals: usize,
}

impl CompiledStencil2d {
    fn compile(
        st: &Stencil2dSpec,
        col_index: &HashMap<String, usize>,
        col_tys: &HashMap<String, ScalarType>,
        base_ctx: &CompileCtx,
    ) -> Result<Self, String> {
        let mut ctx = base_ctx.clone();
        let radius_expr = SlotExpr::compile_ctx(
            &st.radius_expr,
            col_index,
            col_tys,
            &mut ctx,
            Some(ScalarType::I32),
            ReduceOp::Add,
        )?;

        let mut states = Vec::with_capacity(st.states.len());
        for sv in &st.states {
            let init_e = SlotExpr::compile_ctx(
                &sv.init,
                col_index,
                col_tys,
                &mut ctx,
                Some(sv.ty),
                ReduceOp::Add,
            )?;
            let id = ctx.next_local;
            ctx.next_local += 1;
            ctx.locals.insert(sv.name.clone(), (id, sv.ty));
            states.push((id, sv.ty, init_e));
        }

        let pass_local = if let Some(ref pv) = st.pass_var {
            let id = ctx.next_local;
            ctx.next_local += 1;
            ctx.locals.insert(pv.clone(), (id, ScalarType::I32));
            Some(id)
        } else {
            None
        };

        let mut accs = Vec::with_capacity(st.accs.len());
        for av in &st.accs {
            let init_e = SlotExpr::compile_ctx(
                &av.init,
                col_index,
                col_tys,
                &mut ctx,
                Some(av.ty),
                ReduceOp::Add,
            )?;
            accs.push((0usize, av.ty, init_e));
        }
        for (i, av) in st.accs.iter().enumerate() {
            let id = ctx.next_local;
            ctx.next_local += 1;
            ctx.locals.insert(av.name.clone(), (id, av.ty));
            accs[i].0 = id;
        }

        let nb_names = st.neighbor_columns();
        let mut nb_col_slots = Vec::with_capacity(nb_names.len());
        for (nb_i, nb_name) in nb_names.iter().enumerate() {
            let slot = *col_index
                .get(nb_name)
                .ok_or_else(|| format!("unknown neighbor column `{nb_name}` in stencil_2d"))?;
            let ty = col_tys[nb_name];
            ctx.nb_slots.insert(nb_name.clone(), nb_i);
            nb_col_slots.push((slot, ty));
        }

        let step_saved_locals = ctx.locals.clone();
        let dx_local = ctx.next_local;
        ctx.next_local += 1;
        ctx.locals.insert("dx".to_string(), (dx_local, ScalarType::I32));
        let dy_local = ctx.next_local;
        ctx.next_local += 1;
        ctx.locals.insert("dy".to_string(), (dy_local, ScalarType::I32));

        let mut step_lets = Vec::with_capacity(st.step_lets.len());
        for (ln, le) in &st.step_lets {
            let lty = infer_hint_ctx(le, col_tys, &ctx).unwrap_or(ScalarType::I32);
            let ce = SlotExpr::compile_ctx(le, col_index, col_tys, &mut ctx, Some(lty), ReduceOp::Add)?;
            let id = ctx.next_local;
            ctx.next_local += 1;
            ctx.locals.insert(ln.clone(), (id, lty));
            step_lets.push((id, lty, ce));
        }

        let mut step_next = Vec::with_capacity(st.step_next.len());
        for ((acc_id, acc_ty, _), (_, ne)) in accs.iter().zip(st.step_next.iter()) {
            let ce = SlotExpr::compile_ctx(
                ne,
                col_index,
                col_tys,
                &mut ctx,
                Some(*acc_ty),
                ReduceOp::Add,
            )?;
            step_next.push((*acc_id, *acc_ty, ce));
        }

        ctx.locals = step_saved_locals;
        ctx.nb_slots.clear();

        let mut after_pass = Vec::with_capacity(st.after_pass.len());
        for ((st_id, st_ty, _), (_, ae)) in states.iter().zip(st.after_pass.iter()) {
            let ce = SlotExpr::compile_ctx(
                ae,
                col_index,
                col_tys,
                &mut ctx,
                Some(*st_ty),
                ReduceOp::Add,
            )?;
            after_pass.push((*st_id, *st_ty, ce));
        }

        if st.passes > 1 {
            for av in &st.accs {
                ctx.locals.remove(&av.name);
            }
        }

        let mut commits = Vec::with_capacity(st.commits.len());
        for (dst_col, ce_ast) in &st.commits {
            let dst_slot = *col_index
                .get(dst_col)
                .ok_or_else(|| format!("unknown commit column `{dst_col}` in stencil_2d"))?;
            let dst_ty = col_tys[dst_col];
            let ce = SlotExpr::compile_ctx(
                ce_ast,
                col_index,
                col_tys,
                &mut ctx,
                Some(dst_ty),
                ReduceOp::Add,
            )?;
            commits.push((dst_slot, dst_ty, ce));
        }

        Ok(Self {
            axis: st.axis,
            max_radius: st.max_radius,
            radius_expr,
            border: st.border,
            passes: st.passes,
            pass_local,
            dx_local,
            dy_local,
            nb_col_slots,
            states,
            accs,
            step_lets,
            step_next,
            after_pass,
            commits,
            num_locals: ctx.next_local,
        })
    }

    fn execute(
        &self,
        slot_vecs: &mut [ColBuffer],
        width: i32,
        height: i32,
        cap: usize,
    ) -> Result<(), String> {
        if width <= 0 || height <= 0 || (width as usize).saturating_mul(height as usize) > cap {
            return Err(format!(
                "invalid 2D grid dimensions ({width} x {height}) for capacity {cap}"
            ));
        }
        let mut out_bufs: Vec<(usize, ColBuffer)> = self
            .commits
            .iter()
            .map(|(slot, ty, _)| {
                let b = match ty {
                    ScalarType::F32 => ColBuffer::F32(vec![0.0; cap]),
                    ScalarType::I32 | ScalarType::I16 => ColBuffer::I32(vec![0; cap]),
                    ScalarType::U32 | ScalarType::U16 | ScalarType::U8 | ScalarType::Bool => {
                    ColBuffer::U32(vec![0; cap])
                }
                    other => unreachable!("unsupported stencil output type {other:?}"),
                };
                (*slot, b)
            })
            .collect();

        let mut locals = vec![Val::I32(0); self.num_locals];
        let mut nbs = vec![Val::I32(0); self.nb_col_slots.len()];
        let w_usize = width as usize;

        for y in 0..height {
            for x in 0..width {
                let row = (y as usize) * w_usize + (x as usize);
                let r = self
                    .radius_expr
                    .eval_ext(slot_vecs, row, &mut locals, &[])
                    .as_i32()
                    .clamp(0, self.max_radius);
                let (dy_lo, dy_hi) = match self.axis {
                    StencilAxis::XY | StencilAxis::Y => (-r, r),
                    StencilAxis::X => (0, 0),
                };
                let (dx_lo, dx_hi) = match self.axis {
                    StencilAxis::XY | StencilAxis::X => (-r, r),
                    StencilAxis::Y => (0, 0),
                };

                for &(st_id, st_ty, ref st_init) in &self.states {
                    let v = st_init.eval_ext(slot_vecs, row, &mut locals, &[]);
                    locals[st_id] = coerce_val_to_ty(v, st_ty);
                }

                for pass in 0..self.passes {
                    if let Some(pid) = self.pass_local {
                        locals[pid] = Val::I32(pass as i32);
                    }
                    for &(acc_id, acc_ty, ref acc_init) in &self.accs {
                        let v = acc_init.eval_ext(slot_vecs, row, &mut locals, &[]);
                        locals[acc_id] = coerce_val_to_ty(v, acc_ty);
                    }

                    for dy in dy_lo..=dy_hi {
                        let ny_opt = eval_border_coord(y + dy, height, self.border);
                        locals[self.dy_local] = Val::I32(dy);
                        for dx in dx_lo..=dx_hi {
                            let nx_opt = eval_border_coord(x + dx, width, self.border);
                            locals[self.dx_local] = Val::I32(dx);
                            match (nx_opt, ny_opt) {
                                (Some(nx), Some(ny)) => {
                                    let nb_row = ny * w_usize + nx;
                                    for (ni, &(c_slot, c_ty)) in self.nb_col_slots.iter().enumerate() {
                                        nbs[ni] = match &slot_vecs[c_slot] {
                                            ColBuffer::F32(v) => Val::F32(v[nb_row]),
                                            ColBuffer::I32(v) => Val::I32(v[nb_row]),
                                            ColBuffer::U32(v) if c_ty == ScalarType::Bool => {
                                                Val::Bool(v[nb_row] != 0)
                                            }
                                            ColBuffer::U32(v) => Val::U32(v[nb_row]),
                                        };
                                    }
                                }
                                _ => {
                                    for (ni, &(_, c_ty)) in self.nb_col_slots.iter().enumerate() {
                                        nbs[ni] = match c_ty {
                                            ScalarType::F32 => Val::F32(0.0),
                                            ScalarType::I32 | ScalarType::I16 => Val::I32(0),
                                            ScalarType::Bool => Val::Bool(false),
                                            _ => Val::U32(0),
                                        };
                                    }
                                }
                            }

                            for &(lid, lty, ref le) in &self.step_lets {
                                let v = le.eval_ext(slot_vecs, row, &mut locals, &nbs);
                                locals[lid] = coerce_val_to_ty(v, lty);
                            }
                            let mut next_acc_vals = Vec::with_capacity(self.step_next.len());
                            for &(aid, aty, ref ne) in &self.step_next {
                                let v = ne.eval_ext(slot_vecs, row, &mut locals, &nbs);
                                next_acc_vals.push((aid, coerce_val_to_ty(v, aty)));
                            }
                            for (aid, nv) in next_acc_vals {
                                locals[aid] = nv;
                            }
                        }
                    }

                    if !self.after_pass.is_empty() {
                        let mut next_st_vals = Vec::with_capacity(self.after_pass.len());
                        for &(sid, sty, ref ae) in &self.after_pass {
                            let v = ae.eval_ext(slot_vecs, row, &mut locals, &[]);
                            next_st_vals.push((sid, coerce_val_to_ty(v, sty)));
                        }
                        for (sid, nv) in next_st_vals {
                            locals[sid] = nv;
                        }
                    }
                }

                for (ci, &(_, dst_ty, ref ce)) in self.commits.iter().enumerate() {
                    let cv = coerce_val_to_ty(ce.eval_ext(slot_vecs, row, &mut locals, &[]), dst_ty);
                    match (&mut out_bufs[ci].1, cv) {
                        (ColBuffer::F32(dst), val) => dst[row] = val.as_f32(),
                        (ColBuffer::I32(dst), val) => dst[row] = val.as_i32(),
                        (ColBuffer::U32(dst), val) => dst[row] = val.as_u32(),
                    }
                }
            }
        }

        for (slot, buf) in out_bufs {
            slot_vecs[slot] = buf;
        }
        Ok(())
    }
}

pub fn run_spec_kernel_typed(
    table: &TableSpec,
    kernel: &KernelSpec,
    columns: &mut HashMap<String, ColBuffer>,
    steps: usize,
) -> Result<Vec<f32>, String> {
    run_spec_kernel_typed_with_params(table, kernel, columns, None, steps)
}

/// Executes `steps` synchronous steps of `kernel` with optional runtime scalar `param_overrides`
/// (raw 32-bit words). Returns `steps * K` reduction outputs laid out as `out[step * K + r_idx]`
/// (emitting 1 zero per step when `K == 0` for backward compatibility).
pub fn run_spec_kernel_typed_with_params(
    table: &TableSpec,
    kernel: &KernelSpec,
    columns: &mut HashMap<String, ColBuffer>,
    param_overrides: Option<&HashMap<String, u32>>,
    steps: usize,
) -> Result<Vec<f32>, String> {
    run_spec_kernel_inner(table, kernel, columns, param_overrides, steps, true)
}

/// Executes `steps` synchronous steps of `kernel` returning strictly `steps * kernel.num_reduces()`
/// reduction outputs (`out[step * K + r_idx]`; empty when `K == 0`).
pub fn run_spec_kernel_multi_reduce_typed(
    table: &TableSpec,
    kernel: &KernelSpec,
    columns: &mut HashMap<String, ColBuffer>,
    param_overrides: Option<&HashMap<String, u32>>,
    steps: usize,
) -> Result<Vec<f32>, String> {
    run_spec_kernel_inner(table, kernel, columns, param_overrides, steps, false)
}

/// Executes a declared `(pipeline ...)` sequence `steps` times against `columns`, concatenating
/// all reduction outputs produced by each step kernel in order.
pub fn run_spec_pipeline_typed(
    spec: &SpecModule,
    pipeline_name: &str,
    columns: &mut HashMap<String, ColBuffer>,
    param_overrides: Option<&HashMap<String, u32>>,
    steps: usize,
) -> Result<Vec<f32>, String> {
    let pipe = spec
        .find_pipeline(pipeline_name)
        .ok_or_else(|| format!("pipeline `{pipeline_name}` not found in spec `{}`", spec.name))?;
    let tbl = spec
        .find_table(&pipe.table)
        .ok_or_else(|| format!("table `{}` not found for pipeline `{pipeline_name}`", pipe.table))?;
    let mut out = Vec::new();
    for _ in 0..steps {
        for kname in &pipe.steps {
            let kern = spec.find_kernel(kname).ok_or_else(|| {
                format!("kernel `{kname}` not found for pipeline `{pipeline_name}`")
            })?;
            let step_outs =
                run_spec_kernel_multi_reduce_typed(tbl, kern, columns, param_overrides, 1)?;
            out.extend(step_outs);
        }
    }
    Ok(out)
}

fn run_spec_kernel_inner(
    table: &TableSpec,
    kernel: &KernelSpec,
    columns: &mut HashMap<String, ColBuffer>,
    param_overrides: Option<&HashMap<String, u32>>,
    steps: usize,
    emit_zero_when_no_reduce: bool,
) -> Result<Vec<f32>, String> {
    let cap = table.capacity;
    let ref_cols = kernel.referenced_table_columns(table);
    let mut base_ctx = CompileCtx {
        key_name: table.key_name.clone(),
        ..CompileCtx::default()
    };
    for p in &table.params {
        let bits = param_overrides
            .and_then(|m| m.get(&p.name).copied())
            .unwrap_or(p.default_bits);
        base_ctx
            .param_vals
            .insert(p.name.clone(), (p.ty, param_val_from_bits(p, bits)));
    }
    if let Some((ref wn, ref hn)) = table.grid_2d {
        let w = base_ctx
            .param_vals
            .get(wn)
            .map(|(_, v)| v.as_i32())
            .unwrap_or(0);
        let h = base_ctx
            .param_vals
            .get(hn)
            .map(|(_, v)| v.as_i32())
            .unwrap_or(0);
        base_ctx.grid_wh = Some((w, h));
    }

    let mut col_index: HashMap<String, usize> = HashMap::with_capacity(ref_cols.len());
    let mut col_tys: HashMap<String, ScalarType> = HashMap::with_capacity(ref_cols.len());
    let mut declared_col_tys: HashMap<String, ScalarType> = HashMap::with_capacity(ref_cols.len());
    let mut slot_vecs: Vec<ColBuffer> = Vec::with_capacity(ref_cols.len());

    for (idx, c) in ref_cols.iter().enumerate() {
        let Some(buf) = columns.get(c) else {
            return Err(format!("column `{c}` missing from interpreter state"));
        };
        if buf.len() != cap {
            return Err(format!(
                "column `{c}` has length {}, expected capacity {cap}",
                buf.len()
            ));
        }
        let decl_ty = table
            .find_column(c)
            .map(|cs| cs.ty)
            .unwrap_or_else(|| buf.scalar_type());
        let logical_ty = if decl_ty == ScalarType::Bool && buf.scalar_type() == ScalarType::U32 {
            ScalarType::Bool
        } else {
            buf.scalar_type()
        };
        col_index.insert(c.clone(), idx);
        col_tys.insert(c.clone(), logical_ty);
        declared_col_tys.insert(c.clone(), decl_ty);
        slot_vecs.push(buf.clone());
    }

    let all_reds = kernel.all_reduces();
    let mut compiled_reduces: Vec<(ReduceOp, SlotExpr)> = Vec::with_capacity(all_reds.len());
    for &(red_op, ref e) in all_reds {
        let mut ctx = base_ctx.clone();
        compiled_reduces.push((
            red_op,
            SlotExpr::compile_ctx(e, &col_index, &col_tys, &mut ctx, Some(ScalarType::F32), red_op)?,
        ));
    }

    let compiled_updates: Vec<(usize, ScalarType, SlotExpr)> = kernel
        .updates
        .iter()
        .map(|(col_name, e)| {
            let slot = col_index[col_name];
            let target_ty = col_tys[col_name];
            let decl_ty = declared_col_tys[col_name];
            let mut ctx = base_ctx.clone();
            Ok((
                slot,
                decl_ty,
                SlotExpr::compile_ctx(e, &col_index, &col_tys, &mut ctx, Some(target_ty), ReduceOp::Add)?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let compiled_scans: Vec<(usize, ScalarType, ScalarType, ScanMode, ReduceOp, SlotExpr)> = kernel
        .scans
        .iter()
        .map(|s| {
            let slot = col_index[&s.dst_col];
            let target_ty = col_tys[&s.dst_col];
            let decl_ty = declared_col_tys[&s.dst_col];
            let mut ctx = base_ctx.clone();
            Ok((
                slot,
                target_ty,
                decl_ty,
                s.mode,
                s.op,
                SlotExpr::compile_ctx(&s.expr, &col_index, &col_tys, &mut ctx, Some(target_ty), s.op)?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let compiled_compacts: Vec<(usize, ScalarType, SlotExpr)> = kernel
        .compacts
        .iter()
        .map(|c| {
            let slot = col_index[&c.dst_col];
            let target_ty = col_tys[&c.dst_col];
            let mut ctx = base_ctx.clone();
            Ok((
                slot,
                target_ty,
                SlotExpr::compile_ctx(
                    &c.pred,
                    &col_index,
                    &col_tys,
                    &mut ctx,
                    Some(ScalarType::Bool),
                    ReduceOp::Add,
                )?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let compiled_stencils: Vec<CompiledStencil2d> = kernel
        .stencils
        .iter()
        .map(|st| CompiledStencil2d::compile(st, &col_index, &declared_col_tys, &base_ctx))
        .collect::<Result<Vec<_>, String>>()?;

    let grid_dims = if !compiled_stencils.is_empty() {
        let (ref wn, ref hn) = table.grid_2d.as_ref().ok_or_else(|| {
            format!(
                "kernel `{}` uses `(stencil_2d ...)` on table `{}`, which lacks `(grid <w> <h>)`",
                kernel.name, table.name
            )
        })?;
        let w = base_ctx
            .param_vals
            .get(wn)
            .map(|(_, v)| v.as_i32())
            .unwrap_or(0);
        let h = base_ctx
            .param_vals
            .get(hn)
            .map(|(_, v)| v.as_i32())
            .unwrap_or(0);
        Some((w, h))
    } else {
        None
    };

    let mut scratch_updates: Vec<(usize, ColBuffer)> = compiled_updates
        .iter()
        .map(|(slot, decl_ty, _)| {
            let buf = match decl_ty {
                ScalarType::F32 => ColBuffer::F32(vec![0.0; cap]),
                ScalarType::I32 | ScalarType::I16 => ColBuffer::I32(vec![0; cap]),
                ScalarType::U32 | ScalarType::U16 | ScalarType::U8 | ScalarType::Bool => {
                    ColBuffer::U32(vec![0; cap])
                }
                other => unreachable!("unsupported hot column type {other:?}"),
            };
            (*slot, buf)
        })
        .collect();

    let k_red = compiled_reduces.len();
    let per_step = if k_red == 0 && emit_zero_when_no_reduce { 1 } else { k_red };
    let mut outputs = Vec::with_capacity(steps * per_step);

    for _step in 0..steps {
        let mut step_accs: Vec<f64> = compiled_reduces
            .iter()
            .map(|(op, _)| op.identity_f32() as f64)
            .collect();

        for r in 0..cap {
            for (r_idx, (red_op, ref red_expr)) in compiled_reduces.iter().enumerate() {
                let v = red_expr.eval(&slot_vecs, r).as_f32() as f64;
                step_accs[r_idx] = red_op.combine_f64(step_accs[r_idx], v);
            }

            for (u_idx, (_, decl_ty, ref u_expr)) in compiled_updates.iter().enumerate() {
                let next_v = u_expr.eval(&slot_vecs, r);
                match (&mut scratch_updates[u_idx].1, next_v) {
                    (ColBuffer::F32(dst), val) => dst[r] = val.as_f32(),
                    (ColBuffer::I32(dst), Val::I32(v)) => dst[r] = mask_narrow_i32(v, *decl_ty),
                    (ColBuffer::I32(dst), Val::U32(v)) => dst[r] = mask_narrow_i32(v as i32, *decl_ty),
                    (ColBuffer::I32(dst), val) => dst[r] = mask_narrow_i32(val.as_f32() as i32, *decl_ty),
                    (ColBuffer::U32(dst), val) if *decl_ty == ScalarType::Bool => {
                        dst[r] = u32::from(val.as_bool())
                    }
                    (ColBuffer::U32(dst), Val::U32(v)) => dst[r] = mask_narrow_u32(v, *decl_ty),
                    (ColBuffer::U32(dst), Val::I32(v)) => dst[r] = mask_narrow_u32(v as u32, *decl_ty),
                    (ColBuffer::U32(dst), val) => dst[r] = mask_narrow_u32(val.as_f32() as u32, *decl_ty),
                }
            }
        }

        for (slot, ref mut buf) in &mut scratch_updates {
            std::mem::swap(&mut slot_vecs[*slot], buf);
        }

        // Phase B: evaluate `compact` predicates against post-update, pre-scan state
        // (matching CPU MLIR, SPIR-V, and WGSL), then commit scan and compact outputs.
        let mut pending_scans: Vec<(usize, ColBuffer)> = Vec::with_capacity(compiled_scans.len());
        for &(slot, target_ty, decl_ty, mode, op, ref s_expr) in &compiled_scans {
            let buf = match target_ty {
                ScalarType::F32 => {
                    let mut out_v = vec![0.0f32; cap];
                    let mut acc = op.identity_f32();
                    for (r, dst) in out_v.iter_mut().enumerate() {
                        let x = s_expr.eval(&slot_vecs, r).as_f32();
                        match mode {
                            ScanMode::Exclusive => {
                                *dst = acc;
                                acc = op.combine_f32(acc, x);
                            }
                            ScanMode::Inclusive => {
                                acc = op.combine_f32(acc, x);
                                *dst = acc;
                            }
                        }
                    }
                    ColBuffer::F32(out_v)
                }
                ScalarType::I32 => {
                    let mut out_v = vec![0i32; cap];
                    let mut acc = op.identity_i32_for(decl_ty);
                    for (r, dst) in out_v.iter_mut().enumerate() {
                        let x = s_expr.eval(&slot_vecs, r).as_i32();
                        match mode {
                            ScanMode::Exclusive => {
                                *dst = mask_narrow_i32(acc, decl_ty);
                                acc = op.combine_i32(acc, x);
                            }
                            ScanMode::Inclusive => {
                                acc = op.combine_i32(acc, x);
                                *dst = mask_narrow_i32(acc, decl_ty);
                            }
                        }
                    }
                    ColBuffer::I32(out_v)
                }
                ScalarType::U32 => {
                    let mut out_v = vec![0u32; cap];
                    let mut acc = op.identity_u32_for(decl_ty);
                    for (r, dst) in out_v.iter_mut().enumerate() {
                        let x = s_expr.eval(&slot_vecs, r).as_u32();
                        match mode {
                            ScanMode::Exclusive => {
                                *dst = mask_narrow_u32(acc, decl_ty);
                                acc = op.combine_u32(acc, x);
                            }
                            ScanMode::Inclusive => {
                                acc = op.combine_u32(acc, x);
                                *dst = mask_narrow_u32(acc, decl_ty);
                            }
                        }
                    }
                    ColBuffer::U32(out_v)
                }
                other => unreachable!("unsupported scan destination type {other:?}"),
            };
            pending_scans.push((slot, buf));
        }

        let mut pending_compacts: Vec<(usize, ColBuffer)> = Vec::with_capacity(compiled_compacts.len());
        for &(slot, target_ty, ref pred_expr) in &compiled_compacts {
            let buf = match target_ty {
                ScalarType::U32 => {
                    let mut out_v = vec![u32::MAX; cap];
                    let mut write_idx = 0usize;
                    for r in 0..cap {
                        if pred_expr.eval(&slot_vecs, r).as_bool() {
                            out_v[write_idx] = r as u32;
                            write_idx += 1;
                        }
                    }
                    ColBuffer::U32(out_v)
                }
                ScalarType::I32 => {
                    let mut out_v = vec![-1i32; cap];
                    let mut write_idx = 0usize;
                    for r in 0..cap {
                        if pred_expr.eval(&slot_vecs, r).as_bool() {
                            out_v[write_idx] = r as i32;
                            write_idx += 1;
                        }
                    }
                    ColBuffer::I32(out_v)
                }
                other => unreachable!("unsupported compact destination type {other:?}"),
            };
            pending_compacts.push((slot, buf));
        }
        for (slot, buf) in pending_scans {
            slot_vecs[slot] = buf;
        }
        for (slot, buf) in pending_compacts {
            slot_vecs[slot] = buf;
        }

        if let Some((gw, gh)) = grid_dims {
            for st in &compiled_stencils {
                st.execute(&mut slot_vecs, gw, gh, cap)?;
            }
        }

        if k_red == 0 {
            if emit_zero_when_no_reduce {
                outputs.push(0.0);
            }
        } else {
            for acc in step_accs {
                outputs.push(acc as f32);
            }
        }
    }

    for (idx, c_name) in ref_cols.into_iter().enumerate() {
        columns.insert(c_name, slot_vecs[idx].clone());
    }

    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::parse_spec_sexp;

    #[test]
    fn reference_interpreter_executes_filtered_min_max_count_and_int_updates() {
        let src = r#"
        (spec events
          (table Stream (key id u32) (capacity 32)
            (col flags u32 (range 0 7))
            (col status i32 (range 200 505))
            (col latency f32 (range 10.0 200.0))
            (col hits u32 (range 0 10)))
          (kernel count_errors (table Stream)
            (equivalence (exact_bits))
            (reduce count (where (and (= (& flags 3) 3) (>= status 500))))
            (update hits (if (= (& flags 3) 3) (+ hits 1) hits))))
        "#;
        let spec = parse_spec_sexp(src).unwrap();
        let tbl = &spec.tables[0];
        let kern = &spec.kernels[0];
        let mut cols = synthesize_typed_columns(tbl);
        let outs = run_spec_kernel_typed(tbl, kern, &mut cols, 4).unwrap();
        assert_eq!(outs.len(), 4);
        assert!(outs.iter().all(|&v| (0.0..=32.0).contains(&v)));
    }

    #[test]
    fn reference_interpreter_executes_exclusive_inclusive_scans_and_compact() {
        let src = r#"
        (spec layout_and_voices
          (table Items (key id u32) (capacity 8)
            (col flags u32 (range 0 3))
            (col base_w f32 (range 10.0 100.0))
            (col w f32 (range 0.0 100.0))
            (col x_excl f32 (range 0.0 800.0))
            (col u_incl u32 (range 0 800))
            (col peak_i32 i32 (range -100 100))
            (col val_i32 i32 (range -50 50))
            (col active_ids u32 (range 0 8)))
          (kernel step_flow (table Items)
            (equivalence (exact_bits))
            (reduce count (= (& flags 1) 1))
            (update w (if (= (& flags 1) 1) base_w 0.0))
            (scan exclusive add x_excl (where (= (& flags 1) 1) w))
            (scan inclusive count u_incl (= (& flags 1) 1))
            (scan inclusive max peak_i32 (where (= (& flags 1) 1) val_i32))
            (compact active_ids (= (& flags 1) 1))))
        "#;
        let spec = parse_spec_sexp(src).unwrap();
        let tbl = &spec.tables[0];
        let kern = &spec.kernels[0];

        let mut cols = HashMap::new();
        // Visible rows: 0, 2, 3, 6 (4 visible items)
        cols.insert(
            "flags".to_string(),
            ColBuffer::U32(vec![1, 0, 3, 1, 2, 0, 1, 0]),
        );
        cols.insert(
            "base_w".to_string(),
            ColBuffer::F32(vec![10.0, 99.0, 25.0, 15.0, 88.0, 77.0, 30.0, 66.0]),
        );
        // Deliberately start `w` at 0.0 to prove Phase-B scan reads freshly updated `w` in the SAME step!
        cols.insert("w".to_string(), ColBuffer::F32(vec![0.0; 8]));
        cols.insert("x_excl".to_string(), ColBuffer::F32(vec![0.0; 8]));
        cols.insert("u_incl".to_string(), ColBuffer::U32(vec![0; 8]));
        cols.insert(
            "val_i32".to_string(),
            ColBuffer::I32(vec![-5, 99, 12, 7, 100, 50, 20, 80]),
        );
        cols.insert("peak_i32".to_string(), ColBuffer::I32(vec![0; 8]));
        cols.insert("active_ids".to_string(), ColBuffer::U32(vec![0; 8]));

        let outs = run_spec_kernel_typed(tbl, kern, &mut cols, 1).unwrap();
        assert_eq!(outs, vec![4.0]);
        assert_eq!(
            cols["w"],
            ColBuffer::F32(vec![10.0, 0.0, 25.0, 15.0, 0.0, 0.0, 30.0, 0.0])
        );
        assert_eq!(
            cols["x_excl"],
            ColBuffer::F32(vec![0.0, 10.0, 10.0, 35.0, 50.0, 50.0, 50.0, 80.0])
        );
        assert_eq!(
            cols["u_incl"],
            ColBuffer::U32(vec![1, 1, 2, 3, 3, 3, 4, 4])
        );
        assert_eq!(
            cols["peak_i32"],
            ColBuffer::I32(vec![-5, -5, 12, 12, 12, 12, 20, 20])
        );
        assert_eq!(
            cols["active_ids"],
            ColBuffer::U32(vec![
                0,
                2,
                3,
                6,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX
            ])
        );
    }

    #[test]
    fn reference_interpreter_executes_2d_stencil_exp_neg_and_bitwise_median() {
        for i in 0..=1000 {
            let x = (i as f32) * 0.087;
            let poly = eval_exp_neg_poly_f32(x, false);
            let exact = (-(x as f64)).exp() as f32;
            assert!(
                (poly - exact).abs() < 1e-6,
                "exp_neg mismatch at {x}: poly={poly} exact={exact}"
            );
        }

        let src = r#"
        (spec img2d_test
          (table Grid (key id u32) (capacity 16)
            (grid img_w img_h)
            (param img_w i32 4 (range 1 64))
            (param img_h i32 4 (range 1 64))
            (param rad i32 1 (range 0 3))
            (param inv_2s2 f32 0.5 (range 0.01 2.0))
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
        let spec = parse_spec_sexp(src).unwrap();
        let tbl = &spec.tables[0];
        let mut cols = HashMap::new();
        let mut raw = vec![10u32; 16];
        raw[5] = 250;
        raw[6] = 20;
        cols.insert("src".to_string(), ColBuffer::U32(raw));
        cols.insert("blurred".to_string(), ColBuffer::F32(vec![0.0; 16]));
        cols.insert("med".to_string(), ColBuffer::U32(vec![0; 16]));

        run_spec_kernel_typed(tbl, &spec.kernels[0], &mut cols, 1).unwrap();
        if let ColBuffer::F32(ref b) = cols["blurred"] {
            assert!(b[5] > 100.0 && b[5] < 250.0);
        } else {
            panic!("expected f32");
        }

        run_spec_kernel_typed(tbl, &spec.kernels[1], &mut cols, 1).unwrap();
        if let ColBuffer::U32(ref m) = cols["med"] {
            assert_eq!(m[5], 10);
        } else {
            panic!("expected u32");
        }
    }


    #[test]
    fn reference_interpreter_executes_pure_defs_bounded_lookups_and_sqrt_log2_exp2() {
        // 1) Exact powers of two & full-range polynomial accuracy for `log2`
        for (x, exp_exact) in [
            (0.25f32, -2.0f32),
            (0.5, -1.0),
            (1.0, 0.0),
            (2.0, 1.0),
            (1024.0, 10.0),
        ] {
            assert_eq!(
                eval_log2_poly_f32(x, false).to_bits(),
                exp_exact.to_bits(),
                "log2({x}) must be bit-exact"
            );
            assert_eq!(
                eval_log2_poly_f32(x, true).to_bits(),
                exp_exact.to_bits(),
                "FMA log2({x}) must be bit-exact"
            );
        }
        assert_eq!(eval_log2_poly_f32(-5.0, true), -126.0);
        assert_eq!(eval_log2_poly_f32(0.0, false), -126.0);
        for i in 0..=4000 {
            let t = -30.0 + 60.0 * (i as f64 / 4000.0);
            let x = (10.0f64.powf(t)) as f32;
            let exact = (x as f64).log2() as f32;
            for fma in [false, true] {
                let got = eval_log2_poly_f32(x, fma);
                let tol = 2.0e-7 + exact.abs() * f32::EPSILON;
                assert!(
                    (got - exact).abs() <= tol,
                    "log2 accuracy breach at x={x} (fma={fma}): got={got} exact={exact} tol={tol}"
                );
            }
        }

        // 2) Exact integer octaves & full-range accuracy for `exp2`
        for (x, exp_exact) in [
            (-2.0f32, 0.25f32),
            (-1.0, 0.5),
            (0.0, 1.0),
            (1.0, 2.0),
            (10.0, 1024.0),
        ] {
            assert_eq!(
                eval_exp2_poly_f32(x, false).to_bits(),
                exp_exact.to_bits(),
                "exp2({x}) must be bit-exact"
            );
            assert_eq!(
                eval_exp2_poly_f32(x, true).to_bits(),
                exp_exact.to_bits(),
                "FMA exp2({x}) must be bit-exact"
            );
        }
        assert!(eval_exp2_poly_f32(500.0, true).is_finite());
        assert_eq!(eval_exp2_poly_f32(-500.0, false), f32::from_bits(0x0080_0000));
        for i in 0..=4000 {
            let x = (-20.0 + 40.0 * (i as f64 / 4000.0)) as f32;
            let exact = (x as f64).exp2();
            for fma in [false, true] {
                let got = eval_exp2_poly_f32(x, fma) as f64;
                let rel = ((got - exact) / exact).abs();
                assert!(
                    rel <= 2.5e-7,
                    "exp2 rel err breach at x={x} (fma={fma}): rel={rel}"
                );
            }
        }

        // 3) Bounded lookup index modes (`clamp`, negative Euclidean `wrap`, `reflect101`)
        assert_eq!(eval_lookup_index(-3, 8, LookupMode::Clamp), 0);
        assert_eq!(eval_lookup_index(12, 8, LookupMode::Clamp), 7);
        assert_eq!(eval_lookup_index(-1, 8, LookupMode::Wrap), 7);
        assert_eq!(eval_lookup_index(-8, 8, LookupMode::Wrap), 0);
        assert_eq!(eval_lookup_index(-9, 8, LookupMode::Wrap), 7);
        assert_eq!(eval_lookup_index(-1, 8, LookupMode::Reflect101), 1);
        assert_eq!(eval_lookup_index(8, 8, LookupMode::Reflect101), 6);
        assert_eq!(eval_lookup_index(5, 1, LookupMode::Reflect101), 0);

        // 4) End-to-end Spec interpreter execution with hygienic `(def ...)` + 1D/2D lookups + math
        let clean_src = r#"
        (spec dsp_interp
          (def (sq u) (* u u))
          (def (rms2 a b) (sqrt (* 0.5 (+ (sq a) (sq b)))))
          (def (gain_from_oct oct) (exp2 oct))

          (table Buf (key id u32) (capacity 4)
            (grid gw gh)
            (param gw i32 2 (range 1 16))
            (param gh i32 2 (range 1 16))
            (col ring f32)
            (col oct_lut f32)
            (col out_v f32))

          (kernel step_dsp (table Buf)
            (update out_v
              (let ((u 10.0)
                    (prev (lookup ring (- (to_i32 id) 1) wrap))
                    (oct (lookup_2d oct_lut (& (to_i32 id) 1) -1 reflect101)))
                (+ u (* (gain_from_oct oct) (+ (rms2 prev prev) (log2 4.0))))))
            (reduce add out_v)))
        "#;
        let spec = parse_spec_sexp(clean_src).unwrap();
        let mut cols = HashMap::new();
        // ring = [3.0, 4.0, 5.0, 6.0] -> prev (id-1 wrap 4) = [6.0, 3.0, 4.0, 5.0]
        // oct_lut (2x2) = [[0.0, 0.0], [1.0, 2.0]]; y=-1 reflect101 on gh=2 -> y=1!
        // So oct for id=0..3 (`x = id & 1`, `y = 1`): [1.0, 2.0, 1.0, 2.0] -> gain = [2.0, 4.0, 2.0, 4.0]
        // rms2(prev, prev) = |prev|, log2(4.0) = 2.0, outer u = 10.0 (unclobbered by `(def (sq u) ...)`):
        // id=0: 10 + 2 * (6 + 2) = 26
        // id=1: 10 + 4 * (3 + 2) = 30
        // id=2: 10 + 2 * (4 + 2) = 22
        // id=3: 10 + 4 * (5 + 2) = 38  => sum = 116.0
        cols.insert("ring".to_string(), ColBuffer::F32(vec![3.0, 4.0, 5.0, 6.0]));
        cols.insert("oct_lut".to_string(), ColBuffer::F32(vec![0.0, 0.0, 1.0, 2.0]));
        cols.insert("out_v".to_string(), ColBuffer::F32(vec![0.0; 4]));
        let outs = run_spec_kernel_typed(&spec.tables[0], &spec.kernels[0], &mut cols, 2).unwrap();
        if let ColBuffer::F32(ref v) = cols["out_v"] {
            for (got, exp) in v.iter().zip([26.0f32, 30.0, 22.0, 38.0]) {
                assert!((got - exp).abs() < 1e-5, "got={got} exp={exp}");
            }
        } else {
            panic!("expected f32");
        }
        assert!((outs[0] - 0.0).abs() < 1e-5);
        assert!((outs[1] - 116.0).abs() < 1e-4);
    }

    #[test]
    fn reference_interpreter_executes_narrow_cols_rgba_pack_multi_reduce_and_pipeline() {
        let src = r#"
        (spec multi_and_pack
          (table Buf (key id u32) (capacity 4)
            (col b u8)
            (col h u16)
            (col s i16)
            (col px u32)
            (col x f32 (range 0.0 10.0)))
          (kernel k_pack (table Buf)
            (update b (+ b 250))
            (update h (+ h 65530))
            (update s (+ s 32765))
            (update px (pack_u8x4 (unpack_u8 px 0) (unpack_u8 px 1) 12 34)))
          (kernel k_red (table Buf)
            (reduce add x)
            (reduce min x)
            (reduce max x))
          (pipeline p_all
            (table Buf)
            (steps k_pack k_red)))
        "#;
        let spec = parse_spec_sexp(src).unwrap();
        let mut cols = HashMap::new();
        cols.insert("b".to_string(), ColBuffer::U32(vec![10, 0, 5, 255]));
        cols.insert("h".to_string(), ColBuffer::U32(vec![10, 0, 6, 100]));
        cols.insert("s".to_string(), ColBuffer::I32(vec![5, 0, -5, 10]));
        cols.insert("px".to_string(), ColBuffer::U32(vec![0xFF_EE_02_01; 4]));
        cols.insert("x".to_string(), ColBuffer::F32(vec![1.0, 5.0, 3.0, 9.0]));

        let outs = run_spec_pipeline_typed(&spec, "p_all", &mut cols, None, 1).unwrap();
        assert_eq!(outs, vec![18.0, 1.0, 9.0]);
        assert_eq!(cols["b"], ColBuffer::U32(vec![4, 250, 255, 249]));
        assert_eq!(cols["h"], ColBuffer::U32(vec![4, 65530, 0, 94]));
        assert_eq!(cols["s"], ColBuffer::I32(vec![-32766, 32765, 32760, -32761]));
        let expected_px = 0x01u32 | (0x02u32 << 8) | (12u32 << 16) | (34u32 << 24);
        assert_eq!(cols["px"], ColBuffer::U32(vec![expected_px; 4]));

        let multi = run_spec_kernel_typed_with_params(
            &spec.tables[0],
            &spec.kernels[1],
            &mut cols,
            None,
            2,
        )
        .unwrap();
        assert_eq!(multi, vec![18.0, 1.0, 9.0, 18.0, 1.0, 9.0]);
    }

    #[test]
    fn kernel_updates_bool_col_and_i16_exclusive_min_scan_uses_i16_max_identity() {
        let src = r#"
        (spec bool_and_i16_scan
          (table T (key id u32) (capacity 4)
            (col flag bool)
            (col x i16)
            (col dst_i16 i16))
          (kernel k_main (table T)
            (update flag (not flag))
            (scan exclusive min dst_i16 x)))
        "#;
        let spec = parse_spec_sexp(src).expect("parse bool_and_i16_scan");
        let mut cols = HashMap::new();
        cols.insert("flag".to_string(), ColBuffer::U32(vec![0, 1, 0, 1]));
        cols.insert("x".to_string(), ColBuffer::I32(vec![10, 4, 20, -2]));
        cols.insert("dst_i16".to_string(), ColBuffer::I32(vec![0; 4]));

        let _ = run_spec_kernel_typed_with_params(&spec.tables[0], &spec.kernels[0], &mut cols, None, 1)
            .expect("run bool_and_i16_scan");
        assert_eq!(cols["flag"], ColBuffer::U32(vec![1, 0, 1, 0]));
        assert_eq!(cols["dst_i16"], ColBuffer::I32(vec![32767, 10, 4, 4]));
    }

    #[test]
    fn round3_let_i32_literal_preserves_full_precision_under_f32_body_hint() {
        let src = r#"
        (spec let_i32_prec
          (table T (key id u32) (capacity 1) (col out_f f32))
          (kernel k (table T)
            (equivalence (exact_bits true))
            (update out_f (let ((n 2147483647)) (to_f32 (- n 2147483640))))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse let_i32_prec");
        let mut cols = HashMap::new();
        cols.insert("out_f".to_string(), ColBuffer::F32(vec![0.0]));
        run_spec_kernel_typed_with_params(&spec.tables[0], &spec.kernels[0], &mut cols, None, 1)
            .expect("run let_i32_prec");
        assert_eq!(cols["out_f"], ColBuffer::F32(vec![7.0]));
    }

    #[test]
    fn round4_stencil_let_i32_truncates_and_bool_col_normalizes() {
        let stencil_src = r#"
        (spec stencil_i32_let
          (table G (key id u32) (capacity 1)
            (grid w h)
            (param w i32 1 (range 1 1))
            (param h i32 1 (range 1 1))
            (col src i32 (range 0 10))
            (col out i32 (range 0 10)))
          (kernel k (table G)
            (stencil_2d
              (axis x)
              (radius 0 0)
              (border clamp)
              (acc (a i32 0))
              (step
                (let q (/ 7 2))
                (next (a (+ a q))))
              (commit (update out a)))))
        "#;
        let spec = parse_spec_sexp(stencil_src).expect("parse stencil_i32_let");
        let mut cols = HashMap::new();
        cols.insert("src".to_string(), ColBuffer::I32(vec![1]));
        cols.insert("out".to_string(), ColBuffer::I32(vec![0]));
        run_spec_kernel_typed_with_params(&spec.tables[0], &spec.kernels[0], &mut cols, None, 1)
            .expect("run stencil_i32_let");
        assert_eq!(cols["out"], ColBuffer::I32(vec![3]));

        let bool_src = r#"
        (spec bool_norm
          (table T (key id u32) (capacity 2) (col flag bool) (col out bool))
          (kernel k (table T) (update out flag)))
        "#;
        let bspec = parse_spec_sexp(bool_src).expect("parse bool_norm");
        let mut bcols = HashMap::new();
        bcols.insert("flag".to_string(), ColBuffer::U32(vec![2, 0]));
        bcols.insert("out".to_string(), ColBuffer::U32(vec![0, 1]));
        run_spec_kernel_typed_with_params(&bspec.tables[0], &bspec.kernels[0], &mut bcols, None, 2)
            .expect("run bool_norm");
        assert_eq!(bcols["out"], ColBuffer::U32(vec![1, 0]));
    }

    #[test]
    fn round5_mixed_numeric_promotion_and_branch_coercion_match_ir() {
        let src = r#"
        (spec mix_promo
          (table T (key id u32) (capacity 4)
            (col xi i32)
            (col yf f32)
            (col ou u32)
            (col ol u32)
            (col oi i32))
          (kernel k (table T)
            (update yf (* id 0.5))
            (update ou (+ id xi))
            (update ol (let ((step 16777217)) (+ id step)))
            (update oi (if false 1.0 xi))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse mix_promo");
        let mut cols = HashMap::new();
        cols.insert("xi".to_string(), ColBuffer::I32(vec![-1, 16_777_217, 0, 0]));
        cols.insert("yf".to_string(), ColBuffer::F32(vec![0.0; 4]));
        cols.insert("ou".to_string(), ColBuffer::U32(vec![0; 4]));
        cols.insert("ol".to_string(), ColBuffer::U32(vec![0; 4]));
        cols.insert("oi".to_string(), ColBuffer::I32(vec![0; 4]));
        run_spec_kernel_typed_with_params(&spec.tables[0], &spec.kernels[0], &mut cols, None, 4)
            .expect("run mix_promo");
        assert_eq!(cols["yf"], ColBuffer::F32(vec![0.0, 0.5, 1.0, 1.5]));
        assert_eq!(cols["ou"], ColBuffer::U32(vec![u32::MAX, 16_777_218, 2, 3]));
        assert_eq!(cols["ol"], ColBuffer::U32(vec![16_777_217, 16_777_218, 16_777_219, 16_777_220]));
        assert_eq!(cols["oi"], ColBuffer::I32(vec![-1, 16_777_216, 0, 0]));
    }
}
