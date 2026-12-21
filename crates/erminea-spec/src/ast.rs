//! `ast`: Declarative `Spec` AST and `.spec.sexp` parser for typed tables (`f32`, `i32`, `u32`),
//! integer/bitwise/comparison predicates, conditional `(where ...)` filters, `add`/`min`/`max`/`count`
//! reductions, simultaneous state updates, equivalence policies, and async protocols.

use crate::action::{
    parse_discrete_action_with_consts, parse_invariant_with_consts, parse_state_var,
    validate_spec_actions, ActionSpec, InvariantSpec, StateVarSpec,
};
use crate::sexp::{
    collect_spliced_decls, format_cycle_chain, parse_int_literal_i128, parse_sexp_single,
    scan_include_forms, Sexp, Span,
};
use crate::EquivalencePolicy;
use std::fs;
use std::path::{Path, PathBuf};

/// Logical scalar types in the `Spec` layer (free of physical alignment/SIMD width).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarType {
    Bool,
    U8,
    U16,
    I16,
    U32,
    U64,
    I32,
    I64,
    F32,
    F64,
    OpaqueSymbol,
}

impl ScalarType {
    pub fn parse(s: &str) -> Self {
        match s {
            "bool" => Self::Bool,
            "u8" => Self::U8,
            "u16" => Self::U16,
            "i16" => Self::I16,
            "u32" => Self::U32,
            "u64" => Self::U64,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "f32" => Self::F32,
            "f64" => Self::F64,
            _ => Self::OpaqueSymbol,
        }
    }

    /// Returns `true` if this column can participate directly in 32-bit SIMD / GPU hot kernels.
    pub fn is_hot_32bit(self) -> bool {
        matches!(self, Self::F32 | Self::I32 | Self::U32)
    }

    /// Returns `true` if this scalar can participate in hot kernels (including narrow ints & bool).
    pub fn is_hot_kernel_scalar(self) -> bool {
        matches!(
            self,
            Self::F32 | Self::I32 | Self::U32 | Self::U8 | Self::U16 | Self::I16 | Self::Bool
        )
    }

    pub fn is_integer(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::I16 | Self::U32 | Self::U64 | Self::I32 | Self::I64
        )
    }

    pub fn default_int_range(self) -> Option<(i64, i64)> {
        match self {
            Self::U8 => Some((0, u8::MAX as i64)),
            Self::U16 => Some((0, u16::MAX as i64)),
            Self::I16 => Some((i16::MIN as i64, i16::MAX as i64)),
            _ => None,
        }
    }
}

impl From<crate::host_proto::HostScalarTy> for ScalarType {
    fn from(t: crate::host_proto::HostScalarTy) -> Self {
        use crate::host_proto::HostScalarTy as H;
        match t {
            H::U8 => Self::U8,
            H::U16 => Self::U16,
            H::I16 => Self::I16,
            H::U32 => Self::U32,
            H::U64 => Self::U64,
            H::I32 => Self::I32,
            H::F32 => Self::F32,
        }
    }
}

impl TryFrom<ScalarType> for crate::host_proto::HostScalarTy {
    type Error = String;
    fn try_from(t: ScalarType) -> Result<Self, String> {
        match t {
            ScalarType::U8 => Ok(Self::U8),
            ScalarType::U16 => Ok(Self::U16),
            ScalarType::I16 => Ok(Self::I16),
            ScalarType::U32 => Ok(Self::U32),
            ScalarType::U64 => Ok(Self::U64),
            ScalarType::I32 => Ok(Self::I32),
            ScalarType::F32 => Ok(Self::F32),
            other => Err(format!(
                "scalar type `{other:?}` has no HostScalarTy equivalent"
            )),
        }
    }
}

/// Shared domain type declaration (`(enum ...)` or `(bitflags ...)`) usable on both
/// `SpecModule` columns and `HostSpecModule` fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColDomain {
    Enum {
        name: String,
        variants: Vec<String>,
    },
    Bitflags {
        name: String,
        flags: Vec<(String, u64)>,
        all_mask: u64,
    },
}

impl ColDomain {
    pub fn name(&self) -> &str {
        match self {
            Self::Enum { name, .. } | Self::Bitflags { name, .. } => name.as_str(),
        }
    }

    pub fn is_valid_value(&self, val: u64) -> bool {
        match self {
            Self::Enum { variants, .. } => val < (variants.len() as u64),
            Self::Bitflags { all_mask, .. } => (val & !*all_mask) == 0,
        }
    }

    pub fn int_bounds(&self) -> (i64, i64) {
        match self {
            Self::Enum { variants, .. } => (0, variants.len().saturating_sub(1) as i64),
            Self::Bitflags { all_mask, .. } => (0, (*all_mask).min(i64::MAX as u64) as i64),
        }
    }

    pub fn const_entries(&self) -> Vec<(String, u64)> {
        match self {
            Self::Enum { name, variants } => variants
                .iter()
                .enumerate()
                .map(|(i, v)| (format!("{name}_{v}"), i as u64))
                .collect(),
            Self::Bitflags {
                name,
                flags,
                all_mask,
            } => {
                let mut out = Vec::with_capacity(flags.len() + 2);
                out.push((format!("{name}_NONE"), 0));
                for (f, bit) in flags {
                    out.push((format!("{name}_{f}"), *bit));
                }
                out.push((format!("{name}_ALL"), *all_mask));
                out
            }
        }
    }
}

pub(crate) fn parse_domain_decl(tag: &str, body: &[Sexp], sp: Span) -> Result<ColDomain, String> {
    if body.len() < 2 {
        return Err(format!(
            "{}: `({tag} <Name> <Item0> ...)` requires a name and at least one member",
            sp.fmt_loc(None)
        ));
    }
    let name = body[0].as_atom()?.to_string();
    let mut seen = Vec::with_capacity(body.len() - 1);
    for item in &body[1..] {
        let member = item.as_atom()?.to_string();
        if seen.contains(&member) {
            return Err(item.err(format!("duplicate member `{member}` in `({tag} {name} ...)`")));
        }
        seen.push(member);
    }
    match tag {
        "enum" => Ok(ColDomain::Enum {
            name,
            variants: seen,
        }),
        "bitflags" => {
            if seen.len() > 64 {
                return Err(format!(
                    "{}: `(bitflags {name} ...)` supports at most 64 flags, got {}",
                    sp.fmt_loc(None),
                    seen.len()
                ));
            }
            let flags: Vec<(String, u64)> = seen
                .into_iter()
                .enumerate()
                .map(|(i, f)| (f, 1u64 << i))
                .collect();
            let all_mask = if flags.len() == 64 {
                u64::MAX
            } else {
                (1u64 << flags.len()) - 1
            };
            Ok(ColDomain::Bitflags {
                name,
                flags,
                all_mask,
            })
        }
        other => Err(format!(
            "{}: unknown domain declaration tag `{other}`",
            sp.fmt_loc(None)
        )),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSpec {
    pub name: String,
    pub ty: ScalarType,
    /// Optional closed float interval `[lo, hi]` used for `f32` SMT `QF_BVFP` preconditions.
    pub range: Option<(f32, f32)>,
    /// Optional closed integer interval `[lo, hi]` used for integer SMT `QF_BVFP` preconditions.
    pub int_range: Option<(i64, i64)>,
    /// Optional `(enum <Name>)` or `(bitflags <Name>)` domain constraint.
    pub domain: Option<ColDomain>,
}

/// Runtime uniform scalar parameter attached to a `TableSpec` (`4` bytes total regardless of `capacity`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParamSpec {
    pub name: String,
    pub ty: ScalarType,
    pub default_bits: u32,
    pub range: Option<(f32, f32)>,
    pub int_range: Option<(i64, i64)>,
}

impl ParamSpec {
    pub fn default_f32(&self) -> f32 {
        f32::from_bits(self.default_bits)
    }

    pub fn default_i32(&self) -> i32 {
        self.default_bits as i32
    }

    pub fn default_u32(&self) -> u32 {
        self.default_bits
    }

    pub fn as_column_spec(&self) -> ColumnSpec {
        ColumnSpec {
            name: self.name.clone(),
            ty: self.ty,
            range: self.range,
            int_range: self.int_range,
            domain: None,
        }
    }
}

/// Logical relational table declaration keyed by an opaque identifier rather than raw index.
#[derive(Debug, Clone, PartialEq)]
pub struct TableSpec {
    pub name: String,
    pub key_name: String,
    pub key_type: String,
    pub capacity: usize,
    pub grid_2d: Option<(String, String)>,
    pub params: Vec<ParamSpec>,
    pub columns: Vec<ColumnSpec>,
}

impl TableSpec {
    pub fn find_column(&self, col_name: &str) -> Option<&ColumnSpec> {
        self.columns.iter().find(|c| c.name == col_name)
    }

    pub fn find_param(&self, param_name: &str) -> Option<(usize, &ParamSpec)> {
        self.params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == param_name)
    }
}

/// Associative & commutative monoid reduction operators supported in `Spec` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Add,
    Min,
    Max,
    Count,
}

impl ReduceOp {
    /// Finite IEEE-754 `f32` monoid identity element `e_M` such that `x op e_M == x`.
    pub fn identity_f32(self) -> f32 {
        match self {
            Self::Add | Self::Count => 0.0,
            Self::Min => f32::MAX,
            Self::Max => -f32::MAX,
        }
    }

    #[inline]
    pub fn combine_f32(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Add | Self::Count => a + b,
            Self::Min => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            Self::Max => {
                if a > b {
                    a
                } else {
                    b
                }
            }
        }
    }

    /// Signed 32-bit `i32` monoid identity element `e_M`.
    pub fn identity_i32(self) -> i32 {
        match self {
            Self::Add | Self::Count => 0,
            Self::Min => i32::MAX,
            Self::Max => i32::MIN,
        }
    }

    /// Unsigned 32-bit `u32` monoid identity element `e_M`.
    pub fn identity_u32(self) -> u32 {
        match self {
            Self::Add | Self::Count => 0,
            Self::Min => u32::MAX,
            Self::Max => 0,
        }
    }

    #[inline]
    pub fn combine_i32(self, a: i32, b: i32) -> i32 {
        match self {
            Self::Add | Self::Count => a.wrapping_add(b),
            Self::Min => a.min(b),
            Self::Max => a.max(b),
        }
    }

    #[inline]
    pub fn combine_u32(self, a: u32, b: u32) -> u32 {
        match self {
            Self::Add | Self::Count => a.wrapping_add(b),
            Self::Min => a.min(b),
            Self::Max => a.max(b),
        }
    }

    #[inline]
    pub fn combine_f64(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Add | Self::Count => a + b,
            Self::Min => a.min(b),
            Self::Max => a.max(b),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Min => "min",
            Self::Max => "max",
            Self::Count => "count",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinIntOp {
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
}

/// Out-of-bounds index handling mode for read-only `(lookup ...)` and `(lookup_2d ...)` gathers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupMode {
    Clamp,
    Wrap,
    Reflect101,
}

impl LookupMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clamp => "clamp",
            Self::Wrap => "wrap",
            Self::Reflect101 => "reflect101",
        }
    }
}

#[derive(Debug, Clone)]
struct PureDef {
    params: Vec<String>,
    body: Expr,
}

/// Pure per-row mathematical and logical expression AST in `Spec`.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Col(String),
    LitF32(f32),
    LitInt(i64),
    LitBool(bool),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Abs(Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Clamp(Box<Expr>, Box<Expr>, Box<Expr>),
    Fma(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `sin(2 * pi * x)` over normalized phase `x in [0.0, 1.0]`.
    Sin2Pi(Box<Expr>),
    /// Certified non-negative exponential `exp(-clamp(x, 0.0, 87.0))` in `(0.0, 1.0]`.
    ExpNeg(Box<Expr>),
    /// Domain-guarded IEEE-754 square root `sqrt(max(x, 0.0))`.
    Sqrt(Box<Expr>),
    /// Certified base-2 logarithm `log2(max(x, 1.17549435e-38))` (exact on powers of 2).
    Log2(Box<Expr>),
    /// Certified signed base-2 exponential `2^(clamp(x, -126.0, 126.0))` (`C0`-exact across octaves).
    Exp2(Box<Expr>),
    /// Unit-interval wrap `if x >= 1.0 { x - 1.0 } else { x }`.
    FractUnit(Box<Expr>),
    /// Lexical local bindings `(let ((v1 e1) ...) body)`.
    Let(Vec<(String, Expr)>, Box<Expr>),
    /// 2D stencil neighbor read `(nb <col_name>)` inside `(stencil_2d ...)`.
    Nb(String),
    /// Bounded read-only 1D gather `(lookup <col> <idx_i32> clamp|wrap)`.
    Lookup {
        col: String,
        idx: Box<Expr>,
        mode: LookupMode,
    },
    /// Bounded read-only 2D grid gather `(lookup_2d <col> <x_i32> <y_i32> clamp|reflect101|wrap)`.
    Lookup2d {
        col: String,
        x: Box<Expr>,
        y: Box<Expr>,
        mode: LookupMode,
    },
    /// Conditional `if a >= b { then_e } else { else_e }`.
    SelectGe(Box<Expr>, Box<Expr>, Box<Expr>, Box<Expr>),
    /// Bitwise / shift operation on `i32` or `u32`.
    BitOp(BinIntOp, Box<Expr>, Box<Expr>),
    /// Comparison returning `bool` (`=`, `!=`, `<`, `<=`, `>`, `>=`).
    Cmp(RelOp, Box<Expr>, Box<Expr>),
    /// Boolean conjunction/disjunction (`and`, `or`).
    Logic(LogicOp, Box<Expr>, Box<Expr>),
    /// Boolean negation (`not`).
    Not(Box<Expr>),
    /// General conditional `(if cond then_expr else_expr)`.
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Conditional filter `(where cond value_expr)` substituting the enclosing reduction's
    /// monoid identity (`0.0` for `add`/`count`, `+FLT_MAX` for `min`, `-FLT_MAX` for `max`) when false.
    Where(Box<Expr>, Box<Expr>),
    /// Explicit scalar type conversions.
    ToF32(Box<Expr>),
    ToI32(Box<Expr>),
    ToU32(Box<Expr>),
    /// Extracts byte lane `0..=3` from a packed `u32` word (`(unpack_u8 expr lane)`).
    UnpackU8(Box<Expr>, u8),
    /// Packs four byte lanes `[r, g, b, a]` into a single `u32` RGBA8 word (`(pack_u8x4 r g b a)`).
    PackU8x4([Box<Expr>; 4]),
}

impl Expr {
    pub fn collect_columns(&self, out: &mut Vec<String>) {
        self.collect_columns_scoped(&[], out);
    }

    pub fn collect_columns_scoped(&self, bound: &[String], out: &mut Vec<String>) {
        match self {
            Self::Col(c) => {
                if !bound.iter().any(|b| b == c) && !out.iter().any(|x| x == c) {
                    out.push(c.clone());
                }
            }
            Self::Nb(c) => {
                if !out.iter().any(|x| x == c) {
                    out.push(c.clone());
                }
            }
            Self::Lookup { col, idx, .. } => {
                if !out.iter().any(|x| x == col) {
                    out.push(col.clone());
                }
                idx.collect_columns_scoped(bound, out);
            }
            Self::Lookup2d { col, x, y, .. } => {
                if !out.iter().any(|x| x == col) {
                    out.push(col.clone());
                }
                x.collect_columns_scoped(bound, out);
                y.collect_columns_scoped(bound, out);
            }
            Self::Let(bindings, body) => {
                let mut local_bound: Vec<String> = bound.to_vec();
                for (var, val_expr) in bindings {
                    val_expr.collect_columns_scoped(&local_bound, out);
                    local_bound.push(var.clone());
                }
                body.collect_columns_scoped(&local_bound, out);
            }
            Self::LitF32(_) | Self::LitInt(_) | Self::LitBool(_) => {}
            Self::Neg(a)
            | Self::Abs(a)
            | Self::Sin2Pi(a)
            | Self::ExpNeg(a)
            | Self::Sqrt(a)
            | Self::Log2(a)
            | Self::Exp2(a)
            | Self::FractUnit(a)
            | Self::Not(a)
            | Self::ToF32(a)
            | Self::ToI32(a)
            | Self::ToU32(a)
            | Self::UnpackU8(a, _) => a.collect_columns_scoped(bound, out),
            Self::PackU8x4(lanes) => {
                for l in lanes {
                    l.collect_columns_scoped(bound, out);
                }
            }
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::BitOp(_, a, b)
            | Self::Cmp(_, a, b)
            | Self::Logic(_, a, b)
            | Self::Where(a, b) => {
                a.collect_columns_scoped(bound, out);
                b.collect_columns_scoped(bound, out);
            }
            Self::Fma(a, b, c) | Self::Clamp(a, b, c) | Self::If(a, b, c) => {
                a.collect_columns_scoped(bound, out);
                b.collect_columns_scoped(bound, out);
                c.collect_columns_scoped(bound, out);
            }
            Self::SelectGe(a, b, t, f) => {
                a.collect_columns_scoped(bound, out);
                b.collect_columns_scoped(bound, out);
                t.collect_columns_scoped(bound, out);
                f.collect_columns_scoped(bound, out);
            }
        }
    }

    pub fn collect_lookup_info(&self, cols: &mut Vec<String>, has_2d: &mut bool) {
        match self {
            Self::Lookup { col, idx, .. } => {
                if !cols.iter().any(|x| x == col) {
                    cols.push(col.clone());
                }
                idx.collect_lookup_info(cols, has_2d);
            }
            Self::Lookup2d { col, x, y, .. } => {
                *has_2d = true;
                if !cols.iter().any(|x| x == col) {
                    cols.push(col.clone());
                }
                x.collect_lookup_info(cols, has_2d);
                y.collect_lookup_info(cols, has_2d);
            }
            Self::Let(bindings, body) => {
                for (_, ve) in bindings {
                    ve.collect_lookup_info(cols, has_2d);
                }
                body.collect_lookup_info(cols, has_2d);
            }
            Self::Col(_) | Self::Nb(_) | Self::LitF32(_) | Self::LitInt(_) | Self::LitBool(_) => {}
            Self::Neg(a)
            | Self::Abs(a)
            | Self::Sin2Pi(a)
            | Self::ExpNeg(a)
            | Self::Sqrt(a)
            | Self::Log2(a)
            | Self::Exp2(a)
            | Self::FractUnit(a)
            | Self::Not(a)
            | Self::ToF32(a)
            | Self::ToI32(a)
            | Self::ToU32(a)
            | Self::UnpackU8(a, _) => a.collect_lookup_info(cols, has_2d),
            Self::PackU8x4(lanes) => {
                for l in lanes {
                    l.collect_lookup_info(cols, has_2d);
                }
            }
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::BitOp(_, a, b)
            | Self::Cmp(_, a, b)
            | Self::Logic(_, a, b)
            | Self::Where(a, b) => {
                a.collect_lookup_info(cols, has_2d);
                b.collect_lookup_info(cols, has_2d);
            }
            Self::Fma(a, b, c) | Self::Clamp(a, b, c) | Self::If(a, b, c) => {
                a.collect_lookup_info(cols, has_2d);
                b.collect_lookup_info(cols, has_2d);
                c.collect_lookup_info(cols, has_2d);
            }
            Self::SelectGe(a, b, t, f) => {
                a.collect_lookup_info(cols, has_2d);
                b.collect_lookup_info(cols, has_2d);
                t.collect_lookup_info(cols, has_2d);
                f.collect_lookup_info(cols, has_2d);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanMode {
    Exclusive,
    Inclusive,
}

impl ScanMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exclusive => "exclusive",
            Self::Inclusive => "inclusive",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScanSpec {
    pub mode: ScanMode,
    pub op: ReduceOp,
    pub dst_col: String,
    pub expr: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompactSpec {
    pub dst_col: String,
    pub pred: Expr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilAxis {
    XY,
    X,
    Y,
}

impl StencilAxis {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XY => "xy",
            Self::X => "x",
            Self::Y => "y",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilBorder {
    Reflect101,
    Clamp,
    Zero,
}

impl StencilBorder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reflect101 => "reflect101",
            Self::Clamp => "clamp",
            Self::Zero => "zero",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StencilVarInit {
    pub name: String,
    pub ty: ScalarType,
    pub init: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stencil2dSpec {
    pub axis: StencilAxis,
    pub max_radius: i32,
    pub radius_expr: Expr,
    pub border: StencilBorder,
    pub passes: usize,
    pub pass_var: Option<String>,
    pub states: Vec<StencilVarInit>,
    pub accs: Vec<StencilVarInit>,
    pub step_lets: Vec<(String, Expr)>,
    pub step_next: Vec<(String, Expr)>,
    pub after_pass: Vec<(String, Expr)>,
    pub commits: Vec<(String, Expr)>,
}

impl Stencil2dSpec {
    pub fn collect_symbols(&self, out: &mut Vec<String>) {
        self.radius_expr.collect_columns_scoped(&[], out);
        let mut state_bound: Vec<String> = Vec::new();
        for st in &self.states {
            st.init.collect_columns_scoped(&state_bound, out);
            state_bound.push(st.name.clone());
        }
        let mut pass_bound = state_bound.clone();
        if let Some(ref pv) = self.pass_var {
            pass_bound.push(pv.clone());
        }
        let mut acc_bound = pass_bound.clone();
        for ac in &self.accs {
            ac.init.collect_columns_scoped(&pass_bound, out);
            acc_bound.push(ac.name.clone());
        }
        let mut step_bound = acc_bound.clone();
        step_bound.push("dx".to_string());
        step_bound.push("dy".to_string());
        for (ln, le) in &self.step_lets {
            le.collect_columns_scoped(&step_bound, out);
            step_bound.push(ln.clone());
        }
        for (_, ne) in &self.step_next {
            ne.collect_columns_scoped(&step_bound, out);
        }
        for (_, ae) in &self.after_pass {
            ae.collect_columns_scoped(&acc_bound, out);
        }
        let mut commit_bound = state_bound;
        for ac in &self.accs {
            commit_bound.push(ac.name.clone());
        }
        for (dst_col, ce) in &self.commits {
            if !out.iter().any(|x| x == dst_col) {
                out.push(dst_col.clone());
            }
            ce.collect_columns_scoped(&commit_bound, out);
        }
    }

    pub fn neighbor_columns(&self) -> Vec<String> {
        let mut nbs = Vec::new();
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
        for (_, le) in &self.step_lets {
            walk_nb(le, &mut nbs);
        }
        for (_, ne) in &self.step_next {
            walk_nb(ne, &mut nbs);
        }
        nbs
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct KernelSpec {
    pub name: String,
    pub table: String,
    pub equivalence: EquivalencePolicy,
    pub reduce: Option<(ReduceOp, Expr)>,
    pub extra_reduces: Vec<(ReduceOp, Expr)>,
    pub updates: Vec<(String, Expr)>,
    pub scans: Vec<ScanSpec>,
    pub compacts: Vec<CompactSpec>,
    pub stencils: Vec<Stencil2dSpec>,
}

impl KernelSpec {
    pub fn all_reduces(&self) -> Vec<&(ReduceOp, Expr)> {
        let mut out =
            Vec::with_capacity(usize::from(self.reduce.is_some()) + self.extra_reduces.len());
        if let Some(ref r) = self.reduce {
            out.push(r);
        }
        out.extend(self.extra_reduces.iter());
        out
    }

    pub fn num_reduces(&self) -> usize {
        usize::from(self.reduce.is_some()) + self.extra_reduces.len()
    }

    pub fn referenced_columns(&self) -> Vec<String> {
        let mut cols = Vec::new();
        for (_, r_expr) in self.all_reduces() {
            r_expr.collect_columns(&mut cols);
        }
        for (target_col, expr) in &self.updates {
            if !cols.iter().any(|x| x == target_col) {
                cols.push(target_col.clone());
            }
            expr.collect_columns(&mut cols);
        }
        for scan in &self.scans {
            if !cols.iter().any(|x| x == &scan.dst_col) {
                cols.push(scan.dst_col.clone());
            }
            scan.expr.collect_columns(&mut cols);
        }
        for comp in &self.compacts {
            if !cols.iter().any(|x| x == &comp.dst_col) {
                cols.push(comp.dst_col.clone());
            }
            comp.pred.collect_columns(&mut cols);
        }
        for st in &self.stencils {
            st.collect_symbols(&mut cols);
        }
        cols
    }

    pub fn referenced_table_columns(&self, table: &TableSpec) -> Vec<String> {
        self.referenced_columns()
            .into_iter()
            .filter(|name| table.find_column(name).is_some())
            .collect()
    }

    pub fn lookup_info(&self) -> (Vec<String>, bool) {
        let mut cols = Vec::new();
        let mut has_2d = false;
        for (_, r) in self.all_reduces() {
            r.collect_lookup_info(&mut cols, &mut has_2d);
        }
        for (_, e) in &self.updates {
            e.collect_lookup_info(&mut cols, &mut has_2d);
        }
        for s in &self.scans {
            s.expr.collect_lookup_info(&mut cols, &mut has_2d);
        }
        for c in &self.compacts {
            c.pred.collect_lookup_info(&mut cols, &mut has_2d);
        }
        for st in &self.stencils {
            st.radius_expr.collect_lookup_info(&mut cols, &mut has_2d);
            for sv in &st.states {
                sv.init.collect_lookup_info(&mut cols, &mut has_2d);
            }
            for av in &st.accs {
                av.init.collect_lookup_info(&mut cols, &mut has_2d);
            }
            for (_, le) in &st.step_lets {
                le.collect_lookup_info(&mut cols, &mut has_2d);
            }
            for (_, ne) in &st.step_next {
                ne.collect_lookup_info(&mut cols, &mut has_2d);
            }
            for (_, ae) in &st.after_pass {
                ae.collect_lookup_info(&mut cols, &mut has_2d);
            }
            for (_, ce) in &st.commits {
                ce.collect_lookup_info(&mut cols, &mut has_2d);
            }
        }
        (cols, has_2d)
    }

    pub fn is_column_mutated(&self, col: &str) -> bool {
        self.updates.iter().any(|(u, _)| u == col)
            || self.scans.iter().any(|s| s.dst_col == col)
            || self.compacts.iter().any(|c| c.dst_col == col)
            || self
                .stencils
                .iter()
                .any(|st| st.commits.iter().any(|(u, _)| u == col))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolValExpr {
    MixedSlotEpoch,
    ActiveEpoch,
    StaleSentinel,
    FreeSlots,
    InFlightSlots,
    ReadySlots,
    IntLit(i64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolPred {
    True,
    False,
    Not(Box<ProtocolPred>),
    And(Vec<ProtocolPred>),
    Or(Vec<ProtocolPred>),
    Implies(Box<ProtocolPred>, Box<ProtocolPred>),
    Cmp(RelOp, ProtocolValExpr, ProtocolValExpr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclarativeProtocolSpec {
    pub name: String,
    pub slots: usize,
    pub max_epoch: u8,
    pub enforce_epoch_guard: bool,
    pub always: Vec<ProtocolPred>,
    pub never: Vec<ProtocolPred>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActionSummary {
    pub name: String,
    pub ensures_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineSpec {
    pub name: String,
    pub table: String,
    pub steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpecModule {
    pub name: String,
    pub domains: Vec<ColDomain>,
    pub tables: Vec<TableSpec>,
    pub states: Vec<StateVarSpec>,
    pub invariants: Vec<InvariantSpec>,
    pub actions: Vec<ActionSummary>,
    pub discrete_actions: Vec<ActionSpec>,
    pub kernels: Vec<KernelSpec>,
    pub pipelines: Vec<PipelineSpec>,
    pub protocols: Vec<DeclarativeProtocolSpec>,
}

impl SpecModule {
    pub fn find_domain(&self, name: &str) -> Option<&ColDomain> {
        self.domains.iter().find(|d| d.name() == name)
    }

    pub fn find_table(&self, name: &str) -> Option<&TableSpec> {
        self.tables.iter().find(|t| t.name == name)
    }

    pub fn find_kernel(&self, name: &str) -> Option<&KernelSpec> {
        self.kernels.iter().find(|k| k.name == name)
    }

    pub fn find_pipeline(&self, name: &str) -> Option<&PipelineSpec> {
        self.pipelines.iter().find(|p| p.name == name)
    }

    pub fn find_discrete_action(&self, name: &str) -> Option<&ActionSpec> {
        self.discrete_actions.iter().find(|a| a.name == name)
    }
}

fn parse_i64_literal_str(s: &str) -> Option<i64> {
    parse_int_literal_i128(s).and_then(|v| {
        if v >= i64::MIN as i128 && v <= u64::MAX as i128 {
            Some(v as i64)
        } else {
            None
        }
    })
}

fn parse_usize_atom(s: &Sexp, ctx: &str) -> Result<usize, String> {
    let a = s.as_atom()?;
    a.parse::<usize>().map_err(|e| {
        let sp = s.span();
        format!("invalid integer `{a}` in {ctx} at {}:{}: {e}", sp.line, sp.col)
    })
}

fn parse_f32_atom(s: &Sexp, ctx: &str) -> Result<f32, String> {
    let a = s.as_atom()?;
    a.parse::<f32>().map_err(|e| {
        let sp = s.span();
        format!("invalid float `{a}` in {ctx} at {}:{}: {e}", sp.line, sp.col)
    })
}

fn parse_i64_atom(s: &Sexp, ctx: &str) -> Result<i64, String> {
    let a = s.as_atom()?;
    parse_i64_literal_str(a).ok_or_else(|| {
        let sp = s.span();
        format!("invalid integer `{a}` in {ctx} at {}:{}", sp.line, sp.col)
    })
}

fn parse_bool_atom(s: &Sexp, ctx: &str) -> Result<bool, String> {
    match s.as_atom()? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => {
            let sp = s.span();
            Err(format!(
                "expected `true` or `false` in {ctx} at {}:{}, found `{other}`",
                sp.line, sp.col
            ))
        }
    }
}

fn is_reserved_expr_op(op: &str) -> bool {
    matches!(
        op,
        "+" | "-"
            | "*"
            | "/"
            | "neg"
            | "abs"
            | "min"
            | "max"
            | "clamp"
            | "fma"
            | "sin_2pi"
            | "exp_neg"
            | "sqrt"
            | "log2"
            | "exp2"
            | "fract_unit"
            | "nb"
            | "lookup"
            | "lookup_2d"
            | "let"
            | "select_ge"
            | "bit_and"
            | "&"
            | "bit_or"
            | "|"
            | "bit_xor"
            | "^"
            | "shl"
            | "<<"
            | "shr"
            | ">>"
            | "="
            | "=="
            | "!="
            | "<"
            | "<="
            | ">"
            | ">="
            | "and"
            | "or"
            | "not"
            | "!"
            | "if"
            | "where"
            | "to_f32"
            | "to_i32"
            | "to_u32"
            | "unpack_u8"
            | "pack_u8x4"
            | "def"
    )
}

fn alpha_rename_params(expr: &Expr, mapping: &[(String, String)], shadowed: &[String]) -> Expr {
    match expr {
        Expr::Col(c) => {
            if !shadowed.iter().any(|s| s == c) {
                if let Some((_, fresh)) = mapping.iter().find(|(p, _)| p == c) {
                    return Expr::Col(fresh.clone());
                }
            }
            Expr::Col(c.clone())
        }
        Expr::Nb(c) => Expr::Nb(c.clone()),
        Expr::Lookup { col, idx, mode } => Expr::Lookup {
            col: col.clone(),
            idx: Box::new(alpha_rename_params(idx, mapping, shadowed)),
            mode: *mode,
        },
        Expr::Lookup2d { col, x, y, mode } => Expr::Lookup2d {
            col: col.clone(),
            x: Box::new(alpha_rename_params(x, mapping, shadowed)),
            y: Box::new(alpha_rename_params(y, mapping, shadowed)),
            mode: *mode,
        },
        Expr::Let(bs, body) => {
            let mut local_shadow = shadowed.to_vec();
            let mut new_bs = Vec::with_capacity(bs.len());
            for (var, ve) in bs {
                let rve = alpha_rename_params(ve, mapping, &local_shadow);
                local_shadow.push(var.clone());
                new_bs.push((var.clone(), rve));
            }
            Expr::Let(
                new_bs,
                Box::new(alpha_rename_params(body, mapping, &local_shadow)),
            )
        }
        Expr::LitF32(v) => Expr::LitF32(*v),
        Expr::LitInt(v) => Expr::LitInt(*v),
        Expr::LitBool(b) => Expr::LitBool(*b),
        Expr::Add(a, b) => Expr::Add(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Sub(a, b) => Expr::Sub(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Mul(a, b) => Expr::Mul(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Div(a, b) => Expr::Div(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Neg(a) => Expr::Neg(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Abs(a) => Expr::Abs(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Min(a, b) => Expr::Min(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Max(a, b) => Expr::Max(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Clamp(a, b, c) => Expr::Clamp(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(c, mapping, shadowed)),
        ),
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(c, mapping, shadowed)),
        ),
        Expr::Sin2Pi(a) => Expr::Sin2Pi(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::ExpNeg(a) => Expr::ExpNeg(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Sqrt(a) => Expr::Sqrt(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Log2(a) => Expr::Log2(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::Exp2(a) => Expr::Exp2(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::FractUnit(a) => Expr::FractUnit(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::SelectGe(a, b, t, f) => Expr::SelectGe(
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(t, mapping, shadowed)),
            Box::new(alpha_rename_params(f, mapping, shadowed)),
        ),
        Expr::BitOp(op, a, b) => Expr::BitOp(
            *op,
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Cmp(op, a, b) => Expr::Cmp(
            *op,
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Logic(op, a, b) => Expr::Logic(
            *op,
            Box::new(alpha_rename_params(a, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
        ),
        Expr::Not(a) => Expr::Not(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::If(c, t, f) => Expr::If(
            Box::new(alpha_rename_params(c, mapping, shadowed)),
            Box::new(alpha_rename_params(t, mapping, shadowed)),
            Box::new(alpha_rename_params(f, mapping, shadowed)),
        ),
        Expr::Where(c, v) => Expr::Where(
            Box::new(alpha_rename_params(c, mapping, shadowed)),
            Box::new(alpha_rename_params(v, mapping, shadowed)),
        ),
        Expr::ToF32(a) => Expr::ToF32(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::ToI32(a) => Expr::ToI32(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::ToU32(a) => Expr::ToU32(Box::new(alpha_rename_params(a, mapping, shadowed))),
        Expr::UnpackU8(a, lane) => {
            Expr::UnpackU8(Box::new(alpha_rename_params(a, mapping, shadowed)), *lane)
        }
        Expr::PackU8x4([r, g, b, a]) => Expr::PackU8x4([
            Box::new(alpha_rename_params(r, mapping, shadowed)),
            Box::new(alpha_rename_params(g, mapping, shadowed)),
            Box::new(alpha_rename_params(b, mapping, shadowed)),
            Box::new(alpha_rename_params(a, mapping, shadowed)),
        ]),
    }
}

fn parse_def(
    items: &[Sexp],
    sp_line: usize,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<(String, PureDef), String> {
    if items.len() != 2 {
        return Err(format!(
            "`(def (<name> <p1> ...) <body>)` expects signature list and body expression at line {sp_line}"
        ));
    }
    let sig = items[0].as_list()?;
    if sig.is_empty() {
        return Err(format!(
            "`(def (<name> ...) <body>)` requires a macro name at line {sp_line}"
        ));
    }
    let fn_name = sig[0].as_atom()?.to_string();
    if is_reserved_expr_op(&fn_name) {
        return Err(format!(
            "`(def ({fn_name} ...))` at line {sp_line} cannot redefine builtin operator `{fn_name}`"
        ));
    }
    if defs.iter().any(|(n, _)| n == &fn_name) {
        return Err(format!(
            "duplicate `(def ({fn_name} ...))` declaration at line {sp_line}"
        ));
    }
    let mut params = Vec::with_capacity(sig.len() - 1);
    for p_node in &sig[1..] {
        let p = p_node.as_atom()?.to_string();
        if p == "true"
            || p == "false"
            || parse_i64_literal_str(&p).is_some()
            || p.parse::<f32>().is_ok()
        {
            return Err(format!(
                "invalid parameter name `{p}` in `(def ({fn_name} ...))` at line {sp_line}"
            ));
        }
        if params.contains(&p) {
            return Err(format!(
                "duplicate parameter `{p}` in `(def ({fn_name} ...))` at line {sp_line}"
            ));
        }
        params.push(p);
    }
    // Parse body using ONLY previously declared `defs` (DAG-only; recursion is structurally rejected).
    let body = parse_expr_with_defs(&items[1], defs, domain_consts, seq)?;
    Ok((fn_name, PureDef { params, body }))
}

pub fn parse_expr(node: &Sexp) -> Result<Expr, String> {
    let mut seq = 0usize;
    parse_expr_with_defs(node, &[], &[], &mut seq)
}

fn parse_expr_with_defs(
    node: &Sexp,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<Expr, String> {
    match node {
        Sexp::Atom(s, _) => {
            if s == "true" {
                Ok(Expr::LitBool(true))
            } else if s == "false" {
                Ok(Expr::LitBool(false))
            } else if let Some((_, cv)) = domain_consts.iter().find(|(n, _)| n == s) {
                Ok(Expr::LitInt(*cv as i64))
            } else if let Some(iv) = parse_i64_literal_str(s) {
                Ok(Expr::LitInt(iv))
            } else if let Ok(fv) = s.parse::<f32>() {
                Ok(Expr::LitF32(fv))
            } else {
                Ok(Expr::Col(s.clone()))
            }
        }
        Sexp::List(items, sp) => {
            let Some(head_node) = items.first() else {
                return Err(format!("empty expression `()` at {}:{}", sp.line, sp.col));
            };
            let op = head_node.as_atom()?;
            let args = &items[1..];
            let parse_sub = |n: &Sexp, s: &mut usize| parse_expr_with_defs(n, defs, domain_consts, s);
            let check_arity = |expected: usize| -> Result<(), String> {
                if args.len() != expected {
                    Err(format!(
                        "`{op}` expects {expected} arguments at {}:{}, got {}",
                        sp.line,
                        sp.col,
                        args.len()
                    ))
                } else {
                    Ok(())
                }
            };

            match op {
                "+" => {
                    check_arity(2)?;
                    Ok(Expr::Add(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "-" => {
                    if args.len() == 1 {
                        Ok(Expr::Neg(Box::new(parse_sub(&args[0], seq)?)))
                    } else {
                        check_arity(2)?;
                        Ok(Expr::Sub(
                            Box::new(parse_sub(&args[0], seq)?),
                            Box::new(parse_sub(&args[1], seq)?),
                        ))
                    }
                }
                "*" => {
                    check_arity(2)?;
                    Ok(Expr::Mul(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "/" => {
                    check_arity(2)?;
                    Ok(Expr::Div(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "neg" => {
                    check_arity(1)?;
                    Ok(Expr::Neg(Box::new(parse_sub(&args[0], seq)?)))
                }
                "abs" => {
                    check_arity(1)?;
                    Ok(Expr::Abs(Box::new(parse_sub(&args[0], seq)?)))
                }
                "min" => {
                    check_arity(2)?;
                    Ok(Expr::Min(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "max" => {
                    check_arity(2)?;
                    Ok(Expr::Max(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "clamp" => {
                    check_arity(3)?;
                    Ok(Expr::Clamp(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                    ))
                }
                "fma" => {
                    check_arity(3)?;
                    Ok(Expr::Fma(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                    ))
                }
                "sin_2pi" => {
                    check_arity(1)?;
                    Ok(Expr::Sin2Pi(Box::new(parse_sub(&args[0], seq)?)))
                }
                "exp_neg" => {
                    check_arity(1)?;
                    Ok(Expr::ExpNeg(Box::new(parse_sub(&args[0], seq)?)))
                }
                "sqrt" => {
                    check_arity(1)?;
                    Ok(Expr::Sqrt(Box::new(parse_sub(&args[0], seq)?)))
                }
                "log2" => {
                    check_arity(1)?;
                    Ok(Expr::Log2(Box::new(parse_sub(&args[0], seq)?)))
                }
                "exp2" => {
                    check_arity(1)?;
                    Ok(Expr::Exp2(Box::new(parse_sub(&args[0], seq)?)))
                }
                "fract_unit" => {
                    check_arity(1)?;
                    Ok(Expr::FractUnit(Box::new(parse_sub(&args[0], seq)?)))
                }
                "nb" => {
                    check_arity(1)?;
                    Ok(Expr::Nb(args[0].as_atom()?.to_string()))
                }
                "lookup" => {
                    check_arity(3)?;
                    let col = args[0].as_atom()?.to_string();
                    let idx = parse_sub(&args[1], seq)?;
                    let mode = match args[2].as_atom()? {
                        "clamp" => LookupMode::Clamp,
                        "wrap" => LookupMode::Wrap,
                        "reflect101" => LookupMode::Reflect101,
                        other => {
                            return Err(format!(
                                "unknown `(lookup ...)` mode `{other}` at {}:{} (expected `clamp`, `wrap`, or `reflect101`)",
                                sp.line, sp.col
                            ))
                        }
                    };
                    Ok(Expr::Lookup {
                        col,
                        idx: Box::new(idx),
                        mode,
                    })
                }
                "lookup_2d" => {
                    check_arity(4)?;
                    let col = args[0].as_atom()?.to_string();
                    let x = parse_sub(&args[1], seq)?;
                    let y = parse_sub(&args[2], seq)?;
                    let mode = match args[3].as_atom()? {
                        "clamp" => LookupMode::Clamp,
                        "wrap" => LookupMode::Wrap,
                        "reflect101" => LookupMode::Reflect101,
                        other => {
                            return Err(format!(
                                "unknown `(lookup_2d ...)` mode `{other}` at {}:{} (expected `clamp`, `reflect101`, or `wrap`)",
                                sp.line, sp.col
                            ))
                        }
                    };
                    Ok(Expr::Lookup2d {
                        col,
                        x: Box::new(x),
                        y: Box::new(y),
                        mode,
                    })
                }
                "let" => {
                    check_arity(2)?;
                    let bind_list = args[0].as_list()?;
                    let mut bindings = Vec::with_capacity(bind_list.len());
                    for b in bind_list {
                        let pair = b.as_list()?;
                        if pair.len() != 2 {
                            return Err(format!(
                                "`(let ((var expr) ...) body)` binding expects 2 items at {}:{}",
                                sp.line, sp.col
                            ));
                        }
                        bindings.push((
                            pair[0].as_atom()?.to_string(),
                            parse_sub(&pair[1], seq)?,
                        ));
                    }
                    Ok(Expr::Let(bindings, Box::new(parse_sub(&args[1], seq)?)))
                }
                "select_ge" => {
                    check_arity(4)?;
                    Ok(Expr::SelectGe(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                        Box::new(parse_sub(&args[3], seq)?),
                    ))
                }
                "bit_and" | "&" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::BitAnd,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "bit_or" | "|" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::BitOr,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "bit_xor" | "^" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::BitXor,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "shl" | "<<" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::Shl,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "shr" | ">>" => {
                    check_arity(2)?;
                    Ok(Expr::BitOp(
                        BinIntOp::Shr,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "=" | "==" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Eq,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "!=" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Ne,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "<" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Lt,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "<=" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Le,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                ">" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Gt,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                ">=" => {
                    check_arity(2)?;
                    Ok(Expr::Cmp(
                        RelOp::Ge,
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                    ))
                }
                "and" => {
                    if args.len() < 2 {
                        return Err(format!("`and` expects >= 2 arguments at {}:{}", sp.line, sp.col));
                    }
                    let mut acc = parse_sub(&args[0], seq)?;
                    for next in &args[1..] {
                        acc = Expr::Logic(
                            LogicOp::And,
                            Box::new(acc),
                            Box::new(parse_sub(next, seq)?),
                        );
                    }
                    Ok(acc)
                }
                "or" => {
                    if args.len() < 2 {
                        return Err(format!("`or` expects >= 2 arguments at {}:{}", sp.line, sp.col));
                    }
                    let mut acc = parse_sub(&args[0], seq)?;
                    for next in &args[1..] {
                        acc = Expr::Logic(
                            LogicOp::Or,
                            Box::new(acc),
                            Box::new(parse_sub(next, seq)?),
                        );
                    }
                    Ok(acc)
                }
                "not" | "!" => {
                    check_arity(1)?;
                    Ok(Expr::Not(Box::new(parse_sub(&args[0], seq)?)))
                }
                "if" => {
                    check_arity(3)?;
                    Ok(Expr::If(
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                    ))
                }
                "where" => {
                    if args.len() == 1 {
                        Ok(Expr::Where(
                            Box::new(parse_sub(&args[0], seq)?),
                            Box::new(Expr::LitF32(1.0)),
                        ))
                    } else {
                        check_arity(2)?;
                        Ok(Expr::Where(
                            Box::new(parse_sub(&args[0], seq)?),
                            Box::new(parse_sub(&args[1], seq)?),
                        ))
                    }
                }
                "to_f32" => {
                    check_arity(1)?;
                    Ok(Expr::ToF32(Box::new(parse_sub(&args[0], seq)?)))
                }
                "to_i32" => {
                    check_arity(1)?;
                    Ok(Expr::ToI32(Box::new(parse_sub(&args[0], seq)?)))
                }
                "to_u32" => {
                    check_arity(1)?;
                    Ok(Expr::ToU32(Box::new(parse_sub(&args[0], seq)?)))
                }
                "unpack_u8" => {
                    check_arity(2)?;
                    let word = parse_sub(&args[0], seq)?;
                    let lane = parse_i64_atom(&args[1], "unpack_u8 lane")?;
                    if !(0..=3).contains(&lane) {
                        return Err(args[1].err(format!(
                            "`unpack_u8` lane must be in 0..=3, got {lane}"
                        )));
                    }
                    Ok(Expr::UnpackU8(Box::new(word), lane as u8))
                }
                "pack_u8x4" => {
                    check_arity(4)?;
                    Ok(Expr::PackU8x4([
                        Box::new(parse_sub(&args[0], seq)?),
                        Box::new(parse_sub(&args[1], seq)?),
                        Box::new(parse_sub(&args[2], seq)?),
                        Box::new(parse_sub(&args[3], seq)?),
                    ]))
                }
                other => {
                    if let Some((_, def)) = defs.iter().find(|(n, _)| n == other) {
                        if args.len() != def.params.len() {
                            return Err(format!(
                                "macro `{other}` expects {} arguments at {}:{}, got {}",
                                def.params.len(),
                                sp.line,
                                sp.col,
                                args.len()
                            ));
                        }
                        let mut parsed_args = Vec::with_capacity(args.len());
                        for a in args {
                            parsed_args.push(parse_sub(a, seq)?);
                        }
                        if def.params.is_empty() {
                            return Ok(def.body.clone());
                        }
                        let call_id = *seq;
                        *seq += 1;
                        let mut mapping = Vec::with_capacity(def.params.len());
                        let mut bindings = Vec::with_capacity(def.params.len());
                        for (p, arg_e) in def.params.iter().zip(parsed_args) {
                            let fresh = format!("__def{call_id}_{p}");
                            mapping.push((p.clone(), fresh.clone()));
                            bindings.push((fresh, arg_e));
                        }
                        let renamed = alpha_rename_params(&def.body, &mapping, &[]);
                        Ok(Expr::Let(bindings, Box::new(renamed)))
                    } else {
                        Err(format!(
                            "unknown Spec expression operator `{other}` at {}:{}",
                            sp.line, sp.col
                        ))
                    }
                }
            }
        }
    }
}

fn parse_table(body: &[Sexp], sp_line: usize, domains: &[ColDomain]) -> Result<TableSpec, String> {
    if body.len() < 3 {
        return Err(format!(
            "`(table ...)` at line {sp_line} requires name, `(key ...)`, and `(capacity ...)`"
        ));
    }
    let name = body[0].as_atom()?.to_string();
    let mut key_name = "id".to_string();
    let mut key_type = "u32".to_string();
    let mut capacity: Option<usize> = None;
    let mut grid_2d: Option<(String, String)> = None;
    let mut params: Vec<ParamSpec> = Vec::new();
    let mut columns = Vec::new();

    for item in &body[1..] {
        let list = item.as_list()?;
        let Some(tag) = list.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "key" => {
                if list.len() != 3 {
                    return Err(format!("`(key <name> <type>)` invalid in table `{name}`"));
                }
                key_name = list[1].as_atom()?.to_string();
                key_type = list[2].as_atom()?.to_string();
            }
            "capacity" => {
                if list.len() != 2 {
                    return Err(format!("`(capacity <N>)` invalid in table `{name}`"));
                }
                capacity = Some(parse_usize_atom(&list[1], "capacity")?);
            }
            "grid" => {
                if list.len() != 3 {
                    return Err(format!(
                        "`(grid <width_param> <height_param>)` expects 2 parameter names in table `{name}`"
                    ));
                }
                grid_2d = Some((
                    list[1].as_atom()?.to_string(),
                    list[2].as_atom()?.to_string(),
                ));
            }
            "param" => {
                if list.len() < 4 {
                    return Err(format!(
                        "`(param <name> <type> <default> [(range lo hi)])` invalid in table `{name}`"
                    ));
                }
                let p_name = list[1].as_atom()?.to_string();
                let ty = ScalarType::parse(list[2].as_atom()?);
                if !ty.is_hot_32bit() {
                    return Err(format!(
                        "param `{p_name}` in table `{name}` must be `f32`, `i32`, or `u32`"
                    ));
                }
                let default_bits = match ty {
                    ScalarType::F32 => parse_f32_atom(&list[3], "param default")?.to_bits(),
                    ScalarType::I32 => (parse_i64_atom(&list[3], "param default")? as i32) as u32,
                    ScalarType::U32 => parse_i64_atom(&list[3], "param default")? as u32,
                    _ => 0,
                };
                let mut range = None;
                let mut int_range = None;
                for attr in &list[4..] {
                    let attr_items = attr.expect_tagged_list("range")?;
                    if attr_items.len() != 2 {
                        return Err(format!(
                            "`(range <lo> <hi>)` expects 2 bounds on param `{p_name}`"
                        ));
                    }
                    if ty.is_integer() {
                        let lo = parse_i64_atom(&attr_items[0], "range lo")?;
                        let hi = parse_i64_atom(&attr_items[1], "range hi")?;
                        if lo > hi {
                            return Err(format!(
                                "invalid integer range [{lo}, {hi}] on param `{p_name}`"
                            ));
                        }
                        int_range = Some((lo, hi));
                        range = Some((lo as f32, hi as f32));
                    } else {
                        let lo = parse_f32_atom(&attr_items[0], "range lo")?;
                        let hi = parse_f32_atom(&attr_items[1], "range hi")?;
                        if lo > hi {
                            return Err(format!(
                                "invalid float range [{lo}, {hi}] on param `{p_name}`"
                            ));
                        }
                        range = Some((lo, hi));
                    }
                }
                params.push(ParamSpec {
                    name: p_name,
                    ty,
                    default_bits,
                    range,
                    int_range,
                });
            }
            "col" | "column" => {
                if list.len() < 3 {
                    return Err(format!("`(col <name> <type> ...)` invalid in table `{name}`"));
                }
                let col_name = list[1].as_atom()?.to_string();
                let ty = ScalarType::parse(list[2].as_atom()?);
                let mut range = None;
                let mut int_range = None;
                let mut domain: Option<ColDomain> = None;
                for attr in &list[3..] {
                    let attr_list = attr.as_list()?;
                    let attr_tag = attr_list
                        .first()
                        .ok_or_else(|| attr.err(format!("empty column attribute on `{col_name}`")))?
                        .as_atom()?;
                    match attr_tag {
                        "range" => {
                            let attr_items = &attr_list[1..];
                            if attr_items.len() != 2 {
                                return Err(attr.err(format!(
                                    "`(range <lo> <hi>)` expects 2 bounds on `{col_name}`"
                                )));
                            }
                            if ty.is_integer() {
                                let lo = parse_i64_atom(&attr_items[0], "range lo")?;
                                let hi = parse_i64_atom(&attr_items[1], "range hi")?;
                                if lo > hi {
                                    return Err(attr.err(format!(
                                        "invalid integer range [{lo}, {hi}] on `{col_name}`"
                                    )));
                                }
                                int_range = Some((lo, hi));
                                range = Some((lo as f32, hi as f32));
                            } else {
                                let lo = parse_f32_atom(&attr_items[0], "range lo")?;
                                let hi = parse_f32_atom(&attr_items[1], "range hi")?;
                                if lo > hi {
                                    return Err(attr.err(format!(
                                        "invalid float range [{lo}, {hi}] on `{col_name}`"
                                    )));
                                }
                                range = Some((lo, hi));
                            }
                        }
                        "enum" | "bitflags" => {
                            if attr_list.len() != 2 {
                                return Err(attr.err(format!(
                                    "`({attr_tag} <Name>)` expects 1 domain name on `{col_name}`"
                                )));
                            }
                            if !ty.is_integer() {
                                return Err(attr.err(format!(
                                    "`({attr_tag} ...)` on `{col_name}` requires an integer column"
                                )));
                            }
                            let dom_name = attr_list[1].as_atom()?;
                            let found = domains
                                .iter()
                                .find(|d| d.name() == dom_name)
                                .ok_or_else(|| {
                                    attr.err(format!(
                                        "unknown domain `{dom_name}` referenced on column `{col_name}`"
                                    ))
                                })?;
                            let kind_ok = (attr_tag == "enum"
                                && matches!(found, ColDomain::Enum { .. }))
                                || (attr_tag == "bitflags"
                                    && matches!(found, ColDomain::Bitflags { .. }));
                            if !kind_ok {
                                return Err(attr.err(format!(
                                    "domain `{dom_name}` does not match attribute `({attr_tag} ...)` on `{col_name}`"
                                )));
                            }
                            domain = Some(found.clone());
                        }
                        other => {
                            return Err(attr.err(format!(
                                "unknown attribute `({other} ...)` on column `{col_name}`"
                            )))
                        }
                    }
                }
                if int_range.is_none() {
                    if let Some(ref dom) = domain {
                        let (lo, hi) = dom.int_bounds();
                        int_range = Some((lo, hi));
                        range = Some((lo as f32, hi as f32));
                    } else if let Some((lo, hi)) = ty.default_int_range() {
                        int_range = Some((lo, hi));
                        range = Some((lo as f32, hi as f32));
                    }
                }
                columns.push(ColumnSpec {
                    name: col_name,
                    ty,
                    range,
                    int_range,
                    domain,
                });
            }
            other => {
                return Err(format!(
                    "unknown clause `({other} ...)` inside `(table {name})`"
                ))
            }
        }
    }

    let capacity =
        capacity.ok_or_else(|| format!("missing `(capacity <N>)` in `(table {name})`"))?;
    if let Some((ref w_name, ref h_name)) = grid_2d {
        let wp = params.iter().find(|p| &p.name == w_name).ok_or_else(|| {
            format!("`(grid {w_name} {h_name})` in table `{name}`: missing `(param {w_name} i32 ...)`")
        })?;
        let hp = params.iter().find(|p| &p.name == h_name).ok_or_else(|| {
            format!("`(grid {w_name} {h_name})` in table `{name}`: missing `(param {h_name} i32 ...)`")
        })?;
        if wp.ty != ScalarType::I32 || hp.ty != ScalarType::I32 {
            return Err(format!(
                "`(grid {w_name} {h_name})` dimensions in table `{name}` must have type `i32`"
            ));
        }
        let wd = wp.default_i32();
        let hd = hp.default_i32();
        if wd <= 0 || hd <= 0 || (wd as usize).saturating_mul(hd as usize) != capacity {
            return Err(format!(
                "`(grid {w_name} {h_name})` default dimensions ({wd} * {hd}) must be positive and equal table capacity ({capacity})"
            ));
        }
    }
    Ok(TableSpec {
        name,
        key_name,
        key_type,
        capacity,
        grid_2d,
        params,
        columns,
    })
}

fn parse_stencil_2d(
    items: &[Sexp],
    kernel_name: &str,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<Stencil2dSpec, String> {
    let mut axis = StencilAxis::XY;
    let mut radius: Option<(i32, Expr)> = None;
    let mut border = StencilBorder::Reflect101;
    let mut passes = 1usize;
    let mut pass_var: Option<String> = None;
    let mut states: Vec<StencilVarInit> = Vec::new();
    let mut accs: Vec<StencilVarInit> = Vec::new();
    let mut step_lets: Vec<(String, Expr)> = Vec::new();
    let mut step_next: Vec<(String, Expr)> = Vec::new();
    let mut after_pass: Vec<(String, Expr)> = Vec::new();
    let mut commits: Vec<(String, Expr)> = Vec::new();

    for sub in items {
        let cl = sub.as_list()?;
        let Some(tag) = cl.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "axis" => {
                if cl.len() != 2 {
                    return Err(format!("`(axis xy|x|y)` invalid in kernel `{kernel_name}`"));
                }
                axis = match cl[1].as_atom()? {
                    "xy" => StencilAxis::XY,
                    "x" | "h" => StencilAxis::X,
                    "y" | "v" => StencilAxis::Y,
                    other => {
                        return Err(format!(
                            "unknown stencil axis `{other}` in kernel `{kernel_name}` (expected `xy`, `x`, or `y`)"
                        ))
                    }
                };
            }
            "radius" => {
                if cl.len() != 3 {
                    return Err(format!(
                        "`(radius <max_r> <radius_expr>)` expects 2 arguments in kernel `{kernel_name}`"
                    ));
                }
                let max_r = parse_i64_atom(&cl[1], "stencil max_radius")? as i32;
                if !(0..=1024).contains(&max_r) {
                    return Err(format!(
                        "stencil `max_radius` ({max_r}) in kernel `{kernel_name}` must be in `0..=1024`"
                    ));
                }
                radius = Some((max_r, parse_expr_with_defs(&cl[2], defs, domain_consts, seq)?));
            }
            "border" => {
                if cl.len() != 2 {
                    return Err(format!(
                        "`(border reflect101|clamp|zero)` invalid in kernel `{kernel_name}`"
                    ));
                }
                border = match cl[1].as_atom()? {
                    "reflect101" => StencilBorder::Reflect101,
                    "clamp" => StencilBorder::Clamp,
                    "zero" => StencilBorder::Zero,
                    other => {
                        return Err(format!(
                            "unknown stencil border `{other}` in kernel `{kernel_name}`"
                        ))
                    }
                };
            }
            "passes" => {
                if cl.len() != 3 {
                    return Err(format!(
                        "`(passes <count> <pass_var>)` expects 2 arguments in kernel `{kernel_name}`"
                    ));
                }
                passes = parse_usize_atom(&cl[1], "stencil passes")?;
                if passes == 0 || passes > 64 {
                    return Err(format!(
                        "stencil `passes` ({passes}) in kernel `{kernel_name}` must be in `1..=64`"
                    ));
                }
                pass_var = Some(cl[2].as_atom()?.to_string());
            }
            "state" => {
                for sv in &cl[1..] {
                    let triple = sv.as_list()?;
                    if triple.len() != 3 {
                        return Err(format!(
                            "`(state (<name> <type> <init>) ...)` invalid in kernel `{kernel_name}`"
                        ));
                    }
                    let ty = ScalarType::parse(triple[1].as_atom()?);
                    if !ty.is_hot_32bit() {
                        return Err(format!(
                            "stencil state `{}` must be `f32`, `i32`, or `u32`",
                            triple[0].as_atom()?
                        ));
                    }
                    states.push(StencilVarInit {
                        name: triple[0].as_atom()?.to_string(),
                        ty,
                        init: parse_expr_with_defs(&triple[2], defs, domain_consts, seq)?,
                    });
                }
            }
            "acc" => {
                for av in &cl[1..] {
                    let triple = av.as_list()?;
                    if triple.len() != 3 {
                        return Err(format!(
                            "`(acc (<name> <type> <init>) ...)` invalid in kernel `{kernel_name}`"
                        ));
                    }
                    let ty = ScalarType::parse(triple[1].as_atom()?);
                    if !ty.is_hot_32bit() {
                        return Err(format!(
                            "stencil acc `{}` must be `f32`, `i32`, or `u32`",
                            triple[0].as_atom()?
                        ));
                    }
                    accs.push(StencilVarInit {
                        name: triple[0].as_atom()?.to_string(),
                        ty,
                        init: parse_expr_with_defs(&triple[2], defs, domain_consts, seq)?,
                    });
                }
            }
            "step" => {
                for st_item in &cl[1..] {
                    let sl = st_item.as_list()?;
                    let st_tag = sl
                        .first()
                        .ok_or_else(|| format!("empty form inside `(step ...)` in `{kernel_name}`"))?
                        .as_atom()?;
                    match st_tag {
                        "let" => {
                            if sl.len() != 3 {
                                return Err(format!(
                                    "`(let <var> <expr>)` inside stencil `step` expects 2 arguments in `{kernel_name}`"
                                ));
                            }
                            step_lets.push((sl[1].as_atom()?.to_string(), parse_expr_with_defs(&sl[2], defs, domain_consts, seq)?));
                        }
                        "next" => {
                            for nx in &sl[1..] {
                                let pair = nx.as_list()?;
                                if pair.len() != 2 {
                                    return Err(format!(
                                        "`(next (<acc> <expr>) ...)` invalid in `{kernel_name}`"
                                    ));
                                }
                                step_next
                                    .push((pair[0].as_atom()?.to_string(), parse_expr_with_defs(&pair[1], defs, domain_consts, seq)?));
                            }
                        }
                        other => {
                            return Err(format!(
                                "unknown stencil step clause `({other} ...)` in `{kernel_name}`"
                            ))
                        }
                    }
                }
            }
            "after_pass" => {
                for ap in &cl[1..] {
                    let pair = ap.as_list()?;
                    if pair.len() != 2 {
                        return Err(format!(
                            "`(after_pass (<state> <expr>) ...)` invalid in `{kernel_name}`"
                        ));
                    }
                    after_pass.push((pair[0].as_atom()?.to_string(), parse_expr_with_defs(&pair[1], defs, domain_consts, seq)?));
                }
            }
            "commit" => {
                for cm in &cl[1..] {
                    let ul = cm.as_list()?;
                    if ul.len() != 3 || ul[0].as_atom()? != "update" {
                        return Err(format!(
                            "`(commit (update <col> <expr>) ...)` invalid in `{kernel_name}`"
                        ));
                    }
                    commits.push((ul[1].as_atom()?.to_string(), parse_expr_with_defs(&ul[2], defs, domain_consts, seq)?));
                }
            }
            other => {
                return Err(format!(
                    "unknown `(stencil_2d ...)` clause `({other} ...)` in `{kernel_name}`"
                ))
            }
        }
    }

    let (max_radius, radius_expr) = radius.ok_or_else(|| {
        format!("`(stencil_2d ...)` in kernel `{kernel_name}` requires `(radius <max_r> <expr>)`")
    })?;
    if accs.is_empty() {
        return Err(format!(
            "`(stencil_2d ...)` in kernel `{kernel_name}` requires at least one `(acc ...)`"
        ));
    }
    if step_next.len() != accs.len()
        || !accs
            .iter()
            .zip(step_next.iter())
            .all(|(a, (n, _))| a.name == *n)
    {
        return Err(format!(
            "`(next ...)` in `(stencil_2d ...)` of kernel `{kernel_name}` must update every `acc` in declaration order"
        ));
    }
    if passes > 1 && !states.is_empty() && after_pass.len() != states.len() {
        return Err(format!(
            "`(after_pass ...)` in `(stencil_2d ...)` of kernel `{kernel_name}` must update every `state` in declaration order"
        ));
    }
    if commits.is_empty() {
        return Err(format!(
            "`(stencil_2d ...)` in kernel `{kernel_name}` requires at least one `(commit (update ...))`"
        ));
    }
    let built = Stencil2dSpec {
        axis,
        max_radius,
        radius_expr,
        border,
        passes,
        pass_var,
        states,
        accs,
        step_lets,
        step_next,
        after_pass,
        commits,
    };
    let nb_cols = built.neighbor_columns();
    for (dst, _) in &built.commits {
        if nb_cols.iter().any(|nb| nb == dst) {
            return Err(format!(
                "`(stencil_2d ...)` in kernel `{kernel_name}` cannot write in-place to neighbor-read column `{dst}` (use separate source/destination columns)"
            ));
        }
    }
    Ok(built)
}

fn parse_equivalence(clauses: &[Sexp]) -> Result<EquivalencePolicy, String> {
    let mut max_abs: Option<f64> = None;
    let mut max_ulp: Option<u32> = None;
    let mut exact = false;
    let mut forbid_nan_inf = true;

    for c in clauses {
        let items = c.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "exact_bits" => exact = true,
            "max_abs_err" => {
                if items.len() != 2 {
                    return Err("`(max_abs_err <float>)` expects 1 value".to_string());
                }
                let v = items[1]
                    .as_atom()?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid `max_abs_err`: {e}"))?;
                max_abs = Some(v);
            }
            "max_ulp" => {
                if items.len() != 2 {
                    return Err("`(max_ulp <u32>)` expects 1 integer".to_string());
                }
                let v = items[1]
                    .as_atom()?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid `max_ulp`: {e}"))?;
                max_ulp = Some(v);
            }
            "forbid_nan_inf" => {
                if items.len() != 2 {
                    return Err("`(forbid_nan_inf <bool>)` expects 1 bool".to_string());
                }
                forbid_nan_inf = parse_bool_atom(&items[1], "forbid_nan_inf")?;
            }
            other => return Err(format!("unknown equivalence policy attribute `{other}`")),
        }
    }

    if exact {
        Ok(EquivalencePolicy::ExactBits)
    } else if let Some(ulp) = max_ulp {
        Ok(EquivalencePolicy::MaxUlp {
            max_ulp: ulp,
            forbid_nan_inf,
        })
    } else if let Some(abs) = max_abs {
        Ok(EquivalencePolicy::MaxAbsErr {
            max_abs_err: abs,
            forbid_nan_inf,
        })
    } else {
        Ok(EquivalencePolicy::ExactBits)
    }
}

fn parse_kernel(
    body: &[Sexp],
    default_table: Option<&str>,
    defs: &[(String, PureDef)],
    domain_consts: &[(String, u64)],
    seq: &mut usize,
) -> Result<KernelSpec, String> {
    if body.len() < 2 {
        return Err("`(kernel <name> ...)` requires a name and body".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut table: Option<String> = default_table.map(str::to_string);
    let mut equivalence = EquivalencePolicy::ExactBits;
    let mut reduce: Option<(ReduceOp, Expr)> = None;
    let mut extra_reduces: Vec<(ReduceOp, Expr)> = Vec::new();
    let mut updates: Vec<(String, Expr)> = Vec::new();
    let mut scans: Vec<ScanSpec> = Vec::new();
    let mut compacts: Vec<CompactSpec> = Vec::new();
    let mut stencils: Vec<Stencil2dSpec> = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "table" => {
                if items.len() != 2 {
                    return Err(format!("`(table <TableName>)` invalid in kernel `{name}`"));
                }
                table = Some(items[1].as_atom()?.to_string());
            }
            "returns" => {}
            "equivalence" => {
                equivalence = parse_equivalence(&items[1..])?;
            }
            "reduce" => {
                if items.len() != 3 {
                    return Err(format!(
                        "`(reduce add|min|max|count <expr>)` expects 2 arguments in kernel `{name}`"
                    ));
                }
                let red_op = match items[1].as_atom()? {
                    "add" | "sum" => ReduceOp::Add,
                    "min" => ReduceOp::Min,
                    "max" => ReduceOp::Max,
                    "count" => ReduceOp::Count,
                    other => {
                        return Err(format!(
                            "unsupported reduction op `{other}` in kernel `{name}` (expected add, min, max, or count)"
                        ))
                    }
                };
                let parsed = parse_expr_with_defs(&items[2], defs, domain_consts, seq)?;
                let normalized = if red_op == ReduceOp::Count {
                    match parsed {
                        Expr::Where(cond, _) => Expr::Where(cond, Box::new(Expr::LitF32(1.0))),
                        cond => Expr::Where(Box::new(cond), Box::new(Expr::LitF32(1.0))),
                    }
                } else {
                    parsed
                };
                if reduce.is_none() {
                    reduce = Some((red_op, normalized));
                } else {
                    extra_reduces.push((red_op, normalized));
                }
            }
            "update" => {
                if items.len() != 3 {
                    return Err(clause.err(format!(
                        "`(update <col> <expr>)` expects column and expression in kernel `{name}`"
                    )));
                }
                let col = items[1].as_atom()?.to_string();
                let expr = parse_expr_with_defs(&items[2], defs, domain_consts, seq)?;
                updates.push((col, expr));
            }
            "scan" => {
                if items.len() != 5 {
                    return Err(format!(
                        "`(scan exclusive|inclusive add|min|max|count <dst_col> <expr>)` expects 4 arguments in kernel `{name}`"
                    ));
                }
                let mode = match items[1].as_atom()? {
                    "exclusive" => ScanMode::Exclusive,
                    "inclusive" => ScanMode::Inclusive,
                    other => {
                        return Err(format!(
                            "unsupported scan mode `{other}` in kernel `{name}` (expected `exclusive` or `inclusive`)"
                        ))
                    }
                };
                let op = match items[2].as_atom()? {
                    "add" | "sum" => ReduceOp::Add,
                    "min" => ReduceOp::Min,
                    "max" => ReduceOp::Max,
                    "count" => ReduceOp::Count,
                    other => {
                        return Err(format!(
                            "unsupported scan op `{other}` in kernel `{name}` (expected add, min, max, or count)"
                        ))
                    }
                };
                let dst_col = items[3].as_atom()?.to_string();
                let parsed = parse_expr_with_defs(&items[4], defs, domain_consts, seq)?;
                let expr = if op == ReduceOp::Count {
                    let cond = match parsed {
                        Expr::Where(c, _) => *c,
                        c => c,
                    };
                    Expr::If(
                        Box::new(cond),
                        Box::new(Expr::LitInt(1)),
                        Box::new(Expr::LitInt(0)),
                    )
                } else {
                    parsed
                };
                scans.push(ScanSpec {
                    mode,
                    op,
                    dst_col,
                    expr,
                });
            }
            "compact" => {
                if items.len() != 3 {
                    return Err(format!(
                        "`(compact <dst_col> <pred_expr>)` expects destination column and predicate in kernel `{name}`"
                    ));
                }
                let dst_col = items[1].as_atom()?.to_string();
                let pred = parse_expr_with_defs(&items[2], defs, domain_consts, seq)?;
                compacts.push(CompactSpec { dst_col, pred });
            }
            "stencil_2d" => {
                stencils.push(parse_stencil_2d(&items[1..], &name, defs, domain_consts, seq)?);
            }
            _ => {
                return Err(format!(
                    "unknown clause `({tag} ...)` in `(kernel {name})`"
                ));
            }
        }
    }

    let table = table.ok_or_else(|| format!("kernel `{name}` must bind a `(table <Name>)`"))?;

    let mut written_cols: Vec<&str> = Vec::new();
    for (u_col, _) in &updates {
        if written_cols.contains(&u_col.as_str()) {
            return Err(format!(
                "duplicate write to column `{u_col}` in kernel `{name}`"
            ));
        }
        written_cols.push(u_col.as_str());
    }
    for s in &scans {
        if written_cols.contains(&s.dst_col.as_str()) {
            return Err(format!(
                "duplicate write to column `{}` across update/scan/compact in kernel `{name}`",
                s.dst_col
            ));
        }
        written_cols.push(s.dst_col.as_str());
    }
    for c in &compacts {
        if written_cols.contains(&c.dst_col.as_str()) {
            return Err(format!(
                "duplicate write to column `{}` across update/scan/compact in kernel `{name}`",
                c.dst_col
            ));
        }
        written_cols.push(c.dst_col.as_str());
    }
    if !stencils.is_empty()
        && (stencils.len() > 1
            || reduce.is_some()
            || !updates.is_empty()
            || !scans.is_empty()
            || !compacts.is_empty())
    {
        return Err(format!(
            "kernel `{name}` with `(stencil_2d ...)` must be a standalone 2D stencil pass"
        ));
    }
    for st in &stencils {
        for (dst, _) in &st.commits {
            if written_cols.contains(&dst.as_str()) {
                return Err(format!(
                    "duplicate write to column `{dst}` in `(stencil_2d ...)` of kernel `{name}`"
                ));
            }
            written_cols.push(dst.as_str());
        }
    }

    // Ensure Phase-B `scan` / `compact` expressions do not depend on `compact` destination
    // columns or another `scan`'s destination column within the same synchronous step.
    for s in &scans {
        let mut s_refs = Vec::new();
        s.expr.collect_columns(&mut s_refs);
        for r in &s_refs {
            if compacts.iter().any(|c| &c.dst_col == r) {
                return Err(format!(
                    "scan `{}` in kernel `{name}` cannot read compact output column `{r}` in the same step",
                    s.dst_col
                ));
            }
            if scans.iter().any(|other| &other.dst_col == r && other.dst_col != s.dst_col) {
                return Err(format!(
                    "scan `{}` in kernel `{name}` cannot read sibling scan output column `{r}` in the same step",
                    s.dst_col
                ));
            }
        }
    }
    for c in &compacts {
        let mut c_refs = Vec::new();
        c.pred.collect_columns(&mut c_refs);
        for r in &c_refs {
            if compacts.iter().any(|other| &other.dst_col == r) {
                return Err(format!(
                    "compact `{}` in kernel `{name}` cannot read compact output column `{r}` in the same step",
                    c.dst_col
                ));
            }
            if scans.iter().any(|s| &s.dst_col == r) {
                return Err(format!(
                    "compact `{}` in kernel `{name}` cannot read scan output column `{r}` in the same step",
                    c.dst_col
                ));
            }
        }
    }

    let built_kernel = KernelSpec {
        name: name.clone(),
        table,
        equivalence,
        reduce,
        extra_reduces,
        updates,
        scans,
        compacts,
        stencils,
    };
    let (lkp_cols, _) = built_kernel.lookup_info();
    for lc in &lkp_cols {
        if built_kernel.is_column_mutated(lc) {
            return Err(format!(
                "kernel `{name}` cannot `(lookup ...)` column `{lc}` while mutating `{lc}` in the same kernel (use separate source/destination columns)"
            ));
        }
    }
    Ok(built_kernel)
}

fn parse_protocol_val(sexp: &Sexp, proto_name: &str) -> Result<ProtocolValExpr, String> {
    let a = sexp.as_atom()?;
    match a {
        "mixed_slot_epoch" => Ok(ProtocolValExpr::MixedSlotEpoch),
        "active_epoch" => Ok(ProtocolValExpr::ActiveEpoch),
        "stale" => Ok(ProtocolValExpr::StaleSentinel),
        "free_slots" => Ok(ProtocolValExpr::FreeSlots),
        "inflight_slots" => Ok(ProtocolValExpr::InFlightSlots),
        "ready_slots" => Ok(ProtocolValExpr::ReadySlots),
        other => parse_i64_literal_str(other)
            .map(ProtocolValExpr::IntLit)
            .ok_or_else(|| {
                format!("unknown protocol value `{other}` in `{proto_name}`")
            }),
    }
}

fn parse_protocol_pred(sexp: &Sexp, proto_name: &str) -> Result<ProtocolPred, String> {
    match sexp {
        Sexp::Atom(a, _) => match a.as_str() {
            "true" => Ok(ProtocolPred::True),
            "false" => Ok(ProtocolPred::False),
            other => Err(format!(
                "unknown protocol predicate atom `{other}` in `{proto_name}`"
            )),
        },
        Sexp::List(items, sp) => {
            let Some(head) = items.first().and_then(|x| x.as_atom().ok()) else {
                return Err(format!(
                    "expected protocol predicate operator at {}:{} in `{proto_name}`",
                    sp.line, sp.col
                ));
            };
            match head {
                "not" if items.len() == 2 => {
                    Ok(ProtocolPred::Not(Box::new(parse_protocol_pred(&items[1], proto_name)?)))
                }
                "and" if items.len() >= 2 => {
                    let mut ps = Vec::with_capacity(items.len() - 1);
                    for it in &items[1..] {
                        ps.push(parse_protocol_pred(it, proto_name)?);
                    }
                    Ok(ProtocolPred::And(ps))
                }
                "or" if items.len() >= 2 => {
                    let mut ps = Vec::with_capacity(items.len() - 1);
                    for it in &items[1..] {
                        ps.push(parse_protocol_pred(it, proto_name)?);
                    }
                    Ok(ProtocolPred::Or(ps))
                }
                "=>" | "implies" if items.len() == 3 => Ok(ProtocolPred::Implies(
                    Box::new(parse_protocol_pred(&items[1], proto_name)?),
                    Box::new(parse_protocol_pred(&items[2], proto_name)?),
                )),
                "=" | "==" | "!=" | "<" | "<=" | ">" | ">=" if items.len() == 3 => {
                    let op = match head {
                        "=" | "==" => RelOp::Eq,
                        "!=" => RelOp::Ne,
                        "<" => RelOp::Lt,
                        "<=" => RelOp::Le,
                        ">" => RelOp::Gt,
                        ">=" => RelOp::Ge,
                        _ => unreachable!(),
                    };
                    Ok(ProtocolPred::Cmp(
                        op,
                        parse_protocol_val(&items[1], proto_name)?,
                        parse_protocol_val(&items[2], proto_name)?,
                    ))
                }
                other => Err(format!(
                    "unknown or malformed protocol predicate `({other} ...)` in `{proto_name}` at {}:{}",
                    sp.line, sp.col
                )),
            }
        }
    }
}

fn parse_protocol(body: &[Sexp]) -> Result<DeclarativeProtocolSpec, String> {
    if body.is_empty() {
        return Err("`(protocol <Name> ...)` requires a name".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut slots = 2usize;
    let mut max_epoch = 2u8;
    let mut enforce_epoch_guard = true;
    let mut always = Vec::new();
    let mut never = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "slots" => {
                if items.len() != 2 {
                    return Err(format!("`(slots N)` expects 1 argument in `{name}`"));
                }
                slots = parse_usize_atom(&items[1], "protocol slots")?;
                if !(1..=16).contains(&slots) {
                    return Err(format!(
                        "protocol `{name}` slots={slots} out of valid range 1..=16"
                    ));
                }
            }
            "max_epoch" => {
                if items.len() != 2 {
                    return Err(format!("`(max_epoch N)` expects 1 argument in `{name}`"));
                }
                let ep = parse_usize_atom(&items[1], "protocol max_epoch")?;
                if ep > 255 {
                    return Err(format!("protocol `{name}` max_epoch={ep} exceeds u8::MAX"));
                }
                max_epoch = ep as u8;
            }
            "epoch_guard" => {
                if items.len() != 2 {
                    return Err(format!("`(epoch_guard true|false)` expects 1 argument in `{name}`"));
                }
                enforce_epoch_guard = parse_bool_atom(&items[1], "epoch_guard")?;
            }
            "always" => {
                if items.len() != 2 {
                    return Err(format!("`(always <pred>)` expects 1 predicate in `{name}`"));
                }
                always.push(parse_protocol_pred(&items[1], &name)?);
            }
            "never" => {
                if items.len() != 2 {
                    return Err(format!("`(never <pred>)` expects 1 predicate in `{name}`"));
                }
                never.push(parse_protocol_pred(&items[1], &name)?);
            }
            other => {
                return Err(format!(
                    "unknown protocol clause `({other} ...)` in `{name}`"
                ))
            }
        }
    }

    Ok(DeclarativeProtocolSpec {
        name,
        slots,
        max_epoch,
        enforce_epoch_guard,
        always,
        never,
    })
}

fn subst_sexp_template(node: &Sexp, bindings: &[(String, Sexp)], shadowed: &[String]) -> Sexp {
    match node {
        Sexp::Atom(a, sp) => {
            if !shadowed.iter().any(|s| s == a) {
                if let Some((_, rep)) = bindings.iter().find(|(p, _)| p == a) {
                    return rep.clone();
                }
            }
            Sexp::Atom(a.clone(), *sp)
        }
        Sexp::List(items, sp) => {
            if let Some(Sexp::Atom(head, _)) = items.first() {
                if head == "let" && items.len() == 3 {
                    if let Sexp::List(blist, bsp) = &items[1] {
                        let mut local_shadow = shadowed.to_vec();
                        let mut new_blist = Vec::with_capacity(blist.len());
                        for b in blist {
                            if let Sexp::List(pair, psp) = b {
                                if pair.len() == 2 {
                                    let new_rhs =
                                        subst_sexp_template(&pair[1], bindings, &local_shadow);
                                    if let Ok(vn) = pair[0].as_atom() {
                                        local_shadow.push(vn.to_string());
                                    }
                                    new_blist.push(Sexp::List(
                                        vec![pair[0].clone(), new_rhs],
                                        *psp,
                                    ));
                                    continue;
                                }
                            }
                            new_blist.push(subst_sexp_template(b, bindings, &local_shadow));
                        }
                        let new_body = subst_sexp_template(&items[2], bindings, &local_shadow);
                        return Sexp::List(
                            vec![
                                items[0].clone(),
                                Sexp::List(new_blist, *bsp),
                                new_body,
                            ],
                            *sp,
                        );
                    }
                }
            }
            Sexp::List(
                items
                    .iter()
                    .map(|it| subst_sexp_template(it, bindings, shadowed))
                    .collect(),
                *sp,
            )
        }
    }
}

fn parse_pipeline(body: &[Sexp], default_table: Option<&str>) -> Result<PipelineSpec, String> {
    if body.len() < 2 {
        return Err("`(pipeline <name> (table <T>) (steps <k1> ...))` requires a name and steps".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut table = default_table.map(str::to_string);
    let mut steps = Vec::new();
    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "table" => {
                if items.len() != 2 {
                    return Err(clause.err(format!("`(table <T>)` invalid in pipeline `{name}`")));
                }
                table = Some(items[1].as_atom()?.to_string());
            }
            "steps" => {
                if items.len() < 2 {
                    return Err(clause.err(format!("`(steps <k1> ...)` in pipeline `{name}` must list at least 1 kernel")));
                }
                for s in &items[1..] {
                    steps.push(s.as_atom()?.to_string());
                }
            }
            other => {
                return Err(clause.err(format!("unknown clause `({other} ...)` in `(pipeline {name})`")))
            }
        }
    }
    let table = table
        .ok_or_else(|| body[0].err(format!("pipeline `{name}` must bind a `(table <Name>)`")))?;
    if steps.is_empty() {
        return Err(body[0].err(format!("pipeline `{name}` requires a `(steps ...)` clause")));
    }
    Ok(PipelineSpec { name, table, steps })
}

fn parse_spec_from_root_and_context(
    root: &Sexp,
    root_label: &str,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
) -> Result<SpecModule, String> {
    let body = root.expect_tagged_list("spec")?;
    if body.is_empty() {
        return Err(root.err("`(spec <name> ...)` requires a module name"));
    }
    let name = body[0].as_atom()?.to_string();

    let mut spliced = Vec::new();
    collect_spliced_decls(&body[1..], root_label, base_dir, active_stack, &mut spliced)?;

    let mut domains: Vec<ColDomain> = Vec::new();
    let mut domain_consts: Vec<(String, u64)> = Vec::new();
    for (origin, decl) in &spliced {
        let wrap = |err: String| -> String {
            if origin != root_label {
                format!("in included `{origin}`: {err}")
            } else {
                err
            }
        };
        let items = decl.as_list().map_err(&wrap)?;
        let Some(head) = items.first() else {
            continue;
        };
        let tag = head.as_atom().map_err(&wrap)?;
        if tag == "enum" || tag == "bitflags" {
            let dom = parse_domain_decl(tag, &items[1..], head.span()).map_err(&wrap)?;
            if domains.iter().any(|d| d.name() == dom.name()) {
                return Err(wrap(head.err(format!("duplicate domain `{}`", dom.name()))));
            }
            for (cname, cval) in dom.const_entries() {
                if domain_consts.iter().any(|(n, _)| n == &cname) {
                    return Err(wrap(head.err(format!("duplicate domain constant `{cname}`"))));
                }
                domain_consts.push((cname, cval));
            }
            domains.push(dom);
        }
    }

    let mut tables = Vec::new();
    let mut states = Vec::new();
    let mut invariants = Vec::new();
    let mut actions = Vec::new();
    let mut discrete_actions = Vec::new();
    let mut kernels = Vec::new();
    let mut pipelines = Vec::new();
    let mut protocols = Vec::new();
    let mut defs: Vec<(String, PureDef)> = Vec::new();
    let mut templates: Vec<(String, Vec<String>, Vec<Sexp>)> = Vec::new();
    let mut def_seq = 0usize;

    for (origin, decl) in &spliced {
        let wrap = |err: String| -> String {
            if origin != root_label {
                format!("in included `{origin}`: {err}")
            } else {
                err
            }
        };
        let items = decl.as_list().map_err(&wrap)?;
        let Some(head) = items.first() else {
            continue;
        };
        let tag = head.as_atom().map_err(&wrap)?;
        match tag {
            "enum" | "bitflags" => {}
            "table" => tables.push(parse_table(&items[1..], head.span().line, &domains).map_err(&wrap)?),
            "state" => states.push(parse_state_var(&items[1..]).map_err(&wrap)?),
            "invariant" => {
                let default_tbl = tables.first().map(|t| t.name.as_str());
                invariants.push(
                    parse_invariant_with_consts(&items[1..], default_tbl, &domain_consts)
                        .map_err(&wrap)?,
                );
            }
            "action" => {
                if items.len() < 2 {
                    return Err(wrap(head.err("`(action <name> ...)` requires a name")));
                }
                let is_legacy_abstract = items
                    .get(2)
                    .and_then(|c| c.as_list().ok())
                    .and_then(|l| l.first())
                    .map(|first| first.as_list().is_ok())
                    .unwrap_or(false);
                if is_legacy_abstract {
                    let act_name = items[1].as_atom().map_err(&wrap)?.to_string();
                    let ensures_count = items[2..]
                        .iter()
                        .filter(|c| c.expect_tagged_list("ensures").is_ok())
                        .count();
                    actions.push(ActionSummary {
                        name: act_name,
                        ensures_count,
                    });
                } else {
                    let default_tbl = tables.first().map(|t| t.name.as_str());
                    let parsed_act =
                        parse_discrete_action_with_consts(&items[1..], default_tbl, &domain_consts)
                            .map_err(&wrap)?;
                    actions.push(ActionSummary {
                        name: parsed_act.name.clone(),
                        ensures_count: parsed_act.ensures.len(),
                    });
                    discrete_actions.push(parsed_act);
                }
            }
            "def" => {
                defs.push(
                    parse_def(&items[1..], head.span().line, &defs, &domain_consts, &mut def_seq)
                        .map_err(&wrap)?,
                );
            }
            "kernel_template" => {
                if items.len() < 4 {
                    return Err(wrap(head.err(
                        "`(kernel_template <tpl> (<p1> ...) <clauses...>)` requires name, params, and clauses",
                    )));
                }
                let tpl_name = items[1].as_atom().map_err(&wrap)?.to_string();
                if templates.iter().any(|(n, _, _)| n == &tpl_name) {
                    return Err(wrap(items[1].err(format!("duplicate kernel_template `{tpl_name}`"))));
                }
                let plist = items[2].as_list().map_err(&wrap)?;
                let mut params = Vec::with_capacity(plist.len());
                for pn in plist {
                    let p = pn.as_atom().map_err(&wrap)?.to_string();
                    if params.contains(&p) {
                        return Err(wrap(pn.err(format!(
                            "duplicate parameter `{p}` in kernel_template `{tpl_name}`"
                        ))));
                    }
                    params.push(p);
                }
                templates.push((tpl_name, params, items[3..].to_vec()));
            }
            "instantiate_kernel" => {
                if items.len() != 4 {
                    return Err(wrap(head.err(
                        "`(instantiate_kernel <kname> <tpl> (<a1> ...))` expects 3 arguments",
                    )));
                }
                let kname = items[1].as_atom().map_err(&wrap)?;
                let tpl_name = items[2].as_atom().map_err(&wrap)?;
                let (_, tpl_params, tpl_clauses) = templates
                    .iter()
                    .find(|(n, _, _)| n == tpl_name)
                    .ok_or_else(|| wrap(items[2].err(format!("unknown kernel_template `{tpl_name}`"))))?;
                let args = items[3].as_list().map_err(&wrap)?;
                if args.len() != tpl_params.len() {
                    return Err(wrap(items[3].err(format!(
                        "kernel_template `{tpl_name}` expects {} arguments, got {}",
                        tpl_params.len(),
                        args.len()
                    ))));
                }
                let bindings: Vec<(String, Sexp)> = tpl_params
                    .iter()
                    .cloned()
                    .zip(args.iter().cloned())
                    .collect();
                let mut synth_body = Vec::with_capacity(1 + tpl_clauses.len());
                synth_body.push(Sexp::Atom(kname.to_string(), items[1].span()));
                for cl in tpl_clauses {
                    synth_body.push(subst_sexp_template(cl, &bindings, &[]));
                }
                let default_tbl = tables.first().map(|t| t.name.as_str());
                kernels.push(
                    parse_kernel(&synth_body, default_tbl, &defs, &domain_consts, &mut def_seq)
                        .map_err(&wrap)?,
                );
            }
            "kernel" => {
                let default_tbl = tables.first().map(|t| t.name.as_str());
                kernels.push(
                    parse_kernel(&items[1..], default_tbl, &defs, &domain_consts, &mut def_seq)
                        .map_err(&wrap)?,
                );
            }
            "pipeline" => {
                let default_tbl = tables.first().map(|t| t.name.as_str());
                pipelines.push(parse_pipeline(&items[1..], default_tbl).map_err(&wrap)?);
            }
            "protocol" => protocols.push(parse_protocol(&items[1..]).map_err(&wrap)?),
            other => {
                return Err(wrap(head.err(format!(
                    "unknown top-level declaration `({other} ...)` in `(spec {name})`"
                ))))
            }
        }
    }

    for k in &kernels {
        let tbl = tables
            .iter()
            .find(|t| t.name == k.table)
            .ok_or_else(|| format!("kernel `{}` references unknown table `{}`", k.name, k.table))?;
        for col in k.referenced_columns() {
            if tbl.find_column(&col).is_none()
                && tbl.find_param(&col).is_none()
                && col != tbl.key_name
            {
                return Err(format!(
                    "kernel `{}` references unknown column or param `{col}` on table `{}`",
                    k.name, tbl.name
                ));
            }
        }
        for (u_col, _) in &k.updates {
            if tbl.find_column(u_col).is_none() {
                return Err(format!(
                    "update target `{u_col}` in kernel `{}` must be a data column on table `{}`",
                    k.name, tbl.name
                ));
            }
        }
        let (lkp_cols, has_lkp_2d) = k.lookup_info();
        if has_lkp_2d && tbl.grid_2d.is_none() {
            return Err(format!(
                "kernel `{}` uses `(lookup_2d ...)` on table `{}`, which lacks `(grid <w> <h>)`",
                k.name, tbl.name
            ));
        }
        for lc in &lkp_cols {
            let Some(cs) = tbl.find_column(lc) else {
                return Err(format!(
                    "`(lookup {lc} ...)` in kernel `{}` must reference a data column on table `{}`",
                    k.name, tbl.name
                ));
            };
            if !cs.ty.is_hot_kernel_scalar() || cs.ty == ScalarType::Bool {
                return Err(format!(
                    "`(lookup {lc} ...)` in kernel `{}` must reference a numeric hot column",
                    k.name
                ));
            }
        }
        if !k.stencils.is_empty() && tbl.grid_2d.is_none() {
            return Err(format!(
                "kernel `{}` uses `(stencil_2d ...)` on table `{}`, which lacks `(grid <w> <h>)`",
                k.name, tbl.name
            ));
        }
        for st in &k.stencils {
            for (dst, _) in &st.commits {
                let Some(cs) = tbl.find_column(dst) else {
                    return Err(format!(
                        "stencil_2d commit target `{dst}` in kernel `{}` must be a data column on table `{}`",
                        k.name, tbl.name
                    ));
                };
                if !cs.ty.is_hot_kernel_scalar() || cs.ty == ScalarType::Bool {
                    return Err(format!(
                        "stencil_2d commit target `{dst}` in kernel `{}` must be a numeric hot column",
                        k.name
                    ));
                }
            }
            for nb_col in st.neighbor_columns() {
                if tbl.find_column(&nb_col).is_none() {
                    return Err(format!(
                        "stencil_2d `(nb {nb_col})` in kernel `{}` must reference a data column on table `{}`",
                        k.name, tbl.name
                    ));
                }
            }
        }
        for s in &k.scans {
            let cs = tbl.find_column(&s.dst_col).unwrap();
            if !cs.ty.is_hot_kernel_scalar() || cs.ty == ScalarType::Bool {
                return Err(format!(
                    "scan destination `{}` in kernel `{}` must be numeric (`f32`, `i32`, `u32`, `u8`, `u16`, or `i16`; found {:?})",
                    s.dst_col, k.name, cs.ty
                ));
            }
        }
        for c in &k.compacts {
            let cs = tbl.find_column(&c.dst_col).unwrap();
            if !matches!(cs.ty, ScalarType::U32 | ScalarType::I32) {
                return Err(format!(
                    "compact destination `{}` in kernel `{}` must be `u32` or `i32` (found {:?})",
                    c.dst_col, k.name, cs.ty
                ));
            }
        }
    }

    for p in &pipelines {
        if !tables.iter().any(|t| t.name == p.table) {
            return Err(format!(
                "pipeline `{}` references unknown table `{}`",
                p.name, p.table
            ));
        }
        for step_k in &p.steps {
            let Some(k) = kernels.iter().find(|k| &k.name == step_k) else {
                return Err(format!(
                    "pipeline `{}` references unknown kernel `{step_k}`",
                    p.name
                ));
            };
            if k.table != p.table {
                return Err(format!(
                    "pipeline `{}` targets table `{}`, but step kernel `{step_k}` targets table `{}`",
                    p.name, p.table, k.table
                ));
            }
        }
    }

    let module = SpecModule {
        name,
        domains,
        tables,
        states,
        invariants,
        actions,
        discrete_actions,
        kernels,
        pipelines,
        protocols,
    };
    validate_spec_actions(&module)?;
    Ok(module)
}

/// Parses an in-memory `.spec.sexp` source string (without filesystem `(include ...)` resolution).
pub fn parse_spec_sexp(src: &str) -> Result<SpecModule, String> {
    let root = parse_sexp_single(src)?;
    let mut stack = Vec::new();
    parse_spec_from_root_and_context(&root, "<memory>", None, &mut stack)
}

/// Parses a `.spec.sexp` file from disk, resolving relative `(include "<path>")` fragments
/// recursively with canonical-path cycle detection.
pub fn parse_spec_sexp_from_path(path: &Path) -> Result<SpecModule, String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve spec path `{}`: {e}", path.display()))?;
    let src = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let root = parse_sexp_single(&src)?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    parse_spec_from_root_and_context(&root, &label, canon.parent(), &mut stack)
}

fn expand_text_recursive(
    canon_file: &Path,
    cur_label: &str,
    active_stack: &mut Vec<PathBuf>,
) -> Result<String, String> {
    let src = fs::read_to_string(canon_file)
        .map_err(|e| format!("failed to read `{cur_label}`: {e}"))?;
    let forms = scan_include_forms(&src).map_err(|e| format!("in `{cur_label}`: {e}"))?;
    if forms.is_empty() {
        return Ok(src);
    }
    let parent_dir = canon_file.parent().unwrap_or_else(|| Path::new("."));
    let mut out = String::with_capacity(src.len() + 1024);
    let mut cursor = 0usize;
    for (start, end, rel_path, sp) in forms {
        out.push_str(&src[cursor..start]);
        let target = parent_dir.join(&rel_path);
        let target_canon = fs::canonicalize(&target).map_err(|e| {
            format!(
                "in `{cur_label}` at {}:{}: failed to resolve `(include \"{rel_path}\")` (`{}`): {e}",
                sp.line,
                sp.col,
                target.display()
            )
        })?;
        if active_stack.iter().any(|p| p == &target_canon) {
            return Err(format!(
                "in `{cur_label}` at {}:{}: cyclic `(include \"{rel_path}\")` detected ({})",
                sp.line,
                sp.col,
                format_cycle_chain(active_stack, &target_canon)
            ));
        }
        active_stack.push(target_canon.clone());
        let expanded_child = expand_text_recursive(&target_canon, &rel_path, active_stack)?;
        active_stack.pop();
        out.push_str(expanded_child.trim_end());
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    Ok(out)
}

/// Validates `path` (including all `(include ...)` fragments) and returns a single flattened
/// `(spec ...)` S-expression source string preserving original fragment comments and indentation.
pub fn expand_spec_sexp_from_path(path: &Path) -> Result<String, String> {
    let _ = parse_spec_sexp_from_path(path)?;
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve spec path `{}`: {e}", path.display()))?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    expand_text_recursive(&canon, &label, &mut stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_executable_poly_synth_and_filtered_event_specs() {
        let src = r#"
        (spec telemetry
          (table Events (key id u32) (capacity 256)
            (col flags u32 (range 0 255))
            (col status i32 (range 100 599))
            (col latency f32 (range 0.5 250.0)))
          (kernel max_breach (table Events)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (reduce max (where (and (= (& flags 0x03) 3) (>= status 500)) latency))
            (update flags (| flags 0x10))))
        "#;
        let m = parse_spec_sexp(src).expect("parse telemetry spec");
        assert_eq!(m.tables[0].columns[0].int_range, Some((0, 255)));
        assert_eq!(m.kernels[0].reduce.as_ref().unwrap().0, ReduceOp::Max);
    }

    #[test]
    fn resolves_relative_nested_includes_and_detects_include_cycles() {
        let dir = std::env::temp_dir().join(format!("erminea_spec_inc_test_{}", std::process::id()));
        let sub = dir.join("parts");
        let nested = sub.join("nested");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&nested).expect("mkdir nested");

        fs::write(
            sub.join("schema.sexp"),
            r#"
            (table Counters (key id u32) (capacity 16)
              (col val u32 (range 0 100)))
            (state total u32 (init 0) (range 0 100))
            (include "nested/inv_and_act.sexp")
            "#,
        )
        .unwrap();

        fs::write(
            nested.join("inv_and_act.sexp"),
            r#"
            (invariant inv_total_bounded (<= total 100))
            (action bump (params (slot u32))
              (requires (and (< slot capacity) (< total 100)))
              (set_state total (+ total 1))
              (ensures (<= total 100)))
            "#,
        )
        .unwrap();

        let root_p = dir.join("root.spec.sexp");
        fs::write(
            &root_p,
            r#"
            (spec inc_demo
              (include "parts/schema.sexp"))
            "#,
        )
        .unwrap();

        let parsed = parse_spec_sexp_from_path(&root_p).expect("nested relative include must parse");
        assert_eq!(parsed.name, "inc_demo");
        assert_eq!(parsed.tables.len(), 1);
        assert_eq!(parsed.states.len(), 1);
        assert_eq!(parsed.invariants.len(), 1);
        assert_eq!(parsed.discrete_actions.len(), 1);

        let flattened = expand_spec_sexp_from_path(&root_p).expect("expand_spec_sexp_from_path");
        let reparsed = parse_spec_sexp(&flattened).expect("flattened spec parses standalone");
        assert_eq!(reparsed.discrete_actions[0].name, "bump");

        // 1) Self-cycle detection (`self.spec.sexp -> self.spec.sexp`)
        let self_cyc = dir.join("self_cycle.spec.sexp");
        fs::write(&self_cyc, "(spec cyc (include \"self_cycle.spec.sexp\"))").unwrap();
        let err_self = parse_spec_sexp_from_path(&self_cyc).expect_err("self cycle must error");
        assert!(err_self.contains("cyclic `(include"), "unexpected error: {err_self}");

        // 2) Two-hop relative mutual cycle (`a.spec.sexp -> parts/b.sexp -> ../c.sexp -> parts/b.sexp`)
        let cyc_a = dir.join("a.spec.sexp");
        fs::write(&cyc_a, "(spec mutual (include \"parts/b.sexp\"))").unwrap();
        fs::write(sub.join("b.sexp"), "(include \"../c.sexp\")").unwrap();
        fs::write(dir.join("c.sexp"), "(include \"parts/b.sexp\")").unwrap();
        let err_mut = parse_spec_sexp_from_path(&cyc_a).expect_err("mutual cycle must error");
        assert!(
            err_mut.contains("cyclic `(include") && err_mut.contains("b.sexp -> c.sexp -> b.sexp"),
            "unexpected cycle chain: {err_mut}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_scan_and_compact_and_rejects_aliasing_or_invalid_compact_type() {
        let ok_src = r#"
        (spec scan_compact_ok
          (table Nodes (key id u32) (capacity 16)
            (col flags u32 (range 0 3))
            (col w f32 (range 1.0 100.0))
            (col x f32 (range 0.0 1600.0))
            (col vis_rank u32 (range 0 16))
            (col vis_ids u32 (range 0 16)))
          (kernel flow (table Nodes)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (update w (if (= (& flags 1) 1) w 0.0))
            (scan exclusive add x (where (= (& flags 1) 1) w))
            (scan inclusive count vis_rank (= (& flags 1) 1))
            (compact vis_ids (= (& flags 1) 1))))
        "#;
        let m = parse_spec_sexp(ok_src).expect("valid scan + compact spec must parse");
        assert_eq!(m.kernels[0].scans.len(), 2);
        assert_eq!(m.kernels[0].scans[0].mode, ScanMode::Exclusive);
        assert_eq!(m.kernels[0].scans[1].mode, ScanMode::Inclusive);
        assert_eq!(m.kernels[0].compacts.len(), 1);

        // Duplicate destination across update & scan must be rejected
        let dup_src = r#"
        (spec bad_dup
          (table T (key id u32) (capacity 16)
            (col w f32 (range 0.0 10.0)))
          (kernel k (table T)
            (update w (+ w 1.0))
            (scan inclusive add w w)))
        "#;
        assert!(parse_spec_sexp(dup_src).is_err());

        // Non-integer compact destination (`f32`) must be rejected
        let float_compact_src = r#"
        (spec bad_compact_ty
          (table T (key id u32) (capacity 16)
            (col flags u32 (range 0 3))
            (col out_ids f32 (range 0.0 16.0)))
          (kernel k (table T)
            (compact out_ids (= (& flags 1) 1))))
        "#;
        assert!(parse_spec_sexp(float_compact_src).is_err());

        // Phase-B compact reading sibling scan output in the same step must be rejected
        let cyclic_b_src = r#"
        (spec bad_phase_b
          (table T (key id u32) (capacity 16)
            (col w u32 (range 0 10))
            (col pref u32 (range 0 160))
            (col ids u32 (range 0 16)))
          (kernel k (table T)
            (scan inclusive add pref w)
            (compact ids (> pref 5))))
        "#;
        assert!(parse_spec_sexp(cyclic_b_src).is_err());
    }


    #[test]
    fn parses_pure_defs_lookups_and_math_and_rejects_cycles_redefs_or_rw_aliasing() {
        let ok_src = r#"
        (spec dsp_and_lut
          (def (sq u) (* u u))
          (def (rms2 a b) (sqrt (* 0.5 (+ (sq a) (sq b)))))
          (def (db_to_lin db) (exp2 (* db 0.1660964)))
          (def (lin_to_db x) (* (log2 x) 6.0205999))

          (table Frame (key id u32) (capacity 16)
            (grid gw gh)
            (param gw i32 4 (range 1 64))
            (param gh i32 4 (range 1 64))
            (col ring f32 (range -1.0 1.0))
            (col lut2d f32 (range -12.0 12.0))
            (col out_v f32 (range -100.0 100.0)))

          (kernel proc (table Frame)
            (equivalence (max_abs_err 1.0e-4) (forbid_nan_inf true))
            (update out_v
              (let ((u 100.0)
                    (tap (lookup ring (- (to_i32 id) 3) wrap))
                    (gain_db (lookup_2d lut2d (& (to_i32 id) 3) (- (>> (to_i32 id) 2) 1) reflect101))
                    (env (rms2 tap (* tap 0.5))))
                (+ u (* (db_to_lin gain_db) (+ env (* 0.01 (lin_to_db (+ env 1.0))))))))))
        "#;
        let m = parse_spec_sexp(ok_src).expect("valid def + lookup + math spec must parse");
        assert!(format!("{:?}", m.kernels[0].updates[0].1).contains("__def"));
        let refs = m.kernels[0].referenced_columns();
        assert!(refs.contains(&"ring".to_string()));
        assert!(refs.contains(&"lut2d".to_string()));
        assert!(refs.contains(&"out_v".to_string()));

        // 1) Self-recursion or forward/mutual recursion in `(def ...)` must be rejected
        let rec_src = r#"
        (spec bad_rec
          (def (f x) (f x))
          (table T (key id u32) (capacity 8) (col a f32))
          (kernel k (table T) (update a (f a))))
        "#;
        assert!(parse_spec_sexp(rec_src).is_err());

        let mut_rec_src = r#"
        (spec bad_mut_rec
          (def (a x) (b x))
          (def (b x) (a x))
          (table T (key id u32) (capacity 8) (col v f32))
          (kernel k (table T) (update v (a v))))
        "#;
        assert!(parse_spec_sexp(mut_rec_src).is_err());

        // 2) Redefining builtin operators or duplicate params must be rejected
        let redef_builtin = r#"
        (spec bad_builtin
          (def (sqrt x) x)
          (table T (key id u32) (capacity 8) (col v f32))
          (kernel k (table T) (update v (sqrt v))))
        "#;
        assert!(parse_spec_sexp(redef_builtin).is_err());

        let dup_param = r#"
        (spec bad_dup_param
          (def (m x x) x)
          (table T (key id u32) (capacity 8) (col v f32))
          (kernel k (table T) (update v (m v v))))
        "#;
        assert!(parse_spec_sexp(dup_param).is_err());

        // 3) Read-Write Disjointness: mutating a column while reading it via `lookup` / `lookup_2d`
        let rw_alias_1d = r#"
        (spec bad_rw_1d
          (table T (key id u32) (capacity 8) (col ring f32))
          (kernel k (table T)
            (update ring (+ (lookup ring (- (to_i32 id) 1) wrap) 1.0))))
        "#;
        let err_rw = parse_spec_sexp(rw_alias_1d).expect_err("RW alias must fail");
        assert!(err_rw.contains("while mutating"), "unexpected error: {err_rw}");

        let rw_alias_2d = r#"
        (spec bad_rw_2d
          (table T (key id u32) (capacity 16)
            (grid w h)
            (param w i32 4 (range 1 16))
            (param h i32 4 (range 1 16))
            (col img f32))
          (kernel k (table T)
            (stencil_2d
              (axis x) (radius 1 1) (border clamp)
              (acc (s f32 0.0))
              (step (next (s (+ s (nb img)))))
              (commit (update img (+ s (lookup_2d img 0 0 clamp)))))))
        "#;
        assert!(parse_spec_sexp(rw_alias_2d).is_err());

        // 4) `lookup_2d` on a table without `(grid w h)` must be rejected
        let missing_grid = r#"
        (spec bad_no_grid
          (table T (key id u32) (capacity 16) (col tex f32) (col out f32))
          (kernel k (table T)
            (update out (lookup_2d tex 0 0 clamp))))
        "#;
        assert!(parse_spec_sexp(missing_grid).is_err());
    }

    #[test]
    fn parses_domains_narrow_cols_templates_pipelines_and_multi_reduce() {
        let src = r#"
        (spec step_b_features
          (enum Stage Idle Running Done)
          (bitflags Flags Vis Active Selected)
          (table Items (key id u32) (capacity 8)
            (col st u8 (enum Stage))
            (col fl u16 (bitflags Flags))
            (col sample i16)
            (col rgba u32)
            (col val f32 (range 0.0 100.0)))
          (kernel_template scale_tpl (col factor)
            (table Items)
            (update col (* col factor))
            (reduce add col)
            (reduce max col))
          (instantiate_kernel scale_2x scale_tpl (val 2.0))
          (kernel pack_step (table Items)
            (update rgba (pack_u8x4 (unpack_u8 rgba 0) Flags_Vis Stage_Running 255))
            (update st (if (= st Stage_Idle) Stage_Running st))
            (update sample (+ sample 1)))
          (pipeline frame_pipe
            (table Items)
            (steps pack_step scale_2x)))
        "#;
        let m = parse_spec_sexp(src).expect("valid step b spec");
        assert_eq!(m.domains.len(), 2);
        assert_eq!(m.tables[0].columns[0].int_range, Some((0, 2)));
        assert_eq!(m.tables[0].columns[1].int_range, Some((0, 7)));
        assert_eq!(m.tables[0].columns[2].int_range, Some((-32768, 32767)));
        assert_eq!(m.kernels.len(), 2);
        assert_eq!(m.kernels[0].num_reduces(), 2);
        assert_eq!(m.pipelines.len(), 1);
        assert_eq!(m.find_pipeline("frame_pipe").unwrap().steps.len(), 2);
        assert!(m.domains[0].is_valid_value(2));
        assert!(!m.domains[0].is_valid_value(3));
        assert!(m.domains[1].is_valid_value(0b101));
        assert!(!m.domains[1].is_valid_value(0b1000));
        assert_eq!(ScalarType::from(crate::host_proto::HostScalarTy::I16), ScalarType::I16);
        assert_eq!(
            crate::host_proto::HostScalarTy::try_from(ScalarType::U16),
            Ok(crate::host_proto::HostScalarTy::U16)
        );
        assert!(ScalarType::U8.is_hot_kernel_scalar());
        assert!(!ScalarType::U8.is_hot_32bit());

        // Bad lane in `unpack_u8` rejected with span
        let bad_lane = r#"
        (spec bad_lane
          (table T (key id u32) (capacity 4) (col p u32))
          (kernel k (table T) (update p (unpack_u8 p 4))))
        "#;
        let err = parse_spec_sexp(bad_lane).expect_err("lane 4 must fail");
        assert!(err.contains(':'), "expected line:col in error: {err}");
    }
}
