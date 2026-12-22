use crate::action::{ActionSpec, InvariantSpec, StateVarSpec};
use crate::sexp::{Sexp, Span};
use crate::EquivalencePolicy;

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
            Self::U32 => Some((0, u32::MAX as i64)),
            Self::I32 => Some((i32::MIN as i64, i32::MAX as i64)),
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

    /// Type-width signed monoid identity element (narrowing `i16` bounds for `Min`/`Max`).
    pub fn identity_i32_for(self, ty: ScalarType) -> i32 {
        match (self, ty) {
            (Self::Min, ScalarType::I16) => i16::MAX as i32,
            (Self::Max, ScalarType::I16) => i16::MIN as i32,
            _ => self.identity_i32(),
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

    /// Type-width unsigned monoid identity element (narrowing `u8`/`u16` bounds for `Min`).
    pub fn identity_u32_for(self, ty: ScalarType) -> u32 {
        match (self, ty) {
            (Self::Min, ScalarType::U8) => u8::MAX as u32,
            (Self::Min, ScalarType::U16) => u16::MAX as u32,
            _ => self.identity_u32(),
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
pub(super) struct PureDef {
    pub(super) params: Vec<String>,
    pub(super) body: Expr,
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
        if self.passes == 1 {
            for ac in &self.accs {
                commit_bound.push(ac.name.clone());
            }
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

