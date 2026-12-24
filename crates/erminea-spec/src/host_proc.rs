//! Bounded imperative host procedures `(proc ...)` for `(single_owner ...)`:
//! - Direct column reads `col[idx]` and writes `(set_col col idx val)`
//! - Typed read-only `(slice <ty> <len>)` and mutable `(mut_slice <ty> <cap>)` buffer parameters
//!   with `buf[idx]`, `(set_slice buf idx val)`, `(copy_slice dst doff src soff len)`, and `(fill_slice dst doff len val)`
//! - Scalar output pointer parameters `(out <scalar_ty>)` with `(set_out name val)` and definite-assignment verification
//! - Zero-branch unaligned little-endian & network big-endian wire readers/writers
//!   (`read_u{8,16_le,16_be,32_le,32_be,64_le,64_be}`, `write_u{8,16_le,16_be,32_le,32_be,64_le,64_be}`)
//! - Multi-table relational foreign-key reads `FT.field[idx]` and writes `(set_fk FT field idx val)`
//! - Compositional DAG intra-module procedure calls (`(call f ...)` and `let x = { f(...) }`)
//! - `(returns <scalar_ty>|void)`, bounded/inductive `for` loops, and early-return path narrowing.

use crate::ast::RelOp;
use crate::host_proto::{HostCapability, HostFieldTy, HostScalarTy, HostTableDef};
use crate::sexp::{parse_int_literal_i128, Sexp};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HostConstVal {
    Int(i128),
    Float(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostConstDef {
    pub name: String,
    pub ty: HostScalarTy,
    pub val: HostConstVal,
}

pub(crate) fn check_const_int_range(iv: i128, ty: HostScalarTy, cname: &str) -> Result<(), String> {
    let (lo, hi): (i128, i128) = match ty {
        HostScalarTy::U8 => (0, u8::MAX as i128),
        HostScalarTy::U16 => (0, u16::MAX as i128),
        HostScalarTy::I16 => (i16::MIN as i128, i16::MAX as i128),
        HostScalarTy::U32 => (0, u32::MAX as i128),
        HostScalarTy::I32 => (i32::MIN as i128, i32::MAX as i128),
        HostScalarTy::U64 => (0, u64::MAX as i128),
        HostScalarTy::I64 => (i64::MIN as i128, i64::MAX as i128),
        HostScalarTy::F32 | HostScalarTy::F64 => {
            return Err(format!(
                "expected float expression for `{}` const `{cname}`",
                ty.as_str()
            ))
        }
    };
    if iv < lo || iv > hi {
        return Err(format!(
            "const `{cname}` value `{iv}` out of range for `{:?}` ({lo}..={hi})",
            ty
        ));
    }
    Ok(())
}

pub(crate) fn eval_const_int_sexp(s: &Sexp, prior_consts: &[HostConstDef], cname: &str) -> Result<i128, String> {
    if let Ok(atom) = s.as_atom() {
        if let Some(c) = prior_consts.iter().find(|c| c.name == atom) {
            return match c.val {
                HostConstVal::Int(v) => Ok(v),
                HostConstVal::Float(_) => Err(format!(
                    "cannot reference float const `{atom}` inside integer const `{cname}`"
                )),
            };
        }
        if let Some(iv) = parse_int_lit_i128(atom) {
            return Ok(iv);
        }
        return Err(format!("unknown constant or invalid integer literal `{atom}` in const `{cname}`"));
    }
    let list = s.as_list()?;
    if list.is_empty() {
        return Err(format!("empty expression in const `{cname}`"));
    }
    let head = list[0].as_atom()?;
    let args = &list[1..];
    match head {
        "neg" if args.len() == 1 => eval_const_int_sexp(&args[0], prior_consts, cname)?
            .checked_neg()
            .ok_or_else(|| format!("integer overflow in unary `-` of const `{cname}`")),
        "~" | "bit_not" if args.len() == 1 => Ok(!eval_const_int_sexp(&args[0], prior_consts, cname)?),
        "+" | "-" | "*" | "/" | "%" | "&" | "bit_and" | "|" | "bit_or" | "^" | "bit_xor"
        | "<<" | "shl" | ">>" | "shr" | "min" | "max"
            if args.len() == 2 =>
        {
            let a = eval_const_int_sexp(&args[0], prior_consts, cname)?;
            let b = eval_const_int_sexp(&args[1], prior_consts, cname)?;
            match head {
                "+" => a
                    .checked_add(b)
                    .ok_or_else(|| format!("integer overflow in `+` of const `{cname}`")),
                "-" => a
                    .checked_sub(b)
                    .ok_or_else(|| format!("integer overflow in `-` of const `{cname}`")),
                "*" => a
                    .checked_mul(b)
                    .ok_or_else(|| format!("integer overflow in `*` of const `{cname}`")),
                "/" => {
                    if b == 0 {
                        return Err(format!("division by zero in const `{cname}`"));
                    }
                    a.checked_div(b)
                        .ok_or_else(|| format!("integer overflow in `/` of const `{cname}`"))
                }
                "%" => {
                    if b == 0 {
                        return Err(format!("modulo by zero in const `{cname}`"));
                    }
                    a.checked_rem(b)
                        .ok_or_else(|| format!("integer overflow in `%` of const `{cname}`"))
                }
                "&" | "bit_and" => Ok(a & b),
                "|" | "bit_or" => Ok(a | b),
                "^" | "bit_xor" => Ok(a ^ b),
                "<<" | "shl" => {
                    if !(0..64).contains(&b) {
                        return Err(format!("shift count `{b}` out of range in const `{cname}`"));
                    }
                    a.checked_shl(b as u32)
                        .ok_or_else(|| format!("integer overflow in `<<` of const `{cname}`"))
                }
                ">>" | "shr" => {
                    if !(0..64).contains(&b) {
                        return Err(format!("shift count `{b}` out of range in const `{cname}`"));
                    }
                    Ok(a >> (b as u32))
                }
                "min" => Ok(a.min(b)),
                "max" => Ok(a.max(b)),
                _ => unreachable!(),
            }
        }
        other => Err(format!("unsupported operator `{other}` in const `{cname}`")),
    }
}

pub(crate) fn is_reserved_proc_ident(name: &str) -> bool {
    matches!(name, "true" | "false" | "result" | "table_cap") || name.starts_with("__match_val_")
}

pub(crate) fn validate_c_ident(name: &str, ctx: &str) -> Result<(), String> {
    let mut chars = name.bytes();
    let Some(first) = chars.next() else {
        return Err(format!("empty identifier in {ctx}"));
    };
    if !(first.is_ascii_alphabetic() || first == b'_')
        || !chars.all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(format!(
            "invalid C11 identifier `{name}` in {ctx} (expected `[A-Za-z_][A-Za-z0-9_]*`)"
        ));
    }
    if name.starts_with("_ermn_") || name.starts_with("_priv_") {
        return Err(format!(
            "identifier `{name}` in {ctx} uses reserved Erminea prefix `_ermn_`/`_priv_`"
        ));
    }
    if matches!(
        name,
        "auto"
            | "break"
            | "case"
            | "char"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extern"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "register"
            | "restrict"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "struct"
            | "switch"
            | "typedef"
            | "union"
            | "unsigned"
            | "void"
            | "volatile"
            | "while"
            | "_Alignas"
            | "_Alignof"
            | "_Atomic"
            | "_Bool"
            | "_Complex"
            | "_Generic"
            | "_Imaginary"
            | "_Noreturn"
            | "_Static_assert"
            | "_Thread_local"
    ) {
        return Err(format!(
            "identifier `{name}` in {ctx} is a reserved ISO C11 keyword"
        ));
    }
    Ok(())
}

fn check_binding_name(name: &str, scope: &TypeScope<'_>, kind: &str, proc_name: &str) -> Result<(), String> {
    validate_c_ident(name, &format!("{kind} in proc `{proc_name}`"))?;
    if is_reserved_proc_ident(name) {
        return Err(format!(
            "`{kind} {name}` uses reserved identifier `{name}` in `{proc_name}`"
        ));
    }
    if scope.outs.contains_key(name) {
        return Err(format!(
            "`{kind} {name}` shadows `(out ...)` parameter `{name}` in `{proc_name}`"
        ));
    }
    if scope.vars.contains_key(name) {
        return Err(format!(
            "`{kind} {name}` shadows existing variable or parameter `{name}` in `{proc_name}`"
        ));
    }
    if scope.slices.contains_key(name) {
        return Err(format!(
            "`{kind} {name}` shadows slice parameter `{name}` in `{proc_name}`"
        ));
    }
    if scope.find_const(name).is_some() {
        return Err(format!(
            "`{kind} {name}` shadows const `{name}` in `{proc_name}`"
        ));
    }
    Ok(())
}

pub fn parse_host_const(
    list: &[Sexp],
    table: Option<&HostTableDef>,
    prior_consts: &[HostConstDef],
) -> Result<HostConstDef, String> {
    if list.len() != 4 {
        return Err("expected `(const <NAME> <scalar_ty> <val_expr>)`".to_string());
    }
    let name = list[1].as_atom()?.to_string();
    validate_c_ident(&name, "const")?;
    if is_reserved_proc_ident(&name) {
        return Err(format!("const name `{name}` is reserved"));
    }
    if prior_consts.iter().any(|c| c.name == name) {
        return Err(format!("duplicate const `{name}`"));
    }
    if let Some(tbl) = table {
        if tbl.find_field(&name).is_some() {
            return Err(format!("const `{name}` collides with table column `{name}`"));
        }
    }
    let ty = HostScalarTy::parse(list[2].as_atom()?)?;
    let val = if ty == HostScalarTy::F32 {
        let fv = if let Ok(atom) = list[3].as_atom() {
            if let Some(c) = prior_consts.iter().find(|c| c.name == atom) {
                match c.val {
                    HostConstVal::Float(f) => f as f32,
                    HostConstVal::Int(i) => i as f32,
                }
            } else {
                atom.parse::<f32>()
                    .map_err(|e| format!("bad `f32` value `{atom}` in const `{name}`: {e}"))?
            }
        } else {
            let l = list[3].as_list()?;
            if l.len() == 2 && l[0].as_atom()? == "neg" {
                let inner = l[1]
                    .as_atom()?
                    .parse::<f32>()
                    .map_err(|e| format!("bad `f32` value in const `{name}`: {e}"))?;
                -inner
            } else {
                return Err(format!("unsupported `f32` const expression in `{name}`"));
            }
        };
        if !fv.is_finite() {
            return Err(format!("`f32` const `{name}` must be finite"));
        }
        HostConstVal::Float(fv as f64)
    } else if ty == HostScalarTy::F64 {
        let fv = if let Ok(atom) = list[3].as_atom() {
            if let Some(c) = prior_consts.iter().find(|c| c.name == atom) {
                match c.val {
                    HostConstVal::Float(f) => f,
                    HostConstVal::Int(i) => i as f64,
                }
            } else {
                atom.parse::<f64>()
                    .map_err(|e| format!("bad `f64` value `{atom}` in const `{name}`: {e}"))?
            }
        } else {
            let l = list[3].as_list()?;
            if l.len() == 2 && l[0].as_atom()? == "neg" {
                let inner = l[1]
                    .as_atom()?
                    .parse::<f64>()
                    .map_err(|e| format!("bad `f64` value in const `{name}`: {e}"))?;
                -inner
            } else {
                return Err(format!("unsupported `f64` const expression in `{name}`"));
            }
        };
        if !fv.is_finite() {
            return Err(format!("`f64` const `{name}` must be finite"));
        }
        HostConstVal::Float(fv)
    } else {
        let mut iv = eval_const_int_sexp(&list[3], prior_consts, &name)?;
        if matches!(list[3].as_list().ok().and_then(|l| l.first()).and_then(|a| a.as_atom().ok()), Some("~" | "bit_not"))
            && ty.is_unsigned_int()
        {
            let mask: i128 = ((1u128 << ty.bit_width()) - 1) as i128;
            iv &= mask;
        }
        check_const_int_range(iv, ty, &name)?;
        HostConstVal::Int(iv)
    };
    Ok(HostConstDef { name, ty, val })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostForeignFieldDef {
    pub name: String,
    pub ty: HostScalarTy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostForeignTableDef {
    pub name: String,
    pub cap: usize,
    pub fields: Vec<HostForeignFieldDef>,
}

impl HostForeignTableDef {
    pub fn find_field(&self, name: &str) -> Option<&HostForeignFieldDef> {
        self.fields.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcRetTy {
    Void,
    Scalar(ProcValTy),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcParamTy {
    Scalar(ProcValTy),
    OutScalar(ProcValTy),
    Slice {
        elem: HostScalarTy,
        len_param: String,
    },
    MutSlice {
        elem: HostScalarTy,
        len_param: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcParamDef {
    pub name: String,
    pub ty: ProcParamTy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcValTy {
    Bool,
    Scalar(HostScalarTy),
}

impl ProcValTy {
    pub fn parse(s: &str) -> Result<Self, String> {
        if s == "bool" {
            Ok(Self::Bool)
        } else {
            Ok(Self::Scalar(HostScalarTy::parse(s)?))
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Scalar(s) => s.as_str(),
        }
    }

    pub fn c_type(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Scalar(s) => s.c_type(),
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::Scalar(s) if s.is_float())
    }

    pub fn is_signed_int(self) -> bool {
        matches!(self, Self::Scalar(s) if s.is_signed_int())
    }

    pub fn scalar(self) -> Option<HostScalarTy> {
        match self {
            Self::Bool => None,
            Self::Scalar(s) => Some(s),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcLogicOp {
    And,
    Or,
    Implies,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteCodecOp {
    U8,
    U16Le,
    U16Be,
    U32Le,
    U32Be,
    U64Le,
    U64Be,
}

impl ByteCodecOp {
    pub fn parse_reader(s: &str) -> Option<Self> {
        match s {
            "read_u8" => Some(Self::U8),
            "read_u16_le" => Some(Self::U16Le),
            "read_u16_be" => Some(Self::U16Be),
            "read_u32_le" => Some(Self::U32Le),
            "read_u32_be" => Some(Self::U32Be),
            "read_u64_le" => Some(Self::U64Le),
            "read_u64_be" => Some(Self::U64Be),
            _ => None,
        }
    }

    pub fn parse_writer(s: &str) -> Option<Self> {
        match s {
            "write_u8" => Some(Self::U8),
            "write_u16_le" => Some(Self::U16Le),
            "write_u16_be" => Some(Self::U16Be),
            "write_u32_le" => Some(Self::U32Le),
            "write_u32_be" => Some(Self::U32Be),
            "write_u64_le" => Some(Self::U64Le),
            "write_u64_be" => Some(Self::U64Be),
            _ => None,
        }
    }

    pub fn byte_len(self) -> u32 {
        match self {
            Self::U8 => 1,
            Self::U16Le | Self::U16Be => 2,
            Self::U32Le | Self::U32Be => 4,
            Self::U64Le | Self::U64Be => 8,
        }
    }

    pub fn scalar_ty(self) -> HostScalarTy {
        match self {
            Self::U8 => HostScalarTy::U8,
            Self::U16Le | Self::U16Be => HostScalarTy::U16,
            Self::U32Le | Self::U32Be => HostScalarTy::U32,
            Self::U64Le | Self::U64Be => HostScalarTy::U64,
        }
    }

    pub fn is_big_endian(self) -> bool {
        matches!(self, Self::U16Be | Self::U32Be | Self::U64Be)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProcCallArg {
    Expr(ProcExpr),
    OutTarget {
        name: String,
        ty: ProcValTy,
        is_caller_out: bool,
    },
    SliceVar {
        param_name: String,
        len_param: String,
        elem_ty: HostScalarTy,
        is_mut: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProcExpr {
    BoolLit(bool),
    IntLit(i128, HostScalarTy),
    FloatLit(f64, HostScalarTy),
    Var(String, ProcValTy),
    OutRead(String, ProcValTy),
    ColAt {
        col: String,
        idx: Box<ProcExpr>,
        ty: HostScalarTy,
    },
    SliceAt {
        slice_param: String,
        len_param: String,
        elem_ty: HostScalarTy,
        idx: Box<ProcExpr>,
    },
    FkAt {
        fk_table: String,
        fk_cap: usize,
        field: String,
        idx: Box<ProcExpr>,
        ty: HostScalarTy,
    },
    ByteRead {
        slice_param: String,
        len_param: String,
        pos: Box<ProcExpr>,
        op: ByteCodecOp,
        ty: HostScalarTy,
    },
    SliceEqLit {
        slice_param: String,
        len_param: String,
        off: Box<ProcExpr>,
        sub_len: Option<Box<ProcExpr>>,
        pat: Vec<u8>,
        ascii_ci: bool,
    },
    PureProcCall {
        callee: String,
        args: Vec<ProcCallArg>,
        ret_ty: ProcValTy,
    },
    Cast {
        src: Box<ProcExpr>,
        src_ty: HostScalarTy,
        dst_ty: HostScalarTy,
    },
    Neg(Box<ProcExpr>, HostScalarTy),
    Abs(Box<ProcExpr>, HostScalarTy),
    BitNot(Box<ProcExpr>, HostScalarTy),
    Not(Box<ProcExpr>),
    BinOp(ProcBinOp, Box<ProcExpr>, Box<ProcExpr>, HostScalarTy),
    Clamp {
        x: Box<ProcExpr>,
        lo: Box<ProcExpr>,
        hi: Box<ProcExpr>,
        ty: HostScalarTy,
    },
    MinMax {
        is_max: bool,
        lhs: Box<ProcExpr>,
        rhs: Box<ProcExpr>,
        ty: HostScalarTy,
    },
    Cmp(RelOp, Box<ProcExpr>, Box<ProcExpr>, ProcValTy),
    Logic(ProcLogicOp, Box<ProcExpr>, Box<ProcExpr>),
    Select {
        cond: Box<ProcExpr>,
        then_e: Box<ProcExpr>,
        else_e: Box<ProcExpr>,
        ty: ProcValTy,
    },
    Let(Vec<(String, ProcExpr, ProcValTy)>, Box<ProcExpr>, ProcValTy),
    Old(Box<ProcExpr>, ProcValTy),
    SliceUnchanged {
        slice_param: String,
        elem_ty: HostScalarTy,
    },
}

impl ProcExpr {
    pub fn val_ty(&self) -> ProcValTy {
        match self {
            Self::BoolLit(_)
            | Self::Not(_)
            | Self::Cmp(..)
            | Self::Logic(..)
            | Self::SliceEqLit { .. }
            | Self::SliceUnchanged { .. } => ProcValTy::Bool,
            Self::IntLit(_, t)
            | Self::ColAt { ty: t, .. }
            | Self::SliceAt { elem_ty: t, .. }
            | Self::FkAt { ty: t, .. }
            | Self::ByteRead { ty: t, .. }
            | Self::Cast { dst_ty: t, .. }
            | Self::Neg(_, t)
            | Self::Abs(_, t)
            | Self::BitNot(_, t)
            | Self::BinOp(_, _, _, t)
            | Self::Clamp { ty: t, .. }
            | Self::MinMax { ty: t, .. } => ProcValTy::Scalar(*t),
            Self::FloatLit(_, t) => ProcValTy::Scalar(*t),
            Self::Var(_, ty)
            | Self::OutRead(_, ty)
            | Self::PureProcCall { ret_ty: ty, .. }
            | Self::Select { ty, .. }
            | Self::Let(_, _, ty)
            | Self::Old(_, ty) => *ty,
        }
    }

    pub fn expect_scalar(&self) -> Result<HostScalarTy, String> {
        match self.val_ty() {
            ProcValTy::Scalar(t) => Ok(t),
            ProcValTy::Bool => Err("expected scalar value expression, found Bool".to_string()),
        }
    }

    pub fn expect_bool(&self) -> Result<(), String> {
        match self.val_ty() {
            ProcValTy::Bool => Ok(()),
            ProcValTy::Scalar(t) => Err(format!("expected Bool condition, found {:?}", t)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallAssignKind {
    Let { name: String, ty: ProcValTy },
    VarDecl { name: String, ty: ProcValTy },
    SetVar { name: String, ty: ProcValTy },
    SetOut { name: String, ty: ProcValTy },
    ReturnScalar(ProcValTy),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProcStmt {
    Let {
        name: String,
        ty: ProcValTy,
        init: ProcExpr,
    },
    VarDecl {
        name: String,
        ty: ProcValTy,
        init: ProcExpr,
    },
    SetVar {
        name: String,
        ty: ProcValTy,
        val: ProcExpr,
    },
    SetOut {
        name: String,
        ty: ProcValTy,
        val: ProcExpr,
    },
    SetCol {
        col: String,
        ty: HostScalarTy,
        fk_target: Option<(String, usize)>,
        idx: ProcExpr,
        val: ProcExpr,
    },
    SetFk {
        fk_table: String,
        fk_cap: usize,
        field: String,
        ty: HostScalarTy,
        idx: ProcExpr,
        val: ProcExpr,
    },
    SetSlice {
        slice_param: String,
        len_param: String,
        elem_ty: HostScalarTy,
        idx: ProcExpr,
        val: ProcExpr,
    },
    WriteBytes {
        slice_param: String,
        len_param: String,
        pos: ProcExpr,
        op: ByteCodecOp,
        val: ProcExpr,
    },
    CopySlice {
        dst_param: String,
        dst_len_param: String,
        src_param: String,
        src_len_param: String,
        elem_ty: HostScalarTy,
        dst_off: ProcExpr,
        src_off: ProcExpr,
        copy_len: ProcExpr,
    },
    FillSlice {
        dst_param: String,
        dst_len_param: String,
        elem_ty: HostScalarTy,
        dst_off: ProcExpr,
        fill_len: ProcExpr,
        val: ProcExpr,
    },
    Call {
        assign: Option<CallAssignKind>,
        callee: String,
        args: Vec<ProcCallArg>,
    },
    When {
        cond: ProcExpr,
        body: Vec<ProcStmt>,
    },
    IfStmt {
        cond: ProcExpr,
        then_body: Vec<ProcStmt>,
        else_body: Vec<ProcStmt>,
    },
    For {
        ivar: String,
        start: ProcExpr,
        end: ProcExpr,
        max_iters: Option<u32>,
        invariants: Vec<ProcExpr>,
        body: Vec<ProcStmt>,
    },
    Break,
    Continue,
    Return(Option<ProcExpr>),
    Assert(ProcExpr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostLawSliceBuf {
    pub name: String,
    pub elem_ty: HostScalarTy,
    pub cap: u32,
    pub cap_var: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostLawDef {
    pub name: String,
    pub unroll: u32,
    pub params: Vec<ProcParamDef>,
    pub slice_bufs: Vec<HostLawSliceBuf>,
    pub requires: Option<ProcExpr>,
    pub body: Vec<ProcStmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostProcDef {
    pub name: String,
    pub ctx: String,
    pub uses: Vec<HostCapability>,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub fk_reads: Vec<(String, String)>,
    pub fk_writes: Vec<(String, String)>,
    pub params: Vec<ProcParamDef>,
    pub ret_ty: ProcRetTy,
    pub requires: Option<ProcExpr>,
    pub ensures: Option<ProcExpr>,
    pub body: Vec<ProcStmt>,
}

impl HostProcDef {
    pub fn is_pure_readonly(&self) -> bool {
        self.writes.is_empty()
            && self.fk_writes.is_empty()
            && !self.params.iter().any(|p| {
                matches!(
                    p.ty,
                    ProcParamTy::MutSlice { .. } | ProcParamTy::OutScalar(_)
                )
            })
    }

    pub fn is_pure_multi_output(&self) -> bool {
        self.writes.is_empty()
            && self.fk_writes.is_empty()
            && !self
                .params
                .iter()
                .any(|p| matches!(p.ty, ProcParamTy::MutSlice { .. }))
    }

    pub fn loop_profile(&self) -> (bool, bool, bool) {
        fn scan(
            stmts: &[ProcStmt],
            has_for: &mut bool,
            has_early_ret_in_for: &mut bool,
            has_carried_or_scatter: &mut bool,
            in_for: bool,
        ) {
            for s in stmts {
                match s {
                    ProcStmt::For { body, .. } => {
                        *has_for = true;
                        scan(body, has_for, has_early_ret_in_for, has_carried_or_scatter, true);
                    }
                    ProcStmt::When { body, .. } => {
                        scan(body, has_for, has_early_ret_in_for, has_carried_or_scatter, in_for);
                    }
                    ProcStmt::IfStmt {
                        then_body,
                        else_body,
                        ..
                    } => {
                        scan(then_body, has_for, has_early_ret_in_for, has_carried_or_scatter, in_for);
                        scan(else_body, has_for, has_early_ret_in_for, has_carried_or_scatter, in_for);
                    }
                    ProcStmt::Break
                    | ProcStmt::Return(_)
                    | ProcStmt::Call {
                        assign: Some(CallAssignKind::ReturnScalar(_)),
                        ..
                    } => {
                        if in_for {
                            *has_early_ret_in_for = true;
                        }
                    }
                    ProcStmt::SetFk { .. }
                    | ProcStmt::SetVar { .. }
                    | ProcStmt::SetOut { .. }
                    | ProcStmt::CopySlice { .. }
                    | ProcStmt::FillSlice { .. }
                    | ProcStmt::Call { .. }
                        if in_for =>
                    {
                        *has_carried_or_scatter = true;
                    }
                    _ => {}
                }
            }
        }
        let mut has_for = false;
        let mut has_early_ret = false;
        let mut has_carried = false;
        scan(&self.body, &mut has_for, &mut has_early_ret, &mut has_carried, false);
        (has_for, has_early_ret, has_carried)
    }
}

pub fn parse_foreign_table(list: &[Sexp]) -> Result<HostForeignTableDef, String> {
    if list.len() < 4 {
        return Err("expected `(foreign_table <Name> (cap <N>) (field <f> <ty>)+)`".to_string());
    }
    let name = list[1].as_atom()?.to_string();
    validate_c_ident(&name, "foreign_table")?;
    let cap_l = list[2].as_list()?;
    if cap_l.len() != 2 || cap_l[0].as_atom()? != "cap" {
        return Err(format!("expected `(cap <N>)` in foreign_table `{name}`"));
    }
    let cap: usize = cap_l[1]
        .as_atom()?
        .parse()
        .map_err(|e| format!("bad cap in foreign_table `{name}`: {e}"))?;
    if cap == 0 || cap > u32::MAX as usize {
        return Err(format!("foreign_table `{name}` cap must be in 1..={}", u32::MAX));
    }
    let mut fields = Vec::new();
    for f in &list[3..] {
        let fl = f.as_list()?;
        if fl.len() != 3 || fl[0].as_atom()? != "field" {
            return Err(format!("expected `(field <name> <scalar_ty>)` in `{name}`"));
        }
        let fname = fl[1].as_atom()?.to_string();
        validate_c_ident(&fname, &format!("field of foreign_table `{name}`"))?;
        if fields.iter().any(|ef: &HostForeignFieldDef| ef.name == fname) {
            return Err(format!("duplicate field `{fname}` in foreign_table `{name}`"));
        }
        fields.push(HostForeignFieldDef {
            name: fname,
            ty: HostScalarTy::parse(fl[2].as_atom()?)?,
        });
    }
    Ok(HostForeignTableDef { name, cap, fields })
}

#[derive(Clone)]
struct SliceInfo {
    elem_ty: HostScalarTy,
    len_param: String,
    is_mut: bool,
}

#[derive(Clone)]
struct TypeScope<'a> {
    table: &'a HostTableDef,
    foreign_tables: &'a [HostForeignTableDef],
    consts: &'a [HostConstDef],
    prior_procs: &'a [HostProcDef],
    uses: &'a [HostCapability],
    reads: &'a [String],
    writes: &'a [String],
    fk_reads: &'a [(String, String)],
    fk_writes: &'a [(String, String)],
    slices: BTreeMap<String, SliceInfo>,
    outs: BTreeMap<String, ProcValTy>,
    vars: BTreeMap<String, (ProcValTy, bool)>,
    ret_ty: ProcRetTy,
    loop_depth: usize,
    is_law: bool,
    in_ensures: bool,
    in_old: bool,
}

impl<'a> TypeScope<'a> {
    fn has_col_read(&self, col: &str) -> bool {
        self.is_law || self.reads.iter().any(|c| c == col) || self.writes.iter().any(|c| c == col)
    }

    fn has_col_write(&self, col: &str) -> bool {
        self.is_law || self.writes.iter().any(|c| c == col)
    }

    fn has_fk_read(&self, ft: &str, fld: &str) -> bool {
        self.is_law
            || self.fk_reads.iter().any(|(t, f)| t == ft && f == fld)
            || self.fk_writes.iter().any(|(t, f)| t == ft && f == fld)
    }

    fn has_fk_write(&self, ft: &str, fld: &str) -> bool {
        self.is_law || self.fk_writes.iter().any(|(t, f)| t == ft && f == fld)
    }

    fn find_foreign(&self, ft: &str) -> Result<&'a HostForeignTableDef, String> {
        self.foreign_tables
            .iter()
            .find(|t| t.name == ft)
            .ok_or_else(|| format!("unknown foreign_table `{ft}`"))
    }

    fn find_prior_proc(&self, nm: &str) -> Option<&'a HostProcDef> {
        self.prior_procs.iter().find(|p| p.name == nm)
    }

    fn find_const(&self, nm: &str) -> Option<&'a HostConstDef> {
        self.consts.iter().find(|c| c.name == nm)
    }
}

pub fn parse_host_proc(
    list: &[Sexp],
    table: &HostTableDef,
    foreign_tables: &[HostForeignTableDef],
    consts: &[HostConstDef],
    prior_procs: &[HostProcDef],
) -> Result<HostProcDef, String> {
    let name = list.get(1).ok_or("expected proc name")?.as_atom()?.to_string();
    validate_c_ident(&name, "proc")?;
    let mut ctx = None;
    let mut uses = Vec::new();
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut fk_reads = Vec::new();
    let mut fk_writes = Vec::new();
    let mut params = Vec::new();
    let mut ret_ty = None;
    let mut raw_req = None;
    let mut raw_ens = None;
    let mut raw_stmts = Vec::new();

    let mut seen_pnames = Vec::new();
    for cl in &list[2..] {
        let l = cl.as_list()?;
        let head = l.first().ok_or("empty proc clause")?.as_atom()?;
        match head {
            "ctx" => {
                if l.len() != 2 {
                    return Err(format!("`(ctx <name>)` expects 1 argument in proc `{name}`"));
                }
                if ctx.is_some() {
                    return Err(format!("duplicate `(ctx ...)` clause in proc `{name}`"));
                }
                ctx = Some(l[1].as_atom()?.to_string());
            }
            "use" => {
                for s in &l[1..] {
                    let cap = HostCapability::parse(s.as_atom()?)?;
                    if !uses.contains(&cap) {
                        uses.push(cap);
                    }
                }
            }
            "read" => {
                for f in &l[1..] {
                    let fnm = f.as_atom()?.to_string();
                    if reads.contains(&fnm) {
                        return Err(format!("duplicate column `{fnm}` in `(read ...)` of proc `{name}`"));
                    }
                    reads.push(fnm);
                }
            }
            "write" => {
                for f in &l[1..] {
                    let fnm = f.as_atom()?.to_string();
                    if writes.contains(&fnm) {
                        return Err(format!("duplicate column `{fnm}` in `(write ...)` of proc `{name}`"));
                    }
                    writes.push(fnm);
                }
            }
            "fk_read" => {
                for spec_l in &l[1..] {
                    let sl = spec_l.as_list()?;
                    if sl.len() < 2 {
                        return Err(format!(
                            "expected `(<ForeignTable> <fields...>)` in fk_read of `{name}`"
                        ));
                    }
                    let ft_nm = sl[0].as_atom()?.to_string();
                    for fld in &sl[1..] {
                        let pair = (ft_nm.clone(), fld.as_atom()?.to_string());
                        if fk_reads.contains(&pair) {
                            return Err(format!("duplicate foreign field `{}.{}` in `(fk_read ...)` of proc `{name}`", pair.0, pair.1));
                        }
                        fk_reads.push(pair);
                    }
                }
            }
            "fk_write" => {
                for spec_l in &l[1..] {
                    let sl = spec_l.as_list()?;
                    if sl.len() < 2 {
                        return Err(format!(
                            "expected `(<ForeignTable> <fields...>)` in fk_write of `{name}`"
                        ));
                    }
                    let ft_nm = sl[0].as_atom()?.to_string();
                    for fld in &sl[1..] {
                        let pair = (ft_nm.clone(), fld.as_atom()?.to_string());
                        if fk_writes.contains(&pair) {
                            return Err(format!("duplicate foreign field `{}.{}` in `(fk_write ...)` of proc `{name}`", pair.0, pair.1));
                        }
                        fk_writes.push(pair);
                    }
                }
            }
            "params" => {
                for p in &l[1..] {
                    let pl = p.as_list()?;
                    if pl.len() != 2 {
                        return Err(format!("expected `(<param> <ty>)` in `{name}`"));
                    }
                    let pname = pl[0].as_atom()?.to_string();
                    validate_c_ident(&pname, &format!("parameter of proc `{name}`"))?;
                    if is_reserved_proc_ident(&pname) {
                        return Err(format!("parameter `{pname}` in proc `{name}` is reserved"));
                    }
                    if seen_pnames.contains(&pname) {
                        return Err(format!("duplicate parameter `{pname}` in proc `{name}`"));
                    }
                    seen_pnames.push(pname.clone());
                    if table.find_field(&pname).is_some() {
                        return Err(format!(
                            "parameter `{pname}` in proc `{name}` collides with table column `{pname}`"
                        ));
                    }
                    if consts.iter().any(|c| c.name == pname) {
                        return Err(format!(
                            "parameter `{pname}` in proc `{name}` shadows const `{pname}`"
                        ));
                    }
                    let pty = if let Ok(at) = pl[1].as_atom() {
                        ProcParamTy::Scalar(ProcValTy::parse(at)?)
                    } else {
                        let sl = pl[1].as_list()?;
                        let tag = sl.first().ok_or("empty param type")?.as_atom()?;
                        if tag == "out" {
                            if sl.len() != 2 {
                                return Err(format!(
                                    "expected `(out <val_ty>)` for `{pname}` in `{name}`"
                                ));
                            }
                            ProcParamTy::OutScalar(ProcValTy::parse(sl[1].as_atom()?)?)
                        } else if (tag == "slice" || tag == "mut_slice") && sl.len() == 3 {
                            let elem = HostScalarTy::parse(sl[1].as_atom()?)?;
                            let len_param = sl[2].as_atom()?.to_string();
                            if tag == "slice" {
                                ProcParamTy::Slice { elem, len_param }
                            } else {
                                ProcParamTy::MutSlice { elem, len_param }
                            }
                        } else {
                            return Err(format!(
                                "expected `<scalar_ty>`, `(out <scalar_ty>)`, or `(slice|mut_slice <scalar_ty> <len_param>)` for `{pname}` in `{name}`"
                            ));
                        }
                    };
                    params.push(ProcParamDef { name: pname, ty: pty });
                }
            }
            "returns" => {
                if l.len() != 2 {
                    return Err(format!("`(returns <type>)` expects 1 argument in proc `{name}`"));
                }
                if ret_ty.is_some() {
                    return Err(format!("duplicate `(returns ...)` clause in proc `{name}`"));
                }
                let r_atom = l[1].as_atom()?;
                ret_ty = Some(if r_atom == "void" {
                    ProcRetTy::Void
                } else {
                    ProcRetTy::Scalar(ProcValTy::parse(r_atom)?)
                });
            }
            "requires" => {
                if l.len() != 2 {
                    return Err(format!("`(requires <expr>)` expects 1 expression in proc `{name}`"));
                }
                if raw_req.is_some() {
                    return Err(format!("duplicate `(requires ...)` clause in proc `{name}`"));
                }
                raw_req = Some(&l[1]);
            }
            "ensures" => {
                if l.len() != 2 {
                    return Err(format!("`(ensures <expr>)` expects 1 expression in proc `{name}`"));
                }
                if raw_ens.is_some() {
                    return Err(format!("duplicate `(ensures ...)` clause in proc `{name}`"));
                }
                raw_ens = Some(&l[1]);
            }
            "let" | "var" | "set_var" | "set_out" | "set_col" | "set_fk" | "set_slice"
            | "copy_slice" | "fill_slice" | "call" | "when" | "if_stmt" | "cond" | "match"
            | "for" | "break" | "continue" | "return" => {
                raw_stmts.push(l);
            }
            other if ByteCodecOp::parse_writer(other).is_some() => {
                raw_stmts.push(l);
            }
            other => return Err(format!("unknown clause or statement `{other}` in proc `{name}`")),
        }
    }

    if table.name.is_empty() && (!reads.is_empty() || !writes.is_empty()) {
        return Err(format!(
            "stateless proc `{name}` cannot declare `(read ...)` or `(write ...)` without a `(table ...)`"
        ));
    }

    for r in &reads {
        if writes.contains(r) {
            return Err(format!(
                "RestrictAliasingViolation: proc `{name}` lists `{r}` in both `(read ...)` and `(write ...)`"
            ));
        }
    }
    for fk_r in &fk_reads {
        if fk_writes.contains(fk_r) {
            return Err(format!(
                "RestrictAliasingViolation: proc `{name}` lists `{}.{}` in both `(fk_read ...)` and `(fk_write ...)`",
                fk_r.0, fk_r.1
            ));
        }
    }

    let ret_ty =
        ret_ty.ok_or_else(|| format!("proc `{name}` missing `(returns <scalar_ty>|void)`"))?;
    let ctx = ctx.ok_or_else(|| format!("proc `{name}` missing `(ctx <name>)`"))?;

    let mut scope = TypeScope {
        table,
        foreign_tables,
        consts,
        prior_procs,
        uses: &uses,
        reads: &reads,
        writes: &writes,
        fk_reads: &fk_reads,
        fk_writes: &fk_writes,
        slices: BTreeMap::new(),
        outs: BTreeMap::new(),
        vars: BTreeMap::new(),
        ret_ty,
        loop_depth: 0,
        is_law: false,
        in_ensures: false,
        in_old: false,
    };
    if !table.name.is_empty() {
        scope.vars.insert(
            "table_cap".to_string(),
            (ProcValTy::Scalar(HostScalarTy::U32), false),
        );
    }

    for p in &params {
        match &p.ty {
            ProcParamTy::Scalar(s) => {
                scope.vars.insert(p.name.clone(), (*s, false));
            }
            ProcParamTy::OutScalar(s) => {
                scope.outs.insert(p.name.clone(), *s);
            }
            ProcParamTy::Slice { elem, len_param } => {
                scope.slices.insert(
                    p.name.clone(),
                    SliceInfo {
                        elem_ty: *elem,
                        len_param: len_param.clone(),
                        is_mut: false,
                    },
                );
            }
            ProcParamTy::MutSlice { elem, len_param } => {
                scope.slices.insert(
                    p.name.clone(),
                    SliceInfo {
                        elem_ty: *elem,
                        len_param: len_param.clone(),
                        is_mut: true,
                    },
                );
            }
        }
    }
    for (sl_nm, info) in &scope.slices {
        match scope.vars.get(&info.len_param) {
            Some((ProcValTy::Scalar(HostScalarTy::U32), _)) => {}
            _ => {
                return Err(format!(
                    "slice parameter `{sl_nm}` in proc `{name}` requires input length/capacity parameter `{}` of type `u32`",
                    info.len_param
                ))
            }
        }
    }

    let requires = if let Some(rq) = raw_req {
        // `(out ...)` parameters are write-only at entry and cannot appear in `requires`!
        let mut req_scope = scope.clone();
        req_scope.outs.clear();
        let e = parse_proc_expr(rq, &req_scope, None)?;
        e.expect_bool()
            .map_err(|err| format!("in `requires` of proc `{name}`: {err}"))?;
        Some(e)
    } else {
        None
    };

    let ensures = if let Some(en) = raw_ens {
        let mut ens_scope = scope.clone();
        ens_scope.in_ensures = true;
        ens_scope.in_old = false;
        if let ProcRetTy::Scalar(rty) = ret_ty {
            ens_scope
                .vars
                .insert("result".to_string(), (rty, false));
        }
        let e = parse_proc_expr(en, &ens_scope, None)?;
        e.expect_bool()
            .map_err(|err| format!("in `ensures` of proc `{name}`: {err}"))?;
        Some(e)
    } else {
        None
    };

    let mut match_seq = 0usize;
    let body = parse_stmt_block(&raw_stmts, &mut scope, &name, &mut match_seq)?;
    if body.is_empty() {
        return Err(format!("proc `{name}` has empty statement body"));
    }

    Ok(HostProcDef {
        name,
        ctx,
        uses,
        reads,
        writes,
        fk_reads,
        fk_writes,
        params,
        ret_ty,
        requires,
        ensures,
        body,
    })
}

fn body_has_assert(stmts: &[ProcStmt]) -> bool {
    stmts.iter().any(|s| match s {
        ProcStmt::Assert(_) => true,
        ProcStmt::When { body, .. } | ProcStmt::For { body, .. } => body_has_assert(body),
        ProcStmt::IfStmt {
            then_body,
            else_body,
            ..
        } => body_has_assert(then_body) || body_has_assert(else_body),
        _ => false,
    })
}

pub fn parse_host_law(
    list: &[Sexp],
    table: &HostTableDef,
    foreign_tables: &[HostForeignTableDef],
    consts: &[HostConstDef],
    prior_procs: &[HostProcDef],
) -> Result<HostLawDef, String> {
    let name = list.get(1).ok_or("expected law name")?.as_atom()?.to_string();
    validate_c_ident(&name, "law")?;
    let mut unroll: u32 = 8;
    let mut seen_unroll = false;
    let mut params = Vec::new();
    let mut slice_bufs = Vec::new();
    let mut raw_req = None;
    let mut raw_stmts = Vec::new();
    let mut seen_names = Vec::new();

    for cl in &list[2..] {
        let l = cl.as_list()?;
        let head = l.first().ok_or("empty law clause")?.as_atom()?;
        match head {
            "unroll" => {
                if l.len() != 2 {
                    return Err(format!("`(unroll <K>)` expects 1 integer in law `{name}`"));
                }
                if seen_unroll {
                    return Err(format!("duplicate `(unroll ...)` clause in law `{name}`"));
                }
                let k: u32 = l[1]
                    .as_atom()?
                    .parse()
                    .map_err(|e| format!("bad unroll count in law `{name}`: {e}"))?;
                if k == 0 || k > 64 {
                    return Err(format!(
                        "`(unroll {k})` in law `{name}` must be in 1..=64"
                    ));
                }
                unroll = k;
                seen_unroll = true;
            }
            "params" => {
                for p in &l[1..] {
                    let pl = p.as_list()?;
                    if pl.len() != 2 {
                        return Err(format!("expected `(<param> <ty>)` in law `{name}`"));
                    }
                    let pname = pl[0].as_atom()?.to_string();
                    validate_c_ident(&pname, &format!("parameter of law `{name}`"))?;
                    if is_reserved_proc_ident(&pname) {
                        return Err(format!("parameter `{pname}` in law `{name}` is reserved"));
                    }
                    if seen_names.contains(&pname) {
                        return Err(format!("duplicate parameter or buffer `{pname}` in law `{name}`"));
                    }
                    if table.find_field(&pname).is_some() {
                        return Err(format!(
                            "parameter `{pname}` in law `{name}` collides with table column `{pname}`"
                        ));
                    }
                    if consts.iter().any(|c| c.name == pname) {
                        return Err(format!(
                            "parameter `{pname}` in law `{name}` shadows const `{pname}`"
                        ));
                    }
                    seen_names.push(pname.clone());
                    let pty = if let Ok(at) = pl[1].as_atom() {
                        ProcParamTy::Scalar(ProcValTy::parse(at)?)
                    } else {
                        let sl = pl[1].as_list()?;
                        let tag = sl.first().ok_or("empty param type")?.as_atom()?;
                        if (tag == "slice" || tag == "mut_slice") && sl.len() == 3 {
                            let elem = HostScalarTy::parse(sl[1].as_atom()?)?;
                            let len_param = sl[2].as_atom()?.to_string();
                            if tag == "slice" {
                                ProcParamTy::Slice { elem, len_param }
                            } else {
                                ProcParamTy::MutSlice { elem, len_param }
                            }
                        } else {
                            return Err(format!(
                                "law `{name}` parameter `{pname}` supports `<scalar_ty>`, `bool`, `(slice <ty> <len>)`, or `(mut_slice <ty> <len>)` (not `(out ...)`)"
                            ));
                        }
                    };
                    params.push(ProcParamDef { name: pname, ty: pty });
                }
            }
            "slice_buf" => {
                if l.len() != 4 {
                    return Err(format!(
                        "expected `(slice_buf <name> <elem_ty> <cap_expr>)` in law `{name}`"
                    ));
                }
                let bname = l[1].as_atom()?.to_string();
                validate_c_ident(&bname, &format!("slice_buf of law `{name}`"))?;
                if is_reserved_proc_ident(&bname) {
                    return Err(format!("slice_buf `{bname}` in law `{name}` is reserved"));
                }
                if seen_names.contains(&bname) {
                    return Err(format!(
                        "duplicate parameter or slice_buf `{bname}` in law `{name}`"
                    ));
                }
                if table.find_field(&bname).is_some() {
                    return Err(format!(
                        "slice_buf `{bname}` in law `{name}` collides with table column `{bname}`"
                    ));
                }
                if consts.iter().any(|c| c.name == bname) {
                    return Err(format!(
                        "slice_buf `{bname}` in law `{name}` shadows const `{bname}`"
                    ));
                }
                let elem_ty = HostScalarTy::parse(l[2].as_atom()?)?;
                let cap_i = eval_const_int_sexp(&l[3], consts, &format!("{name}.{bname}"))?;
                if !(1..=65536).contains(&cap_i) {
                    return Err(format!(
                        "`slice_buf {bname}` capacity `{cap_i}` in law `{name}` must be in 1..=65536"
                    ));
                }
                seen_names.push(bname.clone());
                let cap_var = format!("__cap_{bname}");
                slice_bufs.push(HostLawSliceBuf {
                    name: bname,
                    elem_ty,
                    cap: cap_i as u32,
                    cap_var,
                });
            }
            "requires" => {
                if l.len() != 2 {
                    return Err(format!("`(requires <expr>)` expects 1 expression in law `{name}`"));
                }
                if raw_req.is_some() {
                    return Err(format!("duplicate `(requires ...)` clause in law `{name}`"));
                }
                raw_req = Some(&l[1]);
            }
            "let" | "var" | "set_var" | "set_col" | "set_fk" | "set_slice" | "copy_slice"
            | "fill_slice" | "call" | "when" | "if_stmt" | "cond" | "match" | "for"
            | "break" | "continue" | "return" | "assert" => {
                raw_stmts.push(l);
            }
            other if ByteCodecOp::parse_writer(other).is_some() => {
                raw_stmts.push(l);
            }
            other => return Err(format!("unknown clause or statement `{other}` in law `{name}`")),
        }
    }

    let empty_uses = [];
    let empty_cols = [];
    let empty_fks = [];
    let mut scope = TypeScope {
        table,
        foreign_tables,
        consts,
        prior_procs,
        uses: &empty_uses,
        reads: &empty_cols,
        writes: &empty_cols,
        fk_reads: &empty_fks,
        fk_writes: &empty_fks,
        slices: BTreeMap::new(),
        outs: BTreeMap::new(),
        vars: BTreeMap::new(),
        ret_ty: ProcRetTy::Void,
        loop_depth: 0,
        is_law: true,
        in_ensures: false,
        in_old: false,
    };
    if !table.name.is_empty() {
        scope.vars.insert(
            "table_cap".to_string(),
            (ProcValTy::Scalar(HostScalarTy::U32), false),
        );
    }
    for p in &params {
        match &p.ty {
            ProcParamTy::Scalar(s) => {
                scope.vars.insert(p.name.clone(), (*s, false));
            }
            ProcParamTy::OutScalar(_) => unreachable!(),
            ProcParamTy::Slice { elem, len_param } => {
                scope.slices.insert(
                    p.name.clone(),
                    SliceInfo {
                        elem_ty: *elem,
                        len_param: len_param.clone(),
                        is_mut: false,
                    },
                );
            }
            ProcParamTy::MutSlice { elem, len_param } => {
                scope.slices.insert(
                    p.name.clone(),
                    SliceInfo {
                        elem_ty: *elem,
                        len_param: len_param.clone(),
                        is_mut: true,
                    },
                );
            }
        }
    }
    for sb in &slice_bufs {
        scope.vars.insert(
            sb.cap_var.clone(),
            (ProcValTy::Scalar(HostScalarTy::U32), false),
        );
        scope.slices.insert(
            sb.name.clone(),
            SliceInfo {
                elem_ty: sb.elem_ty,
                len_param: sb.cap_var.clone(),
                is_mut: true,
            },
        );
    }
    for (sl_nm, info) in &scope.slices {
        match scope.vars.get(&info.len_param) {
            Some((ProcValTy::Scalar(HostScalarTy::U32), _)) => {}
            _ => {
                return Err(format!(
                    "slice parameter `{sl_nm}` in law `{name}` requires input length/capacity parameter `{}` of type `u32`",
                    info.len_param
                ))
            }
        }
    }

    let requires = if let Some(rq) = raw_req {
        let e = parse_proc_expr(rq, &scope, None)?;
        e.expect_bool()
            .map_err(|err| format!("in `requires` of law `{name}`: {err}"))?;
        Some(e)
    } else {
        None
    };

    let mut match_seq = 0usize;
    let body = parse_stmt_block(&raw_stmts, &mut scope, &name, &mut match_seq)?;
    if !body_has_assert(&body) {
        return Err(format!(
            "law `{name}` must contain at least one `(assert <bool_expr>)` statement"
        ));
    }

    Ok(HostLawDef {
        name,
        unroll,
        params,
        slice_bufs,
        requires,
        body,
    })
}

fn validate_proc_call<'a>(
    callee_nm: &str,
    raw_args: &[Sexp],
    scope: &TypeScope<'a>,
    caller_nm: &str,
) -> Result<(&'a HostProcDef, Vec<ProcCallArg>), String> {
    let callee = scope.find_prior_proc(callee_nm).ok_or_else(|| {
        format!(
            "unknown procedure `{callee_nm}` called in `{caller_nm}` (callees must be declared earlier in `single_owner`)"
        )
    })?;

    for cap in &callee.uses {
        if !scope.is_law && !scope.uses.contains(cap) {
            return Err(format!(
                "CapabilityViolation: `{caller_nm}` calls `{callee_nm}` which uses {:?}, missing from `{caller_nm}` `(use ...)`",
                cap
            ));
        }
    }
    for w in &callee.writes {
        if !scope.has_col_write(w) {
            return Err(format!(
                "FrameViolation: `{caller_nm}` calls `{callee_nm}` which writes column `{w}`, missing from `{caller_nm}` `(write ...)`"
            ));
        }
    }
    for r in &callee.reads {
        if !scope.has_col_read(r) {
            return Err(format!(
                "FrameViolation: `{caller_nm}` calls `{callee_nm}` which reads column `{r}`, missing from `{caller_nm}` `(read ...)`/`(write ...)`"
            ));
        }
    }
    for (ft, fld) in &callee.fk_writes {
        if !scope.has_fk_write(ft, fld) {
            return Err(format!(
                "FrameViolation: `{caller_nm}` calls `{callee_nm}` which writes `{ft}.{fld}`, missing from `{caller_nm}` `(fk_write ...)`"
            ));
        }
    }
    for (ft, fld) in &callee.fk_reads {
        if !scope.has_fk_read(ft, fld) {
            return Err(format!(
                "FrameViolation: `{caller_nm}` calls `{callee_nm}` which reads `{ft}.{fld}`, missing from `{caller_nm}` `(fk_read ...)`/`(fk_write ...)`"
            ));
        }
    }

    if raw_args.len() != callee.params.len() {
        return Err(format!(
            "call to `{callee_nm}` in `{caller_nm}` expects {} arguments, got {}",
            callee.params.len(),
            raw_args.len()
        ));
    }

    let mut parsed_args = Vec::with_capacity(raw_args.len());
    let mut passed_slices: Vec<(String, bool)> = Vec::new();
    let mut passed_outs: Vec<String> = Vec::new();

    for (pdef, rarg) in callee.params.iter().zip(raw_args.iter()) {
        match &pdef.ty {
            ProcParamTy::Scalar(pty) => {
                let e = parse_proc_expr(rarg, scope, pty.scalar())?;
                let got = e.val_ty();
                if got != *pty {
                    return Err(format!(
                        "argument `{}` in call to `{callee_nm}`: expected {:?}, got {:?}",
                        pdef.name, pty, got
                    ));
                }
                parsed_args.push(ProcCallArg::Expr(e));
            }
            ProcParamTy::OutScalar(pty) => {
                let t_nm = rarg.as_atom().map_err(|_| {
                    format!(
                        "`(out ...)` argument `{}` in call to `{callee_nm}` must be a mutable `var` or `(out ...)` identifier",
                        pdef.name
                    )
                })?;
                if passed_outs.iter().any(|prev| prev == t_nm) {
                    return Err(format!(
                        "RestrictAliasingViolation: `(out ...)` target `{t_nm}` aliased multiple times in call to `{callee_nm}`"
                    ));
                }
                let (got_ty, is_caller_out) = if let Some(&oty) = scope.outs.get(t_nm) {
                    (oty, true)
                } else if let Some(&(vty, is_mut)) = scope.vars.get(t_nm) {
                    if !is_mut {
                        return Err(format!(
                            "cannot pass immutable binding `{t_nm}` to `(out ...)` parameter `{}` of `{callee_nm}` (declare with `(var ...)`)",
                            pdef.name
                        ));
                    }
                    (vty, false)
                } else {
                    return Err(format!(
                        "unknown target `{t_nm}` passed to `(out ...)` parameter `{}` of `{callee_nm}`",
                        pdef.name
                    ));
                };
                if got_ty != *pty {
                    return Err(format!(
                        "`(out ...)` argument `{t_nm}` type {:?} does not match `{callee_nm}` parameter `{}` ({:?})",
                        got_ty, pdef.name, pty
                    ));
                }
                passed_outs.push(t_nm.to_string());
                parsed_args.push(ProcCallArg::OutTarget {
                    name: t_nm.to_string(),
                    ty: *pty,
                    is_caller_out,
                });
            }
            ProcParamTy::Slice { elem, .. } => {
                let s_nm = rarg.as_atom().map_err(|_| {
                    format!(
                        "slice argument `{}` in call to `{callee_nm}` must be a slice parameter identifier",
                        pdef.name
                    )
                })?;
                let info = scope.slices.get(s_nm).ok_or_else(|| {
                    format!("unknown slice `{s_nm}` passed to `{callee_nm}` in `{caller_nm}`")
                })?;
                if info.elem_ty != *elem {
                    return Err(format!(
                        "slice `{s_nm}` element type {:?} does not match `{callee_nm}` parameter `{}` ({:?})",
                        info.elem_ty, pdef.name, elem
                    ));
                }
                if passed_slices.iter().any(|(prev, prev_mut)| prev == s_nm && *prev_mut) {
                    return Err(format!(
                        "RestrictAliasingViolation: slice `{s_nm}` passed as both mutable and read-only slice to `{callee_nm}`"
                    ));
                }
                passed_slices.push((s_nm.to_string(), false));
                parsed_args.push(ProcCallArg::SliceVar {
                    param_name: s_nm.to_string(),
                    len_param: info.len_param.clone(),
                    elem_ty: info.elem_ty,
                    is_mut: info.is_mut,
                });
            }
            ProcParamTy::MutSlice { elem, .. } => {
                let s_nm = rarg.as_atom().map_err(|_| {
                    format!(
                        "mut_slice argument `{}` in call to `{callee_nm}` must be a `mut_slice` parameter identifier",
                        pdef.name
                    )
                })?;
                let info = scope.slices.get(s_nm).ok_or_else(|| {
                    format!("unknown mut_slice `{s_nm}` passed to `{callee_nm}` in `{caller_nm}`")
                })?;
                if !info.is_mut {
                    return Err(format!(
                        "cannot pass read-only `(slice ...)` `{s_nm}` to `(mut_slice ...)` parameter `{}` of `{callee_nm}`",
                        pdef.name
                    ));
                }
                if info.elem_ty != *elem {
                    return Err(format!(
                        "mut_slice `{s_nm}` element type {:?} does not match `{callee_nm}` parameter `{}` ({:?})",
                        info.elem_ty, pdef.name, elem
                    ));
                }
                if passed_slices.iter().any(|(prev, _)| prev == s_nm) {
                    return Err(format!(
                        "RestrictAliasingViolation: `mut_slice` `{s_nm}` aliased multiple times in call to `{callee_nm}`"
                    ));
                }
                passed_slices.push((s_nm.to_string(), true));
                parsed_args.push(ProcCallArg::SliceVar {
                    param_name: s_nm.to_string(),
                    len_param: info.len_param.clone(),
                    elem_ty: info.elem_ty,
                    is_mut: true,
                });
            }
        }
    }

    Ok((callee, parsed_args))
}

fn try_parse_mutating_call_rhs(
    rhs: &Sexp,
    expected_ty: ProcValTy,
    assign: CallAssignKind,
    scope: &TypeScope<'_>,
    proc_name: &str,
) -> Result<Option<ProcStmt>, String> {
    let Ok(items) = rhs.as_list() else {
        return Ok(None);
    };
    let Some(head_atom) = items.first().and_then(|h| h.as_atom().ok()) else {
        return Ok(None);
    };
    let Some(callee) = scope.find_prior_proc(head_atom) else {
        return Ok(None);
    };
    if callee.is_pure_readonly() {
        return Ok(None);
    }
    let (callee_def, args) = validate_proc_call(head_atom, &items[1..], scope, proc_name)?;
    match callee_def.ret_ty {
        ProcRetTy::Void => Err(format!(
            "cannot bind return value of `void` procedure `{head_atom}` in `{proc_name}` (use `(call {head_atom} ...)`)"
        )),
        ProcRetTy::Scalar(rty) if rty != expected_ty => Err(format!(
            "return type mismatch calling `{head_atom}` in `{proc_name}`: expected {:?}, got {:?}",
            expected_ty, rty
        )),
        ProcRetTy::Scalar(_) => Ok(Some(ProcStmt::Call {
            assign: Some(assign),
            callee: head_atom.to_string(),
            args,
        })),
    }
}

fn parse_stmt_block(
    raw_stmts: &[&[Sexp]],
    scope: &mut TypeScope<'_>,
    proc_name: &str,
    match_seq: &mut usize,
) -> Result<Vec<ProcStmt>, String> {
    let mut out = Vec::with_capacity(raw_stmts.len());
    for l in raw_stmts {
        let head = l[0].as_atom()?;
        if let Some(wop) = ByteCodecOp::parse_writer(head) {
            if l.len() != 4 {
                return Err(format!(
                    "expected `({head} <mut_slice_u8> <pos_expr> <val_expr>)` in `{proc_name}`"
                ));
            }
            let sl_nm = l[1].as_atom()?.to_string();
            let info = scope.slices.get(&sl_nm).ok_or_else(|| {
                format!("unknown slice `{sl_nm}` in `{head}` of `{proc_name}`")
            })?;
            if !info.is_mut || info.elem_ty != HostScalarTy::U8 {
                return Err(format!(
                    "`{head}` requires `(mut_slice u8 <cap>)` target `{sl_nm}` in `{proc_name}`"
                ));
            }
            let len_param = info.len_param.clone();
            let pos = parse_proc_expr(&l[2], scope, Some(HostScalarTy::U32))?;
            if pos.expect_scalar()? != HostScalarTy::U32 {
                return Err(format!("offset in `({head} {sl_nm} ...)` must be `u32`"));
            }
            let vty = wop.scalar_ty();
            let val = parse_proc_expr(&l[3], scope, Some(vty))?;
            if val.expect_scalar()? != vty {
                return Err(format!(
                    "value type mismatch in `({head} {sl_nm} ...)`: expected {:?}",
                    vty
                ));
            }
            out.push(ProcStmt::WriteBytes {
                slice_param: sl_nm,
                len_param,
                pos,
                op: wop,
                val,
            });
            continue;
        }

        match head {
            "let" | "var" => {
                let is_mut = head == "var";
                if l.len() != 4 {
                    return Err(format!("expected `({head} <name> <ty> <expr>)` in `{proc_name}`"));
                }
                let vname = l[1].as_atom()?.to_string();
                check_binding_name(&vname, scope, head, proc_name)?;
                let vty = ProcValTy::parse(l[2].as_atom()?)?;
                let kind = if is_mut {
                    CallAssignKind::VarDecl {
                        name: vname.clone(),
                        ty: vty,
                    }
                } else {
                    CallAssignKind::Let {
                        name: vname.clone(),
                        ty: vty,
                    }
                };
                if let Some(call_st) =
                    try_parse_mutating_call_rhs(&l[3], vty, kind, scope, proc_name)?
                {
                    scope.vars.insert(vname, (vty, is_mut));
                    out.push(call_st);
                    continue;
                }
                let init = parse_proc_expr(&l[3], scope, vty.scalar())?;
                let got = init.val_ty();
                if got != vty {
                    return Err(format!(
                        "type mismatch in `({head} {vname} ...)`: expected {:?}, got {:?}",
                        vty, got
                    ));
                }
                scope.vars.insert(vname.clone(), (vty, is_mut));
                out.push(if is_mut {
                    ProcStmt::VarDecl {
                        name: vname,
                        ty: vty,
                        init,
                    }
                } else {
                    ProcStmt::Let {
                        name: vname,
                        ty: vty,
                        init,
                    }
                });
            }
            "set_var" => {
                if l.len() != 3 {
                    return Err(format!("expected `(set_var <name> <expr>)` in `{proc_name}`"));
                }
                let vname = l[1].as_atom()?.to_string();
                let &(vty, is_mut) = scope.vars.get(&vname).ok_or_else(|| {
                    format!("unknown variable `{vname}` in `set_var` of `{proc_name}`")
                })?;
                if !is_mut {
                    return Err(format!(
                        "cannot `set_var` immutable binding `{vname}` in `{proc_name}` (use `(var ...)`)"
                    ));
                }
                if let Some(call_st) = try_parse_mutating_call_rhs(
                    &l[2],
                    vty,
                    CallAssignKind::SetVar {
                        name: vname.clone(),
                        ty: vty,
                    },
                    scope,
                    proc_name,
                )? {
                    out.push(call_st);
                    continue;
                }
                let val = parse_proc_expr(&l[2], scope, vty.scalar())?;
                let got = val.val_ty();
                if got != vty {
                    return Err(format!(
                        "type mismatch in `(set_var {vname} ...)`: expected {:?}, got {:?}",
                        vty, got
                    ));
                }
                out.push(ProcStmt::SetVar {
                    name: vname,
                    ty: vty,
                    val,
                });
            }
            "set_out" => {
                if l.len() != 3 {
                    return Err(format!(
                        "expected `(set_out <out_param> <expr>)` in `{proc_name}`"
                    ));
                }
                let oname = l[1].as_atom()?.to_string();
                let &oty = scope.outs.get(&oname).ok_or_else(|| {
                    format!(
                        "unknown `(out ...)` parameter `{oname}` in `set_out` of `{proc_name}`"
                    )
                })?;
                if let Some(call_st) = try_parse_mutating_call_rhs(
                    &l[2],
                    oty,
                    CallAssignKind::SetOut {
                        name: oname.clone(),
                        ty: oty,
                    },
                    scope,
                    proc_name,
                )? {
                    out.push(call_st);
                    continue;
                }
                let val = parse_proc_expr(&l[2], scope, oty.scalar())?;
                let got = val.val_ty();
                if got != oty {
                    return Err(format!(
                        "type mismatch in `(set_out {oname} ...)`: expected {:?}, got {:?}",
                        oty, got
                    ));
                }
                out.push(ProcStmt::SetOut {
                    name: oname,
                    ty: oty,
                    val,
                });
            }
            "set_col" => {
                if l.len() != 4 {
                    return Err(format!(
                        "expected `(set_col <col> <idx_expr> <val_expr>)` in `{proc_name}`"
                    ));
                }
                let cname = l[1].as_atom()?.to_string();
                if !scope.has_col_write(&cname) {
                    return Err(format!(
                        "FrameViolation: proc `{proc_name}` writes column `{cname}` without declaring it in `(write ...)`"
                    ));
                }
                let fd = scope
                    .table
                    .find_field(&cname)
                    .ok_or_else(|| format!("unknown column `{cname}`"))?;
                let HostFieldTy::Scalar(cty) = fd.ty else {
                    return Err(format!("column `{cname}` in `set_col` must be scalar"));
                };
                let fk_target = if let Some(ft_nm) = &fd.fk_target {
                    let ft = scope.find_foreign(ft_nm)?;
                    Some((ft.name.clone(), ft.cap))
                } else {
                    None
                };
                let idx = parse_proc_expr(&l[2], scope, Some(HostScalarTy::U32))?;
                if idx.expect_scalar()? != HostScalarTy::U32 {
                    return Err(format!("index in `(set_col {cname} ...)` must be `u32`"));
                }
                let val = parse_proc_expr(&l[3], scope, Some(cty))?;
                if val.expect_scalar()? != cty {
                    return Err(format!(
                        "value type mismatch in `(set_col {cname} ...)`: expected {:?}",
                        cty
                    ));
                }
                out.push(ProcStmt::SetCol {
                    col: cname,
                    ty: cty,
                    fk_target,
                    idx,
                    val,
                });
            }
            "set_fk" => {
                if l.len() != 5 {
                    return Err(format!(
                        "expected `(set_fk <ForeignTable> <field> <idx_expr> <val_expr>)` in `{proc_name}`"
                    ));
                }
                let ft_nm = l[1].as_atom()?.to_string();
                let fld_nm = l[2].as_atom()?.to_string();
                if !scope.has_fk_write(&ft_nm, &fld_nm) {
                    return Err(format!(
                        "FrameViolation: proc `{proc_name}` writes `{ft_nm}.{fld_nm}` without declaring it in `(fk_write ...)`"
                    ));
                }
                let ft = scope.find_foreign(&ft_nm)?;
                let ff = ft.find_field(&fld_nm).ok_or_else(|| {
                    format!("unknown field `{fld_nm}` on foreign_table `{ft_nm}`")
                })?;
                let idx = parse_proc_expr(&l[3], scope, Some(HostScalarTy::U32))?;
                if idx.expect_scalar()? != HostScalarTy::U32 {
                    return Err(format!("index in `(set_fk {ft_nm} {fld_nm} ...)` must be `u32`"));
                }
                let val = parse_proc_expr(&l[4], scope, Some(ff.ty))?;
                if val.expect_scalar()? != ff.ty {
                    return Err(format!(
                        "value type mismatch in `(set_fk {ft_nm} {fld_nm} ...)`: expected {:?}",
                        ff.ty
                    ));
                }
                out.push(ProcStmt::SetFk {
                    fk_table: ft_nm,
                    fk_cap: ft.cap,
                    field: fld_nm,
                    ty: ff.ty,
                    idx,
                    val,
                });
            }
            "set_slice" => {
                if l.len() != 4 {
                    return Err(format!(
                        "expected `(set_slice <mut_slice> <idx_expr> <val_expr>)` in `{proc_name}`"
                    ));
                }
                let sl_nm = l[1].as_atom()?.to_string();
                let info = scope.slices.get(&sl_nm).ok_or_else(|| {
                    format!("unknown slice `{sl_nm}` in `set_slice` of `{proc_name}`")
                })?;
                if !info.is_mut {
                    return Err(format!(
                        "cannot `set_slice` read-only `(slice ...)` `{sl_nm}` in `{proc_name}` (use `(mut_slice ...)`)"
                    ));
                }
                let elem_ty = info.elem_ty;
                let len_param = info.len_param.clone();
                let idx = parse_proc_expr(&l[2], scope, Some(HostScalarTy::U32))?;
                if idx.expect_scalar()? != HostScalarTy::U32 {
                    return Err(format!("index in `(set_slice {sl_nm} ...)` must be `u32`"));
                }
                let val = parse_proc_expr(&l[3], scope, Some(elem_ty))?;
                if val.expect_scalar()? != elem_ty {
                    return Err(format!(
                        "value type mismatch in `(set_slice {sl_nm} ...)`: expected {:?}",
                        elem_ty
                    ));
                }
                out.push(ProcStmt::SetSlice {
                    slice_param: sl_nm,
                    len_param,
                    elem_ty,
                    idx,
                    val,
                });
            }
            "copy_slice" => {
                if l.len() != 6 {
                    return Err(format!(
                        "expected `(copy_slice <dst_mut_slice> <dst_off> <src_slice> <src_off> <len>)` in `{proc_name}`"
                    ));
                }
                let dst_nm = l[1].as_atom()?.to_string();
                let src_nm = l[3].as_atom()?.to_string();
                if dst_nm == src_nm {
                    return Err(format!(
                        "RestrictAliasingViolation: `copy_slice` in `{proc_name}` requires distinct dst and src slices (`{dst_nm}`)"
                    ));
                }
                let dst_info = scope.slices.get(&dst_nm).ok_or_else(|| {
                    format!("unknown dst slice `{dst_nm}` in `copy_slice` of `{proc_name}`")
                })?;
                if !dst_info.is_mut {
                    return Err(format!(
                        "`copy_slice` destination `{dst_nm}` in `{proc_name}` must be `(mut_slice ...)`"
                    ));
                }
                let src_info = scope.slices.get(&src_nm).ok_or_else(|| {
                    format!("unknown src slice `{src_nm}` in `copy_slice` of `{proc_name}`")
                })?;
                if dst_info.elem_ty != src_info.elem_ty {
                    return Err(format!(
                        "`copy_slice` element type mismatch in `{proc_name}`: {:?} vs {:?}",
                        dst_info.elem_ty, src_info.elem_ty
                    ));
                }
                let elem_ty = dst_info.elem_ty;
                let dst_len_param = dst_info.len_param.clone();
                let src_len_param = src_info.len_param.clone();
                let dst_off = parse_proc_expr(&l[2], scope, Some(HostScalarTy::U32))?;
                let src_off = parse_proc_expr(&l[4], scope, Some(HostScalarTy::U32))?;
                let copy_len = parse_proc_expr(&l[5], scope, Some(HostScalarTy::U32))?;
                if dst_off.expect_scalar()? != HostScalarTy::U32
                    || src_off.expect_scalar()? != HostScalarTy::U32
                    || copy_len.expect_scalar()? != HostScalarTy::U32
                {
                    return Err(format!(
                        "`dst_off`, `src_off`, and `len` in `copy_slice` of `{proc_name}` must be `u32`"
                    ));
                }
                out.push(ProcStmt::CopySlice {
                    dst_param: dst_nm,
                    dst_len_param,
                    src_param: src_nm,
                    src_len_param,
                    elem_ty,
                    dst_off,
                    src_off,
                    copy_len,
                });
            }
            "fill_slice" => {
                if l.len() != 5 {
                    return Err(format!(
                        "expected `(fill_slice <dst_mut_slice> <dst_off> <len> <val>)` in `{proc_name}`"
                    ));
                }
                let dst_nm = l[1].as_atom()?.to_string();
                let dst_info = scope.slices.get(&dst_nm).ok_or_else(|| {
                    format!("unknown dst slice `{dst_nm}` in `fill_slice` of `{proc_name}`")
                })?;
                if !dst_info.is_mut {
                    return Err(format!(
                        "`fill_slice` target `{dst_nm}` in `{proc_name}` must be `(mut_slice ...)`"
                    ));
                }
                let elem_ty = dst_info.elem_ty;
                let dst_len_param = dst_info.len_param.clone();
                let dst_off = parse_proc_expr(&l[2], scope, Some(HostScalarTy::U32))?;
                let fill_len = parse_proc_expr(&l[3], scope, Some(HostScalarTy::U32))?;
                if dst_off.expect_scalar()? != HostScalarTy::U32
                    || fill_len.expect_scalar()? != HostScalarTy::U32
                {
                    return Err(format!(
                        "`dst_off` and `len` in `fill_slice` of `{proc_name}` must be `u32`"
                    ));
                }
                let val = parse_proc_expr(&l[4], scope, Some(elem_ty))?;
                if val.expect_scalar()? != elem_ty {
                    return Err(format!(
                        "fill value type mismatch in `fill_slice` of `{proc_name}`: expected {:?}",
                        elem_ty
                    ));
                }
                out.push(ProcStmt::FillSlice {
                    dst_param: dst_nm,
                    dst_len_param,
                    elem_ty,
                    dst_off,
                    fill_len,
                    val,
                });
            }
            "call" => {
                if l.len() < 2 {
                    return Err(format!(
                        "expected `(call <callee_proc> <args...>)` in `{proc_name}`"
                    ));
                }
                let callee_nm = l[1].as_atom()?;
                let (_callee, args) = validate_proc_call(callee_nm, &l[2..], scope, proc_name)?;
                out.push(ProcStmt::Call {
                    assign: None,
                    callee: callee_nm.to_string(),
                    args,
                });
            }
            "when" => {
                if l.len() < 3 {
                    return Err(format!("expected `(when <cond> <stmts...>)` in `{proc_name}`"));
                }
                let cond = parse_proc_expr(&l[1], scope, None)?;
                cond.expect_bool()?;
                let mut sub_raw = Vec::with_capacity(l.len() - 2);
                for s in &l[2..] {
                    sub_raw.push(s.as_list()?);
                }
                let mut inner_scope = scope.clone();
                let body = parse_stmt_block(&sub_raw, &mut inner_scope, proc_name, match_seq)?;
                out.push(ProcStmt::When { cond, body });
            }
            "if_stmt" => {
                if l.len() != 4 {
                    return Err(format!(
                        "expected `(if_stmt <cond> (then <stmts...>) (else <stmts...>))` in `{proc_name}`"
                    ));
                }
                let cond = parse_proc_expr(&l[1], scope, None)?;
                cond.expect_bool()?;
                let tl = l[2].expect_tagged_list("then")?;
                let el = l[3].expect_tagged_list("else")?;
                let mut t_raw = Vec::new();
                for s in tl {
                    t_raw.push(s.as_list()?);
                }
                let mut e_raw = Vec::new();
                for s in el {
                    e_raw.push(s.as_list()?);
                }
                let mut t_scope = scope.clone();
                let mut e_scope = scope.clone();
                let then_body = parse_stmt_block(&t_raw, &mut t_scope, proc_name, match_seq)?;
                let else_body = parse_stmt_block(&e_raw, &mut e_scope, proc_name, match_seq)?;
                out.push(ProcStmt::IfStmt {
                    cond,
                    then_body,
                    else_body,
                });
            }
            "cond" | "match" => {
                let is_match = head == "match";
                if l.len() < if is_match { 3 } else { 2 } {
                    return Err(l[0].err(if is_match {
                        format!("expected `(match <expr> (<pat> <stmts...>)+ [(else <stmts...>)])` in `{proc_name}`")
                    } else {
                        format!("expected `(cond (<test> <stmts...>)+ [(else <stmts...>)])` in `{proc_name}`")
                    }));
                }
                let scrut_opt = if is_match {
                    let scrutinee = parse_proc_expr(&l[1], scope, None)?;
                    let scrut_ty = scrutinee.expect_scalar().map_err(|e| l[1].err(e))?;
                    if scrut_ty.is_float() {
                        return Err(l[1].err(format!(
                            "`match` scrutinee in `{proc_name}` must be an integer scalar, got `{}`",
                            scrut_ty.as_str()
                        )));
                    }
                    let scrut_ref = match &scrutinee {
                        ProcExpr::Var(_, _) | ProcExpr::IntLit(_, _) => scrutinee,
                        _ => {
                            let tmp_name = format!("__match_val_{}", *match_seq);
                            *match_seq += 1;
                            out.push(ProcStmt::Let {
                                name: tmp_name.clone(),
                                ty: ProcValTy::Scalar(scrut_ty),
                                init: scrutinee,
                            });
                            ProcExpr::Var(tmp_name, ProcValTy::Scalar(scrut_ty))
                        }
                    };
                    Some((scrut_ref, scrut_ty))
                } else {
                    None
                };
                let clauses = if is_match { &l[2..] } else { &l[1..] };
                let mut seen_pats: Vec<i128> = Vec::new();
                let mut branches = Vec::new();
                let mut else_acc: Option<Vec<ProcStmt>> = None;
                for (idx, item) in clauses.iter().enumerate() {
                    let clause = item.as_list()?;
                    if clause.len() < 2 {
                        return Err(item.err(format!(
                            "each `{head}` branch in `{proc_name}` expects `(<arm|else> <stmts...>)`"
                        )));
                    }
                    let mut b_raw = Vec::with_capacity(clause.len() - 1);
                    for s in &clause[1..] {
                        b_raw.push(s.as_list()?);
                    }
                    let mut b_scope = scope.clone();
                    if clause[0].as_atom().ok() == Some("else") {
                        if idx + 1 != clauses.len() {
                            return Err(clause[0].err(format!(
                                "`else` must be the last branch in `{head}` of `{proc_name}`"
                            )));
                        }
                        if branches.is_empty() {
                            return Err(clause[0].err(format!(
                                "`{head}` in `{proc_name}` requires at least one branch before `else`"
                            )));
                        }
                        else_acc = Some(parse_stmt_block(&b_raw, &mut b_scope, proc_name, match_seq)?);
                        continue;
                    }
                    let cond = if let Some((ref scrut_ref, scrut_ty)) = scrut_opt {
                        let pat_atom = clause[0].as_atom().map_err(|e| clause[0].err(e))?;
                        let pat_val = if let Some(cdef) = scope.find_const(pat_atom) {
                            match cdef.val {
                                HostConstVal::Int(iv) => iv,
                                HostConstVal::Float(_) => {
                                    return Err(clause[0].err(format!(
                                        "`match` pattern `{pat_atom}` in `{proc_name}` must be an integer constant"
                                    )))
                                }
                            }
                        } else if let Some(iv) = parse_int_lit_i128(pat_atom) {
                            iv
                        } else {
                            return Err(clause[0].err(format!(
                                "invalid `match` pattern `{pat_atom}` in `{proc_name}` (expected integer literal or declared const/enum)"
                            )));
                        };
                        check_const_int_range(pat_val, scrut_ty, pat_atom)
                            .map_err(|e| clause[0].err(e))?;
                        if seen_pats.contains(&pat_val) {
                            return Err(clause[0].err(format!(
                                "duplicate `match` pattern `{pat_atom}` (value {pat_val}) in `{proc_name}`"
                            )));
                        }
                        seen_pats.push(pat_val);
                        ProcExpr::Cmp(
                            RelOp::Eq,
                            Box::new(scrut_ref.clone()),
                            Box::new(ProcExpr::IntLit(pat_val, scrut_ty)),
                            ProcValTy::Scalar(scrut_ty),
                        )
                    } else {
                        let c = parse_proc_expr(&clause[0], scope, None)?;
                        c.expect_bool()?;
                        c
                    };
                    let body = parse_stmt_block(&b_raw, &mut b_scope, proc_name, match_seq)?;
                    branches.push((cond, body));
                }
                let mut acc = else_acc;
                for (cond, body) in branches.into_iter().rev() {
                    acc = Some(match acc {
                        None => vec![ProcStmt::When { cond, body }],
                        Some(else_body) => vec![ProcStmt::IfStmt {
                            cond,
                            then_body: body,
                            else_body,
                        }],
                    });
                }
                out.push(acc.unwrap().into_iter().next().unwrap());
            }
            "for" => {
                if l.len() < 5 {
                    return Err(format!(
                        "expected `(for <ivar> <start> <end> <clauses/stmts...>)` in `{proc_name}`"
                    ));
                }
                let ivar = l[1].as_atom()?.to_string();
                check_binding_name(&ivar, scope, "for", proc_name)?;
                let start = parse_proc_expr(&l[2], scope, Some(HostScalarTy::U32))?;
                let end = parse_proc_expr(&l[3], scope, Some(HostScalarTy::U32))?;
                if start.expect_scalar()? != HostScalarTy::U32
                    || end.expect_scalar()? != HostScalarTy::U32
                {
                    return Err(format!("`for` bounds in `{proc_name}` must be `u32`"));
                }
                let mut loop_scope = scope.clone();
                loop_scope.loop_depth += 1;
                loop_scope
                    .vars
                    .insert(ivar.clone(), (ProcValTy::Scalar(HostScalarTy::U32), false));

                let mut max_iters = None;
                let mut invariants = Vec::new();
                let mut body_raw = Vec::new();
                for item in &l[4..] {
                    let il = item.as_list()?;
                    match il.first().ok_or("empty form in for")?.as_atom()? {
                        "max_iters" => {
                            if il.len() != 2 {
                                return Err(format!("`(max_iters K)` expects 1 integer in proc `{proc_name}`"));
                            }
                            if max_iters.is_some() {
                                return Err(format!("duplicate `(max_iters ...)` in for loop of proc `{proc_name}`"));
                            }
                            let k: u32 = il[1]
                                .as_atom()?
                                .parse()
                                .map_err(|e| format!("bad max_iters: {e}"))?;
                            max_iters = Some(k);
                        }
                        "invariant" => {
                            if il.len() != 2 {
                                return Err(format!("`(invariant <expr>)` expects 1 expression in proc `{proc_name}`"));
                            }
                            let inv = parse_proc_expr(&il[1], &loop_scope, None)?;
                            inv.expect_bool()?;
                            invariants.push(inv);
                        }
                        _ => body_raw.push(il),
                    }
                }
                let body = parse_stmt_block(&body_raw, &mut loop_scope, proc_name, match_seq)?;
                out.push(ProcStmt::For {
                    ivar,
                    start,
                    end,
                    max_iters,
                    invariants,
                    body,
                });
            }
            "break" => {
                if l.len() != 1 {
                    return Err(format!("`(break)` takes no arguments in `{proc_name}`"));
                }
                if scope.loop_depth == 0 {
                    return Err(format!(
                        "`(break)` cannot be used outside of a `(for ...)` loop in `{proc_name}`"
                    ));
                }
                out.push(ProcStmt::Break);
            }
            "continue" => {
                if l.len() != 1 {
                    return Err(format!("`(continue)` takes no arguments in `{proc_name}`"));
                }
                if scope.loop_depth == 0 {
                    return Err(format!(
                        "`(continue)` cannot be used outside of a `(for ...)` loop in `{proc_name}`"
                    ));
                }
                out.push(ProcStmt::Continue);
            }
            "assert" => {
                if !scope.is_law {
                    return Err(format!(
                        "`(assert ...)` is only valid inside `(law ...)` blocks, not `{proc_name}`"
                    ));
                }
                if l.len() != 2 {
                    return Err(format!(
                        "expected `(assert <bool_expr>)` in law `{proc_name}`"
                    ));
                }
                let cond = parse_proc_expr(&l[1], scope, None)?;
                cond.expect_bool()
                    .map_err(|err| format!("in `(assert ...)` of law `{proc_name}`: {err}"))?;
                out.push(ProcStmt::Assert(cond));
            }
            "return" => match scope.ret_ty {
                ProcRetTy::Void => {
                    if l.len() != 1 {
                        return Err(format!(
                            "`void` proc `{proc_name}` expects `(return)` with no value"
                        ));
                    }
                    out.push(ProcStmt::Return(None));
                }
                ProcRetTy::Scalar(rty) => {
                    if l.len() != 2 {
                        return Err(format!("expected `(return <expr>)` in `{proc_name}`"));
                    }
                    if let Some(call_st) = try_parse_mutating_call_rhs(
                        &l[1],
                        rty,
                        CallAssignKind::ReturnScalar(rty),
                        scope,
                        proc_name,
                    )? {
                        out.push(call_st);
                        continue;
                    }
                    let e = parse_proc_expr(&l[1], scope, rty.scalar())?;
                    let got = e.val_ty();
                    if got != rty {
                        return Err(format!(
                            "return type mismatch in `{proc_name}`: expected {:?}, got {:?}",
                            rty, got
                        ));
                    }
                    out.push(ProcStmt::Return(Some(e)));
                }
            },
            other => return Err(format!("unknown statement `{other}` in `{proc_name}`")),
        }
    }
    Ok(out)
}

fn parse_proc_expr(
    s: &Sexp,
    scope: &TypeScope<'_>,
    hint: Option<HostScalarTy>,
) -> Result<ProcExpr, String> {
    if let Ok(atom) = s.as_atom() {
        if atom == "true" {
            return Ok(ProcExpr::BoolLit(true));
        }
        if atom == "false" {
            return Ok(ProcExpr::BoolLit(false));
        }
        if atom == "table_cap" && scope.table.name.is_empty() {
            return Err(s.err("stateless proc cannot reference `table_cap` without a `(table ...)`"));
        }
        if let Some(&(vty, _)) = scope.vars.get(atom) {
            return Ok(ProcExpr::Var(atom.to_string(), vty));
        }
        if let Some(&oty) = scope.outs.get(atom) {
            return Ok(ProcExpr::OutRead(atom.to_string(), oty));
        }
        if let Some(cdef) = scope.find_const(atom) {
            return Ok(match cdef.val {
                HostConstVal::Int(iv) => ProcExpr::IntLit(iv, cdef.ty),
                HostConstVal::Float(fv) => ProcExpr::FloatLit(fv, cdef.ty),
            });
        }
        if parse_int_lit_i128(atom).is_none() && crate::ast::looks_like_numeric_float(atom) {
            if hint == Some(HostScalarTy::F64) {
                let fv: f64 = atom
                    .parse()
                    .map_err(|e| format!("bad f64 literal `{atom}`: {e}"))?;
                if !fv.is_finite() {
                    return Err(s.err(format!("non-finite f64 literal `{atom}`")));
                }
                return Ok(ProcExpr::FloatLit(fv, HostScalarTy::F64));
            }
            let fv: f32 = atom
                .parse()
                .map_err(|e| format!("bad f32 literal `{atom}`: {e}"))?;
            if !fv.is_finite() {
                return Err(s.err(format!("non-finite f32 literal `{atom}`")));
            }
            return Ok(ProcExpr::FloatLit(fv as f64, HostScalarTy::F32));
        }
        if let Some(iv) = parse_int_lit_i128(atom) {
            let ty = match hint {
                Some(t) if !t.is_float() => t,
                _ => HostScalarTy::U32,
            };
            check_const_int_range(iv, ty, "literal").map_err(|e| s.err(e))?;
            return Ok(ProcExpr::IntLit(iv, ty));
        }
        return Err(s.err(format!("unknown identifier `{atom}` in proc expression")));
    }

    let list = s.as_list()?;
    if list.is_empty() {
        return Err(s.err("empty expression `()` in proc"));
    }
    let head = list[0].as_atom()?;
    let args = &list[1..];

    if matches!(
        head,
        "eq_bytes" | "eq_ascii_ci" | "starts_with" | "starts_with_ci"
    ) {
        let has_len = matches!(head, "eq_bytes" | "eq_ascii_ci");
        let ascii_ci = matches!(head, "eq_ascii_ci" | "starts_with_ci");
        let expected_arity = if has_len { 4 } else { 3 };
        if args.len() != expected_arity {
            return Err(if has_len {
                format!("expected `{head}(slice, off, len, \"pattern\")`")
            } else {
                format!("expected `{head}(slice, off, \"pattern\")`")
            });
        }
        let sl_nm = args[0].as_atom()?;
        let info = scope
            .slices
            .get(sl_nm)
            .ok_or_else(|| format!("unknown byte-slice parameter `{sl_nm}` in `{head}`"))?;
        if info.elem_ty != HostScalarTy::U8 {
            return Err(format!(
                "`{head}` requires `u8` slice `{sl_nm}`, found `{:?}`",
                info.elem_ty
            ));
        }
        let off = parse_proc_expr(&args[1], scope, Some(HostScalarTy::U32))?;
        if off.expect_scalar()? != HostScalarTy::U32 {
            return Err(format!("offset in `{head}({sl_nm}, ...)` must be `u32`"));
        }
        let (sub_len, pat_sexp) = if has_len {
            let ln = parse_proc_expr(&args[2], scope, Some(HostScalarTy::U32))?;
            if ln.expect_scalar()? != HostScalarTy::U32 {
                return Err(format!("length in `{head}({sl_nm}, ...)` must be `u32`"));
            }
            (Some(Box::new(ln)), &args[3])
        } else {
            (None, &args[2])
        };
        let pat = parse_byte_pattern_sexp(pat_sexp, head)?;
        return Ok(ProcExpr::SliceEqLit {
            slice_param: sl_nm.to_string(),
            len_param: info.len_param.clone(),
            off: Box::new(off),
            sub_len,
            pat,
            ascii_ci,
        });
    }

    if let Some(rop) = ByteCodecOp::parse_reader(head) {
        if args.len() != 2 {
            return Err(format!("expected `{head}(slice, pos)`"));
        }
        let sl_nm = args[0].as_atom()?;
        let info = scope
            .slices
            .get(sl_nm)
            .ok_or_else(|| format!("unknown byte-slice parameter `{sl_nm}` in `{head}`"))?;
        if info.elem_ty != HostScalarTy::U8 {
            return Err(format!(
                "`{head}` requires `u8` slice `{sl_nm}`, found `{:?}`",
                info.elem_ty
            ));
        }
        let pos = parse_proc_expr(&args[1], scope, Some(HostScalarTy::U32))?;
        if pos.expect_scalar()? != HostScalarTy::U32 {
            return Err(format!("offset in `{head}({sl_nm}, ...)` must be `u32`"));
        }
        return Ok(ProcExpr::ByteRead {
            slice_param: sl_nm.to_string(),
            len_param: info.len_param.clone(),
            pos: Box::new(pos),
            op: rop,
            ty: rop.scalar_ty(),
        });
    }

    match head {
        "at" => {
            if args.len() != 2 {
                return Err("expected `buf_or_col[idx]` (`(at name idx)`)".to_string());
            }
            let target_nm = args[0].as_atom()?;
            let idx = parse_proc_expr(&args[1], scope, Some(HostScalarTy::U32))?;
            if idx.expect_scalar()? != HostScalarTy::U32 {
                return Err(format!("index of `{target_nm}[...]` must be `u32`"));
            }
            if let Some(sinfo) = scope.slices.get(target_nm) {
                return Ok(ProcExpr::SliceAt {
                    slice_param: target_nm.to_string(),
                    len_param: sinfo.len_param.clone(),
                    elem_ty: sinfo.elem_ty,
                    idx: Box::new(idx),
                });
            }
            if !scope.has_col_read(target_nm) {
                return Err(format!(
                    "FrameViolation: column `{target_nm}` read without declaring it in `(read ...)` or `(write ...)`"
                ));
            }
            let fd = scope
                .table
                .find_field(target_nm)
                .ok_or_else(|| format!("unknown table column or slice `{target_nm}`"))?;
            let HostFieldTy::Scalar(cty) = fd.ty else {
                return Err(format!("column `{target_nm}` must be scalar"));
            };
            Ok(ProcExpr::ColAt {
                col: target_nm.to_string(),
                idx: Box::new(idx),
                ty: cty,
            })
        }
        "fk_at" => {
            if args.len() != 3 {
                return Err("expected `FT.field[idx]` (`(fk_at FT field idx)`)".to_string());
            }
            let ft_nm = args[0].as_atom()?;
            let fld_nm = args[1].as_atom()?;
            if !scope.has_fk_read(ft_nm, fld_nm) {
                return Err(format!(
                    "FrameViolation: foreign table `{ft_nm}.{fld_nm}` read without declaring it in `(fk_read ...)` or `(fk_write ...)`"
                ));
            }
            let ft = scope.find_foreign(ft_nm)?;
            let ff = ft
                .find_field(fld_nm)
                .ok_or_else(|| format!("unknown field `{fld_nm}` on foreign_table `{ft_nm}`"))?;
            let idx = parse_proc_expr(&args[2], scope, Some(HostScalarTy::U32))?;
            if idx.expect_scalar()? != HostScalarTy::U32 {
                return Err(format!("index of `{ft_nm}.{fld_nm}[...]` must be `u32`"));
            }
            Ok(ProcExpr::FkAt {
                fk_table: ft_nm.to_string(),
                fk_cap: ft.cap,
                field: fld_nm.to_string(),
                idx: Box::new(idx),
                ty: ff.ty,
            })
        }
        "to_u8" | "to_u16" | "to_i16" | "to_u32" | "to_i32" | "to_u64" | "to_i64" | "to_f32"
        | "to_f64" => {
            if args.len() != 1 {
                return Err(format!("`{head}` expects 1 argument"));
            }
            let dst_ty = match head {
                "to_u8" => HostScalarTy::U8,
                "to_u16" => HostScalarTy::U16,
                "to_i16" => HostScalarTy::I16,
                "to_u32" => HostScalarTy::U32,
                "to_i32" => HostScalarTy::I32,
                "to_u64" => HostScalarTy::U64,
                "to_i64" => HostScalarTy::I64,
                "to_f32" => HostScalarTy::F32,
                _ => HostScalarTy::F64,
            };
            let src = parse_proc_expr(&args[0], scope, None)?;
            let src_ty = src.expect_scalar()?;
            if src_ty == dst_ty {
                return Ok(src);
            }
            Ok(ProcExpr::Cast {
                src: Box::new(src),
                src_ty,
                dst_ty,
            })
        }
        "let" => {
            if args.len() != 2 {
                return Err(s.err("`let` expression expects `(let ((x e1) ...) body)`"));
            }
            let bind_list = args[0].as_list()?;
            let mut let_scope = scope.clone();
            let mut bindings = Vec::with_capacity(bind_list.len());
            for b in bind_list {
                let pair = b.as_list()?;
                if pair.len() != 2 {
                    return Err(b.err("`(let ((x e1) ...) body)` binding expects 2 items"));
                }
                let vname = pair[0].as_atom()?.to_string();
                check_binding_name(&vname, &let_scope, "let", "expr")
                    .map_err(|e| pair[0].err(e))?;
                let ve = parse_proc_expr(&pair[1], &let_scope, None)?;
                let vty = ve.val_ty();
                let_scope.vars.insert(vname.clone(), (vty, false));
                bindings.push((vname, ve, vty));
            }
            let body = parse_proc_expr(&args[1], &let_scope, hint)?;
            let ret_ty = body.val_ty();
            Ok(ProcExpr::Let(bindings, Box::new(body), ret_ty))
        }
        "abs" => {
            if args.len() != 1 {
                return Err(s.err("`abs(x)` expects 1 argument"));
            }
            let e = parse_proc_expr(&args[0], scope, hint)?;
            let ty = e.expect_scalar().map_err(|err| args[0].err(err))?;
            if !(ty.is_signed_int() || ty.is_float()) {
                return Err(s.err(format!(
                    "`abs` requires a signed integer or float type, got `{}`",
                    ty.as_str()
                )));
            }
            Ok(ProcExpr::Abs(Box::new(e), ty))
        }
        "clamp" => {
            if args.len() != 3 {
                return Err(s.err("`clamp(x, lo, hi)` expects 3 arguments"));
            }
            let (x, lo, ty) = parse_typed_scalar_pair(&args[0], &args[1], scope, hint)?;
            let hi = parse_proc_expr(&args[2], scope, Some(ty))?;
            let hty = hi.expect_scalar().map_err(|e| args[2].err(e))?;
            if hty != ty {
                return Err(args[2].err(format!(
                    "`clamp` upper bound type mismatch: expected `{:?}`, got `{:?}`",
                    ty, hty
                )));
            }
            Ok(ProcExpr::Clamp {
                x: Box::new(x),
                lo: Box::new(lo),
                hi: Box::new(hi),
                ty,
            })
        }
        "min" | "max" => {
            if args.len() != 2 {
                return Err(format!("`{head}` expects 2 arguments"));
            }
            let (lhs, rhs, ty) = parse_typed_scalar_pair(&args[0], &args[1], scope, hint)?;
            Ok(ProcExpr::MinMax {
                is_max: head == "max",
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                ty,
            })
        }
        "neg" => {
            if args.len() != 1 {
                return Err("`neg` expects 1 argument".to_string());
            }
            let e = parse_proc_expr(&args[0], scope, hint)?;
            let ty = e.expect_scalar()?;
            if !(ty.is_signed_int() || ty.is_float()) {
                return Err(format!(
                    "unary `-` requires signed integer or float, got {:?}",
                    ty
                ));
            }
            Ok(ProcExpr::Neg(Box::new(e), ty))
        }
        "~" | "bit_not" => {
            if args.len() != 1 {
                return Err("`~` expects 1 argument".to_string());
            }
            let e = parse_proc_expr(&args[0], scope, hint)?;
            let ty = e.expect_scalar()?;
            if ty.is_float() {
                return Err(format!("bitwise `~` invalid on `{}`", ty.as_str()));
            }
            Ok(ProcExpr::BitNot(Box::new(e), ty))
        }
        "not" | "!" => {
            if args.len() != 1 {
                return Err("`not` expects 1 argument".to_string());
            }
            let e = parse_proc_expr(&args[0], scope, None)?;
            e.expect_bool()?;
            Ok(ProcExpr::Not(Box::new(e)))
        }
        "+" | "-" | "*" | "/" | "%" | "&" | "bit_and" | "|" | "bit_or" | "^" | "bit_xor"
        | "<<" | "shl" | ">>" | "shr" => {
            if args.len() != 2 {
                return Err(format!("binary `{head}` expects 2 arguments"));
            }
            let op = match head {
                "+" => ProcBinOp::Add,
                "-" => ProcBinOp::Sub,
                "*" => ProcBinOp::Mul,
                "/" => ProcBinOp::Div,
                "%" => ProcBinOp::Rem,
                "&" | "bit_and" => ProcBinOp::BitAnd,
                "|" | "bit_or" => ProcBinOp::BitOr,
                "^" | "bit_xor" => ProcBinOp::BitXor,
                "<<" | "shl" => ProcBinOp::Shl,
                _ => ProcBinOp::Shr,
            };
            let (lhs, rhs, ty) = parse_typed_scalar_pair(&args[0], &args[1], scope, hint)?;
            if ty.is_float()
                && matches!(
                    op,
                    ProcBinOp::Rem
                        | ProcBinOp::BitAnd
                        | ProcBinOp::BitOr
                        | ProcBinOp::BitXor
                        | ProcBinOp::Shl
                        | ProcBinOp::Shr
                )
            {
                return Err(format!("operator `{head}` is not valid on `{}`", ty.as_str()));
            }
            Ok(ProcExpr::BinOp(op, Box::new(lhs), Box::new(rhs), ty))
        }
        "=" | "==" | "!=" | "<" | "<=" | ">" | ">=" => {
            if args.len() != 2 {
                return Err(format!("comparison `{head}` expects 2 arguments"));
            }
            let rop = match head {
                "=" | "==" => RelOp::Eq,
                "!=" => RelOp::Ne,
                "<" => RelOp::Lt,
                "<=" => RelOp::Le,
                ">" => RelOp::Gt,
                _ => RelOp::Ge,
            };
            let (lhs, rhs, ty) = if (is_bare_int_lit(&args[0]) && !is_bare_int_lit(&args[1]))
                || (is_bare_float_lit(&args[0]) && !is_bare_float_lit(&args[1]))
            {
                let rhs = parse_proc_expr(&args[1], scope, None)?;
                let rty = rhs.val_ty();
                let lhs = parse_proc_expr(&args[0], scope, rty.scalar())?;
                (lhs, rhs, rty)
            } else {
                let lhs = parse_proc_expr(&args[0], scope, None)?;
                let lty = lhs.val_ty();
                let rhs = parse_proc_expr(&args[1], scope, lty.scalar())?;
                (lhs, rhs, lty)
            };
            if lhs.val_ty() != rhs.val_ty() {
                return Err(format!(
                    "comparison type mismatch between operands: {:?} vs {:?} (use explicit `to_*` cast)",
                    lhs.val_ty(),
                    rhs.val_ty()
                ));
            }
            if ty == ProcValTy::Bool && !matches!(rop, RelOp::Eq | RelOp::Ne) {
                return Err(format!("operator `{head}` is not valid on `bool`"));
            }
            Ok(ProcExpr::Cmp(rop, Box::new(lhs), Box::new(rhs), ty))
        }
        "and" | "or" | "=>" | "implies" => {
            if args.len() < 2 {
                return Err(format!("logical `{head}` expects >= 2 arguments"));
            }
            let lop = match head {
                "and" => ProcLogicOp::And,
                "or" => ProcLogicOp::Or,
                _ => ProcLogicOp::Implies,
            };
            let mut parsed = Vec::with_capacity(args.len());
            for a in args {
                let expr = parse_proc_expr(a, scope, None)?;
                expr.expect_bool()?;
                parsed.push(expr);
            }
            if lop == ProcLogicOp::Implies {
                Ok(parsed
                    .into_iter()
                    .rev()
                    .reduce(|acc, lhs| ProcExpr::Logic(lop, Box::new(lhs), Box::new(acc)))
                    .unwrap())
            } else {
                Ok(parsed
                    .into_iter()
                    .reduce(|acc, rhs| ProcExpr::Logic(lop, Box::new(acc), Box::new(rhs)))
                    .unwrap())
            }
        }
        "if" | "select" => {
            if args.len() != 3 {
                return Err("`if` expects 3 arguments `(if cond then else)`".to_string());
            }
            let cond = parse_proc_expr(&args[0], scope, None)?;
            cond.expect_bool()?;
            let mut t_e = parse_proc_expr(&args[1], scope, hint)?;
            let mut e_e = parse_proc_expr(&args[2], scope, t_e.expect_scalar().ok().or(hint))?;
            if let (ProcValTy::Scalar(_), ProcValTy::Scalar(ety)) = (t_e.val_ty(), e_e.val_ty()) {
                if matches!(t_e, ProcExpr::IntLit(_, HostScalarTy::U32)) && ety != HostScalarTy::U32
                {
                    t_e = parse_proc_expr(&args[1], scope, Some(ety))?;
                } else if is_bare_float_lit(&args[1]) && ety == HostScalarTy::F64 {
                    t_e = parse_proc_expr(&args[1], scope, Some(HostScalarTy::F64))?;
                } else if matches!(e_e, ProcExpr::IntLit(_, HostScalarTy::U32)) {
                    let tty = t_e.expect_scalar()?;
                    if tty != HostScalarTy::U32 {
                        e_e = parse_proc_expr(&args[2], scope, Some(tty))?;
                    }
                }
            }
            if t_e.val_ty() != e_e.val_ty() {
                return Err(format!(
                    "`if` branch types must match: {:?} vs {:?}",
                    t_e.val_ty(),
                    e_e.val_ty()
                ));
            }
            let ty = t_e.val_ty();
            Ok(ProcExpr::Select {
                cond: Box::new(cond),
                then_e: Box::new(t_e),
                else_e: Box::new(e_e),
                ty,
            })
        }
        "old" => {
            if !scope.in_ensures {
                return Err(s.err("`old(...)` is only allowed inside proc `(ensures ...)`"));
            }
            if scope.in_old {
                return Err(s.err("nested `old(...)` is not allowed"));
            }
            if args.len() != 1 {
                return Err(s.err("`old(expr)` expects 1 argument"));
            }
            let mut old_scope = scope.clone();
            old_scope.in_old = true;
            old_scope.outs.clear();
            old_scope.vars.remove("result");
            let inner = parse_proc_expr(&args[0], &old_scope, hint)?;
            let ty = inner.val_ty();
            Ok(ProcExpr::Old(Box::new(inner), ty))
        }
        "slice_unchanged" => {
            if !scope.in_ensures {
                return Err(
                    s.err("`slice_unchanged(...)` is only allowed inside proc `(ensures ...)`")
                );
            }
            if scope.in_old {
                return Err(s.err("`slice_unchanged(...)` is not allowed inside `old(...)`"));
            }
            if args.len() != 1 {
                return Err(s.err("`slice_unchanged(mut_slice)` expects 1 argument"));
            }
            let sl_nm = args[0].as_atom()?;
            let info = scope.slices.get(sl_nm).ok_or_else(|| {
                args[0].err(format!(
                    "unknown slice parameter `{sl_nm}` in `slice_unchanged`"
                ))
            })?;
            if !info.is_mut {
                return Err(args[0].err(format!(
                    "`slice_unchanged({sl_nm})` requires a `mut_slice` parameter"
                )));
            }
            Ok(ProcExpr::SliceUnchanged {
                slice_param: sl_nm.to_string(),
                elem_ty: info.elem_ty,
            })
        }
        other => {
            if let Some(callee) = scope.find_prior_proc(other) {
                if !callee.is_pure_readonly() {
                    return Err(format!(
                        "mutating procedure `{other}` cannot be nested inside sub-expressions (bind directly via `(let x ty {{ {other}(...) }})`, `(set_var x {{ {other}(...) }})`, `(set_out x {{ {other}(...) }})`, `(return {{ {other}(...) }})`, or `(call {other} ...)`)"
                    ));
                }
                let ProcRetTy::Scalar(rty) = callee.ret_ty else {
                    return Err(format!(
                        "`void` procedure `{other}` cannot be used as an expression"
                    ));
                };
                let (_, cargs) = validate_proc_call(other, args, scope, "<expr>")?;
                return Ok(ProcExpr::PureProcCall {
                    callee: other.to_string(),
                    args: cargs,
                    ret_ty: rty,
                });
            }
            Err(s.err(format!("unknown operator or function `{other}` in proc")))
        }
    }
}

fn parse_byte_pattern_sexp(s: &Sexp, op_name: &str) -> Result<Vec<u8>, String> {
    let bytes = if let Ok(atom) = s.as_atom() {
        atom.as_bytes().to_vec()
    } else {
        let l = s.as_list()?;
        if l.len() == 2 && l[0].as_atom()? == "str" {
            l[1].as_atom()?.as_bytes().to_vec()
        } else if l.len() == 2 && l[0].as_atom()? == "bytes_hex" {
            let hex_s = l[1].as_atom()?;
            if hex_s.len() % 2 != 0 {
                return Err(format!("odd-length `bytes_hex` pattern in `{op_name}`"));
            }
            let mut raw = Vec::with_capacity(hex_s.len() / 2);
            let hb = hex_s.as_bytes();
            let hex_nibble = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            let mut k = 0usize;
            while k < hb.len() {
                let (Some(hi), Some(lo)) = (hex_nibble(hb[k]), hex_nibble(hb[k + 1])) else {
                    return Err(format!(
                        "invalid `bytes_hex` in `{op_name}`: non-hex byte at offset {k}"
                    ));
                };
                raw.push((hi << 4) | lo);
                k += 2;
            }
            raw
        } else {
            return Err(format!(
                "expected string literal pattern `\"...\"` as last argument to `{op_name}`"
            ));
        }
    };
    if bytes.len() > 256 {
        return Err(format!(
            "string literal pattern in `{op_name}` exceeds 256-byte limit ({} bytes)",
            bytes.len()
        ));
    }
    Ok(bytes)
}

fn parse_int_lit_i128(s: &str) -> Option<i128> {
    parse_int_literal_i128(s)
}

fn is_bare_int_lit(s: &Sexp) -> bool {
    s.as_atom().ok().and_then(parse_int_lit_i128).is_some()
}

fn is_bare_float_lit(s: &Sexp) -> bool {
    s.as_atom()
        .ok()
        .is_some_and(|a| parse_int_lit_i128(a).is_none() && crate::ast::looks_like_numeric_float(a))
}

fn parse_typed_scalar_pair(
    a: &Sexp,
    b: &Sexp,
    scope: &TypeScope<'_>,
    hint: Option<HostScalarTy>,
) -> Result<(ProcExpr, ProcExpr, HostScalarTy), String> {
    if (is_bare_int_lit(a) && !is_bare_int_lit(b))
        || (is_bare_float_lit(a) && !is_bare_float_lit(b))
    {
        let rhs = parse_proc_expr(b, scope, hint)?;
        let rty = rhs.expect_scalar()?;
        let lhs = parse_proc_expr(a, scope, Some(rty))?;
        let lty = lhs.expect_scalar()?;
        if lty != rty {
            return Err(format!(
                "scalar type mismatch between operands: {:?} vs {:?} (use explicit `to_*` cast)",
                lty, rty
            ));
        }
        return Ok((lhs, rhs, rty));
    }
    let lhs = parse_proc_expr(a, scope, hint)?;
    let lty = lhs.expect_scalar()?;
    let rhs = parse_proc_expr(b, scope, Some(lty))?;
    let rty = rhs.expect_scalar()?;
    if lty != rty {
        return Err(format!(
            "scalar type mismatch between operands: {:?} vs {:?} (use explicit `to_*` cast)",
            lty, rty
        ));
    }
    Ok((lhs, rhs, lty))
}
