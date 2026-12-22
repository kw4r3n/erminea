//! `action`: Declarative discrete state registers (`state`), state-table inductive invariants
//! (`invariant`), and parameterized 2-state discrete transitions (`action` with `requires`,
//! `set_col`, `set_state`, `old`, and `ensures`) sharing `TableSpec` columns with data-parallel kernels.

use crate::ast::{BinIntOp, LogicOp, RelOp, ScalarType, SpecModule, TableSpec};
use crate::interp::ColBuffer;
use crate::scalar_parse::{
    is_reserved_spec_ident, parse_f32_finite_str, parse_i64_literal_str as parse_i64_str,
    validate_f32_range, validate_int_range_bounds,
};
use crate::sexp::Sexp;
use std::collections::{BTreeMap, HashMap};

/// Runtime scalar value for discrete `state` registers and `action` parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActionVal {
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
}

impl ActionVal {
    pub fn scalar_type(self) -> ScalarType {
        match self {
            Self::Bool(_) => ScalarType::Bool,
            Self::U32(_) => ScalarType::U32,
            Self::I32(_) => ScalarType::I32,
            Self::F32(_) => ScalarType::F32,
        }
    }

    pub fn as_bool(self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(b),
            other => Err(format!("expected `bool`, got `{other:?}`")),
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            Self::I32(v) => v as u32,
            Self::F32(v) => v as u32,
            Self::Bool(b) => u32::from(b),
        }
    }

    pub fn as_i32(self) -> i32 {
        match self {
            Self::I32(v) => v,
            Self::U32(v) => v as i32,
            Self::F32(v) => v as i32,
            Self::Bool(b) => i32::from(b),
        }
    }

    pub fn as_f32(self) -> f32 {
        match self {
            Self::F32(v) => v,
            Self::I32(v) => v as f32,
            Self::U32(v) => v as f32,
            Self::Bool(b) => if b { 1.0 } else { 0.0 },
        }
    }
}

/// Scalar state register coupled to a `SpecModule` (e.g. `has_selection`, `selected_id`).
#[derive(Debug, Clone, PartialEq)]
pub struct StateVarSpec {
    pub name: String,
    pub ty: ScalarType,
    pub init: ActionVal,
    pub range: Option<(f32, f32)>,
    pub int_range: Option<(i64, i64)>,
}

/// Inductive global invariant across `(state ...)` registers and `(table ...)` columns.
#[derive(Debug, Clone, PartialEq)]
pub struct InvariantSpec {
    pub name: String,
    pub table: String,
    pub expr: ActionExpr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActionParam {
    pub name: String,
    pub ty: ScalarType,
    pub range: Option<(f32, f32)>,
    pub int_range: Option<(i64, i64)>,
}

impl ActionParam {
    /// Synthesizes a runtime precondition guard matching `action_smt.rs` parameter domain assertions.
    pub fn range_guard_expr(&self) -> Option<ActionExpr> {
        let var = || Box::new(ActionExpr::Var(self.name.clone()));
        match self.ty {
            ScalarType::F32 => {
                if let Some((lo, hi)) = self.range {
                    Some(ActionExpr::Logic(
                        LogicOp::And,
                        Box::new(ActionExpr::Cmp(RelOp::Ge, var(), Box::new(ActionExpr::LitF32(lo)))),
                        Box::new(ActionExpr::Cmp(RelOp::Le, var(), Box::new(ActionExpr::LitF32(hi)))),
                    ))
                } else {
                    // Finite non-NaN IEEE-754 check (`x - x == 0.0`) matching SMT `(not isNaN) && (not isInfinite)`
                    Some(ActionExpr::Cmp(
                        RelOp::Eq,
                        Box::new(ActionExpr::Sub(var(), var())),
                        Box::new(ActionExpr::LitF32(0.0)),
                    ))
                }
            }
            ScalarType::I32 | ScalarType::U32 => self.int_range.map(|(lo, hi)| {
                ActionExpr::Logic(
                    LogicOp::And,
                    Box::new(ActionExpr::Cmp(RelOp::Ge, var(), Box::new(ActionExpr::LitInt(lo)))),
                    Box::new(ActionExpr::Cmp(RelOp::Le, var(), Box::new(ActionExpr::LitInt(hi)))),
                )
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColMutation {
    pub col: String,
    pub idx: ActionExpr,
    pub value: ActionExpr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StateMutation {
    pub state_var: String,
    pub value: ActionExpr,
}

/// Verification tier for discrete `action` blocks (`proved`, `(bounded N)`, or `assumed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionVerifyTier {
    Proved,
    Bounded(u32),
    Assumed,
}

/// Parameterized discrete 2-state transition (`old` -> `new`) with precondition guards (`requires`)
/// and relational postconditions (`ensures`).
#[derive(Debug, Clone, PartialEq)]
pub struct ActionSpec {
    pub name: String,
    pub table: String,
    pub verify_tier: ActionVerifyTier,
    pub modifies_cols: Vec<String>,
    pub c_unsafe_fn: Option<String>,
    pub params: Vec<ActionParam>,
    pub requires: Vec<ActionExpr>,
    pub col_mutations: Vec<ColMutation>,
    pub state_mutations: Vec<StateMutation>,
    pub ensures: Vec<ActionExpr>,
}

/// Two-state expression AST supporting indexed column lookups `(at col idx)`, pre-state
/// evaluation `(old expr)`, logical implication `(=> p q)`, and universal witness row `k`.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionExpr {
    Var(String),
    LitBool(bool),
    LitInt(i64),
    LitF32(f32),
    At {
        col: String,
        idx: Box<ActionExpr>,
    },
    Old(Box<ActionExpr>),
    Add(Box<ActionExpr>, Box<ActionExpr>),
    Sub(Box<ActionExpr>, Box<ActionExpr>),
    Mul(Box<ActionExpr>, Box<ActionExpr>),
    Div(Box<ActionExpr>, Box<ActionExpr>),
    Neg(Box<ActionExpr>),
    Abs(Box<ActionExpr>),
    Min(Box<ActionExpr>, Box<ActionExpr>),
    Max(Box<ActionExpr>, Box<ActionExpr>),
    Clamp(Box<ActionExpr>, Box<ActionExpr>, Box<ActionExpr>),
    BitOp(BinIntOp, Box<ActionExpr>, Box<ActionExpr>),
    BitNot(Box<ActionExpr>),
    Cmp(RelOp, Box<ActionExpr>, Box<ActionExpr>),
    Logic(LogicOp, Box<ActionExpr>, Box<ActionExpr>),
    Implies(Box<ActionExpr>, Box<ActionExpr>),
    Not(Box<ActionExpr>),
    If(Box<ActionExpr>, Box<ActionExpr>, Box<ActionExpr>),
    Let(Vec<(String, ActionExpr)>, Box<ActionExpr>),
    ToF32(Box<ActionExpr>),
    ToI32(Box<ActionExpr>),
    ToU32(Box<ActionExpr>),
}

pub fn parse_action_expr(node: &Sexp) -> Result<ActionExpr, String> {
    parse_action_expr_with_consts(node, &[])
}

pub fn parse_action_expr_with_consts(
    node: &Sexp,
    consts: &[(String, u64)],
) -> Result<ActionExpr, String> {
    parse_action_expr_impl(node, consts, None, &[])
}

fn parse_action_expr_impl(
    node: &Sexp,
    consts: &[(String, u64)],
    expected_table: Option<&str>,
    bound: &[String],
) -> Result<ActionExpr, String> {
    match node {
        Sexp::Atom(s, _) => {
            if s == "true" {
                Ok(ActionExpr::LitBool(true))
            } else if s == "false" {
                Ok(ActionExpr::LitBool(false))
            } else if !bound.iter().any(|b| b == s)
                && consts.iter().any(|(n, _)| n == s)
            {
                let cv = consts.iter().find(|(n, _)| n == s).unwrap().1;
                Ok(ActionExpr::LitInt(cv as i64))
            } else if let Some(iv) = parse_i64_str(s) {
                Ok(ActionExpr::LitInt(iv))
            } else if crate::ast::looks_like_numeric_float(s) {
                match s.parse::<f32>() {
                    Ok(fv) if fv.is_finite() => Ok(ActionExpr::LitF32(fv)),
                    _ => Err(node.err(format!("non-finite float literal `{s}` in action expression"))),
                }
            } else {
                Ok(ActionExpr::Var(s.clone()))
            }
        }
        Sexp::List(items, sp) => {
            let Some(head) = items.first() else {
                return Err(node.err("empty action expression `()`"));
            };
            let op = head.as_atom()?;
            let args = &items[1..];
            let parse = |n: &Sexp| parse_action_expr_impl(n, consts, expected_table, bound);
            let arity = |n: usize| -> Result<(), String> {
                if args.len() != n {
                    Err(format!(
                        "`{op}` expects {n} arguments at {}:{}, got {}",
                        sp.line,
                        sp.col,
                        args.len()
                    ))
                } else {
                    Ok(())
                }
            };
            match op {
                "at" => {
                    arity(2)?;
                    let col = args[0].as_atom()?.to_string();
                    let idx = parse(&args[1])?;
                    Ok(ActionExpr::At {
                        col,
                        idx: Box::new(idx),
                    })
                }
                "col" => {
                    arity(3)?;
                    let tbl = args[0].as_atom()?;
                    if let Some(exp_tbl) = expected_table {
                        if tbl != exp_tbl {
                            return Err(args[0].err(format!(
                                "`(col {tbl} ...)` does not match bound table `{exp_tbl}`"
                            )));
                        }
                    }
                    let idx = parse(&args[1])?;
                    let col = args[2].as_atom()?.to_string();
                    Ok(ActionExpr::At {
                        col,
                        idx: Box::new(idx),
                    })
                }
                "old" => {
                    arity(1)?;
                    Ok(ActionExpr::Old(Box::new(parse(&args[0])?)))
                }
                "let" => {
                    arity(2)?;
                    let bind_list = args[0].as_list()?;
                    let mut bindings = Vec::with_capacity(bind_list.len());
                    let mut local_bound = bound.to_vec();
                    for b in bind_list {
                        let pair = b.as_list()?;
                        if pair.len() != 2 {
                            return Err(b.err("`(let ((var expr) ...) body)` binding expects 2 items"));
                        }
                        let vname = pair[0].as_atom()?.to_string();
                        let val_e =
                            parse_action_expr_impl(&pair[1], consts, expected_table, &local_bound)?;
                        if !local_bound.iter().any(|x| x == &vname) {
                            local_bound.push(vname.clone());
                        }
                        bindings.push((vname, val_e));
                    }
                    let body_e =
                        parse_action_expr_impl(&args[1], consts, expected_table, &local_bound)?;
                    Ok(ActionExpr::Let(bindings, Box::new(body_e)))
                }
                "+" => {
                    arity(2)?;
                    Ok(ActionExpr::Add(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "-" => {
                    if args.len() == 1 {
                        Ok(ActionExpr::Neg(Box::new(parse(&args[0])?)))
                    } else {
                        arity(2)?;
                        Ok(ActionExpr::Sub(
                            Box::new(parse(&args[0])?),
                            Box::new(parse(&args[1])?),
                        ))
                    }
                }
                "*" => {
                    arity(2)?;
                    Ok(ActionExpr::Mul(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "/" => {
                    arity(2)?;
                    Ok(ActionExpr::Div(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "neg" => {
                    arity(1)?;
                    Ok(ActionExpr::Neg(Box::new(parse(&args[0])?)))
                }
                "abs" => {
                    arity(1)?;
                    Ok(ActionExpr::Abs(Box::new(parse(&args[0])?)))
                }
                "min" => {
                    arity(2)?;
                    Ok(ActionExpr::Min(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "max" => {
                    arity(2)?;
                    Ok(ActionExpr::Max(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "clamp" => {
                    arity(3)?;
                    Ok(ActionExpr::Clamp(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                        Box::new(parse(&args[2])?),
                    ))
                }
                "bit_and" | "&" => {
                    arity(2)?;
                    Ok(ActionExpr::BitOp(
                        BinIntOp::BitAnd,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "bit_or" | "|" => {
                    arity(2)?;
                    Ok(ActionExpr::BitOp(
                        BinIntOp::BitOr,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "bit_xor" | "^" => {
                    arity(2)?;
                    Ok(ActionExpr::BitOp(
                        BinIntOp::BitXor,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "shl" | "<<" => {
                    arity(2)?;
                    Ok(ActionExpr::BitOp(
                        BinIntOp::Shl,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "shr" | ">>" => {
                    arity(2)?;
                    Ok(ActionExpr::BitOp(
                        BinIntOp::Shr,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "bit_not" | "~" => {
                    arity(1)?;
                    Ok(ActionExpr::BitNot(Box::new(parse(&args[0])?)))
                }
                "=" | "==" => {
                    arity(2)?;
                    Ok(ActionExpr::Cmp(
                        RelOp::Eq,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "!=" => {
                    arity(2)?;
                    Ok(ActionExpr::Cmp(
                        RelOp::Ne,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "<" => {
                    arity(2)?;
                    Ok(ActionExpr::Cmp(
                        RelOp::Lt,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "<=" => {
                    arity(2)?;
                    Ok(ActionExpr::Cmp(
                        RelOp::Le,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                ">" => {
                    arity(2)?;
                    Ok(ActionExpr::Cmp(
                        RelOp::Gt,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                ">=" => {
                    arity(2)?;
                    Ok(ActionExpr::Cmp(
                        RelOp::Ge,
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "and" => {
                    if args.len() < 2 {
                        return Err(format!("`and` expects >= 2 args at {}:{}", sp.line, sp.col));
                    }
                    let mut acc = parse(&args[0])?;
                    for nxt in &args[1..] {
                        acc = ActionExpr::Logic(
                            LogicOp::And,
                            Box::new(acc),
                            Box::new(parse(nxt)?),
                        );
                    }
                    Ok(acc)
                }
                "or" => {
                    if args.len() < 2 {
                        return Err(format!("`or` expects >= 2 args at {}:{}", sp.line, sp.col));
                    }
                    let mut acc = parse(&args[0])?;
                    for nxt in &args[1..] {
                        acc = ActionExpr::Logic(
                            LogicOp::Or,
                            Box::new(acc),
                            Box::new(parse(nxt)?),
                        );
                    }
                    Ok(acc)
                }
                "=>" | "implies" => {
                    arity(2)?;
                    Ok(ActionExpr::Implies(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                    ))
                }
                "not" | "!" => {
                    arity(1)?;
                    Ok(ActionExpr::Not(Box::new(parse(&args[0])?)))
                }
                "if" => {
                    arity(3)?;
                    Ok(ActionExpr::If(
                        Box::new(parse(&args[0])?),
                        Box::new(parse(&args[1])?),
                        Box::new(parse(&args[2])?),
                    ))
                }
                "to_f32" => {
                    arity(1)?;
                    Ok(ActionExpr::ToF32(Box::new(parse(&args[0])?)))
                }
                "to_i32" => {
                    arity(1)?;
                    Ok(ActionExpr::ToI32(Box::new(parse(&args[0])?)))
                }
                "to_u32" => {
                    arity(1)?;
                    Ok(ActionExpr::ToU32(Box::new(parse(&args[0])?)))
                }
                other => Err(node.err(format!(
                    "unsupported operator `{other}` in discrete action/invariant"
                ))),
            }
        }
    }
}

type ParsedRanges = (Option<(f32, f32)>, Option<(i64, i64)>);

fn parse_range_pair(
    ty: ScalarType,
    lo_node: &Sexp,
    hi_node: &Sexp,
    ctx: &str,
) -> Result<ParsedRanges, String> {
    if ty == ScalarType::F32 {
        let lo = parse_f32_finite_str(lo_node.as_atom()?, &format!("{ctx} range lo"))?;
        let hi = parse_f32_finite_str(hi_node.as_atom()?, &format!("{ctx} range hi"))?;
        let (lo, hi) = validate_f32_range(lo, hi, ctx)?;
        Ok((Some((lo, hi)), None))
    } else if ty.is_integer() {
        let lo = parse_i64_str(lo_node.as_atom()?)
            .ok_or_else(|| format!("invalid int range lo in {ctx}"))?;
        let hi = parse_i64_str(hi_node.as_atom()?)
            .ok_or_else(|| format!("invalid int range hi in {ctx}"))?;
        let (min_a, max_a, lbl) = match ty {
            ScalarType::U32 => (0, u32::MAX as i64, "u32"),
            ScalarType::I32 => (i32::MIN as i64, i32::MAX as i64, "i32"),
            _ => (i64::MIN, i64::MAX, "int"),
        };
        let (lo, hi) = validate_int_range_bounds(lo, hi, min_a, max_a, lbl, ctx)?;
        Ok((None, Some((lo, hi))))
    } else {
        Err(format!("`(range ...)` unsupported for type `{ty:?}` in {ctx}"))
    }
}

fn parse_typed_literal(ty: ScalarType, node: &Sexp, ctx: &str) -> Result<ActionVal, String> {
    let a = node.as_atom()?;
    match ty {
        ScalarType::Bool => match a {
            "true" => Ok(ActionVal::Bool(true)),
            "false" => Ok(ActionVal::Bool(false)),
            _ => Err(format!("expected `true` or `false` in {ctx}, found `{a}`")),
        },
        ScalarType::U32 => {
            let iv = parse_i64_str(a).ok_or_else(|| format!("expected u32 literal in {ctx}, found `{a}`"))?;
            if iv < 0 || iv > u32::MAX as i64 {
                return Err(format!("u32 literal {iv} out of bounds in {ctx}"));
            }
            Ok(ActionVal::U32(iv as u32))
        }
        ScalarType::I32 => {
            let iv = parse_i64_str(a).ok_or_else(|| format!("expected i32 literal in {ctx}, found `{a}`"))?;
            if iv < i32::MIN as i64 || iv > i32::MAX as i64 {
                return Err(format!("i32 literal {iv} out of bounds in {ctx}"));
            }
            Ok(ActionVal::I32(iv as i32))
        }
        ScalarType::F32 => {
            let fv = parse_f32_finite_str(a, ctx)?;
            Ok(ActionVal::F32(fv))
        }
        other => Err(format!(
            "state/action scalar type `{other:?}` not supported in {ctx} (use u32, i32, f32, or bool)"
        )),
    }
}

pub fn parse_state_var(body: &[Sexp]) -> Result<StateVarSpec, String> {
    if body.len() < 2 {
        return Err("`(state <name> <type> (init <val>) [(range <lo> <hi>)])` invalid".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let ty = ScalarType::parse(body[1].as_atom()?);
    if !matches!(ty, ScalarType::U32 | ScalarType::I32 | ScalarType::F32 | ScalarType::Bool) {
        return Err(format!("state `{name}` must have type u32, i32, f32, or bool"));
    }

    let mut init_val: Option<ActionVal> = None;
    let mut range = None;
    let mut int_range = None;

    for opt in &body[2..] {
        let items = opt.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "init" => {
                if items.len() != 2 {
                    return Err(format!("`(init <literal>)` expects 1 value in `(state {name})`"));
                }
                init_val = Some(parse_typed_literal(ty, &items[1], &format!("state `{name}` init"))?);
            }
            "range" => {
                if items.len() != 3 {
                    return Err(format!("`(range <lo> <hi>)` expects 2 bounds in `(state {name})`"));
                }
                let (rf, ri) = parse_range_pair(ty, &items[1], &items[2], &format!("state `{name}`"))?;
                range = rf;
                int_range = ri;
            }
            other => {
                return Err(format!("unknown clause `({other} ...)` in `(state {name})`"));
            }
        }
    }

    let init = init_val.unwrap_or(match ty {
        ScalarType::Bool => ActionVal::Bool(false),
        ScalarType::U32 => ActionVal::U32(0),
        ScalarType::I32 => ActionVal::I32(0),
        ScalarType::F32 => ActionVal::F32(0.0),
        _ => ActionVal::U32(0),
    });

    if let Some((lo, hi)) = range {
        if let ActionVal::F32(fv) = init {
            if !fv.is_finite() || fv < lo || fv > hi {
                return Err(format!(
                    "state `{name}` init value {fv} outside `(range {lo} {hi})`"
                ));
            }
        }
    }
    if let Some((lo, hi)) = int_range {
        let iv = match init {
            ActionVal::U32(v) => Some(v as i64),
            ActionVal::I32(v) => Some(v as i64),
            _ => None,
        };
        if let Some(iv) = iv {
            if iv < lo || iv > hi {
                return Err(format!(
                    "state `{name}` init value {iv} outside `(range {lo} {hi})`"
                ));
            }
        }
    }

    Ok(StateVarSpec {
        name,
        ty,
        init,
        range,
        int_range,
    })
}

pub(crate) fn parse_invariant_with_consts(
    body: &[Sexp],
    default_table: Option<&str>,
    consts: &[(String, u64)],
    state_names: &[String],
) -> Result<InvariantSpec, String> {
    if body.len() < 2 {
        return Err("`(invariant <name> [(table <Tbl>)] <bool-expr>)` requires name and expression".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut table = default_table.map(str::to_string);
    let expr_node: &Sexp;

    if body.len() == 3 {
        let tbl_clause = body[1].expect_tagged_list("table")?;
        if tbl_clause.len() != 1 {
            return Err(body[1].err(format!("`(table <Name>)` invalid in `(invariant {name})`")));
        }
        table = Some(tbl_clause[0].as_atom()?.to_string());
        expr_node = &body[2];
    } else if body.len() == 2 {
        expr_node = &body[1];
    } else {
        return Err(body[0].err(format!("unexpected clauses in `(invariant {name})`")));
    }

    let table = table
        .ok_or_else(|| body[0].err(format!("invariant `{name}` must bind a `(table <Name>)`")))?;
    let expr = parse_action_expr_impl(expr_node, consts, Some(&table), state_names)?;
    Ok(InvariantSpec { name, table, expr })
}

pub(crate) fn parse_discrete_action_with_consts(
    body: &[Sexp],
    default_table: Option<&str>,
    consts: &[(String, u64)],
    state_names: &[String],
) -> Result<ActionSpec, String> {
    if body.is_empty() {
        return Err("`(action <name> ...)` requires a name".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut table = default_table.map(str::to_string);
    let mut act_bound: Vec<String> = state_names.to_vec();
    for clause in &body[1..] {
        let items = clause.as_list()?;
        match items.first().and_then(|x| x.as_atom().ok()) {
            Some("table") => {
                if items.len() != 2 {
                    return Err(format!("`(table <Name>)` invalid in `(action {name})`"));
                }
                table = Some(items[1].as_atom()?.to_string());
            }
            Some("params") => {
                for pnode in &items[1..] {
                    if let Ok(plist) = pnode.as_list() {
                        if let Some(Ok(pname)) = plist.first().map(|p| p.as_atom()) {
                            if !act_bound.iter().any(|b| b == pname) {
                                act_bound.push(pname.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let expected_tbl = table.as_deref();
    let mut params: Vec<ActionParam> = Vec::new();
    let mut requires = Vec::new();
    let mut verify_tier = ActionVerifyTier::Proved;
    let mut modifies_cols = Vec::new();
    let mut c_unsafe_fn = None;
    let mut col_mutations = Vec::new();
    let mut state_mutations = Vec::new();
    let mut ensures = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let Some(tag) = items.first().and_then(|x| x.as_atom().ok()) else {
            continue;
        };
        match tag {
            "table" => {}
            "params" => {
                for pnode in &items[1..] {
                    let plist = pnode.as_list()?;
                    if plist.len() < 2 {
                        return Err(format!(
                            "parameter in `(action {name})` must be `(<name> <type> [(range lo hi)])`"
                        ));
                    }
                    let pname = plist[0].as_atom()?.to_string();
                    if is_reserved_spec_ident(&pname) {
                        return Err(plist[0].err(format!(
                            "parameter name `{pname}` is reserved in `(action {name})`"
                        )));
                    }
                    if params.iter().any(|p| p.name == pname) {
                        return Err(plist[0].err(format!(
                            "duplicate parameter `{pname}` in `(action {name})`"
                        )));
                    }
                    let pty = ScalarType::parse(plist[1].as_atom()?);
                    if !matches!(
                        pty,
                        ScalarType::U32 | ScalarType::I32 | ScalarType::F32 | ScalarType::Bool
                    ) {
                        return Err(format!(
                            "parameter `{pname}` in `(action {name})` must be u32, i32, f32, or bool"
                        ));
                    }
                    let mut range = None;
                    let mut int_range = None;
                    for opt in &plist[2..] {
                        let ritems = opt.expect_tagged_list("range")?;
                        if ritems.len() != 2 {
                            return Err(format!("invalid `(range lo hi)` on param `{pname}`"));
                        }
                        let (rf, ri) = parse_range_pair(
                            pty,
                            &ritems[0],
                            &ritems[1],
                            &format!("action `{name}` param `{pname}`"),
                        )?;
                        range = rf;
                        int_range = ri;
                    }
                    params.push(ActionParam {
                        name: pname,
                        ty: pty,
                        range,
                        int_range,
                    });
                }
            }
            "requires" => {
                if items.len() != 2 {
                    return Err(clause.err(format!("`(requires <bool-expr>)` invalid in `(action {name})`")));
                }
                requires.push(parse_action_expr_impl(&items[1], consts, expected_tbl, &act_bound)?);
            }
            "set_col" => {
                if items.len() != 4 {
                    return Err(clause.err(format!(
                        "`(set_col <col> <idx-expr> <val-expr>)` expects 3 args in `(action {name})`"
                    )));
                }
                let col = items[1].as_atom()?.to_string();
                let idx = parse_action_expr_impl(&items[2], consts, expected_tbl, &act_bound)?;
                let value = parse_action_expr_impl(&items[3], consts, expected_tbl, &act_bound)?;
                col_mutations.push(ColMutation { col, idx, value });
            }
            "set_state" => {
                if items.len() != 3 {
                    return Err(clause.err(format!(
                        "`(set_state <state-var> <val-expr>)` expects 2 args in `(action {name})`"
                    )));
                }
                let state_var = items[1].as_atom()?.to_string();
                let value = parse_action_expr_impl(&items[2], consts, expected_tbl, &act_bound)?;
                state_mutations.push(StateMutation { state_var, value });
            }
            "verify" => {
                if items.len() != 2 {
                    return Err(format!("`(verify proved|(bounded N)|assumed)` invalid in `(action {name})`"));
                }
                if let Ok(atom) = items[1].as_atom() {
                    verify_tier = match atom {
                        "proved" => ActionVerifyTier::Proved,
                        "assumed" => ActionVerifyTier::Assumed,
                        other => return Err(format!("unknown verify tier `{other}` in `(action {name})`")),
                    };
                } else {
                    let bl = items[1].as_list()?;
                    if bl.len() != 2 || bl[0].as_atom()? != "bounded" {
                        return Err(format!("expected `(verify (bounded N))` in `(action {name})`"));
                    }
                    let bound_n: u32 = bl[1]
                        .as_atom()?
                        .parse()
                        .map_err(|e| format!("invalid bounded capacity in `(action {name})`: {e}"))?;
                    if bound_n == 0 {
                        return Err(format!("bounded capacity must be >= 1 in `(action {name})`"));
                    }
                    verify_tier = ActionVerifyTier::Bounded(bound_n);
                }
            }
            "modifies" => {
                for m in &items[1..] {
                    modifies_cols.push(m.as_atom()?.to_string());
                }
            }
            "c_unsafe" => {
                if items.len() != 2 {
                    return Err(format!("`(c_unsafe <fn>)` expects 1 symbol in `(action {name})`"));
                }
                c_unsafe_fn = Some(items[1].as_atom()?.to_string());
            }
            "ensures" => {
                if items.len() != 2 {
                    return Err(clause.err(format!("`(ensures <bool-expr>)` invalid in `(action {name})`")));
                }
                ensures.push(parse_action_expr_impl(&items[1], consts, expected_tbl, &act_bound)?);
            }
            other => {
                return Err(clause.err(format!("unknown clause `({other} ...)` in `(action {name})`")));
            }
        }
    }

    let table = table.ok_or_else(|| format!("action `{name}` must bind a `(table <Name>)`"))?;
    Ok(ActionSpec {
        name,
        table,
        verify_tier,
        modifies_cols,
        c_unsafe_fn,
        params,
        requires,
        col_mutations,
        state_mutations,
        ensures,
    })
}

/// Infers the `ScalarType` of an `ActionExpr` in context, returning `None` only for untyped `LitInt`.
pub fn infer_action_expr_type(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
) -> Option<ScalarType> {
    infer_action_expr_type_scoped(expr, table, states, params, &[])
}

pub fn infer_action_expr_type_scoped(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    locals: &[(String, ScalarType)],
) -> Option<ScalarType> {
    match expr {
        ActionExpr::Var(v) => {
            if let Some((_, ty)) = locals.iter().rev().find(|(n, _)| n == v) {
                Some(*ty)
            } else if v == "capacity" || v == "k" {
                Some(ScalarType::U32)
            } else if let Some(p) = params.iter().find(|p| p.name == *v) {
                Some(p.ty)
            } else {
                states.iter().find(|s| s.name == *v).map(|s| s.ty)
            }
        }
        ActionExpr::LitBool(_)
        | ActionExpr::Cmp(_, _, _)
        | ActionExpr::Logic(_, _, _)
        | ActionExpr::Implies(_, _)
        | ActionExpr::Not(_) => Some(ScalarType::Bool),
        ActionExpr::LitF32(_) | ActionExpr::ToF32(_) => Some(ScalarType::F32),
        ActionExpr::ToI32(_) => Some(ScalarType::I32),
        ActionExpr::ToU32(_) => Some(ScalarType::U32),
        ActionExpr::LitInt(_) => None,
        ActionExpr::At { col, .. } => table.find_column(col).map(|c| c.ty),
        ActionExpr::Old(inner) => infer_action_expr_type_scoped(inner, table, states, params, locals),
        ActionExpr::Neg(a) | ActionExpr::Abs(a) | ActionExpr::BitNot(a) => {
            infer_action_expr_type_scoped(a, table, states, params, locals)
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b)
        | ActionExpr::BitOp(_, a, b) => infer_action_expr_type_scoped(a, table, states, params, locals)
            .or_else(|| infer_action_expr_type_scoped(b, table, states, params, locals)),
        ActionExpr::Clamp(a, b, c) => infer_action_expr_type_scoped(a, table, states, params, locals)
            .or_else(|| infer_action_expr_type_scoped(b, table, states, params, locals))
            .or_else(|| infer_action_expr_type_scoped(c, table, states, params, locals)),
        ActionExpr::If(_, t, f) => infer_action_expr_type_scoped(t, table, states, params, locals)
            .or_else(|| infer_action_expr_type_scoped(f, table, states, params, locals)),
        ActionExpr::Let(bindings, body) => {
            let mut local_env = locals.to_vec();
            for (name, ve) in bindings {
                let ty = infer_action_expr_type_scoped(ve, table, states, params, &local_env)
                    .unwrap_or(ScalarType::U32);
                local_env.push((name.clone(), ty));
            }
            infer_action_expr_type_scoped(body, table, states, params, &local_env)
        }
    }
}

fn validate_expr_symbols(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    allow_old: bool,
    allow_witness_k: bool,
    ctx: &str,
) -> Result<(), String> {
    validate_expr_symbols_scoped(expr, table, states, params, &[], allow_old, allow_witness_k, ctx)
}

#[allow(clippy::too_many_arguments)]
fn validate_expr_symbols_scoped(
    expr: &ActionExpr,
    table: &TableSpec,
    states: &[StateVarSpec],
    params: &[ActionParam],
    bound: &[(String, Option<ScalarType>)],
    allow_old: bool,
    allow_witness_k: bool,
    ctx: &str,
) -> Result<(), String> {
    let typed_locals = |b: &[(String, Option<ScalarType>)]| -> Vec<(String, ScalarType)> {
        b.iter()
            .filter_map(|(n, t)| t.map(|ty| (n.clone(), ty)))
            .collect()
    };
    match expr {
        ActionExpr::Var(v) => {
            if bound.iter().any(|(b, _)| b == v) || v == "capacity" {
                Ok(())
            } else if v == "k" {
                if allow_witness_k {
                    Ok(())
                } else {
                    Err(format!("witness row `k` is only valid in `invariant` or `ensures` (found in {ctx})"))
                }
            } else if params.iter().any(|p| p.name == *v) || states.iter().any(|s| s.name == *v) {
                Ok(())
            } else {
                Err(format!("unknown identifier `{v}` in {ctx}"))
            }
        }
        ActionExpr::LitBool(_) | ActionExpr::LitInt(_) | ActionExpr::LitF32(_) => Ok(()),
        ActionExpr::At { col, idx } => {
            let cs = table.find_column(col).ok_or_else(|| {
                format!("unknown column `{col}` on table `{}` in {ctx}", table.name)
            })?;
            if !cs.ty.is_hot_32bit() && cs.ty != ScalarType::Bool {
                return Err(format!(
                    "column `{col}` of type `{:?}` is not a 32-bit hot or bool column in {ctx}",
                    cs.ty
                ));
            }
            validate_expr_symbols_scoped(idx, table, states, params, bound, allow_old, allow_witness_k, ctx)
        }
        ActionExpr::Old(inner) => {
            if !allow_old {
                return Err(format!("`(old ...)` is only valid inside `(ensures ...)` (found in {ctx})"));
            }
            validate_expr_symbols_scoped(inner, table, states, params, bound, false, allow_witness_k, ctx)
        }
        ActionExpr::Not(a) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            if infer_action_expr_type_scoped(a, table, states, params, &lt) != Some(ScalarType::Bool) {
                return Err(format!("`not` operand must be `bool` in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::ToF32(a)
        | ActionExpr::ToI32(a)
        | ActionExpr::ToU32(a) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)
        }
        ActionExpr::Neg(a) | ActionExpr::Abs(a) | ActionExpr::BitNot(a) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            if infer_action_expr_type_scoped(a, table, states, params, &lt) == Some(ScalarType::Bool) {
                return Err(format!("numeric/bitwise unary operator cannot be applied to `bool` in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b)
        | ActionExpr::BitOp(_, a, b) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(b, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            if infer_action_expr_type_scoped(a, table, states, params, &lt) == Some(ScalarType::Bool)
                || infer_action_expr_type_scoped(b, table, states, params, &lt) == Some(ScalarType::Bool)
            {
                return Err(format!("numeric/bitwise binary operator cannot be applied to `bool` in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::Cmp(op, a, b) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(b, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            let ta = infer_action_expr_type_scoped(a, table, states, params, &lt);
            let tb = infer_action_expr_type_scoped(b, table, states, params, &lt);
            if !matches!(op, RelOp::Eq | RelOp::Ne) {
                if ta == Some(ScalarType::Bool) || tb == Some(ScalarType::Bool) {
                    return Err(format!("ordering comparison `{op:?}` cannot be applied to `bool` in {ctx}"));
                }
            } else if (ta == Some(ScalarType::Bool)) != (tb == Some(ScalarType::Bool)) {
                return Err(format!("equality comparison `{op:?}` cannot mix `bool` with non-`bool` in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::Logic(_, a, b)
        | ActionExpr::Implies(a, b) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(b, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            if infer_action_expr_type_scoped(a, table, states, params, &lt) != Some(ScalarType::Bool)
                || infer_action_expr_type_scoped(b, table, states, params, &lt) != Some(ScalarType::Bool)
            {
                return Err(format!("boolean logical operator requires `bool` operands in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::Clamp(a, b, c) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(b, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(c, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            if infer_action_expr_type_scoped(a, table, states, params, &lt) == Some(ScalarType::Bool)
                || infer_action_expr_type_scoped(b, table, states, params, &lt) == Some(ScalarType::Bool)
                || infer_action_expr_type_scoped(c, table, states, params, &lt) == Some(ScalarType::Bool)
            {
                return Err(format!("`clamp` cannot be applied to `bool` in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::If(a, b, c) => {
            validate_expr_symbols_scoped(a, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(b, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            validate_expr_symbols_scoped(c, table, states, params, bound, allow_old, allow_witness_k, ctx)?;
            let lt = typed_locals(bound);
            if infer_action_expr_type_scoped(a, table, states, params, &lt) != Some(ScalarType::Bool) {
                return Err(format!("`if` condition must be `bool` in {ctx}"));
            }
            let tb = infer_action_expr_type_scoped(b, table, states, params, &lt);
            let tc = infer_action_expr_type_scoped(c, table, states, params, &lt);
            if (tb == Some(ScalarType::Bool)) != (tc == Some(ScalarType::Bool)) {
                return Err(format!("`if` branches cannot mix `bool` and non-`bool` in {ctx}"));
            }
            Ok(())
        }
        ActionExpr::Let(bindings, body) => {
            let mut local_bound = bound.to_vec();
            for (var, ve) in bindings {
                if is_reserved_spec_ident(var) {
                    return Err(format!("`let {var}` uses reserved identifier `{var}` in {ctx}"));
                }
                validate_expr_symbols_scoped(
                    ve,
                    table,
                    states,
                    params,
                    &local_bound,
                    allow_old,
                    allow_witness_k,
                    ctx,
                )?;
                let lt = typed_locals(&local_bound);
                let inferred = infer_action_expr_type_scoped(ve, table, states, params, &lt)
                    .or(Some(ScalarType::U32));
                local_bound.push((var.clone(), inferred));
            }
            validate_expr_symbols_scoped(
                body,
                table,
                states,
                params,
                &local_bound,
                allow_old,
                allow_witness_k,
                ctx,
            )
        }
    }
}

pub fn validate_spec_actions(spec: &SpecModule) -> Result<(), String> {
    for inv in &spec.invariants {
        let tbl = spec
            .find_table(&inv.table)
            .ok_or_else(|| format!("invariant `{}` references unknown table `{}`", inv.name, inv.table))?;
        validate_expr_symbols(
            &inv.expr,
            tbl,
            &spec.states,
            &[],
            false,
            true,
            &format!("invariant `{}`", inv.name),
        )?;
        if infer_action_expr_type(&inv.expr, tbl, &spec.states, &[]) != Some(ScalarType::Bool) {
            return Err(format!("invariant `{}` expression must be `bool`", inv.name));
        }
    }

    for act in &spec.discrete_actions {
        let tbl = spec
            .find_table(&act.table)
            .ok_or_else(|| format!("action `{}` references unknown table `{}`", act.name, act.table))?;
        let ctx = format!("action `{}`", act.name);
        for req in &act.requires {
            validate_expr_symbols(req, tbl, &spec.states, &act.params, false, false, &ctx)?;
            if infer_action_expr_type(req, tbl, &spec.states, &act.params) != Some(ScalarType::Bool) {
                return Err(format!("`(requires ...)` must be `bool` in {ctx}"));
            }
        }
        for cm in &act.col_mutations {
            let cs = tbl.find_column(&cm.col).ok_or_else(|| {
                format!("`(set_col {} ...)` references unknown column in {ctx}", cm.col)
            })?;
            if !cs.ty.is_hot_32bit() && cs.ty != ScalarType::Bool {
                return Err(format!(
                    "column `{}` of type `{:?}` is not a 32-bit hot or bool column in {ctx}",
                    cm.col, cs.ty
                ));
            }
            validate_expr_symbols(&cm.idx, tbl, &spec.states, &act.params, false, false, &ctx)?;
            validate_expr_symbols(&cm.value, tbl, &spec.states, &act.params, false, false, &ctx)?;
            let vty = infer_action_expr_type(&cm.value, tbl, &spec.states, &act.params);
            if cs.ty == ScalarType::Bool && vty != Some(ScalarType::Bool) {
                return Err(format!("`(set_col {} ...)` requires a `bool` value in {ctx}", cm.col));
            }
            if cs.ty != ScalarType::Bool && vty == Some(ScalarType::Bool) {
                return Err(format!("`(set_col {} ...)` cannot assign `bool` to `{:?}` column in {ctx}", cm.col, cs.ty));
            }
        }
        for sm in &act.state_mutations {
            let st_def = spec.states.iter().find(|s| s.name == sm.state_var).ok_or_else(|| {
                format!(
                    "`(set_state {} ...)` references undeclared state variable in {ctx}",
                    sm.state_var
                )
            })?;
            validate_expr_symbols(&sm.value, tbl, &spec.states, &act.params, false, false, &ctx)?;
            let vty = infer_action_expr_type(&sm.value, tbl, &spec.states, &act.params);
            if st_def.ty == ScalarType::Bool && vty != Some(ScalarType::Bool) {
                return Err(format!("`(set_state {} ...)` requires a `bool` value in {ctx}", sm.state_var));
            }
            if st_def.ty != ScalarType::Bool && vty == Some(ScalarType::Bool) {
                return Err(format!("`(set_state {} ...)` cannot assign `bool` to `{:?}` state in {ctx}", sm.state_var, st_def.ty));
            }
        }
        for mc in &act.modifies_cols {
            if tbl.find_column(mc).is_none() {
                return Err(format!("`(modifies {mc})` references unknown column in {ctx}"));
            }
        }
        if act.c_unsafe_fn.is_some() && act.verify_tier != ActionVerifyTier::Assumed {
            return Err(format!(
                "`(c_unsafe ...)` in {ctx} requires `(verify assumed)`"
            ));
        }
        for ens in &act.ensures {
            validate_expr_symbols(ens, tbl, &spec.states, &act.params, true, true, &ctx)?;
            if infer_action_expr_type(ens, tbl, &spec.states, &act.params) != Some(ScalarType::Bool) {
                return Err(format!("`(ensures ...)` must be `bool` in {ctx}"));
            }
        }
    }
    Ok(())
}

/// Initializes a map of scalar `(state ...)` variables to their declared `(init ...)` values.
pub fn init_spec_state(spec: &SpecModule) -> BTreeMap<String, ActionVal> {
    let mut m = BTreeMap::new();
    for s in &spec.states {
        m.insert(s.name.clone(), s.init);
    }
    m
}

struct EvalCtx<'a> {
    table: &'a TableSpec,
    states_meta: &'a [StateVarSpec],
    params_meta: &'a [ActionParam],
    capacity: u32,
    witness_k: Option<u32>,
    params: &'a BTreeMap<String, ActionVal>,
    old_state: &'a BTreeMap<String, ActionVal>,
    new_state: &'a BTreeMap<String, ActionVal>,
    old_cols: &'a HashMap<String, ColBuffer>,
    new_cols: &'a HashMap<String, ColBuffer>,
    locals: &'a BTreeMap<String, ActionVal>,
    use_old: bool,
}

fn read_col_val(
    cols: &HashMap<String, ColBuffer>,
    col: &str,
    idx: u32,
    col_ty: ScalarType,
) -> Result<ActionVal, String> {
    let buf = cols
        .get(col)
        .ok_or_else(|| format!("missing column buffer `{col}`"))?;
    let i = idx as usize;
    if i >= buf.len() {
        return Err(format!(
            "out-of-bounds `(at {col} {idx})` for capacity {}",
            buf.len()
        ));
    }
    match (buf, col_ty) {
        (ColBuffer::F32(v), _) => Ok(ActionVal::F32(v[i])),
        (ColBuffer::I32(v), _) => Ok(ActionVal::I32(v[i])),
        (ColBuffer::U32(v), ScalarType::Bool) => Ok(ActionVal::Bool(v[i] != 0)),
        (ColBuffer::U32(v), _) => Ok(ActionVal::U32(v[i])),
    }
}

fn write_col_val(
    cols: &mut HashMap<String, ColBuffer>,
    col: &str,
    idx: u32,
    val: ActionVal,
) -> Result<(), String> {
    let buf = cols
        .get_mut(col)
        .ok_or_else(|| format!("missing column buffer `{col}`"))?;
    let i = idx as usize;
    if i >= buf.len() {
        return Err(format!(
            "out-of-bounds `(set_col {col} {idx} ...)` for capacity {}",
            buf.len()
        ));
    }
    match buf {
        ColBuffer::F32(v) => v[i] = val.as_f32(),
        ColBuffer::I32(v) => v[i] = val.as_i32(),
        ColBuffer::U32(v) => v[i] = val.as_u32(),
    }
    Ok(())
}

fn coerce_val(v: ActionVal, hint: ScalarType) -> ActionVal {
    match hint {
        ScalarType::Bool => ActionVal::Bool(v.as_u32() != 0),
        ScalarType::U32 => ActionVal::U32(v.as_u32()),
        ScalarType::I32 => ActionVal::I32(v.as_i32()),
        ScalarType::F32 => ActionVal::F32(v.as_f32()),
        _ => v,
    }
}

fn eval_action_expr(
    expr: &ActionExpr,
    ctx: &EvalCtx<'_>,
    hint: Option<ScalarType>,
) -> Result<ActionVal, String> {
    let local_types = |c: &EvalCtx<'_>| -> Vec<(String, ScalarType)> {
        c.locals
            .iter()
            .map(|(k, v)| (k.clone(), v.scalar_type()))
            .collect()
    };
    let infer = |e: &ActionExpr, c: &EvalCtx<'_>| -> Option<ScalarType> {
        let lt = local_types(c);
        infer_action_expr_type_scoped(e, c.table, c.states_meta, c.params_meta, &lt)
    };
    match expr {
        ActionExpr::Var(v) => {
            if let Some(lv) = ctx.locals.get(v) {
                Ok(*lv)
            } else if v == "capacity" {
                Ok(ActionVal::U32(ctx.capacity))
            } else if v == "k" {
                ctx.witness_k
                    .map(ActionVal::U32)
                    .ok_or_else(|| "witness `k` unbound".to_string())
            } else if let Some(pv) = ctx.params.get(v) {
                Ok(*pv)
            } else {
                let st_map = if ctx.use_old { ctx.old_state } else { ctx.new_state };
                st_map
                    .get(v)
                    .copied()
                    .ok_or_else(|| format!("unbound variable `{v}`"))
            }
        }
        ActionExpr::Let(bindings, body) => {
            let mut next_locals = ctx.locals.clone();
            for (var, ve) in bindings {
                let v_hint = {
                    let lt: Vec<(String, ScalarType)> = next_locals
                        .iter()
                        .map(|(k, v)| (k.clone(), v.scalar_type()))
                        .collect();
                    infer_action_expr_type_scoped(ve, ctx.table, ctx.states_meta, ctx.params_meta, &lt)
                };
                let val = {
                    let sub_ctx = EvalCtx {
                        locals: &next_locals,
                        ..*ctx
                    };
                    eval_action_expr(ve, &sub_ctx, v_hint)?
                };
                next_locals.insert(var.clone(), val);
            }
            let body_ctx = EvalCtx {
                locals: &next_locals,
                ..*ctx
            };
            eval_action_expr(body, &body_ctx, hint)
        }
        ActionExpr::LitBool(b) => Ok(ActionVal::Bool(*b)),
        ActionExpr::LitF32(v) => Ok(ActionVal::F32(*v)),
        ActionExpr::LitInt(iv) => match hint.unwrap_or(ScalarType::U32) {
            ScalarType::F32 => Ok(ActionVal::F32(*iv as f32)),
            ScalarType::I32 => Ok(ActionVal::I32(*iv as i32)),
            _ => Ok(ActionVal::U32(*iv as u32)),
        },
        ActionExpr::At { col, idx } => {
            let iv = eval_action_expr(idx, ctx, Some(ScalarType::U32))?.as_u32();
            let cols = if ctx.use_old { ctx.old_cols } else { ctx.new_cols };
            let col_ty = ctx
                .table
                .find_column(col)
                .map(|c| c.ty)
                .unwrap_or(ScalarType::U32);
            read_col_val(cols, col, iv, col_ty)
        }
        ActionExpr::Old(inner) => {
            let old_ctx = EvalCtx {
                use_old: true,
                ..*ctx
            };
            eval_action_expr(inner, &old_ctx, hint)
        }
        ActionExpr::Not(a) => Ok(ActionVal::Bool(!eval_action_expr(a, ctx, Some(ScalarType::Bool))?.as_bool()?)),
        ActionExpr::Logic(LogicOp::And, a, b) => {
            let la = eval_action_expr(a, ctx, Some(ScalarType::Bool))?.as_bool()?;
            if !la {
                Ok(ActionVal::Bool(false))
            } else {
                Ok(ActionVal::Bool(eval_action_expr(b, ctx, Some(ScalarType::Bool))?.as_bool()?))
            }
        }
        ActionExpr::Logic(LogicOp::Or, a, b) => {
            let la = eval_action_expr(a, ctx, Some(ScalarType::Bool))?.as_bool()?;
            if la {
                Ok(ActionVal::Bool(true))
            } else {
                Ok(ActionVal::Bool(eval_action_expr(b, ctx, Some(ScalarType::Bool))?.as_bool()?))
            }
        }
        ActionExpr::Implies(a, b) => {
            let la = eval_action_expr(a, ctx, Some(ScalarType::Bool))?.as_bool()?;
            if !la {
                Ok(ActionVal::Bool(true))
            } else {
                Ok(ActionVal::Bool(eval_action_expr(b, ctx, Some(ScalarType::Bool))?.as_bool()?))
            }
        }
        ActionExpr::If(c, t, f) => {
            let ty = infer(t, ctx).or_else(|| infer(f, ctx)).or(hint);
            if eval_action_expr(c, ctx, Some(ScalarType::Bool))?.as_bool()? {
                eval_action_expr(t, ctx, ty)
            } else {
                eval_action_expr(f, ctx, ty)
            }
        }
        ActionExpr::ToF32(a) => {
            let hint_a = if matches!(a.as_ref(), ActionExpr::LitInt(v) if *v < 0) {
                Some(ScalarType::I32)
            } else {
                None
            };
            Ok(ActionVal::F32(eval_action_expr(a, ctx, hint_a)?.as_f32()))
        }
        ActionExpr::ToI32(a) => Ok(ActionVal::I32(eval_action_expr(a, ctx, None)?.as_i32())),
        ActionExpr::ToU32(a) => Ok(ActionVal::U32(eval_action_expr(a, ctx, None)?.as_u32())),
        ActionExpr::BitNot(a) => {
            let ty = infer(a, ctx).or(hint).unwrap_or(ScalarType::U32);
            let va = eval_action_expr(a, ctx, Some(ty))?;
            if ty == ScalarType::I32 {
                Ok(ActionVal::I32(!va.as_i32()))
            } else {
                Ok(ActionVal::U32(!va.as_u32()))
            }
        }
        ActionExpr::BitOp(op, a, b) => {
            let ty = infer(a, ctx)
                .or_else(|| infer(b, ctx))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let va = eval_action_expr(a, ctx, Some(ty))?;
            let vb = eval_action_expr(b, ctx, Some(ty))?;
            if ty == ScalarType::I32 {
                let x = va.as_i32();
                let y = vb.as_i32();
                let r = match op {
                    BinIntOp::BitAnd => x & y,
                    BinIntOp::BitOr => x | y,
                    BinIntOp::BitXor => x ^ y,
                    BinIntOp::Shl => x.wrapping_shl((y as u32) & 31),
                    BinIntOp::Shr => x.wrapping_shr((y as u32) & 31),
                };
                Ok(ActionVal::I32(r))
            } else {
                let x = va.as_u32();
                let y = vb.as_u32();
                let r = match op {
                    BinIntOp::BitAnd => x & y,
                    BinIntOp::BitOr => x | y,
                    BinIntOp::BitXor => x ^ y,
                    BinIntOp::Shl => x.wrapping_shl(y & 31),
                    BinIntOp::Shr => x.wrapping_shr(y & 31),
                };
                Ok(ActionVal::U32(r))
            }
        }
        ActionExpr::Cmp(op, a, b) => {
            let ty = infer(a, ctx)
                .or_else(|| infer(b, ctx))
                .unwrap_or(ScalarType::U32);
            let va = eval_action_expr(a, ctx, Some(ty))?;
            let vb = eval_action_expr(b, ctx, Some(ty))?;
            let res = match ty {
                ScalarType::F32 => {
                    let x = va.as_f32();
                    let y = vb.as_f32();
                    match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        RelOp::Lt => x < y,
                        RelOp::Le => x <= y,
                        RelOp::Gt => x > y,
                        RelOp::Ge => x >= y,
                    }
                }
                ScalarType::I32 => {
                    let x = va.as_i32();
                    let y = vb.as_i32();
                    match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        RelOp::Lt => x < y,
                        RelOp::Le => x <= y,
                        RelOp::Gt => x > y,
                        RelOp::Ge => x >= y,
                    }
                }
                ScalarType::Bool => {
                    let x = va.as_bool()?;
                    let y = vb.as_bool()?;
                    match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        _ => false,
                    }
                }
                _ => {
                    let x = va.as_u32();
                    let y = vb.as_u32();
                    match op {
                        RelOp::Eq => x == y,
                        RelOp::Ne => x != y,
                        RelOp::Lt => x < y,
                        RelOp::Le => x <= y,
                        RelOp::Gt => x > y,
                        RelOp::Ge => x >= y,
                    }
                }
            };
            Ok(ActionVal::Bool(res))
        }
        ActionExpr::Neg(a) => {
            let ty = infer(a, ctx).or(hint).unwrap_or(ScalarType::F32);
            let va = eval_action_expr(a, ctx, Some(ty))?;
            match ty {
                ScalarType::I32 => Ok(ActionVal::I32(va.as_i32().wrapping_neg())),
                ScalarType::U32 => Ok(ActionVal::U32(0u32.wrapping_sub(va.as_u32()))),
                _ => Ok(ActionVal::F32(-va.as_f32())),
            }
        }
        ActionExpr::Abs(a) => {
            let ty = infer(a, ctx).or(hint).unwrap_or(ScalarType::F32);
            let va = eval_action_expr(a, ctx, Some(ty))?;
            match ty {
                ScalarType::I32 => Ok(ActionVal::I32(va.as_i32().wrapping_abs())),
                ScalarType::U32 => Ok(ActionVal::U32(va.as_u32())),
                _ => Ok(ActionVal::F32(va.as_f32().abs())),
            }
        }
        ActionExpr::Add(a, b)
        | ActionExpr::Sub(a, b)
        | ActionExpr::Mul(a, b)
        | ActionExpr::Div(a, b)
        | ActionExpr::Min(a, b)
        | ActionExpr::Max(a, b) => {
            let ty = infer(a, ctx)
                .or_else(|| infer(b, ctx))
                .or(hint)
                .unwrap_or(ScalarType::U32);
            let va = eval_action_expr(a, ctx, Some(ty))?;
            let vb = eval_action_expr(b, ctx, Some(ty))?;
            match ty {
                ScalarType::F32 => {
                    let x = va.as_f32();
                    let y = vb.as_f32();
                    let r = match expr {
                        ActionExpr::Add(..) => x + y,
                        ActionExpr::Sub(..) => x - y,
                        ActionExpr::Mul(..) => x * y,
                        ActionExpr::Div(..) => x / y,
                        ActionExpr::Min(..) => if x < y { x } else { y },
                        ActionExpr::Max(..) => if x > y { x } else { y },
                        _ => unreachable!(),
                    };
                    Ok(ActionVal::F32(r))
                }
                ScalarType::I32 => {
                    let x = va.as_i32();
                    let y = vb.as_i32();
                    let r = match expr {
                        ActionExpr::Add(..) => x.wrapping_add(y),
                        ActionExpr::Sub(..) => x.wrapping_sub(y),
                        ActionExpr::Mul(..) => x.wrapping_mul(y),
                        ActionExpr::Div(..) => if y != 0 { x.wrapping_div(y) } else { 0 },
                        ActionExpr::Min(..) => x.min(y),
                        ActionExpr::Max(..) => x.max(y),
                        _ => unreachable!(),
                    };
                    Ok(ActionVal::I32(r))
                }
                _ => {
                    let x = va.as_u32();
                    let y = vb.as_u32();
                    let r = match expr {
                        ActionExpr::Add(..) => x.wrapping_add(y),
                        ActionExpr::Sub(..) => x.wrapping_sub(y),
                        ActionExpr::Mul(..) => x.wrapping_mul(y),
                        ActionExpr::Div(..) => x.checked_div(y).unwrap_or(0),
                        ActionExpr::Min(..) => x.min(y),
                        ActionExpr::Max(..) => x.max(y),
                        _ => unreachable!(),
                    };
                    Ok(ActionVal::U32(r))
                }
            }
        }
        ActionExpr::Clamp(x, lo, hi) => {
            let ty = infer(x, ctx).or(hint).unwrap_or(ScalarType::F32);
            let vx = eval_action_expr(x, ctx, Some(ty))?;
            let vlo = eval_action_expr(lo, ctx, Some(ty))?;
            let vhi = eval_action_expr(hi, ctx, Some(ty))?;
            match ty {
                ScalarType::F32 => {
                    let a = vx.as_f32();
                    let l = vlo.as_f32();
                    let h = vhi.as_f32();
                    let m = if a > l { a } else { l };
                    Ok(ActionVal::F32(if m < h { m } else { h }))
                }
                ScalarType::I32 => Ok(ActionVal::I32(vx.as_i32().max(vlo.as_i32()).min(vhi.as_i32()))),
                _ => Ok(ActionVal::U32(vx.as_u32().max(vlo.as_u32()).min(vhi.as_u32()))),
            }
        }
    }
}

/// Executes a discrete action against typed `ColBuffer`s and scalar `state`.
/// Returns `Ok(false)` cleanly if any `(requires ...)` guard evaluates to `false`.
pub fn run_spec_action_typed(
    spec: &SpecModule,
    action_name: &str,
    state: &mut BTreeMap<String, ActionVal>,
    cols: &mut HashMap<String, ColBuffer>,
    params: &BTreeMap<String, ActionVal>,
    verify_contracts: bool,
) -> Result<bool, String> {
    let act = spec
        .find_discrete_action(action_name)
        .ok_or_else(|| format!("action `{action_name}` not found in spec `{}`", spec.name))?;
    let tbl = spec
        .find_table(&act.table)
        .ok_or_else(|| format!("table `{}` not found", act.table))?;

    let cap = cols
        .values()
        .next()
        .map(ColBuffer::len)
        .unwrap_or(tbl.capacity) as u32;

    let empty_locals = BTreeMap::new();
    {
        let pre_ctx = EvalCtx {
            table: tbl,
            states_meta: &spec.states,
            params_meta: &act.params,
            capacity: cap,
            witness_k: None,
            params,
            old_state: state,
            new_state: state,
            old_cols: cols,
            new_cols: cols,
            locals: &empty_locals,
            use_old: true,
        };
        for p in &act.params {
            if let Some(pg) = p.range_guard_expr() {
                if !eval_action_expr(&pg, &pre_ctx, Some(ScalarType::Bool))?.as_bool()? {
                    return Ok(false);
                }
            }
        }
        for req in &act.requires {
            if !eval_action_expr(req, &pre_ctx, Some(ScalarType::Bool))?.as_bool()? {
                return Ok(false);
            }
        }
    }

    let old_state_snap = state.clone();
    let old_cols_snap = if verify_contracts {
        Some(cols.clone())
    } else {
        None
    };

    let mut staged_cols: Vec<(String, u32, ActionVal)> = Vec::with_capacity(act.col_mutations.len());
    let mut staged_states: Vec<(String, ActionVal)> = Vec::with_capacity(act.state_mutations.len());

    {
        let pre_ctx = EvalCtx {
            table: tbl,
            states_meta: &spec.states,
            params_meta: &act.params,
            capacity: cap,
            witness_k: None,
            params,
            old_state: &old_state_snap,
            new_state: &old_state_snap,
            old_cols: cols,
            new_cols: cols,
            locals: &empty_locals,
            use_old: true,
        };

        for cm in &act.col_mutations {
            let col_ty = tbl.find_column(&cm.col).unwrap().ty;
            let idx = eval_action_expr(&cm.idx, &pre_ctx, Some(ScalarType::U32))?.as_u32();
            let val = coerce_val(eval_action_expr(&cm.value, &pre_ctx, Some(col_ty))?, col_ty);
            staged_cols.push((cm.col.clone(), idx, val));
        }

        for sm in &act.state_mutations {
            let st_ty = spec
                .states
                .iter()
                .find(|s| s.name == sm.state_var)
                .unwrap()
                .ty;
            let val = coerce_val(eval_action_expr(&sm.value, &pre_ctx, Some(st_ty))?, st_ty);
            staged_states.push((sm.state_var.clone(), val));
        }
    }

    for (col, idx, val) in staged_cols {
        write_col_val(cols, &col, idx, val)?;
    }
    for (s_name, val) in staged_states {
        state.insert(s_name, val);
    }

    if let Some(ref old_c) = old_cols_snap {
        for k in 0..cap {
            let post_ctx = EvalCtx {
                table: tbl,
                states_meta: &spec.states,
                params_meta: &act.params,
                capacity: cap,
                witness_k: Some(k),
                params,
                old_state: &old_state_snap,
                new_state: state,
                old_cols: old_c,
                new_cols: cols,
                locals: &empty_locals,
                use_old: false,
            };
            for inv in spec.invariants.iter().filter(|i| i.table == tbl.name) {
                if !eval_action_expr(&inv.expr, &post_ctx, Some(ScalarType::Bool))?.as_bool()? {
                    return Err(format!(
                        "invariant `{}` violated after action `{action_name}` at witness k={k}",
                        inv.name
                    ));
                }
            }
            for (eidx, ens) in act.ensures.iter().enumerate() {
                if !eval_action_expr(ens, &post_ctx, Some(ScalarType::Bool))?.as_bool()? {
                    return Err(format!(
                        "`ensures` #{eidx} violated after action `{action_name}` at witness k={k}"
                    ));
                }
            }
        }
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::parse_spec_sexp;
    use crate::interp::synthesize_typed_columns;

    #[test]
    fn reference_interpreter_executes_and_verifies_discrete_gui_actions() {
        let src = r#"
        (spec gui_test
          (table Boxes (key id u32) (capacity 8)
            (col style_flags u32 (range 0 15))
            (col computed_w f32 (range 0.0 640.0)))
          (state has_selection u32 (init 0) (range 0 1))
          (state selected_id u32 (init 0))
          (invariant active_selection_always_visible (table Boxes)
            (=> (= has_selection 1)
                (and (< selected_id capacity)
                     (= (& (at style_flags selected_id) 0x01) 1))))
          (action select_box (table Boxes)
            (params (target u32))
            (requires (and (< target capacity) (= (& (at style_flags target) 0x01) 1)))
            (set_state has_selection 1)
            (set_state selected_id target)
            (ensures (= selected_id target)))
          (action delete_box (table Boxes)
            (params (target u32))
            (requires (and (< target capacity) (= (& (at style_flags target) 0x01) 1) (= (& (at style_flags target) 0x02) 0)))
            (set_col style_flags target (& (at style_flags target) 0x0E))
            (set_col computed_w target 0.0)
            (set_state has_selection (if (and (= has_selection 1) (= selected_id target)) 0 has_selection))
            (ensures (= (& (at style_flags target) 0x01) 0))))
        "#;
        let spec = parse_spec_sexp(src).unwrap();
        let mut st = init_spec_state(&spec);
        let mut cols = synthesize_typed_columns(&spec.tables[0]);
        if let Some(ColBuffer::U32(v)) = cols.get_mut("style_flags") {
            v.copy_from_slice(&[5, 3, 5, 5, 5, 5, 5, 5]);
        }
        let mut p1 = BTreeMap::new();
        p1.insert("target".to_string(), ActionVal::U32(1));
        assert!(run_spec_action_typed(&spec, "select_box", &mut st, &mut cols, &p1, true).unwrap());
        assert!(!run_spec_action_typed(&spec, "delete_box", &mut st, &mut cols, &p1, true).unwrap());

        let mut p2 = BTreeMap::new();
        p2.insert("target".to_string(), ActionVal::U32(2));
        assert!(run_spec_action_typed(&spec, "select_box", &mut st, &mut cols, &p2, true).unwrap());
        assert!(run_spec_action_typed(&spec, "delete_box", &mut st, &mut cols, &p2, true).unwrap());
        assert_eq!(st.get("has_selection"), Some(&ActionVal::U32(0)));
    }

    #[test]
    fn action_supports_let_expr_and_domain_consts() {
        let src = r#"
        (spec act_let_enum
          (enum Mode Off On)
          (table T (key id u32) (capacity 4)
            (col m u32 (enum Mode)))
          (state cur u32 (init 0) (range 0 1))
          (action flip (table T)
            (params (idx u32))
            (requires (< idx capacity))
            (set_col m idx { let next = if (at(m, idx) == Mode_Off) { Mode_On } else { Mode_Off } in next })
            (set_state cur (let ((v (at m idx))) (if (= v Mode_Off) Mode_On Mode_Off)))
            (ensures (= (at m idx) (let ((prev (old (at m idx)))) (if (= prev Mode_Off) Mode_On Mode_Off))))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse act_let_enum");
        let mut st = init_spec_state(&spec);
        let mut cols = HashMap::new();
        cols.insert("m".to_string(), ColBuffer::U32(vec![0, 1, 0, 1]));
        let mut params = BTreeMap::new();
        params.insert("idx".to_string(), ActionVal::U32(0));
        assert!(run_spec_action_typed(&spec, "flip", &mut st, &mut cols, &params, true).unwrap());
        assert_eq!(cols["m"], ColBuffer::U32(vec![1, 1, 0, 1]));
        assert_eq!(st["cur"], ActionVal::U32(1));
    }

    #[test]
    fn action_reads_and_writes_bool_column() {
        let src = r#"
        (spec act_bool_col
          (table T (key id u32) (capacity 4)
            (col flag bool))
          (state seen_true bool (init false))
          (action toggle (table T)
            (params (idx u32))
            (requires (< idx capacity))
            (set_col flag idx (not (at flag idx)))
            (set_state seen_true (at flag idx))
            (ensures (= (at flag idx) (not (old (at flag idx)))))))
        "#;
        let spec = parse_spec_sexp(src).expect("parse act_bool_col");
        let mut st = init_spec_state(&spec);
        let mut cols = HashMap::new();
        cols.insert("flag".to_string(), ColBuffer::U32(vec![0, 1, 0, 0]));
        let mut params = BTreeMap::new();
        params.insert("idx".to_string(), ActionVal::U32(0));
        assert!(run_spec_action_typed(&spec, "toggle", &mut st, &mut cols, &params, true).unwrap());
        assert_eq!(cols["flag"], ColBuffer::U32(vec![1, 1, 0, 0]));
        assert_eq!(st["seen_true"], ActionVal::Bool(false));
        assert!(run_spec_action_typed(&spec, "toggle", &mut st, &mut cols, &params, true).unwrap());
        assert_eq!(cols["flag"], ColBuffer::U32(vec![0, 1, 0, 0]));
        assert_eq!(st["seen_true"], ActionVal::Bool(true));
    }
}
