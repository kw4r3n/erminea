//! Explicit-state crash-recovery and lifecycle BFS model checker (`*.model.ermn`).
//!
//! Pure-`std` declarative finite-state models built directly on [`ProtocolMachine`]
//! and [`check_protocol`]. Separates `durable` and `volatile` state variables so
//! `crash_step` transitions automatically reset all volatile state back to declared
//! initial values before running optional post-crash recovery logic.

use crate::sexp::{parse_int_literal_i128, parse_sexp_single, Sexp};
use crate::{check_protocol, ProtocolMachine, ProtocolReport, ProtocolViolation};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const DEFAULT_MAX_STATES: usize = 50_000;
const HARD_MAX_STATES: usize = 500_000;
const MAX_ARRAY_LEN: usize = 32;
const MAX_CHOICES_PER_STEP: usize = 256;
const MAX_FOR_ITERS: i32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDomain {
    pub lo: i32,
    pub hi: i32,
}

impl ModelDomain {
    pub fn contains(self, v: i32) -> bool {
        v >= self.lo && v <= self.hi
    }

    pub fn cardinality(self) -> usize {
        (self.hi as i64 - self.lo as i64 + 1).max(0) as usize
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelVarMeta {
    pub name: String,
    pub offset: usize,
    pub len: usize,
    pub domain: ModelDomain,
    pub is_durable: bool,
    pub init: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelState {
    pub slots: Box<[i32]>,
    pub fault: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelAction {
    pub label: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Implies,
}

#[derive(Debug, Clone)]
pub enum VarRef {
    StateScalar(usize),
    Local(String),
}

#[derive(Debug, Clone)]
pub enum MExpr {
    Int(i32),
    Bool(bool),
    Var(VarRef),
    ArrAt {
        name: String,
        offset: usize,
        len: usize,
        idx: Box<MExpr>,
    },
    Neg(Box<MExpr>),
    Not(Box<MExpr>),
    BinOp(MBinOp, Box<MExpr>, Box<MExpr>),
    Select(Box<MExpr>, Box<MExpr>, Box<MExpr>),
}

#[derive(Debug, Clone)]
pub enum MStmt {
    Let {
        name: String,
        val: MExpr,
    },
    Var {
        name: String,
        val: MExpr,
    },
    SetVar {
        name: String,
        val: MExpr,
    },
    SetState {
        var_idx: usize,
        val: MExpr,
    },
    SetAt {
        var_idx: usize,
        idx: MExpr,
        val: MExpr,
    },
    ResetVolatiles,
    When {
        cond: MExpr,
        body: Vec<MStmt>,
    },
    IfStmt {
        cond: MExpr,
        then_body: Vec<MStmt>,
        else_body: Vec<MStmt>,
    },
    For {
        ivar: String,
        start: MExpr,
        end: MExpr,
        body: Vec<MStmt>,
    },
}

#[derive(Debug, Clone)]
pub struct StepDef {
    pub name: String,
    pub is_crash: bool,
    pub choices: Vec<(String, ModelDomain)>,
    pub guard: Option<MExpr>,
    pub body: Vec<MStmt>,
}

#[derive(Debug, Clone)]
pub struct InvDef {
    pub name: String,
    pub expr: MExpr,
}

#[derive(Debug, Clone)]
pub struct CompiledStateModel {
    pub name: String,
    pub max_states: usize,
    pub consts: Vec<(String, i32)>,
    pub enums: Vec<(String, Vec<String>)>,
    pub vars: Vec<ModelVarMeta>,
    pub init_slots: Vec<i32>,
    pub steps: Vec<StepDef>,
    pub invariants: Vec<InvDef>,
}

impl CompiledStateModel {
    pub fn format_state(&self, st: &ModelState) -> String {
        let mut parts = Vec::with_capacity(self.vars.len());
        for v in &self.vars {
            if v.len == 1 {
                parts.push(format!("{}={}", v.name, st.slots[v.offset]));
            } else {
                let slice = &st.slots[v.offset..v.offset + v.len];
                let items: Vec<String> = slice.iter().map(ToString::to_string).collect();
                parts.push(format!("{}=[{}]", v.name, items.join(",")));
            }
        }
        parts.join(" ")
    }

    pub fn summary_counts(&self) -> (usize, usize, usize) {
        let durable = self.vars.iter().filter(|v| v.is_durable).count();
        let volatile = self.vars.iter().filter(|v| !v.is_durable).count();
        (durable, volatile, self.invariants.len())
    }

    fn reset_volatiles_into(&self, slots: &mut [i32]) {
        for v in &self.vars {
            if !v.is_durable {
                for i in 0..v.len {
                    slots[v.offset + i] = v.init;
                }
            }
        }
    }

    fn eval_int(
        &self,
        expr: &MExpr,
        slots: &[i32],
        locals: &BTreeMap<String, i32>,
        fault: &mut Option<String>,
        ctx: &str,
    ) -> i32 {
        match expr {
            MExpr::Int(v) => *v,
            MExpr::Bool(b) => i32::from(*b),
            MExpr::Var(VarRef::StateScalar(off)) => slots[*off],
            MExpr::Var(VarRef::Local(nm)) => locals.get(nm).copied().unwrap_or_else(|| {
                if fault.is_none() {
                    *fault = Some(format!("unbound local `{nm}` in {ctx}"));
                }
                0
            }),
            MExpr::ArrAt {
                name,
                offset,
                len,
                idx,
            } => {
                let i = self.eval_int(idx, slots, locals, fault, ctx);
                if i < 0 || (i as usize) >= *len {
                    if fault.is_none() {
                        *fault = Some(format!(
                            "array index out of bounds `{name}[{i}]` (len={len}) in {ctx}"
                        ));
                    }
                    0
                } else {
                    slots[*offset + i as usize]
                }
            }
            MExpr::Neg(e) => self
                .eval_int(e, slots, locals, fault, ctx)
                .wrapping_neg(),
            MExpr::Not(e) => i32::from(self.eval_int(e, slots, locals, fault, ctx) == 0),
            MExpr::BinOp(op, l, r) => match op {
                MBinOp::And => {
                    if self.eval_int(l, slots, locals, fault, ctx) == 0 {
                        0
                    } else {
                        i32::from(self.eval_int(r, slots, locals, fault, ctx) != 0)
                    }
                }
                MBinOp::Or => {
                    if self.eval_int(l, slots, locals, fault, ctx) != 0 {
                        1
                    } else {
                        i32::from(self.eval_int(r, slots, locals, fault, ctx) != 0)
                    }
                }
                MBinOp::Implies => {
                    if self.eval_int(l, slots, locals, fault, ctx) == 0 {
                        1
                    } else {
                        i32::from(self.eval_int(r, slots, locals, fault, ctx) != 0)
                    }
                }
                _ => {
                    let a = self.eval_int(l, slots, locals, fault, ctx);
                    let b = self.eval_int(r, slots, locals, fault, ctx);
                    match op {
                        MBinOp::Add => a.wrapping_add(b),
                        MBinOp::Sub => a.wrapping_sub(b),
                        MBinOp::Mul => a.wrapping_mul(b),
                        MBinOp::Div => {
                            if b == 0 {
                                if fault.is_none() {
                                    *fault = Some(format!("division by zero in {ctx}"));
                                }
                                0
                            } else {
                                a.wrapping_div(b)
                            }
                        }
                        MBinOp::Rem => {
                            if b == 0 {
                                if fault.is_none() {
                                    *fault = Some(format!("modulo by zero in {ctx}"));
                                }
                                0
                            } else {
                                a.wrapping_rem(b)
                            }
                        }
                        MBinOp::BitAnd => a & b,
                        MBinOp::BitOr => a | b,
                        MBinOp::BitXor => a ^ b,
                        MBinOp::Eq => i32::from(a == b),
                        MBinOp::Ne => i32::from(a != b),
                        MBinOp::Lt => i32::from(a < b),
                        MBinOp::Le => i32::from(a <= b),
                        MBinOp::Gt => i32::from(a > b),
                        MBinOp::Ge => i32::from(a >= b),
                        MBinOp::And | MBinOp::Or | MBinOp::Implies => unreachable!(),
                    }
                }
            },
            MExpr::Select(c, t, e) => {
                if self.eval_int(c, slots, locals, fault, ctx) != 0 {
                    self.eval_int(t, slots, locals, fault, ctx)
                } else {
                    self.eval_int(e, slots, locals, fault, ctx)
                }
            }
        }
    }

    fn exec_stmts(
        &self,
        stmts: &[MStmt],
        slots: &mut [i32],
        locals: &mut BTreeMap<String, i32>,
        fault: &mut Option<String>,
        ctx: &str,
    ) {
        for s in stmts {
            if fault.is_some() {
                return;
            }
            match s {
                MStmt::Let { name, val } | MStmt::Var { name, val } => {
                    let v = self.eval_int(val, slots, locals, fault, ctx);
                    locals.insert(name.clone(), v);
                }
                MStmt::SetVar { name, val } => {
                    let v = self.eval_int(val, slots, locals, fault, ctx);
                    locals.insert(name.clone(), v);
                }
                MStmt::SetState { var_idx, val } => {
                    let v = self.eval_int(val, slots, locals, fault, ctx);
                    let meta = &self.vars[*var_idx];
                    if !meta.domain.contains(v) {
                        *fault = Some(format!(
                            "state `{}` assigned out-of-domain value {v} (expected {}..={}) in {ctx}",
                            meta.name, meta.domain.lo, meta.domain.hi
                        ));
                        return;
                    }
                    slots[meta.offset] = v;
                }
                MStmt::SetAt { var_idx, idx, val } => {
                    let i = self.eval_int(idx, slots, locals, fault, ctx);
                    let v = self.eval_int(val, slots, locals, fault, ctx);
                    if fault.is_some() {
                        return;
                    }
                    let meta = &self.vars[*var_idx];
                    if i < 0 || (i as usize) >= meta.len {
                        *fault = Some(format!(
                            "array write out of bounds `{}[{i}]` (len={}) in {ctx}",
                            meta.name, meta.len
                        ));
                        return;
                    }
                    if !meta.domain.contains(v) {
                        *fault = Some(format!(
                            "array `{}[{i}]` assigned out-of-domain value {v} (expected {}..={}) in {ctx}",
                            meta.name, meta.domain.lo, meta.domain.hi
                        ));
                        return;
                    }
                    slots[meta.offset + i as usize] = v;
                }
                MStmt::ResetVolatiles => {
                    self.reset_volatiles_into(slots);
                }
                MStmt::When { cond, body } => {
                    if self.eval_int(cond, slots, locals, fault, ctx) != 0 && fault.is_none() {
                        let saved: Vec<String> = locals.keys().cloned().collect();
                        self.exec_stmts(body, slots, locals, fault, ctx);
                        locals.retain(|k, _| saved.contains(k));
                    }
                }
                MStmt::IfStmt {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.eval_int(cond, slots, locals, fault, ctx);
                    if fault.is_some() {
                        return;
                    }
                    let saved: Vec<String> = locals.keys().cloned().collect();
                    if c != 0 {
                        self.exec_stmts(then_body, slots, locals, fault, ctx);
                    } else {
                        self.exec_stmts(else_body, slots, locals, fault, ctx);
                    }
                    locals.retain(|k, _| saved.contains(k));
                }
                MStmt::For {
                    ivar,
                    start,
                    end,
                    body,
                } => {
                    let lo = self.eval_int(start, slots, locals, fault, ctx);
                    let hi = self.eval_int(end, slots, locals, fault, ctx);
                    if fault.is_some() {
                        return;
                    }
                    if hi > lo && hi.saturating_sub(lo) > MAX_FOR_ITERS {
                        *fault = Some(format!(
                            "for loop `{ivar}` range {lo}..{hi} exceeds MAX_FOR_ITERS ({MAX_FOR_ITERS}) in {ctx}"
                        ));
                        return;
                    }
                    let saved: Vec<String> = locals.keys().cloned().collect();
                    let mut i = lo;
                    while i < hi {
                        locals.insert(ivar.clone(), i);
                        self.exec_stmts(body, slots, locals, fault, ctx);
                        if fault.is_some() {
                            return;
                        }
                        i += 1;
                    }
                    locals.retain(|k, _| saved.contains(k));
                }
            }
        }
    }

    fn check_state_invariants(&self, st: &ModelState) -> Result<(), String> {
        if let Some(ref f) = st.fault {
            return Err(format!("{f} | state: {}", self.format_state(st)));
        }
        let locals = BTreeMap::new();
        for inv in &self.invariants {
            let mut fault = None;
            let ctx = format!("invariant `{}`", inv.name);
            let ok = self.eval_int(&inv.expr, &st.slots, &locals, &mut fault, &ctx);
            if let Some(f) = fault {
                return Err(format!("{f} | state: {}", self.format_state(st)));
            }
            if ok == 0 {
                return Err(format!(
                    "invariant `{}` violated | state: {}",
                    inv.name,
                    self.format_state(st)
                ));
            }
        }
        Ok(())
    }

    fn expand_choices(
        &self,
        step: &StepDef,
        state: &ModelState,
        idx: usize,
        locals: &mut BTreeMap<String, i32>,
        args_desc: &mut Vec<String>,
        out: &mut Vec<(ModelAction, ModelState)>,
    ) {
        if idx == step.choices.len() {
            let mut fault = None;
            let ctx = format!("step `{}`", step.name);
            if let Some(ref g) = step.guard {
                let gv = self.eval_int(g, &state.slots, locals, &mut fault, &ctx);
                if fault.is_none() && gv == 0 {
                    return;
                }
            }
            let mut next_slots = state.slots.to_vec();
            if fault.is_none() {
                if step.is_crash {
                    self.reset_volatiles_into(&mut next_slots);
                }
                let mut step_locals = locals.clone();
                self.exec_stmts(&step.body, &mut next_slots, &mut step_locals, &mut fault, &ctx);
            }
            let label = if args_desc.is_empty() {
                step.name.clone()
            } else {
                format!("{}({})", step.name, args_desc.join(","))
            };
            out.push((
                ModelAction { label },
                ModelState {
                    slots: next_slots.into_boxed_slice(),
                    fault,
                },
            ));
            return;
        }
        let (ref pname, dom) = step.choices[idx];
        for v in dom.lo..=dom.hi {
            locals.insert(pname.clone(), v);
            args_desc.push(format!("{pname}={v}"));
            self.expand_choices(step, state, idx + 1, locals, args_desc, out);
            args_desc.pop();
        }
        locals.remove(pname);
    }
}

impl ProtocolMachine for CompiledStateModel {
    type State = ModelState;
    type Action = ModelAction;

    fn initial_states(&self) -> Vec<Self::State> {
        vec![ModelState {
            slots: self.init_slots.clone().into_boxed_slice(),
            fault: None,
        }]
    }

    fn next_states(&self, state: &Self::State) -> Vec<(Self::Action, Self::State)> {
        if state.fault.is_some() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut locals = BTreeMap::new();
        let mut args_desc = Vec::new();
        for step in &self.steps {
            self.expand_choices(step, state, 0, &mut locals, &mut args_desc, &mut out);
        }
        out
    }

    fn check_initial(&self, state: &Self::State) -> Result<(), String> {
        self.check_state_invariants(state)
    }

    fn check_invariant(
        &self,
        _prev: &Self::State,
        _action: &Self::Action,
        next: &Self::State,
    ) -> Result<(), String> {
        self.check_state_invariants(next)
    }

    fn allows_terminal(&self, _state: &Self::State) -> bool {
        true
    }
}

pub fn check_state_model(
    model: &CompiledStateModel,
) -> Result<ProtocolReport, ProtocolViolation<ModelState, ModelAction>> {
    check_protocol(model, model.max_states)
}

pub fn format_model_violation(v: &ProtocolViolation<ModelState, ModelAction>) -> String {
    match v {
        ProtocolViolation::InvariantFailed {
            reason, trace, ..
        } => {
            let steps: Vec<&str> = trace.iter().map(|a| a.label.as_str()).collect();
            format!(
                "{reason} | trace (len={}): [{}]",
                steps.len(),
                steps.join(" -> ")
            )
        }
        ProtocolViolation::Deadlock { trace, .. } => {
            let steps: Vec<&str> = trace.iter().map(|a| a.label.as_str()).collect();
            format!("deadlock | trace (len={}): [{}]", steps.len(), steps.join(" -> "))
        }
        ProtocolViolation::StateLimitExceeded { limit } => {
            format!("state limit exceeded ({limit})")
        }
    }
}

struct ParserEnv {
    consts: BTreeMap<String, i32>,
    enums: BTreeMap<String, ModelDomain>,
    vars: Vec<ModelVarMeta>,
    var_idx: BTreeMap<String, usize>,
}

impl ParserEnv {
    fn resolve_int(&self, s: &Sexp, ctx: &str) -> Result<i32, String> {
        let a = s.as_atom()?;
        if a == "true" {
            return Ok(1);
        }
        if a == "false" {
            return Ok(0);
        }
        if let Some(&v) = self.consts.get(a) {
            return Ok(v);
        }
        let raw = parse_int_literal_i128(a)
            .ok_or_else(|| s.err(format!("expected integer or const in {ctx}, got `{a}`")))?;
        i32::try_from(raw).map_err(|_| s.err(format!("integer `{raw}` out of i32 range in {ctx}")))
    }

    fn parse_domain(&self, s: &Sexp, ctx: &str) -> Result<ModelDomain, String> {
        if let Ok(a) = s.as_atom() {
            if a == "bool" {
                return Ok(ModelDomain { lo: 0, hi: 1 });
            }
            if let Some(&d) = self.enums.get(a) {
                return Ok(d);
            }
            return Err(s.err(format!("unknown domain `{a}` in {ctx}")));
        }
        let items = s.as_list()?;
        let head = items
            .first()
            .ok_or_else(|| s.err(format!("empty domain in {ctx}")))?
            .as_atom()?;
        match head {
            "range" => {
                if items.len() != 3 {
                    return Err(s.err("expected `(range <lo> <hi>)`"));
                }
                let lo = self.resolve_int(&items[1], ctx)?;
                let hi = self.resolve_int(&items[2], ctx)?;
                if lo > hi {
                    return Err(s.err(format!("invalid range {lo}..={hi} in {ctx}")));
                }
                Ok(ModelDomain { lo, hi })
            }
            "enum" => {
                if items.len() != 2 {
                    return Err(s.err("expected `(enum <EnumName>)`"));
                }
                let enm = items[1].as_atom()?;
                self.enums
                    .get(enm)
                    .copied()
                    .ok_or_else(|| items[1].err(format!("unknown enum `{enm}` in {ctx}")))
            }
            other => Err(s.err(format!("unknown domain form `{other}` in {ctx}"))),
        }
    }

    fn parse_expr(
        &self,
        s: &Sexp,
        locals: &BTreeMap<String, bool>,
        ctx: &str,
    ) -> Result<MExpr, String> {
        if let Ok(atom) = s.as_atom() {
            if atom == "true" {
                return Ok(MExpr::Bool(true));
            }
            if atom == "false" {
                return Ok(MExpr::Bool(false));
            }
            if locals.contains_key(atom) {
                return Ok(MExpr::Var(VarRef::Local(atom.to_string())));
            }
            if let Some(&vidx) = self.var_idx.get(atom) {
                let meta = &self.vars[vidx];
                if meta.len != 1 {
                    return Err(s.err(format!(
                        "array state variable `{atom}` must be indexed with `{atom}[i]` in {ctx}"
                    )));
                }
                return Ok(MExpr::Var(VarRef::StateScalar(meta.offset)));
            }
            if let Some(&cv) = self.consts.get(atom) {
                return Ok(MExpr::Int(cv));
            }
            if let Some(iv) = parse_int_literal_i128(atom) {
                let v = i32::try_from(iv)
                    .map_err(|_| s.err(format!("integer `{iv}` out of i32 range in {ctx}")))?;
                return Ok(MExpr::Int(v));
            }
            return Err(s.err(format!("unknown identifier `{atom}` in {ctx}")));
        }
        let items = s.as_list()?;
        let head = items
            .first()
            .ok_or_else(|| s.err(format!("empty expression in {ctx}")))?
            .as_atom()?;
        let args = &items[1..];
        match head {
            "at" | "index" => {
                if args.len() != 2 {
                    return Err(s.err(format!("expected `({head} <arr> <idx>)` in {ctx}")));
                }
                let nm = args[0].as_atom()?;
                let &vidx = self
                    .var_idx
                    .get(nm)
                    .ok_or_else(|| args[0].err(format!("unknown array `{nm}` in {ctx}")))?;
                let meta = &self.vars[vidx];
                if meta.len == 1 {
                    return Err(args[0].err(format!("`{nm}` is a scalar, not an array, in {ctx}")));
                }
                let idx = self.parse_expr(&args[1], locals, ctx)?;
                Ok(MExpr::ArrAt {
                    name: meta.name.clone(),
                    offset: meta.offset,
                    len: meta.len,
                    idx: Box::new(idx),
                })
            }
            "neg" if args.len() == 1 => Ok(MExpr::Neg(Box::new(self.parse_expr(&args[0], locals, ctx)?))),
            "!" | "not" if args.len() == 1 => {
                Ok(MExpr::Not(Box::new(self.parse_expr(&args[0], locals, ctx)?)))
            }
            "select" | "ite" if args.len() == 3 => Ok(MExpr::Select(
                Box::new(self.parse_expr(&args[0], locals, ctx)?),
                Box::new(self.parse_expr(&args[1], locals, ctx)?),
                Box::new(self.parse_expr(&args[2], locals, ctx)?),
            )),
            "-" if args.len() == 1 => Ok(MExpr::Neg(Box::new(self.parse_expr(&args[0], locals, ctx)?))),
            "+" | "-" | "*" | "/" | "%" | "&" | "bit_and" | "|" | "bit_or" | "^" | "bit_xor"
            | "==" | "=" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "and" | "||" | "or"
            | "==>" | "=>" | "implies"
                if args.len() >= 2 =>
            {
                let op = match head {
                    "+" => MBinOp::Add,
                    "-" => MBinOp::Sub,
                    "*" => MBinOp::Mul,
                    "/" => MBinOp::Div,
                    "%" => MBinOp::Rem,
                    "&" | "bit_and" => MBinOp::BitAnd,
                    "|" | "bit_or" => MBinOp::BitOr,
                    "^" | "bit_xor" => MBinOp::BitXor,
                    "==" | "=" => MBinOp::Eq,
                    "!=" => MBinOp::Ne,
                    "<" => MBinOp::Lt,
                    "<=" => MBinOp::Le,
                    ">" => MBinOp::Gt,
                    ">=" => MBinOp::Ge,
                    "&&" | "and" => MBinOp::And,
                    "||" | "or" => MBinOp::Or,
                    "==>" | "=>" | "implies" => MBinOp::Implies,
                    _ => unreachable!(),
                };
                if args.len() > 2 && !matches!(op, MBinOp::And | MBinOp::Or) {
                    return Err(s.err(format!("operator `{head}` expects 2 arguments in {ctx}")));
                }
                let mut acc = self.parse_expr(&args[0], locals, ctx)?;
                for a in &args[1..] {
                    let rhs = self.parse_expr(a, locals, ctx)?;
                    acc = MExpr::BinOp(op, Box::new(acc), Box::new(rhs));
                }
                Ok(acc)
            }
            other => Err(s.err(format!("unknown expression operator `{other}` in {ctx}"))),
        }
    }

    fn parse_stmts(
        &self,
        nodes: &[Sexp],
        locals: &mut BTreeMap<String, bool>,
        ctx: &str,
    ) -> Result<Vec<MStmt>, String> {
        let mut out = Vec::with_capacity(nodes.len());
        for node in nodes {
            let items = node.as_list()?;
            let head = items
                .first()
                .ok_or_else(|| node.err(format!("empty statement in {ctx}")))?
                .as_atom()?;
            let args = &items[1..];
            match head {
                "let" | "var" => {
                    let is_mut = head == "var";
                    if args.len() != 2 {
                        return Err(node.err(format!("expected `({head} <name> <expr>)` in {ctx}")));
                    }
                    let nm = args[0].as_atom()?.to_string();
                    let val = self.parse_expr(&args[1], locals, ctx)?;
                    locals.insert(nm.clone(), is_mut);
                    out.push(if is_mut {
                        MStmt::Var { name: nm, val }
                    } else {
                        MStmt::Let { name: nm, val }
                    });
                }
                "set_var" => {
                    if args.len() != 2 {
                        return Err(node.err(format!("expected `(set_var <name> <expr>)` in {ctx}")));
                    }
                    let nm = args[0].as_atom()?.to_string();
                    match locals.get(&nm) {
                        Some(true) => {}
                        Some(false) => {
                            return Err(args[0].err(format!(
                                "cannot `set_var` immutable binding `{nm}` (use `var`) in {ctx}"
                            )));
                        }
                        None => {
                            return Err(args[0].err(format!("unknown local `{nm}` in {ctx}")));
                        }
                    }
                    let val = self.parse_expr(&args[1], locals, ctx)?;
                    out.push(MStmt::SetVar { name: nm, val });
                }
                "set" => {
                    if args.len() != 2 {
                        return Err(node.err(format!("expected `(set <state_var> <expr>)` in {ctx}")));
                    }
                    let nm = args[0].as_atom()?;
                    let &vidx = self
                        .var_idx
                        .get(nm)
                        .ok_or_else(|| args[0].err(format!("unknown state var `{nm}` in {ctx}")))?;
                    if self.vars[vidx].len != 1 {
                        return Err(args[0].err(format!(
                            "`{nm}` is an array; use `(set_at {nm} <idx> <val>)` in {ctx}"
                        )));
                    }
                    let val = self.parse_expr(&args[1], locals, ctx)?;
                    out.push(MStmt::SetState { var_idx: vidx, val });
                }
                "set_at" => {
                    if args.len() != 3 {
                        return Err(
                            node.err(format!("expected `(set_at <arr> <idx> <val>)` in {ctx}"))
                        );
                    }
                    let nm = args[0].as_atom()?;
                    let &vidx = self
                        .var_idx
                        .get(nm)
                        .ok_or_else(|| args[0].err(format!("unknown state array `{nm}` in {ctx}")))?;
                    if self.vars[vidx].len == 1 {
                        return Err(args[0].err(format!(
                            "`{nm}` is a scalar; use `(set {nm} <val>)` in {ctx}"
                        )));
                    }
                    let idx = self.parse_expr(&args[1], locals, ctx)?;
                    let val = self.parse_expr(&args[2], locals, ctx)?;
                    out.push(MStmt::SetAt {
                        var_idx: vidx,
                        idx,
                        val,
                    });
                }
                "reset_volatiles" => {
                    if !args.is_empty() {
                        return Err(node.err("`(reset_volatiles)` takes no arguments"));
                    }
                    out.push(MStmt::ResetVolatiles);
                }
                "when" => {
                    if args.len() < 2 {
                        return Err(node.err(format!("expected `(when <cond> <stmts...>)` in {ctx}")));
                    }
                    let cond = self.parse_expr(&args[0], locals, ctx)?;
                    let mut inner = locals.clone();
                    let body = self.parse_stmts(&args[1..], &mut inner, ctx)?;
                    out.push(MStmt::When { cond, body });
                }
                "if_stmt" => {
                    if args.len() != 3 {
                        return Err(node.err(format!(
                            "expected `(if_stmt <cond> (then <stmts...>) (else <stmts...>))` in {ctx}"
                        )));
                    }
                    let cond = self.parse_expr(&args[0], locals, ctx)?;
                    let tl = args[1].expect_tagged_list("then")?;
                    let el = args[2].expect_tagged_list("else")?;
                    let mut t_loc = locals.clone();
                    let mut e_loc = locals.clone();
                    let then_body = self.parse_stmts(tl, &mut t_loc, ctx)?;
                    let else_body = self.parse_stmts(el, &mut e_loc, ctx)?;
                    out.push(MStmt::IfStmt {
                        cond,
                        then_body,
                        else_body,
                    });
                }
                "for" => {
                    if args.len() < 4 {
                        return Err(node.err(format!(
                            "expected `(for <ivar> <start> <end> <stmts...>)` in {ctx}"
                        )));
                    }
                    let ivar = args[0].as_atom()?.to_string();
                    let start = self.parse_expr(&args[1], locals, ctx)?;
                    let end = self.parse_expr(&args[2], locals, ctx)?;
                    let mut inner = locals.clone();
                    inner.insert(ivar.clone(), false);
                    let body = self.parse_stmts(&args[3..], &mut inner, ctx)?;
                    out.push(MStmt::For {
                        ivar,
                        start,
                        end,
                        body,
                    });
                }
                other => return Err(node.err(format!("unknown model statement `{other}` in {ctx}"))),
            }
        }
        Ok(out)
    }
}

pub fn load_state_model_from_path(path: &Path) -> Result<CompiledStateModel, String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed to read model `{}`: {e}", path.display()))?;
    parse_state_model(&src).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_state_model(src: &str) -> Result<CompiledStateModel, String> {
    let root = parse_sexp_single(src)?;
    let body = root.expect_tagged_list("state_model")?;
    let Some(name_n) = body.first() else {
        return Err(root.err("expected `(state_model <name> ...)`"));
    };
    let name = name_n.as_atom()?.to_string();
    let mut max_states = DEFAULT_MAX_STATES;
    let mut env = ParserEnv {
        consts: BTreeMap::new(),
        enums: BTreeMap::new(),
        vars: Vec::new(),
        var_idx: BTreeMap::new(),
    };
    let mut init_slots = Vec::new();
    let mut raw_steps: Vec<(bool, &Sexp, &[Sexp])> = Vec::new();
    let mut raw_invs: Vec<(&Sexp, &[Sexp])> = Vec::new();
    let mut declared_consts: Vec<(String, i32)> = Vec::new();
    let mut declared_enums: Vec<(String, Vec<String>)> = Vec::new();

    for clause in &body[1..] {
        let items = clause.as_list()?;
        let tag = items
            .first()
            .ok_or_else(|| clause.err("empty clause in `(state_model ...)`"))?
            .as_atom()?;
        let args = &items[1..];
        match tag {
            "max_states" => {
                if args.len() != 1 {
                    return Err(clause.err("expected `(max_states <N>)`"));
                }
                let n = env.resolve_int(&args[0], "max_states")?;
                if n < 1 || (n as usize) > HARD_MAX_STATES {
                    return Err(args[0].err(format!(
                        "`max_states` ({n}) must be in 1..={HARD_MAX_STATES}"
                    )));
                }
                max_states = n as usize;
            }
            "const" => {
                if args.len() != 2 {
                    return Err(clause.err("expected `(const <NAME> <val>)`"));
                }
                let cname = args[0].as_atom()?.to_string();
                let val = env.resolve_int(&args[1], &format!("const `{cname}`"))?;
                if env.consts.contains_key(&cname) || env.var_idx.contains_key(&cname) {
                    return Err(args[0].err(format!("duplicate identifier `{cname}`")));
                }
                env.consts.insert(cname.clone(), val);
                declared_consts.push((cname, val));
            }
            "enum" => {
                if args.len() != 2 {
                    return Err(clause.err("expected `(enum <Name> (<V0> <V1> ...))`"));
                }
                let ename = args[0].as_atom()?.to_string();
                let variants = args[1].as_list()?;
                if variants.is_empty() {
                    return Err(args[1].err(format!("enum `{ename}` must have at least 1 variant")));
                }
                let mut variant_names = Vec::with_capacity(variants.len());
                for (i, vn) in variants.iter().enumerate() {
                    let vname = vn.as_atom()?.to_string();
                    if env.consts.contains_key(&vname) {
                        return Err(vn.err(format!("duplicate enum variant `{vname}`")));
                    }
                    env.consts.insert(vname.clone(), i as i32);
                    variant_names.push(vname);
                }
                env.enums.insert(
                    ename.clone(),
                    ModelDomain {
                        lo: 0,
                        hi: (variants.len() - 1) as i32,
                    },
                );
                declared_enums.push((ename, variant_names));
            }
            "durable" | "volatile" => {
                if args.len() != 3 {
                    return Err(clause.err(format!(
                        "expected `({tag} <name> <domain> (init <val>))`"
                    )));
                }
                let vname = args[0].as_atom()?.to_string();
                if env.var_idx.contains_key(&vname) || env.consts.contains_key(&vname) {
                    return Err(args[0].err(format!("duplicate identifier `{vname}`")));
                }
                let dom = env.parse_domain(&args[1], &format!("{tag} `{vname}`"))?;
                let init_l = args[2].expect_tagged_list("init")?;
                if init_l.len() != 1 {
                    return Err(args[2].err("expected `(init <val>)`"));
                }
                let init = env.resolve_int(&init_l[0], &format!("init of `{vname}`"))?;
                if !dom.contains(init) {
                    return Err(init_l[0].err(format!(
                        "init {init} outside domain {}..={} for `{vname}`",
                        dom.lo, dom.hi
                    )));
                }
                let offset = init_slots.len();
                init_slots.push(init);
                let idx = env.vars.len();
                env.vars.push(ModelVarMeta {
                    name: vname.clone(),
                    offset,
                    len: 1,
                    domain: dom,
                    is_durable: tag == "durable",
                    init,
                });
                env.var_idx.insert(vname, idx);
            }
            "durable_array" | "volatile_array" => {
                if args.len() != 4 {
                    return Err(clause.err(format!(
                        "expected `({tag} <name> (len <N>) <domain> (init <val>))`"
                    )));
                }
                let vname = args[0].as_atom()?.to_string();
                if env.var_idx.contains_key(&vname) || env.consts.contains_key(&vname) {
                    return Err(args[0].err(format!("duplicate identifier `{vname}`")));
                }
                let len_l = args[1].expect_tagged_list("len")?;
                if len_l.len() != 1 {
                    return Err(args[1].err("expected `(len <N>)`"));
                }
                let len_i = env.resolve_int(&len_l[0], &format!("len of `{vname}`"))?;
                if len_i < 1 || (len_i as usize) > MAX_ARRAY_LEN {
                    return Err(len_l[0].err(format!(
                        "`len` ({len_i}) for `{vname}` must be in 1..={MAX_ARRAY_LEN}"
                    )));
                }
                let len = len_i as usize;
                let dom = env.parse_domain(&args[2], &format!("{tag} `{vname}`"))?;
                let init_l = args[3].expect_tagged_list("init")?;
                if init_l.len() != 1 {
                    return Err(args[3].err("expected `(init <val>)`"));
                }
                let init = env.resolve_int(&init_l[0], &format!("init of `{vname}`"))?;
                if !dom.contains(init) {
                    return Err(init_l[0].err(format!(
                        "init {init} outside domain {}..={} for `{vname}`",
                        dom.lo, dom.hi
                    )));
                }
                let offset = init_slots.len();
                for _ in 0..len {
                    init_slots.push(init);
                }
                let idx = env.vars.len();
                env.vars.push(ModelVarMeta {
                    name: vname.clone(),
                    offset,
                    len,
                    domain: dom,
                    is_durable: tag == "durable_array",
                    init,
                });
                env.var_idx.insert(vname, idx);
            }
            "step" => raw_steps.push((false, clause, args)),
            "crash_step" => raw_steps.push((true, clause, args)),
            "invariant" => raw_invs.push((clause, args)),
            other => {
                return Err(clause.err(format!("unknown clause `{other}` in `state_model`")));
            }
        }
    }

    if raw_steps.is_empty() {
        return Err(root.err("`state_model` requires at least one `(step ...)` or `(crash_step ...)`"));
    }

    let mut steps = Vec::with_capacity(raw_steps.len());
    for (is_crash, clause, args) in raw_steps {
        let Some(sname_n) = args.first() else {
            return Err(clause.err("expected step name"));
        };
        let sname = sname_n.as_atom()?.to_string();
        let ctx = format!("step `{sname}`");
        let mut choices = Vec::new();
        let mut guard = None;
        let mut body_nodes = Vec::new();
        let mut locals = BTreeMap::new();
        let mut prod = 1usize;

        for sub in &args[1..] {
            let sl = sub.as_list()?;
            let head = sl
                .first()
                .ok_or_else(|| sub.err(format!("empty form in {ctx}")))?
                .as_atom()?;
            match head {
                "choose" => {
                    for pair in &sl[1..] {
                        let pl = pair.as_list()?;
                        if pl.len() != 2 {
                            return Err(pair.err("expected `(<param> <domain>)` in `(choose ...)`"));
                        }
                        let pname = pl[0].as_atom()?.to_string();
                        if locals.contains_key(&pname) {
                            return Err(pl[0].err(format!("duplicate choice param `{pname}`")));
                        }
                        let dom = env.parse_domain(&pl[1], &ctx)?;
                        prod = prod.saturating_mul(dom.cardinality());
                        if prod > MAX_CHOICES_PER_STEP {
                            return Err(sub.err(format!(
                                "`(choose ...)` cartesian product in {ctx} exceeds {MAX_CHOICES_PER_STEP}"
                            )));
                        }
                        locals.insert(pname.clone(), false);
                        choices.push((pname, dom));
                    }
                }
                "guard" => {
                    if sl.len() != 2 {
                        return Err(sub.err("expected `(guard <bool_expr>)`"));
                    }
                    if guard.is_some() {
                        return Err(sub.err(format!("duplicate `(guard ...)` in {ctx}")));
                    }
                    guard = Some(env.parse_expr(&sl[1], &locals, &ctx)?);
                }
                _ => body_nodes.push(sub.clone()),
            }
        }
        let body = env.parse_stmts(&body_nodes, &mut locals, &ctx)?;
        steps.push(StepDef {
            name: sname,
            is_crash,
            choices,
            guard,
            body,
        });
    }

    let mut invariants = Vec::with_capacity(raw_invs.len());
    for (clause, args) in raw_invs {
        if args.len() != 2 {
            return Err(clause.err("expected `(invariant <name> <bool_expr>)`"));
        }
        let iname = args[0].as_atom()?.to_string();
        let empty = BTreeMap::new();
        let expr = env.parse_expr(&args[1], &empty, &format!("invariant `{iname}`"))?;
        invariants.push(InvDef { name: iname, expr });
    }

    Ok(CompiledStateModel {
        name,
        max_states,
        consts: declared_consts,
        enums: declared_enums,
        vars: env.vars,
        init_slots,
        steps,
        invariants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const KV_RECOVERY_MODEL: &str =
        include_str!("../../../examples/erminea_kv/spec/kv_recovery.model.ermn");

    #[test]
    fn kv_recovery_model_passes_exhaustive_bfs() {
        let model = parse_state_model(KV_RECOVERY_MODEL).expect("parse kv_recovery model");
        let rep = check_state_model(&model).expect("kv_recovery model should pass BFS");
        assert!(rep.reachable_states > 1_000, "unexpectedly small state space: {rep:?}");
        assert!(rep.transitions_checked > rep.reachable_states);
    }

    #[test]
    fn kv_recovery_model_catches_steal_bug_a_bug_b_and_bug_d() {
        // 1. STEAL-without-UNDO: uncommitted put writes directly to durable disk_val
        let steal = KV_RECOVERY_MODEL.replace(
            "(set stage_val v)\n    (set stage_lsn next_lsn)",
            "(set disk_val v)\n    (set disk_lsn next_lsn)\n    (set stage_val v)\n    (set stage_lsn next_lsn)",
        );
        assert_ne!(steal, KV_RECOVERY_MODEL);
        let m_steal = parse_state_model(&steal).expect("parse steal");
        let v_steal = check_state_model(&m_steal).expect_err("STEAL must fail");
        let msg_steal = format_model_violation(&v_steal);
        assert!(
            msg_steal.contains("power_loss") || msg_steal.contains("abort"),
            "got: {msg_steal}"
        );

        // 2. Bug A: stray empty-commit accepted when has_pending == 1 (simulated by dropping valid_empty check)
        //    More directly: inject a torn empty-commit WAL bug where commit with val=0 drops pending ops,
        //    AND inject Bug A model where mount ignores committed empty tx when advancing next_lsn.
        let bug_a_model = r#"
(state_model bug_a_empty_tx
  (const OP_PUT 1)
  (const OP_COMMIT 2)
  (enum Phase (Idle Crashed))
  (durable wal_len (range 0 2) (init 0))
  (durable_array wal_op (len 2) (range 0 2) (init 0))
  (durable_array wal_tx (len 2) (range 0 2) (init 0))
  (durable oracle_committed_empty bool (init false))
  (volatile phase Phase (init Idle))
  (volatile committed_len (range 0 2) (init 0))
  (step commit_empty
    (guard { phase == Idle && wal_len == 0 })
    (set_at wal_op 0 OP_COMMIT)
    (set_at wal_tx 0 1)
    (set wal_len 1)
    (set oracle_committed_empty true)
    (set committed_len 1))
  (crash_step power_loss (set phase Crashed))
  (step mount_bug_a
    (guard { phase == Crashed })
    (var pending_cnt 0)
    (var c_end 0)
    (for i 0 wal_len
      (when { wal_op[i] == OP_COMMIT && pending_cnt > 0 }
        (set_var c_end { i + 1 })
        (set_var pending_cnt 0)))
    (set wal_len c_end)
    (set committed_len c_end)
    (set phase Idle))
  (invariant empty_commit_survives { (phase == Idle && oracle_committed_empty) ==> wal_len >= 1 }))
"#;
        let m_a = parse_state_model(bug_a_model).expect("parse bug_a");
        let v_a = check_state_model(&m_a).expect_err("Bug A must fail");
        assert!(format_model_violation(&v_a).contains("empty_commit_survives"));

        // 3. Bug B: mount replays committed WAL without `pending_lsn > stage_lsn` guard
        //    onto a dirty page containing a newer committed value.
        let bug_b_model = r#"
(state_model bug_b_no_page_lsn_guard
  (enum Phase (Idle Crashed))
  (durable disk_val (range 0 2) (init 0))
  (durable disk_lsn (range 0 3) (init 0))
  (durable wal_val (range 0 2) (init 0))
  (durable wal_lsn (range 0 3) (init 0))
  (durable oracle_val (range 0 2) (init 0))
  (volatile phase Phase (init Idle))
  (volatile stage_val (range 0 2) (init 0))
  (step commit_tx1
    (guard { phase == Idle && oracle_val == 0 })
    (set wal_val 1) (set wal_lsn 1)
    (set disk_val 1) (set disk_lsn 1)
    (set stage_val 1) (set oracle_val 1))
  (step commit_tx2_newer_on_disk
    (guard { phase == Idle && oracle_val == 1 })
    (set disk_val 2) (set disk_lsn 2)
    (set stage_val 2) (set oracle_val 2))
  (crash_step power_loss (set phase Crashed))
  (step mount_no_lsn_guard
    (guard { phase == Crashed })
    (set stage_val disk_val)
    (when { wal_lsn > 0 }
      (set stage_val wal_val))
    (set phase Idle))
  (invariant replay_preserves_newer { phase == Idle ==> stage_val == oracle_val }))
"#;
        let m_b = parse_state_model(bug_b_model).expect("parse bug_b");
        let v_b = check_state_model(&m_b).expect_err("Bug B must fail");
        assert!(format_model_violation(&v_b).contains("replay_preserves_newer"));

        // 4. Bug D: accepting a stray/mismatched COMMIT (dropping `tx == pending_tx`)
        let bug_d_model = r#"
(state_model bug_d_stray_commit
  (const OP_PUT 1)
  (const OP_COMMIT 2)
  (enum Phase (Idle Crashed))
  (durable wal_len (range 0 2) (init 0))
  (durable_array wal_op (len 2) (range 0 2) (init 0))
  (durable_array wal_tx (len 2) (range 0 2) (init 0))
  (durable_array wal_val (len 2) (range 0 2) (init 0))
  (durable oracle_val (range 0 2) (init 0))
  (volatile phase Phase (init Idle))
  (volatile stage_val (range 0 2) (init 0))
  (step inject_uncommitted_and_stray_commit
    (guard { phase == Idle && wal_len == 0 })
    (set_at wal_op 0 OP_PUT) (set_at wal_tx 0 1) (set_at wal_val 0 2)
    (set_at wal_op 1 OP_COMMIT) (set_at wal_tx 1 2) (set_at wal_val 1 1)
    (set wal_len 2))
  (crash_step power_loss (set phase Crashed))
  (step mount_bug_d
    (guard { phase == Crashed })
    (var p_val 0)
    (for i 0 wal_len
      (when { wal_op[i] == OP_PUT } (set_var p_val { wal_val[i] }))
      (when { wal_op[i] == OP_COMMIT } (set stage_val p_val)))
    (set phase Idle))
  (invariant stray_commit_rejected { phase == Idle ==> stage_val == oracle_val }))
"#;
        let m_d = parse_state_model(bug_d_model).expect("parse bug_d");
        let v_d = check_state_model(&m_d).expect_err("Bug D must fail");
        assert!(format_model_violation(&v_d).contains("stray_commit_rejected"));
    }
}
