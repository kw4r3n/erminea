//! `erminea-spec`: Pure executable specification AST, S-expression parser, typed reference
//! interpreter, floating-point equivalence contracts, and BFS protocol model checker.

pub mod action;
pub mod ast;
pub mod fmt;
pub mod host_proc;
pub mod host_proto;
pub mod interp;
pub mod json;
pub(crate) mod scalar_parse;
pub mod sexp;

pub use action::{
    infer_action_expr_type, init_spec_state, parse_action_expr, parse_action_expr_with_consts,
    run_spec_action_typed, validate_spec_actions, ActionExpr, ActionParam, ActionSpec, ActionVal,
    ActionVerifyTier, ColMutation, InvariantSpec, StateMutation, StateVarSpec,
};
pub use ast::{
    expand_spec_sexp_from_path, parse_expr, parse_spec_sexp, parse_spec_sexp_from_path,
    BinIntOp, ColDomain, ColumnSpec, CompactSpec, DeclarativeProtocolSpec, Expr,
    KernelSpec, LogicOp, LookupMode, ParamSpec, PipelineSpec, ProtocolPred, ProtocolValExpr,
    ReduceOp, RelOp, ScalarType, ScanMode, ScanSpec, SpecModule, Stencil2dSpec, StencilAxis,
    StencilBorder, StencilVarInit, TableSpec,
};
pub use fmt::fmt_ermn_source;
pub use interp::{
    eval_exp2_poly_f32, eval_exp_neg_poly_f32, eval_log2_poly_f32, eval_lookup_index,
    run_spec_kernel_multi_reduce_typed, run_spec_kernel_typed, run_spec_kernel_typed_with_params,
    run_spec_pipeline_typed, synthesize_typed_columns, ColBuffer, EXP2_P6_COEFFS,
    EXP_NEG_LOG2E, EXP_NEG_P5_COEFFS, LOG2_MIN_NORM, LOG2_P7_COEFFS, LOG2_SQRT2_MANT_BITS,
};
pub use json::{parse_json, to_json_compact};
pub use sexp::{parse_int_literal_i128, parse_sexp_many, parse_sexp_single, Sexp, Span};

use std::collections::{HashSet, VecDeque};
use std::fmt::Debug;
use std::hash::Hash;

/// Floating-point and bitwise equivalence policy between `Spec` and `Schedule IR`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EquivalencePolicy {
    /// Exact bit-for-bit equality (integers, masks, state transitions).
    ExactBits,
    /// Bounded ULP tolerance for SIMD/GPU transcendental approximations.
    MaxUlp { max_ulp: u32, forbid_nan_inf: bool },
    /// Bounded absolute error for parallel associative tree-reductions.
    MaxAbsErr {
        max_abs_err: f64,
        forbid_nan_inf: bool,
    },
}

/// Finite-state protocol machine trait checked exhaustively via explicit-state BFS.
pub trait ProtocolMachine {
    type State: Clone + Eq + Hash + Debug;
    type Action: Clone + Debug;

    fn initial_states(&self) -> Vec<Self::State>;
    fn next_states(&self, state: &Self::State) -> Vec<(Self::Action, Self::State)>;
    fn check_invariant(
        &self,
        prev: &Self::State,
        action: &Self::Action,
        next: &Self::State,
    ) -> Result<(), String>;

    fn check_initial(&self, _state: &Self::State) -> Result<(), String> {
        Ok(())
    }

    fn allows_terminal(&self, _state: &Self::State) -> bool {
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolReport {
    pub reachable_states: usize,
    pub transitions_checked: usize,
}

impl_struct_to_json!(ProtocolReport { reachable_states, transitions_checked });

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolViolation<S, A> {
    InvariantFailed {
        reason: String,
        trace: Vec<A>,
        final_state: S,
    },
    Deadlock {
        trace: Vec<A>,
        deadlocked_state: S,
    },
    StateLimitExceeded {
        limit: usize,
    },
}

/// Explores all reachable interleavings up to `max_states` using BFS so any
/// counterexample trace is guaranteed to be shortest-length.
pub fn check_protocol<M: ProtocolMachine>(
    machine: &M,
    max_states: usize,
) -> Result<ProtocolReport, ProtocolViolation<M::State, M::Action>> {
    let mut visited: HashSet<M::State> = HashSet::new();
    let mut queue: VecDeque<(M::State, Vec<M::Action>)> = VecDeque::new();
    let mut transitions_checked = 0usize;

    for init in machine.initial_states() {
        if let Err(reason) = machine.check_initial(&init) {
            return Err(ProtocolViolation::InvariantFailed {
                reason,
                trace: Vec::new(),
                final_state: init,
            });
        }
        if visited.insert(init.clone()) {
            queue.push_back((init, Vec::new()));
        }
    }

    while let Some((state, trace)) = queue.pop_front() {
        if visited.len() > max_states {
            return Err(ProtocolViolation::StateLimitExceeded { limit: max_states });
        }

        let successors = machine.next_states(&state);
        if successors.is_empty() && !machine.allows_terminal(&state) {
            return Err(ProtocolViolation::Deadlock {
                trace,
                deadlocked_state: state,
            });
        }

        for (action, next) in successors {
            transitions_checked += 1;
            let mut next_trace = trace.clone();
            next_trace.push(action.clone());

            if let Err(reason) = machine.check_invariant(&state, &action, &next) {
                return Err(ProtocolViolation::InvariantFailed {
                    reason,
                    trace: next_trace,
                    final_state: next,
                });
            }

            if visited.insert(next.clone()) {
                queue.push_back((next, next_trace));
            }
        }
    }

    Ok(ProtocolReport {
        reachable_states: visited.len(),
        transitions_checked,
    })
}

/// Reference N-slot non-blocking RT CPU <-> Async GPU offload protocol with epoch cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotStatus {
    Free,
    GpuInFlight { epoch: u8 },
    Ready { epoch: u8 },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AsyncGpuProtocolState {
    pub current_epoch: u8,
    pub slots: Vec<SlotStatus>,
    pub last_mixed_epoch: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsyncGpuAction {
    SubmitToGpu { slot: usize },
    GpuComplete { slot: usize },
    RtPollAndMix { slot: usize },
    ChangeSampleRate,
}

pub struct AsyncGpuConvolverSpec {
    pub num_slots: usize,
    pub enforce_epoch_guard: bool,
    pub max_epoch: u8,
    pub always: Vec<ProtocolPred>,
    pub never: Vec<ProtocolPred>,
}

impl AsyncGpuConvolverSpec {
    pub fn from_declarative(d: &DeclarativeProtocolSpec) -> Self {
        Self {
            num_slots: d.slots,
            enforce_epoch_guard: d.enforce_epoch_guard,
            max_epoch: d.max_epoch,
            always: d.always.clone(),
            never: d.never.clone(),
        }
    }

    fn eval_proto_val(s: &AsyncGpuProtocolState, v: &ProtocolValExpr) -> Option<i64> {
        match v {
            ProtocolValExpr::MixedSlotEpoch => s.last_mixed_epoch.map(|e| e as i64),
            ProtocolValExpr::ActiveEpoch => Some(s.current_epoch as i64),
            ProtocolValExpr::StaleSentinel => s
                .last_mixed_epoch
                .filter(|&e| e < s.current_epoch)
                .map(|e| e as i64)
                .or(Some(-1)),
            ProtocolValExpr::FreeSlots => Some(
                s.slots
                    .iter()
                    .filter(|st| matches!(st, SlotStatus::Free))
                    .count() as i64,
            ),
            ProtocolValExpr::InFlightSlots => Some(
                s.slots
                    .iter()
                    .filter(|st| matches!(st, SlotStatus::GpuInFlight { .. }))
                    .count() as i64,
            ),
            ProtocolValExpr::ReadySlots => Some(
                s.slots
                    .iter()
                    .filter(|st| matches!(st, SlotStatus::Ready { .. }))
                    .count() as i64,
            ),
            ProtocolValExpr::IntLit(i) => Some(*i),
        }
    }

    fn eval_proto_pred(s: &AsyncGpuProtocolState, p: &ProtocolPred) -> bool {
        match p {
            ProtocolPred::True => true,
            ProtocolPred::False => false,
            ProtocolPred::Not(inner) => !Self::eval_proto_pred(s, inner),
            ProtocolPred::And(ps) => ps.iter().all(|c| Self::eval_proto_pred(s, c)),
            ProtocolPred::Or(ps) => ps.iter().any(|c| Self::eval_proto_pred(s, c)),
            ProtocolPred::Implies(a, b) => {
                !Self::eval_proto_pred(s, a) || Self::eval_proto_pred(s, b)
            }
            ProtocolPred::Cmp(op, lhs, rhs) => {
                let (Some(lv), Some(rv)) = (Self::eval_proto_val(s, lhs), Self::eval_proto_val(s, rhs))
                else {
                    return false;
                };
                match op {
                    RelOp::Eq => lv == rv,
                    RelOp::Ne => lv != rv,
                    RelOp::Lt => lv < rv,
                    RelOp::Le => lv <= rv,
                    RelOp::Gt => lv > rv,
                    RelOp::Ge => lv >= rv,
                }
            }
        }
    }
}

impl ProtocolMachine for AsyncGpuConvolverSpec {
    type State = AsyncGpuProtocolState;
    type Action = AsyncGpuAction;

    fn initial_states(&self) -> Vec<Self::State> {
        vec![AsyncGpuProtocolState {
            current_epoch: 0,
            slots: vec![SlotStatus::Free; self.num_slots.max(1)],
            last_mixed_epoch: None,
        }]
    }

    fn next_states(&self, s: &Self::State) -> Vec<(Self::Action, Self::State)> {
        let mut out = Vec::new();

        if s.current_epoch < self.max_epoch {
            let mut next = s.clone();
            next.current_epoch += 1;
            next.last_mixed_epoch = None;
            out.push((AsyncGpuAction::ChangeSampleRate, next));
        }

        for slot in 0..s.slots.len() {
            match s.slots[slot] {
                SlotStatus::Free => {
                    let mut next = s.clone();
                    next.slots[slot] = SlotStatus::GpuInFlight {
                        epoch: s.current_epoch,
                    };
                    next.last_mixed_epoch = None;
                    out.push((AsyncGpuAction::SubmitToGpu { slot }, next));
                }
                SlotStatus::GpuInFlight { epoch } => {
                    let mut next = s.clone();
                    next.slots[slot] = SlotStatus::Ready { epoch };
                    next.last_mixed_epoch = None;
                    out.push((AsyncGpuAction::GpuComplete { slot }, next));
                }
                SlotStatus::Ready { epoch } => {
                    let mut next = s.clone();
                    let should_mix = !self.enforce_epoch_guard || epoch == s.current_epoch;
                    next.last_mixed_epoch = if should_mix { Some(epoch) } else { None };
                    next.slots[slot] = SlotStatus::Free;
                    out.push((AsyncGpuAction::RtPollAndMix { slot }, next));
                }
            }
        }
        out
    }

    fn check_initial(&self, state: &Self::State) -> Result<(), String> {
        self.check_state_preds(state)
    }

    fn check_invariant(
        &self,
        _prev: &Self::State,
        _action: &Self::Action,
        next: &Self::State,
    ) -> Result<(), String> {
        self.check_state_preds(next)
    }
}

impl AsyncGpuConvolverSpec {
    fn check_state_preds(&self, next: &AsyncGpuProtocolState) -> Result<(), String> {
        if let Some(mixed_ep) = next.last_mixed_epoch {
            if mixed_ep != next.current_epoch {
                return Err(format!(
                    "stale GPU buffer from epoch {mixed_ep} mixed into active epoch {}",
                    next.current_epoch
                ));
            }
        }
        for (i, p) in self.always.iter().enumerate() {
            if !Self::eval_proto_pred(next, p) {
                return Err(format!("protocol `(always ...)` clause #{i} violated: {p:?}"));
            }
        }
        for (i, p) in self.never.iter().enumerate() {
            if Self::eval_proto_pred(next, p) {
                return Err(format!("protocol `(never ...)` clause #{i} triggered: {p:?}"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_gpu_protocol_passes_exhaustive_bfs() {
        let spec = AsyncGpuConvolverSpec {
            num_slots: 2,
            enforce_epoch_guard: true,
            max_epoch: 2,
            always: Vec::new(),
            never: Vec::new(),
        };
        let report = check_protocol(&spec, 10_000).expect("guarded protocol must hold");
        assert!(report.reachable_states > 10);
        assert!(report.transitions_checked > 20);
    }

    #[test]
    fn unguarded_gpu_protocol_finds_shortest_stale_epoch_counterexample() {
        let buggy_spec = AsyncGpuConvolverSpec {
            num_slots: 2,
            enforce_epoch_guard: false,
            max_epoch: 2,
            always: Vec::new(),
            never: Vec::new(),
        };
        let err = check_protocol(&buggy_spec, 10_000).expect_err("missing epoch guard must fail");
        match err {
            ProtocolViolation::InvariantFailed { trace, .. } => {
                assert_eq!(trace.len(), 4);
            }
            other => panic!("unexpected violation kind: {other:?}"),
        }
    }

    #[test]
    fn declarative_protocol_parses_and_enforces_never_and_always_clauses() {
        let src = r#"
        (spec proto_check
          (table T (key id u32) (capacity 4) (col x f32 (range -1.0 1.0)))
          (kernel k (table T) (update x x))
          (protocol AsyncCheck
            (slots 2)
            (max_epoch 2)
            (epoch_guard false)
            (never (and (= mixed_slot_epoch stale) (!= mixed_slot_epoch active_epoch)))))
        "#;
        let parsed = parse_spec_sexp(src).expect("valid protocol parses");
        let p = parsed.protocols.first().expect("protocol present");
        assert_eq!(p.never.len(), 1);
        let mach = AsyncGpuConvolverSpec::from_declarative(p);
        assert!(check_protocol(&mach, 10_000).is_err());

        let bad_never = r#"
        (spec proto_bad
          (table T (key id u32) (capacity 4) (col x f32 (range -1.0 1.0)))
          (kernel k (table T) (update x x))
          (protocol AsyncCheck
            (slots 2)
            (never (= unknown_symbol 1))))
        "#;
        assert!(parse_spec_sexp(bad_never).is_err());

        let always_fail = r#"
        (spec proto_always_fail
          (table T (key id u32) (capacity 4) (col x f32 (range -1.0 1.0)))
          (kernel k (table T) (update x x))
          (protocol AsyncCheck
            (slots 2)
            (always (= inflight_slots 0))))
        "#;
        let parsed_af = parse_spec_sexp(always_fail).expect("valid always parses");
        let mach_af = AsyncGpuConvolverSpec::from_declarative(&parsed_af.protocols[0]);
        assert!(check_protocol(&mach_af, 10_000).is_err());
    }
}
