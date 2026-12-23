//! Static soundness checks for `.ctrl.ermn` control-plane specs, reusing
//! `erminea_spec::check_protocol` for reachability and deadlock BFS.

use crate::ast::{
    is_valid_c_ident, CtrlSpec, CtrlTy, EnumDef, HoldDef, ParamDef, RegionDef, ScopeDef, StateDef,
    TransTarget,
};
use erminea_spec::{check_protocol, ProtocolMachine, ProtocolViolation};
use std::collections::{HashMap, HashSet};

pub const MAX_PARAMS_BYTES: usize = 64;

#[derive(Debug, Clone)]
pub struct FlatState {
    pub id: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub depth: usize,
    pub is_leaf: bool,
    pub leaf_id: Option<usize>,
    /// Inclusive DFS pre-order range of descendant leaf enum indices.
    pub leaf_range: (usize, usize),
    pub initial_child: Option<usize>,
    pub resolved_initial_leaf: usize,
    pub terminal: bool,
    pub params: Vec<ParamDef>,
    pub reset_regions: Vec<usize>,
    pub scopes: Vec<ScopeDef>,
    pub holds: Vec<HoldDef>,
    pub resolved_policy: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CheckedPreempt {
    pub name: String,
    pub enum_idx: usize,
    pub when_fn: String,
    pub reset_regions: Vec<usize>,
    pub scopes: Vec<ScopeDef>,
    pub resolved_policy: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CheckedRegion {
    pub name: String,
    pub states: Vec<FlatState>,
    pub leaf_state_ids: Vec<usize>,
    pub preempts: Vec<CheckedPreempt>,
    pub initial_leaf_state_id: usize,
    pub name_to_id: HashMap<String, usize>,
    pub has_policy: bool,
}

impl CheckedRegion {
    pub fn lca(&self, mut a: usize, mut b: usize) -> Option<usize> {
        while self.states[a].depth > self.states[b].depth {
            a = self.states[a].parent?;
        }
        while self.states[b].depth > self.states[a].depth {
            b = self.states[b].parent?;
        }
        while a != b {
            a = self.states[a].parent?;
            b = self.states[b].parent?;
        }
        Some(a)
    }

    /// Strict ancestor path `(stop_ancestor_opt, state_id]` ordered outer-to-inner.
    pub fn path_down(&self, stop_ancestor: Option<usize>, state_id: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut cur = Some(state_id);
        while let Some(id) = cur {
            if Some(id) == stop_ancestor {
                break;
            }
            out.push(id);
            cur = self.states[id].parent;
        }
        out.reverse();
        out
    }

    pub fn is_descendant_or_self(&self, candidate: usize, ancestor: usize) -> bool {
        let mut cur = Some(candidate);
        while let Some(id) = cur {
            if id == ancestor {
                return true;
            }
            cur = self.states[id].parent;
        }
        false
    }
}

#[derive(Debug, Clone)]
pub struct CtrlSummary {
    pub states: usize,
    pub leaves: usize,
    pub preempts: usize,
    pub regions: usize,
    pub holds: usize,
    pub transitions: usize,
}

#[derive(Debug, Clone)]
pub struct CheckedCtrl {
    pub spec: CtrlSpec,
    pub regions: Vec<CheckedRegion>,
    pub primary_policy_region: Option<usize>,
    pub unique_state_names: HashSet<String>,
    pub unique_hold_tokens: HashSet<String>,
    pub summary: CtrlSummary,
}

pub fn aligned_struct_size(fields: &[ParamDef]) -> usize {
    if fields.is_empty() {
        return 0;
    }
    let mut off = 0usize;
    let mut max_align = 1usize;
    for f in fields {
        let (sz, al) = f.ty.size_align();
        if al > max_align {
            max_align = al;
        }
        off = (off + al - 1) & !(al - 1);
        off += sz;
    }
    (off + max_align - 1) & !(max_align - 1)
}

fn validate_policy_literal(
    field: &str,
    val: &str,
    ty: CtrlTy,
    enums: &[EnumDef],
) -> Result<(), String> {
    match ty {
        CtrlTy::Bool => match val {
            "true" | "false" => Ok(()),
            _ => Err(format!("policy `{field}` expects `true` or `false`, got `{val}`")),
        },
        CtrlTy::U8 | CtrlTy::U16 | CtrlTy::U32 | CtrlTy::U64 => val
            .parse::<u64>()
            .map(|_| ())
            .map_err(|_| format!("policy `{field}` expects unsigned integer, got `{val}`")),
        CtrlTy::I8 | CtrlTy::I16 | CtrlTy::I32 | CtrlTy::I64 => val
            .parse::<i64>()
            .map(|_| ())
            .map_err(|_| format!("policy `{field}` expects signed integer, got `{val}`")),
        CtrlTy::Enum(idx) => {
            let ed = &enums[idx];
            if ed.variants.iter().any(|v| v == val) {
                Ok(())
            } else {
                Err(format!(
                    "policy `{field}` value `{val}` is not a variant of `{}`",
                    ed.name
                ))
            }
        }
    }
}

fn flatten_state(
    st: &StateDef,
    parent: Option<usize>,
    depth: usize,
    region_idx: usize,
    region_map: &HashMap<String, usize>,
    policy_index: &HashMap<String, usize>,
    policy_len: usize,
    inherited_policy: &[Option<String>],
    out: &mut Vec<FlatState>,
    leaves: &mut Vec<usize>,
    name_to_id: &mut HashMap<String, usize>,
) -> Result<usize, String> {
    if !is_valid_c_ident(&st.name) {
        return Err(format!("invalid C identifier for state `{}`", st.name));
    }
    if name_to_id.contains_key(&st.name) {
        return Err(format!("duplicate state name `{}` in region", st.name));
    }

    let is_leaf = st.children.is_empty();
    if !is_leaf && !st.params.is_empty() {
        return Err(format!(
            "state `{}`: `(params ...)` is allowed on leaf states only",
            st.name
        ));
    }
    if is_leaf && st.initial_child.is_some() {
        return Err(format!(
            "leaf state `{}` cannot declare `(initial ...)`",
            st.name
        ));
    }
    if !is_leaf && st.initial_child.is_none() {
        return Err(format!(
            "composite state `{}` requires `(initial <ChildState>)`",
            st.name
        ));
    }
    let psize = aligned_struct_size(&st.params);
    if psize > MAX_PARAMS_BYTES {
        return Err(format!(
            "state `{}` params struct is {psize} bytes (exceeds {MAX_PARAMS_BYTES}-byte limit)",
            st.name
        ));
    }

    let mut cur_pol = inherited_policy.to_vec();
    for (k, v) in &st.policy_overrides {
        let Some(&pidx) = policy_index.get(k) else {
            return Err(format!(
                "state `{}` sets unknown policy field `{k}`",
                st.name
            ));
        };
        cur_pol[pidx] = Some(v.clone());
    }

    let mut reset_regions = Vec::with_capacity(st.reset_regions.len());
    for rr in &st.reset_regions {
        let Some(&ridx) = region_map.get(rr) else {
            return Err(format!(
                "state `{}` resets unknown region `{rr}`",
                st.name
            ));
        };
        if ridx == region_idx {
            return Err(format!(
                "state `{}` cannot `(on_enter (reset ...))` its own region `{rr}`",
                st.name
            ));
        }
        reset_regions.push(ridx);
    }

    let id = out.len();
    name_to_id.insert(st.name.clone(), id);
    let leaf_start = leaves.len();
    let leaf_id = if is_leaf {
        leaves.push(id);
        Some(leaf_start)
    } else {
        None
    };

    out.push(FlatState {
        id,
        name: st.name.clone(),
        parent,
        depth,
        is_leaf,
        leaf_id,
        leaf_range: (leaf_start, leaf_start),
        initial_child: None,
        resolved_initial_leaf: id,
        terminal: st.terminal,
        params: st.params.clone(),
        reset_regions,
        scopes: st.scopes.clone(),
        holds: st.holds.clone(),
        resolved_policy: Vec::with_capacity(policy_len),
    });

    let mut child_ids = HashMap::new();
    for ch in &st.children {
        let cid = flatten_state(
            ch,
            Some(id),
            depth + 1,
            region_idx,
            region_map,
            policy_index,
            policy_len,
            &cur_pol,
            out,
            leaves,
            name_to_id,
        )?;
        child_ids.insert(ch.name.clone(), cid);
    }

    let leaf_end = leaves.len().saturating_sub(1);
    out[id].leaf_range = (leaf_start, leaf_end);
    if is_leaf {
        let mut resolved = Vec::with_capacity(policy_len);
        for slot in &cur_pol {
            if let Some(v) = slot {
                resolved.push(v.clone());
            }
        }
        out[id].resolved_policy = resolved;
    } else {
        let init_name = st.initial_child.as_deref().unwrap();
        let Some(&cid) = child_ids.get(init_name) else {
            return Err(format!(
                "state `{}` `(initial {init_name})` is not a direct child",
                st.name
            ));
        };
        out[id].initial_child = Some(cid);
        out[id].resolved_initial_leaf = out[cid].resolved_initial_leaf;
    }
    Ok(id)
}

fn check_hook_args(
    hook_label: &str,
    args: &[String],
    avail: &HashSet<String>,
    fn_name: &str,
) -> Result<(), String> {
    if !is_valid_c_ident(fn_name) {
        return Err(format!("{hook_label}: invalid C function identifier `{fn_name}`"));
    }
    for a in args {
        if !avail.contains(a) {
            return Err(format!(
                "{hook_label}: argument `{a}` is not an in-scope param or earlier/ancestor hold token"
            ));
        }
    }
    Ok(())
}

fn check_region_semantics(
    spec: &CtrlSpec,
    rdef: &RegionDef,
    region: &CheckedRegion,
    require_policy: bool,
) -> Result<(), String> {
    // 1. Validate policy completeness and literal types.
    if require_policy {
        for &lid in &region.leaf_state_ids {
            let st = &region.states[lid];
            if st.resolved_policy.len() != spec.policy.len() {
                return Err(format!(
                    "region `{}` leaf state `{}` is missing one or more required policy fields",
                    region.name, st.name
                ));
            }
            for (pf, val) in spec.policy.iter().zip(st.resolved_policy.iter()) {
                validate_policy_literal(&pf.name, val, pf.ty, &spec.enums)?;
            }
        }
        for pr in &region.preempts {
            if pr.resolved_policy.len() != spec.policy.len() {
                return Err(format!(
                    "region `{}` preempt `{}` is missing one or more required policy fields",
                    region.name, pr.name
                ));
            }
            for (pf, val) in spec.policy.iter().zip(pr.resolved_policy.iter()) {
                validate_policy_literal(&pf.name, val, pf.ty, &spec.enums)?;
            }
        }
    }

    // 2. Validate initial chain has 0 params and 0 fallible holds.
    let init_path = region.path_down(None, region.initial_leaf_state_id);
    for sid in init_path {
        let st = &region.states[sid];
        if !st.params.is_empty() {
            return Err(format!(
                "region `{}` initial chain state `{}` cannot declare `(params ...)`",
                region.name, st.name
            ));
        }
        if !st.holds.is_empty() {
            return Err(format!(
                "region `{}` initial chain state `{}` cannot declare fallible `(hold ...)`",
                region.name, st.name
            ));
        }
    }

    // 3. Validate params/hold/scope identifiers and lexical argument scoping + on_fail edges.
    let n = region.states.len();
    let mut fail_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for st in &region.states {
        let mut avail: HashSet<String> = HashSet::new();
        for anc in region.path_down(None, st.id) {
            if anc != st.id {
                for h in &region.states[anc].holds {
                    avail.insert(h.tok.clone());
                }
            }
        }
        let mut seen_params = HashSet::new();
        for p in &st.params {
            if !is_valid_c_ident(&p.name) {
                return Err(format!("state `{}`: invalid param name `{}`", st.name, p.name));
            }
            if !seen_params.insert(&p.name) {
                return Err(format!("state `{}`: duplicate param `{}`", st.name, p.name));
            }
            avail.insert(p.name.clone());
        }
        let mut seen_toks = HashSet::new();
        for h in &st.holds {
            if !is_valid_c_ident(&h.tok) {
                return Err(format!("state `{}`: invalid hold token `{}`", st.name, h.tok));
            }
            if !seen_toks.insert(&h.tok) {
                return Err(format!("state `{}`: duplicate hold token `{}`", st.name, h.tok));
            }
            check_hook_args(
                &format!("state `{}` hold `{}` acquire", st.name, h.tok),
                &h.acquire.args,
                &avail,
                &h.acquire.fn_name,
            )?;
            check_hook_args(
                &format!("state `{}` hold `{}` release", st.name, h.tok),
                &h.release.args,
                &avail,
                &h.release.fn_name,
            )?;
            avail.insert(h.tok.clone());

            let Some(&fb_id) = region.name_to_id.get(&h.on_fail) else {
                return Err(format!(
                    "state `{}` hold `{}`: unknown on_fail target `{}` in region `{}`",
                    st.name, h.tok, h.on_fail, region.name
                ));
            };
            if region.is_descendant_or_self(fb_id, st.id) {
                return Err(format!(
                    "state `{}` hold `{}`: on_fail target `{}` cannot be self or descendant",
                    st.name, h.tok, h.on_fail
                ));
            }
            let fb_leaf = region.states[fb_id].resolved_initial_leaf;
            let lca = match st.parent {
                Some(p) => region.lca(p, fb_leaf),
                None => None,
            };
            for target_sid in region.path_down(lca, fb_leaf) {
                if !region.states[target_sid].params.is_empty() {
                    return Err(format!(
                        "state `{}` hold `{}`: on_fail target `{}` enters parameterized state `{}`",
                        st.name, h.tok, h.on_fail, region.states[target_sid].name
                    ));
                }
                if !region.states[target_sid].holds.is_empty() {
                    fail_adj[st.id].push(target_sid);
                }
            }
        }
        for sc in &st.scopes {
            if let Some(en) = &sc.enter {
                check_hook_args(
                    &format!("state `{}` scope enter", st.name),
                    &en.args,
                    &avail,
                    &en.fn_name,
                )?;
            }
            if let Some(ex) = &sc.exit {
                check_hook_args(
                    &format!("state `{}` scope exit", st.name),
                    &ex.args,
                    &avail,
                    &ex.fn_name,
                )?;
            }
        }
    }

    // 4. Reject cycles in the on_fail fallback graph via 3-color DFS.
    let mut color = vec![0u8; n];
    for start in 0..n {
        if color[start] == 0 {
            dfs_check_dag(start, &fail_adj, &mut color).map_err(|cyc| {
                format!(
                    "region `{}`: on_fail fallback cycle involving state `{}`",
                    region.name, region.states[cyc].name
                )
            })?;
        }
    }

    // 5. If `(transitions ...)` is declared, validate names and run BFS via `check_protocol`.
    if rdef.has_transitions_block {
        let mut seen_tr = HashSet::new();
        for tr in &rdef.transitions {
            if !is_valid_c_ident(&tr.name) {
                return Err(format!("region `{}`: invalid transition name `{}`", region.name, tr.name));
            }
            if !seen_tr.insert(&tr.name) {
                return Err(format!("region `{}`: duplicate transition `{}`", region.name, tr.name));
            }
            if !region.name_to_id.contains_key(&tr.from) {
                return Err(format!(
                    "region `{}` transition `{}`: unknown source state `{}`",
                    region.name, tr.name, tr.from
                ));
            }
            if let TransTarget::To(dst) = &tr.target {
                if !region.name_to_id.contains_key(dst) {
                    return Err(format!(
                        "region `{}` transition `{}`: unknown target state `{dst}`",
                        region.name, tr.name
                    ));
                }
            }
        }
        check_region_bfs(rdef, region)?;
    }
    Ok(())
}

fn dfs_check_dag(u: usize, adj: &[Vec<usize>], color: &mut [u8]) -> Result<(), usize> {
    color[u] = 1;
    for &v in &adj[u] {
        if color[v] == 1 {
            return Err(v);
        }
        if color[v] == 0 {
            dfs_check_dag(v, adj, color)?;
        }
    }
    color[u] = 2;
    Ok(())
}

struct RegionBfsMachine<'a> {
    region: &'a CheckedRegion,
    edges: Vec<Vec<(String, usize)>>,
}

impl ProtocolMachine for RegionBfsMachine<'_> {
    type State = usize;
    type Action = String;

    fn initial_states(&self) -> Vec<usize> {
        vec![self.region.states[self.region.initial_leaf_state_id]
            .leaf_id
            .unwrap()]
    }

    fn next_states(&self, state: &usize) -> Vec<(String, usize)> {
        self.edges[*state].clone()
    }

    fn check_invariant(&self, _prev: &usize, _action: &String, _next: &usize) -> Result<(), String> {
        Ok(())
    }

    fn allows_terminal(&self, state: &usize) -> bool {
        let sid = self.region.leaf_state_ids[*state];
        self.region.states[sid].terminal
    }
}

fn check_region_bfs(rdef: &RegionDef, region: &CheckedRegion) -> Result<(), String> {
    let n_leaves = region.leaf_state_ids.len();
    let mut edges: Vec<Vec<(String, usize)>> = vec![Vec::new(); n_leaves];

    for tr in &rdef.transitions {
        let src_id = region.name_to_id[&tr.from];
        let (sl_lo, sl_hi) = region.states[src_id].leaf_range;
        for src_leaf_idx in sl_lo..=sl_hi {
            let src_sid = region.leaf_state_ids[src_leaf_idx];
            let (dst_sid, lca_opt) = match &tr.target {
                TransTarget::To(dst_name) => {
                    let did = region.name_to_id[dst_name];
                    let dleaf = region.states[did].resolved_initial_leaf;
                    let lca = if region.is_descendant_or_self(dleaf, src_id) && dleaf != src_id {
                        Some(src_id)
                    } else {
                        region.lca(src_sid, dleaf)
                    };
                    (dleaf, lca)
                }
                TransTarget::Reenter => {
                    let dleaf = region.states[src_id].resolved_initial_leaf;
                    (dleaf, region.states[src_id].parent)
                }
            };
            let dst_leaf_idx = region.states[dst_sid].leaf_id.unwrap();
            edges[src_leaf_idx].push((tr.name.clone(), dst_leaf_idx));
            let mut worklist = vec![(lca_opt, dst_sid)];
            let mut seen_fb = HashSet::new();
            seen_fb.insert((lca_opt, dst_sid));
            while let Some((cur_lca, cur_dst)) = worklist.pop() {
                for entered in region.path_down(cur_lca, cur_dst) {
                    let est = &region.states[entered];
                    for h in &est.holds {
                        let fb_id = region.name_to_id[&h.on_fail];
                        let fb_leaf = region.states[fb_id].resolved_initial_leaf;
                        let fb_leaf_idx = region.states[fb_leaf].leaf_id.unwrap();
                        edges[src_leaf_idx].push((format!("{}:fail_{}", tr.name, h.tok), fb_leaf_idx));
                        let fb_lca = match est.parent {
                            Some(p) => region.lca(p, fb_leaf),
                            None => None,
                        };
                        if seen_fb.insert((fb_lca, fb_leaf)) {
                            worklist.push((fb_lca, fb_leaf));
                        }
                    }
                }
            }
        }
    }

    let machine = RegionBfsMachine { region, edges };
    if let Err(v) = check_protocol(&machine, 10_000) {
        return match v {
            ProtocolViolation::Deadlock {
                trace,
                deadlocked_state,
            } => {
                let sname = &region.states[region.leaf_state_ids[deadlocked_state]].name;
                Err(format!(
                    "region `{}`: deadlock / trap state `{sname}` (mark `(terminal)` if intended); trace={trace:?}",
                    region.name
                ))
            }
            ProtocolViolation::InvariantFailed { reason, .. } => Err(reason),
            ProtocolViolation::StateLimitExceeded { limit } => {
                Err(format!("region `{}`: BFS exceeded {limit} states", region.name))
            }
        };
    }

    // Check every leaf is reachable from initial leaf.
    let mut visited = vec![false; n_leaves];
    let mut stack = vec![machine.initial_states()[0]];
    visited[stack[0]] = true;
    while let Some(u) = stack.pop() {
        for &(_, v) in &machine.edges[u] {
            if !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    for (i, seen) in visited.iter().enumerate() {
        if !seen {
            let sname = &region.states[region.leaf_state_ids[i]].name;
            return Err(format!(
                "region `{}`: unreachable leaf state `{sname}`",
                region.name
            ));
        }
    }
    Ok(())
}

pub fn check_ctrl_spec(spec: CtrlSpec) -> Result<CheckedCtrl, String> {
    if !is_valid_c_ident(&spec.name) {
        return Err(format!("invalid C identifier for ctrl `{}`", spec.name));
    }
    if !is_valid_c_ident(&spec.env_type) {
        return Err(format!("invalid C identifier for env `{}`", spec.env_type));
    }
    let mut seen_enums = HashSet::new();
    for ed in &spec.enums {
        if !is_valid_c_ident(&ed.name) || !seen_enums.insert(&ed.name) {
            return Err(format!("invalid or duplicate enum `{}`", ed.name));
        }
        let mut seen_v = HashSet::new();
        for v in &ed.variants {
            if !is_valid_c_ident(v) || !seen_v.insert(v) {
                return Err(format!("enum `{}`: invalid or duplicate variant `{v}`", ed.name));
            }
        }
    }

    let mut policy_index = HashMap::new();
    for (i, pf) in spec.policy.iter().enumerate() {
        if !is_valid_c_ident(&pf.name) || policy_index.insert(pf.name.clone(), i).is_some() {
            return Err(format!("invalid or duplicate policy field `{}`", pf.name));
        }
    }

    let mut region_map = HashMap::new();
    for (i, r) in spec.regions.iter().enumerate() {
        if !is_valid_c_ident(&r.name) || region_map.insert(r.name.clone(), i).is_some() {
            return Err(format!("invalid or duplicate region `{}`", r.name));
        }
    }

    let mut seen_wk = HashSet::new();
    for wk in &spec.watch_keys {
        if !is_valid_c_ident(&wk.name) || !seen_wk.insert(&wk.name) {
            return Err(format!("invalid or duplicate watch_key `{}`", wk.name));
        }
        if !is_valid_c_ident(&wk.read_fn) || !is_valid_c_ident(&wk.on_change_fn) {
            return Err(format!("watch_key `{}` has invalid hook identifier", wk.name));
        }
    }

    let mut checked_regions = Vec::with_capacity(spec.regions.len());
    let mut primary_policy_region: Option<usize> = None;

    for (ridx, rdef) in spec.regions.iter().enumerate() {
        let mut states = Vec::new();
        let mut leaves = Vec::new();
        let mut name_to_id = HashMap::new();
        let inherited = vec![None; spec.policy.len()];
        let mut top_ids = HashMap::new();

        for st in &rdef.states {
            let sid = flatten_state(
                st,
                None,
                0,
                ridx,
                &region_map,
                &policy_index,
                spec.policy.len(),
                &inherited,
                &mut states,
                &mut leaves,
                &mut name_to_id,
            )?;
            top_ids.insert(st.name.clone(), sid);
        }

        let Some(&init_top_id) = top_ids.get(&rdef.initial_child) else {
            return Err(format!(
                "region `{}` `(initial {})` is not a direct child state",
                rdef.name, rdef.initial_child
            ));
        };
        let initial_leaf_state_id = states[init_top_id].resolved_initial_leaf;

        let mut preempts = Vec::with_capacity(rdef.preempts.len());
        let mut seen_preempt = HashSet::new();
        let mut any_policy = states.iter().any(|s| !s.resolved_policy.is_empty());
        for (pi, pdef) in rdef.preempts.iter().enumerate() {
            if !is_valid_c_ident(&pdef.name) || name_to_id.contains_key(&pdef.name) || !seen_preempt.insert(&pdef.name) {
                return Err(format!("region `{}`: invalid or duplicate preempt `{}`", rdef.name, pdef.name));
            }
            if !is_valid_c_ident(&pdef.when_fn) {
                return Err(format!("preempt `{}`: invalid when fn `{}`", pdef.name, pdef.when_fn));
            }
            let mut pr_resets = Vec::with_capacity(pdef.reset_regions.len());
            for rr in &pdef.reset_regions {
                let Some(&ti) = region_map.get(rr) else {
                    return Err(format!("preempt `{}` resets unknown region `{rr}`", pdef.name));
                };
                if ti == ridx {
                    return Err(format!("preempt `{}` cannot reset its own region `{rr}`", pdef.name));
                }
                pr_resets.push(ti);
            }
            let mut pvals = vec![None; spec.policy.len()];
            for (k, v) in &pdef.policy_overrides {
                let Some(&pidx) = policy_index.get(k) else {
                    return Err(format!("preempt `{}` sets unknown policy field `{k}`", pdef.name));
                };
                pvals[pidx] = Some(v.clone());
                any_policy = true;
            }
            let resolved_policy: Vec<String> = pvals.into_iter().flatten().collect();
            for sc in &pdef.scopes {
                if let Some(en) = &sc.enter {
                    check_hook_args(&format!("preempt `{}` enter", pdef.name), &en.args, &HashSet::new(), &en.fn_name)?;
                }
                if let Some(ex) = &sc.exit {
                    check_hook_args(&format!("preempt `{}` exit", pdef.name), &ex.args, &HashSet::new(), &ex.fn_name)?;
                }
            }
            preempts.push(CheckedPreempt {
                name: pdef.name.clone(),
                enum_idx: leaves.len() + pi,
                when_fn: pdef.when_fn.clone(),
                reset_regions: pr_resets,
                scopes: pdef.scopes.clone(),
                resolved_policy,
            });
        }

        if any_policy && primary_policy_region.is_none() {
            primary_policy_region = Some(ridx);
        }
        let region = CheckedRegion {
            name: rdef.name.clone(),
            states,
            leaf_state_ids: leaves,
            preempts,
            initial_leaf_state_id,
            name_to_id,
            has_policy: any_policy,
        };
        checked_regions.push(region);
    }

    if !spec.policy.is_empty() && primary_policy_region.is_none() {
        primary_policy_region = Some(0);
    }
    for (ridx, (rdef, region)) in spec.regions.iter().zip(checked_regions.iter()).enumerate() {
        let req_pol = !spec.policy.is_empty()
            && (Some(ridx) == primary_policy_region || region.has_policy);
        check_region_semantics(&spec, rdef, region, req_pol)?;
    }

    // Reject cyclic sibling `(on_enter (reset ...))` edges across regions.
    let n_reg = checked_regions.len();
    let mut reg_adj: Vec<Vec<usize>> = vec![Vec::new(); n_reg];
    for (ridx, reg) in checked_regions.iter().enumerate() {
        for st in &reg.states {
            for &dst in &st.reset_regions {
                reg_adj[ridx].push(dst);
            }
        }
        for pr in &reg.preempts {
            for &dst in &pr.reset_regions {
                reg_adj[ridx].push(dst);
            }
        }
    }
    let mut rcolor = vec![0u8; n_reg];
    for r in 0..n_reg {
        if rcolor[r] == 0 {
            dfs_check_dag(r, &reg_adj, &mut rcolor).map_err(|cyc| {
                format!(
                    "cyclic `(on_enter (reset ...))` dependency involving region `{}`",
                    checked_regions[cyc].name
                )
            })?;
        }
    }

    // Determine globally unique state names for ergonomic `<prefix>_goto_<state>` aliases.
    let mut name_counts: HashMap<String, usize> = HashMap::new();
    for reg in &checked_regions {
        for st in &reg.states {
            *name_counts.entry(st.name.clone()).or_insert(0) += 1;
        }
    }
    let unique_state_names: HashSet<String> = name_counts
        .into_iter()
        .filter_map(|(k, v)| (v == 1).then_some(k))
        .collect();

    let mut hold_counts: HashMap<String, usize> = HashMap::new();
    for reg in &checked_regions {
        for st in &reg.states {
            for h in &st.holds {
                *hold_counts.entry(h.tok.clone()).or_insert(0) += 1;
            }
        }
    }
    let unique_hold_tokens: HashSet<String> = hold_counts
        .into_iter()
        .filter_map(|(k, v)| (v == 1).then_some(k))
        .collect();

    let summary = CtrlSummary {
        states: checked_regions.iter().map(|r| r.states.len()).sum(),
        leaves: checked_regions.iter().map(|r| r.leaf_state_ids.len()).sum(),
        preempts: checked_regions.iter().map(|r| r.preempts.len()).sum(),
        regions: checked_regions.len(),
        holds: checked_regions
            .iter()
            .flat_map(|r| r.states.iter())
            .map(|s| s.holds.len())
            .sum(),
        transitions: spec.regions.iter().map(|r| r.transitions.len()).sum(),
    };

    Ok(CheckedCtrl {
        spec,
        regions: checked_regions,
        primary_policy_region,
        unique_state_names,
        unique_hold_tokens,
        summary,
    })
}
