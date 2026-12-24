//! Freestanding C11 single-header emitter for `CheckedCtrl` (`-std=c11 -Wall -Wextra -Werror -Wswitch -Wpedantic`).

use crate::ast::{to_pascal, to_snake, CtrlTy, EnumDef, HookCall, TransTarget};
use crate::check::{CheckedCtrl, CheckedRegion};
use std::collections::HashMap;
use std::fmt::Write as _;

fn format_policy_lit(prefix: &str, ty: CtrlTy, val: &str, enums: &[EnumDef]) -> String {
    match ty {
        CtrlTy::Bool => val.to_string(),
        CtrlTy::U8 | CtrlTy::U16 | CtrlTy::U32 => format!("{val}u"),
        CtrlTy::U64 => format!("{val}ull"),
        CtrlTy::I8 | CtrlTy::I16 | CtrlTy::I32 | CtrlTy::I64 => val.to_string(),
        CtrlTy::Enum(idx) => {
            let ed = &enums[idx];
            if ed.is_extern {
                val.to_string()
            } else {
                format!(
                    "{}_{}_{}",
                    prefix.to_ascii_uppercase(),
                    to_snake(&ed.name).to_ascii_uppercase(),
                    to_snake(val).to_ascii_uppercase()
                )
            }
        }
    }
}

fn range_cond(var: &str, lo: usize, hi: usize) -> String {
    if lo == 0 {
        format!("(unsigned){var} <= {hi}u")
    } else {
        format!("((unsigned){var} - {lo}u) <= ({hi}u - {lo}u)")
    }
}

fn emit_preempt_guard(
    out: &mut String,
    prefix: &str,
    pu: &str,
    ridx: usize,
    rs: &str,
    p_start: usize,
    p_count: usize,
    tr_id_expr: &str,
) {
    if p_count == 0 {
        return;
    }
    let _ = writeln!(out, "    _{prefix}_sync_preempts(c, env);");
    let cond = (p_start..p_start + p_count)
        .map(|slot| format!("c->_priv_preempt[{slot}]"))
        .collect::<Vec<_>>()
        .join(" || ");
    let _ = writeln!(out, "    if ({cond}) {{");
    let _ = writeln!(
        out,
        "        _{prefix}_trace_push(c, {ridx}u, {pu}_ERR_PREEMPTED, (uint8_t)c->{rs}, (uint8_t)c->{rs}, {tr_id_expr});"
    );
    out.push_str("        c->_priv_busy = false;\n");
    let _ = writeln!(out, "        return {pu}_ERR_PREEMPTED;\n    }}");
}

fn hold_field_name(region: &CheckedRegion, sid: usize, tok: &str) -> String {
    format!(
        "{}_{}_{}",
        to_snake(&region.name),
        to_snake(&region.states[sid].name),
        to_snake(tok)
    )
}

fn resolve_arg_expr(
    region: &CheckedRegion,
    sid: usize,
    arg: &str,
    param_exprs: &HashMap<String, String>,
    hold_map: &HashMap<String, String>,
) -> String {
    if let Some(pexpr) = param_exprs.get(arg) {
        return pexpr.clone();
    }
    if let Some(hfield) = hold_map.get(arg) {
        return format!("c->_holds.{hfield}");
    }
    format!("c->_p.{}_{}.{}", to_snake(&region.name), to_snake(&region.states[sid].name), arg)
}

fn emit_hook_stmt(
    out: &mut String,
    pad: &str,
    hook: &HookCall,
    region: &CheckedRegion,
    sid: usize,
    param_exprs: &HashMap<String, String>,
    hold_map: &HashMap<String, String>,
    trailing_arg: Option<&str>,
) {
    let mut call_args = vec!["env".to_string()];
    for a in &hook.args {
        call_args.push(resolve_arg_expr(region, sid, a, param_exprs, hold_map));
    }
    if let Some(t) = trailing_arg {
        call_args.push(t.to_string());
    }
    let _ = writeln!(out, "{pad}{}({});", hook.fn_name, call_args.join(", "));
}

fn build_hold_map(region: &CheckedRegion, sid: usize) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for anc in region.path_down(None, sid) {
        for h in &region.states[anc].holds {
            m.insert(h.tok.clone(), hold_field_name(region, anc, &h.tok));
        }
    }
    m
}

fn emit_exit_state(
    out: &mut String,
    pad: &str,
    region: &CheckedRegion,
    sid: usize,
) {
    let st = &region.states[sid];
    let hmap = build_hold_map(region, sid);
    let mut pmap = HashMap::new();
    for p in &st.params {
        pmap.insert(
            p.name.clone(),
            format!(
                "c->_p.{}.{}.{}",
                to_snake(&region.name),
                to_snake(&st.name),
                p.name
            ),
        );
    }
    for sc in st.scopes.iter().rev() {
        if let Some(ex) = &sc.exit {
            emit_hook_stmt(out, pad, ex, region, sid, &pmap, &hmap, None);
        }
    }
    for h in st.holds.iter().rev() {
        let hf = hold_field_name(region, sid, &h.tok);
        let tok_expr = format!("c->_holds.{hf}");
        emit_hook_stmt(out, pad, &h.release, region, sid, &pmap, &hmap, Some(&tok_expr));
    }
}

fn emit_exit_region_from_leaf(
    out: &mut String,
    pad: &str,
    prefix: &str,
    region: &CheckedRegion,
    leaf_sid: usize,
    stop_ancestor: Option<usize>,
) {
    let mut path = region.path_down(stop_ancestor, leaf_sid);
    path.reverse();
    for sid in path {
        let st = &region.states[sid];
        if !st.scopes.is_empty() || !st.holds.is_empty() {
            let _ = writeln!(
                out,
                "{pad}_{prefix}_exit_{}_{}(c, env);",
                to_snake(&region.name),
                to_snake(&st.name)
            );
        }
    }
}

fn emit_exit_subtree_switch(
    out: &mut String,
    pad: &str,
    prefix: &str,
    region: &CheckedRegion,
    lo_leaf: usize,
    hi_leaf: usize,
    stop_ancestor: Option<usize>,
) {
    let any_work = (lo_leaf..=hi_leaf).any(|li| {
        let lsid = region.leaf_state_ids[li];
        region
            .path_down(stop_ancestor, lsid)
            .into_iter()
            .any(|sid| !region.states[sid].scopes.is_empty() || !region.states[sid].holds.is_empty())
    });
    if !any_work {
        return;
    }
    if lo_leaf == hi_leaf {
        emit_exit_region_from_leaf(
            out,
            pad,
            prefix,
            region,
            region.leaf_state_ids[lo_leaf],
            stop_ancestor,
        );
        return;
    }
    let pu = prefix.to_ascii_uppercase();
    let ru = to_snake(&region.name).to_ascii_uppercase();
    let rname = to_snake(&region.name);
    let _ = writeln!(out, "{pad}switch (c->{rname}) {{");
    for li in lo_leaf..=hi_leaf {
        let lsid = region.leaf_state_ids[li];
        let lu = to_snake(&region.states[lsid].name).to_ascii_uppercase();
        let _ = writeln!(out, "{pad}case {pu}_{ru}_{lu}:");
        emit_exit_region_from_leaf(out, &format!("{pad}    "), prefix, region, lsid, stop_ancestor);
        let _ = writeln!(out, "{pad}    break;");
    }
    if !region.preempts.is_empty() {
        for pr in &region.preempts {
            let pru = to_snake(&pr.name).to_ascii_uppercase();
            let _ = writeln!(out, "{pad}case {pu}_{ru}_{pru}: break;");
        }
    }
    let _ = writeln!(out, "{pad}default: break;");
    let _ = writeln!(out, "{pad}}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_enter_chain(
    out: &mut String,
    pad: &str,
    ctrl: &CheckedCtrl,
    region_idx: usize,
    lca_opt: Option<usize>,
    dst_leaf_sid: usize,
    dst_param_vars: &HashMap<String, String>,
    allow_reset_siblings: bool,
) {
    let prefix = &ctrl.spec.name;
    let pu = prefix.to_ascii_uppercase();
    let region = &ctrl.regions[region_idx];
    let rname = to_snake(&region.name);
    let ru = rname.to_ascii_uppercase();
    let chain = region.path_down(lca_opt, dst_leaf_sid);

    let mut reset_set = Vec::new();
    for &sid in &chain {
        let st = &region.states[sid];
        // Commit target leaf params BEFORE running holds or enter hooks.
        if sid == dst_leaf_sid && !st.params.is_empty() {
            for p in &st.params {
                if let Some(src_var) = dst_param_vars.get(&p.name) {
                    let _ = writeln!(
                        out,
                        "{pad}c->_p.{rname}.{}.{} = {src_var};",
                        to_snake(&st.name),
                        p.name
                    );
                }
            }
        }
        let hmap = build_hold_map(region, sid);
        let mut pmap = HashMap::new();
        for p in &st.params {
            pmap.insert(
                p.name.clone(),
                format!("c->_p.{rname}.{}.{}", to_snake(&st.name), p.name),
            );
        }
        for (hj, h) in st.holds.iter().enumerate() {
            let hf = hold_field_name(region, sid, &h.tok);
            let out_ptr = format!("&c->_holds.{hf}");
            let mut call_args = vec!["env".to_string()];
            for a in &h.acquire.args {
                call_args.push(resolve_arg_expr(region, sid, a, &pmap, &hmap));
            }
            call_args.push(out_ptr);
            let _ = writeln!(out, "{pad}if (!{}({})) {{", h.acquire.fn_name, call_args.join(", "));
            let inner = format!("{pad}    ");
            // Unwind earlier holds acquired in THIS state (reverse order).
            for prev_h in st.holds[..hj].iter().rev() {
                let phf = hold_field_name(region, sid, &prev_h.tok);
                let tok_expr = format!("c->_holds.{phf}");
                emit_hook_stmt(out, &inner, &prev_h.release, region, sid, &pmap, &hmap, Some(&tok_expr));
            }
            // Compute unified rollback LCA(parent(S), Fallback).
            let fb_id = region.name_to_id[&h.on_fail];
            let fb_leaf = region.states[fb_id].resolved_initial_leaf;
            let fb_lca = match st.parent {
                Some(p) => region.lca(p, fb_leaf),
                None => None,
            };
            if let Some(psid) = st.parent {
                emit_exit_region_from_leaf(out, &inner, prefix, region, psid, fb_lca);
            }
            let empty_p = HashMap::new();
            emit_enter_chain(out, &inner, ctrl, region_idx, fb_lca, fb_leaf, &empty_p, false);
            let fbu = to_snake(&region.states[fb_leaf].name).to_ascii_uppercase();
            let _ = writeln!(out, "{inner}c->{rname} = {pu}_{ru}_{fbu};");
            let _ = writeln!(
                out,
                "{inner}_{prefix}_trace_push(c, {region_idx}u, {pu}_ERR_ACQUIRE_FAILED, _tr_from, {pu}_{ru}_{fbu}, _tr_id);"
            );
            let _ = writeln!(out, "{inner}_{prefix}_sync_all(c, env);");
            let _ = writeln!(out, "{inner}c->_priv_busy = false;");
            let _ = writeln!(out, "{inner}return {pu}_ERR_ACQUIRE_FAILED;");
            let _ = writeln!(out, "{pad}}}");
        }
        for sc in &st.scopes {
            if let Some(en) = &sc.enter {
                emit_hook_stmt(out, pad, en, region, sid, &pmap, &hmap, None);
            }
        }
        if allow_reset_siblings {
            for &rr in &st.reset_regions {
                if !reset_set.contains(&rr) {
                    reset_set.push(rr);
                }
            }
        }
    }
    let dst_u = to_snake(&region.states[dst_leaf_sid].name).to_ascii_uppercase();
    let _ = writeln!(out, "{pad}c->{rname} = {pu}_{ru}_{dst_u};");
    for rr in reset_set {
        let rr_nm = to_snake(&ctrl.regions[rr].name);
        let _ = writeln!(out, "{pad}_{prefix}_reset_{rr_nm}(c, env);");
    }
}

pub fn emit_ctrl_c11_header(ctrl: &CheckedCtrl) -> String {
    let prefix = &ctrl.spec.name;
    let pu = prefix.to_ascii_uppercase();
    let ctrl_ty = format!("{}Ctrl", to_pascal(prefix));
    let env_ty = &ctrl.spec.env_type;

    let mut out = String::with_capacity(8192);
    let _ = writeln!(
        out,
        "/* Auto-generated by `erminea emit-ctrl-c` from `(ctrl {prefix})`. Structural control-plane header (not SMT-proved). */"
    );
    let _ = writeln!(out, "#ifndef ERMINEA_CTRL_{pu}_GENERATED_H");
    let _ = writeln!(out, "#define ERMINEA_CTRL_{pu}_GENERATED_H\n");
    out.push_str("#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    // 1. Status enum.
    let _ = writeln!(
        out,
        "typedef enum {{\n    {pu}_OK = 0u,\n    {pu}_ERR_INVALID_FROM = 1u,\n    {pu}_ERR_ACQUIRE_FAILED = 2u,\n    {pu}_ERR_REENTRANT = 3u,\n    {pu}_ERR_PREEMPTED = 4u\n}} {prefix}_status_t;\n"
    );

    // 2. Non-extern enums.
    for ed in &ctrl.spec.enums {
        if ed.is_extern {
            continue;
        }
        let es = to_snake(&ed.name);
        let eu = es.to_ascii_uppercase();
        let _ = writeln!(out, "typedef enum {{");
        for (i, v) in ed.variants.iter().enumerate() {
            let vu = to_snake(v).to_ascii_uppercase();
            let comma = if i + 1 < ed.variants.len() { "," } else { "" };
            let _ = writeln!(out, "    {pu}_{eu}_{vu} = {i}u{comma}");
        }
        let _ = writeln!(out, "}} {prefix}_{es}_t;\n");
    }

    // 3. Per-region public leaf + preempt enums (`_COUNT` outside enum for clean `-Wswitch`).
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        let total = reg.leaf_state_ids.len() + reg.preempts.len();
        let _ = writeln!(out, "typedef enum {{");
        for (i, &sid) in reg.leaf_state_ids.iter().enumerate() {
            let su = to_snake(&reg.states[sid].name).to_ascii_uppercase();
            let comma = if i + 1 < total { "," } else { "" };
            let _ = writeln!(out, "    {pu}_{ru}_{su} = {i}u{comma}");
        }
        for (pi, pr) in reg.preempts.iter().enumerate() {
            let idx = reg.leaf_state_ids.len() + pi;
            let pru = to_snake(&pr.name).to_ascii_uppercase();
            let comma = if idx + 1 < total { "," } else { "" };
            let _ = writeln!(out, "    {pu}_{ru}_{pru} = {idx}u{comma}");
        }
        let _ = writeln!(out, "}} {prefix}_{rs}_t;");
        let _ = writeln!(out, "#define {pu}_{ru}_COUNT {total}u\n");
    }

    // 4. Policy struct.
    if !ctrl.spec.policy.is_empty() {
        let _ = writeln!(out, "typedef struct {{");
        for pf in &ctrl.spec.policy {
            let _ = writeln!(out, "    {} {};", pf.ty.c_type(prefix, &ctrl.spec.enums), pf.name);
        }
        let _ = writeln!(out, "}} {prefix}_policy_t;\n");
    }

    // 5. Leaf param structs (only for leaves with params).
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        for &sid in &reg.leaf_state_ids {
            let st = &reg.states[sid];
            if st.params.is_empty() {
                continue;
            }
            let ss = to_snake(&st.name);
            let _ = writeln!(out, "typedef struct {{");
            for p in &st.params {
                let _ = writeln!(out, "    {} {};", p.ty.c_type(prefix, &ctrl.spec.enums), p.name);
            }
            let _ = writeln!(out, "}} {prefix}_{rs}_{ss}_params_t;\n");
        }
    }

    // 6. Optional trace entry struct.
    let _ = writeln!(out, "#ifdef {pu}_TRACE");
    let _ = writeln!(
        out,
        "typedef struct {{\n    uint32_t seq;\n    uint8_t  region_status;\n    uint8_t  from_state;\n    uint8_t  to_state;\n    uint8_t  trans_id;\n}} {prefix}_trace_entry_t;"
    );
    let _ = writeln!(out, "#endif\n");

    // 7. Ctrl struct (no empty structs or unions).
    let total_preempts: usize = ctrl.regions.iter().map(|r| r.preempts.len()).sum();
    let any_holds = ctrl
        .regions
        .iter()
        .any(|r| r.states.iter().any(|s| !s.holds.is_empty()));
    let any_params = ctrl
        .regions
        .iter()
        .any(|r| r.states.iter().any(|s| !s.params.is_empty()));

    let _ = writeln!(out, "typedef struct {ctrl_ty} {{");
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        let _ = writeln!(out, "    {prefix}_{rs}_t {rs};");
    }
    out.push_str("    bool _priv_init;\n    bool _priv_busy;\n");
    if total_preempts > 0 {
        let _ = writeln!(out, "    bool _priv_preempt[{total_preempts}];");
    }
    for wk in &ctrl.spec.watch_keys {
        let _ = writeln!(
            out,
            "    {} _wk_{};",
            wk.ty.c_type(prefix, &ctrl.spec.enums),
            to_snake(&wk.name)
        );
    }
    if any_holds {
        out.push_str("    struct {\n");
        for reg in &ctrl.regions {
            for st in &reg.states {
                for h in &st.holds {
                    let _ = writeln!(
                        out,
                        "        {} {};",
                        h.ty.c_type(prefix, &ctrl.spec.enums),
                        hold_field_name(reg, st.id, &h.tok)
                    );
                }
            }
        }
        out.push_str("    } _holds;\n");
    }
    if any_params {
        out.push_str("    struct {\n");
        for reg in &ctrl.regions {
            let p_leaves: Vec<usize> = reg
                .leaf_state_ids
                .iter()
                .copied()
                .filter(|&sid| !reg.states[sid].params.is_empty())
                .collect();
            if p_leaves.is_empty() {
                continue;
            }
            let rs = to_snake(&reg.name);
            let _ = writeln!(out, "        union {{");
            for sid in p_leaves {
                let ss = to_snake(&reg.states[sid].name);
                let _ = writeln!(out, "            {prefix}_{rs}_{ss}_params_t {ss};");
            }
            let _ = writeln!(out, "        }} {rs};");
        }
        out.push_str("    } _p;\n");
    }
    let _ = writeln!(out, "#ifdef {pu}_TRACE");
    let _ = writeln!(out, "    uint32_t _trace_seq;");
    let _ = writeln!(out, "    {prefix}_trace_entry_t _trace[64];");
    let _ = writeln!(out, "#endif");
    let _ = writeln!(out, "}} {ctrl_ty};\n");

    // 8. Private trace push helper.
    let _ = writeln!(
        out,
        "static inline void _{prefix}_trace_push({ctrl_ty} *c, uint8_t reg_idx, {prefix}_status_t st, uint8_t from_s, uint8_t to_s, uint8_t tr_id) {{"
    );
    let _ = writeln!(out, "#ifdef {pu}_TRACE");
    let _ = writeln!(out, "    const uint32_t seq = c->_trace_seq++;");
    let _ = writeln!(out, "    {prefix}_trace_entry_t *e = &c->_trace[seq & 63u];");
    let _ = writeln!(out, "    e->seq = seq;");
    let _ = writeln!(out, "    e->region_status = (uint8_t)(((reg_idx & 0x0Fu) << 4) | ((uint8_t)st & 0x0Fu));");
    let _ = writeln!(out, "    e->from_state = from_s;");
    let _ = writeln!(out, "    e->to_state = to_s;");
    let _ = writeln!(out, "    e->trans_id = tr_id;");
    out.push_str("#else\n    (void)c; (void)reg_idx; (void)st; (void)from_s; (void)to_s; (void)tr_id;\n#endif\n}\n\n");

    // 9. Public query functions (effective state, composite range, policy, names, param getters).
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        let _ = writeln!(
            out,
            "static inline {prefix}_{rs}_t {prefix}_{rs}(const {ctrl_ty} *c, const {env_ty} *env) {{"
        );
        if reg.preempts.is_empty() {
            out.push_str("    (void)env;\n");
        } else {
            out.push_str("    if (env != NULL) {\n");
            for pr in &reg.preempts {
                let pru = to_snake(&pr.name).to_ascii_uppercase();
                let _ = writeln!(out, "        if ({}(env)) return {pu}_{ru}_{pru};", pr.when_fn);
            }
            out.push_str("    }\n");
        }
        let _ = writeln!(out, "    return c->{rs};\n}}\n");

        // Composite range queries.
        for st in &reg.states {
            if !st.is_leaf {
                let ss = to_snake(&st.name);
                let (lo, hi) = st.leaf_range;
                let _ = writeln!(
                    out,
                    "static inline bool {prefix}_{rs}_in_{ss}(const {ctrl_ty} *c, const {env_ty} *env) {{\n    const unsigned v = (unsigned){prefix}_{rs}(c, env);\n    return (v - {lo}u) <= ({hi}u - {lo}u);\n}}\n"
                );
            }
        }

        // State names.
        let total = reg.leaf_state_ids.len() + reg.preempts.len();
        let _ = writeln!(
            out,
            "static inline const char *{prefix}_{rs}_name({prefix}_{rs}_t st) {{"
        );
        let _ = writeln!(out, "    static const char *const names[{pu}_{ru}_COUNT] = {{");
        for (i, &sid) in reg.leaf_state_ids.iter().enumerate() {
            let st = &reg.states[sid];
            let comma = if i + 1 < total { "," } else { "" };
            let _ = writeln!(out, "        \"{}\"{comma}", st.name);
        }
        for (pi, pr) in reg.preempts.iter().enumerate() {
            let idx = reg.leaf_state_ids.len() + pi;
            let comma = if idx + 1 < total { "," } else { "" };
            let _ = writeln!(out, "        \"{}\"{comma}", pr.name);
        }
        out.push_str("    };\n");
        let _ = writeln!(
            out,
            "    return (unsigned)st < {pu}_{ru}_COUNT ? names[(unsigned)st] : \"<invalid>\";\n}}\n"
        );
    }

    // Policy accessor on primary policy region.
    if let Some(pidx) = ctrl.primary_policy_region {
        let reg = &ctrl.regions[pidx];
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        let _ = writeln!(
            out,
            "static inline const {prefix}_policy_t *{prefix}_policy(const {ctrl_ty} *c, const {env_ty} *env) {{"
        );
        let _ = writeln!(
            out,
            "    static const {prefix}_policy_t tbl[{pu}_{ru}_COUNT] = {{"
        );
        let total = reg.leaf_state_ids.len() + reg.preempts.len();
        for (i, &sid) in reg.leaf_state_ids.iter().enumerate() {
            let st = &reg.states[sid];
            let vals: Vec<String> = ctrl
                .spec
                .policy
                .iter()
                .zip(st.resolved_policy.iter())
                .map(|(pf, v)| format_policy_lit(prefix, pf.ty, v, &ctrl.spec.enums))
                .collect();
            let comma = if i + 1 < total { "," } else { "" };
            let _ = writeln!(out, "        {{ {} }}{comma} /* {} */", vals.join(", "), st.name);
        }
        for (pi, pr) in reg.preempts.iter().enumerate() {
            let idx = reg.leaf_state_ids.len() + pi;
            let vals: Vec<String> = ctrl
                .spec
                .policy
                .iter()
                .zip(pr.resolved_policy.iter())
                .map(|(pf, v)| format_policy_lit(prefix, pf.ty, v, &ctrl.spec.enums))
                .collect();
            let comma = if idx + 1 < total { "," } else { "" };
            let _ = writeln!(out, "        {{ {} }}{comma} /* {} */", vals.join(", "), pr.name);
        }
        out.push_str("    };\n");
        let _ = writeln!(
            out,
            "    const unsigned idx = (unsigned){prefix}_{rs}(c, env);\n    return &tbl[idx < {pu}_{ru}_COUNT ? idx : 0u];\n}}\n"
        );
    }

    // Typed leaf param getters (`const` + `_mut`).
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        for &sid in &reg.leaf_state_ids {
            let st = &reg.states[sid];
            if st.params.is_empty() {
                continue;
            }
            let ss = to_snake(&st.name);
            let su = ss.to_ascii_uppercase();
            let pty = format!("{prefix}_{rs}_{ss}_params_t");
            let mut fn_names = vec![format!("{rs}_{ss}")];
            if ctrl.unique_state_names.contains(&st.name) {
                fn_names.push(ss.clone());
            }
            for fnm in fn_names {
                let _ = writeln!(
                    out,
                    "static inline const {pty} *{prefix}_as_{fnm}(const {ctrl_ty} *c) {{\n    return (c->{rs} == {pu}_{ru}_{su}) ? &c->_p.{rs}.{ss} : NULL;\n}}"
                );
                let _ = writeln!(
                    out,
                    "static inline {pty} *{prefix}_as_{fnm}_mut({ctrl_ty} *c) {{\n    return (!c->_priv_busy && c->{rs} == {pu}_{ru}_{su}) ? &c->_p.{rs}.{ss} : NULL;\n}}\n"
                );
            }
        }
    }

    // Typed state-guarded held token getters.
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        for st in &reg.states {
            if st.holds.is_empty() {
                continue;
            }
            let ss = to_snake(&st.name);
            let (lo, hi) = st.leaf_range;
            let cond = range_cond(&format!("c->{rs}"), lo, hi);
            for h in &st.holds {
                let cty = h.ty.c_type(prefix, &ctrl.spec.enums);
                let hf = hold_field_name(reg, st.id, &h.tok);
                let ts = to_snake(&h.tok);
                let full_fn = format!("{prefix}_held_{rs}_{ss}_{ts}");
                let _ = writeln!(
                    out,
                    "static inline const {cty} *{full_fn}(const {ctrl_ty} *c) {{\n    return (c != NULL && c->_priv_init && {cond}) ? &c->_holds.{hf} : NULL;\n}}"
                );
                if ctrl.unique_hold_tokens.contains(&h.tok) {
                    let _ = writeln!(
                        out,
                        "static inline const {cty} *{prefix}_held_{ts}(const {ctrl_ty} *c) {{\n    return {full_fn}(c);\n}}"
                    );
                }
                out.push('\n');
            }
        }
    }

    // 10. Private watch sync & forward decls for region reset / preempt sync helpers.
    let _ = writeln!(
        out,
        "static inline void _{prefix}_sync_watches({ctrl_ty} *c, {env_ty} *env) {{"
    );
    if ctrl.spec.watch_keys.is_empty() {
        out.push_str("    (void)c; (void)env;\n}\n\n");
    } else {
        out.push_str("    if (env == NULL) return;\n");
        for wk in &ctrl.spec.watch_keys {
            let wkn = to_snake(&wk.name);
            let cty = wk.ty.c_type(prefix, &ctrl.spec.enums);
            let _ = writeln!(
                out,
                "    {{ const {cty} _next = {}(env); if (_next != c->_wk_{wkn}) {{ c->_wk_{wkn} = _next; {}(env); }} }}",
                wk.read_fn, wk.on_change_fn
            );
        }
        out.push_str("}\n\n");
    }

    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        let _ = writeln!(
            out,
            "static inline void _{prefix}_reset_{rs}({ctrl_ty} *c, {env_ty} *env);"
        );
    }
    let _ = writeln!(
        out,
        "static inline void _{prefix}_sync_preempts({ctrl_ty} *c, {env_ty} *env);"
    );
    let _ = writeln!(
        out,
        "static inline void _{prefix}_sync_all({ctrl_ty} *c, {env_ty} *env);\n"
    );

    let mut region_preempt_ranges = Vec::with_capacity(ctrl.regions.len());
    let mut p_cursor = 0usize;
    for reg in &ctrl.regions {
        let cnt = reg.preempts.len();
        region_preempt_ranges.push((p_cursor, cnt));
        p_cursor += cnt;
    }

    // 11. Private per-state exit helpers.
    for reg in &ctrl.regions {
        let rs = to_snake(&reg.name);
        for st in &reg.states {
            if st.scopes.is_empty() && st.holds.is_empty() {
                continue;
            }
            let ss = to_snake(&st.name);
            let _ = writeln!(
                out,
                "static inline void _{prefix}_exit_{rs}_{ss}({ctrl_ty} *c, {env_ty} *env) {{"
            );
            out.push_str("    (void)c;\n    (void)env;\n");
            emit_exit_state(&mut out, "    ", reg, st.id);
            out.push_str("}\n\n");
        }
    }

    // 12. Internal & public region reset helpers.
    for (ridx, reg) in ctrl.regions.iter().enumerate() {
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        let init_sid = reg.initial_leaf_state_id;
        let init_u = to_snake(&reg.states[init_sid].name).to_ascii_uppercase();
        let _ = writeln!(
            out,
            "static inline void _{prefix}_reset_{rs}({ctrl_ty} *c, {env_ty} *env) {{"
        );
        out.push_str("    (void)env;\n");
        let _ = writeln!(out, "    const {prefix}_{rs}_t _tr_from = c->{rs};");
        let _ = writeln!(out, "    if (_tr_from == {pu}_{ru}_{init_u}) return;");
        emit_exit_subtree_switch(
            &mut out,
            "    ",
            prefix,
            reg,
            0,
            reg.leaf_state_ids.len() - 1,
            None,
        );
        let empty_p = HashMap::new();
        let _ = writeln!(out, "    const uint8_t _tr_id = 0xFEu;");
        out.push_str("    (void)_tr_id;\n");
        emit_enter_chain(&mut out, "    ", ctrl, ridx, None, init_sid, &empty_p, false);
        let _ = writeln!(
            out,
            "    _{prefix}_trace_push(c, {ridx}u, {pu}_OK, (uint8_t)_tr_from, {pu}_{ru}_{init_u}, 0xFEu);"
        );
        out.push_str("}\n\n");

        let (p_start, p_count) = region_preempt_ranges[ridx];
        let _ = writeln!(
            out,
            "static inline {prefix}_status_t {prefix}_reset_{rs}({ctrl_ty} *c, {env_ty} *env) {{"
        );
        let _ = writeln!(out, "    if (c->_priv_busy) return {pu}_ERR_REENTRANT;");
        out.push_str("    c->_priv_busy = true;\n");
        emit_preempt_guard(&mut out, prefix, &pu, ridx, &rs, p_start, p_count, "0xFEu");
        let _ = writeln!(out, "    _{prefix}_reset_{rs}(c, env);");
        let _ = writeln!(out, "    _{prefix}_sync_all(c, env);");
        out.push_str("    c->_priv_busy = false;\n");
        let _ = writeln!(out, "    return {pu}_OK;\n}}\n");
    }

    // 13. `_sync_preempts`, `_sync_all`, `_init`, `_reconcile`, `_shutdown`.
    let _ = writeln!(
        out,
        "static inline void _{prefix}_sync_preempts({ctrl_ty} *c, {env_ty} *env) {{"
    );
    if total_preempts == 0 {
        out.push_str("    (void)c; (void)env;\n}\n\n");
    } else {
        out.push_str("    if (env == NULL) return;\n");
        let mut preempt_slot = 0usize;
        for (ridx, reg) in ctrl.regions.iter().enumerate() {
            let rs = to_snake(&reg.name);
            let ru = rs.to_ascii_uppercase();
            for pr in &reg.preempts {
                let pru = to_snake(&pr.name).to_ascii_uppercase();
                let _ = writeln!(out, "    {{");
                let _ = writeln!(out, "        const bool _now = {}(env);", pr.when_fn);
                let _ = writeln!(out, "        const bool _was = c->_priv_preempt[{preempt_slot}];");
                out.push_str("        if (_now && !_was) {\n");
                let _ = writeln!(out, "            const uint8_t _prev_s = (uint8_t)c->{rs};");
                let _ = writeln!(out, "            _{prefix}_reset_{rs}(c, env);");
                for &rr in &pr.reset_regions {
                    let rrn = to_snake(&ctrl.regions[rr].name);
                    let _ = writeln!(out, "            _{prefix}_reset_{rrn}(c, env);");
                }
                for sc in &pr.scopes {
                    if let Some(en) = &sc.enter {
                        emit_hook_stmt(&mut out, "            ", en, reg, 0, &HashMap::new(), &HashMap::new(), None);
                    }
                }
                let _ = writeln!(out, "            c->_priv_preempt[{preempt_slot}] = true;");
                let _ = writeln!(
                    out,
                    "            _{prefix}_trace_push(c, {ridx}u, {pu}_OK, _prev_s, {pu}_{ru}_{pru}, 0xFDu);"
                );
                out.push_str("        } else if (!_now && _was) {\n");
                for sc in pr.scopes.iter().rev() {
                    if let Some(ex) = &sc.exit {
                        emit_hook_stmt(&mut out, "            ", ex, reg, 0, &HashMap::new(), &HashMap::new(), None);
                    }
                }
                let _ = writeln!(out, "            c->_priv_preempt[{preempt_slot}] = false;");
                let _ = writeln!(
                    out,
                    "            _{prefix}_trace_push(c, {ridx}u, {pu}_OK, {pu}_{ru}_{pru}, (uint8_t)c->{rs}, 0xFDu);"
                );
                out.push_str("        }\n    }\n");
                preempt_slot += 1;
            }
        }
        out.push_str("}\n\n");
    }

    let _ = writeln!(
        out,
        "static inline void _{prefix}_sync_all({ctrl_ty} *c, {env_ty} *env) {{\n    _{prefix}_sync_preempts(c, env);\n    _{prefix}_sync_watches(c, env);\n}}\n"
    );

    let _ = writeln!(
        out,
        "static inline void {prefix}_init({ctrl_ty} *c, {env_ty} *env) {{"
    );
    let _ = writeln!(
        out,
        "#ifdef __cplusplus\n    *c = {ctrl_ty}{{}};\n#else\n    *c = ({ctrl_ty}){{0}};\n#endif"
    );
    out.push_str("    c->_priv_init = true;\n");
    for (ridx, reg) in ctrl.regions.iter().enumerate() {
        let empty_p = HashMap::new();
        emit_enter_chain(
            &mut out,
            "    ",
            ctrl,
            ridx,
            None,
            reg.initial_leaf_state_id,
            &empty_p,
            false,
        );
    }
    if !ctrl.spec.watch_keys.is_empty() {
        out.push_str("    if (env != NULL) {\n");
        for wk in &ctrl.spec.watch_keys {
            let _ = writeln!(out, "        c->_wk_{} = {}(env);", to_snake(&wk.name), wk.read_fn);
        }
        out.push_str("    }\n");
    }
    out.push_str("    (void)env;\n}\n\n");

    let _ = writeln!(
        out,
        "static inline {prefix}_status_t {prefix}_reconcile({ctrl_ty} *c, {env_ty} *env) {{"
    );
    let _ = writeln!(out, "    if (c->_priv_busy) return {pu}_ERR_REENTRANT;");
    out.push_str("    if (env == NULL) return ");
    let _ = writeln!(out, "{pu}_OK;");
    out.push_str("    c->_priv_busy = true;\n");
    let _ = writeln!(out, "    _{prefix}_sync_all(c, env);");
    out.push_str("    c->_priv_busy = false;\n");
    let _ = writeln!(out, "    return {pu}_OK;\n}}\n");

    let _ = writeln!(
        out,
        "static inline {prefix}_status_t {prefix}_shutdown({ctrl_ty} *c, {env_ty} *env) {{"
    );
    out.push_str("    (void)env;\n");
    let _ = writeln!(out, "    if (c->_priv_busy) return {pu}_ERR_REENTRANT;");
    let _ = writeln!(out, "    if (!c->_priv_init) return {pu}_OK;");
    out.push_str("    c->_priv_busy = true;\n");
    let mut pslot = total_preempts;
    for reg in ctrl.regions.iter().rev() {
        for pr in reg.preempts.iter().rev() {
            pslot -= 1;
            let _ = writeln!(out, "    if (c->_priv_preempt[{pslot}]) {{");
            for sc in pr.scopes.iter().rev() {
                if let Some(ex) = &sc.exit {
                    emit_hook_stmt(&mut out, "        ", ex, reg, 0, &HashMap::new(), &HashMap::new(), None);
                }
            }
            let _ = writeln!(out, "        c->_priv_preempt[{pslot}] = false;");
            out.push_str("    }\n");
        }
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        let init_u = to_snake(&reg.states[reg.initial_leaf_state_id].name).to_ascii_uppercase();
        emit_exit_subtree_switch(
            &mut out,
            "    ",
            prefix,
            reg,
            0,
            reg.leaf_state_ids.len() - 1,
            None,
        );
        let _ = writeln!(out, "    c->{rs} = {pu}_{ru}_{init_u};");
    }
    out.push_str("    c->_priv_init = false;\n    c->_priv_busy = false;\n");
    let _ = writeln!(out, "    return {pu}_OK;\n}}\n");

    // 14. Transitions: explicit `(transitions ...)` OR implicit `goto_<state>` + `reenter_<state>`.
    let mut tr_id = 1u8;
    for (ridx, (rdef, reg)) in ctrl.spec.regions.iter().zip(ctrl.regions.iter()).enumerate() {
        let rs = to_snake(&reg.name);
        let ru = rs.to_ascii_uppercase();
        if rdef.has_transitions_block {
            for tr in &rdef.transitions {
                let src_id = reg.name_to_id[&tr.from];
                let (slo, shi) = reg.states[src_id].leaf_range;
                let dst_id = match &tr.target {
                    TransTarget::To(d) => reg.name_to_id[d],
                    TransTarget::Reenter => src_id,
                };
                let dst_leaf = reg.states[dst_id].resolved_initial_leaf;
                let dst_params = &reg.states[dst_leaf].params;
                let mut sig = vec![format!("{ctrl_ty} *c"), format!("{env_ty} *env")];
                let mut pvars = HashMap::new();
                if matches!(tr.target, TransTarget::To(_)) {
                    for p in dst_params {
                        sig.push(format!("{} _arg_{}", p.ty.c_type(prefix, &ctrl.spec.enums), p.name));
                        pvars.insert(p.name.clone(), format!("_arg_{}", p.name));
                    }
                }
                let _ = writeln!(
                    out,
                    "static inline {prefix}_status_t {prefix}_{}({}) {{",
                    to_snake(&tr.name),
                    sig.join(", ")
                );
                let (p_start, p_count) = region_preempt_ranges[ridx];
                let _ = writeln!(out, "    if (c->_priv_busy) return {pu}_ERR_REENTRANT;");
                out.push_str("    c->_priv_busy = true;\n");
                emit_preempt_guard(&mut out, prefix, &pu, ridx, &rs, p_start, p_count, &format!("{tr_id}u"));
                let _ = writeln!(
                    out,
                    "    if (!({})) {{ c->_priv_busy = false; return {pu}_ERR_INVALID_FROM; }}",
                    range_cond(&format!("c->{rs}"), slo, shi)
                );
                let _ = writeln!(out, "    const uint8_t _tr_from = (uint8_t)c->{rs};");
                let _ = writeln!(out, "    const uint8_t _tr_id = {tr_id}u;");
                out.push_str("    (void)_tr_from; (void)_tr_id;\n");
                if matches!(tr.target, TransTarget::Reenter) {
                    for p in dst_params {
                        let cty = p.ty.c_type(prefix, &ctrl.spec.enums);
                        let _ = writeln!(
                            out,
                            "    const {cty} _saved_{} = c->_p.{rs}.{}.{};",
                            p.name,
                            to_snake(&reg.states[dst_leaf].name),
                            p.name
                        );
                        pvars.insert(p.name.clone(), format!("_saved_{}", p.name));
                    }
                    let lca_opt = reg.states[src_id].parent;
                    emit_exit_subtree_switch(&mut out, "    ", prefix, reg, slo, shi, lca_opt);
                    emit_enter_chain(&mut out, "    ", ctrl, ridx, lca_opt, dst_leaf, &pvars, true);
                } else {
                    let is_down = reg.is_descendant_or_self(dst_leaf, src_id) && dst_leaf != src_id;
                    let lca_opt = if is_down {
                        Some(src_id)
                    } else {
                        reg.lca(src_id, dst_leaf)
                    };
                    emit_exit_subtree_switch(&mut out, "    ", prefix, reg, slo, shi, lca_opt);
                    emit_enter_chain(&mut out, "    ", ctrl, ridx, lca_opt, dst_leaf, &pvars, true);
                }
                let du = to_snake(&reg.states[dst_leaf].name).to_ascii_uppercase();
                let _ = writeln!(
                    out,
                    "    _{prefix}_trace_push(c, {ridx}u, {pu}_OK, _tr_from, {pu}_{ru}_{du}, _tr_id);"
                );
                let _ = writeln!(out, "    _{prefix}_sync_all(c, env);");
                out.push_str("    c->_priv_busy = false;\n");
                let _ = writeln!(out, "    return {pu}_OK;\n}}\n");
                tr_id = tr_id.wrapping_add(1);
            }
        } else {
            // Emit `<prefix>_goto_<region>_<state>` (plus unique `<prefix>_goto_<state>` alias).
            for st in &reg.states {
                let ss = to_snake(&st.name);
                let dst_leaf = st.resolved_initial_leaf;
                let dst_params = &reg.states[dst_leaf].params;
                let mut sig = vec![format!("{ctrl_ty} *c"), format!("{env_ty} *env")];
                let mut pvars = HashMap::new();
                let mut fwd_args = vec!["c".to_string(), "env".to_string()];
                for p in dst_params {
                    sig.push(format!("{} _arg_{}", p.ty.c_type(prefix, &ctrl.spec.enums), p.name));
                    pvars.insert(p.name.clone(), format!("_arg_{}", p.name));
                    fwd_args.push(format!("_arg_{}", p.name));
                }
                let full_fn = format!("{prefix}_goto_{rs}_{ss}");
                let _ = writeln!(
                    out,
                    "static inline {prefix}_status_t {full_fn}({}) {{",
                    sig.join(", ")
                );
                let (p_start, p_count) = region_preempt_ranges[ridx];
                let _ = writeln!(out, "    if (c->_priv_busy) return {pu}_ERR_REENTRANT;");
                out.push_str("    c->_priv_busy = true;\n");
                emit_preempt_guard(&mut out, prefix, &pu, ridx, &rs, p_start, p_count, &format!("{tr_id}u"));
                let _ = writeln!(out, "    const uint8_t _tr_from = (uint8_t)c->{rs};");
                let _ = writeln!(out, "    const uint8_t _tr_id = {tr_id}u;");
                out.push_str("    (void)_tr_from; (void)_tr_id;\n");
                if reg.states.iter().all(|s| s.is_leaf) {
                    emit_exit_subtree_switch(
                        &mut out,
                        "    ",
                        prefix,
                        reg,
                        0,
                        reg.leaf_state_ids.len() - 1,
                        None,
                    );
                    emit_enter_chain(&mut out, "    ", ctrl, ridx, None, dst_leaf, &pvars, true);
                } else {
                    let _ = writeln!(out, "    switch (c->{rs}) {{");
                    for &src_sid in &reg.leaf_state_ids {
                        let lu = to_snake(&reg.states[src_sid].name).to_ascii_uppercase();
                        let lca_opt = if src_sid == dst_leaf {
                            reg.states[dst_leaf].parent
                        } else {
                            reg.lca(src_sid, dst_leaf)
                        };
                        let _ = writeln!(out, "    case {pu}_{ru}_{lu}:");
                        emit_exit_region_from_leaf(
                            &mut out,
                            "        ",
                            prefix,
                            reg,
                            src_sid,
                            lca_opt,
                        );
                        emit_enter_chain(
                            &mut out,
                            "        ",
                            ctrl,
                            ridx,
                            lca_opt,
                            dst_leaf,
                            &pvars,
                            true,
                        );
                        let _ = writeln!(out, "        break;");
                    }
                    for pr in &reg.preempts {
                        let pru = to_snake(&pr.name).to_ascii_uppercase();
                        let _ = writeln!(out, "    case {pu}_{ru}_{pru}: break;");
                    }
                    out.push_str("    default: break;\n    }\n");
                }
                let du = to_snake(&reg.states[dst_leaf].name).to_ascii_uppercase();
                let _ = writeln!(
                    out,
                    "    _{prefix}_trace_push(c, {ridx}u, {pu}_OK, _tr_from, {pu}_{ru}_{du}, _tr_id);"
                );
                let _ = writeln!(out, "    _{prefix}_sync_all(c, env);");
                out.push_str("    c->_priv_busy = false;\n");
                let _ = writeln!(out, "    return {pu}_OK;\n}}\n");

                if ctrl.unique_state_names.contains(&st.name) {
                    let _ = writeln!(
                        out,
                        "static inline {prefix}_status_t {prefix}_goto_{ss}({}) {{\n    return {full_fn}({});\n}}\n",
                        sig.join(", "),
                        fwd_args.join(", ")
                    );
                }
                tr_id = tr_id.wrapping_add(1);
            }
        }
    }

    out.push_str("#ifdef __cplusplus\n}\n#endif\n\n");
    let _ = writeln!(out, "#endif /* ERMINEA_CTRL_{pu}_GENERATED_H */");
    out
}
