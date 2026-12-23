//! AST and pure S-expression parser for `.ctrl.ermn` host control-plane specs.

use erminea_spec::{parse_sexp_single, Sexp};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtrlSpec {
    pub name: String,
    pub env_type: String,
    pub enums: Vec<EnumDef>,
    pub policy: Vec<PolicyField>,
    pub regions: Vec<RegionDef>,
    pub watch_keys: Vec<WatchKeyDef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumDef {
    pub name: String,
    pub is_extern: bool,
    pub variants: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtrlTy {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    Enum(usize),
}

impl CtrlTy {
    pub fn size_align(&self) -> (usize, usize) {
        match self {
            Self::Bool | Self::U8 | Self::I8 => (1, 1),
            Self::U16 | Self::I16 => (2, 2),
            Self::U32 | Self::I32 | Self::Enum(_) => (4, 4),
            Self::U64 | Self::I64 => (8, 8),
        }
    }

    pub fn c_type(&self, prefix: &str, enums: &[EnumDef]) -> String {
        match self {
            Self::Bool => "bool".to_string(),
            Self::U8 => "uint8_t".to_string(),
            Self::I8 => "int8_t".to_string(),
            Self::U16 => "uint16_t".to_string(),
            Self::I16 => "int16_t".to_string(),
            Self::U32 => "uint32_t".to_string(),
            Self::I32 => "int32_t".to_string(),
            Self::U64 => "uint64_t".to_string(),
            Self::I64 => "int64_t".to_string(),
            Self::Enum(idx) => {
                let ed = &enums[*idx];
                if ed.is_extern {
                    ed.name.clone()
                } else {
                    format!("{prefix}_{}_t", to_snake(&ed.name))
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDef {
    pub name: String,
    pub ty: CtrlTy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyField {
    pub name: String,
    pub ty: CtrlTy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookCall {
    pub fn_name: String,
    pub args: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeDef {
    pub enter: Option<HookCall>,
    pub exit: Option<HookCall>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoldDef {
    pub tok: String,
    pub ty: CtrlTy,
    pub acquire: HookCall,
    pub release: HookCall,
    pub on_fail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreemptDef {
    pub name: String,
    pub when_fn: String,
    pub reset_regions: Vec<String>,
    pub scopes: Vec<ScopeDef>,
    pub policy_overrides: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateDef {
    pub name: String,
    pub terminal: bool,
    pub params: Vec<ParamDef>,
    pub reset_regions: Vec<String>,
    pub scopes: Vec<ScopeDef>,
    pub holds: Vec<HoldDef>,
    pub policy_overrides: Vec<(String, String)>,
    pub initial_child: Option<String>,
    pub children: Vec<StateDef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransTarget {
    To(String),
    Reenter,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransDef {
    pub name: String,
    pub from: String,
    pub target: TransTarget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionDef {
    pub name: String,
    pub initial_child: String,
    pub preempts: Vec<PreemptDef>,
    pub states: Vec<StateDef>,
    pub transitions: Vec<TransDef>,
    pub has_transitions_block: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchKeyDef {
    pub name: String,
    pub ty: CtrlTy,
    pub read_fn: String,
    pub on_change_fn: String,
}

pub fn to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let chars: Vec<char> = s.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if ch.is_ascii_uppercase() {
            let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
            let prev_upper = i > 0 && chars[i - 1].is_ascii_uppercase();
            if i > 0 && (prev_lower || prev_digit || (prev_upper && next_lower)) {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn to_pascal(s: &str) -> String {
    let mut out = String::new();
    let mut upper_next = true;
    for ch in s.chars() {
        if ch == '_' || ch == '-' {
            upper_next = true;
        } else if upper_next {
            out.push(ch.to_ascii_uppercase());
            upper_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn is_valid_c_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn reject_curly_blocks(src: &str) -> Result<(), String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut in_str = false;
    let mut in_comment = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_comment {
            if b == b'\n' {
                in_comment = false;
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 2;
                }
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }
        match b {
            b';' => in_comment = true,
            b'"' => in_str = true,
            b'{' | b'}' => {
                return Err(format!(
                    "{line}:{col}: `.ctrl.ermn` permits pure S-expressions only; infix `{}` blocks are forbidden",
                    b as char
                ));
            }
            b'\n' => {
                line += 1;
                col = 1;
                i += 1;
                continue;
            }
            _ => {}
        }
        col += 1;
        i += 1;
    }
    Ok(())
}

pub fn load_ctrl_spec_from_path(path: &Path) -> Result<CtrlSpec, String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    parse_ctrl_spec(&src).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_ctrl_spec(src: &str) -> Result<CtrlSpec, String> {
    reject_curly_blocks(src)?;
    let root = parse_sexp_single(src)?;
    let body = root.expect_tagged_list("ctrl")?;
    if body.is_empty() {
        return Err("`(ctrl <name> ...)` requires a name".to_string());
    }
    let name = body[0].as_atom()?.to_string();
    let mut env_type: Option<String> = None;
    let mut enums: Vec<EnumDef> = Vec::new();
    let mut policy_forms: Vec<&[Sexp]> = Vec::new();
    let mut region_forms: Vec<&[Sexp]> = Vec::new();
    let mut watch_forms: Vec<&[Sexp]> = Vec::new();

    for item in &body[1..] {
        let lst = item.as_list()?;
        let head = lst
            .first()
            .ok_or_else(|| item.err("empty form inside `(ctrl ...)`"))?
            .as_atom()?;
        match head {
            "env" => {
                if lst.len() != 2 {
                    return Err(item.err("expected `(env <CEnvType>)`"));
                }
                if env_type.is_some() {
                    return Err(item.err("duplicate `(env ...)` declaration"));
                }
                env_type = Some(lst[1].as_atom()?.to_string());
            }
            "enum" | "extern_enum" => {
                if lst.len() != 3 {
                    return Err(item.err(format!("expected `({head} <Name> (<V1> ...))`")));
                }
                let ename = lst[1].as_atom()?.to_string();
                let vlist = lst[2].as_list()?;
                if vlist.is_empty() {
                    return Err(item.err(format!("enum `{ename}` must declare at least one variant")));
                }
                let mut variants = Vec::with_capacity(vlist.len());
                for v in vlist {
                    variants.push(v.as_atom()?.to_string());
                }
                enums.push(EnumDef {
                    name: ename,
                    is_extern: head == "extern_enum",
                    variants,
                });
            }
            "policy" => policy_forms.push(&lst[1..]),
            "region" => region_forms.push(&lst[1..]),
            "watch_key" => watch_forms.push(&lst[1..]),
            other => {
                return Err(item.err(format!("unknown `(ctrl ...)` form `({other} ...)`")));
            }
        }
    }

    let env_type = env_type.ok_or_else(|| "missing required `(env <CEnvType>)`".to_string())?;
    if region_forms.is_empty() {
        return Err("`(ctrl ...)` requires at least one `(region ...)`".to_string());
    }

    let mut policy = Vec::new();
    for pf in policy_forms {
        for entry in pf {
            let pair = entry.as_list()?;
            if pair.len() != 2 {
                return Err(entry.err("policy field must be `(<field> <ty>)`"));
            }
            policy.push(PolicyField {
                name: pair[0].as_atom()?.to_string(),
                ty: parse_ty(&pair[1], &enums)?,
            });
        }
    }

    let mut regions = Vec::with_capacity(region_forms.len());
    for rf in region_forms {
        regions.push(parse_region(rf, &enums)?);
    }

    let mut watch_keys = Vec::with_capacity(watch_forms.len());
    for wf in watch_forms {
        watch_keys.push(parse_watch_key(wf, &enums)?);
    }

    Ok(CtrlSpec {
        name,
        env_type,
        enums,
        policy,
        regions,
        watch_keys,
    })
}

fn parse_ty(sexp: &Sexp, enums: &[EnumDef]) -> Result<CtrlTy, String> {
    let a = sexp.as_atom()?;
    match a {
        "bool" => Ok(CtrlTy::Bool),
        "u8" => Ok(CtrlTy::U8),
        "i8" => Ok(CtrlTy::I8),
        "u16" => Ok(CtrlTy::U16),
        "i16" => Ok(CtrlTy::I16),
        "u32" => Ok(CtrlTy::U32),
        "i32" => Ok(CtrlTy::I32),
        "u64" => Ok(CtrlTy::U64),
        "i64" => Ok(CtrlTy::I64),
        other => {
            if let Some(idx) = enums.iter().position(|e| e.name == other) {
                Ok(CtrlTy::Enum(idx))
            } else {
                Err(sexp.err(format!("unknown control type `{other}`")))
            }
        }
    }
}

fn parse_hook_call(items: &[Sexp], form_name: &str, origin: &Sexp) -> Result<HookCall, String> {
    if items.is_empty() || items.len() > 2 {
        return Err(origin.err(format!("expected `({form_name} <fn_name> [(<arg>...)])`")));
    }
    let fn_name = items[0].as_atom()?.to_string();
    let mut args = Vec::new();
    if items.len() == 2 {
        for a in items[1].as_list()? {
            args.push(a.as_atom()?.to_string());
        }
    }
    Ok(HookCall { fn_name, args })
}

fn parse_scope(items: &[Sexp], origin: &Sexp) -> Result<ScopeDef, String> {
    let mut enter = None;
    let mut exit = None;
    for sub in items {
        let lst = sub.as_list()?;
        let head = lst
            .first()
            .ok_or_else(|| sub.err("empty clause inside `(scope ...)`"))?
            .as_atom()?;
        match head {
            "enter" => {
                if enter.is_some() {
                    return Err(sub.err("duplicate `(enter ...)` in `(scope ...)`"));
                }
                enter = Some(parse_hook_call(&lst[1..], "enter", sub)?);
            }
            "exit" => {
                if exit.is_some() {
                    return Err(sub.err("duplicate `(exit ...)` in `(scope ...)`"));
                }
                exit = Some(parse_hook_call(&lst[1..], "exit", sub)?);
            }
            other => return Err(sub.err(format!("unknown `(scope ...)` clause `{other}`"))),
        }
    }
    if enter.is_none() && exit.is_none() {
        return Err(origin.err("`(scope ...)` requires at least `(enter ...)` or `(exit ...)`"));
    }
    Ok(ScopeDef { enter, exit })
}

fn parse_hold(items: &[Sexp], enums: &[EnumDef], origin: &Sexp) -> Result<HoldDef, String> {
    if items.len() < 3 {
        return Err(origin.err(
            "expected `(hold <tok> <ty> (acquire ...) (release ...) (on_fail <State>))`",
        ));
    }
    let tok = items[0].as_atom()?.to_string();
    let ty = parse_ty(&items[1], enums)?;
    let mut acquire = None;
    let mut release = None;
    let mut on_fail = None;
    for sub in &items[2..] {
        let lst = sub.as_list()?;
        let head = lst
            .first()
            .ok_or_else(|| sub.err("empty clause inside `(hold ...)`"))?
            .as_atom()?;
        match head {
            "acquire" => acquire = Some(parse_hook_call(&lst[1..], "acquire", sub)?),
            "release" => release = Some(parse_hook_call(&lst[1..], "release", sub)?),
            "on_fail" => {
                if lst.len() != 2 {
                    return Err(sub.err("expected `(on_fail <FallbackState>)`"));
                }
                on_fail = Some(lst[1].as_atom()?.to_string());
            }
            other => return Err(sub.err(format!("unknown `(hold ...)` clause `{other}`"))),
        }
    }
    Ok(HoldDef {
        tok,
        ty,
        acquire: acquire.ok_or_else(|| origin.err("`(hold ...)` missing `(acquire ...)`"))?,
        release: release.ok_or_else(|| origin.err("`(hold ...)` missing `(release ...)`"))?,
        on_fail: on_fail.ok_or_else(|| origin.err("`(hold ...)` missing `(on_fail ...)`"))?,
    })
}

fn parse_reset(items: &[Sexp], origin: &Sexp) -> Result<Vec<String>, String> {
    if items.len() != 1 {
        return Err(origin.err("expected `(on_enter (reset <region>...))`"));
    }
    let rst = items[0].expect_tagged_list("reset")?;
    let mut out = Vec::with_capacity(rst.len());
    for r in rst {
        out.push(r.as_atom()?.to_string());
    }
    Ok(out)
}

fn parse_policy_overrides(items: &[Sexp]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::with_capacity(items.len());
    for entry in items {
        let pair = entry.as_list()?;
        if pair.len() != 2 {
            return Err(entry.err("policy override must be `(<field> <value>)`"));
        }
        out.push((
            pair[0].as_atom()?.to_string(),
            pair[1].as_atom()?.to_string(),
        ));
    }
    Ok(out)
}

fn parse_preempt(items: &[Sexp], origin: &Sexp) -> Result<PreemptDef, String> {
    if items.is_empty() {
        return Err(origin.err("`(preempt <Name> (when <fn>) ...)` requires a name"));
    }
    let name = items[0].as_atom()?.to_string();
    let mut when_fn = None;
    let mut reset_regions = Vec::new();
    let mut scopes = Vec::new();
    let mut policy_overrides = Vec::new();
    for sub in &items[1..] {
        let lst = sub.as_list()?;
        let head = lst
            .first()
            .ok_or_else(|| sub.err("empty clause inside `(preempt ...)`"))?
            .as_atom()?;
        match head {
            "when" => {
                if lst.len() != 2 {
                    return Err(sub.err("expected `(when <c_pred_fn>)`"));
                }
                when_fn = Some(lst[1].as_atom()?.to_string());
            }
            "on_enter" => reset_regions.extend(parse_reset(&lst[1..], sub)?),
            "scope" => scopes.push(parse_scope(&lst[1..], sub)?),
            "policy" => policy_overrides.extend(parse_policy_overrides(&lst[1..])?),
            other => return Err(sub.err(format!("unknown `(preempt ...)` clause `{other}`"))),
        }
    }
    Ok(PreemptDef {
        name,
        when_fn: when_fn.ok_or_else(|| origin.err("`(preempt ...)` missing `(when <fn>)`"))?,
        reset_regions,
        scopes,
        policy_overrides,
    })
}

fn parse_state(items: &[Sexp], enums: &[EnumDef], origin: &Sexp) -> Result<StateDef, String> {
    if items.is_empty() {
        return Err(origin.err("`(state <Name> ...)` requires a name"));
    }
    let name = items[0].as_atom()?.to_string();
    let mut terminal = false;
    let mut params = Vec::new();
    let mut reset_regions = Vec::new();
    let mut scopes = Vec::new();
    let mut holds = Vec::new();
    let mut policy_overrides = Vec::new();
    let mut initial_child = None;
    let mut children = Vec::new();

    for sub in &items[1..] {
        let lst = sub.as_list()?;
        let head = lst
            .first()
            .ok_or_else(|| sub.err("empty clause inside `(state ...)`"))?
            .as_atom()?;
        match head {
            "terminal" => {
                if lst.len() != 1 {
                    return Err(sub.err("expected `(terminal)`"));
                }
                terminal = true;
            }
            "params" => {
                for p in &lst[1..] {
                    let pair = p.as_list()?;
                    if pair.len() != 2 {
                        return Err(p.err("param must be `(<name> <ty>)`"));
                    }
                    params.push(ParamDef {
                        name: pair[0].as_atom()?.to_string(),
                        ty: parse_ty(&pair[1], enums)?,
                    });
                }
            }
            "on_enter" => reset_regions.extend(parse_reset(&lst[1..], sub)?),
            "scope" => scopes.push(parse_scope(&lst[1..], sub)?),
            "hold" => holds.push(parse_hold(&lst[1..], enums, sub)?),
            "policy" => policy_overrides.extend(parse_policy_overrides(&lst[1..])?),
            "initial" => {
                if lst.len() != 2 {
                    return Err(sub.err("expected `(initial <ChildState>)`"));
                }
                if initial_child.is_some() {
                    return Err(sub.err("duplicate `(initial ...)` in state"));
                }
                initial_child = Some(lst[1].as_atom()?.to_string());
            }
            "state" => children.push(parse_state(&lst[1..], enums, sub)?),
            other => return Err(sub.err(format!("unknown `(state ...)` clause `{other}`"))),
        }
    }

    Ok(StateDef {
        name,
        terminal,
        params,
        reset_regions,
        scopes,
        holds,
        policy_overrides,
        initial_child,
        children,
    })
}

fn parse_transitions(items: &[Sexp]) -> Result<Vec<TransDef>, String> {
    let mut out = Vec::with_capacity(items.len());
    for sub in items {
        let lst = sub.expect_tagged_list("trans")?;
        if lst.len() != 3 {
            return Err(sub.err("expected `(trans <name> (from <Src>) (to <Dst>)|(reenter))`"));
        }
        let name = lst[0].as_atom()?.to_string();
        let from_l = lst[1].expect_tagged_list("from")?;
        if from_l.len() != 1 {
            return Err(lst[1].err("expected `(from <Src>)`"));
        }
        let from = from_l[0].as_atom()?.to_string();
        let tgt_l = lst[2].as_list()?;
        let target = match tgt_l.first().and_then(|s| s.as_atom().ok()) {
            Some("to") if tgt_l.len() == 2 => TransTarget::To(tgt_l[1].as_atom()?.to_string()),
            Some("reenter") if tgt_l.len() == 1 => TransTarget::Reenter,
            _ => return Err(lst[2].err("expected `(to <Dst>)` or `(reenter)`")),
        };
        out.push(TransDef { name, from, target });
    }
    Ok(out)
}

fn parse_region(items: &[Sexp], enums: &[EnumDef]) -> Result<RegionDef, String> {
    if items.is_empty() {
        return Err("`(region <name> ...)` requires a name".to_string());
    }
    let name = items[0].as_atom()?.to_string();
    let mut initial_child = None;
    let mut preempts = Vec::new();
    let mut states = Vec::new();
    let mut transitions = Vec::new();
    let mut has_transitions_block = false;

    for sub in &items[1..] {
        let lst = sub.as_list()?;
        let head = lst
            .first()
            .ok_or_else(|| sub.err("empty clause inside `(region ...)`"))?
            .as_atom()?;
        match head {
            "initial" => {
                if lst.len() != 2 {
                    return Err(sub.err("expected `(initial <StateName>)`"));
                }
                if initial_child.is_some() {
                    return Err(sub.err("duplicate `(initial ...)` in region"));
                }
                initial_child = Some(lst[1].as_atom()?.to_string());
            }
            "preempt" => preempts.push(parse_preempt(&lst[1..], sub)?),
            "state" => states.push(parse_state(&lst[1..], enums, sub)?),
            "transitions" => {
                has_transitions_block = true;
                transitions.extend(parse_transitions(&lst[1..])?);
            }
            other => return Err(sub.err(format!("unknown `(region ...)` clause `{other}`"))),
        }
    }

    let initial_child =
        initial_child.ok_or_else(|| format!("region `{name}` missing required `(initial ...)`"))?;
    if states.is_empty() {
        return Err(format!("region `{name}` must declare at least one `(state ...)`"));
    }

    Ok(RegionDef {
        name,
        initial_child,
        preempts,
        states,
        transitions,
        has_transitions_block,
    })
}

fn parse_watch_key(items: &[Sexp], enums: &[EnumDef]) -> Result<WatchKeyDef, String> {
    if items.len() != 4 {
        return Err(
            "expected `(watch_key <name> <ty> (read <fn>) (on_change <fn>))`".to_string(),
        );
    }
    let name = items[0].as_atom()?.to_string();
    let ty = parse_ty(&items[1], enums)?;
    let r = items[2].expect_tagged_list("read")?;
    let oc = items[3].expect_tagged_list("on_change")?;
    if r.len() != 1 || oc.len() != 1 {
        return Err("expected `(read <fn>)` and `(on_change <fn>)`".to_string());
    }
    Ok(WatchKeyDef {
        name,
        ty,
        read_fn: r[0].as_atom()?.to_string(),
        on_change_fn: oc[0].as_atom()?.to_string(),
    })
}
