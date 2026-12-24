//! Zero-branch layout- & loop-schedule-specialized C11 emitter for `(foreign_table ...)` and
//! bounded imperative host procedures `(proc ...)` (`aos` <-> `soa` <-> `(groups ...)`),
//! supporting typed `slice`/`mut_slice`, scalar `(out <ty>)` output pointers, unaligned LE/BE
//! wire codecs, `copy_slice`/`fill_slice`, `(returns void)`, `(proc_schedule ...)` loop pragmas,
//! and compositional intra-module `proc` calls.

use crate::host_c_common::{emit_c11_domains, find_group_for_field, strip_outer_parens};
use erminea_spec::host_proc::{
    ByteCodecOp, CallAssignKind, HostConstVal, HostForeignTableDef, HostProcDef, ProcBinOp,
    ProcCallArg, ProcExpr, ProcLogicOp, ProcParamTy, ProcRetTy, ProcStmt, ProcValTy,
};
use erminea_spec::host_proto::{
    HostFieldTy, HostLayoutMode, HostProcSchedule, HostScalarTy, HostScheduleDef,
    HostSingleOwnerDef, HostSpecModule, ProcVectorizeMode,
};
use std::fmt::Write as _;

pub fn proc_touched_foreign_tables<'a>(
    spec: &'a HostSpecModule,
    proc_def: &HostProcDef,
) -> Vec<(&'a HostForeignTableDef, bool)> {
    let mut out = Vec::new();
    for ft in &spec.foreign_tables {
        let is_w = proc_def.fk_writes.iter().any(|(t, _)| t == &ft.name);
        let is_r = proc_def.fk_reads.iter().any(|(t, _)| t == &ft.name);
        if is_w || is_r {
            out.push((ft, is_w));
        }
    }
    out
}

fn proc_col_lval(mode: &HostLayoutMode, col: &str, idx_c: &str) -> String {
    match mode {
        HostLayoutMode::Aos => format!("_rows[{idx_c}]._f_{col}"),
        HostLayoutMode::Soa => format!("_col_{col}[{idx_c}]"),
        HostLayoutMode::Groups(gs) => {
            let g = find_group_for_field(gs, col);
            if g.fields.len() == 1 {
                format!("_col_{col}[{idx_c}]")
            } else {
                format!("_grp_{}[{idx_c}]._f_{col}", g.name)
            }
        }
    }
}

fn c_val_zero(ty: ProcValTy) -> String {
    match ty {
        ProcValTy::Bool => "false".to_string(),
        ProcValTy::Scalar(s) => format!("({})0", s.c_type()),
    }
}

fn emit_c_int_lit(iv: i128, ty: HostScalarTy) -> String {
    match ty {
        HostScalarTy::U8 => format!("((uint8_t){}u)", (iv as i64 as u8)),
        HostScalarTy::U16 => format!("((uint16_t){}u)", (iv as i64 as u16)),
        HostScalarTy::I16 => format!("((int16_t){})", (iv as i64 as i16)),
        HostScalarTy::U32 => format!("((uint32_t){}u)", (iv as i64 as u32)),
        HostScalarTy::U64 => format!("((uint64_t){}ull)", (iv as u64)),
        HostScalarTy::I32 => {
            let v = iv as i64 as i32;
            if v == i32::MIN {
                "(-2147483647 - 1)".to_string()
            } else {
                format!("((int32_t){v})")
            }
        }
        HostScalarTy::I64 => {
            let v = iv as i64;
            if v == i64::MIN {
                "(-9223372036854775807LL - 1LL)".to_string()
            } else {
                format!("((int64_t){v}LL)")
            }
        }
        HostScalarTy::F32 => emit_c_f32_lit(iv as f32),
        HostScalarTy::F64 => emit_c_f64_lit(iv as f64),
    }
}

fn emit_c_f32_lit(fv: f32) -> String {
    let mut s = format!("{fv:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s.push('f');
    s
}

pub(crate) fn emit_c_f64_lit(fv: f64) -> String {
    let mut s = format!("{fv:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

fn emit_c_byte_string_lit(pat: &[u8], lowercase_ascii: bool) -> String {
    let mut out = String::with_capacity(pat.len() * 2 + 2);
    out.push('"');
    for (idx, &raw_b) in pat.iter().enumerate() {
        let b = if lowercase_ascii {
            raw_b.to_ascii_lowercase()
        } else {
            raw_b
        };
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'?' => out.push_str("\\?"),
            0x20..=0x7E => out.push(b as char),
            _ => {
                out.push_str(&format!("\\x{b:02x}"));
                // Split adjacent string literal if next byte could be parsed as hex digit in C11!
                if pat
                    .get(idx + 1)
                    .is_some_and(|nb| nb.is_ascii_hexdigit())
                {
                    out.push_str("\"\"");
                }
            }
        }
    }
    out.push('"');
    out
}

pub fn emit_host_domains_c11(spec: &HostSpecModule, out: &mut String) {
    emit_c11_domains(out, "HOST_DOMAINS", &spec.name, &spec.domains);
}

pub fn emit_host_consts_c11(out: &mut String, spec: &HostSpecModule) {
    if spec.consts.is_empty() {
        return;
    }
    let prefix_up = spec.name.to_uppercase();
    let mut emitted_any = false;
    for c in &spec.consts {
        let owned_by_domain = spec
            .domains
            .iter()
            .any(|d| d.const_entries().iter().any(|(cn, _)| cn == &c.name));
        if owned_by_domain {
            continue;
        }
        let val_c = match c.val {
            HostConstVal::Int(iv) => emit_c_int_lit(iv, c.ty),
            HostConstVal::Float(fv) => {
                if c.ty == HostScalarTy::F64 {
                    emit_c_f64_lit(fv)
                } else {
                    emit_c_f32_lit(fv as f32)
                }
            }
        };
        let _ = writeln!(out, "#define {prefix_up}_{} {val_c}", c.name);
        emitted_any = true;
    }
    if emitted_any {
        out.push('\n');
    }
}

fn byte_reader_c_name(op: ByteCodecOp) -> &'static str {
    match op {
        ByteCodecOp::U8 => "erminea_read_u8",
        ByteCodecOp::U16Le => "erminea_read_u16_le",
        ByteCodecOp::U16Be => "erminea_read_u16_be",
        ByteCodecOp::U32Le => "erminea_read_u32_le",
        ByteCodecOp::U32Be => "erminea_read_u32_be",
        ByteCodecOp::U64Le => "erminea_read_u64_le",
        ByteCodecOp::U64Be => "erminea_read_u64_be",
    }
}

fn byte_writer_c_name(op: ByteCodecOp) -> &'static str {
    match op {
        ByteCodecOp::U8 => "erminea_write_u8",
        ByteCodecOp::U16Le => "erminea_write_u16_le",
        ByteCodecOp::U16Be => "erminea_write_u16_be",
        ByteCodecOp::U32Le => "erminea_write_u32_le",
        ByteCodecOp::U32Be => "erminea_write_u32_be",
        ByteCodecOp::U64Le => "erminea_write_u64_le",
        ByteCodecOp::U64Be => "erminea_write_u64_be",
    }
}

fn emit_proc_call_c(
    spec: &HostSpecModule,
    callee: &str,
    args: &[ProcCallArg],
    mode: &HostLayoutMode,
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> String {
    emit_proc_call_c_env(spec, callee, args, mode, &[], &[], prelude, seq, indent)
}

#[allow(clippy::too_many_arguments)]
fn emit_proc_call_c_env(
    spec: &HostSpecModule,
    callee: &str,
    args: &[ProcCallArg],
    mode: &HostLayoutMode,
    env: &[(String, String)],
    ens_olds: &[&ProcExpr],
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> String {
    let so = spec.single_owner.as_ref().unwrap();
    let callee_def = so.procs.iter().find(|p| p.name == callee).unwrap();
    let mut c_args = Vec::new();
    if so.has_target_table() {
        c_args.push("_t".to_string());
    }
    for (ft, _) in proc_touched_foreign_tables(spec, callee_def) {
        c_args.push(format!("_fk_tbl_{}", ft.name));
    }
    for a in args {
        match a {
            ProcCallArg::Expr(e) => {
                c_args.push(emit_proc_expr_c_env(spec, e, mode, env, ens_olds, prelude, seq, indent))
            }
            ProcCallArg::OutTarget {
                name,
                is_caller_out,
                ..
            } => {
                if *is_caller_out {
                    c_args.push(format!("_out_{name}"));
                } else {
                    c_args.push(format!("&_v_{name}"));
                }
            }
            ProcCallArg::SliceVar { param_name, .. } => c_args.push(format!("_v_{param_name}")),
        }
    }
    format!("{}_proc_{callee}({})", spec.name, c_args.join(", "))
}

fn collect_ensures_olds<'a>(e: &'a ProcExpr, out: &mut Vec<&'a ProcExpr>) {
    match e {
        ProcExpr::Old(..) => out.push(e),
        ProcExpr::BoolLit(_)
        | ProcExpr::IntLit(_, _)
        | ProcExpr::FloatLit(_, _)
        | ProcExpr::Var(_, _)
        | ProcExpr::OutRead(_, _)
        | ProcExpr::SliceUnchanged { .. } => {}
        ProcExpr::ColAt { idx, .. }
        | ProcExpr::SliceAt { idx, .. }
        | ProcExpr::FkAt { idx, .. } => collect_ensures_olds(idx, out),
        ProcExpr::ByteRead { pos, .. } => collect_ensures_olds(pos, out),
        ProcExpr::SliceEqLit { off, sub_len, .. } => {
            collect_ensures_olds(off, out);
            if let Some(sl) = sub_len {
                collect_ensures_olds(sl, out);
            }
        }
        ProcExpr::PureProcCall { args, .. } => {
            for a in args {
                if let ProcCallArg::Expr(ae) = a {
                    collect_ensures_olds(ae, out);
                }
            }
        }
        ProcExpr::Cast { src, .. } => collect_ensures_olds(src, out),
        ProcExpr::Neg(inner, _)
        | ProcExpr::Abs(inner, _)
        | ProcExpr::BitNot(inner, _)
        | ProcExpr::Not(inner) => collect_ensures_olds(inner, out),
        ProcExpr::BinOp(_, l, r, _)
        | ProcExpr::MinMax { lhs: l, rhs: r, .. }
        | ProcExpr::Cmp(_, l, r, _)
        | ProcExpr::Logic(_, l, r) => {
            collect_ensures_olds(l, out);
            collect_ensures_olds(r, out);
        }
        ProcExpr::Clamp { x, lo, hi, .. } => {
            collect_ensures_olds(x, out);
            collect_ensures_olds(lo, out);
            collect_ensures_olds(hi, out);
        }
        ProcExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            collect_ensures_olds(cond, out);
            collect_ensures_olds(then_e, out);
            collect_ensures_olds(else_e, out);
        }
        ProcExpr::Let(bindings, body, _) => {
            for (_, ve, _) in bindings {
                collect_ensures_olds(ve, out);
            }
            collect_ensures_olds(body, out);
        }
    }
}

fn emit_proc_expr_c(
    spec: &HostSpecModule,
    e: &ProcExpr,
    mode: &HostLayoutMode,
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> String {
    emit_proc_expr_c_env(spec, e, mode, &[], &[], prelude, seq, indent)
}

fn emit_proc_ensures_expr_c(
    spec: &HostSpecModule,
    e: &ProcExpr,
    mode: &HostLayoutMode,
    ens_olds: &[&ProcExpr],
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> String {
    emit_proc_expr_c_env(spec, e, mode, &[], ens_olds, prelude, seq, indent)
}

fn emit_proc_expr_c_env(
    spec: &HostSpecModule,
    e: &ProcExpr,
    mode: &HostLayoutMode,
    env: &[(String, String)],
    ens_olds: &[&ProcExpr],
    prelude: &mut String,
    seq: &mut usize,
    indent: &str,
) -> String {
    match e {
        ProcExpr::Old(..) => {
            let idx = ens_olds
                .iter()
                .position(|p| std::ptr::eq(*p, e))
                .expect("old(...) collected in ensures");
            format!("_ermn_old_{idx}")
        }
        ProcExpr::SliceUnchanged { .. } => "true".to_string(),
        ProcExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
        ProcExpr::IntLit(iv, ty) => emit_c_int_lit(*iv, *ty),
        ProcExpr::FloatLit(fv, ty) => {
            if *ty == HostScalarTy::F64 {
                emit_c_f64_lit(*fv)
            } else {
                emit_c_f32_lit(*fv as f32)
            }
        }
        ProcExpr::Var(name, _) => {
            if let Some((_, bound)) = env.iter().rev().find(|(k, _)| k == name) {
                bound.clone()
            } else {
                format!("_v_{name}")
            }
        }
        ProcExpr::OutRead(name, _) => format!("_v_{name}"),
        ProcExpr::Let(bindings, body, _ty) => {
            let mut next_env = env.to_vec();
            for (name, ve, vty) in bindings {
                let vc = emit_proc_expr_c_env(spec, ve, mode, &next_env, ens_olds, prelude, seq, indent);
                *seq += 1;
                let sym = format!("_ermn_let_{}", *seq);
                let _ = writeln!(prelude, "{indent}const {} {sym} = {vc};\n{indent}(void){sym};", vty.c_type());
                next_env.push((name.clone(), sym));
            }
            emit_proc_expr_c_env(spec, body, mode, &next_env, ens_olds, prelude, seq, indent)
        }
        ProcExpr::ColAt { col, idx, .. } => {
            let idx_c = emit_proc_expr_c_env(spec, idx, mode, env, ens_olds, prelude, seq, indent);
            proc_col_lval(mode, col, &idx_c)
        }
        ProcExpr::SliceAt {
            slice_param, idx, ..
        } => {
            let idx_c = emit_proc_expr_c_env(spec, idx, mode, env, ens_olds, prelude, seq, indent);
            format!("_v_{slice_param}[{idx_c}]")
        }
        ProcExpr::FkAt {
            fk_table,
            field,
            idx,
            ..
        } => {
            let idx_c = emit_proc_expr_c_env(spec, idx, mode, env, ens_olds, prelude, seq, indent);
            format!("_fk_{}_{fk_table}_{field}[{idx_c}]", fk_table.len())
        }
        ProcExpr::ByteRead {
            slice_param,
            pos,
            op,
            ..
        } => {
            let pos_c = emit_proc_expr_c_env(spec, pos, mode, env, ens_olds, prelude, seq, indent);
            format!("{}(_v_{slice_param}, {pos_c})", byte_reader_c_name(*op))
        }
        ProcExpr::SliceEqLit {
            slice_param,
            len_param,
            off,
            sub_len,
            pat,
            ascii_ci,
        } => {
            let off_c = emit_proc_expr_c_env(spec, off, mode, env, ens_olds, prelude, seq, indent);
            let pat_c = emit_c_byte_string_lit(pat, *ascii_ci);
            let plen = pat.len() as u32;
            match (sub_len, *ascii_ci) {
                (Some(sub_e), false) => {
                    let sub_c = emit_proc_expr_c_env(spec, sub_e, mode, env, ens_olds, prelude, seq, indent);
                    format!("erminea_eq_bytes(_v_{slice_param}, {off_c}, {sub_c}, {pat_c}, {plen}u)")
                }
                (Some(sub_e), true) => {
                    let sub_c = emit_proc_expr_c_env(spec, sub_e, mode, env, ens_olds, prelude, seq, indent);
                    format!("erminea_eq_ascii_ci(_v_{slice_param}, {off_c}, {sub_c}, (const uint8_t *){pat_c}, {plen}u)")
                }
                (None, false) => {
                    format!("erminea_starts_with(_v_{slice_param}, _v_{len_param}, {off_c}, {pat_c}, {plen}u)")
                }
                (None, true) => {
                    format!("erminea_starts_with_ci(_v_{slice_param}, _v_{len_param}, {off_c}, (const uint8_t *){pat_c}, {plen}u)")
                }
            }
        }
        ProcExpr::PureProcCall { callee, args, .. } => {
            emit_proc_call_c_env(spec, callee, args, mode, env, ens_olds, prelude, seq, indent)
        }
        ProcExpr::Cast {
            src,
            src_ty,
            dst_ty,
        } => {
            let sc = emit_proc_expr_c_env(spec, src, mode, env, ens_olds, prelude, seq, indent);
            if *src_ty == HostScalarTy::F32 && !dst_ty.is_float() {
                format!("erminea_f32_to_{}({sc})", dst_ty.as_str())
            } else if *src_ty == HostScalarTy::F64 && !dst_ty.is_float() {
                format!("erminea_f64_to_{}({sc})", dst_ty.as_str())
            } else if *src_ty == HostScalarTy::F64 && *dst_ty == HostScalarTy::F32 {
                format!("erminea_f64_to_f32({sc})")
            } else {
                format!("(({})({sc}))", dst_ty.c_type())
            }
        }
        ProcExpr::Neg(inner, ty) => {
            let ic = emit_proc_expr_c_env(spec, inner, mode, env, ens_olds, prelude, seq, indent);
            match ty {
                HostScalarTy::I32 => format!("((int32_t)(0u - (uint32_t)({ic})))"),
                HostScalarTy::I64 => format!("((int64_t)(0ull - (uint64_t)({ic})))"),
                HostScalarTy::I16 => {
                    format!("((int16_t)(uint16_t)(0u - (uint32_t)(uint16_t)({ic})))")
                }
                _ => format!("(-({ic}))"),
            }
        }
        ProcExpr::Abs(inner, ty) => {
            let ic = emit_proc_expr_c_env(spec, inner, mode, env, ens_olds, prelude, seq, indent);
            match ty {
                HostScalarTy::I16 => format!("erminea_abs_i16({ic})"),
                HostScalarTy::I32 => format!("erminea_abs_i32({ic})"),
                HostScalarTy::I64 => format!("erminea_abs_i64({ic})"),
                HostScalarTy::F32 => format!("erminea_abs_f32({ic})"),
                HostScalarTy::F64 => format!("erminea_abs_f64({ic})"),
                _ => ic,
            }
        }
        ProcExpr::BitNot(inner, ty) => {
            let ic = emit_proc_expr_c_env(spec, inner, mode, env, ens_olds, prelude, seq, indent);
            format!("(({})(~({ic})))", ty.c_type())
        }
        ProcExpr::Not(inner) => {
            let ic = emit_proc_expr_c_env(spec, inner, mode, env, ens_olds, prelude, seq, indent);
            format!("(!({ic}))")
        }
        ProcExpr::BinOp(op, lhs, rhs, ty) => {
            let lc = emit_proc_expr_c_env(spec, lhs, mode, env, ens_olds, prelude, seq, indent);
            let rc = emit_proc_expr_c_env(spec, rhs, mode, env, ens_olds, prelude, seq, indent);
            if matches!(op, ProcBinOp::Add | ProcBinOp::Sub | ProcBinOp::Mul)
                && (ty.is_signed_int() || matches!(ty, HostScalarTy::U8 | HostScalarTy::U16))
            {
                let sym = match op {
                    ProcBinOp::Add => "+",
                    ProcBinOp::Sub => "-",
                    ProcBinOp::Mul => "*",
                    _ => unreachable!(),
                };
                return match ty {
                    HostScalarTy::U8 => format!(
                        "((uint8_t)(((uint32_t)({lc}) {sym} (uint32_t)({rc})) & 0xFFu))"
                    ),
                    HostScalarTy::U16 => format!(
                        "((uint16_t)(((uint32_t)({lc}) {sym} (uint32_t)({rc})) & 0xFFFFu))"
                    ),
                    HostScalarTy::I16 => format!(
                        "((int16_t)(uint16_t)((uint32_t)(uint16_t)({lc}) {sym} (uint32_t)(uint16_t)({rc})))"
                    ),
                    HostScalarTy::I32 => {
                        format!("((int32_t)((uint32_t)({lc}) {sym} (uint32_t)({rc})))")
                    }
                    HostScalarTy::I64 => {
                        format!("((int64_t)((uint64_t)({lc}) {sym} (uint64_t)({rc})))")
                    }
                    _ => unreachable!(),
                };
            }
            if matches!(op, ProcBinOp::Div | ProcBinOp::Rem) && !ty.is_float() {
                let kind = if matches!(op, ProcBinOp::Div) { "div" } else { "rem" };
                return format!("erminea_{kind}_{}({lc}, {rc})", ty.as_str());
            }
            if matches!(op, ProcBinOp::Shl) {
                let mask = ty.bit_width() - 1;
                return match ty {
                    HostScalarTy::U8 => {
                        format!("((uint8_t)(((uint32_t)({lc}) << ((uint32_t)({rc}) & {mask}u)) & 0xFFu))")
                    }
                    HostScalarTy::U16 => {
                        format!("((uint16_t)(((uint32_t)({lc}) << ((uint32_t)({rc}) & {mask}u)) & 0xFFFFu))")
                    }
                    HostScalarTy::I16 => {
                        format!("((int16_t)(uint16_t)(((uint32_t)(uint16_t)({lc}) << ((uint32_t)({rc}) & {mask}u)) & 0xFFFFu))")
                    }
                    HostScalarTy::U32 => {
                        format!("((uint32_t)({lc}) << ((uint32_t)({rc}) & {mask}u))")
                    }
                    HostScalarTy::I32 => {
                        format!("((int32_t)((uint32_t)({lc}) << ((uint32_t)({rc}) & {mask}u)))")
                    }
                    HostScalarTy::U64 => {
                        format!("((uint64_t)({lc}) << ((uint64_t)({rc}) & {mask}u))")
                    }
                    HostScalarTy::I64 => {
                        format!("((int64_t)((uint64_t)({lc}) << ((uint64_t)({rc}) & {mask}u)))")
                    }
                    HostScalarTy::F32 | HostScalarTy::F64 => unreachable!(),
                };
            }
            if matches!(op, ProcBinOp::Shr) {
                let mask = ty.bit_width() - 1;
                return match ty {
                    HostScalarTy::I16 => format!("erminea_ashr_i16({lc}, (uint32_t)({rc}))"),
                    HostScalarTy::I32 => format!("erminea_ashr_i32({lc}, (uint32_t)({rc}))"),
                    HostScalarTy::I64 => format!("erminea_ashr_i64({lc}, (uint32_t)({rc}))"),
                    HostScalarTy::U64 => {
                        format!("((uint64_t)({lc}) >> ((uint64_t)({rc}) & {mask}u))")
                    }
                    _ => format!(
                        "(({})(({})({lc}) >> ((uint32_t)({rc}) & {mask}u)))",
                        ty.c_type(),
                        ty.c_type()
                    ),
                };
            }
            let sym = match op {
                ProcBinOp::Add => "+",
                ProcBinOp::Sub => "-",
                ProcBinOp::Mul => "*",
                ProcBinOp::BitAnd => "&",
                ProcBinOp::BitOr => "|",
                ProcBinOp::BitXor => "^",
                ProcBinOp::Div => "/",
                ProcBinOp::Rem | ProcBinOp::Shl | ProcBinOp::Shr => unreachable!(),
            };
            if ty.is_float() {
                format!("(({lc}) {sym} ({rc}))")
            } else {
                format!("(({})(({lc}) {sym} ({rc})))", ty.c_type())
            }
        }
        ProcExpr::Clamp { x, lo, hi, ty } => {
            let xc = emit_proc_expr_c_env(spec, x, mode, env, ens_olds, prelude, seq, indent);
            let loc = emit_proc_expr_c_env(spec, lo, mode, env, ens_olds, prelude, seq, indent);
            let hic = emit_proc_expr_c_env(spec, hi, mode, env, ens_olds, prelude, seq, indent);
            match ty {
                HostScalarTy::I32 => format!("erminea_clamp_i32({xc}, {loc}, {hic})"),
                HostScalarTy::U32 => format!("erminea_clamp_u32({xc}, {loc}, {hic})"),
                HostScalarTy::F32 => format!("erminea_clamp_f32({xc}, {loc}, {hic})"),
                HostScalarTy::F64 => format!("erminea_clamp_f64({xc}, {loc}, {hic})"),
                _ => {
                    *seq += 1;
                    let id = *seq;
                    let cty = ty.c_type();
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_cl_x_{id} = ({xc});");
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_cl_lo_{id} = ({loc});");
                    let _ = writeln!(prelude, "{indent}const {cty} _ermn_cl_hi_{id} = ({hic});");
                    format!("((_ermn_cl_x_{id} < _ermn_cl_lo_{id}) ? _ermn_cl_lo_{id} : ((_ermn_cl_x_{id} > _ermn_cl_hi_{id}) ? _ermn_cl_hi_{id} : _ermn_cl_x_{id}))")
                }
            }
        }
        ProcExpr::MinMax {
            is_max, lhs, rhs, ty
        } => {
            let lc = emit_proc_expr_c_env(spec, lhs, mode, env, ens_olds, prelude, seq, indent);
            let rc = emit_proc_expr_c_env(spec, rhs, mode, env, ens_olds, prelude, seq, indent);
            let op = if *is_max { ">" } else { "<" };
            *seq += 1;
            let id = *seq;
            let cty = ty.c_type();
            let _ = writeln!(prelude, "{indent}const {cty} _ermn_mm_l_{id} = ({lc});");
            let _ = writeln!(prelude, "{indent}const {cty} _ermn_mm_r_{id} = ({rc});");
            format!("((_ermn_mm_l_{id} {op} _ermn_mm_r_{id}) ? _ermn_mm_l_{id} : _ermn_mm_r_{id})")
        }
        ProcExpr::Cmp(rop, lhs, rhs, _) => {
            let lc = emit_proc_expr_c_env(spec, lhs, mode, env, ens_olds, prelude, seq, indent);
            let rc = emit_proc_expr_c_env(spec, rhs, mode, env, ens_olds, prelude, seq, indent);
            let sym = match rop {
                erminea_spec::RelOp::Eq => "==",
                erminea_spec::RelOp::Ne => "!=",
                erminea_spec::RelOp::Lt => "<",
                erminea_spec::RelOp::Le => "<=",
                erminea_spec::RelOp::Gt => ">",
                erminea_spec::RelOp::Ge => ">=",
            };
            format!("(({lc}) {sym} ({rc}))")
        }
        ProcExpr::Logic(lop, lhs, rhs) => {
            let lc = emit_proc_expr_c_env(spec, lhs, mode, env, ens_olds, prelude, seq, indent);
            let sub_ind = format!("{indent}    ");
            let mut sub_p = String::new();
            let rc = emit_proc_expr_c_env(spec, rhs, mode, env, ens_olds, &mut sub_p, seq, &sub_ind);
            if !sub_p.is_empty() {
                *seq += 1;
                let sym = format!("_ermn_sc_{}", *seq);
                let (init, guard) = match lop {
                    ProcLogicOp::And => ("false", format!("({lc})")),
                    ProcLogicOp::Or => ("true", format!("(!({lc}))")),
                    ProcLogicOp::Implies => ("true", format!("({lc})")),
                };
                let _ = writeln!(prelude, "{indent}bool {sym} = {init};");
                let _ = writeln!(prelude, "{indent}if ({guard}) {{");
                prelude.push_str(&sub_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = ({rc});");
                let _ = writeln!(prelude, "{indent}}}");
                sym
            } else {
                match lop {
                    ProcLogicOp::And => format!("(({lc}) && ({rc}))"),
                    ProcLogicOp::Or => format!("(({lc}) || ({rc}))"),
                    ProcLogicOp::Implies => format!("((!({lc})) || ({rc}))"),
                }
            }
        }
        ProcExpr::Select {
            cond,
            then_e,
            else_e,
            ty,
        } => {
            let cc = emit_proc_expr_c_env(spec, cond, mode, env, ens_olds, prelude, seq, indent);
            let sub_ind = format!("{indent}    ");
            let mut t_p = String::new();
            let tc = emit_proc_expr_c_env(spec, then_e, mode, env, ens_olds, &mut t_p, seq, &sub_ind);
            let mut f_p = String::new();
            let ec = emit_proc_expr_c_env(spec, else_e, mode, env, ens_olds, &mut f_p, seq, &sub_ind);
            if !t_p.is_empty() || !f_p.is_empty() {
                *seq += 1;
                let sym = format!("_ermn_sel_{}", *seq);
                let (cty, zero) = match ty {
                    erminea_spec::host_proc::ProcValTy::Bool => ("bool", "false".to_string()),
                    erminea_spec::host_proc::ProcValTy::Scalar(s) => {
                        let c = s.c_type();
                        (c, format!("({c})0"))
                    }
                };
                let _ = writeln!(prelude, "{indent}{cty} {sym} = {zero};");
                let _ = writeln!(prelude, "{indent}if ({cc}) {{");
                prelude.push_str(&t_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = ({tc});");
                let _ = writeln!(prelude, "{indent}}} else {{");
                prelude.push_str(&f_p);
                let _ = writeln!(prelude, "{sub_ind}{sym} = ({ec});");
                let _ = writeln!(prelude, "{indent}}}");
                sym
            } else {
                format!("(({cc}) ? ({tc}) : ({ec}))")
            }
        }
    }
}

fn emit_debug_assert_with_prelude(out: &mut String, pad: &str, pre: &str, cond_expr: &str) {
    let c = strip_outer_parens(cond_expr);
    if pre.is_empty() {
        let _ = writeln!(out, "{pad}assert({c});");
    } else {
        let _ = writeln!(out, "#ifndef NDEBUG");
        let _ = writeln!(out, "{pad}{{");
        out.push_str(pre);
        let _ = writeln!(out, "{pad}    assert({c});");
        let _ = writeln!(out, "{pad}}}");
        let _ = writeln!(out, "#endif");
    }
}

fn emit_forwarded_out_syncs(out: &mut String, pad: &str, args: &[ProcCallArg]) {
    for a in args {
        if let ProcCallArg::OutTarget {
            name,
            is_caller_out: true,
            ..
        } = a
        {
            let _ = writeln!(out, "{pad}_v_{name} = *_out_{name};");
        }
    }
}

fn emit_loop_schedule_pragmas(out: &mut String, pad: &str, ps_opt: Option<&HostProcSchedule>) {
    let Some(ps) = ps_opt else {
        return;
    };
    if ps.unroll == 0 && ps.vectorize == ProcVectorizeMode::Auto {
        return;
    }
    let _ = writeln!(out, "#if defined(__clang__)");
    match ps.vectorize {
        ProcVectorizeMode::Force => {
            let _ = writeln!(out, "{pad}#pragma clang loop vectorize(enable)");
            if ps.unroll >= 2 {
                let _ = writeln!(out, "{pad}#pragma clang loop interleave_count({})", ps.unroll);
            }
        }
        ProcVectorizeMode::Off => {
            let _ = writeln!(out, "{pad}#pragma clang loop vectorize(disable)");
            if ps.unroll == 1 {
                let _ = writeln!(out, "{pad}#pragma clang loop unroll(disable)");
            } else if ps.unroll >= 2 {
                let _ = writeln!(out, "{pad}#pragma clang loop unroll_count({})", ps.unroll);
            }
        }
        ProcVectorizeMode::Auto => {
            if ps.unroll == 1 {
                let _ = writeln!(out, "{pad}#pragma clang loop unroll(disable)");
            } else if ps.unroll >= 2 {
                let _ = writeln!(out, "{pad}#pragma clang loop unroll_count({})", ps.unroll);
            }
        }
    }
    let _ = writeln!(out, "#endif");
}

#[allow(clippy::too_many_arguments)]
fn emit_proc_stmts_c(
    out: &mut String,
    spec: &HostSpecModule,
    stmts: &[ProcStmt],
    proc_def: &HostProcDef,
    mode: &HostLayoutMode,
    proc_sched: Option<&HostProcSchedule>,
    indent: usize,
    seq: &mut usize,
) {
    let pad = " ".repeat(indent);
    for st in stmts {
        match st {
            ProcStmt::Let { name, ty, init } => {
                let mut pre = String::new();
                let ic = emit_proc_expr_c(spec, init, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(
                    out,
                    "{pad}const {} _v_{name} = {ic};\n{pad}(void)_v_{name};",
                    ty.c_type()
                );
            }
            ProcStmt::VarDecl { name, ty, init } => {
                let mut pre = String::new();
                let ic = emit_proc_expr_c(spec, init, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(
                    out,
                    "{pad}{} _v_{name} = {ic};\n{pad}(void)_v_{name};",
                    ty.c_type()
                );
            }
            ProcStmt::SetVar { name, val, .. } => {
                let mut pre = String::new();
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}_v_{name} = {vc};");
            }
            ProcStmt::SetOut { name, val, .. } => {
                let mut pre = String::new();
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}_v_{name} = {vc};\n{pad}*_out_{name} = _v_{name};");
            }
            ProcStmt::SetCol { col, idx, val, .. } => {
                let mut pre = String::new();
                let idx_c = emit_proc_expr_c(spec, idx, mode, &mut pre, seq, &pad);
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                let lval = proc_col_lval(mode, col, &idx_c);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}{lval} = {vc};");
            }
            ProcStmt::SetFk {
                fk_table,
                field,
                idx,
                val,
                ..
            } => {
                let mut pre = String::new();
                let idx_c = emit_proc_expr_c(spec, idx, mode, &mut pre, seq, &pad);
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}_fk_{}_{fk_table}_{field}[{idx_c}] = {vc};", fk_table.len());
            }
            ProcStmt::SetSlice {
                slice_param,
                idx,
                val,
                ..
            } => {
                let mut pre = String::new();
                let idx_c = emit_proc_expr_c(spec, idx, mode, &mut pre, seq, &pad);
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}_v_{slice_param}[{idx_c}] = {vc};");
            }
            ProcStmt::WriteBytes {
                slice_param,
                pos,
                op,
                val,
                ..
            } => {
                let mut pre = String::new();
                let pos_c = emit_proc_expr_c(spec, pos, mode, &mut pre, seq, &pad);
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(
                    out,
                    "{pad}{}(_v_{slice_param}, {pos_c}, {vc});",
                    byte_writer_c_name(*op)
                );
            }
            ProcStmt::CopySlice {
                dst_param,
                src_param,
                elem_ty,
                dst_off,
                src_off,
                copy_len,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let mut pre = String::new();
                let dc = emit_proc_expr_c(spec, dst_off, mode, &mut pre, seq, &pad);
                let sc = emit_proc_expr_c(spec, src_off, mode, &mut pre, seq, &pad);
                let lc = emit_proc_expr_c(spec, copy_len, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(out, "{pad}    const uint32_t _cp_n_{id} = {lc};");
                let _ = writeln!(
                    out,
                    "{pad}    if (_cp_n_{id} > 0u) memcpy(_v_{dst_param} + ({dc}), _v_{src_param} + ({sc}), (size_t)_cp_n_{id} * sizeof({}));",
                    elem_ty.c_type()
                );
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::FillSlice {
                dst_param,
                elem_ty,
                dst_off,
                fill_len,
                val,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let mut pre = String::new();
                let dc = emit_proc_expr_c(spec, dst_off, mode, &mut pre, seq, &pad);
                let lc = emit_proc_expr_c(spec, fill_len, mode, &mut pre, seq, &pad);
                let vc = emit_proc_expr_c(spec, val, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                let is_zero_fill = matches!(val, ProcExpr::IntLit(0, _))
                    || matches!(val, ProcExpr::FloatLit(fv, _) if fv.to_bits() == 0);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(out, "{pad}    const uint32_t _fl_doff_{id} = {dc};");
                let _ = writeln!(out, "{pad}    const uint32_t _fl_n_{id} = {lc};");
                if *elem_ty == HostScalarTy::U8 {
                    let _ = writeln!(
                        out,
                        "{pad}    if (_fl_n_{id} > 0u) memset(_v_{dst_param} + _fl_doff_{id}, (int)({vc}), (size_t)_fl_n_{id});"
                    );
                } else if is_zero_fill {
                    let _ = writeln!(
                        out,
                        "{pad}    if (_fl_n_{id} > 0u) memset(_v_{dst_param} + _fl_doff_{id}, 0, (size_t)_fl_n_{id} * sizeof({}));",
                        elem_ty.c_type()
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pad}    const {} _fl_v_{id} = {vc};",
                        elem_ty.c_type()
                    );
                    let _ = writeln!(
                        out,
                        "{pad}    for (uint32_t _fl_i_{id} = 0u; _fl_i_{id} < _fl_n_{id}; ++_fl_i_{id}) {{ _v_{dst_param}[_fl_doff_{id} + _fl_i_{id}] = _fl_v_{id}; }}"
                    );
                }
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::Call {
                assign,
                callee,
                args,
            } => {
                let mut pre = String::new();
                let call_c = emit_proc_call_c(spec, callee, args, mode, &mut pre, seq, &pad);
                out.push_str(&pre);
                match assign {
                    None => {
                        let callee_ret = spec
                            .single_owner
                            .as_ref()
                            .unwrap()
                            .procs
                            .iter()
                            .find(|p| p.name == *callee)
                            .unwrap()
                            .ret_ty;
                        if callee_ret == ProcRetTy::Void {
                            let _ = writeln!(out, "{pad}{call_c};");
                        } else {
                            let _ = writeln!(out, "{pad}(void){call_c};");
                        }
                        emit_forwarded_out_syncs(out, &pad, args);
                    }
                    Some(CallAssignKind::Let { name, ty }) => {
                        let _ = writeln!(
                            out,
                            "{pad}const {} _v_{name} = {call_c};\n{pad}(void)_v_{name};",
                            ty.c_type()
                        );
                        emit_forwarded_out_syncs(out, &pad, args);
                    }
                    Some(CallAssignKind::VarDecl { name, ty }) => {
                        let _ = writeln!(
                            out,
                            "{pad}{} _v_{name} = {call_c};\n{pad}(void)_v_{name};",
                            ty.c_type()
                        );
                        emit_forwarded_out_syncs(out, &pad, args);
                    }
                    Some(CallAssignKind::SetVar { name, .. }) => {
                        let _ = writeln!(out, "{pad}_v_{name} = {call_c};");
                        emit_forwarded_out_syncs(out, &pad, args);
                    }
                    Some(CallAssignKind::SetOut { name, .. }) => {
                        let _ = writeln!(
                            out,
                            "{pad}_v_{name} = {call_c};\n{pad}*_out_{name} = _v_{name};"
                        );
                        emit_forwarded_out_syncs(out, &pad, args);
                    }
                    Some(CallAssignKind::ReturnScalar(rty)) => {
                        let _ = writeln!(out, "{pad}{{");
                        let _ = writeln!(
                            out,
                            "{pad}    const {} _v_result = {call_c};",
                            rty.c_type()
                        );
                        let inner_pad = format!("{pad}    ");
                        emit_forwarded_out_syncs(out, &inner_pad, args);
                        if let Some(ens) = &proc_def.ensures {
                            let mut epre = String::new();
                            let e_ind = format!("{inner_pad}    ");
                            let ens_raw = emit_proc_expr_c(spec, ens, mode, &mut epre, seq, &e_ind);
                            emit_debug_assert_with_prelude(out, &inner_pad, &epre, &ens_raw);
                        }
                        let _ = writeln!(out, "{pad}    return _v_result;");
                        let _ = writeln!(out, "{pad}}}");
                    }
                }
            }
            ProcStmt::When { cond, body } => {
                let mut pre = String::new();
                let cc_raw = emit_proc_expr_c(spec, cond, mode, &mut pre, seq, &pad);
                let cc = strip_outer_parens(&cc_raw);
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}if ({cc}) {{");
                emit_proc_stmts_c(
                    out,
                    spec,
                    body,
                    proc_def,
                    mode,
                    proc_sched,
                    indent + 4,
                    seq,
                );
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::IfStmt {
                cond,
                then_body,
                else_body,
            } => {
                let mut cur_cond = cond;
                let mut cur_then = then_body;
                let mut cur_else = else_body;
                let mut first = true;
                let mut cached_cc: Option<String> = None;
                loop {
                    let cc_raw = if let Some(c) = cached_cc.take() {
                        c
                    } else {
                        let mut pre = String::new();
                        let c = emit_proc_expr_c(spec, cur_cond, mode, &mut pre, seq, &pad);
                        if first {
                            out.push_str(&pre);
                        }
                        c
                    };
                    let cc = strip_outer_parens(&cc_raw);
                    if first {
                        let _ = writeln!(out, "{pad}if ({cc}) {{");
                        first = false;
                    } else {
                        let _ = writeln!(out, "{pad}}} else if ({cc}) {{");
                    }
                    emit_proc_stmts_c(
                        out,
                        spec,
                        cur_then,
                        proc_def,
                        mode,
                        proc_sched,
                        indent + 4,
                        seq,
                    );
                    if cur_else.len() == 1 {
                        match &cur_else[0] {
                            ProcStmt::IfStmt {
                                cond: next_cond,
                                then_body: next_then,
                                else_body: next_else,
                            } => {
                                let saved_seq = *seq;
                                let mut npre = String::new();
                                let ncc_raw =
                                    emit_proc_expr_c(spec, next_cond, mode, &mut npre, seq, &pad);
                                if npre.is_empty() {
                                    cur_cond = next_cond;
                                    cur_then = next_then;
                                    cur_else = next_else;
                                    cached_cc = Some(ncc_raw);
                                    continue;
                                }
                                *seq = saved_seq;
                            }
                            ProcStmt::When {
                                cond: next_cond,
                                body: next_then,
                            } => {
                                let saved_seq = *seq;
                                let mut npre = String::new();
                                let ncc_raw =
                                    emit_proc_expr_c(spec, next_cond, mode, &mut npre, seq, &pad);
                                if npre.is_empty() {
                                    let ncc = strip_outer_parens(&ncc_raw);
                                    let _ = writeln!(out, "{pad}}} else if ({ncc}) {{");
                                    emit_proc_stmts_c(
                                        out,
                                        spec,
                                        next_then,
                                        proc_def,
                                        mode,
                                        proc_sched,
                                        indent + 4,
                                        seq,
                                    );
                                    let _ = writeln!(out, "{pad}}}");
                                    break;
                                }
                                *seq = saved_seq;
                            }
                            _ => {}
                        }
                    }
                    let _ = writeln!(out, "{pad}}} else {{");
                    emit_proc_stmts_c(
                        out,
                        spec,
                        cur_else,
                        proc_def,
                        mode,
                        proc_sched,
                        indent + 4,
                        seq,
                    );
                    let _ = writeln!(out, "{pad}}}");
                    break;
                }
            }
            ProcStmt::For {
                ivar,
                start,
                end,
                body,
                ..
            } => {
                let mut pre = String::new();
                let sc = emit_proc_expr_c(spec, start, mode, &mut pre, seq, &pad);
                let ec = emit_proc_expr_c(spec, end, mode, &mut pre, seq, &pad);
                *seq += 1;
                let end_id = *seq;
                out.push_str(&pre);
                let _ = writeln!(out, "{pad}const uint32_t _ermn_end_{end_id} = ({ec});");
                emit_loop_schedule_pragmas(out, &pad, proc_sched);
                let _ = writeln!(
                    out,
                    "{pad}for (uint32_t _v_{ivar} = ({sc}); _v_{ivar} < _ermn_end_{end_id}; ++_v_{ivar}) {{"
                );
                let _ = writeln!(out, "{pad}    (void)_v_{ivar};");
                emit_proc_stmts_c(
                    out,
                    spec,
                    body,
                    proc_def,
                    mode,
                    proc_sched,
                    indent + 4,
                    seq,
                );
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::Break => {
                let _ = writeln!(out, "{pad}break;");
            }
            ProcStmt::Continue => {
                let _ = writeln!(out, "{pad}continue;");
            }
            ProcStmt::Assert(_) => unreachable!("assert is law-only"),
            ProcStmt::Return(ret_opt) => match (ret_opt, proc_def.ret_ty) {
                (Some(ret_e), ProcRetTy::Scalar(rty)) => {
                    let mut pre = String::new();
                    let rc = emit_proc_expr_c(spec, ret_e, mode, &mut pre, seq, &pad);
                    out.push_str(&pre);
                    if let Some(ens) = &proc_def.ensures {
                        let _ = writeln!(out, "{pad}{{");
                        let _ =
                            writeln!(out, "{pad}    const {} _v_result = {rc};", rty.c_type());
                        let inner_pad = format!("{pad}    ");
                        let mut epre = String::new();
                        let e_ind = format!("{inner_pad}    ");
                        let mut ens_olds = Vec::new();
                        collect_ensures_olds(ens, &mut ens_olds);
                        let ens_raw = emit_proc_ensures_expr_c(
                            spec, ens, mode, &ens_olds, &mut epre, seq, &e_ind,
                        );
                        emit_debug_assert_with_prelude(out, &inner_pad, &epre, &ens_raw);
                        let _ = writeln!(out, "{pad}    return _v_result;");
                        let _ = writeln!(out, "{pad}}}");
                    } else {
                        let _ = writeln!(out, "{pad}return {rc};");
                    }
                }
                (None, ProcRetTy::Void) => {
                    if let Some(ens) = &proc_def.ensures {
                        let mut epre = String::new();
                        let e_ind = format!("{pad}    ");
                        let mut ens_olds = Vec::new();
                        collect_ensures_olds(ens, &mut ens_olds);
                        let ens_raw = emit_proc_ensures_expr_c(
                            spec, ens, mode, &ens_olds, &mut epre, seq, &e_ind,
                        );
                        if epre.is_empty() {
                            let ens_c = strip_outer_parens(&ens_raw);
                            let _ = writeln!(out, "{pad}{{ assert({ens_c}); return; }}");
                        } else {
                            emit_debug_assert_with_prelude(out, &pad, &epre, &ens_raw);
                            let _ = writeln!(out, "{pad}return;");
                        }
                    } else {
                        let _ = writeln!(out, "{pad}return;");
                    }
                }
                _ => unreachable!(),
            },
        }
    }
}

pub fn emit_foreign_tables_c11(out: &mut String, spec: &HostSpecModule) {
    for ft in &spec.foreign_tables {
        let ft_nm = &ft.name;
        let ft_up = ft_nm.to_uppercase();
        let cap = ft.cap;
        let _ = writeln!(out, "#ifndef ERMINEA_FOREIGN_TABLE_{ft_up}_DEFINED");
        let _ = writeln!(out, "#define ERMINEA_FOREIGN_TABLE_{ft_up}_DEFINED");
        let _ = writeln!(out, "#define {ft_up}_CAP ({cap}u)");
        out.push_str("typedef struct {\n");
        for f in &ft.fields {
            let _ = writeln!(
                out,
                "    alignas(64) {} _priv_col_{}[{cap}];",
                f.ty.c_type(),
                f.name
            );
        }
        let _ = writeln!(out, "}} {ft_nm};");
        let _ = writeln!(
            out,
            "static inline void {ft_nm}_init({ft_nm} *ft) {{ memset(ft, 0, sizeof(*ft)); }}"
        );
        for f in &ft.fields {
            let cty = f.ty.c_type();
            let fnm = &f.name;
            let _ = writeln!(
                out,
                "static inline {cty} {ft_nm}_get_{fnm}(const {ft_nm} *ft, uint32_t idx) {{ assert(idx < {cap}u); return ft->_priv_col_{fnm}[idx]; }}"
            );
            let _ = writeln!(
                out,
                "static inline void {ft_nm}_set_{fnm}({ft_nm} *ft, uint32_t idx, {cty} val) {{ assert(idx < {cap}u); ft->_priv_col_{fnm}[idx] = val; }}"
            );
        }
        let _ = writeln!(out, "#endif /* ERMINEA_FOREIGN_TABLE_{ft_up}_DEFINED */\n");
    }
}

pub fn emit_host_procs_c11(
    out: &mut String,
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
    sched: &HostScheduleDef,
) {
    if so.procs.is_empty() {
        return;
    }

    let has_tbl = so.has_target_table();
    let tbl = spec.find_table(&so.target_table).unwrap_or(&spec.table);
    let mode = if has_tbl && sched.table_name == so.target_table {
        &sched.mode
    } else {
        &HostLayoutMode::Soa
    };
    out.push_str("#ifndef ERMINEA_PROC_HELPERS_DEFINED\n");
    out.push_str("#define ERMINEA_PROC_HELPERS_DEFINED\n");
    out.push_str("static inline uint16_t erminea_bswap16(uint16_t x) { return (uint16_t)((x >> 8) | (x << 8)); }\n");
    out.push_str("static inline uint32_t erminea_bswap32(uint32_t x) { return __builtin_bswap32(x); }\n");
    out.push_str("static inline uint64_t erminea_bswap64(uint64_t x) { return __builtin_bswap64(x); }\n");
    out.push_str("#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)\n");
    out.push_str("#define ERMINEA_HOST_BE 1\n");
    out.push_str("#else\n");
    out.push_str("#define ERMINEA_HOST_BE 0\n");
    out.push_str("#endif\n");
    out.push_str("static inline uint8_t erminea_read_u8(const uint8_t *buf, uint32_t pos) { return buf[pos]; }\n");
    out.push_str("static inline uint16_t erminea_read_u16_le(const uint8_t *buf, uint32_t pos) { uint16_t v; memcpy(&v, buf + pos, 2u); return ERMINEA_HOST_BE ? erminea_bswap16(v) : v; }\n");
    out.push_str("static inline uint16_t erminea_read_u16_be(const uint8_t *buf, uint32_t pos) { uint16_t v; memcpy(&v, buf + pos, 2u); return ERMINEA_HOST_BE ? v : erminea_bswap16(v); }\n");
    out.push_str("static inline uint32_t erminea_read_u32_le(const uint8_t *buf, uint32_t pos) { uint32_t v; memcpy(&v, buf + pos, 4u); return ERMINEA_HOST_BE ? erminea_bswap32(v) : v; }\n");
    out.push_str("static inline uint32_t erminea_read_u32_be(const uint8_t *buf, uint32_t pos) { uint32_t v; memcpy(&v, buf + pos, 4u); return ERMINEA_HOST_BE ? v : erminea_bswap32(v); }\n");
    out.push_str("static inline uint64_t erminea_read_u64_le(const uint8_t *buf, uint32_t pos) { uint64_t v; memcpy(&v, buf + pos, 8u); return ERMINEA_HOST_BE ? erminea_bswap64(v) : v; }\n");
    out.push_str("static inline uint64_t erminea_read_u64_be(const uint8_t *buf, uint32_t pos) { uint64_t v; memcpy(&v, buf + pos, 8u); return ERMINEA_HOST_BE ? v : erminea_bswap64(v); }\n");
    out.push_str("static inline void erminea_write_u8(uint8_t *buf, uint32_t pos, uint8_t v) { buf[pos] = v; }\n");
    out.push_str("static inline void erminea_write_u16_le(uint8_t *buf, uint32_t pos, uint16_t v) { uint16_t b = ERMINEA_HOST_BE ? erminea_bswap16(v) : v; memcpy(buf + pos, &b, 2u); }\n");
    out.push_str("static inline void erminea_write_u16_be(uint8_t *buf, uint32_t pos, uint16_t v) { uint16_t b = ERMINEA_HOST_BE ? v : erminea_bswap16(v); memcpy(buf + pos, &b, 2u); }\n");
    out.push_str("static inline void erminea_write_u32_le(uint8_t *buf, uint32_t pos, uint32_t v) { uint32_t b = ERMINEA_HOST_BE ? erminea_bswap32(v) : v; memcpy(buf + pos, &b, 4u); }\n");
    out.push_str("static inline void erminea_write_u32_be(uint8_t *buf, uint32_t pos, uint32_t v) { uint32_t b = ERMINEA_HOST_BE ? v : erminea_bswap32(v); memcpy(buf + pos, &b, 4u); }\n");
    out.push_str("static inline void erminea_write_u64_le(uint8_t *buf, uint32_t pos, uint64_t v) { uint64_t b = ERMINEA_HOST_BE ? erminea_bswap64(v) : v; memcpy(buf + pos, &b, 8u); }\n");
    out.push_str("static inline void erminea_write_u64_be(uint8_t *buf, uint32_t pos, uint64_t v) { uint64_t b = ERMINEA_HOST_BE ? v : erminea_bswap64(v); memcpy(buf + pos, &b, 8u); }\n");
    out.push_str("static inline uint8_t erminea_div_u8(uint8_t a, uint8_t b) { return b == 0u ? 0u : (uint8_t)(a / b); }\n");
    out.push_str("static inline uint8_t erminea_rem_u8(uint8_t a, uint8_t b) { return b == 0u ? 0u : (uint8_t)(a % b); }\n");
    out.push_str("static inline uint16_t erminea_div_u16(uint16_t a, uint16_t b) { return b == 0u ? 0u : (uint16_t)(a / b); }\n");
    out.push_str("static inline uint16_t erminea_rem_u16(uint16_t a, uint16_t b) { return b == 0u ? 0u : (uint16_t)(a % b); }\n");
    out.push_str("static inline int16_t erminea_div_i16(int16_t a, int16_t b) { return b == 0 ? 0 : ((a == (int16_t)-32768 && b == (int16_t)-1) ? (int16_t)-32768 : (int16_t)(a / b)); }\n");
    out.push_str("static inline int16_t erminea_rem_i16(int16_t a, int16_t b) { return b == 0 ? 0 : ((a == (int16_t)-32768 && b == (int16_t)-1) ? 0 : (int16_t)(a % b)); }\n");
    out.push_str("static inline uint32_t erminea_div_u32(uint32_t a, uint32_t b) { return b == 0u ? 0u : (a / b); }\n");
    out.push_str("static inline uint32_t erminea_rem_u32(uint32_t a, uint32_t b) { return b == 0u ? 0u : (a % b); }\n");
    out.push_str("static inline int32_t erminea_div_i32(int32_t a, int32_t b) { return b == 0 ? 0 : ((a == INT32_MIN && b == -1) ? INT32_MIN : (a / b)); }\n");
    out.push_str("static inline int32_t erminea_rem_i32(int32_t a, int32_t b) { return b == 0 ? 0 : ((a == INT32_MIN && b == -1) ? 0 : (a % b)); }\n");
    out.push_str("static inline uint64_t erminea_div_u64(uint64_t a, uint64_t b) { return b == 0u ? 0u : (a / b); }\n");
    out.push_str("static inline uint64_t erminea_rem_u64(uint64_t a, uint64_t b) { return b == 0u ? 0u : (a % b); }\n");
    out.push_str("static inline int64_t erminea_div_i64(int64_t a, int64_t b) { return b == 0 ? 0 : ((a == INT64_MIN && b == -1LL) ? INT64_MIN : (a / b)); }\n");
    out.push_str("static inline int64_t erminea_rem_i64(int64_t a, int64_t b) { return b == 0 ? 0 : ((a == INT64_MIN && b == -1LL) ? 0 : (a % b)); }\n");
    out.push_str("static inline int32_t erminea_ashr_i32(int32_t x, uint32_t s) { uint32_t ux = (uint32_t)x; uint32_t sh = s & 31u; if (sh == 0u) return x; uint32_t r = (ux >> sh) | ((ux & 0x80000000u) ? (~0u << (32u - sh)) : 0u); return (int32_t)r; }\n");
    out.push_str("static inline int16_t erminea_ashr_i16(int16_t x, uint32_t s) { uint32_t ux = (uint32_t)(uint16_t)x; uint32_t sh = s & 15u; if (sh == 0u) return x; uint32_t r = (ux >> sh) | ((ux & 0x8000u) ? (0xFFFFu & (~0u << (16u - sh))) : 0u); return (int16_t)(uint16_t)r; }\n");
    out.push_str("static inline int64_t erminea_ashr_i64(int64_t x, uint32_t s) { uint64_t ux = (uint64_t)x; uint32_t sh = s & 63u; if (sh == 0u) return x; uint64_t r = (ux >> sh) | ((ux & 0x8000000000000000ull) ? (~0ull << (64u - sh)) : 0ull); return (int64_t)r; }\n");
    out.push_str("static inline uint8_t erminea_f32_to_u8(float x) { if (!(x == x) || x < 0.0f) return 0u; if (x >= 255.0f) return 255u; return (uint8_t)x; }\n");
    out.push_str("static inline uint16_t erminea_f32_to_u16(float x) { if (!(x == x) || x < 0.0f) return 0u; if (x >= 65535.0f) return 65535u; return (uint16_t)x; }\n");
    out.push_str("static inline int16_t erminea_f32_to_i16(float x) { if (!(x == x)) return 0; if (x <= -32768.0f) return (int16_t)-32768; if (x >= 32767.0f) return (int16_t)32767; return (int16_t)x; }\n");
    out.push_str("static inline uint32_t erminea_f32_to_u32(float x) { if (!(x == x) || x < 0.0f) return 0u; if (x >= 4294967040.0f) return 4294967040u; return (uint32_t)x; }\n");
    out.push_str("static inline int32_t erminea_f32_to_i32(float x) { if (!(x == x)) return 0; if (x <= -2147483648.0f) return INT32_MIN; if (x >= 2147483520.0f) return 2147483520; return (int32_t)x; }\n");
    out.push_str("static inline uint64_t erminea_f32_to_u64(float x) { if (!(x == x) || x < 0.0f) return 0u; if (x >= 18446742974197923840.0f) return 18446742974197923840ULL; return (uint64_t)x; }\n");
    out.push_str("static inline int64_t erminea_f32_to_i64(float x) { if (!(x == x)) return 0; if (x <= -9223372036854775808.0f) return INT64_MIN; if (x >= 9223371487098961920.0f) return 9223371487098961920LL; return (int64_t)x; }\n");
    out.push_str("static inline uint8_t erminea_f64_to_u8(double x) { if (!(x == x) || x < 0.0) return 0u; if (x >= 255.0) return 255u; return (uint8_t)x; }\n");
    out.push_str("static inline uint16_t erminea_f64_to_u16(double x) { if (!(x == x) || x < 0.0) return 0u; if (x >= 65535.0) return 65535u; return (uint16_t)x; }\n");
    out.push_str("static inline int16_t erminea_f64_to_i16(double x) { if (!(x == x)) return 0; if (x <= -32768.0) return (int16_t)-32768; if (x >= 32767.0) return (int16_t)32767; return (int16_t)x; }\n");
    out.push_str("static inline uint32_t erminea_f64_to_u32(double x) { if (!(x == x) || x < 0.0) return 0u; if (x >= 4294967295.0) return 4294967295u; return (uint32_t)x; }\n");
    out.push_str("static inline int32_t erminea_f64_to_i32(double x) { if (!(x == x)) return 0; if (x <= -2147483648.0) return INT32_MIN; if (x >= 2147483647.0) return 2147483647; return (int32_t)x; }\n");
    out.push_str("static inline uint64_t erminea_f64_to_u64(double x) { if (!(x == x) || x < 0.0) return 0u; if (x >= 18446744073709549568.0) return 18446744073709549568ULL; return (uint64_t)x; }\n");
    out.push_str("static inline int64_t erminea_f64_to_i64(double x) { if (!(x == x)) return 0; if (x <= -9223372036854775808.0) return INT64_MIN; if (x >= 9223372036854774784.0) return 9223372036854774784LL; return (int64_t)x; }\n");
    out.push_str("static inline float erminea_f64_to_f32(double x) { if (!(x == x)) return 0.0f; if (x <= -3.40282346638528859812e+38) return -3.402823466e+38f; if (x >= 3.40282346638528859812e+38) return 3.402823466e+38f; return (float)x; }\n");
    out.push_str("static inline int16_t erminea_abs_i16(int16_t v) { return (int16_t)(uint16_t)((v < 0) ? (0u - (uint32_t)(uint16_t)v) : (uint32_t)(uint16_t)v); }\n");
    out.push_str("static inline int32_t erminea_abs_i32(int32_t v) { return (int32_t)((v < 0) ? (0u - (uint32_t)v) : (uint32_t)v); }\n");
    out.push_str("static inline int64_t erminea_abs_i64(int64_t v) { return (int64_t)((v < 0) ? (0ull - (uint64_t)v) : (uint64_t)v); }\n");
    out.push_str("static inline float erminea_abs_f32(float v) { union { float f; uint32_t u; } _u = { v }; _u.u &= 0x7FFFFFFFu; return _u.f; }\n");
    out.push_str("static inline double erminea_abs_f64(double v) { union { double d; uint64_t u; } _u = { v }; _u.u &= 0x7FFFFFFFFFFFFFFFull; return _u.d; }\n");
    out.push_str("static inline int32_t erminea_clamp_i32(int32_t x, int32_t lo, int32_t hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }\n");
    out.push_str("static inline uint32_t erminea_clamp_u32(uint32_t x, uint32_t lo, uint32_t hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }\n");
    out.push_str("static inline float erminea_clamp_f32(float x, float lo, float hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }\n");
    out.push_str("static inline double erminea_clamp_f64(double x, double lo, double hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }\n");
    out.push_str("static inline bool erminea_eq_bytes(const uint8_t *s, uint32_t off, uint32_t n, const void *pat, uint32_t pat_len) { return (n == pat_len) && (pat_len == 0u || memcmp(s + off, pat, pat_len) == 0); }\n");
    out.push_str("static inline bool erminea_eq_ascii_ci(const uint8_t *s, uint32_t off, uint32_t n, const uint8_t *pat_low, uint32_t pat_len) { if (n != pat_len) return false; for (uint32_t i = 0u; i < pat_len; ++i) { uint8_t b = s[off + i]; if (b >= (uint8_t)'A' && b <= (uint8_t)'Z') b = (uint8_t)(b + 32u); if (b != pat_low[i]) return false; } return true; }\n");
    out.push_str("static inline bool erminea_starts_with(const uint8_t *s, uint32_t s_len, uint32_t off, const void *pat, uint32_t pat_len) { return (off <= s_len) && ((s_len - off) >= pat_len) && (pat_len == 0u || memcmp(s + off, pat, pat_len) == 0); }\n");
    out.push_str("static inline bool erminea_starts_with_ci(const uint8_t *s, uint32_t s_len, uint32_t off, const uint8_t *pat_low, uint32_t pat_len) { return (off <= s_len) && ((s_len - off) >= pat_len) && erminea_eq_ascii_ci(s, off, pat_len, pat_low, pat_len); }\n");
    out.push_str("#ifndef ERMINEA_SLICE_HELPERS_DEFINED\n#define ERMINEA_SLICE_HELPERS_DEFINED\n");
    out.push_str("static inline const uint8_t *erminea_u8_slice(const void *ptr, size_t len) { static const uint8_t empty = 0u; return (ptr != NULL && len > 0u) ? (const uint8_t *)ptr : &empty; }\n");
    out.push_str("static inline bool erminea_u32_slice_len(const void *ptr, size_t len, uint32_t *out_len) { if (out_len == NULL) return false; if (len > (size_t)0xFFFFFFFFu || (len > 0u && ptr == NULL)) { *out_len = 0u; return false; } *out_len = (uint32_t)len; return true; }\n");
    out.push_str("static inline bool erminea_u32_mut_cap(void *ptr, size_t cap, uint32_t *out_cap) { if (out_cap == NULL) return false; if (cap > (size_t)0xFFFFFFFFu || (cap > 0u && ptr == NULL)) { *out_cap = 0u; return false; } *out_cap = (uint32_t)cap; return true; }\n");
    out.push_str("#endif /* ERMINEA_SLICE_HELPERS_DEFINED */\n");
    out.push_str("#endif /* ERMINEA_PROC_HELPERS_DEFINED */\n\n");

    let prefix = &spec.name;
    let tname = &tbl.name;
    let mut seq = 0usize;

    for pr in &so.procs {
        let touched_fts = proc_touched_foreign_tables(spec, pr);
        let touches_tbl_cols = has_tbl && (!pr.reads.is_empty() || !pr.writes.is_empty());

        // 1. Emit pure specification precondition predicate `<prefix>_req_<name>(...)`
        //    (excludes `(out ...)` write-only parameters; all table/slice inputs are `const`).
        let mut req_sig_params = Vec::new();
        let mut req_call_args = Vec::new();
        if has_tbl {
            req_sig_params.push(format!("const {tname} *_t"));
            req_call_args.push("_t".to_string());
        }
        for (ft, _) in &touched_fts {
            req_sig_params.push(format!("const {} *_fk_tbl_{}", ft.name, ft.name));
            req_call_args.push(format!("_fk_tbl_{}", ft.name));
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::Scalar(s) => {
                    req_sig_params.push(format!("{} _v_{}", s.c_type(), p.name));
                    req_call_args.push(format!("_v_{}", p.name));
                }
                ProcParamTy::OutScalar(_) => {}
                ProcParamTy::Slice { elem, .. } | ProcParamTy::MutSlice { elem, .. } => {
                    req_sig_params.push(format!("const {} *_v_{}", elem.c_type(), p.name));
                    req_call_args.push(format!("_v_{}", p.name));
                }
            }
        }
        let req_sig_str = if req_sig_params.is_empty() {
            "void".to_string()
        } else {
            req_sig_params.join(", ")
        };
        let _ = writeln!(
            out,
            "static inline bool {prefix}_req_{}({req_sig_str}) {{",
            pr.name,
        );
        if has_tbl {
            out.push_str("    (void)_t;\n");
        }
        for (ft, _) in &touched_fts {
            let _ = writeln!(out, "    (void)_fk_tbl_{};", ft.name);
        }
        for p in &pr.params {
            if !matches!(p.ty, ProcParamTy::OutScalar(_)) {
                let _ = writeln!(out, "    (void)_v_{};", p.name);
            }
        }
        if touches_tbl_cols {
            out.push_str("    if (_t == NULL) return false;\n");
        }
        for (ft, _) in &touched_fts {
            let _ = writeln!(out, "    if (_fk_tbl_{} == NULL) return false;", ft.name);
        }
        for p in &pr.params {
            if matches!(p.ty, ProcParamTy::Scalar(ProcValTy::Scalar(HostScalarTy::F32))) {
                let pnm = &p.name;
                let _ = writeln!(
                    out,
                    "    if (!((_v_{pnm} - _v_{pnm}) == 0.0f)) return false;"
                );
            } else if matches!(p.ty, ProcParamTy::Scalar(ProcValTy::Scalar(HostScalarTy::F64))) {
                let pnm = &p.name;
                let _ = writeln!(
                    out,
                    "    if (!((_v_{pnm} - _v_{pnm}) == 0.0)) return false;"
                );
            } else if let ProcParamTy::Slice { elem, len_param }
            | ProcParamTy::MutSlice { elem, len_param } = &p.ty
            {
                let pnm = &p.name;
                let _ = writeln!(
                    out,
                    "    if (_v_{len_param} > 0u && _v_{pnm} == NULL) return false;"
                );
                if pr.requires.is_some() {
                    let cty = elem.c_type();
                    let _ = writeln!(
                        out,
                        "    static const {cty} _ermn_empty_{pnm} = ({cty})0;\n    if (_v_{pnm} == NULL) _v_{pnm} = &_ermn_empty_{pnm};"
                    );
                }
            }
        }
        if let Some(req) = &pr.requires {
            if has_tbl {
                if tbl.dynamic_cap {
                    out.push_str("    const uint32_t _v_table_cap = _t ? _t->cap : 0u;\n");
                } else {
                    let _ = writeln!(out, "    const uint32_t _v_table_cap = {}u;", tbl.cap);
                }
                out.push_str("    (void)_v_table_cap;\n");
            }
            if touches_tbl_cols {
                match mode {
                    HostLayoutMode::Aos => {
                        let _ = writeln!(
                            out,
                            "    const {tname}_AosRow *_rows = _t->_priv_rows;\n    (void)_rows;"
                        );
                    }
                    HostLayoutMode::Soa => {
                        for col_nm in pr.writes.iter().chain(pr.reads.iter()) {
                            let fd = tbl.find_field(col_nm).unwrap();
                            if let HostFieldTy::Scalar(s) = fd.ty {
                                let _ = writeln!(
                                    out,
                                    "    const {} *_col_{col_nm} = _t->_priv_col_{col_nm};\n    (void)_col_{col_nm};",
                                    s.c_type()
                                );
                            }
                        }
                    }
                    HostLayoutMode::Groups(gs) => {
                        for g in gs {
                            let touched = g
                                .fields
                                .iter()
                                .any(|f| pr.writes.contains(f) || pr.reads.contains(f));
                            if !touched {
                                continue;
                            }
                            if g.fields.len() == 1 {
                                let fnm = &g.fields[0];
                                let fd = tbl.find_field(fnm).unwrap();
                                if let HostFieldTy::Scalar(s) = fd.ty {
                                    let _ = writeln!(
                                        out,
                                        "    const {} *_col_{fnm} = _t->_priv_col_{fnm};\n    (void)_col_{fnm};",
                                        s.c_type()
                                    );
                                }
                            } else {
                                let gnm = &g.name;
                                let _ = writeln!(
                                    out,
                                    "    const {tname}_Grp_{gnm} *_grp_{gnm} = _t->_priv_grp_{gnm};\n    (void)_grp_{gnm};"
                                );
                            }
                        }
                    }
                }
            }
            for (ft_nm, fld_nm) in pr.fk_writes.iter().chain(pr.fk_reads.iter()) {
                let ft = spec.find_foreign_table(ft_nm).unwrap();
                let ff = ft.find_field(fld_nm).unwrap();
                let _ = writeln!(
                    out,
                    "    const {} *_fk_{}_{ft_nm}_{fld_nm} = _fk_tbl_{ft_nm}->_priv_col_{fld_nm};\n    (void)_fk_{}_{ft_nm}_{fld_nm};",
                    ff.ty.c_type(),
                    ft_nm.len(),
                    ft_nm.len()
                );
            }
            let mut req_pre = String::new();
            let req_raw = emit_proc_expr_c(spec, req, mode, &mut req_pre, &mut seq, "    ");
            let req_c = strip_outer_parens(&req_raw);
            out.push_str(&req_pre);
            let _ = writeln!(out, "    return {req_c};");
        } else {
            out.push_str("    return true;\n");
        }
        out.push_str("}\n\n");

        // 2. Emit formally proved kernel `<prefix>_proc_<name>(...)`.
        let mut sig_params = Vec::new();
        if has_tbl {
            let tbl_qual = if pr.writes.is_empty() { "const " } else { "" };
            sig_params.push(format!("{tbl_qual}{tname} *_t"));
        }
        for (ft, is_w) in &touched_fts {
            let fqual = if *is_w { "" } else { "const " };
            sig_params.push(format!("{fqual}{} *_fk_tbl_{}", ft.name, ft.name));
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::Scalar(s) => {
                    sig_params.push(format!("{} _v_{}", s.c_type(), p.name));
                }
                ProcParamTy::OutScalar(s) => {
                    sig_params.push(format!("{} * restrict _out_{}", s.c_type(), p.name));
                }
                ProcParamTy::Slice { elem, .. } => {
                    sig_params.push(format!("const {} * restrict _v_{}", elem.c_type(), p.name));
                }
                ProcParamTy::MutSlice { elem, .. } => {
                    sig_params.push(format!("{} * restrict _v_{}", elem.c_type(), p.name));
                }
            }
        }

        let ret_c = match pr.ret_ty {
            ProcRetTy::Void => "void",
            ProcRetTy::Scalar(s) => s.c_type(),
        };
        let sig_str = if sig_params.is_empty() {
            "void".to_string()
        } else {
            sig_params.join(", ")
        };
        let _ = writeln!(
            out,
            "static inline {ret_c} {prefix}_proc_{}({sig_str}) {{",
            pr.name,
        );
        if has_tbl {
            out.push_str("    (void)_t;\n");
            if tbl.dynamic_cap {
                out.push_str("    const uint32_t _v_table_cap = _t ? _t->cap : 0u;\n");
            } else {
                let _ = writeln!(out, "    const uint32_t _v_table_cap = {}u;", tbl.cap);
            }
            out.push_str("    (void)_v_table_cap;\n");
        }
        for (ft, _) in &touched_fts {
            let _ = writeln!(out, "    (void)_fk_tbl_{};", ft.name);
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::OutScalar(s) => {
                    let cty = s.c_type();
                    let zero = c_val_zero(*s);
                    let pnm = &p.name;
                    let _ = writeln!(
                        out,
                        "    assert(_out_{pnm} != NULL);\n    {cty} _v_{pnm} = {zero};\n    (void)_v_{pnm};"
                    );
                }
                _ => {
                    let _ = writeln!(out, "    (void)_v_{};", p.name);
                }
            }
        }

        let _ = writeln!(
            out,
            "    assert({prefix}_req_{}({}));",
            pr.name,
            req_call_args.join(", ")
        );

        match mode {
            HostLayoutMode::Aos => {
                if !pr.writes.is_empty() {
                    let _ = writeln!(
                        out,
                        "    {tname}_AosRow * restrict _rows = _t->_priv_rows;\n    (void)_rows;"
                    );
                } else if !pr.reads.is_empty() {
                    let _ = writeln!(
                        out,
                        "    const {tname}_AosRow * restrict _rows = _t->_priv_rows;\n    (void)_rows;"
                    );
                }
            }
            HostLayoutMode::Soa => {
                for w in &pr.writes {
                    let fd = tbl.find_field(w).unwrap();
                    if let HostFieldTy::Scalar(s) = fd.ty {
                        let _ = writeln!(
                            out,
                            "    {} * restrict _col_{w} = _t->_priv_col_{w};\n    (void)_col_{w};",
                            s.c_type()
                        );
                    }
                }
                for r in &pr.reads {
                    let fd = tbl.find_field(r).unwrap();
                    if let HostFieldTy::Scalar(s) = fd.ty {
                        let _ = writeln!(
                            out,
                            "    const {} * restrict _col_{r} = _t->_priv_col_{r};\n    (void)_col_{r};",
                            s.c_type()
                        );
                    }
                }
            }
            HostLayoutMode::Groups(gs) => {
                for g in gs {
                    let any_w = g.fields.iter().any(|f| pr.writes.contains(f));
                    let any_r = g.fields.iter().any(|f| pr.reads.contains(f));
                    if !any_w && !any_r {
                        continue;
                    }
                    let qual = if any_w { "" } else { "const " };
                    if g.fields.len() == 1 {
                        let fnm = &g.fields[0];
                        let fd = tbl.find_field(fnm).unwrap();
                        if let HostFieldTy::Scalar(s) = fd.ty {
                            let _ = writeln!(
                                out,
                                "    {qual}{} * restrict _col_{fnm} = _t->_priv_col_{fnm};\n    (void)_col_{fnm};",
                                s.c_type()
                            );
                        }
                    } else {
                        let gnm = &g.name;
                        let _ = writeln!(
                            out,
                            "    {qual}{tname}_Grp_{gnm} * restrict _grp_{gnm} = _t->_priv_grp_{gnm};\n    (void)_grp_{gnm};"
                        );
                    }
                }
            }
        }

        for (ft_nm, fld_nm) in &pr.fk_writes {
            let ft = spec.find_foreign_table(ft_nm).unwrap();
            let ff = ft.find_field(fld_nm).unwrap();
            let _ = writeln!(
                out,
                "    {} * restrict _fk_{}_{ft_nm}_{fld_nm} = _fk_tbl_{ft_nm}->_priv_col_{fld_nm};\n    (void)_fk_{}_{ft_nm}_{fld_nm};",
                ff.ty.c_type(),
                ft_nm.len(),
                ft_nm.len()
            );
        }
        for (ft_nm, fld_nm) in &pr.fk_reads {
            let ft = spec.find_foreign_table(ft_nm).unwrap();
            let ff = ft.find_field(fld_nm).unwrap();
            let _ = writeln!(
                out,
                "    const {} * restrict _fk_{}_{ft_nm}_{fld_nm} = _fk_tbl_{ft_nm}->_priv_col_{fld_nm};\n    (void)_fk_{}_{ft_nm}_{fld_nm};",
                ff.ty.c_type(),
                ft_nm.len(),
                ft_nm.len()
            );
        }

        if let Some(ens) = &pr.ensures {
            let mut ens_olds = Vec::new();
            collect_ensures_olds(ens, &mut ens_olds);
            if !ens_olds.is_empty() {
                out.push_str("#ifndef NDEBUG\n");
                for (i, old_node) in ens_olds.iter().enumerate() {
                    if let ProcExpr::Old(inner, ty) = old_node {
                        let mut opre = String::new();
                        let oc = emit_proc_expr_c(spec, inner, mode, &mut opre, &mut seq, "    ");
                        out.push_str(&opre);
                        let _ = writeln!(
                            out,
                            "    const {} _ermn_old_{i} = {oc};\n    (void)_ermn_old_{i};",
                            ty.c_type()
                        );
                    }
                }
                out.push_str("#endif\n");
            }
        }

        let ps_opt = sched.find_proc_schedule(&pr.name);
        if matches!(ps_opt.map(|p| p.vectorize), Some(ProcVectorizeMode::Force)) {
            out.push_str("#if defined(__clang__)\n#pragma clang diagnostic ignored \"-Wpass-failed\"\n#endif\n");
        }
        emit_proc_stmts_c(out, spec, &pr.body, pr, mode, ps_opt, 4, &mut seq);

        match pr.ret_ty {
            ProcRetTy::Void => {
                if !matches!(pr.body.last(), Some(ProcStmt::Return(_))) {
                    if let Some(ens) = &pr.ensures {
                        let mut epre = String::new();
                        let mut ens_olds = Vec::new();
                        collect_ensures_olds(ens, &mut ens_olds);
                        let ens_raw = emit_proc_ensures_expr_c(
                            spec, ens, mode, &ens_olds, &mut epre, &mut seq, "        ",
                        );
                        emit_debug_assert_with_prelude(out, "    ", &epre, &ens_raw);
                    }
                }
            }
            ProcRetTy::Scalar(rty) => {
                let ends_with_ret = matches!(
                    pr.body.last(),
                    Some(
                        ProcStmt::Return(_)
                            | ProcStmt::Call {
                                assign: Some(CallAssignKind::ReturnScalar(_)),
                                ..
                            }
                    )
                );
                if !ends_with_ret {
                    let _ = writeln!(out, "    return {};", c_val_zero(rty));
                }
            }
        }
        out.push_str("}\n\n");

        // 3. Emit fail-closed wrapper `<prefix>_try_<name>(...)` returning `false`
        //    on NULL `(out ...)` pointers or failed `<prefix>_req_<name>(...)` without aborting.
        let mut try_sig_params = sig_params.clone();
        let mut proc_call_args = Vec::new();
        if has_tbl {
            proc_call_args.push("_t".to_string());
        }
        for (ft, _) in &touched_fts {
            proc_call_args.push(format!("_fk_tbl_{}", ft.name));
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::OutScalar(_) => proc_call_args.push(format!("_out_{}", p.name)),
                _ => proc_call_args.push(format!("_v_{}", p.name)),
            }
        }
        if let ProcRetTy::Scalar(s) = pr.ret_ty {
            try_sig_params.push(format!("{} * restrict _ret_out", s.c_type()));
        }
        let try_sig_str = if try_sig_params.is_empty() {
            "void".to_string()
        } else {
            try_sig_params.join(", ")
        };
        let _ = writeln!(
            out,
            "static inline bool {prefix}_try_{}({try_sig_str}) {{",
            pr.name,
        );
        for p in &pr.params {
            if matches!(p.ty, ProcParamTy::OutScalar(_)) {
                let _ = writeln!(out, "    if (_out_{} == NULL) return false;", p.name);
            }
        }
        let _ = writeln!(
            out,
            "    if (!{prefix}_req_{}({})) return false;",
            pr.name,
            req_call_args.join(", ")
        );
        match pr.ret_ty {
            ProcRetTy::Void => {
                let _ = writeln!(
                    out,
                    "    {prefix}_proc_{}({});\n    return true;",
                    pr.name,
                    proc_call_args.join(", ")
                );
            }
            ProcRetTy::Scalar(_) => {
                let _ = writeln!(
                    out,
                    "    const {ret_c} _ret_val = {prefix}_proc_{}({});\n    if (_ret_out != NULL) *_ret_out = _ret_val;\n    return true;",
                    pr.name,
                    proc_call_args.join(", ")
                );
            }
        }
        out.push_str("}\n\n");
    }
}
