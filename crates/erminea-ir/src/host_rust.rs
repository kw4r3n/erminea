//! Standalone zero-dependency Rust code generator for `HostSpecModule` + `HostScheduleDef`.
//! Supports `aos`, `soa`, and `(groups ...)` layouts, `dynamic_cap` `Vec`-backed storage,
//! zero-copy column slices, wrapping/safe arithmetic matching C11/SMT semantics, domains,
//! foreign tables, single-owner `proc`s, and concurrent `protocol` atomics (`CLAIMING_BIT`).

use erminea_spec::host_proc::{
    ByteCodecOp, CallAssignKind, HostConstVal, HostForeignTableDef, HostProcDef, ProcBinOp,
    ProcCallArg, ProcExpr, ProcLogicOp, ProcParamTy, ProcRelOp, ProcRetTy, ProcStmt,
};
use erminea_spec::host_proto::{
    HostColumnGroup, HostFieldDef, HostFieldTy, HostLayoutMode, HostProtocolDef, HostScalarTy,
    HostScheduleDef, HostSingleOwnerDef, HostSpecModule, HostTableDef, HostTransitionKind,
};
use erminea_spec::ColDomain;
use std::fmt::Write as _;

const CLAIMING_BIT: u32 = 0x8000_0000;

fn rust_scalar_ty(s: HostScalarTy) -> &'static str {
    match s {
        HostScalarTy::U8 => "u8",
        HostScalarTy::U16 => "u16",
        HostScalarTy::I16 => "i16",
        HostScalarTy::U32 => "u32",
        HostScalarTy::U64 => "u64",
        HostScalarTy::I32 => "i32",
        HostScalarTy::F32 => "f32",
    }
}

fn rust_scalar_zero(s: HostScalarTy) -> &'static str {
    match s {
        HostScalarTy::U8 => "0u8",
        HostScalarTy::U16 => "0u16",
        HostScalarTy::I16 => "0i16",
        HostScalarTy::U32 => "0u32",
        HostScalarTy::U64 => "0u64",
        HostScalarTy::I32 => "0i32",
        HostScalarTy::F32 => "0.0f32",
    }
}

fn emit_rust_int_lit(iv: i128, ty: HostScalarTy) -> String {
    match ty {
        HostScalarTy::U8 => format!("{}u8", iv as i64 as u8),
        HostScalarTy::U16 => format!("{}u16", iv as i64 as u16),
        HostScalarTy::I16 => {
            let v = iv as i64 as i16;
            if v == i16::MIN {
                "i16::MIN".to_string()
            } else {
                format!("{v}i16")
            }
        }
        HostScalarTy::U32 => format!("{}u32", iv as i64 as u32),
        HostScalarTy::U64 => format!("{}u64", iv as u64),
        HostScalarTy::I32 => {
            let v = iv as i64 as i32;
            if v == i32::MIN {
                "i32::MIN".to_string()
            } else {
                format!("{v}i32")
            }
        }
        HostScalarTy::F32 => emit_rust_f32_lit(iv as f32),
    }
}

fn emit_rust_f32_lit(fv: f32) -> String {
    if fv.is_nan() {
        return "f32::NAN".to_string();
    }
    if fv.is_infinite() {
        return if fv.is_sign_negative() {
            "f32::NEG_INFINITY".to_string()
        } else {
            "f32::INFINITY".to_string()
        };
    }
    let mut s = format!("{fv:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s.push_str("f32");
    s
}

fn emit_rust_bytes_lit(pat: &[u8], lowercase_ascii: bool) -> String {
    let mut out = String::with_capacity(pat.len() * 4 + 3);
    out.push_str("b\"");
    for &raw_b in pat {
        let b = if lowercase_ascii {
            raw_b.to_ascii_lowercase()
        } else {
            raw_b
        };
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            0x20..=0x7E => out.push(b as char),
            _ => {
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push('"');
    out
}

fn find_group_for_field<'a>(groups: &'a [HostColumnGroup], field: &str) -> &'a HostColumnGroup {
    groups
        .iter()
        .find(|g| g.fields.iter().any(|f| f == field))
        .expect("validated group partition must cover every field")
}

fn proc_touched_foreign_tables<'a>(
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

fn rust_field_access(
    mode: &HostLayoutMode,
    tbl_expr: &str,
    field: &str,
    idx_expr: &str,
    concurrent: bool,
) -> String {
    let inner = match mode {
        HostLayoutMode::Aos => format!("_priv_rows[{idx_expr}]._f_{field}"),
        HostLayoutMode::Soa => format!("_priv_col_{field}[{idx_expr}]"),
        HostLayoutMode::Groups(gs) => {
            let g = find_group_for_field(gs, field);
            if g.fields.len() == 1 {
                format!("_priv_col_{field}[{idx_expr}]")
            } else {
                format!("_priv_grp_{}[{idx_expr}]._f_{field}", g.name)
            }
        }
        HostLayoutMode::AoSoA8Interleaved => unreachable!(),
    };
    if concurrent {
        format!("(*{tbl_expr}._payload.get()).{inner}")
    } else {
        format!("{tbl_expr}.{inner}")
    }
}

fn emit_rust_domains(out: &mut String, spec: &HostSpecModule) {
    for dom in &spec.domains {
        match dom {
            ColDomain::Enum { name, variants } => {
                out.push_str("#[repr(u32)]\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
                let _ = writeln!(out, "pub enum {name} {{");
                for (i, v) in variants.iter().enumerate() {
                    let _ = writeln!(out, "    {v} = {i}u32,");
                }
                out.push_str("}\n\n");
            }
            ColDomain::Bitflags { name, all_mask, .. } => {
                let ty = if *all_mask > u32::MAX as u64 {
                    "u64"
                } else {
                    "u32"
                };
                let _ = writeln!(out, "pub type {name} = {ty};\n");
            }
        }
    }
}

fn emit_rust_consts(out: &mut String, spec: &HostSpecModule) {
    for c in &spec.consts {
        let val = match c.val {
            HostConstVal::Int(iv) => emit_rust_int_lit(iv, c.ty),
            HostConstVal::Float(fv) => emit_rust_f32_lit(fv),
        };
        let _ = writeln!(out, "pub const {}: {} = {val};", c.name, rust_scalar_ty(c.ty));
    }
    if !spec.consts.is_empty() {
        out.push('\n');
    }
}

fn emit_rust_foreign_tables(out: &mut String, spec: &HostSpecModule) {
    for ft in &spec.foreign_tables {
        let name = &ft.name;
        let cap = ft.cap;
        let _ = writeln!(out, "pub struct {name} {{");
        for f in &ft.fields {
            let _ = writeln!(out, "    pub _priv_col_{}: Vec<{}>,", f.name, rust_scalar_ty(f.ty));
        }
        out.push_str("}\n\n");
        let _ = writeln!(out, "impl {name} {{");
        let _ = writeln!(out, "    pub const CAP: usize = {cap};");
        let _ = writeln!(out, "    pub fn new() -> Self {{");
        out.push_str("        Self {\n");
        for f in &ft.fields {
            let _ = writeln!(
                out,
                "            _priv_col_{}: vec![{}; {cap}],",
                f.name,
                rust_scalar_zero(f.ty)
            );
        }
        out.push_str("        }\n    }\n");
        for f in &ft.fields {
            let rty = rust_scalar_ty(f.ty);
            let fnm = &f.name;
            let _ = writeln!(
                out,
                "    pub fn get_{fnm}(&self, idx: usize) -> {rty} {{ debug_assert!(idx < {cap}); self._priv_col_{fnm}[idx] }}"
            );
            let _ = writeln!(
                out,
                "    pub fn set_{fnm}(&mut self, idx: usize, val: {rty}) {{ debug_assert!(idx < {cap}); self._priv_col_{fnm}[idx] = val; }}"
            );
        }
        out.push_str("}\n\n");
    }
}

fn emit_packed_row_struct(out: &mut String, struct_name: &str, fields: &[&HostFieldDef]) {
    let mut scalar_fields: Vec<&HostFieldDef> = fields
        .iter()
        .copied()
        .filter(|f| matches!(f.ty, HostFieldTy::Scalar(_)))
        .collect();
    scalar_fields.sort_by(|a, b| b.ty.align_bytes().cmp(&a.ty.align_bytes()));

    out.push_str("#[repr(C)]\n#[derive(Clone, Copy)]\n");
    let _ = writeln!(out, "pub struct {struct_name} {{");
    for f in fields {
        if let HostFieldTy::Array { elem, len } = f.ty {
            let _ = writeln!(out, "    pub _f_{}: [{}; {len}],", f.name, rust_scalar_ty(elem));
        }
    }
    for f in &scalar_fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let _ = writeln!(out, "    pub _f_{}: {},", f.name, rust_scalar_ty(s));
        }
    }
    out.push_str("}\n\n");

    let _ = writeln!(out, "impl Default for {struct_name} {{");
    out.push_str("    fn default() -> Self {\n        Self {\n");
    for f in fields {
        if let HostFieldTy::Array { elem, len } = f.ty {
            let _ = writeln!(
                out,
                "            _f_{}: [{}; {len}],",
                f.name,
                rust_scalar_zero(elem)
            );
        }
    }
    for f in &scalar_fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let _ = writeln!(out, "            _f_{}: {},", f.name, rust_scalar_zero(s));
        }
    }
    out.push_str("        }\n    }\n}\n\n");
}

fn emit_payload_fields_and_inits(
    tbl: &HostTableDef,
    mode: &HostLayoutMode,
    cap_expr: &str,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut decls = Vec::new();
    let mut inits = Vec::new();
    let mut clears = Vec::new();
    match mode {
        HostLayoutMode::Aos => {
            let row_ty = format!("{}_AosRow", tbl.name);
            decls.push(format!("_priv_rows: Vec<{row_ty}>"));
            inits.push(format!("_priv_rows: vec![{row_ty}::default(); {cap_expr}]"));
            clears.push(format!("_priv_rows.resize(min_cap, {row_ty}::default())"));
        }
        HostLayoutMode::Soa => {
            for f in &tbl.fields {
                match f.ty {
                    HostFieldTy::Scalar(s) => {
                        let rty = rust_scalar_ty(s);
                        let z = rust_scalar_zero(s);
                        decls.push(format!("_priv_col_{}: Vec<{rty}>", f.name));
                        inits.push(format!("_priv_col_{}: vec![{z}; {cap_expr}]", f.name));
                        clears.push(format!("_priv_col_{}.resize(min_cap, {z})", f.name));
                    }
                    HostFieldTy::Array { elem, len } => {
                        let rty = rust_scalar_ty(elem);
                        let z = rust_scalar_zero(elem);
                        decls.push(format!("_priv_col_{}: Vec<[{rty}; {len}]>", f.name));
                        inits.push(format!("_priv_col_{}: vec![[{z}; {len}]; {cap_expr}]", f.name));
                        clears.push(format!("_priv_col_{}.resize(min_cap, [{z}; {len}])", f.name));
                    }
                }
            }
        }
        HostLayoutMode::Groups(gs) => {
            for g in gs {
                if g.fields.len() == 1 {
                    let f = tbl.find_field(&g.fields[0]).unwrap();
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let rty = rust_scalar_ty(s);
                            let z = rust_scalar_zero(s);
                            decls.push(format!("_priv_col_{}: Vec<{rty}>", f.name));
                            inits.push(format!("_priv_col_{}: vec![{z}; {cap_expr}]", f.name));
                            clears.push(format!("_priv_col_{}.resize(min_cap, {z})", f.name));
                        }
                        HostFieldTy::Array { elem, len } => {
                            let rty = rust_scalar_ty(elem);
                            let z = rust_scalar_zero(elem);
                            decls.push(format!("_priv_col_{}: Vec<[{rty}; {len}]>", f.name));
                            inits.push(format!(
                                "_priv_col_{}: vec![[{z}; {len}]; {cap_expr}]",
                                f.name
                            ));
                            clears.push(format!(
                                "_priv_col_{}.resize(min_cap, [{z}; {len}])",
                                f.name
                            ));
                        }
                    }
                } else {
                    let gty = format!("{}_Grp_{}", tbl.name, g.name);
                    decls.push(format!("_priv_grp_{}: Vec<{gty}>", g.name));
                    inits.push(format!("_priv_grp_{}: vec![{gty}::default(); {cap_expr}]", g.name));
                    clears.push(format!("_priv_grp_{}.resize(min_cap, {gty}::default())", g.name));
                }
            }
        }
        HostLayoutMode::AoSoA8Interleaved => unreachable!(),
    }
    (decls, inits, clears)
}

fn emit_table_row_structs(out: &mut String, tbl: &HostTableDef, mode: &HostLayoutMode) {
    match mode {
        HostLayoutMode::Aos => {
            let all_refs: Vec<&HostFieldDef> = tbl.fields.iter().collect();
            emit_packed_row_struct(out, &format!("{}_AosRow", tbl.name), &all_refs);
        }
        HostLayoutMode::Groups(gs) => {
            for g in gs {
                if g.fields.len() >= 2 {
                    let grefs: Vec<&HostFieldDef> = g
                        .fields
                        .iter()
                        .map(|fnm| tbl.find_field(fnm).unwrap())
                        .collect();
                    emit_packed_row_struct(
                        out,
                        &format!("{}_Grp_{}", tbl.name, g.name),
                        &grefs,
                    );
                }
            }
        }
        HostLayoutMode::Soa | HostLayoutMode::AoSoA8Interleaved => {}
    }
}

fn emit_col_slice_accessors(
    out: &mut String,
    tbl: &HostTableDef,
    mode: &HostLayoutMode,
    concurrent: bool,
) {
    if concurrent {
        return;
    }
    match mode {
        HostLayoutMode::Soa => {
            for f in &tbl.fields {
                if let HostFieldTy::Scalar(s) = f.ty {
                    let rty = rust_scalar_ty(s);
                    let _ = writeln!(
                        out,
                        "    pub fn col_{}(&self) -> &[{rty}] {{ &self._priv_col_{} }}",
                        f.name, f.name
                    );
                    let _ = writeln!(
                        out,
                        "    pub fn col_{}_mut(&mut self) -> &mut [{rty}] {{ &mut self._priv_col_{} }}",
                        f.name, f.name
                    );
                }
            }
        }
        HostLayoutMode::Groups(gs) => {
            for g in gs {
                if g.fields.len() == 1 {
                    let f = tbl.find_field(&g.fields[0]).unwrap();
                    if let HostFieldTy::Scalar(s) = f.ty {
                        let rty = rust_scalar_ty(s);
                        let _ = writeln!(
                            out,
                            "    pub fn col_{}(&self) -> &[{rty}] {{ &self._priv_col_{} }}",
                            f.name, f.name
                        );
                        let _ = writeln!(
                            out,
                            "    pub fn col_{}_mut(&mut self) -> &mut [{rty}] {{ &mut self._priv_col_{} }}",
                            f.name, f.name
                        );
                    }
                }
            }
        }
        HostLayoutMode::Aos | HostLayoutMode::AoSoA8Interleaved => {}
    }
}

fn emit_rust_proc_helpers(out: &mut String) {
    out.push_str(
        r#"fn erminea_read_u8(buf: &[u8], pos: usize) -> u8 { buf[pos] }
fn erminea_read_u16_le(buf: &[u8], pos: usize) -> u16 { u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap()) }
fn erminea_read_u16_be(buf: &[u8], pos: usize) -> u16 { u16::from_be_bytes(buf[pos..pos + 2].try_into().unwrap()) }
fn erminea_read_u32_le(buf: &[u8], pos: usize) -> u32 { u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) }
fn erminea_read_u32_be(buf: &[u8], pos: usize) -> u32 { u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) }
fn erminea_read_u64_le(buf: &[u8], pos: usize) -> u64 { u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) }
fn erminea_read_u64_be(buf: &[u8], pos: usize) -> u64 { u64::from_be_bytes(buf[pos..pos + 8].try_into().unwrap()) }
fn erminea_write_u8(buf: &mut [u8], pos: usize, v: u8) { buf[pos] = v; }
fn erminea_write_u16_le(buf: &mut [u8], pos: usize, v: u16) { buf[pos..pos + 2].copy_from_slice(&v.to_le_bytes()); }
fn erminea_write_u16_be(buf: &mut [u8], pos: usize, v: u16) { buf[pos..pos + 2].copy_from_slice(&v.to_be_bytes()); }
fn erminea_write_u32_le(buf: &mut [u8], pos: usize, v: u32) { buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes()); }
fn erminea_write_u32_be(buf: &mut [u8], pos: usize, v: u32) { buf[pos..pos + 4].copy_from_slice(&v.to_be_bytes()); }
fn erminea_write_u64_le(buf: &mut [u8], pos: usize, v: u64) { buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes()); }
fn erminea_write_u64_be(buf: &mut [u8], pos: usize, v: u64) { buf[pos..pos + 8].copy_from_slice(&v.to_be_bytes()); }
fn erminea_div_u8(a: u8, b: u8) -> u8 { if b == 0 { 0 } else { a / b } }
fn erminea_rem_u8(a: u8, b: u8) -> u8 { if b == 0 { 0 } else { a % b } }
fn erminea_div_u16(a: u16, b: u16) -> u16 { if b == 0 { 0 } else { a / b } }
fn erminea_rem_u16(a: u16, b: u16) -> u16 { if b == 0 { 0 } else { a % b } }
fn erminea_div_i16(a: i16, b: i16) -> i16 { if b == 0 { 0 } else if a == i16::MIN && b == -1 { i16::MIN } else { a / b } }
fn erminea_rem_i16(a: i16, b: i16) -> i16 { if b == 0 { 0 } else if a == i16::MIN && b == -1 { 0 } else { a % b } }
fn erminea_div_u32(a: u32, b: u32) -> u32 { if b == 0 { 0 } else { a / b } }
fn erminea_rem_u32(a: u32, b: u32) -> u32 { if b == 0 { 0 } else { a % b } }
fn erminea_div_i32(a: i32, b: i32) -> i32 { if b == 0 { 0 } else if a == i32::MIN && b == -1 { i32::MIN } else { a / b } }
fn erminea_rem_i32(a: i32, b: i32) -> i32 { if b == 0 { 0 } else if a == i32::MIN && b == -1 { 0 } else { a % b } }
fn erminea_div_u64(a: u64, b: u64) -> u64 { if b == 0 { 0 } else { a / b } }
fn erminea_rem_u64(a: u64, b: u64) -> u64 { if b == 0 { 0 } else { a % b } }
fn erminea_ashr_i16(x: i16, s: u32) -> i16 { x.wrapping_shr(s & 15) }
fn erminea_ashr_i32(x: i32, s: u32) -> i32 { x.wrapping_shr(s & 31) }
fn erminea_abs_i16(v: i16) -> i16 { v.wrapping_abs() }
fn erminea_abs_i32(v: i32) -> i32 { v.wrapping_abs() }
fn erminea_abs_f32(v: f32) -> f32 { if v < 0.0f32 { -v } else { v } }
fn erminea_clamp_i32(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { lo } else if x > hi { hi } else { x } }
fn erminea_clamp_u32(x: u32, lo: u32, hi: u32) -> u32 { if x < lo { lo } else if x > hi { hi } else { x } }
fn erminea_clamp_f32(x: f32, lo: f32, hi: f32) -> f32 { if x < lo { lo } else if x > hi { hi } else { x } }
fn erminea_f32_to_u8(x: f32) -> u8 { if x.is_nan() || x < 0.0f32 { 0 } else if x >= 255.0f32 { 255 } else { x as u8 } }
fn erminea_f32_to_u16(x: f32) -> u16 { if x.is_nan() || x < 0.0f32 { 0 } else if x >= 65535.0f32 { 65535 } else { x as u16 } }
fn erminea_f32_to_i16(x: f32) -> i16 { if x.is_nan() { 0 } else if x <= -32768.0f32 { i16::MIN } else if x >= 32767.0f32 { i16::MAX } else { x as i16 } }
fn erminea_f32_to_u32(x: f32) -> u32 { if x.is_nan() || x < 0.0f32 { 0 } else if x >= 4294967040.0f32 { 4294967040 } else { x as u32 } }
fn erminea_f32_to_i32(x: f32) -> i32 { if x.is_nan() { 0 } else if x <= -2147483648.0f32 { i32::MIN } else if x >= 2147483520.0f32 { 2147483520 } else { x as i32 } }
fn erminea_f32_to_u64(x: f32) -> u64 { if x.is_nan() || x < 0.0f32 { 0 } else if x >= 18446742974197923840.0f32 { 18446742974197923840 } else { x as u64 } }
fn erminea_eq_bytes(s: &[u8], off: usize, n: usize, pat: &[u8]) -> bool { n == pat.len() && off <= s.len() && s.len() - off >= n && &s[off..off + n] == pat }
fn erminea_eq_ascii_ci(s: &[u8], off: usize, n: usize, pat_low: &[u8]) -> bool { if n != pat_low.len() || off > s.len() || s.len() - off < n { return false; } for i in 0..n { if s[off + i].to_ascii_lowercase() != pat_low[i] { return false; } } true }
fn erminea_starts_with(s: &[u8], s_len: usize, off: usize, pat: &[u8]) -> bool { off <= s_len && s_len - off >= pat.len() && off <= s.len() && s.len() - off >= pat.len() && &s[off..off + pat.len()] == pat }
fn erminea_starts_with_ci(s: &[u8], s_len: usize, off: usize, pat_low: &[u8]) -> bool { off <= s_len && s_len - off >= pat_low.len() && erminea_eq_ascii_ci(s, off, pat_low.len(), pat_low) }

"#,
    );
}

fn byte_reader_rust_name(op: ByteCodecOp) -> &'static str {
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

fn byte_writer_rust_name(op: ByteCodecOp) -> &'static str {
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

fn emit_rust_call(
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
    callee: &str,
    args: &[ProcCallArg],
    mode: &HostLayoutMode,
    concurrent: bool,
) -> String {
    let callee_def = so.procs.iter().find(|p| p.name == callee).unwrap();
    let mut call_args = Vec::new();
    for (ft, is_w) in proc_touched_foreign_tables(spec, callee_def) {
        if is_w {
            call_args.push(format!("&mut *_fk_tbl_{}", ft.name));
        } else {
            call_args.push(format!("&*_fk_tbl_{}", ft.name));
        }
    }
    for (idx, a) in args.iter().enumerate() {
        match a {
            ProcCallArg::Expr(e) => {
                call_args.push(emit_rust_expr(spec, so, e, mode, concurrent));
            }
            ProcCallArg::OutTarget {
                name,
                is_caller_out,
                ..
            } => {
                if *is_caller_out {
                    call_args.push(format!("&mut *_out_{name}"));
                } else {
                    call_args.push(format!("&mut _v_{name}"));
                }
            }
            ProcCallArg::SliceVar { param_name, .. } => {
                let callee_mut = matches!(
                    callee_def.params.get(idx).map(|p| &p.ty),
                    Some(ProcParamTy::MutSlice { .. })
                );
                if callee_mut {
                    call_args.push(format!("&mut *_v_{param_name}"));
                } else {
                    call_args.push(format!("&*_v_{param_name}"));
                }
            }
        }
    }
    if so.has_target_table() {
        format!("self.proc_{callee}({})", call_args.join(", "))
    } else {
        format!("proc_{callee}({})", call_args.join(", "))
    }
}

fn emit_rust_expr(
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
    e: &ProcExpr,
    mode: &HostLayoutMode,
    concurrent: bool,
) -> String {
    match e {
        ProcExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
        ProcExpr::IntLit(iv, ty) => emit_rust_int_lit(*iv, *ty),
        ProcExpr::FloatLit(fv) => emit_rust_f32_lit(*fv),
        ProcExpr::Var(name, _) | ProcExpr::OutRead(name, _) => format!("_v_{name}"),
        ProcExpr::Let(bindings, body, _ty) => {
            let mut s = String::from("{ ");
            for (name, ve, vty) in bindings {
                let vr = emit_rust_expr(spec, so, ve, mode, concurrent);
                let _ = write!(s, "let _v_{name}: {} = {vr}; ", rust_scalar_ty(*vty));
            }
            let br = emit_rust_expr(spec, so, body, mode, concurrent);
            s.push_str(&br);
            s.push_str(" }");
            s
        }
        ProcExpr::ColAt { col, idx, .. } => {
            let ir = emit_rust_expr(spec, so, idx, mode, concurrent);
            let idx_usize = format!("({ir}) as usize");
            let acc = rust_field_access(mode, "self", col, &idx_usize, concurrent);
            if concurrent {
                format!("unsafe {{ {acc} }}")
            } else {
                acc
            }
        }
        ProcExpr::SliceAt {
            slice_param, idx, ..
        } => {
            let ir = emit_rust_expr(spec, so, idx, mode, concurrent);
            format!("_v_{slice_param}[({ir}) as usize]")
        }
        ProcExpr::FkAt {
            fk_table,
            field,
            idx,
            ..
        } => {
            let ir = emit_rust_expr(spec, so, idx, mode, concurrent);
            format!("_fk_tbl_{fk_table}._priv_col_{field}[({ir}) as usize]")
        }
        ProcExpr::ByteRead {
            slice_param,
            pos,
            op,
            ..
        } => {
            let pr = emit_rust_expr(spec, so, pos, mode, concurrent);
            format!(
                "{}(&*_v_{slice_param}, ({pr}) as usize)",
                byte_reader_rust_name(*op)
            )
        }
        ProcExpr::SliceEqLit {
            slice_param,
            len_param,
            off,
            sub_len,
            pat,
            ascii_ci,
        } => {
            let or = emit_rust_expr(spec, so, off, mode, concurrent);
            let pat_r = emit_rust_bytes_lit(pat, *ascii_ci);
            match (sub_len, *ascii_ci) {
                (Some(sub_e), false) => {
                    let sr = emit_rust_expr(spec, so, sub_e, mode, concurrent);
                    format!("erminea_eq_bytes(&*_v_{slice_param}, ({or}) as usize, ({sr}) as usize, {pat_r})")
                }
                (Some(sub_e), true) => {
                    let sr = emit_rust_expr(spec, so, sub_e, mode, concurrent);
                    format!("erminea_eq_ascii_ci(&*_v_{slice_param}, ({or}) as usize, ({sr}) as usize, {pat_r})")
                }
                (None, false) => {
                    format!("erminea_starts_with(&*_v_{slice_param}, (_v_{len_param}) as usize, ({or}) as usize, {pat_r})")
                }
                (None, true) => {
                    format!("erminea_starts_with_ci(&*_v_{slice_param}, (_v_{len_param}) as usize, ({or}) as usize, {pat_r})")
                }
            }
        }
        ProcExpr::PureProcCall { callee, args, .. } => {
            emit_rust_call(spec, so, callee, args, mode, concurrent)
        }
        ProcExpr::Cast {
            src,
            src_ty,
            dst_ty,
        } => {
            let sr = emit_rust_expr(spec, so, src, mode, concurrent);
            if *src_ty == HostScalarTy::F32 && *dst_ty != HostScalarTy::F32 {
                format!("erminea_f32_to_{}({sr})", dst_ty.as_str())
            } else {
                format!("(({sr}) as {})", rust_scalar_ty(*dst_ty))
            }
        }
        ProcExpr::Neg(inner, ty) => {
            let ir = emit_rust_expr(spec, so, inner, mode, concurrent);
            if *ty == HostScalarTy::F32 {
                format!("(-({ir}))")
            } else {
                format!("(({ir}).wrapping_neg())")
            }
        }
        ProcExpr::Abs(inner, ty) => {
            let ir = emit_rust_expr(spec, so, inner, mode, concurrent);
            match ty {
                HostScalarTy::I16 => format!("erminea_abs_i16({ir})"),
                HostScalarTy::I32 => format!("erminea_abs_i32({ir})"),
                HostScalarTy::F32 => format!("erminea_abs_f32({ir})"),
                _ => ir,
            }
        }
        ProcExpr::BitNot(inner, _) => {
            let ir = emit_rust_expr(spec, so, inner, mode, concurrent);
            format!("(!({ir}))")
        }
        ProcExpr::Not(inner) => {
            let ir = emit_rust_expr(spec, so, inner, mode, concurrent);
            format!("(!({ir}))")
        }
        ProcExpr::BinOp(op, lhs, rhs, ty) => {
            let lr = emit_rust_expr(spec, so, lhs, mode, concurrent);
            let rr = emit_rust_expr(spec, so, rhs, mode, concurrent);
            if *ty == HostScalarTy::F32 {
                let sym = match op {
                    ProcBinOp::Add => "+",
                    ProcBinOp::Sub => "-",
                    ProcBinOp::Mul => "*",
                    ProcBinOp::Div => "/",
                    _ => unreachable!(),
                };
                return format!("(({lr}) {sym} ({rr}))");
            }
            let mask = ty.bit_width() - 1;
            match op {
                ProcBinOp::Add => format!("(({lr}).wrapping_add({rr}))"),
                ProcBinOp::Sub => format!("(({lr}).wrapping_sub({rr}))"),
                ProcBinOp::Mul => format!("(({lr}).wrapping_mul({rr}))"),
                ProcBinOp::Div => format!("erminea_div_{}({lr}, {rr})", ty.as_str()),
                ProcBinOp::Rem => format!("erminea_rem_{}({lr}, {rr})", ty.as_str()),
                ProcBinOp::BitAnd => format!("(({lr}) & ({rr}))"),
                ProcBinOp::BitOr => format!("(({lr}) | ({rr}))"),
                ProcBinOp::BitXor => format!("(({lr}) ^ ({rr}))"),
                ProcBinOp::Shl => format!("(({lr}).wrapping_shl((({rr}) as u32) & {mask}u32))"),
                ProcBinOp::Shr => match ty {
                    HostScalarTy::I16 => format!("erminea_ashr_i16({lr}, ({rr}) as u32)"),
                    HostScalarTy::I32 => format!("erminea_ashr_i32({lr}, ({rr}) as u32)"),
                    _ => format!("(({lr}).wrapping_shr((({rr}) as u32) & {mask}u32))"),
                },
            }
        }
        ProcExpr::Clamp { x, lo, hi, ty } => {
            let xr = emit_rust_expr(spec, so, x, mode, concurrent);
            let lor = emit_rust_expr(spec, so, lo, mode, concurrent);
            let hir = emit_rust_expr(spec, so, hi, mode, concurrent);
            match ty {
                HostScalarTy::I32 => format!("erminea_clamp_i32({xr}, {lor}, {hir})"),
                HostScalarTy::U32 => format!("erminea_clamp_u32({xr}, {lor}, {hir})"),
                HostScalarTy::F32 => format!("erminea_clamp_f32({xr}, {lor}, {hir})"),
                _ => format!("(if ({xr}) < ({lor}) {{ {lor} }} else if ({xr}) > ({hir}) {{ {hir} }} else {{ {xr} }})"),
            }
        }
        ProcExpr::MinMax {
            is_max, lhs, rhs, ..
        } => {
            let lr = emit_rust_expr(spec, so, lhs, mode, concurrent);
            let rr = emit_rust_expr(spec, so, rhs, mode, concurrent);
            let op = if *is_max { ">" } else { "<" };
            format!("(if ({lr}) {op} ({rr}) {{ {lr} }} else {{ {rr} }})")
        }
        ProcExpr::Cmp(rop, lhs, rhs, _) => {
            let lr = emit_rust_expr(spec, so, lhs, mode, concurrent);
            let rr = emit_rust_expr(spec, so, rhs, mode, concurrent);
            let sym = match rop {
                ProcRelOp::Eq => "==",
                ProcRelOp::Ne => "!=",
                ProcRelOp::Lt => "<",
                ProcRelOp::Le => "<=",
                ProcRelOp::Gt => ">",
                ProcRelOp::Ge => ">=",
            };
            format!("(({lr}) {sym} ({rr}))")
        }
        ProcExpr::Logic(lop, lhs, rhs) => {
            let lr = emit_rust_expr(spec, so, lhs, mode, concurrent);
            let rr = emit_rust_expr(spec, so, rhs, mode, concurrent);
            match lop {
                ProcLogicOp::And => format!("(({lr}) && ({rr}))"),
                ProcLogicOp::Or => format!("(({lr}) || ({rr}))"),
                ProcLogicOp::Implies => format!("((!({lr})) || ({rr}))"),
            }
        }
        ProcExpr::Select {
            cond,
            then_e,
            else_e,
            ..
        } => {
            let cr = emit_rust_expr(spec, so, cond, mode, concurrent);
            let tr = emit_rust_expr(spec, so, then_e, mode, concurrent);
            let er = emit_rust_expr(spec, so, else_e, mode, concurrent);
            format!("(if {cr} {{ {tr} }} else {{ {er} }})")
        }
    }
}

fn emit_rust_forwarded_out_syncs(out: &mut String, pad: &str, args: &[ProcCallArg]) {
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

#[allow(clippy::too_many_arguments)]
fn emit_rust_stmts(
    out: &mut String,
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
    stmts: &[ProcStmt],
    proc_def: &HostProcDef,
    mode: &HostLayoutMode,
    concurrent: bool,
    indent: usize,
    seq: &mut usize,
) {
    let pad = " ".repeat(indent);
    for st in stmts {
        match st {
            ProcStmt::Let { name, ty, init } => {
                let ir = emit_rust_expr(spec, so, init, mode, concurrent);
                let _ = writeln!(out, "{pad}let _v_{name}: {} = {ir};", rust_scalar_ty(*ty));
            }
            ProcStmt::VarDecl { name, ty, init } => {
                let ir = emit_rust_expr(spec, so, init, mode, concurrent);
                let _ = writeln!(
                    out,
                    "{pad}let mut _v_{name}: {} = {ir};",
                    rust_scalar_ty(*ty)
                );
            }
            ProcStmt::SetVar { name, val, .. } => {
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let _ = writeln!(out, "{pad}_v_{name} = {vr};");
            }
            ProcStmt::SetOut { name, val, .. } => {
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let _ = writeln!(out, "{pad}_v_{name} = {vr};\n{pad}*_out_{name} = _v_{name};");
            }
            ProcStmt::SetCol { col, idx, val, .. } => {
                *seq += 1;
                let id = *seq;
                let ir = emit_rust_expr(spec, so, idx, mode, concurrent);
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let lval = rust_field_access(mode, "self", col, &format!("_idx_{id}"), concurrent);
                if concurrent {
                    let _ = writeln!(
                        out,
                        "{pad}{{ let _idx_{id}: usize = ({ir}) as usize; let _val_{id} = {vr}; unsafe {{ {lval} = _val_{id}; }} }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pad}{{ let _idx_{id}: usize = ({ir}) as usize; let _val_{id} = {vr}; {lval} = _val_{id}; }}"
                    );
                }
            }
            ProcStmt::SetFk {
                fk_table,
                field,
                idx,
                val,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let ir = emit_rust_expr(spec, so, idx, mode, concurrent);
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let _ = writeln!(
                    out,
                    "{pad}{{ let _idx_{id}: usize = ({ir}) as usize; let _val_{id} = {vr}; _fk_tbl_{fk_table}._priv_col_{field}[_idx_{id}] = _val_{id}; }}"
                );
            }
            ProcStmt::SetSlice {
                slice_param,
                idx,
                val,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let ir = emit_rust_expr(spec, so, idx, mode, concurrent);
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let _ = writeln!(
                    out,
                    "{pad}{{ let _idx_{id}: usize = ({ir}) as usize; let _val_{id} = {vr}; _v_{slice_param}[_idx_{id}] = _val_{id}; }}"
                );
            }
            ProcStmt::WriteBytes {
                slice_param,
                pos,
                op,
                val,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let pr = emit_rust_expr(spec, so, pos, mode, concurrent);
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let _ = writeln!(
                    out,
                    "{pad}{{ let _pos_{id}: usize = ({pr}) as usize; let _val_{id} = {vr}; {}(&mut *_v_{slice_param}, _pos_{id}, _val_{id}); }}",
                    byte_writer_rust_name(*op)
                );
            }
            ProcStmt::CopySlice {
                dst_param,
                src_param,
                dst_off,
                src_off,
                copy_len,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let dr = emit_rust_expr(spec, so, dst_off, mode, concurrent);
                let sr = emit_rust_expr(spec, so, src_off, mode, concurrent);
                let lr = emit_rust_expr(spec, so, copy_len, mode, concurrent);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(out, "{pad}    let _d_{id}: usize = ({dr}) as usize;");
                let _ = writeln!(out, "{pad}    let _s_{id}: usize = ({sr}) as usize;");
                let _ = writeln!(out, "{pad}    let _n_{id}: usize = ({lr}) as usize;");
                if dst_param == src_param {
                    let _ = writeln!(
                        out,
                        "{pad}    if _n_{id} > 0 {{ _v_{dst_param}.copy_within(_s_{id}..(_s_{id} + _n_{id}), _d_{id}); }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pad}    if _n_{id} > 0 {{ _v_{dst_param}[_d_{id}..(_d_{id} + _n_{id})].copy_from_slice(&_v_{src_param}[_s_{id}..(_s_{id} + _n_{id})]); }}"
                    );
                }
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::FillSlice {
                dst_param,
                dst_off,
                fill_len,
                val,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let dr = emit_rust_expr(spec, so, dst_off, mode, concurrent);
                let lr = emit_rust_expr(spec, so, fill_len, mode, concurrent);
                let vr = emit_rust_expr(spec, so, val, mode, concurrent);
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(out, "{pad}    let _d_{id}: usize = ({dr}) as usize;");
                let _ = writeln!(out, "{pad}    let _n_{id}: usize = ({lr}) as usize;");
                let _ = writeln!(out, "{pad}    let _fv_{id} = {vr};");
                let _ = writeln!(
                    out,
                    "{pad}    if _n_{id} > 0 {{ _v_{dst_param}[_d_{id}..(_d_{id} + _n_{id})].fill(_fv_{id}); }}"
                );
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::Call {
                assign,
                callee,
                args,
            } => {
                *seq += 1;
                let id = *seq;
                let callee_def = so.procs.iter().find(|p| p.name == *callee).unwrap();
                let mut call_args = Vec::new();
                for (ft, is_w) in proc_touched_foreign_tables(spec, callee_def) {
                    if is_w {
                        call_args.push(format!("&mut *_fk_tbl_{}", ft.name));
                    } else {
                        call_args.push(format!("&*_fk_tbl_{}", ft.name));
                    }
                }
                let _ = writeln!(out, "{pad}");
                let inner_pad = format!("{pad}    ");
                let mut bind_lines = String::new();
                for (idx, a) in args.iter().enumerate() {
                    match a {
                        ProcCallArg::Expr(e) => {
                            let er = emit_rust_expr(spec, so, e, mode, concurrent);
                            let _ = writeln!(bind_lines, "{inner_pad}let _ca_{id}_{idx} = {er};");
                            call_args.push(format!("_ca_{id}_{idx}"));
                        }
                        ProcCallArg::OutTarget {
                            name,
                            is_caller_out,
                            ..
                        } => {
                            if *is_caller_out {
                                call_args.push(format!("&mut *_out_{name}"));
                            } else {
                                call_args.push(format!("&mut _v_{name}"));
                            }
                        }
                        ProcCallArg::SliceVar { param_name, .. } => {
                            let callee_mut = matches!(
                                callee_def.params.get(idx).map(|p| &p.ty),
                                Some(ProcParamTy::MutSlice { .. })
                            );
                            if callee_mut {
                                call_args.push(format!("&mut *_v_{param_name}"));
                            } else {
                                call_args.push(format!("&*_v_{param_name}"));
                            }
                        }
                    }
                }
                let call_r = format!("self.proc_{callee}({})", call_args.join(", "));
                match assign {
                    None => {
                        let _ = writeln!(out, "{pad}{{");
                        out.push_str(&bind_lines);
                        let _ = writeln!(out, "{inner_pad}let _ = {call_r};");
                        emit_rust_forwarded_out_syncs(out, &inner_pad, args);
                        let _ = writeln!(out, "{pad}}}");
                    }
                    Some(CallAssignKind::Let { name, ty }) => {
                        let _ = writeln!(out, "{pad}let _v_{name}: {} = {{", rust_scalar_ty(*ty));
                        out.push_str(&bind_lines);
                        let _ = writeln!(out, "{inner_pad}let _tmp_{id}: {} = {call_r};", rust_scalar_ty(*ty));
                        emit_rust_forwarded_out_syncs(out, &inner_pad, args);
                        let _ = writeln!(out, "{inner_pad}_tmp_{id}");
                        let _ = writeln!(out, "{pad}}};");
                    }
                    Some(CallAssignKind::VarDecl { name, ty }) => {
                        let _ = writeln!(out, "{pad}let mut _v_{name}: {} = {{", rust_scalar_ty(*ty));
                        out.push_str(&bind_lines);
                        let _ = writeln!(out, "{inner_pad}let _tmp_{id}: {} = {call_r};", rust_scalar_ty(*ty));
                        emit_rust_forwarded_out_syncs(out, &inner_pad, args);
                        let _ = writeln!(out, "{inner_pad}_tmp_{id}");
                        let _ = writeln!(out, "{pad}}};");
                    }
                    Some(CallAssignKind::SetVar { name, .. }) => {
                        let _ = writeln!(out, "{pad}{{");
                        out.push_str(&bind_lines);
                        let _ = writeln!(out, "{inner_pad}_v_{name} = {call_r};");
                        emit_rust_forwarded_out_syncs(out, &inner_pad, args);
                        let _ = writeln!(out, "{pad}}}");
                    }
                    Some(CallAssignKind::SetOut { name, .. }) => {
                        let _ = writeln!(out, "{pad}{{");
                        out.push_str(&bind_lines);
                        let _ = writeln!(
                            out,
                            "{inner_pad}_v_{name} = {call_r};\n{inner_pad}*_out_{name} = _v_{name};"
                        );
                        emit_rust_forwarded_out_syncs(out, &inner_pad, args);
                        let _ = writeln!(out, "{pad}}}");
                    }
                    Some(CallAssignKind::ReturnScalar(rty)) => {
                        let _ = writeln!(out, "{pad}{{");
                        out.push_str(&bind_lines);
                        let _ = writeln!(
                            out,
                            "{inner_pad}let _v_result: {} = {call_r};",
                            rust_scalar_ty(*rty)
                        );
                        emit_rust_forwarded_out_syncs(out, &inner_pad, args);
                        if let Some(ens) = &proc_def.ensures {
                            let ens_r = emit_rust_expr(spec, so, ens, mode, concurrent);
                            let _ = writeln!(out, "{inner_pad}assert!({ens_r});");
                        }
                        let _ = writeln!(out, "{inner_pad}return _v_result;");
                        let _ = writeln!(out, "{pad}}}");
                    }
                }
            }
            ProcStmt::When { cond, body } => {
                let cr = emit_rust_expr(spec, so, cond, mode, concurrent);
                let _ = writeln!(out, "{pad}if {cr} {{");
                emit_rust_stmts(out, spec, so, body, proc_def, mode, concurrent, indent + 4, seq);
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::IfStmt {
                cond,
                then_body,
                else_body,
            } => {
                let cr = emit_rust_expr(spec, so, cond, mode, concurrent);
                let _ = writeln!(out, "{pad}if {cr} {{");
                emit_rust_stmts(
                    out,
                    spec,
                    so,
                    then_body,
                    proc_def,
                    mode,
                    concurrent,
                    indent + 4,
                    seq,
                );
                let _ = writeln!(out, "{pad}}} else {{");
                emit_rust_stmts(
                    out,
                    spec,
                    so,
                    else_body,
                    proc_def,
                    mode,
                    concurrent,
                    indent + 4,
                    seq,
                );
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::For {
                ivar,
                start,
                end,
                body,
                ..
            } => {
                *seq += 1;
                let id = *seq;
                let sr = emit_rust_expr(spec, so, start, mode, concurrent);
                let er = emit_rust_expr(spec, so, end, mode, concurrent);
                let _ = writeln!(out, "{pad}let _fend_{id}: u32 = {er};");
                let _ = writeln!(out, "{pad}let mut _v_{ivar}: u32 = {sr};");
                let _ = writeln!(out, "{pad}while _v_{ivar} < _fend_{id} {{");
                emit_rust_stmts(out, spec, so, body, proc_def, mode, concurrent, indent + 4, seq);
                let _ = writeln!(out, "{pad}    _v_{ivar} = _v_{ivar}.wrapping_add(1u32);");
                let _ = writeln!(out, "{pad}}}");
            }
            ProcStmt::Return(ret_opt) => match (ret_opt, proc_def.ret_ty) {
                (Some(ret_e), ProcRetTy::Scalar(rty)) => {
                    let rr = emit_rust_expr(spec, so, ret_e, mode, concurrent);
                    if let Some(ens) = &proc_def.ensures {
                        let ens_r = emit_rust_expr(spec, so, ens, mode, concurrent);
                        let _ = writeln!(
                            out,
                            "{pad}{{ let _v_result: {} = {rr}; assert!({ens_r}); return _v_result; }}",
                            rust_scalar_ty(rty)
                        );
                    } else {
                        let _ = writeln!(out, "{pad}return {rr};");
                    }
                }
                (None, ProcRetTy::Void) => {
                    if let Some(ens) = &proc_def.ensures {
                        let ens_r = emit_rust_expr(spec, so, ens, mode, concurrent);
                        let _ = writeln!(out, "{pad}{{ assert!({ens_r}); return; }}");
                    } else {
                        let _ = writeln!(out, "{pad}return;");
                    }
                }
                _ => unreachable!(),
            },
        }
    }
}

fn emit_rust_procs(
    out: &mut String,
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
    tbl: &HostTableDef,
    mode: &HostLayoutMode,
    concurrent: bool,
) {
    if so.procs.is_empty() {
        return;
    }
    let has_tbl = so.has_target_table();
    let tname = &tbl.name;
    let mut seq = 0usize;
    if has_tbl {
        let _ = writeln!(out, "impl {tname} {{");
    }
    let fn_pad = if has_tbl { "    " } else { "" };
    let body_indent = if has_tbl { 8 } else { 4 };
    for pr in &so.procs {
        let mut sig = Vec::new();
        if has_tbl {
            if pr.writes.is_empty() || concurrent {
                sig.push("&self".to_string());
            } else {
                sig.push("&mut self".to_string());
            }
        }
        for (ft, is_w) in proc_touched_foreign_tables(spec, pr) {
            if is_w {
                sig.push(format!("_fk_tbl_{}: &mut {}", ft.name, ft.name));
            } else {
                sig.push(format!("_fk_tbl_{}: &{}", ft.name, ft.name));
            }
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::Scalar(s) => sig.push(format!("_v_{}: {}", p.name, rust_scalar_ty(*s))),
                ProcParamTy::OutScalar(s) => {
                    sig.push(format!("_out_{}: &mut {}", p.name, rust_scalar_ty(*s)));
                }
                ProcParamTy::Slice { elem, .. } => {
                    sig.push(format!("_v_{}: &[{}]", p.name, rust_scalar_ty(*elem)));
                }
                ProcParamTy::MutSlice { elem, .. } => {
                    sig.push(format!("_v_{}: &mut [{}]", p.name, rust_scalar_ty(*elem)));
                }
            }
        }
        let ret_s = match pr.ret_ty {
            ProcRetTy::Void => String::new(),
            ProcRetTy::Scalar(s) => format!(" -> {}", rust_scalar_ty(s)),
        };
        let bp = " ".repeat(body_indent);
        let _ = writeln!(out, "{fn_pad}pub fn proc_{}({}){ret_s} {{", pr.name, sig.join(", "));
        if has_tbl {
            if tbl.dynamic_cap {
                let _ = writeln!(out, "{bp}let _v_table_cap: u32 = self.cap as u32;");
            } else {
                let _ = writeln!(out, "{bp}let _v_table_cap: u32 = {}u32;", tbl.cap);
            }
        }
        for p in &pr.params {
            if let ProcParamTy::OutScalar(s) = p.ty {
                let _ = writeln!(
                    out,
                    "{bp}let mut _v_{}: {} = {};",
                    p.name,
                    rust_scalar_ty(s),
                    rust_scalar_zero(s)
                );
            }
        }
        if let Some(req) = &pr.requires {
            let req_r = emit_rust_expr(spec, so, req, mode, concurrent);
            let _ = writeln!(out, "{bp}assert!({req_r});");
        }
        emit_rust_stmts(out, spec, so, &pr.body, pr, mode, concurrent, body_indent, &mut seq);
        match pr.ret_ty {
            ProcRetTy::Void => {
                if !matches!(pr.body.last(), Some(ProcStmt::Return(_))) {
                    if let Some(ens) = &pr.ensures {
                        let ens_r = emit_rust_expr(spec, so, ens, mode, concurrent);
                        let _ = writeln!(out, "{bp}assert!({ens_r});");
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
                    let _ = writeln!(out, "{bp}{}", rust_scalar_zero(rty));
                }
            }
        }
        let _ = writeln!(out, "{fn_pad}}}\n");
    }
    if has_tbl {
        out.push_str("}\n\n");
    }
}

fn emit_rust_single_owner_table(
    out: &mut String,
    spec: &HostSpecModule,
    tbl: &HostTableDef,
    mode: &HostLayoutMode,
) {
    let tname = &tbl.name;
    emit_table_row_structs(out, tbl, mode);
    let cap_expr = if tbl.dynamic_cap {
        "0".to_string()
    } else {
        tbl.cap.to_string()
    };
    let (decls, inits, resizes) = emit_payload_fields_and_inits(tbl, mode, &cap_expr);
    let _ = writeln!(out, "pub struct {tname} {{");
    if tbl.dynamic_cap {
        out.push_str("    pub cap: usize,\n");
    }
    for d in &decls {
        let _ = writeln!(out, "    {d},");
    }
    out.push_str("}\n\n");

    let _ = writeln!(out, "impl Default for {tname} {{");
    out.push_str("    fn default() -> Self { Self::new() }\n}\n\n");

    let _ = writeln!(out, "impl {tname} {{");
    if tbl.dynamic_cap {
        out.push_str("    pub fn new() -> Self {\n        Self {\n            cap: 0,\n");
        for i in &inits {
            let _ = writeln!(out, "            {i},");
        }
        out.push_str("        }\n    }\n");
        out.push_str("    pub fn with_cap(cap: usize) -> Self {\n        let mut t = Self::new();\n        t.reserve(cap);\n        t\n    }\n");
        out.push_str("    pub fn reserve(&mut self, min_cap: usize) {\n        if min_cap <= self.cap { return; }\n");
        for r in &resizes {
            let _ = writeln!(out, "        self.{r};");
        }
        out.push_str("        self.cap = min_cap;\n    }\n");
    } else {
        let _ = writeln!(out, "    pub const CAP: usize = {};", tbl.cap);
        out.push_str("    pub fn new() -> Self {\n        Self {\n");
        for i in &inits {
            let _ = writeln!(out, "            {i},");
        }
        out.push_str("        }\n    }\n");
        out.push_str("    pub fn clear(&mut self) { *self = Self::new(); }\n");
    }
    for f in &tbl.fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let rty = rust_scalar_ty(s);
            let acc = rust_field_access(mode, "self", &f.name, "slot", false);
            let fk_guard = if let Some(ft_nm) = &f.fk_target {
                let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                format!("debug_assert!((val as usize) < {ft_cap}); ")
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "    pub fn inspect_{}(&self, slot: usize) -> {rty} {{ {acc} }}",
                f.name
            );
            let _ = writeln!(
                out,
                "    pub fn get_{}(&self, slot: usize) -> {rty} {{ {acc} }}",
                f.name
            );
            let _ = writeln!(
                out,
                "    pub fn set_{}(&mut self, slot: usize, val: {rty}) {{ {fk_guard}{acc} = val; }}",
                f.name
            );
        }
    }
    emit_col_slice_accessors(out, tbl, mode, false);
    out.push_str("}\n\n");
}

fn emit_rust_concurrent_protocol(
    out: &mut String,
    spec: &HostSpecModule,
    tbl: &HostTableDef,
    proto: &HostProtocolDef,
    mode: &HostLayoutMode,
) {
    let prefix = &spec.name;
    let tname = &tbl.name;
    let cap = tbl.cap;

    out.push_str("use std::cell::UnsafeCell;\nuse std::ffi::c_void;\nuse std::sync::atomic::{AtomicU32, Ordering};\n\n");
    let _ = writeln!(out, "pub const CLAIMING_BIT: u32 = 0x{CLAIMING_BIT:08x}u32;\n");

    out.push_str("#[repr(u32)]\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
    let _ = writeln!(out, "pub enum {prefix}_slot_state_t {{");
    for (idx, st) in proto.states.iter().enumerate() {
        let _ = writeln!(out, "    {} = {idx}u32,", st.to_uppercase());
    }
    out.push_str("}\n\n");

    out.push_str("#[repr(u32)]\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
    out.push_str("pub enum ermn_step_status_t {\n    ERMN_STEP_FAIL = 0,\n    ERMN_STEP_OK = 1,\n    ERMN_STEP_STALE_RECLAIMED = 2,\n}\n\n");

    emit_table_row_structs(out, tbl, mode);
    let (decls, inits, _) = emit_payload_fields_and_inits(tbl, mode, &cap.to_string());
    let _ = writeln!(out, "pub struct {tname}_Payload {{");
    for d in &decls {
        let _ = writeln!(out, "    {d},");
    }
    out.push_str("}\n\n");

    let _ = writeln!(out, "pub struct {tname} {{");
    out.push_str("    _priv_state: Vec<AtomicU32>,\n");
    out.push_str("    _priv_active_epoch: AtomicU32,\n");
    out.push_str("    _priv_slot_epoch: Vec<AtomicU32>,\n");
    let _ = writeln!(out, "    _payload: UnsafeCell<{tname}_Payload>,");
    out.push_str("}\n\n");
    let _ = writeln!(out, "unsafe impl Sync for {tname} {{}}\n");

    let init_st = proto.init_state as u32;
    let _ = writeln!(out, "impl Default for {tname} {{");
    out.push_str("    fn default() -> Self { Self::new() }\n}\n\n");
    let _ = writeln!(out, "impl {tname} {{");
    let _ = writeln!(out, "    pub const CAP: usize = {cap};");
    out.push_str("    pub fn new() -> Self {\n");
    let _ = writeln!(
        out,
        "        let _priv_state = (0..{cap}).map(|_| AtomicU32::new({init_st}u32)).collect();"
    );
    let _ = writeln!(
        out,
        "        let _priv_slot_epoch = (0..{cap}).map(|_| AtomicU32::new(0u32)).collect();"
    );
    let _ = writeln!(out, "        Self {{\n            _priv_state,\n            _priv_active_epoch: AtomicU32::new(0u32),\n            _priv_slot_epoch,\n            _payload: UnsafeCell::new({tname}_Payload {{");
    for i in &inits {
        let _ = writeln!(out, "                {i},");
    }
    out.push_str("            }),\n        }\n    }\n");

    for f in &tbl.fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let rty = rust_scalar_ty(s);
            let acc = rust_field_access(mode, "self", &f.name, "slot", true);
            let _ = writeln!(
                out,
                "    pub fn inspect_{}(&self, slot: usize) -> {rty} {{ unsafe {{ {acc} }} }}",
                f.name
            );
        }
    }

    if let Some((bump_name, _ctx)) = &proto.epoch_bump {
        let _ = writeln!(
            out,
            "    pub fn {prefix}_{bump_name}(&self) -> u32 {{ self._priv_active_epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1) }}"
        );
    }

    for step in &proto.steps {
        let from_v = step.from_state as u32;
        let to_v = step.to_state as u32;
        match &step.kind {
            HostTransitionKind::Lease {
                pin_buf,
                pin_len,
                c_abi,
            } => {
                let bf = tbl.find_field(pin_buf).unwrap();
                let elem_r = match bf.ty {
                    HostFieldTy::Array { elem, .. } => rust_scalar_ty(elem),
                    _ => unreachable!(),
                };
                let buf_acc = rust_field_access(mode, "self", pin_buf, "slot", true);
                let len_acc = rust_field_access(mode, "self", pin_len, "slot", true);
                let _ = writeln!(
                    out,
                    "    pub fn {prefix}_{}(&self, slot: usize, ffi_cb: unsafe extern \"C\" fn(*mut {elem_r}, u32, u32, *mut c_void), user_ctx: *mut c_void) -> bool {{",
                    step.name
                );
                let _ = writeln!(out, "        if slot >= {cap} {{ return false; }}");
                let _ = writeln!(
                    out,
                    "        if self._priv_state[slot].compare_exchange({from_v}u32, {to_v}u32, Ordering::AcqRel, Ordering::Relaxed).is_err() {{ return false; }}"
                );
                let _ = writeln!(
                    out,
                    "        unsafe {{ let raw_ptr = (&mut {buf_acc})[..].as_mut_ptr(); let len_val = {len_acc} as u32; ffi_cb(raw_ptr, len_val, slot as u32, user_ctx); }}"
                );
                let _ = writeln!(out, "        let _ = \"{c_abi}\";\n        true\n    }}");
            }
            HostTransitionKind::Step => {
                if step.require_epoch_match {
                    let _ = writeln!(
                        out,
                        "    pub fn {prefix}_{}(&self, slot: usize) -> ermn_step_status_t {{",
                        step.name
                    );
                    let _ = writeln!(
                        out,
                        "        if slot >= {cap} {{ return ermn_step_status_t::ERMN_STEP_FAIL; }}"
                    );
                    let _ = writeln!(
                        out,
                        "        if self._priv_state[slot].compare_exchange({from_v}u32, {to_v}u32, Ordering::AcqRel, Ordering::Relaxed).is_err() {{ return ermn_step_status_t::ERMN_STEP_FAIL; }}"
                    );
                    out.push_str("        let active_ep = self._priv_active_epoch.load(Ordering::Acquire);\n");
                    out.push_str("        let slot_ep = self._priv_slot_epoch[slot].load(Ordering::Acquire);\n");
                    out.push_str("        if slot_ep != active_ep {\n");
                    if let Some(st_stale) = step.stale_to {
                        let _ = writeln!(
                            out,
                            "            self._priv_state[slot].store({}u32, Ordering::Release);",
                            st_stale as u32
                        );
                        out.push_str("            return ermn_step_status_t::ERMN_STEP_STALE_RECLAIMED;\n");
                    } else {
                        let _ = writeln!(
                            out,
                            "            self._priv_state[slot].store({from_v}u32, Ordering::Release);"
                        );
                        out.push_str("            return ermn_step_status_t::ERMN_STEP_FAIL;\n");
                    }
                    out.push_str("        }\n        ermn_step_status_t::ERMN_STEP_OK\n    }\n");
                } else {
                    let _ = writeln!(
                        out,
                        "    pub fn {prefix}_{}(&self, slot: usize) -> bool {{",
                        step.name
                    );
                    let _ = writeln!(out, "        if slot >= {cap} {{ return false; }}");
                    if step.capture_epoch {
                        let _ = writeln!(
                            out,
                            "        if self._priv_state[slot].compare_exchange({from_v}u32, {to_v}u32 | CLAIMING_BIT, Ordering::AcqRel, Ordering::Relaxed).is_err() {{ return false; }}"
                        );
                        out.push_str("        let cap_ep = self._priv_active_epoch.load(Ordering::Acquire);\n");
                        out.push_str("        self._priv_slot_epoch[slot].store(cap_ep, Ordering::Relaxed);\n");
                        let _ = writeln!(
                            out,
                            "        self._priv_state[slot].store({to_v}u32, Ordering::Release);"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "        if self._priv_state[slot].compare_exchange({from_v}u32, {to_v}u32, Ordering::AcqRel, Ordering::Relaxed).is_err() {{ return false; }}"
                        );
                    }
                    out.push_str("        true\n    }\n");
                }
            }
        }
    }
    out.push_str("}\n\n");
}

pub fn emit_host_rust_module(
    spec: &HostSpecModule,
    sched: &HostScheduleDef,
) -> Result<String, String> {
    if spec.protocol.is_none() && spec.single_owner.is_none() {
        return Err(format!(
            "host_spec `{}` defines neither `protocol` nor `single_owner`",
            spec.name
        ));
    }

    let mut out = String::with_capacity(16384);
    let _ = writeln!(
        out,
        "// Auto-generated by erminea emit-host-rust | spec={} | schedule={} (mode={})",
        spec.name,
        sched.name,
        sched.mode.label()
    );
    out.push_str("#![allow(dead_code, unused_variables, unused_mut, unused_parens, non_camel_case_types, non_snake_case, non_upper_case_globals)]\n");
    if spec.protocol.is_none() {
        out.push_str("#![forbid(unsafe_code)]\n");
    }
    out.push('\n');

    emit_rust_domains(&mut out, spec);
    emit_rust_consts(&mut out, spec);
    emit_rust_foreign_tables(&mut out, spec);

    if spec.single_owner.as_ref().is_some_and(|so| !so.procs.is_empty()) {
        emit_rust_proc_helpers(&mut out);
    }

    let mode_for = |tname: &str| -> &HostLayoutMode {
        if sched.table_name == tname {
            &sched.mode
        } else {
            &HostLayoutMode::Soa
        }
    };

    if let Some(proto) = &spec.protocol {
        let proto_tbl = spec.find_table(&proto.target_table).ok_or_else(|| {
            format!(
                "protocol target table `{}` not found in host_spec `{}`",
                proto.target_table, spec.name
            )
        })?;
        emit_rust_concurrent_protocol(&mut out, spec, proto_tbl, proto, mode_for(&proto_tbl.name));
    }

    if let Some(so) = &spec.single_owner {
        if so.has_target_table() {
            let so_tbl = spec.find_table(&so.target_table).ok_or_else(|| {
                format!(
                    "single_owner target table `{}` not found in host_spec `{}`",
                    so.target_table, spec.name
                )
            })?;
            let shares_proto_tbl = spec
                .protocol
                .as_ref()
                .is_some_and(|p| p.target_table == so.target_table);
            let so_mode = mode_for(&so_tbl.name);
            if !shares_proto_tbl {
                emit_rust_single_owner_table(&mut out, spec, so_tbl, so_mode);
            }
            emit_rust_procs(&mut out, spec, so, so_tbl, so_mode, shares_proto_tbl);
        } else {
            emit_rust_procs(&mut out, spec, so, &spec.table, &HostLayoutMode::Aos, false);
        }
    }

    Ok(out)
}
