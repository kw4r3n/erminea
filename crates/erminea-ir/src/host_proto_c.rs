//! Zero-overhead C11 single-header emitter (`<stdatomic.h>` + `alignas(64)` + `restrict` views & procs)
//! for `HostSpecModule` + `HostScheduleDef` (`aos` <-> `soa` <-> `(groups ...)` physical layout switching).

use crate::host_c_common::find_group_for_field;
use crate::host_proc_c::{
    emit_foreign_tables_c11, emit_host_consts_c11, emit_host_domains_c11, emit_host_procs_c11,
    proc_touched_foreign_tables,
};
use erminea_spec::host_proc::{ProcParamTy, ProcRetTy};
use erminea_spec::host_proto::{
    HostFieldDef, HostFieldTy, HostLayoutMode, HostProtocolDef, HostScheduleDef,
    HostSingleOwnerDef, HostSpecModule, HostTableDef, HostTransitionKind,
};
use std::fmt::Write as _;

fn field_access_expr(mode: &HostLayoutMode, field: &str, idx_expr: &str) -> String {
    match mode {
        HostLayoutMode::Aos => format!("t->_priv_rows[{idx_expr}]._f_{field}"),
        HostLayoutMode::Soa => format!("t->_priv_col_{field}[{idx_expr}]"),
        HostLayoutMode::Groups(gs) => {
            let g = find_group_for_field(gs, field);
            if g.fields.len() == 1 {
                format!("t->_priv_col_{field}[{idx_expr}]")
            } else {
                format!("t->_priv_grp_{}[{idx_expr}]._f_{field}", g.name)
            }
        }
    }
}

fn c_view_field_decl(f: &HostFieldDef, writable: bool) -> String {
    let qual = if writable { "" } else { "const " };
    match f.ty {
        HostFieldTy::Scalar(s) => format!("    {qual}{} * restrict {};\n", s.c_type(), f.name),
        HostFieldTy::Array { elem, .. } => {
            format!("    {qual}{} * restrict {};\n", elem.c_type(), f.name)
        }
    }
}

fn c_view_bind_stmt(mode: &HostLayoutMode, f: &HostFieldDef, idx_expr: &str) -> String {
    let acc = field_access_expr(mode, &f.name, idx_expr);
    match f.ty {
        HostFieldTy::Scalar(_) => format!("    out_view->{} = &({acc});\n", f.name),
        HostFieldTy::Array { .. } => format!("    out_view->{} = &({acc}[0]);\n", f.name),
    }
}

fn max_fields_align<'a>(fields: impl IntoIterator<Item = &'a HostFieldDef>) -> usize {
    fields
        .into_iter()
        .filter_map(|f| f.align)
        .max()
        .unwrap_or(64)
        .max(64)
}

fn emit_packed_struct_for_fields(out: &mut String, struct_name: &str, fields: &[&HostFieldDef]) {
    out.push_str("typedef struct {\n");
    for f in fields {
        if let HostFieldTy::Array { elem, len } = f.ty {
            if let Some(a) = f.align {
                let _ = writeln!(out, "    alignas({a}) {} _f_{}[{len}];", elem.c_type(), f.name);
            } else {
                let _ = writeln!(out, "    {} _f_{}[{len}];", elem.c_type(), f.name);
            }
        }
    }
    let mut scalar_fields: Vec<&HostFieldDef> = fields
        .iter()
        .copied()
        .filter(|f| matches!(f.ty, HostFieldTy::Scalar(_)))
        .collect();
    scalar_fields.sort_by_key(|a| std::cmp::Reverse(a.ty.align_bytes()));
    for f in scalar_fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let _ = writeln!(out, "    {} _f_{};", s.c_type(), f.name);
        }
    }
    let _ = writeln!(out, "}} {struct_name};\n");
}

fn emit_aos_or_group_row_structs(out: &mut String, tbl: &HostTableDef, mode: &HostLayoutMode) {
    let tname = &tbl.name;
    match mode {
        HostLayoutMode::Aos => {
            let all_refs: Vec<&HostFieldDef> = tbl.fields.iter().collect();
            emit_packed_struct_for_fields(out, &format!("{tname}_AosRow"), &all_refs);
        }
        HostLayoutMode::Groups(gs) => {
            for g in gs {
                if g.fields.len() >= 2 {
                    let grefs: Vec<&HostFieldDef> = g
                        .fields
                        .iter()
                        .map(|fnm| tbl.find_field(fnm).unwrap())
                        .collect();
                    emit_packed_struct_for_fields(
                        out,
                        &format!("{tname}_Grp_{}", g.name),
                        &grefs,
                    );
                }
            }
        }
        HostLayoutMode::Soa => {}
    }
}

fn has_flat_col_ptr(mode: &HostLayoutMode, field_name: &str) -> bool {
    match mode {
        HostLayoutMode::Soa => true,
        HostLayoutMode::Groups(gs) => gs
            .iter()
            .any(|g| g.fields.len() == 1 && g.fields[0] == field_name),
        HostLayoutMode::Aos => false,
    }
}

fn emit_col_ptr_accessors(out: &mut String, tbl: &HostTableDef, mode: &HostLayoutMode) {
    let tname = &tbl.name;
    let mut emitted = false;
    for f in &tbl.fields {
        if has_flat_col_ptr(mode, &f.name) {
            match f.ty {
                HostFieldTy::Scalar(s) => {
                    let cty = s.c_type();
                    let _ = writeln!(
                        out,
                        "static inline const {cty} *{tname}_col_ptr_{}(const {tname} *t) {{ return t->_priv_col_{}; }}",
                        f.name, f.name
                    );
                    let _ = writeln!(
                        out,
                        "static inline {cty} *{tname}_col_mut_ptr_{}({tname} *t) {{ return t->_priv_col_{}; }}",
                        f.name, f.name
                    );
                    emitted = true;
                }
                HostFieldTy::Array { elem, len } => {
                    let cty = elem.c_type();
                    let _ = writeln!(
                        out,
                        "static inline const {cty} (*{tname}_col_ptr_{}(const {tname} *t))[{len}] {{ return (const {cty} (*)[{len}])t->_priv_col_{}; }}",
                        f.name, f.name
                    );
                    let _ = writeln!(
                        out,
                        "static inline {cty} (*{tname}_col_mut_ptr_{}({tname} *t))[{len}] {{ return t->_priv_col_{}; }}",
                        f.name, f.name
                    );
                    emitted = true;
                }
            }
        }
    }
    if emitted {
        out.push('\n');
    }
}

fn unemitted_bridge_tables<'a>(
    spec: &'a HostSpecModule,
    emitted_tables: &[&str],
) -> Vec<&'a HostTableDef> {
    if spec.kernel_bridges.is_empty() {
        return Vec::new();
    }
    let all_tables: Vec<&HostTableDef> = std::iter::once(&spec.table)
        .chain(spec.extra_tables.iter())
        .filter(|t| !t.is_empty())
        .collect();
    let mut out = Vec::new();
    let mut seen: Vec<&str> = emitted_tables.to_vec();
    for kb in &spec.kernel_bridges {
        if let Some(tbl) = all_tables
            .iter()
            .copied()
            .find(|tbl| kb.cols.iter().all(|c| tbl.find_field(c).is_some()))
        {
            if !seen.contains(&tbl.name.as_str()) {
                seen.push(tbl.name.as_str());
                out.push(tbl);
            }
        }
    }
    out
}

fn emit_unemitted_bridge_tables_c11(
    out: &mut String,
    spec: &HostSpecModule,
    sched: &HostScheduleDef,
    emitted_tables: &[&str],
) {
    let empty_so = HostSingleOwnerDef {
        target_table: String::new(),
        passes: Vec::new(),
        procs: Vec::new(),
    };
    for tbl in unemitted_bridge_tables(spec, emitted_tables) {
        let mode = if sched.table_name == tbl.name {
            &sched.mode
        } else {
            &HostLayoutMode::Soa
        };
        emit_single_owner_table_and_passes(out, spec, tbl, &empty_so, mode, &tbl.name, false);
    }
}

fn emit_kernel_bridges_c11(
    out: &mut String,
    spec: &HostSpecModule,
    sched: &HostScheduleDef,
) {
    if spec.kernel_bridges.is_empty() {
        return;
    }
    let prefix = &spec.name;
    let all_tables: Vec<&HostTableDef> = std::iter::once(&spec.table)
        .chain(spec.extra_tables.iter())
        .filter(|t| !t.is_empty())
        .collect();
    let mode_for = |tname: &str| -> &HostLayoutMode {
        if sched.table_name == tname {
            &sched.mode
        } else {
            &HostLayoutMode::Soa
        }
    };

    for kb in &spec.kernel_bridges {
        let header = &kb.header;
        let kname = &kb.kernel_name;
        let owning_tbl = all_tables
            .iter()
            .copied()
            .find(|tbl| kb.cols.iter().all(|c| tbl.find_field(c).is_some()));

        let _ = writeln!(out, "#if defined(__has_include)");
        let _ = writeln!(out, "#if __has_include(\"{header}\")");
        let _ = writeln!(out, "#include \"{header}\"");
        if let Some(tbl) = owning_tbl {
            let tname = &tbl.name;
            let tmode = mode_for(tname);
            let all_flat = !kb.cols.is_empty()
                && kb.cols.iter().all(|c| {
                    matches!(tbl.find_field(c).map(|f| &f.ty), Some(HostFieldTy::Scalar(_)))
                        && has_flat_col_ptr(tmode, c)
                });
            if all_flat {
                let _ = writeln!(
                    out,
                    "static inline int {prefix}_bridge_{kname}(ErmineaRuntime *rt, {tname} *t, uint32_t capacity, uint32_t num_tiles, bool vram_resident, ErmineaBackendPolicy policy, float *out_steps, ErmineaDispatchStats *stats) {{"
                );
                if tbl.dynamic_cap {
                    out.push_str("    if (!t || capacity > t->cap) return -1;\n");
                } else {
                    let _ = writeln!(out, "    if (!t || capacity > {}u) return -1;", tbl.cap);
                }
                let ptrs: Vec<String> = kb
                    .cols
                    .iter()
                    .map(|c| format!("(void *){tname}_col_mut_ptr_{c}(t)"))
                    .collect();
                let _ = writeln!(
                    out,
                    "    void *ptrs[{}] = {{ {} }};",
                    kb.cols.len(),
                    ptrs.join(", ")
                );
                out.push_str(
                    "    return erminea_rt_dispatch_tiles(rt, ptrs, (size_t)capacity, num_tiles, vram_resident, policy, out_steps, stats);\n",
                );
                out.push_str("}\n");
            } else {
                let _ = writeln!(
                    out,
                    "static inline int {prefix}_bridge_{kname}(ErmineaRuntime *rt, void **col_ptrs, uint32_t capacity, uint32_t num_tiles, bool vram_resident, ErmineaBackendPolicy policy, float *out_steps, ErmineaDispatchStats *stats) {{"
                );
                if !tbl.dynamic_cap {
                    let _ = writeln!(out, "    if (!col_ptrs || capacity > {}u) return -1;", tbl.cap);
                } else {
                    out.push_str("    if (!col_ptrs) return -1;\n");
                }
                out.push_str(
                    "    return erminea_rt_dispatch_tiles(rt, col_ptrs, (size_t)capacity, num_tiles, vram_resident, policy, out_steps, stats);\n",
                );
                out.push_str("}\n");
            }
        } else {
            let _ = writeln!(
                out,
                "static inline int {prefix}_bridge_{kname}(ErmineaRuntime *rt, void **col_ptrs, uint32_t capacity, uint32_t num_tiles, bool vram_resident, ErmineaBackendPolicy policy, float *out_steps, ErmineaDispatchStats *stats) {{"
            );
            out.push_str(
                "    return erminea_rt_dispatch_tiles(rt, col_ptrs, (size_t)capacity, num_tiles, vram_resident, policy, out_steps, stats);\n",
            );
            out.push_str("}\n");
        }
        out.push_str("#endif\n#endif\n\n");
    }
}

pub fn emit_host_protocol_c11_header(spec: &HostSpecModule, sched: &HostScheduleDef) -> String {
    match (&spec.protocol, &spec.single_owner) {
        (Some(proto), Some(so)) => emit_coexisting_c11_header(spec, proto, so, sched),
        (None, Some(so)) => emit_single_owner_c11_header(spec, so, sched),
        (Some(proto), None) => emit_concurrent_protocol_c11_header(spec, proto, sched),
        (None, None) => String::new(),
    }
}

fn emit_single_owner_table_and_passes(
    out: &mut String,
    spec: &HostSpecModule,
    tbl: &HostTableDef,
    so: &HostSingleOwnerDef,
    mode: &HostLayoutMode,
    fn_prefix: &str,
    freestanding_wasm: bool,
) {
    let prefix = &spec.name;
    let tname = &tbl.name;
    let tname_up = tname.to_uppercase();

    emit_aos_or_group_row_structs(out, tbl, mode);

    if tbl.dynamic_cap && !freestanding_wasm {
        out.push_str("typedef struct {\n");
        out.push_str("    void *_priv_arena;\n");
        out.push_str("    uint32_t cap;\n");
        match mode {
            HostLayoutMode::Aos => {
                let _ = writeln!(out, "    {tname}_AosRow *_priv_rows;");
            }
            HostLayoutMode::Soa => {
                for f in &tbl.fields {
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let _ = writeln!(out, "    {} *_priv_col_{};", s.c_type(), f.name);
                        }
                        HostFieldTy::Array { elem, len } => {
                            let _ = writeln!(
                                out,
                                "    {} (*_priv_col_{})[{len}];",
                                elem.c_type(),
                                f.name
                            );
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
                                let _ = writeln!(out, "    {} *_priv_col_{};", s.c_type(), f.name);
                            }
                            HostFieldTy::Array { elem, len } => {
                                let _ = writeln!(
                                    out,
                                    "    {} (*_priv_col_{})[{len}];",
                                    elem.c_type(),
                                    f.name
                                );
                            }
                        }
                    } else {
                        let _ = writeln!(
                            out,
                            "    {tname}_Grp_{} *_priv_grp_{};",
                            g.name, g.name
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "}} {tname};\n");

        let _ = writeln!(out, "static inline void {fn_prefix}_init({tname} *t) {{");
        out.push_str("    memset(t, 0, sizeof(*t));\n}\n\n");

        let _ = writeln!(out, "static inline void {fn_prefix}_free({tname} *t) {{");
        out.push_str("    if (!t) return;\n    free(t->_priv_arena);\n    memset(t, 0, sizeof(*t));\n}\n\n");

        let _ = writeln!(
            out,
            "static inline bool {fn_prefix}_reserve({tname} *t, uint32_t min_cap) {{"
        );
        let max_align: usize = tbl
            .fields
            .iter()
            .filter_map(|f| f.align)
            .max()
            .unwrap_or(64)
            .max(64);
        let max_am = max_align - 1;
        out.push_str("    if (!t || min_cap == 0u) return false;\n");
        out.push_str("    if (min_cap <= t->cap && t->_priv_arena != NULL) return true;\n");
        match mode {
            HostLayoutMode::Aos => {
                let _ = writeln!(
                    out,
                    "    if ((size_t)min_cap > (SIZE_MAX - {max_am}u) / sizeof({tname}_AosRow)) return false;"
                );
                let _ = writeln!(
                    out,
                    "    size_t raw_bytes = (size_t)min_cap * sizeof({tname}_AosRow);"
                );
                let _ = writeln!(
                    out,
                    "    size_t total_bytes = (raw_bytes + {max_am}u) & ~(size_t){max_am}u;"
                );
                let _ = writeln!(
                    out,
                    "    void *mem = aligned_alloc({max_align}u, total_bytes ? total_bytes : {max_align}u);"
                );
                out.push_str("    if (!mem) return false;\n");
                out.push_str("    memset(mem, 0, total_bytes);\n");
                let _ = writeln!(
                    out,
                    "    if (t->_priv_rows && t->cap > 0u) memcpy(mem, t->_priv_rows, (size_t)t->cap * sizeof({tname}_AosRow));"
                );
                out.push_str("    free(t->_priv_arena);\n");
                out.push_str("    t->_priv_arena = mem;\n");
                let _ = writeln!(out, "    t->_priv_rows = ({tname}_AosRow *)mem;");
                out.push_str("    t->cap = min_cap;\n    return true;\n}\n\n");
            }
            HostLayoutMode::Soa => {
                out.push_str("    size_t total_bytes = 0u;\n");
                for f in &tbl.fields {
                    let fa = f.align.unwrap_or(64).max(64);
                    let fam = fa - 1;
                    let elem_sz = match f.ty {
                        HostFieldTy::Scalar(s) => format!("sizeof({})", s.c_type()),
                        HostFieldTy::Array { elem, len } => {
                            format!("(sizeof({}) * {len}u)", elem.c_type())
                        }
                    };
                    let _ = writeln!(
                        out,
                        "    if (total_bytes > SIZE_MAX - {fam}u) return false; total_bytes = (total_bytes + {fam}u) & ~(size_t){fam}u;"
                    );
                    let _ = writeln!(out, "    size_t off_{} = total_bytes;", f.name);
                    let _ = writeln!(
                        out,
                        "    if ((size_t)min_cap > (SIZE_MAX - {max_am}u) / {elem_sz}) return false;"
                    );
                    let _ = writeln!(
                        out,
                        "    {{ size_t _cb = (((size_t)min_cap * {elem_sz}) + {max_am}u) & ~(size_t){max_am}u; if (_cb > SIZE_MAX - total_bytes) return false; total_bytes += _cb; }}"
                    );
                }
                let _ = writeln!(
                    out,
                    "    void *mem = aligned_alloc({max_align}u, total_bytes ? total_bytes : {max_align}u);"
                );
                out.push_str("    if (!mem) return false;\n");
                out.push_str("    memset(mem, 0, total_bytes);\n");
                out.push_str("    uint8_t *base = (uint8_t *)mem;\n");
                for f in &tbl.fields {
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let _ = writeln!(
                                out,
                                "    {} *next_{} = ({} *)(base + off_{});",
                                s.c_type(),
                                f.name,
                                s.c_type(),
                                f.name
                            );
                            let _ = writeln!(
                                out,
                                "    if (t->_priv_col_{} && t->cap > 0u) memcpy(next_{}, t->_priv_col_{}, (size_t)t->cap * sizeof({}));",
                                f.name,
                                f.name,
                                f.name,
                                s.c_type()
                            );
                        }
                        HostFieldTy::Array { elem, len } => {
                            let _ = writeln!(
                                out,
                                "    {} (*next_{})[{len}] = ({} (*)[{len}])(base + off_{});",
                                elem.c_type(),
                                f.name,
                                elem.c_type(),
                                f.name
                            );
                            let _ = writeln!(
                                out,
                                "    if (t->_priv_col_{} && t->cap > 0u) memcpy(next_{}, t->_priv_col_{}, (size_t)t->cap * sizeof({}) * {len}u);",
                                f.name,
                                f.name,
                                f.name,
                                elem.c_type()
                            );
                        }
                    }
                }
                out.push_str("    free(t->_priv_arena);\n");
                out.push_str("    t->_priv_arena = mem;\n");
                for f in &tbl.fields {
                    let _ = writeln!(out, "    t->_priv_col_{} = next_{};", f.name, f.name);
                }
                out.push_str("    t->cap = min_cap;\n    return true;\n}\n\n");
            }
            HostLayoutMode::Groups(gs) => {
                out.push_str("    size_t total_bytes = 0u;\n");
                for g in gs {
                    if g.fields.len() == 1 {
                        let f = tbl.find_field(&g.fields[0]).unwrap();
                        let elem_sz = match f.ty {
                            HostFieldTy::Scalar(s) => format!("sizeof({})", s.c_type()),
                            HostFieldTy::Array { elem, len } => {
                                format!("(sizeof({}) * {len}u)", elem.c_type())
                            }
                        };
                        let fa = f.align.unwrap_or(64).max(64);
                        let fam = fa - 1;
                        let _ = writeln!(
                            out,
                            "    if (total_bytes > SIZE_MAX - {fam}u) return false; total_bytes = (total_bytes + {fam}u) & ~(size_t){fam}u;"
                        );
                        let _ = writeln!(out, "    size_t off_c_{} = total_bytes;", f.name);
                        let _ = writeln!(
                            out,
                            "    if ((size_t)min_cap > (SIZE_MAX - {max_am}u) / {elem_sz}) return false;"
                        );
                        let _ = writeln!(
                            out,
                            "    {{ size_t _cb = (((size_t)min_cap * {elem_sz}) + {max_am}u) & ~(size_t){max_am}u; if (_cb > SIZE_MAX - total_bytes) return false; total_bytes += _cb; }}"
                        );
                    } else {
                        let gty = format!("{tname}_Grp_{}", g.name);
                        let _ = writeln!(out, "    size_t off_g_{} = total_bytes;", g.name);
                        let _ = writeln!(
                            out,
                            "    if ((size_t)min_cap > (SIZE_MAX - {max_am}u) / sizeof({gty})) return false;"
                        );
                        let _ = writeln!(
                            out,
                            "    {{ size_t _cb = (((size_t)min_cap * sizeof({gty})) + {max_am}u) & ~(size_t){max_am}u; if (_cb > SIZE_MAX - total_bytes) return false; total_bytes += _cb; }}"
                        );
                    }
                }
                let _ = writeln!(
                    out,
                    "    void *mem = aligned_alloc({max_align}u, total_bytes ? total_bytes : {max_align}u);"
                );
                out.push_str("    if (!mem) return false;\n");
                out.push_str("    memset(mem, 0, total_bytes);\n");
                out.push_str("    uint8_t *base = (uint8_t *)mem;\n");
                for g in gs {
                    if g.fields.len() == 1 {
                        let f = tbl.find_field(&g.fields[0]).unwrap();
                        match f.ty {
                            HostFieldTy::Scalar(s) => {
                                let _ = writeln!(
                                    out,
                                    "    {} *next_c_{} = ({} *)(base + off_c_{});",
                                    s.c_type(),
                                    f.name,
                                    s.c_type(),
                                    f.name
                                );
                                let _ = writeln!(
                                    out,
                                    "    if (t->_priv_col_{} && t->cap > 0u) memcpy(next_c_{}, t->_priv_col_{}, (size_t)t->cap * sizeof({}));",
                                    f.name,
                                    f.name,
                                    f.name,
                                    s.c_type()
                                );
                            }
                            HostFieldTy::Array { elem, len } => {
                                let _ = writeln!(
                                    out,
                                    "    {} (*next_c_{})[{len}] = ({} (*)[{len}])(base + off_c_{});",
                                    elem.c_type(),
                                    f.name,
                                    elem.c_type(),
                                    f.name
                                );
                                let _ = writeln!(
                                    out,
                                    "    if (t->_priv_col_{} && t->cap > 0u) memcpy(next_c_{}, t->_priv_col_{}, (size_t)t->cap * sizeof({}) * {len}u);",
                                    f.name,
                                    f.name,
                                    f.name,
                                    elem.c_type()
                                );
                            }
                        }
                    } else {
                        let gty = format!("{tname}_Grp_{}", g.name);
                        let _ = writeln!(
                            out,
                            "    {gty} *next_g_{} = ({gty} *)(base + off_g_{});",
                            g.name, g.name
                        );
                        let _ = writeln!(
                            out,
                            "    if (t->_priv_grp_{} && t->cap > 0u) memcpy(next_g_{}, t->_priv_grp_{}, (size_t)t->cap * sizeof({gty}));",
                            g.name, g.name, g.name
                        );
                    }
                }
                out.push_str("    free(t->_priv_arena);\n");
                out.push_str("    t->_priv_arena = mem;\n");
                for g in gs {
                    if g.fields.len() == 1 {
                        let fnm = &g.fields[0];
                        let _ = writeln!(out, "    t->_priv_col_{fnm} = next_c_{fnm};");
                    } else {
                        let _ = writeln!(out, "    t->_priv_grp_{} = next_g_{};", g.name, g.name);
                    }
                }
                out.push_str("    t->cap = min_cap;\n    return true;\n}\n\n");
            }
        }
    } else {
        let cap = tbl.cap;
        let _ = writeln!(out, "#define {tname_up}_CAP ({cap}u)\n");
        out.push_str("typedef struct {\n");
        match mode {
            HostLayoutMode::Aos => {
                let row_align = max_fields_align(&tbl.fields);
                let _ = writeln!(out, "    alignas({row_align}) {tname}_AosRow _priv_rows[{cap}];");
            }
            HostLayoutMode::Soa => {
                for f in &tbl.fields {
                    let a = f.align.unwrap_or(64);
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let _ = writeln!(
                                out,
                                "    alignas({a}) {} _priv_col_{}[{cap}];",
                                s.c_type(),
                                f.name
                            );
                        }
                        HostFieldTy::Array { elem, len } => {
                            let _ = writeln!(
                                out,
                                "    alignas({a}) {} _priv_col_{}[{cap}][{len}];",
                                elem.c_type(),
                                f.name
                            );
                        }
                    }
                }
            }
            HostLayoutMode::Groups(gs) => {
                for g in gs {
                    if g.fields.len() == 1 {
                        let f = tbl.find_field(&g.fields[0]).unwrap();
                        let a = f.align.unwrap_or(64);
                        match f.ty {
                            HostFieldTy::Scalar(s) => {
                                let _ = writeln!(
                                    out,
                                    "    alignas({a}) {} _priv_col_{}[{cap}];",
                                    s.c_type(),
                                    f.name
                                );
                            }
                            HostFieldTy::Array { elem, len } => {
                                let _ = writeln!(
                                    out,
                                    "    alignas({a}) {} _priv_col_{}[{cap}][{len}];",
                                    elem.c_type(),
                                    f.name
                                );
                            }
                        }
                    } else {
                        let grp_align = max_fields_align(
                            g.fields.iter().filter_map(|fnm| tbl.find_field(fnm)),
                        );
                        let _ = writeln!(
                            out,
                            "    alignas({grp_align}) {tname}_Grp_{} _priv_grp_{}[{cap}];",
                            g.name, g.name
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "}} {tname};\n");

        let _ = writeln!(out, "static inline void {fn_prefix}_init({tname} *t) {{");
        out.push_str("    memset(t, 0, sizeof(*t));\n}\n\n");
        let _ = writeln!(out, "static inline void {fn_prefix}_clear({tname} *t) {{");
        out.push_str("    memset(t, 0, sizeof(*t));\n}\n\n");
    }

    emit_single_owner_accessors_and_passes(out, spec, tbl, so, mode, prefix, true);
}

fn emit_single_owner_accessors_and_passes(
    out: &mut String,
    spec: &HostSpecModule,
    tbl: &HostTableDef,
    so: &HostSingleOwnerDef,
    mode: &HostLayoutMode,
    prefix: &str,
    emit_col_ptrs: bool,
) {
    let tname = &tbl.name;
    /* Direct inline scalar get/set helpers on `<TableName>` */
    for f in &tbl.fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let acc = field_access_expr(mode, &f.name, "idx");
            let mut guard = String::new();
            if let Some(ft_nm) = &f.fk_target {
                let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                let _ = write!(guard, "assert(val < {ft_cap}u); ");
            }
            if let Some(dom) = &f.domain {
                match dom {
                    erminea_spec::ColDomain::Enum { variants, .. } => {
                        let _ = write!(guard, "assert((uint64_t)val < {}ull); ", variants.len());
                    }
                    erminea_spec::ColDomain::Bitflags { all_mask, .. } => {
                        let _ = write!(guard, "assert(((uint64_t)val & ~{all_mask}ull) == 0ull); ");
                    }
                }
            }
            let _ = writeln!(
                out,
                "static inline {} {tname}_get_{}(const {tname} *t, uint32_t idx) {{ return {acc}; }}",
                s.c_type(),
                f.name
            );
            let _ = writeln!(
                out,
                "static inline void {tname}_set_{}({tname} *t, uint32_t idx, {} val) {{ {guard}{acc} = val; }}\n",
                f.name,
                s.c_type()
            );
        }
    }

    if emit_col_ptrs {
        emit_col_ptr_accessors(out, tbl, mode);
    }

    /* Pass-scoped `restrict` views with layout-polymorphic inline getters/setters */
    for pass in &so.passes {
        let view_ty = format!("{prefix}_{}_view_t", pass.name);
        out.push_str("typedef struct {\n");
        match mode {
            HostLayoutMode::Aos => {
                if pass.writes.is_empty() {
                    let _ = writeln!(out, "    const {tname}_AosRow * restrict _rows;");
                } else {
                    let _ = writeln!(out, "    {tname}_AosRow * restrict _rows;");
                }
            }
            HostLayoutMode::Soa => {
                for w in &pass.writes {
                    let f = tbl.find_field(w).unwrap();
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let _ = writeln!(out, "    {} * restrict _col_{};", s.c_type(), f.name);
                        }
                        HostFieldTy::Array { elem, len } => {
                            let _ = writeln!(
                                out,
                                "    {} (* restrict _col_{})[{len}];",
                                elem.c_type(),
                                f.name
                            );
                        }
                    }
                }
                for r in &pass.reads {
                    let f = tbl.find_field(r).unwrap();
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let _ = writeln!(
                                out,
                                "    const {} * restrict _col_{};",
                                s.c_type(),
                                f.name
                            );
                        }
                        HostFieldTy::Array { elem, len } => {
                            let _ = writeln!(
                                out,
                                "    const {} (* restrict _col_{})[{len}];",
                                elem.c_type(),
                                f.name
                            );
                        }
                    }
                }
            }
            HostLayoutMode::Groups(gs) => {
                for g in gs {
                    let any_w = g.fields.iter().any(|f| pass.writes.contains(f));
                    let any_r = g.fields.iter().any(|f| pass.reads.contains(f));
                    if !any_w && !any_r {
                        continue;
                    }
                    let qual = if any_w { "" } else { "const " };
                    if g.fields.len() == 1 {
                        let f = tbl.find_field(&g.fields[0]).unwrap();
                        match f.ty {
                            HostFieldTy::Scalar(s) => {
                                let _ = writeln!(
                                    out,
                                    "    {qual}{} * restrict _col_{};",
                                    s.c_type(),
                                    f.name
                                );
                            }
                            HostFieldTy::Array { elem, len } => {
                                let _ = writeln!(
                                    out,
                                    "    {qual}{} (* restrict _col_{})[{len}];",
                                    elem.c_type(),
                                    f.name
                                );
                            }
                        }
                    } else {
                        let _ = writeln!(
                            out,
                            "    {qual}{tname}_Grp_{} * restrict _grp_{};",
                            g.name, g.name
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "}} {view_ty};\n");

        let tbl_param_qual = if pass.writes.is_empty() { "const " } else { "" };
        let _ = writeln!(
            out,
            "static inline {view_ty} {prefix}_begin_{}({tbl_param_qual}{tname} *t) {{",
            pass.name
        );
        let _ = writeln!(out, "    {view_ty} v;");
        match mode {
            HostLayoutMode::Aos => {
                out.push_str("    v._rows = t->_priv_rows;\n");
            }
            HostLayoutMode::Soa => {
                for f in pass.writes.iter().chain(pass.reads.iter()) {
                    let _ = writeln!(out, "    v._col_{f} = t->_priv_col_{f};");
                }
            }
            HostLayoutMode::Groups(gs) => {
                for g in gs {
                    let any_touch = g
                        .fields
                        .iter()
                        .any(|f| pass.writes.contains(f) || pass.reads.contains(f));
                    if !any_touch {
                        continue;
                    }
                    if g.fields.len() == 1 {
                        let fnm = &g.fields[0];
                        let _ = writeln!(out, "    v._col_{fnm} = t->_priv_col_{fnm};");
                    } else {
                        let _ = writeln!(out, "    v._grp_{} = t->_priv_grp_{};", g.name, g.name);
                    }
                }
            }
        }
        out.push_str("    return v;\n}\n\n");

        for fname in pass.writes.iter().chain(pass.reads.iter()) {
            let f = tbl.find_field(fname).unwrap();
            if let HostFieldTy::Scalar(s) = f.ty {
                let expr = match mode {
                    HostLayoutMode::Aos => format!("v->_rows[idx]._f_{fname}"),
                    HostLayoutMode::Soa => format!("v->_col_{fname}[idx]"),
                    HostLayoutMode::Groups(gs) => {
                        let g = find_group_for_field(gs, fname);
                        if g.fields.len() == 1 {
                            format!("v->_col_{fname}[idx]")
                        } else {
                            format!("v->_grp_{}[idx]._f_{fname}", g.name)
                        }
                    }
                };
                let _ = writeln!(
                    out,
                    "static inline {} {prefix}_{}_get_{fname}(const {view_ty} *v, uint32_t idx) {{ return {expr}; }}",
                    s.c_type(),
                    pass.name
                );
            }
        }
        for fname in &pass.writes {
            let f = tbl.find_field(fname).unwrap();
            if let HostFieldTy::Scalar(s) = f.ty {
                let expr = match mode {
                    HostLayoutMode::Aos => format!("v->_rows[idx]._f_{fname}"),
                    HostLayoutMode::Soa => format!("v->_col_{fname}[idx]"),
                    HostLayoutMode::Groups(gs) => {
                        let g = find_group_for_field(gs, fname);
                        if g.fields.len() == 1 {
                            format!("v->_col_{fname}[idx]")
                        } else {
                            format!("v->_grp_{}[idx]._f_{fname}", g.name)
                        }
                    }
                };
                let fk_guard = if let Some(ft_nm) = &f.fk_target {
                    let ft_cap = spec.find_foreign_table(ft_nm).unwrap().cap;
                    format!("assert(val < {ft_cap}u); ")
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "static inline void {prefix}_{}_set_{fname}(const {view_ty} *v, uint32_t idx, {} val) {{ {fk_guard}{expr} = val; }}",
                    pass.name,
                    s.c_type()
                );
            }
        }
        out.push('\n');
    }
}

fn emit_single_owner_c11_header(
    spec: &HostSpecModule,
    so: &HostSingleOwnerDef,
    sched: &HostScheduleDef,
) -> String {
    let mut out = String::with_capacity(16384);
    let prefix = &spec.name;
    let prefix_up = prefix.to_uppercase();
    let guard = format!("ERMINEA_HOST_{prefix_up}_GENERATED_H");

    if !so.has_target_table() {
        let _ = writeln!(
            out,
            "/* Auto-generated by erminea emit-host-c (stateless single_owner) | spec={} | schedule={} */",
            spec.name,
            sched.name,
        );
        let _ = writeln!(out, "#ifndef {guard}");
        let _ = writeln!(out, "#define {guard}\n");
        out.push_str("#include <assert.h>\n#include <stdalign.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n");
        if unemitted_bridge_tables(spec, &[]).iter().any(|t| t.dynamic_cap) {
            out.push_str("#include <stdlib.h>\n");
        }
        out.push_str("#include <string.h>\n\n");
        let _ = writeln!(out, "#define {prefix_up}_STATELESS 1");
        let _ = writeln!(out, "#define {prefix_up}_SCHEDULE_NAME \"{}\"\n", sched.name);

        emit_host_domains_c11(spec, &mut out);
        emit_host_consts_c11(&mut out, spec);
        emit_foreign_tables_c11(&mut out, spec);
        emit_unemitted_bridge_tables_c11(&mut out, spec, sched, &[]);
        emit_host_procs_c11(&mut out, spec, so, sched);
        emit_kernel_bridges_c11(&mut out, spec, sched);
        let _ = writeln!(out, "#endif /* {guard} */");
        return out;
    }

    let tbl = spec.find_table(&so.target_table).unwrap_or(&spec.table);
    let mode = if sched.table_name == so.target_table {
        &sched.mode
    } else {
        &HostLayoutMode::Soa
    };
    let is_soa = if *mode == HostLayoutMode::Soa { 1 } else { 0 };

    let _ = writeln!(
        out,
        "/* Auto-generated by erminea emit-host-c (single_owner) | spec={} | schedule={} (mode={}) */",
        spec.name,
        sched.name,
        mode.label()
    );
    let _ = writeln!(out, "#ifndef {guard}");
    let _ = writeln!(out, "#define {guard}\n");
    out.push_str("#include <assert.h>\n#include <stdalign.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n\n");

    let _ = writeln!(out, "#define {prefix_up}_LAYOUT_MODE \"{}\"", mode.label());
    let _ = writeln!(out, "#define {prefix_up}_SCHEDULE_NAME \"{}\"", sched.name);
    let _ = writeln!(out, "#define {prefix_up}_IS_SOA {is_soa}\n");

    emit_host_domains_c11(spec, &mut out);
    emit_host_consts_c11(&mut out, spec);
    emit_foreign_tables_c11(&mut out, spec);
    emit_single_owner_table_and_passes(&mut out, spec, tbl, so, mode, prefix, false);
    emit_unemitted_bridge_tables_c11(&mut out, spec, sched, &[tbl.name.as_str()]);
    emit_host_procs_c11(&mut out, spec, so, sched);
    emit_kernel_bridges_c11(&mut out, spec, sched);

    let _ = writeln!(out, "#endif /* {guard} */");
    out
}

fn emit_coexisting_c11_header(
    spec: &HostSpecModule,
    proto: &HostProtocolDef,
    so: &HostSingleOwnerDef,
    sched: &HostScheduleDef,
) -> String {
    let mut out = String::with_capacity(24576);
    let prefix = &spec.name;
    let prefix_up = prefix.to_uppercase();
    let proto_tbl = spec.find_table(&proto.target_table).unwrap_or(&spec.table);
    let proto_mode = if sched.table_name == proto_tbl.name {
        &sched.mode
    } else {
        &HostLayoutMode::Soa
    };
    let guard = format!("ERMINEA_HOST_{prefix_up}_GENERATED_H");

    let _ = writeln!(
        out,
        "/* Auto-generated by erminea emit-host-c (protocol + single_owner) | spec={} | schedule={} (mode={}) */",
        spec.name,
        sched.name,
        sched.mode.label()
    );
    let _ = writeln!(out, "#ifndef {guard}");
    let _ = writeln!(out, "#define {guard}\n");
    out.push_str("#include <assert.h>\n#include <stdalign.h>\n#include <stdatomic.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n\n");

    let _ = writeln!(
        out,
        "#define {prefix_up}_LAYOUT_MODE \"{}\"",
        sched.mode.label()
    );
    let _ = writeln!(out, "#define {prefix_up}_SCHEDULE_NAME \"{}\"", sched.name);
    let _ = writeln!(
        out,
        "#define {}_CAP ({}u)\n",
        proto_tbl.name.to_uppercase(),
        proto_tbl.cap
    );

    emit_host_domains_c11(spec, &mut out);
    emit_host_consts_c11(&mut out, spec);
    emit_foreign_tables_c11(&mut out, spec);
    emit_concurrent_protocol_body(&mut out, spec, proto_tbl, proto, proto_mode);

    let mut emitted_tbls = vec![proto_tbl.name.as_str()];
    if so.has_target_table() {
        let so_tbl = spec.find_table(&so.target_table).unwrap_or(&spec.table);
        let so_mode = if sched.table_name == so_tbl.name {
            &sched.mode
        } else {
            &HostLayoutMode::Soa
        };
        if proto_tbl.name == so_tbl.name {
            emit_single_owner_accessors_and_passes(&mut out, spec, so_tbl, so, proto_mode, prefix, false);
        } else {
            emit_single_owner_table_and_passes(&mut out, spec, so_tbl, so, so_mode, &so_tbl.name, false);
            emitted_tbls.push(so_tbl.name.as_str());
        }
    }
    emit_unemitted_bridge_tables_c11(&mut out, spec, sched, &emitted_tbls);
    emit_host_procs_c11(&mut out, spec, so, sched);
    emit_kernel_bridges_c11(&mut out, spec, sched);

    let _ = writeln!(out, "#endif /* {guard} */");
    out
}

fn emit_concurrent_protocol_c11_header(
    spec: &HostSpecModule,
    proto: &HostProtocolDef,
    sched: &HostScheduleDef,
) -> String {
    let mut out = String::with_capacity(16384);
    let prefix = &spec.name;
    let prefix_up = prefix.to_uppercase();
    let tbl = spec.find_table(&proto.target_table).unwrap_or(&spec.table);
    let mode = if sched.table_name == tbl.name {
        &sched.mode
    } else {
        &HostLayoutMode::Soa
    };
    let cap = tbl.cap;
    let guard = format!("ERMINEA_HOST_{prefix_up}_GENERATED_H");

    let _ = writeln!(
        out,
        "/* Auto-generated by erminea emit-host-c | spec={} | schedule={} (mode={}) */",
        spec.name,
        sched.name,
        mode.label()
    );
    let _ = writeln!(out, "#ifndef {guard}");
    let _ = writeln!(out, "#define {guard}\n");
    out.push_str("#include <assert.h>\n#include <stdalign.h>\n#include <stdatomic.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n");
    if unemitted_bridge_tables(spec, &[tbl.name.as_str()]).iter().any(|t| t.dynamic_cap) {
        out.push_str("#include <stdlib.h>\n");
    }
    out.push_str("#include <string.h>\n\n");

    let _ = writeln!(out, "#define {prefix_up}_LAYOUT_MODE \"{}\"", mode.label());
    let _ = writeln!(out, "#define {prefix_up}_SCHEDULE_NAME \"{}\"", sched.name);
    let _ = writeln!(out, "#define {}_CAP ({cap}u)\n", tbl.name.to_uppercase());

    emit_host_domains_c11(spec, &mut out);
    emit_host_consts_c11(&mut out, spec);
    emit_foreign_tables_c11(&mut out, spec);
    emit_concurrent_protocol_body(&mut out, spec, tbl, proto, mode);
    emit_unemitted_bridge_tables_c11(&mut out, spec, sched, &[tbl.name.as_str()]);
    emit_kernel_bridges_c11(&mut out, spec, sched);

    let _ = writeln!(out, "#endif /* {guard} */");
    out
}

fn emit_concurrent_protocol_body(
    out: &mut String,
    spec: &HostSpecModule,
    tbl: &HostTableDef,
    proto: &HostProtocolDef,
    mode: &HostLayoutMode,
) {
    let prefix = &spec.name;
    let prefix_up = prefix.to_uppercase();
    let tname = &tbl.name;
    let cap = tbl.cap;

    let _ = writeln!(
        out,
        "#define {prefix_up}_STATE_CLAIMING_BIT 0x80000000u"
    );
    let _ = writeln!(out, "typedef enum {{");
    for (idx, st) in proto.states.iter().enumerate() {
        let _ = writeln!(
            out,
            "    {prefix_up}_STATE_{} = {idx}u,",
            st.to_uppercase()
        );
    }
    let _ = writeln!(out, "}} {prefix}_slot_state_t;\n");

    out.push_str("#ifndef ERMINEA_STEP_STATUS_T_DEFINED\n");
    out.push_str("#define ERMINEA_STEP_STATUS_T_DEFINED\n");
    let _ = writeln!(out, "typedef enum {{");
    out.push_str("    ERMN_STEP_FAIL = 0,\n");
    out.push_str("    ERMN_STEP_OK = 1,\n");
    out.push_str("    ERMN_STEP_STALE_RECLAIMED = 2,\n");
    out.push_str("} ermn_step_status_t;\n");
    out.push_str("#endif\n\n");

    emit_aos_or_group_row_structs(out, tbl, mode);

    out.push_str("typedef struct {\n");
    let _ = writeln!(out, "    alignas(64) _Atomic uint32_t _priv_state[{cap}];");
    out.push_str("    alignas(64) _Atomic uint32_t _priv_active_epoch;\n");
    let _ = writeln!(out, "    alignas(64) _Atomic uint32_t _priv_slot_epoch[{cap}];");
    match mode {
        HostLayoutMode::Aos => {
            let row_align = max_fields_align(&tbl.fields);
            let _ = writeln!(out, "    alignas({row_align}) {tname}_AosRow _priv_rows[{cap}];");
        }
        HostLayoutMode::Soa => {
            for f in &tbl.fields {
                if let HostFieldTy::Scalar(s) = f.ty {
                    let a = f.align.unwrap_or(64);
                    let _ = writeln!(
                        out,
                        "    alignas({a}) {} _priv_col_{}[{cap}];",
                        s.c_type(),
                        f.name
                    );
                }
            }
            for f in &tbl.fields {
                if let HostFieldTy::Array { elem, len } = f.ty {
                    let a = f.align.unwrap_or(64);
                    let _ = writeln!(
                        out,
                        "    alignas({a}) {} _priv_col_{}[{cap}][{len}];",
                        elem.c_type(),
                        f.name
                    );
                }
            }
        }
        HostLayoutMode::Groups(gs) => {
            for g in gs {
                if g.fields.len() == 1 {
                    let f = tbl.find_field(&g.fields[0]).unwrap();
                    let a = f.align.unwrap_or(64);
                    match f.ty {
                        HostFieldTy::Scalar(s) => {
                            let _ = writeln!(
                                out,
                                "    alignas({a}) {} _priv_col_{}[{cap}];",
                                s.c_type(),
                                f.name
                            );
                        }
                        HostFieldTy::Array { elem, len } => {
                            let _ = writeln!(
                                out,
                                "    alignas({a}) {} _priv_col_{}[{cap}][{len}];",
                                elem.c_type(),
                                f.name
                            );
                        }
                    }
                } else {
                    let grp_align = max_fields_align(
                        g.fields.iter().filter_map(|fnm| tbl.find_field(fnm)),
                    );
                    let _ = writeln!(
                        out,
                        "    alignas({grp_align}) {tname}_Grp_{} _priv_grp_{}[{cap}];",
                        g.name, g.name
                    );
                }
            }
        }
    }
    let _ = writeln!(out, "}} {tname};\n");

    let init_enum = format!(
        "{prefix_up}_STATE_{}",
        proto.states[proto.init_state].to_uppercase()
    );
    let _ = writeln!(out, "static inline void {prefix}_init({tname} *t) {{");
    out.push_str("    memset(t, 0, sizeof(*t));\n");
    out.push_str("    atomic_init(&t->_priv_active_epoch, 0u);\n");
    let _ = writeln!(out, "    for (size_t i = 0; i < {cap}u; ++i) {{");
    let _ = writeln!(out, "        atomic_init(&t->_priv_state[i], {init_enum});");
    out.push_str("        atomic_init(&t->_priv_slot_epoch[i], 0u);\n");
    out.push_str("    }\n}\n\n");

    for f in &tbl.fields {
        if let HostFieldTy::Scalar(s) = f.ty {
            let acc = field_access_expr(mode, &f.name, "slot");
            let _ = writeln!(
                out,
                "static inline {} {tname}_inspect_{}(const {tname} *t, uint32_t slot) {{",
                s.c_type(),
                f.name
            );
            let _ = writeln!(out, "    return {acc};");
            out.push_str("}\n\n");
        }
    }
    emit_col_ptr_accessors(out, tbl, mode);

    if let Some((bump_name, _ctx)) = &proto.epoch_bump {
        let _ = writeln!(
            out,
            "static inline uint32_t {prefix}_{bump_name}({tname} *t) {{"
        );
        out.push_str(
            "    return atomic_fetch_add_explicit(&t->_priv_active_epoch, 1u, memory_order_acq_rel) + 1u;\n}\n\n",
        );
    }

    let mut emitted_lease_typedefs = std::collections::HashSet::new();
    for step in &proto.steps {
        let has_view = !step.reads.is_empty() || !step.writes.is_empty();
        let view_ty = format!("{prefix}_{}_view_t", step.name);
        if has_view {
            out.push_str("typedef struct {\n");
            for w in &step.writes {
                let f = tbl.find_field(w).unwrap();
                out.push_str(&c_view_field_decl(f, true));
            }
            for r in &step.reads {
                if !step.writes.contains(r) {
                    let f = tbl.find_field(r).unwrap();
                    out.push_str(&c_view_field_decl(f, false));
                }
            }
            let _ = writeln!(out, "}} {view_ty};\n");
        }

        let from_enum = format!(
            "{prefix_up}_STATE_{}",
            proto.states[step.from_state].to_uppercase()
        );
        let to_enum = format!(
            "{prefix_up}_STATE_{}",
            proto.states[step.to_state].to_uppercase()
        );

        match &step.kind {
            HostTransitionKind::Lease {
                pin_buf,
                pin_len,
                c_abi,
            } => {
                let bf = tbl.find_field(pin_buf).unwrap();
                let elem_c = match bf.ty {
                    HostFieldTy::Array { elem, .. } => elem.c_type(),
                    _ => unreachable!(),
                };
                let cb_ty = format!("{c_abi}_fn");
                if emitted_lease_typedefs.insert(cb_ty.clone()) {
                    let _ = writeln!(
                        out,
                        "typedef void (*{cb_ty})({elem_c} *pinned_raw_ptr, uint32_t pinned_len, uint32_t slot_id, void *user_ctx);\n"
                    );
                }
                let byte_cap = match bf.ty {
                    HostFieldTy::Array { len, .. } => len,
                    _ => 0,
                };
                let _ = writeln!(
                    out,
                    "static inline bool {prefix}_{}({tname} *t, uint32_t slot, {cb_ty} ffi_cb, void *user_ctx) {{",
                    step.name
                );
                let _ = writeln!(out, "    if (slot >= {cap}u) return false;");
                let _ = writeln!(out, "    uint32_t expected = {from_enum};");
                let _ = writeln!(
                    out,
                    "    if (!atomic_compare_exchange_strong_explicit(&t->_priv_state[slot], &expected, ({to_enum} | {prefix_up}_STATE_CLAIMING_BIT), memory_order_acq_rel, memory_order_relaxed)) {{"
                );
                out.push_str("        return false;\n    }\n");
                if step.require_epoch_match {
                    out.push_str("    uint32_t active_ep = atomic_load_explicit(&t->_priv_active_epoch, memory_order_acquire);\n");
                    out.push_str("    uint32_t slot_ep = atomic_load_explicit(&t->_priv_slot_epoch[slot], memory_order_acquire);\n");
                    out.push_str("    if (slot_ep != active_ep) {\n");
                    let revert = if let Some(st_stale) = step.stale_to {
                        format!("{prefix_up}_STATE_{}", proto.states[st_stale].to_uppercase())
                    } else {
                        from_enum.clone()
                    };
                    let _ = writeln!(
                        out,
                        "        atomic_store_explicit(&t->_priv_state[slot], {revert}, memory_order_release);"
                    );
                    out.push_str("        return false;\n    }\n");
                }
                let buf_acc = field_access_expr(mode, pin_buf, "slot");
                let len_acc = field_access_expr(mode, pin_len, "slot");
                let _ = writeln!(out, "    {elem_c} *raw_ptr = &({buf_acc}[0]);");
                let _ = writeln!(out, "    uint32_t len_val = {len_acc};");
                let _ = writeln!(
                    out,
                    "    if (len_val > {byte_cap}u) {{ atomic_store_explicit(&t->_priv_state[slot], {from_enum}, memory_order_release); return false; }}"
                );
                if step.capture_epoch {
                    out.push_str("    uint32_t cap_ep = atomic_load_explicit(&t->_priv_active_epoch, memory_order_acquire);\n");
                    out.push_str("    atomic_store_explicit(&t->_priv_slot_epoch[slot], cap_ep, memory_order_relaxed);\n");
                }
                let _ = writeln!(
                    out,
                    "    atomic_store_explicit(&t->_priv_state[slot], {to_enum}, memory_order_release);"
                );
                out.push_str("    ffi_cb(raw_ptr, len_val, slot, user_ctx);\n");
                out.push_str("    return true;\n}\n\n");
            }
            HostTransitionKind::Step => {
                let view_param = if has_view {
                    format!(", {view_ty} *out_view")
                } else {
                    String::new()
                };
                if step.require_epoch_match {
                    let _ = writeln!(
                        out,
                        "static inline ermn_step_status_t {prefix}_{}({tname} *t, uint32_t slot{view_param}) {{",
                        step.name
                    );
                    let _ = writeln!(out, "    if (slot >= {cap}u) return ERMN_STEP_FAIL;");
                    let _ = writeln!(out, "    uint32_t expected = {from_enum};");
                    let _ = writeln!(
                        out,
                        "    if (!atomic_compare_exchange_strong_explicit(&t->_priv_state[slot], &expected, ({to_enum} | {prefix_up}_STATE_CLAIMING_BIT), memory_order_acq_rel, memory_order_relaxed)) {{"
                    );
                    out.push_str("        return ERMN_STEP_FAIL;\n    }\n");
                    out.push_str("    uint32_t active_ep = atomic_load_explicit(&t->_priv_active_epoch, memory_order_acquire);\n");
                    out.push_str("    uint32_t slot_ep = atomic_load_explicit(&t->_priv_slot_epoch[slot], memory_order_acquire);\n");
                    out.push_str("    if (slot_ep != active_ep) {\n");
                    if let Some(st_stale) = step.stale_to {
                        let stale_enum = format!(
                            "{prefix_up}_STATE_{}",
                            proto.states[st_stale].to_uppercase()
                        );
                        let _ = writeln!(
                            out,
                            "        atomic_store_explicit(&t->_priv_state[slot], {stale_enum}, memory_order_release);"
                        );
                        out.push_str("        return ERMN_STEP_STALE_RECLAIMED;\n");
                    } else {
                        let _ = writeln!(
                            out,
                            "        atomic_store_explicit(&t->_priv_state[slot], {from_enum}, memory_order_release);"
                        );
                        out.push_str("        return ERMN_STEP_FAIL;\n");
                    }
                    out.push_str("    }\n");
                    if step.capture_epoch {
                        out.push_str("    atomic_store_explicit(&t->_priv_slot_epoch[slot], active_ep, memory_order_relaxed);\n");
                    }
                    if has_view {
                        for w in &step.writes {
                            out.push_str(&c_view_bind_stmt(mode, tbl.find_field(w).unwrap(), "slot"));
                        }
                        for r in &step.reads {
                            if !step.writes.contains(r) {
                                out.push_str(&c_view_bind_stmt(
                                    mode,
                                    tbl.find_field(r).unwrap(),
                                    "slot",
                                ));
                            }
                        }
                    }
                    let _ = writeln!(
                        out,
                        "    atomic_store_explicit(&t->_priv_state[slot], {to_enum}, memory_order_release);"
                    );
                    out.push_str("    return ERMN_STEP_OK;\n}\n\n");
                } else {
                    let _ = writeln!(
                        out,
                        "static inline bool {prefix}_{}({tname} *t, uint32_t slot{view_param}) {{",
                        step.name
                    );
                    let _ = writeln!(out, "    if (slot >= {cap}u) return false;");
                    let _ = writeln!(out, "    uint32_t expected = {from_enum};");
                    if step.capture_epoch {
                        let _ = writeln!(
                            out,
                            "    if (!atomic_compare_exchange_strong_explicit(&t->_priv_state[slot], &expected, ({to_enum} | {prefix_up}_STATE_CLAIMING_BIT), memory_order_acq_rel, memory_order_relaxed)) {{"
                        );
                        out.push_str("        return false;\n    }\n");
                        out.push_str("    uint32_t cap_ep = atomic_load_explicit(&t->_priv_active_epoch, memory_order_acquire);\n");
                        out.push_str("    atomic_store_explicit(&t->_priv_slot_epoch[slot], cap_ep, memory_order_relaxed);\n");
                        if has_view {
                            for w in &step.writes {
                                out.push_str(&c_view_bind_stmt(
                                    mode,
                                    tbl.find_field(w).unwrap(),
                                    "slot",
                                ));
                            }
                            for r in &step.reads {
                                if !step.writes.contains(r) {
                                    out.push_str(&c_view_bind_stmt(
                                        mode,
                                        tbl.find_field(r).unwrap(),
                                        "slot",
                                    ));
                                }
                            }
                        }
                        let _ = writeln!(
                            out,
                            "    atomic_store_explicit(&t->_priv_state[slot], {to_enum}, memory_order_release);"
                        );
                        out.push_str("    return true;\n}\n\n");
                    } else {
                        let _ = writeln!(
                            out,
                            "    if (!atomic_compare_exchange_strong_explicit(&t->_priv_state[slot], &expected, {to_enum}, memory_order_acq_rel, memory_order_relaxed)) {{"
                        );
                        out.push_str("        return false;\n    }\n");
                        if has_view {
                            for w in &step.writes {
                                out.push_str(&c_view_bind_stmt(
                                    mode,
                                    tbl.find_field(w).unwrap(),
                                    "slot",
                                ));
                            }
                            for r in &step.reads {
                                if !step.writes.contains(r) {
                                    out.push_str(&c_view_bind_stmt(
                                        mode,
                                        tbl.find_field(r).unwrap(),
                                        "slot",
                                    ));
                                }
                            }
                        }
                        out.push_str("    return true;\n}\n\n");
                    }
                }
            }
        }
    }
}

/// Emits freestanding single-threaded C11 source targeting `wasm32-unknown-unknown` for
/// `single_owner` host specs along with all exported linear-memory ABI function names.
pub fn emit_host_wasm_c_source(
    spec: &HostSpecModule,
    sched: &HostScheduleDef,
) -> Result<(String, Vec<String>), String> {
    if spec.protocol.is_some() && spec.single_owner.is_none() {
        return Err(format!(
            "host_spec `{}` uses concurrent `(protocol ...)`, which is not supported in freestanding single-threaded wasm emitter",
            spec.name
        ));
    }
    let so = spec.single_owner.as_ref().ok_or_else(|| {
        format!(
            "host_spec `{}` has no `(single_owner ...)` section for wasm emission",
            spec.name
        )
    })?;
    let has_tbl = so.has_target_table();
    let tbl_opt = if has_tbl {
        let tbl = spec.find_table(&so.target_table).ok_or_else(|| {
            format!(
                "single_owner target table `{}` not found in host_spec `{}`",
                so.target_table, spec.name
            )
        })?;
        if tbl.dynamic_cap {
            return Err(format!(
                "table `{}` uses `(cap dynamic)`, which requires a host allocator; use fixed `(cap N)` for freestanding wasm",
                tbl.name
            ));
        }
        Some(tbl)
    } else {
        None
    };
    let mode = if has_tbl && sched.table_name == so.target_table {
        &sched.mode
    } else {
        &HostLayoutMode::Soa
    };
    let prefix = &spec.name;
    let mut out = String::with_capacity(16384);
    let _ = writeln!(
        out,
        "/* Auto-generated freestanding wasm32 C11 | spec={} | schedule={} (mode={}) */",
        spec.name,
        sched.name,
        mode.label()
    );
    if spec.protocol.is_some() {
        out.push_str("/* Note: concurrent (protocol ...) omitted in single-threaded wasm output */\n");
    }
    out.push_str(
        r#"#ifdef __wasm__
typedef __UINT8_TYPE__  uint8_t;
typedef __INT8_TYPE__   int8_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT16_TYPE__  int16_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT32_TYPE__  int32_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __INT64_TYPE__  int64_t;
typedef __SIZE_TYPE__   size_t;
typedef _Bool           bool;
#define true  1
#define false 0
#define NULL  ((void *)0)
#define INT32_MIN (-2147483647 - 1)
#define alignas _Alignas
#define assert(cond) ((void)0)
#define ERMINEA_WASM_EXPORT(name) __attribute__((export_name(name)))
extern unsigned char __heap_base;
__attribute__((no_builtin)) static inline void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}
__attribute__((no_builtin)) static inline void *memset(void *dst, int val, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    for (size_t i = 0; i < n; ++i) d[i] = (unsigned char)val;
    return dst;
}
__attribute__((no_builtin)) static inline int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}
#else
#include <assert.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define ERMINEA_WASM_EXPORT(name)
#endif

"#,
    );

    emit_host_domains_c11(spec, &mut out);
    emit_host_consts_c11(&mut out, spec);
    emit_foreign_tables_c11(&mut out, spec);
    if let Some(tbl) = tbl_opt {
        emit_single_owner_table_and_passes(&mut out, spec, tbl, so, mode, prefix, true);
    }
    emit_host_procs_c11(&mut out, spec, so, sched);

    let mut exported = Vec::new();
    let fn_hb = format!("{prefix}_wasm_heap_base");
    out.push_str("#ifdef __wasm__\n");
    let _ = writeln!(
        out,
        "ERMINEA_WASM_EXPORT(\"{fn_hb}\")\nuint32_t {fn_hb}(void) {{ return ((uint32_t)(__UINTPTR_TYPE__)&__heap_base + 63u) & ~63u; }}\n"
    );
    out.push_str("#endif\n");
    exported.push(fn_hb);
    if let Some(tbl) = tbl_opt {
        let tname = &tbl.name;
        let fn_bytes = format!("{prefix}_wasm_table_bytes");
        let fn_init = format!("{prefix}_wasm_init");
        let _ = writeln!(
            out,
            "ERMINEA_WASM_EXPORT(\"{fn_bytes}\")\nuint32_t {fn_bytes}(void) {{ return (uint32_t)sizeof({tname}); }}\n"
        );
        exported.push(fn_bytes);
        let _ = writeln!(
            out,
            "ERMINEA_WASM_EXPORT(\"{fn_init}\")\nvoid {fn_init}(void *mem) {{ {prefix}_init(({tname} *)mem); }}\n"
        );
        exported.push(fn_init);
    }
    for ft in &spec.foreign_tables {
        let ftn = &ft.name;
        let fn_fb = format!("{ftn}_wasm_table_bytes");
        let fn_fi = format!("{ftn}_wasm_init");
        let _ = writeln!(
            out,
            "ERMINEA_WASM_EXPORT(\"{fn_fb}\")\nuint32_t {fn_fb}(void) {{ return (uint32_t)sizeof({ftn}); }}\n"
        );
        exported.push(fn_fb);
        let _ = writeln!(
            out,
            "ERMINEA_WASM_EXPORT(\"{fn_fi}\")\nvoid {fn_fi}(void *mem) {{ memset(mem, 0, sizeof({ftn})); }}\n"
        );
        exported.push(fn_fi);
    }

    for pr in &so.procs {
        let req_exp_name = format!("{prefix}_wasm_req_{}", pr.name);
        let mut req_sig_params = Vec::new();
        let mut req_call_args = Vec::new();
        if let Some(tbl) = tbl_opt {
            let tname = &tbl.name;
            req_sig_params.push("const void *tbl".to_string());
            req_call_args.push(format!("(const {tname} *)tbl"));
        }
        for (ft, _) in proc_touched_foreign_tables(spec, pr) {
            req_sig_params.push(format!("const void *_fk_mem_{}", ft.name));
            req_call_args.push(format!("(const {} *)_fk_mem_{}", ft.name, ft.name));
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::Scalar(s) => {
                    req_sig_params.push(format!("{} _p_{}", s.c_type(), p.name));
                    req_call_args.push(format!("_p_{}", p.name));
                }
                ProcParamTy::OutScalar(_) => {}
                ProcParamTy::Slice { elem, .. } | ProcParamTy::MutSlice { elem, .. } => {
                    req_sig_params.push(format!("const {} *_p_{}", elem.c_type(), p.name));
                    req_call_args.push(format!("_p_{}", p.name));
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
            "ERMINEA_WASM_EXPORT(\"{req_exp_name}\")\nbool {req_exp_name}({req_sig_str}) {{ return {prefix}_req_{}({}); }}\n",
            pr.name,
            req_call_args.join(", ")
        );
        exported.push(req_exp_name);

        let exp_name = format!("{prefix}_wasm_proc_{}", pr.name);
        let mut sig_params = Vec::new();
        let mut call_args = Vec::new();
        if let Some(tbl) = tbl_opt {
            let tname = &tbl.name;
            sig_params.push("void *tbl".to_string());
            call_args.push(format!(
                "({}{tname} *)tbl",
                if pr.writes.is_empty() { "const " } else { "" }
            ));
        }
        for (ft, is_w) in proc_touched_foreign_tables(spec, pr) {
            sig_params.push(format!("void *_fk_mem_{}", ft.name));
            call_args.push(format!(
                "({}{} *)_fk_mem_{}",
                if is_w { "" } else { "const " },
                ft.name,
                ft.name
            ));
        }
        for p in &pr.params {
            match &p.ty {
                ProcParamTy::Scalar(s) => {
                    sig_params.push(format!("{} _p_{}", s.c_type(), p.name));
                    call_args.push(format!("_p_{}", p.name));
                }
                ProcParamTy::OutScalar(s) => {
                    sig_params.push(format!("{} *_p_{}", s.c_type(), p.name));
                    call_args.push(format!("_p_{}", p.name));
                }
                ProcParamTy::Slice { elem, .. } => {
                    sig_params.push(format!("const {} *_p_{}", elem.c_type(), p.name));
                    call_args.push(format!("_p_{}", p.name));
                }
                ProcParamTy::MutSlice { elem, .. } => {
                    sig_params.push(format!("{} *_p_{}", elem.c_type(), p.name));
                    call_args.push(format!("_p_{}", p.name));
                }
            }
        }
        let ret_c = match pr.ret_ty {
            ProcRetTy::Void => "void",
            ProcRetTy::Scalar(s) => s.c_type(),
        };
        let call_expr = format!("{prefix}_proc_{}({})", pr.name, call_args.join(", "));
        let body = if pr.ret_ty == ProcRetTy::Void {
            format!("{call_expr};")
        } else {
            format!("return {call_expr};")
        };
        let sig_str = if sig_params.is_empty() {
            "void".to_string()
        } else {
            sig_params.join(", ")
        };
        let _ = writeln!(
            out,
            "ERMINEA_WASM_EXPORT(\"{exp_name}\")\n{ret_c} {exp_name}({sig_str}) {{ {body} }}\n",
        );
        exported.push(exp_name);
    }

    Ok((out, exported))
}

#[cfg(test)]
mod round4_tests {
    use super::*;
    use erminea_spec::host_proto::{load_host_schedule_sexp, load_host_spec_sexp};

    #[test]
    fn round4_bridge_emits_typedef_for_non_primary_table() {
        let src = r#"
        (host_spec bridge_extra
          (table Primary (cap 4) (field p u32))
          (table Aux (cap dynamic) (field v f32))
          (context rt (forbid alloc))
          (kernel_bridge "aux_bundle.h" (kernel compute (v)))
          (single_owner (target Primary)
            (proc helper (ctx rt) (params (x u32)) (returns u32) (return x))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse bridge_extra");
        let sched = load_host_schedule_sexp("(host_schedule s (layout Primary (mode soa)))")
            .expect("parse sched");
        let hdr = emit_host_protocol_c11_header(&spec, &sched);
        assert!(hdr.contains("#include <stdlib.h>"), "dynamic Aux bridge needs stdlib.h");
        assert!(hdr.contains("} Aux;"), "Aux typedef missing:\n{hdr}");
    }

    #[test]
    fn round5_aos_outer_alignas_matches_max_field_align() {
        let src = r#"
        (host_spec align_r5
          (table Ring (cap 8)
            (field payload (array u8 64) (align 128))
            (field len u32 (align 4)))
          (context rt (forbid alloc))
          (single_owner (target Ring)
            (proc p (ctx rt) (read len) (returns u32) (return { len[0] }))))
        "#;
        let spec = load_host_spec_sexp(src).expect("parse align_r5");
        let sched = load_host_schedule_sexp("(host_schedule s (layout Ring (mode aos)))")
            .expect("parse aos sched");
        let hdr = emit_host_protocol_c11_header(&spec, &sched);
        assert!(
            hdr.contains("alignas(128) Ring_AosRow _priv_rows[8];"),
            "expected outer alignas(128) on _priv_rows:\n{hdr}"
        );
    }
}
