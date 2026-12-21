//! Host-layer table layout schedules (`aos` | `soa` | `(groups ...)`), `(proc_schedule ...)`
//! loop unroll/vectorize schedules, thread context capability rules (`forbid alloc lock syscall`),
//! single-owner zero-atomic `restrict` pass views & bounded imperative `(proc ...)` procedures,
//! relational `(foreign_table ...)` / `(fk ...)` integrity, FFI raw-pointer `lease` protocols,
//! and pass-affinity candidate schedule synthesis for `erminea autotune-host`.

use crate::ast::{parse_domain_decl, ColDomain};
use crate::host_proc::{
    parse_foreign_table, parse_host_const, parse_host_proc, HostConstDef, HostConstVal,
    HostForeignTableDef, HostProcDef,
};
use crate::sexp::{collect_spliced_decls, collect_spliced_decls_tracked, parse_sexp_single, Sexp};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostScalarTy {
    U8,
    U16,
    I16,
    U32,
    U64,
    I32,
    F32,
}

impl HostScalarTy {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "u8" => Ok(Self::U8),
            "u16" => Ok(Self::U16),
            "i16" => Ok(Self::I16),
            "u32" => Ok(Self::U32),
            "u64" => Ok(Self::U64),
            "i32" => Ok(Self::I32),
            "f32" => Ok(Self::F32),
            _ => Err(format!("unknown host scalar type `{s}`")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I32 => "i32",
            Self::F32 => "f32",
        }
    }

    pub fn c_type(self) -> &'static str {
        match self {
            Self::U8 => "uint8_t",
            Self::U16 => "uint16_t",
            Self::I16 => "int16_t",
            Self::U32 => "uint32_t",
            Self::U64 => "uint64_t",
            Self::I32 => "int32_t",
            Self::F32 => "float",
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U64 => 8,
            Self::U32 | Self::I32 | Self::F32 => 4,
        }
    }

    pub fn bit_width(self) -> u32 {
        (self.byte_size() * 8) as u32
    }

    pub fn is_signed_int(self) -> bool {
        matches!(self, Self::I16 | Self::I32)
    }

    pub fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostFieldTy {
    Scalar(HostScalarTy),
    Array { elem: HostScalarTy, len: usize },
}

impl HostFieldTy {
    pub fn align_bytes(&self) -> usize {
        match self {
            Self::Scalar(s) => s.byte_size(),
            Self::Array { elem, .. } => elem.byte_size(),
        }
    }

    pub fn total_bytes(&self) -> usize {
        match self {
            Self::Scalar(s) => s.byte_size(),
            Self::Array { elem, len } => elem.byte_size() * (*len),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostFieldDef {
    pub name: String,
    pub ty: HostFieldTy,
    pub align: Option<usize>,
    pub class: String,
    pub fk_target: Option<String>,
    pub domain: Option<ColDomain>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostKernelBridgeDef {
    pub header: String,
    pub kernel_name: String,
    pub cols: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTableDef {
    pub name: String,
    pub cap: usize,
    pub dynamic_cap: bool,
    pub fields: Vec<HostFieldDef>,
}

impl HostTableDef {
    pub fn empty() -> Self {
        Self {
            name: String::new(),
            cap: 0,
            dynamic_cap: false,
            fields: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }

    pub fn find_field(&self, name: &str) -> Option<&HostFieldDef> {
        self.fields.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostColumnGroup {
    pub name: String,
    pub fields: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostLayoutMode {
    Aos,
    Soa,
    AoSoA8Interleaved,
    Groups(Vec<HostColumnGroup>),
}

impl HostLayoutMode {
    pub fn parse_sexp(s: &Sexp) -> Result<Self, String> {
        if let Ok(atom) = s.as_atom() {
            return match atom {
                "aos" => Ok(Self::Aos),
                "soa" => Ok(Self::Soa),
                "aosoa8_interleaved" => Ok(Self::AoSoA8Interleaved),
                _ => Err(format!("unknown host layout mode `{atom}`")),
            };
        }
        let list = s.as_list()?;
        if list.is_empty() || list[0].as_atom()? != "groups" {
            return Err("expected `(mode aos|soa|(groups (g0 f1 f2) ...))`".to_string());
        }
        if list.len() < 2 {
            return Err("`(groups ...)` requires at least one column group".to_string());
        }
        let mut groups = Vec::with_capacity(list.len() - 1);
        for g_sexp in &list[1..] {
            let gl = g_sexp.as_list()?;
            if gl.len() < 2 {
                return Err("expected `(<group_name> <field1> ...)` in `(groups ...)`".to_string());
            }
            let gname = gl[0].as_atom()?.to_string();
            let mut fields = Vec::with_capacity(gl.len() - 1);
            for f in &gl[1..] {
                fields.push(f.as_atom()?.to_string());
            }
            groups.push(HostColumnGroup {
                name: gname,
                fields,
            });
        }
        Ok(Self::Groups(groups))
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Aos => "aos",
            Self::Soa => "soa",
            Self::AoSoA8Interleaved => "aosoa8_interleaved",
            Self::Groups(_) => "groups",
        }
    }

    pub fn summary_desc(&self) -> String {
        match self {
            Self::Aos => "aos (1 unified struct)".to_string(),
            Self::Soa => "soa (all columns flat)".to_string(),
            Self::AoSoA8Interleaved => "aosoa8_interleaved".to_string(),
            Self::Groups(gs) => {
                let parts: Vec<String> = gs
                    .iter()
                    .map(|g| {
                        if g.fields.len() == 1 {
                            format!("[{}]", g.fields[0])
                        } else {
                            format!("{{{}}}", g.fields.join(","))
                        }
                    })
                    .collect();
                format!("groups({})", parts.join(" + "))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcVectorizeMode {
    Auto,
    Force,
    Off,
}

impl ProcVectorizeMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "force" => Ok(Self::Force),
            "off" => Ok(Self::Off),
            _ => Err(format!(
                "unknown proc_schedule vectorize mode `{s}` (expected `auto`, `force`, or `off`)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Force => "force",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostProcSchedule {
    pub proc_name: String,
    /// `0` = compiler default, `1` = disable unroll, `2|4|8|16` = explicit `#pragma clang loop unroll_count(N)`
    pub unroll: u32,
    pub vectorize: ProcVectorizeMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostScheduleDef {
    pub name: String,
    pub table_name: String,
    pub mode: HostLayoutMode,
    pub proc_schedules: Vec<HostProcSchedule>,
}

impl HostScheduleDef {
    pub fn default_for_spec(spec: &HostSpecModule) -> Self {
        Self {
            name: format!("{}_default", spec.name),
            table_name: spec.table.name.clone(),
            mode: HostLayoutMode::Aos,
            proc_schedules: Vec::new(),
        }
    }

    pub fn find_proc_schedule(&self, proc_name: &str) -> Option<&HostProcSchedule> {
        self.proc_schedules
            .iter()
            .find(|ps| ps.proc_name == proc_name)
    }

    pub fn proc_summary_desc(&self) -> String {
        if self.proc_schedules.is_empty() {
            return "loops=default".to_string();
        }
        let parts: Vec<String> = self
            .proc_schedules
            .iter()
            .map(|ps| {
                format!(
                    "{}(u={},vec={})",
                    ps.proc_name,
                    ps.unroll,
                    ps.vectorize.as_str()
                )
            })
            .collect();
        parts.join(", ")
    }

    pub fn to_sexp_string(&self) -> String {
        if self.table_name.is_empty() {
            let mut out = format!("(host_schedule {}", self.name);
            for ps in &self.proc_schedules {
                out.push_str(&format!(
                    "\n  (proc_schedule {} (unroll {}) (vectorize {}))",
                    ps.proc_name,
                    ps.unroll,
                    ps.vectorize.as_str()
                ));
            }
            out.push_str(")\n");
            return out;
        }
        let layout_str = match &self.mode {
            HostLayoutMode::Aos | HostLayoutMode::Soa | HostLayoutMode::AoSoA8Interleaved => {
                format!(
                    "  (layout {} (mode {}))",
                    self.table_name,
                    self.mode.label()
                )
            }
            HostLayoutMode::Groups(gs) => {
                let mut s = format!("  (layout {}\n    (mode (groups", self.table_name);
                for g in gs {
                    s.push_str(&format!("\n      ({} {})", g.name, g.fields.join(" ")));
                }
                s.push_str(")))");
                s
            }
        };
        if self.proc_schedules.is_empty() {
            return format!("(host_schedule {}\n{layout_str})\n", self.name);
        }
        let mut out = format!("(host_schedule {}\n{layout_str}", self.name);
        for ps in &self.proc_schedules {
            out.push_str(&format!(
                "\n  (proc_schedule {} (unroll {}) (vectorize {}))",
                ps.proc_name,
                ps.unroll,
                ps.vectorize.as_str()
            ));
        }
        out.push_str(")\n");
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostCapability {
    Alloc,
    Lock,
    Syscall,
}

impl HostCapability {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "alloc" => Ok(Self::Alloc),
            "lock" => Ok(Self::Lock),
            "syscall" => Ok(Self::Syscall),
            _ => Err(format!("unknown host capability `{s}`")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostContextDef {
    pub name: String,
    pub forbid: Vec<HostCapability>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostTransitionKind {
    Step,
    Lease {
        pin_buf: String,
        pin_len: String,
        c_abi: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostStepDef {
    pub name: String,
    pub ctx: String,
    pub uses: Vec<HostCapability>,
    pub from_state: usize,
    pub to_state: usize,
    pub capture_epoch: bool,
    pub require_epoch_match: bool,
    pub stale_to: Option<usize>,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub kind: HostTransitionKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostInvariantKind {
    ForbidStateEpochMismatch { state_idx: usize },
    ForbidAccessInState { state_idx: usize, field: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostInvariantDef {
    pub name: String,
    pub kind: HostInvariantKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostProtocolDef {
    pub name: String,
    pub target_table: String,
    pub proof_slots: usize,
    pub max_epoch: u8,
    pub states: Vec<String>,
    pub init_state: usize,
    pub epoch_bump: Option<(String, String)>,
    pub steps: Vec<HostStepDef>,
    pub invariants: Vec<HostInvariantDef>,
}

impl HostProtocolDef {
    pub fn state_idx(&self, name: &str) -> Result<usize, String> {
        self.states
            .iter()
            .position(|s| s == name)
            .ok_or_else(|| format!("unknown protocol state `{name}`"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPassDef {
    pub name: String,
    pub ctx: String,
    pub uses: Vec<HostCapability>,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostSingleOwnerDef {
    pub target_table: String,
    pub passes: Vec<HostPassDef>,
    pub procs: Vec<HostProcDef>,
}

impl HostSingleOwnerDef {
    pub fn has_target_table(&self) -> bool {
        !self.target_table.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostSpecModule {
    pub name: String,
    pub table: HostTableDef,
    pub extra_tables: Vec<HostTableDef>,
    pub foreign_tables: Vec<HostForeignTableDef>,
    pub consts: Vec<HostConstDef>,
    pub domains: Vec<ColDomain>,
    pub contexts: Vec<HostContextDef>,
    pub protocol: Option<HostProtocolDef>,
    pub single_owner: Option<HostSingleOwnerDef>,
    pub kernel_bridges: Vec<HostKernelBridgeDef>,
}

impl HostSpecModule {
    pub fn has_primary_table(&self) -> bool {
        !self.table.name.is_empty()
    }

    pub fn find_table(&self, name: &str) -> Option<&HostTableDef> {
        if name.is_empty() {
            None
        } else if self.table.name == name {
            Some(&self.table)
        } else {
            self.extra_tables.iter().find(|t| t.name == name)
        }
    }

    pub fn find_foreign_table(&self, name: &str) -> Option<&HostForeignTableDef> {
        self.foreign_tables.iter().find(|ft| ft.name == name)
    }

    pub fn find_domain(&self, name: &str) -> Option<&ColDomain> {
        self.domains.iter().find(|d| d.name() == name)
    }
}

fn parse_host_kernel_bridge(list: &[Sexp]) -> Result<HostKernelBridgeDef, String> {
    if list.len() != 3 {
        return Err(list[0].err(
            "expected `(kernel_bridge \"<bundle_header>\" (kernel <kname> (<col1> <col2> ...)))`",
        ));
    }
    let header = list[1].as_atom()?.to_string();
    if header.trim().is_empty() {
        return Err(list[1].err("`kernel_bridge` bundle header path must not be empty"));
    }
    let kform = list[2].expect_tagged_list("kernel")?;
    if kform.len() != 2 {
        return Err(list[2].err("expected `(kernel <kname> (<col1> <col2> ...))` in `kernel_bridge`"));
    }
    let kernel_name = kform[0].as_atom()?.to_string();
    let col_list = kform[1].as_list()?;
    let mut cols = Vec::with_capacity(col_list.len());
    for c in col_list {
        cols.push(c.as_atom()?.to_string());
    }
    Ok(HostKernelBridgeDef {
        header,
        kernel_name,
        cols,
    })
}

fn wrap_origin(origin: &str, root_label: &str, err: String) -> String {
    if origin != root_label {
        format!("in included `{origin}`: {err}")
    } else {
        err
    }
}

fn splice_nested_clauses(
    clauses: &[Sexp],
    block_origin: &str,
    block_canon: Option<&Path>,
    fallback_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
) -> Result<Vec<(String, Sexp)>, String> {
    let sub_dir = block_canon.and_then(Path::parent).or(fallback_dir);
    let pushed = if let Some(bc) = block_canon {
        if !active_stack.iter().any(|p| p == bc) {
            active_stack.push(bc.to_path_buf());
            true
        } else {
            false
        }
    } else {
        false
    };
    let mut tracked = Vec::new();
    let res = collect_spliced_decls_tracked(
        clauses,
        block_origin,
        block_canon,
        sub_dir,
        active_stack,
        &mut tracked,
    );
    if pushed {
        active_stack.pop();
    }
    res?;
    Ok(tracked.into_iter().map(|(lbl, _, sx)| (lbl, sx)).collect())
}

fn load_host_spec_from_root(
    root: &Sexp,
    root_label: &str,
    root_canon: Option<&Path>,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
) -> Result<HostSpecModule, String> {
    let items = root.as_list()?;
    if items.len() < 3 || items[0].as_atom()? != "host_spec" {
        return Err(root.err("expected `(host_spec <name> ...)`"));
    }
    let name = items[1].as_atom()?.to_string();
    let mut spliced = Vec::new();
    collect_spliced_decls_tracked(
        &items[2..],
        root_label,
        root_canon,
        base_dir,
        active_stack,
        &mut spliced,
    )?;

    let mut domains: Vec<ColDomain> = Vec::new();
    let mut consts: Vec<HostConstDef> = Vec::new();
    for (origin, _, form) in &spliced {
        let wrap = |err: String| wrap_origin(origin, root_label, err);
        let list = form.as_list().map_err(&wrap)?;
        let head_node = list.first().ok_or_else(|| wrap(form.err("empty form")))?;
        let head = head_node.as_atom().map_err(&wrap)?;
        if head == "enum" || head == "bitflags" {
            let dom = parse_domain_decl(head, &list[1..], head_node.span()).map_err(&wrap)?;
            if domains.iter().any(|d| d.name() == dom.name()) {
                return Err(wrap(head_node.err(format!("duplicate domain `{}`", dom.name()))));
            }
            for (cname, cval) in dom.const_entries() {
                if consts.iter().any(|c| c.name == cname) {
                    return Err(wrap(head_node.err(format!("duplicate constant `{cname}`"))));
                }
                let ty = if cval <= u32::MAX as u64 {
                    HostScalarTy::U32
                } else {
                    HostScalarTy::U64
                };
                consts.push(HostConstDef {
                    name: cname,
                    ty,
                    val: HostConstVal::Int(cval as i128),
                });
            }
            domains.push(dom);
        }
    }

    let mut tables: Vec<HostTableDef> = Vec::new();
    let mut foreign_tables = Vec::new();
    let mut contexts = Vec::new();
    let mut protocol = None;
    let mut raw_single_owner: Option<(String, Option<PathBuf>, Vec<Sexp>)> = None;
    let mut kernel_bridges = Vec::new();

    for (origin, origin_canon, form) in &spliced {
        let wrap = |err: String| wrap_origin(origin, root_label, err);
        let list = form.as_list().map_err(&wrap)?;
        let head_node = list.first().ok_or_else(|| wrap(form.err("empty form")))?;
        let head = head_node.as_atom().map_err(&wrap)?;
        match head {
            "enum" | "bitflags" => {}
            "table" => tables.push(parse_host_table(list, &domains).map_err(&wrap)?),
            "foreign_table" => foreign_tables.push(parse_foreign_table(list).map_err(&wrap)?),
            "const" => {
                let cdef = parse_host_const(list, tables.first(), &consts).map_err(&wrap)?;
                consts.push(cdef);
            }
            "context" => contexts.push(parse_host_context(list).map_err(&wrap)?),
            "protocol" => {
                if list.len() < 3 {
                    return Err(wrap("invalid `(protocol ...)`".to_string()));
                }
                let proto_spliced = splice_nested_clauses(
                    &list[2..],
                    origin,
                    origin_canon.as_deref(),
                    base_dir,
                    active_stack,
                )?;
                protocol = Some(parse_host_protocol(
                    root_label,
                    &list[0..2],
                    &proto_spliced,
                )?);
            }
            "single_owner" => {
                if raw_single_owner.is_some() {
                    return Err(wrap(form.err("duplicate `(single_owner ...)` in host_spec")));
                }
                raw_single_owner = Some((origin.clone(), origin_canon.clone(), list.to_vec()));
            }
            "kernel_bridge" => {
                kernel_bridges.push(parse_host_kernel_bridge(list).map_err(&wrap)?);
            }
            other => {
                return Err(wrap(
                    head_node.err(format!("unknown top-level host_spec form `{other}`")),
                ))
            }
        }
    }

    if tables.is_empty() && protocol.is_some() {
        return Err(root.err("missing `(table ...)` for `(protocol ...)`"));
    }
    if tables.is_empty() && !kernel_bridges.is_empty() {
        return Err(root.err("missing `(table ...)` for `(kernel_bridge ...)`"));
    }
    let (table, extra_tables) = if tables.is_empty() {
        (HostTableDef::empty(), Vec::new())
    } else {
        let first = tables.remove(0);
        (first, tables)
    };
    for c in &consts {
        if table.find_field(&c.name).is_some() {
            return Err(format!("const `{}` collides with table column `{}`", c.name, c.name));
        }
    }
    let empty_tbl = HostTableDef::empty();
    let single_owner = match raw_single_owner {
        Some((origin, origin_canon, so_list)) => {
            let wrap = |err: String| wrap_origin(&origin, root_label, err);
            let so_spliced = splice_nested_clauses(
                &so_list[1..],
                &origin,
                origin_canon.as_deref(),
                base_dir,
                active_stack,
            )?;
            let raw_target = so_spliced.iter().find_map(|(_, item)| {
                let il = item.as_list().ok()?;
                if il.first()?.as_atom().ok()? == "target" {
                    il.get(1)?.as_atom().ok().map(str::to_string)
                } else {
                    None
                }
            });
            let (allow_stateless, target_tbl) = match raw_target.as_deref() {
                Some("none") => (true, &empty_tbl),
                Some(target_name) => {
                    let t = if !table.is_empty() && table.name == target_name {
                        &table
                    } else if let Some(et) = extra_tables.iter().find(|t| t.name == target_name) {
                        et
                    } else {
                        &empty_tbl
                    };
                    (false, t)
                }
                None if table.is_empty() => (true, &empty_tbl),
                None => {
                    return Err(wrap(
                        so_list[0].err("single_owner missing `(target <Table>)`"),
                    ))
                }
            };
            Some(parse_host_single_owner(
                root_label,
                &so_list[0],
                &so_spliced,
                target_tbl,
                allow_stateless,
                &foreign_tables,
                &mut consts,
            )?)
        }
        None => None,
    };

    if protocol.is_none() && single_owner.is_none() {
        return Err(root.err("missing `(protocol ...)` or `(single_owner ...)` in host_spec"));
    }

    Ok(HostSpecModule {
        name,
        table,
        extra_tables,
        foreign_tables,
        consts,
        domains,
        contexts,
        protocol,
        single_owner,
        kernel_bridges,
    })
}

pub fn load_host_spec_sexp(src: &str) -> Result<HostSpecModule, String> {
    let root = parse_sexp_single(src)?;
    let mut stack = Vec::new();
    load_host_spec_from_root(&root, "<memory>", None, None, &mut stack)
}

pub fn load_host_spec_from_path(path: &Path) -> Result<HostSpecModule, String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve host_spec path `{}`: {e}", path.display()))?;
    let src = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let root = parse_sexp_single(&src)?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    load_host_spec_from_root(&root, &label, Some(&canon), canon.parent(), &mut stack)
}

fn load_host_schedule_from_root(
    root: &Sexp,
    root_label: &str,
    base_dir: Option<&Path>,
    active_stack: &mut Vec<PathBuf>,
) -> Result<HostScheduleDef, String> {
    let items = root.as_list()?;
    if items.len() < 2 || items[0].as_atom()? != "host_schedule" {
        return Err(root.err(
            "expected `(host_schedule <name> (layout <Table> (mode <mode>))? (proc_schedule ...)*)`",
        ));
    }
    let name = items[1].as_atom()?.to_string();
    let mut spliced = Vec::new();
    collect_spliced_decls(&items[2..], root_label, base_dir, active_stack, &mut spliced)?;

    let first_is_layout = spliced
        .first()
        .and_then(|(_, node)| node.as_list().ok())
        .and_then(|l| l.first())
        .and_then(|a| a.as_atom().ok())
        == Some("layout");

    let (table_name, mode, rest_idx) = if first_is_layout {
        let (lay_origin, lay_node) = &spliced[0];
        let wrap_lay = |e: String| {
            if lay_origin != root_label {
                format!("in included `{lay_origin}`: {e}")
            } else {
                e
            }
        };
        let lay = lay_node.as_list().map_err(&wrap_lay)?;
        if lay.len() != 3 {
            return Err(wrap_lay(lay_node.err("expected `(layout <Table> (mode <mode>))`")));
        }
        let tname = lay[1].as_atom().map_err(&wrap_lay)?.to_string();
        let mode_list = lay[2].as_list().map_err(&wrap_lay)?;
        if mode_list.len() != 2 || mode_list[0].as_atom().map_err(&wrap_lay)? != "mode" {
            return Err(wrap_lay(lay[2].err("expected `(mode <mode>)`")));
        }
        let parsed_mode = HostLayoutMode::parse_sexp(&mode_list[1]).map_err(&wrap_lay)?;
        (tname, parsed_mode, 1usize)
    } else {
        (String::new(), HostLayoutMode::Aos, 0usize)
    };

    let mut proc_schedules = Vec::new();
    for (origin, extra) in &spliced[rest_idx..] {
        let wrap = |e: String| {
            if origin != root_label {
                format!("in included `{origin}`: {e}")
            } else {
                e
            }
        };
        let pl = extra.as_list().map_err(&wrap)?;
        if pl.len() < 2 || pl[0].as_atom().map_err(&wrap)? != "proc_schedule" {
            return Err(wrap(extra.err(
                "expected `(proc_schedule <proc_name> (unroll K)? (vectorize auto|force|off)?)`",
            )));
        }
        let proc_name = pl[1].as_atom().map_err(&wrap)?.to_string();
        let mut unroll = 0u32;
        let mut vectorize = ProcVectorizeMode::Auto;
        for opt in &pl[2..] {
            let ol = opt.as_list().map_err(&wrap)?;
            let otag = ol
                .first()
                .ok_or_else(|| wrap(opt.err("empty proc_schedule clause")))?
                .as_atom()
                .map_err(&wrap)?;
            match otag {
                "unroll" => {
                    unroll = ol
                        .get(1)
                        .ok_or_else(|| wrap(opt.err("expected `(unroll K)`")))?
                        .as_atom()
                        .map_err(&wrap)?
                        .parse()
                        .map_err(|e| wrap(opt.err(format!("bad unroll count in `{proc_name}`: {e}"))))?;
                }
                "vectorize" => {
                    vectorize = ProcVectorizeMode::parse(
                        ol.get(1)
                            .ok_or_else(|| wrap(opt.err("expected `(vectorize auto|force|off)`")))?
                            .as_atom()
                            .map_err(&wrap)?,
                    )
                    .map_err(|e| wrap(opt.err(e)))?;
                }
                other => {
                    return Err(wrap(opt.err(format!(
                        "unknown proc_schedule option `{other}` on `{proc_name}`"
                    ))))
                }
            }
        }
        proc_schedules.push(HostProcSchedule {
            proc_name,
            unroll,
            vectorize,
        });
    }

    Ok(HostScheduleDef {
        name,
        table_name,
        mode,
        proc_schedules,
    })
}

pub fn load_host_schedule_sexp(src: &str) -> Result<HostScheduleDef, String> {
    let root = parse_sexp_single(src)?;
    let mut stack = Vec::new();
    load_host_schedule_from_root(&root, "<memory>", None, &mut stack)
}

pub fn load_host_schedule_from_path(path: &Path) -> Result<HostScheduleDef, String> {
    let canon = fs::canonicalize(path)
        .map_err(|e| format!("failed to resolve host_schedule path `{}`: {e}", path.display()))?;
    let src = fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let root = parse_sexp_single(&src)?;
    let label = path.to_string_lossy().into_owned();
    let mut stack = vec![canon.clone()];
    load_host_schedule_from_root(&root, &label, canon.parent(), &mut stack)
}

fn parse_host_table(list: &[Sexp], domains: &[ColDomain]) -> Result<HostTableDef, String> {
    if list.len() < 4 {
        return Err(list[0].err("invalid `(table ...)`"));
    }
    let name = list[1].as_atom()?.to_string();
    let cap_form = list[2].as_list()?;
    if cap_form.len() != 2 || cap_form[0].as_atom()? != "cap" {
        return Err(list[2].err("expected `(cap <N|dynamic>)`"));
    }
    let cap_atom = cap_form[1].as_atom()?;
    let (cap, dynamic_cap) = if cap_atom == "dynamic" {
        (0usize, true)
    } else {
        let n: usize = cap_atom
            .parse()
            .map_err(|e| cap_form[1].err(format!("bad cap: {e}")))?;
        if n == 0 {
            return Err(cap_form[1].err("fixed `(cap N)` must be >= 1"));
        }
        (n, false)
    };

    let mut fields = Vec::new();
    for f in &list[3..] {
        let fl = f.as_list()?;
        if fl.len() < 3 || fl[0].as_atom()? != "field" {
            return Err(f.err("expected `(field <name> <ty> ...)`"));
        }
        let fname = fl[1].as_atom()?.to_string();
        let ty = if let Ok(atom) = fl[2].as_atom() {
            HostFieldTy::Scalar(HostScalarTy::parse(atom).map_err(|e| fl[2].err(e))?)
        } else {
            let arr = fl[2].as_list()?;
            if arr.len() != 3 || arr[0].as_atom()? != "array" {
                return Err(fl[2].err("expected `(array <scalar> <len>)`"));
            }
            let elem = HostScalarTy::parse(arr[1].as_atom()?).map_err(|e| arr[1].err(e))?;
            let len: usize = arr[2]
                .as_atom()?
                .parse()
                .map_err(|e| arr[2].err(format!("bad array len: {e}")))?;
            HostFieldTy::Array { elem, len }
        };

        let mut align = None;
        let mut class = "hot".to_string();
        let mut fk_target = None;
        let mut domain: Option<ColDomain> = None;
        for attr in &fl[3..] {
            let al = attr.as_list()?;
            let atag = al.first().ok_or_else(|| attr.err("empty attr"))?.as_atom()?;
            match atag {
                "align" => {
                    let a: usize = al
                        .get(1)
                        .ok_or_else(|| attr.err("expected `(align N)`"))?
                        .as_atom()?
                        .parse()
                        .map_err(|e| attr.err(format!("bad align: {e}")))?;
                    align = Some(a);
                }
                "class" => {
                    class = al
                        .get(1)
                        .ok_or_else(|| attr.err("expected `(class hot|cold)`"))?
                        .as_atom()?
                        .to_string();
                }
                "fk" => {
                    fk_target = Some(
                        al.get(1)
                            .ok_or_else(|| attr.err("expected `(fk <ForeignTable>)`"))?
                            .as_atom()?
                            .to_string(),
                    );
                }
                "enum" | "bitflags" => {
                    if al.len() != 2 {
                        return Err(attr.err(format!(
                            "`({atag} <Name>)` expects 1 domain name on field `{fname}`"
                        )));
                    }
                    let scalar_ty = match ty {
                        HostFieldTy::Scalar(s) if s != HostScalarTy::F32 => s,
                        _ => {
                            return Err(attr.err(format!(
                                "`({atag} ...)` on field `{fname}` requires an integer scalar field"
                            )))
                        }
                    };
                    let dom_name = al[1].as_atom()?;
                    let found = domains
                        .iter()
                        .find(|d| d.name() == dom_name)
                        .ok_or_else(|| {
                            attr.err(format!(
                                "unknown domain `{dom_name}` referenced on field `{fname}`"
                            ))
                        })?;
                    let kind_ok = (atag == "enum" && matches!(found, ColDomain::Enum { .. }))
                        || (atag == "bitflags" && matches!(found, ColDomain::Bitflags { .. }));
                    if !kind_ok {
                        return Err(attr.err(format!(
                            "domain `{dom_name}` does not match attribute `({atag} ...)` on field `{fname}`"
                        )));
                    }
                    let max_val: u64 = match found {
                        ColDomain::Enum { variants, .. } => variants.len().saturating_sub(1) as u64,
                        ColDomain::Bitflags { all_mask, .. } => *all_mask,
                    };
                    let field_max: u64 = match scalar_ty {
                        HostScalarTy::U8 => u8::MAX as u64,
                        HostScalarTy::U16 => u16::MAX as u64,
                        HostScalarTy::I16 => i16::MAX as u64,
                        HostScalarTy::U32 => u32::MAX as u64,
                        HostScalarTy::I32 => i32::MAX as u64,
                        HostScalarTy::U64 => u64::MAX,
                        HostScalarTy::F32 => 0,
                    };
                    if max_val > field_max {
                        return Err(attr.err(format!(
                            "domain `{dom_name}` max value ({max_val}) exceeds `{}` range on field `{fname}`",
                            scalar_ty.as_str()
                        )));
                    }
                    domain = Some(found.clone());
                }
                other => return Err(attr.err(format!("unknown field attribute `{other}`"))),
            }
        }
        fields.push(HostFieldDef {
            name: fname,
            ty,
            align,
            class,
            fk_target,
            domain,
        });
    }

    Ok(HostTableDef {
        name,
        cap,
        dynamic_cap,
        fields,
    })
}

fn parse_host_context(list: &[Sexp]) -> Result<HostContextDef, String> {
    if list.len() < 2 {
        return Err("expected `(context <name> ...)`".to_string());
    }
    let name = list[1].as_atom()?.to_string();
    let mut forbid = Vec::new();
    for clause in &list[2..] {
        let cl = clause.as_list()?;
        match cl.first().ok_or("empty context clause")?.as_atom()? {
            "forbid" => {
                for cap_s in &cl[1..] {
                    forbid.push(HostCapability::parse(cap_s.as_atom()?)?);
                }
            }
            "allow" => {
                for cap_s in &cl[1..] {
                    let _ = HostCapability::parse(cap_s.as_atom()?)?;
                }
            }
            other => return Err(format!("unknown context clause `{other}`")),
        }
    }
    Ok(HostContextDef { name, forbid })
}

fn parse_host_single_owner(
    root_label: &str,
    so_head: &Sexp,
    clauses: &[(String, Sexp)],
    table: &HostTableDef,
    allow_stateless: bool,
    foreign_tables: &[HostForeignTableDef],
    consts: &mut Vec<HostConstDef>,
) -> Result<HostSingleOwnerDef, String> {
    let mut target_table = None;
    let mut passes = Vec::new();
    let mut procs = Vec::new();
    let tbl_opt = if table.is_empty() { None } else { Some(table) };

    for (item_origin, item) in clauses {
        let wrap = |err: String| wrap_origin(item_origin, root_label, err);
        let il = item.as_list().map_err(&wrap)?;
        match il
            .first()
            .ok_or_else(|| wrap("empty single_owner clause".to_string()))?
            .as_atom()
            .map_err(&wrap)?
        {
            "target" => {
                let t_atom = il
                    .get(1)
                    .ok_or_else(|| wrap("expected `(target <Table|none>)`".to_string()))?
                    .as_atom()
                    .map_err(&wrap)?;
                target_table = Some(if t_atom == "none" {
                    String::new()
                } else {
                    t_atom.to_string()
                });
            }
            "const" => {
                let cdef = parse_host_const(il, tbl_opt, consts).map_err(&wrap)?;
                consts.push(cdef);
            }
            "pass" => passes.push(parse_host_pass(il).map_err(&wrap)?),
            "proc" => {
                let pr =
                    parse_host_proc(il, table, foreign_tables, consts, &procs).map_err(&wrap)?;
                procs.push(pr);
            }
            other => {
                return Err(wrap(format!("unknown single_owner clause `{other}`")));
            }
        }
    }

    let resolved_target = match target_table {
        Some(t) => t,
        None if allow_stateless => String::new(),
        None => return Err(so_head.err("single_owner missing `(target <Table>)`")),
    };

    if resolved_target.is_empty() && !passes.is_empty() {
        return Err(so_head.err(
            "stateless `(single_owner ...)` without a target table cannot declare `(pass ...)`",
        ));
    }

    if passes.is_empty() && procs.is_empty() {
        return Err(so_head.err(
            "`(single_owner ...)` requires at least one `(pass ...)` or `(proc ...)`",
        ));
    }

    Ok(HostSingleOwnerDef {
        target_table: resolved_target,
        passes,
        procs,
    })
}

fn parse_host_pass(list: &[Sexp]) -> Result<HostPassDef, String> {
    let name = list.get(1).ok_or("expected pass name")?.as_atom()?.to_string();
    let mut ctx = None;
    let mut uses = Vec::new();
    let mut reads = Vec::new();
    let mut writes = Vec::new();

    for cl in &list[2..] {
        let l = cl.as_list()?;
        match l.first().ok_or("empty pass clause")?.as_atom()? {
            "ctx" => ctx = Some(l.get(1).ok_or("expected ctx")?.as_atom()?.to_string()),
            "use" => {
                for cap_s in &l[1..] {
                    let cap = HostCapability::parse(cap_s.as_atom()?)?;
                    if !uses.contains(&cap) {
                        uses.push(cap);
                    }
                }
            }
            "read" => {
                for f in &l[1..] {
                    reads.push(f.as_atom()?.to_string());
                }
            }
            "write" => {
                for f in &l[1..] {
                    writes.push(f.as_atom()?.to_string());
                }
            }
            other => return Err(format!("unknown pass clause `{other}` in `{name}`")),
        }
    }

    if reads.is_empty() && writes.is_empty() {
        return Err(format!(
            "pass `{name}` must declare at least one `(read ...)` or `(write ...)` column"
        ));
    }

    let ctx = ctx.ok_or_else(|| format!("pass `{name}` missing `(ctx ...)`"))?;
    Ok(HostPassDef {
        name,
        ctx,
        uses,
        reads,
        writes,
    })
}

fn parse_host_protocol(
    root_label: &str,
    header: &[Sexp],
    clauses: &[(String, Sexp)],
) -> Result<HostProtocolDef, String> {
    if header.len() < 2 || clauses.len() < 2 {
        return Err("invalid `(protocol ...)`".to_string());
    }
    let name = header[1].as_atom()?.to_string();
    let mut target_table = None;
    let mut proof_slots = 2usize;
    let mut max_epoch = 2u8;
    let mut states = Vec::new();
    let mut init_name = None;
    let mut epoch_bump = None;
    let mut raw_steps = Vec::new();
    let mut raw_invariants = Vec::new();

    for (item_origin, item) in clauses {
        let wrap = |err: String| wrap_origin(item_origin, root_label, err);
        let il = item.as_list().map_err(&wrap)?;
        let head = il
            .first()
            .ok_or_else(|| wrap("empty protocol form".to_string()))?
            .as_atom()
            .map_err(&wrap)?;
        match head {
            "target" => {
                target_table = Some(
                    il.get(1)
                        .ok_or_else(|| wrap("expected target".to_string()))?
                        .as_atom()
                        .map_err(&wrap)?
                        .to_string(),
                )
            }
            "proof_slots" => {
                proof_slots = il
                    .get(1)
                    .ok_or_else(|| wrap("expected proof_slots".to_string()))?
                    .as_atom()
                    .map_err(&wrap)?
                    .parse()
                    .map_err(|e| wrap(format!("bad proof_slots: {e}")))?;
            }
            "max_epoch" => {
                max_epoch = il
                    .get(1)
                    .ok_or_else(|| wrap("expected max_epoch".to_string()))?
                    .as_atom()
                    .map_err(&wrap)?
                    .parse()
                    .map_err(|e| wrap(format!("bad max_epoch: {e}")))?;
            }
            "states" => {
                for s in &il[1..] {
                    states.push(s.as_atom().map_err(&wrap)?.to_string());
                }
            }
            "init" => {
                init_name = Some(
                    il.get(1)
                        .ok_or_else(|| wrap("expected init".to_string()))?
                        .as_atom()
                        .map_err(&wrap)?
                        .to_string(),
                )
            }
            "epoch_bump" => {
                let bname = il
                    .get(1)
                    .ok_or_else(|| wrap("expected epoch_bump name".to_string()))?
                    .as_atom()
                    .map_err(&wrap)?
                    .to_string();
                let ctx_l = il
                    .get(2)
                    .ok_or_else(|| wrap("expected `(ctx <name>)`".to_string()))?
                    .as_list()
                    .map_err(&wrap)?;
                if ctx_l.len() != 2 || ctx_l[0].as_atom().map_err(&wrap)? != "ctx" {
                    return Err(wrap("expected `(ctx <name>)` in epoch_bump".to_string()));
                }
                epoch_bump = Some((bname, ctx_l[1].as_atom().map_err(&wrap)?.to_string()));
            }
            "step" | "lease" => raw_steps.push((item_origin.as_str(), il)),
            "invariant" => raw_invariants.push((item_origin.as_str(), il)),
            other => return Err(wrap(format!("unknown protocol clause `{other}`"))),
        }
    }

    if states.is_empty() {
        return Err("protocol has no `(states ...)`".to_string());
    }
    let init_str = init_name.ok_or("protocol missing `(init <State>)`")?;
    let init_state = states
        .iter()
        .position(|s| s == &init_str)
        .ok_or_else(|| format!("unknown init state `{init_str}`"))?;

    let mut proto = HostProtocolDef {
        name,
        target_table: target_table.ok_or("protocol missing `(target <Table>)`")?,
        proof_slots,
        max_epoch,
        states,
        init_state,
        epoch_bump,
        steps: Vec::new(),
        invariants: Vec::new(),
    };

    for (item_origin, rs) in raw_steps {
        proto.steps.push(
            parse_host_step(rs, &proto).map_err(|e| wrap_origin(item_origin, root_label, e))?,
        );
    }
    for (item_origin, ri) in raw_invariants {
        proto.invariants.push(
            parse_host_invariant(ri, &proto)
                .map_err(|e| wrap_origin(item_origin, root_label, e))?,
        );
    }
    Ok(proto)
}

fn parse_host_step(list: &[Sexp], proto: &HostProtocolDef) -> Result<HostStepDef, String> {
    let is_lease = list[0].as_atom()? == "lease";
    let name = list.get(1).ok_or("expected step name")?.as_atom()?.to_string();
    let mut ctx = None;
    let mut uses = Vec::new();
    if is_lease {
        uses.push(HostCapability::Syscall);
    }
    let mut from_state = None;
    let mut to_state = None;
    let mut capture_epoch = false;
    let mut require_epoch_match = false;
    let mut stale_to = None;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut pin = None;
    let mut c_abi = None;

    for cl in &list[2..] {
        let l = cl.as_list()?;
        match l.first().ok_or("empty step clause")?.as_atom()? {
            "ctx" => ctx = Some(l.get(1).ok_or("expected ctx")?.as_atom()?.to_string()),
            "use" => {
                for cap_s in &l[1..] {
                    let cap = HostCapability::parse(cap_s.as_atom()?)?;
                    if !uses.contains(&cap) {
                        uses.push(cap);
                    }
                }
            }
            "from" => from_state = Some(proto.state_idx(l.get(1).ok_or("from")?.as_atom()?)?),
            "to" => to_state = Some(proto.state_idx(l.get(1).ok_or("to")?.as_atom()?)?),
            "capture_epoch" => {
                capture_epoch = l.get(1).ok_or("capture_epoch")?.as_atom()? == "true"
            }
            "require_epoch_match" => {
                require_epoch_match = l.get(1).ok_or("require_epoch_match")?.as_atom()? == "true"
            }
            "stale_to" => stale_to = Some(proto.state_idx(l.get(1).ok_or("stale_to")?.as_atom()?)?),
            "read" => {
                for f in &l[1..] {
                    reads.push(f.as_atom()?.to_string());
                }
            }
            "write" => {
                for f in &l[1..] {
                    writes.push(f.as_atom()?.to_string());
                }
            }
            "pin" => {
                if l.len() != 3 {
                    return Err("expected `(pin <array_field> <len_field>)`".to_string());
                }
                pin = Some((l[1].as_atom()?.to_string(), l[2].as_atom()?.to_string()));
            }
            "c_abi" => c_abi = Some(l.get(1).ok_or("c_abi")?.as_atom()?.to_string()),
            other => return Err(format!("unknown step clause `{other}` in `{name}`")),
        }
    }

    let kind = if is_lease {
        let (pin_buf, pin_len) = pin.ok_or_else(|| format!("lease `{name}` missing `(pin ...)`"))?;
        HostTransitionKind::Lease {
            pin_buf,
            pin_len,
            c_abi: c_abi.unwrap_or_else(|| "c_async_lease_fn".to_string()),
        }
    } else {
        HostTransitionKind::Step
    };

    Ok(HostStepDef {
        name,
        ctx: ctx.ok_or("step missing `(ctx ...)`")?,
        uses,
        from_state: from_state.ok_or("step missing `(from ...)`")?,
        to_state: to_state.ok_or("step missing `(to ...)`")?,
        capture_epoch,
        require_epoch_match,
        stale_to,
        reads,
        writes,
        kind,
    })
}

fn parse_host_invariant(list: &[Sexp], proto: &HostProtocolDef) -> Result<HostInvariantDef, String> {
    if list.len() != 3 {
        return Err("expected `(invariant <name> (<pred> ...))`".to_string());
    }
    let name = list[1].as_atom()?.to_string();
    let body = list[2].as_list()?;
    let kind = match body.first().ok_or("empty invariant body")?.as_atom()? {
        "forbid_state_epoch_mismatch" => HostInvariantKind::ForbidStateEpochMismatch {
            state_idx: proto.state_idx(body.get(1).ok_or("expected state")?.as_atom()?)?,
        },
        "forbid_access_in_state" => HostInvariantKind::ForbidAccessInState {
            state_idx: proto.state_idx(body.get(1).ok_or("expected state")?.as_atom()?)?,
            field: body.get(2).ok_or("expected field")?.as_atom()?.to_string(),
        },
        other => return Err(format!("unknown host invariant predicate `{other}`")),
    };
    Ok(HostInvariantDef { name, kind })
}

fn validate_groups_partition(table: &HostTableDef, groups: &[HostColumnGroup]) -> Result<(), String> {
    let mut seen_groups = Vec::new();
    let mut seen_fields = Vec::new();
    for g in groups {
        if g.name.is_empty() {
            return Err("empty group name in `(groups ...)`".to_string());
        }
        if seen_groups.contains(&g.name) {
            return Err(format!("duplicate group name `{}` in `(groups ...)`", g.name));
        }
        seen_groups.push(g.name.clone());
        for f in &g.fields {
            if table.find_field(f).is_none() {
                return Err(format!("group `{}` references unknown table field `{f}`", g.name));
            }
            if seen_fields.contains(f) {
                return Err(format!(
                    "field `{f}` appears in multiple groups in `(groups ...)` (must be a disjoint partition)"
                ));
            }
            seen_fields.push(f.clone());
        }
    }
    for tf in &table.fields {
        if !seen_fields.contains(&tf.name) {
            return Err(format!(
                "table field `{}` is missing from `(groups ...)` schedule partition",
                tf.name
            ));
        }
    }
    Ok(())
}

pub fn validate_host_spec_and_schedule(
    spec: &HostSpecModule,
    sched: Option<&HostScheduleDef>,
) -> Result<(), String> {
    let is_pure_stateless = spec.protocol.is_none()
        && spec
            .single_owner
            .as_ref()
            .is_some_and(|so| !so.has_target_table());

    if let Some(sc) = sched {
        if !sc.table_name.is_empty() {
            let sched_tbl = spec.find_table(&sc.table_name).ok_or_else(|| {
                format!(
                    "schedule targets unknown table `{}` (primary table is `{}`)",
                    sc.table_name, spec.table.name
                )
            })?;
            if let HostLayoutMode::Groups(gs) = &sc.mode {
                validate_groups_partition(sched_tbl, gs)?;
            }
        } else if !is_pure_stateless {
            return Err(format!(
                "schedule `{}` missing `(layout <Table> (mode <mode>))` for table-backed host_spec `{}`",
                sc.name, spec.name
            ));
        }
        let mut seen_ps = Vec::new();
        for ps in &sc.proc_schedules {
            if seen_ps.contains(&ps.proc_name) {
                return Err(format!(
                    "duplicate `proc_schedule` for `{}` in schedule `{}`",
                    ps.proc_name, sc.name
                ));
            }
            seen_ps.push(ps.proc_name.clone());
            if !matches!(ps.unroll, 0 | 1 | 2 | 4 | 8 | 16) {
                return Err(format!(
                    "unsupported unroll count `{}` on `{}` (expected 0, 1, 2, 4, 8, or 16)",
                    ps.unroll, ps.proc_name
                ));
            }
            let Some(so) = &spec.single_owner else {
                return Err(format!(
                    "`proc_schedule` `{}` is only valid for `single_owner` specs",
                    ps.proc_name
                ));
            };
            if !so.procs.iter().any(|p| p.name == ps.proc_name) {
                return Err(format!(
                    "`proc_schedule` references unknown proc `{}` in `{}`",
                    ps.proc_name, spec.name
                ));
            }
        }
    }

    let mut seen_tables = Vec::new();
    if spec.has_primary_table() {
        seen_tables.push(spec.table.name.clone());
    }
    for et in &spec.extra_tables {
        if seen_tables.contains(&et.name) {
            return Err(format!("duplicate table `{}` in host_spec", et.name));
        }
        seen_tables.push(et.name.clone());
    }

    let mut seen_ft = Vec::new();
    for ft in &spec.foreign_tables {
        if spec.find_table(&ft.name).is_some() {
            return Err(format!(
                "foreign_table `{}` collides with declared table name",
                ft.name
            ));
        }
        if seen_ft.contains(&ft.name) {
            return Err(format!("duplicate foreign_table `{}`", ft.name));
        }
        seen_ft.push(ft.name.clone());
    }

    for tbl in std::iter::once(&spec.table).chain(spec.extra_tables.iter()) {
        for f in &tbl.fields {
            if let Some(ft_nm) = &f.fk_target {
                if spec.find_foreign_table(ft_nm).is_none() {
                    return Err(format!(
                        "field `{}` on table `{}` declares `(fk {ft_nm})`, which is not a declared `foreign_table`",
                        f.name, tbl.name
                    ));
                }
                if f.ty != HostFieldTy::Scalar(HostScalarTy::U32) {
                    return Err(format!(
                        "foreign-key field `{}` (`(fk {ft_nm})`) must have scalar type `u32`",
                        f.name
                    ));
                }
            }
        }
    }

    for kb in &spec.kernel_bridges {
        if kb.kernel_name.trim().is_empty() {
            return Err("`kernel_bridge` kernel name must not be empty".to_string());
        }
        for col in &kb.cols {
            let exists = spec.table.find_field(col).is_some()
                || spec.extra_tables.iter().any(|t| t.find_field(col).is_some());
            if !exists {
                return Err(format!(
                    "`kernel_bridge` for kernel `{}` references unknown column `{col}`",
                    kb.kernel_name
                ));
            }
        }
    }

    if let Some(so) = &spec.single_owner {
        let so_tbl_opt = if so.has_target_table() {
            let so_tbl = spec.find_table(&so.target_table).ok_or_else(|| {
                format!(
                    "single_owner target `{}` does not match any declared table",
                    so.target_table
                )
            })?;
            if let Some(sc) = sched {
                if sc.table_name == so.target_table && sc.mode == HostLayoutMode::AoSoA8Interleaved {
                    return Err(format!(
                        "single_owner schedule `{}` supports `aos`, `soa`, or `(groups ...)` modes",
                        sc.name
                    ));
                }
            }
            Some(so_tbl)
        } else {
            if !so.passes.is_empty() {
                return Err(
                    "stateless `(single_owner ...)` without a target table cannot declare `(pass ...)`"
                        .to_string(),
                );
            }
            None
        };

        if let Some(so_tbl) = so_tbl_opt {
            for pass in &so.passes {
                let ctx = spec
                    .contexts
                    .iter()
                    .find(|c| c.name == pass.ctx)
                    .ok_or_else(|| format!("pass `{}` references unknown context `{}`", pass.name, pass.ctx))?;
                for cap in &pass.uses {
                    if ctx.forbid.contains(cap) {
                        return Err(format!(
                            "CapabilityViolation: pass `{}` runs on context `{}` which forbids {:?}",
                            pass.name, ctx.name, cap
                        ));
                    }
                }
                for f in pass.reads.iter().chain(pass.writes.iter()) {
                    let fd = so_tbl.find_field(f).ok_or_else(|| {
                        format!("pass `{}` references unknown field `{f}`", pass.name)
                    })?;
                    if matches!(fd.ty, HostFieldTy::Array { .. }) {
                        return Err(format!(
                            "single_owner pass `{}` field `{f}` must be scalar",
                            pass.name
                        ));
                    }
                }
                for r in &pass.reads {
                    if pass.writes.contains(r) {
                        return Err(format!(
                            "RestrictAliasingViolation: pass `{}` lists `{r}` in both `(read ...)` and `(write ...)`",
                            pass.name
                        ));
                    }
                }
            }
        }

        let mut seen_procs = Vec::new();
        for pr in &so.procs {
            if seen_procs.contains(&pr.name) {
                return Err(format!("duplicate proc `{}` in single_owner", pr.name));
            }
            seen_procs.push(pr.name.clone());
            let ctx = spec
                .contexts
                .iter()
                .find(|c| c.name == pr.ctx)
                .ok_or_else(|| format!("proc `{}` references unknown context `{}`", pr.name, pr.ctx))?;
            for cap in &pr.uses {
                if ctx.forbid.contains(cap) {
                    return Err(format!(
                        "CapabilityViolation: proc `{}` runs on context `{}` which forbids {:?}",
                        pr.name, ctx.name, cap
                    ));
                }
            }
            for f in pr.reads.iter().chain(pr.writes.iter()) {
                let Some(so_tbl) = so_tbl_opt else {
                    return Err(format!(
                        "stateless proc `{}` cannot access table column `{f}` without a target table",
                        pr.name
                    ));
                };
                let fd = so_tbl.find_field(f).ok_or_else(|| {
                    format!("proc `{}` references unknown field `{f}`", pr.name)
                })?;
                if matches!(fd.ty, HostFieldTy::Array { .. }) {
                    return Err(format!(
                        "single_owner proc `{}` field `{f}` must be scalar",
                        pr.name
                    ));
                }
            }
            for r in &pr.reads {
                if pr.writes.contains(r) {
                    return Err(format!(
                        "RestrictAliasingViolation: proc `{}` lists `{r}` in both `(read ...)` and `(write ...)`",
                        pr.name
                    ));
                }
            }
            for (ft_nm, fld_nm) in pr.fk_reads.iter().chain(pr.fk_writes.iter()) {
                let ft = spec.find_foreign_table(ft_nm).ok_or_else(|| {
                    format!("proc `{}` references unknown foreign_table `{ft_nm}`", pr.name)
                })?;
                if ft.find_field(fld_nm).is_none() {
                    return Err(format!(
                        "proc `{}` references unknown field `{fld_nm}` on foreign_table `{ft_nm}`",
                        pr.name
                    ));
                }
            }
            for fk_r in &pr.fk_reads {
                if pr.fk_writes.contains(fk_r) {
                    return Err(format!(
                        "RestrictAliasingViolation: proc `{}` lists `{}.{}` in both `(fk_read ...)` and `(fk_write ...)`",
                        pr.name, fk_r.0, fk_r.1
                    ));
                }
            }
        }
    }

    let Some(proto) = spec.protocol.as_ref() else {
        return Ok(());
    };
    let proto_tbl = spec.find_table(&proto.target_table).ok_or_else(|| {
        format!(
            "protocol target `{}` does not match any declared table",
            proto.target_table
        )
    })?;
    if proto_tbl.dynamic_cap {
        return Err("concurrent `(protocol ...)` table requires fixed `(cap N)`, not `(cap dynamic)`".to_string());
    }

    for step in &proto.steps {
        let ctx = spec
            .contexts
            .iter()
            .find(|c| c.name == step.ctx)
            .ok_or_else(|| format!("step `{}` references unknown context `{}`", step.name, step.ctx))?;

        for cap in &step.uses {
            if ctx.forbid.contains(cap) {
                return Err(format!(
                    "CapabilityViolation: step `{}` runs on context `{}` which forbids {:?}",
                    step.name, ctx.name, cap
                ));
            }
        }

        for r in step.reads.iter().chain(step.writes.iter()) {
            if proto_tbl.find_field(r).is_none() {
                return Err(format!("step `{}` references unknown field `{r}`", step.name));
            }
        }

        if let HostTransitionKind::Lease {
            pin_buf, pin_len, ..
        } = &step.kind
        {
            let bf = proto_tbl
                .find_field(pin_buf)
                .ok_or_else(|| format!("lease `{}` pins unknown field `{pin_buf}`", step.name))?;
            let elem_bytes = match bf.ty {
                HostFieldTy::Array { elem, .. } => elem.byte_size(),
                HostFieldTy::Scalar(_) => {
                    return Err(format!(
                        "lease `{}` pinned field `{pin_buf}` must be an array",
                        step.name
                    ))
                }
            };
            let lf = proto_tbl
                .find_field(pin_len)
                .ok_or_else(|| format!("lease `{}` len field `{pin_len}` unknown", step.name))?;
            if lf.ty != HostFieldTy::Scalar(HostScalarTy::U32) {
                return Err(format!(
                    "lease `{}` len field `{pin_len}` must be u32",
                    step.name
                ));
            }

            if let Some(sc) = sched {
                if sc.table_name == proto.target_table && sc.mode == HostLayoutMode::AoSoA8Interleaved {
                    let interleaved_stride = elem_bytes * 8;
                    return Err(format!(
                        "LayoutPinContiguityViolation: lease `{}` pins `{}` as contiguous C ABI slice (stride={}B), but schedule `{}` (mode aosoa8_interleaved) interleaves elements across 8 slots (stride={}B)",
                        step.name, pin_buf, elem_bytes, sc.name, interleaved_stride
                    ));
                }
            }
        }
    }
    Ok(())
}

fn canonical_partition_key(table: &HostTableDef, mode: &HostLayoutMode) -> Vec<Vec<String>> {
    let mut parts: Vec<Vec<String>> = match mode {
        HostLayoutMode::Aos => {
            vec![table.fields.iter().map(|f| f.name.clone()).collect()]
        }
        HostLayoutMode::Soa => table
            .fields
            .iter()
            .map(|f| vec![f.name.clone()])
            .collect(),
        HostLayoutMode::AoSoA8Interleaved => vec![vec!["__aosoa8__".to_string()]],
        HostLayoutMode::Groups(gs) => gs.iter().map(|g| g.fields.clone()).collect(),
    };
    for p in &mut parts {
        p.sort();
    }
    parts.sort();
    parts
}

pub fn synthesize_candidate_host_schedules(spec: &HostSpecModule) -> Vec<HostScheduleDef> {
    if !spec.has_primary_table()
        || (spec.protocol.is_none()
            && spec
                .single_owner
                .as_ref()
                .is_some_and(|so| !so.has_target_table()))
    {
        return vec![HostScheduleDef::default_for_spec(spec)];
    }
    let tname = &spec.table.name;
    let prefix = &spec.name;
    let mut out: Vec<HostScheduleDef> = Vec::new();
    let mut seen_keys: Vec<Vec<Vec<String>>> = Vec::new();

    let mut push_unique = |cand: HostScheduleDef| {
        if validate_host_spec_and_schedule(spec, Some(&cand)).is_ok() {
            let key = canonical_partition_key(&spec.table, &cand.mode);
            if !seen_keys.contains(&key) {
                seen_keys.push(key);
                out.push(cand);
            }
        }
    };

    push_unique(HostScheduleDef {
        name: format!("{prefix}_aos"),
        table_name: tname.clone(),
        mode: HostLayoutMode::Aos,
        proc_schedules: Vec::new(),
    });
    push_unique(HostScheduleDef {
        name: format!("{prefix}_soa"),
        table_name: tname.clone(),
        mode: HostLayoutMode::Soa,
        proc_schedules: Vec::new(),
    });

    let mut hot_fields = Vec::new();
    let mut cold_fields = Vec::new();
    for f in &spec.table.fields {
        if f.class == "cold" {
            cold_fields.push(f.name.clone());
        } else {
            hot_fields.push(f.name.clone());
        }
    }
    if !hot_fields.is_empty() && !cold_fields.is_empty() {
        push_unique(HostScheduleDef {
            name: format!("{prefix}_hot_cold_2way"),
            table_name: tname.clone(),
            mode: HostLayoutMode::Groups(vec![
                HostColumnGroup {
                    name: "g_hot".to_string(),
                    fields: hot_fields.clone(),
                },
                HostColumnGroup {
                    name: "g_cold".to_string(),
                    fields: cold_fields.clone(),
                },
            ]),
            proc_schedules: Vec::new(),
        });

        if hot_fields.len() >= 2 || cold_fields.len() >= 2 {
            let mut gs = Vec::new();
            for hf in &hot_fields {
                gs.push(HostColumnGroup {
                    name: format!("g_{hf}"),
                    fields: vec![hf.clone()],
                });
            }
            gs.push(HostColumnGroup {
                name: "g_cold".to_string(),
                fields: cold_fields.clone(),
            });
            push_unique(HostScheduleDef {
                name: format!("{prefix}_hot_soa_cold_packed"),
                table_name: tname.clone(),
                mode: HostLayoutMode::Groups(gs),
                proc_schedules: Vec::new(),
            });
        }
    }

    let mut sig_clusters: BTreeMap<(u64, u64, bool), Vec<String>> = BTreeMap::new();
    for f in &spec.table.fields {
        let mut rmask = 0u64;
        let mut wmask = 0u64;
        let is_arr = matches!(f.ty, HostFieldTy::Array { .. });
        if let Some(so) = &spec.single_owner {
            let mut bit = 0usize;
            for p in &so.passes {
                if bit >= 63 {
                    break;
                }
                if p.reads.contains(&f.name) {
                    rmask |= 1u64 << bit;
                }
                if p.writes.contains(&f.name) {
                    wmask |= 1u64 << bit;
                }
                bit += 1;
            }
            for pr in &so.procs {
                if bit >= 63 {
                    break;
                }
                if pr.reads.contains(&f.name) {
                    rmask |= 1u64 << bit;
                }
                if pr.writes.contains(&f.name) {
                    wmask |= 1u64 << bit;
                }
                bit += 1;
            }
        } else if let Some(proto) = &spec.protocol {
            for (si, st) in proto.steps.iter().enumerate().take(63) {
                if st.reads.contains(&f.name) {
                    rmask |= 1u64 << si;
                }
                if st.writes.contains(&f.name) {
                    wmask |= 1u64 << si;
                }
            }
        }
        sig_clusters
            .entry((rmask, wmask, is_arr))
            .or_default()
            .push(f.name.clone());
    }

    let mut ordered_clusters: Vec<Vec<String>> = Vec::new();
    for f in &spec.table.fields {
        if ordered_clusters.iter().any(|c| c.contains(&f.name)) {
            continue;
        }
        for cluster in sig_clusters.values() {
            if cluster.contains(&f.name) {
                ordered_clusters.push(cluster.clone());
                break;
            }
        }
    }

    let pass_groups: Vec<HostColumnGroup> = ordered_clusters
        .iter()
        .enumerate()
        .map(|(gi, cols)| HostColumnGroup {
            name: if cols.len() == 1 {
                format!("g_{}", cols[0])
            } else {
                format!("g_cluster_{gi}")
            },
            fields: cols.clone(),
        })
        .collect();
    push_unique(HostScheduleDef {
        name: format!("{prefix}_pass_clusters"),
        table_name: tname.clone(),
        mode: HostLayoutMode::Groups(pass_groups),
        proc_schedules: Vec::new(),
    });

    if let Some(so) = &spec.single_owner {
        let primary_reads: Option<(&str, &[String])> = if let Some(fp) = so.passes.first() {
            Some((fp.name.as_str(), fp.reads.as_slice()))
        } else {
            so.procs
                .first()
                .map(|fpr| (fpr.name.as_str(), fpr.reads.as_slice()))
        };
        if let Some((pname, pr_reads)) = primary_reads {
            if pr_reads.len() >= 2 && pr_reads.len() < spec.table.fields.len() {
                let rset: Vec<String> = pr_reads.to_vec();
                let mut fused_groups = vec![HostColumnGroup {
                    name: format!("g_{pname}_reads"),
                    fields: rset.clone(),
                }];
                for (gi, cols) in ordered_clusters.iter().enumerate() {
                    let rem: Vec<String> = cols
                        .iter()
                        .filter(|c| !rset.contains(c))
                        .cloned()
                        .collect();
                    if !rem.is_empty() {
                        fused_groups.push(HostColumnGroup {
                            name: if rem.len() == 1 {
                                format!("g_{}", rem[0])
                            } else {
                                format!("g_rem_{gi}")
                            },
                            fields: rem,
                        });
                    }
                }
                push_unique(HostScheduleDef {
                    name: format!("{prefix}_primary_read_fused"),
                    table_name: tname.clone(),
                    mode: HostLayoutMode::Groups(fused_groups),
                    proc_schedules: Vec::new(),
                });
            }
        }
    }

    out
}

/// Synthesizes Stage-2 `(proc_schedule ...)` loop unrolling & vectorization candidates on top of
/// the winning Stage-1 physical memory layout `base_winner`.
pub fn synthesize_proc_loop_schedule_variants(
    spec: &HostSpecModule,
    base_winner: &HostScheduleDef,
) -> Vec<HostScheduleDef> {
    let Some(so) = &spec.single_owner else {
        return Vec::new();
    };
    let loop_procs: Vec<(&HostProcDef, bool, bool)> = so
        .procs
        .iter()
        .filter_map(|p| {
            let (has_for, has_early_ret, has_carried) = p.loop_profile();
            if has_for {
                Some((p, has_early_ret, has_carried))
            } else {
                None
            }
        })
        .collect();
    if loop_procs.is_empty() {
        return Vec::new();
    }

    let mut variants = Vec::new();

    // Variant A: Moderate 2x ILP unroll with compiler vectorization
    variants.push(HostScheduleDef {
        name: format!("{}_u2_auto", base_winner.name),
        table_name: base_winner.table_name.clone(),
        mode: base_winner.mode.clone(),
        proc_schedules: loop_procs
            .iter()
            .map(|(p, _, _)| HostProcSchedule {
                proc_name: p.name.clone(),
                unroll: 2,
                vectorize: ProcVectorizeMode::Auto,
            })
            .collect(),
    });

    // Variant B: Split-strategy — 4x forced SIMD interleave on data-parallel bulk loops,
    // 4x auto-ILP on serial/scatter loops, and 4x scalar unroll on early-return search loops
    variants.push(HostScheduleDef {
        name: format!("{}_u4_split_simd", base_winner.name),
        table_name: base_winner.table_name.clone(),
        mode: base_winner.mode.clone(),
        proc_schedules: loop_procs
            .iter()
            .map(|(p, early_ret, carried)| HostProcSchedule {
                proc_name: p.name.clone(),
                unroll: 4,
                vectorize: if *early_ret {
                    ProcVectorizeMode::Off
                } else if *carried {
                    ProcVectorizeMode::Auto
                } else {
                    ProcVectorizeMode::Force
                },
            })
            .collect(),
    });

    // Variant C: Aggressive 8x ILP unroll on bulk/scatter loops + compact 2x scalar on early-return search loops
    variants.push(HostScheduleDef {
        name: format!("{}_u8_ilp", base_winner.name),
        table_name: base_winner.table_name.clone(),
        mode: base_winner.mode.clone(),
        proc_schedules: loop_procs
            .iter()
            .map(|(p, early_ret, _)| HostProcSchedule {
                proc_name: p.name.clone(),
                unroll: if *early_ret { 2 } else { 8 },
                vectorize: if *early_ret {
                    ProcVectorizeMode::Off
                } else {
                    ProcVectorizeMode::Auto
                },
            })
            .collect(),
    });

    variants
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_spec_coexistence_domains_bridges_match_and_includes() {
        let dir = std::env::temp_dir().join(format!("erminea_host_stepb_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("defs.sexp"),
            r#"
            (enum State Idle Active)
            (bitflags Flags Dirty Ready)
            "#,
        )
        .unwrap();
        let spec_path = dir.join("app.host.sexp");
        fs::write(
            &spec_path,
            r#"
            (host_spec app
              (include "defs.sexp")
              (table Rings
                (cap 4)
                (field st u8 (enum State))
                (field fl u16 (bitflags Flags))
                (field val f32))
              (table Items
                (cap dynamic)
                (field kind u8 (enum State))
                (field score i32))
              (context rt (forbid alloc lock syscall))
              (kernel_bridge "bundle_rt.h" (kernel render (val)))
              (protocol RingProto
                (target Rings)
                (states Free Busy)
                (init Free)
                (step push (ctx rt) (from Free) (to Busy) (write val)))
              (single_owner
                (target Items)
                (proc score_step
                  (ctx rt)
                  (read kind)
                  (write score)
                  (params (i u32))
                  (returns i32)
                  (let k u8 (at kind i))
                  (match k
                    (State_Idle
                      (set_col score i (abs (clamp -5 -10 10)))
                      (return (let ((a (to_i32 3))) { let b = a + 4 in b })))
                    (State_Active
                      (return (let ((idx 0)) (at score idx))))
                    (else
                      (return 0))))))
            "#,
        )
        .unwrap();
        let spec = load_host_spec_from_path(&spec_path).expect("load host spec with includes");
        validate_host_spec_and_schedule(&spec, None).expect("validate coexisting proto + single_owner");
        assert_eq!(spec.extra_tables.len(), 1);
        assert_eq!(spec.domains.len(), 2);
        assert_eq!(spec.kernel_bridges.len(), 1);
        assert_eq!(spec.kernel_bridges[0].kernel_name, "render");
        assert!(spec.find_table("Items").is_some());

        let sched_path = dir.join("app.hsched.sexp");
        fs::write(dir.join("mode.sexp"), "(layout Items (mode soa))\n").unwrap();
        fs::write(
            &sched_path,
            "(host_schedule app_sched (include \"mode.sexp\"))\n",
        )
        .unwrap();
        let sched = load_host_schedule_from_path(&sched_path).expect("load host sched with include");
        validate_host_spec_and_schedule(&spec, Some(&sched)).expect("validate sched targeting extra table");

        // Duplicate match pattern must fail with line:col span
        let dup_match = r#"
        (host_spec bad
          (table T (cap 4) (field k u8))
          (context rt (forbid alloc))
          (single_owner (target T)
            (proc p (ctx rt) (read k) (params (i u32)) (returns u32)
              (match (at k i) (1 (return 1)) (0x1 (return 2))))))
        "#;
        let err = load_host_spec_sexp(dup_match).expect_err("dup match pat must fail");
        assert!(err.contains("duplicate `match` pattern") && err.contains(':'), "got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_owner_and_protocol_includes_and_cycle_detection() {
        let dir = std::env::temp_dir().join(format!("erminea_nested_inc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let parts = dir.join("parts");
        fs::create_dir_all(&parts).unwrap();

        fs::write(
            parts.join("01_helpers.ermn"),
            r#"
            (const BASE_BONUS i32 7)
            (proc helper_add
              (ctx rt)
              (params (x i32))
              (returns i32)
              (requires { x >= 0 && x <= 1000 })
              (ensures { result == x + BASE_BONUS })
              (return { x + BASE_BONUS }))
            "#,
        )
        .unwrap();
        fs::write(
            parts.join("02_main.ermn"),
            r#"
            (proc main_call
              (ctx rt)
              (read score)
              (params (i u32))
              (returns i32)
              (requires { i < table_cap && score[i] >= 0 && score[i] <= 1000 })
              (return { helper_add(score[i]) }))
            "#,
        )
        .unwrap();
        fs::write(
            parts.join("proto_body.ermn"),
            r#"
            (states Free Busy)
            (init Free)
            (step push (ctx rt) (from Free) (to Busy) (write val))
            "#,
        )
        .unwrap();

        let spec_path = dir.join("app.host.ermn");
        fs::write(
            &spec_path,
            r#"
            (host_spec app
              (table Rings (cap 4) (field val f32))
              (table Items (cap dynamic) (field score i32))
              (context rt (forbid alloc lock syscall))
              (protocol RingProto
                (target Rings)
                (include "parts/proto_body.ermn"))
              (single_owner
                (target Items)
                (include "parts/01_helpers.ermn")
                (include "parts/02_main.ermn")))
            "#,
        )
        .unwrap();

        let spec = load_host_spec_from_path(&spec_path).expect("load nested includes");
        validate_host_spec_and_schedule(&spec, None).expect("validate nested includes");
        assert_eq!(spec.single_owner.as_ref().unwrap().procs.len(), 2);
        assert_eq!(spec.protocol.as_ref().unwrap().steps.len(), 1);

        // Error in included single_owner part reports origin label
        fs::write(parts.join("02_main.ermn"), "(bogus_clause 1)\n").unwrap();
        let err = load_host_spec_from_path(&spec_path).expect_err("invalid included clause");
        assert!(err.contains("in included `parts/02_main.ermn`"), "got: {err}");

        // Cycle inside single_owner include is rejected
        fs::write(
            parts.join("02_main.ermn"),
            "(include \"../app.host.ermn\")\n",
        )
        .unwrap();
        let cyc = load_host_spec_from_path(&spec_path).expect_err("cyclic nested include");
        assert!(cyc.contains("cyclic `(include"), "got: {cyc}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stateless_host_spec_and_layoutless_proc_schedule() {
        let spec_src = r#"
        (host_spec stateless_parsers
          (const DIGIT_ZERO u8 '0')
          (context pure_parse (forbid alloc lock syscall))
          (single_owner
            (proc is_ascii_digit
              (ctx pure_parse)
              (params (b u8))
              (returns u8)
              (ensures { result <= 1 })
              (return { if b >= DIGIT_ZERO && b <= '9' { 1 } else { 0 } }))
            (proc count_digits
              (ctx pure_parse)
              (params (s (slice u8 len)) (len u32))
              (returns u32)
              (requires { len <= 1024 })
              (ensures { result <= len })
              (var cnt u32 0)
              (for i 0 len
                (invariant { cnt <= i })
                (when { is_ascii_digit(s[i]) == 1 }
                  (set_var cnt { cnt + 1 })))
              (return cnt))))
        "#;
        let spec = load_host_spec_sexp(spec_src).expect("parse stateless host_spec");
        assert!(!spec.has_primary_table());
        assert!(!spec.single_owner.as_ref().unwrap().has_target_table());
        validate_host_spec_and_schedule(&spec, None).expect("validate stateless without schedule");

        let sched_src = r#"
        (host_schedule stateless_parsers_tuned
          (proc_schedule count_digits (unroll 4) (vectorize off)))
        "#;
        let sched = load_host_schedule_sexp(sched_src).expect("parse layout-less host_schedule");
        assert!(sched.table_name.is_empty());
        validate_host_spec_and_schedule(&spec, Some(&sched))
            .expect("validate stateless with proc_schedule");
        let roundtrip = load_host_schedule_sexp(&sched.to_sexp_string()).expect("roundtrip sexp");
        assert_eq!(roundtrip, sched);

        let bad_cap = r#"
        (host_spec bad_stateless
          (context pure_parse (forbid alloc))
          (single_owner
            (proc p (ctx pure_parse) (returns u32) (return table_cap))))
        "#;
        let err = load_host_spec_sexp(bad_cap).expect_err("table_cap in stateless must error");
        assert!(err.contains("table_cap"), "got: {err}");
    }
}
