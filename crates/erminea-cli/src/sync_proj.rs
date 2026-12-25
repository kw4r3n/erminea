//! Declarative `erminea.ermn` project manifest loader & idempotent `erminea sync` runner.
//!
//! Uses pure S-expressions parsed via `erminea_spec::parse_sexp_single` (zero external crates).

use crate::bundle::{emit_bundle_to_dir, BundleEmitOptions};
use crate::check::{check_paths_report, discover_companion_host_schedule};
use crate::{
    emit_cli_error, emit_host_wasm_artifacts, generate_host_wasm_loader_mjs, host_layout_label,
    load_and_prove_host_for_emit, next_tmp_seq, reject_source_output_path,
};
use erminea_ir::{host_proto_c, probe_mlir_toolchain};
use erminea_judge::host_autotune::{autotune_host_with_options, HostAutotuneOptions};
use erminea_spec::host_proto::{
    load_host_spec_from_path, validate_host_spec_and_schedule,
};
use erminea_spec::json::{to_json_pretty, JsonValue};
use erminea_spec::sexp::Sexp;
use erminea_spec::{json_val, parse_sexp_single, parse_spec_sexp_from_path};
use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const MANIFEST_FILENAME: &str = "erminea.ermn";
const EMBEDDED_ERMINEA_RT_H: &str = include_str!("../../../host/c/erminea_rt.h");

#[derive(Debug, Clone)]
pub struct ProjectManifest {
    pub name: String,
    pub manifest_path: PathBuf,
    pub base_dir: PathBuf,
    pub forbid_assumed: bool,
    pub no_probe: bool,
    pub targets: Vec<ManifestTarget>,
}

#[derive(Debug, Clone)]
pub enum ManifestTarget {
    ActionsC(ActionsCTarget),
    HostC(HostCTarget),
    HostWasm(HostWasmTarget),
    CtrlC(CtrlCTarget),
    LensC(LensCTarget),
    Model(ModelTarget),
    UmbrellaC(UmbrellaCTarget),
    Bundle(BundleTarget),
}

#[derive(Debug, Clone)]
pub struct ActionsCTarget {
    pub spec: String,
    pub out: String,
}

#[derive(Debug, Clone)]
pub struct HostAutotuneSpec {
    pub trials: usize,
    pub loop_tune: bool,
    pub build_cmd: Option<String>,
    pub bench_cmd: Option<String>,
    pub metric_keys: Vec<String>,
}

impl Default for HostAutotuneSpec {
    fn default() -> Self {
        Self {
            trials: 5,
            loop_tune: true,
            build_cmd: None,
            bench_cmd: None,
            metric_keys: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HostCTarget {
    pub spec: String,
    pub out: String,
    pub sched: Option<String>,
    pub autotune: Option<HostAutotuneSpec>,
}

#[derive(Debug, Clone)]
pub struct HostWasmTarget {
    pub spec: String,
    pub out: String,
    pub sched: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CtrlCTarget {
    pub ctrl: String,
    pub out: String,
}

#[derive(Debug, Clone)]
pub struct LensCTarget {
    pub lens: String,
    pub out: String,
}

#[derive(Debug, Clone)]
pub struct ModelTarget {
    pub model: String,
    pub out: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UmbrellaCTarget {
    pub out: String,
    pub includes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct BundleHostSoSpec {
    pub sources: Vec<String>,
    pub out: String,
    pub cflags: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct BundleTarget {
    pub spec: String,
    pub c_dir: Option<String>,
    pub web_dir: Option<String>,
    pub sweep_caps: Vec<usize>,
    /// `None` means "use portable default (`x86-64-v3` on `x86_64`, omit `-march` elsewhere)".
    /// `Some(None)` means explicit `(cpu_arch "none")`.
    /// `Some(Some(arch))` means explicit `(cpu_arch "<arch>")`.
    pub cpu_arch: Option<Option<String>>,
    pub host_so: Option<BundleHostSoSpec>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SyncOptions {
    pub check_only: bool,
    pub autotune: bool,
    pub forbid_assumed: bool,
    pub no_probe: bool,
    pub forbid_shell_exec: bool,
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn parse_bool(node: &Sexp, ctx: &str) -> Result<bool, String> {
    match node.as_atom()? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(node.err(format!("expected `true` or `false` for `{ctx}`, got `{other}`"))),
    }
}

fn parse_nonempty_str(node: &Sexp, ctx: &str) -> Result<String, String> {
    let s = node.as_atom()?;
    if s.is_empty() {
        return Err(node.err(format!("`{ctx}` cannot be empty")));
    }
    Ok(s.to_string())
}

fn parse_str_list(items: &[Sexp], ctx: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_nonempty_str(item, ctx)?);
    }
    Ok(out)
}

fn reject_spec_sched_path(path_str: &str) -> Result<(), String> {
    if let Some(fname) = Path::new(path_str).file_name().and_then(|s| s.to_str()) {
        if fname.to_ascii_lowercase().contains(".spec.") {
            return Err(format!("refusing to use spec file `{path_str}` as schedule output"));
        }
    }
    Ok(())
}

fn resolve_rel(base_dir: &Path, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    }
}

pub fn resolve_manifest_path(path_arg: &Path) -> Result<PathBuf, String> {
    if path_arg.is_dir() {
        let cand = path_arg.join(MANIFEST_FILENAME);
        if !cand.is_file() {
            return Err(format!(
                "manifest `{}` not found (run `erminea init --embed` to create one)",
                cand.display()
            ));
        }
        Ok(cand)
    } else if path_arg.is_file() {
        Ok(path_arg.to_path_buf())
    } else {
        Err(format!("path `{}` does not exist", path_arg.display()))
    }
}

pub fn is_manifest_file(path: &Path) -> bool {
    if path.file_name().and_then(|s| s.to_str()) == Some(MANIFEST_FILENAME) {
        return true;
    }
    let Ok(src) = fs::read_to_string(path) else {
        return false;
    };
    parse_sexp_single(&src)
        .ok()
        .and_then(|r| r.as_list().ok()?.first()?.as_atom().ok().map(str::to_string))
        .as_deref()
        == Some("erminea_project")
}

pub fn load_project_manifest(manifest_path: &Path) -> Result<ProjectManifest, String> {
    let src = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read `{}`: {e}", manifest_path.display()))?;
    let root = parse_sexp_single(&src)
        .map_err(|e| format!("in `{}`: {e}", manifest_path.display()))?;
    let body = root
        .expect_tagged_list("erminea_project")
        .map_err(|e| format!("in `{}`: {e}", manifest_path.display()))?;
    let Some(name_node) = body.first() else {
        return Err(format!(
            "in `{}`: expected `(erminea_project <name> ...)`",
            manifest_path.display()
        ));
    };
    let name = parse_nonempty_str(name_node, "project name")
        .map_err(|e| format!("in `{}`: {e}", manifest_path.display()))?;

    let base_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let mut forbid_assumed = false;
    let mut no_probe = false;
    let mut targets = Vec::new();
    let mut seen_outputs: BTreeSet<PathBuf> = BTreeSet::new();

    let mut register_output = |raw_out: &str, node: &Sexp| -> Result<(), String> {
        reject_source_output_path(raw_out)
            .map_err(|e| node.err(format!("invalid output path: {e}")))?;
        let resolved = resolve_rel(&base_dir, raw_out);
        if !seen_outputs.insert(resolved) {
            return Err(node.err(format!("duplicate output path `{raw_out}` in manifest")));
        }
        Ok(())
    };

    for clause in &body[1..] {
        let items = clause
            .as_list()
            .map_err(|e| format!("in `{}`: {e}", manifest_path.display()))?;
        let Some(tag_node) = items.first() else {
            return Err(format!(
                "in `{}`: {}",
                manifest_path.display(),
                clause.err("empty manifest clause")
            ));
        };
        let tag = tag_node
            .as_atom()
            .map_err(|e| format!("in `{}`: {e}", manifest_path.display()))?;
        let args = &items[1..];
        let parsed = match tag {
            "forbid_assumed" => {
                if args.len() != 1 {
                    return Err(clause.err("expected `(forbid_assumed true|false)`"));
                }
                forbid_assumed = parse_bool(&args[0], "forbid_assumed")?;
                continue;
            }
            "no_probe" => {
                if args.len() != 1 {
                    return Err(clause.err("expected `(no_probe true|false)`"));
                }
                no_probe = parse_bool(&args[0], "no_probe")?;
                continue;
            }
            "actions_c" => {
                let t = parse_actions_c_target(clause, args)?;
                register_output(&t.out, clause)?;
                ManifestTarget::ActionsC(t)
            }
            "host_c" => {
                let t = parse_host_c_target(clause, args)?;
                register_output(&t.out, clause)?;
                if let Some(ref sp) = t.sched {
                    reject_spec_sched_path(sp).map_err(|e| clause.err(e))?;
                }
                ManifestTarget::HostC(t)
            }
            "host_wasm" => {
                let t = parse_host_wasm_target(clause, args)?;
                register_output(&t.out, clause)?;
                ManifestTarget::HostWasm(t)
            }
            "ctrl_c" => {
                let t = parse_ctrl_c_target(clause, args)?;
                register_output(&t.out, clause)?;
                ManifestTarget::CtrlC(t)
            }
            "lens_c" => {
                let t = parse_lens_c_target(clause, args)?;
                register_output(&t.out, clause)?;
                ManifestTarget::LensC(t)
            }
            "model" | "model_c" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(clause.err(
                        "expected `(model \"<path.model.ermn>\" [(out \"<hdr.h>\")])`",
                    ));
                }
                let model = parse_nonempty_str(&args[0], "model")?;
                let out = if args.len() == 2 {
                    let ol = args[1].expect_tagged_list("out")?;
                    if ol.len() != 1 {
                        return Err(args[1].err("expected `(out \"<hdr.h>\")`"));
                    }
                    let op = parse_nonempty_str(&ol[0], "out")?;
                    register_output(&op, clause)?;
                    Some(op)
                } else {
                    if tag == "model_c" {
                        return Err(clause.err("`model_c` requires `(out \"<hdr.h>\")`"));
                    }
                    None
                };
                ManifestTarget::Model(ModelTarget { model, out })
            }
            "umbrella_c" => {
                let t = parse_umbrella_c_target(clause, args)?;
                register_output(&t.out, clause)?;
                ManifestTarget::UmbrellaC(t)
            }
            "bundle" => {
                let t = parse_bundle_target(clause, args)?;
                if let Some(ref hso) = t.host_so {
                    register_output(&hso.out, clause)?;
                }
                ManifestTarget::Bundle(t)
            }
            other => {
                return Err(format!(
                    "in `{}`: {}",
                    manifest_path.display(),
                    clause.err(format!("unknown manifest clause `{other}`"))
                ));
            }
        };
        targets.push(parsed);
    }

    if targets.is_empty() {
        return Err(format!(
            "in `{}`: manifest declares no targets",
            manifest_path.display()
        ));
    }

    Ok(ProjectManifest {
        name,
        manifest_path: manifest_path.to_path_buf(),
        base_dir,
        forbid_assumed,
        no_probe,
        targets,
    })
}

fn parse_autotune_spec(node: &Sexp, args: &[Sexp]) -> Result<HostAutotuneSpec, String> {
    let mut cfg = HostAutotuneSpec::default();
    for sub in args {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(autotune ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "trials" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(trials <1..31>)`"));
                }
                let raw = rest[0].as_atom()?;
                let n: usize = raw
                    .parse()
                    .map_err(|_| rest[0].err(format!("invalid `trials` integer `{raw}`")))?;
                if !(1..=31).contains(&n) {
                    return Err(rest[0].err(format!("`trials` ({n}) must be in [1, 31]")));
                }
                cfg.trials = n;
            }
            "loop_tune" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(loop_tune true|false)`"));
                }
                cfg.loop_tune = parse_bool(&rest[0], "loop_tune")?;
            }
            "build_cmd" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(build_cmd \"<cmd>\")`"));
                }
                cfg.build_cmd = Some(parse_nonempty_str(&rest[0], "build_cmd")?);
            }
            "bench_cmd" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(bench_cmd \"<cmd>\")`"));
                }
                cfg.bench_cmd = Some(parse_nonempty_str(&rest[0], "bench_cmd")?);
            }
            "metric" => {
                if rest.is_empty() {
                    return Err(sub.err("`(metric ...)` requires at least one key"));
                }
                cfg.metric_keys = parse_str_list(rest, "metric")?;
            }
            other => return Err(sub.err(format!("unknown `(autotune ...)` clause `{other}`"))),
        }
    }
    if cfg.bench_cmd.is_some() && cfg.metric_keys.is_empty() {
        return Err(node.err("`(autotune ...)` with `bench_cmd` requires `(metric ...)`"));
    }
    Ok(cfg)
}

fn parse_actions_c_target(node: &Sexp, args: &[Sexp]) -> Result<ActionsCTarget, String> {
    let Some(spec_node) = args.first() else {
        return Err(node.err("expected `(actions_c \"<spec>\" (out \"<hdr>\"))`"));
    };
    let spec = parse_nonempty_str(spec_node, "actions_c spec")?;
    let mut out = None;
    for sub in &args[1..] {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(actions_c ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<path>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            other => return Err(sub.err(format!("unknown `(actions_c ...)` clause `{other}`"))),
        }
    }
    let out = out.ok_or_else(|| node.err("`(actions_c ...)` requires `(out \"<hdr>\")`"))?;
    Ok(ActionsCTarget { spec, out })
}

fn parse_host_c_target(node: &Sexp, args: &[Sexp]) -> Result<HostCTarget, String> {
    let Some(spec_node) = args.first() else {
        return Err(node.err("expected `(host_c \"<spec>\" (out \"<hdr>\") ...)`"));
    };
    let spec = parse_nonempty_str(spec_node, "host_c spec")?;
    let mut out = None;
    let mut sched = None;
    let mut autotune = None;
    for sub in &args[1..] {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(host_c ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<path>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            "sched" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(sched \"<path>\")`"));
                }
                sched = Some(parse_nonempty_str(&rest[0], "sched")?);
            }
            "autotune" => {
                autotune = Some(parse_autotune_spec(sub, rest)?);
            }
            other => return Err(sub.err(format!("unknown `(host_c ...)` clause `{other}`"))),
        }
    }
    let out = out.ok_or_else(|| node.err("`(host_c ...)` requires `(out \"<hdr>\")`"))?;
    Ok(HostCTarget {
        spec,
        out,
        sched,
        autotune,
    })
}

fn parse_host_wasm_target(node: &Sexp, args: &[Sexp]) -> Result<HostWasmTarget, String> {
    let Some(spec_node) = args.first() else {
        return Err(node.err("expected `(host_wasm \"<spec>\" (out \"<wasm>\") ...)`"));
    };
    let spec = parse_nonempty_str(spec_node, "host_wasm spec")?;
    let mut out = None;
    let mut sched = None;
    for sub in &args[1..] {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(host_wasm ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<path>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            "sched" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(sched \"<path>\")`"));
                }
                sched = Some(parse_nonempty_str(&rest[0], "sched")?);
            }
            other => return Err(sub.err(format!("unknown `(host_wasm ...)` clause `{other}`"))),
        }
    }
    let out = out.ok_or_else(|| node.err("`(host_wasm ...)` requires `(out \"<wasm>\")`"))?;
    Ok(HostWasmTarget { spec, out, sched })
}

fn parse_ctrl_c_target(node: &Sexp, args: &[Sexp]) -> Result<CtrlCTarget, String> {
    let Some(ctrl_node) = args.first() else {
        return Err(node.err("expected `(ctrl_c \"<ctrl>\" (out \"<hdr>\"))`"));
    };
    let ctrl = parse_nonempty_str(ctrl_node, "ctrl_c source")?;
    let mut out = None;
    for sub in &args[1..] {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(ctrl_c ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<path>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            other => return Err(sub.err(format!("unknown `(ctrl_c ...)` clause `{other}`"))),
        }
    }
    let out = out.ok_or_else(|| node.err("`(ctrl_c ...)` requires `(out \"<hdr>\")`"))?;
    Ok(CtrlCTarget { ctrl, out })
}

fn parse_lens_c_target(node: &Sexp, args: &[Sexp]) -> Result<LensCTarget, String> {
    let Some(lens_node) = args.first() else {
        return Err(node.err("expected `(lens_c \"<lens>\" (out \"<hdr>\"))`"));
    };
    let lens = parse_nonempty_str(lens_node, "lens_c source")?;
    let mut out = None;
    for sub in &args[1..] {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(lens_c ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<path>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            other => return Err(sub.err(format!("unknown `(lens_c ...)` clause `{other}`"))),
        }
    }
    let out = out.ok_or_else(|| node.err("`(lens_c ...)` requires `(out \"<hdr>\")`"))?;
    Ok(LensCTarget { lens, out })
}

fn parse_umbrella_c_target(node: &Sexp, args: &[Sexp]) -> Result<UmbrellaCTarget, String> {
    let mut out = None;
    let mut includes = Vec::new();
    for sub in args {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(umbrella_c ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<path>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            "include" => {
                if rest.is_empty() {
                    return Err(sub.err("`(include ...)` requires at least one header"));
                }
                includes.extend(parse_str_list(rest, "include")?);
            }
            other => return Err(sub.err(format!("unknown `(umbrella_c ...)` clause `{other}`"))),
        }
    }
    let out = out.ok_or_else(|| node.err("`(umbrella_c ...)` requires `(out \"<hdr>\")`"))?;
    if includes.is_empty() {
        return Err(node.err("`(umbrella_c ...)` requires `(include \"...\" ...)`"));
    }
    Ok(UmbrellaCTarget { out, includes })
}

fn parse_bundle_host_so(node: &Sexp, args: &[Sexp]) -> Result<BundleHostSoSpec, String> {
    let mut sources = Vec::new();
    let mut out = None;
    let mut cflags = Vec::new();
    for sub in args {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(host_so ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "sources" => {
                if rest.is_empty() {
                    return Err(sub.err("`(sources ...)` requires at least one C source file"));
                }
                sources.extend(parse_str_list(rest, "sources")?);
            }
            "out" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(out \"<lib.so>\")`"));
                }
                out = Some(parse_nonempty_str(&rest[0], "out")?);
            }
            "cflags" => {
                cflags.extend(parse_str_list(rest, "cflags")?);
            }
            other => return Err(sub.err(format!("unknown `(host_so ...)` clause `{other}`"))),
        }
    }
    if sources.is_empty() {
        return Err(node.err("`(host_so ...)` requires `(sources \"...\" ...)`"));
    }
    let out = out.ok_or_else(|| node.err("`(host_so ...)` requires `(out \"<lib.so>\")`"))?;
    Ok(BundleHostSoSpec {
        sources,
        out,
        cflags,
    })
}

fn parse_bundle_target(node: &Sexp, args: &[Sexp]) -> Result<BundleTarget, String> {
    let Some(spec_node) = args.first() else {
        return Err(node.err("expected `(bundle \"<spec.sexp>\" ...)`"));
    };
    let spec = parse_nonempty_str(spec_node, "bundle spec")?;
    let mut c_dir = None;
    let mut web_dir = None;
    let mut sweep_caps = vec![64usize, 256, 1024, 4096];
    let mut cpu_arch = None;
    let mut host_so = None;

    for sub in &args[1..] {
        let items = sub.as_list()?;
        let Some(head) = items.first() else {
            return Err(sub.err("empty `(bundle ...)` clause"));
        };
        let rest = &items[1..];
        match head.as_atom()? {
            "c_dir" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(c_dir \"<dir>\")`"));
                }
                c_dir = Some(parse_nonempty_str(&rest[0], "c_dir")?);
            }
            "web_dir" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(web_dir \"<dir>\")`"));
                }
                web_dir = Some(parse_nonempty_str(&rest[0], "web_dir")?);
            }
            "sweep_capacities" => {
                if rest.is_empty() {
                    return Err(sub.err("`(sweep_capacities ...)` requires at least one integer"));
                }
                let mut caps = Vec::with_capacity(rest.len());
                for item in rest {
                    let raw = item.as_atom()?;
                    let n: usize = raw
                        .parse()
                        .map_err(|_| item.err(format!("invalid capacity `{raw}`")))?;
                    if n == 0 {
                        return Err(item.err("capacity must be > 0"));
                    }
                    caps.push(n);
                }
                sweep_caps = caps;
            }
            "cpu_arch" => {
                if rest.len() != 1 {
                    return Err(sub.err("expected `(cpu_arch \"<arch|none>\")`"));
                }
                let val = parse_nonempty_str(&rest[0], "cpu_arch")?;
                if val.starts_with('-') {
                    return Err(rest[0].err(format!("invalid `cpu_arch` value `{val}`")));
                }
                cpu_arch = Some(if val == "none" { None } else { Some(val) });
            }
            "host_so" => {
                host_so = Some(parse_bundle_host_so(sub, rest)?);
            }
            other => return Err(sub.err(format!("unknown `(bundle ...)` clause `{other}`"))),
        }
    }

    if c_dir.is_none() && web_dir.is_none() && host_so.is_none() {
        return Err(node.err("`(bundle ...)` requires at least one of `c_dir`, `web_dir`, or `host_so`"));
    }

    Ok(BundleTarget {
        spec,
        c_dir,
        web_dir,
        sweep_caps,
        cpu_arch,
        host_so,
    })
}

pub fn referenced_check_paths(manifest: &ProjectManifest) -> Vec<PathBuf> {
    let mut set = BTreeSet::new();
    for t in &manifest.targets {
        match t {
            ManifestTarget::ActionsC(a) => {
                set.insert(resolve_rel(&manifest.base_dir, &a.spec));
            }
            ManifestTarget::HostC(h) => {
                set.insert(resolve_rel(&manifest.base_dir, &h.spec));
            }
            ManifestTarget::HostWasm(w) => {
                set.insert(resolve_rel(&manifest.base_dir, &w.spec));
            }
            ManifestTarget::CtrlC(c) => {
                set.insert(resolve_rel(&manifest.base_dir, &c.ctrl));
            }
            ManifestTarget::LensC(l) => {
                set.insert(resolve_rel(&manifest.base_dir, &l.lens));
            }
            ManifestTarget::Model(m) => {
                set.insert(resolve_rel(&manifest.base_dir, &m.model));
            }
            ManifestTarget::Bundle(b) => {
                set.insert(resolve_rel(&manifest.base_dir, &b.spec));
            }
            ManifestTarget::UmbrellaC(_) => {}
        }
    }
    set.into_iter().collect()
}

fn default_bundle_cpu_arch() -> Option<&'static str> {
    if cfg!(target_arch = "x86_64") {
        Some("x86-64-v3")
    } else {
        None
    }
}

fn resolved_bundle_cpu_arch(target: &BundleTarget) -> Option<&str> {
    match &target.cpu_arch {
        Some(explicit) => explicit.as_deref(),
        None => default_bundle_cpu_arch(),
    }
}

fn header_guard_from_path(path: &str) -> String {
    let fname = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("erminea_umbrella.h");
    let mut out = String::with_capacity(fname.len() + 2);
    for ch in fname.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_uppercase());
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().next().unwrap().is_ascii_digit() {
        format!("ERMINEA_{out}")
    } else {
        out
    }
}

fn render_umbrella_header(out_path: &str, includes: &[String]) -> String {
    let guard = header_guard_from_path(out_path);
    let mut h = String::new();
    let _ = writeln!(h, "#ifndef {guard}");
    let _ = writeln!(h, "#define {guard}");
    for inc in includes {
        let _ = writeln!(h, "#include \"{inc}\"");
    }
    let _ = writeln!(h, "#endif");
    h
}

fn write_bytes_atomic_if_changed(path: &Path, data: &[u8]) -> Result<bool, String> {
    if let Ok(existing) = fs::read(path) {
        if existing == data {
            return Ok(false);
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory `{}`: {e}", parent.display()))?;
        }
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("erminea.out");
    let tmp = TempFileGuard(path.with_file_name(format!(
        ".{fname}.tmp.{}.{}",
        std::process::id(),
        next_tmp_seq()
    )));
    fs::write(&tmp.0, data)
        .map_err(|e| format!("failed to write temp file `{}`: {e}", tmp.0.display()))?;
    fs::rename(&tmp.0, path)
        .map_err(|e| format!("failed to replace `{}`: {e}", path.display()))?;
    Ok(true)
}

fn copy_file_atomic_if_changed(src: &Path, dst: &Path) -> Result<bool, String> {
    let bytes = fs::read(src)
        .map_err(|e| format!("failed to read `{}`: {e}", src.display()))?;
    write_bytes_atomic_if_changed(dst, &bytes)
}

fn check_file_matches_bytes(path: &Path, expected: &[u8], label: &str) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("missing {label} `{}` (run `erminea sync`)", path.display()));
    }
    let actual = fs::read(path)
        .map_err(|e| format!("failed to read {label} `{}`: {e}", path.display()))?;
    if actual != expected {
        return Err(format!(
            "stale {label} `{}` differs from spec output (run `erminea sync`)",
            path.display()
        ));
    }
    Ok(())
}

fn shell_quote_single(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

fn wrap_cmd_in_dir(base_dir: &Path, cmd: &str) -> String {
    let dir_s = base_dir.to_string_lossy();
    format!("cd {} && {cmd}", shell_quote_single(&dir_s))
}

fn resolve_host_sched_path(base_dir: &Path, spec_path: &Path, explicit: Option<&str>) -> Result<Option<PathBuf>, String> {
    if let Some(sp) = explicit {
        let p = resolve_rel(base_dir, sp);
        return Ok(Some(p));
    }
    Ok(discover_companion_host_schedule(spec_path))
}

fn sync_actions_c(
    base_dir: &Path,
    target: &ActionsCTarget,
    forbid_assumed: bool,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let spec_path = resolve_rel(base_dir, &target.spec);
    let out_path = resolve_rel(base_dir, &target.out);
    let spec_str = spec_path.to_string_lossy().into_owned();
    let empty_lock: [String; 0] = [];
    let locked_assumed = if forbid_assumed {
        Some(&empty_lock[..])
    } else {
        None
    };
    let (_spec, hdr, obligation_count, solver_ms) =
        crate::prove_and_emit_actions_c11(&spec_str, locked_assumed).map_err(|(msg, payload)| {
            if let Some(p) = payload {
                format!("{msg}: {}", to_json_pretty(&p))
            } else {
                msg
            }
        })?;
    if opts.check_only {
        check_file_matches_bytes(&out_path, hdr.as_bytes(), "actions C11 header")?;
        return Ok(json_val!({
            "kind": "actions_c",
            "spec": target.spec,
            "out": target.out,
            "status": "up_to_date",
            "obligations": obligation_count,
            "bitwuzla_ms": solver_ms,
        }));
    }
    let updated = write_bytes_atomic_if_changed(&out_path, hdr.as_bytes())?;
    Ok(json_val!({
        "kind": "actions_c",
        "spec": target.spec,
        "out": target.out,
        "status": if updated { "updated" } else { "unchanged" },
        "bytes": hdr.len(),
        "obligations": obligation_count,
        "bitwuzla_ms": solver_ms,
    }))
}

fn sync_host_c(
    base_dir: &Path,
    target: &HostCTarget,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let spec_path = resolve_rel(base_dir, &target.spec);
    let out_path = resolve_rel(base_dir, &target.out);
    let spec_str = spec_path.to_string_lossy().into_owned();
    let out_str = out_path.to_string_lossy().into_owned();
    let sched_opt = resolve_host_sched_path(base_dir, &spec_path, target.sched.as_deref())?;

    if opts.check_only {
        if let Some(ref sp) = sched_opt {
            if !sp.is_file() {
                return Err(format!(
                    "missing schedule `{}` for `{}` (run `erminea sync`)",
                    sp.display(),
                    target.spec
                ));
            }
        }
        let sched_str_opt = sched_opt.as_ref().map(|p| p.to_string_lossy().into_owned());
        let (spec, sched, rep) = load_and_prove_host_for_emit(&spec_str, sched_str_opt.as_deref())
            .map_err(|(msg, _)| msg)?;
        let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
        check_file_matches_bytes(&out_path, hdr.as_bytes(), "host C11 header")?;
        return Ok(json_val!({
            "kind": "host_c",
            "spec": target.spec,
            "out": target.out,
            "status": "up_to_date",
            "layout": host_layout_label(&spec, &sched),
            "bitwuzla_ms": rep.total_solver_ms,
        }));
    }

    let missing_sched_with_autotune = target.autotune.is_some()
        && sched_opt.as_ref().is_some_and(|p| !p.is_file());
    let should_autotune = missing_sched_with_autotune
        || (opts.autotune && (target.autotune.is_some() || target.sched.is_some()));

    if should_autotune {
        let cfg = target.autotune.clone().unwrap_or_default();
        if opts.forbid_shell_exec && (cfg.build_cmd.is_some() || cfg.bench_cmd.is_some()) {
            return Err("external `build_cmd`/`bench_cmd` execution is disabled by default in `erminea mcp`; start the server with `erminea mcp --allow-exec` to enable live-app shell commands".to_string());
        }
        let spec = load_host_spec_from_path(&spec_path)
            .map_err(|e| format!("in `{}`: {e}", spec_path.display()))?;
        validate_host_spec_and_schedule(&spec, None)
            .map_err(|e| format!("[REJECTED: STATIC CHECK] {e}"))?;
        let sched_out_str = sched_opt
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let wrapped_build = cfg.build_cmd.as_deref().map(|c| wrap_cmd_in_dir(base_dir, c));
        let wrapped_bench = cfg.bench_cmd.as_deref().map(|c| wrap_cmd_in_dir(base_dir, c));
        let at_opts = HostAutotuneOptions {
            trials: cfg.trials,
            loop_tune: cfg.loop_tune,
            out_sched_path: sched_out_str.as_deref(),
            header_out_path: Some(&out_str),
            build_cmd: wrapped_build.as_deref(),
            bench_cmd: wrapped_bench.as_deref(),
            metric_keys: &cfg.metric_keys,
        };
        let at_json = autotune_host_with_options(&spec, &at_opts)?;
        return Ok(json_val!({
            "kind": "host_c",
            "spec": target.spec,
            "out": target.out,
            "status": "autotuned",
            "autotune": at_json,
        }));
    }

    let sched_str_opt = sched_opt.as_ref().map(|p| p.to_string_lossy().into_owned());
    let (spec, sched, rep) = load_and_prove_host_for_emit(&spec_str, sched_str_opt.as_deref())
        .map_err(|(msg, _)| msg)?;
    let hdr = host_proto_c::emit_host_protocol_c11_header(&spec, &sched);
    let updated = write_bytes_atomic_if_changed(&out_path, hdr.as_bytes())?;
    Ok(json_val!({
        "kind": "host_c",
        "spec": target.spec,
        "out": target.out,
        "status": if updated { "updated" } else { "unchanged" },
        "bytes": hdr.len(),
        "layout": host_layout_label(&spec, &sched),
        "bitwuzla_ms": rep.total_solver_ms,
    }))
}

fn sync_host_wasm(
    base_dir: &Path,
    target: &HostWasmTarget,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let spec_path = resolve_rel(base_dir, &target.spec);
    let out_path = resolve_rel(base_dir, &target.out);
    let spec_str = spec_path.to_string_lossy().into_owned();
    let out_str = out_path.to_string_lossy().into_owned();
    let sched_opt = resolve_host_sched_path(base_dir, &spec_path, target.sched.as_deref())?;
    if opts.check_only {
        if let Some(ref sp) = sched_opt {
            if !sp.is_file() {
                return Err(format!(
                    "missing schedule `{}` for `{}` (run `erminea sync`)",
                    sp.display(),
                    target.spec
                ));
            }
        }
    }
    let sched_str_opt = sched_opt.as_ref().map(|p| p.to_string_lossy().into_owned());
    let (spec, sched, rep) = load_and_prove_host_for_emit(&spec_str, sched_str_opt.as_deref())
        .map_err(|(msg, _)| msg)?;

    if opts.check_only {
        let meta = fs::metadata(&out_path)
            .map_err(|_| format!("missing host wasm `{}` (run `erminea sync`)", out_path.display()))?;
        if meta.len() == 0 {
            return Err(format!("empty host wasm `{}` (run `erminea sync`)", out_path.display()));
        }
        let (_, exports) = host_proto_c::emit_host_wasm_c_source(&spec, &sched)
            .map_err(|e| format!("Wasm C codegen failed: {e}"))?;
        let out_stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&spec.name);
        let wasm_file = out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("module.wasm");
        let mjs_path = out_path.with_file_name(format!("{out_stem}_wasm.mjs"));
        let expected_mjs = generate_host_wasm_loader_mjs(out_stem, wasm_file, &exports);
        check_file_matches_bytes(&mjs_path, expected_mjs.as_bytes(), "host wasm loader")?;
        return Ok(json_val!({
            "kind": "host_wasm",
            "spec": target.spec,
            "out": target.out,
            "status": "up_to_date",
            "wasm_bytes": meta.len(),
            "bitwuzla_ms": rep.total_solver_ms,
        }));
    }

    let (wasm_bytes, mjs_path, exports) = emit_host_wasm_artifacts(&spec, &sched, &out_str)?;
    Ok(json_val!({
        "kind": "host_wasm",
        "spec": target.spec,
        "out": target.out,
        "loader_path": mjs_path,
        "status": "updated",
        "wasm_bytes": wasm_bytes,
        "exports": exports.len(),
        "bitwuzla_ms": rep.total_solver_ms,
    }))
}

fn sync_lens_c(
    base_dir: &Path,
    target: &LensCTarget,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let lens_path = resolve_rel(base_dir, &target.lens);
    let out_path = resolve_rel(base_dir, &target.out);
    let (checked, hdr, proof) = crate::compile_and_prove_lens_path(&lens_path)?;
    if opts.check_only {
        check_file_matches_bytes(&out_path, hdr.as_bytes(), "lens C11 header")?;
        return Ok(json_val!({
            "kind": "lens_c",
            "experimental": true,
            "lens": target.lens,
            "out": target.out,
            "status": "up_to_date",
            "verification": "qf_abv_disjoint_and_quotient",
            "smt_verified": true,
            "lenses": checked.summary.lenses,
            "alt_pair_checks": proof.alt_pair_checks,
        }));
    }
    let updated = write_bytes_atomic_if_changed(&out_path, hdr.as_bytes())?;
    Ok(json_val!({
        "kind": "lens_c",
        "experimental": true,
        "lens": target.lens,
        "out": target.out,
        "status": if updated { "updated" } else { "unchanged" },
        "verification": "qf_abv_disjoint_and_quotient",
        "smt_verified": true,
        "bytes": hdr.len(),
    }))
}

fn sync_ctrl_c(
    base_dir: &Path,
    target: &CtrlCTarget,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let ctrl_path = resolve_rel(base_dir, &target.ctrl);
    let out_path = resolve_rel(base_dir, &target.out);
    let (checked, hdr) = erminea_ctrl::compile_ctrl_path_to_c11(&ctrl_path)?;
    if opts.check_only {
        check_file_matches_bytes(&out_path, hdr.as_bytes(), "ctrl C11 header")?;
        return Ok(json_val!({
            "kind": "ctrl_c",
            "ctrl": target.ctrl,
            "out": target.out,
            "status": "up_to_date",
            "verification": "structural_static",
            "smt_verified": false,
            "states": checked.summary.states,
        }));
    }
    let updated = write_bytes_atomic_if_changed(&out_path, hdr.as_bytes())?;
    Ok(json_val!({
        "kind": "ctrl_c",
        "ctrl": target.ctrl,
        "out": target.out,
        "status": if updated { "updated" } else { "unchanged" },
        "verification": "structural_static",
        "smt_verified": false,
        "bytes": hdr.len(),
    }))
}

fn sync_umbrella_c(
    base_dir: &Path,
    target: &UmbrellaCTarget,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let out_path = resolve_rel(base_dir, &target.out);
    let hdr = render_umbrella_header(&target.out, &target.includes);
    if opts.check_only {
        check_file_matches_bytes(&out_path, hdr.as_bytes(), "umbrella C11 header")?;
        return Ok(json_val!({
            "kind": "umbrella_c",
            "out": target.out,
            "status": "up_to_date",
        }));
    }
    let updated = write_bytes_atomic_if_changed(&out_path, hdr.as_bytes())?;
    Ok(json_val!({
        "kind": "umbrella_c",
        "out": target.out,
        "status": if updated { "updated" } else { "unchanged" },
        "bytes": hdr.len(),
    }))
}

fn has_arch_override(cflags: &[String]) -> bool {
    cflags
        .iter()
        .any(|f| f.starts_with("-march=") || f.starts_with("-mcpu="))
}

fn sync_bundle(
    base_dir: &Path,
    target: &BundleTarget,
    forbid_assumed: bool,
    opts: SyncOptions,
) -> Result<JsonValue, String> {
    let spec_path = resolve_rel(base_dir, &target.spec);
    let spec = parse_spec_sexp_from_path(&spec_path)
        .map_err(|e| format!("in `{}`: {e}", spec_path.display()))?;
    let stem = spec.name.as_str();
    let cpu_arch = resolved_bundle_cpu_arch(target);

    if opts.check_only {
        if let Some(ref c_dir_rel) = target.c_dir {
            let c_dir = resolve_rel(base_dir, c_dir_rel);
            check_file_matches_bytes(
                &c_dir.join("erminea_rt.h"),
                EMBEDDED_ERMINEA_RT_H.as_bytes(),
                "bundle runtime header",
            )?;
            let bundle_h = c_dir.join(format!("{stem}_bundle.h"));
            let text = fs::read_to_string(&bundle_h).map_err(|_| {
                format!(
                    "missing bundle header `{}` (run `erminea sync`)",
                    bundle_h.display()
                )
            })?;
            if text.is_empty() || !text.contains("ERMINEA_BUNDLE_") {
                return Err(format!(
                    "invalid bundle header `{}` (run `erminea sync`)",
                    bundle_h.display()
                ));
            }
            for k in &spec.kernels {
                if !text.contains(&k.name) {
                    return Err(format!(
                        "stale bundle header `{}` missing kernel `{}` (run `erminea sync`)",
                        bundle_h.display(),
                        k.name
                    ));
                }
            }
        }
        if let Some(ref web_dir_rel) = target.web_dir {
            let web_dir = resolve_rel(base_dir, web_dir_rel);
            for fname in [
                format!("{stem}_simd128.wasm"),
                format!("{stem}_wasm.mjs"),
                format!("{stem}_gpu.wgsl"),
                format!("{stem}_webgpu.mjs"),
            ] {
                let p = web_dir.join(fname);
                let len = fs::metadata(&p)
                    .map_err(|_| format!("missing web bundle asset `{}` (run `erminea sync`)", p.display()))?
                    .len();
                if len == 0 {
                    return Err(format!("empty web bundle asset `{}` (run `erminea sync`)", p.display()));
                }
            }
        }
        if let Some(ref hso) = target.host_so {
            let so_path = resolve_rel(base_dir, &hso.out);
            let len = fs::metadata(&so_path)
                .map_err(|_| format!("missing bundle shared library `{}` (run `erminea sync`)", so_path.display()))?
                .len();
            if len == 0 {
                return Err(format!("empty bundle shared library `{}` (run `erminea sync`)", so_path.display()));
            }
        }
        return Ok(json_val!({
            "kind": "bundle",
            "spec": target.spec,
            "stem": stem,
            "cpu_arch": cpu_arch,
            "status": "up_to_date",
        }));
    }

    let tmp_dir = TempDirGuard(env::temp_dir().join(format!(
        "erminea_sync_bundle_{stem}_{}_{}",
        std::process::id(),
        next_tmp_seq()
    )));
    let tmp_dir_str = tmp_dir.0.to_string_lossy().into_owned();
    let spec_str = spec_path.to_string_lossy().into_owned();
    let empty_lock: [String; 0] = [];
    let locked_assumed = if forbid_assumed {
        Some(&empty_lock[..])
    } else {
        None
    };

    let bundle_rep = emit_bundle_to_dir(&BundleEmitOptions {
        spec_path: &spec_str,
        out_dir: &tmp_dir_str,
        sweep_caps: &target.sweep_caps,
        locked_assumed,
        cpu_arch,
    })
    .map_err(|(msg, payload)| {
        if let Some(p) = payload {
            format!("{msg}: {}", to_json_pretty(&p))
        } else {
            msg
        }
    })?;

    let mut updated_any = false;
    if let Some(ref c_dir_rel) = target.c_dir {
        let c_dir = resolve_rel(base_dir, c_dir_rel);
        updated_any |= copy_file_atomic_if_changed(
            &tmp_dir.0.join("erminea_rt.h"),
            &c_dir.join("erminea_rt.h"),
        )?;
        updated_any |= copy_file_atomic_if_changed(
            &tmp_dir.0.join(format!("{stem}_bundle.h")),
            &c_dir.join(format!("{stem}_bundle.h")),
        )?;
    }
    if let Some(ref web_dir_rel) = target.web_dir {
        let web_dir = resolve_rel(base_dir, web_dir_rel);
        for fname in [
            format!("{stem}_simd128.wasm"),
            format!("{stem}_wasm.mjs"),
            format!("{stem}_gpu.wgsl"),
            format!("{stem}_webgpu.mjs"),
        ] {
            updated_any |= copy_file_atomic_if_changed(&tmp_dir.0.join(&fname), &web_dir.join(&fname))?;
        }
    }

    if let Some(ref hso) = target.host_so {
        let out_so = resolve_rel(base_dir, &hso.out);
        if let Some(parent) = out_so.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create `{}`: {e}", parent.display()))?;
            }
        }
        let clang_bin = probe_mlir_toolchain()
            .0
            .map(|tc| tc.clang)
            .unwrap_or_else(|| PathBuf::from("clang"));
        let tmp_so = TempFileGuard(out_so.with_file_name(format!(
            ".{}.tmp.{}.{}",
            out_so
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("bundle.so"),
            std::process::id(),
            next_tmp_seq()
        )));
        let mut cmd = Command::new(&clang_bin);
        cmd.args(["-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O3"]);
        if let Some(arch) = cpu_arch {
            if !has_arch_override(&hso.cflags) {
                if arch == "native" && cfg!(target_arch = "aarch64") {
                    cmd.arg("-mcpu=native");
                } else {
                    cmd.arg(format!("-march={arch}"));
                }
            }
        }
        cmd.args(["-fPIC", "-shared", "-Wall", "-Wextra", "-Werror"]);
        if let Some(ref c_dir_rel) = target.c_dir {
            cmd.arg(format!("-I{}", resolve_rel(base_dir, c_dir_rel).display()));
        }
        cmd.arg(format!("-I{}", tmp_dir.0.display()));
        for flag in &hso.cflags {
            cmd.arg(flag);
        }
        for src in &hso.sources {
            cmd.arg(resolve_rel(base_dir, src));
        }
        cmd.arg(tmp_dir.0.join(format!("{stem}_cpu.o")));
        if cfg!(not(windows)) {
            cmd.args(["-lpthread", "-ldl", "-lm"]);
        }
        cmd.arg("-o");
        cmd.arg(&tmp_so.0);
        let output = cmd
            .output()
            .map_err(|e| format!("failed to invoke `{}`: {e}", clang_bin.display()))?;
        if !output.status.success() {
            return Err(format!(
                "host_so clang link failed for `{}`:\n{}",
                hso.out,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        fs::rename(&tmp_so.0, &out_so)
            .map_err(|e| format!("failed to replace `{}`: {e}", out_so.display()))?;
        updated_any = true;
    }

    Ok(json_val!({
        "kind": "bundle",
        "spec": target.spec,
        "stem": stem,
        "cpu_arch": cpu_arch,
        "status": if updated_any { "updated" } else { "unchanged" },
        "bundle": bundle_rep,
    }))
}

pub fn sync_project(path_arg: &Path, opts: SyncOptions) -> Result<(bool, JsonValue), String> {
    let manifest_path = resolve_manifest_path(path_arg)?;
    let manifest = load_project_manifest(&manifest_path)?;
    let forbid_assumed = manifest.forbid_assumed || opts.forbid_assumed;
    let run_probe = !manifest.no_probe && !opts.no_probe;

    let check_paths: Vec<String> = referenced_check_paths(&manifest)
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if !check_paths.is_empty() {
        let (check_ok, check_rep) = check_paths_report(&check_paths, run_probe, false, forbid_assumed)?;
        if !check_ok {
            return Ok((
                false,
                json_val!({
                    "ok": false,
                    "project": manifest.name,
                    "manifest": manifest_path.to_string_lossy().into_owned(),
                    "mode": if opts.check_only { "check" } else { "sync" },
                    "stage": "check",
                    "check": check_rep,
                }),
            ));
        }
    }

    let mut target_reports = Vec::with_capacity(manifest.targets.len());
    let mut all_ok = true;
    for target in &manifest.targets {
        let res = match target {
            ManifestTarget::ActionsC(t) => sync_actions_c(&manifest.base_dir, t, forbid_assumed, opts),
            ManifestTarget::HostC(t) => sync_host_c(&manifest.base_dir, t, opts),
            ManifestTarget::HostWasm(t) => sync_host_wasm(&manifest.base_dir, t, opts),
            ManifestTarget::CtrlC(t) => sync_ctrl_c(&manifest.base_dir, t, opts),
            ManifestTarget::LensC(t) => sync_lens_c(&manifest.base_dir, t, opts),
            ManifestTarget::Model(t) => {
                let mpath = resolve_rel(&manifest.base_dir, &t.model);
                match erminea_spec::state_model::load_state_model_from_path(&mpath) {
                    Ok(model) => match erminea_spec::state_model::check_state_model(&model) {
                        Ok(rep) => {
                            if let Some(ref out_rel) = t.out {
                                let out_path = resolve_rel(&manifest.base_dir, out_rel);
                                let hdr =
                                    erminea_ir::state_model_c::emit_state_model_c11_header(&model);
                                if opts.check_only {
                                    check_file_matches_bytes(
                                        &out_path,
                                        hdr.as_bytes(),
                                        "model C11 header",
                                    )
                                    .map(|()| {
                                        json_val!({
                                            "kind": "model_c",
                                            "experimental": true,
                                            "spec": t.model,
                                            "out": out_rel,
                                            "status": "up_to_date",
                                            "verification": "bfs_explicit_state_model",
                                            "smt_verified": false,
                                            "reachable_states": rep.reachable_states,
                                            "transitions_checked": rep.transitions_checked,
                                        })
                                    })
                                } else {
                                    write_bytes_atomic_if_changed(&out_path, hdr.as_bytes()).map(
                                        |updated| {
                                            json_val!({
                                                "kind": "model_c",
                                                "experimental": true,
                                                "spec": t.model,
                                                "out": out_rel,
                                                "status": if updated { "updated" } else { "unchanged" },
                                                "verification": "bfs_explicit_state_model",
                                                "smt_verified": false,
                                                "bytes": hdr.len(),
                                                "reachable_states": rep.reachable_states,
                                                "transitions_checked": rep.transitions_checked,
                                            })
                                        },
                                    )
                                }
                            } else {
                                Ok(json_val!({
                                    "kind": "model",
                                    "status": "verified",
                                    "spec": t.model,
                                    "model": t.model,
                                    "reachable_states": rep.reachable_states,
                                    "transitions_checked": rep.transitions_checked,
                                }))
                            }
                        }
                        Err(v) => Err(format!(
                            "model `{}` violated: {}",
                            t.model,
                            erminea_spec::state_model::format_model_violation(&v)
                        )),
                    },
                    Err(e) => Err(e),
                }
            }
            ManifestTarget::UmbrellaC(t) => sync_umbrella_c(&manifest.base_dir, t, opts),
            ManifestTarget::Bundle(t) => sync_bundle(&manifest.base_dir, t, forbid_assumed, opts),
        };
        match res {
            Ok(rep) => target_reports.push(rep),
            Err(err) => {
                all_ok = false;
                target_reports.push(json_val!({
                    "status": "error",
                    "error": err,
                }));
            }
        }
    }

    Ok((
        all_ok,
        json_val!({
            "ok": all_ok,
            "project": manifest.name,
            "manifest": manifest_path.to_string_lossy().into_owned(),
            "mode": if opts.check_only { "check" } else { "sync" },
            "forbid_assumed": forbid_assumed,
            "targets": target_reports,
        }),
    ))
}

pub fn run_sync_cmd(args: &[String]) -> i32 {
    let (json_out, rest) = crate::split_json_flag(args);
    if rest.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!(
            "Usage: erminea sync [dir_or_manifest] [--check] [--autotune] [--forbid-assumed] [--no-probe] [--json]"
        );
        return 0;
    }

    let mut path_arg: Option<&str> = None;
    let mut opts = SyncOptions::default();
    for a in rest {
        match a {
            "--check" => opts.check_only = true,
            "--autotune" => opts.autotune = true,
            "--forbid-assumed" => opts.forbid_assumed = true,
            "--no-probe" => opts.no_probe = true,
            other if other.starts_with('-') => {
                emit_cli_error(json_out, &format!("unknown `sync` option `{other}`"));
                return 1;
            }
            pos => {
                if path_arg.is_some() {
                    emit_cli_error(json_out, &format!("unexpected extra `sync` argument `{pos}`"));
                    return 1;
                }
                path_arg = Some(pos);
            }
        }
    }

    let target_path = Path::new(path_arg.unwrap_or("."));
    match sync_project(target_path, opts) {
        Ok((ok, report)) => {
            if json_out {
                println!("{}", to_json_pretty(&report));
            } else {
                let proj = report
                    .get("project")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("project");
                let mode = if opts.check_only { "SYNC CHECK" } else { "SYNC" };
                println!(
                    "[ERMINEA {mode}] {} ({})",
                    proj,
                    if ok { "OK" } else { "FAILED" }
                );
                if let Some(targets) = report.get("targets").and_then(JsonValue::as_array) {
                    for t in targets {
                        let kind = t.get("kind").and_then(JsonValue::as_str).unwrap_or("target");
                        let status = t.get("status").and_then(JsonValue::as_str).unwrap_or("?");
                        let out = t
                            .get("out")
                            .or_else(|| t.get("spec"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        if status == "error" {
                            let err = t.get("error").and_then(JsonValue::as_str).unwrap_or("unknown error");
                            eprintln!("  [ERROR] {err}");
                        } else {
                            println!("  [{status}] {kind} {out}");
                        }
                    }
                } else if !ok {
                    if let Some(chk) = report.get("check") {
                        eprintln!("{}", to_json_pretty(chk));
                    }
                }
            }
            if ok { 0 } else { 1 }
        }
        Err(e) => {
            emit_cli_error(json_out, &e);
            1
        }
    }
}
