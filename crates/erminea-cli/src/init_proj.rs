//! `erminea init [target_dir] [--embed] [--template standalone|host|stateless|ctrl|bundle] [--name <module_name>] [--umbrella <rel_hdr.h>] [--sync] [--force] [--json]`
//!
//! Scaffolds either:
//! - A standalone `.ermn` + C11 project (`standalone`, default when `--embed` is omitted)
//! - An embedded integration (`--embed` or `--template host|stateless|ctrl|bundle`) safe to run
//!   inside an existing C/C++, Zig, Python, Rust, or Web repository without overwriting `Makefile` or `src/main.c`.

use crate::sync_proj::{sync_project, SyncOptions, MANIFEST_FILENAME};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitTemplate {
    Standalone,
    Host,
    Stateless,
    Ctrl,
    Bundle,
}

impl InitTemplate {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "standalone" => Ok(Self::Standalone),
            "host" => Ok(Self::Host),
            "stateless" => Ok(Self::Stateless),
            "ctrl" => Ok(Self::Ctrl),
            "bundle" => Ok(Self::Bundle),
            other => Err(format!(
                "unknown `--template` `{other}` (expected `standalone`, `host`, `stateless`, `ctrl`, or `bundle`)"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Standalone => "standalone",
            Self::Host => "host",
            Self::Stateless => "stateless",
            Self::Ctrl => "ctrl",
            Self::Bundle => "bundle",
        }
    }
}

pub struct InitOptions<'a> {
    pub target_dir: &'a Path,
    pub mod_name: &'a str,
    pub template: InitTemplate,
    pub embed: bool,
    pub umbrella: Option<&'a str>,
    pub force: bool,
}

pub struct InitOutcome {
    pub module: String,
    pub files: Vec<PathBuf>,
    pub gitignore_updated: bool,
}

const INIT_USAGE: &str =
    "Usage: erminea init [target_dir] [--embed] [--template standalone|host|stateless|ctrl|bundle] [--name <module_name>] [--umbrella <rel_hdr.h>] [--sync] [--force] [--json]";

pub fn run_init_cmd(args: &[String]) -> i32 {
    let (json_out, rest) = crate::split_json_flag(args);
    if rest.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!("{INIT_USAGE}");
        return 0;
    }

    let mut dir_opt: Option<&str> = None;
    let mut custom_name: Option<String> = None;
    let mut umbrella: Option<String> = None;
    let mut template_opt: Option<InitTemplate> = None;
    let mut embed = false;
    let mut do_sync = false;
    let mut force = false;
    let mut idx = 0usize;
    while idx < rest.len() {
        match rest[idx] {
            "--name" => {
                idx += 1;
                let Some(v) = rest.get(idx) else {
                    crate::emit_cli_error(json_out, "missing `<module_name>` after `--name`");
                    return 1;
                };
                custom_name = Some((*v).to_string());
            }
            "--template" => {
                idx += 1;
                let Some(v) = rest.get(idx) else {
                    crate::emit_cli_error(json_out, "missing template name after `--template`");
                    return 1;
                };
                match InitTemplate::parse(v) {
                    Ok(t) => template_opt = Some(t),
                    Err(e) => {
                        crate::emit_cli_error(json_out, &e);
                        return 1;
                    }
                }
            }
            "--umbrella" => {
                idx += 1;
                let Some(v) = rest.get(idx) else {
                    crate::emit_cli_error(json_out, "missing header path after `--umbrella`");
                    return 1;
                };
                umbrella = Some((*v).to_string());
            }
            "--embed" => embed = true,
            "--sync" => do_sync = true,
            "--force" => force = true,
            other if other.starts_with('-') => {
                crate::emit_cli_error(
                    json_out,
                    &format!("unknown option `{other}` in `erminea init`"),
                );
                return 1;
            }
            pos => {
                if dir_opt.is_some() {
                    crate::emit_cli_error(
                        json_out,
                        &format!("unexpected extra positional argument `{pos}` in `erminea init`"),
                    );
                    return 1;
                }
                dir_opt = Some(pos);
            }
        }
        idx += 1;
    }

    let template = template_opt.unwrap_or(if embed {
        InitTemplate::Host
    } else {
        InitTemplate::Standalone
    });
    let effective_embed = embed || template != InitTemplate::Standalone;
    if effective_embed && template == InitTemplate::Standalone {
        crate::emit_cli_error(
            json_out,
            "`--embed` cannot be combined with `--template standalone`",
        );
        return 1;
    }

    let dir_str = match dir_opt {
        Some(d) => d,
        None if effective_embed => ".",
        None => {
            crate::emit_cli_error(json_out, INIT_USAGE);
            return 1;
        }
    };

    let target_dir = Path::new(dir_str);
    let mod_name = match custom_name {
        Some(n) => match sanitize_module_name(&n) {
            Ok(s) => s,
            Err(e) => {
                crate::emit_cli_error(json_out, &format!("invalid `--name`: {e}"));
                return 1;
            }
        },
        None => derive_module_name_from_path(target_dir),
    };

    let opts = InitOptions {
        target_dir,
        mod_name: &mod_name,
        template,
        embed: effective_embed,
        umbrella: umbrella.as_deref(),
        force,
    };
    let outcome = match scaffold_with_options(&opts) {
        Ok(o) => o,
        Err(e) => {
            crate::emit_cli_error(json_out, &format!("[ERMINEA INIT ERROR] {e}"));
            return 1;
        }
    };

    let mut sync_report: Option<(bool, erminea_spec::json::JsonValue)> = None;
    if do_sync {
        match sync_project(target_dir, SyncOptions::default()) {
            Ok(pair) => sync_report = Some(pair),
            Err(e) => {
                crate::emit_cli_error(json_out, &format!("[ERMINEA INIT SYNC ERROR] {e}"));
                return 1;
            }
        }
    }

    let sync_ok = sync_report.as_ref().is_none_or(|(ok, _)| *ok);
    if json_out {
        let files: Vec<String> = outcome
            .files
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let sync_json = sync_report
            .as_ref()
            .map(|(_, r)| r.clone())
            .unwrap_or(erminea_spec::json::JsonValue::Null);
        println!(
            "{}",
            erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                "ok": sync_ok,
                "module": outcome.module,
                "template": template.label(),
                "embed": effective_embed,
                "target_dir": target_dir.to_string_lossy().into_owned(),
                "gitignore_updated": outcome.gitignore_updated,
                "files": files,
                "synced": do_sync,
                "sync": sync_json,
            }))
        );
    } else {
        println!(
            "[ERMINEA INIT] initialized `{}` (template={}, dir={}, {} files):",
            outcome.module,
            template.label(),
            target_dir.display(),
            outcome.files.len()
        );
        for p in &outcome.files {
            println!("  + {}", p.display());
        }
        if outcome.gitignore_updated {
            println!("  ~ {} (added `.erminea-cache/`)", target_dir.join(".gitignore").display());
        }
        if let Some((ok, _)) = &sync_report {
            println!(
                "  sync: {}",
                if *ok { "OK" } else { "FAILED" }
            );
        }
        if effective_embed {
            print_embed_next_steps(target_dir, &outcome.module, template, umbrella.as_deref(), do_sync);
        } else {
            println!(
                "\nNext steps:\n  cd {}\n  erminea sync        # Prove & emit C11 header\n  make run            # Compile with clang -Werror and run self-tests\n  make autotune       # 2-stage layout + loop schedule autotuning",
                target_dir.display()
            );
        }
    }
    if sync_ok { 0 } else { 1 }
}

fn print_embed_next_steps(
    target_dir: &Path,
    m: &str,
    template: InitTemplate,
    umbrella: Option<&str>,
    synced: bool,
) {
    let hdr = umbrella
        .map(str::to_string)
        .unwrap_or_else(|| match template {
            InitTemplate::Ctrl => format!("generated/{m}_ctrl.h"),
            InitTemplate::Bundle => format!("generated/erminea_bundle/{m}_bundle.h"),
            _ => format!("generated/{m}.h"),
        });
    println!("\nNext steps:");
    if !synced {
        println!("  erminea sync {}            # Verify & emit generated artifacts", target_dir.display());
    }
    println!("  erminea sync --check {}    # CI drift & proof gate", target_dir.display());
    match template {
        InitTemplate::Bundle => {
            println!("  C/C++:  #include \"{hdr}\"");
            println!("  Web:    import {{ load{p}Wasm }} from \"./web/erminea/{m}_wasm.mjs\";", p = crate::to_pascal_ident(m));
            println!("  WebGPU: import {{ create{p}WebGPU }} from \"./web/erminea/{m}_webgpu.mjs\";", p = crate::to_pascal_ident(m));
        }
        _ => {
            println!("  C/C++:  #include \"{hdr}\"");
            println!("  Zig:    b.addTranslateC(.{{ .root_source_file = b.path(\"{hdr}\"), ... }})");
            println!("  Python: compile a thin C11 wrapper into .so and load via ctypes.CDLL");
        }
    }
}

fn is_c11_keyword(s: &str) -> bool {
    const KW: &[&str] = &[
        "alignas", "alignof", "auto", "bool", "break", "case", "char", "const", "continue",
        "default", "do", "double", "else", "enum", "extern", "false", "float", "for", "goto",
        "if", "inline", "int", "long", "register", "restrict", "return", "short", "signed",
        "sizeof", "static", "static_assert", "struct", "switch", "thread_local", "true",
        "typedef", "union", "unsigned", "void", "volatile", "while", "_alignas", "_alignof",
        "_atomic", "_bool", "_complex", "_generic", "_imaginary", "_noreturn", "_static_assert",
        "_thread_local",
    ];
    let lower = s.to_ascii_lowercase();
    KW.contains(&lower.as_str())
}

fn sanitize_module_name(raw: &str) -> Result<String, String> {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '_' || ch == '-' {
            out.push('_');
        } else {
            return Err(format!(
                "character `{ch}` is not allowed in module identifier `{raw}`"
            ));
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        return Err("module name cannot be empty".to_string());
    }
    if is_c11_keyword(&trimmed) {
        return Err(format!("module name `{trimmed}` is a reserved C11 keyword"));
    }
    if trimmed.chars().next().unwrap().is_ascii_digit() {
        Ok(format!("m_{trimmed}"))
    } else {
        Ok(trimmed)
    }
}

fn derive_module_name_from_path(p: &Path) -> String {
    let resolved = if p.as_os_str() == "." || p.file_name().is_none() {
        std::fs::canonicalize(p)
            .or_else(|_| std::env::current_dir())
            .ok()
    } else {
        None
    };
    let stem = resolved
        .as_deref()
        .unwrap_or(p)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("app_core");
    let mut out = String::new();
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == '_' || ch == '-') && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "app_core".to_string()
    } else if is_c11_keyword(trimmed) || trimmed.chars().next().unwrap().is_ascii_digit() {
        format!("m_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

pub fn scaffold_erminea_project(
    target_dir: &Path,
    mod_name: &str,
    force: bool,
) -> Result<Vec<PathBuf>, String> {
    let outcome = scaffold_with_options(&InitOptions {
        target_dir,
        mod_name,
        template: InitTemplate::Standalone,
        embed: false,
        umbrella: None,
        force,
    })?;
    Ok(outcome.files)
}

fn ensure_gitignore_cache_entry(target_dir: &Path) -> Result<bool, String> {
    let gi_path = target_dir.join(".gitignore");
    if gi_path.exists() {
        let existing = fs::read_to_string(&gi_path)
            .map_err(|e| format!("failed reading `{}`: {e}", gi_path.display()))?;
        if existing.lines().any(|l| {
            let t = l.trim();
            t == ".erminea-cache" || t == ".erminea-cache/" || t == "/.erminea-cache/"
        }) {
            return Ok(false);
        }
        let mut updated = existing;
        if !updated.is_empty() && !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str(".erminea-cache/\n");
        fs::write(&gi_path, updated)
            .map_err(|e| format!("failed updating `{}`: {e}", gi_path.display()))?;
        Ok(true)
    } else {
        fs::write(&gi_path, ".erminea-cache/\n")
            .map_err(|e| format!("failed writing `{}`: {e}", gi_path.display()))?;
        Ok(true)
    }
}

pub fn scaffold_with_options(opts: &InitOptions<'_>) -> Result<InitOutcome, String> {
    let mod_name = sanitize_module_name(opts.mod_name)?;
    let table_name = format!("{}Table", crate::to_pascal_ident(&mod_name));
    let target_dir = opts.target_dir;

    if let Some(umb) = opts.umbrella {
        crate::reject_source_output_path(umb)?;
    }

    let mut files: Vec<(PathBuf, String)> = Vec::new();
    match opts.template {
        InitTemplate::Standalone => {
            let manifest_content = render_manifest_host(&mod_name, &format!("{mod_name}_host.h"), true, opts.umbrella);
            files.push((target_dir.join(MANIFEST_FILENAME), manifest_content));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.spec.ermn")),
                render_spec_template(&mod_name, &table_name),
            ));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.sched.ermn")),
                render_sched_template(&mod_name, &table_name),
            ));
            files.push((
                target_dir.join("src").join("main.c"),
                render_main_c_template(&mod_name, &table_name),
            ));
            files.push((target_dir.join("Makefile"), render_makefile_template(&mod_name)));
            files.push((
                target_dir.join(".gitignore"),
                "build/\ngenerated/\n.erminea-cache/\n*.o\n".to_string(),
            ));
        }
        InitTemplate::Host => {
            files.push((
                target_dir.join(MANIFEST_FILENAME),
                render_manifest_host(&mod_name, &format!("{mod_name}.h"), true, opts.umbrella),
            ));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.spec.ermn")),
                render_spec_template(&mod_name, &table_name),
            ));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.sched.ermn")),
                render_sched_template(&mod_name, &table_name),
            ));
        }
        InitTemplate::Stateless => {
            files.push((
                target_dir.join(MANIFEST_FILENAME),
                render_manifest_host(&mod_name, &format!("{mod_name}.h"), false, opts.umbrella),
            ));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.spec.ermn")),
                render_stateless_spec_template(&mod_name),
            ));
        }
        InitTemplate::Ctrl => {
            files.push((
                target_dir.join(MANIFEST_FILENAME),
                render_manifest_ctrl(&mod_name, opts.umbrella),
            ));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.ctrl.ermn")),
                render_ctrl_template(&mod_name),
            ));
        }
        InitTemplate::Bundle => {
            files.push((
                target_dir.join(MANIFEST_FILENAME),
                render_manifest_bundle(&mod_name),
            ));
            files.push((
                target_dir.join("spec").join(format!("{mod_name}.spec.sexp")),
                render_bundle_spec_template(&mod_name, &table_name),
            ));
        }
    }

    for (full, _) in &files {
        if full.exists() && !opts.force {
            return Err(format!(
                "`{}` already exists (pass `--force` to overwrite)",
                full.display()
            ));
        }
    }

    fs::create_dir_all(target_dir.join("spec"))
        .map_err(|e| format!("failed creating `spec/`: {e}"))?;
    if !opts.embed {
        fs::create_dir_all(target_dir.join("src"))
            .map_err(|e| format!("failed creating `src/`: {e}"))?;
    }
    fs::create_dir_all(target_dir.join("generated"))
        .map_err(|e| format!("failed creating `generated/`: {e}"))?;

    let mut written = Vec::with_capacity(files.len());
    for (path, content) in files {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating `{}`: {e}", parent.display()))?;
            }
        }
        fs::write(&path, content)
            .map_err(|e| format!("failed writing `{}`: {e}", path.display()))?;
        written.push(path);
    }

    let gitignore_updated = if opts.embed {
        ensure_gitignore_cache_entry(target_dir)?
    } else {
        false
    };

    Ok(InitOutcome {
        module: mod_name,
        files: written,
        gitignore_updated,
    })
}

fn umbrella_clause(include_hdr: &str, umbrella: Option<&str>) -> String {
    let Some(umb) = umbrella else {
        return String::new();
    };
    let inc_name = Path::new(include_hdr)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(include_hdr);
    let umb_parent = Path::new(umb).parent().unwrap_or_else(|| Path::new(""));
    let rel_inc = if umb_parent == Path::new("generated") {
        inc_name.to_string()
    } else {
        format!("generated/{inc_name}")
    };
    format!("\n  (umbrella_c (out \"{umb}\") (include \"{rel_inc}\"))")
}

fn render_manifest_host(m: &str, out_hdr: &str, with_sched: bool, umbrella: Option<&str>) -> String {
    let sched_line = if with_sched {
        format!("\n    (sched \"spec/{m}.sched.ermn\")")
    } else {
        String::new()
    };
    let umb = umbrella_clause(out_hdr, umbrella);
    format!(
        r#"(erminea_project {m}
  (forbid_assumed true)
  (host_c "spec/{m}.spec.ermn"{sched_line}
    (out "generated/{out_hdr}")){umb})
"#
    )
}

fn render_manifest_ctrl(m: &str, umbrella: Option<&str>) -> String {
    let out_hdr = format!("{m}_ctrl.h");
    let umb = umbrella_clause(&out_hdr, umbrella);
    format!(
        r#"(erminea_project {m}
  (forbid_assumed true)
  (ctrl_c "spec/{m}.ctrl.ermn" (out "generated/{out_hdr}")){umb})
"#
    )
}

fn render_manifest_bundle(m: &str) -> String {
    format!(
        r#"(erminea_project {m}
  (forbid_assumed true)
  (bundle "spec/{m}.spec.sexp"
    (c_dir "generated/erminea_bundle")
    (web_dir "web/erminea")))
"#
    )
}

fn render_stateless_spec_template(m: &str) -> String {
    format!(
        r#"(host_spec {m}
  (context rt_pure (forbid alloc lock syscall))
  (single_owner
    (proc clamp_u32
      (ctx rt_pure)
      (params (x u32) (lo u32) (hi u32))
      (returns u32)
      (requires {{ lo <= hi }})
      (ensures {{ result >= lo && result <= hi }})
      (when {{ x < lo }}
        (return lo))
      (when {{ x > hi }}
        (return hi))
      (return x))))
"#
    )
}

fn render_ctrl_template(m: &str) -> String {
    format!(
        r#"(ctrl {m}_ctrl
  (env {m}_env)
  (region main
    (initial Idle)
    (state Idle)
    (state Running)
    (transitions
      (trans start (from Idle) (to Running))
      (trans stop (from Running) (to Idle)))))
"#
    )
}

fn render_bundle_spec_template(m: &str, tbl: &str) -> String {
    format!(
        r#"(spec {m}
  (table {tbl}
    (key id u32)
    (capacity 1024)
    (param gain f32 1.0 (range 0.0 4.0))
    (col x f32 (range -10.0 10.0)))
  (kernel scale_x
    (table {tbl})
    (update x (* x gain))))
"#
    )
}

fn render_spec_template(m: &str, tbl: &str) -> String {
    format!(
        r#";; Erminea Host Specification (`spec/{m}.spec.ermn`)
;; Logical schema & Bitwuzla-proved procedures (physical layout lives in `{m}.sched.ermn`).

(host_spec {m}
  (table {tbl}
    (cap 1024)
    ;; Hot lookup fields
    (field key_hash u32)
    (field tag u16)
    (field flags u16)
    (field value u32)
    (field hits u32)
    ;; Cold audit metadata (separated automatically by `erminea autotune-host`)
    (field audit_seq u64)
    (field audit_ts u64))

  (context rt_hot (forbid alloc lock syscall))

  (single_owner
    (target {tbl})

    (pass lookup_hot
      (ctx rt_hot)
      (read key_hash tag flags value)
      (write hits))

    (pass cold_audit
      (ctx rt_hot)
      (read audit_ts)
      (write audit_seq))

    ;; 1. 4-way set-associative lookup with multi-output `(out u32)` value pointer.
    ;;    Bitwuzla proves definite assignment of `val_out` across every return path.
    (proc probe_4way
      (ctx rt_hot)
      (read key_hash tag flags value)
      (write hits)
      (params (set_base u32) (needle_hash u32) (needle_tag u16) (val_out (out u32)))
      (returns u32)
      (requires {{ set_base <= 1020 }})
      (ensures {{ result == 4294967295 || (result >= set_base && result < set_base + 4) }})
      (set_out val_out 0)
      (for way
        0
        4
        (let idx u32 {{ set_base + way }})
        (when
          {{ flags[idx] != 0 && key_hash[idx] == needle_hash && tag[idx] == needle_tag }}
          (when {{ hits[idx] < 4294967295 }} (set_col hits idx {{ hits[idx] + 1 }}))
          (set_out val_out {{ value[idx] }})
          (return idx)))
      (return 4294967295))

    ;; 2. Bulk hit-counter decay across all 1,024 slots (tuned by Stage-2 `proc_schedule`).
    (proc decay_all_hits
      (ctx rt_hot)
      (write hits)
      (params (shift u32))
      (returns void)
      (requires {{ shift <= 8 }})
      (for i
        0
        1024
        (set_col hits i {{ hits[i] >> shift }})))

    ;; 3. Zero-copy 8-byte wire frame decoder (`[tag:u16_le][len:u16_le][val:u32_le]`)
    ;;    demonstrating `(slice u8 ...)` + dual `(out ...)` pointers.
    (proc decode_frame_u32
      (ctx rt_hot)
      (params
        (pkt (slice u8 pkt_len))
        (pkt_len u32)
        (pos u32)
        (tag_out (out u16))
        (val_out (out u32)))
      (returns u32)
      (requires {{ pos <= pkt_len }})
      (ensures {{ result == 0 || (result == pos + 8 && result <= pkt_len) }})
      (set_out tag_out 0)
      (set_out val_out 0)
      (when {{ pkt_len - pos < 8 }} (return 0))
      (let pay_len u16 {{ read_u16_le(pkt, pos + 2) }})
      (when {{ to_u32(pay_len) != 4 }} (return 0))
      (set_out tag_out {{ read_u16_le(pkt, pos) }})
      (set_out val_out {{ read_u32_le(pkt, pos + 4) }})
      (return {{ pos + 8 }}))

    ;; 4. Round-trip proved 8-byte wire frame encoder (`write_u16_le` / `write_u32_le`).
    (proc encode_frame_u32
      (ctx rt_hot)
      (params (out_buf (mut_slice u8 out_cap)) (out_cap u32) (tag_in u16) (val_in u32))
      (returns u32)
      (requires {{ out_cap >= 8 }})
      (ensures
        {{
        result == 8
        && read_u16_le(out_buf, 0) == tag_in
        && read_u16_le(out_buf, 2) == 4
        && read_u32_le(out_buf, 4) == val_in
      }})
      (write_u16_le out_buf 0 tag_in)
      (write_u16_le out_buf 2 4)
      (write_u32_le out_buf 4 val_in)
      (return 8))))
"#
    )
}

fn render_sched_template(m: &str, tbl: &str) -> String {
    format!(
        r#";; Physical Memory Layout & Loop Schedule (`spec/{m}.sched.ermn`)
;; Run `make autotune` to synthesize and benchmark hybrid column groups + loop schedules.

(host_schedule {m}_baseline
  (layout {tbl} (mode aos)))
"#
    )
}

fn render_main_c_template(m: &str, tbl: &str) -> String {
    format!(
        r#"#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#include "../generated/{m}_host.h"

static inline uint64_t now_ns(void) {{
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (uint64_t)((double)cnt.QuadPart * 1000000000.0 / (double)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}}

static {tbl} g_table;

static uint32_t decode_untrusted_frame(const {tbl} *tbl, const void *raw, size_t raw_len, uint16_t *out_tag, uint32_t *out_val) {{
    uint32_t n32 = 0u;
    if (!erminea_u32_slice_len(raw, raw_len, &n32) ||
        !{m}_req_decode_frame_u32(tbl, (const uint8_t *)raw, n32, 0u)) {{
        *out_tag = 0u;
        *out_val = 0u;
        return 0u;
    }}
    return {m}_proc_decode_frame_u32(tbl, (const uint8_t *)raw, n32, 0u, out_tag, out_val);
}}

static void seed_table(void) {{
    {m}_init(&g_table);
    for (uint32_t i = 0u; i < 1024u; ++i) {{
        {tbl}_set_key_hash(&g_table, i, (i * 2654435761u) ^ 0xA5A55A5Au);
        {tbl}_set_tag(&g_table, i, (uint16_t)(0x100u + (i & 7u)));
        {tbl}_set_flags(&g_table, i, 1u);
        {tbl}_set_value(&g_table, i, i * 10u + 7u);
        {tbl}_set_hits(&g_table, i, 16u);
        {tbl}_set_audit_seq(&g_table, i, (uint64_t)i);
        {tbl}_set_audit_ts(&g_table, i, 1700000000ull + (uint64_t)i);
    }}
}}

static int run_bench(void) {{
    seed_table();
    const uint32_t iters = 2000u;
    uint64_t sink = 0ull;
    const uint64_t t0 = now_ns();
    for (uint32_t it = 0u; it < iters; ++it) {{
        for (uint32_t q = 0u; q < 256u; ++q) {{
            const uint32_t target = ((q * 131u) + it) & 1023u;
            const uint32_t set_base = target & ~3u;
            const uint32_t kh = (target * 2654435761u) ^ 0xA5A55A5Au;
            const uint16_t tg = (uint16_t)(0x100u + (target & 7u));
            uint32_t val = 0u;
            const uint32_t slot = {m}_proc_probe_4way(&g_table, set_base, kh, tg, &val);
            sink += (uint64_t)slot + (uint64_t)val;
        }}
        if ((it & 15u) == 0u) {{
            {m}_proc_decay_all_hits(&g_table, 1u);
        }}
    }}
    const double elapsed_us = (double)(now_ns() - t0) / ((double)iters * 1000.0);
    printf("lookup_and_decay_us=%.3f\n", elapsed_us);
    printf("erminea_bench_sink=%llu\n", (unsigned long long)sink);
    return 0;
}}

int main(int argc, char **argv) {{
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {{
        return run_bench();
    }}

    seed_table();

    /* 1. Verify 4-way lookup + `(out u32)` value extraction */
    uint32_t found_val = 0u;
    const uint32_t target = 42u;
    const uint32_t kh = (target * 2654435761u) ^ 0xA5A55A5Au;
    const uint16_t tg = (uint16_t)(0x100u + (target & 7u));
    assert({m}_req_probe_4way(&g_table, 40u, kh, tg));
    assert(!{m}_req_probe_4way(&g_table, 1021u, kh, tg));
    const uint32_t slot = {m}_proc_probe_4way(&g_table, 40u, kh, tg, &found_val);
    assert(slot == 42u);
    assert(found_val == 427u);

    /* 2. Verify wire round-trip (`encode_frame_u32` -> `decode_frame_u32`) */
    uint8_t wire[8];
    uint32_t wire_cap = 0u;
    assert(erminea_u32_mut_cap(wire, sizeof(wire), &wire_cap));
    assert({m}_req_encode_frame_u32(&g_table, wire, wire_cap, 0x2A01u, 0xDEADBEEFu));
    const uint32_t written = {m}_proc_encode_frame_u32(&g_table, wire, wire_cap, 0x2A01u, 0xDEADBEEFu);
    assert(written == 8u);

    uint16_t dec_tag = 0u;
    uint32_t dec_val = 0u;
    const uint32_t next_pos = decode_untrusted_frame(&g_table, wire, sizeof(wire), &dec_tag, &dec_val);
    assert(next_pos == 8u);
    assert(dec_tag == 0x2A01u);
    assert(dec_val == 0xDEADBEEFu);

    uint16_t bad_tag = 0xFFFFu;
    uint32_t bad_val = 0xFFFFFFFFu;
    assert(decode_untrusted_frame(&g_table, NULL, 8u, &bad_tag, &bad_val) == 0u);
    assert(bad_tag == 0u && bad_val == 0u);

    /* 3. Verify bulk decay */
    {m}_proc_decay_all_hits(&g_table, 1u);
    assert({tbl}_get_hits(&g_table, 42u) == 8u);

    printf("[OK] {m}: all Bitwuzla-proved C11 self-tests passed (slot=%u, val=%u, wire=0x%08X)\n",
           slot, found_val, dec_val);
    return 0;
}}
"#
    )
}

fn render_makefile_template(m: &str) -> String {
    format!(
        r#"ERMINEA ?= erminea
CC      ?= clang
CFLAGS       ?= -std=c11 -O2 -Wall -Wextra -Werror
BENCH_CFLAGS ?= $(CFLAGS) -DNDEBUG

SPEC    := spec/{m}.spec.ermn
SCHED   := spec/{m}.sched.ermn
GEN_HDR := generated/{m}_host.h
BIN     := build/{m}_app

.PHONY: all prove codegen build run bench autotune clean

all: run

prove:
	$(ERMINEA) check erminea.ermn --forbid-assumed

codegen: $(GEN_HDR)

$(GEN_HDR): erminea.ermn $(SPEC) $(SCHED)
	$(ERMINEA) sync .

build: $(BIN)

$(BIN): $(GEN_HDR) src/main.c
	@mkdir -p build
	$(CC) $(CFLAGS) src/main.c -o $(BIN)

run: $(BIN)
	./$(BIN)

bench: $(BIN)
	./$(BIN) --bench

autotune:
	@mkdir -p generated build
	$(ERMINEA) autotune-host $(SPEC) \
		--out $(SCHED) \
		--header-out $(GEN_HDR) \
		--build-cmd "$(CC) $(BENCH_CFLAGS) src/main.c -o $(BIN)" \
		--bench-cmd "./$(BIN) --bench" \
		--metric lookup_and_decay_us \
		--trials 5

clean:
	rm -rf build generated .erminea-cache
"#
    )
}
