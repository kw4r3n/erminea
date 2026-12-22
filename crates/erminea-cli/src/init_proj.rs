//! `erminea init <target_dir> [--name <module_name>] [--force]`
//!
//! Scaffolds a self-contained, zero-dependency `.ermn` + C11 project demonstrating:
//! - Physical table/schedule separation (`spec/<name>.spec.ermn` + `spec/<name>.sched.ermn`)
//! - `{ ... }` 1:1 safe infix blocks, `(slice ...)`, `(mut_slice ...)`, LE wire codecs, and `(out <ty>)`
//! - `Makefile` with `prove`, `codegen`, `build`, `run`, `bench`, and 2-stage `autotune` targets.

use std::fs;
use std::path::{Path, PathBuf};

pub fn run_init_cmd(args: &[String]) -> i32 {
    let (json_out, rest) = crate::split_json_flag(args);
    if rest.iter().any(|a| *a == "-h" || *a == "--help") {
        eprintln!("Usage: erminea init <target_dir> [--name <module_name>] [--force] [--json]");
        return 0;
    }

    let mut dir_opt: Option<&str> = None;
    let mut custom_name: Option<String> = None;
    let mut force = false;
    let mut idx = 0usize;
    while idx < rest.len() {
        match rest[idx] {
            "--name" => {
                idx += 1;
                let Some(v) = rest.get(idx) else {
                    let msg = "missing `<module_name>` after `--name`";
                    if json_out {
                        crate::emit_cli_error(true, msg);
                    } else {
                        eprintln!("{msg}");
                    }
                    return 1;
                };
                custom_name = Some((*v).to_string());
            }
            "--force" => {
                force = true;
            }
            other if other.starts_with('-') => {
                let msg = format!("unknown option `{other}` in `erminea init`");
                if json_out {
                    crate::emit_cli_error(true, &msg);
                } else {
                    eprintln!("{msg}");
                }
                return 1;
            }
            pos => {
                if dir_opt.is_some() {
                    let msg = format!("unexpected extra positional argument `{pos}` in `erminea init`");
                    if json_out {
                        crate::emit_cli_error(true, &msg);
                    } else {
                        eprintln!("{msg}");
                    }
                    return 1;
                }
                dir_opt = Some(pos);
            }
        }
        idx += 1;
    }
    let Some(dir_str) = dir_opt else {
        let msg = "Usage: erminea init <target_dir> [--name <module_name>] [--force] [--json]";
        if json_out {
            crate::emit_cli_error(true, msg);
        } else {
            eprintln!("{msg}");
        }
        return 1;
    };

    let target_dir = Path::new(dir_str);
    let mod_name = match custom_name {
        Some(n) => match sanitize_module_name(&n) {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("invalid `--name`: {e}");
                if json_out {
                    crate::emit_cli_error(true, &msg);
                } else {
                    eprintln!("{msg}");
                }
                return 1;
            }
        },
        None => derive_module_name_from_path(target_dir),
    };

    match scaffold_erminea_project(target_dir, &mod_name, force) {
        Ok(created) => {
            if json_out {
                let files: Vec<String> = created
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                println!(
                    "{}",
                    erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                        "ok": true,
                        "module": mod_name,
                        "target_dir": target_dir.to_string_lossy().into_owned(),
                        "files": files,
                    }))
                );
            } else {
                println!(
                    "[ERMINEA INIT] initialized module `{}` in `{}` ({} files):",
                    mod_name,
                    target_dir.display(),
                    created.len()
                );
                for p in &created {
                    println!("  + {}", p.display());
                }
                println!(
                    "\nNext steps:\n  cd {}\n  make prove      # Bitwuzla formal proof\n  make run        # Emit C11 header, compile with clang -Werror, run self-tests\n  make autotune   # 2-stage layout + loop schedule autotuning",
                    target_dir.display()
                );
            }
            0
        }
        Err(e) => {
            if json_out {
                println!(
                    "{}",
                    erminea_spec::json::to_json_pretty(&erminea_spec::json_val!({
                        "ok": false,
                        "error": e,
                    }))
                );
            } else {
                eprintln!("[ERMINEA INIT ERROR] {e}");
            }
            1
        }
    }
}

fn is_c11_keyword(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "alignas"
            | "alignof"
            | "auto"
            | "bool"
            | "break"
            | "case"
            | "char"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "register"
            | "restrict"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "static_assert"
            | "struct"
            | "switch"
            | "thread_local"
            | "true"
            | "typedef"
            | "union"
            | "unsigned"
            | "void"
            | "volatile"
            | "while"
            | "_alignas"
            | "_alignof"
            | "_atomic"
            | "_bool"
            | "_complex"
            | "_generic"
            | "_imaginary"
            | "_noreturn"
            | "_static_assert"
            | "_thread_local"
    )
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
    let stem = p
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

fn to_pascal_case(snake: &str) -> String {
    let mut out = String::with_capacity(snake.len() + 5);
    for seg in snake.split('_').filter(|s| !s.is_empty()) {
        let mut chars = seg.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(c);
            }
        }
    }
    if out.is_empty() {
        "AppCore".to_string()
    } else {
        out
    }
}

pub fn scaffold_erminea_project(
    target_dir: &Path,
    mod_name: &str,
    force: bool,
) -> Result<Vec<PathBuf>, String> {
    let mod_name = sanitize_module_name(mod_name)?;
    let table_name = format!("{}Table", to_pascal_case(&mod_name));

    let spec_rel = PathBuf::from("spec").join(format!("{mod_name}.spec.ermn"));
    let sched_rel = PathBuf::from("spec").join(format!("{mod_name}.sched.ermn"));
    let main_rel = PathBuf::from("src").join("main.c");
    let make_rel = PathBuf::from("Makefile");
    let gitignore_rel = PathBuf::from(".gitignore");

    for rel in [&spec_rel, &sched_rel, &main_rel, &make_rel, &gitignore_rel] {
        let full = target_dir.join(rel);
        if full.exists() && !force {
            return Err(format!(
                "`{}` already exists (pass `--force` to overwrite)",
                full.display()
            ));
        }
    }

    fs::create_dir_all(target_dir.join("spec"))
        .map_err(|e| format!("failed creating `spec/`: {e}"))?;
    fs::create_dir_all(target_dir.join("src"))
        .map_err(|e| format!("failed creating `src/`: {e}"))?;
    fs::create_dir_all(target_dir.join("generated"))
        .map_err(|e| format!("failed creating `generated/`: {e}"))?;

    let spec_content = render_spec_template(&mod_name, &table_name);
    let sched_content = render_sched_template(&mod_name, &table_name);
    let main_content = render_main_c_template(&mod_name, &table_name);
    let make_content = render_makefile_template(&mod_name);
    let gitignore_content = "build/\ngenerated/\n.erminea-cache/\n*.o\n";

    let files = [
        (target_dir.join(&spec_rel), spec_content),
        (target_dir.join(&sched_rel), sched_content),
        (target_dir.join(&main_rel), main_content),
        (target_dir.join(&make_rel), make_content),
        (target_dir.join(&gitignore_rel), gitignore_content.to_string()),
    ];

    let mut written = Vec::with_capacity(files.len());
    for (path, content) in files {
        fs::write(&path, content)
            .map_err(|e| format!("failed writing `{}`: {e}", path.display()))?;
        written.push(path);
    }
    Ok(written)
}

fn render_spec_template(m: &str, tbl: &str) -> String {
    format!(
        r#";; Erminea Host Specification (`spec/{m}.spec.ermn`)
;; Logical schema & Bitwuzla-proved procedures (physical layout lives in `{m}.sched.ermn`).

(host_spec {m}
  (table {tbl}
    (cap 1024)
    ;; Hot lookup fields
    (field key_hash  u32)
    (field tag       u16)
    (field flags     u16)
    (field value     u32)
    (field hits      u32)
    ;; Cold audit metadata (separated automatically by `erminea autotune-host`)
    (field audit_seq u64)
    (field audit_ts  u64))

  (context rt_hot
    (forbid alloc lock syscall))

  (single_owner
    (target {tbl})

    (pass lookup_hot
      (ctx rt_hot)
      (read  key_hash tag flags value)
      (write hits))

    (pass cold_audit
      (ctx rt_hot)
      (read  audit_ts)
      (write audit_seq))

    ;; 1. 4-way set-associative lookup with multi-output `(out u32)` value pointer.
    ;;    Bitwuzla proves definite assignment of `val_out` across every return path.
    (proc probe_4way
      (ctx rt_hot)
      (read  key_hash tag flags value)
      (write hits)
      (params
        (set_base u32)
        (needle_hash u32)
        (needle_tag u16)
        (val_out (out u32)))
      (returns u32)
      (requires {{ set_base <= 1020 }})
      (ensures  {{ result == 4294967295 || (result >= set_base && result < set_base + 4) }})
      (set_out val_out 0)
      (for way 0 4
        (let idx u32 {{ set_base + way }})
        (when {{ flags[idx] != 0 && key_hash[idx] == needle_hash && tag[idx] == needle_tag }}
          (when {{ hits[idx] < 4294967295 }}
            (set_col hits idx {{ hits[idx] + 1 }}))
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
      (for i 0 1024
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
      (ensures  {{ result == 0 || (result == pos + 8 && result <= pkt_len) }})
      (set_out tag_out 0)
      (set_out val_out 0)
      (when {{ pkt_len - pos < 8 }}
        (return 0))
      (let pay_len u16 {{ read_u16_le(pkt, pos + 2) }})
      (when {{ to_u32(pay_len) != 4 }}
        (return 0))
      (set_out tag_out {{ read_u16_le(pkt, pos) }})
      (set_out val_out {{ read_u32_le(pkt, pos + 4) }})
      (return {{ pos + 8 }}))

    ;; 4. Round-trip proved 8-byte wire frame encoder (`write_u16_le` / `write_u32_le`).
    (proc encode_frame_u32
      (ctx rt_hot)
      (params
        (out_buf (mut_slice u8 out_cap))
        (out_cap u32)
        (tag_in u16)
        (val_in u32))
      (returns u32)
      (requires {{ out_cap >= 8 }})
      (ensures  {{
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
        r#"#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "../generated/{m}_host.h"

static inline uint64_t now_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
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
CFLAGS       ?= -std=c11 -O2 -march=native -Wall -Wextra -Werror
BENCH_CFLAGS ?= $(CFLAGS) -DNDEBUG

SPEC    := spec/{m}.spec.ermn
SCHED   := spec/{m}.sched.ermn
GEN_HDR := generated/{m}_host.h
BIN     := build/{m}_app

.PHONY: all prove codegen build run bench autotune clean

all: run

prove:
	$(ERMINEA) prove-host $(SPEC) $(SCHED)

codegen: $(GEN_HDR)

$(GEN_HDR): $(SPEC) $(SCHED)
	@mkdir -p generated
	$(ERMINEA) emit-host-c $(SPEC) $(SCHED) $(GEN_HDR)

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
