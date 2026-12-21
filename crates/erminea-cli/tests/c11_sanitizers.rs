//! Integration tests verifying UBSan/TSan safety of emitted C11, Rust/Wasm host codegen,
//! MCP stdio framing (newline & Content-Length), `fmt`, and `probe`.

use erminea_ir::host_proto_c::emit_host_protocol_c11_header;
use erminea_spec::host_proto::{load_host_schedule_sexp, load_host_spec_sexp};
use erminea_spec::json::{parse_json, JsonValue};
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn erminea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_erminea")
}

fn clang_available() -> bool {
    Command::new("clang")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn ubsan_c11_arithmetic_casts_enum_bitflags_let_match_and_starts_with() {
    if !clang_available() {
        eprintln!("[SKIP] clang not available");
        return;
    }

    let spec_src = r#"
        (host_spec ubsan_edge_demo
          (enum Mode Zero WrapDiv ShiftCast)
          (bitflags Flags Read Write Exec)
          (table Cells (cap 8)
            (field mode  u8  (enum Mode))
            (field flags u8  (bitflags Flags))
            (field s16   i16)
            (field s32   i32)
            (field fval  f32))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Cells)
            (proc edge_ops
              (ctx rt)
              (read mode flags)
              (write s16 s32 fval)
              (params (idx u32) (a16 i16) (b16 i16) (a32 i32) (b32 i32) (fv f32))
              (returns i32)
              (requires { idx < 8 })
              (let m u8 { mode[idx] })
              (match m
                (Mode_Zero
                  (let w16 i16 { a16 * b16 })
                  (set_col s16 idx w16)
                  (return { to_i32(w16) }))
                (Mode_WrapDiv
                  (let d i32 { a32 / b32 })
                  (let n i32 { -a32 })
                  (let ab i32 { abs(a32) })
                  (set_col s32 idx { (d + n) + ab })
                  (return { let t = s32[idx] in t }))
                (Mode_ShiftCast
                  (let shl i32 { a32 << 2 })
                  (let shr i32 { a32 >> 2 })
                  (let c32 i32 { to_i32(fv) })
                  (let c16 i16 { to_i16(fv) })
                  (let cu8 u8  { to_u8(fv) })
                  (set_col s16 idx c16)
                  (set_col s32 idx { (shl + shr) + (c32 + to_i32(cu8)) })
                  (return { s32[idx] }))
                (else
                  (return 0))))))
    "#;
    let sched_src = "(host_schedule ubsan_soa (layout Cells (mode soa)))";
    let spec = load_host_spec_sexp(spec_src).expect("parse ubsan spec");
    let sched = load_host_schedule_sexp(sched_src).expect("parse ubsan sched");
    let hdr = emit_host_protocol_c11_header(&spec, &sched);

    let tmp = TempDir::new("erminea_ubsan");
    fs::write(tmp.path().join("ubsan_host.h"), &hdr).unwrap();
    let driver = r#"
        #include "ubsan_host.h"
        #include <assert.h>
        #include <limits.h>
        #include <math.h>
        #include <stdint.h>
        #include <stdio.h>

        int main(void) {
            Cells tbl;
            ubsan_edge_demo_init(&tbl);

            /* 1. i16 wrapping multiplication: 30000 * 30000 */
            Cells_set_mode(&tbl, 0u, UBSAN_EDGE_DEMO_Mode_Zero);
            Cells_set_flags(&tbl, 0u, UBSAN_EDGE_DEMO_Flags_Read);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 0u, 30000, 30000, 0, 1, 0.0f);

            /* 2. INT32_MIN negation, abs, and division by -1 */
            Cells_set_mode(&tbl, 1u, UBSAN_EDGE_DEMO_Mode_WrapDiv);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 1u, 0, 0, INT32_MIN, -1, 0.0f);

            /* 3. Signed shifts of negative value + f32->int edge casts (NaN, 1e20f, -1e20f) */
            Cells_set_mode(&tbl, 2u, UBSAN_EDGE_DEMO_Mode_ShiftCast);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 2u, 0, 0, -16, 1, NAN);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 2u, 0, 0, -16, 1, 1e20f);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 2u, 0, 0, -16, 1, -1e20f);

            /* 4. Direct call to erminea_starts_with with off = 100 > s_len = 4 */
            const uint8_t buf[4] = { 'a', 'b', 'c', 'd' };
            assert(!erminea_starts_with(buf, 4u, 100u, "ab", 2u));
            assert(erminea_starts_with(buf, 4u, 0u, "ab", 2u));

            puts("ubsan_ok");
            return 0;
        }
    "#;
    let c_path = tmp.path().join("driver.c");
    let bin_path = tmp.path().join("ubsan_bin");
    fs::write(&c_path, driver).unwrap();

    let build = Command::new("clang")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
        ])
        .arg(tmp.path())
        .arg(&c_path)
        .arg("-lm")
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("spawn clang UBSan");
    assert!(
        build.status.success(),
        "clang UBSan build failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&bin_path).output().expect("run UBSan binary");
    assert!(
        run.status.success(),
        "UBSan binary failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("ubsan_ok"));
}

#[test]
fn tsan_async_dma_ring_aos_and_soa_stress_is_race_free() {
    if !clang_available() {
        eprintln!("[SKIP] clang not available");
        return;
    }

    let root = repo_root();
    let spec_path = root.join("examples/host_lease/async_dma_ring.spec.ermn");
    let tmp = TempDir::new("erminea_tsan");

    let driver = r#"
        #define _POSIX_C_SOURCE 200809L
        #include "ring_host.h"
        #include <pthread.h>
        #include <sched.h>
        #include <stdio.h>
        #include <stdlib.h>

        #define SLOTS 16u
        #define TOTAL_PACKETS 2000u
        #define FRAME_LEN 64u
        #define DMA_CAP 64u

        typedef struct {
            float   *ptr;
            uint32_t len;
            uint32_t slot;
        } DmaReq;

        typedef struct {
            pthread_mutex_t mtx;
            pthread_cond_t  cv_ne;
            pthread_cond_t  cv_nf;
            DmaReq          q[DMA_CAP];
            uint32_t        head, tail, count;
            bool            stop;
            PacketSlots    *tbl;
        } DmaEng;

        static void submit_cb(float *p, uint32_t len, uint32_t slot, void *ctx) {
            DmaEng *e = (DmaEng *)ctx;
            pthread_mutex_lock(&e->mtx);
            while (e->count == DMA_CAP) pthread_cond_wait(&e->cv_nf, &e->mtx);
            e->q[e->tail] = (DmaReq){ p, len, slot };
            e->tail = (e->tail + 1u) % DMA_CAP;
            e->count++;
            pthread_cond_signal(&e->cv_ne);
            pthread_mutex_unlock(&e->mtx);
        }

        static void *dma_fn(void *arg) {
            DmaEng *e = (DmaEng *)arg;
            for (;;) {
                pthread_mutex_lock(&e->mtx);
                while (e->count == 0u && !e->stop) pthread_cond_wait(&e->cv_ne, &e->mtx);
                if (e->count == 0u && e->stop) {
                    pthread_mutex_unlock(&e->mtx);
                    break;
                }
                DmaReq r = e->q[e->head];
                e->head = (e->head + 1u) % DMA_CAP;
                e->count--;
                pthread_cond_signal(&e->cv_nf);
                pthread_mutex_unlock(&e->mtx);

                float seed = r.ptr[0];
                for (uint32_t k = 0; k < r.len; ++k) r.ptr[k] = seed + (float)k;
                if (!async_dma_ring_complete_dma(e->tbl, r.slot)) abort();
            }
            return NULL;
        }

        typedef struct {
            PacketSlots     *tbl;
            DmaEng          *dma;
            _Atomic bool     done;
            _Atomic uint64_t sub;
            _Atomic uint64_t ok;
            _Atomic uint64_t stale;
        } Shared;

        static void *prod_fn(void *arg) {
            Shared *sh = (Shared *)arg;
            uint32_t cur = 0u;
            for (uint64_t seq = 1u; seq <= TOTAL_PACKETS; ++seq) {
                if ((seq % 100u) == 0u) async_dma_ring_bump_epoch(sh->tbl);
                async_dma_ring_begin_fill_view_t fv;
                while (!async_dma_ring_begin_fill(sh->tbl, cur, &fv)) {
                    cur = (cur + 1u) % SLOTS;
                    sched_yield();
                }
                *fv.seq_id = seq;
                *fv.frame_len = FRAME_LEN;
                *fv.flags = 1u;
                fv.pcm_buf[0] = (float)(seq & 255u);
                if (!async_dma_ring_submit_dma(sh->tbl, cur, submit_cb, sh->dma)) abort();
                atomic_fetch_add_explicit(&sh->sub, 1u, memory_order_release);
                cur = (cur + 1u) % SLOTS;
            }
            atomic_store_explicit(&sh->done, true, memory_order_release);
            return NULL;
        }

        static void *rt_fn(void *arg) {
            Shared *sh = (Shared *)arg;
            for (;;) {
                uint64_t ok = atomic_load_explicit(&sh->ok, memory_order_relaxed);
                uint64_t st = atomic_load_explicit(&sh->stale, memory_order_relaxed);
                bool done = atomic_load_explicit(&sh->done, memory_order_acquire);
                uint64_t sub = atomic_load_explicit(&sh->sub, memory_order_acquire);
                if (done && (ok + st) == sub) break;

                for (uint32_t s = 0u; s < SLOTS; ++s) {
                    async_dma_ring_acquire_rt_view_t rv;
                    ermn_step_status_t status = async_dma_ring_acquire_rt(sh->tbl, s, &rv);
                    if (status == ERMN_STEP_STALE_RECLAIMED) {
                        atomic_fetch_add_explicit(&sh->stale, 1u, memory_order_relaxed);
                        continue;
                    }
                    if (status != ERMN_STEP_OK) continue;
                    float base = (float)((*rv.seq_id) & 255u);
                    if (*rv.frame_len != FRAME_LEN) abort();
                    for (uint32_t k = 0; k < FRAME_LEN; ++k) {
                        if (rv.pcm_buf[k] != base + (float)k) abort();
                    }
                    if (!async_dma_ring_release_rt(sh->tbl, s)) abort();
                    atomic_fetch_add_explicit(&sh->ok, 1u, memory_order_relaxed);
                }
                sched_yield();
            }
            return NULL;
        }

        static PacketSlots g_tbl;

        int main(void) {
            async_dma_ring_init(&g_tbl);
            DmaEng dma = {
                .mtx = PTHREAD_MUTEX_INITIALIZER,
                .cv_ne = PTHREAD_COND_INITIALIZER,
                .cv_nf = PTHREAD_COND_INITIALIZER,
                .head = 0u, .tail = 0u, .count = 0u, .stop = false, .tbl = &g_tbl,
            };
            Shared sh;
            sh.tbl = &g_tbl;
            sh.dma = &dma;
            atomic_init(&sh.done, false);
            atomic_init(&sh.sub, 0u);
            atomic_init(&sh.ok, 0u);
            atomic_init(&sh.stale, 0u);

            pthread_t td, tr, tp;
            pthread_create(&td, NULL, dma_fn, &dma);
            pthread_create(&tr, NULL, rt_fn, &sh);
            pthread_create(&tp, NULL, prod_fn, &sh);
            pthread_join(tp, NULL);
            pthread_join(tr, NULL);

            pthread_mutex_lock(&dma.mtx);
            dma.stop = true;
            pthread_cond_signal(&dma.cv_ne);
            pthread_mutex_unlock(&dma.mtx);
            pthread_join(td, NULL);

            printf("tsan_ok=%llu\n", (unsigned long long)(atomic_load(&sh.ok) + atomic_load(&sh.stale)));
            return 0;
        }
    "#;
    let c_path = tmp.path().join("tsan_driver.c");
    fs::write(&c_path, driver).unwrap();

    for layout in ["layout_aos.sched.ermn", "layout_soa.sched.ermn"] {
        let sched_path = root.join("examples/host_lease").join(layout);
        let hdr_path = tmp.path().join("ring_host.h");
        let emit = Command::new(erminea_bin())
            .args(["emit-host-c"])
            .arg(&spec_path)
            .arg(&sched_path)
            .arg(&hdr_path)
            .output()
            .expect("run emit-host-c");
        assert!(
            emit.status.success(),
            "emit-host-c failed for {layout}:\n{}",
            String::from_utf8_lossy(&emit.stderr)
        );

        let bin_path = tmp.path().join(format!("tsan_{layout}"));
        let build = Command::new("clang")
            .args([
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                "-fsanitize=thread",
                "-fno-sanitize-recover=all",
                "-I",
            ])
            .arg(tmp.path())
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .expect("spawn clang TSan");
        if !build.status.success() {
            let stderr = String::from_utf8_lossy(&build.stderr);
            if stderr.contains("cannot find -lclang_rt.tsan")
                || stderr.contains("libclang_rt.tsan")
                || stderr.contains("unsupported option '-fsanitize=thread'")
            {
                eprintln!("[SKIP] TSan runtime unavailable on this toolchain: {stderr}");
                return;
            }
            panic!("clang TSan build failed for {layout}:\n{stderr}");
        }

        let run = Command::new(&bin_path).output().expect("run TSan binary");
        assert!(
            run.status.success(),
            "TSan binary failed for {layout}:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(String::from_utf8_lossy(&run.stdout).contains("tsan_ok=2000"));
    }
}

#[test]
fn emit_host_rust_compiles_and_runs_across_aos_soa_and_groups() {
    let tmp = TempDir::new("erminea_host_rust");
    let spec_path = tmp.path().join("counter.spec.ermn");
    fs::write(
        &spec_path,
        r#"
        (host_spec rust_demo
          (table Slots (cap 8)
            (field tag   u32 (class hot))
            (field hits  u32 (class hot))
            (field audit u64 (class cold)))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Slots)
            (proc bump_if_match
              (ctx rt)
              (read tag)
              (write hits)
              (params (idx u32) (needle u32))
              (returns u32)
              (requires { idx < 8 })
              (when { tag[idx] == needle && hits[idx] < 4294967295 }
                (set_col hits idx { hits[idx] + 1 })
                (return { hits[idx] }))
              (return 0))))
        "#,
    )
    .unwrap();

    let layouts = [
        ("aos", "(host_schedule s_aos (layout Slots (mode aos)))"),
        ("soa", "(host_schedule s_soa (layout Slots (mode soa)))"),
        (
            "groups",
            "(host_schedule s_grp (layout Slots (mode (groups (hot tag hits) (cold audit)))))",
        ),
    ];
    for (name, sched_src) in layouts {
        let sched_path = tmp.path().join(format!("{name}.sched.ermn"));
        let out_rs = tmp.path().join(format!("gen_{name}.rs"));
        fs::write(&sched_path, sched_src).unwrap();

        let emit = Command::new(erminea_bin())
            .args(["emit-host-rust"])
            .arg(&spec_path)
            .arg(&sched_path)
            .arg(&out_rs)
            .arg("--json")
            .output()
            .expect("run emit-host-rust");
        assert!(
            emit.status.success(),
            "emit-host-rust failed for {name}:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&emit.stdout),
            String::from_utf8_lossy(&emit.stderr)
        );
        let j = parse_json(&String::from_utf8_lossy(&emit.stdout)).expect("parse emit-host-rust json");
        assert_eq!(j.get("ok").and_then(JsonValue::as_bool), Some(true));

        let harness_rs = tmp.path().join(format!("harness_{name}.rs"));
        let harness_src = format!(
            "#[path = {:?}]\nmod gen;\nfn main() {{\n    let mut t = gen::Slots::new();\n    t.set_tag(2, 0xCAFE);\n    t.set_hits(2, 4);\n    assert_eq!(t.proc_bump_if_match(2, 0xCAFE), 5);\n    assert_eq!(t.proc_bump_if_match(2, 0xDEAD), 0);\n    assert_eq!(t.get_hits(2), 5);\n}}\n",
            out_rs.to_string_lossy()
        );
        fs::write(&harness_rs, harness_src).unwrap();
        let bin = tmp.path().join(format!("bin_{name}"));
        let rustc = Command::new("rustc")
            .args(["--edition", "2021", "-D", "warnings", "-o"])
            .arg(&bin)
            .arg(&harness_rs)
            .output()
            .expect("invoke rustc");
        assert!(
            rustc.status.success(),
            "rustc failed for {name}:\n{}",
            String::from_utf8_lossy(&rustc.stderr)
        );
        assert!(Command::new(&bin).status().unwrap().success());
    }
}

#[test]
fn emit_host_wasm_produces_valid_wasm_and_loader() {
    let tmp = TempDir::new("erminea_host_wasm");
    let spec_path = tmp.path().join("wasm_demo.spec.ermn");
    let sched_path = tmp.path().join("wasm_demo.sched.ermn");
    let out_wasm = tmp.path().join("wasm_demo.wasm");
    fs::write(
        &spec_path,
        r#"
        (host_spec wasm_demo
          (table Regs (cap 4) (field acc u32))
          (context rt (forbid alloc lock syscall))
          (single_owner (target Regs)
            (proc add_acc (ctx rt) (write acc) (params (idx u32) (delta u32)) (returns u32)
              (requires { idx < 4 })
              (set_col acc idx { acc[idx] + delta })
              (return { acc[idx] }))))
        "#,
    )
    .unwrap();
    fs::write(&sched_path, "(host_schedule s (layout Regs (mode soa)))").unwrap();

    let emit = Command::new(erminea_bin())
        .args(["emit-host-wasm"])
        .arg(&spec_path)
        .arg(&sched_path)
        .arg(&out_wasm)
        .arg("--json")
        .output()
        .expect("run emit-host-wasm");
    assert!(
        emit.status.success(),
        "emit-host-wasm failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );
    let bytes = fs::read(&out_wasm).expect("read .wasm");
    assert!(bytes.len() >= 8 && &bytes[0..4] == b"\0asm", "bad wasm magic bytes");
    let loader = tmp.path().join("wasm_demo_wasm.mjs");
    assert!(loader.is_file(), "missing companion loader `{}`", loader.display());
}

#[test]
fn mcp_roundtrip_newline_and_content_length_framing() {
    let probe_spec = repo_root()
        .join("examples/domain_probes/dsp_mod_graph.spec.ermn")
        .to_string_lossy()
        .into_owned();
    let reqs = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#.to_string(),
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"erminea_doctor","arguments":{}}}"#.to_string(),
        format!(
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"erminea_probe","arguments":{{"spec_path":"{probe_spec}"}}}}}}"#
        ),
    ];

    // 1. Newline-delimited JSON-RPC
    let mut child = Command::new(erminea_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn erminea mcp (newline)");
    {
        let mut stdin = child.stdin.take().unwrap();
        for r in &reqs {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "mcp newline exit failed: {:?}", out.status);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 4, "notification must emit no reply; got:\n{stdout}");
    let r2 = parse_json(lines[1]).unwrap();
    let tools = r2.get("result").and_then(|r| r.get("tools")).and_then(JsonValue::as_array).unwrap();
    assert_eq!(tools.len(), 8);
    let r4 = parse_json(lines[3]).unwrap();
    assert_eq!(
        r4.get("result").and_then(|r| r.get("isError")).and_then(JsonValue::as_bool),
        Some(false)
    );

    // 2. Content-Length framed JSON-RPC
    let mut framed_in = String::new();
    for r in &reqs {
        framed_in.push_str(&format!("Content-Length: {}\r\n\r\n{}", r.len(), r));
    }
    let mut child2 = Command::new(erminea_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn erminea mcp (Content-Length)");
    {
        let mut stdin = child2.stdin.take().unwrap();
        stdin.write_all(framed_in.as_bytes()).unwrap();
    }
    let out2 = child2.wait_with_output().unwrap();
    assert!(out2.status.success());
    let mut rest = out2.stdout.as_slice();
    let mut replies = Vec::new();
    while !rest.is_empty() {
        let header_end = rest
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("Content-Length header terminator");
        let hdr = std::str::from_utf8(&rest[..header_end]).unwrap();
        let len: usize = hdr.strip_prefix("Content-Length: ").unwrap().trim().parse().unwrap();
        let body = &rest[header_end + 4..header_end + 4 + len];
        replies.push(parse_json(std::str::from_utf8(body).unwrap()).unwrap());
        rest = &rest[header_end + 4 + len..];
    }
    assert_eq!(replies.len(), 4);
    assert_eq!(replies[0].get("id").and_then(JsonValue::as_i64), Some(1));
    assert_eq!(replies[3].get("id").and_then(JsonValue::as_i64), Some(4));
}

#[test]
fn fmt_preserves_comments_infix_canonical_equiv_and_is_idempotent() {
    let tmp = TempDir::new("erminea_fmt");
    let file = tmp.path().join("sample.ermn");
    let messy = ";; Top comment\n(spec   demo\n  ;; Keep me\n  (table  T (key id u32) (capacity 4) (col x f32 (range 0.0 1.0)))\n  (kernel k (table T)\n    (update x {  let  y =  x  + 1.0  in   y * 2.0  })))\n";
    fs::write(&file, messy).unwrap();

    let before_canon = Command::new(erminea_bin())
        .args(["canon-sexp"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(before_canon.status.success());

    let check_dirty = Command::new(erminea_bin())
        .args(["fmt", "--check"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(!check_dirty.status.success(), "dirty file should fail fmt --check");

    let run_fmt = Command::new(erminea_bin())
        .args(["fmt", "--json"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(run_fmt.status.success());
    let formatted = fs::read_to_string(&file).unwrap();
    assert!(formatted.contains(";; Top comment"));
    assert!(formatted.contains(";; Keep me"));
    assert!(formatted.contains("{ let y = x + 1.0 in y * 2.0 }"));

    let after_canon = Command::new(erminea_bin())
        .args(["canon-sexp"])
        .arg(&file)
        .output()
        .unwrap();
    assert_eq!(before_canon.stdout, after_canon.stdout);

    let check_clean = Command::new(erminea_bin())
        .args(["fmt", "--check", "--json"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(check_clean.status.success(), "formatted file must pass --check");
}

#[test]
fn probe_detects_vacuity_underconstraint_determinism_and_accepts_dsp_mod_graph() {
    let tmp = TempDir::new("erminea_probe");

    // 1. Vacuous requires
    let vac_path = tmp.path().join("vac.spec.ermn");
    fs::write(
        &vac_path,
        r#"
        (host_spec vac_demo
          (table T (cap 4) (field x u32))
          (context rt (forbid alloc))
          (single_owner (target T)
            (proc bad_req (ctx rt) (params (a u32)) (returns u32)
              (requires { a > 10 && a < 5 })
              (return a))))
        "#,
    )
    .unwrap();
    let vac_out = Command::new(erminea_bin())
        .args(["probe"])
        .arg(&vac_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(!vac_out.status.success());
    let vac_json = parse_json(&String::from_utf8_lossy(&vac_out.stdout)).unwrap();
    assert_eq!(vac_json.get("ok").and_then(JsonValue::as_bool), Some(false));

    // 2. Under-constrained vs deterministic ensures
    let det_path = tmp.path().join("det.spec.ermn");
    fs::write(
        &det_path,
        r#"
        (host_spec det_demo
          (table T (cap 4) (field x u32))
          (context rt (forbid alloc))
          (single_owner (target T)
            (proc under (ctx rt) (params (a u32)) (returns u32)
              (ensures { result >= a })
              (return { a + 1 }))
            (proc exact (ctx rt) (params (a u32)) (returns u32)
              (requires { a < 100 })
              (ensures { result == a + 1 })
              (return { a + 1 }))))
        "#,
    )
    .unwrap();
    let det_out = Command::new(erminea_bin())
        .args(["probe"])
        .arg(&det_path)
        .arg("--json")
        .output()
        .unwrap();
    let det_str = String::from_utf8_lossy(&det_out.stdout);
    let _det_json = parse_json(&det_str).expect("parse probe json");
    assert!(det_str.contains("under"), "probe output should inspect `under`: {det_str}");
    assert!(det_str.contains("exact"), "probe output should inspect `exact`: {det_str}");

    // 3. Real example: dsp_mod_graph.spec.ermn must return ok: true
    let dsp_path = repo_root().join("examples/domain_probes/dsp_mod_graph.spec.ermn");
    let dsp_out = Command::new(erminea_bin())
        .args(["probe"])
        .arg(&dsp_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        dsp_out.status.success(),
        "probe dsp_mod_graph failed:\n{}\n{}",
        String::from_utf8_lossy(&dsp_out.stdout),
        String::from_utf8_lossy(&dsp_out.stderr)
    );
    let dsp_json = parse_json(&String::from_utf8_lossy(&dsp_out.stdout)).unwrap();
    assert_eq!(dsp_json.get("ok").and_then(JsonValue::as_bool), Some(true));
}

#[test]
fn autotune_host_json_mode_and_include_loader() {
    let tmp = TempDir::new("erminea_autotune_json");
    let table_path = tmp.path().join("table.ermn");
    fs::write(
        &table_path,
        "(table T (cap 64)\n  (field a u32 (class hot))\n  (field b u32 (class cold)))\n",
    )
    .unwrap();
    let spec_path = tmp.path().join("inc_host.spec.ermn");
    fs::write(
        &spec_path,
        r#"
(host_spec inc_tune_demo
  (include "table.ermn")
  (context rt (forbid alloc lock syscall))
  (single_owner (target T)
    (proc sum_hot
      (ctx rt)
      (read a)
      (params (n u32))
      (returns u32)
      (requires { n <= 64 })
      (var acc u32 0)
      (for i 0 n
        (set_var acc { acc + a[i] }))
      (return acc))))
"#,
    )
    .unwrap();

    let out = Command::new(erminea_bin())
        .args(["autotune-host"])
        .arg(&spec_path)
        .args(["--trials", "1", "--no-loop-tune", "--json"])
        .output()
        .expect("run autotune-host --json");
    assert!(
        out.status.success(),
        "autotune-host --json failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed = parse_json(&String::from_utf8_lossy(&out.stdout)).expect("parse autotune-host json");
    assert_eq!(parsed.get("ok").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(
        parsed.get("spec").and_then(JsonValue::as_str),
        Some("inc_tune_demo")
    );
    assert!(parsed
        .get("winner_schedule")
        .and_then(JsonValue::as_str)
        .is_some());
}

#[test]
fn wave5_narrow_multi_reduce_template_pipeline_and_bundle_rs_end_to_end() {
    let tmp = TempDir::new("erminea_wave5_e2e");
    let spec_path = tmp.path().join("wave5_demo.spec.sexp");
    fs::write(
        &spec_path,
        r#"
(spec wave5_demo
  (table T (key id u32) (capacity 512)
    (col byte_c u8)
    (col half_u u16)
    (col half_i i16)
    (col rgba   u32 (range 0 4294967295))
    (col val    f32 (range -10.0 10.0))
    (col pref   u32 (range 0 4294967295)))

  (kernel k_pack_and_multi_red (table T)
    (equivalence (max_abs_err 0.001))
    (reduce add val)
    (reduce max val)
    (update byte_c (+ byte_c 3))
    (update half_i (- half_i 10))
    (update rgba (pack_u8x4 (unpack_u8 rgba 0) (unpack_u8 rgba 1) 12 255)))

  (kernel_template add_const_tpl (col delta)
    (table T)
    (equivalence (exact_bits))
    (update col (+ col delta)))

  (instantiate_kernel k_step1 add_const_tpl (byte_c 5))
  (instantiate_kernel k_step2 add_const_tpl (byte_c 10))

  (pipeline two_step_pipe (table T) (steps k_step1 k_step2))

  (kernel k_scan (table T)
    (equivalence (exact_bits))
    (scan exclusive add pref byte_c)))
"#,
    )
    .unwrap();

    let out_dir = tmp.path().join("bundle");
    let emit = Command::new(erminea_bin())
        .args(["emit-bundle"])
        .arg(&spec_path)
        .args(["--out-dir"])
        .arg(&out_dir)
        .output()
        .expect("run emit-bundle");
    assert!(
        emit.status.success(),
        "wave5 emit-bundle failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );

    let bundle_rs = out_dir.join("wave5_demo_bundle.rs");
    assert!(bundle_rs.is_file(), "expected {}", bundle_rs.display());
    let rustc_out = Command::new("rustc")
        .args(["--edition", "2021", "--crate-type", "lib", "-D", "warnings"])
        .arg(&bundle_rs)
        .arg("-o")
        .arg(tmp.path().join("libwave5_demo_bundle.rlib"))
        .output()
        .expect("run rustc on bundle.rs");
    assert!(
        rustc_out.status.success(),
        "rustc failed on wave5_demo_bundle.rs:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let webgpu_mjs = fs::read_to_string(out_dir.join("wave5_demo_webgpu.mjs"))
        .expect("read webgpu mjs");
    assert!(webgpu_mjs.contains("fn scan_wg_local"), "missing scan_wg_local in _webgpu.mjs");
    assert!(webgpu_mjs.contains("fn scan_wg_spine"), "missing scan_wg_spine in _webgpu.mjs");
    assert!(webgpu_mjs.contains("fn scan_wg_scatter"), "missing scan_wg_scatter in _webgpu.mjs");
    assert!(
        webgpu_mjs.contains("erminea_wave5_demo_pipeline_two_step_pipe"),
        "missing pipeline helper in _webgpu.mjs"
    );

    let c_harness = tmp.path().join("wave5_harness.c");
    fs::write(
        &c_harness,
        r#"
#include "wave5_demo_bundle.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t N = 512u;
    uint32_t byte_c[512], half_u[512], rgba[512], pref[512];
    int32_t half_i[512];
    float val[512];
    for (size_t i = 0; i < N; ++i) {
        byte_c[i] = (uint32_t)(i & 0xFFu);
        half_u[i] = (uint32_t)i;
        half_i[i] = (int32_t)i - 256;
        rgba[i] = 0x11223344u;
        val[i] = (float)((int32_t)(i % 10u) - 3);
        pref[i] = 0u;
    }

    wave5_demo_columns cols = {
        .byte_c = byte_c,
        .half_u = half_u,
        .half_i = half_i,
        .rgba = rgba,
        .val = val,
        .pref = pref,
    };

    ErmineaRuntime rt;
    if (wave5_demo_init_static(&rt) != 0) {
        fprintf(stderr, "init_static failed\n");
        return 1;
    }
    float red_out[512] = {0};
    if (wave5_demo_dispatch(&rt, &cols, N, false, ERMINEA_BACKEND_CPU, red_out, NULL) != 0) {
        fprintf(stderr, "k_pack_and_multi_red dispatch failed\n");
        return 2;
    }
    double expected_sum = 0.0;
    float expected_max = -1e30f;
    for (size_t i = 0; i < N; ++i) {
        expected_sum += (double)val[i];
        if (val[i] > expected_max) expected_max = val[i];
    }
    if (fabs((double)red_out[0] - expected_sum) > 0.5) {
        fprintf(stderr, "sum mismatch: got=%f expected=%f\n", red_out[0], expected_sum);
        return 3;
    }
    if (fabsf(red_out[1] - expected_max) > 0.01f) {
        fprintf(stderr, "max mismatch: got=%f expected=%f\n", red_out[1], expected_max);
        return 4;
    }
    if (rgba[0] != 0xFF0C3344u) {
        fprintf(stderr, "pack_u8x4 mismatch: got=0x%08x\n", rgba[0]);
        return 5;
    }
    if (byte_c[255] != 2u) {
        fprintf(stderr, "u8 mask mismatch: got=%u expected=2\n", byte_c[255]);
        return 6;
    }
    uint32_t before = byte_c[0];
    if (erminea_wave5_demo_pipeline_two_step_pipe(&cols, N, NULL, NULL) != 0) {
        fprintf(stderr, "pipeline_two_step_pipe failed\n");
        return 7;
    }
    if (byte_c[0] != ((before + 15u) & 0xFFu)) {
        fprintf(stderr, "pipeline mismatch: got=%u expected=%u\n", byte_c[0], (before + 15u) & 0xFFu);
        return 8;
    }
    erminea_rt_destroy(&rt);
    printf("wave5_e2e_ok=1 sum=%.2f max=%.2f\n", red_out[0], red_out[1]);
    return 0;
}
"#,
    )
    .unwrap();

    let bin = tmp.path().join("wave5_harness");
    let cc = Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&out_dir)
        .arg(&c_harness)
        .arg(out_dir.join("libwave5_demo_bundle.so"))
        .arg("-Wl,-rpath")
        .arg(&out_dir)
        .arg("-lm")
        .arg("-ldl")
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile wave5 harness");
    assert!(
        cc.status.success(),
        "clang wave5 harness failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin)
        .env("LD_LIBRARY_PATH", &out_dir)
        .output()
        .expect("run wave5 harness");
    assert!(
        run.status.success(),
        "wave5 harness failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn stateless_host_spec_c11_codegen_without_schedule_passes_ubsan_and_strict_prototypes() {
    let tmp = TempDir::new("erminea_stateless_c11");
    let spec_path = tmp.path().join("pure_codec.spec.ermn");
    let hdr_path = tmp.path().join("pure_codec.h");
    fs::write(
        &spec_path,
        r#"
(host_spec pure_codec
  (const MAGIC_TAG u8 0xA5)
  (context pure_parse (forbid alloc lock syscall))
  (single_owner
    (proc magic_tag
      (ctx pure_parse)
      (returns u8)
      (ensures { result == MAGIC_TAG })
      (return MAGIC_TAG))
    (proc parse_tagged_u16_be
      (ctx pure_parse)
      (params (buf (slice u8 len)) (len u32) (out_val (out u16)))
      (returns u8)
      (requires { len <= 4096 })
      (ensures { result <= 1 && (result == 0 ==> out_val == 0) })
      (set_out out_val 0)
      (when { len < 3 } (return 0))
      (when { buf[0] != magic_tag() } (return 0))
      (set_out out_val { read_u16_be(buf, 1) })
      (return 1))))
"#,
    )
    .unwrap();

    let emit = Command::new(erminea_bin())
        .args([
            "emit-host-c",
            spec_path.to_str().unwrap(),
            hdr_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run 2-arg stateless emit-host-c");
    assert!(
        emit.status.success(),
        "stateless emit-host-c failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );
    let j = parse_json(&String::from_utf8_lossy(&emit.stdout)).expect("parse json");
    assert_eq!(j.get("layout").and_then(JsonValue::as_str), Some("stateless"));

    let glue_inc = repo_root().join("host/c");
    let c_harness = tmp.path().join("harness.c");
    fs::write(
        &c_harness,
        r#"
#include <assert.h>
#include "erminea_glue.h"
#include "pure_codec.h"

int main(void) {
    assert(PURE_CODEC_STATELESS == 1);
    assert(pure_codec_req_magic_tag());
    assert(pure_codec_proc_magic_tag() == 0xA5u);

    /* Generated `<prefix>_req_<name>` + external `erminea_glue.h` boundary checks */
    uint32_t n32 = 0u;
    assert(erminea_u32_slice_len(NULL, 0u, &n32) && n32 == 0u);
    assert(pure_codec_req_parse_tagged_u16_be(erminea_u8_slice(NULL, 0u), n32));
    assert(!erminea_u32_slice_len(NULL, 3u, &n32));
    assert(!pure_codec_req_parse_tagged_u16_be(NULL, 3u));
    assert(!pure_codec_req_parse_tagged_u16_be(erminea_u8_slice("x", 1u), 5000u));
    if (sizeof(size_t) > 4u) {
        const size_t huge = ((size_t)UINT32_MAX) + 5u;
        assert(!erminea_u32_slice_len("x", huge, &n32));
    }

    const char pkt[3] = { (char)0xA5, (char)0x12, (char)0x34 };
    uint16_t val = 0u;
    if (!erminea_u32_slice_len(pkt, sizeof(pkt), &n32) ||
        !pure_codec_req_parse_tagged_u16_be(erminea_u8_slice(pkt, sizeof(pkt)), n32)) return 1;
    if (!pure_codec_proc_parse_tagged_u16_be(erminea_u8_slice(pkt, sizeof(pkt)), n32, &val)) return 1;
    if (val != 0x1234u) return 2;
    const uint8_t bad[2] = { 0xA5u, 0x00u };
    if (pure_codec_proc_parse_tagged_u16_be(bad, 2u, &val) != 0u || val != 0u) return 3;
    return 0;
}
"#,
    )
    .unwrap();

    let bin = tmp.path().join("stateless_harness");
    let cc = Command::new("clang")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wstrict-prototypes",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
        ])
        .arg(&glue_inc)
        .arg("-I")
        .arg(tmp.path())
        .arg(&c_harness)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile stateless C11 harness");
    assert!(
        cc.status.success(),
        "clang stateless harness failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin).output().expect("run stateless harness");
    assert!(run.status.success());
}
