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
                  (return 0))))
            (proc u16_and_trigraph
              (ctx rt)
              (params (a u16) (b u16) (buf (slice u8 n)) (n u32))
              (returns u16)
              (requires { n >= 6 })
              (return { if starts_with(buf, 0, "??=") { a * b } else { 0 } }))))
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

            /* 3. Signed shifts of negative value + f32->int edge casts (NaN rejected by req, finite extremes & -0.0f) */
            Cells_set_mode(&tbl, 2u, UBSAN_EDGE_DEMO_Mode_ShiftCast);
            assert(!ubsan_edge_demo_req_edge_ops(&tbl, 2u, 0, 0, -16, 1, NAN));
            assert(!ubsan_edge_demo_req_edge_ops(&tbl, 2u, 0, 0, -16, 1, INFINITY));
            assert(ubsan_edge_demo_req_edge_ops(&tbl, 2u, 0, 0, -16, 1, -0.0f));
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 2u, 0, 0, -16, 1, -0.0f);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 2u, 0, 0, -16, 1, 1e20f);
            (void)ubsan_edge_demo_proc_edge_ops(&tbl, 2u, 0, 0, -16, 1, -1e20f);
            assert(erminea_f32_to_i32(NAN) == 0);
            assert(erminea_f32_to_i16(NAN) == 0);
            assert(erminea_f32_to_u8(NAN) == 0u);
            union { float f; uint32_t u; } negz_abs = { erminea_abs_f32(-0.0f) };
            assert((negz_abs.u & 0x80000000u) == 0u);
            const uint8_t tri_buf[6] = { '?', '?', '=', '?', '?', '/' };
            assert(ubsan_edge_demo_proc_u16_and_trigraph(&tbl, 50000u, 50000u, tri_buf, 6u) == (uint16_t)((50000u * 50000u) & 0xFFFFu));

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
    assert_eq!(tools.len(), 7);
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
    if erminea_ir::probe_mlir_toolchain().0.is_none() {
        return;
    }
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

    let c_harness = tmp.path().join("harness.c");
    fs::write(
        &c_harness,
        r#"
#include <assert.h>
#include "pure_codec.h"

int main(void) {
    assert(PURE_CODEC_STATELESS == 1);
    assert(pure_codec_req_magic_tag());
    assert(pure_codec_proc_magic_tag() == 0xA5u);

    /* Generated `<prefix>_req_<name>` + inlined single-header `size_t -> uint32_t` boundary checks */
    uint32_t n32 = 0u;
    assert(erminea_u32_slice_len(NULL, 0u, &n32) && n32 == 0u);
    assert(pure_codec_req_parse_tagged_u16_be(NULL, 0u));
    assert(!erminea_u32_slice_len(NULL, 3u, &n32) && n32 == 0u);
    assert(!pure_codec_req_parse_tagged_u16_be(NULL, 3u));
    assert(!pure_codec_req_parse_tagged_u16_be((const uint8_t *)"x", 5000u));
    uint8_t mut_buf[4] = { 0u };
    uint32_t cap32 = 99u;
    assert(!erminea_u32_slice_len(mut_buf, sizeof(mut_buf), NULL));
    assert(!erminea_u32_mut_cap(mut_buf, sizeof(mut_buf), NULL));
    assert(erminea_u32_mut_cap(mut_buf, sizeof(mut_buf), &cap32) && cap32 == 4u);
    assert(erminea_u32_mut_cap(NULL, 0u, &cap32) && cap32 == 0u);
    cap32 = 99u;
    assert(!erminea_u32_mut_cap(NULL, 4u, &cap32) && cap32 == 0u);
    if (sizeof(size_t) > 4u) {
        const size_t huge = ((size_t)UINT32_MAX) + 5u;
        assert(!erminea_u32_slice_len("x", huge, &n32));
        cap32 = 99u;
        assert(!erminea_u32_mut_cap(mut_buf, huge, &cap32) && cap32 == 0u);
    }

    const char pkt[3] = { (char)0xA5, (char)0x12, (char)0x34 };
    uint16_t val = 0u;
    if (!erminea_u32_slice_len(pkt, sizeof(pkt), &n32) ||
        !pure_codec_req_parse_tagged_u16_be((const uint8_t *)pkt, n32)) return 1;
    if (!pure_codec_proc_parse_tagged_u16_be((const uint8_t *)pkt, n32, &val)) return 1;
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

#[test]
fn stateful_host_spec_req_rejects_null_before_member_deref_under_ubsan() {
    let tmp = TempDir::new("erminea_stateful_null_req");
    let spec_path = tmp.path().join("tbl_fk.spec.ermn");
    let sched_path = tmp.path().join("tbl_fk.sched.ermn");
    let hdr_path = tmp.path().join("tbl_fk.h");
    fs::write(
        &spec_path,
        r#"
(host_spec tbl_fk
  (foreign_table Lut (cap 8) (field val u32))
  (table MainTbl (cap 16) (field dst u32))
  (context main (forbid alloc lock syscall))
  (single_owner
    (target MainTbl)
    (proc copy_from_lut
      (ctx main)
      (write dst)
      (fk_read (Lut val))
      (params (slot u32) (lut_idx u32))
      (returns void)
      (requires { slot < table_cap && lut_idx < 8 })
      (set_col dst slot { Lut.val[lut_idx] }))))
"#,
    )
    .unwrap();
    fs::write(
        &sched_path,
        "(host_schedule tbl_fk_soa (layout MainTbl (mode soa)))\n",
    )
    .unwrap();

    let emit = Command::new(erminea_bin())
        .args([
            "emit-host-c",
            spec_path.to_str().unwrap(),
            sched_path.to_str().unwrap(),
            hdr_path.to_str().unwrap(),
        ])
        .output()
        .expect("run stateful emit-host-c");
    assert!(
        emit.status.success(),
        "stateful emit-host-c failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );

    let c_harness = tmp.path().join("harness.c");
    fs::write(
        &c_harness,
        r#"
#include <assert.h>
#include <string.h>
#include "tbl_fk.h"

int main(int argc, char **argv) {
    MainTbl tbl;
    Lut lut;
    tbl_fk_init(&tbl);
    Lut_init(&lut);
    Lut_set_val(&lut, 2u, 42u);

    if (argc > 1 && strcmp(argv[1], "--null-tbl") == 0) {
        tbl_fk_proc_copy_from_lut(NULL, &lut, 0u, 2u);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--null-fk") == 0) {
        tbl_fk_proc_copy_from_lut(&tbl, NULL, 0u, 2u);
        return 0;
    }

    assert(!tbl_fk_req_copy_from_lut(NULL, &lut, 0u, 2u));
    assert(!tbl_fk_req_copy_from_lut(&tbl, NULL, 0u, 2u));
    assert(tbl_fk_req_copy_from_lut(&tbl, &lut, 3u, 2u));
    tbl_fk_proc_copy_from_lut(&tbl, &lut, 3u, 2u);
    assert(MainTbl_get_dst(&tbl, 3u) == 42u);
    return 0;
}
"#,
    )
    .unwrap();

    let bin = tmp.path().join("stateful_null_req");
    let cc = Command::new("clang")
        .args([
            "-std=c11",
            "-O0",
            "-g",
            "-Wall",
            "-Wextra",
            "-Wstrict-prototypes",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
        ])
        .arg(tmp.path())
        .arg(&c_harness)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile stateful null-req C11 harness");
    assert!(
        cc.status.success(),
        "clang stateful null-req harness failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let ok_run = Command::new(&bin).output().expect("run stateful valid case");
    assert!(
        ok_run.status.success(),
        "stateful valid case failed:\nstderr={}",
        String::from_utf8_lossy(&ok_run.stderr)
    );

    for flag in ["--null-tbl", "--null-fk"] {
        let null_run = Command::new(&bin)
            .arg(flag)
            .output()
            .expect("run stateful null trap case");
        let stderr = String::from_utf8_lossy(&null_run.stderr);
        assert!(
            !null_run.status.success(),
            "expected assert abort for {flag}, got exit 0"
        );
        assert!(
            stderr.contains("tbl_fk_req_copy_from_lut"),
            "expected `_req_` assert message for {flag}, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("runtime error: member access within null pointer"),
            "hit UBSan null member access before assert for {flag}:\n{stderr}"
        );
    }
}

#[test]
fn cli_unknown_subcommand_exits_nonzero_and_mcp_rejects_invalid_requests_without_hanging() {
    let bad_cmd = Command::new(erminea_bin())
        .arg("definitely-not-a-subcommand")
        .output()
        .expect("run unknown subcommand");
    assert_eq!(bad_cmd.status.code(), Some(1));

    let bad_emit = Command::new(erminea_bin())
        .args(["emit-mlir", "bogus"])
        .output()
        .expect("run invalid emit-mlir");
    assert_eq!(bad_emit.status.code(), Some(1));

    let mut child = Command::new(erminea_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn erminea mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(b"[1, 2, 3]\n{\"jsonrpc\":\"2.0\"}\n").unwrap();
    }
    let out = child.wait_with_output().expect("wait mcp output");
    assert!(out.status.success(), "mcp exited nonzero: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2, "expected 2 immediate -32600 responses, got: {stdout}");
    for line in lines {
        let v = parse_json(line).expect("parse mcp error json");
        assert_eq!(v.get("error").and_then(|e| e.get("code")), Some(&JsonValue::Int(-32600)));
    }
}

#[test]
fn iso_c11_chained_let_linear_size_and_single_owner_array_layouts() {
    let mut let_chain = String::new();
    let_chain.push_str("let v0 = x + x in\n");
    for i in 1..24 {
        let_chain.push_str(&format!("let v{i} = v{} + v{} in\n", i - 1, i - 1));
    }
    let_chain.push_str("v23");
    let host_src = format!(
        r#"
(host_spec deep_let_and_arr
  (table Items (cap 16)
    (field id u32)
    (field tag (array u8 16)))
  (context rt (forbid alloc lock syscall))
  (single_owner (target Items)
    (pass touch_id
      (ctx rt)
      (write id))
    (proc chain_add (ctx rt)
      (params (x u32))
      (returns u32)
      (return {{
        {let_chain}
      }}))))
"#
    );
    let tmp = TempDir::new("erminea_deep_let_arr");
    let spec_p = tmp.path().join("deep.spec.ermn");
    fs::write(&spec_p, &host_src).unwrap();

    // Refuse overwriting source/spec paths (`A20`)
    for bad_out in ["foo.spec.ermn", "foo.sched.ermn", "foo.sexp"] {
        let refused = Command::new(erminea_bin())
            .args(["emit-host-c"])
            .arg(&spec_p)
            .arg(tmp.path().join(bad_out))
            .output()
            .expect("run emit-host-c guard check");
        assert!(!refused.status.success(), "must refuse output path {bad_out}");
    }

    for (label, sched_src) in [
        ("aos", "(host_schedule s (layout Items (mode aos)))"),
        ("soa", "(host_schedule s (layout Items (mode soa)))"),
        (
            "groups_1field",
            "(host_schedule s (layout Items (mode (groups (g_id id) (g_tag tag)))))",
        ),
    ] {
        let sched_p = tmp.path().join(format!("{label}.sched.ermn"));
        let hdr_p = tmp.path().join(format!("{label}.h"));
        let c_p = tmp.path().join(format!("{label}.c"));
        let bin_p = tmp.path().join(format!("{label}_bin"));
        fs::write(&sched_p, sched_src).unwrap();
        let emit = Command::new(erminea_bin())
            .args(["emit-host-c"])
            .arg(&spec_p)
            .arg(&sched_p)
            .arg(&hdr_p)
            .output()
            .expect("emit-host-c");
        assert!(
            emit.status.success(),
            "emit-host-c {label} failed: {}",
            String::from_utf8_lossy(&emit.stderr)
        );
        let hdr = fs::read_to_string(&hdr_p).unwrap();
        assert!(
            hdr.len() < 32 * 1024,
            "24-deep Let blew up generated C11 ({} bytes)",
            hdr.len()
        );
        assert!(
            !hdr.contains("({"),
            "generated C11 must not use GNU statement expressions"
        );
        let arr_check = if label != "aos" {
            "    Items_col_mut_ptr_tag(&t)[2][15] = 0xA5u;\n    assert(Items_col_ptr_tag(&t)[2][15] == 0xA5u);\n"
        } else {
            ""
        };
        fs::write(
            &c_p,
            format!(
                r#"
#include "{label}.h"
#include <assert.h>
int main(void) {{
    Items t;
    deep_let_and_arr_init(&t);
    assert(deep_let_and_arr_proc_chain_add(&t, 1u) == (1u << 24));
    deep_let_and_arr_touch_id_view_t v = deep_let_and_arr_begin_touch_id(&t);
    deep_let_and_arr_touch_id_set_id(&v, 0u, 42u);
{arr_check}    return 0;
}}
"#
            ),
        )
        .unwrap();
        let cc = Command::new("clang")
            .args(["-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror"])
            .arg("-I")
            .arg(tmp.path())
            .arg(&c_p)
            .arg("-o")
            .arg(&bin_p)
            .output()
            .expect("clang compile");
        assert!(
            cc.status.success(),
            "clang -std=c11 -pedantic -Werror failed for {label}:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        );
        assert!(Command::new(&bin_p).status().unwrap().success());
    }

    // Dynamic-cap single_owner `(array u8 16)` across `soa` and 1-field `groups`
    let dyn_spec_p = tmp.path().join("dyn_arr.spec.ermn");
    fs::write(
        &dyn_spec_p,
        r#"
(host_spec dyn_arr_demo
  (table DynItems (cap dynamic)
    (field id u32)
    (field tag (array u8 16)))
  (context rt (forbid alloc lock syscall))
  (single_owner (target DynItems)
    (pass touch_id (ctx rt) (write id))))
"#,
    )
    .unwrap();
    for (label, sched_src) in [
        ("dyn_soa", "(host_schedule s (layout DynItems (mode soa)))"),
        (
            "dyn_grp",
            "(host_schedule s (layout DynItems (mode (groups (g_id id) (g_tag tag)))))",
        ),
    ] {
        let sched_p = tmp.path().join(format!("{label}.sched.ermn"));
        let hdr_p = tmp.path().join(format!("{label}.h"));
        let c_p = tmp.path().join(format!("{label}.c"));
        let bin_p = tmp.path().join(format!("{label}_bin"));
        fs::write(&sched_p, sched_src).unwrap();
        let emit = Command::new(erminea_bin())
            .args(["emit-host-c"])
            .arg(&dyn_spec_p)
            .arg(&sched_p)
            .arg(&hdr_p)
            .output()
            .expect("emit dyn host-c");
        assert!(emit.status.success(), "{}", String::from_utf8_lossy(&emit.stderr));
        fs::write(
            &c_p,
            format!(
                r#"
#include "{label}.h"
#include <assert.h>
int main(void) {{
    DynItems t;
    dyn_arr_demo_init(&t);
    assert(dyn_arr_demo_reserve(&t, 8u));
    uint8_t (*tags)[16] = DynItems_col_mut_ptr_tag(&t);
    tags[3][15] = 0x5Au;
    assert(DynItems_col_ptr_tag(&t)[3][15] == 0x5Au);
    dyn_arr_demo_free(&t);
    return 0;
}}
"#
            ),
        )
        .unwrap();
        let cc = Command::new("clang")
            .args(["-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror"])
            .arg("-I")
            .arg(tmp.path())
            .arg(&c_p)
            .arg("-o")
            .arg(&bin_p)
            .output()
            .expect("clang compile dyn");
        assert!(
            cc.status.success(),
            "clang dyn failed for {label}:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        );
        assert!(Command::new(&bin_p).status().unwrap().success());
    }
}

#[test]
fn kernel_casts_abs_neg_zero_silicon_parity_and_readonly_bundle_mask() {
    if erminea_ir::probe_mlir_toolchain().0.is_none() {
        return;
    }
    let tmp = TempDir::new("erminea_casts_and_ro_mask");
    let spec_p = tmp.path().join("cast_ro.spec.sexp");
    fs::write(
        &spec_p,
        r#"
(spec cast_ro_demo
  (table T (key id u32) (capacity 64)
    (col x f32 (range -10.0 10.0))
    (col oi i32)
    (col ou u32)
    (col ob i32)
    (col oa f32))
  (kernel k_casts (table T)
    (equivalence (exact_bits))
    (update oi (to_i32 3000000000.0))
    (update ou (to_u32 -1.0))
    (update ob (to_i32 (> x 0.0)))
    (update oa (abs -0.0))))
"#,
    )
    .unwrap();
    let out_dir = tmp.path().join("bundle");
    let emit = Command::new(erminea_bin())
        .args(["emit-bundle"])
        .arg(&spec_p)
        .args(["--out-dir"])
        .arg(&out_dir)
        .output()
        .expect("emit-bundle");
    assert!(
        emit.status.success(),
        "emit-bundle failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&emit.stdout),
        String::from_utf8_lossy(&emit.stderr)
    );
    let hdr = fs::read_to_string(out_dir.join("cast_ro_demo_bundle.h")).unwrap();
    assert!(
        hdr.contains("has_col_mutated_mask     = true;"),
        "bundle header missing has_col_mutated_mask"
    );
    let c_p = tmp.path().join("verify_casts.c");
    let bin_p = tmp.path().join("verify_casts");
    fs::write(
        &c_p,
        r#"
#include "cast_ro_demo_bundle.h"
#include <assert.h>
#include <string.h>
int main(void) {
    float x[64], oa[64];
    int32_t oi[64], ob[64];
    uint32_t ou[64];
    for (int i = 0; i < 64; ++i) {
        x[i] = (i % 2 == 0) ? 1.5f : -2.5f;
        oi[i] = 0; ou[i] = 99u; ob[i] = -1; oa[i] = -0.0f;
    }
    cast_ro_demo_columns cols = { x, oi, ou, ob, oa };
    ErmineaRuntime rt;
    assert(cast_ro_demo_init_static(&rt) == 0);
    /* Column 0 (`x`) is read-only: bit 0 must be 0 in col_mutated_mask */
    assert(rt.spec.has_col_mutated_mask);
    assert((rt.spec.col_mutated_mask & 1u) == 0u);
    assert(cast_ro_demo_dispatch(&rt, &cols, 64u, false, ERMINEA_BACKEND_CPU, NULL, NULL) == 0);
    for (int i = 0; i < 64; ++i) {
        assert(oi[i] == 2147483647);
        assert(ou[i] == 0u);
        assert(ob[i] == ((i % 2 == 0) ? 1 : 0));
        uint32_t bits = 0;
        memcpy(&bits, &oa[i], 4);
        assert(bits == 0x00000000u);
    }
    if (rt.gpu_ready) {
        for (int i = 0; i < 64; ++i) {
            oi[i] = 0; ou[i] = 99u; ob[i] = -1; oa[i] = -0.0f;
        }
        assert(cast_ro_demo_dispatch(&rt, &cols, 64u, false, ERMINEA_BACKEND_GPU, NULL, NULL) == 0);
        for (int i = 0; i < 64; ++i) {
            assert(x[i] == ((i % 2 == 0) ? 1.5f : -2.5f));
            assert(oi[i] == 2147483647);
            assert(ou[i] == 0u);
            assert(ob[i] == ((i % 2 == 0) ? 1 : 0));
            uint32_t bits = 0;
            memcpy(&bits, &oa[i], 4);
            assert(bits == 0x00000000u);
        }
    }
    erminea_rt_destroy(&rt);
    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
        .arg("-I")
        .arg(&out_dir)
        .arg(&c_p)
        .arg(out_dir.join("cast_ro_demo_cpu.o"))
        .args(["-ldl", "-lm", "-o"])
        .arg(&bin_p)
        .output()
        .expect("clang compile cast parity");
    assert!(
        cc.status.success(),
        "clang cast parity failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_p).output().expect("run cast parity");
    assert!(
        run.status.success(),
        "cast parity binary failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn c11_for_loop_hoists_end_bound_once() {
    let spec_src = r#"
    (host_spec for_hoist_demo
      (context rt (forbid alloc lock syscall))
      (single_owner
        (proc count_hoisted (ctx rt)
          (params (lim (mut_slice u32 len)) (len u32))
          (requires { len >= 1 })
          (returns u32)
          (var acc u32 0)
          (for i 0 { lim[0] }
            (invariant { i <= 10 })
            (set_var acc { acc + 1 })
            (set_slice lim 0 0))
          (return acc))))
    "#;
    let spec = load_host_spec_sexp(spec_src).expect("parse for_hoist_demo");
    let sched = load_host_schedule_sexp("(host_schedule s)").expect("parse empty sched");
    let hdr = emit_host_protocol_c11_header(&spec, &sched);
    assert!(hdr.contains("_ermn_end_"), "expected hoisted end bound temp in C11 header:\n{hdr}");

    let tmp = TempDir::new("erminea_for_hoist");
    let hdr_p = tmp.path().join("for_hoist_demo.h");
    let c_p = tmp.path().join("main.c");
    let bin_p = tmp.path().join("main");
    fs::write(&hdr_p, &hdr).unwrap();
    fs::write(
        &c_p,
        r#"
#include "for_hoist_demo.h"
#include <assert.h>
#include <stdint.h>

int main(void) {
    uint32_t lim[1] = { 5u };
    uint32_t got = for_hoist_demo_proc_count_hoisted(lim, 1u);
    assert(got == 5u);
    assert(lim[0] == 0u);
    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(tmp.path())
        .arg(&c_p)
        .arg("-o")
        .arg(&bin_p)
        .output()
        .expect("clang compile for_hoist");
    assert!(cc.status.success(), "clang failed:\n{}", String::from_utf8_lossy(&cc.stderr));
    let run = Command::new(&bin_p).output().expect("run for_hoist");
    assert!(run.status.success(), "for_hoist binary failed");
}

#[test]
fn mcp_accepts_content_type_before_content_length_header() {
    let req = r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#;
    let framed = format!(
        "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
        req.len(),
        req
    );
    let mut child = Command::new(erminea_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn erminea mcp (Content-Type + Content-Length)");
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(framed.as_bytes()).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "mcp exited nonzero: {}", String::from_utf8_lossy(&out.stderr));
    let header_end = out
        .stdout
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("expected Content-Length header terminator");
    let hdr = std::str::from_utf8(&out.stdout[..header_end]).unwrap();
    let len: usize = hdr
        .strip_prefix("Content-Length: ")
        .expect("expected Content-Length reply header")
        .trim()
        .parse()
        .unwrap();
    let body = &out.stdout[header_end + 4..header_end + 4 + len];
    let parsed = parse_json(std::str::from_utf8(body).unwrap()).expect("parse reply json");
    assert!(
        matches!(parsed, JsonValue::Object(ref o) if o.iter().any(|(k, v)| k == "id" && matches!(v, JsonValue::Int(7) | JsonValue::Uint(7)))),
        "unexpected MCP reply: {parsed:?}"
    );
}

#[test]
fn wgsl_i32_div_uses_bitcast_int_min_and_explicit_fma_emits_fma() {
    let spec_src = r#"
    (spec wgsl_div_fma
      (table T (key id u32) (capacity 64)
        (col ia i32 (range -100 100))
        (col ib i32 (range -100 100))
        (col iq i32)
        (col fa f32 (range -10.0 10.0))
        (col fb f32 (range -10.0 10.0))
        (col fc f32 (range -10.0 10.0))
        (col fo f32))
      (kernel k_div_fma (table T)
        (equivalence (max_abs_err 0.001))
        (update iq (if (!= ib 0) (/ ia ib) 0))
        (update fo (fma fa fb fc))))
    "#;
    let gpu_s = r#"
    (schedule g (binds_spec wgsl_div_fma)
      (layout T
        (hot (gpu_tiled (workgroup 64) (tile_items 64)) (cols ia ib iq fa fb fc fo)))
      (kernel_schedule k_div_fma
        (target gpu "spirv1.6-vulkan1.3")
        (tile_steps 1)
        (stage_workgroup_shared true)
        (device_local_vram true)
        (contract_fma true)))
    "#;
    let spec = erminea_spec::parse_spec_sexp(spec_src).expect("parse wgsl_div_fma spec");
    let gs = erminea_ir::parse_schedule_sexp(gpu_s).expect("parse wgsl_div_fma sched");
    let wgsl = erminea_ir::compile_webgpu_wgsl_kernel(&spec, &gs, Some("k_div_fma"))
        .expect("compile wgsl");
    assert!(
        wgsl.contains("bitcast<i32>(0x80000000u)"),
        "expected bitcast<i32>(0x80000000u) in WGSL:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("-2147483648i"),
        "WGSL must not emit invalid literal -2147483648i:\n{wgsl}"
    );
    assert!(
        wgsl.contains("fma("),
        "expected explicit fma( call in WGSL:\n{wgsl}"
    );
}

#[test]
fn c11_cond_and_short_circuit_preludes_pass_asan_ubsan() {
    let host_src = r#"
    (host_spec sc_host
      (context rt (forbid alloc lock syscall))
      (single_owner
        (proc pick_branch (ctx rt)
          (params (a u32) (b u32))
          (returns u32)
          (cond
            ({ a == 0 } (return 0))
            ({ min(a, b) < 10 } (return 1))
            (else (return 2))))
        (proc guarded_read (ctx rt)
          (params (buf (slice u8 len)) (len u32) (i u32))
          (requires { i < len && min(buf[i], 10) == 5 })
          (returns u8)
          (return { buf[i] }))))
    "#;
    let hspec = load_host_spec_sexp(host_src).expect("parse sc_host");
    let hsched = load_host_schedule_sexp("(host_schedule s)").expect("parse empty sched");
    let hhdr = emit_host_protocol_c11_header(&hspec, &hsched);

    let act_src = r#"
    (spec sc_act
      (table T (key id u32) (capacity 4)
        (col val u32))
      (action check_val (table T)
        (params (idx u32))
        (requires (and (< idx capacity) (= (min (at val idx) 10) 5)))
        (ensures (= 1 1))))
    "#;
    let aspec = erminea_spec::parse_spec_sexp(act_src).expect("parse sc_act");
    let ahdr = erminea_ir::action_codegen::emit_c11_state_and_actions(
        "sc_act",
        &aspec,
        &aspec.tables[0],
    );

    let tmp = TempDir::new("erminea_sc_prelude");
    fs::write(tmp.path().join("sc_host.h"), &hhdr).unwrap();
    fs::write(tmp.path().join("sc_act.h"), &ahdr).unwrap();
    let c_p = tmp.path().join("main.c");
    let bin_p = tmp.path().join("main");
    fs::write(
        &c_p,
        r#"
#include "sc_host.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct sc_act_columns {
    uint32_t *val;
} sc_act_columns;
#include "sc_act.h"

int main(void) {
    assert(sc_host_proc_pick_branch(0u, 5u) == 0u);
    assert(sc_host_proc_pick_branch(20u, 3u) == 1u);
    assert(sc_host_proc_pick_branch(20u, 30u) == 2u);

    uint8_t *buf = (uint8_t *)malloc(2u);
    assert(buf != NULL);
    buf[0] = 5u;
    buf[1] = 9u;
    assert(sc_host_req_guarded_read(buf, 2u, 2u) == false);
    assert(sc_host_req_guarded_read(buf, 2u, 0u) == true);
    assert(sc_host_req_guarded_read(buf, 2u, 1u) == false);
    assert(sc_host_proc_guarded_read(buf, 2u, 0u) == 5u);
    free(buf);

    uint32_t *vals = (uint32_t *)malloc(2u * sizeof(uint32_t));
    assert(vals != NULL);
    vals[0] = 5u;
    vals[1] = 12u;
    sc_act_state st = sc_act_state_init();
    sc_act_columns cols = { vals };
    assert(sc_act_action_check_val(&st, &cols, 2u, 2u) == false);
    assert(sc_act_action_check_val(&st, &cols, 2u, 0u) == true);
    assert(sc_act_action_check_val(&st, &cols, 2u, 1u) == false);
    free(vals);
    return 0;
}
"#,
    )
    .unwrap();
    let cc = Command::new("clang")
        .args([
            "-std=c11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-I",
        ])
        .arg(tmp.path())
        .arg(&c_p)
        .arg("-o")
        .arg(&bin_p)
        .output()
        .expect("clang compile sc_prelude");
    assert!(
        cc.status.success(),
        "clang failed:\n{}\n--- sc_host.h ---\n{hhdr}\n--- sc_act.h ---\n{ahdr}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_p).output().expect("run sc_prelude");
    assert!(
        run.status.success(),
        "sc_prelude binary failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn round3_cli_flags_init_keywords_mcp_validation_and_zero_reduce_bundle() {
    // 1. init sanitizes C11/C23 keywords derived from directory name
    let tmp = TempDir::new("erminea_r3_cli");
    let bool_dir = tmp.path().join("bool");
    let init_out = Command::new(erminea_bin())
        .args(["init", "--json", "--force"])
        .arg(&bool_dir)
        .output()
        .expect("run erminea init");
    assert!(
        init_out.status.success(),
        "init with flags before positional dir failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&init_out.stdout),
        String::from_utf8_lossy(&init_out.stderr)
    );
    let init_json = parse_json(&String::from_utf8_lossy(&init_out.stdout)).expect("init json");
    assert_eq!(init_json.get("module").and_then(JsonValue::as_str), Some("m_bool"));

    // 2. emit-mlir accepts --kernel and multi-kernel merge
    let mk_spec = tmp.path().join("mk.spec.sexp");
    let mk_sched = tmp.path().join("mk.sched.sexp");
    fs::write(
        &mk_spec,
        r#"
(spec mk_demo
  (table T (key id u32) (capacity 16) (col x f32 (range -10.0 10.0)))
  (kernel k1 (table T) (equivalence (exact_bits true)) (update x (+ x 1.0)))
  (kernel k2 (table T) (equivalence (exact_bits true)) (update x (* x 2.0))))
"#,
    )
    .unwrap();
    fs::write(
        &mk_sched,
        r#"
(schedule mk_cpu (binds_spec mk_demo)
  (layout T (hot (aosoa (lanes 8) (align 64)) (cols x)))
  (kernel_schedule k1 (target cpu "+avx2,+fma") (tile_steps 1) (contract_fma false))
  (kernel_schedule k2 (target cpu "+avx2,+fma") (tile_steps 1) (contract_fma false)))
"#,
    )
    .unwrap();
    let mlir_all = Command::new(erminea_bin())
        .args(["emit-mlir"])
        .arg(&mk_spec)
        .arg(&mk_sched)
        .output()
        .expect("emit-mlir all");
    assert!(mlir_all.status.success());
    let mlir_all_s = String::from_utf8_lossy(&mlir_all.stdout);
    assert!(mlir_all_s.contains("k1") && mlir_all_s.contains("k2"));

    let mlir_k2 = Command::new(erminea_bin())
        .args(["emit-mlir", "--kernel", "k2"])
        .arg(&mk_spec)
        .arg(&mk_sched)
        .output()
        .expect("emit-mlir k2");
    assert!(mlir_k2.status.success());
    let mlir_k2_s = String::from_utf8_lossy(&mlir_k2.stdout);
    assert!(mlir_k2_s.contains("k2") && !mlir_k2_s.contains("k1"));

    // 3. MCP rejects wrong optional arg types and out-of-range trials
    let mcp_req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"erminea_autotune_host\",\"arguments\":{\"spec_path\":\"x\",\"trials\":99}}}\n\
{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"erminea_prove_host\",\"arguments\":{\"spec_path\":\"x\",\"sched_path\":123}}}\n";
    let mut mcp_out = Vec::new();
    erminea_cli::handle_mcp_stream(mcp_req.as_bytes(), &mut mcp_out).expect("mcp stream");
    let mcp_s = String::from_utf8(mcp_out).unwrap();
    assert!(mcp_s.contains("\"isError\":true") && mcp_s.contains("must be in [1, 31]"));
    assert!(mcp_s.contains("`sched_path` must be a string"));

    // 4. autotune-host rejects --trials 0 instead of clamping
    let at_bad = Command::new(erminea_bin())
        .args(["autotune-host", "--trials", "0", "nonexistent.ermn"])
        .output()
        .expect("autotune-host bad trials");
    assert!(!at_bad.status.success());
    assert!(String::from_utf8_lossy(&at_bad.stderr).contains("[1, 31]"));

    // 5. emit-bundle reports exact 0 reduces across generated artifacts
    if erminea_ir::probe_mlir_toolchain().0.is_some() {
        let z_dir = tmp.path().join("zero_red_bundle");
        let b_out = Command::new(erminea_bin())
            .args(["emit-bundle", "--out-dir"])
            .arg(&z_dir)
            .arg(&mk_spec)
            .output()
            .expect("emit-bundle zero reduce");
        assert!(
            b_out.status.success(),
            "emit-bundle failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&b_out.stdout),
            String::from_utf8_lossy(&b_out.stderr)
        );
        let h_s = fs::read_to_string(z_dir.join("mk_demo_bundle.h")).unwrap();
        let py_s = fs::read_to_string(z_dir.join("mk_demo_bundle.py")).unwrap();
        let rs_s = fs::read_to_string(z_dir.join("mk_demo_bundle.rs")).unwrap();
        let wasm_js = fs::read_to_string(z_dir.join("mk_demo_wasm.mjs")).unwrap();
        let wgpu_js = fs::read_to_string(z_dir.join("mk_demo_webgpu.mjs")).unwrap();
        assert!(h_s.contains("MK_DEMO_KERNEL_NUM_REDUCES[2] = { 0u, 0u }"));
        assert!(h_s.contains("s.cpu_dynamic_capacity     = true;"));
        assert!(py_s.contains("    0,\n    0,"));
        assert!(rs_s.contains("pub const KERNEL_NUM_REDUCES: &[usize] = &[0, 0];"));
        assert!(wasm_js.contains("export const KERNEL_NUM_REDUCES = [0, 0];"));
        assert!(wgpu_js.contains("numReduces: 0"));
    }
}

#[test]
fn round4_single_reduce_cpu_null_guards_multitable_bundle_subset_mlir_and_cli_help() {
    let tmp = TempDir::new("erminea_round4");

    // 1. CLI --help exits 0 immediately (no hang on mcp) and rejects invalid flag combos
    for sub in ["fmt", "mcp", "doctor"] {
        let out = Command::new(erminea_bin())
            .args([sub, "--help"])
            .output()
            .expect("run --help");
        assert!(out.status.success(), "{sub} --help should exit 0: {out:?}");
    }
    let bad_doc = Command::new(erminea_bin())
        .args(["doctor", "--bogus"])
        .output()
        .expect("doctor --bogus");
    assert!(!bad_doc.status.success(), "doctor --bogus must exit nonzero");
    let bad_fmt = Command::new(erminea_bin())
        .args(["fmt", "--check", "--stdout", "nonexistent.ermn"])
        .output()
        .expect("fmt --check --stdout");
    assert!(!bad_fmt.status.success(), "fmt --check --stdout must exit nonzero");

    // 2. Subset-schedule emit-mlir (2 kernels in spec, 1 kernel_schedule in sched)
    let sub_spec = tmp.path().join("subset.spec.sexp");
    let sub_sched = tmp.path().join("subset.sched.sexp");
    fs::write(
        &sub_spec,
        r#"
        (spec subset_mlir_r4
          (table T (key id u32) (capacity 16) (col x f32 (range 0.0 10.0)))
          (kernel k1 (table T) (update x (+ x 1.0)))
          (kernel k2 (table T) (update x (* x 2.0))))
        "#,
    )
    .unwrap();
    fs::write(
        &sub_sched,
        r#"
        (schedule subset_sched
          (binds_spec subset_mlir_r4)
          (layout T (hot (aosoa (lanes 8) (align 64)) (cols x)))
          (kernel_schedule k2 (target cpu "+avx2") (tile_steps 1) (contract_fma false)))
        "#,
    )
    .unwrap();
    let mlir_out = Command::new(erminea_bin())
        .args(["emit-mlir"])
        .arg(&sub_spec)
        .arg(&sub_sched)
        .output()
        .expect("emit-mlir subset");
    assert!(
        mlir_out.status.success(),
        "subset-schedule emit-mlir failed:\nstderr={}",
        String::from_utf8_lossy(&mlir_out.stderr)
    );

    if erminea_ir::probe_mlir_toolchain().0.is_none() {
        return;
    }

    // 3. Multi-table emit-bundle where kernel targets the 2nd table
    let mt_spec = tmp.path().join("mt.spec.sexp");
    fs::write(
        &mt_spec,
        r#"
        (spec mt_bundle_r4
          (table First (key id u32) (capacity 8) (col a u32))
          (table Second (key id u32) (capacity 16) (col x f32 (range 0.0 10.0)))
          (kernel k_second (table Second)
            (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
            (reduce add x)))
        "#,
    )
    .unwrap();
    let mt_dir = tmp.path().join("mt_out");
    let b_out = Command::new(erminea_bin())
        .args(["emit-bundle", "--out-dir"])
        .arg(&mt_dir)
        .arg(&mt_spec)
        .output()
        .expect("emit-bundle mt");
    assert!(
        b_out.status.success(),
        "multi-table single-reduce emit-bundle failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&b_out.stdout),
        String::from_utf8_lossy(&b_out.stderr)
    );

    // 4. Verify single-reduce CPU dispatch writes exact sum (not sentinel) + NULL guards under ASan/UBSan
    let driver = tmp.path().join("test_r4_rt.c");
    fs::write(
        &driver,
        r#"
        #include "mt_bundle_r4_bundle.h"
        #include <assert.h>
        #include <math.h>
        #include <stdint.h>
        #include <stdio.h>

        int main(void) {
            ErmineaRuntime rt;
            ErmineaBundleSpec spec = mt_bundle_r4_bundle_spec(NULL);
            assert(spec.num_reduces == 1u);
            assert(erminea_rt_init(NULL, &spec, NULL) == -1);
            assert(erminea_rt_init(&rt, NULL, NULL) == -1);
            erminea_rt_destroy(NULL);
            assert(erminea_select_backend(NULL, 64u, false, ERMINEA_BACKEND_AUTO) == ERMINEA_BACKEND_CPU);

            assert(mt_bundle_r4_init_static(&rt) == 0);
            float xs[16];
            for (int i = 0; i < 16; ++i) xs[i] = 1.5f;
            mt_bundle_r4_columns cols = { xs };
            const size_t max_out = (size_t)rt.spec.tile_steps * 1u;
            float out_cpu[1024];
            for (size_t i = 0; i < 1024; ++i) out_cpu[i] = -999.0f;
            ErmineaDispatchStats st;
            assert(mt_bundle_r4_dispatch(&rt, &cols, 16u, false, ERMINEA_BACKEND_CPU, out_cpu, &st) == 0);
            assert(max_out <= 1024u);
            assert(fabsf(out_cpu[0] - 24.0f) < 1e-4f);
            erminea_rt_destroy(&rt);
            return 0;
        }
        "#,
    )
    .unwrap();
    let exe = tmp.path().join("test_r4_rt");
    let cc = Command::new("clang")
        .args([
            "-std=c11",
            "-O1",
            "-g",
            "-fsanitize=address,undefined",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
        ])
        .arg(&mt_dir)
        .args(["-I", "../../host/c"])
        .arg(&driver)
        .arg(mt_dir.join("libmt_bundle_r4_cpu.so"))
        .arg("-Wl,-rpath")
        .arg(&mt_dir)
        .args(["-ldl", "-lm", "-o"])
        .arg(&exe)
        .output()
        .expect("compile test_r4_rt");
    assert!(
        cc.status.success(),
        "clang failed:\nstderr={}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run_c = Command::new(&exe)
        .env("VK_ICD_FILENAMES", "/nonexistent")
        .output()
        .expect("run test_r4_rt");
    assert!(
        run_c.status.success(),
        "test_r4_rt failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run_c.stdout),
        String::from_utf8_lossy(&run_c.stderr)
    );

    // 5. Python bundle single-reduce CPU dispatch check
    let py_check = Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import sys, array; sys.path.insert(0, {dir:?}); import mt_bundle_r4_bundle as m; b = m.Bundle(); n = 16; x = array.array('f', [1.5] * n); out, st = b.dispatch(x=x, backend='cpu'); assert abs(float(out[0]) - 24.0) < 1e-4, f'got {{out[0]}}'",
            dir = mt_dir.to_string_lossy()
        ))
        .output()
        .expect("run python single-reduce cpu check");
    assert!(
        py_check.status.success(),
        "python single-reduce cpu check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&py_check.stdout),
        String::from_utf8_lossy(&py_check.stderr)
    );
}

#[test]
fn round5_python_ctypes_format_wasm_pipeline_outwords_and_multikernel_spv_manifest() {
    let tmp = TempDir::new("erminea_round5");
    if erminea_ir::probe_mlir_toolchain().0.is_none() {
        return;
    }

    let spec_path = tmp.path().join("r5_pipe.spec.sexp");
    fs::write(
        &spec_path,
        r#"
        (spec r5_pipe
          (table T (key id u32) (capacity 16)
            (col x f32 (range 0.0 10.0))
            (col tag u32 (range 0 10)))
          (kernel k1 (table T)
            (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
            (reduce add x))
          (kernel k2 (table T)
            (equivalence (max_abs_err 1.0e-3) (forbid_nan_inf true))
            (reduce add (* x 2.0)))
          (pipeline two_red (table T) (steps k1 k2)))
        "#,
    )
    .unwrap();

    let out_dir = tmp.path().join("r5_out");
    let b_out = Command::new(erminea_bin())
        .args(["emit-bundle", "--out-dir"])
        .arg(&out_dir)
        .arg(&spec_path)
        .output()
        .expect("emit-bundle r5_pipe");
    assert!(
        b_out.status.success(),
        "emit-bundle r5_pipe failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&b_out.stdout),
        String::from_utf8_lossy(&b_out.stderr)
    );

    // 1. Multi-kernel manifest includes secondary SPIR-V file
    let stdout_s = String::from_utf8_lossy(&b_out.stdout);
    assert!(
        stdout_s.contains("r5_pipe_k1_gpu.spv"),
        "JSON files manifest omitted r5_pipe_k1_gpu.spv:\n{stdout_s}"
    );

    // 2. Python accepts ctypes.c_float (<f) and rejects signed array('i') for uint32
    let py_ok = Command::new("python3")
        .arg("-c")
        .arg(format!(
            concat!(
                "import sys, ctypes, array; sys.path.insert(0, {dir:?}); ",
                "import r5_pipe_bundle as m; b = m.Bundle(); n = 16; ",
                "x = (ctypes.c_float * n)(*([1.5] * n)); ",
                "tag = (ctypes.c_uint32 * n)(*([1] * n)); ",
                "out, st = b.dispatch(x=x, backend='cpu'); ",
                "assert abs(float(out[0]) - 24.0) < 1e-4, f'got {{out[0]}}'; ",
                "bad = False\n",
                "try:\n",
                "    m._extract_zero_copy_ptr(array.array('i', [-1] * n), 'tag', 'uint32', 'I', ctypes.c_uint32)\n",
                "except TypeError:\n",
                "    bad = True\n",
                "assert bad, 'expected TypeError for signed array passed to uint32'"
            ),
            dir = out_dir.to_string_lossy()
        ))
        .output()
        .expect("python ctypes check");
    assert!(
        py_ok.status.success(),
        "python ctypes/sign check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&py_ok.stdout),
        String::from_utf8_lossy(&py_ok.stderr)
    );

    // 3. Wasm ESM allocViews(16) sizes outWords for 2-reduce-stage pipeline
    let wasm_url = format!("file://{}/r5_pipe_wasm.mjs", out_dir.to_string_lossy());
    let node_ok = Command::new("node")
        .args([
            "--input-type=module",
            "-e",
            &format!(
                "import {{ WasmBundle, erminea_r5_pipe_pipeline_two_red }} from '{wasm_url}'; const w = await WasmBundle.create(); const a = w.allocViews(16); a.columns.x.fill(1.5); const out = erminea_r5_pipe_pipeline_two_red(a); if (Math.abs(out[0] - 24.0) > 1e-3 || Math.abs(out[out.length / 2] - 48.0) > 1e-3) throw new Error('unexpected pipeline out: ' + out[0] + ',' + out[out.length / 2]);"
            ),
        ])
        .output()
        .expect("node wasm pipeline check");
    assert!(
        node_ok.status.success(),
        "node wasm 2-reduce pipeline check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&node_ok.stdout),
        String::from_utf8_lossy(&node_ok.stderr)
    );
}
